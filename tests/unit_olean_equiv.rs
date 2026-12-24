use fast_lean_kernel::{
    arena::intern::GlobalArena,
    kernel::{
        check_arena_v2,
        decl::{topo_sort_olean_arena, CheckConfig},
        CheckPolicy,
    },
    parse::{
        equiv::*,
        ndjson::parse_ndjson,
        olean::load_olean_into_arena,
        olean_fast::load_module_closure_parallel,
        olean_loader::{LoadOptions, OleanSearchPath},
    },
    types::*,
};
use num_bigint::BigUint;
use std::{path::PathBuf, time::Instant};
fn lib() -> PathBuf {
    std::env::var_os("LEAN_INIT_LIB")
        .expect("set LEAN_INIT_LIB to lib/lean")
        .into()
}
fn run_closure(module: &str) {
    let start = Instant::now();
    let search = OleanSearchPath::new([lib()]);
    let (mut arena, summary) =
        load_module_closure_parallel(&search, &[module], LoadOptions::default(), 8).unwrap();
    let loaded = Instant::now();
    assert_eq!(summary.load_order.last().map(String::as_str), Some(module));
    topo_sort_olean_arena(&mut arena).unwrap();
    let ready = Instant::now();
    let (outcome, stats) = check_arena_v2(
        &arena,
        CheckConfig {
            num_threads: 8,
            policy: CheckPolicy::OleanLibrary,
            cache_shard_limit: 4096,
            verify_cache_rate: 0,
            session_budget_mib: 0,
        },
    );
    assert!(
        matches!(outcome, KernelOutcome::Accepted),
        "module {module} failed verification: {outcome:?}"
    );
    let end = Instant::now();
    eprintln!(
        "{module} modules={} declarations={} exprs={} safe_checked={} \
         load={:?} topo={:?} verify={:?} total={:?}",
        summary.modules,
        arena.num_decls(),
        arena.num_exprs(),
        stats.safe_checked,
        loaded - start,
        ready - loaded,
        end - ready,
        end - start
    );
}
#[test]
#[ignore = "requires Lean 4.36.0 LEAN_INIT_LIB"]
fn installed_std() {
    run_closure("Std");
}
#[test]
#[ignore = "requires Lean 4.36.0 LEAN_INIT_LIB with Lean.olean"]
fn installed_lean() {
    run_closure("Lean");
}

#[test]
#[ignore = "requires LEAN_INIT_LIB and ARENA_ASSETS/good/init-prelude.ndjson"]
fn installed_prelude_equivalence() {
    let assets = PathBuf::from(std::env::var_os("ARENA_ASSETS").expect("set ARENA_ASSETS"));
    strict_prelude(assets.join("good/init-prelude.ndjson"));
}

/// Reproduce PRELUDE_PUBLIC_NDJSON with Lean 4.36.0 and redirect stdout:
/// `lean --run export.lean > init-prelude-public.ndjson`.
/// Supplying all public names and checking both inventories makes coverage explicit.
/// The exporter may encounter references to helpers absent from the public environment.
/// ```text
/// import LeanExport.Basic
/// open Lean LeanExport in
/// def main : IO Unit := do
///   initSearchPath (← findSysroot)
///   let env ← importModules #[{ module := `Init.Prelude }] {} (level := .exported)
///   let (data, _) ← readModuleData (← findOLean `Init.Prelude)
///   dumpEnv env (some data.constNames.toList) ["--export-unsafe", "--export-mdata", "--ignore-missing"]
/// ```
#[test]
#[ignore = "requires LEAN_INIT_LIB and PRELUDE_PUBLIC_NDJSON from the same public module data"]
fn installed_prelude_public_equivalence() {
    let report = strict_prelude(
        std::env::var_os("PRELUDE_PUBLIC_NDJSON")
            .expect("set PRELUDE_PUBLIC_NDJSON")
            .into(),
    );
    assert_eq!((report.lhs_only, report.rhs_only), (0, 0));
}

fn strict_prelude(path: PathBuf) -> EquivReport {
    let nd = parse_ndjson(&std::fs::read(path).unwrap()).unwrap();
    let mut binary = GlobalArena::new();
    load_olean_into_arena(
        &std::fs::read(lib().join("Init/Prelude.olean")).unwrap(),
        &mut binary,
    )
    .unwrap();
    eprintln!(
        "public .olean declarations={} blocks={}, NDJSON declarations={} blocks={}",
        binary.num_decls(),
        binary.inductive_blocks.len(),
        nd.num_decls(),
        nd.inductive_blocks.len()
    );
    let mut errors = std::collections::BTreeMap::new();

    let report = inspect_common_decls(&binary, &nd, |e| {
        let group = if e.field == "kind" {
            format!("kind {}", e.detail)
        } else {
            e.field.clone()
        };
        let (count, _) = errors.entry(group).or_insert((0usize, e));
        *count += 1;
        Ok(())
    })
    .unwrap();
    eprintln!("{report:?}");
    for (group, (count, example)) in &errors {
        eprintln!("{group}: {count} declarations; first: {example}");
    }
    assert!(errors.is_empty(), "shared declarations differ");
    assert!(report.matched_decls > 0 && report.matched_inductive_blocks > 0);
    report
}

fn fixture(right: bool, rec_name: &str) -> GlobalArena {
    let mut a = GlobalArena::new();
    if right {
        let pad = a.intern_name_str(NameId::ANONYMOUS, "padding");
        a.intern_level(LevelNode::Param(pad));
        a.intern_bvar(321);
    }
    let names = [
        "ax", "def", "thm", "opaque", "quot", "I", "C", rec_name, "u",
    ]
    .map(|s| a.intern_name_str(NameId::ANONYMOUS, s));
    let [ax, def, thm, opaque, quot, ind, ctor, rec, u] = names;
    let binder = a.intern_name_str(NameId::ANONYMOUS, if right { "y" } else { "x" });
    let info = if right {
        BinderInfo::Implicit
    } else {
        BinderInfo::Default
    };
    let param = a.intern_level(LevelNode::Param(u));
    let succ = a.intern_level(LevelNode::Succ(param));
    let max = a.intern_level(LevelNode::Max(succ, LevelId::ZERO));
    let imax = a.intern_level(LevelNode::IMax(param, max));
    let sort = a.intern_sort(imax);
    let var = a.intern_bvar(0);
    let constant = a.intern_const(ax, &[param, max]);
    let nat = a.intern_nat_big(&(BigUint::from(1u32) << 90));
    let string = a.intern_str("证明 λ");
    let app = a.intern_app(constant, nat);
    let proj = a.intern_proj(ind, 2, app);
    let body = a.intern_app(proj, string);
    let value = a.intern_let(binder, sort, body, var, true);
    let lam = a.intern_lam(binder, sort, value, info);
    let ty = a.intern_forall(binder, sort, lam, info);
    let val = if right { a.intern_mdata(lam) } else { lam };
    let lp = || vec![u].into_boxed_slice();
    let mut ordinary = vec![
        Decl::Axiom {
            name: ax,
            level_params: lp(),
            ty,
            is_unsafe: false,
        },
        Decl::Definition {
            name: def,
            level_params: lp(),
            ty,
            val,
            hints: ReducibilityHints::Regular(9),
            safety: DefinitionSafety::Safe,
            all: vec![def].into(),
        },
        Decl::Theorem {
            name: thm,
            level_params: lp(),
            ty,
            val,
            all: vec![thm].into(),
        },
        Decl::Opaque {
            name: opaque,
            level_params: lp(),
            ty,
            val,
            all: vec![opaque].into(),
            is_unsafe: true,
        },
        Decl::Quot {
            name: quot,
            level_params: lp(),
            ty,
            kind: QuotKind::Ind,
        },
    ];
    if right {
        ordinary.reverse()
    }
    for d in ordinary {
        a.push_decl(d);
    }
    a.push_inductive_block(
        vec![InductiveInfo {
            name: ind,
            level_params: lp(),
            ty,
            num_params: 1,
            num_indices: 2,
            all: vec![ind].into(),
            ctors: vec![ctor].into(),
            num_nested: 1,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: true,
        }],
        vec![ConstructorInfo {
            name: ctor,
            level_params: lp(),
            ty,
            indep_ind: ind,
            cidx: 0,
            num_params: 1,
            num_fields: 3,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: rec,
            level_params: lp(),
            ty,
            all: vec![ind].into(),
            num_params: 1,
            num_indices: 2,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecursorRule {
                ctor,
                nfields: 3,
                rhs: val,
            }]
            .into(),
            k: false,
            is_unsafe: false,
        }],
    );
    a
}
#[test]
fn declarations_align_by_name_and_all_expression_forms_agree() {
    let l = fixture(false, "rec");
    let mut r = fixture(true, "rec");
    let name = r.intern_name_str(NameId::ANONYMOUS, "only-on-right");
    let ty = r.intern_sort(LevelId::ZERO);
    r.push_decl(Decl::Axiom {
        name,
        level_params: Box::default(),
        ty,
        is_unsafe: false,
    });
    let report = compare_common_decls(&l, &r).unwrap();
    assert_eq!(
        (
            report.matched_decls,
            report.matched_inductive_blocks,
            report.lhs_only,
            report.rhs_only
        ),
        (8, 1, 0, 1)
    );
    assert_eq!(compare_common_decls(&r, &l).unwrap().lhs_only, 1);
}
#[test]
fn reports_exact_differing_declaration_fields() {
    let l = fixture(false, "rec");
    for (name, field) in [
        ("def", "hints"),
        ("def", "safety"),
        ("rec", "is_k"),
        ("rec", "rules[0].rhs"),
        ("rec", "rules[0].ctor"),
        ("ax", "level_params"),
        ("opaque", "is_unsafe"),
        ("C", "num_fields"),
        ("I", "num_nested"),
        ("quot", "quot.kind"),
    ] {
        let mut r = fixture(true, "rec");
        let n = r.intern_name_str(NameId::ANONYMOUS, name);
        let id = r.get_decl_id(n).unwrap();
        let other = r.intern_nat_u64(99);
        match (&mut r.decls[id.0 as usize], field) {
            (Decl::Definition { hints, .. }, "hints") => *hints = ReducibilityHints::Opaque,
            (Decl::Definition { safety, .. }, "safety") => *safety = DefinitionSafety::Partial,
            (Decl::Recursor(v), "is_k") => v.k = true,
            (Decl::Recursor(v), "rules[0].rhs") => v.rules[0].rhs = other,
            (Decl::Recursor(v), "rules[0].ctor") => v.rules[0].ctor = NameId::ANONYMOUS,
            (Decl::Axiom { level_params, .. }, _) => *level_params = Box::default(),
            (Decl::Opaque { is_unsafe, .. }, _) => *is_unsafe = false,
            (Decl::Constructor(v), _) => v.num_fields = 0,
            (Decl::Inductive(v), _) => v.num_nested = 0,
            (Decl::Quot { kind, .. }, _) => *kind = QuotKind::Lift,
            _ => unreachable!(),
        }
        let e = compare_common_decls(&l, &r).unwrap_err();
        assert_eq!((e.declaration.as_str(), e.field.as_str()), (name, field));
    }
    let mut r = fixture(true, "rec");
    r.inductive_blocks.clear();
    assert_eq!(
        compare_common_decls(&l, &r).unwrap_err().field,
        "block.members"
    );
}
#[test]
fn name_components_do_not_collide_in_display_form() {
    let mut a = GlobalArena::new();
    let mut b = GlobalArena::new();
    let x = a.intern_name_num(NameId::ANONYMOUS, 7);
    let y = b.intern_name_str(NameId::ANONYMOUS, "7");
    let dot = a.intern_name_str(NameId::ANONYMOUS, "A.B");
    let parent = b.intern_name_str(NameId::ANONYMOUS, "A");
    let path = b.intern_name_str(parent, "B");
    for (l, r) in [(x, y), (dot, path)] {
        assert_eq!(a.format_name(l), b.format_name(r));
        assert!(!name_equiv(&a, l, &b, r));
        let at = a.intern_sort(LevelId::ZERO);
        let bt = b.intern_sort(LevelId::ZERO);
        a.push_decl(Decl::Axiom {
            name: l,
            level_params: Box::default(),
            ty: at,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: r,
            level_params: Box::default(),
            ty: bt,
            is_unsafe: false,
        });
    }
    let report = compare_common_decls(&a, &b).unwrap();
    assert_eq!(
        (report.matched_decls, report.lhs_only, report.rhs_only),
        (0, 2, 2)
    );
}
#[test]
fn deep_shared_dags_use_explicit_stacks() {
    fn deep(pad: bool) -> (GlobalArena, NameId, LevelId, ExprId) {
        let mut a = GlobalArena::new();
        if pad {
            a.intern_name_str(NameId::ANONYMOUS, "padding");
            a.intern_bvar(19);
        }
        let mut n = NameId::ANONYMOUS;
        let mut u = LevelId::ZERO;
        let mut e = a.intern_bvar(0);
        for i in 0..30_000 {
            n = a.intern_name_num(n, i);
            u = a.intern_level(LevelNode::Succ(u));
            e = a.intern_app(e, e);
        }
        (a, n, u, e)
    }
    let (a, n, u, e) = deep(false);
    let (b, m, v, f) = deep(true);
    assert!(name_equiv(&a, n, &b, m));
    assert!(level_equiv_struct(&a, u, &b, v));
    assert!(expr_alpha_equiv(&a, e, &b, f));
    assert!(!level_equiv_struct(&a, u, &b, LevelId::ZERO));
}

#[test]
fn same_length_blocks_with_a_one_sided_member_differ() {
    let e =
        compare_common_decls(&fixture(false, "rec"), &fixture(true, "localRecursor")).unwrap_err();
    assert_eq!(
        (e.declaration.as_str(), e.field.as_str()),
        ("I", "block.members")
    );
}
