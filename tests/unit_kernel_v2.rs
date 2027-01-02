//! Unit and regression tests for the unified single-value-domain `kernel` engine.

use sieve::arena::intern::{ExprInput, GlobalArena};
use sieve::kernel::decl::{check_arena_chunk_parallel, topo_sort_olean_arena, CheckConfig};
use sieve::kernel::{check_arena_v2, CheckPolicy, StreamingV2Session};
use sieve::parse::ndjson::parse_ndjson;
use sieve::types::{
    BinderInfo, Decl, DefinitionSafety, ExprId, KernelOutcome, LevelId, LevelNode, NameId,
    ReducibilityHints,
};

fn build_deep_right_app_arena(depth: usize) -> GlobalArena {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));

    let a_name = arena.intern_name_str(NameId::ANONYMOUS, "A");
    let f_name = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let x_name = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let deep_name = arena.intern_name_str(NameId::ANONYMOUS, "deepApp");
    let b_name = arena.intern_name_str(NameId::ANONYMOUS, "v");

    let a_const = arena.intern_expr(ExprInput::Const {
        name: a_name,
        levels: &[],
    });
    let f_const = arena.intern_expr(ExprInput::Const {
        name: f_name,
        levels: &[],
    });
    let x_const = arena.intern_expr(ExprInput::Const {
        name: x_name,
        levels: &[],
    });
    let f_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: a_const,
        body: a_const,
        binder_info: BinderInfo::Default,
    });

    arena.push_decl(Decl::Axiom {
        name: a_name,
        level_params: Box::new([]),
        ty: type0,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: f_name,
        level_params: Box::new([]),
        ty: f_ty,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: x_name,
        level_params: Box::new([]),
        ty: a_const,
        is_unsafe: false,
    });

    let mut cur = x_const;
    for _ in 0..depth {
        cur = arena.intern_expr(ExprInput::App {
            fn_id: f_const,
            arg_id: cur,
        });
    }
    let _ = prop;
    arena.push_decl(Decl::Definition {
        name: deep_name,
        level_params: Box::new([]),
        ty: a_const,
        val: cur,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([deep_name]),
    });
    arena.finalize_readonly();
    arena
}

fn build_deep_let_chain_arena(depth: usize) -> GlobalArena {
    let mut arena = GlobalArena::new();
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));
    let a_name = arena.intern_name_str(NameId::ANONYMOUS, "A");
    let x_name = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let d_name = arena.intern_name_str(NameId::ANONYMOUS, "deepLet");
    let b_name = arena.intern_name_str(NameId::ANONYMOUS, "v");

    let a_const = arena.intern_expr(ExprInput::Const {
        name: a_name,
        levels: &[],
    });
    let x_const = arena.intern_expr(ExprInput::Const {
        name: x_name,
        levels: &[],
    });
    arena.push_decl(Decl::Axiom {
        name: a_name,
        level_params: Box::new([]),
        ty: type0,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: x_name,
        level_params: Box::new([]),
        ty: a_const,
        is_unsafe: false,
    });

    let mut body = arena.intern_expr(ExprInput::BVar(0));
    for _ in 0..depth {
        body = arena.intern_expr(ExprInput::LetE {
            binder_name: b_name,
            ty: a_const,
            value: x_const,
            body,
            non_dep: false,
        });
    }
    let val = arena.intern_expr(ExprInput::LetE {
        binder_name: b_name,
        ty: a_const,
        value: x_const,
        body,
        non_dep: false,
    });
    arena.push_decl(Decl::Definition {
        name: d_name,
        level_params: Box::new([]),
        ty: a_const,
        val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([d_name]),
    });
    arena.finalize_readonly();
    arena
}

#[test]
fn deep_right_app_and_let_chain_succeed_on_small_1mib_stack() {
    let app_arena = build_deep_right_app_arena(2000);
    let let_arena = build_deep_let_chain_arena(2000);

    let handle = std::thread::Builder::new()
        .name("small-stack-v2".to_string())
        .stack_size(1024 * 1024)
        .spawn(move || {
            let cfg = CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 0,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            };
            let (out1, _) = check_arena_v2(&app_arena, cfg);
            assert!(
                matches!(out1, KernelOutcome::Accepted),
                "deep right App failed on 1 MiB stack: {out1:?}"
            );
            let (out2, _) = check_arena_v2(&let_arena, cfg);
            assert!(
                matches!(out2, KernelOutcome::Accepted),
                "deep Let chain failed on 1 MiB stack: {out2:?}"
            );
        })
        .expect("spawn 1 MiB thread");
    handle.join().expect("1 MiB thread panicked or overflowed");
}

#[test]
fn differential_v1_v2_on_ndjson_valid_and_invalid_cases() {
    let valid_ndjson = br#"{"meta":{"format":{"version":"3.1.0"}}}
{"in":1,"str":{"pre":0,"str":"u"}}
{"in":2,"str":{"pre":0,"str":"id"}}
{"in":3,"str":{"pre":0,"str":"alpha"}}
{"in":4,"str":{"pre":0,"str":"x"}}
{"il":1,"param":1}
{"ie":0,"sort":1}
{"ie":1,"bvar":0}
{"ie":2,"bvar":1}
{"ie":3,"forallE":{"name":4,"type":1,"body":2,"binderInfo":"default"}}
{"ie":4,"forallE":{"name":3,"type":0,"body":3,"binderInfo":"implicit"}}
{"ie":5,"lam":{"name":4,"type":1,"body":1,"binderInfo":"default"}}
{"ie":6,"lam":{"name":3,"type":0,"body":5,"binderInfo":"implicit"}}
{"def":{"all":[2],"hints":{"regular":1},"levelParams":[1],"name":2,"safety":"safe","type":4,"value":6}}
"#;

    let mut valid_arena = parse_ndjson(valid_ndjson).expect("parse valid ndjson");
    valid_arena.finalize_readonly();
    let cfg = CheckConfig::default();
    let (v1_out, _) = check_arena_chunk_parallel(&valid_arena, cfg);
    let (v2_out, _) = check_arena_v2(&valid_arena, cfg);
    assert!(matches!(v1_out, KernelOutcome::Accepted));
    assert!(matches!(v2_out, KernelOutcome::Accepted));

    // Reject a theorem whose type is Type (not Prop) identically in v1 and v2.
    let bad_thm_ndjson = br#"{"meta":{"format":{"version":"3.1.0"}}}
{"in":1,"str":{"pre":0,"str":"badThm"}}
{"il":1,"succ":0}
{"ie":0,"sort":0}
{"ie":1,"sort":1}
{"thm":{"all":[1],"levelParams":[],"name":1,"type":1,"value":0}}
"#;
    let mut bad_arena = parse_ndjson(bad_thm_ndjson).expect("parse bad ndjson");
    bad_arena.finalize_readonly();
    let (v1_bad, _) = check_arena_chunk_parallel(&bad_arena, cfg);
    let (v2_bad, _) = check_arena_v2(&bad_arena, cfg);
    assert!(matches!(v1_bad, KernelOutcome::Rejected(_)));
    assert!(matches!(v2_bad, KernelOutcome::Rejected(_)));
}

#[test]
fn decline_axiom_respects_earlier_rejection_precedence() {
    // Invalid declaration BEFORE Lean.trustCompiler must reject (exit 1), not decline (exit 2).
    let mut arena = GlobalArena::new();
    let prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));
    let bad_name = arena.intern_name_str(NameId::ANONYMOUS, "badThm");
    let lean_ns = arena.intern_name_str(NameId::ANONYMOUS, "Lean");
    let trust = arena.intern_name_str(lean_ns, "trustCompiler");

    arena.push_decl(Decl::Theorem {
        name: bad_name,
        level_params: Box::new([]),
        ty: type0,
        val: prop,
        all: Box::new([bad_name]),
    });
    arena.push_decl(Decl::Axiom {
        name: trust,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    arena.finalize_readonly();
    let (out, _) = check_arena_v2(&arena, CheckConfig::default());
    assert!(
        matches!(out, KernelOutcome::Rejected(_)),
        "expected Rejected before Declined, got {out:?}"
    );
    let _ = ExprId::INVALID;
}

#[test]
fn compiler_partial_two_pass_and_isolation_matches_v1() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));
    let p_name = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let hp_name = arena.intern_name_str(NameId::ANONYMOUS, "hp");
    let foo_ns = arena.intern_name_str(NameId::ANONYMOUS, "foo");
    let partial1 = arena.intern_name_str(foo_ns, "_unsafe_rec");
    let partial2 = arena.intern_name_str(NameId::ANONYMOUS, "selfRec");
    let later_logical = arena.intern_name_str(NameId::ANONYMOUS, "laterLogical");

    let p_const = arena.intern_expr(ExprInput::Const {
        name: p_name,
        levels: &[],
    });
    let hp_const = arena.intern_expr(ExprInput::Const {
        name: hp_name,
        levels: &[],
    });
    let partial2_const = arena.intern_expr(ExprInput::Const {
        name: partial2,
        levels: &[],
    });
    let partial1_const = arena.intern_expr(ExprInput::Const {
        name: partial1,
        levels: &[],
    });

    arena.push_decl(Decl::Axiom {
        name: p_name,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: hp_name,
        level_params: Box::new([]),
        ty: p_const,
        is_unsafe: false,
    });
    // Compiler partial 1 (`_unsafe_rec`) references compiler partial 2 declared later.
    arena.push_decl(Decl::Definition {
        name: partial1,
        level_params: Box::new([]),
        ty: p_const,
        val: partial2_const,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Partial,
        all: Box::new([partial1]),
    });
    // Compiler partial 2 (self-referential `Partial`) references itself and partial 1.
    arena.push_decl(Decl::Definition {
        name: partial2,
        level_params: Box::new([]),
        ty: p_const,
        val: partial2_const,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Partial,
        all: Box::new([partial2]),
    });
    // Logical declaration declared AFTER partials: does NOT reference them -> valid.
    arena.push_decl(Decl::Definition {
        name: later_logical,
        level_params: Box::new([]),
        ty: p_const,
        val: hp_const,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([later_logical]),
    });
    arena.finalize_readonly();

    let cfg = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 0,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let (v1_out, v1_stats) = check_arena_chunk_parallel(&arena, cfg);
    let (v2_out, v2_stats) = check_arena_v2(&arena, cfg);
    assert!(matches!(v1_out, KernelOutcome::Accepted), "v1: {v1_out:?}");
    assert!(matches!(v2_out, KernelOutcome::Accepted), "v2: {v2_out:?}");
    assert_eq!(v1_stats.safe_checked, v2_stats.safe_checked);
    assert_eq!(v2_stats.safe_checked, 5);

    // Logical declaration referencing a compiler partial MUST be rejected.
    let mut bad_logical = GlobalArena::new();
    let prop2 = bad_logical.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let p2 = bad_logical.intern_name_str(NameId::ANONYMOUS, "P");
    let foo2 = bad_logical.intern_name_str(NameId::ANONYMOUS, "foo");
    let rec2 = bad_logical.intern_name_str(foo2, "_unsafe_rec");
    let bad_def = bad_logical.intern_name_str(NameId::ANONYMOUS, "badLogical");
    let p2_c = bad_logical.intern_expr(ExprInput::Const {
        name: p2,
        levels: &[],
    });
    let rec2_c = bad_logical.intern_expr(ExprInput::Const {
        name: rec2,
        levels: &[],
    });
    bad_logical.push_decl(Decl::Axiom {
        name: p2,
        level_params: Box::new([]),
        ty: prop2,
        is_unsafe: false,
    });
    bad_logical.push_decl(Decl::Definition {
        name: rec2,
        level_params: Box::new([]),
        ty: p2_c,
        val: rec2_c,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Partial,
        all: Box::new([rec2]),
    });
    bad_logical.push_decl(Decl::Definition {
        name: bad_def,
        level_params: Box::new([]),
        ty: p2_c,
        val: rec2_c,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([bad_def]),
    });
    bad_logical.finalize_readonly();
    let (bad_v1, _) = check_arena_chunk_parallel(&bad_logical, cfg);
    let (bad_v2, _) = check_arena_v2(&bad_logical, cfg);
    assert!(matches!(bad_v1, KernelOutcome::Rejected(_)));
    assert!(matches!(bad_v2, KernelOutcome::Rejected(_)));

    // Ill-typed compiler partial body MUST be rejected in Pass 2.
    let mut bad_partial = GlobalArena::new();
    let prop3 = bad_partial.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let lvl3 = bad_partial.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type3 = bad_partial.intern_expr(ExprInput::Sort(lvl3));
    let p3 = bad_partial.intern_name_str(NameId::ANONYMOUS, "P");
    let foo3 = bad_partial.intern_name_str(NameId::ANONYMOUS, "foo");
    let rec3 = bad_partial.intern_name_str(foo3, "_unsafe_rec");
    let p3_c = bad_partial.intern_expr(ExprInput::Const {
        name: p3,
        levels: &[],
    });
    bad_partial.push_decl(Decl::Axiom {
        name: p3,
        level_params: Box::new([]),
        ty: prop3,
        is_unsafe: false,
    });
    bad_partial.push_decl(Decl::Definition {
        name: rec3,
        level_params: Box::new([]),
        ty: p3_c,
        val: type3,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Partial,
        all: Box::new([rec3]),
    });
    bad_partial.finalize_readonly();
    let (bp_v2, _) = check_arena_v2(&bad_partial, cfg);
    assert!(
        matches!(bp_v2, KernelOutcome::Rejected(_)),
        "ill-typed compiler partial must be rejected: {bp_v2:?}"
    );
    let _ = (type0, partial1_const);
}

#[test]
fn streaming_v2_session_multi_wave_theorems_and_rollback() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let p_name = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let hp_name = arena.intern_name_str(NameId::ANONYMOUS, "hp");
    let thm1_name = arena.intern_name_str(NameId::ANONYMOUS, "thm1");
    let thm2_name = arena.intern_name_str(NameId::ANONYMOUS, "thm2");

    let p_const = arena.intern_expr(ExprInput::Const {
        name: p_name,
        levels: &[],
    });
    let hp_const = arena.intern_expr(ExprInput::Const {
        name: hp_name,
        levels: &[],
    });

    // Wave 1 durable: P : Prop, hp : P, thm1 stub (Axiom : P)
    arena.push_decl(Decl::Axiom {
        name: p_name,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: hp_name,
        level_params: Box::new([]),
        ty: p_const,
        is_unsafe: false,
    });
    let thm1_slot = arena.num_decls();
    arena.push_decl(Decl::Axiom {
        name: thm1_name,
        level_params: Box::new([]),
        ty: p_const,
        is_unsafe: false,
    });

    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 0,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let mut session = StreamingV2Session::new(cfg);
    assert!(matches!(
        session.verify_wave_durable(&arena, 0),
        KernelOutcome::Accepted
    ));

    // Wave 1 Phase B/C/D: materialize thm1 above checkpoint, verify, demote & rollback.
    let ckpt = arena.checkpoint();
    let bvar0 = arena.intern_expr(ExprInput::BVar(0));
    let ephemeral_val = arena.intern_expr(ExprInput::LetE {
        binder_name: hp_name,
        ty: p_const,
        value: hp_const,
        body: bvar0,
        non_dep: false,
    });
    arena.decls[thm1_slot] = Decl::Theorem {
        name: thm1_name,
        level_params: Box::new([]),
        ty: p_const,
        val: ephemeral_val,
        all: Box::new([thm1_name]),
    };
    assert!(matches!(
        session.verify_wave_theorems_with_extras(&arena, 0, &[thm1_slot], &[]),
        KernelOutcome::Accepted
    ));
    arena.decls[thm1_slot] = Decl::Axiom {
        name: thm1_name,
        level_params: Box::new([]),
        ty: p_const,
        is_unsafe: false,
    };
    arena.rollback(ckpt);

    // Wave 2 durable + bad theorem body must reject cleanly.
    let wave2_start = arena.num_decls();
    let thm2_slot = arena.num_decls();
    arena.push_decl(Decl::Axiom {
        name: thm2_name,
        level_params: Box::new([]),
        ty: p_const,
        is_unsafe: false,
    });
    assert!(matches!(
        session.verify_wave_durable(&arena, wave2_start),
        KernelOutcome::Accepted
    ));
    let ckpt2 = arena.checkpoint();
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let bad_val = arena.intern_expr(ExprInput::Sort(lvl1));
    arena.decls[thm2_slot] = Decl::Theorem {
        name: thm2_name,
        level_params: Box::new([]),
        ty: p_const,
        val: bad_val,
        all: Box::new([thm2_name]),
    };
    let out = session.verify_wave_theorems_with_extras(&arena, wave2_start, &[thm2_slot], &[]);
    assert!(
        matches!(out, KernelOutcome::Rejected(_)),
        "expected bad wave-2 theorem to reject, got {out:?}"
    );
    arena.rollback(ckpt2);
}

#[test]
fn topo_sort_two_tier_sorts_unsorted_prefix_and_rejects_cycles() {
    // 1. Sorted prefix (A, x) followed by out-of-order (d2 depends on d1, d1 depends on x).
    let mut arena = GlobalArena::new();
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));
    let a_name = arena.intern_name_str(NameId::ANONYMOUS, "A");
    let x_name = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let d1_name = arena.intern_name_str(NameId::ANONYMOUS, "d1");
    let d2_name = arena.intern_name_str(NameId::ANONYMOUS, "d2");
    let a_c = arena.intern_expr(ExprInput::Const {
        name: a_name,
        levels: &[],
    });
    let x_c = arena.intern_expr(ExprInput::Const {
        name: x_name,
        levels: &[],
    });
    let d1_c = arena.intern_expr(ExprInput::Const {
        name: d1_name,
        levels: &[],
    });

    arena.push_decl(Decl::Axiom {
        name: a_name,
        level_params: Box::new([]),
        ty: type0,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: x_name,
        level_params: Box::new([]),
        ty: a_c,
        is_unsafe: false,
    });
    // Push d2 BEFORE d1 so Tier 1 finds first_bad = 2 and Tier 2 reorders [d2, d1] -> [d1, d2].
    arena.push_decl(Decl::Definition {
        name: d2_name,
        level_params: Box::new([]),
        ty: a_c,
        val: d1_c,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([d2_name]),
    });
    arena.push_decl(Decl::Definition {
        name: d1_name,
        level_params: Box::new([]),
        ty: a_c,
        val: x_c,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([d1_name]),
    });

    topo_sort_olean_arena(&mut arena).expect("Tier 2 sort must succeed");
    let names: Vec<NameId> = arena.decls.iter().map(|d| d.name()).collect();
    assert_eq!(names, vec![a_name, x_name, d1_name, d2_name]);

    // Second call must hit Tier 1 fast-path and preserve order identically.
    topo_sort_olean_arena(&mut arena).expect("Tier 1 fast-path must succeed");
    let names2: Vec<NameId> = arena.decls.iter().map(|d| d.name()).collect();
    assert_eq!(names2, vec![a_name, x_name, d1_name, d2_name]);

    arena.finalize_readonly();
    let cfg = CheckConfig::default();
    let (v1_out, _) = check_arena_chunk_parallel(&arena, cfg);
    let (v2_out, _) = check_arena_v2(&arena, cfg);
    assert!(matches!(v1_out, KernelOutcome::Accepted));
    assert!(matches!(v2_out, KernelOutcome::Accepted));

    // 2. Mutual safe cycle must be rejected cleanly by Tier 2.
    let mut cyc = GlobalArena::new();
    let lvl1_c = cyc.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0_c = cyc.intern_expr(ExprInput::Sort(lvl1_c));
    let ca = cyc.intern_name_str(NameId::ANONYMOUS, "A");
    let c1 = cyc.intern_name_str(NameId::ANONYMOUS, "c1");
    let c2 = cyc.intern_name_str(NameId::ANONYMOUS, "c2");
    let ca_e = cyc.intern_expr(ExprInput::Const {
        name: ca,
        levels: &[],
    });
    let c1_e = cyc.intern_expr(ExprInput::Const {
        name: c1,
        levels: &[],
    });
    let c2_e = cyc.intern_expr(ExprInput::Const {
        name: c2,
        levels: &[],
    });
    cyc.push_decl(Decl::Axiom {
        name: ca,
        level_params: Box::new([]),
        ty: type0_c,
        is_unsafe: false,
    });
    cyc.push_decl(Decl::Definition {
        name: c1,
        level_params: Box::new([]),
        ty: ca_e,
        val: c2_e,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([c1]),
    });
    cyc.push_decl(Decl::Definition {
        name: c2,
        level_params: Box::new([]),
        ty: ca_e,
        val: c1_e,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([c2]),
    });
    // `topo_sort_olean_arena` appends any cyclic tail in deterministic original order,
    // and both v1 and v2 checkers must reject the mutual safe cycle.
    topo_sort_olean_arena(&mut cyc).expect("topo_sort appends cyclic tail deterministically");
    let cyc_names: Vec<NameId> = cyc.decls.iter().map(|d| d.name()).collect();
    assert_eq!(cyc_names, vec![ca, c1, c2]);
    cyc.finalize_readonly();
    let (cyc_v1, _) = check_arena_chunk_parallel(&cyc, cfg);
    let (cyc_v2, _) = check_arena_v2(&cyc, cfg);
    assert!(
        matches!(cyc_v1, KernelOutcome::Rejected(_)),
        "v1 must reject safe cycle, got {cyc_v1:?}"
    );
    assert!(
        matches!(cyc_v2, KernelOutcome::Rejected(_)),
        "v2 must reject safe cycle, got {cyc_v2:?}"
    );
}

#[test]
fn mdata_canonical_stripping_matches_v1_in_v2() {
    let mut arena = GlobalArena::new();
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));
    let a_name = arena.intern_name_str(NameId::ANONYMOUS, "A");
    let x_name = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let f_name = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let d_name = arena.intern_name_str(NameId::ANONYMOUS, "mdataDef");
    let b_name = arena.intern_name_str(NameId::ANONYMOUS, "v");

    let a_c = arena.intern_expr(ExprInput::Const {
        name: a_name,
        levels: &[],
    });
    let a_md = arena.intern_expr(ExprInput::MData { inner: a_c });
    let x_c = arena.intern_expr(ExprInput::Const {
        name: x_name,
        levels: &[],
    });
    let x_md = arena.intern_expr(ExprInput::MData { inner: x_c });
    let f_c = arena.intern_expr(ExprInput::Const {
        name: f_name,
        levels: &[],
    });
    let f_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: a_md,
        body: a_md,
        binder_info: BinderInfo::Default,
    });
    let app_md = arena.intern_expr(ExprInput::App {
        fn_id: f_c,
        arg_id: x_md,
    });
    let bvar0 = arena.intern_expr(ExprInput::BVar(0));
    let bvar0_md = arena.intern_expr(ExprInput::MData { inner: bvar0 });
    let let_md = arena.intern_expr(ExprInput::LetE {
        binder_name: b_name,
        ty: a_md,
        value: app_md,
        body: bvar0_md,
        non_dep: false,
    });

    arena.push_decl(Decl::Axiom {
        name: a_name,
        level_params: Box::new([]),
        ty: type0,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: x_name,
        level_params: Box::new([]),
        ty: a_c,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: f_name,
        level_params: Box::new([]),
        ty: f_ty,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Definition {
        name: d_name,
        level_params: Box::new([]),
        ty: a_md,
        val: let_md,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([d_name]),
    });
    arena.finalize_readonly();

    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 0,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let (v1_out, _) = check_arena_chunk_parallel(&arena, cfg);
    let (v2_out, _) = check_arena_v2(&arena, cfg);
    assert!(matches!(v1_out, KernelOutcome::Accepted));
    assert!(matches!(v2_out, KernelOutcome::Accepted));
}

#[test]
fn lam_dom_mismatch_fn_expected_and_quot_lift_reduction() {
    use sieve::types::{ConstructorInfo, InductiveInfo, QuotKind, RecursorInfo, RecursorRule};

    // 1. Lambda domain mismatch: `theorem bad : P -> P := fun (x : Q) => x` -> LAM_DOM_MISMATCH
    {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let b0 = a.intern_bvar(0);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let np = a.intern_name_str(NameId::ANONYMOUS, "P");
        let nq = a.intern_name_str(NameId::ANONYMOUS, "Q");
        let nbad = a.intern_name_str(NameId::ANONYMOUS, "bad_lam");
        let ep = a.intern_const(np, &[]);
        let eq = a.intern_const(nq, &[]);
        a.push_decl(Decl::Axiom {
            name: np,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nq,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let ty = a.intern_forall(nx, ep, ep, BinderInfo::Default);
        let val = a.intern_lam(nx, eq, b0, BinderInfo::Default);
        a.push_decl(Decl::Theorem {
            name: nbad,
            level_params: Box::new([]),
            ty,
            val,
            all: Box::new([nbad]),
        });
        a.finalize_readonly();
        let (out, _) = check_arena_v2(&a, CheckConfig::default());
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "LAM_DOM_MISMATCH"),
            "expected LAM_DOM_MISMATCH, got {out:?}"
        );
    }

    // 2. Non-function application: `theorem bad_app : P := p p` -> FUNCTION_EXPECTED
    {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let np = a.intern_name_str(NameId::ANONYMOUS, "P");
        let nh = a.intern_name_str(NameId::ANONYMOUS, "hp");
        let nbad = a.intern_name_str(NameId::ANONYMOUS, "bad_app");
        let ep = a.intern_const(np, &[]);
        let eh = a.intern_const(nh, &[]);
        a.push_decl(Decl::Axiom {
            name: np,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nh,
            level_params: Box::new([]),
            ty: ep,
            is_unsafe: false,
        });
        let app = a.intern_app(eh, eh);
        a.push_decl(Decl::Theorem {
            name: nbad,
            level_params: Box::new([]),
            ty: ep,
            val: app,
            all: Box::new([nbad]),
        });
        a.finalize_readonly();
        let (out, _) = check_arena_v2(&a, CheckConfig::default());
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "FUNCTION_EXPECTED"),
            "expected FUNCTION_EXPECTED, got {out:?}"
        );
    }

    // 3. `Quot.lift` computation on `Quot.mk` in `Type 0`:
    //    `Eq.{1} A (Quot.lift.{1,1} A r A (fun x => x) resp (Quot.mk.{1} A r a)) a := Eq.refl.{1} A a`
    {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let nv = a.intern_name_str(NameId::ANONYMOUS, "v");
        let nu1 = a.intern_name_str(NameId::ANONYMOUS, "u_1");
        let lu = a.intern_level(LevelNode::Param(nu));
        let lv = a.intern_level(LevelNode::Param(nv));
        let lu1 = a.intern_level(LevelNode::Param(nu1));
        let su = a.intern_sort(lu);
        let sv = a.intern_sort(lv);
        let su1 = a.intern_sort(lu1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);
        let b5 = a.intern_bvar(5);
        let mk_pi = |a: &mut GlobalArena, doms: &[ExprId], mut ret: ExprId| {
            for &d in doms.iter().rev() {
                ret = a.intern_forall(nx, d, ret, BinderInfo::Default);
            }
            ret
        };
        let mk_lam = |a: &mut GlobalArena, doms: &[ExprId], mut body: ExprId| {
            for &d in doms.iter().rev() {
                body = a.intern_lam(nx, d, body, BinderInfo::Default);
            }
            body
        };
        let mk_app = |a: &mut GlobalArena, mut f: ExprId, args: &[ExprId]| {
            for &x in args {
                f = a.intern_app(f, x);
            }
            f
        };

        // Eq inductive
        let neq = a.intern_name_str(NameId::ANONYMOUS, "Eq");
        let nrefl = a.intern_name_str(neq, "refl");
        let neqrec = a.intern_name_str(neq, "rec");
        let equ = a.intern_const(neq, &[lu]);
        let reflu = a.intern_const(nrefl, &[lu]);
        let eq_ty = mk_pi(&mut a, &[su, b0, b1], prop);
        let refl_ret = mk_app(&mut a, equ, &[b1, b0, b0]);
        let refl_ty = mk_pi(&mut a, &[su, b0], refl_ret);
        let eq_mot_eq = mk_app(&mut a, equ, &[b2, b1, b0]);
        let eq_mot = mk_pi(&mut a, &[b1, eq_mot_eq], su1);
        let eq_min_refl = mk_app(&mut a, reflu, &[b2, b1]);
        let eq_min = mk_app(&mut a, b0, &[b1, eq_min_refl]);
        let eq_maj = mk_app(&mut a, equ, &[b4, b3, b0]);
        let eq_ret = mk_app(&mut a, b3, &[b1, b0]);
        let eq_rec_ty = mk_pi(&mut a, &[su, b0, eq_mot, eq_min, b3, eq_maj], eq_ret);
        let eq_rhs = mk_lam(&mut a, &[su, b0, eq_mot, eq_min], b0);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: neq,
                level_params: Box::new([nu]),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: Box::new([neq]),
                ctors: Box::new([nrefl]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: nrefl,
                level_params: Box::new([nu]),
                ty: refl_ty,
                indep_ind: neq,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: neqrec,
                level_params: Box::new([nu1, nu]),
                ty: eq_rec_ty,
                all: Box::new([neq]),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: nrefl,
                    nfields: 0,
                    rhs: eq_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );

        // Quot, Quot.mk, Quot.lift
        let nq = a.intern_name_str(NameId::ANONYMOUS, "Quot");
        let nqmk = a.intern_name_str(nq, "mk");
        let nqlift = a.intern_name_str(nq, "lift");
        let qu = a.intern_const(nq, &[lu]);
        let eqv = a.intern_const(neq, &[lv]);
        let rel = mk_pi(&mut a, &[b0, b1], prop);
        let q_ty = mk_pi(&mut a, &[su, rel], su);
        let qmk_ret = mk_app(&mut a, qu, &[b2, b1]);
        let qmk_ty = mk_pi(&mut a, &[su, rel, b1], qmk_ret);
        let f_ty = mk_pi(&mut a, &[b2], b1);
        let r_xy = mk_app(&mut a, b4, &[b1, b0]);
        let fx = mk_app(&mut a, b3, &[b2]);
        let fy = mk_app(&mut a, b3, &[b1]);
        let eq_fx_fy = mk_app(&mut a, eqv, &[b4, fx, fy]);
        let resp_ty = mk_pi(&mut a, &[b3, b4, r_xy], eq_fx_fy);
        let q_ar = mk_app(&mut a, qu, &[b4, b3]);
        let qlift_ty = mk_pi(&mut a, &[su, rel, sv, f_ty, resp_ty, q_ar], b3);
        a.push_decl(Decl::Quot {
            name: nq,
            level_params: Box::new([nu]),
            ty: q_ty,
            kind: QuotKind::Type,
        });
        a.push_decl(Decl::Quot {
            name: nqmk,
            level_params: Box::new([nu]),
            ty: qmk_ty,
            kind: QuotKind::Ctor,
        });
        a.push_decl(Decl::Quot {
            name: nqlift,
            level_params: Box::new([nu, nv]),
            ty: qlift_ty,
            kind: QuotKind::Lift,
        });

        // Axioms A : Type 0, a0 : A, R : A -> A -> Prop, resp : (x y : A) -> R x y -> Eq A x y
        let na = a.intern_name_str(NameId::ANONYMOUS, "A");
        let na0 = a.intern_name_str(NameId::ANONYMOUS, "a0");
        let nr = a.intern_name_str(NameId::ANONYMOUS, "R");
        let nresp = a.intern_name_str(NameId::ANONYMOUS, "resp");
        let nth = a.intern_name_str(NameId::ANONYMOUS, "q_beta");
        let ea = a.intern_const(na, &[]);
        let ea0 = a.intern_const(na0, &[]);
        let er = a.intern_const(nr, &[]);
        let eresp = a.intern_const(nresp, &[]);
        let eq1 = a.intern_const(neq, &[l1]);
        let refl1 = a.intern_const(nrefl, &[l1]);
        let qmk1 = a.intern_const(nqmk, &[l1]);
        let qlift11 = a.intern_const(nqlift, &[l1, l1]);
        let r_ty = mk_pi(&mut a, &[ea, ea], prop);
        let r_b1_b0 = mk_app(&mut a, er, &[b1, b0]);
        let eq_b2_b1 = mk_app(&mut a, eq1, &[ea, b2, b1]);
        let resp_ax_ty = mk_pi(&mut a, &[ea, ea, r_b1_b0], eq_b2_b1);
        a.push_decl(Decl::Axiom {
            name: na,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: na0,
            level_params: Box::new([]),
            ty: ea,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nr,
            level_params: Box::new([]),
            ty: r_ty,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nresp,
            level_params: Box::new([]),
            ty: resp_ax_ty,
            is_unsafe: false,
        });
        let id_a = mk_lam(&mut a, &[ea], b0);
        let mk_a0 = mk_app(&mut a, qmk1, &[ea, er, ea0]);
        let lift_a0 = mk_app(&mut a, qlift11, &[ea, er, ea, id_a, eresp, mk_a0]);
        let th_ty = mk_app(&mut a, eq1, &[ea, lift_a0, ea0]);
        let th_val = mk_app(&mut a, refl1, &[ea, ea0]);
        a.push_decl(Decl::Theorem {
            name: nth,
            level_params: Box::new([]),
            ty: th_ty,
            val: th_val,
            all: Box::new([nth]),
        });
        a.finalize_readonly();
        let _ = b5;
        let (out, _) = check_arena_v2(&a, CheckConfig::default());
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "Quot.lift reduction on Quot.mk must succeed, got {out:?}"
        );
    }
}

#[test]
fn v2_guard_level_app_and_quot_arity() {
    use sieve::types::{ConstructorInfo, InductiveInfo, QuotKind, RecursorInfo, RecursorRule};

    // 1. Undeclared level parameter inside a polymorphic declaration (`level_params = [u]`, body uses `v`).
    {
        let mut a = GlobalArena::new();
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let nv = a.intern_name_str(NameId::ANONYMOUS, "v");
        let lv = a.intern_level(LevelNode::Param(nv));
        let sv = a.intern_sort(lv);
        let nbad = a.intern_name_str(NameId::ANONYMOUS, "bad_lvl");
        a.push_decl(Decl::Axiom {
            name: nbad,
            level_params: Box::new([nu]),
            ty: sv,
            is_unsafe: false,
        });
        a.finalize_readonly();
        let (out, _) = check_arena_v2(&a, CheckConfig::default());
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "UNDECLARED_LEVEL_PARAM"),
            "undeclared param v under [u] must reject, got {out:?}"
        );
    }

    // 2. Application argument type mismatch: `f : P -> P, hq : Q |- f hq : P` must reject.
    {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let np = a.intern_name_str(NameId::ANONYMOUS, "P");
        let nq = a.intern_name_str(NameId::ANONYMOUS, "Q");
        let nf = a.intern_name_str(NameId::ANONYMOUS, "f");
        let nhq = a.intern_name_str(NameId::ANONYMOUS, "hq");
        let nbad = a.intern_name_str(NameId::ANONYMOUS, "bad_arg");
        let ep = a.intern_const(np, &[]);
        let eq = a.intern_const(nq, &[]);
        let ef = a.intern_const(nf, &[]);
        let ehq = a.intern_const(nhq, &[]);
        let f_ty = a.intern_forall(nx, ep, ep, BinderInfo::Default);
        a.push_decl(Decl::Axiom {
            name: np,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nq,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nf,
            level_params: Box::new([]),
            ty: f_ty,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nhq,
            level_params: Box::new([]),
            ty: eq,
            is_unsafe: false,
        });
        let call = a.intern_app(ef, ehq);
        a.push_decl(Decl::Theorem {
            name: nbad,
            level_params: Box::new([]),
            ty: ep,
            val: call,
            all: Box::new([nbad]),
        });
        a.finalize_readonly();
        let (out, _) = check_arena_v2(&a, CheckConfig::default());
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "ill-typed app argument must reject, got {out:?}"
        );

        // 2b. Non-Const head (Local `f : P -> P`) application mismatch exercises the generic
        //     `self.pi(ty)` loop in `infer_app::<true>` alongside the `Val::Const` fast path.
        let mut a2 = GlobalArena::new();
        let prop2 = a2.intern_sort(LevelId::ZERO);
        let nx2 = a2.intern_name_str(NameId::ANONYMOUS, "x");
        let nf2 = a2.intern_name_str(NameId::ANONYMOUS, "f");
        let np2 = a2.intern_name_str(NameId::ANONYMOUS, "P");
        let nq2 = a2.intern_name_str(NameId::ANONYMOUS, "Q");
        let nhq2 = a2.intern_name_str(NameId::ANONYMOUS, "hq");
        let nbad2 = a2.intern_name_str(NameId::ANONYMOUS, "bad_local_arg");
        let ep2 = a2.intern_const(np2, &[]);
        let eq2 = a2.intern_const(nq2, &[]);
        let ehq2 = a2.intern_const(nhq2, &[]);
        let f_ty2 = a2.intern_forall(nx2, ep2, ep2, BinderInfo::Default);
        let b0 = a2.intern_bvar(0);
        let local_call = a2.intern_app(b0, ehq2);
        let lam_val = a2.intern_lam(nf2, f_ty2, local_call, BinderInfo::Default);
        let thm_ty = a2.intern_forall(nf2, f_ty2, ep2, BinderInfo::Default);
        a2.push_decl(Decl::Axiom {
            name: np2,
            level_params: Box::new([]),
            ty: prop2,
            is_unsafe: false,
        });
        a2.push_decl(Decl::Axiom {
            name: nq2,
            level_params: Box::new([]),
            ty: prop2,
            is_unsafe: false,
        });
        a2.push_decl(Decl::Axiom {
            name: nhq2,
            level_params: Box::new([]),
            ty: eq2,
            is_unsafe: false,
        });
        a2.push_decl(Decl::Theorem {
            name: nbad2,
            level_params: Box::new([]),
            ty: thm_ty,
            val: lam_val,
            all: Box::new([nbad2]),
        });
        a2.finalize_readonly();
        let (out2, _) = check_arena_v2(&a2, CheckConfig::default());
        assert!(
            matches!(out2, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "ill-typed non-Const app argument must reject, got {out2:?}"
        );
    }

    // 3. `Quot.{u, v}` with 2 universe parameters (expected 1) must reject with BAD_QUOT_PARAMS.
    {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let nv = a.intern_name_str(NameId::ANONYMOUS, "v");
        let nu1 = a.intern_name_str(NameId::ANONYMOUS, "u_1");
        let lu = a.intern_level(LevelNode::Param(nu));
        let lu1 = a.intern_level(LevelNode::Param(nu1));
        let su = a.intern_sort(lu);
        let su1 = a.intern_sort(lu1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);
        let neq = a.intern_name_str(NameId::ANONYMOUS, "Eq");
        let nrefl = a.intern_name_str(neq, "refl");
        let neqrec = a.intern_name_str(neq, "rec");
        let equ = a.intern_const(neq, &[lu]);
        let reflu = a.intern_const(nrefl, &[lu]);
        let eq_ty = {
            let t = a.intern_forall(nx, b1, prop, BinderInfo::Default);
            let t = a.intern_forall(nx, b0, t, BinderInfo::Default);
            a.intern_forall(nx, su, t, BinderInfo::Default)
        };
        let refl_ret = {
            let t = a.intern_app(equ, b1);
            let t = a.intern_app(t, b0);
            a.intern_app(t, b0)
        };
        let refl_ty = {
            let t = a.intern_forall(nx, b0, refl_ret, BinderInfo::Default);
            a.intern_forall(nx, su, t, BinderInfo::Default)
        };
        let mot_eq = {
            let t = a.intern_app(equ, b2);
            let t = a.intern_app(t, b1);
            a.intern_app(t, b0)
        };
        let mot_ty = {
            let t = a.intern_forall(nx, mot_eq, su1, BinderInfo::Default);
            a.intern_forall(nx, b1, t, BinderInfo::Default)
        };
        let min_refl = {
            let t = a.intern_app(reflu, b2);
            a.intern_app(t, b1)
        };
        let min_ty = {
            let t = a.intern_app(b0, b1);
            a.intern_app(t, min_refl)
        };
        let maj = {
            let t = a.intern_app(equ, b4);
            let t = a.intern_app(t, b3);
            a.intern_app(t, b0)
        };
        let ret = {
            let t = a.intern_app(b3, b1);
            a.intern_app(t, b0)
        };
        let rec_ty = {
            let t = a.intern_forall(nx, maj, ret, BinderInfo::Default);
            let t = a.intern_forall(nx, b3, t, BinderInfo::Default);
            let t = a.intern_forall(nx, min_ty, t, BinderInfo::Default);
            let t = a.intern_forall(nx, mot_ty, t, BinderInfo::Default);
            let t = a.intern_forall(nx, b0, t, BinderInfo::Default);
            a.intern_forall(nx, su, t, BinderInfo::Default)
        };
        let rhs = {
            let t = a.intern_lam(nx, min_ty, b0, BinderInfo::Default);
            let t = a.intern_lam(nx, mot_ty, t, BinderInfo::Default);
            let t = a.intern_lam(nx, b0, t, BinderInfo::Default);
            a.intern_lam(nx, su, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: neq,
                level_params: Box::new([nu]),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: Box::new([neq]),
                ctors: Box::new([nrefl]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: nrefl,
                level_params: Box::new([nu]),
                ty: refl_ty,
                indep_ind: neq,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: neqrec,
                level_params: Box::new([nu1, nu]),
                ty: rec_ty,
                all: Box::new([neq]),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: nrefl,
                    nfields: 0,
                    rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );
        let nq = a.intern_name_str(NameId::ANONYMOUS, "Quot");
        let rel = {
            let t = a.intern_forall(nx, b1, prop, BinderInfo::Default);
            a.intern_forall(nx, b0, t, BinderInfo::Default)
        };
        let qty = {
            let t = a.intern_forall(nx, rel, su, BinderInfo::Default);
            a.intern_forall(nx, su, t, BinderInfo::Default)
        };
        a.push_decl(Decl::Quot {
            name: nq,
            level_params: Box::new([nu, nv]), // extra universe param!
            ty: qty,
            kind: QuotKind::Type,
        });
        a.finalize_readonly();
        let (out, _) = check_arena_v2(&a, CheckConfig::default());
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "BAD_QUOT_PARAMS"),
            "Quot with extra universe param must reject with BAD_QUOT_PARAMS, got {out:?}"
        );
    }
}

#[test]
fn v2_guard_struct_eta_and_nested_reduction() {
    use sieve::types::{ConstructorInfo, InductiveInfo, RecursorInfo, RecursorRule};

    let push_eq_bool_true = |a: &mut GlobalArena| {
        let prop = a.intern_sort(LevelId::ZERO);
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let nu1 = a.intern_name_str(NameId::ANONYMOUS, "u_1");
        let lu = a.intern_level(LevelNode::Param(nu));
        let lu1 = a.intern_level(LevelNode::Param(nu1));
        let su = a.intern_sort(lu);
        let su1 = a.intern_sort(lu1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);
        let mk_pi = |a: &mut GlobalArena, doms: &[ExprId], mut ret: ExprId| {
            for &d in doms.iter().rev() {
                ret = a.intern_forall(nx, d, ret, BinderInfo::Default);
            }
            ret
        };
        let mk_lam = |a: &mut GlobalArena, doms: &[ExprId], mut body: ExprId| {
            for &d in doms.iter().rev() {
                body = a.intern_lam(nx, d, body, BinderInfo::Default);
            }
            body
        };
        let mk_app = |a: &mut GlobalArena, mut f: ExprId, args: &[ExprId]| {
            for &x in args {
                f = a.intern_app(f, x);
            }
            f
        };

        // Eq
        let neq = a.intern_name_str(NameId::ANONYMOUS, "Eq");
        let nrefl = a.intern_name_str(neq, "refl");
        let neqrec = a.intern_name_str(neq, "rec");
        let equ = a.intern_const(neq, &[lu]);
        let reflu = a.intern_const(nrefl, &[lu]);
        let eq_ty = mk_pi(a, &[su, b0, b1], prop);
        let refl_ret = mk_app(a, equ, &[b1, b0, b0]);
        let refl_ty = mk_pi(a, &[su, b0], refl_ret);
        let mot_eq = mk_app(a, equ, &[b2, b1, b0]);
        let mot_ty = mk_pi(a, &[b1, mot_eq], su1);
        let min_refl = mk_app(a, reflu, &[b2, b1]);
        let min_ty = mk_app(a, b0, &[b1, min_refl]);
        let maj = mk_app(a, equ, &[b4, b3, b0]);
        let ret = mk_app(a, b3, &[b1, b0]);
        let rec_ty = mk_pi(a, &[su, b0, mot_ty, min_ty, b3, maj], ret);
        let rhs = mk_lam(a, &[su, b0, mot_ty, min_ty], b0);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: neq,
                level_params: Box::new([nu]),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: Box::new([neq]),
                ctors: Box::new([nrefl]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: nrefl,
                level_params: Box::new([nu]),
                ty: refl_ty,
                indep_ind: neq,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: neqrec,
                level_params: Box::new([nu1, nu]),
                ty: rec_ty,
                all: Box::new([neq]),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: nrefl,
                    nfields: 0,
                    rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );

        // True
        let nt = a.intern_name_str(NameId::ANONYMOUS, "True");
        let nti = a.intern_name_str(nt, "intro");
        let ntr = a.intern_name_str(nt, "rec");
        let ct = a.intern_const(nt, &[]);
        let cti = a.intern_const(nti, &[]);
        let t_mot = mk_pi(a, &[ct], su);
        let t_min = a.intern_app(b0, cti);
        let t_ret = a.intern_app(b2, b0);
        let t_rec_ty = mk_pi(a, &[t_mot, t_min, ct], t_ret);
        let t_rhs = mk_lam(a, &[t_mot, t_min], b0);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nt,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nt]),
                ctors: Box::new([nti]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: nti,
                level_params: Box::new([]),
                ty: ct,
                indep_ind: nt,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: ntr,
                level_params: Box::new([nu]),
                ty: t_rec_ty,
                all: Box::new([nt]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: nti,
                    nfields: 0,
                    rhs: t_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );

        // Bool
        let nb = a.intern_name_str(NameId::ANONYMOUS, "Bool");
        let nbt = a.intern_name_str(nb, "true");
        let nbf = a.intern_name_str(nb, "false");
        let nbr = a.intern_name_str(nb, "rec");
        let cb = a.intern_const(nb, &[]);
        let cbt = a.intern_const(nbt, &[]);
        let cbf = a.intern_const(nbf, &[]);
        let b_mot = mk_pi(a, &[cb], su);
        let b_mt = a.intern_app(b0, cbt);
        let b_mf = a.intern_app(b1, cbf);
        let b_ret = a.intern_app(b3, b0);
        let b_rec_ty = mk_pi(a, &[b_mot, b_mt, b_mf, cb], b_ret);
        let b_rhst = mk_lam(a, &[b_mot, b_mt, b_mf], b1);
        let b_rhsf = mk_lam(a, &[b_mot, b_mt, b_mf], b0);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nb,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nb]),
                ctors: Box::new([nbt, nbf]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: nbt,
                    level_params: Box::new([]),
                    ty: cb,
                    indep_ind: nb,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: nbf,
                    level_params: Box::new([]),
                    ty: cb,
                    indep_ind: nb,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: nbr,
                level_params: Box::new([nu]),
                ty: b_rec_ty,
                all: Box::new([nb]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: nbt,
                        nfields: 0,
                        rhs: b_rhst,
                    },
                    RecursorRule {
                        ctor: nbf,
                        nfields: 0,
                        rhs: b_rhsf,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        (neq, nrefl, nt, nb, nbt, nu, l1)
    };

    // 1. Indexed single-ctor Type structure `IdxUnit : Bool -> Type 0 | IdxUnit.mk : IdxUnit Bool.true`
    //    must NOT undergo structure-eta (`IdxUnit.mk =?= x` for axiom `x : IdxUnit Bool.true` rejects!).
    {
        let mut a = GlobalArena::new();
        let (neq, nrefl, _nt, nb, nbt, nu, l1) = push_eq_bool_true(&mut a);
        let type0 = a.intern_sort(l1);
        let lu = a.intern_level(LevelNode::Param(nu));
        let su = a.intern_sort(lu);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b3 = a.intern_bvar(3);
        let cb = a.intern_const(nb, &[]);
        let cbt = a.intern_const(nbt, &[]);
        let eq1 = a.intern_const(neq, &[l1]);
        let refl1 = a.intern_const(nrefl, &[l1]);

        let ni = a.intern_name_str(NameId::ANONYMOUS, "IdxUnit");
        let nmk = a.intern_name_str(ni, "mk");
        let nr = a.intern_name_str(ni, "rec");
        let ci = a.intern_const(ni, &[]);
        let cmk = a.intern_const(nmk, &[]);
        let ind_ty = a.intern_forall(nx, cb, type0, BinderInfo::Default);
        let i_true = a.intern_app(ci, cbt);
        let i_b0 = a.intern_app(ci, b0);
        let mot_ty = {
            let t = a.intern_forall(nx, i_b0, su, BinderInfo::Default);
            a.intern_forall(nx, cb, t, BinderInfo::Default)
        };
        let min_ty = {
            let t = a.intern_app(b0, cbt);
            a.intern_app(t, cmk)
        };
        let i_b0_2 = a.intern_app(ci, b0);
        let rec_ret = {
            let t = a.intern_app(b3, b1);
            a.intern_app(t, b0)
        };
        let rec_ty = {
            let t = a.intern_forall(nx, i_b0_2, rec_ret, BinderInfo::Default);
            let t = a.intern_forall(nx, cb, t, BinderInfo::Default);
            let t = a.intern_forall(nx, min_ty, t, BinderInfo::Default);
            a.intern_forall(nx, mot_ty, t, BinderInfo::Default)
        };
        let rhs = {
            let t = a.intern_lam(nx, min_ty, b0, BinderInfo::Default);
            a.intern_lam(nx, mot_ty, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: ni,
                level_params: Box::new([]),
                ty: ind_ty,
                num_params: 0,
                num_indices: 1,
                all: Box::new([ni]),
                ctors: Box::new([nmk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: nmk,
                level_params: Box::new([]),
                ty: i_true,
                indep_ind: ni,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: nr,
                level_params: Box::new([nu]),
                ty: rec_ty,
                all: Box::new([ni]),
                num_params: 0,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: nmk,
                    nfields: 0,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let nax = a.intern_name_str(NameId::ANONYMOUS, "u_ax");
        let cax = a.intern_const(nax, &[]);
        a.push_decl(Decl::Axiom {
            name: nax,
            level_params: Box::new([]),
            ty: i_true,
            is_unsafe: false,
        });
        let nbad = a.intern_name_str(NameId::ANONYMOUS, "bad_idx_eta");
        let eq_ty = {
            let t = a.intern_app(eq1, i_true);
            let t = a.intern_app(t, cmk);
            a.intern_app(t, cax)
        };
        let eq_val = {
            let t = a.intern_app(refl1, i_true);
            a.intern_app(t, cmk)
        };
        a.push_decl(Decl::Theorem {
            name: nbad,
            level_params: Box::new([]),
            ty: eq_ty,
            val: eq_val,
            all: Box::new([nbad]),
        });
        a.finalize_readonly();
        let (out, _) = check_arena_v2(&a, CheckConfig::default());
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "indexed single-ctor Type must NOT eta-expand, got {out:?}"
        );
    }

    // 2. Prop 1-ctor 1-field structure `PBox : Prop | PBox.mk : True -> PBox` (`k = false`):
    //    `PBox.rec.{1} (fun _ => Bool) (fun _ => Bool.true) h` MUST NOT eta-expand `h` in `iota`!
    {
        let mut a = GlobalArena::new();
        let (neq, nrefl, nt, nb, nbt, nu, l1) = push_eq_bool_true(&mut a);
        let prop = a.intern_sort(LevelId::ZERO);
        let lu = a.intern_level(LevelNode::Param(nu));
        let su = a.intern_sort(lu);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let ct = a.intern_const(nt, &[]);
        let cb = a.intern_const(nb, &[]);
        let cbt = a.intern_const(nbt, &[]);
        let eq1 = a.intern_const(neq, &[l1]);
        let refl1 = a.intern_const(nrefl, &[l1]);

        let npb = a.intern_name_str(NameId::ANONYMOUS, "PBox");
        let npmk = a.intern_name_str(npb, "mk");
        let npr = a.intern_name_str(npb, "rec");
        let cpb = a.intern_const(npb, &[]);
        let cpmk = a.intern_const(npmk, &[]);
        let cpr1 = a.intern_const(npr, &[l1]);
        let mk_ty = a.intern_forall(nx, ct, cpb, BinderInfo::Default);
        let mot_ty = a.intern_forall(nx, cpb, su, BinderInfo::Default);
        let mk_b0 = a.intern_app(cpmk, b0);
        let min_ret = a.intern_app(b1, mk_b0);
        let min_ty = a.intern_forall(nx, ct, min_ret, BinderInfo::Default);
        let rec_ret = a.intern_app(b2, b0);
        let rec_ty = {
            let t = a.intern_forall(nx, cpb, rec_ret, BinderInfo::Default);
            let t = a.intern_forall(nx, min_ty, t, BinderInfo::Default);
            a.intern_forall(nx, mot_ty, t, BinderInfo::Default)
        };
        let rhs_body = a.intern_app(b1, b0);
        let rhs = {
            let t = a.intern_lam(nx, ct, rhs_body, BinderInfo::Default);
            let t = a.intern_lam(nx, min_ty, t, BinderInfo::Default);
            a.intern_lam(nx, mot_ty, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: npb,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([npb]),
                ctors: Box::new([npmk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: npmk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: npb,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: npr,
                level_params: Box::new([nu]),
                ty: rec_ty,
                all: Box::new([npb]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: npmk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let nh = a.intern_name_str(NameId::ANONYMOUS, "h_pbox");
        let ch = a.intern_const(nh, &[]);
        a.push_decl(Decl::Axiom {
            name: nh,
            level_params: Box::new([]),
            ty: cpb,
            is_unsafe: false,
        });
        let mot_val = a.intern_lam(nx, cpb, cb, BinderInfo::Default);
        let min_val = a.intern_lam(nx, ct, cbt, BinderInfo::Default);
        let rec_call = {
            let t = a.intern_app(cpr1, mot_val);
            let t = a.intern_app(t, min_val);
            a.intern_app(t, ch)
        };
        let eq_ty = {
            let t = a.intern_app(eq1, cb);
            let t = a.intern_app(t, rec_call);
            a.intern_app(t, cbt)
        };
        let eq_val = {
            let t = a.intern_app(refl1, cb);
            a.intern_app(t, cbt)
        };
        let nbad = a.intern_name_str(NameId::ANONYMOUS, "bad_prop_iota_eta");
        a.push_decl(Decl::Theorem {
            name: nbad,
            level_params: Box::new([]),
            ty: eq_ty,
            val: eq_val,
            all: Box::new([nbad]),
        });
        a.finalize_readonly();
        let (out, _) = check_arena_v2(&a, CheckConfig::default());
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "Prop structure iota must NOT eta-expand major premise, got {out:?}"
        );
    }

    // 3. Nested inductive hidden behind reducible `abbrev wrapBox (α : Type 0) := Box α`
    //    must reject with `NESTED_BY_REDUCTION`.
    {
        let mut a = GlobalArena::new();
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(LevelNode::Param(nu));
        let su = a.intern_sort(lu);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);

        // `inductive Box (α : Type 0) : Type 0 | Box.mk (v : α) : Box α`
        let nbox = a.intern_name_str(NameId::ANONYMOUS, "Box");
        let nbmk = a.intern_name_str(nbox, "mk");
        let nbrec = a.intern_name_str(nbox, "rec");
        let cbox = a.intern_const(nbox, &[]);
        let cbmk = a.intern_const(nbmk, &[]);
        let box_ty = a.intern_forall(nx, type0, type0, BinderInfo::Default);
        let box_b1 = a.intern_app(cbox, b1);
        let bmk_ty = {
            let t = a.intern_forall(nx, b0, box_b1, BinderInfo::Default);
            a.intern_forall(nx, type0, t, BinderInfo::Default)
        };
        let box_b0 = a.intern_app(cbox, b0);
        let bmot = a.intern_forall(nx, box_b0, su, BinderInfo::Default);
        let bmk_b2_b0 = {
            let t = a.intern_app(cbmk, b2);
            a.intern_app(t, b0)
        };
        let bmin_ret = a.intern_app(b1, bmk_b2_b0);
        let bmin = a.intern_forall(nx, b1, bmin_ret, BinderInfo::Default);
        let box_b2 = a.intern_app(cbox, b2);
        let brec_ret = a.intern_app(b2, b0);
        let brec_ty = {
            let t = a.intern_forall(nx, box_b2, brec_ret, BinderInfo::Default);
            let t = a.intern_forall(nx, bmin, t, BinderInfo::Default);
            let t = a.intern_forall(nx, bmot, t, BinderInfo::Default);
            a.intern_forall(nx, type0, t, BinderInfo::Default)
        };
        let brhs_body = a.intern_app(b1, b0);
        let brhs = {
            let t = a.intern_lam(nx, b2, brhs_body, BinderInfo::Default);
            let t = a.intern_lam(nx, bmin, t, BinderInfo::Default);
            let t = a.intern_lam(nx, bmot, t, BinderInfo::Default);
            a.intern_lam(nx, type0, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nbox,
                level_params: Box::new([]),
                ty: box_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([nbox]),
                ctors: Box::new([nbmk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: nbmk,
                level_params: Box::new([]),
                ty: bmk_ty,
                indep_ind: nbox,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: nbrec,
                level_params: Box::new([nu]),
                ty: brec_ty,
                all: Box::new([nbox]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: nbmk,
                    nfields: 1,
                    rhs: brhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        // `abbrev wrapBox (α : Type 0) : Type 0 := Box α`
        let nwrap = a.intern_name_str(NameId::ANONYMOUS, "wrapBox");
        let cwrap = a.intern_const(nwrap, &[]);
        let wrap_val = a.intern_lam(nx, type0, box_b0, BinderInfo::Default);
        a.push_decl(Decl::Definition {
            name: nwrap,
            level_params: Box::new([]),
            ty: box_ty,
            val: wrap_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([nwrap]),
        });

        // `inductive BadNest : Type 0 | BadNest.mk : wrapBox BadNest -> BadNest`
        let nbn = a.intern_name_str(NameId::ANONYMOUS, "BadNest");
        let nbn_mk = a.intern_name_str(nbn, "mk");
        let nbn_rec = a.intern_name_str(nbn, "rec");
        let nbn_rec1 = a.intern_name_str(nbn, "rec_1");
        let cbn = a.intern_const(nbn, &[]);
        let wrap_bn = a.intern_app(cwrap, cbn);
        let bn_mk_ty = a.intern_forall(nx, wrap_bn, cbn, BinderInfo::Default);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nbn,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nbn]),
                ctors: Box::new([nbn_mk]),
                num_nested: 1,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: nbn_mk,
                level_params: Box::new([]),
                ty: bn_mk_ty,
                indep_ind: nbn,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![
                RecursorInfo {
                    name: nbn_rec,
                    level_params: Box::new([nu]),
                    ty: type0,
                    all: Box::new([nbn]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: nbn_rec1,
                    level_params: Box::new([nu]),
                    ty: type0,
                    all: Box::new([nbn]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([]),
                    k: false,
                    is_unsafe: false,
                },
            ],
        );
        a.finalize_readonly();
        let (out, _) = check_arena_v2(&a, CheckConfig::default());
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "NESTED_BY_REDUCTION"),
            "nested inductive hidden behind abbrev must reject with NESTED_BY_REDUCTION, got {out:?}"
        );
    }
}

/// Regression test for Issue #316 (`con-leche` `ConLeche.Cached.reduceNatI._mutual.eq_def`):
/// 1. At `depth >= NATIVE_DEPTH_LIMIT` (`eq_iter`), speculative congruence must compare
///    arguments of a `Decl::Definition` (`slowMul (id x) 2^32 == slowMul x 2^32`) BEFORE
///    delta-unfolding into a 4.29B-step Peano `Nat.rec` recursion.
/// 2. When speculative congruence fails inside `eq_iter` (`slowMul (id x) 1 == x`),
///    `SpecResume` must cleanly fall back to delta/iota reduction without poisoning caches.
/// 3. Deep nested `Proj` reduction at `depth >= NATIVE_DEPTH_LIMIT` must run iteratively via
///    `reduce_iter` without overflowing the OS stack.
#[test]
fn issue_316_eq_iter_speculative_congruence_and_reduce_iter() {
    use sieve::types::{ConstructorInfo, InductiveInfo, RecursorInfo, RecursorRule};
    let mut arena = GlobalArena::new();
    let prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));
    let lvl_u_name = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lvl_u = arena.intern_level(LevelNode::Param(lvl_u_name));
    let sort_u = arena.intern_expr(ExprInput::Sort(lvl_u));
    let b_name = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = arena.intern_expr(ExprInput::BVar(0));
    let b1 = arena.intern_expr(ExprInput::BVar(1));
    let b2 = arena.intern_expr(ExprInput::BVar(2));
    let b3 = arena.intern_expr(ExprInput::BVar(3));

    // Minimal `Nat` inductive (zero, succ, rec).
    let nat_n = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let zero_n = arena.intern_name_str(nat_n, "zero");
    let succ_n = arena.intern_name_str(nat_n, "succ");
    let nat_rec_n = arena.intern_name_str(nat_n, "rec");
    let nat_c = arena.intern_expr(ExprInput::Const {
        name: nat_n,
        levels: &[],
    });
    let zero_c = arena.intern_expr(ExprInput::Const {
        name: zero_n,
        levels: &[],
    });
    let succ_c = arena.intern_expr(ExprInput::Const {
        name: succ_n,
        levels: &[],
    });
    let nat_to_nat = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_c,
        body: nat_c,
        binder_info: BinderInfo::Default,
    });
    let nat_motive_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_c,
        body: sort_u,
        binder_info: BinderInfo::Default,
    });
    let motive_zero = arena.intern_expr(ExprInput::App {
        fn_id: b0,
        arg_id: zero_c,
    });
    let succ_b1 = arena.intern_expr(ExprInput::App {
        fn_id: succ_c,
        arg_id: b1,
    });
    let motive_succ_n = arena.intern_expr(ExprInput::App {
        fn_id: b3,
        arg_id: succ_b1,
    });
    let motive_n = arena.intern_expr(ExprInput::App {
        fn_id: b2,
        arg_id: b0,
    });
    let ih_arrow = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: motive_n,
        body: motive_succ_n,
        binder_info: BinderInfo::Default,
    });
    let succ_minor_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_c,
        body: ih_arrow,
        binder_info: BinderInfo::Default,
    });
    let motive_target = arena.intern_expr(ExprInput::App {
        fn_id: b3,
        arg_id: b0,
    });
    let rec_ret = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_c,
        body: motive_target,
        binder_info: BinderInfo::Default,
    });
    let rec_t3 = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: succ_minor_ty,
        body: rec_ret,
        binder_info: BinderInfo::Default,
    });
    let rec_t2 = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: motive_zero,
        body: rec_t3,
        binder_info: BinderInfo::Default,
    });
    let nat_rec_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_motive_ty,
        body: rec_t2,
        binder_info: BinderInfo::Implicit,
    });

    // Nat.rec rules:
    // zero: fun m z s => z
    let rule_zero_rhs = {
        let l3 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: succ_minor_ty,
            body: b1,
            binder_info: BinderInfo::Default,
        });
        let l2 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: motive_zero,
            body: l3,
            binder_info: BinderInfo::Default,
        });
        arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_motive_ty,
            body: l2,
            binder_info: BinderInfo::Implicit,
        })
    };
    // succ: fun m z s n => s n (Nat.rec.{u} m z s n)
    let nat_rec_u = arena.intern_expr(ExprInput::Const {
        name: nat_rec_n,
        levels: &[lvl_u],
    });
    let rule_succ_rhs = {
        let r1 = arena.intern_expr(ExprInput::App {
            fn_id: nat_rec_u,
            arg_id: b3,
        });
        let r2 = arena.intern_expr(ExprInput::App {
            fn_id: r1,
            arg_id: b2,
        });
        let r3 = arena.intern_expr(ExprInput::App {
            fn_id: r2,
            arg_id: b1,
        });
        let ih = arena.intern_expr(ExprInput::App {
            fn_id: r3,
            arg_id: b0,
        });
        let s_n = arena.intern_expr(ExprInput::App {
            fn_id: b1,
            arg_id: b0,
        });
        let body = arena.intern_expr(ExprInput::App {
            fn_id: s_n,
            arg_id: ih,
        });
        let l4 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_c,
            body,
            binder_info: BinderInfo::Default,
        });
        let l3 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: succ_minor_ty,
            body: l4,
            binder_info: BinderInfo::Default,
        });
        let l2 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: motive_zero,
            body: l3,
            binder_info: BinderInfo::Default,
        });
        arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_motive_ty,
            body: l2,
            binder_info: BinderInfo::Implicit,
        })
    };

    arena.push_inductive_block(
        vec![InductiveInfo {
            name: nat_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([nat_n]),
            ctors: Box::new([zero_n, succ_n]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: zero_n,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: succ_n,
                level_params: Box::new([]),
                ty: nat_to_nat,
                indep_ind: nat_n,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: nat_rec_n,
            level_params: Box::new([lvl_u_name]),
            ty: nat_rec_ty,
            all: Box::new([nat_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: zero_n,
                    nfields: 0,
                    rhs: rule_zero_rhs,
                },
                RecursorRule {
                    ctor: succ_n,
                    nfields: 1,
                    rhs: rule_succ_rhs,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Simple structure `Box (val : Nat)` for deep `Proj` testing in `reduce_iter`.
    let box_n = arena.intern_name_str(NameId::ANONYMOUS, "Box");
    let box_mk_n = arena.intern_name_str(box_n, "mk");
    let box_rec_n = arena.intern_name_str(box_n, "rec");
    let box_c = arena.intern_expr(ExprInput::Const {
        name: box_n,
        levels: &[],
    });
    let box_mk_c = arena.intern_expr(ExprInput::Const {
        name: box_mk_n,
        levels: &[],
    });
    let box_mk_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_c,
        body: box_c,
        binder_info: BinderInfo::Default,
    });
    let box_motive_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: box_c,
        body: sort_u,
        binder_info: BinderInfo::Default,
    });
    let mk_b0 = arena.intern_expr(ExprInput::App {
        fn_id: box_mk_c,
        arg_id: b0,
    });
    let m_mk_b0 = arena.intern_expr(ExprInput::App {
        fn_id: b1,
        arg_id: mk_b0,
    });
    let box_minor_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_c,
        body: m_mk_b0,
        binder_info: BinderInfo::Default,
    });
    let box_m_t = arena.intern_expr(ExprInput::App {
        fn_id: b2,
        arg_id: b0,
    });
    let box_rec_ret = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: box_c,
        body: box_m_t,
        binder_info: BinderInfo::Default,
    });
    let box_rec_t2 = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: box_minor_ty,
        body: box_rec_ret,
        binder_info: BinderInfo::Default,
    });
    let box_rec_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: box_motive_ty,
        body: box_rec_t2,
        binder_info: BinderInfo::Implicit,
    });
    let box_rule_rhs = {
        let app = arena.intern_expr(ExprInput::App {
            fn_id: b1,
            arg_id: b0,
        });
        let l3 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_c,
            body: app,
            binder_info: BinderInfo::Default,
        });
        let l2 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: box_minor_ty,
            body: l3,
            binder_info: BinderInfo::Default,
        });
        arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: box_motive_ty,
            body: l2,
            binder_info: BinderInfo::Implicit,
        })
    };
    arena.push_inductive_block(
        vec![InductiveInfo {
            name: box_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([box_n]),
            ctors: Box::new([box_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: box_mk_n,
            level_params: Box::new([]),
            ty: box_mk_ty,
            indep_ind: box_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: box_rec_n,
            level_params: Box::new([lvl_u_name]),
            ty: box_rec_ty,
            all: Box::new([box_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: box_mk_n,
                nfields: 1,
                rhs: box_rule_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Equality predicate `EqNat : Nat -> Nat -> Prop` and `EqNat.refl : (a : Nat) -> EqNat a a`.
    let eq_n = arena.intern_name_str(NameId::ANONYMOUS, "EqNat");
    let refl_n = arena.intern_name_str(eq_n, "refl");
    let eq_c = arena.intern_expr(ExprInput::Const {
        name: eq_n,
        levels: &[],
    });
    let refl_c = arena.intern_expr(ExprInput::Const {
        name: refl_n,
        levels: &[],
    });
    let eq_ty = {
        let inner = arena.intern_expr(ExprInput::ForallE {
            binder_name: b_name,
            domain_ty: nat_c,
            body: prop,
            binder_info: BinderInfo::Default,
        });
        arena.intern_expr(ExprInput::ForallE {
            binder_name: b_name,
            domain_ty: nat_c,
            body: inner,
            binder_info: BinderInfo::Default,
        })
    };
    let refl_ty = {
        let e1 = arena.intern_expr(ExprInput::App {
            fn_id: eq_c,
            arg_id: b0,
        });
        let e2 = arena.intern_expr(ExprInput::App {
            fn_id: e1,
            arg_id: b0,
        });
        arena.intern_expr(ExprInput::ForallE {
            binder_name: b_name,
            domain_ty: nat_c,
            body: e2,
            binder_info: BinderInfo::Default,
        })
    };
    arena.push_decl(Decl::Axiom {
        name: eq_n,
        level_params: Box::new([]),
        ty: eq_ty,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: refl_n,
        level_params: Box::new([]),
        ty: refl_ty,
        is_unsafe: false,
    });

    // Rigid wrapper `g : Nat -> Nat`, open constant `x : Nat`, and `idNat : Nat -> Nat := fun n => n`.
    let g_n = arena.intern_name_str(NameId::ANONYMOUS, "g");
    let x_n = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let id_n = arena.intern_name_str(NameId::ANONYMOUS, "idNat");
    let g_c = arena.intern_expr(ExprInput::Const {
        name: g_n,
        levels: &[],
    });
    let x_c = arena.intern_expr(ExprInput::Const {
        name: x_n,
        levels: &[],
    });
    let id_c = arena.intern_expr(ExprInput::Const {
        name: id_n,
        levels: &[],
    });
    let id_val = arena.intern_expr(ExprInput::Lam {
        binder_name: b_name,
        domain_ty: nat_c,
        body: b0,
        binder_info: BinderInfo::Default,
    });
    arena.push_decl(Decl::Axiom {
        name: g_n,
        level_params: Box::new([]),
        ty: nat_to_nat,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: x_n,
        level_params: Box::new([]),
        ty: nat_c,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Definition {
        name: id_n,
        level_params: Box::new([]),
        ty: nat_to_nat,
        val: id_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([id_n]),
    });

    // `slowStep (a b : Nat) : Nat := Nat.rec (fun _ => Nat) zero (fun _ ih => ih) b`
    // Structurally recursive on `b` via `Nat.rec` — unfolding on `b = 2^32` would do 4.29B Peano steps!
    let slow_n = arena.intern_name_str(NameId::ANONYMOUS, "slowStep");
    let slow_c = arena.intern_expr(ExprInput::Const {
        name: slow_n,
        levels: &[],
    });
    let slow_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_name,
        domain_ty: nat_c,
        body: nat_to_nat,
        binder_info: BinderInfo::Default,
    });
    let nat_rec_1 = arena.intern_expr(ExprInput::Const {
        name: nat_rec_n,
        levels: &[lvl1],
    });
    let slow_val = {
        let motive = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_c,
            body: nat_c,
            binder_info: BinderInfo::Default,
        });
        let step_inner = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_c,
            body: b0,
            binder_info: BinderInfo::Default,
        });
        let step = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_c,
            body: step_inner,
            binder_info: BinderInfo::Default,
        });
        let r1 = arena.intern_expr(ExprInput::App {
            fn_id: nat_rec_1,
            arg_id: motive,
        });
        // Base case returns `a` (BVar 1 under `fun a b => ...`) so `slowStep a 1 == a`!
        let r2 = arena.intern_expr(ExprInput::App {
            fn_id: r1,
            arg_id: b1,
        });
        let r3 = arena.intern_expr(ExprInput::App {
            fn_id: r2,
            arg_id: step,
        });
        let r4 = arena.intern_expr(ExprInput::App {
            fn_id: r3,
            arg_id: b0,
        });
        let l2 = arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_c,
            body: r4,
            binder_info: BinderInfo::Default,
        });
        arena.intern_expr(ExprInput::Lam {
            binder_name: b_name,
            domain_ty: nat_c,
            body: l2,
            binder_info: BinderInfo::Default,
        })
    };
    arena.push_decl(Decl::Definition {
        name: slow_n,
        level_params: Box::new([]),
        ty: slow_ty,
        val: slow_val,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([slow_n]),
    });

    let wrap_g = |arena: &mut GlobalArena, mut e: ExprId, n: usize| -> ExprId {
        for _ in 0..n {
            e = arena.intern_expr(ExprInput::App {
                fn_id: g_c,
                arg_id: e,
            });
        }
        e
    };

    // Case 1: Deep (`depth = 120 > NATIVE_DEPTH_LIMIT`) congruence on `slowStep (id x) 2^32 == slowStep x 2^32`.
    let huge_lit = arena.intern_expr(ExprInput::LitNatU64(4_294_967_296));
    let id_x = arena.intern_expr(ExprInput::App {
        fn_id: id_c,
        arg_id: x_c,
    });
    let lhs1_inner = {
        let a = arena.intern_expr(ExprInput::App {
            fn_id: slow_c,
            arg_id: id_x,
        });
        arena.intern_expr(ExprInput::App {
            fn_id: a,
            arg_id: huge_lit,
        })
    };
    let rhs1_inner = {
        let a = arena.intern_expr(ExprInput::App {
            fn_id: slow_c,
            arg_id: x_c,
        });
        arena.intern_expr(ExprInput::App {
            fn_id: a,
            arg_id: huge_lit,
        })
    };
    let lhs1 = wrap_g(&mut arena, lhs1_inner, 120);
    let rhs1 = wrap_g(&mut arena, rhs1_inner, 120);
    let thm1_ty = {
        let e1 = arena.intern_expr(ExprInput::App {
            fn_id: eq_c,
            arg_id: lhs1,
        });
        arena.intern_expr(ExprInput::App {
            fn_id: e1,
            arg_id: rhs1,
        })
    };
    let thm1_val = arena.intern_expr(ExprInput::App {
        fn_id: refl_c,
        arg_id: rhs1,
    });
    let thm1_n = arena.intern_name_str(NameId::ANONYMOUS, "deepSpecCongr");
    arena.push_decl(Decl::Theorem {
        name: thm1_n,
        level_params: Box::new([]),
        ty: thm1_ty,
        val: thm1_val,
        all: Box::new([thm1_n]),
    });

    // Case 2: Deep (`depth = 120`) speculative congruence failure -> falls back to delta/iota (`slowStep (id x) 1 == x`).
    let one_lit = arena.intern_expr(ExprInput::LitNatU64(1));
    let lhs2_inner = {
        let a = arena.intern_expr(ExprInput::App {
            fn_id: slow_c,
            arg_id: id_x,
        });
        arena.intern_expr(ExprInput::App {
            fn_id: a,
            arg_id: one_lit,
        })
    };
    let lhs2 = wrap_g(&mut arena, lhs2_inner, 120);
    let rhs2 = wrap_g(&mut arena, x_c, 120);
    let thm2_ty = {
        let e1 = arena.intern_expr(ExprInput::App {
            fn_id: eq_c,
            arg_id: lhs2,
        });
        arena.intern_expr(ExprInput::App {
            fn_id: e1,
            arg_id: rhs2,
        })
    };
    let thm2_val = arena.intern_expr(ExprInput::App {
        fn_id: refl_c,
        arg_id: rhs2,
    });
    let thm2_n = arena.intern_name_str(NameId::ANONYMOUS, "deepSpecFallback");
    arena.push_decl(Decl::Theorem {
        name: thm2_n,
        level_params: Box::new([]),
        ty: thm2_ty,
        val: thm2_val,
        all: Box::new([thm2_n]),
    });

    // Case 3: Deep `reduce_iter` chain (200 nested `Box.0 (Box.mk ...)` under 120 `g` frames).
    let mut proj_chain = x_c;
    for _ in 0..200 {
        let mk = arena.intern_expr(ExprInput::App {
            fn_id: box_mk_c,
            arg_id: proj_chain,
        });
        proj_chain = arena.intern_expr(ExprInput::Proj {
            struct_name: box_n,
            field_idx: 0,
            struct_expr: mk,
        });
    }
    let lhs3 = wrap_g(&mut arena, proj_chain, 120);
    let thm3_ty = {
        let e1 = arena.intern_expr(ExprInput::App {
            fn_id: eq_c,
            arg_id: lhs3,
        });
        arena.intern_expr(ExprInput::App {
            fn_id: e1,
            arg_id: rhs2,
        })
    };
    let thm3_val = arena.intern_expr(ExprInput::App {
        fn_id: refl_c,
        arg_id: rhs2,
    });
    let thm3_n = arena.intern_name_str(NameId::ANONYMOUS, "deepReduceIterProj");
    arena.push_decl(Decl::Theorem {
        name: thm3_n,
        level_params: Box::new([]),
        ty: thm3_ty,
        val: thm3_val,
        all: Box::new([thm3_n]),
    });

    arena.finalize_readonly();
    let cfg = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 0,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let (v2_out, _) = check_arena_v2(&arena, cfg);
    assert!(
        matches!(v2_out, KernelOutcome::Accepted),
        "expected Issue #316 regression cases to accept in kernel_v2, got {v2_out:?}"
    );
}

/// Deep left-nested `let` chains (`let x1 := (let x2 := ... in x) in x`) must switch
/// cleanly into `check_iter` via `Check::check`'s `with_native_frame` guard without
/// overflowing a 1 MiB stack, and deep K-reduction under `reduce_iter` must resolve
/// `Frame::CoreIotaKType` iteratively without recursing into `self.whnf` on the OS stack.
#[test]
fn issue_316_left_nested_let_and_deep_k_reduction_on_1mib_stack() {
    use sieve::types::{ConstructorInfo, InductiveInfo, RecursorInfo, RecursorRule};

    // 1. Left-nested `let` of depth 4000 on a 1 MiB stack thread.
    let mut let_arena = GlobalArena::new();
    let lvl1 = let_arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = let_arena.intern_expr(ExprInput::Sort(lvl1));
    let a_n = let_arena.intern_name_str(NameId::ANONYMOUS, "A");
    let x_n = let_arena.intern_name_str(NameId::ANONYMOUS, "x");
    let d_n = let_arena.intern_name_str(NameId::ANONYMOUS, "deepLeftLet");
    let b_n = let_arena.intern_name_str(NameId::ANONYMOUS, "v");
    let a_c = let_arena.intern_expr(ExprInput::Const {
        name: a_n,
        levels: &[],
    });
    let x_c = let_arena.intern_expr(ExprInput::Const {
        name: x_n,
        levels: &[],
    });
    let_arena.push_decl(Decl::Axiom {
        name: a_n,
        level_params: Box::new([]),
        ty: type0,
        is_unsafe: false,
    });
    let_arena.push_decl(Decl::Axiom {
        name: x_n,
        level_params: Box::new([]),
        ty: a_c,
        is_unsafe: false,
    });
    let mut cur = x_c;
    for _ in 0..4000 {
        cur = let_arena.intern_expr(ExprInput::LetE {
            binder_name: b_n,
            ty: a_c,
            value: cur,
            body: x_c,
            non_dep: false,
        });
    }
    let_arena.push_decl(Decl::Definition {
        name: d_n,
        level_params: Box::new([]),
        ty: a_c,
        val: cur,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([d_n]),
    });
    let_arena.finalize_readonly();

    // 2. Deep `reduce_iter` K-reduction (`Frame::CoreIotaKType`) nested under 120 `g` frames.
    let mut k_arena = GlobalArena::new();
    let prop = k_arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let l1 = k_arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let t0 = k_arena.intern_expr(ExprInput::Sort(l1));
    let nu = k_arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = k_arena.intern_level(LevelNode::Param(nu));
    let su = k_arena.intern_expr(ExprInput::Sort(lu));
    let nv = k_arena.intern_name_str(NameId::ANONYMOUS, "v");
    let b0 = k_arena.intern_expr(ExprInput::BVar(0));
    let b1 = k_arena.intern_expr(ExprInput::BVar(1));
    let b3 = k_arena.intern_expr(ExprInput::BVar(3));

    let a_n = k_arena.intern_name_str(NameId::ANONYMOUS, "A");
    let x_n = k_arena.intern_name_str(NameId::ANONYMOUS, "x");
    let g_n = k_arena.intern_name_str(NameId::ANONYMOUS, "g");
    let a_c = k_arena.intern_expr(ExprInput::Const {
        name: a_n,
        levels: &[],
    });
    let x_c = k_arena.intern_expr(ExprInput::Const {
        name: x_n,
        levels: &[],
    });
    let g_c = k_arena.intern_expr(ExprInput::Const {
        name: g_n,
        levels: &[],
    });
    let a_to_a = k_arena.intern_expr(ExprInput::ForallE {
        binder_name: nv,
        domain_ty: a_c,
        body: a_c,
        binder_info: BinderInfo::Default,
    });
    k_arena.push_decl(Decl::Axiom {
        name: a_n,
        level_params: Box::new([]),
        ty: t0,
        is_unsafe: false,
    });
    k_arena.push_decl(Decl::Axiom {
        name: x_n,
        level_params: Box::new([]),
        ty: a_c,
        is_unsafe: false,
    });
    k_arena.push_decl(Decl::Axiom {
        name: g_n,
        level_params: Box::new([]),
        ty: a_to_a,
        is_unsafe: false,
    });

    // `EqA (a b : A) : Prop | refl (a : A) : EqA a a` with `k: true` recursor
    let eq_n = k_arena.intern_name_str(NameId::ANONYMOUS, "EqA");
    let refl_n = k_arena.intern_name_str(eq_n, "refl");
    let rec_n = k_arena.intern_name_str(eq_n, "rec");
    let eq_c = k_arena.intern_expr(ExprInput::Const {
        name: eq_n,
        levels: &[],
    });
    let refl_c = k_arena.intern_expr(ExprInput::Const {
        name: refl_n,
        levels: &[],
    });
    let eq_ty = {
        let t = k_arena.intern_expr(ExprInput::ForallE {
            binder_name: nv,
            domain_ty: a_c,
            body: prop,
            binder_info: BinderInfo::Default,
        });
        k_arena.intern_expr(ExprInput::ForallE {
            binder_name: nv,
            domain_ty: a_c,
            body: t,
            binder_info: BinderInfo::Default,
        })
    };
    let refl_ty = {
        let e1 = k_arena.intern_expr(ExprInput::App {
            fn_id: eq_c,
            arg_id: b0,
        });
        let e2 = k_arena.intern_expr(ExprInput::App {
            fn_id: e1,
            arg_id: b0,
        });
        k_arena.intern_expr(ExprInput::ForallE {
            binder_name: nv,
            domain_ty: a_c,
            body: e2,
            binder_info: BinderInfo::Default,
        })
    };
    let mot_ty = {
        let e1 = k_arena.intern_expr(ExprInput::App {
            fn_id: eq_c,
            arg_id: b1,
        });
        let e2 = k_arena.intern_expr(ExprInput::App {
            fn_id: e1,
            arg_id: b0,
        });
        let t = k_arena.intern_expr(ExprInput::ForallE {
            binder_name: nv,
            domain_ty: e2,
            body: su,
            binder_info: BinderInfo::Default,
        });
        k_arena.intern_expr(ExprInput::ForallE {
            binder_name: nv,
            domain_ty: a_c,
            body: t,
            binder_info: BinderInfo::Default,
        })
    };
    let min_ty = {
        let r = k_arena.intern_expr(ExprInput::App {
            fn_id: refl_c,
            arg_id: b1,
        });
        let m1 = k_arena.intern_expr(ExprInput::App {
            fn_id: b0,
            arg_id: b1,
        });
        k_arena.intern_expr(ExprInput::App {
            fn_id: m1,
            arg_id: r,
        })
    };
    let rec_ty = {
        let e1 = k_arena.intern_expr(ExprInput::App {
            fn_id: eq_c,
            arg_id: b3,
        });
        let e2 = k_arena.intern_expr(ExprInput::App {
            fn_id: e1,
            arg_id: b0,
        });
        let ret1 = k_arena.intern_expr(ExprInput::App {
            fn_id: b3,
            arg_id: b1,
        });
        let ret = k_arena.intern_expr(ExprInput::App {
            fn_id: ret1,
            arg_id: b0,
        });
        let t = k_arena.intern_expr(ExprInput::ForallE {
            binder_name: nv,
            domain_ty: e2,
            body: ret,
            binder_info: BinderInfo::Default,
        });
        let t = k_arena.intern_expr(ExprInput::ForallE {
            binder_name: nv,
            domain_ty: a_c,
            body: t,
            binder_info: BinderInfo::Default,
        });
        let t = k_arena.intern_expr(ExprInput::ForallE {
            binder_name: nv,
            domain_ty: min_ty,
            body: t,
            binder_info: BinderInfo::Default,
        });
        let t = k_arena.intern_expr(ExprInput::ForallE {
            binder_name: nv,
            domain_ty: mot_ty,
            body: t,
            binder_info: BinderInfo::Default,
        });
        k_arena.intern_expr(ExprInput::ForallE {
            binder_name: nv,
            domain_ty: a_c,
            body: t,
            binder_info: BinderInfo::Default,
        })
    };
    let rec_rhs = {
        let t = k_arena.intern_expr(ExprInput::Lam {
            binder_name: nv,
            domain_ty: min_ty,
            body: b0,
            binder_info: BinderInfo::Default,
        });
        let t = k_arena.intern_expr(ExprInput::Lam {
            binder_name: nv,
            domain_ty: mot_ty,
            body: t,
            binder_info: BinderInfo::Default,
        });
        k_arena.intern_expr(ExprInput::Lam {
            binder_name: nv,
            domain_ty: a_c,
            body: t,
            binder_info: BinderInfo::Default,
        })
    };
    k_arena.push_inductive_block(
        vec![InductiveInfo {
            name: eq_n,
            level_params: Box::new([]),
            ty: eq_ty,
            num_params: 1,
            num_indices: 1,
            all: Box::new([eq_n]),
            ctors: Box::new([refl_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: refl_n,
            level_params: Box::new([]),
            ty: refl_ty,
            indep_ind: eq_n,
            cidx: 0,
            num_params: 1,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: rec_n,
            level_params: Box::new([nu]),
            ty: rec_ty,
            all: Box::new([eq_n]),
            num_params: 1,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: refl_n,
                nfields: 0,
                rhs: rec_rhs,
            }]),
            k: true,
            is_unsafe: false,
        }],
    );

    // Opaque proof `hx : EqA x x` so K-reduction inspects `known_type(hx)` and normalizes it.
    let h_n = k_arena.intern_name_str(NameId::ANONYMOUS, "hx");
    let eq_xx = {
        let e1 = k_arena.intern_expr(ExprInput::App {
            fn_id: eq_c,
            arg_id: x_c,
        });
        k_arena.intern_expr(ExprInput::App {
            fn_id: e1,
            arg_id: x_c,
        })
    };
    k_arena.push_decl(Decl::Axiom {
        name: h_n,
        level_params: Box::new([]),
        ty: eq_xx,
        is_unsafe: false,
    });
    let h_c = k_arena.intern_expr(ExprInput::Const {
        name: h_n,
        levels: &[],
    });

    let rec1 = k_arena.intern_expr(ExprInput::Const {
        name: rec_n,
        levels: &[l1],
    });
    let const_mot = {
        let e1 = k_arena.intern_expr(ExprInput::App {
            fn_id: eq_c,
            arg_id: x_c,
        });
        let e2 = k_arena.intern_expr(ExprInput::App {
            fn_id: e1,
            arg_id: b0,
        });
        let t = k_arena.intern_expr(ExprInput::Lam {
            binder_name: nv,
            domain_ty: e2,
            body: a_c,
            binder_info: BinderInfo::Default,
        });
        k_arena.intern_expr(ExprInput::Lam {
            binder_name: nv,
            domain_ty: a_c,
            body: t,
            binder_info: BinderInfo::Default,
        })
    };
    let mut k_chain = x_c;
    for _ in 0..80 {
        let r1 = k_arena.intern_expr(ExprInput::App {
            fn_id: rec1,
            arg_id: x_c,
        });
        let r2 = k_arena.intern_expr(ExprInput::App {
            fn_id: r1,
            arg_id: const_mot,
        });
        let r3 = k_arena.intern_expr(ExprInput::App {
            fn_id: r2,
            arg_id: k_chain,
        });
        let r4 = k_arena.intern_expr(ExprInput::App {
            fn_id: r3,
            arg_id: x_c,
        });
        k_chain = k_arena.intern_expr(ExprInput::App {
            fn_id: r4,
            arg_id: h_c,
        });
    }
    let mut lhs = k_chain;
    let mut rhs = x_c;
    for _ in 0..120 {
        lhs = k_arena.intern_expr(ExprInput::App {
            fn_id: g_c,
            arg_id: lhs,
        });
        rhs = k_arena.intern_expr(ExprInput::App {
            fn_id: g_c,
            arg_id: rhs,
        });
    }
    let thm_n = k_arena.intern_name_str(NameId::ANONYMOUS, "deepReduceIterK");
    let thm_ty = {
        let e1 = k_arena.intern_expr(ExprInput::App {
            fn_id: eq_c,
            arg_id: lhs,
        });
        k_arena.intern_expr(ExprInput::App {
            fn_id: e1,
            arg_id: rhs,
        })
    };
    let thm_val = k_arena.intern_expr(ExprInput::App {
        fn_id: refl_c,
        arg_id: rhs,
    });
    k_arena.push_decl(Decl::Theorem {
        name: thm_n,
        level_params: Box::new([]),
        ty: thm_ty,
        val: thm_val,
        all: Box::new([thm_n]),
    });
    k_arena.finalize_readonly();

    let handle = std::thread::Builder::new()
        .name("small-stack-issue316".to_string())
        .stack_size(1024 * 1024)
        .spawn(move || {
            let cfg = CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 0,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            };
            let (out1, _) = check_arena_v2(&let_arena, cfg);
            assert!(
                matches!(out1, KernelOutcome::Accepted),
                "deep left-nested let failed on 1 MiB stack: {out1:?}"
            );
            let (out2, _) = check_arena_v2(&k_arena, cfg);
            assert!(
                matches!(out2, KernelOutcome::Accepted),
                "deep reduce_iter K-reduction failed on 1 MiB stack: {out2:?}"
            );
        })
        .expect("spawn 1 MiB thread");
    handle.join().expect("1 MiB thread panicked or overflowed");
}

/// Regression for IND-004 (Issue #345):
/// Unguarded native OS-stack recursion hidden by `--features force-iter` (`NATIVE_DEPTH_LIMIT = 0`):
/// - `infer` / `check_inner` peeling `Val::Let` called `sort(d)` / `check(x, d)` without
///   incrementing `self.depth`, overflowing a 1 MiB stack on deeply nested `let` type annotations.
/// - `core` -> `reduce_app` -> `core` on `Val::Let`-headed applications recurred without
///   incrementing `self.depth`.
#[test]
fn issue_345_nested_let_and_reduce_app_on_1mib_stack() {
    const DEPTH: usize = 4_000;

    fn base_arena() -> (GlobalArena, ExprId, ExprId, ExprId, ExprId, NameId) {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_expr(ExprInput::Sort(lvl1));
        let a_n = arena.intern_name_str(NameId::ANONYMOUS, "A");
        let x_n = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let b_n = arena.intern_name_str(NameId::ANONYMOUS, "v");
        let a_c = arena.intern_expr(ExprInput::Const {
            name: a_n,
            levels: &[],
        });
        let x_c = arena.intern_expr(ExprInput::Const {
            name: x_n,
            levels: &[],
        });
        arena.push_decl(Decl::Axiom {
            name: a_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: x_n,
            level_params: Box::new([]),
            ty: a_c,
            is_unsafe: false,
        });
        (arena, prop, type0, a_c, x_c, b_n)
    }

    fn wrap_let_ty(
        arena: &mut GlobalArena,
        b_n: NameId,
        leaf: ExprId,
        val: ExprId,
        body: ExprId,
        depth: usize,
    ) -> ExprId {
        let mut cur = leaf;
        for _ in 0..depth {
            cur = arena.intern_expr(ExprInput::LetE {
                binder_name: b_n,
                ty: cur,
                value: val,
                body,
                non_dep: false,
            });
        }
        cur
    }

    // 1a. Valid deeply nested `let` in type annotation `d` (exercises uncached `infer`).
    let (mut ty_valid_infer, prop, type0, _a_c, _x_c, b_n) = base_arena();
    let nested_ty = wrap_let_ty(&mut ty_valid_infer, b_n, type0, prop, type0, DEPTH);
    let ax_valid = ty_valid_infer.intern_name_str(NameId::ANONYMOUS, "nestedLetTyInfer");
    ty_valid_infer.push_decl(Decl::Axiom {
        name: ax_valid,
        level_params: Box::new([]),
        ty: nested_ty,
        is_unsafe: false,
    });
    ty_valid_infer.finalize_readonly();

    // 1b. Valid deeply nested `let` in type annotation `d` (exercises uncached `check_inner`).
    let (mut ty_valid_check, prop, type0, a_c, x_c, b_n) = base_arena();
    let nested_ty_chk = wrap_let_ty(&mut ty_valid_check, b_n, type0, prop, type0, DEPTH);
    let def_valid = ty_valid_check.intern_name_str(NameId::ANONYMOUS, "nestedLetTyCheck");
    let def_valid_val = ty_valid_check.intern_expr(ExprInput::LetE {
        binder_name: b_n,
        ty: nested_ty_chk,
        value: prop,
        body: x_c,
        non_dep: false,
    });
    ty_valid_check.push_decl(Decl::Definition {
        name: def_valid,
        level_params: Box::new([]),
        ty: a_c,
        val: def_valid_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([def_valid]),
    });
    ty_valid_check.finalize_readonly();

    // 2. Invalid deeply nested `let` in type annotation `d` (innermost `x : A` is not a Sort).
    let (mut ty_invalid, prop, type0, _a_c, x_c, b_n) = base_arena();
    let bad_ty = wrap_let_ty(&mut ty_invalid, b_n, x_c, prop, type0, DEPTH);
    let ax_bad = ty_invalid.intern_name_str(NameId::ANONYMOUS, "nestedLetTyBad");
    ty_invalid.push_decl(Decl::Axiom {
        name: ax_bad,
        level_params: Box::new([]),
        ty: bad_ty,
        is_unsafe: false,
    });
    ty_invalid.finalize_readonly();

    // 3. Deeply nested `let` in value `x` (both `infer` via axiom type and `check` via def body).
    let (mut val_nested, _prop, type0, a_c, x_c, b_n) = base_arena();
    let mut nested_val = x_c;
    for _ in 0..DEPTH {
        nested_val = val_nested.intern_expr(ExprInput::LetE {
            binder_name: b_n,
            ty: a_c,
            value: nested_val,
            body: x_c,
            non_dep: false,
        });
    }
    let ax_val = val_nested.intern_name_str(NameId::ANONYMOUS, "nestedLetValInfer");
    let ax_val_ty = val_nested.intern_expr(ExprInput::LetE {
        binder_name: b_n,
        ty: a_c,
        value: nested_val,
        body: type0,
        non_dep: false,
    });
    val_nested.push_decl(Decl::Axiom {
        name: ax_val,
        level_params: Box::new([]),
        ty: ax_val_ty,
        is_unsafe: false,
    });
    let def_val = val_nested.intern_name_str(NameId::ANONYMOUS, "nestedLetValCheck");
    val_nested.push_decl(Decl::Definition {
        name: def_val,
        level_params: Box::new([]),
        ty: a_c,
        val: nested_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([def_val]),
    });
    val_nested.finalize_readonly();

    // 4. Deeply linear `let` chain (both `infer` and `check`, must not accumulate `depth`).
    let (mut linear_let, _prop, type0, a_c, x_c, b_n) = base_arena();
    let mut lin_ty = type0;
    let mut lin_val = x_c;
    for _ in 0..DEPTH {
        lin_ty = linear_let.intern_expr(ExprInput::LetE {
            binder_name: b_n,
            ty: a_c,
            value: x_c,
            body: lin_ty,
            non_dep: false,
        });
        lin_val = linear_let.intern_expr(ExprInput::LetE {
            binder_name: b_n,
            ty: a_c,
            value: x_c,
            body: lin_val,
            non_dep: false,
        });
    }
    let ax_lin = linear_let.intern_name_str(NameId::ANONYMOUS, "linearLetInfer");
    linear_let.push_decl(Decl::Axiom {
        name: ax_lin,
        level_params: Box::new([]),
        ty: lin_ty,
        is_unsafe: false,
    });
    let def_lin = linear_let.intern_name_str(NameId::ANONYMOUS, "linearLetCheck");
    linear_let.push_decl(Decl::Definition {
        name: def_lin,
        level_params: Box::new([]),
        ty: a_c,
        val: lin_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([def_lin]),
    });
    linear_let.finalize_readonly();

    // 5. Deeply nested `App(Let(_, _, App(...)), x)` exercising `core -> reduce_app -> core`.
    let (mut red_arena, prop, type0, a_c, x_c, b_n) = base_arena();
    let mut lam = type0;
    for _ in 0..DEPTH {
        lam = red_arena.intern_expr(ExprInput::Lam {
            binder_name: b_n,
            domain_ty: a_c,
            body: lam,
            binder_info: BinderInfo::Default,
        });
    }
    let mut app_let = lam;
    for _ in 0..DEPTH {
        let wrapped = red_arena.intern_expr(ExprInput::LetE {
            binder_name: b_n,
            ty: a_c,
            value: x_c,
            body: app_let,
            non_dep: false,
        });
        app_let = red_arena.intern_expr(ExprInput::App {
            fn_id: wrapped,
            arg_id: x_c,
        });
    }
    // Checking `Prop : app_let` calls `eq(Type 0, app_let)` -> `core(app_let)`.
    let def_red = red_arena.intern_name_str(NameId::ANONYMOUS, "deepReduceAppLetHead");
    red_arena.push_decl(Decl::Definition {
        name: def_red,
        level_params: Box::new([]),
        ty: app_let,
        val: prop,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([def_red]),
    });
    red_arena.finalize_readonly();

    let handle = std::thread::Builder::new()
        .name("small-stack-issue345".to_string())
        .stack_size(1024 * 1024)
        .spawn(move || {
            let cfg = CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 0,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            };
            let (out, _) = check_arena_v2(&ty_valid_infer, cfg);
            assert!(
                matches!(out, KernelOutcome::Accepted),
                "valid nested let type annotation (infer) failed on 1 MiB stack: {out:?}"
            );
            let (out, _) = check_arena_v2(&ty_valid_check, cfg);
            assert!(
                matches!(out, KernelOutcome::Accepted),
                "valid nested let type annotation (check) failed on 1 MiB stack: {out:?}"
            );
            let (out, _) = check_arena_v2(&ty_invalid, cfg);
            assert!(
                matches!(out, KernelOutcome::Rejected(ref e) if e.code == "NOT_A_SORT"),
                "invalid nested let type annotation must reject with NOT_A_SORT, got {out:?}"
            );
            let (out, _) = check_arena_v2(&val_nested, cfg);
            assert!(
                matches!(out, KernelOutcome::Accepted),
                "nested let value failed on 1 MiB stack: {out:?}"
            );
            let (out, _) = check_arena_v2(&linear_let, cfg);
            assert!(
                matches!(out, KernelOutcome::Accepted),
                "linear let chain failed on 1 MiB stack: {out:?}"
            );
            let (out, _) = check_arena_v2(&red_arena, cfg);
            assert!(
                matches!(out, KernelOutcome::Accepted),
                "deep core/reduce_app let-headed chain failed on 1 MiB stack: {out:?}"
            );
        })
        .expect("spawn 1 MiB thread");
    handle.join().expect("1 MiB thread panicked or overflowed");
}

fn assert_direct_vs_arena_parity(
    ndjson: &str,
    cfg: CheckConfig,
) -> (KernelOutcome, sieve::kernel::decl::CheckStats) {
    use sieve::kernel::decl::CheckStats;
    use sieve::kernel::{check_arena_v2, check_direct_program};
    use sieve::parse::ndjson::{parse_ndjson, parse_ndjson_direct};

    let arena_res = parse_ndjson(ndjson.as_bytes());
    let direct_res = parse_ndjson_direct(ndjson.as_bytes(), cfg.policy);

    match (arena_res, direct_res) {
        (Err(ae), Err(de)) => {
            assert_eq!(
                ae.code, de.code,
                "parse error code mismatch: {ae:?} vs {de:?}"
            );
            (KernelOutcome::Rejected(de), CheckStats::default())
        }
        (Ok(mut arena), Ok(direct)) => {
            arena.finalize_readonly();
            let (ao, astats) = check_arena_v2(&arena, cfg);
            let (do_, dstats) = check_direct_program(&direct, cfg);
            match (&ao, &do_) {
                (KernelOutcome::Accepted, KernelOutcome::Accepted) => {}
                (KernelOutcome::Rejected(ae), KernelOutcome::Rejected(de)) => {
                    assert_eq!(
                        ae.code, de.code,
                        "reject code mismatch: arena={ae:?} vs direct={de:?}"
                    );
                }
                (KernelOutcome::Declined(ar), KernelOutcome::Declined(dr)) => {
                    assert_eq!(
                        ar, dr,
                        "decline reason mismatch: arena={ar:?} vs direct={dr:?}"
                    );
                }
                _ => panic!("outcome mismatch: arena={ao:?} vs direct={do_:?}"),
            }
            assert_eq!(
                astats.total_decls, dstats.total_decls,
                "total_decls mismatch"
            );
            assert_eq!(
                astats.safe_checked, dstats.safe_checked,
                "safe_checked mismatch"
            );
            assert_eq!(
                astats.unsafe_skipped, dstats.unsafe_skipped,
                "unsafe_skipped mismatch"
            );
            assert_eq!(
                astats.trust_axioms, dstats.trust_axioms,
                "trust_axioms mismatch"
            );
            assert_eq!(
                astats.inductive_blocks, dstats.inductive_blocks,
                "inductive_blocks mismatch"
            );
            (do_, dstats)
        }
        (a, d) => panic!("parse result mismatch: arena={a:?} vs direct={d:?}"),
    }
}

#[test]
fn direct_ndjson_positive_full_feature_parity() {
    // Valid NDJSON exercising NameStr, NameNum, levels, nested MData, 16-binder closed `#15`
    // (`HIGH_USE` set, yet closed), Let, Inductive + Recursor, Proj, and 1T/4T parity.
    let mut lines = vec![
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#.to_string(),
        r#"{"in":1,"str":{"pre":0,"str":"P"}}"#.to_string(),
        r#"{"in":2,"str":{"pre":0,"str":"x"}}"#.to_string(),
        r#"{"in":3,"str":{"pre":0,"str":"u"}}"#.to_string(),
        r#"{"in":4,"str":{"pre":0,"str":"Box"}}"#.to_string(),
        r#"{"in":5,"str":{"pre":4,"str":"mk"}}"#.to_string(),
        r#"{"in":6,"str":{"pre":4,"str":"rec"}}"#.to_string(),
        r#"{"in":7,"num":{"i":7,"pre":0}}"#.to_string(),
        r#"{"in":8,"str":{"pre":0,"str":"deepClosed"}}"#.to_string(),
        r#"{"in":9,"str":{"pre":0,"str":"useMdataAndProj"}}"#.to_string(),
        r#"{"il":1,"succ":0}"#.to_string(),
        r#"{"il":2,"param":3}"#.to_string(),
        r#"{"ie":0,"sort":0}"#.to_string(),           // Prop
        r#"{"ie":1,"sort":1}"#.to_string(),           // Type 0
        r#"{"ie":2,"sort":2}"#.to_string(),           // Sort u
        r#"{"const":{"name":1,"us":[]},"ie":3}"#.to_string(), // P
        r#"{"ie":4,"mdata":{"data":[],"expr":0}}"#.to_string(),
        r#"{"ie":5,"mdata":{"data":[],"expr":4}}"#.to_string(), // nested mdata(mdata(Prop))
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":1,"type":5}}"#.to_string(),
        // `inductive Box : Type 0 | Box.mk (x : P) : Box`
        r#"{"const":{"name":4,"us":[]},"ie":6}"#.to_string(), // Box
        r#"{"const":{"name":5,"us":[]},"ie":7}"#.to_string(), // Box.mk
        r#"{"bvar":0,"ie":8}"#.to_string(),
        r#"{"bvar":1,"ie":9}"#.to_string(),
        r#"{"bvar":2,"ie":10}"#.to_string(),
        r#"{"forallE":{"binderInfo":"default","body":6,"name":2,"type":3},"ie":11}"#.to_string(), // P -> Box
        // motive : Box -> Sort u
        r#"{"forallE":{"binderInfo":"default","body":2,"name":2,"type":6},"ie":12}"#.to_string(),
        // minor : forall (x : P), #1 (Box.mk #0)
        r#"{"app":{"arg":8,"fn":7},"ie":13}"#.to_string(),
        r#"{"app":{"arg":13,"fn":9},"ie":14}"#.to_string(),
        r#"{"forallE":{"binderInfo":"default","body":14,"name":2,"type":3},"ie":15}"#.to_string(),
        // rec_ty : forall (motive : Box -> Sort u) (h : minor) (t : Box), #2 #0
        r#"{"app":{"arg":8,"fn":10},"ie":16}"#.to_string(),
        r#"{"forallE":{"binderInfo":"default","body":16,"name":2,"type":6},"ie":17}"#.to_string(),
        r#"{"forallE":{"binderInfo":"default","body":17,"name":2,"type":15},"ie":18}"#.to_string(),
        r#"{"forallE":{"binderInfo":"implicit","body":18,"name":2,"type":12},"ie":19}"#.to_string(),
        // rule rhs : fun motive h x => #1 #0
        r#"{"app":{"arg":8,"fn":9},"ie":20}"#.to_string(),
        r#"{"ie":21,"lam":{"binderInfo":"default","body":20,"name":2,"type":3}}"#.to_string(),
        r#"{"ie":22,"lam":{"binderInfo":"default","body":21,"name":2,"type":15}}"#.to_string(),
        r#"{"ie":23,"lam":{"binderInfo":"implicit","body":22,"name":2,"type":12}}"#.to_string(),
        r#"{"inductive":{"ctors":[{"cidx":0,"induct":4,"isUnsafe":false,"levelParams":[],"name":5,"numFields":1,"numParams":0,"type":11}],"recs":[{"all":[4],"isUnsafe":false,"k":false,"levelParams":[3],"name":6,"numIndices":0,"numMinors":1,"numMotives":1,"numParams":0,"rules":[{"ctor":5,"nfields":1,"rhs":23}],"type":19}],"types":[{"all":[4],"ctors":[5],"isRec":false,"isReflexive":false,"isUnsafe":false,"levelParams":[],"name":4,"numIndices":0,"numNested":0,"numParams":0,"type":1}]}}"#.to_string(),
        // `def useMdataAndProj (b : mdata(Box)) : P := let y : P := b.0; y`
        r#"{"ie":24,"mdata":{"data":[],"expr":6}}"#.to_string(),
        r#"{"ie":25,"proj":{"idx":0,"struct":8,"typeName":4}}"#.to_string(),
        r#"{"ie":26,"letE":{"body":8,"name":2,"nondep":false,"type":3,"value":25}}"#.to_string(),
        r#"{"ie":27,"lam":{"binderInfo":"default","body":26,"name":2,"type":24}}"#.to_string(),
        r#"{"forallE":{"binderInfo":"default","body":3,"name":2,"type":24},"ie":28}"#.to_string(),
        r#"{"def":{"all":[9],"hints":{"regular":1},"levelParams":[],"name":9,"safety":"safe","type":28,"value":27}}"#.to_string(),
        // `thm 7 : P -> P := fun x => x` (NameNum declaration)
        r#"{"forallE":{"binderInfo":"default","body":3,"name":2,"type":3},"ie":29}"#.to_string(),
        r#"{"ie":30,"lam":{"binderInfo":"default","body":8,"name":2,"type":3}}"#.to_string(),
        r#"{"thm":{"all":[7],"levelParams":[],"name":7,"type":29,"value":30}}"#.to_string(),
    ];

    // Add 16-binder closed term referencing `#15` (forces `HIGH_USE` bit + exact check).
    let mut next_ie = 31u32;
    lines.push(format!(r#"{{"bvar":15,"ie":{next_ie}}}"#));
    let mut body = next_ie;
    next_ie += 1;
    let mut ty = 3u32; // P
    for _ in 0..16 {
        lines.push(format!(
            r#"{{"ie":{next_ie},"lam":{{"binderInfo":"default","body":{body},"name":2,"type":3}}}}"#
        ));
        body = next_ie;
        next_ie += 1;
        lines.push(format!(
            r#"{{"forallE":{{"binderInfo":"default","body":{ty},"name":2,"type":3}},"ie":{next_ie}}}"#
        ));
        ty = next_ie;
        next_ie += 1;
    }
    lines.push(format!(
        r#"{{"thm":{{"all":[8],"levelParams":[],"name":8,"type":{ty},"value":{body}}}}}"#
    ));
    let ndjson = lines.join("\n") + "\n";

    for threads in [1, 4] {
        let cfg = CheckConfig {
            num_threads: threads,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        };
        let (out, stats) = assert_direct_vs_arena_parity(&ndjson, cfg);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "expected Accepted on {threads}T, got {out:?}"
        );
        assert_eq!(stats.inductive_blocks, 1);
    }
}

#[test]
fn direct_ndjson_adversarial_dedup_bvar_level_policy_parity() {
    let strict = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        ..CheckConfig::default()
    };
    let olean = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    };

    // 1. Adversarial duplicate external `in` IDs spelling the same Str name -> DUP_DECL.
    let dup_str_name = concat!(
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#,
        "\n",
        r#"{"in":1,"str":{"pre":0,"str":"Dup"}}"#,
        "\n",
        r#"{"in":2,"str":{"pre":0,"str":"Dup"}}"#,
        "\n",
        r#"{"ie":0,"sort":0}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":1,"type":0}}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":2,"type":0}}"#,
        "\n",
    );
    let (out, _) = assert_direct_vs_arena_parity(dup_str_name, strict);
    assert!(matches!(out, KernelOutcome::Rejected(ref e) if e.code == "DUP_DECL"));

    // 2. Adversarial duplicate external `in` IDs spelling the same Num name -> DUP_DECL.
    let dup_num_name = concat!(
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#,
        "\n",
        r#"{"in":1,"num":{"i":99,"pre":0}}"#,
        "\n",
        r#"{"in":2,"num":{"i":99,"pre":0}}"#,
        "\n",
        r#"{"ie":0,"sort":0}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":1,"type":0}}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":2,"type":0}}"#,
        "\n",
    );
    let (out, _) = assert_direct_vs_arena_parity(dup_num_name, strict);
    assert!(matches!(out, KernelOutcome::Rejected(ref e) if e.code == "DUP_DECL"));

    // 3. Loose BVar >= 14 escaping 16 binders (`#16` under 16 binders) -> LOOSE_BVAR.
    let mut loose_high_lines = vec![
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#.to_string(),
        r#"{"in":1,"str":{"pre":0,"str":"P"}}"#.to_string(),
        r#"{"in":2,"str":{"pre":0,"str":"x"}}"#.to_string(),
        r#"{"in":3,"str":{"pre":0,"str":"BadHigh"}}"#.to_string(),
        r#"{"ie":0,"sort":0}"#.to_string(),
        r#"{"const":{"name":1,"us":[]},"ie":1}"#.to_string(),
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":1,"type":0}}"#.to_string(),
        r#"{"bvar":16,"ie":2}"#.to_string(),
    ];
    let mut cur = 2u32;
    for next in 3u32..19 {
        loose_high_lines.push(format!(
            r#"{{"forallE":{{"binderInfo":"default","body":{cur},"name":2,"type":1}},"ie":{next}}}"#
        ));
        cur = next;
    }
    loose_high_lines.push(format!(
        r#"{{"axiom":{{"isUnsafe":false,"levelParams":[],"name":3,"type":{cur}}}}}"#
    ));
    let loose_high = loose_high_lines.join("\n") + "\n";
    let (out, _) = assert_direct_vs_arena_parity(&loose_high, strict);
    assert!(matches!(out, KernelOutcome::Rejected(ref e) if e.code == "LOOSE_BVAR"));

    // 3b. Pre-check precedence parity: loose BVar >= 14 on decl #2 must fail during header
    //     validation BEFORE decl #1's checking-phase `TYPE_MISMATCH`.
    let mut loose_high_prec_lines = vec![
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#.to_string(),
        r#"{"in":1,"str":{"pre":0,"str":"P"}}"#.to_string(),
        r#"{"in":2,"str":{"pre":0,"str":"x"}}"#.to_string(),
        r#"{"in":3,"str":{"pre":0,"str":"BadHigh"}}"#.to_string(),
        r#"{"in":4,"str":{"pre":0,"str":"BadBody"}}"#.to_string(),
        r#"{"ie":0,"sort":0}"#.to_string(),
        r#"{"const":{"name":1,"us":[]},"ie":1}"#.to_string(),
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":1,"type":0}}"#.to_string(),
        r#"{"thm":{"all":[4],"levelParams":[],"name":4,"type":1,"value":0}}"#.to_string(),
        r#"{"bvar":16,"ie":2}"#.to_string(),
    ];
    let mut cur_p = 2u32;
    for next_p in 3u32..19 {
        loose_high_prec_lines.push(format!(
            r#"{{"forallE":{{"binderInfo":"default","body":{cur_p},"name":2,"type":1}},"ie":{next_p}}}"#
        ));
        cur_p = next_p;
    }
    loose_high_prec_lines.push(format!(
        r#"{{"axiom":{{"isUnsafe":false,"levelParams":[],"name":3,"type":{cur_p}}}}}"#
    ));
    let loose_high_prec = loose_high_prec_lines.join("\n") + "\n";
    let (out, _) = assert_direct_vs_arena_parity(&loose_high_prec, strict);
    assert!(matches!(out, KernelOutcome::Rejected(ref e) if e.code == "LOOSE_BVAR"));

    // 3c. Saturated `max_loose == 255` fallback (`#260` escaping 260 binders) with pre-check
    //     precedence over decl #1's checking-phase `TYPE_MISMATCH` -> LOOSE_BVAR via
    //     `pending_high_roots` (also kills `v2_direct_loose_bvar_exact` guard mutation).
    let mut loose_sat_lines = vec![
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#.to_string(),
        r#"{"in":1,"str":{"pre":0,"str":"P"}}"#.to_string(),
        r#"{"in":2,"str":{"pre":0,"str":"x"}}"#.to_string(),
        r#"{"in":3,"str":{"pre":0,"str":"BadSat"}}"#.to_string(),
        r#"{"in":4,"str":{"pre":0,"str":"BadBody"}}"#.to_string(),
        r#"{"ie":0,"sort":0}"#.to_string(),
        r#"{"const":{"name":1,"us":[]},"ie":1}"#.to_string(),
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":1,"type":0}}"#.to_string(),
        r#"{"thm":{"all":[4],"levelParams":[],"name":4,"type":1,"value":0}}"#.to_string(),
        r#"{"bvar":260,"ie":2}"#.to_string(),
    ];
    let mut cur_s = 2u32;
    for next_s in 3u32..263 {
        loose_sat_lines.push(format!(
            r#"{{"forallE":{{"binderInfo":"default","body":{cur_s},"name":2,"type":1}},"ie":{next_s}}}"#
        ));
        cur_s = next_s;
    }
    loose_sat_lines.push(format!(
        r#"{{"axiom":{{"isUnsafe":false,"levelParams":[],"name":3,"type":{cur_s}}}}}"#
    ));
    let loose_sat = loose_sat_lines.join("\n") + "\n";
    let (out, _) = assert_direct_vs_arena_parity(&loose_sat, strict);
    assert!(matches!(out, KernelOutcome::Rejected(ref e) if e.code == "LOOSE_BVAR"));

    // 3d. Saturated `max_loose == 255` closed valid deep binder (`#259` bound under 260
    //     `forallE (x : Prop)` binders) -> Accepted via exact `verify_pending_high_roots`.
    let mut closed_sat_lines = vec![
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#.to_string(),
        r#"{"in":1,"str":{"pre":0,"str":"x"}}"#.to_string(),
        r#"{"in":2,"str":{"pre":0,"str":"OkSat"}}"#.to_string(),
        r#"{"ie":0,"sort":0}"#.to_string(),
        r#"{"bvar":259,"ie":1}"#.to_string(),
    ];
    let mut cur_ok = 1u32;
    for next_ok in 2u32..262 {
        closed_sat_lines.push(format!(
            r#"{{"forallE":{{"binderInfo":"default","body":{cur_ok},"name":1,"type":0}},"ie":{next_ok}}}"#
        ));
        cur_ok = next_ok;
    }
    closed_sat_lines.push(format!(
        r#"{{"axiom":{{"isUnsafe":false,"levelParams":[],"name":2,"type":{cur_ok}}}}}"#
    ));
    let closed_sat = closed_sat_lines.join("\n") + "\n";
    let (out, _) = assert_direct_vs_arena_parity(&closed_sat, strict);
    assert!(matches!(out, KernelOutcome::Accepted));

    // 4. Undeclared level parameter with empty `levelParams` -> UNDECLARED_LEVEL_PARAM
    //    (also verified to precede an earlier decl's checking-phase `TYPE_MISMATCH`).
    let undecl_lvl = concat!(
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#,
        "\n",
        r#"{"in":1,"str":{"pre":0,"str":"u"}}"#,
        "\n",
        r#"{"in":2,"str":{"pre":0,"str":"BadLvl"}}"#,
        "\n",
        r#"{"in":3,"str":{"pre":0,"str":"P"}}"#,
        "\n",
        r#"{"in":4,"str":{"pre":0,"str":"BadBody"}}"#,
        "\n",
        r#"{"il":1,"param":1}"#,
        "\n",
        r#"{"ie":0,"sort":0}"#,
        "\n",
        r#"{"ie":1,"sort":1}"#,
        "\n",
        r#"{"const":{"name":3,"us":[]},"ie":2}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":3,"type":0}}"#,
        "\n",
        r#"{"thm":{"all":[4],"levelParams":[],"name":4,"type":2,"value":0}}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":2,"type":1}}"#,
        "\n",
    );
    let (out, _) = assert_direct_vs_arena_parity(undecl_lvl, strict);
    assert!(matches!(out, KernelOutcome::Rejected(ref e) if e.code == "UNDECLARED_LEVEL_PARAM"));

    // 5. Duplicate level parameter -> DUP_LEVEL_PARAM.
    let dup_lvl = concat!(
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#,
        "\n",
        r#"{"in":1,"str":{"pre":0,"str":"u"}}"#,
        "\n",
        r#"{"in":2,"str":{"pre":0,"str":"DupLvl"}}"#,
        "\n",
        r#"{"ie":0,"sort":0}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[1,1],"name":2,"type":0}}"#,
        "\n",
    );
    let (out, _) = assert_direct_vs_arena_parity(dup_lvl, strict);
    assert!(matches!(out, KernelOutcome::Rejected(ref e) if e.code == "DUP_LEVEL_PARAM"));

    // 6. `Lean.trustCompiler`:
    //    - StrictArena with valid prefix + bad suffix -> Declined
    //    - OleanLibrary -> Accepted (trust_axioms == 1)
    let trust_doc = concat!(
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#,
        "\n",
        r#"{"in":1,"str":{"pre":0,"str":"Lean"}}"#,
        "\n",
        r#"{"in":2,"str":{"pre":1,"str":"trustCompiler"}}"#,
        "\n",
        r#"{"in":3,"str":{"pre":0,"str":"Ok"}}"#,
        "\n",
        r#"{"ie":0,"sort":0}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":3,"type":0}}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":2,"type":0}}"#,
        "\n",
    );
    let (out, _) = assert_direct_vs_arena_parity(trust_doc, strict);
    assert!(matches!(out, KernelOutcome::Declined(_)));
    let (out, stats) = assert_direct_vs_arena_parity(trust_doc, olean);
    assert!(matches!(out, KernelOutcome::Accepted));
    assert_eq!(stats.trust_axioms, 1);

    // 7. Invalid declaration BEFORE `Lean.trustCompiler` -> Rejected (never Declined).
    let bad_before_trust = concat!(
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#,
        "\n",
        r#"{"in":1,"str":{"pre":0,"str":"Lean"}}"#,
        "\n",
        r#"{"in":2,"str":{"pre":1,"str":"trustCompiler"}}"#,
        "\n",
        r#"{"in":3,"str":{"pre":0,"str":"Bad"}}"#,
        "\n",
        r#"{"in":4,"str":{"pre":0,"str":"Ghost"}}"#,
        "\n",
        r#"{"ie":0,"sort":0}"#,
        "\n",
        r#"{"const":{"name":4,"us":[]},"ie":1}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":3,"type":1}}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":2,"type":0}}"#,
        "\n",
    );
    let (out, _) = assert_direct_vs_arena_parity(bad_before_trust, strict);
    assert!(matches!(out, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"));

    // 8. Empty inductive block even after `Lean.trustCompiler` -> INVALID_IND_BLOCK_SPAN.
    let empty_ind_after_trust = concat!(
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#,
        "\n",
        r#"{"in":1,"str":{"pre":0,"str":"Lean"}}"#,
        "\n",
        r#"{"in":2,"str":{"pre":1,"str":"trustCompiler"}}"#,
        "\n",
        r#"{"ie":0,"sort":0}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":2,"type":0}}"#,
        "\n",
        r#"{"inductive":{"ctors":[],"recs":[],"types":[]}}"#,
        "\n",
    );
    let (out, _) = assert_direct_vs_arena_parity(empty_ind_after_trust, strict);
    assert!(matches!(out, KernelOutcome::Rejected(ref e) if e.code == "INVALID_IND_BLOCK_SPAN"));

    // 9. Unsafe axiom: StrictArena -> UNSAFE_AXIOM; OleanLibrary -> skipped (unsafe_skipped == 1).
    let unsafe_ax = concat!(
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#,
        "\n",
        r#"{"in":1,"str":{"pre":0,"str":"U"}}"#,
        "\n",
        r#"{"ie":0,"sort":0}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":true,"levelParams":[],"name":1,"type":0}}"#,
        "\n",
    );
    let (out, _) = assert_direct_vs_arena_parity(unsafe_ax, strict);
    assert!(matches!(out, KernelOutcome::Rejected(ref e) if e.code == "UNSAFE_AXIOM"));
    let (out, stats) = assert_direct_vs_arena_parity(unsafe_ax, olean);
    assert!(matches!(out, KernelOutcome::Accepted));
    assert_eq!(stats.unsafe_skipped, 1);

    // 10. Compiler-recursive partial def under OleanLibrary: hidden from later safe decls.
    let partial_hidden = concat!(
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#,
        "\n",
        r#"{"in":1,"str":{"pre":0,"str":"P"}}"#,
        "\n",
        r#"{"in":2,"str":{"pre":0,"str":"x"}}"#,
        "\n",
        r#"{"in":3,"str":{"pre":0,"str":"myPart"}}"#,
        "\n",
        r#"{"in":4,"str":{"pre":0,"str":"usesPart"}}"#,
        "\n",
        r#"{"ie":0,"sort":0}"#,
        "\n",
        r#"{"const":{"name":1,"us":[]},"ie":1}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":1,"type":0}}"#,
        "\n",
        r#"{"forallE":{"binderInfo":"default","body":1,"name":2,"type":1},"ie":2}"#,
        "\n",
        r#"{"const":{"name":3,"us":[]},"ie":3}"#,
        "\n",
        r#"{"bvar":0,"ie":4}"#,
        "\n",
        r#"{"app":{"arg":4,"fn":3},"ie":5}"#,
        "\n",
        r#"{"ie":6,"lam":{"binderInfo":"default","body":5,"name":2,"type":1}}"#,
        "\n",
        r#"{"def":{"all":[3],"hints":"opaque","levelParams":[],"name":3,"safety":"partial","type":2,"value":6}}"#,
        "\n",
        r#"{"thm":{"all":[4],"levelParams":[],"name":4,"type":2,"value":3}}"#,
        "\n",
    );
    let (out, _) = assert_direct_vs_arena_parity(partial_hidden, strict);
    assert!(matches!(out, KernelOutcome::Rejected(ref e) if e.code == "UNSAFE_DEF"));
    let (out, _) = assert_direct_vs_arena_parity(partial_hidden, olean);
    assert!(matches!(out, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"));

    // 11. Syntax error after earlier semantic error still reports PARSE_ERROR.
    let syntax_after_dup = concat!(
        r#"{"meta":{"format":{"version":"3.1.0"}}}"#,
        "\n",
        r#"{"in":1,"str":{"pre":0,"str":"Dup"}}"#,
        "\n",
        r#"{"ie":0,"sort":0}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":1,"type":0}}"#,
        "\n",
        r#"{"axiom":{"isUnsafe":false,"levelParams":[],"name":1,"type":0}}"#,
        "\n",
        r#"{"not_valid_json"#,
        "\n",
    );
    let (out, _) = assert_direct_vs_arena_parity(syntax_after_dup, strict);
    assert!(matches!(out, KernelOutcome::Rejected(ref e) if e.code == "PARSE_ERROR"));
}

/// Regression for PR #382 (Issue #380): `NATIVE_DEPTH_LIMIT = 256` combined with
/// iterative `free_mask_iter()` MUST stay safely within a 1 MiB stack when deep
/// mutual recursion (`eval_app` / `evaluate` / `infer` / `check`) enters `HIGH_USE`
/// `capture()` right at depth 255+.
#[test]
fn issue380_native_depth_256_and_high_use_capture_on_1mib_stack() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let lvl1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(lvl1));
    let a_n = arena.intern_name_str(NameId::ANONYMOUS, "A");
    let f_n = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let x_n = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let b_n = arena.intern_name_str(NameId::ANONYMOUS, "v");

    let a_c = arena.intern_expr(ExprInput::Const {
        name: a_n,
        levels: &[],
    });
    let f_c = arena.intern_expr(ExprInput::Const {
        name: f_n,
        levels: &[],
    });
    let x_c = arena.intern_expr(ExprInput::Const {
        name: x_n,
        levels: &[],
    });
    let a_to_a = arena.intern_expr(ExprInput::ForallE {
        binder_name: b_n,
        domain_ty: a_c,
        body: a_c,
        binder_info: BinderInfo::Default,
    });
    arena.push_decl(Decl::Axiom {
        name: a_n,
        level_params: Box::new([]),
        ty: type0,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: f_n,
        level_params: Box::new([]),
        ty: a_to_a,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: x_n,
        level_params: Box::new([]),
        ty: a_c,
        is_unsafe: false,
    });

    // Build a 280-deep `App(f, ...)` spine (forcing `eval_app` past `NATIVE_DEPTH_LIMIT = 256`)
    // wrapped under 260 lambdas whose innermost body is a 240-deep `HIGH_USE` expression
    // referencing `BVar(20)` — exercising `capture()` + `free_mask_iter()` right at depth 255+.
    let b20 = arena.intern_expr(ExprInput::BVar(20));
    let mut high_body = b20;
    for _ in 0..240 {
        high_body = arena.intern_expr(ExprInput::App {
            fn_id: f_c,
            arg_id: high_body,
        });
    }
    let inner_lam = arena.intern_expr(ExprInput::Lam {
        binder_name: b_n,
        domain_ty: a_c,
        body: high_body,
        binder_info: BinderInfo::Default,
    });
    let mut term = arena.intern_expr(ExprInput::App {
        fn_id: inner_lam,
        arg_id: x_c,
    });
    for _ in 0..280 {
        term = arena.intern_expr(ExprInput::App {
            fn_id: f_c,
            arg_id: term,
        });
    }
    let mut ty = a_c;
    for _ in 0..260 {
        term = arena.intern_expr(ExprInput::Lam {
            binder_name: b_n,
            domain_ty: a_c,
            body: term,
            binder_info: BinderInfo::Default,
        });
        ty = arena.intern_expr(ExprInput::ForallE {
            binder_name: b_n,
            domain_ty: a_c,
            body: ty,
            binder_info: BinderInfo::Default,
        });
    }
    // Also exercise `MASK_WIDE_BVAR` (`BVar(150)`) at depth 260+.
    let b150 = arena.intern_expr(ExprInput::BVar(150));
    let wide_lam = arena.intern_expr(ExprInput::Lam {
        binder_name: b_n,
        domain_ty: a_c,
        body: b150,
        binder_info: BinderInfo::Default,
    });
    let mut wide_term = arena.intern_expr(ExprInput::App {
        fn_id: wide_lam,
        arg_id: x_c,
    });
    for _ in 0..280 {
        wide_term = arena.intern_expr(ExprInput::App {
            fn_id: f_c,
            arg_id: wide_term,
        });
    }
    let mut wide_ty = a_c;
    for _ in 0..260 {
        wide_term = arena.intern_expr(ExprInput::Lam {
            binder_name: b_n,
            domain_ty: a_c,
            body: wide_term,
            binder_info: BinderInfo::Default,
        });
        wide_ty = arena.intern_expr(ExprInput::ForallE {
            binder_name: b_n,
            domain_ty: a_c,
            body: wide_ty,
            binder_info: BinderInfo::Default,
        });
    }

    let d1 = arena.intern_name_str(NameId::ANONYMOUS, "deepHighUseCapture");
    arena.push_decl(Decl::Definition {
        name: d1,
        level_params: Box::new([]),
        ty,
        val: term,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([d1]),
    });
    let d2 = arena.intern_name_str(NameId::ANONYMOUS, "deepWideBvarCapture");
    arena.push_decl(Decl::Definition {
        name: d2,
        level_params: Box::new([]),
        ty: wide_ty,
        val: wide_term,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([d2]),
    });
    let _ = prop;
    arena.finalize_readonly();

    let handle = std::thread::Builder::new()
        .name("small-stack-issue380".to_string())
        .stack_size(1024 * 1024)
        .spawn(move || {
            let cfg = CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 0,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            };
            let (out, _) = check_arena_v2(&arena, cfg);
            assert!(
                matches!(out, KernelOutcome::Accepted),
                "deep depth-256 + HIGH_USE capture must succeed on 1 MiB stack, got {out:?}"
            );
        })
        .expect("spawn 1 MiB thread");
    handle.join().expect("1 MiB thread panicked or overflowed");
}
