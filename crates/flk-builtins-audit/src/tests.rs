//! Unit tests for `flk-builtins-audit`.

use rustc_hash::FxHashSet;

use flk_ir::arena::intern::GlobalArena;
use flk_ir::types::{
    BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, LevelNode, NameId,
    RecursorInfo, RecursorRule, ReducibilityHints,
};

use crate::subset::{is_watched_leaf_segment, WATCHED_STATIC_PATHS};
use crate::{
    verify_builtins, verify_builtins_direct, BuiltinsPinWatchlist, CANONICAL_BUILTIN_NAMES,
    ERR_CODE,
};

const COMPANION_WATCHED_PATHS: &[&[&str]] = &[
    &["Nat", "pred"],
    &["Nat", "modCore"],
    &["Nat", "modCore", "go"],
    &["Nat", "div", "go"],
    &["Nat", "bitwise"],
    &["Nat", "le"],
    &["Nat", "le", "refl"],
    &["Nat", "le", "step"],
    &["Nat", "lt"],
    &["Nat", "decEq"],
    &["Nat", "decLe"],
    &["Nat", "decLt"],
    &["Bool", "and"],
    &["Bool", "or"],
    &["Bool", "bne"],
    &["Or"],
    &["Or", "inl"],
    &["Or", "inr"],
    &["And"],
    &["And", "intro"],
    &["PSigma"],
    &["PSigma", "mk"],
    &["Acc"],
    &["Acc", "intro"],
    &["Acc", "rec"],
    &["WellFounded"],
    &["WellFounded", "intro"],
    &["WellFounded", "rec"],
    &["WellFounded", "fix"],
    &["WellFounded", "fixF"],
    &["WellFounded", "Nat", "fix"],
    &["WellFounded", "Nat", "fix", "go"],
    &["Decidable"],
    &["dite"],
    &["ite"],
    &["Fin"],
    &["Fin", "mk"],
    &["BitVec"],
    &["BitVec", "ofFin"],
    &["UInt8"],
    &["UInt8", "ofBitVec"],
    &["UInt8", "ofNat"],
    &["UInt32", "ofBitVec"],
    &["UInt32", "mk"],
    &["Char", "mk"],
    &["Char", "ofNatAux"],
    &["List", "append"],
    &["List", "concat"],
    &["List", "flatMap"],
    &["List", "toByteArray"],
    &["List", "toByteArray", "loop"],
    &["List", "utf8Encode"],
    &["Array"],
    &["Array", "mk"],
    &["ByteArray", "mk"],
    &["ByteArray", "IsValidUTF8", "intro"],
    &["String", "utf8EncodeChar"],
];

#[test]
fn empty_arena_passes_verify_builtins_with_zero_verified() {
    let arena = GlobalArena::new();
    let report = verify_builtins(&arena).expect("empty arena should pass");
    assert_eq!(report.verified_count, 0);
    assert!(report.verified_names.is_empty());
}

#[test]
fn canonical_builtin_table_covers_at_least_39_unique_primitives() {
    let set: FxHashSet<&str> = CANONICAL_BUILTIN_NAMES.iter().copied().collect();
    assert_eq!(set.len(), CANONICAL_BUILTIN_NAMES.len());
    assert!(
        CANONICAL_BUILTIN_NAMES.len() >= 39,
        "expected at least 39 pinned primitives, got {}",
        CANONICAL_BUILTIN_NAMES.len()
    );
}

#[test]
fn builtins_watchlist_detects_direct_and_transitive_helper_modifications() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let prop = arena.intern_sort(LevelId::ZERO);
    let eb0 = arena.intern_bvar(0);

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_add = arena.intern_name_str(n_nat, "add");
    let n_helper = arena.intern_name_str(NameId::ANONYMOUS, "CustomHelper");
    let e_nat = arena.intern_const(n_nat, &[]);
    let e_helper = arena.intern_const(n_helper, &[]);

    arena.push_decl(Decl::Axiom {
        name: n_nat,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_helper,
        level_params: Box::default(),
        ty: e_nat,
        is_unsafe: false,
    });
    let add_ty_inner = arena.intern_forall(NameId::ANONYMOUS, e_nat, e_nat, BinderInfo::Default);
    let add_ty = arena.intern_forall(NameId::ANONYMOUS, e_nat, add_ty_inner, BinderInfo::Default);
    let add_val_inner = arena.intern_lam(NameId::ANONYMOUS, e_nat, e_helper, BinderInfo::Default);
    let add_val = arena.intern_lam(NameId::ANONYMOUS, e_nat, add_val_inner, BinderInfo::Default);
    arena.push_decl(Decl::Definition {
        name: n_add,
        level_params: Box::default(),
        ty: add_ty,
        val: add_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_add].into(),
    });

    let base_len = arena.decls.len();
    let wl = BuiltinsPinWatchlist::from_arena(&arena);

    let n_other = arena.intern_name_str(NameId::ANONYMOUS, "UserThm");
    let id_ty = arena.intern_forall(NameId::ANONYMOUS, prop, prop, BinderInfo::Default);
    let id_val = arena.intern_lam(NameId::ANONYMOUS, prop, eb0, BinderInfo::Default);
    arena.push_decl(Decl::Theorem {
        name: n_other,
        level_params: Box::default(),
        ty: id_ty,
        val: id_val,
        all: vec![n_other].into(),
    });
    assert!(!wl.delta_touches_builtins(&arena, base_len, &[], &[]));

    assert!(wl.delta_touches_builtins(&arena, base_len, &[1], &[]));

    let n_div = arena.intern_name_str(n_nat, "div");
    let n_div_go = arena.intern_name_str(n_div, "go");
    arena.push_decl(Decl::Axiom {
        name: n_div_go,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    assert!(wl.delta_touches_builtins(&arena, base_len, &[], &[]));
}

fn build_canonical_eq_arena(include_eq_rec: bool, forge_eq_rec_k_false: bool) -> GlobalArena {
    let mut arena = GlobalArena::new();
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let n_u1 = arena.intern_name_str(NameId::ANONYMOUS, "u_1");
    let n_eq = arena.intern_name_str(NameId::ANONYMOUS, "Eq");
    let n_refl = arena.intern_name_str(n_eq, "refl");
    let n_rec = arena.intern_name_str(n_eq, "rec");

    let lv_u = arena.intern_level(LevelNode::Param(n_u));
    let lv_u1 = arena.intern_level(LevelNode::Param(n_u1));
    let sort_u = arena.intern_sort(lv_u);
    let sort_u1 = arena.intern_sort(lv_u1);
    let prop = arena.intern_sort(LevelId::ZERO);

    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);
    let b4 = arena.intern_bvar(4);

    let eq_ty_2 = arena.intern_forall(NameId::ANONYMOUS, b1, prop, BinderInfo::Default);
    let eq_ty_1 = arena.intern_forall(NameId::ANONYMOUS, b0, eq_ty_2, BinderInfo::Default);
    let eq_ty = arena.intern_forall(NameId::ANONYMOUS, sort_u1, eq_ty_1, BinderInfo::Implicit);

    let eq_c = arena.intern_const(n_eq, &[lv_u1]);
    let eq_b1 = arena.intern_app(eq_c, b1);
    let eq_b1_b0 = arena.intern_app(eq_b1, b0);
    let eq_b1_b0_b0 = arena.intern_app(eq_b1_b0, b0);
    let refl_ty_1 = arena.intern_forall(NameId::ANONYMOUS, b0, eq_b1_b0_b0, BinderInfo::Default);
    let refl_ty = arena.intern_forall(NameId::ANONYMOUS, sort_u1, refl_ty_1, BinderInfo::Implicit);

    arena.push_decl(Decl::Inductive(InductiveInfo {
        name: n_eq,
        level_params: vec![n_u1].into(),
        ty: eq_ty,
        num_params: 2,
        num_indices: 1,
        all: vec![n_eq].into(),
        ctors: vec![n_refl].into(),
        num_nested: 0,
        is_rec: false,
        is_unsafe: false,
        is_reflexive: false,
    }));
    arena.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_refl,
        level_params: vec![n_u1].into(),
        ty: refl_ty,
        indep_ind: n_eq,
        cidx: 0,
        num_params: 2,
        num_fields: 0,
        is_unsafe: false,
    }));

    if include_eq_rec {
        let m_eq_0 = arena.intern_app(eq_c, b2);
        let m_eq_1 = arena.intern_app(m_eq_0, b1);
        let m_eq_2 = arena.intern_app(m_eq_1, b0);
        let m_r1 = arena.intern_forall(NameId::ANONYMOUS, m_eq_2, sort_u, BinderInfo::Default);
        let motive_ty = arena.intern_forall(NameId::ANONYMOUS, b1, m_r1, BinderInfo::Default);

        let refl_c = arena.intern_const(n_refl, &[lv_u1]);
        let r_app_0 = arena.intern_app(refl_c, b2);
        let r_app_1 = arena.intern_app(r_app_0, b1);
        let m_app_0 = arena.intern_app(b0, b1);
        let refl_minor_ty = arena.intern_app(m_app_0, r_app_1);

        let maj_0 = arena.intern_app(eq_c, b4);
        let maj_1 = arena.intern_app(maj_0, b3);
        let maj_2 = arena.intern_app(maj_1, b0);
        let ret_0 = arena.intern_app(b3, b1);
        let ret_1 = arena.intern_app(ret_0, b0);

        let t5 = arena.intern_forall(NameId::ANONYMOUS, maj_2, ret_1, BinderInfo::Default);
        let t4 = arena.intern_forall(NameId::ANONYMOUS, b3, t5, BinderInfo::Implicit);
        let t3 = arena.intern_forall(NameId::ANONYMOUS, refl_minor_ty, t4, BinderInfo::Default);
        let t2 = arena.intern_forall(NameId::ANONYMOUS, motive_ty, t3, BinderInfo::Implicit);
        let t1 = arena.intern_forall(NameId::ANONYMOUS, b0, t2, BinderInfo::Implicit);
        let rec_ty = arena.intern_forall(NameId::ANONYMOUS, sort_u1, t1, BinderInfo::Implicit);

        let rhs3 = arena.intern_lam(NameId::ANONYMOUS, refl_minor_ty, b0, BinderInfo::Default);
        let rhs2 = arena.intern_lam(NameId::ANONYMOUS, motive_ty, rhs3, BinderInfo::Implicit);
        let rhs1 = arena.intern_lam(NameId::ANONYMOUS, b0, rhs2, BinderInfo::Implicit);
        let rhs = arena.intern_lam(NameId::ANONYMOUS, sort_u1, rhs1, BinderInfo::Implicit);

        arena.push_decl(Decl::Recursor(RecursorInfo {
            name: n_rec,
            level_params: vec![n_u, n_u1].into(),
            ty: rec_ty,
            all: vec![n_eq].into(),
            num_params: 2,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecursorRule {
                ctor: n_refl,
                nfields: 0,
                rhs,
            }]
            .into(),
            k: !forge_eq_rec_k_false,
            is_unsafe: false,
        }));
    }
    arena
}

#[test]
fn ind104_canonical_eq_rec_verified_and_forged_eq_rec_rejected() {
    let ok_arena = build_canonical_eq_arena(true, false);
    let report = verify_builtins(&ok_arena).expect("canonical Eq.rec must pass");
    assert!(
        report.verified_names.contains(&"Eq.rec"),
        "verified_names must include Eq.rec, got {:?}",
        report.verified_names
    );

    let bad_k = build_canonical_eq_arena(true, true);
    let err = verify_builtins(&bad_k).expect_err("Eq.rec with k=false must fail");
    assert_eq!(err.code, ERR_CODE);

    let mut bad_ax = build_canonical_eq_arena(false, false);
    let n_eq = bad_ax.lookup_name_path(&["Eq"]).unwrap();
    let n_rec = bad_ax.intern_name_str(n_eq, "rec");
    let prop = bad_ax.intern_sort(LevelId::ZERO);
    bad_ax.push_decl(Decl::Axiom {
        name: n_rec,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    let err = verify_builtins(&bad_ax).expect_err("forged axiom Eq.rec must fail");
    assert_eq!(err.code, ERR_CODE);

    let mut orphan = GlobalArena::new();
    let n_eq2 = orphan.intern_name_str(NameId::ANONYMOUS, "Eq");
    let n_rec2 = orphan.intern_name_str(n_eq2, "rec");
    let prop2 = orphan.intern_sort(LevelId::ZERO);
    orphan.push_decl(Decl::Axiom {
        name: n_rec2,
        level_params: Box::default(),
        ty: prop2,
        is_unsafe: false,
    });
    let err = verify_builtins(&orphan).expect_err("orphan Eq.rec without Eq must fail");
    assert_eq!(err.code, ERR_CODE);

    let mut base = build_canonical_eq_arena(false, false);
    let wl = BuiltinsPinWatchlist::from_arena(&base);
    let base_len = base.decls.len();
    let n_eq3 = base.lookup_name_path(&["Eq"]).unwrap();
    let n_rec3 = base.intern_name_str(n_eq3, "rec");
    let prop3 = base.intern_sort(LevelId::ZERO);
    base.push_decl(Decl::Axiom {
        name: n_rec3,
        level_params: Box::default(),
        ty: prop3,
        is_unsafe: false,
    });
    assert!(wl.delta_touches_builtins(&base, base_len, &[], &[]));
}

#[test]
fn ind104_watched_paths_and_canonical_builtins_partition_is_exhaustive() {
    let canonical: FxHashSet<String> = CANONICAL_BUILTIN_NAMES
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let watched: Vec<String> = WATCHED_STATIC_PATHS.iter().map(|p| p.join(".")).collect();
    let watched_set: FxHashSet<String> = watched.iter().cloned().collect();
    assert_eq!(
        watched.len(),
        watched_set.len(),
        "WATCHED_STATIC_PATHS must not contain duplicate entries"
    );
    for name in &canonical {
        assert!(
            watched_set.contains(name),
            "CANONICAL_BUILTIN_NAMES entry `{name}` missing from WATCHED_STATIC_PATHS"
        );
    }
    let companions: FxHashSet<String> = COMPANION_WATCHED_PATHS
        .iter()
        .map(|p| p.join("."))
        .collect();
    assert_eq!(companions.len(), COMPANION_WATCHED_PATHS.len());
    for c in &companions {
        assert!(
            !canonical.contains(c),
            "path `{c}` listed in both CANONICAL_BUILTIN_NAMES and COMPANION_WATCHED_PATHS"
        );
        assert!(
            watched_set.contains(c),
            "companion path `{c}` missing from WATCHED_STATIC_PATHS"
        );
    }
    for w in &watched_set {
        assert!(
            canonical.contains(w) || companions.contains(w),
            "WATCHED_STATIC_PATHS entry `{w}` is neither canonical nor in COMPANION_WATCHED_PATHS"
        );
    }
    for &path in WATCHED_STATIC_PATHS {
        let leaf = *path.last().expect("non-empty watched path");
        assert!(
            is_watched_leaf_segment(leaf),
            "leaf `{leaf}` from `{}` missing from `is_watched_leaf_segment`",
            path.join(".")
        );
    }
    assert!(!is_watched_leaf_segment("DefinitelyNotABuiltinLeaf"));
}

#[test]
fn issue391_verify_builtins_direct_accepts_canonical_and_rejects_forged_and_unsafe() {
    use flk_kernel::{CheckPolicy, DirectProgramBuilder};

    {
        let mut b = DirectProgramBuilder::with_input_len(4096, CheckPolicy::StrictArena);
        let n_u = b.intern_name_str(NameId::ANONYMOUS, "u").unwrap();
        let l_u = b.intern_level(LevelNode::Param(n_u)).unwrap();
        let sort_u = b.push_sort(l_u).unwrap();
        let b0 = b.push_bvar(0).unwrap();
        let out_ty = b.push_forall(sort_u, sort_u).unwrap();
        let out_val = b.push_lam(sort_u, b0).unwrap();
        let n_out = b.intern_name_str(NameId::ANONYMOUS, "outParam").unwrap();
        b.push_def(
            n_out,
            &[n_u],
            out_ty,
            out_val,
            ReducibilityHints::Abbrev,
            DefinitionSafety::Safe,
        );
        let n_user = b.intern_name_str(NameId::ANONYMOUS, "UserProp").unwrap();
        let prop = b.push_sort(LevelId::ZERO).unwrap();
        b.push_axiom(n_user, &[], prop, false);
        let prog = b.finish();
        let report = verify_builtins_direct(&prog).expect("canonical DirectProgram passes");
        assert_eq!(report.verified_count, 1);
        assert_eq!(report.verified_names, vec!["outParam"]);
    }

    {
        let mut b = DirectProgramBuilder::with_input_len(4096, CheckPolicy::StrictArena);
        let n_nat = b.intern_name_str(NameId::ANONYMOUS, "Nat").unwrap();
        let prop = b.push_sort(LevelId::ZERO).unwrap();
        b.push_axiom(n_nat, &[], prop, false);
        let prog = b.finish();
        let err = verify_builtins_direct(&prog).expect_err("forged Nat must fail");
        assert_eq!(err.code, ERR_CODE);
    }

    {
        let mut b = DirectProgramBuilder::with_input_len(4096, CheckPolicy::OleanLibrary);
        let n_nat = b.intern_name_str(NameId::ANONYMOUS, "Nat").unwrap();
        let prop = b.push_sort(LevelId::ZERO).unwrap();
        b.push_axiom(n_nat, &[], prop, true);
        let prog = b.finish();
        let err = verify_builtins_direct(&prog).expect_err("unsafe Nat must fail");
        assert_eq!(err.code, ERR_CODE);
    }

    {
        let mut b = DirectProgramBuilder::with_input_len(4096, CheckPolicy::StrictArena);
        let n_u = b.intern_name_str(NameId::ANONYMOUS, "u").unwrap();
        let l_u = b.intern_level(LevelNode::Param(n_u)).unwrap();
        let sort_u = b.push_sort(l_u).unwrap();
        let prop = b.push_sort(LevelId::ZERO).unwrap();
        let out_ty = b.push_forall(sort_u, sort_u).unwrap();
        let bad_val = b.push_lam(sort_u, prop).unwrap();
        let n_out = b.intern_name_str(NameId::ANONYMOUS, "outParam").unwrap();
        b.push_def(
            n_out,
            &[n_u],
            out_ty,
            bad_val,
            ReducibilityHints::Abbrev,
            DefinitionSafety::Safe,
        );
        let prog = b.finish();
        let err = verify_builtins_direct(&prog).expect_err("forged outParam must fail");
        assert_eq!(err.code, ERR_CODE);
    }
}

#[test]
fn issue423_canonical_bool_and_nat_specs_accepted() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
    let n_false = arena.intern_name_str(n_bool, "false");
    let n_true = arena.intern_name_str(n_bool, "true");
    let e_bool = arena.intern_const(n_bool, &[]);
    arena.push_decl(Decl::Inductive(InductiveInfo {
        name: n_bool,
        level_params: Box::default(),
        ty: type0,
        num_params: 0,
        num_indices: 0,
        all: vec![n_bool].into(),
        ctors: vec![n_false, n_true].into(),
        num_nested: 0,
        is_rec: false,
        is_unsafe: false,
        is_reflexive: false,
    }));
    arena.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_false,
        level_params: Box::default(),
        ty: e_bool,
        indep_ind: n_bool,
        cidx: 0,
        num_params: 0,
        num_fields: 0,
        is_unsafe: false,
    }));
    arena.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_true,
        level_params: Box::default(),
        ty: e_bool,
        indep_ind: n_bool,
        cidx: 1,
        num_params: 0,
        num_fields: 0,
        is_unsafe: false,
    }));

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let e_nat = arena.intern_const(n_nat, &[]);
    let n_to_n = arena.intern_forall(NameId::ANONYMOUS, e_nat, e_nat, BinderInfo::Default);
    arena.push_decl(Decl::Inductive(InductiveInfo {
        name: n_nat,
        level_params: Box::default(),
        ty: type0,
        num_params: 0,
        num_indices: 0,
        all: vec![n_nat].into(),
        ctors: vec![n_zero, n_succ].into(),
        num_nested: 0,
        is_rec: true,
        is_unsafe: false,
        is_reflexive: false,
    }));
    arena.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_zero,
        level_params: Box::default(),
        ty: e_nat,
        indep_ind: n_nat,
        cidx: 0,
        num_params: 0,
        num_fields: 0,
        is_unsafe: false,
    }));
    arena.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_succ,
        level_params: Box::default(),
        ty: n_to_n,
        indep_ind: n_nat,
        cidx: 1,
        num_params: 0,
        num_fields: 1,
        is_unsafe: false,
    }));

    let report = verify_builtins(&arena).expect("canonical Bool and Nat must pass");
    assert_eq!(report.verified_count, 6);
}

#[test]
fn issue423_declarative_spec_rejects_swapped_bool_ctors_and_bad_nat_succ() {
    // 1. Bool with swapped constructors (`[true, false]`) must be rejected.
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let n_bool = arena.intern_name_str(NameId::ANONYMOUS, "Bool");
    let n_false = arena.intern_name_str(n_bool, "false");
    let n_true = arena.intern_name_str(n_bool, "true");
    let e_bool = arena.intern_const(n_bool, &[]);
    arena.push_decl(Decl::Inductive(InductiveInfo {
        name: n_bool,
        level_params: Box::default(),
        ty: type0,
        num_params: 0,
        num_indices: 0,
        all: vec![n_bool].into(),
        ctors: vec![n_true, n_false].into(),
        num_nested: 0,
        is_rec: false,
        is_unsafe: false,
        is_reflexive: false,
    }));
    arena.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_true,
        level_params: Box::default(),
        ty: e_bool,
        indep_ind: n_bool,
        cidx: 0,
        num_params: 0,
        num_fields: 0,
        is_unsafe: false,
    }));
    arena.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_false,
        level_params: Box::default(),
        ty: e_bool,
        indep_ind: n_bool,
        cidx: 1,
        num_params: 0,
        num_fields: 0,
        is_unsafe: false,
    }));
    let err = verify_builtins(&arena).expect_err("swapped Bool ctors must fail");
    assert_eq!(err.code, ERR_CODE);

    // 2. Nat.succ with wrong signature (`Nat -> Nat -> Nat`) must be rejected.
    let mut arena2 = GlobalArena::new();
    let l1 = arena2.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena2.intern_sort(l1);
    let n_nat = arena2.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena2.intern_name_str(n_nat, "zero");
    let n_succ = arena2.intern_name_str(n_nat, "succ");
    let e_nat = arena2.intern_const(n_nat, &[]);
    let n_to_n = arena2.intern_forall(NameId::ANONYMOUS, e_nat, e_nat, BinderInfo::Default);
    let bad_succ_ty = arena2.intern_forall(NameId::ANONYMOUS, e_nat, n_to_n, BinderInfo::Default);
    arena2.push_decl(Decl::Inductive(InductiveInfo {
        name: n_nat,
        level_params: Box::default(),
        ty: type0,
        num_params: 0,
        num_indices: 0,
        all: vec![n_nat].into(),
        ctors: vec![n_zero, n_succ].into(),
        num_nested: 0,
        is_rec: true,
        is_unsafe: false,
        is_reflexive: false,
    }));
    arena2.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_zero,
        level_params: Box::default(),
        ty: e_nat,
        indep_ind: n_nat,
        cidx: 0,
        num_params: 0,
        num_fields: 0,
        is_unsafe: false,
    }));
    arena2.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_succ,
        level_params: Box::default(),
        ty: bad_succ_ty,
        indep_ind: n_nat,
        cidx: 1,
        num_params: 0,
        num_fields: 1,
        is_unsafe: false,
    }));
    let err = verify_builtins(&arena2).expect_err("forged Nat.succ signature must fail");
    assert_eq!(err.code, ERR_CODE);

    // 3. Bool marked `is_rec = true` (with canonical ctors) must be rejected solely by `check_ind_spec`.
    let mut arena3 = GlobalArena::new();
    let l1 = arena3.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena3.intern_sort(l1);
    let n_bool = arena3.intern_name_str(NameId::ANONYMOUS, "Bool");
    let n_false = arena3.intern_name_str(n_bool, "false");
    let n_true = arena3.intern_name_str(n_bool, "true");
    let e_bool = arena3.intern_const(n_bool, &[]);
    arena3.push_decl(Decl::Inductive(InductiveInfo {
        name: n_bool,
        level_params: Box::default(),
        ty: type0,
        num_params: 0,
        num_indices: 0,
        all: vec![n_bool].into(),
        ctors: vec![n_false, n_true].into(),
        num_nested: 0,
        is_rec: true,
        is_unsafe: false,
        is_reflexive: false,
    }));
    arena3.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_false,
        level_params: Box::default(),
        ty: e_bool,
        indep_ind: n_bool,
        cidx: 0,
        num_params: 0,
        num_fields: 0,
        is_unsafe: false,
    }));
    arena3.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_true,
        level_params: Box::default(),
        ty: e_bool,
        indep_ind: n_bool,
        cidx: 1,
        num_params: 0,
        num_fields: 0,
        is_unsafe: false,
    }));
    let err = verify_builtins(&arena3).expect_err("Bool with is_rec=true must fail check_ind_spec");
    assert_eq!(err.code, ERR_CODE);
}

#[test]
fn issue419_audit_program_view_consuming_post_check_accepts_rejects_and_skips_on_error() {
    use flk_ir::types::KernelOutcome;
    use flk_kernel::check_arena_v2_consuming_with_post_check;
    use flk_kernel::decl::CheckConfig;

    // 1. Canonical `outParam` passes consuming verification + zero-copy `verify_builtins_view`.
    {
        let mut arena = GlobalArena::new();
        let u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(u));
        let sort_u = arena.intern_sort(lu);
        let n_out = arena.intern_name_str(NameId::ANONYMOUS, "outParam");
        let ty = arena.intern_forall(NameId::ANONYMOUS, sort_u, sort_u, BinderInfo::Default);
        let b0 = arena.intern_bvar(0);
        let val = arena.intern_lam(NameId::ANONYMOUS, sort_u, b0, BinderInfo::Default);
        arena.push_decl(Decl::Definition {
            name: n_out,
            level_params: vec![u].into(),
            ty,
            val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: vec![n_out].into(),
        });
        let mut called = false;
        let (outcome, _) =
            check_arena_v2_consuming_with_post_check(&mut arena, CheckConfig::default(), |view| {
                called = true;
                let report = crate::verify_builtins_view(view)?;
                assert_eq!(report.verified_names, vec!["outParam"]);
                Ok(())
            });
        assert!(called, "post_check must run after Accepted");
        assert!(matches!(outcome, KernelOutcome::Accepted));
    }

    // 2. Well-typed but forged `outParam` (constant `Prop` instead of identity) passes kernel
    //    checking, then fails closed in zero-copy `verify_builtins_view`.
    {
        let mut arena = GlobalArena::new();
        let u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(u));
        let sort_u = arena.intern_sort(lu);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_out = arena.intern_name_str(NameId::ANONYMOUS, "outParam");
        let ty = arena.intern_forall(NameId::ANONYMOUS, sort_u, type0, BinderInfo::Default);
        let val = arena.intern_lam(NameId::ANONYMOUS, sort_u, prop, BinderInfo::Default);
        arena.push_decl(Decl::Definition {
            name: n_out,
            level_params: vec![u].into(),
            ty,
            val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: vec![n_out].into(),
        });
        let (outcome, _) =
            check_arena_v2_consuming_with_post_check(&mut arena, CheckConfig::default(), |view| {
                crate::verify_builtins_view(view).map(|_| ())
            });
        match outcome {
            KernelOutcome::Rejected(err) => assert_eq!(err.code, ERR_CODE),
            other => panic!("expected BUILTIN_PIN_VIOLATION, got {other:?}"),
        }
    }

    // 3. Ill-typed arena MUST fail kernel checking WITHOUT invoking `post_check`.
    {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let n_bad = arena.intern_name_str(NameId::ANONYMOUS, "BadDef");
        arena.push_decl(Decl::Definition {
            name: n_bad,
            level_params: Box::default(),
            ty: prop,
            val: type0, // type mismatch: Type 0 : Type 1 != Prop
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: vec![n_bad].into(),
        });
        let mut called = false;
        let (outcome, _) =
            check_arena_v2_consuming_with_post_check(&mut arena, CheckConfig::default(), |_view| {
                called = true;
                Ok(())
            });
        assert!(
            !called,
            "post_check must NEVER run on an unverified/rejected arena"
        );
        assert!(matches!(outcome, KernelOutcome::Rejected(_)));
    }
}

#[test]
fn pr436_verify_builtins_rejects_unsafe_and_partial_watched_decls() {
    for (label, safety) in [
        ("unsafe", DefinitionSafety::Unsafe),
        ("partial", DefinitionSafety::Partial),
    ] {
        let mut arena = GlobalArena::new();
        let u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(u));
        let sort_u = arena.intern_sort(lu);
        let b0 = arena.intern_bvar(0);
        let n_out = arena.intern_name_str(NameId::ANONYMOUS, "outParam");
        let ty = arena.intern_forall(NameId::ANONYMOUS, sort_u, sort_u, BinderInfo::Default);
        let val = arena.intern_lam(NameId::ANONYMOUS, sort_u, b0, BinderInfo::Default);
        arena.push_decl(Decl::Definition {
            name: n_out,
            level_params: vec![u].into(),
            ty,
            val,
            hints: ReducibilityHints::Abbrev,
            safety,
            all: vec![n_out].into(),
        });
        let err = crate::verify_builtins(&arena)
            .expect_err(&format!("{label} watched builtin must be rejected"));
        assert_eq!(err.code, ERR_CODE, "{label} error: {err:?}");
    }

    // Also verify unsafe watched Axiom is rejected cleanly via subset audit.
    {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        arena.push_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: true,
        });
        let err = crate::verify_builtins(&arena).expect_err("unsafe Nat axiom must be rejected");
        assert_eq!(err.code, ERR_CODE);
    }
}

#[derive(Clone, Copy)]
struct AuditUtf8Cfg {
    lean438_mode: bool,
    forged_char_false_branch: bool,
    append_lparams: usize,
    flat_map_lparams: usize,
    utf8_enc_lparams: usize,
    concat_lparams: usize,
    to_ba_lparams: usize,
    append_as_thm: bool,
}

impl Default for AuditUtf8Cfg {
    fn default() -> Self {
        Self {
            lean438_mode: true,
            forged_char_false_branch: false,
            append_lparams: 1,
            flat_map_lparams: 2,
            utf8_enc_lparams: 0,
            concat_lparams: 1,
            to_ba_lparams: 0,
            append_as_thm: false,
        }
    }
}

fn run_audit_char_and_utf8_fixture(cfg: AuditUtf8Cfg) -> Result<(), flk_ir::types::KernelError> {
    use crate::families::{BoolFamily, ListFamily, NatFamily};
    use crate::nat_ops::VerifiedNatOps;
    use crate::string_ops::{check_char_family_strict, verify_utf8_encode_chain, UInt32Repr};
    use crate::subset::{AuditDeclIndex, LevelPool};
    use crate::PinTc;
    use flk_ir::types::ExprId;
    use flk_kernel::audit_support::AuditProgram;

    struct B(std::cell::RefCell<GlobalArena>);
    impl B {
        fn new() -> Self {
            Self(std::cell::RefCell::new(GlobalArena::new()))
        }
        fn nm(&self, parent: NameId, seg: &str) -> NameId {
            self.0.borrow_mut().intern_name_str(parent, seg)
        }
        fn lvl(&self, node: LevelNode) -> LevelId {
            self.0.borrow_mut().intern_level(node)
        }
        fn sort(&self, l: LevelId) -> ExprId {
            self.0.borrow_mut().intern_sort(l)
        }
        fn bvar(&self, i: u32) -> ExprId {
            self.0.borrow_mut().intern_bvar(i)
        }
        fn cnst(&self, n: NameId, ls: &[LevelId]) -> ExprId {
            self.0.borrow_mut().intern_const(n, ls)
        }
        fn nat_u64(&self, v: u64) -> ExprId {
            self.0.borrow_mut().intern_nat_u64(v)
        }
        fn proj(&self, s: NameId, i: u32, e: ExprId) -> ExprId {
            self.0.borrow_mut().intern_proj(s, i, e)
        }
        fn app(&self, f: ExprId, x: ExprId) -> ExprId {
            self.0.borrow_mut().intern_app(f, x)
        }
        fn apps(&self, mut f: ExprId, xs: &[ExprId]) -> ExprId {
            for &x in xs {
                f = self.app(f, x);
            }
            f
        }
        fn pis(&self, ds: &[ExprId], mut body: ExprId) -> ExprId {
            for &d in ds.iter().rev() {
                body = self.0.borrow_mut().intern_forall(
                    NameId::ANONYMOUS,
                    d,
                    body,
                    BinderInfo::Default,
                );
            }
            body
        }
        fn lams(&self, ds: &[ExprId], mut body: ExprId) -> ExprId {
            for &d in ds.iter().rev() {
                body =
                    self.0
                        .borrow_mut()
                        .intern_lam(NameId::ANONYMOUS, d, body, BinderInfo::Default);
            }
            body
        }
        fn push_decl(&self, d: Decl) {
            self.0.borrow_mut().push_decl(d);
        }
        fn push_ind(
            &self,
            inds: Vec<InductiveInfo>,
            ctors: Vec<ConstructorInfo>,
            recs: Vec<RecursorInfo>,
        ) {
            self.0.borrow_mut().push_inductive_block(inds, ctors, recs);
        }
        fn into_inner(self) -> GlobalArena {
            self.0.into_inner()
        }
    }

    let b = B::new();
    let l1 = b.lvl(LevelNode::Succ(LevelId::ZERO));
    let prop = b.sort(LevelId::ZERO);
    let type0 = b.sort(l1);
    let u = b.nm(NameId::ANONYMOUS, "u");
    let v = b.nm(NameId::ANONYMOUS, "v");
    let w = b.nm(NameId::ANONYMOUS, "w");
    let lu = b.lvl(LevelNode::Param(u));
    let lv = b.lvl(LevelNode::Param(v));
    let lsu = b.lvl(LevelNode::Succ(lu));
    let lsv = b.lvl(LevelNode::Succ(lv));
    let su = b.sort(lu);
    let sv = b.sort(lv);
    let type_u = b.sort(lsu);
    let type_v = b.sort(lsv);
    let (b0, b1, b2, b3, b4, b5) = (
        b.bvar(0),
        b.bvar(1),
        b.bvar(2),
        b.bvar(3),
        b.bvar(4),
        b.bvar(5),
    );
    let mk_lparams = |n: usize| -> Box<[NameId]> {
        match n {
            0 => Box::new([]),
            1 => Box::new([u]),
            2 => Box::new([u, v]),
            _ => Box::new([u, v, w]),
        }
    };

    // Canonical `Nat`
    let nat = b.nm(NameId::ANONYMOUS, "Nat");
    let zero = b.nm(nat, "zero");
    let succ = b.nm(nat, "succ");
    let nc = b.cnst(nat, &[]);
    let zc = b.cnst(zero, &[]);
    let sc = b.cnst(succ, &[]);
    b.push_ind(
        vec![InductiveInfo {
            name: nat,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([nat]),
            ctors: Box::new([zero, succ]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: zero,
                level_params: Box::new([]),
                ty: nc,
                indep_ind: nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: succ,
                level_params: Box::new([]),
                ty: b.pis(&[nc], nc),
                indep_ind: nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![],
    );

    // Canonical `Bool` + `Bool.rec`
    let bool_n = b.nm(NameId::ANONYMOUS, "Bool");
    let b_false = b.nm(bool_n, "false");
    let b_true = b.nm(bool_n, "true");
    let b_rec = b.nm(bool_n, "rec");
    let bool_c = b.cnst(bool_n, &[]);
    let bf_c = b.cnst(b_false, &[]);
    let bt_c = b.cnst(b_true, &[]);
    let bm_ty = b.pis(&[bool_c], su);
    let b_rec_ty = b.pis(
        &[bm_ty, b.app(b0, bf_c), b.app(b1, bt_c), bool_c],
        b.app(b3, b0),
    );
    let b_rf = b.lams(&[bm_ty, b.app(b0, bf_c), b.app(b1, bt_c)], b1);
    let b_rt = b.lams(&[bm_ty, b.app(b0, bf_c), b.app(b1, bt_c)], b0);
    b.push_ind(
        vec![InductiveInfo {
            name: bool_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([bool_n]),
            ctors: Box::new([b_false, b_true]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: b_false,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: bool_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: b_true,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: bool_n,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: b_rec,
            level_params: Box::new([u]),
            ty: b_rec_ty,
            all: Box::new([bool_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: b_false,
                    nfields: 0,
                    rhs: b_rf,
                },
                RecursorRule {
                    ctor: b_true,
                    nfields: 0,
                    rhs: b_rt,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );
    let brec1 = b.cnst(b_rec, &[l1]);

    // `Or`, `And`, `Nat.le`
    let or_n = b.nm(NameId::ANONYMOUS, "Or");
    let or_inl = b.nm(or_n, "inl");
    let or_inr = b.nm(or_n, "inr");
    let or_c = b.cnst(or_n, &[]);
    b.push_ind(
        vec![InductiveInfo {
            name: or_n,
            level_params: Box::new([]),
            ty: b.pis(&[prop, prop], prop),
            num_params: 2,
            num_indices: 0,
            all: Box::new([or_n]),
            ctors: Box::new([or_inl, or_inr]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: or_inl,
                level_params: Box::new([]),
                ty: b.pis(&[prop, prop, b1], b.apps(or_c, &[b2, b1])),
                indep_ind: or_n,
                cidx: 0,
                num_params: 2,
                num_fields: 1,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: or_inr,
                level_params: Box::new([]),
                ty: b.pis(&[prop, prop, b0], b.apps(or_c, &[b2, b1])),
                indep_ind: or_n,
                cidx: 1,
                num_params: 2,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![],
    );

    let and_n = b.nm(NameId::ANONYMOUS, "And");
    let and_intro = b.nm(and_n, "intro");
    let and_c = b.cnst(and_n, &[]);
    b.push_ind(
        vec![InductiveInfo {
            name: and_n,
            level_params: Box::new([]),
            ty: b.pis(&[prop, prop], prop),
            num_params: 2,
            num_indices: 0,
            all: Box::new([and_n]),
            ctors: Box::new([and_intro]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: and_intro,
            level_params: Box::new([]),
            ty: b.pis(&[prop, prop, b1, b1], b.apps(and_c, &[b3, b2])),
            indep_ind: and_n,
            cidx: 0,
            num_params: 2,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![],
    );

    let nat_le = b.nm(nat, "le");
    let le_refl = b.nm(nat_le, "refl");
    let le_step = b.nm(nat_le, "step");
    let le_c = b.cnst(nat_le, &[]);
    b.push_ind(
        vec![InductiveInfo {
            name: nat_le,
            level_params: Box::new([]),
            ty: b.pis(&[nc, nc], prop),
            num_params: 1,
            num_indices: 1,
            all: Box::new([nat_le]),
            ctors: Box::new([le_refl, le_step]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: le_refl,
                level_params: Box::new([]),
                ty: b.pis(&[nc], b.apps(le_c, &[b0, b0])),
                indep_ind: nat_le,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: le_step,
                level_params: Box::new([]),
                ty: b.pis(
                    &[nc, nc, b.apps(le_c, &[b1, b0])],
                    b.apps(le_c, &[b2, b.app(sc, b1)]),
                ),
                indep_ind: nat_le,
                cidx: 1,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            },
        ],
        vec![],
    );

    // `True`
    let true_n = b.nm(NameId::ANONYMOUS, "True");
    let true_intro = b.nm(true_n, "intro");
    let true_c = b.cnst(true_n, &[]);
    let true_intro_c = b.cnst(true_intro, &[]);
    b.push_ind(
        vec![InductiveInfo {
            name: true_n,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([true_n]),
            ctors: Box::new([true_intro]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: true_intro,
            level_params: Box::new([]),
            ty: true_c,
            indep_ind: true_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![],
    );

    // `Nat.{add,pow,div,mod,ble}` stubs for `VerifiedNatOps`
    let nat_bin_ty = b.pis(&[nc, nc], nc);
    let nat_ble_ty = b.pis(&[nc, nc], bool_c);
    let nat_add = b.nm(nat, "add");
    let nat_pow = b.nm(nat, "pow");
    let nat_div = b.nm(nat, "div");
    let nat_mod = b.nm(nat, "mod");
    let nat_ble = b.nm(nat, "ble");
    for (nm, ty) in [
        (nat_add, nat_bin_ty),
        (nat_pow, nat_bin_ty),
        (nat_div, nat_bin_ty),
        (nat_mod, nat_bin_ty),
        (nat_ble, nat_ble_ty),
    ] {
        b.push_decl(Decl::Axiom {
            name: nm,
            level_params: Box::new([]),
            ty,
            is_unsafe: false,
        });
    }
    let add_c = b.cnst(nat_add, &[]);
    let pow_c = b.cnst(nat_pow, &[]);
    let div_c = b.cnst(nat_div, &[]);
    let mod_c = b.cnst(nat_mod, &[]);
    let ble_c = b.cnst(nat_ble, &[]);

    // `Fin`, `BitVec`, `UInt8`, `UInt32`, `Char`
    let fin = b.nm(NameId::ANONYMOUS, "Fin");
    let fin_mk = b.nm(fin, "mk");
    let fin_c = b.cnst(fin, &[]);
    let fin_mk_c = b.cnst(fin_mk, &[]);
    b.push_ind(
        vec![InductiveInfo {
            name: fin,
            level_params: Box::new([]),
            ty: b.pis(&[nc], type0),
            num_params: 1,
            num_indices: 0,
            all: Box::new([fin]),
            ctors: Box::new([fin_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: fin_mk,
            level_params: Box::new([]),
            ty: b.pis(
                &[nc, nc, b.apps(le_c, &[b.app(sc, b0), b1])],
                b.app(fin_c, b2),
            ),
            indep_ind: fin,
            cidx: 0,
            num_params: 1,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![],
    );

    let bv = b.nm(NameId::ANONYMOUS, "BitVec");
    let bv_of_fin = b.nm(bv, "ofFin");
    let bv_c = b.cnst(bv, &[]);
    let bv_of_fin_c = b.cnst(bv_of_fin, &[]);
    let n2 = b.nat_u64(2);
    let n8 = b.nat_u64(8);
    let n32 = b.nat_u64(32);
    let n256 = b.nat_u64(256);
    let n2p32 = b.nat_u64(1u64 << 32);
    b.push_ind(
        vec![InductiveInfo {
            name: bv,
            level_params: Box::new([]),
            ty: b.pis(&[nc], type0),
            num_params: 1,
            num_indices: 0,
            all: Box::new([bv]),
            ctors: Box::new([bv_of_fin]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: bv_of_fin,
            level_params: Box::new([]),
            ty: b.pis(
                &[nc, b.app(fin_c, b.apps(pow_c, &[n2, b0]))],
                b.app(bv_c, b1),
            ),
            indep_ind: bv,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![],
    );

    let u8_n = b.nm(NameId::ANONYMOUS, "UInt8");
    let u8_ctor = b.nm(u8_n, "ofBitVec");
    let u8_c = b.cnst(u8_n, &[]);
    let u8_ctor_c = b.cnst(u8_ctor, &[]);
    b.push_ind(
        vec![InductiveInfo {
            name: u8_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([u8_n]),
            ctors: Box::new([u8_ctor]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: u8_ctor,
            level_params: Box::new([]),
            ty: b.pis(&[b.app(bv_c, n8)], u8_c),
            indep_ind: u8_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![],
    );
    let u8_of_nat = b.nm(u8_n, "ofNat");
    b.push_decl(Decl::Definition {
        name: u8_of_nat,
        level_params: Box::new([]),
        ty: b.pis(&[nc], u8_c),
        val: b.lams(
            &[nc],
            b.app(
                u8_ctor_c,
                b.apps(
                    bv_of_fin_c,
                    &[
                        n8,
                        b.apps(fin_mk_c, &[n256, b.apps(mod_c, &[b0, n256]), true_intro_c]),
                    ],
                ),
            ),
        ),
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([u8_of_nat]),
    });
    let u8_on_c = b.cnst(u8_of_nat, &[]);

    let u32_n = b.nm(NameId::ANONYMOUS, "UInt32");
    let u32_ctor = b.nm(u32_n, "ofBitVec");
    let u32_c = b.cnst(u32_n, &[]);
    let u32_ctor_c = b.cnst(u32_ctor, &[]);
    b.push_ind(
        vec![InductiveInfo {
            name: u32_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([u32_n]),
            ctors: Box::new([u32_ctor]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: u32_ctor,
            level_params: Box::new([]),
            ty: b.pis(&[b.app(bv_c, n32)], u32_c),
            indep_ind: u32_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![],
    );

    let char_n = b.nm(NameId::ANONYMOUS, "Char");
    let char_mk = b.nm(char_n, "mk");
    let char_c = b.cnst(char_n, &[]);
    let char_mk_c = b.cnst(char_mk, &[]);
    let c_d800 = b.nat_u64(0xd800);
    let c_e000 = b.nat_u64(0xe000);
    let c_110000 = b.nat_u64(0x110000);
    let v_u32_nat = b.proj(fin, 0, b.proj(bv, 0, b.proj(u32_n, 0, b0)));
    let valid_char_prop = b.apps(
        or_c,
        &[
            b.apps(le_c, &[b.app(sc, v_u32_nat), c_d800]),
            b.apps(
                and_c,
                &[
                    b.apps(le_c, &[c_e000, v_u32_nat]),
                    b.apps(le_c, &[b.app(sc, v_u32_nat), c_110000]),
                ],
            ),
        ],
    );
    b.push_ind(
        vec![InductiveInfo {
            name: char_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([char_n]),
            ctors: Box::new([char_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: char_mk,
            level_params: Box::new([]),
            ty: b.pis(&[u32_c, valid_char_prop], char_c),
            indep_ind: char_n,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![],
    );

    // Lean 4.38 `Char.ofNat` (3-level nested `Bool.rec` decision tree without `Bool.or`/`Bool.and`)
    let char_of_nat = b.nm(char_n, "ofNat");
    let mk_char = |cp: ExprId| -> ExprId {
        let fin_v = b.apps(fin_mk_c, &[n2p32, cp, true_intro_c]);
        let bv_v = b.apps(bv_of_fin_c, &[n32, fin_v]);
        b.apps(char_mk_c, &[b.app(u32_ctor_c, bv_v), true_intro_c])
    };
    let n1 = b.nat_u64(1);
    let char_fallback = mk_char(if cfg.forged_char_false_branch { n1 } else { zc });
    let char_zero = mk_char(zc);
    let char_b0 = mk_char(b0);
    let succ_b0 = b.app(sc, b0);
    let cond_lo = b.apps(ble_c, &[succ_b0, c_d800]);
    let cond_hi1 = b.apps(ble_c, &[c_e000, b0]);
    let cond_hi2 = b.apps(ble_c, &[succ_b0, c_110000]);
    let char_mot = b.lams(&[bool_c], char_c);
    let br2 = b.apps(brec1, &[char_mot, char_fallback, char_b0, cond_hi2]);
    let br1 = b.apps(brec1, &[char_mot, char_zero, br2, cond_hi1]);
    let char_on_body = b.apps(brec1, &[char_mot, br1, char_b0, cond_lo]);
    b.push_decl(Decl::Definition {
        name: char_of_nat,
        level_params: Box::new([]),
        ty: b.pis(&[nc], char_c),
        val: b.lams(&[nc], char_on_body),
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([char_of_nat]),
    });

    // `List.{u}` + `List.rec`, `Array.{u}`, `ByteArray`
    let list = b.nm(NameId::ANONYMOUS, "List");
    let nil = b.nm(list, "nil");
    let cons = b.nm(list, "cons");
    let list_rec = b.nm(list, "rec");
    let list_u_c = b.cnst(list, &[lu]);
    let nil_u_c = b.cnst(nil, &[lu]);
    let cons_u_c = b.cnst(cons, &[lu]);
    let list_rec_vu_c = b.cnst(list_rec, &[lv, lu]);
    let list_a = b.app(list_u_c, b0);
    let list_a1 = b.app(list_u_c, b1);
    let list_a2 = b.app(list_u_c, b2);
    let list_a3 = b.app(list_u_c, b3);
    let lm_ty = b.pis(&[list_a], sv);
    let lmn_ty = b.app(b0, b.app(nil_u_c, b1));
    let lmc_ty = b.pis(
        &[b2, list_a3, b.app(b3, b0)],
        b.app(b4, b.apps(cons_u_c, &[b5, b2, b1])),
    );
    let lrec_ty = b.pis(&[type_u, lm_ty, lmn_ty, lmc_ty, list_a3], b.app(b3, b0));
    let lrhs_nil = b.lams(&[type_u, lm_ty, lmn_ty, lmc_ty], b1);
    let lrhs_cons = b.lams(
        &[type_u, lm_ty, lmn_ty, lmc_ty, b3, b.app(list_u_c, b4)],
        b.apps(b2, &[b1, b0, b.apps(list_rec_vu_c, &[b5, b4, b3, b2, b0])]),
    );
    b.push_ind(
        vec![InductiveInfo {
            name: list,
            level_params: Box::new([u]),
            ty: b.pis(&[type_u], type_u),
            num_params: 1,
            num_indices: 0,
            all: Box::new([list]),
            ctors: Box::new([nil, cons]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: nil,
                level_params: Box::new([u]),
                ty: b.pis(&[type_u], list_a),
                indep_ind: list,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: cons,
                level_params: Box::new([u]),
                ty: b.pis(&[type_u, b0, list_a1], list_a2),
                indep_ind: list,
                cidx: 1,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: list_rec,
            level_params: Box::new([v, u]),
            ty: lrec_ty,
            all: Box::new([list]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: nil,
                    nfields: 0,
                    rhs: lrhs_nil,
                },
                RecursorRule {
                    ctor: cons,
                    nfields: 2,
                    rhs: lrhs_cons,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    let array = b.nm(NameId::ANONYMOUS, "Array");
    let array_mk = b.nm(array, "mk");
    let array_u_c = b.cnst(array, &[lu]);
    b.push_ind(
        vec![InductiveInfo {
            name: array,
            level_params: Box::new([u]),
            ty: b.pis(&[type_u], type_u),
            num_params: 1,
            num_indices: 0,
            all: Box::new([array]),
            ctors: Box::new([array_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: array_mk,
            level_params: Box::new([u]),
            ty: b.pis(&[type_u, list_a], b.app(array_u_c, b1)),
            indep_ind: array,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![],
    );

    let ba = b.nm(NameId::ANONYMOUS, "ByteArray");
    let ba_mk = b.nm(ba, "mk");
    let ba_c = b.cnst(ba, &[]);
    let ba_mk_c = b.cnst(ba_mk, &[]);
    let arr0_u8 = b.app(b.cnst(array, &[LevelId::ZERO]), u8_c);
    b.push_ind(
        vec![InductiveInfo {
            name: ba,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([ba]),
            ctors: Box::new([ba_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: ba_mk,
            level_params: Box::new([]),
            ty: b.pis(&[arr0_u8], ba_c),
            indep_ind: ba,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![],
    );

    // `List.append` (with configurable level params / Theorem kind; body only uses `u` so an
    // unused extra `v` tests `check_def_lparams` directly without crashing `Levels::instantiate`).
    let append = b.nm(list, "append");
    let append_ty = b.pis(&[type_u, list_a, list_a1], list_a2);
    let lrec_su_u = b.cnst(list_rec, &[lsu, lu]);
    let app_mot = b.lams(&[b.app(list_u_c, b2)], b.app(list_u_c, b3));
    let app_step = b.lams(
        &[b2, b.app(list_u_c, b3), b.app(list_u_c, b4)],
        b.apps(cons_u_c, &[b5, b2, b0]),
    );
    let append_val = b.lams(
        &[type_u, list_a, list_a1],
        b.apps(lrec_su_u, &[b2, app_mot, b0, app_step, b1]),
    );
    if cfg.append_as_thm {
        b.push_decl(Decl::Theorem {
            name: append,
            level_params: mk_lparams(cfg.append_lparams),
            ty: append_ty,
            val: append_val,
            all: Box::new([append]),
        });
    } else {
        b.push_decl(Decl::Definition {
            name: append,
            level_params: mk_lparams(cfg.append_lparams),
            ty: append_ty,
            val: append_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([append]),
        });
    }

    // `List.flatMap`
    let flat_map = b.nm(list, "flatMap");
    let list_v_c = b.cnst(list, &[lv]);
    let nil_v_c = b.cnst(nil, &[lv]);
    let append_v_c = b.cnst(append, &[lv]);
    let lrec_sv_u = b.cnst(list_rec, &[lsv, lu]);
    let f_ty = b.pis(&[b1], b.app(list_v_c, b1));
    let fm_ty = b.pis(
        &[type_u, type_v, f_ty, b.app(list_u_c, b2)],
        b.app(list_v_c, b2),
    );
    let fm_mot = b.lams(&[b.app(list_u_c, b3)], b.app(list_v_c, b3));
    let fm_nil = b.app(nil_v_c, b2);
    let fm_step = b.lams(
        &[b3, b.app(list_u_c, b4), b.app(list_v_c, b4)],
        b.apps(append_v_c, &[b5, b.app(b4, b2), b0]),
    );
    b.push_decl(Decl::Definition {
        name: flat_map,
        level_params: mk_lparams(cfg.flat_map_lparams),
        ty: fm_ty,
        val: b.lams(
            &[type_u, type_v, f_ty, b.app(list_u_c, b2)],
            b.apps(lrec_sv_u, &[b3, fm_mot, fm_nil, fm_step, b0]),
        ),
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([flat_map]),
    });

    // `String.utf8EncodeChar`
    let str_n = b.nm(NameId::ANONYMOUS, "String");
    let enc_char = b.nm(str_n, "utf8EncodeChar");
    let list0_u8 = b.app(b.cnst(list, &[LevelId::ZERO]), u8_c);
    let nil0_u8 = b.app(b.cnst(nil, &[LevelId::ZERO]), u8_c);
    let cons0_u8 = b.app(b.cnst(cons, &[LevelId::ZERO]), u8_c);
    let v_nat = b.proj(
        fin,
        0,
        b.proj(bv, 0, b.proj(u32_n, 0, b.proj(char_n, 0, b0))),
    );
    let mk_bytes = |specs: &[(u64, u64, u64)]| -> ExprId {
        let mut acc = nil0_u8;
        for &(d, m, t) in specs.iter().rev() {
            let mut x = v_nat;
            for (k, op_c) in [(d, div_c), (m, mod_c), (t, add_c)] {
                if k != 0 {
                    x = b.apps(op_c, &[x, b.nat_u64(k)]);
                }
            }
            acc = b.apps(cons0_u8, &[b.app(u8_on_c, x), acc]);
        }
        acc
    };
    let b1_list = mk_bytes(&[(0, 0, 0)]);
    let b2_list = mk_bytes(&[(64, 0x20, 0xc0), (0, 0x40, 0x80)]);
    let b3_list = mk_bytes(&[(4096, 0x10, 0xe0), (64, 0x40, 0x80), (0, 0x40, 0x80)]);
    let b4_list = mk_bytes(&[
        (262_144, 0x08, 0xf0),
        (4096, 0x40, 0x80),
        (64, 0x40, 0x80),
        (0, 0x40, 0x80),
    ]);
    let lu8_mot = b.lams(&[bool_c], list0_u8);
    let e3 = b.apps(
        brec1,
        &[
            lu8_mot,
            b4_list,
            b3_list,
            b.apps(ble_c, &[v_nat, b.nat_u64(0xffff)]),
        ],
    );
    let e2 = b.apps(
        brec1,
        &[
            lu8_mot,
            e3,
            b2_list,
            b.apps(ble_c, &[v_nat, b.nat_u64(0x7ff)]),
        ],
    );
    let e1 = b.apps(
        brec1,
        &[
            lu8_mot,
            e2,
            b1_list,
            b.apps(ble_c, &[v_nat, b.nat_u64(0x7f)]),
        ],
    );
    b.push_decl(Decl::Definition {
        name: enc_char,
        level_params: Box::new([]),
        ty: b.pis(&[char_c], list0_u8),
        val: b.lams(&[char_c], e1),
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([enc_char]),
    });

    let list0_char = b.app(b.cnst(list, &[LevelId::ZERO]), char_c);
    let enc_char_c = b.cnst(enc_char, &[]);
    let flat_map_00 = b.cnst(flat_map, &[LevelId::ZERO, LevelId::ZERO]);
    let flat_bytes = b.apps(flat_map_00, &[char_c, u8_c, enc_char_c, b0]);
    let arr0_mk_u8 = b.app(b.cnst(array_mk, &[LevelId::ZERO]), u8_c);

    let utf8_enc = b.nm(list, "utf8Encode");
    let utf8_enc_val = if cfg.lean438_mode {
        b.lams(&[list0_char], b.app(ba_mk_c, b.app(arr0_mk_u8, flat_bytes)))
    } else {
        let concat = b.nm(list, "concat");
        let concat_ty = b.pis(&[type_u, list_a, b1], list_a2);
        let cat_mot = b.lams(&[b.app(list_u_c, b2)], b.app(list_u_c, b3));
        let cat_nil = b.apps(cons_u_c, &[b2, b0, b.app(nil_u_c, b2)]);
        let cat_step = b.lams(
            &[b2, b.app(list_u_c, b3), b.app(list_u_c, b4)],
            b.apps(cons_u_c, &[b5, b2, b0]),
        );
        b.push_decl(Decl::Definition {
            name: concat,
            level_params: mk_lparams(cfg.concat_lparams),
            ty: concat_ty,
            val: b.lams(
                &[type_u, list_a, b1],
                b.apps(lrec_su_u, &[b2, cat_mot, cat_nil, cat_step, b1]),
            ),
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([concat]),
        });
        let to_ba = b.nm(list, "toByteArray");
        let to_ba_loop = b.nm(to_ba, "loop");
        let lrec_1_0 = b.cnst(list_rec, &[l1, LevelId::ZERO]);
        let concat0_u8 = b.app(b.cnst(concat, &[LevelId::ZERO]), u8_c);
        let ba_to_ba = b.pis(&[ba_c], ba_c);
        let loop_mot = b.lams(&[list0_u8], ba_to_ba);
        let loop_nil = b.lams(&[ba_c], b0);
        let r_list = b.proj(array, 0, b.proj(ba, 0, b0));
        let r_next = b.app(
            ba_mk_c,
            b.app(arr0_mk_u8, b.apps(concat0_u8, &[r_list, b3])),
        );
        let loop_step = b.lams(&[u8_c, list0_u8, ba_to_ba, ba_c], b.app(b1, r_next));
        b.push_decl(Decl::Definition {
            name: to_ba_loop,
            level_params: Box::new([]),
            ty: b.pis(&[list0_u8, ba_c], ba_c),
            val: b.lams(
                &[list0_u8],
                b.apps(lrec_1_0, &[u8_c, loop_mot, loop_nil, loop_step, b0]),
            ),
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([to_ba_loop]),
        });
        let to_ba_loop_c = b.cnst(to_ba_loop, &[]);
        let ba_empty = b.app(ba_mk_c, b.app(arr0_mk_u8, nil0_u8));
        b.push_decl(Decl::Definition {
            name: to_ba,
            level_params: mk_lparams(cfg.to_ba_lparams),
            ty: b.pis(&[list0_u8], ba_c),
            val: b.lams(&[list0_u8], b.apps(to_ba_loop_c, &[b0, ba_empty])),
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([to_ba]),
        });
        b.lams(&[list0_char], b.app(b.cnst(to_ba, &[]), flat_bytes))
    };
    b.push_decl(Decl::Definition {
        name: utf8_enc,
        level_params: mk_lparams(cfg.utf8_enc_lparams),
        ty: b.pis(&[list0_char], ba_c),
        val: utf8_enc_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([utf8_enc]),
    });
    let a = b.into_inner();

    let decl_indices: Vec<flk_ir::types::DeclId> = (0..a.decls.len() as u32)
        .map(flk_ir::types::DeclId)
        .collect();
    let audit_prog = AuditProgram::from_arena_subset(&a, &decl_indices).unwrap();
    let nat_fam = NatFamily { nat, zero, succ };
    let bool_fam = BoolFamily {
        bool_n,
        false_n: b_false,
        true_n: b_true,
        rec: Some(b_rec),
    };
    let list_fam = ListFamily { list, nil, cons };
    let verified_nat = VerifiedNatOps {
        add: Some(nat_add),
        pow: Some(nat_pow),
        div: Some(nat_div),
        mod_n: Some(nat_mod),
        ble: Some(nat_ble),
        ..VerifiedNatOps::default()
    };
    let u32_r = UInt32Repr::BitVec {
        u32_n,
        bitvec_n: bv,
        fin_n: fin,
    };

    audit_prog.with_view(&a, |view| {
        let idx = AuditDeclIndex::build(view)?;
        let mut pool = LevelPool::new(view.levels());
        view.with_eval(|ev| {
            let mut tc = PinTc::new(ev);
            check_char_family_strict(
                view,
                &idx,
                &mut pool,
                &mut tc,
                Some(nat_fam),
                Some(bool_fam),
                &verified_nat,
                Some(u32_r),
            )?;
            verify_utf8_encode_chain(
                view,
                &idx,
                &mut tc,
                nat_fam,
                bool_fam,
                list_fam,
                &verified_nat,
                u32_r,
                char_n,
                ba,
                u8_n,
                bv,
                fin,
            )?;
            Ok(())
        })
    })
}

#[test]
fn issue589_audit_utf8_chain_canonical_accepts() {
    run_audit_char_and_utf8_fixture(AuditUtf8Cfg::default())
        .expect("Lean 4.38 Char.ofNat (instDecidableOr) + direct List.utf8Encode must pass audit");
    run_audit_char_and_utf8_fixture(AuditUtf8Cfg {
        lean438_mode: false,
        ..AuditUtf8Cfg::default()
    })
    .expect("Lean 4.36/4.37 List.toByteArray utf8Encode chain must pass audit");
}

#[test]
fn issue589_audit_utf8_chain_rejects_forged_char_lparams_and_non_def() {
    let cases: &[(&str, AuditUtf8Cfg)] = &[
        (
            "forged_char_of_nat_false_branch",
            AuditUtf8Cfg {
                forged_char_false_branch: true,
                ..AuditUtf8Cfg::default()
            },
        ),
        (
            "List.append.{u,v}",
            AuditUtf8Cfg {
                append_lparams: 2,
                ..AuditUtf8Cfg::default()
            },
        ),
        (
            "List.flatMap.{u}",
            AuditUtf8Cfg {
                flat_map_lparams: 1,
                ..AuditUtf8Cfg::default()
            },
        ),
        (
            "List.utf8Encode.{u}",
            AuditUtf8Cfg {
                utf8_enc_lparams: 1,
                ..AuditUtf8Cfg::default()
            },
        ),
        (
            "List.concat.{u,v}",
            AuditUtf8Cfg {
                lean438_mode: false,
                concat_lparams: 2,
                ..AuditUtf8Cfg::default()
            },
        ),
        (
            "List.toByteArray.{u}",
            AuditUtf8Cfg {
                lean438_mode: false,
                to_ba_lparams: 1,
                ..AuditUtf8Cfg::default()
            },
        ),
        (
            "List.append_as_theorem",
            AuditUtf8Cfg {
                append_as_thm: true,
                ..AuditUtf8Cfg::default()
            },
        ),
    ];
    for &(label, cfg) in cases {
        let err = run_audit_char_and_utf8_fixture(cfg).expect_err(&format!(
            "{label}: audit must reject with BUILTIN_PIN_VIOLATION"
        ));
        assert_eq!(err.code, ERR_CODE, "{label}: {err:?}");
    }
}
