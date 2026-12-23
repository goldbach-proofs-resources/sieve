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
