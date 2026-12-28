use super::classify::*;
use super::lower::*;
use super::*;
use crate::arena::intern::{expr_uses, GlobalArena};
use crate::types::{
    packed_tag, BinderInfo, Decl, DefinitionSafety, ExprId, ExprTag, LevelNode, NameId, PackedExpr,
    ReducibilityHints,
};
use crate::CheckPolicy;

use crate::types::{ExprHot, KernelOutcome, LevelId};

#[test]
fn ind205_const_name_out_of_bounds_28bit_alias_rejected() {
    let mut a = GlobalArena::new();
    let n_valid = a.intern_name_str(NameId::ANONYMOUS, "ValidAx");
    let prop = a.intern_sort(LevelId::ZERO);
    let d0 = a.push_decl(Decl::Axiom {
        name: n_valid,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    // Positive baseline: valid Const passes all three translation paths.
    let valid_const = a.intern_const(n_valid, &[]);
    let n_ok = a.intern_name_str(NameId::ANONYMOUS, "UsesValid");
    let d_ok = a.push_decl(Decl::Axiom {
        name: n_ok,
        level_params: Box::new([]),
        ty: valid_const,
        is_unsafe: false,
    });
    assert!(OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 2).is_ok());
    assert!(OwnedProgram::from_arena_subset(&a, &[d0, d_ok]).is_ok());

    // Forge a Const whose `hot.a` sets bit 28 on top of `n_valid.0`; without bounds checking
    // `SrcExpr::new` would silently mask `hot.a & A_MASK` back to `n_valid.0`.
    let forged_name = (1u32 << 28) | n_valid.0;
    let forged_id = a.push_forged_expr_hot(
        ExprHot {
            tag: ExprTag::Const,
            flags: 0,
            loose_bvar_range: 0,
            a: forged_name,
            b: 0,
            c: 0,
        },
        0,
    );
    let n_bad = a.intern_name_str(NameId::ANONYMOUS, "UsesForged");
    let d_bad = a.push_decl(Decl::Axiom {
        name: n_bad,
        level_params: Box::new([]),
        ty: forged_id,
        is_unsafe: false,
    });

    // 1. Parallel translation path (`translate_exprs_parallel` directly, plus `from_arena`).
    #[cfg(feature = "native-io")]
    {
        let mut par = OwnedProgram::new();
        let err_par_direct = par
            .translate_exprs_parallel(&a, 2)
            .expect_err("forged 28-bit aliasing Const must fail translate_exprs_parallel");
        assert!(
            matches!(err_par_direct.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "INVALID_NAME"),
            "expected INVALID_NAME from translate_exprs_parallel"
        );
    }
    let err_par = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 2)
        .err()
        .expect("forged 28-bit aliasing Const must fail from_arena");
    assert!(
        matches!(err_par.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "INVALID_NAME"),
        "expected INVALID_NAME from from_arena"
    );

    // 2. Sequential incremental path (`sync_exprs`).
    let mut inc = OwnedProgram::new();
    let err_sync = inc
        .sync_exprs(&a)
        .expect_err("forged 28-bit aliasing Const must fail sync_exprs");
    assert!(
        matches!(err_sync.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "INVALID_NAME"),
        "expected INVALID_NAME from sync_exprs"
    );

    // 3. Subset translation path (`from_arena_subset`).
    let err_sub = OwnedProgram::from_arena_subset(&a, &[d0, d_bad])
        .err()
        .expect("forged 28-bit aliasing Const must fail from_arena_subset");
    assert!(
        matches!(err_sub.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "INVALID_NAME"),
        "expected INVALID_NAME from from_arena_subset"
    );
}

#[test]
fn ind205_from_arena_subset_rejects_cycles_and_accepts_diamonds() {
    // 1. Valid shared DAG diamond: `App(d1, d1)` where `d1 = App(prop, prop)`.
    {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let d1 = a.intern_app(prop, prop);
        let d2 = a.intern_app(d1, d1);
        let n = a.intern_name_str(NameId::ANONYMOUS, "Diamond");
        let did = a.push_decl(Decl::Axiom {
            name: n,
            level_params: Box::new([]),
            ty: d2,
            is_unsafe: false,
        });
        let owned = OwnedProgram::from_arena_subset(&a, &[did])
            .expect("valid shared DAG diamond must succeed");
        assert_eq!(owned.decls.len(), 1);
        assert!((owned.decls[0].ty as usize) < owned.nodes.len());
    }

    // 2. Direct self-cycle: `e = App(e, e)` (in normal `PackedExpr` storage).
    {
        let mut a = GlobalArena::new();
        let cyc_id = ExprId(a.expr_packed.len() as u32);
        a.expr_packed
            .push(PackedExpr::new(packed_tag::APP, cyc_id.0, cyc_id.0).raw());
        a.expr_uses.push(0);
        let n = a.intern_name_str(NameId::ANONYMOUS, "SelfCycle");
        let did = a.push_decl(Decl::Axiom {
            name: n,
            level_params: Box::new([]),
            ty: cyc_id,
            is_unsafe: false,
        });
        let err = OwnedProgram::from_arena_subset(&a, &[did])
            .err()
            .expect("self-cyclic expression must be rejected");
        assert!(
            matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CYCLIC_EXPR"),
            "expected CYCLIC_EXPR for self-cycle"
        );
    }

    // 3. Mutual 2-cycle: `e0 = Lam(prop, e1)`, `e1 = App(e0, prop)`.
    {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let e0 = ExprId(a.expr_packed.len() as u32);
        let e1 = ExprId(e0.0 + 1);
        a.push_forged_expr_hot(
            ExprHot {
                tag: ExprTag::Lam,
                flags: 0,
                loose_bvar_range: 0,
                a: prop.0,
                b: e1.0,
                c: 0,
            },
            0,
        );
        a.push_forged_expr_hot(
            ExprHot {
                tag: ExprTag::App,
                flags: 0,
                loose_bvar_range: 0,
                a: e0.0,
                b: prop.0,
                c: 0,
            },
            0,
        );
        let n = a.intern_name_str(NameId::ANONYMOUS, "MutualCycle");
        let did = a.push_decl(Decl::Axiom {
            name: n,
            level_params: Box::new([]),
            ty: e0,
            is_unsafe: false,
        });
        let err = OwnedProgram::from_arena_subset(&a, &[did])
            .err()
            .expect("mutual 2-cycle expression must be rejected");
        assert!(
            matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CYCLIC_EXPR"),
            "expected CYCLIC_EXPR for mutual cycle"
        );
    }
}

#[test]
fn issue389_p1_mdata_error_rolls_back_mdata_tables_cleanly() {
    let build_bad_mdata_arena = |prefix_extra: usize| -> (GlobalArena, usize) {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        // Sync a clean prefix first.
        let mut cur = prop;
        for _ in 0..prefix_extra {
            cur = a.intern_app(cur, prop);
        }
        let prefix_len = a.expr_packed.len();
        // Add a valid MData followed by an out-of-bounds MData in the new tail.
        let valid_mdata_id = a
            .push_forged_expr_hot(
                ExprHot {
                    tag: ExprTag::MData,
                    flags: 0,
                    loose_bvar_range: 0,
                    a: prop.0,
                    b: 0,
                    c: 0,
                },
                0,
            )
            .0;
        let bad_mdata_id = a.expr_packed.len() as u32;
        a.push_forged_expr_hot(
            ExprHot {
                tag: ExprTag::MData,
                flags: 0,
                loose_bvar_range: 0,
                a: bad_mdata_id + 10, // out of bounds target
                b: 0,
                c: 0,
            },
            0,
        );
        // Also include a LetE in the failing tail to verify auxiliary tables roll back too.
        a.push_forged_expr_hot(
            ExprHot {
                tag: ExprTag::LetE,
                flags: 0,
                loose_bvar_range: 0,
                a: prop.0,
                b: valid_mdata_id,
                c: prop.0,
            },
            0,
        );
        (a, prefix_len)
    };

    // 1. Sequential `sync_exprs_up_to` failure must roll back `mdata_bits`, `mdata_target`,
    // `has_any_mdata`, `exprs`, and `lets` cleanly.
    {
        let (a, prefix_len) = build_bad_mdata_arena(4);
        let mut owned = OwnedProgram::new();
        owned
            .sync_exprs_up_to(&a, prefix_len)
            .expect("clean prefix");
        let err = owned
            .sync_exprs_up_to(&a, a.expr_packed.len())
            .expect_err("malformed MData must fail sync_exprs_up_to");
        assert!(matches!(
            err.into_outcome(),
            KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXPR"
        ));
        assert_eq!(owned.synced_exprs, prefix_len);
        assert_eq!(owned.nodes.len(), prefix_len);
        assert!(owned.lets.is_empty());
        assert!(!owned.has_any_mdata);
        assert!(owned.mdata_target.is_empty());
        assert!(owned.mdata_bits.iter().all(|&w| w == 0));
    }

    // 2. Parallel `translate_exprs_range_parallel` failure must likewise leave zero stale state.
    #[cfg(feature = "native-io")]
    {
        let (a, prefix_len) = build_bad_mdata_arena(4);
        let mut owned = OwnedProgram::new();
        owned
            .sync_exprs_up_to(&a, prefix_len)
            .expect("clean prefix");
        let err = owned
            .translate_exprs_range_parallel(&a, a.expr_packed.len(), 2)
            .expect_err("malformed MData must fail translate_exprs_range_parallel");
        assert!(matches!(
            err.into_outcome(),
            KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXPR"
        ));
        assert_eq!(owned.synced_exprs, prefix_len);
        assert_eq!(owned.nodes.len(), prefix_len);
        assert!(owned.lets.is_empty());
        assert!(!owned.has_any_mdata);
        assert!(owned.mdata_target.is_empty());
        assert!(owned.mdata_bits.iter().all(|&w| w == 0));
    }
}

#[test]
fn issue419_unified_decl_all_validates_member_name_bounds() {
    let mut a = GlobalArena::new();
    let n_a = a.intern_name_str(NameId::ANONYMOUS, "A");
    let n_b = a.intern_name_str(NameId::ANONYMOUS, "B");
    assert!(check_decl_all(&a, n_a, &[n_a]).is_ok());
    assert!(check_decl_all(&a, n_a, &[n_a, n_b]).is_ok());
    // Lean 4.38 official kernel & Mathlib.Util.CompileInductive allow non-self/empty/dup `.all`
    // metadata on `def`/`thm`/`opaque` as long as every `NameId` is interned and in bounds.
    assert!(check_decl_all(&a, n_a, &[]).is_ok());
    assert!(check_decl_all(&a, n_a, &[n_b]).is_ok());
    assert!(check_decl_all(&a, n_a, &[n_a, n_a]).is_ok());
    let oob = NameId(a.name_count() as u32);
    assert!(check_decl_all(&a, n_a, &[oob]).is_err());
    assert!(check_decl_all(&a, n_a, &[n_a, oob]).is_err());
}

#[test]
fn pr436_subset_partial_sentinel_preserves_by_name_and_check_invariants() {
    use crate::audit_support::{AuditProgramView, AuditSlot};
    use crate::check::Check;
    use crate::nat::Primitives;
    use crate::SharedNaturals;

    let mut a = GlobalArena::new();
    let prop = a.intern_sort(LevelId::ZERO);
    let n_part = a.intern_name_str(NameId::ANONYMOUS, "PartialWatched");
    let n_unsf = a.intern_name_str(NameId::ANONYMOUS, "UnsafeWatched");
    let d_part = a.push_decl(Decl::Definition {
        name: n_part,
        level_params: Box::default(),
        ty: prop,
        val: prop,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Partial,
        all: vec![n_part].into(),
    });
    let d_unsf = a.push_decl(Decl::Definition {
        name: n_unsf,
        level_params: Box::default(),
        ty: prop,
        val: prop,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Unsafe,
        all: vec![n_unsf].into(),
    });

    let mut owned = OwnedProgram::from_arena_subset(&a, &[d_part, d_unsf])
        .expect("subset with partial and unsafe decls must succeed");
    assert!(owned.compiler_partials.is_empty());
    assert_eq!(owned.by_name[n_part.0 as usize], SKIPPED_PARTIAL);
    assert_eq!(owned.by_name[n_unsf.0 as usize], SKIPPED_UNSAFE);

    // `flag_for_encoded` and `rebuild_name_flags` must not index empty `compiler_partials`.
    assert_eq!(owned.flag_for_encoded(SKIPPED_PARTIAL), 0);
    assert_eq!(owned.flag_for_encoded(SKIPPED_UNSAFE), 0);
    owned.rebuild_name_flags(&a.levels);
    assert_eq!(owned.name_flags[n_part.0 as usize], 0);
    assert_eq!(owned.name_flags[n_unsf.0 as usize], 0);

    let view = owned.view(&a);
    // `Check::decl` with `allow_partials = true` must return UNKNOWN_CONST, never panic OOB.
    let naturals = SharedNaturals::default();
    let prim = Primitives::new(&view);
    let mut check = Check::new(&view, prim, &naturals);
    check.limit = u32::MAX;
    check.allow_partials = true;
    for name in [n_part, n_unsf] {
        let err = check
            .decl(name.0)
            .expect_err("skipped partial/unsafe must return UNKNOWN_CONST");
        assert!(matches!(
            err.into_outcome(),
            KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"
        ));
    }

    // `AuditProgramView::get_slot` still distinguishes Partial vs Unsafe accurately.
    let audit_view = AuditProgramView::new(&view);
    assert!(matches!(audit_view.get_slot(n_part), AuditSlot::Partial));
    assert!(matches!(audit_view.get_slot(n_unsf), AuditSlot::Unsafe));
}

#[test]
fn issue425_from_arena_consuming_zero_copy_parity_and_oob_rejection() {
    let build_rich = || -> GlobalArena {
        let mut a = GlobalArena::new_uninterned();
        let u_name = a.intern_name_str(NameId::ANONYMOUS, "u");
        let v_name = a.intern_name_str(NameId::ANONYMOUS, "v");
        let ax_name = a.intern_name_str(NameId::ANONYMOUS, "Ax425");
        let def_name = a.intern_name_str(NameId::ANONYMOUS, "Def425");
        let s_name = a.intern_name_str(NameId::ANONYMOUS, "S425");
        let lu = a.intern_level(LevelNode::Param(u_name));
        let lv = a.intern_level(LevelNode::Param(v_name));
        let prop = a.push_uninterned_sort(LevelId::ZERO);
        let c0 = a.push_uninterned_const(ax_name, &[]);
        let c1 = a.push_uninterned_const(ax_name, &[lu]);
        let c2 = a.push_uninterned_const(ax_name, &[lu, lv]);
        let md1 = a.push_uninterned_mdata(c1);
        let md2 = a.push_uninterned_mdata(md1);
        let app = a.push_uninterned_app(c0, md2);
        let n32 = a.push_uninterned_nat_u64(42);
        let n64 = a.push_uninterned_nat_u64(1u64 << 40);
        let nbig = a.push_uninterned_nat_big(&BigUint::from(1u128 << 80));
        let st = a.push_uninterned_str("hello425");
        let proj = a.push_uninterned_proj(s_name, 2, app);
        let let_e = a.push_uninterned_let(u_name, prop, n64, proj, true);
        let b0 = a.push_uninterned_bvar(0);
        let lam = a.push_uninterned_lam(u_name, prop, b0, BinderInfo::Implicit);
        let pi = a.push_uninterned_forall(v_name, prop, prop, BinderInfo::Default);
        let lhs0 = a.push_uninterned_app(c2, n32);
        let lhs = a.push_uninterned_app(lhs0, nbig);
        let rhs0 = a.push_uninterned_app(st, let_e);
        let rhs = a.push_uninterned_app(rhs0, lam);
        let _combo = a.push_uninterned_app(lhs, rhs);
        a.push_decl(Decl::Axiom {
            name: ax_name,
            level_params: Box::new([u_name, v_name]),
            ty: pi,
            is_unsafe: false,
        });
        a.push_decl(Decl::Definition {
            name: def_name,
            level_params: Box::new([u_name, v_name]),
            ty: pi,
            val: md2,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([def_name]),
        });
        a
    };

    for workers in [1usize, 2usize] {
        let base = build_rich();
        let mut consumed = build_rich();
        let ref_owned = OwnedProgram::from_arena(&base, CheckPolicy::StrictArena, workers).unwrap();
        let con_owned =
            OwnedProgram::from_arena_consuming(&mut consumed, CheckPolicy::StrictArena, workers)
                .unwrap();
        assert!(consumed.expr_packed.is_empty());
        assert!(consumed.decls.is_empty());
        assert_eq!(con_owned.nodes, ref_owned.nodes);
        assert_eq!(con_owned.lets, ref_owned.lets);
        assert_eq!(con_owned.projs, ref_owned.projs);
        assert_eq!(con_owned.nat64s, ref_owned.nat64s);
        assert_eq!(con_owned.decls.len(), ref_owned.decls.len());
        for (c, r) in con_owned.decls.iter().zip(ref_owned.decls.iter()) {
            assert_eq!(c.name, r.name);
            assert_eq!(c.ty, r.ty);
        }
    }

    // OOB Sort level rejected cleanly by `from_arena_consuming`.
    let mut bad = GlobalArena::new_uninterned();
    bad.expr_packed
        .push(PackedExpr::new(packed_tag::SORT, 0, 999).raw());
    bad.expr_uses.push(0);
    let err = OwnedProgram::from_arena_consuming(&mut bad, CheckPolicy::StrictArena, 1)
        .err()
        .expect("OOB Sort level must fail from_arena_consuming");
    assert!(matches!(
        err.into_outcome(),
        KernelOutcome::Rejected(ref e) if e.code == "INVALID_LEVEL"
    ));

    // Cyclic MData rejected cleanly by `from_arena_consuming`.
    let mut cyc = GlobalArena::new_uninterned();
    cyc.expr_packed
        .push(PackedExpr::new(packed_tag::MDATA, 0, 0).raw());
    cyc.expr_uses.push(0);
    let err = OwnedProgram::from_arena_consuming(&mut cyc, CheckPolicy::StrictArena, 1)
        .err()
        .expect("cyclic MData must fail from_arena_consuming");
    assert!(matches!(
        err.into_outcome(),
        KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXPR"
    ));
}

#[test]
fn pr459_p0_consuming_parallel_singleton_in_const_spans_no_panic() {
    let mut a = GlobalArena::new_uninterned();
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let nc = a.intern_name_str(NameId::ANONYMOUS, "C");
    let lu = a.intern_level(LevelNode::Param(nu));
    // Push >= 65_536 expressions so `from_arena_consuming` runs the parallel path.
    for _ in 0..65_540 {
        a.expr_packed
            .push(PackedExpr::new(packed_tag::SORT, 0, LevelId::ZERO.0).raw());
        a.expr_uses.push(0);
    }
    // Explicitly store a `count == 1` span with `lid < SINGLETON_CAP` AND a `count == 0` span
    // inside `const_spans` (previously panicked OOB on `remap[SINGLETON_BIT | lid]` in parallel path).
    a.cold_levels.push(lu);
    a.expr_wide.const_spans.push((0, 1)); // span_id = 1
    a.expr_wide.const_spans.push((0, 0)); // span_id = 2
    let c1_idx = a.expr_packed.len();
    a.expr_packed
        .push(PackedExpr::new(packed_tag::CONST, nc.0, 1).raw());
    a.expr_uses.push(expr_uses::OPEN_LEVELS);
    let c0_idx = a.expr_packed.len();
    a.expr_packed
        .push(PackedExpr::new(packed_tag::CONST, nc.0, 2).raw());
    a.expr_uses.push(0);

    let owned = OwnedProgram::from_arena_consuming(&mut a, CheckPolicy::StrictArena, 4)
        .expect("parallel consuming lowering must handle singleton/empty const_spans");
    let c1 = owned.nodes[c1_idx];
    let c0 = owned.nodes[c0_idx];
    assert_eq!(c1.tag(), TAG_CONST);
    assert_eq!(owned.lists.get(c1.b()), &[lu.0]);
    assert_eq!(c0.tag(), TAG_CONST);
    assert!(owned.lists.get(c0.b()).is_empty());
}

#[test]
fn pr459_p1_consuming_unvalidated_arena_with_extra_theorems_rejects_cleanly() {
    use crate::arena::intern::InductiveBlockSpan;
    use crate::decl::CheckConfig;

    // 1. Invalid packed tag (14) + non-empty `extra_theorems` -> clean Reject, zero panic.
    {
        let mut a = GlobalArena::new_uninterned();
        let nt = a.intern_name_str(NameId::ANONYMOUS, "T");
        let prop = a.intern_sort(LevelId::ZERO);
        let bad_expr = ExprId(a.expr_packed.len() as u32);
        a.expr_packed.push(PackedExpr::new(14, 0, 0).raw());
        a.expr_uses.push(0);
        let td = Decl::Theorem {
            name: nt,
            level_params: Box::new([]),
            ty: bad_expr,
            val: prop,
            all: Box::new([nt]),
        };
        a.push_decl(td.clone());
        a.extra_theorems.push(td);
        let (outcome, _) = crate::check_arena_v2_consuming(&mut a, CheckConfig::default());
        assert!(
            matches!(outcome, KernelOutcome::Rejected(_)),
            "expected clean Rejected, got {outcome:?}"
        );
    }

    // 2. OOB `WIDE` overflow index + non-empty `extra_theorems` -> clean Reject, zero panic.
    {
        let mut a = GlobalArena::new_uninterned();
        let nt = a.intern_name_str(NameId::ANONYMOUS, "TWide");
        let prop = a.intern_sort(LevelId::ZERO);
        let bad_wide = ExprId(a.expr_packed.len() as u32);
        a.expr_packed
            .push(PackedExpr::new(packed_tag::WIDE, 0, 999).raw());
        a.expr_uses.push(0);
        let td = Decl::Theorem {
            name: nt,
            level_params: Box::new([]),
            ty: bad_wide,
            val: prop,
            all: Box::new([nt]),
        };
        a.push_decl(td.clone());
        a.extra_theorems.push(td);
        let (outcome, _) = crate::check_arena_v2_consuming(&mut a, CheckConfig::default());
        assert!(
            matches!(outcome, KernelOutcome::Rejected(_)),
            "expected clean Rejected, got {outcome:?}"
        );
    }

    // 3. OOB `inductive_blocks` span + non-empty `extra_theorems` -> clean Reject, zero panic.
    {
        let mut a = GlobalArena::new_uninterned();
        let nt = a.intern_name_str(NameId::ANONYMOUS, "TSpan");
        let prop = a.intern_sort(LevelId::ZERO);
        let td = Decl::Theorem {
            name: nt,
            level_params: Box::new([]),
            ty: prop,
            val: prop,
            all: Box::new([nt]),
        };
        a.push_decl(td.clone());
        a.inductive_blocks.push(InductiveBlockSpan {
            types_start: 0,
            types_end: 1,
            ctors_start: 1,
            ctors_end: 1,
            recs_start: 1,
            recs_end: 99,
        });
        a.extra_theorems.push(td);
        let (outcome, _) = crate::check_arena_v2_consuming(&mut a, CheckConfig::default());
        assert!(
            matches!(outcome, KernelOutcome::Rejected(_)),
            "expected clean Rejected, got {outcome:?}"
        );
    }

    // 4. Valid arena + cyclic `extra_theorems` -> still rejected with `CYCLIC_DECL`.
    {
        let mut a = GlobalArena::new();
        let nt = a.intern_name_str(NameId::ANONYMOUS, "TCycle");
        let prop = a.intern_sort(LevelId::ZERO);
        let self_ref = a.intern_const(nt, &[]);
        a.push_decl(Decl::Axiom {
            name: nt,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        a.extra_theorems.push(Decl::Theorem {
            name: nt,
            level_params: Box::new([]),
            ty: prop,
            val: self_ref,
            all: Box::new([nt]),
        });
        let (outcome, _) = crate::check_arena_v2_consuming(&mut a, CheckConfig::default());
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "CYCLIC_DECL"),
            "expected CYCLIC_DECL, got {outcome:?}"
        );
    }

    // 5. Valid arena + mismatched signature `extra_theorems` -> rejected with `INVALID_EXTRA_THEOREM`.
    {
        let mut a = GlobalArena::new();
        let nt = a.intern_name_str(NameId::ANONYMOUS, "TMismatch");
        let prop = a.intern_sort(LevelId::ZERO);
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        a.push_decl(Decl::Axiom {
            name: nt,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        a.extra_theorems.push(Decl::Theorem {
            name: nt,
            level_params: Box::new([]),
            ty: type0,
            val: prop,
            all: Box::new([nt]),
        });
        let (outcome, _) = crate::check_arena_v2_consuming(&mut a, CheckConfig::default());
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXTRA_THEOREM"),
            "expected INVALID_EXTRA_THEOREM, got {outcome:?}"
        );
    }
}

#[test]
fn pr459_p1_consuming_expr_uses_len_mismatch_and_unreferenced_oob_lets_mdata() {
    // 1. Truncated `expr_uses` must fail closed (`INVALID_EXPR`), never defaulting to 0.
    {
        let mut a = GlobalArena::new_uninterned();
        let bv0 = a.intern_bvar(0);
        let nt = a.intern_name_str(NameId::ANONYMOUS, "Loose");
        a.push_decl(Decl::Axiom {
            name: nt,
            level_params: Box::new([]),
            ty: bv0,
            is_unsafe: false,
        });
        a.expr_uses.clear();
        let err = OwnedProgram::from_arena_consuming(&mut a, CheckPolicy::StrictArena, 1)
            .err()
            .expect("expr_uses len mismatch must fail closed");
        assert!(matches!(
            err.into_outcome(),
            KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXPR"
        ));
    }

    // 2. Unreferenced OOB `expr_wide.lets` entry with `MData` must not panic in sequential or parallel paths.
    for (extra_nodes, workers) in [(0usize, 1usize), (65_540usize, 4usize)] {
        let mut a = GlobalArena::new_uninterned();
        let prop = a.intern_sort(LevelId::ZERO);
        for _ in 0..extra_nodes {
            a.expr_packed
                .push(PackedExpr::new(packed_tag::SORT, 0, LevelId::ZERO.0).raw());
            a.expr_uses.push(0);
        }
        let _md = a.intern_mdata(prop);
        // Push an unreferenced out-of-bounds entry into `expr_wide.lets`.
        a.expr_wide.lets.push((999_999, 999_999));
        let owned = OwnedProgram::from_arena_consuming(&mut a, CheckPolicy::StrictArena, workers)
            .expect("unreferenced OOB lets entry must not panic MData rewrite");
        assert_eq!(owned.lets.last(), Some(&(999_999, 999_999)));
    }
}

#[test]
fn pr460_p1_paged_high_uses_rollback_reclaims_data_and_bounds_capacity() {
    // 1. Direct `PagedHighUses::truncate` stress above a non-empty, non-64-aligned base.
    let mut hi = PagedHighUses::default();
    hi.set(5, 1u32 << 3); // base entry in block 0 (page 0)
    assert_eq!(hi.data.len(), 64);

    let base_expr_len = 70usize; // block 0 full + partial block 1 (rem = 6)
    for round in 0..500u32 {
        // Allocate in the shared partial block 1 (index 72 >= 70) AND many higher blocks.
        hi.set(72, 1u32 << 1);
        for k in 0..32u32 {
            hi.set(128 + k * 64 + (round % 64), 1u32 << (k % 30));
        }
        hi.truncate(base_expr_len);
        // Only base page 0 must survive; partial block 1 page (empty below rem=6) and all
        // higher pages must be reclaimed immediately.
        assert_eq!(hi.data.len(), 64);
        assert_eq!(hi.get(5), 1u32 << 3);
        assert_eq!(hi.get(72), 0);
        assert_eq!(hi.get(128), 0);
    }
    assert!(
        hi.data.capacity() <= 20_480,
        "PagedHighUses::data capacity must stay bounded after rollbacks (got {})",
        hi.data.capacity()
    );
    assert!(
        hi.page_idx.capacity() <= 5_120,
        "PagedHighUses::page_idx capacity must stay bounded after rollbacks (got {})",
        hi.page_idx.capacity()
    );

    // 2. End-to-end `OwnedProgram::rollback_ephemeral` with `BVar >= 30` above a non-empty base.
    let mut a = GlobalArena::new();
    let prop = a.intern_sort(LevelId::ZERO);
    let base_bv = a.intern_bvar(35);
    for _ in 0..70 {
        let _ = a.intern_app(prop, prop);
    }
    let mut owned = OwnedProgram::from_arena_unfrozen(&a, CheckPolicy::StrictArena, 1)
        .expect("base arena lowers cleanly");
    let base_data_len = owned.uses_hi.data.len();
    assert!(base_data_len > 0);
    assert_ne!(owned.uses_hi.get(base_bv.0), 0);

    let arena_ckpt = a.checkpoint();
    let owned_ckpt = owned.checkpoint();
    for _ in 0..100 {
        for k in 0..10u32 {
            let bv = a.intern_bvar(32 + (k % 25));
            let mut cur = bv;
            for _ in 0..64 {
                cur = a.intern_app(cur, prop);
            }
        }
        owned
            .sync_exprs_up_to(&a, a.expr_packed.len())
            .expect("ephemeral high-bvar wave syncs");
        assert!(owned.uses_hi.data.len() > base_data_len);
        owned.rollback_ephemeral(owned_ckpt);
        a.rollback(arena_ckpt);
        assert_eq!(owned.uses_hi.data.len(), base_data_len);
        assert_ne!(owned.uses_hi.get(base_bv.0), 0);
    }
}

#[test]
fn pr461_p2_rec_type_fam_name_flag_survives_rollback_and_set_decl_kind() {
    use crate::types::{
        BinderInfo, ConstructorInfo, InductiveInfo, LevelId, LevelNode, RecursorInfo, RecursorRule,
    };

    let mut a = GlobalArena::new();
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let n_n = a.intern_name_str(NameId::ANONYMOUS, "N461");
    let n_o = a.intern_name_str(n_n, "O");
    let n_s = a.intern_name_str(n_n, "S");
    let n_rec = a.intern_name_str(n_n, "rec");
    let n_c = a.intern_const(n_n, &[]);
    let s_ty = a.intern_forall(nx, n_c, n_c, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_n]),
            ctors: Box::new([n_o, n_s]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: n_o,
                level_params: Box::new([]),
                ty: n_c,
                indep_ind: n_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: n_s,
                level_params: Box::new([]),
                ty: s_ty,
                indep_ind: n_n,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: n_rec,
            level_params: Box::new([]),
            ty: type0,
            all: Box::new([n_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 0,
            num_minors: 0,
            rules: Box::new([
                RecursorRule {
                    ctor: n_o,
                    nfields: 0,
                    rhs: n_c,
                },
                RecursorRule {
                    ctor: n_s,
                    nfields: 1,
                    rhs: n_c,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    let mut owned = OwnedProgram::from_arena_unfrozen(&a, CheckPolicy::StrictArena, 1).unwrap();
    let rec_encoded = owned.by_name[n_rec.0 as usize];
    let rec_idx = rec_encoded as usize;
    let rec_kind = owned.decls[rec_idx].kind;
    let expected_flags = owned.name_flags[n_rec.0 as usize];
    assert_ne!(
        expected_flags & NAME_FLAG_REC_TYPE_FAM,
        0,
        "initial sync must set NAME_FLAG_REC_TYPE_FAM on Type-valued recursor"
    );

    // 1. `set_decl_kind` must preserve `NAME_FLAG_REC_TYPE_FAM`.
    owned.name_flags[n_rec.0 as usize] = 0;
    owned.set_decl_kind(rec_idx, rec_kind);
    assert_eq!(owned.name_flags[n_rec.0 as usize], expected_flags);

    // 2. `rollback_full` replaying `by_name_undo` must preserve `NAME_FLAG_REC_TYPE_FAM`.
    let ckpt = owned.full_checkpoint();
    owned.name_flags[n_rec.0 as usize] = 0;
    let mut by_name_undo = vec![(n_rec.0, rec_encoded)];
    let mut decl_upgrade_undo = Vec::new();
    owned.rollback_full(ckpt, &mut by_name_undo, &mut decl_upgrade_undo);
    assert_eq!(owned.name_flags[n_rec.0 as usize], expected_flags);
}

#[test]
fn issue487_level_zero_nonzero_dag_memo_diamond_and_lists_len_of() {
    // 1. Asymmetric 60-deep shared Max diamond (`L_{i+1} = Max(L_i, Max(L_i, base))`)
    //    would require 2^60 visits without DAG memoization; completes in O(V).
    let mut levels = vec![LevelNode::Zero];
    let mut prev = 0u32;
    for _ in 0..30 {
        let inner = levels.len() as u32;
        levels.push(LevelNode::Max(LevelId(prev), LevelId(0)));
        let next = levels.len() as u32;
        levels.push(LevelNode::Max(LevelId(prev), LevelId(inner)));
        prev = next;
    }
    assert!(level_is_always_zero(&levels, prev, 0));
    assert!(!level_syntactically_nonzero(&levels, prev, 0));

    // 2. Nonzero diamond (`base = Succ(Zero)`): `level_syntactically_nonzero == true`
    //    and `level_is_always_zero == false`, plus depth>64 truncation preserves exactness.
    let mut nz_levels = vec![LevelNode::Zero, LevelNode::Succ(LevelId(0))];
    let mut cur = 1u32;
    for _ in 0..30 {
        let inner = nz_levels.len() as u32;
        nz_levels.push(LevelNode::Max(LevelId(0), LevelId(cur)));
        let next = nz_levels.len() as u32;
        nz_levels.push(LevelNode::Max(LevelId(inner), LevelId(inner)));
        cur = next;
    }
    assert!(!level_is_always_zero(&nz_levels, cur, 0));
    assert!(level_syntactically_nonzero(&nz_levels, cur, 0));

    // 3. Parameter instantiation diamond (`Param(1)` instantiated to `Zero` vs `Succ(Zero)`).
    let mut p_levels = vec![
        LevelNode::Zero,
        LevelNode::Succ(LevelId(0)),
        LevelNode::Param(NameId(1)),
    ];
    let mut pcur = 2u32;
    for _ in 0..30 {
        let inner = p_levels.len() as u32;
        p_levels.push(LevelNode::Max(LevelId(pcur), LevelId(0)));
        let next = p_levels.len() as u32;
        p_levels.push(LevelNode::Max(LevelId(pcur), LevelId(inner)));
        pcur = next;
    }
    assert!(level_inst_is_always_zero(&p_levels, pcur, &[1], &[0], 0));
    assert!(!level_inst_is_always_zero(&p_levels, pcur, &[1], &[1], 0));

    // 4. `Lists::len_of` exact parity with `Lists::get().len()` across empty, singleton,
    //    pair, and multi-element spans (#505).
    let mut lists = Lists::new();
    assert_eq!(lists.len_of(0), 0);
    let s1 = lists.intern_singleton(42);
    let p2 = lists.intern_pair(1, 2);
    let m5 = lists.intern(&[10, 20, 30, 40, 50]);
    for id in [0, s1, p2, m5] {
        assert_eq!(lists.len_of(id), lists.get(id).len());
    }
}
