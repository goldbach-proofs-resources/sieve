use super::table::{mix64, InternTable, EMPTY_SLOT, PACKED_ID_MASK};
use super::*;

#[test]
fn dense_grow_reads_ids_in_order_even_across_fingerprint_widening() {
    let hash = |id: u32| mix64(u64::from(id));
    let first = PACKED_ID_MASK - 16;
    let end = PACKED_ID_MASK + 16;
    let mut table = InternTable::default();
    for id in first..end {
        table.insert_unique(hash(id), id, hash);
    }
    let next = std::cell::Cell::new(first);
    table.grow(128, |id| {
        assert_eq!(id, next.get());
        next.set(id + 1);
        hash(id)
    });
    assert_eq!(next.get(), end);
    for id in first..end {
        assert_eq!(table.find(hash(id), |candidate| candidate == id), Some(id));
    }
}

#[test]
fn grow_does_not_invent_ids_when_a_duplicate_hides_a_hole() {
    let hash = |id: u32| mix64(u64::from(id));
    let mut table = InternTable::default();
    // A repeated ID paired with a hole defeats a min/max/count test.
    for id in [1, 2, 2, 4] {
        let empty = table.find_or_slot(hash(id), |_| false).unwrap_err();
        table.insert_at_or_grow(empty, hash(id), id, hash);
    }
    table.grow(128, |id| {
        assert_ne!(id, 3);
        hash(id)
    });
    let mut ids: Vec<_> = table
        .slots
        .iter()
        .copied()
        .filter(|&slot| slot != EMPTY_SLOT)
        .map(|slot| slot & table.id_mask)
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, [1, 2, 2, 4]);

    table.clear_slots();
    for id in 0..32 {
        table.insert_unique(hash(id), id, hash);
    }
    table.rollback_range(0, 27, 32, |_| true, hash);
    assert_eq!(table.dense_start, 0);
    assert!(table.remove(hash(4), 4, hash));
    assert_eq!(table.dense_start, EMPTY_SLOT);
}

#[test]
fn implicit_pairs_preserve_order_tag_and_first_binder() {
    let mut arena = GlobalArena::new();
    let x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let y = arena.intern_name_str(NameId::ANONYMOUS, "y");
    let dom = arena.intern_sort(LevelId::ZERO);
    let mut pairs = Vec::new();
    for i in 0..384 {
        let b = arena.intern_bvar(i);
        let lam = arena.intern_lam(x, dom, b, BinderInfo::Default);
        let pi = arena.intern_forall(y, dom, b, BinderInfo::Implicit);
        let app = arena.intern_app(dom, b);
        let rev = arena.intern_app(b, dom);
        assert_eq!(lam.0, b.0 + 1);
        assert_eq!(arena.get_expr(lam).loose_bvar_range, i as u16);
        assert_eq!(arena.get_expr(app).loose_bvar_range, i as u16 + 1);
        assert_eq!(rev.0, lam.0 + 3);
        pairs.push((b, lam, pi, app, rev));
    }
    let mark = arena.checkpoint();
    for (b, lam, pi, app, rev) in pairs.into_iter().rev() {
        assert_eq!(arena.intern_lam(y, dom, b, BinderInfo::Implicit), lam);
        assert_eq!(arena.intern_forall(x, dom, b, BinderInfo::Default), pi);
        assert_eq!(arena.intern_app(dom, b), app);
        assert_eq!(arena.intern_app(b, dom), rev);
        assert_eq!(arena.get_expr_binder(lam).unwrap().name, x);
        assert_eq!(
            arena.get_expr_binder(pi).unwrap().info,
            BinderInfo::Implicit
        );
    }
    assert_eq!(arena.checkpoint(), mark);
}

#[test]
fn implicit_pairs_rollback_masks_reused_and_unregistered_positions() {
    for n in [63, 64, 65, 127, 128, 129] {
        let mut arena = GlobalArena::new();
        let first = arena.intern_bvar(0);
        let kept = arena.intern_app(first, first);
        let other = arena.intern_app(first, kept);
        let hashed = arena.intern_app(kept, first);
        let mut tail = hashed;
        while arena.num_exprs() < n {
            tail = arena.intern_app(tail, first);
        }
        let mark = arena.checkpoint();
        for extra in [1, 2 * n] {
            let gone = arena.intern_app(tail, first);
            let raw = arena.exprs.nodes[gone.0 as usize];
            let _ = arena.intern_app(first, tail);
            for i in 0..extra {
                let _ = arena.intern_nat_u64(i as u64);
            }
            arena.rollback(mark);
            assert_eq!(arena.intern_app(first, first), kept);
            assert_eq!(arena.intern_app(first, kept), other);
            assert_eq!(arena.intern_app(kept, first), hashed);
            assert_eq!(arena.checkpoint(), mark);
            assert_eq!(arena.expr_table.len, 2);
            // A public vector append must not inherit a discarded adjacent_pairs bit.
            arena.exprs.nodes.push(raw);
            assert!(arena
                .adjacent_pair(gone.0 as usize, TAG_APP, tail.0, first.0)
                .is_none());
            arena.exprs.nodes.pop();
            let new = arena.intern_forall(NameId::ANONYMOUS, tail, first, BinderInfo::Default);
            assert_eq!(new, gone);
            assert_eq!(
                arena.adjacent_pair(gone.0 as usize, TAG_APP, tail.0, first.0),
                None
            );
            assert_eq!(
                arena.adjacent_pair(gone.0 as usize, TAG_PI, tail.0, first.0),
                Some(new)
            );
            arena.rollback(mark);
        }
    }
}

#[test]
fn packed_fingerprints_filter_candidates_but_still_check_exact_ids() {
    // All keys collide in the same probe chain; several have the exact
    // same full hash. Fingerprints must never be treated as equality.
    let hash = |id: u32| ((id as u64 % 4) << 56) | 63;
    let mut table = InternTable::default();
    for id in 0..32 {
        table.insert_unique(hash(id), id, hash);
    }
    let mut comparisons = 0;
    assert_eq!(
        table.find((9u64 << 56) | 63, |_| {
            comparisons += 1;
            false
        }),
        None
    );
    assert_eq!(
        comparisons, 0,
        "different fingerprints must not read arena nodes"
    );
    for id in 0..32 {
        assert_eq!(table.find(hash(id), |candidate| candidate == id), Some(id));
    }
    assert!(table.remove(hash(16), 16, hash));
    table.grow(256, hash);
    for id in 0..32 {
        assert_eq!(
            table.find(hash(id), |candidate| candidate == id),
            (id != 16).then_some(id)
        );
    }
}

#[test]
fn packed_table_widens_without_truncation_and_recompacts_after_rollback() {
    let hash = |id: u32| (0xffu64 << 56) | ((id as u64) << 6) | 63;
    let mut table = InternTable::default();
    let ids = [
        0,
        1,
        2,
        PACKED_ID_MASK - 1,
        PACKED_ID_MASK,
        PACKED_ID_MASK + 1,
        0x7fff_fffe,
        0x7fff_ffff,
        0x8000_0012,
        u32::MAX - 1,
    ];
    for &id in &ids[..4] {
        table.insert_unique(hash(id), id, hash);
    }
    assert_eq!(table.id_mask, PACKED_ID_MASK);
    assert!(table.slots.contains(&0xffff_fffe)); // Valid, not the empty sentinel.
    for &id in &ids[4..6] {
        table.insert_unique(hash(id), id, hash);
    }
    assert_eq!(table.id_mask, 0x01ff_ffff); // Seven fingerprint bits remain.
    for &id in &ids[..6] {
        assert_eq!(table.find(hash(id), |candidate| candidate == id), Some(id));
    }
    table.insert_unique(hash(ids[6]), ids[6], hash);
    assert_eq!(table.id_mask, 0x7fff_ffff); // One fingerprint bit remains.
    for &id in &ids[7..] {
        table.insert_unique(hash(id), id, hash);
    }
    assert_eq!(table.id_mask, u32::MAX);
    table.grow(128, hash);
    for &id in &ids {
        assert_eq!(table.find(hash(id), |candidate| candidate == id), Some(id));
    }
    assert!(table.remove(hash(0x8000_0012), 0x8000_0012, hash));
    assert_eq!(table.find(hash(0x8000_0012), |id| id == 0x8000_0012), None);
    table.rollback_range(0, 3, u32::MAX as usize, |_| true, hash);
    assert_eq!(table.id_mask, PACKED_ID_MASK);
    assert_eq!(table.len, 3);
    for &id in &ids {
        assert_eq!(
            table.find(hash(id), |candidate| candidate == id),
            (id < 3).then_some(id)
        );
    }
}

#[test]
fn expr_hot_is_strictly_16_bytes() {
    assert_eq!(std::mem::size_of::<ExprHot>(), 16);
    assert_eq!(std::mem::size_of::<SrcNode>(), 12);
    assert_eq!(std::mem::size_of::<crate::src_ir::SrcExpr>(), 8);
}

#[test]
fn name_and_level_hash_consing() {
    let mut arena = GlobalArena::new();
    assert_eq!(arena.get_name(NameId::ANONYMOUS), NameRef::Anonymous);
    assert_eq!(arena.get_level(LevelId::ZERO), LevelNode::Zero);
    assert!(!arena.level_has_param(LevelId::ZERO));

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_nat2 = arena.intern_name(NameNode::Str {
        parent: NameId::ANONYMOUS,
        s: "Nat".into(),
    });
    assert_eq!(n_nat, n_nat2);

    let n_add = arena.intern_name_str(n_nat, "add");
    let n_num = arena.intern_name_num(n_add, 42);
    let n_num2 = arena.intern_name_num(n_add, 42);
    assert_eq!(n_num, n_num2);
    assert_eq!(arena.format_name(n_num), "Nat.add.42");

    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let l1_dup = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    assert_eq!(l1, l1_dup);
    assert!(!arena.level_has_param(l1));

    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(n_u));
    assert!(arena.level_has_param(lu));
    let lmax = arena.intern_level(LevelNode::Max(l1, lu));
    let limax = arena.intern_level(LevelNode::IMax(lu, LevelId::ZERO));
    assert!(arena.level_has_param(lmax));
    assert!(arena.level_has_param(limax));
    assert_eq!(arena.intern_level(LevelNode::Max(l1, lu)), lmax);
}

#[test]
fn expr_alpha_equiv_ignores_binder_name_and_info() {
    let mut arena = GlobalArena::new();
    let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let ny = arena.intern_name_str(NameId::ANONYMOUS, "y");
    let prop = arena.intern_sort(LevelId::ZERO);
    let b0 = arena.intern_bvar(0);

    let lam_x = arena.intern_lam(nx, prop, b0, BinderInfo::Default);
    let lam_y = arena.intern_lam(ny, prop, b0, BinderInfo::Implicit);
    let lam_z = arena.intern_expr(ExprInput::Lam {
        binder_name: NameId::ANONYMOUS,
        domain_ty: prop,
        body: b0,
        binder_info: BinderInfo::InstImplicit,
    });
    assert_eq!(lam_x, lam_y);
    assert_eq!(lam_x, lam_z);
    // Only one cold binder should have been allocated for all 3 alpha-eq lambdas.
    assert_eq!(arena.num_binders(), 1);
    assert_eq!(arena.cold_binders.len(), 0);

    let pi_x = arena.intern_forall(nx, prop, b0, BinderInfo::StrictImplicit);
    let pi_y = arena.intern_forall(ny, prop, b0, BinderInfo::Default);
    assert_eq!(pi_x, pi_y);
    assert_ne!(lam_x, pi_x);

    let let_x = arena.intern_let(nx, prop, prop, b0, false);
    let let_y = arena.intern_let(ny, prop, prop, b0, false);
    assert_eq!(let_x, let_y);
    let let_nondep = arena.intern_let(nx, prop, prop, b0, true);
    assert_ne!(let_x, let_nondep);
    assert_ne!(
        arena.get_expr(let_nondep).flags & expr_flags::NON_DEP_LET,
        0
    );
}

#[test]
fn loose_bvar_range_and_has_level_param_flags() {
    let mut arena = GlobalArena::new();
    let nu = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = arena.intern_level(LevelNode::Param(nu));
    let sort_u = arena.intern_sort(lu);
    let sort_0 = arena.intern_sort(LevelId::ZERO);

    assert!(arena.expr_has_level_param(sort_u));
    assert!(!arena.expr_has_level_param(sort_0));
    assert!(arena.expr_is_closed(sort_u));

    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    assert_eq!(arena.loose_bvar_range(b0), 1);
    assert_eq!(arena.loose_bvar_range(b1), 2);

    // `fun (_ : Sort u) => #1` has loose_bvar_range = max(0, 2 - 1) = 1 and HAS_LEVEL_PARAM.
    let lam1 = arena.intern_lam(NameId::ANONYMOUS, sort_u, b1, BinderInfo::Default);
    assert_eq!(arena.loose_bvar_range(lam1), 1);
    assert!(arena.expr_has_level_param(lam1));
    assert!(!arena.expr_is_closed(lam1));

    // Wrap in another lambda -> now closed!
    let lam2 = arena.intern_lam(NameId::ANONYMOUS, sort_0, lam1, BinderInfo::Default);
    assert_eq!(arena.loose_bvar_range(lam2), 0);
    assert!(arena.expr_is_closed(lam2));
    assert!(arena.expr_has_level_param(lam2));

    // Sticky u16::MAX saturation check.
    let b_huge = arena.intern_bvar(70_000);
    assert_eq!(arena.loose_bvar_range(b_huge), u16::MAX);
    let lam_huge = arena.intern_lam(NameId::ANONYMOUS, sort_0, b_huge, BinderInfo::Default);
    assert_eq!(arena.loose_bvar_range(lam_huge), u16::MAX);

    // NON_DEP_LET must NOT propagate upward to enclosing App.
    let let_nd = arena.intern_let(NameId::ANONYMOUS, sort_0, sort_0, b0, true);
    let app_nd = arena.intern_app(let_nd, sort_0);
    assert_eq!(arena.get_expr(app_nd).flags & expr_flags::NON_DEP_LET, 0);

    // Const level params propagation & slice query.
    let nf = arena.intern_name_str(NameId::ANONYMOUS, "f");
    let c1 = arena.intern_const(nf, &[LevelId::ZERO, lu]);
    let c2 = arena.intern_const(nf, &[LevelId::ZERO, lu]);
    assert_eq!(c1, c2);
    assert!(arena.expr_has_level_param(c1));
    assert_eq!(arena.get_const_levels(c1), &[LevelId::ZERO, lu]);
}

#[test]
fn literals_bignat_canonicalization_and_used_args() {
    let mut arena = GlobalArena::new();
    let n_small = arena.intern_nat_u64(42);
    let n_big_small = arena.intern_nat_big(&BigUint::from(42u32));
    assert_eq!(n_small, n_big_small);
    assert_eq!(arena.get_lit_nat_u64(n_small), Some(42));
    assert_eq!(arena.get_lit_bignat(n_small), None);

    let huge = BigUint::parse_bytes(b"18446744073709551616", 10).unwrap();
    let n_huge = arena.intern_nat_big(&huge);
    let n_huge2 = arena.intern_nat_big(&huge);
    assert_eq!(n_huge, n_huge2);
    assert_eq!(arena.get_lit_nat_u64(n_huge), None);
    assert_eq!(arena.get_lit_bignat(n_huge), Some(&huge));

    let s1 = arena.intern_str("hello");
    let s2 = arena.intern_str("hello");
    assert_eq!(s1, s2);
    assert_eq!(arena.get_lit_str(s1), "hello");

    // Test `used_args`: `fun (a : Prop) (b : a) (c : Prop) => a`
    // arg 0 = a (bvar 2), arg 1 = b (bvar 1, unused), arg 2 = c (bvar 0, unused).
    let prop = arena.intern_sort(LevelId::ZERO);
    let b0 = arena.intern_bvar(0);
    let b2 = arena.intern_bvar(2);
    let l2 = arena.intern_lam(NameId::ANONYMOUS, prop, b2, BinderInfo::Default);
    let l1 = arena.intern_lam(NameId::ANONYMOUS, b0, l2, BinderInfo::Default);
    let l0 = arena.intern_lam(NameId::ANONYMOUS, prop, l1, BinderInfo::Default);

    let nf = arena.intern_name_str(NameId::ANONYMOUS, "const_fn");
    let did = arena.push_decl(Decl::Definition {
        name: nf,
        level_params: Box::new([]),
        ty: prop,
        val: l0,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([nf]),
    });
    assert_eq!(arena.get_decl_id(nf), Some(did));
    assert_eq!(arena.get_decl(did).name(), nf);
}

#[test]
fn rehash_stress_many_exprs() {
    let mut arena = GlobalArena::new();
    let mut ids = Vec::new();
    for i in 0..500u32 {
        ids.push(arena.intern_bvar(i));
    }
    for i in 0..500u32 {
        assert_eq!(arena.intern_bvar(i), ids[i as usize]);
    }
}

#[test]
fn checkpoint_and_rollback_five_rounds_zero_leak_and_id_reproducibility() {
    let mut arena = GlobalArena::new();
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_add = arena.intern_name_str(n_nat, "add");
    let n_base_42 = arena.intern_name_num(n_nat, 42);
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let lu = arena.intern_level(LevelNode::Param(n_u));
    let lmax = arena.intern_level(LevelNode::Max(l1, lu));

    let b0 = arena.intern_bvar(0);
    let sort_0 = arena.intern_sort(LevelId::ZERO);
    let c_nat = arena.intern_const(n_nat, &[l1]);
    let app_base = arena.intern_app(c_nat, sort_0);
    let lam_base = arena.intern_lam(n_u, sort_0, b0, BinderInfo::Default);
    let pi_base = arena.intern_forall(n_u, sort_0, b0, BinderInfo::Implicit);
    let let_base = arena.intern_let(n_u, sort_0, sort_0, b0, true);
    let nat_u64_base = arena.intern_nat_u64(77);
    let big_base_val = BigUint::parse_bytes(b"99999999999999999999999999", 10).unwrap();
    let nat_big_base = arena.intern_nat_big(&big_base_val);
    let str_base = arena.intern_str("base_str");
    let proj_base = arena.intern_proj(n_nat, 0, c_nat);
    let mdata_base = arena.intern_mdata(app_base);
    let fvar_base = arena.intern_fvar(FVarId(3));

    let base_decl_id = arena.push_decl(Decl::Definition {
        name: n_add,
        level_params: Box::new([]),
        ty: sort_0,
        val: lam_base,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([n_add]),
    });
    arena.push_inductive_block(
        vec![InductiveInfo {
            name: n_nat,
            level_params: Box::new([]),
            ty: sort_0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_nat]),
            ctors: Box::new([]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![],
        vec![],
    );

    let ckpt = arena.checkpoint();
    let base_wk = WellKnownNames::from_arena(&arena);
    let base_decl_by_name_len = arena.decl_by_name.len();
    assert_eq!(arena.names.index_len(), ckpt.names_len - 1);
    assert_eq!(arena.level_table.len, ckpt.levels_len - 1);
    assert_eq!(arena.expr_table.len + 1, ckpt.exprs_len()); // app_base is implicit
    assert_eq!(base_wk.nat, Some(n_nat));
    assert_eq!(base_wk.nat_add, Some(n_add));
    assert_eq!(base_wk.lean_trust_compiler, None);

    type RollbackRoundIds = (
        NameId,
        NameId,
        LevelId,
        ExprId,
        ExprId,
        ExprId,
        ExprId,
        DeclId,
    );
    let big_new_val = BigUint::parse_bytes(b"123456789012345678901234567890", 10).unwrap();
    let mut first_round_ids: Option<RollbackRoundIds> = None;

    for round in 0..5u32 {
        // Intern fresh names, including a well-known name and numeric segments.
        let n_lean = arena.intern_name_str(NameId::ANONYMOUS, "Lean");
        let n_trust = arena.intern_name_str(n_lean, "trustCompiler");
        let n_tmp = arena.intern_name_str(NameId::ANONYMOUS, "TmpLemma");
        let n_tmp_num = arena.intern_name_num(n_tmp, 99);
        let l2 = arena.intern_level(LevelNode::Succ(l1));
        let l_tmp = arena.intern_level(LevelNode::IMax(l2, lmax));

        let e_const = arena.intern_const(n_tmp_num, &[l_tmp, l2]);
        let e_lam = arena.intern_lam(n_tmp, sort_0, e_const, BinderInfo::Default);
        let e_big = arena.intern_nat_big(&big_new_val);
        let e_str = arena.intern_str("ephemeral_kproof_str");
        let e_app = arena.intern_app(e_lam, e_str);

        // Duplicate base decl name must NOT overwrite base `decl_by_name` entry.
        let _dup_did = arena.push_decl(Decl::Axiom {
            name: n_add,
            level_params: Box::new([]),
            ty: sort_0,
            is_unsafe: false,
        });
        let d_tmp = arena.push_decl(Decl::Definition {
            name: n_tmp_num,
            level_params: Box::new([]),
            ty: sort_0,
            val: e_app,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_tmp_num]),
        });
        arena.push_inductive_block(
            vec![InductiveInfo {
                name: n_tmp,
                level_params: Box::new([]),
                ty: sort_0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_tmp]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![],
        );

        // Also intern extra round-specific symbol on odd rounds to exercise varied probe chains.
        if round % 2 == 1 {
            let extra = format!("Extra_{round}");
            let n_extra = arena.intern_name_str(NameId::ANONYMOUS, &extra);
            let _ = arena.intern_str(&extra);
            let _ = arena.intern_const(n_extra, &[l_tmp]);
        }

        let wk_during = WellKnownNames::from_arena(&arena);
        assert_eq!(wk_during.lean_trust_compiler, Some(n_trust));
        assert_eq!(arena.get_decl_id(n_tmp_num), Some(d_tmp));
        assert_eq!(arena.get_decl_id(n_add), Some(base_decl_id));

        let tuple = (
            n_trust, n_tmp_num, l_tmp, e_const, e_lam, e_big, e_str, d_tmp,
        );
        if let Some(expected) = first_round_ids {
            assert_eq!(tuple, expected, "round {round} must reproduce exact IDs");
        } else {
            first_round_ids = Some(tuple);
        }

        arena.rollback(ckpt);

        // Verify exact watermarks and zero stale table entries.
        assert_eq!(arena.checkpoint(), ckpt);
        assert_eq!(arena.names.len(), ckpt.names_len);
        assert_eq!(arena.levels.len(), ckpt.levels_len);
        assert_eq!(arena.level_has_param.len(), ckpt.levels_len);
        assert_eq!(arena.exprs.nodes.len(), ckpt.exprs_len());
        assert_eq!(arena.cold_binders.len(), ckpt.cold_binders_len);
        assert_eq!(arena.exprs.lists.items.len(), ckpt.exprs.lists.items_len);
        assert_eq!(arena.cold_bignats.len(), ckpt.cold_bignats_len);
        assert_eq!(arena.cold_strings.len(), ckpt.cold_strings_len);
        assert_eq!(arena.decls.len(), ckpt.decls_len);
        assert_eq!(arena.inductive_blocks.len(), ckpt.inductive_blocks_len);
        assert_eq!(arena.names.index_len(), ckpt.names_len - 1);
        assert_eq!(arena.level_table.len, ckpt.levels_len - 1);
        assert_eq!(arena.expr_table.len + 1, ckpt.exprs_len()); // app_base is implicit
        assert_eq!(arena.decl_by_name.len(), base_decl_by_name_len);

        // Rolled-back names/exprs/decls must be invisible (no dangling slots).
        assert_eq!(arena.lookup_name_path(&["Lean", "trustCompiler"]), None);
        assert_eq!(arena.lookup_name_str(NameId::ANONYMOUS, "TmpLemma"), None);
        assert!(!arena
            .cold_strings
            .iter()
            .any(|s| s.as_ref() == "ephemeral_kproof_str"));
        assert!(!arena.cold_bignats.contains(&big_new_val));
        assert_eq!(arena.get_decl_id(n_tmp_num), None);
        assert_eq!(arena.get_decl_id(n_add), Some(base_decl_id));
        let wk_after = WellKnownNames::from_arena(&arena);
        assert_eq!(wk_after.lean_trust_compiler, None);
        assert_eq!(wk_after.nat, base_wk.nat);
        assert_eq!(wk_after.nat_add, base_wk.nat_add);

        // All base entries must remain intact and resolve to their original IDs without growing.
        assert_eq!(arena.lookup_name_path(&["Nat", "add"]), Some(n_add));
        assert_eq!(arena.intern_name_num(n_nat, 42), n_base_42);
        assert_eq!(arena.intern_level(LevelNode::Max(l1, lu)), lmax);
        assert_eq!(arena.intern_const(n_nat, &[l1]), c_nat);
        assert_eq!(arena.intern_app(c_nat, sort_0), app_base);
        assert_eq!(
            arena.intern_lam(n_u, sort_0, b0, BinderInfo::Default),
            lam_base
        );
        assert_eq!(
            arena.intern_forall(n_u, sort_0, b0, BinderInfo::Implicit),
            pi_base
        );
        assert_eq!(arena.intern_let(n_u, sort_0, sort_0, b0, true), let_base);
        assert_eq!(arena.intern_nat_u64(77), nat_u64_base);
        assert_eq!(arena.intern_nat_big(&big_base_val), nat_big_base);
        assert_eq!(arena.intern_str("base_str"), str_base);
        assert_eq!(arena.intern_proj(n_nat, 0, c_nat), proj_base);
        assert_eq!(arena.intern_mdata(app_base), mdata_base);
        assert_eq!(arena.get_expr(fvar_base).tag, ExprTag::FVar);
        assert_eq!(arena.checkpoint(), ckpt);
    }

    // Idempotent rollback when already at checkpoint.
    arena.rollback(ckpt);
    assert_eq!(arena.checkpoint(), ckpt);
}

#[test]
fn checkpoint_rollback_empty_bulk_shrink_and_probe_chain_integrity() {
    // 1. Empty checkpoint -> bulk intern (triggers grow + shrink) -> rollback to empty.
    let mut empty_arena = GlobalArena::new();
    let empty_ckpt = empty_arena.checkpoint();
    for i in 0..50_000u32 {
        let n = empty_arena.intern_name_str(NameId::ANONYMOUS, &format!("bulk_{i}"));
        let _ = empty_arena.intern_bvar(i);
        let _ = empty_arena.intern_level(LevelNode::Param(n));
    }
    empty_arena.rollback(empty_ckpt);
    assert_eq!(empty_arena.checkpoint(), empty_ckpt);
    assert_eq!(empty_arena.names.index_len(), 0);
    assert_eq!(empty_arena.level_table.len, 0);
    assert_eq!(empty_arena.expr_table.len, 0);
    assert_eq!(
        empty_arena.lookup_name_str(NameId::ANONYMOUS, "bulk_0"),
        None
    );

    // 2. Dense base + interleaved probes -> partial O(delta) backward-shift rollback.
    let mut arena = GlobalArena::new();
    let mut base_names = Vec::new();
    let mut base_exprs = Vec::new();
    for i in 0..300u32 {
        let n = arena.intern_name_str(NameId::ANONYMOUS, &format!("keep_{i}"));
        let e = arena.intern_nat_u64(i as u64);
        base_names.push(n);
        base_exprs.push(e);
    }
    let ckpt = arena.checkpoint();
    for i in 300..360u32 {
        let _ = arena.intern_name_str(NameId::ANONYMOUS, &format!("drop_{i}"));
        let _ = arena.intern_nat_u64(i as u64);
    }
    arena.rollback(ckpt);
    assert_eq!(arena.names.index_len(), 300);
    assert_eq!(arena.expr_table.len, 300);
    for (i, (&n, &e)) in base_names.iter().zip(&base_exprs).enumerate() {
        assert_eq!(
            arena.lookup_name_str(NameId::ANONYMOUS, &format!("keep_{i}")),
            Some(n)
        );
        assert_eq!(arena.intern_nat_u64(i as u64), e);
    }
    assert_eq!(arena.checkpoint(), ckpt);
    for i in 300..360u32 {
        assert_eq!(
            arena.lookup_name_str(NameId::ANONYMOUS, &format!("drop_{i}")),
            None
        );
    }
    assert_eq!(arena.intern_nat_u64(300), ExprId(300));
}

#[test]
fn issue425_packed_expr_8b_inline_const_wide_store_and_rollback() {
    assert_eq!(std::mem::size_of::<SrcNode>(), 12);
    let mut a = GlobalArena::new();
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let nv = a.intern_name_str(NameId::ANONYMOUS, "v");
    let nc = a.intern_name_str(NameId::ANONYMOUS, "C425");
    let lu = a.intern_level(LevelNode::Param(nu));
    let lv = a.intern_level(LevelNode::Param(nv));

    let c0 = a.intern_const(nc, &[]);
    let c1 = a.intern_const(nc, &[lu]);
    // 0- and 1-level Consts stay inline via `Lists` singleton encoding, consuming zero `items`.
    assert!(a.exprs.lists.items.is_empty());
    assert_eq!(a.get_const_levels(c0), &[]);
    assert_eq!(a.get_const_levels(c1), &[lu]);

    let ckpt = a.checkpoint();
    let c2 = a.intern_const(nc, &[lu, lv]);
    assert_eq!(a.exprs.lists.items.len(), 2);
    assert_eq!(a.get_const_levels(c2), &[lu, lv]);

    let prop = a.intern_sort(LevelId::ZERO);
    let b70 = a.intern_bvar(70);
    assert_eq!(a.loose_bvar_range(b70), 71);
    let fvar = a.intern_fvar(FVarId(12));
    assert!(a.expr_has_fvar(fvar));
    let lam = a.intern_lam(nu, prop, b70, BinderInfo::Implicit);
    assert!(a.cold_binders.is_empty(), "29-bit binder must stay inline");
    assert_eq!(
        a.get_expr_binder(lam),
        Some(ColdBinder {
            name: nu,
            info: BinderInfo::Implicit
        })
    );
    let let_nd = a.intern_let(nv, prop, c1, fvar, true);
    assert_ne!(a.get_expr(let_nd).flags & expr_flags::NON_DEP_LET, 0);
    assert!(a.expr_has_fvar(let_nd));
    let n64 = a.intern_nat_u64(1u64 << 50);
    assert_eq!(a.get_lit_nat_u64(n64), Some(1u64 << 50));
    let proj = a.intern_proj(nc, 3, c2);
    assert_eq!(a.get_expr(proj).b, 3);
    let md = a.intern_mdata(proj);
    assert_eq!(a.get_expr(md).a, proj.0);

    a.rollback(ckpt);
    assert_eq!(a.checkpoint(), ckpt);
    assert!(a.exprs.lists.items.is_empty());
    assert!(a.expr_wide.binder_entries.is_empty());
    assert!(a.exprs.lets.is_empty());
    assert!(a.exprs.projs.is_empty());
    assert!(a.exprs.nat64s.is_empty());
    assert!(a.expr_wide.fvar_exprs.is_empty());
    assert_eq!(a.get_const_levels(c1), &[lu]);
}

#[test]
fn pr459_p0_snapshot_aliased_cold_levels_zero_copy_no_quadratic_oom() {
    let mut names = CompactNames::new();
    let nu = names.intern_str(NameId::ANONYMOUS, "u");
    let nc = names.intern_str(NameId::ANONYMOUS, "C");
    let levels = vec![LevelNode::Zero, LevelNode::Param(nu)];
    // 2048 shared levels + 1 trailing inline-singleton level (mimicking `write_sec_cold`).
    let mut cold_levels = vec![LevelId(1); 2048];
    cold_levels.push(LevelId(0));

    // 4096 Const nodes all aliasing the same 2048-level slice (would copy 8.4M LevelIds
    // under an un-deduplicated loop), plus 1 singleton Const pointing at the trailing slot.
    let mut expr_hot = Vec::with_capacity(4097);
    for _ in 0..4096 {
        expr_hot.push(ExprHot {
            tag: ExprTag::Const,
            flags: expr_flags::HAS_LEVEL_PARAM,
            loose_bvar_range: 0,
            a: nc.0,
            b: 0,
            c: 2048,
        });
    }
    expr_hot.push(ExprHot {
        tag: ExprTag::Const,
        flags: 0,
        loose_bvar_range: 0,
        a: nc.0,
        b: 2048,
        c: 1,
    });

    let arena = GlobalArena::from_snapshot_parts_recomputed(SnapshotArenaParts {
        names,
        levels,
        expr_hot,
        expr_uses: Vec::new(),
        cold_binders: Vec::new(),
        cold_levels,
        cold_bignats: Vec::new(),
        cold_strings: Vec::new(),
        decls: Vec::new(),
        inductive_blocks: Vec::new(),
        extra_theorems: Vec::new(),
        uninterned_exprs: true,
    })
    .expect("aliased snapshot cold_levels must load in O(1) lists memory");

    // Deduplicated `Lists`: 4096 Consts share one 2048-item span; singleton uses inline bit.
    assert_eq!(arena.exprs.lists.items.len(), 2048);
    assert_eq!(arena.get_const_levels(ExprId(0)).len(), 2048);
    assert_eq!(arena.get_const_levels(ExprId(4095)).len(), 2048);
    assert_eq!(arena.get_const_levels(ExprId(4096)), &[LevelId(0)]);
}

#[test]
fn pr459_p2_append_uninterned_split_bulk_atomic_on_error() {
    let mut dst = GlobalArena::new_uninterned();
    let n0 = dst.intern_name_str(NameId::ANONYMOUS, "Base");
    let l0 = dst.intern_level(LevelNode::Param(n0));
    let prop = dst.intern_sort(LevelId::ZERO);
    let let0 = dst.intern_let(n0, prop, prop, prop, true);
    let _ = let0;
    let _ = dst.intern_const(n0, &[l0, LevelId::ZERO]);
    let _ = dst.intern_nat_u64(1u64 << 40);
    let _ = dst.intern_proj(n0, 0, prop);

    let before_nodes_len = dst.exprs.nodes.len();
    let before_lists_items = dst.exprs.lists.items.len();
    let before_cold_binders = dst.cold_binders.len();
    let before_cold_bignats = dst.cold_bignats.len();
    let before_cold_strings = dst.cold_strings.len();
    let before_cold_bytes = dst.cold_bytes.len();
    let before_lets = dst.exprs.lets.len();
    let before_let_nd = dst.expr_wide.let_non_dep_bits.clone();
    let before_projs = dst.exprs.projs.len();
    let before_nat64s = dst.exprs.nat64s.len();
    let before_fvar = dst.expr_wide.fvar_exprs.len();
    let before_first_mdata = dst.expr_wide.first_mdata_expr;

    let mut src_exprs = ExprStore::new();
    src_exprs.nodes.push(SrcNode::new(TAG_SORT, 0, 0, 0));
    src_exprs.nodes.push(SrcNode::new(TAG_INVALID, 0, 0, 0)); // triggers Err
    src_exprs.lists.intern(&[0, 1]);
    src_exprs.lets.push((0, 0));
    src_exprs.projs.push((0, 1));
    src_exprs.nat64s.push(12345);
    let mut src_wide = WideStore::new();
    src_wide.mark_let_non_dep(0, true);
    src_wide.fvar_exprs.push(0);
    src_wide.record_mdata(0);
    let mut src_binders = vec![ColdBinder {
        name: NameId::ANONYMOUS,
        info: BinderInfo::Default,
    }];
    let mut src_bignats = vec![BigUint::from(99u32)];
    let mut src_strings: Vec<Box<str>> = vec!["tmp".into()];
    let mut src_bytes: Vec<Box<[u8]>> = vec![vec![1u8, 2, 3].into_boxed_slice()];

    let name_map = vec![NameId::ANONYMOUS, n0];
    let level_map = vec![LevelId::ZERO, l0];
    let err = dst
        .append_uninterned_exprs_split_bulk(
            &mut src_exprs,
            &mut src_wide,
            &mut src_binders,
            &mut src_bignats,
            &mut src_strings,
            &mut src_bytes,
            0,
            0,
            &name_map,
            &level_map,
        )
        .expect_err("invalid tag in split bulk append must return Err");
    assert_eq!(err.code, "olean_format");

    // Destination arena must be 100% untouched on error.
    assert_eq!(dst.exprs.nodes.len(), before_nodes_len);
    assert_eq!(dst.exprs.lists.items.len(), before_lists_items);
    assert_eq!(dst.cold_binders.len(), before_cold_binders);
    assert_eq!(dst.cold_bignats.len(), before_cold_bignats);
    assert_eq!(dst.cold_strings.len(), before_cold_strings);
    assert_eq!(dst.cold_bytes.len(), before_cold_bytes);
    assert_eq!(dst.exprs.lets.len(), before_lets);
    assert_eq!(dst.expr_wide.let_non_dep_bits, before_let_nd);
    assert_eq!(dst.exprs.projs.len(), before_projs);
    assert_eq!(dst.exprs.nat64s.len(), before_nat64s);
    assert_eq!(dst.expr_wide.fvar_exprs.len(), before_fvar);
    assert_eq!(dst.expr_wide.first_mdata_expr, before_first_mdata);
}

#[test]
fn reserve_ephemeral_helpers_avoid_geometric_doubling_on_exact_base() {
    let mut arena = GlobalArena::new_uninterned();
    let base_exprs = 400_000usize;
    for i in 0..base_exprs {
        arena.push_uninterned_bvar((i & 0xff) as u32);
    }
    let mut lv = LevelId::ZERO;
    let base_levels = 10_000usize;
    for _ in 1..base_levels {
        lv = arena.intern_level(LevelNode::Succ(lv));
    }
    let prop = arena.push_uninterned_sort(LevelId::ZERO);
    let base_decls = 10_000usize;
    for i in 0..base_decls {
        let nm = arena.intern_name_num(NameId::ANONYMOUS, i as u64);
        arena.push_decl(Decl::Axiom {
            name: nm,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
    }
    // Simulate exact-capacity snapshot load (`try_reserve_exact`).
    arena.exprs.nodes.shrink_to_fit();
    arena.levels.shrink_to_fit();
    arena.level_has_param.shrink_to_fit();
    arena.decls.shrink_to_fit();

    let expr_len = arena.exprs.nodes.len();
    let level_len = arena.levels.len();
    let decl_len = arena.decls.len();

    arena.reserve_ephemeral_tail(1_024, 256, 64);
    arena.reserve_ephemeral_levels(32);
    arena.reserve_ephemeral_decls(32);

    assert!(arena.exprs.nodes.capacity() >= expr_len + 1_024);
    assert!(arena.exprs.nodes.capacity() < expr_len * 2);
    assert!(arena.levels.capacity() >= level_len + 32);
    assert!(arena.levels.capacity() < level_len * 2);
    assert!(arena.level_has_param.capacity() >= level_len + 32);
    assert!(arena.level_has_param.capacity() < level_len * 2);
    assert!(arena.decls.capacity() >= decl_len + 32);
    assert!(arena.decls.capacity() < decl_len * 2);
}

#[test]
fn intern_pair_fast_path_records_overflow_loose_and_stays_linear() {
    use crate::src_ir::Lists;

    // 1. 65_534-deep chain over BVar(65_533) hits `GlobalArena::intern_pair` adjacent-pair
    //    fast path on every node with `HIGH_USE_HI_OVERFLOW` set; `overflow_loose` MUST be
    //    populated so `get_expr` stays O(N) and produces exact non-saturated `loose_bvar_range`.
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let x_name = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let deep_bv = arena.intern_bvar(65_533);
    assert_eq!(arena.get_expr(deep_bv).loose_bvar_range, 65_534);

    let mut cur = deep_bv;
    let mut ids = Vec::with_capacity(65_534);
    for _ in 0..65_534 {
        cur = arena.intern_lam(x_name, prop, cur, BinderInfo::Default);
        ids.push(cur);
    }
    let app = arena.intern_app(cur, deep_bv);
    assert!(
        arena.expr_wide.overflow_loose.len() >= 65_534,
        "intern_pair adjacent fast path must record overflow_loose entries, got {}",
        arena.expr_wide.overflow_loose.len()
    );
    // Spot-check and full-scan loose_bvar_range (would be O(N^2) if overflow_loose missed).
    assert_eq!(arena.get_expr(app).loose_bvar_range, 65_534);
    // Final lambda bound all 65_534 levels over BVar(65_533) => closed (loose_bvar_range == 0).
    assert_eq!(arena.get_expr(*ids.last().unwrap()).loose_bvar_range, 0);
    for (i, &id) in ids.iter().enumerate() {
        let expected = (65_533usize - i) as u16;
        assert_eq!(arena.get_expr(id).loose_bvar_range, expected);
    }

    // 2. Bounded fallible Lists interning rejects overshoot BEFORE mutating items/spans.
    let mut lists = Lists::new();
    let p1 = lists.try_intern_pair_bounded(10, 20, 4).unwrap();
    assert_eq!(lists.items.len(), 2);
    // Deduplicating an already-interned pair succeeds even at the exact limit.
    assert_eq!(lists.try_intern_pair_bounded(10, 20, 2).unwrap(), p1);
    let spans_before = lists.spans.len();
    let items_before = lists.items.len();
    assert!(lists.try_intern_bounded(&[1, 2, 3], 4).is_err());
    assert_eq!(lists.spans.len(), spans_before);
    assert_eq!(lists.items.len(), items_before);
    assert!(lists.try_intern_pair_bounded(30, 40, 3).is_err());
    assert_eq!(lists.spans.len(), spans_before);
    assert_eq!(lists.items.len(), items_before);
}

#[test]
fn snapshot_streamed_builder_matches_from_snapshot_parts_across_bvar_boundaries() {
    use super::bulk::SnapshotStreamedPrefix;
    use super::SnapshotArenaParts;

    // Build a rich arena exercising every expression variant and every `uses` bit boundary:
    // BVar(0), BVar(29) (top of low mask), BVar(30) (bottom of high mask — regression test!),
    // BVar(60) (top of high mask), BVar(61) (overflow), 33-nested binders mixing BVar(30) + BVar(61),
    // FVar, MData, non-dep LetE, Const(0/1/2/3 levels), LitNat(u32/u64/BigUint), LitStr, and Proj.
    let mut src = GlobalArena::new();
    let n_x = src.intern_name_str(NameId::ANONYMOUS, "x");
    let n_c = src.intern_name_str(NameId::ANONYMOUS, "MyConst");
    let n_s = src.intern_name_str(NameId::ANONYMOUS, "MyStruct");
    let n_u = src.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = src.intern_level(LevelNode::Param(n_u));
    let l1 = src.intern_level(LevelNode::Succ(LevelId::ZERO));
    let l2 = src.intern_level(LevelNode::Max(lu, l1));

    let sort0 = src.intern_sort(LevelId::ZERO);
    let sortu = src.intern_sort(lu);
    let bv0 = src.intern_bvar(0);
    let bv29 = src.intern_bvar(29);
    let bv30 = src.intern_bvar(30);
    let bv60 = src.intern_bvar(60);
    let bv61 = src.intern_bvar(61);
    let fv = src.intern_fvar(FVarId(n_x.0));
    let c0 = src.intern_const(n_c, &[]);
    let c1 = src.intern_const(n_c, &[lu]);
    let c2 = src.intern_const(n_c, &[lu, l1]);
    let c3 = src.intern_const(n_c, &[lu, l1, l2]);
    let nat_small = src.intern_nat_u64(42);
    let nat_64 = src.intern_nat_u64(1u64 << 40);
    let nat_big = src.intern_nat_big(&(BigUint::from(1u64) << 100));
    let lit_str = src.intern_str("hello");

    // Mix BVar(30) (in `uses_hi`, non-overflow) with Lam(_, BVar(61)) (overflow), then wrap in 33 binders.
    let lam61 = src.intern_lam(n_x, sort0, bv61, BinderInfo::Implicit);
    let mix_30_61 = src.intern_app(bv30, lam61);
    let mut wrapped = mix_30_61;
    for i in 0..33 {
        let info = if i % 2 == 0 {
            BinderInfo::Default
        } else {
            BinderInfo::InstImplicit
        };
        wrapped = src.intern_forall(n_x, sortu, wrapped, info);
    }
    let mdata_wrapped = src.intern_mdata(wrapped);
    let mdata_fv1 = src.intern_mdata(fv);
    let mdata_fv2 = src.intern_mdata(mdata_fv1);
    let mdata_bv61 = src.intern_mdata(bv61);
    let app_mdata_fv_bv61 = src.intern_app(mdata_fv2, mdata_bv61);
    let app_fvar = src.intern_app(fv, bv29);
    let let_nd = src.intern_let(n_x, sort0, nat_small, bv0, true);
    let proj_e = src.intern_proj(n_s, 2, c3);
    let _keep = (
        c0,
        c1,
        c2,
        bv60,
        nat_64,
        nat_big,
        lit_str,
        mdata_wrapped,
        app_mdata_fv_bv61,
        app_fvar,
        let_nd,
        proj_e,
    );

    // Extract raw v2-style `ExprHot` (flags/loose_bvar_range zeroed except NON_DEP_LET) + cold tables.
    let mut expr_hot = Vec::with_capacity(src.num_exprs());
    let mut cold_binders = Vec::new();
    let mut cold_levels = Vec::new();
    for i in 0..src.num_exprs() {
        let mut e = src.get_expr(ExprId(i as u32));
        if matches!(e.tag, ExprTag::Lam | ExprTag::ForallE) {
            let b = src.get_expr_binder(ExprId(i as u32)).unwrap();
            e.c = cold_binders.len() as u32;
            cold_binders.push(b);
        } else if e.tag == ExprTag::Const {
            let lvls = src.get_const_levels(ExprId(i as u32));
            e.b = cold_levels.len() as u32;
            e.c = lvls.len() as u32;
            cold_levels.extend(lvls.iter());
        }
        e.flags &= expr_flags::NON_DEP_LET;
        e.loose_bvar_range = 0;
        expr_hot.push(e);
    }

    let ref_arena = GlobalArena::from_snapshot_parts_recomputed(SnapshotArenaParts {
        names: src.names.clone(),
        levels: src.levels.clone(),
        expr_hot: expr_hot.clone(),
        expr_uses: Vec::new(),
        cold_binders: cold_binders.clone(),
        cold_levels: cold_levels.clone(),
        cold_bignats: src.cold_bignats.clone(),
        cold_strings: src.cold_strings.clone(),
        decls: Vec::new(),
        inductive_blocks: Vec::new(),
        extra_theorems: Vec::new(),
        uninterned_exprs: true,
    })
    .expect("reference from_snapshot_parts_recomputed");

    let prefix = SnapshotStreamedPrefix::new(
        src.names.clone(),
        src.levels.clone(),
        cold_binders,
        cold_levels,
        src.cold_bignats.clone(),
        src.cold_strings.clone(),
    )
    .expect("streamed prefix");
    let mut builder = prefix.begin_exprs(expr_hot.len()).expect("begin_exprs");
    for e in expr_hot {
        builder.push_expr(e).expect("push_expr");
    }
    // Pushing beyond `expected_exprs` must fail cleanly.
    let err_over = builder
        .push_expr(ExprHot {
            tag: ExprTag::BVar,
            flags: 0,
            loose_bvar_range: 0,
            a: 0,
            b: 0,
            c: 0,
        })
        .expect_err("push_expr past expected_exprs must fail");
    assert_eq!(err_over.code, "SNAPSHOT_CORRUPT");

    let streamed = builder
        .finish_arena(Vec::new(), Vec::new(), Vec::new(), true)
        .expect("finish_arena");

    assert_eq!(streamed.exprs.nodes, ref_arena.exprs.nodes);
    assert_eq!(streamed.exprs.uses_hi, ref_arena.exprs.uses_hi);
    assert_eq!(streamed.exprs.lists.items, ref_arena.exprs.lists.items);
    assert_eq!(streamed.exprs.lists.spans, ref_arena.exprs.lists.spans);
    assert_eq!(streamed.exprs.lets, ref_arena.exprs.lets);
    assert_eq!(streamed.exprs.projs, ref_arena.exprs.projs);
    assert_eq!(streamed.exprs.nat64s, ref_arena.exprs.nat64s);
    assert_eq!(streamed.expr_wide, ref_arena.expr_wide);
    assert_eq!(streamed.cold_binders, ref_arena.cold_binders);
    for i in 0..src.num_exprs() {
        let id = ExprId(i as u32);
        assert_eq!(
            streamed.get_expr(id).loose_bvar_range,
            ref_arena.get_expr(id).loose_bvar_range,
            "loose_bvar_range mismatch at expr {i}"
        );
        assert_eq!(
            streamed.get_expr(id).flags,
            ref_arena.get_expr(id).flags,
            "flags mismatch at expr {i}"
        );
    }

    // Finishing with fewer expressions than `expected_exprs` must fail cleanly.
    let short_prefix = SnapshotStreamedPrefix::new(
        src.names.clone(),
        src.levels.clone(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
        Vec::new(),
    )
    .expect("short prefix");
    let short_builder = short_prefix.begin_exprs(2).expect("begin_exprs(2)");
    let err_short = short_builder
        .finish_arena(Vec::new(), Vec::new(), Vec::new(), true)
        .expect_err("finish_arena with underfilled builder must fail");
    assert_eq!(err_short.code, "SNAPSHOT_CORRUPT");
}
