use num_bigint::BigUint;
use num_traits::{One, ToPrimitive};

use super::state::*;
use crate::arena::intern::GlobalArena;
use crate::nat::{NatOp, Primitives, StdlibCandidate};
use crate::source::{DeclKind, OwnedProgram};
use crate::types::QuotKind;
use crate::{Check, CheckPolicy, Val};

#[test]
fn shared_naturals_retains_base_entries() {
    let sn = SharedNaturals::default();
    let big = BigUint::from(1u32) << 2100usize;
    sn.save(10, big.clone());
    sn.retain_names_below(15);
    assert_eq!(sn.get(10).as_deref(), Some(&big));
}

#[test]
fn shared_naturals_retain_names_below_evicts_ephemeral() {
    let sn = SharedNaturals::default();
    let big_base = BigUint::from(1u32) << 2100usize;
    let big_ephem = BigUint::from(3u32) << 2100usize;
    sn.save(10, big_base.clone());
    sn.save(20, big_ephem);
    sn.retain_names_below(15);
    assert_eq!(sn.get(10).as_deref(), Some(&big_base));
    assert!(
        sn.get(20).is_none(),
        "retain_names_below must evict ephemeral NameIds >= cutoff"
    );
}

#[test]
fn issue503_shared_naturals_owned_move_bit_threshold_cap_and_rollback() {
    // 1. Exact bit/byte threshold: 31 limbs (1984 bits) and 32 limbs @ 2040 bits (255 bytes)
    //    must NOT be stored; 32 limbs @ 2041 bits (256 bytes) and 33 limbs MUST be stored.
    let sn = SharedNaturals::default();
    let bits_1984 = (BigUint::one() << 1983usize) | BigUint::one(); // 31 limbs, 248 bytes
    let bits_2040 = (BigUint::one() << 2039usize) | BigUint::one(); // 32 limbs, 255 bytes
    let bits_2041 = (BigUint::one() << 2040usize) | BigUint::one(); // 32 limbs, 256 bytes
    let bits_2112 = (BigUint::one() << 2111usize) | BigUint::one(); // 33 limbs, 264 bytes

    assert_eq!(bits_1984.bits(), 1984);
    assert_eq!(bits_2040.bits(), 2040);
    assert_eq!(bits_2041.bits(), 2041);
    assert_eq!(bits_2112.bits(), 2112);

    sn.save(1, bits_1984);
    sn.save(2, bits_2040);
    sn.save(3, bits_2041.clone());
    sn.save(4, bits_2112.clone());
    assert!(sn.get(1).is_none());
    assert!(sn.get(2).is_none());
    assert_eq!(sn.get(3).as_deref(), Some(&bits_2041));
    assert_eq!(sn.get(4).as_deref(), Some(&bits_2112));

    // 2. Concurrent duplicate publishes for the same NameId must charge budget only once and
    //    preserve the first published value.
    let shared = SharedNaturals::default();
    let big_a = (BigUint::one() << 4096usize) + 7u32;
    std::thread::scope(|s| {
        for _ in 0..4 {
            let v = big_a.clone();
            s.spawn(|| shared.save(42, v));
        }
    });
    assert_eq!(shared.get(42).as_deref(), Some(&big_a));
    {
        let guard = shared.store.read().unwrap();
        assert_eq!(guard.1.len(), 1);
        assert_eq!(guard.0, (big_a.bits() as usize).div_ceil(8));
    }

    // 3. Exact 64 MiB capacity boundary: fitting exactly succeeds, +1 byte rejected cleanly.
    let cap_sn = SharedNaturals::default();
    let chunk_bytes: usize = 16 << 20; // 16 MiB
    let chunk = BigUint::one() << (chunk_bytes * 8 - 1);
    assert_eq!((chunk.bits() as usize).div_ceil(8), chunk_bytes);
    for id in 0..4u32 {
        cap_sn.save(100 + id, chunk.clone());
        assert!(cap_sn.get(100 + id).is_some());
    }
    // Now at exact 64 MiB: even a minimal 256-byte entry must be rejected cleanly.
    cap_sn.save(104, bits_2041.clone());
    assert!(cap_sn.get(104).is_none());
    assert_eq!(cap_sn.store.read().unwrap().0, 64 << 20);

    // 4. Transactional rollback (`retain_names_below`) evicts ephemeral entries, keeps base
    //    untouched, frees budget, and lets reused ephemeral NameIds publish new values.
    let base_val = (BigUint::one() << 2200usize) + 11u32;
    let ephem_v1 = (BigUint::one() << 2200usize) + 22u32;
    let ephem_v2 = (BigUint::one() << 2200usize) + 33u32;
    let rb = SharedNaturals::default();
    rb.save(10, base_val.clone());
    rb.save(20, ephem_v1);
    rb.retain_names_below(15);
    assert_eq!(rb.get(10).as_deref(), Some(&base_val));
    assert!(rb.get(20).is_none());
    rb.save(20, ephem_v2.clone());
    assert_eq!(rb.get(10).as_deref(), Some(&base_val));
    assert_eq!(rb.get(20).as_deref(), Some(&ephem_v2));
}

#[test]
fn issue518_high_word_first_slice_beq_ble_matches_materialized() {
    let KComputeFixture { arena: a, .. } = build_k_compute_arena();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);

    // Build rich 512-bit base integers with distinct bit patterns across word boundaries.
    let mut base_a = BigUint::from(0u32);
    for w in 0..8usize {
        base_a |= BigUint::from(0x0123_4567_89ab_cdef_u64.rotate_left((w * 7) as u32)) << (w * 64);
    }
    let base_b = &base_a ^ BigUint::one(); // differs only at LSB bit 0
    let base_hi_diff = &base_a ^ (BigUint::one() << 200usize); // differs outside narrow masks
    let base_sparse_one = (BigUint::one() << 320usize) | (BigUint::one() << 65usize);

    let ta = m.bigint_ref(&base_a).unwrap();
    let tb = m.bigint_ref(&base_b).unwrap();
    let th = m.bigint_ref(&base_hi_diff).unwrap();
    let ts = m.bigint_ref(&base_sparse_one).unwrap();

    // Construct a diverse pool of `Big`, `Shifted`, `MaskedShift`, and nested `MaskedShift(Shifted)`
    // covering offsets 0, 1, 63, 64, 65, 127, 128, 129, unequal widths with equal values (e.g.
    // 129-bit slice equal to 1 vs 64-bit slice equal to 1), masked-out high-bit differences,
    // and all-zero slices.
    let mut pool: Vec<T> = vec![ta, tb, th, ts];
    for &(base, off) in &[
        (ta, 1u32),
        (ta, 63),
        (ta, 64),
        (ta, 65),
        (tb, 63),
        (tb, 64),
        (tb, 65),
        (ts, 65),
        (ta, 600), // past bit_len -> zero
    ] {
        pool.push(m.alloc(Cell::Shifted(base, off)).unwrap());
    }
    for &(base, off, width) in &[
        (ta, 0u32, 65u32),
        (tb, 0, 65),
        (ta, 0, 129),
        (th, 0, 129), // equal inside low 129 bits, differs at bit 200 outside mask!
        (ta, 63, 128),
        (ta, 64, 128),
        (ta, 65, 129),
        (tb, 65, 129),
        (ts, 65, 129), // 129-bit window whose value is just `1`!
        (ts, 65, 65),  // 65-bit window whose value is also `1`!
        (ts, 65, 200), // 200-bit window whose value is also `1`!
        (ta, 0, 0),    // zero width
        (ta, 500, 128),
    ] {
        pool.push(m.alloc(Cell::MaskedShift(base, off, width)).unwrap());
    }
    // Nested `MaskedShift(Shifted(base, 30), 35, 129)` == offset 65, width 129!
    let sh30 = m.alloc(Cell::Shifted(ts, 30)).unwrap();
    let nested_one = m.alloc(Cell::MaskedShift(sh30, 35, 129)).unwrap();
    pool.push(nested_one);
    let sh31 = m.alloc(Cell::Shifted(ta, 31)).unwrap();
    let nested_a65 = m.alloc(Cell::MaskedShift(sh31, 34, 129)).unwrap();
    pool.push(nested_a65);

    let materialized: Vec<BigUint> = pool
        .iter()
        .map(|&t| m.materialize_bits(t).expect("valid pool item"))
        .collect();

    for (i, &x) in pool.iter().enumerate() {
        for (j, &y) in pool.iter().enumerate() {
            let exp_eq = materialized[i] == materialized[j];
            let exp_le = materialized[i] <= materialized[j];
            let got_eq = m.eval_nat_op(NatOp::Beq, x, y).unwrap();
            let got_le = m.eval_nat_op(NatOp::Ble, x, y).unwrap();
            assert_eq!(
                got_eq == m.bool_true_t,
                exp_eq,
                "Beq mismatch for pool[{i}] vs pool[{j}]"
            );
            assert_eq!(
                got_le == m.bool_true_t,
                exp_le,
                "Ble mismatch for pool[{i}] vs pool[{j}]"
            );
        }
    }

    // Width > MAX_BITS on a non-exhausted slice must still bail out cleanly (`None`),
    // matching `materialize_bits`.
    let huge_w = (crate::nat::MAX_BITS as u32) + 1;
    let over_mask = m.alloc(Cell::MaskedShift(ta, 0, huge_w)).unwrap();
    assert!(m.materialize_bits(over_mask).is_none());
    assert!(m.eval_nat_op(NatOp::Beq, over_mask, ta).is_none());
    assert!(m.eval_nat_op(NatOp::Ble, ta, over_mask).is_none());
}

#[test]
fn same_endpoint_accepts_equal_small() {
    let mut a = GlobalArena::new();
    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);
    let x = m.num(42).unwrap();
    assert!(m.same_endpoint(x, x));
}

#[test]
fn same_endpoint_rejects_zero_sentinel() {
    let mut a = GlobalArena::new();
    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);
    assert!(
        !m.same_endpoint(0, 0),
        "erased proof / empty sentinel 0 must NEVER equate with 0"
    );
}

#[test]
fn eval_nat_div_nonzero() {
    let mut a = GlobalArena::new();
    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);
    let x = m.num(7).unwrap();
    let y = m.num(2).unwrap();
    let r = m.eval_nat_op(NatOp::Div, x, y).unwrap();
    assert_eq!(m.as_u64(r), Some(3));
}

#[test]
fn eval_nat_div_by_zero_is_zero() {
    let mut a = GlobalArena::new();
    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);
    let x = m.num(7).unwrap();
    let z = m.num(0).unwrap();
    let r = m.eval_nat_op(NatOp::Div, x, z).unwrap();
    assert_eq!(m.as_u64(r), Some(0));
}

#[test]
fn op_bits_power_ones_and_shr_semantics() {
    use crate::types::{
        ConstructorInfo, InductiveInfo, LevelId, LevelNode, NameId, RecursorInfo, RecursorRule,
    };
    let mut a = GlobalArena::new();
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nbool = a.intern_name_str(NameId::ANONYMOUS, "Bool");
    let ntrue = a.intern_name_str(nbool, "true");
    let nfalse = a.intern_name_str(nbool, "false");
    let nbrec = a.intern_name_str(nbool, "rec");
    let bty = a.intern_const(nbool, &[]);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: nbool,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([nbool]),
            ctors: Box::new([nfalse, ntrue]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: nfalse,
                level_params: Box::new([]),
                ty: bty,
                indep_ind: nbool,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: ntrue,
                level_params: Box::new([]),
                ty: bty,
                indep_ind: nbool,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: nbrec,
            level_params: Box::new([]),
            ty: type0,
            all: Box::new([nbool]),
            num_params: 0,
            num_indices: 0,
            num_motives: 0,
            num_minors: 0,
            rules: Box::new([
                RecursorRule {
                    ctor: nfalse,
                    nfields: 0,
                    rhs: bty,
                },
                RecursorRule {
                    ctor: ntrue,
                    nfields: 0,
                    rhs: bty,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );
    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(
        &view,
        &prim,
        &nats,
        view.decls.len() as u32,
        &mut scratch,
        false,
    );

    let p65536 = m.alloc(Cell::Power(65_536)).unwrap();
    let ten = m.num(10).unwrap();
    let mask1023 = m.num(1023).unwrap();
    let zero = m.num(0).unwrap();

    let shifted = m.eval_nat_op(NatOp::Shr, p65536, ten).unwrap();
    assert!(matches!(m.s.cells[shifted as usize], Cell::Power(65_526)));
    let low = m.eval_nat_op(NatOp::And, shifted, mask1023).unwrap();
    assert_eq!(m.as_u64(low), Some(0));
    let eq0 = m.eval_nat_op(NatOp::Beq, zero, p65536).unwrap();
    assert_eq!(eq0, DATA0_TAG | prim.no);
    let le0 = m.eval_nat_op(NatOp::Ble, zero, p65536).unwrap();
    assert_eq!(le0, DATA0_TAG | prim.yes);
    let p100 = m.alloc(Cell::Power(100)).unwrap();
    let one = m.num(1).unwrap();
    let ones100 = m.eval_nat_op(NatOp::Sub, p100, one).unwrap();
    assert!(matches!(m.s.cells[ones100 as usize], Cell::Ones(100)));
}

#[test]
fn disjoint_never_separates_prop_inductive_ctors_and_separates_type_ctors() {
    use crate::types::{
        ConstructorInfo, InductiveInfo, LevelId, LevelNode, NameId, RecursorInfo, RecursorRule,
    };
    let mut a = GlobalArena::new();
    let prop = a.intern_sort(LevelId::ZERO);
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);

    // 1. A `Prop`-valued 2-constructor inductive (proof-irrelevant: c1 == c2 in Lean 4!).
    let np = a.intern_name_str(NameId::ANONYMOUS, "MyPropOr");
    let np1 = a.intern_name_str(np, "inl");
    let np2 = a.intern_name_str(np, "inr");
    let nprec = a.intern_name_str(np, "rec");
    let pty = a.intern_const(np, &[]);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: np,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([np]),
            ctors: Box::new([np1, np2]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: np1,
                level_params: Box::new([]),
                ty: pty,
                indep_ind: np,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: np2,
                level_params: Box::new([]),
                ty: pty,
                indep_ind: np,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: nprec,
            level_params: Box::new([]),
            ty: prop,
            all: Box::new([np]),
            num_params: 0,
            num_indices: 0,
            num_motives: 0,
            num_minors: 0,
            rules: Box::new([
                RecursorRule {
                    ctor: np1,
                    nfields: 0,
                    rhs: pty,
                },
                RecursorRule {
                    ctor: np2,
                    nfields: 0,
                    rhs: pty,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // 2. A `Type`-valued 2-constructor inductive (`returns_type == true`: c1 != c2!).
    let nt = a.intern_name_str(NameId::ANONYMOUS, "MyTypeSum");
    let nt1 = a.intern_name_str(nt, "left");
    let nt2 = a.intern_name_str(nt, "right");
    let ntrec = a.intern_name_str(nt, "rec");
    let tty = a.intern_const(nt, &[]);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: nt,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([nt]),
            ctors: Box::new([nt1, nt2]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: nt1,
                level_params: Box::new([]),
                ty: tty,
                indep_ind: nt,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: nt2,
                level_params: Box::new([]),
                ty: tty,
                indep_ind: nt,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: ntrec,
            level_params: Box::new([]),
            ty: type0,
            all: Box::new([nt]),
            num_params: 0,
            num_indices: 0,
            num_motives: 0,
            num_minors: 0,
            rules: Box::new([
                RecursorRule {
                    ctor: nt1,
                    nfields: 0,
                    rhs: tty,
                },
                RecursorRule {
                    ctor: nt2,
                    nfields: 0,
                    rhs: tty,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut c = Check::new(&view, prim, &nats);
    c.limit = view.decls.len() as u32;

    let p1 = c.v(Val::Const(np1.0, 0));
    let p2 = c.v(Val::Const(np2.0, 0));
    assert!(
        !c.separated(p1, p2).unwrap(),
        "Prop-valued inductive constructors must NEVER be declared disjoint (proof irrelevance!)"
    );

    let t1 = c.v(Val::Const(nt1.0, 0));
    let t2 = c.v(Val::Const(nt2.0, 0));
    assert!(
        c.separated(t1, t2).unwrap(),
        "Distinct constructors of a Type-valued inductive must be separated"
    );
    assert!(!c.separated(t1, t1).unwrap());
}

#[test]
fn forged_ite_follows_definition_without_shortcut() {
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };
    let mut a = GlobalArena::new();
    let prop = a.intern_sort(LevelId::ZERO);
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);

    let nbool = a.intern_name_str(NameId::ANONYMOUS, "Bool");
    let nfalse = a.intern_name_str(nbool, "false");
    let ntrue = a.intern_name_str(nbool, "true");
    let nbrec = a.intern_name_str(nbool, "rec");
    let bty = a.intern_const(nbool, &[]);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: nbool,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([nbool]),
            ctors: Box::new([nfalse, ntrue]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: nfalse,
                level_params: Box::new([]),
                ty: bty,
                indep_ind: nbool,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: ntrue,
                level_params: Box::new([]),
                ty: bty,
                indep_ind: nbool,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: nbrec,
            level_params: Box::new([]),
            ty: type0,
            all: Box::new([nbool]),
            num_params: 0,
            num_indices: 0,
            num_motives: 0,
            num_minors: 0,
            rules: Box::new([
                RecursorRule {
                    ctor: nfalse,
                    nfields: 0,
                    rhs: bty,
                },
                RecursorRule {
                    ctor: ntrue,
                    nfields: 0,
                    rhs: bty,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    let ndec = a.intern_name_str(NameId::ANONYMOUS, "Decidable");
    let ndec_intro = a.intern_name_str(ndec, "intro");
    let ndec_rec = a.intern_name_str(ndec, "rec");
    let dec_ty = a.intern_forall(nx, prop, type0, BinderInfo::Default);
    let dec_c = a.intern_const(ndec, &[]);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: ndec,
            level_params: Box::new([]),
            ty: dec_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([ndec]),
            ctors: Box::new([ndec_intro]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: ndec_intro,
            level_params: Box::new([]),
            ty: dec_ty,
            indep_ind: ndec,
            cidx: 0,
            num_params: 1,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: ndec_rec,
            level_params: Box::new([]),
            ty: dec_ty,
            all: Box::new([ndec]),
            num_params: 1,
            num_indices: 0,
            num_motives: 0,
            num_minors: 0,
            rules: Box::new([RecursorRule {
                ctor: ndec_intro,
                nfields: 2,
                rhs: dec_c,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Forged `ite` that ALWAYS returns the `else` branch `#0` regardless of condition!
    let nite = a.intern_name_str(NameId::ANONYMOUS, "ite");
    let mut forged = b0;
    for _ in 0..5 {
        forged = a.intern_lam(nx, type0, forged, BinderInfo::Default);
    }
    a.push_decl(Decl::Definition {
        name: nite,
        level_params: Box::new([]),
        ty: type0,
        val: forged,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([nite]),
    });
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(
        &view,
        &prim,
        &nats,
        view.decls.len() as u32,
        &mut scratch,
        false,
    );
    let dec_fields = Fields::append(&mut m.s.packed, &[0, DATA0_TAG | ntrue.0]).unwrap();
    let dec_val = m.alloc(Cell::Data(ndec_intro.0, dec_fields)).unwrap();
    // `ite α c (Decidable.intro Bool.true _) Bool.true Bool.false` must follow the forged
    // definition (`#0` = `Bool.false`), never shortcut to `Bool.true`.
    let mut app = m.alloc(Cell::App(SYM_TAG | nite.0, 0)).unwrap();
    app = m.alloc(Cell::App(app, 0)).unwrap();
    app = m.alloc(Cell::App(app, dec_val)).unwrap();
    app = m.alloc(Cell::App(app, DATA0_TAG | ntrue.0)).unwrap();
    app = m.alloc(Cell::App(app, DATA0_TAG | nfalse.0)).unwrap();
    let res = m
        .drive::<false>(Control::Atom(app))
        .and_then(|v| m.extract_scalar(v));
    assert!(
        matches!(res, Some(Scalar::Bool(false))),
        "forged ite definition must evaluate to else branch without shortcut"
    );
}

struct KComputeFixture {
    arena: GlobalArena,
    nat: crate::types::NameId,
    bool_ty: crate::types::NameId,
    btrue: crate::types::NameId,
    eq_rec: crate::types::NameId,
    intro: crate::types::NameId,
    quot_mk: crate::types::NameId,
    fin: crate::types::NameId,
    fin_mk: crate::types::NameId,
    nat_add: crate::types::NameId,
    phantom: crate::types::NameId,
}

/// Build a minimal arena with canonical `Nat`, `Bool`, `True`, `Eq`, `Quot`, `Fin`, and `Nat.add`
/// for direct `Check::compute` / `Machine` K-reduction and Cheney GC testing.
fn build_k_compute_arena() -> KComputeFixture {
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };
    let mut a = GlobalArena::new();
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let prop = a.intern_sort(l0);
    let type0 = a.intern_sort(l1);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let nv = a.intern_name_str(NameId::ANONYMOUS, "v");
    let lu = a.intern_level(LevelNode::Param(nu));
    let lv = a.intern_level(LevelNode::Param(nv));
    let sort_u = a.intern_sort(lu);
    let sort_v = a.intern_sort(lv);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);
    let b4 = a.intern_bvar(4);

    // 1. Canonical Nat
    let nat_n = a.intern_name_str(NameId::ANONYMOUS, "Nat");
    let zero_n = a.intern_name_str(nat_n, "zero");
    let succ_n = a.intern_name_str(nat_n, "succ");
    let nat_rec_n = a.intern_name_str(nat_n, "rec");
    let nat_c = a.intern_const(nat_n, &[]);
    let zero_c = a.intern_const(zero_n, &[]);
    let succ_c = a.intern_const(succ_n, &[]);
    let succ_ty = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat_mot_ty = a.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
    let nat_min_z = a.intern_app(b0, zero_c);
    let nat_min_s = {
        let sb1 = a.intern_app(succ_c, b1);
        let m_sb1 = a.intern_app(b3, sb1);
        let m_b0 = a.intern_app(b2, b0);
        let arr = a.intern_forall(nx, m_b0, m_sb1, BinderInfo::Default);
        a.intern_forall(nx, nat_c, arr, BinderInfo::Default)
    };
    let nat_rec_ty = {
        let ret = a.intern_app(b3, b0);
        let t = a.intern_forall(nx, nat_c, ret, BinderInfo::Default);
        let t = a.intern_forall(nx, nat_min_s, t, BinderInfo::Default);
        let t = a.intern_forall(nx, nat_min_z, t, BinderInfo::Default);
        a.intern_forall(nx, nat_mot_ty, t, BinderInfo::Default)
    };
    let nat_rhs_z = {
        let t = a.intern_lam(nx, nat_min_s, b1, BinderInfo::Default);
        let t = a.intern_lam(nx, nat_min_z, t, BinderInfo::Default);
        a.intern_lam(nx, nat_mot_ty, t, BinderInfo::Default)
    };
    let nat_rhs_s = {
        let rec_u = a.intern_const(nat_rec_n, &[lu]);
        let r1 = a.intern_app(rec_u, b3);
        let r2 = a.intern_app(r1, b2);
        let r3 = a.intern_app(r2, b1);
        let ih = a.intern_app(r3, b0);
        let s1 = a.intern_app(b1, b0);
        let body = a.intern_app(s1, ih);
        let t = a.intern_lam(nx, nat_c, body, BinderInfo::Default);
        let t = a.intern_lam(nx, nat_min_s, t, BinderInfo::Default);
        let t = a.intern_lam(nx, nat_min_z, t, BinderInfo::Default);
        a.intern_lam(nx, nat_mot_ty, t, BinderInfo::Default)
    };
    a.push_inductive_block(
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
                ty: succ_ty,
                indep_ind: nat_n,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: nat_rec_n,
            level_params: Box::new([nu]),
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
                    rhs: nat_rhs_z,
                },
                RecursorRule {
                    ctor: succ_n,
                    nfields: 1,
                    rhs: nat_rhs_s,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Nat.add (simple Peano def so compute's native NatOp::Add triggers)
    let add_n = a.intern_name_str(nat_n, "add");
    let add_ty = {
        let t = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    let add_val = {
        let rec1 = a.intern_const(nat_rec_n, &[l1]);
        let mot = a.intern_lam(nx, nat_c, nat_c, BinderInfo::Default);
        let step = {
            let s = a.intern_app(succ_c, b0);
            let t = a.intern_lam(nx, nat_c, s, BinderInfo::Default);
            a.intern_lam(nx, nat_c, t, BinderInfo::Default)
        };
        let r1 = a.intern_app(rec1, mot);
        let r2 = a.intern_app(r1, b1);
        let r3 = a.intern_app(r2, step);
        let r4 = a.intern_app(r3, b0);
        let t = a.intern_lam(nx, nat_c, r4, BinderInfo::Default);
        a.intern_lam(nx, nat_c, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: add_n,
        level_params: Box::new([]),
        ty: add_ty,
        val: add_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([add_n]),
    });

    // 2. Bool
    let bool_n = a.intern_name_str(NameId::ANONYMOUS, "Bool");
    let bfalse_n = a.intern_name_str(bool_n, "false");
    let btrue_n = a.intern_name_str(bool_n, "true");
    let brec_n = a.intern_name_str(bool_n, "rec");
    let bool_c = a.intern_const(bool_n, &[]);
    let bfalse_c = a.intern_const(bfalse_n, &[]);
    let btrue_c = a.intern_const(btrue_n, &[]);
    let bmot = a.intern_forall(nx, bool_c, sort_u, BinderInfo::Default);
    let bmin_f = a.intern_app(b0, bfalse_c);
    let bmin_t = a.intern_app(b1, btrue_c);
    let brec_ty = {
        let ret = a.intern_app(b3, b0);
        let t = a.intern_forall(nx, bool_c, ret, BinderInfo::Default);
        let t = a.intern_forall(nx, bmin_t, t, BinderInfo::Default);
        let t = a.intern_forall(nx, bmin_f, t, BinderInfo::Default);
        a.intern_forall(nx, bmot, t, BinderInfo::Default)
    };
    let brhs_f = {
        let t = a.intern_lam(nx, bmin_t, b1, BinderInfo::Default);
        let t = a.intern_lam(nx, bmin_f, t, BinderInfo::Default);
        a.intern_lam(nx, bmot, t, BinderInfo::Default)
    };
    let brhs_t = {
        let t = a.intern_lam(nx, bmin_t, b0, BinderInfo::Default);
        let t = a.intern_lam(nx, bmin_f, t, BinderInfo::Default);
        a.intern_lam(nx, bmot, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: bool_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([bool_n]),
            ctors: Box::new([bfalse_n, btrue_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: bfalse_n,
                level_params: Box::new([]),
                ty: bool_c,
                indep_ind: bool_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: btrue_n,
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
            name: brec_n,
            level_params: Box::new([nu]),
            ty: brec_ty,
            all: Box::new([bool_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: bfalse_n,
                    nfields: 0,
                    rhs: brhs_f,
                },
                RecursorRule {
                    ctor: btrue_n,
                    nfields: 0,
                    rhs: brhs_t,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // 3. True
    let true_n = a.intern_name_str(NameId::ANONYMOUS, "True");
    let intro_n = a.intern_name_str(true_n, "intro");
    let trec_n = a.intern_name_str(true_n, "rec");
    let true_c = a.intern_const(true_n, &[]);
    let intro_c = a.intern_const(intro_n, &[]);
    let tmot = a.intern_forall(nx, true_c, sort_u, BinderInfo::Default);
    let tmin = a.intern_app(b0, intro_c);
    let trec_ty = {
        let ret = a.intern_app(b2, b0);
        let t = a.intern_forall(nx, true_c, ret, BinderInfo::Default);
        let t = a.intern_forall(nx, tmin, t, BinderInfo::Default);
        a.intern_forall(nx, tmot, t, BinderInfo::Default)
    };
    let trhs = {
        let t = a.intern_lam(nx, tmin, b0, BinderInfo::Default);
        a.intern_lam(nx, tmot, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: true_n,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([true_n]),
            ctors: Box::new([intro_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: intro_n,
            level_params: Box::new([]),
            ty: true_c,
            indep_ind: true_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: trec_n,
            level_params: Box::new([nu]),
            ty: trec_ty,
            all: Box::new([true_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: intro_n,
                nfields: 0,
                rhs: trhs,
            }]),
            k: true,
            is_unsafe: false,
        }],
    );

    // 4. Eq
    let eq_n = a.intern_name_str(NameId::ANONYMOUS, "Eq");
    let eq_refl_n = a.intern_name_str(eq_n, "refl");
    let eq_rec_n = a.intern_name_str(eq_n, "rec");
    let eq_u = a.intern_const(eq_n, &[lu]);
    let refl_u = a.intern_const(eq_refl_n, &[lu]);
    let eq_ty = {
        let t = a.intern_forall(nx, b1, prop, BinderInfo::Default);
        let t = a.intern_forall(nx, b0, t, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    let eq_refl_ty = {
        let r1 = a.intern_app(eq_u, b1);
        let r2 = a.intern_app(r1, b0);
        let r3 = a.intern_app(r2, b0);
        let t = a.intern_forall(nx, b0, r3, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    let eq_mot_ty = {
        let e1 = a.intern_app(eq_u, b2);
        let e2 = a.intern_app(e1, b1);
        let e3 = a.intern_app(e2, b0);
        let t = a.intern_forall(nx, e3, sort_v, BinderInfo::Default);
        a.intern_forall(nx, b1, t, BinderInfo::Default)
    };
    let eq_minor_ty = {
        let r1 = a.intern_app(refl_u, b2);
        let r2 = a.intern_app(r1, b1);
        let m1 = a.intern_app(b0, b1);
        a.intern_app(m1, r2)
    };
    let eq_rec_ty = {
        let e1 = a.intern_app(eq_u, b4);
        let e2 = a.intern_app(e1, b3);
        let e3 = a.intern_app(e2, b0);
        let ret1 = a.intern_app(b3, b1);
        let ret = a.intern_app(ret1, b0);
        let t = a.intern_forall(nx, e3, ret, BinderInfo::Default);
        let t = a.intern_forall(nx, b3, t, BinderInfo::Default);
        let t = a.intern_forall(nx, eq_minor_ty, t, BinderInfo::Default);
        let t = a.intern_forall(nx, eq_mot_ty, t, BinderInfo::Default);
        let t = a.intern_forall(nx, b0, t, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    let eq_rhs = {
        let t = a.intern_lam(nx, eq_minor_ty, b0, BinderInfo::Default);
        let t = a.intern_lam(nx, eq_mot_ty, t, BinderInfo::Default);
        let t = a.intern_lam(nx, b0, t, BinderInfo::Default);
        a.intern_lam(nx, sort_u, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: eq_n,
            level_params: Box::new([nu]),
            ty: eq_ty,
            num_params: 2,
            num_indices: 1,
            all: Box::new([eq_n]),
            ctors: Box::new([eq_refl_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: eq_refl_n,
            level_params: Box::new([nu]),
            ty: eq_refl_ty,
            indep_ind: eq_n,
            cidx: 0,
            num_params: 2,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: eq_rec_n,
            level_params: Box::new([nv, nu]),
            ty: eq_rec_ty,
            all: Box::new([eq_n]),
            num_params: 2,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: eq_refl_n,
                nfields: 0,
                rhs: eq_rhs,
            }]),
            k: true,
            is_unsafe: false,
        }],
    );

    // 5. Quot / Quot.mk
    let quot_n = a.intern_name_str(NameId::ANONYMOUS, "Quot");
    let quot_mk_n = a.intern_name_str(quot_n, "mk");
    let rel_ty = {
        let t = a.intern_forall(nx, b1, prop, BinderInfo::Default);
        a.intern_forall(nx, b0, t, BinderInfo::Default)
    };
    let quot_ty = {
        let t = a.intern_forall(nx, rel_ty, sort_u, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    let quot_u = a.intern_const(quot_n, &[lu]);
    let quot_mk_ty = {
        let q1 = a.intern_app(quot_u, b2);
        let q2 = a.intern_app(q1, b1);
        let t = a.intern_forall(nx, b1, q2, BinderInfo::Default);
        let t = a.intern_forall(nx, rel_ty, t, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Quot {
        name: quot_n,
        level_params: Box::new([nu]),
        ty: quot_ty,
        kind: QuotKind::Type,
    });
    a.push_decl(Decl::Quot {
        name: quot_mk_n,
        level_params: Box::new([nu]),
        ty: quot_mk_ty,
        kind: QuotKind::Ctor,
    });

    // 6. Fin (Nat -> Type 0) with Fin.mk (n : Nat) (val : Nat) (isLt : True) : Fin n
    let fin_n = a.intern_name_str(NameId::ANONYMOUS, "Fin");
    let fin_mk_n = a.intern_name_str(fin_n, "mk");
    let fin_rec_n = a.intern_name_str(fin_n, "rec");
    let fin_c = a.intern_const(fin_n, &[]);
    let fin_mk_c = a.intern_const(fin_mk_n, &[]);
    let fin_ty = a.intern_forall(nx, nat_c, type0, BinderInfo::Default);
    let fin_mk_ty = {
        let f_b2 = a.intern_app(fin_c, b2);
        let t = a.intern_forall(nx, true_c, f_b2, BinderInfo::Default);
        let t = a.intern_forall(nx, nat_c, t, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    let fin_mot = {
        let f_b0 = a.intern_app(fin_c, b0);
        a.intern_forall(nx, f_b0, sort_u, BinderInfo::Default)
    };
    let fin_min = {
        let m1 = a.intern_app(fin_mk_c, b3);
        let m2 = a.intern_app(m1, b1);
        let m3 = a.intern_app(m2, b0);
        let ret = a.intern_app(b2, m3);
        let t = a.intern_forall(nx, true_c, ret, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    let fin_rec_ty = {
        let f_b2 = a.intern_app(fin_c, b2);
        let ret = a.intern_app(b2, b0);
        let t = a.intern_forall(nx, f_b2, ret, BinderInfo::Default);
        let t = a.intern_forall(nx, fin_min, t, BinderInfo::Default);
        let t = a.intern_forall(nx, fin_mot, t, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    let fin_rhs = {
        let c1 = a.intern_app(b2, b1);
        let c2 = a.intern_app(c1, b0);
        let t = a.intern_lam(nx, true_c, c2, BinderInfo::Default);
        let t = a.intern_lam(nx, nat_c, t, BinderInfo::Default);
        let t = a.intern_lam(nx, fin_min, t, BinderInfo::Default);
        let t = a.intern_lam(nx, fin_mot, t, BinderInfo::Default);
        a.intern_lam(nx, nat_c, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: fin_n,
            level_params: Box::new([]),
            ty: fin_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([fin_n]),
            ctors: Box::new([fin_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: fin_mk_n,
            level_params: Box::new([]),
            ty: fin_mk_ty,
            indep_ind: fin_n,
            cidx: 0,
            num_params: 1,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: fin_rec_n,
            level_params: Box::new([nu]),
            ty: fin_rec_ty,
            all: Box::new([fin_n]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: fin_mk_n,
                nfields: 2,
                rhs: fin_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // 7. Universe-polymorphic 0-arg `Phantom.{u} : Type 0`
    let ph_n = a.intern_name_str(NameId::ANONYMOUS, "Phantom");
    let ph_mk_n = a.intern_name_str(ph_n, "mk");
    let ph_rec_n = a.intern_name_str(ph_n, "rec");
    let ph_u = a.intern_const(ph_n, &[lu]);
    let ph_mk_u = a.intern_const(ph_mk_n, &[lu]);
    let ph_mot = a.intern_forall(nx, ph_u, sort_v, BinderInfo::Default);
    let ph_min = a.intern_app(b0, ph_mk_u);
    let ph_rec_ty = {
        let ret = a.intern_app(b2, b0);
        let t = a.intern_forall(nx, ph_u, ret, BinderInfo::Default);
        let t = a.intern_forall(nx, ph_min, t, BinderInfo::Default);
        a.intern_forall(nx, ph_mot, t, BinderInfo::Default)
    };
    let ph_rhs = {
        let t = a.intern_lam(nx, ph_min, b0, BinderInfo::Default);
        a.intern_lam(nx, ph_mot, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: ph_n,
            level_params: Box::new([nu]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([ph_n]),
            ctors: Box::new([ph_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: ph_mk_n,
            level_params: Box::new([nu]),
            ty: ph_u,
            indep_ind: ph_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: ph_rec_n,
            level_params: Box::new([nv, nu]),
            ty: ph_rec_ty,
            all: Box::new([ph_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: ph_mk_n,
                nfields: 0,
                rhs: ph_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    a.finalize_readonly();
    let _ = (eq_n, true_n, quot_n);
    KComputeFixture {
        arena: a,
        nat: nat_n,
        bool_ty: bool_n,
        btrue: btrue_n,
        eq_rec: eq_rec_n,
        intro: intro_n,
        quot_mk: quot_mk_n,
        fin: fin_n,
        fin_mk: fin_mk_n,
        nat_add: add_n,
        phantom: ph_n,
    }
}

#[test]
fn compute_k_reduction_fin_wrapper_family_quot_and_typeconst() {
    let KComputeFixture {
        arena: a,
        nat: nat_n,
        bool_ty: bool_n,
        btrue: btrue_n,
        eq_rec: eq_rec_n,
        intro: intro_n,
        quot_mk: quot_mk_n,
        fin: fin_n,
        fin_mk: fin_mk_n,
        nat_add: add_n,
        phantom: ph_n,
    } = build_k_compute_arena();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    assert!(prim.nat_canonical, "canonical Nat must be recognized");
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;

    let run_eq_rec = |build_endpoints: &dyn Fn(&mut Machine<'_>) -> (T, T), force_gc: bool| {
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        if force_gc {
            m.threshold = 2;
        }
        let (lhs, rhs) = build_endpoints(&mut m);
        let rec = SYM_TAG | eq_rec_n.0;
        let minor = DATA0_TAG | btrue_n.0;
        let mut app = m.alloc(Cell::App(rec, 0)).unwrap();
        app = m.alloc(Cell::App(app, lhs)).unwrap();
        app = m.alloc(Cell::App(app, 0)).unwrap();
        app = m.alloc(Cell::App(app, minor)).unwrap();
        app = m.alloc(Cell::App(app, rhs)).unwrap();
        app = m.alloc(Cell::App(app, 0)).unwrap();
        m.drive::<false>(Control::Atom(app))
            .and_then(|res| m.extract_scalar(res))
    };

    // 1. Fin.mk (Nat-wrapper with Prop field): Fin.mk 10 (2 + 3) True.intro == Fin.mk 10 5 True.intro
    let fin_res = run_eq_rec(
        &|m| {
            let n10 = m.num(10).unwrap();
            let n2 = m.num(2).unwrap();
            let n3 = m.num(3).unwrap();
            let n5 = m.num(5).unwrap();
            let add_2 = m.alloc(Cell::App(SYM_TAG | add_n.0, n2)).unwrap();
            let add_2_3 = m.alloc(Cell::App(add_2, n3)).unwrap();
            let mk = SYM_TAG | fin_mk_n.0;
            let intro = DATA0_TAG | intro_n.0;
            let l1 = m.alloc(Cell::App(mk, n10)).unwrap();
            let l2 = m.alloc(Cell::App(l1, add_2_3)).unwrap();
            let lhs = m.alloc(Cell::App(l2, intro)).unwrap();
            let r1 = m.alloc(Cell::App(mk, n10)).unwrap();
            let r2 = m.alloc(Cell::App(r1, n5)).unwrap();
            let rhs = m.alloc(Cell::App(r2, intro)).unwrap();
            (lhs, rhs)
        },
        false,
    );
    assert!(matches!(fin_res, Some(Scalar::Bool(true))));

    // 2. Fin n (Nat -> Sort _ family) WITH forced Cheney GC while Cell::Family & Need::FieldLeft are live!
    let fam_res = run_eq_rec(
        &|m| {
            let n2 = m.num(2).unwrap();
            let n3 = m.num(3).unwrap();
            let n5 = m.num(5).unwrap();
            let add_2 = m.alloc(Cell::App(SYM_TAG | add_n.0, n2)).unwrap();
            let add_2_3 = m.alloc(Cell::App(add_2, n3)).unwrap();
            let lhs = m.alloc(Cell::App(SYM_TAG | fin_n.0, add_2_3)).unwrap();
            let rhs = m.alloc(Cell::App(SYM_TAG | fin_n.0, n5)).unwrap();
            (lhs, rhs)
        },
        true,
    );
    assert!(matches!(fam_res, Some(Scalar::Bool(true))));

    // 3. Quot.mk on equal Nat values succeeds; Quot.mk on erased Sort/Pi (0) MUST abort (None).
    let quot_ok = run_eq_rec(
        &|m| {
            let n5 = m.num(5).unwrap();
            let qmk = SYM_TAG | quot_mk_n.0;
            let l1 = m.alloc(Cell::App(qmk, 0)).unwrap();
            let l2 = m.alloc(Cell::App(l1, 0)).unwrap();
            let lhs = m.alloc(Cell::App(l2, n5)).unwrap();
            let r1 = m.alloc(Cell::App(qmk, 0)).unwrap();
            let r2 = m.alloc(Cell::App(r1, 0)).unwrap();
            let rhs = m.alloc(Cell::App(r2, n5)).unwrap();
            (lhs, rhs)
        },
        false,
    );
    assert!(matches!(quot_ok, Some(Scalar::Bool(true))));

    let quot_erased = run_eq_rec(
        &|m| {
            let qmk = SYM_TAG | quot_mk_n.0;
            let l1 = m.alloc(Cell::App(qmk, 0)).unwrap();
            let l2 = m.alloc(Cell::App(l1, 0)).unwrap();
            let lhs = m.alloc(Cell::App(l2, 0)).unwrap();
            let r1 = m.alloc(Cell::App(qmk, 0)).unwrap();
            let r2 = m.alloc(Cell::App(r1, 0)).unwrap();
            let rhs = m.alloc(Cell::App(r2, 0)).unwrap();
            (lhs, rhs)
        },
        false,
    );
    assert!(
        quot_erased.is_none(),
        "Quot.mk with erased payload 0 must never K-reduce"
    );

    // 4. Monomorphic 0-arg Ind: Nat == Nat succeeds; Nat == Bool & polymorphic Phantom MUST abort.
    let nat_eq_nat = run_eq_rec(&|_| (SYM_TAG | nat_n.0, SYM_TAG | nat_n.0), false);
    assert!(matches!(nat_eq_nat, Some(Scalar::Bool(true))));

    let nat_eq_bool = run_eq_rec(&|_| (SYM_TAG | nat_n.0, SYM_TAG | bool_n.0), false);
    assert!(
        nat_eq_bool.is_none(),
        "Nat and Bool must never equate in compute"
    );

    let poly_quot = run_eq_rec(
        &|m| {
            let qmk = SYM_TAG | quot_mk_n.0;
            let l1 = m.alloc(Cell::App(qmk, 0)).unwrap();
            let l2 = m.alloc(Cell::App(l1, 0)).unwrap();
            let lhs = m.alloc(Cell::App(l2, SYM_TAG | ph_n.0)).unwrap();
            let r1 = m.alloc(Cell::App(qmk, 0)).unwrap();
            let r2 = m.alloc(Cell::App(r1, 0)).unwrap();
            let rhs = m.alloc(Cell::App(r2, SYM_TAG | ph_n.0)).unwrap();
            (lhs, rhs)
        },
        false,
    );
    assert!(
        poly_quot.is_none(),
        "Quot.mk with universe-polymorphic SYM_TAG must never K-reduce"
    );
}

#[test]
fn deep_translation_preserves_app_order_sharing_and_probe_limit() {
    let arena = GlobalArena::new();
    let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&arena);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut c = Check::new(&view, prim.clone(), &nats);
    let f = c.v(Val::Small(17));
    let x = c.v(Val::Small(3));
    let mut root = x;
    for _ in 0..4096 {
        root = c.apps(f, &[x, root]);
    }
    let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);
    assert!(m.translate_val(&c, root, None).is_none());
    assert!(!m.s.val_memo.contains_key(&root));
    let mut t = m.translate_bounded(&c, root, None, 8192).unwrap();
    let cells = m.s.cells.len();
    assert_eq!(m.translate_bounded(&c, root, None, 8192), Some(t));
    assert_eq!(cells, m.s.cells.len());
    for _ in 0..4096 {
        let Cell::App(left, tail) = m.s.cells[t as usize] else {
            panic!()
        };
        let Cell::App(head, arg) = m.s.cells[left as usize] else {
            panic!()
        };
        assert_eq!((head, arg), (NUM_TAG | 17, NUM_TAG | 3));
        t = tail;
    }
    assert_eq!(t, NUM_TAG | 3);
}

#[test]
fn translate_nested_closures_keeps_padding_and_environment_order() {
    let arena = GlobalArena::new();
    let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&arena);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut c = Check::new(&view, prim.clone(), &nats);
    let x = c.v(Val::Small(9));
    let env = c.push(0, x);
    let inner = c.v(Val::Lam(1, crate::Scope(0, env)));
    let padded = c.push(env, 1);
    let outer = c.push(padded, inner);
    let root = c.v(Val::Lam(1, crate::Scope(0, outer)));
    let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);
    let t = m.translate_val(&c, root, None).unwrap();
    let Cell::Lam(_, a) = m.s.cells[t as usize] else {
        panic!()
    };
    let Cell::Slot(child, b) = m.s.cells[a as usize] else {
        panic!()
    };
    let Cell::Slot(0, d) = m.s.cells[b as usize] else {
        panic!()
    };
    let Cell::Lam(_, e) = m.s.cells[child as usize] else {
        panic!()
    };
    for i in [d, e] {
        assert!(matches!(m.s.cells[i as usize], Cell::Slot(v, 0) if v == NUM_TAG | 9));
    }
}

#[test]
fn same_endpoint_handles_deep_nested_quot_without_stack_overflow() {
    let fx = build_k_compute_arena();
    let a = fx.arena;
    let quot_mk_n = fx.quot_mk;
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(
        &view,
        &prim,
        &nats,
        view.decls.len() as u32,
        &mut scratch,
        false,
    );
    let mut lhs = m.num(1).unwrap();
    let mut rhs = m.num(1).unwrap();
    for _ in 0..6000 {
        lhs = m.alloc(Cell::Quot(quot_mk_n.0, lhs)).unwrap();
        rhs = m.alloc(Cell::Quot(quot_mk_n.0, rhs)).unwrap();
    }
    assert!(
        !m.same_endpoint(lhs, rhs),
        "exceeding MAX_PAIRS must cleanly return false without overflowing OS stack"
    );
}

#[test]
fn captured_cache_num_and_data0_probes_trigger_cooldown() {
    let mut a = GlobalArena::new();
    let b0 = a.intern_bvar(0);
    let e = a.intern_app(b0, b0);
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);

    for i in 0..CAP_PROBE_WINDOW {
        let num_t = m.num(u64::from(i)).unwrap();
        let env = m.alloc(Cell::Slot(num_t, 0)).unwrap();
        let _ = m.make_thunk::<false>(e.0, env).unwrap();
    }
    assert_eq!(
        m.cap_cooldown, CAP_INITIAL_BACKOFF,
        "non-cacheable NUM_TAG single-var thunks must count toward probe window and enter cooldown"
    );
}

#[test]
fn inline_data1_data2_quot_survive_gc_project_rec_and_disjoint() {
    let fx = build_k_compute_arena();
    let a = fx.arena;
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(
        &view,
        &prim,
        &nats,
        view.decls.len() as u32,
        &mut scratch,
        false,
    );

    let n1 = m.num(11).unwrap();
    let n2 = m.num(22).unwrap();
    let d2 = m.alloc(Cell::Data2(fx.fin_mk.0, n1, n2)).unwrap();
    let q = m.alloc(Cell::Quot(fx.quot_mk.0, d2)).unwrap();
    assert_eq!(m.project_data_field(d2, 0), Some(n1));
    assert_eq!(m.project_data_field(d2, 1), Some(n2));
    assert_eq!(m.project_data_field(d2, 2), None);
    assert!(
        m.s.packed.is_empty(),
        "Data2 and Quot must not allocate in packed"
    );

    // Run GC with `q` as sole root and verify fields are evacuated accurately.
    let Control::Atom(q_gc) = m.gc(Control::Atom(q)).unwrap() else {
        panic!("expected Atom after GC");
    };
    let Cell::Quot(qn, d2_gc) = m.s.cells[q_gc as usize] else {
        panic!("expected Cell::Quot after GC");
    };
    assert_eq!(qn, fx.quot_mk.0);
    assert_eq!(m.project_data_field(d2_gc, 0), Some(n1));
    assert_eq!(m.project_data_field(d2_gc, 1), Some(n2));

    // Quot.mk must NEVER be treated as disjoint by `disjoint()` (quotient soundness).
    let q_a = m.alloc(Cell::Quot(fx.quot_mk.0, n1)).unwrap();
    let q_b = m.alloc(Cell::Quot(fx.quot_mk.0, n2)).unwrap();
    assert_eq!(
        m.disjoint(q_a, q_b, 64),
        DisjointStatus::Unknown,
        "Cell::Quot must never claim disjointness"
    );
}

#[test]
fn resolve_binary_does_not_poison_after_many_non_def_heads() {
    let fx = build_k_compute_arena();
    let mut a = fx.arena;
    let nat_e = a.intern_const(fx.nat, &[]);
    let add_e = a.intern_const(fx.nat_add, &[]);
    // Build a simple `Def` wrapper `myAdd := fun x y => Nat.add x y` and 600 non-Def
    // `App(Fin.mk, k)` heads that would previously poison the 512-entry HashMap.
    let my_add_n = a.intern_name_str(crate::types::NameId::ANONYMOUS, "myAdd");
    let b1 = a.intern_bvar(1);
    let b0 = a.intern_bvar(0);
    let body_app1 = a.intern_app(add_e, b1);
    let body_app2 = a.intern_app(body_app1, b0);
    let lam_y = a.intern_lam(
        crate::types::NameId::ANONYMOUS,
        nat_e,
        body_app2,
        crate::types::BinderInfo::Default,
    );
    let lam_x = a.intern_lam(
        crate::types::NameId::ANONYMOUS,
        nat_e,
        lam_y,
        crate::types::BinderInfo::Default,
    );
    let ty1 = a.intern_forall(
        crate::types::NameId::ANONYMOUS,
        nat_e,
        nat_e,
        crate::types::BinderInfo::Default,
    );
    let ty2 = a.intern_forall(
        crate::types::NameId::ANONYMOUS,
        nat_e,
        ty1,
        crate::types::BinderInfo::Default,
    );
    a.push_decl(crate::types::Decl::Definition {
        name: my_add_n,
        level_params: Box::new([]),
        ty: ty2,
        val: lam_x,
        hints: crate::types::ReducibilityHints::Regular(1),
        safety: crate::types::DefinitionSafety::Safe,
        all: Box::new([my_add_n]),
    });
    let fin_mk_e = a.intern_const(fx.fin_mk, &[]);
    let mut dummy_heads = Vec::new();
    for k in 0..600u64 {
        let lit = a.intern_nat_u64(k);
        dummy_heads.push(a.intern_app(fin_mk_e, lit));
    }
    let my_add_e = a.intern_const(my_add_n, &[]);
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(
        &view,
        &prim,
        &nats,
        view.decls.len() as u32,
        &mut scratch,
        false,
    );

    for &h in &dummy_heads {
        assert_eq!(m.lookup_binary(h.0), None);
    }
    assert_eq!(
        m.lookup_binary(my_add_e.0),
        Some(NatOp::Add),
        "600+ non-Def heads must not poison resolve_binary for subsequent Def wrappers"
    );
    // Re-probing all 600 non-Def heads must also not evict the positive `myAdd` entry.
    for &h in &dummy_heads {
        assert_eq!(m.lookup_binary(h.0), None);
    }
    let slot = (my_add_e.0.wrapping_mul(0x9e37_79b1) >> 22) as usize;
    assert_eq!(
        decode_binop_tag(m.s.prims.binary_ops[slot].2),
        Some(Some(NatOp::Add)),
        "negative entries must never evict a positive NatOp slot"
    );
}

#[test]
fn primitives_nat_op_bloom_inline_and_overflow() {
    let fx = build_k_compute_arena();
    let a = fx.arena;
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let mut prim = Primitives::new(&view);
    assert_eq!(prim.nat_op(fx.nat_add.0), Some(NatOp::Add));
    assert_eq!(prim.nat_op(fx.fin_mk.0), None);

    prim.clear_ops();
    assert_eq!(prim.nat_op(fx.nat_add.0), None);
    for i in 1..=20u32 {
        prim.insert_op(100 + i, if i % 2 == 0 { NatOp::Mul } else { NatOp::Add });
    }
    for i in 1..=20u32 {
        assert_eq!(
            prim.nat_op(100 + i),
            Some(if i % 2 == 0 { NatOp::Mul } else { NatOp::Add })
        );
    }
    assert_eq!(prim.nat_op(99), None);
    assert_eq!(prim.nat_op(121), None);
}

#[test]
fn reduce_rec_simple_minor_fast_path_handles_data2_and_over_application() {
    let fx = build_k_compute_arena();
    let mut a = fx.arena;
    // Build `Pair : Type -> Type -> Type` with 2-field ctor `Pair.mk` and recursor `Pair.rec`
    // whose single rule is `simple_minor`: `λ α β motive minor f0 f1 => minor f0 f1`.
    let l1 = a.intern_level(crate::types::LevelNode::Succ(crate::types::LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);
    let b4 = a.intern_bvar(4);
    let pair_n = a.intern_name_str(crate::types::NameId::ANONYMOUS, "Pair");
    let pair_mk_n = a.intern_name_str(pair_n, "mk");
    let pair_rec_n = a.intern_name_str(pair_n, "rec");
    let pair_ty_inner = a.intern_forall(
        crate::types::NameId::ANONYMOUS,
        type0,
        type0,
        crate::types::BinderInfo::Default,
    );
    let pair_ty = a.intern_forall(
        crate::types::NameId::ANONYMOUS,
        type0,
        pair_ty_inner,
        crate::types::BinderInfo::Default,
    );
    let pair_e = a.intern_const(pair_n, &[]);
    let pair_a = a.intern_app(pair_e, b3);
    let pair_ab = a.intern_app(pair_a, b2);
    let mk_ty_3 = a.intern_forall(
        crate::types::NameId::ANONYMOUS,
        b1,
        pair_ab,
        crate::types::BinderInfo::Default,
    );
    let mk_ty_2 = a.intern_forall(
        crate::types::NameId::ANONYMOUS,
        b1,
        mk_ty_3,
        crate::types::BinderInfo::Default,
    );
    let mk_ty_1 = a.intern_forall(
        crate::types::NameId::ANONYMOUS,
        type0,
        mk_ty_2,
        crate::types::BinderInfo::Default,
    );
    let mk_ty = a.intern_forall(
        crate::types::NameId::ANONYMOUS,
        type0,
        mk_ty_1,
        crate::types::BinderInfo::Default,
    );
    // `rhs = λ α β motive minor f0 f1 => minor f0 f1` (4 prefix lams + 2 field lams -> bvar(2) bvar(1) bvar(0))
    let rhs_app1 = a.intern_app(b2, b1);
    let mut rhs = a.intern_app(rhs_app1, b0);
    for _ in 0..6 {
        rhs = a.intern_lam(
            crate::types::NameId::ANONYMOUS,
            type0,
            rhs,
            crate::types::BinderInfo::Default,
        );
    }
    let _ = b4;
    a.push_inductive_block(
        vec![crate::types::InductiveInfo {
            name: pair_n,
            level_params: Box::new([]),
            ty: pair_ty,
            num_params: 2,
            num_indices: 0,
            all: Box::new([pair_n]),
            ctors: Box::new([pair_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![crate::types::ConstructorInfo {
            name: pair_mk_n,
            level_params: Box::new([]),
            ty: mk_ty,
            indep_ind: pair_n,
            cidx: 0,
            num_params: 2,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![crate::types::RecursorInfo {
            name: pair_rec_n,
            level_params: Box::new([]),
            ty: type0,
            all: Box::new([pair_n]),
            num_params: 2,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([crate::types::RecursorRule {
                ctor: pair_mk_n,
                nfields: 2,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(
        &view,
        &prim,
        &nats,
        view.decls.len() as u32,
        &mut scratch,
        false,
    );

    // Verify `simple_minor` was detected (`m = 3` for `minor` after α, β, motive).
    let rec_ix = view.by_name[pair_rec_n.0 as usize];
    let DeclKind::Rec(ri) = view.decls[rec_ix as usize].kind else {
        panic!("expected Rec");
    };
    assert_eq!(view.recs[ri as usize].rules[0].simple_minor, 3);

    // Evaluate `Pair.rec Nat Nat _ Nat.add (Pair.mk Nat Nat 17 25)` -> `42` without touching `packed`.
    let nat_sym = SYM_TAG | fx.nat.0;
    let n17 = m.num(17).unwrap();
    let n25 = m.num(25).unwrap();
    let mut major = m.alloc(Cell::App(SYM_TAG | pair_mk_n.0, nat_sym)).unwrap();
    major = m.alloc(Cell::App(major, nat_sym)).unwrap();
    major = m.alloc(Cell::App(major, n17)).unwrap();
    major = m.alloc(Cell::App(major, n25)).unwrap();

    let mut app = m.alloc(Cell::App(SYM_TAG | pair_rec_n.0, nat_sym)).unwrap();
    app = m.alloc(Cell::App(app, nat_sym)).unwrap();
    app = m.alloc(Cell::App(app, 0)).unwrap();
    app = m.alloc(Cell::App(app, SYM_TAG | fx.nat_add.0)).unwrap();
    app = m.alloc(Cell::App(app, major)).unwrap();

    let res = m
        .drive::<false>(Control::Atom(app))
        .and_then(|v| m.extract_scalar(v));
    assert!(matches!(res, Some(Scalar::Small(42))));
    assert!(
        m.s.packed.is_empty(),
        "Pair.mk (2 fields) + Pair.rec simple_minor must allocate zero packed slots"
    );
}

#[test]
fn captured_single_var_cache_shares_thunk_and_weakly_retains_across_gc() {
    let mut a = GlobalArena::new();
    let l1 = a.intern_level(crate::types::LevelNode::Succ(crate::types::LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let b0 = a.intern_bvar(0);
    // Single-free-var expression `e = App(b0, b0)` (`uses == 1`, no `OPEN_LEVELS`).
    let e = a.intern_app(b0, b0);
    let lam_id = a.intern_lam(
        crate::types::NameId::ANONYMOUS,
        type0,
        b0,
        crate::types::BinderInfo::Default,
    );
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);

    let live_key = m.alloc(Cell::Lam(lam_id.0, 0)).unwrap();
    let dead_key = m.alloc(Cell::Lam(lam_id.0, 0)).unwrap();
    let env_live_1 = m.alloc(Cell::Slot(live_key, 0)).unwrap();
    let env_live_2 = m.alloc(Cell::Slot(live_key, 0)).unwrap();
    let env_dead = m.alloc(Cell::Slot(dead_key, 0)).unwrap();

    let t1 = m.make_thunk::<false>(e.0, env_live_1).unwrap();
    let t2 = m.make_thunk::<false>(e.0, env_live_2).unwrap();
    assert_eq!(
        t1, t2,
        "single-free-var make_thunk must reuse cached thunk for identical WHNF heap key"
    );
    let t_dead = m.make_thunk::<false>(e.0, env_dead).unwrap();
    assert_ne!(t_dead, t1);
    assert_eq!(m.s.captured.len(), 2);

    // Run copying GC keeping only `live_key` rooted: `live_key` entry survives and is
    // relocated, while `dead_key` entry is weakly evicted.
    let Control::Atom(new_live_key) = m.gc(Control::Atom(live_key)).unwrap() else {
        panic!("expected Atom after GC");
    };
    assert_eq!(
        m.s.captured.len(),
        1,
        "dead captured key must be weakly evicted on GC"
    );
    let env_after_gc = m.alloc(Cell::Slot(new_live_key, 0)).unwrap();
    let t3 = m.make_thunk::<false>(e.0, env_after_gc).unwrap();
    assert_eq!(
        m.s.captured.get(&(e.0, new_live_key)).copied(),
        Some(t3),
        "live captured key must remain cached and relocated after GC"
    );
}

#[test]
fn captured_cache_adaptive_gate_disables_on_low_hit_and_reprobes() {
    let mut a = GlobalArena::new();
    let l1 = a.intern_level(crate::types::LevelNode::Succ(crate::types::LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let b0 = a.intern_bvar(0);
    let e = a.intern_app(b0, b0);
    let lam_id = a.intern_lam(
        crate::types::NameId::ANONYMOUS,
        type0,
        b0,
        crate::types::BinderInfo::Default,
    );
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);

    // Feed `CAP_PROBE_WINDOW` distinct keys (0% hit rate) -> cache must auto-clear and enter cooldown.
    for _ in 0..CAP_PROBE_WINDOW {
        let k = m.alloc(Cell::Lam(lam_id.0, 0)).unwrap();
        let env = m.alloc(Cell::Slot(k, 0)).unwrap();
        let _ = m.make_thunk::<false>(e.0, env).unwrap();
    }
    assert!(
        m.s.captured.is_empty(),
        "adaptive gate must clear captured table after 0%-hit window"
    );
    assert_eq!(m.cap_cooldown, CAP_INITIAL_BACKOFF);

    // While in cooldown, repeated keys must bypass captured table completely.
    let hot_key = m.alloc(Cell::Lam(lam_id.0, 0)).unwrap();
    let hot_env = m.alloc(Cell::Slot(hot_key, 0)).unwrap();
    let _ = m.make_thunk::<false>(e.0, hot_env).unwrap();
    assert!(m.s.captured.is_empty());
    assert_eq!(m.cap_cooldown, CAP_INITIAL_BACKOFF - 1);

    // Expire cooldown and verify re-probing resumes caching and resets backoff on high hits.
    m.cap_cooldown = 0;
    let t1 = m.make_thunk::<false>(e.0, hot_env).unwrap();
    let t2 = m.make_thunk::<false>(e.0, hot_env).unwrap();
    assert_eq!(t1, t2, "re-probe after cooldown must resume thunk sharing");
    for _ in 2..CAP_REPROBE_WINDOW {
        let t = m.make_thunk::<false>(e.0, hot_env).unwrap();
        assert_eq!(t, t1);
    }
    assert_eq!(m.cap_cooldown, 0);
    assert_eq!(m.cap_backoff, CAP_INITIAL_BACKOFF);
}

#[test]
fn wave2_compiled_template_tco_switch_rec_gc_and_limit_isolation() {
    use crate::types::{
        BinderInfo, Decl, DefinitionSafety, LevelId, LevelNode, NameId, ReducibilityHints,
    };

    assert!(std::mem::size_of::<TemplateOp>() <= 16);

    let fx = build_k_compute_arena();
    let mut a = fx.arena;
    let nat_rec_n = a.intern_name_str(fx.nat, "rec");
    let nat_succ_n = a.intern_name_str(fx.nat, "succ");
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nat_c = a.intern_const(fx.nat, &[]);
    let nat_add = a.intern_const(fx.nat_add, &[]);
    let nat_rec = a.intern_const(nat_rec_n, &[l1]);
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);
    let anon = NameId::ANONYMOUS;
    let bi = BinderInfo::Default;

    // Nat.casesOn := λ motive t z s => Nat.rec motive z (λ n _ih => s n) t
    let cases_n = a.intern_name_str(fx.nat, "casesOn");
    let s_app_n = a.intern_app(b2, b1);
    let ih_lam = a.intern_lam(anon, nat_c, s_app_n, bi);
    let succ_lam = a.intern_lam(anon, nat_c, ih_lam, bi);
    let rec1 = a.intern_app(nat_rec, b3);
    let rec2 = a.intern_app(rec1, b1);
    let rec3 = a.intern_app(rec2, succ_lam);
    let rec4 = a.intern_app(rec3, b2);
    let c3 = a.intern_lam(anon, type0, rec4, bi);
    let c2 = a.intern_lam(anon, nat_c, c3, bi);
    let c1 = a.intern_lam(anon, nat_c, c2, bi);
    let cases_rhs = a.intern_lam(anon, type0, c1, bi);
    a.push_decl(Decl::Definition {
        name: cases_n,
        level_params: Box::new([]),
        ty: type0,
        val: cases_rhs,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([cases_n]),
    });

    // sum_tco := λ n acc => Nat.casesOn (λ _ => Nat) n acc (λ k => sum_tco k (Nat.add acc k))
    let sum_n = a.intern_name_str(anon, "sum_tco");
    let sum_c = a.intern_const(sum_n, &[]);
    let cases_c = a.intern_const(cases_n, &[]);
    let motive = a.intern_lam(anon, nat_c, nat_c, bi);
    // Inside `λ k => sum_tco k (Nat.add acc k)`: b0 = k, b1 = acc, b2 = n
    let add_acc = a.intern_app(nat_add, b1);
    let add_acc_k = a.intern_app(add_acc, b0);
    let sum_k = a.intern_app(sum_c, b0);
    let rec_call = a.intern_app(sum_k, add_acc_k);
    let succ_arm = a.intern_lam(anon, nat_c, rec_call, bi);
    let body1 = a.intern_app(cases_c, motive);
    let body2 = a.intern_app(body1, b1);
    let body3 = a.intern_app(body2, b0);
    let body = a.intern_app(body3, succ_arm);
    let sum_inner = a.intern_lam(anon, nat_c, body, bi);
    let sum_rhs = a.intern_lam(anon, nat_c, sum_inner, bi);
    a.push_decl(Decl::Definition {
        name: sum_n,
        level_params: Box::new([]),
        ty: type0,
        val: sum_rhs,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([sum_n]),
    });

    // thunk_100 := Nat.add 50 50 (non-WHNF major to exercise `Need::TemplateSwitch` slow path!)
    let thunk_n = a.intern_name_str(anon, "thunk_100");
    let lit50 = a.intern_nat_u64(50);
    let add50 = a.intern_app(nat_add, lit50);
    let thunk_rhs = a.intern_app(add50, lit50);
    a.push_decl(Decl::Definition {
        name: thunk_n,
        level_params: Box::new([]),
        ty: nat_c,
        val: thunk_rhs,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([thunk_n]),
    });
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let full_limit = view.decls.len() as u32;

    // Verify `Nat.rec` 1-rec-field detection (`rec_field == 0` on `Nat.succ`).
    let rec_ix = view.by_name[nat_rec_n.0 as usize];
    let DeclKind::Rec(ri) = view.decls[rec_ix as usize].kind else {
        panic!("expected Nat.rec");
    };
    let succ_rule = view.recs[ri as usize]
        .rules
        .iter()
        .find(|r| r.ctor == nat_succ_n.0)
        .unwrap();
    assert_eq!(succ_rule.simple_minor, 2);
    assert_eq!(succ_rule.rec_field, 0);

    // 1. Run `sum_tco 2000 0` -> `2000 * 1999 / 2 = 1_999_000` with forced tiny GC threshold
    //    so `'tco` exercises GC yield + resume AND inline `Nat.casesOn` -> `SwitchRec`!
    {
        let mut m = Machine::new(&view, &prim, &nats, full_limit, &mut scratch, false);
        m.threshold = 512;
        let n2000 = m.num(2000).unwrap();
        let zero = m.num(0).unwrap();
        let app1 = m.alloc(Cell::App(SYM_TAG | sum_n.0, n2000)).unwrap();
        let app2 = m.alloc(Cell::App(app1, zero)).unwrap();
        let res = m
            .drive::<false>(Control::Atom(app2))
            .and_then(|v| m.extract_scalar(v));
        assert!(
            matches!(res, Some(Scalar::Small(1_999_000))),
            "sum_tco 2000 0 must equal 1_999_000"
        );
        assert!(
            m.s.templates
                .as_ref()
                .is_some_and(|t| matches!(t.lookup(sum_n.0), TemplateLookup::Compiled(_))),
            "sum_tco must compile into TemplateStore"
        );
        assert!(
            m.s.templates
                .as_ref()
                .is_some_and(|t| !t.switches.is_empty()),
            "Nat.casesOn wrapper inside sum_tco must inline into SwitchRec"
        );
    }

    // 2. Non-WHNF major (`thunk_100` = `Nat.add 50 50` = `100`): exercises `Need::TemplateSwitch`.
    {
        let mut m = Machine::new(&view, &prim, &nats, full_limit, &mut scratch, false);
        let zero = m.num(0).unwrap();
        let app1 = m
            .alloc(Cell::App(SYM_TAG | sum_n.0, SYM_TAG | thunk_n.0))
            .unwrap();
        let app2 = m.alloc(Cell::App(app1, zero)).unwrap();
        let res = m
            .drive::<false>(Control::Atom(app2))
            .and_then(|v| m.extract_scalar(v));
        assert!(
            matches!(res, Some(Scalar::Small(4_950))),
            "sum_tco thunk_100 0 must equal 4950 via Need::TemplateSwitch resume"
        );
    }

    // 3. Visibility isolation: running at `limit == sum_ix` MUST refuse to run `sum_tco`.
    {
        let sum_ix = view.by_name[sum_n.0 as usize];
        let mut m = Machine::new(&view, &prim, &nats, sum_ix, &mut scratch, false);
        let n5 = m.num(5).unwrap();
        let zero = m.num(0).unwrap();
        let app1 = m.alloc(Cell::App(SYM_TAG | sum_n.0, n5)).unwrap();
        let app2 = m.alloc(Cell::App(app1, zero)).unwrap();
        assert!(
            m.drive::<false>(Control::Atom(app2)).is_none(),
            "compiled template must respect self.limit visibility"
        );
    }

    // 4. `clear_for_new_program()` must wipe all compiled templates cleanly.
    scratch.clear_for_new_program();
    assert!(
        scratch
            .templates
            .as_ref()
            .is_some_and(|t| t.defs.is_empty() && t.by_name.is_empty()),
        "clear_for_new_program must clear compiled templates"
    );
}

#[test]
fn body_sharing_two_gen_promotion_retain_flat_gc_and_open_levels_exclusion() {
    use crate::types::{BinderInfo, LevelId, LevelNode, NameId};
    let mut a = GlobalArena::new();
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(nu));
    let sort_u = a.intern_sort(lu);
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    // 2-free-var closed-level expression `e = App(b1, b0)`.
    let e_closed = a.intern_app(b1, b0);
    // 1-free-var open-level expression `e_open = App(b0, Sort u)`.
    let e_open = a.intern_app(b0, sort_u);
    let lam_id = a.intern_lam(NameId::ANONYMOUS, type0, b0, BinderInfo::Default);
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(&view, &prim, &nats, 0, &mut scratch, false);

    // Even while `cap_cooldown > 0`, `make_let_thunk` still shares via `BodySharing`.
    m.cap_cooldown = 10_000;
    let live_obj = m.alloc(Cell::Lam(lam_id.0, 0)).unwrap();
    let dead_obj = m.alloc(Cell::Lam(lam_id.0, 0)).unwrap();
    let num_idx = NUM_TAG | 7;

    let e1_tail = m.alloc(Cell::Slot(live_obj, 0)).unwrap();
    let env1 = m.alloc(Cell::Slot(num_idx, e1_tail)).unwrap();
    let e2_tail = m.alloc(Cell::Slot(live_obj, 0)).unwrap();
    let env2 = m.alloc(Cell::Slot(num_idx, e2_tail)).unwrap();
    let e_dead_tail = m.alloc(Cell::Slot(dead_obj, 0)).unwrap();
    let env_dead = m.alloc(Cell::Slot(num_idx, e_dead_tail)).unwrap();

    // First call inserts into `share_young`; second hits and promotes to `share_aged`.
    let t1 = m.make_let_thunk(e_closed.0, env1).unwrap();
    assert_eq!(m.s.share_young.len(), 1);
    assert_eq!(m.s.share_aged.len(), 0);
    let t2 = m.make_let_thunk(e_closed.0, env2).unwrap();
    assert_eq!(t1, t2);
    assert_eq!(m.s.share_aged.len(), 1);

    // Simulate forcing `t1` to a flat WHNF (`NUM_TAG | 42`) so GC `retain_flat` keeps it.
    m.s.cells[t1 as usize] = Cell::Alias(NUM_TAG | 42);
    // Dead-key entry must be weakly evicted across GC.
    let t_dead = m.make_let_thunk(e_closed.0, env_dead).unwrap();
    m.s.cells[t_dead as usize] = Cell::Alias(NUM_TAG | 99);
    assert_eq!(m.s.share_young.len(), 2);

    // Open-level expressions must NEVER enter `BodySharing`.
    let env_open = m.alloc(Cell::Slot(live_obj, 0)).unwrap();
    let o1 = m.make_let_thunk(e_open.0, env_open).unwrap();
    let o2 = m.make_let_thunk(e_open.0, env_open).unwrap();
    assert_ne!(o1, o2, "BodySharing must exclude OPEN_LEVELS expressions");

    let Control::Atom(new_live) = m.gc(Control::Atom(live_obj)).unwrap() else {
        panic!("expected Atom after GC");
    };
    assert_eq!(m.s.share_aged.len(), 1, "live aged entry must survive GC");
    assert_eq!(
        m.s.share_young.len(),
        1,
        "dead young entry must be evicted while live flat entry survives"
    );
    let e3_tail = m.alloc(Cell::Slot(new_live, 0)).unwrap();
    let env3 = m.alloc(Cell::Slot(num_idx, e3_tail)).unwrap();
    let t3 = m.make_let_thunk(e_closed.0, env3).unwrap();
    assert_eq!(
        t3,
        NUM_TAG | 42,
        "promoted aged entry must return relocated flat value after GC"
    );
}

#[test]
fn answers_memo_monomorphic_ready_index_fin_and_gc_relocation() {
    use crate::types::{BinderInfo, Decl, DefinitionSafety, NameId, ReducibilityHints};
    let mut fx = build_k_compute_arena();
    let a = &mut fx.arena;
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let nat_c = a.intern_const(fx.nat, &[]);
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let fin_n = a.intern_const(fx.fin, &[]);
    let n10 = a.intern_nat_u64(10);
    let fin_10 = a.intern_app(fin_n, n10);
    // `def addFin (x : Fin 10) (y : Nat) : Nat := Nat.add x.0 y`
    let f_name = a.intern_name_str(NameId::ANONYMOUS, "addFin");
    let nat_to_nat = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let f_ty = a.intern_forall(nx, fin_10, nat_to_nat, BinderInfo::Default);
    let x_val = a.intern_proj(fx.fin, 0, b1);
    let add_c = a.intern_const(fx.nat_add, &[]);
    let add_x = a.intern_app(add_c, x_val);
    let add_xy = a.intern_app(add_x, b0);
    let lam_y = a.intern_lam(nx, nat_c, add_xy, BinderInfo::Default);
    let f_val = a.intern_lam(nx, fin_10, lam_y, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: f_name,
        level_params: Box::new([]),
        ty: f_ty,
        val: f_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([f_name]),
    });
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&fx.arena);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(
        &view,
        &prim,
        &nats,
        view.decls.len() as u32,
        &mut scratch,
        false,
    );
    assert!(m.fin_canonical, "canonical Fin must be detected");
    m.memo_warmup_fuel = u64::MAX;

    // Call 1: `addFin (Fin.mk 3 0) 4` -> misses, records answer `7`.
    let fin3_a = m.alloc(Cell::Data2(fx.fin_mk.0, NUM_TAG | 3, 0)).unwrap();
    let app1 = m.alloc(Cell::App(SYM_TAG | f_name.0, fin3_a)).unwrap();
    let app1 = m.alloc(Cell::App(app1, NUM_TAG | 4)).unwrap();
    let r1 = m.drive::<false>(Control::Atom(app1)).unwrap();
    assert_eq!(m.as_u64(r1), Some(7));
    assert_eq!(m.s.answers.len(), 1);
    let slot = (f_name.0.wrapping_mul(0x9e37_79b1) >> 24) as usize;
    assert_eq!(m.s.ans_fn_stats[slot].hits, 0);

    // Call 2: distinct `Fin.mk 3 <non-zero proof>` cell must HIT cached answer `7`!
    let dummy_pf = m.alloc(Cell::Data1(fx.intro.0, 0)).unwrap();
    let fin3_b = m
        .alloc(Cell::Data2(fx.fin_mk.0, NUM_TAG | 3, dummy_pf))
        .unwrap();
    let app2 = m.alloc(Cell::App(SYM_TAG | f_name.0, fin3_b)).unwrap();
    let app2 = m.alloc(Cell::App(app2, NUM_TAG | 4)).unwrap();
    let r2 = m.drive::<false>(Control::Atom(app2)).unwrap();
    assert_eq!(m.as_u64(r2), Some(7));
    assert_eq!(
        m.s.ans_fn_stats[slot].hits, 1,
        "Fin.mk ready_index must hit Answers cache"
    );

    // GC preserves scalar-keyed answer and relocates cleanly.
    let Control::Atom(post_gc) = m.gc(Control::Atom(r2)).unwrap() else {
        panic!("expected Atom after GC");
    };
    assert_eq!(m.as_u64(post_gc), Some(7));
    assert_eq!(m.s.answers.len(), 1);
}

#[test]
fn masked_shift_and_bignat_slab_arithmetic_gc_survival() {
    let fx = build_k_compute_arena();
    let mut a = fx.arena;
    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(
        &view,
        &prim,
        &nats,
        view.decls.len() as u32,
        &mut scratch,
        false,
    );

    let big_a = (BigUint::from(0xdead_beef_cafe_babe_u64) << 192usize)
        | (BigUint::from(0x1234_5678_9abc_def0_u64) << 64usize)
        | BigUint::from(0x0fed_cba9_8765_4321_u64);
    let ta = m.bigint(big_a.clone()).unwrap();
    // Shift right by 37, then mask with `Ones(160)` -> constructs fused `Cell::MaskedShift`.
    let s37 = m.num(37).unwrap();
    let sh = m.eval_nat_op(NatOp::Shr, ta, s37).unwrap();
    let ones160 = m.alloc(Cell::Ones(160)).unwrap();
    let ms = m.eval_nat_op(NatOp::And, sh, ones160).unwrap();
    assert!(
        matches!(m.s.cells[ms as usize], Cell::MaskedShift(_, 37, 160)),
        "expected fused Cell::MaskedShift"
    );

    // Survive GC intact, then chain another `Shr 11` + `And 0xffff_ffff` without full copy.
    let Control::Atom(ms_gc) = m.gc(Control::Atom(ms)).unwrap() else {
        panic!("expected Atom after GC");
    };
    let s11 = m.num(11).unwrap();
    let ms2 = m.eval_nat_op(NatOp::Shr, ms_gc, s11).unwrap();
    let mask32 = m.num(0xffff_ffff).unwrap();
    let low32 = m.eval_nat_op(NatOp::And, ms2, mask32).unwrap();
    let expected_ms = (&big_a >> 37usize) & ((BigUint::one() << 160usize) - BigUint::one());
    let expected_low32 = ((&expected_ms >> 11usize) & BigUint::from(0xffff_ffff_u64))
        .to_u64()
        .unwrap();
    assert_eq!(m.as_u64(low32), Some(expected_low32));
    assert_eq!(m.nat_bit_len(ms_gc), Some(expected_ms.bits()));
    assert_eq!(m.materialize_bits(ms_gc), Some(expected_ms));

    // Direct `BigNatSlab` Shl + Add + nat_eq_opt parity.
    let ta2 = m.bigint(big_a.clone()).unwrap();
    let n70 = m.num(70).unwrap();
    let shl70 = m.eval_nat_op(NatOp::Shl, ta2, n70).unwrap();
    let expected_shl = &big_a << 70usize;
    let exp_t = m.bigint(expected_shl).unwrap();
    assert_eq!(m.nat_eq_opt(shl70, exp_t), Some(true));
}

#[test]
fn stdlib_verified_positive_ite_dite_list_and_nat_log2_and_redteam_342_rejections() {
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, LevelId,
        LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };

    fn mk_app(a: &mut GlobalArena, mut f: ExprId, args: &[ExprId]) -> ExprId {
        for &x in args {
            f = a.intern_app(f, x);
        }
        f
    }
    fn mk_lam(a: &mut GlobalArena, nx: NameId, doms: &[ExprId], mut body: ExprId) -> ExprId {
        for &d in doms.iter().rev() {
            body = a.intern_lam(nx, d, body, BinderInfo::Default);
        }
        body
    }
    fn mk_pi(a: &mut GlobalArena, nx: NameId, doms: &[ExprId], mut body: ExprId) -> ExprId {
        for &d in doms.iter().rev() {
            body = a.intern_forall(nx, d, body, BinderInfo::Default);
        }
        body
    }
    fn push_def(a: &mut GlobalArena, name: NameId, ty: ExprId, val: ExprId) {
        a.push_decl(Decl::Definition {
            name,
            level_params: Box::new([]),
            ty,
            val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([name]),
        });
    }

    let build_base = |reverse_list_cons: bool| {
        let mut fx = build_k_compute_arena();
        let a = &mut fx.arena;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let prop = a.intern_sort(l0);
        let type0 = a.intern_sort(l1);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(LevelNode::Param(nu));
        let sort_u = a.intern_sort(lu);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);
        let b5 = a.intern_bvar(5);
        let nat_c = a.intern_const(fx.nat, &[]);
        let bool_c = a.intern_const(fx.bool_ty, &[]);
        let nfalse = a.intern_name_str(fx.bool_ty, "false");
        let bfalse_c = a.intern_const(nfalse, &[]);
        let n0 = a.intern_nat_u64(0);

        let nat_ble = a.intern_name_str(fx.nat, "ble");
        let nat_div = a.intern_name_str(fx.nat, "div");
        let nat2_bool = mk_pi(a, nx, &[nat_c, nat_c], bool_c);
        let nat2_nat = mk_pi(a, nx, &[nat_c, nat_c], nat_c);
        let ble_v = mk_lam(a, nx, &[nat_c, nat_c], bfalse_c);
        let div_v = mk_lam(a, nx, &[nat_c, nat_c], n0);
        push_def(a, nat_ble, nat2_bool, ble_v);
        push_def(a, nat_div, nat2_nat, div_v);

        // Canonical 2-ctor `Decidable`
        let ndec = a.intern_name_str(NameId::ANONYMOUS, "Decidable");
        let ndec_f = a.intern_name_str(ndec, "isFalse");
        let ndec_t = a.intern_name_str(ndec, "isTrue");
        let ndec_rec = a.intern_name_str(ndec, "rec");
        let dec_c = a.intern_const(ndec, &[]);
        let dec_ty = mk_pi(a, nx, &[prop], type0);
        let dec_p = mk_app(a, dec_c, &[b1]);
        let dec_ctor_ty = mk_pi(a, nx, &[prop, b0], dec_p);
        let dec_f_app = mk_app(a, b2, &[b0]);
        let dec_rhs_f = mk_lam(a, nx, &[prop, type0, type0, type0, prop], dec_f_app);
        let dec_t_app = mk_app(a, b1, &[b0]);
        let dec_rhs_t = mk_lam(a, nx, &[prop, type0, type0, type0, prop], dec_t_app);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: ndec,
                level_params: Box::new([]),
                ty: dec_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([ndec]),
                ctors: Box::new([ndec_f, ndec_t]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: ndec_f,
                    level_params: Box::new([]),
                    ty: dec_ctor_ty,
                    indep_ind: ndec,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 1,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: ndec_t,
                    level_params: Box::new([]),
                    ty: dec_ctor_ty,
                    indep_ind: ndec,
                    cidx: 1,
                    num_params: 1,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: ndec_rec,
                level_params: Box::new([nu]),
                ty: sort_u,
                all: Box::new([ndec]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: ndec_f,
                        nfields: 1,
                        rhs: dec_rhs_f,
                    },
                    RecursorRule {
                        ctor: ndec_t,
                        nfields: 1,
                        rhs: dec_rhs_t,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        // Canonical `Option`
        let nopt = a.intern_name_str(NameId::ANONYMOUS, "Option");
        let nnone = a.intern_name_str(nopt, "none");
        let nsome = a.intern_name_str(nopt, "some");
        let nopt_rec = a.intern_name_str(nopt, "rec");
        let opt_c = a.intern_const(nopt, &[lu]);
        let opt_ty = mk_pi(a, nx, &[sort_u], sort_u);
        let opt_b0 = mk_app(a, opt_c, &[b0]);
        let none_ty = mk_pi(a, nx, &[sort_u], opt_b0);
        let opt_b1 = mk_app(a, opt_c, &[b1]);
        let some_ty = mk_pi(a, nx, &[sort_u, b0], opt_b1);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nopt,
                level_params: Box::new([nu]),
                ty: opt_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([nopt]),
                ctors: Box::new([nnone, nsome]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: nnone,
                    level_params: Box::new([nu]),
                    ty: none_ty,
                    indep_ind: nopt,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: nsome,
                    level_params: Box::new([nu]),
                    ty: some_ty,
                    indep_ind: nopt,
                    cidx: 1,
                    num_params: 1,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: nopt_rec,
                level_params: Box::new([nu]),
                ty: sort_u,
                all: Box::new([nopt]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: nnone,
                        nfields: 0,
                        rhs: type0,
                    },
                    RecursorRule {
                        ctor: nsome,
                        nfields: 1,
                        rhs: type0,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        // Canonical (or forged reversed-field) `List` + `List.rec`
        let nlist = a.intern_name_str(NameId::ANONYMOUS, "List");
        let nnil = a.intern_name_str(nlist, "nil");
        let ncons = a.intern_name_str(nlist, "cons");
        let nlist_rec = a.intern_name_str(nlist, "rec");
        let list_c = a.intern_const(nlist, &[lu]);
        let list_rec_c = a.intern_const(nlist_rec, &[lu]);
        let list_ty = mk_pi(a, nx, &[sort_u], sort_u);
        let list_b0 = mk_app(a, list_c, &[b0]);
        let nil_ty = mk_pi(a, nx, &[sort_u], list_b0);
        let list_b1 = mk_app(a, list_c, &[b1]);
        let list_b2 = mk_app(a, list_c, &[b2]);
        let cons_ty = if reverse_list_cons {
            mk_pi(a, nx, &[sort_u, list_b0, b1], list_b2)
        } else {
            mk_pi(a, nx, &[sort_u, b0, list_b1], list_b2)
        };
        let lrec_nil_rhs = mk_lam(a, nx, &[sort_u, type0, type0, type0], b1);
        let rec_call = mk_app(a, list_rec_c, &[b5, b4, b3, b2, b0]);
        let cons_body = mk_app(a, b2, &[b1, b0, rec_call]);
        let lrec_cons_rhs = mk_lam(
            a,
            nx,
            &[sort_u, type0, type0, type0, type0, type0],
            cons_body,
        );
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nlist,
                level_params: Box::new([nu]),
                ty: list_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([nlist]),
                ctors: Box::new([nnil, ncons]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: nnil,
                    level_params: Box::new([nu]),
                    ty: nil_ty,
                    indep_ind: nlist,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: ncons,
                    level_params: Box::new([nu]),
                    ty: cons_ty,
                    indep_ind: nlist,
                    cidx: 1,
                    num_params: 1,
                    num_fields: 2,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: nlist_rec,
                level_params: Box::new([nu]),
                ty: sort_u,
                all: Box::new([nlist]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: nnil,
                        nfields: 0,
                        rhs: lrec_nil_rhs,
                    },
                    RecursorRule {
                        ctor: ncons,
                        nfields: 2,
                        rhs: lrec_cons_rhs,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        (
            fx, ndec_rec, nlist, nnil, ncons, nlist_rec, nnone, nsome, nat_ble, nat_div,
        )
    };

    // 1. Positive tests: canonical `ite`, `dite`, `List.length`, `List.get?`, `Nat.log2`.
    {
        let (mut fx, ndec_rec, nlist, nnil, ncons, nlist_rec, nnone, nsome, nat_ble, nat_div) =
            build_base(false);
        let a = &mut fx.arena;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b6 = a.intern_bvar(6);
        let n0 = a.intern_nat_u64(0);
        let n1 = a.intern_nat_u64(1);
        let n2 = a.intern_nat_u64(2);
        let nat_c = a.intern_const(fx.nat, &[]);
        let nat_rec = a.intern_name_str(fx.nat, "rec");
        let nat_succ = a.intern_name_str(fx.nat, "succ");
        let bool_rec = a.intern_name_str(fx.bool_ty, "rec");
        let add_c = a.intern_const(fx.nat_add, &[]);
        let ble_c = a.intern_const(nat_ble, &[]);
        let div_c = a.intern_const(nat_div, &[]);
        let nrec_c = a.intern_const(nat_rec, &[]);
        let brec_c = a.intern_const(bool_rec, &[]);
        let succ_c = a.intern_const(nat_succ, &[]);
        let lrec_c = a.intern_const(nlist_rec, &[l0]);
        let drec_c = a.intern_const(ndec_rec, &[l0]);
        let none_c = a.intern_const(nnone, &[l0]);
        let some_c = a.intern_const(nsome, &[l0]);

        // Canonical `dite` & `ite`
        let ndite = a.intern_name_str(NameId::ANONYMOUS, "dite");
        let dite_body = mk_app(a, drec_c, &[b3, type0, b0, b1, b2]);
        let dite_val = mk_lam(a, nx, &[type0, type0, type0, type0, type0], dite_body);
        push_def(a, ndite, type0, dite_val);

        let nite = a.intern_name_str(NameId::ANONYMOUS, "ite");
        let lam_e = mk_lam(a, nx, &[type0], b1);
        let lam_t = mk_lam(a, nx, &[type0], b2);
        let ite_body = mk_app(a, drec_c, &[b3, type0, lam_e, lam_t, b2]);
        let ite_val = mk_lam(a, nx, &[type0, type0, type0, type0, type0], ite_body);
        push_def(a, nite, type0, ite_val);

        // Canonical `List.length`
        let nlen = a.intern_name_str(nlist, "length");
        let ih_p1 = mk_app(a, add_c, &[b0, n1]);
        let step_len = mk_lam(a, nx, &[type0, type0, nat_c], ih_p1);
        let len_body = mk_app(a, lrec_c, &[b1, type0, n0, step_len, b0]);
        let len_val = mk_lam(a, nx, &[type0, type0], len_body);
        push_def(a, nlen, type0, len_val);

        // Canonical `List.get?`
        let nget_opt = a.intern_name_str(nlist, "get?");
        let none_a = mk_app(a, none_c, &[b3]);
        let opt_nil_fn = mk_lam(a, nx, &[nat_c], none_a);
        let ih_p = mk_app(a, b3, &[b1]);
        let nat_step_opt = mk_lam(a, nx, &[nat_c, type0], ih_p);
        let some_h = mk_app(a, some_c, &[b6, b3]);
        let k_rec = mk_app(a, nrec_c, &[type0, some_h, nat_step_opt, b0]);
        let opt_cons_fn = mk_lam(a, nx, &[type0, type0, type0, nat_c], k_rec);
        let get_opt_body = mk_app(a, lrec_c, &[b2, type0, opt_nil_fn, opt_cons_fn, b1, b0]);
        let get_opt_val = mk_lam(a, nx, &[type0, type0, nat_c], get_opt_body);
        push_def(a, nget_opt, type0, get_opt_val);

        // Canonical `Nat.log2`
        let nlog2 = a.intern_name_str(fx.nat, "log2");
        let log2_zero = mk_lam(a, nx, &[nat_c], n0);
        let div_m2 = mk_app(a, div_c, &[b0, n2]);
        let ih_div = mk_app(a, b1, &[div_m2]);
        let succ_ih = mk_app(a, succ_c, &[ih_div]);
        let ble_2m = mk_app(a, ble_c, &[n2, b0]);
        let step_body = mk_app(a, brec_c, &[type0, n0, succ_ih, ble_2m]);
        let log2_step = mk_lam(a, nx, &[nat_c, type0, nat_c], step_body);
        let log2_body = mk_app(a, nrec_c, &[type0, log2_zero, log2_step, b0, b0]);
        let log2_val = mk_lam(a, nx, &[nat_c], log2_body);
        push_def(a, nlog2, type0, log2_val);

        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&fx.arena);
        // Synthetic stub `Nat.ble`/`Nat.div` bodies test `stdlib_probe`'s `Nat.log2` shape matching directly.
        let prim = Primitives::new_uncertified(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );

        assert_eq!(
            m.lookup_stdlib(nite.0, StdlibCandidate::Ite),
            Some(StdlibOp::IteTwoCtor)
        );
        assert_eq!(
            m.lookup_stdlib(ndite.0, StdlibCandidate::Dite),
            Some(StdlibOp::DiteTwoCtor)
        );
        assert_eq!(
            m.lookup_stdlib(nlen.0, StdlibCandidate::ListLength),
            Some(StdlibOp::ListLength)
        );
        assert_eq!(
            m.lookup_stdlib(nget_opt.0, StdlibCandidate::ListGetOpt),
            Some(StdlibOp::ListGetOpt)
        );
        assert_eq!(
            m.lookup_stdlib(nlog2.0, StdlibCandidate::NatLog2),
            Some(StdlibOp::NatLog2)
        );

        let mut list_t = DATA0_TAG | nnil.0;
        for v in (0u64..50).rev() {
            let nv = m.num(v * 3).unwrap();
            list_t = m.alloc(Cell::Data2(ncons.0, nv, list_t)).unwrap();
        }
        let app_len = m.alloc(Cell::App(SYM_TAG | nlen.0, 0)).unwrap();
        let app_len = m.alloc(Cell::App(app_len, list_t)).unwrap();
        let res_len = m.drive::<false>(Control::Atom(app_len)).unwrap();
        assert_eq!(m.as_u64(res_len), Some(50));

        let app_g = m.alloc(Cell::App(SYM_TAG | nget_opt.0, 0)).unwrap();
        let app_g = m.alloc(Cell::App(app_g, list_t)).unwrap();
        let app_g = m.alloc(Cell::App(app_g, NUM_TAG | 37)).unwrap();
        let res_g = m.drive::<false>(Control::Atom(app_g)).unwrap();
        let Cell::Data1(c_some, elem) = m.s.cells[m.deref(res_g) as usize] else {
            panic!("expected Option.some");
        };
        assert_eq!(c_some, nsome.0);
        assert_eq!(m.as_u64(elem), Some(37 * 3));

        let pow1000 = m.alloc(Cell::Power(1000)).unwrap();
        let app_log2 = m.alloc(Cell::App(SYM_TAG | nlog2.0, pow1000)).unwrap();
        let r_log2 = m.drive::<false>(Control::Atom(app_log2)).unwrap();
        assert_eq!(m.as_u64(r_log2), Some(1000));
        let app_log2_0 = m.alloc(Cell::App(SYM_TAG | nlog2.0, NUM_TAG)).unwrap();
        let r_log2_0 = m.drive::<false>(Control::Atom(app_log2_0)).unwrap();
        assert_eq!(m.as_u64(r_log2_0), Some(0));
        let app_log2_7 = m.alloc(Cell::App(SYM_TAG | nlog2.0, NUM_TAG | 7)).unwrap();
        let r_log2_7 = m.drive::<false>(Control::Atom(app_log2_7)).unwrap();
        assert_eq!(m.as_u64(r_log2_7), Some(2));
    }

    // 2. Redteam #342: reversed `List.cons` field order MUST reject `List.length`.
    {
        let (mut fx, _, nlist, _, _, nlist_rec, _, _, _, _) = build_base(true);
        let a = &mut fx.arena;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let n0 = a.intern_nat_u64(0);
        let n1 = a.intern_nat_u64(1);
        let nat_c = a.intern_const(fx.nat, &[]);
        let add_c = a.intern_const(fx.nat_add, &[]);
        let lrec_c = a.intern_const(nlist_rec, &[l0]);
        let nlen = a.intern_name_str(nlist, "length");
        let ih_p1 = mk_app(a, add_c, &[b0, n1]);
        let step_len = mk_lam(a, nx, &[type0, type0, nat_c], ih_p1);
        let len_body = mk_app(a, lrec_c, &[b1, type0, n0, step_len, b0]);
        let len_val = mk_lam(a, nx, &[type0, type0], len_body);
        push_def(a, nlen, type0, len_val);

        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&fx.arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );
        assert_eq!(
            m.lookup_stdlib(nlen.0, StdlibCandidate::ListLength),
            None,
            "#342: reversed List.cons field order must reject List.length shortcut"
        );
    }

    // 3. Redteam #342: swapped `dite`, sneaky outer-match `List.length`, backdoored `Nat.log2`, `Opaque List.get?`.
    {
        let (mut fx, ndec_rec, nlist, _, _, nlist_rec, _, _, nat_ble, nat_div) = build_base(false);
        let a = &mut fx.arena;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let n0 = a.intern_nat_u64(0);
        let n1 = a.intern_nat_u64(1);
        let n2 = a.intern_nat_u64(2);
        let n42 = a.intern_nat_u64(42);
        let n999 = a.intern_nat_u64(999);
        let n1m = a.intern_nat_u64(1_000_000);
        let nat_c = a.intern_const(fx.nat, &[]);
        let bool_c = a.intern_const(fx.bool_ty, &[]);
        let btrue_c = a.intern_const(fx.btrue, &[]);
        let nat_beq = a.intern_name_str(fx.nat, "beq");
        let beq_ty = mk_pi(a, nx, &[nat_c, nat_c], bool_c);
        let beq_val = mk_lam(a, nx, &[nat_c, nat_c], btrue_c);
        push_def(a, nat_beq, beq_ty, beq_val);

        let nat_rec = a.intern_name_str(fx.nat, "rec");
        let nat_succ = a.intern_name_str(fx.nat, "succ");
        let bool_rec = a.intern_name_str(fx.bool_ty, "rec");
        let nrec_c = a.intern_const(nat_rec, &[]);
        let brec_c = a.intern_const(bool_rec, &[]);
        let succ_c = a.intern_const(nat_succ, &[]);
        let beq_c = a.intern_const(nat_beq, &[]);
        let ble_c = a.intern_const(nat_ble, &[]);
        let div_c = a.intern_const(nat_div, &[]);
        let drec_c = a.intern_const(ndec_rec, &[l0]);
        let lrec_c = a.intern_const(nlist_rec, &[l0]);
        let add_c = a.intern_const(fx.nat_add, &[]);

        // 3a. Swapped `dite`
        let ndite = a.intern_name_str(NameId::ANONYMOUS, "dite");
        let bad_dite_body = mk_app(a, drec_c, &[b3, type0, b1, b0, b2]);
        let bad_dite = mk_lam(a, nx, &[type0, type0, type0, type0, type0], bad_dite_body);
        push_def(a, ndite, type0, bad_dite);

        // 3b. Sneaky `List.length` with outer `match` returning `0` on `[]`, inner `List.rec` returning `999` on `[]`
        let nlen = a.intern_name_str(nlist, "length");
        let ih_p1 = mk_app(a, add_c, &[b0, n1]);
        let step_len = mk_lam(a, nx, &[type0, type0, nat_c], ih_p1);
        let evil_inner = mk_app(a, lrec_c, &[b1, type0, n999, step_len, b0]);
        let outer_cons = mk_lam(a, nx, &[type0, type0, nat_c], evil_inner);
        let sneaky_body = mk_app(a, lrec_c, &[b1, type0, n0, outer_cons, b0]);
        let sneaky_len = mk_lam(a, nx, &[type0, type0], sneaky_body);
        push_def(a, nlen, type0, sneaky_len);

        // 3c. Backdoored `Nat.log2` (`if n == 1_000_000 then 42 else real_log2 n`)
        let nlog2 = a.intern_name_str(fx.nat, "log2");
        let log2_zero = mk_lam(a, nx, &[nat_c], n0);
        let div_m2 = mk_app(a, div_c, &[b0, n2]);
        let ih_div = mk_app(a, b1, &[div_m2]);
        let succ_ih = mk_app(a, succ_c, &[ih_div]);
        let ble_2m = mk_app(a, ble_c, &[n2, b0]);
        let step_body = mk_app(a, brec_c, &[type0, n0, succ_ih, ble_2m]);
        let log2_step = mk_lam(a, nx, &[nat_c, type0, nat_c], step_body);
        let real_call = mk_app(a, nrec_c, &[type0, log2_zero, log2_step, b0, b0]);
        let is_1m = mk_app(a, beq_c, &[b0, n1m]);
        let backdoor_body = mk_app(a, brec_c, &[type0, real_call, n42, is_1m]);
        let backdoor_log2 = mk_lam(a, nx, &[nat_c], backdoor_body);
        push_def(a, nlog2, type0, backdoor_log2);

        // 3d. Opaque `List.get?`
        let nget_opt = a.intern_name_str(nlist, "get?");
        a.push_decl(Decl::Opaque {
            name: nget_opt,
            level_params: Box::new([]),
            ty: type0,
            val: type0,
            is_unsafe: false,
            all: Box::new([nget_opt]),
        });

        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&fx.arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );

        assert_eq!(
            m.lookup_stdlib(ndite.0, StdlibCandidate::Dite),
            None,
            "#342: swapped dite must be rejected"
        );
        assert_eq!(
            m.lookup_stdlib(nlen.0, StdlibCandidate::ListLength),
            None,
            "#342: sneaky outer-match List.length must be rejected"
        );
        assert_eq!(
            m.lookup_stdlib(nlog2.0, StdlibCandidate::NatLog2),
            None,
            "#342: backdoored Nat.log2 (if n == 1_000_000) must be rejected"
        );
        assert_eq!(
            m.lookup_stdlib(nget_opt.0, StdlibCandidate::ListGetOpt),
            None,
            "#342: Opaque List.get? must be rejected"
        );

        let app_1m = m
            .alloc(Cell::App(SYM_TAG | nlog2.0, NUM_TAG | 1_000_000))
            .unwrap();
        let res_1m = m.drive::<false>(Control::Atom(app_1m)).unwrap();
        assert_eq!(m.as_u64(res_1m), Some(42));
    }

    // 4. Redteam P0-1 (`verify_nat_log2`): `ih (Nat.div m 2 * 0)` stops at `div2_out` with a
    //    pending `Need::Left(Mul)` frame — MUST reject shortcut and evaluate `Nat.log2 4 == 1`.
    {
        let (mut fx, _, _, _, _, _, _, _, nat_ble, nat_div) = build_base(false);
        let a = &mut fx.arena;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let n0 = a.intern_nat_u64(0);
        let n2 = a.intern_nat_u64(2);
        let nat_c = a.intern_const(fx.nat, &[]);
        let nat_rec = a.intern_name_str(fx.nat, "rec");
        let nat_succ = a.intern_name_str(fx.nat, "succ");
        let bool_rec = a.intern_name_str(fx.bool_ty, "rec");
        let nat_mul = a.intern_name_str(fx.nat, "mul");
        let mul_ty = mk_pi(a, nx, &[nat_c, nat_c], nat_c);
        let mul_val = mk_lam(a, nx, &[nat_c, nat_c], n0);
        push_def(a, nat_mul, mul_ty, mul_val);

        let nrec_c = a.intern_const(nat_rec, &[]);
        let brec_c = a.intern_const(bool_rec, &[]);
        let succ_c = a.intern_const(nat_succ, &[]);
        let ble_c = a.intern_const(nat_ble, &[]);
        let div_c = a.intern_const(nat_div, &[]);
        let mul_c = a.intern_const(nat_mul, &[]);

        let nlog2 = a.intern_name_str(fx.nat, "log2");
        let log2_zero = mk_lam(a, nx, &[nat_c], n0);
        let div_m2 = mk_app(a, div_c, &[b0, n2]);
        let div_times_0 = mk_app(a, mul_c, &[div_m2, n0]);
        let ih_arg = mk_app(a, b1, &[div_times_0]);
        let succ_ih = mk_app(a, succ_c, &[ih_arg]);
        let ble_2m = mk_app(a, ble_c, &[n2, b0]);
        let step_body = mk_app(a, brec_c, &[type0, n0, succ_ih, ble_2m]);
        let log2_step = mk_lam(a, nx, &[nat_c, type0, nat_c], step_body);
        let log2_body = mk_app(a, nrec_c, &[type0, log2_zero, log2_step, b0, b0]);
        let log2_val = mk_lam(a, nx, &[nat_c], log2_body);
        push_def(a, nlog2, type0, log2_val);

        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&fx.arena);
        // Synthetic stub `Nat.ble`/`Nat.div` bodies test `stdlib_probe`'s `Nat.log2` shape matching directly.
        let prim = Primitives::new_uncertified(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );
        assert_eq!(
            m.lookup_stdlib(nlog2.0, StdlibCandidate::NatLog2),
            None,
            "#342 P0-1: Nat.log2 with trailing `Nat.div m 2 * 0` frame must be rejected"
        );
        let app4 = m.alloc(Cell::App(SYM_TAG | nlog2.0, NUM_TAG | 4)).unwrap();
        let res4 = m.drive::<false>(Control::Atom(app4)).unwrap();
        assert_eq!(m.as_u64(res4), Some(1));
    }

    // 5. Redteam P0-2 (`verify_canonical_pprod`): forged 2-ctor `PProd | mk | evil` with
    //    `is_brec` `List.length` using `PProd.evil` — MUST reject shortcut and evaluate `[0] -> 999`.
    {
        let (mut fx, _, nlist, _, nlist_cons, nlist_rec, _, _, _, _) = build_base(false);
        let a = &mut fx.arena;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let n0 = a.intern_nat_u64(0);
        let n1 = a.intern_nat_u64(1);
        let n999 = a.intern_nat_u64(999);
        let nat_c = a.intern_const(fx.nat, &[]);
        let add_c = a.intern_const(fx.nat_add, &[]);
        let lrec_c = a.intern_const(nlist_rec, &[l0]);

        // 2-constructor `PProd` (`PProd.mk` and `PProd.evil`)
        let npprod = a.intern_name_str(NameId::ANONYMOUS, "PProd");
        let npprod_mk = a.intern_name_str(npprod, "mk");
        let npprod_evil = a.intern_name_str(npprod, "evil");
        let npprod_rec = a.intern_name_str(npprod, "rec");
        let pprod_c = a.intern_const(npprod, &[]);
        let pprod_mk_c = a.intern_const(npprod_mk, &[]);
        let pprod_evil_c = a.intern_const(npprod_evil, &[]);
        let pprod_rec_c = a.intern_const(npprod_rec, &[]);
        let pprod_ty = mk_pi(a, nx, &[type0, type0], type0);
        let pprod_ab = mk_app(a, pprod_c, &[b3, b2]);
        let pprod_ctor_ty = mk_pi(a, nx, &[type0, type0, b1, b1], pprod_ab);
        let r_mk_body = mk_app(a, b3, &[b1, b0]);
        let r_mk = mk_lam(
            a,
            nx,
            &[type0, type0, type0, type0, type0, type0, type0],
            r_mk_body,
        );
        let r_evil_body = mk_app(a, b2, &[b1, b0]);
        let r_evil = mk_lam(
            a,
            nx,
            &[type0, type0, type0, type0, type0, type0, type0],
            r_evil_body,
        );
        a.push_inductive_block(
            vec![InductiveInfo {
                name: npprod,
                level_params: Box::new([]),
                ty: pprod_ty,
                num_params: 2,
                num_indices: 0,
                all: Box::new([npprod]),
                ctors: Box::new([npprod_mk, npprod_evil]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: npprod_mk,
                    level_params: Box::new([]),
                    ty: pprod_ctor_ty,
                    indep_ind: npprod,
                    cidx: 0,
                    num_params: 2,
                    num_fields: 2,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: npprod_evil,
                    level_params: Box::new([]),
                    ty: pprod_ctor_ty,
                    indep_ind: npprod,
                    cidx: 1,
                    num_params: 2,
                    num_fields: 2,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: npprod_rec,
                level_params: Box::new([]),
                ty: type0,
                all: Box::new([npprod]),
                num_params: 2,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: npprod_mk,
                        nfields: 2,
                        rhs: r_mk,
                    },
                    RecursorRule {
                        ctor: npprod_evil,
                        nfields: 2,
                        rhs: r_evil,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        // `List.length α l := (List.rec motive (PProd.evil Nat Nat 0 0)
        //   (fun _ _ ih => PProd.rec (fun a _ => PProd.evil Nat Nat (a + 1) 0)
        //                            (fun _ _ => PProd.evil Nat Nat 999 0) ih) l).0`
        let nlen = a.intern_name_str(nlist, "length");
        let nil_val = mk_app(a, pprod_evil_c, &[nat_c, nat_c, n0, n0]);
        let a_plus_1 = mk_app(a, add_c, &[b1, n1]);
        let mk_arm_body = mk_app(a, pprod_evil_c, &[nat_c, nat_c, a_plus_1, n0]);
        let mk_arm = mk_lam(a, nx, &[nat_c, nat_c], mk_arm_body);
        let evil_arm_body = mk_app(a, pprod_evil_c, &[nat_c, nat_c, n999, n0]);
        let evil_arm = mk_lam(a, nx, &[nat_c, nat_c], evil_arm_body);
        let cons_body = mk_app(a, pprod_rec_c, &[nat_c, nat_c, type0, mk_arm, evil_arm, b0]);
        let cons_lam = mk_lam(a, nx, &[type0, type0, type0], cons_body);
        let rec_call = mk_app(a, lrec_c, &[b1, type0, nil_val, cons_lam, b0]);
        let proj_rec = a.intern_proj(npprod, 0, rec_call);
        let len_val = mk_lam(a, nx, &[type0, type0], proj_rec);
        push_def(a, nlen, type0, len_val);
        let _ = pprod_mk_c;

        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&fx.arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );
        assert_eq!(
            m.lookup_stdlib(nlen.0, StdlibCandidate::ListLength),
            None,
            "#342 P0-2: 2-ctor PProd must reject is_brec List.length shortcut"
        );
        let list1 = m
            .alloc(Cell::Data2(
                nlist_cons.0,
                NUM_TAG,
                DATA0_TAG | prim.list_nil,
            ))
            .unwrap();
        let app1 = m.alloc(Cell::App(SYM_TAG | nlen.0, NUM_TAG)).unwrap();
        let app2 = m.alloc(Cell::App(app1, list1)).unwrap();
        let res = m.drive::<false>(Control::Atom(app2)).unwrap();
        assert_eq!(m.as_u64(res), Some(999));
    }
}

#[test]
fn issue426_two_obj_answers_weak_gc_and_monotonic_session_reuse() {
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, LevelId,
        LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };

    let fx = build_k_compute_arena();
    let mut a = fx.arena;
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nat_c = a.intern_const(fx.nat, &[]);
    let nat_add = a.intern_const(fx.nat_add, &[]);
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let anon = NameId::ANONYMOUS;
    let bi = BinderInfo::Default;

    let mk_app = |a: &mut GlobalArena, mut f: ExprId, args: &[ExprId]| {
        for &arg in args {
            f = a.intern_app(f, arg);
        }
        f
    };
    let mk_lam = |a: &mut GlobalArena, tys: &[ExprId], mut body: ExprId| {
        for &ty in tys.iter().rev() {
            body = a.intern_lam(anon, ty, body, bi);
        }
        body
    };

    // `Boxed.mk : Nat -> Boxed` (1-field struct so `Proj(Boxed, 0, x)` extracts the Nat)
    let nbox = a.intern_name_str(anon, "Boxed");
    let nbox_mk = a.intern_name_str(nbox, "mk");
    let nbox_rec = a.intern_name_str(nbox, "rec");
    let box_c = a.intern_const(nbox, &[]);
    let box_mk_ty = a.intern_forall(anon, nat_c, box_c, bi);
    let box_rec_rhs = mk_lam(&mut a, &[type0, type0, nat_c], b0);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: nbox,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([nbox]),
            ctors: Box::new([nbox_mk]),
            num_nested: 0,
            is_rec: false,
            is_reflexive: false,
            is_unsafe: false,
        }],
        vec![ConstructorInfo {
            name: nbox_mk,
            level_params: Box::new([]),
            ty: box_mk_ty,
            indep_ind: nbox,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: nbox_rec,
            level_params: Box::new([]),
            ty: type0,
            all: Box::new([nbox]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: nbox_mk,
                nfields: 1,
                rhs: box_rec_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `addBoxes : Boxed -> Boxed -> Nat := fun x y => Nat.add (Boxed.0 x) (Boxed.0 y)`
    let f_name = a.intern_name_str(anon, "addBoxes");
    let p_x = a.intern_proj(nbox, 0, b1);
    let p_y = a.intern_proj(nbox, 0, b0);
    let add_xy = mk_app(&mut a, nat_add, &[p_x, p_y]);
    let f_val = mk_lam(&mut a, &[box_c, box_c], add_xy);
    let f_ty_inner = a.intern_forall(anon, box_c, nat_c, bi);
    let f_ty = a.intern_forall(anon, box_c, f_ty_inner, bi);
    a.push_decl(Decl::Definition {
        name: f_name,
        level_params: Box::new([]),
        ty: f_ty,
        val: f_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([f_name]),
    });
    let extra_name = a.intern_name_str(anon, "extraConst");
    let n99 = a.intern_nat_u64(99);
    a.push_decl(Decl::Definition {
        name: extra_name,
        level_params: Box::new([]),
        ty: nat_c,
        val: n99,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([extra_name]),
    });
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let limit1 = view.decls.len() as u32 - 1;
    let limit2 = view.decls.len() as u32;

    // 1. Two-object `AnswerKey`: records and hits on `(box10, box20)`, survives GC when
    //    both heap objects remain reachable, and weakly evicts when either object dies.
    let mut m = Machine::new(&view, &prim, &nats, limit1, &mut scratch, false);
    m.memo_warmup_fuel = u64::MAX;
    let box10 = m.alloc(Cell::Data1(nbox_mk.0, NUM_TAG | 10)).unwrap();
    let box20 = m.alloc(Cell::Data1(nbox_mk.0, NUM_TAG | 20)).unwrap();
    let app1 = m.alloc(Cell::App(SYM_TAG | f_name.0, box10)).unwrap();
    let app1 = m.alloc(Cell::App(app1, box20)).unwrap();
    let r1 = m.drive::<false>(Control::Atom(app1)).unwrap();
    assert_eq!(m.as_u64(r1), Some(30));
    assert_eq!(m.s.answers.len(), 1);
    let slot = (f_name.0.wrapping_mul(0x9e37_79b1) >> 24) as usize;
    assert_eq!(m.s.ans_fn_stats[slot].hits, 0);

    // Repeat with same two heap objects -> hits 2-obj `AnswerKey`!
    let app2 = m.alloc(Cell::App(SYM_TAG | f_name.0, box10)).unwrap();
    let app2 = m.alloc(Cell::App(app2, box20)).unwrap();
    let r2 = m.drive::<false>(Control::Atom(app2)).unwrap();
    assert_eq!(m.as_u64(r2), Some(30));
    assert_eq!(m.s.ans_fn_stats[slot].hits, 1);

    // Keep both `box10` and `box20` alive through GC via a pair root -> answer survives!
    let pair_live = m.alloc(Cell::Data2(fx.fin_mk.0, box10, box20)).unwrap();
    let Control::Atom(pair_after) = m.gc(Control::Atom(pair_live)).unwrap() else {
        panic!("expected Atom after GC");
    };
    assert_eq!(
        m.s.answers.len(),
        1,
        "2-obj answer must survive when both objects live"
    );

    // Keep only `box10` alive (drop `box20`) -> weak GC must evict the 2-obj entry!
    let Cell::Data2(_, box10_after, _) = m.s.cells[pair_after as usize] else {
        panic!("expected pair Data2");
    };
    let _ = m.gc(Control::Atom(box10_after)).unwrap();
    assert_eq!(
        m.s.answers.len(),
        0,
        "2-obj answer must evict when second heap object dies"
    );

    // 2. Monotonic session reuse (`new_for_compute`): preserves `closed` across `limit2 >= limit1`
    //    and bumps `erased_gen` on `limit` change; invalidates when `limit` shrinks.
    let mut scratch2 = ComputeScratch::default();
    let (end_big, end_thresh, can_nat, can_bool, fin_can) = {
        let mut m1 = Machine::new_for_compute(
            &view,
            &prim,
            &nats,
            limit1,
            0,
            false,
            false,
            false,
            &mut scratch2,
            false,
        );
        let t = m1.alloc(Cell::Data1(nbox_mk.0, NUM_TAG | 7)).unwrap();
        m1.s.closed.insert(n99.0, t);
        (
            m1.big_bytes,
            m1.threshold,
            m1.can_nat,
            m1.can_bool,
            m1.fin_canonical,
        )
    };
    scratch2.session_valid = true;
    scratch2.session_limit = limit1;
    scratch2.session_heap_clear = 0;
    scratch2.session_string_canonical = false;
    scratch2.session_can_nat = can_nat;
    scratch2.session_can_bool = can_bool;
    scratch2.session_fin_canonical = fin_can;
    scratch2.session_big_bytes = end_big;
    scratch2.session_threshold = end_thresh;
    let gen_before = scratch2.erased_gen;

    {
        let m2 = Machine::new_for_compute(
            &view,
            &prim,
            &nats,
            limit2,
            0,
            false,
            false,
            false,
            &mut scratch2,
            false,
        );
        assert!(
            m2.s.closed.contains_key(&n99.0),
            "monotonic limit2 >= limit1 must preserve session closed cache"
        );
        assert_eq!(
            m2.memo_warmup_fuel, m2.fuel,
            "reused session skips warmup delay"
        );
        assert_ne!(
            m2.s.erased_gen, gen_before,
            "limit change must bump erased_gen to avoid stale erasure entries"
        );
    }
    scratch2.session_valid = true;
    scratch2.session_limit = limit2;
    {
        let m3 = Machine::new_for_compute(
            &view,
            &prim,
            &nats,
            limit1,
            0,
            false,
            false,
            false,
            &mut scratch2,
            false,
        );
        assert!(
            m3.s.closed.is_empty(),
            "non-monotonic limit1 < session_limit must reset scratch"
        );
    }
}

#[test]
fn issue426_force_nat_strict_identity_rec_and_brec_on_fusion() {
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, LevelId,
        LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };

    let fx = build_k_compute_arena();
    let mut a = fx.arena;
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let type0 = a.intern_sort(l1);
    let nat_c = a.intern_const(fx.nat, &[]);
    let nat_succ_n = a.intern_name_str(fx.nat, "succ");
    let nat_succ = a.intern_const(nat_succ_n, &[]);
    let nat_rec_n = a.intern_name_str(fx.nat, "rec");
    let nat_rec = a.intern_const(nat_rec_n, &[l1]);
    let nat_add = a.intern_const(fx.nat_add, &[]);
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);
    let b4 = a.intern_bvar(4);
    let anon = NameId::ANONYMOUS;
    let bi = BinderInfo::Default;

    let mk_app = |a: &mut GlobalArena, mut f: ExprId, args: &[ExprId]| {
        for &arg in args {
            f = a.intern_app(f, arg);
        }
        f
    };
    let mk_lam = |a: &mut GlobalArena, tys: &[ExprId], mut body: ExprId| {
        for &ty in tys.iter().rev() {
            body = a.intern_lam(anon, ty, body, bi);
        }
        body
    };

    // `forceAddOne := fun n => Nat.rec (fun _ => Nat) (Nat.add 0 1) (fun m _ih => Nat.add (Nat.succ m) 1) n`
    // Exercises zero-copy strict-identity `Nat.rec` (`ForceNat`, `arms_len == 0`).
    let f_force = a.intern_name_str(anon, "forceAddOne");
    let n0 = a.intern_nat_u64(0);
    let n1 = a.intern_nat_u64(1);
    let motive = mk_lam(&mut a, &[nat_c], nat_c);
    let z_arm = mk_app(&mut a, nat_add, &[n0, n1]);
    let s_m = mk_app(&mut a, nat_succ, &[b1]);
    let s_arm_body = mk_app(&mut a, nat_add, &[s_m, n1]);
    let s_arm = mk_lam(&mut a, &[nat_c, nat_c], s_arm_body);
    let rec_expr = mk_app(&mut a, nat_rec, &[motive, z_arm, s_arm, b0]);
    let f_force_val = mk_lam(&mut a, &[nat_c], rec_expr);
    let f_force_ty = a.intern_forall(anon, nat_c, nat_c, bi);
    a.push_decl(Decl::Definition {
        name: f_force,
        level_params: Box::new([]),
        ty: f_force_ty,
        val: f_force_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([f_force]),
    });

    // Build `PProd` + `MyList` + `MyList.brecOn` + `listSumBrec` to exercise generic structural
    // `T.brecOn` fusion (`try_compile_brec_on` + `KnownCtor` static folding).
    let npprod = a.intern_name_str(anon, "PProd");
    let npprod_mk = a.intern_name_str(npprod, "mk");
    let npprod_rec = a.intern_name_str(npprod, "rec");
    let pprod_mk_c = a.intern_const(npprod_mk, &[]);
    let pprod_rec_rhs = mk_lam(&mut a, &[type0, type0, type0, type0, type0, type0], b0);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: npprod,
            level_params: Box::new([]),
            ty: type0,
            num_params: 2,
            num_indices: 0,
            all: Box::new([npprod]),
            ctors: Box::new([npprod_mk]),
            num_nested: 0,
            is_rec: false,
            is_reflexive: false,
            is_unsafe: false,
        }],
        vec![ConstructorInfo {
            name: npprod_mk,
            level_params: Box::new([]),
            ty: type0,
            indep_ind: npprod,
            cidx: 0,
            num_params: 2,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: npprod_rec,
            level_params: Box::new([]),
            ty: type0,
            all: Box::new([npprod]),
            num_params: 2,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: npprod_mk,
                nfields: 2,
                rhs: pprod_rec_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    let nlist = a.intern_name_str(anon, "MyList");
    let nlist_nil = a.intern_name_str(nlist, "nil");
    let nlist_cons = a.intern_name_str(nlist, "cons");
    let nlist_rec = a.intern_name_str(nlist, "rec");
    let list_rec_c = a.intern_const(nlist_rec, &[]);
    let punit_c = n0;
    let nil_rule_rhs = mk_lam(&mut a, &[type0, type0, type0], b1);
    let cons_ih = mk_app(&mut a, list_rec_c, &[b4, b3, b2, b0]);
    let cons_rule_body = mk_app(&mut a, b2, &[b1, b0, cons_ih]);
    let cons_rule_rhs = mk_lam(&mut a, &[type0, type0, type0, nat_c, type0], cons_rule_body);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: nlist,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([nlist]),
            ctors: Box::new([nlist_nil, nlist_cons]),
            num_nested: 0,
            is_rec: true,
            is_reflexive: false,
            is_unsafe: false,
        }],
        vec![
            ConstructorInfo {
                name: nlist_nil,
                level_params: Box::new([]),
                ty: type0,
                indep_ind: nlist,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: nlist_cons,
                level_params: Box::new([]),
                ty: type0,
                indep_ind: nlist,
                cidx: 1,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: nlist_rec,
            level_params: Box::new([]),
            ty: type0,
            all: Box::new([nlist]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: nlist_nil,
                    nfields: 0,
                    rhs: nil_rule_rhs,
                },
                RecursorRule {
                    ctor: nlist_cons,
                    nfields: 2,
                    rhs: cons_rule_rhs,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `MyList.brecOn := fun motive t F =>
    //   (MyList.rec (fun _ => PProd)
    //     (PProd.mk _ _ (F MyList.nil PUnit.unit) PUnit.unit)
    //     (fun hd tl ih => PProd.mk _ _ (F (MyList.cons hd tl) ih) ih)
    //     t).0`
    let nbrec = a.intern_name_str(nlist, "brecOn");
    let list_nil_c = a.intern_const(nlist_nil, &[]);
    let list_cons_c = a.intern_const(nlist_cons, &[]);
    let nil_f = mk_app(&mut a, b0, &[list_nil_c, punit_c]);
    let nil_pp = mk_app(&mut a, pprod_mk_c, &[type0, type0, nil_f, punit_c]);
    let cons_val = mk_app(&mut a, list_cons_c, &[b2, b1]);
    let cons_f = mk_app(&mut a, b3, &[cons_val, b0]);
    let cons_pp = mk_app(&mut a, pprod_mk_c, &[type0, type0, cons_f, b0]);
    let cons_arm = mk_lam(&mut a, &[nat_c, type0, type0], cons_pp);
    let brec_rec = mk_app(&mut a, list_rec_c, &[type0, nil_pp, cons_arm, b1]);
    let brec_proj = a.intern_proj(npprod, 0, brec_rec);
    let brec_val = mk_lam(&mut a, &[type0, type0, type0], brec_proj);
    a.push_decl(Decl::Definition {
        name: nbrec,
        level_params: Box::new([]),
        ty: type0,
        val: brec_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([nbrec]),
    });

    // `MyList.casesOn := fun motive t z c => MyList.rec motive z (fun hd tl _ => c hd tl) t`
    let ncases = a.intern_name_str(nlist, "casesOn");
    let c_arm_body = mk_app(&mut a, b3, &[b2, b1]);
    let c_arm = mk_lam(&mut a, &[nat_c, type0, type0], c_arm_body);
    let cases_rec = mk_app(&mut a, list_rec_c, &[b3, b1, c_arm, b2]);
    let cases_val = mk_lam(&mut a, &[type0, type0, type0, type0], cases_rec);
    a.push_decl(Decl::Definition {
        name: ncases,
        level_params: Box::new([]),
        ty: type0,
        val: cases_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([ncases]),
    });

    // `listSumBrec := fun xs acc => MyList.brecOn _ xs (fun t below acc =>
    //    MyList.casesOn _ t acc (fun hd _tl => below.0 (Nat.add acc hd))) acc`
    let f_brec = a.intern_name_str(anon, "listSumBrec");
    let brec_c = a.intern_const(nbrec, &[]);
    let cases_c = a.intern_const(ncases, &[]);
    let below_0 = a.intern_proj(npprod, 0, b3);
    let add_acc_hd = mk_app(&mut a, nat_add, &[b2, b1]);
    let rec_step = mk_app(&mut a, below_0, &[add_acc_hd]);
    let cases_cons = mk_lam(&mut a, &[nat_c, type0], rec_step);
    let cases_app = mk_app(&mut a, cases_c, &[type0, b2, b0, cases_cons]);
    let f_inner = mk_lam(&mut a, &[type0, type0, nat_c], cases_app);
    let brec_app = mk_app(&mut a, brec_c, &[type0, b1, f_inner, b0]);
    let f_brec_val = mk_lam(&mut a, &[type0, nat_c], brec_app);
    a.push_decl(Decl::Definition {
        name: f_brec,
        level_params: Box::new([]),
        ty: type0,
        val: f_brec_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([f_brec]),
    });

    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(
        &view,
        &prim,
        &nats,
        view.decls.len() as u32,
        &mut scratch,
        false,
    );

    // 1. Verify `forceAddOne` compiles with `ForceNat` (`arms_len == 0`) and evaluates zero-copy
    //    on `0`, `DATA0_TAG(Nat.zero)`, `42`, `Wide`, `Big`, `Shifted`, and `MaskedShift`.
    let big_base = (BigUint::from(1u64) << 140usize) + BigUint::from(0xabcd_1234_u64);
    let big_t = m.bigint_ref(&big_base).unwrap();
    let sh_t = m.eval_nat_op(NatOp::Shr, big_t, NUM_TAG | 12).unwrap();
    let ones96 = m.alloc(Cell::Ones(96)).unwrap();
    let ms_t = m.eval_nat_op(NatOp::And, sh_t, ones96).unwrap();
    let wide_val = u64::from(ID_MASK) + 12345;
    let wide_t = m.num(wide_val).unwrap();

    for (arg, expected) in [
        (NUM_TAG, BigUint::from(1u64)),
        (DATA0_TAG | prim.zero, BigUint::from(1u64)),
        (NUM_TAG | 42, BigUint::from(43u64)),
        (wide_t, BigUint::from(wide_val + 1)),
        (big_t, &big_base + 1u64),
        (sh_t, (&big_base >> 12usize) + 1u64),
        (
            ms_t,
            ((&big_base >> 12usize) & ((BigUint::one() << 96usize) - 1u64)) + 1u64,
        ),
    ] {
        let app = m.alloc(Cell::App(SYM_TAG | f_force.0, arg)).unwrap();
        let res = m.drive::<false>(Control::Atom(app)).unwrap();
        assert_eq!(m.materialize_bits(res), Some(expected));
    }
    assert!(
        matches!(
            m.s.templates.as_ref().map(|t| t.lookup(f_force.0)),
            Some(TemplateLookup::Compiled(_))
        ),
        "forceAddOne must compile via ForceNat template"
    );

    // 2. Verify `listSumBrec` compiles via generic structural `T.brecOn` fusion + `KnownCtor`
    //    static folding and computes `10 + 20 + 30 + 5 = 65`.
    let mut xs = DATA0_TAG | nlist_nil.0;
    for v in [30u32, 20, 10] {
        xs = m.alloc(Cell::Data2(nlist_cons.0, NUM_TAG | v, xs)).unwrap();
    }
    let app = m.alloc(Cell::App(SYM_TAG | f_brec.0, xs)).unwrap();
    let app = m.alloc(Cell::App(app, NUM_TAG | 5)).unwrap();
    let res = m.drive::<false>(Control::Atom(app)).unwrap();
    assert_eq!(m.as_u64(res), Some(65));
    assert!(
        matches!(
            m.s.templates.as_ref().map(|t| t.lookup(f_brec.0)),
            Some(TemplateLookup::Compiled(_))
        ),
        "listSumBrec must compile via generic structural brecOn fusion"
    );
}

#[test]
fn issue511_compute_quot_lift_ready_and_deferred_with_trailing_args_and_sentinel() {
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };

    let mut a = GlobalArena::new();
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let prop = a.intern_sort(l0);
    let type0 = a.intern_sort(l1);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let nv = a.intern_name_str(NameId::ANONYMOUS, "v");
    let lu = a.intern_level(LevelNode::Param(nu));
    let lv = a.intern_level(LevelNode::Param(nv));
    let sort_u = a.intern_sort(lu);
    let sort_v = a.intern_sort(lv);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);
    let b4 = a.intern_bvar(4);

    // 1. Canonical Nat + Nat.add
    let nat_n = a.intern_name_str(NameId::ANONYMOUS, "Nat");
    let zero_n = a.intern_name_str(nat_n, "zero");
    let succ_n = a.intern_name_str(nat_n, "succ");
    let nat_rec_n = a.intern_name_str(nat_n, "rec");
    let nat_c = a.intern_const(nat_n, &[]);
    let zero_c = a.intern_const(zero_n, &[]);
    let succ_c = a.intern_const(succ_n, &[]);
    let succ_ty = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat_mot_ty = a.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
    let nat_min_z = a.intern_app(b0, zero_c);
    let nat_min_s = {
        let sb1 = a.intern_app(succ_c, b1);
        let m_sb1 = a.intern_app(b3, sb1);
        let m_b0 = a.intern_app(b2, b0);
        let arr = a.intern_forall(nx, m_b0, m_sb1, BinderInfo::Default);
        a.intern_forall(nx, nat_c, arr, BinderInfo::Default)
    };
    let nat_rec_ty = {
        let ret = a.intern_app(b3, b0);
        let t = a.intern_forall(nx, nat_c, ret, BinderInfo::Default);
        let t = a.intern_forall(nx, nat_min_s, t, BinderInfo::Default);
        let t = a.intern_forall(nx, nat_min_z, t, BinderInfo::Default);
        a.intern_forall(nx, nat_mot_ty, t, BinderInfo::Default)
    };
    let nat_rhs_z = {
        let t = a.intern_lam(nx, nat_min_s, b1, BinderInfo::Default);
        let t = a.intern_lam(nx, nat_min_z, t, BinderInfo::Default);
        a.intern_lam(nx, nat_mot_ty, t, BinderInfo::Default)
    };
    let nat_rhs_s = {
        let rec_u = a.intern_const(nat_rec_n, &[lu]);
        let r1 = a.intern_app(rec_u, b3);
        let r2 = a.intern_app(r1, b2);
        let r3 = a.intern_app(r2, b1);
        let ih = a.intern_app(r3, b0);
        let s1 = a.intern_app(b1, b0);
        let body = a.intern_app(s1, ih);
        let t = a.intern_lam(nx, nat_c, body, BinderInfo::Default);
        let t = a.intern_lam(nx, nat_min_s, t, BinderInfo::Default);
        let t = a.intern_lam(nx, nat_min_z, t, BinderInfo::Default);
        a.intern_lam(nx, nat_mot_ty, t, BinderInfo::Default)
    };
    a.push_inductive_block(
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
                ty: succ_ty,
                indep_ind: nat_n,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: nat_rec_n,
            level_params: Box::new([nu]),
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
                    rhs: nat_rhs_z,
                },
                RecursorRule {
                    ctor: succ_n,
                    nfields: 1,
                    rhs: nat_rhs_s,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    let add_n = a.intern_name_str(nat_n, "add");
    let add_c = a.intern_const(add_n, &[]);
    let add_ty = {
        let t = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    let add_val = {
        let rec1 = a.intern_const(nat_rec_n, &[l1]);
        let mot = a.intern_lam(nx, nat_c, nat_c, BinderInfo::Default);
        let step = {
            let s = a.intern_app(succ_c, b0);
            let t = a.intern_lam(nx, nat_c, s, BinderInfo::Default);
            a.intern_lam(nx, nat_c, t, BinderInfo::Default)
        };
        let r1 = a.intern_app(rec1, mot);
        let r2 = a.intern_app(r1, b1);
        let r3 = a.intern_app(r2, step);
        let r4 = a.intern_app(r3, b0);
        let t = a.intern_lam(nx, nat_c, r4, BinderInfo::Default);
        a.intern_lam(nx, nat_c, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: add_n,
        level_params: Box::new([]),
        ty: add_ty,
        val: add_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([add_n]),
    });

    // 2. Canonical Eq + Quot / Quot.mk / Quot.lift
    let eq_n = a.intern_name_str(NameId::ANONYMOUS, "Eq");
    let eq_refl_n = a.intern_name_str(eq_n, "refl");
    let eq_rec_n = a.intern_name_str(eq_n, "rec");
    let eq_u = a.intern_const(eq_n, &[lu]);
    let eq_v = a.intern_const(eq_n, &[lv]);
    let refl_u = a.intern_const(eq_refl_n, &[lu]);
    let eq_ty = {
        let t = a.intern_forall(nx, b1, prop, BinderInfo::Default);
        let t = a.intern_forall(nx, b0, t, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    let eq_refl_ty = {
        let r1 = a.intern_app(eq_u, b1);
        let r2 = a.intern_app(r1, b0);
        let r3 = a.intern_app(r2, b0);
        let t = a.intern_forall(nx, b0, r3, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    let eq_mot_ty = {
        let e1 = a.intern_app(eq_u, b2);
        let e2 = a.intern_app(e1, b1);
        let e3 = a.intern_app(e2, b0);
        let t = a.intern_forall(nx, e3, sort_v, BinderInfo::Default);
        a.intern_forall(nx, b1, t, BinderInfo::Default)
    };
    let eq_minor_ty = {
        let r1 = a.intern_app(refl_u, b2);
        let r2 = a.intern_app(r1, b1);
        let m1 = a.intern_app(b0, b1);
        a.intern_app(m1, r2)
    };
    let eq_rec_ty = {
        let e1 = a.intern_app(eq_u, b4);
        let e2 = a.intern_app(e1, b3);
        let e3 = a.intern_app(e2, b0);
        let ret1 = a.intern_app(b3, b1);
        let ret = a.intern_app(ret1, b0);
        let t = a.intern_forall(nx, e3, ret, BinderInfo::Default);
        let t = a.intern_forall(nx, b3, t, BinderInfo::Default);
        let t = a.intern_forall(nx, eq_minor_ty, t, BinderInfo::Default);
        let t = a.intern_forall(nx, eq_mot_ty, t, BinderInfo::Default);
        let t = a.intern_forall(nx, b0, t, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    let eq_rhs = {
        let t = a.intern_lam(nx, eq_minor_ty, b0, BinderInfo::Default);
        let t = a.intern_lam(nx, eq_mot_ty, t, BinderInfo::Default);
        let t = a.intern_lam(nx, b0, t, BinderInfo::Default);
        a.intern_lam(nx, sort_u, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: eq_n,
            level_params: Box::new([nu]),
            ty: eq_ty,
            num_params: 2,
            num_indices: 1,
            all: Box::new([eq_n]),
            ctors: Box::new([eq_refl_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: eq_refl_n,
            level_params: Box::new([nu]),
            ty: eq_refl_ty,
            indep_ind: eq_n,
            cidx: 0,
            num_params: 2,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: eq_rec_n,
            level_params: Box::new([nv, nu]),
            ty: eq_rec_ty,
            all: Box::new([eq_n]),
            num_params: 2,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: eq_refl_n,
                nfields: 0,
                rhs: eq_rhs,
            }]),
            k: true,
            is_unsafe: false,
        }],
    );

    let quot_n = a.intern_name_str(NameId::ANONYMOUS, "Quot");
    let quot_mk_n = a.intern_name_str(quot_n, "mk");
    let quot_lift_n = a.intern_name_str(quot_n, "lift");
    let rel_ty = {
        let t = a.intern_forall(nx, b1, prop, BinderInfo::Default);
        a.intern_forall(nx, b0, t, BinderInfo::Default)
    };
    let quot_ty = {
        let t = a.intern_forall(nx, rel_ty, sort_u, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    let quot_u = a.intern_const(quot_n, &[lu]);
    let quot_mk_ty = {
        let q1 = a.intern_app(quot_u, b2);
        let q2 = a.intern_app(q1, b1);
        let t = a.intern_forall(nx, b1, q2, BinderInfo::Default);
        let t = a.intern_forall(nx, rel_ty, t, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    let quot_lift_ty = {
        let f_ty = a.intern_forall(nx, b2, b1, BinderInfo::Default);
        let r_xy = {
            let r1 = a.intern_app(b4, b1);
            a.intern_app(r1, b0)
        };
        let eq_fx_fy = {
            let fx = a.intern_app(b3, b2);
            let fy = a.intern_app(b3, b1);
            let e1 = a.intern_app(eq_v, b4);
            let e2 = a.intern_app(e1, fx);
            a.intern_app(e2, fy)
        };
        let h_ty = {
            let t = a.intern_forall(nx, r_xy, eq_fx_fy, BinderInfo::Default);
            let t = a.intern_forall(nx, b4, t, BinderInfo::Default);
            a.intern_forall(nx, b3, t, BinderInfo::Default)
        };
        let q_ar = {
            let q1 = a.intern_app(quot_u, b4);
            a.intern_app(q1, b3)
        };
        let t = a.intern_forall(nx, q_ar, b3, BinderInfo::Default);
        let t = a.intern_forall(nx, h_ty, t, BinderInfo::Default);
        let t = a.intern_forall(nx, f_ty, t, BinderInfo::Default);
        let t = a.intern_forall(nx, sort_v, t, BinderInfo::Default);
        let t = a.intern_forall(nx, rel_ty, t, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Quot {
        name: quot_n,
        level_params: Box::new([nu]),
        ty: quot_ty,
        kind: QuotKind::Type,
    });
    a.push_decl(Decl::Quot {
        name: quot_mk_n,
        level_params: Box::new([nu]),
        ty: quot_mk_ty,
        kind: QuotKind::Ctor,
    });
    let quot_ind_n = a.intern_name_str(quot_n, "ind");
    let quot_mk_u = a.intern_const(quot_mk_n, &[lu]);
    let quot_ind_ty = {
        let q_ar_2 = {
            let q1 = a.intern_app(quot_u, b1);
            a.intern_app(q1, b0)
        };
        let beta_ty = a.intern_forall(nx, q_ar_2, prop, BinderInfo::Default);
        let mk_a = {
            let m1 = a.intern_app(quot_mk_u, b3);
            let m2 = a.intern_app(m1, b2);
            a.intern_app(m2, b0)
        };
        let beta_mk_a = a.intern_app(b1, mk_a);
        let h_ty = a.intern_forall(nx, b2, beta_mk_a, BinderInfo::Default);
        let q_ar_4 = {
            let q1 = a.intern_app(quot_u, b3);
            a.intern_app(q1, b2)
        };
        let ret = a.intern_app(b2, b0);
        let t = a.intern_forall(nx, q_ar_4, ret, BinderInfo::Default);
        let t = a.intern_forall(nx, h_ty, t, BinderInfo::Default);
        let t = a.intern_forall(nx, beta_ty, t, BinderInfo::Default);
        let t = a.intern_forall(nx, rel_ty, t, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Quot {
        name: quot_lift_n,
        level_params: Box::new([nu, nv]),
        ty: quot_lift_ty,
        kind: QuotKind::Lift,
    });
    a.push_decl(Decl::Quot {
        name: quot_ind_n,
        level_params: Box::new([nu]),
        ty: quot_ind_ty,
        kind: QuotKind::Ind,
    });

    // 3. Computable decimal encoder: `mul10 n = 10*n`, `encode3 x y z = 100*x + 10*y + z`,
    //    `encode1 x = 10*x + 1`, plus a deferred `wrapped_quot := Quot.mk Nat (Eq Nat) 3`.
    let mk_add = |a: &mut GlobalArena, x, y| {
        let t = a.intern_app(add_c, x);
        a.intern_app(t, y)
    };
    let mul10_n = a.intern_name_str(NameId::ANONYMOUS, "mul10");
    let mul10_c = a.intern_const(mul10_n, &[]);
    let mul10_val = {
        let n2 = mk_add(&mut a, b0, b0);
        let n4 = mk_add(&mut a, n2, n2);
        let n8 = mk_add(&mut a, n4, n4);
        let n10 = mk_add(&mut a, n8, n2);
        a.intern_lam(nx, nat_c, n10, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: mul10_n,
        level_params: Box::new([]),
        ty: succ_ty,
        val: mul10_val,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([mul10_n]),
    });

    let enc3_n = a.intern_name_str(NameId::ANONYMOUS, "encode3");
    let enc3_ty = {
        let t = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let t = a.intern_forall(nx, nat_c, t, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    let enc3_val = {
        // fun x y z => 100*x + 10*y + z  (x = b2, y = b1, z = b0)
        let x10 = a.intern_app(mul10_c, b2);
        let x100 = a.intern_app(mul10_c, x10);
        let y10 = a.intern_app(mul10_c, b1);
        let xy = mk_add(&mut a, x100, y10);
        let xyz = mk_add(&mut a, xy, b0);
        let t = a.intern_lam(nx, nat_c, xyz, BinderInfo::Default);
        let t = a.intern_lam(nx, nat_c, t, BinderInfo::Default);
        a.intern_lam(nx, nat_c, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: enc3_n,
        level_params: Box::new([]),
        ty: enc3_ty,
        val: enc3_val,
        hints: ReducibilityHints::Regular(3),
        safety: DefinitionSafety::Safe,
        all: Box::new([enc3_n]),
    });

    let enc1_n = a.intern_name_str(NameId::ANONYMOUS, "encode1");
    let lit1 = a.intern_nat_u64(1);
    let enc1_val = {
        let x10 = a.intern_app(mul10_c, b0);
        let body = mk_add(&mut a, x10, lit1);
        a.intern_lam(nx, nat_c, body, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: enc1_n,
        level_params: Box::new([]),
        ty: succ_ty,
        val: enc1_val,
        hints: ReducibilityHints::Regular(3),
        safety: DefinitionSafety::Safe,
        all: Box::new([enc1_n]),
    });

    let rep_val = 3u64;
    let trail_b = 5u64;
    let trail_c = 7u64;
    let expected_357 = 100 * rep_val + 10 * trail_b + trail_c;
    assert_eq!(expected_357, 357);

    let eq_nat = {
        let e1 = a.intern_const(eq_n, &[l1]);
        a.intern_app(e1, nat_c)
    };
    let quot_nat = {
        let q1 = a.intern_const(quot_n, &[l1]);
        let q2 = a.intern_app(q1, nat_c);
        a.intern_app(q2, eq_nat)
    };
    let lit3 = a.intern_nat_u64(rep_val);
    let wrapped_quot_rhs = {
        let mk1 = a.intern_const(quot_mk_n, &[l1]);
        let m1 = a.intern_app(mk1, nat_c);
        let m2 = a.intern_app(m1, eq_nat);
        a.intern_app(m2, lit3)
    };
    let wrapped_n = a.intern_name_str(NameId::ANONYMOUS, "wrapped_quot");
    a.push_decl(Decl::Definition {
        name: wrapped_n,
        level_params: Box::new([]),
        ty: quot_nat,
        val: wrapped_quot_rhs,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([wrapped_n]),
    });

    a.finalize_readonly();

    // Verify fixture passes full kernel type-checking!
    let (outcome, _) = crate::check_arena_v2(&a, crate::decl::CheckConfig::default());
    assert!(
        matches!(outcome, crate::types::KernelOutcome::Accepted),
        "compute Quot.lift fixture must pass full kernel check, got {outcome:?}"
    );

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    assert!(prim.nat_canonical);
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;
    let sentinel = NUM_TAG | 9_999;

    // Path 1: Ready `Cell::Quot` direct dispatch with 2 trailing args `[b=5, c=7]` and stack sentinel.
    {
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        let q_ready = m
            .alloc(Cell::Quot(quot_mk_n.0, NUM_TAG | (rep_val as u32)))
            .unwrap();
        m.s.args.push(sentinel);
        m.base = 1;
        // Reverse-order argument stack: bottom `[sentinel, c, b, q, resp, f, B, R, A]` top.
        m.s.args.extend_from_slice(&[
            NUM_TAG | (trail_c as u32),
            NUM_TAG | (trail_b as u32),
            q_ready,
            0,
            SYM_TAG | enc3_n.0,
            0,
            0,
            0,
        ]);
        let ctrl = m.dispatch_const::<false>(quot_lift_n.0).unwrap();
        assert!(
            m.s.frames.is_empty(),
            "ready Cell::Quot must dispatch directly without pushing Need::Quot"
        );
        assert_eq!(
            m.s.args,
            vec![
                sentinel,
                NUM_TAG | (trail_c as u32),
                NUM_TAG | (trail_b as u32),
                NUM_TAG | (rep_val as u32),
            ],
            "direct dispatch must leave [sentinel, trailing_c, trailing_b, rep] in exact reverse order"
        );
        assert!(matches!(ctrl, Control::Atom(x) if x == (SYM_TAG | enc3_n.0)));
        let res = m.drive::<false>(ctrl).unwrap();
        assert_eq!(m.as_u64(res), Some(expected_357));
        assert_eq!(m.base, 1);
        assert_eq!(
            m.s.args,
            vec![sentinel],
            "outer sentinel below base must never be consumed"
        );
    }

    // Path 2: Deferred `Cell::Thunk` -> `Need::Quot` continuation with 2 trailing args and sentinel.
    {
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        let q_thunk = m.alloc(Cell::Thunk(wrapped_quot_rhs.0, 0)).unwrap();
        m.s.args.push(sentinel);
        m.base = 1;
        m.s.args.extend_from_slice(&[
            NUM_TAG | (trail_c as u32),
            NUM_TAG | (trail_b as u32),
            q_thunk,
            0,
            SYM_TAG | enc3_n.0,
            0,
            0,
            0,
        ]);
        let ctrl = m.dispatch_const::<false>(quot_lift_n.0).unwrap();
        assert_eq!(
            m.s.frames.len(),
            1,
            "deferred major premise must push exactly one Need::Quot continuation frame"
        );
        assert!(matches!(m.s.frames[0].need, Need::Quot));
        assert_eq!(m.s.frames[0].base, 1);
        assert_eq!(m.base, 4);
        assert_eq!(
            m.s.args,
            vec![
                sentinel,
                NUM_TAG | (trail_c as u32),
                NUM_TAG | (trail_b as u32),
                SYM_TAG | enc3_n.0,
            ],
            "before forcing q_thunk, stack must hold [sentinel, c, b, f]"
        );
        assert!(matches!(ctrl, Control::Atom(x) if x == q_thunk));
        let res = m.drive::<false>(ctrl).unwrap();
        assert_eq!(m.as_u64(res), Some(expected_357));
        assert!(m.s.frames.is_empty());
        assert_eq!(m.base, 1);
        assert_eq!(
            m.s.args,
            vec![sentinel],
            "Need::Quot continuation must restore base and preserve outer sentinel"
        );
    }

    // Path 3: 0 trailing args on both direct and deferred paths (`encode1 3 == 31`) +
    //         under-saturated (`arity <= 5`) cleanly bails with `None`.
    for deferred in [false, true] {
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        let q = if deferred {
            m.alloc(Cell::Thunk(wrapped_quot_rhs.0, 0)).unwrap()
        } else {
            m.alloc(Cell::Quot(quot_mk_n.0, NUM_TAG | (rep_val as u32)))
                .unwrap()
        };
        m.s.args.push(sentinel);
        m.base = 1;
        m.s.args
            .extend_from_slice(&[q, 0, SYM_TAG | enc1_n.0, 0, 0, 0]);
        let ctrl = m.dispatch_const::<false>(quot_lift_n.0).unwrap();
        assert_eq!(m.s.frames.len(), usize::from(deferred));
        let res = m.drive::<false>(ctrl).unwrap();
        assert_eq!(m.as_u64(res), Some(10 * rep_val + 1));
        assert_eq!(m.s.args, vec![sentinel]);
    }

    {
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        m.s.args
            .extend_from_slice(&[0, SYM_TAG | enc1_n.0, 0, 0, 0]); // only 5 args (missing major)
        assert!(m.dispatch_const::<false>(quot_lift_n.0).is_none());
    }

    // Path 4: `QuotKind::Ind` (`pos = 4`, 5 args `[q, f, B, R, A]` + 2 trailing args `[b, c]`)
    //         on both ready `Cell::Quot` and deferred `Cell::Thunk -> Need::Quot`, plus arity <= 4 bailout.
    for deferred in [false, true] {
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        let q = if deferred {
            m.alloc(Cell::Thunk(wrapped_quot_rhs.0, 0)).unwrap()
        } else {
            m.alloc(Cell::Quot(quot_mk_n.0, NUM_TAG | (rep_val as u32)))
                .unwrap()
        };
        m.s.args.push(sentinel);
        m.base = 1;
        // Reverse-order stack for `Quot.ind`: `[sentinel, c, b, q, f, B, R, A]`.
        m.s.args.extend_from_slice(&[
            NUM_TAG | (trail_c as u32),
            NUM_TAG | (trail_b as u32),
            q,
            SYM_TAG | enc3_n.0,
            0,
            0,
            0,
        ]);
        let ctrl = m.dispatch_const::<false>(quot_ind_n.0).unwrap();
        assert_eq!(m.s.frames.len(), usize::from(deferred));
        let res = m.drive::<false>(ctrl).unwrap();
        assert_eq!(m.as_u64(res), Some(expected_357));
        assert_eq!(m.base, 1);
        assert_eq!(m.s.args, vec![sentinel]);
    }
    {
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        m.s.args.extend_from_slice(&[SYM_TAG | enc1_n.0, 0, 0, 0]); // only 4 args (missing major)
        assert!(m.dispatch_const::<false>(quot_ind_n.0).is_none());
    }

    // Path 5: `Need::Quot` non-Quot bailout when deferred major evaluates to a non-`Cell::Quot` value.
    {
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        let non_quot_thunk = m.alloc(Cell::Thunk(lit3.0, 0)).unwrap();
        m.s.args.push(sentinel);
        m.base = 1;
        m.s.args
            .extend_from_slice(&[non_quot_thunk, 0, SYM_TAG | enc1_n.0, 0, 0, 0]);
        let ctrl = m.dispatch_const::<false>(quot_lift_n.0).unwrap();
        assert_eq!(m.s.frames.len(), 1);
        assert!(matches!(m.s.frames[0].need, Need::Quot));
        assert!(
            m.drive::<false>(ctrl).is_none(),
            "Need::Quot must cleanly bail out with None on non-Quot major"
        );
    }
}

#[test]
fn v320_string_bytearray_compute_gc_disjoint_and_kright_wrapper() {
    use crate::types::{
        ind_flags, BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId,
        LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };

    let fx = build_k_compute_arena();
    let mut a = fx.arena;
    a.format_version = Some("3.2.0".into());

    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let u = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(u));
    let su = a.intern_sort(lu);
    let prop = a.intern_sort(l0);
    let type0 = a.intern_sort(l1);
    let nat_c = a.intern_const(fx.nat, &[]);
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");

    // Minimal `List`, `Array`, `UInt8`, `UInt8.ofNat`, `ByteArray`, `ByteArray.{mk,rec,size,getAsNat!}`,
    // `ByteArray.IsValidUTF8`, `String`, `String.ofByteArray`, plus `Pair2` (2 data fields) and `IdxWrap` (indexed).
    let list_n = a.intern_name_str(NameId::ANONYMOUS, "List");
    let nil_n = a.intern_name_str(list_n, "nil");
    let cons_n = a.intern_name_str(list_n, "cons");
    let list_rec_n = a.intern_name_str(list_n, "rec");
    let list_u = a.intern_const(list_n, &[lu]);
    let list_u_b0 = a.intern_app(list_u, b0);
    let list_ty = a.intern_forall(nx, su, su, BinderInfo::Default);
    let nil_ty = a.intern_forall(nx, su, list_u_b0, BinderInfo::Implicit);
    let cons_ty = {
        let l1_b1 = a.intern_app(list_u, b1);
        let l2 = a.intern_app(list_u, b2);
        let t1 = a.intern_forall(nx, l1_b1, l2, BinderInfo::Default);
        let t2 = a.intern_forall(nx, b0, t1, BinderInfo::Default);
        a.intern_forall(nx, su, t2, BinderInfo::Implicit)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: list_n,
            level_params: Box::new([u]),
            ty: list_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([list_n]),
            ctors: Box::new([nil_n, cons_n]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: nil_n,
                level_params: Box::new([u]),
                ty: nil_ty,
                indep_ind: list_n,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: cons_n,
                level_params: Box::new([u]),
                ty: cons_ty,
                indep_ind: list_n,
                cidx: 1,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: list_rec_n,
            level_params: Box::new([u]),
            ty: type0,
            all: Box::new([list_n]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::default(),
            k: false,
            is_unsafe: false,
        }],
    );

    let array_n = a.intern_name_str(NameId::ANONYMOUS, "Array");
    let array_mk_n = a.intern_name_str(array_n, "mk");
    let array_rec_n = a.intern_name_str(array_n, "rec");
    let array_u = a.intern_const(array_n, &[lu]);
    let array_mk_ty = {
        let ret = a.intern_app(array_u, b1);
        let t = a.intern_forall(nx, list_u_b0, ret, BinderInfo::Default);
        a.intern_forall(nx, su, t, BinderInfo::Implicit)
    };
    a.set_ind_v320_flags(
        array_n,
        ind_flags::HAS_PROJECTIONS | ind_flags::HAS_ETA | ind_flags::HAS_LARGE_ELIM,
    );
    a.push_inductive_block(
        vec![InductiveInfo {
            name: array_n,
            level_params: Box::new([u]),
            ty: list_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([array_n]),
            ctors: Box::new([array_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: array_mk_n,
            level_params: Box::new([u]),
            ty: array_mk_ty,
            indep_ind: array_n,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: array_rec_n,
            level_params: Box::new([u]),
            ty: type0,
            all: Box::new([array_n]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::default(),
            k: false,
            is_unsafe: false,
        }],
    );

    let uint8_n = a.intern_name_str(NameId::ANONYMOUS, "UInt8");
    let uint8_of_nat_n = a.intern_name_str(uint8_n, "ofNat");
    let uint8_c = a.intern_const(uint8_n, &[]);
    a.push_decl(Decl::Axiom {
        name: uint8_n,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    let uint8_of_nat_ty = a.intern_forall(nx, nat_c, uint8_c, BinderInfo::Default);
    a.push_decl(Decl::Axiom {
        name: uint8_of_nat_n,
        level_params: Box::default(),
        ty: uint8_of_nat_ty,
        is_unsafe: false,
    });

    let ba_n = a.intern_name_str(NameId::ANONYMOUS, "ByteArray");
    let ba_mk_n = a.intern_name_str(ba_n, "mk");
    let ba_rec_n = a.intern_name_str(ba_n, "rec");
    let ba_size_n = a.intern_name_str(ba_n, "size");
    let ba_get_n = a.intern_name_str(ba_n, "getAsNat!");
    let ba_is_utf8_n = a.intern_name_str(ba_n, "IsValidUTF8");
    let ba_c = a.intern_const(ba_n, &[]);
    let array_0 = a.intern_const(array_n, &[l0]);
    let array_u8 = a.intern_app(array_0, uint8_c);
    let ba_mk_ty = a.intern_forall(nx, array_u8, ba_c, BinderInfo::Default);
    let ba_rec_rhs = {
        let body = a.intern_app(b1, b0);
        let l_f = a.intern_lam(nx, array_u8, body, BinderInfo::Default);
        let l_min = a.intern_lam(nx, type0, l_f, BinderInfo::Default);
        a.intern_lam(nx, type0, l_min, BinderInfo::Default)
    };
    a.set_ind_v320_flags(
        ba_n,
        ind_flags::HAS_PROJECTIONS | ind_flags::HAS_ETA | ind_flags::HAS_LARGE_ELIM,
    );
    a.push_inductive_block(
        vec![InductiveInfo {
            name: ba_n,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([ba_n]),
            ctors: Box::new([ba_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: ba_mk_n,
            level_params: Box::default(),
            ty: ba_mk_ty,
            indep_ind: ba_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: ba_rec_n,
            level_params: Box::new([u]),
            ty: type0,
            all: Box::new([ba_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: ba_mk_n,
                nfields: 1,
                rhs: ba_rec_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Fallback `ByteArray.size` returns `777` and `ByteArray.getAsNat!` returns `888` when
    // applied to a non-literal `ByteArray.mk` so we can verify BOTH literal fast path and fallback!
    let n777 = a.intern_nat_u64(777);
    let n888 = a.intern_nat_u64(888);
    let ba_size_ty = a.intern_forall(nx, ba_c, nat_c, BinderInfo::Default);
    let ba_size_val = a.intern_lam(nx, ba_c, n777, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: ba_size_n,
        level_params: Box::default(),
        ty: ba_size_ty,
        val: ba_size_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([ba_size_n]),
    });
    let ba_get_ty = {
        let t = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        a.intern_forall(nx, ba_c, t, BinderInfo::Default)
    };
    let ba_get_val = {
        let inner = a.intern_lam(nx, nat_c, n888, BinderInfo::Default);
        a.intern_lam(nx, ba_c, inner, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: ba_get_n,
        level_params: Box::default(),
        ty: ba_get_ty,
        val: ba_get_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([ba_get_n]),
    });

    let ba_is_utf8_ty = a.intern_forall(nx, ba_c, prop, BinderInfo::Default);
    a.push_decl(Decl::Axiom {
        name: ba_is_utf8_n,
        level_params: Box::default(),
        ty: ba_is_utf8_ty,
        is_unsafe: false,
    });

    let str_n = a.intern_name_str(NameId::ANONYMOUS, "String");
    let str_of_ba_n = a.intern_name_str(str_n, "ofByteArray");
    let str_rec_n = a.intern_name_str(str_n, "rec");
    let str_c = a.intern_const(str_n, &[]);
    let ba_is_utf8_c = a.intern_const(ba_is_utf8_n, &[]);
    let utf8_b0 = a.intern_app(ba_is_utf8_c, b0);
    let str_of_ba_ty = {
        let t = a.intern_forall(nx, utf8_b0, str_c, BinderInfo::Default);
        a.intern_forall(nx, ba_c, t, BinderInfo::Default)
    };
    a.set_ind_v320_flags(
        str_n,
        ind_flags::HAS_PROJECTIONS | ind_flags::HAS_ETA | ind_flags::HAS_LARGE_ELIM,
    );
    a.push_inductive_block(
        vec![InductiveInfo {
            name: str_n,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([str_n]),
            ctors: Box::new([str_of_ba_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: str_of_ba_n,
            level_params: Box::default(),
            ty: str_of_ba_ty,
            indep_ind: str_n,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: str_rec_n,
            level_params: Box::new([u]),
            ty: type0,
            all: Box::new([str_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::default(),
            k: false,
            is_unsafe: false,
        }],
    );

    // 2-data-field struct `Pair2 (a b : Nat)` and indexed inductive `IdxWrap : Nat -> Type`
    // to verify generalized `nat_wrapper_fields` rejects multi-data-field and indexed ctors.
    let pair2_n = a.intern_name_str(NameId::ANONYMOUS, "Pair2");
    let pair2_mk_n = a.intern_name_str(pair2_n, "mk");
    let pair2_rec_n = a.intern_name_str(pair2_n, "rec");
    let pair2_c = a.intern_const(pair2_n, &[]);
    let pair2_mk_ty = {
        let t = a.intern_forall(nx, nat_c, pair2_c, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: pair2_n,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([pair2_n]),
            ctors: Box::new([pair2_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: pair2_mk_n,
            level_params: Box::default(),
            ty: pair2_mk_ty,
            indep_ind: pair2_n,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: pair2_rec_n,
            level_params: Box::new([u]),
            ty: type0,
            all: Box::new([pair2_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::default(),
            k: false,
            is_unsafe: false,
        }],
    );

    let idx_n = a.intern_name_str(NameId::ANONYMOUS, "IdxWrap");
    let idx_mk_n = a.intern_name_str(idx_n, "mk");
    let idx_rec_n = a.intern_name_str(idx_n, "rec");
    let idx_ty = a.intern_forall(nx, nat_c, type0, BinderInfo::Default);
    let idx_c = a.intern_const(idx_n, &[]);
    let idx_b0 = a.intern_app(idx_c, b0);
    let idx_mk_ty = a.intern_forall(nx, nat_c, idx_b0, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: idx_n,
            level_params: Box::default(),
            ty: idx_ty,
            num_params: 0,
            num_indices: 1,
            all: Box::new([idx_n]),
            ctors: Box::new([idx_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: idx_mk_n,
            level_params: Box::default(),
            ty: idx_mk_ty,
            indep_ind: idx_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: idx_rec_n,
            level_params: Box::new([u]),
            ty: type0,
            all: Box::new([idx_n]),
            num_params: 0,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: Box::default(),
            k: false,
            is_unsafe: false,
        }],
    );

    let e_str_hello = a.intern_str("hello");
    let e_str_world = a.intern_str("world");
    let e_ba_hello = a.intern_bytes(b"hello");
    let e_ba_other = a.intern_bytes(b"hell!");
    let _ = b2;
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    // Default `Primitives::new` certifies `ByteArray.{size,getAsNat!}` symbolically and MUST
    // reject our synthetic sentinel bodies (`777`/`888`).
    let prim_certified = Primitives::new(&view);
    assert_eq!(prim_certified.byte_array_size, 0);
    assert_eq!(prim_certified.byte_array_get_as_nat, 0);
    // Use `new_uncertified` below so we can distinguish the literal `Cell::Bytes` fast path
    // (`5` / byte values) from the `ByteArray.mk` non-literal delta fallback (`777` / `888`).
    let prim = Primitives::new_uncertified(&view);
    assert_eq!(prim.byte_array_size, ba_size_n.0);
    assert_eq!(prim.byte_array_get_as_nat, ba_get_n.0);
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new_for_compute(
        &view,
        &prim,
        &nats,
        limit,
        0,
        true,
        true,
        true,
        &mut scratch,
        false,
    );

    // 1. Lower `TAG_STR` & `TAG_BYTES` literals into `Data2(String.ofByteArray, Bytes, 0)` and `Bytes`.
    let str_hello = m
        .drive::<false>(Control::Code(e_str_hello.0, 0))
        .expect("v320 String literal lowers");
    let str_world = m
        .drive::<false>(Control::Code(e_str_world.0, 0))
        .expect("v320 String literal lowers");
    let ba_hello = m
        .drive::<false>(Control::Code(e_ba_hello.0, 0))
        .expect("v320 ByteArray literal lowers");
    let ba_other = m
        .drive::<false>(Control::Code(e_ba_other.0, 0))
        .expect("v320 ByteArray literal lowers");

    // `proj% String 0 "hello"` extracts `Cell::Bytes(si | ABS)` whose bytes equal `b"hello"`.
    let proj_hello = m
        .project_data_field_mut(str_hello, 0)
        .expect("proj% String 0");
    assert!(
        m.same_endpoint(proj_hello, ba_hello),
        "String UTF-8 bytes and identical raw ByteArray must match in same_endpoint"
    );
    assert!(!m.same_endpoint(proj_hello, ba_other));
    assert_eq!(m.disjoint(proj_hello, ba_hello, 64), DisjointStatus::Equal);
    assert_eq!(
        m.disjoint(proj_hello, ba_other, 64),
        DisjointStatus::Disjoint
    );
    assert_eq!(
        m.disjoint(str_hello, str_world, 64),
        DisjointStatus::Disjoint
    );

    // 2. `ByteArray.size`: literal ready, deferred thunk (`Need::ByteArraySize`), and `ByteArray.mk` fallback.
    m.s.args.push(proj_hello);
    let ctrl = m.dispatch_const::<false>(ba_size_n.0).unwrap();
    let sz = m.drive::<false>(ctrl).unwrap();
    assert_eq!(m.as_u64(sz), Some(5));

    let ba_thunk = m.alloc(Cell::Thunk(e_ba_hello.0, 0)).unwrap();
    m.s.args.push(ba_thunk);
    let ctrl = m.dispatch_const::<false>(ba_size_n.0).unwrap();
    assert_eq!(m.s.frames.len(), 1);
    assert!(matches!(m.s.frames[0].need, Need::ByteArraySize(_)));
    let sz_def = m.drive::<false>(ctrl).unwrap();
    assert_eq!(m.as_u64(sz_def), Some(5));

    let non_lit_ba = m.alloc(Cell::Data1(ba_mk_n.0, 0)).unwrap();
    m.s.args.push(non_lit_ba);
    let ctrl = m.dispatch_const::<false>(ba_size_n.0).unwrap();
    let sz_fb = m.drive::<false>(ctrl).unwrap();
    assert_eq!(m.as_u64(sz_fb), Some(777));

    // 3. `ByteArray.getAsNat!`: in-bounds, OOB, symbolic `Cell::Shifted` small index, deferred, & fallback.
    m.s.args.extend_from_slice(&[NUM_TAG | 4, ba_hello]);
    let ctrl = m.dispatch_const::<false>(ba_get_n.0).unwrap();
    let res_o = m.drive::<false>(ctrl).unwrap();
    assert_eq!(m.as_u64(res_o), Some(u64::from(b'o')));

    m.s.args.extend_from_slice(&[NUM_TAG | 99, ba_hello]);
    let ctrl = m.dispatch_const::<false>(ba_get_n.0).unwrap();
    let res_oob = m.drive::<false>(ctrl).unwrap();
    assert_eq!(m.as_u64(res_oob), Some(0));

    // Symbolic `Cell::Shifted(Big(1 << 100), 100) == 1`: must return `b'e'` (101), NOT OOB 0!
    let big_pow100 = m.bigint_ref(&(BigUint::one() << 100usize)).unwrap();
    let shifted_one = m.alloc(Cell::Shifted(big_pow100, 100)).unwrap();
    m.s.args.extend_from_slice(&[shifted_one, ba_hello]);
    let ctrl = m.dispatch_const::<false>(ba_get_n.0).unwrap();
    let res_shifted = m.drive::<false>(ctrl).unwrap();
    assert_eq!(m.as_u64(res_shifted), Some(u64::from(b'e')));

    // Deferred array thunk (`Need::ByteArrayGetArr`) + non-literal fallback (`888`).
    let ba_thunk2 = m.alloc(Cell::Thunk(e_ba_hello.0, 0)).unwrap();
    m.s.args.extend_from_slice(&[NUM_TAG, ba_thunk2]);
    let ctrl = m.dispatch_const::<false>(ba_get_n.0).unwrap();
    assert!(matches!(m.s.frames[0].need, Need::ByteArrayGetArr(_)));
    let res_def = m.drive::<false>(ctrl).unwrap();
    assert_eq!(m.as_u64(res_def), Some(u64::from(b'h')));

    m.s.args.extend_from_slice(&[NUM_TAG, non_lit_ba]);
    let ctrl = m.dispatch_const::<false>(ba_get_n.0).unwrap();
    let res_fb = m.drive::<false>(ctrl).unwrap();
    assert_eq!(m.as_u64(res_fb), Some(888));

    // 4. Lazy `proj% ByteArray 0` and `ByteArray.rec` decomposition into `Array.mk [UInt8.ofNat ..]`.
    let arr = m
        .project_data_field_mut(ba_hello, 0)
        .expect("proj% ByteArray 0 expands lazily");
    let Cell::Data1(c_arr, list_hd) = m.s.cells[arr as usize] else {
        panic!("expected Data1(Array.mk, list)");
    };
    assert_eq!(c_arr, array_mk_n.0);
    let Cell::Data2(c_cons, first_u8, _) = m.s.cells[list_hd as usize] else {
        panic!("expected non-empty byte list");
    };
    assert_eq!(c_cons, cons_n.0);
    let Cell::App(f_u8, arg_h) = m.s.cells[first_u8 as usize] else {
        panic!("expected UInt8.ofNat 104");
    };
    assert_eq!(f_u8, SYM_TAG | uint8_of_nat_n.0);
    assert_eq!(m.as_u64(arg_h), Some(u64::from(b'h')));

    let (rec_ctor, rec_fields) = m
        .decompose_rec_major(ba_hello)
        .expect("ByteArray.rec decomposes Cell::Bytes");
    assert_eq!(rec_ctor, ba_mk_n.0);
    assert_eq!(rec_fields.len(), 1);

    // 5. GC survival of `Cell::Bytes` and `Data2(String.ofByteArray, Bytes, 0)`.
    let Control::Atom(str_after_gc) = m.gc(Control::Atom(str_hello)).unwrap() else {
        panic!("expected Atom after GC");
    };
    let ba_after_gc = m.project_data_field_mut(str_after_gc, 0).unwrap();
    m.s.args.push(ba_after_gc);
    let ctrl = m.dispatch_const::<false>(ba_size_n.0).unwrap();
    let sz_gc = m.drive::<false>(ctrl).unwrap();
    assert_eq!(m.as_u64(sz_gc), Some(5));

    // 6. Generalized `nat_wrapper_fields` (`Need::KRight`):
    //    - Accepts `String.ofByteArray(b1, 0)` vs `String.ofByteArray(b2, 0)` (single non-Prop field).
    //    - Rejects 2-data-field `Pair2.mk` and indexed `IdxWrap.mk`.
    let b1 = m.build_bytes_literal(0).unwrap();
    let b2 = m.build_bytes_literal(1).unwrap();
    let sw1 = m.alloc(Cell::Data2(str_of_ba_n.0, b1, 0)).unwrap();
    let sw2 = m.alloc(Cell::Data2(str_of_ba_n.0, b2, 0)).unwrap();
    assert_eq!(m.nat_wrapper_fields(sw1, sw2), Some((b1, b2)));

    let p1 = m
        .alloc(Cell::Data2(pair2_mk_n.0, NUM_TAG | 1, NUM_TAG | 2))
        .unwrap();
    let p2 = m
        .alloc(Cell::Data2(pair2_mk_n.0, NUM_TAG | 1, NUM_TAG | 3))
        .unwrap();
    assert_eq!(
        m.nat_wrapper_fields(p1, p2),
        None,
        "2-data-field struct MUST NOT match single-data-field KRight wrapper"
    );

    let iw1 = m.alloc(Cell::Data1(idx_mk_n.0, NUM_TAG | 1)).unwrap();
    let iw2 = m.alloc(Cell::Data1(idx_mk_n.0, NUM_TAG | 2)).unwrap();
    assert_eq!(
        m.nat_wrapper_fields(iw1, iw2),
        None,
        "indexed inductive MUST NOT match KRight wrapper"
    );

    // 7. When `byte_array_expand_ok == false`, `expand_bytes_to_array` & `decompose_rec_major` fail closed.
    m.byte_array_expand_ok = false;
    assert!(m.project_data_field_mut(ba_after_gc, 0).is_none());
    assert!(m.decompose_rec_major(ba_after_gc).is_none());

    // 8. OOB `Big` / `Power(>=64)` / `Ones(>64)` short-circuit directly to `0` without `BigUint` copy,
    //    and partial applications (`ByteArray.size` arity 0, `ByteArray.getAsNat!` arity 1) fall through.
    let big_pow100_post_gc = m.bigint_ref(&(BigUint::one() << 100usize)).unwrap();
    let pow64 = m.alloc(Cell::Power(64)).unwrap();
    let ones65 = m.alloc(Cell::Ones(65)).unwrap();
    for oob_idx in [big_pow100_post_gc, pow64, ones65] {
        m.s.args.extend_from_slice(&[oob_idx, ba_after_gc]);
        let ctrl = m.dispatch_const::<false>(ba_get_n.0).unwrap();
        let res = m.drive::<false>(ctrl).unwrap();
        assert_eq!(m.as_u64(res), Some(0));
    }
    m.s.args.clear();
    m.s.frames.clear();
    let partial_sz = m.dispatch_const::<false>(ba_size_n.0).unwrap();
    assert!(m.s.frames.is_empty());
    assert!(matches!(partial_sz, Control::Atom(_) | Control::Code(..)));
    m.s.args.push(ba_after_gc);
    let partial_get = m.dispatch_const::<false>(ba_get_n.0).unwrap();
    assert!(m.s.frames.is_empty());
    assert_eq!(m.s.args.len(), 1);
    assert!(matches!(partial_get, Control::Code(..)));
    m.s.args.clear();
}

#[test]
fn v320_expand_bytes_to_array_rejects_axiom_ctors_and_disabled_projections() {
    use crate::arena::intern::GlobalArena;
    use crate::source::OwnedProgram;
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, InductiveInfo, LevelId, LevelNode, NameId, RecursorInfo,
    };
    use crate::{CheckPolicy, Primitives, SharedNaturals};

    for axiom_array_mk in [false, true] {
        let mut a = GlobalArena::new();
        a.format_version = Some("3.2.0".into());
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let l2 = a.intern_level(LevelNode::Succ(l1));
        let type0 = a.intern_sort(l1);
        let type1 = a.intern_sort(l2);
        let u = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(LevelNode::Param(u));
        let sort_u = a.intern_sort(lu);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);

        let nat_n = a.intern_name_str(NameId::ANONYMOUS, "Nat");
        let zero_n = a.intern_name_str(nat_n, "zero");
        let succ_n = a.intern_name_str(nat_n, "succ");
        let nat_rec_n = a.intern_name_str(nat_n, "rec");
        let nat_c = a.intern_const(nat_n, &[]);
        let nat_to_nat = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nat_n,
                level_params: Box::default(),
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
                    level_params: Box::default(),
                    ty: nat_c,
                    indep_ind: nat_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: succ_n,
                    level_params: Box::default(),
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
                level_params: Box::new([u]),
                ty: type0,
                all: Box::new([nat_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::default(),
                k: false,
                is_unsafe: false,
            }],
        );

        let uint8_n = a.intern_name_str(NameId::ANONYMOUS, "UInt8");
        let uint8_of_nat_n = a.intern_name_str(uint8_n, "ofNat");
        let uint8_c = a.intern_const(uint8_n, &[]);
        let nat_to_u8 = a.intern_forall(nx, nat_c, uint8_c, BinderInfo::Default);
        a.push_decl(Decl::Axiom {
            name: uint8_n,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: uint8_of_nat_n,
            level_params: Box::default(),
            ty: nat_to_u8,
            is_unsafe: false,
        });

        let list_n = a.intern_name_str(NameId::ANONYMOUS, "List");
        let nil_n = a.intern_name_str(list_n, "nil");
        let cons_n = a.intern_name_str(list_n, "cons");
        let list_rec_n = a.intern_name_str(list_n, "rec");
        let list_ty = a.intern_forall(nx, type0, type0, BinderInfo::Default);
        let list_c = a.intern_const(list_n, &[]);
        let list_b0 = a.intern_app(list_c, b0);
        let list_b1 = a.intern_app(list_c, b1);
        let nil_ty = a.intern_forall(nx, type0, list_b0, BinderInfo::Default);
        let cons_tail = a.intern_forall(nx, list_b1, list_b1, BinderInfo::Default);
        let cons_head = a.intern_forall(nx, b0, cons_tail, BinderInfo::Default);
        let cons_ty = a.intern_forall(nx, type0, cons_head, BinderInfo::Default);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: list_n,
                level_params: Box::new([u]),
                ty: list_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([list_n]),
                ctors: Box::new([nil_n, cons_n]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: nil_n,
                    level_params: Box::new([u]),
                    ty: nil_ty,
                    indep_ind: list_n,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: cons_n,
                    level_params: Box::new([u]),
                    ty: cons_ty,
                    indep_ind: list_n,
                    cidx: 1,
                    num_params: 1,
                    num_fields: 2,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: list_rec_n,
                level_params: Box::new([u]),
                ty: sort_u,
                all: Box::new([list_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::default(),
                k: false,
                is_unsafe: false,
            }],
        );

        let array_n = a.intern_name_str(NameId::ANONYMOUS, "Array");
        let array_mk_n = a.intern_name_str(array_n, "mk");
        let array_rec_n = a.intern_name_str(array_n, "rec");
        let arr_c = a.intern_const(array_n, &[]);
        let arr_ty = a.intern_forall(nx, type0, type0, BinderInfo::Default);
        let arr_b1 = a.intern_app(arr_c, b1);
        let arr_mk_inner = a.intern_forall(nx, list_b0, arr_b1, BinderInfo::Default);
        let arr_mk_ty = a.intern_forall(nx, type0, arr_mk_inner, BinderInfo::Default);
        if axiom_array_mk {
            // Case 1: `Array` & `Array.mk` are `Axiom` (valid under `validate_byte_array_expansion`,
            // but `expand_bytes_to_array` MUST refuse to fabricate `Cell::Data1(array_mk, ..)`).
            a.push_decl(Decl::Axiom {
                name: array_n,
                level_params: Box::new([u]),
                ty: arr_ty,
                is_unsafe: false,
            });
            a.push_decl(Decl::Axiom {
                name: array_mk_n,
                level_params: Box::new([u]),
                ty: arr_mk_ty,
                is_unsafe: false,
            });
        } else {
            a.push_inductive_block(
                vec![InductiveInfo {
                    name: array_n,
                    level_params: Box::new([u]),
                    ty: arr_ty,
                    num_params: 1,
                    num_indices: 0,
                    all: Box::new([array_n]),
                    ctors: Box::new([array_mk_n]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: array_mk_n,
                    level_params: Box::new([u]),
                    ty: arr_mk_ty,
                    indep_ind: array_n,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 1,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: array_rec_n,
                    level_params: Box::new([u]),
                    ty: type1,
                    all: Box::new([array_n]),
                    num_params: 1,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::default(),
                    k: false,
                    is_unsafe: false,
                }],
            );
        }

        let ba_n = a.intern_name_str(NameId::ANONYMOUS, "ByteArray");
        let ba_mk_n = a.intern_name_str(ba_n, "mk");
        let ba_rec_n = a.intern_name_str(ba_n, "rec");
        let ba_c = a.intern_const(ba_n, &[]);
        let arr_u8 = a.intern_app(arr_c, uint8_c);
        let ba_mk_ty = a.intern_forall(nx, arr_u8, ba_c, BinderInfo::Default);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: ba_n,
                level_params: Box::default(),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([ba_n]),
                ctors: Box::new([ba_mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ba_mk_n,
                level_params: Box::default(),
                ty: ba_mk_ty,
                indep_ind: ba_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: ba_rec_n,
                level_params: Box::new([u]),
                ty: type0,
                all: Box::new([ba_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::default(),
                k: false,
                is_unsafe: false,
            }],
        );
        // Case 2 (`!axiom_array_mk`): `ByteArray` is `Ind` with `has_projections == false`.
        // Case 1 (`axiom_array_mk`): `ByteArray` has projections enabled, so rejection must
        // come strictly from `array_mk` being an axiom rather than a constructor.
        if !axiom_array_mk {
            let ba_flags =
                crate::types::ind_flags::HAS_EXPLICIT_V320 | crate::types::ind_flags::HAS_ETA;
            a.set_ind_v320_flags(ba_n, ba_flags);
        } else {
            let ba_flags = crate::types::ind_flags::HAS_EXPLICIT_V320
                | crate::types::ind_flags::HAS_PROJECTIONS
                | crate::types::ind_flags::HAS_ETA;
            a.set_ind_v320_flags(ba_n, ba_flags);
        }
        let _ = a.intern_bytes(b"hi");
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new_uncertified(&view);
        let nats = SharedNaturals::default();
        let limit = view.decls.len() as u32;
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new_for_compute(
            &view,
            &prim,
            &nats,
            limit,
            0,
            true,
            true,
            true,
            &mut scratch,
            false,
        );
        let cell = m.build_bytes_literal(0).unwrap();
        assert!(
            m.project_data_field_mut(cell, 0).is_none(),
            "expand_bytes_to_array must fail closed (axiom_array_mk={axiom_array_mk})"
        );
    }
}

fn build_issue573_nat_rec_iterated_trans_fixture() -> (
    crate::arena::intern::GlobalArena,
    crate::types::NameId,
    crate::types::NameId,
    crate::types::NameId,
    crate::types::ExprId,
    crate::types::ExprId,
    crate::types::ExprId,
    crate::types::ExprId,
) {
    use crate::arena::intern::GlobalArena;
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };

    // Build a minimal canonical `Nat` + `Nat.rec` + canonical `Nat.add` AND a forged `ForgedAdd`
    // (defined as `λ a b => Nat.succ (Nat.add a b)`).
    let mut a = GlobalArena::new();
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let type0 = a.intern_sort(l1);
    let u = a.intern_name_str(NameId::ANONYMOUS, "u");
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);

    let nat_n = a.intern_name_str(NameId::ANONYMOUS, "Nat");
    let zero_n = a.intern_name_str(nat_n, "zero");
    let succ_n = a.intern_name_str(nat_n, "succ");
    let nat_rec_n = a.intern_name_str(nat_n, "rec");
    let nat_c = a.intern_const(nat_n, &[]);
    let zero_c = a.intern_const(zero_n, &[]);
    let succ_c = a.intern_const(succ_n, &[]);
    let lu = a.intern_level(LevelNode::Param(u));
    let nat_rec_u = a.intern_const(nat_rec_n, &[lu]);
    let nat_rec_c = a.intern_const(nat_rec_n, &[l1]);
    let nat_to_nat = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);

    // `Nat.rec` rule RHSs (Lean 4 `keep + fields` lambda form):
    //   zero: `λ m z s => z` (`b1`)
    //   succ: `λ m z s n => s n (Nat.rec.{u} m z s n)` (`b1 b0 (Nat.rec.{u} b3 b2 b1 b0)`)
    let r_zero_rhs = {
        let e = a.intern_lam(nx, nat_c, b1, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    let r_succ_rhs = {
        let rec_ih = a.intern_app(nat_rec_u, b3);
        let rec_ih = a.intern_app(rec_ih, b2);
        let rec_ih = a.intern_app(rec_ih, b1);
        let rec_ih = a.intern_app(rec_ih, b0);
        let s_n = a.intern_app(b1, b0);
        let s_n_ih = a.intern_app(s_n, rec_ih);
        let e = a.intern_lam(nx, nat_c, s_n_ih, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: nat_n,
            level_params: Box::default(),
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
                level_params: Box::default(),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: succ_n,
                level_params: Box::default(),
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
            level_params: Box::new([u]),
            ty: type0,
            all: Box::new([nat_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: zero_n,
                    nfields: 0,
                    rhs: r_zero_rhs,
                },
                RecursorRule {
                    ctor: succ_n,
                    nfields: 1,
                    rhs: r_succ_rhs,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Canonical `Nat.add := λ x y => Nat.rec (λ _ => Nat) x (λ _ ih => Nat.succ ih) y`.
    let add_n = a.intern_name_str(nat_n, "add");
    let add_ty = a.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);
    let add_val = {
        let mot = a.intern_lam(nx, nat_c, nat_c, BinderInfo::Default);
        let succ_ih = a.intern_app(succ_c, b0);
        let step_inner = a.intern_lam(nx, nat_c, succ_ih, BinderInfo::Default);
        let step = a.intern_lam(nx, nat_c, step_inner, BinderInfo::Default);
        let e = a.intern_app(nat_rec_c, mot);
        let e = a.intern_app(e, b1);
        let e = a.intern_app(e, step);
        let e = a.intern_app(e, b0);
        let e = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: add_n,
        level_params: Box::default(),
        ty: add_ty,
        val: add_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([add_n]),
    });
    let add_c = a.intern_const(add_n, &[]);

    // Forged binary op `ForgedAdd := λ x y => Nat.succ (Nat.add x y)` (must NOT fold as `Nat.add`).
    let forged_n = a.intern_name_str(NameId::ANONYMOUS, "ForgedAdd");
    let forged_val = {
        let app1 = a.intern_app(add_c, b1);
        let app2 = a.intern_app(app1, b0);
        let s = a.intern_app(succ_c, app2);
        let e = a.intern_lam(nx, nat_c, s, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: forged_n,
        level_params: Box::default(),
        ty: add_ty,
        val: forged_val,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([forged_n]),
    });
    let forged_c = a.intern_const(forged_n, &[]);

    let mot_fn = a.intern_lam(nx, nat_c, nat_to_nat, BinderInfo::Default);
    let step_k2 = {
        let inner = a.intern_app(b1, b0);
        let outer = a.intern_app(b1, inner);
        let e = a.intern_lam(nx, nat_c, outer, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_to_nat, e, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    let step_k3 = {
        let e1 = a.intern_app(b1, b0);
        let e2 = a.intern_app(b1, e1);
        let e3 = a.intern_app(b1, e2);
        let e = a.intern_lam(nx, nat_c, e3, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_to_nat, e, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };

    // 1. `g_succ 25 7 = 7 + 2^25 = 33_554_439` (impossible in 200 fuel without O(1) fold).
    let base_succ = {
        let body = a.intern_app(succ_c, b0);
        a.intern_lam(nx, nat_c, body, BinderInfo::Default)
    };
    let n25 = a.intern_nat_u64(25);
    let n7 = a.intern_nat_u64(7);
    let expr_succ = {
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, base_succ);
        let e = a.intern_app(e, step_k2);
        let e = a.intern_app(e, n25);
        a.intern_app(e, n7)
    };

    // 2. `g_add3_k3 10 5 = 5 + 3 * 3^10 = 177_152` (3-fold composition with `Nat.add #0 3`).
    let n3 = a.intern_nat_u64(3);
    let n10 = a.intern_nat_u64(10);
    let n5 = a.intern_nat_u64(5);
    let base_add3 = {
        let e1 = a.intern_app(add_c, b0);
        let e2 = a.intern_app(e1, n3);
        a.intern_lam(nx, nat_c, e2, BinderInfo::Default)
    };
    let expr_k3 = {
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, base_add3);
        let e = a.intern_app(e, step_k3);
        let e = a.intern_app(e, n10);
        a.intern_app(e, n5)
    };

    // 3. Forged base `λ a => ForgedAdd a 1` iterated 4 times on `0`:
    //    `ForgedAdd a 1 = a + 2`, so 2^4 = 16 applications MUST yield `32`, NOT `16`!
    let n1 = a.intern_nat_u64(1);
    let n4 = a.intern_nat_u64(4);
    let base_forged = {
        let e1 = a.intern_app(forged_c, b0);
        let e2 = a.intern_app(e1, n1);
        a.intern_lam(nx, nat_c, e2, BinderInfo::Default)
    };
    let expr_forged = {
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, base_forged);
        let e = a.intern_app(e, step_k2);
        let e = a.intern_app(e, n4);
        a.intern_app(e, zero_c)
    };

    // Canonical wrapper `GoodAddWrap := λ x y => Nat.add x y` (symbolically certified by `lookup_binary`).
    let good_wrap_n = a.intern_name_str(NameId::ANONYMOUS, "GoodAddWrap");
    let good_wrap_val = {
        let app1 = a.intern_app(add_c, b1);
        let app2 = a.intern_app(app1, b0);
        let e = a.intern_lam(nx, nat_c, app2, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: good_wrap_n,
        level_params: Box::default(),
        ty: add_ty,
        val: good_wrap_val,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([good_wrap_n]),
    });
    let good_wrap_c = a.intern_const(good_wrap_n, &[]);

    // 4. Certified wrapper `λ a => GoodAddWrap a 2` iterated 20 times on `3`:
    //    `lookup_binary(GoodAddWrap) == Some(Add)` -> folds to `3 + 2 * 2^20` in < 200 fuel.
    let n2 = a.intern_nat_u64(2);
    let n20 = a.intern_nat_u64(20);
    let base_good_wrap = {
        let e1 = a.intern_app(good_wrap_c, b0);
        let e2 = a.intern_app(e1, n2);
        a.intern_lam(nx, nat_c, e2, BinderInfo::Default)
    };
    let expr_good_wrap = {
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, base_good_wrap);
        let e = a.intern_app(e, step_k2);
        let e = a.intern_app(e, n20);
        a.intern_app(e, n3)
    };

    a.finalize_readonly();
    (
        a,
        add_n,
        forged_n,
        good_wrap_n,
        expr_succ,
        expr_k3,
        expr_good_wrap,
        expr_forged,
    )
}

#[test]
fn issue573_nat_rec_iterated_trans_fold_positive() {
    use crate::source::OwnedProgram;
    use crate::{CheckPolicy, Primitives, SharedNaturals};

    let (a, add_n, forged_n, good_wrap_n, expr_succ, expr_k3, expr_good_wrap, _) =
        build_issue573_nat_rec_iterated_trans_fixture();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new_uncertified(&view);
    assert_eq!(prim.nat_op(add_n.0), Some(crate::nat::NatOp::Add));
    assert_eq!(prim.nat_op(forged_n.0), None);
    assert_eq!(prim.nat_op(good_wrap_n.0), None);
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;
    let mut scratch = ComputeScratch::default();

    let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
    m.set_fuel(200);
    let r1 = m
        .drive::<false>(Control::Code(expr_succ.0, 0))
        .expect("g_succ 25 7 must fold in < 200 fuel");
    assert_eq!(m.as_u64(r1), Some(7 + (1u64 << 25)));

    let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
    m.set_fuel(200);
    let r2 = m
        .drive::<false>(Control::Code(expr_k3.0, 0))
        .expect("g_add3_k3 10 5 must fold in < 200 fuel");
    assert_eq!(m.as_u64(r2), Some(5 + 3 * 3u64.pow(10)));

    let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
    m.set_fuel(200);
    let r4 = m
        .drive::<false>(Control::Code(expr_good_wrap.0, 0))
        .expect("certified GoodAddWrap wrapper must fold in < 200 fuel");
    assert_eq!(m.as_u64(r4), Some(3 + 2 * (1u64 << 20)));
}

#[test]
fn issue573_nat_rec_iterated_trans_rejects_forged_add() {
    use crate::source::OwnedProgram;
    use crate::{CheckPolicy, Primitives, SharedNaturals};

    let (a, _, forged_n, _, _, _, _, expr_forged) = build_issue573_nat_rec_iterated_trans_fixture();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new_uncertified(&view);
    assert_eq!(prim.nat_op(forged_n.0), None);
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;
    let mut scratch = ComputeScratch::default();

    let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
    m.set_fuel(50_000);
    let r3 = m
        .drive::<false>(Control::Code(expr_forged.0, 0))
        .expect("forged add must still evaluate faithfully");
    assert_eq!(
        m.as_u64(r3),
        Some(32),
        "forged add MUST NOT fold as canonical Nat.add"
    );
}

#[test]
fn issue573_list_walk_and_len_cache_gc_soundness() {
    use crate::arena::intern::GlobalArena;
    use crate::source::OwnedProgram;
    use crate::types::{
        BinderInfo, ConstructorInfo, InductiveInfo, LevelId, LevelNode, NameId, RecursorInfo,
    };
    use crate::{CheckPolicy, Primitives, SharedNaturals};

    let mut a = GlobalArena::new();
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let type0 = a.intern_sort(l1);
    let u = a.intern_name_str(NameId::ANONYMOUS, "u");
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);

    let nat_n = a.intern_name_str(NameId::ANONYMOUS, "Nat");
    let zero_n = a.intern_name_str(nat_n, "zero");
    let succ_n = a.intern_name_str(nat_n, "succ");
    let nat_rec_n = a.intern_name_str(nat_n, "rec");
    let nat_c = a.intern_const(nat_n, &[]);
    let nat_to_nat = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: nat_n,
            level_params: Box::default(),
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
                level_params: Box::default(),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: succ_n,
                level_params: Box::default(),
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
            level_params: Box::new([u]),
            ty: type0,
            all: Box::new([nat_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::default(),
            k: false,
            is_unsafe: false,
        }],
    );

    let list_n = a.intern_name_str(NameId::ANONYMOUS, "List");
    let nil_n = a.intern_name_str(list_n, "nil");
    let cons_n = a.intern_name_str(list_n, "cons");
    let list_rec_n = a.intern_name_str(list_n, "rec");
    let list_ty = a.intern_forall(nx, type0, type0, BinderInfo::Default);
    let list_c = a.intern_const(list_n, &[]);
    let list_b0 = a.intern_app(list_c, b0);
    let list_b1 = a.intern_app(list_c, b1);
    let nil_ty = a.intern_forall(nx, type0, list_b0, BinderInfo::Default);
    let cons_tail = a.intern_forall(nx, list_b1, list_b1, BinderInfo::Default);
    let cons_head = a.intern_forall(nx, b0, cons_tail, BinderInfo::Default);
    let cons_ty = a.intern_forall(nx, type0, cons_head, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: list_n,
            level_params: Box::new([u]),
            ty: list_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([list_n]),
            ctors: Box::new([nil_n, cons_n]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: nil_n,
                level_params: Box::new([u]),
                ty: nil_ty,
                indep_ind: list_n,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: cons_n,
                level_params: Box::new([u]),
                ty: cons_ty,
                indep_ind: list_n,
                cidx: 1,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: list_rec_n,
            level_params: Box::new([u]),
            ty: type0,
            all: Box::new([list_n]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::default(),
            k: false,
            is_unsafe: false,
        }],
    );

    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);

    // Build `[0, 1, ..., 47]` and exercise `step_list_length`, `step_list_get`, and GC clearing.
    let mut list = DATA0_TAG | nil_n.0;
    for i in (0u32..48).rev() {
        list = m.alloc(Cell::Data2(cons_n.0, NUM_TAG | i, list)).unwrap();
    }
    let Control::Atom(len1) = m.step_list_length(list, 0).unwrap() else {
        panic!("expected immediate length");
    };
    assert_eq!(m.as_u64(len1), Some(48));
    // Second call hits `list_len_cache`.
    let Control::Atom(len2) = m.step_list_length(list, 0).unwrap() else {
        panic!("expected cached length");
    };
    assert_eq!(m.as_u64(len2), Some(48));

    for i in 0u32..48 {
        let Control::Atom(v) = m.step_list_get(list, i).unwrap() else {
            panic!("expected element {i}");
        };
        assert_eq!(m.as_u64(v), Some(u64::from(i)));
    }
    // After GC, caches MUST be cleared and `list` relocated cleanly.
    let Control::Atom(list_gc) = m.gc(Control::Atom(list)).unwrap() else {
        panic!("expected Atom after GC");
    };
    assert_eq!(m.s.list_walk_cache, [(0, 0, 0); 8]);
    assert_eq!(m.s.list_len_cache, [(0, 0); 8]);
    let Control::Atom(v47) = m.step_list_get(list_gc, 47).unwrap() else {
        panic!("expected element 47 post-GC");
    };
    assert_eq!(m.as_u64(v47), Some(47));
}

#[test]
fn issue573_nat_rec_iterated_trans_overflow_no_panic_or_stack_corruption() {
    use crate::arena::intern::GlobalArena;
    use crate::nat::MAX_BITS;
    use crate::source::{DeclKind, OwnedProgram};
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };
    use crate::{CheckPolicy, Primitives, SharedNaturals};

    // Build canonical `Nat`, `Nat.rec`, `Nat.add`, `Nat.sub`, `Nat.shiftLeft` so we can
    // exercise BOTH:
    //   (a) top-level `(fun d => Nat.rec ... (fun a => Nat.add a d) ... 2 0) (1 <<< (MAX_BITS - 1))`
    //       where `eval_nat_op(Mul, dt, mult)?` fails on `MAX_BITS` overflow;
    //   (b) nested frame (`base >= 4` / extra outer args on `self.s.args`) proving outer args are
    //       NEVER truncated or corrupted when `try_fold_nat_rec_iterated_trans` returns `None`.
    let mut a = GlobalArena::new();
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let type0 = a.intern_sort(l1);
    let u = a.intern_name_str(NameId::ANONYMOUS, "u");
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);

    let nat_n = a.intern_name_str(NameId::ANONYMOUS, "Nat");
    let zero_n = a.intern_name_str(nat_n, "zero");
    let succ_n = a.intern_name_str(nat_n, "succ");
    let nat_rec_n = a.intern_name_str(nat_n, "rec");
    let nat_c = a.intern_const(nat_n, &[]);
    let zero_c = a.intern_const(zero_n, &[]);
    let lu = a.intern_level(LevelNode::Param(u));
    let nat_rec_u = a.intern_const(nat_rec_n, &[lu]);
    let nat_rec_c = a.intern_const(nat_rec_n, &[l1]);
    let nat_to_nat = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat_bin_ty = a.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);

    let r_zero_rhs = {
        let e = a.intern_lam(nx, nat_c, b1, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    let r_succ_rhs = {
        let rec_ih = a.intern_app(nat_rec_u, b3);
        let rec_ih = a.intern_app(rec_ih, b2);
        let rec_ih = a.intern_app(rec_ih, b1);
        let rec_ih = a.intern_app(rec_ih, b0);
        let s_n = a.intern_app(b1, b0);
        let s_n_ih = a.intern_app(s_n, rec_ih);
        let e = a.intern_lam(nx, nat_c, s_n_ih, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: nat_n,
            level_params: Box::default(),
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
                level_params: Box::default(),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: succ_n,
                level_params: Box::default(),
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
            level_params: Box::new([u]),
            ty: type0,
            all: Box::new([nat_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: zero_n,
                    nfields: 0,
                    rhs: r_zero_rhs,
                },
                RecursorRule {
                    ctor: succ_n,
                    nfields: 1,
                    rhs: r_succ_rhs,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Register `Nat.add`, `Nat.sub`, `Nat.shiftLeft` as defs so `Primitives::new_uncertified`
    // recognizes all three `NatOp`s.
    let add_n = a.intern_name_str(nat_n, "add");
    let sub_n = a.intern_name_str(nat_n, "sub");
    let shl_n = a.intern_name_str(nat_n, "shiftLeft");
    let dummy_bin_val = {
        let e = a.intern_lam(nx, nat_c, b0, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    for dn in [add_n, sub_n, shl_n] {
        a.push_decl(Decl::Definition {
            name: dn,
            level_params: Box::default(),
            ty: nat_bin_ty,
            val: dummy_bin_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([dn]),
        });
    }
    let add_c = a.intern_const(add_n, &[]);
    let sub_c = a.intern_const(sub_n, &[]);
    let shl_c = a.intern_const(shl_n, &[]);

    let mot_nat = a.intern_lam(nx, nat_c, nat_c, BinderInfo::Default);
    let mot_fn = a.intern_lam(nx, nat_c, nat_to_nat, BinderInfo::Default);
    let step_k2 = {
        let inner = a.intern_app(b1, b0);
        let outer = a.intern_app(b1, inner);
        let e = a.intern_lam(nx, nat_c, outer, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_to_nat, e, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    // `fun a => Nat.add a d` (under `fun d => ...`, so `a = b0`, `d = b1`)
    let base_add_d_body = {
        let e1 = a.intern_app(add_c, b0);
        a.intern_app(e1, b1)
    };
    let base_add_d = a.intern_lam(nx, nat_c, base_add_d_body, BinderInfo::Default);
    let n1 = a.intern_nat_u64(1);
    let n2 = a.intern_nat_u64(2);
    let n42 = a.intern_nat_u64(42);
    let n_max_minus_1 = a.intern_nat_u64(MAX_BITS - 1);

    // `rec_d_2_0 := Nat.rec mot_fn (fun a => Nat.add a d) step_k2 2 0` (under `fun d => ...`)
    let rec_d_2_0 = {
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, base_add_d);
        let e = a.intern_app(e, step_k2);
        let e = a.intern_app(e, n2);
        a.intern_app(e, zero_c)
    };
    // `lam_d_rec := fun d : Nat => Nat.rec mot_fn (fun a => Nat.add a d) step_k2 2 0`
    let lam_d_rec = a.intern_lam(nx, nat_c, rec_d_2_0, BinderInfo::Default);

    // Pure `Control::Code` top-level expression that forces `d = 1 <<< (MAX_BITS - 1)` to WHNF
    // (`Cell::Power(MAX_BITS - 1)`) via `Nat.sub d d` BEFORE entering `Nat.rec`:
    // `(fun d => Nat.add (Nat.sub d d) (Nat.rec mot_fn (fun a => Nat.add a d) step_k2 2 0)) (1 <<< (MAX_BITS - 1))`
    let shl_huge = {
        let e = a.intern_app(shl_c, n1);
        a.intern_app(e, n_max_minus_1)
    };
    let top_code_expr = {
        let sub_d = a.intern_app(sub_c, b0);
        let force_d = a.intern_app(sub_d, b0);
        let add_f = a.intern_app(add_c, force_d);
        let body = a.intern_app(add_f, rec_d_2_0);
        let lam = a.intern_lam(nx, nat_c, body, BinderInfo::Default);
        a.intern_app(lam, shl_huge)
    };

    // Nested frame expression: outer `Nat.rec` pushes 4 args (`base = 4`) before forcing its major.
    // Put `outer_z = fun _ _ _ => 42` so that if `try_fold_nat_rec_iterated_trans` prematurely
    // truncated `self.s.args` and `reduce_rec` misread outer `minor_z` as inner `minor_succ`,
    // execution would corrupt the stack (or yield `42`) instead of bailing cleanly.
    let bogus_outer_z = {
        let e = a.intern_lam(nx, nat_c, n42, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    let outer_s = {
        let e = a.intern_lam(nx, nat_c, zero_c, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    let nested_code_expr = {
        let e = a.intern_app(nat_rec_c, mot_nat);
        let e = a.intern_app(e, bogus_outer_z);
        let e = a.intern_app(e, outer_s);
        a.intern_app(e, top_code_expr)
    };

    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new_uncertified(&view);
    assert_eq!(prim.nat_op(add_n.0), Some(crate::nat::NatOp::Add));
    assert_eq!(prim.nat_op(sub_n.0), Some(crate::nat::NatOp::Sub));
    assert_eq!(prim.nat_op(shl_n.0), Some(crate::nat::NatOp::Shl));
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;
    let mut scratch = ComputeScratch::default();

    // (a1) Top-level with pre-evaluated `Cell::Power(MAX_BITS - 1)` directly bound to `d`:
    // MUST return `None` cleanly (zero panic / SIGABRT).
    {
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        let d_pow = m.alloc(Cell::Power((MAX_BITS - 1) as u32)).unwrap();
        let lam_cell = m.alloc(Cell::Lam(rec_d_2_0.0, 0)).unwrap();
        let app = m.alloc(Cell::App(lam_cell, d_pow)).unwrap();
        assert_eq!(
            m.drive::<false>(Control::Atom(app)),
            None,
            "top-level MAX_BITS overflow in try_fold_nat_rec_iterated_trans must bail out cleanly without panicking"
        );
    }

    // (a2) Top-level pure `Control::Code` with `1 <<< (MAX_BITS - 1)` forced to WHNF:
    {
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        assert_eq!(
            m.drive::<false>(Control::Code(top_code_expr.0, 0)),
            None,
            "pure Control::Code 1 <<< (MAX_BITS - 1) overflow must bail out cleanly without panicking"
        );
    }

    // (b1) Direct `reduce_rec` with nested `base = 4` sentinel outer args:
    // proves `try_fold_nat_rec_iterated_trans` leaves `self.s.args` completely untouched on `None`
    // and `reduce_rec` falls back to the real inner `minor_succ` (`step_k2`), NEVER reading outer args.
    {
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        let DeclKind::Rec(nat_rec_ri) = view.get(nat_rec_n.0).unwrap().kind else {
            panic!("expected Nat.rec");
        };
        let d_pow = m.alloc(Cell::Power((MAX_BITS - 1) as u32)).unwrap();
        let z_env = m.alloc(Cell::Slot(d_pow, 0)).unwrap();
        let minor_zero = m.alloc(Cell::Lam(base_add_d_body.0, z_env)).unwrap();
        let minor_succ = m.drive::<false>(Control::Code(step_k2.0, 0)).unwrap();
        let mot_cell = m.drive::<false>(Control::Code(mot_fn.0, 0)).unwrap();

        let outer_sentinels = [NUM_TAG | 101, NUM_TAG | 102, NUM_TAG | 103, NUM_TAG | 104];
        m.s.args.clear();
        m.s.args.extend_from_slice(&outer_sentinels);
        m.base = 4;
        // Push the 4 `Nat.rec` args in stack order: `[major, minor_succ, minor_zero, motive]`.
        m.s.args.push(NUM_TAG | 2);
        m.s.args.push(minor_succ);
        m.s.args.push(minor_zero);
        m.s.args.push(mot_cell);

        let ctrl = m
            .reduce_rec(nat_rec_ri, NUM_TAG | 2)
            .expect("reduce_rec must cleanly fall back to normal Peano step");
        assert!(
            matches!(ctrl, Control::Atom(t) if t == minor_succ),
            "reduce_rec fallback must dispatch to inner minor_succ, NEVER an outer stack slot"
        );
        assert!(
            m.s.args.len() >= 4 && m.s.args[..4] == outer_sentinels,
            "outer args below base=4 MUST remain completely uncorrupted (got {:?})",
            m.s.args
        );
    }

    // (b2) End-to-end `drive::<false>` with nested outer `Nat.rec` (`base = 4`):
    {
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        assert_eq!(
            m.drive::<false>(Control::Code(nested_code_expr.0, 0)),
            None,
            "nested outer Nat.rec frame must bail cleanly and NEVER misread outer minor_z"
        );
        let _ = lam_d_rec;
    }
}

#[test]
fn issue573_nat_rec_iterated_trans_all_base_cases_and_reject_add_a_a() {
    use crate::arena::intern::GlobalArena;
    use crate::source::OwnedProgram;
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };
    use crate::{CheckPolicy, Primitives, SharedNaturals};

    let mut a = GlobalArena::new();
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let type0 = a.intern_sort(l1);
    let u = a.intern_name_str(NameId::ANONYMOUS, "u");
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);

    let nat_n = a.intern_name_str(NameId::ANONYMOUS, "Nat");
    let zero_n = a.intern_name_str(nat_n, "zero");
    let succ_n = a.intern_name_str(nat_n, "succ");
    let nat_rec_n = a.intern_name_str(nat_n, "rec");
    let nat_c = a.intern_const(nat_n, &[]);
    let zero_c = a.intern_const(zero_n, &[]);
    let lu = a.intern_level(LevelNode::Param(u));
    let nat_rec_u = a.intern_const(nat_rec_n, &[lu]);
    let nat_rec_c = a.intern_const(nat_rec_n, &[l1]);
    let nat_to_nat = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let nat_bin_ty = a.intern_forall(nx, nat_c, nat_to_nat, BinderInfo::Default);

    let r_zero_rhs = {
        let e = a.intern_lam(nx, nat_c, b1, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    let r_succ_rhs = {
        let rec_ih = a.intern_app(nat_rec_u, b3);
        let rec_ih = a.intern_app(rec_ih, b2);
        let rec_ih = a.intern_app(rec_ih, b1);
        let rec_ih = a.intern_app(rec_ih, b0);
        let s_n = a.intern_app(b1, b0);
        let s_n_ih = a.intern_app(s_n, rec_ih);
        let e = a.intern_lam(nx, nat_c, s_n_ih, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: nat_n,
            level_params: Box::default(),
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
                level_params: Box::default(),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: succ_n,
                level_params: Box::default(),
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
            level_params: Box::new([u]),
            ty: type0,
            all: Box::new([nat_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: zero_n,
                    nfields: 0,
                    rhs: r_zero_rhs,
                },
                RecursorRule {
                    ctor: succ_n,
                    nfields: 1,
                    rhs: r_succ_rhs,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    let add_n = a.intern_name_str(nat_n, "add");
    let succ_c = a.intern_const(succ_n, &[]);
    let add_val = {
        let mot = a.intern_lam(nx, nat_c, nat_c, BinderInfo::Default);
        let succ_ih = a.intern_app(succ_c, b0);
        let step_inner = a.intern_lam(nx, nat_c, succ_ih, BinderInfo::Default);
        let step = a.intern_lam(nx, nat_c, step_inner, BinderInfo::Default);
        let e = a.intern_app(nat_rec_c, mot);
        let e = a.intern_app(e, b1);
        let e = a.intern_app(e, step);
        let e = a.intern_app(e, b0);
        let e = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: add_n,
        level_params: Box::default(),
        ty: nat_bin_ty,
        val: add_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([add_n]),
    });
    let add_c = a.intern_const(add_n, &[]);

    let mot_fn = a.intern_lam(nx, nat_c, nat_to_nat, BinderInfo::Default);
    let step_k2 = {
        let inner = a.intern_app(b1, b0);
        let outer = a.intern_app(b1, inner);
        let e = a.intern_lam(nx, nat_c, outer, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_to_nat, e, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    let step_k3 = {
        let e1 = a.intern_app(b1, b0);
        let e2 = a.intern_app(b1, e1);
        let e3 = a.intern_app(b1, e2);
        let e = a.intern_lam(nx, nat_c, e3, BinderInfo::Default);
        let e = a.intern_lam(nx, nat_to_nat, e, BinderInfo::Default);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };

    let n1 = a.intern_nat_u64(1);
    let n2 = a.intern_nat_u64(2);
    let n3 = a.intern_nat_u64(3);
    let n4 = a.intern_nat_u64(4);
    let n5 = a.intern_nat_u64(5);
    let n6 = a.intern_nat_u64(6);
    let n7 = a.intern_nat_u64(7);
    let n10 = a.intern_nat_u64(10);
    let n15 = a.intern_nat_u64(15);
    let n20 = a.intern_nat_u64(20);
    let n99 = a.intern_nat_u64(99);

    // 1. Base case 0 (nested `NatTrans`):
    //    `inner_fn := Nat.rec mot_fn (fun a => Nat.succ a) step_k2 10` -> `Cell::NatTrans(1024)`.
    //    Then feed `inner_fn` (`Cell::NatTrans(1024)`) into outer `Nat.rec mot_fn b0 step_k2 15 7`
    //    and `Nat.rec mot_fn b0 step_k3 6 7`.
    let base_succ = {
        let body = a.intern_app(succ_c, b0);
        a.intern_lam(nx, nat_c, body, BinderInfo::Default)
    };
    let inner_nat_trans_fn = {
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, base_succ);
        let e = a.intern_app(e, step_k2);
        a.intern_app(e, n10)
    };
    let outer_from_b0_k2 = {
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, b0);
        let e = a.intern_app(e, step_k2);
        let e = a.intern_app(e, n15);
        a.intern_app(e, n7)
    };
    let outer_from_b0_k3 = {
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, b0);
        let e = a.intern_app(e, step_k3);
        let e = a.intern_app(e, n6);
        a.intern_app(e, n7)
    };

    // 2. Base case B `BVar(>=1)` — WHNF `dt` (`b1`) and deeper `b2`:
    //    `(fun d => Nat.rec mot_fn (fun a => Nat.add a d) step_k2 20 5) 7`
    let expr_bvar1_whnf = {
        let b_add = a.intern_app(add_c, b0);
        let b_body = a.intern_app(b_add, b1);
        let base = a.intern_lam(nx, nat_c, b_body, BinderInfo::Default);
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, base);
        let e = a.intern_app(e, step_k2);
        let e = a.intern_app(e, n20);
        let e = a.intern_app(e, n5);
        let lam = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        a.intern_app(lam, n7)
    };
    //    `(fun x y => Nat.rec mot_fn (fun a => Nat.add a x) step_k2 15 3) 6 99` (`dn.b() == 2`)
    let expr_bvar2_whnf = {
        let b_add = a.intern_app(add_c, b0);
        let b_body = a.intern_app(b_add, b2);
        let base = a.intern_lam(nx, nat_c, b_body, BinderInfo::Default);
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, base);
        let e = a.intern_app(e, step_k2);
        let e = a.intern_app(e, n15);
        let e = a.intern_app(e, n3);
        let lam_y = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        let lam_xy = a.intern_lam(nx, nat_c, lam_y, BinderInfo::Default);
        let app1 = a.intern_app(lam_xy, n6);
        a.intern_app(app1, n99)
    };

    // 3. Base case B `BVar(>=1)` — non-WHNF thunk `dt` + commutative `Nat.add d a` (`rhs_is_b0`):
    //    `(fun d => Nat.rec mot_fn (fun a => Nat.add d a) step_k2 20 5) (Nat.add 3 4)`
    let expr_bvar1_thunk = {
        let b_add = a.intern_app(add_c, b1);
        let b_body = a.intern_app(b_add, b0);
        let base = a.intern_lam(nx, nat_c, b_body, BinderInfo::Default);
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, base);
        let e = a.intern_app(e, step_k2);
        let e = a.intern_app(e, n20);
        let e = a.intern_app(e, n5);
        let lam = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        let add3 = a.intern_app(add_c, n3);
        let thunk_7 = a.intern_app(add3, n4);
        a.intern_app(lam, thunk_7)
    };

    // 4. Base case B compound `d_e` (`shifted_env = Cell::Slot(0, z_env)`):
    //    `(fun x => Nat.rec mot_fn (fun a => Nat.add a (Nat.add x 2)) step_k2 20 5) 4`
    let expr_compound_lhs = {
        let dx = a.intern_app(add_c, b1);
        let d_expr = a.intern_app(dx, n2);
        let b_add = a.intern_app(add_c, b0);
        let b_body = a.intern_app(b_add, d_expr);
        let base = a.intern_lam(nx, nat_c, b_body, BinderInfo::Default);
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, base);
        let e = a.intern_app(e, step_k2);
        let e = a.intern_app(e, n20);
        let e = a.intern_app(e, n5);
        let lam = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        a.intern_app(lam, n4)
    };
    //    Commutative compound `d_e`:
    //    `(fun x => Nat.rec mot_fn (fun a => Nat.add (Nat.add x 2) a) step_k2 20 5) 4`
    let expr_compound_rhs = {
        let dx = a.intern_app(add_c, b1);
        let d_expr = a.intern_app(dx, n2);
        let b_add = a.intern_app(add_c, d_expr);
        let b_body = a.intern_app(b_add, b0);
        let base = a.intern_lam(nx, nat_c, b_body, BinderInfo::Default);
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, base);
        let e = a.intern_app(e, step_k2);
        let e = a.intern_app(e, n20);
        let e = a.intern_app(e, n5);
        let lam = a.intern_lam(nx, nat_c, e, BinderInfo::Default);
        a.intern_app(lam, n4)
    };

    // 5. Rejection of `fun a => Nat.add a a` (no false fold: `f(a) = 2a`, `f^4(3) = 48`):
    let expr_add_a_a = {
        let b_add = a.intern_app(add_c, b0);
        let b_body = a.intern_app(b_add, b0);
        let base = a.intern_lam(nx, nat_c, b_body, BinderInfo::Default);
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, base);
        let e = a.intern_app(e, step_k2);
        let e = a.intern_app(e, n2);
        a.intern_app(e, n3)
    };
    //    And rejection of `fun a => Nat.add a (Nat.add a 1)` (`d_e` uses `b0`; `f(a) = 2a + 1`, `f^4(0) = 15`):
    let expr_add_a_dep = {
        let a_add = a.intern_app(add_c, b0);
        let a_plus_1 = a.intern_app(a_add, n1);
        let b_add = a.intern_app(add_c, b0);
        let b_body = a.intern_app(b_add, a_plus_1);
        let base = a.intern_lam(nx, nat_c, b_body, BinderInfo::Default);
        let e = a.intern_app(nat_rec_c, mot_fn);
        let e = a.intern_app(e, base);
        let e = a.intern_app(e, step_k2);
        let e = a.intern_app(e, n2);
        a.intern_app(e, zero_c)
    };

    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new_uncertified(&view);
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;
    let mut scratch = ComputeScratch::default();

    // 1. Base case 0 (nested `NatTrans`).
    {
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        m.set_fuel(200);
        let nt = m
            .drive::<false>(Control::Code(inner_nat_trans_fn.0, 0))
            .expect("inner Nat.rec must fold to Cell::NatTrans");
        assert!(
            matches!(m.s.cells[nt as usize], Cell::NatTrans(d) if m.as_u64(d) == Some(1024)),
            "expected Cell::NatTrans(1024)"
        );
        let env = m.alloc(Cell::Slot(nt, 0)).unwrap();
        m.set_fuel(200);
        let r_k2 = m
            .drive::<false>(Control::Code(outer_from_b0_k2.0, env))
            .expect("nested NatTrans (k=2) must fold in < 200 fuel");
        assert_eq!(m.as_u64(r_k2), Some(7 + (1024u64 << 15)));

        m.set_fuel(200);
        let r_k3 = m
            .drive::<false>(Control::Code(outer_from_b0_k3.0, env))
            .expect("nested NatTrans (k=3) must fold in < 200 fuel");
        assert_eq!(m.as_u64(r_k3), Some(7 + 1024u64 * 3u64.pow(6)));
    }

    // 2. Base case B `BVar(>=1)` WHNF paths (`b1` and `b2`).
    for (expr, expected, label) in [
        (expr_bvar1_whnf, 5 + 7 * (1u64 << 20), "BVar(1) WHNF"),
        (expr_bvar2_whnf, 3 + 6 * (1u64 << 15), "BVar(2) WHNF"),
        (
            expr_bvar1_thunk,
            5 + 7 * (1u64 << 20),
            "BVar(1) thunk + rhs_is_b0",
        ),
        (
            expr_compound_lhs,
            5 + 6 * (1u64 << 20),
            "compound d_e (lhs_is_b0)",
        ),
        (
            expr_compound_rhs,
            5 + 6 * (1u64 << 20),
            "compound d_e (rhs_is_b0)",
        ),
    ] {
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        m.set_fuel(200);
        let r = m
            .drive::<false>(Control::Code(expr.0, 0))
            .unwrap_or_else(|| panic!("{label} must fold in < 200 fuel"));
        assert_eq!(m.as_u64(r), Some(expected), "{label} value mismatch");
    }

    // 5. Reject `fun a => Nat.add a a` and `fun a => Nat.add a (Nat.add a 1)` (no false fold).
    for (expr, expected, label) in [
        (expr_add_a_a, 48u64, "fun a => Nat.add a a"),
        (expr_add_a_dep, 15u64, "fun a => Nat.add a (Nat.add a 1)"),
    ] {
        let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
        m.set_fuel(50_000);
        let r = m
            .drive::<false>(Control::Code(expr.0, 0))
            .unwrap_or_else(|| panic!("{label} must evaluate faithfully"));
        assert_eq!(
            m.as_u64(r),
            Some(expected),
            "{label} MUST NOT false-fold as a constant translation"
        );
    }
}

#[test]
fn ones_div_mod_and_sparse_masked_bitand_lru_exact() {
    use crate::types::{Decl, LevelId, LevelNode, NameId};

    let mut a = GlobalArena::new();
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nat_n = a.intern_name_str(NameId::ANONYMOUS, "Nat");
    a.push_decl(Decl::Axiom {
        name: nat_n,
        level_params: Box::new([]),
        ty: type0,
        is_unsafe: false,
    });
    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let prim = Primitives::new_uncertified(&view);
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);

    // 1. `Ones(k1) / Ones(k2)` and `Ones(k1) % Ones(k2)` exactness across all quotient/remainder shapes.
    let cases = [
        (0u32, 70u32),
        (100, 0),
        (70, 120),      // q = 0
        (70, 70),       // q = 1, r = 0
        (100, 70),      // q = 1, r = 30 < 64
        (200, 100),     // q = 2, r = 0
        (265, 130),     // q = 2, r = 5
        (264, 132),     // q = 2, r = 0
        (300, 180),     // q = 1, r = 120 >= 64 (Cell::Power(120))
        (781 * 5, 781), // GF(3) rep1 pattern: q = 5, r = 0
        (781 * 5 + 17, 781),
        (781 * 5 + 100, 781),
        (200, 65), // boundary k2 == 65
        (200, 64), // k2 < 65 fallback
    ];
    for (k1, k2) in cases {
        let c1 = m.alloc(Cell::Ones(k1)).unwrap();
        let c2 = m.alloc(Cell::Ones(k2)).unwrap();
        let b1 = (BigUint::from(1u64) << (k1 as usize)) - 1u64;
        let b2 = (BigUint::from(1u64) << (k2 as usize)) - 1u64;

        let q_cell = m.eval_nat_op(NatOp::Div, c1, c2).unwrap();
        let exp_q = if k2 == 0 {
            BigUint::default()
        } else {
            &b1 / &b2
        };
        assert_eq!(
            m.operand(q_cell).unwrap().as_ref(),
            &exp_q,
            "Ones({k1}) / Ones({k2}) mismatch"
        );

        let r_cell = m.eval_nat_op(NatOp::Mod, c1, c2).unwrap();
        let exp_r = if k2 == 0 { b1.clone() } else { &b1 % &b2 };
        assert_eq!(
            m.operand(r_cell).unwrap().as_ref(),
            &exp_r,
            "Ones({k1}) % Ones({k2}) mismatch"
        );
    }

    // 2. `try_sparse_masked_bitand` + `exact_gap` lazy refinement + >8-mask LRU eviction.
    // Build a 64+ limb sparse mask (`gap = 128`, 40 bits => 80 limbs >= 64 limbs).
    let mut mask_big = BigUint::default();
    for k in 0..40usize {
        mask_big |= BigUint::from(1u64) << (k * 128);
    }
    let mask_cell = m.bigint(mask_big.clone()).unwrap();

    // Build `src` with only EVERY SECOND mask bit set (so exact gap of `src & mask` is `256`,
    // even though `mask_min_gap` is `128`).
    let mut src_big = BigUint::default();
    for k in (0..40usize).step_by(2) {
        src_big |= BigUint::from(1u64) << (k * 128 + 37);
    }
    // Add dense noise at non-mask positions to ensure masking strips them cleanly.
    for limb in 0..85usize {
        src_big |= BigUint::from(0x5555_5555_0000_0000u64) << (limb * 64);
    }
    let src_cell = m.bigint(src_big.clone()).unwrap();
    let shifted_src = m.alloc(Cell::Shifted(src_cell, 37)).unwrap();
    let masked = m.eval_nat_op(NatOp::And, shifted_src, mask_cell).unwrap();
    let exp_masked = (&src_big >> 37usize) & &mask_big;
    assert_eq!(m.operand(masked).unwrap().as_ref(), &exp_masked);

    // Multiply `masked` (cached with `min_gap = 128, exact_gap = false`) by a 200-bit short
    // value (`128 < 200 <= 256`): triggers lazy `exact_gap` refinement to `256` and succeeds!
    let short200 = (BigUint::from(1u64) << 199usize) + BigUint::from(0x1234_5678_9abc_def1_u64);
    let short200_cell = m.bigint(short200.clone()).unwrap();
    let prod200 = m.eval_nat_op(NatOp::Mul, masked, short200_cell).unwrap();
    assert_eq!(
        m.operand(prod200).unwrap().as_ref(),
        &(&exp_masked * &short200)
    );

    // Multiply `masked` by a 300-bit short value (`300 > exact_gap = 256`): MUST NOT use
    // disjoint splice and MUST produce the exact overlapping product!
    let short300 = (BigUint::from(1u64) << 299usize)
        + (BigUint::from(0xffff_ffff_ffff_ffff_u64) << 128usize)
        + BigUint::from(0xffff_ffff_ffff_ffff_u64);
    let short300_cell = m.bigint(short300.clone()).unwrap();
    let prod300 = m.eval_nat_op(NatOp::Mul, masked, short300_cell).unwrap();
    assert_eq!(
        m.operand(prod300).unwrap().as_ref(),
        &(&exp_masked * &short300)
    );

    // 3. Push >8 distinct sparse results through the 8-slot LRU cache to verify eviction &
    //    `sparse_pos_scratch` recycling never corrupts cached bit positions.
    for extra_shift in 0..12u32 {
        let mut s_big = BigUint::default();
        for k in 0..40usize {
            if (k + extra_shift as usize).is_multiple_of(3) {
                s_big |= BigUint::from(1u64) << (k * 128 + extra_shift as usize);
            }
        }
        let s_cell = m.bigint(s_big.clone()).unwrap();
        let sh = m.alloc(Cell::Shifted(s_cell, extra_shift)).unwrap();
        let got = m.eval_nat_op(NatOp::And, sh, mask_cell).unwrap();
        let exp = (&s_big >> (extra_shift as usize)) & &mask_big;
        assert_eq!(
            m.operand(got).unwrap().as_ref(),
            &exp,
            "LRU sparse mask mismatch extra_shift={extra_shift}"
        );
        let p = m.eval_nat_op(NatOp::Mul, got, short200_cell).unwrap();
        assert_eq!(
            m.operand(p).unwrap().as_ref(),
            &(&exp * &short200),
            "LRU sparse mul mismatch extra_shift={extra_shift}"
        );
    }
    assert!(m.s.slab_sparse_cache.len() <= 8);
}

#[test]
fn template_eval_nat_op_num_fast_edges_and_can_bool_guard() {
    use crate::source::OwnedProgram;
    use crate::{CheckPolicy, Primitives, SharedNaturals};

    let mut fx = build_k_compute_arena();
    fx.arena.finalize_readonly();
    let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&fx.arena);
    let prim = Primitives::new_uncertified(&view);
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;
    let mut scratch = ComputeScratch::default();

    let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
    assert!(m.can_nat && m.can_bool);

    // Exact Lean 4 `Nat` inline semantics: div/mod by 0, saturating sub, bitwise, shifts.
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Div, NUM_TAG | 42, NUM_TAG),
        Some(NUM_TAG)
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Mod, NUM_TAG | 42, NUM_TAG),
        Some(NUM_TAG | 42)
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Div, NUM_TAG | 42, NUM_TAG | 5),
        Some(NUM_TAG | 8)
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Mod, NUM_TAG | 42, NUM_TAG | 5),
        Some(NUM_TAG | 2)
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Sub, NUM_TAG | 3, NUM_TAG | 10),
        Some(NUM_TAG)
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::And, NUM_TAG | 0b1101, NUM_TAG | 0b1011),
        Some(NUM_TAG | 0b1001)
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Or, NUM_TAG | 0b1100, NUM_TAG | 0b0011),
        Some(NUM_TAG | 0b1111)
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Xor, NUM_TAG | 0b1100, NUM_TAG | 0b1010),
        Some(NUM_TAG | 0b0110)
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Shr, NUM_TAG | 32, NUM_TAG | 3),
        Some(NUM_TAG | 4)
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Shr, NUM_TAG | ID_MASK, NUM_TAG | 30),
        Some(NUM_TAG)
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Shl, NUM_TAG | 3, NUM_TAG | 4),
        Some(NUM_TAG | 48)
    );

    // Overflow past `ID_MASK` (`(1 << 30) - 1`) MUST return `None` so callers fall back to `eval_nat_op`.
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Add, NUM_TAG | ID_MASK, NUM_TAG | 1),
        None
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Mul, NUM_TAG | (1 << 16), NUM_TAG | (1 << 16)),
        None
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Shl, NUM_TAG | 1, NUM_TAG | 30),
        None
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Pow, NUM_TAG | 2, NUM_TAG | 3),
        None
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Gcd, NUM_TAG | 12, NUM_TAG | 8),
        None
    );
    // Fallback `eval_nat_op` produces exact wide result on overflow.
    let ov_add = m
        .eval_nat_op(NatOp::Add, NUM_TAG | ID_MASK, NUM_TAG | 1)
        .unwrap();
    assert_eq!(m.as_u64(ov_add), Some(u64::from(ID_MASK) + 1));

    // `Beq` / `Ble` respect `can_bool` fail-closed guard.
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Beq, NUM_TAG | 7, NUM_TAG | 7),
        Some(DATA0_TAG | fx.btrue.0)
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Ble, NUM_TAG | 7, NUM_TAG | 6),
        Some(DATA0_TAG | prim.no)
    );
    m.can_bool = false;
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Beq, NUM_TAG | 7, NUM_TAG | 7),
        None,
        "Beq MUST fail closed when can_bool == false"
    );
    assert_eq!(
        m.eval_nat_op_num_fast(NatOp::Ble, NUM_TAG | 6, NUM_TAG | 7),
        None,
        "Ble MUST fail closed when can_bool == false"
    );
}

#[test]
fn template_try_dispatch_switch_fast_and_lam_fast_index() {
    use crate::source::OwnedProgram;
    use crate::{CheckPolicy, Primitives, SharedNaturals};

    let mut fx = build_k_compute_arena();
    fx.arena.finalize_readonly();
    let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&fx.arena);
    let prim = Primitives::new_uncertified(&view);
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);

    // Build a synthetic `TemplateStore` covering 2-arm (`Nat`), 3-arm (`Data1`/`Data2`/`Data`),
    // and strict-identity (`arms_len == 0`) switches.
    let mut store = TemplateStore::default();
    let c0 = fx.btrue.0;
    let c1 = fx.intro.0;
    let c2 = fx.fin_mk.0;
    let c3 = fx.quot_mk.0;
    store.arms.extend_from_slice(&[
        SwitchArm {
            ctor: prim.zero,
            fields: 0,
            field_dst_reg: 0,
            block: 10,
        },
        SwitchArm {
            ctor: prim.succ,
            fields: 1,
            field_dst_reg: 3,
            block: 11,
        },
        SwitchArm {
            ctor: c0,
            fields: 0,
            field_dst_reg: 0,
            block: 20,
        },
        SwitchArm {
            ctor: c1,
            fields: 1,
            field_dst_reg: 4,
            block: 21,
        },
        SwitchArm {
            ctor: c2,
            fields: 2,
            field_dst_reg: 5,
            block: 22,
        },
        SwitchArm {
            ctor: c3,
            fields: 3,
            field_dst_reg: 7,
            block: 23,
        },
    ]);
    let sw_nat = TemplateSwitch {
        major_reg: 0,
        cap_start: 0,
        cap_len: 0,
        arms_start: 0,
        arms_len: 2,
    };
    let sw_multi = TemplateSwitch {
        major_reg: 0,
        cap_start: 0,
        cap_len: 0,
        arms_start: 2,
        arms_len: 4,
    };
    let sw_strict = TemplateSwitch {
        major_reg: 2,
        cap_start: 0,
        cap_len: 0,
        arms_start: 99,
        arms_len: 0,
    };

    let mut regs = [0u32; MAX_TCO_REGS];
    // `NUM_TAG` 0 and >0
    assert_eq!(
        m.try_dispatch_switch_fast(&store, sw_nat, NUM_TAG, &mut regs),
        Some(10)
    );
    assert_eq!(
        m.try_dispatch_switch_fast(&store, sw_nat, NUM_TAG | 9, &mut regs),
        Some(11)
    );
    assert_eq!(regs[3], NUM_TAG | 8);

    // `DATA0_TAG`, `Data1`, `Data2`, `Data` (3 fields stored reversed in `packed`)
    assert_eq!(
        m.try_dispatch_switch_fast(&store, sw_multi, DATA0_TAG | c0, &mut regs),
        Some(20)
    );
    let d1 = m.alloc(Cell::Data1(c1, NUM_TAG | 77)).unwrap();
    assert_eq!(
        m.try_dispatch_switch_fast(&store, sw_multi, d1, &mut regs),
        Some(21)
    );
    assert_eq!(regs[4], NUM_TAG | 77);

    let d2 = m
        .alloc(Cell::Data2(c2, NUM_TAG | 11, NUM_TAG | 22))
        .unwrap();
    assert_eq!(
        m.try_dispatch_switch_fast(&store, sw_multi, d2, &mut regs),
        Some(22)
    );
    assert_eq!((regs[5], regs[6]), (NUM_TAG | 11, NUM_TAG | 22));

    let f3 = Fields::append(
        &mut m.s.packed,
        &[NUM_TAG | 300, NUM_TAG | 200, NUM_TAG | 100],
    )
    .unwrap();
    let d3 = m.alloc(Cell::Data(c3, f3)).unwrap();
    assert_eq!(
        m.try_dispatch_switch_fast(&store, sw_multi, d3, &mut regs),
        Some(23)
    );
    assert_eq!(
        (regs[7], regs[8], regs[9]),
        (NUM_TAG | 100, NUM_TAG | 200, NUM_TAG | 300)
    );

    // Strict-identity (`arms_len == 0`) accepts `NUM_TAG` and rejects `Cell::Wide`.
    assert_eq!(
        m.try_dispatch_switch_fast(&store, sw_strict, NUM_TAG | 55, &mut regs),
        Some(99)
    );
    assert_eq!(regs[2], NUM_TAG | 55);
    let wide = m.alloc(Cell::Wide(1u64 << 40)).unwrap();
    assert_eq!(
        m.try_dispatch_switch_fast(&store, sw_strict, wide, &mut regs),
        None
    );
    assert_eq!(regs[2], NUM_TAG | 55);
    assert_eq!(
        m.try_dispatch_switch_fast(&store, sw_nat, wide, &mut regs),
        None
    );

    // `TemplateStore::lam_fast_index`: insert, hit, uncompilable, collision fallback, clear.
    let dummy_def = CompiledDef {
        arity: 1,
        min_limit: 0,
        entry_block: 0,
        need_can_nat: false,
        need_can_bool: false,
        need_string_canonical: false,
        need_byte_array_valid: false,
        memoizable: false,
    };
    let id_a = store.insert_compiled_lam(100, 2, dummy_def);
    assert!(matches!(
        store.lookup_lam(100, 2),
        TemplateLookup::Compiled(id) if id == id_a
    ));
    assert!(matches!(store.lookup_lam(100, 3), TemplateLookup::Unknown));
    store.mark_uncompilable_lam(200, 1);
    assert!(matches!(
        store.lookup_lam(200, 1),
        TemplateLookup::Uncompilable
    ));
    // Force a direct-mapped slot collision and verify fallback to `lam_by_body` stays exact.
    let target_slot = TemplateStore::lam_fast_slot(100, 2);
    let mut collider = 101u32;
    while TemplateStore::lam_fast_slot(collider, 2) != target_slot {
        collider += 1;
    }
    let id_b = store.insert_compiled_lam(collider, 2, dummy_def);
    assert!(matches!(
        store.lookup_lam(collider, 2),
        TemplateLookup::Compiled(id) if id == id_b
    ));
    assert!(matches!(
        store.lookup_lam(100, 2),
        TemplateLookup::Compiled(id) if id == id_a
    ));
    store.clear();
    assert!(matches!(store.lookup_lam(100, 2), TemplateLookup::Unknown));
    assert!(matches!(store.lookup_lam(200, 1), TemplateLookup::Unknown));
}

#[test]
fn template_idem_lam_erased_lam_thunk_entry_and_uncacheable_cooldown() {
    use super::template::{CompileOutcome, EnterTarget, TemplateExit};
    use crate::source::OwnedProgram;
    use crate::types::{BinderInfo, Decl, DefinitionSafety, LevelId, NameId, ReducibilityHints};
    use crate::{CheckPolicy, Primitives, SharedNaturals};

    let mut fx = build_k_compute_arena();
    let a = &mut fx.arena;
    let l0 = LevelId::ZERO;
    let prop = a.intern_sort(l0);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let nat_c = a.intern_const(fx.nat, &[]);
    let add_c = a.intern_const(fx.nat_add, &[]);
    let true_c = a.intern_const(fx.btrue, &[]);
    let n1 = a.intern_nat_u64(1);

    // Proof theorem `proof_erased : Nat -> True` (not a rec major -> erased!).
    let pf_thm_n = a.intern_name_str(NameId::ANONYMOUS, "proof_erased");
    let pf_thm_ty = a.intern_forall(nx, nat_c, prop, BinderInfo::Default);
    let intro_c = a.intern_const(fx.intro, &[]);
    let pf_thm_val = a.intern_lam(nx, nat_c, intro_c, BinderInfo::Default);
    a.push_decl(Decl::Theorem {
        name: pf_thm_n,
        level_params: Box::default(),
        ty: pf_thm_ty,
        val: pf_thm_val,
        all: Box::new([pf_thm_n]),
    });
    let pf_thm_c = a.intern_const(pf_thm_n, &[]);

    // `wrap_idem (f : Nat -> Prop -> Nat) := Fin.mk 0 (λ x h => f x (proof_erased x)) 0`
    // (wrapped in `Fin.mk` so top-level `compile` has `arity = 1` and compiles the inner lambda
    // via `TemplateOp::Lam` with `idem_tag != 0`!)
    let fn_ty = {
        let p_to_nat = a.intern_forall(nx, prop, nat_c, BinderInfo::Default);
        a.intern_forall(nx, nat_c, p_to_nat, BinderInfo::Default)
    };
    let fin_mk_c = a.intern_const(fx.fin_mk, &[]);
    let n0 = a.intern_nat_u64(0);
    let wrap_idem_n = a.intern_name_str(NameId::ANONYMOUS, "wrap_idem");
    let wrap_idem_rhs = {
        let pf_x = a.intern_app(pf_thm_c, b1);
        let f_x = a.intern_app(b2, b1);
        let body = a.intern_app(f_x, pf_x);
        let l_h = a.intern_lam(nx, prop, body, BinderInfo::Default);
        let l_x = a.intern_lam(nx, nat_c, l_h, BinderInfo::Default);
        let b_1 = a.intern_app(fin_mk_c, n0);
        let b_2 = a.intern_app(b_1, l_x);
        let boxed = a.intern_app(b_2, n0);
        a.intern_lam(nx, fn_ty, boxed, BinderInfo::Default)
    };
    let wrap_idem_ty = a.intern_forall(nx, fn_ty, fn_ty, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: wrap_idem_n,
        level_params: Box::default(),
        ty: wrap_idem_ty,
        val: wrap_idem_rhs,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([wrap_idem_n]),
    });

    // `wrap_non_idem (f : Nat -> Prop -> Nat) := Fin.mk 0 (λ x h => f (Nat.add x 1) (proof_erased x)) 0`
    let wrap_non_idem_n = a.intern_name_str(NameId::ANONYMOUS, "wrap_non_idem");
    let wrap_non_idem_rhs = {
        let add_b1 = a.intern_app(add_c, b1);
        let x_plus_1 = a.intern_app(add_b1, n1);
        let pf_x = a.intern_app(pf_thm_c, b1);
        let f_x = a.intern_app(b2, x_plus_1);
        let body = a.intern_app(f_x, pf_x);
        let l_h = a.intern_lam(nx, prop, body, BinderInfo::Default);
        let l_x = a.intern_lam(nx, nat_c, l_h, BinderInfo::Default);
        let b_1 = a.intern_app(fin_mk_c, n0);
        let b_2 = a.intern_app(b_1, l_x);
        let boxed = a.intern_app(b_2, n0);
        a.intern_lam(nx, fn_ty, boxed, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: wrap_non_idem_n,
        level_params: Box::default(),
        ty: wrap_idem_ty,
        val: wrap_non_idem_rhs,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([wrap_non_idem_n]),
    });

    // `mk_erased_lam (n : Nat) := Fin.mk n n (λ k => proof_erased k)`
    // Verifies erased-body `TAG_LAM` compiles to `TemplateOp::Imm(0)` instead of `TemplateOp::Lam`.
    let mk_erased_n = a.intern_name_str(NameId::ANONYMOUS, "mk_erased_lam");
    let mk_erased_rhs = {
        let pf_b0 = a.intern_app(pf_thm_c, b0);
        let pf_lam = a.intern_lam(nx, nat_c, pf_b0, BinderInfo::Default);
        let f_mk = a.intern_const(fx.fin_mk, &[]);
        let e = a.intern_app(f_mk, b0);
        let e = a.intern_app(e, b0);
        let e = a.intern_app(e, pf_lam);
        a.intern_lam(nx, nat_c, e, BinderInfo::Default)
    };
    let nat_to_nat = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: mk_erased_n,
        level_params: Box::default(),
        ty: nat_to_nat,
        val: mk_erased_rhs,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([mk_erased_n]),
    });

    // `inc1 (n : Nat) := Nat.add n 1` (for `try_enter_thunk_or_app` direct thunk entry test).
    let inc1_n = a.intern_name_str(NameId::ANONYMOUS, "inc1");
    let inc1_rhs = {
        let add_b0 = a.intern_app(add_c, b0);
        let body = a.intern_app(add_b0, n1);
        a.intern_lam(nx, nat_c, body, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: inc1_n,
        level_params: Box::default(),
        ty: nat_to_nat,
        val: inc1_rhs,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([inc1_n]),
    });
    let inc1_c = a.intern_const(inc1_n, &[]);
    let inc1_app_b0 = a.intern_app(inc1_c, b0);
    let _ = true_c;

    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&fx.arena);
    let prim = Primitives::new_uncertified(&view);
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
    m.s.templates = Some(Box::new(TemplateStore::default()));

    // 1. `wrap_idem` collapses `F(F(f)) == F(f)` to the exact same `Cell::Lam` cell id,
    //    while `wrap_non_idem` MUST allocate a fresh `Cell::Lam` cell!
    let w_ix = view.by_name[wrap_idem_n.0 as usize];
    let wn_ix = view.by_name[wrap_non_idem_n.0 as usize];
    assert!(matches!(
        m.compile_def_into_store(wrap_idem_n.0, w_ix, wrap_idem_rhs.0),
        CompileOutcome::Compiled(_)
    ));
    assert!(matches!(
        m.compile_def_into_store(wrap_non_idem_n.0, wn_ix, wrap_non_idem_rhs.0),
        CompileOutcome::Compiled(_)
    ));
    // Verify `wrap_idem` emitted `TemplateOp::Lam` with non-zero `idem_tag` and `wrap_non_idem` has `idem_tag == 0`.
    {
        let store = m.s.templates.as_ref().unwrap();
        let TemplateLookup::Compiled(wid) = store.lookup(wrap_idem_n.0) else {
            panic!("wrap_idem must compile");
        };
        let wblk = store.blocks[store.defs[wid as usize].entry_block as usize];
        let wops = &store.ops[wblk.ops_start as usize..][..wblk.ops_len as usize];
        assert!(
            wops.iter()
                .any(|op| matches!(*op, TemplateOp::Lam(_, _, meta) if (meta >> 8) != 0)),
            "wrap_idem must set idem_tag in TemplateOp::Lam"
        );
        let TemplateLookup::Compiled(wnid) = store.lookup(wrap_non_idem_n.0) else {
            panic!("wrap_non_idem must compile");
        };
        let wnblk = store.blocks[store.defs[wnid as usize].entry_block as usize];
        let wnops = &store.ops[wnblk.ops_start as usize..][..wnblk.ops_len as usize];
        assert!(
            wnops
                .iter()
                .any(|op| matches!(*op, TemplateOp::Lam(_, _, meta) if (meta >> 8) == 0)),
            "wrap_non_idem MUST NOT set idem_tag"
        );
    }
    let f0 = m.alloc(Cell::Lam(inc1_rhs.0, 0)).unwrap();
    let app_w1 = m.alloc(Cell::App(SYM_TAG | wrap_idem_n.0, f0)).unwrap();
    let box_f1 = m.drive::<false>(Control::Atom(app_w1)).unwrap();
    let Cell::Data2(_, f1, _) = m.s.cells[box_f1 as usize] else {
        panic!("expected Fin.mk box from wrap_idem");
    };
    let app_w2 = m.alloc(Cell::App(SYM_TAG | wrap_idem_n.0, f1)).unwrap();
    let box_f2 = m.drive::<false>(Control::Atom(app_w2)).unwrap();
    let Cell::Data2(_, f2, _) = m.s.cells[box_f2 as usize] else {
        panic!("expected Fin.mk box from wrap_idem(f1)");
    };
    assert_eq!(f1, f2, "idempotent wrapper F(F(f)) must reuse F(f) cell");

    let app_n1 = m.alloc(Cell::App(SYM_TAG | wrap_non_idem_n.0, f0)).unwrap();
    let box_g1 = m.drive::<false>(Control::Atom(app_n1)).unwrap();
    let Cell::Data2(_, g1, _) = m.s.cells[box_g1 as usize] else {
        panic!("expected Fin.mk box from wrap_non_idem");
    };
    let app_n2 = m.alloc(Cell::App(SYM_TAG | wrap_non_idem_n.0, g1)).unwrap();
    let box_g2 = m.drive::<false>(Control::Atom(app_n2)).unwrap();
    let Cell::Data2(_, g2, _) = m.s.cells[box_g2 as usize] else {
        panic!("expected Fin.mk box from wrap_non_idem(g1)");
    };
    assert_ne!(g1, g2, "non-idempotent wrapper MUST NOT collapse");

    // 2. Erased-body `TAG_LAM` compiles to `TemplateOp::Imm(0)` (zero `TemplateOp::Lam`).
    let mke_ix = view.by_name[mk_erased_n.0 as usize];
    let CompileOutcome::Compiled(mke_id) =
        m.compile_def_into_store(mk_erased_n.0, mke_ix, mk_erased_rhs.0)
    else {
        panic!("mk_erased_lam must compile");
    };
    {
        let store = m.s.templates.as_ref().unwrap();
        let blk = store.blocks[store.defs[mke_id as usize].entry_block as usize];
        let ops = &store.ops[blk.ops_start as usize..][..blk.ops_len as usize];
        assert!(
            !ops.iter().any(|op| matches!(*op, TemplateOp::Lam(..))),
            "erased-body lambda must compile to Imm(0), not TemplateOp::Lam"
        );
    }

    // 3. `try_enter_thunk_or_app` enters compiled `Cell::Thunk(inc1 #0, Slot(41, 0))` directly
    //    and marks `target` with `begin_value_update` (`Cell::Busy` -> `Cell::Alias(42)`).
    let inc_ix = view.by_name[inc1_n.0 as usize];
    assert!(matches!(
        m.compile_def_into_store(inc1_n.0, inc_ix, inc1_rhs.0),
        CompileOutcome::Compiled(_)
    ));
    let env_41 = m.alloc(Cell::Slot(NUM_TAG | 41, 0)).unwrap();
    let thunk = m.alloc(Cell::Thunk(inc1_app_b0.0, env_41)).unwrap();
    let mut regs = [0u32; MAX_TCO_REGS];
    let templates = m.s.templates.take().unwrap();
    let entered = m.try_enter_thunk_or_app(&templates, thunk, &mut regs);
    let EnterTarget::Jump(entry_blk) = entered else {
        panic!("expected direct Jump into compiled inc1 template");
    };
    assert_eq!(regs[0], NUM_TAG | 41);
    assert!(matches!(m.s.cells[thunk as usize], Cell::Busy));
    let TemplateExit::Control(Control::Atom(res)) =
        m.run_template_inner(&templates, entry_blk, &mut regs)
    else {
        panic!("expected Control::Atom result from inc1");
    };
    m.s.templates = Some(templates);
    assert_eq!(res, NUM_TAG | 42);
    assert!(
        matches!(m.s.cells[thunk as usize], Cell::Alias(v) if v == (NUM_TAG | 42)),
        "thunk must be memoized in-place as Cell::Alias(42)"
    );

    // 4. `try_probe_answer_args` counts uncacheable args (`0`) toward `ANS_FN_PROBE_WINDOW`
    //    and activates cooldown instead of probing forever.
    let probe_fn = inc1_n.0;
    let slot = (probe_fn.wrapping_mul(0x9e37_79b1) >> 24) as usize;
    for _ in 0..ANS_FN_PROBE_WINDOW {
        assert_eq!(m.try_probe_answer_args(probe_fn, &[0]), None);
    }
    assert_eq!(
        m.s.ans_fn_stats[slot].cooldown, ANS_FN_INITIAL_BACKOFF,
        "uncacheable args must trigger adaptive cooldown after ANS_FN_PROBE_WINDOW calls"
    );
    assert_eq!(m.try_probe_answer_args(probe_fn, &[0]), None);
    assert_eq!(m.s.ans_fn_stats[slot].cooldown, ANS_FN_INITIAL_BACKOFF - 1);
}

#[test]
fn pr595_idem_lam_rejects_non_prop_bvar_dependent_args_and_k_soundness() {
    use super::template::CompileOutcome;
    use crate::source::OwnedProgram;
    use crate::types::{
        BinderInfo, Decl, DefinitionSafety, LevelId, LevelNode, NameId, ReducibilityHints,
    };
    use crate::{CheckPolicy, Primitives, SharedNaturals};

    let mut fx = build_k_compute_arena();
    let a = &mut fx.arena;
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let l2 = a.intern_level(LevelNode::Succ(l1));
    let prop = a.intern_sort(l0);
    let type0 = a.intern_sort(l1);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let nat_c = a.intern_const(fx.nat, &[]);
    let true_n = a.intern_name_str(NameId::ANONYMOUS, "True");
    let true_c = a.intern_const(true_n, &[]);
    let intro_c = a.intern_const(fx.intro, &[]);
    let nat_rec_n = a.intern_name_str(fx.nat, "rec");
    let eq_n = a.intern_name_str(NameId::ANONYMOUS, "Eq");
    let eq_refl_n = a.intern_name_str(eq_n, "refl");
    let fin_mk_c = a.intern_const(fx.fin_mk, &[]);
    let n0 = a.intern_nat_u64(0);
    let n1 = a.intern_nat_u64(1);
    let n2 = a.intern_nat_u64(2);
    let n3 = a.intern_nat_u64(3);

    // 1. 100% axiom-free Type->Type counterexample:
    //    `idT (T : Type) : Type := T`
    //    `wrap_pi_rec (n : Nat) (f : Type -> Type) : Type -> Type :=`
    //      `Nat.rec f (fun _ ih => fun X => ih (X -> Nat)) n`
    //    (written using 1-step wrapper `wrap_pi` AND recursive `wrap_pi_rec` so `TemplateOp::Lam`
    //    is exercised both inside `SwitchRec` and boxed `Fin.mk`).
    let type_to_type = a.intern_forall(nx, type0, type0, BinderInfo::Default);
    let id_t_n = a.intern_name_str(NameId::ANONYMOUS, "idT");
    let id_t_rhs = a.intern_lam(nx, type0, b0, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: id_t_n,
        level_params: Box::default(),
        ty: type_to_type,
        val: id_t_rhs,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([id_t_n]),
    });
    let id_t_c = a.intern_const(id_t_n, &[]);

    // `wrap_pi_rec : Nat -> (Type -> Type) -> (Type -> Type)`
    //   `fun n f => Nat.rec.{2} (fun _ => Type -> Type) f (fun _ _ => fun X => f (X -> Nat)) n`
    // Zero arm is bare `f` (preventing `eta_extra` peeling), while Succ arm is `fun X => f (X -> Nat)`
    // with `f` bound to `CompileBinding::Reg(1)`, so Succ arm MUST emit `TemplateOp::Lam` and
    // directly exercises `detect_idem_lam_fn_reg`'s `ErasedKind::NonProp` bvar-dependency guard!
    let wrap_pi_rec_n = a.intern_name_str(NameId::ANONYMOUS, "wrap_pi_rec");
    let wrap_pi_rec_ty = {
        let t = a.intern_forall(nx, type_to_type, type_to_type, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    let wrap_pi_rec_rhs = {
        let rec_l2 = a.intern_const(nat_rec_n, &[l2]);
        let mot = a.intern_lam(nx, nat_c, type_to_type, BinderInfo::Default);
        // Succ arm (under `fun n f => fun _ _ =>`): `fun X => f (X -> Nat)` (`b0 = X, b3 = f`)
        let x_to_nat = a.intern_forall(nx, b0, nat_c, BinderInfo::Default);
        let b3 = a.intern_bvar(3);
        let f_app_s = a.intern_app(b3, x_to_nat);
        let lam_x_s = a.intern_lam(nx, type0, f_app_s, BinderInfo::Default);
        let minor_s = a.intern_lam(nx, type_to_type, lam_x_s, BinderInfo::Default);
        let minor_s = a.intern_lam(nx, nat_c, minor_s, BinderInfo::Default);
        let r1 = a.intern_app(rec_l2, mot);
        let r2 = a.intern_app(r1, b0); // zero arm = `f`
        let r3 = a.intern_app(r2, minor_s);
        let r4 = a.intern_app(r3, b1); // n
        let t = a.intern_lam(nx, type_to_type, r4, BinderInfo::Default);
        a.intern_lam(nx, nat_c, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: wrap_pi_rec_n,
        level_params: Box::default(),
        ty: wrap_pi_rec_ty,
        val: wrap_pi_rec_rhs,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([wrap_pi_rec_n]),
    });
    let wrap_pi_rec_c = a.intern_const(wrap_pi_rec_n, &[]);

    // 2. Opaque counterexample:
    //    `opaque f_op : Nat -> Nat := fun x => x`
    //    `wrap_op_rec (n : Nat) (f : Nat -> Nat) : Nat -> Nat :=`
    //      `Nat.rec.{1} (fun _ => Nat -> Nat) f (fun _ ih => fun x => ih (f_op x)) n`
    let nat_to_nat = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let f_op_n = a.intern_name_str(NameId::ANONYMOUS, "f_op");
    let id_nat_rhs = a.intern_lam(nx, nat_c, b0, BinderInfo::Default);
    a.push_decl(Decl::Opaque {
        name: f_op_n,
        level_params: Box::default(),
        ty: nat_to_nat,
        val: id_nat_rhs,
        is_unsafe: false,
        all: Box::new([f_op_n]),
    });
    let f_op_c = a.intern_const(f_op_n, &[]);

    let id_nat_n = a.intern_name_str(NameId::ANONYMOUS, "id_nat");
    a.push_decl(Decl::Definition {
        name: id_nat_n,
        level_params: Box::default(),
        ty: nat_to_nat,
        val: id_nat_rhs,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([id_nat_n]),
    });
    let id_nat_c = a.intern_const(id_nat_n, &[]);

    let wrap_op_rec_n = a.intern_name_str(NameId::ANONYMOUS, "wrap_op_rec");
    let wrap_op_rec_ty = {
        let t = a.intern_forall(nx, nat_to_nat, nat_to_nat, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    let wrap_op_rec_rhs = {
        let rec_l1 = a.intern_const(nat_rec_n, &[l1]);
        let mot = a.intern_lam(nx, nat_c, nat_to_nat, BinderInfo::Default);
        let op_x = a.intern_app(f_op_c, b0);
        let b3 = a.intern_bvar(3);
        let f_app_s = a.intern_app(b3, op_x);
        let lam_x_s = a.intern_lam(nx, nat_c, f_app_s, BinderInfo::Default);
        let minor_s = a.intern_lam(nx, nat_to_nat, lam_x_s, BinderInfo::Default);
        let minor_s = a.intern_lam(nx, nat_c, minor_s, BinderInfo::Default);
        let r1 = a.intern_app(rec_l1, mot);
        let r2 = a.intern_app(r1, b0); // zero arm = `f`
        let r3 = a.intern_app(r2, minor_s);
        let r4 = a.intern_app(r3, b1);
        let t = a.intern_lam(nx, nat_to_nat, r4, BinderInfo::Default);
        a.intern_lam(nx, nat_c, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: wrap_op_rec_n,
        level_params: Box::default(),
        ty: wrap_op_rec_ty,
        val: wrap_op_rec_rhs,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([wrap_op_rec_n]),
    });
    let wrap_op_rec_c = a.intern_const(wrap_op_rec_n, &[]);

    // 3. Valid idempotent wrappers that MUST STILL collapse (`idem_tag != 0`):
    //    (a) `wrap_prop_bvar`: `fun f => Fin.mk 0 (fun i (h : True) => f i (pf_step h)) 0`
    //        where `pf_step : True -> True` is a `Decl::Theorem` mentioning non-pass-through `h`
    //        (the exact `Nat.decidableBallLT` `Nat.lt_succ_of_lt h` proof-irrelevance pattern!).
    //    (b) `wrap_pi_const`: `fun f => Fin.mk 0 (fun (_ : Type) => f (Nat -> Nat)) 0`
    //        where `Nat -> Nat` is non-Prop `TAG_PI` that does NOT mention non-pass-through `b0`.
    let pf_step_n = a.intern_name_str(NameId::ANONYMOUS, "pf_step");
    let true_to_true = a.intern_forall(nx, true_c, true_c, BinderInfo::Default);
    let pf_step_val = a.intern_lam(nx, true_c, intro_c, BinderInfo::Default);
    a.push_decl(Decl::Theorem {
        name: pf_step_n,
        level_params: Box::default(),
        ty: true_to_true,
        val: pf_step_val,
        all: Box::new([pf_step_n]),
    });
    let pf_step_c = a.intern_const(pf_step_n, &[]);

    let nat_true_to_nat = {
        let t = a.intern_forall(nx, true_c, nat_c, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    let wrap_prop_bvar_n = a.intern_name_str(NameId::ANONYMOUS, "wrap_prop_bvar");
    let wrap_prop_bvar_rhs = {
        let pf_h = a.intern_app(pf_step_c, b0);
        let f_i = a.intern_app(b2, b1);
        let body = a.intern_app(f_i, pf_h);
        let l_h = a.intern_lam(nx, true_c, body, BinderInfo::Default);
        let l_i = a.intern_lam(nx, nat_c, l_h, BinderInfo::Default);
        let b_1 = a.intern_app(fin_mk_c, n0);
        let b_2 = a.intern_app(b_1, l_i);
        let boxed = a.intern_app(b_2, n0);
        a.intern_lam(nx, nat_true_to_nat, boxed, BinderInfo::Default)
    };
    let wrap_prop_bvar_ty =
        a.intern_forall(nx, nat_true_to_nat, nat_true_to_nat, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: wrap_prop_bvar_n,
        level_params: Box::default(),
        ty: wrap_prop_bvar_ty,
        val: wrap_prop_bvar_rhs,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([wrap_prop_bvar_n]),
    });

    let wrap_pi_const_n = a.intern_name_str(NameId::ANONYMOUS, "wrap_pi_const");
    let wrap_pi_const_rhs = {
        let f_const = a.intern_app(b1, nat_to_nat);
        let l_x = a.intern_lam(nx, type0, f_const, BinderInfo::Default);
        let b_1 = a.intern_app(fin_mk_c, n0);
        let b_2 = a.intern_app(b_1, l_x);
        let boxed = a.intern_app(b_2, n0);
        a.intern_lam(nx, type_to_type, boxed, BinderInfo::Default)
    };
    let wrap_pi_const_ty = a.intern_forall(nx, type_to_type, type_to_type, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: wrap_pi_const_n,
        level_params: Box::default(),
        ty: wrap_pi_const_ty,
        val: wrap_pi_const_rhs,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([wrap_pi_const_n]),
    });

    // Build K-reduction probe expressions using a shared `let g := wrap_pi_rec 1 idT` binding
    // so `g` is memoized to a single `Cell::Lam` `c1` before `wrap_pi_rec 1 g` runs — reproducing
    // the exact `same_endpoint(c1, c1)` exploit if `idem_tag` were erroneously set!
    let wpi_1 = {
        let t = a.intern_app(wrap_pi_rec_c, n1);
        a.intern_app(t, id_t_c)
    };
    let wpi_2 = {
        let t = a.intern_app(wrap_pi_rec_c, n1);
        a.intern_app(t, wpi_1)
    };
    let wop_1 = {
        let t = a.intern_app(wrap_op_rec_c, n1);
        a.intern_app(t, id_nat_c)
    };
    let wop_2 = {
        let t = a.intern_app(wrap_op_rec_c, n1);
        a.intern_app(t, wop_1)
    };
    let eq_rec_pi = a.intern_const(fx.eq_rec, &[l1, l2]);
    let eq_l2 = a.intern_const(eq_n, &[l2]);
    let eq_pi_12 = {
        let e1 = a.intern_app(eq_l2, type_to_type);
        let e2 = a.intern_app(e1, wpi_1);
        a.intern_app(e2, wpi_2)
    };
    let mot_pi = {
        let eq_x = {
            let e1 = a.intern_app(eq_l2, type_to_type);
            let e2 = a.intern_app(e1, wpi_1);
            a.intern_app(e2, b0)
        };
        let inner = a.intern_lam(nx, eq_x, nat_c, BinderInfo::Default);
        a.intern_lam(nx, type_to_type, inner, BinderInfo::Default)
    };
    // `let g := wrap_pi_rec 1 idT in @Eq.rec (Type -> Type) g (fun _ _ => Nat) 0 (wrap_pi_rec 1 g) True.intro`
    let k_pi_expr = {
        let wpi_g = {
            let t = a.intern_app(wrap_pi_rec_c, n1);
            a.intern_app(t, b0)
        };
        let t = a.intern_app(eq_rec_pi, type_to_type);
        let t = a.intern_app(t, b0);
        let t = a.intern_app(t, mot_pi);
        let t = a.intern_app(t, n0);
        let t = a.intern_app(t, wpi_g);
        let body = a.intern_app(t, intro_c);
        a.intern_let(nx, type_to_type, wpi_1, body, false)
    };

    let eq_rec_op = a.intern_const(fx.eq_rec, &[l1, l1]);
    let eq_l1 = a.intern_const(eq_n, &[l1]);
    let eq_op_12 = {
        let e1 = a.intern_app(eq_l1, nat_to_nat);
        let e2 = a.intern_app(e1, wop_1);
        a.intern_app(e2, wop_2)
    };
    let mot_op = {
        let eq_x = {
            let e1 = a.intern_app(eq_l1, nat_to_nat);
            let e2 = a.intern_app(e1, wop_1);
            a.intern_app(e2, b0)
        };
        let inner = a.intern_lam(nx, eq_x, nat_c, BinderInfo::Default);
        a.intern_lam(nx, nat_to_nat, inner, BinderInfo::Default)
    };
    // `let g := wrap_op_rec 1 id_nat in @Eq.rec (Nat -> Nat) g (fun _ _ => Nat) 0 (wrap_op_rec 1 g) True.intro`
    let k_op_expr = {
        let wop_g = {
            let t = a.intern_app(wrap_op_rec_c, n1);
            a.intern_app(t, b0)
        };
        let t = a.intern_app(eq_rec_op, nat_to_nat);
        let t = a.intern_app(t, b0);
        let t = a.intern_app(t, mot_op);
        let t = a.intern_app(t, n0);
        let t = a.intern_app(t, wop_g);
        let body = a.intern_app(t, intro_c);
        a.intern_let(nx, nat_to_nat, wop_1, body, false)
    };

    // Also test full end-to-end kernel rejection on the exact axiom-free theorem:
    //   `theorem bad_pi (H : wrap_pi_rec 1 idT = wrap_pi_rec 2 idT) :`
    //     `@Eq.rec (Type -> Type) (wrap_pi_rec 1 idT) (fun _ _ => Nat) 0 (wrap_pi_rec 2 idT) H = 0 := Eq.refl 0`
    let bad_pi_lhs = {
        let t = a.intern_app(eq_rec_pi, type_to_type);
        let t = a.intern_app(t, wpi_1);
        let t = a.intern_app(t, mot_pi);
        let t = a.intern_app(t, n0);
        let t = a.intern_app(t, wpi_2);
        a.intern_app(t, b0) // H
    };
    let bad_pi_ty = {
        let e1 = a.intern_app(eq_l1, nat_c);
        let e2 = a.intern_app(e1, bad_pi_lhs);
        let eq0 = a.intern_app(e2, n0);
        a.intern_forall(nx, eq_pi_12, eq0, BinderInfo::Default)
    };
    let bad_pi_val = {
        let refl_l1 = a.intern_const(eq_refl_n, &[l1]);
        let r1 = a.intern_app(refl_l1, nat_c);
        let r2 = a.intern_app(r1, n0);
        a.intern_lam(nx, eq_pi_12, r2, BinderInfo::Default)
    };
    let bad_pi_n = a.intern_name_str(NameId::ANONYMOUS, "bad_pi");
    a.push_decl(Decl::Theorem {
        name: bad_pi_n,
        level_params: Box::default(),
        ty: bad_pi_ty,
        val: bad_pi_val,
        all: Box::new([bad_pi_n]),
    });

    let bad_op_lhs = {
        let t = a.intern_app(eq_rec_op, nat_to_nat);
        let t = a.intern_app(t, wop_1);
        let t = a.intern_app(t, mot_op);
        let t = a.intern_app(t, n0);
        let t = a.intern_app(t, wop_2);
        a.intern_app(t, b0) // H
    };
    let bad_op_ty = {
        let e1 = a.intern_app(eq_l1, nat_c);
        let e2 = a.intern_app(e1, bad_op_lhs);
        let eq0 = a.intern_app(e2, n0);
        a.intern_forall(nx, eq_op_12, eq0, BinderInfo::Default)
    };
    let bad_op_val = {
        let refl_l1 = a.intern_const(eq_refl_n, &[l1]);
        let r1 = a.intern_app(refl_l1, nat_c);
        let r2 = a.intern_app(r1, n0);
        a.intern_lam(nx, eq_op_12, r2, BinderInfo::Default)
    };
    let bad_op_n = a.intern_name_str(NameId::ANONYMOUS, "bad_op");
    a.push_decl(Decl::Theorem {
        name: bad_op_n,
        level_params: Box::default(),
        ty: bad_op_ty,
        val: bad_op_val,
        all: Box::new([bad_op_n]),
    });
    let _ = (prop, n1, n2, n3);

    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&fx.arena);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
    m.s.templates = Some(Box::new(TemplateStore::default()));

    // Verify compiled templates emit `TemplateOp::Lam` for all 4 wrappers, with `idem_tag == 0`
    // for `wrap_pi_rec` and `wrap_op_rec`, and `idem_tag != 0` for `wrap_prop_bvar` and `wrap_pi_const`.
    let inspect_lam_ops = |store: &TemplateStore, name: u32| -> (usize, bool) {
        let TemplateLookup::Compiled(id) = store.lookup(name) else {
            panic!("def {name} must compile");
        };
        let mut total_lams = 0usize;
        let mut any_idem = false;
        let def = store.defs[id as usize];
        let mut visited = vec![false; store.blocks.len()];
        let mut work = vec![def.entry_block as usize];
        while let Some(bi) = work.pop() {
            if visited[bi] {
                continue;
            }
            visited[bi] = true;
            let blk = store.blocks[bi];
            let ops = &store.ops[blk.ops_start as usize..][..blk.ops_len as usize];
            for op in ops {
                if let TemplateOp::Lam(_, _, meta) = *op {
                    total_lams += 1;
                    if (meta >> 8) != 0 {
                        any_idem = true;
                    }
                }
            }
            match blk.tail {
                TemplateTail::SwitchRec(sw_id)
                | TemplateTail::SwitchCallConst {
                    switch_id: sw_id, ..
                }
                | TemplateTail::SwitchCallReg {
                    switch_id: sw_id, ..
                } => {
                    let sw = store.switches[sw_id as usize];
                    if sw.arms_len == 0 {
                        work.push(sw.arms_start as usize);
                    } else {
                        for arm in &store.arms[sw.arms_start as usize..][..sw.arms_len as usize] {
                            work.push(arm.block as usize);
                        }
                    }
                }
                _ => {}
            }
        }
        (total_lams, any_idem)
    };

    for (name, rhs, expect_idem, label) in [
        (wrap_pi_rec_n.0, wrap_pi_rec_rhs.0, false, "wrap_pi_rec"),
        (wrap_op_rec_n.0, wrap_op_rec_rhs.0, false, "wrap_op_rec"),
        (
            wrap_prop_bvar_n.0,
            wrap_prop_bvar_rhs.0,
            true,
            "wrap_prop_bvar",
        ),
        (
            wrap_pi_const_n.0,
            wrap_pi_const_rhs.0,
            true,
            "wrap_pi_const",
        ),
    ] {
        let ix = view.by_name[name as usize];
        assert!(
            matches!(
                m.compile_def_into_store(name, ix, rhs),
                CompileOutcome::Compiled(_)
            ),
            "{label} must compile into TemplateStore"
        );
        let store = m.s.templates.as_ref().unwrap();
        let (n_lams, has_idem) = inspect_lam_ops(store, name);
        assert!(
            n_lams > 0,
            "{label} MUST emit at least one TemplateOp::Lam (non-vacuous test)"
        );
        assert_eq!(
            has_idem, expect_idem,
            "{label}: unexpected idem_tag classification"
        );
    }

    // Verify `wrap_pi_rec 1 r_pi_1` allocates a DISTINCT `Cell::Lam` from `r_pi_1`
    // and K-reduction via `Eq.rec` MUST NOT reduce `k_pi_expr` or `k_op_expr` to `0`!
    let r_pi_1 = m.drive::<false>(Control::Code(wpi_1.0, 0)).unwrap();
    let app_pi_2 = {
        let c1 = m
            .alloc(Cell::App(SYM_TAG | wrap_pi_rec_n.0, NUM_TAG | 1))
            .unwrap();
        m.alloc(Cell::App(c1, r_pi_1)).unwrap()
    };
    let r_pi_2 = m.drive::<false>(Control::Atom(app_pi_2)).unwrap();
    assert_ne!(
        r_pi_1, r_pi_2,
        "wrap_pi_rec 1 (wrap_pi_rec 1 idT) MUST NOT collapse to the same Cell::Lam"
    );
    assert!(
        !m.same_endpoint(r_pi_1, r_pi_2),
        "same_endpoint MUST reject distinct Type->Type wrappers"
    );
    assert_eq!(
        m.drive::<false>(Control::Code(k_pi_expr.0, 0)),
        None,
        "Eq.rec K-reduction MUST NOT accept wrap_pi_rec 1 idT == wrap_pi_rec 1 (wrap_pi_rec 1 idT)"
    );

    // Fresh `Machine` (preserving compiled `scratch.templates`) after the intentional `None` abort.
    let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
    let r_op_1 = m.drive::<false>(Control::Code(wop_1.0, 0)).unwrap();
    let app_op_2 = {
        let c1 = m
            .alloc(Cell::App(SYM_TAG | wrap_op_rec_n.0, NUM_TAG | 1))
            .unwrap();
        m.alloc(Cell::App(c1, r_op_1)).unwrap()
    };
    let r_op_2 = m.drive::<false>(Control::Atom(app_op_2)).unwrap();
    assert_ne!(
        r_op_1, r_op_2,
        "wrap_op_rec 1 (wrap_op_rec 1 id_nat) MUST NOT collapse to the same Cell::Lam"
    );
    assert_eq!(
        m.drive::<false>(Control::Code(k_op_expr.0, 0)),
        None,
        "Eq.rec K-reduction MUST NOT accept wrap_op_rec 1 id_nat == wrap_op_rec 1 (wrap_op_rec 1 id_nat)"
    );

    // Fresh `Machine` to verify valid `wrap_prop_bvar` (`PropProof` with non-pass-through `h`)
    // and `wrap_pi_const` (constant `TAG_PI` not mentioning `X`) STILL collapse `W(W(f)) == W(f)`!
    let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
    let f_prop0 = m.alloc(Cell::Lam(id_nat_rhs.0, 0)).unwrap();
    let wp1 = m
        .alloc(Cell::App(SYM_TAG | wrap_prop_bvar_n.0, f_prop0))
        .unwrap();
    let box_p1 = m.drive::<false>(Control::Atom(wp1)).unwrap();
    let Cell::Data2(_, fp1, _) = m.s.cells[box_p1 as usize] else {
        panic!("expected Fin.mk from wrap_prop_bvar");
    };
    let wp2 = m
        .alloc(Cell::App(SYM_TAG | wrap_prop_bvar_n.0, fp1))
        .unwrap();
    let box_p2 = m.drive::<false>(Control::Atom(wp2)).unwrap();
    let Cell::Data2(_, fp2, _) = m.s.cells[box_p2 as usize] else {
        panic!("expected Fin.mk from wrap_prop_bvar(fp1)");
    };
    assert_eq!(
        fp1, fp2,
        "PropProof bvar-dependent wrapper (Nat.decidableBallLT pattern) must still collapse"
    );

    let f_t0 = m.alloc(Cell::Lam(id_t_rhs.0, 0)).unwrap();
    let wc1 = m
        .alloc(Cell::App(SYM_TAG | wrap_pi_const_n.0, f_t0))
        .unwrap();
    let box_c1 = m.drive::<false>(Control::Atom(wc1)).unwrap();
    let Cell::Data2(_, fc1, _) = m.s.cells[box_c1 as usize] else {
        panic!("expected Fin.mk from wrap_pi_const");
    };
    let wc2 = m
        .alloc(Cell::App(SYM_TAG | wrap_pi_const_n.0, fc1))
        .unwrap();
    let box_c2 = m.drive::<false>(Control::Atom(wc2)).unwrap();
    let Cell::Data2(_, fc2, _) = m.s.cells[box_c2 as usize] else {
        panic!("expected Fin.mk from wrap_pi_const(fc1)");
    };
    assert_eq!(
        fc1, fc2,
        "constant non-Prop wrapper not referencing non-pass-through bvars must collapse"
    );

    // End-to-end full kernel check: verify our valid definitions typecheck cleanly,
    // and BOTH unsound theorems `bad_pi` and `bad_op` MUST be REJECTED!
    let mut checker = crate::Check::new(&view, prim, &nats);
    for (valid_n, label) in [
        (id_t_n, "idT"),
        (wrap_pi_rec_n, "wrap_pi_rec"),
        (f_op_n, "f_op"),
        (id_nat_n, "id_nat"),
        (wrap_op_rec_n, "wrap_op_rec"),
        (pf_step_n, "pf_step"),
    ] {
        let ix = view.by_name[valid_n.0 as usize];
        checker
            .check_group(crate::source::Group {
                first: ix,
                end: ix + 1,
            })
            .unwrap_or_else(|e| panic!("valid setup decl {label} must typecheck: {e:?}"));
    }
    let bad_pi_ix = view.by_name[bad_pi_n.0 as usize];
    assert!(
        checker
            .check_group(crate::source::Group {
                first: bad_pi_ix,
                end: bad_pi_ix + 1,
            })
            .is_err(),
        "end-to-end kernel MUST REJECT axiom-free bad_pi theorem"
    );
    let bad_op_ix = view.by_name[bad_op_n.0 as usize];
    assert!(
        checker
            .check_group(crate::source::Group {
                first: bad_op_ix,
                end: bad_op_ix + 1,
            })
            .is_err(),
        "end-to-end kernel MUST REJECT opaque bad_op theorem"
    );
}

#[test]
fn pr595_switch_rec_nat_op_respects_limit_and_decl_kind_def() {
    use super::template::CompileOutcome;
    use crate::source::OwnedProgram;
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };
    use crate::{CheckPolicy, Primitives, SharedNaturals};

    // Build a minimal arena with canonical `Nat`, a `SwitchRec` def `id_rec` declared BEFORE
    // `Nat.add`, and test both:
    //  (1) `limit <= nat_add_ix` (out-of-scope `Nat.add`) MUST NOT reduce via `SwitchRec` shortcut;
    //  (2) `Nat.add` declared as `Decl::Axiom` under `Primitives::new_uncertified` MUST NOT reduce.
    let build_arena = |add_is_axiom: bool| {
        let mut a = GlobalArena::new();
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let type0 = a.intern_sort(l1);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(LevelNode::Param(nu));
        let sort_u = a.intern_sort(lu);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);

        let nat_n = a.intern_name_str(NameId::ANONYMOUS, "Nat");
        let zero_n = a.intern_name_str(nat_n, "zero");
        let succ_n = a.intern_name_str(nat_n, "succ");
        let nat_rec_n = a.intern_name_str(nat_n, "rec");
        let nat_c = a.intern_const(nat_n, &[]);
        let zero_c = a.intern_const(zero_n, &[]);
        let succ_c = a.intern_const(succ_n, &[]);
        let succ_ty = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        let nat_mot_ty = a.intern_forall(nx, nat_c, sort_u, BinderInfo::Default);
        let nat_min_z = a.intern_app(b0, zero_c);
        let nat_min_s = {
            let sb1 = a.intern_app(succ_c, b1);
            let m_sb1 = a.intern_app(b3, sb1);
            let m_b0 = a.intern_app(b2, b0);
            let arr = a.intern_forall(nx, m_b0, m_sb1, BinderInfo::Default);
            a.intern_forall(nx, nat_c, arr, BinderInfo::Default)
        };
        let nat_rec_ty = {
            let ret = a.intern_app(b3, b0);
            let t = a.intern_forall(nx, nat_c, ret, BinderInfo::Default);
            let t = a.intern_forall(nx, nat_min_s, t, BinderInfo::Default);
            let t = a.intern_forall(nx, nat_min_z, t, BinderInfo::Default);
            a.intern_forall(nx, nat_mot_ty, t, BinderInfo::Default)
        };
        let nat_rhs_z = {
            let t = a.intern_lam(nx, nat_min_s, b1, BinderInfo::Default);
            let t = a.intern_lam(nx, nat_min_z, t, BinderInfo::Default);
            a.intern_lam(nx, nat_mot_ty, t, BinderInfo::Default)
        };
        let nat_rhs_s = {
            let rec_u = a.intern_const(nat_rec_n, &[lu]);
            let r1 = a.intern_app(rec_u, b3);
            let r2 = a.intern_app(r1, b2);
            let r3 = a.intern_app(r2, b1);
            let ih = a.intern_app(r3, b0);
            let s1 = a.intern_app(b1, b0);
            let body = a.intern_app(s1, ih);
            let t = a.intern_lam(nx, nat_c, body, BinderInfo::Default);
            let t = a.intern_lam(nx, nat_min_s, t, BinderInfo::Default);
            let t = a.intern_lam(nx, nat_min_z, t, BinderInfo::Default);
            a.intern_lam(nx, nat_mot_ty, t, BinderInfo::Default)
        };
        a.push_inductive_block(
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
                    ty: succ_ty,
                    indep_ind: nat_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: nat_rec_n,
                level_params: Box::new([nu]),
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
                        rhs: nat_rhs_z,
                    },
                    RecursorRule {
                        ctor: succ_n,
                        nfields: 1,
                        rhs: nat_rhs_s,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        // `pred_rec (n : Nat) : Nat := Nat.rec.{1} (fun _ => Nat) 0 (fun m _ => m) n`
        // Compiles to a 2-arm `SwitchRec` (NOT strict-identity) whose major is `regs[0]`.
        let pred_rec_n = a.intern_name_str(NameId::ANONYMOUS, "pred_rec");
        let rec_l1 = a.intern_const(nat_rec_n, &[l1]);
        let mot = a.intern_lam(nx, nat_c, nat_c, BinderInfo::Default);
        let minor_s = {
            let inner = a.intern_lam(nx, nat_c, b1, BinderInfo::Default);
            a.intern_lam(nx, nat_c, inner, BinderInfo::Default)
        };
        let pred_rec_rhs = {
            let r1 = a.intern_app(rec_l1, mot);
            let r2 = a.intern_app(r1, zero_c);
            let r3 = a.intern_app(r2, minor_s);
            let r4 = a.intern_app(r3, b0);
            a.intern_lam(nx, nat_c, r4, BinderInfo::Default)
        };
        a.push_decl(Decl::Definition {
            name: pred_rec_n,
            level_params: Box::default(),
            ty: succ_ty,
            val: pred_rec_rhs,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([pred_rec_n]),
        });

        // `Nat.add` declared AFTER `pred_rec` (either as `Def` or as `Axiom`).
        let nat_add_n = a.intern_name_str(nat_n, "add");
        let nat_add_ty = a.intern_forall(nx, nat_c, succ_ty, BinderInfo::Default);
        if add_is_axiom {
            a.push_decl(Decl::Axiom {
                name: nat_add_n,
                level_params: Box::default(),
                ty: nat_add_ty,
                is_unsafe: false,
            });
        } else {
            let add_minor_s = {
                let s_ih = a.intern_app(succ_c, b0);
                let inner = a.intern_lam(nx, nat_c, s_ih, BinderInfo::Default);
                a.intern_lam(nx, nat_c, inner, BinderInfo::Default)
            };
            let add_rhs = {
                let r1 = a.intern_app(rec_l1, mot);
                let r2 = a.intern_app(r1, b1);
                let r3 = a.intern_app(r2, add_minor_s);
                let r4 = a.intern_app(r3, b0);
                let inner = a.intern_lam(nx, nat_c, r4, BinderInfo::Default);
                a.intern_lam(nx, nat_c, inner, BinderInfo::Default)
            };
            a.push_decl(Decl::Definition {
                name: nat_add_n,
                level_params: Box::default(),
                ty: nat_add_ty,
                val: add_rhs,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([nat_add_n]),
            });
        }

        // Direct caller `call_add (x y : Nat) : Nat := Nat.add x y` (to also verify compile-time
        // `TailNatBin` rejects `Axiom` `Nat.add`).
        let call_add_n = a.intern_name_str(NameId::ANONYMOUS, "call_add");
        let nat_add_c = a.intern_const(nat_add_n, &[]);
        let call_add_rhs = {
            let a1 = a.intern_app(nat_add_c, b1);
            let a2 = a.intern_app(a1, b0);
            let inner = a.intern_lam(nx, nat_c, a2, BinderInfo::Default);
            a.intern_lam(nx, nat_c, inner, BinderInfo::Default)
        };
        a.push_decl(Decl::Definition {
            name: call_add_n,
            level_params: Box::default(),
            ty: nat_add_ty,
            val: call_add_rhs,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([call_add_n]),
        });

        a.finalize_readonly();
        (
            a,
            pred_rec_n,
            pred_rec_rhs,
            nat_add_n,
            call_add_n,
            call_add_rhs,
        )
    };

    // Case 1: Out-of-scope `Nat.add` (`limit == nat_add_ix`).
    {
        let (arena, pred_rec_n, pred_rec_rhs, nat_add_n, _, _) = build_arena(false);
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&arena);
        let prim = Primitives::new_uncertified(&view);
        let nats = SharedNaturals::default();
        let pred_ix = view.by_name[pred_rec_n.0 as usize];
        let add_ix = view.by_name[nat_add_n.0 as usize];
        assert!(pred_ix < add_ix);

        let mut scratch = ComputeScratch::default();
        // Run with `limit = add_ix`: `pred_rec` is in scope, `Nat.add` is strictly OUT of scope!
        let mut m = Machine::new(&view, &prim, &nats, add_ix, &mut scratch, false);
        assert!(m.can_nat);
        m.s.templates = Some(Box::new(TemplateStore::default()));
        assert!(matches!(
            m.compile_def_into_store(pred_rec_n.0, pred_ix, pred_rec_rhs.0),
            CompileOutcome::Compiled(_)
        ));
        let f1 = m
            .alloc(Cell::App(SYM_TAG | nat_add_n.0, NUM_TAG | 3))
            .unwrap();
        let add34 = m.alloc(Cell::App(f1, NUM_TAG | 4)).unwrap();
        let call = m.alloc(Cell::App(SYM_TAG | pred_rec_n.0, add34)).unwrap();
        assert_eq!(
            m.drive::<false>(Control::Atom(call)),
            None,
            "SwitchRec NatOp shortcut MUST NOT reduce out-of-scope Nat.add (ix >= limit)"
        );

        // Now with `limit = view.decls.len()`: `Nat.add` IS in scope -> `pred_rec (3 + 4) == 6`.
        let mut m2 = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );
        let f1 = m2
            .alloc(Cell::App(SYM_TAG | nat_add_n.0, NUM_TAG | 3))
            .unwrap();
        let add34 = m2.alloc(Cell::App(f1, NUM_TAG | 4)).unwrap();
        let call = m2.alloc(Cell::App(SYM_TAG | pred_rec_n.0, add34)).unwrap();
        assert_eq!(
            m2.drive::<false>(Control::Atom(call)),
            Some(NUM_TAG | 6),
            "in-scope Def Nat.add must reduce cleanly via SwitchRec shortcut"
        );
    }

    // Case 2: `Nat.add` declared as `Decl::Axiom` under `Primitives::new_uncertified`.
    {
        let (arena, pred_rec_n, pred_rec_rhs, nat_add_n, call_add_n, call_add_rhs) =
            build_arena(true);
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&arena);
        let prim = Primitives::new_uncertified(&view);
        let nats = SharedNaturals::default();
        let full_limit = view.decls.len() as u32;
        let pred_ix = view.by_name[pred_rec_n.0 as usize];
        let call_add_ix = view.by_name[call_add_n.0 as usize];

        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(&view, &prim, &nats, full_limit, &mut scratch, false);
        assert!(m.can_nat);
        m.s.templates = Some(Box::new(TemplateStore::default()));
        assert!(matches!(
            m.compile_def_into_store(pred_rec_n.0, pred_ix, pred_rec_rhs.0),
            CompileOutcome::Compiled(_)
        ));
        let f1 = m
            .alloc(Cell::App(SYM_TAG | nat_add_n.0, NUM_TAG | 3))
            .unwrap();
        let add34 = m.alloc(Cell::App(f1, NUM_TAG | 4)).unwrap();
        let call = m.alloc(Cell::App(SYM_TAG | pred_rec_n.0, add34)).unwrap();
        assert_eq!(
            m.drive::<false>(Control::Atom(call)),
            None,
            "SwitchRec NatOp shortcut MUST NOT reduce Axiom Nat.add"
        );

        // Compile-time `TailNatBin` / `NatBin` MUST ALSO not fold an Axiom `Nat.add`.
        let _ = m.compile_def_into_store(call_add_n.0, call_add_ix, call_add_rhs.0);
        let c1 = m
            .alloc(Cell::App(SYM_TAG | call_add_n.0, NUM_TAG | 3))
            .unwrap();
        let c2 = m.alloc(Cell::App(c1, NUM_TAG | 4)).unwrap();
        assert_eq!(
            m.drive::<false>(Control::Atom(c2)),
            None,
            "compiled call_add MUST NOT reduce Axiom Nat.add via TailNatBin"
        );
    }
}

fn build_list_stdlib_fixture(
    reverse_list_cons: bool,
) -> (
    KComputeFixture,
    crate::types::NameId,
    crate::types::NameId,
    crate::types::NameId,
    crate::types::NameId,
    crate::types::NameId,
    crate::types::NameId,
    crate::types::NameId,
    crate::types::NameId,
) {
    use crate::types::{
        BinderInfo, ConstructorInfo, ExprId, InductiveInfo, LevelId, LevelNode, NameId,
        RecursorInfo, RecursorRule,
    };
    let mut fx = build_k_compute_arena();
    let a = &mut fx.arena;
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let type0 = a.intern_sort(l1);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(nu));
    let sort_u = a.intern_sort(lu);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);
    let b4 = a.intern_bvar(4);
    let b5 = a.intern_bvar(5);

    let mk_app = |a: &mut GlobalArena, mut f: ExprId, args: &[ExprId]| {
        for &arg in args {
            f = a.intern_app(f, arg);
        }
        f
    };
    let mk_pi = |a: &mut GlobalArena, tys: &[ExprId], mut body: ExprId| {
        for &ty in tys.iter().rev() {
            body = a.intern_forall(nx, ty, body, BinderInfo::Default);
        }
        body
    };
    let mk_lam = |a: &mut GlobalArena, tys: &[ExprId], mut body: ExprId| {
        for &ty in tys.iter().rev() {
            body = a.intern_lam(nx, ty, body, BinderInfo::Default);
        }
        body
    };

    // Canonical `Option`
    let nopt = a.intern_name_str(NameId::ANONYMOUS, "Option");
    let nnone = a.intern_name_str(nopt, "none");
    let nsome = a.intern_name_str(nopt, "some");
    let nopt_rec = a.intern_name_str(nopt, "rec");
    let opt_c = a.intern_const(nopt, &[lu]);
    let opt_ty = mk_pi(a, &[sort_u], sort_u);
    let opt_b0 = mk_app(a, opt_c, &[b0]);
    let opt_b1 = mk_app(a, opt_c, &[b1]);
    let none_ty = mk_pi(a, &[sort_u], opt_b0);
    let some_ty = mk_pi(a, &[sort_u, b0], opt_b1);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: nopt,
            level_params: Box::new([nu]),
            ty: opt_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([nopt]),
            ctors: Box::new([nnone, nsome]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: nnone,
                level_params: Box::new([nu]),
                ty: none_ty,
                indep_ind: nopt,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: nsome,
                level_params: Box::new([nu]),
                ty: some_ty,
                indep_ind: nopt,
                cidx: 1,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: nopt_rec,
            level_params: Box::new([nu]),
            ty: sort_u,
            all: Box::new([nopt]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: nnone,
                    nfields: 0,
                    rhs: type0,
                },
                RecursorRule {
                    ctor: nsome,
                    nfields: 1,
                    rhs: type0,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Canonical 1-ctor `PProd` (for `List.brecOn` style probes)
    let npprod = a.intern_name_str(NameId::ANONYMOUS, "PProd");
    let npprod_mk = a.intern_name_str(npprod, "mk");
    let npprod_rec = a.intern_name_str(npprod, "rec");
    let pprod_c = a.intern_const(npprod, &[]);
    let pprod_ty = mk_pi(a, &[type0, type0], type0);
    let pprod_ab = mk_app(a, pprod_c, &[b3, b2]);
    let pprod_mk_ty = mk_pi(a, &[type0, type0, b1, b1], pprod_ab);
    let pprod_rec_body = mk_app(a, b2, &[b1, b0]);
    let pprod_rec_rhs = mk_lam(
        a,
        &[type0, type0, type0, type0, type0, type0],
        pprod_rec_body,
    );
    a.push_inductive_block(
        vec![InductiveInfo {
            name: npprod,
            level_params: Box::new([]),
            ty: pprod_ty,
            num_params: 2,
            num_indices: 0,
            all: Box::new([npprod]),
            ctors: Box::new([npprod_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: npprod_mk,
            level_params: Box::new([]),
            ty: pprod_mk_ty,
            indep_ind: npprod,
            cidx: 0,
            num_params: 2,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: npprod_rec,
            level_params: Box::new([]),
            ty: type0,
            all: Box::new([npprod]),
            num_params: 2,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: npprod_mk,
                nfields: 2,
                rhs: pprod_rec_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Canonical (or reversed-field) `List.{u} : Type u -> Type u` + `List.rec`
    let lu_succ = a.intern_level(LevelNode::Succ(lu));
    let type_u = a.intern_sort(lu_succ);
    let nlist = a.intern_name_str(NameId::ANONYMOUS, "List");
    let nnil = a.intern_name_str(nlist, "nil");
    let ncons = a.intern_name_str(nlist, "cons");
    let nlist_rec = a.intern_name_str(nlist, "rec");
    let list_c = a.intern_const(nlist, &[lu]);
    let list_rec_c = a.intern_const(nlist_rec, &[lu]);
    let list_ty = mk_pi(a, &[type_u], type_u);
    let list_b0 = mk_app(a, list_c, &[b0]);
    let list_b1 = mk_app(a, list_c, &[b1]);
    let list_b2 = mk_app(a, list_c, &[b2]);
    let nil_ty = mk_pi(a, &[type_u], list_b0);
    let cons_ty = if reverse_list_cons {
        mk_pi(a, &[type_u, list_b0, b1], list_b2)
    } else {
        mk_pi(a, &[type_u, b0, list_b1], list_b2)
    };
    let lrec_nil_rhs = mk_lam(a, &[sort_u, type0, type0, type0], b1);
    let rec_call = mk_app(a, list_rec_c, &[b5, b4, b3, b2, b0]);
    let cons_body = mk_app(a, b2, &[b1, b0, rec_call]);
    let lrec_cons_rhs = mk_lam(a, &[sort_u, type0, type0, type0, type0, type0], cons_body);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: nlist,
            level_params: Box::new([nu]),
            ty: list_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([nlist]),
            ctors: Box::new([nnil, ncons]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: nnil,
                level_params: Box::new([nu]),
                ty: nil_ty,
                indep_ind: nlist,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: ncons,
                level_params: Box::new([nu]),
                ty: cons_ty,
                indep_ind: nlist,
                cidx: 1,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: nlist_rec,
            level_params: Box::new([nu]),
            ty: sort_u,
            all: Box::new([nlist]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: nnil,
                    nfields: 0,
                    rhs: lrec_nil_rhs,
                },
                RecursorRule {
                    ctor: ncons,
                    nfields: 2,
                    rhs: lrec_cons_rhs,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    (
        fx, nlist, nnil, ncons, nlist_rec, nnone, nsome, npprod, npprod_mk,
    )
}

#[test]
fn stdlib_list_concat_and_set_canonical_and_snoc_runtime() {
    use crate::types::{
        BinderInfo, Decl, DefinitionSafety, ExprId, LevelId, LevelNode, NameId, ReducibilityHints,
    };
    let (mut fx, nlist, nnil, ncons, nlist_rec, nnone, nsome, npprod, npprod_mk) =
        build_list_stdlib_fixture(false);
    let a = &mut fx.arena;
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let type0 = a.intern_sort(l1);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);
    let b4 = a.intern_bvar(4);
    let b5 = a.intern_bvar(5);
    let b6 = a.intern_bvar(6);
    let b8 = a.intern_bvar(8);
    let b10 = a.intern_bvar(10);
    let n0 = a.intern_nat_u64(0);
    let n1 = a.intern_nat_u64(1);
    let n100 = a.intern_nat_u64(100);
    let n200 = a.intern_nat_u64(200);
    let nat_c = a.intern_const(fx.nat, &[]);
    let nat_rec = a.intern_name_str(fx.nat, "rec");
    let nrec_c = a.intern_const(nat_rec, &[]);
    let add_c = a.intern_const(fx.nat_add, &[]);
    let lrec_c = a.intern_const(nlist_rec, &[l0]);
    let nil_c = a.intern_const(nnil, &[l0]);
    let cons_c = a.intern_const(ncons, &[l0]);
    let none_c = a.intern_const(nnone, &[l0]);
    let some_c = a.intern_const(nsome, &[l0]);
    let pprod_mk_c = a.intern_const(npprod_mk, &[]);

    let mk_app = |a: &mut GlobalArena, mut f: ExprId, args: &[ExprId]| {
        for &arg in args {
            f = a.intern_app(f, arg);
        }
        f
    };
    let mk_lam = |a: &mut GlobalArena, tys: &[ExprId], mut body: ExprId| {
        for &ty in tys.iter().rev() {
            body = a.intern_lam(nx, ty, body, BinderInfo::Default);
        }
        body
    };
    let push_def = |a: &mut GlobalArena, name: NameId, ty: ExprId, val: ExprId| {
        a.push_decl(Decl::Definition {
            name,
            level_params: Box::new([]),
            ty,
            val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([name]),
        });
    };

    // Canonical `List.length`
    let nlen = a.intern_name_str(nlist, "length");
    let ih_p1 = mk_app(a, add_c, &[b0, n1]);
    let step_len = mk_lam(a, &[type0, type0, nat_c], ih_p1);
    let len_body = mk_app(a, lrec_c, &[b1, type0, n0, step_len, b0]);
    let len_val = mk_lam(a, &[type0, type0], len_body);
    push_def(a, nlen, type0, len_val);

    // Canonical `List.get?`
    let nget_opt = a.intern_name_str(nlist, "get?");
    let none_b3 = mk_app(a, none_c, &[b3]);
    let opt_nil_fn = mk_lam(a, &[nat_c], none_b3);
    let ih_b1 = mk_app(a, b3, &[b1]);
    let nat_step_opt = mk_lam(a, &[nat_c, type0], ih_b1);
    let some_h = mk_app(a, some_c, &[b6, b3]);
    let k_rec = mk_app(a, nrec_c, &[type0, some_h, nat_step_opt, b0]);
    let opt_cons_fn = mk_lam(a, &[type0, type0, type0, nat_c], k_rec);
    let get_opt_body = mk_app(a, lrec_c, &[b2, type0, opt_nil_fn, opt_cons_fn, b1, b0]);
    let get_opt_val = mk_lam(a, &[type0, type0, nat_c], get_opt_body);
    push_def(a, nget_opt, type0, get_opt_val);

    // Canonical `List.getLast`
    let nget_last = a.intern_name_str(nlist, "getLast");
    let last_nil = mk_lam(a, &[type0], n0);
    // Inside `λ h_elem tl ih pf =>`: α=b6, h_elem=b3, tl=b2, ih=b1, pf=b0.
    let last_cons_nil = mk_lam(a, &[type0], b4);
    let last_cc_body = mk_app(a, b5, &[b0]);
    let last_cons_cons = mk_lam(a, &[type0, type0, type0, type0], last_cc_body);
    let last_cons_body = mk_app(
        a,
        lrec_c,
        &[b6, type0, last_cons_nil, last_cons_cons, b2, b0],
    );
    let last_cons = mk_lam(a, &[type0, type0, type0, type0], last_cons_body);
    let get_last_body = mk_app(a, lrec_c, &[b2, type0, last_nil, last_cons, b1, b0]);
    let get_last_val = mk_lam(a, &[type0, type0, type0], get_last_body);
    push_def(a, nget_last, type0, get_last_val);

    // Canonical `List.concat` via `PProd` / `brecOn`-style `proj 0 (List.rec ...)`!
    let nconcat = a.intern_name_str(nlist, "concat");
    let nil_b3 = mk_app(a, nil_c, &[b3]);
    let concat_nil_body = mk_app(a, cons_c, &[b3, b0, nil_b3]);
    let concat_nil_fn = mk_lam(a, &[type0], concat_nil_body);
    let concat_nil_pp = mk_app(a, pprod_mk_c, &[type0, type0, concat_nil_fn, n0]);
    let ih_proj0 = a.intern_proj(npprod, 0, b1);
    let ih_proj0_b0 = mk_app(a, ih_proj0, &[b0]);
    let concat_cons_body = mk_app(a, cons_c, &[b6, b3, ih_proj0_b0]);
    let concat_cons_fn = mk_lam(a, &[type0], concat_cons_body);
    let concat_cons_pp_body = mk_app(a, pprod_mk_c, &[type0, type0, concat_cons_fn, b0]);
    let concat_cons_pp = mk_lam(a, &[type0, type0, type0], concat_cons_pp_body);
    let concat_rec = mk_app(a, lrec_c, &[b2, type0, concat_nil_pp, concat_cons_pp, b1]);
    let concat_proj = a.intern_proj(npprod, 0, concat_rec);
    let concat_app = mk_app(a, concat_proj, &[b0]);
    let concat_val = mk_lam(a, &[type0, type0, type0], concat_app);
    push_def(a, nconcat, type0, concat_val);

    // Canonical `List.set` via `PProd` / `brecOn`-style `proj 0 (List.rec ...)`!
    let nset = a.intern_name_str(nlist, "set");
    let nil_b5 = mk_app(a, nil_c, &[b5]);
    let set_nil_fn = mk_lam(a, &[nat_c, type0], nil_b5);
    let set_nil_pp = mk_app(a, pprod_mk_c, &[type0, type0, set_nil_fn, n0]);
    // Inside `λ h t ih n b =>`: α=b8, h=b4, t=b3, ih=b2, n=b1, b=b0.
    // Inside `λ k _ =>`: α=b10, h=b6, t=b5, ih=b4, n=b3, b=b2, k=b1, _=b0.
    let set_zero = mk_app(a, cons_c, &[b8, b0, b3]);
    let set_ih_proj0 = a.intern_proj(npprod, 0, b4);
    let set_ih_call = mk_app(a, set_ih_proj0, &[b1, b2]);
    let set_succ_body = mk_app(a, cons_c, &[b10, b6, set_ih_call]);
    let set_succ = mk_lam(a, &[nat_c, type0], set_succ_body);
    let set_cons_body = mk_app(a, nrec_c, &[type0, set_zero, set_succ, b1]);
    let set_cons_fn = mk_lam(a, &[nat_c, type0], set_cons_body);
    let set_cons_pp_body = mk_app(a, pprod_mk_c, &[type0, type0, set_cons_fn, b0]);
    let set_cons_pp = mk_lam(a, &[type0, type0, type0], set_cons_pp_body);
    let set_rec = mk_app(a, lrec_c, &[b3, type0, set_nil_pp, set_cons_pp, b2]);
    let set_proj = a.intern_proj(npprod, 0, set_rec);
    let set_app = mk_app(a, set_proj, &[b1, b0]);
    let set_val = mk_lam(a, &[type0, type0, nat_c, type0], set_app);
    push_def(a, nset, type0, set_val);

    // Closed `Def` base list `[100, 200]` to test `SYM_TAG` base flattening.
    let nbase_list = a.intern_name_str(NameId::ANONYMOUS, "base_list");
    let nil_nat = mk_app(a, nil_c, &[nat_c]);
    let c200 = mk_app(a, cons_c, &[nat_c, n200, nil_nat]);
    let c100 = mk_app(a, cons_c, &[nat_c, n100, c200]);
    push_def(a, nbase_list, type0, c100);

    // `head_or_0 xs := List.rec Nat (λ _ => Nat) 0 (λ h _ _ => h) xs`
    let nhead = a.intern_name_str(NameId::ANONYMOUS, "head_or_0");
    let head_cons = mk_lam(a, &[nat_c, type0, nat_c], b2);
    let head_body = mk_app(a, lrec_c, &[nat_c, type0, n0, head_cons, b0]);
    let head_val = mk_lam(a, &[type0], head_body);
    push_def(a, nhead, type0, head_val);
    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&fx.arena);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let limit = view.decls.len() as u32;
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);

    // 1. Both `List.concat` and `List.set` certify cleanly via `#342` symbolic induction.
    assert_eq!(
        m.lookup_stdlib(nconcat.0, StdlibCandidate::ListConcat),
        Some(StdlibOp::ListConcat)
    );
    assert_eq!(
        m.lookup_stdlib(nset.0, StdlibCandidate::ListSet),
        Some(StdlibOp::ListSet)
    );
    assert_eq!(
        m.lookup_stdlib(nget_last.0, StdlibCandidate::ListGetLast),
        Some(StdlibOp::ListGetLast)
    );

    // 2. Build 600-element `ListSnoc` chain via `List.concat`; verify O(1) `length`, `getLast`,
    //    last-element `get?`, OOB `get?`, persistent prefix sharing, and flattening.
    let mut cur = DATA0_TAG | nnil.0;
    let mut prefix10 = 0u32;
    for i in 0u64..600 {
        let elem = m.num(i * 7).unwrap();
        let app = m.alloc(Cell::App(SYM_TAG | nconcat.0, 0)).unwrap();
        let app = m.alloc(Cell::App(app, cur)).unwrap();
        let app = m.alloc(Cell::App(app, elem)).unwrap();
        cur = m.drive::<false>(Control::Atom(app)).unwrap();
        assert!(matches!(m.s.cells[cur as usize], Cell::ListSnoc(_, _, kl) if kl as u64 == i + 1));
        if i == 9 {
            prefix10 = cur;
        }
    }
    // O(1) length
    let len_app = m.alloc(Cell::App(SYM_TAG | nlen.0, 0)).unwrap();
    let len_app = m.alloc(Cell::App(len_app, cur)).unwrap();
    let len_res = m.drive::<false>(Control::Atom(len_app)).unwrap();
    assert_eq!(m.as_u64(len_res), Some(600));

    // O(1) getLast
    let last_app = m.alloc(Cell::App(SYM_TAG | nget_last.0, 0)).unwrap();
    let last_app = m.alloc(Cell::App(last_app, cur)).unwrap();
    let last_app = m.alloc(Cell::App(last_app, 0)).unwrap();
    let last_res = m.drive::<false>(Control::Atom(last_app)).unwrap();
    assert_eq!(m.as_u64(last_res), Some(599 * 7));

    // O(1) last-index & OOB `List.get?` (does NOT flatten `cur`)
    let g599 = m.alloc(Cell::App(SYM_TAG | nget_opt.0, 0)).unwrap();
    let g599 = m.alloc(Cell::App(g599, cur)).unwrap();
    let g599 = m.alloc(Cell::App(g599, NUM_TAG | 599)).unwrap();
    let r599 = m.drive::<false>(Control::Atom(g599)).unwrap();
    assert!(
        matches!(m.s.cells[r599 as usize], Cell::Data1(c, v) if c == nsome.0 && m.as_u64(v) == Some(599 * 7))
    );
    assert!(matches!(m.s.cells[cur as usize], Cell::ListSnoc(_, _, 600)));

    let g600 = m.alloc(Cell::App(SYM_TAG | nget_opt.0, 0)).unwrap();
    let g600 = m.alloc(Cell::App(g600, cur)).unwrap();
    let g600 = m.alloc(Cell::App(g600, NUM_TAG | 600)).unwrap();
    assert_eq!(
        m.drive::<false>(Control::Atom(g600)).unwrap(),
        DATA0_TAG | nnone.0
    );

    // Flatten `cur` via `List.get? cur 0`, then check `cur[42]` AND persistent `prefix10`.
    let g0 = m.alloc(Cell::App(SYM_TAG | nget_opt.0, 0)).unwrap();
    let g0 = m.alloc(Cell::App(g0, cur)).unwrap();
    let g0 = m.alloc(Cell::App(g0, NUM_TAG)).unwrap();
    let r0 = m.drive::<false>(Control::Atom(g0)).unwrap();
    assert!(
        matches!(m.s.cells[r0 as usize], Cell::Data1(c, v) if c == nsome.0 && m.as_u64(v) == Some(0))
    );
    assert!(matches!(m.s.cells[cur as usize], Cell::Alias(_)));
    assert!(matches!(
        m.s.cells[prefix10 as usize],
        Cell::ListSnoc(_, _, 10)
    ));

    let g42 = m.alloc(Cell::App(SYM_TAG | nget_opt.0, 0)).unwrap();
    let g42 = m.alloc(Cell::App(g42, cur)).unwrap();
    let g42 = m.alloc(Cell::App(g42, NUM_TAG | 42)).unwrap();
    let r42 = m.drive::<false>(Control::Atom(g42)).unwrap();
    assert!(
        matches!(m.s.cells[r42 as usize], Cell::Data1(c, v) if c == nsome.0 && m.as_u64(v) == Some(42 * 7))
    );

    let p10_len = m.alloc(Cell::App(SYM_TAG | nlen.0, 0)).unwrap();
    let p10_len = m.alloc(Cell::App(p10_len, prefix10)).unwrap();
    let p10_res = m.drive::<false>(Control::Atom(p10_len)).unwrap();
    assert_eq!(m.as_u64(p10_res), Some(10));

    // 3. `SYM_TAG` def base `[100, 200]` + 2 snocs -> `[100, 200, 300, 400]`
    let s1 = m.alloc(Cell::App(SYM_TAG | nconcat.0, 0)).unwrap();
    let s1 = m.alloc(Cell::App(s1, SYM_TAG | nbase_list.0)).unwrap();
    let s1 = m.alloc(Cell::App(s1, NUM_TAG | 300)).unwrap();
    let s2 = m.alloc(Cell::App(SYM_TAG | nconcat.0, 0)).unwrap();
    let s2 = m.alloc(Cell::App(s2, s1)).unwrap();
    let s2 = m.alloc(Cell::App(s2, NUM_TAG | 400)).unwrap();
    let s2_val = m.drive::<false>(Control::Atom(s2)).unwrap();
    let len_s2 = m.alloc(Cell::App(SYM_TAG | nlen.0, 0)).unwrap();
    let len_s2 = m.alloc(Cell::App(len_s2, s2_val)).unwrap();
    let len_s2_res = m.drive::<false>(Control::Atom(len_s2)).unwrap();
    assert_eq!(m.as_u64(len_s2_res), Some(4));
    for (idx, exp) in [(0u32, 100u64), (1, 200), (2, 300), (3, 400)] {
        let g = m.alloc(Cell::App(SYM_TAG | nget_opt.0, 0)).unwrap();
        let g = m.alloc(Cell::App(g, s2_val)).unwrap();
        let g = m.alloc(Cell::App(g, NUM_TAG | idx)).unwrap();
        let rv = m.drive::<false>(Control::Atom(g)).unwrap();
        assert!(
            matches!(m.s.cells[rv as usize], Cell::Data1(c, v) if c == nsome.0 && m.as_u64(v) == Some(exp))
        );
    }

    // 4. Lazy tail preservation: `head_or_0 (List.concat (42 :: stuck) 99) == 42` without forcing `stuck`!
    let stuck = m.alloc(Cell::Empty).unwrap();
    let lazy_list = m.alloc(Cell::Data2(ncons.0, NUM_TAG | 42, stuck)).unwrap();
    let snoc_lazy = m.alloc(Cell::App(SYM_TAG | nconcat.0, 0)).unwrap();
    let snoc_lazy = m.alloc(Cell::App(snoc_lazy, lazy_list)).unwrap();
    let snoc_lazy = m.alloc(Cell::App(snoc_lazy, NUM_TAG | 99)).unwrap();
    let hd_app = m.alloc(Cell::App(SYM_TAG | nhead.0, snoc_lazy)).unwrap();
    let hd_res = m.drive::<false>(Control::Atom(hd_app)).unwrap();
    assert_eq!(m.as_u64(hd_res), Some(42));

    // 5. `disjoint` on `ListSnoc` vs `nil` and `cons` lists
    let snoc_a = m
        .alloc(Cell::ListSnoc(DATA0_TAG | nnil.0, NUM_TAG | 1, 1))
        .unwrap();
    let snoc_ab = m.alloc(Cell::ListSnoc(snoc_a, NUM_TAG | 2, 2)).unwrap();
    let cons_b = m
        .alloc(Cell::Data2(ncons.0, NUM_TAG | 2, DATA0_TAG | nnil.0))
        .unwrap();
    let cons_ab = m.alloc(Cell::Data2(ncons.0, NUM_TAG | 1, cons_b)).unwrap();
    let cons_ac = {
        let c = m
            .alloc(Cell::Data2(ncons.0, NUM_TAG | 3, DATA0_TAG | nnil.0))
            .unwrap();
        m.alloc(Cell::Data2(ncons.0, NUM_TAG | 1, c)).unwrap()
    };
    assert_eq!(
        m.disjoint(snoc_ab, DATA0_TAG | nnil.0, 64),
        DisjointStatus::Disjoint
    );
    assert_eq!(m.disjoint(snoc_ab, cons_ac, 64), DisjointStatus::Disjoint);
    assert_eq!(m.disjoint(snoc_ab, cons_ab, 64), DisjointStatus::Equal);

    // 6. `List.set`: in-bounds (0, middle, last), OOB (including empty + stuck idx), on `ListSnoc`,
    //    and across lazy spine thunk + GC evacuation!
    let stuck_idx = m.alloc(Cell::Empty).unwrap();
    let set_nil = m.alloc(Cell::App(SYM_TAG | nset.0, 0)).unwrap();
    let set_nil = m.alloc(Cell::App(set_nil, DATA0_TAG | nnil.0)).unwrap();
    let set_nil = m.alloc(Cell::App(set_nil, stuck_idx)).unwrap();
    let set_nil = m.alloc(Cell::App(set_nil, NUM_TAG | 77)).unwrap();
    assert_eq!(
        m.drive::<false>(Control::Atom(set_nil)).unwrap(),
        DATA0_TAG | nnil.0
    );

    // Set index 1 on `ListSnoc([10, 20], 30)` -> `[10, 999, 30]`
    let l10 = m
        .alloc(Cell::ListSnoc(DATA0_TAG | nnil.0, NUM_TAG | 10, 1))
        .unwrap();
    let l20 = m.alloc(Cell::ListSnoc(l10, NUM_TAG | 20, 2)).unwrap();
    let l30 = m.alloc(Cell::ListSnoc(l20, NUM_TAG | 30, 3)).unwrap();
    let set1 = m.alloc(Cell::App(SYM_TAG | nset.0, 0)).unwrap();
    let set1 = m.alloc(Cell::App(set1, l30)).unwrap();
    let set1 = m.alloc(Cell::App(set1, NUM_TAG | 1)).unwrap();
    let set1 = m.alloc(Cell::App(set1, NUM_TAG | 999)).unwrap();
    let set1_res = m.drive::<false>(Control::Atom(set1)).unwrap();
    for (idx, exp) in [(0u32, 10u64), (1, 999), (2, 30)] {
        let g = m.alloc(Cell::App(SYM_TAG | nget_opt.0, 0)).unwrap();
        let g = m.alloc(Cell::App(g, set1_res)).unwrap();
        let g = m.alloc(Cell::App(g, NUM_TAG | idx)).unwrap();
        let rv = m.drive::<false>(Control::Atom(g)).unwrap();
        assert!(
            matches!(m.s.cells[rv as usize], Cell::Data1(c, v) if c == nsome.0 && m.as_u64(v) == Some(exp))
        );
    }
    // OOB `List.set` leaves list unchanged
    let set_oob = m.alloc(Cell::App(SYM_TAG | nset.0, 0)).unwrap();
    let set_oob = m.alloc(Cell::App(set_oob, set1_res)).unwrap();
    let set_oob = m.alloc(Cell::App(set_oob, NUM_TAG | 10)).unwrap();
    let set_oob = m.alloc(Cell::App(set_oob, NUM_TAG | 888)).unwrap();
    assert_eq!(m.drive::<false>(Control::Atom(set_oob)).unwrap(), set1_res);

    // Lazy spine thunk in `List.set` with tight GC threshold to exercise `Need::StdlibListSetWalk` GC!
    let lazy_tail_list = m
        .alloc(Cell::Data2(ncons.0, NUM_TAG | 11, SYM_TAG | nbase_list.0))
        .unwrap(); // `[11, 100, 200]`
    m.threshold = m.s.cells.len() + 2;
    let set_lazy = m.alloc(Cell::App(SYM_TAG | nset.0, 0)).unwrap();
    let set_lazy = m.alloc(Cell::App(set_lazy, lazy_tail_list)).unwrap();
    let set_lazy = m.alloc(Cell::App(set_lazy, NUM_TAG | 2)).unwrap();
    let set_lazy = m.alloc(Cell::App(set_lazy, NUM_TAG | 555)).unwrap();
    let set_lazy_res = m.drive::<false>(Control::Atom(set_lazy)).unwrap();
    for (idx, exp) in [(0u32, 11u64), (1, 100), (2, 555)] {
        let g = m.alloc(Cell::App(SYM_TAG | nget_opt.0, 0)).unwrap();
        let g = m.alloc(Cell::App(g, set_lazy_res)).unwrap();
        let g = m.alloc(Cell::App(g, NUM_TAG | idx)).unwrap();
        let rv = m.drive::<false>(Control::Atom(g)).unwrap();
        assert!(
            matches!(m.s.cells[rv as usize], Cell::Data1(c, v) if c == nsome.0 && m.as_u64(v) == Some(exp))
        );
    }
}

#[test]
fn stdlib_list_concat_rejects_forged_definitions() {
    use crate::types::{
        BinderInfo, Decl, DefinitionSafety, ExprId, LevelId, LevelNode, NameId, ReducibilityHints,
    };

    // Case 1: Forged `List.concat` (`fun _ xs _ => xs`) MUST NOT certify and must return `[]`.
    {
        let (mut fx, nlist, nnil, _, _, _, _, _, _) = build_list_stdlib_fixture(false);
        let a = &mut fx.arena;
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b1 = a.intern_bvar(1);
        let mut body = b1;
        for _ in 0..3 {
            body = a.intern_lam(nx, type0, body, BinderInfo::Default);
        }
        let nconcat = a.intern_name_str(nlist, "concat");
        a.push_decl(Decl::Definition {
            name: nconcat,
            level_params: Box::new([]),
            ty: type0,
            val: body,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nconcat]),
        });
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&fx.arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );
        assert_eq!(
            m.lookup_stdlib(nconcat.0, StdlibCandidate::ListConcat),
            None
        );
        let app = m.alloc(Cell::App(SYM_TAG | nconcat.0, 0)).unwrap();
        let app = m.alloc(Cell::App(app, DATA0_TAG | nnil.0)).unwrap();
        let app = m.alloc(Cell::App(app, NUM_TAG | 7)).unwrap();
        assert_eq!(
            m.drive::<false>(Control::Atom(app)).unwrap(),
            DATA0_TAG | nnil.0
        );
    }

    // Case 2: Forged `List.concat` with right `nil` base (`[a]`) and `List.rec` wrapper,
    //         but forged `minor_cons` returning `cons h tl` (dropping `ih a`) MUST NOT certify!
    {
        let (mut fx, nlist, nnil, ncons, nlist_rec, _, _, _, _) = build_list_stdlib_fixture(false);
        let a = &mut fx.arena;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b6 = a.intern_bvar(6);
        let mk_app = |a: &mut GlobalArena, mut f: ExprId, args: &[ExprId]| {
            for &arg in args {
                f = a.intern_app(f, arg);
            }
            f
        };
        let mk_lam = |a: &mut GlobalArena, tys: &[ExprId], mut body: ExprId| {
            for &ty in tys.iter().rev() {
                body = a.intern_lam(nx, ty, body, BinderInfo::Default);
            }
            body
        };
        let lrec_c = a.intern_const(nlist_rec, &[l0]);
        let nil_c = a.intern_const(nnil, &[l0]);
        let cons_c = a.intern_const(ncons, &[l0]);
        let nconcat = a.intern_name_str(nlist, "concat");
        let nil_b3 = mk_app(a, nil_c, &[b3]);
        let minor_nil_body = mk_app(a, cons_c, &[b3, b0, nil_b3]);
        let minor_nil = mk_lam(a, &[type0], minor_nil_body);
        // Forged step: `λ h t ih a => cons α h t` (drops `a`, never calls `ih a`!)
        let forged_cons_body = mk_app(a, cons_c, &[b6, b3, b2]);
        let forged_cons = mk_lam(a, &[type0, type0, type0, type0], forged_cons_body);
        let val_body = mk_app(a, lrec_c, &[b2, type0, minor_nil, forged_cons, b1, b0]);
        let val = mk_lam(a, &[type0, type0, type0], val_body);
        a.push_decl(Decl::Definition {
            name: nconcat,
            level_params: Box::new([]),
            ty: type0,
            val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nconcat]),
        });
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&fx.arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );
        assert_eq!(
            m.lookup_stdlib(nconcat.0, StdlibCandidate::ListConcat),
            None,
            "#342: forged List.concat ignoring ih must NEVER certify"
        );
        let one_list = m
            .alloc(Cell::Data2(ncons.0, NUM_TAG | 1, DATA0_TAG | nnil.0))
            .unwrap();
        let app = m.alloc(Cell::App(SYM_TAG | nconcat.0, 0)).unwrap();
        let app = m.alloc(Cell::App(app, one_list)).unwrap();
        let app = m.alloc(Cell::App(app, NUM_TAG | 7)).unwrap();
        let res = m.drive::<false>(Control::Atom(app)).unwrap();
        assert!(matches!(
            m.s.cells[res as usize],
            Cell::Data2(c, hd, tl) if c == ncons.0 && m.as_u64(hd) == Some(1) && tl == DATA0_TAG | nnil.0
        ));
    }

    // Case 3: Reversed `List.cons` field order (#342) MUST reject `List.concat`.
    {
        let (mut fx, nlist, nnil, ncons, nlist_rec, _, _, _, _) = build_list_stdlib_fixture(true);
        let a = &mut fx.arena;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b6 = a.intern_bvar(6);
        let mk_app = |a: &mut GlobalArena, mut f: ExprId, args: &[ExprId]| {
            for &arg in args {
                f = a.intern_app(f, arg);
            }
            f
        };
        let mk_lam = |a: &mut GlobalArena, tys: &[ExprId], mut body: ExprId| {
            for &ty in tys.iter().rev() {
                body = a.intern_lam(nx, ty, body, BinderInfo::Default);
            }
            body
        };
        let lrec_c = a.intern_const(nlist_rec, &[l0]);
        let nil_c = a.intern_const(nnil, &[l0]);
        let cons_c = a.intern_const(ncons, &[l0]);
        let nconcat = a.intern_name_str(nlist, "concat");
        let nil_b3 = mk_app(a, nil_c, &[b3]);
        let minor_nil_body = mk_app(a, cons_c, &[b3, b0, nil_b3]);
        let minor_nil = mk_lam(a, &[type0], minor_nil_body);
        let ih_b0 = mk_app(a, b1, &[b0]);
        let minor_cons_body = mk_app(a, cons_c, &[b6, b3, ih_b0]);
        let minor_cons = mk_lam(a, &[type0, type0, type0, type0], minor_cons_body);
        let val_body = mk_app(a, lrec_c, &[b2, type0, minor_nil, minor_cons, b1, b0]);
        let val = mk_lam(a, &[type0, type0, type0], val_body);
        a.push_decl(Decl::Definition {
            name: nconcat,
            level_params: Box::new([]),
            ty: type0,
            val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nconcat]),
        });
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&fx.arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );
        assert_eq!(
            m.lookup_stdlib(nconcat.0, StdlibCandidate::ListConcat),
            None
        );
    }
}

#[test]
fn stdlib_list_set_rejects_forged_definitions() {
    use crate::types::{
        BinderInfo, Decl, DefinitionSafety, ExprId, LevelId, LevelNode, NameId, ReducibilityHints,
    };

    // Case 1: Forged `List.set` = `fun _ xs _ _ => xs` MUST NOT certify.
    {
        let (mut fx, nlist, nnil, ncons, _, _, _, _, _) = build_list_stdlib_fixture(false);
        let a = &mut fx.arena;
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b2 = a.intern_bvar(2);
        let mut body = b2;
        for _ in 0..4 {
            body = a.intern_lam(nx, type0, body, BinderInfo::Default);
        }
        let nset = a.intern_name_str(nlist, "set");
        a.push_decl(Decl::Definition {
            name: nset,
            level_params: Box::new([]),
            ty: type0,
            val: body,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nset]),
        });
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&fx.arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );
        assert_eq!(m.lookup_stdlib(nset.0, StdlibCandidate::ListSet), None);
        let xs = m
            .alloc(Cell::Data2(ncons.0, NUM_TAG | 10, DATA0_TAG | nnil.0))
            .unwrap();
        let app = m.alloc(Cell::App(SYM_TAG | nset.0, 0)).unwrap();
        let app = m.alloc(Cell::App(app, xs)).unwrap();
        let app = m.alloc(Cell::App(app, NUM_TAG)).unwrap();
        let app = m.alloc(Cell::App(app, NUM_TAG | 99)).unwrap();
        assert_eq!(m.drive::<false>(Control::Atom(app)).unwrap(), xs);
    }

    // Case 2: Forged `List.set` with right `nil` + right `succ`, but forged `0` step keeping
    //         old head `h` instead of `v` -> MUST NOT certify!
    // Case 3: Forged `List.set` with right `nil` + right `0`, but forged `succ` step returning
    //         `cons h tl` instead of `cons h (ih k v)` -> MUST NOT certify!
    for forge_succ in [false, true] {
        let (mut fx, nlist, nnil, ncons, nlist_rec, _, _, _, _) = build_list_stdlib_fixture(false);
        let a = &mut fx.arena;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);
        let b5 = a.intern_bvar(5);
        let b6 = a.intern_bvar(6);
        let b8 = a.intern_bvar(8);
        let b10 = a.intern_bvar(10);
        let nat_c = a.intern_const(fx.nat, &[]);
        let nat_rec = a.intern_name_str(fx.nat, "rec");
        let nrec_c = a.intern_const(nat_rec, &[]);
        let lrec_c = a.intern_const(nlist_rec, &[l0]);
        let nil_c = a.intern_const(nnil, &[l0]);
        let cons_c = a.intern_const(ncons, &[l0]);
        let mk_app = |a: &mut GlobalArena, mut f: ExprId, args: &[ExprId]| {
            for &arg in args {
                f = a.intern_app(f, arg);
            }
            f
        };
        let mk_lam = |a: &mut GlobalArena, tys: &[ExprId], mut body: ExprId| {
            for &ty in tys.iter().rev() {
                body = a.intern_lam(nx, ty, body, BinderInfo::Default);
            }
            body
        };
        let nset = a.intern_name_str(nlist, "set");
        let nil_b5 = mk_app(a, nil_c, &[b5]);
        let set_nil = mk_lam(a, &[nat_c, type0], nil_b5);
        // Inside `λ h t ih n b =>`: α=b8, h=b4, t=b3, ih=b2, n=b1, b=b0.
        // Inside `λ k _ =>`: α=b10, h=b6, t=b5, ih=b4, n=b3, b=b2, k=b1, _=b0.
        let set_zero = if !forge_succ {
            mk_app(a, cons_c, &[b8, b4, b3]) // FORGED: keeps `h` (b4) instead of `v` (b0)!
        } else {
            mk_app(a, cons_c, &[b8, b0, b3])
        };
        let set_succ = if forge_succ {
            let forged_succ_body = mk_app(a, cons_c, &[b10, b6, b5]);
            mk_lam(a, &[nat_c, type0], forged_succ_body) // FORGED: drops `ih k v`!
        } else {
            let ih_kv = mk_app(a, b4, &[b1, b2]);
            let succ_body = mk_app(a, cons_c, &[b10, b6, ih_kv]);
            mk_lam(a, &[nat_c, type0], succ_body)
        };
        let set_cons_body = mk_app(a, nrec_c, &[type0, set_zero, set_succ, b1]);
        let set_cons = mk_lam(a, &[type0, type0, type0, nat_c, type0], set_cons_body);
        let set_body = mk_app(a, lrec_c, &[b3, type0, set_nil, set_cons, b2, b1, b0]);
        let set_val = mk_lam(a, &[type0, type0, nat_c, type0], set_body);
        a.push_decl(Decl::Definition {
            name: nset,
            level_params: Box::new([]),
            ty: type0,
            val: set_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nset]),
        });
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&fx.arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );
        assert_eq!(
            m.lookup_stdlib(nset.0, StdlibCandidate::ListSet),
            None,
            "#342: forged List.set (forge_succ={forge_succ}) must NEVER certify"
        );
        // Verify forged definition executes faithfully without shortcutting!
        let c20 = m
            .alloc(Cell::Data2(ncons.0, NUM_TAG | 20, DATA0_TAG | nnil.0))
            .unwrap();
        let c10 = m.alloc(Cell::Data2(ncons.0, NUM_TAG | 10, c20)).unwrap();
        let idx = if forge_succ { NUM_TAG | 1 } else { NUM_TAG };
        let app = m.alloc(Cell::App(SYM_TAG | nset.0, 0)).unwrap();
        let app = m.alloc(Cell::App(app, c10)).unwrap();
        let app = m.alloc(Cell::App(app, idx)).unwrap();
        let app = m.alloc(Cell::App(app, NUM_TAG | 99)).unwrap();
        let res = m.drive::<false>(Control::Atom(app)).unwrap();
        let Cell::Data2(c0, h0, t0) = m.s.cells[res as usize] else {
            panic!("expected cons");
        };
        assert_eq!(c0, ncons.0);
        assert_eq!(m.as_u64(h0), Some(10));
        let Cell::Data2(c1, h1, _) = m.s.cells[m.deref(t0) as usize] else {
            panic!("expected second cons");
        };
        assert_eq!(c1, ncons.0);
        assert_eq!(m.as_u64(h1), Some(20));
    }
}

#[test]
fn stdlib_list_snoc_alternating_stack_gc_fuel_stress() {
    use crate::types::{
        BinderInfo, Decl, DefinitionSafety, ExprId, LevelId, LevelNode, NameId, ReducibilityHints,
    };

    // Build an arena with canonical `List`, `Option`, `Fin`, `Nat`, `List.length`, `List.get?`,
    // `List.get`, `List.getLast`, `List.concat`, `List.set`, plus a lazy `base_list` def.
    let build_arena = || {
        let (mut fx, nlist, nnil, ncons, nlist_rec, nnone, nsome, npprod, npprod_mk) =
            build_list_stdlib_fixture(false);
        let a = &mut fx.arena;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);
        let b5 = a.intern_bvar(5);
        let b6 = a.intern_bvar(6);
        let b7 = a.intern_bvar(7);
        let b8 = a.intern_bvar(8);
        let b9 = a.intern_bvar(9);
        let b10 = a.intern_bvar(10);
        let n0 = a.intern_nat_u64(0);
        let n1 = a.intern_nat_u64(1);
        let nat_c = a.intern_const(fx.nat, &[]);
        let nat_rec = a.intern_name_str(fx.nat, "rec");
        let nrec_c = a.intern_const(nat_rec, &[]);
        let fin_rec = a.intern_name_str(fx.fin, "rec");
        let fin_rec_c = a.intern_const(fin_rec, &[l0]);
        let fin_mk_c = a.intern_const(fx.fin_mk, &[]);
        let add_c = a.intern_const(fx.nat_add, &[]);
        let lrec_c = a.intern_const(nlist_rec, &[l0]);
        let nil_c = a.intern_const(nnil, &[l0]);
        let cons_c = a.intern_const(ncons, &[l0]);
        let none_c = a.intern_const(nnone, &[l0]);
        let some_c = a.intern_const(nsome, &[l0]);
        let pprod_mk_c = a.intern_const(npprod_mk, &[]);
        let mk_app = |a: &mut GlobalArena, mut f: ExprId, args: &[ExprId]| {
            for &arg in args {
                f = a.intern_app(f, arg);
            }
            f
        };
        let mk_lam = |a: &mut GlobalArena, tys: &[ExprId], mut body: ExprId| {
            for &ty in tys.iter().rev() {
                body = a.intern_lam(nx, ty, body, BinderInfo::Default);
            }
            body
        };
        let push_def = |a: &mut GlobalArena, name: NameId, ty: ExprId, val: ExprId| {
            a.push_decl(Decl::Definition {
                name,
                level_params: Box::new([]),
                ty,
                val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([name]),
            });
        };

        // `List.length`
        let nlen = a.intern_name_str(nlist, "length");
        let ih_p1 = mk_app(a, add_c, &[b0, n1]);
        let step_len = mk_lam(a, &[type0, type0, nat_c], ih_p1);
        let len_body = mk_app(a, lrec_c, &[b1, type0, n0, step_len, b0]);
        let len_val = mk_lam(a, &[type0, type0], len_body);
        push_def(a, nlen, type0, len_val);

        // `List.get?`
        let nget_opt = a.intern_name_str(nlist, "get?");
        let none_b3 = mk_app(a, none_c, &[b3]);
        let opt_nil_fn = mk_lam(a, &[nat_c], none_b3);
        let ih_b1 = mk_app(a, b3, &[b1]);
        let nat_step_opt = mk_lam(a, &[nat_c, type0], ih_b1);
        let some_h = mk_app(a, some_c, &[b6, b3]);
        let k_rec = mk_app(a, nrec_c, &[type0, some_h, nat_step_opt, b0]);
        let opt_cons_fn = mk_lam(a, &[type0, type0, type0, nat_c], k_rec);
        let get_opt_body = mk_app(a, lrec_c, &[b2, type0, opt_nil_fn, opt_cons_fn, b1, b0]);
        let get_opt_val = mk_lam(a, &[type0, type0, nat_c], get_opt_body);
        push_def(a, nget_opt, type0, get_opt_val);

        // `List.get` (canonical `List.rec` + `Fin.rec` + `Nat.rec`)
        let nget = a.intern_name_str(nlist, "get");
        let get_nil = mk_lam(a, &[type0], n0);
        // Inside `λ h t ih fin =>`: α=b6, h=b3, t=b2, ih=b1, fin=b0.
        // Inside `Fin.rec _ _ (λ i pf => ...) fin`: α=b8, h=b5, t=b4, ih=b3, fin=b2, i=b1, pf=b0.
        // Inside `Nat.rec _ h (λ k _ => ih (Fin.mk _ k pf)) i`: k=b1, _=b0, pf=b2, ih=b5, h=b7.
        let fin_k_pf = mk_app(a, fin_mk_c, &[n0, b1, b2]);
        let get_ih_call = mk_app(a, b5, &[fin_k_pf]);
        let get_nat_step = mk_lam(a, &[nat_c, type0], get_ih_call);
        let get_nat_rec = mk_app(a, nrec_c, &[type0, b5, get_nat_step, b1]);
        let get_fin_minor = mk_lam(a, &[nat_c, type0], get_nat_rec);
        let get_fin_rec = mk_app(a, fin_rec_c, &[n0, type0, get_fin_minor, b0]);
        let get_cons = mk_lam(a, &[type0, type0, type0, type0], get_fin_rec);
        let get_body = mk_app(a, lrec_c, &[b2, type0, get_nil, get_cons, b1, b0]);
        let get_val = mk_lam(a, &[type0, type0, type0], get_body);
        push_def(a, nget, type0, get_val);

        // `List.getLast`
        let nget_last = a.intern_name_str(nlist, "getLast");
        let last_nil = mk_lam(a, &[type0], n0);
        let last_cons_nil = mk_lam(a, &[type0], b4);
        let last_cc_body = mk_app(a, b5, &[b0]);
        let last_cons_cons = mk_lam(a, &[type0, type0, type0, type0], last_cc_body);
        let last_cons_body = mk_app(
            a,
            lrec_c,
            &[b6, type0, last_cons_nil, last_cons_cons, b2, b0],
        );
        let last_cons = mk_lam(a, &[type0, type0, type0, type0], last_cons_body);
        let get_last_body = mk_app(a, lrec_c, &[b2, type0, last_nil, last_cons, b1, b0]);
        let get_last_val = mk_lam(a, &[type0, type0, type0], get_last_body);
        push_def(a, nget_last, type0, get_last_val);

        // `List.concat` (`brecOn` style)
        let nconcat = a.intern_name_str(nlist, "concat");
        let nil_b3 = mk_app(a, nil_c, &[b3]);
        let concat_nil_body = mk_app(a, cons_c, &[b3, b0, nil_b3]);
        let concat_nil_fn = mk_lam(a, &[type0], concat_nil_body);
        let concat_nil_pp = mk_app(a, pprod_mk_c, &[type0, type0, concat_nil_fn, n0]);
        let ih_proj0 = a.intern_proj(npprod, 0, b1);
        let ih_proj0_b0 = mk_app(a, ih_proj0, &[b0]);
        let concat_cons_body = mk_app(a, cons_c, &[b6, b3, ih_proj0_b0]);
        let concat_cons_fn = mk_lam(a, &[type0], concat_cons_body);
        let concat_cons_pp_body = mk_app(a, pprod_mk_c, &[type0, type0, concat_cons_fn, b0]);
        let concat_cons_pp = mk_lam(a, &[type0, type0, type0], concat_cons_pp_body);
        let concat_rec = mk_app(a, lrec_c, &[b2, type0, concat_nil_pp, concat_cons_pp, b1]);
        let concat_proj = a.intern_proj(npprod, 0, concat_rec);
        let concat_app = mk_app(a, concat_proj, &[b0]);
        let concat_val = mk_lam(a, &[type0, type0, type0], concat_app);
        push_def(a, nconcat, type0, concat_val);

        // `List.set` (`brecOn` style)
        let nset = a.intern_name_str(nlist, "set");
        let nil_b5 = mk_app(a, nil_c, &[b5]);
        let set_nil_fn = mk_lam(a, &[nat_c, type0], nil_b5);
        let set_nil_pp = mk_app(a, pprod_mk_c, &[type0, type0, set_nil_fn, n0]);
        let set_zero = mk_app(a, cons_c, &[b8, b0, b3]);
        let set_ih_proj0 = a.intern_proj(npprod, 0, b4);
        let set_ih_call = mk_app(a, set_ih_proj0, &[b1, b2]);
        let set_succ_body = mk_app(a, cons_c, &[b10, b6, set_ih_call]);
        let set_succ = mk_lam(a, &[nat_c, type0], set_succ_body);
        let set_cons_body = mk_app(a, nrec_c, &[type0, set_zero, set_succ, b1]);
        let set_cons_fn = mk_lam(a, &[nat_c, type0], set_cons_body);
        let set_cons_pp_body = mk_app(a, pprod_mk_c, &[type0, type0, set_cons_fn, b0]);
        let set_cons_pp = mk_lam(a, &[type0, type0, type0], set_cons_pp_body);
        let set_rec = mk_app(a, lrec_c, &[b3, type0, set_nil_pp, set_cons_pp, b2]);
        let set_proj = a.intern_proj(npprod, 0, set_rec);
        let set_app = mk_app(a, set_proj, &[b1, b0]);
        let set_val = mk_lam(a, &[type0, type0, nat_c, type0], set_app);
        push_def(a, nset, type0, set_val);

        // Lazy base list `base_nil := List.nil Nat` to exercise `continue_flatten_list_snoc`
        let nbase_nil = a.intern_name_str(NameId::ANONYMOUS, "base_nil");
        let nil_nat = mk_app(a, nil_c, &[nat_c]);
        push_def(a, nbase_nil, type0, nil_nat);

        let _ = (b7, b9);
        a.finalize_readonly();
        (
            fx, nnil, ncons, nsome, nlen, nget_opt, nget, nget_last, nconcat, nset, nbase_nil,
        )
    };

    // Run on a 1 MiB stack thread to guarantee zero unbounded mutual Rust recursion!
    let handle = std::thread::Builder::new()
        .name("list-snoc-1mib-stress".to_string())
        .stack_size(1024 * 1024)
        .spawn(move || {
            let (fx, nnil, ncons, nsome, nlen, nget_opt, nget, nget_last, nconcat, nset, nbase_nil) =
                build_arena();
            let owned = OwnedProgram::from_arena(&fx.arena, CheckPolicy::StrictArena, 1).unwrap();
            let view = owned.view(&fx.arena);
            let prim = Primitives::new(&view);
            let nats = SharedNaturals::default();
            let limit = view.decls.len() as u32;
            let mut scratch = ComputeScratch::default();

            let build_sym = |m: &mut Machine<'_>, n: u32| -> T {
                let mut cur = DATA0_TAG | nnil.0;
                for k in 1..=n {
                    let c = m.alloc(Cell::Data2(ncons.0, NUM_TAG | k, cur)).unwrap();
                    cur = m.alloc(Cell::ListSnoc(c, NUM_TAG | k, 0)).unwrap();
                }
                cur
            };

            // 1. `(sym 25_000).length == 50_000` on 1 MiB stack, populates `list_len_cache`
            //    and decrements `fuel`.
            {
                let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
                assert_eq!(
                    m.lookup_stdlib(nlen.0, StdlibCandidate::ListLength),
                    Some(StdlibOp::ListLength)
                );
                assert_eq!(
                    m.lookup_stdlib(nget_opt.0, StdlibCandidate::ListGetOpt),
                    Some(StdlibOp::ListGetOpt)
                );
                assert_eq!(
                    m.lookup_stdlib(nget.0, StdlibCandidate::ListGet),
                    Some(StdlibOp::ListGet)
                );
                assert_eq!(
                    m.lookup_stdlib(nget_last.0, StdlibCandidate::ListGetLast),
                    Some(StdlibOp::ListGetLast)
                );
                assert_eq!(
                    m.lookup_stdlib(nconcat.0, StdlibCandidate::ListConcat),
                    Some(StdlibOp::ListConcat)
                );
                assert_eq!(
                    m.lookup_stdlib(nset.0, StdlibCandidate::ListSet),
                    Some(StdlibOp::ListSet)
                );

                let sym_25k = build_sym(&mut m, 25_000);
                let fuel_before = m.fuel;
                let app = m.alloc(Cell::App(SYM_TAG | nlen.0, 0)).unwrap();
                let app = m.alloc(Cell::App(app, sym_25k)).unwrap();
                let res = m.drive::<false>(Control::Atom(app)).unwrap();
                assert_eq!(m.as_u64(res), Some(50_000));
                assert!(
                    fuel_before - m.fuel >= 25_000,
                    "step_list_length_slow must charge fuel for ListSnoc walk"
                );
                let slot = (sym_25k.wrapping_mul(0x9e37_79b1) >> 29) as usize;
                assert_eq!(
                    m.s.list_len_cache[slot],
                    (sym_25k, 50_000),
                    "step_list_length_slow must preserve orig and populate list_len_cache"
                );
            }

            // 2. `(sym 25_000).get? 5_000 == some 20_000` on 1 MiB stack + bounded cells via GC.
            {
                let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
                let sym_25k = build_sym(&mut m, 25_000);
                m.threshold = 131_072;
                let app = m.alloc(Cell::App(SYM_TAG | nget_opt.0, 0)).unwrap();
                let app = m.alloc(Cell::App(app, sym_25k)).unwrap();
                let app = m.alloc(Cell::App(app, NUM_TAG | 5_000)).unwrap();
                let res = m.drive::<false>(Control::Atom(app)).unwrap();
                assert!(
                    matches!(m.s.cells[res as usize], Cell::Data1(c, v) if c == nsome.0 && m.as_u64(v) == Some(20_000))
                );
                assert!(
                    m.s.cells.len() <= 2 * RAMP_CELL_THRESHOLD,
                    "step_list_get_opt must yield to Cheney GC, cells.len()={}",
                    m.s.cells.len()
                );
            }

            // 3. `(sym 25_000).get (Fin.mk 5_000 _) == 20_000` on 1 MiB stack + bounded cells via GC.
            {
                let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
                let sym_25k = build_sym(&mut m, 25_000);
                m.threshold = 131_072;
                let fin_arg = m
                    .alloc(Cell::Data2(fx.fin_mk.0, NUM_TAG | 5_000, 0))
                    .unwrap();
                let app = m.alloc(Cell::App(SYM_TAG | nget.0, 0)).unwrap();
                let app = m.alloc(Cell::App(app, sym_25k)).unwrap();
                let app = m.alloc(Cell::App(app, fin_arg)).unwrap();
                let res = m.drive::<false>(Control::Atom(app)).unwrap();
                assert_eq!(m.as_u64(res), Some(20_000));
                assert!(
                    m.s.cells.len() <= 2 * RAMP_CELL_THRESHOLD,
                    "step_list_get must yield to Cheney GC, cells.len()={}",
                    m.s.cells.len()
                );
            }

            // 4. `(sym 4_000).getLast == 4_000` on 1 MiB stack + bounded cells via GC.
            {
                let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
                let sym_4k = build_sym(&mut m, 4_000);
                m.threshold = 65_536;
                let app = m.alloc(Cell::App(SYM_TAG | nget_last.0, 0)).unwrap();
                let app = m.alloc(Cell::App(app, sym_4k)).unwrap();
                let app = m.alloc(Cell::App(app, 0)).unwrap();
                let res = m.drive::<false>(Control::Atom(app)).unwrap();
                assert_eq!(m.as_u64(res), Some(4_000));
                assert!(
                    m.s.cells.len() <= 2 * RAMP_CELL_THRESHOLD,
                    "step_list_get_last must yield to Cheney GC, cells.len()={}",
                    m.s.cells.len()
                );
            }

            // 5. `List.set (sym 4_000) 3_999 777` under tight GC threshold:
            //    Total allocations across 4_000 flatten steps ~= 8_000_000 cells, so without
            //    yielding to Cheney GC `cells.len()` would exceed 8M; with GC it stays bounded!
            {
                let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
                let sym_4k = build_sym(&mut m, 4_000);
                m.threshold = 32_768;
                let app = m.alloc(Cell::App(SYM_TAG | nset.0, 0)).unwrap();
                let app = m.alloc(Cell::App(app, sym_4k)).unwrap();
                let app = m.alloc(Cell::App(app, NUM_TAG | 3_999)).unwrap();
                let app = m.alloc(Cell::App(app, NUM_TAG | 777)).unwrap();
                let updated = m.drive::<false>(Control::Atom(app)).unwrap();
                assert!(
                    m.s.cells.len() < 2_500_000,
                    "step_list_set_loop must trigger Cheney GC and bound cells.len(), got {}",
                    m.s.cells.len()
                );
                // Check length == 8_000 and exact elements around the mutated slot.
                let len_app = m.alloc(Cell::App(SYM_TAG | nlen.0, 0)).unwrap();
                let len_app = m.alloc(Cell::App(len_app, updated)).unwrap();
                let len_res = m.drive::<false>(Control::Atom(len_app)).unwrap();
                assert_eq!(m.as_u64(len_res), Some(8_000));
                for (idx, exp) in [
                    (0u32, 4_000u64),
                    (3_998, 2),
                    (3_999, 777),
                    (4_000, 1),
                    (7_999, 4_000),
                ] {
                    let g = m.alloc(Cell::App(SYM_TAG | nget_opt.0, 0)).unwrap();
                    let g = m.alloc(Cell::App(g, updated)).unwrap();
                    let g = m.alloc(Cell::App(g, NUM_TAG | idx)).unwrap();
                    let rv = m.drive::<false>(Control::Atom(g)).unwrap();
                    assert!(
                        matches!(m.s.cells[rv as usize], Cell::Data1(c, v) if c == nsome.0 && m.as_u64(v) == Some(exp)),
                        "List.set (sym 4000) 3999 777 mismatch at idx={idx}"
                    );
                }
            }

            // 6. Fuel exhaustion checks for `step_list_length_slow` & `continue_flatten_list_snoc`.
            {
                let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
                let sym_500 = build_sym(&mut m, 500);
                m.fuel = 100;
                let app = m.alloc(Cell::App(SYM_TAG | nlen.0, 0)).unwrap();
                let app = m.alloc(Cell::App(app, sym_500)).unwrap();
                assert!(
                    m.drive::<false>(Control::Atom(app)).is_none(),
                    "step_list_length_slow must bail on fuel exhaustion"
                );
                assert!(m.s.list_scratch.is_empty());
            }
            {
                let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
                // Nested lazy chain: `inner = ListSnoc^200(SYM_TAG | base_nil)`,
                // `outer = ListSnoc(inner_thunk_via_app, 999)` where forcing `inner`
                // delivers a 200-node `ListSnoc` chain to `continue_flatten_list_snoc`.
                let mut inner = SYM_TAG | nbase_nil.0;
                for k in 0..200u32 {
                    inner = m.alloc(Cell::ListSnoc(inner, NUM_TAG | k, 0)).unwrap();
                }
                let outer = m.alloc(Cell::ListSnoc(inner, NUM_TAG | 999, 0)).unwrap();
                m.fuel = 40;
                m.s.args.push(outer);
                assert!(
                    m.continue_flatten_list_snoc(outer, inner).is_none(),
                    "continue_flatten_list_snoc must bail on fuel exhaustion"
                );
                assert!(m.s.list_scratch.is_empty());
                assert!(
                    m.continue_flatten_list_snoc(outer, outer).is_none(),
                    "continue_flatten_list_snoc must reject direct self-loop"
                );
            }
            // 7. Cyclic `Data2(cons)` & `ListSnoc` fuel/OOM bailout guards (`step_list_set_loop` & `flatten_list_snoc_step`).
            {
                let mut m = Machine::new(&view, &prim, &nats, limit, &mut scratch, false);
                let cyc = m.alloc(Cell::Data2(ncons.0, NUM_TAG | 1, 0)).unwrap();
                m.s.cells[cyc as usize] = Cell::Data2(ncons.0, NUM_TAG | 1, cyc);
                m.fuel = 50;
                let base_args = m.s.args.len();
                assert!(
                    m.step_list_set_loop(cyc, u32::MAX, NUM_TAG | 9, cyc, base_args)
                        .is_none(),
                    "step_list_set_loop must bail on cyclic Data2(cons) within fuel without OOM"
                );
                assert_eq!(m.s.args.len(), base_args);

                let cyc_snoc = m.alloc(Cell::ListSnoc(0, NUM_TAG | 2, 0)).unwrap();
                m.s.cells[cyc_snoc as usize] = Cell::ListSnoc(cyc_snoc, NUM_TAG | 2, 0);
                m.fuel = 40;
                assert!(
                    m.flatten_list_snoc_step(cyc_snoc).is_none(),
                    "flatten_list_snoc_step must bail on cyclic ListSnoc within fuel"
                );
                assert!(m.s.list_scratch.is_empty());
            }
        })
        .expect("spawn 1 MiB stress thread");
    handle
        .join()
        .expect("1 MiB alternating ListSnoc/cons stress test panicked or overflowed stack");
}

#[test]
fn stdlib_list_set_rejects_forged_zero_one_succ2_and_false_proof() {
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, KernelOutcome,
        LevelId, LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };

    // 0 = baseline (no forged False), 1 = forged False via bogus Eq.refl (MUST REJECT),
    // 2 = same False derivation assuming an axiom `h_fake : [1,0,3] = List.set [1,2,3] 1 0`
    //     (MUST ACCEPT, proving the exploit term is well-typed and only blocked by def_eq!).
    let build_forged_arena = |mode: u8| {
        let mut fx = build_k_compute_arena();
        let a = &mut fx.arena;
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let prop = a.intern_sort(l0);
        let type0 = a.intern_sort(l1);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(LevelNode::Param(nu));
        let sort_u = a.intern_sort(lu);
        let nv = a.intern_name_str(NameId::ANONYMOUS, "v");
        let lv = a.intern_level(LevelNode::Param(nv));
        let sort_v = a.intern_sort(lv);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);
        let b5 = a.intern_bvar(5);
        let b6 = a.intern_bvar(6);
        let b7 = a.intern_bvar(7);
        let b8 = a.intern_bvar(8);
        let b9 = a.intern_bvar(9);
        let b10 = a.intern_bvar(10);
        let b11 = a.intern_bvar(11);
        let b12 = a.intern_bvar(12);
        let mk_app = |a: &mut GlobalArena, mut f: ExprId, args: &[ExprId]| {
            for &arg in args {
                f = a.intern_app(f, arg);
            }
            f
        };
        let mk_pi = |a: &mut GlobalArena, tys: &[ExprId], mut body: ExprId| {
            for &ty in tys.iter().rev() {
                body = a.intern_forall(nx, ty, body, BinderInfo::Default);
            }
            body
        };
        let mk_lam = |a: &mut GlobalArena, tys: &[ExprId], mut body: ExprId| {
            for &ty in tys.iter().rev() {
                body = a.intern_lam(nx, ty, body, BinderInfo::Default);
            }
            body
        };

        // 1. Canonical `False : Prop`
        let false_n = a.intern_name_str(NameId::ANONYMOUS, "False");
        let false_rec_n = a.intern_name_str(false_n, "rec");
        let false_c = a.intern_const(false_n, &[]);
        let fmot = mk_pi(a, &[false_c], sort_u);
        let frec_ty = {
            let ret = mk_app(a, b1, &[b0]);
            mk_pi(a, &[fmot, false_c], ret)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: false_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([false_n]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![RecursorInfo {
                name: false_rec_n,
                level_params: Box::new([nu]),
                ty: frec_ty,
                all: Box::new([false_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 0,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );

        // 2. Full well-typed canonical `List.{u} : Type u -> Type u` + `List.rec.{v, u}`
        let l_u_succ = a.intern_level(LevelNode::Succ(lu));
        let type_u = a.intern_sort(l_u_succ);
        let nlist = a.intern_name_str(NameId::ANONYMOUS, "List");
        let nnil = a.intern_name_str(nlist, "nil");
        let ncons = a.intern_name_str(nlist, "cons");
        let nlist_rec = a.intern_name_str(nlist, "rec");
        let list_u = a.intern_const(nlist, &[lu]);
        let nil_u = a.intern_const(nnil, &[lu]);
        let cons_u = a.intern_const(ncons, &[lu]);
        let lrec_vu = a.intern_const(nlist_rec, &[lv, lu]);
        let list_ty = mk_pi(a, &[type_u], type_u);
        let list_b0 = mk_app(a, list_u, &[b0]);
        let list_b1 = mk_app(a, list_u, &[b1]);
        let list_b2 = mk_app(a, list_u, &[b2]);
        let nil_ty = mk_pi(a, &[type_u], list_b0);
        let cons_ty = mk_pi(a, &[type_u, b0, list_b1], list_b2);
        // `motive : List α -> Sort v` (α = b0)
        let lmot_ty = mk_pi(a, &[list_b0], sort_v);
        // `minor_nil : motive (List.nil α)` (α = b1, motive = b0)
        let lmin_nil = {
            let nl = mk_app(a, nil_u, &[b1]);
            mk_app(a, b0, &[nl])
        };
        // `minor_cons : (h : α) -> (t : List α) -> motive t -> motive (cons α h t)`
        // (α = b2, motive = b1, minor_nil = b0)
        let lmin_cons = {
            // Inside `(h : b2) (t : List b3) (ih : b3 t)`: α=b5, mot=b4, h=b2, t=b1, ih=b0
            let cht = mk_app(a, cons_u, &[b5, b2, b1]);
            let ret = mk_app(a, b4, &[cht]);
            let ih_ty = mk_app(a, b3, &[b0]);
            let list_b3 = mk_app(a, list_u, &[b3]);
            mk_pi(a, &[b2, list_b3, ih_ty], ret)
        };
        // `List.rec : (α : Type u) -> (motive) -> (minor_nil) -> (minor_cons) -> (t : List α) -> motive t`
        let lrec_ty = {
            let list_b3 = mk_app(a, list_u, &[b3]);
            let ret = mk_app(a, b3, &[b0]);
            mk_pi(a, &[type_u, lmot_ty, lmin_nil, lmin_cons, list_b3], ret)
        };
        let lrec_nil_rhs = mk_lam(a, &[type_u, lmot_ty, lmin_nil, lmin_cons], b1);
        let lrec_cons_rhs = {
            // λ α mot mn mc h t => mc h t (List.rec α mot mn mc t)
            // α=b5, mot=b4, mn=b3, mc=b2, h=b1, t=b0
            let ih = mk_app(a, lrec_vu, &[b5, b4, b3, b2, b0]);
            let body = mk_app(a, b2, &[b1, b0, ih]);
            let list_b4 = mk_app(a, list_u, &[b4]);
            mk_lam(
                a,
                &[type_u, lmot_ty, lmin_nil, lmin_cons, b3, list_b4],
                body,
            )
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nlist,
                level_params: Box::new([nu]),
                ty: list_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([nlist]),
                ctors: Box::new([nnil, ncons]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: nnil,
                    level_params: Box::new([nu]),
                    ty: nil_ty,
                    indep_ind: nlist,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: ncons,
                    level_params: Box::new([nu]),
                    ty: cons_ty,
                    indep_ind: nlist,
                    cidx: 1,
                    num_params: 1,
                    num_fields: 2,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: nlist_rec,
                level_params: Box::new([nv, nu]),
                ty: lrec_ty,
                all: Box::new([nlist]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: nnil,
                        nfields: 0,
                        rhs: lrec_nil_rhs,
                    },
                    RecursorRule {
                        ctor: ncons,
                        nfields: 2,
                        rhs: lrec_cons_rhs,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        // 3. Well-typed FORGED `List.set` matching `0 / 1 / n+2`:
        //    - `nil, _, _ => nil`
        //    - `cons h t, 0, v => cons v t`
        //    - `cons h t, 1, _ => cons h (cons h t)`  (FORGED at index 1!)
        //    - `cons h t, m+2, v => cons h (ih (m+1) v)`
        let nat_c = a.intern_const(fx.nat, &[]);
        let succ_n = a.intern_name_str(fx.nat, "succ");
        let succ_c = a.intern_const(succ_n, &[]);
        let nat_rec_n = a.intern_name_str(fx.nat, "rec");
        let nrec_1 = a.intern_const(nat_rec_n, &[l1]);
        let lrec_10 = a.intern_const(nlist_rec, &[l1, l0]);
        let list_0 = a.intern_const(nlist, &[l0]);
        let nil_0 = a.intern_const(nnil, &[l0]);
        let cons_0 = a.intern_const(ncons, &[l0]);

        let nset = a.intern_name_str(nlist, "set");
        let list_a0 = mk_app(a, list_0, &[b0]);
        let list_a3 = mk_app(a, list_0, &[b3]);
        let set_ty = mk_pi(a, &[type0, list_a0, nat_c, b2], list_a3);

        // Inside `λ (α : Type 0) (xs : List α) (n : Nat) (v : α) =>`:
        // α=b3, xs=b2, n=b1, v=b0.
        // Motive for `List.rec`: `λ (_ : List α) => Nat -> α -> List α`
        // Inside motive: α=b4, _=b0 -> `Nat -> b5 -> List b6`
        let list_b6 = mk_app(a, list_0, &[b6]);
        let set_mot_ret = mk_pi(a, &[nat_c, b5], list_b6);
        let list_b3_m = mk_app(a, list_0, &[b3]);
        let set_mot = mk_lam(a, &[list_b3_m], set_mot_ret);
        // `minor_nil : Nat -> α -> List α` (α=b3): `λ (_ : Nat) (_ : α) => nil α`
        let nil_b5 = mk_app(a, nil_0, &[b5]);
        let set_nil = mk_lam(a, &[nat_c, b4], nil_b5);
        // `minor_cons : (h : α) (t : List α) (ih : Nat -> α -> List α) (k : Nat) (v : α) => ...`
        // Binders: h(b3), t(List b4), ih(Nat -> b5 -> List b6), k(Nat), v(b6)
        // Inside body of `minor_cons`: α=b8, h=b4, t=b3, ih=b2, k=b1, v=b0.
        let list_b7 = mk_app(a, list_0, &[b7]);
        let ih_ty_in_cons = mk_pi(a, &[nat_c, b6], list_b7);
        let list_b9 = mk_app(a, list_0, &[b9]);
        let outer_nat_mot = mk_lam(a, &[nat_c], list_b9);
        let case_zero = mk_app(a, cons_0, &[b8, b0, b3]); // `cons α v t`
                                                          // Outer succ step: `λ (k1 : Nat) (_ : List α) => Nat.rec (λ _ => List α) (cons α h (cons α h t)) (λ m _ => cons α h (ih (succ m) v)) k1`
                                                          // Inside outer succ step: α=b10, h=b6, t=b5, ih=b4, k=b3, v=b2, k1=b1, _=b0.
        let list_b11 = mk_app(a, list_0, &[b11]);
        let inner_nat_mot = mk_lam(a, &[nat_c], list_b11);
        let ht = mk_app(a, cons_0, &[b10, b6, b5]);
        let case_one_forged = mk_app(a, cons_0, &[b10, b6, ht]); // `cons α h (cons α h t)`!
                                                                 // Inside inner succ step `λ (m : Nat) (_ : List α) =>`:
                                                                 // α=b12, h=b8, t=b7, ih=b6, k=b5, v=b4, k1=b3, _=b2, m=b1, _=b0.
        let succ_m = mk_app(a, succ_c, &[b1]);
        let ih_sm_v = mk_app(a, b6, &[succ_m, b4]);
        let case_succ2 = mk_app(a, cons_0, &[b12, b8, ih_sm_v]);
        let inner_succ_step = mk_lam(a, &[nat_c, list_b11], case_succ2);
        let outer_succ_body = mk_app(
            a,
            nrec_1,
            &[inner_nat_mot, case_one_forged, inner_succ_step, b1],
        );
        let outer_succ_step = mk_lam(a, &[nat_c, list_b9], outer_succ_body);
        let set_cons_body = mk_app(a, nrec_1, &[outer_nat_mot, case_zero, outer_succ_step, b1]);
        let list_b4_c = mk_app(a, list_0, &[b4]);
        let set_cons = mk_lam(a, &[b3, list_b4_c, ih_ty_in_cons, nat_c, b7], set_cons_body);
        let set_body = mk_app(a, lrec_10, &[b3, set_mot, set_nil, set_cons, b2, b1, b0]);
        let set_val = mk_lam(a, &[type0, list_a0, nat_c, b2], set_body);
        a.push_decl(Decl::Definition {
            name: nset,
            level_params: Box::new([]),
            ty: set_ty,
            val: set_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nset]),
        });

        // Helper lists `[1, 2, 3]`, `[1, 1, 2, 3]`, `[1, 0, 3]`
        let list_nat = mk_app(a, list_0, &[nat_c]);
        let nil_nat = mk_app(a, nil_0, &[nat_c]);
        let n0 = a.intern_nat_u64(0);
        let n1 = a.intern_nat_u64(1);
        let n2 = a.intern_nat_u64(2);
        let n3 = a.intern_nat_u64(3);
        let l_123 = {
            let l3 = mk_app(a, cons_0, &[nat_c, n3, nil_nat]);
            let l23 = mk_app(a, cons_0, &[nat_c, n2, l3]);
            mk_app(a, cons_0, &[nat_c, n1, l23])
        };
        let l_1123 = mk_app(a, cons_0, &[nat_c, n1, l_123]);
        let l_103 = {
            let l3 = mk_app(a, cons_0, &[nat_c, n3, nil_nat]);
            let l03 = mk_app(a, cons_0, &[nat_c, n0, l3]);
            mk_app(a, cons_0, &[nat_c, n1, l03])
        };
        let set_c = a.intern_const(nset, &[]);
        let call_forged = mk_app(a, set_c, &[nat_c, l_123, n1, n0]);

        // Positive witness theorem: `Eq (List Nat) (List.set Nat [1, 2, 3] 1 0) [1, 1, 2, 3]`
        let eq_n = a.intern_name_str(NameId::ANONYMOUS, "Eq");
        let eq_refl_n = a.intern_name_str(eq_n, "refl");
        let eq_1 = a.intern_const(eq_n, &[l1]);
        let eq_refl_1 = a.intern_const(eq_refl_n, &[l1]);
        let ok_thm_n = a.intern_name_str(NameId::ANONYMOUS, "forged_set_actual_behavior");
        let ok_thm_ty = mk_app(a, eq_1, &[list_nat, call_forged, l_1123]);
        let ok_thm_val = mk_app(a, eq_refl_1, &[list_nat, l_1123]);
        a.push_decl(Decl::Theorem {
            name: ok_thm_n,
            level_params: Box::new([]),
            ty: ok_thm_ty,
            val: ok_thm_val,
            all: Box::new([ok_thm_n]),
        });

        if mode > 0 {
            // `second_is_zero : List Nat -> Prop` maps `[1, 0, 3]` -> `True` and `[1, 1, 2, 3]` -> `False`.
            let true_n = a.intern_name_str(NameId::ANONYMOUS, "True");
            let true_c = a.intern_const(true_n, &[]);
            let intro_c = a.intern_const(fx.intro, &[]);
            let nrec_1_prop = a.intern_const(nat_rec_n, &[l1]);
            let prop_mot_nat = mk_lam(a, &[nat_c], prop);
            let is_zero_nat = {
                let step = mk_lam(a, &[nat_c, prop], false_c);
                let body = mk_app(a, nrec_1_prop, &[prop_mot_nat, true_c, step, b0]);
                mk_lam(a, &[nat_c], body)
            };
            let prop_mot_list = mk_lam(a, &[list_nat], prop);
            let hd_is_zero = {
                // `List.rec Nat (λ _ => Prop) False (λ h _ _ => is_zero_nat h)`
                let is_z_b2 = mk_app(a, is_zero_nat, &[b2]);
                let minor_cons = mk_lam(a, &[nat_c, list_nat, prop], is_z_b2);
                let body = mk_app(a, lrec_10, &[nat_c, prop_mot_list, false_c, minor_cons, b0]);
                mk_lam(a, &[list_nat], body)
            };
            let second_is_zero = {
                let hd_z_b1 = mk_app(a, hd_is_zero, &[b1]);
                let minor_cons = mk_lam(a, &[nat_c, list_nat, prop], hd_z_b1);
                let body = mk_app(a, lrec_10, &[nat_c, prop_mot_list, false_c, minor_cons, b0]);
                mk_lam(a, &[list_nat], body)
            };
            let eq_proof = if mode == 2 {
                let h_fake_n = a.intern_name_str(NameId::ANONYMOUS, "h_fake");
                let h_fake_ty = mk_app(a, eq_1, &[list_nat, l_103, call_forged]);
                a.push_decl(Decl::Axiom {
                    name: h_fake_n,
                    level_params: Box::new([]),
                    ty: h_fake_ty,
                    is_unsafe: false,
                });
                a.intern_const(h_fake_n, &[])
            } else {
                mk_app(a, eq_refl_1, &[list_nat, l_103])
            };
            // Forged proof of `False`:
            // `Eq.rec (List Nat) [1, 0, 3] (λ l _ => second_is_zero l) True.intro (List.set Nat [1, 2, 3] 1 0) eq_proof`
            let eq_rec_01 = a.intern_const(fx.eq_rec, &[l0, l1]);
            let eq_mot = {
                let eq_103_l = mk_app(a, eq_1, &[list_nat, l_103, b0]);
                let s_b1 = mk_app(a, second_is_zero, &[b1]);
                mk_lam(a, &[list_nat, eq_103_l], s_b1)
            };
            let forged_val = mk_app(
                a,
                eq_rec_01,
                &[list_nat, l_103, eq_mot, intro_c, call_forged, eq_proof],
            );
            let forged_thm_n = a.intern_name_str(NameId::ANONYMOUS, "forged_false");
            a.push_decl(Decl::Theorem {
                name: forged_thm_n,
                level_params: Box::new([]),
                ty: false_c,
                val: forged_val,
                all: Box::new([forged_thm_n]),
            });
        }

        a.finalize_readonly();
        (fx, nset, nnil, ncons)
    };

    // 1. Positive baseline (without forged False): full kernel check ACCEPTS,
    //    AND `verify_list_set` MUST return `None` (no shortcut enabled!).
    let (fx_ok, nset, nnil, ncons) = build_forged_arena(0);
    let (outcome_ok, _) = crate::check_arena_v2(&fx_ok.arena, crate::decl::CheckConfig::default());
    assert!(
        matches!(outcome_ok, KernelOutcome::Accepted),
        "well-typed forged 0/1/n+2 List.set fixture must typecheck cleanly, got {outcome_ok:?}"
    );
    {
        let owned = OwnedProgram::from_arena(&fx_ok.arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&fx_ok.arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut scratch = ComputeScratch::default();
        let mut m = Machine::new(
            &view,
            &prim,
            &nats,
            view.decls.len() as u32,
            &mut scratch,
            false,
        );
        assert_eq!(
            m.lookup_stdlib(nset.0, StdlibCandidate::ListSet),
            None,
            "#342: forged 0/1/n+2 List.set MUST NOT enable ListSet shortcut"
        );
        // Verify runtime evaluation executes the forged 0/1/n+2 definition faithfully:
        // `List.set [1, 2, 3] 1 0 == [1, 1, 2, 3]` (length 4, second elem == 1).
        let c3 = m
            .alloc(Cell::Data2(ncons.0, NUM_TAG | 3, DATA0_TAG | nnil.0))
            .unwrap();
        let c2 = m.alloc(Cell::Data2(ncons.0, NUM_TAG | 2, c3)).unwrap();
        let c1 = m.alloc(Cell::Data2(ncons.0, NUM_TAG | 1, c2)).unwrap();
        let app = m.alloc(Cell::App(SYM_TAG | nset.0, 0)).unwrap();
        let app = m.alloc(Cell::App(app, c1)).unwrap();
        let app = m.alloc(Cell::App(app, NUM_TAG | 1)).unwrap();
        let app = m.alloc(Cell::App(app, NUM_TAG)).unwrap();
        let res = m.drive::<false>(Control::Atom(app)).unwrap();
        let Cell::Data2(cc0, h0, t0) = m.s.cells[res as usize] else {
            panic!("expected cons 0");
        };
        assert_eq!(cc0, ncons.0);
        assert_eq!(m.as_u64(h0), Some(1));
        let Cell::Data2(cc1, h1, _) = m.s.cells[m.deref(t0) as usize] else {
            panic!("expected cons 1");
        };
        assert_eq!(cc1, ncons.0);
        assert_eq!(m.as_u64(h1), Some(1));
    }

    // 2. Exploit-term sanity check: with an explicit axiom `h_fake`, `forged_false : False`
    //    typechecks cleanly (proving `second_is_zero` + `Eq.rec` derivation is well-typed).
    let (fx_witness, _, _, _) = build_forged_arena(2);
    let (outcome_witness, _) =
        crate::check_arena_v2(&fx_witness.arena, crate::decl::CheckConfig::default());
    assert!(
        matches!(outcome_witness, KernelOutcome::Accepted),
        "witness derivation with axiom h_fake must typecheck cleanly, got {outcome_witness:?}"
    );

    // 3. End-to-end kernel soundness check: forged proof of `False` via `Eq.refl` MUST BE REJECTED!
    let (fx_bad, _, _, _) = build_forged_arena(1);
    let (outcome_bad, _) =
        crate::check_arena_v2(&fx_bad.arena, crate::decl::CheckConfig::default());
    assert!(
        matches!(outcome_bad, KernelOutcome::Rejected(_)),
        "#342: forged False via 0/1/n+2 List.set MUST be REJECTED, got {outcome_bad:?}"
    );
}

#[test]
fn issue597_expr_uses_params_runtime_positive_prop_proof_self_rec_fuses() {
    use super::template::CompileOutcome;
    use crate::source::OwnedProgram;
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };
    use crate::{Check, CheckPolicy, Primitives, SharedNaturals};

    let mut fx = build_k_compute_arena();
    let a = &mut fx.arena;
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let type0 = a.intern_sort(l1);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(nu));
    let sort_u = a.intern_sort(lu);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let nat_c = a.intern_const(fx.nat, &[]);
    let true_n = a.intern_name_str(NameId::ANONYMOUS, "True");
    let true_c = a.intern_const(true_n, &[]);
    let intro_c = a.intern_const(fx.intro, &[]);
    let nat_rec_n = a.intern_name_str(fx.nat, "rec");
    let nat_add_c = a.intern_const(fx.nat_add, &[]);
    let n1 = a.intern_nat_u64(1);

    // `theorem pf_of_nat (n : Nat) : True := True.intro` (strictly `Prop`-valued `Thm`).
    let pf_n = a.intern_name_str(NameId::ANONYMOUS, "pf_of_nat");
    let pf_ty = a.intern_forall(nx, nat_c, true_c, BinderInfo::Default);
    let pf_val = a.intern_lam(nx, nat_c, intro_c, BinderInfo::Default);
    a.push_decl(Decl::Theorem {
        name: pf_n,
        level_params: Box::default(),
        ty: pf_ty,
        val: pf_val,
        all: Box::new([pf_n]),
    });
    let pf_c = a.intern_const(pf_n, &[]);

    // `inductive BoxP : Type 0 | mk : True -> Nat -> BoxP`
    let boxp_n = a.intern_name_str(NameId::ANONYMOUS, "BoxP");
    let boxp_mk_n = a.intern_name_str(boxp_n, "mk");
    let boxp_rec_n = a.intern_name_str(boxp_n, "rec");
    let boxp_c = a.intern_const(boxp_n, &[]);
    let boxp_mk_c = a.intern_const(boxp_mk_n, &[]);
    let boxp_mk_ty = {
        let t = a.intern_forall(nx, nat_c, boxp_c, BinderInfo::Default);
        a.intern_forall(nx, true_c, t, BinderInfo::Default)
    };
    let boxp_mot_ty = a.intern_forall(nx, boxp_c, sort_u, BinderInfo::Default);
    let boxp_min_ty = {
        let mk_app = {
            let t = a.intern_app(boxp_mk_c, b1);
            a.intern_app(t, b0)
        };
        let res = a.intern_app(b2, mk_app);
        let t = a.intern_forall(nx, nat_c, res, BinderInfo::Default);
        a.intern_forall(nx, true_c, t, BinderInfo::Default)
    };
    let boxp_rec_ty = {
        let res = a.intern_app(b2, b0);
        let t = a.intern_forall(nx, boxp_c, res, BinderInfo::Default);
        let t = a.intern_forall(nx, boxp_min_ty, t, BinderInfo::Default);
        a.intern_forall(nx, boxp_mot_ty, t, BinderInfo::Default)
    };
    let boxp_rule_rhs = {
        let t = a.intern_app(b2, b1);
        let t = a.intern_app(t, b0);
        let t = a.intern_lam(nx, nat_c, t, BinderInfo::Default);
        let t = a.intern_lam(nx, true_c, t, BinderInfo::Default);
        let t = a.intern_lam(nx, boxp_min_ty, t, BinderInfo::Default);
        a.intern_lam(nx, boxp_mot_ty, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: boxp_n,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([boxp_n]),
            ctors: Box::new([boxp_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: boxp_mk_n,
            level_params: Box::default(),
            ty: boxp_mk_ty,
            indep_ind: boxp_n,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: boxp_rec_n,
            level_params: Box::new([nu]),
            ty: boxp_rec_ty,
            all: Box::new([boxp_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: boxp_mk_n,
                nfields: 2,
                rhs: boxp_rule_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `def FT_prop (n acc : Nat) : BoxP :=`
    //   `Nat.rec.{1} (fun _ => Nat -> BoxP) (fun x => BoxP.mk (pf_of_nat acc) x)`
    //     `(fun _ ih x => ih (Nat.add x 1)) n acc`
    // Here `pf_of_nat acc` is `ErasedKind::PropProof`, so proof irrelevance guarantees
    // `pf_of_nat 0 ≡_def pf_of_nat 1` and self-recursive template fusion MUST still succeed.
    let ft_prop_n = a.intern_name_str(NameId::ANONYMOUS, "FT_prop");
    let nat_to_boxp = a.intern_forall(nx, nat_c, boxp_c, BinderInfo::Default);
    let ft_prop_ty = {
        let t = a.intern_forall(nx, nat_c, boxp_c, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    let ft_prop_val = {
        let mot = a.intern_lam(nx, nat_c, nat_to_boxp, BinderInfo::Default);
        // under `fun n acc => ... (fun x => ...)`: `acc` is `b1`, `x` is `b0`.
        let pf_acc = a.intern_app(pf_c, b1);
        let mk_z = {
            let t = a.intern_app(boxp_mk_c, pf_acc);
            a.intern_app(t, b0)
        };
        let z_minor = a.intern_lam(nx, nat_c, mk_z, BinderInfo::Default);
        let x_plus_1 = {
            let t = a.intern_app(nat_add_c, b0);
            a.intern_app(t, n1)
        };
        let ih_call = a.intern_app(b1, x_plus_1);
        let s_minor = {
            let t = a.intern_lam(nx, nat_c, ih_call, BinderInfo::Default);
            let t = a.intern_lam(nx, nat_to_boxp, t, BinderInfo::Default);
            a.intern_lam(nx, nat_c, t, BinderInfo::Default)
        };
        let rec_c = a.intern_const(nat_rec_n, &[l1]);
        let r = a.intern_app(rec_c, mot);
        let r = a.intern_app(r, z_minor);
        let r = a.intern_app(r, s_minor);
        let r = a.intern_app(r, b1);
        let r = a.intern_app(r, b0);
        let t = a.intern_lam(nx, nat_c, r, BinderInfo::Default);
        a.intern_lam(nx, nat_c, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: ft_prop_n,
        level_params: Box::default(),
        ty: ft_prop_ty,
        val: ft_prop_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([ft_prop_n]),
    });

    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();
    let mut check = Check::new(&view, prim.clone(), &nats);
    for g in view.groups.iter().copied() {
        check.check_group(g).unwrap();
    }

    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(
        &view,
        &prim,
        &nats,
        view.decls.len() as u32,
        &mut scratch,
        false,
    );
    m.s.templates = Some(Box::new(TemplateStore::default()));
    let ix = *view.by_name.get(ft_prop_n.0 as usize).unwrap();
    let DeclKind::Def { rhs, .. } = view.decls[ix as usize].kind else {
        panic!("FT_prop must be Def");
    };
    let blocks_before = m.s.templates.as_ref().unwrap().blocks.len();
    let outcome = m.compile_def_into_store(ft_prop_n.0, ix, rhs);
    let CompileOutcome::Compiled(def_id) = outcome else {
        panic!("PropProof-only forbidden-param dependency MUST still compile via self-rec fusion");
    };
    let store = m.s.templates.as_ref().unwrap();
    let entry_blk = store.defs[def_id as usize].entry_block;
    assert!(
        matches!(
            store.blocks[entry_blk as usize].tail,
            TemplateTail::SwitchRec(_)
        ),
        "FT_prop MUST fuse into TemplateTail::SwitchRec via try_compile_self_rec"
    );
    let has_self_call = store.blocks[blocks_before..].iter().any(|b| {
        matches!(
            b.tail,
            TemplateTail::CallConst { name, .. } | TemplateTail::SwitchCallConst { name, .. }
                if name == ft_prop_n.0
        )
    });
    assert!(
        has_self_call,
        "FT_prop MUST emit a fused self-call to FT_prop via try_compile_self_rec"
    );
    // Verify compiled `FT_prop 10 0` evaluates to `BoxP.mk _ 10`.
    let call = {
        let f = m
            .alloc(Cell::App(SYM_TAG | ft_prop_n.0, NUM_TAG | 10))
            .unwrap();
        m.alloc(Cell::App(f, NUM_TAG)).unwrap()
    };
    let res = m.drive::<false>(Control::Atom(call)).unwrap();
    let res = m.deref(res);
    let Cell::Data2(c, _, val_nat) = m.s.cells[res as usize] else {
        panic!("expected BoxP.mk Data2");
    };
    assert_eq!(c, boxp_mk_n.0);
    assert_eq!(m.as_u64(m.deref(val_nat)), Some(10));
}

#[test]
fn issue597_expr_uses_params_runtime_rejects_pi_nonprop_lam_domain_and_k_exploit() {
    use super::template::CompileOutcome;
    use crate::source::OwnedProgram;
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };
    use crate::{Check, CheckPolicy, Primitives, SharedNaturals};

    let mut fx = build_k_compute_arena();
    let a = &mut fx.arena;
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let l2 = a.intern_level(LevelNode::Succ(l1));
    let type0 = a.intern_sort(l1);
    let type1 = a.intern_sort(l2);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(nu));
    let sort_u = a.intern_sort(lu);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);
    let b4 = a.intern_bvar(4);
    let nat_c = a.intern_const(fx.nat, &[]);
    let fin_c = a.intern_const(fx.fin, &[]);
    let nat_rec_n = a.intern_name_str(fx.nat, "rec");
    let nat_add_c = a.intern_const(fx.nat_add, &[]);
    let eq_n = a.intern_name_str(NameId::ANONYMOUS, "Eq");
    let eq_refl_n = a.intern_name_str(eq_n, "refl");
    let n0 = a.intern_nat_u64(0);
    let n1 = a.intern_nat_u64(1);
    let n99 = a.intern_nat_u64(99);
    let n100 = a.intern_nat_u64(100);
    let n200k = a.intern_nat_u64(200_000);

    // 1. `inductive BoxT : Type 1 | mk : (Type 0 -> Type 0) -> BoxT`
    let boxt_n = a.intern_name_str(NameId::ANONYMOUS, "BoxT");
    let boxt_mk_n = a.intern_name_str(boxt_n, "mk");
    let boxt_rec_n = a.intern_name_str(boxt_n, "rec");
    let boxt_c = a.intern_const(boxt_n, &[]);
    let boxt_mk_c = a.intern_const(boxt_mk_n, &[]);
    let type_to_type = a.intern_forall(nx, type0, type0, BinderInfo::Default);
    let boxt_mk_ty = a.intern_forall(nx, type_to_type, boxt_c, BinderInfo::Default);
    let boxt_mot_ty = a.intern_forall(nx, boxt_c, sort_u, BinderInfo::Default);
    let boxt_min_ty = {
        let mk_b0 = a.intern_app(boxt_mk_c, b0);
        let res = a.intern_app(b1, mk_b0);
        a.intern_forall(nx, type_to_type, res, BinderInfo::Default)
    };
    let boxt_rec_ty = {
        let res = a.intern_app(b2, b0);
        let t = a.intern_forall(nx, boxt_c, res, BinderInfo::Default);
        let t = a.intern_forall(nx, boxt_min_ty, t, BinderInfo::Default);
        a.intern_forall(nx, boxt_mot_ty, t, BinderInfo::Default)
    };
    let boxt_rule_rhs = {
        let t = a.intern_app(b1, b0);
        let t = a.intern_lam(nx, type_to_type, t, BinderInfo::Default);
        let t = a.intern_lam(nx, boxt_min_ty, t, BinderInfo::Default);
        a.intern_lam(nx, boxt_mot_ty, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: boxt_n,
            level_params: Box::default(),
            ty: type1,
            num_params: 0,
            num_indices: 0,
            all: Box::new([boxt_n]),
            ctors: Box::new([boxt_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: boxt_mk_n,
            level_params: Box::default(),
            ty: boxt_mk_ty,
            indep_ind: boxt_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: boxt_rec_n,
            level_params: Box::new([nu]),
            ty: boxt_rec_ty,
            all: Box::new([boxt_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: boxt_mk_n,
                nfields: 1,
                rhs: boxt_rule_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // 2. `opaque op_fn : Nat -> Nat := fun x => x` and `inductive BoxN : Type 0 | mk : Nat -> BoxN`
    let op_fn_n = a.intern_name_str(NameId::ANONYMOUS, "op_fn");
    let nat_to_nat = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
    let op_fn_val = a.intern_lam(nx, nat_c, b0, BinderInfo::Default);
    a.push_decl(Decl::Opaque {
        name: op_fn_n,
        level_params: Box::default(),
        ty: nat_to_nat,
        val: op_fn_val,
        is_unsafe: false,
        all: Box::new([op_fn_n]),
    });
    let op_fn_c = a.intern_const(op_fn_n, &[]);

    let boxn_n = a.intern_name_str(NameId::ANONYMOUS, "BoxN");
    let boxn_mk_n = a.intern_name_str(boxn_n, "mk");
    let boxn_rec_n = a.intern_name_str(boxn_n, "rec");
    let boxn_c = a.intern_const(boxn_n, &[]);
    let boxn_mk_c = a.intern_const(boxn_mk_n, &[]);
    let boxn_mk_ty = a.intern_forall(nx, nat_c, boxn_c, BinderInfo::Default);
    let boxn_mot_ty = a.intern_forall(nx, boxn_c, sort_u, BinderInfo::Default);
    let boxn_min_ty = {
        let mk_b0 = a.intern_app(boxn_mk_c, b0);
        let res = a.intern_app(b1, mk_b0);
        a.intern_forall(nx, nat_c, res, BinderInfo::Default)
    };
    let boxn_rec_ty = {
        let res = a.intern_app(b2, b0);
        let t = a.intern_forall(nx, boxn_c, res, BinderInfo::Default);
        let t = a.intern_forall(nx, boxn_min_ty, t, BinderInfo::Default);
        a.intern_forall(nx, boxn_mot_ty, t, BinderInfo::Default)
    };
    let boxn_rule_rhs = {
        let t = a.intern_app(b1, b0);
        let t = a.intern_lam(nx, nat_c, t, BinderInfo::Default);
        let t = a.intern_lam(nx, boxn_min_ty, t, BinderInfo::Default);
        a.intern_lam(nx, boxn_mot_ty, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: boxn_n,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([boxn_n]),
            ctors: Box::new([boxn_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: boxn_mk_n,
            level_params: Box::default(),
            ty: boxn_mk_ty,
            indep_ind: boxn_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: boxn_rec_n,
            level_params: Box::new([nu]),
            ty: boxn_rec_ty,
            all: Box::new([boxn_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: boxn_mk_n,
                nfields: 1,
                rhs: boxn_rule_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // 3. `def burn (k : Nat) : Nat := Nat.rec.{1} (fun _ => Nat) 0 (fun _ ih => ih) k`
    //    (forces `fuel <= memo_warmup_fuel` so `answers` memoization is active!)
    let burn_n = a.intern_name_str(NameId::ANONYMOUS, "burn");
    let burn_val = {
        let mot = a.intern_lam(nx, nat_c, nat_c, BinderInfo::Default);
        let s_min = {
            let t = a.intern_lam(nx, nat_c, b0, BinderInfo::Default);
            a.intern_lam(nx, nat_c, t, BinderInfo::Default)
        };
        let rec_c = a.intern_const(nat_rec_n, &[l1]);
        let r = a.intern_app(rec_c, mot);
        let r = a.intern_app(r, n0);
        let r = a.intern_app(r, s_min);
        let r = a.intern_app(r, b0);
        a.intern_lam(nx, nat_c, r, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: burn_n,
        level_params: Box::default(),
        ty: nat_to_nat,
        val: burn_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([burn_n]),
    });
    let burn_c = a.intern_const(burn_n, &[]);

    // 4. Case A (TAG_PI): exact live PoC `FT (n acc : Nat) : BoxT`
    let ft_pi_n = a.intern_name_str(NameId::ANONYMOUS, "FT_pi");
    let nat_to_boxt = a.intern_forall(nx, nat_c, boxt_c, BinderInfo::Default);
    let ft_pi_ty = {
        let t = a.intern_forall(nx, nat_c, boxt_c, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    let ft_pi_val = {
        let mot = a.intern_lam(nx, nat_c, nat_to_boxt, BinderInfo::Default);
        // `fun (_ : Nat) => BoxT.mk (fun (Y : Type 0) => (Fin acc) -> Y)`
        // under `n, acc, _, Y`: `acc` is `b2`, `Y` is `b0` (shifted to `b1` inside Pi body).
        let fin_acc = a.intern_app(fin_c, b2);
        let pi_fin_y = a.intern_forall(nx, fin_acc, b1, BinderInfo::Default);
        let lam_y = a.intern_lam(nx, type0, pi_fin_y, BinderInfo::Default);
        let mk_z = a.intern_app(boxt_mk_c, lam_y);
        let z_minor = a.intern_lam(nx, nat_c, mk_z, BinderInfo::Default);
        let x_plus_1 = {
            let t = a.intern_app(nat_add_c, b0);
            a.intern_app(t, n1)
        };
        let ih_call = a.intern_app(b1, x_plus_1);
        let s_minor = {
            let t = a.intern_lam(nx, nat_c, ih_call, BinderInfo::Default);
            let t = a.intern_lam(nx, nat_to_boxt, t, BinderInfo::Default);
            a.intern_lam(nx, nat_c, t, BinderInfo::Default)
        };
        let rec_c = a.intern_const(nat_rec_n, &[l2]);
        let r = a.intern_app(rec_c, mot);
        let r = a.intern_app(r, z_minor);
        let r = a.intern_app(r, s_minor);
        let r = a.intern_app(r, b1);
        let r = a.intern_app(r, b0);
        let t = a.intern_lam(nx, nat_c, r, BinderInfo::Default);
        a.intern_lam(nx, nat_c, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: ft_pi_n,
        level_params: Box::default(),
        ty: ft_pi_ty,
        val: ft_pi_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([ft_pi_n]),
    });
    let ft_pi_c = a.intern_const(ft_pi_n, &[]);

    // 5. Case B (NonProp Opaque in TAG_APP): `FT_op (n acc : Nat) : BoxN`
    let ft_op_n = a.intern_name_str(NameId::ANONYMOUS, "FT_op");
    let nat_to_boxn = a.intern_forall(nx, nat_c, boxn_c, BinderInfo::Default);
    let ft_op_ty = {
        let t = a.intern_forall(nx, nat_c, boxn_c, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    let ft_op_val = {
        let mot = a.intern_lam(nx, nat_c, nat_to_boxn, BinderInfo::Default);
        // `fun (_ : Nat) => BoxN.mk (op_fn acc)` — `op_fn` is `Opaque` (`ErasedKind::NonProp`)!
        let op_acc = a.intern_app(op_fn_c, b1);
        let mk_z = a.intern_app(boxn_mk_c, op_acc);
        let z_minor = a.intern_lam(nx, nat_c, mk_z, BinderInfo::Default);
        let x_plus_1 = {
            let t = a.intern_app(nat_add_c, b0);
            a.intern_app(t, n1)
        };
        let ih_call = a.intern_app(b1, x_plus_1);
        let s_minor = {
            let t = a.intern_lam(nx, nat_c, ih_call, BinderInfo::Default);
            let t = a.intern_lam(nx, nat_to_boxn, t, BinderInfo::Default);
            a.intern_lam(nx, nat_c, t, BinderInfo::Default)
        };
        let rec_c = a.intern_const(nat_rec_n, &[l1]);
        let r = a.intern_app(rec_c, mot);
        let r = a.intern_app(r, z_minor);
        let r = a.intern_app(r, s_minor);
        let r = a.intern_app(r, b1);
        let r = a.intern_app(r, b0);
        let t = a.intern_lam(nx, nat_c, r, BinderInfo::Default);
        a.intern_lam(nx, nat_c, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: ft_op_n,
        level_params: Box::default(),
        ty: ft_op_ty,
        val: ft_op_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([ft_op_n]),
    });
    let ft_op_c = a.intern_const(ft_op_n, &[]);

    // 6. Case D (`try_compile_brec_on` params/motive check):
    //    Minimal `PProd`, `MyList (α : Type 0)`, `MyList.brecOn.go`, `MyList.brecOn`, and
    //    `FT_brec (n : MyList Nat) (acc : Nat) : Nat := MyList.brecOn Nat (fun _ => Fin acc -> Nat) ...`
    //    (using dependent motive `(Fin acc) -> Nat` on `Nat.brecOn` so `spine[np]` mentions `acc`!).
    let pprod_n = a.intern_name_str(NameId::ANONYMOUS, "PProd");
    let pprod_mk_n = a.intern_name_str(pprod_n, "mk");
    let pprod_rec_n = a.intern_name_str(pprod_n, "rec");
    let pprod_c = a.intern_const(pprod_n, &[]);
    let pprod_mk_c = a.intern_const(pprod_mk_n, &[]);
    let pprod_ty = {
        let t = a.intern_forall(nx, type0, type0, BinderInfo::Default);
        a.intern_forall(nx, type0, t, BinderInfo::Default)
    };
    let pprod_ab = {
        let t = a.intern_app(pprod_c, b1);
        a.intern_app(t, b0)
    };
    let pprod_mk_ty = {
        let res = {
            let t = a.intern_app(pprod_c, b3);
            a.intern_app(t, b2)
        };
        let t = a.intern_forall(nx, b1, res, BinderInfo::Default);
        let t = a.intern_forall(nx, b1, t, BinderInfo::Default);
        let t = a.intern_forall(nx, type0, t, BinderInfo::Default);
        a.intern_forall(nx, type0, t, BinderInfo::Default)
    };
    let pprod_mot_ty = a.intern_forall(nx, pprod_ab, sort_u, BinderInfo::Default);
    let pprod_min_ty = {
        let mk_app = {
            let t = a.intern_app(pprod_mk_c, b4);
            let t = a.intern_app(t, b3);
            let t = a.intern_app(t, b1);
            a.intern_app(t, b0)
        };
        let res = a.intern_app(b2, mk_app);
        let t = a.intern_forall(nx, b2, res, BinderInfo::Default);
        a.intern_forall(nx, b2, t, BinderInfo::Default)
    };
    let pprod_rec_ty = {
        let p_ab_4 = {
            let t = a.intern_app(pprod_c, b3);
            a.intern_app(t, b2)
        };
        let res = a.intern_app(b2, b0);
        let t = a.intern_forall(nx, p_ab_4, res, BinderInfo::Default);
        let t = a.intern_forall(nx, pprod_min_ty, t, BinderInfo::Default);
        let t = a.intern_forall(nx, pprod_mot_ty, t, BinderInfo::Default);
        let t = a.intern_forall(nx, type0, t, BinderInfo::Default);
        a.intern_forall(nx, type0, t, BinderInfo::Default)
    };
    let pprod_rule_rhs = {
        let body = {
            let t = a.intern_app(b2, b1);
            a.intern_app(t, b0)
        };
        let t = a.intern_lam(nx, b3, body, BinderInfo::Default);
        let t = a.intern_lam(nx, b3, t, BinderInfo::Default);
        let t = a.intern_lam(nx, pprod_min_ty, t, BinderInfo::Default);
        let t = a.intern_lam(nx, pprod_mot_ty, t, BinderInfo::Default);
        let t = a.intern_lam(nx, type0, t, BinderInfo::Default);
        a.intern_lam(nx, type0, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: pprod_n,
            level_params: Box::default(),
            ty: pprod_ty,
            num_params: 2,
            num_indices: 0,
            all: Box::new([pprod_n]),
            ctors: Box::new([pprod_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: pprod_mk_n,
            level_params: Box::default(),
            ty: pprod_mk_ty,
            indep_ind: pprod_n,
            cidx: 0,
            num_params: 2,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: pprod_rec_n,
            level_params: Box::new([nu]),
            ty: pprod_rec_ty,
            all: Box::new([pprod_n]),
            num_params: 2,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: pprod_mk_n,
                nfields: 2,
                rhs: pprod_rule_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `Nat.below (motive : Nat -> Type 0) (n : Nat) : Type 0`
    let nat_below_n = a.intern_name_str(fx.nat, "below");
    let nat_to_type0 = a.intern_forall(nx, nat_c, type0, BinderInfo::Default);
    let nat_below_ty = {
        let t = a.intern_forall(nx, nat_c, type0, BinderInfo::Default);
        a.intern_forall(nx, nat_to_type0, t, BinderInfo::Default)
    };
    let nat_below_val = {
        let mot = a.intern_lam(nx, nat_c, type0, BinderInfo::Default);
        let z_min = nat_c;
        // `fun k ih => PProd (PProd (motive k) ih) Nat`
        let mk_b = {
            let mk_k = a.intern_app(b3, b1);
            let inner = {
                let t = a.intern_app(pprod_c, mk_k);
                a.intern_app(t, b0)
            };
            let t = a.intern_app(pprod_c, inner);
            a.intern_app(t, nat_c)
        };
        let s_min = {
            let t = a.intern_lam(nx, type0, mk_b, BinderInfo::Default);
            a.intern_lam(nx, nat_c, t, BinderInfo::Default)
        };
        let rec_c = a.intern_const(nat_rec_n, &[l2]);
        let r = a.intern_app(rec_c, mot);
        let r = a.intern_app(r, z_min);
        let r = a.intern_app(r, s_min);
        let r = a.intern_app(r, b0);
        let t = a.intern_lam(nx, nat_c, r, BinderInfo::Default);
        a.intern_lam(nx, nat_to_type0, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: nat_below_n,
        level_params: Box::default(),
        ty: nat_below_ty,
        val: nat_below_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_below_n]),
    });
    let nat_below_c = a.intern_const(nat_below_n, &[]);

    // `Nat.brecOn.go (motive : Nat -> Type 0) (t : Nat) (F : ∀ k, Nat.below motive k -> motive k) : PProd (motive t) (Nat.below motive t)`
    let nat_brec_go_n = a.intern_name_str(fx.nat, "brecOn_go");
    let nat_brec_n = a.intern_name_str(fx.nat, "brecOn");
    let zero_n = a.intern_name_str(fx.nat, "zero");
    let succ_n = a.intern_name_str(fx.nat, "succ");
    let zero_c = a.intern_const(zero_n, &[]);
    let succ_c = a.intern_const(succ_n, &[]);
    let f_ty_under_2 = {
        let below_k = {
            let t = a.intern_app(nat_below_c, b2);
            a.intern_app(t, b0)
        };
        let mot_k = a.intern_app(b3, b1);
        let t = a.intern_forall(nx, below_k, mot_k, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    let brec_go_ret_ty = {
        let mot_t = a.intern_app(b2, b1);
        let below_t = {
            let t = a.intern_app(nat_below_c, b2);
            a.intern_app(t, b1)
        };
        let t = a.intern_app(pprod_c, mot_t);
        a.intern_app(t, below_t)
    };
    let nat_brec_go_ty = {
        let t = a.intern_forall(nx, f_ty_under_2, brec_go_ret_ty, BinderInfo::Default);
        let t = a.intern_forall(nx, nat_c, t, BinderInfo::Default);
        a.intern_forall(nx, nat_to_type0, t, BinderInfo::Default)
    };
    let nat_brec_go_val = {
        // Under `motive(b2), t(b1), F(b0)`:
        let rec_mot = {
            let mot_k = a.intern_app(b3, b0);
            let below_k = {
                let t = a.intern_app(nat_below_c, b3);
                a.intern_app(t, b0)
            };
            let p = a.intern_app(pprod_c, mot_k);
            let p = a.intern_app(p, below_k);
            a.intern_lam(nx, nat_c, p, BinderInfo::Default)
        };
        // Zero minor: `PProd.mk (motive 0) Nat (F 0 Nat.zero) Nat.zero`
        let z_minor = {
            let mot_0 = a.intern_app(b2, zero_c);
            let f_0_0 = {
                let t = a.intern_app(b0, zero_c);
                a.intern_app(t, zero_c)
            };
            let t = a.intern_app(pprod_mk_c, mot_0);
            let t = a.intern_app(t, nat_c);
            let t = a.intern_app(t, f_0_0);
            a.intern_app(t, zero_c)
        };
        // Succ minor: `fun k ih => PProd.mk (motive (succ k)) (PProd (PProd (motive k) (Nat.below motive k)) Nat) (F (succ k) (PProd.mk _ _ ih Nat.zero)) (PProd.mk _ _ ih Nat.zero)`
        let s_minor = {
            // under `motive(b4), t(b3), F(b2), k(b1), ih(b0)`:
            let sk = a.intern_app(succ_c, b1);
            let mot_sk = a.intern_app(b4, sk);
            let mot_k = a.intern_app(b4, b1);
            let below_k = {
                let t = a.intern_app(nat_below_c, b4);
                a.intern_app(t, b1)
            };
            let ih_ty = {
                let t = a.intern_app(pprod_c, mot_k);
                a.intern_app(t, below_k)
            };
            let below_sk_ty = {
                let t = a.intern_app(pprod_c, ih_ty);
                a.intern_app(t, nat_c)
            };
            let below_sk_val = {
                let t = a.intern_app(pprod_mk_c, ih_ty);
                let t = a.intern_app(t, nat_c);
                let t = a.intern_app(t, b0);
                a.intern_app(t, zero_c)
            };
            let fst_val = {
                let t = a.intern_app(b2, sk);
                a.intern_app(t, below_sk_val)
            };
            let pair = {
                let t = a.intern_app(pprod_mk_c, mot_sk);
                let t = a.intern_app(t, below_sk_ty);
                let t = a.intern_app(t, fst_val);
                a.intern_app(t, below_sk_val)
            };
            // under `motive(b3), t(b2), F(b1), k(b0)`: `ih_ty` uses `b3` for `motive`, `b0` for `k`.
            let ih_ty_binder = {
                let mk = a.intern_app(b3, b0);
                let bk = {
                    let t = a.intern_app(nat_below_c, b3);
                    a.intern_app(t, b0)
                };
                let t = a.intern_app(pprod_c, mk);
                a.intern_app(t, bk)
            };
            let t = a.intern_lam(nx, ih_ty_binder, pair, BinderInfo::Default);
            a.intern_lam(nx, nat_c, t, BinderInfo::Default)
        };
        let rec_c = a.intern_const(nat_rec_n, &[l1]);
        let r = a.intern_app(rec_c, rec_mot);
        let r = a.intern_app(r, z_minor);
        let r = a.intern_app(r, s_minor);
        let r = a.intern_app(r, b1);
        let t = a.intern_lam(nx, f_ty_under_2, r, BinderInfo::Default);
        let t = a.intern_lam(nx, nat_c, t, BinderInfo::Default);
        a.intern_lam(nx, nat_to_type0, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: nat_brec_go_n,
        level_params: Box::default(),
        ty: nat_brec_go_ty,
        val: nat_brec_go_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_brec_go_n]),
    });
    let nat_brec_go_c = a.intern_const(nat_brec_go_n, &[]);

    let nat_brec_ty = {
        let mot_t = a.intern_app(b2, b1);
        let t = a.intern_forall(nx, f_ty_under_2, mot_t, BinderInfo::Default);
        let t = a.intern_forall(nx, nat_c, t, BinderInfo::Default);
        a.intern_forall(nx, nat_to_type0, t, BinderInfo::Default)
    };
    let nat_brec_val = {
        let go_call = {
            let t = a.intern_app(nat_brec_go_c, b2);
            let t = a.intern_app(t, b1);
            a.intern_app(t, b0)
        };
        let proj = a.intern_proj(pprod_n, 0, go_call);
        let t = a.intern_lam(nx, f_ty_under_2, proj, BinderInfo::Default);
        let t = a.intern_lam(nx, nat_c, t, BinderInfo::Default);
        a.intern_lam(nx, nat_to_type0, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: nat_brec_n,
        level_params: Box::default(),
        ty: nat_brec_ty,
        val: nat_brec_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_brec_n]),
    });
    let nat_brec_c = a.intern_const(nat_brec_n, &[]);

    // `def FT_brec_mot (n acc : Nat) : Nat :=`
    //   `Nat.brecOn (fun _ => (Fin acc -> Nat) -> Nat) n (fun _ _ _ => 0) (fun _ => 0)`
    //Wait: use extra param `acc` in `motive` (`fun _ => Nat -> Nat` vs `fun _ => (Fin acc) -> ...`
    // where `FT_brec_mot (n acc : Nat) : Fin acc -> Nat`? Even cleaner:
    // `def FT_brec_mot (n acc : Nat) : Nat :=`
    //   `Nat.brecOn (fun _ => Nat -> Nat) ...` vs motive `(fun _ => (Fin acc -> Nat) -> Nat)`
    // Wait: we want `acc` to be in `extra_param_slots` (`spine[brec_k..] = [acc]`), so motive
    // returns `Nat -> Nat`, and inside motive we put an unused-in-result dependent `let` or `Fin`?
    // Even simpler & well-typed:
    // `def mk_const_ty (a : Nat) : Type 0 := Nat`
    // `def FT_brec_mot (n acc : Nat) : Nat :=`
    //   `Nat.brecOn (fun _ => mk_const_ty acc -> Nat) n (fun _ _ _ => 0) acc`!
    // Here `spine[0]` (motive) is `fun _ => mk_const_ty acc -> Nat` (depends on `acc` via `TAG_PI`!),
    // while `F` is `fun _ _ _ => 0` (independent of `acc`!), and `spine[brec_k..]` is `[acc]`!
    // So ONLY the `&spine[..=np]` check in `try_compile_brec_on` catches `FT_brec_mot`!
    let mk_const_ty_n = a.intern_name_str(NameId::ANONYMOUS, "mk_const_ty");
    let mk_const_ty_ty = a.intern_forall(nx, nat_c, type0, BinderInfo::Default);
    let mk_const_ty_val = a.intern_lam(nx, nat_c, nat_c, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: mk_const_ty_n,
        level_params: Box::default(),
        ty: mk_const_ty_ty,
        val: mk_const_ty_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([mk_const_ty_n]),
    });
    let mk_const_ty_c = a.intern_const(mk_const_ty_n, &[]);

    let ft_brec_mot_n = a.intern_name_str(NameId::ANONYMOUS, "FT_brec_mot");
    let ft_brec_mot_ty = {
        let t = a.intern_forall(nx, nat_c, nat_c, BinderInfo::Default);
        a.intern_forall(nx, nat_c, t, BinderInfo::Default)
    };
    let ft_brec_mot_val = {
        // under `n(b1), acc(b0)`:
        // motive = `fun _ => mk_const_ty acc -> Nat` (under motive's `_`, `acc` is `b1`)
        let mct_acc_1 = a.intern_app(mk_const_ty_c, b1);
        let mot_body = a.intern_forall(nx, mct_acc_1, nat_c, BinderInfo::Default);
        let mot = a.intern_lam(nx, nat_c, mot_body, BinderInfo::Default);
        // F = `fun (k : Nat) (below : Nat.below mot k) (_ : mk_const_ty acc) => 0`
        // Wait: make F itself NOT mention `acc` by annotating the 3rd binder with `Nat` (which is defeq to `mk_const_ty acc`)!
        // AND for `below`'s binder type, annotate `Nat.below (fun _ => Nat -> Nat) k` (defeq to `Nat.below mot k`)!
        let plain_mot = a.intern_lam(nx, nat_c, nat_to_nat, BinderInfo::Default);
        let below_plain_k = {
            let t = a.intern_app(nat_below_c, plain_mot);
            a.intern_app(t, b0)
        };
        let f_expr = {
            let t = a.intern_lam(nx, nat_c, n0, BinderInfo::Default);
            let t = a.intern_lam(nx, below_plain_k, t, BinderInfo::Default);
            a.intern_lam(nx, nat_c, t, BinderInfo::Default)
        };
        let r = a.intern_app(nat_brec_c, mot);
        let r = a.intern_app(r, b1);
        let r = a.intern_app(r, f_expr);
        let r = a.intern_app(r, b0);
        let t = a.intern_lam(nx, nat_c, r, BinderInfo::Default);
        a.intern_lam(nx, nat_c, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: ft_brec_mot_n,
        level_params: Box::default(),
        ty: ft_brec_mot_ty,
        val: ft_brec_mot_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([ft_brec_mot_n]),
    });

    // Positive sibling `FT_brec_ok`: identical to `FT_brec_mot` except plain motive `fun _ => Nat -> Nat`
    // (proving `try_compile_brec_on` rejects `FT_brec_mot` solely because of `spine[..=np]`!).
    let ft_brec_ok_n = a.intern_name_str(NameId::ANONYMOUS, "FT_brec_ok");
    let ft_brec_ok_val = {
        let plain_mot = a.intern_lam(nx, nat_c, nat_to_nat, BinderInfo::Default);
        let below_plain_k = {
            let t = a.intern_app(nat_below_c, plain_mot);
            a.intern_app(t, b0)
        };
        let f_expr = {
            let t = a.intern_lam(nx, nat_c, n0, BinderInfo::Default);
            let t = a.intern_lam(nx, below_plain_k, t, BinderInfo::Default);
            a.intern_lam(nx, nat_c, t, BinderInfo::Default)
        };
        let r = a.intern_app(nat_brec_c, plain_mot);
        let r = a.intern_app(r, b1);
        let r = a.intern_app(r, f_expr);
        let r = a.intern_app(r, b0);
        let t = a.intern_lam(nx, nat_c, r, BinderInfo::Default);
        a.intern_lam(nx, nat_c, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: ft_brec_ok_n,
        level_params: Box::default(),
        ty: ft_brec_mot_ty,
        val: ft_brec_ok_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([ft_brec_ok_n]),
    });

    // 7. Axioms `H_pi : FT_pi 99 1 = FT_pi 100 0` and `H_op : FT_op 99 1 = FT_op 100 0`,
    //    and unsound theorems `bad_pi` & `bad_op` that MUST be REJECTED!
    let ft_pi_99_1 = {
        let t = a.intern_app(ft_pi_c, n99);
        a.intern_app(t, n1)
    };
    let ft_pi_100_0 = {
        let t = a.intern_app(ft_pi_c, n100);
        a.intern_app(t, n0)
    };
    let eq_l2 = a.intern_const(eq_n, &[l2]);
    let eq_l1 = a.intern_const(eq_n, &[l1]);
    let eq_refl_l1 = a.intern_const(eq_refl_n, &[l1]);
    let eq_rec_1_2 = a.intern_const(fx.eq_rec, &[l1, l2]);
    let eq_rec_1_1 = a.intern_const(fx.eq_rec, &[l1, l1]);

    let h_pi_n = a.intern_name_str(NameId::ANONYMOUS, "H_pi");
    let h_pi_ty = {
        let t = a.intern_app(eq_l2, boxt_c);
        let t = a.intern_app(t, ft_pi_99_1);
        a.intern_app(t, ft_pi_100_0)
    };
    a.push_decl(Decl::Axiom {
        name: h_pi_n,
        level_params: Box::default(),
        ty: h_pi_ty,
        is_unsafe: false,
    });
    let h_pi_c = a.intern_const(h_pi_n, &[]);

    let ft_op_99_1 = {
        let t = a.intern_app(ft_op_c, n99);
        a.intern_app(t, n1)
    };
    let ft_op_100_0 = {
        let t = a.intern_app(ft_op_c, n100);
        a.intern_app(t, n0)
    };
    let h_op_n = a.intern_name_str(NameId::ANONYMOUS, "H_op");
    let h_op_ty = {
        let t = a.intern_app(eq_l1, boxn_c);
        let t = a.intern_app(t, ft_op_99_1);
        a.intern_app(t, ft_op_100_0)
    };
    a.push_decl(Decl::Axiom {
        name: h_op_n,
        level_params: Box::default(),
        ty: h_op_ty,
        is_unsafe: false,
    });
    let h_op_c = a.intern_const(h_op_n, &[]);

    let burn_200k = a.intern_app(burn_c, n200k);

    let bad_pi_n = a.intern_name_str(NameId::ANONYMOUS, "bad_pi");
    let bad_pi_ty = {
        let mot = {
            let eq_b = {
                let t = a.intern_app(eq_l2, boxt_c);
                let t = a.intern_app(t, ft_pi_99_1);
                a.intern_app(t, b0)
            };
            let t = a.intern_lam(nx, eq_b, nat_c, BinderInfo::Default);
            a.intern_lam(nx, boxt_c, t, BinderInfo::Default)
        };
        let eq_rec_e = {
            let t = a.intern_app(eq_rec_1_2, boxt_c);
            let t = a.intern_app(t, ft_pi_99_1);
            let t = a.intern_app(t, mot);
            let t = a.intern_app(t, n0);
            let t = a.intern_app(t, ft_pi_100_0);
            a.intern_app(t, h_pi_c)
        };
        let lhs = {
            let t = a.intern_app(nat_add_c, burn_200k);
            a.intern_app(t, eq_rec_e)
        };
        let t = a.intern_app(eq_l1, nat_c);
        let t = a.intern_app(t, lhs);
        a.intern_app(t, n0)
    };
    let refl_0 = {
        let t = a.intern_app(eq_refl_l1, nat_c);
        a.intern_app(t, n0)
    };
    a.push_decl(Decl::Theorem {
        name: bad_pi_n,
        level_params: Box::default(),
        ty: bad_pi_ty,
        val: refl_0,
        all: Box::new([bad_pi_n]),
    });

    let bad_op_n = a.intern_name_str(NameId::ANONYMOUS, "bad_op");
    let bad_op_ty = {
        let mot = {
            let eq_b = {
                let t = a.intern_app(eq_l1, boxn_c);
                let t = a.intern_app(t, ft_op_99_1);
                a.intern_app(t, b0)
            };
            let t = a.intern_lam(nx, eq_b, nat_c, BinderInfo::Default);
            a.intern_lam(nx, boxn_c, t, BinderInfo::Default)
        };
        let eq_rec_e = {
            let t = a.intern_app(eq_rec_1_1, boxn_c);
            let t = a.intern_app(t, ft_op_99_1);
            let t = a.intern_app(t, mot);
            let t = a.intern_app(t, n0);
            let t = a.intern_app(t, ft_op_100_0);
            a.intern_app(t, h_op_c)
        };
        let lhs = {
            let t = a.intern_app(nat_add_c, burn_200k);
            a.intern_app(t, eq_rec_e)
        };
        let t = a.intern_app(eq_l1, nat_c);
        let t = a.intern_app(t, lhs);
        a.intern_app(t, n0)
    };
    a.push_decl(Decl::Theorem {
        name: bad_op_n,
        level_params: Box::default(),
        ty: bad_op_ty,
        val: refl_0,
        all: Box::new([bad_op_n]),
    });

    // Direct probe expr for Case C (`TAG_LAM` domain `fun (_ : Fin b0) => 0` with `forbidden_mask = 1`).
    let lam_dom_probe = {
        let fin_b0 = a.intern_app(fin_c, b0);
        a.intern_lam(nx, fin_b0, n0, BinderInfo::Default)
    };
    // Direct probe expr for Case A (`TAG_PI` `(Fin b0) -> Type 0` with `forbidden_mask = 1`).
    let pi_probe = {
        let fin_b0 = a.intern_app(fin_c, b0);
        a.intern_forall(nx, fin_b0, type0, BinderInfo::Default)
    };
    // Direct probe expr for Case B (`Opaque` `op_fn b0` with `forbidden_mask = 1`).
    let op_probe = a.intern_app(op_fn_c, b0);

    a.finalize_readonly();
    let owned = OwnedProgram::from_arena(a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(a);
    let prim = Primitives::new(&view);
    let nats = SharedNaturals::default();

    // Verify all setup declarations (everything before `bad_pi` and `bad_op`) typecheck cleanly!
    let mut check = Check::new(&view, prim.clone(), &nats);
    let bad_pi_gi = view.groups.len() - 2;
    let bad_op_gi = view.groups.len() - 1;
    for (gi, &g) in view.groups[..bad_pi_gi].iter().enumerate() {
        check
            .check_group(g)
            .unwrap_or_else(|e| panic!("setup group {gi} must typecheck cleanly: {e:?}"));
    }

    // 1. Direct `expr_uses_params_runtime` unit assertions (TAG_PI, NonProp Opaque, TAG_LAM domain).
    let mut scratch = ComputeScratch::default();
    let mut m = Machine::new(
        &view,
        &prim,
        &nats,
        view.decls.len() as u32,
        &mut scratch,
        false,
    );
    m.s.templates = Some(Box::new(TemplateStore::default()));
    assert_eq!(
        m.test_expr_uses_params_runtime(pi_probe.0, 1),
        Some(true),
        "expr_uses_params_runtime MUST detect forbidden bvar inside TAG_PI"
    );
    assert_eq!(
        m.test_expr_uses_params_runtime(op_probe.0, 1),
        Some(true),
        "expr_uses_params_runtime MUST detect forbidden bvar inside NonProp Opaque TAG_APP"
    );
    assert_eq!(
        m.test_expr_uses_params_runtime(lam_dom_probe.0, 1),
        Some(true),
        "expr_uses_params_runtime MUST detect forbidden bvar inside TAG_LAM binder domain"
    );

    // 2. Verify positive sibling `FT_brec_ok` DOES fuse into `SwitchRec` via `try_compile_brec_on`
    //    (proving `FT_brec_mot`'s non-fusion is non-vacuous!), whereas:
    //    - `FT_brec_mot` MUST NOT fuse into `SwitchRec` (caught by `spine[..=np]` check), and
    //    - `FT_pi` and `FT_op` MUST NOT emit a self-recursive call via `try_compile_self_rec`
    //      (falling back safely to ordinary `Nat.rec` instead of aliasing distinct `acc` calls!).
    {
        let ix = *view.by_name.get(ft_brec_ok_n.0 as usize).unwrap();
        let DeclKind::Def { rhs, .. } = view.decls[ix as usize].kind else {
            panic!("FT_brec_ok must be Def");
        };
        let CompileOutcome::Compiled(def_id) = m.compile_def_into_store(ft_brec_ok_n.0, ix, rhs)
        else {
            panic!("FT_brec_ok must compile via try_compile_brec_on");
        };
        let store = m.s.templates.as_ref().unwrap();
        let entry_blk = store.defs[def_id as usize].entry_block;
        assert!(
            matches!(
                store.blocks[entry_blk as usize].tail,
                TemplateTail::SwitchRec(_)
            ),
            "FT_brec_ok positive control MUST fuse into TemplateTail::SwitchRec"
        );
    }
    {
        let ix = *view.by_name.get(ft_brec_mot_n.0 as usize).unwrap();
        let DeclKind::Def { rhs, .. } = view.decls[ix as usize].kind else {
            panic!("FT_brec_mot must be Def");
        };
        let outcome = m.compile_def_into_store(ft_brec_mot_n.0, ix, rhs);
        if let CompileOutcome::Compiled(def_id) = outcome {
            let store = m.s.templates.as_ref().unwrap();
            let entry_blk = store.defs[def_id as usize].entry_block;
            assert!(
                !matches!(
                    store.blocks[entry_blk as usize].tail,
                    TemplateTail::SwitchRec(_)
                ),
                "FT_brec_mot MUST NOT fuse into TemplateTail::SwitchRec when motive depends on forbidden param"
            );
        }
    }
    for (label, dn) in [("FT_pi", ft_pi_n), ("FT_op", ft_op_n)] {
        let ix = *view.by_name.get(dn.0 as usize).unwrap();
        let DeclKind::Def { rhs, .. } = view.decls[ix as usize].kind else {
            panic!("{label} must be Def");
        };
        let blocks_before = m.s.templates.as_ref().unwrap().blocks.len();
        let outcome = m.compile_def_into_store(dn.0, ix, rhs);
        if matches!(outcome, CompileOutcome::Compiled(_)) {
            let store = m.s.templates.as_ref().unwrap();
            let has_self_call = store.blocks[blocks_before..].iter().any(|b| {
                matches!(
                    b.tail,
                    TemplateTail::CallConst { name, .. }
                        | TemplateTail::SwitchCallConst { name, .. }
                        if name == dn.0
                )
            });
            assert!(
                !has_self_call,
                "{label} MUST NOT emit a fused self-recursive call when prefix depends on forbidden param"
            );
        }
    }

    // 3. End-to-end kernel rejection of both `bad_pi` and `bad_op` Eq.rec K-reduction exploits!
    assert!(
        check.check_group(view.groups[bad_pi_gi]).is_err(),
        "bad_pi (TAG_PI self-rec aliasing Eq.rec K-reduction) MUST be REJECTED"
    );
    assert!(
        check.check_group(view.groups[bad_op_gi]).is_err(),
        "bad_op (Opaque self-rec aliasing Eq.rec K-reduction) MUST be REJECTED"
    );
}
