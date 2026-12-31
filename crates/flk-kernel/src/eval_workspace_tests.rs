//! Workspace eval/scheduler/transaction tests for `flk-kernel`.

use crate::arena::intern::{GlobalArena, InductiveBlockSpan};
use crate::compute::SharedNaturals;
use crate::decl::CheckConfig;
use crate::heap::{
    DEFAULT_HEAP_ENV_LIMIT, DEFAULT_HEAP_VAL_LIMIT, MODERATE_PARALLEL_HEAP_VAL_LIMIT,
    SINGLE_THREAD_HEAP_VAL_LIMIT, WIDE_PARALLEL_HEAP_VAL_LIMIT,
};
use crate::nat::Primitives;
#[allow(unused_imports)]
use crate::scheduler::*;
use crate::session::*;
use crate::source::OwnedProgram;
use crate::tx::*;
use crate::types::{
    ConstructorInfo, Decl, ExprId, FVarId, InductiveInfo, KernelOutcome, NameId, RecursorInfo,
};
use crate::*;
#[cfg(feature = "native-io")]
use std::sync::atomic::{AtomicU32, AtomicUsize};

use crate::arena::intern::ExprInput;

#[test]
fn compact_capture_trims_all_low_masks_and_preserves_shared_suffixes() {
    let mut arena = GlobalArena::new();
    let mut bodies = vec![arena.intern_expr(ExprInput::BVar(0))];
    for i in 1..14u32 {
        let arg_id = arena.intern_expr(ExprInput::BVar(i));
        for j in 0..bodies.len() {
            let fn_id = bodies[j];
            bodies.push(arena.intern_expr(ExprInput::App { fn_id, arg_id }));
        }
    }
    let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&arena);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);
    let mut rows = vec![0];
    for i in 0..15 {
        let x = if i % 4 == 0 { 1 } else { c.v(Val::Small(i)) };
        rows.push(c.push(*rows.last().unwrap(), x));
    }
    for (mask, body) in bodies.into_iter().enumerate() {
        let len = (usize::BITS - mask.leading_zeros()) as usize;
        for env in [rows[len], rows[15]] {
            let mut expected = 0;
            for n in (0..len).rev() {
                let v = c.slot(env, n as u32).unwrap();
                expected = c.push(expected, if mask & (1 << n) == 0 { 1 } else { v });
            }
            assert_eq!(c.capture(body.0, env).unwrap(), Scope(body.0, expected));
        }
        if len > 1 {
            assert!(c.capture(body.0, rows[len - 1]).is_err());
        }
    }
}

#[test]
fn ancestor_and_single_slot_keys_respect_free_variables() {
    let mut arena = GlobalArena::new();
    let b = arena.intern_expr(ExprInput::BVar(3));
    let single = arena.intern_expr(ExprInput::App {
        fn_id: b,
        arg_id: b,
    });
    let hi = arena.intern_expr(ExprInput::BVar(17));
    let high = arena.intern_expr(ExprInput::App {
        fn_id: hi,
        arg_id: hi,
    });
    let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&arena);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);
    let mut rows = vec![0];
    for i in 0..64 {
        let x = c.v(Val::Small(i));
        rows.push(c.push(*rows.last().unwrap(), x));
    }
    for (i, &env) in rows.iter().enumerate() {
        for n in 0..=i + 3 {
            assert_eq!(c.outer(env, n as u32), rows[i.saturating_sub(n)]);
        }
    }
    let mut a = rows[32];
    let mut b = rows[64];
    for _ in 0..16 {
        a = c.push(a, 1);
        b = c.push(b, 1);
    }
    let v = c.eval(single.0, a).unwrap();
    let key = c.eval_cache_key(single.0, b);
    assert_eq!(c.h.eval.get(single.0, key), v);
    assert_eq!(c.eval(single.0, b).unwrap(), v);
    assert!(c.eval(single.0, 0).is_err());
    assert_ne!(c.eval(high.0, a).unwrap(), c.eval(high.0, b).unwrap());
}

#[test]
fn deep_calls_restore_outer_arguments_and_discard_partial_results() {
    let mut arena = GlobalArena::new();
    let f = arena.intern_expr(ExprInput::BVar(2));
    let x = arena.intern_expr(ExprInput::BVar(1));
    let y = arena.intern_expr(ExprInput::BVar(0));
    let mut body = x;
    for _ in 0..180 {
        let a = arena.intern_expr(ExprInput::App {
            fn_id: f,
            arg_id: y,
        });
        let b = arena.intern_expr(ExprInput::App {
            fn_id: a,
            arg_id: body,
        });
        body = arena.intern_expr(ExprInput::App {
            fn_id: b,
            arg_id: x,
        });
    }
    let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&arena);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);
    let f = c.v(Val::Small(1));
    let x = c.v(Val::Small(2));
    let y = c.v(Val::Small(3));
    let e = c.push(0, f);
    let e = c.push(e, x);
    let e = c.push(e, y);
    c.budget = 100;
    assert!(matches!(
        c.eval_iter(body.0, e),
        Err(V2Error::BudgetExhausted)
    ));
    c.budget = u64::MAX;
    let mut v = c.eval_iter(body.0, e).unwrap();
    for _ in 0..180 {
        assert_eq!(c.head(v), f);
        let args = c.slice(v);
        assert_eq!((args.len(), args[0], args[2]), (3, y, x));
        v = args[1];
    }
    assert_eq!(v, x);
}

#[test]
fn ind205_validate_tx_expr_saturated_u16_max_exact_fallback() {
    use crate::types::{BinderInfo, LevelId};

    // 1. Real 65,536-nested closed lambda saturating `loose_bvar_range` to `u16::MAX`
    //    must be accepted by `validate_tx_expr` via `expr_has_loose_bvar_exact`.
    let mut a = GlobalArena::new_uninterned();
    let prop = a.push_uninterned_sort(LevelId::ZERO);
    let mut closed = a.push_uninterned_bvar(65_535);
    for _ in 0..65_536 {
        closed = a.push_uninterned_lam(NameId::ANONYMOUS, prop, closed, BinderInfo::Default);
    }
    assert_eq!(a.loose_bvar_range(closed), u16::MAX);
    validate_tx_expr(&a, closed)
        .expect("closed 65,536-binder lambda with saturated u16::MAX must pass validate_tx_expr");

    // 2. Real 65,536-nested OPEN lambda (`BVar(65_536)` escapes by 1) with saturated
    //    `loose_bvar_range == u16::MAX` must still be rejected with `LOOSE_BVAR`.
    let mut open = a.push_uninterned_bvar(65_536);
    for _ in 0..65_536 {
        open = a.push_uninterned_lam(NameId::ANONYMOUS, prop, open, BinderInfo::Default);
    }
    assert_eq!(a.loose_bvar_range(open), u16::MAX);
    let err = validate_tx_expr(&a, open)
        .expect_err("open 65,536-binder lambda must be rejected with LOOSE_BVAR");
    assert!(
        matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "LOOSE_BVAR"),
        "expected LOOSE_BVAR for escaping BVar(65_536)"
    );

    // 3. End-to-end through `V2Transaction::infer_expr`: a closed term whose `loose_bvar_range`
    //    saturated to `u16::MAX` still typechecks cleanly.
    let mut a2 = GlobalArena::new();
    let prop2 = a2.intern_sort(LevelId::ZERO);
    let mut session = V2Session::new(CheckConfig::default());
    assert!(matches!(
        session.verify_wave_durable(&a2, 0),
        KernelOutcome::Accepted
    ));
    let mut tx = session.try_begin_tx(&mut a2).unwrap();
    let lam_closed =
        tx.arena_mut()
            .intern_lam(NameId::ANONYMOUS, prop2, prop2, BinderInfo::Default);
    tx.arena_mut().tamper_expr_for_test(lam_closed, |hot| {
        hot.loose_bvar_range = u16::MAX;
    });
    let ctx = LocalCtx::new();
    assert!(tx.infer_expr(&ctx, lam_closed, &[]).is_ok());
}

#[test]
fn captures_free_cleared_on_program_invalidation() {
    // Program 1: `e` is `App(Sort(0), BVar(70))` (`>= 61`, hits `captures.free`, free bit 70).
    let mut a1 = GlobalArena::new();
    let prop1 = a1.intern_expr(ExprInput::Sort(crate::types::LevelId::ZERO));
    let b70 = a1.intern_expr(ExprInput::BVar(70));
    let e1 = a1.intern_expr(ExprInput::App {
        fn_id: prop1,
        arg_id: b70,
    });
    let owned1 = OwnedProgram::from_arena(&a1, CheckPolicy::StrictArena, 1).unwrap();
    let p1 = owned1.view(&a1);
    let ns = SharedNaturals::default();
    let mut c1 = Check::new(&p1, Primitives::new(&p1), &ns);
    let mut env1 = 0;
    for i in 0..75u64 {
        let v = c1.v(Val::Small(100 + i));
        env1 = c1.push(env1, v);
    }
    let s1 = c1.capture(e1.0, env1).unwrap();
    assert_ne!(s1.1, 0);

    // Reuse the same `Heap` on Program 2 where the SAME `ExprId` (`e1.0`) holds a
    // DIFFERENT `>= 61` expression (`App(Sort(0), BVar(72))`).
    let mut heap = c1.h;
    heap.clear_for_new_program();
    let mut a2 = GlobalArena::new();
    let prop2 = a2.intern_expr(ExprInput::Sort(crate::types::LevelId::ZERO));
    let b72 = a2.intern_expr(ExprInput::BVar(72));
    let e2 = a2.intern_expr(ExprInput::App {
        fn_id: prop2,
        arg_id: b72,
    });
    assert_eq!(e1.0, e2.0);
    let owned2 = OwnedProgram::from_arena(&a2, CheckPolicy::StrictArena, 1).unwrap();
    let p2 = owned2.view(&a2);
    let mut c2 = Check::with_heap(&p2, Primitives::new(&p2), &ns, heap, None);
    let mut env2 = 0;
    for i in 0..75u64 {
        let v = c2.v(Val::Small(200 + i));
        env2 = c2.push(env2, v);
    }
    // Only slot 71 (72 - 1) must be kept; slot 69 (70 - 1) must be padded to 1.
    let s2 = c2.capture(e2.0, env2).unwrap();
    assert_eq!(c2.slot(s2.1, 69).unwrap(), 1);
    assert_eq!(c2.slot(s2.1, 71).unwrap(), c2.slot(env2, 71).unwrap());
}

#[test]
fn heap_lazy_captures_maybe_clear_env_bound_and_spike_shrink() {
    // 1. Fresh Heap must not eagerly allocate capture or equality caches.
    let mut h = Heap::new();
    assert_eq!(h.captures.free.capacity(), 0);
    assert_eq!(h.equal.capacity_slots(), 0);

    // 2. `Heap::maybe_clear()` must bound cross-declaration `env` growth even when
    //    `val.len() <= 350_000`, AND must NOT spuriously clear warm heaps on repeated
    //    fixed-size `ValueCache::put()` writes alone.
    for i in 0..800_000u32 {
        h.eval.put(i & 0xff, 1, 2);
    }
    h.maybe_clear();
    assert_eq!(
        h.eval.get(0, 1),
        2,
        "Heap::maybe_clear must not wipe warm fixed-size ValueCache on cumulative writes"
    );
    let dummy = Binding {
        slots: [1, 0, 0, 0, 0, 0, 0, 0],
        out: [0; 4],
        out8: 0,
        pad: 0,
        sub: 0,
        top: 0,
    };
    let env_trigger = h.env_limit + 1;
    h.env.resize(env_trigger, dummy);
    assert!(h.slots.len() <= h.val_limit);
    h.maybe_clear();
    assert!(
        h.env.len() <= 4,
        "Heap::maybe_clear must reset env when env.len() > env_limit (got {})",
        h.env.len()
    );
    // Oversized `env` spike (> table_cap) must shrink in `Heap::clear()`.
    h.env.reserve(h.table_cap + 200_000);
    h.clear();
    assert!(
        h.env.capacity() <= 262_144,
        "Heap::clear must shrink env spike capacity (got {})",
        h.env.capacity()
    );

    // 3. `Heap::clear()` must shrink peak capacities across `val`, `memo`, `uf_parent`,
    //    `roots`, `big`, `replaced`, and `checked_binders` on spikes above `table_cap`,
    //    and clear `equal`.
    h.slots.reserve(h.table_cap + 200_000);
    h.uf_parent.reserve(h.table_cap + 200_000);
    h.roots.reserve(4_096);
    h.big.reserve(4_096);
    h.replaced.reserve(65_536);
    h.equal.put(1, 2, true);
    h.checked_binders.reserve(MAX_CHECKED_BINDERS + 8_192);
    h.clear();
    assert!(h.slots.capacity() <= 262_144);
    assert!(h.uf_parent.capacity() <= 262_144);
    assert!(h.roots.capacity() <= 256);
    assert!(h.big.capacity() <= 256);
    assert_eq!(h.replaced.capacity(), 0);
    assert_eq!(h.equal.get(1, 2), None);
    assert_eq!(h.checked_binders.capacity(), 0);
}

#[test]
fn uf_parent_transitivity_congruence_transparency_isolation_and_clear() {
    use crate::types::{DefinitionSafety, LevelId, ReducibilityHints};

    let mut a = GlobalArena::new();
    let l1 = a.intern_level(crate::types::LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let t_n = a.intern_name_str(NameId::ANONYMOUS, "T");
    let x_n = a.intern_name_str(NameId::ANONYMOUS, "x");
    let f_n = a.intern_name_str(NameId::ANONYMOUS, "f");
    let d1_n = a.intern_name_str(NameId::ANONYMOUS, "d1");
    let d2_n = a.intern_name_str(NameId::ANONYMOUS, "d2");
    let t_c = a.intern_const(t_n, &[]);
    let x_c = a.intern_const(x_n, &[]);
    let f_c = a.intern_const(f_n, &[]);
    let d1_c = a.intern_const(d1_n, &[]);
    let d2_c = a.intern_const(d2_n, &[]);
    let f_ty = a.intern_expr(ExprInput::ForallE {
        binder_name: x_n,
        domain_ty: t_c,
        body: t_c,
        binder_info: crate::types::BinderInfo::Default,
    });
    a.push_decl(Decl::Axiom {
        name: t_n,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: x_n,
        level_params: Box::default(),
        ty: t_c,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: f_n,
        level_params: Box::default(),
        ty: f_ty,
        is_unsafe: false,
    });
    // Opaque-hint defs: equal under `TransparencyMode::All`, NOT under `TransparencyMode::Reducible`!
    a.push_decl(Decl::Definition {
        name: d1_n,
        level_params: Box::default(),
        ty: t_c,
        val: x_c,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Safe,
        all: Box::new([d1_n]),
    });
    a.push_decl(Decl::Definition {
        name: d2_n,
        level_params: Box::default(),
        ty: t_c,
        val: d1_c,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Safe,
        all: Box::new([d2_n]),
    });
    let f_d2 = a.intern_app(f_c, d2_c);
    let f_x = a.intern_app(f_c, x_c);
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&a);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);
    c.limit = owned.decls.len() as u32;

    let vx = c.eval(x_c.0, 0).unwrap();
    let vd1 = c.eval(d1_c.0, 0).unwrap();
    let vd2 = c.eval(d2_c.0, 0).unwrap();
    let v_fd2 = c.eval(f_d2.0, 0).unwrap();
    let v_fx = c.eval(f_x.0, 0).unwrap();

    // 1. Prove `d1 ≡ x` and `d2 ≡ d1` under `All`.
    assert!(c.eq(vd1, vx).unwrap());
    assert!(c.eq(vd2, vd1).unwrap());
    #[cfg(not(feature = "force-iter"))]
    {
        // Pure reduction equalities merge in `uf_parent` without polluting `EqCache`.
        assert_eq!(c.h.uf_find(vd2), c.h.uf_find(vx));
        assert_eq!(c.h.equal.get(vd1, vx), None);
        // Zero-fuel `args_uf_congruent` immediately proves `f d2 ≡ f x` in a single `start()`
        // step with zero recursive argument comparisons or unfolding.
        let steps_before = c.steps;
        assert!(c.eq(v_fd2, v_fx).unwrap());
        assert_eq!(c.steps, steps_before + 1);
    }
    #[cfg(feature = "force-iter")]
    {
        // Under `force-iter`, `eq_iter` stays conservatively pairwise in `EqCache`, while
        // `whnf` still records pure WHNF reductions into `uf_parent`.
        assert_eq!(c.h.equal.get(vd1, vx), Some(true));
        assert_eq!(c.whnf(vd2).unwrap(), vx);
        assert_eq!(c.h.uf_find(vd2), c.h.uf_find(vx));
        assert!(c.eq(v_fd2, v_fx).unwrap());
        c.h.equal.clear();
    }

    // 2. Switching to `TransparencyMode::Reducible` MUST ignore `uf_parent` (soundness isolation!).
    c.transparency = TransparencyMode::Reducible;
    c.h.slots[vd1 as usize].memo = Memo::default();
    c.h.slots[vd2 as usize].memo = Memo::default();
    assert!(
        !c.eq(vd1, vx).unwrap(),
        "Reducible query must not inherit TransparencyMode::All uf_parent union"
    );
    assert!(
        !c.eq(v_fd2, v_fx).unwrap(),
        "Reducible query must not inherit TransparencyMode::All args_uf_congruent"
    );

    // 3. `Heap::clear()` resets `uf_parent` cleanly.
    c.h.clear();
    assert_eq!(c.h.uf_parent.len(), c.h.slots.len());
    assert_eq!(c.h.uf_find(1), 1);
}

#[test]
fn uf_parent_negative_cache_not_poisoned_by_struct_eta_asymmetry() {
    use crate::types::{BinderInfo, ConstructorInfo, InductiveInfo, LevelId};

    let mut a = GlobalArena::new();
    let prop = a.intern_sort(LevelId::ZERO);
    let l1 = a.intern_level(crate::types::LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);

    let p_n = a.intern_name_str(NameId::ANONYMOUS, "P");
    let pf_n = a.intern_name_str(NameId::ANONYMOUS, "pf");
    let box_n = a.intern_name_str(NameId::ANONYMOUS, "PBox");
    let mk_n = a.intern_name_str(box_n, "mk");
    let x_n = a.intern_name_str(NameId::ANONYMOUS, "x");
    let y_n = a.intern_name_str(NameId::ANONYMOUS, "y");

    let p_c = a.intern_const(p_n, &[]);
    let pf_c = a.intern_const(pf_n, &[]);
    let box_c = a.intern_const(box_n, &[]);
    let mk_c = a.intern_const(mk_n, &[]);
    let x_c = a.intern_const(x_n, &[]);
    let y_c = a.intern_const(y_n, &[]);
    let mk_ty = a.intern_expr(ExprInput::ForallE {
        binder_name: pf_n,
        domain_ty: p_c,
        body: box_c,
        binder_info: BinderInfo::Default,
    });
    let c_expr = a.intern_app(mk_c, pf_c);

    a.push_decl(Decl::Axiom {
        name: p_n,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: pf_n,
        level_params: Box::default(),
        ty: p_c,
        is_unsafe: false,
    });
    a.push_inductive_block(
        vec![InductiveInfo {
            name: box_n,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([box_n]),
            ctors: Box::new([mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: mk_n,
            level_params: Box::default(),
            ty: mk_ty,
            indep_ind: box_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![],
    );
    a.push_decl(Decl::Axiom {
        name: x_n,
        level_params: Box::default(),
        ty: box_c,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: y_n,
        level_params: Box::default(),
        ty: box_c,
        is_unsafe: false,
    });
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&a);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);
    c.limit = owned.decls.len() as u32;

    let vc = c.eval(c_expr.0, 0).unwrap();
    let vx = c.eval(x_c.0, 0).unwrap();
    let vy = c.eval(y_c.0, 0).unwrap();

    // 1. `PBox.mk pf ≡ x` succeeds via 1-field `struct_eta` + proof irrelevance — impure,
    //    so it records in pairwise `EqCache` and MUST NOT merge `{vc, vx}` into `uf_parent`.
    assert!(c.eq(vc, vx).unwrap());
    assert_ne!(c.h.uf_find(vc), c.h.uf_find(vx));
    assert_eq!(c.h.equal.get(vc, vx), Some(true));

    // 2. Comparing two stuck neutrals `(x, y)` fails `struct_eta` (neither side is a constructor)
    //    and caches `false` on raw `(vx, vy)` — MUST NOT poison `(vc, vy)`!
    assert!(!c.eq(vx, vy).unwrap());

    // 3. `PBox.mk pf ≡ y` must still succeed (regression for Mathlib `normalizationDiagram._proof_5`).
    assert!(
        c.eq(vc, vy).unwrap(),
        "negative EqCache entry on stuck neutrals must not poison constructor struct_eta pair"
    );
    assert_ne!(c.h.uf_find(vc), c.h.uf_find(vy));

    // 4. Because both `vc ≡ vx` and `vc ≡ vy` used non-confluent `struct_eta` + proof irrelevance,
    //    neither entered `uf_parent`, so `(vx, vy)` MUST remain `false` (no transitive UF pollution).
    assert!(!c.eq(vx, vy).unwrap());
}

#[test]
fn uf_parent_k_reduce_memo_core_hit_and_iota_struct_eta_stay_impure() {
    use crate::types::{
        BinderInfo, ConstructorInfo, InductiveInfo, LevelId, LevelNode, RecursorInfo, RecursorRule,
    };
    let mut a = GlobalArena::new();
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let l2 = a.intern_level(LevelNode::Succ(l1));
    let u_name = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(u_name));
    let prop = a.intern_sort(l0);
    let type0 = a.intern_sort(l1);
    let type1 = a.intern_sort(l2);
    let sort_u = a.intern_sort(lu);
    let bi = BinderInfo::Default;
    let anon = NameId::ANONYMOUS;
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);

    // 1. K-reducible `True : Prop` (`True.intro : True`, `True.rec` with `k: true`).
    let true_n = a.intern_name_str(anon, "MyTrue");
    let true_intro_n = a.intern_name_str(true_n, "intro");
    let true_rec_n = a.intern_name_str(true_n, "rec");
    let true_c = a.intern_const(true_n, &[]);
    let true_intro_c = a.intern_const(true_intro_n, &[]);
    let true_rec_c = a.intern_const(true_rec_n, &[]);
    let true_mot_ty = a.intern_forall(anon, true_c, type0, bi);
    let true_rec_ty = {
        let m_app_intro = a.intern_app(b0, true_intro_c);
        let m_app_t = a.intern_app(b2, b0);
        let p_t = a.intern_forall(anon, true_c, m_app_t, bi);
        let p_min = a.intern_forall(anon, m_app_intro, p_t, bi);
        a.intern_forall(anon, true_mot_ty, p_min, bi)
    };
    let true_rec_rhs = {
        let inner = a.intern_lam(anon, type0, b0, bi);
        a.intern_lam(anon, true_mot_ty, inner, bi)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: true_n,
            level_params: Box::default(),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([true_n]),
            ctors: Box::new([true_intro_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: true_intro_n,
            level_params: Box::default(),
            ty: true_c,
            indep_ind: true_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: true_rec_n,
            level_params: Box::default(),
            ty: true_rec_ty,
            all: Box::new([true_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: true_intro_n,
                nfields: 0,
                rhs: true_rec_rhs,
            }]),
            k: true,
            is_unsafe: false,
        }],
    );
    let h_n = a.intern_name_str(anon, "hTrue");
    a.push_decl(Decl::Axiom {
        name: h_n,
        level_params: Box::default(),
        ty: true_c,
        is_unsafe: false,
    });
    let h_c = a.intern_const(h_n, &[]);

    // 2. Non-Prop single-ctor structure `Box : Type 0` (triggers fast `returns_type` eta shortcut).
    let box_n = a.intern_name_str(anon, "TBox");
    let box_mk_n = a.intern_name_str(box_n, "mk");
    let box_rec_n = a.intern_name_str(box_n, "rec");
    let box_c = a.intern_const(box_n, &[]);
    let box_rec_c = a.intern_const(box_rec_n, &[]);
    let box_mk_ty = a.intern_forall(anon, prop, box_c, bi);
    let box_mot_ty = a.intern_forall(anon, box_c, type0, bi);
    let prop_to_type0 = a.intern_forall(anon, prop, type0, bi);
    let box_rec_ty = {
        let p_t = a.intern_forall(anon, box_c, type0, bi);
        let p_min = a.intern_forall(anon, prop_to_type0, p_t, bi);
        a.intern_forall(anon, box_mot_ty, p_min, bi)
    };
    let box_rec_rhs = {
        let app = a.intern_app(b1, b0);
        let lam_f = a.intern_lam(anon, prop, app, bi);
        let lam_m = a.intern_lam(anon, prop_to_type0, lam_f, bi);
        a.intern_lam(anon, box_mot_ty, lam_m, bi)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: box_n,
            level_params: Box::default(),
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
            level_params: Box::default(),
            ty: box_mk_ty,
            indep_ind: box_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: box_rec_n,
            level_params: Box::default(),
            ty: box_rec_ty,
            all: Box::new([box_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: box_mk_n,
                nfields: 1,
                rhs: box_rec_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );
    let xb_n = a.intern_name_str(anon, "xBox");
    a.push_decl(Decl::Axiom {
        name: xb_n,
        level_params: Box::default(),
        ty: box_c,
        is_unsafe: false,
    });
    let xb_c = a.intern_const(xb_n, &[]);

    // 3. Polymorphic single-ctor structure `PolyBox.{u} : Sort u` (instantiated at `l1`,
    //    so `returns_type(fam.ty)` is false and `iota` takes the `!self.prop(ty)` fallback).
    let pbox_n = a.intern_name_str(anon, "PolyBox");
    let pbox_mk_n = a.intern_name_str(pbox_n, "mk");
    let pbox_rec_n = a.intern_name_str(pbox_n, "rec");
    let pbox_u = a.intern_const(pbox_n, &[lu]);
    let pbox_1 = a.intern_const(pbox_n, &[l1]);
    let pbox_rec_1 = a.intern_const(pbox_rec_n, &[l1]);
    let pbox_mk_ty = a.intern_forall(anon, prop, pbox_u, bi);
    let pbox_mot_ty = a.intern_forall(anon, pbox_u, type0, bi);
    let pbox_rec_ty = {
        let p_t = a.intern_forall(anon, pbox_u, type0, bi);
        let p_min = a.intern_forall(anon, prop_to_type0, p_t, bi);
        a.intern_forall(anon, pbox_mot_ty, p_min, bi)
    };
    let pbox_rec_rhs = {
        let app = a.intern_app(b1, b0);
        let lam_f = a.intern_lam(anon, prop, app, bi);
        let lam_m = a.intern_lam(anon, prop_to_type0, lam_f, bi);
        a.intern_lam(anon, pbox_mot_ty, lam_m, bi)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: pbox_n,
            level_params: Box::new([u_name]),
            ty: sort_u,
            num_params: 0,
            num_indices: 0,
            all: Box::new([pbox_n]),
            ctors: Box::new([pbox_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: pbox_mk_n,
            level_params: Box::new([u_name]),
            ty: pbox_mk_ty,
            indep_ind: pbox_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: pbox_rec_n,
            level_params: Box::new([u_name]),
            ty: pbox_rec_ty,
            all: Box::new([pbox_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: pbox_mk_n,
                nfields: 1,
                rhs: pbox_rec_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );
    let xpb_n = a.intern_name_str(anon, "xPolyBox");
    a.push_decl(Decl::Axiom {
        name: xpb_n,
        level_params: Box::default(),
        ty: pbox_1,
        is_unsafe: false,
    });
    let xpb_c = a.intern_const(xpb_n, &[]);
    let f_prop_n = a.intern_name_str(anon, "fProp");
    a.push_decl(Decl::Axiom {
        name: f_prop_n,
        level_params: Box::default(),
        ty: prop_to_type0,
        is_unsafe: false,
    });
    let f_prop_c = a.intern_const(f_prop_n, &[]);

    let k_app = {
        let mot = a.intern_lam(anon, true_c, type1, bi);
        let r1 = a.intern_app(true_rec_c, mot);
        let r2 = a.intern_app(r1, prop);
        a.intern_app(r2, h_c)
    };
    let box_app = {
        let mot = a.intern_lam(anon, box_c, type0, bi);
        let r1 = a.intern_app(box_rec_c, mot);
        let r2 = a.intern_app(r1, f_prop_c);
        a.intern_app(r2, xb_c)
    };
    let pbox_app = {
        let mot = a.intern_lam(anon, pbox_1, type0, bi);
        let r1 = a.intern_app(pbox_rec_1, mot);
        let r2 = a.intern_app(r1, f_prop_c);
        a.intern_app(r2, xpb_c)
    };
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&a);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);
    c.limit = owned.decls.len() as u32;

    // 1. K-reduction: call #1 warms `memo.core` while `memo.wh == 0`; call #2 hits `memo.core`
    //    from both `whnf()` and `eq()` — MUST stay impure and never merge into `uf_parent`.
    let vk = c.eval(k_app.0, 0).unwrap();
    let vprop = c.eval(prop.0, 0).unwrap();
    assert_eq!(c.core(vk).unwrap(), vprop);
    assert_eq!(c.h.slots[vk as usize].memo.wh_raw(), 0);
    assert!(
        c.h.k_impure_core.contains(&vk),
        "K-reduced core() must record vk in k_impure_core"
    );
    assert_ne!(c.h.uf_find(vk), c.h.uf_find(vprop));
    assert_eq!(c.whnf(vk).unwrap(), vprop);
    assert_eq!(
        c.h.slots[vk as usize].memo.wh_raw(),
        vprop | ABS,
        "whnf() hitting K-reduced core must tag Memo::wh with ABS"
    );
    assert_ne!(
        c.h.uf_find(vk),
        c.h.uf_find(vprop),
        "whnf() hitting K-reduced memo.core must not union into uf_parent"
    );
    assert!(c.eq(vk, vprop).unwrap());
    assert_ne!(
        c.h.uf_find(vk),
        c.h.uf_find(vprop),
        "eq() hitting K-reduced memo.core must not union into uf_parent"
    );

    // 2. Non-Prop `struct_eta` fast shortcut (`returns_type`): must stay impure across `core`/`whnf`/`eq`.
    let vbox = c.eval(box_app.0, 0).unwrap();
    let vbox_res = c.core(vbox).unwrap();
    assert_ne!(vbox_res, vbox);
    assert!(c.h.k_impure_core.contains(&vbox));
    assert_ne!(c.h.uf_find(vbox), c.h.uf_find(vbox_res));
    assert_eq!(c.whnf(vbox).unwrap(), vbox_res);
    assert_eq!(c.h.slots[vbox as usize].memo.wh_raw(), vbox_res | ABS);
    assert_ne!(c.h.uf_find(vbox), c.h.uf_find(vbox_res));
    assert!(c.eq(vbox, vbox_res).unwrap());
    assert_ne!(c.h.uf_find(vbox), c.h.uf_find(vbox_res));

    // 3. Non-Prop `struct_eta` `!self.prop(ty)` fallback (`PolyBox.{1}`): must stay impure across `core`/`whnf`/`eq`.
    let vpbox = c.eval(pbox_app.0, 0).unwrap();
    let vpbox_res = c.core(vpbox).unwrap();
    assert_ne!(vpbox_res, vpbox);
    assert_ne!(c.h.uf_find(vpbox), c.h.uf_find(vpbox_res));
    assert_eq!(c.whnf(vpbox).unwrap(), vpbox_res);
    assert_ne!(c.h.uf_find(vpbox), c.h.uf_find(vpbox_res));
    assert!(c.eq(vpbox, vpbox_res).unwrap());
    assert_ne!(c.h.uf_find(vpbox), c.h.uf_find(vpbox_res));
}

#[test]
fn iterative_free_mask_handles_deep_and_wide_bvars_without_recursion() {
    let mut a = GlobalArena::new();
    let prop = a.intern_expr(ExprInput::Sort(crate::types::LevelId::ZERO));
    // 1. Deep chain (> 192 layers) wrapping `BVar(70)` (`>= 61` overflow) must hit depth cap
    //    conservatively (`MASK_RETAIN_ENV` -> retains original `env`) without native recursion.
    let mut deep = a.intern_expr(ExprInput::BVar(70));
    for _ in 0..250 {
        deep = a.intern_expr(ExprInput::App {
            fn_id: prop,
            arg_id: deep,
        });
    }
    // 2. Wide `BVar(130)` (`>= 126`) must take `MASK_WIDE_BVAR` -> sparse fallback and
    //    keep exact slot 129 while padding slot 19.
    let b130 = a.intern_expr(ExprInput::BVar(130));
    let wide = a.intern_expr(ExprInput::App {
        fn_id: prop,
        arg_id: b130,
    });
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&a);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);
    let mut env = 0;
    for i in 0..135u64 {
        let v = c.v(Val::Small(1000 + i));
        env = c.push(env, v);
    }
    let s_deep = c.capture(deep.0, env).unwrap();
    assert_eq!(
        s_deep.1, env,
        "depth > 192 HIGH_USE body must retain env conservatively"
    );
    let s_wide = c.capture(wide.0, env).unwrap();
    assert_eq!(c.slot(s_wide.1, 19).unwrap(), 1);
    assert_eq!(c.slot(s_wide.1, 129).unwrap(), c.slot(env, 129).unwrap());
}

#[test]
fn start_eval_app_and_evaluate_enforce_heap_capacity() {
    let mut a = GlobalArena::new();
    let prop = a.intern_expr(ExprInput::Sort(crate::types::LevelId::ZERO));
    let app = a.intern_expr(ExprInput::App {
        fn_id: prop,
        arg_id: prop,
    });
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&a);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);
    // Push values beyond our test override cap.
    for i in 0..8u64 {
        let _ = c.v(Val::Small(i));
    }
    c.heap_cap_override = Some(4);

    // 1. `start()` must enforce heap capacity when `(steps & 0x3fff) == 0`.
    c.steps = 0x3fff;
    let err = c.start().expect_err("start() must decline on heap cap");
    assert!(
        matches!(err.into_outcome(), KernelOutcome::Declined(ref msg) if msg.contains("heap capacity"))
    );

    // 2. Native `eval_app()` (depth = 0 < NATIVE_DEPTH_LIMIT) must enforce heap capacity.
    c.depth = 0;
    c.steps = 0x3fff;
    let err = c
        .eval_app(app.0, 0, 0, p.expr(app.0))
        .expect_err("eval_app() must decline on heap cap");
    assert!(
        matches!(err.into_outcome(), KernelOutcome::Declined(ref msg) if msg.contains("heap capacity"))
    );

    // 3. Native `evaluate()` (depth = 0 < NATIVE_DEPTH_LIMIT) must enforce heap capacity.
    c.depth = 0;
    c.steps = 0x3fff;
    let err = c
        .evaluate(prop.0, 0, 0, p.expr(prop.0))
        .expect_err("evaluate() must decline on heap cap");
    assert!(
        matches!(err.into_outcome(), KernelOutcome::Declined(ref msg) if msg.contains("heap capacity"))
    );
}

#[test]
fn hybrid_free_mask_deep_tree_safe_on_1mib_stack() {
    let handle = std::thread::Builder::new()
        .name("free-mask-1mib".to_string())
        .stack_size(1024 * 1024)
        .spawn(|| {
            let mut a = GlobalArena::new();
            let prop = a.intern_expr(ExprInput::Sort(crate::types::LevelId::ZERO));
            let bv70 = a.intern_expr(ExprInput::BVar(70));

            // 1. Right-nested `App` chain with depth = 150 strictly inside
            //    `(FREE_NATIVE_DEPTH, FREE_DEPTH_LIMIT=192)` in EVERY profile (debug=24,
            //    wasm32=48, release=64), forcing a real `free_mask_rec -> free_mask_iter_inner`
            //    exact-mask handoff.
            let mut mid_app = bv70;
            for _ in 0..150 {
                mid_app = a.intern_expr(ExprInput::App {
                    fn_id: prop,
                    arg_id: mid_app,
                });
            }

            // 2. Left-leaning `App` spine combined with cross-boundary `Lam`/`ForallE` binders
            //    straddling `FREE_NATIVE_DEPTH` (depth = 150 < 192), verifying `spine_acc | tail`
            //    and `shift_under_binder` across the exact native->iterative handoff boundary.
            let mut mid_binder = a.intern_expr(ExprInput::BVar(73));
            for step in 0..150 {
                if step == 63 || step == 64 || step == 23 || step == 24 {
                    mid_binder = if step % 2 == 0 {
                        a.intern_expr(ExprInput::Lam {
                            binder_name: NameId::ANONYMOUS,
                            domain_ty: prop,
                            body: mid_binder,
                            binder_info: crate::types::BinderInfo::Default,
                        })
                    } else {
                        a.intern_expr(ExprInput::ForallE {
                            binder_name: NameId::ANONYMOUS,
                            domain_ty: prop,
                            body: mid_binder,
                            binder_info: crate::types::BinderInfo::Default,
                        })
                    };
                } else if step % 7 == 0 {
                    // Left-spine app node carrying an additional free var `BVar(67)` in arg
                    let bv67 = a.intern_expr(ExprInput::BVar(67));
                    mid_binder = a.intern_expr(ExprInput::App {
                        fn_id: mid_binder,
                        arg_id: bv67,
                    });
                } else {
                    mid_binder = a.intern_expr(ExprInput::App {
                        fn_id: prop,
                        arg_id: mid_binder,
                    });
                }
            }

            // 3. Very deep uncached chain (depth = 250 > 192) must hit depth cap conservatively
            //    on 1 MiB stack without relying on cached subtrees from `mid_app`.
            let mut deep = a.intern_expr(ExprInput::BVar(71));
            for _ in 0..250 {
                deep = a.intern_expr(ExprInput::App {
                    fn_id: prop,
                    arg_id: deep,
                });
            }

            let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
            let p = owned.view(&a);
            let ns = SharedNaturals::default();
            let mut c = Check::new(&p, Primitives::new(&p), &ns);
            let mut env = 0;
            for i in 0..75u64 {
                let v = c.v(Val::Small(500 + i));
                env = c.push(env, v);
            }

            // Exact bit-for-bit parity between hybrid `free_mask` and pure `free_mask_iter_inner`
            // across both handoff trees!
            let m_app_hyb = c.free_mask_for_test(mid_app.0);
            let m_app_iter = c.free_mask_iter_for_test(mid_app.0);
            assert_eq!(m_app_hyb, m_app_iter, "mid_app handoff mask mismatch");
            assert_eq!(m_app_hyb, 1u128 << 70);

            let m_bind_hyb = c.free_mask_for_test(mid_binder.0);
            let m_bind_iter = c.free_mask_iter_for_test(mid_binder.0);
            assert_eq!(
                m_bind_hyb, m_bind_iter,
                "mid_binder cross-boundary handoff mask mismatch"
            );
            assert_eq!(m_bind_hyb & (1u128 << 127), 0, "must compute exact mask");

            let s_mid = c.capture(mid_app.0, env).unwrap();
            assert_eq!(c.slot(s_mid.1, 68).unwrap(), 1);
            assert_eq!(c.slot(s_mid.1, 69).unwrap(), c.slot(env, 69).unwrap());
            let s_deep = c.capture(deep.0, env).unwrap();
            assert_eq!(s_deep.1, env);
        })
        .expect("spawn 1 MiB stack thread");
    handle.join().expect("1 MiB stack thread must not overflow");
}

#[cfg(feature = "native-io")]
#[test]
fn contiguous_q2_tail_steal_makes_strict_progress_without_ping_pong_livelock() {
    use crate::types::LevelId;

    let mut a = GlobalArena::new();
    let prop = a.intern_sort(LevelId::ZERO);
    // Create 18 tiny axioms so Q2 partitions have 1-element tails across 4 workers and
    // repeatedly exercise `steal_upper_half()` + immediate local consumption.
    for i in 0..18 {
        let nm = a.intern_name_str(NameId::ANONYMOUS, &format!("ax_tail_{i}"));
        a.push_decl(Decl::Axiom {
            name: nm,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
    }
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 4).unwrap();
    let p = owned.view(&a);
    let ns = SharedNaturals::default();
    for _ in 0..32 {
        let checked = run_program_phases(&p, &Primitives::new(&p), &ns, 4, 0)
            .expect("4-worker Q2 tail steal must terminate without livelock");
        assert_eq!(checked, 18);
    }
}

#[cfg(feature = "native-io")]
#[test]
fn contiguous_q2_backward_steal_monotonicity_prevents_visibility_leak() {
    use crate::types::{DefinitionSafety, LevelId, ReducibilityHints};

    let mut a = GlobalArena::new();
    let prop = a.intern_sort(LevelId::ZERO);
    let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
    let p_const = a.intern_const(p_name, &[]);
    let late_name = a.intern_name_str(NameId::ANONYMOUS, "late_axiom");
    // Interned `Const(late_axiom)` shared by BOTH `early_bad` (decl 1) and `late_ok` (decl 3)!
    let late_const = a.intern_const(late_name, &[]);

    // Decl 0: Axiom P : Prop
    a.push_decl(Decl::Axiom {
        name: p_name,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    // Decl 1: Def early_bad : P := late_axiom  (ILLEGAL forward reference!)
    let early_bad = a.intern_name_str(NameId::ANONYMOUS, "early_bad");
    a.push_decl(Decl::Definition {
        name: early_bad,
        level_params: Box::new([]),
        ty: p_const,
        val: late_const,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Safe,
        all: Box::new([early_bad]),
    });
    // Decl 2: Axiom late_axiom : P
    a.push_decl(Decl::Axiom {
        name: late_name,
        level_params: Box::new([]),
        ty: p_const,
        is_unsafe: false,
    });
    // Decl 3: Def late_ok : P := late_axiom  (VALID; populates Heap.eval & memo.ty for `late_const`)
    let late_ok = a.intern_name_str(NameId::ANONYMOUS, "late_ok");
    a.push_decl(Decl::Definition {
        name: late_ok,
        level_params: Box::new([]),
        ty: p_const,
        val: late_const,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Safe,
        all: Box::new([late_ok]),
    });
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let ns = SharedNaturals::default();
    let mut checker = Check::new(&view, Primitives::new(&view), &ns);

    // Construct a 2-partition Queue 2 plan where worker 1 owns `[2..4)` (`late_axiom`, `late_ok`)
    // and worker 0 owns `[0..2)` (`P`, `early_bad`). Running ONLY worker 1 forces it to check
    // `[2..4)` into its warm Heap first and then steal `[0..2)` backward.
    let plan = DualQueuePlan {
        heavy: Vec::new(),
        light: vec![0, 1, 2, 3],
        partitions: vec![PartitionState::new(0, 2), PartitionState::new(2, 4)],
    };
    let q1_next = AtomicUsize::new(0);
    let earliest_err = AtomicU32::new(u32::MAX);
    let (_, err_opt) = run_dual_queue_worker(
        &mut checker,
        &view.groups,
        &plan,
        1,
        &q1_next,
        &earliest_err,
    );
    let (decl_idx, err) = err_opt
        .expect("backward work-steal must clear warm Heap and reject forward ref `early_bad`");
    assert_eq!(decl_idx, 1);
    assert!(
        matches!(err.into_outcome(), KernelOutcome::Rejected(ref d) if d.code == "UNKNOWN_CONST"),
        "expected UNKNOWN_CONST on forward ref"
    );
}

#[test]
fn verify_wave_durable_atomic_rollback_and_exact_deps_parity() {
    use crate::types::{BinderInfo, DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

    let mut a = GlobalArena::new_uninterned();
    let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_expr(ExprInput::Sort(l1));

    let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
    let n_hp = a.intern_name_str(NameId::ANONYMOUS, "hp");
    let n_t1 = a.intern_name_str(NameId::ANONYMOUS, "t1");
    let n_t2 = a.intern_name_str(NameId::ANONYMOUS, "t2");
    let n_bad = a.intern_name_str(NameId::ANONYMOUS, "bad_def");

    let e_p = a.intern_expr(ExprInput::Const {
        name: n_p,
        levels: &[],
    });
    let e_hp = a.intern_expr(ExprInput::Const {
        name: n_hp,
        levels: &[],
    });
    let e_t1 = a.intern_expr(ExprInput::Const {
        name: n_t1,
        levels: &[],
    });

    // Wave 0: durable `P : Prop`, `hp : P`, and theorem stubs `t1 : P`, `t2 : P`.
    a.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: n_hp,
        level_params: Box::default(),
        ty: e_p,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: n_t1,
        level_params: Box::default(),
        ty: e_p,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: n_t2,
        level_params: Box::default(),
        ty: e_p,
        is_unsafe: false,
    });

    let mut session = V2Session::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    });
    assert!(matches!(
        session.verify_wave_durable(&a, 0),
        KernelOutcome::Accepted
    ));
    assert_eq!(session.verified_decl_len(), 4);

    // Materialize `t1` (depends forward on `t2`? No, `t2` depends on `t1` and `hp`) and capture exact deps.
    let ckpt = a.checkpoint();
    let b0 = a.intern_expr(ExprInput::BVar(0));
    let e_lam_p = a.intern_expr(ExprInput::Lam {
        binder_name: n_p,
        binder_info: BinderInfo::Default,
        domain_ty: e_p,
        body: b0,
    });
    let e_val_t1 = a.intern_expr(ExprInput::App {
        fn_id: e_lam_p,
        arg_id: e_hp,
    });
    let e_val_t2 = a.intern_expr(ExprInput::App {
        fn_id: e_lam_p,
        arg_id: e_t1,
    });

    let stub_t1 = std::mem::replace(
        &mut a.decls[2],
        Decl::Theorem {
            name: n_t1,
            level_params: Box::default(),
            ty: e_p,
            val: e_val_t1,
            all: Box::new([n_t1]),
        },
    );
    let stub_t2 = std::mem::replace(
        &mut a.decls[3],
        Decl::Theorem {
            name: n_t2,
            level_params: Box::default(),
            ty: e_p,
            val: e_val_t2,
            all: Box::new([n_t2]),
        },
    );

    let mut exact_deps = Vec::new();
    assert!(matches!(
        session.verify_wave_theorems_with_extras_and_deps(
            &a,
            0,
            &[2, 3],
            &[],
            Some(&mut exact_deps),
        ),
        KernelOutcome::Accepted
    ));
    exact_deps.sort_by_key(|(slot, _)| *slot);
    assert_eq!(exact_deps.len(), 2);
    let mut d2 = exact_deps[0].1.clone();
    d2.sort_unstable();
    assert_eq!(exact_deps[0].0, 2);
    assert_eq!(d2, vec![0, 1]); // P (0), hp (1)
    let mut d3 = exact_deps[1].1.clone();
    d3.sort_unstable();
    assert_eq!(exact_deps[1].0, 3);
    assert_eq!(d3, vec![0, 2]); // P (0), t1 (2)

    a.decls[2] = stub_t1;
    a.decls[3] = stub_t2;
    a.rollback(ckpt);

    // Wave 1: ill-typed durable definition must fail `verify_wave_durable`, atomically
    // roll back session state to wave 0, mark worker slots dirty, and poison the session.
    let prev_stats = session.stats();
    let prev_decls_len = session.owned.decls.len();
    a.push_decl(Decl::Definition {
        name: n_bad,
        level_params: Box::default(),
        ty: type0,
        val: e_hp, // `hp : P`, NOT `Type 0`!
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_bad]),
    });
    let outcome = session.verify_wave_durable(&a, 4);
    assert!(matches!(outcome, KernelOutcome::Rejected(_)));
    assert_eq!(session.verified_decl_len(), 4);
    assert_eq!(session.owned.decls.len(), prev_decls_len);
    assert_eq!(session.stats().safe_checked, prev_stats.safe_checked);
    assert!(session.worker_slots.iter().all(|s| s.dirty));
    // Subsequent call must observe poisoned session state.
    assert!(matches!(
        session.verify_wave_durable(&a, 4),
        KernelOutcome::Rejected(err) if err.code == "SESSION_FAILED"
    ));
}

#[test]
fn issue389_p0_mixed_verify_wave_and_verify_wave_theorems_detects_cross_wave_cycle() {
    let mut a = GlobalArena::new();
    let prop = a.intern_sort(crate::types::LevelId::ZERO);
    let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
    let n_t0 = a.intern_name_str(NameId::ANONYMOUS, "T0");
    let n_a = a.intern_name_str(NameId::ANONYMOUS, "A");
    let n_t1 = a.intern_name_str(NameId::ANONYMOUS, "T1");
    let n_b = a.intern_name_str(NameId::ANONYMOUS, "B");
    let e_p = a.intern_const(n_p, &[]);
    let e_t0 = a.intern_const(n_t0, &[]);
    let e_a = a.intern_const(n_a, &[]);
    let e_b = a.intern_const(n_b, &[]);

    // Slot 0: P : Prop
    a.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    // Slot 1: T0 : P := A (forward upward edge 1 -> 2)
    a.push_decl(Decl::Theorem {
        name: n_t0,
        level_params: Box::default(),
        ty: e_p,
        val: e_a,
        all: Box::new([n_t0]),
    });
    // Slot 2: A : P (axiom stub, later upgraded to a cyclic theorem)
    a.push_decl(Decl::Axiom {
        name: n_a,
        level_params: Box::default(),
        ty: e_p,
        is_unsafe: false,
    });

    let mut session = V2Session::new(CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        ..CheckConfig::default()
    });

    // Wave 0 via `verify_wave_with_extras` -> calls `record_theorem_vals` (does NOT merge
    // `merged_upward`, leaving `upward_edges = [(1, 2)]`, `merged_upward = []`,
    // `merged_upward_len = 0`).
    assert!(matches!(
        session.verify_wave_with_extras(&a, 0, &[1], &[]),
        KernelOutcome::Accepted
    ));
    // Demote T0 in arena back to Axiom stub as lazy wave Phase-D does.
    a.decls[1] = Decl::Axiom {
        name: n_t0,
        level_params: Box::default(),
        ty: e_p,
        is_unsafe: false,
    };

    // Wave 1 via `verify_wave_durable` + `verify_wave_theorems`:
    // Slot 3: T1 : P (axiom stub -> materialized as Theorem referencing slot 4 `B`),
    // Slot 4: B : P (axiom). Calls `record_precomputed` with upward edge `(3, 4)`.
    // Must NOT drop `(1, 2)` from `merged_upward`!
    a.push_decl(Decl::Axiom {
        name: n_t1,
        level_params: Box::default(),
        ty: e_p,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: n_b,
        level_params: Box::default(),
        ty: e_p,
        is_unsafe: false,
    });
    assert!(matches!(
        session.verify_wave_durable(&a, 3),
        KernelOutcome::Accepted
    ));
    let stub_t1 = std::mem::replace(
        &mut a.decls[3],
        Decl::Theorem {
            name: n_t1,
            level_params: Box::default(),
            ty: e_p,
            val: e_b,
            all: Box::new([n_t1]),
        },
    );
    let mut stale_deps = vec![(999, vec![1, 2])];
    assert!(matches!(
        session.verify_wave_theorems_with_extras_and_deps(&a, 3, &[], &[], Some(&mut stale_deps),),
        KernelOutcome::Accepted
    ));
    assert!(
        stale_deps.is_empty(),
        "empty theorem wave must clear caller's out_exact_deps buffer"
    );
    assert!(matches!(
        session.verify_wave_theorems(&a, 3, &[3]),
        KernelOutcome::Accepted
    ));
    a.decls[3] = stub_t1;

    // Wave 2 via `verify_wave_theorems`: upgrade `A` (slot 2) to `Theorem A : P := T0`
    // closing the cycle `1 (T0) -> 2 (A) -> 1 (T0)`. Must be REJECTED with `CYCLIC_DECL`!
    a.decls[2] = Decl::Theorem {
        name: n_a,
        level_params: Box::default(),
        ty: e_p,
        val: e_t0,
        all: Box::new([n_a]),
    };
    let cyc_outcome = session.verify_wave_theorems(&a, 5, &[2]);
    assert!(
        matches!(cyc_outcome, KernelOutcome::Rejected(ref err) if err.code == "CYCLIC_DECL"),
        "cross-wave cycle after mixed record_theorem_vals + record_precomputed must be rejected, got {cyc_outcome:?}"
    );
}

#[test]
fn issue389_p1_heap_clear_for_wave_reuse_preserves_canonical_sort0() {
    let a = GlobalArena::new();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).expect("empty arena");
    let program = owned.view(&a);
    let prim = Primitives::new(&program);
    let naturals = SharedNaturals::default();
    let mut heap = Heap::new();
    // Force growth beyond wave-reuse shrink thresholds before resetting.
    for i in 0..70_000u32 {
        heap.slots.push(crate::ValEntry {
            val: Val::Sort(i),
            memo: Memo::default(),
        });
    }
    heap.clear_for_wave_reuse();
    let mut checker = Check::with_heap(&program, prim, &naturals, heap, None);
    assert_eq!(checker.h.slots.len(), 3);
    assert_eq!(
        checker.v(Val::Sort(0)),
        1,
        "canonical Val::Sort(0) must map to V=1 after clear_for_wave_reuse"
    );
    assert_eq!(
        checker.v(Val::Sort(1)),
        2,
        "canonical Val::Sort(1) must map to V=2 after clear_for_wave_reuse"
    );
    assert_eq!(checker.h.slots[1].memo.ty, 2);
    assert_eq!(
        checker.h.slots.len(),
        3,
        "v(Val::Sort(0..=1)) must hit pre-interned ids instead of allocating duplicates"
    );
}

#[test]
fn issue390_v2tx_monotonic_add_decl_preserves_cache_and_rollback_invalidates() {
    use crate::types::{BinderInfo, DefinitionSafety, LevelId, ReducibilityHints};

    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(crate::types::LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let b0 = arena.intern_bvar(0);
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");

    let n_a = arena.intern_name_str(NameId::ANONYMOUS, "BaseProp");
    arena.push_decl(Decl::Axiom {
        name: n_a,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    let e_a = arena.intern_const(n_a, &[]);
    // Regular (non-reducible) definition: `def RegDef : Prop := BaseProp`
    let n_reg = arena.intern_name_str(NameId::ANONYMOUS, "RegDef");
    arena.push_decl(Decl::Definition {
        name: n_reg,
        level_params: Box::default(),
        ty: prop,
        val: e_a,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_reg].into(),
    });
    // Abbrev (reducible) definition: `abbrev AbbrDef : Prop := BaseProp`
    let n_abbr = arena.intern_name_str(NameId::ANONYMOUS, "AbbrDef");
    arena.push_decl(Decl::Definition {
        name: n_abbr,
        level_params: Box::default(),
        ty: prop,
        val: e_a,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: vec![n_abbr].into(),
    });
    // Opaque definition: `opaque OpaqueDef : Prop := BaseProp`
    let n_op = arena.intern_name_str(NameId::ANONYMOUS, "OpaqueDef");
    arena.push_decl(Decl::Opaque {
        name: n_op,
        level_params: Box::default(),
        ty: prop,
        val: e_a,
        is_unsafe: false,
        all: vec![n_op].into(),
    });

    let (session_res, _) = V2Session::from_arena(
        &arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        },
    );
    let mut session = session_res.expect("base session");

    let e_reg = arena.intern_const(n_reg, &[]);
    let e_abbr = arena.intern_const(n_abbr, &[]);
    let e_op = arena.intern_const(n_op, &[]);

    // Tx 1: Warm query cache with FVar local context, then monotonic `add_decl`, verify
    // warm heap reuse, FVar non-leakage on Env=0, and TransparencyMode differential parity.
    {
        let mut tx = session.begin_tx(&mut arena);
        let mut lctx = LocalCtx::new();
        let fv = FVarId(1);
        lctx.push_local(fv, n_x, prop).expect("push local");
        let e_fv = tx.arena_mut().intern_fvar(fv);

        // Warm query in `All` mode (also evaluates `FVar` on `Env = 0`).
        let fv_ty = tx.infer_expr(&lctx, e_fv, &[]).expect("infer fvar");
        assert_eq!(fv_ty, prop);
        assert!(tx
            .is_def_eq(&lctx, e_reg, e_a, &[])
            .expect("reg == a in All"));
        assert!(tx
            .is_def_eq(&lctx, e_abbr, e_a, &[])
            .expect("abbr == a in All"));
        assert!(!tx.is_def_eq(&lctx, e_op, e_a, &[]).expect("opaque != a"));
        let vals_before_add = tx
            .query_cache
            .heap
            .as_ref()
            .map(|h| h.slots.len())
            .unwrap_or(0);
        assert!(vals_before_add > 2, "heap should be warm before add_decl");

        // Monotonic `add_decl` in `TransparencyMode::All` must preserve warm `Heap` while
        // NOT leaking `FVar`s from `Env = 0`!
        let n_id_thm = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "IdThm");
        let id_ty = tx
            .arena_mut()
            .intern_forall(n_p, e_a, e_a, BinderInfo::Default);
        let id_val = tx.arena_mut().intern_lam(n_p, e_a, b0, BinderInfo::Default);
        tx.add_decl(Decl::Theorem {
            name: n_id_thm,
            level_params: Box::default(),
            ty: id_ty,
            val: id_val,
            all: vec![n_id_thm].into(),
        })
        .expect("monotonic add_decl succeeds");
        let vals_after_add = tx
            .query_cache
            .heap
            .as_ref()
            .map(|h| h.slots.len())
            .unwrap_or(0);
        assert!(
            vals_after_add >= vals_before_add,
            "monotonic add_decl in All mode must preserve warm Heap: before={vals_before_add}, after={vals_after_add}"
        );

        // Adding an ill-typed decl mentioning `FVar` must still fail cleanly and roll back
        // ONLY that decl while leaving the transaction usable.
        let n_bad_fv = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "BadFv");
        let bad_res = tx.add_decl(Decl::Theorem {
            name: n_bad_fv,
            level_params: Box::default(),
            ty: prop,
            val: e_fv,
            all: vec![n_bad_fv].into(),
        });
        assert!(bad_res.is_err(), "FVar in closed decl must be rejected");

        // Switch to `Reducible` mode: `RegDef` must NOT unfold, `AbbrDef` MUST unfold,
        // AND adding a theorem whose proof relies on `RegDef == BaseProp` must still succeed
        // (declaration checking always uses `TransparencyMode::All`, then clears the heap so
        // `All` reductions never leak back into `Reducible` queries!).
        tx.set_transparency(TransparencyMode::Reducible);
        assert!(
            !tx.is_def_eq(&lctx, e_reg, e_a, &[])
                .expect("reg != a in Reducible"),
            "RegDef must stay opaque in Reducible mode"
        );
        assert!(
            tx.is_def_eq(&lctx, e_abbr, e_a, &[])
                .expect("abbr == a in Reducible"),
            "AbbrDef must unfold in Reducible mode"
        );

        let n_reg_thm = tx
            .arena_mut()
            .intern_name_str(NameId::ANONYMOUS, "RegEqThm");
        let reg_to_a = tx
            .arena_mut()
            .intern_forall(n_x, e_reg, e_a, BinderInfo::Default);
        let lam_reg = tx
            .arena_mut()
            .intern_lam(n_x, e_reg, b0, BinderInfo::Default);
        tx.add_decl(Decl::Theorem {
            name: n_reg_thm,
            level_params: Box::default(),
            ty: reg_to_a,
            val: lam_reg,
            all: vec![n_reg_thm].into(),
        })
        .expect("decl check in Reducible tx still uses All transparency");

        // After `add_decl` in `Reducible` mode, `RegDef` must STILL NOT unfold in queries!
        assert!(
            !tx.is_def_eq(&lctx, e_reg, e_a, &[])
                .expect("reg != a after add_decl in Reducible"),
            "All-mode decl checking must NEVER leak into Reducible query cache"
        );
        assert_eq!(
            tx.whnf(&lctx, e_reg, &[]).expect("whnf reg in Reducible"),
            e_reg
        );
        assert_eq!(
            tx.whnf(&lctx, e_abbr, &[]).expect("whnf abbr in Reducible"),
            e_a
        );

        // Switch back to `All` and commit: warm cache must return to `V2Session`!
        tx.set_transparency(TransparencyMode::All);
        assert_eq!(tx.whnf(&lctx, e_reg, &[]).expect("whnf reg in All"), e_a);
        tx.try_commit().expect("commit tx 1");
    }
    assert!(
        session.tx_cache.is_some(),
        "committed tx must return warm tx_cache to V2Session"
    );

    // Tx 2: Add a new definition `TempDef : Type := Prop`, query it, then ROLLBACK (drop).
    let n_temp = arena.intern_name_str(NameId::ANONYMOUS, "TempDef");
    {
        let mut tx = session.begin_tx(&mut arena);
        tx.add_decl(Decl::Definition {
            name: n_temp,
            level_params: Box::default(),
            ty: type0,
            val: prop,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: vec![n_temp].into(),
        })
        .expect("add TempDef");
        let e_t = tx.arena_mut().intern_const(n_temp, &[]);
        assert_eq!(
            tx.whnf(&LocalCtx::new(), e_t, &[]).expect("whnf TempDef"),
            prop
        );
        tx.rollback();
    }
    // After rollback, `TempDef` must no longer exist in `session` or `arena`!
    let n_temp_again = arena.intern_name_str(NameId::ANONYMOUS, "TempDef");
    let e_temp = arena.intern_const(n_temp_again, &[]);
    {
        let mut tx = session.begin_tx(&mut arena);
        assert!(
            tx.infer_expr(&LocalCtx::new(), e_temp, &[]).is_err(),
            "rolled-back TempDef must not remain visible in next tx"
        );
        // Existing committed `RegEqThm` MUST still be visible and match fresh cold check.
        let n_reg_thm = tx
            .arena()
            .lookup_name_path(&["RegEqThm"])
            .expect("committed RegEqThm");
        let e_reg_thm = tx.arena_mut().intern_const(n_reg_thm, &[]);
        assert!(
            tx.infer_expr(&LocalCtx::new(), e_reg_thm, &[]).is_ok(),
            "committed RegEqThm must remain typeable"
        );
        tx.try_commit().expect("commit tx 2");
    }
}

#[test]
fn issue390_p0_well_known_rollback_prevents_name_aliasing_and_trust_compiler_bypass() {
    use crate::types::{
        BinderInfo, DefinitionSafety, LevelId, LevelNode, RecursorRule, ReducibilityHints,
    };
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let u_name = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let l_u = arena.intern_level(LevelNode::Param(u_name));
    let sort_u = arena.intern_sort(l_u);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);
    let b3 = arena.intern_bvar(3);

    // Minimal canonical Nat + Eq base (intentionally WITHOUT `Nat.add` or `Lean.trustCompiler`).
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = arena.intern_name_str(n_nat, "zero");
    let n_succ = arena.intern_name_str(n_nat, "succ");
    let n_nat_rec = arena.intern_name_str(n_nat, "rec");
    let e_nat = arena.intern_const(n_nat, &[]);
    let e_zero = arena.intern_const(n_zero, &[]);
    let e_succ = arena.intern_const(n_succ, &[]);
    let nat_to_nat = arena.intern_forall(NameId::ANONYMOUS, e_nat, e_nat, BinderInfo::Default);
    let mot_ty = arena.intern_forall(NameId::ANONYMOUS, e_nat, sort_u, BinderInfo::Default);
    // Nat.rec.{u} : (motive : Nat -> Sort u) -> motive 0 -> ((n : Nat) -> motive n -> motive (succ n)) -> (t : Nat) -> motive t
    let m_zero = arena.intern_app(b0, e_zero);
    let m_b0 = arena.intern_app(b2, b0);
    let succ_b1 = arena.intern_app(e_succ, b1);
    let m_succ_b1 = arena.intern_app(b3, succ_b1);
    let step_body = arena.intern_forall(NameId::ANONYMOUS, m_b0, m_succ_b1, BinderInfo::Default);
    let step_ty = arena.intern_forall(NameId::ANONYMOUS, e_nat, step_body, BinderInfo::Default);
    let m_t = arena.intern_app(b3, b0);
    let t_ty = arena.intern_forall(NameId::ANONYMOUS, e_nat, m_t, BinderInfo::Default);
    let rec_ty_2 = arena.intern_forall(NameId::ANONYMOUS, step_ty, t_ty, BinderInfo::Default);
    let rec_ty_1 = arena.intern_forall(NameId::ANONYMOUS, m_zero, rec_ty_2, BinderInfo::Default);
    let rec_ty = arena.intern_forall(NameId::ANONYMOUS, mot_ty, rec_ty_1, BinderInfo::Default);
    let rz_2 = arena.intern_lam(NameId::ANONYMOUS, step_ty, b1, BinderInfo::Default);
    let rz_1 = arena.intern_lam(NameId::ANONYMOUS, m_zero, rz_2, BinderInfo::Default);
    let rule_zero_rhs = arena.intern_lam(NameId::ANONYMOUS, mot_ty, rz_1, BinderInfo::Default);
    // rule_succ_rhs: fun motive z s n => s n (Nat.rec.{u} motive z s n)
    let e_nat_rec_u = arena.intern_const(n_nat_rec, &[l_u]);
    let r1 = arena.intern_app(e_nat_rec_u, b3);
    let r2 = arena.intern_app(r1, b2);
    let r3 = arena.intern_app(r2, b1);
    let rec_app = arena.intern_app(r3, b0);
    let s_n = arena.intern_app(b1, b0);
    let s_n_rec = arena.intern_app(s_n, rec_app);
    let rs_3 = arena.intern_lam(NameId::ANONYMOUS, e_nat, s_n_rec, BinderInfo::Default);
    let rs_2 = arena.intern_lam(NameId::ANONYMOUS, step_ty, rs_3, BinderInfo::Default);
    let rs_1 = arena.intern_lam(NameId::ANONYMOUS, m_zero, rs_2, BinderInfo::Default);
    let rule_succ_rhs = arena.intern_lam(NameId::ANONYMOUS, mot_ty, rs_1, BinderInfo::Default);
    arena.push_inductive_block(
        vec![InductiveInfo {
            name: n_nat,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_nat]),
            ctors: Box::new([n_zero, n_succ]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: n_zero,
                level_params: Box::default(),
                ty: e_nat,
                indep_ind: n_nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: n_succ,
                level_params: Box::default(),
                ty: nat_to_nat,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: n_nat_rec,
            level_params: Box::new([u_name]),
            ty: rec_ty,
            all: Box::new([n_nat]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: n_zero,
                    nfields: 0,
                    rhs: rule_zero_rhs,
                },
                RecursorRule {
                    ctor: n_succ,
                    nfields: 1,
                    rhs: rule_succ_rhs,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    let (session, _) = V2Session::from_arena(
        &arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        },
    );
    let mut session = session.expect("canonical Nat base accepted");
    let base_ckpt = arena.checkpoint();

    // Step 1 (batch request): intern `"Nat.add"` ONLY as an ephemeral name (not a decl) so
    // `refresh_well_known` caches `nat_add = Some(NameId(N))`, then roll back!
    let n_nat_add_ephem = arena.intern_name_str(n_nat, "add");
    let n_ok = arena.intern_name_str(NameId::ANONYMOUS, "OkThm");
    // `∀ (P : Prop), P → P` lives in `Prop` (impredicative!), with `"Nat.add"` as binder name.
    let p_imp_p = arena.intern_forall(n_nat_add_ephem, b0, b1, BinderInfo::Default);
    let thm_ty = arena.intern_forall(n_nat_add_ephem, prop, p_imp_p, BinderInfo::Default);
    let lam_inner = arena.intern_lam(n_nat_add_ephem, b0, b0, BinderInfo::Default);
    let id_prop = arena.intern_lam(n_nat_add_ephem, prop, lam_inner, BinderInfo::Default);
    let ok_thm = Decl::Theorem {
        name: n_ok,
        level_params: Box::default(),
        ty: thm_ty,
        val: id_prop,
        all: Box::new([n_ok]),
    };
    let outs = session.check_batch_theorems_parallel(&arena, &[ok_thm], 1);
    assert!(
        matches!(outs.as_slice(), [KernelOutcome::Accepted]),
        "expected Accepted, got {outs:?}"
    );
    arena.rollback(base_ckpt);

    // Step 2 (subsequent tx): intern `"Evil"` occupying the EXACT SAME `NameId(N)` as
    // ephemeral `"Nat.add"`, define `def Evil (_ _ : Nat) : Nat := 0`, and check whether
    // `Evil 1 1` is falsely reduced via `NatOp::Add` to `2`!
    let n_evil = arena.intern_name_str(NameId::ANONYMOUS, "Evil");
    assert_eq!(
        n_evil, n_nat_add_ephem,
        "rolled-back slot must be reused by Evil to exercise NameId aliasing"
    );
    let nat_bin_inner = arena.intern_forall(NameId::ANONYMOUS, e_nat, e_nat, BinderInfo::Default);
    let nat_bin_ty =
        arena.intern_forall(NameId::ANONYMOUS, e_nat, nat_bin_inner, BinderInfo::Default);
    let evil_inner = arena.intern_lam(NameId::ANONYMOUS, e_nat, e_zero, BinderInfo::Default);
    let evil_val = arena.intern_lam(NameId::ANONYMOUS, e_nat, evil_inner, BinderInfo::Default);
    {
        let mut tx = session.begin_tx(&mut arena);
        tx.add_decl(Decl::Definition {
            name: n_evil,
            level_params: Box::default(),
            ty: nat_bin_ty,
            val: evil_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_evil]),
        })
        .expect("Evil definition is well-typed");
        let e_evil = tx.arena_mut().intern_const(n_evil, &[]);
        let lit1 = tx.arena_mut().intern_nat_u64(1);
        let lit2 = tx.arena_mut().intern_nat_u64(2);
        let evil_1_1 = tx.arena_mut().intern_app(e_evil, lit1);
        let evil_1_1 = tx.arena_mut().intern_app(evil_1_1, lit1);
        assert!(
            !tx.is_def_eq(&LocalCtx::new(), evil_1_1, lit2, &[])
                .expect("is_def_eq"),
            "Evil 1 1 must NEVER alias Nat.add and reduce to 2 after rollback!"
        );
        assert!(
            tx.is_def_eq(&LocalCtx::new(), evil_1_1, e_zero, &[])
                .expect("is_def_eq zero"),
            "Evil 1 1 must reduce by its actual definition to 0"
        );
        tx.rollback();
    }

    // Step 3 (compiler axiom bypass test): intern `Lean.trustCompiler` in a rolled-back
    // transaction, then declare `axiom Lean.trustCompiler : Prop` at a shifted NameId and
    // verify StrictArena STILL declines it!
    {
        let mut tx = session.begin_tx(&mut arena);
        let n_lean = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "Lean");
        let _n_tc = tx.arena_mut().intern_name_str(n_lean, "trustCompiler");
        let _ = tx.infer_expr(&LocalCtx::new(), prop, &[]).expect("query");
        tx.rollback();
    }
    {
        let mut tx = session.begin_tx(&mut arena);
        let _pad1 = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "Pad1");
        let _pad2 = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "Pad2");
        let n_lean = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "Lean");
        let n_tc = tx.arena_mut().intern_name_str(n_lean, "trustCompiler");
        let err = tx
            .add_decl(Decl::Axiom {
                name: n_tc,
                level_params: Box::default(),
                ty: prop,
                is_unsafe: false,
            })
            .expect_err("Lean.trustCompiler must still be declined after prior rollback");
        assert_eq!(err.code, "DECLINED");
        tx.rollback();
    }
}

#[test]
fn issue390_p0_tx_add_decl_heap_maybe_clear_invalidates_cached_local_ctx() {
    use crate::types::{BinderInfo, LevelId};
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let e_p = arena.intern_const(n_p, &[]);
    arena.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    let (session, _) = V2Session::from_arena(&arena, CheckConfig::default());
    let mut session = session.expect("base ok");
    let mut tx = session.begin_tx(&mut arena);

    let mut lctx = LocalCtx::new();
    let fv = FVarId(1);
    lctx.push_local(fv, n_p, e_p).expect("push local");
    let e_fv = tx.arena_mut().intern_fvar(fv);

    // Prime `query_cache.local_ctx` with universe parameter `u` (so `root_env == Env(1)`).
    assert_eq!(
        tx.infer_expr(&lctx, e_fv, &[n_u]).expect("primed infer"),
        e_p
    );
    assert!(tx.query_cache.local_ctx.is_some());

    // Prime `query_cache.heap` right below `verify_appended_tx_slice`'s pre-check threshold
    // (`val.len() <= 262_144`), then type-check a shallow balanced theorem allocating ~102k
    // distinct `Val`s so `check_group` crosses `Heap::maybe_clear()`'s `350_000` trigger.
    let n_f2 = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "f2");
    let p_to_p = tx
        .arena_mut()
        .intern_forall(NameId::ANONYMOUS, e_p, e_p, BinderInfo::Default);
    let p_to_p_to_p =
        tx.arena_mut()
            .intern_forall(NameId::ANONYMOUS, e_p, p_to_p, BinderInfo::Default);
    tx.add_decl(Decl::Axiom {
        name: n_f2,
        level_params: Box::default(),
        ty: p_to_p_to_p,
        is_unsafe: false,
    })
    .expect("add f2");
    let mut leaves = Vec::with_capacity(320);
    for i in 0..320u32 {
        let ni = tx
            .arena_mut()
            .intern_name_str(NameId::ANONYMOUS, &format!("h{i}"));
        tx.add_decl(Decl::Axiom {
            name: ni,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        })
        .expect("add hi");
        leaves.push(tx.arena_mut().intern_const(ni, &[]));
    }
    // Re-prime `local_ctx` after adding `f2` and `h0..h319`.
    assert_eq!(
        tx.infer_expr(&lctx, e_fv, &[n_u]).expect("re-prime infer"),
        e_p
    );
    // Pre-fill `heap.val` to 260_000 (< 262_144 pre-check cap) with `val_limit = 350_000` and
    // build a shallow (depth <= 18) balanced tree over 102,400 distinct `f2 h_i h_j` pairs so
    // `check_group` crosses `val_limit` and fires `Heap::maybe_clear()` within depth limits.
    let h = tx.query_cache.heap.as_mut().expect("warm heap");
    h.val_limit = 350_000;
    let target_pre = 260_000usize;
    if h.slots.len() < target_pre {
        let start = h.slots.len();
        h.slots.resize(
            target_pre,
            crate::ValEntry {
                val: Val::Sort(0),
                memo: Memo::default(),
            },
        );
        h.uf_parent.extend((start as u32)..(target_pre as u32));
    }
    let clears_before = h.clear_count;
    let e_f2 = tx.arena_mut().intern_const(n_f2, &[]);
    let mut layer: Vec<ExprId> = Vec::with_capacity(320 * 320);
    for &a in &leaves {
        let fa = tx.arena_mut().intern_app(e_f2, a);
        for &b in &leaves {
            layer.push(tx.arena_mut().intern_app(fa, b));
        }
    }
    while layer.len() > 1 {
        let mut next = Vec::with_capacity(layer.len().div_ceil(2));
        let mut it = layer.into_iter();
        while let Some(a) = it.next() {
            if let Some(b) = it.next() {
                let fa = tx.arena_mut().intern_app(e_f2, a);
                next.push(tx.arena_mut().intern_app(fa, b));
            } else {
                next.push(a);
            }
        }
        layer = next;
    }
    let proof = layer[0];
    let n_heavy = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "Heavy");
    tx.add_decl(Decl::Theorem {
        name: n_heavy,
        level_params: Box::default(),
        ty: e_p,
        val: proof,
        all: Box::new([n_heavy]),
    })
    .expect("heavy theorem accepted");
    assert!(
        tx.query_cache.heap.as_ref().unwrap().clear_count > clears_before,
        "heavy add_decl must have triggered Heap::maybe_clear() inside check_group"
    );
    assert!(
        tx.query_cache.local_ctx.is_none(),
        "CachedLocalCtx must be invalidated when check_group triggers Heap::maybe_clear()"
    );
    // Subsequent query with the same `lctx` and `level_params = &[n_u]` must NOT panic OOB
    // or confuse FVar types!
    assert_eq!(
        tx.infer_expr(&lctx, e_fv, &[n_u])
            .expect("post-clear infer must succeed cleanly"),
        e_p
    );
    tx.rollback();
}

#[test]
fn issue390_p1_heap_clear_for_reuse_preserves_canonical_sort0() {
    let a = GlobalArena::new();
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).expect("empty arena");
    let program = owned.view(&a);
    let prim = Primitives::new(&program);
    let naturals = SharedNaturals::default();
    let mut heap = Heap::new();
    for i in 0..70_000u32 {
        heap.slots.push(crate::ValEntry {
            val: Val::Sort(i),
            memo: Memo::default(),
        });
    }
    let prev_clears = heap.clear_count;
    heap.clear_for_reuse();
    assert_eq!(heap.clear_count, prev_clears + 1);
    let mut checker = Check::with_heap(&program, prim, &naturals, heap, None);
    assert_eq!(checker.h.slots.len(), 3);
    assert_eq!(
        checker.v(Val::Sort(0)),
        1,
        "canonical Val::Sort(0) must remain V=1 after clear_for_reuse"
    );
    assert_eq!(
        checker.v(Val::Sort(1)),
        2,
        "canonical Val::Sort(1) must remain V=2 after clear_for_reuse"
    );
    assert_eq!(checker.h.slots[1].memo.ty, 2);
    assert_eq!(checker.h.slots.len(), 3);
}

#[test]
fn issue408_heap_for_workers_tiers_and_zero_mid_cycle_grow_invariants() {
    let h1 = Heap::for_workers(1);
    let h4 = Heap::for_workers(4);
    let h8 = Heap::for_workers(8);
    let h16 = Heap::for_workers(16);
    let hdef = Heap::new();

    for h in [&h1, &h4, &h8, &h16, &hdef] {
        assert!(h.table_cap.is_power_of_two());
        assert!(
            h.val_limit * 4 < h.table_cap * 3,
            "val_limit {} must stay strictly below 75% of table_cap {}",
            h.val_limit,
            h.table_cap
        );
        assert!(
            h.env_limit * 4 < h.table_cap * 3,
            "env_limit {} must stay strictly below 75% of table_cap {}",
            h.env_limit,
            h.table_cap
        );
    }
    assert_eq!(hdef.val_limit, DEFAULT_HEAP_VAL_LIMIT);
    assert_eq!(hdef.env_limit, DEFAULT_HEAP_ENV_LIMIT);
    assert_eq!(h16.val_limit, DEFAULT_HEAP_VAL_LIMIT);
    assert_eq!(h8.val_limit, WIDE_PARALLEL_HEAP_VAL_LIMIT);
    assert_eq!(h4.val_limit, MODERATE_PARALLEL_HEAP_VAL_LIMIT);
    assert_eq!(h1.val_limit, SINGLE_THREAD_HEAP_VAL_LIMIT);
}

#[test]
fn issue390_r2_p0_tx_add_decl_invalid_char_of_nat_invalidates_cached_string_memo() {
    use crate::types::{
        BinderInfo, ConstructorInfo, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
        RecursorInfo, RecursorRule, ReducibilityHints,
    };

    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let l_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lvl_u = arena.intern_level(LevelNode::Param(l_u));
    let lvl_u_succ = arena.intern_level(LevelNode::Succ(lvl_u));
    let sort_u = arena.intern_sort(lvl_u);
    let sort_u_succ = arena.intern_sort(lvl_u_succ);

    // Minimal canonical `Nat`, `Char`, `List`, and `String` (with `String.mk : List Char -> String`)
    // WITHOUT declaring `Char.ofNat`.
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_char = arena.intern_name_str(NameId::ANONYMOUS, "Char");
    let n_list = arena.intern_name_str(NameId::ANONYMOUS, "List");
    let n_str = arena.intern_name_str(NameId::ANONYMOUS, "String");
    let n_str_mk = arena.intern_name_str(n_str, "mk");
    let n_str_rec = arena.intern_name_str(n_str, "rec");
    arena.push_decl(Decl::Axiom {
        name: n_nat,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_char,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    let list_ty = arena.intern_forall(
        NameId::ANONYMOUS,
        sort_u_succ,
        sort_u_succ,
        BinderInfo::Default,
    );
    arena.push_decl(Decl::Axiom {
        name: n_list,
        level_params: Box::new([l_u]),
        ty: list_ty,
        is_unsafe: false,
    });
    let e_char = arena.intern_const(n_char, &[]);
    let e_list_char = {
        let l_c = arena.intern_const(n_list, &[LevelId::ZERO]);
        arena.intern_app(l_c, e_char)
    };
    let e_str = arena.intern_const(n_str, &[]);
    let mk_ty = arena.intern_forall(NameId::ANONYMOUS, e_list_char, e_str, BinderInfo::Default);
    // String.rec.{u} : {motive : String -> Sort u} ->
    //   ((data : List Char) -> motive (String.mk data)) -> (t : String) -> motive t
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let motive_ty = arena.intern_forall(NameId::ANONYMOUS, e_str, sort_u, BinderInfo::Default);
    let e_str_mk = arena.intern_const(n_str_mk, &[]);
    let mk_b0 = arena.intern_app(e_str_mk, b0);
    let motive_mk_b0 = arena.intern_app(b1, mk_b0);
    let minor_ty = arena.intern_forall(
        NameId::ANONYMOUS,
        e_list_char,
        motive_mk_b0,
        BinderInfo::Default,
    );
    let b2 = arena.intern_bvar(2);
    let motive_t = arena.intern_app(b2, b0);
    let step_t = arena.intern_forall(NameId::ANONYMOUS, e_str, motive_t, BinderInfo::Default);
    let step_minor = arena.intern_forall(NameId::ANONYMOUS, minor_ty, step_t, BinderInfo::Default);
    let rec_ty = arena.intern_forall(
        NameId::ANONYMOUS,
        motive_ty,
        step_minor,
        BinderInfo::Implicit,
    );
    let rhs_body = arena.intern_app(b1, b0);
    let rhs_l1 = arena.intern_lam(
        NameId::ANONYMOUS,
        e_list_char,
        rhs_body,
        BinderInfo::Default,
    );
    let rhs_l2 = arena.intern_lam(NameId::ANONYMOUS, minor_ty, rhs_l1, BinderInfo::Default);
    let rec_rhs = arena.intern_lam(NameId::ANONYMOUS, motive_ty, rhs_l2, BinderInfo::Implicit);
    let _ = sort_u_succ;

    let block_start = arena.decls.len() as u32;
    arena.push_decl(Decl::Inductive(InductiveInfo {
        name: n_str,
        level_params: Box::default(),
        ty: type0,
        num_params: 0,
        num_indices: 0,
        all: Box::new([n_str]),
        ctors: Box::new([n_str_mk]),
        is_rec: false,
        is_unsafe: false,
        is_reflexive: false,
        num_nested: 0,
    }));
    arena.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_str_mk,
        level_params: Box::default(),
        ty: mk_ty,
        indep_ind: n_str,
        cidx: 0,
        num_params: 0,
        num_fields: 1,
        is_unsafe: false,
    }));
    arena.push_decl(Decl::Recursor(RecursorInfo {
        name: n_str_rec,
        level_params: Box::new([l_u]),
        ty: rec_ty,
        all: Box::new([n_str]),
        num_params: 0,
        num_indices: 0,
        num_motives: 1,
        num_minors: 1,
        rules: Box::new([RecursorRule {
            ctor: n_str_mk,
            nfields: 1,
            rhs: rec_rhs,
        }]),
        k: false,
        is_unsafe: false,
    }));
    arena.inductive_blocks.push(InductiveBlockSpan {
        types_start: block_start,
        types_end: block_start + 1,
        ctors_start: block_start + 1,
        ctors_end: block_start + 2,
        recs_start: block_start + 2,
        recs_end: block_start + 3,
    });

    let (sess_res, _) = V2Session::from_arena(
        &arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        },
    );
    let mut sess = sess_res.expect("base String env accepted");

    let mut tx = sess.begin_tx(&mut arena);
    let lit_str = tx.arena_mut().intern_expr(ExprInput::LitStr("hello"));
    // 1. Before `Char.ofNat` exists, `infer_expr("hello")` succeeds and caches `memo[v_str].ty`.
    assert_eq!(
        tx.infer_expr(&LocalCtx::new(), lit_str, &[])
            .expect("LitStr valid before invalid Char.ofNat"),
        e_str
    );
    // 2. Declare an ill-typed `axiom Char.ofNat : Prop` via `tx.add_decl`.
    let n_char_of_nat = tx.arena_mut().intern_name_str(n_char, "ofNat");
    tx.add_decl(Decl::Axiom {
        name: n_char_of_nat,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    })
    .expect("ill-typed Char.ofNat axiom itself is a valid Prop axiom");
    // 3. Subsequent `BadStr := "hello"` AND `infer_expr("hello")` MUST NOT hit stale
    //    `memo[v_str].ty` and MUST reject with `INVALID_STRING`!
    let n_bad_str = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "BadStr");
    let bad_err = tx
        .add_decl(Decl::Definition {
            name: n_bad_str,
            level_params: Box::default(),
            ty: e_str,
            val: lit_str,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([n_bad_str]),
        })
        .expect_err("BadStr must be rejected after invalid Char.ofNat");
    assert_eq!(bad_err.code, "INVALID_STRING");
    let infer_err = tx
        .infer_expr(&LocalCtx::new(), lit_str, &[])
        .expect_err("infer_expr(LitStr) must also reject after invalid Char.ofNat");
    assert_eq!(infer_err.code, "INVALID_STRING");
    tx.rollback();
}

#[test]
fn issue390_r2_p1_tx_add_decl_clears_stale_eq_cache_for_new_def() {
    use crate::types::{BinderInfo, DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let l_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lvl_u = arena.intern_level(LevelNode::Param(l_u));
    let sort_u = arena.intern_sort(lvl_u);
    let b0 = arena.intern_bvar(0);
    let b1 = arena.intern_bvar(1);
    let b2 = arena.intern_bvar(2);

    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_eq = arena.intern_name_str(NameId::ANONYMOUS, "Eq");
    let n_eq_refl = arena.intern_name_str(n_eq, "refl");
    arena.push_decl(Decl::Axiom {
        name: n_nat,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    let eq_ty = {
        let p2 = arena.intern_forall(NameId::ANONYMOUS, b1, prop, BinderInfo::Default);
        let p1 = arena.intern_forall(NameId::ANONYMOUS, b0, p2, BinderInfo::Default);
        arena.intern_forall(NameId::ANONYMOUS, sort_u, p1, BinderInfo::Implicit)
    };
    arena.push_decl(Decl::Axiom {
        name: n_eq,
        level_params: Box::new([l_u]),
        ty: eq_ty,
        is_unsafe: false,
    });
    let refl_ty = {
        let eq_u = arena.intern_const(n_eq, &[lvl_u]);
        let a1 = arena.intern_app(eq_u, b1);
        let a2 = arena.intern_app(a1, b0);
        let a3 = arena.intern_app(a2, b0);
        let p1 = arena.intern_forall(NameId::ANONYMOUS, b0, a3, BinderInfo::Default);
        arena.intern_forall(NameId::ANONYMOUS, sort_u, p1, BinderInfo::Implicit)
    };
    let _ = b2;
    arena.push_decl(Decl::Axiom {
        name: n_eq_refl,
        level_params: Box::new([l_u]),
        ty: refl_ty,
        is_unsafe: false,
    });
    // Two distinct base axioms `AxA`, `AxB` to populate `heap.equal` before `add_decl`,
    // plus `Foo` name interned ahead of declaration.
    let n_axa = arena.intern_name_str(NameId::ANONYMOUS, "AxA");
    let n_axb = arena.intern_name_str(NameId::ANONYMOUS, "AxB");
    let e_nat = arena.intern_const(n_nat, &[]);
    arena.push_decl(Decl::Axiom {
        name: n_axa,
        level_params: Box::default(),
        ty: e_nat,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_axb,
        level_params: Box::default(),
        ty: e_nat,
        is_unsafe: false,
    });
    let e_axa = arena.intern_const(n_axa, &[]);
    let e_axb = arena.intern_const(n_axb, &[]);
    let n_foo = arena.intern_name_str(NameId::ANONYMOUS, "Foo");
    let e_foo = arena.intern_const(n_foo, &[]);

    let (sess_res, _) = V2Session::from_arena(
        &arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        },
    );
    let mut sess = sess_res.expect("base Nat+Eq accepted");

    let mut tx = sess.begin_tx(&mut arena);
    // 1. Populate `EqCache` with `(v_axa, v_axb) -> false` (and verify the entry is cached).
    assert!(
        !tx.is_def_eq(&LocalCtx::new(), e_axa, e_axb, &[])
            .expect("is_def_eq(AxA, AxB) succeeds with false"),
        "distinct axioms AxA and AxB must not be def-eq"
    );
    let (v_axa, v_axb) = {
        let h = tx.query_cache.heap.as_ref().expect("warm heap");
        let va = h
            .slots
            .iter()
            .position(|e| matches!(e.val, Val::Const(n, 0) if n == n_axa.0))
            .expect("AxA interned in heap") as V;
        let vb = h
            .slots
            .iter()
            .position(|e| matches!(e.val, Val::Const(n, 0) if n == n_axb.0))
            .expect("AxB interned in heap") as V;
        assert_eq!(
            h.equal.get(va, vb),
            Some(false),
            "EqCache must hold (AxA, AxB) -> false before add_decl"
        );
        (va, vb)
    };
    // 2. Declare unrelated `def Foo : Nat := AxA` on the warm-heap fast path.
    tx.add_decl(Decl::Definition {
        name: n_foo,
        level_params: Box::default(),
        ty: e_nat,
        val: e_axa,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_foo]),
    })
    .expect("def Foo : Nat := AxA accepted");
    assert_eq!(
        tx.query_cache
            .heap
            .as_ref()
            .expect("warm heap")
            .equal
            .get(v_axa, v_axb),
        None,
        "verify_appended_tx_slice must clear EqCache in O(1) across add_decl"
    );
    // 3. `is_def_eq(Foo, AxA)` returns `Ok(true)` and `FooEqAxA` is accepted!
    assert!(
        tx.is_def_eq(&LocalCtx::new(), e_foo, e_axa, &[])
            .expect("post-def is_def_eq succeeds"),
        "Foo ≡ AxA must hold after add_decl"
    );
    let eq_nat_foo_zero = {
        let eq0 = tx.arena_mut().intern_const(n_eq, &[l1]);
        let a1 = tx.arena_mut().intern_app(eq0, e_nat);
        let a2 = tx.arena_mut().intern_app(a1, e_foo);
        tx.arena_mut().intern_app(a2, e_axa)
    };
    let refl_nat_zero = {
        let r0 = tx.arena_mut().intern_const(n_eq_refl, &[l1]);
        let a1 = tx.arena_mut().intern_app(r0, e_nat);
        tx.arena_mut().intern_app(a1, e_axa)
    };
    let n_thm = tx
        .arena_mut()
        .intern_name_str(NameId::ANONYMOUS, "FooEqZero");
    tx.add_decl(Decl::Theorem {
        name: n_thm,
        level_params: Box::default(),
        ty: eq_nat_foo_zero,
        val: refl_nat_zero,
        all: Box::new([n_thm]),
    })
    .expect("FooEqZero theorem must be accepted without stale EqCache TYPE_MISMATCH");
    tx.rollback();
}

#[test]
fn issue390_r2_p1_tx_query_rejects_oob_level_param_after_external_arena_rollback() {
    use crate::types::LevelId;

    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    arena.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    let (sess_res, _) = V2Session::from_arena(
        &arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        },
    );
    let mut sess = sess_res.expect("base session");
    let base_ckpt = arena.checkpoint();

    // tx1 interns `u` at `NameId(N)`, caches `local_ctx.params_list`, and commits.
    let n_u = {
        let mut tx1 = sess.begin_tx(&mut arena);
        let u = tx1.arena_mut().intern_name_str(NameId::ANONYMOUS, "u");
        tx1.infer_expr(&LocalCtx::new(), prop, &[u])
            .expect("tx1 infer with valid level param");
        tx1.try_commit().expect("tx1 commit");
        u
    };

    // External caller rolls back `arena` to `base_ckpt` (truncating `names.len()` back below
    // `n_u` and bumping `mutation_epoch` while leaving `decls` unchanged).
    arena.rollback(base_ckpt);
    assert!((n_u.0 as usize) >= arena.names.len());

    // tx2 MUST invalidate stale `local_ctx` BEFORE reading `params_list` and reject `n_u`!
    let mut tx2 = sess.begin_tx(&mut arena);
    let err = tx2
        .infer_expr(&LocalCtx::new(), prop, &[n_u])
        .expect_err("OOB level param after external arena rollback must be rejected");
    assert_eq!(err.code, "INVALID_LEVEL_PARAM");
    tx2.rollback();
}

#[test]
fn pr442_tx_warm_heap_reuse_clears_unit_like_cache() {
    use crate::types::{
        ind_flags, BinderInfo, ConstructorInfo, DefinitionSafety, InductiveInfo, LevelId,
        LevelNode, RecursorInfo, RecursorRule, ReducibilityHints,
    };

    let mut arena = GlobalArena::new();
    arena.format_version = Some(Box::from("3.2.0"));
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_sort(l1);
    let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
    let lvl_u = arena.intern_level(LevelNode::Param(n_u));
    let sort_u = arena.intern_sort(lvl_u);
    let b0 = arena.intern_bvar(0);
    let b2 = arena.intern_bvar(2);

    let n_unit = arena.intern_name_str(NameId::ANONYMOUS, "Unit");
    let n_unit_mk = arena.intern_name_str(n_unit, "mk");
    let n_unit_rec = arena.intern_name_str(n_unit, "rec");
    let e_unit = arena.intern_const(n_unit, &[]);
    let e_unit_mk = arena.intern_const(n_unit_mk, &[]);
    let mot_ty = arena.intern_forall(NameId::ANONYMOUS, e_unit, sort_u, BinderInfo::Default);
    let min_ty = arena.intern_app(b0, e_unit_mk);
    let ret = arena.intern_app(b2, b0);
    let r2 = arena.intern_forall(NameId::ANONYMOUS, e_unit, ret, BinderInfo::Default);
    let r1 = arena.intern_forall(NameId::ANONYMOUS, min_ty, r2, BinderInfo::Default);
    let rec_ty = arena.intern_forall(NameId::ANONYMOUS, mot_ty, r1, BinderInfo::Default);
    let rhs1 = arena.intern_lam(NameId::ANONYMOUS, min_ty, b0, BinderInfo::Default);
    let rhs = arena.intern_lam(NameId::ANONYMOUS, mot_ty, rhs1, BinderInfo::Default);
    arena.set_ind_v320_flags(
        n_unit,
        ind_flags::HAS_EXPLICIT_V320
            | ind_flags::HAS_PROJECTIONS
            | ind_flags::HAS_ETA
            | ind_flags::HAS_LARGE_ELIM,
    );
    arena.push_inductive_block(
        vec![InductiveInfo {
            name: n_unit,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_unit]),
            ctors: Box::new([n_unit_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_unit_mk,
            level_params: Box::default(),
            ty: e_unit,
            indep_ind: n_unit,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_unit_rec,
            level_params: Box::new([n_u]),
            ty: rec_ty,
            all: Box::new([n_unit]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_unit_mk,
                nfields: 0,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    let n_tag = arena.intern_name_str(NameId::ANONYMOUS, "Tag");
    let n_t1 = arena.intern_name_str(NameId::ANONYMOUS, "t1");
    let n_t2 = arena.intern_name_str(NameId::ANONYMOUS, "t2");
    let e_tag = arena.intern_const(n_tag, &[]);
    let e_t1 = arena.intern_const(n_t1, &[]);
    let e_t2 = arena.intern_const(n_t2, &[]);
    arena.push_decl(Decl::Axiom {
        name: n_tag,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_t1,
        level_params: Box::default(),
        ty: e_tag,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_t2,
        level_params: Box::default(),
        ty: e_tag,
        is_unsafe: false,
    });

    let (sess_res, _) = V2Session::from_arena(
        &arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        },
    );
    let mut sess = sess_res.expect("3.2.0 base session accepted");
    let mut tx = sess.begin_tx(&mut arena);

    // 1. Trigger `is_unit_like(Tag)` via `is_def_eq(t1, t2)` on the 3.2.0 session.
    assert!(
        !tx.is_def_eq(&LocalCtx::new(), e_t1, e_t2, &[])
            .expect("is_def_eq(t1, t2) returns false"),
        "distinct axioms of non-unit Tag must not be defeq"
    );
    assert!(
        !tx.query_cache
            .heap
            .as_ref()
            .expect("warm heap")
            .unit_like
            .is_empty(),
        "is_def_eq(t1, t2) under 3.2.0 must populate heap.unit_like"
    );

    // 2. Append an unrelated non-primitive definition taking the warm-heap reuse branch.
    let n_keep = tx
        .arena_mut()
        .intern_name_str(NameId::ANONYMOUS, "KeepUnit");
    tx.add_decl(Decl::Definition {
        name: n_keep,
        level_params: Box::default(),
        ty: e_unit,
        val: e_unit_mk,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_keep]),
    })
    .expect("KeepUnit accepted on warm-heap reuse path");

    // 3. `verify_appended_tx_slice` MUST clear `heap.unit_like` alongside `eval`/`equal`.
    assert!(
        tx.query_cache
            .heap
            .as_ref()
            .expect("warm heap")
            .unit_like
            .is_empty(),
        "warm-heap reuse across add_decl must clear heap.unit_like"
    );
    tx.rollback();
}

#[test]
fn issue448_session_budget_tiers_eq_cache_and_spike_reset_invariants() {
    use crate::index::EqCache;
    use crate::{MAX_HEAP_ENVS, MAX_HEAP_VALS};

    // 1. Default mode (`session_budget_mib == 0`) must match exact compact default tiers
    //    and never accidentally enter the budgeted table.
    let z1 = Heap::for_workers_with_budget(1, 0);
    let z4 = Heap::for_workers_with_budget(4, 0);
    let z8 = Heap::for_workers_with_budget(8, 0);
    let z16 = Heap::for_workers_with_budget(16, 0);
    assert_eq!(z1.val_limit, crate::heap::SINGLE_THREAD_HEAP_VAL_LIMIT);
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(z4.val_limit, crate::heap::MODERATE_PARALLEL_HEAP_VAL_LIMIT);
    #[cfg(not(target_arch = "wasm32"))]
    assert_eq!(z8.val_limit, crate::heap::WIDE_PARALLEL_HEAP_VAL_LIMIT);
    assert_eq!(z16.val_limit, crate::heap::DEFAULT_HEAP_VAL_LIMIT);
    for w in [1usize, 2, 4, 8, 16] {
        let base = Heap::for_workers(w);
        let zero = Heap::for_workers_with_budget(w, 0);
        assert_eq!(zero.val_limit, base.val_limit, "w={w} val_limit mismatch");
        assert_eq!(zero.env_limit, base.env_limit, "w={w} env_limit mismatch");
        assert_eq!(zero.table_cap, base.table_cap, "w={w} table_cap mismatch");
    }

    // 2. Monotonic tier scaling & zero-mid-cycle-grow invariants across every budget band.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let budgets = [64usize, 200, 400, 800, 1_600, 3_000, 6_144, 8_192];
        let mut prev_val = 0usize;
        let mut prev_cap = 0usize;
        for b in budgets {
            let h = Heap::for_workers_with_budget(1, b);
            assert!(
                h.table_cap.is_power_of_two(),
                "budget={b}: table_cap must be power of two"
            );
            assert!(
                h.val_limit * 4 < h.table_cap * 3,
                "budget={b}: val_limit must stay below 75% grow threshold"
            );
            assert!(
                h.env_limit * 4 < h.table_cap * 3,
                "budget={b}: env_limit must stay below 75% grow threshold"
            );
            assert!(
                h.val_limit < EqCache::MAX_VAL as usize,
                "budget={b}: val_limit must fit inside EqCache::MAX_VAL"
            );
            assert!(h.val_limit < MAX_HEAP_VALS);
            assert!(h.env_limit < MAX_HEAP_ENVS);
            assert!(
                h.val_limit >= prev_val && h.table_cap >= prev_cap,
                "budget={b}: tiers must scale monotonically"
            );
            prev_val = h.val_limit;
            prev_cap = h.table_cap;
        }
        // Multi-worker budget divides per worker.
        let h_j1 = Heap::for_workers_with_budget(1, 6_144);
        let h_j4 = Heap::for_workers_with_budget(4, 6_144);
        assert!(h_j1.val_limit > h_j4.val_limit);
        assert_eq!(h_j1.val_limit, 33_000_000);
        assert_eq!(h_j4.val_limit, 8_300_000);

        // Spike clear must preserve configured budget limits and EqCache tuning.
        let mut spike = Heap::for_workers_with_budget(1, 200);
        spike.equal.put(1, 2, true);
        assert_eq!(spike.equal.get(1, 2), Some(true));
        spike.clear();
        assert_eq!(spike.equal.get(1, 2), None);
        assert_eq!(spike.val_limit, 1_040_000);
        assert_eq!(spike.table_cap, 2_097_152);
    }

    // 3. EqCache::with_bits clamps cleanly and isolates entries across clears.
    for bits in [4u32, 12, 18, 21, 28] {
        let mut eq = EqCache::with_bits(bits);
        assert_eq!(eq.get(3, 5), None);
        eq.put(3, 5, true);
        eq.put(7, 9, false);
        assert_eq!(eq.get(5, 3), Some(true));
        assert_eq!(eq.get(7, 9), Some(false));
        eq.clear();
        assert_eq!(eq.get(3, 5), None);
        assert_eq!(eq.get(7, 9), None);
    }

    // 4. End-to-end CheckConfig::session_budget_mib smoke check.
    let mut arena = GlobalArena::new();
    let prop = arena.intern_expr(ExprInput::Sort(crate::types::LevelId::ZERO));
    let n_a = arena.intern_name_str(NameId::ANONYMOUS, "BudgetA");
    arena.push_decl(Decl::Axiom {
        name: n_a,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    let cfg = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        session_budget_mib: 512,
        ..CheckConfig::default()
    };
    let (out, _) = crate::check_arena_v2(&arena, cfg);
    assert!(matches!(out, KernelOutcome::Accepted));
    let (out2, _) = crate::check_arena_v2_consuming(&mut arena, cfg);
    assert!(matches!(out2, KernelOutcome::Accepted));
}

#[test]
fn issue448_free_mask_rec_app_spine_parity_and_budget_cap() {
    let mut a = GlobalArena::new();
    let prop = a.intern_expr(ExprInput::Sort(crate::types::LevelId::ZERO));
    let bv2 = a.intern_expr(ExprInput::BVar(2));
    let bv66 = a.intern_expr(ExprInput::BVar(66));
    let bv75 = a.intern_expr(ExprInput::BVar(75));

    // 1. 40-arg left-nested `TAG_APP` spine mixing low BVars, `>= 61` BVars, and a closed binder.
    let lam_inner = a.intern_expr(ExprInput::Lam {
        binder_name: NameId::ANONYMOUS,
        domain_ty: prop,
        body: bv75,
        binder_info: crate::types::BinderInfo::Default,
    });
    let mut spine = bv66;
    for k in 0..40usize {
        let arg = match k % 5 {
            0 => bv2,
            1 => lam_inner,
            2 => a.intern_expr(ExprInput::BVar(68 + (k as u32 % 4))),
            _ => prop,
        };
        spine = a.intern_expr(ExprInput::App {
            fn_id: spine,
            arg_id: arg,
        });
    }

    // 2. 1,500-arg left-nested `TAG_APP` spine strictly exceeding `FREE_BUDGET_LIMIT = 1024`,
    //    with its `BVar(70)` base also appearing in the outermost `arg` (so `BVar(70)` is
    //    pre-cached in `captures.free` before walking down the spine): must hit
    //    `MASK_RETAIN_ENV` (`1 << 127`) cleanly in both hybrid and pure-iter modes.
    let bv70 = a.intern_expr(ExprInput::BVar(70));
    let mut huge_spine = bv70;
    for _ in 0..1_500 {
        huge_spine = a.intern_expr(ExprInput::App {
            fn_id: huge_spine,
            arg_id: prop,
        });
    }
    huge_spine = a.intern_expr(ExprInput::App {
        fn_id: huge_spine,
        arg_id: bv70,
    });

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&a);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);

    let expected_spine = (1u128 << 66)
        | (1u128 << 2)
        | (1u128 << 74)
        | (1u128 << 68)
        | (1u128 << 69)
        | (1u128 << 70)
        | (1u128 << 71);
    let m_hyb = c.free_mask_for_test(spine.0);
    let m_iter = c.free_mask_iter_for_test(spine.0);
    assert_eq!(m_hyb, expected_spine, "40-arg TAG_APP spine mask mismatch");
    assert_eq!(
        m_hyb, m_iter,
        "hybrid vs iter TAG_APP spine parity mismatch"
    );

    let huge_hyb = c.free_mask_for_test(huge_spine.0);
    let huge_iter = c.free_mask_iter_for_test(huge_spine.0);
    assert_ne!(
        huge_hyb & (1u128 << 127),
        0,
        "1,500-arg TAG_APP spine must respect FREE_BUDGET_LIMIT and return MASK_RETAIN_ENV"
    );
    assert_eq!(
        huge_hyb, huge_iter,
        "hybrid vs iter budget-cap parity mismatch on 1,500-arg TAG_APP spine"
    );
}

#[test]
fn issue449_root_nonempty_reg_fixed_and_infer_app_bvar_fast_path() {
    use crate::types::{BinderInfo, LevelId, LevelNode};

    let mut a = GlobalArena::new();
    let n_u = a.intern_name_str(NameId::ANONYMOUS, "u");
    let n_v = a.intern_name_str(NameId::ANONYMOUS, "v");
    let n_id = a.intern_name_str(NameId::ANONYMOUS, "myId");
    let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
    let n_q = a.intern_name_str(NameId::ANONYMOUS, "Q");
    let n_hp = a.intern_name_str(NameId::ANONYMOUS, "hp");
    let n_hq = a.intern_name_str(NameId::ANONYMOUS, "hq");
    let n_f = a.intern_name_str(NameId::ANONYMOUS, "F");
    let n_ok = a.intern_name_str(NameId::ANONYMOUS, "ok");
    let n_bad = a.intern_name_str(NameId::ANONYMOUS, "bad");

    let l_u = a.intern_level(LevelNode::Param(n_u));
    let l_1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let type0 = a.intern_expr(ExprInput::Sort(l_1));
    let sort_u = a.intern_expr(ExprInput::Sort(l_u));
    let b0 = a.intern_expr(ExprInput::BVar(0));
    let b1 = a.intern_expr(ExprInput::BVar(1));

    // `myId.{u} : ∀ (α : Sort u) (x : α), α` — domain of arg 2 is `TAG_BVAR(0)` (`< peeled`),
    // codomain is `TAG_BVAR(1)`.
    let id_body = a.intern_expr(ExprInput::ForallE {
        binder_name: NameId::ANONYMOUS,
        domain_ty: b0,
        body: b1,
        binder_info: BinderInfo::Default,
    });
    let id_ty = a.intern_expr(ExprInput::ForallE {
        binder_name: NameId::ANONYMOUS,
        domain_ty: sort_u,
        body: id_body,
        binder_info: BinderInfo::Default,
    });
    a.push_decl(Decl::Axiom {
        name: n_id,
        level_params: vec![n_u].into_boxed_slice(),
        ty: id_ty,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: n_q,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    let e_p = a.intern_expr(ExprInput::Const {
        name: n_p,
        levels: &[],
    });
    let e_q = a.intern_expr(ExprInput::Const {
        name: n_q,
        levels: &[],
    });
    a.push_decl(Decl::Axiom {
        name: n_hp,
        level_params: Box::default(),
        ty: e_p,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: n_hq,
        level_params: Box::default(),
        ty: e_q,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: n_f,
        level_params: vec![n_v].into_boxed_slice(),
        ty: type0,
        is_unsafe: false,
    });

    let e_id0 = a.intern_expr(ExprInput::Const {
        name: n_id,
        levels: &[LevelId::ZERO],
    });
    let e_hp = a.intern_expr(ExprInput::Const {
        name: n_hp,
        levels: &[],
    });
    let e_hq = a.intern_expr(ExprInput::Const {
        name: n_hq,
        levels: &[],
    });
    let e_id_p = a.intern_expr(ExprInput::App {
        fn_id: e_id0,
        arg_id: e_p,
    });
    let e_ok = a.intern_expr(ExprInput::App {
        fn_id: e_id_p,
        arg_id: e_hp,
    });
    let e_bad = a.intern_expr(ExprInput::App {
        fn_id: e_id_p,
        arg_id: e_hq,
    });

    // Valid theorem using `TAG_BVAR` domain fast path: `ok : P := myId.{0} P hp`.
    a.push_decl(Decl::Theorem {
        name: n_ok,
        level_params: Box::default(),
        ty: e_p,
        val: e_ok,
        all: vec![n_ok].into_boxed_slice(),
    });
    let (out_ok, _) = crate::check_arena_v2(&a, CheckConfig::default());
    assert!(matches!(out_ok, KernelOutcome::Accepted));

    // Direct `levels.bind` before `Check::root` must never desync `Heap::roots` or return 0.
    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&a);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);
    c.limit = p.decls.len() as u32;
    let d_id = p.decls[0];
    let d_f = p.decls[5];
    let u0_list = c.h.levels.lists.intern(&[0]);
    let u1 = c.h.levels.succ(0);
    let u1_list = c.h.levels.lists.intern(&[u1]);
    // Advance `levels.subs` via a direct `levels.bind` without touching `Heap::roots`.
    let sub1 = c.h.levels.bind(d_id.params, u0_list);
    assert!(sub1 > 0);
    // Calling `root()` for a DIFFERENT sub creates a gap in `roots`, then calling `root()`
    // for `sub1` hits `roots[sub1] == 0` and must still allocate a non-zero root env!
    let r2 = c.root(d_f.params, u1_list);
    assert_ne!(r2, 0);
    let r1 = c.root(d_id.params, u0_list);
    assert_ne!(r1, 0, "root_nonempty must allocate when roots[sub] == 0");
    assert_eq!(c.h.env[r1 as usize].sub, sub1);
    assert_eq!(c.root(d_id.params, u0_list), r1);

    // `reg_fixed::<3>` and `reg_fixed::<4>` must hash-cons identically and distinguish args.
    let vp = c.eval(e_p.0, 0).unwrap();
    let vq = c.eval(e_q.0, 0).unwrap();
    let vhp = c.eval(e_hp.0, 0).unwrap();
    let vhq = c.eval(e_hq.0, 0).unwrap();
    let a3_1 = c.fixed(vp, &[vq, vhp, vhq]);
    let a3_2 = c.fixed(vp, &[vq, vhp, vhq]);
    let a3_diff = c.fixed(vp, &[vq, vhp, vhp]);
    assert_eq!(a3_1, a3_2);
    assert_ne!(a3_1, a3_diff);
    let a4_1 = c.fixed(vp, &[vq, vhp, vhq, vp]);
    let a4_2 = c.fixed(vp, &[vq, vhp, vhq, vp]);
    let a4_diff = c.fixed(vp, &[vq, vhp, vhq, vq]);
    assert_eq!(a4_1, a4_2);
    assert_ne!(a4_1, a4_diff);

    // Mismatched arg against `TAG_BVAR(0)` domain (`myId.{0} P hq` where `hq : Q != P`) must reject!
    a.push_decl(Decl::Theorem {
        name: n_bad,
        level_params: Box::default(),
        ty: e_p,
        val: e_bad,
        all: vec![n_bad].into_boxed_slice(),
    });
    let (out_bad, _) = crate::check_arena_v2(&a, CheckConfig::default());
    assert!(
        matches!(out_bad, KernelOutcome::Rejected(_)),
        "expected rejection for mismatched arg under TAG_BVAR domain fast path, got {out_bad:?}"
    );
}

#[test]
fn issue457_prop_dom_level_inst_decl_raw_eigen_and_replace_lacks() {
    use crate::types::{BinderInfo, DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

    // 1. `expr_is_always_prop` with `level_inst_is_always_zero`:
    //    `wrap.{u} (α : Sort u) : Sort u := α`.
    //    `wrap.{0} P` MUST be classified as `Prop` in `decl_prop_dom`,
    //    while `wrap.{1} T` and `wrap.{v} A` MUST NOT!
    let mut a = GlobalArena::new();
    let l0 = LevelId::ZERO;
    let l1 = a.intern_level(LevelNode::Succ(l0));
    let n_u = a.intern_name_str(NameId::ANONYMOUS, "u");
    let n_v = a.intern_name_str(NameId::ANONYMOUS, "v");
    let lu = a.intern_level(LevelNode::Param(n_u));
    let lv = a.intern_level(LevelNode::Param(n_v));
    let prop = a.intern_sort(l0);
    let type0 = a.intern_sort(l1);
    let sort_u = a.intern_sort(lu);
    let sort_v = a.intern_sort(lv);
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);

    let n_wrap = a.intern_name_str(NameId::ANONYMOUS, "wrap");
    let wrap_ty = a.intern_forall(NameId::ANONYMOUS, sort_u, sort_u, BinderInfo::Default);
    let wrap_rhs = a.intern_lam(NameId::ANONYMOUS, sort_u, b0, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_wrap,
        level_params: vec![n_u].into_boxed_slice(),
        ty: wrap_ty,
        val: wrap_rhs,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: vec![n_wrap].into_boxed_slice(),
    });

    // `use_wrap.{v} (P : Prop) (T : Type 0) (A : Sort v) (_ : wrap.{0} P) (_ : wrap.{1} T) (_ : wrap.{v} A) : Prop`
    let e_wrap0 = a.intern_const(n_wrap, &[l0]);
    let e_wrap1 = a.intern_const(n_wrap, &[l1]);
    let e_wrapv = a.intern_const(n_wrap, &[lv]);
    // At binder 3 (`_ : wrap.{0} P`): P is bvar 2
    let dom3 = a.intern_app(e_wrap0, b2);
    // At binder 4 (`_ : wrap.{1} T`): T is bvar 2
    let dom4 = a.intern_app(e_wrap1, b2);
    // At binder 5 (`_ : wrap.{v} A`): A is bvar 2
    let dom5 = a.intern_app(e_wrapv, b2);
    let p5 = a.intern_forall(NameId::ANONYMOUS, dom5, prop, BinderInfo::Default);
    let p4 = a.intern_forall(NameId::ANONYMOUS, dom4, p5, BinderInfo::Default);
    let p3 = a.intern_forall(NameId::ANONYMOUS, dom3, p4, BinderInfo::Default);
    let p2 = a.intern_forall(NameId::ANONYMOUS, sort_v, p3, BinderInfo::Default);
    let p1 = a.intern_forall(NameId::ANONYMOUS, type0, p2, BinderInfo::Default);
    let p0 = a.intern_forall(NameId::ANONYMOUS, prop, p1, BinderInfo::Default);
    let n_use = a.intern_name_str(NameId::ANONYMOUS, "use_wrap");
    a.push_decl(Decl::Axiom {
        name: n_use,
        level_params: vec![n_v].into_boxed_slice(),
        ty: p0,
        is_unsafe: false,
    });

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let mask = view.prop_dom(n_use.0);
    assert_ne!(
        mask & (1u64 << 3),
        0,
        "wrap.{{0}} P (arg 3) must be recognized as universe-invariant Prop"
    );
    assert_eq!(
        mask & (1u64 << 4),
        0,
        "wrap.{{1}} T (arg 4) must NOT be classified as Prop"
    );
    assert_eq!(
        mask & (1u64 << 5),
        0,
        "wrap.{{v}} A (arg 5) must NOT be classified as Prop"
    );

    // 2. `declaration_check_raw` lockstep non-dependent `tenv != venv` continuation,
    //    error precedence (`NON_PROP_THEOREM` & `NOT_A_SORT` before body check),
    //    and closed-level `sub = 0` sharing in polymorphic declarations.
    let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
    a.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    let e_p = a.intern_const(n_p, &[]);
    // `thm_ok.{u} (A : Sort u) (h : P) (x : A) : P := fun A h x => h`
    // Binder 1 (`h : P`) is unused in remaining type (`A -> P`) so `tenv` pads `1`
    // while `venv` binds `h`; binder 2 (`x : A`) still shares `tnode.a() == vnode.a()`!
    let ty_ok2 = a.intern_forall(NameId::ANONYMOUS, b1, e_p, BinderInfo::Default);
    let ty_ok1 = a.intern_forall(NameId::ANONYMOUS, e_p, ty_ok2, BinderInfo::Default);
    let ty_ok = a.intern_forall(NameId::ANONYMOUS, sort_u, ty_ok1, BinderInfo::Default);
    let val_ok2 = a.intern_lam(NameId::ANONYMOUS, b1, b1, BinderInfo::Default);
    let val_ok1 = a.intern_lam(NameId::ANONYMOUS, e_p, val_ok2, BinderInfo::Default);
    let val_ok = a.intern_lam(NameId::ANONYMOUS, sort_u, val_ok1, BinderInfo::Default);
    let n_thm_ok = a.intern_name_str(NameId::ANONYMOUS, "thm_ok");
    a.push_decl(Decl::Theorem {
        name: n_thm_ok,
        level_params: vec![n_u].into_boxed_slice(),
        ty: ty_ok,
        val: val_ok,
        all: vec![n_thm_ok].into_boxed_slice(),
    });
    let (out, _) = crate::check_arena_v2(&a, CheckConfig::default());
    assert!(
        matches!(out, KernelOutcome::Accepted),
        "lockstep non-dependent theorem must be accepted, got {out:?}"
    );

    // Theorem returning `Type 0` with ill-typed body must reject with `NON_PROP_THEOREM` first.
    let mut a_np = GlobalArena::new();
    let prop_np = a_np.intern_sort(LevelId::ZERO);
    let l1_np = a_np.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0_np = a_np.intern_sort(l1_np);
    let b0_np = a_np.intern_bvar(0);
    let ty_np = a_np.intern_forall(NameId::ANONYMOUS, prop_np, type0_np, BinderInfo::Default);
    let val_np = a_np.intern_lam(NameId::ANONYMOUS, prop_np, b0_np, BinderInfo::Default);
    let n_np = a_np.intern_name_str(NameId::ANONYMOUS, "thm_non_prop");
    a_np.push_decl(Decl::Theorem {
        name: n_np,
        level_params: Box::default(),
        ty: ty_np,
        val: val_np,
        all: vec![n_np].into_boxed_slice(),
    });
    let (out_np, _) = crate::check_arena_v2(&a_np, CheckConfig::default());
    match out_np {
        KernelOutcome::Rejected(err) => {
            assert_eq!(
                err.code, "NON_PROP_THEOREM",
                "type check must precede body check: got {err:?}"
            );
        }
        other => panic!("expected NON_PROP_THEOREM, got {other:?}"),
    }

    // 3. `eigen_cache` & `replace_lacks` reset cleanly across `Heap::clear()`.
    let owned2 = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view2 = owned2.view(&a);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&view2, Primitives::new(&view2), &ns);
    c.limit = view2.decls.len() as u32;
    let vp = c.eval(e_p.0, 0).unwrap();
    let x1 = c.eigen(vp, 0);
    assert_eq!(c.eigen(vp, 0), x1);
    assert!(c.h.eigen_cache.is_some());
    // Exercise `replace_lacks` recording & lookup, then verify `Heap::clear()` wipes both caches.
    let x2 = c.local(vp);
    let y = c.local(vp);
    let term = c.app(vp, x1);
    c.steps = 5_000;
    let _ = c.replace(term, x2, y).unwrap();
    assert_eq!(c.replace(term, x2, y).unwrap(), term);
    c.h.clear();
    assert!(c
        .h
        .eigen_cache
        .as_deref()
        .is_some_and(|arr| arr.iter().all(|&(k, _)| k == 0)));
    assert_eq!(c.h.replace_lacks_len, 0);
    assert!(c.h.replace_lacks.is_empty());
    assert_eq!(c.v(Val::Sort(0)), 1);
}

#[test]
fn issue458_lists_pair_cache_uf_same_sort0_and_sparse_apply_source_span() {
    use crate::source::Lists;
    use crate::types::{BinderInfo, DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

    // 1. `Lists::intern_pair` including `(0, 0)` sentinel, rollback, clear, and freeze.
    let mut lists = Lists::new();
    let p00 = lists.intern_pair(0, 0);
    assert_eq!(lists.get(p00), &[0, 0]);
    assert_eq!(lists.intern_pair(0, 0), p00);
    let ckpt = lists.checkpoint();
    let p12 = lists.intern_pair(1, 2);
    let p34 = lists.intern_pair(3, 4);
    assert_eq!(lists.intern_pair(1, 2), p12);
    assert_eq!(lists.intern_pair(3, 4), p34);
    assert_ne!(p00, p12);
    lists.rollback(ckpt);
    let p12_after = lists.intern_pair(1, 2);
    assert_eq!(lists.get(p12_after), &[1, 2]);
    lists.freeze();
    assert_eq!(lists.get(p00), &[0, 0]);
    lists.clear();
    let p00_re = lists.intern_pair(0, 0);
    assert_eq!(lists.get(p00_re), &[0, 0]);

    // 2. `Heap::uf_same` fast paths (equal roots, unmerged distinct roots, transitive chain)
    //    plus `eval(Sort(0)) == 1`, `apply_source_span` sparse env pushing, and `infer_app::<false>`.
    let mut a = GlobalArena::new();
    let n_u = a.intern_name_str(NameId::ANONYMOUS, "u");
    let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
    let n_a = a.intern_name_str(NameId::ANONYMOUS, "a");
    let n_b = a.intern_name_str(NameId::ANONYMOUS, "b");
    let n_c = a.intern_name_str(NameId::ANONYMOUS, "c");
    let n_f = a.intern_name_str(NameId::ANONYMOUS, "f");
    let n_g = a.intern_name_str(NameId::ANONYMOUS, "g");

    let l_zero = LevelId::ZERO;
    let l_one = a.intern_level(LevelNode::Succ(l_zero));
    let l_u = a.intern_level(LevelNode::Param(n_u));
    let e_prop = a.intern_sort(l_zero);
    let e_type0 = a.intern_sort(l_one);
    let e_type_u = a.intern_sort(l_u);
    let e_p = a.intern_const(n_p, &[]);
    let e_b1 = a.intern_bvar(1);
    let e_b2 = a.intern_bvar(2);
    let e_b4 = a.intern_bvar(4);
    let e_b5 = a.intern_bvar(5);

    a.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::new([]),
        ty: e_type0,
        is_unsafe: false,
    });
    for n in [n_a, n_b, n_c] {
        a.push_decl(Decl::Axiom {
            name: n,
            level_params: Box::new([]),
            ty: e_p,
            is_unsafe: false,
        });
    }
    // `f.{u} : (α : Type u) -> P -> P -> (x : α) -> P -> α`
    // Body returns `x` (BVar(1)) ignoring middle/outer unused args and universe `u`.
    let pi_f = {
        let t = a.intern_forall(NameId::ANONYMOUS, e_p, e_b4, BinderInfo::Default);
        let t = a.intern_forall(NameId::ANONYMOUS, e_b2, t, BinderInfo::Default);
        let t = a.intern_forall(NameId::ANONYMOUS, e_p, t, BinderInfo::Default);
        let t = a.intern_forall(NameId::ANONYMOUS, e_p, t, BinderInfo::Default);
        a.intern_forall(NameId::ANONYMOUS, e_type_u, t, BinderInfo::Default)
    };
    let lam_f = {
        let t = a.intern_lam(NameId::ANONYMOUS, e_p, e_b1, BinderInfo::Default);
        let t = a.intern_lam(NameId::ANONYMOUS, e_b2, t, BinderInfo::Default);
        let t = a.intern_lam(NameId::ANONYMOUS, e_p, t, BinderInfo::Default);
        let t = a.intern_lam(NameId::ANONYMOUS, e_p, t, BinderInfo::Default);
        a.intern_lam(NameId::ANONYMOUS, e_type_u, t, BinderInfo::Default)
    };
    // `g.{u} : (α : Type u) -> P -> P -> (x : α) -> P -> (P -> α)`
    let ret_g = a.intern_forall(NameId::ANONYMOUS, e_p, e_b5, BinderInfo::Default);
    let pi_g = {
        let t = a.intern_forall(NameId::ANONYMOUS, e_p, ret_g, BinderInfo::Default);
        let t = a.intern_forall(NameId::ANONYMOUS, e_b2, t, BinderInfo::Default);
        let t = a.intern_forall(NameId::ANONYMOUS, e_p, t, BinderInfo::Default);
        let t = a.intern_forall(NameId::ANONYMOUS, e_p, t, BinderInfo::Default);
        a.intern_forall(NameId::ANONYMOUS, e_type_u, t, BinderInfo::Default)
    };
    let lam_g = {
        let body_g = a.intern_lam(NameId::ANONYMOUS, e_p, e_b2, BinderInfo::Default);
        let t = a.intern_lam(NameId::ANONYMOUS, e_p, body_g, BinderInfo::Default);
        let t = a.intern_lam(NameId::ANONYMOUS, e_b2, t, BinderInfo::Default);
        let t = a.intern_lam(NameId::ANONYMOUS, e_p, t, BinderInfo::Default);
        let t = a.intern_lam(NameId::ANONYMOUS, e_p, t, BinderInfo::Default);
        a.intern_lam(NameId::ANONYMOUS, e_type_u, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: n_f,
        level_params: Box::new([n_u]),
        ty: pi_f,
        val: lam_f,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_f]),
    });
    a.push_decl(Decl::Definition {
        name: n_g,
        level_params: Box::new([n_u]),
        ty: pi_g,
        val: lam_g,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_g]),
    });

    let (out, _) = crate::check_arena_v2(&a, CheckConfig::default());
    assert!(matches!(out, KernelOutcome::Accepted));

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&view, Primitives::new(&view), &ns);
    c.limit = view.decls.len() as u32;

    // `eval(Sort(0))` fast-path returns canonical `1` across recursive and iterative paths.
    assert_eq!(c.eval(e_prop.0, 0).unwrap(), 1);
    assert_eq!(
        c.eval_loaded_non_bvar(e_prop.0, view.expr(e_prop.0), view.uses(e_prop.0), 0)
            .unwrap(),
        1
    );
    assert_eq!(c.eval_iter(e_prop.0, 0).unwrap(), 1);

    // `Heap::uf_same` across unmerged roots, direct union, and 3-hop chain.
    let v1 = c.v(Val::Small(10));
    let v2 = c.v(Val::Small(20));
    let v3 = c.v(Val::Small(30));
    let v4 = c.v(Val::Small(40));
    assert!(c.h.uf_same(v1, v1));
    assert!(!c.h.uf_same(v1, v2));
    c.h.uf_union(v1, v2);
    c.h.uf_union(v2, v3);
    assert!(c.h.uf_same(v1, v3));
    assert!(!c.h.uf_same(v1, v4));

    // Exercise `infer_app::<false>` + `apply_source_span` sparse `env` pushing on `g.{1} P a b c a`
    // (since `P : Sort 1`, `g.{0}` must fail type checking while `g.{1}` succeeds).
    let vp = c.eval(e_p.0, 0).unwrap();
    let va = c.v(Val::Const(n_a.0, 0));
    let vb = c.v(Val::Const(n_b.0, 0));
    let vc = c.v(Val::Const(n_c.0, 0));
    let l0_list = c.h.levels.lists.intern_singleton(0);
    let vg0 = c.v(Val::Const(n_g.0, l0_list));
    let app_g0 = c.apps(vg0, &[vp, va, vb, vc, va]);
    assert!(
        c.infer(app_g0).is_err(),
        "g.{{0}} P must reject (P : Sort 1)"
    );

    let u1 = c.h.levels.succ(0);
    let l1_list = c.h.levels.lists.intern_singleton(u1);
    let vg = c.v(Val::Const(n_g.0, l1_list));
    let app_g = c.apps(vg, &[vp, va, vb, vc, va]);
    let kt = c.known_type(app_g).unwrap();
    let inf = c.infer(app_g).unwrap();
    assert!(c.eq(kt, inf).unwrap());
    let app_g_full = c.app(app_g, vb);
    assert_eq!(c.whnf(app_g_full).unwrap(), vc);
}

#[cfg(feature = "accel-vm")]
#[test]
fn issue463_v5_1_copy_cache_evp_binder_canonicalization_and_soundness() {
    use crate::types::{BinderInfo, LevelId, LevelNode};
    let mut a = GlobalArena::new();
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let nv = a.intern_name_str(NameId::ANONYMOUS, "v");
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let ny = a.intern_name_str(NameId::ANONYMOUS, "y");
    let nf = a.intern_name_str(NameId::ANONYMOUS, "f");
    let np = a.intern_name_str(NameId::ANONYMOUS, "P");

    let l_zero = LevelId::ZERO;
    let l_one = a.intern_level(LevelNode::Succ(l_zero));
    let prop = a.intern_sort(l_zero);
    let type0 = a.intern_sort(l_one);
    let e_p = a.intern_const(np, &[]);
    let e_f = a.intern_const(nf, &[]);

    a.push_decl(Decl::Axiom {
        name: np,
        level_params: Box::new([]),
        ty: type0,
        is_unsafe: false,
    });
    // `f : P -> P -> P -> P`
    let f_ty = {
        let t = a.intern_forall(nx, e_p, e_p, BinderInfo::Default);
        let t = a.intern_forall(nx, e_p, t, BinderInfo::Default);
        a.intern_forall(nx, e_p, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Axiom {
        name: nf,
        level_params: Box::new([]),
        ty: f_ty,
        is_unsafe: false,
    });

    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);
    let b4 = a.intern_bvar(4);
    let b6 = a.intern_bvar(6);

    // 1. Open `Lam` alpha-copies at shifted & non-contiguous de Bruijn masks:
    //    `lam1 = fun (x : P) => f b0 b1 b2` (free vars {0, 1})
    //    `lam2 = fun (y : P) => f b0 b3 b4` (free vars {2, 3}, shifted by +2)
    //    `lam3 = fun (u : P) => f b0 b1 b6` (free vars {0, 5}, non-contiguous remap)
    //    `lam_rev = fun (v : P) => f b0 b2 b1` (reversed variable order: MUST NOT match!)
    let mk_body = |arena: &mut GlobalArena, x0, x1, x2| {
        let t = arena.intern_app(e_f, x0);
        let t = arena.intern_app(t, x1);
        arena.intern_app(t, x2)
    };
    let body1 = mk_body(&mut a, b0, b1, b2);
    let body2 = mk_body(&mut a, b0, b3, b4);
    let body3 = mk_body(&mut a, b0, b1, b6);
    let body_rev = mk_body(&mut a, b0, b2, b1);

    let lam1 = a.intern_lam(nx, e_p, body1, BinderInfo::Default);
    let lam2 = a.intern_lam(ny, e_p, body2, BinderInfo::Implicit);
    let lam3 = a.intern_lam(nu, e_p, body3, BinderInfo::Default);
    let lam_rev = a.intern_lam(nv, e_p, body_rev, BinderInfo::Default);

    // 2. Closed nested binders differing only in inner binder names & BinderInfo:
    let inner_a = a.intern_lam(nx, e_p, b1, BinderInfo::Default);
    let closed_a = a.intern_lam(nx, e_p, inner_a, BinderInfo::Default);
    let inner_b = a.intern_lam(ny, e_p, b1, BinderInfo::Implicit);
    let closed_b = a.intern_lam(ny, e_p, inner_b, BinderInfo::Default);

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&view, Primitives::new(&view), &ns);
    c.limit = view.decls.len() as u32;

    let va = c.v(Val::Small(101));
    let vb = c.v(Val::Small(202));
    let vc = c.v(Val::Small(303));
    let vd = c.v(Val::Small(404));

    // env1: b0=va, b1=vb, b2=vc (outer unused = vc)
    let env1 = c.push(0, vc);
    let env1 = c.push(env1, vb);
    let env1 = c.push(env1, va);

    // env2: b0=vc, b1=vd, b2=va, b3=vb, b4=vd (different outer unused = vd, shifted by 2)
    let env2 = c.push(0, vd);
    let env2 = c.push(env2, vb);
    let env2 = c.push(env2, va);
    let env2 = c.push(env2, vd);
    let env2 = c.push(env2, vc);

    // env3: b0=va, b1=vc, b2=vd, b3=vc, b4=vd, b5=vb (non-contiguous {0, 5})
    let env3 = c.push(0, vb);
    let env3 = c.push(env3, vd);
    let env3 = c.push(env3, vc);
    let env3 = c.push(env3, vd);
    let env3 = c.push(env3, vc);
    let env3 = c.push(env3, va);

    let v1 = c.eval(lam1.0, env1).unwrap();
    let v2 = c.eval(lam2.0, env2).unwrap();
    let v3 = c.eval(lam3.0, env3).unwrap();
    let v_rev = c.eval(lam_rev.0, env1).unwrap();

    assert!(c.same_syntax(v1, v2).unwrap());
    assert!(c.same_syntax(v1, v3).unwrap());
    if crate::NATIVE_DEPTH_LIMIT > 0 {
        assert_eq!(v1, v2, "shifted alpha-copy open Lam must unify to same V");
        assert_eq!(
            v1, v3,
            "non-contiguous alpha-copy open Lam must unify to same V"
        );
    }
    assert_ne!(
        v1, v_rev,
        "reversed variable order open Lam must never unify with v1"
    );
    assert!(!c.same_syntax(v1, v_rev).unwrap());

    // Loose BVar in an alpha-copy open binder MUST still reject cleanly (`LOOSE_BVAR`).
    let shallow_env = c.push(0, va);
    assert!(
        c.eval(lam2.0, shallow_env).is_err(),
        "open binder copy with loose BVar must reject"
    );
    assert!(
        c.eval(lam3.0, shallow_env).is_err(),
        "non-contiguous open binder copy with loose BVar must reject"
    );

    // Closed nested binders differing only in inner binder name/info must hash-cons identically.
    let vc1 = c.eval(closed_a.0, 0).unwrap();
    let vc2 = c.eval(closed_b.0, 0).unwrap();
    assert!(c.same_syntax(vc1, vc2).unwrap());
    if crate::NATIVE_DEPTH_LIMIT > 0 {
        assert_eq!(
            vc1, vc2,
            "closed binders with alpha-isomorphic inner binder bodies must unify to same V"
        );
    }

    // `verify_eval_hit` (bypassing EvpCache & CopyCache) must agree on every cached hit.
    let _ = prop;
    let raw_v2 = c.eval_uncached(lam2.0, env2).unwrap();
    assert!(c.same_syntax(v2, raw_v2).unwrap());
    let raw_v3 = c.eval_uncached(lam3.0, env3).unwrap();
    assert!(c.same_syntax(v3, raw_v3).unwrap());
}

#[test]
fn issue464_v5_2_monomorphic_interners_and_wide_apps_parity() {
    use crate::types::LevelId;
    use crate::{Scope, Val};

    let mut a = GlobalArena::new();
    let prop = a.intern_sort(LevelId::ZERO);
    let nf = a.intern_name_str(NameId::ANONYMOUS, "f");
    let ns = a.intern_name_str(NameId::ANONYMOUS, "S");
    let na = a.intern_name_str(NameId::ANONYMOUS, "a");
    let _ = a.intern_const(nf, &[]);
    let _ = prop;
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let ns_shared = SharedNaturals::default();
    let mut c = Check::new(&view, Primitives::new(&view), &ns_shared);

    // 1. Monomorphic interners MUST hash-cons identically to generic `Check::v` in both directions.
    let vc_direct = c.v_const(nf.0, 0);
    assert_eq!(c.v(Val::Const(nf.0, 0)), vc_direct);
    let vc_generic = c.v(Val::Const(na.0, 0));
    assert_eq!(c.v_const(na.0, 0), vc_generic);

    let vl_direct = c.v_local(7, 1);
    assert_eq!(c.v(Val::Local(7, 1)), vl_direct);
    let vl_generic = c.v(Val::Local(8, 1));
    assert_eq!(c.v_local(8, 1), vl_generic);

    let scope = Scope(0, 0);
    let vlam_direct = c.v_lam(1, scope);
    assert_eq!(c.v(Val::Lam(1, scope)), vlam_direct);
    let vpi_direct = c.v_pi(1, scope);
    assert_eq!(c.v(Val::Pi(1, scope)), vpi_direct);
    let vproj_direct = c.v_proj(ns.0, 2, vl_direct);
    assert_eq!(c.v(Val::Proj(ns.0, 2, vl_direct)), vproj_direct);

    // 2. Wide `apps` arities 5..=9 must hash-cons identically to `reg` and flatten nested `App`.
    let args: Vec<u32> = (0..9u32).map(|i| c.v_local(100 + i, 1)).collect();
    for arity in 5..=9usize {
        let a_via_apps = c.apps(vc_direct, &args[..arity]);
        let a_via_reg = c.reg(vc_direct, &args[..arity]);
        assert_eq!(a_via_apps, a_via_reg, "arity {arity} apps vs reg mismatch");
        assert_eq!(c.slice(a_via_apps), &args[..arity]);
        // Extending a partial app to the same arity must unify to the exact same `V`.
        let partial = c.apps(vc_direct, &args[..3]);
        let extended = c.apps(partial, &args[3..arity]);
        assert_eq!(
            extended, a_via_apps,
            "arity {arity} extended app must unify"
        );
    }
}

#[test]
fn v10_not_proof_flags_and_ind_not_proof_fields_soundness() {
    use crate::arena::intern::InductiveBlockSpan;
    use crate::source::{NAME_FLAG_NOT_PROOF, NAME_FLAG_TYPE_IND};
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, InductiveInfo, LevelId, LevelNode, RecursorInfo,
    };

    let mut a = GlobalArena::new();
    let prop = a.intern_sort(LevelId::ZERO);
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(nu));
    let lsucc_u = a.intern_level(LevelNode::Succ(lu));
    let sort_u = a.intern_sort(lu);
    let type_u = a.intern_sort(lsucc_u);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let np = a.intern_name_str(NameId::ANONYMOUS, "p");

    // 1. Type-returning inductive `MyNat : Type 0` + ctor `MyNat.z : MyNat` + rec `MyNat.rec`.
    let n_nat = a.intern_name_str(NameId::ANONYMOUS, "MyNat");
    let n_nat_z = a.intern_name_str(n_nat, "z");
    let n_nat_rec = a.intern_name_str(n_nat, "rec");
    let e_nat = a.intern_const(n_nat, &[]);
    let b0_start = a.decls.len() as u32;
    a.push_decl(Decl::Inductive(InductiveInfo {
        name: n_nat,
        level_params: Box::new([]),
        ty: type0,
        num_params: 0,
        num_indices: 0,
        num_nested: 0,
        is_rec: false,
        is_reflexive: false,
        is_unsafe: false,
        ctors: Box::new([n_nat_z]),
        all: Box::new([n_nat]),
    }));
    a.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_nat_z,
        level_params: Box::new([]),
        ty: e_nat,
        indep_ind: n_nat,
        cidx: 0,
        num_params: 0,
        num_fields: 0,
        is_unsafe: false,
    }));
    a.push_decl(Decl::Recursor(RecursorInfo {
        name: n_nat_rec,
        level_params: Box::new([nu]),
        ty: prop,
        all: Box::new([n_nat]),
        num_params: 0,
        num_indices: 0,
        num_motives: 1,
        num_minors: 1,
        rules: Box::new([]),
        k: false,
        is_unsafe: false,
    }));
    a.inductive_blocks.push(InductiveBlockSpan {
        types_start: b0_start,
        types_end: b0_start + 1,
        ctors_start: b0_start + 1,
        ctors_end: b0_start + 2,
        recs_start: b0_start + 2,
        recs_end: b0_start + 3,
    });

    // 2. Prop-returning inductive `MyTrue : Prop` + ctor `MyTrue.intro : MyTrue`.
    let n_true = a.intern_name_str(NameId::ANONYMOUS, "MyTrue");
    let n_true_i = a.intern_name_str(n_true, "intro");
    let e_true = a.intern_const(n_true, &[]);
    let b1_start = a.decls.len() as u32;
    a.push_decl(Decl::Inductive(InductiveInfo {
        name: n_true,
        level_params: Box::new([]),
        ty: prop,
        num_params: 0,
        num_indices: 0,
        num_nested: 0,
        is_rec: false,
        is_reflexive: false,
        is_unsafe: false,
        ctors: Box::new([n_true_i]),
        all: Box::new([n_true]),
    }));
    a.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_true_i,
        level_params: Box::new([]),
        ty: e_true,
        indep_ind: n_true,
        cidx: 0,
        num_params: 0,
        num_fields: 0,
        is_unsafe: false,
    }));
    a.inductive_blocks.push(InductiveBlockSpan {
        types_start: b1_start,
        types_end: b1_start + 1,
        ctors_start: b1_start + 1,
        ctors_end: b1_start + 2,
        recs_start: b1_start + 2,
        recs_end: b1_start + 2,
    });

    // 3. Structure `MyBox (α : Type u) : Type u` with 3 fields:
    //    f0 : MyNat (WHNF-rigid Type-Ind -> bit 0 SET)
    //    f1 : MyTrue (Prop-Ind -> bit 1 CLEAR)
    //    f2 : α (polymorphic BVar -> bit 2 CLEAR; α can instantiate to `(p : Prop) -> p`!)
    let n_box = a.intern_name_str(NameId::ANONYMOUS, "MyBox");
    let n_box_mk = a.intern_name_str(n_box, "mk");
    let e_box_ty = a.intern_forall(nx, type_u, type_u, BinderInfo::Default);
    let b0 = a.intern_bvar(0);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);
    let e_box_u = a.intern_const(n_box, &[lu]);
    let ret_box = a.intern_app(e_box_u, b3);
    let c2 = a.intern_forall(nx, b2, ret_box, BinderInfo::Default);
    let c1 = a.intern_forall(nx, e_true, c2, BinderInfo::Default);
    let c0 = a.intern_forall(nx, e_nat, c1, BinderInfo::Default);
    let c_ty = a.intern_forall(nx, type_u, c0, BinderInfo::Default);
    let b2_start = a.decls.len() as u32;
    a.push_decl(Decl::Inductive(InductiveInfo {
        name: n_box,
        level_params: Box::new([nu]),
        ty: e_box_ty,
        num_params: 1,
        num_indices: 0,
        num_nested: 0,
        is_rec: false,
        is_reflexive: false,
        is_unsafe: false,
        ctors: Box::new([n_box_mk]),
        all: Box::new([n_box]),
    }));
    a.push_decl(Decl::Constructor(ConstructorInfo {
        name: n_box_mk,
        level_params: Box::new([nu]),
        ty: c_ty,
        indep_ind: n_box,
        cidx: 0,
        num_params: 1,
        num_fields: 3,
        is_unsafe: false,
    }));
    a.inductive_blocks.push(InductiveBlockSpan {
        types_start: b2_start,
        types_end: b2_start + 1,
        ctors_start: b2_start + 1,
        ctors_end: b2_start + 2,
        recs_start: b2_start + 2,
        recs_end: b2_start + 2,
    });

    // 4. `def H : Type 0 := (p : Prop) -> p` (Sort-returning Def -> NOT_PROOF),
    //    AND `axiom bad : H` (Def-returning Axiom -> MUST NOT get NOT_PROOF because
    //    `bad False : False : Prop` is a proof!).
    let n_h = a.intern_name_str(NameId::ANONYMOUS, "H");
    let e_h_rhs = a.intern_forall(np, prop, b0, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_h,
        level_params: Box::new([]),
        ty: type0,
        val: e_h_rhs,
        hints: crate::types::ReducibilityHints::Abbrev,
        safety: crate::types::DefinitionSafety::Safe,
        all: Box::new([n_h]),
    });
    let n_bad = a.intern_name_str(NameId::ANONYMOUS, "bad");
    let e_h = a.intern_const(n_h, &[]);
    a.push_decl(Decl::Axiom {
        name: n_bad,
        level_params: Box::new([]),
        ty: e_h,
        is_unsafe: false,
    });

    // 5. `def nat_id : MyNat -> MyNat := fun x => x` (Ind(returns_type) -> NOT_PROOF)
    //    and `def pred : MyNat -> Prop := fun _ => MyTrue` (Sort(0) -> NOT_PROOF)
    //    and `thm th : MyTrue := MyTrue.intro` (Thm -> MUST NOT get NOT_PROOF)
    //    and `axiom poly : (α : Sort u) -> α` (BVar -> MUST NOT get NOT_PROOF).
    let n_nat_id = a.intern_name_str(NameId::ANONYMOUS, "nat_id");
    let nat_to_nat = a.intern_forall(nx, e_nat, e_nat, BinderInfo::Default);
    let nat_id_val = a.intern_lam(nx, e_nat, b0, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_nat_id,
        level_params: Box::new([]),
        ty: nat_to_nat,
        val: nat_id_val,
        hints: crate::types::ReducibilityHints::Regular(1),
        safety: crate::types::DefinitionSafety::Safe,
        all: Box::new([n_nat_id]),
    });
    let n_pred = a.intern_name_str(NameId::ANONYMOUS, "pred");
    let nat_to_prop = a.intern_forall(nx, e_nat, prop, BinderInfo::Default);
    let pred_val = a.intern_lam(nx, e_nat, e_true, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_pred,
        level_params: Box::new([]),
        ty: nat_to_prop,
        val: pred_val,
        hints: crate::types::ReducibilityHints::Regular(1),
        safety: crate::types::DefinitionSafety::Safe,
        all: Box::new([n_pred]),
    });
    let n_thm = a.intern_name_str(NameId::ANONYMOUS, "th");
    let e_true_i = a.intern_const(n_true_i, &[]);
    a.push_decl(Decl::Theorem {
        name: n_thm,
        level_params: Box::new([]),
        ty: e_true,
        val: e_true_i,
        all: Box::new([n_thm]),
    });
    let n_poly = a.intern_name_str(NameId::ANONYMOUS, "poly");
    let poly_ty = a.intern_forall(nx, sort_u, b0, BinderInfo::Default);
    a.push_decl(Decl::Axiom {
        name: n_poly,
        level_params: Box::new([nu]),
        ty: poly_ty,
        is_unsafe: false,
    });
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&a);

    // Positive assertions
    assert_ne!(p.name_flag(n_nat.0) & NAME_FLAG_NOT_PROOF, 0);
    assert_ne!(p.name_flag(n_nat.0) & NAME_FLAG_TYPE_IND, 0);
    assert_ne!(p.name_flag(n_nat_z.0) & NAME_FLAG_NOT_PROOF, 0);
    assert_ne!(p.name_flag(n_true.0) & NAME_FLAG_NOT_PROOF, 0);
    assert_eq!(p.name_flag(n_true.0) & NAME_FLAG_TYPE_IND, 0);
    assert_ne!(p.name_flag(n_h.0) & NAME_FLAG_NOT_PROOF, 0);
    assert_ne!(p.name_flag(n_nat_id.0) & NAME_FLAG_NOT_PROOF, 0);
    assert_ne!(p.name_flag(n_pred.0) & NAME_FLAG_NOT_PROOF, 0);

    // Critical negative soundness assertions
    assert_eq!(
        p.name_flag(n_true_i.0) & NAME_FLAG_NOT_PROOF,
        0,
        "Prop constructor must NOT be marked NOT_PROOF"
    );
    assert_eq!(
        p.name_flag(n_bad.0) & NAME_FLAG_NOT_PROOF,
        0,
        "Def-returning axiom (`bad : H` where `H := (p:Prop)->p`) must NOT be marked NOT_PROOF"
    );
    assert_eq!(
        p.name_flag(n_thm.0) & NAME_FLAG_NOT_PROOF,
        0,
        "Theorem must NOT be marked NOT_PROOF"
    );
    assert_eq!(
        p.name_flag(n_nat_rec.0) & NAME_FLAG_NOT_PROOF,
        0,
        "Recursor must NOT be marked NOT_PROOF (motive may target Prop)"
    );
    assert_eq!(
        p.name_flag(n_poly.0) & NAME_FLAG_NOT_PROOF,
        0,
        "Polymorphic BVar-returning axiom must NOT be marked NOT_PROOF"
    );

    // Structure `not_proof_fields` bitmask check: bit 0 (MyNat) set; bit 1 (MyTrue) & bit 2 (α) clear!
    let box_ind = p.ind(n_box.0).expect("MyBox inductive");
    assert_eq!(
        box_ind.not_proof_fields, 0b001,
        "only WHNF-rigid non-Prop field 0 (MyNat) may be marked not_proof"
    );
}

#[test]
fn v10_multi_lambda_beta_peel_with_captured_env_and_outer_bvar() {
    use crate::types::{BinderInfo, Decl, LevelId, LevelNode};

    let mut a = GlobalArena::new();
    let prop = a.intern_sort(LevelId::ZERO);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(nu));
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let nf = a.intern_name_str(NameId::ANONYMOUS, "f");
    let b0 = a.intern_bvar(0);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);
    let f_u = a.intern_const(nf, &[lu]);
    a.push_decl(Decl::Axiom {
        name: nf,
        level_params: Box::new([nu]),
        ty: prop,
        is_unsafe: false,
    });

    // Outer binder binds `y` (outermost captured env slot); inner 3-lambda body returns
    // `f.{u} y a c` (`App(App(App(f_u, b3), b2), b0)`), exercising:
    //  - 3-lambda peeling in `apply_lam_scope_span_v`
    //  - `BVar(idx >= peeled)` (`b3` -> captured `y` from outer env)
    //  - `OPEN_LEVELS` propagation from `f.{u}` under non-zero universe substitution `u := 1`
    //  - Direct `BVar(idx >= peeled)` body (`fun a b => y`)
    let app1 = a.intern_app(f_u, b3);
    let app2 = a.intern_app(app1, b2);
    let app3 = a.intern_app(app2, b0);
    let lam_c = a.intern_lam(nx, prop, app3, BinderInfo::Default);
    let lam_b = a.intern_lam(nx, prop, lam_c, BinderInfo::Default);
    let lam_a = a.intern_lam(nx, prop, lam_b, BinderInfo::Default);

    // Second multi-lambda whose body is directly `BVar(2)` (= captured outer `y` after peeling 2 lambdas).
    let lam_const2 = a.intern_lam(nx, prop, b2, BinderInfo::Default);
    let lam_const1 = a.intern_lam(nx, prop, lam_const2, BinderInfo::Default);
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let ns_shared = SharedNaturals::default();
    let mut c = Check::new(&view, Primitives::new(&view), &ns_shared);
    c.limit = owned.decls.len() as u32;

    let d_f = view.get(nf.0).expect("f decl");
    let l1 = c.h.levels.succ(0);
    let us1 = c.h.levels.lists.intern(&[l1]);
    let root_u1 = c.root(d_f.params, us1);
    let vy = c.v_local(10, 1);
    let va = c.v_local(11, 1);
    let vb = c.v_local(12, 1);
    let vc = c.v_local(13, 1);
    let env_y = c.push(root_u1, vy);

    let v_lam3 = c.eval(lam_a.0, env_y).unwrap();
    let app_full = c.apps(v_lam3, &[va, vb, vc]);
    let reduced = c.core(app_full).unwrap();
    let vf = c.v_const(nf.0, us1);
    let expected = c.apps(vf, &[vy, va, vc]);
    assert!(
        c.same_syntax(reduced, expected).unwrap(),
        "3-lambda peel with captured env and OPEN_LEVELS must reduce to f.{{1}} y a c"
    );

    let v_lam2 = c.eval(lam_const1.0, env_y).unwrap();
    let app_const = c.apps(v_lam2, &[va, vb]);
    let reduced_const = c.core(app_const).unwrap();
    assert_eq!(
        reduced_const, vy,
        "2-lambda peel returning outer BVar(2) must resolve directly to captured y"
    );
}

#[test]
fn v10_not_unit_like_val_keeps_str_and_bytes_eligible_for_unit_like_eta() {
    use crate::types::{
        ind_flags, BinderInfo, ConstructorInfo, Decl, InductiveInfo, LevelId, LevelNode,
        RecursorInfo, RecursorRule,
    };
    use crate::Val;

    // Under Lean 4.38 (`v320`) recursive `is_unit_like`, a custom prelude where `List` is a
    // 0-field structure (`has_eta = true`) makes `String` (`String.mk : List Char -> String`)
    // unit-like as well. Comparing `Val::Str("hello")` against `x : String` must NOT be
    // short-circuited by `not_unit_like_val`.
    let mut a = GlobalArena::new();
    a.format_version = Some(Box::from("3.2.0"));
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let n_u = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lvl_u = a.intern_level(LevelNode::Param(n_u));
    let lvl_u_succ = a.intern_level(LevelNode::Succ(lvl_u));
    let sort_u = a.intern_sort(lvl_u);
    let type_u = a.intern_sort(lvl_u_succ);
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);

    let n_nat = a.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_char = a.intern_name_str(NameId::ANONYMOUS, "Char");
    let n_list = a.intern_name_str(NameId::ANONYMOUS, "List");
    let n_list_nil = a.intern_name_str(n_list, "nil");
    let n_list_rec = a.intern_name_str(n_list, "rec");
    let n_str = a.intern_name_str(NameId::ANONYMOUS, "String");
    let n_str_mk = a.intern_name_str(n_str, "mk");
    let n_str_rec = a.intern_name_str(n_str, "rec");
    let n_x = a.intern_name_str(NameId::ANONYMOUS, "x");

    a.push_decl(Decl::Axiom {
        name: n_nat,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: n_char,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });

    // 0-field `structure List.{u} (α : Type u) : Type u | nil` with `HAS_ETA`.
    let list_ty = a.intern_forall(NameId::ANONYMOUS, type_u, type_u, BinderInfo::Default);
    let e_list_u = a.intern_const(n_list, &[lvl_u]);
    let list_b0 = a.intern_app(e_list_u, b0);
    let nil_ty = a.intern_forall(NameId::ANONYMOUS, type_u, list_b0, BinderInfo::Default);
    let e_list_nil_u = a.intern_const(n_list_nil, &[lvl_u]);
    let list_b1 = a.intern_app(e_list_u, b1);
    let list_b2 = a.intern_app(e_list_u, b2);
    let list_mot_ty = a.intern_forall(NameId::ANONYMOUS, list_b0, sort_u, BinderInfo::Default);
    let nil_b1 = a.intern_app(e_list_nil_u, b1);
    let list_min_ty = a.intern_app(b0, nil_b1);
    let list_ret = a.intern_app(b2, b0);
    let lr2 = a.intern_forall(NameId::ANONYMOUS, list_b2, list_ret, BinderInfo::Default);
    let lr1 = a.intern_forall(NameId::ANONYMOUS, list_min_ty, lr2, BinderInfo::Default);
    let lr0 = a.intern_forall(NameId::ANONYMOUS, list_mot_ty, lr1, BinderInfo::Implicit);
    let list_rec_ty = a.intern_forall(NameId::ANONYMOUS, type_u, lr0, BinderInfo::Implicit);
    let list_rhs2 = a.intern_lam(NameId::ANONYMOUS, list_min_ty, b0, BinderInfo::Default);
    let list_rhs1 = a.intern_lam(
        NameId::ANONYMOUS,
        list_mot_ty,
        list_rhs2,
        BinderInfo::Implicit,
    );
    let list_rhs = a.intern_lam(NameId::ANONYMOUS, type_u, list_rhs1, BinderInfo::Implicit);
    let _ = list_b1;
    a.set_ind_v320_flags(
        n_list,
        ind_flags::HAS_EXPLICIT_V320
            | ind_flags::HAS_PROJECTIONS
            | ind_flags::HAS_ETA
            | ind_flags::HAS_LARGE_ELIM,
    );
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_list,
            level_params: Box::new([n_u]),
            ty: list_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([n_list]),
            ctors: Box::new([n_list_nil]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_list_nil,
            level_params: Box::new([n_u]),
            ty: nil_ty,
            indep_ind: n_list,
            cidx: 0,
            num_params: 1,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_list_rec,
            level_params: Box::new([n_u]),
            ty: list_rec_ty,
            all: Box::new([n_list]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_list_nil,
                nfields: 0,
                rhs: list_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // 1-field `structure String : Type 0 | mk (data : List Char)` with `HAS_ETA`.
    let e_char = a.intern_const(n_char, &[]);
    let e_list_char = {
        let l0 = a.intern_const(n_list, &[LevelId::ZERO]);
        a.intern_app(l0, e_char)
    };
    let e_str = a.intern_const(n_str, &[]);
    let e_str_mk = a.intern_const(n_str_mk, &[]);
    let mk_ty = a.intern_forall(NameId::ANONYMOUS, e_list_char, e_str, BinderInfo::Default);
    let str_mot_ty = a.intern_forall(NameId::ANONYMOUS, e_str, sort_u, BinderInfo::Default);
    let mk_b0 = a.intern_app(e_str_mk, b0);
    let str_min_body = a.intern_app(b1, mk_b0);
    let str_min_ty = a.intern_forall(
        NameId::ANONYMOUS,
        e_list_char,
        str_min_body,
        BinderInfo::Default,
    );
    let str_ret = a.intern_app(b2, b0);
    let sr2 = a.intern_forall(NameId::ANONYMOUS, e_str, str_ret, BinderInfo::Default);
    let sr1 = a.intern_forall(NameId::ANONYMOUS, str_min_ty, sr2, BinderInfo::Default);
    let str_rec_ty = a.intern_forall(NameId::ANONYMOUS, str_mot_ty, sr1, BinderInfo::Implicit);
    let str_rhs_body = a.intern_app(b1, b0);
    let str_rhs1 = a.intern_lam(
        NameId::ANONYMOUS,
        e_list_char,
        str_rhs_body,
        BinderInfo::Default,
    );
    let str_rhs2 = a.intern_lam(NameId::ANONYMOUS, str_min_ty, str_rhs1, BinderInfo::Default);
    let str_rhs = a.intern_lam(
        NameId::ANONYMOUS,
        str_mot_ty,
        str_rhs2,
        BinderInfo::Implicit,
    );
    let _ = b3;
    a.set_ind_v320_flags(
        n_str,
        ind_flags::HAS_EXPLICIT_V320
            | ind_flags::HAS_PROJECTIONS
            | ind_flags::HAS_ETA
            | ind_flags::HAS_LARGE_ELIM,
    );
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_str,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_str]),
            ctors: Box::new([n_str_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_str_mk,
            level_params: Box::default(),
            ty: mk_ty,
            indep_ind: n_str,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_str_rec,
            level_params: Box::new([n_u]),
            ty: str_rec_ty,
            all: Box::new([n_str]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_str_mk,
                nfields: 1,
                rhs: str_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    a.push_decl(Decl::Axiom {
        name: n_x,
        level_params: Box::default(),
        ty: e_str,
        is_unsafe: false,
    });
    let lit_hello = a.intern_expr(ExprInput::LitStr("hello"));
    let e_x = a.intern_const(n_x, &[]);
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let ns_shared = SharedNaturals::default();
    let mut c = Check::new(&view, Primitives::new(&view), &ns_shared);
    c.limit = view.decls.len() as u32;

    let v_str = c.eval(lit_hello.0, 0).unwrap();
    let v_bytes = c.v(Val::Bytes(0));
    let v_nat = c.v(Val::Small(42));
    let v_x = c.eval(e_x.0, 0).unwrap();
    assert!(
        !c.not_unit_like_val(v_str),
        "Val::Str must remain eligible for extended unit-like eta"
    );
    assert!(
        !c.not_unit_like_val(v_bytes),
        "Val::Bytes must remain eligible for extended unit-like eta"
    );
    #[cfg(feature = "accel-vm")]
    assert!(
        c.not_unit_like_val(v_nat),
        "Val::Small (Nat, 2 ctors) is never unit-like"
    );
    #[cfg(not(feature = "accel-vm"))]
    let _ = v_nat;
    assert!(
        c.eq(v_str, v_x).unwrap(),
        "\"hello\" ≡ x must succeed via recursive unit-like eta when List is 0-field structure"
    );
}

#[test]
fn v11_rec_entry_major_and_type_ind_sort_arity_soundness() {
    use crate::source::{RecEntry, NAME_FLAG_REC, NAME_FLAG_STRUCT_CTOR, NAME_FLAG_TYPE_IND};
    use crate::types::{BinderInfo, Decl, DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

    #[cfg(target_pointer_width = "64")]
    assert_eq!(std::mem::size_of::<RecEntry>(), 64);

    let mut a = GlobalArena::new();
    let prop = a.intern_sort(LevelId::ZERO);
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(nu));
    let sort_u = a.intern_sort(lu);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);

    // 1. Multi-param indexed inductive + recursor to verify `RecEntry::major == params+motives+minors+indices`.
    let n_vec = a.intern_name_str(NameId::ANONYMOUS, "MyVec");
    let n_nil = a.intern_name_str(n_vec, "nil");
    let n_rec = a.intern_name_str(n_vec, "rec");
    let e_vec = a.intern_const(n_vec, &[]);
    let vec_inner = a.intern_forall(nx, prop, type0, BinderInfo::Default);
    let vec_ty = a.intern_forall(nx, type0, vec_inner, BinderInfo::Default);
    let b1 = a.intern_bvar(1);
    let vec_b1 = a.intern_app(e_vec, b1);
    let vec_b1_b0 = a.intern_app(vec_b1, b0);
    let nil_inner = a.intern_forall(nx, prop, vec_b1_b0, BinderInfo::Default);
    let nil_ty = a.intern_forall(nx, type0, nil_inner, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_vec,
            level_params: Box::new([]),
            ty: vec_ty,
            num_params: 1,
            num_indices: 1,
            all: Box::new([n_vec]),
            ctors: Box::new([n_nil]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_nil,
            level_params: Box::new([]),
            ty: nil_ty,
            indep_ind: n_vec,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_rec,
            level_params: Box::new([]),
            ty: prop,
            all: Box::new([n_vec]),
            num_params: 1,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([]),
            k: false,
            is_unsafe: false,
        }],
    );

    // 1b. Non-indexed 1-ctor structure `MyPair` to verify `NAME_FLAG_STRUCT_CTOR`.
    let n_pair = a.intern_name_str(NameId::ANONYMOUS, "MyPair");
    let n_pair_mk = a.intern_name_str(n_pair, "mk");
    let n_pair_rec = a.intern_name_str(n_pair, "rec");
    let e_pair = a.intern_const(n_pair, &[]);
    let pair_mk_ty = a.intern_forall(nx, prop, e_pair, BinderInfo::Default);
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_pair,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_pair]),
            ctors: Box::new([n_pair_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_pair_mk,
            level_params: Box::new([]),
            ty: pair_mk_ty,
            indep_ind: n_pair,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_pair_rec,
            level_params: Box::new([]),
            ty: prop,
            all: Box::new([n_pair]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([]),
            k: false,
            is_unsafe: false,
        }],
    );

    // 2. Positive: `def MySet (α : Type 0) : Type 0 := α -> Prop` (`Sort(1)` -> `NAME_FLAG_TYPE_IND`).
    let n_set = a.intern_name_str(NameId::ANONYMOUS, "MySet");
    let set_ty = a.intern_forall(nx, type0, type0, BinderInfo::Default);
    let set_body = a.intern_forall(nx, b0, prop, BinderInfo::Default);
    let set_val = a.intern_lam(nx, type0, set_body, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_set,
        level_params: Box::new([]),
        ty: set_ty,
        val: set_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([n_set]),
    });

    // 3. Negative (soundness critical!): `def MyPred (α : Type 0) : Prop := True`-like `Prop`-returning Def.
    let n_true = a.intern_name_str(NameId::ANONYMOUS, "MyTrue");
    a.push_decl(Decl::Axiom {
        name: n_true,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    let e_true = a.intern_const(n_true, &[]);
    let n_pred = a.intern_name_str(NameId::ANONYMOUS, "MyPred");
    let pred_ty = a.intern_forall(nx, type0, prop, BinderInfo::Default);
    let pred_val = a.intern_lam(nx, type0, e_true, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_pred,
        level_params: Box::new([]),
        ty: pred_ty,
        val: pred_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_pred]),
    });

    // 4. Negative (soundness critical!): universe-polymorphic `def PolySort.{u} (α : Sort u) : Sort u := α`
    //    can instantiate `u := 0` (`Prop`), so it MUST NOT receive `NAME_FLAG_TYPE_IND`!
    let n_poly = a.intern_name_str(NameId::ANONYMOUS, "PolySort");
    let poly_ty = a.intern_forall(nx, sort_u, sort_u, BinderInfo::Default);
    let poly_val = a.intern_lam(nx, sort_u, b0, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_poly,
        level_params: Box::new([nu]),
        ty: poly_ty,
        val: poly_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_poly]),
    });

    // 5. Negative: `BVar`-returning `def IdType (T : Type 0) (x : T) : T := x` and `Thm`.
    let n_id = a.intern_name_str(NameId::ANONYMOUS, "IdType");
    let id_inner = a.intern_forall(nx, b0, b1, BinderInfo::Default);
    let id_ty = a.intern_forall(nx, type0, id_inner, BinderInfo::Default);
    let id_val_inner = a.intern_lam(nx, b0, b0, BinderInfo::Default);
    let id_val = a.intern_lam(nx, type0, id_val_inner, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_id,
        level_params: Box::new([]),
        ty: id_ty,
        val: id_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_id]),
    });
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&a);

    let rec = owned
        .recs
        .iter()
        .find(|r| r.name == n_rec.0)
        .expect("MyVec.rec");
    assert_eq!(rec.major, 4);
    assert_eq!(rec.checked_major(), Some(4));
    assert_ne!(p.name_flag(n_rec.0) & NAME_FLAG_REC, 0);
    assert_eq!(
        p.name_flag(n_nil.0) & NAME_FLAG_STRUCT_CTOR,
        0,
        "indexed inductive constructor must NOT receive NAME_FLAG_STRUCT_CTOR"
    );
    assert_ne!(
        p.name_flag(n_pair_mk.0) & NAME_FLAG_STRUCT_CTOR,
        0,
        "0-index 1-ctor structure constructor must receive NAME_FLAG_STRUCT_CTOR"
    );

    // Broadened `NAME_FLAG_TYPE_IND` positive & soundness-critical negative checks.
    assert_ne!(
        p.name_flag(n_set.0) & NAME_FLAG_TYPE_IND,
        0,
        "Sort(1)-returning Def (`MySet : Type 0 -> Type 0`) must receive NAME_FLAG_TYPE_IND"
    );
    assert_eq!(
        p.name_flag(n_pred.0) & NAME_FLAG_TYPE_IND,
        0,
        "Prop-returning Def (`MyPred : Type 0 -> Prop`) must NOT receive NAME_FLAG_TYPE_IND"
    );
    assert_eq!(
        p.name_flag(n_poly.0) & NAME_FLAG_TYPE_IND,
        0,
        "Universe-poly `Sort u`-returning Def must NOT receive NAME_FLAG_TYPE_IND (u may be 0)"
    );
    assert_eq!(
        p.name_flag(n_id.0) & NAME_FLAG_TYPE_IND,
        0,
        "BVar-returning Def must NOT receive NAME_FLAG_TYPE_IND"
    );

    // Verify proof irrelevance still holds for locals of `MyPred Prop` and `PolySort.{0} MyTrue`,
    // while two distinct locals of `MySet Prop` are NOT equal.
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);
    c.limit = owned.decls.len() as u32;
    let v_pred = c.v_const(n_pred.0, 0);
    let ty_pred = c.reg1(v_pred, 1);
    let p1 = c.v_local(100, ty_pred);
    let p2 = c.v_local(101, ty_pred);
    assert!(
        c.eq(p1, p2).unwrap(),
        "proof irrelevance must still equate distinct locals of Prop-returning Def `MyPred Prop`"
    );

    let l0_list = c.h.levels.lists.intern(&[0]);
    let v_poly0 = c.v_const(n_poly.0, l0_list);
    let v_true = c.v_const(n_true.0, 0);
    let ty_poly0 = c.reg1(v_poly0, v_true);
    let q1 = c.v_local(102, ty_poly0);
    let q2 = c.v_local(103, ty_poly0);
    assert!(
        c.eq(q1, q2).unwrap(),
        "proof irrelevance must still equate distinct locals of `PolySort.{{0}} MyTrue`"
    );

    let v_set = c.v_const(n_set.0, 0);
    let ty_set = c.reg1(v_set, 1);
    let s1 = c.v_local(104, ty_set);
    let s2 = c.v_local(105, ty_set);
    assert!(
        !c.eq(s1, s2).unwrap(),
        "distinct locals of `MySet Prop : Type 0` must not be equated"
    );
}

#[test]
fn v11_eq_path_spill_nested_and_unwind_invariants() {
    use crate::types::{Decl, DefinitionSafety, LevelId, ReducibilityHints};

    let mut a = GlobalArena::new();
    let prop = a.intern_sort(LevelId::ZERO);
    let n_base = a.intern_name_str(NameId::ANONYMOUS, "base");
    let n_other = a.intern_name_str(NameId::ANONYMOUS, "other");
    a.push_decl(Decl::Axiom {
        name: n_base,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: n_other,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    // Chain 8 transparent definitions `d0 -> d1 -> ... -> d7 -> base` so `compare_opt`
    // exceeds inline `(path0, path1)` and spills into `Heap::eq_path_spill`.
    let mut prev = a.intern_const(n_base, &[]);
    let mut names = Vec::new();
    for i in 0..8u32 {
        let nm = a.intern_name_str(NameId::ANONYMOUS, &format!("d{i}"));
        a.push_decl(Decl::Definition {
            name: nm,
            level_params: Box::new([]),
            ty: prop,
            val: prev,
            hints: ReducibilityHints::Regular(i + 1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nm]),
        });
        prev = a.intern_const(nm, &[]);
        names.push(nm);
    }
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&a);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);
    c.limit = owned.decls.len() as u32;

    let v_top = c.v_const(names[7].0, 0);
    let v_base = c.v_const(n_base.0, 0);

    // 1. Equal deep chain -> `Ok(true)` and `eq_path_spill` cleanly unwound.
    assert!(c.eq(v_top, v_base).unwrap());
    assert!(c.h.eq_path_spill.is_empty());

    // 2. Unequal deep chain -> `Ok(false)` and `eq_path_spill` cleanly unwound.
    let mut c2 = Check::new(&p, Primitives::new(&p), &ns);
    c2.limit = owned.decls.len() as u32;
    let v_top2 = c2.v_const(names[7].0, 0);
    let v_other2 = c2.v_const(n_other.0, 0);
    assert!(!c2.eq(v_top2, v_other2).unwrap());
    assert!(c2.h.eq_path_spill.is_empty());

    // 3. Budget exhaustion mid-spill -> `Err(...)` and `eq_path_spill` still unwound cleanly.
    let mut c3 = Check::new(&p, Primitives::new(&p), &ns);
    c3.limit = owned.decls.len() as u32;
    let v_top3 = c3.v_const(names[7].0, 0);
    let v_other3 = c3.v_const(n_other.0, 0);
    c3.budget = 5;
    assert!(c3.compare(v_top3, v_other3).is_err());
    assert!(c3.h.eq_path_spill.is_empty());
}

#[test]
fn v11_capture_fast8_8step_masks_sparse_and_env_of_small() {
    use crate::types::{BinderInfo, LevelId};

    let mut a = GlobalArena::new();
    let prop = a.intern_sort(LevelId::ZERO);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");

    // 1. Binder body using free BVars (1-indexed in body -> 0-indexed env slots) across
    //    8-step mask boundaries: env slots {0, 4, 7, 8, 15, 16, 23, 28}.
    let env_slots_29 = [0u32, 4, 7, 8, 15, 16, 23, 28];
    let mut body_29 = a.intern_bvar(env_slots_29[0] + 1);
    for &s in &env_slots_29[1..] {
        let bv = a.intern_bvar(s + 1);
        body_29 = a.intern_app(body_29, bv);
    }

    // 2. Sparse binder body (> 60 BVars): references env slots {0, 9, 64} (body BVars 1, 10, 65).
    let bv1 = a.intern_bvar(1);
    let bv10 = a.intern_bvar(10);
    let bv65 = a.intern_bvar(65);
    let sp_a = a.intern_app(bv65, bv10);
    let body_sparse = a.intern_app(sp_a, bv1);

    // 3. Open structurally-identical 4-var lambdas to exercise `eval_open_binder_v` + `env_of_small`.
    let bv2 = a.intern_bvar(2);
    let bv3 = a.intern_bvar(3);
    let bv4 = a.intern_bvar(4);
    let ab1 = a.intern_app(bv4, bv3);
    let ab2 = a.intern_app(ab1, bv2);
    let open_body_a = a.intern_app(ab2, bv1);
    let open_lam_a = a.intern_lam(nx, prop, open_body_a, BinderInfo::Default);
    let bb1 = a.intern_app(bv4, bv3);
    let bb2 = a.intern_app(bb1, bv2);
    let open_body_b = a.intern_app(bb2, bv1);
    let open_lam_b = a.intern_lam(nx, prop, open_body_b, BinderInfo::Default);
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&a);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);

    // Build an env of depth 66 with distinct Small values.
    let mut envs = vec![0u32];
    for i in 1..=66u64 {
        let v = c.v(Val::Small(1000 + i));
        let next = c.push(*envs.last().unwrap(), v);
        envs.push(next);
    }

    // Capture `body_29` under depth 29 (exact) and depth 66 (trim), verifying all captured slots.
    for depth in [29usize, 66usize] {
        let scope = c.capture(body_29.0, envs[depth]).unwrap();
        for &s in &env_slots_29 {
            let expected = c.slot(envs[depth], s).unwrap();
            let got = c.slot(scope.1, s).unwrap();
            assert_eq!(got, expected, "depth={depth} slot={s}");
        }
        // Unreferenced slot must be padded with `1`.
        assert_eq!(c.slot(scope.1, 1).unwrap(), 1);
        assert_eq!(c.slot(scope.1, 12).unwrap(), 1);
    }
    // Escaping BVar check on `capture_mask_u32` (depth 20 < 29 -> LOOSE_BVAR).
    assert!(c.capture(body_29.0, envs[20]).is_err());

    // Capture `body_sparse` under depth 66 -> exercises 8-step `out8` + `pad` in `capture_sparse`.
    let sp_scope = c.capture(body_sparse.0, envs[66]).unwrap();
    for &s in &[0u32, 9, 64] {
        assert_eq!(
            c.slot(sp_scope.1, s).unwrap(),
            c.slot(envs[66], s).unwrap(),
            "sparse slot={s}"
        );
    }
    assert_eq!(c.slot(sp_scope.1, 5).unwrap(), 1);
    assert!(c.capture(body_sparse.0, envs[40]).is_err());

    // Exercise `eval_open_binder_v` + `env_of_small` across two identical 4-var open lambdas.
    let va = c.eval(open_lam_a.0, envs[6]).unwrap();
    let vb = c.eval(open_lam_b.0, envs[6]).unwrap();
    assert_eq!(va, vb);
}

#[test]
fn v11_const_reg1_reg2_caches_canonicality_and_clear_invalidation() {
    use crate::types::{Decl, LevelId};

    let mut a = GlobalArena::new();
    let prop = a.intern_sort(LevelId::ZERO);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let nf = a.intern_name_str(NameId::ANONYMOUS, "F");
    let ng = a.intern_name_str(NameId::ANONYMOUS, "G");
    a.push_decl(Decl::Axiom {
        name: nf,
        level_params: Box::new([nu]),
        ty: prop,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: ng,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    a.finalize_readonly();

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let p = owned.view(&a);
    let ns = SharedNaturals::default();
    let mut c = Check::new(&p, Primitives::new(&p), &ns);
    c.limit = owned.decls.len() as u32;

    let l1 = c.h.levels.succ(0);
    let us1 = c.h.levels.lists.intern(&[l1]);

    // 1. `v_const` cache hit & canonicality parity with `v(Val::Const(..))`.
    let c_f0_a = c.v_const(nf.0, 0);
    let c_f0_b = c.v_const(nf.0, 0);
    let c_f0_v = c.v(Val::Const(nf.0, 0));
    assert_eq!(c_f0_a, c_f0_b);
    assert_eq!(c_f0_a, c_f0_v);

    let c_f1_a = c.v_const(nf.0, us1);
    let c_f1_b = c.v_const(nf.0, us1);
    assert_eq!(c_f1_a, c_f1_b);
    assert_ne!(c_f1_a, c_f0_a);

    // 2. `reg1` and `reg2` cache hit & canonicality parity with `apps`/`reg`.
    let x0 = c.v(Val::Small(7));
    let x1 = c.v(Val::Small(9));
    let r1_a = c.reg1(c_f0_a, x0);
    let r1_b = c.reg1(c_f0_a, x0);
    let r1_generic = c.reg(c_f0_a, &[x0]);
    assert_eq!(r1_a, r1_b);
    assert_eq!(r1_a, r1_generic);

    let r2_a = c.reg2(c_f0_a, x0, x1);
    let r2_b = c.reg2(c_f0_a, x0, x1);
    let r2_generic = c.reg(c_f0_a, &[x0, x1]);
    assert_eq!(r2_a, r2_b);
    assert_eq!(r2_a, r2_generic);

    // 3. `Heap::clear()` must invalidate `const_cache`, `reg1_cache`, and `reg2_cache`:
    //    allocating different values first shifts IDs, proving no stale pre-clear IDs leak.
    c.h.clear();
    let _pad_a = c.v(Val::Small(111));
    let _pad_b = c.v(Val::Small(222));
    let _pad_c = c.v(Val::Small(333));
    let c_g_new = c.v_const(ng.0, 0);
    let c_f0_new = c.v_const(nf.0, 0);
    assert_ne!(
        c_f0_new, c_f0_a,
        "const_cache must not return stale pre-clear ID"
    );
    assert_eq!(c.node(c_f0_new), Val::Const(nf.0, 0));
    assert_eq!(c.node(c_g_new), Val::Const(ng.0, 0));

    let x0_new = c.v(Val::Small(7));
    let x1_new = c.v(Val::Small(9));
    let r1_new = c.reg1(c_f0_new, x0_new);
    assert_eq!(c.head(r1_new), c_f0_new);
    assert_eq!(c.slice(r1_new), &[x0_new]);
    let r2_new = c.reg2(c_f0_new, x0_new, x1_new);
    assert_eq!(c.head(r2_new), c_f0_new);
    assert_eq!(c.slice(r2_new), &[x0_new, x1_new]);

    // 4. `clear_for_reuse()` and `clear_for_new_program()` must drop the 768 KiB lazy caches
    //    so idle / wave-reused workers do not pin cache memory or redundantly fill them.
    assert!(c.h.const_cache.is_some());
    assert!(c.h.reg1_cache.is_some());
    assert!(c.h.reg2_cache.is_some());

    c.h.clear_for_reuse();
    assert!(c.h.const_cache.is_none());
    assert!(c.h.reg1_cache.is_none());
    assert!(c.h.reg2_cache.is_none());

    let c_f0_r = c.v_const(nf.0, 0);
    let x0_r = c.v(Val::Small(7));
    let x1_r = c.v(Val::Small(9));
    assert_eq!(c.reg1(c_f0_r, x0_r), c.reg(c_f0_r, &[x0_r]));
    assert_eq!(c.reg2(c_f0_r, x0_r, x1_r), c.reg(c_f0_r, &[x0_r, x1_r]));
    assert!(c.h.const_cache.is_some());
    assert!(c.h.reg1_cache.is_some());
    assert!(c.h.reg2_cache.is_some());

    c.h.clear_for_new_program();
    assert!(c.h.const_cache.is_none());
    assert!(c.h.reg1_cache.is_none());
    assert!(c.h.reg2_cache.is_none());
}

#[test]
fn issue511_quot_lift_and_ind_distinguishable_trailing_args_core() {
    use crate::types::{
        BinderInfo, ConstructorInfo, DefinitionSafety, InductiveInfo, LevelId, LevelNode, QuotKind,
        RecursorInfo, RecursorRule, ReducibilityHints,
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

    // 1. Canonical Eq (required by Quot)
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

    // 2. Checked Quot, Quot.mk, Quot.lift, Quot.ind
    let quot_n = a.intern_name_str(NameId::ANONYMOUS, "Quot");
    let quot_mk_n = a.intern_name_str(quot_n, "mk");
    let quot_lift_n = a.intern_name_str(quot_n, "lift");
    let quot_ind_n = a.intern_name_str(quot_n, "ind");
    let rel_ty = {
        let t = a.intern_forall(nx, b1, prop, BinderInfo::Default);
        a.intern_forall(nx, b0, t, BinderInfo::Default)
    };
    let quot_ty = {
        let t = a.intern_forall(nx, rel_ty, sort_u, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    let quot_u = a.intern_const(quot_n, &[lu]);
    let quot_mk_u = a.intern_const(quot_mk_n, &[lu]);
    let eq_v = a.intern_const(eq_n, &[lv]);
    let quot_mk_ty = {
        let q1 = a.intern_app(quot_u, b2);
        let q2 = a.intern_app(q1, b1);
        let t = a.intern_forall(nx, b1, q2, BinderInfo::Default);
        let t = a.intern_forall(nx, rel_ty, t, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Default)
    };
    let quot_lift_ty = {
        // forall (a : Sort u) (r : a -> a -> Prop) (b : Sort v) (f : a -> b)
        //   (h : forall (x y : a), r x y -> Eq.{v} b (f x) (f y)) (q : Quot.{u} a r), b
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
    let quot_ind_ty = {
        // forall (a : Sort u) (r : a -> a -> Prop) (B : Quot.{u} a r -> Prop)
        //   (h : forall (x : a), B (Quot.mk.{u} a r x)) (q : Quot.{u} a r), B q
        let q_ar_2 = {
            let q1 = a.intern_app(quot_u, b1);
            a.intern_app(q1, b0)
        };
        let pred_ty = a.intern_forall(nx, q_ar_2, prop, BinderInfo::Default);
        let h_ty = {
            let mk1 = a.intern_app(quot_mk_u, b3);
            let mk2 = a.intern_app(mk1, b2);
            let mk3 = a.intern_app(mk2, b0);
            let app_b = a.intern_app(b1, mk3);
            a.intern_forall(nx, b2, app_b, BinderInfo::Default)
        };
        let q_ar_4 = {
            let q1 = a.intern_app(quot_u, b3);
            a.intern_app(q1, b2)
        };
        let ret = a.intern_app(b2, b0);
        let t = a.intern_forall(nx, q_ar_4, ret, BinderInfo::Default);
        let t = a.intern_forall(nx, h_ty, t, BinderInfo::Default);
        let t = a.intern_forall(nx, pred_ty, t, BinderInfo::Default);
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

    // 3. Axioms and transparent wrapper for testing Quot.ind and Quot.lift
    let n_a = a.intern_name_str(NameId::ANONYMOUS, "A");
    let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
    let n_rep = a.intern_name_str(NameId::ANONYMOUS, "a_rep");
    let n_a1 = a.intern_name_str(NameId::ANONYMOUS, "a1");
    let n_a2 = a.intern_name_str(NameId::ANONYMOUS, "a2");
    let n_p1 = a.intern_name_str(NameId::ANONYMOUS, "p_pf");
    let n_p2 = a.intern_name_str(NameId::ANONYMOUS, "q_pf");
    let n_hind = a.intern_name_str(NameId::ANONYMOUS, "h_ind");
    let n_hlift = a.intern_name_str(NameId::ANONYMOUS, "h_lift");
    let n_qneut = a.intern_name_str(NameId::ANONYMOUS, "q_neutral");
    let n_wrap = a.intern_name_str(NameId::ANONYMOUS, "wrap_mk");

    let c_a = a.intern_const(n_a, &[]);
    let c_p = a.intern_const(n_p, &[]);
    let c_rep = a.intern_const(n_rep, &[]);
    let c_a1 = a.intern_const(n_a1, &[]);
    let c_a2 = a.intern_const(n_a2, &[]);
    let c_p1 = a.intern_const(n_p1, &[]);
    let c_p2 = a.intern_const(n_p2, &[]);
    let c_hind = a.intern_const(n_hind, &[]);
    let c_hlift = a.intern_const(n_hlift, &[]);
    let c_qneut = a.intern_const(n_qneut, &[]);
    let c_wrap = a.intern_const(n_wrap, &[]);

    let p_to_p = a.intern_forall(nx, c_p, c_p, BinderInfo::Default);
    let p_to_p_to_p = a.intern_forall(nx, c_p, p_to_p, BinderInfo::Default);
    let hind_ty = a.intern_forall(nx, c_a, p_to_p_to_p, BinderInfo::Default);

    let a_to_a = a.intern_forall(nx, c_a, c_a, BinderInfo::Default);
    let a_to_a_to_a = a.intern_forall(nx, c_a, a_to_a, BinderInfo::Default);
    let hlift_ty = a.intern_forall(nx, c_a, a_to_a_to_a, BinderInfo::Default);

    let eq_a = {
        let e = a.intern_const(eq_n, &[l1]);
        a.intern_app(e, c_a)
    };
    let quot_a_eq = {
        let q = a.intern_const(quot_n, &[l1]);
        let q1 = a.intern_app(q, c_a);
        a.intern_app(q1, eq_a)
    };
    let mk_rep = {
        let mk = a.intern_const(quot_mk_n, &[l1]);
        let m1 = a.intern_app(mk, c_a);
        let m2 = a.intern_app(m1, eq_a);
        a.intern_app(m2, c_rep)
    };

    for (name, ty) in [
        (n_a, type0),
        (n_p, prop),
        (n_rep, c_a),
        (n_a1, c_a),
        (n_a2, c_a),
        (n_p1, c_p),
        (n_p2, c_p),
        (n_hind, hind_ty),
        (n_hlift, hlift_ty),
        (n_qneut, quot_a_eq),
    ] {
        a.push_decl(Decl::Axiom {
            name,
            level_params: Box::default(),
            ty,
            is_unsafe: false,
        });
    }
    a.push_decl(Decl::Definition {
        name: n_wrap,
        level_params: Box::default(),
        ty: quot_a_eq,
        val: mk_rep,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([n_wrap]),
    });

    // Respect proof for `Quot.lift`:
    // `resp := fun (x y : A) (h : Eq A x y) =>
    //    Eq.rec.{0, 1} A x (fun z _ => Eq.{1} (A -> A -> A) (h_lift x) (h_lift z))
    //      (Eq.refl.{1} (A -> A -> A) (h_lift x)) y h`
    let resp_expr = {
        let eq_rec_01 = a.intern_const(eq_rec_n, &[l0, l1]);
        let eq_1 = a.intern_const(eq_n, &[l1]);
        let refl_1 = a.intern_const(eq_refl_n, &[l1]);
        // Inside `fun (x y : A) (h : Eq A x y) => ...`: x=b2, y=b1, h=b0
        let eq_a_x_y = {
            let e1 = a.intern_app(eq_a, b1);
            a.intern_app(e1, b0)
        };
        // Motive: `fun (z : A) (_ : Eq A x z) => Eq (A->A->A) (h_lift x) (h_lift z)`
        // Inside motive: x=b4, z=b1, _=b0
        let eq_a_x_z = {
            let e1 = a.intern_app(eq_a, b3);
            a.intern_app(e1, b0)
        };
        let mot_body = {
            let fx = a.intern_app(c_hlift, b4);
            let fz = a.intern_app(c_hlift, b1);
            let e1 = a.intern_app(eq_1, a_to_a_to_a);
            let e2 = a.intern_app(e1, fx);
            a.intern_app(e2, fz)
        };
        let mot = {
            let t = a.intern_lam(nx, eq_a_x_z, mot_body, BinderInfo::Default);
            a.intern_lam(nx, c_a, t, BinderInfo::Default)
        };
        let minor = {
            let fx = a.intern_app(c_hlift, b2);
            let r1 = a.intern_app(refl_1, a_to_a_to_a);
            a.intern_app(r1, fx)
        };
        let r1 = a.intern_app(eq_rec_01, c_a);
        let r2 = a.intern_app(r1, b2);
        let r3 = a.intern_app(r2, mot);
        let r4 = a.intern_app(r3, minor);
        let r5 = a.intern_app(r4, b1);
        let r6 = a.intern_app(r5, b0);
        let t = a.intern_lam(nx, eq_a_x_y, r6, BinderInfo::Default);
        let t = a.intern_lam(nx, c_a, t, BinderInfo::Default);
        a.intern_lam(nx, c_a, t, BinderInfo::Default)
    };

    let ind_motive = a.intern_lam(nx, quot_a_eq, p_to_p_to_p, BinderInfo::Default);
    let ind_const = a.intern_const(quot_ind_n, &[l1]);
    let lift_const = a.intern_const(quot_lift_n, &[l1, l1]);

    // Build all Quot.ind test expressions (0 trailing, 2 trailing, direct/wrapped/neutral/missing)
    let mk_ind = |a: &mut GlobalArena,
                  major: Option<crate::types::ExprId>,
                  extra: &[crate::types::ExprId]| {
        let mut e = a.intern_app(ind_const, c_a);
        e = a.intern_app(e, eq_a);
        e = a.intern_app(e, ind_motive);
        e = a.intern_app(e, c_hind);
        if let Some(m) = major {
            e = a.intern_app(e, m);
        }
        for &arg in extra {
            e = a.intern_app(e, arg);
        }
        e
    };
    let ind_mk_0 = mk_ind(&mut a, Some(mk_rep), &[]);
    let ind_mk_2 = mk_ind(&mut a, Some(mk_rep), &[c_p1, c_p2]);
    let ind_wrap_2 = mk_ind(&mut a, Some(c_wrap), &[c_p1, c_p2]);
    let ind_neut_2 = mk_ind(&mut a, Some(c_qneut), &[c_p1, c_p2]);
    let ind_missing = mk_ind(&mut a, None, &[]);

    let exp_ind_0 = a.intern_app(c_hind, c_rep);
    let exp_ind_pq = {
        let t = a.intern_app(exp_ind_0, c_p1);
        a.intern_app(t, c_p2)
    };
    let exp_ind_qp = {
        let t = a.intern_app(exp_ind_0, c_p2);
        a.intern_app(t, c_p1)
    };

    // Build all Quot.lift test expressions (0 trailing, 2 trailing, direct/wrapped/neutral/missing)
    let mk_lift = |a: &mut GlobalArena,
                   major: Option<crate::types::ExprId>,
                   extra: &[crate::types::ExprId]| {
        let mut e = a.intern_app(lift_const, c_a);
        e = a.intern_app(e, eq_a);
        e = a.intern_app(e, a_to_a_to_a);
        e = a.intern_app(e, c_hlift);
        e = a.intern_app(e, resp_expr);
        if let Some(m) = major {
            e = a.intern_app(e, m);
        }
        for &arg in extra {
            e = a.intern_app(e, arg);
        }
        e
    };
    let lift_mk_0 = mk_lift(&mut a, Some(mk_rep), &[]);
    let lift_mk_2 = mk_lift(&mut a, Some(mk_rep), &[c_a1, c_a2]);
    let lift_wrap_2 = mk_lift(&mut a, Some(c_wrap), &[c_a1, c_a2]);
    let lift_neut_2 = mk_lift(&mut a, Some(c_qneut), &[c_a1, c_a2]);
    let lift_missing = mk_lift(&mut a, None, &[]);

    let exp_lift_0 = a.intern_app(c_hlift, c_rep);
    let exp_lift_12 = {
        let t = a.intern_app(exp_lift_0, c_a1);
        a.intern_app(t, c_a2)
    };
    let exp_lift_21 = {
        let t = a.intern_app(exp_lift_0, c_a2);
        a.intern_app(t, c_a1)
    };
    let exp_lift_wrong_rep = {
        let t = a.intern_app(c_hlift, c_a1);
        let t = a.intern_app(t, c_rep);
        a.intern_app(t, c_a2)
    };

    a.finalize_readonly();

    // First verify the entire signature environment passes full kernel verification!
    let (outcome, _) = crate::check_arena_v2(&a, crate::decl::CheckConfig::default());
    assert!(
        matches!(outcome, crate::types::KernelOutcome::Accepted),
        "Quot.lift/Quot.ind fixture arena must pass full kernel check, got {outcome:?}"
    );

    let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
    let view = owned.view(&a);
    let nats = SharedNaturals::default();
    let mut c = Check::new(&view, Primitives::new(&view), &nats);
    c.limit = view.decls.len() as u32;

    let ty_p = c.eval(c_p.0, 0).unwrap();
    let ty_a = c.eval(c_a.0, 0).unwrap();
    let ty_ppp = c.eval(p_to_p_to_p.0, 0).unwrap();
    let ty_aaa = c.eval(a_to_a_to_a.0, 0).unwrap();

    // Check types of every term before testing `Check::core` + `same_syntax`.
    for (expr, expected_ty, label) in [
        (ind_mk_0, ty_ppp, "ind_mk_0"),
        (ind_mk_2, ty_p, "ind_mk_2"),
        (ind_wrap_2, ty_p, "ind_wrap_2"),
        (ind_neut_2, ty_p, "ind_neut_2"),
        (lift_mk_0, ty_aaa, "lift_mk_0"),
        (lift_mk_2, ty_a, "lift_mk_2"),
        (lift_wrap_2, ty_a, "lift_wrap_2"),
        (lift_neut_2, ty_a, "lift_neut_2"),
    ] {
        let val = c.eval(expr.0, 0).unwrap();
        let inferred = c
            .infer(val)
            .unwrap_or_else(|e| panic!("infer failed for {label}: {e:?}"));
        assert!(
            c.eq(inferred, expected_ty).unwrap(),
            "inferred type mismatch for {label}"
        );
    }

    let v_exp_ind_0 = c.eval(exp_ind_0.0, 0).unwrap();
    let v_exp_ind_pq = c.eval(exp_ind_pq.0, 0).unwrap();
    let v_exp_ind_qp = c.eval(exp_ind_qp.0, 0).unwrap();

    // Quot.ind (0 trailing, 2 trailing direct & wrapped, neutral & missing stay unreduced)
    let v_ind_0 = c.eval(ind_mk_0.0, 0).unwrap();
    let r_ind_0 = c.core(v_ind_0).unwrap();
    assert!(c.same_syntax(r_ind_0, v_exp_ind_0).unwrap());

    for (expr, label) in [(ind_mk_2, "ind_mk_2"), (ind_wrap_2, "ind_wrap_2")] {
        let v = c.eval(expr.0, 0).unwrap();
        let r = c.core(v).unwrap();
        assert!(
            c.same_syntax(r, v_exp_ind_pq).unwrap(),
            "{label}: core reduction must produce `h_ind a_rep p_pf q_pf`"
        );
        assert!(
            !c.same_syntax(r, v_exp_ind_qp).unwrap(),
            "{label}: same_syntax must distinguish `(p_pf, q_pf)` from `(q_pf, p_pf)` despite Prop irrelevance"
        );
    }
    let v_ind_neut = c.eval(ind_neut_2.0, 0).unwrap();
    let r_ind_neut = c.core(v_ind_neut).unwrap();
    assert!(c.same_syntax(r_ind_neut, v_ind_neut).unwrap());
    let v_ind_miss = c.eval(ind_missing.0, 0).unwrap();
    let r_ind_miss = c.core(v_ind_miss).unwrap();
    assert!(c.same_syntax(r_ind_miss, v_ind_miss).unwrap());

    let v_exp_lift_0 = c.eval(exp_lift_0.0, 0).unwrap();
    let v_exp_lift_12 = c.eval(exp_lift_12.0, 0).unwrap();
    let v_exp_lift_21 = c.eval(exp_lift_21.0, 0).unwrap();
    let v_exp_lift_wrong = c.eval(exp_lift_wrong_rep.0, 0).unwrap();

    // Quot.lift (0 trailing, 2 trailing direct & wrapped, neutral & missing stay unreduced)
    let v_lift_0 = c.eval(lift_mk_0.0, 0).unwrap();
    let r_lift_0 = c.core(v_lift_0).unwrap();
    assert!(c.same_syntax(r_lift_0, v_exp_lift_0).unwrap());

    for (expr, label) in [(lift_mk_2, "lift_mk_2"), (lift_wrap_2, "lift_wrap_2")] {
        let v = c.eval(expr.0, 0).unwrap();
        let r = c.core(v).unwrap();
        assert!(
            c.same_syntax(r, v_exp_lift_12).unwrap(),
            "{label}: core reduction must produce `h_lift a_rep a1 a2`"
        );
        assert!(
            !c.same_syntax(r, v_exp_lift_21).unwrap(),
            "{label}: trailing arguments must preserve exact order `(a1, a2)`"
        );
        assert!(
            !c.same_syntax(r, v_exp_lift_wrong).unwrap(),
            "{label}: representative must precede trailing arguments"
        );
    }
    let v_lift_neut = c.eval(lift_neut_2.0, 0).unwrap();
    let r_lift_neut = c.core(v_lift_neut).unwrap();
    assert!(c.same_syntax(r_lift_neut, v_lift_neut).unwrap());
    let v_lift_miss = c.eval(lift_missing.0, 0).unwrap();
    let r_lift_miss = c.core(v_lift_miss).unwrap();
    assert!(c.same_syntax(r_lift_miss, v_lift_miss).unwrap());
}

#[test]
fn v2_session_rejects_mid_session_v320_format_version_flip() {
    use crate::types::LevelId;
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let n_a = arena.intern_name_str(NameId::ANONYMOUS, "Wave0Ax");
    arena.push_decl(Decl::Axiom {
        name: n_a,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    let mut session = V2Session::new(CheckConfig {
        num_threads: 1,
        ..CheckConfig::default()
    });
    assert!(matches!(
        session.verify_wave_durable(&arena, 0),
        KernelOutcome::Accepted
    ));

    // Flip `format_version` to "3.2.0" mid-session before Wave 1: TCB must reject so
    // retained wave-reused `proj_def_cache` entries from Wave 0 cannot bypass v320 guards.
    arena.format_version = Some(Box::from("3.2.0"));
    let n_b = arena.intern_name_str(NameId::ANONYMOUS, "Wave1Ax");
    arena.push_decl(Decl::Axiom {
        name: n_b,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    let out = session.verify_wave_durable(&arena, 1);
    assert!(
        matches!(out, KernelOutcome::Rejected(ref e) if e.code == "FORMAT_VERSION_MISMATCH"),
        "expected FORMAT_VERSION_MISMATCH on mid-session v320 flip, got {out:?}"
    );
}
