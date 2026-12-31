use fast_lean_kernel::{
    arena::intern::GlobalArena,
    kernel::{decl::CheckConfig, CheckPolicy, LocalCtx, V2Session},
    types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, LevelId,
        LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    },
};

struct TestArena {
    arena: GlobalArena,
    c0: ExprId,
    const_fn: ExprId,
    d_last: ExprId,
    nat_succ: ExprId,
    n_last: ExprId,
    nat_ax: ExprId,
    nat_ax_wrap: ExprId,
}

fn build_arena_with_nat_and_chains(t_chain_len: u32, nat_chain_len: u32) -> TestArena {
    let mut a = GlobalArena::new();
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(nu));
    let sort_u = a.intern_sort(lu);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);

    // Abstract type `T` with `c0`, non-trivial 1-hop `const_c0 x := const_c0_inner x` (so
    // `can_speculate_app` enters speculation unlike direct `NAME_FLAG_DEF_TRIVIAL` constants),
    // and a transparent `delta` chain `d_*`.
    let nt = a.intern_name_str(NameId::ANONYMOUS, "T");
    let nc0 = a.intern_name_str(NameId::ANONYMOUS, "c0");
    let nconst_inner = a.intern_name_str(NameId::ANONYMOUS, "const_c0_inner");
    let nconst = a.intern_name_str(NameId::ANONYMOUS, "const_c0");
    let et = a.intern_const(nt, &[]);
    let ec0 = a.intern_const(nc0, &[]);
    let econst_inner = a.intern_const(nconst_inner, &[]);
    let econst = a.intern_const(nconst, &[]);
    let t_to_t = a.intern_forall(nx, et, et, BinderInfo::Default);
    let const_inner_body = a.intern_lam(nx, et, ec0, BinderInfo::Default);
    let const_wrap_app = a.intern_app(econst_inner, b0);
    let const_body = a.intern_lam(nx, et, const_wrap_app, BinderInfo::Default);
    a.push_decl(Decl::Axiom {
        name: nt,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    a.push_decl(Decl::Axiom {
        name: nc0,
        level_params: Box::default(),
        ty: et,
        is_unsafe: false,
    });
    a.push_decl(Decl::Definition {
        name: nconst_inner,
        level_params: Box::default(),
        ty: t_to_t,
        val: const_inner_body,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![nconst_inner].into(),
    });
    a.push_decl(Decl::Definition {
        name: nconst,
        level_params: Box::default(),
        ty: t_to_t,
        val: const_body,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: vec![nconst].into(),
    });
    let mut prev_t = ec0;
    for i in 0..t_chain_len {
        let nm = a.intern_name_str(NameId::ANONYMOUS, &format!("d_{i}"));
        a.push_decl(Decl::Definition {
            name: nm,
            level_params: Box::default(),
            ty: et,
            val: prev_t,
            hints: ReducibilityHints::Regular(i + 2),
            safety: DefinitionSafety::Safe,
            all: vec![nm].into(),
        });
        prev_t = a.intern_const(nm, &[]);
    }

    // Canonical `Nat` inductive for exercising `nat.rs` `compute()` / `whnf` budget guards.
    let n_nat = a.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = a.intern_name_str(n_nat, "zero");
    let n_succ = a.intern_name_str(n_nat, "succ");
    let n_rec = a.intern_name_str(n_nat, "rec");
    let e_nat = a.intern_const(n_nat, &[]);
    let e_zero = a.intern_const(n_zero, &[]);
    let e_succ = a.intern_const(n_succ, &[]);
    let e_rec = a.intern_const(n_rec, &[lu]);
    let succ_ty = a.intern_forall(nx, e_nat, e_nat, BinderInfo::Default);
    let mot = a.intern_forall(nx, e_nat, sort_u, BinderInfo::Default);
    let m_zero = a.intern_app(b0, e_zero);
    let ih_ty = a.intern_app(b2, b0);
    let succ_b1 = a.intern_app(e_succ, b1);
    let m_succ_ret = a.intern_app(b3, succ_b1);
    let m_succ_inner = a.intern_forall(nx, ih_ty, m_succ_ret, BinderInfo::Default);
    let m_succ = a.intern_forall(nx, e_nat, m_succ_inner, BinderInfo::Default);
    let rec_ret = a.intern_app(b3, b0);
    let rec_ty = {
        let t = a.intern_forall(nx, e_nat, rec_ret, BinderInfo::Default);
        let t = a.intern_forall(nx, m_succ, t, BinderInfo::Default);
        let t = a.intern_forall(nx, m_zero, t, BinderInfo::Default);
        a.intern_forall(nx, mot, t, BinderInfo::Default)
    };
    let rhs_zero = {
        let t = a.intern_lam(nx, m_succ, b1, BinderInfo::Default);
        let t = a.intern_lam(nx, m_zero, t, BinderInfo::Default);
        a.intern_lam(nx, mot, t, BinderInfo::Default)
    };
    let rec_call = {
        let t = a.intern_app(e_rec, b3);
        let t = a.intern_app(t, b2);
        let t = a.intern_app(t, b1);
        a.intern_app(t, b0)
    };
    let rhs_succ_body = {
        let t = a.intern_app(b1, b0);
        a.intern_app(t, rec_call)
    };
    let rhs_succ = {
        let t = a.intern_lam(nx, e_nat, rhs_succ_body, BinderInfo::Default);
        let t = a.intern_lam(nx, m_succ, t, BinderInfo::Default);
        let t = a.intern_lam(nx, m_zero, t, BinderInfo::Default);
        a.intern_lam(nx, mot, t, BinderInfo::Default)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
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
                ty: succ_ty,
                indep_ind: n_nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: n_rec,
            level_params: vec![nu].into(),
            ty: rec_ty,
            all: vec![n_nat].into(),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: vec![
                RecursorRule {
                    ctor: n_zero,
                    nfields: 0,
                    rhs: rhs_zero,
                },
                RecursorRule {
                    ctor: n_succ,
                    nfields: 1,
                    rhs: rhs_succ,
                },
            ]
            .into(),
            k: false,
            is_unsafe: false,
        }],
    );

    let mut prev_nat = e_zero;
    for i in 0..nat_chain_len {
        let nm = a.intern_name_str(NameId::ANONYMOUS, &format!("n_{i}"));
        a.push_decl(Decl::Definition {
            name: nm,
            level_params: Box::default(),
            ty: e_nat,
            val: prev_nat,
            hints: ReducibilityHints::Regular(i + 1),
            safety: DefinitionSafety::Safe,
            all: vec![nm].into(),
        });
        prev_nat = a.intern_const(nm, &[]);
    }

    let n_ax = a.intern_name_str(NameId::ANONYMOUS, "nat_ax");
    let e_ax = a.intern_const(n_ax, &[]);
    a.push_decl(Decl::Axiom {
        name: n_ax,
        level_params: Box::default(),
        ty: e_nat,
        is_unsafe: false,
    });
    let n_ax_wrap = a.intern_name_str(NameId::ANONYMOUS, "nat_ax_wrap");
    let e_ax_wrap = a.intern_const(n_ax_wrap, &[]);
    a.push_decl(Decl::Definition {
        name: n_ax_wrap,
        level_params: Box::default(),
        ty: e_nat,
        val: e_ax,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_ax_wrap].into(),
    });

    TestArena {
        arena: a,
        c0: ec0,
        const_fn: econst,
        d_last: prev_t,
        nat_succ: e_succ,
        n_last: prev_nat,
        nat_ax: e_ax,
        nat_ax_wrap: e_ax_wrap,
    }
}

#[test]
fn step_budget_u64_max_minus_one_matches_unlimited_on_speculate_and_nat() {
    let TestArena {
        mut arena,
        c0: ec0,
        const_fn: econst,
        d_last: ed_last,
        nat_succ: e_succ,
        n_last: en_last,
        ..
    } = build_arena_with_nat_and_chains(4000, 80);
    let cfg = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 16,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let (session_res, _) = V2Session::from_arena(&arena, cfg);
    let mut session = session_res.expect("valid base arena");
    let ctx = LocalCtx::new();

    let lhs = arena.intern_app(econst, ed_last);
    let rhs = arena.intern_app(econst, ec0);
    let succ_n = arena.intern_app(e_succ, en_last);
    let lit_one = arena.intern_nat_u64(1);
    let lit_zero = arena.intern_nat_u64(0);

    let mut results = Vec::new();
    for budget in [u64::MAX, u64::MAX - 1] {
        let mut tx = session.begin_tx(&mut arena);
        tx.set_step_budget(budget);
        let eq_const = tx.is_def_eq(&ctx, lhs, rhs, &[]).unwrap();
        let eq_nat = tx.is_def_eq(&ctx, en_last, lit_zero, &[]).unwrap();
        let eq_succ = tx.is_def_eq(&ctx, succ_n, lit_one, &[]).unwrap();
        let ty = tx.infer_expr(&ctx, lhs, &[]).unwrap();
        let wh_const = tx.whnf(&ctx, lhs, &[]).unwrap();
        let wh_succ = tx.whnf(&ctx, succ_n, &[]).unwrap();
        results.push((eq_const, eq_nat, eq_succ, ty, wh_const, wh_succ));
        tx.rollback();
    }

    assert_eq!(results[0], results[1]);
    assert!(results[0].0);
    assert!(results[0].1);
    assert!(results[0].2);
}

#[test]
fn finite_step_budget_bounds_speculate_delta_and_nat_compute_and_recovers() {
    let TestArena {
        mut arena,
        c0: ec0,
        const_fn: econst,
        d_last: ed_last,
        nat_succ: e_succ,
        n_last: en_last,
        nat_ax: e_ax,
        nat_ax_wrap: e_ax_wrap,
    } = build_arena_with_nat_and_chains(4000, 80);
    let cfg = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 16,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let (session_res, _) = V2Session::from_arena(&arena, cfg);
    let mut session = session_res.expect("valid base arena");
    let mut tx = session.begin_tx(&mut arena);
    let ctx = LocalCtx::new();

    let lhs = tx.arena_mut().intern_app(econst, ed_last);
    let rhs = tx.arena_mut().intern_app(econst, ec0);
    let succ_n = tx.arena_mut().intern_app(e_succ, en_last);
    let lit_zero = tx.arena_mut().intern_nat_u64(0);
    let lit_one = tx.arena_mut().intern_nat_u64(1);

    // Outer finite budget (`400`, > 256 rewind slice and < 3072 speculation cap)
    // must fail with `BUDGET` instead of swallowing exhaustion and unfolding `const_c0`.
    tx.set_step_budget(400);
    assert_eq!(
        tx.is_def_eq(&ctx, lhs, rhs, &[]).unwrap_err().code,
        "BUDGET"
    );

    // Outer finite budget (`10_000`, > 3072 speculation cap) aborts the speculative trial,
    // restores the outer budget and `in_speculate = false`, and succeeds by unfolding `const_c0`.
    tx.set_step_budget(10_000);
    assert!(tx.is_def_eq(&ctx, lhs, rhs, &[]).unwrap());

    // Tight finite budget on `delta`-unfolding `is_def_eq` returns `BUDGET`.
    tx.set_step_budget(5);
    assert_eq!(
        tx.is_def_eq(&ctx, ed_last, ec0, &[]).unwrap_err().code,
        "BUDGET"
    );

    // Tight finite budget on closed `Nat` `def`s must not bypass via `compute()` in `nat.rs`
    // or `equality.rs`.
    tx.set_step_budget(5);
    assert_eq!(tx.whnf(&ctx, succ_n, &[]).unwrap_err().code, "BUDGET");
    assert_eq!(
        tx.is_def_eq(&ctx, en_last, lit_zero, &[]).unwrap_err().code,
        "BUDGET"
    );

    // Warm the `delta` cache for `en_last` via a low-height unfoldable `Def` (so lazy delta
    // steps through `en_last` while leaving `wh` unset), then verify cached `delta` loops still
    // honor a tight budget in both `whnf` and `is_def_eq`.
    tx.set_step_budget(u64::MAX);
    assert!(!tx.is_def_eq(&ctx, en_last, e_ax_wrap, &[]).unwrap());
    tx.set_step_budget(5);
    assert_eq!(tx.whnf(&ctx, succ_n, &[]).unwrap_err().code, "BUDGET");
    assert_eq!(
        tx.is_def_eq(&ctx, en_last, e_ax_wrap, &[])
            .unwrap_err()
            .code,
        "BUDGET"
    );

    // Restoring unlimited budget recovers cleanly with `in_speculate == false`.
    tx.set_step_budget(u64::MAX);
    assert!(!tx.is_def_eq(&ctx, en_last, e_ax, &[]).unwrap());
    assert!(tx.is_def_eq(&ctx, succ_n, lit_one, &[]).unwrap());
    assert!(tx.is_def_eq(&ctx, ed_last, ec0, &[]).unwrap());
}
