use fast_lean_kernel::{
    arena::intern::{ExprInput, GlobalArena},
    builtins_pin::{verify_builtins, BuiltinsPinWatchlist},
    kernel::{
        decl::{topo_sort_arena_range, topo_sort_olean_arena, CheckConfig},
        CheckPolicy, LocalCtx, TransparencyMode, V2Session,
    },
    parse::{
        olean_loader::{LoadOptions, OleanSearchPath},
        olean_private::load_module_closure_with_private,
    },
    types::{
        BinderInfo, Decl, DeclId, DefinitionSafety, ExprTag, FVarId, InductiveInfo, KernelOutcome,
        LevelId, LevelNode, NameId, ReducibilityHints,
    },
};

#[test]
fn incremental_session_retains_base_cache_across_delta_rollbacks() {
    let mut arena = GlobalArena::new();
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "BaseP");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_id = arena.intern_name_str(NameId::ANONYMOUS, "base_id");
    let n_base_thm = arena.intern_name_str(NameId::ANONYMOUS, "base_thm");

    let e_prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let e_b0 = arena.intern_expr(ExprInput::BVar(0));
    let e_p = arena.intern_expr(ExprInput::Const {
        name: n_p,
        levels: &[],
    });
    let e_imp = arena.intern_expr(ExprInput::ForallE {
        binder_name: n_x,
        domain_ty: e_p,
        body: e_p,
        binder_info: BinderInfo::Default,
    });
    let e_lam = arena.intern_expr(ExprInput::Lam {
        binder_name: n_x,
        domain_ty: e_p,
        body: e_b0,
        binder_info: BinderInfo::Default,
    });
    let e_id = arena.intern_expr(ExprInput::Const {
        name: n_id,
        levels: &[],
    });
    let e_app = arena.intern_expr(ExprInput::App {
        fn_id: e_id,
        arg_id: e_b0,
    });
    let e_proof = arena.intern_expr(ExprInput::Lam {
        binder_name: n_x,
        domain_ty: e_p,
        body: e_app,
        binder_info: BinderInfo::Default,
    });

    arena.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Definition {
        name: n_id,
        level_params: Box::default(),
        ty: e_imp,
        val: e_lam,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: vec![n_id].into(),
    });
    arena.push_decl(Decl::Theorem {
        name: n_base_thm,
        level_params: Box::default(),
        ty: e_imp,
        val: e_proof,
        all: vec![n_base_thm].into(),
    });

    let base_ckpt = arena.checkpoint();
    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 64,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let (session_res, base_stats) = V2Session::from_arena(&arena, cfg);
    let mut session = session_res.expect("base arena must verify");
    assert_eq!(base_stats.total_decls, 3);
    assert_eq!(session.verified_decl_len(), 3);

    for round in 0..5u64 {
        let thm_name = arena.intern_name_str(NameId::ANONYMOUS, &format!("delta_thm_{round}"));
        if round % 2 == 0 {
            arena.push_decl(Decl::Theorem {
                name: thm_name,
                level_params: Box::default(),
                ty: e_imp,
                val: e_proof,
                all: vec![thm_name].into(),
            });
            let (outcome, delta_stats) = session.check_delta(&arena, 2, &[], &[]);
            assert!(
                matches!(outcome, KernelOutcome::Accepted),
                "round {round} expected Accepted, got {outcome:?}"
            );
            assert_eq!(delta_stats.total_decls, 1);
        } else {
            arena.push_decl(Decl::Theorem {
                name: thm_name,
                level_params: Box::default(),
                ty: e_imp,
                val: e_prop,
                all: vec![thm_name].into(),
            });
            let (outcome, _) = session.check_delta(&arena, 2, &[], &[]);
            assert!(
                matches!(outcome, KernelOutcome::Rejected(_)),
                "round {round} expected Rejected, got {outcome:?}"
            );
        }

        session.rollback_delta();
        arena.rollback(base_ckpt);
        assert_eq!(arena.checkpoint(), base_ckpt);
    }
}

#[test]
fn incremental_session_rejects_different_arena_with_same_length() {
    let build_single_axiom_arena = |ax_name: &str| {
        let mut a = GlobalArena::new();
        let n = a.intern_name_str(NameId::ANONYMOUS, ax_name);
        let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
        a.push_decl(Decl::Axiom {
            name: n,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        a
    };

    let arena_a = build_single_axiom_arena("AxA");
    let arena_b = build_single_axiom_arena("AxB");
    assert_eq!(arena_a.decls.len(), arena_b.decls.len());
    assert_ne!(arena_a.arena_id(), arena_b.arena_id());

    let cfg = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 16,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let (session_res, _) = V2Session::from_arena(&arena_a, cfg);
    let mut session = session_res.expect("base arena_a verifies");
    assert_eq!(session.arena_id(), Some(arena_a.arena_id()));

    let (outcome, _) = session.check_delta(&arena_b, 1, &[], &[]);
    match outcome {
        KernelOutcome::Rejected(err) => assert_eq!(err.code, "ARENA_MISMATCH"),
        other => panic!("expected Rejected(ARENA_MISMATCH), got {other:?}"),
    }
}

#[test]
fn incremental_compiler_partials_keep_signature_and_body_visibility_isolated() {
    let mut arena = GlobalArena::new();
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_base_parent = arena.intern_name_str(NameId::ANONYMOUS, "BaseImpl");
    let n_base_rec = arena.intern_name_str(n_base_parent, "_unsafe_rec");

    let e_prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let e_b0 = arena.intern_expr(ExprInput::BVar(0));
    let e_p = arena.intern_expr(ExprInput::Const {
        name: n_p,
        levels: &[],
    });
    let e_p_to_p = arena.intern_expr(ExprInput::ForallE {
        binder_name: n_x,
        domain_ty: e_p,
        body: e_p,
        binder_info: BinderInfo::Default,
    });
    let e_base_rec = arena.intern_expr(ExprInput::Const {
        name: n_base_rec,
        levels: &[],
    });
    let e_base_rec_app = arena.intern_expr(ExprInput::App {
        fn_id: e_base_rec,
        arg_id: e_b0,
    });
    let e_base_rec_val = arena.intern_expr(ExprInput::Lam {
        binder_name: n_x,
        domain_ty: e_p,
        body: e_base_rec_app,
        binder_info: BinderInfo::Default,
    });

    arena.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Definition {
        name: n_base_rec,
        level_params: Box::default(),
        ty: e_p_to_p,
        val: e_base_rec_val,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Partial,
        all: vec![n_base_rec].into(),
    });

    let base_ckpt = arena.checkpoint();
    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 32,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let (session_res, _) = V2Session::from_arena(&arena, cfg);
    let mut session = session_res.expect("base with compiler partial verifies");

    // 1. Phase 2 (body): delta compiler partial body referencing base compiler partial MUST pass.
    let n_delta_parent = arena.intern_name_str(NameId::ANONYMOUS, "DeltaImpl");
    let n_delta_rec = arena.intern_name_str(n_delta_parent, "_unsafe_rec");
    arena.push_decl(Decl::Definition {
        name: n_delta_rec,
        level_params: Box::default(),
        ty: e_p_to_p,
        val: e_base_rec_val,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Partial,
        all: vec![n_delta_rec].into(),
    });
    let (ok_delta, _) = session.check_delta(&arena, 2, &[], &[]);
    assert!(
        matches!(ok_delta, KernelOutcome::Accepted),
        "delta compiler partial calling base compiler partial should be accepted, got {ok_delta:?}"
    );
    session.rollback_delta();
    arena.rollback(base_ckpt);

    // 2. Logical decl referencing base compiler partial MUST still be rejected.
    let n_bad_thm = arena.intern_name_str(NameId::ANONYMOUS, "BadLogical");
    arena.push_decl(Decl::Theorem {
        name: n_bad_thm,
        level_params: Box::default(),
        ty: e_p_to_p,
        val: e_base_rec_val,
        all: vec![n_bad_thm].into(),
    });
    let (rej_logical, _) = session.check_delta(&arena, 2, &[], &[]);
    assert!(
        matches!(rej_logical, KernelOutcome::Rejected(_)),
        "logical decl must not see base compiler partial, got {rej_logical:?}"
    );
    session.rollback_delta();
    arena.rollback(base_ckpt);

    // 3. Compiler-only signature referencing another compiler implementation.
    let n_pred = arena.intern_name_str(NameId::ANONYMOUS, "Pred");
    let e_pred_ty = arena.intern_expr(ExprInput::ForallE {
        binder_name: n_x,
        domain_ty: e_p_to_p,
        body: e_prop,
        binder_info: BinderInfo::Default,
    });
    let e_pred = arena.intern_expr(ExprInput::Const {
        name: n_pred,
        levels: &[],
    });
    let e_bad_sig_ty = arena.intern_expr(ExprInput::App {
        fn_id: e_pred,
        arg_id: e_base_rec,
    });
    let n_bad_sig_parent = arena.intern_name_str(NameId::ANONYMOUS, "BadSig");
    let n_bad_sig_rec = arena.intern_name_str(n_bad_sig_parent, "_unsafe_rec");
    let e_bad_sig_const = arena.intern_expr(ExprInput::Const {
        name: n_bad_sig_rec,
        levels: &[],
    });
    arena.push_decl(Decl::Axiom {
        name: n_pred,
        level_params: Box::default(),
        ty: e_pred_ty,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Definition {
        name: n_bad_sig_rec,
        level_params: Box::default(),
        ty: e_bad_sig_ty,
        val: e_bad_sig_const,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Partial,
        all: vec![n_bad_sig_rec].into(),
    });
    let (ok_sig, _) = session.check_delta(&arena, 2, &[], &[]);
    assert!(
        matches!(ok_sig, KernelOutcome::Accepted),
        "compiler-only signature referencing base implementation should verify, got {ok_sig:?}"
    );
    session.rollback_delta();

    let signatures_ckpt = arena.checkpoint();
    let n_escape = arena.intern_name_str(NameId::ANONYMOUS, "CompilerSignatureEscape");
    let e_id_p = arena.intern_expr(ExprInput::Lam {
        binder_name: n_x,
        domain_ty: e_p,
        body: e_b0,
        binder_info: BinderInfo::Default,
    });
    arena.push_decl(Decl::Theorem {
        name: n_escape,
        level_params: Box::default(),
        ty: e_p_to_p,
        val: e_id_p,
        all: vec![n_escape].into(),
    });
    let e_escape_val = arena.intern_expr(ExprInput::LetE {
        binder_name: n_x,
        ty: e_bad_sig_ty,
        value: e_bad_sig_const,
        body: e_id_p,
        non_dep: false,
    });
    let extra = Decl::Theorem {
        name: n_escape,
        level_params: Box::default(),
        ty: e_p_to_p,
        val: e_escape_val,
        all: vec![n_escape].into(),
    };
    let (rej_extra, _) = session.check_delta(&arena, 2, &[extra], &[]);
    assert!(
        matches!(rej_extra, KernelOutcome::Rejected(ref err) if err.code == "UNKNOWN_CONST"),
        "post-compiler logical checking must not see compiler signatures, got {rej_extra:?}"
    );
    session.rollback_delta();
    arena.rollback(signatures_ckpt);

    for safety in [DefinitionSafety::Safe, DefinitionSafety::Partial] {
        let n_escape = arena.intern_name_str(NameId::ANONYMOUS, "LogicalHeaderEscape");
        arena.push_decl(Decl::Definition {
            name: n_escape,
            level_params: Box::default(),
            ty: e_bad_sig_ty,
            val: e_prop,
            hints: ReducibilityHints::Opaque,
            safety,
            all: vec![n_escape].into(),
        });
        let (rej_header, _) = session.check_delta(&arena, 2, &[], &[]);
        assert!(
            matches!(rej_header, KernelOutcome::Rejected(ref err) if err.code == "UNKNOWN_CONST"),
            "{safety:?} logical signature must not see compiler partials, got {rej_header:?}"
        );
        session.rollback_delta();
        arena.rollback(signatures_ckpt);
    }
    arena.rollback(base_ckpt);
}

#[test]
fn topo_sort_arena_range_reorders_out_of_order_delta_without_touching_base() {
    let mut arena = GlobalArena::new();
    let n_p = arena.intern_name_str(NameId::ANONYMOUS, "BaseP");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let e_prop = arena.intern_expr(ExprInput::Sort(LevelId::ZERO));
    let e_b0 = arena.intern_expr(ExprInput::BVar(0));
    let e_p = arena.intern_expr(ExprInput::Const {
        name: n_p,
        levels: &[],
    });
    let e_imp = arena.intern_expr(ExprInput::ForallE {
        binder_name: n_x,
        domain_ty: e_p,
        body: e_p,
        binder_info: BinderInfo::Default,
    });
    arena.push_decl(Decl::Axiom {
        name: n_p,
        level_params: Box::default(),
        ty: e_prop,
        is_unsafe: false,
    });

    let base_ckpt = arena.checkpoint();
    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 32,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let (session_res, _) = V2Session::from_arena(&arena, cfg);
    let mut session = session_res.expect("base verifies");

    let n_thm = arena.intern_name_str(NameId::ANONYMOUS, "delta_thm");
    let n_helper = arena.intern_name_str(NameId::ANONYMOUS, "delta_helper");
    let e_helper = arena.intern_expr(ExprInput::Const {
        name: n_helper,
        levels: &[],
    });
    let e_app = arena.intern_expr(ExprInput::App {
        fn_id: e_helper,
        arg_id: e_b0,
    });
    let e_thm_val = arena.intern_expr(ExprInput::Lam {
        binder_name: n_x,
        domain_ty: e_p,
        body: e_app,
        binder_info: BinderInfo::Default,
    });
    let e_helper_val = arena.intern_expr(ExprInput::Lam {
        binder_name: n_x,
        domain_ty: e_p,
        body: e_b0,
        binder_info: BinderInfo::Default,
    });

    arena.push_decl(Decl::Theorem {
        name: n_thm,
        level_params: Box::default(),
        ty: e_imp,
        val: e_thm_val,
        all: vec![n_thm].into(),
    });
    arena.push_decl(Decl::Definition {
        name: n_helper,
        level_params: Box::default(),
        ty: e_imp,
        val: e_helper_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: vec![n_helper].into(),
    });

    topo_sort_arena_range(&mut arena, base_ckpt.decls_len).expect("delta topo sort");
    assert_eq!(arena.decls[0].name(), n_p);
    assert_eq!(arena.decls[1].name(), n_helper);
    assert_eq!(arena.decls[2].name(), n_thm);
    assert_eq!(arena.get_decl_id(n_helper), Some(DeclId(1)));
    assert_eq!(arena.get_decl_id(n_thm), Some(DeclId(2)));

    let (outcome, _) = session.check_delta(&arena, 2, &[], &[]);
    assert!(
        matches!(outcome, KernelOutcome::Accepted),
        "reordered delta should be accepted, got {outcome:?}"
    );
    session.rollback_delta();
    arena.rollback(base_ckpt);
    assert_eq!(arena.checkpoint(), base_ckpt);
}

#[test]
fn verify_builtins_accepts_real_lean4_prelude_if_present() {
    let Some(lp_os) = std::env::var_os("LEAN_INIT_LIB") else {
        return;
    };
    let lp = std::path::PathBuf::from(lp_os);
    if !lp.join("Init").join("Prelude.olean").exists() {
        return;
    }
    let search = OleanSearchPath::new([&lp]);
    let (mut arena, _) =
        load_module_closure_with_private(&search, &["Init.Prelude"], LoadOptions::default(), 2)
            .unwrap();
    topo_sort_olean_arena(&mut arena).unwrap();
    let report = verify_builtins(&arena).expect("real Lean 4 Init.Prelude must pass");
    assert!(report.verified_count >= 30);
}

#[test]
fn issue328_v2_tx_persistent_cache_transparency_modes_and_step_budget() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(l1));
    let n_t = arena.intern_name_str(NameId::ANONYMOUS, "T");
    let n_c0 = arena.intern_name_str(NameId::ANONYMOUS, "c0");
    let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
    let n_abbr = arena.intern_name_str(NameId::ANONYMOUS, "my_abbrev");
    let n_reg = arena.intern_name_str(NameId::ANONYMOUS, "my_regular");
    let n_opaq = arena.intern_name_str(NameId::ANONYMOUS, "my_opaque_hint");
    let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f_end");

    let e_t = arena.intern_expr(ExprInput::Const {
        name: n_t,
        levels: &[],
    });
    let e_c0 = arena.intern_expr(ExprInput::Const {
        name: n_c0,
        levels: &[],
    });
    let e_t_to_t = arena.intern_expr(ExprInput::ForallE {
        binder_name: n_x,
        domain_ty: e_t,
        body: e_t,
        binder_info: BinderInfo::Default,
    });
    let e_b0 = arena.intern_expr(ExprInput::BVar(0));
    let e_id = arena.intern_expr(ExprInput::Lam {
        binder_name: n_x,
        domain_ty: e_t,
        body: e_b0,
        binder_info: BinderInfo::Default,
    });

    arena.push_decl(Decl::Axiom {
        name: n_t,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_c0,
        level_params: Box::default(),
        ty: e_t,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_f,
        level_params: Box::default(),
        ty: e_t_to_t,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Definition {
        name: n_abbr,
        level_params: Box::default(),
        ty: e_t_to_t,
        val: e_id,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: vec![n_abbr].into(),
    });
    arena.push_decl(Decl::Definition {
        name: n_reg,
        level_params: Box::default(),
        ty: e_t_to_t,
        val: e_id,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_reg].into(),
    });
    arena.push_decl(Decl::Definition {
        name: n_opaq,
        level_params: Box::default(),
        ty: e_t_to_t,
        val: e_id,
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Safe,
        all: vec![n_opaq].into(),
    });

    let cfg = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 16,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let (session_res, _) = V2Session::from_arena(&arena, cfg);
    let mut session = session_res.expect("base session valid");
    let mut tx = session.begin_tx(&mut arena);

    let e_abbr_c0 = {
        let a = tx.arena_mut().intern_expr(ExprInput::Const {
            name: n_abbr,
            levels: &[],
        });
        tx.arena_mut().intern_app(a, e_c0)
    };
    let e_reg_c0 = {
        let a = tx.arena_mut().intern_expr(ExprInput::Const {
            name: n_reg,
            levels: &[],
        });
        tx.arena_mut().intern_app(a, e_c0)
    };
    let e_opaq_c0 = {
        let a = tx.arena_mut().intern_expr(ExprInput::Const {
            name: n_opaq,
            levels: &[],
        });
        tx.arena_mut().intern_app(a, e_c0)
    };

    // 1. TransparencyMode semantics: Reducible / Default / All
    let empty_ctx = LocalCtx::new();
    tx.set_transparency(TransparencyMode::Reducible);
    assert_eq!(tx.transparency(), TransparencyMode::Reducible);
    assert!(tx.is_def_eq(&empty_ctx, e_abbr_c0, e_c0, &[]).unwrap());
    assert!(!tx.is_def_eq(&empty_ctx, e_reg_c0, e_c0, &[]).unwrap());
    assert!(!tx.is_def_eq(&empty_ctx, e_opaq_c0, e_c0, &[]).unwrap());

    tx.set_transparency(TransparencyMode::Default);
    assert!(tx.is_def_eq(&empty_ctx, e_abbr_c0, e_c0, &[]).unwrap());
    assert!(tx.is_def_eq(&empty_ctx, e_reg_c0, e_c0, &[]).unwrap());
    assert!(!tx.is_def_eq(&empty_ctx, e_opaq_c0, e_c0, &[]).unwrap());

    // Kernel IR carries only `ReducibilityHints` (no `@[instance]` extension table),
    // so `Instances` intentionally matches `Default`.
    tx.set_transparency(TransparencyMode::Instances);
    assert_eq!(tx.transparency(), TransparencyMode::Instances);
    assert!(tx.is_def_eq(&empty_ctx, e_abbr_c0, e_c0, &[]).unwrap());
    assert!(tx.is_def_eq(&empty_ctx, e_reg_c0, e_c0, &[]).unwrap());
    assert!(!tx.is_def_eq(&empty_ctx, e_opaq_c0, e_c0, &[]).unwrap());

    tx.set_transparency(TransparencyMode::All);
    assert!(tx.is_def_eq(&empty_ctx, e_abbr_c0, e_c0, &[]).unwrap());
    assert!(tx.is_def_eq(&empty_ctx, e_reg_c0, e_c0, &[]).unwrap());
    assert!(tx.is_def_eq(&empty_ctx, e_opaq_c0, e_c0, &[]).unwrap());

    // 2. 1,000 consecutive local queries under a 50-local LocalCtx reusing warm Heap + LCP cache
    let mut ctx = LocalCtx::new();
    let e_f = tx.arena_mut().intern_const(n_f, &[]);
    let mut fvars = Vec::with_capacity(50);
    for i in 0..50u32 {
        let fv = FVarId(100 + i);
        let nm = tx
            .arena_mut()
            .intern_name_str(NameId::ANONYMOUS, &format!("h_{i}"));
        if i % 5 == 4 {
            let prev_fv = tx.arena_mut().intern_fvar(FVarId(100 + i - 1));
            let rhs = tx.arena_mut().intern_app(e_f, prev_fv);
            ctx.push_let(fv, nm, e_t, rhs).unwrap();
        } else {
            ctx.push_local(fv, nm, e_t).unwrap();
        }
        fvars.push(tx.arena_mut().intern_fvar(fv));
    }

    for q in 0..1000usize {
        let target = fvars[q % fvars.len()];
        let term = tx.arena_mut().intern_app(e_f, target);
        tx.check_expr(&ctx, term, e_t, &[]).unwrap();
    }

    // Incremental push + rollback LCP verification:
    let ckpt = ctx.checkpoint();
    let extra_fv = FVarId(999);
    let extra_nm = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "h_extra");
    let extra_expr = tx.arena_mut().intern_fvar(extra_fv);
    ctx.push_local(extra_fv, extra_nm, e_t).unwrap();
    tx.check_expr(&ctx, extra_expr, e_t, &[]).unwrap();
    ctx.rollback(ckpt);
    assert_eq!(
        tx.infer_expr(&ctx, extra_expr, &[]).unwrap_err().code,
        "LOOSE_FVAR"
    );

    // 3. Per-query step_budget rejects cleanly with BUDGET without poisoning the transaction
    let mut deep_term = e_c0;
    let e_reg_const = tx.arena_mut().intern_const(n_reg, &[]);
    for _ in 0..40 {
        deep_term = tx.arena_mut().intern_app(e_reg_const, deep_term);
    }
    tx.set_step_budget(5);
    assert_eq!(tx.step_budget(), 5);
    let budget_err = tx.whnf(&empty_ctx, deep_term, &[]).unwrap_err();
    assert_eq!(budget_err.code, "BUDGET");

    // Restoring unlimited budget succeeds on the exact same transaction!
    tx.set_step_budget(u64::MAX);
    let reduced = tx.whnf(&empty_ctx, deep_term, &[]).unwrap();
    assert!(tx.is_def_eq(&empty_ctx, reduced, e_c0, &[]).unwrap());
}

#[test]
fn issue328_builtins_watchlist_tracks_inductive_recursor_and_prewatched_proj() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = arena.intern_expr(ExprInput::Sort(l1));
    let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_helper = arena.intern_name_str(NameId::ANONYMOUS, "CustomHelperInd");
    let n_helper_rec = arena.intern_name_str(n_helper, "rec");
    let n_helper_ctor = arena.intern_name_str(n_helper, "mk");
    let e_helper = arena.intern_const(n_helper, &[]);
    let e_proj = arena.intern_proj(n_helper, 0, e_helper);

    arena.push_decl(Decl::Inductive(InductiveInfo {
        name: n_helper,
        level_params: Box::default(),
        ty: type0,
        num_params: 0,
        num_indices: 0,
        all: vec![n_helper].into(),
        ctors: vec![n_helper_ctor].into(),
        num_nested: 0,
        is_rec: false,
        is_unsafe: false,
        is_reflexive: false,
    }));
    arena.push_decl(Decl::Axiom {
        name: n_nat,
        level_params: Box::default(),
        ty: e_proj,
        is_unsafe: false,
    });

    let wl = BuiltinsPinWatchlist::from_arena(&arena);
    let base_len = arena.decls.len();
    arena.push_decl(Decl::Axiom {
        name: n_helper_rec,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    assert!(
        wl.delta_touches_builtins(&arena, base_len, &[], &[]),
        "watchlist must track `<Ind>.rec` of any inductive reachable via Proj from a watched builtin"
    );
}

#[test]
fn issue344_v2session_failed_wave_cannot_be_unpoisoned_by_rollback_or_tx() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let prop = arena.intern_sort(LevelId::ZERO);
    let type0 = arena.intern_sort(l1);
    let n_base = arena.intern_name_str(NameId::ANONYMOUS, "BaseA");
    arena.push_decl(Decl::Axiom {
        name: n_base,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });

    let cfg = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 16,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let mut session = V2Session::new(cfg);
    assert!(matches!(
        session.verify_wave_durable(&arena, 0),
        KernelOutcome::Accepted
    ));
    let base_ckpt = arena.checkpoint();
    let base_len = session.verified_decl_len();
    let base_stats = session.stats();
    assert_eq!(base_len, 1);
    assert_eq!(base_stats.total_decls, 1);

    // Append a valid axiom followed by an ill-typed definition in the same durable wave.
    let n_good_before_bad = arena.intern_name_str(NameId::ANONYMOUS, "GoodBeforeBad");
    let n_bad = arena.intern_name_str(NameId::ANONYMOUS, "BadWaveDef");
    arena.push_decl(Decl::Axiom {
        name: n_good_before_bad,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Definition {
        name: n_bad,
        level_params: Box::default(),
        ty: type0,
        val: type0, // ill-typed: Type 0 : Type 1 != Type 0
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Safe,
        all: vec![n_bad].into(),
    });

    let out = session.verify_wave_durable(&arena, base_len);
    assert!(
        matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
        "expected TYPE_MISMATCH, got {out:?}"
    );
    assert_eq!(session.verified_decl_len(), base_len);
    assert_eq!(session.stats().total_decls, base_stats.total_decls);
    assert_eq!(session.stats().safe_checked, base_stats.safe_checked);
    assert_eq!(session.stats().unsafe_skipped, base_stats.unsafe_skipped);
    assert_eq!(session.stats().trust_axioms, base_stats.trust_axioms);
    assert_eq!(
        session.stats().inductive_blocks,
        base_stats.inductive_blocks
    );

    // 1. `rollback_delta()` with no pending delta MUST NOT clear the poisoned `failed` flag.
    session.rollback_delta();
    assert_eq!(
        session.try_begin_tx(&mut arena).err().unwrap().code,
        "SESSION_FAILED"
    );
    assert!(matches!(
        session.check_delta(&arena, 1, &[], &[]).0,
        KernelOutcome::Rejected(ref e) if e.code == "SESSION_FAILED"
    ));
    // A second rollback_delta() after a refused check_delta() must also keep `failed` set.
    session.rollback_delta();
    assert!(matches!(
        session.verify_wave_durable(&arena, base_len),
        KernelOutcome::Rejected(ref e) if e.code == "SESSION_FAILED"
    ));
    assert!(matches!(
        session.verify_wave_theorems(&arena, 0, &[]),
        KernelOutcome::Rejected(ref e) if e.code == "SESSION_FAILED"
    ));
    assert!(matches!(
        session.verify_wave(&arena, base_len, &[]),
        KernelOutcome::Rejected(ref e) if e.code == "SESSION_FAILED"
    ));

    // 2. `begin_tx()` returns an unusable handle that refuses every op and does NOT clear `failed` on drop.
    {
        let mut tx = session.begin_tx(&mut arena);
        let ctx = LocalCtx::new();
        assert_eq!(
            tx.infer_expr(&ctx, prop, &[]).unwrap_err().code,
            "SESSION_FAILED"
        );
        let n_extra = tx
            .arena_mut()
            .intern_name_str(NameId::ANONYMOUS, "ExtraAfterFail");
        assert_eq!(
            tx.add_decl(Decl::Axiom {
                name: n_extra,
                level_params: Box::default(),
                ty: prop,
                is_unsafe: false,
            })
            .unwrap_err()
            .code,
            "SESSION_FAILED"
        );
        assert!(matches!(
            tx.verify_delta_with_policy(1, &[], &[], CheckPolicy::StrictArena).0,
            KernelOutcome::Rejected(ref e) if e.code == "SESSION_FAILED"
        ));
        assert_eq!(tx.try_commit().unwrap_err().code, "SESSION_FAILED");
    }
    drop(session.begin_tx(&mut arena));

    // Even after rolling the arena back to the clean base checkpoint, the session stays poisoned
    // and neither `GoodBeforeBad` nor `BadWaveDef` is queryable or committable.
    arena.rollback(base_ckpt);
    let n_good_reinterned = arena.intern_name_str(NameId::ANONYMOUS, "GoodBeforeBad");
    let e_good = arena.intern_const(n_good_reinterned, &[]);
    assert_eq!(
        session.try_begin_tx(&mut arena).err().unwrap().code,
        "SESSION_FAILED"
    );
    {
        let mut tx = session.begin_tx(&mut arena);
        assert_eq!(
            tx.infer_expr(&LocalCtx::new(), e_good, &[])
                .unwrap_err()
                .code,
            "SESSION_FAILED"
        );
        assert_eq!(tx.try_commit().unwrap_err().code, "SESSION_FAILED");
    }
    assert!(matches!(
        session.verify_wave_durable(&arena, base_len),
        KernelOutcome::Rejected(ref e) if e.code == "SESSION_FAILED"
    ));
}

#[test]
fn issue344_v2session_declined_wave_rolls_back_and_poisons() {
    let mut arena = GlobalArena::new();
    let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
    let prop = arena.intern_sort(LevelId::ZERO);
    let type0 = arena.intern_sort(l1);
    let n_base = arena.intern_name_str(NameId::ANONYMOUS, "BaseA");
    arena.push_decl(Decl::Axiom {
        name: n_base,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });

    let cfg = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 16,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let mut session = V2Session::new(cfg);
    assert!(matches!(
        session.verify_wave_durable(&arena, 0),
        KernelOutcome::Accepted
    ));
    let base_stats = session.stats();

    let n_before = arena.intern_name_str(NameId::ANONYMOUS, "BeforeDecline");
    let n_lean = arena.intern_name_str(NameId::ANONYMOUS, "Lean");
    let n_trust = arena.intern_name_str(n_lean, "trustCompiler");
    arena.push_decl(Decl::Axiom {
        name: n_before,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    arena.push_decl(Decl::Axiom {
        name: n_trust,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });

    let out = session.verify_wave_durable(&arena, 1);
    assert!(
        matches!(out, KernelOutcome::Declined(_)),
        "expected Declined, got {out:?}"
    );
    assert_eq!(session.verified_decl_len(), 1);
    assert_eq!(session.stats().total_decls, base_stats.total_decls);
    assert_eq!(session.stats().safe_checked, base_stats.safe_checked);
    assert_eq!(session.stats().trust_axioms, base_stats.trust_axioms);

    session.rollback_delta();
    drop(session.begin_tx(&mut arena));
    assert_eq!(
        session.try_begin_tx(&mut arena).err().unwrap().code,
        "SESSION_FAILED"
    );
    assert!(matches!(
        session.check_delta(&arena, 1, &[], &[]).0,
        KernelOutcome::Rejected(ref e) if e.code == "SESSION_FAILED"
    ));
}

#[test]
fn issue344_v2_tx_rejects_arena_rollback_truncation_and_extra_theorems() {
    let make_session = || {
        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let prop = arena.intern_sort(LevelId::ZERO);
        let type0 = arena.intern_sort(l1);
        let n_base = arena.intern_name_str(NameId::ANONYMOUS, "BaseA");
        arena.push_decl(Decl::Axiom {
            name: n_base,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        let cfg = CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 16,
            verify_cache_rate: 0,
            session_budget_mib: 0,
        };
        let (res, _) = V2Session::from_arena(&arena, cfg);
        (arena, res.expect("base valid"), prop)
    };

    // 1. Appending unverified `extra_theorems` is rejected on `try_commit` and rolls back cleanly.
    {
        let (mut arena, mut session, prop) = make_session();
        let mut tx = session.try_begin_tx(&mut arena).unwrap();
        let n_thm = tx
            .arena_mut()
            .intern_name_str(NameId::ANONYMOUS, "SneakyExtra");
        tx.arena_mut().extra_theorems.push(Decl::Theorem {
            name: n_thm,
            level_params: Box::default(),
            ty: prop,
            val: prop,
            all: vec![n_thm].into(),
        });
        assert_eq!(tx.try_commit().unwrap_err().code, "UNVERIFIED_TX_DECLS");
        assert!(arena.extra_theorems.is_empty());
        assert!(session.try_begin_tx(&mut arena).is_ok());
    }

    // 2. Direct `GlobalArena::rollback` via `arena_mut()` is rejected via `mutation_epoch` and poisons.
    {
        let (mut arena, mut session, prop) = make_session();
        let base_ckpt = arena.checkpoint();
        {
            let mut tx = session.try_begin_tx(&mut arena).unwrap();
            tx.arena_mut().rollback(base_ckpt);
            assert_eq!(
                tx.infer_expr(&LocalCtx::new(), prop, &[]).unwrap_err().code,
                "ARENA_MUTATED"
            );
        }
        assert_eq!(
            session.try_begin_tx(&mut arena).err().unwrap().code,
            "SESSION_FAILED"
        );
    }

    // 3. Direct truncation below checkpoint via `arena_mut()` is rejected without panicking on drop.
    {
        let (mut arena, mut session, _prop) = make_session();
        {
            let mut tx = session.try_begin_tx(&mut arena).unwrap();
            tx.arena_mut().decls.clear();
            assert_eq!(tx.try_commit().unwrap_err().code, "ARENA_MUTATED");
        }
        assert_eq!(
            session.try_begin_tx(&mut arena).err().unwrap().code,
            "SESSION_FAILED"
        );
    }

    // 4. Popping an already-verified tx declaration via `arena_mut()` is rejected and poisons.
    {
        let (mut arena, mut session, prop) = make_session();
        {
            let mut tx = session.try_begin_tx(&mut arena).unwrap();
            let n_ok = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "TxOk");
            tx.add_decl(Decl::Axiom {
                name: n_ok,
                level_params: Box::default(),
                ty: prop,
                is_unsafe: false,
            })
            .unwrap();
            tx.arena_mut().decls.pop();
            assert_eq!(tx.try_commit().unwrap_err().code, "ARENA_MUTATED");
        }
        assert_eq!(
            session.try_begin_tx(&mut arena).err().unwrap().code,
            "SESSION_FAILED"
        );
    }

    // 5. Swapping the arena mid-transaction via `arena_mut()` is rejected and poisons.
    {
        let (mut arena, mut session, _prop) = make_session();
        let (mut other_arena, _, _) = make_session();
        {
            let mut tx = session.try_begin_tx(&mut arena).unwrap();
            std::mem::swap(tx.arena_mut(), &mut other_arena);
            assert_eq!(tx.try_commit().unwrap_err().code, "ARENA_MISMATCH");
        }
        assert_eq!(
            session.try_begin_tx(&mut other_arena).err().unwrap().code,
            "SESSION_FAILED"
        );
    }

    // 6. Truncating `arena.expr_wide.overflow_loose` via `arena_mut()` is caught by
    //    `arena_prefix_lengths_intact` (returning ARENA_MUTATED without panicking in Drop).
    {
        let (mut arena, mut session, prop) = make_session();
        let deep_bv = arena.intern_bvar(70_000);
        let x_name = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let _ = arena.intern_lam(x_name, prop, deep_bv, BinderInfo::Default);
        assert!(!arena.expr_wide.overflow_loose.is_empty());
        {
            let mut tx = session.try_begin_tx(&mut arena).unwrap();
            tx.arena_mut().expr_wide.overflow_loose.clear();
            assert_eq!(tx.try_commit().unwrap_err().code, "ARENA_MUTATED");
        }
        assert_eq!(
            session.try_begin_tx(&mut arena).err().unwrap().code,
            "SESSION_FAILED"
        );
    }

    // 7. `V2Transaction` query on outer `MData`-wrapped `Lam`/`Pi` preserves cold binder name.
    {
        let (mut arena, mut session, prop) = make_session();
        let bname = arena.intern_name_str(NameId::ANONYMOUS, "kept_binder");
        let b0 = arena.intern_bvar(0);
        let lam = arena.intern_lam(bname, prop, b0, BinderInfo::Implicit);
        let wrapped = arena.intern_mdata(lam);
        let mut tx = session.try_begin_tx(&mut arena).unwrap();
        let out = tx.whnf(&LocalCtx::new(), wrapped, &[]).unwrap();
        tx.commit();
        assert_eq!(arena.get_expr(out).tag, ExprTag::Lam);
        let binder = arena
            .get_expr_binder(out)
            .expect("whnf of MData(Lam) must preserve cold binder metadata");
        assert_eq!(arena.format_name(binder.name), "kept_binder");
        assert_eq!(binder.info, BinderInfo::Implicit);
    }

    // 6. Truncating the arena inside an unusable `pending_delta` handle poisons and `rollback_delta()` cannot clear it.
    {
        let (mut arena, mut session, prop) = make_session();
        let n_d = arena.intern_name_str(NameId::ANONYMOUS, "DeltaA");
        arena.push_decl(Decl::Axiom {
            name: n_d,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        assert!(matches!(
            session.check_delta(&arena, 1, &[], &[]).0,
            KernelOutcome::Accepted
        ));
        {
            let mut tx = session.begin_tx(&mut arena);
            tx.arena_mut().decls.clear();
        }
        session.rollback_delta();
        assert_eq!(
            session.try_begin_tx(&mut arena).err().unwrap().code,
            "SESSION_FAILED"
        );
    }
}

#[test]
fn issue450_v2_session_new_verify_cache_rate_fails_closed_when_uncompiled() {
    let mut arena = GlobalArena::new();
    let prop = arena.intern_sort(LevelId::ZERO);
    let n_a = arena.intern_name_str(NameId::ANONYMOUS, "BaseA");
    let e_a = arena.intern_const(n_a, &[]);
    arena.push_decl(Decl::Axiom {
        name: n_a,
        level_params: Box::default(),
        ty: prop,
        is_unsafe: false,
    });
    let n_cand = arena.intern_name_str(NameId::ANONYMOUS, "CandThm");
    let cand_thm = Decl::Theorem {
        name: n_cand,
        level_params: Box::default(),
        ty: prop,
        val: e_a,
        all: vec![n_cand].into(),
    };

    let cfg = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 16,
        verify_cache_rate: 1,
        session_budget_mib: 0,
    };

    if !fast_lean_kernel::kernel::VERIFY_CACHES_COMPILED {
        let mut session = V2Session::new(cfg);

        assert!(
            matches!(
                session.verify_wave_durable(&arena, 0),
                KernelOutcome::Declined(ref msg) if msg.contains("verify-caches")
            ),
            "verify_wave_durable must fail closed when verify-caches is not compiled"
        );
        assert!(
            matches!(
                session.verify_wave(&arena, 0, &[]),
                KernelOutcome::Declined(ref msg) if msg.contains("verify-caches")
            ),
            "verify_wave must fail closed when verify-caches is not compiled"
        );
        assert!(
            matches!(
                session.verify_wave_theorems_with_extras_and_deps(&arena, 0, &[], &[], None),
                KernelOutcome::Declined(ref msg) if msg.contains("verify-caches")
            ),
            "verify_wave_theorems_with_extras_and_deps must fail closed when verify-caches is not compiled"
        );
        assert!(
            matches!(
                session.check_delta(&arena, 1, &[], &[]).0,
                KernelOutcome::Declined(ref msg) if msg.contains("verify-caches")
            ),
            "check_delta must fail closed when verify-caches is not compiled"
        );
        let batch =
            session.check_batch_theorems_parallel(&arena, std::slice::from_ref(&cand_thm), 1);
        assert_eq!(batch.len(), 1);
        assert!(
            matches!(
                &batch[0],
                KernelOutcome::Declined(msg) if msg.contains("verify-caches")
            ),
            "check_batch_theorems_parallel must fail closed when verify-caches is not compiled"
        );
        assert_eq!(
            session
                .try_begin_tx(&mut arena)
                .err()
                .expect("try_begin_tx must fail closed")
                .code,
            "VERIFY_CACHES_UNAVAILABLE"
        );
        {
            let mut tx = session.begin_tx(&mut arena);
            assert_eq!(
                tx.infer_expr(&LocalCtx::new(), prop, &[])
                    .expect_err("begin_tx query must fail closed")
                    .code,
                "VERIFY_CACHES_UNAVAILABLE"
            );
            let n_tx = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "TxA");
            assert_eq!(
                tx.add_decl(Decl::Axiom {
                    name: n_tx,
                    level_params: Box::default(),
                    ty: prop,
                    is_unsafe: false,
                })
                .expect_err("begin_tx add_decl must fail closed")
                .code,
                "VERIFY_CACHES_UNAVAILABLE"
            );
            assert!(
                matches!(
                    tx.verify_delta_with_policy(1, &[], &[], CheckPolicy::StrictArena).0,
                    KernelOutcome::Declined(ref msg) if msg.contains("verify-caches")
                ),
                "begin_tx verify_delta_with_policy must return Declined"
            );
            assert_eq!(
                tx.try_commit()
                    .expect_err("begin_tx try_commit must fail closed")
                    .code,
                "VERIFY_CACHES_UNAVAILABLE"
            );
        }
        assert_eq!(session.verified_decl_len(), 0);
    } else {
        // Under `--features verify-caches`, the same `V2Session::new` + `V2Transaction` flow succeeds.
        let mut session = V2Session::new(cfg);
        assert!(matches!(
            session.verify_wave_durable(&arena, 0),
            KernelOutcome::Accepted
        ));
        let mut tx = session.try_begin_tx(&mut arena).expect("try_begin_tx");
        assert_eq!(tx.infer_expr(&LocalCtx::new(), e_a, &[]).unwrap(), prop);
        let n_b = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "TxB");
        tx.add_decl(Decl::Axiom {
            name: n_b,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        })
        .expect("add_decl succeeds under verify-caches");
        tx.try_commit()
            .expect("commit succeeds under verify-caches");
    }
}
