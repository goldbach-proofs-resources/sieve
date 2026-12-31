use fast_lean_kernel::{
    arena::intern::GlobalArena,
    kernel::{decl::CheckConfig, CheckPolicy, LocalCtx, V2Session},
    types::{
        BinderInfo, Decl, DefinitionSafety, ExprId, FVarId, LevelId, LevelNode, NameId,
        ReducibilityHints,
    },
};

fn default_cfg() -> CheckConfig {
    CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 16,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    }
}

#[test]
fn eval_app_closed_handles_arities_1_to_18_open_and_closed_and_tele_ret_expr() {
    let mut a = GlobalArena::new();
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let type0 = a.intern_sort(l1);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let b0 = a.intern_bvar(0);

    // `T : Type 0`, `c : T`, and `f_k : T -> ... -> T` (arity 1..=18), plus dependent `idT` (`RET_EXPR`).
    let n_t = a.intern_name_str(NameId::ANONYMOUS, "T");
    a.push_decl(Decl::Axiom {
        name: n_t,
        level_params: Box::default(),
        ty: type0,
        is_unsafe: false,
    });
    let e_t = a.intern_const(n_t, &[]);

    let n_c = a.intern_name_str(NameId::ANONYMOUS, "c");
    a.push_decl(Decl::Axiom {
        name: n_c,
        level_params: Box::default(),
        ty: e_t,
        is_unsafe: false,
    });
    let e_c = a.intern_const(n_c, &[]);

    // `Box : T -> Type 0` and `mk : (x : T) -> Box x` (has `RET_EXPR` return type `Box BVar(0)`).
    let n_box = a.intern_name_str(NameId::ANONYMOUS, "Box");
    let box_ty = a.intern_forall(nx, e_t, type0, BinderInfo::Default);
    a.push_decl(Decl::Axiom {
        name: n_box,
        level_params: Box::default(),
        ty: box_ty,
        is_unsafe: false,
    });
    let e_box = a.intern_const(n_box, &[]);

    let n_mk = a.intern_name_str(NameId::ANONYMOUS, "mk");
    let box_b0 = a.intern_app(e_box, b0);
    let mk_ty = a.intern_forall(nx, e_t, box_b0, BinderInfo::Default);
    a.push_decl(Decl::Axiom {
        name: n_mk,
        level_params: Box::default(),
        ty: mk_ty,
        is_unsafe: false,
    });
    let e_mk = a.intern_const(n_mk, &[]);

    let mut apps: Vec<ExprId> = Vec::new();
    for arity in [1usize, 2, 3, 4, 5, 8, 16, 18] {
        let mut ty = e_t;
        for _ in 0..arity {
            ty = a.intern_forall(nx, e_t, ty, BinderInfo::Default);
        }
        let fname = a.intern_name_str(NameId::ANONYMOUS, &format!("f{arity}"));
        a.push_decl(Decl::Axiom {
            name: fname,
            level_params: Box::default(),
            ty,
            is_unsafe: false,
        });
        let mut app = a.intern_const(fname, &[]);
        for _ in 0..arity {
            app = a.intern_app(app, e_c);
        }
        apps.push(app);
    }

    // Wrap closed apps inside an open binder `fun (y : T) => mk (f_k c ... c)` so `eval_v`
    // evaluates closed subtrees (`uses == 0`) under both `env == 0` and `env != 0`.
    for (idx, &app) in apps.iter().enumerate() {
        let mk_app = a.intern_app(e_mk, app);
        let box_app = a.intern_app(e_box, app);
        let def_ty = a.intern_forall(nx, e_t, box_app, BinderInfo::Default);
        let def_val = a.intern_lam(nx, e_t, mk_app, BinderInfo::Default);
        let dname = a.intern_name_str(NameId::ANONYMOUS, &format!("wrap{idx}"));
        a.push_decl(Decl::Definition {
            name: dname,
            level_params: Box::default(),
            ty: def_ty,
            val: def_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: vec![dname].into(),
        });
    }

    let (session_res, _) = V2Session::from_arena(&a, default_cfg());
    let mut session = session_res.expect("all closed/open apps and RET_EXPR defs verify");

    // Verify loose BVar and undeclared universe param inside closed-env apps are still rejected.
    let mut tx = session.begin_tx(&mut a);
    let ctx = LocalCtx::new();
    let f1 = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "f1");
    let e_f1 = tx.arena_mut().intern_const(f1, &[]);
    let loose_b0 = tx.arena_mut().intern_bvar(0);
    let bad_loose_app = tx.arena_mut().intern_app(e_f1, loose_b0);
    assert!(
        tx.infer_expr(&ctx, bad_loose_app, &[]).is_err(),
        "loose BVar inside closed-env app must be rejected"
    );

    let nu = tx
        .arena_mut()
        .intern_name_str(NameId::ANONYMOUS, "u_undecl");
    let lu = tx.arena_mut().intern_level(LevelNode::Param(nu));
    let bad_sort = tx.arena_mut().intern_sort(lu);
    let bad_lvl_app = tx.arena_mut().intern_app(e_f1, bad_sort);
    assert!(
        tx.infer_expr(&ctx, bad_lvl_app, &[]).is_err(),
        "undeclared universe param inside closed-env app must be rejected"
    );

    // Also verify FVar-bearing open app vs closed app reflexivity.
    let mut octx = LocalCtx::new();
    let fv = FVarId(7);
    octx.push_local(fv, nx, e_t).unwrap();
    let efv = tx.arena_mut().intern_fvar(fv);
    let open_mk = tx.arena_mut().intern_app(e_mk, efv);
    let inferred = tx.infer_expr(&octx, open_mk, &[]).expect("infer mk fv");
    let expected = tx.arena_mut().intern_app(e_box, efv);
    assert!(tx.is_def_eq(&octx, inferred, expected, &[]).expect("defeq"));
    tx.rollback();
}

#[test]
fn eval_app_closed_deep_nesting_uses_iter_fallback_on_1mib_stack() {
    let handle = std::thread::Builder::new()
        .name("eval-app-closed-1mib".into())
        .stack_size(1 << 20)
        .spawn(|| {
            let mut a = GlobalArena::new();
            let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
            let type0 = a.intern_sort(l1);
            let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
            let n_t = a.intern_name_str(NameId::ANONYMOUS, "T");
            a.push_decl(Decl::Axiom {
                name: n_t,
                level_params: Box::default(),
                ty: type0,
                is_unsafe: false,
            });
            let e_t = a.intern_const(n_t, &[]);
            let n_c = a.intern_name_str(NameId::ANONYMOUS, "c");
            a.push_decl(Decl::Axiom {
                name: n_c,
                level_params: Box::default(),
                ty: e_t,
                is_unsafe: false,
            });
            let e_c = a.intern_const(n_c, &[]);
            let n_s = a.intern_name_str(NameId::ANONYMOUS, "s");
            let s_ty = a.intern_forall(nx, e_t, e_t, BinderInfo::Default);
            a.push_decl(Decl::Axiom {
                name: n_s,
                level_params: Box::default(),
                ty: s_ty,
                is_unsafe: false,
            });
            let e_s = a.intern_const(n_s, &[]);

            let mut deep = e_c;
            for _ in 0..350 {
                deep = a.intern_app(e_s, deep);
            }
            let n_deep = a.intern_name_str(NameId::ANONYMOUS, "deepDef");
            a.push_decl(Decl::Definition {
                name: n_deep,
                level_params: Box::default(),
                ty: e_t,
                val: deep,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: vec![n_deep].into(),
            });

            let (session_res, _) = V2Session::from_arena(&a, default_cfg());
            assert!(
                session_res.is_ok(),
                "350-deep closed app must verify cleanly via eval_iter_v fallback"
            );
        })
        .expect("spawn 1MiB thread");
    handle.join().expect("1MiB stack thread completed cleanly");
}
