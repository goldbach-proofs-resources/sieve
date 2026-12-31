use fast_lean_kernel::{
    arena::intern::GlobalArena,
    kernel::{decl::CheckConfig, CheckPolicy, LocalCtx, V2Session},
    types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, FVarId, InductiveInfo,
        LevelId, LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    },
};

struct NatBoxEnv {
    arena: GlobalArena,
    prop: ExprId,
    e_nat: ExprId,
    e_zero: ExprId,
    e_succ: ExprId,
    e_rec_type0: ExprId,
    e_box: ExprId,
    e_box_mk: ExprId,
    e_box_rec_type0: ExprId,
    n_p: NameId,
    n_hp: NameId,
    n_x: NameId,
}

fn build_nat_box_env() -> NatBoxEnv {
    let mut a = GlobalArena::new();
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let prop = a.intern_sort(LevelId::ZERO);
    let type0 = a.intern_sort(l1);
    let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = a.intern_level(LevelNode::Param(nu));
    let sort_u = a.intern_sort(lu);
    let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
    let np = a.intern_name_str(NameId::ANONYMOUS, "P");
    let nhp = a.intern_name_str(NameId::ANONYMOUS, "hp");
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let b3 = a.intern_bvar(3);

    // Canonical `Nat` inductive.
    let n_nat = a.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = a.intern_name_str(n_nat, "zero");
    let n_succ = a.intern_name_str(n_nat, "succ");
    let n_rec = a.intern_name_str(n_nat, "rec");
    let e_nat = a.intern_const(n_nat, &[]);
    let e_zero = a.intern_const(n_zero, &[]);
    let e_succ = a.intern_const(n_succ, &[]);
    let e_rec_u = a.intern_const(n_rec, &[lu]);
    let e_rec_type0 = a.intern_const(n_rec, &[l1]);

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
        a.intern_forall(nx, mot, t, BinderInfo::Implicit)
    };
    let rhs_zero = {
        let t = a.intern_lam(nx, m_succ, b1, BinderInfo::Default);
        let t = a.intern_lam(nx, m_zero, t, BinderInfo::Default);
        a.intern_lam(nx, mot, t, BinderInfo::Implicit)
    };
    let rec_call = {
        let t = a.intern_app(e_rec_u, b3);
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
        a.intern_lam(nx, mot, t, BinderInfo::Implicit)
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

    // Wrapper `Box (P : Prop) : Type 0` with `Box.mk (val : Nat) (h : P) : Box P` so an erased
    // proof local `hp : P` makes a numerically closed `Nat` term open (`top(term) != 0`).
    let n_box = a.intern_name_str(NameId::ANONYMOUS, "Box");
    let n_box_mk = a.intern_name_str(n_box, "mk");
    let n_box_rec = a.intern_name_str(n_box, "rec");
    let e_box = a.intern_const(n_box, &[]);
    let e_box_mk = a.intern_const(n_box_mk, &[]);
    let e_box_rec_type0 = a.intern_const(n_box_rec, &[l1]);

    let box_ty = a.intern_forall(np, prop, type0, BinderInfo::Default);
    let box_b2 = a.intern_app(e_box, b2);
    let mk_inner = a.intern_forall(nhp, b1, box_b2, BinderInfo::Default);
    let mk_mid = a.intern_forall(nx, e_nat, mk_inner, BinderInfo::Default);
    let mk_ty = a.intern_forall(np, prop, mk_mid, BinderInfo::Default);

    let box_b0 = a.intern_app(e_box, b0);
    let box_mot = a.intern_forall(nx, box_b0, sort_u, BinderInfo::Default);
    let mk_val_h = a.intern_app(e_box_mk, b3);
    let mk_val_h = a.intern_app(mk_val_h, b1);
    let mk_val_h = a.intern_app(mk_val_h, b0);
    let m_mk = a.intern_app(b2, mk_val_h);
    let minor_inner = a.intern_forall(nhp, b2, m_mk, BinderInfo::Default);
    let minor_ty = a.intern_forall(nx, e_nat, minor_inner, BinderInfo::Default);
    let box_b2_t = a.intern_app(e_box, b2);
    let m_t = a.intern_app(b2, b0);
    let br3 = a.intern_forall(nx, box_b2_t, m_t, BinderInfo::Default);
    let br2 = a.intern_forall(nx, minor_ty, br3, BinderInfo::Default);
    let br1 = a.intern_forall(nx, box_mot, br2, BinderInfo::Implicit);
    let box_rec_ty = a.intern_forall(np, prop, br1, BinderInfo::Implicit);

    let box_rule_body = a.intern_app(b2, b1);
    let box_rule_body = a.intern_app(box_rule_body, b0);
    let box_rule_body = a.intern_lam(nhp, b3, box_rule_body, BinderInfo::Default);
    let box_rule_body = a.intern_lam(nx, e_nat, box_rule_body, BinderInfo::Default);
    let box_rule_body = a.intern_lam(nx, minor_ty, box_rule_body, BinderInfo::Default);
    let box_rule_body = a.intern_lam(nx, box_mot, box_rule_body, BinderInfo::Implicit);
    let box_rule_body = a.intern_lam(np, prop, box_rule_body, BinderInfo::Implicit);

    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_box,
            level_params: Box::default(),
            ty: box_ty,
            num_params: 1,
            num_indices: 0,
            all: vec![n_box].into(),
            ctors: vec![n_box_mk].into(),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_box_mk,
            level_params: Box::default(),
            ty: mk_ty,
            indep_ind: n_box,
            cidx: 0,
            num_params: 1,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_box_rec,
            level_params: vec![nu].into(),
            ty: box_rec_ty,
            all: vec![n_box].into(),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecursorRule {
                ctor: n_box_mk,
                nfields: 2,
                rhs: box_rule_body,
            }]
            .into(),
            k: false,
            is_unsafe: false,
        }],
    );

    NatBoxEnv {
        arena: a,
        prop,
        e_nat,
        e_zero,
        e_succ,
        e_rec_type0,
        e_box,
        e_box_mk,
        e_box_rec_type0,
        n_p: np,
        n_hp: nhp,
        n_x: nx,
    }
}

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
fn short_probe_solves_open_proof_carrying_nat_rec_and_rejects_mismatch() {
    let mut env = build_nat_box_env();
    let a = &mut env.arena;

    // `boxVal (P : Prop) (b : Box P) : Nat := Box.rec (fun _ => Nat) (fun v _ => v) b`
    let b0 = a.intern_bvar(0);
    let b1 = a.intern_bvar(1);
    let b2 = a.intern_bvar(2);
    let box_b0 = a.intern_app(env.e_box, b0);
    let box_b1 = a.intern_app(env.e_box, b1);
    let mot_nat = a.intern_lam(env.n_x, box_b1, env.e_nat, BinderInfo::Default);
    let minor_v = a.intern_lam(env.n_hp, b2, b1, BinderInfo::Default);
    let minor_v = a.intern_lam(env.n_x, env.e_nat, minor_v, BinderInfo::Default);
    let rec_call = a.intern_app(env.e_box_rec_type0, b1);
    let rec_call = a.intern_app(rec_call, mot_nat);
    let rec_call = a.intern_app(rec_call, minor_v);
    let rec_call = a.intern_app(rec_call, b0);
    let box_val_body = a.intern_lam(env.n_x, box_b0, rec_call, BinderInfo::Default);
    let box_val_body = a.intern_lam(env.n_p, env.prop, box_val_body, BinderInfo::Default);
    let box_val_ty = a.intern_forall(env.n_x, box_b0, env.e_nat, BinderInfo::Default);
    let box_val_ty = a.intern_forall(env.n_p, env.prop, box_val_ty, BinderInfo::Default);
    let n_box_val = a.intern_name_str(NameId::ANONYMOUS, "boxVal");
    a.push_decl(Decl::Definition {
        name: n_box_val,
        level_params: Box::default(),
        ty: box_val_ty,
        val: box_val_body,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_box_val].into(),
    });
    let e_box_val = a.intern_const(n_box_val, &[]);

    let (session_res, _) = V2Session::from_arena(&env.arena, default_cfg());
    let mut session = session_res.expect("valid base arena");
    let mut tx = session.begin_tx(&mut env.arena);

    // Under local context `(P : Prop) (hp : P)`, build:
    // `Nat.succ (Nat.rec (fun _ => Nat) (boxVal P (Box.mk P 0 hp)) (fun _ ih => Nat.succ ih) 2100)`
    // This mirrors `Init.Data.Char`: open because of `hp : P`, numerically closed to `2101`,
    // and requires >4096 compute fuel (~42K).
    let mut ctx = LocalCtx::new();
    let f_p = FVarId(1);
    let f_hp = FVarId(2);
    ctx.push_local(f_p, env.n_p, env.prop).unwrap();
    let e_fp = tx.arena_mut().intern_fvar(f_p);
    ctx.push_local(f_hp, env.n_hp, e_fp).unwrap();
    let e_fhp = tx.arena_mut().intern_fvar(f_hp);

    let nat_0 = tx.arena_mut().intern_nat_u64(0);
    let nat_2100 = tx.arena_mut().intern_nat_u64(2100);
    let nat_2101 = tx.arena_mut().intern_nat_u64(2101);
    let boxed = tx.arena_mut().intern_app(env.e_box_mk, e_fp);
    let boxed = tx.arena_mut().intern_app(boxed, nat_0);
    let boxed = tx.arena_mut().intern_app(boxed, e_fhp);
    let base_zero = tx.arena_mut().intern_app(e_box_val, e_fp);
    let base_zero = tx.arena_mut().intern_app(base_zero, boxed);

    let b0 = tx.arena_mut().intern_bvar(0);
    let nat_mot = tx
        .arena_mut()
        .intern_lam(env.n_x, env.e_nat, env.e_nat, BinderInfo::Default);
    let step_succ = tx.arena_mut().intern_app(env.e_succ, b0);
    let step_lam = tx
        .arena_mut()
        .intern_lam(env.n_x, env.e_nat, step_succ, BinderInfo::Default);
    let step_lam = tx
        .arena_mut()
        .intern_lam(env.n_x, env.e_nat, step_lam, BinderInfo::Default);
    let rec_term = tx.arena_mut().intern_app(env.e_rec_type0, nat_mot);
    let rec_term = tx.arena_mut().intern_app(rec_term, base_zero);
    let rec_term = tx.arena_mut().intern_app(rec_term, step_lam);
    let rec_term = tx.arena_mut().intern_app(rec_term, nat_2100);
    let lhs = tx.arena_mut().intern_app(env.e_succ, rec_term);

    assert!(tx.is_def_eq(&ctx, lhs, nat_2101, &[]).expect("lhs=2101"));
    assert!(tx.is_def_eq(&ctx, nat_2101, lhs, &[]).expect("2101=lhs"));
    assert!(!tx.is_def_eq(&ctx, lhs, nat_2100, &[]).expect("lhs!=2100"));
    assert!(!tx.is_def_eq(&ctx, nat_2100, lhs, &[]).expect("2100!=lhs"));
    tx.rollback();
}

#[test]
fn iterative_small_vs_nat_succ_peel_handles_deep_chains_on_1mib_stack() {
    let handle = std::thread::Builder::new()
        .name("nat-succ-peel-1mib".into())
        .stack_size(1 << 20)
        .spawn(|| {
            let mut env = build_nat_box_env();
            let (session_res, _) = V2Session::from_arena(&env.arena, default_cfg());
            let mut session = session_res.expect("valid base arena");
            let mut tx = session.begin_tx(&mut env.arena);

            let mut ctx = LocalCtx::new();
            let f_n = FVarId(1);
            ctx.push_local(f_n, env.n_x, env.e_nat).unwrap();
            let e_fn = tx.arena_mut().intern_fvar(f_n);

            const DEPTH: u64 = 3000;
            let mut succ_open = e_fn;
            let mut succ_closed = env.e_zero;
            for _ in 0..DEPTH {
                succ_open = tx.arena_mut().intern_app(env.e_succ, succ_open);
                succ_closed = tx.arena_mut().intern_app(env.e_succ, succ_closed);
            }
            let lit_depth = tx.arena_mut().intern_nat_u64(DEPTH);
            let lit_minus1 = tx.arena_mut().intern_nat_u64(DEPTH - 1);

            assert!(!tx
                .is_def_eq(&ctx, lit_depth, succ_open, &[])
                .expect("small vs deep open succ"));
            assert!(!tx
                .is_def_eq(&ctx, succ_open, lit_depth, &[])
                .expect("deep open succ vs small"));
            assert!(tx
                .is_def_eq(&ctx, lit_depth, succ_closed, &[])
                .expect("small vs deep closed succ"));
            assert!(tx
                .is_def_eq(&ctx, succ_closed, lit_depth, &[])
                .expect("deep closed succ vs small"));
            assert!(!tx
                .is_def_eq(&ctx, lit_minus1, succ_closed, &[])
                .expect("off-by-one small vs deep closed succ"));
            tx.rollback();
        })
        .expect("spawn 1MiB thread");
    handle.join().expect("1MiB stack thread completed cleanly");
}
