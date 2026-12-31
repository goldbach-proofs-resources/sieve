use fast_lean_kernel::{
    arena::intern::GlobalArena,
    kernel::{decl::CheckConfig, CheckPolicy, LocalCtx, V2Session},
    types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, LevelId,
        LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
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

struct BasePrelude {
    a: GlobalArena,
    l1: LevelId,
    prop: ExprId,
    type0: ExprId,
    nx: NameId,
    e_nat: ExprId,
    e_zero: ExprId,
    e_succ: ExprId,
    e_nat_rec_t0: ExprId,
    e_nat_add: ExprId,
    e_nat_beq: ExprId,
    e_nat_ble: ExprId,
    e_bool: ExprId,
    e_false: ExprId,
    e_true: ExprId,
    e_bool_rec_t0: ExprId,
    e_eq_t0: ExprId,
    e_refl_t0: ExprId,
}

fn app_n(a: &mut GlobalArena, mut f: ExprId, args: &[ExprId]) -> ExprId {
    for &arg in args {
        f = a.intern_app(f, arg);
    }
    f
}

fn nat_lit(a: &mut GlobalArena, e_zero: ExprId, e_succ: ExprId, n: u32) -> ExprId {
    let mut cur = e_zero;
    for _ in 0..n {
        cur = a.intern_app(e_succ, cur);
    }
    cur
}

fn build_prelude() -> BasePrelude {
    let mut a = GlobalArena::new();
    let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
    let prop = a.intern_sort(LevelId::ZERO);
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

    // 1. Canonical `Nat`
    let n_nat = a.intern_name_str(NameId::ANONYMOUS, "Nat");
    let n_zero = a.intern_name_str(n_nat, "zero");
    let n_succ = a.intern_name_str(n_nat, "succ");
    let n_nat_rec = a.intern_name_str(n_nat, "rec");
    let e_nat = a.intern_const(n_nat, &[]);
    let e_zero = a.intern_const(n_zero, &[]);
    let e_succ = a.intern_const(n_succ, &[]);
    let e_nat_rec_u = a.intern_const(n_nat_rec, &[lu]);
    let e_nat_rec_t0 = a.intern_const(n_nat_rec, &[l1]);

    let succ_ty = a.intern_forall(nx, e_nat, e_nat, BinderInfo::Default);
    let nat_mot = a.intern_forall(nx, e_nat, sort_u, BinderInfo::Default);
    let nat_mz = a.intern_app(b0, e_zero);
    let nat_ih = a.intern_app(b2, b0);
    let succ_b1 = a.intern_app(e_succ, b1);
    let nat_ms_ret = a.intern_app(b3, succ_b1);
    let nat_ms_in = a.intern_forall(nx, nat_ih, nat_ms_ret, BinderInfo::Default);
    let nat_ms = a.intern_forall(nx, e_nat, nat_ms_in, BinderInfo::Default);
    let nat_rec_ret = a.intern_app(b3, b0);
    let nat_rec_ty = {
        let t = a.intern_forall(nx, e_nat, nat_rec_ret, BinderInfo::Default);
        let t = a.intern_forall(nx, nat_ms, t, BinderInfo::Default);
        let t = a.intern_forall(nx, nat_mz, t, BinderInfo::Default);
        a.intern_forall(nx, nat_mot, t, BinderInfo::Implicit)
    };
    let nat_rhs_z = {
        let t = a.intern_lam(nx, nat_ms, b1, BinderInfo::Default);
        let t = a.intern_lam(nx, nat_mz, t, BinderInfo::Default);
        a.intern_lam(nx, nat_mot, t, BinderInfo::Implicit)
    };
    let nat_rec_call = app_n(&mut a, e_nat_rec_u, &[b3, b2, b1, b0]);
    let nat_rhs_s_body = app_n(&mut a, b1, &[b0, nat_rec_call]);
    let nat_rhs_s = {
        let t = a.intern_lam(nx, e_nat, nat_rhs_s_body, BinderInfo::Default);
        let t = a.intern_lam(nx, nat_ms, t, BinderInfo::Default);
        let t = a.intern_lam(nx, nat_mz, t, BinderInfo::Default);
        a.intern_lam(nx, nat_mot, t, BinderInfo::Implicit)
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
            name: n_nat_rec,
            level_params: vec![nu].into(),
            ty: nat_rec_ty,
            all: vec![n_nat].into(),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: vec![
                RecursorRule {
                    ctor: n_zero,
                    nfields: 0,
                    rhs: nat_rhs_z,
                },
                RecursorRule {
                    ctor: n_succ,
                    nfields: 1,
                    rhs: nat_rhs_s,
                },
            ]
            .into(),
            k: false,
            is_unsafe: false,
        }],
    );

    // 2. Canonical `Bool`
    let n_bool = a.intern_name_str(NameId::ANONYMOUS, "Bool");
    let n_false = a.intern_name_str(n_bool, "false");
    let n_true = a.intern_name_str(n_bool, "true");
    let n_bool_rec = a.intern_name_str(n_bool, "rec");
    let e_bool = a.intern_const(n_bool, &[]);
    let e_false = a.intern_const(n_false, &[]);
    let e_true = a.intern_const(n_true, &[]);
    let e_bool_rec_t0 = a.intern_const(n_bool_rec, &[l1]);

    let bool_mot = a.intern_forall(nx, e_bool, sort_u, BinderInfo::Default);
    let bool_mf = a.intern_app(b0, e_false);
    let bool_mt = a.intern_app(b1, e_true);
    let bool_rec_ret = a.intern_app(b3, b0);
    let bool_rec_ty = {
        let t = a.intern_forall(nx, e_bool, bool_rec_ret, BinderInfo::Default);
        let t = a.intern_forall(nx, bool_mt, t, BinderInfo::Default);
        let t = a.intern_forall(nx, bool_mf, t, BinderInfo::Default);
        a.intern_forall(nx, bool_mot, t, BinderInfo::Implicit)
    };
    let bool_rhs_f = {
        let t = a.intern_lam(nx, bool_mt, b1, BinderInfo::Default);
        let t = a.intern_lam(nx, bool_mf, t, BinderInfo::Default);
        a.intern_lam(nx, bool_mot, t, BinderInfo::Implicit)
    };
    let bool_rhs_t = {
        let t = a.intern_lam(nx, bool_mt, b0, BinderInfo::Default);
        let t = a.intern_lam(nx, bool_mf, t, BinderInfo::Default);
        a.intern_lam(nx, bool_mot, t, BinderInfo::Implicit)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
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
        }],
        vec![
            ConstructorInfo {
                name: n_false,
                level_params: Box::default(),
                ty: e_bool,
                indep_ind: n_bool,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: n_true,
                level_params: Box::default(),
                ty: e_bool,
                indep_ind: n_bool,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: n_bool_rec,
            level_params: vec![nu].into(),
            ty: bool_rec_ty,
            all: vec![n_bool].into(),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: vec![
                RecursorRule {
                    ctor: n_false,
                    nfields: 0,
                    rhs: bool_rhs_f,
                },
                RecursorRule {
                    ctor: n_true,
                    nfields: 0,
                    rhs: bool_rhs_t,
                },
            ]
            .into(),
            k: false,
            is_unsafe: false,
        }],
    );

    // 3. Canonical `Eq`
    let n_eq = a.intern_name_str(NameId::ANONYMOUS, "Eq");
    let n_refl = a.intern_name_str(n_eq, "refl");
    let n_eq_rec = a.intern_name_str(n_eq, "rec");
    let e_eq_u = a.intern_const(n_eq, &[lu]);
    let e_eq_t0 = a.intern_const(n_eq, &[l1]);
    let e_refl_t0 = a.intern_const(n_refl, &[l1]);
    let nv = a.intern_name_str(NameId::ANONYMOUS, "v");
    let lv = a.intern_level(LevelNode::Param(nv));
    let sort_v = a.intern_sort(lv);

    let eq_ty = {
        let t = a.intern_forall(nx, b1, prop, BinderInfo::Default);
        let t = a.intern_forall(nx, b0, t, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Implicit)
    };
    let refl_ret = app_n(&mut a, e_eq_u, &[b1, b0, b0]);
    let refl_ty = {
        let t = a.intern_forall(nx, b0, refl_ret, BinderInfo::Default);
        a.intern_forall(nx, sort_u, t, BinderInfo::Implicit)
    };
    let eq_mot_inner = {
        let eq_ab = app_n(&mut a, e_eq_u, &[b2, b1, b0]);
        a.intern_forall(nx, eq_ab, sort_v, BinderInfo::Default)
    };
    let eq_mot = a.intern_forall(nx, b1, eq_mot_inner, BinderInfo::Default);
    let eq_minor = {
        let e_refl_u = a.intern_const(n_refl, &[lu]);
        let r_aa = app_n(&mut a, e_refl_u, &[b2, b1]);
        app_n(&mut a, b0, &[b1, r_aa])
    };
    let eq_major_ty = app_n(&mut a, e_eq_u, &[b4, b3, b0]);
    let eq_rec_ret = app_n(&mut a, b3, &[b1, b0]);
    let eq_rec_ty = {
        let t = a.intern_forall(nx, eq_major_ty, eq_rec_ret, BinderInfo::Default);
        let t = a.intern_forall(nx, b3, t, BinderInfo::Default);
        let t = a.intern_forall(nx, eq_minor, t, BinderInfo::Default);
        let t = a.intern_forall(nx, eq_mot, t, BinderInfo::Implicit);
        let t = a.intern_forall(nx, b0, t, BinderInfo::Implicit);
        a.intern_forall(nx, sort_u, t, BinderInfo::Implicit)
    };
    let eq_rhs = {
        let t = a.intern_lam(nx, eq_minor, b0, BinderInfo::Default);
        let t = a.intern_lam(nx, eq_mot, t, BinderInfo::Implicit);
        let t = a.intern_lam(nx, b0, t, BinderInfo::Implicit);
        a.intern_lam(nx, sort_u, t, BinderInfo::Implicit)
    };
    a.push_inductive_block(
        vec![InductiveInfo {
            name: n_eq,
            level_params: vec![nu].into(),
            ty: eq_ty,
            num_params: 2,
            num_indices: 1,
            all: vec![n_eq].into(),
            ctors: vec![n_refl].into(),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_refl,
            level_params: vec![nu].into(),
            ty: refl_ty,
            indep_ind: n_eq,
            cidx: 0,
            num_params: 2,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_eq_rec,
            level_params: vec![lv_name(nv), nu].into(),
            ty: eq_rec_ty,
            all: vec![n_eq].into(),
            num_params: 2,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecursorRule {
                ctor: n_refl,
                nfields: 0,
                rhs: eq_rhs,
            }]
            .into(),
            k: true,
            is_unsafe: false,
        }],
    );

    // 4. Canonical `Nat.add`, `Nat.beq`, `Nat.ble`
    let nat_nat_nat = {
        let t = a.intern_forall(nx, e_nat, e_nat, BinderInfo::Default);
        a.intern_forall(nx, e_nat, t, BinderInfo::Default)
    };
    let nat_nat_bool = {
        let t = a.intern_forall(nx, e_nat, e_bool, BinderInfo::Default);
        a.intern_forall(nx, e_nat, t, BinderInfo::Default)
    };
    let mot_nat = a.intern_lam(nx, e_nat, e_nat, BinderInfo::Default);
    let mot_nat_bool = {
        let t = a.intern_forall(nx, e_nat, e_bool, BinderInfo::Default);
        a.intern_lam(nx, e_nat, t, BinderInfo::Default)
    };
    let mot_bool = a.intern_lam(nx, e_nat, e_bool, BinderInfo::Default);

    // `Nat.add := λ x y => Nat.rec (λ _ => Nat) x (λ _ ih => Nat.succ ih) y`
    let n_nat_add = a.intern_name_str(n_nat, "add");
    let add_step = {
        let s = a.intern_app(e_succ, b0);
        let t = a.intern_lam(nx, e_nat, s, BinderInfo::Default);
        a.intern_lam(nx, e_nat, t, BinderInfo::Default)
    };
    let add_body = app_n(&mut a, e_nat_rec_t0, &[mot_nat, b1, add_step, b0]);
    let add_val = {
        let t = a.intern_lam(nx, e_nat, add_body, BinderInfo::Default);
        a.intern_lam(nx, e_nat, t, BinderInfo::Default)
    };
    a.push_decl(Decl::Definition {
        name: n_nat_add,
        level_params: Box::default(),
        ty: nat_nat_nat,
        val: add_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_nat_add].into(),
    });
    let e_nat_add = a.intern_const(n_nat_add, &[]);

    // `Nat.beq := λ x => Nat.rec (λ _ => Nat -> Bool) (λ y => Nat.rec (λ _ => Bool) true (λ _ _ => false) y) (λ _ ih y => Nat.rec (λ _ => Bool) false (λ y' _ => ih y') y) x`
    let n_nat_beq = a.intern_name_str(n_nat, "beq");
    let beq_z = {
        let const_f = {
            let t = a.intern_lam(nx, e_bool, e_false, BinderInfo::Default);
            a.intern_lam(nx, e_nat, t, BinderInfo::Default)
        };
        let r = app_n(&mut a, e_nat_rec_t0, &[mot_bool, e_true, const_f, b0]);
        a.intern_lam(nx, e_nat, r, BinderInfo::Default)
    };
    let beq_s = {
        // binders: x', ih (#3 in inner), y, y' (#1 in inner), _ (#0)
        let ih_y = a.intern_app(b3, b1);
        let inner_s = {
            let t = a.intern_lam(nx, e_bool, ih_y, BinderInfo::Default);
            a.intern_lam(nx, e_nat, t, BinderInfo::Default)
        };
        let r = app_n(&mut a, e_nat_rec_t0, &[mot_bool, e_false, inner_s, b0]);
        let t = a.intern_lam(nx, e_nat, r, BinderInfo::Default);
        let ih_ty = a.intern_forall(nx, e_nat, e_bool, BinderInfo::Default);
        let t = a.intern_lam(nx, ih_ty, t, BinderInfo::Default);
        a.intern_lam(nx, e_nat, t, BinderInfo::Default)
    };
    let beq_body = app_n(&mut a, e_nat_rec_t0, &[mot_nat_bool, beq_z, beq_s, b0]);
    let beq_val = a.intern_lam(nx, e_nat, beq_body, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_nat_beq,
        level_params: Box::default(),
        ty: nat_nat_bool,
        val: beq_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_nat_beq].into(),
    });
    let e_nat_beq = a.intern_const(n_nat_beq, &[]);

    // `Nat.ble := λ x => Nat.rec (λ _ => Nat -> Bool) (λ _ => true) (λ _ ih y => Nat.rec (λ _ => Bool) false (λ y' _ => ih y') y) x`
    let n_nat_ble = a.intern_name_str(n_nat, "ble");
    let ble_z = a.intern_lam(nx, e_nat, e_true, BinderInfo::Default);
    let ble_body = app_n(&mut a, e_nat_rec_t0, &[mot_nat_bool, ble_z, beq_s, b0]);
    let ble_val = a.intern_lam(nx, e_nat, ble_body, BinderInfo::Default);
    a.push_decl(Decl::Definition {
        name: n_nat_ble,
        level_params: Box::default(),
        ty: nat_nat_bool,
        val: ble_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_nat_ble].into(),
    });
    let e_nat_ble = a.intern_const(n_nat_ble, &[]);

    BasePrelude {
        a,
        l1,
        prop,
        type0,
        nx,
        e_nat,
        e_zero,
        e_succ,
        e_nat_rec_t0,
        e_nat_add,
        e_nat_beq,
        e_nat_ble,
        e_bool,
        e_false,
        e_true,
        e_bool_rec_t0,
        e_eq_t0,
        e_refl_t0,
    }
}

fn lv_name(n: NameId) -> NameId {
    n
}

#[test]
fn double_rec_eta_promoted_self_rec_and_partial_application() {
    let mut env = build_prelude();
    let nx = env.nx;
    let l1 = env.l1;
    let type0 = env.type0;
    let nu = env.a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = env.a.intern_level(LevelNode::Param(nu));
    let sort_u = env.a.intern_sort(lu);
    let b0 = env.a.intern_bvar(0);
    let b1 = env.a.intern_bvar(1);
    let b2 = env.a.intern_bvar(2);
    let b3 = env.a.intern_bvar(3);
    let b4 = env.a.intern_bvar(4);
    let b6 = env.a.intern_bvar(6);

    // 2-ctor recursive list `MyList : Type 0` (`nil`, `cons (hd : Nat) (tl : MyList)`).
    let n_list = env.a.intern_name_str(NameId::ANONYMOUS, "MyList");
    let n_nil = env.a.intern_name_str(n_list, "nil");
    let n_cons = env.a.intern_name_str(n_list, "cons");
    let n_lrec = env.a.intern_name_str(n_list, "rec");
    let e_list = env.a.intern_const(n_list, &[]);
    let e_nil = env.a.intern_const(n_nil, &[]);
    let e_cons = env.a.intern_const(n_cons, &[]);
    let e_lrec_u = env.a.intern_const(n_lrec, &[lu]);
    let e_lrec_t0 = env.a.intern_const(n_lrec, &[l1]);

    let cons_ty = {
        let t = env.a.intern_forall(nx, e_list, e_list, BinderInfo::Default);
        env.a.intern_forall(nx, env.e_nat, t, BinderInfo::Default)
    };
    let mot = env.a.intern_forall(nx, e_list, sort_u, BinderInfo::Default);
    let m_nil = env.a.intern_app(b0, e_nil);
    let m_cons = {
        // mot=#3, m_nil=#2, hd=#1, tl=#0 -> ih : mot tl, ret : mot (cons hd tl)
        let ih_ty = env.a.intern_app(b3, b0);
        let c_ht = app_n(&mut env.a, e_cons, &[b2, b1]);
        let ret = env.a.intern_app(b4, c_ht);
        let t = env.a.intern_forall(nx, ih_ty, ret, BinderInfo::Default);
        let t = env.a.intern_forall(nx, e_list, t, BinderInfo::Default);
        env.a.intern_forall(nx, env.e_nat, t, BinderInfo::Default)
    };
    let lrec_ty = {
        let ret = env.a.intern_app(b3, b0);
        let t = env.a.intern_forall(nx, e_list, ret, BinderInfo::Default);
        let t = env.a.intern_forall(nx, m_cons, t, BinderInfo::Default);
        let t = env.a.intern_forall(nx, m_nil, t, BinderInfo::Default);
        env.a.intern_forall(nx, mot, t, BinderInfo::Implicit)
    };
    let rhs_nil = {
        let t = env.a.intern_lam(nx, m_cons, b1, BinderInfo::Default);
        let t = env.a.intern_lam(nx, m_nil, t, BinderInfo::Default);
        env.a.intern_lam(nx, mot, t, BinderInfo::Implicit)
    };
    let rhs_cons = {
        // mot=#4, m_nil=#3, m_cons=#2, hd=#1, tl=#0
        let ih = app_n(&mut env.a, e_lrec_u, &[b4, b3, b2, b0]);
        let body = app_n(&mut env.a, b2, &[b1, b0, ih]);
        let t = env.a.intern_lam(nx, e_list, body, BinderInfo::Default);
        let t = env.a.intern_lam(nx, env.e_nat, t, BinderInfo::Default);
        let t = env.a.intern_lam(nx, m_cons, t, BinderInfo::Default);
        let t = env.a.intern_lam(nx, m_nil, t, BinderInfo::Default);
        env.a.intern_lam(nx, mot, t, BinderInfo::Implicit)
    };
    env.a.push_inductive_block(
        vec![InductiveInfo {
            name: n_list,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: vec![n_list].into(),
            ctors: vec![n_nil, n_cons].into(),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: n_nil,
                level_params: Box::default(),
                ty: e_list,
                indep_ind: n_list,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: n_cons,
                level_params: Box::default(),
                ty: cons_ty,
                indep_ind: n_list,
                cidx: 1,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: n_lrec,
            level_params: vec![nu].into(),
            ty: lrec_ty,
            all: vec![n_list].into(),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: vec![
                RecursorRule {
                    ctor: n_nil,
                    nfields: 0,
                    rhs: rhs_nil,
                },
                RecursorRule {
                    ctor: n_cons,
                    nfields: 2,
                    rhs: rhs_cons,
                },
            ]
            .into(),
            k: false,
            is_unsafe: false,
        }],
    );

    // `mySum : MyList -> Nat` (1-arg top-level self-rec + `TailNatBin` in-loop `'tco` + `Need::Right`).
    let n_sum = env.a.intern_name_str(NameId::ANONYMOUS, "mySum");
    let sum_ty = env
        .a
        .intern_forall(nx, e_list, env.e_nat, BinderInfo::Default);
    let mot_l_nat = env.a.intern_lam(nx, e_list, env.e_nat, BinderInfo::Default);
    let sum_cons = {
        let add = app_n(&mut env.a, env.e_nat_add, &[b2, b0]);
        let t = env.a.intern_lam(nx, env.e_nat, add, BinderInfo::Default);
        let t = env.a.intern_lam(nx, e_list, t, BinderInfo::Default);
        env.a.intern_lam(nx, env.e_nat, t, BinderInfo::Default)
    };
    let sum_body = app_n(
        &mut env.a,
        e_lrec_t0,
        &[mot_l_nat, env.e_zero, sum_cons, b0],
    );
    let sum_val = env.a.intern_lam(nx, e_list, sum_body, BinderInfo::Default);
    env.a.push_decl(Decl::Definition {
        name: n_sum,
        level_params: Box::default(),
        ty: sum_ty,
        val: sum_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_sum].into(),
    });
    let e_sum = env.a.intern_const(n_sum, &[]);

    // `myEq : MyList -> MyList -> Bool` via double-structural eta-promoted `MyList.rec -> MyList.rec`
    // using BOTH outer `ih1` and inner `ih2` (tests `try_compile_self_rec` + `InnerSelfRecCall`!).
    // Semantics: true iff lists have equal elements, EXCEPT when hd1 < hd2 it checks inner `ih2`
    // (`myEq l1 tl2`), exercising BOTH `BrecRecCall` and `InnerSelfRecCall` in one function.
    let n_subseq = env.a.intern_name_str(NameId::ANONYMOUS, "mySubseq");
    let list_to_bool = env
        .a
        .intern_forall(nx, e_list, env.e_bool, BinderInfo::Default);
    let subseq_ty = env
        .a
        .intern_forall(nx, e_list, list_to_bool, BinderInfo::Default);
    let mot_l_lb = env
        .a
        .intern_lam(nx, e_list, list_to_bool, BinderInfo::Default);
    let mot_l_bool = env
        .a
        .intern_lam(nx, e_list, env.e_bool, BinderInfo::Default);
    let mot_b_bool = env
        .a
        .intern_lam(nx, env.e_bool, env.e_bool, BinderInfo::Default);

    // nil arm: `λ l2 => true` (empty list is subsequence of any list)
    let subseq_nil = env
        .a
        .intern_lam(nx, e_list, env.e_true, BinderInfo::Default);
    // cons arm: `λ hd1 tl1 ih1 l2 => MyList.rec (λ _ => Bool) false (λ hd2 tl2 ih2 => Bool.rec (λ _ => Bool) ih2 (ih1 tl2) (Nat.beq hd1 hd2)) l2`
    // Binders inside inner cons: hd1=#6, tl1=#5, ih1=#4, l2=#3, hd2=#2, tl2=#1, ih2=#0.
    let subseq_cons = {
        let eq_hd = app_n(&mut env.a, env.e_nat_beq, &[b6, b2]);
        let ih1_tl2 = env.a.intern_app(b4, b1);
        let branch = app_n(
            &mut env.a,
            env.e_bool_rec_t0,
            &[mot_b_bool, b0, ih1_tl2, eq_hd],
        );
        let inner_cons = {
            let t = env
                .a
                .intern_lam(nx, env.e_bool, branch, BinderInfo::Default);
            let t = env.a.intern_lam(nx, e_list, t, BinderInfo::Default);
            env.a.intern_lam(nx, env.e_nat, t, BinderInfo::Default)
        };
        let inner_rec = app_n(
            &mut env.a,
            e_lrec_t0,
            &[mot_l_bool, env.e_false, inner_cons, b0],
        );
        let t = env.a.intern_lam(nx, e_list, inner_rec, BinderInfo::Default);
        let t = env.a.intern_lam(nx, list_to_bool, t, BinderInfo::Default);
        let t = env.a.intern_lam(nx, e_list, t, BinderInfo::Default);
        env.a.intern_lam(nx, env.e_nat, t, BinderInfo::Default)
    };
    let subseq_body = app_n(
        &mut env.a,
        e_lrec_t0,
        &[mot_l_lb, subseq_nil, subseq_cons, b0],
    );
    let subseq_val = env
        .a
        .intern_lam(nx, e_list, subseq_body, BinderInfo::Default);
    env.a.push_decl(Decl::Definition {
        name: n_subseq,
        level_params: Box::default(),
        ty: subseq_ty,
        val: subseq_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_subseq].into(),
    });
    let e_subseq = env.a.intern_const(n_subseq, &[]);

    // Build lists: xs = [2, 5, 7], ys = [1, 2, 3, 5, 6, 7], zs = [1, 2, 3, 4, 6].
    let mk_list = |a: &mut GlobalArena, vals: &[u32]| {
        let mut l = e_nil;
        for &v in vals.iter().rev() {
            let nv = nat_lit(a, env.e_zero, env.e_succ, v);
            l = app_n(a, e_cons, &[nv, l]);
        }
        l
    };
    let xs = mk_list(&mut env.a, &[2, 5, 7]);
    let ys = mk_list(&mut env.a, &[1, 2, 3, 5, 6, 7]);
    let zs = mk_list(&mut env.a, &[1, 2, 3, 4, 6]);
    let n14 = nat_lit(&mut env.a, env.e_zero, env.e_succ, 14);
    let n15 = nat_lit(&mut env.a, env.e_zero, env.e_succ, 15);

    // 1. `mySum [2,5,7] = 14` (positive)
    let sum_xs = env.a.intern_app(e_sum, xs);
    let thm_sum_ty = app_n(&mut env.a, env.e_eq_t0, &[env.e_nat, sum_xs, n14]);
    let thm_sum_val = app_n(&mut env.a, env.e_refl_t0, &[env.e_nat, n14]);
    let n_thm1 = env.a.intern_name_str(NameId::ANONYMOUS, "thm_sum_ok");
    env.a.push_decl(Decl::Theorem {
        name: n_thm1,
        level_params: Box::default(),
        ty: thm_sum_ty,
        val: thm_sum_val,
        all: vec![n_thm1].into(),
    });

    // 2. `mySubseq xs ys = true` (uses both `ih1` and `ih2` via eta-promoted double-rec!)
    let sub_xy = app_n(&mut env.a, e_subseq, &[xs, ys]);
    let thm_sub1_ty = app_n(&mut env.a, env.e_eq_t0, &[env.e_bool, sub_xy, env.e_true]);
    let thm_sub1_val = app_n(&mut env.a, env.e_refl_t0, &[env.e_bool, env.e_true]);
    let n_thm2 = env.a.intern_name_str(NameId::ANONYMOUS, "thm_subseq_true");
    env.a.push_decl(Decl::Theorem {
        name: n_thm2,
        level_params: Box::default(),
        ty: thm_sub1_ty,
        val: thm_sub1_val,
        all: vec![n_thm2].into(),
    });

    // 3. `mySubseq xs zs = false` (negative result)
    let sub_xz = app_n(&mut env.a, e_subseq, &[xs, zs]);
    let thm_sub2_ty = app_n(&mut env.a, env.e_eq_t0, &[env.e_bool, sub_xz, env.e_false]);
    let thm_sub2_val = app_n(&mut env.a, env.e_refl_t0, &[env.e_bool, env.e_false]);
    let n_thm3 = env.a.intern_name_str(NameId::ANONYMOUS, "thm_subseq_false");
    env.a.push_decl(Decl::Theorem {
        name: n_thm3,
        level_params: Box::default(),
        ty: thm_sub2_ty,
        val: thm_sub2_val,
        all: vec![n_thm3].into(),
    });

    // 4. Partial application: `(λ f => f ys) (mySubseq xs) = true`
    let f_ys = env.a.intern_app(b0, ys);
    let apply_ys = env
        .a
        .intern_lam(nx, list_to_bool, f_ys, BinderInfo::Default);
    let partial_call = {
        let partial = env.a.intern_app(e_subseq, xs);
        env.a.intern_app(apply_ys, partial)
    };
    let thm_part_ty = app_n(
        &mut env.a,
        env.e_eq_t0,
        &[env.e_bool, partial_call, env.e_true],
    );
    let thm_part_val = app_n(&mut env.a, env.e_refl_t0, &[env.e_bool, env.e_true]);
    let n_thm4 = env
        .a
        .intern_name_str(NameId::ANONYMOUS, "thm_subseq_partial");
    env.a.push_decl(Decl::Theorem {
        name: n_thm4,
        level_params: Box::default(),
        ty: thm_part_ty,
        val: thm_part_val,
        all: vec![n_thm4].into(),
    });

    let (session_res, _) = V2Session::from_arena(&env.a, default_cfg());
    let mut session = session_res.expect("all positive theorems must verify");

    // 5. Soundness negative checks: forged `mySum xs = 15` and `mySubseq xs ys = false` MUST fail!
    let mut tx = session.begin_tx(&mut env.a);
    let ctx = LocalCtx::new();
    assert!(
        tx.is_def_eq(&ctx, sum_xs, n14, &[]).expect("mySum xs = 14"),
        "mySum xs must equal 14"
    );
    assert!(
        !tx.is_def_eq(&ctx, sum_xs, n15, &[])
            .expect("mySum xs != 15"),
        "forged mySum equality must be rejected"
    );
    assert!(
        !tx.is_def_eq(&ctx, sub_xy, env.e_false, &[])
            .expect("mySubseq xs ys != false"),
        "forged mySubseq equality must be rejected"
    );
    tx.rollback();
}

#[test]
fn static_proj_wrapper_chasing_tiny_nat_blt_and_hot_lam_with_tx_limit_isolation() {
    let mut env = build_prelude();
    let nx = env.nx;
    let l1 = env.l1;
    let type0 = env.type0;
    let nu = env.a.intern_name_str(NameId::ANONYMOUS, "u");
    let lu = env.a.intern_level(LevelNode::Param(nu));
    let sort_u = env.a.intern_sort(lu);
    let b0 = env.a.intern_bvar(0);
    let b1 = env.a.intern_bvar(1);
    let b2 = env.a.intern_bvar(2);
    let b3 = env.a.intern_bvar(3);
    let b4 = env.a.intern_bvar(4);

    // 1-ctor structure `Wrap (n : Nat) : Type 0` (`Wrap.mk (val : Nat)`)
    let n_wrap = env.a.intern_name_str(NameId::ANONYMOUS, "Wrap");
    let n_wmk = env.a.intern_name_str(n_wrap, "mk");
    let n_wrec = env.a.intern_name_str(n_wrap, "rec");
    let e_wrap = env.a.intern_const(n_wrap, &[]);
    let e_wmk = env.a.intern_const(n_wmk, &[]);
    let wrap_ty = env
        .a
        .intern_forall(nx, env.e_nat, type0, BinderInfo::Default);
    let wmk_ty = {
        let wb1 = env.a.intern_app(e_wrap, b1);
        let t = env.a.intern_forall(nx, env.e_nat, wb1, BinderInfo::Default);
        env.a.intern_forall(nx, env.e_nat, t, BinderInfo::Default)
    };
    let wrec_ty = {
        let wb0 = env.a.intern_app(e_wrap, b0);
        let mot = env.a.intern_forall(nx, wb0, sort_u, BinderInfo::Default);
        let mk_n_v = app_n(&mut env.a, e_wmk, &[b2, b0]);
        let m_ret = env.a.intern_app(b1, mk_n_v);
        let minor = env
            .a
            .intern_forall(nx, env.e_nat, m_ret, BinderInfo::Default);
        let wb2 = env.a.intern_app(e_wrap, b2);
        let rec_ret = env.a.intern_app(b2, b0);
        let t = env.a.intern_forall(nx, wb2, rec_ret, BinderInfo::Default);
        let t = env.a.intern_forall(nx, minor, t, BinderInfo::Default);
        let t = env.a.intern_forall(nx, mot, t, BinderInfo::Implicit);
        env.a.intern_forall(nx, env.e_nat, t, BinderInfo::Default)
    };
    let wrec_rhs = {
        let wb0 = env.a.intern_app(e_wrap, b0);
        let mot = env.a.intern_forall(nx, wb0, sort_u, BinderInfo::Default);
        let mk_n_v = app_n(&mut env.a, e_wmk, &[b2, b0]);
        let m_ret = env.a.intern_app(b1, mk_n_v);
        let minor = env
            .a
            .intern_forall(nx, env.e_nat, m_ret, BinderInfo::Default);
        let body = env.a.intern_app(b1, b0);
        let t = env.a.intern_lam(nx, env.e_nat, body, BinderInfo::Default);
        let t = env.a.intern_lam(nx, minor, t, BinderInfo::Default);
        let t = env.a.intern_lam(nx, mot, t, BinderInfo::Implicit);
        env.a.intern_lam(nx, env.e_nat, t, BinderInfo::Default)
    };
    env.a.push_inductive_block(
        vec![InductiveInfo {
            name: n_wrap,
            level_params: Box::default(),
            ty: wrap_ty,
            num_params: 1,
            num_indices: 0,
            all: vec![n_wrap].into(),
            ctors: vec![n_wmk].into(),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_wmk,
            level_params: Box::default(),
            ty: wmk_ty,
            indep_ind: n_wrap,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_wrec,
            level_params: vec![nu].into(),
            ty: wrec_ty,
            all: vec![n_wrap].into(),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecursorRule {
                ctor: n_wmk,
                nfields: 1,
                rhs: wrec_rhs,
            }]
            .into(),
            k: false,
            is_unsafe: false,
        }],
    );

    // 1-ctor typeclass `Op (α : Type 0) : Type 0` (`Op.mk (fn : α -> α -> α)`)
    let n_op = env.a.intern_name_str(NameId::ANONYMOUS, "Op");
    let n_opmk = env.a.intern_name_str(n_op, "mk");
    let n_oprec = env.a.intern_name_str(n_op, "rec");
    let e_op = env.a.intern_const(n_op, &[]);
    let e_opmk = env.a.intern_const(n_opmk, &[]);
    let op_ty = env.a.intern_forall(nx, type0, type0, BinderInfo::Default);
    let fn_ty_at = |a: &mut GlobalArena, alpha: ExprId, alpha1: ExprId, alpha2: ExprId| {
        let t = a.intern_forall(nx, alpha1, alpha2, BinderInfo::Default);
        a.intern_forall(nx, alpha, t, BinderInfo::Default)
    };
    let opmk_ty = {
        let fty = fn_ty_at(&mut env.a, b0, b1, b2);
        let op_b1 = env.a.intern_app(e_op, b1);
        let t = env.a.intern_forall(nx, fty, op_b1, BinderInfo::Default);
        env.a.intern_forall(nx, type0, t, BinderInfo::Default)
    };
    let oprec_ty = {
        let op_b0 = env.a.intern_app(e_op, b0);
        let mot = env.a.intern_forall(nx, op_b0, sort_u, BinderInfo::Default);
        let fty = fn_ty_at(&mut env.a, b1, b2, b3);
        let mk_af = app_n(&mut env.a, e_opmk, &[b2, b0]);
        let m_ret = env.a.intern_app(b1, mk_af);
        let minor = env.a.intern_forall(nx, fty, m_ret, BinderInfo::Default);
        let op_b2 = env.a.intern_app(e_op, b2);
        let rec_ret = env.a.intern_app(b2, b0);
        let t = env.a.intern_forall(nx, op_b2, rec_ret, BinderInfo::Default);
        let t = env.a.intern_forall(nx, minor, t, BinderInfo::Default);
        let t = env.a.intern_forall(nx, mot, t, BinderInfo::Implicit);
        env.a.intern_forall(nx, type0, t, BinderInfo::Default)
    };
    let oprec_rhs = {
        let op_b0 = env.a.intern_app(e_op, b0);
        let mot = env.a.intern_forall(nx, op_b0, sort_u, BinderInfo::Default);
        let fty = fn_ty_at(&mut env.a, b1, b2, b3);
        let mk_af = app_n(&mut env.a, e_opmk, &[b2, b0]);
        let m_ret = env.a.intern_app(b1, mk_af);
        let minor = env.a.intern_forall(nx, fty, m_ret, BinderInfo::Default);
        let body = env.a.intern_app(b1, b0);
        let fty2 = fn_ty_at(&mut env.a, b2, b3, b4);
        let t = env.a.intern_lam(nx, fty2, body, BinderInfo::Default);
        let t = env.a.intern_lam(nx, minor, t, BinderInfo::Default);
        let t = env.a.intern_lam(nx, mot, t, BinderInfo::Implicit);
        env.a.intern_lam(nx, type0, t, BinderInfo::Default)
    };
    env.a.push_inductive_block(
        vec![InductiveInfo {
            name: n_op,
            level_params: Box::default(),
            ty: op_ty,
            num_params: 1,
            num_indices: 0,
            all: vec![n_op].into(),
            ctors: vec![n_opmk].into(),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: n_opmk,
            level_params: Box::default(),
            ty: opmk_ty,
            indep_ind: n_op,
            cidx: 0,
            num_params: 1,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: n_oprec,
            level_params: vec![nu].into(),
            ty: oprec_ty,
            all: vec![n_op].into(),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: vec![RecursorRule {
                ctor: n_opmk,
                nfields: 1,
                rhs: oprec_rhs,
            }]
            .into(),
            k: false,
            is_unsafe: false,
        }],
    );

    // `Wrap.val := λ n (w : Wrap n) => Proj(Wrap.0, w)` (n appears in binder domain `Wrap n`, not body!)
    let n_wval = env.a.intern_name_str(n_wrap, "val");
    let wval_ty = {
        let wb0 = env.a.intern_app(e_wrap, b0);
        let t = env.a.intern_forall(nx, wb0, env.e_nat, BinderInfo::Default);
        env.a.intern_forall(nx, env.e_nat, t, BinderInfo::Default)
    };
    let wval_val = {
        let proj = env.a.intern_proj(n_wrap, 0, b0);
        let wb0 = env.a.intern_app(e_wrap, b0);
        let t = env.a.intern_lam(nx, wb0, proj, BinderInfo::Default);
        env.a.intern_lam(nx, env.e_nat, t, BinderInfo::Default)
    };
    env.a.push_decl(Decl::Definition {
        name: n_wval,
        level_params: Box::default(),
        ty: wval_ty,
        val: wval_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_wval].into(),
    });
    let e_wval = env.a.intern_const(n_wval, &[]);

    // `Op.fn := λ α (self : Op α) => Proj(Op.0, self)`
    let n_opfn = env.a.intern_name_str(n_op, "fn");
    let opfn_ty = {
        let op_b0 = env.a.intern_app(e_op, b0);
        let ret = fn_ty_at(&mut env.a, b1, b2, b3);
        let t = env.a.intern_forall(nx, op_b0, ret, BinderInfo::Default);
        env.a.intern_forall(nx, type0, t, BinderInfo::Default)
    };
    let opfn_val = {
        let proj = env.a.intern_proj(n_op, 0, b0);
        let op_b0 = env.a.intern_app(e_op, b0);
        let t = env.a.intern_lam(nx, op_b0, proj, BinderInfo::Default);
        env.a.intern_lam(nx, type0, t, BinderInfo::Default)
    };
    env.a.push_decl(Decl::Definition {
        name: n_opfn,
        level_params: Box::default(),
        ty: opfn_ty,
        val: opfn_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_opfn].into(),
    });
    let e_opfn = env.a.intern_const(n_opfn, &[]);

    // `myOp : Wrap 7 -> Wrap 7 -> Wrap 7 := λ x y => Wrap.mk 7 (Nat.add (Wrap.val 7 x) (Wrap.val 7 y))`
    let n7 = nat_lit(&mut env.a, env.e_zero, env.e_succ, 7);
    let wrap7 = env.a.intern_app(e_wrap, n7);
    let n_myop = env.a.intern_name_str(NameId::ANONYMOUS, "myOp");
    let myop_ty = fn_ty_at(&mut env.a, wrap7, wrap7, wrap7);
    let myop_val = {
        let vx = app_n(&mut env.a, e_wval, &[n7, b1]);
        let vy = app_n(&mut env.a, e_wval, &[n7, b0]);
        let sum = app_n(&mut env.a, env.e_nat_add, &[vx, vy]);
        let res = app_n(&mut env.a, e_wmk, &[n7, sum]);
        let t = env.a.intern_lam(nx, wrap7, res, BinderInfo::Default);
        env.a.intern_lam(nx, wrap7, t, BinderInfo::Default)
    };
    env.a.push_decl(Decl::Definition {
        name: n_myop,
        level_params: Box::default(),
        ty: myop_ty,
        val: myop_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_myop].into(),
    });
    let e_myop = env.a.intern_const(n_myop, &[]);

    // `instOp : Op (Wrap 7) := Op.mk (Wrap 7) myOp`
    let n_inst = env.a.intern_name_str(NameId::ANONYMOUS, "instOp");
    let inst_ty = env.a.intern_app(e_op, wrap7);
    let inst_val = app_n(&mut env.a, e_opmk, &[wrap7, e_myop]);
    env.a.push_decl(Decl::Definition {
        name: n_inst,
        level_params: Box::default(),
        ty: inst_ty,
        val: inst_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_inst].into(),
    });
    let e_inst = env.a.intern_const(n_inst, &[]);

    // `myBlt : Nat -> Nat -> Bool := λ a b => Nat.ble (Nat.succ a) b` (tiny 2-arg NatOp wrapper!)
    let n_blt = env.a.intern_name_str(NameId::ANONYMOUS, "myBlt");
    let blt_ty = {
        let t = env
            .a
            .intern_forall(nx, env.e_nat, env.e_bool, BinderInfo::Default);
        env.a.intern_forall(nx, env.e_nat, t, BinderInfo::Default)
    };
    let blt_val = {
        let sa = env.a.intern_app(env.e_succ, b1);
        let body = app_n(&mut env.a, env.e_nat_ble, &[sa, b0]);
        let t = env.a.intern_lam(nx, env.e_nat, body, BinderInfo::Default);
        env.a.intern_lam(nx, env.e_nat, t, BinderInfo::Default)
    };
    env.a.push_decl(Decl::Definition {
        name: n_blt,
        level_params: Box::default(),
        ty: blt_ty,
        val: blt_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_blt].into(),
    });
    let e_blt = env.a.intern_const(n_blt, &[]);

    // `allBelow : Nat -> (Nat -> Bool) -> Bool` (exercises hot anonymous `Cell::Lam` compilation
    // after 4 calls + `SwitchCallReg` + in-loop `finish_val`!).
    let n_all = env.a.intern_name_str(NameId::ANONYMOUS, "allBelow");
    let pred_ty = env
        .a
        .intern_forall(nx, env.e_nat, env.e_bool, BinderInfo::Default);
    let all_ty = {
        let t = env
            .a
            .intern_forall(nx, pred_ty, env.e_bool, BinderInfo::Default);
        env.a.intern_forall(nx, env.e_nat, t, BinderInfo::Default)
    };
    let mot_nb = env
        .a
        .intern_lam(nx, env.e_nat, env.e_bool, BinderInfo::Default);
    let mot_bb = env
        .a
        .intern_lam(nx, env.e_bool, env.e_bool, BinderInfo::Default);
    // `λ n p => Nat.rec (λ _ => Bool) true (λ k ih => Bool.rec (λ _ => Bool) false ih (p k)) n`
    // Inside step: n=#3, p=#2, k=#1, ih=#0
    let all_step = {
        let pk = env.a.intern_app(b2, b1);
        let br = app_n(
            &mut env.a,
            env.e_bool_rec_t0,
            &[mot_bb, env.e_false, b0, pk],
        );
        let t = env.a.intern_lam(nx, env.e_bool, br, BinderInfo::Default);
        env.a.intern_lam(nx, env.e_nat, t, BinderInfo::Default)
    };
    let all_body = app_n(
        &mut env.a,
        env.e_nat_rec_t0,
        &[mot_nb, env.e_true, all_step, b1],
    );
    let all_val = {
        let t = env.a.intern_lam(nx, pred_ty, all_body, BinderInfo::Default);
        env.a.intern_lam(nx, env.e_nat, t, BinderInfo::Default)
    };
    env.a.push_decl(Decl::Definition {
        name: n_all,
        level_params: Box::default(),
        ty: all_ty,
        val: all_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_all].into(),
    });
    let e_all = env.a.intern_const(n_all, &[]);

    // Run `allBelow 12 (λ i => Bool.rec ... false (myBlt i 12) (Nat.beq (Wrap.val 7 (Op.fn (Wrap 7) instOp (Wrap.mk 7 i) (Wrap.mk 7 3))) (Nat.add i 3)))`
    // (calls anonymous `Cell::Lam` 12 times -> triggers hot-lam compilation at call 4, folds
    // `Wrap.val 7 (Op.fn _ instOp ...)` -> `myOp` -> `Nat.add`, and inlines `myBlt`!)
    let n3 = nat_lit(&mut env.a, env.e_zero, env.e_succ, 3);
    let n12 = nat_lit(&mut env.a, env.e_zero, env.e_succ, 12);
    let check_lam = {
        let wi = app_n(&mut env.a, e_wmk, &[n7, b0]);
        let w3 = app_n(&mut env.a, e_wmk, &[n7, n3]);
        let op_res = app_n(&mut env.a, e_opfn, &[wrap7, e_inst, wi, w3]);
        let lhs = app_n(&mut env.a, e_wval, &[n7, op_res]);
        let rhs = app_n(&mut env.a, env.e_nat_add, &[b0, n3]);
        let eq_v = app_n(&mut env.a, env.e_nat_beq, &[lhs, rhs]);
        let lt_v = app_n(&mut env.a, e_blt, &[b0, n12]);
        let both = app_n(
            &mut env.a,
            env.e_bool_rec_t0,
            &[mot_bb, env.e_false, lt_v, eq_v],
        );
        env.a.intern_lam(nx, env.e_nat, both, BinderInfo::Default)
    };
    let check_call = app_n(&mut env.a, e_all, &[n12, check_lam]);
    let thm_ty = app_n(
        &mut env.a,
        env.e_eq_t0,
        &[env.e_bool, check_call, env.e_true],
    );
    let thm_val = app_n(&mut env.a, env.e_refl_t0, &[env.e_bool, env.e_true]);
    let n_thm = env
        .a
        .intern_name_str(NameId::ANONYMOUS, "thm_hot_lam_proj_fold");
    env.a.push_decl(Decl::Theorem {
        name: n_thm,
        level_params: Box::default(),
        ty: thm_ty,
        val: thm_val,
        all: vec![n_thm].into(),
    });

    let (session_res, _) = V2Session::from_arena(&env.a, default_cfg());
    let mut session = session_res.expect("hot-lam + proj-fold theorem must verify");

    // Verify `V2Transaction` rollback properly invalidates hot-lam templates referencing an
    // ephemeral declaration (`min_limit` & rollback isolation).
    let n_ephem = env.a.intern_name_str(NameId::ANONYMOUS, "ephemBonus");
    let e_ephem = env.a.intern_const(n_ephem, &[]);
    let ephem_decl_a = Decl::Definition {
        name: n_ephem,
        level_params: Box::default(),
        ty: env.e_nat,
        val: n3,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_ephem].into(),
    };
    let mk_ephem_call = |a: &mut GlobalArena, expected_n: ExprId| {
        // `allBelow 10 (λ i => Nat.beq (Nat.add i ephemBonus) (Nat.add i expected_n))`
        let n10 = nat_lit(a, env.e_zero, env.e_succ, 10);
        let l = app_n(a, env.e_nat_add, &[b0, e_ephem]);
        let r = app_n(a, env.e_nat_add, &[b0, expected_n]);
        let eq_v = app_n(a, env.e_nat_beq, &[l, r]);
        let lam = a.intern_lam(nx, env.e_nat, eq_v, BinderInfo::Default);
        app_n(a, e_all, &[n10, lam])
    };
    let call_ok3 = mk_ephem_call(&mut env.a, n3);
    let call_ok7 = mk_ephem_call(&mut env.a, n7);

    {
        let mut tx = session.begin_tx(&mut env.a);
        let ctx = LocalCtx::new();
        tx.add_decl(ephem_decl_a).expect("add ephemBonus = 3");
        assert!(
            tx.is_def_eq(&ctx, call_ok3, env.e_true, &[])
                .expect("ephemBonus = 3"),
            "ephemBonus = 3 must verify"
        );
        assert!(
            !tx.is_def_eq(&ctx, call_ok7, env.e_true, &[])
                .expect("ephemBonus = 7 check"),
            "ephemBonus = 7 must fail when ephemBonus = 3"
        );
        tx.rollback();
    }

    // Re-add `ephemBonus := 7` in a fresh transaction: must NOT reuse stale compiled lam from rolled-back tx!
    let ephem_decl_b = Decl::Definition {
        name: n_ephem,
        level_params: Box::default(),
        ty: env.e_nat,
        val: n7,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: vec![n_ephem].into(),
    };
    {
        let mut tx = session.begin_tx(&mut env.a);
        let ctx = LocalCtx::new();
        tx.add_decl(ephem_decl_b).expect("add ephemBonus = 7");
        assert!(
            tx.is_def_eq(&ctx, call_ok7, env.e_true, &[])
                .expect("ephemBonus = 7 after rollback"),
            "ephemBonus = 7 must verify after rollback"
        );
        assert!(
            !tx.is_def_eq(&ctx, call_ok3, env.e_true, &[])
                .expect("stale ephemBonus = 3 check"),
            "stale ephemBonus = 3 must be rejected after rollback"
        );
        tx.rollback();
    }
    let _ = (env.prop, l1);
}
