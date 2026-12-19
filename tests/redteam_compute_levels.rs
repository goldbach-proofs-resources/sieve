//! Red-team regression tests for IND-002 (GitHub Issue #343):
//! `compute.rs`'s `self.s.closed` thunk cache MUST exclude expressions with
//! `OPEN_LEVELS` in both `dispatch_const` (0-arg `DeclKind::Def`) and
//! `make_thunk` (`_` arm), so distinct universe instantiations such as
//! `k.{1, 0}` and `k.{0, 1}` never share a `Cell::Lam` / `Cell::Data` /
//! `Cell::Thunk` and falsely satisfy `same_endpoint` in `Eq.rec` K-reduction.

use std::cell::RefCell;

use fast_lean_kernel::arena::intern::GlobalArena;
use fast_lean_kernel::kernel::check_arena_v2;
use fast_lean_kernel::kernel::decl::CheckConfig;
use fast_lean_kernel::kernel::CheckPolicy;
use fast_lean_kernel::types::{
    BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, KernelOutcome,
    LevelId, LevelNode, NameId, QuotKind, RecursorInfo, RecursorRule, ReducibilityHints,
};

struct Builder(RefCell<GlobalArena>);

impl Builder {
    fn new() -> Self {
        Self(RefCell::new(GlobalArena::new()))
    }

    fn finish(self) -> GlobalArena {
        let mut arena = self.0.into_inner();
        arena.finalize_readonly();
        arena
    }

    fn name(&self, path: &[&str]) -> NameId {
        let mut arena = self.0.borrow_mut();
        let mut cur = NameId::ANONYMOUS;
        for &seg in path {
            cur = arena.intern_name_str(cur, seg);
        }
        cur
    }

    fn l_param(&self, n: NameId) -> LevelId {
        self.0.borrow_mut().intern_level(LevelNode::Param(n))
    }

    fn l_succ(&self, l: LevelId) -> LevelId {
        self.0.borrow_mut().intern_level(LevelNode::Succ(l))
    }

    fn sort(&self, l: LevelId) -> ExprId {
        self.0.borrow_mut().intern_sort(l)
    }

    fn prop(&self) -> ExprId {
        self.sort(LevelId::ZERO)
    }

    fn type0(&self) -> ExprId {
        let l1 = self.l_succ(LevelId::ZERO);
        self.sort(l1)
    }

    fn bvar(&self, idx: u32) -> ExprId {
        self.0.borrow_mut().intern_bvar(idx)
    }

    fn cnst(&self, n: NameId, ls: &[LevelId]) -> ExprId {
        self.0.borrow_mut().intern_const(n, ls)
    }

    fn app(&self, f: ExprId, args: &[ExprId]) -> ExprId {
        let mut arena = self.0.borrow_mut();
        let mut cur = f;
        for &a in args {
            cur = arena.intern_app(cur, a);
        }
        cur
    }

    fn pi(&self, doms: &[ExprId], body: ExprId) -> ExprId {
        let mut arena = self.0.borrow_mut();
        let mut cur = body;
        for &d in doms.iter().rev() {
            cur = arena.intern_forall(NameId::ANONYMOUS, d, cur, BinderInfo::Default);
        }
        cur
    }

    fn lam(&self, doms: &[ExprId], body: ExprId) -> ExprId {
        let mut arena = self.0.borrow_mut();
        let mut cur = body;
        for &d in doms.iter().rev() {
            cur = arena.intern_lam(NameId::ANONYMOUS, d, cur, BinderInfo::Default);
        }
        cur
    }

    fn let_expr(&self, ty: ExprId, val: ExprId, body: ExprId) -> ExprId {
        self.0
            .borrow_mut()
            .intern_let(NameId::ANONYMOUS, ty, val, body, false)
    }

    fn nat_u64(&self, v: u64) -> ExprId {
        self.0.borrow_mut().intern_nat_u64(v)
    }

    fn push_decl(&self, decl: Decl) {
        self.0.borrow_mut().push_decl(decl);
    }

    fn push_inductive_block(
        &self,
        types: Vec<InductiveInfo>,
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) {
        self.0.borrow_mut().push_inductive_block(types, ctors, recs);
    }

    fn add_bool(&self) -> (NameId, NameId, NameId) {
        let bool_n = self.name(&["Bool"]);
        let false_n = self.name(&["Bool", "false"]);
        let true_n = self.name(&["Bool", "true"]);
        let rec_n = self.name(&["Bool", "rec"]);
        let u = self.name(&["u"]);
        let sort_u = self.sort(self.l_param(u));
        let type0 = self.type0();
        let bc = self.cnst(bool_n, &[]);
        let fc = self.cnst(false_n, &[]);
        let tc = self.cnst(true_n, &[]);
        let mot = self.pi(&[bc], sort_u);
        let m_false = self.app(self.bvar(0), &[fc]);
        let m_true = self.app(self.bvar(1), &[tc]);
        let rec_ty = self.pi(
            &[mot, m_false, m_true, bc],
            self.app(self.bvar(3), &[self.bvar(0)]),
        );
        let rhs_false = self.lam(&[mot, m_false, m_true], self.bvar(1));
        let rhs_true = self.lam(&[mot, m_false, m_true], self.bvar(0));
        self.push_inductive_block(
            vec![InductiveInfo {
                name: bool_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([bool_n]),
                ctors: Box::new([false_n, true_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: false_n,
                    level_params: Box::new([]),
                    ty: bc,
                    indep_ind: bool_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: true_n,
                    level_params: Box::new([]),
                    ty: bc,
                    indep_ind: bool_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([bool_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: false_n,
                        nfields: 0,
                        rhs: rhs_false,
                    },
                    RecursorRule {
                        ctor: true_n,
                        nfields: 0,
                        rhs: rhs_true,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        (bool_n, false_n, true_n)
    }

    fn add_true(&self) -> (NameId, NameId) {
        let true_n = self.name(&["True"]);
        let intro_n = self.name(&["True", "intro"]);
        let rec_n = self.name(&["True", "rec"]);
        let u = self.name(&["u"]);
        let sort_u = self.sort(self.l_param(u));
        let prop = self.prop();
        let tc = self.cnst(true_n, &[]);
        let ic = self.cnst(intro_n, &[]);
        let mot = self.pi(&[tc], sort_u);
        let minor = self.app(self.bvar(0), &[ic]);
        let rec_ty = self.pi(&[mot, minor, tc], self.app(self.bvar(2), &[self.bvar(0)]));
        let rhs = self.lam(&[mot, minor], self.bvar(0));
        self.push_inductive_block(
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
                ty: tc,
                indep_ind: true_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([true_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: intro_n,
                    nfields: 0,
                    rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );
        (true_n, intro_n)
    }

    fn add_eq(&self) -> (NameId, NameId, NameId) {
        let eq_n = self.name(&["Eq"]);
        let refl_n = self.name(&["Eq", "refl"]);
        let rec_n = self.name(&["Eq", "rec"]);
        let u = self.name(&["u"]);
        let u1 = self.name(&["u_1"]);
        let lu = self.l_param(u);
        let lu1 = self.l_param(u1);
        let sort_u = self.sort(lu);
        let sort_u1 = self.sort(lu1);
        let prop = self.prop();
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let b4 = self.bvar(4);
        let eq_u = self.cnst(eq_n, &[lu]);
        let refl_u = self.cnst(refl_n, &[lu]);
        let eq_ty = self.pi(&[sort_u, b0, b1], prop);
        let refl_ty = self.pi(&[sort_u, b0], self.app(eq_u, &[b1, b0, b0]));
        let eq_in_mot = self.app(eq_u, &[b2, b1, b0]);
        let mot_ty = self.pi(&[b1, eq_in_mot], sort_u1);
        let refl_in_minor = self.app(refl_u, &[b2, b1]);
        let minor_ty = self.app(b0, &[b1, refl_in_minor]);
        let eq_major = self.app(eq_u, &[b4, b3, b0]);
        let rec_ret = self.app(b3, &[b1, b0]);
        let rec_ty = self.pi(&[sort_u, b0, mot_ty, minor_ty, b3, eq_major], rec_ret);
        let rhs = self.lam(&[sort_u, b0, mot_ty, minor_ty], b0);
        self.push_inductive_block(
            vec![InductiveInfo {
                name: eq_n,
                level_params: Box::new([u]),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: Box::new([eq_n]),
                ctors: Box::new([refl_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: refl_n,
                level_params: Box::new([u]),
                ty: refl_ty,
                indep_ind: eq_n,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u1, u]),
                ty: rec_ty,
                all: Box::new([eq_n]),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: refl_n,
                    nfields: 0,
                    rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );
        (eq_n, refl_n, rec_n)
    }

    fn add_nat_with_add(&self) -> (NameId, NameId) {
        let nat_n = self.name(&["Nat"]);
        let zero_n = self.name(&["Nat", "zero"]);
        let succ_n = self.name(&["Nat", "succ"]);
        let rec_n = self.name(&["Nat", "rec"]);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let sort_u = self.sort(lu);
        let type0 = self.type0();
        let nc = self.cnst(nat_n, &[]);
        let zc = self.cnst(zero_n, &[]);
        let sc = self.cnst(succ_n, &[]);
        let rec_c = self.cnst(rec_n, &[lu]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let succ_ty = self.pi(&[nc], nc);
        let mot = self.pi(&[nc], sort_u);
        let m_zero = self.app(b0, &[zc]);
        let m_succ = self.pi(
            &[nc, self.app(b2, &[b0])],
            self.app(b3, &[self.app(sc, &[b1])]),
        );
        let rec_ty = self.pi(&[mot, m_zero, m_succ, nc], self.app(b3, &[b0]));
        let rhs_zero = self.lam(&[mot, m_zero, m_succ], b1);
        let rhs_succ = self.lam(
            &[mot, m_zero, m_succ, nc],
            self.app(b1, &[b0, self.app(rec_c, &[b3, b2, b1, b0])]),
        );
        self.push_inductive_block(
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
                    ty: nc,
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
                name: rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([nat_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: zero_n,
                        nfields: 0,
                        rhs: rhs_zero,
                    },
                    RecursorRule {
                        ctor: succ_n,
                        nfields: 1,
                        rhs: rhs_succ,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        let add_n = self.name(&["Nat", "add"]);
        let l1 = self.l_succ(LevelId::ZERO);
        let add_val = self.lam(
            &[nc, nc],
            self.app(
                self.cnst(rec_n, &[l1]),
                &[
                    self.lam(&[nc], nc),
                    b1,
                    self.lam(&[nc, nc], self.app(sc, &[b0])),
                    b0,
                ],
            ),
        );
        self.push_decl(Decl::Definition {
            name: add_n,
            level_params: Box::new([]),
            ty: self.pi(&[nc, nc], nc),
            val: add_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([add_n]),
        });
        (nat_n, add_n)
    }

    fn add_quot_type_and_mk(&self) -> (NameId, NameId) {
        let q_n = self.name(&["Quot"]);
        let mk_n = self.name(&["Quot", "mk"]);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let sort_u = self.sort(lu);
        let rel = self.pi(&[self.bvar(0), self.bvar(1)], self.prop());
        let qc = self.cnst(q_n, &[lu]);
        self.push_decl(Decl::Quot {
            name: q_n,
            level_params: Box::new([u]),
            ty: self.pi(&[sort_u, rel], sort_u),
            kind: QuotKind::Type,
        });
        self.push_decl(Decl::Quot {
            name: mk_n,
            level_params: Box::new([u]),
            ty: self.pi(
                &[sort_u, rel, self.bvar(1)],
                self.app(qc, &[self.bvar(2), self.bvar(1)]),
            ),
            kind: QuotKind::Ctor,
        });
        (q_n, mk_n)
    }

    /// `inductive Phantom2.{u, v} : Type 0 | mk : Phantom2.{u, v}`
    fn add_phantom2(&self) -> NameId {
        let ph_n = self.name(&["Phantom2"]);
        let mk_n = self.name(&["Phantom2", "mk"]);
        let rec_n = self.name(&["Phantom2", "rec"]);
        let u = self.name(&["u"]);
        let v = self.name(&["v"]);
        let w = self.name(&["w"]);
        let lu = self.l_param(u);
        let lv = self.l_param(v);
        let lw = self.l_param(w);
        let ph_uv = self.cnst(ph_n, &[lu, lv]);
        let mk_uv = self.cnst(mk_n, &[lu, lv]);
        let mot = self.pi(&[ph_uv], self.sort(lw));
        let min = self.app(self.bvar(0), &[mk_uv]);
        let rec_ty = self.pi(&[mot, min, ph_uv], self.app(self.bvar(2), &[self.bvar(0)]));
        let rhs = self.lam(&[mot, min], self.bvar(0));
        self.push_inductive_block(
            vec![InductiveInfo {
                name: ph_n,
                level_params: Box::new([u, v]),
                ty: self.type0(),
                num_params: 0,
                num_indices: 0,
                all: Box::new([ph_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([u, v]),
                ty: ph_uv,
                indep_ind: ph_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([w, u, v]),
                ty: rec_ty,
                all: Box::new([ph_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: mk_n,
                    nfields: 0,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        ph_n
    }

    /// `def id.{w} (α : Sort w) (x : α) : α := x`
    fn add_id(&self) -> NameId {
        let id_n = self.name(&["myId"]);
        let w = self.name(&["w"]);
        let sw = self.sort(self.l_param(w));
        self.push_decl(Decl::Definition {
            name: id_n,
            level_params: Box::new([w]),
            ty: self.pi(&[sw, self.bvar(0)], self.bvar(1)),
            val: self.lam(&[sw, self.bvar(0)], self.bvar(0)),
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([id_n]),
        });
        id_n
    }

    fn push_def(&self, name: NameId, level_params: &[NameId], ty: ExprId, val: ExprId) {
        self.push_decl(Decl::Definition {
            name,
            level_params: level_params.to_vec().into_boxed_slice(),
            ty,
            val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([name]),
        });
    }
}

struct Env {
    b: Builder,
    l0: LevelId,
    l1: LevelId,
    l2: LevelId,
    bool_c: ExprId,
    btrue_c: ExprId,
    eq_n: NameId,
    eq_refl_n: NameId,
    eq_rec_n: NameId,
    ph_n: NameId,
    id_n: NameId,
    u: NameId,
    v: NameId,
    lu: LevelId,
    lv: LevelId,
    fn_ty: ExprId,
}

fn build_env() -> Env {
    let b = Builder::new();
    let (bool_n, _, btrue_n) = b.add_bool();
    let (eq_n, eq_refl_n, eq_rec_n) = b.add_eq();
    let ph_n = b.add_phantom2();
    let id_n = b.add_id();
    let l0 = LevelId::ZERO;
    let l1 = b.l_succ(l0);
    let l2 = b.l_succ(l1);
    let bool_c = b.cnst(bool_n, &[]);
    let btrue_c = b.cnst(btrue_n, &[]);
    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let fn_ty = b.pi(&[bool_c], b.sort(l1));
    Env {
        b,
        l0,
        l1,
        l2,
        bool_c,
        btrue_c,
        eq_n,
        eq_refl_n,
        eq_rec_n,
        ph_n,
        id_n,
        u,
        v,
        lu,
        lv,
        fn_ty,
    }
}

fn push_k_rec_bool_theorem(
    env: &Env,
    tag: &str,
    carrier: ExprId,
    carrier_level: LevelId,
    lhs: ExprId,
    rhs: ExprId,
) {
    let h_n = env.b.name(&[&format!("h_{tag}")]);
    let eq_carrier = env.b.cnst(env.eq_n, &[carrier_level]);
    env.b.push_decl(Decl::Axiom {
        name: h_n,
        level_params: Box::new([]),
        ty: env.b.app(eq_carrier, &[carrier, lhs, rhs]),
        is_unsafe: false,
    });
    let mot = env.b.lam(
        &[
            carrier,
            env.b.app(eq_carrier, &[carrier, lhs, env.b.bvar(0)]),
        ],
        env.bool_c,
    );
    let rec_app = env.b.app(
        env.b.cnst(env.eq_rec_n, &[env.l1, carrier_level]),
        &[carrier, lhs, mot, env.btrue_c, rhs, env.b.cnst(h_n, &[])],
    );
    let thm_n = env.b.name(&[&format!("thm_{tag}")]);
    let eq_bool = env.b.cnst(env.eq_n, &[env.l1]);
    env.b.push_decl(Decl::Theorem {
        name: thm_n,
        level_params: Box::new([]),
        ty: env.b.app(eq_bool, &[env.bool_c, rec_app, env.btrue_c]),
        val: env.b.app(
            env.b.cnst(env.eq_refl_n, &[env.l1]),
            &[env.bool_c, env.btrue_c],
        ),
        all: Box::new([thm_n]),
    });
}

fn assert_strict_accepted(arena: &GlobalArena, label: &str) {
    for threads in [1, 4] {
        let (outcome, _) = check_arena_v2(
            arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 4096,
            },
        );
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "{label} ({threads}T): expected Accepted, got {outcome:?}"
        );
    }
}

fn assert_strict_rejected(arena: &GlobalArena, expected_code: &str, label: &str) {
    for threads in [1, 4] {
        let (outcome, _) = check_arena_v2(
            arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 4096,
            },
        );
        assert!(
            matches!(&outcome, KernelOutcome::Rejected(e) if e.code == expected_code),
            "{label} ({threads}T): expected Rejected({expected_code}), got {outcome:?}"
        );
    }
}

#[test]
fn ind002_positive_same_level_and_monomorphic_k_reduction_accepted() {
    let env = build_env();
    let k_n = env.b.name(&["k"]);
    let lam_uv = env
        .b
        .lam(&[env.bool_c], env.b.cnst(env.ph_n, &[env.lu, env.lv]));
    env.b.push_def(k_n, &[env.u, env.v], env.fn_ty, lam_uv);

    let k2_n = env.b.name(&["k2"]);
    let k2_body = env.b.lam(
        &[env.bool_c],
        env.b
            .app(env.b.cnst(env.id_n, &[env.l2]), &[env.fn_ty, lam_uv]),
    );
    env.b.push_def(
        k2_n,
        &[env.u, env.v],
        env.b.pi(&[env.bool_c], env.fn_ty),
        k2_body,
    );

    let k_closed_n = env.b.name(&["k_closed"]);
    let lam_00 = env
        .b
        .lam(&[env.bool_c], env.b.cnst(env.ph_n, &[env.l0, env.l0]));
    env.b.push_def(k_closed_n, &[], env.fn_ty, lam_00);

    let k_10 = env.b.cnst(k_n, &[env.l1, env.l0]);
    push_k_rec_bool_theorem(&env, "same_def", env.fn_ty, env.l2, k_10, k_10);

    let k2_10 = env
        .b
        .app(env.b.cnst(k2_n, &[env.l1, env.l0]), &[env.btrue_c]);
    push_k_rec_bool_theorem(&env, "same_thunk", env.fn_ty, env.l2, k2_10, k2_10);

    let kc = env.b.cnst(k_closed_n, &[]);
    push_k_rec_bool_theorem(&env, "closed_def", env.fn_ty, env.l2, kc, kc);

    let k_unused_n = env.b.name(&["k_unused"]);
    env.b.push_def(k_unused_n, &[env.u], env.fn_ty, lam_00);
    let ku_1 = env.b.cnst(k_unused_n, &[env.l1]);
    let ku_0 = env.b.cnst(k_unused_n, &[env.l0]);
    push_k_rec_bool_theorem(&env, "unused_param_def", env.fn_ty, env.l2, ku_1, ku_0);

    assert_strict_accepted(&env.b.finish(), "identical-universe and closed K-reduction");
}

#[test]
fn ind002_dispatch_const_closed_cache_rejects_distinct_open_levels() {
    // 0-arg universe-polymorphic `def k.{u, v} : Bool -> Type 0 := fun _ => Phantom2.{u, v}`
    // hits `dispatch_const` (`arity == 0`) with `OPEN_LEVELS` set on `rhs`.
    let env = build_env();
    let k_n = env.b.name(&["k"]);
    let lam_uv = env
        .b
        .lam(&[env.bool_c], env.b.cnst(env.ph_n, &[env.lu, env.lv]));
    env.b.push_def(k_n, &[env.u, env.v], env.fn_ty, lam_uv);

    let k_10 = env.b.cnst(k_n, &[env.l1, env.l0]);
    let k_01 = env.b.cnst(k_n, &[env.l0, env.l1]);
    push_k_rec_bool_theorem(&env, "k_def_10_01", env.fn_ty, env.l2, k_10, k_01);

    assert_strict_rejected(
        &env.b.finish(),
        "TYPE_MISMATCH",
        "dispatch_const must not share k.{1, 0} and k.{0, 1} via self.s.closed",
    );
}

#[test]
fn ind002_make_thunk_closed_cache_rejects_distinct_open_levels() {
    // 1-arg `def k2.{u, v} (_ : Bool) : Bool -> Type 0 := myId.{2} _ (fun _ => Phantom2.{u, v})`
    // bypasses `dispatch_const`'s `arity == 0` branch and hits `make_thunk` for `fun _ => Phantom2.{u, v}`.
    let env = build_env();
    let k2_n = env.b.name(&["k2"]);
    let lam_uv = env
        .b
        .lam(&[env.bool_c], env.b.cnst(env.ph_n, &[env.lu, env.lv]));
    let k2_body = env.b.lam(
        &[env.bool_c],
        env.b
            .app(env.b.cnst(env.id_n, &[env.l2]), &[env.fn_ty, lam_uv]),
    );
    env.b.push_def(
        k2_n,
        &[env.u, env.v],
        env.b.pi(&[env.bool_c], env.fn_ty),
        k2_body,
    );

    let k2_10 = env
        .b
        .app(env.b.cnst(k2_n, &[env.l1, env.l0]), &[env.btrue_c]);
    let k2_01 = env
        .b
        .app(env.b.cnst(k2_n, &[env.l0, env.l1]), &[env.btrue_c]);
    push_k_rec_bool_theorem(&env, "k2_thunk_10_01", env.fn_ty, env.l2, k2_10, k2_01);

    assert_strict_rejected(
        &env.b.finish(),
        "TYPE_MISMATCH",
        "make_thunk must not share open-level thunk between k2.{1, 0} and k2.{0, 1}",
    );
}

#[test]
fn ind002_make_thunk_let_rejects_distinct_open_levels() {
    // `TAG_LET` -> `make_thunk` with `OPEN_LEVELS`.
    let env = build_env();
    let kl_n = env.b.name(&["k_let"]);
    let lam_uv = env
        .b
        .lam(&[env.bool_c], env.b.cnst(env.ph_n, &[env.lu, env.lv]));
    let body = env.b.lam(
        &[env.bool_c],
        env.b.let_expr(env.fn_ty, lam_uv, env.b.bvar(0)),
    );
    env.b.push_def(
        kl_n,
        &[env.u, env.v],
        env.b.pi(&[env.bool_c], env.fn_ty),
        body,
    );
    let lhs = env
        .b
        .app(env.b.cnst(kl_n, &[env.l1, env.l0]), &[env.btrue_c]);
    let rhs = env
        .b
        .app(env.b.cnst(kl_n, &[env.l0, env.l1]), &[env.btrue_c]);
    push_k_rec_bool_theorem(&env, "k_let", env.fn_ty, env.l2, lhs, rhs);
    assert_strict_rejected(
        &env.b.finish(),
        "TYPE_MISMATCH",
        "TAG_LET make_thunk must not share open-level binding across universe instances",
    );
}

#[test]
fn ind002_quot_mk_def_and_thunk_reject_distinct_open_levels() {
    // Unforced `Cell::Thunk` inside `Quot.mk` (0-arg def AND 1-arg def).
    for use_thunk_path in [false, true] {
        let env = build_env();
        let (true_n, _) = env.b.add_true();
        let (quot_n, quot_mk_n) = env.b.add_quot_type_and_mk();
        let r_n = env.b.name(&["R"]);
        env.b.push_def(
            r_n,
            &[],
            env.b.pi(&[env.fn_ty, env.fn_ty], env.b.prop()),
            env.b.lam(&[env.fn_ty, env.fn_ty], env.b.cnst(true_n, &[])),
        );
        let r_c = env.b.cnst(r_n, &[]);
        let quot_t = env.b.app(env.b.cnst(quot_n, &[env.l2]), &[env.fn_ty, r_c]);
        let lam_uv = env
            .b
            .lam(&[env.bool_c], env.b.cnst(env.ph_n, &[env.lu, env.lv]));
        let id_app = env
            .b
            .app(env.b.cnst(env.id_n, &[env.l2]), &[env.fn_ty, lam_uv]);
        let payload = if use_thunk_path { id_app } else { lam_uv };
        let qmk_expr = env
            .b
            .app(env.b.cnst(quot_mk_n, &[env.l2]), &[env.fn_ty, r_c, payload]);
        let kq_n = env.b.name(&["kq"]);
        let (lhs, rhs) = if use_thunk_path {
            env.b.push_def(
                kq_n,
                &[env.u, env.v],
                env.b.pi(&[env.bool_c], quot_t),
                env.b.lam(&[env.bool_c], qmk_expr),
            );
            (
                env.b
                    .app(env.b.cnst(kq_n, &[env.l1, env.l0]), &[env.btrue_c]),
                env.b
                    .app(env.b.cnst(kq_n, &[env.l0, env.l1]), &[env.btrue_c]),
            )
        } else {
            env.b.push_def(kq_n, &[env.u, env.v], quot_t, qmk_expr);
            (
                env.b.cnst(kq_n, &[env.l1, env.l0]),
                env.b.cnst(kq_n, &[env.l0, env.l1]),
            )
        };
        push_k_rec_bool_theorem(&env, "kq", quot_t, env.l2, lhs, rhs);
        assert_strict_rejected(
            &env.b.finish(),
            "TYPE_MISMATCH",
            if use_thunk_path {
                "Quot.mk payload thunk must not share open-level expr via self.s.closed"
            } else {
                "0-arg Quot.mk def must not bypass payload check via self.s.closed"
            },
        );
    }

    // Also verify 0-arg `Quot.mk` wrapping a universe-polymorphic `Axiom` (erased to `0`)
    // cannot bypass the `0`-sentinel check via `self.s.closed` pointer sharing.
    {
        let env = build_env();
        let (true_n, _) = env.b.add_true();
        let (quot_n, quot_mk_n) = env.b.add_quot_type_and_mk();
        let ax_n = env.b.name(&["polyAx"]);
        env.b.push_decl(Decl::Axiom {
            name: ax_n,
            level_params: Box::new([env.u, env.v]),
            ty: env.bool_c,
            is_unsafe: false,
        });
        let r_n = env.b.name(&["RB"]);
        env.b.push_def(
            r_n,
            &[],
            env.b.pi(&[env.bool_c, env.bool_c], env.b.prop()),
            env.b
                .lam(&[env.bool_c, env.bool_c], env.b.cnst(true_n, &[])),
        );
        let r_c = env.b.cnst(r_n, &[]);
        let quot_t = env.b.app(env.b.cnst(quot_n, &[env.l1]), &[env.bool_c, r_c]);
        let qmk_expr = env.b.app(
            env.b.cnst(quot_mk_n, &[env.l1]),
            &[env.bool_c, r_c, env.b.cnst(ax_n, &[env.lu, env.lv])],
        );
        let kqa_n = env.b.name(&["kq_ax"]);
        env.b.push_def(kqa_n, &[env.u, env.v], quot_t, qmk_expr);
        let lhs = env.b.cnst(kqa_n, &[env.l1, env.l0]);
        let rhs = env.b.cnst(kqa_n, &[env.l0, env.l1]);
        push_k_rec_bool_theorem(&env, "kq_ax", quot_t, env.l1, lhs, rhs);
        assert_strict_rejected(
            &env.b.finish(),
            "TYPE_MISMATCH",
            "0-arg Quot.mk over poly axiom must not bypass 0-sentinel via self.s.closed",
        );
    }
}

#[test]
fn ind002_zero_axiom_short_probe_rejects_distinct_open_levels() {
    // Zero-axiom `∀ h, Nat.add 0 (Eq.rec ... 1 ... h) = 1 := fun h => rfl`
    // for both `dispatch_const` (`k`) and `make_thunk` (`k2`).
    for use_thunk_path in [false, true] {
        let env = build_env();
        let (nat_n, add_n) = env.b.add_nat_with_add();
        let nat_c = env.b.cnst(nat_n, &[]);
        let n0 = env.b.nat_u64(0);
        let n1 = env.b.nat_u64(1);
        let lam_uv = env
            .b
            .lam(&[env.bool_c], env.b.cnst(env.ph_n, &[env.lu, env.lv]));
        let k_n = env.b.name(&["kz"]);
        let (lhs, rhs) = if use_thunk_path {
            let body = env.b.lam(
                &[env.bool_c],
                env.b
                    .app(env.b.cnst(env.id_n, &[env.l2]), &[env.fn_ty, lam_uv]),
            );
            env.b.push_def(
                k_n,
                &[env.u, env.v],
                env.b.pi(&[env.bool_c], env.fn_ty),
                body,
            );
            (
                env.b
                    .app(env.b.cnst(k_n, &[env.l1, env.l0]), &[env.btrue_c]),
                env.b
                    .app(env.b.cnst(k_n, &[env.l0, env.l1]), &[env.btrue_c]),
            )
        } else {
            env.b.push_def(k_n, &[env.u, env.v], env.fn_ty, lam_uv);
            (
                env.b.cnst(k_n, &[env.l1, env.l0]),
                env.b.cnst(k_n, &[env.l0, env.l1]),
            )
        };
        let eq_fn = env.b.cnst(env.eq_n, &[env.l2]);
        let eq_lr = env.b.app(eq_fn, &[env.fn_ty, lhs, rhs]);
        let mot = env.b.lam(
            &[
                env.fn_ty,
                env.b.app(eq_fn, &[env.fn_ty, lhs, env.b.bvar(0)]),
            ],
            nat_c,
        );
        let rec_app = env.b.app(
            env.b.cnst(env.eq_rec_n, &[env.l1, env.l2]),
            &[env.fn_ty, lhs, mot, n1, rhs, env.b.bvar(0)],
        );
        let add_app = env.b.app(env.b.cnst(add_n, &[]), &[n0, rec_app]);
        let eq_nat = env.b.cnst(env.eq_n, &[env.l1]);
        let thm_n = env.b.name(&["zero_ax_ind002"]);
        env.b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: env.b.pi(&[eq_lr], env.b.app(eq_nat, &[nat_c, add_app, n1])),
            val: env.b.lam(
                &[eq_lr],
                env.b
                    .app(env.b.cnst(env.eq_refl_n, &[env.l1]), &[nat_c, n1]),
            ),
            all: Box::new([thm_n]),
        });
        assert_strict_rejected(
            &env.b.finish(),
            "TYPE_MISMATCH",
            if use_thunk_path {
                "zero-axiom make_thunk short-probe must reject"
            } else {
                "zero-axiom dispatch_const short-probe must reject"
            },
        );
    }
}

#[test]
fn captured_cache_rejects_distinct_open_levels() {
    // Regression guard: `compute.rs`'s single-free-var `captured` cache MUST exclude
    // expressions with `OPEN_LEVELS` even when both calls capture the exact same forced
    // WHNF heap cell (`Cell::Data`), so `kcap.{1, 0} shared_box` and `kcap.{0, 1} shared_box`
    // cannot share a thunk and falsely satisfy `same_endpoint` in `Eq.rec` K-reduction.
    let env = build_env();
    // 1-field inductive `Box : Type 0 | mk : Bool -> Box` so `Box.mk Bool.true` is a `Cell::Data`.
    let box_n = env.b.name(&["Box"]);
    let box_mk_n = env.b.name(&["Box", "mk"]);
    let box_rec_n = env.b.name(&["Box", "rec"]);
    let box_c = env.b.cnst(box_n, &[]);
    let box_mk_c = env.b.cnst(box_mk_n, &[]);
    let lw = env.b.l_param(env.u);
    let sw = env.b.sort(lw);
    let box_mot = env.b.pi(&[box_c], sw);
    let box_minor = env.b.pi(
        &[env.bool_c],
        env.b
            .app(env.b.bvar(1), &[env.b.app(box_mk_c, &[env.b.bvar(0)])]),
    );
    let box_rec_ty = env.b.pi(
        &[box_mot, box_minor, box_c],
        env.b.app(env.b.bvar(2), &[env.b.bvar(0)]),
    );
    let box_rhs = env.b.lam(
        &[box_mot, box_minor, env.bool_c],
        env.b.app(env.b.bvar(1), &[env.b.bvar(0)]),
    );
    env.b.push_inductive_block(
        vec![InductiveInfo {
            name: box_n,
            level_params: Box::new([]),
            ty: env.b.type0(),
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
            level_params: Box::new([]),
            ty: env.b.pi(&[env.bool_c], box_c),
            indep_ind: box_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: box_rec_n,
            level_params: Box::new([env.u]),
            ty: box_rec_ty,
            all: Box::new([box_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: box_mk_n,
                nfields: 1,
                rhs: box_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `shared_box = myId.{1} Box (Box.mk Bool.true)` is a shared `Val::App` whose single
    // `Cell::App` updates in-place to `Cell::Alias(Cell::Data(Box.mk, [true]))` when forced
    // as the major premise of `Box.rec`.
    let box_true = env.b.app(box_mk_c, &[env.btrue_c]);
    let shared_box = env
        .b
        .app(env.b.cnst(env.id_n, &[env.l1]), &[box_c, box_true]);

    // `kcap.{u, v} (bx : Box) : Bool -> Type 0 :=
    //    Box.rec.{2} (fun _ => Box -> Bool -> Type 0)
    //      (fun _ g => myId.{2} _ (fun _ => (fun (_ : Box) => Phantom2.{u, v}) g))
    //      bx bx`
    let kcap_n = env.b.name(&["kcap"]);
    let const_ph = env.b.lam(&[box_c], env.b.cnst(env.ph_n, &[env.lu, env.lv]));
    // Inside `lam [_, g, _]`: `g = bvar(1)`.
    let single_var_open = env
        .b
        .lam(&[env.bool_c], env.b.app(const_ph, &[env.b.bvar(1)]));
    let branch_fn = env.b.lam(
        &[env.bool_c, box_c],
        env.b.app(
            env.b.cnst(env.id_n, &[env.l2]),
            &[env.fn_ty, single_var_open],
        ),
    );
    let ret_ty = env.b.pi(&[box_c], env.fn_ty);
    let mot = env.b.lam(&[box_c], ret_ty);
    let kcap_body = env.b.lam(
        &[box_c],
        env.b.app(
            env.b.cnst(box_rec_n, &[env.l2]),
            &[mot, branch_fn, env.b.bvar(0), env.b.bvar(0)],
        ),
    );
    env.b.push_def(
        kcap_n,
        &[env.u, env.v],
        env.b.pi(&[box_c], env.fn_ty),
        kcap_body,
    );

    let lhs = env
        .b
        .app(env.b.cnst(kcap_n, &[env.l1, env.l0]), &[shared_box]);
    let rhs = env
        .b
        .app(env.b.cnst(kcap_n, &[env.l0, env.l1]), &[shared_box]);
    push_k_rec_bool_theorem(&env, "kcap_10_01", env.fn_ty, env.l2, lhs, rhs);

    assert_strict_rejected(
        &env.b.finish(),
        "TYPE_MISMATCH",
        "single-free-var captured cache must exclude OPEN_LEVELS expressions",
    );
}

#[test]
fn body_sharing_let_and_answers_reject_distinct_open_levels() {
    // Regression guard: neither two-generation `BodySharing` (`TAG_LET` & multi-var thunks)
    // nor bounded `Answers` may share results across distinct universe instantiations `{1, 0}` vs `{0, 1}`.
    let env = build_env();
    // 2-arg universe-polymorphic `def kle2.{u, v} (a b : Bool) : Bool -> Type 0 :=
    //   let h := (fun (_ : Bool) => (fun (_ : Bool) => Phantom2.{u, v}) b) a
    //   fun _ => h`
    let kle2_n = env.b.name(&["kle2"]);
    let const_ph = env
        .b
        .lam(&[env.bool_c], env.b.cnst(env.ph_n, &[env.lu, env.lv]));
    // Inside `lam [a, b]`: `a = bvar(1)`, `b = bvar(0)` -> 2-var open-level `let` value!
    let two_var_open = env.b.lam(
        &[env.bool_c],
        env.b.app(
            env.b
                .lam(&[env.bool_c], env.b.app(const_ph, &[env.b.bvar(2)])),
            &[env.b.bvar(2)],
        ),
    );
    let kle2_body = env.b.lam(
        &[env.bool_c, env.bool_c],
        env.b.let_expr(env.fn_ty, two_var_open, env.b.bvar(0)),
    );
    env.b.push_def(
        kle2_n,
        &[env.u, env.v],
        env.b.pi(&[env.bool_c, env.bool_c], env.fn_ty),
        kle2_body,
    );

    let lhs = env.b.app(
        env.b.cnst(kle2_n, &[env.l1, env.l0]),
        &[env.btrue_c, env.btrue_c],
    );
    let rhs = env.b.app(
        env.b.cnst(kle2_n, &[env.l0, env.l1]),
        &[env.btrue_c, env.btrue_c],
    );
    push_k_rec_bool_theorem(&env, "kle2_10_01", env.fn_ty, env.l2, lhs, rhs);

    assert_strict_rejected(
        &env.b.finish(),
        "TYPE_MISMATCH",
        "BodySharing and Answers must exclude OPEN_LEVELS expressions",
    );
}
