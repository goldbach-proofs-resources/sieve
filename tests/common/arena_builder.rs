use std::cell::{Ref, RefCell, RefMut};

use fast_lean_kernel::arena::intern::GlobalArena;
use fast_lean_kernel::kernel::check_arena_v2;
use fast_lean_kernel::kernel::decl::{CheckConfig, CheckStats};
use fast_lean_kernel::types::{
    BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, KernelOutcome,
    LevelId, LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
};
use num_bigint::BigUint;

pub fn check_arena(arena: &GlobalArena) -> KernelOutcome {
    check_arena_v2(arena, CheckConfig::default()).0
}

pub fn check_arena_parallel(arena: &GlobalArena, num_threads: usize) -> KernelOutcome {
    check_arena_v2(
        arena,
        CheckConfig {
            num_threads,
            ..CheckConfig::default()
        },
    )
    .0
}

pub fn check_arena_with_config(
    arena: &GlobalArena,
    config: CheckConfig,
) -> (KernelOutcome, CheckStats) {
    check_arena_v2(arena, config)
}

/// Ergonomic term & declaration builder over `GlobalArena`'s public API.
/// `RefCell` enables nested expression composition (`b.app(b.cnst(...), &[...])`).
pub struct ArenaBuilder(pub RefCell<GlobalArena>);

impl ArenaBuilder {
    pub fn new() -> Self {
        Self(RefCell::new(GlobalArena::new()))
    }

    pub fn name(&self, path: &[&str]) -> NameId {
        let mut arena = self.0.borrow_mut();
        let mut cur = NameId::ANONYMOUS;
        for &seg in path {
            cur = arena.intern_name_str(cur, seg);
        }
        cur
    }

    pub fn l_param(&self, n: NameId) -> LevelId {
        self.0.borrow_mut().intern_level(LevelNode::Param(n))
    }

    pub fn l_succ(&self, l: LevelId) -> LevelId {
        self.0.borrow_mut().intern_level(LevelNode::Succ(l))
    }

    pub fn l_imax(&self, a: LevelId, b: LevelId) -> LevelId {
        self.0.borrow_mut().intern_level(LevelNode::IMax(a, b))
    }

    pub fn sort(&self, l: LevelId) -> ExprId {
        self.0.borrow_mut().intern_sort(l)
    }

    pub fn prop(&self) -> ExprId {
        self.sort(LevelId::ZERO)
    }

    pub fn type0(&self) -> ExprId {
        let l1 = self.l_succ(LevelId::ZERO);
        self.sort(l1)
    }

    pub fn bvar(&self, idx: u32) -> ExprId {
        self.0.borrow_mut().intern_bvar(idx)
    }

    pub fn cnst(&self, n: NameId, ls: &[LevelId]) -> ExprId {
        self.0.borrow_mut().intern_const(n, ls)
    }

    pub fn app(&self, f: ExprId, args: &[ExprId]) -> ExprId {
        let mut arena = self.0.borrow_mut();
        let mut cur = f;
        for &a in args {
            cur = arena.intern_app(cur, a);
        }
        cur
    }

    pub fn pi(&self, doms: &[ExprId], body: ExprId) -> ExprId {
        let mut arena = self.0.borrow_mut();
        let mut cur = body;
        for &d in doms.iter().rev() {
            cur = arena.intern_forall(NameId::ANONYMOUS, d, cur, BinderInfo::Default);
        }
        cur
    }

    pub fn lam(&self, doms: &[ExprId], body: ExprId) -> ExprId {
        let mut arena = self.0.borrow_mut();
        let mut cur = body;
        for &d in doms.iter().rev() {
            cur = arena.intern_lam(NameId::ANONYMOUS, d, cur, BinderInfo::Default);
        }
        cur
    }

    pub fn let_expr(&self, ty: ExprId, val: ExprId, body: ExprId) -> ExprId {
        self.0
            .borrow_mut()
            .intern_let(NameId::ANONYMOUS, ty, val, body, false)
    }

    pub fn proj(&self, struct_name: NameId, field_idx: u32, struct_expr: ExprId) -> ExprId {
        self.0
            .borrow_mut()
            .intern_proj(struct_name, field_idx, struct_expr)
    }

    pub fn nat_u64(&self, v: u64) -> ExprId {
        self.0.borrow_mut().intern_nat_u64(v)
    }

    pub fn nat_big(&self, v: &BigUint) -> ExprId {
        self.0.borrow_mut().intern_nat_big(v)
    }

    pub fn push_decl(&self, decl: Decl) {
        self.0.borrow_mut().push_decl(decl);
    }

    pub fn push_inductive_block(
        &self,
        types: Vec<InductiveInfo>,
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) {
        self.0.borrow_mut().push_inductive_block(types, ctors, recs);
    }

    pub fn add_false(&self) -> NameId {
        let false_n = self.name(&["False"]);
        let false_rec = self.name(&["False", "rec"]);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let sort_u = self.sort(lu);
        let prop = self.prop();
        let fc = self.cnst(false_n, &[]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let mot = self.pi(&[fc], sort_u);
        let ret = self.app(b1, &[b0]);
        let rec_ty = self.pi(&[mot, fc], ret);
        self.push_inductive_block(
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
                name: false_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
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
        false_n
    }

    pub fn add_true(&self) -> (NameId, NameId) {
        let true_n = self.name(&["True"]);
        let intro_n = self.name(&["True", "intro"]);
        let rec_n = self.name(&["True", "rec"]);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let sort_u = self.sort(lu);
        let prop = self.prop();
        let tc = self.cnst(true_n, &[]);
        let ic = self.cnst(intro_n, &[]);
        let b0 = self.bvar(0);
        let b2 = self.bvar(2);
        let mot_ty = self.pi(&[tc], sort_u);
        let minor_ty = self.app(b0, &[ic]);
        let ret = self.app(b2, &[b0]);
        let rec_ty = self.pi(&[mot_ty, minor_ty, tc], ret);
        let rhs = self.lam(&[mot_ty, minor_ty], b0);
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

    pub fn add_eq(&self) -> (NameId, NameId, NameId) {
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
        let refl_ret = self.app(eq_u, &[b1, b0, b0]);
        let refl_ty = self.pi(&[sort_u, b0], refl_ret);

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

    pub fn lit_str(&self, s: &str) -> ExprId {
        self.0.borrow_mut().intern_str(s)
    }

    pub fn add_bool(&self) -> (NameId, NameId, NameId, NameId) {
        let bool_n = self.name(&["Bool"]);
        let false_n = self.name(&["Bool", "false"]);
        let true_n = self.name(&["Bool", "true"]);
        let rec_n = self.name(&["Bool", "rec"]);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let sort_u = self.sort(lu);
        let type0 = self.type0();
        let bc = self.cnst(bool_n, &[]);
        let fc = self.cnst(false_n, &[]);
        let tc = self.cnst(true_n, &[]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b3 = self.bvar(3);

        let mot = self.pi(&[bc], sort_u);
        let m_false = self.app(b0, &[fc]);
        let m_true = self.app(b1, &[tc]);
        let ret = self.app(b3, &[b0]);
        let rec_ty = self.pi(&[mot, m_false, m_true, bc], ret);
        let rhs_false = self.lam(&[mot, m_false, m_true], b1);
        let rhs_true = self.lam(&[mot, m_false, m_true], b0);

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
        (bool_n, false_n, true_n, rec_n)
    }

    pub fn add_nat(&self) -> (NameId, NameId, NameId, NameId) {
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
        let ih_ty = self.app(b2, &[b0]);
        let succ_b1 = self.app(sc, &[b1]);
        let m_succ_ret = self.app(b3, &[succ_b1]);
        let m_succ = self.pi(&[nc, ih_ty], m_succ_ret);
        let rec_ret = self.app(b3, &[b0]);
        let rec_ty = self.pi(&[mot, m_zero, m_succ, nc], rec_ret);

        let rhs_zero = self.lam(&[mot, m_zero, m_succ], b1);
        let rec_call = self.app(rec_c, &[b3, b2, b1, b0]);
        let rhs_succ_body = self.app(b1, &[b0, rec_call]);
        let rhs_succ = self.lam(&[mot, m_zero, m_succ, nc], rhs_succ_body);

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
        (nat_n, zero_n, succ_n, rec_n)
    }

    pub fn add_axiom(&self, name: NameId, level_params: Box<[NameId]>, ty: ExprId) {
        self.push_decl(Decl::Axiom {
            name,
            level_params,
            ty,
            is_unsafe: false,
        });
    }

    pub fn add_def(&self, name: NameId, ty: ExprId, val: ExprId) {
        self.push_decl(Decl::Definition {
            name,
            level_params: Box::new([]),
            ty,
            val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([name]),
        });
    }

    pub fn add_thm(&self, name: NameId, ty: ExprId, val: ExprId) {
        self.push_decl(Decl::Theorem {
            name,
            level_params: Box::new([]),
            ty,
            val,
            all: Box::new([name]),
        });
    }

    pub fn finish_raw(self) -> GlobalArena {
        self.0.into_inner()
    }

    pub fn finish(self) -> GlobalArena {
        let mut arena = self.0.into_inner();
        arena.finalize_readonly();
        arena
    }

    pub fn borrow(&self) -> Ref<'_, GlobalArena> {
        self.0.borrow()
    }

    pub fn borrow_mut(&self) -> RefMut<'_, GlobalArena> {
        self.0.borrow_mut()
    }
}
