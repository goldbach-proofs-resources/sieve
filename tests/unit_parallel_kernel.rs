//! Parallel DAG Kernel Integration & Soundness Tests (M3 Demo 2.0).
//!
//! Covers:
//! 1. 1 vs 4 vs 8 thread equivalence on rich valid arenas (inductives, nested inductives,
//!    `outParam`, `Eq`, `Quot` + `Quot.lift` reduction, `Nat` + `LitNat`, `Bool` + `Nat.beq`,
//!    `String` + `LitStr`, wide parallel theorem fan-out).
//! 2. Adversarial soundness under 1, 4, and 8 threads: self-reference (`014_selfProof`-style),
//!    forward reference under concurrent race, duplicate declaration names, `unsafe`/`partial`
//!    in `StrictArena`, `Lean.trustCompiler` / `ofReduceBool` / `ofReduceNat` (`Declined`),
//!    ill-typed / non-Prop theorems, `Quot` before `Eq` under concurrent race, orphan inductives.
//! 3. `CheckPolicy::OleanLibrary` semantics: `Partial` typechecked & opaque (never unfolded),
//!    `Unsafe` skipped & invisible to safe decls, `trust_axioms` counted & typechecked,
//!    bad safe theorems still `Rejected`.

use fast_lean_kernel::arena::intern::GlobalArena;
use fast_lean_kernel::kernel::decl::{
    check_arena, check_arena_parallel, check_arena_with_config, CheckConfig,
};
use fast_lean_kernel::kernel::CheckPolicy;
use fast_lean_kernel::types::{
    BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, KernelOutcome,
    LevelId, LevelNode, NameId, QuotKind, RecursorInfo, RecursorRule, ReducibilityHints,
};

struct Builder {
    arena: GlobalArena,
}

impl Builder {
    fn new() -> Self {
        Self {
            arena: GlobalArena::new(),
        }
    }

    fn name(&mut self, path: &[&str]) -> NameId {
        let mut cur = NameId::ANONYMOUS;
        for &seg in path {
            cur = self.arena.intern_name_str(cur, seg);
        }
        cur
    }

    fn l_param(&mut self, n: NameId) -> LevelId {
        self.arena.intern_level(LevelNode::Param(n))
    }

    fn l_succ(&mut self, l: LevelId) -> LevelId {
        self.arena.intern_level(LevelNode::Succ(l))
    }

    fn sort(&mut self, l: LevelId) -> ExprId {
        self.arena.intern_sort(l)
    }

    fn prop(&mut self) -> ExprId {
        self.sort(LevelId::ZERO)
    }

    fn type0(&mut self) -> ExprId {
        let l1 = self.l_succ(LevelId::ZERO);
        self.sort(l1)
    }

    fn bvar(&mut self, idx: u32) -> ExprId {
        self.arena.intern_bvar(idx)
    }

    fn cnst(&mut self, n: NameId, ls: &[LevelId]) -> ExprId {
        self.arena.intern_const(n, ls)
    }

    fn app(&mut self, f: ExprId, args: &[ExprId]) -> ExprId {
        let mut cur = f;
        for &a in args {
            cur = self.arena.intern_app(cur, a);
        }
        cur
    }

    fn pi(&mut self, doms: &[ExprId], body: ExprId) -> ExprId {
        let mut cur = body;
        for &d in doms.iter().rev() {
            cur = self
                .arena
                .intern_forall(NameId::ANONYMOUS, d, cur, BinderInfo::Default);
        }
        cur
    }

    fn lam(&mut self, doms: &[ExprId], body: ExprId) -> ExprId {
        let mut cur = body;
        for &d in doms.iter().rev() {
            cur = self
                .arena
                .intern_lam(NameId::ANONYMOUS, d, cur, BinderInfo::Default);
        }
        cur
    }

    fn add_false(&mut self) -> NameId {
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
        self.arena.push_inductive_block(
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

    fn add_true(&mut self) -> (NameId, NameId) {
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
        self.arena.push_inductive_block(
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

    fn add_eq(&mut self) -> (NameId, NameId) {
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
        let b5 = self.bvar(5);

        let eq_u = self.cnst(eq_n, &[lu]);
        let refl_u = self.cnst(refl_n, &[lu]);

        // Eq.{u} : ∀ (α : Sort u) (a : #0) (b : #1), Prop
        let eq_ty = self.pi(&[sort_u, b0, b1], prop);
        // Eq.refl.{u} : ∀ (α : Sort u) (a : #0), Eq.{u} #1 #0 #0
        let refl_ret = self.app(eq_u, &[b1, b0, b0]);
        let refl_ty = self.pi(&[sort_u, b0], refl_ret);

        // Eq.rec.{u_1, u} :
        //   ∀ (α : Sort u) (a : #0)
        //     (motive : ∀ (b : #1) (_ : Eq.{u} #2 #1 #0), Sort u_1)
        //     (minor : #0 #1 (Eq.refl.{u} #2 #1))
        //     (b : #3) (t : Eq.{u} #4 #3 #0),
        //     #3 #1 #0
        let eq_in_mot = self.app(eq_u, &[b2, b1, b0]);
        let mot_ty = self.pi(&[b1, eq_in_mot], sort_u1);
        let refl_in_minor = self.app(refl_u, &[b2, b1]);
        let minor_ty = self.app(b0, &[b1, refl_in_minor]);
        let eq_major = self.app(eq_u, &[b4, b3, b0]);
        let rec_ret = self.app(b3, &[b1, b0]);
        let rec_ty = self.pi(&[sort_u, b0, mot_ty, minor_ty, b3, eq_major], rec_ret);
        let _ = b5;
        let rhs = self.lam(&[sort_u, b0, mot_ty, minor_ty], b0);

        self.arena.push_inductive_block(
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
        (eq_n, refl_n)
    }

    fn add_quot_suite(&mut self, eq_n: NameId) -> (NameId, NameId, NameId, NameId) {
        let q_n = self.name(&["Quot"]);
        let mk_n = self.name(&["Quot", "mk"]);
        let lift_n = self.name(&["Quot", "lift"]);
        let ind_n = self.name(&["Quot", "ind"]);
        let u = self.name(&["u"]);
        let v = self.name(&["v"]);
        let lu = self.l_param(u);
        let lv = self.l_param(v);
        let sort_u = self.sort(lu);
        let sort_v = self.sort(lv);
        let prop = self.prop();
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let b4 = self.bvar(4);

        let rel = self.pi(&[b0, b1], prop);
        let qc = self.cnst(q_n, &[lu]);
        let mkc = self.cnst(mk_n, &[lu]);
        let eqv = self.cnst(eq_n, &[lv]);

        // Quot
        let q_ty = self.pi(&[sort_u, rel], sort_u);
        self.arena.push_decl(Decl::Quot {
            name: q_n,
            level_params: Box::new([u]),
            ty: q_ty,
            kind: QuotKind::Type,
        });

        // Quot.mk
        let q_2_1 = self.app(qc, &[b2, b1]);
        let mk_ty = self.pi(&[sort_u, rel, b1], q_2_1);
        self.arena.push_decl(Decl::Quot {
            name: mk_n,
            level_params: Box::new([u]),
            ty: mk_ty,
            kind: QuotKind::Ctor,
        });

        // Quot.lift
        let f_ty = self.pi(&[b2], b1);
        let r_ab = self.app(b4, &[b1, b0]);
        let fa = self.app(b3, &[b2]);
        let fb = self.app(b3, &[b1]);
        let eq_fafb = self.app(eqv, &[b4, fa, fb]);
        let h_ty = self.pi(&[b3, b4, r_ab], eq_fafb);
        let q_4_3 = self.app(qc, &[b4, b3]);
        let lift_ty = self.pi(&[sort_u, rel, sort_v, f_ty, h_ty, q_4_3], b3);
        self.arena.push_decl(Decl::Quot {
            name: lift_n,
            level_params: Box::new([u, v]),
            ty: lift_ty,
            kind: QuotKind::Lift,
        });

        // Quot.ind
        let q_1_0 = self.app(qc, &[b1, b0]);
        let beta_ty = self.pi(&[q_1_0], prop);
        let qmk_320 = self.app(mkc, &[b3, b2, b0]);
        let beta_qmk = self.app(b1, &[qmk_320]);
        let ind_mk_ty = self.pi(&[b2], beta_qmk);
        let q_3_2 = self.app(qc, &[b3, b2]);
        let ind_ret = self.app(b2, &[b0]);
        let ind_ty = self.pi(&[sort_u, rel, beta_ty, ind_mk_ty, q_3_2], ind_ret);
        self.arena.push_decl(Decl::Quot {
            name: ind_n,
            level_params: Box::new([u]),
            ty: ind_ty,
            kind: QuotKind::Ind,
        });

        (q_n, mk_n, lift_n, ind_n)
    }

    fn add_bool(&mut self) -> (NameId, NameId, NameId) {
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

        self.arena.push_inductive_block(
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

    fn add_nat(&mut self) -> (NameId, NameId, NameId, NameId) {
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

        self.arena.push_inductive_block(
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

    fn add_out_param(&mut self) -> NameId {
        let out_n = self.name(&["outParam"]);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let sort_u = self.sort(lu);
        let b0 = self.bvar(0);
        let ty = self.pi(&[sort_u], sort_u);
        let val = self.lam(&[sort_u], b0);
        self.arena.push_decl(Decl::Definition {
            name: out_n,
            level_params: Box::new([u]),
            ty,
            val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([out_n]),
        });
        out_n
    }

    /// Polymorphic `Box.{u} (α : Type u) : Type u | mk (val : α) : Box.{u} α` (non-recursive).
    fn add_box_inductive(&mut self) -> (NameId, NameId) {
        let box_n = self.name(&["Box"]);
        let mk_n = self.name(&["Box", "mk"]);
        let rec_n = self.name(&["Box", "rec"]);
        let u = self.name(&["u"]);
        let u1 = self.name(&["u_1"]);
        let lu = self.l_param(u);
        let lu1 = self.l_param(u1);
        let type_u = self.l_succ(lu);
        let sort_type_u = self.sort(type_u);
        let sort_u1 = self.sort(lu1);
        let box_u = self.cnst(box_n, &[lu]);
        let mk_u = self.cnst(mk_n, &[lu]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);

        let ind_ty = self.pi(&[sort_type_u], sort_type_u);
        let box_b1 = self.app(box_u, &[b1]);
        let mk_ty = self.pi(&[sort_type_u, b0], box_b1);

        let box_b0 = self.app(box_u, &[b0]);
        let mot_ty = self.pi(&[box_b0], sort_u1);
        let mk_app = self.app(mk_u, &[b2, b0]);
        let minor_ret = self.app(b1, &[mk_app]);
        let minor_ty = self.pi(&[b1], minor_ret);
        let box_b2 = self.app(box_u, &[b2]);
        let rec_ret = self.app(b2, &[b0]);
        let rec_ty = self.pi(&[sort_type_u, mot_ty, minor_ty, box_b2], rec_ret);

        let rhs_body = self.app(b1, &[b0]);
        let rhs = self.lam(&[sort_type_u, mot_ty, minor_ty, b2], rhs_body);
        let _ = b3;

        self.arena.push_inductive_block(
            vec![InductiveInfo {
                name: box_n,
                level_params: Box::new([u]),
                ty: ind_ty,
                num_params: 1,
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
                level_params: Box::new([u]),
                ty: mk_ty,
                indep_ind: box_n,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u1, u]),
                ty: rec_ty,
                all: Box::new([box_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: mk_n,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        (box_n, mk_n)
    }

    /// Nested inductive: `Rose : Type 0 | leaf : Nat → Rose | node : Box.{0} Rose → Rose`
    /// Exercises nested expansion, `persist_level`, `get_ind_meta`, `get_external_view`, `get_ctor`.
    fn add_nested_rose(
        &mut self,
        nat_n: NameId,
        box_n: NameId,
        box_mk: NameId,
    ) -> (NameId, NameId, NameId, NameId) {
        let rose_n = self.name(&["Rose"]);
        let leaf_n = self.name(&["Rose", "leaf"]);
        let node_n = self.name(&["Rose", "node"]);
        let rec_n = self.name(&["Rose", "rec"]);
        let u1 = self.name(&["u_1"]);
        let lu1 = self.l_param(u1);
        let sort_u1 = self.sort(lu1);
        let type0 = self.type0();

        let nat_c = self.cnst(nat_n, &[]);
        let rose_c = self.cnst(rose_n, &[]);
        let leaf_c = self.cnst(leaf_n, &[]);
        let node_c = self.cnst(node_n, &[]);
        let box0_c = self.cnst(box_n, &[LevelId::ZERO]);
        let box_mk0_c = self.cnst(box_mk, &[LevelId::ZERO]);
        let box_rose = self.app(box0_c, &[rose_c]);
        let rec_c = self.cnst(rec_n, &[lu1]);
        let rec1_n = self.name(&["Rose", "rec_1"]);
        let rec1_c = self.cnst(rec1_n, &[lu1]);

        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let b4 = self.bvar(4);
        let b5 = self.bvar(5);

        let leaf_ty = self.pi(&[nat_c], rose_c);
        let node_ty = self.pi(&[box_rose], rose_c);

        // Motives:
        //   motive_1 : Rose → Sort u_1        (at depth 0 -> bvar shifts)
        //   motive_2 : Box.{0} Rose → Sort u_1
        // Minors (order: leaf, node, Box.mk):
        //   m_leaf : ∀ (n : Nat), motive_1 (Rose.leaf n)
        //   m_node : ∀ (a : Box.{0} Rose), motive_2 a → motive_1 (Rose.node a)
        //   m_bmk  : ∀ (val : Rose), motive_1 val → motive_2 (Box.mk.{0} Rose val)
        // Major for Rose.rec: (t : Rose) → motive_1 t
        // Major for Rose.rec_1: (t : Box.{0} Rose) → motive_2 t
        let mot1 = self.pi(&[rose_c], sort_u1);
        let mot2 = self.pi(&[box_rose], sort_u1);

        // Under [mot1(#1), mot2(#0)]:
        let leaf_b0 = self.app(leaf_c, &[b0]);
        let m_leaf_ret = self.app(b2, &[leaf_b0]);
        let m_leaf = self.pi(&[nat_c], m_leaf_ret);

        // Under [mot1(#2), mot2(#1), m_leaf(#0)]:
        let m_node_ih = self.app(b2, &[b0]);
        let node_b1 = self.app(node_c, &[b1]);
        let m_node_ret = self.app(b4, &[node_b1]);
        let m_node = self.pi(&[box_rose, m_node_ih], m_node_ret);

        // Under [mot1(#3), mot2(#2), m_leaf(#1), m_node(#0)]:
        let m_bmk_ih = self.app(b4, &[b0]);
        let bmk_b1 = self.app(box_mk0_c, &[rose_c, b1]);
        let m_bmk_ret = self.app(b4, &[bmk_b1]);
        let m_bmk = self.pi(&[rose_c, m_bmk_ih], m_bmk_ret);

        // Rose.rec type: under [mot1(#4), mot2(#3), m_leaf(#2), m_node(#1), m_bmk(#0), t(#0 -> shifts +1)]
        let rec_ret = self.app(b5, &[b0]);
        let rec_ty = self.pi(&[mot1, mot2, m_leaf, m_node, m_bmk, rose_c], rec_ret);

        // Rose.rec rules:
        // leaf: fun mot1 mot2 m_leaf m_node m_bmk n => m_leaf n  (m_leaf is #3, n is #0)
        let rhs_leaf_body = self.app(b3, &[b0]);
        let rhs_leaf = self.lam(&[mot1, mot2, m_leaf, m_node, m_bmk, nat_c], rhs_leaf_body);

        // node: fun mot1 mot2 m_leaf m_node m_bmk a => m_node a (Rose.rec_1 mot1 mot2 m_leaf m_node m_bmk a)
        // vars: mot1=#5, mot2=#4, m_leaf=#3, m_node=#2, m_bmk=#1, a=#0
        let rec1_call = self.app(rec1_c, &[b5, b4, b3, b2, b1, b0]);
        let rhs_node_body = self.app(b2, &[b0, rec1_call]);
        let rhs_node = self.lam(
            &[mot1, mot2, m_leaf, m_node, m_bmk, box_rose],
            rhs_node_body,
        );

        // Rose.rec_1 type & rule:
        // under [mot1(#4), mot2(#3), m_leaf(#2), m_node(#1), m_bmk(#0), t:Box Rose(#0)] -> mot2(#4) #0
        let rec1_ret = self.app(b4, &[b0]);
        let rec1_ty = self.pi(&[mot1, mot2, m_leaf, m_node, m_bmk, box_rose], rec1_ret);
        // Box.mk rule: fun mot1 mot2 m_leaf m_node m_bmk val => m_bmk val (Rose.rec mot1 mot2 m_leaf m_node m_bmk val)
        let rec_call = self.app(rec_c, &[b5, b4, b3, b2, b1, b0]);
        let rhs_bmk_body = self.app(b1, &[b0, rec_call]);
        let rhs_bmk = self.lam(&[mot1, mot2, m_leaf, m_node, m_bmk, rose_c], rhs_bmk_body);

        self.arena.push_inductive_block(
            vec![InductiveInfo {
                name: rose_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([rose_n]),
                ctors: Box::new([leaf_n, node_n]),
                num_nested: 1,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: leaf_n,
                    level_params: Box::new([]),
                    ty: leaf_ty,
                    indep_ind: rose_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: node_n,
                    level_params: Box::new([]),
                    ty: node_ty,
                    indep_ind: rose_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![
                RecursorInfo {
                    name: rec_n,
                    level_params: Box::new([u1]),
                    ty: rec_ty,
                    all: Box::new([rose_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 3,
                    rules: Box::new([
                        RecursorRule {
                            ctor: leaf_n,
                            nfields: 1,
                            rhs: rhs_leaf,
                        },
                        RecursorRule {
                            ctor: node_n,
                            nfields: 1,
                            rhs: rhs_node,
                        },
                    ]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: rec1_n,
                    level_params: Box::new([u1]),
                    ty: rec1_ty,
                    all: Box::new([rose_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 3,
                    rules: Box::new([RecursorRule {
                        ctor: box_mk,
                        nfields: 1,
                        rhs: rhs_bmk,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
            ],
        );
        (rose_n, leaf_n, node_n, rec_n)
    }

    fn add_string_prereqs(
        &mut self,
        nat_n: NameId,
    ) -> (NameId, NameId, NameId, NameId, NameId, NameId) {
        let type0 = self.type0();
        let nat_c = self.cnst(nat_n, &[]);

        // Minimal Char + Char.ofNat
        let char_n = self.name(&["Char"]);
        let char_of_nat = self.name(&["Char", "ofNat"]);
        self.arena.push_decl(Decl::Axiom {
            name: char_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let char_c = self.cnst(char_n, &[]);
        let of_nat_ty = self.pi(&[nat_c], char_c);
        self.arena.push_decl(Decl::Axiom {
            name: char_of_nat,
            level_params: Box::new([]),
            ty: of_nat_ty,
            is_unsafe: false,
        });

        // Minimal List.{u}, List.nil.{u}, List.cons.{u}
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let type_u = self.l_succ(lu);
        let sort_type_u = self.sort(type_u);
        let list_n = self.name(&["List"]);
        let nil_n = self.name(&["List", "nil"]);
        let cons_n = self.name(&["List", "cons"]);
        let list_ty = self.pi(&[sort_type_u], sort_type_u);
        self.arena.push_decl(Decl::Axiom {
            name: list_n,
            level_params: Box::new([u]),
            ty: list_ty,
            is_unsafe: false,
        });
        let list_u = self.cnst(list_n, &[lu]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let list_b0 = self.app(list_u, &[b0]);
        let nil_ty = self.pi(&[sort_type_u], list_b0);
        self.arena.push_decl(Decl::Axiom {
            name: nil_n,
            level_params: Box::new([u]),
            ty: nil_ty,
            is_unsafe: false,
        });
        let list_b1 = self.app(list_u, &[b1]);
        let list_b2 = self.app(list_u, &[b2]);
        let cons_ty = self.pi(&[sort_type_u, b0, list_b1], list_b2);
        self.arena.push_decl(Decl::Axiom {
            name: cons_n,
            level_params: Box::new([u]),
            ty: cons_ty,
            is_unsafe: false,
        });

        // String (canonical inductive with `String.mk : List.{0} Char -> String`) + `String.ofList`
        let str_n = self.name(&["String"]);
        let str_mk = self.name(&["String", "mk"]);
        let str_rec = self.name(&["String", "rec"]);
        let str_of_list = self.name(&["String", "ofList"]);
        let str_c = self.cnst(str_n, &[]);
        let str_mk_c = self.cnst(str_mk, &[]);
        let list0 = self.cnst(list_n, &[LevelId::ZERO]);
        let list_char = self.app(list0, &[char_c]);
        let str_mk_ty = self.pi(&[list_char], str_c);
        let sort_u = self.sort(lu);
        let str_mot = self.pi(&[str_c], sort_u);
        let str_mk_b0 = self.app(str_mk_c, &[b0]);
        let str_minor_ret = self.app(b1, &[str_mk_b0]);
        let str_minor = self.pi(&[list_char], str_minor_ret);
        let str_rec_ret = self.app(b2, &[b0]);
        let str_rec_ty = self.pi(&[str_mot, str_minor, str_c], str_rec_ret);
        let str_rhs_body = self.app(b1, &[b0]);
        let str_rhs = self.lam(&[str_mot, str_minor, list_char], str_rhs_body);
        self.arena.push_inductive_block(
            vec![InductiveInfo {
                name: str_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([str_n]),
                ctors: Box::new([str_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: str_mk,
                level_params: Box::new([]),
                ty: str_mk_ty,
                indep_ind: str_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: str_rec,
                level_params: Box::new([u]),
                ty: str_rec_ty,
                all: Box::new([str_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: str_mk,
                    nfields: 1,
                    rhs: str_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let str_of_list_ty = self.pi(&[list_char], str_c);
        self.arena.push_decl(Decl::Axiom {
            name: str_of_list,
            level_params: Box::new([]),
            ty: str_of_list_ty,
            is_unsafe: false,
        });

        (str_n, str_of_list, list_n, nil_n, cons_n, char_of_nat)
    }

    fn finish(self) -> GlobalArena {
        self.arena
    }
}

/// Builds a rich valid arena containing inductives, nested inductives, `outParam`,
/// `Eq`, `Quot` + `Quot.lift` beta-reduction, `Nat` + `LitNat`, `Bool`, `String` + `LitStr`,
/// and a wide fan-out of 64 independent definitions and theorems.
fn build_rich_valid_arena() -> GlobalArena {
    let mut b = Builder::new();
    let _false_n = b.add_false();
    let (_true_n, _true_intro) = b.add_true();
    let (eq_n, eq_refl) = b.add_eq();
    let (quot_n, quot_mk, quot_lift, _quot_ind) = b.add_quot_suite(eq_n);
    let (_bool_n, _bool_false, _bool_true) = b.add_bool();
    let (nat_n, nat_zero, nat_succ, _nat_rec) = b.add_nat();
    let out_param = b.add_out_param();
    let (box_n, box_mk) = b.add_box_inductive();
    let (rose_n, rose_leaf, rose_node, _rose_rec) = b.add_nested_rose(nat_n, box_n, box_mk);
    let (str_n, str_of_list, _list_n, list_nil, list_cons, char_of_nat) =
        b.add_string_prereqs(nat_n);

    // An inductive using `outParam` to exercise `verify_identity_annotation` under parallel cutoffs.
    {
        let tag_n = b.name(&["Tagged"]);
        let tag_mk = b.name(&["Tagged", "mk"]);
        let tag_rec = b.name(&["Tagged", "rec"]);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let type0 = b.type0();
        let l1 = b.l_succ(LevelId::ZERO);
        let out_1 = b.cnst(out_param, &[l1]);
        let nat_c = b.cnst(nat_n, &[]);
        let out_nat = b.app(out_1, &[nat_c]);
        let tag_c = b.cnst(tag_n, &[]);
        let tag_mk_c = b.cnst(tag_mk, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let mk_ty = b.pi(&[out_nat], tag_c);
        let mot = b.pi(&[tag_c], sort_u);
        let mk_b0 = b.app(tag_mk_c, &[b0]);
        let minor_ret = b.app(b1, &[mk_b0]);
        // Synthesized recursor strips `outParam`, so minor binder domain is `Nat`!
        let minor = b.pi(&[nat_c], minor_ret);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[mot, minor, tag_c], rec_ret);
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(&[mot, minor, nat_c], rhs_body);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: tag_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([tag_n]),
                ctors: Box::new([tag_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: tag_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: tag_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: tag_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([tag_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: tag_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
    }

    let l1 = b.l_succ(LevelId::ZERO);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);
    let nat_c = b.cnst(nat_n, &[]);
    let zero_c = b.cnst(nat_zero, &[]);
    let succ_c = b.cnst(nat_succ, &[]);
    let str_c = b.cnst(str_n, &[]);
    let char_n = b.name(&["Char"]);
    let char_c = b.cnst(char_n, &[]);

    // 1. LitNat def + theorem (`2 = succ (succ zero)`)
    let lit2 = b.arena.intern_nat_u64(2);
    let s0 = b.app(succ_c, &[zero_c]);
    let s1 = b.app(succ_c, &[s0]);
    let nat_lit_thm = b.name(&["lit_nat_eq"]);
    let nat_lit_ty = b.app(eq1, &[nat_c, lit2, s1]);
    let nat_lit_val = b.app(refl1, &[nat_c, lit2]);
    b.arena.push_decl(Decl::Theorem {
        name: nat_lit_thm,
        level_params: Box::new([]),
        ty: nat_lit_ty,
        val: nat_lit_val,
        all: Box::new([nat_lit_thm]),
    });

    // 2. LitStr def + theorem (`"hi" = String.ofList [Char.ofNat 104, Char.ofNat 105]`)
    let lit_hi = b.arena.intern_str("hi");
    let lit_104 = b.arena.intern_nat_u64(104);
    let lit_105 = b.arena.intern_nat_u64(105);
    let of_nat_c = b.cnst(char_of_nat, &[]);
    let c_h = b.app(of_nat_c, &[lit_104]);
    let c_i = b.app(of_nat_c, &[lit_105]);
    let nil0 = b.cnst(list_nil, &[LevelId::ZERO]);
    let cons0 = b.cnst(list_cons, &[LevelId::ZERO]);
    let nil_char = b.app(nil0, &[char_c]);
    let lst1 = b.app(cons0, &[char_c, c_i, nil_char]);
    let lst2 = b.app(cons0, &[char_c, c_h, lst1]);
    let of_list_c = b.cnst(str_of_list, &[]);
    let hi_expanded = b.app(of_list_c, &[lst2]);
    let str_lit_thm = b.name(&["lit_str_eq"]);
    let str_lit_ty = b.app(eq1, &[str_c, lit_hi, hi_expanded]);
    let str_lit_val = b.app(refl1, &[str_c, lit_hi]);
    b.arena.push_decl(Decl::Theorem {
        name: str_lit_thm,
        level_params: Box::new([]),
        ty: str_lit_ty,
        val: str_lit_val,
        all: Box::new([str_lit_thm]),
    });

    // 3. Quot.lift reduction theorem:
    //    `Quot.lift (fun x => x) (fun a b h => h) (Quot.mk Eq 7) = 7`
    {
        let b0 = b.bvar(0);
        let eq_nat = b.app(eq1, &[nat_c]);
        let id_nat = b.lam(&[nat_c], b0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let h_rel = b.app(eq1, &[nat_c, b1, b0]);
        let h_proof = b.lam(&[nat_c, nat_c, h_rel], b0);
        let _ = b2;
        let qmk1 = b.cnst(quot_mk, &[l1]);
        let qlift11 = b.cnst(quot_lift, &[l1, l1]);
        let lit7 = b.arena.intern_nat_u64(7);
        let q7 = b.app(qmk1, &[nat_c, eq_nat, lit7]);
        let lifted = b.app(qlift11, &[nat_c, eq_nat, nat_c, id_nat, h_proof, q7]);
        let thm_n = b.name(&["quot_lift_beta"]);
        let thm_ty = b.app(eq1, &[nat_c, lifted, lit7]);
        let thm_val = b.app(refl1, &[nat_c, lit7]);
        let _ = quot_n;
        b.arena.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: thm_ty,
            val: thm_val,
            all: Box::new([thm_n]),
        });
    }

    // 4. Nested inductive value + theorem
    {
        let rose_c = b.cnst(rose_n, &[]);
        let leaf_c = b.cnst(rose_leaf, &[]);
        let node_c = b.cnst(rose_node, &[]);
        let box_mk0 = b.cnst(box_mk, &[LevelId::ZERO]);
        let lit3 = b.arena.intern_nat_u64(3);
        let r0 = b.app(leaf_c, &[lit3]);
        let br0 = b.app(box_mk0, &[rose_c, r0]);
        let r1 = b.app(node_c, &[br0]);
        let def_n = b.name(&["sample_rose"]);
        b.arena.push_decl(Decl::Definition {
            name: def_n,
            level_params: Box::new([]),
            ty: rose_c,
            val: r1,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([def_n]),
        });
    }

    // 5. Wide fan-out of 64 independent defs + theorems to saturate 4 & 8 worker threads.
    for i in 0u64..64 {
        let def_name = b.name(&["Fan", &format!("d_{i}")]);
        let lit = b.arena.intern_nat_u64(i);
        let val = b.app(succ_c, &[lit]);
        b.arena.push_decl(Decl::Definition {
            name: def_name,
            level_params: Box::new([]),
            ty: nat_c,
            val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([def_name]),
        });

        let thm_name = b.name(&["Fan", &format!("t_{i}")]);
        let dc = b.cnst(def_name, &[]);
        let lit_next = b.arena.intern_nat_u64(i + 1);
        let thm_ty = b.app(eq1, &[nat_c, dc, lit_next]);
        let thm_val = b.app(refl1, &[nat_c, lit_next]);
        b.arena.push_decl(Decl::Theorem {
            name: thm_name,
            level_params: Box::new([]),
            ty: thm_ty,
            val: thm_val,
            all: Box::new([thm_name]),
        });
    }

    b.finish()
}

#[test]
fn valid_rich_arena_equivalent_across_1_4_8_threads() {
    let arena = build_rich_valid_arena();

    // Sequential fast path
    let seq = check_arena(&arena);
    assert!(
        matches!(seq, KernelOutcome::Accepted),
        "rich arena must be Accepted sequentially, got {seq:?}"
    );

    for threads in [1usize, 4, 8] {
        let (outcome, stats) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 4096,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            },
        );
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "rich arena must be Accepted on {threads} thread(s), got {outcome:?}"
        );
        assert_eq!(stats.total_decls, arena.decls.len());
        assert_eq!(stats.safe_checked, arena.decls.len());
        assert_eq!(stats.unsafe_skipped, 0);
        assert_eq!(stats.trust_axioms, 0);
        assert_eq!(stats.inductive_blocks, 9);
    }

    // Convenience helper
    assert!(matches!(
        check_arena_parallel(&arena, 4),
        KernelOutcome::Accepted
    ));
    assert!(matches!(
        check_arena_parallel(&arena, 8),
        KernelOutcome::Accepted
    ));
}

#[test]
fn adversarial_self_reference_rejected_parallel() {
    // Mirrors `014_selfProof`: `theorem loop : False := loop`
    let mut b = Builder::new();
    let false_n = b.add_false();
    let false_c = b.cnst(false_n, &[]);
    let loop_n = b.name(&["loop"]);
    let loop_c = b.cnst(loop_n, &[]);
    b.arena.push_decl(Decl::Theorem {
        name: loop_n,
        level_params: Box::new([]),
        ty: false_c,
        val: loop_c,
        all: Box::new([loop_n]),
    });
    let arena = b.finish();

    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&arena, threads);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
            "self-reference must be Rejected(UNKNOWN_CONST) on {threads} threads, got {outcome:?}"
        );
    }
}

#[test]
fn adversarial_forward_reference_rejected_under_concurrent_race() {
    // Place `use_future` BEFORE `future_proof`, surrounded by independent valid work so
    // parallel workers may visit `future_proof` concurrently — prefix cutoff MUST still reject.
    let mut b = Builder::new();
    let false_n = b.add_false();
    let false_c = b.cnst(false_n, &[]);
    let prop = b.prop();

    for i in 0..16 {
        let ax = b.name(&["PadBefore", &format!("p{i}")]);
        b.arena.push_decl(Decl::Axiom {
            name: ax,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
    }

    let future_n = b.name(&["future_proof"]);
    let future_c = b.cnst(future_n, &[]);
    let use_future_n = b.name(&["use_future"]);
    b.arena.push_decl(Decl::Theorem {
        name: use_future_n,
        level_params: Box::new([]),
        ty: false_c,
        val: future_c,
        all: Box::new([use_future_n]),
    });

    for i in 0..16 {
        let ax = b.name(&["PadMid", &format!("m{i}")]);
        b.arena.push_decl(Decl::Axiom {
            name: ax,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
    }

    b.arena.push_decl(Decl::Axiom {
        name: future_n,
        level_params: Box::new([]),
        ty: false_c,
        is_unsafe: false,
    });

    let arena = b.finish();
    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&arena, threads);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
            "forward reference must be Rejected(UNKNOWN_CONST) on {threads} threads, got {outcome:?}"
        );
    }
}

#[test]
fn adversarial_duplicate_name_and_decline_precedence() {
    // Case 1: duplicate declaration name -> Rejected(DUP_DECL)
    let mut b = Builder::new();
    let p = b.name(&["P"]);
    let prop = b.prop();
    b.arena.push_decl(Decl::Axiom {
        name: p,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    b.arena.push_decl(Decl::Axiom {
        name: p,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });
    let dup_arena = b.finish();

    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&dup_arena, threads);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "DUP_DECL"),
            "duplicate decl must be Rejected(DUP_DECL) on {threads} threads, got {outcome:?}"
        );
    }

    // Case 2: `Lean.trustCompiler` BEFORE duplicate in `StrictArena` -> Declined (matches sequential)
    let mut b2 = Builder::new();
    let tc_n = b2.name(&["Lean", "trustCompiler"]);
    let p2 = b2.name(&["P"]);
    let prop2 = b2.prop();
    b2.arena.push_decl(Decl::Axiom {
        name: tc_n,
        level_params: Box::new([]),
        ty: prop2,
        is_unsafe: false,
    });
    b2.arena.push_decl(Decl::Axiom {
        name: p2,
        level_params: Box::new([]),
        ty: prop2,
        is_unsafe: false,
    });
    b2.arena.push_decl(Decl::Axiom {
        name: p2,
        level_params: Box::new([]),
        ty: prop2,
        is_unsafe: false,
    });
    let tc_before_dup = b2.finish();

    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&tc_before_dup, threads);
        assert!(
            matches!(outcome, KernelOutcome::Declined(_)),
            "trustCompiler before duplicate must be Declined on {threads} threads, got {outcome:?}"
        );
    }
}

#[test]
fn adversarial_unsafe_partial_and_trust_axioms_strict_arena() {
    // Unsafe / Partial defs, unsafe axiom, unsafe opaque, unsafe inductive -> Rejected in StrictArena
    for safety in [DefinitionSafety::Unsafe, DefinitionSafety::Partial] {
        let mut b = Builder::new();
        let d = b.name(&["badDef"]);
        let prop = b.prop();
        let type0 = b.type0();
        b.arena.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: type0,
            val: prop,
            hints: ReducibilityHints::Opaque,
            safety,
            all: Box::new([d]),
        });
        let arena = b.finish();
        for threads in [1usize, 4, 8] {
            assert!(
                matches!(
                    check_arena_parallel(&arena, threads),
                    KernelOutcome::Rejected(ref e) if e.code == "UNSAFE_DEF"
                ),
                "{safety:?} def must be Rejected(UNSAFE_DEF) in StrictArena on {threads} threads"
            );
        }
    }

    // Unsafe axiom
    {
        let mut b = Builder::new();
        let ax = b.name(&["badAx"]);
        let prop = b.prop();
        b.arena.push_decl(Decl::Axiom {
            name: ax,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: true,
        });
        let arena = b.finish();
        for threads in [1usize, 4, 8] {
            assert!(matches!(
                check_arena_parallel(&arena, threads),
                KernelOutcome::Rejected(ref e) if e.code == "UNSAFE_AXIOM"
            ));
        }
    }

    // Unsafe inductive
    {
        let mut b = Builder::new();
        let ind_n = b.name(&["UnsafeInd"]);
        let prop = b.prop();
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: ind_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([ind_n]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: true,
                is_reflexive: false,
            }],
            vec![],
            vec![],
        );
        let arena = b.finish();
        for threads in [1usize, 4, 8] {
            assert!(matches!(
                check_arena_parallel(&arena, threads),
                KernelOutcome::Rejected(ref e) if e.code == "UNSAFE_IND"
            ));
        }
    }

    // Compiler trust axioms -> Declined in StrictArena
    for ax_path in [
        &["Lean", "trustCompiler"][..],
        &["Lean", "ofReduceBool"][..],
        &["Lean", "ofReduceNat"][..],
    ] {
        let mut b = Builder::new();
        let ax = b.name(ax_path);
        let prop = b.prop();
        b.arena.push_decl(Decl::Axiom {
            name: ax,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let arena = b.finish();
        for threads in [1usize, 4, 8] {
            let outcome = check_arena_parallel(&arena, threads);
            assert!(
                matches!(outcome, KernelOutcome::Declined(_)),
                "{ax_path:?} must be Declined on {threads} threads, got {outcome:?}"
            );
        }
    }
}

#[test]
fn adversarial_ill_typed_and_non_prop_theorems_rejected_parallel() {
    // 1. Ill-typed theorem: `theorem bad : False := True.intro`
    let mut b = Builder::new();
    let false_n = b.add_false();
    let (_true_n, true_intro) = b.add_true();
    let false_c = b.cnst(false_n, &[]);
    let intro_c = b.cnst(true_intro, &[]);
    let bad_n = b.name(&["bad_thm"]);
    b.arena.push_decl(Decl::Theorem {
        name: bad_n,
        level_params: Box::new([]),
        ty: false_c,
        val: intro_c,
        all: Box::new([bad_n]),
    });
    let bad_arena = b.finish();

    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&bad_arena, threads);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "ill-typed theorem must be Rejected(TYPE_MISMATCH) on {threads} threads, got {outcome:?}"
        );
    }

    // 2. Non-Prop theorem: `theorem not_prop : Nat := Nat.zero`
    let mut b2 = Builder::new();
    let (nat_n, nat_zero, _, _) = b2.add_nat();
    let nat_c = b2.cnst(nat_n, &[]);
    let zero_c = b2.cnst(nat_zero, &[]);
    let np_n = b2.name(&["not_prop"]);
    b2.arena.push_decl(Decl::Theorem {
        name: np_n,
        level_params: Box::new([]),
        ty: nat_c,
        val: zero_c,
        all: Box::new([np_n]),
    });
    let np_arena = b2.finish();

    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&np_arena, threads);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "NON_PROP_THEOREM"),
            "non-Prop theorem must be Rejected(NON_PROP_THEOREM) on {threads} threads, got {outcome:?}"
        );
    }
}

#[test]
fn adversarial_quot_before_eq_rejected_even_when_eq_follows_later() {
    let mut b = Builder::new();
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);
    let prop = b.prop();
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let rel = b.pi(&[b0, b1], prop);
    let q_n = b.name(&["Quot"]);
    let q_ty = b.pi(&[sort_u, rel], sort_u);

    // Put `Quot` BEFORE `Eq`, then add `Eq` afterwards so concurrent threads race on both.
    b.arena.push_decl(Decl::Quot {
        name: q_n,
        level_params: Box::new([u]),
        ty: q_ty,
        kind: QuotKind::Type,
    });
    let _ = b.add_eq();
    let arena = b.finish();

    for threads in [1usize, 4, 8] {
        let outcome = check_arena_parallel(&arena, threads);
        assert!(
            matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "QUOT_MISSING_EQ"),
            "Quot before Eq must be Rejected(QUOT_MISSING_EQ) on {threads} threads, got {outcome:?}"
        );
    }
}

struct OleanFixture {
    arena: GlobalArena,
    eq1: ExprId,
    refl1: ExprId,
    nat_c: ExprId,
    zero_c: ExprId,
    false_c: ExprId,
    intro_c: ExprId,
    p_nat_c: ExprId,
    u_def: NameId,
}

fn build_olean_policy_fixture() -> OleanFixture {
    // Valid OleanLibrary arena with:
    // - Eq, Nat, True, False
    // - trustCompiler + ofReduceBool + ofReduceNat (all 3 counted in trust_axioms)
    // - unsafe axiom, unsafe def, unsafe opaque, unsafe inductive (all skipped & counted)
    // - partial def `p_nat : Nat := Nat.zero` (typechecked, accepted, usable by type, opaque)
    // - safe theorem `Eq p_nat p_nat := Eq.refl p_nat` (Accepted!)
    let mut b = Builder::new();
    let false_n = b.add_false();
    let (_true_n, true_intro) = b.add_true();
    let (eq_n, eq_refl) = b.add_eq();
    let (nat_n, nat_zero, _, _) = b.add_nat();

    let prop = b.prop();
    let nat_c = b.cnst(nat_n, &[]);
    let zero_c = b.cnst(nat_zero, &[]);
    let false_c = b.cnst(false_n, &[]);
    let intro_c = b.cnst(true_intro, &[]);
    let l1 = b.l_succ(LevelId::ZERO);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    // 3 compiler-trust axioms (valid Sort types)
    for path in [
        &["Lean", "trustCompiler"][..],
        &["Lean", "ofReduceBool"][..],
        &["Lean", "ofReduceNat"][..],
    ] {
        let ax = b.name(path);
        b.arena.push_decl(Decl::Axiom {
            name: ax,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
    }

    // 4 unsafe declarations (axiom + def + opaque + 1-decl inductive block)
    let u_ax = b.name(&["unsafe_ax"]);
    b.arena.push_decl(Decl::Axiom {
        name: u_ax,
        level_params: Box::new([]),
        ty: false_c,
        is_unsafe: true,
    });
    let u_def = b.name(&["unsafe_def"]);
    b.arena.push_decl(Decl::Definition {
        name: u_def,
        level_params: Box::new([]),
        ty: false_c,
        val: intro_c, // intentionally bogus body — skipped!
        hints: ReducibilityHints::Opaque,
        safety: DefinitionSafety::Unsafe,
        all: Box::new([u_def]),
    });
    let u_opq = b.name(&["unsafe_opq"]);
    b.arena.push_decl(Decl::Opaque {
        name: u_opq,
        level_params: Box::new([]),
        ty: false_c,
        val: intro_c,
        is_unsafe: true,
        all: Box::new([u_opq]),
    });
    let u_ind = b.name(&["UnsafeInd"]);
    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: u_ind,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([u_ind]),
            ctors: Box::new([]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: true,
            is_reflexive: false,
        }],
        vec![],
        vec![],
    );

    // Partial def `p_nat : Nat := Nat.zero` (kernel verifies the type and body, never unfolds)
    let p_nat = b.name(&["p_nat"]);
    b.arena.push_decl(Decl::Definition {
        name: p_nat,
        level_params: Box::new([]),
        ty: nat_c,
        val: zero_c,
        hints: ReducibilityHints::Abbrev, // even with Abbrev hint, Partial MUST NOT unfold!
        safety: DefinitionSafety::Partial,
        all: Box::new([p_nat]),
    });
    let p_nat_c = b.cnst(p_nat, &[]);

    // Safe theorem using `p_nat` by reflexivity (does not unfold `p_nat`) -> Accepted
    let ok_thm = b.name(&["p_nat_refl"]);
    let ok_ty = b.app(eq1, &[nat_c, p_nat_c, p_nat_c]);
    let ok_val = b.app(refl1, &[nat_c, p_nat_c]);
    b.arena.push_decl(Decl::Theorem {
        name: ok_thm,
        level_params: Box::new([]),
        ty: ok_ty,
        val: ok_val,
        all: Box::new([ok_thm]),
    });

    OleanFixture {
        arena: b.finish(),
        eq1,
        refl1,
        nat_c,
        zero_c,
        false_c,
        intro_c,
        p_nat_c,
        u_def,
    }
}

#[test]
fn olean_library_policy_partial_opaque_unsafe_skipped_and_trust_axioms() {
    // 1. Valid OleanLibrary fixture
    let base = build_olean_policy_fixture();
    for threads in [1usize, 4, 8] {
        let (outcome, stats) = check_arena_with_config(
            &base.arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 4096,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            },
        );
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "valid OleanLibrary arena must be Accepted on {threads} threads, got {outcome:?}"
        );
        assert_eq!(stats.trust_axioms, 3);
        assert_eq!(stats.unsafe_skipped, 4);
        assert_eq!(
            stats.safe_checked + stats.unsafe_skipped,
            base.arena.decls.len()
        );
    }

    // 2. Partial def MUST remain opaque (attempting to unfold `p_nat = Nat.zero` MUST be Rejected!)
    {
        let mut f = build_olean_policy_fixture();
        let unfold_thm = f
            .arena
            .intern_name_str(NameId::ANONYMOUS, "unfold_partial_bad");
        let ty = f.arena.intern_app(f.eq1, f.nat_c);
        let ty = f.arena.intern_app(ty, f.p_nat_c);
        let ty = f.arena.intern_app(ty, f.zero_c);
        let val = f.arena.intern_app(f.refl1, f.nat_c);
        let val = f.arena.intern_app(val, f.zero_c);
        f.arena.push_decl(Decl::Theorem {
            name: unfold_thm,
            level_params: Box::new([]),
            ty,
            val,
            all: Box::new([unfold_thm]),
        });
        for threads in [1usize, 4, 8] {
            let (outcome, _) = check_arena_with_config(
                &f.arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                    verify_cache_rate: 0,
                    session_budget_mib: 0,
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
                "unfolding Partial def must be Rejected(TYPE_MISMATCH) on {threads} threads, got {outcome:?}"
            );
        }
    }

    // 3. Partial def with ill-typed declared `ty` MUST be Rejected!
    {
        let mut f = build_olean_policy_fixture();
        let bad_p = f.arena.intern_name_str(NameId::ANONYMOUS, "bad_partial_ty");
        f.arena.push_decl(Decl::Definition {
            name: bad_p,
            level_params: Box::new([]),
            ty: f.zero_c, // Nat.zero is NOT a Sort!
            val: f.zero_c,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Partial,
            all: Box::new([bad_p]),
        });
        for threads in [1usize, 4, 8] {
            let (outcome, _) = check_arena_with_config(
                &f.arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                    verify_cache_rate: 0,
                    session_budget_mib: 0,
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Rejected(_)),
                "Partial def with non-Sort type must be Rejected on {threads} threads, got {outcome:?}"
            );
        }
    }

    // 4. Safe theorem referencing an `unsafe` def MUST be Rejected (`unsafe` stays invisible!)
    {
        let mut f = build_olean_policy_fixture();
        let u_def_c = f.arena.intern_const(f.u_def, &[]);
        let boom = f
            .arena
            .intern_name_str(NameId::ANONYMOUS, "boom_from_unsafe");
        f.arena.push_decl(Decl::Theorem {
            name: boom,
            level_params: Box::new([]),
            ty: f.false_c,
            val: u_def_c,
            all: Box::new([boom]),
        });
        for threads in [1usize, 4, 8] {
            let (outcome, _) = check_arena_with_config(
                &f.arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                    verify_cache_rate: 0,
                    session_budget_mib: 0,
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
                "safe theorem using unsafe def must be Rejected(UNKNOWN_CONST) on {threads} threads, got {outcome:?}"
            );
        }
    }

    // 5. Bad safe theorem in `OleanLibrary` mode is still Rejected!
    {
        let mut f = build_olean_policy_fixture();
        let bad_safe = f.arena.intern_name_str(NameId::ANONYMOUS, "bad_safe_thm");
        f.arena.push_decl(Decl::Theorem {
            name: bad_safe,
            level_params: Box::new([]),
            ty: f.false_c,
            val: f.intro_c,
            all: Box::new([bad_safe]),
        });
        for threads in [1usize, 4, 8] {
            let (outcome, _) = check_arena_with_config(
                &f.arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                    verify_cache_rate: 0,
                    session_budget_mib: 0,
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
                "bad safe theorem must still be Rejected in OleanLibrary on {threads} threads, got {outcome:?}"
            );
        }
    }
}

#[test]
fn topo_sort_olean_auto_param_and_inductive_avoids_artificial_cycle() {
    // Reproduces the `Init.Core` topological-sort hazard:
    // `autoParam` (a Definition depending on `Unit`) and `Unit.unit_alias` appear BEFORE `Unit`
    // in raw `.olean` SMap order, while a later inductive `TaggedAuto` actually uses `autoParam`.
    // `topo_sort_olean_arena` MUST NOT add an unconditional `Unit -> autoParam` edge (which would
    // form a cycle and stall Kahn's algorithm, leaving `Unit.unit_alias` before `Unit`).
    let mut b = Builder::new();
    let unit_n = b.name(&["Unit"]);
    let unit_ctor_n = b.name(&["Unit", "unit"]);
    let unit_rec_n = b.name(&["Unit", "rec"]);
    let auto_n = b.name(&["autoParam"]);
    let alias_n = b.name(&["Unit", "unit_alias"]);

    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);
    let type0 = b.type0();
    let unit_c = b.cnst(unit_n, &[]);
    let unit_ctor_c = b.cnst(unit_ctor_n, &[]);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);

    // 1. Place `autoParam.{u} (α : Sort u) (_ : Unit) : Sort u := α` FIRST (depends on `Unit`!)
    let auto_ty = b.pi(&[sort_u, unit_c], sort_u);
    let auto_val = b.lam(&[sort_u, unit_c], b1);
    b.arena.push_decl(Decl::Definition {
        name: auto_n,
        level_params: Box::new([u]),
        ty: auto_ty,
        val: auto_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([auto_n]),
    });

    // 2. Place `Unit.unit_alias : Unit := Unit.unit` SECOND (depends on `Unit`!)
    b.arena.push_decl(Decl::Definition {
        name: alias_n,
        level_params: Box::new([]),
        ty: unit_c,
        val: unit_ctor_c,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([alias_n]),
    });

    // 3. Place `inductive Unit : Type 0 | unit : Unit` THIRD (after both `autoParam` and `Unit.unit_alias`!)
    {
        let mot = b.pi(&[unit_c], sort_u);
        let minor_ret = b.app(b0, &[unit_ctor_c]);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[mot, minor_ret, unit_c], rec_ret);
        let rhs = b.lam(&[mot, minor_ret], b0);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: unit_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([unit_n]),
                ctors: Box::new([unit_ctor_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: unit_ctor_n,
                level_params: Box::new([]),
                ty: unit_c,
                indep_ind: unit_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: unit_rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([unit_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: unit_ctor_n,
                    nfields: 0,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
    }

    // 4. Place `TaggedAuto : Type 0 | mk : autoParam.{1} Unit Unit.unit → TaggedAuto` FOURTH
    {
        let tag_n = b.name(&["TaggedAuto"]);
        let tag_mk = b.name(&["TaggedAuto", "mk"]);
        let tag_rec = b.name(&["TaggedAuto", "rec"]);
        let l1 = b.l_succ(LevelId::ZERO);
        let auto_1 = b.cnst(auto_n, &[l1]);
        let auto_unit = b.app(auto_1, &[unit_c, unit_ctor_c]);
        let tag_c = b.cnst(tag_n, &[]);
        let tag_mk_c = b.cnst(tag_mk, &[]);

        let mk_ty = b.pi(&[auto_unit], tag_c);
        let mot = b.pi(&[tag_c], sort_u);
        let mk_b0 = b.app(tag_mk_c, &[b0]);
        let minor_ret = b.app(b1, &[mk_b0]);
        let minor = b.pi(&[unit_c], minor_ret);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[mot, minor, tag_c], rec_ret);
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(&[mot, minor, unit_c], rhs_body);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: tag_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([tag_n]),
                ctors: Box::new([tag_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: tag_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: tag_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: tag_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([tag_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: tag_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
    }

    let mut arena = b.finish();

    // Unsorted arena must fail because `autoParam` and `Unit.unit_alias` precede `Unit`.
    let pre_sort = check_arena_with_config(
        &arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::OleanLibrary,
            cache_shard_limit: 4096,
            verify_cache_rate: 0,
            session_budget_mib: 0,
        },
    )
    .0;
    assert!(
        matches!(pre_sort, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
        "unsorted arena must fail with UNKNOWN_CONST before topo_sort, got {pre_sort:?}"
    );

    fast_lean_kernel::kernel::decl::topo_sort_olean_arena(&mut arena)
        .expect("topo_sort_olean_arena must succeed");

    // Verify `Unit` now precedes both `autoParam` and `Unit.unit_alias`.
    assert!(
        arena.decl_by_name[&unit_n].0 < arena.decl_by_name[&auto_n].0,
        "Unit must precede autoParam after topo_sort"
    );
    assert!(
        arena.decl_by_name[&unit_n].0 < arena.decl_by_name[&alias_n].0,
        "Unit must precede Unit.unit_alias after topo_sort"
    );

    for threads in [1usize, 4, 8] {
        let (outcome, stats) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 4096,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            },
        );
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "topo-sorted autoParam + Unit arena must be Accepted on {threads} thread(s), got {outcome:?}"
        );
        assert_eq!(stats.unsafe_skipped, 0);
        assert_eq!(stats.safe_checked, arena.decls.len());
    }
}

#[test]
fn topo_sort_olean_truly_cyclic_arena_still_rejected() {
    // 1. Mutual cycle between two safe definitions: `cyc_a : Prop := cyc_b` and `cyc_b : Prop := cyc_a`
    {
        let mut b = Builder::new();
        let prop = b.prop();
        let a_n = b.name(&["cyc_a"]);
        let b_n = b.name(&["cyc_b"]);
        let a_c = b.cnst(a_n, &[]);
        let b_c = b.cnst(b_n, &[]);
        b.arena.push_decl(Decl::Definition {
            name: a_n,
            level_params: Box::new([]),
            ty: prop,
            val: b_c,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([a_n]),
        });
        b.arena.push_decl(Decl::Definition {
            name: b_n,
            level_params: Box::new([]),
            ty: prop,
            val: a_c,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([b_n]),
        });
        let mut arena = b.finish();
        fast_lean_kernel::kernel::decl::topo_sort_olean_arena(&mut arena)
            .expect("topo_sort_olean_arena returns Ok and leaves cycle check to kernel");

        for threads in [1usize, 4, 8] {
            let (outcome, _) = check_arena_with_config(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                    verify_cache_rate: 0,
                    session_budget_mib: 0,
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
                "truly cyclic mutual defs must be Rejected(UNKNOWN_CONST) on {threads} threads, got {outcome:?}"
            );
        }
    }

    // 2. Real cycle involving an inductive block and `autoParam`:
    //    `autoParam` references `EvilCyc`, AND `EvilCyc.mk`'s field uses `autoParam`!
    {
        let mut b = Builder::new();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let type0 = b.type0();
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let auto_n = b.name(&["autoParam"]);
        let evil_n = b.name(&["EvilCyc"]);
        let evil_mk = b.name(&["EvilCyc", "mk"]);
        let evil_rec = b.name(&["EvilCyc", "rec"]);
        let evil_c = b.cnst(evil_n, &[]);
        let evil_mk_c = b.cnst(evil_mk, &[]);

        // `autoParam` depends on `EvilCyc`
        let auto_ty = b.pi(&[sort_u, evil_c], sort_u);
        let auto_val = b.lam(&[sort_u, evil_c], b1);
        b.arena.push_decl(Decl::Definition {
            name: auto_n,
            level_params: Box::new([u]),
            ty: auto_ty,
            val: auto_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([auto_n]),
        });

        // `EvilCyc` ALSO references `autoParam` -> true cycle!
        let l1 = b.l_succ(LevelId::ZERO);
        let auto_1 = b.cnst(auto_n, &[l1]);
        let dummy_val = b.app(auto_1, &[type0, evil_c]);
        let mk_ty = b.pi(&[dummy_val], evil_c);
        let mot = b.pi(&[evil_c], sort_u);
        let mk_b0 = b.app(evil_mk_c, &[b0]);
        let minor_ret = b.app(b1, &[mk_b0]);
        let minor = b.pi(&[type0], minor_ret);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[mot, minor, evil_c], rec_ret);
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(&[mot, minor, type0], rhs_body);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: evil_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([evil_n]),
                ctors: Box::new([evil_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: evil_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: evil_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: evil_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([evil_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: evil_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let mut arena = b.finish();
        fast_lean_kernel::kernel::decl::topo_sort_olean_arena(&mut arena)
            .expect("topo_sort_olean_arena returns Ok");

        for threads in [1usize, 4, 8] {
            let (outcome, _) = check_arena_with_config(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                    verify_cache_rate: 0,
                    session_budget_mib: 0,
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
                "true inductive/autoParam cycle must be Rejected(UNKNOWN_CONST) on {threads} threads, got {outcome:?}"
            );
        }
    }

    // 3. Self-referential theorem (`loop : False := loop`) after `topo_sort_olean_arena`
    {
        let mut b = Builder::new();
        let false_n = b.add_false();
        let false_c = b.cnst(false_n, &[]);
        let loop_n = b.name(&["loop"]);
        let loop_c = b.cnst(loop_n, &[]);
        b.arena.push_decl(Decl::Theorem {
            name: loop_n,
            level_params: Box::new([]),
            ty: false_c,
            val: loop_c,
            all: Box::new([loop_n]),
        });
        let mut arena = b.finish();
        fast_lean_kernel::kernel::decl::topo_sort_olean_arena(&mut arena).unwrap();
        for threads in [1usize, 4, 8] {
            let (outcome, _) = check_arena_with_config(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    cache_shard_limit: 4096,
                    verify_cache_rate: 0,
                    session_budget_mib: 0,
                },
            );
            assert!(
                matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
                "self-referential theorem must be Rejected(UNKNOWN_CONST) on {threads} threads, got {outcome:?}"
            );
        }
    }
}

#[test]
fn strict_arena_vs_olean_library_same_arena_and_mixed_unsafe_block() {
    // 1. Same arena with `Lean.trustCompiler`, `Partial` def, and safe-marked `Inductive` +
    //    `is_unsafe: true` constructor: StrictArena rejects/declines, OleanLibrary accepts & skips.
    let mut b = Builder::new();
    let (_nat_n, nat_zero, _, _) = b.add_nat();
    let nat_c = b.cnst(_nat_n, &[]);
    let zero_c = b.cnst(nat_zero, &[]);
    let prop = b.prop();

    let tc_n = b.name(&["Lean", "trustCompiler"]);
    b.arena.push_decl(Decl::Axiom {
        name: tc_n,
        level_params: Box::new([]),
        ty: prop,
        is_unsafe: false,
    });

    let p_n = b.name(&["p_def"]);
    b.arena.push_decl(Decl::Definition {
        name: p_n,
        level_params: Box::new([]),
        ty: nat_c,
        val: zero_c,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Partial,
        all: Box::new([p_n]),
    });

    // Safe-looking InductiveInfo with an unsafe ConstructorInfo inside the same block!
    let mix_ind = b.name(&["MixUnsafeInd"]);
    let mix_ctor = b.name(&["MixUnsafeInd", "mk"]);
    let mix_ind_c = b.cnst(mix_ind, &[]);
    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: mix_ind,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([mix_ind]),
            ctors: Box::new([mix_ctor]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: mix_ctor,
            level_params: Box::new([]),
            ty: mix_ind_c,
            indep_ind: mix_ind,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: true,
        }],
        vec![],
    );

    let arena = b.finish();
    for threads in [1usize, 4, 8] {
        let (strict_out, _) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 4096,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            },
        );
        assert!(
            !matches!(strict_out, KernelOutcome::Accepted),
            "StrictArena must never Accept trustCompiler/partial/unsafe on {threads} threads, got {strict_out:?}"
        );

        let (olean_out, stats) = check_arena_with_config(
            &arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 4096,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            },
        );
        assert!(
            matches!(olean_out, KernelOutcome::Accepted),
            "OleanLibrary must Accept valid trustCompiler/partial/skipped-unsafe on {threads} threads, got {olean_out:?}"
        );
        assert_eq!(stats.trust_axioms, 1);
        assert_eq!(stats.unsafe_skipped, 2);
    }

    // 2. Safe theorem trying to reference the skipped `MixUnsafeInd` MUST be Rejected(UNKNOWN_CONST)!
    let mut b2 = Builder::new();
    let mix_ind2 = b2.name(&["MixUnsafeInd"]);
    let mix_ctor2 = b2.name(&["MixUnsafeInd", "mk"]);
    let mix_ind2_c = b2.cnst(mix_ind2, &[]);
    let mix_ctor2_c = b2.cnst(mix_ctor2, &[]);
    let prop2 = b2.prop();
    b2.arena.push_inductive_block(
        vec![InductiveInfo {
            name: mix_ind2,
            level_params: Box::new([]),
            ty: prop2,
            num_params: 0,
            num_indices: 0,
            all: Box::new([mix_ind2]),
            ctors: Box::new([mix_ctor2]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: mix_ctor2,
            level_params: Box::new([]),
            ty: mix_ind2_c,
            indep_ind: mix_ind2,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: true,
        }],
        vec![],
    );
    let leak_thm = b2.name(&["leak_mix"]);
    b2.arena.push_decl(Decl::Theorem {
        name: leak_thm,
        level_params: Box::new([]),
        ty: mix_ind2_c,
        val: mix_ctor2_c,
        all: Box::new([leak_thm]),
    });
    let leak_arena = b2.finish();
    for threads in [1usize, 4, 8] {
        let (out, _) = check_arena_with_config(
            &leak_arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 4096,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            },
        );
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
            "safe theorem referencing partially-unsafe inductive block must be Rejected(UNKNOWN_CONST) on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn wave1_p6_prop_proj_mdata_preceding_dataty_rejected_end_to_end() {
    // Black-box end-to-end test via real `EnvProjOracle` (`check_arena_parallel` across 1/4/8 threads):
    // `PropStruct : Prop | mk : MData(Nat) -> MData(Nat) -> MData(Eq.{1} Nat #0 #0) -> MData(True) -> PropStruct`
    // Field 0 is non-dep `DataTy` (`Nat`), field 1 is non-Prop `Nat` depended on by field 2 (`MData`-wrapped).
    // Projecting field 3 (or 2) MUST be Rejected!
    let mut b = Builder::new();
    let (_true_n, true_intro) = b.add_true();
    let (eq_n, eq_refl) = b.add_eq();
    let (nat_n, nat_zero, _, _) = b.add_nat();

    let true_c = b.cnst(_true_n, &[]);
    let intro_c = b.cnst(true_intro, &[]);
    let nat_c = b.cnst(nat_n, &[]);
    let zero_c = b.cnst(nat_zero, &[]);
    let l1 = b.l_succ(LevelId::ZERO);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);
    let prop = b.prop();
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);

    let ps_n = b.name(&["PropStruct"]);
    let ps_mk = b.name(&["PropStruct", "mk"]);
    let ps_rec = b.name(&["PropStruct", "rec"]);
    let ps_c = b.cnst(ps_n, &[]);
    let ps_mk_c = b.cnst(ps_mk, &[]);

    let eq_0_0 = b.app(eq1, &[nat_c, b0, b0]);
    let md_nat = b.arena.intern_mdata(nat_c);
    let md_eq = b.arena.intern_mdata(eq_0_0);
    let md_true = b.arena.intern_mdata(true_c);

    let f3 = b
        .arena
        .intern_forall(NameId::ANONYMOUS, md_true, ps_c, BinderInfo::Default);
    let f3_m = b.arena.intern_mdata(f3);
    let f2 = b
        .arena
        .intern_forall(NameId::ANONYMOUS, md_eq, f3_m, BinderInfo::Default);
    let f2_m = b.arena.intern_mdata(f2);
    let f1 = b
        .arena
        .intern_forall(NameId::ANONYMOUS, md_nat, f2_m, BinderInfo::Default);
    let f1_m = b.arena.intern_mdata(f1);
    let mk_ty = b
        .arena
        .intern_forall(NameId::ANONYMOUS, md_nat, f1_m, BinderInfo::Default);

    // `PropStruct.rec` (Prop-only elimination: motive : PropStruct -> Prop)
    let mot = b.pi(&[ps_c], prop);
    let mk_app = b.app(ps_mk_c, &[b3, b2, b1, b0]);
    let minor_ret = b.app(b4, &[mk_app]);
    let minor = b.pi(&[nat_c, nat_c, eq_0_0, true_c], minor_ret);
    let rec_ret = b.app(b2, &[b0]);
    let rec_ty = b.pi(&[mot, minor, ps_c], rec_ret);
    let rhs_body = b.app(b4, &[b3, b2, b1, b0]);
    let rhs = b.lam(&[mot, minor, nat_c, nat_c, eq_0_0, true_c], rhs_body);

    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: ps_n,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([ps_n]),
            ctors: Box::new([ps_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: ps_mk,
            level_params: Box::new([]),
            ty: mk_ty,
            indep_ind: ps_n,
            cidx: 0,
            num_params: 0,
            num_fields: 4,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: ps_rec,
            level_params: Box::new([]),
            ty: rec_ty,
            all: Box::new([ps_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: ps_mk,
                nfields: 4,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Valid `PropStructGood : Prop | mk : MData(Nat) -> MData(True) -> MData(True) -> PropStructGood`
    // (field 0 is unused `DataTy` `Nat`, fields 1 & 2 are `True` -> projecting field 2 is Accepted!)
    let psg_n = b.name(&["PropStructGood"]);
    let psg_mk = b.name(&["PropStructGood", "mk"]);
    let psg_rec = b.name(&["PropStructGood", "rec"]);
    let psg_c = b.cnst(psg_n, &[]);
    let psg_mk_c = b.cnst(psg_mk, &[]);
    let gf2 = b
        .arena
        .intern_forall(NameId::ANONYMOUS, md_true, psg_c, BinderInfo::Default);
    let gf2_m = b.arena.intern_mdata(gf2);
    let gf1 = b
        .arena
        .intern_forall(NameId::ANONYMOUS, md_true, gf2_m, BinderInfo::Default);
    let gf1_m = b.arena.intern_mdata(gf1);
    let g_mk_ty = b
        .arena
        .intern_forall(NameId::ANONYMOUS, md_nat, gf1_m, BinderInfo::Default);
    let g_mot = b.pi(&[psg_c], prop);
    let g_mk_app = b.app(psg_mk_c, &[b2, b1, b0]);
    let g_minor_ret = b.app(b3, &[g_mk_app]);
    let g_minor = b.pi(&[nat_c, true_c, true_c], g_minor_ret);
    let g_rec_ret = b.app(b2, &[b0]);
    let g_rec_ty = b.pi(&[g_mot, g_minor, psg_c], g_rec_ret);
    let g_rhs_body = b.app(b3, &[b2, b1, b0]);
    let g_rhs = b.lam(&[g_mot, g_minor, nat_c, true_c, true_c], g_rhs_body);
    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: psg_n,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([psg_n]),
            ctors: Box::new([psg_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: psg_mk,
            level_params: Box::new([]),
            ty: g_mk_ty,
            indep_ind: psg_n,
            cidx: 0,
            num_params: 0,
            num_fields: 3,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: psg_rec,
            level_params: Box::new([]),
            ty: g_rec_ty,
            all: Box::new([psg_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: psg_mk,
                nfields: 3,
                rhs: g_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    let eq_zero = b.app(refl1, &[nat_c, zero_c]);
    let ps_witness = b.app(ps_mk_c, &[zero_c, zero_c, eq_zero, intro_c]);
    let psg_witness = b.app(psg_mk_c, &[zero_c, intro_c, intro_c]);

    let good_thm = b.name(&["good_prop_proj"]);
    let good_proj = b.arena.intern_proj(psg_n, 2, psg_witness);
    b.arena.push_decl(Decl::Theorem {
        name: good_thm,
        level_params: Box::new([]),
        ty: true_c,
        val: good_proj,
        all: Box::new([good_thm]),
    });

    let good_arena = b.finish();
    for threads in [1usize, 4, 8] {
        assert!(matches!(
            check_arena_parallel(&good_arena, threads),
            KernelOutcome::Accepted
        ));
    }

    // Now project field 3 of `PropStruct` (which follows `MData`-wrapped field 2 depending on non-Prop field 1):
    // MUST be Rejected across 1, 4, 8 threads!
    let mut bad_arena = good_arena;
    let bad_thm = bad_arena.intern_name_str(NameId::ANONYMOUS, "bad_prop_proj_dep_data");
    let bad_proj = bad_arena.intern_proj(ps_n, 3, ps_witness);
    bad_arena.push_decl(Decl::Theorem {
        name: bad_thm,
        level_params: Box::new([]),
        ty: true_c,
        val: bad_proj,
        all: Box::new([bad_thm]),
    });
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(_)),
            "Prop proj depending on non-Prop field (MData-wrapped, preceded by DataTy) MUST be Rejected on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn wave1_fix_ofnat_lit_add_accept_and_bad_reject() {
    let mut b = Builder::new();
    let (eq_n, eq_refl) = b.add_eq();
    let (nat_n, _nat_zero, nat_succ, nat_rec) = b.add_nat();

    let nat_c = b.cnst(nat_n, &[]);
    let succ_c = b.cnst(nat_succ, &[]);
    let l1 = b.l_succ(LevelId::ZERO);
    let sort1 = b.sort(l1);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);

    // `OfNat.{u} (α : Type u) (n : Nat) : Type u | mk (ofNat : α) : OfNat α n`
    let ofnat_n = b.name(&["OfNat"]);
    let ofnat_mk = b.name(&["OfNat", "mk"]);
    let ofnat_rec = b.name(&["OfNat", "rec"]);
    let ofnat_ofnat = b.name(&["OfNat", "ofNat"]);
    let inst_ofnat_nat = b.name(&["instOfNatNat"]);

    let type_u = b.l_succ(lu);
    let sort_type_u = b.sort(type_u);
    let ofnat_u = b.cnst(ofnat_n, &[lu]);
    let ofnat_mk_u = b.cnst(ofnat_mk, &[lu]);

    let ofnat_ind_ty = b.pi(&[sort_type_u, nat_c], sort_type_u);
    let ofnat_b2_b1 = b.app(ofnat_u, &[b2, b1]);
    let ofnat_mk_ty = b.pi(&[sort_type_u, nat_c, b1], ofnat_b2_b1);

    let v = b.name(&["v"]);
    let lv = b.l_param(v);
    let sort_v = b.sort(lv);
    let ofnat_b1_b0 = b.app(ofnat_u, &[b1, b0]);
    let mot_ty = b.pi(&[ofnat_b1_b0], sort_v);
    let mk_b210 = b.app(ofnat_mk_u, &[b3, b2, b0]);
    let minor_ret = b.app(b1, &[mk_b210]);
    let minor_ty = b.pi(&[b2], minor_ret);
    let ofnat_b3_b2 = b.app(ofnat_u, &[b3, b2]);
    let rec_ret = b.app(b2, &[b0]);
    let rec_ty = b.pi(
        &[sort_type_u, nat_c, mot_ty, minor_ty, ofnat_b3_b2],
        rec_ret,
    );
    let rhs_body = b.app(b1, &[b0]);
    let rhs = b.lam(&[sort_type_u, nat_c, mot_ty, minor_ty, b3], rhs_body);

    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: ofnat_n,
            level_params: Box::new([u]),
            ty: ofnat_ind_ty,
            num_params: 2,
            num_indices: 0,
            all: Box::new([ofnat_n]),
            ctors: Box::new([ofnat_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: ofnat_mk,
            level_params: Box::new([u]),
            ty: ofnat_mk_ty,
            indep_ind: ofnat_n,
            cidx: 0,
            num_params: 2,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: ofnat_rec,
            level_params: Box::new([v, u]),
            ty: rec_ty,
            all: Box::new([ofnat_n]),
            num_params: 2,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: ofnat_mk,
                nfields: 1,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `OfNat.ofNat.{u} (α : Type u) (n : Nat) (self : OfNat α n) : α := Proj(OfNat, 0, self)` (`Abbrev`)
    let ofnat_proj_ty = b.pi(&[sort_type_u, nat_c, ofnat_b1_b0], b2);
    let proj_self = b.arena.intern_proj(ofnat_n, 0, b0);
    let ofnat_proj_val = b.lam(&[sort_type_u, nat_c, ofnat_b1_b0], proj_self);
    b.arena.push_decl(Decl::Definition {
        name: ofnat_ofnat,
        level_params: Box::new([u]),
        ty: ofnat_proj_ty,
        val: ofnat_proj_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([ofnat_ofnat]),
    });

    // `instOfNatNat (n : Nat) : OfNat Nat n := OfNat.mk Nat n n` (`Regular(1)`)
    let ofnat_0 = b.cnst(ofnat_n, &[LevelId::ZERO]);
    let ofnat_mk_0 = b.cnst(ofnat_mk, &[LevelId::ZERO]);
    let ofnat_nat_b0 = b.app(ofnat_0, &[nat_c, b0]);
    let inst_ty = b.pi(&[nat_c], ofnat_nat_b0);
    let inst_body = b.app(ofnat_mk_0, &[nat_c, b0, b0]);
    let inst_val = b.lam(&[nat_c], inst_body);
    b.arena.push_decl(Decl::Definition {
        name: inst_ofnat_nat,
        level_params: Box::new([]),
        ty: inst_ty,
        val: inst_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([inst_ofnat_nat]),
    });

    // Real `Nat.add (a b : Nat) : Nat := Nat.rec (fun _ => Nat) a (fun _ ih => Nat.succ ih) b`
    // (if ever unfolded on 987,654,321, it would explode — must be handled natively!)
    let nat_add = b.name(&["Nat", "add"]);
    let nat_rec_1 = b.cnst(nat_rec, &[l1]);
    let add_mot = b.lam(&[nat_c], nat_c);
    let succ_b0 = b.app(succ_c, &[b0]);
    let add_step = b.lam(&[nat_c, nat_c], succ_b0);
    let add_rec = b.app(nat_rec_1, &[add_mot, b1, add_step, b0]);
    let add_ty = b.pi(&[nat_c, nat_c], nat_c);
    let add_val = b.lam(&[nat_c, nat_c], add_rec);
    b.arena.push_decl(Decl::Definition {
        name: nat_add,
        level_params: Box::new([]),
        ty: add_ty,
        val: add_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_add]),
    });

    let ofnat_fn_0 = b.cnst(ofnat_ofnat, &[LevelId::ZERO]);
    let inst_c = b.cnst(inst_ofnat_nat, &[]);
    let mk_ofnat = |b: &mut Builder, n: u64| {
        let lit = b.arena.intern_nat_u64(n);
        let inst = b.app(inst_c, &[lit]);
        b.app(ofnat_fn_0, &[nat_c, lit, inst])
    };
    let lhs_a = mk_ofnat(&mut b, 123_456_789);
    let lhs_b = mk_ofnat(&mut b, 987_654_321);
    let rhs_ok = mk_ofnat(&mut b, 1_111_111_110);
    let rhs_bad = mk_ofnat(&mut b, 1_111_111_111);

    let add_c = b.cnst(nat_add, &[]);
    let sum_expr = b.app(add_c, &[lhs_a, lhs_b]);
    let _ = (sort1, sort_u, sort_v, b4);

    let good_thm = b.name(&["nat_lit_add_good"]);
    let good_ty = b.app(eq1, &[nat_c, sum_expr, rhs_ok]);
    let good_val = b.app(refl1, &[nat_c, rhs_ok]);
    b.arena.push_decl(Decl::Theorem {
        name: good_thm,
        level_params: Box::new([]),
        ty: good_ty,
        val: good_val,
        all: Box::new([good_thm]),
    });

    let good_arena = b.finish();
    for threads in [1usize, 4, 8] {
        let (out, _) = check_arena_with_config(
            &good_arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 4096,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            },
        );
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "OfNat literal add must be Accepted fast on {threads} threads, got {out:?}"
        );
        let (out_ol, _) = check_arena_with_config(
            &good_arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 4096,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            },
        );
        assert!(
            matches!(out_ol, KernelOutcome::Accepted),
            "OfNat literal add (OleanLibrary) must be Accepted on {threads} threads, got {out_ol:?}"
        );
    }

    // Mismatched `1111111111` MUST be Rejected (`TYPE_MISMATCH`, 0 false accepts)!
    let mut bad_arena = good_arena;
    let bad_thm = bad_arena.intern_name_str(NameId::ANONYMOUS, "nat_lit_add_bad");
    let bad_ty = bad_arena.intern_app(eq1, nat_c);
    let bad_ty = bad_arena.intern_app(bad_ty, sum_expr);
    let bad_ty = bad_arena.intern_app(bad_ty, rhs_bad);
    let bad_val = bad_arena.intern_app(refl1, nat_c);
    let bad_val = bad_arena.intern_app(bad_val, rhs_bad);
    bad_arena.push_decl(Decl::Theorem {
        name: bad_thm,
        level_params: Box::new([]),
        ty: bad_ty,
        val: bad_val,
        all: Box::new([bad_thm]),
    });
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "mismatched OfNat add (1111111111) MUST be Rejected(TYPE_MISMATCH) on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn wave1_fix_proj_lazy_struct_and_applied_struct() {
    let mut b = Builder::new();
    let (eq_n, eq_refl) = b.add_eq();
    let (nat_n, _nat_zero, nat_succ, nat_rec) = b.add_nat();

    let nat_c = b.cnst(nat_n, &[]);
    let succ_c = b.cnst(nat_succ, &[]);
    let l1 = b.l_succ(LevelId::ZERO);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let w = b.name(&["w"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let lw = b.l_param(w);
    let type_u = b.l_succ(lu);
    let type_v = b.l_succ(lv);
    let sort_type_u = b.sort(type_u);
    let sort_type_v = b.sort(type_v);
    let max_uv = b.arena.intern_level(LevelNode::Max(lu, lv));
    let type_max_uv = b.l_succ(max_uv);
    let sort_max_uv = b.sort(type_max_uv);
    let sort_w = b.sort(lw);

    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);

    // `Prod.{u, v} (α : Type u) (β : Type v) : Type (max u v) | mk (fst : α) (snd : β) : Prod α β`
    let prod_n = b.name(&["Prod"]);
    let prod_mk = b.name(&["Prod", "mk"]);
    let prod_rec = b.name(&["Prod", "rec"]);
    let prod_fst = b.name(&["Prod", "fst"]);
    let prod_uv = b.cnst(prod_n, &[lu, lv]);
    let prod_mk_uv = b.cnst(prod_mk, &[lu, lv]);

    let prod_ind_ty = b.pi(&[sort_type_u, sort_type_v], sort_max_uv);
    let prod_b3_b2 = b.app(prod_uv, &[b3, b2]);
    let prod_mk_ty = b.pi(&[sort_type_u, sort_type_v, b1, b1], prod_b3_b2);

    let prod_b1_b0 = b.app(prod_uv, &[b1, b0]);
    let mot_ty = b.pi(&[prod_b1_b0], sort_w);
    let mk_3210 = b.app(prod_mk_uv, &[b4, b3, b1, b0]);
    let minor_ret = b.app(b2, &[mk_3210]);
    let minor_ty = b.pi(&[b2, b2], minor_ret);
    let prod_b3_b2_rec = b.app(prod_uv, &[b3, b2]);
    let rec_ret = b.app(b2, &[b0]);
    let rec_ty = b.pi(
        &[sort_type_u, sort_type_v, mot_ty, minor_ty, prod_b3_b2_rec],
        rec_ret,
    );
    let rhs_body = b.app(b2, &[b1, b0]);
    let rhs = b.lam(
        &[sort_type_u, sort_type_v, mot_ty, minor_ty, b3, b3],
        rhs_body,
    );

    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: prod_n,
            level_params: Box::new([u, v]),
            ty: prod_ind_ty,
            num_params: 2,
            num_indices: 0,
            all: Box::new([prod_n]),
            ctors: Box::new([prod_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: prod_mk,
            level_params: Box::new([u, v]),
            ty: prod_mk_ty,
            indep_ind: prod_n,
            cidx: 0,
            num_params: 2,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: prod_rec,
            level_params: Box::new([w, u, v]),
            ty: rec_ty,
            all: Box::new([prod_n]),
            num_params: 2,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: prod_mk,
                nfields: 2,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `Prod.fst.{u, v} (α : Type u) (β : Type v) (self : Prod α β) : α := Proj(Prod, 0, self)`
    let fst_ty = b.pi(&[sort_type_u, sort_type_v, prod_b1_b0], b2);
    let proj_fst = b.arena.intern_proj(prod_n, 0, b0);
    let fst_val = b.lam(&[sort_type_u, sort_type_v, prod_b1_b0], proj_fst);
    b.arena.push_decl(Decl::Definition {
        name: prod_fst,
        level_params: Box::new([u, v]),
        ty: fst_ty,
        val: fst_val,
        hints: ReducibilityHints::Abbrev,
        safety: DefinitionSafety::Safe,
        all: Box::new([prod_fst]),
    });

    // Huge `Nat.rec` helper `spin (n : Nat) : Nat := Nat.rec (fun _ => Nat) 0 (fun _ ih => Nat.succ ih) n`
    let spin_n = b.name(&["spin"]);
    let nat_rec_1 = b.cnst(nat_rec, &[l1]);
    let lit0 = b.arena.intern_nat_u64(0);
    let lit5 = b.arena.intern_nat_u64(5);
    let lit10m = b.arena.intern_nat_u64(10_000_000);
    let lit10m_1 = b.arena.intern_nat_u64(10_000_001);
    let spin_mot = b.lam(&[nat_c], nat_c);
    let succ_b0 = b.app(succ_c, &[b0]);
    let spin_step = b.lam(&[nat_c, nat_c], succ_b0);
    let spin_body = b.app(nat_rec_1, &[spin_mot, lit0, spin_step, b0]);
    let nat_to_nat = b.pi(&[nat_c], nat_c);
    let spin_val = b.lam(&[nat_c], spin_body);
    b.arena.push_decl(Decl::Definition {
        name: spin_n,
        level_params: Box::new([]),
        ty: nat_to_nat,
        val: spin_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([spin_n]),
    });

    let prod_mk_00 = b.cnst(prod_mk, &[LevelId::ZERO, LevelId::ZERO]);
    let prod_00 = b.cnst(prod_n, &[LevelId::ZERO, LevelId::ZERO]);
    let prod_nat_nat = b.app(prod_00, &[nat_c, nat_c]);
    let nat_to_prod = b.pi(&[nat_c], prod_nat_nat);
    let spin_c = b.cnst(spin_n, &[]);
    let exp1 = b.app(spin_c, &[lit10m]);
    let exp2 = b.app(spin_c, &[lit10m_1]);

    // `P (x : Nat) : Prod Nat Nat := Prod.mk Nat Nat 0 (spin x)`
    // `Q (x : Nat) : Prod Nat Nat := Prod.mk Nat Nat 0 (spin (Nat.succ x))`
    let p_n = b.name(&["P"]);
    let q_n = b.name(&["Q"]);
    let spin_b0 = b.app(spin_c, &[b0]);
    let p_body = b.app(prod_mk_00, &[nat_c, nat_c, lit0, spin_b0]);
    let p_val = b.lam(&[nat_c], p_body);
    let succ_b0_2 = b.app(succ_c, &[b0]);
    let spin_sb0 = b.app(spin_c, &[succ_b0_2]);
    let q_body = b.app(prod_mk_00, &[nat_c, nat_c, lit0, spin_sb0]);
    let q_val = b.lam(&[nat_c], q_body);
    for (n, val) in [(p_n, p_val), (q_n, q_val)] {
        b.arena.push_decl(Decl::Definition {
            name: n,
            level_params: Box::new([]),
            ty: nat_to_prod,
            val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([n]),
        });
    }

    // Part 2: `FnStruct : Type 0 | mk : (Nat -> Nat) -> Nat -> FnStruct` with `Axiom gC` and `gC' := gC`.
    let fs_n = b.name(&["FnStruct"]);
    let fs_mk = b.name(&["FnStruct", "mk"]);
    let fs_rec = b.name(&["FnStruct", "rec"]);
    let fs_c = b.cnst(fs_n, &[]);
    let fs_mk_c = b.cnst(fs_mk, &[]);
    let type0 = b.type0();
    let sort_u = b.sort(lu);
    let fs_mk_ty = b.pi(&[nat_to_nat, nat_c], fs_c);
    let fs_mot = b.pi(&[fs_c], sort_u);
    let fs_mk_10 = b.app(fs_mk_c, &[b1, b0]);
    let fs_minor_ret = b.app(b2, &[fs_mk_10]);
    let fs_minor = b.pi(&[nat_to_nat, nat_c], fs_minor_ret);
    let fs_rec_ret = b.app(b2, &[b0]);
    let fs_rec_ty = b.pi(&[fs_mot, fs_minor, fs_c], fs_rec_ret);
    let fs_rhs_body = b.app(b2, &[b1, b0]);
    let fs_rhs = b.lam(&[fs_mot, fs_minor, nat_to_nat, nat_c], fs_rhs_body);
    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: fs_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([fs_n]),
            ctors: Box::new([fs_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: fs_mk,
            level_params: Box::new([]),
            ty: fs_mk_ty,
            indep_ind: fs_n,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: fs_rec,
            level_params: Box::new([u]),
            ty: fs_rec_ty,
            all: Box::new([fs_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: fs_mk,
                nfields: 2,
                rhs: fs_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    let gc_n = b.name(&["gC"]);
    let gc_p_n = b.name(&["gC_prime"]);
    let nat_to_fs = b.pi(&[nat_c], fs_c);
    b.arena.push_decl(Decl::Axiom {
        name: gc_n,
        level_params: Box::new([]),
        ty: nat_to_fs,
        is_unsafe: false,
    });
    let gc_c = b.cnst(gc_n, &[]);
    b.arena.push_decl(Decl::Definition {
        name: gc_p_n,
        level_params: Box::new([]),
        ty: nat_to_fs,
        val: gc_c,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([gc_p_n]),
    });
    let gc_p_c = b.cnst(gc_p_n, &[]);

    // Theorem 1 (`proj-lazy-struct`): `Prod.fst (P exp1) = Prod.fst (Q exp2)`
    let fst_00 = b.cnst(prod_fst, &[LevelId::ZERO, LevelId::ZERO]);
    let p_c = b.cnst(p_n, &[]);
    let q_c = b.cnst(q_n, &[]);
    let p_exp1 = b.app(p_c, &[exp1]);
    let q_exp2 = b.app(q_c, &[exp2]);
    let fst_p = b.app(fst_00, &[nat_c, nat_c, p_exp1]);
    let fst_q = b.app(fst_00, &[nat_c, nat_c, q_exp2]);
    let lazy_thm = b.name(&["proj_lazy_struct_good"]);
    let lazy_ty = b.app(eq1, &[nat_c, fst_p, fst_q]);
    let lazy_val = b.app(refl1, &[nat_c, lit0]);
    b.arena.push_decl(Decl::Theorem {
        name: lazy_thm,
        level_params: Box::new([]),
        ty: lazy_ty,
        val: lazy_val,
        all: Box::new([lazy_thm]),
    });

    // Theorem 2 (`proj-applied-struct`): `Proj(FnStruct, 0, gC exp1) 5 = Proj(FnStruct, 0, gC' exp1) 5`
    let gc_exp1 = b.app(gc_c, &[exp1]);
    let gcp_exp1 = b.app(gc_p_c, &[exp1]);
    let proj_gc = b.arena.intern_proj(fs_n, 0, gc_exp1);
    let proj_gcp = b.arena.intern_proj(fs_n, 0, gcp_exp1);
    let app_gc = b.app(proj_gc, &[lit5]);
    let app_gcp = b.app(proj_gcp, &[lit5]);
    let applied_thm = b.name(&["proj_applied_struct_good"]);
    let applied_ty = b.app(eq1, &[nat_c, app_gc, app_gcp]);
    let applied_val = b.app(refl1, &[nat_c, app_gc]);
    b.arena.push_decl(Decl::Theorem {
        name: applied_thm,
        level_params: Box::new([]),
        ty: applied_ty,
        val: applied_val,
        all: Box::new([applied_thm]),
    });

    let good_arena = b.finish();
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&good_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "proj-lazy-struct and proj-applied-struct must pass fast on {threads} threads, got {out:?}"
        );
    }

    // Negative check: `Proj(FnStruct, 0, gC 5) 5 = Proj(FnStruct, 0, gC' 6) 5` MUST be Rejected!
    let mut bad_arena = good_arena;
    let lit6 = bad_arena.intern_nat_u64(6);
    let gc_5 = bad_arena.intern_app(gc_c, lit5);
    let gcp_6 = bad_arena.intern_app(gc_p_c, lit6);
    let proj_gc_5 = bad_arena.intern_proj(fs_n, 0, gc_5);
    let proj_gcp_6 = bad_arena.intern_proj(fs_n, 0, gcp_6);
    let app_gc_5 = bad_arena.intern_app(proj_gc_5, lit5);
    let app_gcp_6 = bad_arena.intern_app(proj_gcp_6, lit5);
    let bad_thm = bad_arena.intern_name_str(NameId::ANONYMOUS, "proj_applied_struct_bad");
    let bad_ty = bad_arena.intern_app(eq1, nat_c);
    let bad_ty = bad_arena.intern_app(bad_ty, app_gc_5);
    let bad_ty = bad_arena.intern_app(bad_ty, app_gcp_6);
    let bad_val = bad_arena.intern_app(refl1, nat_c);
    let bad_val = bad_arena.intern_app(bad_val, app_gc_5);
    bad_arena.push_decl(Decl::Theorem {
        name: bad_thm,
        level_params: Box::new([]),
        ty: bad_ty,
        val: bad_val,
        all: Box::new([bad_thm]),
    });
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "unequal proj-applied-struct MUST be Rejected on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn wave1_fix_let_fold_hadd_vs_nat_add_without_brecon_explosion() {
    let mut b = Builder::new();
    let (eq_n, eq_refl) = b.add_eq();
    let (nat_n, _nat_zero, nat_succ, nat_rec) = b.add_nat();

    let nat_c = b.cnst(nat_n, &[]);
    let succ_c = b.cnst(nat_succ, &[]);
    let l1 = b.l_succ(LevelId::ZERO);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let w = b.name(&["w"]);
    let x_name = b.name(&["x"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let lw = b.l_param(w);
    let type_u = b.l_succ(lu);
    let type_v = b.l_succ(lv);
    let type_w = b.l_succ(lw);
    let sort_type_u = b.sort(type_u);
    let sort_type_v = b.sort(type_v);
    let sort_type_w = b.sort(type_w);
    let sort_u = b.sort(lu);
    let sort_v = b.sort(lv);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);

    // 1. `OfNat` + `OfNat.ofNat` (`Abbrev`) + `instOfNatNat` (`Regular(1)`)
    let ofnat_n = b.name(&["OfNat"]);
    let ofnat_mk = b.name(&["OfNat", "mk"]);
    let ofnat_rec = b.name(&["OfNat", "rec"]);
    let ofnat_ofnat = b.name(&["OfNat", "ofNat"]);
    let inst_ofnat_nat = b.name(&["instOfNatNat"]);
    {
        let ofnat_u = b.cnst(ofnat_n, &[lu]);
        let ofnat_mk_u = b.cnst(ofnat_mk, &[lu]);
        let ind_ty = b.pi(&[sort_type_u, nat_c], sort_type_u);
        let ofnat_b2_b1 = b.app(ofnat_u, &[b2, b1]);
        let mk_ty = b.pi(&[sort_type_u, nat_c, b1], ofnat_b2_b1);
        let ofnat_b1_b0 = b.app(ofnat_u, &[b1, b0]);
        let mot_ty = b.pi(&[ofnat_b1_b0], sort_v);
        let mk_b210 = b.app(ofnat_mk_u, &[b3, b2, b0]);
        let minor_ret = b.app(b1, &[mk_b210]);
        let minor_ty = b.pi(&[b2], minor_ret);
        let ofnat_b3_b2 = b.app(ofnat_u, &[b3, b2]);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(
            &[sort_type_u, nat_c, mot_ty, minor_ty, ofnat_b3_b2],
            rec_ret,
        );
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(&[sort_type_u, nat_c, mot_ty, minor_ty, b3], rhs_body);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: ofnat_n,
                level_params: Box::new([u]),
                ty: ind_ty,
                num_params: 2,
                num_indices: 0,
                all: Box::new([ofnat_n]),
                ctors: Box::new([ofnat_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ofnat_mk,
                level_params: Box::new([u]),
                ty: mk_ty,
                indep_ind: ofnat_n,
                cidx: 0,
                num_params: 2,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: ofnat_rec,
                level_params: Box::new([v, u]),
                ty: rec_ty,
                all: Box::new([ofnat_n]),
                num_params: 2,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: ofnat_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let ofnat_proj_ty = b.pi(&[sort_type_u, nat_c, ofnat_b1_b0], b2);
        let proj_self = b.arena.intern_proj(ofnat_n, 0, b0);
        let ofnat_proj_val = b.lam(&[sort_type_u, nat_c, ofnat_b1_b0], proj_self);
        b.arena.push_decl(Decl::Definition {
            name: ofnat_ofnat,
            level_params: Box::new([u]),
            ty: ofnat_proj_ty,
            val: ofnat_proj_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([ofnat_ofnat]),
        });
        let ofnat_0 = b.cnst(ofnat_n, &[LevelId::ZERO]);
        let ofnat_mk_0 = b.cnst(ofnat_mk, &[LevelId::ZERO]);
        let ofnat_nat_b0 = b.app(ofnat_0, &[nat_c, b0]);
        let inst_ty = b.pi(&[nat_c], ofnat_nat_b0);
        let inst_body = b.app(ofnat_mk_0, &[nat_c, b0, b0]);
        let inst_val = b.lam(&[nat_c], inst_body);
        b.arena.push_decl(Decl::Definition {
            name: inst_ofnat_nat,
            level_params: Box::new([]),
            ty: inst_ty,
            val: inst_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([inst_ofnat_nat]),
        });
    }

    // 2. `Add.{u} (α : Type u) : Type u | mk (add : α -> α -> α) : Add α` + `Add.add` (`Abbrev`)
    let add_cls = b.name(&["Add"]);
    let add_mk = b.name(&["Add", "mk"]);
    let add_rec = b.name(&["Add", "rec"]);
    let add_add = b.name(&["Add", "add"]);
    {
        let add_u = b.cnst(add_cls, &[lu]);
        let add_mk_u = b.cnst(add_mk, &[lu]);
        let ind_ty = b.pi(&[sort_type_u], sort_type_u);
        let fn_aa = b.pi(&[b0, b1], b2);
        let add_b1 = b.app(add_u, &[b1]);
        let mk_ty = b.pi(&[sort_type_u, fn_aa], add_b1);
        let add_b0 = b.app(add_u, &[b0]);
        let mot_ty = b.pi(&[add_b0], sort_v);
        let mk_b20 = b.app(add_mk_u, &[b2, b0]);
        let minor_ret = b.app(b1, &[mk_b20]);
        let fn_aa_at1 = b.pi(&[b1, b2], b3);
        let minor_ty = b.pi(&[fn_aa_at1], minor_ret);
        let add_b2 = b.app(add_u, &[b2]);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[sort_type_u, mot_ty, minor_ty, add_b2], rec_ret);
        let fn_aa_at2 = b.pi(&[b2, b3], b4);
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(&[sort_type_u, mot_ty, minor_ty, fn_aa_at2], rhs_body);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: add_cls,
                level_params: Box::new([u]),
                ty: ind_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([add_cls]),
                ctors: Box::new([add_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: add_mk,
                level_params: Box::new([u]),
                ty: mk_ty,
                indep_ind: add_cls,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: add_rec,
                level_params: Box::new([v, u]),
                ty: rec_ty,
                all: Box::new([add_cls]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: add_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let proj_ty = b.pi(&[sort_type_u, add_b0], fn_aa_at1);
        let proj_self = b.arena.intern_proj(add_cls, 0, b0);
        let proj_val = b.lam(&[sort_type_u, add_b0], proj_self);
        b.arena.push_decl(Decl::Definition {
            name: add_add,
            level_params: Box::new([u]),
            ty: proj_ty,
            val: proj_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([add_add]),
        });
    }

    // 3. `HAdd.{u, v, w} (α : Type u) (β : Type v) (γ : Type w) : Type (max u v w) | mk (hAdd : α -> β -> γ) : HAdd α β γ`
    //    + `HAdd.hAdd` (`Abbrev`)
    let hadd_cls = b.name(&["HAdd"]);
    let hadd_mk = b.name(&["HAdd", "mk"]);
    let hadd_rec = b.name(&["HAdd", "rec"]);
    let hadd_hadd = b.name(&["HAdd", "hAdd"]);
    {
        let hadd_uvw = b.cnst(hadd_cls, &[lu, lv, lw]);
        let hadd_mk_uvw = b.cnst(hadd_mk, &[lu, lv, lw]);
        let max_vw = b.arena.intern_level(LevelNode::Max(lv, lw));
        let max_uvw = b.arena.intern_level(LevelNode::Max(lu, max_vw));
        let type_max_uvw = b.l_succ(max_uvw);
        let sort_max_uvw = b.sort(type_max_uvw);
        let z = b.name(&["z"]);
        let lz = b.l_param(z);
        let sort_z = b.sort(lz);

        let ind_ty = b.pi(&[sort_type_u, sort_type_v, sort_type_w], sort_max_uvw);
        let fn_abc = b.pi(&[b2, b2], b2); // under [α=#2, β=#1, γ=#0] -> α=#2, β=#2, γ=#2!
        let hadd_321 = b.app(hadd_uvw, &[b3, b2, b1]);
        let mk_ty = b.pi(&[sort_type_u, sort_type_v, sort_type_w, fn_abc], hadd_321);

        let hadd_210 = b.app(hadd_uvw, &[b2, b1, b0]);
        let mot_ty = b.pi(&[hadd_210], sort_z);
        let mk_4320 = b.app(hadd_mk_uvw, &[b4, b3, b2, b0]);
        let minor_ret = b.app(b1, &[mk_4320]);
        let fn_abc_at3 = b.pi(&[b3, b3], b3);
        let minor_ty = b.pi(&[fn_abc_at3], minor_ret);
        let hadd_432 = b.app(hadd_uvw, &[b4, b3, b2]);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(
            &[
                sort_type_u,
                sort_type_v,
                sort_type_w,
                mot_ty,
                minor_ty,
                hadd_432,
            ],
            rec_ret,
        );
        let fn_abc_at4 = b.pi(&[b4, b4], b4);
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(
            &[
                sort_type_u,
                sort_type_v,
                sort_type_w,
                mot_ty,
                minor_ty,
                fn_abc_at4,
            ],
            rhs_body,
        );
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: hadd_cls,
                level_params: Box::new([u, v, w]),
                ty: ind_ty,
                num_params: 3,
                num_indices: 0,
                all: Box::new([hadd_cls]),
                ctors: Box::new([hadd_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: hadd_mk,
                level_params: Box::new([u, v, w]),
                ty: mk_ty,
                indep_ind: hadd_cls,
                cidx: 0,
                num_params: 3,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: hadd_rec,
                level_params: Box::new([z, u, v, w]),
                ty: rec_ty,
                all: Box::new([hadd_cls]),
                num_params: 3,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: hadd_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let proj_ty = b.pi(
            &[sort_type_u, sort_type_v, sort_type_w, hadd_210],
            fn_abc_at3,
        );
        let proj_self = b.arena.intern_proj(hadd_cls, 0, b0);
        let proj_val = b.lam(
            &[sort_type_u, sort_type_v, sort_type_w, hadd_210],
            proj_self,
        );
        b.arena.push_decl(Decl::Definition {
            name: hadd_hadd,
            level_params: Box::new([u, v, w]),
            ty: proj_ty,
            val: proj_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([hadd_hadd]),
        });
    }

    // 4. `Nat.add` with real `Nat.rec` body, `instAddNat`, `instHAdd`, and `expensiveNat` (`Regular(0)`).
    let nat_add = b.name(&["Nat", "add"]);
    let nat_rec_1 = b.cnst(nat_rec, &[l1]);
    let add_mot = b.lam(&[nat_c], nat_c);
    let succ_b0 = b.app(succ_c, &[b0]);
    let add_step = b.lam(&[nat_c, nat_c], succ_b0);
    let add_rec = b.app(nat_rec_1, &[add_mot, b1, add_step, b0]);
    let add_ty = b.pi(&[nat_c, nat_c], nat_c);
    let add_val = b.lam(&[nat_c, nat_c], add_rec);
    b.arena.push_decl(Decl::Definition {
        name: nat_add,
        level_params: Box::new([]),
        ty: add_ty,
        val: add_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_add]),
    });

    let inst_add_nat = b.name(&["instAddNat"]);
    let add_cls_0 = b.cnst(add_cls, &[LevelId::ZERO]);
    let add_mk_0 = b.cnst(add_mk, &[LevelId::ZERO]);
    let nat_add_c = b.cnst(nat_add, &[]);
    let inst_add_ty = b.app(add_cls_0, &[nat_c]);
    let inst_add_val = b.app(add_mk_0, &[nat_c, nat_add_c]);
    b.arena.push_decl(Decl::Definition {
        name: inst_add_nat,
        level_params: Box::new([]),
        ty: inst_add_ty,
        val: inst_add_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([inst_add_nat]),
    });

    let inst_hadd = b.name(&["instHAdd"]);
    let add_u_c = b.cnst(add_cls, &[lu]);
    let add_add_u = b.cnst(add_add, &[lu]);
    let hadd_uuu = b.cnst(hadd_cls, &[lu, lu, lu]);
    let hadd_mk_uuu = b.cnst(hadd_mk, &[lu, lu, lu]);
    let add_u_b0 = b.app(add_u_c, &[b0]);
    let hadd_u_b1 = b.app(hadd_uuu, &[b1, b1, b1]);
    let inst_hadd_ty = b.pi(&[sort_type_u, add_u_b0], hadd_u_b1);
    let add_call = b.app(add_add_u, &[b3, b2, b1, b0]);
    let hadd_fn = b.lam(&[b1, b2], add_call);
    let inst_hadd_body = b.app(hadd_mk_uuu, &[b1, b1, b1, hadd_fn]);
    let inst_hadd_val = b.lam(&[sort_type_u, add_u_b0], inst_hadd_body);
    b.arena.push_decl(Decl::Definition {
        name: inst_hadd,
        level_params: Box::new([u]),
        ty: inst_hadd_ty,
        val: inst_hadd_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([inst_hadd]),
    });

    // `expensiveNat : Nat := Nat.rec (fun _ => Nat) 0 (fun _ ih => Nat.succ ih) 10_000_000`
    let exp_nat_n = b.name(&["expensiveNat"]);
    let lit0 = b.arena.intern_nat_u64(0);
    let lit1 = b.arena.intern_nat_u64(1);
    let lit10m = b.arena.intern_nat_u64(10_000_000);
    let exp_val = b.app(nat_rec_1, &[add_mot, lit0, add_step, lit10m]);
    b.arena.push_decl(Decl::Definition {
        name: exp_nat_n,
        level_params: Box::new([]),
        ty: nat_c,
        val: exp_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([exp_nat_n]),
    });

    // 5. `let x := expensiveNat in Eq Nat (HAdd.hAdd Nat Nat Nat (instHAdd Nat instAddNat) x (OfNat.ofNat Nat 0 (instOfNatNat 0))) (Nat.add x (OfNat.ofNat Nat 0 (instOfNatNat 0)))`
    let ofnat_fn_0 = b.cnst(ofnat_ofnat, &[LevelId::ZERO]);
    let inst_ofnat_c = b.cnst(inst_ofnat_nat, &[]);
    let inst0 = b.app(inst_ofnat_c, &[lit0]);
    let ofnat_0 = b.app(ofnat_fn_0, &[nat_c, lit0, inst0]);
    let inst1 = b.app(inst_ofnat_c, &[lit1]);
    let ofnat_1 = b.app(ofnat_fn_0, &[nat_c, lit1, inst1]);

    let hadd_fn_0 = b.cnst(hadd_hadd, &[LevelId::ZERO, LevelId::ZERO, LevelId::ZERO]);
    let inst_hadd_0 = b.cnst(inst_hadd, &[LevelId::ZERO]);
    let inst_add_c = b.cnst(inst_add_nat, &[]);
    let inst_hadd_nat = b.app(inst_hadd_0, &[nat_c, inst_add_c]);
    let lhs_in = b.app(
        hadd_fn_0,
        &[nat_c, nat_c, nat_c, inst_hadd_nat, b0, ofnat_0],
    );
    let rhs_in = b.app(nat_add_c, &[b0, ofnat_0]);
    let rhs_bad_in = b.app(nat_add_c, &[b0, ofnat_1]);

    let exp_nat_c = b.cnst(exp_nat_n, &[]);
    let eq_in = b.app(eq1, &[nat_c, lhs_in, rhs_in]);
    let refl_in = b.app(refl1, &[nat_c, rhs_in]);
    let let_ty = b.arena.intern_let(x_name, nat_c, exp_nat_c, eq_in, false);
    let let_val = b.arena.intern_let(x_name, nat_c, exp_nat_c, refl_in, false);

    let thm_n = b.name(&["let_fold_good"]);
    b.arena.push_decl(Decl::Theorem {
        name: thm_n,
        level_params: Box::new([]),
        ty: let_ty,
        val: let_val,
        all: Box::new([thm_n]),
    });

    let _ = (sort_u, sort_v);
    let good_arena = b.finish();
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&good_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "let-fold HAdd vs Nat.add MUST be Accepted fast on {threads} threads, got {out:?}"
        );
    }

    // Negative check: `let x := 10 in HAdd ... x 0 =?= Nat.add x 1` MUST be Rejected!
    let mut bad_arena = good_arena;
    let lit10 = bad_arena.intern_nat_u64(10);
    let eq_bad_in = bad_arena.intern_app(eq1, nat_c);
    let eq_bad_in = bad_arena.intern_app(eq_bad_in, lhs_in);
    let eq_bad_in = bad_arena.intern_app(eq_bad_in, rhs_bad_in);
    let refl_bad_in = bad_arena.intern_app(refl1, nat_c);
    let refl_bad_in = bad_arena.intern_app(refl_bad_in, rhs_bad_in);
    let bad_let_ty = bad_arena.intern_let(x_name, nat_c, lit10, eq_bad_in, false);
    let bad_let_val = bad_arena.intern_let(x_name, nat_c, lit10, refl_bad_in, false);
    let bad_thm = bad_arena.intern_name_str(NameId::ANONYMOUS, "let_fold_bad");
    bad_arena.push_decl(Decl::Theorem {
        name: bad_thm,
        level_params: Box::new([]),
        ty: bad_let_ty,
        val: bad_let_val,
        all: Box::new([bad_thm]),
    });
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "mismatched let-fold HAdd x 0 vs Nat.add x 1 MUST be Rejected on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn issue158_pending_spine_sub_and_partial_nat_memo() {
    fn build_base_sub_arena(variant: u8) -> GlobalArena {
        let mut b = Builder::new();
        let (eq_n, eq_refl) = b.add_eq();
        let (nat_n, _nat_zero, nat_succ, nat_rec) = b.add_nat();

        let nat_c = b.cnst(nat_n, &[]);
        let succ_c = b.cnst(nat_succ, &[]);
        let l1 = b.l_succ(LevelId::ZERO);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);

        let u = b.name(&["u"]);
        let v = b.name(&["v"]);
        let lu = b.l_param(u);
        let lv = b.l_param(v);
        let type_u = b.l_succ(lu);
        let sort_type_u = b.sort(type_u);
        let sort_v = b.sort(lv);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        // 1. `Sub.{u} (α : Type u) : Type u | mk (sub : α -> α -> α) : Sub α` + `Sub.sub` (`Abbrev`)
        let sub_cls = b.name(&["Sub"]);
        let sub_mk = b.name(&["Sub", "mk"]);
        let sub_rec = b.name(&["Sub", "rec"]);
        let sub_sub = b.name(&["Sub", "sub"]);
        {
            let sub_u = b.cnst(sub_cls, &[lu]);
            let sub_mk_u = b.cnst(sub_mk, &[lu]);
            let ind_ty = b.pi(&[sort_type_u], sort_type_u);
            let fn_aa = b.pi(&[b0, b1], b2);
            let sub_b1 = b.app(sub_u, &[b1]);
            let mk_ty = b.pi(&[sort_type_u, fn_aa], sub_b1);
            let sub_b0 = b.app(sub_u, &[b0]);
            let mot_ty = b.pi(&[sub_b0], sort_v);
            let mk_b20 = b.app(sub_mk_u, &[b2, b0]);
            let minor_ret = b.app(b1, &[mk_b20]);
            let fn_aa_at1 = b.pi(&[b1, b2], b3);
            let minor_ty = b.pi(&[fn_aa_at1], minor_ret);
            let sub_b2 = b.app(sub_u, &[b2]);
            let rec_ret = b.app(b2, &[b0]);
            let rec_ty = b.pi(&[sort_type_u, mot_ty, minor_ty, sub_b2], rec_ret);
            let fn_aa_at2 = b.pi(&[b2, b3], b4);
            let rhs_body = b.app(b1, &[b0]);
            let rhs = b.lam(&[sort_type_u, mot_ty, minor_ty, fn_aa_at2], rhs_body);
            b.arena.push_inductive_block(
                vec![InductiveInfo {
                    name: sub_cls,
                    level_params: Box::new([u]),
                    ty: ind_ty,
                    num_params: 1,
                    num_indices: 0,
                    all: Box::new([sub_cls]),
                    ctors: Box::new([sub_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: sub_mk,
                    level_params: Box::new([u]),
                    ty: mk_ty,
                    indep_ind: sub_cls,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 1,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: sub_rec,
                    level_params: Box::new([v, u]),
                    ty: rec_ty,
                    all: Box::new([sub_cls]),
                    num_params: 1,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::new([RecursorRule {
                        ctor: sub_mk,
                        nfields: 1,
                        rhs,
                    }]),
                    k: false,
                    is_unsafe: false,
                }],
            );
            let proj_ty = b.pi(&[sort_type_u, sub_b0], fn_aa_at1);
            let proj_self = b.arena.intern_proj(sub_cls, 0, b0);
            let proj_val = b.lam(&[sort_type_u, sub_b0], proj_self);
            b.arena.push_decl(Decl::Definition {
                name: sub_sub,
                level_params: Box::new([u]),
                ty: proj_ty,
                val: proj_val,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([sub_sub]),
            });
        }

        // 2. `Nat.add`, `Nat.pred`, and `Nat.sub` with real Peano `Nat.rec` fallback body + `instSubNat`.
        let nat_rec_1 = b.cnst(nat_rec, &[l1]);
        let nat_mot = b.lam(&[nat_c], nat_c);
        let lit0 = b.arena.intern_nat_u64(0);
        let lit32 = b.arena.intern_nat_u64(32);
        let lit1500 = b.arena.intern_nat_u64(1500);
        let lit_big = b.arena.intern_nat_u64(4_294_967_264);
        let lit_big_m1 = b.arena.intern_nat_u64(4_294_967_263);
        let lit_2p32 = b.arena.intern_nat_u64(4_294_967_296);

        let nat_add = b.name(&["Nat", "add"]);
        let succ_b0 = b.app(succ_c, &[b0]);
        let add_step = b.lam(&[nat_c, nat_c], succ_b0);
        let add_rec = b.app(nat_rec_1, &[nat_mot, b1, add_step, b0]);
        let fn_nat2 = b.pi(&[nat_c, nat_c], nat_c);
        let add_val = b.lam(&[nat_c, nat_c], add_rec);
        b.arena.push_decl(Decl::Definition {
            name: nat_add,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: add_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_add]),
        });
        let nat_add_c = b.cnst(nat_add, &[]);

        let nat_pred = b.name(&["Nat", "pred"]);
        let pred_step = b.lam(&[nat_c, nat_c], b1);
        let pred_rec = b.app(nat_rec_1, &[nat_mot, lit0, pred_step, b0]);
        let pred_ty = b.pi(&[nat_c], nat_c);
        let pred_val = b.lam(&[nat_c], pred_rec);
        b.arena.push_decl(Decl::Definition {
            name: nat_pred,
            level_params: Box::new([]),
            ty: pred_ty,
            val: pred_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_pred]),
        });
        let nat_pred_c = b.cnst(nat_pred, &[]);

        let nat_sub = b.name(&["Nat", "sub"]);
        let pred_ih = b.app(nat_pred_c, &[b0]);
        let sub_step = b.lam(&[nat_c, nat_c], pred_ih);
        let sub_rec = b.app(nat_rec_1, &[nat_mot, b1, sub_step, b0]);
        let sub_val = b.lam(&[nat_c, nat_c], sub_rec);
        b.arena.push_decl(Decl::Definition {
            name: nat_sub,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: sub_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_sub]),
        });
        let nat_sub_c = b.cnst(nat_sub, &[]);

        let inst_sub_nat = b.name(&["instSubNat"]);
        let sub_cls_0 = b.cnst(sub_cls, &[LevelId::ZERO]);
        let sub_mk_0 = b.cnst(sub_mk, &[LevelId::ZERO]);
        let inst_sub_ty = b.app(sub_cls_0, &[nat_c]);
        let inst_sub_val = b.app(sub_mk_0, &[nat_c, nat_sub_c]);
        b.arena.push_decl(Decl::Definition {
            name: inst_sub_nat,
            level_params: Box::new([]),
            ty: inst_sub_ty,
            val: inst_sub_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([inst_sub_nat]),
        });

        let sub_fn_0 = b.cnst(sub_sub, &[LevelId::ZERO]);
        let inst_sub_c = b.cnst(inst_sub_nat, &[]);
        let proj_sub_nat = b.app(sub_fn_0, &[nat_c, inst_sub_c]);
        let app_b0_x_big = b.app(b0, &[b1, lit_big]);
        let caller_lam = b.lam(&[fn_nat2], app_b0_x_big);
        let lhs_sym = b.app(caller_lam, &[proj_sub_nat]);

        let sub_name = b.name(&["subFn"]);
        let partial_name = b.name(&["subPartial"]);
        let fn_nat1 = b.pi(&[nat_c], nat_c);
        let app_partial = b.app(b0, &[lit32]);
        let partial_rhs = b.app(b0, &[lit_2p32]);

        match variant {
            0 => {
                // Good 1: thunked `Sub.sub Nat instSubNat` with pending spine
                let rhs_sym = b.app(nat_sub_c, &[b0, lit_big]);
                let sym_thm = b.name(&["pending_spine_sub_sym_good"]);
                let sym_eq = b.app(eq1, &[nat_c, lhs_sym, rhs_sym]);
                let sym_refl = b.app(refl1, &[nat_c, rhs_sym]);
                let sym_ty = b.pi(&[nat_c], sym_eq);
                let sym_val = b.lam(&[nat_c], sym_refl);
                b.arena.push_decl(Decl::Theorem {
                    name: sym_thm,
                    level_params: Box::new([]),
                    ty: sym_ty,
                    val: sym_val,
                    all: Box::new([sym_thm]),
                });

                // Good 2: partially-applied `let` thunk + `Sub.sub` thunk
                let let_eq = b.app(eq1, &[nat_c, app_partial, lit_big]);
                let let_refl = b.app(refl1, &[nat_c, lit_big]);
                let inner_let_ty =
                    b.arena
                        .intern_let(partial_name, fn_nat1, partial_rhs, let_eq, false);
                let inner_let_val =
                    b.arena
                        .intern_let(partial_name, fn_nat1, partial_rhs, let_refl, false);
                let outer_let_ty =
                    b.arena
                        .intern_let(sub_name, fn_nat2, proj_sub_nat, inner_let_ty, false);
                let outer_let_val =
                    b.arena
                        .intern_let(sub_name, fn_nat2, proj_sub_nat, inner_let_val, false);
                let closed_thm = b.name(&["pending_spine_sub_closed_good"]);
                b.arena.push_decl(Decl::Theorem {
                    name: closed_thm,
                    level_params: Box::new([]),
                    ty: outer_let_ty,
                    val: outer_let_val,
                    all: Box::new([closed_thm]),
                });

                // Good 3: 1500-deep `Nat.succ` let-chain vs `Nat.add x 1500` (linear `ReturnVal`)
                let x_var = b.bvar(1500);
                let add_x_1500 = b.app(nat_add_c, &[x_var, lit1500]);
                let mut f_eq_inner = b.app(eq1, &[nat_c, b0, add_x_1500]);
                let mut f_refl_inner = b.app(refl1, &[nat_c, b0]);
                for i in (0..1500u32).rev() {
                    let cname = b.name(&[&format!("s{i}")]);
                    let step_val = b.app(succ_c, &[b0]);
                    f_eq_inner = b
                        .arena
                        .intern_let(cname, nat_c, step_val, f_eq_inner, false);
                    f_refl_inner = b
                        .arena
                        .intern_let(cname, nat_c, step_val, f_refl_inner, false);
                }
                let chain_thm = b.name(&["nat_succ_let_chain_good"]);
                let chain_ty = b.pi(&[nat_c], f_eq_inner);
                let chain_val = b.lam(&[nat_c], f_refl_inner);
                b.arena.push_decl(Decl::Theorem {
                    name: chain_thm,
                    level_params: Box::new([]),
                    ty: chain_ty,
                    val: chain_val,
                    all: Box::new([chain_thm]),
                });
            }
            1 => {
                // Bad 1: `(fun f => f x 5) (Sub.sub Nat instSubNat) = Nat.sub x 4` (mismatch unfolds safely and rejects)
                let lit4 = b.arena.intern_nat_u64(4);
                let lit5 = b.arena.intern_nat_u64(5);
                let app_b0_x_5 = b.app(b0, &[b1, lit5]);
                let lam_5 = b.lam(&[fn_nat2], app_b0_x_5);
                let lhs_bad1 = b.app(lam_5, &[proj_sub_nat]);
                let rhs_bad = b.app(nat_sub_c, &[b0, lit4]);
                let bad_thm1 = b.name(&["pending_spine_sub_sym_bad"]);
                let bad_eq1 = b.app(eq1, &[nat_c, lhs_bad1, rhs_bad]);
                let bad_refl1 = b.app(refl1, &[nat_c, rhs_bad]);
                let bad_ty1 = b.pi(&[nat_c], bad_eq1);
                let bad_val1 = b.lam(&[nat_c], bad_refl1);
                b.arena.push_decl(Decl::Theorem {
                    name: bad_thm1,
                    level_params: Box::new([]),
                    ty: bad_ty1,
                    val: bad_val1,
                    all: Box::new([bad_thm1]),
                });
            }
            _ => {
                // Bad 2: `(4_294_967_296 - 32) = 4_294_967_263`
                let let_eq = b.app(eq1, &[nat_c, app_partial, lit_big_m1]);
                let let_refl = b.app(refl1, &[nat_c, lit_big_m1]);
                let inner_bad_ty =
                    b.arena
                        .intern_let(partial_name, fn_nat1, partial_rhs, let_eq, false);
                let inner_bad_val =
                    b.arena
                        .intern_let(partial_name, fn_nat1, partial_rhs, let_refl, false);
                let outer_bad_ty =
                    b.arena
                        .intern_let(sub_name, fn_nat2, proj_sub_nat, inner_bad_ty, false);
                let outer_bad_val =
                    b.arena
                        .intern_let(sub_name, fn_nat2, proj_sub_nat, inner_bad_val, false);
                let bad_thm2 = b.name(&["pending_spine_sub_closed_bad"]);
                b.arena.push_decl(Decl::Theorem {
                    name: bad_thm2,
                    level_params: Box::new([]),
                    ty: outer_bad_ty,
                    val: outer_bad_val,
                    all: Box::new([bad_thm2]),
                });
            }
        }
        b.finish()
    }

    let good_arena = build_base_sub_arena(0);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&good_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "pending-spine Nat.sub + Nat.succ chain MUST pass quickly on {threads} threads, got {out:?}"
        );
    }

    let bad_arena1 = build_base_sub_arena(1);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena1, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "mismatched thunked Nat.sub x 5 vs 4 MUST be Rejected on {threads} threads, got {out:?}"
        );
    }

    let bad_arena2 = build_base_sub_arena(2);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena2, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "wrong closed subtraction 4294967296 - 32 = 4294967263 MUST be Rejected on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn issue158_ground_nat_div_before_unfold_and_regular_arg_shortcut() {
    fn build_div_arena(variant: u8) -> GlobalArena {
        let mut b = Builder::new();
        let (true_n, true_intro) = b.add_true();
        let (eq_n, eq_refl) = b.add_eq();
        let (nat_n, _nat_zero, nat_succ, nat_rec) = b.add_nat();

        let true_c = b.cnst(true_n, &[]);
        let true_intro_c = b.cnst(true_intro, &[]);
        let nat_c = b.cnst(nat_n, &[]);
        let succ_c = b.cnst(nat_succ, &[]);
        let l1 = b.l_succ(LevelId::ZERO);
        let nat_rec_1 = b.cnst(nat_rec, &[l1]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);
        let type0 = b.type0();

        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        // Proof theorem inside struct field (exercises `Decl::Theorem` handling in `is_pure_nat_lit_expr`).
        let trivial_proof = b.name(&["trivialProof"]);
        b.arena.push_decl(Decl::Theorem {
            name: trivial_proof,
            level_params: Box::new([]),
            ty: true_c,
            val: true_intro_c,
            all: Box::new([trivial_proof]),
        });
        let trivial_proof_c = b.cnst(trivial_proof, &[]);

        // Non-recursive struct `WrappedNat | mk (val : Nat) (ok : True) : WrappedNat` + `WrappedNat.toNat`.
        let wn_n = b.name(&["WrappedNat"]);
        let wn_mk = b.name(&["WrappedNat", "mk"]);
        let wn_rec = b.name(&["WrappedNat", "rec"]);
        let wn_tonat = b.name(&["WrappedNat", "toNat"]);
        {
            let u = b.name(&["u"]);
            let lu = b.l_param(u);
            let sort_u = b.sort(lu);
            let wn_c = b.cnst(wn_n, &[]);
            let mk_c = b.cnst(wn_mk, &[]);
            let mk_ty = b.pi(&[nat_c, true_c], wn_c);
            let mot_ty = b.pi(&[wn_c], sort_u);
            let mk_10 = b.app(mk_c, &[b1, b0]);
            let minor_ret = b.app(b2, &[mk_10]);
            let minor_ty = b.pi(&[nat_c, true_c], minor_ret);
            let rec_ret = b.app(b2, &[b0]);
            let rec_ty = b.pi(&[mot_ty, minor_ty, wn_c], rec_ret);
            let rhs_body = b.app(b2, &[b1, b0]);
            let rhs = b.lam(&[mot_ty, minor_ty, nat_c, true_c], rhs_body);
            b.arena.push_inductive_block(
                vec![InductiveInfo {
                    name: wn_n,
                    level_params: Box::new([]),
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([wn_n]),
                    ctors: Box::new([wn_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: wn_mk,
                    level_params: Box::new([]),
                    ty: mk_ty,
                    indep_ind: wn_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 2,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: wn_rec,
                    level_params: Box::new([u]),
                    ty: rec_ty,
                    all: Box::new([wn_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::new([RecursorRule {
                        ctor: wn_mk,
                        nfields: 2,
                        rhs,
                    }]),
                    k: false,
                    is_unsafe: false,
                }],
            );
            let proj_0 = b.arena.intern_proj(wn_n, 0, b0);
            let wn_tonat_ty = b.pi(&[wn_c], nat_c);
            let wn_tonat_val = b.lam(&[wn_c], proj_0);
            b.arena.push_decl(Decl::Definition {
                name: wn_tonat,
                level_params: Box::new([]),
                ty: wn_tonat_ty,
                val: wn_tonat_val,
                hints: ReducibilityHints::Regular(0),
                safety: DefinitionSafety::Safe,
                all: Box::new([wn_tonat]),
            });
        }
        let wn_mk_c = b.cnst(wn_mk, &[]);
        let wn_tonat_c = b.cnst(wn_tonat, &[]);

        let lit0 = b.arena.intern_nat_u64(0);
        let lit1 = b.arena.intern_nat_u64(1);
        let lit2 = b.arena.intern_nat_u64(2);
        let lit31 = b.arena.intern_nat_u64(31);
        let lit32 = b.arena.intern_nat_u64(32);
        let lit_2p30 = b.arena.intern_nat_u64(1_073_741_824);
        let lit_2p30_m1 = b.arena.intern_nat_u64(1_073_741_823);
        let lit_2p32 = b.arena.intern_nat_u64(4_294_967_296);
        let lit_2p32_m1 = b.arena.intern_nat_u64(4_294_967_295);
        let lit_20m = b.arena.intern_nat_u64(20_000_000);

        let fn_nat1 = b.pi(&[nat_c], nat_c);
        let fn_nat2 = b.pi(&[nat_c, nat_c], nat_c);
        let nat_mot = b.lam(&[nat_c], nat_c);

        // Canonical Bool inductive for canonical Nat.ble / Nat.div
        let (bool_n, bool_false, bool_true, bool_rec) = {
            let bn = b.name(&["Bool"]);
            let bf = b.name(&["Bool", "false"]);
            let bt = b.name(&["Bool", "true"]);
            let br = b.name(&["Bool", "rec"]);
            let u = b.name(&["u"]);
            let lu = b.l_param(u);
            let su = b.sort(lu);
            let bc = b.cnst(bn, &[]);
            let fc = b.cnst(bf, &[]);
            let tc = b.cnst(bt, &[]);
            let mot = b.pi(&[bc], su);
            let mf = b.app(b0, &[fc]);
            let mt = b.app(b1, &[tc]);
            let b3_bool = b.bvar(3);
            let ret = b.app(b3_bool, &[b0]);
            let rec_ty = b.pi(&[mot, mf, mt, bc], ret);
            let rhs_f = b.lam(&[mot, mf, mt], b1);
            let rhs_t = b.lam(&[mot, mf, mt], b0);
            b.arena.push_inductive_block(
                vec![InductiveInfo {
                    name: bn,
                    level_params: Box::new([]),
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([bn]),
                    ctors: Box::new([bf, bt]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![
                    ConstructorInfo {
                        name: bf,
                        level_params: Box::new([]),
                        ty: bc,
                        indep_ind: bn,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 0,
                        is_unsafe: false,
                    },
                    ConstructorInfo {
                        name: bt,
                        level_params: Box::new([]),
                        ty: bc,
                        indep_ind: bn,
                        cidx: 1,
                        num_params: 0,
                        num_fields: 0,
                        is_unsafe: false,
                    },
                ],
                vec![RecursorInfo {
                    name: br,
                    level_params: Box::new([u]),
                    ty: rec_ty,
                    all: Box::new([bn]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 2,
                    rules: Box::new([
                        RecursorRule {
                            ctor: bf,
                            nfields: 0,
                            rhs: rhs_f,
                        },
                        RecursorRule {
                            ctor: bt,
                            nfields: 0,
                            rhs: rhs_t,
                        },
                    ]),
                    k: false,
                    is_unsafe: false,
                }],
            );
            (bn, bf, bt, br)
        };
        let bool_c = b.cnst(bool_n, &[]);
        let false_c = b.cnst(bool_false, &[]);
        let true_c = b.cnst(bool_true, &[]);
        let bool_rec_1 = b.cnst(bool_rec, &[l1]);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let nat_pred = b.name(&["Nat", "pred"]);
        let pred_step = b.lam(&[nat_c, nat_c], b1);
        let pred_body = b.app(nat_rec_1, &[nat_mot, lit0, pred_step, b0]);
        let pred_val = b.lam(&[nat_c], pred_body);
        b.arena.push_decl(Decl::Definition {
            name: nat_pred,
            level_params: Box::new([]),
            ty: fn_nat1,
            val: pred_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_pred]),
        });
        let nat_pred_c = b.cnst(nat_pred, &[]);

        let nat_add = b.name(&["Nat", "add"]);
        let succ_b0 = b.app(succ_c, &[b0]);
        let add_step = b.lam(&[nat_c, nat_c], succ_b0);
        let add_rec = b.app(nat_rec_1, &[nat_mot, b1, add_step, b0]);
        let nat_add_val = b.lam(&[nat_c, nat_c], add_rec);
        b.arena.push_decl(Decl::Definition {
            name: nat_add,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: nat_add_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_add]),
        });
        let nat_add_c = b.cnst(nat_add, &[]);

        let nat_sub = b.name(&["Nat", "sub"]);
        let pred_b0 = b.app(nat_pred_c, &[b0]);
        let sub_step = b.lam(&[nat_c, nat_c], pred_b0);
        let sub_body = b.app(nat_rec_1, &[nat_mot, b1, sub_step, b0]);
        let sub_val = b.lam(&[nat_c, nat_c], sub_body);
        b.arena.push_decl(Decl::Definition {
            name: nat_sub,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: sub_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_sub]),
        });
        let nat_sub_c = b.cnst(nat_sub, &[]);

        let nat_mul = b.name(&["Nat", "mul"]);
        let mul_add = b.app(nat_add_c, &[b0, b3]);
        let mul_step = b.lam(&[nat_c, nat_c], mul_add);
        let mul_body = b.app(nat_rec_1, &[nat_mot, lit0, mul_step, b0]);
        let mul_val = b.lam(&[nat_c, nat_c], mul_body);
        b.arena.push_decl(Decl::Definition {
            name: nat_mul,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: mul_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_mul]),
        });
        let nat_mul_c = b.cnst(nat_mul, &[]);

        let nat_pow = b.name(&["Nat", "pow"]);
        let pow_mul = b.app(nat_mul_c, &[b0, b3]);
        let pow_step = b.lam(&[nat_c, nat_c], pow_mul);
        let pow_rec = b.app(nat_rec_1, &[nat_mot, lit1, pow_step, b0]);
        let nat_pow_val = b.lam(&[nat_c, nat_c], pow_rec);
        b.arena.push_decl(Decl::Definition {
            name: nat_pow,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: nat_pow_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_pow]),
        });
        let nat_pow_c = b.cnst(nat_pow, &[]);

        let nat_to_bool = b.pi(&[nat_c], bool_c);
        let bool_mot_nat = b.lam(&[nat_c], bool_c);
        let cmp_mot = b.lam(&[nat_c], nat_to_bool);
        let ih_b1 = b.app(b3, &[b1]);
        let cmp_inner_step = b.lam(&[nat_c, bool_c], ih_b1);
        let cmp_inner = b.app(nat_rec_1, &[bool_mot_nat, false_c, cmp_inner_step, b0]);
        let cmp_step = b.lam(&[nat_c, nat_to_bool, nat_c], cmp_inner);
        let nat_ble = b.name(&["Nat", "ble"]);
        let ble_z = b.lam(&[nat_c], true_c);
        let ble_body = b.app(nat_rec_1, &[cmp_mot, ble_z, cmp_step, b1, b0]);
        let ble_val = b.lam(&[nat_c, nat_c], ble_body);
        let fn_nat2_bool = b.pi(&[nat_c, nat_c], bool_c);
        b.arena.push_decl(Decl::Definition {
            name: nat_ble,
            level_params: Box::new([]),
            ty: fn_nat2_bool,
            val: ble_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_ble]),
        });
        let nat_ble_c = b.cnst(nat_ble, &[]);

        let nat_div = b.name(&["Nat", "div"]);
        let keep_ih = b.lam(&[nat_c, nat_c], b0);
        let divmod_mot = b.lam(&[nat_c], fn_nat1);
        let nat_mot_bool = b.lam(&[bool_c], nat_c);
        let succ_bp = b.app(succ_c, &[b4]);
        let div_cond = b.app(nat_ble_c, &[succ_bp, b0]);
        let div_sub = b.app(nat_sub_c, &[b0, succ_bp]);
        let div_rc = b.app(b1, &[div_sub]);
        let div_true_br = b.app(succ_c, &[div_rc]);
        let div_br = b.app(bool_rec_1, &[nat_mot_bool, lit0, div_true_br, div_cond]);
        let div_step = b.lam(&[nat_c, fn_nat1, nat_c], div_br);
        let div_mz = b.lam(&[nat_c], lit0);
        let succ_b3 = b.app(succ_c, &[b3]);
        let ble_b3_0 = b.app(nat_ble_c, &[b3, lit0]);
        let stuck_succ_b3 = b.app(bool_rec_1, &[nat_mot_bool, succ_b3, succ_b3, ble_b3_0]);
        let div_inner = b.app(
            nat_rec_1,
            &[divmod_mot, div_mz, div_step, stuck_succ_b3, b3],
        );
        let div_outer_step = b.lam(&[nat_c, nat_c], div_inner);
        let div_outer = b.app(nat_rec_1, &[nat_mot, lit0, div_outer_step, b0]);
        let nat_div_val = b.lam(&[nat_c, nat_c], div_outer);
        b.arena.push_decl(Decl::Definition {
            name: nat_div,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: nat_div_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_div]),
        });
        let nat_div_c = b.cnst(nat_div, &[]);

        let wrap_big = b.name(&["wrapOpBig"]);
        let big_unused_rec = b.app(nat_rec_1, &[nat_mot, b0, keep_ih, lit_20m]);
        let wrap_big_body = b.app(nat_add_c, &[big_unused_rec, b1]);
        let wrap_big_val = b.lam(&[nat_c, nat_c], wrap_big_body);
        b.arena.push_decl(Decl::Definition {
            name: wrap_big,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: wrap_big_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([wrap_big]),
        });
        let wrap_big_c = b.cnst(wrap_big, &[]);

        let wrap_exact = b.name(&["wrapOpExact"]);
        let wrap_exact_body = b.app(nat_add_c, &[b0, b1]);
        let wrap_exact_val = b.lam(&[nat_c, nat_c], wrap_exact_body);
        b.arena.push_decl(Decl::Definition {
            name: wrap_exact,
            level_params: Box::new([]),
            ty: fn_nat2,
            val: wrap_exact_val,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([wrap_exact]),
        });
        let wrap_exact_c = b.cnst(wrap_exact, &[]);

        let pow_2_31 = b.app(nat_pow_c, &[lit2, lit31]);
        let wn_expr = b.app(wn_mk_c, &[pow_2_31, trivial_proof_c]);
        let wn_nat = b.app(wn_tonat_c, &[wn_expr]);
        let div_expr = b.app(nat_div_c, &[wn_nat, lit2]);
        let pow_2_32 = b.app(nat_pow_c, &[lit2, lit32]);

        match variant {
            0 => {
                // Positive 1: ground `Nat.div` through `WrappedNat` (with `Theorem` proof field)
                let ground_thm = b.name(&["ground_nat_div_wrapped_good"]);
                let g_ty = b.app(eq1, &[nat_c, div_expr, lit_2p30]);
                let g_val = b.app(refl1, &[nat_c, lit_2p30]);
                b.arena.push_decl(Decl::Theorem {
                    name: ground_thm,
                    level_params: Box::new([]),
                    ty: g_ty,
                    val: g_val,
                    all: Box::new([ground_thm]),
                });

                // Positive 2: symbolic `Regular(0)` arg shortcut + head beta-redex proof (`try_fast_beta_whnf`)
                let wrap_lhs = b.app(wrap_big_c, &[b0, pow_2_32]);
                let wrap_rhs = b.app(wrap_big_c, &[b0, lit_2p32]);
                let eq_wrap = b.app(eq1, &[nat_c, wrap_lhs, wrap_rhs]);
                let wrap_rhs_shifted = b.app(wrap_big_c, &[b1, lit_2p32]);
                let refl_shifted = b.app(refl1, &[nat_c, wrap_rhs_shifted]);
                let beta_lam = b.lam(&[nat_c], refl_shifted);
                let beta_refl = b.app(beta_lam, &[lit0]);
                let regular_thm = b.name(&["regular_arg_shortcut_pow_good"]);
                let r_ty = b.pi(&[nat_c], eq_wrap);
                let r_val = b.lam(&[nat_c], beta_refl);
                b.arena.push_decl(Decl::Theorem {
                    name: regular_thm,
                    level_params: Box::new([]),
                    ty: r_ty,
                    val: r_val,
                    all: Box::new([regular_thm]),
                });
            }
            1 => {
                // Negative 1: wrong `Nat.div` result
                let bad_thm1 = b.name(&["ground_nat_div_wrapped_bad"]);
                let bad_ty1 = b.app(eq1, &[nat_c, div_expr, lit_2p30_m1]);
                let bad_val1 = b.app(refl1, &[nat_c, lit_2p30_m1]);
                b.arena.push_decl(Decl::Theorem {
                    name: bad_thm1,
                    level_params: Box::new([]),
                    ty: bad_ty1,
                    val: bad_val1,
                    all: Box::new([bad_thm1]),
                });
            }
            _ => {
                // Negative 2: mismatched `Regular` args `(x, 2^32) vs (x, 2^32 - 1)`
                let w_lhs = b.app(wrap_exact_c, &[b0, pow_2_32]);
                let w_rhs = b.app(wrap_exact_c, &[b0, lit_2p32_m1]);
                let bad_thm2 = b.name(&["regular_arg_shortcut_pow_bad"]);
                let bad_eq2 = b.app(eq1, &[nat_c, w_lhs, w_rhs]);
                let bad_refl2 = b.app(refl1, &[nat_c, w_rhs]);
                let bad_ty2 = b.pi(&[nat_c], bad_eq2);
                let bad_val2 = b.lam(&[nat_c], bad_refl2);
                b.arena.push_decl(Decl::Theorem {
                    name: bad_thm2,
                    level_params: Box::new([]),
                    ty: bad_ty2,
                    val: bad_val2,
                    all: Box::new([bad_thm2]),
                });
            }
        }
        b.finish()
    }

    let good_arena = build_div_arena(0);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&good_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "ground Nat.div + Regular arg shortcut MUST pass fast on {threads} threads, got {out:?}"
        );
    }

    let bad_arena1 = build_div_arena(1);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena1, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "wrong ground Nat.div result MUST be Rejected on {threads} threads, got {out:?}"
        );
    }

    let bad_arena2 = build_div_arena(2);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena2, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "mismatched Regular def args (2^32 vs 2^32-1) MUST be Rejected on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn issue203_nested_wrapper_constant_lambda_positive_and_negative_end_to_end() {
    fn build_arena(negative_wrapper: bool) -> GlobalArena {
        let mut b = Builder::new();
        let _false_n = b.add_false();
        let (_nat_n, _nat_zero, _nat_succ, _nat_rec) = b.add_nat();
        let nat_c = b.cnst(_nat_n, &[]);
        let type0 = b.type0();
        let u_1 = b.name(&["u_1"]);
        let lu_1 = b.l_param(u_1);
        let sort_u1 = b.sort(lu_1);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);
        let b5 = b.bvar(5);
        let b6 = b.bvar(6);
        let b7 = b.bvar(7);

        // 1. `Impl (α : Type) (β : α → Type) : Type`
        //    | leaf : Impl α β
        //    | node (k : α) (v : β k) (sub : Impl α β) : Impl α β
        let impl_n = b.name(&["Impl"]);
        let impl_leaf = b.name(&["Impl", "leaf"]);
        let impl_node = b.name(&["Impl", "node"]);
        let impl_rec = b.name(&["Impl", "rec"]);
        let impl_c = b.cnst(impl_n, &[]);
        let impl_leaf_c = b.cnst(impl_leaf, &[]);
        let impl_node_c = b.cnst(impl_node, &[]);
        let impl_rec_c = b.cnst(impl_rec, &[lu_1]);

        let alpha_to_type = b.pi(&[b0], type0);
        let impl_ty = b.pi(&[type0, alpha_to_type], type0);
        let impl_10 = b.app(impl_c, &[b1, b0]);
        let impl_leaf_ty = b.pi(&[type0, alpha_to_type], impl_10);
        // under (α, β, k, v, sub): α=#4, β=#3, k=#2, v=#1, sub=#0
        let impl_32 = b.app(impl_c, &[b3, b2]);
        let impl_43 = b.app(impl_c, &[b4, b3]);
        let v_ty = b.app(b1, &[b0]);
        let impl_node_ty = b.pi(&[type0, alpha_to_type, b1, v_ty, impl_32], impl_43);

        // Impl.rec.{u_1}
        let impl_mot = b.pi(&[impl_10], sort_u1);
        let impl_leaf_21 = b.app(impl_leaf_c, &[b2, b1]);
        let impl_m_leaf = b.app(b0, &[impl_leaf_21]);
        // under (α=#3, β=#2, mot=#1, leaf=#0):
        //   k : α=#3
        //   v : (depth +1: α=#4, β=#3, mot=#2, leaf=#1, k=#0) -> β k = b3 b0
        //   sub : (depth +2: α=#5, β=#4, ...) -> Impl b5 b4
        //   sub_ih : (depth +3: α=#6, β=#5, mot=#4, ..., sub=#0) -> b4 b0
        //   ret : (depth +4: α=#7, β=#6, mot=#5, leaf=#4, k=#3, v=#2, sub=#1, sub_ih=#0) -> b5 (Impl.node b7 b6 b3 b2 b1)
        let impl_m_node_v_ty = b.app(b3, &[b0]);
        let impl_54 = b.app(impl_c, &[b5, b4]);
        let impl_m_node_ih = b.app(b4, &[b0]);
        let impl_node_args = b.app(impl_node_c, &[b7, b6, b3, b2, b1]);
        let impl_m_node_ret = b.app(b5, &[impl_node_args]);
        let impl_m_node = b.pi(
            &[b3, impl_m_node_v_ty, impl_54, impl_m_node_ih],
            impl_m_node_ret,
        );
        // major at depth (α=#4, β=#3, mot=#2, leaf=#1, node=#0)
        let impl_rec_ret = b.app(b3, &[b0]);
        let impl_rec_ty = b.pi(
            &[
                type0,
                alpha_to_type,
                impl_mot,
                impl_m_leaf,
                impl_m_node,
                impl_43,
            ],
            impl_rec_ret,
        );
        let impl_rhs_leaf = b.lam(
            &[type0, alpha_to_type, impl_mot, impl_m_leaf, impl_m_node],
            b1,
        );
        let impl_rhs_v_ty = b.app(b4, &[b0]);
        let impl_65 = b.app(impl_c, &[b6, b5]);
        let impl_rec_call = b.app(impl_rec_c, &[b7, b6, b5, b4, b3, b0]);
        let impl_rhs_node_body = b.app(b3, &[b2, b1, b0, impl_rec_call]);
        let impl_rhs_node = b.lam(
            &[
                type0,
                alpha_to_type,
                impl_mot,
                impl_m_leaf,
                impl_m_node,
                b4,
                impl_rhs_v_ty,
                impl_65,
            ],
            impl_rhs_node_body,
        );
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: impl_n,
                level_params: Box::new([]),
                ty: impl_ty,
                num_params: 2,
                num_indices: 0,
                all: Box::new([impl_n]),
                ctors: Box::new([impl_leaf, impl_node]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: impl_leaf,
                    level_params: Box::new([]),
                    ty: impl_leaf_ty,
                    indep_ind: impl_n,
                    cidx: 0,
                    num_params: 2,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: impl_node,
                    level_params: Box::new([]),
                    ty: impl_node_ty,
                    indep_ind: impl_n,
                    cidx: 1,
                    num_params: 2,
                    num_fields: 3,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: impl_rec,
                level_params: Box::new([u_1]),
                ty: impl_rec_ty,
                all: Box::new([impl_n]),
                num_params: 2,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: impl_leaf,
                        nfields: 0,
                        rhs: impl_rhs_leaf,
                    },
                    RecursorRule {
                        ctor: impl_node,
                        nfields: 3,
                        rhs: impl_rhs_node,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        // 2. `Wrap (α : Type) (β : Type) : Type`
        //    Positive: `mk (inner : Impl α (fun _ : α => β)) : Wrap α β`
        //    Negative: `mk (inner : Impl α (fun _ : α => (β → Nat))) : Wrap α β`
        let wrap_n = b.name(&["Wrap"]);
        let wrap_mk = b.name(&["Wrap", "mk"]);
        let wrap_rec = b.name(&["Wrap", "rec"]);
        let wrap_c = b.cnst(wrap_n, &[]);
        let wrap_mk_c = b.cnst(wrap_mk, &[]);

        let wrap_ty = b.pi(&[type0, type0], type0);
        // Under (α=#1, β=#0) and inside `fun (_ : α) => ...`: α=#2, β=#1
        let lam_body_pos = b1;
        let lam_body_neg = b.pi(&[b1], nat_c);
        let lam_family_pos = b.lam(&[b1], lam_body_pos);
        let lam_family_neg = b.lam(&[b1], lam_body_neg);
        let lam_family = if negative_wrapper {
            lam_family_neg
        } else {
            lam_family_pos
        };
        let wrap_inner_ty = b.app(impl_c, &[b1, lam_family]);
        let wrap_21 = b.app(wrap_c, &[b2, b1]);
        let wrap_mk_ty = b.pi(&[type0, type0, wrap_inner_ty], wrap_21);

        let wrap_10 = b.app(wrap_c, &[b1, b0]);
        let wrap_mot = b.pi(&[wrap_10], sort_u1);
        // under (α=#2, β=#1, mot=#0) -> inner_ty uses α=#2, β=#1
        let lam_body_at_mot = if negative_wrapper {
            b.pi(&[b2], nat_c)
        } else {
            b2
        };
        let lam_at_mot = b.lam(&[b2], lam_body_at_mot);
        let wrap_inner_at_mot = b.app(impl_c, &[b2, lam_at_mot]);
        let wrap_mk_320 = b.app(wrap_mk_c, &[b3, b2, b0]);
        let wrap_m_mk_ret = b.app(b1, &[wrap_mk_320]);
        let wrap_m_mk = b.pi(&[wrap_inner_at_mot], wrap_m_mk_ret);
        let wrap_32 = b.app(wrap_c, &[b3, b2]);
        let wrap_rec_ret = b.app(b2, &[b0]);
        let wrap_rec_ty = b.pi(&[type0, type0, wrap_mot, wrap_m_mk, wrap_32], wrap_rec_ret);
        let wrap_rhs_lam_body = if negative_wrapper {
            b.pi(&[b3], nat_c)
        } else {
            b3
        };
        let wrap_rhs_lam = b.lam(&[b3], wrap_rhs_lam_body);
        let wrap_inner_at_rhs = b.app(impl_c, &[b3, wrap_rhs_lam]);
        let wrap_rhs_body = b.app(b1, &[b0]);
        let wrap_rhs = b.lam(
            &[type0, type0, wrap_mot, wrap_m_mk, wrap_inner_at_rhs],
            wrap_rhs_body,
        );

        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: wrap_n,
                level_params: Box::new([]),
                ty: wrap_ty,
                num_params: 2,
                num_indices: 0,
                all: Box::new([wrap_n]),
                ctors: Box::new([wrap_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: wrap_mk,
                level_params: Box::new([]),
                ty: wrap_mk_ty,
                indep_ind: wrap_n,
                cidx: 0,
                num_params: 2,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: wrap_rec,
                level_params: Box::new([u_1]),
                ty: wrap_rec_ty,
                all: Box::new([wrap_n]),
                num_params: 2,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: wrap_mk,
                    nfields: 1,
                    rhs: wrap_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        // 3. `PrefixNode (α : Type) (β : Type) : Type | node (m : Wrap α (PrefixNode α β)) : PrefixNode α β`
        let pnode_n = b.name(&["PrefixNode"]);
        let pnode_mk = b.name(&["PrefixNode", "node"]);
        let pnode_rec = b.name(&["PrefixNode", "rec"]);
        let pnode_rec1 = b.name(&["PrefixNode", "rec_1"]);
        let pnode_rec2 = b.name(&["PrefixNode", "rec_2"]);
        let pnode_c = b.cnst(pnode_n, &[]);
        let pnode_mk_c = b.cnst(pnode_mk, &[]);
        let pnode_rec_c = b.cnst(pnode_rec, &[lu_1]);
        let pnode_rec1_c = b.cnst(pnode_rec1, &[lu_1]);
        let pnode_rec2_c = b.cnst(pnode_rec2, &[lu_1]);

        let pnode_ty = b.pi(&[type0, type0], type0);
        // At depth (α=#1, β=#0):
        let pnode_10 = b.app(pnode_c, &[b1, b0]);
        let wrap_pnode_10 = b.app(wrap_c, &[b1, pnode_10]);
        let pnode_21 = b.app(pnode_c, &[b2, b1]);
        let pnode_mk_ty = b.pi(&[type0, type0, wrap_pnode_10], pnode_21);

        // Motives at param depth 2 (α=#1, β=#0):
        //   mot1 : PrefixNode α β → Sort u_1        (depth 2: α=#1, β=#0)
        //   mot2 : Wrap α (PrefixNode α β) → Sort u_1 (depth 3: α=#2, β=#1)
        //   mot3 : Impl α (fun _ => PrefixNode α β) → Sort u_1 (depth 4: α=#3, β=#2)
        let mot1 = b.pi(&[pnode_10], sort_u1);
        let wrap_pnode_21 = b.app(wrap_c, &[b2, pnode_21]);
        let mot2 = b.pi(&[wrap_pnode_21], sort_u1);
        let pnode_43 = b.app(pnode_c, &[b4, b3]);
        let lam_pnode_43 = b.lam(&[b3], pnode_43);
        let impl_pnode_32 = b.app(impl_c, &[b3, lam_pnode_43]);
        let mot3 = b.pi(&[impl_pnode_32], sort_u1);

        // Minors (total motives m=3):
        // m0 (`PrefixNode.node`), at depth 5 (α=#4, β=#3, mot1=#2, mot2=#1, mot3=#0):
        //   fields: (m : Wrap α (PrefixNode α β)) [depth 6: α=#5,β=#4,m1=#3,m2=#2,m3=#1,m=#0]
        //   ih: (m_ih : mot2 m) [depth 7: α=#6,β=#5,m1=#4,m2=#3,m3=#2,m=#1,m_ih=#0]
        let wrap_pnode_43 = b.app(wrap_c, &[b4, pnode_43]);
        let m0_ih = b.app(b2, &[b0]);
        let pnode_mk_651 = b.app(pnode_mk_c, &[b6, b5, b1]);
        let m0_ret = b.app(b4, &[pnode_mk_651]);
        let m0 = b.pi(&[wrap_pnode_43, m0_ih], m0_ret);

        // m1 (`Wrap.mk`), at depth 6 (α=#5, β=#4, mot1=#3, mot2=#2, mot3=#1, m0=#0):
        //   fields: (inner : Impl α (fun _ => PrefixNode α β))
        //   ih: (inner_ih : mot3 inner)
        let pnode_65 = b.app(pnode_c, &[b6, b5]);
        let lam_pnode_65 = b.lam(&[b5], pnode_65);
        let impl_pnode_54 = b.app(impl_c, &[b5, lam_pnode_65]);
        let m1_ih = b.app(b2, &[b0]);
        let pnode_76 = b.app(pnode_c, &[b7, b6]);
        let wrap_mk_7_pnode = b.app(wrap_mk_c, &[b7, pnode_76, b1]);
        let m1_ret = b.app(b4, &[wrap_mk_7_pnode]);
        let m1 = b.pi(&[impl_pnode_54, m1_ih], m1_ret);

        // m2 (`Impl.leaf`), at depth 7 (α=#6, β=#5, mot1=#4, mot2=#3, mot3=#2, m0=#1, m1=#0):
        let lam_pnode_76 = b.lam(&[b6], pnode_76);
        let impl_leaf_6 = b.app(impl_leaf_c, &[b6, lam_pnode_76]);
        let m2 = b.app(b2, &[impl_leaf_6]);

        // m3 (`Impl.node`), at depth 8 (α=#7, β=#6, mot1=#5, mot2=#4, mot3=#3, m0=#2, m1=#1, m2=#0):
        let b8 = b.bvar(8);
        let b9 = b.bvar(9);
        let b10 = b.bvar(10);
        let b12 = b.bvar(12);
        let b13 = b.bvar(13);
        let pnode_98 = b.app(pnode_c, &[b9, b8]);
        let lam_pnode_98 = b.lam(&[b8], pnode_98);
        let m3_v_ty = b.app(lam_pnode_98, &[b0]);
        let pnode_109 = b.app(pnode_c, &[b10, b9]);
        let lam_pnode_109 = b.lam(&[b9], pnode_109);
        let m3_sub_ty = b.app(impl_c, &[b9, lam_pnode_109]);
        let m3_v_ih = b.app(b8, &[b1]); // at depth +3: mot1=#5+3=8, v=#1
        let m3_sub_ih = b.app(b7, &[b1]); // at depth +4: mot3=#3+4=7, sub=#1
        let pnode_1312 = b.app(pnode_c, &[b13, b12]);
        let lam_pnode_1312 = b.lam(&[b12], pnode_1312);
        let impl_node_m3 = b.app(impl_node_c, &[b12, lam_pnode_1312, b4, b3, b2]);
        let m3_ret = b.app(b8, &[impl_node_m3]);
        let m3 = b.pi(&[b7, m3_v_ty, m3_sub_ty, m3_v_ih, m3_sub_ih], m3_ret);

        // Majors at depth 9 (α=#8, β=#7, mot1=#6, mot2=#5, mot3=#4, m0=#3, m1=#2, m2=#1, m3=#0):
        let pnode_87 = b.app(pnode_c, &[b8, b7]);
        let wrap_pnode_87 = b.app(wrap_c, &[b8, pnode_87]);
        let lam_pnode_98_maj = b.lam(&[b8], pnode_98);
        let impl_pnode_87 = b.app(impl_c, &[b8, lam_pnode_98_maj]);

        let rec0_ret = b.app(b7, &[b0]);
        let rec1_ret = b.app(b6, &[b0]);
        let rec2_ret = b.app(b5, &[b0]);
        let rec0_ty = b.pi(
            &[type0, type0, mot1, mot2, mot3, m0, m1, m2, m3, pnode_87],
            rec0_ret,
        );
        let rec1_ty = b.pi(
            &[
                type0,
                type0,
                mot1,
                mot2,
                mot3,
                m0,
                m1,
                m2,
                m3,
                wrap_pnode_87,
            ],
            rec1_ret,
        );
        let rec2_ty = b.pi(
            &[
                type0,
                type0,
                mot1,
                mot2,
                mot3,
                m0,
                m1,
                m2,
                m3,
                impl_pnode_87,
            ],
            rec2_ret,
        );

        // Rules:
        // rec0 (`PrefixNode.node`): fun α β mot1 mot2 mot3 m0 m1 m2 m3 m => m0 m (PrefixNode.rec_1 ...)
        //   major binder at depth 9: α=#8, β=#7 -> wrap_pnode_87
        //   body at depth 10: α=#9, β=#8, mot1=#7, mot2=#6, mot3=#5, m0=#4, m1=#3, m2=#2, m3=#1, m=#0
        let rec1_call = b.app(pnode_rec1_c, &[b9, b8, b7, b6, b5, b4, b3, b2, b1, b0]);
        let rhs0_body = b.app(b4, &[b0, rec1_call]);
        let rhs0 = b.lam(
            &[
                type0,
                type0,
                mot1,
                mot2,
                mot3,
                m0,
                m1,
                m2,
                m3,
                wrap_pnode_87,
            ],
            rhs0_body,
        );

        // rec1 (`Wrap.mk`): fun α β mot1 mot2 mot3 m0 m1 m2 m3 inner => m1 inner (PrefixNode.rec_2 ...)
        //   major binder at depth 9: α=#8, β=#7 -> impl_pnode_87
        let rec2_call_1 = b.app(pnode_rec2_c, &[b9, b8, b7, b6, b5, b4, b3, b2, b1, b0]);
        let rhs1_body = b.app(b3, &[b0, rec2_call_1]);
        let rhs1 = b.lam(
            &[
                type0,
                type0,
                mot1,
                mot2,
                mot3,
                m0,
                m1,
                m2,
                m3,
                impl_pnode_87,
            ],
            rhs1_body,
        );

        // rec2 (`Impl.leaf`): fun α β mot1 mot2 mot3 m0 m1 m2 m3 => m2
        let rhs2_leaf = b.lam(&[type0, type0, mot1, mot2, mot3, m0, m1, m2, m3], b1);

        // rec2 (`Impl.node`): fun α β mot1 mot2 mot3 m0 m1 m2 m3 k v sub => m3 k v sub (rec v) (rec_2 sub)
        //   at depth 9 (before k): α=#8, β=#7, mot1=#6, mot2=#5, mot3=#4, m0=#3, m1=#2, m2=#1, m3=#0
        //   at v (depth 10): α=#9, β=#8, ..., k=#0 -> (fun _ : #9 => PrefixNode #10 #9) #0
        //   at sub (depth 11): α=#10, β=#9, ..., k=#1, v=#0 -> Impl #10 (fun _ : #10 => PrefixNode #11 #10)
        //   at body (depth 12): α=#11, β=#10, mot1=#9, mot2=#8, mot3=#7, m0=#6, m1=#5, m2=#4, m3=#3, k=#2, v=#1, sub=#0
        let b11 = b.bvar(11);
        let pnode_109_r2 = b.app(pnode_c, &[b10, b9]);
        let lam_pnode_109_r2 = b.lam(&[b9], pnode_109_r2);
        let rhs2_v_ty = b.app(lam_pnode_109_r2, &[b0]);
        let pnode_1110 = b.app(pnode_c, &[b11, b10]);
        let lam_pnode_1110 = b.lam(&[b10], pnode_1110);
        let rhs2_sub_ty = b.app(impl_c, &[b10, lam_pnode_1110]);
        let rec_v_call = b.app(pnode_rec_c, &[b11, b10, b9, b8, b7, b6, b5, b4, b3, b1]);
        let rec2_sub_call = b.app(pnode_rec2_c, &[b11, b10, b9, b8, b7, b6, b5, b4, b3, b0]);
        let rhs2_node_body = b.app(b3, &[b2, b1, b0, rec_v_call, rec2_sub_call]);
        let rhs2_node = b.lam(
            &[
                type0,
                type0,
                mot1,
                mot2,
                mot3,
                m0,
                m1,
                m2,
                m3,
                b8,
                rhs2_v_ty,
                rhs2_sub_ty,
            ],
            rhs2_node_body,
        );

        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: pnode_n,
                level_params: Box::new([]),
                ty: pnode_ty,
                num_params: 2,
                num_indices: 0,
                all: Box::new([pnode_n]),
                ctors: Box::new([pnode_mk]),
                num_nested: 2,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: pnode_mk,
                level_params: Box::new([]),
                ty: pnode_mk_ty,
                indep_ind: pnode_n,
                cidx: 0,
                num_params: 2,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![
                RecursorInfo {
                    name: pnode_rec,
                    level_params: Box::new([u_1]),
                    ty: rec0_ty,
                    all: Box::new([pnode_n]),
                    num_params: 2,
                    num_indices: 0,
                    num_motives: 3,
                    num_minors: 4,
                    rules: Box::new([RecursorRule {
                        ctor: pnode_mk,
                        nfields: 1,
                        rhs: rhs0,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: pnode_rec1,
                    level_params: Box::new([u_1]),
                    ty: rec1_ty,
                    all: Box::new([pnode_n]),
                    num_params: 2,
                    num_indices: 0,
                    num_motives: 3,
                    num_minors: 4,
                    rules: Box::new([RecursorRule {
                        ctor: wrap_mk,
                        nfields: 1,
                        rhs: rhs1,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: pnode_rec2,
                    level_params: Box::new([u_1]),
                    ty: rec2_ty,
                    all: Box::new([pnode_n]),
                    num_params: 2,
                    num_indices: 0,
                    num_motives: 3,
                    num_minors: 4,
                    rules: Box::new([
                        RecursorRule {
                            ctor: impl_leaf,
                            nfields: 0,
                            rhs: rhs2_leaf,
                        },
                        RecursorRule {
                            ctor: impl_node,
                            nfields: 3,
                            rhs: rhs2_node,
                        },
                    ]),
                    k: false,
                    is_unsafe: false,
                },
            ],
        );
        b.finish()
    }

    let good_arena = build_arena(false);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&good_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "PrefixNode-style nested constant-domain lambda MUST pass on {threads} threads, got {out:?}"
        );
    }

    let bad_arena = build_arena(true);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&bad_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "NEG_OCCURRENCE"),
            "negative lambda wrapper MUST reject with NEG_OCCURRENCE on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn issue197_lazy_type_annotations_and_lazy_persistent_levels_parallel_parity() {
    fn build_arena(poisoned_out_param: bool, use_out_param_in_ind: bool) -> GlobalArena {
        let mut b = Builder::new();
        let _false_n = b.add_false();
        let (true_n, true_intro) = b.add_true();
        let (nat_n, nat_zero, nat_succ, _nat_rec) = b.add_nat();
        let (box_n, box_mk) = b.add_box_inductive();
        // `Rose` nests inside `Box.{0}` whose `result_level` (`Succ(u)`) is persisted at `>= base_levels_len`
        let _rose = b.add_nested_rose(nat_n, box_n, box_mk);

        let true_c = b.cnst(true_n, &[]);
        let intro_c = b.cnst(true_intro, &[]);
        let nat_c = b.cnst(nat_n, &[]);
        let zero_c = b.cnst(nat_zero, &[]);
        let succ_c = b.cnst(nat_succ, &[]);

        // `outParam` (genuine vs poisoned) placed concurrently alongside independent inductives & theorems.
        let out_n = b.name(&["outParam"]);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let out_ty = b.pi(&[sort_u], sort_u);
        let out_val_bad_body = b.pi(&[true_c], b1);
        let out_val = if poisoned_out_param {
            b.lam(&[sort_u], out_val_bad_body)
        } else {
            b.lam(&[sort_u], b0)
        };
        b.arena.push_decl(Decl::Definition {
            name: out_n,
            level_params: Box::new([u]),
            ty: out_ty,
            val: out_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([out_n]),
        });

        // Fan-out of independent inductives (none touch `outParam` -> lazy check skips `outParam`!)
        let prop = b.prop();
        for idx in 0..16usize {
            let ind_n = b.name(&[&format!("Indep{idx}")]);
            let ctor_n = b.name(&[&format!("Indep{idx}"), "mk"]);
            let rec_n = b.name(&[&format!("Indep{idx}"), "rec"]);
            let ind_c = b.cnst(ind_n, &[]);
            let ctor_c = b.cnst(ctor_n, &[]);
            let mot = b.pi(&[ind_c], sort_u);
            let min = b.app(b0, &[ctor_c]);
            let rec_ret = b.app(b2, &[b0]);
            let rec_ty = b.pi(&[mot, min, ind_c], rec_ret);
            let rhs = b.lam(&[mot, min], b0);
            b.arena.push_inductive_block(
                vec![InductiveInfo {
                    name: ind_n,
                    level_params: Box::new([]),
                    ty: prop,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([ind_n]),
                    ctors: Box::new([ctor_n]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: ctor_n,
                    level_params: Box::new([]),
                    ty: ind_c,
                    indep_ind: ind_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: rec_n,
                    level_params: Box::new([u]),
                    ty: rec_ty,
                    all: Box::new([ind_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::new([RecursorRule {
                        ctor: ctor_n,
                        nfields: 0,
                        rhs,
                    }]),
                    k: true,
                    is_unsafe: false,
                }],
            );
        }

        // Fan-out of independent theorems after `Box` persisted `result_level`
        let mut cur_nat = zero_c;
        for idx in 0..32usize {
            let thm_n = b.name(&[&format!("thm_{idx}")]);
            let id_n = b.name(&[&format!("id_{idx}")]);
            cur_nat = b.app(succ_c, &[cur_nat]);
            b.arena.push_decl(Decl::Definition {
                name: id_n,
                level_params: Box::new([]),
                ty: nat_c,
                val: cur_nat,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([id_n]),
            });
            b.arena.push_decl(Decl::Theorem {
                name: thm_n,
                level_params: Box::new([]),
                ty: true_c,
                val: intro_c,
                all: Box::new([thm_n]),
            });
        }

        if use_out_param_in_ind {
            let ann_n = b.name(&["AnnInd"]);
            let ann_mk = b.name(&["AnnInd", "mk"]);
            let ann_rec = b.name(&["AnnInd", "rec"]);
            let ann_c = b.cnst(ann_n, &[]);
            let ann_mk_c = b.cnst(ann_mk, &[]);
            let out_0 = b.cnst(out_n, &[LevelId::ZERO]);
            let wrapped_true = b.app(out_0, &[true_c]);
            let mk_ty = b.pi(&[wrapped_true], ann_c);
            let mot = b.pi(&[ann_c], sort_u);
            let ann_mk_0 = b.app(ann_mk_c, &[b0]);
            let min_ret = b.app(b1, &[ann_mk_0]);
            let min = b.pi(&[true_c], min_ret);
            let rec_ret = b.app(b2, &[b0]);
            let rec_ty = b.pi(&[mot, min, ann_c], rec_ret);
            let rhs_body = b.app(b1, &[b0]);
            let rhs = b.lam(&[mot, min, true_c], rhs_body);
            b.arena.push_inductive_block(
                vec![InductiveInfo {
                    name: ann_n,
                    level_params: Box::new([]),
                    ty: prop,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([ann_n]),
                    ctors: Box::new([ann_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: ann_mk,
                    level_params: Box::new([]),
                    ty: mk_ty,
                    indep_ind: ann_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: ann_rec,
                    level_params: Box::new([u]),
                    ty: rec_ty,
                    all: Box::new([ann_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::new([RecursorRule {
                        ctor: ann_mk,
                        nfields: 1,
                        rhs,
                    }]),
                    k: false,
                    is_unsafe: false,
                }],
            );
        }

        b.finish()
    }

    // 1. Genuine `outParam` + `Rose` (reads persisted `Box.result_level`) + unrelated fan-out
    let good_arena = build_arena(false, true);
    let mut baseline: Option<(usize, usize, usize, usize, usize)> = None;
    for threads in [1usize, 4, 8] {
        let cfg = CheckConfig {
            num_threads: threads,
            policy: CheckPolicy::StrictArena,
            cache_shard_limit: 4096,
            verify_cache_rate: 0,
            session_budget_mib: 0,
        };
        let (out, stats) = check_arena_with_config(&good_arena, cfg);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "genuine lazy outParam + persisted Rose MUST accept on {threads} threads, got {out:?}"
        );
        let summary = (
            stats.total_decls,
            stats.safe_checked,
            stats.inductive_blocks,
            stats.unsafe_skipped,
            stats.trust_axioms,
        );
        if let Some(exp) = baseline {
            assert_eq!(summary, exp, "stats mismatch across threads={threads}");
        } else {
            baseline = Some(summary);
        }
    }

    // 2. Poisoned `outParam` NOT referenced by any inductive -> still Accepted (outParam itself is a valid def!)
    let unused_poison_arena = build_arena(true, false);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&unused_poison_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "unused poisoned outParam with independent inductives MUST accept on {threads} threads, got {out:?}"
        );
    }

    // 3. Poisoned `outParam` actually referenced by `AnnInd` -> MUST Reject across 1/4/8 threads!
    let used_poison_arena = build_arena(true, true);
    for threads in [1usize, 4, 8] {
        let out = check_arena_parallel(&used_poison_arena, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "INVALID_REC_TYPE"),
            "used poisoned outParam MUST reject with INVALID_REC_TYPE on {threads} threads, got {out:?}"
        );
    }
}

#[test]
fn incremental_axiom_upgrade_referencing_nat_rec_matches_full_check() {
    use fast_lean_kernel::kernel::decl::topo_sort_olean_arena;
    use fast_lean_kernel::kernel::V2Session;

    let build_base_and_upgrade = || {
        let mut b = Builder::new();
        let (true_n, intro_n) = b.add_true();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let true_c = b.cnst(true_n, &[]);
        let intro_c = b.cnst(intro_n, &[]);
        let review_truth_n = b.name(&["ReviewTruth"]);

        // Declare `ReviewTruth.{u} : True` BEFORE the `Nat` inductive block.
        let review_truth_idx = b.arena.decls.len();
        b.arena.push_decl(Decl::Axiom {
            name: review_truth_n,
            level_params: Box::new([u]),
            ty: true_c,
            is_unsafe: false,
        });

        let (_nat_n, _zero_n, _succ_n, rec_n) = b.add_nat();
        let rec_did = b.arena.get_decl_id(rec_n).expect("Nat.rec registered");
        let rec_ty = match b.arena.get_decl(rec_did) {
            Decl::Recursor(info) => info.ty,
            other => panic!("expected Nat.rec recursor, got {other:?}"),
        };
        let rec_c = b.cnst(rec_n, &[lu]);
        let ignore_fn = b.lam(&[rec_ty], intro_c);
        let upgrade_val = b.app(ignore_fn, &[rec_c]);
        let upgrade_decl = Decl::Theorem {
            name: review_truth_n,
            level_params: Box::new([u]),
            ty: true_c,
            val: upgrade_val,
            all: Box::new([review_truth_n]),
        };
        (b.arena, review_truth_idx, upgrade_decl)
    };

    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 64,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };

    // 1. Full check (`topo_sort_olean_arena` + `check_arena_with_config`) -> Accepted.
    let (mut full_arena, review_idx_full, upgrade_full) = build_base_and_upgrade();
    full_arena.decls[review_idx_full] = upgrade_full;
    topo_sort_olean_arena(&mut full_arena).expect("full topo sort succeeds");
    let (full_out, _) = check_arena_with_config(&full_arena, cfg);
    assert!(
        matches!(full_out, KernelOutcome::Accepted),
        "full check must accept ReviewTruth upgraded with Nat.rec, got {full_out:?}"
    );

    // 2. Incremental check (`IncrementalCheckSession::check_delta`) -> Accepted (parity!).
    let (mut inc_arena, review_idx, upgrade_inc) = build_base_and_upgrade();
    let base_ckpt = inc_arena.checkpoint();
    let (session_res, _) = V2Session::from_arena(&inc_arena, cfg);
    let mut session = session_res.expect("base arena verifies");

    let saved_decl = inc_arena.decls[review_idx].clone();
    inc_arena.decls[review_idx] = upgrade_inc;
    let (inc_out, _) = session.check_delta(&inc_arena, 2, &[], &[review_idx]);
    assert!(
        matches!(inc_out, KernelOutcome::Accepted),
        "incremental check_delta must accept ReviewTruth upgraded with Nat.rec, got {inc_out:?}"
    );

    inc_arena.decls[review_idx] = saved_decl;
    session.rollback_delta();
    inc_arena.rollback(base_ckpt);

    // 3. Genuine external cycle through an inductive block (`ReviewTruth -> CycleInd.mk -> ReviewTruth`)
    //    must still be rejected with CYCLIC_DECL.
    let mut cyc_builder = Builder::new();
    let (true_n, intro_n) = cyc_builder.add_true();
    let true_c = cyc_builder.cnst(true_n, &[]);
    let intro_c = cyc_builder.cnst(intro_n, &[]);
    let review_n = cyc_builder.name(&["ReviewTruthMono"]);
    let review_c = cyc_builder.cnst(review_n, &[]);
    let rev_idx = cyc_builder.arena.decls.len();
    cyc_builder.arena.push_decl(Decl::Axiom {
        name: review_n,
        level_params: Box::new([]),
        ty: true_c,
        is_unsafe: false,
    });
    // Inductive `CycInd : Prop` whose constructor takes `_ : Eq` / references `ReviewTruthMono`
    // in a type-level application `P ReviewTruthMono -> CycInd`.
    let pred_n = cyc_builder.name(&["PredOnTrue"]);
    let prop = cyc_builder.prop();
    let pred_ty = cyc_builder.pi(&[true_c], prop);
    cyc_builder.arena.push_decl(Decl::Axiom {
        name: pred_n,
        level_params: Box::new([]),
        ty: pred_ty,
        is_unsafe: false,
    });
    let pred_c = cyc_builder.cnst(pred_n, &[]);
    let pred_rev = cyc_builder.app(pred_c, &[review_c]);
    let u = cyc_builder.name(&["u"]);
    let lu = cyc_builder.l_param(u);
    let sort_u = cyc_builder.sort(lu);
    let ind_n = cyc_builder.name(&["CycInd"]);
    let ctor_n = cyc_builder.name(&["CycInd", "mk"]);
    let rec_n = cyc_builder.name(&["CycInd", "rec"]);
    let ind_c = cyc_builder.cnst(ind_n, &[]);
    let ctor_ty = cyc_builder.pi(&[pred_rev], ind_c);
    let mot_ty = cyc_builder.pi(&[ind_c], sort_u);
    let b0 = cyc_builder.bvar(0);
    let b1 = cyc_builder.bvar(1);
    let b2 = cyc_builder.bvar(2);
    let ctor_c = cyc_builder.cnst(ctor_n, &[]);
    let ctor_app = cyc_builder.app(ctor_c, &[b0]);
    let minor_ret = cyc_builder.app(b1, &[ctor_app]);
    let minor_ty = cyc_builder.pi(&[pred_rev], minor_ret);
    let rec_ret = cyc_builder.app(b2, &[b0]);
    let rec_ty = cyc_builder.pi(&[mot_ty, minor_ty, ind_c], rec_ret);
    let rhs_body = cyc_builder.app(b1, &[b0]);
    let rhs = cyc_builder.lam(&[mot_ty, minor_ty, pred_rev], rhs_body);
    cyc_builder.arena.push_inductive_block(
        vec![InductiveInfo {
            name: ind_n,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([ind_n]),
            ctors: Box::new([ctor_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: ctor_n,
            level_params: Box::new([]),
            ty: ctor_ty,
            indep_ind: ind_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: rec_n,
            level_params: Box::new([u]),
            ty: rec_ty,
            all: Box::new([ind_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: ctor_n,
                nfields: 1,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    let (cyc_sess_res, _) = V2Session::from_arena(&cyc_builder.arena, cfg);
    let mut cyc_sess = cyc_sess_res.expect("acyclic base with CycInd verifies");

    // Upgrade `ReviewTruthMono` to reference `CycInd`, closing `ReviewTruthMono -> CycInd (unit) -> ReviewTruthMono`.
    let ignore_ind = cyc_builder.lam(&[prop], intro_c);
    let cyc_upgrade_val = cyc_builder.app(ignore_ind, &[ind_c]);
    cyc_builder.arena.decls[rev_idx] = Decl::Theorem {
        name: review_n,
        level_params: Box::new([]),
        ty: true_c,
        val: cyc_upgrade_val,
        all: Box::new([review_n]),
    };
    let (cyc_out, _) = cyc_sess.check_delta(&cyc_builder.arena, 2, &[], &[rev_idx]);
    assert!(
        matches!(cyc_out, KernelOutcome::Rejected(ref e) if e.code == "CYCLIC_DECL"),
        "external cycle through inductive constructor must be rejected with CYCLIC_DECL, got {cyc_out:?}"
    );
}

#[test]
fn incremental_upgraded_base_theorem_unfolded_by_delta_and_ordering_parity() {
    use fast_lean_kernel::kernel::decl::{
        topo_sort_arena_range_with_upgrades, topo_sort_olean_arena,
    };
    use fast_lean_kernel::kernel::V2Session;

    let mut b = Builder::new();
    let prop = b.sort(LevelId::ZERO);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);

    let (true_n, intro_n) = b.add_true();
    let true_c = b.cnst(true_n, &[]);
    let intro_c = b.cnst(intro_n, &[]);

    // Base Prop-structure `Box : Prop` with single ctor `Box.mk : True -> Box`.
    let box_n = b.name(&["Box"]);
    let box_mk_n = b.name(&["Box", "mk"]);
    let box_rec_n = b.name(&["Box", "rec"]);
    let box_c = b.cnst(box_n, &[]);
    let box_mk_c = b.cnst(box_mk_n, &[]);
    let box_mk_ty = b.pi(&[true_c], box_c);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let mot_ty = b.pi(&[box_c], sort_u);
    let mk_b0 = b.app(box_mk_c, &[b0]);
    let minor_ret = b.app(b1, &[mk_b0]);
    let minor_ty = b.pi(&[true_c], minor_ret);
    let rec_ret = b.app(b2, &[b0]);
    let rec_ty = b.pi(&[mot_ty, minor_ty, box_c], rec_ret);
    let rhs_body = b.app(b1, &[b0]);
    let rhs = b.lam(&[mot_ty, minor_ty, true_c], rhs_body);
    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: box_n,
            level_params: Box::new([]),
            ty: prop,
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
            ty: box_mk_ty,
            indep_ind: box_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: box_rec_n,
            level_params: Box::new([u]),
            ty: rec_ty,
            all: Box::new([box_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: box_mk_n,
                nfields: 1,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Base axiom `h_base : Box` and non-upgraded base wrapper `def wrap_h : Box := h_base`.
    let h_base_n = b.name(&["h_base"]);
    let h_base_c = b.cnst(h_base_n, &[]);
    let h_base_did = b.arena.push_decl(Decl::Axiom {
        name: h_base_n,
        level_params: Box::new([]),
        ty: box_c,
        is_unsafe: false,
    });
    let h_base_idx = h_base_did.0 as usize;

    let wrap_h_n = b.name(&["wrap_h"]);
    let wrap_h_c = b.cnst(wrap_h_n, &[]);
    b.arena.push_decl(Decl::Definition {
        name: wrap_h_n,
        level_params: Box::new([]),
        ty: box_c,
        val: h_base_c,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([wrap_h_n]),
    });

    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::OleanLibrary,
        cache_shard_limit: 64,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let (sess_res, _) = V2Session::from_arena(&b.arena, cfg);
    let mut session = sess_res.expect("base with Box + h_base + wrap_h verifies");
    let base_ckpt = b.arena.checkpoint();
    let orig_h_base = b.arena.decls[h_base_idx].clone();

    // Delta in REVERSE order:
    //   base+0: `delta_use` projects `Box` through `wrap_h -> h_base -> Box.mk delta_dep`
    //   base+1: `delta_dep : True := True.intro`
    let delta_dep_n = b.name(&["delta_dep"]);
    let delta_dep_c = b.cnst(delta_dep_n, &[]);
    let delta_use_n = b.name(&["delta_use"]);
    let proj_wrap = b.arena.intern_proj(box_n, 0, wrap_h_c);
    b.arena.push_decl(Decl::Theorem {
        name: delta_use_n,
        level_params: Box::new([]),
        ty: true_c,
        val: proj_wrap,
        all: Box::new([delta_use_n]),
    });
    b.arena.push_decl(Decl::Theorem {
        name: delta_dep_n,
        level_params: Box::new([]),
        ty: true_c,
        val: intro_c,
        all: Box::new([delta_dep_n]),
    });

    // Upgrade `h_base` in-place to `theorem h_base : Box := Box.mk delta_dep`.
    let upgraded_val = b.app(box_mk_c, &[delta_dep_c]);
    b.arena.decls[h_base_idx] = Decl::Theorem {
        name: h_base_n,
        level_params: Box::new([]),
        ty: box_c,
        val: upgraded_val,
        all: Box::new([h_base_n]),
    };

    // Upgrade-aware range topo-sort must reorder `delta_dep` BEFORE `delta_use` despite the
    // dependency flowing through base `wrap_h -> upgraded h_base -> delta_dep`.
    topo_sort_arena_range_with_upgrades(&mut b.arena, base_ckpt.decls_len, &[h_base_idx])
        .expect("topo_sort_arena_range_with_upgrades succeeds");
    assert_eq!(
        b.arena.decls[base_ckpt.decls_len].name(),
        delta_dep_n,
        "delta_dep must be ordered before delta_use through wrap_h -> h_base"
    );
    assert_eq!(b.arena.decls[base_ckpt.decls_len + 1].name(), delta_use_n);

    let (inc_out, _) = session.check_delta(&b.arena, 2, &[], &[h_base_idx]);
    assert!(
        matches!(inc_out, KernelOutcome::Accepted),
        "incremental check_delta must accept delta unfolding upgraded base theorem, got {inc_out:?}"
    );

    // Roll back and verify an ill-typed upgraded base theorem is rejected BEFORE any dependent
    // delta declaration executes or unfolds it.
    session.rollback_delta();
    b.arena.decls[h_base_idx] = orig_h_base;
    b.arena.rollback(base_ckpt);

    let bad_delta_n = b.name(&["bad_delta_consumer"]);
    let proj_wrap2 = b.arena.intern_proj(box_n, 0, wrap_h_c);
    // Consumer references `wrap_h` (hence `h_base`) and also has an intentional type mismatch (`prop`).
    b.arena.push_decl(Decl::Theorem {
        name: bad_delta_n,
        level_params: Box::new([]),
        ty: prop,
        val: proj_wrap2,
        all: Box::new([bad_delta_n]),
    });
    // Upgrade `h_base` with a well-scoped but ill-typed proof (`val = prop : Type 0`, expected `Box`).
    b.arena.decls[h_base_idx] = Decl::Theorem {
        name: h_base_n,
        level_params: Box::new([]),
        ty: box_c,
        val: prop,
        all: Box::new([h_base_n]),
    };
    let (bad_out, _) = session.check_delta(&b.arena, 2, &[], &[h_base_idx]);
    assert!(
        matches!(bad_out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH" && e.detail.contains("h_base")),
        "ill-typed upgraded base theorem must fail before dependent delta runs, got {bad_out:?}"
    );

    // Full-arena parity check on the valid upgraded arena (`topo_sort_olean_arena + check_arena_with_config`).
    session.rollback_delta();
    b.arena.decls[h_base_idx] = Decl::Theorem {
        name: h_base_n,
        level_params: Box::new([]),
        ty: box_c,
        val: b.app(box_mk_c, &[intro_c]),
        all: Box::new([h_base_n]),
    };
    b.arena.rollback(base_ckpt);
    let delta_dep_n2 = b.name(&["delta_dep_full"]);
    let delta_dep_c2 = b.cnst(delta_dep_n2, &[]);
    let delta_use_n2 = b.name(&["delta_use_full"]);
    let proj_wrap_full = b.arena.intern_proj(box_n, 0, wrap_h_c);
    b.arena.push_decl(Decl::Theorem {
        name: delta_use_n2,
        level_params: Box::new([]),
        ty: true_c,
        val: proj_wrap_full,
        all: Box::new([delta_use_n2]),
    });
    b.arena.push_decl(Decl::Theorem {
        name: delta_dep_n2,
        level_params: Box::new([]),
        ty: true_c,
        val: intro_c,
        all: Box::new([delta_dep_n2]),
    });
    let full_upgraded_val = b.app(box_mk_c, &[delta_dep_c2]);
    b.arena.decls[h_base_idx] = Decl::Theorem {
        name: h_base_n,
        level_params: Box::new([]),
        ty: box_c,
        val: full_upgraded_val,
        all: Box::new([h_base_n]),
    };
    topo_sort_olean_arena(&mut b.arena).expect("full topo sort succeeds");
    let (full_out, _) = check_arena_with_config(&b.arena, cfg);
    assert!(
        matches!(full_out, KernelOutcome::Accepted),
        "full check must accept upgraded arena, got {full_out:?}"
    );
}

#[test]
fn repro_int32_min_value_div_neg_one() {
    let mut b = Builder::new();
    let (true_n, true_intro) = b.add_true();
    let (eq_n, eq_refl) = b.add_eq();
    let (nat_n, nat_zero, nat_succ, nat_rec) = b.add_nat();

    let l0 = LevelId::ZERO;
    let l1 = b.l_succ(l0);
    let type0 = b.type0();
    let true_c = b.cnst(true_n, &[]);
    let true_intro_c = b.cnst(true_intro, &[]);
    let nat_c = b.cnst(nat_n, &[]);
    let zero_c = b.cnst(nat_zero, &[]);
    let succ_c = b.cnst(nat_succ, &[]);
    let nat_rec_1 = b.cnst(nat_rec, &[l1]);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);

    // Bool inductive
    let bool_n = b.name(&["Bool"]);
    let bool_false = b.name(&["Bool", "false"]);
    let bool_true = b.name(&["Bool", "true"]);
    let bool_rec = b.name(&["Bool", "rec"]);
    let bool_c = b.cnst(bool_n, &[]);
    let false_c = b.cnst(bool_false, &[]);
    let btrue_c = b.cnst(bool_true, &[]);
    let u_name = b.name(&["u"]);
    let lu = b.l_param(u_name);
    {
        let sort_u = b.sort(lu);
        let mot = b.pi(&[bool_c], sort_u);
        let mf = b.app(b0, &[false_c]);
        let mt = b.app(b1, &[btrue_c]);
        let ret = b.app(b3, &[b0]);
        let rec_ty = b.pi(&[mot, mf, mt, bool_c], ret);
        let rhs_f = b.lam(&[mot, mf, mt], b1);
        let rhs_t = b.lam(&[mot, mf, mt], b0);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: bool_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([bool_n]),
                ctors: Box::new([bool_false, bool_true]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: bool_false,
                    level_params: Box::new([]),
                    ty: bool_c,
                    indep_ind: bool_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: bool_true,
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
                name: bool_rec,
                level_params: Box::new([u_name]),
                ty: rec_ty,
                all: Box::new([bool_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: bool_false,
                        nfields: 0,
                        rhs: rhs_f,
                    },
                    RecursorRule {
                        ctor: bool_true,
                        nfields: 0,
                        rhs: rhs_t,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
    }

    let trivial_proof = b.name(&["trivialProof"]);
    b.arena.push_decl(Decl::Theorem {
        name: trivial_proof,
        level_params: Box::new([]),
        ty: true_c,
        val: true_intro_c,
        all: Box::new([trivial_proof]),
    });
    let trivial_proof_c = b.cnst(trivial_proof, &[]);

    // Native Nat operations with real Peano Nat.rec bodies (so fallback to DeltaUnfold blows up on 2^31)
    let lit0 = b.arena.intern_nat_u64(0);
    let lit1 = b.arena.intern_nat_u64(1);
    let lit2 = b.arena.intern_nat_u64(2);
    let lit32 = b.arena.intern_nat_u64(32);
    let lit_2p31 = b.arena.intern_nat_u64(2_147_483_648);
    let lit_2p31_m1 = b.arena.intern_nat_u64(2_147_483_647);

    let nat_mot = b.lam(&[nat_c], nat_c);
    let fn_nat1 = b.pi(&[nat_c], nat_c);
    let fn_nat2 = b.pi(&[nat_c, nat_c], nat_c);
    let fn_nat2_bool = b.pi(&[nat_c, nat_c], bool_c);
    let bool_mot = b.lam(&[nat_c], bool_c);
    let keep_ih = b.lam(&[nat_c, nat_c], b0);
    let succ_b0 = b.app(succ_c, &[b0]);
    let add_step = b.lam(&[nat_c, nat_c], succ_b0);

    // Nat.pred via Nat.rec
    let nat_pred = b.name(&["Nat", "pred"]);
    let pred_step = b.lam(&[nat_c, nat_c], b1);
    let pred_body = b.app(nat_rec_1, &[nat_mot, zero_c, pred_step, b0]);
    let pred_val = b.lam(&[nat_c], pred_body);
    b.arena.push_decl(Decl::Definition {
        name: nat_pred,
        level_params: Box::new([]),
        ty: fn_nat1,
        val: pred_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_pred]),
    });
    let nat_pred_c = b.cnst(nat_pred, &[]);

    let nat_add = b.name(&["Nat", "add"]);
    let add_body = b.app(nat_rec_1, &[nat_mot, b1, add_step, b0]);
    let add_val = b.lam(&[nat_c, nat_c], add_body);
    b.arena.push_decl(Decl::Definition {
        name: nat_add,
        level_params: Box::new([]),
        ty: fn_nat2,
        val: add_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_add]),
    });
    let nat_add_c = b.cnst(nat_add, &[]);

    // Nat.sub via Nat.rec (b iterations of pred)
    let nat_sub = b.name(&["Nat", "sub"]);
    let pred_b0 = b.app(nat_pred_c, &[b0]);
    let sub_step = b.lam(&[nat_c, nat_c], pred_b0);
    let sub_body = b.app(nat_rec_1, &[nat_mot, b1, sub_step, b0]);
    let sub_val = b.lam(&[nat_c, nat_c], sub_body);
    b.arena.push_decl(Decl::Definition {
        name: nat_sub,
        level_params: Box::new([]),
        ty: fn_nat2,
        val: sub_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_sub]),
    });
    let nat_sub_c = b.cnst(nat_sub, &[]);

    let nat_mul = b.name(&["Nat", "mul"]);
    let mul_step_body = b.app(nat_add_c, &[b0, b3]);
    let mul_step = b.lam(&[nat_c, nat_c], mul_step_body);
    let mul_body = b.app(nat_rec_1, &[nat_mot, zero_c, mul_step, b0]);
    let mul_val = b.lam(&[nat_c, nat_c], mul_body);
    b.arena.push_decl(Decl::Definition {
        name: nat_mul,
        level_params: Box::new([]),
        ty: fn_nat2,
        val: mul_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_mul]),
    });
    let nat_mul_c = b.cnst(nat_mul, &[]);

    let nat_pow = b.name(&["Nat", "pow"]);
    let pow_step_body = b.app(nat_mul_c, &[b0, b3]);
    let pow_step = b.lam(&[nat_c, nat_c], pow_step_body);
    let pow_body = b.app(nat_rec_1, &[nat_mot, lit1, pow_step, b0]);
    let pow_val = b.lam(&[nat_c, nat_c], pow_body);
    b.arena.push_decl(Decl::Definition {
        name: nat_pow,
        level_params: Box::new([]),
        ty: fn_nat2,
        val: pow_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_pow]),
    });
    let nat_pow_c = b.cnst(nat_pow, &[]);

    // Canonical Nat.ble, Nat.beq, Nat.div, Nat.mod (certified by prim_cert)
    let bool_rec_1 = b.cnst(bool_rec, &[l1]);
    let b4 = b.bvar(4);
    let nat_to_bool = b.pi(&[nat_c], bool_c);
    let cmp_mot = b.lam(&[nat_c], nat_to_bool);
    let ih_b1 = b.app(b3, &[b1]);
    let cmp_inner_step = b.lam(&[nat_c, bool_c], ih_b1);
    let cmp_inner = b.app(nat_rec_1, &[bool_mot, false_c, cmp_inner_step, b0]);
    let cmp_step = b.lam(&[nat_c, nat_to_bool, nat_c], cmp_inner);
    let nat_ble = b.name(&["Nat", "ble"]);
    let ble_z = b.lam(&[nat_c], btrue_c);
    let ble_body = b.app(nat_rec_1, &[cmp_mot, ble_z, cmp_step, b1, b0]);
    let ble_val = b.lam(&[nat_c, nat_c], ble_body);
    b.arena.push_decl(Decl::Definition {
        name: nat_ble,
        level_params: Box::new([]),
        ty: fn_nat2_bool,
        val: ble_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_ble]),
    });
    let nat_ble_c = b.cnst(nat_ble, &[]);

    let nat_beq = b.name(&["Nat", "beq"]);
    let beq_z_step = b.lam(&[nat_c, bool_c], false_c);
    let beq_z_inner = b.app(nat_rec_1, &[bool_mot, btrue_c, beq_z_step, b0]);
    let beq_z = b.lam(&[nat_c], beq_z_inner);
    let beq_body = b.app(nat_rec_1, &[cmp_mot, beq_z, cmp_step, b1, b0]);
    let beq_val = b.lam(&[nat_c, nat_c], beq_body);
    b.arena.push_decl(Decl::Definition {
        name: nat_beq,
        level_params: Box::new([]),
        ty: fn_nat2_bool,
        val: beq_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_beq]),
    });
    let nat_beq_c = b.cnst(nat_beq, &[]);

    let _ = keep_ih;
    let divmod_mot = b.lam(&[nat_c], fn_nat1);
    let nat_mot_bool = b.lam(&[bool_c], nat_c);
    let succ_bp = b.app(succ_c, &[b4]);
    let dm_cond = b.app(nat_ble_c, &[succ_bp, b0]);
    let dm_sub = b.app(nat_sub_c, &[b0, succ_bp]);
    let dm_rc = b.app(b1, &[dm_sub]);
    let succ_b3 = b.app(succ_c, &[b3]);
    let ble_b3_0 = b.app(nat_ble_c, &[b3, lit0]);
    let stuck_succ_b3 = b.app(bool_rec_1, &[nat_mot_bool, succ_b3, succ_b3, ble_b3_0]);

    let nat_div = b.name(&["Nat", "div"]);
    let div_true_br = b.app(succ_c, &[dm_rc]);
    let div_br = b.app(bool_rec_1, &[nat_mot_bool, lit0, div_true_br, dm_cond]);
    let div_step = b.lam(&[nat_c, fn_nat1, nat_c], div_br);
    let div_mz = b.lam(&[nat_c], lit0);
    let div_inner = b.app(
        nat_rec_1,
        &[divmod_mot, div_mz, div_step, stuck_succ_b3, b3],
    );
    let div_outer_step = b.lam(&[nat_c, nat_c], div_inner);
    let div_outer = b.app(nat_rec_1, &[nat_mot, lit0, div_outer_step, b0]);
    let div_val = b.lam(&[nat_c, nat_c], div_outer);
    b.arena.push_decl(Decl::Definition {
        name: nat_div,
        level_params: Box::new([]),
        ty: fn_nat2,
        val: div_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_div]),
    });
    let nat_div_c = b.cnst(nat_div, &[]);

    let nat_mod = b.name(&["Nat", "mod"]);
    let mod_br = b.app(bool_rec_1, &[nat_mot_bool, b0, dm_rc, dm_cond]);
    let mod_step = b.lam(&[nat_c, fn_nat1, nat_c], mod_br);
    let mod_mz = b.lam(&[nat_c], b0);
    let mod_inner = b.app(
        nat_rec_1,
        &[divmod_mot, mod_mz, mod_step, stuck_succ_b3, b3],
    );
    let mod_outer_step = b.lam(&[nat_c, nat_c], mod_inner);
    let mod_outer = b.app(nat_rec_1, &[nat_mot, b1, mod_outer_step, b0]);
    let mod_val = b.lam(&[nat_c, nat_c], mod_outer);
    b.arena.push_decl(Decl::Definition {
        name: nat_mod,
        level_params: Box::new([]),
        ty: fn_nat2,
        val: mod_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_mod]),
    });
    let nat_mod_c = b.cnst(nat_mod, &[]);

    // Fin (n : Nat) | mk (val : Nat) (isLt : True) : Fin n
    let fin_n = b.name(&["Fin"]);
    let fin_mk = b.name(&["Fin", "mk"]);
    let fin_rec = b.name(&["Fin", "rec"]);
    let fin_c = b.cnst(fin_n, &[]);
    let fin_mk_c = b.cnst(fin_mk, &[]);
    {
        let sort_u = b.sort(lu);
        let fin_b2 = b.app(fin_c, &[b2]);
        let fin_b0 = b.app(fin_c, &[b0]);
        let mk_ty = b.pi(&[nat_c, nat_c, true_c], fin_b2);
        let mot = b.pi(&[fin_b0], sort_u);
        let mk_210 = b.app(fin_mk_c, &[b3, b1, b0]);
        let minor_ret = b.app(b2, &[mk_210]);
        let minor = b.pi(&[nat_c, true_c], minor_ret);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[nat_c, mot, minor, fin_b2], rec_ret);
        let rhs_body = b.app(b2, &[b1, b0]);
        let rhs = b.lam(&[nat_c, mot, minor, nat_c, true_c], rhs_body);
        let fin_ind_ty = b.pi(&[nat_c], type0);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: fin_n,
                level_params: Box::new([]),
                ty: fin_ind_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([fin_n]),
                ctors: Box::new([fin_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: fin_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: fin_n,
                cidx: 0,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: fin_rec,
                level_params: Box::new([u_name]),
                ty: rec_ty,
                all: Box::new([fin_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: fin_mk,
                    nfields: 2,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
    }

    // Fin.ofNat (n a : Nat) : Fin n := Fin.mk n (Nat.mod a n) trivialProof
    let fin_of_nat = b.name(&["Fin", "ofNat"]);
    let fin_b1 = b.app(fin_c, &[b1]);
    let fin_of_nat_ty = b.pi(&[nat_c, nat_c], fin_b1);
    let mod_b0_b1 = b.app(nat_mod_c, &[b0, b1]);
    let fin_of_nat_body = b.app(fin_mk_c, &[b1, mod_b0_b1, trivial_proof_c]);
    let fin_of_nat_val = b.lam(&[nat_c, nat_c], fin_of_nat_body);
    b.arena.push_decl(Decl::Definition {
        name: fin_of_nat,
        level_params: Box::new([]),
        ty: fin_of_nat_ty,
        val: fin_of_nat_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([fin_of_nat]),
    });
    let fin_of_nat_c = b.cnst(fin_of_nat, &[]);

    // BitVec (w : Nat) | ofFin (toFin : Fin (Nat.pow 2 w)) : BitVec w
    let bv_n = b.name(&["BitVec"]);
    let bv_mk = b.name(&["BitVec", "ofFin"]);
    let bv_rec = b.name(&["BitVec", "rec"]);
    let bv_c = b.cnst(bv_n, &[]);
    let bv_mk_c = b.cnst(bv_mk, &[]);
    let bv_b0 = b.app(bv_c, &[b0]);
    let bv_b1 = b.app(bv_c, &[b1]);
    let bv_b2 = b.app(bv_c, &[b2]);
    {
        let sort_u = b.sort(lu);
        let fin_2pw = |b: &mut Builder, w: ExprId| -> ExprId {
            let p = b.app(nat_pow_c, &[lit2, w]);
            b.app(fin_c, &[p])
        };
        let f_b0 = fin_2pw(&mut b, b0);
        let f_b1 = fin_2pw(&mut b, b1);
        let f_b2 = fin_2pw(&mut b, b2);
        let mk_ty = b.pi(&[nat_c, f_b0], bv_b1);
        let mot = b.pi(&[bv_b0], sort_u);
        let mk_10 = b.app(bv_mk_c, &[b2, b0]);
        let minor_ret = b.app(b1, &[mk_10]);
        let minor = b.pi(&[f_b1], minor_ret);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[nat_c, mot, minor, bv_b2], rec_ret);
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(&[nat_c, mot, minor, f_b2], rhs_body);
        let bv_ind_ty = b.pi(&[nat_c], type0);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: bv_n,
                level_params: Box::new([]),
                ty: bv_ind_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([bv_n]),
                ctors: Box::new([bv_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: bv_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: bv_n,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: bv_rec,
                level_params: Box::new([u_name]),
                ty: rec_ty,
                all: Box::new([bv_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: bv_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
    }

    // BitVec.toNat (w : Nat) (x : BitVec w) : Nat := (x.toFin).val
    let bv_tonat = b.name(&["BitVec", "toNat"]);
    let proj_bv0 = b.arena.intern_proj(bv_n, 0, b0);
    let proj_fin0 = b.arena.intern_proj(fin_n, 0, proj_bv0);
    let bv_tonat_ty = b.pi(&[nat_c, bv_b0], nat_c);
    let bv_tonat_val = b.lam(&[nat_c, bv_b0], proj_fin0);
    b.arena.push_decl(Decl::Definition {
        name: bv_tonat,
        level_params: Box::new([]),
        ty: bv_tonat_ty,
        val: bv_tonat_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([bv_tonat]),
    });
    let bv_tonat_c = b.cnst(bv_tonat, &[]);

    // BitVec.ofNat (w n : Nat) : BitVec w := BitVec.ofFin w (Fin.ofNat (Nat.pow 2 w) n)
    let bv_of_nat = b.name(&["BitVec", "ofNat"]);
    let pow_2_b1 = b.app(nat_pow_c, &[lit2, b1]);
    let bv_of_nat_ty = b.pi(&[nat_c, nat_c], bv_b1);
    let fin_pow2_b0 = b.app(fin_of_nat_c, &[pow_2_b1, b0]);
    let bv_of_nat_body = b.app(bv_mk_c, &[b1, fin_pow2_b0]);
    let bv_of_nat_val = b.lam(&[nat_c, nat_c], bv_of_nat_body);
    b.arena.push_decl(Decl::Definition {
        name: bv_of_nat,
        level_params: Box::new([]),
        ty: bv_of_nat_ty,
        val: bv_of_nat_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([bv_of_nat]),
    });
    let bv_of_nat_c = b.cnst(bv_of_nat, &[]);

    // BitVec.neg (w : Nat) (x : BitVec w) : BitVec w := BitVec.ofNat w (Nat.sub (Nat.pow 2 w) (BitVec.toNat w x))
    let bv_neg = b.name(&["BitVec", "neg"]);
    let bv_neg_ty = b.pi(&[nat_c, bv_b0], bv_b1);
    let tonat_10 = b.app(bv_tonat_c, &[b1, b0]);
    let sub_neg = b.app(nat_sub_c, &[pow_2_b1, tonat_10]);
    let bv_neg_body = b.app(bv_of_nat_c, &[b1, sub_neg]);
    let bv_neg_val = b.lam(&[nat_c, bv_b0], bv_neg_body);
    b.arena.push_decl(Decl::Definition {
        name: bv_neg,
        level_params: Box::new([]),
        ty: bv_neg_ty,
        val: bv_neg_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([bv_neg]),
    });
    let bv_neg_c = b.cnst(bv_neg, &[]);

    // BitVec.udiv (w : Nat) (x y : BitVec w) : BitVec w := BitVec.ofNat w (Nat.div (BitVec.toNat w x) (BitVec.toNat w y))
    let bv_udiv = b.name(&["BitVec", "udiv"]);
    let bv_udiv_ty = b.pi(&[nat_c, bv_b0, bv_b1], bv_b2);
    let tonat_21 = b.app(bv_tonat_c, &[b2, b1]);
    let tonat_20 = b.app(bv_tonat_c, &[b2, b0]);
    let div_x_y = b.app(nat_div_c, &[tonat_21, tonat_20]);
    let bv_udiv_body = b.app(bv_of_nat_c, &[b2, div_x_y]);
    let bv_udiv_val = b.lam(&[nat_c, bv_b0, bv_b1], bv_udiv_body);
    b.arena.push_decl(Decl::Definition {
        name: bv_udiv,
        level_params: Box::new([]),
        ty: bv_udiv_ty,
        val: bv_udiv_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([bv_udiv]),
    });
    let bv_udiv_c = b.cnst(bv_udiv, &[]);

    // BitVec.sdiv (w : Nat) (x y : BitVec w) : BitVec w
    // simplified msb check: Nat.ble (Nat.pow 2 31) (BitVec.toNat w x)
    let bv_sdiv = b.name(&["BitVec", "sdiv"]);
    let bool_rec_bv = b.cnst(bool_rec, &[l1]);
    let bv_b3 = b.app(bv_c, &[b3]);
    let bv_sdiv_val = {
        let mot = b.lam(&[bool_c], bv_b3);
        let neg_x = b.app(bv_neg_c, &[b2, b1]);
        let neg_y = b.app(bv_neg_c, &[b2, b0]);
        let pos_pos = b.app(bv_udiv_c, &[b2, b1, b0]);
        let udiv_x_ny = b.app(bv_udiv_c, &[b2, b1, neg_y]);
        let pos_neg = b.app(bv_neg_c, &[b2, udiv_x_ny]);
        let udiv_nx_y = b.app(bv_udiv_c, &[b2, neg_x, b0]);
        let neg_pos = b.app(bv_neg_c, &[b2, udiv_nx_y]);
        let neg_neg = b.app(bv_udiv_c, &[b2, neg_x, neg_y]);
        let msb_y = b.app(nat_ble_c, &[lit_2p31, tonat_20]);
        let msb_x = b.app(nat_ble_c, &[lit_2p31, tonat_21]);
        let if_y_f = b.app(bool_rec_bv, &[mot, pos_pos, pos_neg, msb_y]);
        let if_y_t = b.app(bool_rec_bv, &[mot, neg_pos, neg_neg, msb_y]);
        let body = b.app(bool_rec_bv, &[mot, if_y_f, if_y_t, msb_x]);
        b.lam(&[nat_c, bv_b0, bv_b1], body)
    };
    b.arena.push_decl(Decl::Definition {
        name: bv_sdiv,
        level_params: Box::new([]),
        ty: bv_udiv_ty,
        val: bv_sdiv_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([bv_sdiv]),
    });
    let bv_sdiv_c = b.cnst(bv_sdiv, &[]);

    // Int inductive + Int.tdiv
    let int_n = b.name(&["Int"]);
    let int_ofnat = b.name(&["Int", "ofNat"]);
    let int_negsucc = b.name(&["Int", "negSucc"]);
    let int_rec = b.name(&["Int", "rec"]);
    let int_c = b.cnst(int_n, &[]);
    let int_ofnat_c = b.cnst(int_ofnat, &[]);
    let int_negsucc_c = b.cnst(int_negsucc, &[]);
    {
        let fn_nat_int = b.pi(&[nat_c], int_c);
        let sort_u = b.sort(lu);
        let mot = b.pi(&[int_c], sort_u);
        let ofnat_0 = b.app(int_ofnat_c, &[b0]);
        let m0_ret = b.app(b1, &[ofnat_0]);
        let m0 = b.pi(&[nat_c], m0_ret);
        let negsucc_0 = b.app(int_negsucc_c, &[b0]);
        let m1_ret = b.app(b2, &[negsucc_0]);
        let m1 = b.pi(&[nat_c], m1_ret);
        let rec_ret = b.app(b3, &[b0]);
        let rec_ty = b.pi(&[mot, m0, m1, int_c], rec_ret);
        let rhs0_body = b.app(b2, &[b0]);
        let rhs0 = b.lam(&[mot, m0, m1, nat_c], rhs0_body);
        let rhs1_body = b.app(b1, &[b0]);
        let rhs1 = b.lam(&[mot, m0, m1, nat_c], rhs1_body);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: int_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([int_n]),
                ctors: Box::new([int_ofnat, int_negsucc]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: int_ofnat,
                    level_params: Box::new([]),
                    ty: fn_nat_int,
                    indep_ind: int_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: int_negsucc,
                    level_params: Box::new([]),
                    ty: fn_nat_int,
                    indep_ind: int_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: int_rec,
                level_params: Box::new([u_name]),
                ty: rec_ty,
                all: Box::new([int_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: int_ofnat,
                        nfields: 1,
                        rhs: rhs0,
                    },
                    RecursorRule {
                        ctor: int_negsucc,
                        nfields: 1,
                        rhs: rhs1,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
    }

    // Int32 | ofBitVec (toBitVec : BitVec 32) : Int32
    let i32_n = b.name(&["Int32"]);
    let i32_mk = b.name(&["Int32", "ofBitVec"]);
    let i32_rec = b.name(&["Int32", "rec"]);
    let i32_c = b.cnst(i32_n, &[]);
    let i32_mk_c = b.cnst(i32_mk, &[]);
    let bv32 = b.app(bv_c, &[lit32]);
    {
        let sort_u = b.sort(lu);
        let mot = b.pi(&[i32_c], sort_u);
        let mk_0 = b.app(i32_mk_c, &[b0]);
        let minor_ret = b.app(b1, &[mk_0]);
        let minor = b.pi(&[bv32], minor_ret);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[mot, minor, i32_c], rec_ret);
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(&[mot, minor, bv32], rhs_body);
        let mk_ty = b.pi(&[bv32], i32_c);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: i32_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([i32_n]),
                ctors: Box::new([i32_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: i32_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: i32_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: i32_rec,
                level_params: Box::new([u_name]),
                ty: rec_ty,
                all: Box::new([i32_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: i32_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
    }

    let i32_min_n = b.name(&["Int32", "minValue"]);
    let bv_min_val = b.app(bv_of_nat_c, &[lit32, lit_2p31]);
    let i32_min_val = b.app(i32_mk_c, &[bv_min_val]);
    b.arena.push_decl(Decl::Definition {
        name: i32_min_n,
        level_params: Box::new([]),
        ty: i32_c,
        val: i32_min_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([i32_min_n]),
    });
    let i32_min_c = b.cnst(i32_min_n, &[]);

    let i32_of_nat = b.name(&["Int32", "ofNat"]);
    let bv_of_b0 = b.app(bv_of_nat_c, &[lit32, b0]);
    let i32_of_nat_body = b.app(i32_mk_c, &[bv_of_b0]);
    let i32_of_nat_val = b.lam(&[nat_c], i32_of_nat_body);
    let i32_of_nat_ty = b.pi(&[nat_c], i32_c);
    b.arena.push_decl(Decl::Definition {
        name: i32_of_nat,
        level_params: Box::new([]),
        ty: i32_of_nat_ty,
        val: i32_of_nat_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([i32_of_nat]),
    });
    let i32_of_nat_c = b.cnst(i32_of_nat, &[]);

    let i32_neg = b.name(&["Int32", "neg"]);
    let proj_i32_0 = b.arena.intern_proj(i32_n, 0, b0);
    let bv_neg_proj = b.app(bv_neg_c, &[lit32, proj_i32_0]);
    let i32_neg_body = b.app(i32_mk_c, &[bv_neg_proj]);
    let i32_neg_val = b.lam(&[i32_c], i32_neg_body);
    let i32_neg_ty = b.pi(&[i32_c], i32_c);
    b.arena.push_decl(Decl::Definition {
        name: i32_neg,
        level_params: Box::new([]),
        ty: i32_neg_ty,
        val: i32_neg_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([i32_neg]),
    });
    let i32_neg_c = b.cnst(i32_neg, &[]);

    let i32_div = b.name(&["Int32", "div"]);
    let proj_i32_b1 = b.arena.intern_proj(i32_n, 0, b1);
    let bv_sdiv_projs = b.app(bv_sdiv_c, &[lit32, proj_i32_b1, proj_i32_0]);
    let i32_div_body = b.app(i32_mk_c, &[bv_sdiv_projs]);
    let i32_div_val = b.lam(&[i32_c, i32_c], i32_div_body);
    let i32_div_ty = b.pi(&[i32_c, i32_c], i32_c);
    b.arena.push_decl(Decl::Definition {
        name: i32_div,
        level_params: Box::new([]),
        ty: i32_div_ty,
        val: i32_div_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([i32_div]),
    });
    let i32_div_c = b.cnst(i32_div, &[]);

    // Also Int32.ofInt / BitVec.ofInt
    let bv_of_int = b.name(&["BitVec", "ofInt"]);
    let int_rec_bv = b.cnst(int_rec, &[l1]);
    let bv_of_int_val = {
        let mot = b.lam(&[int_c], bv_b2);
        let of_b2_b0 = b.app(bv_of_nat_c, &[b2, b0]);
        let m0 = b.lam(&[nat_c], of_b2_b0);
        let succ_0 = b.app(succ_c, &[b0]);
        let of_b2_s0 = b.app(bv_of_nat_c, &[b2, succ_0]);
        let neg_s0 = b.app(bv_neg_c, &[b2, of_b2_s0]);
        let m1 = b.lam(&[nat_c], neg_s0);
        let body = b.app(int_rec_bv, &[mot, m0, m1, b0]);
        b.lam(&[nat_c, int_c], body)
    };
    let bv_of_int_ty = b.pi(&[nat_c, int_c], bv_b1);
    b.arena.push_decl(Decl::Definition {
        name: bv_of_int,
        level_params: Box::new([]),
        ty: bv_of_int_ty,
        val: bv_of_int_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([bv_of_int]),
    });
    let bv_of_int_c = b.cnst(bv_of_int, &[]);

    let i32_min_ofint = b.name(&["Int32", "minValue_ofInt"]);
    let ns_2p31_m1 = b.app(int_negsucc_c, &[lit_2p31_m1]);
    let bv_ofint_min = b.app(bv_of_int_c, &[lit32, ns_2p31_m1]);
    let i32_min_ofint_val = b.app(i32_mk_c, &[bv_ofint_min]);
    b.arena.push_decl(Decl::Definition {
        name: i32_min_ofint,
        level_params: Box::new([]),
        ty: i32_c,
        val: i32_min_ofint_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([i32_min_ofint]),
    });
    let i32_min_ofint_c = b.cnst(i32_min_ofint, &[]);

    let i32_one = b.app(i32_of_nat_c, &[lit1]);
    let neg1 = b.app(i32_neg_c, &[i32_one]);
    let thm1 = b.name(&["Int32", "minValue_div_neg_one"]);
    let lhs1 = b.app(i32_div_c, &[i32_min_c, neg1]);
    let ty1 = b.app(eq1, &[i32_c, lhs1, i32_min_c]);
    let val1 = b.app(refl1, &[i32_c, i32_min_c]);
    b.arena.push_decl(Decl::Theorem {
        name: thm1,
        level_params: Box::new([]),
        ty: ty1,
        val: val1,
        all: Box::new([thm1]),
    });

    let thm2 = b.name(&["Int32", "minValue_div_neg_one_ofInt"]);
    let lhs2 = b.app(i32_div_c, &[i32_min_ofint_c, neg1]);
    let ty2 = b.app(eq1, &[i32_c, lhs2, i32_min_ofint_c]);
    let val2 = b.app(refl1, &[i32_c, i32_min_ofint_c]);
    b.arena.push_decl(Decl::Theorem {
        name: thm2,
        level_params: Box::new([]),
        ty: ty2,
        val: val2,
        all: Box::new([thm2]),
    });

    let i32_tonat = b.name(&["Int32", "toNat"]);
    let i32_tonat_body = b.app(bv_tonat_c, &[lit32, proj_i32_0]);
    let i32_tonat_val = b.lam(&[i32_c], i32_tonat_body);
    let i32_tonat_ty = b.pi(&[i32_c], nat_c);
    b.arena.push_decl(Decl::Definition {
        name: i32_tonat,
        level_params: Box::new([]),
        ty: i32_tonat_ty,
        val: i32_tonat_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([i32_tonat]),
    });
    let i32_tonat_c = b.cnst(i32_tonat, &[]);

    let thm3 = b.name(&["Int32", "minValue_div_neg_one_decide"]);
    let lhs3_a = b.app(i32_tonat_c, &[lhs1]);
    let lhs3_b = b.app(i32_tonat_c, &[i32_min_c]);
    let lhs3 = b.app(nat_beq_c, &[lhs3_a, lhs3_b]);
    let ty3 = b.app(eq1, &[bool_c, lhs3, btrue_c]);
    let val3 = b.app(refl1, &[bool_c, btrue_c]);
    b.arena.push_decl(Decl::Theorem {
        name: thm3,
        level_params: Box::new([]),
        ty: ty3,
        val: val3,
        all: Box::new([thm3]),
    });

    // Canonical Nat.shiftLeft / Nat.shiftRight / Nat.land + Nat.casesOn + Int.negOfNat + LetE + non-ground RHS
    let nat_shl = b.name(&["Nat", "shiftLeft"]);
    let mul_2_b0 = b.app(nat_mul_c, &[lit2, b0]);
    let shl_step = b.lam(&[nat_c, nat_c], mul_2_b0);
    let shl_body = b.app(nat_rec_1, &[nat_mot, b1, shl_step, b0]);
    let shl_val = b.lam(&[nat_c, nat_c], shl_body);
    b.arena.push_decl(Decl::Definition {
        name: nat_shl,
        level_params: Box::new([]),
        ty: fn_nat2,
        val: shl_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_shl]),
    });
    let nat_shl_c = b.cnst(nat_shl, &[]);

    let nat_shr = b.name(&["Nat", "shiftRight"]);
    let div_b0_2 = b.app(nat_div_c, &[b0, lit2]);
    let shr_step = b.lam(&[nat_c, nat_c], div_b0_2);
    let shr_body = b.app(nat_rec_1, &[nat_mot, b1, shr_step, b0]);
    let shr_val = b.lam(&[nat_c, nat_c], shr_body);
    b.arena.push_decl(Decl::Definition {
        name: nat_shr,
        level_params: Box::new([]),
        ty: fn_nat2,
        val: shr_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_shr]),
    });
    let nat_shr_c = b.cnst(nat_shr, &[]);

    let nat_bw = b.name(&["Nat", "bitwise"]);
    let b2b2b = b.pi(&[bool_c, bool_c], bool_c);
    let pair_fn_ty = b.pi(&[nat_c, true_c, nat_c], nat_c);
    let pair_mot = b.lam(&[nat_c], pair_fn_ty);
    let bw_mz = b.lam(&[nat_c, true_c, nat_c], lit0);
    let b5 = b.bvar(5);
    let b7 = b.bvar(7);
    let b9 = b.bvar(9);
    let b11 = b.bvar(11);
    let f_ft = b.app(b7, &[false_c, btrue_c]);
    let br_m0 = b.app(bool_rec_1, &[nat_mot_bool, lit0, b0, f_ft]);
    let sm_ns = b.app(succ_c, &[b3]);
    let sn_ns = b.app(succ_c, &[b1]);
    let sm_d2 = b.app(nat_div_c, &[sm_ns, lit2]);
    let sn_d2 = b.app(nat_div_c, &[sn_ns, lit2]);
    let r_bw = b.app(b7, &[sm_d2, trivial_proof_c, sn_d2]);
    let r2_bw = b.app(nat_add_c, &[r_bw, r_bw]);
    let sr2_bw = b.app(succ_c, &[r2_bw]);
    let sm_m2 = b.app(nat_mod_c, &[sm_ns, lit2]);
    let sn_m2 = b.app(nat_mod_c, &[sn_ns, lit2]);
    let bm_bw = b.app(nat_beq_c, &[sm_m2, lit1]);
    let bn_bw = b.app(nat_beq_c, &[sn_m2, lit1]);
    let cond_bw = b.app(b11, &[bm_bw, bn_bw]);
    let br_ns_body = b.app(bool_rec_1, &[nat_mot_bool, r2_bw, sr2_bw, cond_bw]);
    let br_ns = b.lam(&[nat_c, nat_c], br_ns_body);
    let sm_ms = b.app(succ_c, &[b1]);
    let f_tf = b.app(b9, &[btrue_c, false_c]);
    let br_n0 = b.app(bool_rec_1, &[nat_mot_bool, lit0, sm_ms, f_tf]);
    let br_ms_inner = b.app(nat_rec_1, &[nat_mot, br_n0, br_ns, b2]);
    let br_ms = b.lam(&[nat_c, nat_c], br_ms_inner);
    let bw_ms_body = b.app(nat_rec_1, &[nat_mot, br_m0, br_ms, b2]);
    let bw_ms = b.lam(&[nat_c, pair_fn_ty, nat_c, true_c, nat_c], bw_ms_body);
    let succ_b1 = b.app(succ_c, &[b1]);
    let ble_b1_0 = b.app(nat_ble_c, &[b1, lit0]);
    let stuck_succ_b1 = b.app(bool_rec_1, &[nat_mot_bool, succ_b1, succ_b1, ble_b1_0]);
    let bw_body = b.app(
        nat_rec_1,
        &[
            pair_mot,
            bw_mz,
            bw_ms,
            stuck_succ_b1,
            b1,
            trivial_proof_c,
            b0,
        ],
    );
    let bw_val = b.lam(&[b2b2b, nat_c, nat_c], bw_body);
    let bw_ty = b.pi(&[b2b2b, nat_c, nat_c], nat_c);
    b.arena.push_decl(Decl::Definition {
        name: nat_bw,
        level_params: Box::new([]),
        ty: bw_ty,
        val: bw_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_bw]),
    });
    let nat_bw_c = b.cnst(nat_bw, &[]);

    let nat_land = b.name(&["Nat", "land"]);
    let bool_mot_bool = b.lam(&[bool_c], bool_c);
    let f_and_body = b.app(bool_rec_1, &[bool_mot_bool, false_c, b0, b1]);
    let f_and = b.lam(&[bool_c, bool_c], f_and_body);
    let land_body = b.app(nat_bw_c, &[f_and, b1, b0]);
    let land_val = b.lam(&[nat_c, nat_c], land_body);
    b.arena.push_decl(Decl::Definition {
        name: nat_land,
        level_params: Box::new([]),
        ty: fn_nat2,
        val: land_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([nat_land]),
    });
    let nat_land_c = b.cnst(nat_land, &[]);
    let _ = b5;

    // Int.negOfNat (k : Nat) : Int := Nat.rec (fun _ => Int) (Int.ofNat 0) (fun n _ => Int.negSucc n) k
    let int_neg_of_nat = b.name(&["Int", "negOfNat"]);
    let nat_rec_int = b.cnst(nat_rec, &[l1]);
    let int_mot = b.lam(&[nat_c], int_c);
    let int_zero = b.app(int_ofnat_c, &[lit0]);
    let negsucc_b1 = b.app(int_negsucc_c, &[b1]);
    let int_neg_step = b.lam(&[nat_c, int_c], negsucc_b1);
    let neg_of_nat_body = b.app(nat_rec_int, &[int_mot, int_zero, int_neg_step, b0]);
    let neg_of_nat_val = b.lam(&[nat_c], neg_of_nat_body);
    let fn_nat_to_int = b.pi(&[nat_c], int_c);
    b.arena.push_decl(Decl::Definition {
        name: int_neg_of_nat,
        level_params: Box::new([]),
        ty: fn_nat_to_int,
        val: neg_of_nat_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([int_neg_of_nat]),
    });
    let int_neg_of_nat_c = b.cnst(int_neg_of_nat, &[]);

    // BitVec.msbNat (w : Nat) (x : BitVec w) : Bool := Nat.beq (Nat.land (Nat.shiftRight (BitVec.toNat w x) (Nat.sub w 1)) 1) 1
    let bv_msb = b.name(&["BitVec", "msbNat"]);
    let sub_w_1 = b.app(nat_sub_c, &[b1, lit1]);
    let shr_x = b.app(nat_shr_c, &[tonat_10, sub_w_1]);
    let land_1 = b.app(nat_land_c, &[shr_x, lit1]);
    let msb_body = b.app(nat_beq_c, &[land_1, lit1]);
    let bv_msb_val = b.lam(&[nat_c, bv_b0], msb_body);
    let bv_msb_ty = b.pi(&[nat_c, bv_b0], bool_c);
    b.arena.push_decl(Decl::Definition {
        name: bv_msb,
        level_params: Box::new([]),
        ty: bv_msb_ty,
        val: bv_msb_val,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([bv_msb]),
    });
    let bv_msb_c = b.cnst(bv_msb, &[]);

    let lazy_true = b.name(&["lazyTrue"]);
    b.arena.push_decl(Decl::Definition {
        name: lazy_true,
        level_params: Box::new([]),
        ty: bool_c,
        val: btrue_c,
        hints: ReducibilityHints::Regular(0),
        safety: DefinitionSafety::Safe,
        all: Box::new([lazy_true]),
    });
    let lazy_true_c = b.cnst(lazy_true, &[]);

    // Theorem 4: LetE + Nat.shiftLeft + Int.negOfNat (Nat.casesOn) + non-ground RHS `lazyTrue`
    // Forces ContinueLazyDelta to pass `try_eval_native_nat_val_before_unfold` before unfolding `Nat.beq`.
    let let_n = b.name(&["w32"]);
    let let_shl = b.app(nat_shl_c, &[lit1, lit32]);
    let neg_2p31 = b.app(int_neg_of_nat_c, &[lit_2p31]);
    let bv_from_neg = b.app(bv_of_int_c, &[lit32, neg_2p31]);
    let msb_bv = b.app(bv_msb_c, &[b0, bv_from_neg]);
    let let_expr_body = b.arena.intern_let(let_n, nat_c, lit32, msb_bv, false);
    let mod_check = b.app(nat_mod_c, &[lit_2p31, let_shl]);
    let beq_left = b.app(nat_beq_c, &[mod_check, lit_2p31]);
    let thm4_lsb = b.app(nat_beq_c, &[lhs3_a, lit_2p31]);
    let thm4 = b.name(&["Int32", "minValue_tdiv_casesOn_non_ground"]);
    let ty4 = b.app(eq1, &[bool_c, beq_left, lazy_true_c]);
    let val4 = b.app(refl1, &[bool_c, lazy_true_c]);
    b.arena.push_decl(Decl::Theorem {
        name: thm4,
        level_params: Box::new([]),
        ty: ty4,
        val: val4,
        all: Box::new([thm4]),
    });
    let thm4_msb = b.name(&["Int32", "minValue_msb_casesOn_non_ground"]);
    let ty4_msb = b.app(eq1, &[bool_c, let_expr_body, lazy_true_c]);
    let val4_msb = b.app(refl1, &[bool_c, lazy_true_c]);
    b.arena.push_decl(Decl::Theorem {
        name: thm4_msb,
        level_params: Box::new([]),
        ty: ty4_msb,
        val: val4_msb,
        all: Box::new([thm4_msb]),
    });
    let thm4_tonat = b.name(&["Int32", "minValue_div_tonat_non_ground"]);
    let ty4_tonat = b.app(eq1, &[bool_c, thm4_lsb, lazy_true_c]);
    b.arena.push_decl(Decl::Theorem {
        name: thm4_tonat,
        level_params: Box::new([]),
        ty: ty4_tonat,
        val: val4_msb,
        all: Box::new([thm4_tonat]),
    });

    let arena = b.finish();
    let out = check_arena_parallel(&arena, 1);
    assert!(matches!(out, KernelOutcome::Accepted), "got {out:?}");

    // Negative check on the exact same environment: `Nat.beq (Int32.toNat (Int32.div minValue (-1))) 0 = lazyTrue`
    // must quickly reject without unfolding `Nat.beq`'s Peano `Nat.rec`.
    let mut b_bad = arena;
    let thm_bad = b_bad.intern_name_str(NameId::ANONYMOUS, "minValue_div_neg_one_bad");
    let bad_lhs = b_bad.intern_app(nat_beq_c, lhs3_a);
    let bad_lhs = b_bad.intern_app(bad_lhs, lit0);
    let bad_eq1 = b_bad.intern_app(eq1, bool_c);
    let bad_eq2 = b_bad.intern_app(bad_eq1, bad_lhs);
    let bad_ty = b_bad.intern_app(bad_eq2, lazy_true_c);
    b_bad.push_decl(Decl::Theorem {
        name: thm_bad,
        level_params: Box::new([]),
        ty: bad_ty,
        val: val4_msb,
        all: Box::new([thm_bad]),
    });
    let bad_out = check_arena_parallel(&b_bad, 1);
    assert!(
        matches!(bad_out, KernelOutcome::Rejected(_)),
        "wrong Int32 equality must be Rejected, got {bad_out:?}"
    );
}

#[test]
fn issue270_theorem_opacity_proof_irrelevance_and_k_like_end_to_end_parallel() {
    let build_base = || {
        let mut b = Builder::new();
        let prop = b.prop();
        let l1 = b.l_succ(LevelId::ZERO);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);

        let (true_n, intro_n) = b.add_true();
        let (eq_n, refl_n) = b.add_eq();
        let (nat_n, _zero_n, _succ_n, _nat_rec_n) = b.add_nat();
        let true_c = b.cnst(true_n, &[]);
        let intro_c = b.cnst(intro_n, &[]);
        let nat_c = b.cnst(nat_n, &[]);

        // `Box : Prop` with 1 Prop-field ctor `Box.mk : True -> Box` and `k: false` recursor
        // eliminating into `Sort u` (valid subsingleton large elimination).
        let box_n = b.name(&["Box"]);
        let box_mk_n = b.name(&["Box", "mk"]);
        let box_rec_n = b.name(&["Box", "rec"]);
        let box_c = b.cnst(box_n, &[]);
        let box_mk_c = b.cnst(box_mk_n, &[]);
        let box_mk_ty = b.pi(&[true_c], box_c);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let mot_ty = b.pi(&[box_c], sort_u);
        let mk_b0 = b.app(box_mk_c, &[b0]);
        let minor_ret = b.app(b1, &[mk_b0]);
        let minor_ty = b.pi(&[true_c], minor_ret);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[mot_ty, minor_ty, box_c], rec_ret);
        let rhs_body = b.app(b1, &[b0]);
        let rhs = b.lam(&[mot_ty, minor_ty, true_c], rhs_body);
        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: box_n,
                level_params: Box::new([]),
                ty: prop,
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
                ty: box_mk_ty,
                indep_ind: box_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: box_rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([box_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: box_mk_n,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let box_mk_intro = b.app(box_mk_c, &[intro_c]);
        let t_def_n = b.name(&["t_def"]);
        b.arena.push_decl(Decl::Definition {
            name: t_def_n,
            level_params: Box::new([]),
            ty: box_c,
            val: box_mk_intro,
            hints: ReducibilityHints::Regular(0),
            safety: DefinitionSafety::Safe,
            all: Box::new([t_def_n]),
        });
        let t_thm_n = b.name(&["t_thm"]);
        b.arena.push_decl(Decl::Theorem {
            name: t_thm_n,
            level_params: Box::new([]),
            ty: box_c,
            val: box_mk_intro,
            all: Box::new([t_thm_n]),
        });

        let t_opq_n = b.name(&["t_opaque"]);
        b.arena.push_decl(Decl::Opaque {
            name: t_opq_n,
            level_params: Box::new([]),
            ty: box_c,
            val: box_mk_intro,
            is_unsafe: false,
            all: Box::new([t_opq_n]),
        });

        let eq_0 = b.cnst(eq_n, &[LevelId::ZERO]);
        let refl_0 = b.cnst(refl_n, &[LevelId::ZERO]);
        let eq_1 = b.cnst(eq_n, &[l1]);
        let refl_1 = b.cnst(refl_n, &[l1]);
        let eq_rec_n = b.name(&["Eq", "rec"]);
        let eq_rec_1_1 = b.cnst(eq_rec_n, &[l1, l1]);
        let box_rec_1 = b.cnst(box_rec_n, &[l1]);
        let t_def_c = b.cnst(t_def_n, &[]);
        let t_thm_c = b.cnst(t_thm_n, &[]);
        let t_opq_c = b.cnst(t_opq_n, &[]);
        let lit0 = b.arena.intern_nat_u64(0);
        let lit42 = b.arena.intern_nat_u64(42);
        let mot_box_nat = b.lam(&[box_c], nat_c);
        let minor_42 = b.lam(&[true_c], lit42);

        // 1. Definition `t_def` DOES unfold, so `Box.rec (fun _ => Nat) (fun _ => 42) t_def = 42`.
        let rec_def = b.app(box_rec_1, &[mot_box_nat, minor_42, t_def_c]);
        let ok_def_ty = b.app(eq_1, &[nat_c, rec_def, lit42]);
        let ok_def_val = b.app(refl_1, &[nat_c, lit42]);
        let ok_def_n = b.name(&["ok_def_unfolds"]);
        b.arena.push_decl(Decl::Theorem {
            name: ok_def_n,
            level_params: Box::new([]),
            ty: ok_def_ty,
            val: ok_def_val,
            all: Box::new([ok_def_n]),
        });

        // 2. Proof irrelevance equates `t_thm` and `Box.mk True.intro` (and `t_def`) WITHOUT unfolding `t_thm`.
        let ok_irrel_ty = b.app(eq_0, &[box_c, t_thm_c, box_mk_intro]);
        let ok_irrel_val = b.app(refl_0, &[box_c, t_thm_c]);
        let ok_irrel_n = b.name(&["ok_proof_irrel"]);
        b.arena.push_decl(Decl::Theorem {
            name: ok_irrel_n,
            level_params: Box::new([]),
            ty: ok_irrel_ty,
            val: ok_irrel_val,
            all: Box::new([ok_irrel_n]),
        });

        // 3. K-like `Eq.rec` with a `Decl::Theorem` major proof reduces WITHOUT unfolding `h_thm`.
        let h_thm_n = b.name(&["h_eq_0_0"]);
        let eq_0_0_ty = b.app(eq_1, &[nat_c, lit0, lit0]);
        let eq_0_0_val = b.app(refl_1, &[nat_c, lit0]);
        b.arena.push_decl(Decl::Theorem {
            name: h_thm_n,
            level_params: Box::new([]),
            ty: eq_0_0_ty,
            val: eq_0_0_val,
            all: Box::new([h_thm_n]),
        });
        let h_thm_c = b.cnst(h_thm_n, &[]);
        let eq_nat_0_b0 = b.app(eq_1, &[nat_c, lit0, b0]);
        let mot_eq_nat = b.lam(&[nat_c, eq_nat_0_b0], nat_c);
        let k_app = b.app(eq_rec_1_1, &[nat_c, lit0, mot_eq_nat, lit42, lit0, h_thm_c]);
        let ok_k_ty = b.app(eq_1, &[nat_c, k_app, lit42]);
        let ok_k_val = b.app(refl_1, &[nat_c, lit42]);
        let ok_k_n = b.name(&["ok_k_like_on_theorem"]);
        b.arena.push_decl(Decl::Theorem {
            name: ok_k_n,
            level_params: Box::new([]),
            ty: ok_k_ty,
            val: ok_k_val,
            all: Box::new([ok_k_n]),
        });

        // 4. Non-K large-eliminating `Box.rec.{1}` on a `Decl::Theorem` major (`t_thm`) MUST unfold
        //    `t_thm` to `Box.mk True.intro` (matches official Lean 4 `constant_info::has_value(false)`
        //    and Mathlib's `Rat.instEncodable._proof_3` where `@And.rec.{1}` eliminates `_proof_1`).
        let rec_thm = b.app(box_rec_1, &[mot_box_nat, minor_42, t_thm_c]);
        let ok_thm_ty = b.app(eq_1, &[nat_c, rec_thm, lit42]);
        let ok_thm_val = b.app(refl_1, &[nat_c, lit42]);
        let ok_thm_n = b.name(&["ok_rec_unfolds_theorem_major"]);
        b.arena.push_decl(Decl::Theorem {
            name: ok_thm_n,
            level_params: Box::new([]),
            ty: ok_thm_ty,
            val: ok_thm_val,
            all: Box::new([ok_thm_n]),
        });

        (
            b,
            box_rec_1,
            mot_box_nat,
            minor_42,
            t_opq_c,
            eq_1,
            refl_1,
            nat_c,
            lit42,
        )
    };

    // Valid arena (Definition unfold + Proof Irrelevance + K-like on Theorem + non-K rec on Theorem) passes across 1 & 4 threads.
    let (mut b, box_rec_1, mot_box_nat, minor_42, t_opq_c, eq_1, refl_1, nat_c, lit42) =
        build_base();
    for threads in [1usize, 4] {
        let out = check_arena_parallel(&b.arena, threads);
        assert!(
            matches!(out, KernelOutcome::Accepted),
            "threads={threads}: expected Accepted, got {out:?}"
        );
    }

    // Now add a theorem that DEPENDS on delta-unfolding `t_opaque` (a `Decl::Opaque`) inside non-K `Box.rec`:
    // `Eq Nat (Box.rec.{1} (fun _ => Nat) (fun _ => 42) t_opaque) 42 := Eq.refl Nat 42`.
    // Official Lean 4 kernel NEVER unfolds `Decl::Opaque` (`has_value(false) == false`), so this MUST be rejected!
    let rec_opq = b.app(box_rec_1, &[mot_box_nat, minor_42, t_opq_c]);
    let bad_ty = b.app(eq_1, &[nat_c, rec_opq, lit42]);
    let bad_val = b.app(refl_1, &[nat_c, lit42]);
    let bad_n = b.name(&["bad_relies_on_opaque_unfold"]);
    b.arena.push_decl(Decl::Theorem {
        name: bad_n,
        level_params: Box::new([]),
        ty: bad_ty,
        val: bad_val,
        all: Box::new([bad_n]),
    });
    for threads in [1usize, 4] {
        let out = check_arena_parallel(&b.arena, threads);
        assert!(
            matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "threads={threads}: relying on Decl::Opaque delta-unfold must be Rejected(TYPE_MISMATCH), got {out:?}"
        );
    }
}

#[test]
fn rat_inst_encodable_and_rec_unfolds_theorem_major() {
    // Regression test for `navier-stokes-euler` (`Rat.instEncodable._proof_3`):
    // Under Lean 4's kernel (`constant_info::has_value(false)`), a large-eliminating
    // non-K recursor (`@And.rec.{1}`) or projection (`And.1`) applied to a `Decl::Theorem`
    // major premise (`mkAndProof x := And.intro True.intro True.intro`) MUST unfold the
    // theorem to expose `And.intro` and reduce. Meanwhile `Decl::Opaque` stays irreducible.
    let build = |use_opaque: bool| {
        let mut b = Builder::new();
        let (nat_n, _zero_n, _succ_n, _nat_rec_n) = b.add_nat();
        let (true_n, intro_n) = b.add_true();
        let (eq_n, refl_n) = b.add_eq();

        let prop = b.prop();
        let l1 = b.l_succ(LevelId::ZERO);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);

        let nat_c = b.cnst(nat_n, &[]);
        let true_c = b.cnst(true_n, &[]);
        let intro_c = b.cnst(intro_n, &[]);

        // `inductive And (a b : Prop) : Prop | intro (left : a) (right : b) : And a b`
        let and_n = b.name(&["And"]);
        let and_intro_n = b.name(&["And", "intro"]);
        let and_rec_n = b.name(&["And", "rec"]);
        let and_c = b.cnst(and_n, &[]);
        let and_intro_c = b.cnst(and_intro_n, &[]);
        let and_rec_1 = b.cnst(and_rec_n, &[l1]);

        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let and_ty = b.pi(&[prop, prop], prop);
        // `And.intro : (a b : Prop) -> a -> b -> And a b`
        let and_ab_intro = b.app(and_c, &[b3, b2]);
        let intro_ty = b.pi(&[prop, prop, b1, b1], and_ab_intro);

        // `And.rec.{u} : (a b : Prop) -> (motive : And a b -> Sort u) ->
        //   (intro : (left : a) -> (right : b) -> motive (And.intro a b left right)) ->
        //   (t : And a b) -> motive t`
        let and_ab_for_mot = b.app(and_c, &[b1, b0]);
        let mot_ty = b.pi(&[and_ab_for_mot], sort_u);
        let intro_applied = b.app(and_intro_c, &[b4, b3, b1, b0]);
        let minor_ret = b.app(b2, &[intro_applied]);
        let minor_ty = b.pi(&[b2, b2], minor_ret);
        let and_ab_for_t = b.app(and_c, &[b3, b2]);
        let rec_ret = b.app(b2, &[b0]);
        let rec_ty = b.pi(&[prop, prop, mot_ty, minor_ty, and_ab_for_t], rec_ret);

        // Rule RHS: `fun a b motive intro left right => intro left right`
        let rhs_body = b.app(b2, &[b1, b0]);
        let rhs = b.lam(&[prop, prop, mot_ty, minor_ty, b3, b3], rhs_body);

        b.arena.push_inductive_block(
            vec![InductiveInfo {
                name: and_n,
                level_params: Box::new([]),
                ty: and_ty,
                num_params: 2,
                num_indices: 0,
                all: Box::new([and_n]),
                ctors: Box::new([and_intro_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: and_intro_n,
                level_params: Box::new([]),
                ty: intro_ty,
                indep_ind: and_n,
                cidx: 0,
                num_params: 2,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: and_rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([and_n]),
                num_params: 2,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: and_intro_n,
                    nfields: 2,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let and_tt = b.app(and_c, &[true_c, true_c]);
        let mk_and_ty = b.pi(&[nat_c], and_tt);
        let mk_and_body = b.app(and_intro_c, &[true_c, true_c, intro_c, intro_c]);
        let mk_and_val = b.lam(&[nat_c], mk_and_body);
        let mk_and_n = b.name(&["mkAndProof"]);
        if use_opaque {
            b.arena.push_decl(Decl::Opaque {
                name: mk_and_n,
                level_params: Box::new([]),
                ty: mk_and_ty,
                val: mk_and_val,
                is_unsafe: false,
                all: Box::new([mk_and_n]),
            });
        } else {
            b.arena.push_decl(Decl::Theorem {
                name: mk_and_n,
                level_params: Box::new([]),
                ty: mk_and_ty,
                val: mk_and_val,
                all: Box::new([mk_and_n]),
            });
        }

        // `test_and_rec : (x : Nat) ->
        //    Eq.{1} Nat (@And.rec.{1} True True (fun _ => Nat) (fun _ _ => x) (mkAndProof x)) x
        //  := fun x => Eq.refl.{1} Nat x`
        let eq_1 = b.cnst(eq_n, &[l1]);
        let refl_1 = b.cnst(refl_n, &[l1]);
        let mk_and_c = b.cnst(mk_and_n, &[]);
        let mk_and_x = b.app(mk_and_c, &[b0]);
        let mot = b.lam(&[and_tt], nat_c);
        // Inside `fun (_ : True) (_ : True) => x`, `x` is at `BVar(2)`.
        let minor = b.lam(&[true_c, true_c], b2);
        let rec_app = b.app(and_rec_1, &[true_c, true_c, mot, minor, mk_and_x]);
        let eq_body = b.app(eq_1, &[nat_c, rec_app, b0]);
        let eq_ty = b.pi(&[nat_c], eq_body);
        let refl_body = b.app(refl_1, &[nat_c, b0]);
        let eq_val = b.lam(&[nat_c], refl_body);
        let test_n = b.name(&["test_and_rec"]);
        b.arena.push_decl(Decl::Theorem {
            name: test_n,
            level_params: Box::new([]),
            ty: eq_ty,
            val: eq_val,
            all: Box::new([test_n]),
        });
        b.arena
    };

    let arena_thm = build(false);
    let arena_opq = build(true);
    for threads in [1usize, 4] {
        let out_thm = check_arena_parallel(&arena_thm, threads);
        assert!(
            matches!(out_thm, KernelOutcome::Accepted),
            "threads={threads}: And.rec.{{1}} over Decl::Theorem major must be Accepted, got {out_thm:?}"
        );
        let out_opq = check_arena_parallel(&arena_opq, threads);
        assert!(
            matches!(out_opq, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "threads={threads}: And.rec.{{1}} over Decl::Opaque major must be Rejected(TYPE_MISMATCH), got {out_opq:?}"
        );
    }
}

#[test]
fn issue270_dag_invalid_expr_and_unsorted_ind_blocks_rejected_end_to_end() {
    use fast_lean_kernel::arena::intern::InductiveBlockSpan;
    use fast_lean_kernel::kernel::{check_arena_v2, V2Session};

    // 1. Out-of-bounds ExprId in declaration must return Rejected(INVALID_EXPR)
    //    from `check_arena_v2` AND from `V2Session::check_delta` without panic.
    let mut b1 = Builder::new();
    let (true_n, _) = b1.add_true();
    let _ = true_n;
    let cfg = CheckConfig {
        num_threads: 2,
        policy: CheckPolicy::StrictArena,
        cache_shard_limit: 64,
        verify_cache_rate: 0,
        session_budget_mib: 0,
    };
    let (sess_res, _) = V2Session::from_arena(&b1.arena, cfg);
    let mut sess1 = sess_res.expect("valid base arena verifies");

    let bad_ax = b1.name(&["BadOobExpr"]);
    b1.arena.push_decl(Decl::Axiom {
        name: bad_ax,
        level_params: Box::new([]),
        ty: ExprId(999_999),
        is_unsafe: false,
    });
    let (out1_full, _) = check_arena_v2(&b1.arena, cfg);
    assert!(
        matches!(out1_full, KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXPR"),
        "check_arena_v2 with OOB ExprId must return Rejected(INVALID_EXPR), got {out1_full:?}"
    );
    let (out1, _) = sess1.check_delta(&b1.arena, 2, &[], &[]);
    assert!(
        matches!(out1, KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXPR"),
        "check_delta with OOB ExprId must return Rejected(INVALID_EXPR), got {out1:?}"
    );

    // 2. Unsorted `inductive_blocks` must return Rejected(INVALID_IND_BLOCK_SPAN) without panic.
    let mut b2 = Builder::new();
    b2.add_false();
    b2.add_true();
    assert_eq!(b2.arena.inductive_blocks.len(), 2);
    b2.arena.inductive_blocks.swap(0, 1);
    let (out2, _) = check_arena_v2(&b2.arena, cfg);
    assert!(
        matches!(out2, KernelOutcome::Rejected(ref e) if e.code == "INVALID_IND_BLOCK_SPAN"),
        "unsorted inductive_blocks must return Rejected(INVALID_IND_BLOCK_SPAN), got {out2:?}"
    );

    // 3. Out-of-bounds `inductive_blocks` span must return Rejected(INVALID_IND_BLOCK_SPAN)
    //    both directly and through `V2Session::check_delta`.
    let mut b3 = Builder::new();
    b3.add_false();
    let (sess3_res, _) = V2Session::from_arena(&b3.arena, cfg);
    let mut sess3 = sess3_res.expect("valid base arena verifies");
    b3.arena.inductive_blocks.push(InductiveBlockSpan {
        types_start: 50,
        types_end: 51,
        ctors_start: 51,
        ctors_end: 51,
        recs_start: 51,
        recs_end: 52,
    });
    let (out3_full, _) = check_arena_v2(&b3.arena, cfg);
    assert!(
        matches!(out3_full, KernelOutcome::Rejected(ref e) if e.code == "INVALID_IND_BLOCK_SPAN"),
        "OOB inductive_blocks must return Rejected(INVALID_IND_BLOCK_SPAN), got {out3_full:?}"
    );
    let (out3, _) = sess3.check_delta(&b3.arena, 2, &[], &[]);
    assert!(
        matches!(out3, KernelOutcome::Rejected(ref e) if e.code == "INVALID_IND_BLOCK_SPAN"),
        "check_delta with OOB inductive_blocks must return Rejected(INVALID_IND_BLOCK_SPAN), got {out3:?}"
    );
}

#[test]
fn chunk_parallel_matches_sequential_on_rich_arena_and_adversarial_cases() {
    use fast_lean_kernel::kernel::decl::check_arena_chunk_parallel;

    // 1. Rich arena parity across 1 / 4 / 8 threads.
    let arena = build_rich_valid_arena();
    for threads in [1usize, 4, 8] {
        let (outcome, stats) = check_arena_chunk_parallel(
            &arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::StrictArena,
                cache_shard_limit: 4096,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            },
        );
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "chunk_parallel must Accept rich arena on {threads} thread(s), got {outcome:?}"
        );
        assert_eq!(stats.total_decls, arena.decls.len());
        assert_eq!(stats.safe_checked, arena.decls.len());
        assert_eq!(stats.inductive_blocks, 9);
        assert_eq!(stats.dag_nodes, 0);
        assert_eq!(stats.dag_edges, 0);
    }

    // 2. Duplicate declaration rejected on chunk_parallel.
    {
        let mut b = Builder::new();
        let prop = b.prop();
        let a = b.name(&["Dup"]);
        b.arena.push_decl(Decl::Axiom {
            name: a,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        b.arena.push_decl(Decl::Axiom {
            name: a,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let arena = b.finish();
        for threads in [1usize, 4] {
            let (out, _) = check_arena_chunk_parallel(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    ..CheckConfig::default()
                },
            );
            assert!(
                matches!(out, KernelOutcome::Rejected(ref e) if e.code == "DUP_DECL"),
                "expected DUP_DECL on {threads}T, got {out:?}"
            );
        }
    }

    // 3. Invalid decl BEFORE decline axiom MUST return Rejected (NOT Declined),
    //    whereas valid decls before decline axiom + later dup MUST return Declined.
    {
        let mut b = Builder::new();
        let false_n = b.add_false();
        let false_c = b.cnst(false_n, &[]);
        let prop = b.prop();
        let bad_n = b.name(&["bad_before_decline"]);
        let missing_n = b.name(&["NoSuchConst"]);
        let missing_c = b.cnst(missing_n, &[]);
        b.arena.push_decl(Decl::Theorem {
            name: bad_n,
            level_params: Box::new([]),
            ty: false_c,
            val: missing_c,
            all: Box::new([bad_n]),
        });
        let tc_n = b.name(&["Lean", "trustCompiler"]);
        b.arena.push_decl(Decl::Axiom {
            name: tc_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let arena = b.finish();
        for threads in [1usize, 4] {
            let (out, _) = check_arena_chunk_parallel(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    ..CheckConfig::default()
                },
            );
            assert!(
                matches!(out, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
                "invalid decl before trustCompiler must be Rejected on {threads}T, got {out:?}"
            );
        }
    }

    {
        let mut b = Builder::new();
        let prop = b.prop();
        let ok_n = b.name(&["valid_before_decline"]);
        b.arena.push_decl(Decl::Axiom {
            name: ok_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let tc_n = b.name(&["Lean", "trustCompiler"]);
        b.arena.push_decl(Decl::Axiom {
            name: tc_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        // Duplicate AFTER trustCompiler must not shadow earlier Decline.
        let dup_n = b.name(&["after_dup"]);
        b.arena.push_decl(Decl::Axiom {
            name: dup_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        b.arena.push_decl(Decl::Axiom {
            name: dup_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let arena = b.finish();
        for threads in [1usize, 4] {
            let (out, _) = check_arena_chunk_parallel(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    ..CheckConfig::default()
                },
            );
            assert!(
                matches!(out, KernelOutcome::Declined(_)),
                "valid prefix + trustCompiler + later dup must be Declined on {threads}T, got {out:?}"
            );
        }
    }

    // 4. Forward reference in Stage 2 MUST be rejected via cutoff despite chunk scheduling.
    {
        let mut b = Builder::new();
        let false_n = b.add_false();
        let false_c = b.cnst(false_n, &[]);
        let fut_n = b.name(&["future"]);
        let fut_c = b.cnst(fut_n, &[]);
        let use_n = b.name(&["use_future"]);
        b.arena.push_decl(Decl::Theorem {
            name: use_n,
            level_params: Box::new([]),
            ty: false_c,
            val: fut_c,
            all: Box::new([use_n]),
        });
        b.arena.push_decl(Decl::Axiom {
            name: fut_n,
            level_params: Box::new([]),
            ty: false_c,
            is_unsafe: false,
        });
        let arena = b.finish();
        for threads in [1usize, 4] {
            let (out, _) = check_arena_chunk_parallel(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    ..CheckConfig::default()
                },
            );
            assert!(
                matches!(out, KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"),
                "forward ref must be Rejected on {threads}T, got {out:?}"
            );
        }
    }
}

#[test]
fn p2_monotonic_worker_cache_soundness_and_level_param_isolation() {
    use fast_lean_kernel::kernel::decl::check_arena_chunk_parallel;
    use fast_lean_kernel::types::LevelNode;

    // End-to-end arena test: Decl 0 valid with `[u]`, Decl 1 uses same `Sort(u)` with `[]`.
    {
        let mut b = Builder::new();
        let u_name = b.name(&["u"]);
        let l_u = b.arena.intern_level(LevelNode::Param(u_name));
        let sort_u = b.arena.intern_sort(l_u);
        let d0 = b.name(&["GoodPoly"]);
        let d1 = b.name(&["BadMono"]);
        b.arena.push_decl(Decl::Axiom {
            name: d0,
            level_params: Box::new([u_name]),
            ty: sort_u,
            is_unsafe: false,
        });
        b.arena.push_decl(Decl::Axiom {
            name: d1,
            level_params: Box::new([]),
            ty: sort_u,
            is_unsafe: false,
        });
        let arena = b.finish();
        for threads in [1usize, 4] {
            let (out, _) = check_arena_chunk_parallel(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    ..CheckConfig::default()
                },
            );
            assert!(
                matches!(
                    out,
                    KernelOutcome::Rejected(ref e)
                        if e.code == "UNDECLARED_LEVEL_PARAM" || e.code == "IND_BAD_LEVEL_PARAM"
                ),
                "BadMono must be Rejected on {threads}T, got {out:?}"
            );
        }
    }
}
