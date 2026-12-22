//! End-to-end private-closure benchmark. Set LEAN_INIT_LIB to Lean's lib/lean.
//! BENCH_MODULES and BENCH_THREADS are comma-separated. BENCH_OUT_JSON is optional.
//! For the scaling renderer select one module; for the module comparator select one thread count.
use fast_lean_kernel::{
    arena::intern::GlobalArena,
    kernel::{
        decl::{check_arena_with_config, topo_sort_olean_arena, CheckConfig, CheckStats},
        CheckPolicy,
    },
    parse::{
        olean_loader::{LoadOptions, OleanSearchPath},
        olean_private::load_module_closure_with_private,
    },
    types::*,
};
use std::{
    env,
    fmt::Write as _,
    fs,
    path::{Component, Path},
    process::Command,
    time::Instant,
};

// Positive Eq, Box and nested Rose declarations follow the kernel's synthetic
// fixtures in unit_parallel_kernel. All IDs and binder indices are constructed
// in this arena so the ordinary tests need neither Lean nor a corpus.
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
}

fn synthetic() -> GlobalArena {
    let mut b = Builder::new();
    let ty = b.type0();
    let prop = b.prop();
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort = b.sort(lu);
    let var0 = b.bvar(0);
    let var1 = b.bvar(1);
    let var2 = b.bvar(2);
    let var3 = b.bvar(3);

    // Canonical `Nat` inductive block (`Nat.zero`, `Nat.succ`, `Nat.rec`).
    let nat = b.name(&["Nat"]);
    let nat_zero = b.name(&["Nat", "zero"]);
    let nat_succ = b.name(&["Nat", "succ"]);
    let nat_rec = b.name(&["Nat", "rec"]);
    let nat_c = b.cnst(nat, &[]);
    let zero_c = b.cnst(nat_zero, &[]);
    let succ_c = b.cnst(nat_succ, &[]);
    let nat_rec_c = b.cnst(nat_rec, &[lu]);
    let nat_succ_ty = b.pi(&[nat_c], nat_c);
    let nat_mot = b.pi(&[nat_c], sort);
    let nat_m_zero = b.app(var0, &[zero_c]);
    let nat_ih = b.app(var2, &[var0]);
    let nat_succ_b1 = b.app(succ_c, &[var1]);
    let nat_m_succ_ret = b.app(var3, &[nat_succ_b1]);
    let nat_m_succ = b.pi(&[nat_c, nat_ih], nat_m_succ_ret);
    let nat_rec_ret = b.app(var3, &[var0]);
    let nat_rec_ty = b.pi(&[nat_mot, nat_m_zero, nat_m_succ, nat_c], nat_rec_ret);
    let nat_rhs_zero = b.lam(&[nat_mot, nat_m_zero, nat_m_succ], var1);
    let nat_rec_call = b.app(nat_rec_c, &[var3, var2, var1, var0]);
    let nat_rhs_succ_body = b.app(var1, &[var0, nat_rec_call]);
    let nat_rhs_succ = b.lam(&[nat_mot, nat_m_zero, nat_m_succ, nat_c], nat_rhs_succ_body);
    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: nat,
            level_params: Box::default(),
            ty,
            num_params: 0,
            num_indices: 0,
            all: Box::new([nat]),
            ctors: Box::new([nat_zero, nat_succ]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: nat_zero,
                level_params: Box::default(),
                ty: nat_c,
                indep_ind: nat,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: nat_succ,
                level_params: Box::default(),
                ty: nat_succ_ty,
                indep_ind: nat,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: nat_rec,
            level_params: Box::new([u]),
            ty: nat_rec_ty,
            all: Box::new([nat]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: nat_zero,
                    nfields: 0,
                    rhs: nat_rhs_zero,
                },
                RecursorRule {
                    ctor: nat_succ,
                    nfields: 1,
                    rhs: nat_rhs_succ,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Canonical Lean 4.36 `String` inductive block (`String.ofByteArray`).
    let ba = b.name(&["ByteArray"]);
    let ba_valid = b.name(&["ByteArray", "IsValidUTF8"]);
    let ba_c = b.cnst(ba, &[]);
    let ba_valid_c = b.cnst(ba_valid, &[]);
    let ba_valid_ty = b.pi(&[ba_c], prop);
    b.arena.push_decl(Decl::Axiom {
        name: ba,
        ty,
        level_params: Box::default(),
        is_unsafe: false,
    });
    b.arena.push_decl(Decl::Axiom {
        name: ba_valid,
        ty: ba_valid_ty,
        level_params: Box::default(),
        is_unsafe: false,
    });
    let string = b.name(&["String"]);
    let str_ctor = b.name(&["String", "ofByteArray"]);
    let str_rec = b.name(&["String", "rec"]);
    let str_c = b.cnst(string, &[]);
    let str_ctor_c = b.cnst(str_ctor, &[]);
    let valid_b0 = b.app(ba_valid_c, &[var0]);
    let str_ctor_ty = b.pi(&[ba_c, valid_b0], str_c);
    let str_mot = b.pi(&[str_c], sort);
    let str_ctor_app = b.app(str_ctor_c, &[var1, var0]);
    let str_minor_ret = b.app(var2, &[str_ctor_app]);
    let str_minor = b.pi(&[ba_c, valid_b0], str_minor_ret);
    let str_rec_ret = b.app(var2, &[var0]);
    let str_rec_ty = b.pi(&[str_mot, str_minor, str_c], str_rec_ret);
    let str_rhs_body = b.app(var2, &[var1, var0]);
    let str_rhs = b.lam(&[str_mot, str_minor, ba_c, valid_b0], str_rhs_body);
    b.arena.push_inductive_block(
        vec![InductiveInfo {
            name: string,
            level_params: Box::default(),
            ty,
            num_params: 0,
            num_indices: 0,
            all: Box::new([string]),
            ctors: Box::new([str_ctor]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: str_ctor,
            level_params: Box::default(),
            ty: str_ctor_ty,
            indep_ind: string,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: str_rec,
            level_params: Box::new([u]),
            ty: str_rec_ty,
            all: Box::new([string]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: str_ctor,
                nfields: 2,
                rhs: str_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    let trust = b.name(&["Lean", "trustCompiler"]);
    b.arena.push_decl(Decl::Axiom {
        name: trust,
        ty,
        level_params: Box::default(),
        is_unsafe: false,
    });
    let (eq, refl) = b.add_eq();
    let relation = b.pi(&[var0, var1], prop);
    let quot_ty = b.pi(&[sort, relation], sort);
    let name = b.name(&["Quot"]);
    b.arena.push_decl(Decl::Quot {
        name,
        ty: quot_ty,
        level_params: Box::new([u]),
        kind: QuotKind::Type,
    });
    let (bx, mk) = b.add_box_inductive();
    b.add_nested_rose(nat, bx, mk);

    let nat_ty = b.cnst(nat, &[]);
    let str_ty = b.cnst(string, &[]);
    let zero = b.arena.intern_nat_u64(0);
    let lit = b.arena.intern_str("closure");
    let seed = b.name(&["seed"]);
    for (name, ty, val, safety) in [
        (seed, nat_ty, zero, DefinitionSafety::Safe),
        (b.name(&["text"]), str_ty, lit, DefinitionSafety::Safe),
        (
            b.name(&["partial"]),
            nat_ty,
            zero,
            DefinitionSafety::Partial,
        ),
        (
            b.name(&["unchecked"]),
            nat_ty,
            zero,
            DefinitionSafety::Unsafe,
        ),
    ] {
        b.arena.push_decl(Decl::Definition {
            name,
            ty,
            val,
            safety,
            hints: ReducibilityHints::Abbrev,
            level_params: Box::default(),
            all: Box::new([name]),
        });
    }
    let seed_expr = b.cnst(seed, &[]);
    for i in 0..128 {
        let name = b.arena.intern_name_num(seed, i);
        b.arena.push_decl(Decl::Definition {
            name,
            ty: nat_ty,
            val: seed_expr,
            safety: DefinitionSafety::Safe,
            hints: ReducibilityHints::Abbrev,
            level_params: Box::default(),
            all: Box::new([name]),
        });
    }
    let one = b.l_succ(LevelId::ZERO);
    let eq = b.cnst(eq, &[one]);
    let refl = b.cnst(refl, &[one]);
    let ty = b.app(eq, &[nat_ty, zero, zero]);
    let val = b.app(refl, &[nat_ty, zero]);
    let name = b.name(&["zero_refl"]);
    b.arena.push_decl(Decl::Theorem {
        name,
        ty,
        val,
        level_params: Box::default(),
        all: Box::new([name]),
    });
    b.arena
}

fn check(arena: &GlobalArena, threads: usize) -> (KernelOutcome, CheckStats) {
    check_arena_with_config(
        arena,
        CheckConfig {
            num_threads: threads,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        },
    )
}

fn counts(s: &CheckStats) -> [usize; 7] {
    [
        s.total_decls,
        s.safe_checked,
        s.inductive_blocks,
        s.unsafe_skipped,
        s.trust_axioms,
        s.dag_nodes,
        s.dag_edges,
    ]
}

#[test]
fn accepted_counts_are_deterministic() {
    let mut arena = synthetic();
    topo_sort_olean_arena(&mut arena).unwrap();
    let mut reference = None;
    for threads in [1, 2, 4, 8] {
        let (outcome, stats) = check(&arena, threads);
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "{threads}: {outcome:?}"
        );
        assert_eq!(stats.total_decls, arena.num_decls());
        assert_eq!(
            (
                stats.inductive_blocks,
                stats.unsafe_skipped,
                stats.trust_axioms
            ),
            (5, 1, 1)
        );
        assert!(stats.safe_checked >= 128);
        assert_eq!(*reference.get_or_insert(counts(&stats)), counts(&stats));
    }
}

#[test]
fn malformed_declarations_are_rejected() {
    let mut wrong_proof = synthetic();
    let literal = wrong_proof.intern_nat_u64(42);
    let Some(Decl::Theorem { val, .. }) = wrong_proof.decls.last_mut() else {
        panic!("fixture must end with a theorem")
    };
    *val = literal;

    let mut cyclic = Builder::new();
    let ty = cyclic.type0();
    let x = cyclic.name(&["X"]);
    let y = cyclic.name(&["Y"]);
    for (name, other) in [(x, y), (y, x)] {
        let val = cyclic.cnst(other, &[]);
        cyclic.arena.push_decl(Decl::Definition {
            name,
            ty,
            val,
            safety: DefinitionSafety::Safe,
            hints: ReducibilityHints::Abbrev,
            level_params: Box::default(),
            all: Box::new([name]),
        });
    }
    let mut duplicate = Builder::new();
    let ty = duplicate.type0();
    let name = duplicate.name(&["Repeated"]);
    for _ in 0..2 {
        duplicate.arena.push_decl(Decl::Axiom {
            name,
            ty,
            level_params: Box::default(),
            is_unsafe: false,
        });
    }
    for (label, mut arena) in [
        ("proof", wrong_proof),
        ("cycle", cyclic.arena),
        ("duplicate", duplicate.arena),
    ] {
        // Validate rejection by the checker itself, including inputs for which
        // the topological prepass already reports an error.
        let _ = topo_sort_olean_arena(&mut arena);
        for threads in [1, 4, 8] {
            let (outcome, _) = check(&arena, threads);
            assert!(
                matches!(outcome, KernelOutcome::Rejected(_)),
                "{label} on {threads}: {outcome:?}"
            );
        }
    }
}

struct Sample {
    stats: CheckStats,
    modules_loaded: usize,
    load: std::time::Duration,
    topo: std::time::Duration,
    wall: std::time::Duration,
    peak_kib: u64,
}

fn measure(module: &str, threads: usize) -> Sample {
    let search = OleanSearchPath::new([
        env::var_os("LEAN_INIT_LIB").expect("set LEAN_INIT_LIB to the Lean library directory")
    ]);
    let start = Instant::now();
    let (mut arena, summary) =
        load_module_closure_with_private(&search, &[module], LoadOptions::default(), threads)
            .unwrap_or_else(|e| panic!("load {module} at {threads} threads: {e:?}"));
    let loaded = Instant::now();
    topo_sort_olean_arena(&mut arena).unwrap_or_else(|e| panic!("sort {module}: {e:?}"));
    let sorted = Instant::now();
    let (outcome, stats) = check(&arena, threads);
    let wall = start.elapsed();
    assert!(
        matches!(outcome, KernelOutcome::Accepted),
        "{module} at {threads} threads: {outcome:?}"
    );
    assert_eq!(stats.total_decls, arena.num_decls());
    assert!(stats.total_decls > 0 && !stats.check_time.is_zero());
    // Linux reports the lifetime high-water mark. Each configuration runs
    // in a fresh process; earlier configurations cannot inflate this number.
    let status =
        fs::read_to_string("/proc/self/status").expect("peak RSS measurement requires Linux /proc");
    let peak_kib = status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|v| v.split_whitespace().next())
        .expect("missing VmHWM")
        .parse()
        .expect("invalid VmHWM");
    Sample {
        stats,
        modules_loaded: summary.modules,
        load: loaded - start,
        topo: sorted - loaded,
        wall,
        peak_kib,
    }
}

fn json_string(input: &str) -> String {
    let mut s = String::from("\"");
    for ch in input.chars() {
        match ch {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            '\u{0}'..='\u{1f}' => write!(s, "\\u{:04x}", ch as u32).unwrap(),
            c => s.push(c),
        }
    }
    s.push('"');
    s
}

impl Sample {
    fn json(&self, module: &str, threads: usize) -> String {
        let s = &self.stats;
        format!(concat!(
            "{{\"module\":{},\"threads\":{},\"constants\":{},\"ok\":true,\"outcome\":\"accepted\",",
            "\"modules_loaded\":{},\"load_s\":{},\"topo_s\":{},\"dag_s\":{},\"check_s\":{},\"wall_s\":{},",
            "\"peak_rss_mib\":{},\"safe_checked\":{},\"inductive_blocks\":{},\"unsafe_skipped\":{},",
            "\"trust_axioms\":{},\"dag_nodes\":{},\"dag_edges\":{},\"cache_hits\":{},\"cache_misses\":{}}}"
        ),json_string(module),threads,s.total_decls,self.modules_loaded,self.load.as_secs_f64(),self.topo.as_secs_f64(),
        s.dag_time.as_secs_f64(),s.check_time.as_secs_f64(),self.wall.as_secs_f64(),self.peak_kib as f64/1024.,
        s.safe_checked,s.inductive_blocks,s.unsafe_skipped,s.trust_axioms,s.dag_nodes,s.dag_edges,s.cache_stats.hits,s.cache_stats.misses)
    }
    fn cells(&self) -> String {
        format!(
            "{:.6} | {:.6} | {:.6} | {:.6} | {:.6} | {:.2} | {}",
            self.load.as_secs_f64(),
            self.topo.as_secs_f64(),
            self.stats.dag_time.as_secs_f64(),
            self.stats.check_time.as_secs_f64(),
            self.wall.as_secs_f64(),
            self.peak_kib as f64 / 1024.,
            self.stats.cache_stats.hits
        )
    }
}

fn document(rows: &[String]) -> String {
    format!(
        "{{\"kernel\":\"fast-lean-kernel\",\"runs\":[{}]}}\n",
        rows.join(",\n")
    )
}

fn output_path(path: &Path) -> bool {
    !path.as_os_str().is_empty() && !path.components().any(|p| p == Component::ParentDir)
}

#[test]
fn report_format_and_output_path() {
    use std::time::Duration;
    let sample = Sample {
        stats: CheckStats {
            total_decls: 5,
            check_time: Duration::from_millis(125),
            ..CheckStats::default()
        },
        modules_loaded: 2,
        load: Duration::from_millis(500),
        topo: Duration::ZERO,
        wall: Duration::from_secs(1),
        peak_kib: 1536,
    };
    let expected = concat!(
        r#"{"kernel":"fast-lean-kernel","runs":[{"module":"α\"\\\n\r\t\u0001","threads":4,"constants":5,"ok":true,"outcome":"accepted","modules_loaded":2,"load_s":0.5,"topo_s":0,"dag_s":0,"check_s":0.125,"wall_s":1,"peak_rss_mib":1.5,"safe_checked":0,"inductive_blocks":0,"unsafe_skipped":0,"trust_axioms":0,"dag_nodes":0,"dag_edges":0,"cache_hits":0,"cache_misses":0}]}"#,
        "\n"
    );
    assert_eq!(document(&[sample.json("α\"\\\n\r\t\x01", 4)]), expected);
    assert!(output_path(Path::new("results/core.json")));
    assert!(!output_path(Path::new("results/../core.json")));
}

const CHILD_MODULE: &str = "FLK_CLOSURE_BENCH_CHILD_MODULE";
const CHILD_THREADS: &str = "FLK_CLOSURE_BENCH_CHILD_THREADS";

fn benchmark(test_name: &str) {
    if let Ok(module) = env::var(CHILD_MODULE) {
        let threads = env::var(CHILD_THREADS).unwrap().parse().unwrap();
        let run = measure(&module, threads);
        // The harness adds its own status lines. Prefix each payload explicitly.
        println!(
            "\ncounts={:?}\ncheck_ns={}\ncells={}\njson={}",
            counts(&run.stats),
            run.stats.check_time.as_nanos(),
            run.cells(),
            run.json(&module, threads)
        );
        return;
    }
    let out = env::var_os("BENCH_OUT_JSON").map(std::path::PathBuf::from);
    if let Some(p) = &out {
        assert!(output_path(p), "invalid BENCH_OUT_JSON path");
    }
    let modules = env::var("BENCH_MODULES").unwrap_or_else(|_| "Init.Prelude,Init.Core".into());
    let settings = env::var("BENCH_THREADS").unwrap_or_else(|_| "1,2,4,8".into());
    let mut threads: Vec<usize> = settings
        .split(',')
        .map(|v| {
            v.trim()
                .parse()
                .expect("expected positive integer in BENCH_THREADS")
        })
        .collect();
    threads.sort_unstable();
    assert!(
        threads[0] > 0 && threads.windows(2).all(|w| w[0] != w[1]),
        "thread counts must be positive and unique"
    );
    let mut rows = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let exe = env::current_exe().unwrap();
    println!("\n| Module | Threads | load_s | topo_s | dag_s | check_s | wall_s | peak_rss_mib | cache_hits | check_speedup |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for module in modules.split(',').map(str::trim) {
        assert!(
            !module.is_empty() && seen.insert(module),
            "expected unique nonempty module names"
        );
        let mut reference = None;
        let mut base = None;
        for &n in &threads {
            let output = Command::new(&exe)
                .args([
                    "--ignored",
                    "--exact",
                    test_name,
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD_MODULE, module)
                .env(CHILD_THREADS, n.to_string())
                .output()
                .unwrap();
            let stdout = String::from_utf8(output.stdout).unwrap();
            assert!(
                output.status.success(),
                "{module}/{n}: {stdout}\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
            let field = |prefix: &str| {
                stdout
                    .lines()
                    .find_map(|l| l.strip_prefix(prefix))
                    .expect("missing benchmark result")
            };
            let current = field("counts=");
            assert_eq!(
                reference.get_or_insert_with(|| current.to_owned()),
                current,
                "{module}/{n} counters"
            );
            let ns = field("check_ns=").parse::<u128>().unwrap();
            let speedup = *base.get_or_insert(ns) as f64 / ns as f64;
            println!("| {module} | {n} | {} | {speedup:.3} |", field("cells="));
            rows.push(field("json=").to_owned());
        }
    }
    if let Some(p) = out {
        fs::write(p, document(&rows)).expect("write BENCH_OUT_JSON");
    }
}

#[test]
#[ignore = "requires LEAN_INIT_LIB and Linux peak RSS accounting"]
fn bench_prelude_and_core_scaling() {
    benchmark("bench_prelude_and_core_scaling");
}

#[test]
#[ignore = "requires LEAN_INIT_LIB; set BENCH_MODULES and BENCH_THREADS to select a closure"]
fn bench_custom_modules() {
    benchmark("bench_custom_modules");
}
