//! M4 High-Intensity RedTeam Kernel Soundness & Parallel Concurrency Suite on `kernel_v2`.
//!
//! Strictly exercises `kernel_v2::check_arena_v2` and `kernel_v2::builtins_pin::verify_builtins`
//! across all 51 M4 adversarial soundness domains (DefEq, Proof Irrelevance, Proj, Nat 1+14,
//! String/Nat literal companion validation, Parallel visibility, Inductive/K-like/Positivity):
//! 1. DefEq cache & Proof Irrelevance traps (Lean #14806 / #14807).
//! 2. `Proj` safety matrix (Arena 089-094, runtime substitution, non-structure rejections).
//! 3. Native 1+14 `Nat` arithmetic across `u64::MAX` / `BigUint`, DoS guards, & poisoned non-natives.
//! 4. Parallel visibility & `CheckPolicy` isolation across 1 / 2 / 4 / 8 threads.
//! 5. Inductive / K-like / Positivity / metadata forgery & poisoned type-annotation defenses.

use fast_lean_kernel::arena::intern::GlobalArena;
use fast_lean_kernel::kernel::check_arena_v2;
use fast_lean_kernel::kernel::decl::{CheckConfig, CheckStats};
use fast_lean_kernel::kernel::CheckPolicy;
use fast_lean_kernel::parse::ndjson::parse_ndjson;
use fast_lean_kernel::types::{
    ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, KernelOutcome, LevelId,
    LevelNode, NameId, QuotKind, RecursorInfo, RecursorRule, ReducibilityHints,
};
use num_bigint::BigUint;

const THREAD_MATRIX: [usize; 4] = [1, 2, 4, 8];

mod common;
use common::arena_builder::{
    check_arena, check_arena_parallel, check_arena_with_config, ArenaBuilder,
};
use std::ops::Deref;

struct Builder(ArenaBuilder);

impl Deref for Builder {
    type Target = ArenaBuilder;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Builder {
    fn new() -> Self {
        Self(ArenaBuilder::new())
    }

    fn finish(self) -> GlobalArena {
        self.0.finish_raw()
    }

    fn add_quot_suite(&self, eq_n: NameId) -> (NameId, NameId, NameId, NameId) {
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

        let q_ty = self.pi(&[sort_u, rel], sort_u);
        self.push_decl(Decl::Quot {
            name: q_n,
            level_params: Box::new([u]),
            ty: q_ty,
            kind: QuotKind::Type,
        });

        let q_2_1 = self.app(qc, &[b2, b1]);
        let mk_ty = self.pi(&[sort_u, rel, b1], q_2_1);
        self.push_decl(Decl::Quot {
            name: mk_n,
            level_params: Box::new([u]),
            ty: mk_ty,
            kind: QuotKind::Ctor,
        });

        let f_ty = self.pi(&[b2], b1);
        let r_ab = self.app(b4, &[b1, b0]);
        let fa = self.app(b3, &[b2]);
        let fb = self.app(b3, &[b1]);
        let eq_fafb = self.app(eqv, &[b4, fa, fb]);
        let h_ty = self.pi(&[b3, b4, r_ab], eq_fafb);
        let q_4_3 = self.app(qc, &[b4, b3]);
        let lift_ty = self.pi(&[sort_u, rel, sort_v, f_ty, h_ty, q_4_3], b3);
        self.push_decl(Decl::Quot {
            name: lift_n,
            level_params: Box::new([u, v]),
            ty: lift_ty,
            kind: QuotKind::Lift,
        });

        let q_1_0 = self.app(qc, &[b1, b0]);
        let beta_ty = self.pi(&[q_1_0], prop);
        let qmk_320 = self.app(mkc, &[b3, b2, b0]);
        let beta_qmk = self.app(b1, &[qmk_320]);
        let ind_mk_ty = self.pi(&[b2], beta_qmk);
        let q_3_2 = self.app(qc, &[b3, b2]);
        let ind_ret = self.app(b2, &[b0]);
        let ind_ty = self.pi(&[sort_u, rel, beta_ty, ind_mk_ty, q_3_2], ind_ret);
        self.push_decl(Decl::Quot {
            name: ind_n,
            level_params: Box::new([u]),
            ty: ind_ty,
            kind: QuotKind::Ind,
        });

        (q_n, mk_n, lift_n, ind_n)
    }

    fn add_nat_14_ops(&self, nat_n: NameId, bool_n: NameId) -> NatOps {
        let nat_zero = self.name(&["Nat", "zero"]);
        let nat_succ = self.name(&["Nat", "succ"]);
        let nat_rec = self.name(&["Nat", "rec"]);
        let bool_false = self.name(&["Bool", "false"]);
        let bool_true = self.name(&["Bool", "true"]);
        let bool_rec = self.name(&["Bool", "rec"]);

        let l1 = self.l_succ(LevelId::ZERO);
        let prop = self.prop();
        let nat_c = self.cnst(nat_n, &[]);
        let zero_c = self.cnst(nat_zero, &[]);
        let succ_c = self.cnst(nat_succ, &[]);
        let one_c = self.app(succ_c, &[zero_c]);
        let two_c = self.app(succ_c, &[one_c]);
        let nat_rec1 = self.cnst(nat_rec, &[l1]);
        let bool_c = self.cnst(bool_n, &[]);
        let false_c = self.cnst(bool_false, &[]);
        let true_c = self.cnst(bool_true, &[]);
        let bool_rec1 = self.cnst(bool_rec, &[l1]);

        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let b4 = self.bvar(4);
        let b5 = self.bvar(5);
        let b7 = self.bvar(7);
        let b9 = self.bvar(9);
        let b11 = self.bvar(11);

        let nat_un_ty = self.pi(&[nat_c], nat_c);
        let nat_bin_ty = self.pi(&[nat_c, nat_c], nat_c);
        let nat_cmp_ty = self.pi(&[nat_c, nat_c], bool_c);
        let nat_to_bool = self.pi(&[nat_c], bool_c);
        let nat_mot = self.lam(&[nat_c], nat_c);
        let bool_mot_nat = self.lam(&[nat_c], bool_c);
        let bool_mot_bool = self.lam(&[bool_c], bool_c);
        let nat_mot_bool = self.lam(&[bool_c], nat_c);

        let push_def = |seg: &str, ty: ExprId, val: ExprId| -> NameId {
            let n = self.name(&["Nat", seg]);
            self.push_decl(Decl::Definition {
                name: n,
                level_params: Box::new([]),
                ty,
                val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n]),
            });
            n
        };

        // Nat.pred (n : Nat) : Nat := Nat.rec (fun _ => Nat) 0 (fun k _ => k) n
        let pred_val = self.lam(
            &[nat_c],
            self.app(
                nat_rec1,
                &[nat_mot, zero_c, self.lam(&[nat_c, nat_c], b1), b0],
            ),
        );
        let pred = push_def("pred", nat_un_ty, pred_val);
        let pred_c = self.cnst(pred, &[]);

        // Nat.add (a b : Nat) : Nat := Nat.rec (fun _ => Nat) a (fun _ ih => Nat.succ ih) b
        let add_step = self.lam(&[nat_c, nat_c], self.app(succ_c, &[b0]));
        let add_val = self.lam(
            &[nat_c, nat_c],
            self.app(nat_rec1, &[nat_mot, b1, add_step, b0]),
        );
        let add = push_def("add", nat_bin_ty, add_val);
        let add_c = self.cnst(add, &[]);

        // Nat.sub (a b : Nat) : Nat := Nat.rec (fun _ => Nat) a (fun _ ih => Nat.pred ih) b
        let sub_step = self.lam(&[nat_c, nat_c], self.app(pred_c, &[b0]));
        let sub_val = self.lam(
            &[nat_c, nat_c],
            self.app(nat_rec1, &[nat_mot, b1, sub_step, b0]),
        );
        let sub = push_def("sub", nat_bin_ty, sub_val);
        let sub_c = self.cnst(sub, &[]);

        // Nat.mul (a b : Nat) : Nat := Nat.rec (fun _ => Nat) 0 (fun _ ih => Nat.add ih a) b
        let mul_step = self.lam(&[nat_c, nat_c], self.app(add_c, &[b0, b3]));
        let mul_val = self.lam(
            &[nat_c, nat_c],
            self.app(nat_rec1, &[nat_mot, zero_c, mul_step, b0]),
        );
        let mul = push_def("mul", nat_bin_ty, mul_val);
        let mul_c = self.cnst(mul, &[]);

        // Nat.pow (a b : Nat) : Nat := Nat.rec (fun _ => Nat) 1 (fun _ ih => Nat.mul ih a) b
        let pow_step = self.lam(&[nat_c, nat_c], self.app(mul_c, &[b0, b3]));
        let pow_val = self.lam(
            &[nat_c, nat_c],
            self.app(nat_rec1, &[nat_mot, one_c, pow_step, b0]),
        );
        let pow = push_def("pow", nat_bin_ty, pow_val);

        // Nat.ble / Nat.beq via double Nat.rec
        let cmp_mot = self.lam(&[nat_c], nat_to_bool);
        let cmp_step = self.lam(
            &[nat_c, nat_to_bool, nat_c],
            self.app(
                nat_rec1,
                &[
                    bool_mot_nat,
                    false_c,
                    self.lam(&[nat_c, bool_c], self.app(b3, &[b1])),
                    b0,
                ],
            ),
        );
        let ble_val = self.lam(
            &[nat_c, nat_c],
            self.app(
                nat_rec1,
                &[cmp_mot, self.lam(&[nat_c], true_c), cmp_step, b1, b0],
            ),
        );
        let ble = push_def("ble", nat_cmp_ty, ble_val);
        let ble_c = self.cnst(ble, &[]);

        let beq_z = self.lam(
            &[nat_c],
            self.app(
                nat_rec1,
                &[
                    bool_mot_nat,
                    true_c,
                    self.lam(&[nat_c, bool_c], false_c),
                    b0,
                ],
            ),
        );
        let beq_val = self.lam(
            &[nat_c, nat_c],
            self.app(nat_rec1, &[cmp_mot, beq_z, cmp_step, b1, b0]),
        );
        let beq = push_def("beq", nat_cmp_ty, beq_val);
        let beq_c = self.cnst(beq, &[]);

        // Nat.shiftLeft (a b : Nat) : Nat := Nat.rec (fun _ => Nat) a (fun _ ih => Nat.mul 2 ih) b
        let shl_step = self.lam(&[nat_c, nat_c], self.app(mul_c, &[two_c, b0]));
        let shl_val = self.lam(
            &[nat_c, nat_c],
            self.app(nat_rec1, &[nat_mot, b1, shl_step, b0]),
        );
        let shift_left = push_def("shiftLeft", nat_bin_ty, shl_val);

        // Nat.div / Nat.mod via canonical fuel Nat.rec (zero axioms)
        let divmod_mot = self.lam(&[nat_c], nat_un_ty);
        let stuck_succ_b3 = self.app(
            bool_rec1,
            &[
                nat_mot_bool,
                self.app(succ_c, &[b3]),
                self.app(succ_c, &[b3]),
                self.app(ble_c, &[b3, zero_c]),
            ],
        );
        let div_step = self.lam(&[nat_c, nat_un_ty, nat_c], {
            let succ_bp = self.app(succ_c, &[b4]);
            let cond = self.app(ble_c, &[succ_bp, b0]);
            let rec_call = self.app(b1, &[self.app(sub_c, &[b0, succ_bp])]);
            self.app(
                bool_rec1,
                &[nat_mot_bool, zero_c, self.app(succ_c, &[rec_call]), cond],
            )
        });
        let div_val = self.lam(
            &[nat_c, nat_c],
            self.app(
                nat_rec1,
                &[
                    nat_mot,
                    zero_c,
                    self.lam(
                        &[nat_c, nat_c],
                        self.app(
                            nat_rec1,
                            &[
                                divmod_mot,
                                self.lam(&[nat_c], zero_c),
                                div_step,
                                stuck_succ_b3,
                                b3,
                            ],
                        ),
                    ),
                    b0,
                ],
            ),
        );
        let div = push_def("div", nat_bin_ty, div_val);
        let div_c = self.cnst(div, &[]);

        let mod_step = self.lam(&[nat_c, nat_un_ty, nat_c], {
            let succ_bp = self.app(succ_c, &[b4]);
            let cond = self.app(ble_c, &[succ_bp, b0]);
            let rec_call = self.app(b1, &[self.app(sub_c, &[b0, succ_bp])]);
            self.app(bool_rec1, &[nat_mot_bool, b0, rec_call, cond])
        });
        let mod_val = self.lam(
            &[nat_c, nat_c],
            self.app(
                nat_rec1,
                &[
                    nat_mot,
                    b1,
                    self.lam(
                        &[nat_c, nat_c],
                        self.app(
                            nat_rec1,
                            &[
                                divmod_mot,
                                self.lam(&[nat_c], b0),
                                mod_step,
                                stuck_succ_b3,
                                b3,
                            ],
                        ),
                    ),
                    b0,
                ],
            ),
        );
        let mod_ = push_def("mod", nat_bin_ty, mod_val);
        let mod_c = self.cnst(mod_, &[]);

        // Nat.shiftRight (a b : Nat) : Nat := Nat.rec (fun _ => Nat) a (fun _ ih => Nat.div ih 2) b
        let shr_step = self.lam(&[nat_c, nat_c], self.app(div_c, &[b0, two_c]));
        let shr_val = self.lam(
            &[nat_c, nat_c],
            self.app(nat_rec1, &[nat_mot, b1, shr_step, b0]),
        );
        let shift_right = push_def("shiftRight", nat_bin_ty, shr_val);

        // Zero-axiom canonical Prop `∀ P : Prop, P -> P` for curried fuel recursion (Nat.gcd & Nat.bitwise).
        let triv_prop = self.pi(&[prop, b0], b1);
        let triv_pf = self.lam(&[prop, b0], b0);
        let pair_fn_ty = self.pi(&[nat_c, triv_prop, nat_c], nat_c);
        let pair_mot = self.lam(&[nat_c], pair_fn_ty);

        // Nat.gcd via curried fuel Nat.rec
        let gcd_mz = self.lam(&[nat_c, triv_prop, nat_c], b0);
        let gcd_ms = self.lam(
            &[nat_c, pair_fn_ty, nat_c, triv_prop, nat_c],
            self.app(
                nat_rec1,
                &[
                    nat_mot,
                    b0,
                    self.lam(&[nat_c, nat_c], {
                        let sm = self.app(succ_c, &[b1]);
                        self.app(b5, &[self.app(mod_c, &[b2, sm]), triv_pf, sm])
                    }),
                    b2,
                ],
            ),
        );
        let stuck_succ_b1 = self.app(
            bool_rec1,
            &[
                nat_mot_bool,
                self.app(succ_c, &[b1]),
                self.app(succ_c, &[b1]),
                self.app(ble_c, &[b1, zero_c]),
            ],
        );
        let gcd_val = self.lam(
            &[nat_c, nat_c],
            self.app(
                nat_rec1,
                &[pair_mot, gcd_mz, gcd_ms, stuck_succ_b1, b1, triv_pf, b0],
            ),
        );
        let gcd = push_def("gcd", nat_bin_ty, gcd_val);

        // Nat.bitwise via curried fuel Nat.rec
        let b2b2b = self.pi(&[bool_c, bool_c], bool_c);
        let bw_mz = self.lam(&[nat_c, triv_prop, nat_c], zero_c);
        let bw_ms = self.lam(&[nat_c, pair_fn_ty, nat_c, triv_prop, nat_c], {
            let br_m0 = self.app(
                bool_rec1,
                &[nat_mot_bool, zero_c, b0, self.app(b7, &[false_c, true_c])],
            );
            let br_ns = self.lam(&[nat_c, nat_c], {
                let sm = self.app(succ_c, &[b3]);
                let sn = self.app(succ_c, &[b1]);
                let r = self.app(
                    b7,
                    &[
                        self.app(div_c, &[sm, two_c]),
                        triv_pf,
                        self.app(div_c, &[sn, two_c]),
                    ],
                );
                let r2 = self.app(add_c, &[r, r]);
                let bm = self.app(beq_c, &[self.app(mod_c, &[sm, two_c]), one_c]);
                let bn = self.app(beq_c, &[self.app(mod_c, &[sn, two_c]), one_c]);
                let cond = self.app(b11, &[bm, bn]);
                self.app(
                    bool_rec1,
                    &[nat_mot_bool, r2, self.app(succ_c, &[r2]), cond],
                )
            });
            let br_ms = self.lam(&[nat_c, nat_c], {
                let sm = self.app(succ_c, &[b1]);
                let br_n0 = self.app(
                    bool_rec1,
                    &[nat_mot_bool, zero_c, sm, self.app(b9, &[true_c, false_c])],
                );
                self.app(nat_rec1, &[nat_mot, br_n0, br_ns, b2])
            });
            self.app(nat_rec1, &[nat_mot, br_m0, br_ms, b2])
        });
        let bw_val = self.lam(
            &[b2b2b, nat_c, nat_c],
            self.app(
                nat_rec1,
                &[pair_mot, bw_mz, bw_ms, stuck_succ_b1, b1, triv_pf, b0],
            ),
        );
        let bw = push_def("bitwise", self.pi(&[b2b2b, nat_c, nat_c], nat_c), bw_val);
        let bw_c = self.cnst(bw, &[]);

        let f_and = self.lam(
            &[bool_c, bool_c],
            self.app(bool_rec1, &[bool_mot_bool, false_c, b0, b1]),
        );
        let f_or = self.lam(
            &[bool_c, bool_c],
            self.app(bool_rec1, &[bool_mot_bool, b0, true_c, b1]),
        );
        let not_y = self.app(bool_rec1, &[bool_mot_bool, true_c, false_c, b0]);
        let f_xor = self.lam(
            &[bool_c, bool_c],
            self.app(bool_rec1, &[bool_mot_bool, b0, not_y, b1]),
        );

        let land = push_def(
            "land",
            nat_bin_ty,
            self.lam(&[nat_c, nat_c], self.app(bw_c, &[f_and, b1, b0])),
        );
        let lor = push_def(
            "lor",
            nat_bin_ty,
            self.lam(&[nat_c, nat_c], self.app(bw_c, &[f_or, b1, b0])),
        );
        let xor = push_def(
            "xor",
            nat_bin_ty,
            self.lam(&[nat_c, nat_c], self.app(bw_c, &[f_xor, b1, b0])),
        );

        NatOps {
            add,
            sub,
            mul,
            pow,
            gcd,
            mod_,
            div,
            land,
            lor,
            xor,
            shift_left,
            shift_right,
            beq,
            ble,
        }
    }

    /// `PropSub : Prop | PropSub.mk (h : True) : PropSub` (1 Prop field => `is_k = false`, `can_elim_to_type = true`).
    fn add_prop_sub(&self, true_n: NameId) -> (NameId, NameId, NameId) {
        let sub_n = self.name(&["PropSub"]);
        let mk_n = self.name(&["PropSub", "mk"]);
        let rec_n = self.name(&["PropSub", "rec"]);
        let u = self.name(&["u"]);
        let lu = self.l_param(u);
        let sort_u = self.sort(lu);
        let prop = self.prop();
        let tc = self.cnst(true_n, &[]);
        let sc = self.cnst(sub_n, &[]);
        let mkc = self.cnst(mk_n, &[]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);

        let mk_ty = self.pi(&[tc], sc);
        let mot_ty = self.pi(&[sc], sort_u);
        let mk_b0 = self.app(mkc, &[b0]);
        let minor_ret = self.app(b1, &[mk_b0]);
        let minor_ty = self.pi(&[tc], minor_ret);
        let rec_ret = self.app(b2, &[b0]);
        let rec_ty = self.pi(&[mot_ty, minor_ty, sc], rec_ret);
        let rhs_body = self.app(b1, &[b0]);
        let rhs = self.lam(&[mot_ty, minor_ty, tc], rhs_body);

        self.push_inductive_block(
            vec![InductiveInfo {
                name: sub_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([sub_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: sub_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([sub_n]),
                num_params: 0,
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
        (sub_n, mk_n, rec_n)
    }

    /// `Box.{u} (α : Sort (u+1)) : Sort (u+1) | Box.mk (val : α) : Box.{u} α`.
    fn add_box_inductive(&self) -> (NameId, NameId) {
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

        self.push_inductive_block(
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

    /// `PropBox (P : Prop) : Type 0 | PropBox.mk (down : P) : PropBox P`.
    fn add_prop_box(&self) -> (NameId, NameId) {
        let pb_n = self.name(&["PropBox"]);
        let mk_n = self.name(&["PropBox", "mk"]);
        let rec_n = self.name(&["PropBox", "rec"]);
        let u1 = self.name(&["u_1"]);
        let lu1 = self.l_param(u1);
        let sort_u1 = self.sort(lu1);
        let prop = self.prop();
        let type0 = self.type0();
        let pb_c = self.cnst(pb_n, &[]);
        let mk_c = self.cnst(mk_n, &[]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);

        let ind_ty = self.pi(&[prop], type0);
        let pb_b1 = self.app(pb_c, &[b1]);
        let mk_ty = self.pi(&[prop, b0], pb_b1);

        let pb_b0 = self.app(pb_c, &[b0]);
        let mot_ty = self.pi(&[pb_b0], sort_u1);
        let mk_app = self.app(mk_c, &[b2, b0]);
        let minor_ret = self.app(b1, &[mk_app]);
        let minor_ty = self.pi(&[b1], minor_ret);
        let pb_b2 = self.app(pb_c, &[b2]);
        let rec_ret = self.app(b2, &[b0]);
        let rec_ty = self.pi(&[prop, mot_ty, minor_ty, pb_b2], rec_ret);
        let rhs_body = self.app(b1, &[b0]);
        let rhs = self.lam(&[prop, mot_ty, minor_ty, b2], rhs_body);

        self.push_inductive_block(
            vec![InductiveInfo {
                name: pb_n,
                level_params: Box::new([]),
                ty: ind_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([pb_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: pb_n,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u1]),
                ty: rec_ty,
                all: Box::new([pb_n]),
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
        (pb_n, mk_n)
    }

    /// Exact mirror of Arena 089-094 `PropStructure : Prop`.
    fn add_prop_structure(&self, prop_ty: ExprId, data_ty: ExprId, eq_n: NameId) -> NameId {
        let ps_n = self.name(&["PropStructure"]);
        let ps_mk = self.name(&["PropStructure", "mk"]);
        let ps_rec = self.name(&["PropStructure", "rec"]);
        let prop = self.prop();
        let l1 = self.l_succ(LevelId::ZERO);
        let eq1 = self.cnst(eq_n, &[l1]);
        let ps_c = self.cnst(ps_n, &[]);
        let mk_c = self.cnst(ps_mk, &[]);
        let b0 = self.bvar(0);
        let b1 = self.bvar(1);
        let b2 = self.bvar(2);
        let b3 = self.bvar(3);
        let b4 = self.bvar(4);
        let b5 = self.bvar(5);
        let b6 = self.bvar(6);

        let eq_data_0_0 = self.app(eq1, &[data_ty, b0, b0]);
        let fields = [prop_ty, data_ty, prop_ty, data_ty, eq_data_0_0, prop_ty];
        let mk_ty = self.pi(&fields, ps_c);

        let mot_ty = self.pi(&[ps_c], prop);
        let mk_fields = self.app(mk_c, &[b5, b4, b3, b2, b1, b0]);
        let minor_ret = self.app(b6, &[mk_fields]);
        let minor_ty = self.pi(&fields, minor_ret);
        let rec_ret = self.app(b2, &[b0]);
        let rec_ty = self.pi(&[mot_ty, minor_ty, ps_c], rec_ret);

        let rhs_body = self.app(b6, &[b5, b4, b3, b2, b1, b0]);
        let rhs = self.lam(
            &[
                mot_ty,
                minor_ty,
                prop_ty,
                data_ty,
                prop_ty,
                data_ty,
                eq_data_0_0,
                prop_ty,
            ],
            rhs_body,
        );

        self.push_inductive_block(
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
                num_fields: 6,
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
                    nfields: 6,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        ps_n
    }
}

struct NatOps {
    add: NameId,
    sub: NameId,
    mul: NameId,
    pow: NameId,
    gcd: NameId,
    mod_: NameId,
    div: NameId,
    land: NameId,
    lor: NameId,
    xor: NameId,
    shift_left: NameId,
    shift_right: NameId,
    beq: NameId,
    ble: NameId,
}

fn assert_accepted_all_threads(arena: &GlobalArena, policy: CheckPolicy, label: &str) {
    if policy == CheckPolicy::StrictArena {
        let seq = check_arena(arena);
        assert!(
            matches!(seq, KernelOutcome::Accepted),
            "{label}: sequential check_arena must accept, got {seq:?}"
        );
    }
    for threads in THREAD_MATRIX {
        let (outcome, _stats) = check_arena_with_config(
            arena,
            CheckConfig {
                num_threads: threads,
                policy,
                cache_shard_limit: 4096,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            },
        );
        assert!(
            matches!(outcome, KernelOutcome::Accepted),
            "{label}: {threads} threads ({policy:?}) must accept, got {outcome:?}"
        );
    }
}

fn assert_rejected_all_threads(
    arena: &GlobalArena,
    policy: CheckPolicy,
    expected_code: Option<&str>,
    label: &str,
) {
    if policy == CheckPolicy::StrictArena {
        let seq = check_arena(arena);
        assert!(
            matches!(&seq, KernelOutcome::Rejected(e) if expected_code.is_none_or(|c| e.code == c)),
            "{label}: sequential check_arena must reject ({expected_code:?}), got {seq:?}"
        );
    }
    for threads in THREAD_MATRIX {
        let (outcome, _) = check_arena_with_config(
            arena,
            CheckConfig {
                num_threads: threads,
                policy,
                cache_shard_limit: 4096,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            },
        );
        assert!(
            matches!(&outcome, KernelOutcome::Rejected(e) if expected_code.is_none_or(|c| e.code == c)),
            "{label}: {threads} threads ({policy:?}) must reject ({expected_code:?}), got {outcome:?}"
        );
    }
}

// ============================================================================
// 1. DefEq Cache & Proof Irrelevance Traps (Lean #14806 / #14807)
// ============================================================================

#[test]
fn m4_defeq_no_transitive_union_find_pollution() {
    // Non-transitivity of DefEq via PropSub.rec + Proof Irrelevance:
    //   A := 1
    //   B := extract (PropSub.mk True.intro)      (A === B via delta + PropSub.rec reduction)
    //   C := extract ax_sub                       (B === C via DefShortcutArgs + proof irrel)
    //   A =/= C                                   (whnf(C) is stuck on ax_sub!)
    let build_base = |attempt_trans: bool| -> GlobalArena {
        let b = Builder::new();
        let (true_n, true_intro) = b.add_true();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (nat_n, _, _, _) = b.add_nat();
        let (sub_n, sub_mk, sub_rec) = b.add_prop_sub(true_n);

        let nat_c = b.cnst(nat_n, &[]);
        let sub_c = b.cnst(sub_n, &[]);
        let intro_c = b.cnst(true_intro, &[]);
        let mk_intro = b.app(b.cnst(sub_mk, &[]), &[intro_c]);

        let ax_sub = b.name(&["axSub"]);
        b.push_decl(Decl::Axiom {
            name: ax_sub,
            level_params: Box::new([]),
            ty: sub_c,
            is_unsafe: false,
        });
        let ax_sub_c = b.cnst(ax_sub, &[]);

        let l1 = b.l_succ(LevelId::ZERO);
        let tc = b.cnst(true_n, &[]);
        let lit1 = b.nat_u64(1);
        let mot = b.lam(&[sub_c], nat_c);
        let minor = b.lam(&[tc], lit1);
        let rec_body = b.app(b.cnst(sub_rec, &[l1]), &[mot, minor, b.bvar(0)]);
        let extract_n = b.name(&["extract"]);
        b.push_decl(Decl::Definition {
            name: extract_n,
            level_params: Box::new([]),
            ty: b.pi(&[sub_c], nat_c),
            val: b.lam(&[sub_c], rec_body),
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([extract_n]),
        });

        let extract_c = b.cnst(extract_n, &[]);
        let term_a = lit1;
        let term_b = b.app(extract_c, &[mk_intro]);
        let term_c = b.app(extract_c, &[ax_sub_c]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);

        let ty_ab = b.app(eq1, &[nat_c, term_a, term_b]);
        let val_ab = b.app(refl1, &[nat_c, term_a]);
        let ty_bc = b.app(eq1, &[nat_c, term_b, term_c]);
        let val_bc = b.app(refl1, &[nat_c, term_b]);

        let (final_ty, final_val) = if attempt_trans {
            (
                b.app(eq1, &[nat_c, term_a, term_c]),
                b.app(refl1, &[nat_c, term_a]),
            )
        } else {
            (ty_bc, val_bc)
        };
        let inner_let = b.let_expr(ty_bc, val_bc, final_val);
        let outer_let = b.let_expr(ty_ab, val_ab, inner_let);

        let thm_n = b.name(&["transTrap"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: final_ty,
            val: outer_let,
            all: Box::new([thm_n]),
        });
        b.finish()
    };

    assert_accepted_all_threads(
        &build_base(false),
        CheckPolicy::StrictArena,
        "valid A=B & B=C",
    );
    assert_rejected_all_threads(
        &build_base(true),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "forged transitive A=C must be rejected",
    );
}

#[test]
fn m4_defeq_proof_irrelevance_prop_accepted_type0_rejected() {
    // 1. P : Prop => h1 === h2 (Accepted)
    {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let prop = b.prop();
        let p_n = b.name(&["P"]);
        let h1_n = b.name(&["h1"]);
        let h2_n = b.name(&["h2"]);
        let p_c = b.cnst(p_n, &[]);
        b.push_decl(Decl::Axiom {
            name: p_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: h1_n,
            level_params: Box::new([]),
            ty: p_c,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: h2_n,
            level_params: Box::new([]),
            ty: p_c,
            is_unsafe: false,
        });
        let h1_c = b.cnst(h1_n, &[]);
        let h2_c = b.cnst(h2_n, &[]);
        let eq0 = b.cnst(eq_n, &[LevelId::ZERO]);
        let refl0 = b.cnst(eq_refl, &[LevelId::ZERO]);
        let thm_n = b.name(&["propIrrelOk"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq0, &[p_c, h1_c, h2_c]),
            val: b.app(refl0, &[p_c, h1_c]),
            all: Box::new([thm_n]),
        });
        assert_accepted_all_threads(&b.finish(), CheckPolicy::StrictArena, "Prop proof irrel");
    }

    // 2. T : Type 0 (Sort 1) => x1 =/= x2 (Rejected)
    {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let type0 = b.type0();
        let l1 = b.l_succ(LevelId::ZERO);
        let t_n = b.name(&["T"]);
        let x1_n = b.name(&["x1"]);
        let x2_n = b.name(&["x2"]);
        let t_c = b.cnst(t_n, &[]);
        b.push_decl(Decl::Axiom {
            name: t_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: x1_n,
            level_params: Box::new([]),
            ty: t_c,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: x2_n,
            level_params: Box::new([]),
            ty: t_c,
            is_unsafe: false,
        });
        let x1_c = b.cnst(x1_n, &[]);
        let x2_c = b.cnst(x2_n, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);
        let thm_n = b.name(&["type0IrrelBad"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[t_c, x1_c, x2_c]),
            val: b.app(refl1, &[t_c, x1_c]),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            "Type 0 proof irrel must reject",
        );
    }
}

#[test]
fn m4_defeq_proof_irrelevance_poly_sort_u_rejected() {
    let b = Builder::new();
    let (eq_n, eq_refl, _) = b.add_eq();
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);
    let eq_u = b.cnst(eq_n, &[lu]);
    let refl_u = b.cnst(eq_refl, &[lu]);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let body_ty = b.app(eq_u, &[b2, b1, b0]);
    let thm_ty = b.pi(&[sort_u, b0, b1], body_ty);
    let body_val = b.app(refl_u, &[b2, b1]);
    let thm_val = b.lam(&[sort_u, b0, b1], body_val);
    let thm_n = b.name(&["polySortIrrelBad"]);
    b.push_decl(Decl::Theorem {
        name: thm_n,
        level_params: Box::new([u]),
        ty: thm_ty,
        val: thm_val,
        all: Box::new([thm_n]),
    });
    assert_rejected_all_threads(
        &b.finish(),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "polymorphic Sort u proof irrel must reject",
    );
}

#[test]
fn m4_defeq_proof_irrel_imax_prop_accepted_vs_imax_u_1_rejected() {
    // Sort (imax 1 0) == Prop => proof irrelevant (Accepted)
    {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let l1 = b.l_succ(LevelId::ZERO);
        let s_imax = b.sort(b.l_imax(l1, LevelId::ZERO));
        let p_n = b.name(&["P"]);
        let h1_n = b.name(&["h1"]);
        let h2_n = b.name(&["h2"]);
        let p_c = b.cnst(p_n, &[]);
        b.push_decl(Decl::Axiom {
            name: p_n,
            level_params: Box::new([]),
            ty: s_imax,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: h1_n,
            level_params: Box::new([]),
            ty: p_c,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: h2_n,
            level_params: Box::new([]),
            ty: p_c,
            is_unsafe: false,
        });
        let h1_c = b.cnst(h1_n, &[]);
        let h2_c = b.cnst(h2_n, &[]);
        let eq0 = b.cnst(eq_n, &[LevelId::ZERO]);
        let refl0 = b.cnst(eq_refl, &[LevelId::ZERO]);
        let thm_n = b.name(&["imaxPropOk"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq0, &[p_c, h1_c, h2_c]),
            val: b.app(refl0, &[p_c, h1_c]),
            all: Box::new([thm_n]),
        });
        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "Sort (imax 1 0) is Prop",
        );
    }

    // Sort (imax u 1) >= 1 => NEVER Prop (Rejected)
    {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let l1 = b.l_succ(LevelId::ZERO);
        let l_imax_u_1 = b.l_imax(lu, l1);
        let s_u1 = b.sort(l_imax_u_1);
        let eq_u1 = b.cnst(eq_n, &[l_imax_u_1]);
        let refl_u1 = b.cnst(eq_refl, &[l_imax_u_1]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let body_ty = b.app(eq_u1, &[b2, b1, b0]);
        let thm_ty = b.pi(&[s_u1, b0, b1], body_ty);
        let body_val = b.app(refl_u1, &[b2, b1]);
        let thm_val = b.lam(&[s_u1, b0, b1], body_val);
        let thm_n = b.name(&["imaxU1Bad"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([u]),
            ty: thm_ty,
            val: thm_val,
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            "Sort (imax u 1) is never Prop",
        );
    }
}

#[test]
fn m4_is_prop_and_ensure_sort_reject_stuck_sort_14807() {
    // Lean #14807 guard: `is_prop` must call `ensure_sort` and reject stuck non-Sort types
    // instead of silently returning `Ok(false)`.
    let setup = |use_theorem: bool| -> GlobalArena {
        let b = Builder::new();
        let (bool_n, _, _, bool_rec) = b.add_bool();
        let prop = b.prop();
        let type0 = b.type0();
        let l1 = b.l_succ(LevelId::ZERO);
        let l2 = b.l_succ(l1);
        let bool_c = b.cnst(bool_n, &[]);

        let ax_b = b.name(&["axBool"]);
        b.push_decl(Decl::Axiom {
            name: ax_b,
            level_params: Box::new([]),
            ty: bool_c,
            is_unsafe: false,
        });

        let brec2 = b.cnst(bool_rec, &[l2]);
        let mot = b.lam(&[bool_c], type0);
        let stuck_sort = b.app(brec2, &[mot, prop, prop, b.cnst(ax_b, &[])]);
        let stuck_ty = b.name(&["stuckTy"]);
        b.push_decl(Decl::Axiom {
            name: stuck_ty,
            level_params: Box::new([]),
            ty: stuck_sort,
            is_unsafe: false,
        });
        let stuck_ty_c = b.cnst(stuck_ty, &[]);

        if use_theorem {
            let p_n = b.name(&["proof"]);
            b.push_decl(Decl::Axiom {
                name: p_n,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
            let thm_n = b.name(&["stuckThm"]);
            b.push_decl(Decl::Theorem {
                name: thm_n,
                level_params: Box::new([]),
                ty: stuck_ty_c,
                val: b.cnst(p_n, &[]),
                all: Box::new([thm_n]),
            });
        } else {
            let bad_ax = b.name(&["stuckAx"]);
            b.push_decl(Decl::Axiom {
                name: bad_ax,
                level_params: Box::new([]),
                ty: stuck_ty_c,
                is_unsafe: false,
            });
        }
        b.finish()
    };

    assert_rejected_all_threads(
        &setup(true),
        CheckPolicy::StrictArena,
        Some("NOT_A_SORT"),
        "is_prop on stuck non-sort theorem type",
    );
    assert_rejected_all_threads(
        &setup(false),
        CheckPolicy::StrictArena,
        Some("NOT_A_SORT"),
        "ensure_sort on stuck non-sort axiom type",
    );
}

#[test]
fn m4_ndjson_non_prop_thm_non_sort_axiom_and_open_term_cache_isolation() {
    let non_prop_ndjson = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"nonPropThm\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":0,\"name\":1,\"type\":0},\"ie\":1}\n",
        "{\"thm\":{\"all\":[1],\"levelParams\":[],\"name\":1,\"type\":0,\"value\":1}}\n",
    );
    let arena = parse_ndjson(non_prop_ndjson.as_bytes()).expect("valid ndjson");
    assert_rejected_all_threads(
        &arena,
        CheckPolicy::StrictArena,
        Some("NON_PROP_THEOREM"),
        "ndjson non-Prop theorem",
    );

    let non_sort_ax_ndjson = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"badAx\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"bvar\":0,\"ie\":1}\n",
        "{\"ie\":2,\"lam\":{\"binderInfo\":\"default\",\"body\":1,\"name\":1,\"type\":0}}\n",
        "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[],\"name\":2,\"type\":2}}\n",
    );
    let arena2 = parse_ndjson(non_sort_ax_ndjson.as_bytes()).expect("valid ndjson");
    assert_rejected_all_threads(
        &arena2,
        CheckPolicy::StrictArena,
        Some("NOT_A_SORT"),
        "ndjson non-sort axiom",
    );

    let open_leak_ndjson = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"openDagContextLeakFalse\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"P\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"bvar\":0,\"ie\":1}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":1,\"name\":2,\"type\":0},\"ie\":2}\n",
        "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"f\"}}\n",
        "{\"in\":4,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":2,\"name\":4,\"type\":2},\"ie\":3}\n",
        "{\"in\":5,\"str\":{\"pre\":0,\"str\":\"g\"}}\n",
        "{\"in\":6,\"str\":{\"pre\":0,\"str\":\"h\"}}\n",
        "{\"in\":7,\"str\":{\"pre\":0,\"str\":\"y\"}}\n",
        "{\"in\":8,\"str\":{\"pre\":0,\"str\":\"p\"}}\n",
        "{\"bvar\":1,\"ie\":4}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":4,\"name\":8,\"type\":1},\"ie\":5}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":5,\"name\":2,\"type\":0},\"ie\":6}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":2,\"name\":7,\"type\":6},\"ie\":7}\n",
        "{\"ie\":8,\"lam\":{\"binderInfo\":\"default\",\"body\":1,\"name\":8,\"type\":1}}\n",
        "{\"ie\":9,\"lam\":{\"binderInfo\":\"default\",\"body\":8,\"name\":2,\"type\":0}}\n",
        "{\"app\":{\"arg\":9,\"fn\":1},\"ie\":10}\n",
        "{\"ie\":11,\"lam\":{\"binderInfo\":\"default\",\"body\":10,\"name\":6,\"type\":7}}\n",
        "{\"ie\":12,\"lam\":{\"binderInfo\":\"default\",\"body\":11,\"name\":5,\"type\":3}}\n",
        "{\"app\":{\"arg\":1,\"fn\":4},\"ie\":13}\n",
        "{\"ie\":14,\"lam\":{\"binderInfo\":\"default\",\"body\":13,\"name\":4,\"type\":2}}\n",
        "{\"app\":{\"arg\":14,\"fn\":12},\"ie\":15}\n",
        "{\"ie\":16,\"lam\":{\"binderInfo\":\"default\",\"body\":13,\"name\":7,\"type\":6}}\n",
        "{\"app\":{\"arg\":16,\"fn\":15},\"ie\":17}\n",
        "{\"ie\":18,\"lam\":{\"binderInfo\":\"default\",\"body\":17,\"name\":3,\"type\":3}}\n",
        "{\"in\":9,\"str\":{\"pre\":0,\"str\":\"z\"}}\n",
        "{\"ie\":19,\"lam\":{\"binderInfo\":\"default\",\"body\":1,\"name\":9,\"type\":2}}\n",
        "{\"app\":{\"arg\":19,\"fn\":18},\"ie\":20}\n",
        "{\"thm\":{\"all\":[1],\"levelParams\":[],\"name\":1,\"type\":2,\"value\":20}}\n",
    );
    let arena3 = parse_ndjson(open_leak_ndjson.as_bytes()).expect("valid ndjson");
    assert_rejected_all_threads(
        &arena3,
        CheckPolicy::StrictArena,
        None,
        "ndjson open-term cache context leak must reject",
    );
}

#[test]
fn m4_defeq_closure_level_subst_distinction() {
    let b = Builder::new();
    let (eq_n, eq_refl, _) = b.add_eq();
    let (true_n, _) = b.add_true();
    let (bool_n, _, _, _) = b.add_bool();
    let (nat_n, nat_zero, _, _) = b.add_nat();
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let l1 = b.l_succ(LevelId::ZERO);
    let l2 = b.l_succ(l1);
    let sort_u = b.sort(lu);
    let true_c = b.cnst(true_n, &[]);
    let bool_c = b.cnst(bool_n, &[]);
    let nat_c = b.cnst(nat_n, &[]);
    let zero_c = b.cnst(nat_zero, &[]);
    let type0 = b.type0();

    // `Fam.{u} : Nat -> Type 0 := fun _ => (Sort u -> True) -> Bool`
    // `(Sort u -> True) : Sort (imax (u+1) 0) = Sort 0 = Prop`, so
    // `((Sort u -> True) -> Bool) : Sort (imax 0 1) = Sort 1 = Type 0` for EVERY level `u`.
    let fam_n = b.name(&["Fam"]);
    let dom_u = b.pi(&[sort_u], true_c);
    let body_ty = b.pi(&[dom_u], bool_c);
    b.push_decl(Decl::Definition {
        name: fam_n,
        level_params: Box::new([u]),
        ty: b.pi(&[nat_c], type0),
        val: b.lam(&[nat_c], body_ty),
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([fam_n]),
    });

    let fam0 = b.app(b.cnst(fam_n, &[LevelId::ZERO]), &[zero_c]);
    let fam1 = b.app(b.cnst(fam_n, &[l1]), &[zero_c]);
    let eq2 = b.cnst(eq_n, &[l2]);
    let refl2 = b.cnst(eq_refl, &[l2]);
    let thm_n = b.name(&["closureLevelBad"]);
    b.push_decl(Decl::Theorem {
        name: thm_n,
        level_params: Box::new([]),
        ty: b.app(eq2, &[type0, fam0, fam1]),
        val: b.app(refl2, &[type0, fam0]),
        all: Box::new([thm_n]),
    });
    assert_rejected_all_threads(
        &b.finish(),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "closure level_subst mismatch must be rejected",
    );
}

// ============================================================================
// 2. `Proj` Safety Matrix (Arena 089-094 + Runtime Subst + Non-Structures)
// ============================================================================

#[test]
fn m4_proj_non_single_ctor_and_multi_ctor_rejected() {
    // 1. 0-ctor inductive (`False`)
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let false_c = b.cnst(false_n, &[]);
        let ax = b.name(&["f"]);
        b.push_decl(Decl::Axiom {
            name: ax,
            level_params: Box::new([]),
            ty: false_c,
            is_unsafe: false,
        });
        let d = b.name(&["bad0"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: false_c,
            val: b.proj(false_n, 0, b.cnst(ax, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_NOT_STRUCT"),
            "0-ctor proj must reject",
        );
    }

    // 2. Multi-ctor inductive (`Bool`, `088_projNotStruct`)
    {
        let b = Builder::new();
        let (bool_n, _, true_n, _) = b.add_bool();
        let bool_c = b.cnst(bool_n, &[]);
        let true_c = b.cnst(true_n, &[]);
        let d = b.name(&["badMulti"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: bool_c,
            val: b.proj(bool_n, 0, true_c),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_NOT_STRUCT"),
            "multi-ctor Bool proj must reject",
        );
    }
}

#[test]
fn m4_proj_indexed_mutual_and_recursive_rejected() {
    // 1. Indexed single-ctor inductive with 0 fields (`Eq`, `num_indices == 1`, `num_fields == 0`):
    //    field 0 is out of bounds (`PROJ_OOB`).
    {
        let b = Builder::new();
        let (eq_n, refl_n, _) = b.add_eq();
        let (true_n, intro_n) = b.add_true();
        let true_c = b.cnst(true_n, &[]);
        let intro_c = b.cnst(intro_n, &[]);
        let eq_tt = b.app(b.cnst(eq_n, &[LevelId::ZERO]), &[true_c, intro_c, intro_c]);
        let r = b.app(b.cnst(refl_n, &[LevelId::ZERO]), &[true_c, intro_c]);
        let d = b.name(&["badIdx"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: eq_tt,
            val: b.proj(eq_n, 0, r),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_OOB"),
            "0-field indexed inductive proj must reject as out of bounds",
        );
    }

    // 1b. Lean 4.36 compatibility: saturated single-ctor indexed inductive WITH 1 field
    //     (`IdxWrap : True -> Type 0 | mk (x : True) : IdxWrap x`) allows in-bounds `Expr.proj`,
    //     while rejecting out-of-bounds fields (`PROJ_OOB`).
    {
        let build_idx_wrap = |proj_idx: u32| {
            let b = Builder::new();
            let type0 = b.type0();
            let u = b.name(&["u"]);
            let lu = b.l_param(u);
            let sort_u = b.sort(lu);
            let (true_n, intro_n) = b.add_true();
            let true_c = b.cnst(true_n, &[]);
            let intro_c = b.cnst(intro_n, &[]);
            let iw_n = b.name(&["IdxWrap"]);
            let iw_mk = b.name(&["IdxWrap", "mk"]);
            let iw_rec = b.name(&["IdxWrap", "rec"]);
            let iw_c = b.cnst(iw_n, &[]);
            let mk_c = b.cnst(iw_mk, &[]);
            let b0 = b.bvar(0);
            let b1 = b.bvar(1);
            let b3 = b.bvar(3);
            let iw_ty = b.pi(&[true_c], type0);
            let mk_ty = b.pi(&[true_c], b.app(iw_c, &[b0]));
            let mot_ty = b.pi(&[true_c, b.app(iw_c, &[b0])], sort_u);
            let min_ty = b.pi(&[true_c], b.app(b1, &[b0, b.app(mk_c, &[b0])]));
            let rec_ty = b.pi(
                &[mot_ty, min_ty, true_c, b.app(iw_c, &[b0])],
                b.app(b3, &[b1, b0]),
            );
            let rhs = b.lam(&[mot_ty, min_ty, true_c], b.app(b1, &[b0]));
            b.push_inductive_block(
                vec![InductiveInfo {
                    name: iw_n,
                    level_params: Box::new([]),
                    ty: iw_ty,
                    num_params: 0,
                    num_indices: 1,
                    all: Box::new([iw_n]),
                    ctors: Box::new([iw_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: iw_mk,
                    level_params: Box::new([]),
                    ty: mk_ty,
                    indep_ind: iw_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: iw_rec,
                    level_params: Box::new([u]),
                    ty: rec_ty,
                    all: Box::new([iw_n]),
                    num_params: 0,
                    num_indices: 1,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::new([RecursorRule {
                        ctor: iw_mk,
                        nfields: 1,
                        rhs,
                    }]),
                    k: false,
                    is_unsafe: false,
                }],
            );
            let d = b.name(&["idxFieldProj"]);
            b.push_decl(Decl::Definition {
                name: d,
                level_params: Box::new([]),
                ty: true_c,
                val: b.proj(iw_n, proj_idx, b.app(mk_c, &[intro_c])),
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([d]),
            });
            b.finish()
        };
        assert_accepted_all_threads(
            &build_idx_wrap(0),
            CheckPolicy::StrictArena,
            "Lean 4.36 saturated 1-field indexed single-ctor proj must accept",
        );
        assert_rejected_all_threads(
            &build_idx_wrap(1),
            CheckPolicy::StrictArena,
            Some("PROJ_OOB"),
            "out-of-bounds indexed single-ctor proj must reject with PROJ_OOB",
        );
    }

    // 1c. Indexed Prop single-ctor inductive projecting data (`IdxProp : True -> Prop | mk (x : Bool) : IdxProp True.intro`)
    //     MUST still reject with `PROJ_DATA_FROM_PROP`.
    {
        let b = Builder::new();
        let prop = b.prop();
        let (true_n, intro_n) = b.add_true();
        let true_c = b.cnst(true_n, &[]);
        let intro_c = b.cnst(intro_n, &[]);
        let (bool_n, _, true_b, _) = b.add_bool();
        let bool_c = b.cnst(bool_n, &[]);
        let true_b_c = b.cnst(true_b, &[]);
        let ip_n = b.name(&["IdxProp"]);
        let ip_mk = b.name(&["IdxProp", "mk"]);
        let ip_rec = b.name(&["IdxProp", "rec"]);
        let ip_c = b.cnst(ip_n, &[]);
        let mk_c = b.cnst(ip_mk, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b3 = b.bvar(3);
        let ip_ty = b.pi(&[true_c], prop);
        let mk_ty = b.pi(&[bool_c], b.app(ip_c, &[intro_c]));
        let mot_ty = b.pi(&[true_c, b.app(ip_c, &[b0])], prop);
        let min_ty = b.pi(&[bool_c], b.app(b1, &[intro_c, b.app(mk_c, &[b0])]));
        let rec_ty = b.pi(
            &[mot_ty, min_ty, true_c, b.app(ip_c, &[b0])],
            b.app(b3, &[b1, b0]),
        );
        let rhs = b.lam(&[mot_ty, min_ty, bool_c], b.app(b1, &[b0]));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: ip_n,
                level_params: Box::new([]),
                ty: ip_ty,
                num_params: 0,
                num_indices: 1,
                all: Box::new([ip_n]),
                ctors: Box::new([ip_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ip_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: ip_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: ip_rec,
                level_params: Box::new([]),
                ty: rec_ty,
                all: Box::new([ip_n]),
                num_params: 0,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: ip_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let d = b.name(&["badIdxPropData"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: bool_c,
            val: b.proj(ip_n, 0, b.app(mk_c, &[true_b_c])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_DATA_FROM_PROP"),
            "data projection from indexed Prop inductive must reject with PROJ_DATA_FROM_PROP",
        );
    }

    // 2. Mutual inductive (`all.len() == 2`)
    {
        let b = Builder::new();
        let prop = b.prop();
        let a_n = b.name(&["MutA"]);
        let b_n = b.name(&["MutB"]);
        let a_mk = b.name(&["MutA", "mk"]);
        let b_mk = b.name(&["MutB", "mk"]);
        let a_rec = b.name(&["MutA", "rec"]);
        let b_rec = b.name(&["MutB", "rec"]);
        let a_c = b.cnst(a_n, &[]);
        let b_c = b.cnst(b_n, &[]);
        let amk_c = b.cnst(a_mk, &[]);
        let bmk_c = b.cnst(b_mk, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let mot_a = b.pi(&[a_c], prop);
        let mot_b = b.pi(&[b_c], prop);
        let min_a = b.app(b1, &[amk_c]);
        let min_b = b.app(b1, &[bmk_c]);
        let rec_a_ty = b.pi(&[mot_a, mot_b, min_a, min_b, a_c], b.app(b4, &[b0]));
        let rec_b_ty = b.pi(&[mot_a, mot_b, min_a, min_b, b_c], b.app(b3, &[b0]));
        let rhs_a = b.lam(&[mot_a, mot_b, min_a, min_b], b1);
        let rhs_b = b.lam(&[mot_a, mot_b, min_a, min_b], b0);

        b.push_inductive_block(
            vec![
                InductiveInfo {
                    name: a_n,
                    level_params: Box::new([]),
                    ty: prop,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([a_n, b_n]),
                    ctors: Box::new([a_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                },
                InductiveInfo {
                    name: b_n,
                    level_params: Box::new([]),
                    ty: prop,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([a_n, b_n]),
                    ctors: Box::new([b_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                },
            ],
            vec![
                ConstructorInfo {
                    name: a_mk,
                    level_params: Box::new([]),
                    ty: a_c,
                    indep_ind: a_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: b_mk,
                    level_params: Box::new([]),
                    ty: b_c,
                    indep_ind: b_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![
                RecursorInfo {
                    name: a_rec,
                    level_params: Box::new([]),
                    ty: rec_a_ty,
                    all: Box::new([a_n, b_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([RecursorRule {
                        ctor: a_mk,
                        nfields: 0,
                        rhs: rhs_a,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: b_rec,
                    level_params: Box::new([]),
                    ty: rec_b_ty,
                    all: Box::new([a_n, b_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([RecursorRule {
                        ctor: b_mk,
                        nfields: 0,
                        rhs: rhs_b,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
            ],
        );

        let d = b.name(&["badMutProj"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: a_c,
            val: b.proj(a_n, 0, amk_c),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_OOB"),
            "zero-field mutual inductive proj must reject as out of range",
        );
    }

    // 3. Recursive single-ctor inductive (`RecBox : Type 0 | mk (next : RecBox) : RecBox`)
    {
        let b = Builder::new();
        let type0 = b.type0();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let rb_n = b.name(&["RecBox"]);
        let rb_mk = b.name(&["RecBox", "mk"]);
        let rb_rec = b.name(&["RecBox", "rec"]);
        let rb_c = b.cnst(rb_n, &[]);
        let mk_c = b.cnst(rb_mk, &[]);
        let rec_c = b.cnst(rb_rec, &[lu]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let mk_ty = b.pi(&[rb_c], rb_c);
        let mot_ty = b.pi(&[rb_c], sort_u);
        let ih_ty = b.app(b1, &[b0]);
        let minor_ret = b.app(b2, &[b.app(mk_c, &[b1])]);
        let minor_ty = b.pi(&[rb_c, ih_ty], minor_ret);
        let rec_ty = b.pi(&[mot_ty, minor_ty, rb_c], b.app(b2, &[b0]));
        let rec_call = b.app(rec_c, &[b2, b1, b0]);
        let rhs = b.lam(&[mot_ty, minor_ty, rb_c], b.app(b1, &[b0, rec_call]));

        b.push_inductive_block(
            vec![InductiveInfo {
                name: rb_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([rb_n]),
                ctors: Box::new([rb_mk]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: rb_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: rb_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rb_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([rb_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: rb_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let x_n = b.name(&["x"]);
        b.push_decl(Decl::Axiom {
            name: x_n,
            level_params: Box::new([]),
            ty: rb_c,
            is_unsafe: false,
        });
        let d = b.name(&["recProjAllowed"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: rb_c,
            val: b.proj(rb_n, 0, b.cnst(x_n, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        // Lean 4 `infer_proj` allows `Expr.proj` on recursive single-ctor 0-index non-mutual
        // structures (`is_structure_like`), while Structure-Eta remains strictly disabled (`!is_rec`).
        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "recursive single-ctor 0-index non-mutual proj must accept (Lean 4 is_structure_like)",
        );
    }

    // 4. Mutual 1-ctor 0-index Type structure (`MutS1 | mk (x : MutS2) : MutS1`, `MutS2 | mk : MutS2`):
    //    Lean 4 `infer_proj` allows `Expr.proj` (e.g. `Lean.Meta.Grind.Arith.CommRing.EqCnstr.id`),
    //    while `Prop` mutual structure projecting a non-`Prop` field MUST STILL REJECT.
    {
        let b = Builder::new();
        let type0 = b.type0();
        let prop = b.prop();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);

        let s1_n = b.name(&["MutS1"]);
        let s2_n = b.name(&["MutS2"]);
        let s1_mk = b.name(&["MutS1", "mk"]);
        let s2_mk = b.name(&["MutS2", "mk"]);
        let s1_rec = b.name(&["MutS1", "rec"]);
        let s2_rec = b.name(&["MutS2", "rec"]);
        let s1_c = b.cnst(s1_n, &[]);
        let s2_c = b.cnst(s2_n, &[]);
        let s1_mk_c = b.cnst(s1_mk, &[]);
        let s2_mk_c = b.cnst(s2_mk, &[]);
        let s2_rec_c = b.cnst(s2_rec, &[lu]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let mot_1 = b.pi(&[s1_c], sort_u);
        let mot_2 = b.pi(&[s2_c], sort_u);
        // Under [mot_1, mot_2, x: MutS2, ih: mot_2 x]: mot_1 (MutS1.mk x)
        let min_1_ih = b.app(b1, &[b0]);
        let min_1_ret = b.app(b3, &[b.app(s1_mk_c, &[b1])]);
        let min_1 = b.pi(&[s2_c, min_1_ih], min_1_ret);
        let min_2 = b.app(b1, &[s2_mk_c]);
        let rec_1_ty = b.pi(&[mot_1, mot_2, min_1, min_2, s1_c], b.app(b4, &[b0]));
        let rec_2_ty = b.pi(&[mot_1, mot_2, min_1, min_2, s2_c], b.app(b3, &[b0]));
        let ih_call = b.app(s2_rec_c, &[b4, b3, b2, b1, b0]);
        let rhs_1 = b.lam(
            &[mot_1, mot_2, min_1, min_2, s2_c],
            b.app(b2, &[b0, ih_call]),
        );
        let rhs_2 = b.lam(&[mot_1, mot_2, min_1, min_2], b0);

        b.push_inductive_block(
            vec![
                InductiveInfo {
                    name: s1_n,
                    level_params: Box::new([]),
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([s1_n, s2_n]),
                    ctors: Box::new([s1_mk]),
                    num_nested: 0,
                    is_rec: true,
                    is_unsafe: false,
                    is_reflexive: false,
                },
                InductiveInfo {
                    name: s2_n,
                    level_params: Box::new([]),
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([s1_n, s2_n]),
                    ctors: Box::new([s2_mk]),
                    num_nested: 0,
                    is_rec: true,
                    is_unsafe: false,
                    is_reflexive: false,
                },
            ],
            vec![
                ConstructorInfo {
                    name: s1_mk,
                    level_params: Box::new([]),
                    ty: b.pi(&[s2_c], s1_c),
                    indep_ind: s1_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: s2_mk,
                    level_params: Box::new([]),
                    ty: s2_c,
                    indep_ind: s2_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![
                RecursorInfo {
                    name: s1_rec,
                    level_params: Box::new([u]),
                    ty: rec_1_ty,
                    all: Box::new([s1_n, s2_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([RecursorRule {
                        ctor: s1_mk,
                        nfields: 1,
                        rhs: rhs_1,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: s2_rec,
                    level_params: Box::new([u]),
                    ty: rec_2_ty,
                    all: Box::new([s1_n, s2_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([RecursorRule {
                        ctor: s2_mk,
                        nfields: 0,
                        rhs: rhs_2,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
            ],
        );

        let s_ax = b.name(&["mutS"]);
        b.push_decl(Decl::Axiom {
            name: s_ax,
            level_params: Box::new([]),
            ty: s1_c,
            is_unsafe: false,
        });
        let ok_d = b.name(&["mutStructProjOk"]);
        b.push_decl(Decl::Definition {
            name: ok_d,
            level_params: Box::new([]),
            ty: s2_c,
            val: b.proj(s1_n, 0, b.cnst(s_ax, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([ok_d]),
        });
        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "mutual single-ctor 0-index Type structure proj must accept (Lean 4 EqCnstr.id parity)",
        );
        let _ = prop;
    }

    // 5. Mutual single-ctor `Prop` structure projecting a non-`Prop` field MUST REJECT!
    {
        let b = Builder::new();
        let prop = b.prop();
        let type0 = b.type0();
        let p1_n = b.name(&["MutP1"]);
        let p2_n = b.name(&["MutP2"]);
        let p1_mk = b.name(&["MutP1", "mk"]);
        let p2_mk = b.name(&["MutP2", "mk"]);
        let p1_rec = b.name(&["MutP1", "rec"]);
        let p2_rec = b.name(&["MutP2", "rec"]);
        let p1_c = b.cnst(p1_n, &[]);
        let p2_c = b.cnst(p2_n, &[]);
        let p1_mk_c = b.cnst(p1_mk, &[]);
        let p2_mk_c = b.cnst(p2_mk, &[]);
        let nat_n = b.name(&["MutNat"]);
        b.push_decl(Decl::Axiom {
            name: nat_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let nat_c = b.cnst(nat_n, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let mot_1 = b.pi(&[p1_c], prop);
        let mot_2 = b.pi(&[p2_c], prop);
        let min_1 = b.pi(&[nat_c], b.app(b2, &[b.app(p1_mk_c, &[b0])]));
        let min_2 = b.app(b1, &[p2_mk_c]);
        let rec_1_ty = b.pi(&[mot_1, mot_2, min_1, min_2, p1_c], b.app(b4, &[b0]));
        let rec_2_ty = b.pi(&[mot_1, mot_2, min_1, min_2, p2_c], b.app(b3, &[b0]));
        let rhs_1 = b.lam(&[mot_1, mot_2, min_1, min_2, nat_c], b.app(b2, &[b0]));
        let rhs_2 = b.lam(&[mot_1, mot_2, min_1, min_2], b0);

        b.push_inductive_block(
            vec![
                InductiveInfo {
                    name: p1_n,
                    level_params: Box::new([]),
                    ty: prop,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([p1_n, p2_n]),
                    ctors: Box::new([p1_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                },
                InductiveInfo {
                    name: p2_n,
                    level_params: Box::new([]),
                    ty: prop,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([p1_n, p2_n]),
                    ctors: Box::new([p2_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                },
            ],
            vec![
                ConstructorInfo {
                    name: p1_mk,
                    level_params: Box::new([]),
                    ty: b.pi(&[nat_c], p1_c),
                    indep_ind: p1_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: p2_mk,
                    level_params: Box::new([]),
                    ty: p2_c,
                    indep_ind: p2_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![
                RecursorInfo {
                    name: p1_rec,
                    level_params: Box::new([]),
                    ty: rec_1_ty,
                    all: Box::new([p1_n, p2_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([RecursorRule {
                        ctor: p1_mk,
                        nfields: 1,
                        rhs: rhs_1,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: p2_rec,
                    level_params: Box::new([]),
                    ty: rec_2_ty,
                    all: Box::new([p1_n, p2_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([RecursorRule {
                        ctor: p2_mk,
                        nfields: 0,
                        rhs: rhs_2,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
            ],
        );

        let p_ax = b.name(&["mutP"]);
        b.push_decl(Decl::Axiom {
            name: p_ax,
            level_params: Box::new([]),
            ty: p1_c,
            is_unsafe: false,
        });
        let bad_d = b.name(&["badMutPropProj"]);
        b.push_decl(Decl::Definition {
            name: bad_d,
            level_params: Box::new([]),
            ty: nat_c,
            val: b.proj(p1_n, 0, b.cnst(p_ax, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([bad_d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_DATA_FROM_PROP"),
            "mutual Prop structure projecting non-Prop field MUST reject",
        );
    }
}

#[test]
fn m4_quot_reserved_names_allowed_siblings_accepted() {
    for path in [&["Quot", "other"][..], &["Quot", "sound"][..]] {
        let b = Builder::new();
        let n = b.name(path);
        b.push_decl(Decl::Axiom {
            name: n,
            level_params: Box::new([]),
            ty: b.prop(),
            is_unsafe: false,
        });
        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "non-reserved sibling names under Quot namespace must accept",
        );
    }
}

#[test]
fn m4_quot_reserved_names_rejected() {
    for path in [
        &["Quot"][..],
        &["Quot", "mk"][..],
        &["Quot", "lift"][..],
        &["Quot", "ind"][..],
    ] {
        // 1. Plain Axiom claiming reserved quotient name
        {
            let b = Builder::new();
            let n = b.name(path);
            b.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: b.prop(),
                is_unsafe: false,
            });
            assert_rejected_all_threads(
                &b.finish(),
                CheckPolicy::StrictArena,
                Some("RESERVED_QUOT_NAME"),
                "axiom claiming reserved quotient name must reject",
            );
        }
        // 2. Definition claiming reserved quotient name
        {
            let b = Builder::new();
            let n = b.name(path);
            b.push_decl(Decl::Definition {
                name: n,
                level_params: Box::new([]),
                ty: b.type0(),
                val: b.prop(),
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([n]),
            });
            assert_rejected_all_threads(
                &b.finish(),
                CheckPolicy::StrictArena,
                Some("RESERVED_QUOT_NAME"),
                "definition claiming reserved quotient name must reject",
            );
        }
    }
}

#[test]
fn m4_proj_nested_inductive_and_out_of_bounds_rejected() {
    // 1. Nested single-ctor 0-index non-mutual inductive (`NestedWrap | mk (child : Box.{0} NestedWrap)`)
    // matches Lean 4's `Lean.Doc.Part.content` (#195): `Expr.proj` is accepted.
    {
        let b = Builder::new();
        let (box_n, box_mk) = b.add_box_inductive();
        let nw_n = b.name(&["NestedWrap"]);
        let nw_mk = b.name(&["NestedWrap", "mk"]);
        let nw_rec = b.name(&["NestedWrap", "rec"]);
        let nw_rec1 = b.name(&["NestedWrap", "rec_1"]);
        let u1 = b.name(&["u_1"]);
        let lu1 = b.l_param(u1);
        let sort_u1 = b.sort(lu1);
        let type0 = b.type0();

        let nw_c = b.cnst(nw_n, &[]);
        let mk_c = b.cnst(nw_mk, &[]);
        let box0 = b.cnst(box_n, &[LevelId::ZERO]);
        let box_mk0 = b.cnst(box_mk, &[LevelId::ZERO]);
        let box_nw = b.app(box0, &[nw_c]);
        let rec_c = b.cnst(nw_rec, &[lu1]);
        let rec1_c = b.cnst(nw_rec1, &[lu1]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let mk_ty = b.pi(&[box_nw], nw_c);
        let mot1 = b.pi(&[nw_c], sort_u1);
        let mot2 = b.pi(&[box_nw], sort_u1);

        let m_mk_ih = b.app(b1, &[b0]);
        let m_mk_ret = b.app(b3, &[b.app(mk_c, &[b1])]);
        let m_mk = b.pi(&[box_nw, m_mk_ih], m_mk_ret);

        let m_bmk_ih = b.app(b3, &[b0]);
        let m_bmk_ret = b.app(b3, &[b.app(box_mk0, &[nw_c, b1])]);
        let m_bmk = b.pi(&[nw_c, m_bmk_ih], m_bmk_ret);

        let rec_ty = b.pi(&[mot1, mot2, m_mk, m_bmk, nw_c], b.app(b4, &[b0]));
        let rec1_ty = b.pi(&[mot1, mot2, m_mk, m_bmk, box_nw], b.app(b3, &[b0]));

        let rhs_mk = b.lam(
            &[mot1, mot2, m_mk, m_bmk, box_nw],
            b.app(b2, &[b0, b.app(rec1_c, &[b4, b3, b2, b1, b0])]),
        );
        let rhs_bmk = b.lam(
            &[mot1, mot2, m_mk, m_bmk, nw_c],
            b.app(b1, &[b0, b.app(rec_c, &[b4, b3, b2, b1, b0])]),
        );

        b.push_inductive_block(
            vec![InductiveInfo {
                name: nw_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nw_n]),
                ctors: Box::new([nw_mk]),
                num_nested: 1,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: nw_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: nw_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![
                RecursorInfo {
                    name: nw_rec,
                    level_params: Box::new([u1]),
                    ty: rec_ty,
                    all: Box::new([nw_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
                    rules: Box::new([RecursorRule {
                        ctor: nw_mk,
                        nfields: 1,
                        rhs: rhs_mk,
                    }]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: nw_rec1,
                    level_params: Box::new([u1]),
                    ty: rec1_ty,
                    all: Box::new([nw_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 2,
                    num_minors: 2,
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

        let x_n = b.name(&["x"]);
        b.push_decl(Decl::Axiom {
            name: x_n,
            level_params: Box::new([]),
            ty: nw_c,
            is_unsafe: false,
        });
        let d = b.name(&["nestedProjAllowed"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: box_nw,
            val: b.proj(nw_n, 0, b.cnst(x_n, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "nested single-ctor 0-index non-mutual proj must accept (#195)",
        );
    }

    // 2. Out-of-bounds field index (`087_projOutOfRange`) & struct_name mismatch
    {
        let b = Builder::new();
        let (bool_n, _, true_n, _) = b.add_bool();
        let (box_n, box_mk) = b.add_box_inductive();
        let bool_c = b.cnst(bool_n, &[]);
        let true_c = b.cnst(true_n, &[]);
        let box_val = b.app(b.cnst(box_mk, &[LevelId::ZERO]), &[bool_c, true_c]);
        let d = b.name(&["oobProj"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: bool_c,
            val: b.proj(box_n, 1, box_val),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_OOB"),
            "out-of-bounds field index must reject",
        );

        let b2 = Builder::new();
        let (bool_n2, _, true_n2, _) = b2.add_bool();
        let (_box_n2, box_mk2) = b2.add_box_inductive();
        let (unit_n2, _) = b2.add_true();
        let bool_c2 = b2.cnst(bool_n2, &[]);
        let bv2 = b2.app(
            b2.cnst(box_mk2, &[LevelId::ZERO]),
            &[bool_c2, b2.cnst(true_n2, &[])],
        );
        let d2 = b2.name(&["wrongStructProj"]);
        b2.push_decl(Decl::Definition {
            name: d2,
            level_params: Box::new([]),
            ty: bool_c2,
            val: b2.proj(unit_n2, 0, bv2),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d2]),
        });
        assert_rejected_all_threads(
            &b2.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_NAME_MISMATCH"),
            "mismatched struct name on 0-field struct must reject",
        );

        let b3 = Builder::new();
        let (bool_n3, _, true_n3, _) = b3.add_bool();
        let (_box_n3, box_mk3) = b3.add_box_inductive();
        let (pb_n3, _) = b3.add_prop_box();
        let bool_c3 = b3.cnst(bool_n3, &[]);
        let bv3 = b3.app(
            b3.cnst(box_mk3, &[LevelId::ZERO]),
            &[bool_c3, b3.cnst(true_n3, &[])],
        );
        let d3 = b3.name(&["mismatch1FieldStructProj"]);
        b3.push_decl(Decl::Definition {
            name: d3,
            level_params: Box::new([]),
            ty: bool_c3,
            val: b3.proj(pb_n3, 0, bv3),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d3]),
        });
        assert_rejected_all_threads(
            &b3.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_NAME_MISMATCH"),
            "mismatched 1-field struct name must reject with PROJ_NAME_MISMATCH",
        );

        let b4 = Builder::new();
        let (bool_n4, _, true_n4, _) = b4.add_bool();
        let bool_c4 = b4.cnst(bool_n4, &[]);
        let ghost_n = b4.name(&["GhostStruct"]);
        let d4 = b4.name(&["unknownStructProj"]);
        b4.push_decl(Decl::Definition {
            name: d4,
            level_params: Box::new([]),
            ty: bool_c4,
            val: b4.proj(ghost_n, 0, b4.cnst(true_n4, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d4]),
        });
        assert_rejected_all_threads(
            &b4.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_NAME_MISMATCH"),
            "unknown struct name in Proj must reject",
        );
    }
}

fn check_prop_structure_field(field_idx: u32, expect_accept: bool) {
    let b = Builder::new();
    let (true_n, _) = b.add_true();
    let (bool_n, _, _, _) = b.add_bool();
    let (eq_n, _, _) = b.add_eq();
    let true_c = b.cnst(true_n, &[]);
    let bool_c = b.cnst(bool_n, &[]);
    let ps_n = b.add_prop_structure(true_c, bool_c, eq_n);
    let ps_c = b.cnst(ps_n, &[]);

    let x_n = b.name(&["x"]);
    b.push_decl(Decl::Axiom {
        name: x_n,
        level_params: Box::new([]),
        ty: ps_c,
        is_unsafe: false,
    });
    let x_c = b.cnst(x_n, &[]);
    let p = b.proj(ps_n, field_idx, x_c);

    let (ret_ty, is_thm) = match field_idx {
        0 | 2 | 5 => (true_c, true),
        1 | 3 => (bool_c, false),
        4 => {
            let l1 = b.l_succ(LevelId::ZERO);
            let eq1 = b.cnst(eq_n, &[l1]);
            let p3 = b.proj(ps_n, 3, x_c);
            (b.app(eq1, &[bool_c, p3, p3]), true)
        }
        _ => unreachable!(),
    };

    let decl_n = b.name(&[&format!("projField{field_idx}")]);
    if is_thm {
        b.push_decl(Decl::Theorem {
            name: decl_n,
            level_params: Box::new([]),
            ty: ret_ty,
            val: p,
            all: Box::new([decl_n]),
        });
    } else {
        b.push_decl(Decl::Definition {
            name: decl_n,
            level_params: Box::new([]),
            ty: ret_ty,
            val: p,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([decl_n]),
        });
    }

    let arena = b.finish();
    if expect_accept {
        assert_accepted_all_threads(
            &arena,
            CheckPolicy::StrictArena,
            &format!("PropStructure field {field_idx}"),
        );
    } else {
        let code = if field_idx >= 5 {
            "PROJ_DEP_DATA_FROM_PROP"
        } else {
            "PROJ_DATA_FROM_PROP"
        };
        assert_rejected_all_threads(
            &arena,
            CheckPolicy::StrictArena,
            Some(code),
            &format!("PropStructure field {field_idx}"),
        );
    }
}

#[test]
fn m4_proj_matrix_089_091_valid_prop_projs_accepted() {
    check_prop_structure_field(0, true); // 089_projProp1
    check_prop_structure_field(2, true); // 091_projProp3 (skips independent Data field 1)
}

#[test]
fn m4_proj_matrix_090_092_093_094_invalid_prop_projs_rejected() {
    check_prop_structure_field(1, false); // 090_projProp2 (Data field)
    check_prop_structure_field(3, false); // 092_projProp4 (Data field depended on by 4)
    check_prop_structure_field(4, false); // 093_projProp5 (Prop field depending on Data field 3)
    check_prop_structure_field(5, false); // 094_projProp6 (Prop field following dependent Data field 3)
}

#[test]
fn m4_proj_param_prop_imax_prop_and_polymorphic_struct() {
    // 1. `PBox (α : Type 0) : Prop | mk (x : α) : PBox α` (`proj-of-param-prop`)
    {
        let b = Builder::new();
        let (bool_n, _, _, _) = b.add_bool();
        let prop = b.prop();
        let type0 = b.type0();
        let bool_c = b.cnst(bool_n, &[]);
        let pbox_n = b.name(&["PBox"]);
        let pbox_mk = b.name(&["PBox", "mk"]);
        let pbox_rec = b.name(&["PBox", "rec"]);
        let pbox_c = b.cnst(pbox_n, &[]);
        let mk_c = b.cnst(pbox_mk, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let ind_ty = b.pi(&[type0], prop);
        let pbox_b1 = b.app(pbox_c, &[b1]);
        let mk_ty = b.pi(&[type0, b0], pbox_b1);
        let mot_ty = b.pi(&[b.app(pbox_c, &[b0])], prop);
        let min_ret = b.app(b1, &[b.app(mk_c, &[b2, b0])]);
        let min_ty = b.pi(&[b1], min_ret);
        let rec_ty = b.pi(
            &[type0, mot_ty, min_ty, b.app(pbox_c, &[b2])],
            b.app(b2, &[b0]),
        );
        let rhs = b.lam(&[type0, mot_ty, min_ty, b2], b.app(b1, &[b0]));

        b.push_inductive_block(
            vec![InductiveInfo {
                name: pbox_n,
                level_params: Box::new([]),
                ty: ind_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([pbox_n]),
                ctors: Box::new([pbox_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: pbox_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: pbox_n,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: pbox_rec,
                level_params: Box::new([]),
                ty: rec_ty,
                all: Box::new([pbox_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: pbox_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let x_n = b.name(&["x"]);
        b.push_decl(Decl::Axiom {
            name: x_n,
            level_params: Box::new([]),
            ty: b.app(pbox_c, &[bool_c]),
            is_unsafe: false,
        });
        let d = b.name(&["badParamPropProj"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: bool_c,
            val: b.proj(pbox_n, 0, b.cnst(x_n, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_DATA_FROM_PROP"),
            "param Prop struct projecting Bool must reject",
        );
    }

    // 2. `ImaxProp : Sort (imax 1 0) | mk (x : Bool) : ImaxProp` (`proj-of-imax-prop`, Lean #14613)
    {
        let b = Builder::new();
        let (bool_n, _, _, _) = b.add_bool();
        let l1 = b.l_succ(LevelId::ZERO);
        let s_imax = b.sort(b.l_imax(l1, LevelId::ZERO));
        let bool_c = b.cnst(bool_n, &[]);
        let ip_n = b.name(&["ImaxProp"]);
        let ip_mk = b.name(&["ImaxProp", "mk"]);
        let ip_rec = b.name(&["ImaxProp", "rec"]);
        let ip_c = b.cnst(ip_n, &[]);
        let mk_c = b.cnst(ip_mk, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let mk_ty = b.pi(&[bool_c], ip_c);
        let mot_ty = b.pi(&[ip_c], b.prop());
        let min_ty = b.pi(&[bool_c], b.app(b1, &[b.app(mk_c, &[b0])]));
        let rec_ty = b.pi(&[mot_ty, min_ty, ip_c], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot_ty, min_ty, bool_c], b.app(b1, &[b0]));

        b.push_inductive_block(
            vec![InductiveInfo {
                name: ip_n,
                level_params: Box::new([]),
                ty: s_imax,
                num_params: 0,
                num_indices: 0,
                all: Box::new([ip_n]),
                ctors: Box::new([ip_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ip_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: ip_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: ip_rec,
                level_params: Box::new([]),
                ty: rec_ty,
                all: Box::new([ip_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: ip_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let x_n = b.name(&["x"]);
        b.push_decl(Decl::Axiom {
            name: x_n,
            level_params: Box::new([]),
            ty: ip_c,
            is_unsafe: false,
        });
        let d = b.name(&["badImaxPropProj"]);
        b.push_decl(Decl::Definition {
            name: d,
            level_params: Box::new([]),
            ty: bool_c,
            val: b.proj(ip_n, 0, b.cnst(x_n, &[])),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_DATA_FROM_PROP"),
            "imax(1, 0) Prop struct projecting Bool must reject",
        );
    }

    // 3. Valid Type & Prop-field projections on `Box.{0}` and `PropBox`
    {
        let b = Builder::new();
        let (true_n, true_intro) = b.add_true();
        let (bool_n, _, true_bool, _) = b.add_bool();
        let (box_n, box_mk) = b.add_box_inductive();
        let (pb_n, pb_mk) = b.add_prop_box();
        let true_c = b.cnst(true_n, &[]);
        let intro_c = b.cnst(true_intro, &[]);
        let bool_c = b.cnst(bool_n, &[]);
        let true_bool_c = b.cnst(true_bool, &[]);

        let box0 = b.app(b.cnst(box_mk, &[LevelId::ZERO]), &[bool_c, true_bool_c]);
        let d1 = b.name(&["validBoxBoolProj"]);
        b.push_decl(Decl::Definition {
            name: d1,
            level_params: Box::new([]),
            ty: bool_c,
            val: b.proj(box_n, 0, box0),
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d1]),
        });

        let pb_val = b.app(b.cnst(pb_mk, &[]), &[true_c, intro_c]);
        let t1 = b.name(&["validBoxTrueProj"]);
        b.push_decl(Decl::Theorem {
            name: t1,
            level_params: Box::new([]),
            ty: true_c,
            val: b.proj(pb_n, 0, pb_val),
            all: Box::new([t1]),
        });

        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "valid Type and Prop-field projections",
        );
    }
}

#[test]
fn m4_proj_prop_struct_runtime_subst_and_unchecked_inner_rejected() {
    // 1. Dependent `PropDepOwner (α : Type 0) (p : α -> Prop) : Prop | mk (x : α) (h : p x)`:
    //    Projecting field 1 (`h : p (s.0)`) performs runtime param + field substitution and rejects!
    {
        let b = Builder::new();
        let (true_n, _) = b.add_true();
        let (bool_n, _, _, _) = b.add_bool();
        let prop = b.prop();
        let type0 = b.type0();
        let true_c = b.cnst(true_n, &[]);
        let bool_c = b.cnst(bool_n, &[]);

        let pdo_n = b.name(&["PropDepOwner"]);
        let pdo_mk = b.name(&["PropDepOwner", "mk"]);
        let pdo_rec = b.name(&["PropDepOwner", "rec"]);
        let pdo_c = b.cnst(pdo_n, &[]);
        let mk_c = b.cnst(pdo_mk, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let pred_ty = b.pi(&[b0], prop);
        let ind_ty = b.pi(&[type0, pred_ty], prop);
        let mk_ty = b.pi(
            &[type0, pred_ty, b1, b.app(b1, &[b0])],
            b.app(pdo_c, &[b3, b2]),
        );

        let pdo_ab = b.app(pdo_c, &[b1, b0]);
        let mot_ty = b.pi(&[pdo_ab], prop);
        let min_ret = b.app(b2, &[b.app(mk_c, &[b4, b3, b1, b0])]);
        let min_ty = b.pi(&[b2, b.app(b2, &[b0])], min_ret);
        let rec_ty = b.pi(
            &[type0, pred_ty, mot_ty, min_ty, b.app(pdo_c, &[b3, b2])],
            b.app(b2, &[b0]),
        );
        let rhs = b.lam(
            &[type0, pred_ty, mot_ty, min_ty, b3, b.app(b3, &[b0])],
            b.app(b2, &[b1, b0]),
        );

        b.push_inductive_block(
            vec![InductiveInfo {
                name: pdo_n,
                level_params: Box::new([]),
                ty: ind_ty,
                num_params: 2,
                num_indices: 0,
                all: Box::new([pdo_n]),
                ctors: Box::new([pdo_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: pdo_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: pdo_n,
                cidx: 0,
                num_params: 2,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: pdo_rec,
                level_params: Box::new([]),
                ty: rec_ty,
                all: Box::new([pdo_n]),
                num_params: 2,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: pdo_mk,
                    nfields: 2,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let pred = b.lam(&[bool_c], true_c);
        let s_n = b.name(&["s"]);
        b.push_decl(Decl::Axiom {
            name: s_n,
            level_params: Box::new([]),
            ty: b.app(pdo_c, &[bool_c, pred]),
            is_unsafe: false,
        });
        let thm_n = b.name(&["badRuntimeSubstDepProj"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: true_c,
            val: b.proj(pdo_n, 1, b.cnst(s_n, &[])),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("PROJ_DEP_DATA_FROM_PROP"),
            "Prop struct dependent runtime subst proj must reject",
        );
    }

    // 2. Unchecked inner struct expression (`other/proj-of-prop` style)
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let (_true_n, true_intro) = b.add_true();
        let (box_n, box_mk) = b.add_box_inductive();
        let false_c = b.cnst(false_n, &[]);
        let intro_c = b.cnst(true_intro, &[]);
        let l1 = b.l_succ(LevelId::ZERO);
        let ill_box = b.app(b.cnst(box_mk, &[l1]), &[false_c, intro_c]);
        let thm_n = b.name(&["badInnerProj"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: false_c,
            val: b.proj(box_n, 0, ill_box),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            "ill-typed inner struct_expr inside Proj must reject",
        );
    }
}

#[test]
fn m4_proj_valid_type_dependent_struct_and_ndjson_proj_accepted() {
    // 1. Valid Type-valued dependent structure `SigmaBool : Type 0 | mk (b : Bool) (h : Eq Bool b b)`
    {
        let b = Builder::new();
        let (bool_n, _, true_n, _) = b.add_bool();
        let (eq_n, eq_refl, _) = b.add_eq();
        let type0 = b.type0();
        let l1 = b.l_succ(LevelId::ZERO);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let bool_c = b.cnst(bool_n, &[]);
        let true_c = b.cnst(true_n, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);

        let sig_n = b.name(&["SigmaBool"]);
        let sig_mk = b.name(&["SigmaBool", "mk"]);
        let sig_rec = b.name(&["SigmaBool", "rec"]);
        let sig_c = b.cnst(sig_n, &[]);
        let mk_c = b.cnst(sig_mk, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let eq_b0_b0 = b.app(eq1, &[bool_c, b0, b0]);
        let mk_ty = b.pi(&[bool_c, eq_b0_b0], sig_c);
        let mot_ty = b.pi(&[sig_c], sort_u);
        let min_ret = b.app(b2, &[b.app(mk_c, &[b1, b0])]);
        let min_ty = b.pi(&[bool_c, eq_b0_b0], min_ret);
        let rec_ty = b.pi(&[mot_ty, min_ty, sig_c], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot_ty, min_ty, bool_c, eq_b0_b0], b.app(b2, &[b1, b0]));

        b.push_inductive_block(
            vec![InductiveInfo {
                name: sig_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([sig_n]),
                ctors: Box::new([sig_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: sig_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: sig_n,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: sig_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([sig_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: sig_mk,
                    nfields: 2,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let sb_n = b.name(&["sb"]);
        b.push_decl(Decl::Axiom {
            name: sb_n,
            level_params: Box::new([]),
            ty: sig_c,
            is_unsafe: false,
        });
        let sb_c = b.cnst(sb_n, &[]);
        let p0 = b.proj(sig_n, 0, sb_c);
        let p1 = b.proj(sig_n, 1, sb_c);

        let thm_dep_n = b.name(&["depFieldOk"]);
        b.push_decl(Decl::Theorem {
            name: thm_dep_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[bool_c, p0, p0]),
            val: p1,
            all: Box::new([thm_dep_n]),
        });

        let rfl_true = b.app(refl1, &[bool_c, true_c]);
        let concrete_sb = b.app(mk_c, &[true_c, rfl_true]);
        let concrete_p0 = b.proj(sig_n, 0, concrete_sb);
        let thm_red_n = b.name(&["projRedOk"]);
        b.push_decl(Decl::Theorem {
            name: thm_red_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[bool_c, concrete_p0, true_c]),
            val: rfl_true,
            all: Box::new([thm_red_n]),
        });
        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "valid dependent Type struct proj & reduction",
        );
    }

    // 2. Valid `Prop` field proj via `parse_ndjson` (`PAnd : Prop | mk (a : True) (b : True)`)
    let ndjson_proj = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"True\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":1,\"str\":\"intro\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":1,\"str\":\"rec\"}}\n",
        "{\"in\":4,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"il\":1,\"param\":4}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"ie\":1,\"sort\":1}\n",
        "{\"const\":{\"name\":1,\"us\":[]},\"ie\":2}\n",
        "{\"const\":{\"name\":2,\"us\":[]},\"ie\":3}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":1,\"name\":4,\"type\":2},\"ie\":4}\n",
        "{\"bvar\":0,\"ie\":5}\n",
        "{\"app\":{\"arg\":3,\"fn\":5},\"ie\":6}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":6,\"name\":4,\"type\":4},\"ie\":7}\n",
        "{\"bvar\":2,\"ie\":8}\n",
        "{\"app\":{\"arg\":5,\"fn\":8},\"ie\":9}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":9,\"name\":4,\"type\":2},\"ie\":10}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":10,\"name\":4,\"type\":6},\"ie\":11}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":11,\"name\":4,\"type\":4},\"ie\":12}\n",
        "{\"ie\":13,\"lam\":{\"binderInfo\":\"default\",\"body\":5,\"name\":4,\"type\":6}}\n",
        "{\"ie\":14,\"lam\":{\"binderInfo\":\"default\",\"body\":13,\"name\":4,\"type\":4}}\n",
        "{\"inductive\":{\"ctors\":[{\"cidx\":0,\"induct\":1,\"isUnsafe\":false,\"levelParams\":[],\"name\":2,\"numFields\":0,\"numParams\":0,\"type\":2}],\"recs\":[{\"all\":[1],\"isUnsafe\":false,\"k\":true,\"levelParams\":[4],\"name\":3,\"numIndices\":0,\"numMinors\":1,\"numMotives\":1,\"numParams\":0,\"rules\":[{\"ctor\":2,\"nfields\":0,\"rhs\":14}],\"type\":12}],\"types\":[{\"all\":[1],\"ctors\":[2],\"isRec\":false,\"isReflexive\":false,\"isUnsafe\":false,\"levelParams\":[],\"name\":1,\"numIndices\":0,\"numNested\":0,\"numParams\":0,\"type\":0}]}}\n",
        "{\"in\":5,\"str\":{\"pre\":0,\"str\":\"PAnd\"}}\n",
        "{\"in\":6,\"str\":{\"pre\":5,\"str\":\"mk\"}}\n",
        "{\"in\":7,\"str\":{\"pre\":5,\"str\":\"rec\"}}\n",
        "{\"const\":{\"name\":5,\"us\":[]},\"ie\":15}\n",
        "{\"const\":{\"name\":6,\"us\":[]},\"ie\":16}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":15,\"name\":4,\"type\":2},\"ie\":17}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":17,\"name\":4,\"type\":2},\"ie\":18}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":1,\"name\":4,\"type\":15},\"ie\":19}\n",
        "{\"bvar\":1,\"ie\":20}\n",
        "{\"app\":{\"arg\":20,\"fn\":16},\"ie\":21}\n",
        "{\"app\":{\"arg\":5,\"fn\":21},\"ie\":22}\n",
        "{\"app\":{\"arg\":22,\"fn\":8},\"ie\":23}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":23,\"name\":4,\"type\":2},\"ie\":24}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":24,\"name\":4,\"type\":2},\"ie\":25}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":9,\"name\":4,\"type\":15},\"ie\":26}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":26,\"name\":4,\"type\":25},\"ie\":27}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":27,\"name\":4,\"type\":19},\"ie\":28}\n",
        "{\"app\":{\"arg\":20,\"fn\":8},\"ie\":29}\n",
        "{\"app\":{\"arg\":5,\"fn\":29},\"ie\":30}\n",
        "{\"ie\":31,\"lam\":{\"binderInfo\":\"default\",\"body\":30,\"name\":4,\"type\":2}}\n",
        "{\"ie\":32,\"lam\":{\"binderInfo\":\"default\",\"body\":31,\"name\":4,\"type\":2}}\n",
        "{\"ie\":33,\"lam\":{\"binderInfo\":\"default\",\"body\":32,\"name\":4,\"type\":25}}\n",
        "{\"ie\":34,\"lam\":{\"binderInfo\":\"default\",\"body\":33,\"name\":4,\"type\":19}}\n",
        "{\"inductive\":{\"ctors\":[{\"cidx\":0,\"induct\":5,\"isUnsafe\":false,\"levelParams\":[],\"name\":6,\"numFields\":2,\"numParams\":0,\"type\":18}],\"recs\":[{\"all\":[5],\"isUnsafe\":false,\"k\":false,\"levelParams\":[4],\"name\":7,\"numIndices\":0,\"numMinors\":1,\"numMotives\":1,\"numParams\":0,\"rules\":[{\"ctor\":6,\"nfields\":2,\"rhs\":34}],\"type\":28}],\"types\":[{\"all\":[5],\"ctors\":[6],\"isRec\":false,\"isReflexive\":false,\"isUnsafe\":false,\"levelParams\":[],\"name\":5,\"numIndices\":0,\"numNested\":0,\"numParams\":0,\"type\":0}]}}\n",
        "{\"in\":8,\"str\":{\"pre\":0,\"str\":\"pa\"}}\n",
        "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[],\"name\":8,\"type\":15}}\n",
        "{\"const\":{\"name\":8,\"us\":[]},\"ie\":35}\n",
        "{\"ie\":36,\"proj\":{\"idx\":1,\"struct\":35,\"typeName\":5}}\n",
        "{\"in\":9,\"str\":{\"pre\":0,\"str\":\"okPropProj\"}}\n",
        "{\"thm\":{\"all\":[9],\"levelParams\":[],\"name\":9,\"type\":2,\"value\":36}}\n",
    );
    let arena = parse_ndjson(ndjson_proj.as_bytes()).expect("valid ndjson proj");
    assert_accepted_all_threads(&arena, CheckPolicy::StrictArena, "ndjson valid Prop proj");
}

// ============================================================================
// 3. Native 1+14 `Nat` Arithmetic & DoS Guard
// ============================================================================

#[test]
fn m4_nat_1_plus_14_u64_and_biguint_positive_accepts() {
    let b = Builder::new();
    let (eq_n, eq_refl, _) = b.add_eq();
    let (bool_n, bool_false_n, bool_true_n, _) = b.add_bool();
    let (nat_n, _, nat_succ_n, _) = b.add_nat();
    let ops = b.add_nat_14_ops(nat_n, bool_n);

    let l1 = b.l_succ(LevelId::ZERO);
    let nat_c = b.cnst(nat_n, &[]);
    let bool_c = b.cnst(bool_n, &[]);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);
    let succ_c = b.cnst(nat_succ_n, &[]);
    let true_c = b.cnst(bool_true_n, &[]);
    let false_c = b.cnst(bool_false_n, &[]);

    let n0 = b.nat_u64(0);
    let n1 = b.nat_u64(1);
    let n2 = b.nat_u64(2);
    let n5 = b.nat_u64(5);
    let n17 = b.nat_u64(17);
    let n64 = b.nat_u64(64);
    let n2p32 = b.nat_u64(1u64 << 32);
    let n_u64_max = b.nat_u64(u64::MAX);
    let big_2p64 = BigUint::from(1u128 << 64);
    let n_2p64 = b.nat_big(&big_2p64);
    let n_2p64_p5 = b.nat_big(&(&big_2p64 + 5u64));
    let big_2p128 = BigUint::from(1u128) << 128;
    let n_2p128 = b.nat_big(&big_2p128);
    let big_2p128_p17 = &big_2p128 + 17u64;
    let n_2p128_p17 = b.nat_big(&big_2p128_p17);
    let big_2p80 = BigUint::from(1u128) << 80;
    let n_g1 = b.nat_big(&(&big_2p80 + 9u64));
    let n_g2 = b.nat_big(&(&big_2p80 + 19u64));

    let add_nat_eq_thm = |name_s: &str, lhs: ExprId, rhs: ExprId| {
        let thm_n = b.name(&[name_s]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, lhs, rhs]),
            val: b.app(refl1, &[nat_c, rhs]),
            all: Box::new([thm_n]),
        });
    };

    add_nat_eq_thm("nat_succ_max", b.app(succ_c, &[n_u64_max]), n_2p64);
    add_nat_eq_thm(
        "nat_add_max",
        b.app(b.cnst(ops.add, &[]), &[n_u64_max, n1]),
        n_2p64,
    );
    let n_2p129_p17 = b.nat_big(&(&big_2p128 + &big_2p128_p17));
    add_nat_eq_thm(
        "nat_add_big",
        b.app(b.cnst(ops.add, &[]), &[n_2p128, n_2p128_p17]),
        n_2p129_p17,
    );
    add_nat_eq_thm(
        "nat_sub_trunc",
        b.app(b.cnst(ops.sub, &[]), &[n_u64_max, n_2p64]),
        n0,
    );
    add_nat_eq_thm(
        "nat_sub_demote",
        b.app(b.cnst(ops.sub, &[]), &[n_2p64_p5, n_2p64]),
        n5,
    );
    add_nat_eq_thm(
        "nat_mul_promote",
        b.app(b.cnst(ops.mul, &[]), &[n2p32, n2p32]),
        n_2p64,
    );
    add_nat_eq_thm(
        "nat_mul_big",
        b.app(b.cnst(ops.mul, &[]), &[n_2p64, n_2p64]),
        n_2p128,
    );
    add_nat_eq_thm(
        "nat_div_zero_u64",
        b.app(b.cnst(ops.div, &[]), &[n_u64_max, n0]),
        n0,
    );
    add_nat_eq_thm(
        "nat_div_zero_big",
        b.app(b.cnst(ops.div, &[]), &[n_2p128_p17, n0]),
        n0,
    );
    add_nat_eq_thm(
        "nat_div_big",
        b.app(b.cnst(ops.div, &[]), &[n_2p128_p17, n_2p64]),
        n_2p64,
    );
    add_nat_eq_thm(
        "nat_mod_zero_u64",
        b.app(b.cnst(ops.mod_, &[]), &[n_u64_max, n0]),
        n_u64_max,
    );
    add_nat_eq_thm(
        "nat_mod_zero_big",
        b.app(b.cnst(ops.mod_, &[]), &[n_2p128_p17, n0]),
        n_2p128_p17,
    );
    add_nat_eq_thm(
        "nat_mod_big",
        b.app(b.cnst(ops.mod_, &[]), &[n_2p128_p17, n_2p64]),
        n17,
    );
    add_nat_eq_thm("nat_pow_0_0", b.app(b.cnst(ops.pow, &[]), &[n0, n0]), n1);
    add_nat_eq_thm(
        "nat_pow_2_64",
        b.app(b.cnst(ops.pow, &[]), &[n2, n64]),
        n_2p64,
    );
    add_nat_eq_thm(
        "nat_pow_big_sq",
        b.app(b.cnst(ops.pow, &[]), &[n_2p64, n2]),
        n_2p128,
    );
    add_nat_eq_thm(
        "nat_gcd_big_5",
        b.app(b.cnst(ops.gcd, &[]), &[n_g1, n_g2]),
        n5,
    );
    add_nat_eq_thm(
        "nat_gcd_big_pow2",
        b.app(b.cnst(ops.gcd, &[]), &[n_2p128, n_2p64]),
        n_2p64,
    );
    add_nat_eq_thm(
        "nat_land_disjoint",
        b.app(b.cnst(ops.land, &[]), &[n_u64_max, n_2p64]),
        n0,
    );
    add_nat_eq_thm(
        "nat_land_low5",
        b.app(b.cnst(ops.land, &[]), &[n_2p64_p5, n5]),
        n5,
    );
    let n_2p64_or_max = b.nat_big(&(&big_2p64 | BigUint::from(u64::MAX)));
    add_nat_eq_thm(
        "nat_lor_mix",
        b.app(b.cnst(ops.lor, &[]), &[n_2p64, n_u64_max]),
        n_2p64_or_max,
    );
    add_nat_eq_thm(
        "nat_xor_demote",
        b.app(b.cnst(ops.xor, &[]), &[n_2p64_p5, n_2p64]),
        n5,
    );
    add_nat_eq_thm(
        "nat_shl_64",
        b.app(b.cnst(ops.shift_left, &[]), &[n1, n64]),
        n_2p64,
    );
    add_nat_eq_thm(
        "nat_shl_big",
        b.app(b.cnst(ops.shift_left, &[]), &[n_2p64, n64]),
        n_2p128,
    );
    add_nat_eq_thm(
        "nat_shr_big",
        b.app(b.cnst(ops.shift_right, &[]), &[n_2p128_p17, n64]),
        n_2p64,
    );
    add_nat_eq_thm(
        "nat_shr_huge_rhs",
        b.app(b.cnst(ops.shift_right, &[]), &[n_2p64, n_2p128]),
        n0,
    );

    let add_bool_eq_thm = |name_s: &str, lhs: ExprId, rhs: ExprId| {
        let thm_n = b.name(&[name_s]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[bool_c, lhs, rhs]),
            val: b.app(refl1, &[bool_c, rhs]),
            all: Box::new([thm_n]),
        });
    };
    add_bool_eq_thm(
        "nat_beq_eq",
        b.app(b.cnst(ops.beq, &[]), &[n_2p64, n_2p64]),
        true_c,
    );
    add_bool_eq_thm(
        "nat_beq_ne",
        b.app(b.cnst(ops.beq, &[]), &[n_u64_max, n_2p64]),
        false_c,
    );
    add_bool_eq_thm(
        "nat_ble_le",
        b.app(b.cnst(ops.ble, &[]), &[n_u64_max, n_2p64]),
        true_c,
    );
    add_bool_eq_thm(
        "nat_ble_gt",
        b.app(b.cnst(ops.ble, &[]), &[n_2p64, n_u64_max]),
        false_c,
    );

    assert_accepted_all_threads(
        &b.finish(),
        CheckPolicy::StrictArena,
        "all 1+14 Nat ops across u64::MAX / BigUint",
    );
}

#[test]
fn m4_nat_1_plus_14_wrong_value_rejects() {
    let big_2p64 = BigUint::from(1u128 << 64);
    let cases: &[(&str, bool)] = &[
        ("succ", false),
        ("add", false),
        ("sub", false),
        ("mul", false),
        ("div_zero", false),
        ("mod_zero", false),
        ("pow_zero_zero", false),
        ("gcd", false),
        ("land", false),
        ("lor", false),
        ("xor", false),
        ("shl", false),
        ("shr", false),
        ("beq", true),
        ("ble", true),
    ];

    for &(op_tag, is_bool) in cases {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (bool_n, _, bool_true_n, _) = b.add_bool();
        let (nat_n, _, succ_n, _) = b.add_nat();
        let ops = b.add_nat_14_ops(nat_n, bool_n);
        let l1 = b.l_succ(LevelId::ZERO);
        let nat_c = b.cnst(nat_n, &[]);
        let bool_c = b.cnst(bool_n, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);

        let n0 = b.nat_u64(0);
        let n1 = b.nat_u64(1);
        let n2 = b.nat_u64(2);
        let n64 = b.nat_u64(64);
        let n_max = b.nat_u64(u64::MAX);
        let n_2p64 = b.nat_big(&big_2p64);
        let n_2p64_p1 = b.nat_big(&(&big_2p64 + 1u64));
        let true_c = b.cnst(bool_true_n, &[]);

        let (lhs, bad_rhs) = match op_tag {
            "succ" => (b.app(b.cnst(succ_n, &[]), &[n_max]), n_max),
            "add" => (
                b.app(
                    b.cnst(ops.add, &[]),
                    &[b.nat_u64(123_456_789), b.nat_u64(987_654_321)],
                ),
                b.nat_u64(1_111_111_111),
            ),
            "sub" => (b.app(b.cnst(ops.sub, &[]), &[n_max, n_2p64]), n1),
            "mul" => (b.app(b.cnst(ops.mul, &[]), &[n_2p64, n2]), n_2p64),
            "div_zero" => (b.app(b.cnst(ops.div, &[]), &[n_2p64, n0]), n_2p64),
            "mod_zero" => (b.app(b.cnst(ops.mod_, &[]), &[n_2p64, n0]), n0),
            "pow_zero_zero" => (b.app(b.cnst(ops.pow, &[]), &[n0, n0]), n0),
            "gcd" => (b.app(b.cnst(ops.gcd, &[]), &[n_2p64, n_2p64_p1]), n_2p64),
            "land" => (b.app(b.cnst(ops.land, &[]), &[n_max, n_2p64]), n_max),
            "lor" => (b.app(b.cnst(ops.lor, &[]), &[n_2p64, n1]), n_2p64),
            "xor" => (b.app(b.cnst(ops.xor, &[]), &[n_2p64, n_2p64]), n1),
            "shl" => (b.app(b.cnst(ops.shift_left, &[]), &[n1, n64]), n0),
            "shr" => (b.app(b.cnst(ops.shift_right, &[]), &[n_2p64, n64]), n0),
            "beq" => (b.app(b.cnst(ops.beq, &[]), &[n_max, n_2p64]), true_c),
            "ble" => (b.app(b.cnst(ops.ble, &[]), &[n_2p64, n_max]), true_c),
            _ => unreachable!(),
        };

        let carrier = if is_bool { bool_c } else { nat_c };
        let thm_n = b.name(&[&format!("wrong_{op_tag}")]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[carrier, lhs, bad_rhs]),
            val: b.app(refl1, &[carrier, bad_rhs]),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            &format!("wrong {op_tag} result"),
        );
    }
}

#[test]
fn m4_nat_dos_guard_huge_pow_and_shift_left_no_oom_or_panic() {
    let big_2p128 = BigUint::from(1u128) << 128;

    {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (bool_n, _, _, _) = b.add_bool();
        let (nat_n, _, _, _) = b.add_nat();
        let ops = b.add_nat_14_ops(nat_n, bool_n);
        let l1 = b.l_succ(LevelId::ZERO);
        let nat_c = b.cnst(nat_n, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);

        let n0 = b.nat_u64(0);
        let n1 = b.nat_u64(1);
        let n2 = b.nat_u64(2);
        let over_u32 = b.nat_u64(u32::MAX as u64 + 1);
        let huge = b.nat_big(&big_2p128);

        let add_eq = |name_s: &str, lhs: ExprId, rhs: ExprId| {
            let thm_n = b.name(&[name_s]);
            b.push_decl(Decl::Theorem {
                name: thm_n,
                level_params: Box::new([]),
                ty: b.app(eq1, &[nat_c, lhs, rhs]),
                val: b.app(refl1, &[nat_c, rhs]),
                all: Box::new([thm_n]),
            });
        };

        add_eq("pow_0_huge", b.app(b.cnst(ops.pow, &[]), &[n0, huge]), n0);
        add_eq("pow_1_huge", b.app(b.cnst(ops.pow, &[]), &[n1, huge]), n1);
        add_eq(
            "shl_0_huge",
            b.app(b.cnst(ops.shift_left, &[]), &[n0, huge]),
            n0,
        );

        let stuck_pow_u32 = b.app(b.cnst(ops.pow, &[]), &[n2, over_u32]);
        let stuck_pow_big = b.app(b.cnst(ops.pow, &[]), &[n2, huge]);
        let stuck_shl_u32 = b.app(b.cnst(ops.shift_left, &[]), &[n1, over_u32]);
        let stuck_shl_big = b.app(b.cnst(ops.shift_left, &[]), &[n1, huge]);
        add_eq("stuck_pow_u32_refl", stuck_pow_u32, stuck_pow_u32);
        add_eq("stuck_pow_big_refl", stuck_pow_big, stuck_pow_big);
        add_eq("stuck_shl_u32_refl", stuck_shl_u32, stuck_shl_u32);
        add_eq("stuck_shl_big_refl", stuck_shl_big, stuck_shl_big);

        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "DoS-guarded pow & shiftLeft valid cases",
        );
    }

    for is_pow in [true, false] {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (bool_n, _, _, _) = b.add_bool();
        let (nat_n, _, _, _) = b.add_nat();
        let ops = b.add_nat_14_ops(nat_n, bool_n);
        let l1 = b.l_succ(LevelId::ZERO);
        let nat_c = b.cnst(nat_n, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);
        let n0 = b.nat_u64(0);
        let n2 = b.nat_u64(2);
        let huge = b.nat_big(&big_2p128);
        let lhs = if is_pow {
            b.app(b.cnst(ops.pow, &[]), &[n2, huge])
        } else {
            b.app(b.cnst(ops.shift_left, &[]), &[n2, huge])
        };
        let thm_n = b.name(&["badHuge"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, lhs, n0]),
            val: b.app(refl1, &[nat_c, n0]),
            all: Box::new([thm_n]),
        });
        let arena = b.finish();
        let expected_tag = if is_pow {
            "NAT_POW_LIMIT"
        } else {
            "NAT_SHIFT_LIMIT"
        };
        for threads in THREAD_MATRIX {
            let (out, _) = check_arena_v2(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    ..CheckConfig::default()
                },
            );
            if is_pow {
                // #446: `Nat.pow 2 (2^128) != 0` is provably false in O(1) via the
                // monotone bit-length lower bound without hitting `NAT_POW_LIMIT`.
                assert!(
                    matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
                    "provably false huge Nat.pow vs literal 0 must return Rejected(TYPE_MISMATCH) on {threads}T, got {out:?}"
                );
            } else {
                assert!(
                    matches!(out, KernelOutcome::Declined(ref msg) if msg.contains(expected_tag)),
                    "over-cap {expected_tag} must return Declined (exit 2) rather than Rejected (exit 1) on {threads}T, got {out:?}"
                );
            }
        }
    }

    // Over-cap `Nat.pow` vs another non-literal `Nat.pow` (`2^(2^128) = 4^(2^127)`) still
    // declines cleanly with `NAT_POW_LIMIT` (exit 2) without OOM or panic.
    {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (bool_n, _, _, _) = b.add_bool();
        let (nat_n, _, _, _) = b.add_nat();
        let ops = b.add_nat_14_ops(nat_n, bool_n);
        let l1 = b.l_succ(LevelId::ZERO);
        let nat_c = b.cnst(nat_n, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);
        let n2 = b.nat_u64(2);
        let n4 = b.nat_u64(4);
        let huge = b.nat_big(&big_2p128);
        let half_huge = b.nat_big(&(BigUint::from(1u64) << 127));
        let lhs = b.app(b.cnst(ops.pow, &[]), &[n2, huge]);
        let rhs = b.app(b.cnst(ops.pow, &[]), &[n4, half_huge]);
        let thm_n = b.name(&["overCapPowIdentity"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, lhs, rhs]),
            val: b.app(refl1, &[nat_c, rhs]),
            all: Box::new([thm_n]),
        });
        let arena = b.finish();
        for threads in THREAD_MATRIX {
            let (out, _) = check_arena_v2(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    ..CheckConfig::default()
                },
            );
            assert!(
                matches!(out, KernelOutcome::Declined(ref msg) if msg.contains("NAT_POW_LIMIT")),
                "over-cap Nat.pow identity must return Declined(NAT_POW_LIMIT) on {threads}T, got {out:?}"
            );
        }
    }

    // Mathematically valid over-cap equality `2^(MAX_NAT_RESULT_BITS + 1) = 1 <<< (MAX_NAT_RESULT_BITS + 1)`
    // must return `Declined` (exit 2), never a false `Rejected` (exit 1).
    {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (bool_n, _, _, _) = b.add_bool();
        let (nat_n, _, _, _) = b.add_nat();
        let ops = b.add_nat_14_ops(nat_n, bool_n);
        let l1 = b.l_succ(LevelId::ZERO);
        let nat_c = b.cnst(nat_n, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);
        let n1 = b.nat_u64(1);
        let n2 = b.nat_u64(2);
        let over_cap = b.nat_u64(fast_lean_kernel::kernel::nat_fast::MAX_NAT_RESULT_BITS + 1);
        let lhs = b.app(b.cnst(ops.pow, &[]), &[n2, over_cap]);
        let rhs = b.app(b.cnst(ops.shift_left, &[]), &[n1, over_cap]);
        let thm_n = b.name(&["validOverCap"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, lhs, rhs]),
            val: b.app(refl1, &[nat_c, rhs]),
            all: Box::new([thm_n]),
        });
        let arena = b.finish();
        for threads in THREAD_MATRIX {
            let (out, _) = check_arena_v2(
                &arena,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    ..CheckConfig::default()
                },
            );
            assert!(
                matches!(out, KernelOutcome::Declined(_)),
                "valid over-cap Nat identity must return Declined (exit 2) on {threads}T, got {out:?}"
            );
        }
    }
}

#[test]
fn m4_nat_poisoned_pred_and_log2_not_native_shortcut() {
    let build = |use_pred: bool, expect_poisoned_val: bool| -> GlobalArena {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (nat_n, nat_zero, _, _) = b.add_nat();
        let l1 = b.l_succ(LevelId::ZERO);
        let nat_c = b.cnst(nat_n, &[]);
        let zero_c = b.cnst(nat_zero, &[]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);

        let nat_unary_ty = b.pi(&[nat_c], nat_c);
        let pred_n = b.name(&["Nat", "pred"]);
        let log2_n = b.name(&["Nat", "log2"]);
        b.push_decl(Decl::Definition {
            name: pred_n,
            level_params: Box::new([]),
            ty: nat_unary_ty,
            val: b.lam(&[nat_c], zero_c),
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([pred_n]),
        });
        b.push_decl(Decl::Definition {
            name: log2_n,
            level_params: Box::new([]),
            ty: nat_unary_ty,
            val: b.lam(&[nat_c], b.bvar(0)),
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([log2_n]),
        });

        let (lhs, rhs) = if use_pred {
            let arg = b.nat_u64(5);
            let call = b.app(b.cnst(pred_n, &[]), &[arg]);
            let target = b.nat_u64(if expect_poisoned_val { 0 } else { 4 });
            (call, target)
        } else {
            let arg = b.nat_u64(8);
            let call = b.app(b.cnst(log2_n, &[]), &[arg]);
            let target = b.nat_u64(if expect_poisoned_val { 8 } else { 3 });
            (call, target)
        };

        let thm_n = b.name(&["checkNonNative"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, lhs, rhs]),
            val: b.app(refl1, &[nat_c, rhs]),
            all: Box::new([thm_n]),
        });
        b.finish()
    };

    assert_accepted_all_threads(
        &build(true, true),
        CheckPolicy::StrictArena,
        "Nat.pred 5 = 0",
    );
    assert_accepted_all_threads(
        &build(false, true),
        CheckPolicy::StrictArena,
        "Nat.log2 8 = 8",
    );
    assert_rejected_all_threads(
        &build(true, false),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "poisoned Nat.pred must not shortcut to 4",
    );
    assert_rejected_all_threads(
        &build(false, false),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "poisoned Nat.log2 must not shortcut to 3",
    );
}

#[test]
fn m4_nat_ndjson_bignat_and_arithmetic_roundtrip() {
    let ndjson_header = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Nat\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":1,\"str\":\"zero\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":1,\"str\":\"succ\"}}\n",
        "{\"in\":4,\"str\":{\"pre\":1,\"str\":\"rec\"}}\n",
        "{\"in\":5,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"il\":1,\"param\":5}\n",
        "{\"il\":2,\"succ\":0}\n",
        "{\"ie\":0,\"sort\":1}\n",
        "{\"ie\":1,\"sort\":2}\n",
        "{\"const\":{\"name\":1,\"us\":[]},\"ie\":2}\n",
        "{\"const\":{\"name\":2,\"us\":[]},\"ie\":3}\n",
        "{\"const\":{\"name\":3,\"us\":[]},\"ie\":4}\n",
        "{\"const\":{\"name\":4,\"us\":[1]},\"ie\":5}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":2,\"name\":5,\"type\":2},\"ie\":6}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":0,\"name\":5,\"type\":2},\"ie\":7}\n",
        "{\"bvar\":0,\"ie\":8}\n",
        "{\"bvar\":1,\"ie\":9}\n",
        "{\"bvar\":2,\"ie\":10}\n",
        "{\"bvar\":3,\"ie\":11}\n",
        "{\"app\":{\"arg\":3,\"fn\":8},\"ie\":12}\n",
        "{\"app\":{\"arg\":8,\"fn\":10},\"ie\":13}\n",
        "{\"app\":{\"arg\":9,\"fn\":4},\"ie\":14}\n",
        "{\"app\":{\"arg\":14,\"fn\":11},\"ie\":15}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":15,\"name\":5,\"type\":13},\"ie\":16}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":16,\"name\":5,\"type\":2},\"ie\":17}\n",
        "{\"app\":{\"arg\":8,\"fn\":11},\"ie\":18}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":18,\"name\":5,\"type\":2},\"ie\":19}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":19,\"name\":5,\"type\":17},\"ie\":20}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":20,\"name\":5,\"type\":12},\"ie\":21}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":21,\"name\":5,\"type\":7},\"ie\":22}\n",
        "{\"ie\":23,\"lam\":{\"binderInfo\":\"default\",\"body\":9,\"name\":5,\"type\":17}}\n",
        "{\"ie\":24,\"lam\":{\"binderInfo\":\"default\",\"body\":23,\"name\":5,\"type\":12}}\n",
        "{\"ie\":25,\"lam\":{\"binderInfo\":\"default\",\"body\":24,\"name\":5,\"type\":7}}\n",
        "{\"app\":{\"arg\":11,\"fn\":5},\"ie\":26}\n",
        "{\"app\":{\"arg\":10,\"fn\":26},\"ie\":27}\n",
        "{\"app\":{\"arg\":9,\"fn\":27},\"ie\":28}\n",
        "{\"app\":{\"arg\":8,\"fn\":28},\"ie\":29}\n",
        "{\"app\":{\"arg\":8,\"fn\":9},\"ie\":30}\n",
        "{\"app\":{\"arg\":29,\"fn\":30},\"ie\":31}\n",
        "{\"ie\":32,\"lam\":{\"binderInfo\":\"default\",\"body\":31,\"name\":5,\"type\":2}}\n",
        "{\"ie\":33,\"lam\":{\"binderInfo\":\"default\",\"body\":32,\"name\":5,\"type\":17}}\n",
        "{\"ie\":34,\"lam\":{\"binderInfo\":\"default\",\"body\":33,\"name\":5,\"type\":12}}\n",
        "{\"ie\":35,\"lam\":{\"binderInfo\":\"default\",\"body\":34,\"name\":5,\"type\":7}}\n",
        "{\"inductive\":{\"ctors\":[{\"cidx\":0,\"induct\":1,\"isUnsafe\":false,\"levelParams\":[],\"name\":2,\"numFields\":0,\"numParams\":0,\"type\":2},{\"cidx\":1,\"induct\":1,\"isUnsafe\":false,\"levelParams\":[],\"name\":3,\"numFields\":1,\"numParams\":0,\"type\":6}],\"recs\":[{\"all\":[1],\"isUnsafe\":false,\"k\":false,\"levelParams\":[5],\"name\":4,\"numIndices\":0,\"numMinors\":2,\"numMotives\":1,\"numParams\":0,\"rules\":[{\"ctor\":2,\"nfields\":0,\"rhs\":25},{\"ctor\":3,\"nfields\":1,\"rhs\":35}],\"type\":22}],\"types\":[{\"all\":[1],\"ctors\":[2,3],\"isRec\":true,\"isReflexive\":false,\"isUnsafe\":false,\"levelParams\":[],\"name\":1,\"numIndices\":0,\"numNested\":0,\"numParams\":0,\"type\":1}]}}\n",
        "{\"in\":6,\"str\":{\"pre\":1,\"str\":\"add\"}}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":6,\"name\":5,\"type\":2},\"ie\":36}\n",
        "{\"const\":{\"name\":4,\"us\":[2]},\"ie\":91}\n",
        "{\"ie\":92,\"lam\":{\"binderInfo\":\"default\",\"body\":2,\"name\":5,\"type\":2}}\n",
        "{\"app\":{\"arg\":8,\"fn\":4},\"ie\":93}\n",
        "{\"ie\":94,\"lam\":{\"binderInfo\":\"default\",\"body\":93,\"name\":5,\"type\":2}}\n",
        "{\"ie\":95,\"lam\":{\"binderInfo\":\"default\",\"body\":94,\"name\":5,\"type\":2}}\n",
        "{\"app\":{\"arg\":92,\"fn\":91},\"ie\":96}\n",
        "{\"app\":{\"arg\":9,\"fn\":96},\"ie\":97}\n",
        "{\"app\":{\"arg\":95,\"fn\":97},\"ie\":98}\n",
        "{\"app\":{\"arg\":8,\"fn\":98},\"ie\":99}\n",
        "{\"ie\":100,\"lam\":{\"binderInfo\":\"default\",\"body\":99,\"name\":5,\"type\":2}}\n",
        "{\"ie\":101,\"lam\":{\"binderInfo\":\"default\",\"body\":100,\"name\":5,\"type\":2}}\n",
        "{\"def\":{\"all\":[6],\"hints\":{\"regular\":1},\"levelParams\":[],\"name\":6,\"safety\":\"safe\",\"type\":36,\"value\":101}}\n",
        "{\"in\":7,\"str\":{\"pre\":0,\"str\":\"Eq\"}}\n",
        "{\"in\":8,\"str\":{\"pre\":7,\"str\":\"refl\"}}\n",
        "{\"in\":9,\"str\":{\"pre\":7,\"str\":\"rec\"}}\n",
        "{\"in\":10,\"str\":{\"pre\":0,\"str\":\"u1\"}}\n",
        "{\"il\":3,\"param\":10}\n",
        "{\"ie\":37,\"sort\":0}\n",
        "{\"ie\":38,\"sort\":3}\n",
        "{\"const\":{\"name\":7,\"us\":[1]},\"ie\":39}\n",
        "{\"const\":{\"name\":8,\"us\":[1]},\"ie\":40}\n",
        "{\"app\":{\"arg\":8,\"fn\":39},\"ie\":41}\n",
        "{\"app\":{\"arg\":8,\"fn\":41},\"ie\":42}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":37,\"name\":5,\"type\":9},\"ie\":43}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":43,\"name\":5,\"type\":8},\"ie\":44}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":44,\"name\":5,\"type\":0},\"ie\":45}\n",
        "{\"app\":{\"arg\":9,\"fn\":39},\"ie\":46}\n",
        "{\"app\":{\"arg\":8,\"fn\":46},\"ie\":47}\n",
        "{\"app\":{\"arg\":8,\"fn\":47},\"ie\":48}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":48,\"name\":5,\"type\":8},\"ie\":49}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":49,\"name\":5,\"type\":0},\"ie\":50}\n",
        "{\"app\":{\"arg\":10,\"fn\":39},\"ie\":51}\n",
        "{\"app\":{\"arg\":9,\"fn\":51},\"ie\":52}\n",
        "{\"app\":{\"arg\":8,\"fn\":52},\"ie\":53}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":38,\"name\":5,\"type\":53},\"ie\":54}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":54,\"name\":5,\"type\":9},\"ie\":55}\n",
        "{\"app\":{\"arg\":10,\"fn\":40},\"ie\":56}\n",
        "{\"app\":{\"arg\":9,\"fn\":56},\"ie\":57}\n",
        "{\"app\":{\"arg\":9,\"fn\":8},\"ie\":58}\n",
        "{\"app\":{\"arg\":57,\"fn\":58},\"ie\":59}\n",
        "{\"bvar\":4,\"ie\":60}\n",
        "{\"app\":{\"arg\":60,\"fn\":39},\"ie\":61}\n",
        "{\"app\":{\"arg\":11,\"fn\":61},\"ie\":62}\n",
        "{\"app\":{\"arg\":8,\"fn\":62},\"ie\":63}\n",
        "{\"app\":{\"arg\":9,\"fn\":11},\"ie\":64}\n",
        "{\"app\":{\"arg\":8,\"fn\":64},\"ie\":65}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":65,\"name\":5,\"type\":63},\"ie\":66}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":66,\"name\":5,\"type\":11},\"ie\":67}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":67,\"name\":5,\"type\":59},\"ie\":68}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":68,\"name\":5,\"type\":55},\"ie\":69}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":69,\"name\":5,\"type\":8},\"ie\":70}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":70,\"name\":5,\"type\":0},\"ie\":71}\n",
        "{\"ie\":72,\"lam\":{\"binderInfo\":\"default\",\"body\":8,\"name\":5,\"type\":59}}\n",
        "{\"ie\":73,\"lam\":{\"binderInfo\":\"default\",\"body\":72,\"name\":5,\"type\":55}}\n",
        "{\"ie\":74,\"lam\":{\"binderInfo\":\"default\",\"body\":73,\"name\":5,\"type\":8}}\n",
        "{\"ie\":75,\"lam\":{\"binderInfo\":\"default\",\"body\":74,\"name\":5,\"type\":0}}\n",
        "{\"inductive\":{\"ctors\":[{\"cidx\":0,\"induct\":7,\"isUnsafe\":false,\"levelParams\":[5],\"name\":8,\"numFields\":0,\"numParams\":2,\"type\":50}],\"recs\":[{\"all\":[7],\"isUnsafe\":false,\"k\":true,\"levelParams\":[10,5],\"name\":9,\"numIndices\":1,\"numMinors\":1,\"numMotives\":1,\"numParams\":2,\"rules\":[{\"ctor\":8,\"nfields\":0,\"rhs\":75}],\"type\":71}],\"types\":[{\"all\":[7],\"ctors\":[8],\"isRec\":false,\"isReflexive\":false,\"isUnsafe\":false,\"levelParams\":[5],\"name\":7,\"numIndices\":1,\"numNested\":0,\"numParams\":2,\"type\":45}]}}\n",
        "{\"ie\":76,\"natVal\":\"18446744073709551615\"}\n",
        "{\"ie\":77,\"natVal\":\"1\"}\n",
        "{\"ie\":78,\"natVal\":\"18446744073709551616\"}\n",
        "{\"const\":{\"name\":6,\"us\":[]},\"ie\":79}\n",
        "{\"app\":{\"arg\":76,\"fn\":79},\"ie\":80}\n",
        "{\"app\":{\"arg\":77,\"fn\":80},\"ie\":81}\n",
        "{\"const\":{\"name\":7,\"us\":[2]},\"ie\":82}\n",
        "{\"const\":{\"name\":8,\"us\":[2]},\"ie\":83}\n",
        "{\"app\":{\"arg\":2,\"fn\":82},\"ie\":84}\n",
        "{\"app\":{\"arg\":81,\"fn\":84},\"ie\":85}\n",
        "{\"app\":{\"arg\":78,\"fn\":85},\"ie\":86}\n",
        "{\"app\":{\"arg\":2,\"fn\":83},\"ie\":87}\n",
        "{\"app\":{\"arg\":78,\"fn\":87},\"ie\":88}\n",
        "{\"in\":11,\"str\":{\"pre\":0,\"str\":\"bigAddOk\"}}\n",
    );

    let good_ndjson = format!(
        "{ndjson_header}{{\"thm\":{{\"all\":[11],\"levelParams\":[],\"name\":11,\"type\":86,\"value\":88}}}}\n"
    );
    let good_arena = parse_ndjson(good_ndjson.as_bytes()).expect("valid BigUint ndjson");
    assert_accepted_all_threads(
        &good_arena,
        CheckPolicy::StrictArena,
        "ndjson BigUint add ok",
    );

    let bad_ndjson = format!(
        "{ndjson_header}{{\"app\":{{\"arg\":76,\"fn\":85}},\"ie\":89}}\n{{\"app\":{{\"arg\":76,\"fn\":87}},\"ie\":90}}\n{{\"thm\":{{\"all\":[11],\"levelParams\":[],\"name\":11,\"type\":89,\"value\":90}}}}\n"
    );
    let bad_arena = parse_ndjson(bad_ndjson.as_bytes()).expect("valid bad BigUint ndjson");
    assert_rejected_all_threads(
        &bad_arena,
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "ndjson wrong BigUint add rejected",
    );
}

#[test]
fn m4_nat_unregistered_forward_ref_does_not_reduce() {
    let b = Builder::new();
    let (eq_n, eq_refl, _) = b.add_eq();
    let (nat_n, _, _, _) = b.add_nat();
    let l1 = b.l_succ(LevelId::ZERO);
    let nat_c = b.cnst(nat_n, &[]);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    let add_n = b.name(&["Nat", "add"]);
    let lhs = b.app(b.cnst(add_n, &[]), &[b.nat_u64(2), b.nat_u64(3)]);
    let n5 = b.nat_u64(5);
    let thm_n = b.name(&["earlyAdd"]);
    b.push_decl(Decl::Theorem {
        name: thm_n,
        level_params: Box::new([]),
        ty: b.app(eq1, &[nat_c, lhs, n5]),
        val: b.app(refl1, &[nat_c, n5]),
        all: Box::new([thm_n]),
    });

    let bin_ty = b.pi(&[nat_c, nat_c], nat_c);
    b.push_decl(Decl::Axiom {
        name: add_n,
        level_params: Box::new([]),
        ty: bin_ty,
        is_unsafe: false,
    });

    assert_rejected_all_threads(
        &b.finish(),
        CheckPolicy::StrictArena,
        Some("UNKNOWN_CONST"),
        "forward Nat.add must reject across 1/2/4/8 threads",
    );
}

#[test]
fn m4_nat_rec_congruence_shortcut_and_step_reduction() {
    // Verify `Nat.rec` reduces accurately on small numbers and handles large `LitNat` congruence
    // without O(N) unrolling, while rejecting mismatched `Nat.rec` applications!
    let build = |wrong_rhs: bool| -> GlobalArena {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (nat_n, _, nat_succ, nat_rec) = b.add_nat();
        let l1 = b.l_succ(LevelId::ZERO);
        let nat_c = b.cnst(nat_n, &[]);
        let succ_c = b.cnst(nat_succ, &[]);
        let rec1 = b.cnst(nat_rec, &[l1]);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);
        let b0 = b.bvar(0);

        let id_n = b.name(&["idNat"]);
        b.push_decl(Decl::Definition {
            name: id_n,
            level_params: Box::new([]),
            ty: b.pi(&[nat_c], nat_c),
            val: b.lam(&[nat_c], b0),
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([id_n]),
        });

        let mot = b.lam(&[nat_c], nat_c);
        let step = b.lam(&[nat_c, nat_c], b.app(succ_c, &[b0]));
        let n0 = b.nat_u64(0);
        let n2 = b.nat_u64(2);
        let n_big = b.nat_u64(10_000_000);
        let id_n0 = b.app(b.cnst(id_n, &[]), &[n0]);

        // Small reduction: `Nat.rec mot 0 (fun _ ih => succ ih) 2 === 2`
        let rec_small = b.app(rec1, &[mot, n0, step, n2]);
        let t_small = b.name(&["recSmall"]);
        b.push_decl(Decl::Theorem {
            name: t_small,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, rec_small, n2]),
            val: b.app(refl1, &[nat_c, n2]),
            all: Box::new([t_small]),
        });

        // Large major positive congruence: `Nat.rec mot 0 step 10M === Nat.rec mot (idNat 0) step 10M`
        // (and negative fallback at `20 >= 16`, where `try_rec_shortcut` detects `0 != 1` and
        // falls back to `whnf_core` without O(10M) step blowup).
        let rec_big_a = b.app(
            rec1,
            &[mot, n0, step, if wrong_rhs { b.nat_u64(20) } else { n_big }],
        );
        let rec_big_b = if wrong_rhs {
            b.app(rec1, &[mot, b.nat_u64(1), step, b.nat_u64(20)])
        } else {
            b.app(rec1, &[mot, id_n0, step, n_big])
        };
        let t_big = b.name(&["recBig"]);
        b.push_decl(Decl::Theorem {
            name: t_big,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, rec_big_a, rec_big_b]),
            val: b.app(refl1, &[nat_c, rec_big_a]),
            all: Box::new([t_big]),
        });
        b.finish()
    };

    assert_accepted_all_threads(
        &build(false),
        CheckPolicy::StrictArena,
        "Nat.rec O(1) congruence",
    );
    assert_rejected_all_threads(
        &build(true),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "Nat.rec mismatched minor premise",
    );
}

// ============================================================================
// 4. Parallel Visibility & `CheckPolicy` Isolation Across 1 / 2 / 4 / 8 Threads
// ============================================================================

#[test]
fn m4_parallel_unsafe_invisible_to_safe_across_1_2_4_8_threads() {
    #[derive(Clone, Copy)]
    enum UnsafeKind {
        Axiom,
        Def,
        Opaque,
        Inductive,
    }

    for kind in [
        UnsafeKind::Axiom,
        UnsafeKind::Def,
        UnsafeKind::Opaque,
        UnsafeKind::Inductive,
    ] {
        let b = Builder::new();
        let false_n = b.add_false();
        let (_true_n, true_intro) = b.add_true();
        let false_c = b.cnst(false_n, &[]);
        let intro_c = b.cnst(true_intro, &[]);
        let prop = b.prop();

        let target_n = b.name(&["unsafeTarget"]);
        let target_val_c = match kind {
            UnsafeKind::Axiom => {
                b.push_decl(Decl::Axiom {
                    name: target_n,
                    level_params: Box::new([]),
                    ty: false_c,
                    is_unsafe: true,
                });
                b.cnst(target_n, &[])
            }
            UnsafeKind::Def => {
                b.push_decl(Decl::Definition {
                    name: target_n,
                    level_params: Box::new([]),
                    ty: false_c,
                    val: intro_c,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Unsafe,
                    all: Box::new([target_n]),
                });
                b.cnst(target_n, &[])
            }
            UnsafeKind::Opaque => {
                b.push_decl(Decl::Opaque {
                    name: target_n,
                    level_params: Box::new([]),
                    ty: false_c,
                    val: intro_c,
                    is_unsafe: true,
                    all: Box::new([target_n]),
                });
                b.cnst(target_n, &[])
            }
            UnsafeKind::Inductive => {
                let ctor_n = b.name(&["unsafeTarget", "mk"]);
                let ind_c = b.cnst(target_n, &[]);
                b.push_inductive_block(
                    vec![InductiveInfo {
                        name: target_n,
                        level_params: Box::new([]),
                        ty: prop,
                        num_params: 0,
                        num_indices: 0,
                        all: Box::new([target_n]),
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
                        indep_ind: target_n,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 0,
                        is_unsafe: true,
                    }],
                    vec![],
                );
                let thm_n = b.name(&["safeConsumer"]);
                b.push_decl(Decl::Theorem {
                    name: thm_n,
                    level_params: Box::new([]),
                    ty: ind_c,
                    val: b.cnst(ctor_n, &[]),
                    all: Box::new([thm_n]),
                });
                let arena = b.finish();
                assert_rejected_all_threads(
                    &arena,
                    CheckPolicy::StrictArena,
                    Some("UNSAFE_IND"),
                    "StrictArena rejects unsafe inductive ctor",
                );
                assert_rejected_all_threads(
                    &arena,
                    CheckPolicy::OleanLibrary,
                    Some("UNKNOWN_CONST"),
                    "OleanLibrary hides unsafe inductive from safe theorem",
                );
                continue;
            }
        };

        let safe_thm = b.name(&["safeConsumer"]);
        b.push_decl(Decl::Theorem {
            name: safe_thm,
            level_params: Box::new([]),
            ty: false_c,
            val: target_val_c,
            all: Box::new([safe_thm]),
        });
        let arena = b.finish();

        assert_rejected_all_threads(
            &arena,
            CheckPolicy::StrictArena,
            None,
            "StrictArena rejects unsafe decl directly",
        );
        assert_rejected_all_threads(
            &arena,
            CheckPolicy::OleanLibrary,
            Some("UNKNOWN_CONST"),
            "OleanLibrary hides unsafe decl from safe theorem",
        );
    }
}

#[test]
fn m4_parallel_olean_library_skips_unsafe_keeps_partial_opaque_and_counts_trust() {
    let build = |unfold_partial: bool| -> GlobalArena {
        let b = Builder::new();
        let false_n = b.add_false();
        let (_true_n, true_intro) = b.add_true();
        let (eq_n, eq_refl, _) = b.add_eq();
        let (nat_n, nat_zero, _, _) = b.add_nat();

        let prop = b.prop();
        let nat_c = b.cnst(nat_n, &[]);
        let zero_c = b.cnst(nat_zero, &[]);
        let false_c = b.cnst(false_n, &[]);
        let intro_c = b.cnst(true_intro, &[]);
        let l1 = b.l_succ(LevelId::ZERO);
        let eq1 = b.cnst(eq_n, &[l1]);
        let refl1 = b.cnst(eq_refl, &[l1]);

        for path in [
            &["Lean", "trustCompiler"][..],
            &["Lean", "ofReduceBool"][..],
            &["Lean", "ofReduceNat"][..],
        ] {
            let ax = b.name(path);
            b.push_decl(Decl::Axiom {
                name: ax,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }

        let u_def = b.name(&["uDef"]);
        b.push_decl(Decl::Definition {
            name: u_def,
            level_params: Box::new([]),
            ty: false_c,
            val: intro_c,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Unsafe,
            all: Box::new([u_def]),
        });
        let u_ind = b.name(&["UInd"]);
        b.push_inductive_block(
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

        let p_def = b.name(&["partialNat"]);
        b.push_decl(Decl::Definition {
            name: p_def,
            level_params: Box::new([]),
            ty: nat_c,
            val: zero_c,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Partial,
            all: Box::new([p_def]),
        });
        let p_c = b.cnst(p_def, &[]);

        let ok_thm = b.name(&["pRefl"]);
        b.push_decl(Decl::Theorem {
            name: ok_thm,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, p_c, p_c]),
            val: b.app(refl1, &[nat_c, p_c]),
            all: Box::new([ok_thm]),
        });

        if unfold_partial {
            let bad_thm = b.name(&["unfoldPartial"]);
            b.push_decl(Decl::Theorem {
                name: bad_thm,
                level_params: Box::new([]),
                ty: b.app(eq1, &[nat_c, p_c, zero_c]),
                val: b.app(refl1, &[nat_c, zero_c]),
                all: Box::new([bad_thm]),
            });
        }
        b.finish()
    };

    let valid_arena = build(false);
    let mut baseline: Option<CheckStats> = None;
    for threads in THREAD_MATRIX {
        let (strict_out, _) = check_arena_with_config(
            &valid_arena,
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
            "StrictArena must not accept trust/unsafe/partial on {threads} threads"
        );

        let (olean_out, stats) = check_arena_with_config(
            &valid_arena,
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
            "OleanLibrary must accept on {threads} threads, got {olean_out:?}"
        );
        assert_eq!(stats.trust_axioms, 3);
        assert_eq!(stats.unsafe_skipped, 2);
        assert_eq!(
            stats.safe_checked + stats.unsafe_skipped,
            valid_arena.decls.len()
        );
        if let Some(prev) = baseline {
            assert_eq!(stats.total_decls, prev.total_decls);
            assert_eq!(stats.safe_checked, prev.safe_checked);
            assert_eq!(stats.inductive_blocks, prev.inductive_blocks);
            assert_eq!(stats.unsafe_skipped, prev.unsafe_skipped);
            assert_eq!(stats.trust_axioms, prev.trust_axioms);
            assert_eq!(stats.dag_nodes, prev.dag_nodes);
            assert_eq!(stats.dag_edges, prev.dag_edges);
        } else {
            baseline = Some(stats);
        }
    }

    assert_rejected_all_threads(
        &build(true),
        CheckPolicy::OleanLibrary,
        Some("TYPE_MISMATCH"),
        "Partial def must remain opaque across 1/2/4/8 threads",
    );
}

#[test]
fn m4_parallel_forward_reference_cutoff_violation_1_2_4_8_threads() {
    for variant in ["thm_val", "def_ty", "ind_ctor"] {
        let b = Builder::new();
        let false_n = b.add_false();
        let false_c = b.cnst(false_n, &[]);
        let prop = b.prop();

        for i in 0..16 {
            let pad = b.name(&["PadBefore", &format!("a{i}")]);
            b.push_decl(Decl::Axiom {
                name: pad,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }

        let future_n = b.name(&["FutureConst"]);
        let future_c = b.cnst(future_n, &[]);
        match variant {
            "thm_val" => {
                let thm = b.name(&["earlyThm"]);
                b.push_decl(Decl::Theorem {
                    name: thm,
                    level_params: Box::new([]),
                    ty: false_c,
                    val: future_c,
                    all: Box::new([thm]),
                });
            }
            "def_ty" => {
                let def_n = b.name(&["earlyDef"]);
                b.push_decl(Decl::Definition {
                    name: def_n,
                    level_params: Box::new([]),
                    ty: future_c,
                    val: future_c,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([def_n]),
                });
            }
            "ind_ctor" => {
                let ind_n = b.name(&["EarlyInd"]);
                let mk_n = b.name(&["EarlyInd", "mk"]);
                let rec_n = b.name(&["EarlyInd", "rec"]);
                let ind_c = b.cnst(ind_n, &[]);
                let mk_c = b.cnst(mk_n, &[]);
                let b0 = b.bvar(0);
                let b1 = b.bvar(1);
                let b2 = b.bvar(2);
                let mk_ty = b.pi(&[future_c], ind_c);
                let mot = b.pi(&[ind_c], prop);
                let min = b.pi(&[future_c], b.app(b1, &[b.app(mk_c, &[b0])]));
                let rec_ty = b.pi(&[mot, min, ind_c], b.app(b2, &[b0]));
                let rhs = b.lam(&[mot, min, future_c], b.app(b1, &[b0]));
                b.push_inductive_block(
                    vec![InductiveInfo {
                        name: ind_n,
                        level_params: Box::new([]),
                        ty: prop,
                        num_params: 0,
                        num_indices: 0,
                        all: Box::new([ind_n]),
                        ctors: Box::new([mk_n]),
                        num_nested: 0,
                        is_rec: false,
                        is_unsafe: false,
                        is_reflexive: false,
                    }],
                    vec![ConstructorInfo {
                        name: mk_n,
                        level_params: Box::new([]),
                        ty: mk_ty,
                        indep_ind: ind_n,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 1,
                        is_unsafe: false,
                    }],
                    vec![RecursorInfo {
                        name: rec_n,
                        level_params: Box::new([]),
                        ty: rec_ty,
                        all: Box::new([ind_n]),
                        num_params: 0,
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
            }
            _ => unreachable!(),
        }

        for i in 0..16 {
            let pad = b.name(&["PadAfter", &format!("b{i}")]);
            b.push_decl(Decl::Axiom {
                name: pad,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }

        let late_ty = if variant == "def_ty" { prop } else { false_c };
        b.push_decl(Decl::Axiom {
            name: future_n,
            level_params: Box::new([]),
            ty: late_ty,
            is_unsafe: false,
        });

        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("UNKNOWN_CONST"),
            &format!("forward ref ({variant}) must reject across 1/2/4/8 threads"),
        );
    }
}

fn build_multi_branch_dag_arena() -> GlobalArena {
    let b = Builder::new();
    let _false_n = b.add_false();
    let (true_n, true_intro) = b.add_true();
    let (eq_n, eq_refl, _) = b.add_eq();
    let (_quot_n, quot_mk, quot_lift, _) = b.add_quot_suite(eq_n);
    let (bool_n, _, bool_true, _) = b.add_bool();
    let (nat_n, _, nat_succ, _) = b.add_nat();
    let ops = b.add_nat_14_ops(nat_n, bool_n);
    let (box_n, box_mk) = b.add_box_inductive();
    let true_c = b.cnst(true_n, &[]);
    let bool_c = b.cnst(bool_n, &[]);
    let ps_n = b.add_prop_structure(true_c, bool_c, eq_n);

    let l1 = b.l_succ(LevelId::ZERO);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);
    let nat_c = b.cnst(nat_n, &[]);
    let succ_c = b.cnst(nat_succ, &[]);
    let true_bool_c = b.cnst(bool_true, &[]);
    let intro_c = b.cnst(true_intro, &[]);
    let ps_c = b.cnst(ps_n, &[]);

    let big_2p64 = BigUint::from(1u128 << 64);
    let n_2p64 = b.nat_big(&big_2p64);
    for i in 0u64..24 {
        let d_n = b.name(&["B1", &format!("d{i}")]);
        let li = b.nat_u64(i);
        let sum = b.app(b.cnst(ops.add, &[]), &[n_2p64, li]);
        b.push_decl(Decl::Definition {
            name: d_n,
            level_params: Box::new([]),
            ty: nat_c,
            val: sum,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([d_n]),
        });
        let expected = b.nat_big(&(&big_2p64 + i));
        let t_n = b.name(&["B1", &format!("t{i}")]);
        b.push_decl(Decl::Theorem {
            name: t_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, b.cnst(d_n, &[]), expected]),
            val: b.app(refl1, &[nat_c, expected]),
            all: Box::new([t_n]),
        });
    }

    for i in 0u64..16 {
        let d_n = b.name(&["B2", &format!("box{i}")]);
        let boxed = b.app(b.cnst(box_mk, &[LevelId::ZERO]), &[nat_c, b.nat_u64(i)]);
        let box_nat = b.app(b.cnst(box_n, &[LevelId::ZERO]), &[nat_c]);
        b.push_decl(Decl::Definition {
            name: d_n,
            level_params: Box::new([]),
            ty: box_nat,
            val: boxed,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([d_n]),
        });
        let p = b.proj(box_n, 0, b.cnst(d_n, &[]));
        let sp = b.app(succ_c, &[p]);
        let exp = b.nat_u64(i + 1);
        let t_n = b.name(&["B2", &format!("t{i}")]);
        b.push_decl(Decl::Theorem {
            name: t_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[nat_c, sp, exp]),
            val: b.app(refl1, &[nat_c, exp]),
            all: Box::new([t_n]),
        });
    }

    {
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let eq_nat = b.app(eq1, &[nat_c]);
        let id_nat = b.lam(&[nat_c], b0);
        let h_rel = b.app(eq1, &[nat_c, b1, b0]);
        let h_proof = b.lam(&[nat_c, nat_c, h_rel], b0);
        let qmk1 = b.cnst(quot_mk, &[l1]);
        let qlift11 = b.cnst(quot_lift, &[l1, l1]);
        for i in 0u64..12 {
            let li = b.nat_u64(i);
            let q = b.app(qmk1, &[nat_c, eq_nat, li]);
            let lifted = b.app(qlift11, &[nat_c, eq_nat, nat_c, id_nat, h_proof, q]);
            let t_n = b.name(&["B3", &format!("q{i}")]);
            b.push_decl(Decl::Theorem {
                name: t_n,
                level_params: Box::new([]),
                ty: b.app(eq1, &[nat_c, lifted, li]),
                val: b.app(refl1, &[nat_c, li]),
                all: Box::new([t_n]),
            });
        }
    }

    {
        let ps_mk_n = b.name(&["PropStructure", "mk"]);
        let rfl_true = b.app(refl1, &[bool_c, true_bool_c]);
        let ps_val = b.app(
            b.cnst(ps_mk_n, &[]),
            &[
                intro_c,
                true_bool_c,
                intro_c,
                true_bool_c,
                rfl_true,
                intro_c,
            ],
        );
        let d_n = b.name(&["B4", "psVal"]);
        b.push_decl(Decl::Definition {
            name: d_n,
            level_params: Box::new([]),
            ty: ps_c,
            val: ps_val,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d_n]),
        });
        for field in [0u32, 2u32] {
            let t_n = b.name(&["B4", &format!("proj{field}")]);
            b.push_decl(Decl::Theorem {
                name: t_n,
                level_params: Box::new([]),
                ty: true_c,
                val: b.proj(ps_n, field, b.cnst(d_n, &[])),
                all: Box::new([t_n]),
            });
        }
    }

    b.finish()
}

#[test]
fn m4_parallel_valid_multi_branch_dag_identical_check_stats_1_2_4_8() {
    let arena = build_multi_branch_dag_arena();

    let mut seq_stats: Option<CheckStats> = None;
    let mut par_stats: Option<CheckStats> = None;
    for threads in THREAD_MATRIX {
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
            "DAG must accept on {threads} threads, got {outcome:?}"
        );
        assert_eq!(stats.total_decls, arena.decls.len());
        assert_eq!(stats.safe_checked, arena.decls.len());
        assert_eq!(stats.unsafe_skipped, 0);
        assert_eq!(stats.trust_axioms, 0);
        assert_eq!(stats.inductive_blocks, 7);

        if let Some(prev) = seq_stats {
            assert_eq!(stats.total_decls, prev.total_decls);
            assert_eq!(stats.safe_checked, prev.safe_checked);
            assert_eq!(stats.inductive_blocks, prev.inductive_blocks);
            assert_eq!(stats.unsafe_skipped, prev.unsafe_skipped);
            assert_eq!(stats.trust_axioms, prev.trust_axioms);
        } else {
            seq_stats = Some(stats);
        }

        if threads > 1 {
            if let Some(prev_par) = par_stats {
                assert_eq!(stats.safe_checked, prev_par.safe_checked);
                assert_eq!(stats.inductive_blocks, prev_par.inductive_blocks);
            } else {
                par_stats = Some(stats);
            }
        }
    }

    let mut olean_prev: Option<CheckStats> = None;
    for threads in THREAD_MATRIX {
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
        assert!(matches!(outcome, KernelOutcome::Accepted));
        if let Some(prev) = olean_prev {
            assert_eq!(stats.total_decls, prev.total_decls);
            assert_eq!(stats.safe_checked, prev.safe_checked);
            assert_eq!(stats.inductive_blocks, prev.inductive_blocks);
            assert_eq!(stats.unsafe_skipped, prev.unsafe_skipped);
            assert_eq!(stats.trust_axioms, prev.trust_axioms);
            assert_eq!(stats.dag_nodes, prev.dag_nodes);
            assert_eq!(stats.dag_edges, prev.dag_edges);
            assert_eq!(
                stats.ideal_weighted_speedup.to_bits(),
                prev.ideal_weighted_speedup.to_bits()
            );
        } else {
            olean_prev = Some(stats);
        }
    }
}

#[test]
fn m4_parallel_cache_isolation_zero_vs_nonzero_shard_limit_1_2_4_8() {
    let valid = build_multi_branch_dag_arena();
    for shard_limit in [0usize, 4096] {
        for threads in THREAD_MATRIX {
            let (out, stats) = check_arena_with_config(
                &valid,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    cache_shard_limit: shard_limit,
                    verify_cache_rate: 0,
                    session_budget_mib: 0,
                },
            );
            assert!(matches!(out, KernelOutcome::Accepted));
            assert_eq!(stats.safe_checked, valid.decls.len());
            assert_eq!(stats.inductive_blocks, 7);
        }
    }

    let b = Builder::new();
    let (true_n, true_intro) = b.add_true();
    let (eq_n, eq_refl, _) = b.add_eq();
    let (nat_n, _, _, _) = b.add_nat();
    let (sub_n, sub_mk, sub_rec) = b.add_prop_sub(true_n);

    let nat_c = b.cnst(nat_n, &[]);
    let sub_c = b.cnst(sub_n, &[]);
    let tc = b.cnst(true_n, &[]);
    let intro_c = b.cnst(true_intro, &[]);
    let mk_intro = b.app(b.cnst(sub_mk, &[]), &[intro_c]);
    let ax_sub = b.name(&["axSub"]);
    b.push_decl(Decl::Axiom {
        name: ax_sub,
        level_params: Box::new([]),
        ty: sub_c,
        is_unsafe: false,
    });
    let ax_sub_c = b.cnst(ax_sub, &[]);

    let l1 = b.l_succ(LevelId::ZERO);
    let lit1 = b.nat_u64(1);
    let mot = b.lam(&[sub_c], nat_c);
    let minor = b.lam(&[tc], lit1);
    let extract_n = b.name(&["extract"]);
    b.push_decl(Decl::Definition {
        name: extract_n,
        level_params: Box::new([]),
        ty: b.pi(&[sub_c], nat_c),
        val: b.lam(
            &[sub_c],
            b.app(b.cnst(sub_rec, &[l1]), &[mot, minor, b.bvar(0)]),
        ),
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([extract_n]),
    });

    let extract_c = b.cnst(extract_n, &[]);
    let term_b = b.app(extract_c, &[mk_intro]);
    let term_c = b.app(extract_c, &[ax_sub_c]);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl, &[l1]);

    let t_ab = b.name(&["tAB"]);
    b.push_decl(Decl::Theorem {
        name: t_ab,
        level_params: Box::new([]),
        ty: b.app(eq1, &[nat_c, lit1, term_b]),
        val: b.app(refl1, &[nat_c, lit1]),
        all: Box::new([t_ab]),
    });
    let t_bc = b.name(&["tBC"]);
    b.push_decl(Decl::Theorem {
        name: t_bc,
        level_params: Box::new([]),
        ty: b.app(eq1, &[nat_c, term_b, term_c]),
        val: b.app(refl1, &[nat_c, term_b]),
        all: Box::new([t_bc]),
    });
    let t_ac_bad = b.name(&["tACBad"]);
    b.push_decl(Decl::Theorem {
        name: t_ac_bad,
        level_params: Box::new([]),
        ty: b.app(eq1, &[nat_c, lit1, term_c]),
        val: b.app(refl1, &[nat_c, lit1]),
        all: Box::new([t_ac_bad]),
    });

    let bad = b.finish();
    for shard_limit in [0usize, 4096] {
        for threads in THREAD_MATRIX {
            let (out, _) = check_arena_with_config(
                &bad,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    cache_shard_limit: shard_limit,
                    verify_cache_rate: 0,
                    session_budget_mib: 0,
                },
            );
            assert!(
                matches!(out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
                "session cache must never transitively accept A=C (shard={shard_limit}, threads={threads}), got {out:?}"
            );
        }
    }
}

#[test]
fn m4_parallel_ndjson_bad_and_good_equivalence_1_2_4_8() {
    let mut ndjson = String::from("{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n");
    ndjson.push_str("{\"ie\":0,\"sort\":0}\n");
    for i in 1..=20u64 {
        ndjson.push_str(&format!(
            "{{\"in\":{i},\"str\":{{\"pre\":0,\"str\":\"ax{i}\"}}}}\n"
        ));
        ndjson.push_str(&format!(
            "{{\"axiom\":{{\"isUnsafe\":false,\"levelParams\":[],\"name\":{i},\"type\":0}}}}\n"
        ));
    }
    for i in 21..=40u64 {
        let ax_id = i - 20;
        ndjson.push_str(&format!(
            "{{\"in\":{i},\"str\":{{\"pre\":0,\"str\":\"d{i}\"}}}}\n"
        ));
        ndjson.push_str(&format!(
            "{{\"const\":{{\"name\":{ax_id},\"us\":[]}},\"ie\":{i}}}\n"
        ));
        ndjson.push_str(&format!(
            "{{\"def\":{{\"all\":[{i}],\"hints\":{{\"regular\":1}},\"levelParams\":[],\"name\":{i},\"safety\":\"safe\",\"type\":0,\"value\":{i}}}}}\n"
        ));
    }

    let valid_arena = parse_ndjson(ndjson.as_bytes()).expect("valid ndjson DAG");
    let mut prev: Option<CheckStats> = None;
    for threads in THREAD_MATRIX {
        assert!(matches!(
            check_arena_parallel(&valid_arena, threads),
            KernelOutcome::Accepted
        ));
        let (out, stats) = check_arena_with_config(
            &valid_arena,
            CheckConfig {
                num_threads: threads,
                policy: CheckPolicy::OleanLibrary,
                cache_shard_limit: 4096,
                verify_cache_rate: 0,
                session_budget_mib: 0,
            },
        );
        assert!(matches!(out, KernelOutcome::Accepted));
        assert_eq!(stats.safe_checked, 40);
        if let Some(p) = prev {
            assert_eq!(stats.safe_checked, p.safe_checked);
            assert_eq!(stats.dag_nodes, p.dag_nodes);
            assert_eq!(stats.dag_edges, p.dag_edges);
        } else {
            prev = Some(stats);
        }
    }

    let dup_ndjson = format!(
        "{ndjson}{{\"in\":99,\"str\":{{\"pre\":0,\"str\":\"ax1\"}}}}\n{{\"axiom\":{{\"isUnsafe\":false,\"levelParams\":[],\"name\":99,\"type\":0}}}}\n"
    );
    let dup_arena = parse_ndjson(dup_ndjson.as_bytes()).expect("valid ndjson dup");
    assert_rejected_all_threads(
        &dup_arena,
        CheckPolicy::StrictArena,
        Some("DUP_DECL"),
        "duplicate decl via ndjson across 1/2/4/8 threads",
    );
}

// ============================================================================
// 5. Inductive / K-like / Positivity / Metadata Forgery Defenses
// ============================================================================

#[test]
fn m4_k_like_index_strictness_and_non_k_guards() {
    let build = |mode: &str| -> GlobalArena {
        let b = Builder::new();
        let (bool_n, bool_false, bool_true, _) = b.add_bool();
        let (eq_n, eq_refl_n, eq_rec) = b.add_eq();
        let bool_c = b.cnst(bool_n, &[]);
        let false_c = b.cnst(bool_false, &[]);
        let true_c = b.cnst(bool_true, &[]);
        let l1 = b.l_succ(LevelId::ZERO);
        let eq1 = b.cnst(eq_n, &[l1]);

        let h_good = b.name(&["hGood"]);
        let h_bad = b.name(&["hBad"]);
        b.push_decl(Decl::Axiom {
            name: h_good,
            level_params: Box::new([]),
            ty: b.app(eq1, &[bool_c, true_c, true_c]),
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: h_bad,
            level_params: Box::new([]),
            ty: b.app(eq1, &[bool_c, true_c, false_c]),
            is_unsafe: false,
        });

        let rec_1_1 = b.cnst(eq_rec, &[l1, l1]);
        let b0 = b.bvar(0);
        let mot_good = b.lam(&[bool_c, b.app(eq1, &[bool_c, true_c, b0])], bool_c);
        let mot_bad_param = b.lam(&[bool_c, b.app(eq1, &[bool_c, false_c, b0])], bool_c);

        let rec_expr = match mode {
            "good" => b.app(
                rec_1_1,
                &[
                    bool_c,
                    true_c,
                    mot_good,
                    true_c,
                    true_c,
                    b.cnst(h_good, &[]),
                ],
            ),
            "bad_index" => b.app(
                rec_1_1,
                &[
                    bool_c,
                    true_c,
                    mot_good,
                    true_c,
                    false_c,
                    b.cnst(h_bad, &[]),
                ],
            ),
            "bad_param" => b.app(
                rec_1_1,
                &[
                    bool_c,
                    false_c,
                    mot_bad_param,
                    true_c,
                    true_c,
                    b.cnst(h_good, &[]),
                ],
            ),
            _ => unreachable!(),
        };

        let refl1 = b.cnst(eq_refl_n, &[l1]);
        let thm_n = b.name(&["kCheck"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(eq1, &[bool_c, rec_expr, true_c]),
            val: b.app(refl1, &[bool_c, true_c]),
            all: Box::new([thm_n]),
        });
        b.finish()
    };

    assert_accepted_all_threads(
        &build("good"),
        CheckPolicy::StrictArena,
        "valid K-like reduction",
    );
    assert_rejected_all_threads(
        &build("bad_index"),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "K-like must reject index mismatch (true != false)",
    );
    assert_rejected_all_threads(
        &build("bad_param"),
        CheckPolicy::StrictArena,
        None,
        "K-like must reject param mismatch",
    );
}

#[test]
fn m4_inductive_forged_is_k_rejected() {
    // Forged `k = true` on 2-ctor `MyBool` (`rec-k-lie`) and on 1-field `PropSub` (`101_ruleKAcc` shape)
    {
        let b = Builder::new();
        let mb_n = b.name(&["MyBool"]);
        let mb_t = b.name(&["MyBool", "tt"]);
        let mb_f = b.name(&["MyBool", "ff"]);
        let mb_rec = b.name(&["MyBool", "rec"]);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let type0 = b.type0();
        let mb_c = b.cnst(mb_n, &[]);
        let tt_c = b.cnst(mb_t, &[]);
        let ff_c = b.cnst(mb_f, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b3 = b.bvar(3);

        let mot = b.pi(&[mb_c], sort_u);
        let m_t = b.app(b0, &[tt_c]);
        let m_f = b.app(b1, &[ff_c]);
        let rec_ty = b.pi(&[mot, m_t, m_f, mb_c], b.app(b3, &[b0]));
        let rhs_t = b.lam(&[mot, m_t, m_f], b1);
        let rhs_f = b.lam(&[mot, m_t, m_f], b0);

        b.push_inductive_block(
            vec![InductiveInfo {
                name: mb_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([mb_n]),
                ctors: Box::new([mb_t, mb_f]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: mb_t,
                    level_params: Box::new([]),
                    ty: mb_c,
                    indep_ind: mb_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: mb_f,
                    level_params: Box::new([]),
                    ty: mb_c,
                    indep_ind: mb_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: mb_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([mb_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: mb_t,
                        nfields: 0,
                        rhs: rhs_t,
                    },
                    RecursorRule {
                        ctor: mb_f,
                        nfields: 0,
                        rhs: rhs_f,
                    },
                ]),
                k: true, // FORGED!
                is_unsafe: false,
            }],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("BAD_REC_META"),
            "forged k=true on 2-ctor MyBool must reject",
        );
    }

    // Polymorphic `PUnit.{u} : Sort u` (level_is_zero(Param u) == false!) claiming `k = true`
    {
        let b = Builder::new();
        let u = b.name(&["u"]);
        let v = b.name(&["v"]);
        let lu = b.l_param(u);
        let lv = b.l_param(v);
        let sort_u = b.sort(lu);
        let sort_v = b.sort(lv);
        let pu_n = b.name(&["PUnit"]);
        let pu_mk = b.name(&["PUnit", "unit"]);
        let pu_rec = b.name(&["PUnit", "rec"]);
        let pu_c = b.cnst(pu_n, &[lu]);
        let mk_c = b.cnst(pu_mk, &[lu]);
        let b0 = b.bvar(0);
        let b2 = b.bvar(2);
        let mot = b.pi(&[pu_c], sort_v);
        let min = b.app(b0, &[mk_c]);
        let rec_ty = b.pi(&[mot, min, pu_c], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot, min], b0);
        b.push_inductive_block(
            vec![InductiveInfo {
                name: pu_n,
                level_params: Box::new([u]),
                ty: sort_u,
                num_params: 0,
                num_indices: 0,
                all: Box::new([pu_n]),
                ctors: Box::new([pu_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: pu_mk,
                level_params: Box::new([u]),
                ty: pu_c,
                indep_ind: pu_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: pu_rec,
                level_params: Box::new([v, u]),
                ty: rec_ty,
                all: Box::new([pu_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: pu_mk,
                    nfields: 0,
                    rhs,
                }]),
                k: true, // FORGED: PUnit.{u} is NOT strictly Prop!
                is_unsafe: false,
            }],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("BAD_REC_META"),
            "forged k=true on polymorphic PUnit.{u} must reject",
        );
    }

    // 1-field `PropSub : Prop | mk (h : True) : PropSub` claiming `k = true` (`101_ruleKAcc` shape)
    {
        let b = Builder::new();
        let (true_n, _) = b.add_true();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let prop = b.prop();
        let tc = b.cnst(true_n, &[]);
        let sub_n = b.name(&["PropSubK"]);
        let mk_n = b.name(&["PropSubK", "mk"]);
        let rec_n = b.name(&["PropSubK", "rec"]);
        let sc = b.cnst(sub_n, &[]);
        let mkc = b.cnst(mk_n, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let mk_ty = b.pi(&[tc], sc);
        let mot_ty = b.pi(&[sc], sort_u);
        let minor_ty = b.pi(&[tc], b.app(b1, &[b.app(mkc, &[b0])]));
        let rec_ty = b.pi(&[mot_ty, minor_ty, sc], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot_ty, minor_ty, tc], b.app(b1, &[b0]));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: sub_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([sub_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: sub_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([sub_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: mk_n,
                    nfields: 1,
                    rhs,
                }]),
                k: true, // FORGED: 1-field constructor forbids K-reduction!
                is_unsafe: false,
            }],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("BAD_REC_META"),
            "forged k=true on 1-field PropSub must reject",
        );
    }
}

#[test]
fn m4_inductive_forged_large_elim_rejected() {
    // `PolyBool.{u} : Sort u | tt | ff` (`Param(u)` can be 0!) claiming extra level param `[v, u]`
    let b = Builder::new();
    let u = b.name(&["u"]);
    let v = b.name(&["v"]);
    let lu = b.l_param(u);
    let lv = b.l_param(v);
    let sort_u = b.sort(lu);
    let sort_v = b.sort(lv);
    let mb_n = b.name(&["PolyBool"]);
    let mb_t = b.name(&["PolyBool", "tt"]);
    let mb_f = b.name(&["PolyBool", "ff"]);
    let mb_rec = b.name(&["PolyBool", "rec"]);
    let mb_c = b.cnst(mb_n, &[lu]);
    let tt_c = b.cnst(mb_t, &[lu]);
    let ff_c = b.cnst(mb_f, &[lu]);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b3 = b.bvar(3);

    let mot = b.pi(&[mb_c], sort_v);
    let m_t = b.app(b0, &[tt_c]);
    let m_f = b.app(b1, &[ff_c]);
    let rec_ty = b.pi(&[mot, m_t, m_f, mb_c], b.app(b3, &[b0]));
    let rhs_t = b.lam(&[mot, m_t, m_f], b1);
    let rhs_f = b.lam(&[mot, m_t, m_f], b0);

    b.push_inductive_block(
        vec![InductiveInfo {
            name: mb_n,
            level_params: Box::new([u]),
            ty: sort_u,
            num_params: 0,
            num_indices: 0,
            all: Box::new([mb_n]),
            ctors: Box::new([mb_t, mb_f]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: mb_t,
                level_params: Box::new([u]),
                ty: mb_c,
                indep_ind: mb_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: mb_f,
                level_params: Box::new([u]),
                ty: mb_c,
                indep_ind: mb_n,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: mb_rec,
            level_params: Box::new([v, u]), // FORGED large elim!
            ty: rec_ty,
            all: Box::new([mb_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: mb_t,
                    nfields: 0,
                    rhs: rhs_t,
                },
                RecursorRule {
                    ctor: mb_f,
                    nfields: 0,
                    rhs: rhs_f,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );
    assert_rejected_all_threads(
        &b.finish(),
        CheckPolicy::StrictArena,
        Some("REC_LEVEL_PARAMS"),
        "forged large_elim on Sort u 2-ctor inductive must reject",
    );
}

#[test]
fn m4_inductive_forged_nfields_ctor_fields_and_rule_proof_irrel_rejected() {
    // 1. Forged `rule.nfields = 0` on 1-field ctor (`Bool` field -> Prop-only elim, valid rec type!)
    {
        let b = Builder::new();
        let (bool_n, _, _, _) = b.add_bool();
        let tc = b.cnst(bool_n, &[]);
        let s_n = b.name(&["Wrap"]);
        let s_mk = b.name(&["Wrap", "mk"]);
        let s_rec = b.name(&["Wrap", "rec"]);
        let s_c = b.cnst(s_n, &[]);
        let mk_c = b.cnst(s_mk, &[]);
        let prop = b.prop();
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let mk_ty = b.pi(&[tc], s_c);
        let mot = b.pi(&[s_c], prop);
        let min = b.pi(&[tc], b.app(b1, &[b.app(mk_c, &[b0])]));
        let rec_ty = b.pi(&[mot, min, s_c], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot, min, tc], b.app(b1, &[b0]));

        b.push_inductive_block(
            vec![InductiveInfo {
                name: s_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([s_n]),
                ctors: Box::new([s_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: s_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: s_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: s_rec,
                level_params: Box::new([]),
                ty: rec_ty,
                all: Box::new([s_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: s_mk,
                    nfields: 0, // FORGED!
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("INVALID_REC_RULE_META"),
            "forged rule.nfields=0 on 1-field ctor must reject",
        );
    }

    // 2. Forged `ConstructorInfo::num_fields = 0` (`ctor-num-fields`)
    {
        let b = Builder::new();
        let (bool_n, _, _, _) = b.add_bool();
        let bool_c = b.cnst(bool_n, &[]);
        let type0 = b.type0();
        let s_n = b.name(&["LieFields"]);
        let s_mk = b.name(&["LieFields", "mk"]);
        let s_rec = b.name(&["LieFields", "rec"]);
        let s_c = b.cnst(s_n, &[]);
        let b0 = b.bvar(0);
        b.push_inductive_block(
            vec![InductiveInfo {
                name: s_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([s_n]),
                ctors: Box::new([s_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: s_mk,
                level_params: Box::new([]),
                ty: b.pi(&[bool_c], s_c),
                indep_ind: s_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0, // FORGED!
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: s_rec,
                level_params: Box::new([]),
                ty: b.pi(&[s_c], b0),
                all: Box::new([s_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            None,
            "forged ctor num_fields=0 must reject",
        );
    }

    // 3. Forged rule `rhs` trying to abuse Proof Irrelevance (`rec-rule-proof-irrel`):
    //    `J : Prop | j1 : J`, `J.rec`'s rule returns `j1` instead of `minor` (`b0`).
    {
        let b = Builder::new();
        let prop = b.prop();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let j_n = b.name(&["J"]);
        let j1_n = b.name(&["J", "j1"]);
        let j_rec = b.name(&["J", "rec"]);
        let j_c = b.cnst(j_n, &[]);
        let j1_c = b.cnst(j1_n, &[]);
        let b0 = b.bvar(0);
        let b2 = b.bvar(2);
        let mot = b.pi(&[j_c], sort_u);
        let min = b.app(b0, &[j1_c]);
        let rec_ty = b.pi(&[mot, min, j_c], b.app(b2, &[b0]));
        let forged_rhs = b.lam(&[mot, min], j1_c); // WRONG TERM (not minor `b0`)!
        b.push_inductive_block(
            vec![InductiveInfo {
                name: j_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([j_n]),
                ctors: Box::new([j1_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: j1_n,
                level_params: Box::new([]),
                ty: j_c,
                indep_ind: j_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: j_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([j_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: j1_n,
                    nfields: 0,
                    rhs: forged_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("INVALID_IOTA_RULE"),
            "forged J.rec rule RHS must reject",
        );
    }
}

#[test]
fn m4_inductive_orphan_ctor_rec_and_forged_split_all() {
    // 1. Standalone Constructor outside inductive block -> ORPHAN_IND_DECL
    {
        let b = Builder::new();
        let prop = b.prop();
        let c_n = b.name(&["OrphanCtor"]);
        let ind_n = b.name(&["Ghost"]);
        b.push_decl(Decl::Constructor(ConstructorInfo {
            name: c_n,
            level_params: Box::new([]),
            ty: prop,
            indep_ind: ind_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }));
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("ORPHAN_IND_DECL"),
            "standalone constructor outside block",
        );
    }

    // 2. Standalone Recursor outside inductive block -> ORPHAN_IND_DECL
    {
        let b = Builder::new();
        let prop = b.prop();
        let r_n = b.name(&["OrphanRec"]);
        let ind_n = b.name(&["Ghost"]);
        b.push_decl(Decl::Recursor(RecursorInfo {
            name: r_n,
            level_params: Box::new([]),
            ty: prop,
            all: Box::new([ind_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 0,
            num_minors: 0,
            rules: Box::new([]),
            k: false,
            is_unsafe: false,
        }));
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("ORPHAN_IND_DECL"),
            "standalone recursor outside block",
        );
    }

    // 3. Extra/orphan recursor inside inductive block (`bugs/orphan-rec`)
    {
        let b = Builder::new();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let prop = b.prop();
        let f_n = b.name(&["F"]);
        let f_rec = b.name(&["F", "rec"]);
        let rogue_rec = b.name(&["rogue"]);
        let fc = b.cnst(f_n, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let mot = b.pi(&[fc], sort_u);
        let rec_ty = b.pi(&[mot, fc], b.app(b1, &[b0]));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: f_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([f_n]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![
                RecursorInfo {
                    name: f_rec,
                    level_params: Box::new([u]),
                    ty: rec_ty,
                    all: Box::new([f_n]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 0,
                    rules: Box::new([]),
                    k: false,
                    is_unsafe: false,
                },
                RecursorInfo {
                    name: rogue_rec,
                    level_params: Box::new([]),
                    ty: fc,
                    all: Box::new([]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 0,
                    num_minors: 0,
                    rules: Box::new([]),
                    k: false,
                    is_unsafe: false,
                },
            ],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            None,
            "extra orphan recursor inside inductive block",
        );
    }

    // 4. Forged `all: [False, Fake]` (`inductive-forged-all`)
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let prop = b.prop();
        let fake_n = b.name(&["Fake"]);
        let fake_mk = b.name(&["Fake", "mk"]);
        let fc = b.cnst(false_n, &[]);
        b.push_inductive_block(
            vec![InductiveInfo {
                name: fake_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([false_n, fake_n]),
                ctors: Box::new([fake_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: fake_mk,
                level_params: Box::new([]),
                ty: fc,
                indep_ind: fake_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("IND_FORGED_ALL"),
            "forged all=[False, Fake] must reject",
        );
    }
}

#[test]
fn m4_positivity_negative_occurrence_hidden_behind_reducible_def() {
    for hints in [ReducibilityHints::Abbrev, ReducibilityHints::Regular(1)] {
        let b = Builder::new();
        let type0 = b.type0();
        let b1 = b.bvar(1);
        let ct_n = b.name(&["constType"]);
        b.push_decl(Decl::Definition {
            name: ct_n,
            level_params: Box::new([]),
            ty: b.pi(&[type0, type0], type0),
            val: b.lam(&[type0, type0], b1),
            hints,
            safety: DefinitionSafety::Safe,
            all: Box::new([ct_n]),
        });

        let a_n = b.name(&["aType"]);
        b.push_decl(Decl::Axiom {
            name: a_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });

        let bad_n = b.name(&["Bad"]);
        let bad_mk = b.name(&["Bad", "mk"]);
        let bad_rec = b.name(&["Bad", "rec"]);
        let bad_c = b.cnst(bad_n, &[]);
        let dom = b.app(b.cnst(ct_n, &[]), &[b.cnst(a_n, &[]), bad_c]);
        let arg_ty = b.pi(&[dom], bad_c);
        let mk_ty = b.pi(&[arg_ty], bad_c);

        b.push_inductive_block(
            vec![InductiveInfo {
                name: bad_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([bad_n]),
                ctors: Box::new([bad_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: bad_mk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: bad_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: bad_rec,
                level_params: Box::new([]),
                ty: b.prop(),
                all: Box::new([bad_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 0,
                num_minors: 0,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("NEG_OCCURRENCE"),
            "negative occurrence hidden behind reducible def",
        );
    }

    let ndjson = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"constType\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"x\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"y\"}}\n",
        "{\"il\":1,\"succ\":0}\n",
        "{\"ie\":0,\"sort\":1}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":0,\"name\":3,\"type\":0},\"ie\":1}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":1,\"name\":2,\"type\":0},\"ie\":2}\n",
        "{\"bvar\":1,\"ie\":3}\n",
        "{\"ie\":4,\"lam\":{\"binderInfo\":\"default\",\"body\":3,\"name\":3,\"type\":0}}\n",
        "{\"ie\":5,\"lam\":{\"binderInfo\":\"default\",\"body\":4,\"name\":2,\"type\":0}}\n",
        "{\"def\":{\"all\":[1],\"hints\":\"abbrev\",\"levelParams\":[],\"name\":1,\"safety\":\"safe\",\"type\":2,\"value\":5}}\n",
        "{\"in\":4,\"str\":{\"pre\":0,\"str\":\"aType\"}}\n",
        "{\"axiom\":{\"isUnsafe\":false,\"levelParams\":[],\"name\":4,\"type\":0}}\n",
        "{\"in\":5,\"str\":{\"pre\":0,\"str\":\"Bad\"}}\n",
        "{\"in\":6,\"str\":{\"pre\":5,\"str\":\"mk\"}}\n",
        "{\"in\":7,\"str\":{\"pre\":5,\"str\":\"rec\"}}\n",
        "{\"const\":{\"name\":1,\"us\":[]},\"ie\":6}\n",
        "{\"const\":{\"name\":4,\"us\":[]},\"ie\":7}\n",
        "{\"app\":{\"arg\":7,\"fn\":6},\"ie\":8}\n",
        "{\"const\":{\"name\":5,\"us\":[]},\"ie\":9}\n",
        "{\"app\":{\"arg\":9,\"fn\":8},\"ie\":10}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":9,\"name\":2,\"type\":10},\"ie\":11}\n",
        "{\"forallE\":{\"binderInfo\":\"default\",\"body\":9,\"name\":2,\"type\":11},\"ie\":12}\n",
        "{\"ie\":13,\"sort\":0}\n",
        "{\"inductive\":{\"ctors\":[{\"cidx\":0,\"induct\":5,\"isUnsafe\":false,\"levelParams\":[],\"name\":6,\"numFields\":1,\"numParams\":0,\"type\":12}],\"recs\":[{\"all\":[5],\"isUnsafe\":false,\"k\":false,\"levelParams\":[],\"name\":7,\"numIndices\":0,\"numMinors\":0,\"numMotives\":0,\"numParams\":0,\"rules\":[],\"type\":13}],\"types\":[{\"all\":[5],\"ctors\":[6],\"isRec\":false,\"isReflexive\":false,\"isUnsafe\":false,\"levelParams\":[],\"name\":5,\"numIndices\":0,\"numNested\":0,\"numParams\":0,\"type\":0}]}}\n",
    );
    let parsed = parse_ndjson(ndjson.as_bytes()).expect("valid ndjson");
    assert_rejected_all_threads(
        &parsed,
        CheckPolicy::StrictArena,
        Some("NEG_OCCURRENCE"),
        "ndjson 057_indNegReducible must reject",
    );
}

#[test]
fn m4_header_duplicate_level_params_rejected() {
    {
        let b = Builder::new();
        let u = b.name(&["u"]);
        let f = b.name(&["dupDef"]);
        let prop = b.prop();
        b.push_decl(Decl::Definition {
            name: f,
            level_params: Box::new([u, u]),
            ty: prop,
            val: prop,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([f]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("DUP_LEVEL_PARAM"),
            "dup level param in Definition",
        );
    }

    {
        let b = Builder::new();
        let u = b.name(&["u"]);
        let ind = b.name(&["DupInd"]);
        let prop = b.prop();
        b.push_inductive_block(
            vec![InductiveInfo {
                name: ind,
                level_params: Box::new([u, u]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([ind]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![],
        );
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("DUP_LEVEL_PARAM"),
            "dup level param in Inductive",
        );
    }

    let ndjson_dup = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"tut06_bad01\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"il\":1,\"param\":2}\n",
        "{\"il\":2,\"succ\":0}\n",
        "{\"ie\":0,\"sort\":2}\n",
        "{\"ie\":1,\"sort\":0}\n",
        "{\"def\":{\"all\":[1],\"hints\":\"opaque\",\"levelParams\":[2,2],\"name\":1,\"safety\":\"safe\",\"type\":0,\"value\":1}}\n",
    );
    let parsed = parse_ndjson(ndjson_dup.as_bytes()).expect("valid ndjson");
    assert_rejected_all_threads(
        &parsed,
        CheckPolicy::StrictArena,
        Some("DUP_LEVEL_PARAM"),
        "ndjson dup level param",
    );
}

#[test]
fn m4_header_loose_bvar_in_value_type_and_inductive_rejected() {
    for target in [
        "def_val",
        "def_ty",
        "thm_val",
        "thm_ty",
        "ax_ty",
        "ind_ty",
        "nested_lam",
    ] {
        let b = Builder::new();
        let prop = b.prop();
        let type0 = b.type0();
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let n = b.name(&["looseTarget"]);
        match target {
            "def_val" => b.push_decl(Decl::Definition {
                name: n,
                level_params: Box::new([]),
                ty: type0,
                val: b0,
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([n]),
            }),
            "def_ty" => b.push_decl(Decl::Definition {
                name: n,
                level_params: Box::new([]),
                ty: b0,
                val: prop,
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([n]),
            }),
            "thm_val" => {
                let (true_n, _) = b.add_true();
                let tc = b.cnst(true_n, &[]);
                b.push_decl(Decl::Theorem {
                    name: n,
                    level_params: Box::new([]),
                    ty: tc,
                    val: b0,
                    all: Box::new([n]),
                });
            }
            "thm_ty" => {
                let (_, true_intro) = b.add_true();
                b.push_decl(Decl::Theorem {
                    name: n,
                    level_params: Box::new([]),
                    ty: b0,
                    val: b.cnst(true_intro, &[]),
                    all: Box::new([n]),
                });
            }
            "ax_ty" => b.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: b0,
                is_unsafe: false,
            }),
            "ind_ty" => b.push_inductive_block(
                vec![InductiveInfo {
                    name: n,
                    level_params: Box::new([]),
                    ty: b0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([n]),
                    ctors: Box::new([]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![],
                vec![],
            ),
            "nested_lam" => {
                let lam_loose = b.lam(&[prop], b1);
                b.push_decl(Decl::Definition {
                    name: n,
                    level_params: Box::new([]),
                    ty: b.pi(&[prop], type0),
                    val: lam_loose,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([n]),
                });
            }
            _ => unreachable!(),
        }
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("LOOSE_BVAR"),
            &format!("loose BVar in {target} must reject"),
        );
    }
}

#[derive(Clone, Copy)]
enum AnnMode {
    PoisonedOut,
    PoisonedOpt,
    GenuineOut,
    GenuineOpt,
}

fn build_type_annotation_arena(mode: AnnMode) -> GlobalArena {
    let b = Builder::new();
    let false_n = b.add_false();
    let (true_n, true_intro) = b.add_true();
    let false_c = b.cnst(false_n, &[]);
    let true_c = b.cnst(true_n, &[]);
    let intro_c = b.cnst(true_intro, &[]);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);
    let prop = b.prop();
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);

    let (wrapped_field, stripped_field) = match mode {
        AnnMode::PoisonedOut | AnnMode::GenuineOut => {
            let out_n = b.name(&["outParam"]);
            let out_ty = b.pi(&[sort_u], sort_u);
            let out_val = match mode {
                AnnMode::PoisonedOut => b.lam(&[sort_u], b.pi(&[true_c], b1)),
                AnnMode::GenuineOut => b.lam(&[sort_u], b0),
                AnnMode::PoisonedOpt | AnnMode::GenuineOpt => unreachable!(),
            };
            b.push_decl(Decl::Definition {
                name: out_n,
                level_params: Box::new([u]),
                ty: out_ty,
                val: out_val,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([out_n]),
            });
            (b.app(b.cnst(out_n, &[LevelId::ZERO]), &[false_c]), false_c)
        }
        AnnMode::PoisonedOpt | AnnMode::GenuineOpt => {
            let opt_n = b.name(&["optParam"]);
            let opt_ty = b.pi(&[sort_u, b0], sort_u);
            let opt_val = match mode {
                AnnMode::PoisonedOpt => b.lam(&[sort_u, b0], b.pi(&[true_c], b2)),
                AnnMode::GenuineOpt => b.lam(&[sort_u, b0], b1),
                AnnMode::PoisonedOut | AnnMode::GenuineOut => unreachable!(),
            };
            b.push_decl(Decl::Definition {
                name: opt_n,
                level_params: Box::new([u]),
                ty: opt_ty,
                val: opt_val,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([opt_n]),
            });
            (
                b.app(b.cnst(opt_n, &[LevelId::ZERO]), &[true_c, intro_c]),
                true_c,
            )
        }
    };

    let g_n = b.name(&["AnnInd"]);
    let g_mk = b.name(&["AnnInd", "mk"]);
    let g_rec = b.name(&["AnnInd", "rec"]);
    let g_c = b.cnst(g_n, &[]);
    let g_mk_c = b.cnst(g_mk, &[]);

    let mk_ty = b.pi(&[wrapped_field], g_c);
    let mot = b.pi(&[g_c], sort_u);
    let min = b.pi(&[stripped_field], b.app(b1, &[b.app(g_mk_c, &[b0])]));
    let rec_ty = b.pi(&[mot, min, g_c], b.app(b2, &[b0]));
    let rhs = b.lam(&[mot, min, stripped_field], b.app(b1, &[b0]));

    b.push_inductive_block(
        vec![InductiveInfo {
            name: g_n,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([g_n]),
            ctors: Box::new([g_mk]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: g_mk,
            level_params: Box::new([]),
            ty: mk_ty,
            indep_ind: g_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: g_rec,
            level_params: Box::new([u]),
            ty: rec_ty,
            all: Box::new([g_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: g_mk,
                nfields: 1,
                rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );
    b.finish()
}

#[test]
fn m4_poisoned_out_param_rejected() {
    assert_rejected_all_threads(
        &build_type_annotation_arena(AnnMode::PoisonedOut),
        CheckPolicy::StrictArena,
        Some("INVALID_REC_TYPE"),
        "poisoned outParam must NOT strip into False",
    );
}

#[test]
fn m4_poisoned_opt_param_rejected() {
    assert_rejected_all_threads(
        &build_type_annotation_arena(AnnMode::PoisonedOpt),
        CheckPolicy::StrictArena,
        Some("INVALID_REC_TYPE"),
        "poisoned optParam must NOT strip into True",
    );
}

#[test]
fn m4_genuine_out_and_opt_param_accepted() {
    assert_accepted_all_threads(
        &build_type_annotation_arena(AnnMode::GenuineOut),
        CheckPolicy::StrictArena,
        "genuine identity outParam accepted",
    );
    assert_accepted_all_threads(
        &build_type_annotation_arena(AnnMode::GenuineOpt),
        CheckPolicy::StrictArena,
        "genuine identity optParam accepted",
    );
}

// ============================================================================
// Issue #266: LitNat/LitStr zero-axiom False exploits, Eq.refl forgery,
// check_level_allowed OOB panic, is_prop Sort universe check, & quot level DAG
// ============================================================================

#[test]
fn m4_issue266_lit_nat_zero_axiom_false_and_forged_nat_rejected() {
    // 1. PoC: `inductive False : Prop; def Nat : Prop := False; theorem boom : False := 0`
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let prop = b.prop();
        let false_c = b.cnst(false_n, &[]);
        let nat_n = b.name(&["Nat"]);
        let boom_n = b.name(&["boom"]);
        let lit0 = b.nat_u64(0);
        b.push_decl(Decl::Definition {
            name: nat_n,
            level_params: Box::new([]),
            ty: prop,
            val: false_c,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_n]),
        });
        b.push_decl(Decl::Theorem {
            name: boom_n,
            level_params: Box::new([]),
            ty: false_c,
            val: lit0,
            all: Box::new([boom_n]),
        });
        let arena = b.finish();
        assert_rejected_all_threads(
            &arena,
            CheckPolicy::StrictArena,
            Some("INVALID_NAT"),
            "def Nat : Prop := False; theorem boom : False := 0 must reject",
        );
        assert_rejected_all_threads(
            &arena,
            CheckPolicy::OleanLibrary,
            Some("INVALID_NAT"),
            "def Nat : Prop := False; theorem boom : False := 0 must reject in OleanLibrary",
        );
    }

    // 2. Universe-polymorphic axiom `axiom Nat.{u} : Sort u` must reject LitNat (prevents malformed Const(Nat, [])).
    {
        let b = Builder::new();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let nat_n = b.name(&["Nat"]);
        let bad_n = b.name(&["bad_nat"]);
        let nat_0 = b.cnst(nat_n, &[LevelId::ZERO]);
        let lit0 = b.nat_u64(0);
        b.push_decl(Decl::Axiom {
            name: nat_n,
            level_params: Box::new([u]),
            ty: sort_u,
            is_unsafe: false,
        });
        b.push_decl(Decl::Definition {
            name: bad_n,
            level_params: Box::new([]),
            ty: nat_0,
            val: lit0,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([bad_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("INVALID_NAT"),
            "axiom Nat.{u} : Sort u with LitNat must reject",
        );
    }

    // 3. Empty `inductive Nat : Type 0` (0 ctors) allows zero-axiom `Nat.rec (fun _ => False) 0 : False`!
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let false_c = b.cnst(false_n, &[]);
        let type0 = b.type0();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let nat_n = b.name(&["Nat"]);
        let nat_rec = b.name(&["Nat", "rec"]);
        let nat_c = b.cnst(nat_n, &[]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let mot = b.pi(&[nat_c], sort_u);
        let rec_ty = b.pi(&[mot, nat_c], b.app(b1, &[b0]));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: nat_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nat_n]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![RecursorInfo {
                name: nat_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([nat_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 0,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );
        let boom_n = b.name(&["boom"]);
        let rec0 = b.cnst(nat_rec, &[LevelId::ZERO]);
        let mot_false = b.lam(&[nat_c], false_c);
        let lit0 = b.nat_u64(0);
        let proof = b.app(rec0, &[mot_false, lit0]);
        b.push_decl(Decl::Theorem {
            name: boom_n,
            level_params: Box::new([]),
            ty: false_c,
            val: proof,
            all: Box::new([boom_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("INVALID_NAT"),
            "empty inductive Nat : Type 0 with LitNat must reject",
        );
    }
}

#[test]
fn m4_issue266_lit_str_zero_axiom_false_forged_and_canonical_string() {
    // 1. PoC: `inductive False : Prop; def String : Prop := False; theorem boom : False := ""`
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let prop = b.prop();
        let false_c = b.cnst(false_n, &[]);
        let str_n = b.name(&["String"]);
        let boom_n = b.name(&["boom"]);
        let lit_empty = b.0.borrow_mut().intern_str("");
        b.push_decl(Decl::Definition {
            name: str_n,
            level_params: Box::new([]),
            ty: prop,
            val: false_c,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([str_n]),
        });
        b.push_decl(Decl::Theorem {
            name: boom_n,
            level_params: Box::new([]),
            ty: false_c,
            val: lit_empty,
            all: Box::new([boom_n]),
        });
        let arena = b.finish();
        assert_rejected_all_threads(
            &arena,
            CheckPolicy::StrictArena,
            Some("INVALID_STRING"),
            "def String : Prop := False; theorem boom : False := \"\" must reject",
        );
        assert_rejected_all_threads(
            &arena,
            CheckPolicy::OleanLibrary,
            Some("INVALID_STRING"),
            "def String : Prop := False; theorem boom : False := \"\" must reject in OleanLibrary",
        );
    }

    // 2. Forged `inductive String : Type 0 | mk (e : Empty) : String` proves False via `String.rec` + `""`.
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let false_c = b.cnst(false_n, &[]);
        let type0 = b.type0();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let empty_n = b.name(&["Empty"]);
        let empty_rec = b.name(&["Empty", "rec"]);
        let empty_c = b.cnst(empty_n, &[]);
        let empty_mot = b.pi(&[empty_c], sort_u);
        let empty_rec_ty = b.pi(&[empty_mot, empty_c], b.app(b1, &[b0]));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: empty_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([empty_n]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![RecursorInfo {
                name: empty_rec,
                level_params: Box::new([u]),
                ty: empty_rec_ty,
                all: Box::new([empty_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 0,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );

        let str_n = b.name(&["String"]);
        let str_mk = b.name(&["String", "mk"]);
        let str_rec = b.name(&["String", "rec"]);
        let str_c = b.cnst(str_n, &[]);
        let str_mk_c = b.cnst(str_mk, &[]);
        let mk_ty = b.pi(&[empty_c], str_c);
        let mot = b.pi(&[str_c], sort_u);
        let minor = b.pi(&[empty_c], b.app(b1, &[b.app(str_mk_c, &[b0])]));
        let rec_ty = b.pi(&[mot, minor, str_c], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot, minor, empty_c], b.app(b1, &[b0]));
        b.push_inductive_block(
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
                ty: mk_ty,
                indep_ind: str_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: str_rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([str_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: str_mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let boom_n = b.name(&["boom"]);
        let str_rec0 = b.cnst(str_rec, &[LevelId::ZERO]);
        let empty_rec0 = b.cnst(empty_rec, &[LevelId::ZERO]);
        let mot_str = b.lam(&[str_c], false_c);
        let mot_empty = b.lam(&[empty_c], false_c);
        let elim_empty = b.lam(&[empty_c], b.app(empty_rec0, &[mot_empty, b0]));
        let lit_empty = b.0.borrow_mut().intern_str("");
        let proof = b.app(str_rec0, &[mot_str, elim_empty, lit_empty]);
        b.push_decl(Decl::Theorem {
            name: boom_n,
            level_params: Box::new([]),
            ty: false_c,
            val: proof,
            all: Box::new([boom_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("INVALID_STRING"),
            "forged String.mk : Empty -> String with LitStr must reject",
        );
    }

    // 3. Positive: canonical Lean 4.36 `String` (`String.ofByteArray : (b : ByteArray) -> ByteArray.IsValidUTF8 b -> String`)
    //    must be accepted across 1/2/4/8 threads.
    {
        let b = Builder::new();
        let type0 = b.type0();
        let prop = b.prop();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);

        let ba_n = b.name(&["ByteArray"]);
        let valid_n = b.name(&["ByteArray", "IsValidUTF8"]);
        let ba_c = b.cnst(ba_n, &[]);
        let valid_c = b.cnst(valid_n, &[]);
        b.push_decl(Decl::Axiom {
            name: ba_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: valid_n,
            level_params: Box::new([]),
            ty: b.pi(&[ba_c], prop),
            is_unsafe: false,
        });

        let str_n = b.name(&["String"]);
        let ctor_n = b.name(&["String", "ofByteArray"]);
        let rec_n = b.name(&["String", "rec"]);
        let str_c = b.cnst(str_n, &[]);
        let ctor_c = b.cnst(ctor_n, &[]);
        let valid_b0 = b.app(valid_c, &[b0]);
        let ctor_ty = b.pi(&[ba_c, valid_b0], str_c);
        let mot = b.pi(&[str_c], sort_u);
        let minor_ret = b.app(b2, &[b.app(ctor_c, &[b1, b0])]);
        let minor = b.pi(&[ba_c, valid_b0], minor_ret);
        let rec_ty = b.pi(&[mot, minor, str_c], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot, minor, ba_c, valid_b0], b.app(b2, &[b1, b0]));
        let _ = b3;
        b.push_inductive_block(
            vec![InductiveInfo {
                name: str_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([str_n]),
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
                indep_ind: str_n,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([str_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: ctor_n,
                    nfields: 2,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let ok_n = b.name(&["greeting"]);
        let lit_hi = b.0.borrow_mut().intern_str("hello-λ");
        b.push_decl(Decl::Definition {
            name: ok_n,
            level_params: Box::new([]),
            ty: str_c,
            val: lit_hi,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([ok_n]),
        });
        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "canonical Lean 4.36 String.ofByteArray inductive with LitStr accepted",
        );
    }
}

#[test]
fn m4_issue299_lit_str_forged_companions_zero_axiom_false_rejected() {
    // Trigger A: empty `inductive List` + `String.mk : List.{0} Char -> String` + `Proj(String, 0, "")`
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let false_c = b.cnst(false_n, &[]);
        let type0 = b.type0();
        let u = b.name(&["u"]);
        let v = b.name(&["v"]);
        let lu = b.l_param(u);
        let lv = b.l_param(v);
        let sort_u = b.sort(lu);
        let sort_v = b.sort(lv);
        let su_plus1 = b.sort(b.l_succ(lu));
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let char_n = b.name(&["Char"]);
        let char_mk = b.name(&["Char", "mk"]);
        let char_rec = b.name(&["Char", "rec"]);
        let char_c = b.cnst(char_n, &[]);
        let char_mk_c = b.cnst(char_mk, &[]);
        let char_mot = b.pi(&[char_c], sort_u);
        let char_minor = b.app(b0, &[char_mk_c]);
        let char_rec_ty = b.pi(&[char_mot, char_minor, char_c], b.app(b2, &[b0]));
        let char_rhs = b.lam(&[char_mot, char_minor], b0);
        b.push_inductive_block(
            vec![InductiveInfo {
                name: char_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([char_n]),
                ctors: Box::new([char_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: char_mk,
                level_params: Box::new([]),
                ty: char_c,
                indep_ind: char_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: char_rec,
                level_params: Box::new([u]),
                ty: char_rec_ty,
                all: Box::new([char_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: char_mk,
                    nfields: 0,
                    rhs: char_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let list_n = b.name(&["List"]);
        let list_rec = b.name(&["List", "rec"]);
        let list_u = b.cnst(list_n, &[lu]);
        let list_u_b0 = b.app(list_u, &[b0]);
        let list_mot = b.pi(&[list_u_b0], sort_v);
        let list_rec_ty = b.pi(
            &[su_plus1, list_mot, b.app(list_u, &[b1])],
            b.app(b1, &[b0]),
        );
        b.push_inductive_block(
            vec![InductiveInfo {
                name: list_n,
                level_params: Box::new([u]),
                ty: b.pi(&[su_plus1], su_plus1),
                num_params: 1,
                num_indices: 0,
                all: Box::new([list_n]),
                ctors: Box::new([]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![RecursorInfo {
                name: list_rec,
                level_params: Box::new([v, u]),
                ty: list_rec_ty,
                all: Box::new([list_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 0,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );

        let str_n = b.name(&["String"]);
        let str_mk = b.name(&["String", "mk"]);
        let str_rec = b.name(&["String", "rec"]);
        let str_c = b.cnst(str_n, &[]);
        let str_mk_c = b.cnst(str_mk, &[]);
        let list0_char = b.app(b.cnst(list_n, &[LevelId::ZERO]), &[char_c]);
        let str_mot = b.pi(&[str_c], sort_u);
        let str_minor = b.pi(&[list0_char], b.app(b1, &[b.app(str_mk_c, &[b0])]));
        let str_rec_ty = b.pi(&[str_mot, str_minor, str_c], b.app(b2, &[b0]));
        let str_rhs = b.lam(&[str_mot, str_minor, list0_char], b.app(b1, &[b0]));
        b.push_inductive_block(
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
                ty: b.pi(&[list0_char], str_c),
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

        let boom = b.name(&["boom_empty_list"]);
        let lit_empty = b.0.borrow_mut().intern_str("");
        let proj0 = b.0.borrow_mut().intern_proj(str_n, 0, lit_empty);
        let proof = b.app(
            b.cnst(list_rec, &[LevelId::ZERO, LevelId::ZERO]),
            &[char_c, b.lam(&[list0_char], false_c), proj0],
        );
        b.push_decl(Decl::Theorem {
            name: boom,
            level_params: Box::new([]),
            ty: false_c,
            val: proof,
            all: Box::new([boom]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("INVALID_STRING"),
            "empty List with String.mk + LitStr must reject",
        );
    }

    // Trigger B: forged `def ByteArray.IsValidUTF8 (_ : ByteArray) : Prop := False` + `String.ofByteArray`
    {
        let b = Builder::new();
        let false_n = b.add_false();
        let false_c = b.cnst(false_n, &[]);
        let type0 = b.type0();
        let prop = b.prop();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);

        let ba_n = b.name(&["ByteArray"]);
        let ba_mk = b.name(&["ByteArray", "mk"]);
        let ba_rec = b.name(&["ByteArray", "rec"]);
        let ba_c = b.cnst(ba_n, &[]);
        let ba_mk_c = b.cnst(ba_mk, &[]);
        let ba_mot = b.pi(&[ba_c], sort_u);
        let ba_minor = b.app(b0, &[ba_mk_c]);
        let ba_rec_ty = b.pi(&[ba_mot, ba_minor, ba_c], b.app(b2, &[b0]));
        let ba_rhs = b.lam(&[ba_mot, ba_minor], b0);
        b.push_inductive_block(
            vec![InductiveInfo {
                name: ba_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([ba_n]),
                ctors: Box::new([ba_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ba_mk,
                level_params: Box::new([]),
                ty: ba_c,
                indep_ind: ba_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: ba_rec,
                level_params: Box::new([u]),
                ty: ba_rec_ty,
                all: Box::new([ba_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: ba_mk,
                    nfields: 0,
                    rhs: ba_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let valid_n = b.name(&["ByteArray", "IsValidUTF8"]);
        let valid_c = b.cnst(valid_n, &[]);
        b.push_decl(Decl::Definition {
            name: valid_n,
            level_params: Box::new([]),
            ty: b.pi(&[ba_c], prop),
            val: b.lam(&[ba_c], false_c),
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([valid_n]),
        });

        let str_n = b.name(&["String"]);
        let ctor_n = b.name(&["String", "ofByteArray"]);
        let rec_n = b.name(&["String", "rec"]);
        let str_c = b.cnst(str_n, &[]);
        let ctor_c = b.cnst(ctor_n, &[]);
        let valid_b0 = b.app(valid_c, &[b0]);
        let ctor_ty = b.pi(&[ba_c, valid_b0], str_c);
        let mot = b.pi(&[str_c], sort_u);
        let minor = b.pi(&[ba_c, valid_b0], b.app(b2, &[b.app(ctor_c, &[b1, b0])]));
        let rec_ty = b.pi(&[mot, minor, str_c], b.app(b2, &[b0]));
        let rhs = b.lam(&[mot, minor, ba_c, valid_b0], b.app(b2, &[b1, b0]));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: str_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([str_n]),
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
                indep_ind: str_n,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([str_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: ctor_n,
                    nfields: 2,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let boom = b.name(&["boom_utf8_false"]);
        let lit_empty = b.0.borrow_mut().intern_str("");
        let proj1 = b.0.borrow_mut().intern_proj(str_n, 1, lit_empty);
        b.push_decl(Decl::Theorem {
            name: boom,
            level_params: Box::new([]),
            ty: false_c,
            val: proj1,
            all: Box::new([boom]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("INVALID_STRING"),
            "forged def ByteArray.IsValidUTF8 := False with String.ofByteArray must reject",
        );
    }

    // Trigger C: forged `Char.ofNat : Nat -> Nat` with canonical `Nat`/`List`/`Char`/`String.mk`
    {
        let b = Builder::new();
        let type0 = b.type0();
        let u = b.name(&["u"]);
        let v = b.name(&["v"]);
        let lu = b.l_param(u);
        let lv = b.l_param(v);
        let sort_u = b.sort(lu);
        let sort_v = b.sort(lv);
        let su_plus1 = b.sort(b.l_succ(lu));
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);
        let b5 = b.bvar(5);
        let (nat_n, nat_zero, _, _) = b.add_nat();
        let nat_c = b.cnst(nat_n, &[]);
        let nat_zero_c = b.cnst(nat_zero, &[]);

        let char_n = b.name(&["Char"]);
        let char_mk = b.name(&["Char", "mk"]);
        let char_rec = b.name(&["Char", "rec"]);
        let char_c = b.cnst(char_n, &[]);
        let char_mk_c = b.cnst(char_mk, &[]);
        let char_mot = b.pi(&[char_c], sort_u);
        let char_minor = b.app(b0, &[char_mk_c]);
        let char_rec_ty = b.pi(&[char_mot, char_minor, char_c], b.app(b2, &[b0]));
        let char_rhs = b.lam(&[char_mot, char_minor], b0);
        b.push_inductive_block(
            vec![InductiveInfo {
                name: char_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([char_n]),
                ctors: Box::new([char_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: char_mk,
                level_params: Box::new([]),
                ty: char_c,
                indep_ind: char_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: char_rec,
                level_params: Box::new([u]),
                ty: char_rec_ty,
                all: Box::new([char_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: char_mk,
                    nfields: 0,
                    rhs: char_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let char_of_nat = b.name(&["Char", "ofNat"]);
        b.push_decl(Decl::Definition {
            name: char_of_nat,
            level_params: Box::new([]),
            ty: b.pi(&[nat_c], nat_c),
            val: b.lam(&[nat_c], nat_zero_c),
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([char_of_nat]),
        });

        let list_n = b.name(&["List"]);
        let list_nil = b.name(&["List", "nil"]);
        let list_cons = b.name(&["List", "cons"]);
        let list_rec = b.name(&["List", "rec"]);
        let list_u = b.cnst(list_n, &[lu]);
        let list_nil_u = b.cnst(list_nil, &[lu]);
        let list_cons_u = b.cnst(list_cons, &[lu]);
        let list_nil_ty = b.pi(&[su_plus1], b.app(list_u, &[b0]));
        let list_cons_ty = b.pi(&[su_plus1, b0, b.app(list_u, &[b1])], b.app(list_u, &[b2]));
        let list_mot = b.pi(&[b.app(list_u, &[b0])], sort_v);
        let m_nil = b.app(b0, &[b.app(list_nil_u, &[b1])]);
        let m_cons = b.pi(
            &[b2, b.app(list_u, &[b3]), b.app(b3, &[b0])],
            b.app(b4, &[b.app(list_cons_u, &[b5, b2, b1])]),
        );
        let list_rec_ty = b.pi(
            &[su_plus1, list_mot, m_nil, m_cons, b.app(list_u, &[b3])],
            b.app(b3, &[b0]),
        );
        let rhs_nil = b.lam(&[su_plus1, list_mot, m_nil, m_cons], b1);
        let rhs_cons = b.lam(
            &[su_plus1, list_mot, m_nil, m_cons, b3, b.app(list_u, &[b4])],
            b.app(
                b2,
                &[
                    b1,
                    b0,
                    b.app(b.cnst(list_rec, &[lv, lu]), &[b5, b4, b3, b2, b0]),
                ],
            ),
        );
        b.push_inductive_block(
            vec![InductiveInfo {
                name: list_n,
                level_params: Box::new([u]),
                ty: b.pi(&[su_plus1], su_plus1),
                num_params: 1,
                num_indices: 0,
                all: Box::new([list_n]),
                ctors: Box::new([list_nil, list_cons]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: list_nil,
                    level_params: Box::new([u]),
                    ty: list_nil_ty,
                    indep_ind: list_n,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: list_cons,
                    level_params: Box::new([u]),
                    ty: list_cons_ty,
                    indep_ind: list_n,
                    cidx: 1,
                    num_params: 1,
                    num_fields: 2,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: list_rec,
                level_params: Box::new([v, u]),
                ty: list_rec_ty,
                all: Box::new([list_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: list_nil,
                        nfields: 0,
                        rhs: rhs_nil,
                    },
                    RecursorRule {
                        ctor: list_cons,
                        nfields: 2,
                        rhs: rhs_cons,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        let str_n = b.name(&["String"]);
        let str_mk = b.name(&["String", "mk"]);
        let str_rec = b.name(&["String", "rec"]);
        let str_c = b.cnst(str_n, &[]);
        let str_mk_c = b.cnst(str_mk, &[]);
        let list0_char = b.app(b.cnst(list_n, &[LevelId::ZERO]), &[char_c]);
        let str_mot = b.pi(&[str_c], sort_u);
        let str_minor = b.pi(&[list0_char], b.app(b1, &[b.app(str_mk_c, &[b0])]));
        let str_rec_ty = b.pi(&[str_mot, str_minor, str_c], b.app(b2, &[b0]));
        let str_rhs = b.lam(&[str_mot, str_minor, list0_char], b.app(b1, &[b0]));
        b.push_inductive_block(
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
                ty: b.pi(&[list0_char], str_c),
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

        let lit_a = b.0.borrow_mut().intern_str("a");
        let use_lit = b.name(&["use_forged_char_of_nat"]);
        b.push_decl(Decl::Definition {
            name: use_lit,
            level_params: Box::new([]),
            ty: str_c,
            val: lit_a,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([use_lit]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("INVALID_STRING"),
            "forged Char.ofNat : Nat -> Nat with LitStr must reject",
        );
    }
}

#[test]
fn m4_issue266_forged_eq_bad_ctor_rejected_before_quot() {
    // Attack: register a type-correct inductive `Eq.{u} (α : Sort u) (a : α) : α → Prop`
    // whose constructor is `Eq.bad : (b : α) → Eq α a b` (making every two values equal!),
    // or a same-named `Eq.refl : (b : α) → Eq α a b` (1 extra field), followed by `Quot` + `Quot.lift`.
    for ctor_seg in ["bad", "refl"] {
        let b = Builder::new();
        let eq_n = b.name(&["Eq"]);
        let ctor_n = b.name(&["Eq", ctor_seg]);
        let rec_n = b.name(&["Eq", "rec"]);
        let u = b.name(&["u"]);
        let u1 = b.name(&["u_1"]);
        let lu = b.l_param(u);
        let lu1 = b.l_param(u1);
        let sort_u = b.sort(lu);
        let sort_u1 = b.sort(lu1);
        let prop = b.prop();
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let b2 = b.bvar(2);
        let b3 = b.bvar(3);
        let b4 = b.bvar(4);

        let eq_u = b.cnst(eq_n, &[lu]);
        let ctor_u = b.cnst(ctor_n, &[lu]);

        // `Eq.{u} : ∀ (α : Sort u) (a : #0) (b : #1), Prop`
        let eq_ty = b.pi(&[sort_u, b0, b1], prop);
        // Forged constructor: `∀ (α : Sort u) (a : #0) (b : #1), Eq.{u} #2 #1 #0` (num_params=2, num_fields=1)
        let ctor_ret = b.app(eq_u, &[b2, b1, b0]);
        let ctor_ty = b.pi(&[sort_u, b0, b1], ctor_ret);

        // Legitimate recursor matching the forged `Eq` (`k = false` since 1 field, `can_elim_to_type = true` since bare index `b`)
        let eq_in_mot = b.app(eq_u, &[b2, b1, b0]);
        let mot_ty = b.pi(&[b1, eq_in_mot], sort_u1);
        let ctor_in_minor = b.app(ctor_u, &[b3, b2, b0]);
        let minor_ret = b.app(b1, &[b0, ctor_in_minor]);
        let minor_ty = b.pi(&[b2], minor_ret);
        let eq_major = b.app(eq_u, &[b4, b3, b0]);
        let rec_ret = b.app(b3, &[b1, b0]);
        let rec_ty = b.pi(&[sort_u, b0, mot_ty, minor_ty, b3, eq_major], rec_ret);
        let rhs = b.lam(&[sort_u, b0, mot_ty, minor_ty, b3], b.app(b1, &[b0]));

        b.push_inductive_block(
            vec![InductiveInfo {
                name: eq_n,
                level_params: Box::new([u]),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: Box::new([eq_n]),
                ctors: Box::new([ctor_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ctor_n,
                level_params: Box::new([u]),
                ty: ctor_ty,
                indep_ind: eq_n,
                cidx: 0,
                num_params: 2,
                num_fields: 1,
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
                    ctor: ctor_n,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        b.add_quot_suite(eq_n);

        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("BAD_EQ"),
            &format!("forged Eq.{ctor_seg} : (b : α) -> Eq α a b must be rejected"),
        );
    }
}

#[test]
fn m4_issue266_oob_level_id_and_is_prop_sort_universe_check() {
    use fast_lean_kernel::types::{ExprHot, ExprTag};

    let make_arena = |kind: u8| -> GlobalArena {
        let mut arena = GlobalArena::new();
        let u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(u));
        let sort_u = arena.intern_sort(lu);
        let md_sort_u = arena.intern_mdata(sort_u);

        let dname = arena.intern_name_str(NameId::ANONYMOUS, "testDecl");
        let (lps, ty): (Box<[NameId]>, ExprId) = match kind {
            0 => {
                let oob_lvl = LevelId(999_999);
                let sort_oob = arena.push_forged_expr_hot(
                    ExprHot {
                        tag: ExprTag::Sort,
                        flags: 0,
                        loose_bvar_range: 0,
                        a: oob_lvl.0,
                        b: 0,
                        c: 0,
                    },
                    0,
                );
                (Box::new([]), sort_oob)
            }
            1 => {
                let oob_lvl = LevelId(999_999);
                let nested_oob_lvl = LevelId(arena.levels.len() as u32);
                arena.levels.push(LevelNode::Max(LevelId::ZERO, oob_lvl));
                arena.level_has_param.push(false);
                let sort_nested_oob = arena.push_forged_expr_hot(
                    ExprHot {
                        tag: ExprTag::Sort,
                        flags: 0,
                        loose_bvar_range: 0,
                        a: nested_oob_lvl.0,
                        b: 0,
                        c: 0,
                    },
                    0,
                );
                (Box::new([]), sort_nested_oob)
            }
            2 => (Box::new([]), sort_u),
            3 => (Box::new([]), md_sort_u),
            4 => (Box::new([u]), sort_u),
            _ => (Box::new([u]), md_sort_u),
        };
        arena.push_decl(Decl::Axiom {
            name: dname,
            level_params: lps,
            ty,
            is_unsafe: false,
        });
        arena.finalize_readonly();
        arena
    };

    assert_rejected_all_threads(
        &make_arena(0),
        CheckPolicy::StrictArena,
        Some("INVALID_LEVEL"),
        "OOB root LevelId must reject cleanly",
    );
    assert_rejected_all_threads(
        &make_arena(1),
        CheckPolicy::StrictArena,
        Some("INVALID_LEVEL"),
        "OOB child LevelId must reject cleanly",
    );
    assert_rejected_all_threads(
        &make_arena(2),
        CheckPolicy::StrictArena,
        Some("UNDECLARED_LEVEL_PARAM"),
        "undeclared Param(u) in Sort must reject",
    );
    assert_rejected_all_threads(
        &make_arena(3),
        CheckPolicy::StrictArena,
        Some("UNDECLARED_LEVEL_PARAM"),
        "undeclared Param(u) under MData must reject",
    );
    assert_accepted_all_threads(
        &make_arena(4),
        CheckPolicy::StrictArena,
        "declared Param(u) in Sort must accept",
    );
    assert_accepted_all_threads(
        &make_arena(5),
        CheckPolicy::StrictArena,
        "declared Param(u) under MData must accept",
    );
}

#[test]
fn m4_issue266_quot_20_layer_shared_max_zero_dag_accepted() {
    let b = Builder::new();
    // Build a 20-layer shared diamond DAG of `Max(0, 0)` where every layer has distinct left/right children
    // (`a_k != b_k`), so tree traversal takes 2^20 steps while DAG-dedup takes <= 42 steps!
    let mut left =
        b.0.borrow_mut()
            .intern_level(LevelNode::Max(LevelId::ZERO, LevelId::ZERO));
    let mut right =
        b.0.borrow_mut()
            .intern_level(LevelNode::IMax(LevelId::ZERO, LevelId::ZERO));
    for _ in 0..20 {
        let next_l = b.0.borrow_mut().intern_level(LevelNode::Max(left, right));
        let next_r = b.0.borrow_mut().intern_level(LevelNode::Max(right, left));
        left = next_l;
        right = next_r;
    }
    let sort_dag_zero = b.sort(left);

    // Construct `Eq` using `sort_dag_zero` as its result Prop and verify
    // full `check_arena` + `Quot` accept it without hitting the step cap.
    let eq_n = b.name(&["Eq"]);
    let refl_n = b.name(&["Eq", "refl"]);
    let rec_n = b.name(&["Eq", "rec"]);
    let u = b.name(&["u"]);
    let u1 = b.name(&["u_1"]);
    let lu = b.l_param(u);
    let lu1 = b.l_param(u1);
    let sort_u = b.sort(lu);
    let sort_u1 = b.sort(lu1);
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);

    let eq_u = b.cnst(eq_n, &[lu]);
    let refl_u = b.cnst(refl_n, &[lu]);
    let eq_ty = b.pi(&[sort_u, b0, b1], sort_dag_zero);
    let refl_ty = b.pi(&[sort_u, b0], b.app(eq_u, &[b1, b0, b0]));
    let mot_ty = b.pi(&[b1, b.app(eq_u, &[b2, b1, b0])], sort_u1);
    let minor_ty = b.app(b0, &[b1, b.app(refl_u, &[b2, b1])]);
    let eq_major = b.app(eq_u, &[b4, b3, b0]);
    let rec_ty = b.pi(
        &[sort_u, b0, mot_ty, minor_ty, b3, eq_major],
        b.app(b3, &[b1, b0]),
    );
    let rhs = b.lam(&[sort_u, b0, mot_ty, minor_ty], b0);

    let eq_info = InductiveInfo {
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
    };
    b.push_inductive_block(
        vec![eq_info],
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

    // Also build `Quot` with `r : α → α → Sort(dag_zero)`!
    let q_n = b.name(&["Quot"]);
    let rel_dag = b.pi(&[b0, b1], sort_dag_zero);
    let quot_ty = b.pi(&[sort_u, rel_dag], sort_u);
    b.push_decl(Decl::Quot {
        name: q_n,
        level_params: Box::new([u]),
        ty: quot_ty,
        kind: QuotKind::Type,
    });

    let arena = b.finish();
    assert_accepted_all_threads(
        &arena,
        CheckPolicy::StrictArena,
        "20-layer shared Max(0,0) DAG in Eq + Quot must be accepted across all thread counts",
    );
}

#[test]
fn m4_issue266_max_same_child_and_olean_unsafe_recursor_eq_shadowing_rejected() {
    // 1. `Max(u, u)` / `IMax(u, u)` with undeclared `u` and `Max(OOB, OOB)` must NOT skip both children!
    let make_level_arena = |kind: u8| -> GlobalArena {
        let mut arena = GlobalArena::new();
        let u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = arena.intern_level(LevelNode::Param(u));
        let oob = LevelId(999_999);
        let max_uu = LevelId(arena.levels.len() as u32);
        arena.levels.push(LevelNode::Max(lu, lu));
        arena.level_has_param.push(true);
        let imax_uu = LevelId(arena.levels.len() as u32);
        arena.levels.push(LevelNode::IMax(lu, lu));
        arena.level_has_param.push(true);
        let max_oob = LevelId(arena.levels.len() as u32);
        arena.levels.push(LevelNode::Max(oob, oob));
        arena.level_has_param.push(false);
        let ty = match kind {
            0 => arena.intern_sort(max_uu),
            1 => arena.intern_sort(imax_uu),
            _ => arena.intern_sort(max_oob),
        };
        let dname = arena.intern_name_str(NameId::ANONYMOUS, "badLevel");
        arena.push_decl(Decl::Axiom {
            name: dname,
            level_params: Box::new([]),
            ty,
            is_unsafe: false,
        });
        arena.finalize_readonly();
        arena
    };
    assert_rejected_all_threads(
        &make_level_arena(0),
        CheckPolicy::StrictArena,
        Some("UNDECLARED_LEVEL_PARAM"),
        "Max(u, u) with undeclared u must reject",
    );
    assert_rejected_all_threads(
        &make_level_arena(1),
        CheckPolicy::StrictArena,
        Some("UNDECLARED_LEVEL_PARAM"),
        "IMax(u, u) with undeclared u must reject",
    );
    assert_rejected_all_threads(
        &make_level_arena(2),
        CheckPolicy::StrictArena,
        Some("INVALID_LEVEL"),
        "Max(OOB, OOB) must reject cleanly",
    );

    // 2. `OleanLibrary` unsafe-recursor `Eq` block shadowing:
    //    Block 1: `Eq` (is_unsafe: false) + authentic `Eq.refl` (is_unsafe: false) + UNSAFE `Eq.rec` (skipped!)
    //    Block 2: `Eq` (is_unsafe: false) + FORGED `Eq.refl : ∀ α a b, Eq α a b` (safe) + safe `Eq.rec`
    //    `Quot` must NOT let Block 1's skipped authentic `Eq.refl` vouch for Block 2's forged `Eq`!
    let b = Builder::new();
    let eq_n = b.name(&["Eq"]);
    let refl_n = b.name(&["Eq", "refl"]);
    let rec_n = b.name(&["Eq", "rec"]);
    let u = b.name(&["u"]);
    let u1 = b.name(&["u_1"]);
    let lu = b.l_param(u);
    let lu1 = b.l_param(u1);
    let sort_u = b.sort(lu);
    let sort_u1 = b.sort(lu1);
    let prop = b.prop();
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);
    let eq_u = b.cnst(eq_n, &[lu]);
    let refl_u = b.cnst(refl_n, &[lu]);
    let eq_ty = b.pi(&[sort_u, b0, b1], prop);
    let authentic_refl_ty = b.pi(&[sort_u, b0], b.app(eq_u, &[b1, b0, b0]));
    let forged_refl_ty = b.pi(&[sort_u, b0, b1], b.app(eq_u, &[b2, b1, b0]));
    let mot_ty = b.pi(&[b1, b.app(eq_u, &[b2, b1, b0])], sort_u1);
    let minor_auth = b.app(b0, &[b1, b.app(refl_u, &[b2, b1])]);
    let minor_forged = b.pi(&[b2], b.app(b1, &[b0, b.app(refl_u, &[b3, b2, b0])]));
    let eq_major = b.app(eq_u, &[b4, b3, b0]);
    let rec_auth_ty = b.pi(
        &[sort_u, b0, mot_ty, minor_auth, b3, eq_major],
        b.app(b3, &[b1, b0]),
    );
    let rec_forged_ty = b.pi(
        &[sort_u, b0, mot_ty, minor_forged, b3, eq_major],
        b.app(b3, &[b1, b0]),
    );
    let rhs_auth = b.lam(&[sort_u, b0, mot_ty, minor_auth], b0);
    let rhs_forged = b.lam(&[sort_u, b0, mot_ty, minor_forged, b3], b.app(b1, &[b0]));

    let eq_ind = InductiveInfo {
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
    };
    // Block 1: skipped because Recursor is unsafe
    b.push_inductive_block(
        vec![eq_ind.clone()],
        vec![ConstructorInfo {
            name: refl_n,
            level_params: Box::new([u]),
            ty: authentic_refl_ty,
            indep_ind: eq_n,
            cidx: 0,
            num_params: 2,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: rec_n,
            level_params: Box::new([u1, u]),
            ty: rec_auth_ty,
            all: Box::new([eq_n]),
            num_params: 2,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: refl_n,
                nfields: 0,
                rhs: rhs_auth,
            }]),
            k: true,
            is_unsafe: true,
        }],
    );
    // Block 2: safe block with forged `Eq.refl`
    b.push_inductive_block(
        vec![eq_ind],
        vec![ConstructorInfo {
            name: refl_n,
            level_params: Box::new([u]),
            ty: forged_refl_ty,
            indep_ind: eq_n,
            cidx: 0,
            num_params: 2,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: rec_n,
            level_params: Box::new([u1, u]),
            ty: rec_forged_ty,
            all: Box::new([eq_n]),
            num_params: 2,
            num_indices: 1,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: refl_n,
                nfields: 1,
                rhs: rhs_forged,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );
    b.add_quot_suite(eq_n);
    let arena_shadow = b.finish();
    assert_rejected_all_threads(
        &arena_shadow,
        CheckPolicy::OleanLibrary,
        Some("DUP_DECL"),
        "unsafe-recursor Eq block + forged Eq block must be rejected under OleanLibrary",
    );
}

#[test]
fn m4_issue249_forged_nat_add_proves_false_and_requires_verify_builtins() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    // Build a 100% axiom-free environment where `def Nat.add (_ _ : Nat) : Nat := Nat.zero`
    // exploits native `Nat.add` literal reduction (`Nat.add 1 1 ≡ 2`) vs delta unfolding on a
    // free variable (`∀ x, Nat.add x 1 ≡ 0`) to prove `theorem evil : False`!
    let b = Builder::new();
    let false_n = b.add_false();
    let (true_n, true_intro_n) = b.add_true();
    let (eq_n, eq_refl_n, eq_rec_n) = b.add_eq();
    let (nat_n, nat_zero_n, _nat_succ_n, nat_rec_n) = b.add_nat();

    let prop = b.prop();
    let l1 = b.l_succ(LevelId::ZERO);
    let fc = b.cnst(false_n, &[]);
    let tc = b.cnst(true_n, &[]);
    let ti = b.cnst(true_intro_n, &[]);
    let nc = b.cnst(nat_n, &[]);
    let zc = b.cnst(nat_zero_n, &[]);
    let nat_rec_1 = b.cnst(nat_rec_n, &[l1]);
    let eq_1 = b.cnst(eq_n, &[l1]);
    let refl_1 = b.cnst(eq_refl_n, &[l1]);
    let eq_rec_0_1 = b.cnst(eq_rec_n, &[LevelId::ZERO, l1]);
    let b0 = b.bvar(0);
    let lit0 = b.nat_u64(0);
    let lit1 = b.nat_u64(1);
    let lit2 = b.nat_u64(2);

    // Malicious `def Nat.add (_ _ : Nat) : Nat := Nat.zero`
    let add_n = b.name(&["Nat", "add"]);
    let add_ty = b.pi(&[nc, nc], nc);
    let add_val = b.lam(&[nc, nc], zc);
    b.push_decl(Decl::Definition {
        name: add_n,
        level_params: Box::new([]),
        ty: add_ty,
        val: add_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([add_n]),
    });
    let add_c = b.cnst(add_n, &[]);

    // `def isZero (n : Nat) : Prop := Nat.rec.{1} (fun _ => Prop) True (fun _ _ => False) n`
    let is_zero_n = b.name(&["isZero"]);
    let is_zero_ty = b.pi(&[nc], prop);
    let mot_prop = b.lam(&[nc], prop);
    let succ_branch = b.lam(&[nc, prop], fc);
    let is_zero_val = b.lam(&[nc], b.app(nat_rec_1, &[mot_prop, tc, succ_branch, b0]));
    b.push_decl(Decl::Definition {
        name: is_zero_n,
        level_params: Box::new([]),
        ty: is_zero_ty,
        val: is_zero_val,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([is_zero_n]),
    });
    let is_zero_c = b.cnst(is_zero_n, &[]);

    // `theorem zero_eq_add_one : ∀ (x : Nat), Eq Nat 0 (Nat.add x 1) := fun x => Eq.refl Nat 0`
    let lem_n = b.name(&["zero_eq_add_one"]);
    let add_x_1 = b.app(add_c, &[b0, lit1]);
    let lem_ty = b.pi(&[nc], b.app(eq_1, &[nc, lit0, add_x_1]));
    let lem_val = b.lam(&[nc], b.app(refl_1, &[nc, lit0]));
    b.push_decl(Decl::Theorem {
        name: lem_n,
        level_params: Box::new([]),
        ty: lem_ty,
        val: lem_val,
        all: Box::new([lem_n]),
    });
    let lem_c = b.cnst(lem_n, &[]);

    // `theorem evil : False := Eq.rec.{0, 1} Nat 0 (fun n _ => isZero n) True.intro 2 (zero_eq_add_one 1)`
    let evil_n = b.name(&["evil"]);
    let eq_0_b0 = b.app(eq_1, &[nc, lit0, b0]);
    let is_zero_b1 = b.app(is_zero_c, &[b.bvar(1)]);
    let eq_mot = b.lam(&[nc, eq_0_b0], is_zero_b1);
    let h_0_eq_2 = b.app(lem_c, &[lit1]);
    let evil_val = b.app(eq_rec_0_1, &[nc, lit0, eq_mot, ti, lit2, h_0_eq_2]);
    b.push_decl(Decl::Theorem {
        name: evil_n,
        level_params: Box::new([]),
        ty: fc,
        val: evil_val,
        all: Box::new([evil_n]),
    });

    let arena = b.finish();
    // Since #423 (always-on primitive certification), forged `def Nat.add _ _ := 0` disables its
    // native shortcut by default so `evil : False` is REJECTED even without `--verify-builtins`!
    let unpinned_outcome = check_arena(&arena);
    assert!(
        matches!(unpinned_outcome, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
        "default mode must reject forged Nat.add -> False with TYPE_MISMATCH, got {unpinned_outcome:?}"
    );

    // Direct `verify_builtins` MUST reject this poisoned `Nat.add` environment!
    let pin_err = fast_lean_kernel::builtins_pin::verify_builtins(&arena)
        .expect_err("forged def Nat.add _ _ := 0 must fail verify_builtins");
    assert_eq!(pin_err.code, "BUILTIN_PIN_VIOLATION", "err={pin_err:?}");

    // End-to-end CLI check 1: full NDJSON serialization of `def Nat.add _ _ := Nat.zero`:
    // (a) With `evil : False`: rejected in BOTH default mode (exit 1, TYPE_MISMATCH) and `--verify-builtins` (exit 1).
    // (b) Benign prefix without `evil` (`zero_eq_add_one` holds by delta unfolding of custom `Nat.add`):
    //     ACCEPTED in default mode (exit 0, 0 false reject / 0 decline), REJECTED with `BUILTIN_PIN_VIOLATION` under `--verify-builtins`!
    let benign_nat_add_ndjson = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"False\"}}\n",
        "{\"in\":2,\"str\":{\"pre\":1,\"str\":\"rec\"}}\n",
        "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"True\"}}\n",
        "{\"in\":4,\"str\":{\"pre\":3,\"str\":\"intro\"}}\n",
        "{\"in\":5,\"str\":{\"pre\":3,\"str\":\"rec\"}}\n",
        "{\"in\":6,\"str\":{\"pre\":0,\"str\":\"Eq\"}}\n",
        "{\"in\":7,\"str\":{\"pre\":6,\"str\":\"refl\"}}\n",
        "{\"in\":8,\"str\":{\"pre\":6,\"str\":\"rec\"}}\n",
        "{\"in\":9,\"str\":{\"pre\":0,\"str\":\"Nat\"}}\n",
        "{\"in\":10,\"str\":{\"pre\":9,\"str\":\"zero\"}}\n",
        "{\"in\":11,\"str\":{\"pre\":9,\"str\":\"succ\"}}\n",
        "{\"in\":12,\"str\":{\"pre\":9,\"str\":\"rec\"}}\n",
        "{\"in\":13,\"str\":{\"pre\":9,\"str\":\"add\"}}\n",
        "{\"in\":14,\"str\":{\"pre\":0,\"str\":\"isZero\"}}\n",
        "{\"in\":15,\"str\":{\"pre\":0,\"str\":\"zero_eq_add_one\"}}\n",
        "{\"in\":16,\"str\":{\"pre\":0,\"str\":\"evil\"}}\n",
        "{\"in\":17,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
        "{\"in\":18,\"str\":{\"pre\":0,\"str\":\"u_1\"}}\n",
        "{\"il\":1,\"succ\":0}\n",
        "{\"il\":2,\"param\":17}\n",
        "{\"il\":3,\"param\":18}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"ie\":1,\"sort\":1}\n",
        "{\"ie\":2,\"sort\":2}\n",
        "{\"ie\":3,\"sort\":3}\n",
        "{\"ie\":4,\"bvar\":0}\n",
        "{\"ie\":5,\"bvar\":1}\n",
        "{\"ie\":6,\"bvar\":2}\n",
        "{\"ie\":7,\"bvar\":3}\n",
        "{\"ie\":8,\"bvar\":4}\n",
        // False
        "{\"ie\":9,\"const\":{\"name\":1,\"us\":[]}}\n",
        "{\"ie\":10,\"forallE\":{\"name\":0,\"type\":9,\"body\":2,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":11,\"app\":{\"fn\":5,\"arg\":4}}\n",
        "{\"ie\":12,\"forallE\":{\"name\":0,\"type\":9,\"body\":11,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":13,\"forallE\":{\"name\":0,\"type\":10,\"body\":12,\"binderInfo\":\"default\"}}\n",
        "{\"inductive\":{\"types\":[{\"name\":1,\"levelParams\":[],\"type\":0,\"numParams\":0,\"numIndices\":0,\"all\":[1],\"ctors\":[],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[],\"recs\":[{\"name\":2,\"levelParams\":[17],\"type\":13,\"all\":[1],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":0,\"rules\":[],\"k\":false,\"isUnsafe\":false}]}}\n",
        // True
        "{\"ie\":14,\"const\":{\"name\":3,\"us\":[]}}\n",
        "{\"ie\":15,\"const\":{\"name\":4,\"us\":[]}}\n",
        "{\"ie\":16,\"forallE\":{\"name\":0,\"type\":14,\"body\":2,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":17,\"app\":{\"fn\":4,\"arg\":15}}\n",
        "{\"ie\":18,\"app\":{\"fn\":6,\"arg\":4}}\n",
        "{\"ie\":19,\"forallE\":{\"name\":0,\"type\":14,\"body\":18,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":20,\"forallE\":{\"name\":0,\"type\":17,\"body\":19,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":21,\"forallE\":{\"name\":0,\"type\":16,\"body\":20,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":22,\"lam\":{\"name\":0,\"type\":17,\"body\":4,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":23,\"lam\":{\"name\":0,\"type\":16,\"body\":22,\"binderInfo\":\"default\"}}\n",
        "{\"inductive\":{\"types\":[{\"name\":3,\"levelParams\":[],\"type\":0,\"numParams\":0,\"numIndices\":0,\"all\":[3],\"ctors\":[4],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[{\"name\":4,\"levelParams\":[],\"type\":14,\"induct\":3,\"cidx\":0,\"numParams\":0,\"numFields\":0,\"isUnsafe\":false}],\"recs\":[{\"name\":5,\"levelParams\":[17],\"type\":21,\"all\":[3],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":1,\"rules\":[{\"ctor\":4,\"nfields\":0,\"rhs\":23}],\"k\":true,\"isUnsafe\":false}]}}\n",
        // Eq
        "{\"ie\":24,\"const\":{\"name\":6,\"us\":[2]}}\n",
        "{\"ie\":25,\"const\":{\"name\":7,\"us\":[2]}}\n",
        "{\"ie\":26,\"forallE\":{\"name\":0,\"type\":5,\"body\":0,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":27,\"forallE\":{\"name\":0,\"type\":4,\"body\":26,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":28,\"forallE\":{\"name\":0,\"type\":2,\"body\":27,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":29,\"app\":{\"fn\":24,\"arg\":5}}\n",
        "{\"ie\":30,\"app\":{\"fn\":29,\"arg\":4}}\n",
        "{\"ie\":31,\"app\":{\"fn\":30,\"arg\":4}}\n",
        "{\"ie\":32,\"forallE\":{\"name\":0,\"type\":4,\"body\":31,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":33,\"forallE\":{\"name\":0,\"type\":2,\"body\":32,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":34,\"app\":{\"fn\":24,\"arg\":6}}\n",
        "{\"ie\":35,\"app\":{\"fn\":34,\"arg\":5}}\n",
        "{\"ie\":36,\"app\":{\"fn\":35,\"arg\":4}}\n",
        "{\"ie\":37,\"forallE\":{\"name\":0,\"type\":36,\"body\":3,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":38,\"forallE\":{\"name\":0,\"type\":5,\"body\":37,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":39,\"app\":{\"fn\":25,\"arg\":6}}\n",
        "{\"ie\":40,\"app\":{\"fn\":39,\"arg\":5}}\n",
        "{\"ie\":41,\"app\":{\"fn\":4,\"arg\":5}}\n",
        "{\"ie\":42,\"app\":{\"fn\":41,\"arg\":40}}\n",
        "{\"ie\":43,\"app\":{\"fn\":24,\"arg\":8}}\n",
        "{\"ie\":44,\"app\":{\"fn\":43,\"arg\":7}}\n",
        "{\"ie\":45,\"app\":{\"fn\":44,\"arg\":4}}\n",
        "{\"ie\":46,\"app\":{\"fn\":7,\"arg\":5}}\n",
        "{\"ie\":47,\"app\":{\"fn\":46,\"arg\":4}}\n",
        "{\"ie\":48,\"forallE\":{\"name\":0,\"type\":45,\"body\":47,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":49,\"forallE\":{\"name\":0,\"type\":7,\"body\":48,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":50,\"forallE\":{\"name\":0,\"type\":42,\"body\":49,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":51,\"forallE\":{\"name\":0,\"type\":38,\"body\":50,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":52,\"forallE\":{\"name\":0,\"type\":4,\"body\":51,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":53,\"forallE\":{\"name\":0,\"type\":2,\"body\":52,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":54,\"lam\":{\"name\":0,\"type\":42,\"body\":4,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":55,\"lam\":{\"name\":0,\"type\":38,\"body\":54,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":56,\"lam\":{\"name\":0,\"type\":4,\"body\":55,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":57,\"lam\":{\"name\":0,\"type\":2,\"body\":56,\"binderInfo\":\"default\"}}\n",
        "{\"inductive\":{\"types\":[{\"name\":6,\"levelParams\":[17],\"type\":28,\"numParams\":2,\"numIndices\":1,\"all\":[6],\"ctors\":[7],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[{\"name\":7,\"levelParams\":[17],\"type\":33,\"induct\":6,\"cidx\":0,\"numParams\":2,\"numFields\":0,\"isUnsafe\":false}],\"recs\":[{\"name\":8,\"levelParams\":[18,17],\"type\":53,\"all\":[6],\"numParams\":2,\"numIndices\":1,\"numMotives\":1,\"numMinors\":1,\"rules\":[{\"ctor\":7,\"nfields\":0,\"rhs\":57}],\"k\":true,\"isUnsafe\":false}]}}\n",
        // Nat
        "{\"ie\":58,\"const\":{\"name\":9,\"us\":[]}}\n",
        "{\"ie\":59,\"const\":{\"name\":10,\"us\":[]}}\n",
        "{\"ie\":60,\"const\":{\"name\":11,\"us\":[]}}\n",
        "{\"ie\":61,\"const\":{\"name\":12,\"us\":[2]}}\n",
        "{\"ie\":62,\"forallE\":{\"name\":0,\"type\":58,\"body\":58,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":63,\"forallE\":{\"name\":0,\"type\":58,\"body\":2,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":64,\"app\":{\"fn\":4,\"arg\":59}}\n",
        "{\"ie\":65,\"app\":{\"fn\":6,\"arg\":4}}\n",
        "{\"ie\":66,\"app\":{\"fn\":60,\"arg\":5}}\n",
        "{\"ie\":67,\"app\":{\"fn\":7,\"arg\":66}}\n",
        "{\"ie\":68,\"forallE\":{\"name\":0,\"type\":65,\"body\":67,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":69,\"forallE\":{\"name\":0,\"type\":58,\"body\":68,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":70,\"app\":{\"fn\":7,\"arg\":4}}\n",
        "{\"ie\":71,\"forallE\":{\"name\":0,\"type\":58,\"body\":70,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":72,\"forallE\":{\"name\":0,\"type\":69,\"body\":71,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":73,\"forallE\":{\"name\":0,\"type\":64,\"body\":72,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":74,\"forallE\":{\"name\":0,\"type\":63,\"body\":73,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":75,\"lam\":{\"name\":0,\"type\":69,\"body\":5,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":76,\"lam\":{\"name\":0,\"type\":64,\"body\":75,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":77,\"lam\":{\"name\":0,\"type\":63,\"body\":76,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":78,\"app\":{\"fn\":61,\"arg\":7}}\n",
        "{\"ie\":79,\"app\":{\"fn\":78,\"arg\":6}}\n",
        "{\"ie\":80,\"app\":{\"fn\":79,\"arg\":5}}\n",
        "{\"ie\":81,\"app\":{\"fn\":80,\"arg\":4}}\n",
        "{\"ie\":82,\"app\":{\"fn\":5,\"arg\":4}}\n",
        "{\"ie\":83,\"app\":{\"fn\":82,\"arg\":81}}\n",
        "{\"ie\":84,\"lam\":{\"name\":0,\"type\":58,\"body\":83,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":85,\"lam\":{\"name\":0,\"type\":69,\"body\":84,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":86,\"lam\":{\"name\":0,\"type\":64,\"body\":85,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":87,\"lam\":{\"name\":0,\"type\":63,\"body\":86,\"binderInfo\":\"default\"}}\n",
        "{\"inductive\":{\"types\":[{\"name\":9,\"levelParams\":[],\"type\":1,\"numParams\":0,\"numIndices\":0,\"all\":[9],\"ctors\":[10,11],\"numNested\":0,\"isRec\":true,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[{\"name\":10,\"levelParams\":[],\"type\":58,\"induct\":9,\"cidx\":0,\"numParams\":0,\"numFields\":0,\"isUnsafe\":false},{\"name\":11,\"levelParams\":[],\"type\":62,\"induct\":9,\"cidx\":1,\"numParams\":0,\"numFields\":1,\"isUnsafe\":false}],\"recs\":[{\"name\":12,\"levelParams\":[17],\"type\":74,\"all\":[9],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":2,\"rules\":[{\"ctor\":10,\"nfields\":0,\"rhs\":77},{\"ctor\":11,\"nfields\":1,\"rhs\":87}],\"k\":false,\"isUnsafe\":false}]}}\n",
        // Malicious `def Nat.add (_ _ : Nat) : Nat := Nat.zero`
        "{\"ie\":88,\"forallE\":{\"name\":0,\"type\":58,\"body\":62,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":89,\"lam\":{\"name\":0,\"type\":58,\"body\":59,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":90,\"lam\":{\"name\":0,\"type\":58,\"body\":89,\"binderInfo\":\"default\"}}\n",
        "{\"def\":{\"name\":13,\"levelParams\":[],\"type\":88,\"value\":90,\"hints\":{\"regular\":1},\"safety\":\"safe\",\"all\":[13]}}\n",
        // `isZero`
        "{\"ie\":91,\"const\":{\"name\":12,\"us\":[1]}}\n",
        "{\"ie\":92,\"forallE\":{\"name\":0,\"type\":58,\"body\":0,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":93,\"lam\":{\"name\":0,\"type\":58,\"body\":0,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":94,\"lam\":{\"name\":0,\"type\":0,\"body\":9,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":95,\"lam\":{\"name\":0,\"type\":58,\"body\":94,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":96,\"app\":{\"fn\":91,\"arg\":93}}\n",
        "{\"ie\":97,\"app\":{\"fn\":96,\"arg\":14}}\n",
        "{\"ie\":98,\"app\":{\"fn\":97,\"arg\":95}}\n",
        "{\"ie\":99,\"app\":{\"fn\":98,\"arg\":4}}\n",
        "{\"ie\":100,\"lam\":{\"name\":0,\"type\":58,\"body\":99,\"binderInfo\":\"default\"}}\n",
        "{\"def\":{\"name\":14,\"levelParams\":[],\"type\":92,\"value\":100,\"hints\":{\"regular\":2},\"safety\":\"safe\",\"all\":[14]}}\n",
        // `zero_eq_add_one`
        "{\"ie\":101,\"const\":{\"name\":6,\"us\":[1]}}\n",
        "{\"ie\":102,\"const\":{\"name\":7,\"us\":[1]}}\n",
        "{\"ie\":103,\"const\":{\"name\":13,\"us\":[]}}\n",
        "{\"ie\":104,\"natVal\":\"0\"}\n",
        "{\"ie\":105,\"natVal\":\"1\"}\n",
        "{\"ie\":106,\"natVal\":\"2\"}\n",
        "{\"ie\":107,\"app\":{\"fn\":103,\"arg\":4}}\n",
        "{\"ie\":108,\"app\":{\"fn\":107,\"arg\":105}}\n",
        "{\"ie\":109,\"app\":{\"fn\":101,\"arg\":58}}\n",
        "{\"ie\":110,\"app\":{\"fn\":109,\"arg\":104}}\n",
        "{\"ie\":111,\"app\":{\"fn\":110,\"arg\":108}}\n",
        "{\"ie\":112,\"forallE\":{\"name\":0,\"type\":58,\"body\":111,\"binderInfo\":\"default\"}}\n",
        "{\"ie\":113,\"app\":{\"fn\":102,\"arg\":58}}\n",
        "{\"ie\":114,\"app\":{\"fn\":113,\"arg\":104}}\n",
        "{\"ie\":115,\"lam\":{\"name\":0,\"type\":58,\"body\":114,\"binderInfo\":\"default\"}}\n",
        "{\"thm\":{\"name\":15,\"levelParams\":[],\"type\":112,\"value\":115,\"all\":[15]}}\n",
    );
    let forged_nat_add_false_ndjson = format!(
        "{benign_nat_add_ndjson}{}",
        concat!(
            // `evil : False`
            "{\"ie\":116,\"const\":{\"name\":8,\"us\":[0,1]}}\n",
            "{\"ie\":117,\"const\":{\"name\":14,\"us\":[]}}\n",
            "{\"ie\":118,\"const\":{\"name\":15,\"us\":[]}}\n",
            "{\"ie\":119,\"app\":{\"fn\":110,\"arg\":4}}\n",
            "{\"ie\":120,\"app\":{\"fn\":117,\"arg\":5}}\n",
            "{\"ie\":121,\"lam\":{\"name\":0,\"type\":119,\"body\":120,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":122,\"lam\":{\"name\":0,\"type\":58,\"body\":121,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":123,\"app\":{\"fn\":118,\"arg\":105}}\n",
            "{\"ie\":124,\"app\":{\"fn\":116,\"arg\":58}}\n",
            "{\"ie\":125,\"app\":{\"fn\":124,\"arg\":104}}\n",
            "{\"ie\":126,\"app\":{\"fn\":125,\"arg\":122}}\n",
            "{\"ie\":127,\"app\":{\"fn\":126,\"arg\":15}}\n",
            "{\"ie\":128,\"app\":{\"fn\":127,\"arg\":106}}\n",
            "{\"ie\":129,\"app\":{\"fn\":128,\"arg\":123}}\n",
            "{\"thm\":{\"name\":16,\"levelParams\":[],\"type\":9,\"value\":129,\"all\":[16]}}\n",
        )
    );

    let bin = env!("CARGO_BIN_EXE_fast-lean-kernel");
    let run_stdin = |args: &[&str], input: &[u8]| {
        let mut child = Command::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn fast-lean-kernel");
        child.stdin.take().unwrap().write_all(input).unwrap();
        child.wait_with_output().expect("wait fast-lean-kernel")
    };

    // (a) Default mode MUST reject `evil : False` (exit 1, TYPE_MISMATCH).
    let unpinned_cli = run_stdin(&["--strict-arena"], forged_nat_add_false_ndjson.as_bytes());
    assert_eq!(
        unpinned_cli.status.code(),
        Some(1),
        "default mode must reject forged Nat.add -> False, stderr={}",
        String::from_utf8_lossy(&unpinned_cli.stderr)
    );
    assert!(
        String::from_utf8_lossy(&unpinned_cli.stderr).contains("TYPE_MISMATCH"),
        "expected TYPE_MISMATCH on evil : False, got stderr={}",
        String::from_utf8_lossy(&unpinned_cli.stderr)
    );

    // (b) Default mode MUST accept the benign theorem over custom `Nat.add` (0 false reject, 0 decline).
    let benign_default_cli = run_stdin(&["--strict-arena"], benign_nat_add_ndjson.as_bytes());
    assert_eq!(
        benign_default_cli.status.code(),
        Some(0),
        "default mode must accept benign theorem over custom Nat.add, stderr={}",
        String::from_utf8_lossy(&benign_default_cli.stderr)
    );

    // (c) With `--verify-builtins`, the benign forged `Nat.add` MUST be rejected with exit 1 (`BUILTIN_PIN_VIOLATION`).
    let pinned_cli = run_stdin(
        &["--strict-arena", "--verify-builtins"],
        benign_nat_add_ndjson.as_bytes(),
    );
    assert_eq!(
        pinned_cli.status.code(),
        Some(1),
        "forged Nat.add under --verify-builtins must exit 1, stderr={}",
        String::from_utf8_lossy(&pinned_cli.stderr)
    );
    assert!(
        String::from_utf8_lossy(&pinned_cli.stderr).contains("BUILTIN_PIN_VIOLATION"),
        "expected BUILTIN_PIN_VIOLATION, got stderr={}",
        String::from_utf8_lossy(&pinned_cli.stderr)
    );

    // End-to-end CLI check 2: `axiom Nat : Prop` via NDJSON + `--verify-builtins` MUST return exit 1 (Rejected).
    let axiom_nat_prop_ndjson = concat!(
        "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
        "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"Nat\"}}\n",
        "{\"ie\":0,\"sort\":0}\n",
        "{\"axiom\":{\"name\":1,\"levelParams\":[],\"type\":0,\"isUnsafe\":false}}\n",
    );
    let out = run_stdin(&["--verify-builtins"], axiom_nat_prop_ndjson.as_bytes());
    assert_eq!(
        out.status.code(),
        Some(1),
        "axiom Nat : Prop under --verify-builtins must exit 1 (Rejected), stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("BUILTIN_PIN_VIOLATION"),
        "expected BUILTIN_PIN_VIOLATION, got stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    // End-to-end CLI check 3: NDJSON duplicate `meta` key MUST exit 1 (Rejected).
    let dup_meta_ndjson =
        b"{\"meta\":{\"lean\":{\"version\":\"4.35.0\",\"version\":\"4.36.0\"}}}\n";
    let dup_out = run_stdin(&[], dup_meta_ndjson);
    assert_eq!(
        dup_out.status.code(),
        Some(1),
        "duplicate key in meta.lean must exit 1, stderr={}",
        String::from_utf8_lossy(&dup_out.stderr)
    );
}

#[test]
fn m4_issue249_builtins_pin_rejects_forged_primitives_matrix_and_accepts_canonical() {
    use fast_lean_kernel::builtins_pin::verify_builtins;

    let assert_pin_err = |arena: &GlobalArena, label: &str| {
        let err = verify_builtins(arena)
            .expect_err(&format!("expected BUILTIN_PIN_VIOLATION for: {label}"));
        assert_eq!(
            err.code, "BUILTIN_PIN_VIOLATION",
            "case={label}, err={err:?}"
        );
    };

    // 1. Canonical `Nat` + authentic Peano `Nat.add` + `Bool` + `Eq` + `Quot` + `outParam` -> ACCEPTED!
    {
        let b = Builder::new();
        let (eq_n, _, _) = b.add_eq();
        b.add_quot_suite(eq_n);
        let (_bool_n, _bf, _bt, _brec) = b.add_bool();
        let (nat_n, _zero_n, succ_n, nat_rec_n) = b.add_nat();

        let l1 = b.l_succ(LevelId::ZERO);
        let nc = b.cnst(nat_n, &[]);
        let sc = b.cnst(succ_n, &[]);
        let rec1 = b.cnst(nat_rec_n, &[l1]);
        let b0 = b.bvar(0);
        let b1 = b.bvar(1);
        let add_n = b.name(&["Nat", "add"]);
        let add_ty = b.pi(&[nc, nc], nc);
        // `fun (a b : Nat) => Nat.rec.{1} (fun _ => Nat) a (fun _ ih => Nat.succ ih) b`
        let mot = b.lam(&[nc], nc);
        let step = b.lam(&[nc, nc], b.app(sc, &[b0]));
        let add_body = b.app(rec1, &[mot, b1, step, b0]);
        let add_val = b.lam(&[nc, nc], add_body);
        b.push_decl(Decl::Definition {
            name: add_n,
            level_params: Box::new([]),
            ty: add_ty,
            val: add_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([add_n]),
        });

        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let out_n = b.name(&["outParam"]);
        b.push_decl(Decl::Definition {
            name: out_n,
            level_params: Box::new([u]),
            ty: b.pi(&[sort_u], sort_u),
            val: b.lam(&[sort_u], b0),
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([out_n]),
        });

        let arena = b.finish();
        assert!(matches!(check_arena(&arena), KernelOutcome::Accepted));
        let report = verify_builtins(&arena).expect("authentic builtins must pass");
        assert!(report.verified_names.contains(&"Nat"));
        assert!(report.verified_names.contains(&"Nat.add"));
        assert!(report.verified_names.contains(&"Bool"));
        assert!(report.verified_names.contains(&"Eq"));
        assert!(report.verified_names.contains(&"Quot"));
        assert!(report.verified_names.contains(&"outParam"));
    }

    // 2. Forged `axiom Nat : Prop` and `axiom Nat : Type 0`
    for (label, is_prop) in [("axiom Nat : Prop", true), ("axiom Nat : Type 0", false)] {
        let b = Builder::new();
        let nat_n = b.name(&["Nat"]);
        let ty = if is_prop { b.prop() } else { b.type0() };
        b.push_decl(Decl::Axiom {
            name: nat_n,
            level_params: Box::new([]),
            ty,
            is_unsafe: false,
        });
        assert_pin_err(&b.finish(), label);
    }

    // 3. Forged `Nat` with extra universe param or wrong constructor count
    {
        let b = Builder::new();
        let nat_n = b.name(&["Nat"]);
        let z_n = b.name(&["Nat", "zero"]);
        let u = b.name(&["u"]);
        let type0 = b.type0();
        b.push_inductive_block(
            vec![InductiveInfo {
                name: nat_n,
                level_params: Box::new([u]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nat_n]),
                ctors: Box::new([z_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: z_n,
                level_params: Box::new([u]),
                ty: b.cnst(nat_n, &[b.l_param(u)]),
                indep_ind: nat_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![],
        );
        assert_pin_err(&b.finish(), "Nat with universe param & 1 ctor");
    }

    // 4. Forged `Nat.add` as Axiom, with extra level param, or with wrong body (`fun a _ => a`)
    {
        let b = Builder::new();
        let (nat_n, _, _, _) = b.add_nat();
        let nc = b.cnst(nat_n, &[]);
        let add_n = b.name(&["Nat", "add"]);
        b.push_decl(Decl::Axiom {
            name: add_n,
            level_params: Box::new([]),
            ty: b.pi(&[nc, nc], nc),
            is_unsafe: false,
        });
        assert_pin_err(&b.finish(), "axiom Nat.add");
    }
    {
        let b = Builder::new();
        let (nat_n, _, _, _) = b.add_nat();
        let nc = b.cnst(nat_n, &[]);
        let add_n = b.name(&["Nat", "add"]);
        b.push_decl(Decl::Definition {
            name: add_n,
            level_params: Box::new([]),
            ty: b.pi(&[nc, nc], nc),
            val: b.lam(&[nc, nc], b.bvar(1)), // `fun a _ => a`: passes `add a 0 = a`, fails `add a (succ b)`!
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([add_n]),
        });
        assert_pin_err(&b.finish(), "forged Nat.add := fun a _ => a");
    }

    // 5. All 14 `Nat.*` operators forged as constant `Nat.zero` / `Bool.true` MUST fail!
    for (seg, returns_bool) in [
        ("add", false),
        ("sub", false),
        ("mul", false),
        ("pow", false),
        ("gcd", false),
        ("mod", false),
        ("div", false),
        ("beq", true),
        ("ble", true),
        ("land", false),
        ("lor", false),
        ("xor", false),
        ("shiftLeft", false),
        ("shiftRight", false),
    ] {
        let b = Builder::new();
        let (nat_n, zero_n, _, _) = b.add_nat();
        let (bool_n, _, true_n, _) = b.add_bool();
        let nc = b.cnst(nat_n, &[]);
        let bc = b.cnst(bool_n, &[]);
        let op_n = b.name(&["Nat", seg]);
        let (ty, body) = if returns_bool {
            (b.pi(&[nc, nc], bc), b.lam(&[nc, nc], b.cnst(true_n, &[])))
        } else {
            (b.pi(&[nc, nc], nc), b.lam(&[nc, nc], b.cnst(zero_n, &[])))
        };
        b.push_decl(Decl::Definition {
            name: op_n,
            level_params: Box::new([]),
            ty,
            val: body,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([op_n]),
        });
        assert_pin_err(&b.finish(), &format!("forged constant Nat.{seg}"));
    }

    // 6. Forged `Bool` with swapped constructor order (`[Bool.true, Bool.false]`)
    {
        let b = Builder::new();
        let bool_n = b.name(&["Bool"]);
        let true_n = b.name(&["Bool", "true"]);
        let false_n = b.name(&["Bool", "false"]);
        let bc = b.cnst(bool_n, &[]);
        let type0 = b.type0();
        b.push_inductive_block(
            vec![InductiveInfo {
                name: bool_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([bool_n]),
                ctors: Box::new([true_n, false_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: true_n,
                    level_params: Box::new([]),
                    ty: bc,
                    indep_ind: bool_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: false_n,
                    level_params: Box::new([]),
                    ty: bc,
                    indep_ind: bool_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![],
        );
        assert_pin_err(&b.finish(), "Bool with swapped constructor order");
    }

    // 7. Forged `String : Prop`, `Char : Prop`, `List` with 0 level params, `Quot` as Axiom,
    //    and poisoned `outParam` returning `Prop` instead of `α`.
    for (path, label) in [
        (&["String"][..], "axiom String : Prop"),
        (&["Char"][..], "axiom Char : Prop"),
        (&["List"][..], "axiom List : Prop"),
        (&["UInt32"][..], "axiom UInt32 : Prop"),
        (&["Eq"][..], "axiom Eq : Prop"),
        (&["Quot"][..], "axiom Quot : Prop"),
    ] {
        let b = Builder::new();
        let n = b.name(path);
        b.push_decl(Decl::Axiom {
            name: n,
            level_params: Box::new([]),
            ty: b.prop(),
            is_unsafe: false,
        });
        assert_pin_err(&b.finish(), label);
    }

    {
        let b = Builder::new();
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let out_n = b.name(&["outParam"]);
        b.push_decl(Decl::Definition {
            name: out_n,
            level_params: Box::new([u]),
            ty: b.pi(&[sort_u], sort_u),
            val: b.lam(&[sort_u], b.prop()), // poisoned non-identity body!
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([out_n]),
        });
        assert_pin_err(&b.finish(), "poisoned outParam returning Prop");
    }
}

/// Red-Before-Fix regression for PR #282 CRITICAL-1:
/// Non-K Prop `inductive Acc : Prop | intro : True -> Acc`, `theorem h_acc : Acc := Acc.intro True.intro`,
/// and `def Nat.div (_ _ : Nat) : Nat := Acc.rec.{1} (fun _ => Nat) (fun _ => Nat.sub 0 0) h_acc`
/// stays stuck on `Acc.rec`, proves `∀ x, Eq Nat (Nat.div x 5) (Nat.div x 2)`, instantiates at
/// `x = 4` to trigger native `Nat.div` (`0 = 2`), and proves `theorem evil : False` with 0 axioms.
/// `--verify-builtins` MUST reject this with `BUILTIN_PIN_VIOLATION`.
#[test]
fn m4_issue249_critical1_acc_rec_stuck_head_forged_nat_div_proves_false() {
    use fast_lean_kernel::builtins_pin::verify_builtins;

    let b = Builder::new();
    let false_n = b.add_false();
    let (true_n, true_intro_n) = b.add_true();
    let (eq_n, eq_refl_n, eq_rec_n) = b.add_eq();
    let (nat_n, nat_zero_n, _nat_succ_n, nat_rec_n) = b.add_nat();

    let l0 = LevelId::ZERO;
    let l1 = b.l_succ(l0);
    let prop = b.prop();
    let type0 = b.type0();
    let nc = b.cnst(nat_n, &[]);
    let true_c = b.cnst(true_n, &[]);
    let true_intro_c = b.cnst(true_intro_n, &[]);
    let false_c = b.cnst(false_n, &[]);
    let nat_zero_c = b.cnst(nat_zero_n, &[]);
    let nat_rec1 = b.cnst(nat_rec_n, &[l1]);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl_n, &[l1]);
    let eq_rec_01 = b.cnst(eq_rec_n, &[l0, l1]);

    // Canonical `Nat.pred` and `Nat.sub` so `Nat.sub` itself passes `verify_builtins`.
    let pred_n = b.name(&["Nat", "pred"]);
    let pred_val = b.lam(
        &[nc],
        b.app(
            nat_rec1,
            &[
                b.lam(&[nc], nc),
                nat_zero_c,
                b.lam(&[nc, nc], b.bvar(1)),
                b.bvar(0),
            ],
        ),
    );
    b.push_decl(Decl::Definition {
        name: pred_n,
        level_params: Box::new([]),
        ty: b.pi(&[nc], nc),
        val: pred_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([pred_n]),
    });
    let pred_c = b.cnst(pred_n, &[]);

    let sub_n = b.name(&["Nat", "sub"]);
    let sub_val = b.lam(
        &[nc, nc],
        b.app(
            nat_rec1,
            &[
                b.lam(&[nc], nc),
                b.bvar(1),
                b.lam(&[nc, nc], b.app(pred_c, &[b.bvar(0)])),
                b.bvar(0),
            ],
        ),
    );
    b.push_decl(Decl::Definition {
        name: sub_n,
        level_params: Box::new([]),
        ty: b.pi(&[nc, nc], nc),
        val: sub_val,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([sub_n]),
    });
    let sub_c = b.cnst(sub_n, &[]);

    // Forged non-K Prop `inductive Acc : Prop | intro : True -> Acc`
    // (1 Prop field => subsingleton-eliminable into Sort u, NOT K-like!).
    let acc_n = b.name(&["Acc"]);
    let acc_intro_n = b.name(&["Acc", "intro"]);
    let acc_rec_n = b.name(&["Acc", "rec"]);
    let acc_c = b.cnst(acc_n, &[]);
    let acc_intro_c = b.cnst(acc_intro_n, &[]);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);

    let motive_ty = b.pi(&[acc_c], sort_u);
    let minor_ty = b.pi(
        &[true_c],
        b.app(b.bvar(1), &[b.app(acc_intro_c, &[b.bvar(0)])]),
    );
    let acc_rec_ty = b.pi(
        &[motive_ty, minor_ty, acc_c],
        b.app(b.bvar(2), &[b.bvar(0)]),
    );
    let acc_rec_rhs = b.lam(
        &[motive_ty, minor_ty, true_c],
        b.app(b.bvar(1), &[b.bvar(0)]),
    );
    b.push_inductive_block(
        vec![InductiveInfo {
            name: acc_n,
            level_params: Box::new([]),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([acc_n]),
            ctors: Box::new([acc_intro_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: acc_intro_n,
            level_params: Box::new([]),
            ty: b.pi(&[true_c], acc_c),
            indep_ind: acc_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: acc_rec_n,
            level_params: Box::new([u]),
            ty: acc_rec_ty,
            all: Box::new([acc_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: acc_intro_n,
                nfields: 1,
                rhs: acc_rec_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `theorem h_acc : Acc := Acc.intro True.intro` (opaque Theorem keeps `Acc.rec` stuck!)
    let h_acc_n = b.name(&["h_acc"]);
    b.push_decl(Decl::Theorem {
        name: h_acc_n,
        level_params: Box::new([]),
        ty: acc_c,
        val: b.app(acc_intro_c, &[true_intro_c]),
        all: Box::new([h_acc_n]),
    });
    let h_acc_c = b.cnst(h_acc_n, &[]);

    // `def Nat.div (_ _ : Nat) : Nat := Acc.rec.{1} (fun _ => Nat) (fun _ => Nat.sub 0 0) h_acc`
    let div_n = b.name(&["Nat", "div"]);
    let acc_rec1 = b.cnst(acc_rec_n, &[l1]);
    let div_body = b.app(
        acc_rec1,
        &[
            b.lam(&[acc_c], nc),
            b.lam(&[true_c], b.app(sub_c, &[nat_zero_c, nat_zero_c])),
            h_acc_c,
        ],
    );
    b.push_decl(Decl::Definition {
        name: div_n,
        level_params: Box::new([]),
        ty: b.pi(&[nc, nc], nc),
        val: b.lam(&[nc, nc], div_body),
        hints: ReducibilityHints::Regular(3),
        safety: DefinitionSafety::Safe,
        all: Box::new([div_n]),
    });
    let div_c = b.cnst(div_n, &[]);

    // `theorem step1 : ∀ (x : Nat), Eq Nat (Nat.div x 5) (Nat.div x 2)`
    let step1_n = b.name(&["step1"]);
    let n2 = b.nat_u64(2);
    let n4 = b.nat_u64(4);
    let n5 = b.nat_u64(5);
    let step1_ty = b.pi(
        &[nc],
        b.app(
            eq1,
            &[
                nc,
                b.app(div_c, &[b.bvar(0), n5]),
                b.app(div_c, &[b.bvar(0), n2]),
            ],
        ),
    );
    let step1_val = b.lam(&[nc], b.app(refl1, &[nc, b.app(div_c, &[b.bvar(0), n5])]));
    b.push_decl(Decl::Theorem {
        name: step1_n,
        level_params: Box::new([]),
        ty: step1_ty,
        val: step1_val,
        all: Box::new([step1_n]),
    });
    let step1_c = b.cnst(step1_n, &[]);

    // `theorem eq_0_2 : Eq Nat 0 2 := step1 4` (native `Nat.div 4 5 = 0`, `Nat.div 4 2 = 2`)
    let eq_0_2_n = b.name(&["eq_0_2"]);
    b.push_decl(Decl::Theorem {
        name: eq_0_2_n,
        level_params: Box::new([]),
        ty: b.app(eq1, &[nc, nat_zero_c, n2]),
        val: b.app(step1_c, &[n4]),
        all: Box::new([eq_0_2_n]),
    });
    let eq_0_2_c = b.cnst(eq_0_2_n, &[]);

    // `theorem evil : False` (zero axioms!)
    let is_zero = b.lam(
        &[nc],
        b.app(
            nat_rec1,
            &[
                b.lam(&[nc], prop),
                true_c,
                b.lam(&[nc, prop], false_c),
                b.bvar(0),
            ],
        ),
    );
    let evil_n = b.name(&["evil"]);
    let eq_motive = b.lam(
        &[nc, b.app(eq1, &[nc, nat_zero_c, b.bvar(0)])],
        b.app(is_zero, &[b.bvar(1)]),
    );
    let evil_val = b.app(
        eq_rec_01,
        &[nc, nat_zero_c, eq_motive, true_intro_c, n2, eq_0_2_c],
    );
    let _ = type0;
    b.push_decl(Decl::Theorem {
        name: evil_n,
        level_params: Box::new([]),
        ty: false_c,
        val: evil_val,
        all: Box::new([evil_n]),
    });

    let arena = b.finish();
    // 1. Since #423, even without `--verify-builtins`, the 0-axiom `False` exploit MUST reject!
    assert!(
        arena.decls.iter().all(|d| !matches!(d, Decl::Axiom { .. })),
        "exploit must use strictly zero axioms"
    );
    let default_out = check_arena(&arena);
    assert!(
        matches!(default_out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
        "default mode must reject the 0-axiom Acc.rec Nat.div exploit, got {default_out:?}"
    );
    // 2. With `--verify-builtins`, `verify_builtins` MUST reject with `BUILTIN_PIN_VIOLATION`!
    let err = verify_builtins(&arena)
        .expect_err("CRITICAL-1: verify_builtins must reject Acc.rec stuck-head forged Nat.div");
    assert_eq!(err.code, "BUILTIN_PIN_VIOLATION", "got {err:?}");
}

/// Red-Before-Fix regression for PR #282 CRITICAL-2:
/// Pure `Nat.rec` 6-branch lookup-table `Nat.mod` matches all finite probe pairs while returning
/// `0` on `b = 4`, proves `∀ x, Eq Nat 0 (Nat.mod x 4)`, instantiates at `x = 1` to trigger
/// native `Nat.mod 1 4 ≡ 1`, and proves `theorem evil : False` with 0 axioms.
/// `--verify-builtins` MUST reject this with `BUILTIN_PIN_VIOLATION`.
#[test]
fn m4_issue249_critical2_lookup_table_forged_nat_mod_proves_false() {
    use fast_lean_kernel::builtins_pin::verify_builtins;

    let b = Builder::new();
    let false_n = b.add_false();
    let (true_n, true_intro_n) = b.add_true();
    let (eq_n, eq_refl_n, eq_rec_n) = b.add_eq();
    let (nat_n, nat_zero_n, _nat_succ_n, nat_rec_n) = b.add_nat();

    let l0 = LevelId::ZERO;
    let l1 = b.l_succ(l0);
    let prop = b.prop();
    let nc = b.cnst(nat_n, &[]);
    let true_c = b.cnst(true_n, &[]);
    let true_intro_c = b.cnst(true_intro_n, &[]);
    let false_c = b.cnst(false_n, &[]);
    let nat_zero_c = b.cnst(nat_zero_n, &[]);
    let nat_rec1 = b.cnst(nat_rec_n, &[l1]);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl_n, &[l1]);
    let eq_rec_01 = b.cnst(eq_rec_n, &[l0, l1]);

    // `def caseNat (n z : Nat) (s : Nat -> Nat) : Nat := Nat.rec (fun _ => Nat) z (fun k _ => s k) n`
    let case_n = b.name(&["caseNat"]);
    let nat_to_nat = b.pi(&[nc], nc);
    let case_val = b.lam(
        &[nc, nc, nat_to_nat],
        b.app(
            nat_rec1,
            &[
                b.lam(&[nc], nc),
                b.bvar(1),
                b.lam(&[nc, nc], b.app(b.bvar(2), &[b.bvar(1)])),
                b.bvar(2),
            ],
        ),
    );
    b.push_decl(Decl::Definition {
        name: case_n,
        level_params: Box::new([]),
        ty: b.pi(&[nc, nc, nat_to_nat], nc),
        val: case_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([case_n]),
    });
    let case_c = b.cnst(case_n, &[]);

    let n0 = b.nat_u64(0);
    let n1 = b.nat_u64(1);
    let n2 = b.nat_u64(2);
    let n4 = b.nat_u64(4);

    // Helper: `mod3 (a : Nat) : Nat` returns `a % 3` for `a <= 6`, `1` for `a >= 7` (matches (6,3)=0, (7,3)=1, (10,3)=1).
    let mod3_n = b.name(&["mod3"]);
    let mod3_body = b.app(
        case_c,
        &[
            b.bvar(0),
            n0,
            b.lam(
                &[nc],
                b.app(
                    case_c,
                    &[
                        b.bvar(0),
                        n1,
                        b.lam(
                            &[nc],
                            b.app(
                                case_c,
                                &[
                                    b.bvar(0),
                                    n2,
                                    b.lam(
                                        &[nc],
                                        b.app(
                                            case_c,
                                            &[
                                                b.bvar(0),
                                                n0,
                                                b.lam(
                                                    &[nc],
                                                    b.app(
                                                        case_c,
                                                        &[
                                                            b.bvar(0),
                                                            n1,
                                                            b.lam(
                                                                &[nc],
                                                                b.app(
                                                                    case_c,
                                                                    &[
                                                                        b.bvar(0),
                                                                        n2,
                                                                        b.lam(
                                                                            &[nc],
                                                                            b.app(
                                                                                case_c,
                                                                                &[
                                                                                    b.bvar(0),
                                                                                    n0,
                                                                                    b.lam(
                                                                                        &[nc],
                                                                                        n1,
                                                                                    ),
                                                                                ],
                                                                            ),
                                                                        ),
                                                                    ],
                                                                ),
                                                            ),
                                                        ],
                                                    ),
                                                ),
                                            ],
                                        ),
                                    ),
                                ],
                            ),
                        ),
                    ],
                ),
            ),
        ],
    );
    b.push_decl(Decl::Definition {
        name: mod3_n,
        level_params: Box::new([]),
        ty: b.pi(&[nc], nc),
        val: b.lam(&[nc], mod3_body),
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([mod3_n]),
    });
    let mod3_c = b.cnst(mod3_n, &[]);

    // Forged `Nat.mod (a b : Nat) : Nat`:
    //   b=0 => a; b=1 => 0; b=2 => 1; b=3 => mod3 a; b=4 => 0 (POISON!); b=5 => 0; b=6 => 0; b>=7 => a.
    // Matches all 7 previously-probed concrete pairs: (7,3)=1,(6,3)=0,(5,0)=5,(0,5)=0,(3,7)=3,(5,2)=1,(10,3)=1.
    let mod_n = b.name(&["Nat", "mod"]);
    // Under `fun (a b : Nat) => ...`, `a` starts at bvar(1), `b` at bvar(0).
    // Each nested `b.lam(&[nc], ...)` shifts `a` by +1.
    let mod_body = b.app(
        case_c,
        &[
            b.bvar(0), // b == 0 ?
            b.bvar(1), // => a
            b.lam(
                &[nc], // b == 1 ? (a is bvar(2))
                b.app(
                    case_c,
                    &[
                        b.bvar(0),
                        n0,
                        b.lam(
                            &[nc], // b == 2 ? (a is bvar(3))
                            b.app(
                                case_c,
                                &[
                                    b.bvar(0),
                                    n1,
                                    b.lam(
                                        &[nc], // b == 3 ? (a is bvar(4))
                                        b.app(
                                            case_c,
                                            &[
                                                b.bvar(0),
                                                b.app(mod3_c, &[b.bvar(4)]),
                                                b.lam(
                                                    &[nc], // b == 4 ? (POISON: always 0!)
                                                    b.app(
                                                        case_c,
                                                        &[
                                                            b.bvar(0),
                                                            n0,
                                                            b.lam(
                                                                &[nc], // b == 5 ? (a is bvar(6)): matches (2,5)=2
                                                                b.app(
                                                                    case_c,
                                                                    &[
                                                                        b.bvar(0),
                                                                        b.bvar(6),
                                                                        b.lam(
                                                                            &[nc], // b == 6 ? (a is bvar(7))
                                                                            b.app(
                                                                                case_c,
                                                                                &[
                                                                                    b.bvar(0),
                                                                                    n0,
                                                                                    b.lam(
                                                                                        &[nc], // b >= 7 => a (bvar(8))
                                                                                        b.bvar(8),
                                                                                    ),
                                                                                ],
                                                                            ),
                                                                        ),
                                                                    ],
                                                                ),
                                                            ),
                                                        ],
                                                    ),
                                                ),
                                            ],
                                        ),
                                    ),
                                ],
                            ),
                        ),
                    ],
                ),
            ),
        ],
    );
    b.push_decl(Decl::Definition {
        name: mod_n,
        level_params: Box::new([]),
        ty: b.pi(&[nc, nc], nc),
        val: b.lam(&[nc, nc], mod_body),
        hints: ReducibilityHints::Regular(3),
        safety: DefinitionSafety::Safe,
        all: Box::new([mod_n]),
    });
    let mod_c = b.cnst(mod_n, &[]);

    // `theorem step1 : ∀ (x : Nat), Eq Nat 0 (Nat.mod x 4) := fun _ => Eq.refl Nat 0`
    let step1_n = b.name(&["step1"]);
    b.push_decl(Decl::Theorem {
        name: step1_n,
        level_params: Box::new([]),
        ty: b.pi(&[nc], b.app(eq1, &[nc, n0, b.app(mod_c, &[b.bvar(0), n4])])),
        val: b.lam(&[nc], b.app(refl1, &[nc, n0])),
        all: Box::new([step1_n]),
    });
    let step1_c = b.cnst(step1_n, &[]);

    // `theorem eq_0_1 : Eq Nat 0 1 := step1 1` (native `Nat.mod 1 4 = 1`)
    let eq_0_1_n = b.name(&["eq_0_1"]);
    b.push_decl(Decl::Theorem {
        name: eq_0_1_n,
        level_params: Box::new([]),
        ty: b.app(eq1, &[nc, nat_zero_c, n1]),
        val: b.app(step1_c, &[n1]),
        all: Box::new([eq_0_1_n]),
    });
    let eq_0_1_c = b.cnst(eq_0_1_n, &[]);

    // `theorem evil : False` (zero axioms!)
    let is_zero = b.lam(
        &[nc],
        b.app(
            nat_rec1,
            &[
                b.lam(&[nc], prop),
                true_c,
                b.lam(&[nc, prop], false_c),
                b.bvar(0),
            ],
        ),
    );
    let evil_n = b.name(&["evil"]);
    let eq_motive = b.lam(
        &[nc, b.app(eq1, &[nc, nat_zero_c, b.bvar(0)])],
        b.app(is_zero, &[b.bvar(1)]),
    );
    let evil_val = b.app(
        eq_rec_01,
        &[nc, nat_zero_c, eq_motive, true_intro_c, n1, eq_0_1_c],
    );
    b.push_decl(Decl::Theorem {
        name: evil_n,
        level_params: Box::new([]),
        ty: false_c,
        val: evil_val,
        all: Box::new([evil_n]),
    });

    let arena = b.finish();
    assert!(
        arena.decls.iter().all(|d| !matches!(d, Decl::Axiom { .. })),
        "exploit must use strictly zero axioms"
    );
    let default_out = check_arena(&arena);
    assert!(
        matches!(default_out, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
        "default mode must reject the 0-axiom lookup-table Nat.mod exploit, got {default_out:?}"
    );
    let err = verify_builtins(&arena)
        .expect_err("CRITICAL-2: verify_builtins must reject lookup-table forged Nat.mod");
    assert_eq!(err.code, "BUILTIN_PIN_VIOLATION", "got {err:?}");
}

/// Red-Before-Fix regression for PR #282 MAJOR-1:
/// Forged `def String.ofList _ := String.mk []` + `def Char.ofNat _ := Char.mk (UInt32.mk 0) True.intro`
/// proves `Eq String "hello" ""` with zero axioms. `--verify-builtins` MUST reject it!
#[test]
fn m4_issue249_major1_forged_string_oflist_and_char_ofnat_proves_eq_hello_empty() {
    use fast_lean_kernel::builtins_pin::verify_builtins;

    let b = Builder::new();
    let (true_n, true_intro_n) = b.add_true();
    let (eq_n, eq_refl_n, _) = b.add_eq();
    let (nat_n, _, _, _) = b.add_nat();

    let l0 = LevelId::ZERO;
    let l1 = b.l_succ(l0);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let type0 = b.type0();
    let type_u = b.sort(b.l_succ(lu));
    let nc = b.cnst(nat_n, &[]);
    let true_c = b.cnst(true_n, &[]);
    let true_intro_c = b.cnst(true_intro_n, &[]);
    let eq1 = b.cnst(eq_n, &[l1]);
    let refl1 = b.cnst(eq_refl_n, &[l1]);

    // Canonical `List.{u} (α : Type u) : Type u | nil | cons` with `List.rec`
    let list_n = b.name(&["List"]);
    let list_nil_n = b.name(&["List", "nil"]);
    let list_cons_n = b.name(&["List", "cons"]);
    let list_rec_n = b.name(&["List", "rec"]);
    let v = b.name(&["v"]);
    let lv = b.l_param(v);
    let sort_v = b.sort(lv);
    let list_u = b.cnst(list_n, &[lu]);
    let list_nil_u = b.cnst(list_nil_n, &[lu]);
    let list_cons_u = b.cnst(list_cons_n, &[lu]);
    let list_rec_vu = b.cnst(list_rec_n, &[lv, lu]);
    let list_ty = b.pi(&[type_u], type_u);
    let nil_ty = b.pi(&[type_u], b.app(list_u, &[b.bvar(0)]));
    let cons_ty = b.pi(
        &[type_u, b.bvar(0), b.app(list_u, &[b.bvar(1)])],
        b.app(list_u, &[b.bvar(2)]),
    );
    let list_motive_ty = b.pi(&[b.app(list_u, &[b.bvar(0)])], sort_v);
    let list_mnil_ty = b.app(b.bvar(0), &[b.app(list_nil_u, &[b.bvar(1)])]);
    let list_mcons_ty = b.pi(
        &[
            b.bvar(2),
            b.app(list_u, &[b.bvar(3)]),
            b.app(b.bvar(3), &[b.bvar(0)]),
        ],
        b.app(
            b.bvar(4),
            &[b.app(list_cons_u, &[b.bvar(5), b.bvar(2), b.bvar(1)])],
        ),
    );
    let list_rec_ty = b.pi(
        &[
            type_u,
            list_motive_ty,
            list_mnil_ty,
            list_mcons_ty,
            b.app(list_u, &[b.bvar(3)]),
        ],
        b.app(b.bvar(3), &[b.bvar(0)]),
    );
    let list_nil_rhs = b.lam(
        &[type_u, list_motive_ty, list_mnil_ty, list_mcons_ty],
        b.bvar(1),
    );
    let list_cons_rhs = b.lam(
        &[
            type_u,
            list_motive_ty,
            list_mnil_ty,
            list_mcons_ty,
            b.bvar(3),
            b.app(list_u, &[b.bvar(4)]),
        ],
        b.app(
            b.bvar(2),
            &[
                b.bvar(1),
                b.bvar(0),
                b.app(
                    list_rec_vu,
                    &[b.bvar(5), b.bvar(4), b.bvar(3), b.bvar(2), b.bvar(0)],
                ),
            ],
        ),
    );
    b.push_inductive_block(
        vec![InductiveInfo {
            name: list_n,
            level_params: Box::new([u]),
            ty: list_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([list_n]),
            ctors: Box::new([list_nil_n, list_cons_n]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: list_nil_n,
                level_params: Box::new([u]),
                ty: nil_ty,
                indep_ind: list_n,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: list_cons_n,
                level_params: Box::new([u]),
                ty: cons_ty,
                indep_ind: list_n,
                cidx: 1,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: list_rec_n,
            level_params: Box::new([v, u]),
            ty: list_rec_ty,
            all: Box::new([list_n]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: list_nil_n,
                    nfields: 0,
                    rhs: list_nil_rhs,
                },
                RecursorRule {
                    ctor: list_cons_n,
                    nfields: 2,
                    rhs: list_cons_rhs,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    let sort_u = b.sort(lu);

    // Forged `UInt32` (`mk : Nat -> UInt32`)
    let u32_n = b.name(&["UInt32"]);
    let u32_mk_n = b.name(&["UInt32", "mk"]);
    let u32_rec_n = b.name(&["UInt32", "rec"]);
    let u32_c = b.cnst(u32_n, &[]);
    let u32_mk_c = b.cnst(u32_mk_n, &[]);
    let u32_motive = b.pi(&[u32_c], sort_u);
    let u32_minor = b.pi(&[nc], b.app(b.bvar(1), &[b.app(u32_mk_c, &[b.bvar(0)])]));
    b.push_inductive_block(
        vec![InductiveInfo {
            name: u32_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([u32_n]),
            ctors: Box::new([u32_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: u32_mk_n,
            level_params: Box::new([]),
            ty: b.pi(&[nc], u32_c),
            indep_ind: u32_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: u32_rec_n,
            level_params: Box::new([u]),
            ty: b.pi(
                &[u32_motive, u32_minor, u32_c],
                b.app(b.bvar(2), &[b.bvar(0)]),
            ),
            all: Box::new([u32_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: u32_mk_n,
                nfields: 1,
                rhs: b.lam(&[u32_motive, u32_minor, nc], b.app(b.bvar(1), &[b.bvar(0)])),
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Forged `Char` (`mk : UInt32 -> True -> Char`)
    let char_n = b.name(&["Char"]);
    let char_mk_n = b.name(&["Char", "mk"]);
    let char_rec_n = b.name(&["Char", "rec"]);
    let char_c = b.cnst(char_n, &[]);
    let char_mk_c = b.cnst(char_mk_n, &[]);
    let char_motive = b.pi(&[char_c], sort_u);
    let char_minor = b.pi(
        &[u32_c, true_c],
        b.app(b.bvar(2), &[b.app(char_mk_c, &[b.bvar(1), b.bvar(0)])]),
    );
    b.push_inductive_block(
        vec![InductiveInfo {
            name: char_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([char_n]),
            ctors: Box::new([char_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: char_mk_n,
            level_params: Box::new([]),
            ty: b.pi(&[u32_c, true_c], char_c),
            indep_ind: char_n,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: char_rec_n,
            level_params: Box::new([u]),
            ty: b.pi(
                &[char_motive, char_minor, char_c],
                b.app(b.bvar(2), &[b.bvar(0)]),
            ),
            all: Box::new([char_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: char_mk_n,
                nfields: 2,
                rhs: b.lam(
                    &[char_motive, char_minor, u32_c, true_c],
                    b.app(b.bvar(2), &[b.bvar(1), b.bvar(0)]),
                ),
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Forged `def Char.ofNat (_ : Nat) : Char := Char.mk (UInt32.mk 0) True.intro`
    let char_of_nat_n = b.name(&["Char", "ofNat"]);
    b.push_decl(Decl::Definition {
        name: char_of_nat_n,
        level_params: Box::new([]),
        ty: b.pi(&[nc], char_c),
        val: b.lam(
            &[nc],
            b.app(char_mk_c, &[b.app(u32_mk_c, &[b.nat_u64(0)]), true_intro_c]),
        ),
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([char_of_nat_n]),
    });

    // `String` (`mk : List Char -> String`)
    let str_n = b.name(&["String"]);
    let str_mk_n = b.name(&["String", "mk"]);
    let str_rec_n = b.name(&["String", "rec"]);
    let str_c = b.cnst(str_n, &[]);
    let str_mk_c = b.cnst(str_mk_n, &[]);
    let list_char = b.app(b.cnst(list_n, &[l0]), &[char_c]);
    let nil_char = b.app(b.cnst(list_nil_n, &[l0]), &[char_c]);
    let str_motive = b.pi(&[str_c], sort_u);
    let str_minor = b.pi(
        &[list_char],
        b.app(b.bvar(1), &[b.app(str_mk_c, &[b.bvar(0)])]),
    );
    b.push_inductive_block(
        vec![InductiveInfo {
            name: str_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([str_n]),
            ctors: Box::new([str_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: str_mk_n,
            level_params: Box::new([]),
            ty: b.pi(&[list_char], str_c),
            indep_ind: str_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: str_rec_n,
            level_params: Box::new([u]),
            ty: b.pi(
                &[str_motive, str_minor, str_c],
                b.app(b.bvar(2), &[b.bvar(0)]),
            ),
            all: Box::new([str_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: str_mk_n,
                nfields: 1,
                rhs: b.lam(
                    &[str_motive, str_minor, list_char],
                    b.app(b.bvar(1), &[b.bvar(0)]),
                ),
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Forged `def String.ofList (_ : List Char) : String := String.mk []`
    let str_of_list_n = b.name(&["String", "ofList"]);
    b.push_decl(Decl::Definition {
        name: str_of_list_n,
        level_params: Box::new([]),
        ty: b.pi(&[list_char], str_c),
        val: b.lam(&[list_char], b.app(str_mk_c, &[nil_char])),
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([str_of_list_n]),
    });

    // `theorem bad : Eq String "hello" "" := Eq.refl String (String.mk [])` (zero axioms!)
    let lit_hello = b.0.borrow_mut().intern_str("hello");
    let lit_empty = b.0.borrow_mut().intern_str("");
    let bad_n = b.name(&["bad"]);
    b.push_decl(Decl::Theorem {
        name: bad_n,
        level_params: Box::new([]),
        ty: b.app(eq1, &[str_c, lit_hello, lit_empty]),
        val: b.app(refl1, &[str_c, b.app(str_mk_c, &[nil_char])]),
        all: Box::new([bad_n]),
    });

    let arena = b.finish();
    assert!(
        arena.decls.iter().all(|d| !matches!(d, Decl::Axiom { .. })),
        "exploit must use strictly zero axioms"
    );
    assert!(
        matches!(check_arena(&arena), KernelOutcome::Accepted),
        "unpinned check_arena should accept the 0-axiom Eq String \"hello\" \"\" exploit"
    );
    let err = verify_builtins(&arena)
        .expect_err("MAJOR-1: verify_builtins must reject forged String.ofList / Char.ofNat");
    assert_eq!(err.code, "BUILTIN_PIN_VIOLATION", "got {err:?}");
}

/// Regression test for PR #317 compute.rs K-reduction soundness traps:
/// 1. Closed `Quot.mk R (Nat -> Nat)` vs `Quot.mk R (Bool -> Bool)` must NOT K-reduce.
/// 2. Closed `Quot.mk R Prop` vs `Quot.mk R (Nat -> Nat)` must NOT K-reduce.
/// 3. Zero-axiom `∀ h : Quot.mk R (Nat -> Nat) = Quot.mk R (Bool -> Bool), Nat.add 0 (Eq.rec ...) = 1`
///    must NOT accept `fun h => rfl`.
/// 4. Zero-axiom `∀ h : Eq Type Nat Bool, Nat.add 0 (Eq.rec ...) = 1` must NOT accept `fun h => rfl`.
/// 5. Forged `def Nat : Type 1 := Type 0` + `inductive Fam : Nat -> Type 0` must NOT trigger `Cell::Family`.
/// 6. Universe-polymorphic `Phantom.{0}` vs `Phantom.{1}` inside `Quot.mk` must NOT K-reduce.
#[test]
fn m4_issue316_compute_k_reduction_soundness_regressions() {
    // Cases 1, 2, 3, 4, 6 on canonical prelude environment.
    let build_base = || {
        let b = Builder::new();
        let (nat_n, _, _, _) = b.add_nat();
        let (bool_n, _, btrue_n, _) = b.add_bool();
        let (true_n, _) = b.add_true();
        let (eq_n, eq_refl_n, eq_rec_n) = b.add_eq();
        let (quot_n, quot_mk_n, _, _) = b.add_quot_suite(eq_n);
        let ops = b.add_nat_14_ops(nat_n, bool_n);
        (
            b, nat_n, bool_n, btrue_n, true_n, eq_n, eq_refl_n, eq_rec_n, quot_n, quot_mk_n,
            ops.add,
        )
    };

    // Case 1: Closed `Quot.mk R (Nat -> Nat)` vs `Quot.mk R (Bool -> Bool)`.
    {
        let (b, nat_n, bool_n, btrue_n, true_n, eq_n, eq_refl_n, eq_rec_n, quot_n, quot_mk_n, _) =
            build_base();
        let l1 = b.l_succ(LevelId::ZERO);
        let l2 = b.l_succ(l1);
        let type0 = b.sort(l1);
        let nat_c = b.cnst(nat_n, &[]);
        let bool_c = b.cnst(bool_n, &[]);
        let btrue_c = b.cnst(btrue_n, &[]);
        let true_c = b.cnst(true_n, &[]);
        let r_n = b.name(&["R1"]);
        b.push_decl(Decl::Definition {
            name: r_n,
            level_params: Box::new([]),
            ty: b.pi(&[type0, type0], b.prop()),
            val: b.lam(&[type0, type0], true_c),
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([r_n]),
        });
        let r_c = b.cnst(r_n, &[]);
        let quot_t = b.app(b.cnst(quot_n, &[l2]), &[type0, r_c]);
        let lhs = b.app(
            b.cnst(quot_mk_n, &[l2]),
            &[type0, r_c, b.pi(&[nat_c], nat_c)],
        );
        let rhs = b.app(
            b.cnst(quot_mk_n, &[l2]),
            &[type0, r_c, b.pi(&[bool_c], bool_c)],
        );
        let h_n = b.name(&["h1"]);
        b.push_decl(Decl::Axiom {
            name: h_n,
            level_params: Box::new([]),
            ty: b.app(b.cnst(eq_n, &[l2]), &[quot_t, lhs, rhs]),
            is_unsafe: false,
        });
        let mot = b.lam(
            &[
                quot_t,
                b.app(b.cnst(eq_n, &[l2]), &[quot_t, lhs, b.bvar(0)]),
            ],
            bool_c,
        );
        let bad = b.app(
            b.cnst(eq_rec_n, &[l1, l2]),
            &[quot_t, lhs, mot, btrue_c, rhs, b.cnst(h_n, &[])],
        );
        let thm_n = b.name(&["bad_quot_pi"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(b.cnst(eq_n, &[l1]), &[bool_c, bad, btrue_c]),
            val: b.app(b.cnst(eq_refl_n, &[l1]), &[bool_c, btrue_c]),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            "Quot.mk R (Nat->Nat) vs Quot.mk R (Bool->Bool) must not K-reduce",
        );
    }

    // Case 2: Closed `Quot.mk R Prop` vs `Quot.mk R (Nat -> Nat)`.
    {
        let (b, nat_n, bool_n, btrue_n, true_n, eq_n, eq_refl_n, eq_rec_n, quot_n, quot_mk_n, _) =
            build_base();
        let l1 = b.l_succ(LevelId::ZERO);
        let l2 = b.l_succ(l1);
        let type0 = b.sort(l1);
        let nat_c = b.cnst(nat_n, &[]);
        let bool_c = b.cnst(bool_n, &[]);
        let btrue_c = b.cnst(btrue_n, &[]);
        let true_c = b.cnst(true_n, &[]);
        let r_n = b.name(&["R2"]);
        b.push_decl(Decl::Definition {
            name: r_n,
            level_params: Box::new([]),
            ty: b.pi(&[type0, type0], b.prop()),
            val: b.lam(&[type0, type0], true_c),
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([r_n]),
        });
        let r_c = b.cnst(r_n, &[]);
        let quot_t = b.app(b.cnst(quot_n, &[l2]), &[type0, r_c]);
        let lhs = b.app(b.cnst(quot_mk_n, &[l2]), &[type0, r_c, b.prop()]);
        let rhs = b.app(
            b.cnst(quot_mk_n, &[l2]),
            &[type0, r_c, b.pi(&[nat_c], nat_c)],
        );
        let h_n = b.name(&["h2"]);
        b.push_decl(Decl::Axiom {
            name: h_n,
            level_params: Box::new([]),
            ty: b.app(b.cnst(eq_n, &[l2]), &[quot_t, lhs, rhs]),
            is_unsafe: false,
        });
        let mot = b.lam(
            &[
                quot_t,
                b.app(b.cnst(eq_n, &[l2]), &[quot_t, lhs, b.bvar(0)]),
            ],
            bool_c,
        );
        let bad = b.app(
            b.cnst(eq_rec_n, &[l1, l2]),
            &[quot_t, lhs, mot, btrue_c, rhs, b.cnst(h_n, &[])],
        );
        let thm_n = b.name(&["bad_quot_sort"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(b.cnst(eq_n, &[l1]), &[bool_c, bad, btrue_c]),
            val: b.app(b.cnst(eq_refl_n, &[l1]), &[bool_c, btrue_c]),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            "Quot.mk R Prop vs Quot.mk R (Nat->Nat) must not K-reduce",
        );
    }

    // Case 3: Zero-axiom `∀ h, Nat.add 0 (Eq.rec (Quot.mk (Nat->Nat)) ... h) = 1 := fun h => rfl`.
    {
        let (b, nat_n, bool_n, _, true_n, eq_n, eq_refl_n, eq_rec_n, quot_n, quot_mk_n, add_n) =
            build_base();
        let l1 = b.l_succ(LevelId::ZERO);
        let l2 = b.l_succ(l1);
        let type0 = b.sort(l1);
        let nat_c = b.cnst(nat_n, &[]);
        let bool_c = b.cnst(bool_n, &[]);
        let true_c = b.cnst(true_n, &[]);
        let n0 = b.0.borrow_mut().intern_nat_u64(0);
        let n1 = b.0.borrow_mut().intern_nat_u64(1);
        let r_n = b.name(&["R3"]);
        b.push_decl(Decl::Definition {
            name: r_n,
            level_params: Box::new([]),
            ty: b.pi(&[type0, type0], b.prop()),
            val: b.lam(&[type0, type0], true_c),
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([r_n]),
        });
        let r_c = b.cnst(r_n, &[]);
        let quot_t = b.app(b.cnst(quot_n, &[l2]), &[type0, r_c]);
        let lhs = b.app(
            b.cnst(quot_mk_n, &[l2]),
            &[type0, r_c, b.pi(&[nat_c], nat_c)],
        );
        let rhs = b.app(
            b.cnst(quot_mk_n, &[l2]),
            &[type0, r_c, b.pi(&[bool_c], bool_c)],
        );
        let eq_lr = b.app(b.cnst(eq_n, &[l2]), &[quot_t, lhs, rhs]);
        let mot = b.lam(
            &[
                quot_t,
                b.app(b.cnst(eq_n, &[l2]), &[quot_t, lhs, b.bvar(0)]),
            ],
            nat_c,
        );
        let rec_app = b.app(
            b.cnst(eq_rec_n, &[l1, l2]),
            &[quot_t, lhs, mot, n1, rhs, b.bvar(0)],
        );
        let add_app = b.app(b.cnst(add_n, &[]), &[n0, rec_app]);
        let thm_n = b.name(&["zero_ax_quot_pi"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.pi(&[eq_lr], b.app(b.cnst(eq_n, &[l1]), &[nat_c, add_app, n1])),
            val: b.lam(&[eq_lr], b.app(b.cnst(eq_refl_n, &[l1]), &[nat_c, n1])),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            "zero-axiom Quot.mk Pi short-probe must reject",
        );
    }

    // Case 4: Zero-axiom `∀ h : Eq Type Nat Bool, Nat.add 0 (Eq.rec Nat ... Bool h) = 1`.
    {
        let (b, nat_n, bool_n, _, _, eq_n, eq_refl_n, eq_rec_n, _, _, add_n) = build_base();
        let l1 = b.l_succ(LevelId::ZERO);
        let l2 = b.l_succ(l1);
        let type0 = b.sort(l1);
        let nat_c = b.cnst(nat_n, &[]);
        let bool_c = b.cnst(bool_n, &[]);
        let n0 = b.0.borrow_mut().intern_nat_u64(0);
        let n1 = b.0.borrow_mut().intern_nat_u64(1);
        let eq_nb = b.app(b.cnst(eq_n, &[l2]), &[type0, nat_c, bool_c]);
        let mot = b.lam(
            &[
                type0,
                b.app(b.cnst(eq_n, &[l2]), &[type0, nat_c, b.bvar(0)]),
            ],
            nat_c,
        );
        let rec_app = b.app(
            b.cnst(eq_rec_n, &[l1, l2]),
            &[type0, nat_c, mot, n1, bool_c, b.bvar(0)],
        );
        let add_app = b.app(b.cnst(add_n, &[]), &[n0, rec_app]);
        let thm_n = b.name(&["zero_ax_nat_bool"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.pi(&[eq_nb], b.app(b.cnst(eq_n, &[l1]), &[nat_c, add_app, n1])),
            val: b.lam(&[eq_nb], b.app(b.cnst(eq_refl_n, &[l1]), &[nat_c, n1])),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            "zero-axiom Eq Type Nat Bool must not equate via compute",
        );
    }

    // Case 5: Forged `def Nat : Type 1 := Type 0` + `inductive Fam (x : Nat) : Type 0`.
    {
        let b = Builder::new();
        let (bool_n, _, btrue_n, _) = b.add_bool();
        let (eq_n, eq_refl_n, eq_rec_n) = b.add_eq();
        let l1 = b.l_succ(LevelId::ZERO);
        let l2 = b.l_succ(l1);
        let type0 = b.sort(l1);
        let type1 = b.sort(l2);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let bool_c = b.cnst(bool_n, &[]);
        let btrue_c = b.cnst(btrue_n, &[]);

        let nat_n = b.name(&["Nat"]);
        b.push_decl(Decl::Definition {
            name: nat_n,
            level_params: Box::new([]),
            ty: type1,
            val: type0,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nat_n]),
        });
        let nat_c = b.cnst(nat_n, &[]);
        let fam_n = b.name(&["Fam"]);
        let fam_mk_n = b.name(&["Fam", "mk"]);
        let fam_rec_n = b.name(&["Fam", "rec"]);
        let fam_c = b.cnst(fam_n, &[]);
        let fam_mk_c = b.cnst(fam_mk_n, &[]);
        let fam_mot = b.pi(&[b.app(fam_c, &[b.bvar(0)])], sort_u);
        let fam_min = b.app(b.bvar(0), &[b.app(fam_mk_c, &[b.bvar(1)])]);
        let fam_rec_ty = b.pi(
            &[nat_c, fam_mot, fam_min, b.app(fam_c, &[b.bvar(2)])],
            b.app(b.bvar(2), &[b.bvar(0)]),
        );
        let fam_rhs = b.lam(&[nat_c, fam_mot, fam_min], b.bvar(0));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: fam_n,
                level_params: Box::new([]),
                ty: b.pi(&[nat_c], type0),
                num_params: 1,
                num_indices: 0,
                all: Box::new([fam_n]),
                ctors: Box::new([fam_mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: fam_mk_n,
                level_params: Box::new([]),
                ty: b.pi(&[nat_c], b.app(fam_c, &[b.bvar(0)])),
                indep_ind: fam_n,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: fam_rec_n,
                level_params: Box::new([u]),
                ty: fam_rec_ty,
                all: Box::new([fam_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: fam_mk_n,
                    nfields: 0,
                    rhs: fam_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let lhs = b.app(fam_c, &[b.pi(&[bool_c], bool_c)]);
        let rhs = b.app(fam_c, &[b.pi(&[bool_c, bool_c], bool_c)]);
        let h_n = b.name(&["h_fam"]);
        b.push_decl(Decl::Axiom {
            name: h_n,
            level_params: Box::new([]),
            ty: b.app(b.cnst(eq_n, &[l2]), &[type0, lhs, rhs]),
            is_unsafe: false,
        });
        let mot = b.lam(
            &[type0, b.app(b.cnst(eq_n, &[l2]), &[type0, lhs, b.bvar(0)])],
            bool_c,
        );
        let bad = b.app(
            b.cnst(eq_rec_n, &[l1, l2]),
            &[type0, lhs, mot, btrue_c, rhs, b.cnst(h_n, &[])],
        );
        let thm_n = b.name(&["bad_forged_nat_fam"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(b.cnst(eq_n, &[l1]), &[bool_c, bad, btrue_c]),
            val: b.app(b.cnst(eq_refl_n, &[l1]), &[bool_c, btrue_c]),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            "forged `def Nat := Type 0` must never activate Cell::Family K-reduction",
        );
    }

    // Case 6: Universe-polymorphic `Phantom.{0}` vs `Phantom.{1}` inside `Quot.mk`.
    {
        let (b, _, bool_n, btrue_n, true_n, eq_n, eq_refl_n, eq_rec_n, quot_n, quot_mk_n, _) =
            build_base();
        let l0 = LevelId::ZERO;
        let l1 = b.l_succ(l0);
        let l2 = b.l_succ(l1);
        let type0 = b.sort(l1);
        let u = b.name(&["u"]);
        let v = b.name(&["v"]);
        let lu = b.l_param(u);
        let lv = b.l_param(v);
        let sort_v = b.sort(lv);
        let bool_c = b.cnst(bool_n, &[]);
        let btrue_c = b.cnst(btrue_n, &[]);
        let true_c = b.cnst(true_n, &[]);

        let ph_n = b.name(&["Phantom"]);
        let ph_mk_n = b.name(&["Phantom", "mk"]);
        let ph_rec_n = b.name(&["Phantom", "rec"]);
        let ph_u = b.cnst(ph_n, &[lu]);
        let ph_mk_u = b.cnst(ph_mk_n, &[lu]);
        let ph_mot = b.pi(&[ph_u], sort_v);
        let ph_min = b.app(b.bvar(0), &[ph_mk_u]);
        let ph_rec_ty = b.pi(&[ph_mot, ph_min, ph_u], b.app(b.bvar(2), &[b.bvar(0)]));
        let ph_rhs = b.lam(&[ph_mot, ph_min], b.bvar(0));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: ph_n,
                level_params: Box::new([u]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([ph_n]),
                ctors: Box::new([ph_mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ph_mk_n,
                level_params: Box::new([u]),
                ty: ph_u,
                indep_ind: ph_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: ph_rec_n,
                level_params: Box::new([v, u]),
                ty: ph_rec_ty,
                all: Box::new([ph_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: ph_mk_n,
                    nfields: 0,
                    rhs: ph_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let r_n = b.name(&["R6"]);
        b.push_decl(Decl::Definition {
            name: r_n,
            level_params: Box::new([]),
            ty: b.pi(&[type0, type0], b.prop()),
            val: b.lam(&[type0, type0], true_c),
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([r_n]),
        });
        let r_c = b.cnst(r_n, &[]);
        let quot_t = b.app(b.cnst(quot_n, &[l2]), &[type0, r_c]);
        let lhs = b.app(b.cnst(quot_mk_n, &[l2]), &[type0, r_c, b.cnst(ph_n, &[l0])]);
        let rhs = b.app(b.cnst(quot_mk_n, &[l2]), &[type0, r_c, b.cnst(ph_n, &[l1])]);
        let h_n = b.name(&["h6"]);
        b.push_decl(Decl::Axiom {
            name: h_n,
            level_params: Box::new([]),
            ty: b.app(b.cnst(eq_n, &[l2]), &[quot_t, lhs, rhs]),
            is_unsafe: false,
        });
        let mot = b.lam(
            &[
                quot_t,
                b.app(b.cnst(eq_n, &[l2]), &[quot_t, lhs, b.bvar(0)]),
            ],
            bool_c,
        );
        let bad = b.app(
            b.cnst(eq_rec_n, &[l1, l2]),
            &[quot_t, lhs, mot, btrue_c, rhs, b.cnst(h_n, &[])],
        );
        let thm_n = b.name(&["bad_quot_poly_phantom"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(b.cnst(eq_n, &[l1]), &[bool_c, bad, btrue_c]),
            val: b.app(b.cnst(eq_refl_n, &[l1]), &[bool_c, btrue_c]),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            "Quot.mk R Phantom.{0} vs Quot.mk R Phantom.{1} must not K-reduce",
        );
    }
}

#[test]
fn issue327_compute_forged_string_and_lazy_thm_zero_sentinel_soundness() {
    // 1. Forged `String` declaration (plain Axiom instead of canonical inductive) MUST NOT
    //    be accepted even if a closed `LitStr` reaches `compute.rs`.
    {
        let b = Builder::new();
        let (eq_n, eq_refl, _) = b.add_eq();
        let l1 = b.l_succ(LevelId::ZERO);
        let type0 = b.type0();
        let str_n = b.name(&["String"]);
        b.push_decl(Decl::Axiom {
            name: str_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let str_c = b.cnst(str_n, &[]);
        let lit = b.0.borrow_mut().intern_str("forged");
        let thm_n = b.name(&["bad_forged_string_lit"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(b.cnst(eq_n, &[l1]), &[str_c, lit, lit]),
            val: b.app(b.cnst(eq_refl, &[l1]), &[str_c, lit]),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("INVALID_STRING"),
            "forged String axiom must reject string literals",
        );
    }

    // 2. Lazy `DeclKind::Thm` unfolding MUST preserve `Eq.rec` zero-sentinel soundness:
    //    two distinct `Axiom` endpoints wrapped inside `Decl::Theorem` proofs cannot be
    //    falsely equated by K-reduction in `compute.rs`.
    {
        let b = Builder::new();
        let (bool_n, _, btrue_n, _) = b.add_bool();
        let (eq_n, eq_refl_n, eq_rec_n) = b.add_eq();
        let l1 = b.l_succ(LevelId::ZERO);
        let l2 = b.l_succ(l1);
        let prop = b.prop();
        let bool_c = b.cnst(bool_n, &[]);
        let btrue_c = b.cnst(btrue_n, &[]);

        let p_n = b.name(&["P327"]);
        let q_n = b.name(&["Q327"]);
        let p_ax_n = b.name(&["p_ax327"]);
        let q_ax_n = b.name(&["q_ax327"]);
        for nm in [p_n, q_n] {
            b.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }
        let p_c = b.cnst(p_n, &[]);
        let q_c = b.cnst(q_n, &[]);
        b.push_decl(Decl::Axiom {
            name: p_ax_n,
            level_params: Box::new([]),
            ty: p_c,
            is_unsafe: false,
        });
        b.push_decl(Decl::Axiom {
            name: q_ax_n,
            level_params: Box::new([]),
            ty: q_c,
            is_unsafe: false,
        });
        let t_p_n = b.name(&["thm_p327"]);
        let t_q_n = b.name(&["thm_q327"]);
        b.push_decl(Decl::Theorem {
            name: t_p_n,
            level_params: Box::new([]),
            ty: p_c,
            val: b.cnst(p_ax_n, &[]),
            all: Box::new([t_p_n]),
        });
        b.push_decl(Decl::Theorem {
            name: t_q_n,
            level_params: Box::new([]),
            ty: q_c,
            val: b.cnst(q_ax_n, &[]),
            all: Box::new([t_q_n]),
        });
        // `h : Eq.{1} Prop P327 Q327` (false axiom between distinct Props).
        let h_n = b.name(&["h_pq327"]);
        b.push_decl(Decl::Axiom {
            name: h_n,
            level_params: Box::new([]),
            ty: b.app(b.cnst(eq_n, &[l2]), &[b.type0(), p_c, q_c]),
            is_unsafe: false,
        });
        let mot = b.lam(
            &[
                b.type0(),
                b.app(b.cnst(eq_n, &[l2]), &[b.type0(), p_c, b.bvar(0)]),
            ],
            bool_c,
        );
        let bad = b.app(
            b.cnst(eq_rec_n, &[l1, l2]),
            &[b.type0(), p_c, mot, btrue_c, q_c, b.cnst(h_n, &[])],
        );
        let thm_n = b.name(&["bad_eq_rec_zero_sentinel_with_thm"]);
        b.push_decl(Decl::Theorem {
            name: thm_n,
            level_params: Box::new([]),
            ty: b.app(b.cnst(eq_n, &[l1]), &[bool_c, bad, btrue_c]),
            val: b.app(b.cnst(eq_refl_n, &[l1]), &[bool_c, btrue_c]),
            all: Box::new([thm_n]),
        });
        assert_rejected_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            Some("TYPE_MISMATCH"),
            "Eq.rec over opaque Prop endpoints must never falsely K-reduce",
        );
    }

    // 3. Valid `Prop` inductive eliminated into `Bool` via a `Decl::Theorem` proof (`Acc.rec`-style):
    //    `inductive BoxP : Prop | intro (h : True) : BoxP`, `theorem bp : BoxP := BoxP.intro True.intro`,
    //    `BoxP.rec (fun _ => Bool) (fun _ => Bool.true) bp = Bool.true := rfl`.
    {
        let b = Builder::new();
        let (bool_n, _, btrue_n, _) = b.add_bool();
        let (eq_n, eq_refl_n, _) = b.add_eq();
        let l1 = b.l_succ(LevelId::ZERO);
        let u = b.name(&["u"]);
        let lu = b.l_param(u);
        let sort_u = b.sort(lu);
        let prop = b.prop();
        let bool_c = b.cnst(bool_n, &[]);
        let btrue_c = b.cnst(btrue_n, &[]);

        let true_n = b.name(&["True327"]);
        let true_intro_n = b.name(&["True327", "intro"]);
        let true_rec_n = b.name(&["True327", "rec"]);
        let true_c = b.cnst(true_n, &[]);
        let true_intro_c = b.cnst(true_intro_n, &[]);
        let t_mot = b.pi(&[true_c], sort_u);
        let t_min = b.app(b.bvar(0), &[true_intro_c]);
        let t_rec_ty = b.pi(&[t_mot, t_min, true_c], b.app(b.bvar(2), &[b.bvar(0)]));
        let t_rhs = b.lam(&[t_mot, t_min], b.bvar(0));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: true_n,
                level_params: Box::new([]),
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
                level_params: Box::new([]),
                ty: true_c,
                indep_ind: true_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: true_rec_n,
                level_params: Box::new([u]),
                ty: t_rec_ty,
                all: Box::new([true_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: true_intro_n,
                    nfields: 0,
                    rhs: t_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );

        let box_n = b.name(&["BoxP327"]);
        let box_intro_n = b.name(&["BoxP327", "intro"]);
        let box_rec_n = b.name(&["BoxP327", "rec"]);
        let box_c = b.cnst(box_n, &[]);
        let box_intro_c = b.cnst(box_intro_n, &[]);
        let b_mot = b.pi(&[box_c], sort_u);
        let b_min = b.pi(
            &[true_c],
            b.app(b.bvar(1), &[b.app(box_intro_c, &[b.bvar(0)])]),
        );
        let b_rec_ty = b.pi(&[b_mot, b_min, box_c], b.app(b.bvar(2), &[b.bvar(0)]));
        let b_rhs = b.lam(&[b_mot, b_min, true_c], b.app(b.bvar(1), &[b.bvar(0)]));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: box_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([box_n]),
                ctors: Box::new([box_intro_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: box_intro_n,
                level_params: Box::new([]),
                ty: b.pi(&[true_c], box_c),
                indep_ind: box_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: box_rec_n,
                level_params: Box::new([u]),
                ty: b_rec_ty,
                all: Box::new([box_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: box_intro_n,
                    nfields: 1,
                    rhs: b_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        let bp_thm_n = b.name(&["bp_thm327"]);
        b.push_decl(Decl::Theorem {
            name: bp_thm_n,
            level_params: Box::new([]),
            ty: box_c,
            val: b.app(box_intro_c, &[true_intro_c]),
            all: Box::new([bp_thm_n]),
        });
        let elim = b.app(
            b.cnst(box_rec_n, &[l1]),
            &[
                b.lam(&[box_c], bool_c),
                b.lam(&[true_c], btrue_c),
                b.cnst(bp_thm_n, &[]),
            ],
        );
        let ok_thm_n = b.name(&["ok_rec_on_thm_proof"]);
        b.push_decl(Decl::Theorem {
            name: ok_thm_n,
            level_params: Box::new([]),
            ty: b.app(b.cnst(eq_n, &[l1]), &[bool_c, elim, btrue_c]),
            val: b.app(b.cnst(eq_refl_n, &[l1]), &[bool_c, btrue_c]),
            all: Box::new([ok_thm_n]),
        });
        assert_accepted_all_threads(
            &b.finish(),
            CheckPolicy::StrictArena,
            "Prop inductive with 1 Prop field eliminated via Decl::Theorem proof must accept",
        );
    }
}

#[test]
fn m4_ind001_dite_opaque_erasure_cannot_forge_false() {
    // Regression for IND-001 (GitHub #342): `dite` shortcut must never be accepted.
    // A custom 1-ctor `Decidable (p : Prop) | intro (b : Bool) (n : Nat)` combined with
    // `opaque secret : Nat` and `helper` (which discards `h.1` and passes `secret` instead)
    // previously bypassed `verify_branch_def` (opaque erased to `0` in `SYMBOLIC` mode) and
    // `verify_dite_proof_proj_ast` (checked only trailing `Proj(Decidable, 1, BVar(2))`),
    // letting `compute` reduce `dite ... k id id` to `k` while `whnf` reduced it to `secret`.
    let b = Builder::new();
    let false_n = b.add_false();
    let (true_n, true_intro_n) = b.add_true();
    let (eq_n, eq_refl_n, eq_rec_n) = b.add_eq();
    let (bool_n, _, btrue_n, bool_rec_n) = b.add_bool();
    let (nat_n, _, _, nat_rec_n) = b.add_nat();

    let l0 = LevelId::ZERO;
    let l1 = b.l_succ(l0);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);
    let prop = b.prop();
    let type0 = b.type0();
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);
    let b5 = b.bvar(5);
    let b6 = b.bvar(6);

    let false_c = b.cnst(false_n, &[]);
    let true_c = b.cnst(true_n, &[]);
    let true_intro_c = b.cnst(true_intro_n, &[]);
    let bool_c = b.cnst(bool_n, &[]);
    let btrue_c = b.cnst(btrue_n, &[]);
    let nat_c = b.cnst(nat_n, &[]);

    // `inductive Decidable (p : Prop) : Type 0 | intro (b : Bool) (n : Nat) : Decidable p`
    let dec_n = b.name(&["Decidable"]);
    let dec_intro_n = b.name(&["Decidable", "intro"]);
    let dec_rec_n = b.name(&["Decidable", "rec"]);
    let dec_c = b.cnst(dec_n, &[]);
    let dec_intro_c = b.cnst(dec_intro_n, &[]);
    let dec_ty = b.pi(&[prop], type0);
    let dec_intro_ty = b.pi(&[prop, bool_c, nat_c], b.app(dec_c, &[b2]));
    let dec_mot = b.pi(&[b.app(dec_c, &[b0])], sort_u);
    let dec_min = b.pi(
        &[bool_c, nat_c],
        b.app(b2, &[b.app(dec_intro_c, &[b3, b1, b0])]),
    );
    let dec_rec_ty = b.pi(
        &[prop, dec_mot, dec_min, b.app(dec_c, &[b2])],
        b.app(b2, &[b0]),
    );
    let dec_rhs = b.lam(
        &[prop, dec_mot, dec_min, bool_c, nat_c],
        b.app(b2, &[b1, b0]),
    );
    b.push_inductive_block(
        vec![InductiveInfo {
            name: dec_n,
            level_params: Box::new([]),
            ty: dec_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([dec_n]),
            ctors: Box::new([dec_intro_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: dec_intro_n,
            level_params: Box::new([]),
            ty: dec_intro_ty,
            indep_ind: dec_n,
            cidx: 0,
            num_params: 1,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: dec_rec_n,
            level_params: Box::new([u]),
            ty: dec_rec_ty,
            all: Box::new([dec_n]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: dec_intro_n,
                nfields: 2,
                rhs: dec_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `opaque secret : Nat := 42`
    let secret_n = b.name(&["secret"]);
    let secret_c = b.cnst(secret_n, &[]);
    b.push_decl(Decl::Opaque {
        name: secret_n,
        level_params: Box::new([]),
        ty: nat_c,
        val: b.nat_u64(42),
        is_unsafe: false,
        all: Box::new([secret_n]),
    });

    // `def helper (α : Type 0) (c : Prop) (h : Decidable c) (t e : Nat -> α) (_ : Nat) : α :=
    //    Bool.rec (fun _ => α) (e secret) (t secret) h.0`
    let helper_n = b.name(&["helper"]);
    let helper_c = b.cnst(helper_n, &[]);
    let helper_doms = [
        type0,
        prop,
        b.app(dec_c, &[b0]),
        b.pi(&[nat_c], b3),
        b.pi(&[nat_c], b4),
        nat_c,
    ];
    let helper_ty = b.pi(&helper_doms, b5);
    let helper_val = b.lam(
        &helper_doms,
        b.app(
            b.cnst(bool_rec_n, &[l1]),
            &[
                b.lam(&[bool_c], b6),
                b.app(b1, &[secret_c]),
                b.app(b2, &[secret_c]),
                b.proj(dec_n, 0, b3),
            ],
        ),
    );
    b.push_decl(Decl::Definition {
        name: helper_n,
        level_params: Box::new([]),
        ty: helper_ty,
        val: helper_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([helper_n]),
    });

    // `def dite (α : Type 0) (c : Prop) (h : Decidable c) (t e : Nat -> α) : α :=
    //    helper α c h t e h.1`
    let dite_n = b.name(&["dite"]);
    let dite_c = b.cnst(dite_n, &[]);
    let dite_doms = [
        type0,
        prop,
        b.app(dec_c, &[b0]),
        b.pi(&[nat_c], b3),
        b.pi(&[nat_c], b4),
    ];
    let dite_ty = b.pi(&dite_doms, b4);
    let dite_val = b.lam(
        &dite_doms,
        b.app(helper_c, &[b4, b3, b2, b1, b0, b.proj(dec_n, 1, b2)]),
    );
    b.push_decl(Decl::Definition {
        name: dite_n,
        level_params: Box::new([]),
        ty: dite_ty,
        val: dite_val,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([dite_n]),
    });

    // `is_zero n : Prop := Nat.rec.{1} (fun _ => Prop) True (fun _ _ => False) n`
    let is_zero_n = b.name(&["is_zero"]);
    let is_zero_c = b.cnst(is_zero_n, &[]);
    b.push_decl(Decl::Definition {
        name: is_zero_n,
        level_params: Box::new([]),
        ty: b.pi(&[nat_c], prop),
        val: b.lam(
            &[nat_c],
            b.app(
                b.cnst(nat_rec_n, &[l1]),
                &[
                    b.lam(&[nat_c], prop),
                    true_c,
                    b.lam(&[nat_c, prop], false_c),
                    b0,
                ],
            ),
        ),
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([is_zero_n]),
    });

    let id_nat = b.lam(&[nat_c], b0);
    let call = |k: u64| {
        b.app(
            dite_c,
            &[
                nat_c,
                true_c,
                b.app(dec_intro_c, &[true_c, btrue_c, b.nat_u64(k)]),
                id_nat,
                id_nat,
            ],
        )
    };
    let n0 = b.nat_u64(0);
    let n1 = b.nat_u64(1);
    let call0 = call(0);
    let call1 = call(1);
    let eq_nat = |x: ExprId, y: ExprId| b.app(b.cnst(eq_n, &[l1]), &[nat_c, x, y]);
    let refl_nat = |x: ExprId| b.app(b.cnst(eq_refl_n, &[l1]), &[nat_c, x]);

    // `h0 : 0 = call 0`, `h01 : call 0 = call 1`, `h1 : call 1 = 1`
    let h0_n = b.name(&["h0"]);
    b.push_decl(Decl::Theorem {
        name: h0_n,
        level_params: Box::new([]),
        ty: eq_nat(n0, call0),
        val: refl_nat(n0),
        all: Box::new([h0_n]),
    });
    let h01_n = b.name(&["h01"]);
    b.push_decl(Decl::Theorem {
        name: h01_n,
        level_params: Box::new([]),
        ty: eq_nat(call0, call1),
        val: refl_nat(secret_c),
        all: Box::new([h01_n]),
    });
    let h1_n = b.name(&["h1"]);
    b.push_decl(Decl::Theorem {
        name: h1_n,
        level_params: Box::new([]),
        ty: eq_nat(call1, n1),
        val: refl_nat(n1),
        all: Box::new([h1_n]),
    });

    let rewrite = |from: ExprId, to: ExprId, pf: ExprId, eq_pf: ExprId| {
        let mot = b.lam(&[nat_c, eq_nat(from, b0)], b.app(is_zero_c, &[b1]));
        b.app(
            b.cnst(eq_rec_n, &[l0, l1]),
            &[nat_c, from, mot, pf, to, eq_pf],
        )
    };
    let p1 = rewrite(n0, call0, true_intro_c, b.cnst(h0_n, &[]));
    let p2 = rewrite(call0, call1, p1, b.cnst(h01_n, &[]));
    let bad_false = rewrite(call1, n1, p2, b.cnst(h1_n, &[]));
    let bad_n = b.name(&["bad_false"]);
    b.push_decl(Decl::Theorem {
        name: bad_n,
        level_params: Box::new([]),
        ty: false_c,
        val: bad_false,
        all: Box::new([bad_n]),
    });

    assert_rejected_all_threads(
        &b.finish(),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "IND-001: custom dite with opaque erasure must never forge False",
    );
}

#[test]
fn m4_ind001_reversed_list_cons_length_cannot_forge_false() {
    // Regression for IND-001 (GitHub #342): `List.brecOn` / `List.length` shortcuts must never
    // be accepted. Reversing `List.cons (tl : List α) (h : α)` previously passed
    // `ensure_verified_list_brec_on` Probe 2 (which called `minor_cons` directly without checking
    // `cons` field order), while `Need::Length` hardcoded following field 1 (`h`), making
    // `compute` return `1` while `whnf` returned `2` on `[[], []]`.
    let b = Builder::new();
    let false_n = b.add_false();
    let (true_n, true_intro_n) = b.add_true();
    let (eq_n, eq_refl_n, eq_rec_n) = b.add_eq();
    let (nat_n, _, nat_succ_n, nat_rec_n) = b.add_nat();

    let l0 = LevelId::ZERO;
    let l1 = b.l_succ(l0);
    let l2 = b.l_succ(l1);
    let u = b.name(&["u"]);
    let lu = b.l_param(u);
    let sort_u = b.sort(lu);
    let prop = b.prop();
    let type0 = b.type0();
    let b0 = b.bvar(0);
    let b1 = b.bvar(1);
    let b2 = b.bvar(2);
    let b3 = b.bvar(3);
    let b4 = b.bvar(4);
    let b5 = b.bvar(5);
    let b6 = b.bvar(6);

    let false_c = b.cnst(false_n, &[]);
    let true_c = b.cnst(true_n, &[]);
    let true_intro_c = b.cnst(true_intro_n, &[]);
    let nat_c = b.cnst(nat_n, &[]);
    let succ_c = b.cnst(nat_succ_n, &[]);

    // `inductive PUnit : Type 0 | unit : PUnit`
    let punit_n = b.name(&["PUnit"]);
    let punit_u_n = b.name(&["PUnit", "unit"]);
    let punit_rec_n = b.name(&["PUnit", "rec"]);
    let punit_c = b.cnst(punit_n, &[]);
    let punit_u_c = b.cnst(punit_u_n, &[]);
    let pu_mot = b.pi(&[punit_c], sort_u);
    let pu_min = b.app(b0, &[punit_u_c]);
    let pu_rec_ty = b.pi(&[pu_mot, pu_min, punit_c], b.app(b2, &[b0]));
    let pu_rhs = b.lam(&[pu_mot, pu_min], b0);
    b.push_inductive_block(
        vec![InductiveInfo {
            name: punit_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([punit_n]),
            ctors: Box::new([punit_u_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: punit_u_n,
            level_params: Box::new([]),
            ty: punit_c,
            indep_ind: punit_n,
            cidx: 0,
            num_params: 0,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: punit_rec_n,
            level_params: Box::new([u]),
            ty: pu_rec_ty,
            all: Box::new([punit_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: punit_u_n,
                nfields: 0,
                rhs: pu_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `inductive PProd (α β : Type 0) : Type 0 | mk (fst : α) (snd : β) : PProd α β`
    let pprod_n = b.name(&["PProd"]);
    let pprod_mk_n = b.name(&["PProd", "mk"]);
    let pprod_rec_n = b.name(&["PProd", "rec"]);
    let pprod_c = b.cnst(pprod_n, &[]);
    let pprod_mk_c = b.cnst(pprod_mk_n, &[]);
    let pp_ty = b.pi(&[type0, type0], type0);
    let pp_mk_ty = b.pi(&[type0, type0, b1, b1], b.app(pprod_c, &[b3, b2]));
    let pp_mot = b.pi(&[b.app(pprod_c, &[b1, b0])], sort_u);
    let pp_min = b.pi(
        &[b2, b2],
        b.app(b2, &[b.app(pprod_mk_c, &[b4, b3, b1, b0])]),
    );
    let pp_rec_ty = b.pi(
        &[type0, type0, pp_mot, pp_min, b.app(pprod_c, &[b3, b2])],
        b.app(b2, &[b0]),
    );
    let pp_rhs = b.lam(
        &[type0, type0, pp_mot, pp_min, b3, b3],
        b.app(b2, &[b1, b0]),
    );
    b.push_inductive_block(
        vec![InductiveInfo {
            name: pprod_n,
            level_params: Box::new([]),
            ty: pp_ty,
            num_params: 2,
            num_indices: 0,
            all: Box::new([pprod_n]),
            ctors: Box::new([pprod_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: pprod_mk_n,
            level_params: Box::new([]),
            ty: pp_mk_ty,
            indep_ind: pprod_n,
            cidx: 0,
            num_params: 2,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: pprod_rec_n,
            level_params: Box::new([u]),
            ty: pp_rec_ty,
            all: Box::new([pprod_n]),
            num_params: 2,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: pprod_mk_n,
                nfields: 2,
                rhs: pp_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `inductive List (α : Type 0) : Type 0 | nil : List α | cons (tl : List α) (h : α) : List α`
    let list_n = b.name(&["List"]);
    let nil_n = b.name(&["List", "nil"]);
    let cons_n = b.name(&["List", "cons"]);
    let list_rec_n = b.name(&["List", "rec"]);
    let list_c = b.cnst(list_n, &[]);
    let nil_c = b.cnst(nil_n, &[]);
    let cons_c = b.cnst(cons_n, &[]);
    let list_of = |a: ExprId| b.app(list_c, &[a]);
    let list_ty = b.pi(&[type0], type0);
    let nil_ty = b.pi(&[type0], list_of(b0));
    let cons_ty = b.pi(&[type0, list_of(b0), b1], list_of(b2));
    let l_mot = b.pi(&[list_of(b0)], sort_u);
    let l_mnil = b.app(b0, &[b.app(nil_c, &[b1])]);
    let l_mcons = b.pi(
        &[list_of(b2), b3, b.app(b3, &[b1])],
        b.app(b4, &[b.app(cons_c, &[b5, b2, b1])]),
    );
    let l_rec_ty = b.pi(
        &[type0, l_mot, l_mnil, l_mcons, list_of(b3)],
        b.app(b3, &[b0]),
    );
    let l_rhs_nil = b.lam(&[type0, l_mot, l_mnil, l_mcons], b1);
    let l_rhs_cons = b.lam(
        &[type0, l_mot, l_mnil, l_mcons, list_of(b3), b4],
        b.app(
            b2,
            &[
                b1,
                b0,
                b.app(b.cnst(list_rec_n, &[lu]), &[b5, b4, b3, b2, b1]),
            ],
        ),
    );
    b.push_inductive_block(
        vec![InductiveInfo {
            name: list_n,
            level_params: Box::new([]),
            ty: list_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([list_n]),
            ctors: Box::new([nil_n, cons_n]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: nil_n,
                level_params: Box::new([]),
                ty: nil_ty,
                indep_ind: list_n,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: cons_n,
                level_params: Box::new([]),
                ty: cons_ty,
                indep_ind: list_n,
                cidx: 1,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: list_rec_n,
            level_params: Box::new([u]),
            ty: l_rec_ty,
            all: Box::new([list_n]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: nil_n,
                    nfields: 0,
                    rhs: l_rhs_nil,
                },
                RecursorRule {
                    ctor: cons_n,
                    nfields: 2,
                    rhs: l_rhs_cons,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `def List.below (α : Type 0) (motive : List α -> Type 0) (t : List α) : Type 0`
    let below_n = b.name(&["List", "below"]);
    let below_c = b.cnst(below_n, &[]);
    let mot_t0 = b.pi(&[list_of(b0)], type0);
    let below_doms = [type0, mot_t0, list_of(b1)];
    let below_val = b.lam(
        &below_doms,
        b.app(
            b.cnst(list_rec_n, &[l2]),
            &[
                b2,
                b.lam(&[list_of(b2)], type0),
                punit_c,
                b.lam(
                    &[list_of(b2), b3, type0],
                    b.app(pprod_c, &[b.app(b4, &[b2]), b0]),
                ),
                b0,
            ],
        ),
    );
    b.push_decl(Decl::Definition {
        name: below_n,
        level_params: Box::new([]),
        ty: b.pi(&below_doms, type0),
        val: below_val,
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([below_n]),
    });

    // `def List.brecOn (α : Type 0) (motive : List α -> Type 0) (t : List α)
    //    (F : (l : List α) -> List.below α motive l -> motive l) : motive t`
    let brec_n = b.name(&["List", "brecOn"]);
    let brec_c = b.cnst(brec_n, &[]);
    let f_ty = b.pi(
        &[list_of(b2), b.app(below_c, &[b3, b2, b0])],
        b.app(b3, &[b1]),
    );
    let brec_doms = [type0, mot_t0, list_of(b1), f_ty];
    let rec_mot = b.lam(
        &[list_of(b3)],
        b.app(pprod_c, &[b.app(b3, &[b0]), b.app(below_c, &[b4, b3, b0])]),
    );
    let nil3 = b.app(nil_c, &[b3]);
    let rec_nil = b.app(
        pprod_mk_c,
        &[
            b.app(b2, &[nil3]),
            punit_c,
            b.app(b0, &[nil3, punit_u_c]),
            punit_u_c,
        ],
    );
    let ih_ty = b.app(pprod_c, &[b.app(b4, &[b1]), b.app(below_c, &[b5, b4, b1])]);
    let cons_tl_h = b.app(cons_c, &[b6, b2, b1]);
    let rec_cons = b.lam(
        &[list_of(b3), b4, ih_ty],
        b.app(
            pprod_mk_c,
            &[
                b.app(b5, &[cons_tl_h]),
                b.app(pprod_c, &[b.app(b5, &[b2]), b.app(below_c, &[b6, b5, b2])]),
                b.app(b3, &[cons_tl_h, b0]),
                b0,
            ],
        ),
    );
    let brec_val = b.lam(
        &brec_doms,
        b.proj(
            pprod_n,
            0,
            b.app(
                b.cnst(list_rec_n, &[l1]),
                &[b3, rec_mot, rec_nil, rec_cons, b1],
            ),
        ),
    );
    b.push_decl(Decl::Definition {
        name: brec_n,
        level_params: Box::new([]),
        ty: b.pi(&brec_doms, b.app(b2, &[b1])),
        val: brec_val,
        hints: ReducibilityHints::Regular(2),
        safety: DefinitionSafety::Safe,
        all: Box::new([brec_n]),
    });

    // `def List.length (α : Type 0) (xs : List α) : Nat`
    let len_n = b.name(&["List", "length"]);
    let len_c = b.cnst(len_n, &[]);
    let const_nat_mot = |a: ExprId| b.lam(&[list_of(a)], nat_c);
    let step_rec_mot = b.lam(
        &[list_of(b3)],
        b.pi(&[b.app(below_c, &[b4, const_nat_mot(b4), b0])], nat_c),
    );
    let step_nil = b.lam(&[punit_c], b.nat_u64(0));
    let step_cons = b.lam(
        &[
            list_of(b3),
            b4,
            b.pi(&[b.app(below_c, &[b5, const_nat_mot(b5), b1])], nat_c),
            b.app(
                pprod_c,
                &[nat_c, b.app(below_c, &[b6, const_nat_mot(b6), b2])],
            ),
        ],
        b.app(succ_c, &[b.proj(pprod_n, 0, b0)]),
    );
    let step = b.lam(
        &[list_of(b1), b.app(below_c, &[b2, const_nat_mot(b2), b0])],
        b.app(
            b.cnst(list_rec_n, &[l1]),
            &[b3, step_rec_mot, step_nil, step_cons, b1, b0],
        ),
    );
    let len_doms = [type0, list_of(b0)];
    let len_val = b.lam(&len_doms, b.app(brec_c, &[b1, const_nat_mot(b1), b0, step]));
    b.push_decl(Decl::Definition {
        name: len_n,
        level_params: Box::new([]),
        ty: b.pi(&len_doms, nat_c),
        val: len_val,
        hints: ReducibilityHints::Regular(3),
        safety: DefinitionSafety::Safe,
        all: Box::new([len_n]),
    });

    // `is_two n : Prop` (`True` iff `n >= 2`, `False` for `0` and `1`)
    let is_two_n = b.name(&["is_two"]);
    let is_two_c = b.cnst(is_two_n, &[]);
    let ge1 = b.app(
        b.cnst(nat_rec_n, &[l1]),
        &[
            b.lam(&[nat_c], prop),
            false_c,
            b.lam(&[nat_c, prop], true_c),
            b1,
        ],
    );
    b.push_decl(Decl::Definition {
        name: is_two_n,
        level_params: Box::new([]),
        ty: b.pi(&[nat_c], prop),
        val: b.lam(
            &[nat_c],
            b.app(
                b.cnst(nat_rec_n, &[l1]),
                &[
                    b.lam(&[nat_c], prop),
                    false_c,
                    b.lam(&[nat_c, prop], ge1),
                    b0,
                ],
            ),
        ),
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([is_two_n]),
    });

    // `xs : List (List Nat) := cons (cons nil (nil Nat)) (nil Nat)`
    // True length (following field 0 `tl`) is 2; buggy `Need::Length` (field 1 `h`) returned 1.
    let ln = list_of(nat_c);
    let nil_nat = b.app(nil_c, &[nat_c]);
    let nil_ln = b.app(nil_c, &[ln]);
    let xs1 = b.app(cons_c, &[ln, nil_ln, nil_nat]);
    let xs2 = b.app(cons_c, &[ln, xs1, nil_nat]);
    let len_xs2 = b.app(len_c, &[ln, xs2]);
    let n1 = b.nat_u64(1);
    let eq_nat = |x: ExprId, y: ExprId| b.app(b.cnst(eq_n, &[l1]), &[nat_c, x, y]);

    let h_two_n = b.name(&["h_true_len_two"]);
    b.push_decl(Decl::Theorem {
        name: h_two_n,
        level_params: Box::new([]),
        ty: b.app(is_two_c, &[len_xs2]),
        val: true_intro_c,
        all: Box::new([h_two_n]),
    });
    let h_bad_n = b.name(&["h_bad_len"]);
    b.push_decl(Decl::Theorem {
        name: h_bad_n,
        level_params: Box::new([]),
        ty: eq_nat(len_xs2, n1),
        val: b.app(b.cnst(eq_refl_n, &[l1]), &[nat_c, n1]),
        all: Box::new([h_bad_n]),
    });
    let bad_n = b.name(&["bad_false"]);
    let mot = b.lam(&[nat_c, eq_nat(len_xs2, b0)], b.app(is_two_c, &[b1]));
    b.push_decl(Decl::Theorem {
        name: bad_n,
        level_params: Box::new([]),
        ty: false_c,
        val: b.app(
            b.cnst(eq_rec_n, &[l0, l1]),
            &[
                nat_c,
                len_xs2,
                mot,
                b.cnst(h_two_n, &[]),
                n1,
                b.cnst(h_bad_n, &[]),
            ],
        ),
        all: Box::new([bad_n]),
    });

    assert_rejected_all_threads(
        &b.finish(),
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "IND-001: reversed List.cons must never let List.length shortcut forge False",
    );
}

#[test]
fn m4_issue423_default_prim_cert_across_all_entrypoints_and_benign_fallback() {
    use fast_lean_kernel::kernel::{check_arena_v2_consuming, check_direct_program, V2Session};
    use fast_lean_kernel::parse::ndjson::parse_ndjson_direct;
    use fast_lean_kernel::snapshot::{
        decode_snapshot_bytes, encode_snapshot_bytes, SnapshotSaveOptions,
    };

    // Build a forged `def Nat.add _ _ := 0` arena with:
    // - benign base: `zero_eq_add_one : ∀ x, Eq Nat 0 (Nat.add x 1)` (valid by delta unfolding!)
    // - evil theorem: `evil : False` (only typechecked if native `Nat.add 1 1 = 2` wrongly fires!)
    let build_forged = |include_evil: bool| -> (GlobalArena, String) {
        let benign_ndjson = concat!(
            "{\"meta\":{\"format\":{\"version\":\"3.1.0\"}}}\n",
            "{\"in\":1,\"str\":{\"pre\":0,\"str\":\"False\"}}\n",
            "{\"in\":2,\"str\":{\"pre\":1,\"str\":\"rec\"}}\n",
            "{\"in\":3,\"str\":{\"pre\":0,\"str\":\"True\"}}\n",
            "{\"in\":4,\"str\":{\"pre\":3,\"str\":\"intro\"}}\n",
            "{\"in\":5,\"str\":{\"pre\":3,\"str\":\"rec\"}}\n",
            "{\"in\":6,\"str\":{\"pre\":0,\"str\":\"Eq\"}}\n",
            "{\"in\":7,\"str\":{\"pre\":6,\"str\":\"refl\"}}\n",
            "{\"in\":8,\"str\":{\"pre\":6,\"str\":\"rec\"}}\n",
            "{\"in\":9,\"str\":{\"pre\":0,\"str\":\"Nat\"}}\n",
            "{\"in\":10,\"str\":{\"pre\":9,\"str\":\"zero\"}}\n",
            "{\"in\":11,\"str\":{\"pre\":9,\"str\":\"succ\"}}\n",
            "{\"in\":12,\"str\":{\"pre\":9,\"str\":\"rec\"}}\n",
            "{\"in\":13,\"str\":{\"pre\":9,\"str\":\"add\"}}\n",
            "{\"in\":14,\"str\":{\"pre\":0,\"str\":\"isZero\"}}\n",
            "{\"in\":15,\"str\":{\"pre\":0,\"str\":\"zero_eq_add_one\"}}\n",
            "{\"in\":16,\"str\":{\"pre\":0,\"str\":\"evil\"}}\n",
            "{\"in\":17,\"str\":{\"pre\":0,\"str\":\"u\"}}\n",
            "{\"in\":18,\"str\":{\"pre\":0,\"str\":\"u_1\"}}\n",
            "{\"il\":1,\"succ\":0}\n",
            "{\"il\":2,\"param\":17}\n",
            "{\"il\":3,\"param\":18}\n",
            "{\"ie\":0,\"sort\":0}\n",
            "{\"ie\":1,\"sort\":1}\n",
            "{\"ie\":2,\"sort\":2}\n",
            "{\"ie\":3,\"sort\":3}\n",
            "{\"ie\":4,\"bvar\":0}\n",
            "{\"ie\":5,\"bvar\":1}\n",
            "{\"ie\":6,\"bvar\":2}\n",
            "{\"ie\":7,\"bvar\":3}\n",
            "{\"ie\":8,\"bvar\":4}\n",
            "{\"ie\":9,\"const\":{\"name\":1,\"us\":[]}}\n",
            "{\"ie\":10,\"forallE\":{\"name\":0,\"type\":9,\"body\":2,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":11,\"app\":{\"fn\":5,\"arg\":4}}\n",
            "{\"ie\":12,\"forallE\":{\"name\":0,\"type\":9,\"body\":11,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":13,\"forallE\":{\"name\":0,\"type\":10,\"body\":12,\"binderInfo\":\"default\"}}\n",
            "{\"inductive\":{\"types\":[{\"name\":1,\"levelParams\":[],\"type\":0,\"numParams\":0,\"numIndices\":0,\"all\":[1],\"ctors\":[],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[],\"recs\":[{\"name\":2,\"levelParams\":[17],\"type\":13,\"all\":[1],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":0,\"rules\":[],\"k\":false,\"isUnsafe\":false}]}}\n",
            "{\"ie\":14,\"const\":{\"name\":3,\"us\":[]}}\n",
            "{\"ie\":15,\"const\":{\"name\":4,\"us\":[]}}\n",
            "{\"ie\":16,\"forallE\":{\"name\":0,\"type\":14,\"body\":2,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":17,\"app\":{\"fn\":4,\"arg\":15}}\n",
            "{\"ie\":18,\"app\":{\"fn\":6,\"arg\":4}}\n",
            "{\"ie\":19,\"forallE\":{\"name\":0,\"type\":14,\"body\":18,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":20,\"forallE\":{\"name\":0,\"type\":17,\"body\":19,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":21,\"forallE\":{\"name\":0,\"type\":16,\"body\":20,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":22,\"lam\":{\"name\":0,\"type\":17,\"body\":4,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":23,\"lam\":{\"name\":0,\"type\":16,\"body\":22,\"binderInfo\":\"default\"}}\n",
            "{\"inductive\":{\"types\":[{\"name\":3,\"levelParams\":[],\"type\":0,\"numParams\":0,\"numIndices\":0,\"all\":[3],\"ctors\":[4],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[{\"name\":4,\"levelParams\":[],\"type\":14,\"induct\":3,\"cidx\":0,\"numParams\":0,\"numFields\":0,\"isUnsafe\":false}],\"recs\":[{\"name\":5,\"levelParams\":[17],\"type\":21,\"all\":[3],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":1,\"rules\":[{\"ctor\":4,\"nfields\":0,\"rhs\":23}],\"k\":true,\"isUnsafe\":false}]}}\n",
            "{\"ie\":24,\"const\":{\"name\":6,\"us\":[2]}}\n",
            "{\"ie\":25,\"const\":{\"name\":7,\"us\":[2]}}\n",
            "{\"ie\":26,\"forallE\":{\"name\":0,\"type\":5,\"body\":0,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":27,\"forallE\":{\"name\":0,\"type\":4,\"body\":26,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":28,\"forallE\":{\"name\":0,\"type\":2,\"body\":27,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":29,\"app\":{\"fn\":24,\"arg\":5}}\n",
            "{\"ie\":30,\"app\":{\"fn\":29,\"arg\":4}}\n",
            "{\"ie\":31,\"app\":{\"fn\":30,\"arg\":4}}\n",
            "{\"ie\":32,\"forallE\":{\"name\":0,\"type\":4,\"body\":31,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":33,\"forallE\":{\"name\":0,\"type\":2,\"body\":32,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":34,\"app\":{\"fn\":24,\"arg\":6}}\n",
            "{\"ie\":35,\"app\":{\"fn\":34,\"arg\":5}}\n",
            "{\"ie\":36,\"app\":{\"fn\":35,\"arg\":4}}\n",
            "{\"ie\":37,\"forallE\":{\"name\":0,\"type\":36,\"body\":3,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":38,\"forallE\":{\"name\":0,\"type\":5,\"body\":37,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":39,\"app\":{\"fn\":25,\"arg\":6}}\n",
            "{\"ie\":40,\"app\":{\"fn\":39,\"arg\":5}}\n",
            "{\"ie\":41,\"app\":{\"fn\":4,\"arg\":5}}\n",
            "{\"ie\":42,\"app\":{\"fn\":41,\"arg\":40}}\n",
            "{\"ie\":43,\"app\":{\"fn\":24,\"arg\":8}}\n",
            "{\"ie\":44,\"app\":{\"fn\":43,\"arg\":7}}\n",
            "{\"ie\":45,\"app\":{\"fn\":44,\"arg\":4}}\n",
            "{\"ie\":46,\"app\":{\"fn\":7,\"arg\":5}}\n",
            "{\"ie\":47,\"app\":{\"fn\":46,\"arg\":4}}\n",
            "{\"ie\":48,\"forallE\":{\"name\":0,\"type\":45,\"body\":47,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":49,\"forallE\":{\"name\":0,\"type\":7,\"body\":48,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":50,\"forallE\":{\"name\":0,\"type\":42,\"body\":49,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":51,\"forallE\":{\"name\":0,\"type\":38,\"body\":50,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":52,\"forallE\":{\"name\":0,\"type\":4,\"body\":51,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":53,\"forallE\":{\"name\":0,\"type\":2,\"body\":52,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":54,\"lam\":{\"name\":0,\"type\":42,\"body\":4,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":55,\"lam\":{\"name\":0,\"type\":38,\"body\":54,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":56,\"lam\":{\"name\":0,\"type\":4,\"body\":55,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":57,\"lam\":{\"name\":0,\"type\":2,\"body\":56,\"binderInfo\":\"default\"}}\n",
            "{\"inductive\":{\"types\":[{\"name\":6,\"levelParams\":[17],\"type\":28,\"numParams\":2,\"numIndices\":1,\"all\":[6],\"ctors\":[7],\"numNested\":0,\"isRec\":false,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[{\"name\":7,\"levelParams\":[17],\"type\":33,\"induct\":6,\"cidx\":0,\"numParams\":2,\"numFields\":0,\"isUnsafe\":false}],\"recs\":[{\"name\":8,\"levelParams\":[18,17],\"type\":53,\"all\":[6],\"numParams\":2,\"numIndices\":1,\"numMotives\":1,\"numMinors\":1,\"rules\":[{\"ctor\":7,\"nfields\":0,\"rhs\":57}],\"k\":true,\"isUnsafe\":false}]}}\n",
            "{\"ie\":58,\"const\":{\"name\":9,\"us\":[]}}\n",
            "{\"ie\":59,\"const\":{\"name\":10,\"us\":[]}}\n",
            "{\"ie\":60,\"const\":{\"name\":11,\"us\":[]}}\n",
            "{\"ie\":61,\"const\":{\"name\":12,\"us\":[2]}}\n",
            "{\"ie\":62,\"forallE\":{\"name\":0,\"type\":58,\"body\":58,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":63,\"forallE\":{\"name\":0,\"type\":58,\"body\":2,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":64,\"app\":{\"fn\":4,\"arg\":59}}\n",
            "{\"ie\":65,\"app\":{\"fn\":6,\"arg\":4}}\n",
            "{\"ie\":66,\"app\":{\"fn\":60,\"arg\":5}}\n",
            "{\"ie\":67,\"app\":{\"fn\":7,\"arg\":66}}\n",
            "{\"ie\":68,\"forallE\":{\"name\":0,\"type\":65,\"body\":67,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":69,\"forallE\":{\"name\":0,\"type\":58,\"body\":68,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":70,\"app\":{\"fn\":7,\"arg\":4}}\n",
            "{\"ie\":71,\"forallE\":{\"name\":0,\"type\":58,\"body\":70,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":72,\"forallE\":{\"name\":0,\"type\":69,\"body\":71,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":73,\"forallE\":{\"name\":0,\"type\":64,\"body\":72,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":74,\"forallE\":{\"name\":0,\"type\":63,\"body\":73,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":75,\"lam\":{\"name\":0,\"type\":69,\"body\":5,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":76,\"lam\":{\"name\":0,\"type\":64,\"body\":75,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":77,\"lam\":{\"name\":0,\"type\":63,\"body\":76,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":78,\"app\":{\"fn\":61,\"arg\":7}}\n",
            "{\"ie\":79,\"app\":{\"fn\":78,\"arg\":6}}\n",
            "{\"ie\":80,\"app\":{\"fn\":79,\"arg\":5}}\n",
            "{\"ie\":81,\"app\":{\"fn\":80,\"arg\":4}}\n",
            "{\"ie\":82,\"app\":{\"fn\":5,\"arg\":4}}\n",
            "{\"ie\":83,\"app\":{\"fn\":82,\"arg\":81}}\n",
            "{\"ie\":84,\"lam\":{\"name\":0,\"type\":58,\"body\":83,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":85,\"lam\":{\"name\":0,\"type\":69,\"body\":84,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":86,\"lam\":{\"name\":0,\"type\":64,\"body\":85,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":87,\"lam\":{\"name\":0,\"type\":63,\"body\":86,\"binderInfo\":\"default\"}}\n",
            "{\"inductive\":{\"types\":[{\"name\":9,\"levelParams\":[],\"type\":1,\"numParams\":0,\"numIndices\":0,\"all\":[9],\"ctors\":[10,11],\"numNested\":0,\"isRec\":true,\"isUnsafe\":false,\"isReflexive\":false}],\"ctors\":[{\"name\":10,\"levelParams\":[],\"type\":58,\"induct\":9,\"cidx\":0,\"numParams\":0,\"numFields\":0,\"isUnsafe\":false},{\"name\":11,\"levelParams\":[],\"type\":62,\"induct\":9,\"cidx\":1,\"numParams\":0,\"numFields\":1,\"isUnsafe\":false}],\"recs\":[{\"name\":12,\"levelParams\":[17],\"type\":74,\"all\":[9],\"numParams\":0,\"numIndices\":0,\"numMotives\":1,\"numMinors\":2,\"rules\":[{\"ctor\":10,\"nfields\":0,\"rhs\":77},{\"ctor\":11,\"nfields\":1,\"rhs\":87}],\"k\":false,\"isUnsafe\":false}]}}\n",
            "{\"ie\":88,\"forallE\":{\"name\":0,\"type\":58,\"body\":62,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":89,\"lam\":{\"name\":0,\"type\":58,\"body\":59,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":90,\"lam\":{\"name\":0,\"type\":58,\"body\":89,\"binderInfo\":\"default\"}}\n",
            "{\"def\":{\"name\":13,\"levelParams\":[],\"type\":88,\"value\":90,\"hints\":{\"regular\":1},\"safety\":\"safe\",\"all\":[13]}}\n",
            "{\"ie\":91,\"const\":{\"name\":12,\"us\":[1]}}\n",
            "{\"ie\":92,\"forallE\":{\"name\":0,\"type\":58,\"body\":0,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":93,\"lam\":{\"name\":0,\"type\":58,\"body\":0,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":94,\"lam\":{\"name\":0,\"type\":0,\"body\":9,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":95,\"lam\":{\"name\":0,\"type\":58,\"body\":94,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":96,\"app\":{\"fn\":91,\"arg\":93}}\n",
            "{\"ie\":97,\"app\":{\"fn\":96,\"arg\":14}}\n",
            "{\"ie\":98,\"app\":{\"fn\":97,\"arg\":95}}\n",
            "{\"ie\":99,\"app\":{\"fn\":98,\"arg\":4}}\n",
            "{\"ie\":100,\"lam\":{\"name\":0,\"type\":58,\"body\":99,\"binderInfo\":\"default\"}}\n",
            "{\"def\":{\"name\":14,\"levelParams\":[],\"type\":92,\"value\":100,\"hints\":{\"regular\":2},\"safety\":\"safe\",\"all\":[14]}}\n",
            "{\"ie\":101,\"const\":{\"name\":6,\"us\":[1]}}\n",
            "{\"ie\":102,\"const\":{\"name\":7,\"us\":[1]}}\n",
            "{\"ie\":103,\"const\":{\"name\":13,\"us\":[]}}\n",
            "{\"ie\":104,\"natVal\":\"0\"}\n",
            "{\"ie\":105,\"natVal\":\"1\"}\n",
            "{\"ie\":106,\"natVal\":\"2\"}\n",
            "{\"ie\":107,\"app\":{\"fn\":103,\"arg\":4}}\n",
            "{\"ie\":108,\"app\":{\"fn\":107,\"arg\":105}}\n",
            "{\"ie\":109,\"app\":{\"fn\":101,\"arg\":58}}\n",
            "{\"ie\":110,\"app\":{\"fn\":109,\"arg\":104}}\n",
            "{\"ie\":111,\"app\":{\"fn\":110,\"arg\":108}}\n",
            "{\"ie\":112,\"forallE\":{\"name\":0,\"type\":58,\"body\":111,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":113,\"app\":{\"fn\":102,\"arg\":58}}\n",
            "{\"ie\":114,\"app\":{\"fn\":113,\"arg\":104}}\n",
            "{\"ie\":115,\"lam\":{\"name\":0,\"type\":58,\"body\":114,\"binderInfo\":\"default\"}}\n",
            "{\"thm\":{\"name\":15,\"levelParams\":[],\"type\":112,\"value\":115,\"all\":[15]}}\n",
        );
        let evil_suffix = concat!(
            "{\"ie\":116,\"const\":{\"name\":8,\"us\":[0,1]}}\n",
            "{\"ie\":117,\"const\":{\"name\":14,\"us\":[]}}\n",
            "{\"ie\":118,\"const\":{\"name\":15,\"us\":[]}}\n",
            "{\"ie\":119,\"app\":{\"fn\":110,\"arg\":4}}\n",
            "{\"ie\":120,\"app\":{\"fn\":117,\"arg\":5}}\n",
            "{\"ie\":121,\"lam\":{\"name\":0,\"type\":119,\"body\":120,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":122,\"lam\":{\"name\":0,\"type\":58,\"body\":121,\"binderInfo\":\"default\"}}\n",
            "{\"ie\":123,\"app\":{\"fn\":118,\"arg\":105}}\n",
            "{\"ie\":124,\"app\":{\"fn\":116,\"arg\":58}}\n",
            "{\"ie\":125,\"app\":{\"fn\":124,\"arg\":104}}\n",
            "{\"ie\":126,\"app\":{\"fn\":125,\"arg\":122}}\n",
            "{\"ie\":127,\"app\":{\"fn\":126,\"arg\":15}}\n",
            "{\"ie\":128,\"app\":{\"fn\":127,\"arg\":106}}\n",
            "{\"ie\":129,\"app\":{\"fn\":128,\"arg\":123}}\n",
            "{\"thm\":{\"name\":16,\"levelParams\":[],\"type\":9,\"value\":129,\"all\":[16]}}\n",
        );
        let text = if include_evil {
            format!("{benign_ndjson}{evil_suffix}")
        } else {
            benign_ndjson.to_string()
        };
        let arena = parse_ndjson(text.as_bytes()).expect("parse forged ndjson");
        (arena, text)
    };

    let (benign_arena, benign_text) = build_forged(false);
    let (evil_arena, evil_text) = build_forged(true);
    let evil_decl = evil_arena.decls.last().expect("evil decl").clone();

    // 1. DirectProgram NDJSON path (1T and 4T)
    for threads in [1usize, 4] {
        let cfg = CheckConfig {
            num_threads: threads,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        };
        let direct_evil = parse_ndjson_direct(evil_text.as_bytes(), CheckPolicy::StrictArena)
            .expect("direct evil");
        let (out_e, _) = check_direct_program(&direct_evil, cfg);
        assert!(
            matches!(out_e, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "DirectProgram ({threads}T) must reject forged Nat.add -> False, got {out_e:?}"
        );
        let direct_ok = parse_ndjson_direct(benign_text.as_bytes(), CheckPolicy::StrictArena)
            .expect("direct benign");
        let (out_b, _) = check_direct_program(&direct_ok, cfg);
        assert!(
            matches!(out_b, KernelOutcome::Accepted),
            "DirectProgram ({threads}T) must accept benign custom Nat.add, got {out_b:?}"
        );
    }

    // 2. GlobalArena / .olean path: both `check_arena_v2` and `check_arena_v2_consuming`
    assert_rejected_all_threads(
        &evil_arena,
        CheckPolicy::StrictArena,
        Some("TYPE_MISMATCH"),
        "GlobalArena default mode rejects forged Nat.add -> False",
    );
    assert_accepted_all_threads(
        &benign_arena,
        CheckPolicy::StrictArena,
        "GlobalArena default mode accepts benign custom Nat.add",
    );
    let (mut cons_evil_arena, _) = build_forged(true);
    let (cons_evil, _) = check_arena_v2_consuming(&mut cons_evil_arena, CheckConfig::default());
    assert!(matches!(cons_evil, KernelOutcome::Rejected(_)));
    let (mut cons_ok_arena, _) = build_forged(false);
    let (cons_ok, _) = check_arena_v2_consuming(&mut cons_ok_arena, CheckConfig::default());
    assert!(matches!(cons_ok, KernelOutcome::Accepted));

    // 3. `.flksnap` snapshot round-trip + `V2Session::from_verified_snapshot` + `.kproof` delta
    //    + `V2Transaction::add_decl` + `V2Session::check_batch_theorems_parallel`
    let (mut snap_base, _) = build_forged(true);
    let evil_for_snap = snap_base.decls.pop().expect("pop evil decl");
    let snap_opts = SnapshotSaveOptions {
        policy: CheckPolicy::StrictArena,
        flags: 0,
        modules: &[],
        provenance: &[],
        threads: 1,
    };
    let (snap_bytes, _) =
        encode_snapshot_bytes(&snap_base, &snap_opts).expect("encode benign snapshot");
    let mut decoded = decode_snapshot_bytes(&snap_bytes, 1).expect("decode benign snapshot");
    let cfg1 = CheckConfig {
        num_threads: 1,
        policy: CheckPolicy::StrictArena,
        ..CheckConfig::default()
    };
    let (sess_res, _) = V2Session::from_verified_snapshot(&decoded.arena, cfg1);
    let mut sess = sess_res.expect("restore V2Session from benign snapshot");

    // 3a. `.kproof` delta (`check_delta_with_policy`) injecting `evil : False` into snapshot session MUST REJECT!
    let base_ckpt = decoded.arena.checkpoint();
    decoded.arena.push_decl(evil_for_snap.clone());
    let (out_delta, _) =
        sess.check_delta_with_policy(&decoded.arena, 2, &[], &[], CheckPolicy::StrictArena);
    assert!(
        matches!(out_delta, KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
        "snapshot + kproof delta must reject forged Nat.add -> False, got {out_delta:?}"
    );
    sess.rollback_delta();
    decoded.arena.rollback(base_ckpt);

    // 3b. `V2Transaction::add_decl` injecting `evil : False` MUST REJECT!
    {
        let (mut tx_arena, _) = build_forged(true);
        tx_arena.decls.pop();
        let (tx_sess_res, _) = V2Session::from_arena(&tx_arena, cfg1);
        let mut tx_sess = tx_sess_res.expect("base session accepts benign forged Nat.add");
        let mut tx = tx_sess.begin_tx(&mut tx_arena);
        let tx_res = tx.add_decl(evil_decl.clone());
        assert!(
            matches!(tx_res, Err(ref e) if e.code == "TYPE_MISMATCH"),
            "V2Transaction must reject forged Nat.add -> False, got {tx_res:?}"
        );
    }

    // 3c. `V2Session::check_batch_theorems_parallel` checking `[evil]` MUST REJECT!
    {
        let (mut batch_arena, _) = build_forged(true);
        batch_arena.decls.pop();
        let (batch_sess_res, _) = V2Session::from_arena(&batch_arena, cfg1);
        let mut batch_sess =
            batch_sess_res.expect("batch base session accepts benign forged Nat.add");
        let outcomes = batch_sess.check_batch_theorems_parallel(&batch_arena, &[evil_decl], 2);
        assert_eq!(outcomes.len(), 1);
        assert!(
            matches!(outcomes[0], KernelOutcome::Rejected(ref e) if e.code == "TYPE_MISMATCH"),
            "batch parallel checker must reject forged Nat.add -> False, got {:?}",
            outcomes[0]
        );
    }
}
