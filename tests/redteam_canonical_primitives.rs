//! Red-team regression tests for canonical `String` / `Nat` / `Bool` primitive guards:
//! 1. `expand_literal(Val::Str)` & `compute.rs::build_string_literal` MUST validate the
//!    signatures of `String.ofList`, `Char`, `Char.ofNat`, and `List` (under both Lean 4.28
//!    `String.ofByteArray` and pre-4.28 `String.mk`).
//! 2. `validate_string` MUST NOT prematurely cache `string_valid_after` before `Char.ofNat`
//!    is declared (IND-205(e)), so a later ill-typed `Char.ofNat` cannot slip through.
//! 3. `equality.rs` (`Nat.succ` stripping), `nat.rs` (`Nat.zero` / `Nat.succ` / binary ops),
//!    and `compute.rs` (`Nat` / `Bool` shortcuts and `collect_closed_scalar_locals`) MUST
//!    gate on `nat_canonical` / `bool_canonical` (IND-205(a)).

use fast_lean_kernel::arena::intern::GlobalArena;
use fast_lean_kernel::kernel::check_arena_v2;
use fast_lean_kernel::kernel::decl::CheckConfig;
use fast_lean_kernel::kernel::CheckPolicy;
use fast_lean_kernel::types::{
    ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, KernelOutcome, LevelId, NameId,
    RecursorInfo, RecursorRule, ReducibilityHints,
};

mod common;
use common::arena_builder::ArenaBuilder;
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
        self.0.finish()
    }

    fn add_eq(&self) -> (NameId, NameId) {
        let (eq_n, refl_n, _) = self.0.add_eq();
        (eq_n, refl_n)
    }

    fn add_nat(&self) -> (NameId, NameId, NameId) {
        let (nat_n, zero_n, succ_n, _) = self.0.add_nat();
        (nat_n, zero_n, succ_n)
    }

    fn add_true_and_false(&self) -> (NameId, NameId, NameId) {
        let u_n = self.name(&["u"]);
        let sort_u = self.sort(self.l_param(u_n));
        let prop = self.prop();

        let true_n = self.name(&["True"]);
        let intro_n = self.name(&["True", "intro"]);
        let true_rec_n = self.name(&["True", "rec"]);
        let true_c = self.cnst(true_n, &[]);
        let intro_c = self.cnst(intro_n, &[]);
        let t_mot = self.pi(&[true_c], sort_u);
        let t_min = self.app(self.bvar(0), &[intro_c]);
        let t_rec_ty = self.pi(
            &[t_mot, t_min, true_c],
            self.app(self.bvar(2), &[self.bvar(0)]),
        );
        let t_rhs = self.lam(&[t_mot, t_min], self.bvar(0));
        self.push_inductive_block(
            vec![InductiveInfo {
                name: true_n,
                level_params: Box::default(),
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
                level_params: Box::default(),
                ty: true_c,
                indep_ind: true_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: true_rec_n,
                level_params: Box::new([u_n]),
                ty: t_rec_ty,
                all: Box::new([true_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: intro_n,
                    nfields: 0,
                    rhs: t_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );

        let false_n = self.name(&["False"]);
        let false_rec_n = self.name(&["False", "rec"]);
        let false_c = self.cnst(false_n, &[]);
        let f_mot = self.pi(&[false_c], sort_u);
        let f_rec_ty = self.pi(&[f_mot, false_c], self.app(self.bvar(1), &[self.bvar(0)]));
        self.push_inductive_block(
            vec![InductiveInfo {
                name: false_n,
                level_params: Box::default(),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([false_n]),
                ctors: Box::default(),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![],
            vec![RecursorInfo {
                name: false_rec_n,
                level_params: Box::new([u_n]),
                ty: f_rec_ty,
                all: Box::new([false_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 0,
                rules: Box::default(),
                k: false,
                is_unsafe: false,
            }],
        );
        (true_n, intro_n, false_n)
    }

    fn add_list(&self) -> (NameId, NameId, NameId) {
        let u_n = self.name(&["u"]);
        let v_n = self.name(&["v"]);
        let lu = self.l_param(u_n);
        let lv = self.l_param(v_n);
        let type_u = self.sort(self.l_succ(lu));
        let sort_v = self.sort(lv);

        let list_n = self.name(&["List"]);
        let nil_n = self.name(&["List", "nil"]);
        let cons_n = self.name(&["List", "cons"]);
        let rec_n = self.name(&["List", "rec"]);
        let list_u = self.cnst(list_n, &[lu]);
        let nil_u = self.cnst(nil_n, &[lu]);
        let cons_u = self.cnst(cons_n, &[lu]);

        let list_ty = self.pi(&[type_u], type_u);
        let nil_ty = self.pi(&[type_u], self.app(list_u, &[self.bvar(0)]));
        let cons_ty = self.pi(
            &[type_u, self.bvar(0), self.app(list_u, &[self.bvar(1)])],
            self.app(list_u, &[self.bvar(2)]),
        );
        let motive_ty = self.pi(&[self.app(list_u, &[self.bvar(0)])], sort_v);
        let m_nil = self.app(self.bvar(0), &[self.app(nil_u, &[self.bvar(1)])]);
        let m_cons = self.pi(
            &[
                self.bvar(2),
                self.app(list_u, &[self.bvar(3)]),
                self.app(self.bvar(3), &[self.bvar(0)]),
            ],
            self.app(
                self.bvar(4),
                &[self.app(cons_u, &[self.bvar(5), self.bvar(2), self.bvar(1)])],
            ),
        );
        let rec_ty = self.pi(
            &[
                type_u,
                motive_ty,
                m_nil,
                m_cons,
                self.app(list_u, &[self.bvar(3)]),
            ],
            self.app(self.bvar(3), &[self.bvar(0)]),
        );
        let rhs_nil = self.lam(&[type_u, motive_ty, m_nil, m_cons], self.bvar(1));
        let rhs_cons = self.lam(
            &[
                type_u,
                motive_ty,
                m_nil,
                m_cons,
                self.bvar(3),
                self.app(list_u, &[self.bvar(4)]),
            ],
            self.app(
                self.bvar(2),
                &[
                    self.bvar(1),
                    self.bvar(0),
                    self.app(
                        self.cnst(rec_n, &[lv, lu]),
                        &[
                            self.bvar(5),
                            self.bvar(4),
                            self.bvar(3),
                            self.bvar(2),
                            self.bvar(0),
                        ],
                    ),
                ],
            ),
        );

        self.push_inductive_block(
            vec![InductiveInfo {
                name: list_n,
                level_params: Box::new([u_n]),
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
                    level_params: Box::new([u_n]),
                    ty: nil_ty,
                    indep_ind: list_n,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: cons_n,
                    level_params: Box::new([u_n]),
                    ty: cons_ty,
                    indep_ind: list_n,
                    cidx: 1,
                    num_params: 1,
                    num_fields: 2,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([v_n, u_n]),
                ty: rec_ty,
                all: Box::new([list_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: nil_n,
                        nfields: 0,
                        rhs: rhs_nil,
                    },
                    RecursorRule {
                        ctor: cons_n,
                        nfields: 2,
                        rhs: rhs_cons,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        (list_n, nil_n, cons_n)
    }

    fn add_char(&self, nat_n: NameId) -> (NameId, NameId) {
        let u_n = self.name(&["u"]);
        let lu = self.l_param(u_n);
        let sort_u = self.sort(lu);
        let type0 = self.type0();

        let char_n = self.name(&["Char"]);
        let mk_n = self.name(&["Char", "mk"]);
        let rec_n = self.name(&["Char", "rec"]);
        let nat_c = self.cnst(nat_n, &[]);
        let char_c = self.cnst(char_n, &[]);
        let mk_c = self.cnst(mk_n, &[]);

        let motive_ty = self.pi(&[char_c], sort_u);
        let minor_ty = self.pi(
            &[nat_c],
            self.app(self.bvar(1), &[self.app(mk_c, &[self.bvar(0)])]),
        );
        let rec_ty = self.pi(
            &[motive_ty, minor_ty, char_c],
            self.app(self.bvar(2), &[self.bvar(0)]),
        );
        let rhs = self.lam(
            &[motive_ty, minor_ty, nat_c],
            self.app(self.bvar(1), &[self.bvar(0)]),
        );

        self.push_inductive_block(
            vec![InductiveInfo {
                name: char_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([char_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([]),
                ty: self.pi(&[nat_c], char_c),
                indep_ind: char_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u_n]),
                ty: rec_ty,
                all: Box::new([char_n]),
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
        (char_n, mk_n)
    }

    fn add_string_mk(&self, list_n: NameId, char_n: NameId) -> (NameId, NameId) {
        let u_n = self.name(&["u"]);
        let lu = self.l_param(u_n);
        let sort_u = self.sort(lu);
        let type0 = self.type0();

        let str_n = self.name(&["String"]);
        let mk_n = self.name(&["String", "mk"]);
        let rec_n = self.name(&["String", "rec"]);
        let str_c = self.cnst(str_n, &[]);
        let mk_c = self.cnst(mk_n, &[]);
        let list_char = self.app(
            self.cnst(list_n, &[LevelId::ZERO]),
            &[self.cnst(char_n, &[])],
        );

        let motive_ty = self.pi(&[str_c], sort_u);
        let minor_ty = self.pi(
            &[list_char],
            self.app(self.bvar(1), &[self.app(mk_c, &[self.bvar(0)])]),
        );
        let rec_ty = self.pi(
            &[motive_ty, minor_ty, str_c],
            self.app(self.bvar(2), &[self.bvar(0)]),
        );
        let rhs = self.lam(
            &[motive_ty, minor_ty, list_char],
            self.app(self.bvar(1), &[self.bvar(0)]),
        );

        self.push_inductive_block(
            vec![InductiveInfo {
                name: str_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([str_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([]),
                ty: self.pi(&[list_char], str_c),
                indep_ind: str_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u_n]),
                ty: rec_ty,
                all: Box::new([str_n]),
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
        (str_n, mk_n)
    }

    fn add_string_of_byte_array(&self) -> (NameId, NameId) {
        let u_n = self.name(&["u"]);
        let lu = self.l_param(u_n);
        let sort_u = self.sort(lu);
        let type0 = self.type0();
        let prop = self.prop();

        // ByteArray : Type 0 | ByteArray.mk : ByteArray
        let ba_n = self.name(&["ByteArray"]);
        let ba_mk_n = self.name(&["ByteArray", "mk"]);
        let ba_rec_n = self.name(&["ByteArray", "rec"]);
        let ba_c = self.cnst(ba_n, &[]);
        let ba_mk_c = self.cnst(ba_mk_n, &[]);
        let ba_mot = self.pi(&[ba_c], sort_u);
        let ba_min = self.app(self.bvar(0), &[ba_mk_c]);
        let ba_rec_ty = self.pi(
            &[ba_mot, ba_min, ba_c],
            self.app(self.bvar(2), &[self.bvar(0)]),
        );
        let ba_rhs = self.lam(&[ba_mot, ba_min], self.bvar(0));
        self.push_inductive_block(
            vec![InductiveInfo {
                name: ba_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([ba_n]),
                ctors: Box::new([ba_mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ba_mk_n,
                level_params: Box::new([]),
                ty: ba_c,
                indep_ind: ba_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: ba_rec_n,
                level_params: Box::new([u_n]),
                ty: ba_rec_ty,
                all: Box::new([ba_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: ba_mk_n,
                    nfields: 0,
                    rhs: ba_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );

        // ByteArray.IsValidUTF8 (b : ByteArray) : Prop | intro : ByteArray.IsValidUTF8 b
        let utf8_n = self.name(&["ByteArray", "IsValidUTF8"]);
        let utf8_intro_n = self.name(&["ByteArray", "IsValidUTF8", "intro"]);
        let utf8_rec_n = self.name(&["ByteArray", "IsValidUTF8", "rec"]);
        let utf8_c = self.cnst(utf8_n, &[]);
        let utf8_intro_c = self.cnst(utf8_intro_n, &[]);
        let utf8_mot = self.pi(&[self.app(utf8_c, &[self.bvar(0)])], sort_u);
        let utf8_min = self.app(self.bvar(0), &[self.app(utf8_intro_c, &[self.bvar(1)])]);
        let utf8_rec_ty = self.pi(
            &[ba_c, utf8_mot, utf8_min, self.app(utf8_c, &[self.bvar(2)])],
            self.app(self.bvar(2), &[self.bvar(0)]),
        );
        let utf8_rhs = self.lam(&[ba_c, utf8_mot, utf8_min], self.bvar(0));
        self.push_inductive_block(
            vec![InductiveInfo {
                name: utf8_n,
                level_params: Box::new([]),
                ty: self.pi(&[ba_c], prop),
                num_params: 1,
                num_indices: 0,
                all: Box::new([utf8_n]),
                ctors: Box::new([utf8_intro_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: utf8_intro_n,
                level_params: Box::new([]),
                ty: self.pi(&[ba_c], self.app(utf8_c, &[self.bvar(0)])),
                indep_ind: utf8_n,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: utf8_rec_n,
                level_params: Box::new([u_n]),
                ty: utf8_rec_ty,
                all: Box::new([utf8_n]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: utf8_intro_n,
                    nfields: 0,
                    rhs: utf8_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );

        // String : Type 0 | String.ofByteArray (b : ByteArray) (h : ByteArray.IsValidUTF8 b) : String
        let str_n = self.name(&["String"]);
        let ctor_n = self.name(&["String", "ofByteArray"]);
        let rec_n = self.name(&["String", "rec"]);
        let str_c = self.cnst(str_n, &[]);
        let ctor_c = self.cnst(ctor_n, &[]);
        let ctor_ty = self.pi(&[ba_c, self.app(utf8_c, &[self.bvar(0)])], str_c);
        let mot = self.pi(&[str_c], sort_u);
        let min = self.pi(
            &[ba_c, self.app(utf8_c, &[self.bvar(0)])],
            self.app(
                self.bvar(2),
                &[self.app(ctor_c, &[self.bvar(1), self.bvar(0)])],
            ),
        );
        let rec_ty = self.pi(&[mot, min, str_c], self.app(self.bvar(2), &[self.bvar(0)]));
        let rhs = self.lam(
            &[mot, min, ba_c, self.app(utf8_c, &[self.bvar(0)])],
            self.app(self.bvar(2), &[self.bvar(1), self.bvar(0)]),
        );
        self.push_inductive_block(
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
                level_params: Box::new([u_n]),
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
        (str_n, ba_n)
    }

    fn add_fake_box(&self, nat_n: NameId) -> (NameId, NameId) {
        let u_n = self.name(&["u"]);
        let lu = self.l_param(u_n);
        let sort_u = self.sort(lu);
        let type0 = self.type0();

        let fake_n = self.name(&["Fake"]);
        let mk_n = self.name(&["Fake", "mk"]);
        let rec_n = self.name(&["Fake", "rec"]);
        let nat_c = self.cnst(nat_n, &[]);
        let fake_c = self.cnst(fake_n, &[]);
        let mk_c = self.cnst(mk_n, &[]);
        let mot = self.pi(&[fake_c], sort_u);
        let min = self.pi(
            &[nat_c],
            self.app(self.bvar(1), &[self.app(mk_c, &[self.bvar(0)])]),
        );
        let rec_ty = self.pi(&[mot, min, fake_c], self.app(self.bvar(2), &[self.bvar(0)]));
        let rhs = self.lam(&[mot, min, nat_c], self.app(self.bvar(1), &[self.bvar(0)]));

        self.push_inductive_block(
            vec![InductiveInfo {
                name: fake_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([fake_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([]),
                ty: self.pi(&[nat_c], fake_c),
                indep_ind: fake_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u_n]),
                ty: rec_ty,
                all: Box::new([fake_n]),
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
        (fake_n, mk_n)
    }
}

fn check_strict(arena: &GlobalArena) -> KernelOutcome {
    let (outcome, _) = check_arena_v2(
        arena,
        CheckConfig {
            num_threads: 1,
            policy: CheckPolicy::StrictArena,
            ..CheckConfig::default()
        },
    );
    outcome
}

/// Positive baseline: canonical `Nat`, `List`, `Char`, `Char.ofNat`, `String.mk`, and
/// well-typed `String.ofList : List Char -> String` accept string literal expansion.
#[test]
fn canonical_string_and_nat_positive_accepts() {
    let b = Builder::new();
    let (eq_n, refl_n) = b.add_eq();
    let (nat_n, _zero_n, _succ_n) = b.add_nat();
    let (list_n, nil_n, cons_n) = b.add_list();
    let (char_n, char_mk_n) = b.add_char(nat_n);
    let (str_n, str_mk_n) = b.add_string_mk(list_n, char_n);

    let nat_c = b.cnst(nat_n, &[]);
    let char_c = b.cnst(char_n, &[]);
    let str_c = b.cnst(str_n, &[]);
    let list_char = b.app(b.cnst(list_n, &[LevelId::ZERO]), &[char_c]);

    let char_of_nat_n = b.name(&["Char", "ofNat"]);
    b.add_def(
        char_of_nat_n,
        b.pi(&[nat_c], char_c),
        b.lam(&[nat_c], b.app(b.cnst(char_mk_n, &[]), &[b.bvar(0)])),
    );
    let str_of_list_n = b.name(&["String", "ofList"]);
    b.add_def(
        str_of_list_n,
        b.pi(&[list_char], str_c),
        b.lam(&[list_char], b.app(b.cnst(str_mk_n, &[]), &[b.bvar(0)])),
    );

    let nil_char = b.app(b.cnst(nil_n, &[LevelId::ZERO]), &[char_c]);
    let ch_a = b.app(b.cnst(char_of_nat_n, &[]), &[b.nat_u64(97)]);
    let list_a = b.app(b.cnst(cons_n, &[LevelId::ZERO]), &[char_c, ch_a, nil_char]);
    let lhs = b.proj(str_n, 0, b.lit_str("a"));
    let eq_l1 = b.cnst(eq_n, &[b.l_succ(LevelId::ZERO)]);
    let refl_l1 = b.cnst(refl_n, &[b.l_succ(LevelId::ZERO)]);
    b.add_thm(
        b.name(&["ok_str_proj"]),
        b.app(eq_l1, &[list_char, lhs, list_a]),
        b.app(refl_l1, &[list_char, lhs]),
    );

    let arena = b.finish();
    assert!(
        matches!(check_strict(&arena), KernelOutcome::Accepted),
        "canonical string expansion must be accepted"
    );
}

/// Red-Before-Fix PoC #1: Under Lean 4.28 `String.ofByteArray`, an ill-typed
/// `def String.ofList (_ : List Char) : Fake := Fake.mk 0` MUST be rejected
/// instead of being spliced by `expand_literal(Val::Str)` into `Proj(String, 0, "a")`.
#[test]
fn forged_ill_typed_string_of_list_under_of_byte_array_rejected() {
    let b = Builder::new();
    let (eq_n, refl_n) = b.add_eq();
    let (nat_n, _, _) = b.add_nat();
    let (list_n, _, _) = b.add_list();
    let (char_n, char_mk_n) = b.add_char(nat_n);
    let (str_n, ba_n) = b.add_string_of_byte_array();
    let (fake_n, fake_mk_n) = b.add_fake_box(nat_n);

    let nat_c = b.cnst(nat_n, &[]);
    let char_c = b.cnst(char_n, &[]);
    let ba_c = b.cnst(ba_n, &[]);
    let fake_c = b.cnst(fake_n, &[]);
    let list_char = b.app(b.cnst(list_n, &[LevelId::ZERO]), &[char_c]);

    b.add_def(
        b.name(&["Char", "ofNat"]),
        b.pi(&[nat_c], char_c),
        b.lam(&[nat_c], b.app(b.cnst(char_mk_n, &[]), &[b.bvar(0)])),
    );
    // Ill-typed `String.ofList`: returns `Fake`, NOT `String`!
    b.add_def(
        b.name(&["String", "ofList"]),
        b.pi(&[list_char], fake_c),
        b.lam(&[list_char], b.app(b.cnst(fake_mk_n, &[]), &[b.nat_u64(0)])),
    );

    let p_a = b.proj(str_n, 0, b.lit_str("a"));
    let p_b = b.proj(str_n, 0, b.lit_str("b"));
    let eq_l1 = b.cnst(eq_n, &[b.l_succ(LevelId::ZERO)]);
    let refl_l1 = b.cnst(refl_n, &[b.l_succ(LevelId::ZERO)]);
    b.add_thm(
        b.name(&["boom_str_of_list"]),
        b.app(eq_l1, &[ba_c, p_a, p_b]),
        b.app(refl_l1, &[ba_c, p_a]),
    );

    let arena = b.finish();
    let out = check_strict(&arena);
    assert!(
        matches!(out, KernelOutcome::Rejected(_)),
        "ill-typed String.ofList under String.ofByteArray must be rejected, got {out:?}"
    );
}

/// Red-Before-Fix PoC #2: Under pre-4.28 `String.mk`, an ill-typed `String.ofList`
/// returning `Fake` MUST also be rejected when `expand_literal(Val::Str)` runs.
#[test]
fn forged_ill_typed_string_of_list_under_string_mk_rejected() {
    let b = Builder::new();
    let (eq_n, refl_n) = b.add_eq();
    let (nat_n, _, _) = b.add_nat();
    let (list_n, _, _) = b.add_list();
    let (char_n, char_mk_n) = b.add_char(nat_n);
    let (str_n, _) = b.add_string_mk(list_n, char_n);
    let (fake_n, fake_mk_n) = b.add_fake_box(nat_n);

    let nat_c = b.cnst(nat_n, &[]);
    let char_c = b.cnst(char_n, &[]);
    let fake_c = b.cnst(fake_n, &[]);
    let list_char = b.app(b.cnst(list_n, &[LevelId::ZERO]), &[char_c]);

    b.add_def(
        b.name(&["Char", "ofNat"]),
        b.pi(&[nat_c], char_c),
        b.lam(&[nat_c], b.app(b.cnst(char_mk_n, &[]), &[b.bvar(0)])),
    );
    b.add_def(
        b.name(&["String", "ofList"]),
        b.pi(&[list_char], fake_c),
        b.lam(&[list_char], b.app(b.cnst(fake_mk_n, &[]), &[b.nat_u64(0)])),
    );

    let p_a = b.proj(str_n, 0, b.lit_str("a"));
    let p_b = b.proj(str_n, 0, b.lit_str("b"));
    let eq_l1 = b.cnst(eq_n, &[b.l_succ(LevelId::ZERO)]);
    let refl_l1 = b.cnst(refl_n, &[b.l_succ(LevelId::ZERO)]);
    b.add_thm(
        b.name(&["boom_str_mk"]),
        b.app(eq_l1, &[list_char, p_a, p_b]),
        b.app(refl_l1, &[list_char, p_a]),
    );

    let arena = b.finish();
    let out = check_strict(&arena);
    assert!(
        matches!(out, KernelOutcome::Rejected(_)),
        "ill-typed String.ofList under String.mk must be rejected, got {out:?}"
    );
}

/// Red-Before-Fix PoC #3 (IND-205(e)): Checking a string literal BEFORE `Char.ofNat` is
/// declared MUST NOT prematurely cache `string_valid_after`, otherwise a later ill-typed
/// `def Char.ofNat : Nat -> Nat` bypasses `validate_string`.
#[test]
fn delayed_ill_typed_char_of_nat_cannot_bypass_cached_validate_string() {
    let b = Builder::new();
    let (nat_n, _, _) = b.add_nat();
    let (list_n, _, _) = b.add_list();
    let (char_n, _) = b.add_char(nat_n);
    let (str_n, _) = b.add_string_mk(list_n, char_n);

    let nat_c = b.cnst(nat_n, &[]);
    let str_c = b.cnst(str_n, &[]);

    // 1. Trigger `validate_string()` BEFORE `Char.ofNat` is declared.
    b.add_def(b.name(&["s0"]), str_c, b.lit_str("early"));

    // 2. Declare an ill-typed `Char.ofNat : Nat -> Nat` (NOT `Nat -> Char`).
    b.add_def(
        b.name(&["Char", "ofNat"]),
        b.pi(&[nat_c], nat_c),
        b.lam(&[nat_c], b.bvar(0)),
    );

    // 3. Check another string literal AFTER ill-typed `Char.ofNat` is in scope.
    b.add_def(b.name(&["s1"]), str_c, b.lit_str("late"));

    let arena = b.finish();
    let out = check_strict(&arena);
    assert!(
        matches!(out, KernelOutcome::Rejected(_)),
        "delayed ill-typed Char.ofNat must be rejected after s0, got {out:?}"
    );
}

/// Red-Before-Fix PoC #4 (IND-205(a)): When `Nat` is NOT the canonical Lean 4 inductive
/// (`Nat.succ` is a `def` returning a constant), `equality.rs` MUST NOT strip `Nat.succ`
/// without `nat_canonical`, or `Eq.refl Nat (Nat.succ Nat.a)` falsely rejects
/// `Eq Nat (Nat.succ Nat.a) (Nat.succ Nat.b)`.
#[test]
fn non_canonical_nat_succ_stripping_must_require_nat_canonical() {
    let b = Builder::new();
    let (eq_n, refl_n) = b.add_eq();
    let u_n = b.name(&["u"]);
    let lu = b.l_param(u_n);
    let sort_u = b.sort(lu);
    let type0 = b.type0();

    // Non-canonical `inductive Nat : Type 0 | a : Nat | b : Nat`
    let nat_n = b.name(&["Nat"]);
    let a_n = b.name(&["Nat", "a"]);
    let b_n = b.name(&["Nat", "b"]);
    let rec_n = b.name(&["Nat", "rec"]);
    let nat_c = b.cnst(nat_n, &[]);
    let a_c = b.cnst(a_n, &[]);
    let b_c = b.cnst(b_n, &[]);
    let mot = b.pi(&[nat_c], sort_u);
    let ma = b.app(b.bvar(0), &[a_c]);
    let mb = b.app(b.bvar(1), &[b_c]);
    let rec_ty = b.pi(&[mot, ma, mb, nat_c], b.app(b.bvar(3), &[b.bvar(0)]));
    let rhs_a = b.lam(&[mot, ma, mb], b.bvar(1));
    let rhs_b = b.lam(&[mot, ma, mb], b.bvar(0));
    b.push_inductive_block(
        vec![InductiveInfo {
            name: nat_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([nat_n]),
            ctors: Box::new([a_n, b_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: a_n,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: b_n,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: rec_n,
            level_params: Box::new([u_n]),
            ty: rec_ty,
            all: Box::new([nat_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: a_n,
                    nfields: 0,
                    rhs: rhs_a,
                },
                RecursorRule {
                    ctor: b_n,
                    nfields: 0,
                    rhs: rhs_b,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    let succ_n = b.name(&["Nat", "succ"]);
    b.add_def(succ_n, b.pi(&[nat_c], nat_c), b.lam(&[nat_c], a_c));
    let succ_c = b.cnst(succ_n, &[]);
    let eq_l1 = b.cnst(eq_n, &[b.l_succ(LevelId::ZERO)]);
    let refl_l1 = b.cnst(refl_n, &[b.l_succ(LevelId::ZERO)]);

    // Proof is `Eq.refl Nat (Nat.succ Nat.a)` so defeq compares `Nat.succ Nat.a =?= Nat.succ Nat.b` directly!
    b.add_thm(
        b.name(&["succ_const_eq"]),
        b.app(
            eq_l1,
            &[nat_c, b.app(succ_c, &[a_c]), b.app(succ_c, &[b_c])],
        ),
        b.app(refl_l1, &[nat_c, b.app(succ_c, &[a_c])]),
    );

    let arena = b.finish();
    let out = check_strict(&arena);
    assert!(
        matches!(out, KernelOutcome::Accepted),
        "non-canonical Nat.succ must follow delta unfolding, got {out:?}"
    );
}

/// Red-Before-Fix PoC #5 (0-axiom `False` exploit via unguarded `Nat.zero`/`Nat.add`):
/// Under non-canonical `inductive Nat | zero | extra` + `def Nat.add _ _ := Nat.extra`,
/// unguarded `nat.rs` reduces `Nat.add Nat.zero Nat.zero` to `Small(0) ≡ Nat.zero`
/// while open `Nat.add x Nat.zero` unfolds to `Nat.extra`, proving `Eq Nat Nat.zero Nat.extra`
/// and `False` with ZERO axioms!
#[test]
fn non_canonical_nat_add_zero_cannot_prove_false_with_zero_axioms() {
    let b = Builder::new();
    let (eq_n, refl_n) = b.add_eq();
    let u_n = b.name(&["u"]);
    let lu = b.l_param(u_n);
    let sort_u = b.sort(lu);
    let type0 = b.type0();
    let prop = b.prop();

    // `inductive True : Prop | intro : True` & `inductive False : Prop`
    let true_n = b.name(&["True"]);
    let true_intro_n = b.name(&["True", "intro"]);
    let true_rec_n = b.name(&["True", "rec"]);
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
            level_params: Box::new([u_n]),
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

    let false_n = b.name(&["False"]);
    let false_rec_n = b.name(&["False", "rec"]);
    let false_c = b.cnst(false_n, &[]);
    let f_mot = b.pi(&[false_c], sort_u);
    let f_rec_ty = b.pi(&[f_mot, false_c], b.app(b.bvar(1), &[b.bvar(0)]));
    b.push_inductive_block(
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
            name: false_rec_n,
            level_params: Box::new([u_n]),
            ty: f_rec_ty,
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

    // Non-canonical `inductive Nat : Type 0 | zero : Nat | extra : Nat`
    let nat_n = b.name(&["Nat"]);
    let zero_n = b.name(&["Nat", "zero"]);
    let extra_n = b.name(&["Nat", "extra"]);
    let nat_rec_n = b.name(&["Nat", "rec"]);
    let nat_c = b.cnst(nat_n, &[]);
    let zero_c = b.cnst(zero_n, &[]);
    let extra_c = b.cnst(extra_n, &[]);
    let mot = b.pi(&[nat_c], sort_u);
    let m0 = b.app(b.bvar(0), &[zero_c]);
    let me = b.app(b.bvar(1), &[extra_c]);
    let rec_ty = b.pi(&[mot, m0, me, nat_c], b.app(b.bvar(3), &[b.bvar(0)]));
    let rhs_0 = b.lam(&[mot, m0, me], b.bvar(1));
    let rhs_e = b.lam(&[mot, m0, me], b.bvar(0));
    b.push_inductive_block(
        vec![InductiveInfo {
            name: nat_n,
            level_params: Box::new([]),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([nat_n]),
            ctors: Box::new([zero_n, extra_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: zero_n,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: extra_n,
                level_params: Box::new([]),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: nat_rec_n,
            level_params: Box::new([u_n]),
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
                    rhs: rhs_0,
                },
                RecursorRule {
                    ctor: extra_n,
                    nfields: 0,
                    rhs: rhs_e,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `def Nat.add (_ _ : Nat) : Nat := Nat.extra`
    let add_n = b.name(&["Nat", "add"]);
    b.add_def(
        add_n,
        b.pi(&[nat_c, nat_c], nat_c),
        b.lam(&[nat_c, nat_c], extra_c),
    );
    let add_c = b.cnst(add_n, &[]);

    // `def isZero (n : Nat) : Prop := Nat.rec.{1} (fun _ => Prop) True False n`
    let is_zero_n = b.name(&["isZero"]);
    let nat_rec_1 = b.cnst(nat_rec_n, &[b.l_succ(LevelId::ZERO)]);
    b.add_def(
        is_zero_n,
        b.pi(&[nat_c], prop),
        b.lam(
            &[nat_c],
            b.app(
                nat_rec_1,
                &[b.lam(&[nat_c], prop), true_c, false_c, b.bvar(0)],
            ),
        ),
    );
    let is_zero_c = b.cnst(is_zero_n, &[]);

    // 1. Open `h_open : (x : Nat) -> Eq Nat (Nat.add x Nat.zero) Nat.extra := fun x => Eq.refl Nat Nat.extra`
    let eq_l1 = b.cnst(eq_n, &[b.l_succ(LevelId::ZERO)]);
    let refl_l1 = b.cnst(refl_n, &[b.l_succ(LevelId::ZERO)]);
    let eq_rec_01 = b.cnst(
        b.name(&["Eq", "rec"]),
        &[LevelId::ZERO, b.l_succ(LevelId::ZERO)],
    );
    let h_open_n = b.name(&["h_open"]);
    b.add_thm(
        h_open_n,
        b.pi(
            &[nat_c],
            b.app(eq_l1, &[nat_c, b.app(add_c, &[b.bvar(0), zero_c]), extra_c]),
        ),
        b.lam(&[nat_c], b.app(refl_l1, &[nat_c, extra_c])),
    );

    // 2. Closed `h_closed : Eq Nat (Nat.add Nat.zero Nat.zero) Nat.zero := Eq.refl Nat Nat.zero`
    //    (Exploits unguarded `nat.rs` reducing `Nat.add Nat.zero Nat.zero` -> `Small(0) ≡ Nat.zero`!)
    let h_closed_n = b.name(&["h_closed"]);
    b.add_thm(
        h_closed_n,
        b.app(eq_l1, &[nat_c, b.app(add_c, &[zero_c, zero_c]), zero_c]),
        b.app(refl_l1, &[nat_c, zero_c]),
    );

    // 3. Transport `True.intro : isZero (Nat.add Nat.zero Nat.zero)` along `h_open Nat.zero` to get `False`!
    //    Notice `isZero (Nat.add Nat.zero Nat.zero)` reduces via `h_closed`'s bug to `isZero Nat.zero ≡ True`,
    //    while `Eq.rec` motive `(fun n _ => isZero n)` transports it to `isZero Nat.extra ≡ False`!
    let add_0_0 = b.app(add_c, &[zero_c, zero_c]);
    let eq_mot = b.lam(
        &[nat_c, b.app(eq_l1, &[nat_c, add_0_0, b.bvar(0)])],
        b.app(is_zero_c, &[b.bvar(1)]),
    );
    let boom_val = b.app(
        eq_rec_01,
        &[
            nat_c,
            add_0_0,
            eq_mot,
            true_intro_c,
            extra_c,
            b.app(b.cnst(h_open_n, &[]), &[zero_c]),
        ],
    );
    b.add_thm(b.name(&["boom_false"]), false_c, boom_val);

    let arena = b.finish();
    let out = check_strict(&arena);
    assert!(
        matches!(out, KernelOutcome::Rejected(_)),
        "0-axiom False via non-canonical Nat.add/Nat.zero MUST be rejected, got {out:?}"
    );
}

#[test]
fn issue366_forged_list_cons_fields_cannot_prove_false_with_zero_axioms() {
    // 0-axiom `False` exploit against unvalidated `List.cons` fields in `validate_string_expansion`:
    //   inductive List.{u} (α : Type u) : Type u
    //     | nil : List.{u} α
    //     | cons (h : False) (n : Nat) : List.{u} α
    // Combined with canonical `String.ofByteArray`, `String.ofList`, `Char`, `Char.ofNat`,
    // expanding `"a"` splices `List.cons.{0} Char (Char.ofNat 97) (List.nil.{0} Char)`,
    // whose first field has type `False`! Passing `"a"` to a `List.rec`-based `String.ofList`
    // extracts `False` with zero axioms.
    let b = Builder::new();
    let (eq_n, refl_n) = b.add_eq();
    let (true_n, true_intro_n, false_n) = b.add_true_and_false();
    let (nat_n, zero_n, succ_n) = b.add_nat();

    let prop = b.prop();
    let type0 = b.type0();
    let l0 = LevelId::ZERO;
    let l1 = b.l_succ(l0);
    let u_n = b.name(&["u"]);
    let v_n = b.name(&["v"]);
    let lu = b.l_param(u_n);
    let lv = b.l_param(v_n);
    let type_u = b.sort(b.l_succ(lu));
    let sort_v = b.sort(lv);

    let nat_c = b.cnst(nat_n, &[]);
    let true_c = b.cnst(true_n, &[]);
    let true_intro_c = b.cnst(true_intro_n, &[]);
    let false_c = b.cnst(false_n, &[]);
    let _ = (zero_n, succ_n);

    // Forged `inductive List.{u} (α : Type u) : Type u | nil | cons (h : False) (n : Nat)`
    let list_n = b.name(&["List"]);
    let nil_n = b.name(&["List", "nil"]);
    let cons_n = b.name(&["List", "cons"]);
    let list_rec_n = b.name(&["List", "rec"]);
    let list_u = b.cnst(list_n, &[lu]);
    let nil_u = b.cnst(nil_n, &[lu]);
    let cons_u = b.cnst(cons_n, &[lu]);

    let list_ty = b.pi(&[type_u], type_u);
    let nil_ty = b.pi(&[type_u], b.app(list_u, &[b.bvar(0)]));
    // Forged cons: (α : Type u) -> (h : False) -> (n : Nat) -> List.{u} α
    let cons_ty = b.pi(&[type_u, false_c, nat_c], b.app(list_u, &[b.bvar(2)]));

    // Canonical recursor for this forged inductive (non-recursive):
    // List.rec.{v, u} : (α : Type u) -> (motive : List.{u} α -> Sort v)
    //   -> motive (nil α)
    //   -> ((h : False) -> (n : Nat) -> motive (cons α h n))
    //   -> (t : List.{u} α) -> motive t
    let mot_ty = b.pi(&[b.app(list_u, &[b.bvar(0)])], sort_v);
    let nil_minor_ty = b.app(b.bvar(0), &[b.app(nil_u, &[b.bvar(1)])]);
    let cons_minor_ty = b.pi(
        &[false_c, nat_c],
        b.app(
            b.bvar(3),
            &[b.app(cons_u, &[b.bvar(4), b.bvar(1), b.bvar(0)])],
        ),
    );
    let rec_ty = b.pi(
        &[
            type_u,
            mot_ty,
            nil_minor_ty,
            cons_minor_ty,
            b.app(list_u, &[b.bvar(3)]),
        ],
        b.app(b.bvar(3), &[b.bvar(0)]),
    );
    let rhs_nil = b.lam(&[type_u, mot_ty, nil_minor_ty, cons_minor_ty], b.bvar(1));
    let rhs_cons = b.lam(
        &[type_u, mot_ty, nil_minor_ty, cons_minor_ty, false_c, nat_c],
        b.app(b.bvar(2), &[b.bvar(1), b.bvar(0)]),
    );
    b.push_inductive_block(
        vec![InductiveInfo {
            name: list_n,
            level_params: Box::new([u_n]),
            ty: list_ty,
            num_params: 1,
            num_indices: 0,
            all: Box::new([list_n]),
            ctors: Box::new([nil_n, cons_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: nil_n,
                level_params: Box::new([u_n]),
                ty: nil_ty,
                indep_ind: list_n,
                cidx: 0,
                num_params: 1,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: cons_n,
                level_params: Box::new([u_n]),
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
            level_params: Box::new([v_n, u_n]),
            ty: rec_ty,
            all: Box::new([list_n]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: nil_n,
                    nfields: 0,
                    rhs: rhs_nil,
                },
                RecursorRule {
                    ctor: cons_n,
                    nfields: 2,
                    rhs: rhs_cons,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Canonical `inductive Char : Type 0 | mk : Nat -> Char` + `def Char.ofNat : Nat -> Char := Char.mk`
    let char_n = b.name(&["Char"]);
    let char_mk_n = b.name(&["Char", "mk"]);
    let char_rec_n = b.name(&["Char", "rec"]);
    let char_c = b.cnst(char_n, &[]);
    let char_mk_c = b.cnst(char_mk_n, &[]);
    let c_mot = b.pi(&[char_c], sort_v);
    let c_min = b.pi(
        &[nat_c],
        b.app(b.bvar(1), &[b.app(char_mk_c, &[b.bvar(0)])]),
    );
    let c_rec_ty = b.pi(&[c_mot, c_min, char_c], b.app(b.bvar(2), &[b.bvar(0)]));
    let c_rhs = b.lam(&[c_mot, c_min, nat_c], b.app(b.bvar(1), &[b.bvar(0)]));
    b.push_inductive_block(
        vec![InductiveInfo {
            name: char_n,
            level_params: Box::default(),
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
            level_params: Box::default(),
            ty: b.pi(&[nat_c], char_c),
            indep_ind: char_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: char_rec_n,
            level_params: Box::new([v_n]),
            ty: c_rec_ty,
            all: Box::new([char_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: char_mk_n,
                nfields: 1,
                rhs: c_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );
    let char_of_nat_n = b.name(&["Char", "ofNat"]);
    b.add_def(
        char_of_nat_n,
        b.pi(&[nat_c], char_c),
        b.lam(&[nat_c], b.app(char_mk_c, &[b.bvar(0)])),
    );

    // Canonical `inductive ByteArray : Type 0 | mk : Nat -> ByteArray` + `ByteArray.IsValidUTF8`
    let ba_n = b.name(&["ByteArray"]);
    let ba_mk_n = b.name(&["ByteArray", "mk"]);
    let ba_rec_n = b.name(&["ByteArray", "rec"]);
    let ba_c = b.cnst(ba_n, &[]);
    let ba_mk_c = b.cnst(ba_mk_n, &[]);
    let ba_mot = b.pi(&[ba_c], sort_v);
    let ba_min = b.pi(&[nat_c], b.app(b.bvar(1), &[b.app(ba_mk_c, &[b.bvar(0)])]));
    let ba_rec_ty = b.pi(&[ba_mot, ba_min, ba_c], b.app(b.bvar(2), &[b.bvar(0)]));
    let ba_rhs = b.lam(&[ba_mot, ba_min, nat_c], b.app(b.bvar(1), &[b.bvar(0)]));
    b.push_inductive_block(
        vec![InductiveInfo {
            name: ba_n,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([ba_n]),
            ctors: Box::new([ba_mk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: ba_mk_n,
            level_params: Box::default(),
            ty: b.pi(&[nat_c], ba_c),
            indep_ind: ba_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: ba_rec_n,
            level_params: Box::new([v_n]),
            ty: ba_rec_ty,
            all: Box::new([ba_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: ba_mk_n,
                nfields: 1,
                rhs: ba_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Canonical `inductive ByteArray.IsValidUTF8 (b : ByteArray) : Prop | intro : ByteArray.IsValidUTF8 b`
    let utf8_n = b.name(&["ByteArray", "IsValidUTF8"]);
    let utf8_intro_n = b.name(&["ByteArray", "IsValidUTF8", "intro"]);
    let utf8_rec_n = b.name(&["ByteArray", "IsValidUTF8", "rec"]);
    let utf8_c = b.cnst(utf8_n, &[]);
    let utf8_intro_c = b.cnst(utf8_intro_n, &[]);
    let u_mot = b.pi(&[b.app(utf8_c, &[b.bvar(0)])], sort_v);
    let u_min = b.app(b.bvar(0), &[b.app(utf8_intro_c, &[b.bvar(1)])]);
    let u_rec_ty = b.pi(
        &[ba_c, u_mot, u_min, b.app(utf8_c, &[b.bvar(2)])],
        b.app(b.bvar(2), &[b.bvar(0)]),
    );
    let u_rhs = b.lam(&[ba_c, u_mot, u_min], b.bvar(0));
    b.push_inductive_block(
        vec![InductiveInfo {
            name: utf8_n,
            level_params: Box::default(),
            ty: b.pi(&[ba_c], prop),
            num_params: 1,
            num_indices: 0,
            all: Box::new([utf8_n]),
            ctors: Box::new([utf8_intro_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: utf8_intro_n,
            level_params: Box::default(),
            ty: b.pi(&[ba_c], b.app(utf8_c, &[b.bvar(0)])),
            indep_ind: utf8_n,
            cidx: 0,
            num_params: 1,
            num_fields: 0,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: utf8_rec_n,
            level_params: Box::new([v_n]),
            ty: u_rec_ty,
            all: Box::new([utf8_n]),
            num_params: 1,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: utf8_intro_n,
                nfields: 0,
                rhs: u_rhs,
            }]),
            k: true,
            is_unsafe: false,
        }],
    );

    // Canonical Lean >= 4.28 `inductive String : Type 0 | ofByteArray (b : ByteArray) (h : ByteArray.IsValidUTF8 b) : String`
    let str_n = b.name(&["String"]);
    let of_ba_n = b.name(&["String", "ofByteArray"]);
    let str_rec_n = b.name(&["String", "rec"]);
    let str_c = b.cnst(str_n, &[]);
    let of_ba_c = b.cnst(of_ba_n, &[]);
    let of_ba_ty = b.pi(&[ba_c, b.app(utf8_c, &[b.bvar(0)])], str_c);
    let s_mot = b.pi(&[str_c], sort_v);
    let s_min = b.pi(
        &[ba_c, b.app(utf8_c, &[b.bvar(0)])],
        b.app(b.bvar(2), &[b.app(of_ba_c, &[b.bvar(1), b.bvar(0)])]),
    );
    let s_rec_ty = b.pi(&[s_mot, s_min, str_c], b.app(b.bvar(2), &[b.bvar(0)]));
    let s_rhs = b.lam(
        &[s_mot, s_min, ba_c, b.app(utf8_c, &[b.bvar(0)])],
        b.app(b.bvar(2), &[b.bvar(1), b.bvar(0)]),
    );
    b.push_inductive_block(
        vec![InductiveInfo {
            name: str_n,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([str_n]),
            ctors: Box::new([of_ba_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: of_ba_n,
            level_params: Box::default(),
            ty: of_ba_ty,
            indep_ind: str_n,
            cidx: 0,
            num_params: 0,
            num_fields: 2,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: str_rec_n,
            level_params: Box::new([v_n]),
            ty: s_rec_ty,
            all: Box::new([str_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: of_ba_n,
                nfields: 2,
                rhs: s_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `def String.ofList (xs : List.{0} Char) : String := String.ofByteArray (ByteArray.mk 0) True.intro`
    let list0_char = b.app(b.cnst(list_n, &[l0]), &[char_c]);
    let ba0 = b.app(ba_mk_c, &[b.nat_u64(0)]);
    let dummy_str = b.app(of_ba_c, &[ba0, b.app(utf8_intro_c, &[ba0])]);
    let _ = (true_c, true_intro_c);
    let of_list_n = b.name(&["String", "ofList"]);
    b.add_def(
        of_list_n,
        b.pi(&[list0_char], str_c),
        b.lam(&[list0_char], dummy_str),
    );

    // Trigger `expand_literal(Val::Str("a"))` by comparing `"a"` with `dummy_str` via `Eq.refl`!
    // Unpatched kernel expands `"a"` to `String.ofList (List.cons.{0} Char (Char.ofNat 97) (List.nil.{0} Char))`
    // and reduces `String.ofList _` to `dummy_str` even though `List.cons` expects `h : False`!
    let eq_l1 = b.cnst(eq_n, &[l1]);
    let refl_l1 = b.cnst(refl_n, &[l1]);
    let lit_a = b.lit_str("a");
    b.add_thm(
        b.name(&["trigger_forged_list_cons"]),
        b.app(eq_l1, &[str_c, lit_a, dummy_str]),
        b.app(refl_l1, &[str_c, dummy_str]),
    );

    let arena = b.finish();
    let out = check_strict(&arena);
    assert!(
        matches!(out, KernelOutcome::Rejected(_)),
        "forged List.cons (h : False) (n : Nat) MUST be rejected during string expansion, got {out:?}"
    );
}

#[test]
fn issue366_prop_bool_inside_type_wrapper_not_falsely_separated() {
    // Completeness regression (#366 item 2):
    //   inductive Bool : Prop | false : Bool | true : Bool
    //   inductive Wrap : Type 0 | mk : Bool -> Wrap
    //   theorem wrap_eq : Eq Wrap (Wrap.mk Bool.true) (Wrap.mk Bool.false) := Eq.refl Wrap (Wrap.mk Bool.true)
    // Because `Bool : Prop`, `Bool.true = Bool.false` by proof irrelevance, so `Wrap.mk Bool.true = Wrap.mk Bool.false`.
    // `Machine::disjoint` MUST gate its `Bool` shortcut on `has_canonical_bool()`, otherwise it falsely
    // separates `Wrap.mk Bool.true` from `Wrap.mk Bool.false`!
    let b = Builder::new();
    let (eq_n, refl_n) = b.add_eq();
    let prop = b.prop();
    let type0 = b.type0();
    let l1 = b.l_succ(LevelId::ZERO);
    let v_n = b.name(&["v"]);
    let sort_v = b.sort(b.l_param(v_n));

    let bool_n = b.name(&["Bool"]);
    let bf_n = b.name(&["Bool", "false"]);
    let bt_n = b.name(&["Bool", "true"]);
    let brec_n = b.name(&["Bool", "rec"]);
    let bool_c = b.cnst(bool_n, &[]);
    let bf_c = b.cnst(bf_n, &[]);
    let bt_c = b.cnst(bt_n, &[]);
    // Prop-eliminating recursor (2 ctors -> only Prop elimination allowed)
    let b_mot = b.pi(&[bool_c], prop);
    let b_mf = b.app(b.bvar(0), &[bf_c]);
    let b_mt = b.app(b.bvar(1), &[bt_c]);
    let b_rec_ty = b.pi(&[b_mot, b_mf, b_mt, bool_c], b.app(b.bvar(3), &[b.bvar(0)]));
    let b_rhs_f = b.lam(&[b_mot, b_mf, b_mt], b.bvar(1));
    let b_rhs_t = b.lam(&[b_mot, b_mf, b_mt], b.bvar(0));
    b.push_inductive_block(
        vec![InductiveInfo {
            name: bool_n,
            level_params: Box::default(),
            ty: prop,
            num_params: 0,
            num_indices: 0,
            all: Box::new([bool_n]),
            ctors: Box::new([bf_n, bt_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: bf_n,
                level_params: Box::default(),
                ty: bool_c,
                indep_ind: bool_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: bt_n,
                level_params: Box::default(),
                ty: bool_c,
                indep_ind: bool_n,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: brec_n,
            level_params: Box::default(),
            ty: b_rec_ty,
            all: Box::new([bool_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: bf_n,
                    nfields: 0,
                    rhs: b_rhs_f,
                },
                RecursorRule {
                    ctor: bt_n,
                    nfields: 0,
                    rhs: b_rhs_t,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    let wrap_n = b.name(&["Wrap"]);
    let wmk_n = b.name(&["Wrap", "mk"]);
    let wrec_n = b.name(&["Wrap", "rec"]);
    let wrap_c = b.cnst(wrap_n, &[]);
    let wmk_c = b.cnst(wmk_n, &[]);
    let w_mot = b.pi(&[wrap_c], sort_v);
    let w_min = b.pi(&[bool_c], b.app(b.bvar(1), &[b.app(wmk_c, &[b.bvar(0)])]));
    let w_rec_ty = b.pi(&[w_mot, w_min, wrap_c], b.app(b.bvar(2), &[b.bvar(0)]));
    let w_rhs = b.lam(&[w_mot, w_min, bool_c], b.app(b.bvar(1), &[b.bvar(0)]));
    b.push_inductive_block(
        vec![InductiveInfo {
            name: wrap_n,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([wrap_n]),
            ctors: Box::new([wmk_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![ConstructorInfo {
            name: wmk_n,
            level_params: Box::default(),
            ty: b.pi(&[bool_c], wrap_c),
            indep_ind: wrap_n,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }],
        vec![RecursorInfo {
            name: wrec_n,
            level_params: Box::new([v_n]),
            ty: w_rec_ty,
            all: Box::new([wrap_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: wmk_n,
                nfields: 1,
                rhs: w_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }],
    );

    // Wrap via `def wTrue := Wrap.mk Bool.true` / `def wFalse := Wrap.mk Bool.false` so `compare`
    // runs its closed-term `separated()` probe before delta-unfolding!
    let wt_n = b.name(&["wTrue"]);
    let wf_n = b.name(&["wFalse"]);
    b.add_def(wt_n, wrap_c, b.app(wmk_c, &[bt_c]));
    b.add_def(wf_n, wrap_c, b.app(wmk_c, &[bf_c]));
    let eq_l1 = b.cnst(eq_n, &[l1]);
    let refl_l1 = b.cnst(refl_n, &[l1]);
    let wt_c = b.cnst(wt_n, &[]);
    let wf_c = b.cnst(wf_n, &[]);
    b.add_thm(
        b.name(&["wrap_prop_bool_eq"]),
        b.app(eq_l1, &[wrap_c, wt_c, wf_c]),
        b.app(refl_l1, &[wrap_c, wt_c]),
    );

    let arena = b.finish();
    let out = check_strict(&arena);
    assert!(
        matches!(out, KernelOutcome::Accepted),
        "Wrap.mk Bool.true = Wrap.mk Bool.false (with Bool : Prop) MUST be accepted, got {out:?}"
    );
}

#[test]
fn issue366_forged_axiom_list_rejected_in_string_expansion() {
    // Axiom-List variants of #366 item 1:
    // (a) `axiom List.{u} : Sort u -> Sort u` (wrong sort, not `Type u -> Type u`)
    // (b) `axiom List.nil.{u} : (α : Type u) -> List.{0} α` (hardcoded level 0, not `u`)
    for bad_list_kind in [0u8, 1u8] {
        let b = Builder::new();
        let (eq_n, refl_n) = b.add_eq();
        let (nat_n, _, _) = b.add_nat();

        let l0 = LevelId::ZERO;
        let l1 = b.l_succ(l0);
        let u_n = b.name(&["u"]);
        let lu = b.l_param(u_n);
        let sort_u = b.sort(lu);
        let type_u = b.sort(b.l_succ(lu));

        let list_n = b.name(&["List"]);
        let nil_n = b.name(&["List", "nil"]);
        let cons_n = b.name(&["List", "cons"]);
        let list_u = b.cnst(list_n, &[lu]);
        let list_0 = b.cnst(list_n, &[l0]);

        if bad_list_kind == 0 {
            // Forged `List.{u} : Sort u -> Sort u`
            b.add_axiom(list_n, Box::new([u_n]), b.pi(&[sort_u], sort_u));
            b.add_axiom(
                nil_n,
                Box::new([u_n]),
                b.pi(&[sort_u], b.app(list_u, &[b.bvar(0)])),
            );
            b.add_axiom(
                cons_n,
                Box::new([u_n]),
                b.pi(
                    &[sort_u, b.bvar(0), b.app(list_u, &[b.bvar(1)])],
                    b.app(list_u, &[b.bvar(2)]),
                ),
            );
        } else {
            // Canonical `List.{u} : Type u -> Type u` but forged `List.nil.{u} : (α : Type u) -> List.{0} α`
            b.add_axiom(list_n, Box::new([u_n]), b.pi(&[type_u], type_u));
            b.add_axiom(
                nil_n,
                Box::new([u_n]),
                b.pi(&[type_u], b.app(list_0, &[b.bvar(0)])),
            );
            b.add_axiom(
                cons_n,
                Box::new([u_n]),
                b.pi(
                    &[type_u, b.bvar(0), b.app(list_u, &[b.bvar(1)])],
                    b.app(list_u, &[b.bvar(2)]),
                ),
            );
        }

        let (char_n, char_mk_n) = b.add_char(nat_n);
        let (str_n, ba_n) = b.add_string_of_byte_array();
        let nat_c = b.cnst(nat_n, &[]);
        let char_c = b.cnst(char_n, &[]);
        let str_c = b.cnst(str_n, &[]);
        let ba_c = b.cnst(ba_n, &[]);
        let list0_char = b.app(list_0, &[char_c]);

        b.add_def(
            b.name(&["Char", "ofNat"]),
            b.pi(&[nat_c], char_c),
            b.lam(&[nat_c], b.app(b.cnst(char_mk_n, &[]), &[b.bvar(0)])),
        );
        let ba_mk = b.cnst(b.name(&["ByteArray", "mk"]), &[]);
        let utf8_intro = b.cnst(b.name(&["ByteArray", "IsValidUTF8", "intro"]), &[]);
        let of_ba = b.cnst(b.name(&["String", "ofByteArray"]), &[]);
        let dummy_str = b.app(of_ba, &[ba_mk, b.app(utf8_intro, &[ba_mk])]);
        let _ = ba_c;
        b.add_def(
            b.name(&["String", "ofList"]),
            b.pi(&[list0_char], str_c),
            b.lam(&[list0_char], dummy_str),
        );

        let eq_l1 = b.cnst(eq_n, &[l1]);
        let refl_l1 = b.cnst(refl_n, &[l1]);
        let lit_a = b.lit_str("a");
        b.add_thm(
            b.name(&["trigger_forged_axiom_list"]),
            b.app(eq_l1, &[str_c, lit_a, dummy_str]),
            b.app(refl_l1, &[str_c, dummy_str]),
        );

        let arena = b.finish();
        let out = check_strict(&arena);
        assert!(
            matches!(out, KernelOutcome::Rejected(_)),
            "forged axiom List variant {bad_list_kind} MUST be rejected, got {out:?}"
        );
    }
}

#[test]
fn issue366_non_canonical_bool_blocks_nat_beq_shortcut() {
    // Non-canonical `inductive Bool : Type 0 | false | true | maybe` (3 ctors)
    // with `def Nat.beq (_ _ : Nat) : Bool := Bool.maybe`.
    // Because `bool_canonical` is false, `Nat.beq 0 0` MUST NOT natively reduce to `Bool.true`:
    //   - `Eq Bool (Nat.beq 0 0) Bool.maybe` MUST be Accepted
    //   - `Eq Bool (Nat.beq 0 0) Bool.true`  MUST be Rejected
    let build_arena = |claim_true: bool| {
        let b = Builder::new();
        let (eq_n, refl_n) = b.add_eq();
        let (_nat_n, zero_n, _succ_n) = b.add_nat();
        let nat_c = b.cnst(_nat_n, &[]);
        let zero_c = b.cnst(zero_n, &[]);

        let type0 = b.type0();
        let l1 = b.l_succ(LevelId::ZERO);
        let u_n = b.name(&["u"]);
        let sort_u = b.sort(b.l_param(u_n));

        let bool_n = b.name(&["Bool"]);
        let bf_n = b.name(&["Bool", "false"]);
        let bt_n = b.name(&["Bool", "true"]);
        let bm_n = b.name(&["Bool", "maybe"]);
        let brec_n = b.name(&["Bool", "rec"]);
        let bool_c = b.cnst(bool_n, &[]);
        let bf_c = b.cnst(bf_n, &[]);
        let bt_c = b.cnst(bt_n, &[]);
        let bm_c = b.cnst(bm_n, &[]);

        let mot = b.pi(&[bool_c], sort_u);
        let mf = b.app(b.bvar(0), &[bf_c]);
        let mt = b.app(b.bvar(1), &[bt_c]);
        let mm = b.app(b.bvar(2), &[bm_c]);
        let rec_ty = b.pi(&[mot, mf, mt, mm, bool_c], b.app(b.bvar(4), &[b.bvar(0)]));
        let rhs_f = b.lam(&[mot, mf, mt, mm], b.bvar(2));
        let rhs_t = b.lam(&[mot, mf, mt, mm], b.bvar(1));
        let rhs_m = b.lam(&[mot, mf, mt, mm], b.bvar(0));
        b.push_inductive_block(
            vec![InductiveInfo {
                name: bool_n,
                level_params: Box::default(),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([bool_n]),
                ctors: Box::new([bf_n, bt_n, bm_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: bf_n,
                    level_params: Box::default(),
                    ty: bool_c,
                    indep_ind: bool_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: bt_n,
                    level_params: Box::default(),
                    ty: bool_c,
                    indep_ind: bool_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: bm_n,
                    level_params: Box::default(),
                    ty: bool_c,
                    indep_ind: bool_n,
                    cidx: 2,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: brec_n,
                level_params: Box::new([u_n]),
                ty: rec_ty,
                all: Box::new([bool_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 3,
                rules: Box::new([
                    RecursorRule {
                        ctor: bf_n,
                        nfields: 0,
                        rhs: rhs_f,
                    },
                    RecursorRule {
                        ctor: bt_n,
                        nfields: 0,
                        rhs: rhs_t,
                    },
                    RecursorRule {
                        ctor: bm_n,
                        nfields: 0,
                        rhs: rhs_m,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        let beq_n = b.name(&["Nat", "beq"]);
        b.add_def(
            beq_n,
            b.pi(&[nat_c, nat_c], bool_c),
            b.lam(&[nat_c, nat_c], bm_c),
        );
        let beq_0_0 = b.app(b.cnst(beq_n, &[]), &[zero_c, zero_c]);
        let eq_l1 = b.cnst(eq_n, &[l1]);
        let refl_l1 = b.cnst(refl_n, &[l1]);
        let rhs = if claim_true { bt_c } else { bm_c };
        b.add_thm(
            b.name(&["check_beq"]),
            b.app(eq_l1, &[bool_c, beq_0_0, rhs]),
            b.app(refl_l1, &[bool_c, rhs]),
        );
        b.finish()
    };

    let accept_out = check_strict(&build_arena(false));
    assert!(
        matches!(accept_out, KernelOutcome::Accepted),
        "Nat.beq 0 0 = Bool.maybe under non-canonical Bool must be Accepted, got {accept_out:?}"
    );
    let reject_out = check_strict(&build_arena(true));
    assert!(
        matches!(reject_out, KernelOutcome::Rejected(_)),
        "Nat.beq 0 0 = Bool.true under non-canonical Bool must be Rejected, got {reject_out:?}"
    );
}

#[test]
fn issue366_iter_non_canonical_nat_succ_stripping_requires_nat_canonical() {
    // Same non-canonical `Nat` (`Nat.succ` is a constant `def`), nested inside 110 layers of
    // `Box.step` (> NATIVE_DEPTH_LIMIT = 96 in release and 20 in debug) so `equality::eq`
    // transitions into `eq_iter_compare` even under default cargo features (without `force-iter`).
    let b = Builder::new();
    let (eq_n, refl_n) = b.add_eq();
    let u_n = b.name(&["u"]);
    let lu = b.l_param(u_n);
    let sort_u = b.sort(lu);
    let type0 = b.type0();

    let nat_n = b.name(&["Nat"]);
    let a_n = b.name(&["Nat", "a"]);
    let b_n = b.name(&["Nat", "b"]);
    let rec_n = b.name(&["Nat", "rec"]);
    let nat_c = b.cnst(nat_n, &[]);
    let a_c = b.cnst(a_n, &[]);
    let b_c = b.cnst(b_n, &[]);
    let mot = b.pi(&[nat_c], sort_u);
    let ma = b.app(b.bvar(0), &[a_c]);
    let mb = b.app(b.bvar(1), &[b_c]);
    let rec_ty = b.pi(&[mot, ma, mb, nat_c], b.app(b.bvar(3), &[b.bvar(0)]));
    let rhs_a = b.lam(&[mot, ma, mb], b.bvar(1));
    let rhs_b = b.lam(&[mot, ma, mb], b.bvar(0));
    b.push_inductive_block(
        vec![InductiveInfo {
            name: nat_n,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([nat_n]),
            ctors: Box::new([a_n, b_n]),
            num_nested: 0,
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: a_n,
                level_params: Box::default(),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: b_n,
                level_params: Box::default(),
                ty: nat_c,
                indep_ind: nat_n,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: rec_n,
            level_params: Box::new([u_n]),
            ty: rec_ty,
            all: Box::new([nat_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: a_n,
                    nfields: 0,
                    rhs: rhs_a,
                },
                RecursorRule {
                    ctor: b_n,
                    nfields: 0,
                    rhs: rhs_b,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    // `inductive Box : Type 0 | leaf : Nat -> Box | step : Box -> Box`
    let box_n = b.name(&["Box"]);
    let leaf_n = b.name(&["Box", "leaf"]);
    let step_n = b.name(&["Box", "step"]);
    let box_rec_n = b.name(&["Box", "rec"]);
    let box_c = b.cnst(box_n, &[]);
    let leaf_c = b.cnst(leaf_n, &[]);
    let step_c = b.cnst(step_n, &[]);
    let b_mot = b.pi(&[box_c], sort_u);
    let b_ml = b.pi(&[nat_c], b.app(b.bvar(1), &[b.app(leaf_c, &[b.bvar(0)])]));
    let b_ms = b.pi(
        &[box_c, b.app(b.bvar(2), &[b.bvar(0)])],
        b.app(b.bvar(3), &[b.app(step_c, &[b.bvar(1)])]),
    );
    let b_rec_ty = b.pi(&[b_mot, b_ml, b_ms, box_c], b.app(b.bvar(3), &[b.bvar(0)]));
    let b_rhs_l = b.lam(&[b_mot, b_ml, b_ms, nat_c], b.app(b.bvar(2), &[b.bvar(0)]));
    let b_rhs_s = b.lam(
        &[b_mot, b_ml, b_ms, box_c],
        b.app(
            b.bvar(1),
            &[
                b.bvar(0),
                b.app(
                    b.cnst(box_rec_n, &[lu]),
                    &[b.bvar(3), b.bvar(2), b.bvar(1), b.bvar(0)],
                ),
            ],
        ),
    );
    b.push_inductive_block(
        vec![InductiveInfo {
            name: box_n,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([box_n]),
            ctors: Box::new([leaf_n, step_n]),
            num_nested: 0,
            is_rec: true,
            is_unsafe: false,
            is_reflexive: false,
        }],
        vec![
            ConstructorInfo {
                name: leaf_n,
                level_params: Box::default(),
                ty: b.pi(&[nat_c], box_c),
                indep_ind: box_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            },
            ConstructorInfo {
                name: step_n,
                level_params: Box::default(),
                ty: b.pi(&[box_c], box_c),
                indep_ind: box_n,
                cidx: 1,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            },
        ],
        vec![RecursorInfo {
            name: box_rec_n,
            level_params: Box::new([u_n]),
            ty: b_rec_ty,
            all: Box::new([box_n]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 2,
            rules: Box::new([
                RecursorRule {
                    ctor: leaf_n,
                    nfields: 1,
                    rhs: b_rhs_l,
                },
                RecursorRule {
                    ctor: step_n,
                    nfields: 1,
                    rhs: b_rhs_s,
                },
            ]),
            k: false,
            is_unsafe: false,
        }],
    );

    let succ_n = b.name(&["Nat", "succ"]);
    b.add_def(succ_n, b.pi(&[nat_c], nat_c), b.lam(&[nat_c], a_c));
    let succ_c = b.cnst(succ_n, &[]);
    // Use an opaque axiom `wrap : Box -> Box` (not a Type constructor, so never inline-peeled)
    // nested 270 deep (> NATIVE_DEPTH_LIMIT in both debug=20 and release=256) so `eq` is
    // guaranteed to transition into `eq_iter_compare` before reaching `Nat.succ`.
    let wrap_n = b.name(&["wrap"]);
    b.push_decl(Decl::Axiom {
        name: wrap_n,
        level_params: Box::default(),
        ty: b.pi(&[box_c], box_c),
        is_unsafe: false,
    });
    let wrap_c = b.cnst(wrap_n, &[]);
    let mut lhs = b.app(leaf_c, &[b.app(succ_c, &[a_c])]);
    let mut rhs = b.app(leaf_c, &[b.app(succ_c, &[b_c])]);
    for _ in 0..270 {
        lhs = b.app(wrap_c, &[lhs]);
        rhs = b.app(wrap_c, &[rhs]);
    }

    let eq_l1 = b.cnst(eq_n, &[b.l_succ(LevelId::ZERO)]);
    let refl_l1 = b.cnst(refl_n, &[b.l_succ(LevelId::ZERO)]);
    b.add_thm(
        b.name(&["iter_non_canonical_nat_succ_eq"]),
        b.app(eq_l1, &[box_c, lhs, rhs]),
        b.app(refl_l1, &[box_c, lhs]),
    );

    let arena = b.finish();
    let out = check_strict(&arena);
    assert!(
        matches!(out, KernelOutcome::Accepted),
        "iterative eq_iter_compare must not strip non-canonical Nat.succ, got {out:?}"
    );
}

#[test]
fn issue366_validate_string_expansion_does_not_desync_level_roots() {
    // Regression caught by `navier-stokes-euler`: calling `self.h.levels.bind` inside
    // `validate_string_expansion` without going through `Check::root` leaves zero holes in
    // `self.h.roots`, causing a later declaration reusing `List.{u}`'s parameter list `[u]`
    // in the same `Check` worker to fail with `UNDECLARED_LEVEL_PARAM`.
    let b = Builder::new();
    let (eq_n, refl_n) = b.add_eq();
    let (nat_n, _, _) = b.add_nat();
    let (list_n, nil_n, cons_n) = b.add_list();
    let (char_n, char_mk_n) = b.add_char(nat_n);
    let (str_n, str_mk_n) = b.add_string_mk(list_n, char_n);

    let nat_c = b.cnst(nat_n, &[]);
    let char_c = b.cnst(char_n, &[]);
    let str_c = b.cnst(str_n, &[]);
    let list_char = b.app(b.cnst(list_n, &[LevelId::ZERO]), &[char_c]);

    let char_of_nat_n = b.name(&["Char", "ofNat"]);
    b.add_def(
        char_of_nat_n,
        b.pi(&[nat_c], char_c),
        b.lam(&[nat_c], b.app(b.cnst(char_mk_n, &[]), &[b.bvar(0)])),
    );
    let str_of_list_n = b.name(&["String", "ofList"]);
    b.add_def(
        str_of_list_n,
        b.pi(&[list_char], str_c),
        b.lam(&[list_char], b.app(b.cnst(str_mk_n, &[]), &[b.bvar(0)])),
    );

    // 1. Trigger `validate_string_expansion` inside a declaration that also calls `root`
    //    for a different universe param list `[v]` and then `[u]` (same param name as `List.{u}`).
    let u_n = b.name(&["u"]);
    let v_n = b.name(&["v"]);
    let lu = b.l_param(u_n);
    let lv = b.l_param(v_n);
    let sort_u = b.sort(lu);
    let sort_v = b.sort(lv);
    let type_u = b.sort(b.l_succ(lu));
    let type_v = b.sort(b.l_succ(lv));

    let id_v_n = b.name(&["idV"]);
    b.push_decl(Decl::Definition {
        name: id_v_n,
        level_params: Box::new([v_n]),
        ty: b.pi(&[sort_v], sort_v),
        val: b.lam(&[sort_v], b.bvar(0)),
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([id_v_n]),
    });
    let id_u_n = b.name(&["idU"]);
    b.push_decl(Decl::Definition {
        name: id_u_n,
        level_params: Box::new([u_n]),
        ty: b.pi(&[sort_u], sort_u),
        val: b.lam(&[sort_u], b.bvar(0)),
        hints: ReducibilityHints::Regular(1),
        safety: DefinitionSafety::Safe,
        all: Box::new([id_u_n]),
    });

    // Build a single theorem body that:
    //  - expands `"a"` (runs `validate_string_expansion`),
    //  - instantiates `idV.{v}` (grows `self.h.roots`),
    //  - instantiates `idU.{u}` (would hit the zero hole at `self.h.roots[sub_u]` if desynced!).
    let nil_char = b.app(b.cnst(nil_n, &[LevelId::ZERO]), &[char_c]);
    let ch_a = b.app(b.cnst(char_of_nat_n, &[]), &[b.nat_u64(97)]);
    let list_a = b.app(b.cnst(cons_n, &[LevelId::ZERO]), &[char_c, ch_a, nil_char]);
    let lhs = b.proj(str_n, 0, b.lit_str("a"));
    let eq_l1 = b.cnst(eq_n, &[b.l_succ(LevelId::ZERO)]);
    let refl_l1 = b.cnst(refl_n, &[b.l_succ(LevelId::ZERO)]);
    let str_eq_ty = b.app(eq_l1, &[list_char, lhs, list_a]);
    let str_eq_pf = b.app(refl_l1, &[list_char, lhs]);

    let id_v_use = b.app(b.cnst(id_v_n, &[b.l_succ(lv)]), &[sort_v]);
    let id_u_use = b.app(b.cnst(id_u_n, &[b.l_succ(lu)]), &[sort_u]);
    let combined_ty = b.pi(
        &[
            str_eq_ty,
            b.app(
                b.cnst(eq_n, &[b.l_succ(b.l_succ(lv))]),
                &[type_v, id_v_use, sort_v],
            ),
            b.app(
                b.cnst(eq_n, &[b.l_succ(b.l_succ(lu))]),
                &[type_u, id_u_use, sort_u],
            ),
        ],
        str_eq_ty,
    );
    let combined_val = b.lam(
        &[
            str_eq_ty,
            b.app(
                b.cnst(eq_n, &[b.l_succ(b.l_succ(lv))]),
                &[type_v, id_v_use, sort_v],
            ),
            b.app(
                b.cnst(eq_n, &[b.l_succ(b.l_succ(lu))]),
                &[type_u, id_u_use, sort_u],
            ),
        ],
        str_eq_pf,
    );
    b.push_decl(Decl::Theorem {
        name: b.name(&["str_expand_then_poly_u_and_v"]),
        level_params: Box::new([u_n, v_n]),
        ty: combined_ty,
        val: combined_val,
        all: Box::new([b.name(&["str_expand_then_poly_u_and_v"])]),
    });

    let arena = b.finish();
    let out = check_strict(&arena);
    assert!(
        matches!(out, KernelOutcome::Accepted),
        "validate_string_expansion must not desync Check::root / h.levels.subs, got {out:?}"
    );
}
