//! Issue #14: end-to-end boundary tests for `kernel::quot` and `kernel::inductive`,
//! exercised through the public `check_arena` kernel API.

use sieve::arena::intern::GlobalArena;
use sieve::kernel::decl::check_arena;
use sieve::types::*;
use std::cell::RefCell;

struct B(RefCell<GlobalArena>);

#[derive(Clone, Copy)]
struct Q {
    eq: NameId,
    q: NameId,
    mk: NameId,
    lift: NameId,
    ind: NameId,
    u: NameId,
    v: NameId,
    lu: LevelId,
    lv: LevelId,
}

type Forge = fn(&B, &Q) -> ExprId;

impl B {
    fn new() -> Self {
        Self(RefCell::new(GlobalArena::new()))
    }
    fn name(&self, path: &[&str]) -> NameId {
        path.iter().fold(NameId::ANONYMOUS, |p, s| {
            self.0.borrow_mut().intern_name_str(p, s)
        })
    }
    fn level(&self, n: LevelNode) -> LevelId {
        self.0.borrow_mut().intern_level(n)
    }
    fn bv(&self, i: u32) -> ExprId {
        self.0.borrow_mut().intern_bvar(i)
    }
    fn sort(&self, l: LevelId) -> ExprId {
        self.0.borrow_mut().intern_sort(l)
    }
    fn s0(&self) -> ExprId {
        self.sort(LevelId::ZERO)
    }
    fn cnst(&self, n: NameId, ls: &[LevelId]) -> ExprId {
        self.0.borrow_mut().intern_const(n, ls)
    }
    fn mdata(&self, e: ExprId) -> ExprId {
        self.0.borrow_mut().intern_mdata(e)
    }
    fn app(&self, f: ExprId, args: &[ExprId]) -> ExprId {
        args.iter()
            .fold(f, |f, &x| self.0.borrow_mut().intern_app(f, x))
    }
    fn pi(&self, doms: &[ExprId], body: ExprId) -> ExprId {
        doms.iter().rev().fold(body, |y, &d| {
            self.0
                .borrow_mut()
                .intern_forall(NameId::ANONYMOUS, d, y, BinderInfo::Default)
        })
    }
    fn lam(&self, doms: &[ExprId], body: ExprId) -> ExprId {
        doms.iter().rev().fold(body, |y, &d| {
            self.0
                .borrow_mut()
                .intern_lam(NameId::ANONYMOUS, d, y, BinderInfo::Default)
        })
    }
    fn rel(&self, body: ExprId) -> ExprId {
        self.pi(&[self.bv(0), self.bv(1)], body)
    }
    fn push_decl(&self, d: Decl) {
        self.0.borrow_mut().push_decl(d);
    }
    fn push_ind(
        &self,
        types: Vec<InductiveInfo>,
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) {
        self.0.borrow_mut().push_inductive_block(types, ctors, recs);
    }
    fn finish(self) -> GlobalArena {
        let mut a = self.0.into_inner();
        a.finalize_readonly();
        a
    }
    fn quot(&self) -> Q {
        let (u, v) = (self.name(&["u"]), self.name(&["v"]));
        Q {
            eq: self.name(&["Eq"]),
            q: self.name(&["Quot"]),
            mk: self.name(&["Quot", "mk"]),
            lift: self.name(&["Quot", "lift"]),
            ind: self.name(&["Quot", "ind"]),
            lu: self.level(LevelNode::Param(u)),
            lv: self.level(LevelNode::Param(v)),
            u,
            v,
        }
    }
    fn add_eq(&self, q: &Q) {
        let su = self.sort(q.lu);
        let eq_c = self.cnst(q.eq, &[q.lu]);
        let refl_n = self.name(&["Eq", "refl"]);
        let refl_c = self.cnst(refl_n, &[q.lu]);
        let rec_n = self.name(&["Eq", "rec"]);
        let m_u = self.name(&["u_1"]);
        let lm_u = self.level(LevelNode::Param(m_u));
        let sort_mu = self.sort(lm_u);

        let eq_ty = self.pi(&[su, self.bv(0), self.bv(1)], self.s0());
        let refl_ty = self.pi(
            &[su, self.bv(0)],
            self.app(eq_c, &[self.bv(1), self.bv(0), self.bv(0)]),
        );
        let mot_ty = self.pi(
            &[
                self.bv(1),
                self.app(eq_c, &[self.bv(2), self.bv(1), self.bv(0)]),
            ],
            sort_mu,
        );
        let min_ty = self.app(
            self.bv(0),
            &[self.bv(1), self.app(refl_c, &[self.bv(2), self.bv(1)])],
        );
        let rec_ty = self.pi(
            &[
                su,
                self.bv(0),
                mot_ty,
                min_ty,
                self.bv(3),
                self.app(eq_c, &[self.bv(4), self.bv(3), self.bv(0)]),
            ],
            self.app(self.bv(3), &[self.bv(1), self.bv(0)]),
        );
        let rhs = self.lam(&[su, self.bv(0), mot_ty, min_ty], self.bv(0));
        self.push_ind(
            vec![InductiveInfo {
                name: q.eq,
                level_params: Box::new([q.u]),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: Box::new([q.eq]),
                ctors: Box::new([refl_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: refl_n,
                level_params: Box::new([q.u]),
                ty: refl_ty,
                indep_ind: q.eq,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([m_u, q.u]),
                ty: rec_ty,
                all: Box::new([q.eq]),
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
    }
    fn quot_t(&self, q: &Q, rel: ExprId, result: ExprId) -> ExprId {
        self.pi(&[self.sort(q.lu), rel], result)
    }
    fn lift_sig(&self, q: &Q, eq: ExprId) -> ExprId {
        let (fa, fb) = (
            self.app(self.bv(3), &[self.bv(2)]),
            self.app(self.bv(3), &[self.bv(1)]),
        );
        let h = self.pi(
            &[
                self.bv(3),
                self.bv(4),
                self.app(self.bv(4), &[self.bv(1), self.bv(0)]),
            ],
            self.app(eq, &[self.bv(4), fa, fb]),
        );
        self.pi(
            &[
                self.sort(q.lu),
                self.rel(self.s0()),
                self.sort(q.lv),
                self.pi(&[self.bv(2)], self.bv(1)),
                h,
                self.app(q.qc(self), &[self.bv(4), self.bv(3)]),
            ],
            self.bv(3),
        )
    }
    fn ind_sig(&self, q: &Q, beta: ExprId, mkc: ExprId) -> ExprId {
        let (be, mk) = (
            self.pi(&[self.app(q.qc(self), &[self.bv(1), self.bv(0)])], beta),
            self.pi(
                &[self.bv(2)],
                self.app(
                    self.bv(1),
                    &[self.app(mkc, &[self.bv(3), self.bv(2), self.bv(0)])],
                ),
            ),
        );
        self.pi(
            &[
                self.sort(q.lu),
                self.rel(self.s0()),
                be,
                mk,
                self.app(q.qc(self), &[self.bv(3), self.bv(2)]),
            ],
            self.app(self.bv(2), &[self.bv(0)]),
        )
    }
    fn quot_sig(&self, q: &Q, kind: QuotKind) -> ExprId {
        match kind {
            QuotKind::Type => self.quot_t(q, self.rel(self.s0()), self.sort(q.lu)),
            QuotKind::Ctor => self.quot_t(
                q,
                self.rel(self.s0()),
                self.pi(
                    &[self.bv(1)],
                    self.app(q.qc(self), &[self.bv(2), self.bv(1)]),
                ),
            ),
            QuotKind::Lift => self.lift_sig(q, self.cnst(q.eq, &[q.lv])),
            QuotKind::Ind => self.ind_sig(q, self.s0(), q.mkc(self)),
        }
    }
    fn push_quot(&self, q: &Q, kind: QuotKind, ty: ExprId) {
        let (name, lps) = q.decl(kind);
        self.push_decl(Decl::Quot {
            name,
            level_params: lps.into_boxed_slice(),
            ty,
            kind,
        });
    }
}

impl Q {
    fn qc(self, b: &B) -> ExprId {
        b.cnst(self.q, &[self.lu])
    }
    fn mkc(self, b: &B) -> ExprId {
        b.cnst(self.mk, &[self.lu])
    }
    fn decl(self, kind: QuotKind) -> (NameId, Vec<NameId>) {
        match kind {
            QuotKind::Type => (self.q, vec![self.u]),
            QuotKind::Ctor => (self.mk, vec![self.u]),
            QuotKind::Lift => (self.lift, vec![self.u, self.v]),
            QuotKind::Ind => (self.ind, vec![self.u]),
        }
    }
}

#[test]
fn quot_signatures_and_environment_gates() {
    // 1. Full legal Quot suite with Eq accepted.
    {
        let b = B::new();
        let q = b.quot();
        b.add_eq(&q);
        for kind in [
            QuotKind::Type,
            QuotKind::Ctor,
            QuotKind::Lift,
            QuotKind::Ind,
        ] {
            b.push_quot(&q, kind, b.quot_sig(&q, kind));
        }
        assert!(matches!(check_arena(&b.finish()), KernelOutcome::Accepted));
    }

    // 2. `Sort (imax u 0)` is Prop (`imax u 0 == 0`), so relation returning `Sort (imax u 0)` is legal.
    {
        let b = B::new();
        let q = b.quot();
        b.add_eq(&q);
        let imax_u_0 = b.sort(b.level(LevelNode::IMax(q.lu, LevelId::ZERO)));
        let ty = b.quot_t(&q, b.rel(imax_u_0), b.sort(q.lu));
        b.push_quot(&q, QuotKind::Type, ty);
        assert!(matches!(check_arena(&b.finish()), KernelOutcome::Accepted));
    }

    // 3. Forged signatures must all be rejected.
    let cases: &[(QuotKind, Forge)] = &[
        (QuotKind::Type, |b, q| {
            let su = b.sort(q.lu);
            b.quot_t(q, b.rel(su), su)
        }),
        (QuotKind::Ctor, |b, q| {
            b.quot_t(
                q,
                b.rel(b.s0()),
                b.pi(&[b.bv(0)], b.app(q.qc(b), &[b.bv(2), b.bv(1)])),
            )
        }),
        (QuotKind::Lift, |b, q| b.lift_sig(q, b.cnst(q.eq, &[q.lu]))),
        (QuotKind::Lift, |b, q| b.lift_sig(q, b.cnst(q.mk, &[q.lv]))),
        (QuotKind::Ind, |b, q| {
            b.ind_sig(q, b.sort(b.level(LevelNode::Succ(LevelId::ZERO))), q.mkc(b))
        }),
    ];
    for &(kind, forge) in cases {
        let b = B::new();
        let q = b.quot();
        b.add_eq(&q);
        if kind != QuotKind::Type {
            b.push_quot(&q, QuotKind::Type, b.quot_sig(&q, QuotKind::Type));
        }
        if kind == QuotKind::Ind {
            b.push_quot(&q, QuotKind::Ctor, b.quot_sig(&q, QuotKind::Ctor));
        }
        b.push_quot(&q, kind, forge(&b, &q));
        let out = check_arena(&b.finish());
        assert!(
            matches!(out, KernelOutcome::Rejected(_)),
            "forged {kind:?} must reject, got {out:?}"
        );
    }

    // 4. Missing prerequisites & duplicates must reject.
    // Quot.lift without Quot
    {
        let b = B::new();
        let q = b.quot();
        b.add_eq(&q);
        b.push_quot(&q, QuotKind::Lift, b.quot_sig(&q, QuotKind::Lift));
        assert!(matches!(
            check_arena(&b.finish()),
            KernelOutcome::Rejected(_)
        ));
    }
    // Quot.lift without Eq
    {
        let b = B::new();
        let q = b.quot();
        b.push_quot(&q, QuotKind::Type, b.quot_sig(&q, QuotKind::Type));
        b.push_quot(&q, QuotKind::Lift, b.quot_sig(&q, QuotKind::Lift));
        assert!(matches!(
            check_arena(&b.finish()),
            KernelOutcome::Rejected(_)
        ));
    }
    // Quot.ind without Quot.mk
    {
        let b = B::new();
        let q = b.quot();
        b.add_eq(&q);
        b.push_quot(&q, QuotKind::Type, b.quot_sig(&q, QuotKind::Type));
        b.push_quot(&q, QuotKind::Ind, b.quot_sig(&q, QuotKind::Ind));
        assert!(matches!(
            check_arena(&b.finish()),
            KernelOutcome::Rejected(_)
        ));
    }
    // Duplicate Quot.mk
    {
        let b = B::new();
        let q = b.quot();
        b.add_eq(&q);
        b.push_quot(&q, QuotKind::Type, b.quot_sig(&q, QuotKind::Type));
        b.push_quot(&q, QuotKind::Ctor, b.quot_sig(&q, QuotKind::Ctor));
        b.push_quot(&q, QuotKind::Ctor, b.quot_sig(&q, QuotKind::Ctor));
        assert!(matches!(
            check_arena(&b.finish()),
            KernelOutcome::Rejected(_)
        ));
    }
    // Wrong universe arity and duplicate universe param on Quot.lift
    {
        let b = B::new();
        let q = b.quot();
        b.add_eq(&q);
        b.push_quot(&q, QuotKind::Type, b.quot_sig(&q, QuotKind::Type));
        b.push_decl(Decl::Quot {
            name: q.lift,
            level_params: Box::new([q.u, q.u]),
            ty: b.quot_sig(&q, QuotKind::Lift),
            kind: QuotKind::Lift,
        });
        assert!(matches!(
            check_arena(&b.finish()),
            KernelOutcome::Rejected(_)
        ));
    }
}

#[test]
fn inductive_block_positivity_and_mdata_boundaries() {
    // 1. Valid `Nat` with MData-wrapped recursive field accepted.
    {
        let b = B::new();
        let u = b.name(&["u"]);
        let lu = b.level(LevelNode::Param(u));
        let su = b.sort(lu);
        let type0 = b.sort(b.level(LevelNode::Succ(LevelId::ZERO)));
        let n = b.name(&["Nat"]);
        let z = b.name(&["Nat", "zero"]);
        let s = b.name(&["Nat", "succ"]);
        let r = b.name(&["Nat", "rec"]);
        let cn = b.cnst(n, &[]);
        let cz = b.cnst(z, &[]);
        let cs = b.cnst(s, &[]);
        let cr = b.cnst(r, &[lu]);
        let mot = b.pi(&[cn], su);
        let mz = b.app(b.bv(0), &[cz]);
        let ms = b.pi(
            &[cn, b.app(b.bv(2), &[b.bv(0)])],
            b.app(b.bv(3), &[b.app(cs, &[b.bv(1)])]),
        );
        let rec_ty = b.pi(&[mot, mz, ms, cn], b.app(b.bv(3), &[b.bv(0)]));
        let rhs_z = b.lam(&[mot, mz, ms], b.bv(1));
        let rhs_s = b.lam(
            &[mot, mz, ms, cn],
            b.app(
                b.bv(1),
                &[b.bv(0), b.app(cr, &[b.bv(3), b.bv(2), b.bv(1), b.bv(0)])],
            ),
        );
        b.push_ind(
            vec![InductiveInfo {
                name: n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n]),
                ctors: Box::new([z, s]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: z,
                    level_params: Box::new([]),
                    ty: cn,
                    indep_ind: n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: s,
                    level_params: Box::new([]),
                    ty: b.pi(&[b.mdata(cn)], cn),
                    indep_ind: n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: r,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: z,
                        nfields: 0,
                        rhs: rhs_z,
                    },
                    RecursorRule {
                        ctor: s,
                        nfields: 1,
                        rhs: rhs_s,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        assert!(matches!(check_arena(&b.finish()), KernelOutcome::Accepted));
    }

    // 2. Negative occurrence `(Bad -> Prop) -> Bad` must be rejected.
    {
        let b = B::new();
        let bad = b.name(&["Bad"]);
        let bm = b.name(&["Bad", "mk"]);
        let br = b.name(&["Bad", "rec"]);
        let cb = b.cnst(bad, &[]);
        let cm = b.cnst(bm, &[]);
        let field_ty = b.pi(&[cb], b.s0());
        let mot = b.pi(&[cb], b.s0());
        let minor = b.pi(&[field_ty], b.app(b.bv(1), &[b.app(cm, &[b.bv(0)])]));
        let rec_ty = b.pi(&[mot, minor, cb], b.app(b.bv(2), &[b.bv(0)]));
        let rhs = b.lam(&[mot, minor, field_ty], b.app(b.bv(1), &[b.bv(0)]));
        b.push_ind(
            vec![InductiveInfo {
                name: bad,
                level_params: Box::new([]),
                ty: b.s0(),
                num_params: 0,
                num_indices: 0,
                all: Box::new([bad]),
                ctors: Box::new([bm]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: true,
            }],
            vec![ConstructorInfo {
                name: bm,
                level_params: Box::new([]),
                ty: b.pi(&[field_ty], cb),
                indep_ind: bad,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: br,
                level_params: Box::new([]),
                ty: rec_ty,
                all: Box::new([bad]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: bm,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        assert!(matches!(
            check_arena(&b.finish()),
            KernelOutcome::Rejected(_)
        ));
    }

    // 3. Recursive occurrence in constructor result index `Idx (Idx p)` must reject.
    {
        let b = B::new();
        let x = b.name(&["Idx"]);
        let xm = b.name(&["Idx", "mk"]);
        let xr = b.name(&["Idx", "rec"]);
        let cx = b.cnst(x, &[]);
        let ix_ty = b.pi(&[b.s0()], b.s0());
        let ctor_ty = b.pi(&[b.s0()], b.app(cx, &[b.app(cx, &[b.bv(0)])]));
        b.push_ind(
            vec![InductiveInfo {
                name: x,
                level_params: Box::new([]),
                ty: ix_ty,
                num_params: 0,
                num_indices: 1,
                all: Box::new([x]),
                ctors: Box::new([xm]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: xm,
                level_params: Box::new([]),
                ty: ctor_ty,
                indep_ind: x,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: xr,
                level_params: Box::new([]),
                ty: b.s0(),
                all: Box::new([x]),
                num_params: 0,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([]),
                k: false,
                is_unsafe: false,
            }],
        );
        assert!(matches!(
            check_arena(&b.finish()),
            KernelOutcome::Rejected(_)
        ));
    }

    // 4. Constructor field in higher universe `inductive BadU : Type 0 | mk : Type 0 -> BadU` must reject.
    {
        let b = B::new();
        let u = b.name(&["u"]);
        let lu = b.level(LevelNode::Param(u));
        let su = b.sort(lu);
        let type0 = b.sort(b.level(LevelNode::Succ(LevelId::ZERO)));
        let n = b.name(&["BadU"]);
        let mk = b.name(&["BadU", "mk"]);
        let r = b.name(&["BadU", "rec"]);
        let cn = b.cnst(n, &[]);
        let cmk = b.cnst(mk, &[]);
        let mot = b.pi(&[cn], su);
        let minor = b.pi(&[type0], b.app(b.bv(1), &[b.app(cmk, &[b.bv(0)])]));
        let rec_ty = b.pi(&[mot, minor, cn], b.app(b.bv(2), &[b.bv(0)]));
        let rhs = b.lam(&[mot, minor, type0], b.app(b.bv(1), &[b.bv(0)]));
        b.push_ind(
            vec![InductiveInfo {
                name: n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n]),
                ctors: Box::new([mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk,
                level_params: Box::new([]),
                ty: b.pi(&[type0], cn),
                indep_ind: n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: r,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        assert!(matches!(
            check_arena(&b.finish()),
            KernelOutcome::Rejected(ref e) if e.code == "CTOR_UNIVERSE_TOO_HIGH"
        ));
    }

    // 5. Single-ctor Prop inductive with non-Prop data field (`Ex : Prop | intro : Type 0 -> Ex`)
    //    claiming large elimination `Ex.rec.{u}` must reject with `REC_LEVEL_PARAMS`.
    {
        let b = B::new();
        let u = b.name(&["u"]);
        let lu = b.level(LevelNode::Param(u));
        let su = b.sort(lu);
        let type0 = b.sort(b.level(LevelNode::Succ(LevelId::ZERO)));
        let n = b.name(&["ExData"]);
        let mk = b.name(&["ExData", "intro"]);
        let r = b.name(&["ExData", "rec"]);
        let cn = b.cnst(n, &[]);
        let cmk = b.cnst(mk, &[]);
        let mot = b.pi(&[cn], su);
        let minor = b.pi(&[type0], b.app(b.bv(1), &[b.app(cmk, &[b.bv(0)])]));
        let rec_ty = b.pi(&[mot, minor, cn], b.app(b.bv(2), &[b.bv(0)]));
        let rhs = b.lam(&[mot, minor, type0], b.app(b.bv(1), &[b.bv(0)]));
        b.push_ind(
            vec![InductiveInfo {
                name: n,
                level_params: Box::new([]),
                ty: b.s0(),
                num_params: 0,
                num_indices: 0,
                all: Box::new([n]),
                ctors: Box::new([mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk,
                level_params: Box::new([]),
                ty: b.pi(&[type0], cn),
                indep_ind: n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: r,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: mk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        assert!(matches!(
            check_arena(&b.finish()),
            KernelOutcome::Rejected(ref e) if e.code == "REC_LEVEL_PARAMS"
        ));
    }
}

#[test]
fn ind205_reflexive_inductive_behind_abbrev_detected_after_whnf() {
    let build = |declared_reflexive: bool| -> GlobalArena {
        let b = B::new();
        let l1 = b.level(LevelNode::Succ(LevelId::ZERO));
        let type0 = b.sort(l1);
        let u = b.name(&["u"]);
        let lu = b.level(LevelNode::Param(u));
        let su = b.sort(lu);

        // `axiom Base : Type 0`
        let base_n = b.name(&["Base"]);
        let base_c = b.cnst(base_n, &[]);
        b.push_decl(Decl::Axiom {
            name: base_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });

        // `abbrev Arrow (X : Type 0) : Type 0 := Base -> X`
        let arrow_n = b.name(&["Arrow"]);
        let arrow_c = b.cnst(arrow_n, &[]);
        b.push_decl(Decl::Definition {
            name: arrow_n,
            level_params: Box::new([]),
            ty: b.pi(&[type0], type0),
            val: b.lam(&[type0], b.pi(&[base_c], b.bv(1))),
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([arrow_n]),
        });

        // `inductive R : Type 0 | mk : Arrow R -> R`
        let r_n = b.name(&["R"]);
        let mk_n = b.name(&["R", "mk"]);
        let rec_n = b.name(&["R", "rec"]);
        let r_c = b.cnst(r_n, &[]);
        let mk_c = b.cnst(mk_n, &[]);
        let rec_c = b.cnst(rec_n, &[lu]);
        let arrow_r = b.app(arrow_c, &[r_c]);

        let mot = b.pi(&[r_c], su);
        let ih_ty = b.pi(&[base_c], b.app(b.bv(2), &[b.app(b.bv(1), &[b.bv(0)])]));
        let minor = b.pi(
            &[arrow_r, ih_ty],
            b.app(b.bv(2), &[b.app(mk_c, &[b.bv(1)])]),
        );
        let rec_ty = b.pi(&[mot, minor, r_c], b.app(b.bv(2), &[b.bv(0)]));
        let ih_arg = b.lam(
            &[base_c],
            b.app(rec_c, &[b.bv(3), b.bv(2), b.app(b.bv(1), &[b.bv(0)])]),
        );
        let rhs = b.lam(&[mot, minor, arrow_r], b.app(b.bv(1), &[b.bv(0), ih_arg]));

        b.push_ind(
            vec![InductiveInfo {
                name: r_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([r_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: declared_reflexive,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::new([]),
                ty: b.pi(&[arrow_r], r_c),
                indep_ind: r_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: rec_n,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([r_n]),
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
        b.finish()
    };

    // Positive: `Arrow R` unfolds via `whnf` to `Base -> R`, so `is_reflexive = true` is accepted.
    assert!(
        matches!(check_arena(&build(true)), KernelOutcome::Accepted),
        "reflexive inductive hidden behind abbrev must accept when is_reflexive = true"
    );

    // Negative: forging `is_reflexive = false` must be rejected with `BAD_IND_FLAGS`.
    let bad_out = check_arena(&build(false));
    assert!(
        matches!(bad_out, KernelOutcome::Rejected(ref e) if e.code == "BAD_IND_FLAGS"),
        "forged is_reflexive = false behind abbrev must reject with BAD_IND_FLAGS, got {bad_out:?}"
    );
}
