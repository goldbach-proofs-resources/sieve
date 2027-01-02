//! Always-on, O(1)-prefiltered symbolic certification for kernel native primitive shortcuts.
//!
//! Runs pure non-native conversion checks (strictly budgeted in steps and heap nodes, with
//! topological declaration visibility `limit = op_ix + 1`) before enabling native shortcuts
//! in [`Primitives`]:
//! - All 14 native binary `Nat.*` operators (`add`, `sub`, `mul`, `pow`, `beq`, `ble`,
//!   `shiftLeft`, `div`, `mod`, `shiftRight`, `gcd`, `land`, `lor`, `xor`), and
//! - Lean 4.38 (`3.2.0`) `ByteArray.size` and `ByteArray.getAsNat!` (including `UInt8.ofNat`).
//!
//! Any candidate that fails certification (forged body, wrong signature, axiom/opaque/unsafe,
//! cyclic/forward reference, or step/heap budget exhaustion) simply has its native shortcut
//! disabled and falls back faithfully to ordinary kernel delta unfolding — achieving
//! 0 false accepts, 0 false rejects, and 0 declines on forged preludes (`bad-prelude/*`).
//!
//! Reused directly by `flk-builtins-audit` via `audit_support` so default mode and
//! `--verify-builtins` share one single source of truth with zero drift.

use rustc_hash::FxHashSet;

use crate::compute::SharedNaturals;
use crate::nat::{NatOp, Primitives};
use crate::source::{
    DeclEntry, DeclKind, Name, ProgramView, BVAR_MASK, E, HIGH_USE, TAG_APP, TAG_BVAR, TAG_BYTES,
    TAG_CONST, TAG_FVAR, TAG_LAM, TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};
use crate::types::NameId;
use crate::{Check, Scope, Val, ABS, V};

/// Default per-check step budget when certifying untrusted programs in `Primitives::new`.
pub(crate) const DEFAULT_CERT_STEP_BUDGET: u64 = 250_000;
/// Default heap node cap when certifying untrusted programs in `Primitives::new`.
pub(crate) const DEFAULT_CERT_HEAP_CAP: usize = 131_072;

/// Set of `Nat.*` binary operators that passed pure non-native symbolic certification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CertifiedNatOps {
    pub add: Option<NameId>,
    pub sub: Option<NameId>,
    pub mul: Option<NameId>,
    pub pow: Option<NameId>,
    pub beq: Option<NameId>,
    pub ble: Option<NameId>,
    pub shift_left: Option<NameId>,
    pub div: Option<NameId>,
    pub mod_n: Option<NameId>,
    pub shift_right: Option<NameId>,
    pub gcd: Option<NameId>,
    pub land: Option<NameId>,
    pub lor: Option<NameId>,
    pub xor: Option<NameId>,
}

impl CertifiedNatOps {
    pub fn get_by_seg(&self, seg: &str) -> Option<NameId> {
        match seg {
            "add" => self.add,
            "sub" => self.sub,
            "mul" => self.mul,
            "pow" => self.pow,
            "beq" => self.beq,
            "ble" => self.ble,
            "shiftLeft" => self.shift_left,
            "div" => self.div,
            "mod" => self.mod_n,
            "shiftRight" => self.shift_right,
            "gcd" => self.gcd,
            "land" => self.land,
            "lor" => self.lor,
            "xor" => self.xor,
            _ => None,
        }
    }
}

/// True iff source expression `e` in `p` contains no loose bound variables.
pub(crate) fn expr_is_closed_bvars(p: &ProgramView<'_>, e: E) -> bool {
    let Some(u) = p.nodes.get(e as usize).map(|n| n.uses) else {
        return false;
    };
    if (u & BVAR_MASK) == 0 {
        return true;
    }
    if (u & HIGH_USE) == 0 {
        return false;
    }
    let mut stack: Vec<(E, u32)> = vec![(e, 0)];
    let mut seen: FxHashSet<(E, u32)> = FxHashSet::default();
    while let Some((cur, depth)) = stack.pop() {
        if !seen.insert((cur, depth)) {
            continue;
        }
        let Some(&node) = p.nodes.get(cur as usize) else {
            return false;
        };
        match node.tag() {
            TAG_BVAR => {
                if node.b() >= depth {
                    return false;
                }
            }
            TAG_APP => {
                stack.push((node.a(), depth));
                stack.push((node.b(), depth));
            }
            TAG_LAM | TAG_PI => {
                stack.push((node.a(), depth));
                stack.push((node.b(), depth.saturating_add(1)));
            }
            TAG_LET => {
                let Some(&(ty, val)) = p.lets.get(node.a() as usize) else {
                    return false;
                };
                stack.push((ty, depth));
                stack.push((val, depth));
                stack.push((node.b(), depth.saturating_add(1)));
            }
            TAG_PROJ => stack.push((node.b(), depth)),
            TAG_SORT | TAG_CONST | TAG_NAT | TAG_STR | TAG_BYTES | TAG_FVAR => {}
            _ => return false,
        }
    }
    true
}

#[inline]
fn is_const0(p: &ProgramView<'_>, e: E, target: Name) -> bool {
    let node = p.expr(e);
    node.tag() == TAG_CONST && node.a() == target && node.b() == 0
}

#[inline]
fn is_bin_sig(p: &ProgramView<'_>, ty: E, a: Name, b: Name, ret: Name) -> bool {
    let n1 = p.expr(ty);
    if n1.tag() != TAG_PI || !is_const0(p, n1.a(), a) {
        return false;
    }
    let n2 = p.expr(n1.b());
    n2.tag() == TAG_PI && is_const0(p, n2.a(), b) && is_const0(p, n2.b(), ret)
}

#[inline]
fn is_type0_sort(p: &ProgramView<'_>, e: E) -> bool {
    let node = p.expr(e);
    node.tag() == TAG_SORT && crate::level::src_level_eq_const(p.levels, &[], node.b(), 1)
}

#[inline]
fn is_type_u_sort(p: &ProgramView<'_>, e: E, u_name: Name) -> bool {
    let node = p.expr(e);
    node.tag() == TAG_SORT
        && crate::level::src_level_eq_param_plus(p.levels, &[u_name], node.b(), u_name, 1)
}

#[inline]
fn is_type_u_to_type_u(p: &ProgramView<'_>, d: DeclEntry) -> bool {
    let ps = p.decl_lists.get(d.params);
    if ps.len() != 1 {
        return false;
    }
    let u_name = ps[0];
    let ty = p.expr(d.ty);
    ty.tag() == TAG_PI && is_type_u_sort(p, ty.a(), u_name) && is_type_u_sort(p, ty.b(), u_name)
}

#[inline]
fn is_nat_to_type0(p: &ProgramView<'_>, d: DeclEntry, nat_n: Name) -> bool {
    if d.params != 0 {
        return false;
    }
    let ty = p.expr(d.ty);
    ty.tag() == TAG_PI && is_const0(p, ty.a(), nat_n) && is_type0_sort(p, ty.b())
}

#[inline]
fn decl_ix(p: &ProgramView<'_>, n: Name) -> Option<u32> {
    if n == 0 {
        return None;
    }
    let &ix = p.by_name.get(n as usize)?;
    ((ix as usize) < p.decls.len()).then_some(ix)
}

#[inline]
fn safe_def_n(
    p: &ProgramView<'_>,
    n: Name,
    expected_lparams: usize,
) -> Option<(u32, DeclEntry, E)> {
    let ix = decl_ix(p, n)?;
    let d = p.decls[ix as usize];
    if p.decl_lists.get(d.params).len() != expected_lparams {
        return None;
    }
    match d.kind {
        DeclKind::Def { rhs, .. } => Some((ix, d, rhs)),
        DeclKind::Axiom
        | DeclKind::Thm(_)
        | DeclKind::Opaque(_)
        | DeclKind::Quot(_)
        | DeclKind::Ind(_)
        | DeclKind::Ctor(_)
        | DeclKind::Rec(_) => None,
    }
}

#[inline]
fn safe_def0(p: &ProgramView<'_>, n: Name) -> Option<(u32, DeclEntry, E)> {
    safe_def_n(p, n, 0)
}

struct BoolBranch {
    major: V,
    false_branch: V,
    true_branch: V,
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum DivModKind {
    Div,
    Mod,
}

#[derive(Copy, Clone)]
enum PairPack {
    PSigma(V),
    Curried,
}

#[derive(Copy, Clone)]
enum PairRecKind {
    Fuel {
        step_prefix: V,
        ih_fvar: V,
        ih_ty: V,
        needs_hq_prop: bool,
    },
    Acc {
        minor: V,
    },
}

struct PairRecHarness {
    pack: PairPack,
    kind: PairRecKind,
}

struct IhHandle {
    pack: PairPack,
    ih_fvar: V,
    ih_ty: V,
}

struct CertTc<'a> {
    c: Check<'a>,
    step_budget: u64,
    next_tok: u32,
    nat_rec_state: Option<Option<Name>>,
    bool_rec_state: Option<Option<Name>>,
    dec_rec_state: Option<Option<Name>>,
    psigma_state: Option<Option<Name>>,
    acc_state: Option<Option<Name>>,
    bitwise_state: Option<Option<Name>>,
}

impl<'a> CertTc<'a> {
    fn new(
        p: &'a ProgramView<'a>,
        base_prim: Primitives,
        naturals: &'a SharedNaturals,
        step_budget: u64,
        heap_cap: usize,
    ) -> Self {
        let mut c = Check::new(p, base_prim, naturals);
        c.heap_cap = heap_cap;
        c.allow_partials = false;
        Self {
            c,
            step_budget,
            next_tok: 1,
            nat_rec_state: None,
            bool_rec_state: None,
            dec_rec_state: None,
            psigma_state: None,
            acc_state: None,
            bitwise_state: None,
        }
    }

    #[inline]
    fn set_limit(&mut self, limit: u32) {
        if self.c.limit != limit {
            self.c.h.equal.clear();
            if limit < self.c.limit {
                self.c.h.eval.clear();
                self.c.h.accel_l1.clear_evp();
                self.c.h.clear_const_eval_cache();
                self.c.h.invalidate_prefix_caches();
            }
            self.c.limit = limit;
        }
    }

    #[inline]
    fn reset_step(&mut self) {
        self.c.steps = 0;
        self.c.depth = 0;
        self.c.budget = self.step_budget;
        self.c.in_speculate = false;
    }

    #[inline]
    fn lvl1(&mut self) -> u32 {
        self.c.h.levels.succ(0)
    }

    #[inline]
    fn mk_const(&mut self, n: Name, lvls: &[u32]) -> V {
        let us = if lvls.is_empty() {
            0
        } else {
            self.c.h.levels.intern_list(lvls)
        };
        self.c.v(Val::Const(n, us))
    }

    #[inline]
    fn call(&mut self, n: Name, args: &[V]) -> V {
        let f = self.mk_const(n, &[]);
        self.c.apps(f, args)
    }

    #[inline]
    fn call_lvls(&mut self, n: Name, lvls: &[u32], args: &[V]) -> V {
        let f = self.mk_const(n, lvls);
        self.c.apps(f, args)
    }

    #[inline]
    fn push_local(&mut self, ty: V) -> V {
        let tok = self.next_tok;
        self.next_tok = self.next_tok.wrapping_add(1).max(1);
        self.c.v(Val::Local(ABS | tok, ty))
    }

    #[inline]
    fn mk_arrow(&mut self, dom: V, body: V) -> V {
        let x = self.push_local(dom);
        self.c.abstract_pi(x, body)
    }

    #[inline]
    fn mk_const_lam(&mut self, dom: V, body: V) -> V {
        let x = self.push_local(dom);
        self.c.abstract_lam(x, body)
    }

    #[inline]
    fn eval(&mut self, e: E) -> Option<V> {
        self.reset_step();
        self.c.eval(e, 0).ok()
    }

    #[inline]
    fn whnf(&mut self, v: V) -> Option<V> {
        self.reset_step();
        self.c.whnf(v).ok()
    }

    #[inline]
    fn infer_type(&mut self, v: V) -> Option<V> {
        self.reset_step();
        self.c.known_type(v).ok()
    }

    #[inline]
    fn infer_whnf(&mut self, v: V) -> Option<V> {
        let ty = self.infer_type(v)?;
        self.whnf(ty)
    }

    #[inline]
    fn is_prop(&mut self, ty: V) -> bool {
        self.reset_step();
        self.c.prop(ty).unwrap_or(false)
    }

    #[inline]
    fn eq_ok(&mut self, a: V, b: V) -> bool {
        self.reset_step();
        self.c.eq(a, b).unwrap_or(false)
    }

    #[inline]
    fn inst(&mut self, scope: Scope, arg: V) -> Option<V> {
        self.reset_step();
        self.c.inst(scope, arg).ok()
    }

    #[inline]
    fn expect_forall(&self, ty: V) -> Option<(V, Scope)> {
        if let Val::Pi(d, s) = self.c.node(ty) {
            Some((d, s))
        } else {
            None
        }
    }

    #[inline]
    fn head_const(&self, v: V) -> Option<Name> {
        if let Val::Const(n, _) = self.c.node(v) {
            Some(n)
        } else {
            None
        }
    }

    #[inline]
    fn head_const0(&self, v: V) -> Option<Name> {
        if let Val::Const(n, 0) = self.c.node(v) {
            Some(n)
        } else {
            None
        }
    }

    #[inline]
    fn unwrap_spine(&self, v: V, out: &mut Vec<V>) -> V {
        out.clear();
        if let Val::App(f, ..) = self.c.node(v) {
            out.extend_from_slice(self.c.slice(v));
            f
        } else {
            v
        }
    }

    fn peel_pi_any(&mut self, ty: V) -> Option<(V, V, V)> {
        let w = self.whnf(ty)?;
        let (dom, body) = self.expect_forall(w)?;
        let v = self.push_local(dom);
        let next = self.inst(body, v)?;
        Some((dom, v, next))
    }

    fn peel_pi_eq(&mut self, ty: V, expected_dom: V) -> Option<(V, V)> {
        let w = self.whnf(ty)?;
        let (dom, body) = self.expect_forall(w)?;
        if !self.eq_ok(dom, expected_dom) {
            return None;
        }
        let v = self.push_local(expected_dom);
        let next = self.inst(body, v)?;
        Some((v, next))
    }

    fn peel_pi_prop(&mut self, ty: V) -> Option<(V, V)> {
        let w = self.whnf(ty)?;
        let (dom, body) = self.expect_forall(w)?;
        if !self.is_prop(dom) {
            return None;
        }
        let v = self.push_local(dom);
        let next = self.inst(body, v)?;
        Some((v, next))
    }

    fn peel_pi_with(&mut self, ty: V, arg: V) -> Option<(V, V)> {
        let w = self.whnf(ty)?;
        let (dom, body) = self.expect_forall(w)?;
        let next = self.inst(body, arg)?;
        Some((dom, next))
    }

    fn extract_bool_branch(&mut self, expr: V, bool_rec: Name) -> Option<BoolBranch> {
        let limit = self.c.limit;
        self.extract_bool_branch_rec(expr, bool_rec, limit, 0)
    }

    fn extract_bool_branch_rec(
        &mut self,
        expr: V,
        bool_rec: Name,
        limit: u32,
        depth: u8,
    ) -> Option<BoolBranch> {
        if depth > 4 {
            return None;
        }
        let reduced = self.whnf(expr)?;
        let mut sp = Vec::new();
        let head = self.unwrap_spine(reduced, &mut sp);
        if self.head_const(head) == Some(bool_rec) && sp.len() >= 4 {
            let mut false_branch = sp[1];
            let mut true_branch = sp[2];
            let major = sp[3];
            for _ in 4..sp.len() {
                let f_ty = self.infer_whnf(false_branch)?;
                let (fd, _) = self.expect_forall(f_ty)?;
                if !self.is_prop(fd) {
                    return None;
                }
                let ef = self.push_local(fd);
                false_branch = self.c.app(false_branch, ef);

                let t_ty = self.infer_whnf(true_branch)?;
                let (td, _) = self.expect_forall(t_ty)?;
                if !self.is_prop(td) {
                    return None;
                }
                let et = self.push_local(td);
                true_branch = self.c.app(true_branch, et);
            }
            return Some(BoolBranch {
                major,
                false_branch,
                true_branch,
            });
        }
        // Commute through certified canonical `Decidable.rec` (e.g. `dite`/`ite` over
        // `Nat.decLe` -> `dite (Nat.ble y x = true)` -> `Bool.decEq (Nat.ble y x) true`).
        if sp.len() >= 5
            && self
                .certified_decidable_rec(limit)
                .is_some_and(|drec| self.head_const(head) == Some(drec))
        {
            let sub = self.extract_bool_branch_rec(sp[4], bool_rec, limit, depth + 1)?;
            let prefix = self.c.apps(head, &sp[..4]);
            let mut false_branch = self.c.app(prefix, sub.false_branch);
            let mut true_branch = self.c.app(prefix, sub.true_branch);
            for _ in 5..sp.len() {
                let f_ty = self.infer_whnf(false_branch)?;
                let (fd, _) = self.expect_forall(f_ty)?;
                if !self.is_prop(fd) {
                    return None;
                }
                let ef = self.push_local(fd);
                false_branch = self.c.app(false_branch, ef);

                let t_ty = self.infer_whnf(true_branch)?;
                let (td, _) = self.expect_forall(t_ty)?;
                if !self.is_prop(td) {
                    return None;
                }
                let et = self.push_local(td);
                true_branch = self.c.app(true_branch, et);
            }
            return Some(BoolBranch {
                major: sub.major,
                false_branch,
                true_branch,
            });
        }
        None
    }

    fn expr_always_eq(&mut self, expr: V, expected: V, bool_rec: Option<Name>) -> bool {
        if self.eq_ok(expr, expected) {
            return true;
        }
        let Some(brec) = bool_rec else {
            return false;
        };
        let Some(br) = self.extract_bool_branch(expr, brec) else {
            return false;
        };
        self.eq_ok(br.false_branch, expected) && self.eq_ok(br.true_branch, expected)
    }

    /// True iff `lhs` is definitionally equal to `rhs`, or commutes through certified
    /// `Decidable.rec`/`Bool.rec` as the `Bool` identity (`false => false`, `true => true`)
    /// over `rhs` (e.g. `Decidable.decide (a % 2 = 1)` reducing to `Nat.beq (a % 2) 1`).
    fn bool_eq_or_eta(&mut self, lhs: V, rhs: V, bool_rec: Name) -> bool {
        if self.eq_ok(lhs, rhs) {
            return true;
        }
        let Some(br) = self.extract_bool_branch(lhs, bool_rec) else {
            return false;
        };
        let fc = self.mk_const(self.c.prim.no, &[]);
        let tc = self.mk_const(self.c.prim.yes, &[]);
        self.eq_ok(br.false_branch, fc)
            && self.eq_ok(br.true_branch, tc)
            && self.eq_ok(br.major, rhs)
    }

    fn check_bool_truth_table(&mut self, op_expr: V, expected: [(bool, bool, bool); 4]) -> bool {
        let false_n = self.c.prim.no;
        let true_n = self.c.prim.yes;
        let fc = self.mk_const(false_n, &[]);
        let tc = self.mk_const(true_n, &[]);
        for (a, b, exp) in expected {
            let app = self
                .c
                .apps(op_expr, &[if a { tc } else { fc }, if b { tc } else { fc }]);
            let Some(red) = self.whnf(app) else {
                return false;
            };
            let got = self.head_const0(red).and_then(|c| {
                if c == false_n {
                    Some(false)
                } else if c == true_n {
                    Some(true)
                } else {
                    None
                }
            });
            if got != Some(exp) {
                return false;
            }
        }
        true
    }

    /// Lazily verify canonical non-K `Nat.rec` (metadata + iota equations at level 1).
    fn certified_nat_rec(&mut self, limit: u32) -> Option<Name> {
        let n = self.c.prim.nat_rec;
        if decl_ix(self.c.p, n)? >= limit {
            return None;
        }
        if let Some(cached) = self.nat_rec_state {
            return cached;
        }
        let ok = (|| -> Option<Name> {
            let p = self.c.p;
            let ix = decl_ix(p, n)?;
            let d = p.decls[ix as usize];
            let DeclKind::Rec(ri) = d.kind else {
                return None;
            };
            let r = &p.recs[ri as usize];
            let (nat, zero, succ) = (self.c.prim.nat, self.c.prim.zero, self.c.prim.succ);
            if r.k
                || p.decl_lists.get(d.params).len() != 1
                || r.params != 0
                || r.indices != 0
                || r.motives != 1
                || r.minors != 2
                || r.all.as_ref() != [nat]
                || r.rules.len() != 2
                || r.rules[0].ctor != zero
                || r.rules[0].fields != 0
                || r.rules[1].ctor != succ
                || r.rules[1].fields != 1
            {
                return None;
            }
            let saved_lim = self.c.limit;
            self.set_limit(ix + 1);
            let l1 = self.lvl1();
            let type0 = self.c.v(Val::Sort(l1));
            let nat_c = self.mk_const(nat, &[]);
            let zero_c = self.mk_const(zero, &[]);
            let mot_ty = self.mk_arrow(nat_c, type0);
            let vmot = self.push_local(mot_ty);
            let vz_ty = self.c.app(vmot, zero_c);
            let vz = self.push_local(vz_ty);
            let vn = self.push_local(nat_c);
            let vmn = self.c.app(vmot, vn);
            let sn = self.call(succ, &[vn]);
            let vmsn = self.c.app(vmot, sn);
            let vs_inner = self.mk_arrow(vmn, vmsn);
            let vs_ty = self.c.abstract_pi(vn, vs_inner);
            let vs = self.push_local(vs_ty);
            let rec0 = self.call_lvls(n, &[l1], &[vmot, vz, vs, zero_c]);
            let rec_s = self.call_lvls(n, &[l1], &[vmot, vz, vs, sn]);
            let rec_n = self.call_lvls(n, &[l1], &[vmot, vz, vs, vn]);
            let rhs_s = self.c.apps(vs, &[vn, rec_n]);
            let iota_ok = self.eq_ok(rec0, vz) && self.eq_ok(rec_s, rhs_s);
            self.set_limit(saved_lim);
            iota_ok.then_some(n)
        })();
        self.nat_rec_state = Some(ok);
        ok
    }

    /// Lazily verify canonical non-K `Bool.rec` (metadata + iota equations at level 1).
    fn certified_bool_rec(&mut self, limit: u32) -> Option<Name> {
        if !self.c.prim.bool_canonical {
            return None;
        }
        let n = self.c.p.lookup_path(&["Bool", "rec"])?;
        if decl_ix(self.c.p, n)? >= limit {
            return None;
        }
        if let Some(cached) = self.bool_rec_state {
            return cached;
        }
        let ok = (|| -> Option<Name> {
            let p = self.c.p;
            let ix = decl_ix(p, n)?;
            let d = p.decls[ix as usize];
            let DeclKind::Rec(ri) = d.kind else {
                return None;
            };
            let r = &p.recs[ri as usize];
            let (bt, bf, btrue) = (self.c.prim.bool_ty, self.c.prim.no, self.c.prim.yes);
            if r.k
                || p.decl_lists.get(d.params).len() != 1
                || r.params != 0
                || r.indices != 0
                || r.motives != 1
                || r.minors != 2
                || r.all.as_ref() != [bt]
                || r.rules.len() != 2
                || r.rules[0].ctor != bf
                || r.rules[0].fields != 0
                || r.rules[1].ctor != btrue
                || r.rules[1].fields != 0
            {
                return None;
            }
            let saved_lim = self.c.limit;
            self.set_limit(ix + 1);
            let l1 = self.lvl1();
            let type0 = self.c.v(Val::Sort(l1));
            let bool_c = self.mk_const(bt, &[]);
            let fc = self.mk_const(bf, &[]);
            let tc = self.mk_const(btrue, &[]);
            let mot_ty = self.mk_arrow(bool_c, type0);
            let vmot = self.push_local(mot_ty);
            let vft = self.c.app(vmot, fc);
            let vtt = self.c.app(vmot, tc);
            let vf = self.push_local(vft);
            let vt = self.push_local(vtt);
            let rf = self.call_lvls(n, &[l1], &[vmot, vf, vt, fc]);
            let rt = self.call_lvls(n, &[l1], &[vmot, vf, vt, tc]);
            let iota_ok = self.eq_ok(rf, vf) && self.eq_ok(rt, vt);
            self.set_limit(saved_lim);
            iota_ok.then_some(n)
        })();
        self.bool_rec_state = Some(ok);
        ok
    }

    /// Lazily verify canonical non-K `Decidable.rec` (metadata + iota equations at level 1).
    fn certified_decidable_rec(&mut self, limit: u32) -> Option<Name> {
        let (dec, is_f, is_t, rec) = (
            self.c.prim.decidable,
            self.c.prim.decidable_is_false,
            self.c.prim.decidable_is_true,
            self.c.prim.decidable_rec,
        );
        if dec == 0 || is_f == 0 || is_t == 0 || rec == 0 {
            return None;
        }
        let (dec_ix, is_f_ix, is_t_ix, rec_ix) = (
            decl_ix(self.c.p, dec)?,
            decl_ix(self.c.p, is_f)?,
            decl_ix(self.c.p, is_t)?,
            decl_ix(self.c.p, rec)?,
        );
        if dec_ix >= limit || is_f_ix >= limit || is_t_ix >= limit || rec_ix >= limit {
            return None;
        }
        if let Some(cached) = self.dec_rec_state {
            return cached;
        }
        let ok = (|| -> Option<Name> {
            let p = self.c.p;
            let dd = p.decls[dec_ix as usize];
            let ind = p.ind(dec)?;
            if dd.params != 0
                || ind.params != 1
                || ind.indices != 0
                || ind.nested != 0
                || ind.rec
                || ind.all.as_ref() != [dec]
                || ind.ctors.as_ref() != [is_f, is_t]
            {
                return None;
            }
            for (cn, cix_decl, exp_idx) in [(is_f, is_f_ix, 0u32), (is_t, is_t_ix, 1u32)] {
                let cd = p.decls[cix_decl as usize];
                let c = p.ctor(cn)?;
                if cd.params != 0
                    || c.induct != dec
                    || c.params != 1
                    || c.fields != 1
                    || c.idx != exp_idx
                {
                    return None;
                }
            }
            let rd = p.decls[rec_ix as usize];
            let DeclKind::Rec(ri) = rd.kind else {
                return None;
            };
            let r = &p.recs[ri as usize];
            if r.k
                || p.decl_lists.get(rd.params).len() != 1
                || r.params != 1
                || r.indices != 0
                || r.motives != 1
                || r.minors != 2
                || r.all.as_ref() != [dec]
                || r.rules.len() != 2
                || r.rules[0].ctor != is_f
                || r.rules[0].fields != 1
                || r.rules[1].ctor != is_t
                || r.rules[1].fields != 1
            {
                return None;
            }
            let saved_lim = self.c.limit;
            self.set_limit(dec_ix.max(is_f_ix).max(is_t_ix).max(rec_ix) + 1);
            let res = (|| -> Option<Name> {
                let l1 = self.lvl1();
                let prop = self.c.v(Val::Sort(0));
                let type0 = self.c.v(Val::Sort(l1));
                let vp = self.push_local(prop);
                let dec_p = self.call(dec, &[vp]);
                let mot_ty = self.mk_arrow(dec_p, type0);
                let vmot = self.push_local(mot_ty);
                let rec_pm = self.call_lvls(rec, &[l1], &[vp, vmot]);
                let rec_ty1 = self.infer_whnf(rec_pm)?;
                let (df, vf, rec_ty2) = self.peel_pi_any(rec_ty1)?;
                let _ = df;
                let (dt, vt, _) = self.peel_pi_any(rec_ty2)?;
                let _ = dt;
                let is_f_p = self.call(is_f, &[vp]);
                let is_f_ty = self.infer_whnf(is_f_p)?;
                let (vh_f, _) = self.peel_pi_prop(is_f_ty)?;
                let pf_f = self.c.app(is_f_p, vh_f);
                let is_t_p = self.call(is_t, &[vp]);
                let is_t_ty = self.infer_whnf(is_t_p)?;
                let (vh_t, _) = self.peel_pi_prop(is_t_ty)?;
                let pf_t = self.c.app(is_t_p, vh_t);
                let lhs_f = self.c.apps(rec_pm, &[vf, vt, pf_f]);
                let rhs_f = self.c.app(vf, vh_f);
                let lhs_t = self.c.apps(rec_pm, &[vf, vt, pf_t]);
                let rhs_t = self.c.app(vt, vh_t);
                (self.eq_ok(lhs_f, rhs_f) && self.eq_ok(lhs_t, rhs_t)).then_some(rec)
            })();
            self.set_limit(saved_lim);
            res
        })();
        self.dec_rec_state = Some(ok);
        ok
    }

    fn certified_psigma_mk(&mut self, limit: u32) -> Option<Name> {
        let ps = self.c.p.lookup_path(&["PSigma"])?;
        let mk = self.c.p.lookup_path(&["PSigma", "mk"])?;
        if decl_ix(self.c.p, ps)? >= limit || decl_ix(self.c.p, mk)? >= limit {
            return None;
        }
        if let Some(cached) = self.psigma_state {
            return cached;
        }
        let ok = (|| -> Option<Name> {
            let p = self.c.p;
            let d = p.get(ps)?;
            let ind = p.ind(ps)?;
            if p.decl_lists.get(d.params).len() != 2
                || ind.params != 2
                || ind.indices != 0
                || ind.nested != 0
                || ind.rec
                || ind.reflexive
                || ind.all.as_ref() != [ps]
                || ind.ctors.as_ref() != [mk]
            {
                return None;
            }
            let dm = p.get(mk)?;
            let c = p.ctor(mk)?;
            if p.decl_lists.get(dm.params).len() != 2
                || c.induct != ps
                || c.params != 2
                || c.fields != 2
                || c.idx != 0
            {
                return None;
            }
            Some(mk)
        })();
        self.psigma_state = Some(ok);
        ok
    }

    fn certified_acc_rec(&mut self, limit: u32) -> Option<Name> {
        let acc = self.c.p.lookup_path(&["Acc"])?;
        let intro = self.c.p.lookup_path(&["Acc", "intro"])?;
        let rec = self.c.p.lookup_path(&["Acc", "rec"])?;
        let (acc_ix, intro_ix, rec_ix) = (
            decl_ix(self.c.p, acc)?,
            decl_ix(self.c.p, intro)?,
            decl_ix(self.c.p, rec)?,
        );
        if acc_ix >= limit || intro_ix >= limit || rec_ix >= limit {
            return None;
        }
        if let Some(cached) = self.acc_state {
            return cached;
        }
        let ok = (|| -> Option<Name> {
            let p = self.c.p;
            let ad = p.decls[acc_ix as usize];
            let ind = p.ind(acc)?;
            if p.decl_lists.get(ad.params).len() != 1
                || ind.params != 2
                || ind.indices != 1
                || ind.nested != 0
                || !ind.rec
                || ind.all.as_ref() != [acc]
                || ind.ctors.as_ref() != [intro]
            {
                return None;
            }
            let id = p.decls[intro_ix as usize];
            let ic = p.ctor(intro)?;
            if p.decl_lists.get(id.params).len() != 1
                || ic.induct != acc
                || ic.params != 2
                || ic.fields != 2
                || ic.idx != 0
            {
                return None;
            }
            let rd = p.decls[rec_ix as usize];
            let DeclKind::Rec(ri) = rd.kind else {
                return None;
            };
            let r = &p.recs[ri as usize];
            if r.k
                || p.decl_lists.get(rd.params).len() != 2
                || r.params != 2
                || r.indices != 1
                || r.motives != 1
                || r.minors != 1
                || r.all.as_ref() != [acc]
                || r.rules.len() != 1
                || r.rules[0].ctor != intro
                || r.rules[0].fields != 2
            {
                return None;
            }
            let saved_lim = self.c.limit;
            self.set_limit(acc_ix.max(intro_ix).max(rec_ix) + 1);
            let res = (|| -> Option<Name> {
                let l1 = self.lvl1();
                let type0 = self.c.v(Val::Sort(l1));
                let prop = self.c.v(Val::Sort(0));
                let va = self.push_local(type0);
                let r_ty = {
                    let inner = self.mk_arrow(va, prop);
                    self.mk_arrow(va, inner)
                };
                let vr = self.push_local(r_ty);
                let acc_ar = self.call_lvls(acc, &[l1], &[va, vr]);
                let vy_mot = self.push_local(va);
                let acc_ar_y = self.c.app(acc_ar, vy_mot);
                let mot_inner = self.mk_arrow(acc_ar_y, type0);
                let mot_ty = self.c.abstract_pi(vy_mot, mot_inner);
                let vmot = self.push_local(mot_ty);
                let vx = self.push_local(va);
                let vy_h = self.push_local(va);
                let ryx = self.c.apps(vr, &[vy_h, vx]);
                let acc_ar_yh = self.c.app(acc_ar, vy_h);
                let h_inner = self.mk_arrow(ryx, acc_ar_yh);
                let h_ty = self.c.abstract_pi(vy_h, h_inner);
                let vh = self.push_local(h_ty);

                let rec_arm = self.call_lvls(rec, &[l1, l1], &[va, vr, vmot]);
                let rec_arm_ty = self.infer_whnf(rec_arm)?;
                let (step_ty, _) = self.expect_forall(rec_arm_ty)?;
                let vstep = self.push_local(step_ty);
                let acc_pf = self.call_lvls(intro, &[l1], &[va, vr, vx, vh]);
                let rec_arms = self.c.app(rec_arm, vstep);
                let lhs = self.c.apps(rec_arms, &[vx, acc_pf]);

                let vy_lam = self.push_local(va);
                let ryx_lam = self.c.apps(vr, &[vy_lam, vx]);
                let vhr_lam = self.push_local(ryx_lam);
                let hyhr = self.c.apps(vh, &[vy_lam, vhr_lam]);
                let rec_call = self.c.apps(rec_arms, &[vy_lam, hyhr]);
                let ih_inner = self.c.abstract_lam(vhr_lam, rec_call);
                let ih_lam = self.c.abstract_lam(vy_lam, ih_inner);
                let rhs = self.c.apps(vstep, &[vx, vh, ih_lam]);

                self.eq_ok(lhs, rhs).then_some(rec)
            })();
            self.set_limit(saved_lim);
            res
        })();
        self.acc_state = Some(ok);
        ok
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_div_mod_step_body(
        &mut self,
        bool_rec: Name,
        add_n: Option<Name>,
        ble_n: Name,
        lhs: V,
        rec_call: V,
        vx: V,
        vy: V,
        one_c: V,
        kind: DivModKind,
    ) -> bool {
        let Some(br) = self.extract_bool_branch(lhs, bool_rec) else {
            return false;
        };
        let expected_cond = self.call(ble_n, &[vy, vx]);
        if !self.eq_ok(br.major, expected_cond) {
            return false;
        }
        let expected_false = match kind {
            DivModKind::Div => self.mk_const(self.c.prim.zero, &[]),
            DivModKind::Mod => vx,
        };
        if !self.eq_ok(br.false_branch, expected_false) {
            return false;
        }
        match kind {
            DivModKind::Mod => self.eq_ok(br.true_branch, rec_call),
            DivModKind::Div => {
                let rhs_succ = self.call(self.c.prim.succ, &[rec_call]);
                if self.eq_ok(br.true_branch, rhs_succ) {
                    return true;
                }
                add_n.is_some_and(|an| {
                    let r1 = self.call(an, &[rec_call, one_c]);
                    let r2 = self.call(an, &[one_c, rec_call]);
                    self.eq_ok(br.true_branch, r1) || self.eq_ok(br.true_branch, r2)
                })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_div_mod_core(
        &mut self,
        op_n: Name,
        op_ix: u32,
        bool_rec: Name,
        add_n: Option<Name>,
        sub_n: Name,
        ble_n: Name,
        kind: DivModKind,
    ) -> bool {
        let nat = self.c.prim.nat;
        let zero = self.c.prim.zero;
        let succ = self.c.prim.succ;
        let nat_c = self.mk_const(nat, &[]);
        let zero_c = self.mk_const(zero, &[]);
        let succ_c = self.mk_const(succ, &[]);
        let one_c = self.c.app(succ_c, zero_c);
        let var_a = self.push_local(nat_c);
        let var_b = self.push_local(nat_c);
        let succ_a = self.c.app(succ_c, var_a);
        let succ_b = self.c.app(succ_c, var_b);

        // 1. Zero-divisor base case: `div a 0 ≡ 0`, `modCore a 0 ≡ a`.
        let exp_zero = match kind {
            DivModKind::Div => zero_c,
            DivModKind::Mod => var_a,
        };
        let lhs_zero = self.call(op_n, &[var_a, zero_c]);
        if !self.eq_ok(lhs_zero, exp_zero) {
            return false;
        }

        // 2. Path A (Lean 4.36+): canonical 5-arg fuel helper (`Nat.div.go` / `Nat.modCore.go`).
        let go_path: &[&str] = match kind {
            DivModKind::Div => &["Nat", "div", "go"],
            DivModKind::Mod => &["Nat", "modCore", "go"],
        };
        if let Some(go_n) = self.c.p.lookup_path(go_path) {
            if let Some((go_ix, go_d, _)) = safe_def0(self.c.p, go_n) {
                if go_ix < op_ix {
                    if let Some(go_ty) = self.eval(go_d.ty) {
                        if self.verify_fuel_go(
                            op_n, go_n, go_ty, bool_rec, add_n, sub_n, ble_n, var_a, succ_a,
                            succ_b, one_c, kind,
                        ) {
                            return true;
                        }
                    }
                }
            }
        }

        // 3. Inspect WHNF of `op a (succ b)` for direct `Nat.rec` fuel or `Acc.rec`.
        let call_pos = self.call(op_n, &[var_a, succ_b]);
        let Some(w_pos) = self.whnf(call_pos) else {
            return false;
        };
        let mut sp = Vec::new();
        let head = self.unwrap_spine(w_pos, &mut sp);
        let Some(head_n) = self.head_const(head) else {
            return false;
        };

        // Path B: direct `Nat.rec` fuel recurrence on `fuel ≡ succ a`.
        if head_n == self.c.prim.nat_rec
            && sp.len() >= 5
            && self.certified_nat_rec(op_ix + 1) == Some(head_n)
            && self.expr_always_eq(sp[3], succ_a, Some(bool_rec))
            && self.eq_ok(sp[4], var_a)
            && self.verify_div_mod_nat_rec_step(
                sp[2], bool_rec, add_n, sub_n, ble_n, succ_b, one_c, kind,
            )
        {
            return true;
        }

        // Path C: canonical `Acc.rec`.
        if sp.len() == 6
            && self.certified_acc_rec(op_ix + 1) == Some(head_n)
            && self.eq_ok(sp[4], var_a)
            && self
                .verify_div_mod_acc_step(sp[3], bool_rec, add_n, sub_n, ble_n, succ_b, one_c, kind)
        {
            return true;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_fuel_go(
        &mut self,
        op_n: Name,
        go_n: Name,
        go_ty: V,
        bool_rec: Name,
        add_n: Option<Name>,
        sub_n: Name,
        ble_n: Name,
        var_a: V,
        succ_a: V,
        succ_b: V,
        one_c: V,
        kind: DivModKind,
    ) -> bool {
        let nat_c = self.mk_const(self.c.prim.nat, &[]);
        // Check step of `go y hy (succ f) x hfuel`.
        let step_ok = (|| -> Option<bool> {
            let (vy, ty1) = self.peel_pi_eq(go_ty, nat_c)?;
            let (vhy, ty2) = self.peel_pi_prop(ty1)?;
            let ty2_w = self.whnf(ty2)?;
            let (d_fuel, r3) = self.expect_forall(ty2_w)?;
            if !self.eq_ok(d_fuel, nat_c) {
                return None;
            }
            let vf = self.push_local(nat_c);
            let succ_vf = self.call(self.c.prim.succ, &[vf]);
            let ty3_s = self.inst(r3, succ_vf)?;
            let (vx, ty4_s) = self.peel_pi_eq(ty3_s, nat_c)?;
            let (vhfuel, ret_ty) = self.peel_pi_prop(ty4_s)?;
            if !self.eq_ok(ret_ty, nat_c) {
                return None;
            }
            let x_sub_y = self.call(sub_n, &[vx, vy]);
            let ty3_p = self.inst(r3, vf)?;
            let (_, ty4_p) = self.peel_pi_with(ty3_p, x_sub_y)?;
            let (vhnext, _) = self.peel_pi_prop(ty4_p)?;
            let lhs = self.call(go_n, &[vy, vhy, succ_vf, vx, vhfuel]);
            let rec_call = self.call(go_n, &[vy, vhy, vf, x_sub_y, vhnext]);
            Some(self.verify_div_mod_step_body(
                bool_rec, add_n, ble_n, lhs, rec_call, vx, vy, one_c, kind,
            ))
        })()
        .unwrap_or(false);
        if !step_ok {
            return false;
        }
        // Check wrapper `op a (succ b) ≡ go (succ b) hy (succ a) a hfuel`.
        (|| -> Option<bool> {
            let (_, ty1) = self.peel_pi_with(go_ty, succ_b)?;
            let (vhy, ty2) = self.peel_pi_prop(ty1)?;
            let (_, ty3) = self.peel_pi_with(ty2, succ_a)?;
            let (_, ty4) = self.peel_pi_with(ty3, var_a)?;
            let (vhfuel, _) = self.peel_pi_prop(ty4)?;
            let lhs = self.call(op_n, &[var_a, succ_b]);
            let rhs = self.call(go_n, &[succ_b, vhy, succ_a, var_a, vhfuel]);
            Some(self.eq_ok(lhs, rhs))
        })()
        .unwrap_or(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_div_mod_nat_rec_step(
        &mut self,
        minor_succ: V,
        bool_rec: Name,
        add_n: Option<Name>,
        sub_n: Name,
        ble_n: Name,
        vy: V,
        one_c: V,
        kind: DivModKind,
    ) -> bool {
        let nat_c = self.mk_const(self.c.prim.nat, &[]);
        (|| -> Option<bool> {
            let mty0 = self.infer_type(minor_succ)?;
            let (vf, mty1) = self.peel_pi_eq(mty0, nat_c)?;
            let (d_ih, vih, mty2) = self.peel_pi_any(mty1)?;
            let (vx, mty3) = self.peel_pi_eq(mty2, nat_c)?;
            let mut lhs = self.c.apps(minor_succ, &[vf, vih, vx]);
            let mty3_w = self.whnf(mty3)?;
            if let Some((d_hq, _)) = self.expect_forall(mty3_w) {
                if !self.is_prop(d_hq) {
                    return None;
                }
                let vhq = self.push_local(d_hq);
                lhs = self.c.app(lhs, vhq);
            }
            let x_sub_y = self.call(sub_n, &[vx, vy]);
            let (ih_dx, ih_ty1) = self.peel_pi_with(d_ih, x_sub_y)?;
            if !self.eq_ok(ih_dx, nat_c) {
                return None;
            }
            let mut rec_call = self.c.app(vih, x_sub_y);
            let ih_ty1_w = self.whnf(ih_ty1)?;
            if let Some((d_hp, _)) = self.expect_forall(ih_ty1_w) {
                if !self.is_prop(d_hp) {
                    return None;
                }
                let vhp = self.push_local(d_hp);
                rec_call = self.c.app(rec_call, vhp);
            }
            Some(self.verify_div_mod_step_body(
                bool_rec, add_n, ble_n, lhs, rec_call, vx, vy, one_c, kind,
            ))
        })()
        .unwrap_or(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_div_mod_acc_step(
        &mut self,
        minor: V,
        bool_rec: Name,
        add_n: Option<Name>,
        sub_n: Name,
        ble_n: Name,
        vy: V,
        one_c: V,
        kind: DivModKind,
    ) -> bool {
        let nat_c = self.mk_const(self.c.prim.nat, &[]);
        (|| -> Option<bool> {
            let ty0 = self.infer_type(minor)?;
            let (vx, ty1) = self.peel_pi_eq(ty0, nat_c)?;
            let (vhacc, ty2) = self.peel_pi_prop(ty1)?;
            let (d_ih, vih, _) = self.peel_pi_any(ty2)?;
            let lhs = self.c.apps(minor, &[vx, vhacc, vih]);
            let x_sub_y = self.call(sub_n, &[vx, vy]);
            let (ih_dx, ih_ty1) = self.peel_pi_with(d_ih, x_sub_y)?;
            if !self.eq_ok(ih_dx, nat_c) {
                return None;
            }
            let (vhr, _) = self.peel_pi_prop(ih_ty1)?;
            let rec_call = self.c.apps(vih, &[x_sub_y, vhr]);
            Some(self.verify_div_mod_step_body(
                bool_rec, add_n, ble_n, lhs, rec_call, vx, vy, one_c, kind,
            ))
        })()
        .unwrap_or(false)
    }

    fn extract_pair_harness(
        &mut self,
        expr: V,
        var_a: V,
        var_b: V,
        bool_rec: Option<Name>,
        limit: u32,
    ) -> Option<PairRecHarness> {
        let nat_c = self.mk_const(self.c.prim.nat, &[]);
        let succ_a = self.call(self.c.prim.succ, &[var_a]);
        let red = self.whnf(expr)?;
        let mut sp = Vec::new();
        let head = self.unwrap_spine(red, &mut sp);
        let head_n = self.head_const(head)?;

        let try_psigma = |tc: &mut Self, arg: V| -> Option<V> {
            let mk_n = tc.certified_psigma_mk(limit)?;
            let l1 = tc.lvl1();
            let const_nat = tc.mk_const_lam(nat_c, nat_c);
            let ps_mk = tc.call_lvls(mk_n, &[l1, l1], &[nat_c, const_nat]);
            let exp = tc.c.apps(ps_mk, &[var_a, var_b]);
            tc.eq_ok(arg, exp).then_some(ps_mk)
        };

        // Case 1: `Nat.rec` fuel recursion (`WellFounded.Nat.fix` style).
        if head_n == self.c.prim.nat_rec
            && sp.len() >= 5
            && self.certified_nat_rec(limit) == Some(head_n)
            && self.expr_always_eq(sp[3], succ_a, bool_rec)
        {
            let mty0 = self.infer_type(sp[2])?;
            let (vf, mty1) = self.peel_pi_eq(mty0, nat_c)?;
            let (ih_ty, ih_fvar, _) = self.peel_pi_any(mty1)?;
            let step_prefix = self.c.apps(sp[2], &[vf, ih_fvar]);

            if let Some(ps_mk) = try_psigma(self, sp[4]) {
                let needs_hq_prop = match sp.len() {
                    5 => false,
                    6 => {
                        let h_ty = self.infer_type(sp[5])?;
                        if !self.is_prop(h_ty) {
                            return None;
                        }
                        true
                    }
                    _ => return None,
                };
                return Some(PairRecHarness {
                    pack: PairPack::PSigma(ps_mk),
                    kind: PairRecKind::Fuel {
                        step_prefix,
                        ih_fvar,
                        ih_ty,
                        needs_hq_prop,
                    },
                });
            }
            if self.eq_ok(sp[4], var_a) {
                let needs_hq_prop = if sp.len() == 7 && self.eq_ok(sp[6], var_b) {
                    let h_ty = self.infer_type(sp[5])?;
                    if !self.is_prop(h_ty) {
                        return None;
                    }
                    true
                } else if sp.len() == 6 && self.eq_ok(sp[5], var_b) {
                    false
                } else {
                    return None;
                };
                return Some(PairRecHarness {
                    pack: PairPack::Curried,
                    kind: PairRecKind::Fuel {
                        step_prefix,
                        ih_fvar,
                        ih_ty,
                        needs_hq_prop,
                    },
                });
            }
        }

        // Case 2: Canonical `Acc.rec`.
        if sp.len() >= 6 && self.certified_acc_rec(limit) == Some(head_n) {
            let minor = sp[3];
            let index = sp[4];
            let mty0 = self.infer_type(minor)?;
            let (_, _, mty1) = self.peel_pi_any(mty0)?;
            let (_, mty2) = self.peel_pi_prop(mty1)?;
            self.peel_pi_any(mty2)?;
            if sp.len() == 6 {
                if let Some(ps_mk) = try_psigma(self, index) {
                    return Some(PairRecHarness {
                        pack: PairPack::PSigma(ps_mk),
                        kind: PairRecKind::Acc { minor },
                    });
                }
            } else if sp.len() == 7 && self.eq_ok(index, var_a) && self.eq_ok(sp[6], var_b) {
                return Some(PairRecHarness {
                    pack: PairPack::Curried,
                    kind: PairRecKind::Acc { minor },
                });
            }
        }
        None
    }

    fn pair_eval_at(&mut self, h: &PairRecHarness, m: V, n: V) -> Option<(V, IhHandle)> {
        let (first_arg, extra_b) = match h.pack {
            PairPack::PSigma(mk) => (self.c.apps(mk, &[m, n]), None),
            PairPack::Curried => (m, Some(n)),
        };
        match h.kind {
            PairRecKind::Fuel {
                step_prefix,
                ih_fvar,
                ih_ty,
                needs_hq_prop,
            } => {
                let mut cur = self.c.app(step_prefix, first_arg);
                if needs_hq_prop {
                    let ty1 = self.infer_type(cur)?;
                    let (vhq, _) = self.peel_pi_prop(ty1)?;
                    cur = self.c.app(cur, vhq);
                }
                if let Some(b) = extra_b {
                    cur = self.c.app(cur, b);
                }
                Some((
                    cur,
                    IhHandle {
                        pack: h.pack,
                        ih_fvar,
                        ih_ty,
                    },
                ))
            }
            PairRecKind::Acc { minor } => {
                let s1 = self.c.app(minor, first_arg);
                let ty1 = self.infer_type(s1)?;
                let (vhacc, ty2) = self.peel_pi_prop(ty1)?;
                let (ih_ty, ih_fvar, _) = self.peel_pi_any(ty2)?;
                let mut res = self.c.apps(s1, &[vhacc, ih_fvar]);
                if let Some(b) = extra_b {
                    res = self.c.app(res, b);
                }
                Some((
                    res,
                    IhHandle {
                        pack: h.pack,
                        ih_fvar,
                        ih_ty,
                    },
                ))
            }
        }
    }

    fn ih_call(&mut self, ih: &IhHandle, m_next: V, n_next: V) -> Option<V> {
        let first_arg = match ih.pack {
            PairPack::PSigma(mk) => self.c.apps(mk, &[m_next, n_next]),
            PairPack::Curried => m_next,
        };
        let (_, ty1) = self.peel_pi_with(ih.ih_ty, first_arg)?;
        let (vhp, _) = self.peel_pi_prop(ty1)?;
        let call = self.c.apps(ih.ih_fvar, &[first_arg, vhp]);
        Some(match ih.pack {
            PairPack::PSigma(_) => call,
            PairPack::Curried => self.c.app(call, n_next),
        })
    }

    fn certified_bitwise(
        &mut self,
        limit: u32,
        add_n: Name,
        div_n: Name,
        mod_n: Name,
        beq_n: Name,
    ) -> Option<Name> {
        let bw_n = self.c.p.lookup_path(&["Nat", "bitwise"])?;
        let (bw_ix, _, _) = safe_def0(self.c.p, bw_n)?;
        if bw_ix >= limit {
            return None;
        }
        if let Some(cached) = self.bitwise_state {
            return cached;
        }
        let ok = (|| -> Option<Name> {
            let bool_rec = self.certified_bool_rec(bw_ix)?;
            if decl_ix(self.c.p, add_n)? >= bw_ix
                || decl_ix(self.c.p, div_n)? >= bw_ix
                || decl_ix(self.c.p, mod_n)? >= bw_ix
                || decl_ix(self.c.p, beq_n)? >= bw_ix
            {
                return None;
            }
            let saved_lim = self.c.limit;
            self.set_limit(bw_ix + 1);
            let res = (|| -> Option<Name> {
                let nat_c = self.mk_const(self.c.prim.nat, &[]);
                let zero_c = self.mk_const(self.c.prim.zero, &[]);
                let succ_c = self.mk_const(self.c.prim.succ, &[]);
                let one_c = self.c.app(succ_c, zero_c);
                let two_c = self.c.app(succ_c, one_c);
                let bool_c = self.mk_const(self.c.prim.bool_ty, &[]);
                let false_c = self.mk_const(self.c.prim.no, &[]);
                let true_c = self.mk_const(self.c.prim.yes, &[]);
                let b2b = self.mk_arrow(bool_c, bool_c);
                let f_ty = self.mk_arrow(bool_c, b2b);
                let vf = self.push_local(f_ty);
                let var_a = self.push_local(nat_c);
                let var_b = self.push_local(nat_c);
                let succ_a = self.c.app(succ_c, var_a);
                let succ_b = self.c.app(succ_c, var_b);

                let call = self.call(bw_n, &[vf, var_a, var_b]);
                let h = self.extract_pair_harness(call, var_a, var_b, Some(bool_rec), bw_ix + 1)?;

                let f_ft = self.c.apps(vf, &[false_c, true_c]);
                let f_tf = self.c.apps(vf, &[true_c, false_c]);
                let sa_div_2 = self.call(div_n, &[succ_a, two_c]);
                let sb_div_2 = self.call(div_n, &[succ_b, two_c]);
                let sa_mod_2 = self.call(mod_n, &[succ_a, two_c]);
                let sb_mod_2 = self.call(mod_n, &[succ_b, two_c]);
                let b1_aa = self.call(beq_n, &[sa_mod_2, one_c]);
                let b2_aa = self.call(beq_n, &[sb_mod_2, one_c]);
                let cond_aa = self.c.apps(vf, &[b1_aa, b2_aa]);
                let b1_bb = self.call(beq_n, &[one_c, sa_mod_2]);
                let b2_bb = self.call(beq_n, &[one_c, sb_mod_2]);
                let cond_bb = self.c.apps(vf, &[b1_bb, b2_bb]);

                let (r1, _) = self.pair_eval_at(&h, zero_c, var_b)?;
                let br1 = self.extract_bool_branch(r1, bool_rec)?;
                if !(self.eq_ok(br1.major, f_ft)
                    && self.eq_ok(br1.false_branch, zero_c)
                    && self.eq_ok(br1.true_branch, var_b))
                {
                    return None;
                }
                let (r2, _) = self.pair_eval_at(&h, succ_a, zero_c)?;
                let br2 = self.extract_bool_branch(r2, bool_rec)?;
                if !(self.eq_ok(br2.major, f_tf)
                    && self.eq_ok(br2.false_branch, zero_c)
                    && self.eq_ok(br2.true_branch, succ_a))
                {
                    return None;
                }
                let (r3, ih3) = self.pair_eval_at(&h, succ_a, succ_b)?;
                let br3 = self.extract_bool_branch(r3, bool_rec)?;
                let r_rec = self.ih_call(&ih3, sa_div_2, sb_div_2)?;
                let cond_ok = self.eq_ok(br3.major, cond_aa)
                    || self.eq_ok(br3.major, cond_bb)
                    || self.whnf(br3.major).is_some_and(|wm| {
                        let mut msp = Vec::new();
                        let mh = self.unwrap_spine(wm, &mut msp);
                        mh == vf
                            && msp.len() == 2
                            && ((self.bool_eq_or_eta(msp[0], b1_aa, bool_rec)
                                && self.bool_eq_or_eta(msp[1], b2_aa, bool_rec))
                                || (self.bool_eq_or_eta(msp[0], b1_bb, bool_rec)
                                    && self.bool_eq_or_eta(msp[1], b2_bb, bool_rec)))
                    });
                let r2_sum = self.call(add_n, &[r_rec, r_rec]);
                let r2_p1 = self.call(add_n, &[r2_sum, one_c]);
                let succ_2r = self.c.app(succ_c, r2_sum);
                if cond_ok
                    && self.eq_ok(br3.false_branch, r2_sum)
                    && (self.eq_ok(br3.true_branch, r2_p1) || self.eq_ok(br3.true_branch, succ_2r))
                {
                    Some(bw_n)
                } else {
                    None
                }
            })();
            self.set_limit(saved_lim);
            res
        })();
        self.bitwise_state = Some(ok);
        ok
    }

    fn certify_all_nat_ops(&mut self, out_prim: &mut Primitives) -> CertifiedNatOps {
        let mut cert = CertifiedNatOps::default();
        if !self.c.prim.nat_canonical {
            return cert;
        }
        let p = self.c.p;
        let wk = &p.well_known;
        let nat = self.c.prim.nat;
        let bool_ty = self.c.prim.bool_ty;
        let bool_ok = self.c.prim.bool_canonical;

        // Topological dependency order matching Lean 4 Init.Prelude.
        let candidates: [(&str, Option<NameId>, NatOp, bool); 14] = [
            ("add", wk.nat_add, NatOp::Add, false),
            ("sub", wk.nat_sub, NatOp::Sub, false),
            ("mul", wk.nat_mul, NatOp::Mul, false),
            ("pow", wk.nat_pow, NatOp::Pow, false),
            ("beq", wk.nat_beq, NatOp::Beq, true),
            ("ble", wk.nat_ble, NatOp::Ble, true),
            ("shiftLeft", wk.nat_shift_left, NatOp::Shl, false),
            ("mod", wk.nat_mod, NatOp::Mod, false),
            ("div", wk.nat_div, NatOp::Div, false),
            ("shiftRight", wk.nat_shift_right, NatOp::Shr, false),
            ("gcd", wk.nat_gcd, NatOp::Gcd, false),
            ("land", wk.nat_land, NatOp::And, false),
            ("lor", wk.nat_lor, NatOp::Or, false),
            ("xor", wk.nat_xor, NatOp::Xor, false),
        ];

        for (seg, opt_nid, op, ret_bool) in candidates {
            let Some(nid) = opt_nid else { continue };
            let op_n = nid.0;
            if ret_bool && !bool_ok {
                continue;
            }
            let Some((op_ix, decl, rhs)) = safe_def0(p, op_n) else {
                continue;
            };
            let ret_ty = if ret_bool { bool_ty } else { nat };
            if !is_bin_sig(p, decl.ty, nat, nat, ret_ty) {
                continue;
            }
            self.c.h.clear();
            self.set_limit(op_ix + 1);

            let nat_c = self.mk_const(nat, &[]);
            let zero_c = self.mk_const(self.c.prim.zero, &[]);
            let succ_c = self.mk_const(self.c.prim.succ, &[]);
            let one_c = self.c.app(succ_c, zero_c);
            let two_c = self.c.app(succ_c, one_c);
            let va = self.push_local(nat_c);
            let vb = self.push_local(nat_c);
            let sa = self.c.app(succ_c, va);
            let sb = self.c.app(succ_c, vb);
            let dep_lt = |opt: Option<NameId>| -> Option<Name> {
                let n = opt?.0;
                (decl_ix(p, n)? < op_ix).then_some(n)
            };

            let passed = match op {
                NatOp::Add => {
                    let inner = self.call(op_n, &[va, vb]);
                    let s_inner = self.c.app(succ_c, inner);
                    let r_ok = {
                        let b = self.call(op_n, &[va, zero_c]);
                        let s = self.call(op_n, &[va, sb]);
                        self.eq_ok(b, va) && self.eq_ok(s, s_inner)
                    };
                    r_ok || {
                        let b = self.call(op_n, &[zero_c, vb]);
                        let s = self.call(op_n, &[sa, vb]);
                        self.eq_ok(b, vb) && self.eq_ok(s, s_inner)
                    }
                }
                NatOp::Sub => {
                    let br = self.call(op_n, &[va, zero_c]);
                    let base_r = self.eq_ok(br, va);
                    let direct = base_r && {
                        let b0 = self.call(op_n, &[zero_c, sb]);
                        let ss = self.call(op_n, &[sa, sb]);
                        let ab = self.call(op_n, &[va, vb]);
                        self.eq_ok(b0, zero_c) && self.eq_ok(ss, ab)
                    };
                    direct
                        || (base_r
                            && p.lookup_path(&["Nat", "pred"])
                                .filter(|&pn| decl_ix(p, pn).is_some_and(|i| i < op_ix))
                                .is_some_and(|pred_n| {
                                    let p0 = self.call(pred_n, &[zero_c]);
                                    let ps = self.call(pred_n, &[sa]);
                                    let lhs = self.call(op_n, &[va, sb]);
                                    let inner = self.call(op_n, &[va, vb]);
                                    let rhs = self.call(pred_n, &[inner]);
                                    self.eq_ok(p0, zero_c)
                                        && self.eq_ok(ps, va)
                                        && self.eq_ok(lhs, rhs)
                                }))
                }
                NatOp::Mul => dep_lt(cert.add).is_some_and(|add_n| {
                    let inner = self.call(op_n, &[va, vb]);
                    let r_ok = {
                        let b = self.call(op_n, &[va, zero_c]);
                        let s = self.call(op_n, &[va, sb]);
                        let r1 = self.call(add_n, &[inner, va]);
                        let r2 = self.call(add_n, &[va, inner]);
                        self.eq_ok(b, zero_c) && (self.eq_ok(s, r1) || self.eq_ok(s, r2))
                    };
                    r_ok || {
                        let b = self.call(op_n, &[zero_c, vb]);
                        let s = self.call(op_n, &[sa, vb]);
                        let r1 = self.call(add_n, &[inner, vb]);
                        let r2 = self.call(add_n, &[vb, inner]);
                        self.eq_ok(b, zero_c) && (self.eq_ok(s, r1) || self.eq_ok(s, r2))
                    }
                }),
                NatOp::Pow => dep_lt(cert.mul).is_some_and(|mul_n| {
                    let b = self.call(op_n, &[va, zero_c]);
                    let s = self.call(op_n, &[va, sb]);
                    let inner = self.call(op_n, &[va, vb]);
                    let r1 = self.call(mul_n, &[inner, va]);
                    let r2 = self.call(mul_n, &[va, inner]);
                    self.eq_ok(b, one_c) && (self.eq_ok(s, r1) || self.eq_ok(s, r2))
                }),
                NatOp::Beq => {
                    let fc = self.mk_const(self.c.prim.no, &[]);
                    let tc = self.mk_const(self.c.prim.yes, &[]);
                    let l00 = self.call(op_n, &[zero_c, zero_c]);
                    let l0s = self.call(op_n, &[zero_c, sb]);
                    let ls0 = self.call(op_n, &[sa, zero_c]);
                    let lss = self.call(op_n, &[sa, sb]);
                    let rss = self.call(op_n, &[va, vb]);
                    self.eq_ok(l00, tc)
                        && self.eq_ok(l0s, fc)
                        && self.eq_ok(ls0, fc)
                        && self.eq_ok(lss, rss)
                }
                NatOp::Ble => {
                    let fc = self.mk_const(self.c.prim.no, &[]);
                    let tc = self.mk_const(self.c.prim.yes, &[]);
                    let l0b = self.call(op_n, &[zero_c, vb]);
                    let ls0 = self.call(op_n, &[sa, zero_c]);
                    let lss = self.call(op_n, &[sa, sb]);
                    let rss = self.call(op_n, &[va, vb]);
                    self.eq_ok(l0b, tc) && self.eq_ok(ls0, fc) && self.eq_ok(lss, rss)
                }
                NatOp::Shl => {
                    let b = self.call(op_n, &[va, zero_c]);
                    let lhs = self.call(op_n, &[va, sb]);
                    let inner = self.call(op_n, &[va, vb]);
                    self.eq_ok(b, va)
                        && (dep_lt(cert.mul).is_some_and(|mul_n| {
                            let two_a = self.call(mul_n, &[two_c, va]);
                            let a_two = self.call(mul_n, &[va, two_c]);
                            let cands = [
                                self.call(op_n, &[two_a, vb]),
                                self.call(op_n, &[a_two, vb]),
                                self.call(mul_n, &[two_c, inner]),
                                self.call(mul_n, &[inner, two_c]),
                            ];
                            cands.into_iter().any(|r| self.eq_ok(lhs, r))
                        }) || dep_lt(cert.add).is_some_and(|add_n| {
                            let aa = self.call(add_n, &[va, va]);
                            let r1 = self.call(op_n, &[aa, vb]);
                            let r2 = self.call(add_n, &[inner, inner]);
                            self.eq_ok(lhs, r1) || self.eq_ok(lhs, r2)
                        }))
                }
                NatOp::Mod => {
                    if let (Some(sub_n), Some(ble_n), Some(bool_rec)) = (
                        dep_lt(cert.sub),
                        dep_lt(cert.ble),
                        self.certified_bool_rec(op_ix),
                    ) {
                        let wrap_ok = (|| -> Option<bool> {
                            let mod0 = self.call(op_n, &[zero_c, vb]);
                            if !self.eq_ok(mod0, zero_c) {
                                return Some(false);
                            }
                            let mod_sa = self.call(op_n, &[sa, vb]);
                            let br = self.extract_bool_branch(mod_sa, bool_rec)?;
                            let cond = self.call(ble_n, &[vb, sa]);
                            if !(self.eq_ok(br.major, cond) && self.eq_ok(br.false_branch, sa)) {
                                return Some(false);
                            }
                            let mc_n = p.lookup_path(&["Nat", "modCore"])?;
                            let (mc_ix, mc_d, _) = safe_def0(p, mc_n)?;
                            if mc_ix >= op_ix || !is_bin_sig(p, mc_d.ty, nat, nat, nat) {
                                return Some(false);
                            }
                            let exp_core = self.call(mc_n, &[sa, vb]);
                            if !self.eq_ok(br.true_branch, exp_core) {
                                return Some(false);
                            }
                            self.c.h.clear();
                            self.set_limit(mc_ix + 1);
                            let core_ok = self.verify_div_mod_core(
                                mc_n,
                                mc_ix,
                                bool_rec,
                                None,
                                sub_n,
                                ble_n,
                                DivModKind::Mod,
                            );
                            self.c.h.clear();
                            self.set_limit(op_ix + 1);
                            Some(core_ok)
                        })()
                        .unwrap_or(false);
                        wrap_ok
                            || self.verify_div_mod_core(
                                op_n,
                                op_ix,
                                bool_rec,
                                None,
                                sub_n,
                                ble_n,
                                DivModKind::Mod,
                            )
                    } else {
                        false
                    }
                }
                NatOp::Div => {
                    if let (Some(sub_n), Some(ble_n), Some(bool_rec)) = (
                        dep_lt(cert.sub),
                        dep_lt(cert.ble),
                        self.certified_bool_rec(op_ix),
                    ) {
                        self.verify_div_mod_core(
                            op_n,
                            op_ix,
                            bool_rec,
                            dep_lt(cert.add),
                            sub_n,
                            ble_n,
                            DivModKind::Div,
                        )
                    } else {
                        false
                    }
                }
                NatOp::Shr => dep_lt(cert.div).is_some_and(|div_n| {
                    let b = self.call(op_n, &[va, zero_c]);
                    let lhs = self.call(op_n, &[va, sb]);
                    let inner = self.call(op_n, &[va, vb]);
                    let r1 = self.call(div_n, &[inner, two_c]);
                    let a_div_2 = self.call(div_n, &[va, two_c]);
                    let r2 = self.call(op_n, &[a_div_2, vb]);
                    self.eq_ok(b, va) && (self.eq_ok(lhs, r1) || self.eq_ok(lhs, r2))
                }),
                NatOp::Gcd => dep_lt(cert.mod_n).is_some_and(|mod_n| {
                    let bool_rec = self.certified_bool_rec(op_ix);
                    let call = self.call(op_n, &[va, vb]);
                    let Some(h) = self.extract_pair_harness(call, va, vb, bool_rec, op_ix + 1)
                    else {
                        return false;
                    };
                    let b_mod_sa = self.call(mod_n, &[vb, sa]);
                    let base_ok = self
                        .pair_eval_at(&h, zero_c, vb)
                        .is_some_and(|(res, _)| self.eq_ok(res, vb));
                    let step_ok = self.pair_eval_at(&h, sa, vb).is_some_and(|(res, ih)| {
                        self.ih_call(&ih, b_mod_sa, sa)
                            .is_some_and(|exp| self.eq_ok(res, exp))
                    });
                    base_ok && step_ok
                }),
                NatOp::And | NatOp::Or | NatOp::Xor => (|| -> Option<bool> {
                    if !bool_ok {
                        return Some(false);
                    }
                    let (add_n, div_n, mod_n, beq_n) = (
                        dep_lt(cert.add)?,
                        dep_lt(cert.div)?,
                        dep_lt(cert.mod_n)?,
                        dep_lt(cert.beq)?,
                    );
                    let bw_n = self.certified_bitwise(op_ix, add_n, div_n, mod_n, beq_n)?;
                    let truth = match seg {
                        "land" => [
                            (false, false, false),
                            (false, true, false),
                            (true, false, false),
                            (true, true, true),
                        ],
                        "lor" => [
                            (false, false, false),
                            (false, true, true),
                            (true, false, true),
                            (true, true, true),
                        ],
                        _ => [
                            (false, false, false),
                            (false, true, true),
                            (true, false, true),
                            (true, true, false),
                        ],
                    };
                    let mut body = rhs;
                    for _ in 0..2 {
                        let node = p.expr(body);
                        if node.tag() == TAG_LAM {
                            body = node.b();
                        }
                    }
                    let mut sp = Vec::new();
                    let mut cur = body;
                    loop {
                        let node = p.expr(cur);
                        if node.tag() == TAG_APP {
                            sp.push(node.b());
                            cur = node.a();
                        } else {
                            break;
                        }
                    }
                    sp.reverse();
                    if !is_const0(p, cur, bw_n) || sp.is_empty() || !expr_is_closed_bvars(p, sp[0])
                    {
                        return Some(false);
                    }
                    let f_expr = self.eval(sp[0])?;
                    if !self.check_bool_truth_table(f_expr, truth) {
                        return Some(false);
                    }
                    let exp = self.call(bw_n, &[f_expr, va, vb]);
                    let act = self.call(op_n, &[va, vb]);
                    Some(self.eq_ok(act, exp))
                })()
                .unwrap_or(false),
            };

            if passed {
                match op {
                    NatOp::Add => cert.add = Some(nid),
                    NatOp::Sub => cert.sub = Some(nid),
                    NatOp::Mul => cert.mul = Some(nid),
                    NatOp::Pow => cert.pow = Some(nid),
                    NatOp::Beq => cert.beq = Some(nid),
                    NatOp::Ble => cert.ble = Some(nid),
                    NatOp::Shl => cert.shift_left = Some(nid),
                    NatOp::Div => cert.div = Some(nid),
                    NatOp::Mod => cert.mod_n = Some(nid),
                    NatOp::Shr => cert.shift_right = Some(nid),
                    NatOp::Gcd => cert.gcd = Some(nid),
                    NatOp::And => cert.land = Some(nid),
                    NatOp::Or => cert.lor = Some(nid),
                    NatOp::Xor => cert.xor = Some(nid),
                }
                self.c.prim.insert_op(op_n, op);
                out_prim.insert_op(op_n, op);
                self.c.h.clear();
            }
        }
        cert
    }

    fn certify_byte_array_ops(
        &mut self,
        cert_nat: &CertifiedNatOps,
        cand_size: Name,
        cand_get: Name,
        out_prim: &mut Primitives,
    ) {
        let p = self.c.p;
        if !p.v320 || !self.c.prim.nat_canonical || (cand_size == 0 && cand_get == 0) {
            return;
        }
        let (ba, arr, arr_mk, list, list_nil, list_cons, u8_n) = (
            self.c.prim.byte_array,
            self.c.prim.array,
            self.c.prim.array_mk,
            self.c.prim.list,
            self.c.prim.list_nil,
            self.c.prim.list_cons,
            self.c.prim.uint8,
        );
        if ba == 0
            || arr == 0
            || arr_mk == 0
            || list == 0
            || list_nil == 0
            || list_cons == 0
            || u8_n == 0
        {
            return;
        }
        // Validate canonical `ByteArray`, `Array`, `List`, `UInt8` inductive structures.
        let Some(ba_ind) = p.ind(ba) else { return };
        if ba_ind.params != 0
            || ba_ind.indices != 0
            || ba_ind.nested != 0
            || ba_ind.all.as_ref() != [ba]
            || ba_ind.ctors.len() != 1
            || !p
                .get(ba)
                .is_some_and(|d| d.params == 0 && is_type0_sort(p, d.ty))
        {
            return;
        }
        let ba_mk = ba_ind.ctors[0];
        let Some(ba_c) = p.ctor(ba_mk) else { return };
        if ba_c.induct != ba
            || ba_c.params != 0
            || ba_c.fields != 1
            || ba_c.idx != 0
            || !p.get(ba_mk).is_some_and(|d| d.params == 0)
        {
            return;
        }
        let Some(arr_ind) = p.ind(arr) else { return };
        if arr_ind.params != 1
            || arr_ind.indices != 0
            || arr_ind.nested != 0
            || arr_ind.all.as_ref() != [arr]
            || arr_ind.ctors.as_ref() != [arr_mk]
            || !p.get(arr).is_some_and(|d| is_type_u_to_type_u(p, *d))
            || !p
                .get(arr_mk)
                .is_some_and(|d| p.decl_lists.get(d.params).len() == 1)
            || !p
                .ctor(arr_mk)
                .is_some_and(|c| c.induct == arr && c.params == 1 && c.fields == 1 && c.idx == 0)
        {
            return;
        }
        let Some(list_ind) = p.ind(list) else { return };
        if list_ind.params != 1
            || list_ind.indices != 0
            || list_ind.nested != 0
            || list_ind.all.as_ref() != [list]
            || list_ind.ctors.as_ref() != [list_nil, list_cons]
            || !p.get(list).is_some_and(|d| is_type_u_to_type_u(p, *d))
            || !p
                .get(list_nil)
                .is_some_and(|d| p.decl_lists.get(d.params).len() == 1)
            || !p
                .get(list_cons)
                .is_some_and(|d| p.decl_lists.get(d.params).len() == 1)
            || !p
                .ctor(list_nil)
                .is_some_and(|c| c.induct == list && c.params == 1 && c.fields == 0 && c.idx == 0)
            || !p
                .ctor(list_cons)
                .is_some_and(|c| c.induct == list && c.params == 1 && c.fields == 2 && c.idx == 1)
        {
            return;
        }
        let Some(u8_d) = p.get(u8_n) else { return };
        if u8_d.params != 0 || !is_type0_sort(p, u8_d.ty) {
            return;
        }

        // Helper to check `ByteArray.size` symbolically.
        if cand_size != 0 {
            if let Some((size_ix, size_d, _)) = safe_def0(p, cand_size) {
                let ty = p.expr(size_d.ty);
                if ty.tag() == TAG_PI
                    && is_const0(p, ty.a(), ba)
                    && is_const0(p, ty.b(), self.c.prim.nat)
                {
                    self.c.h.clear();
                    self.set_limit(size_ix + 1);
                    let u8_c = self.mk_const(u8_n, &[]);
                    let list_u8 = self.call_lvls(list, &[0], &[u8_c]);
                    let nil_u8 = self.call_lvls(list_nil, &[0], &[u8_c]);
                    let zero_c = self.mk_const(self.c.prim.zero, &[]);
                    let arr_nil = self.call_lvls(arr_mk, &[0], &[u8_c, nil_u8]);
                    let ba_nil = self.call(ba_mk, &[arr_nil]);
                    let size_nil = self.call(cand_size, &[ba_nil]);
                    if self.eq_ok(size_nil, zero_c) {
                        let vb = self.push_local(u8_c);
                        let vbs = self.push_local(list_u8);
                        let cons = self.call_lvls(list_cons, &[0], &[u8_c, vb, vbs]);
                        let arr_bs = self.call_lvls(arr_mk, &[0], &[u8_c, vbs]);
                        let ba_bs = self.call(ba_mk, &[arr_bs]);
                        let arr_cons = self.call_lvls(arr_mk, &[0], &[u8_c, cons]);
                        let ba_cons = self.call(ba_mk, &[arr_cons]);
                        let size_cons = self.call(cand_size, &[ba_cons]);
                        let size_bs = self.call(cand_size, &[ba_bs]);
                        let succ_sz = self.call(self.c.prim.succ, &[size_bs]);
                        let step_ok = self.eq_ok(size_cons, succ_sz)
                            || cert_nat
                                .add
                                .filter(|n| decl_ix(p, n.0).is_some_and(|i| i < size_ix))
                                .is_some_and(|add_n| {
                                    let one = self.call(self.c.prim.succ, &[zero_c]);
                                    let rhs = self.call(add_n.0, &[size_bs, one]);
                                    self.eq_ok(size_cons, rhs)
                                });
                        if step_ok {
                            out_prim.byte_array_size = cand_size;
                        }
                    }
                }
            }
        }

        // Helper to check `ByteArray.getAsNat!` symbolically (including `UInt8.ofNat` mod-256).
        if cand_get != 0 {
            let ok = (|| -> Option<bool> {
                let (get_ix, get_d, _) = safe_def0(p, cand_get)?;
                if !is_bin_sig(p, get_d.ty, ba, self.c.prim.nat, self.c.prim.nat) {
                    return Some(false);
                }
                let bv_n = p.lookup_path(&["BitVec"])?;
                let fin_n = self.c.prim.fin;
                if fin_n == 0 || !self.c.prim.fin_canonical {
                    return Some(false);
                }
                let u8_ind = p.ind(u8_n)?;
                if u8_ind.params != 0
                    || u8_ind.indices != 0
                    || u8_ind.nested != 0
                    || u8_ind.rec
                    || u8_ind.all.as_ref() != [u8_n]
                    || u8_ind.ctors.len() != 1
                    || !p.get(u8_ind.ctors[0]).is_some_and(|d| d.params == 0)
                    || !p.ctor(u8_ind.ctors[0]).is_some_and(|c| {
                        c.induct == u8_n && c.params == 0 && c.fields == 1 && c.idx == 0
                    })
                {
                    return Some(false);
                }
                let bv_d = p.get(bv_n)?;
                let bv_ind = p.ind(bv_n)?;
                if !is_nat_to_type0(p, *bv_d, self.c.prim.nat)
                    || bv_ind.params != 1
                    || bv_ind.indices != 0
                    || bv_ind.nested != 0
                    || bv_ind.rec
                    || bv_ind.all.as_ref() != [bv_n]
                    || bv_ind.ctors.len() != 1
                    || !p.get(bv_ind.ctors[0]).is_some_and(|d| d.params == 0)
                    || !p.ctor(bv_ind.ctors[0]).is_some_and(|c| {
                        c.induct == bv_n && c.params == 1 && c.fields == 1 && c.idx == 0
                    })
                {
                    return Some(false);
                }
                // Guard against forged `UInt8.ofNat` combined with `byteArrayVal` struct-eta.
                let u8_of_nat = self.c.prim.uint8_of_nat;
                let (u8_of_nat_ix, _, _) = safe_def0(p, u8_of_nat)?;
                if u8_of_nat_ix >= get_ix {
                    return Some(false);
                }
                let mod_n = cert_nat.mod_n?.0;
                if decl_ix(p, mod_n)? >= u8_of_nat_ix {
                    return Some(false);
                }
                self.c.h.clear();
                self.set_limit(u8_of_nat_ix + 1);
                let nat_c = self.mk_const(self.c.prim.nat, &[]);
                let vn = self.push_local(nat_c);
                let u8_v = self.call(u8_of_nat, &[vn]);
                let p_bv = self.c.v(Val::Proj(u8_n, 0, u8_v));
                let p_fin = self.c.v(Val::Proj(bv_n, 0, p_bv));
                let p_nat = self.c.v(Val::Proj(fin_n, 0, p_fin));
                let c256 = self.c.v(Val::Small(256));
                let exp_mod256 = self.call(mod_n, &[vn, c256]);
                let u8_ok = self.eq_ok(p_nat, exp_mod256)
                    || cert_nat
                        .pow
                        .filter(|pn| decl_ix(p, pn.0).is_some_and(|i| i < u8_of_nat_ix))
                        .is_some_and(|pow_n| {
                            let two = self.c.v(Val::Small(2));
                            let eight = self.c.v(Val::Small(8));
                            let pow28 = self.call(pow_n.0, &[two, eight]);
                            let exp_pow = self.call(mod_n, &[vn, pow28]);
                            self.eq_ok(p_nat, exp_pow)
                        });
                if !u8_ok {
                    return Some(false);
                }

                self.c.h.clear();
                self.set_limit(get_ix + 1);
                let nat_c = self.mk_const(self.c.prim.nat, &[]);
                let u8_c = self.mk_const(u8_n, &[]);
                let list_u8 = self.call_lvls(list, &[0], &[u8_c]);
                let nil_u8 = self.call_lvls(list_nil, &[0], &[u8_c]);
                let zero_c = self.mk_const(self.c.prim.zero, &[]);
                let vi = self.push_local(nat_c);
                let arr_nil = self.call_lvls(arr_mk, &[0], &[u8_c, nil_u8]);
                let ba_nil = self.call(ba_mk, &[arr_nil]);
                let get_nil = self.call(cand_get, &[ba_nil, vi]);
                if !self.eq_ok(get_nil, zero_c) {
                    return Some(false);
                }
                let vb = self.push_local(u8_c);
                let vbs = self.push_local(list_u8);
                let cons = self.call_lvls(list_cons, &[0], &[u8_c, vb, vbs]);
                let arr_bs = self.call_lvls(arr_mk, &[0], &[u8_c, vbs]);
                let ba_bs = self.call(ba_mk, &[arr_bs]);
                let arr_cons = self.call_lvls(arr_mk, &[0], &[u8_c, cons]);
                let ba_cons = self.call(ba_mk, &[arr_cons]);
                let get_head = self.call(cand_get, &[ba_cons, zero_c]);
                let b_bv = self.c.v(Val::Proj(u8_n, 0, vb));
                let b_fin = self.c.v(Val::Proj(bv_n, 0, b_bv));
                let b_nat = self.c.v(Val::Proj(fin_n, 0, b_fin));
                if !self.eq_ok(get_head, b_nat) {
                    return Some(false);
                }
                let succ_vi = self.call(self.c.prim.succ, &[vi]);
                let get_step = self.call(cand_get, &[ba_cons, succ_vi]);
                let get_tail = self.call(cand_get, &[ba_bs, vi]);
                Some(self.eq_ok(get_step, get_tail))
            })()
            .unwrap_or(false);
            if ok {
                out_prim.byte_array_get_as_nat = cand_get;
            }
        }
    }

    /// Symbolically certify `List.utf8Encode` + `String.utf8EncodeChar` + `Char.ofNat` +
    /// `UInt8.ofNat` once per program so `validate_string_lit` can validate `ByteArray.IsValidUTF8`
    /// in O(1) across all string literals without per-literal reduction (supports both Lean 4.38
    /// `ByteArray.mk (Array.mk (List.flatMap ...))` and Lean 4.36/4.37 `List.toByteArray`).
    fn certify_utf8_encode(&mut self, cert_nat: &CertifiedNatOps, out_prim: &mut Primitives) {
        let p = self.c.p;
        if !self.c.prim.nat_canonical || !self.c.prim.bool_canonical {
            return;
        }
        let (
            ba,
            arr,
            arr_mk,
            list,
            list_nil,
            list_cons,
            u8_n,
            u8_of_nat,
            char_n,
            char_of_nat,
            utf8_enc_n,
        ) = (
            self.c.prim.byte_array,
            self.c.prim.array,
            self.c.prim.array_mk,
            self.c.prim.list,
            self.c.prim.list_nil,
            self.c.prim.list_cons,
            self.c.prim.uint8,
            self.c.prim.uint8_of_nat,
            self.c.prim.char_ty,
            self.c.prim.char_of_nat,
            self.c.prim.list_utf8_encode,
        );
        if ba == 0
            || arr == 0
            || arr_mk == 0
            || list == 0
            || list_nil == 0
            || list_cons == 0
            || u8_n == 0
            || u8_of_nat == 0
            || char_n == 0
            || char_of_nat == 0
            || utf8_enc_n == 0
        {
            return;
        }

        let res: Option<u32> = (|| -> Option<u32> {
            let (add_n, div_n, mod_n, ble_n) = (
                cert_nat.add?.0,
                cert_nat.div?.0,
                cert_nat.mod_n?.0,
                cert_nat.ble?.0,
            );
            let fin_n = self.c.prim.fin;
            let fin_mk = self.c.prim.fin_mk;
            if fin_n == 0
                || fin_mk == 0
                || !self.c.prim.fin_canonical
                || !p
                    .get(fin_n)
                    .is_some_and(|d| is_nat_to_type0(p, *d, self.c.prim.nat))
                || !p.get(fin_mk).is_some_and(|d| d.params == 0)
            {
                return None;
            }
            let bv_n = p.lookup_path(&["BitVec"])?;
            let u32_n = p.lookup_path(&["UInt32"])?;
            let enc_char_n = p.lookup_path(&["String", "utf8EncodeChar"])?;
            let append_n = p.lookup_path(&["List", "append"])?;
            let flat_map_n = p.lookup_path(&["List", "flatMap"])?;

            let (u8_on_ix, _, _) = safe_def0(p, u8_of_nat)?;
            let (ch_on_ix, _, _) = safe_def0(p, char_of_nat)?;
            let (enc_ch_ix, _, _) = safe_def0(p, enc_char_n)?;
            let (utf8_enc_ix, _, _) = safe_def0(p, utf8_enc_n)?;
            let (append_ix, _, _) = safe_def_n(p, append_n, 1)?;
            let (flat_map_ix, _, _) = safe_def_n(p, flat_map_n, 2)?;

            // Validate canonical `ByteArray`, `Array`, `List`, `BitVec`, `UInt8`, `UInt32`, `Char`
            // (exact universe-parameter arity, `d.ty` sort, and constructor metadata).
            let ba_d = p.get(ba)?;
            let ba_ind = p.ind(ba)?;
            if ba_d.params != 0
                || !is_type0_sort(p, ba_d.ty)
                || ba_ind.params != 0
                || ba_ind.indices != 0
                || ba_ind.nested != 0
                || ba_ind.all.as_ref() != [ba]
                || ba_ind.ctors.len() != 1
            {
                return None;
            }
            let ba_mk = ba_ind.ctors[0];
            if !p.get(ba_mk).is_some_and(|d| d.params == 0)
                || !p
                    .ctor(ba_mk)
                    .is_some_and(|c| c.induct == ba && c.params == 0 && c.fields == 1 && c.idx == 0)
            {
                return None;
            }
            let arr_d = p.get(arr)?;
            let arr_ind = p.ind(arr)?;
            if !is_type_u_to_type_u(p, *arr_d)
                || arr_ind.params != 1
                || arr_ind.indices != 0
                || arr_ind.nested != 0
                || arr_ind.all.as_ref() != [arr]
                || arr_ind.ctors.as_ref() != [arr_mk]
                || !p
                    .get(arr_mk)
                    .is_some_and(|d| p.decl_lists.get(d.params).len() == 1)
                || !p.ctor(arr_mk).is_some_and(|c| {
                    c.induct == arr && c.params == 1 && c.fields == 1 && c.idx == 0
                })
            {
                return None;
            }
            let list_d = p.get(list)?;
            let list_ind = p.ind(list)?;
            if !is_type_u_to_type_u(p, *list_d)
                || list_ind.params != 1
                || list_ind.indices != 0
                || list_ind.nested != 0
                || list_ind.all.as_ref() != [list]
                || list_ind.ctors.as_ref() != [list_nil, list_cons]
                || !p
                    .get(list_nil)
                    .is_some_and(|d| p.decl_lists.get(d.params).len() == 1)
                || !p
                    .get(list_cons)
                    .is_some_and(|d| p.decl_lists.get(d.params).len() == 1)
                || !p.ctor(list_nil).is_some_and(|c| {
                    c.induct == list && c.params == 1 && c.fields == 0 && c.idx == 0
                })
                || !p.ctor(list_cons).is_some_and(|c| {
                    c.induct == list && c.params == 1 && c.fields == 2 && c.idx == 1
                })
            {
                return None;
            }
            let u8_d = p.get(u8_n)?;
            let u8_ind = p.ind(u8_n)?;
            if u8_d.params != 0
                || !is_type0_sort(p, u8_d.ty)
                || u8_ind.params != 0
                || u8_ind.indices != 0
                || u8_ind.nested != 0
                || u8_ind.rec
                || u8_ind.all.as_ref() != [u8_n]
                || u8_ind.ctors.len() != 1
            {
                return None;
            }
            let u8_ctor_n = u8_ind.ctors[0];
            if !p.get(u8_ctor_n).is_some_and(|d| d.params == 0)
                || !p.ctor(u8_ctor_n).is_some_and(|c| {
                    c.induct == u8_n && c.params == 0 && c.fields == 1 && c.idx == 0
                })
            {
                return None;
            }
            let bv_d = p.get(bv_n)?;
            let bv_ind = p.ind(bv_n)?;
            if !is_nat_to_type0(p, *bv_d, self.c.prim.nat)
                || bv_ind.params != 1
                || bv_ind.indices != 0
                || bv_ind.nested != 0
                || bv_ind.rec
                || bv_ind.all.as_ref() != [bv_n]
                || bv_ind.ctors.len() != 1
            {
                return None;
            }
            let bv_ctor_n = bv_ind.ctors[0];
            if !p.get(bv_ctor_n).is_some_and(|d| d.params == 0)
                || !p.ctor(bv_ctor_n).is_some_and(|c| {
                    c.induct == bv_n && c.params == 1 && c.fields == 1 && c.idx == 0
                })
            {
                return None;
            }
            let u32_d = p.get(u32_n)?;
            let u32_ind = p.ind(u32_n)?;
            if u32_d.params != 0
                || !is_type0_sort(p, u32_d.ty)
                || u32_ind.params != 0
                || u32_ind.indices != 0
                || u32_ind.nested != 0
                || u32_ind.rec
                || u32_ind.all.as_ref() != [u32_n]
                || u32_ind.ctors.len() != 1
            {
                return None;
            }
            let u32_ctor_n = u32_ind.ctors[0];
            if !p.get(u32_ctor_n).is_some_and(|d| d.params == 0)
                || !p.ctor(u32_ctor_n).is_some_and(|c| {
                    c.induct == u32_n && c.params == 0 && c.fields == 1 && c.idx == 0
                })
            {
                return None;
            }
            let u32_uses_bitvec = p.lookup_path(&["UInt32", "ofBitVec"]) == Some(u32_ctor_n);
            let char_d = p.get(char_n)?;
            let char_ind = p.ind(char_n)?;
            if char_d.params != 0
                || !is_type0_sort(p, char_d.ty)
                || char_ind.params != 0
                || char_ind.indices != 0
                || char_ind.nested != 0
                || char_ind.rec
                || char_ind.all.as_ref() != [char_n]
                || char_ind.ctors.len() != 1
            {
                return None;
            }
            let char_ctor_n = char_ind.ctors[0];
            if !p.get(char_ctor_n).is_some_and(|d| d.params == 0)
                || !p.ctor(char_ctor_n).is_some_and(|c| {
                    c.induct == char_n && c.params == 0 && c.fields == 2 && c.idx == 0
                })
            {
                return None;
            }

            let mut max_ix = u8_on_ix
                .max(ch_on_ix)
                .max(enc_ch_ix)
                .max(utf8_enc_ix)
                .max(append_ix)
                .max(flat_map_ix)
                .max(decl_ix(p, add_n)?)
                .max(decl_ix(p, div_n)?)
                .max(decl_ix(p, mod_n)?)
                .max(decl_ix(p, ble_n)?)
                .max(decl_ix(p, ba)?)
                .max(decl_ix(p, ba_mk)?)
                .max(decl_ix(p, arr)?)
                .max(decl_ix(p, arr_mk)?)
                .max(decl_ix(p, list)?)
                .max(decl_ix(p, list_nil)?)
                .max(decl_ix(p, list_cons)?)
                .max(decl_ix(p, fin_n)?)
                .max(decl_ix(p, fin_mk)?)
                .max(decl_ix(p, bv_n)?)
                .max(decl_ix(p, bv_ctor_n)?)
                .max(decl_ix(p, u8_n)?)
                .max(decl_ix(p, u8_ctor_n)?)
                .max(decl_ix(p, u32_n)?)
                .max(decl_ix(p, u32_ctor_n)?)
                .max(decl_ix(p, char_n)?)
                .max(decl_ix(p, char_ctor_n)?);

            let bool_rec = self.certified_bool_rec(max_ix + 1)?;
            max_ix = max_ix.max(decl_ix(p, bool_rec)?);

            let proj_u32_to_nat = |tc: &mut Self, u32_v: V| -> V {
                if u32_uses_bitvec {
                    let p_bv = tc.c.v(Val::Proj(u32_n, 0, u32_v));
                    let p_fin = tc.c.v(Val::Proj(bv_n, 0, p_bv));
                    tc.c.v(Val::Proj(fin_n, 0, p_fin))
                } else {
                    let p_fin = tc.c.v(Val::Proj(u32_n, 0, u32_v));
                    tc.c.v(Val::Proj(fin_n, 0, p_fin))
                }
            };

            // 1. Verify `UInt8.ofNat n` projects to `n % 256` (checking `n % 2^8` via
            //    `Nat.pow` only on fallback so `Nat.pow` is not unconditionally required).
            self.c.h.clear();
            self.set_limit(max_ix + 1);
            {
                let nat_c = self.mk_const(self.c.prim.nat, &[]);
                let vn = self.push_local(nat_c);
                let u8_v = self.call(u8_of_nat, &[vn]);
                let p_bv = self.c.v(Val::Proj(u8_n, 0, u8_v));
                let p_fin = self.c.v(Val::Proj(bv_n, 0, p_bv));
                let p_nat = self.c.v(Val::Proj(fin_n, 0, p_fin));
                let c256 = self.c.v(Val::Small(256));
                let exp_mod256 = self.call(mod_n, &[vn, c256]);
                let u8_ok = if self.eq_ok(p_nat, exp_mod256) {
                    true
                } else if let Some(pow_n) = cert_nat.pow.map(|pn| pn.0) {
                    let pow_ix = decl_ix(p, pow_n)?;
                    if pow_ix > max_ix {
                        max_ix = pow_ix;
                        self.set_limit(max_ix + 1);
                    }
                    let two = self.c.v(Val::Small(2));
                    let eight = self.c.v(Val::Small(8));
                    let pow28 = self.call(pow_n, &[two, eight]);
                    let exp_pow = self.call(mod_n, &[vn, pow28]);
                    self.eq_ok(p_nat, exp_pow)
                } else {
                    false
                };
                if !u8_ok {
                    return None;
                }
            }

            // 2. Verify `Char.ofNat n` produces `Char.mk` with scalar value `n` for every
            //    valid Unicode scalar (`n < 0xd800 || (0xdfff < n && n < 0x110000)`).
            self.c.h.clear();
            self.set_limit(max_ix + 1);
            {
                let nat_c = self.mk_const(self.c.prim.nat, &[]);
                let succ_c = self.mk_const(self.c.prim.succ, &[]);
                let vn = self.push_local(nat_c);
                let succ_vn = self.c.app(succ_c, vn);
                let c_d800 = self.c.v(Val::Small(0xd800));
                let c_e000 = self.c.v(Val::Small(0xe000));
                let c_110000 = self.c.v(Val::Small(0x110000));
                let cond_lo = self.call(ble_n, &[succ_vn, c_d800]);
                let cond_hi1 = self.call(ble_n, &[c_e000, vn]);
                let cond_hi2 = self.call(ble_n, &[succ_vn, c_110000]);
                let check_char_cp = |tc: &mut Self, expr: V, exp_cp: V| -> bool {
                    let Some(w) = tc.whnf(expr) else {
                        return false;
                    };
                    let mut sp = Vec::new();
                    let h = tc.unwrap_spine(w, &mut sp);
                    if tc.head_const(h) != Some(char_ctor_n) || sp.len() != 2 {
                        return false;
                    }
                    let cp = proj_u32_to_nat(tc, sp[0]);
                    tc.eq_ok(cp, exp_cp)
                };

                let call = self.call(char_of_nat, &[vn]);
                let br0 = self.extract_bool_branch(call, bool_rec)?;
                let char_of_nat_ok = if self.eq_ok(br0.major, cond_lo) {
                    // Lean 4.38 `instDecidableOr` nested decision tree:
                    // `if n < 0xd800 then n else if 0xe000 <= n then (if n < 0x110000 then n else 0) else 0`
                    if !check_char_cp(self, br0.true_branch, vn) {
                        false
                    } else if let Some(br1) = self.extract_bool_branch(br0.false_branch, bool_rec) {
                        if !self.eq_ok(br1.major, cond_hi1) {
                            false
                        } else if let Some(br2) =
                            self.extract_bool_branch(br1.true_branch, bool_rec)
                        {
                            self.eq_ok(br2.major, cond_hi2)
                                && check_char_cp(self, br2.true_branch, vn)
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                } else {
                    // Lean 4.36/4.37 combined `Bool.or` / `Bool.and` branch:
                    let (Some(or_b), Some(and_b)) = (
                        p.lookup_path(&["Bool", "or"]),
                        p.lookup_path(&["Bool", "and"]),
                    ) else {
                        return None;
                    };
                    let (or_ix, _, _) = safe_def0(p, or_b)?;
                    let (and_ix, _, _) = safe_def0(p, and_b)?;
                    if or_ix > max_ix || and_ix > max_ix {
                        max_ix = max_ix.max(or_ix).max(and_ix);
                        self.set_limit(max_ix + 1);
                    }
                    let or_c = self.mk_const(or_b, &[]);
                    let and_c = self.mk_const(and_b, &[]);
                    let or_tbl = [
                        (false, false, false),
                        (false, true, true),
                        (true, false, true),
                        (true, true, true),
                    ];
                    let and_tbl = [
                        (false, false, false),
                        (false, true, false),
                        (true, false, false),
                        (true, true, true),
                    ];
                    if !self.check_bool_truth_table(or_c, or_tbl)
                        || !self.check_bool_truth_table(and_c, and_tbl)
                    {
                        return None;
                    }
                    let cond_hi = self.call(and_b, &[cond_hi1, cond_hi2]);
                    let exp_cond = self.call(or_b, &[cond_lo, cond_hi]);
                    self.eq_ok(br0.major, exp_cond) && check_char_cp(self, br0.true_branch, vn)
                };
                if !char_of_nat_ok {
                    return None;
                }
            }

            // 3. Verify `String.utf8EncodeChar c` matches the 4 RFC 3629 UTF-8 branches.
            self.c.h.clear();
            self.set_limit(max_ix + 1);
            {
                let char_c = self.mk_const(char_n, &[]);
                let u8_c = self.mk_const(u8_n, &[]);
                let vc = self.push_local(char_c);
                let c_val = self.c.v(Val::Proj(char_n, 0, vc));
                let v = proj_u32_to_nat(self, c_val);
                let nil_u8 = self.call_lvls(list_nil, &[0], &[u8_c]);
                let cons_u8 = self.call_lvls(list_cons, &[0], &[u8_c]);

                type Utf8RangeSpec = (u64, &'static [(u64, u64, u64)]);
                const RANGES: &[Utf8RangeSpec] = &[
                    (0x7f, &[(0, 0, 0)]),
                    (0x7ff, &[(64, 0x20, 0xc0), (0, 0x40, 0x80)]),
                    (
                        0xffff,
                        &[(4096, 0x10, 0xe0), (64, 0x40, 0x80), (0, 0x40, 0x80)],
                    ),
                    (
                        0,
                        &[
                            (262_144, 0x08, 0xf0),
                            (4096, 0x40, 0x80),
                            (64, 0x40, 0x80),
                            (0, 0x40, 0x80),
                        ],
                    ),
                ];
                let mut cur_expr = self.call(enc_char_n, &[vc]);
                for &(bound, specs) in RANGES {
                    let mut exp_list = nil_u8;
                    for &(d, m, t) in specs.iter().rev() {
                        let mut x = v;
                        for (k, op) in [(d, div_n), (m, mod_n), (t, add_n)] {
                            if k != 0 {
                                let kc = self.c.v(Val::Small(k));
                                x = self.call(op, &[x, kc]);
                            }
                        }
                        let byte = self.call(u8_of_nat, &[x]);
                        exp_list = self.c.apps(cons_u8, &[byte, exp_list]);
                    }
                    if bound != 0 {
                        let br = self.extract_bool_branch(cur_expr, bool_rec)?;
                        let b_c = self.c.v(Val::Small(bound));
                        let exp_cond = self.call(ble_n, &[v, b_c]);
                        if !self.eq_ok(br.major, exp_cond) || !self.eq_ok(br.true_branch, exp_list)
                        {
                            return None;
                        }
                        cur_expr = br.false_branch;
                    } else if !self.eq_ok(cur_expr, exp_list) {
                        return None;
                    }
                }
            }

            // 4. Verify `List.append` and `List.flatMap` canonical equations.
            self.c.h.clear();
            self.set_limit(max_ix + 1);
            let l1 = self.lvl1();
            let type0 = self.c.v(Val::Sort(l1));
            {
                let va = self.push_local(type0);
                let list_a = self.call_lvls(list, &[0], &[va]);
                let nil_a = self.call_lvls(list_nil, &[0], &[va]);
                let cons_a = self.call_lvls(list_cons, &[0], &[va]);
                let vx = self.push_local(va);
                let vxs = self.push_local(list_a);
                let vys = self.push_local(list_a);
                let cons_x_xs = self.c.apps(cons_a, &[vx, vxs]);
                let app_c = self.call_lvls(append_n, &[0], &[va]);
                let app_nil = self.c.apps(app_c, &[nil_a, vys]);
                let app_cons = self.c.apps(app_c, &[cons_x_xs, vys]);
                let app_xs_ys = self.c.apps(app_c, &[vxs, vys]);
                let cons_x_app = self.c.apps(cons_a, &[vx, app_xs_ys]);
                if !self.eq_ok(app_nil, vys) || !self.eq_ok(app_cons, cons_x_app) {
                    return None;
                }
            }

            let char_c = self.mk_const(char_n, &[]);
            let u8_c = self.mk_const(u8_n, &[]);
            let ba_c = self.mk_const(ba, &[]);
            let list_char = self.call_lvls(list, &[0], &[char_c]);
            let list_u8 = self.call_lvls(list, &[0], &[u8_c]);
            let nil_u8 = self.call_lvls(list_nil, &[0], &[u8_c]);
            let cons_u8 = self.call_lvls(list_cons, &[0], &[u8_c]);
            {
                let nil_char = self.call_lvls(list_nil, &[0], &[char_c]);
                let cons_char = self.call_lvls(list_cons, &[0], &[char_c]);
                let f_ty = self.mk_arrow(char_c, list_u8);
                let vf = self.push_local(f_ty);
                let vc = self.push_local(char_c);
                let vcs = self.push_local(list_char);
                let cons_c_cs = self.c.apps(cons_char, &[vc, vcs]);
                let fm_f = self.call_lvls(flat_map_n, &[0, 0], &[char_c, u8_c, vf]);
                let fm_nil = self.c.app(fm_f, nil_char);
                let fm_cons = self.c.app(fm_f, cons_c_cs);
                let fc = self.c.app(vf, vc);
                let fm_cs = self.c.app(fm_f, vcs);
                let exp_cons = self.call_lvls(append_n, &[0], &[u8_c, fc, fm_cs]);
                if !self.eq_ok(fm_nil, nil_u8) || !self.eq_ok(fm_cons, exp_cons) {
                    return None;
                }
            }

            // 5. Verify `List.utf8Encode l`:
            //    (a) Lean >= 4.38 direct form: `ByteArray.mk (Array.mk UInt8 (List.flatMap String.utf8EncodeChar l))`
            //    (b) Lean 4.36/4.37 form: `List.toByteArray (List.flatMap String.utf8EncodeChar l)`
            //        with canonical `List.concat` + `List.toByteArray(.loop)`.
            let vl = self.push_local(list_char);
            let lhs = self.call(utf8_enc_n, &[vl]);
            let enc_fn = self.mk_const(enc_char_n, &[]);
            let flat_bytes = self.call_lvls(flat_map_n, &[0, 0], &[char_c, u8_c, enc_fn, vl]);
            let arr_bytes = self.call_lvls(arr_mk, &[0], &[u8_c, flat_bytes]);
            let direct_rhs = self.call(ba_mk, &[arr_bytes]);
            if self.eq_ok(lhs, direct_rhs) {
                return Some(max_ix);
            }

            let concat_n = p.lookup_path(&["List", "concat"])?;
            let to_ba_n = p.lookup_path(&["List", "toByteArray"])?;
            let to_ba_loop_n = p.lookup_path(&["List", "toByteArray", "loop"])?;
            let (concat_ix, _, _) = safe_def_n(p, concat_n, 1)?;
            let (to_ba_ix, _, _) = safe_def0(p, to_ba_n)?;
            let (to_ba_loop_ix, _, _) = safe_def0(p, to_ba_loop_n)?;
            let extra_ix = concat_ix.max(to_ba_ix).max(to_ba_loop_ix);
            if extra_ix > max_ix {
                max_ix = extra_ix;
                self.set_limit(max_ix + 1);
            }
            {
                let va = self.push_local(type0);
                let list_a = self.call_lvls(list, &[0], &[va]);
                let nil_a = self.call_lvls(list_nil, &[0], &[va]);
                let cons_a = self.call_lvls(list_cons, &[0], &[va]);
                let vx = self.push_local(va);
                let vy = self.push_local(va);
                let vxs = self.push_local(list_a);
                let cons_x_xs = self.c.apps(cons_a, &[vx, vxs]);
                let cat_c = self.call_lvls(concat_n, &[0], &[va]);
                let cat_nil = self.c.apps(cat_c, &[nil_a, vx]);
                let singleton_x = self.c.apps(cons_a, &[vx, nil_a]);
                let cat_cons = self.c.apps(cat_c, &[cons_x_xs, vy]);
                let cat_xs_y = self.c.apps(cat_c, &[vxs, vy]);
                let cons_x_cat = self.c.apps(cons_a, &[vx, cat_xs_y]);
                if !self.eq_ok(cat_nil, singleton_x) || !self.eq_ok(cat_cons, cons_x_cat) {
                    return None;
                }
            }
            {
                let arr_mk_u8 = self.call_lvls(arr_mk, &[0], &[u8_c]);
                let cat_u8 = self.call_lvls(concat_n, &[0], &[u8_c]);
                let vb = self.push_local(u8_c);
                let vbs = self.push_local(list_u8);
                let vxs = self.push_local(list_u8);
                let vr = self.push_local(ba_c);
                let mk_ba = |tc: &mut Self, xs: V| {
                    let arr_v = tc.c.app(arr_mk_u8, xs);
                    tc.call(ba_mk, &[arr_v])
                };
                let ba_empty = mk_ba(self, nil_u8);
                let ba_xs = mk_ba(self, vxs);
                let xs_cat_b = self.c.apps(cat_u8, &[vxs, vb]);
                let ba_xs_b = mk_ba(self, xs_cat_b);
                let cons_b_bs = self.c.apps(cons_u8, &[vb, vbs]);
                let l_nil = self.call(to_ba_loop_n, &[nil_u8, vr]);
                let l_cons = self.call(to_ba_loop_n, &[cons_b_bs, ba_xs]);
                let l_step = self.call(to_ba_loop_n, &[vbs, ba_xs_b]);
                let to_ba_bs = self.call(to_ba_n, &[vbs]);
                let l_init = self.call(to_ba_loop_n, &[vbs, ba_empty]);
                if !self.eq_ok(l_nil, vr)
                    || !self.eq_ok(l_cons, l_step)
                    || !self.eq_ok(to_ba_bs, l_init)
                {
                    return None;
                }
            }
            let to_ba_rhs = self.call(to_ba_n, &[flat_bytes]);
            if self.eq_ok(lhs, to_ba_rhs) {
                Some(max_ix)
            } else {
                None
            }
        })();

        if let Some(valid_after) = res {
            out_prim.utf8_encode_valid_after = valid_after;
        }
    }
}

/// O(1) prefilter + pure non-native symbolic certification for all candidate `Nat.*` and
/// `3.2.0 ByteArray.{size,getAsNat!}` shortcuts in `prim`.
///
/// Clears all uncertified ops from `prim` first, then re-inserts ONLY operators that satisfy
/// their canonical symbolic equations under bounded pure non-native reduction.
pub(crate) fn certify_primitives(
    p: &ProgramView<'_>,
    prim: &mut Primitives,
    step_budget: u64,
    heap_cap: usize,
) -> CertifiedNatOps {
    let cand_size = prim.byte_array_size;
    let cand_get = prim.byte_array_get_as_nat;
    let has_nat_cand = prim.nat_canonical && prim.ops_len > 0;
    let has_ba_cand = p.v320 && prim.nat_canonical && (cand_size != 0 || cand_get != 0);
    let has_utf8_cand = prim.nat_canonical
        && prim.bool_canonical
        && prim.string_of_byte_array != 0
        && prim.is_valid_utf8 != 0
        && prim.list_utf8_encode != 0;

    prim.clear_ops();
    if !has_nat_cand && !has_ba_cand && !has_utf8_cand {
        return CertifiedNatOps::default();
    }

    // Fast O(1) syntactic prefilter: avoid even allocating `Check`/`Heap` unless at least one
    // candidate is a safe 0-level-param `Def`.
    let wk = &p.well_known;
    let nat_cands = [
        wk.nat_add,
        wk.nat_sub,
        wk.nat_mul,
        wk.nat_pow,
        wk.nat_div,
        wk.nat_mod,
        wk.nat_gcd,
        wk.nat_beq,
        wk.nat_ble,
        wk.nat_land,
        wk.nat_lor,
        wk.nat_xor,
        wk.nat_shift_left,
        wk.nat_shift_right,
    ];
    let any_nat_def = has_nat_cand
        && nat_cands
            .into_iter()
            .flatten()
            .any(|nid| safe_def0(p, nid.0).is_some());
    let any_ba_def = has_ba_cand
        && ((cand_size != 0 && safe_def0(p, cand_size).is_some())
            || (cand_get != 0 && safe_def0(p, cand_get).is_some()));
    let any_utf8_def = has_utf8_cand && safe_def0(p, prim.list_utf8_encode).is_some();
    if !any_nat_def && !any_ba_def && !any_utf8_def {
        return CertifiedNatOps::default();
    }

    let naturals = SharedNaturals::default();
    let mut tc = CertTc::new(p, prim.clone(), &naturals, step_budget, heap_cap);
    let cert_nat = if any_nat_def {
        tc.certify_all_nat_ops(prim)
    } else {
        CertifiedNatOps::default()
    };
    if any_ba_def {
        tc.certify_byte_array_ops(&cert_nat, cand_size, cand_get, prim);
    }
    if any_utf8_def {
        tc.certify_utf8_encode(&cert_nat, prim);
    }
    cert_nat
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::OwnedProgram;
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, LevelId,
        LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };
    use crate::CheckPolicy;
    use flk_ir::arena::intern::GlobalArena;

    fn add_canonical_nat(a: &mut GlobalArena) -> (NameId, NameId, NameId, NameId) {
        let nat = a.intern_name_str(NameId::ANONYMOUS, "Nat");
        let zero = a.intern_name_str(nat, "zero");
        let succ = a.intern_name_str(nat, "succ");
        let rec = a.intern_name_str(nat, "rec");
        let u = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(LevelNode::Param(u));
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let su = a.intern_sort(lu);
        let nc = a.intern_const(nat, &[]);
        let zc = a.intern_const(zero, &[]);
        let sc = a.intern_const(succ, &[]);
        let rc = a.intern_const(rec, &[lu]);
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let bi = BinderInfo::Default;
        let succ_ty = a.intern_forall(NameId::ANONYMOUS, nc, nc, bi);
        let mot_ty = a.intern_forall(NameId::ANONYMOUS, nc, su, bi);
        let mz_ty = a.intern_app(b0, zc);
        let sb1 = a.intern_app(sc, b1);
        let m_sb1 = a.intern_app(b3, sb1);
        let m_b0 = a.intern_app(b2, b0);
        let ms_inner = a.intern_forall(NameId::ANONYMOUS, m_b0, m_sb1, bi);
        let ms_ty = a.intern_forall(NameId::ANONYMOUS, nc, ms_inner, bi);
        let ret = a.intern_app(b3, b0);
        let r3 = a.intern_forall(NameId::ANONYMOUS, nc, ret, bi);
        let r2 = a.intern_forall(NameId::ANONYMOUS, ms_ty, r3, bi);
        let r1 = a.intern_forall(NameId::ANONYMOUS, mz_ty, r2, bi);
        let rec_ty = a.intern_forall(NameId::ANONYMOUS, mot_ty, r1, bi);
        let rz = a.intern_lam(NameId::ANONYMOUS, ms_ty, b1, bi);
        let rz = a.intern_lam(NameId::ANONYMOUS, mz_ty, rz, bi);
        let rz = a.intern_lam(NameId::ANONYMOUS, mot_ty, rz, bi);
        let rec_ih = a.intern_app(rc, b3);
        let rec_ih = a.intern_app(rec_ih, b2);
        let rec_ih = a.intern_app(rec_ih, b1);
        let rec_ih = a.intern_app(rec_ih, b0);
        let rs_body = a.intern_app(b1, b0);
        let rs_body = a.intern_app(rs_body, rec_ih);
        let rs = a.intern_lam(NameId::ANONYMOUS, nc, rs_body, bi);
        let rs = a.intern_lam(NameId::ANONYMOUS, ms_ty, rs, bi);
        let rs = a.intern_lam(NameId::ANONYMOUS, mz_ty, rs, bi);
        let rs = a.intern_lam(NameId::ANONYMOUS, mot_ty, rs, bi);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nat,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([nat]),
                ctors: Box::new([zero, succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: zero,
                    level_params: Box::new([]),
                    ty: nc,
                    indep_ind: nat,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: succ,
                    level_params: Box::new([]),
                    ty: succ_ty,
                    indep_ind: nat,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: rec,
                level_params: Box::new([u]),
                ty: rec_ty,
                all: Box::new([nat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: zero,
                        nfields: 0,
                        rhs: rz,
                    },
                    RecursorRule {
                        ctor: succ,
                        nfields: 1,
                        rhs: rs,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        (nat, zero, succ, rec)
    }

    #[test]
    fn issue423_certifier_bounds_omega_dos_and_distinguishes_forged_vs_canonical_nat_add() {
        let bi = BinderInfo::Default;
        // 1. Non-terminating / Omega `def Nat.add` must terminate cleanly within step/heap budget
        //    and disable the native shortcut without hanging or OOMing.
        {
            let mut a = GlobalArena::new();
            let (nat, _, _, _) = add_canonical_nat(&mut a);
            let nc = a.intern_const(nat, &[]);
            let b0 = a.intern_bvar(0);
            let add = a.intern_name_str(nat, "add");
            let inner_ty = a.intern_forall(NameId::ANONYMOUS, nc, nc, bi);
            let ty = a.intern_forall(NameId::ANONYMOUS, nc, inner_ty, bi);
            // `let ω := fun x : Nat => x x; ω ω` (ill-typed self-application loop)
            let self_app = a.intern_app(b0, b0);
            let omega = a.intern_lam(NameId::ANONYMOUS, nc, self_app, bi);
            let loop_e = a.intern_app(omega, omega);
            let inner_body = a.intern_lam(NameId::ANONYMOUS, nc, loop_e, bi);
            let body = a.intern_lam(NameId::ANONYMOUS, nc, inner_body, bi);
            a.push_decl(Decl::Definition {
                name: add,
                level_params: Box::new([]),
                ty,
                val: body,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([add]),
            });
            a.finalize_readonly();
            let prog = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1)
                .expect("lower omega arena");
            let view = prog.view(&a);
            let prim = Primitives::new(&view);
            assert_eq!(
                prim.nat_op(add.0),
                None,
                "divergent/ill-typed Nat.add must abort under budget and stay uncertified"
            );
        }

        // 2. Forged constant `def Nat.add _ _ := Nat.zero` disables shortcut; canonical Peano enables it.
        for canonical in [false, true] {
            let mut a = GlobalArena::new();
            let (nat, zero, succ, rec) = add_canonical_nat(&mut a);
            let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
            let nc = a.intern_const(nat, &[]);
            let zc = a.intern_const(zero, &[]);
            let sc = a.intern_const(succ, &[]);
            let rec1 = a.intern_const(rec, &[l1]);
            let b0 = a.intern_bvar(0);
            let b1 = a.intern_bvar(1);
            let add = a.intern_name_str(nat, "add");
            let inner_ty = a.intern_forall(NameId::ANONYMOUS, nc, nc, bi);
            let ty = a.intern_forall(NameId::ANONYMOUS, nc, inner_ty, bi);
            let body: ExprId = if canonical {
                let mot = a.intern_lam(NameId::ANONYMOUS, nc, nc, bi);
                let sb0 = a.intern_app(sc, b0);
                let step1 = a.intern_lam(NameId::ANONYMOUS, nc, sb0, bi);
                let step = a.intern_lam(NameId::ANONYMOUS, nc, step1, bi);
                let r = a.intern_app(rec1, mot);
                let r = a.intern_app(r, b1);
                let r = a.intern_app(r, step);
                let r = a.intern_app(r, b0);
                let inner_b = a.intern_lam(NameId::ANONYMOUS, nc, r, bi);
                a.intern_lam(NameId::ANONYMOUS, nc, inner_b, bi)
            } else {
                let inner_b = a.intern_lam(NameId::ANONYMOUS, nc, zc, bi);
                a.intern_lam(NameId::ANONYMOUS, nc, inner_b, bi)
            };
            a.push_decl(Decl::Definition {
                name: add,
                level_params: Box::new([]),
                ty,
                val: body,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([add]),
            });
            a.finalize_readonly();
            let prog = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1)
                .expect("lower nat.add arena");
            let view = prog.view(&a);
            let prim = Primitives::new(&view);
            assert_eq!(
                prim.nat_op(add.0),
                canonical.then_some(NatOp::Add),
                "canonical={canonical}"
            );
        }

        // 3. Swapped `Bool` constructor order (`[Bool.true, Bool.false]`) fails `bool_canonical`.
        {
            let mut a = GlobalArena::new();
            let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
            let type0 = a.intern_sort(l1);
            let bool_n = a.intern_name_str(NameId::ANONYMOUS, "Bool");
            let bt = a.intern_name_str(bool_n, "true");
            let bf = a.intern_name_str(bool_n, "false");
            let bc = a.intern_const(bool_n, &[]);
            a.push_inductive_block(
                vec![InductiveInfo {
                    name: bool_n,
                    level_params: Box::new([]),
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([bool_n]),
                    ctors: Box::new([bt, bf]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![
                    ConstructorInfo {
                        name: bt,
                        level_params: Box::new([]),
                        ty: bc,
                        indep_ind: bool_n,
                        cidx: 0,
                        num_params: 0,
                        num_fields: 0,
                        is_unsafe: false,
                    },
                    ConstructorInfo {
                        name: bf,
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
            a.finalize_readonly();
            let prog = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1)
                .expect("lower swapped bool arena");
            let view = prog.view(&a);
            let prim = Primitives::new(&view);
            assert!(
                !prim.bool_canonical,
                "swapped Bool constructor order must disable bool_canonical"
            );
        }
    }

    #[test]
    fn issue423_unverified_rec_guards_in_iter_reduce_and_equality() {
        let bi = BinderInfo::Default;
        // 1. Unverified single-ctor structure recursor with `rule.fields = u32::MAX` (and another
        //    with matching `c.fields == rule.fields == 200_000 > DEFAULT_CERT_HEAP_CAP`) reached
        //    past `NATIVE_DEPTH_LIMIT` (`> 64` nested `Proj`s) inside `Nat.add` must NOT OOM in
        //    iterative `reduce_iter_inner` or recursive `iota`, and must leave `Nat.add` uncertified.
        for (ctor_fields, rule_fields) in [(0u32, u32::MAX), (200_000u32, 200_000u32)] {
            let mut a = GlobalArena::new();
            let (nat, zero, _, _) = add_canonical_nat(&mut a);
            let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
            let type0 = a.intern_sort(l1);
            let nc = a.intern_const(nat, &[]);
            let zc = a.intern_const(zero, &[]);
            let b0 = a.intern_bvar(0);

            let box_s = a.intern_name_str(NameId::ANONYMOUS, "BoxS");
            let box_mk = a.intern_name_str(box_s, "mk");
            let box_rec = a.intern_name_str(box_s, "rec");
            let box_c = a.intern_const(box_s, &[]);
            let box_rec_c = a.intern_const(box_rec, &[]);
            a.push_inductive_block(
                vec![InductiveInfo {
                    name: box_s,
                    level_params: Box::new([]),
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([box_s]),
                    ctors: Box::new([box_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: box_mk,
                    level_params: Box::new([]),
                    ty: box_c,
                    indep_ind: box_s,
                    cidx: 0,
                    num_params: 0,
                    num_fields: ctor_fields,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: box_rec,
                    level_params: Box::new([]),
                    ty: nc,
                    all: Box::new([box_s]),
                    num_params: 0,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 1,
                    rules: Box::new([RecursorRule {
                        ctor: box_mk,
                        nfields: rule_fields,
                        rhs: zc,
                    }]),
                    k: false,
                    is_unsafe: false,
                }],
            );

            // Wrap `BoxS.rec nc b0 b0` inside 72 nested `Proj`s to exceed `NATIVE_DEPTH_LIMIT = 64`.
            let mut body_core = a.intern_app(box_rec_c, nc);
            body_core = a.intern_app(body_core, b0);
            body_core = a.intern_app(body_core, b0);
            for _ in 0..72 {
                body_core = a.intern_proj(box_s, 0, body_core);
            }
            let add = a.intern_name_str(nat, "add");
            let inner_ty = a.intern_forall(NameId::ANONYMOUS, nc, nc, bi);
            let ty = a.intern_forall(NameId::ANONYMOUS, nc, inner_ty, bi);
            let inner_b = a.intern_lam(NameId::ANONYMOUS, nc, body_core, bi);
            let body = a.intern_lam(NameId::ANONYMOUS, nc, inner_b, bi);
            a.push_decl(Decl::Definition {
                name: add,
                level_params: Box::new([]),
                ty,
                val: body,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([add]),
            });
            a.finalize_readonly();
            let prog = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1)
                .expect("lower unverified structure rec arena");
            let view = prog.view(&a);
            let prim = Primitives::new(&view);
            assert_eq!(
                prim.nat_op(add.0),
                None,
                "unverified RecRule fields ({ctor_fields}, {rule_fields}) must not OOM or certify"
            );
        }

        // 2. Unverified `RecEntry` with `num_params = u32::MAX, num_motives = 1` and
        //    `ConstructorInfo` with `num_params = u32::MAX, num_fields = 1` must not panic/wrap on
        //    `major() + 1` or `params + fields` during `Check::whnf` / `Check::eq` (including v320).
        for v320 in [false, true] {
            let mut a = GlobalArena::new();
            if v320 {
                a.format_version = Some("3.2.0".into());
            }
            let (nat, zero, _, _) = add_canonical_nat(&mut a);
            let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
            let type0 = a.intern_sort(l1);
            let nc = a.intern_const(nat, &[]);
            let zc = a.intern_const(zero, &[]);
            let b0 = a.intern_bvar(0);

            let ov_s = a.intern_name_str(NameId::ANONYMOUS, "OvS");
            if v320 {
                a.set_ind_v320_flags(
                    ov_s,
                    crate::types::ind_flags::HAS_EXPLICIT_V320
                        | crate::types::ind_flags::HAS_ETA
                        | crate::types::ind_flags::IS_K
                        | crate::types::ind_flags::HAS_LARGE_ELIM,
                );
            }
            let ov_mk = a.intern_name_str(ov_s, "mk");
            let ov_rec = a.intern_name_str(ov_s, "rec");
            let ov_c = a.intern_const(ov_s, &[]);
            let ov_rec_c = a.intern_const(ov_rec, &[]);
            let ov_mk_c = a.intern_const(ov_mk, &[]);
            a.push_inductive_block(
                vec![InductiveInfo {
                    name: ov_s,
                    level_params: Box::new([]),
                    ty: type0,
                    num_params: 0,
                    num_indices: 0,
                    all: Box::new([ov_s]),
                    ctors: Box::new([ov_mk]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![ConstructorInfo {
                    name: ov_mk,
                    level_params: Box::new([]),
                    ty: ov_c,
                    indep_ind: ov_s,
                    cidx: 0,
                    num_params: u32::MAX,
                    num_fields: 1,
                    is_unsafe: false,
                }],
                vec![RecursorInfo {
                    name: ov_rec,
                    level_params: Box::new([]),
                    ty: nc,
                    all: Box::new([ov_s]),
                    num_params: u32::MAX,
                    num_indices: 0,
                    num_motives: 1,
                    num_minors: 0,
                    rules: Box::new([RecursorRule {
                        ctor: ov_mk,
                        nfields: 0,
                        rhs: zc,
                    }]),
                    k: true,
                    is_unsafe: false,
                }],
            );
            let add = a.intern_name_str(nat, "add");
            let inner_ty = a.intern_forall(NameId::ANONYMOUS, nc, nc, bi);
            let ty = a.intern_forall(NameId::ANONYMOUS, nc, inner_ty, bi);
            let call_rec = a.intern_app(ov_rec_c, b0);
            let call_mk = a.intern_app(ov_mk_c, call_rec);
            let inner_b = a.intern_lam(NameId::ANONYMOUS, nc, call_mk, bi);
            let body = a.intern_lam(NameId::ANONYMOUS, nc, inner_b, bi);
            a.push_decl(Decl::Definition {
                name: add,
                level_params: Box::new([]),
                ty,
                val: body,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([add]),
            });
            a.finalize_readonly();
            let prog = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1)
                .expect("lower overflow rec arena");
            let view = prog.view(&a);
            let prim = Primitives::new(&view);
            assert_eq!(
                prim.nat_op(add.0),
                None,
                "v320={v320}: overflowing RecEntry/Ctor metadata must not panic or certify"
            );
        }
    }

    #[test]
    fn issue423_certified_acc_rec_restores_limit_and_set_limit_clears_eq_cache() {
        let mut a = GlobalArena::new();
        let (nat, zero, _, _) = add_canonical_nat(&mut a);
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nc = a.intern_const(nat, &[]);
        let zc = a.intern_const(zero, &[]);
        let u = a.intern_name_str(NameId::ANONYMOUS, "u");
        let v = a.intern_name_str(NameId::ANONYMOUS, "v");

        // Malformed `Acc.rec` passing structural metadata checks but with non-Forall `ty = Nat`
        // so `expect_forall(rec_arm_ty)?` fails early inside `certified_acc_rec`.
        let acc = a.intern_name_str(NameId::ANONYMOUS, "Acc");
        let acc_intro = a.intern_name_str(acc, "intro");
        let acc_rec = a.intern_name_str(acc, "rec");
        a.push_inductive_block(
            vec![InductiveInfo {
                name: acc,
                level_params: Box::new([u]),
                ty: type0,
                num_params: 2,
                num_indices: 1,
                all: Box::new([acc]),
                ctors: Box::new([acc_intro]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: acc_intro,
                level_params: Box::new([u]),
                ty: nc,
                indep_ind: acc,
                cidx: 0,
                num_params: 2,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: acc_rec,
                level_params: Box::new([v, u]),
                ty: nc,
                all: Box::new([acc]),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: acc_intro,
                    nfields: 2,
                    rhs: zc,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        a.finalize_readonly();
        let prog = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1)
            .expect("lower malformed Acc arena");
        let view = prog.view(&a);
        let base_prim = Primitives::new_uncertified(&view);
        let naturals = SharedNaturals::default();
        let mut tc = CertTc::new(
            &view,
            base_prim,
            &naturals,
            DEFAULT_CERT_STEP_BUDGET,
            DEFAULT_CERT_HEAP_CAP,
        );
        tc.set_limit(99);
        let zero_v = tc.mk_const(zero.0, &[]);
        let nat_v = tc.mk_const(nat.0, &[]);
        tc.c.h.equal.put(zero_v, nat_v, false);
        assert_eq!(tc.c.h.equal.get(zero_v, nat_v), Some(false));
        #[cfg(feature = "accel-vm")]
        let gen_before = {
            let _ =
                tc.c.h
                    .accel_l1
                    .proj_step_cache
                    .get_or_insert_with(crate::accel_vm::WorkerAccelCache::alloc_proj_step_cache);
            tc.c.h.accel_l1.prefix_gen
        };

        assert_eq!(
            tc.certified_acc_rec(99),
            None,
            "malformed Acc.rec must fail certification"
        );
        assert_eq!(
            tc.c.limit, 99,
            "certified_acc_rec early return must restore self.c.limit"
        );
        assert_eq!(
            tc.c.h.equal.get(zero_v, nat_v),
            None,
            "set_limit must clear EqCache when limit changes"
        );
        // Lowering `limit` via `set_limit` must bump `prefix_gen` so higher-limit
        // `proj_step_cache` / `GroupFact` entries cannot leak across visibility boundaries.
        tc.set_limit(10);
        #[cfg(feature = "accel-vm")]
        assert_ne!(
            tc.c.h.accel_l1.prefix_gen, gen_before,
            "lowering limit in set_limit must invalidate prefix/proj_step caches"
        );
    }

    #[derive(Clone, Copy)]
    struct Utf8CertFixtureCfg {
        lean438_mode: bool,
        include_nat_pow: bool,
        u8_uses_pow: bool,
        u8_lparams: usize,
        char_of_nat_lparams: usize,
        append_lparams: usize,
        flat_map_lparams: usize,
        bool_or_lparams: usize,
        concat_lparams: usize,
        to_ba_lparams: usize,
        u8_is_prop: bool,
        ba_is_prop: bool,
        char_is_prop: bool,
        u32_is_prop: bool,
        bv_is_prop: bool,
        append_as_thm: bool,
        flat_map_as_thm: bool,
    }

    impl Default for Utf8CertFixtureCfg {
        fn default() -> Self {
            Self {
                lean438_mode: true,
                include_nat_pow: false,
                u8_uses_pow: false,
                u8_lparams: 0,
                char_of_nat_lparams: 0,
                append_lparams: 1,
                flat_map_lparams: 2,
                bool_or_lparams: 0,
                concat_lparams: 1,
                to_ba_lparams: 0,
                u8_is_prop: false,
                ba_is_prop: false,
                char_is_prop: false,
                u32_is_prop: false,
                bv_is_prop: false,
                append_as_thm: false,
                flat_map_as_thm: false,
            }
        }
    }

    fn run_utf8_cert_fixture(cfg: Utf8CertFixtureCfg) -> u32 {
        struct B(std::cell::RefCell<GlobalArena>);
        impl B {
            fn new() -> Self {
                Self(std::cell::RefCell::new(GlobalArena::new()))
            }
            fn nm(&self, parent: NameId, seg: &str) -> NameId {
                self.0.borrow_mut().intern_name_str(parent, seg)
            }
            fn lvl(&self, node: LevelNode) -> LevelId {
                self.0.borrow_mut().intern_level(node)
            }
            fn sort(&self, l: LevelId) -> ExprId {
                self.0.borrow_mut().intern_sort(l)
            }
            fn bvar(&self, i: u32) -> ExprId {
                self.0.borrow_mut().intern_bvar(i)
            }
            fn cnst(&self, n: NameId, ls: &[LevelId]) -> ExprId {
                self.0.borrow_mut().intern_const(n, ls)
            }
            fn nat_u64(&self, v: u64) -> ExprId {
                self.0.borrow_mut().intern_nat_u64(v)
            }
            fn proj(&self, s: NameId, i: u32, e: ExprId) -> ExprId {
                self.0.borrow_mut().intern_proj(s, i, e)
            }
            fn app(&self, f: ExprId, x: ExprId) -> ExprId {
                self.0.borrow_mut().intern_app(f, x)
            }
            fn apps(&self, mut f: ExprId, xs: &[ExprId]) -> ExprId {
                for &x in xs {
                    f = self.app(f, x);
                }
                f
            }
            fn pis(&self, ds: &[ExprId], mut body: ExprId) -> ExprId {
                for &d in ds.iter().rev() {
                    body = self.0.borrow_mut().intern_forall(
                        NameId::ANONYMOUS,
                        d,
                        body,
                        BinderInfo::Default,
                    );
                }
                body
            }
            fn lams(&self, ds: &[ExprId], mut body: ExprId) -> ExprId {
                for &d in ds.iter().rev() {
                    body = self.0.borrow_mut().intern_lam(
                        NameId::ANONYMOUS,
                        d,
                        body,
                        BinderInfo::Default,
                    );
                }
                body
            }
            fn push_decl(&self, d: Decl) {
                self.0.borrow_mut().push_decl(d);
            }
            fn push_ind(
                &self,
                inds: Vec<InductiveInfo>,
                ctors: Vec<ConstructorInfo>,
                recs: Vec<RecursorInfo>,
            ) {
                self.0.borrow_mut().push_inductive_block(inds, ctors, recs);
            }
            fn into_inner(self) -> GlobalArena {
                let mut a = self.0.into_inner();
                a.finalize_readonly();
                a
            }
        }

        let b = B::new();
        let (nat, zero, succ, _) = add_canonical_nat(&mut b.0.borrow_mut());
        let l1 = b.lvl(LevelNode::Succ(LevelId::ZERO));
        let prop = b.sort(LevelId::ZERO);
        let type0 = b.sort(l1);
        let u = b.nm(NameId::ANONYMOUS, "u");
        let v = b.nm(NameId::ANONYMOUS, "v");
        let w = b.nm(NameId::ANONYMOUS, "w");
        let lu = b.lvl(LevelNode::Param(u));
        let lv = b.lvl(LevelNode::Param(v));
        let lsu = b.lvl(LevelNode::Succ(lu));
        let lsv = b.lvl(LevelNode::Succ(lv));
        let su = b.sort(lu);
        let sv = b.sort(lv);
        let type_u = b.sort(lsu);
        let type_v = b.sort(lsv);
        let (b0, b1, b2, b3, b4, b5) = (
            b.bvar(0),
            b.bvar(1),
            b.bvar(2),
            b.bvar(3),
            b.bvar(4),
            b.bvar(5),
        );
        let nc = b.cnst(nat, &[]);
        let zc = b.cnst(zero, &[]);
        let sc = b.cnst(succ, &[]);
        let mk_lparams = |n: usize| -> Box<[NameId]> {
            match n {
                0 => Box::new([]),
                1 => Box::new([u]),
                2 => Box::new([u, v]),
                _ => Box::new([u, v, w]),
            }
        };

        // Canonical `Bool` + `Bool.rec`
        let bool_n = b.nm(NameId::ANONYMOUS, "Bool");
        let b_false = b.nm(bool_n, "false");
        let b_true = b.nm(bool_n, "true");
        let b_rec = b.nm(bool_n, "rec");
        let bool_c = b.cnst(bool_n, &[]);
        let bf_c = b.cnst(b_false, &[]);
        let bt_c = b.cnst(b_true, &[]);
        let bm_ty = b.pis(&[bool_c], su);
        let b_rec_ty = b.pis(
            &[bm_ty, b.app(b0, bf_c), b.app(b1, bt_c), bool_c],
            b.app(b3, b0),
        );
        let b_rf = b.lams(&[bm_ty, b.app(b0, bf_c), b.app(b1, bt_c)], b1);
        let b_rt = b.lams(&[bm_ty, b.app(b0, bf_c), b.app(b1, bt_c)], b0);
        b.push_ind(
            vec![InductiveInfo {
                name: bool_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([bool_n]),
                ctors: Box::new([b_false, b_true]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: b_false,
                    level_params: Box::new([]),
                    ty: bool_c,
                    indep_ind: bool_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: b_true,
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
                name: b_rec,
                level_params: Box::new([u]),
                ty: b_rec_ty,
                all: Box::new([bool_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: b_false,
                        nfields: 0,
                        rhs: b_rf,
                    },
                    RecursorRule {
                        ctor: b_true,
                        nfields: 0,
                        rhs: b_rt,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );
        let brec1 = b.cnst(b_rec, &[l1]);

        // `True`
        let true_n = b.nm(NameId::ANONYMOUS, "True");
        let true_intro = b.nm(true_n, "intro");
        let true_c = b.cnst(true_n, &[]);
        let true_intro_c = b.cnst(true_intro, &[]);
        b.push_ind(
            vec![InductiveInfo {
                name: true_n,
                level_params: Box::new([]),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([true_n]),
                ctors: Box::new([true_intro]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: true_intro,
                level_params: Box::new([]),
                ty: true_c,
                indep_ind: true_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![],
        );

        // Axiomatized `Nat.{add,div,mod,ble}` (+ optional `Nat.pow`) passed in `CertifiedNatOps`
        // so tests isolate `certify_utf8_encode` cleanly and deterministically.
        let nat_bin_ty = b.pis(&[nc, nc], nc);
        let nat_ble_ty = b.pis(&[nc, nc], bool_c);
        let nat_add = b.nm(nat, "add");
        let nat_div = b.nm(nat, "div");
        let nat_mod = b.nm(nat, "mod");
        let nat_ble = b.nm(nat, "ble");
        for (nm, ty) in [
            (nat_add, nat_bin_ty),
            (nat_div, nat_bin_ty),
            (nat_mod, nat_bin_ty),
            (nat_ble, nat_ble_ty),
        ] {
            b.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::new([]),
                ty,
                is_unsafe: false,
            });
        }
        let nat_pow = if cfg.include_nat_pow {
            let nm = b.nm(nat, "pow");
            b.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::new([]),
                ty: nat_bin_ty,
                is_unsafe: false,
            });
            Some(nm)
        } else {
            None
        };
        let add_c = b.cnst(nat_add, &[]);
        let div_c = b.cnst(nat_div, &[]);
        let mod_c = b.cnst(nat_mod, &[]);
        let ble_c = b.cnst(nat_ble, &[]);

        // `Bool.or` / `Bool.and` when testing Lean 4.36/4.37 fallback branch
        let (bool_or, bool_and) = if !cfg.lean438_mode {
            let or_n = b.nm(bool_n, "or");
            let and_n = b.nm(bool_n, "and");
            let bbin_ty = b.pis(&[bool_c, bool_c], bool_c);
            let or_body = b.lams(
                &[bool_c, bool_c],
                b.apps(brec1, &[b.lams(&[bool_c], bool_c), b0, bt_c, b1]),
            );
            let and_body = b.lams(
                &[bool_c, bool_c],
                b.apps(brec1, &[b.lams(&[bool_c], bool_c), bf_c, b0, b1]),
            );
            b.push_decl(Decl::Definition {
                name: or_n,
                level_params: mk_lparams(cfg.bool_or_lparams),
                ty: bbin_ty,
                val: or_body,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([or_n]),
            });
            b.push_decl(Decl::Definition {
                name: and_n,
                level_params: Box::new([]),
                ty: bbin_ty,
                val: and_body,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([and_n]),
            });
            (Some(or_n), Some(and_n))
        } else {
            (None, None)
        };

        // `Fin`, `BitVec`, `UInt8`, `UInt32`, `Char`
        let fin = b.nm(NameId::ANONYMOUS, "Fin");
        let fin_mk = b.nm(fin, "mk");
        let fin_c = b.cnst(fin, &[]);
        let fin_mk_c = b.cnst(fin_mk, &[]);
        b.push_ind(
            vec![InductiveInfo {
                name: fin,
                level_params: Box::new([]),
                ty: b.pis(&[nc], type0),
                num_params: 1,
                num_indices: 0,
                all: Box::new([fin]),
                ctors: Box::new([fin_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: fin_mk,
                level_params: Box::new([]),
                ty: b.pis(&[nc, nc, true_c], b.app(fin_c, b2)),
                indep_ind: fin,
                cidx: 0,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![],
        );

        let bv = b.nm(NameId::ANONYMOUS, "BitVec");
        let bv_of_fin = b.nm(bv, "ofFin");
        let bv_c = b.cnst(bv, &[]);
        let bv_of_fin_c = b.cnst(bv_of_fin, &[]);
        let n8 = b.nat_u64(8);
        let n32 = b.nat_u64(32);
        let n256 = b.nat_u64(256);
        let n2p32 = b.nat_u64(1u64 << 32);
        let fin256 = b.app(fin_c, n256);
        let bv_sort = if cfg.bv_is_prop { prop } else { type0 };
        b.push_ind(
            vec![InductiveInfo {
                name: bv,
                level_params: Box::new([]),
                ty: b.pis(&[nc], bv_sort),
                num_params: 1,
                num_indices: 0,
                all: Box::new([bv]),
                ctors: Box::new([bv_of_fin]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: bv_of_fin,
                level_params: Box::new([]),
                ty: b.pis(&[nc, fin256], b.app(bv_c, b1)),
                indep_ind: bv,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![],
        );

        let u8_n = b.nm(NameId::ANONYMOUS, "UInt8");
        let u8_ctor = b.nm(u8_n, "ofBitVec");
        let u8_c = b.cnst(u8_n, &[]);
        let u8_ctor_c = b.cnst(u8_ctor, &[]);
        let bv8 = b.app(bv_c, n8);
        b.push_ind(
            vec![InductiveInfo {
                name: u8_n,
                level_params: mk_lparams(cfg.u8_lparams),
                ty: if cfg.u8_is_prop { prop } else { type0 },
                num_params: 0,
                num_indices: 0,
                all: Box::new([u8_n]),
                ctors: Box::new([u8_ctor]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: u8_ctor,
                level_params: mk_lparams(cfg.u8_lparams),
                ty: b.pis(&[bv8], u8_c),
                indep_ind: u8_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![],
        );
        let u8_of_nat = b.nm(u8_n, "ofNat");
        let u8_mod_rhs = if cfg.u8_uses_pow {
            let pow_c = b.cnst(nat_pow.expect("u8_uses_pow requires pow"), &[]);
            let two = b.nat_u64(2);
            b.apps(mod_c, &[b0, b.apps(pow_c, &[two, n8])])
        } else {
            b.apps(mod_c, &[b0, n256])
        };
        b.push_decl(Decl::Definition {
            name: u8_of_nat,
            level_params: Box::new([]),
            ty: b.pis(&[nc], u8_c),
            val: b.lams(
                &[nc],
                b.app(
                    u8_ctor_c,
                    b.apps(
                        bv_of_fin_c,
                        &[n8, b.apps(fin_mk_c, &[n256, u8_mod_rhs, true_intro_c])],
                    ),
                ),
            ),
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([u8_of_nat]),
        });
        let u8_on_c = b.cnst(u8_of_nat, &[]);

        let u32_n = b.nm(NameId::ANONYMOUS, "UInt32");
        let u32_ctor = b.nm(u32_n, "ofBitVec");
        let u32_c = b.cnst(u32_n, &[]);
        let u32_ctor_c = b.cnst(u32_ctor, &[]);
        let bv32 = b.app(bv_c, n32);
        b.push_ind(
            vec![InductiveInfo {
                name: u32_n,
                level_params: Box::new([]),
                ty: if cfg.u32_is_prop { prop } else { type0 },
                num_params: 0,
                num_indices: 0,
                all: Box::new([u32_n]),
                ctors: Box::new([u32_ctor]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: u32_ctor,
                level_params: Box::new([]),
                ty: b.pis(&[bv32], u32_c),
                indep_ind: u32_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![],
        );

        let char_n = b.nm(NameId::ANONYMOUS, "Char");
        let char_mk = b.nm(char_n, "mk");
        let char_c = b.cnst(char_n, &[]);
        let char_mk_c = b.cnst(char_mk, &[]);
        b.push_ind(
            vec![InductiveInfo {
                name: char_n,
                level_params: Box::new([]),
                ty: if cfg.char_is_prop { prop } else { type0 },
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
                ty: b.pis(&[u32_c, true_c], char_c),
                indep_ind: char_n,
                cidx: 0,
                num_params: 0,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![],
        );
        let char_of_nat = b.nm(char_n, "ofNat");
        let mk_char = |cp: ExprId| -> ExprId {
            let fin_v = b.apps(fin_mk_c, &[n2p32, cp, true_intro_c]);
            let bv_v = b.apps(bv_of_fin_c, &[n32, fin_v]);
            b.apps(char_mk_c, &[b.app(u32_ctor_c, bv_v), true_intro_c])
        };
        let char_zero = mk_char(zc);
        let char_b0 = mk_char(b0);
        let c_d800 = b.nat_u64(0xd800);
        let c_e000 = b.nat_u64(0xe000);
        let c_110000 = b.nat_u64(0x110000);
        let succ_b0 = b.app(sc, b0);
        let cond_lo = b.apps(ble_c, &[succ_b0, c_d800]);
        let cond_hi1 = b.apps(ble_c, &[c_e000, b0]);
        let cond_hi2 = b.apps(ble_c, &[succ_b0, c_110000]);
        let char_mot = b.lams(&[bool_c], char_c);
        let char_on_body = if cfg.lean438_mode {
            let br2 = b.apps(brec1, &[char_mot, char_zero, char_b0, cond_hi2]);
            let br1 = b.apps(brec1, &[char_mot, char_zero, br2, cond_hi1]);
            b.apps(brec1, &[char_mot, br1, char_b0, cond_lo])
        } else {
            let or_c = b.cnst(bool_or.unwrap(), &[]);
            let and_c = b.cnst(bool_and.unwrap(), &[]);
            let cond = b.apps(or_c, &[cond_lo, b.apps(and_c, &[cond_hi1, cond_hi2])]);
            b.apps(brec1, &[char_mot, char_zero, char_b0, cond])
        };
        b.push_decl(Decl::Definition {
            name: char_of_nat,
            level_params: mk_lparams(cfg.char_of_nat_lparams),
            ty: b.pis(&[nc], char_c),
            val: b.lams(&[nc], char_on_body),
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([char_of_nat]),
        });

        // `List.{u}` + `List.rec`
        let list = b.nm(NameId::ANONYMOUS, "List");
        let nil = b.nm(list, "nil");
        let cons = b.nm(list, "cons");
        let list_rec = b.nm(list, "rec");
        let list_u_c = b.cnst(list, &[lu]);
        let nil_u_c = b.cnst(nil, &[lu]);
        let cons_u_c = b.cnst(cons, &[lu]);
        let list_rec_vu_c = b.cnst(list_rec, &[lv, lu]);
        let list_a = b.app(list_u_c, b0);
        let list_a1 = b.app(list_u_c, b1);
        let list_a2 = b.app(list_u_c, b2);
        let list_a3 = b.app(list_u_c, b3);
        let lm_ty = b.pis(&[list_a], sv);
        let lmn_ty = b.app(b0, b.app(nil_u_c, b1));
        let lmc_ty = b.pis(
            &[b2, list_a3, b.app(b3, b0)],
            b.app(b4, b.apps(cons_u_c, &[b5, b2, b1])),
        );
        let lrec_ty = b.pis(&[type_u, lm_ty, lmn_ty, lmc_ty, list_a3], b.app(b3, b0));
        let lrhs_nil = b.lams(&[type_u, lm_ty, lmn_ty, lmc_ty], b1);
        let lrhs_cons = b.lams(
            &[type_u, lm_ty, lmn_ty, lmc_ty, b3, b.app(list_u_c, b4)],
            b.apps(b2, &[b1, b0, b.apps(list_rec_vu_c, &[b5, b4, b3, b2, b0])]),
        );
        b.push_ind(
            vec![InductiveInfo {
                name: list,
                level_params: Box::new([u]),
                ty: b.pis(&[type_u], type_u),
                num_params: 1,
                num_indices: 0,
                all: Box::new([list]),
                ctors: Box::new([nil, cons]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: nil,
                    level_params: Box::new([u]),
                    ty: b.pis(&[type_u], list_a),
                    indep_ind: list,
                    cidx: 0,
                    num_params: 1,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: cons,
                    level_params: Box::new([u]),
                    ty: b.pis(&[type_u, b0, list_a1], list_a2),
                    indep_ind: list,
                    cidx: 1,
                    num_params: 1,
                    num_fields: 2,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: list_rec,
                level_params: Box::new([v, u]),
                ty: lrec_ty,
                all: Box::new([list]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: nil,
                        nfields: 0,
                        rhs: lrhs_nil,
                    },
                    RecursorRule {
                        ctor: cons,
                        nfields: 2,
                        rhs: lrhs_cons,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        // `Array.{u}` & `ByteArray`
        let array = b.nm(NameId::ANONYMOUS, "Array");
        let array_mk = b.nm(array, "mk");
        let array_u_c = b.cnst(array, &[lu]);
        b.push_ind(
            vec![InductiveInfo {
                name: array,
                level_params: Box::new([u]),
                ty: b.pis(&[type_u], type_u),
                num_params: 1,
                num_indices: 0,
                all: Box::new([array]),
                ctors: Box::new([array_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: array_mk,
                level_params: Box::new([u]),
                ty: b.pis(&[type_u, list_a], b.app(array_u_c, b1)),
                indep_ind: array,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![],
        );

        let ba = b.nm(NameId::ANONYMOUS, "ByteArray");
        let ba_mk = b.nm(ba, "mk");
        let ba_c = b.cnst(ba, &[]);
        let ba_mk_c = b.cnst(ba_mk, &[]);
        let arr0_u8 = b.app(b.cnst(array, &[LevelId::ZERO]), u8_c);
        b.push_ind(
            vec![InductiveInfo {
                name: ba,
                level_params: Box::new([]),
                ty: if cfg.ba_is_prop { prop } else { type0 },
                num_params: 0,
                num_indices: 0,
                all: Box::new([ba]),
                ctors: Box::new([ba_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: ba_mk,
                level_params: Box::new([]),
                ty: b.pis(&[arr0_u8], ba_c),
                indep_ind: ba,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![],
        );

        // `List.append.{u}`
        let append = b.nm(list, "append");
        let append_ty = b.pis(&[type_u, list_a, list_a1], list_a2);
        let lrec_su_u = b.cnst(list_rec, &[lsu, lu]);
        let app_mot = b.lams(&[b.app(list_u_c, b2)], b.app(list_u_c, b3));
        let app_step = b.lams(
            &[b2, b.app(list_u_c, b3), b.app(list_u_c, b4)],
            b.apps(cons_u_c, &[b5, b2, b0]),
        );
        let append_val = b.lams(
            &[type_u, list_a, list_a1],
            b.apps(lrec_su_u, &[b2, app_mot, b0, app_step, b1]),
        );
        if cfg.append_as_thm {
            b.push_decl(Decl::Theorem {
                name: append,
                level_params: mk_lparams(cfg.append_lparams),
                ty: append_ty,
                val: append_val,
                all: Box::new([append]),
            });
        } else {
            b.push_decl(Decl::Definition {
                name: append,
                level_params: mk_lparams(cfg.append_lparams),
                ty: append_ty,
                val: append_val,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([append]),
            });
        }

        // `List.flatMap.{u, v}`
        let flat_map = b.nm(list, "flatMap");
        let list_v_c = b.cnst(list, &[lv]);
        let nil_v_c = b.cnst(nil, &[lv]);
        let append_v_c = b.cnst(append, &[lv]);
        let lrec_sv_u = b.cnst(list_rec, &[lsv, lu]);
        let f_ty = b.pis(&[b1], b.app(list_v_c, b1));
        let fm_ty = b.pis(
            &[type_u, type_v, f_ty, b.app(list_u_c, b2)],
            b.app(list_v_c, b2),
        );
        let fm_mot = b.lams(&[b.app(list_u_c, b3)], b.app(list_v_c, b3));
        let fm_nil = b.app(nil_v_c, b2);
        let fm_step = b.lams(
            &[b3, b.app(list_u_c, b4), b.app(list_v_c, b4)],
            b.apps(append_v_c, &[b5, b.app(b4, b2), b0]),
        );
        let fm_val = b.lams(
            &[type_u, type_v, f_ty, b.app(list_u_c, b2)],
            b.apps(lrec_sv_u, &[b3, fm_mot, fm_nil, fm_step, b0]),
        );
        if cfg.flat_map_as_thm {
            b.push_decl(Decl::Theorem {
                name: flat_map,
                level_params: mk_lparams(cfg.flat_map_lparams),
                ty: fm_ty,
                val: fm_val,
                all: Box::new([flat_map]),
            });
        } else {
            b.push_decl(Decl::Definition {
                name: flat_map,
                level_params: mk_lparams(cfg.flat_map_lparams),
                ty: fm_ty,
                val: fm_val,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([flat_map]),
            });
        }

        // `String.utf8EncodeChar`
        let str_n = b.nm(NameId::ANONYMOUS, "String");
        let enc_char = b.nm(str_n, "utf8EncodeChar");
        let list0_u8 = b.app(b.cnst(list, &[LevelId::ZERO]), u8_c);
        let nil0_u8 = b.app(b.cnst(nil, &[LevelId::ZERO]), u8_c);
        let cons0_u8 = b.app(b.cnst(cons, &[LevelId::ZERO]), u8_c);
        let v_nat = b.proj(
            fin,
            0,
            b.proj(bv, 0, b.proj(u32_n, 0, b.proj(char_n, 0, b0))),
        );
        let mk_bytes = |specs: &[(u64, u64, u64)]| -> ExprId {
            let mut acc = nil0_u8;
            for &(d, m, t) in specs.iter().rev() {
                let mut x = v_nat;
                for (k, op_c) in [(d, div_c), (m, mod_c), (t, add_c)] {
                    if k != 0 {
                        x = b.apps(op_c, &[x, b.nat_u64(k)]);
                    }
                }
                acc = b.apps(cons0_u8, &[b.app(u8_on_c, x), acc]);
            }
            acc
        };
        let b1_list = mk_bytes(&[(0, 0, 0)]);
        let b2_list = mk_bytes(&[(64, 0x20, 0xc0), (0, 0x40, 0x80)]);
        let b3_list = mk_bytes(&[(4096, 0x10, 0xe0), (64, 0x40, 0x80), (0, 0x40, 0x80)]);
        let b4_list = mk_bytes(&[
            (262_144, 0x08, 0xf0),
            (4096, 0x40, 0x80),
            (64, 0x40, 0x80),
            (0, 0x40, 0x80),
        ]);
        let lu8_mot = b.lams(&[bool_c], list0_u8);
        let e3 = b.apps(
            brec1,
            &[
                lu8_mot,
                b4_list,
                b3_list,
                b.apps(ble_c, &[v_nat, b.nat_u64(0xffff)]),
            ],
        );
        let e2 = b.apps(
            brec1,
            &[
                lu8_mot,
                e3,
                b2_list,
                b.apps(ble_c, &[v_nat, b.nat_u64(0x7ff)]),
            ],
        );
        let e1 = b.apps(
            brec1,
            &[
                lu8_mot,
                e2,
                b1_list,
                b.apps(ble_c, &[v_nat, b.nat_u64(0x7f)]),
            ],
        );
        b.push_decl(Decl::Definition {
            name: enc_char,
            level_params: Box::new([]),
            ty: b.pis(&[char_c], list0_u8),
            val: b.lams(&[char_c], e1),
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([enc_char]),
        });

        let list0_char = b.app(b.cnst(list, &[LevelId::ZERO]), char_c);
        let enc_char_c = b.cnst(enc_char, &[]);
        let flat_map_00 = b.cnst(flat_map, &[LevelId::ZERO, LevelId::ZERO]);
        let flat_bytes = b.apps(flat_map_00, &[char_c, u8_c, enc_char_c, b0]);
        let arr0_mk_u8 = b.app(b.cnst(array_mk, &[LevelId::ZERO]), u8_c);

        let utf8_enc = b.nm(list, "utf8Encode");
        let utf8_enc_val = if cfg.lean438_mode {
            b.lams(&[list0_char], b.app(ba_mk_c, b.app(arr0_mk_u8, flat_bytes)))
        } else {
            let concat = b.nm(list, "concat");
            let concat_ty = b.pis(&[type_u, list_a, b1], list_a2);
            let cat_mot = b.lams(&[b.app(list_u_c, b2)], b.app(list_u_c, b3));
            let cat_nil = b.apps(cons_u_c, &[b2, b0, b.app(nil_u_c, b2)]);
            let cat_step = b.lams(
                &[b2, b.app(list_u_c, b3), b.app(list_u_c, b4)],
                b.apps(cons_u_c, &[b5, b2, b0]),
            );
            b.push_decl(Decl::Definition {
                name: concat,
                level_params: mk_lparams(cfg.concat_lparams),
                ty: concat_ty,
                val: b.lams(
                    &[type_u, list_a, b1],
                    b.apps(lrec_su_u, &[b2, cat_mot, cat_nil, cat_step, b1]),
                ),
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([concat]),
            });
            let to_ba = b.nm(list, "toByteArray");
            let to_ba_loop = b.nm(to_ba, "loop");
            let lrec_1_0 = b.cnst(list_rec, &[l1, LevelId::ZERO]);
            let concat0_u8 = b.app(b.cnst(concat, &[LevelId::ZERO]), u8_c);
            let ba_to_ba = b.pis(&[ba_c], ba_c);
            let loop_mot = b.lams(&[list0_u8], ba_to_ba);
            let loop_nil = b.lams(&[ba_c], b0);
            let r_list = b.proj(array, 0, b.proj(ba, 0, b0));
            let r_next = b.app(
                ba_mk_c,
                b.app(arr0_mk_u8, b.apps(concat0_u8, &[r_list, b3])),
            );
            let loop_step = b.lams(&[u8_c, list0_u8, ba_to_ba, ba_c], b.app(b1, r_next));
            b.push_decl(Decl::Definition {
                name: to_ba_loop,
                level_params: Box::new([]),
                ty: b.pis(&[list0_u8, ba_c], ba_c),
                val: b.lams(
                    &[list0_u8],
                    b.apps(lrec_1_0, &[u8_c, loop_mot, loop_nil, loop_step, b0]),
                ),
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([to_ba_loop]),
            });
            let to_ba_loop_c = b.cnst(to_ba_loop, &[]);
            let ba_empty = b.app(ba_mk_c, b.app(arr0_mk_u8, nil0_u8));
            b.push_decl(Decl::Definition {
                name: to_ba,
                level_params: mk_lparams(cfg.to_ba_lparams),
                ty: b.pis(&[list0_u8], ba_c),
                val: b.lams(&[list0_u8], b.apps(to_ba_loop_c, &[b0, ba_empty])),
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([to_ba]),
            });
            b.lams(&[list0_char], b.app(b.cnst(to_ba, &[]), flat_bytes))
        };
        b.push_decl(Decl::Definition {
            name: utf8_enc,
            level_params: Box::new([]),
            ty: b.pis(&[list0_char], ba_c),
            val: utf8_enc_val,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: Box::new([utf8_enc]),
        });
        let a = b.into_inner();

        let prog = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1)
            .expect("lower utf8 cert fixture");
        let view = prog.view(&a);
        let mut out_prim = Primitives::new_uncertified(&view);
        out_prim.clear_ops();
        let cert_nat = CertifiedNatOps {
            add: Some(nat_add),
            pow: nat_pow,
            div: Some(nat_div),
            mod_n: Some(nat_mod),
            ble: Some(nat_ble),
            ..CertifiedNatOps::default()
        };
        let naturals = SharedNaturals::default();
        let mut tc = CertTc::new(
            &view,
            out_prim.clone(),
            &naturals,
            DEFAULT_CERT_STEP_BUDGET,
            DEFAULT_CERT_HEAP_CAP,
        );
        tc.certify_utf8_encode(&cert_nat, &mut out_prim);
        out_prim.utf8_encode_valid_after
    }

    #[test]
    fn issue589_certify_utf8_encode_canonical_and_without_nat_pow_accepts() {
        // P1-1: Lean 4.38 direct `List.utf8Encode` + `UInt8.ofNat` mod-256 WITHOUT `Nat.pow`
        // must certify cleanly (`utf8_encode_valid_after != u32::MAX`).
        let v438 = run_utf8_cert_fixture(Utf8CertFixtureCfg::default());
        assert_ne!(
            v438,
            u32::MAX,
            "canonical Lean 4.38 utf8Encode without Nat.pow must certify"
        );
        // Lean 4.36/4.37 `List.toByteArray` + `Bool.or`/`Bool.and` + `UInt8.ofNat` mod 2^8
        // fallback via `Nat.pow` must also certify cleanly.
        let v436 = run_utf8_cert_fixture(Utf8CertFixtureCfg {
            lean438_mode: false,
            include_nat_pow: true,
            u8_uses_pow: true,
            ..Utf8CertFixtureCfg::default()
        });
        assert_ne!(
            v436,
            u32::MAX,
            "canonical Lean 4.36/4.37 utf8Encode with Nat.pow fallback must certify"
        );
    }

    #[test]
    fn issue589_certify_utf8_encode_wrong_lparams_no_panic_and_rejects() {
        let cases: &[(&str, Utf8CertFixtureCfg)] = &[
            (
                "List.append.{u,v}",
                Utf8CertFixtureCfg {
                    append_lparams: 2,
                    ..Utf8CertFixtureCfg::default()
                },
            ),
            (
                "List.flatMap.{u}",
                Utf8CertFixtureCfg {
                    flat_map_lparams: 1,
                    ..Utf8CertFixtureCfg::default()
                },
            ),
            (
                "Bool.or.{u}",
                Utf8CertFixtureCfg {
                    lean438_mode: false,
                    bool_or_lparams: 1,
                    ..Utf8CertFixtureCfg::default()
                },
            ),
            (
                "UInt8.{u}",
                Utf8CertFixtureCfg {
                    u8_lparams: 1,
                    ..Utf8CertFixtureCfg::default()
                },
            ),
            (
                "Char.ofNat.{u}",
                Utf8CertFixtureCfg {
                    char_of_nat_lparams: 1,
                    ..Utf8CertFixtureCfg::default()
                },
            ),
            (
                "List.concat.{u,v}",
                Utf8CertFixtureCfg {
                    lean438_mode: false,
                    concat_lparams: 2,
                    ..Utf8CertFixtureCfg::default()
                },
            ),
            (
                "List.toByteArray.{u}",
                Utf8CertFixtureCfg {
                    lean438_mode: false,
                    to_ba_lparams: 1,
                    ..Utf8CertFixtureCfg::default()
                },
            ),
        ];
        for &(label, cfg) in cases {
            assert_eq!(
                run_utf8_cert_fixture(cfg),
                u32::MAX,
                "{label}: wrong universe-parameter arity must not panic and must reject certification"
            );
        }
    }

    #[test]
    fn issue589_certify_utf8_encode_rejects_prop_types_and_non_def_helpers() {
        let cases: &[(&str, Utf8CertFixtureCfg)] = &[
            (
                "UInt8 : Prop",
                Utf8CertFixtureCfg {
                    u8_is_prop: true,
                    ..Utf8CertFixtureCfg::default()
                },
            ),
            (
                "ByteArray : Prop",
                Utf8CertFixtureCfg {
                    ba_is_prop: true,
                    ..Utf8CertFixtureCfg::default()
                },
            ),
            (
                "Char : Prop",
                Utf8CertFixtureCfg {
                    char_is_prop: true,
                    ..Utf8CertFixtureCfg::default()
                },
            ),
            (
                "UInt32 : Prop",
                Utf8CertFixtureCfg {
                    u32_is_prop: true,
                    ..Utf8CertFixtureCfg::default()
                },
            ),
            (
                "BitVec : Nat -> Prop",
                Utf8CertFixtureCfg {
                    bv_is_prop: true,
                    ..Utf8CertFixtureCfg::default()
                },
            ),
            (
                "List.append as Theorem",
                Utf8CertFixtureCfg {
                    append_as_thm: true,
                    ..Utf8CertFixtureCfg::default()
                },
            ),
            (
                "List.flatMap as Theorem",
                Utf8CertFixtureCfg {
                    flat_map_as_thm: true,
                    ..Utf8CertFixtureCfg::default()
                },
            ),
        ];
        for &(label, cfg) in cases {
            assert_eq!(
                run_utf8_cert_fixture(cfg),
                u32::MAX,
                "{label}: non-canonical sort or non-Def helper must be rejected by certify_utf8_encode"
            );
        }
    }

    fn build_nat_add_arena_with_nat_sort(
        nat_sort_kind: &str,
        include_big_add_thm: bool,
    ) -> (GlobalArena, NameId) {
        let mut a = GlobalArena::new_uninterned();
        let u = a.intern_name_str(NameId::ANONYMOUS, "u");
        let v = a.intern_name_str(NameId::ANONYMOUS, "v");
        let lu = a.intern_level(LevelNode::Param(u));
        let lv = a.intern_level(LevelNode::Param(v));
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let l2 = a.intern_level(LevelNode::Succ(l1));
        let l_max_1_0 = a.intern_level(LevelNode::Max(l1, l0));
        let l_imax_0_1 = a.intern_level(LevelNode::IMax(l0, l1));
        let l_max_u_1 = a.intern_level(LevelNode::Max(lu, l1));
        let l_imax_u_1 = a.intern_level(LevelNode::IMax(lu, l1));

        let (nat_lvl, nat_lparams): (LevelId, Vec<NameId>) = match nat_sort_kind {
            "sort1" => (l1, vec![]),
            "max_1_0" => (l_max_1_0, vec![]),
            "imax_0_1" => (l_imax_0_1, vec![]),
            "max_u_1_poly" => (l_max_u_1, vec![u]),
            "max_u_1_closed" => (l_max_u_1, vec![]),
            "imax_u_1_poly" => (l_imax_u_1, vec![u]),
            "sort0" => (l0, vec![]),
            "sort2" => (l2, vec![]),
            other => panic!("unknown sort kind {other}"),
        };

        let prop = a.intern_sort(l0);
        let su = a.intern_sort(lu);
        let sv = a.intern_sort(lv);
        let nat_sort = a.intern_sort(nat_lvl);
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let b3 = a.intern_bvar(3);
        let b4 = a.intern_bvar(4);

        // Eq.{u}
        let eq = a.intern_name_str(NameId::ANONYMOUS, "Eq");
        let eq_refl = a.intern_name_str(eq, "refl");
        let eq_rec = a.intern_name_str(eq, "rec");
        let eq_u = a.intern_const(eq, &[lu]);
        let eq_refl_u = a.intern_const(eq_refl, &[lu]);
        let eq_ty = {
            let t = a.intern_forall(NameId::ANONYMOUS, b1, prop, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, b0, t, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, su, t, BinderInfo::Implicit)
        };
        let eq_refl_ty = {
            let app = a.intern_app(eq_u, b1);
            let app = a.intern_app(app, b0);
            let app = a.intern_app(app, b0);
            let t = a.intern_forall(NameId::ANONYMOUS, b0, app, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, su, t, BinderInfo::Implicit)
        };
        let motive_eq_ty = {
            let eq_axy = a.intern_app(eq_u, b2);
            let eq_axy = a.intern_app(eq_axy, b1);
            let eq_axy = a.intern_app(eq_axy, b0);
            let t = a.intern_forall(NameId::ANONYMOUS, eq_axy, sv, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, b1, t, BinderInfo::Default)
        };
        let minor_eq_ty = {
            let r = a.intern_app(eq_refl_u, b2);
            let r = a.intern_app(r, b1);
            let m = a.intern_app(b0, b1);
            a.intern_app(m, r)
        };
        let eq_rec_ty = {
            let tgt = a.intern_app(b3, b1);
            let tgt = a.intern_app(tgt, b0);
            let eq_h = a.intern_app(eq_u, b4);
            let eq_h = a.intern_app(eq_h, b3);
            let eq_h = a.intern_app(eq_h, b0);
            let t = a.intern_forall(NameId::ANONYMOUS, eq_h, tgt, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, b3, t, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, minor_eq_ty, t, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, motive_eq_ty, t, BinderInfo::Default);
            let t = a.intern_forall(NameId::ANONYMOUS, b0, t, BinderInfo::Default);
            a.intern_forall(NameId::ANONYMOUS, su, t, BinderInfo::Implicit)
        };
        let eq_rec_rhs = {
            let t = a.intern_lam(NameId::ANONYMOUS, minor_eq_ty, b0, BinderInfo::Default);
            let t = a.intern_lam(NameId::ANONYMOUS, motive_eq_ty, t, BinderInfo::Default);
            let t = a.intern_lam(NameId::ANONYMOUS, b0, t, BinderInfo::Default);
            a.intern_lam(NameId::ANONYMOUS, su, t, BinderInfo::Implicit)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: eq,
                level_params: vec![u].into_boxed_slice(),
                ty: eq_ty,
                num_params: 2,
                num_indices: 1,
                all: vec![eq].into_boxed_slice(),
                ctors: vec![eq_refl].into_boxed_slice(),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: eq_refl,
                level_params: vec![u].into_boxed_slice(),
                ty: eq_refl_ty,
                indep_ind: eq,
                cidx: 0,
                num_params: 2,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: eq_rec,
                level_params: vec![v, u].into_boxed_slice(),
                ty: eq_rec_ty,
                all: vec![eq].into_boxed_slice(),
                num_params: 2,
                num_indices: 1,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecursorRule {
                    ctor: eq_refl,
                    nfields: 0,
                    rhs: eq_rec_rhs,
                }]
                .into_boxed_slice(),
                k: true,
                is_unsafe: false,
            }],
        );

        // Nat with configurable sort (`Sort (max 1 0)`, `Sort (imax 0 1)`, `Sort (max u 1)`, ...)
        let nat = a.intern_name_str(NameId::ANONYMOUS, "Nat");
        let zero = a.intern_name_str(nat, "zero");
        let succ = a.intern_name_str(nat, "succ");
        let rec = a.intern_name_str(nat, "rec");
        let nc = if nat_lparams.is_empty() {
            a.intern_const(nat, &[])
        } else {
            a.intern_const(nat, &[lu])
        };
        let zc = if nat_lparams.is_empty() {
            a.intern_const(zero, &[])
        } else {
            a.intern_const(zero, &[lu])
        };
        let sc = if nat_lparams.is_empty() {
            a.intern_const(succ, &[])
        } else {
            a.intern_const(succ, &[lu])
        };
        let rec_lparams: Vec<NameId> = if nat_lparams.is_empty() {
            vec![u]
        } else {
            vec![v, u]
        };
        let rc = if nat_lparams.is_empty() {
            a.intern_const(rec, &[lu])
        } else {
            a.intern_const(rec, &[lv, lu])
        };
        let mot_sort = if nat_lparams.is_empty() { su } else { sv };
        let nat_to_nat = a.intern_forall(NameId::ANONYMOUS, nc, nc, BinderInfo::Default);
        let motive_ty = a.intern_forall(NameId::ANONYMOUS, nc, mot_sort, BinderInfo::Default);
        let z_ty = a.intern_app(b0, zc);
        let s_motive_n = a.intern_app(b2, b0);
        let s_succ_n = a.intern_app(sc, b1);
        let s_motive_sn = a.intern_app(b3, s_succ_n);
        let s_inner = a.intern_forall(
            NameId::ANONYMOUS,
            s_motive_n,
            s_motive_sn,
            BinderInfo::Default,
        );
        let s_ty = a.intern_forall(NameId::ANONYMOUS, nc, s_inner, BinderInfo::Default);
        let t_ret = a.intern_app(b3, b0);
        let rec_ty = a.intern_forall(NameId::ANONYMOUS, nc, t_ret, BinderInfo::Default);
        let rec_ty = a.intern_forall(NameId::ANONYMOUS, s_ty, rec_ty, BinderInfo::Default);
        let rec_ty = a.intern_forall(NameId::ANONYMOUS, z_ty, rec_ty, BinderInfo::Default);
        let rec_ty = a.intern_forall(NameId::ANONYMOUS, motive_ty, rec_ty, BinderInfo::Default);
        let rhs0 = a.intern_lam(NameId::ANONYMOUS, s_ty, b1, BinderInfo::Default);
        let rhs0 = a.intern_lam(NameId::ANONYMOUS, z_ty, rhs0, BinderInfo::Default);
        let rhs0 = a.intern_lam(NameId::ANONYMOUS, motive_ty, rhs0, BinderInfo::Default);
        let rec_call = a.intern_app(rc, b3);
        let rec_call = a.intern_app(rec_call, b2);
        let rec_call = a.intern_app(rec_call, b1);
        let rec_call = a.intern_app(rec_call, b0);
        let s_call = a.intern_app(b1, b0);
        let s_call = a.intern_app(s_call, rec_call);
        let rhs1 = a.intern_lam(NameId::ANONYMOUS, nc, s_call, BinderInfo::Default);
        let rhs1 = a.intern_lam(NameId::ANONYMOUS, s_ty, rhs1, BinderInfo::Default);
        let rhs1 = a.intern_lam(NameId::ANONYMOUS, z_ty, rhs1, BinderInfo::Default);
        let rhs1 = a.intern_lam(NameId::ANONYMOUS, motive_ty, rhs1, BinderInfo::Default);

        a.push_inductive_block(
            vec![InductiveInfo {
                name: nat,
                level_params: nat_lparams.clone().into_boxed_slice(),
                ty: nat_sort,
                num_params: 0,
                num_indices: 0,
                all: vec![nat].into_boxed_slice(),
                ctors: vec![zero, succ].into_boxed_slice(),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: zero,
                    level_params: nat_lparams.clone().into_boxed_slice(),
                    ty: nc,
                    indep_ind: nat,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: succ,
                    level_params: nat_lparams.clone().into_boxed_slice(),
                    ty: nat_to_nat,
                    indep_ind: nat,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: rec,
                level_params: rec_lparams.into_boxed_slice(),
                ty: rec_ty,
                all: vec![nat].into_boxed_slice(),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: vec![
                    RecursorRule {
                        ctor: zero,
                        nfields: 0,
                        rhs: rhs0,
                    },
                    RecursorRule {
                        ctor: succ,
                        nfields: 1,
                        rhs: rhs1,
                    },
                ]
                .into_boxed_slice(),
                k: false,
                is_unsafe: false,
            }],
        );

        let add = a.intern_name_str(nat, "add");
        let add_ty = a.intern_forall(NameId::ANONYMOUS, nc, nat_to_nat, BinderInfo::Default);
        let rec1 = if nat_lparams.is_empty() {
            a.intern_const(rec, &[l1])
        } else {
            a.intern_const(rec, &[l1, lu])
        };
        let mot_const_nat = a.intern_lam(NameId::ANONYMOUS, nc, nc, BinderInfo::Default);
        let succ_ih = a.intern_app(sc, b0);
        let step_lam = a.intern_lam(NameId::ANONYMOUS, nc, succ_ih, BinderInfo::Default);
        let step_lam = a.intern_lam(NameId::ANONYMOUS, nc, step_lam, BinderInfo::Default);
        let body = a.intern_app(rec1, mot_const_nat);
        let body = a.intern_app(body, b1);
        let body = a.intern_app(body, step_lam);
        let body = a.intern_app(body, b0);
        let add_val = a.intern_lam(NameId::ANONYMOUS, nc, body, BinderInfo::Default);
        let add_val = a.intern_lam(NameId::ANONYMOUS, nc, add_val, BinderInfo::Default);
        a.push_decl(Decl::Definition {
            name: add,
            level_params: nat_lparams.into_boxed_slice(),
            ty: add_ty,
            val: add_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: vec![add].into_boxed_slice(),
        });

        if include_big_add_thm {
            let add_c = a.intern_const(add, &[]);
            let n1 = a.intern_nat_u64(1);
            let n50m = a.intern_nat_u64(50_000_000);
            let n50m1 = a.intern_nat_u64(50_000_001);
            let lhs = a.intern_app(add_c, n1);
            let lhs = a.intern_app(lhs, n50m);
            let eq1 = a.intern_const(eq, &[l1]);
            let thm_ty = a.intern_app(eq1, nc);
            let thm_ty = a.intern_app(thm_ty, lhs);
            let thm_ty = a.intern_app(thm_ty, n50m1);
            let refl1 = a.intern_const(eq_refl, &[l1]);
            let thm_val = a.intern_app(refl1, nc);
            let thm_val = a.intern_app(thm_val, n50m1);
            let thm_n = a.intern_name_str(NameId::ANONYMOUS, "big_add_thm");
            a.push_decl(Decl::Theorem {
                name: thm_n,
                level_params: Box::default(),
                ty: thm_ty,
                val: thm_val,
                all: vec![thm_n].into_boxed_slice(),
            });
        }
        a.finalize_readonly();
        (a, add)
    }

    #[test]
    fn issue596_nat_sort_max_1_0_certifies_and_accelerates_large_nat_add() {
        for kind in ["max_1_0", "imax_0_1"] {
            let (arena, add) = build_nat_add_arena_with_nat_sort(kind, true);
            let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
            let view = owned.view(&arena);
            let nat_d = view.get(view.well_known.nat.unwrap().0).unwrap();
            assert!(
                is_type0_sort(&view, nat_d.ty),
                "{kind}: prim_cert::is_type0_sort must accept semantically equal Type 0 sort"
            );
            let prim = Primitives::new(&view);
            assert!(
                prim.nat_canonical,
                "{kind}: Nat : Sort ({kind}) must be recognized as canonical Type 0"
            );
            assert_eq!(
                prim.nat_op(add.0),
                Some(NatOp::Add),
                "{kind}: Nat.add must pass primitive certification"
            );
            let (outcome, _) = crate::check_arena_v2(&arena, crate::decl::CheckConfig::default());
            assert!(
                matches!(outcome, crate::types::KernelOutcome::Accepted),
                "{kind}: Nat.add 1 50000000 = 50000001 must accept via native Nat acceleration, got {outcome:?}"
            );
        }
    }

    #[test]
    fn issue596_non_type0_nat_sorts_never_certify_as_type0() {
        // `Nat : Sort (max u 1)` with `levelParams = []` is rejected even earlier at header
        // validation (`UNDECLARED_LEVEL_PARAM`).
        let (closed_bad, _) = build_nat_add_arena_with_nat_sort("max_u_1_closed", false);
        match OwnedProgram::from_arena(&closed_bad, CheckPolicy::StrictArena, 1) {
            Err(e) => {
                assert_eq!(e.into_kernel_error().code, "UNDECLARED_LEVEL_PARAM");
            }
            Ok(owned) => {
                let view = owned.view(&closed_bad);
                let nat_d = view.get(view.well_known.nat.unwrap().0).unwrap();
                assert!(!is_type0_sort(&view, nat_d.ty));
                let prim = Primitives::new(&view);
                assert!(!prim.nat_canonical);
            }
        }

        for kind in ["max_u_1_poly", "imax_u_1_poly", "sort0", "sort2"] {
            let (arena, add) = build_nat_add_arena_with_nat_sort(kind, false);
            let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1)
                .unwrap_or_else(|e| {
                    panic!("{kind}: from_arena failed: {:?}", e.into_kernel_error())
                });
            let view = owned.view(&arena);
            let nat_d = view.get(view.well_known.nat.unwrap().0).unwrap();
            assert!(
                !is_type0_sort(&view, nat_d.ty),
                "{kind}: is_type0_sort must reject non-Type-0 sort"
            );
            let prim = Primitives::new(&view);
            assert!(
                !prim.nat_canonical,
                "{kind}: non-Type-0 Nat must NOT set nat_canonical"
            );
            assert_eq!(
                prim.nat_op(add.0),
                None,
                "{kind}: non-Type-0 Nat must NOT certify Nat.add"
            );
        }
    }
}
