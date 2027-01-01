use super::state::*;
use crate::nat::{NatOp, StdlibCandidate};
use crate::source::{DeclKind, Name, TAG_APP, TAG_BVAR, TAG_CONST, TAG_LAM, TAG_PI, TAG_PROJ};

impl<'a> Machine<'a> {
    // ========================================================================
    // #342-Hardened Structural + Universal Symbolic Stdlib Primitive Verifier
    // ========================================================================

    #[inline(always)]
    pub(super) fn lookup_stdlib(&mut self, name: Name, cand: StdlibCandidate) -> Option<StdlibOp> {
        if let Some(&(min_l, opt)) = self.s.prims.stdlib_ops.get(&name) {
            if self.limit >= min_l {
                return opt;
            }
        }
        self.resolve_stdlib(name, cand)
    }

    pub(super) fn verify_canonical_decidable(&self) -> Option<(DecidableShape, u32)> {
        let dec = self.prim.decidable;
        if dec == 0 {
            return None;
        }
        let dec_ix = *self.p.by_name.get(dec as usize)?;
        if dec_ix >= self.limit {
            return None;
        }
        let info = self.p.ind(dec)?;
        if info.params != 1 || info.indices != 0 || info.nested != 0 || info.all.as_ref() != [dec] {
            return None;
        }
        // Form 1: Classic 2-ctor `Decidable` (`isFalse`, `isTrue`).
        if info.ctors.len() == 2 {
            let is_f = self.prim.decidable_is_false;
            let is_t = self.prim.decidable_is_true;
            if is_f == 0 || is_t == 0 || is_f == is_t {
                return None;
            }
            if !info.ctors.contains(&is_f) || !info.ctors.contains(&is_t) {
                return None;
            }
            let f_ix = *self.p.by_name.get(is_f as usize)?;
            let t_ix = *self.p.by_name.get(is_t as usize)?;
            if f_ix >= self.limit || t_ix >= self.limit {
                return None;
            }
            let cf = self.p.ctor(is_f)?;
            let ct = self.p.ctor(is_t)?;
            if cf.induct != dec
                || cf.params != 1
                || cf.fields != 1
                || ct.induct != dec
                || ct.params != 1
                || ct.fields != 1
            {
                return None;
            }
            return Some((DecidableShape::TwoCtor, dec_ix.max(f_ix).max(t_ix)));
        }
        // Form 2: Modern Lean 4 1-ctor structure `Decidable.intro (decide : Bool) (reflects)`.
        if info.ctors.len() == 1 && self.has_canonical_bool() {
            let intro = info.ctors[0];
            if intro == 0 || intro > ID_MASK {
                return None;
            }
            let i_ix = *self.p.by_name.get(intro as usize)?;
            if i_ix >= self.limit {
                return None;
            }
            let ci = self.p.ctor(intro)?;
            if ci.induct != dec || ci.params != 1 || ci.fields != 2 {
                return None;
            }
            // Verify field 0 is syntactic `Bool` (after 1 param `p : Prop`).
            let p0 = self.p.expr(self.p.decls[i_ix as usize].ty);
            if p0.tag() != TAG_PI {
                return None;
            }
            let f0 = self.p.expr(p0.b());
            if f0.tag() != TAG_PI {
                return None;
            }
            let f0_dom = self.p.expr(f0.a());
            if f0_dom.tag() != TAG_CONST
                || f0_dom.a() != self.prim.bool_ty
                || !self.p.lists.get(f0_dom.b()).is_empty()
            {
                return None;
            }
            let bool_ix = *self.p.by_name.get(self.prim.bool_ty as usize)?;
            let yes_ix = *self.p.by_name.get(self.prim.yes as usize)?;
            let no_ix = *self.p.by_name.get(self.prim.no as usize)?;
            return Some((
                DecidableShape::Struct(intro),
                dec_ix.max(i_ix).max(bool_ix).max(yes_ix).max(no_ix),
            ));
        }
        None
    }

    /// Structurally verify canonical `List` (`List.nil(p=1, f=0)`, `List.cons(p=1, f=2)` with
    /// exact field order `∀ α, α -> List α -> List α`), plus canonical `List.rec` rules via
    /// universal symbolic probe. Returns `(max_decl_ix)`.
    pub(super) fn verify_canonical_list(&self, probe_scratch: &mut ComputeScratch) -> Option<u32> {
        let list = self.prim.list;
        let nil = self.prim.list_nil;
        let cons = self.prim.list_cons;
        let list_rec = self.prim.list_rec;
        if list == 0
            || nil == 0
            || cons == 0
            || list_rec == 0
            || nil > ID_MASK
            || cons > ID_MASK
            || list_rec > ID_MASK
        {
            return None;
        }
        let list_ix = *self.p.by_name.get(list as usize)?;
        let nil_ix = *self.p.by_name.get(nil as usize)?;
        let cons_ix = *self.p.by_name.get(cons as usize)?;
        let rec_ix = *self.p.by_name.get(list_rec as usize)?;
        if list_ix >= self.limit
            || nil_ix >= self.limit
            || cons_ix >= self.limit
            || rec_ix >= self.limit
        {
            return None;
        }
        let info = self.p.ind(list)?;
        if info.params != 1
            || info.indices != 0
            || info.nested != 0
            || info.all.as_ref() != [list]
            || info.ctors.len() != 2
            || !info.ctors.contains(&nil)
            || !info.ctors.contains(&cons)
        {
            return None;
        }
        let c_nil = self.p.ctor(nil)?;
        let c_cons = self.p.ctor(cons)?;
        if c_nil.induct != list
            || c_nil.params != 1
            || c_nil.fields != 0
            || c_cons.induct != list
            || c_cons.params != 1
            || c_cons.fields != 2
        {
            return None;
        }
        // Verify exact `List.cons : ∀ α, α -> List α -> List α` field types & order (#366).
        let p0 = self.p.expr(self.p.decls[cons_ix as usize].ty);
        if p0.tag() != TAG_PI {
            return None;
        }
        let f0 = self.p.expr(p0.b());
        if f0.tag() != TAG_PI {
            return None;
        }
        let f0_dom = self.p.expr(f0.a());
        if f0_dom.tag() != TAG_BVAR || f0_dom.b() != 0 {
            return None;
        }
        let f1 = self.p.expr(f0.b());
        if f1.tag() != TAG_PI {
            return None;
        }
        let f1_dom = self.p.expr(f1.a());
        if f1_dom.tag() != TAG_APP {
            return None;
        }
        let f1_hd = self.p.expr(f1_dom.a());
        let f1_arg = self.p.expr(f1_dom.b());
        if f1_hd.tag() != TAG_CONST
            || f1_hd.a() != list
            || f1_arg.tag() != TAG_BVAR
            || f1_arg.b() != 1
        {
            return None;
        }
        // Verify `List.rec` header + rules symbolically (`nil -> Z`, `cons H TL -> S H TL (rec TL)`).
        let DeclKind::Rec(ri) = self.p.decls[rec_ix as usize].kind else {
            return None;
        };
        let rec = &self.p.recs[ri as usize];
        if rec.params != 1 || rec.motives != 1 || rec.minors != 2 || rec.indices != 0 {
            return None;
        }
        let mut max_ix = list_ix.max(nil_ix).max(cons_ix).max(rec_ix);
        // Probe `List.rec ALPHA MOT Z S List.nil ≡ Z`.
        {
            let mut m = Machine::new_symbolic_probe(
                self.p,
                self.prim,
                self.naturals,
                self.limit,
                probe_scratch,
                64,
                SymMode::Stdlib,
            );
            let alpha = m.alloc(Cell::Empty)?;
            let mot = m.alloc(Cell::Empty)?;
            let z = m.alloc(Cell::Empty)?;
            let s = m.alloc(Cell::Empty)?;
            m.s.args
                .extend_from_slice(&[DATA0_TAG | nil, s, z, mot, alpha]);
            let _ = m.drive::<true>(Control::Atom(SYM_TAG | list_rec));
            if m.stop_atom != z || !m.s.frames.is_empty() || m.s.args.len() != m.base {
                return None;
            }
            max_ix = max_ix.max(m.max_decl_seen);
        }
        // Probe `List.rec ALPHA MOT Z S (cons H TL) ≡ S H TL (List.rec ALPHA MOT Z S TL)`.
        {
            let mut m = Machine::new_symbolic_probe(
                self.p,
                self.prim,
                self.naturals,
                self.limit,
                probe_scratch,
                128,
                SymMode::Stdlib,
            );
            let alpha = m.alloc(Cell::Empty)?;
            let mot = m.alloc(Cell::Empty)?;
            let z = m.alloc(Cell::Empty)?;
            let s = m.alloc(Cell::Empty)?;
            let h = m.alloc(Cell::Empty)?;
            let tl = m.alloc(Cell::Empty)?;
            let cons_htl = m.alloc(Cell::Data2(cons, h, tl))?;
            m.s.args.extend_from_slice(&[cons_htl, s, z, mot, alpha]);
            let _ = m.drive::<true>(Control::Atom(SYM_TAG | list_rec));
            if m.stop_atom != s || !m.s.frames.is_empty() || m.s.args.len() != 3 {
                return None;
            }
            if m.deref(m.s.args[2]) != h || m.deref(m.s.args[1]) != tl {
                return None;
            }
            let ih_thunk = m.s.args[0];
            // Verify `ih_thunk` calls the exact same `list_rec` with major `tl` and minors `(z, s)`.
            let rec_chk = m.alloc(Cell::Empty)?;
            m.s.args.clear();
            m.s.frames.clear();
            m.base = 0;
            m.update = 0;
            m.stop_atom = 0;
            m.captured_minors = None;
            m.rec_intercept = Some((list_rec, tl, rec_chk));
            let _ = m.drive::<true>(Control::Atom(ih_thunk));
            if m.stop_atom != rec_chk
                || !m.s.frames.is_empty()
                || !m.s.args.is_empty()
                || m.captured_minors.map(|(cz, cs)| (m.deref(cz), m.deref(cs))) != Some((z, s))
            {
                return None;
            }
            max_ix = max_ix.max(m.max_decl_seen);
        }
        Some(max_ix)
    }

    pub(super) fn verify_canonical_option(&self) -> Option<u32> {
        let opt = self.prim.option;
        let none = self.prim.option_none;
        let some = self.prim.option_some;
        if opt == 0 || none == 0 || some == 0 || none > ID_MASK || some > ID_MASK || none == some {
            return None;
        }
        let opt_ix = *self.p.by_name.get(opt as usize)?;
        let none_ix = *self.p.by_name.get(none as usize)?;
        let some_ix = *self.p.by_name.get(some as usize)?;
        if opt_ix >= self.limit || none_ix >= self.limit || some_ix >= self.limit {
            return None;
        }
        let info = self.p.ind(opt)?;
        if info.params != 1
            || info.indices != 0
            || info.nested != 0
            || info.all.as_ref() != [opt]
            || info.ctors.len() != 2
            || !info.ctors.contains(&none)
            || !info.ctors.contains(&some)
        {
            return None;
        }
        let cn = self.p.ctor(none)?;
        let cs = self.p.ctor(some)?;
        if cn.induct != opt
            || cn.params != 1
            || cn.fields != 0
            || cs.induct != opt
            || cs.params != 1
            || cs.fields != 1
        {
            return None;
        }
        Some(opt_ix.max(none_ix).max(some_ix))
    }

    /// Verify canonical 1-constructor `PProd` structure (`PProd.mk`, 2 params, 2 fields,
    /// 0 indices, 0 nested, non-recursive, singleton `all`, both `< self.limit`) before
    /// any `List.*` verifier trusts `is_brec` (`Need::Project(0)` + `Cell::Data2(pprod_mk, ...)`).
    pub(super) fn verify_canonical_pprod(&self) -> Option<u32> {
        let pprod = self.prim.pprod;
        let pprod_mk = self.prim.pprod_mk;
        if pprod == 0 || pprod_mk == 0 || pprod_mk > ID_MASK {
            return None;
        }
        let pprod_ix = *self.p.by_name.get(pprod as usize)?;
        let pprod_mk_ix = *self.p.by_name.get(pprod_mk as usize)?;
        if pprod_ix >= self.limit || pprod_mk_ix >= self.limit {
            return None;
        }
        let info = self.p.ind(pprod)?;
        if info.params != 2
            || info.indices != 0
            || info.nested != 0
            || info.rec
            || info.all.as_ref() != [pprod]
            || info.ctors.as_ref() != [pprod_mk]
        {
            return None;
        }
        let cmk = self.p.ctor(pprod_mk)?;
        if cmk.induct != pprod || cmk.params != 2 || cmk.fields != 2 {
            return None;
        }
        Some(pprod_ix.max(pprod_mk_ix))
    }

    pub(super) fn verify_canonical_nat_rec(
        &self,
        probe_scratch: &mut ComputeScratch,
    ) -> Option<u32> {
        if !self.has_canonical_nat() {
            return None;
        }
        let nat_rec = self.prim.nat_rec;
        if nat_rec == 0 || nat_rec > ID_MASK {
            return None;
        }
        let rec_ix = *self.p.by_name.get(nat_rec as usize)?;
        if rec_ix >= self.limit {
            return None;
        }
        let DeclKind::Rec(ri) = self.p.decls[rec_ix as usize].kind else {
            return None;
        };
        let rec = &self.p.recs[ri as usize];
        if rec.params != 0 || rec.motives != 1 || rec.minors != 2 || rec.indices != 0 {
            return None;
        }
        let nat_ix = *self.p.by_name.get(self.prim.nat as usize)?;
        let zero_ix = *self.p.by_name.get(self.prim.zero as usize)?;
        let succ_ix = *self.p.by_name.get(self.prim.succ as usize)?;
        let mut max_ix = rec_ix.max(nat_ix).max(zero_ix).max(succ_ix);
        // Probe `Nat.rec MOT Z S 0 ≡ Z`.
        {
            let mut m = Machine::new_symbolic_probe(
                self.p,
                self.prim,
                self.naturals,
                self.limit,
                probe_scratch,
                64,
                SymMode::Stdlib,
            );
            let mot = m.alloc(Cell::Empty)?;
            let z = m.alloc(Cell::Empty)?;
            let s = m.alloc(Cell::Empty)?;
            m.s.args.extend_from_slice(&[NUM_TAG, s, z, mot]);
            let _ = m.drive::<true>(Control::Atom(SYM_TAG | nat_rec));
            if m.stop_atom != z || !m.s.frames.is_empty() || m.s.args.len() != m.base {
                return None;
            }
            max_ix = max_ix.max(m.max_decl_seen);
        }
        // Probe `Nat.rec MOT Z S (succ K) ≡ S K (Nat.rec MOT Z S K)`.
        {
            let mut m = Machine::new_symbolic_probe(
                self.p,
                self.prim,
                self.naturals,
                self.limit,
                probe_scratch,
                128,
                SymMode::Stdlib,
            );
            let mot = m.alloc(Cell::Empty)?;
            let z = m.alloc(Cell::Empty)?;
            let s = m.alloc(Cell::Empty)?;
            let k = m.alloc(Cell::Empty)?;
            let succ_k = m.alloc(Cell::Data1(self.prim.succ, k))?;
            m.s.args.extend_from_slice(&[succ_k, s, z, mot]);
            let _ = m.drive::<true>(Control::Atom(SYM_TAG | nat_rec));
            if m.stop_atom != s || !m.s.frames.is_empty() || m.s.args.len() != 2 {
                return None;
            }
            if m.deref(m.s.args[1]) != k {
                return None;
            }
            let ih_thunk = m.s.args[0];
            let rec_chk = m.alloc(Cell::Empty)?;
            m.s.args.clear();
            m.s.frames.clear();
            m.base = 0;
            m.update = 0;
            m.stop_atom = 0;
            m.captured_minors = None;
            m.rec_intercept = Some((nat_rec, k, rec_chk));
            let _ = m.drive::<true>(Control::Atom(ih_thunk));
            if m.stop_atom != rec_chk
                || !m.s.frames.is_empty()
                || !m.s.args.is_empty()
                || m.captured_minors.map(|(cz, cs)| (m.deref(cz), m.deref(cs))) != Some((z, s))
            {
                return None;
            }
            max_ix = max_ix.max(m.max_decl_seen);
        }
        Some(max_ix)
    }

    pub(super) fn verify_ite_or_dite(
        &self,
        name: Name,
        is_dite: bool,
        probe_scratch: &mut ComputeScratch,
    ) -> Option<(StdlibOp, u32)> {
        let (shape, mut max_ix) = self.verify_canonical_decidable()?;
        for is_true_branch in [true, false] {
            let mut m = Machine::new_symbolic_probe(
                self.p,
                self.prim,
                self.naturals,
                self.limit,
                probe_scratch,
                256,
                SymMode::Stdlib,
            );
            let alpha = m.alloc(Cell::Empty)?;
            let cond = m.alloc(Cell::Empty)?;
            let pf = m.alloc(Cell::Empty)?;
            let t_branch = m.alloc(Cell::Empty)?;
            let e_branch = m.alloc(Cell::Empty)?;
            let dec_val = match shape {
                DecidableShape::TwoCtor => {
                    let ctor = if is_true_branch {
                        self.prim.decidable_is_true
                    } else {
                        self.prim.decidable_is_false
                    };
                    m.alloc(Cell::Data1(ctor, pf))?
                }
                DecidableShape::Struct(intro) => {
                    let b_val = if is_true_branch {
                        self.bool_true_t
                    } else {
                        self.bool_false_t
                    };
                    m.alloc(Cell::Data2(intro, b_val, pf))?
                }
            };
            m.s.args
                .extend_from_slice(&[e_branch, t_branch, dec_val, cond, alpha]);
            let _ = m.drive::<true>(Control::Atom(SYM_TAG | name));
            let expected_head = if is_true_branch { t_branch } else { e_branch };
            if m.stop_atom != expected_head || !m.s.frames.is_empty() {
                return None;
            }
            if is_dite {
                if m.s.args.len() != 1 {
                    return None;
                }
                let pf_arg = m.deref(m.s.args[0]);
                if pf_arg != pf {
                    // Lean 4.34 `dite` passes `Decidable.reflects_decide c h` where `reflects_decide`
                    // is a `DeclKind::Thm` whose RHS is literally `λ _ self => self.1` (field 1 = `pf`).
                    let mut proj_pf_ok = false;
                    if matches!(shape, DecidableShape::Struct(_))
                        && (pf_arg & KIND) == 0
                        && pf_arg != 0
                    {
                        if let Cell::Thunk(te, tenv) = m.s.cells[pf_arg as usize] {
                            let app1 = self.p.expr(te);
                            if app1.tag() == TAG_APP {
                                let app0 = self.p.expr(app1.a());
                                if app0.tag() == TAG_APP {
                                    let head = self.p.expr(app0.a());
                                    if head.tag() == TAG_CONST {
                                        if let Some(&tix) = self.p.by_name.get(head.a() as usize) {
                                            if tix < self.limit {
                                                if let DeclKind::Thm(rhs) =
                                                    self.p.decls[tix as usize].kind
                                                {
                                                    let l1 = self.p.expr(rhs);
                                                    let l2 = if l1.tag() == TAG_LAM {
                                                        Some(self.p.expr(l1.b()))
                                                    } else {
                                                        None
                                                    };
                                                    let body = l2
                                                        .filter(|n| n.tag() == TAG_LAM)
                                                        .map(|n| self.p.expr(n.b()));
                                                    if let Some(bn) = body {
                                                        if bn.tag() == TAG_PROJ {
                                                            let (_, pidx) =
                                                                self.p.projs[bn.a() as usize];
                                                            let pinner = self.p.expr(bn.b());
                                                            if pidx == 1
                                                                && pinner.tag() == TAG_BVAR
                                                                && pinner.b() == 0
                                                            {
                                                                let h_node = self.p.expr(app1.b());
                                                                if h_node.tag() == TAG_BVAR {
                                                                    let mut bi = h_node.b();
                                                                    let mut cur = tenv;
                                                                    while bi > 0
                                                                        && cur != 0
                                                                        && (cur & KIND) == 0
                                                                    {
                                                                        if let Cell::Slot(_, prev) =
                                                                            m.s.cells[cur as usize]
                                                                        {
                                                                            cur = prev;
                                                                            bi -= 1;
                                                                        } else {
                                                                            cur = 0;
                                                                            break;
                                                                        }
                                                                    }
                                                                    if bi == 0
                                                                        && cur != 0
                                                                        && (cur & KIND) == 0
                                                                    {
                                                                        if let Cell::Slot(hv, _) =
                                                                            m.s.cells[cur as usize]
                                                                        {
                                                                            if m.deref(hv)
                                                                                == dec_val
                                                                            {
                                                                                max_ix =
                                                                                    max_ix.max(tix);
                                                                                proj_pf_ok = true;
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !proj_pf_ok {
                        m.s.args.clear();
                        m.s.frames.clear();
                        m.base = 0;
                        m.update = 0;
                        m.stop_atom = 0;
                        let _ = m.drive::<true>(Control::Atom(pf_arg));
                        if m.stop_atom != pf || !m.s.frames.is_empty() || !m.s.args.is_empty() {
                            return None;
                        }
                    }
                }
            } else if !m.s.args.is_empty() {
                return None;
            }
            max_ix = max_ix.max(m.max_decl_seen);
        }
        let op = match (is_dite, shape) {
            (false, DecidableShape::TwoCtor) => StdlibOp::IteTwoCtor,
            (false, DecidableShape::Struct(intro)) => StdlibOp::IteStruct(intro),
            (true, DecidableShape::TwoCtor) => StdlibOp::DiteTwoCtor,
            (true, DecidableShape::Struct(intro)) => StdlibOp::DiteStruct(intro),
        };
        Some((op, max_ix))
    }

    /// Helper: run `f α list_arg extra_args...` intercepting `List.rec` on `list_arg`
    /// and verify `f α list_arg extra... ≡ K[List.rec α m z s list_arg] extra...`, where
    /// `K[x] = x.0` (`is_brec_on = true`) or `K[x] = x` (`is_brec_on = false`).
    /// Returns `(is_brec_on, minor_nil, minor_cons)` inside the live probe machine `m`.
    pub(super) fn probe_list_rec_wrapper(
        m: &mut Machine<'_>,
        name: Name,
        alpha: T,
        list_arg: T,
        extra_args: &[T],
    ) -> Option<(bool, T, T)> {
        let rec_out = m.alloc(Cell::Empty)?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.captured_minors = None;
        m.rec_intercept = Some((m.prim.list_rec, list_arg, rec_out));
        for &ex in extra_args.iter().rev() {
            m.s.args.push(ex);
        }
        m.s.args.push(list_arg);
        m.s.args.push(alpha);
        let _ = m.drive::<true>(Control::Atom(SYM_TAG | name));
        let (minor_nil, minor_cons) = m.captured_minors?;
        if m.stop_atom != rec_out {
            return None;
        }
        // Case A: `List.brecOn` style (`frames == [Need::Project(0)]` with `extra_args` below frame).
        if m.s.frames.len() == 1
            && matches!(m.s.frames[0].need, Need::Project(0))
            && m.s.args.len() == m.base
        {
            let below = &m.s.args[m.s.frames[0].base..m.base];
            let args_ok = below.len() == extra_args.len()
                && below
                    .iter()
                    .zip(extra_args.iter().rev())
                    .all(|(&b, &ex)| m.deref(b) == ex);
            if args_ok {
                return Some((true, minor_nil, minor_cons));
            }
        }
        // Case B: direct `List.rec` style (`frames.is_empty()`).
        if m.s.frames.is_empty() {
            let args_ok = m.s.args.len() == extra_args.len()
                && m.s
                    .args
                    .iter()
                    .zip(extra_args.iter().rev())
                    .all(|(&b, &ex)| m.deref(b) == ex);
            if args_ok {
                return Some((false, minor_nil, minor_cons));
            }
        }
        None
    }

    fn probe_matches_opaque(m: &mut Machine<'_>, t: T, expected: T) -> bool {
        let d = m.deref(t);
        if d == expected {
            return true;
        }
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        let _ = m.drive::<true>(Control::Atom(d));
        m.stop_atom == expected && m.s.frames.is_empty() && m.s.args.is_empty()
    }

    fn probe_matches_imm(m: &mut Machine<'_>, t: T, expected: T) -> bool {
        let d = m.deref(t);
        if d == expected {
            return true;
        }
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.drive::<true>(Control::Atom(d))
            .is_some_and(|v| m.deref(v) == expected)
    }

    pub(super) fn verify_list_length(
        &self,
        name: Name,
        probe_scratch: &mut ComputeScratch,
    ) -> Option<(StdlibOp, u32)> {
        if !self.has_canonical_nat() {
            return None;
        }
        let mut max_ix = self.verify_canonical_list(probe_scratch)?;
        let nat_ix = *self.p.by_name.get(self.prim.nat as usize)?;
        let zero_ix = *self.p.by_name.get(self.prim.zero as usize)?;
        let succ_ix = *self.p.by_name.get(self.prim.succ as usize)?;
        max_ix = max_ix.max(nat_ix).max(zero_ix).max(succ_ix);
        // 1. Base case: `f α List.nil ≡ 0`.
        {
            let mut m = Machine::new_symbolic_probe(
                self.p,
                self.prim,
                self.naturals,
                self.limit,
                probe_scratch,
                256,
                SymMode::Stdlib,
            );
            let alpha = m.alloc(Cell::Empty)?;
            m.s.args
                .extend_from_slice(&[DATA0_TAG | self.prim.list_nil, alpha]);
            let res = m.drive::<true>(Control::Atom(SYM_TAG | name))?;
            if m.as_u64(res) != Some(0) {
                return None;
            }
            max_ix = max_ix.max(m.max_decl_seen);
        }
        // 2. Inductive wrapper + universal `minor_nil` and `minor_cons` checks.
        let mut m = Machine::new_symbolic_probe(
            self.p,
            self.prim,
            self.naturals,
            self.limit,
            probe_scratch,
            512,
            SymMode::Stdlib,
        );
        let alpha = m.alloc(Cell::Empty)?;
        let h_out = m.alloc(Cell::Empty)?;
        let tl_out = m.alloc(Cell::Empty)?;
        let cons_htl = m.alloc(Cell::Data2(self.prim.list_cons, h_out, tl_out))?;
        let (is_brec, minor_nil, minor_cons) =
            Self::probe_list_rec_wrapper(&mut m, name, alpha, cons_htl, &[])?;
        if is_brec {
            max_ix = max_ix.max(self.verify_canonical_pprod()?);
        }
        // 2a. Verify `K[minor_nil] ≡ 0` (even under outer `cons_htl`).
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.rec_intercept = None;
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        let base_res = m.drive::<true>(Control::Atom(minor_nil))?;
        if m.as_u64(base_res) != Some(0) {
            return None;
        }
        // 2b. Verify `K[minor_cons H2 TL2 IH_CELL] ≡ IH_VAL + 1` (fresh `H2, TL2`).
        let h2 = m.alloc(Cell::Empty)?;
        let tl2 = m.alloc(Cell::Empty)?;
        let ih_val = m.alloc(Cell::Empty)?;
        let ih_cell = if is_brec {
            let below = m.alloc(Cell::Empty)?;
            m.alloc(Cell::Data2(self.prim.pprod_mk, ih_val, below))?
        } else {
            ih_val
        };
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        m.s.args.extend_from_slice(&[ih_cell, tl2, h2]);
        let _ = m.drive::<true>(Control::Atom(minor_cons));
        if m.stop_atom != ih_val || m.s.args.len() != m.base {
            return None;
        }
        // Accept `IH_VAL + 1` (`Need::Left(Add)` + rhs==1), `1 + IH_VAL` (`Need::Right(Add, 1)`),
        // or `Nat.succ IH_VAL` (`Need::Succ`).
        let step_ok = if m.s.frames.len() == 1 && m.s.frames[0].base == 0 {
            if matches!(m.s.frames[0].need, Need::Succ) {
                m.base == 0
            } else if let Need::Right(NatOp::Add, lhs) = m.s.frames[0].need {
                m.base == 0 && m.as_u64(lhs) == Some(1)
            } else if matches!(m.s.frames[0].need, Need::Left(NatOp::Add)) {
                if m.base == 1 && m.s.args.len() == 1 {
                    let rhs_t = m.s.args[0];
                    m.s.args.clear();
                    m.s.frames.clear();
                    m.base = 0;
                    m.update = 0;
                    m.stop_atom = 0;
                    m.drive::<true>(Control::Atom(rhs_t))
                        .is_some_and(|v| m.as_u64(v) == Some(1))
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };
        if !step_ok {
            return None;
        }
        max_ix = max_ix.max(m.max_decl_seen);
        Some((StdlibOp::ListLength, max_ix))
    }

    pub(super) fn verify_list_get_opt(
        &self,
        name: Name,
        probe_scratch: &mut ComputeScratch,
    ) -> Option<(StdlibOp, u32)> {
        if !self.has_canonical_nat() {
            return None;
        }
        let mut max_ix = self.verify_canonical_list(probe_scratch)?;
        max_ix = max_ix.max(self.verify_canonical_option()?);
        let opt_none_t = DATA0_TAG | self.prim.option_none;
        // 1. Base case: `f α List.nil IDX ≡ Option.none` for any opaque `IDX`.
        {
            let mut m = Machine::new_symbolic_probe(
                self.p,
                self.prim,
                self.naturals,
                self.limit,
                probe_scratch,
                256,
                SymMode::Stdlib,
            );
            let alpha = m.alloc(Cell::Empty)?;
            let idx_op = m.alloc(Cell::Empty)?;
            m.s.args
                .extend_from_slice(&[idx_op, DATA0_TAG | self.prim.list_nil, alpha]);
            let res = m.drive::<true>(Control::Atom(SYM_TAG | name))?;
            if m.deref(res) != opt_none_t {
                return None;
            }
            max_ix = max_ix.max(m.max_decl_seen);
        }
        // 2. Wrapper + `minor_nil` + step `0` + step `succ K`.
        let mut m = Machine::new_symbolic_probe(
            self.p,
            self.prim,
            self.naturals,
            self.limit,
            probe_scratch,
            768,
            SymMode::Stdlib,
        );
        let alpha = m.alloc(Cell::Empty)?;
        let h_out = m.alloc(Cell::Empty)?;
        let tl_out = m.alloc(Cell::Empty)?;
        let idx_out = m.alloc(Cell::Empty)?;
        let cons_htl = m.alloc(Cell::Data2(self.prim.list_cons, h_out, tl_out))?;
        let (is_brec, minor_nil, minor_cons) =
            Self::probe_list_rec_wrapper(&mut m, name, alpha, cons_htl, &[idx_out])?;
        if is_brec {
            max_ix = max_ix.max(self.verify_canonical_pprod()?);
        }
        // 2a. `K[minor_nil] IDX2 ≡ Option.none`.
        let idx2 = m.alloc(Cell::Empty)?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.rec_intercept = None;
        m.s.args.push(idx2);
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        let r_nil = m.drive::<true>(Control::Atom(minor_nil))?;
        if m.deref(r_nil) != opt_none_t {
            return None;
        }
        // 2b. `K[minor_cons H2 TL2 IH_CELL] 0 ≡ Option.some H2`.
        let h2 = m.alloc(Cell::Empty)?;
        let tl2 = m.alloc(Cell::Empty)?;
        let ih_val = m.alloc(Cell::Empty)?;
        let ih_cell = if is_brec {
            let below = m.alloc(Cell::Empty)?;
            m.alloc(Cell::Data2(self.prim.pprod_mk, ih_val, below))?
        } else {
            ih_val
        };
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.s.args.push(NUM_TAG);
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        m.s.args.extend_from_slice(&[ih_cell, tl2, h2]);
        let r_zero = m.drive::<true>(Control::Atom(minor_cons))?;
        let r_zero_d = m.deref(r_zero);
        if (r_zero_d & KIND) != 0 || r_zero_d == 0 {
            return None;
        }
        let Cell::Data1(c_some, inner_hd) = m.s.cells[r_zero_d as usize] else {
            return None;
        };
        if c_some != self.prim.option_some || m.deref(inner_hd) != h2 {
            return None;
        }
        // 2c. `K[minor_cons H2 TL2 IH_CELL] (succ K_OP) ≡ IH_VAL K_OP`.
        let k_op = m.alloc(Cell::Empty)?;
        let succ_k = m.alloc(Cell::Data1(self.prim.succ, k_op))?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.s.args.push(succ_k);
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        m.s.args.extend_from_slice(&[ih_cell, tl2, h2]);
        let _ = m.drive::<true>(Control::Atom(minor_cons));
        if m.stop_atom != ih_val
            || !m.s.frames.is_empty()
            || m.s.args.len() != 1
            || m.deref(m.s.args[0]) != k_op
        {
            return None;
        }
        max_ix = max_ix.max(m.max_decl_seen);
        Some((StdlibOp::ListGetOpt, max_ix))
    }

    pub(super) fn verify_list_get(
        &self,
        name: Name,
        probe_scratch: &mut ComputeScratch,
    ) -> Option<(StdlibOp, u32)> {
        if !self.has_canonical_nat() {
            return None;
        }
        let mut max_ix = self.verify_canonical_list(probe_scratch)?;
        max_ix = max_ix.max(Self::check_canonical_fin_in_scope(
            self.p, self.prim, self.limit,
        )?);
        let mut m = Machine::new_symbolic_probe(
            self.p,
            self.prim,
            self.naturals,
            self.limit,
            probe_scratch,
            768,
            SymMode::Stdlib,
        );
        let alpha = m.alloc(Cell::Empty)?;
        let h_out = m.alloc(Cell::Empty)?;
        let tl_out = m.alloc(Cell::Empty)?;
        let fin_out = m.alloc(Cell::Empty)?;
        let cons_htl = m.alloc(Cell::Data2(self.prim.list_cons, h_out, tl_out))?;
        let (is_brec, _minor_nil, minor_cons) =
            Self::probe_list_rec_wrapper(&mut m, name, alpha, cons_htl, &[fin_out])?;
        if is_brec {
            max_ix = max_ix.max(self.verify_canonical_pprod()?);
        }
        let h2 = m.alloc(Cell::Empty)?;
        let tl2 = m.alloc(Cell::Empty)?;
        let ih_val = m.alloc(Cell::Empty)?;
        let ih_cell = if is_brec {
            let below = m.alloc(Cell::Empty)?;
            m.alloc(Cell::Data2(self.prim.pprod_mk, ih_val, below))?
        } else {
            ih_val
        };
        // Step 0: `K[minor_cons H2 TL2 IH_CELL] (Fin.mk 0 PF) ≡ H2`.
        let pf0 = m.alloc(Cell::Empty)?;
        let fin0 = m.alloc(Cell::Data2(self.prim.fin_mk, NUM_TAG, pf0))?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.rec_intercept = None;
        m.s.args.push(fin0);
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        m.s.args.extend_from_slice(&[ih_cell, tl2, h2]);
        let _ = m.drive::<true>(Control::Atom(minor_cons));
        if m.stop_atom != h2 || !m.s.frames.is_empty() || !m.s.args.is_empty() {
            return None;
        }
        // Step succ: `K[minor_cons H2 TL2 IH_CELL] (Fin.mk (succ K_OP) PF) ≡ IH_VAL (Fin.mk K_OP _)`.
        let k_op = m.alloc(Cell::Empty)?;
        let succ_k = m.alloc(Cell::Data1(self.prim.succ, k_op))?;
        let pf1 = m.alloc(Cell::Empty)?;
        let fin_succ = m.alloc(Cell::Data2(self.prim.fin_mk, succ_k, pf1))?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.s.args.push(fin_succ);
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        m.s.args.extend_from_slice(&[ih_cell, tl2, h2]);
        let _ = m.drive::<true>(Control::Atom(minor_cons));
        if m.stop_atom != ih_val || !m.s.frames.is_empty() || m.s.args.len() != 1 {
            return None;
        }
        let rec_arg = m.s.args[0];
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        let rec_fin = m.drive::<true>(Control::Atom(rec_arg))?;
        let rec_fin_d = m.deref(rec_fin);
        if (rec_fin_d & KIND) != 0 || rec_fin_d == 0 {
            return None;
        }
        let Cell::Data2(c_fin, inner_k, _) = m.s.cells[rec_fin_d as usize] else {
            return None;
        };
        if c_fin != self.prim.fin_mk || m.deref(inner_k) != k_op {
            return None;
        }
        max_ix = max_ix.max(m.max_decl_seen);
        Some((StdlibOp::ListGet, max_ix))
    }

    pub(super) fn verify_list_get_bang(
        &self,
        name: Name,
        probe_scratch: &mut ComputeScratch,
    ) -> Option<(StdlibOp, u32)> {
        if !self.has_canonical_nat() {
            return None;
        }
        let mut max_ix = self.verify_canonical_list(probe_scratch)?;
        let mut m = Machine::new_symbolic_probe(
            self.p,
            self.prim,
            self.naturals,
            self.limit,
            probe_scratch,
            768,
            SymMode::Stdlib,
        );
        let alpha = m.alloc(Cell::Empty)?;
        let inst = m.alloc(Cell::Empty)?;
        let h_out = m.alloc(Cell::Empty)?;
        let tl_out = m.alloc(Cell::Empty)?;
        let idx_out = m.alloc(Cell::Empty)?;
        let cons_htl = m.alloc(Cell::Data2(self.prim.list_cons, h_out, tl_out))?;
        let rec_out = m.alloc(Cell::Empty)?;
        m.rec_intercept = Some((m.prim.list_rec, cons_htl, rec_out));
        m.s.args
            .extend_from_slice(&[idx_out, cons_htl, inst, alpha]);
        let _ = m.drive::<true>(Control::Atom(SYM_TAG | name));
        let (_minor_nil, minor_cons) = m.captured_minors?;
        if m.stop_atom != rec_out {
            return None;
        }
        let is_brec = if m.s.frames.len() == 1
            && matches!(m.s.frames[0].need, Need::Project(0))
            && m.s.args.len() == m.base
        {
            let below = &m.s.args[m.s.frames[0].base..m.base];
            if below.len() == 1 && m.deref(below[0]) == idx_out {
                true
            } else {
                return None;
            }
        } else if m.s.frames.is_empty() && m.s.args.len() == 1 && m.deref(m.s.args[0]) == idx_out {
            false
        } else {
            return None;
        };
        if is_brec {
            max_ix = max_ix.max(self.verify_canonical_pprod()?);
        }
        let h2 = m.alloc(Cell::Empty)?;
        let tl2 = m.alloc(Cell::Empty)?;
        let ih_val = m.alloc(Cell::Empty)?;
        let ih_cell = if is_brec {
            let below = m.alloc(Cell::Empty)?;
            m.alloc(Cell::Data2(self.prim.pprod_mk, ih_val, below))?
        } else {
            ih_val
        };
        // Step 0: `K[minor_cons H2 TL2 IH_CELL] 0 ≡ H2`.
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.rec_intercept = None;
        m.s.args.push(NUM_TAG);
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        m.s.args.extend_from_slice(&[ih_cell, tl2, h2]);
        let _ = m.drive::<true>(Control::Atom(minor_cons));
        if m.stop_atom != h2 || !m.s.frames.is_empty() || !m.s.args.is_empty() {
            return None;
        }
        // Step succ: `K[minor_cons H2 TL2 IH_CELL] (succ K_OP) ≡ IH_VAL K_OP`.
        let k_op = m.alloc(Cell::Empty)?;
        let succ_k = m.alloc(Cell::Data1(self.prim.succ, k_op))?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.s.args.push(succ_k);
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        m.s.args.extend_from_slice(&[ih_cell, tl2, h2]);
        let _ = m.drive::<true>(Control::Atom(minor_cons));
        if m.stop_atom != ih_val
            || !m.s.frames.is_empty()
            || m.s.args.len() != 1
            || m.deref(m.s.args[0]) != k_op
        {
            return None;
        }
        max_ix = max_ix.max(m.max_decl_seen);
        Some((StdlibOp::ListGetBang, max_ix))
    }

    pub(super) fn verify_list_get_last(
        &self,
        name: Name,
        probe_scratch: &mut ComputeScratch,
    ) -> Option<(StdlibOp, u32)> {
        let mut max_ix = self.verify_canonical_list(probe_scratch)?;
        let mut m = Machine::new_symbolic_probe(
            self.p,
            self.prim,
            self.naturals,
            self.limit,
            probe_scratch,
            768,
            SymMode::Stdlib,
        );
        let alpha = m.alloc(Cell::Empty)?;
        let h_out = m.alloc(Cell::Empty)?;
        let tl_out = m.alloc(Cell::Empty)?;
        let pf_out = m.alloc(Cell::Empty)?;
        let cons_htl = m.alloc(Cell::Data2(self.prim.list_cons, h_out, tl_out))?;
        let (is_brec, _minor_nil, minor_cons) =
            Self::probe_list_rec_wrapper(&mut m, name, alpha, cons_htl, &[pf_out])?;
        if is_brec {
            max_ix = max_ix.max(self.verify_canonical_pprod()?);
        }
        let ih_val = m.alloc(Cell::Empty)?;
        let ih_cell = if is_brec {
            let below = m.alloc(Cell::Empty)?;
            m.alloc(Cell::Data2(self.prim.pprod_mk, ih_val, below))?
        } else {
            ih_val
        };
        // Step 1: `K[minor_cons H2 nil IH_CELL] PF ≡ H2`.
        let h2 = m.alloc(Cell::Empty)?;
        let pf1 = m.alloc(Cell::Empty)?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.rec_intercept = None;
        m.s.args.push(pf1);
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        m.s.args
            .extend_from_slice(&[ih_cell, DATA0_TAG | self.prim.list_nil, h2]);
        let _ = m.drive::<true>(Control::Atom(minor_cons));
        if m.stop_atom != h2 || !m.s.frames.is_empty() || !m.s.args.is_empty() {
            return None;
        }
        // Step 2: `K[minor_cons H2 (cons H3 TL3) IH_CELL] PF ≡ IH_VAL _`.
        let h3 = m.alloc(Cell::Empty)?;
        let tl3 = m.alloc(Cell::Empty)?;
        let cons_tl = m.alloc(Cell::Data2(self.prim.list_cons, h3, tl3))?;
        let pf2 = m.alloc(Cell::Empty)?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.s.args.push(pf2);
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        m.s.args.extend_from_slice(&[ih_cell, cons_tl, h2]);
        let _ = m.drive::<true>(Control::Atom(minor_cons));
        if m.stop_atom != ih_val || !m.s.frames.is_empty() || m.s.args.len() != 1 {
            return None;
        }
        max_ix = max_ix.max(m.max_decl_seen);
        Some((StdlibOp::ListGetLast, max_ix))
    }

    pub(super) fn verify_list_concat(
        &self,
        name: Name,
        probe_scratch: &mut ComputeScratch,
    ) -> Option<(StdlibOp, u32)> {
        let mut max_ix = self.verify_canonical_list(probe_scratch)?;
        let nil_t = DATA0_TAG | self.prim.list_nil;
        let cons_n = self.prim.list_cons;
        // 1. Base case: `List.concat α List.nil A ≡ List.cons A List.nil`.
        {
            let mut m = Machine::new_symbolic_probe(
                self.p,
                self.prim,
                self.naturals,
                self.limit,
                probe_scratch,
                256,
                SymMode::Stdlib,
            );
            let alpha = m.alloc(Cell::Empty)?;
            let a_op = m.alloc(Cell::Empty)?;
            m.s.args.extend_from_slice(&[a_op, nil_t, alpha]);
            let res = m.drive::<true>(Control::Atom(SYM_TAG | name))?;
            let res_d = m.deref(res);
            if (res_d & KIND) != 0 || res_d == 0 {
                return None;
            }
            let Cell::Data2(c, hd, tl) = m.s.cells[res_d as usize] else {
                return None;
            };
            if c != cons_n
                || !Self::probe_matches_opaque(&mut m, hd, a_op)
                || !Self::probe_matches_imm(&mut m, tl, nil_t)
            {
                return None;
            }
            max_ix = max_ix.max(m.max_decl_seen);
        }
        // 2. Universal symbolic induction wrapper + `minor_nil` + `minor_cons`.
        let mut m = Machine::new_symbolic_probe(
            self.p,
            self.prim,
            self.naturals,
            self.limit,
            probe_scratch,
            1024,
            SymMode::Stdlib,
        );
        let alpha = m.alloc(Cell::Empty)?;
        let xs_op = m.alloc(Cell::Empty)?;
        let a_out = m.alloc(Cell::Empty)?;
        let (is_brec, minor_nil, minor_cons) =
            Self::probe_list_rec_wrapper(&mut m, name, alpha, xs_op, &[a_out])?;
        if is_brec {
            max_ix = max_ix.max(self.verify_canonical_pprod()?);
        }
        // 2a. `K[minor_nil] A2 ≡ List.cons A2 List.nil`.
        let a2 = m.alloc(Cell::Empty)?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.rec_intercept = None;
        m.s.args.push(a2);
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        let r_nil = m.drive::<true>(Control::Atom(minor_nil))?;
        let r_nil_d = m.deref(r_nil);
        if (r_nil_d & KIND) != 0 || r_nil_d == 0 {
            return None;
        }
        let Cell::Data2(c_nil, nil_hd, nil_tl) = m.s.cells[r_nil_d as usize] else {
            return None;
        };
        if c_nil != cons_n
            || !Self::probe_matches_opaque(&mut m, nil_hd, a2)
            || !Self::probe_matches_imm(&mut m, nil_tl, nil_t)
        {
            return None;
        }
        // 2b. `K[minor_cons H2 TL2 IH_CELL] A3 ≡ List.cons H2 (IH_VAL A3)`.
        let h2 = m.alloc(Cell::Empty)?;
        let tl2 = m.alloc(Cell::Empty)?;
        let ih_val = m.alloc(Cell::Empty)?;
        let ih_cell = if is_brec {
            let below = m.alloc(Cell::Empty)?;
            m.alloc(Cell::Data2(self.prim.pprod_mk, ih_val, below))?
        } else {
            ih_val
        };
        let a3 = m.alloc(Cell::Empty)?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.s.args.push(a3);
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        m.s.args.extend_from_slice(&[ih_cell, tl2, h2]);
        let r_cons = m.drive::<true>(Control::Atom(minor_cons))?;
        let r_cons_d = m.deref(r_cons);
        if (r_cons_d & KIND) != 0 || r_cons_d == 0 {
            return None;
        }
        let Cell::Data2(c_cons, cons_hd, cons_tl) = m.s.cells[r_cons_d as usize] else {
            return None;
        };
        if c_cons != cons_n || !Self::probe_matches_opaque(&mut m, cons_hd, h2) {
            return None;
        }
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        let _ = m.drive::<true>(Control::Atom(cons_tl));
        if m.stop_atom != ih_val || !m.s.frames.is_empty() || m.s.args.len() != 1 {
            return None;
        }
        let ih_arg = m.s.args[0];
        if !Self::probe_matches_opaque(&mut m, ih_arg, a3) {
            return None;
        }
        max_ix = max_ix.max(m.max_decl_seen);
        Some((StdlibOp::ListConcat, max_ix))
    }

    pub(super) fn verify_list_set(
        &self,
        name: Name,
        probe_scratch: &mut ComputeScratch,
    ) -> Option<(StdlibOp, u32)> {
        if !self.has_canonical_nat() {
            return None;
        }
        let mut max_ix = self.verify_canonical_list(probe_scratch)?;
        let nat_ix = *self.p.by_name.get(self.prim.nat as usize)?;
        let zero_ix = *self.p.by_name.get(self.prim.zero as usize)?;
        let succ_ix = *self.p.by_name.get(self.prim.succ as usize)?;
        max_ix = max_ix.max(nat_ix).max(zero_ix).max(succ_ix);
        let nil_t = DATA0_TAG | self.prim.list_nil;
        let cons_n = self.prim.list_cons;
        // 1. Base case: `List.set α List.nil IDX V ≡ List.nil` for any opaque `IDX, V`.
        {
            let mut m = Machine::new_symbolic_probe(
                self.p,
                self.prim,
                self.naturals,
                self.limit,
                probe_scratch,
                256,
                SymMode::Stdlib,
            );
            let alpha = m.alloc(Cell::Empty)?;
            let idx_op = m.alloc(Cell::Empty)?;
            let v_op = m.alloc(Cell::Empty)?;
            m.s.args.extend_from_slice(&[v_op, idx_op, nil_t, alpha]);
            let res = m.drive::<true>(Control::Atom(SYM_TAG | name))?;
            if m.deref(res) != nil_t {
                return None;
            }
            max_ix = max_ix.max(m.max_decl_seen);
        }
        // 2. Universal symbolic induction wrapper + `minor_nil` + step `0` + step `succ K`.
        let mut m = Machine::new_symbolic_probe(
            self.p,
            self.prim,
            self.naturals,
            self.limit,
            probe_scratch,
            1024,
            SymMode::Stdlib,
        );
        let alpha = m.alloc(Cell::Empty)?;
        let xs_op = m.alloc(Cell::Empty)?;
        let idx_out = m.alloc(Cell::Empty)?;
        let v_out = m.alloc(Cell::Empty)?;
        let (is_brec, minor_nil, minor_cons) =
            Self::probe_list_rec_wrapper(&mut m, name, alpha, xs_op, &[idx_out, v_out])?;
        if is_brec {
            max_ix = max_ix.max(self.verify_canonical_pprod()?);
        }
        // 2a. `K[minor_nil] IDX2 V2 ≡ List.nil`.
        let idx2 = m.alloc(Cell::Empty)?;
        let v2 = m.alloc(Cell::Empty)?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.rec_intercept = None;
        m.s.args.extend_from_slice(&[v2, idx2]);
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        let r_nil = m.drive::<true>(Control::Atom(minor_nil))?;
        if m.deref(r_nil) != nil_t {
            return None;
        }
        // 2b. `K[minor_cons H2 TL2 IH_CELL] 0 V3 ≡ List.cons V3 TL2`.
        let h2 = m.alloc(Cell::Empty)?;
        let tl2 = m.alloc(Cell::Empty)?;
        let ih_val = m.alloc(Cell::Empty)?;
        let ih_cell = if is_brec {
            let below = m.alloc(Cell::Empty)?;
            m.alloc(Cell::Data2(self.prim.pprod_mk, ih_val, below))?
        } else {
            ih_val
        };
        let v3 = m.alloc(Cell::Empty)?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.s.args.extend_from_slice(&[v3, NUM_TAG]);
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        m.s.args.extend_from_slice(&[ih_cell, tl2, h2]);
        let r_zero = m.drive::<true>(Control::Atom(minor_cons))?;
        let r_zero_d = m.deref(r_zero);
        if (r_zero_d & KIND) != 0 || r_zero_d == 0 {
            return None;
        }
        let Cell::Data2(c_zero, z_hd, z_tl) = m.s.cells[r_zero_d as usize] else {
            return None;
        };
        if c_zero != cons_n
            || !Self::probe_matches_opaque(&mut m, z_hd, v3)
            || !Self::probe_matches_opaque(&mut m, z_tl, tl2)
        {
            return None;
        }
        // 2c. `K[minor_cons H2 TL2 IH_CELL] (succ K_OP) V4 ≡ List.cons H2 (IH_VAL K_OP V4)`.
        let k_op = m.alloc(Cell::Empty)?;
        let succ_k = m.alloc(Cell::Data1(self.prim.succ, k_op))?;
        let v4 = m.alloc(Cell::Empty)?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.s.args.extend_from_slice(&[v4, succ_k]);
        if is_brec {
            m.push_frame(Need::Project(0));
        }
        m.s.args.extend_from_slice(&[ih_cell, tl2, h2]);
        let r_succ = m.drive::<true>(Control::Atom(minor_cons))?;
        let r_succ_d = m.deref(r_succ);
        if (r_succ_d & KIND) != 0 || r_succ_d == 0 {
            return None;
        }
        let Cell::Data2(c_succ, s_hd, s_tl) = m.s.cells[r_succ_d as usize] else {
            return None;
        };
        if c_succ != cons_n || !Self::probe_matches_opaque(&mut m, s_hd, h2) {
            return None;
        }
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        let _ = m.drive::<true>(Control::Atom(s_tl));
        if m.stop_atom != ih_val || !m.s.frames.is_empty() || m.s.args.len() != 2 {
            return None;
        }
        let ih_arg_k = m.s.args[1];
        let ih_arg_v = m.s.args[0];
        if !Self::probe_matches_opaque(&mut m, ih_arg_k, k_op)
            || !Self::probe_matches_opaque(&mut m, ih_arg_v, v4)
        {
            return None;
        }
        max_ix = max_ix.max(m.max_decl_seen);
        Some((StdlibOp::ListSet, max_ix))
    }

    pub(super) fn verify_nat_log2(
        &self,
        name: Name,
        probe_scratch: &mut ComputeScratch,
    ) -> Option<(StdlibOp, u32)> {
        if !self.has_canonical_nat() || !self.has_canonical_bool() {
            return None;
        }
        let mut max_ix = self.verify_canonical_nat_rec(probe_scratch)?;
        let bool_ix = *self.p.by_name.get(self.prim.bool_ty as usize)?;
        max_ix = max_ix.max(bool_ix);
        let mut m = Machine::new_symbolic_probe(
            self.p,
            self.prim,
            self.naturals,
            self.limit,
            probe_scratch,
            512,
            SymMode::Stdlib,
        );
        // 1. Outer wrapper: `Nat.log2 N ≡ (Nat.rec m z s N) N`.
        let n_op = m.alloc(Cell::Empty)?;
        let rec_out = m.alloc(Cell::Empty)?;
        m.rec_intercept = Some((self.prim.nat_rec, n_op, rec_out));
        m.s.args.push(n_op);
        let _ = m.drive::<true>(Control::Atom(SYM_TAG | name));
        let (minor_zero, minor_succ) = m.captured_minors?;
        if m.stop_atom != rec_out
            || !m.s.frames.is_empty()
            || m.s.args.len() != 1
            || m.deref(m.s.args[0]) != n_op
        {
            return None;
        }
        // 2. Base case: `minor_zero N2 ≡ 0` for any opaque `N2`.
        let n2 = m.alloc(Cell::Empty)?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.rec_intercept = None;
        m.s.args.push(n2);
        let r_zero = m.drive::<true>(Control::Atom(minor_zero))?;
        if m.as_u64(r_zero) != Some(0) {
            return None;
        }
        // 3a. Step case (`Nat.ble 2 N2 == false`): `minor_succ K IH N2 ≡ 0`.
        let k_op = m.alloc(Cell::Empty)?;
        let ih_fn = m.alloc(Cell::Empty)?;
        let n_false = m.alloc(Cell::Empty)?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.sym_ble_two = Some((n_false, self.bool_false_t, false));
        m.sym_div_two = None;
        m.s.args.extend_from_slice(&[n_false, ih_fn, k_op]);
        let r_lt2 = m.drive::<true>(Control::Atom(minor_succ))?;
        if m.as_u64(r_lt2) != Some(0) || !m.sym_ble_two.is_some_and(|(_, _, fired)| fired) {
            return None;
        }
        // 3b. Step case (`Nat.ble 2 N2 == true`): `minor_succ K IH N2 ≡ succ (IH (Nat.div N2 2))`.
        let k_op2 = m.alloc(Cell::Empty)?;
        let ih_fn2 = m.alloc(Cell::Empty)?;
        let n_true = m.alloc(Cell::Empty)?;
        let div2_out = m.alloc(Cell::Empty)?;
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        m.sym_ble_two = Some((n_true, self.bool_true_t, false));
        m.sym_div_two = Some((n_true, div2_out, false));
        m.s.args.extend_from_slice(&[n_true, ih_fn2, k_op2]);
        let _ = m.drive::<true>(Control::Atom(minor_succ));
        if m.stop_atom != ih_fn2
            || !m.sym_ble_two.is_some_and(|(_, _, fired)| fired)
            || m.s.frames.len() != 1
            || m.s.frames[0].base != 0
            || m.s.args.len() != m.base + 1
        {
            return None;
        }
        let frame_ok = if matches!(m.s.frames[0].need, Need::Succ) {
            m.base == 0
        } else if let Need::Right(NatOp::Add, lhs) = m.s.frames[0].need {
            m.base == 0 && m.as_u64(lhs) == Some(1)
        } else if matches!(m.s.frames[0].need, Need::Left(NatOp::Add)) {
            m.base == 1
                && m.s
                    .args
                    .first()
                    .copied()
                    .is_some_and(|rhs| m.as_u64(rhs) == Some(1))
        } else {
            false
        };
        if !frame_ok {
            return None;
        }
        let ih_arg = m.s.args[m.base];
        m.s.args.clear();
        m.s.frames.clear();
        m.base = 0;
        m.update = 0;
        m.stop_atom = 0;
        let _ = m.drive::<true>(Control::Atom(ih_arg));
        if !m.s.frames.is_empty()
            || !m.s.args.is_empty()
            || m.stop_atom != div2_out
            || !m.sym_div_two.is_some_and(|(_, _, fired)| fired)
        {
            return None;
        }
        max_ix = max_ix.max(m.max_decl_seen);
        Some((StdlibOp::NatLog2, max_ix))
    }

    #[cold]
    pub(super) fn resolve_stdlib(&mut self, name: Name, cand: StdlibCandidate) -> Option<StdlibOp> {
        let &name_ix = self.p.by_name.get(name as usize)?;
        if name_ix >= self.limit {
            return None;
        }
        if !matches!(self.p.decls[name_ix as usize].kind, DeclKind::Def { .. }) {
            return None;
        }
        let mut probe_scratch = self
            .s
            .probe_scratch
            .take()
            .unwrap_or_else(|| Box::new(ComputeScratch::new_symbolic()));
        let verified = match cand {
            StdlibCandidate::Ite => self.verify_ite_or_dite(name, false, &mut probe_scratch),
            StdlibCandidate::Dite => self.verify_ite_or_dite(name, true, &mut probe_scratch),
            StdlibCandidate::ListLength => self.verify_list_length(name, &mut probe_scratch),
            StdlibCandidate::ListGetOpt => self.verify_list_get_opt(name, &mut probe_scratch),
            StdlibCandidate::ListGet => self.verify_list_get(name, &mut probe_scratch),
            StdlibCandidate::ListGetBang => self.verify_list_get_bang(name, &mut probe_scratch),
            StdlibCandidate::ListGetLast => self.verify_list_get_last(name, &mut probe_scratch),
            StdlibCandidate::ListConcat => self.verify_list_concat(name, &mut probe_scratch),
            StdlibCandidate::ListSet => self.verify_list_set(name, &mut probe_scratch),
            StdlibCandidate::NatLog2 => self.verify_nat_log2(name, &mut probe_scratch),
        };
        self.s.probe_scratch = Some(probe_scratch);
        match verified {
            Some((op, max_ix)) => {
                let min_l = max_ix.max(name_ix).saturating_add(1);
                if self.s.prims.stdlib_ops.len() < 32 {
                    self.s.prims.stdlib_ops.insert(name, (min_l, Some(op)));
                }
                Some(op)
            }
            None => {
                let min_l = name_ix.saturating_add(1);
                if self.s.prims.stdlib_ops.len() < 32 {
                    self.s.prims.stdlib_ops.insert(name, (min_l, None));
                }
                None
            }
        }
    }

    #[inline(never)]
    pub(super) fn dispatch_stdlib_op(
        &mut self,
        op: StdlibOp,
        arity: usize,
    ) -> Option<Option<Control>> {
        match op {
            StdlibOp::IteTwoCtor => {
                if arity < 5 {
                    return Some(None);
                }
                let _alpha = self.s.args.pop()?;
                let _c = self.s.args.pop()?;
                let raw_h = self.s.args.pop()?;
                let h = self.deref(raw_h);
                let t = self.s.args.pop()?;
                let e = self.s.args.pop()?;
                if (h & KIND) == 0 && h != 0 {
                    if let Cell::Data1(c, _) = self.s.cells[h as usize] {
                        if c == self.prim.decidable_is_true {
                            return Some(Some(Control::Atom(t)));
                        }
                        if c == self.prim.decidable_is_false {
                            return Some(Some(Control::Atom(e)));
                        }
                    }
                }
                self.s.args.push(e);
                self.s.args.push(t);
                self.push_frame(Need::StdlibIteTwoCtor);
                Some(Some(Control::Atom(h)))
            }
            StdlibOp::IteStruct(intro) => {
                if arity < 5 {
                    return Some(None);
                }
                let _alpha = self.s.args.pop()?;
                let _c = self.s.args.pop()?;
                let raw_h = self.s.args.pop()?;
                let h = self.deref(raw_h);
                let t = self.s.args.pop()?;
                let e = self.s.args.pop()?;
                if (h & KIND) == 0 && h != 0 {
                    if let Cell::Data2(c, b, _) = self.s.cells[h as usize] {
                        if c == intro {
                            let bd = self.deref(b);
                            if bd == self.bool_true_t && bd != 0 {
                                return Some(Some(Control::Atom(t)));
                            }
                            if bd == self.bool_false_t && bd != 0 {
                                return Some(Some(Control::Atom(e)));
                            }
                            self.s.args.push(e);
                            self.s.args.push(t);
                            self.push_frame(Need::StdlibIteBool);
                            return Some(Some(Control::Atom(bd)));
                        }
                    }
                }
                self.s.args.push(e);
                self.s.args.push(t);
                self.push_frame(Need::StdlibIteStruct(intro));
                Some(Some(Control::Atom(h)))
            }
            StdlibOp::DiteTwoCtor => {
                if arity < 5 {
                    return Some(None);
                }
                let _alpha = self.s.args.pop()?;
                let _c = self.s.args.pop()?;
                let raw_h = self.s.args.pop()?;
                let h = self.deref(raw_h);
                let t = self.s.args.pop()?;
                let e = self.s.args.pop()?;
                if (h & KIND) == 0 && h != 0 {
                    if let Cell::Data1(c, pf) = self.s.cells[h as usize] {
                        if c == self.prim.decidable_is_true {
                            self.s.args.push(pf);
                            return Some(Some(Control::Atom(t)));
                        }
                        if c == self.prim.decidable_is_false {
                            self.s.args.push(pf);
                            return Some(Some(Control::Atom(e)));
                        }
                    }
                }
                self.s.args.push(e);
                self.s.args.push(t);
                self.push_frame(Need::StdlibDiteTwoCtor);
                Some(Some(Control::Atom(h)))
            }
            StdlibOp::DiteStruct(intro) => {
                if arity < 5 {
                    return Some(None);
                }
                let _alpha = self.s.args.pop()?;
                let _c = self.s.args.pop()?;
                let raw_h = self.s.args.pop()?;
                let h = self.deref(raw_h);
                let t = self.s.args.pop()?;
                let e = self.s.args.pop()?;
                if (h & KIND) == 0 && h != 0 {
                    if let Cell::Data2(c, b, pf) = self.s.cells[h as usize] {
                        if c == intro {
                            let bd = self.deref(b);
                            if bd == self.bool_true_t && bd != 0 {
                                self.s.args.push(pf);
                                return Some(Some(Control::Atom(t)));
                            }
                            if bd == self.bool_false_t && bd != 0 {
                                self.s.args.push(pf);
                                return Some(Some(Control::Atom(e)));
                            }
                            self.s.args.push(e);
                            self.s.args.push(t);
                            self.s.args.push(pf);
                            self.push_frame(Need::StdlibDiteBool);
                            return Some(Some(Control::Atom(bd)));
                        }
                    }
                }
                self.s.args.push(e);
                self.s.args.push(t);
                self.push_frame(Need::StdlibDiteStruct(intro));
                Some(Some(Control::Atom(h)))
            }
            StdlibOp::ListLength => {
                if arity < 2 {
                    return Some(None);
                }
                let _alpha = self.s.args.pop()?;
                let l = self.s.args.pop()?;
                Some(Some(self.step_list_length(l, 0)?))
            }
            StdlibOp::ListGetOpt => {
                if arity < 3 {
                    return Some(None);
                }
                let _alpha = self.s.args.pop()?;
                let l = self.s.args.pop()?;
                let raw_i = self.s.args.pop()?;
                let i = self.deref(raw_i);
                if let Some(idx64) = self.as_u64(i) {
                    let idx = u32::try_from(idx64).ok()?;
                    return Some(Some(self.step_list_get_opt(l, idx)?));
                }
                self.s.args.push(l);
                self.push_frame(Need::StdlibListGetOptIdx);
                Some(Some(Control::Atom(i)))
            }
            StdlibOp::ListGet => {
                if arity < 3 {
                    return Some(None);
                }
                let _alpha = self.s.args.pop()?;
                let l = self.s.args.pop()?;
                let raw_fin = self.s.args.pop()?;
                let fin_arg = self.deref(raw_fin);
                if (fin_arg & KIND) == 0 && fin_arg != 0 {
                    if let Cell::Data2(c, idx_t, _) = self.s.cells[fin_arg as usize] {
                        if c == self.prim.fin_mk {
                            let idx_d = self.deref(idx_t);
                            if let Some(idx64) = self.as_u64(idx_d) {
                                let idx = u32::try_from(idx64).ok()?;
                                return Some(Some(self.step_list_get(l, idx)?));
                            }
                            self.s.args.push(l);
                            self.push_frame(Need::StdlibListGetIdx);
                            return Some(Some(Control::Atom(idx_d)));
                        }
                    }
                }
                self.s.args.push(l);
                self.push_frame(Need::StdlibListGetFin);
                Some(Some(Control::Atom(fin_arg)))
            }
            StdlibOp::ListGetBang => {
                if arity < 4 {
                    return Some(None);
                }
                let _alpha = self.s.args.pop()?;
                let _inst = self.s.args.pop()?;
                let l = self.s.args.pop()?;
                let raw_i = self.s.args.pop()?;
                let i = self.deref(raw_i);
                if let Some(idx64) = self.as_u64(i) {
                    let idx = u32::try_from(idx64).ok()?;
                    return Some(Some(self.step_list_get(l, idx)?));
                }
                self.s.args.push(l);
                self.push_frame(Need::StdlibListGetIdx);
                Some(Some(Control::Atom(i)))
            }
            StdlibOp::ListGetLast => {
                if arity < 3 {
                    return Some(None);
                }
                let _alpha = self.s.args.pop()?;
                let l = self.s.args.pop()?;
                let _h = self.s.args.pop()?;
                Some(Some(self.step_list_get_last(l, 0)?))
            }
            StdlibOp::ListConcat => {
                if arity < 3 {
                    return Some(None);
                }
                let _alpha = self.s.args.pop()?;
                let raw_xs = self.s.args.pop()?;
                let elem = self.s.args.pop()?;
                let xs = self.deref(raw_xs);
                let nil_t = DATA0_TAG | self.prim.list_nil;
                let known_len = if xs == nil_t {
                    1
                } else if (xs & KIND) == 0 && xs != 0 {
                    if let Cell::ListSnoc(_, _, kl) = self.s.cells[xs as usize] {
                        if kl != 0 {
                            kl.checked_add(1).unwrap_or(0)
                        } else {
                            0
                        }
                    } else {
                        0
                    }
                } else {
                    0
                };
                let cell = self.alloc(Cell::ListSnoc(xs, elem, known_len))?;
                Some(Some(Control::Atom(cell)))
            }
            StdlibOp::ListSet => {
                if arity < 4 {
                    return Some(None);
                }
                let _alpha = self.s.args.pop()?;
                let l = self.s.args.pop()?;
                let raw_i = self.s.args.pop()?;
                let v = self.s.args.pop()?;
                let ld = self.deref(l);
                let nil_t = DATA0_TAG | self.prim.list_nil;
                if ld == nil_t {
                    return Some(Some(Control::Atom(nil_t)));
                }
                let i = self.deref(raw_i);
                if let Some(idx64) = self.as_u64(i) {
                    let idx = u32::try_from(idx64).ok()?;
                    let prefix_start = self.s.args.len();
                    return Some(Some(self.step_list_set_loop(
                        ld,
                        idx,
                        v,
                        ld,
                        prefix_start,
                    )?));
                }
                self.s.args.push(v);
                self.s.args.push(ld);
                self.push_frame(Need::StdlibListSetIdx);
                Some(Some(Control::Atom(i)))
            }
            StdlibOp::NatLog2 => {
                if arity < 1 {
                    return Some(None);
                }
                let raw_n = self.s.args.pop()?;
                let n = self.deref(raw_n);
                if let Some(bits) = self.nat_bit_len(n) {
                    return Some(Some(Control::Atom(self.num(bits.saturating_sub(1))?)));
                }
                self.push_frame(Need::StdlibNatLog2);
                Some(Some(Control::Atom(n)))
            }
        }
    }
}
