//! Ring 1 `Nat` arithmetic accelerators (`Nat.pow` monotone lower-bound disproof,
//! open `Nat.sub` vs `Nat.pred` alignment, fused `(x >> s) & mask`, and `is_pure_nat_val`
//! purity heuristic).
//!
//! Strictly compiled out under `--no-default-features --features minimal-tcb`; Ring 0 falls
//! back to canonical `reduce_nat` and delta/iota reduction.

use num_bigint::BigUint;
use num_traits::ToPrimitive;

use crate::nat::NatOp;
use crate::nat_fast;
use crate::source::Name;
use crate::{Check, Val, MAX_NATIVE_OS_DEPTH, R, V};

impl Check<'_> {
    #[inline(always)]
    pub(crate) fn is_nat_pow_app(&self, v: V) -> bool {
        if !self.prim.nat_canonical {
            return false;
        }
        let Val::App(f, _, 2) = self.node(v) else {
            return false;
        };
        matches!(self.node(f), Val::Const(k, 0) if self.prim.nat_op(k) == Some(NatOp::Pow))
    }

    #[inline]
    fn nat_lit_bits(&self, v: V) -> Option<u64> {
        match self.node(v) {
            Val::Small(k) => Some(u64::from(u64::BITS - k.leading_zeros())),
            Val::Big(i) => Some(self.big(i).bits()),
            Val::Const(k, 0) if self.prim.nat_canonical && k == self.prim.zero && k != 0 => Some(0),
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_)
            | Val::Bytes(_) => None,
        }
    }

    /// Sound O(1) monotone lower-bound disproof for `Nat.pow base exp =?= rhs_lit`:
    /// when `base >= 2` (`base_bits >= 2`) and `exp >= 1`, `base^exp >= 2^((base_bits - 1) * exp)`.
    /// Since `rhs < 2^rhs_bits`, if `(base_bits - 1) * exp >= rhs_bits` (or `exp > u64::MAX`),
    /// `Nat.pow base exp != rhs_lit` is mathematically certain without materializing `base^exp`.
    #[cold]
    #[inline(never)]
    pub(crate) fn disprove_nat_pow_eq(&mut self, pow_term: V, other: V) -> R<bool> {
        if self.transparency != crate::TransparencyMode::All || !self.prim.nat_canonical {
            return Ok(false);
        }
        let Val::App(f, _, 2) = self.node(pow_term) else {
            return Ok(false);
        };
        let Val::Const(pow_n, 0) = self.node(f) else {
            return Ok(false);
        };
        if self.prim.nat_op(pow_n) != Some(NatOp::Pow) {
            return Ok(false);
        }
        if !self
            .p
            .by_name
            .get(pow_n as usize)
            .is_some_and(|&ix| ix < self.limit)
        {
            return Ok(false);
        }
        let Some(rhs_bits) = self.nat_lit_bits(other) else {
            return Ok(false);
        };
        let base_e = self.slice(pow_term)[0];
        let exp_e = self.slice(pow_term)[1];
        if matches!(self.node(self.head(exp_e)), Val::Local(..))
            || matches!(self.node(self.head(base_e)), Val::Local(..))
        {
            return Ok(false);
        }
        // Respect Lean 4's recursion order on the 2nd argument (`exp` first) so
        // `Nat.pow <heavy> 0` never forces evaluating `<heavy>`.
        let Some(exp_v) = self.number(exp_e)? else {
            return Ok(false);
        };
        let exp_u64 = match self.node(exp_v) {
            Val::Small(0) => return Ok(false),
            Val::Small(e) => Some(e),
            Val::Big(i) => {
                let b = self.big(i);
                if b.bits() == 0 {
                    return Ok(false);
                }
                b.to_u64()
            }
            Val::Const(k, 0) if k == self.prim.zero && k != 0 => return Ok(false),
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_)
            | Val::Bytes(_) => return Ok(false),
        };
        let Some(base_v) = self.number(base_e)? else {
            return Ok(false);
        };
        let Some(base_bits) = self.nat_lit_bits(base_v) else {
            return Ok(false);
        };
        if base_bits < 2 {
            return Ok(false);
        }
        let strictly_greater = match exp_u64 {
            None => true,
            Some(e) => (base_bits - 1)
                .checked_mul(e)
                .is_none_or(|lb| lb >= rhs_bits),
        };
        Ok(strictly_greater)
    }

    /// Lazily verify and cache that `sub_n va (Nat.succ vb) ≡ pred_n (sub_n va vb)` holds
    /// definitionally under the current environment (`Nat.sub` recurses via `Nat.pred`, rather
    /// than double recursion on both arguments).
    fn nat_sub_uses_pred(&mut self, sub_n: Name, pred_n: Name) -> R<bool> {
        if self.transparency != crate::TransparencyMode::All || !self.prim.nat_canonical {
            return Ok(false);
        }
        let Some(&sub_ix) = self.p.by_name.get(sub_n as usize) else {
            return Ok(false);
        };
        let Some(&pred_ix) = self.p.by_name.get(pred_n as usize) else {
            return Ok(false);
        };
        let min_limit = sub_ix.max(pred_ix).saturating_add(1);
        if self.limit < min_limit {
            return Ok(false);
        }
        if let Some((cs, cp, cl, ok)) = self.nat_sub_pred_cache {
            if cs == sub_n && cp == pred_n && cl == min_limit {
                return Ok(ok);
            }
        }
        if self.depth >= MAX_NATIVE_OS_DEPTH.saturating_sub(32) {
            return Ok(false);
        }
        let nat_ty = self.v(Val::Const(self.prim.nat, 0));
        let va = self.try_local(nat_ty)?;
        let vb = self.try_local(nat_ty)?;
        // Guard against re-entering `step_nat_sub_against_pred` during the probe itself.
        self.nat_sub_pred_cache = Some((sub_n, pred_n, min_limit, false));

        let saved_steps = self.steps;
        let saved_budget = self.budget;
        let saved_in_spec = self.in_speculate;
        let saved_spec_depth = self.spec_depth;
        let saved_eq_impure = self.eq_impure;
        let saved_whnf_used_k = self.whnf_used_k;
        let saved_verify_active = self.set_verify_active(false);

        self.steps = 0;
        self.budget = 4096;
        self.in_speculate = false;
        self.spec_depth = 0;
        self.eq_impure = false;
        self.whnf_used_k = false;

        let sub_fn = self.v(Val::Const(sub_n, 0));
        let pred_fn = self.v(Val::Const(pred_n, 0));
        let succ_fn = self.v(Val::Const(self.prim.succ, 0));
        let succ_vb = self.app(succ_fn, vb);
        let lhs = self.app2(sub_fn, va, succ_vb);
        let sub_ab = self.app2(sub_fn, va, vb);
        let rhs = self.app(pred_fn, sub_ab);
        let eq_res = self.eq(lhs, rhs);

        self.steps = saved_steps;
        self.budget = saved_budget;
        self.in_speculate = saved_in_spec;
        self.spec_depth = saved_spec_depth;
        self.eq_impure = saved_eq_impure;
        self.whnf_used_k = saved_whnf_used_k;
        self.set_verify_active(saved_verify_active);

        let ok = match eq_res {
            Ok(v) => v,
            Err(err) if err.is_cancelled() => {
                self.nat_sub_pred_cache = None;
                return Err(err);
            }
            Err(_) => false,
        };

        self.nat_sub_pred_cache = Some((sub_n, pred_n, min_limit, ok));
        Ok(ok)
    }

    /// When comparing certified `Nat.sub x k` (`k >= 1`, including `Big` or large `Small`)
    /// against `Nat.pred _`, step `Nat.sub x k` once to `Nat.pred (Nat.sub x (k - 1))`
    /// provided `Nat.sub` is verified to satisfy `Nat.sub a (succ b) ≡ Nat.pred (Nat.sub a b)`.
    /// Preserves `DeferDelta` whenever `Nat.sub` is not aligned with `Nat.pred`.
    #[cold]
    #[inline(never)]
    pub(crate) fn step_nat_sub_against_pred(&mut self, sub_term: V, other: V) -> R<Option<V>> {
        if self.transparency != crate::TransparencyMode::All || !self.prim.nat_canonical {
            return Ok(None);
        }
        let pred_n = self.prim.nat_pred;
        if pred_n == 0 {
            return Ok(None);
        }
        let Val::App(g, _, 1) = self.node(other) else {
            return Ok(None);
        };
        if !matches!(self.node(g), Val::Const(k, 0) if k == pred_n) {
            return Ok(None);
        }
        let Val::App(f, _, 2) = self.node(sub_term) else {
            return Ok(None);
        };
        let Val::Const(sub_n, 0) = self.node(f) else {
            return Ok(None);
        };
        if self.prim.nat_op(sub_n) != Some(NatOp::Sub) {
            return Ok(None);
        }
        if !self
            .p
            .by_name
            .get(sub_n as usize)
            .is_some_and(|&ix| ix < self.limit)
            || !self
                .p
                .by_name
                .get(pred_n as usize)
                .is_some_and(|&ix| ix < self.limit)
        {
            return Ok(None);
        }
        let a = self.slice(sub_term)[0];
        let b = self.slice(sub_term)[1];
        if matches!(self.node(self.head(b)), Val::Local(..)) {
            return Ok(None);
        }
        let Some(y) = self.number(b)? else {
            return Ok(None);
        };
        let y_minus_1 = match self.node(y) {
            Val::Small(0) => return Ok(None),
            Val::Small(k) => self.v(Val::Small(k - 1)),
            Val::Big(i) => {
                if self.big(i).bits() == 0 {
                    return Ok(None);
                }
                let dec = nat_fast::sub_big_small_ref(self.big(i), 1);
                self.intern_nat_val(dec)?
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Str(_)
            | Val::Bytes(_) => return Ok(None),
        };
        if !self.nat_sub_uses_pred(sub_n, pred_n)? {
            return Ok(None);
        }
        let pred_fn = self.v(Val::Const(pred_n, 0));
        let sub_fn = self.v(Val::Const(sub_n, 0));
        let inner = self.app2(sub_fn, a, y_minus_1);
        Ok(Some(self.app(pred_fn, inner)))
    }

    /// Fused `(x >> s) & mask` without materializing a huge shifted intermediate copy.
    pub(crate) fn masked_shift(&mut self, a: V, b: V) -> R<Option<V>> {
        let Val::App(f, _, 2) = self.node(a) else {
            return Ok(None);
        };
        let Val::Const(k, 0) = self.node(f) else {
            return Ok(None);
        };
        if !matches!(self.prim.nat_op(k), Some(NatOp::Shr)) {
            return Ok(None);
        }
        let Some(x) = self.number(self.slice(a)[0])? else {
            return Ok(None);
        };
        let Val::Big(i) = self.node(x) else {
            return Ok(None);
        };
        let Some(shift) = self.number(self.slice(a)[1])? else {
            return Ok(None);
        };
        let Val::Small(s) = self.node(shift) else {
            return Ok(None);
        };
        let Ok(s_u32) = u32::try_from(s) else {
            return Ok(None);
        };
        let Some(mask) = self.number(b)? else {
            return Ok(None);
        };
        let Val::Big(j) = self.node(mask) else {
            return Ok(None);
        };
        let x_digits = self.big(i).to_u32_digits();
        let m_digits = self.big(j).to_u32_digits();
        let word_shift = (s_u32 / 32) as usize;
        let bit_shift = s_u32 % 32;
        if word_shift >= x_digits.len() {
            return Ok(Some(self.v(Val::Small(0))));
        }
        let out_len = m_digits.len().min(x_digits.len() - word_shift);
        let mut out = Vec::with_capacity(out_len);
        for idx in 0..out_len {
            let lo = x_digits[idx + word_shift] >> bit_shift;
            let hi = if bit_shift != 0 && idx + word_shift + 1 < x_digits.len() {
                x_digits[idx + word_shift + 1] << (32 - bit_shift)
            } else {
                0
            };
            out.push((lo | hi) & m_digits[idx]);
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        if out.is_empty() {
            return Ok(Some(self.v(Val::Small(0))));
        }
        self.intern_big(BigUint::new(out)).map(Some)
    }

    /// True iff `reduce_nat(term)` is safe to run before delta unfolding when comparing
    /// `term` against `other`:
    /// - If `other` is already a `Nat` literal, always allow `reduce_nat`.
    /// - For `Nat.succ x`, avoid forcing an unreduced non-literal `x` prematurely when
    ///   `other` is not a literal (structural `Nat.succ` peeling or delta on `other` is cheaper).
    /// - All binary `NatOp`s (`Nat.add`/`mul`/`pow`/`div`/`beq`/...) run `reduce_nat`
    ///   directly (with `reduce_nat` itself deferring small-RHS `Nat.add` on non-pure LHS).
    #[inline]
    pub(crate) fn allow_reduce_nat(&self, term: V, other: V) -> bool {
        if self.is_nat_lit(other) {
            return true;
        }
        let Val::App(f, _, len) = self.node(term) else {
            return true;
        };
        if len == 1 && matches!(self.node(f), Val::Const(n, 0) if n == self.prim.succ && n != 0) {
            return self.is_nat_lit(self.slice(term)[0]);
        }
        true
    }

    /// Returns `true` if `v` is a closed numeric/struct literal or non-recursive arithmetic
    /// expression containing no `DeclKind::Rec` (or free locals/lambdas). Used in `equality.rs`
    /// to avoid eagerly forcing expensive recursive operands into `Nat` literals before
    /// trying cheap delta unfolding (e.g., `Nat.add (slow + 1) (1 + 0)`).
    pub(crate) fn is_pure_nat_val(&self, root: V) -> bool {
        enum Work {
            Val(V),
            Src(crate::source::E),
        }

        let mut cur = root;
        while let Val::Let(_, _, b) = self.node(cur) {
            cur = b;
        }
        match self.node(cur) {
            Val::Small(_) | Val::Big(_) | Val::Sort(_) => return true,
            Val::Local(..) | Val::Lam(..) | Val::Pi(..) | Val::Str(_) | Val::Bytes(_) => {
                return false
            }
            Val::Const(n, _) => {
                if n == self.prim.zero && n != 0 {
                    return true;
                }
            }
            Val::App(..) | Val::Proj(..) => {}
            Val::Let(..) => unreachable!(),
        }

        let mut stack: [Work; 64] = [const { Work::Val(0) }; 64];
        let mut sp = 1usize;
        stack[0] = Work::Val(cur);
        let mut visited_vals: [V; 32] = [0; 32];
        let mut visited_vals_len = 0usize;
        let mut visited_defs: [Name; 24] = [0; 24];
        let mut visited_defs_len = 0usize;
        let mut budget = 256usize;
        let mut def_hops = 0usize;

        while sp > 0 {
            sp -= 1;
            if budget == 0 {
                return false;
            }
            budget -= 1;

            match stack[sp] {
                Work::Val(mut v) => {
                    while let Val::Let(_, _, b) = self.node(v) {
                        v = b;
                    }
                    if visited_vals[..visited_vals_len].contains(&v) {
                        continue;
                    }
                    if visited_vals_len < visited_vals.len() {
                        visited_vals[visited_vals_len] = v;
                        visited_vals_len += 1;
                    }
                    match self.node(v) {
                        Val::Small(_) | Val::Big(_) | Val::Sort(_) => {}
                        Val::Local(..)
                        | Val::Lam(..)
                        | Val::Pi(..)
                        | Val::Str(_)
                        | Val::Bytes(_) => return false,
                        Val::Proj(_, _, x) => {
                            if sp >= stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Val(x);
                            sp += 1;
                        }
                        Val::Const(n, _) => {
                            if n == self.prim.zero
                                || n == self.prim.succ
                                || self.prim.nat_op(n).is_some()
                            {
                                continue;
                            }
                            let Some(d) = self.p.get(n) else {
                                return false;
                            };
                            match d.kind {
                                crate::source::DeclKind::Rec(_) => return false,
                                crate::source::DeclKind::Thm(_)
                                | crate::source::DeclKind::Ctor(_)
                                | crate::source::DeclKind::Ind(_)
                                | crate::source::DeclKind::Axiom
                                | crate::source::DeclKind::Opaque(_)
                                | crate::source::DeclKind::Quot(_) => {}
                                crate::source::DeclKind::Def { rhs, .. } => {
                                    if visited_defs[..visited_defs_len].contains(&n) {
                                        continue;
                                    }
                                    if def_hops >= 24 || sp >= stack.len() {
                                        return false;
                                    }
                                    def_hops += 1;
                                    if visited_defs_len < visited_defs.len() {
                                        visited_defs[visited_defs_len] = n;
                                        visited_defs_len += 1;
                                    }
                                    stack[sp] = Work::Src(rhs);
                                    sp += 1;
                                }
                            }
                        }
                        Val::App(f, _, _) => {
                            // Theorem applications are proof fields; skip their arguments.
                            if let Val::Const(n, _) = self.node(f) {
                                if matches!(
                                    self.p.get(n).map(|d| d.kind),
                                    Some(crate::source::DeclKind::Thm(_))
                                ) {
                                    continue;
                                }
                            }
                            let args = self.slice(v);
                            if sp + 1 + args.len() > stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Val(f);
                            sp += 1;
                            for &a in args {
                                stack[sp] = Work::Val(a);
                                sp += 1;
                            }
                        }
                        Val::Let(..) => unreachable!(),
                    }
                }
                Work::Src(e) => {
                    let node = self.p.expr(e);
                    match node.tag() {
                        crate::source::TAG_BVAR
                        | crate::source::TAG_SORT
                        | crate::source::TAG_NAT => {}
                        crate::source::TAG_STR
                        | crate::source::TAG_BYTES
                        | crate::source::TAG_FVAR => return false,
                        crate::source::TAG_PI => {}
                        crate::source::TAG_LAM => {
                            if sp >= stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Src(node.b());
                            sp += 1;
                        }
                        crate::source::TAG_PROJ => {
                            if sp >= stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Src(node.b());
                            sp += 1;
                        }
                        crate::source::TAG_APP => {
                            if sp + 2 > stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Src(node.a());
                            stack[sp + 1] = Work::Src(node.b());
                            sp += 2;
                        }
                        crate::source::TAG_LET => {
                            let (_, val_e) = self.p.lets[node.a() as usize];
                            if sp + 2 > stack.len() {
                                return false;
                            }
                            stack[sp] = Work::Src(val_e);
                            stack[sp + 1] = Work::Src(node.b());
                            sp += 2;
                        }
                        crate::source::TAG_CONST => {
                            let n = node.a();
                            if n == self.prim.zero
                                || n == self.prim.succ
                                || self.prim.nat_op(n).is_some()
                            {
                                continue;
                            }
                            let Some(d) = self.p.get(n) else {
                                return false;
                            };
                            match d.kind {
                                crate::source::DeclKind::Rec(_) => return false,
                                crate::source::DeclKind::Thm(_)
                                | crate::source::DeclKind::Ctor(_)
                                | crate::source::DeclKind::Ind(_)
                                | crate::source::DeclKind::Axiom
                                | crate::source::DeclKind::Opaque(_)
                                | crate::source::DeclKind::Quot(_) => {}
                                crate::source::DeclKind::Def { rhs, .. } => {
                                    if visited_defs[..visited_defs_len].contains(&n) {
                                        continue;
                                    }
                                    if def_hops >= 24 || sp >= stack.len() {
                                        return false;
                                    }
                                    def_hops += 1;
                                    if visited_defs_len < visited_defs.len() {
                                        visited_defs[visited_defs_len] = n;
                                        visited_defs_len += 1;
                                    }
                                    stack[sp] = Work::Src(rhs);
                                    sp += 1;
                                }
                            }
                        }
                        _ => return false,
                    }
                }
            }
        }
        true
    }
}
