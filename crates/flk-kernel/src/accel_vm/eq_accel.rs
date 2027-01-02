//! Ring 1 definitional-equality accelerators: speculative congruence (`speculate`),
//! `compare_path_scan_opt`, `compare_scalar_compute_opt`, `compare_separated_opt`,
//! unary `Type`-constructor chain peeling, and non-proof / inert fast-filter heuristics.
//!
//! Strictly compiled out under `--no-default-features --features minimal-tcb`; Ring 0 runs
//! pure authoritative CIC WHNF + delta/iota/eta/proof-irrelevance rules.

use crate::nat::{NatOp, NatStep};
use crate::source::{
    DeclKind, NAME_FLAG_CTOR, NAME_FLAG_DEF, NAME_FLAG_HAS_PROP_DOM, NAME_FLAG_IND,
    NAME_FLAG_NOT_PROOF, NAME_FLAG_QUOT_ELIM, NAME_FLAG_REC, NAME_FLAG_REC_TYPE_FAM,
    NAME_FLAG_STRUCT_CTOR, NAME_FLAG_THM, NAME_FLAG_TYPE_CTOR, NAME_FLAG_TYPE_IND, TAG_APP,
    TAG_BVAR, TAG_CONST, TAG_LAM,
};
use crate::{Check, V2Error, Val, NATIVE_DEPTH_LIMIT, R, V};

impl Check<'_> {
    /// Return true iff `f` is a constructor of an inductive family whose return type is
    /// syntactically nonzero `Sort` (`returns_type == true`).
    ///
    /// Sound & complete for unary peeling: no application of such a constructor can ever
    /// inhabit `Prop` or fire delta/iota/quot reduction.
    #[inline(always)]
    pub(crate) fn is_type_ctor_head(&self, f: V) -> bool {
        matches!(
            self.node(f),
            Val::Const(k, _) if (self.p.name_flag(k) & NAME_FLAG_TYPE_CTOR) != 0
        )
    }

    /// Peel a pre-existing depth >= 2 chain of matching unary `Type`-valued constructor
    /// applications (`C (C ... x) =?= C (C ... y)`), verifying `returns_type == true` once
    /// per distinct constructor head. Outlined (`#[cold] #[inline(never)]`) so non-chain
    /// comparisons incur zero code-size or register-pressure overhead in `compare`.
    #[cold]
    #[inline(never)]
    pub(crate) fn peel_unary_type_ctor_chain(
        &self,
        mut cur_f: V,
        mut a: V,
        mut b: V,
    ) -> (V, V, u64) {
        let mut peeled = 1u64;
        while let (Val::App(f2, sa2, 1), Val::App(g2, sb2, 1)) = (self.node(a), self.node(b)) {
            if f2 != g2 {
                break;
            }
            if f2 != cur_f {
                if !self.is_type_ctor_head(f2) {
                    break;
                }
                cur_f = f2;
            }
            a = self.h.args[sa2 as usize];
            b = self.h.args[sb2 as usize];
            peeled += 1;
            if a == b {
                break;
            }
        }
        (a, b, peeled)
    }

    pub(crate) fn case_major(&self, v: V) -> Option<usize> {
        let Val::Const(k, _) = self.node(self.head(v)) else {
            return None;
        };
        match self.p.get(k)?.kind {
            DeclKind::Rec(i) => self.p.recs[i as usize].checked_major(),
            DeclKind::Def { rhs, .. } => {
                let mut e = self.p.expr(rhs);
                let mut binders = 0usize;
                while e.tag() == TAG_LAM {
                    binders += 1;
                    e = self.p.expr(e.b());
                }
                if e.tag() != TAG_APP {
                    return None;
                }
                let arg = self.p.expr(e.b());
                if arg.tag() != TAG_BVAR {
                    return None;
                }
                let mut arity = 0usize;
                while e.tag() == TAG_APP {
                    arity += 1;
                    e = self.p.expr(e.a());
                }
                if e.tag() == TAG_CONST {
                    if let DeclKind::Rec(i) = self.p.get(e.a())?.kind {
                        if self.p.recs[i as usize]
                            .checked_major()
                            .and_then(|m| m.checked_add(1))
                            == Some(arity)
                        {
                            return (arg.b() as usize)
                                .checked_add(1)
                                .and_then(|n| binders.checked_sub(n));
                        }
                    }
                }
                None
            }
            DeclKind::Axiom
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_) => None,
        }
    }

    pub(crate) fn case_split(&self, a: V, b: V) -> bool {
        let Some(pos) = self.case_major(a) else {
            return false;
        };
        let Some(&major) = self.slice(a).get(pos) else {
            return false;
        };
        if self.slice(b).get(pos) != Some(&major) {
            return false;
        }
        match self.node(self.head(major)) {
            Val::Const(c, _) => self.p.ctor(c).is_some(),
            Val::Small(0) => true,
            Val::Sort(_)
            | Val::Local(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => false,
        }
    }

    pub(crate) fn different_tags(&self, x: V, y: V) -> bool {
        if x == y || self.top(x) != 0 || self.top(y) != 0 {
            return false;
        }
        match (self.node(self.head(x)), self.node(self.head(y))) {
            (Val::Small(i), Val::Small(j)) => i != j,
            (Val::Const(f, _), Val::Const(g, _)) if f != g => {
                (self.p.name_flag(f) & NAME_FLAG_CTOR) != 0
                    && (self.p.name_flag(g) & NAME_FLAG_CTOR) != 0
            }
            (Val::Const(..), Val::Const(..)) => {
                self.slice(x).iter().zip(self.slice(y)).any(|(&l, &r)| {
                    l != r && matches!((self.node(l), self.node(r)), (Val::Small(_), Val::Small(_)))
                })
            }
            _ => false,
        }
    }

    #[inline]
    pub(crate) fn can_speculate_app(&self, a: V, b: V) -> bool {
        self.can_speculate_app_from(a, b, 0)
    }

    pub(crate) fn can_speculate_app_from(&self, a: V, b: V, start_i: usize) -> bool {
        let sa = self.slice(a);
        let sb = self.slice(b);
        if sa.len() != sb.len() {
            return false;
        }
        let mut head_flags = 0u16;
        if let Val::Const(n, _) = self.node(self.head(a)) {
            let fl = self.p.name_flag(n);
            head_flags = fl;
            if (fl & crate::source::NAME_FLAG_DEF_TRIVIAL) != 0 {
                if let Ok(d) = self.decl(n) {
                    if let DeclKind::Def { fast, .. } = d.kind {
                        if self.can_unfold_kind(d.kind)
                            && fast.kind() != crate::source::DefFast::KIND_NONE
                            && sa.len() >= fast.arity()
                        {
                            return false;
                        }
                    }
                }
            }
            if (fl & NAME_FLAG_REC) != 0 {
                if let Some(DeclKind::Rec(i)) = self.p.get(n).map(|d| d.kind) {
                    let rec = &self.p.recs[i as usize];
                    let Some(pos) = rec.checked_major() else {
                        return false;
                    };
                    if sa.get(pos) != sb.get(pos) && (fl & NAME_FLAG_REC_TYPE_FAM) == 0 {
                        return false;
                    }
                }
            }
        }
        if !self.in_speculate {
            return true;
        }
        let check_tags = self.top(a) != 0 && self.top(b) != 0;
        let check_case = (head_flags & (NAME_FLAG_REC | NAME_FLAG_DEF)) != 0;
        if !check_tags && !check_case {
            return true;
        }
        let mut has_diff_lam = false;
        for (&x, &y) in sa[start_i..].iter().zip(&sb[start_i..]) {
            if x == y {
                continue;
            }
            if check_tags && self.different_tags(x, y) {
                return false;
            }
            if check_case
                && !has_diff_lam
                && (matches!(self.node(x), Val::Lam(..)) || matches!(self.node(y), Val::Lam(..)))
            {
                has_diff_lam = true;
            }
        }
        !(has_diff_lam && self.case_split(a, b))
    }

    /// Universe-invariant `Prop` parameter bitmask for an application head `f`.
    #[inline(always)]
    pub(crate) fn head_prop_dom(&self, f: V) -> u64 {
        if let Val::Const(k, _) = self.node(f) {
            if (self.p.name_flag(k) & NAME_FLAG_HAS_PROP_DOM) != 0 {
                return self.p.prop_dom(k);
            }
        }
        0
    }

    #[inline]
    pub(crate) fn arg_pair_cost(&self, x: V, y: V, numeric_head: bool) -> u8 {
        if self.is_scalar(x) || self.is_scalar(y) {
            return 0;
        }
        match (self.node(self.head(x)), self.node(self.head(y))) {
            (Val::Const(nx, _), Val::Const(ny, _))
                if nx != ny
                    && (self.p.name_flag(nx) & NAME_FLAG_CTOR) != 0
                    && (self.p.name_flag(ny) & NAME_FLAG_CTOR) != 0 =>
            {
                return 0;
            }
            _ => {}
        }
        if numeric_head || self.numeric(x) || self.numeric(y) {
            let px = self.is_pure_nat_val(x);
            let py = self.is_pure_nat_val(y);
            if px && py {
                return 1;
            }
            if px || py {
                return 2;
            }
        }
        if self.delta_height(x).is_none() && self.delta_height(y).is_none() {
            return 3;
        }
        4
    }

    /// Collect differing non-`Prop` argument pairs for `(a, b)` ordered from highest cost to lowest
    /// cost so `Vec::pop()` visits the cheapest (fastest-refuting) pair first, matching `eq_args`.
    /// Also returns whether any differing argument was skipped via `prop_dom` (marking impurity).
    pub(crate) fn collect_ordered_diff_args(&self, a: V, b: V) -> (Vec<(V, V)>, bool) {
        let prop_mask = self.head_prop_dom(self.head(a));
        let sa = self.slice(a);
        let sb = self.slice(b);
        let mut pairs: Vec<(V, V)> = Vec::new();
        let mut skipped_prop = false;
        for (i, (&x, &y)) in sa.iter().zip(sb.iter()).enumerate() {
            if x != y {
                if i < 64 && (prop_mask & (1u64 << i)) != 0 {
                    skipped_prop = true;
                    continue;
                }
                pairs.push((x, y));
            }
        }
        if pairs.len() > 1 {
            let numeric_head = self.numeric(a);
            // Sort descending by cost so `pop()` yields cheapest first.
            pairs.sort_by_key(|&(x, y)| std::cmp::Reverse(self.arg_pair_cost(x, y, numeric_head)));
        }
        (pairs, skipped_prop)
    }

    #[inline]
    pub(crate) fn begin_spec_frame(&mut self) -> (u64, u64) {
        let saved_budget = self.budget;
        let spec_budget = self.steps.saturating_add(3072).min(saved_budget);
        self.in_speculate = true;
        self.spec_depth = 1;
        self.budget = spec_budget;
        (saved_budget, spec_budget)
    }

    pub(crate) fn speculate(&mut self, a: V, b: V, congr: bool) -> R<Option<bool>> {
        self.speculate_inner(a, b, congr, 0, false)
    }

    #[inline(never)]
    pub(crate) fn speculate_inner(
        &mut self,
        a: V,
        b: V,
        congr: bool,
        start_i: usize,
        skip_can_check: bool,
    ) -> R<Option<bool>> {
        debug_assert!(self.last_err.is_none());
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return Ok(None);
        }
        if congr && !skip_can_check && !self.can_speculate_app_from(a, b, start_i) {
            return Ok(None);
        }
        if self.in_speculate {
            if !congr {
                return Ok(None);
            }
            let rem = self.budget.saturating_sub(self.steps);
            if self.spec_depth == 1 && rem > 64 {
                let sub_cap = rem / 2;
                let saved_depth = self.depth;
                let saved_impure = self.eq_impure;
                let saved_budget = self.budget;
                let sub_budget = self.steps.saturating_add(sub_cap).min(saved_budget);
                self.eq_impure = false;
                self.budget = sub_budget;
                self.spec_depth = 2;
                let opt = self.eq_args_opt_from(a, b, start_i);
                let res = self.ok_opt(opt);
                let child_impure = self.eq_impure;
                let expired = self.steps >= sub_budget;
                self.spec_depth = 1;
                self.budget = saved_budget;
                self.depth = saved_depth;
                if self.steps >= saved_budget {
                    self.eq_impure = saved_impure;
                    return Err(V2Error::BudgetExhausted);
                }
                return match res {
                    Ok(true) if !expired => {
                        self.eq_impure = saved_impure || child_impure;
                        Ok(Some(true))
                    }
                    Ok(false) if !expired => {
                        self.eq_impure = saved_impure;
                        Ok(Some(false))
                    }
                    Ok(_) | Err(V2Error::BudgetExhausted) => {
                        self.eq_impure = saved_impure;
                        if self.steps >= saved_budget {
                            Err(V2Error::BudgetExhausted)
                        } else {
                            Ok(None)
                        }
                    }
                    Err(e) => {
                        self.eq_impure = saved_impure;
                        Err(e)
                    }
                };
            }
            let saved_impure = self.eq_impure;
            self.eq_impure = false;
            let opt = self.eq_args_opt_from(a, b, start_i);
            let res = self.ok_opt(opt);
            let child_impure = self.eq_impure;
            return match res {
                Ok(true) => {
                    self.eq_impure = saved_impure || child_impure;
                    Ok(Some(true))
                }
                Ok(false) => {
                    self.eq_impure = saved_impure;
                    Ok(Some(false))
                }
                Err(e) => {
                    self.eq_impure = saved_impure;
                    Err(e)
                }
            };
        }
        let saved_steps = self.steps;
        let saved_depth = self.depth;
        let saved_impure = self.eq_impure;
        self.eq_impure = false;
        let (saved_budget, spec_budget) = self.begin_spec_frame();
        let opt = if congr {
            self.eq_args_opt_from(a, b, start_i)
        } else {
            self.eq_opt(a, b)
        };
        let res = self.ok_opt(opt);
        let child_impure = self.eq_impure;
        let expired = self.steps >= spec_budget;
        self.in_speculate = false;
        self.spec_depth = 0;
        self.budget = saved_budget;
        self.depth = saved_depth;
        if self.steps >= saved_budget {
            self.eq_impure = saved_impure;
            return Err(V2Error::BudgetExhausted);
        }
        match res {
            Ok(true) if !expired => {
                self.eq_impure = saved_impure || child_impure;
                Ok(Some(true))
            }
            Ok(false) if !expired => {
                self.eq_impure = saved_impure;
                Ok(Some(false))
            }
            Ok(_) | Err(V2Error::BudgetExhausted) => {
                self.eq_impure = saved_impure;
                // Abandoned speculation did not advance the outer comparison; charge a
                // bounded slice so one failed trial cannot trip `steps >= 3072`, while
                // repeated failed trials still escalate to `compute()` promptly.
                self.steps = saved_steps.saturating_add(256);
                if self.steps >= saved_budget {
                    return Err(V2Error::BudgetExhausted);
                }
                Ok(None)
            }
            Err(e) => {
                self.eq_impure = saved_impure;
                Err(e)
            }
        }
    }

    #[inline(always)]
    pub(crate) fn is_non_prop_type_val(&self, ty: V) -> bool {
        match self.node(ty) {
            Val::Sort(_) => true,
            Val::Const(n, _) => (self.p.name_flag(n) & NAME_FLAG_TYPE_IND) != 0,
            Val::App(f, ..) => matches!(
                self.node(f),
                Val::Const(n, _) if (self.p.name_flag(n) & NAME_FLAG_TYPE_IND) != 0
            ),
            Val::Local(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => false,
        }
    }

    #[inline(always)]
    pub(crate) fn is_not_proof_proj(&self, sname: u32, fidx: u32) -> bool {
        fidx < 64
            && self
                .p
                .ind(sname)
                .is_some_and(|ind| (ind.not_proof_fields & (1u64 << fidx)) != 0)
    }

    #[inline(always)]
    pub(crate) fn not_unit_like_val(&self, v: V) -> bool {
        match self.node(v) {
            Val::Sort(_) | Val::Pi(..) | Val::Small(_) | Val::Big(_) => true,
            Val::Local(_, ty) => matches!(self.node(ty), Val::Sort(_)),
            Val::Const(n, _) => (self.p.name_flag(n) & NAME_FLAG_IND) != 0,
            Val::App(f, ..) => matches!(
                self.node(f),
                Val::Const(n, _) if (self.p.name_flag(n) & NAME_FLAG_IND) != 0
            ),
            Val::Lam(..) | Val::Let(..) | Val::Proj(..) | Val::Str(_) | Val::Bytes(_) => false,
        }
    }

    #[inline(always)]
    pub(crate) fn not_proof_val(&self, v: V) -> bool {
        match self.node(v) {
            Val::Sort(_)
            | Val::Pi(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => true,
            Val::Local(_, ty) => self.is_non_prop_type_val(ty),
            Val::Const(n, _) => (self.p.name_flag(n) & NAME_FLAG_NOT_PROOF) != 0,
            Val::Proj(sname, fidx, _) => self.is_not_proof_proj(sname, fidx),
            Val::App(f, ..) => match self.node(f) {
                Val::Const(n, _) => (self.p.name_flag(n) & NAME_FLAG_NOT_PROOF) != 0,
                Val::Proj(sname, fidx, _) => self.is_not_proof_proj(sname, fidx),
                Val::Sort(_)
                | Val::Local(..)
                | Val::App(..)
                | Val::Pi(..)
                | Val::Lam(..)
                | Val::Let(..)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_)
                | Val::Bytes(_) => false,
            },
            Val::Lam(..) | Val::Let(..) => false,
        }
    }

    /// True iff `v` is syntactically inert (cannot match any intermediate `Def` head of the
    /// opposite side via `speculate`, `literal_eta`, `matching_projection`, or `Nat` arithmetic
    /// shortcuts), allowing the lazy delta loop to fast-forward the opposite side via `whnf`.
    #[inline(always)]
    pub(crate) fn is_inert_for_whnf(&self, v: V) -> bool {
        match self.node(v) {
            Val::Sort(_) | Val::Pi(..) | Val::Local(..) | Val::Str(_) | Val::Bytes(_) => true,
            Val::Const(k, _) => {
                let fl = self.p.name_flag(k);
                if (fl
                    & (NAME_FLAG_DEF
                        | NAME_FLAG_THM
                        | NAME_FLAG_REC
                        | NAME_FLAG_QUOT_ELIM
                        | NAME_FLAG_STRUCT_CTOR))
                    != 0
                {
                    return false;
                }
                if (fl & NAME_FLAG_CTOR) != 0 && (k == self.prim.zero || k == self.prim.succ) {
                    return false;
                }
                true
            }
            Val::App(f, ..) => match self.node(f) {
                Val::Local(..) | Val::Sort(_) | Val::Pi(..) => true,
                Val::Const(k, _) => {
                    let fl = self.p.name_flag(k);
                    if (fl
                        & (NAME_FLAG_DEF
                            | NAME_FLAG_THM
                            | NAME_FLAG_REC
                            | NAME_FLAG_QUOT_ELIM
                            | NAME_FLAG_STRUCT_CTOR))
                        != 0
                    {
                        return false;
                    }
                    if (fl & NAME_FLAG_CTOR) != 0 && (k == self.prim.zero || k == self.prim.succ) {
                        return false;
                    }
                    true
                }
                Val::Lam(..)
                | Val::Let(..)
                | Val::Proj(..)
                | Val::App(..)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_)
                | Val::Bytes(_) => false,
            },
            Val::Lam(..) | Val::Let(..) | Val::Proj(..) | Val::Small(_) | Val::Big(_) => false,
        }
    }

    /// Cold reverse path-scan over `eq_path_spill`, `path1`, and `path0` whenever a
    /// head-bitmask hit (`check_b || check_a`) occurs during lazy delta reduction.
    /// Returns:
    /// - `None`: fatal error (stored in `self.last_err`)
    /// - `Some(true)`: proved `a == b` (`return Some(true)`)
    /// - `Some(false)`: continue comparison loop
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compare_path_scan_opt(
        &mut self,
        a: V,
        b: V,
        spill_base: usize,
        path_len: usize,
        path0: (V, V),
        path1: (V, V),
        check_b: bool,
        check_a: bool,
        hb_head: V,
        ha_head: V,
        spec_failed: &mut bool,
        spec_skip: &mut u32,
        spec_backoff: &mut u32,
    ) -> Option<bool> {
        if path_len > 2 {
            let spill_len = path_len - 2;
            for idx in (0..spill_len).rev() {
                let (l, r) = self.h.eq_path_spill[spill_base + idx];
                if check_b && l != a && self.head(l) == hb_head {
                    let steps_before = self.steps;
                    let rs = self.speculate(l, b, true);
                    match self.try_opt(rs)? {
                        Some(true) => return Some(true),
                        None if self.steps > steps_before => {
                            *spec_failed = true;
                            *spec_skip = *spec_backoff;
                            *spec_backoff = spec_backoff.saturating_mul(2).min(1024);
                            return Some(false);
                        }
                        _ => {}
                    }
                }
                if check_a && r != b && self.head(r) == ha_head {
                    let steps_before = self.steps;
                    let rs = self.speculate(a, r, true);
                    match self.try_opt(rs)? {
                        Some(true) => return Some(true),
                        None if self.steps > steps_before => {
                            *spec_failed = true;
                            *spec_skip = *spec_backoff;
                            *spec_backoff = spec_backoff.saturating_mul(2).min(1024);
                            return Some(false);
                        }
                        _ => {}
                    }
                }
            }
        }
        if path_len > 1 {
            let (l, r) = path1;
            if check_b && l != a && self.head(l) == hb_head {
                let steps_before = self.steps;
                let rs = self.speculate(l, b, true);
                match self.try_opt(rs)? {
                    Some(true) => return Some(true),
                    None if self.steps > steps_before => {
                        *spec_failed = true;
                        *spec_skip = *spec_backoff;
                        *spec_backoff = spec_backoff.saturating_mul(2).min(1024);
                        return Some(false);
                    }
                    _ => {}
                }
            }
            if check_a && r != b && self.head(r) == ha_head {
                let steps_before = self.steps;
                let rs = self.speculate(a, r, true);
                match self.try_opt(rs)? {
                    Some(true) => return Some(true),
                    None if self.steps > steps_before => {
                        *spec_failed = true;
                        *spec_skip = *spec_backoff;
                        *spec_backoff = spec_backoff.saturating_mul(2).min(1024);
                        return Some(false);
                    }
                    _ => {}
                }
            }
        }
        let (l, r) = path0;
        if check_b && l != a && self.head(l) == hb_head {
            let steps_before = self.steps;
            let rs = self.speculate(l, b, true);
            match self.try_opt(rs)? {
                Some(true) => return Some(true),
                None if self.steps > steps_before => {
                    *spec_failed = true;
                    *spec_skip = *spec_backoff;
                    *spec_backoff = spec_backoff.saturating_mul(2).min(1024);
                    return Some(false);
                }
                _ => {}
            }
        }
        if check_a && r != b && self.head(r) == ha_head {
            let steps_before = self.steps;
            let rs = self.speculate(a, r, true);
            match self.try_opt(rs)? {
                Some(true) => return Some(true),
                None if self.steps > steps_before => {
                    *spec_failed = true;
                    *spec_skip = *spec_backoff;
                    *spec_backoff = spec_backoff.saturating_mul(2).min(1024);
                    return Some(false);
                }
                _ => {}
            }
        }
        Some(false)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn compare_scalar_compute_opt(
        &mut self,
        a: &mut V,
        b: &mut V,
        observed: &mut bool,
    ) -> Option<bool> {
        if !(self.budget == u64::MAX || self.has_compute_budget()) {
            return Some(false);
        }
        let candidate = |c: &Self, term: V, other: V| match c.node(term) {
            Val::App(..) | Val::Let(..) | Val::Proj(..) => {
                c.top(term) == 0 || (c.numeric(term) && matches!(c.node(other), Val::Small(_)))
            }
            Val::Const(k, 0) => !c.is_scalar(term) && (c.p.name_flag(k) & NAME_FLAG_DEF) != 0,
            Val::Const(..)
            | Val::Sort(_)
            | Val::Local(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => false,
        };
        if self.is_scalar(*a) && candidate(self, *b, *a) {
            *observed = true;
            let rc = self.compute(*b);
            if let Some(v) = self.try_opt(rc)? {
                if v != *b {
                    self.eq_impure = true;
                    *b = v;
                    return Some(true);
                }
            }
        } else if self.is_scalar(*b) && candidate(self, *a, *b) {
            *observed = true;
            let rc = self.compute(*a);
            if let Some(v) = self.try_opt(rc)? {
                if v != *a {
                    self.eq_impure = true;
                    *a = v;
                    return Some(true);
                }
            }
        }
        Some(false)
    }

    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compare_separated_opt(
        &mut self,
        a: V,
        b: V,
        ha: Option<u32>,
        hb: Option<u32>,
        local_steps: u64,
        spec_failed: bool,
        sep_tested: &mut bool,
    ) -> Option<bool> {
        if !(self.budget == u64::MAX || self.has_compute_budget()) {
            return Some(false);
        }
        let closed_pair = self.top(a) == 0 && self.top(b) == 0;
        let trigger = if closed_pair {
            if local_steps >= 3072 {
                true
            } else if ha.is_some()
                && hb.is_some()
                && matches!(
                    (self.node(a), self.node(b)),
                    (Val::Const(_, 0), Val::Const(_, 0))
                )
            {
                let rt = self.known_type(a);
                let t = self.try_opt(rt)?;
                if matches!(self.node(self.head(t)), Val::Const(k, _) if self.structure(k).is_some())
                {
                    let rtb = self.known_type(b);
                    self.try_opt(rtb)? == t
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            spec_failed || local_steps >= 3072
        };
        if trigger {
            *sep_tested = true;
            let rs = self.separated(a, b);
            if self.try_opt(rs)? {
                return Some(true);
            }
        }
        Some(false)
    }

    /// Ring 1 speculative projection alignment: while `self.in_speculate` holds, unfold
    /// `original` along delta steps until it hits a matching `Val::Proj(name, index, _)`.
    #[cold]
    #[inline(never)]
    pub(crate) fn matching_projection(&mut self, field: V, original: V) -> R<Option<V>> {
        let Val::Proj(name, index, _) = self.node(field) else {
            return Ok(None);
        };
        let mut v = original;
        while self.steps < self.budget {
            if self.delta_height(v).is_none() || self.numeric(v) {
                return Ok(None);
            }
            self.tick_step()?;
            let next = self.delta(v)?;
            if next == v {
                return Ok(None);
            }
            v = next;
            if let Val::Proj(n, i, _) = self.node(v) {
                return Ok((n == name && i == index).then_some(v));
            }
        }
        Err(V2Error::BudgetExhausted)
    }

    /// Ring 1 pre-delta syntactic structure-eta shortcut (strictly subsumed by Ring 0
    /// post-delta `struct_eta`). Recognizes `S.mk params (S.0 x) ... (S.{k-1} x) =?= x`
    /// before unfolding `x` when `x` is a delta-reducible head.
    #[cold]
    #[inline(never)]
    pub(crate) fn literal_eta(&mut self, v: V, x: V) -> R<bool> {
        let Val::Const(n, _) = self.node(self.head(v)) else {
            return Ok(false);
        };
        let Some(c) = self.p.ctor(n) else {
            return Ok(false);
        };
        let owner = c.induct;
        let Some(num_ctor_args) = (c.params as usize).checked_add(c.fields as usize) else {
            return Ok(false);
        };
        if c.fields == 0 || self.structure(owner).is_none() || self.slice(v).len() != num_ctor_args
        {
            return Ok(false);
        }
        let ctor_prop_mask = if (self.p.name_flag(n) & NAME_FLAG_HAS_PROP_DOM) != 0 {
            self.p.prop_dom(n)
        } else {
            0
        };
        for i in 0..c.fields {
            let arg_idx = c.params as usize + i as usize;
            if arg_idx < 64 && (ctor_prop_mask & (1u64 << arg_idx)) != 0 {
                continue;
            }
            let field = self.slice(v)[arg_idx];
            let r = if matches!(self.node(field), Val::Proj(..)) {
                field
            } else if self.slice(field).last() == Some(&x) {
                self.delta(field)?
            } else {
                return Ok(false);
            };
            if !matches!(self.node(r), Val::Proj(k, j, t) if k == owner && j == i && t == x) {
                return Ok(false);
            }
        }
        let t = self.known_type(v)?;
        let s = self.known_type(x)?;
        self.same_syntax(t, s)
    }

    /// Ring 1 numeric pre-checks (`compute` scalar collapse + open `Nat.sub`/`Nat.pred` alignment).
    /// Returns `Some(true)` if `a` or `b` stepped, `Some(false)` to continue, or `None` on error.
    #[inline(always)]
    pub(crate) fn compare_numeric_pre_accel_opt(
        &mut self,
        a: &mut V,
        b: &mut V,
        na: bool,
        nb: bool,
        observed: &mut bool,
    ) -> Option<bool> {
        if !*observed
            && self.steps >= 3072
            && !self.in_speculate
            && self.has_compute_budget()
            && self.top(*a) == 0
            && self.top(*b) == 0
        {
            *observed = true;
            let rx = self.compute(*a);
            if let Some(x) = self.try_opt(rx)? {
                if self.is_scalar(x) {
                    let ry = self.compute(*b);
                    if let Some(y) = self.try_opt(ry)? {
                        if self.is_scalar(y) {
                            self.eq_impure = true;
                            *a = x;
                            *b = y;
                            return Some(true);
                        }
                    }
                }
            }
        }

        if na && self.prim.nat_pred != 0 && matches!(self.node(*b), Val::App(_, _, 1)) {
            let rs = self.step_nat_sub_against_pred(*a, *b);
            if let Some(stepped) = self.try_opt(rs)? {
                if !self.tick_step_ok() {
                    return None;
                }
                *a = stepped;
                return Some(true);
            }
        }
        if nb && self.prim.nat_pred != 0 && matches!(self.node(*a), Val::App(_, _, 1)) {
            let rs = self.step_nat_sub_against_pred(*b, *a);
            if let Some(stepped) = self.try_opt(rs)? {
                if !self.tick_step_ok() {
                    return None;
                }
                *b = stepped;
                return Some(true);
            }
        }
        Some(false)
    }

    /// Ring 1 fast `Nat.pow` disproval shortcut (`disprove_nat_pow_eq`).
    /// Returns `Some(true)` if disproved (`a != b`), `Some(false)` otherwise, `None` on error.
    #[inline(always)]
    pub(crate) fn compare_numeric_disprove_pow_opt(
        &mut self,
        a: V,
        b: V,
        na: bool,
        nb: bool,
    ) -> Option<bool> {
        if na && self.is_nat_pow_app(a) {
            let rd = self.disprove_nat_pow_eq(a, b);
            if self.try_opt(rd)? {
                return Some(true);
            }
        }
        if nb && self.is_nat_pow_app(b) {
            let rd = self.disprove_nat_pow_eq(b, a);
            if self.try_opt(rd)? {
                return Some(true);
            }
        }
        Some(false)
    }

    /// Ring 1 `Nat.pow` deferral: when `a` is an unreduced `Nat.pow` and `b` is a non-`pow`
    /// numeric term, reduce `b` first so `disprove_nat_pow_eq` can fire before evaluating `a`.
    #[inline(always)]
    pub(crate) fn compare_numeric_pow_early_b_opt(
        &mut self,
        a: V,
        b: &mut V,
        nb: bool,
        hb: &mut Option<u32>,
        closed: bool,
    ) -> Option<bool> {
        if nb && self.is_nat_pow_app(a) && !self.is_nat_pow_app(*b) {
            let try_nat_b_early = (closed && self.allow_reduce_nat(*b, a))
                || matches!(self.node(self.head(*b)), Val::Const(k, 0) if self.prim.nat_op(k) == Some(NatOp::Sub) || (self.p.v320 && k != 0 && (k == self.prim.byte_array_size || k == self.prim.byte_array_get_as_nat)));
            if try_nat_b_early {
                let rn = self.reduce_nat(*b);
                match self.try_opt(rn)? {
                    NatStep::Reduced(v) if v != *b => {
                        *b = v;
                        return Some(true);
                    }
                    NatStep::DeferDelta => {
                        *hb = None;
                    }
                    NatStep::Reduced(_) | NatStep::Fallback => {}
                }
            }
        }
        Some(false)
    }
}
