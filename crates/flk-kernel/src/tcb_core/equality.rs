//! Structural alpha-equality (`same_syntax`) and full Lean 4 definitional
//! equality (`eq` / `compare`) directly in the unified `Val` domain.

use rustc_hash::FxHashSet as Set;

use crate::locals::merge;
use crate::nat::{NatOp, NatStep};
use crate::source::{
    DeclKind, SrcNodeExt as _, BVAR_MASK, NAME_FLAG_CTOR, NAME_FLAG_DEF, NAME_FLAG_HAS_PROP_DOM,
    NAME_FLAG_IND, NAME_FLAG_NOT_PROOF, NAME_FLAG_QUOT_ELIM, NAME_FLAG_REC, NAME_FLAG_REC_TYPE_FAM,
    NAME_FLAG_STRUCT_CTOR, NAME_FLAG_THM, NAME_FLAG_TYPE_CTOR, NAME_FLAG_TYPE_IND, OPEN_LEVELS,
    TAG_APP, TAG_BVAR, TAG_CONST, TAG_LAM, TAG_PI,
};
use crate::{Check, Scope, V2Error, Val, ABS, MAX_SEMANTIC_DEPTH, NATIVE_DEPTH_LIMIT, R, V};

impl Check<'_> {
    /// Strict alpha comparison without unfolding or proof irrelevance.
    /// Uses an explicit heap worklist so arbitrarily deep recursor/projection types
    /// never overflow native stack space.
    pub(crate) fn same_syntax(&mut self, root_a: V, root_b: V) -> R<bool> {
        if root_a == root_b {
            return Ok(true);
        }
        enum Task {
            Compare(V, V),
            Mark(V, V),
        }
        let mut seen: Set<(V, V)> = Set::default();
        let mut stack: Vec<Task> = vec![Task::Compare(root_a, root_b)];

        while let Some(task) = stack.pop() {
            match task {
                Task::Mark(a, b) => {
                    seen.insert((a, b));
                }
                Task::Compare(mut a, mut b) => {
                    // Peel binder telescopes inline without pushing extra stack tasks.
                    loop {
                        if a == b || seen.contains(&(a, b)) {
                            break;
                        }
                        self.steps += 1;
                        if self.steps >= self.budget {
                            return Err(V2Error::BudgetExhausted);
                        }
                        match (self.node(a), self.node(b)) {
                            (Val::Const(l, u), Val::Const(r, v)) => {
                                if l != r || !self.h.levels.same_args(u, v)? {
                                    return Ok(false);
                                }
                                break;
                            }
                            (Val::Sort(l), Val::Sort(r)) => {
                                if !self.h.levels.eq(l, r)? {
                                    return Ok(false);
                                }
                                break;
                            }
                            (Val::App(f, _, n), Val::App(g, _, m)) => {
                                if n != m {
                                    return Ok(false);
                                }
                                stack.push(Task::Mark(a, b));
                                for i in (0..n as usize).rev() {
                                    let ai = self.slice(a)[i];
                                    let bi = self.slice(b)[i];
                                    if ai != bi {
                                        stack.push(Task::Compare(ai, bi));
                                    }
                                }
                                a = f;
                                b = g;
                                continue;
                            }
                            (Val::Lam(d, s), Val::Lam(e, t)) | (Val::Pi(d, s), Val::Pi(e, t)) => {
                                stack.push(Task::Mark(a, b));
                                if d != e {
                                    stack.push(Task::Compare(d, e));
                                }
                                let x = self.eigen(d, merge(self.scope_top(s), self.scope_top(t)));
                                a = self.inst(s, x)?;
                                b = self.inst(t, x)?;
                                continue;
                            }
                            (Val::Let(d, x, t), Val::Let(e, y, u)) => {
                                stack.push(Task::Mark(a, b));
                                if t != u {
                                    stack.push(Task::Compare(t, u));
                                }
                                if x != y {
                                    stack.push(Task::Compare(x, y));
                                }
                                a = d;
                                b = e;
                                continue;
                            }
                            (Val::Proj(n, i, x), Val::Proj(m, j, y)) => {
                                if n != m || i != j {
                                    return Ok(false);
                                }
                                stack.push(Task::Mark(a, b));
                                a = x;
                                b = y;
                                continue;
                            }
                            (Val::Str(m), Val::Str(n)) => {
                                if self.p.strings[m as usize] != self.p.strings[n as usize] {
                                    return Ok(false);
                                }
                                break;
                            }
                            (Val::Bytes(m), Val::Bytes(n)) => {
                                if self.p_bytes(m) != self.p_bytes(n) {
                                    return Ok(false);
                                }
                                break;
                            }
                            (Val::Big(m), Val::Big(n)) => {
                                if self.big(m) != self.big(n) {
                                    return Ok(false);
                                }
                                break;
                            }
                            (Val::Small(m), Val::Small(n)) => {
                                if m != n {
                                    return Ok(false);
                                }
                                break;
                            }
                            (Val::Local(..), _)
                            | (_, Val::Local(..))
                            | (Val::Sort(_), _)
                            | (Val::Const(..), _)
                            | (Val::App(..), _)
                            | (Val::Pi(..), _)
                            | (Val::Lam(..), _)
                            | (Val::Let(..), _)
                            | (Val::Proj(..), _)
                            | (Val::Small(_), _)
                            | (Val::Big(_), _)
                            | (Val::Str(_), _)
                            | (Val::Bytes(_), _) => return Ok(false),
                        }
                    }
                }
            }
        }
        Ok(true)
    }

    #[inline]
    fn args_uf_first_diff(&mut self, sa: usize, sb: usize, n: usize) -> usize {
        match n {
            0 => 0,
            1 => {
                let x = self.h.args[sa];
                let y = self.h.args[sb];
                usize::from(x == y || self.h.uf_same(x, y))
            }
            2 => {
                let x0 = self.h.args[sa];
                let y0 = self.h.args[sb];
                if x0 != y0 && !self.h.uf_same(x0, y0) {
                    return 0;
                }
                let x1 = self.h.args[sa + 1];
                let y1 = self.h.args[sb + 1];
                if x1 == y1 || self.h.uf_same(x1, y1) {
                    2
                } else {
                    1
                }
            }
            _ => {
                for i in 0..n {
                    let x = self.h.args[sa + i];
                    let y = self.h.args[sb + i];
                    if x != y && !self.h.uf_same(x, y) {
                        return i;
                    }
                }
                n
            }
        }
    }

    #[inline(always)]
    pub(crate) fn eq_opt(&mut self, a: V, b: V) -> Option<bool> {
        if a == b {
            return Some(true);
        }
        self.eq_slow_opt(a, b)
    }

    #[inline(always)]
    pub(crate) fn eq(&mut self, a: V, b: V) -> R<bool> {
        let r = self.eq_opt(a, b);
        self.ok_opt(r)
    }

    #[inline(never)]
    fn eq_slow_opt(&mut self, a: V, b: V) -> Option<bool> {
        if self.verify_active() {
            let r = self.eq_verifying(a, b);
            return self.try_opt(r);
        }
        let use_uf = self.transparency == crate::TransparencyMode::All;
        // Positive `All` equalities are closed under transitivity in `uf_parent` and
        // checked *before* `equal` so a newly merged E-class overrides any earlier
        // incomplete negative result. Negative entries MUST remain keyed on raw `(a, b)`
        // (never canonical UF roots): `compare` is a sound semi-decision procedure with
        // syntactic asymmetries (e.g. 1-field `struct_eta` succeeds on `(S.mk pf, y)`
        // while returning `false` on two stuck neutrals `(x, y)` even when `x ≡ S.mk pf`).
        if use_uf && self.h.uf_same(a, b) {
            return Some(true);
        }
        if let Some(v) = self.h.equal.get(a, b) {
            if v {
                // Every positive entry in `equal` came from an impure derivation
                // (proof irrelevance, eta, K-reduction, compute, or deep `eq_iter`).
                // Propagate impurity so enclosing comparisons cannot merge into `uf_parent`.
                self.eq_impure = true;
            }
            return Some(v);
        }
        self.eq_miss_opt(a, b, use_uf)
    }

    #[inline(never)]
    fn eq_miss_opt(&mut self, a: V, b: V, use_uf: bool) -> Option<bool> {
        if self.depth >= NATIVE_DEPTH_LIMIT {
            let r = self.eq_iter(a, b);
            let yes = self.try_opt(r)?;
            if yes {
                self.eq_impure = true;
            }
            return Some(yes);
        }
        let saved_impure = self.eq_impure;
        self.eq_impure = false;
        if !self.start_ok() {
            self.eq_impure = saved_impure;
            return None;
        }
        let spill_base = self.h.eq_path_spill.len();
        let res = self.compare_opt(a, b, spill_base);
        if self.h.eq_path_spill.len() != spill_base {
            self.h.eq_path_spill.truncate(spill_base);
        }
        self.depth -= 1;
        let child_impure = self.eq_impure;
        let Some(yes) = res else {
            self.eq_impure = saved_impure;
            return None;
        };
        if use_uf && yes && !child_impure {
            self.h.uf_union(a, b);
            self.eq_impure = saved_impure;
        } else {
            self.h.equal.put(a, b, yes);
            self.eq_impure = saved_impure || (yes && child_impure);
        }
        Some(yes)
    }

    /// Recompute `a =?= b` bypassing persistent `uf_parent` and `EqCache` (used exclusively
    /// by `--verify-caches` / `--verify-sample <N>` with `bypass_eq_cache == true`).
    #[cfg(any(test, feature = "verify-caches"))]
    #[cold]
    #[inline(never)]
    pub(crate) fn eq_uncached(&mut self, a: V, b: V) -> R<bool> {
        self.eq(a, b)
    }

    /// Return true iff `f` is a constructor of an inductive family whose return type is
    /// syntactically nonzero `Sort` (`returns_type == true`).
    ///
    /// Sound & complete for unary peeling: no application of such a constructor can ever
    /// inhabit `Prop` or fire delta/iota/quot reduction.
    #[inline(always)]
    fn is_type_ctor_head(&self, f: V) -> bool {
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
    fn peel_unary_type_ctor_chain(&self, mut cur_f: V, mut a: V, mut b: V) -> (V, V, u64) {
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

    #[inline(never)]
    fn eq_binders_opt(
        &mut self,
        mut d: V,
        mut s: Scope,
        mut e: V,
        mut t: Scope,
        is_pi: bool,
    ) -> Option<bool> {
        let raw_tag = if is_pi { TAG_PI } else { TAG_LAM };
        loop {
            if !self.eq_opt(d, e)? {
                return Some(false);
            }
            if s == t {
                return Some(true);
            }
            if (s.0 & ABS) == 0 && (t.0 & ABS) == 0 {
                let mut se = s.0;
                let mut sslot = self.p.node(se);
                let mut snode = sslot.expr();
                let mut su = sslot.uses;
                let mut te = t.0;
                let mut tslot = self.p.node(te);
                let mut tnode = tslot.expr();
                let mut tu = tslot.uses;
                let x0 = if (su & 1) == 0 && (tu & 1) == 0 {
                    1
                } else {
                    self.eigen(d, merge(self.scope_top(s), self.scope_top(t)))
                };
                let s_zero0 = (su & BVAR_MASK) == 0;
                let t_zero0 = (tu & BVAR_MASK) == 0;
                let same_env0 = s.1 == t.1
                    && s_zero0 == t_zero0
                    && (s_zero0 || ((su & 1) != 0) == ((tu & 1) != 0));
                let mut senv = self.extend_with_uses(s.1, x0, su);
                let mut tenv = if same_env0 {
                    senv
                } else {
                    self.extend_with_uses(t.1, x0, tu)
                };
                while (se != te || senv != tenv) && snode.tag() == raw_tag && tnode.tag() == raw_tag
                {
                    if !self.tick_step_ok() {
                        return None;
                    }
                    let sdom = snode.a();
                    let tdom = tnode.a();
                    let next_se = snode.b();
                    let next_te = tnode.b();
                    sslot = self.p.node(next_se);
                    snode = sslot.expr();
                    su = sslot.uses;
                    tslot = self.p.node(next_te);
                    tnode = tslot.expr();
                    tu = tslot.uses;
                    let unused = (su & 1) == 0 && (tu & 1) == 0;
                    let same_dom = sdom == tdom
                        && (senv == tenv
                            || (self.p.uses(sdom) & (BVAR_MASK | OPEN_LEVELS)) == 0
                            || self.eval_cache_key(sdom, senv) == self.eval_cache_key(tdom, tenv));
                    let x = if same_dom {
                        if unused {
                            1
                        } else {
                            let sd = self.eval_v(sdom, senv);
                            if sd == 0 {
                                return None;
                            }
                            let used_top = merge(
                                merge(self.h.env[senv as usize].top, self.h.env[tenv as usize].top),
                                self.top(sd),
                            );
                            self.eigen(sd, used_top)
                        }
                    } else {
                        let sd = self.eval_v(sdom, senv);
                        if sd == 0 {
                            return None;
                        }
                        let td = self.eval_v(tdom, tenv);
                        if td == 0 {
                            return None;
                        }
                        if !self.eq_opt(sd, td)? {
                            return Some(false);
                        }
                        if unused {
                            1
                        } else {
                            let used_top = merge(
                                merge(self.h.env[senv as usize].top, self.h.env[tenv as usize].top),
                                self.top(td),
                            );
                            self.eigen(sd, used_top)
                        }
                    };
                    se = next_se;
                    te = next_te;
                    let s_zero = (su & BVAR_MASK) == 0;
                    let t_zero = (tu & BVAR_MASK) == 0;
                    let same_env = senv == tenv
                        && s_zero == t_zero
                        && (s_zero || ((su & 1) != 0) == ((tu & 1) != 0));
                    senv = self.extend_with_uses(senv, x, su);
                    tenv = if same_env {
                        senv
                    } else {
                        self.extend_with_uses(tenv, x, tu)
                    };
                }
                if se == te && senv == tenv {
                    return Some(true);
                }
                let l = if snode.tag() == TAG_BVAR {
                    self.slot_v(senv, snode.b())
                } else {
                    self.eval_loaded_non_bvar_v(se, snode, su, senv)
                };
                if l == 0 {
                    return None;
                }
                let r = if tnode.tag() == TAG_BVAR {
                    self.slot_v(tenv, tnode.b())
                } else {
                    self.eval_loaded_non_bvar_v(te, tnode, tu, tenv)
                };
                if r == 0 {
                    return None;
                }
                if l == r {
                    return Some(true);
                }
                match (is_pi, self.node(l), self.node(r)) {
                    (true, Val::Pi(nd, ns), Val::Pi(ne, nt))
                    | (false, Val::Lam(nd, ns), Val::Lam(ne, nt)) => {
                        d = nd;
                        s = ns;
                        e = ne;
                        t = nt;
                        continue;
                    }
                    _ => return self.eq_opt(l, r),
                }
            }
            let x = self.eigen(d, merge(self.scope_top(s), self.scope_top(t)));
            let l = self.inst_v(s, x);
            if l == 0 {
                return None;
            }
            let r = self.inst_v(t, x);
            if r == 0 {
                return None;
            }
            if l == r {
                return Some(true);
            }
            match (is_pi, self.node(l), self.node(r)) {
                (true, Val::Pi(nd, ns), Val::Pi(ne, nt))
                | (false, Val::Lam(nd, ns), Val::Lam(ne, nt)) => {
                    d = nd;
                    s = ns;
                    e = ne;
                    t = nt;
                    continue;
                }
                _ => return self.eq_opt(l, r),
            }
        }
    }

    fn case_major(&self, v: V) -> Option<usize> {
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

    fn case_split(&self, a: V, b: V) -> bool {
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

    fn different_tags(&self, x: V, y: V) -> bool {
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
    fn can_speculate_app(&self, a: V, b: V) -> bool {
        self.can_speculate_app_from(a, b, 0)
    }

    fn can_speculate_app_from(&self, a: V, b: V, start_i: usize) -> bool {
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
    fn head_prop_dom(&self, f: V) -> u64 {
        if let Val::Const(k, _) = self.node(f) {
            if (self.p.name_flag(k) & NAME_FLAG_HAS_PROP_DOM) != 0 {
                return self.p.prop_dom(k);
            }
        }
        0
    }

    /// Collect differing non-`Prop` argument pairs for `(a, b)` ordered from highest cost to lowest
    /// cost so `Vec::pop()` visits the cheapest (fastest-refuting) pair first, matching `eq_args`.
    /// Also returns whether any differing argument was skipped via `prop_dom` (marking impurity).
    fn collect_ordered_diff_args(&self, a: V, b: V) -> (Vec<(V, V)>, bool) {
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
    fn begin_spec_frame(&mut self) -> (u64, u64) {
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
    fn speculate_inner(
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
    fn is_non_prop_type_val(&self, ty: V) -> bool {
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
    fn is_not_proof_proj(&self, sname: u32, fidx: u32) -> bool {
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
    fn not_proof_val(&self, v: V) -> bool {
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

    #[inline(always)]
    fn proof_argument_opt(&mut self, x: V) -> Option<bool> {
        match self.node(x) {
            Val::Local(_, ty) => {
                if self.is_non_prop_type_val(ty) {
                    return Some(false);
                }
                if !self.verify_active() {
                    let ts = self.h.slots[ty as usize].memo.ty & !ABS;
                    if ts == 1 {
                        return Some(true);
                    }
                    if ts == 2 {
                        return Some(false);
                    }
                }
            }
            Val::Const(n, _) => {
                let fl = self.p.name_flag(n);
                if (fl & NAME_FLAG_THM) != 0 {
                    return Some(true);
                }
                if (fl & NAME_FLAG_NOT_PROOF) != 0 {
                    return Some(false);
                }
            }
            Val::Proj(sname, fidx, _) => {
                if self.is_not_proof_proj(sname, fidx) {
                    return Some(false);
                }
            }
            Val::App(f, ..) => match self.node(f) {
                Val::Const(n, _) => {
                    let fl = self.p.name_flag(n);
                    if (fl & NAME_FLAG_THM) != 0 {
                        return Some(true);
                    }
                    if (fl & NAME_FLAG_NOT_PROOF) != 0 {
                        return Some(false);
                    }
                }
                Val::Proj(sname, fidx, _) => {
                    if self.is_not_proof_proj(sname, fidx) {
                        return Some(false);
                    }
                }
                Val::Sort(_)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_)
                | Val::Bytes(_)
                | Val::Pi(..) => {
                    return Some(false);
                }
                Val::Local(..) | Val::App(..) | Val::Lam(..) | Val::Let(..) => {}
            },
            Val::Sort(_)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_)
            | Val::Pi(..) => {
                return Some(false);
            }
            Val::Lam(..) | Val::Let(..) => {}
        }
        if !self.verify_active() {
            let ty = self.h.slots[x as usize].memo.ty & !ABS;
            if ty != 0 {
                if self.is_non_prop_type_val(ty) {
                    return Some(false);
                }
                let ts = self.h.slots[ty as usize].memo.ty & !ABS;
                if ts == 1 {
                    return Some(true);
                }
                if ts == 2 {
                    return Some(false);
                }
            }
        }
        self.proof_argument_slow_opt(x)
    }

    #[inline(always)]
    pub(crate) fn proof_argument(&mut self, x: V) -> R<bool> {
        let r = self.proof_argument_opt(x);
        self.ok_opt(r)
    }

    #[inline(never)]
    fn proof_argument_slow_opt(&mut self, x: V) -> Option<bool> {
        let ty = self.known_type_v(x);
        if ty == 0 {
            return None;
        }
        if !self.verify_active() {
            let ts = self.h.slots[ty as usize].memo.ty & !ABS;
            if ts == 1 {
                return Some(true);
            }
            if ts == 2 {
                return Some(false);
            }
        }
        if matches!(self.node(ty), Val::Sort(_)) {
            return Some(false);
        }
        self.prop_opt(ty)
    }

    #[inline]
    fn arg_pair_cost(&self, x: V, y: V, numeric_head: bool) -> u8 {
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

    #[inline(always)]
    fn eq_args_opt(&mut self, a: V, b: V) -> Option<bool> {
        self.eq_args_opt_from(a, b, 0)
    }

    #[inline(never)]
    fn eq_args_opt_from(&mut self, a: V, b: V, start_i: usize) -> Option<bool> {
        let f = self.head(a);
        let g = self.head(b);
        let (sa, n) = self.arg_span(a);
        let (sb, nb) = self.arg_span(b);
        if n != nb {
            return Some(false);
        }
        if f != g {
            match (self.node(f), self.node(g)) {
                (Val::Const(k, u), Val::Const(l, v)) if k == l => {
                    let rs = self.h.levels.same_args(u, v);
                    if !self.try_opt(rs)? {
                        return Some(false);
                    }
                }
                (Val::Proj(k, i, x), Val::Proj(l, j, y)) if k == l && i == j => {
                    if !self.eq_opt(x, y)? {
                        return Some(false);
                    }
                }
                _ => return Some(false),
            }
        }
        let prop_mask = self.head_prop_dom(f);
        let use_uf = self.transparency == crate::TransparencyMode::All && !self.verify_bypass_eq();
        let mut checked_idx = usize::MAX;
        // On stuck recursors (`NAME_FLAG_REC`, e.g. `Bool.rec` / `Nat.rec`), compare the major
        // premise BEFORE earlier minor branches so mismatches in the scrutinee refute in O(1)
        // instead of traversing nested recursive minor premises (e.g. `loop-unfolded-once-bad`).
        if n >= 2 && start_i + 1 < n {
            if let Val::Const(k, _) = self.node(f) {
                if (self.p.name_flag(k) & NAME_FLAG_REC) != 0 {
                    if let Some(DeclKind::Rec(ri)) = self.p.get(k).map(|d| d.kind) {
                        if let Some(major_pos) = self.p.recs[ri as usize].checked_major() {
                            if major_pos > start_i
                                && major_pos < n
                                && (major_pos >= 64 || (prop_mask & (1u64 << major_pos)) == 0)
                            {
                                let x = self.h.args[sa + major_pos];
                                let y = self.h.args[sb + major_pos];
                                if x != y && !(use_uf && self.h.uf_same(x, y)) {
                                    if self.proof_argument_opt(x)? {
                                        self.eq_impure = true;
                                    } else if !self.eq_opt(x, y)? {
                                        return Some(false);
                                    }
                                }
                                checked_idx = major_pos;
                            }
                        }
                    }
                }
            }
            // O(1) trailing cheap-refutation peek (handles `refute-cheap-last` without scanning
            // or sorting all arguments on every multi-arg congruence check).
            if checked_idx != n - 1 && (n > 64 || (prop_mask & (1u64 << (n - 1))) == 0) {
                let x = self.h.args[sa + n - 1];
                let y = self.h.args[sb + n - 1];
                if x != y
                    && matches!(
                        (self.node(x), self.node(y)),
                        (Val::Small(_), Val::Small(_))
                            | (Val::Small(_), Val::Big(_))
                            | (Val::Big(_), Val::Small(_))
                            | (Val::Big(_), Val::Big(_))
                    )
                {
                    if !self.eq_opt(x, y)? {
                        return Some(false);
                    }
                    checked_idx = n - 1;
                }
            }
        }
        for i in start_i..n {
            if i == checked_idx {
                continue;
            }
            let x = self.h.args[sa + i];
            let y = self.h.args[sb + i];
            if x == y || (use_uf && self.h.uf_same(x, y)) {
                continue;
            }
            if i < 64 && (prop_mask & (1u64 << i)) != 0 {
                self.eq_impure = true;
                continue;
            }
            if self.proof_argument_opt(x)? {
                self.eq_impure = true;
                continue;
            }
            if !self.eq_opt(x, y)? {
                return Some(false);
            }
        }
        Some(true)
    }

    #[cold]
    #[inline(never)]
    fn matching_projection(&mut self, field: V, original: V) -> R<Option<V>> {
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

    /// True iff `v` is syntactically inert (cannot match any intermediate `Def` head of the
    /// opposite side via `speculate`, `literal_eta`, `matching_projection`, or `Nat` arithmetic
    /// shortcuts), allowing the lazy delta loop to fast-forward the opposite side via `whnf`.
    #[inline(always)]
    fn is_inert_for_whnf(&self, v: V) -> bool {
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

    /// Run `self.whnf(v)` from inside `compare`/`eq_iter_compare`, strictly propagating
    /// any K-reduction / struct-eta / non-`All` impurity into `self.eq_impure`.
    #[inline]
    fn whnf_for_eq(&mut self, v: V) -> R<V> {
        let saved_k = self.whnf_used_k;
        self.whnf_used_k = false;
        let res = self.whnf(v);
        let used_k = self.whnf_used_k;
        self.whnf_used_k = saved_k || used_k;
        if used_k {
            self.eq_impure = true;
        }
        res
    }

    #[inline(always)]
    fn is_struct_ctor_head(&self, v: V) -> bool {
        matches!(
            self.node(self.head(v)),
            Val::Const(k, _) if (self.p.name_flag(k) & NAME_FLAG_STRUCT_CTOR) != 0
        )
    }

    #[inline(always)]
    fn is_rec_head(&self, v: V) -> bool {
        matches!(
            self.node(self.head(v)),
            Val::Const(k, _) if (self.p.name_flag(k) & NAME_FLAG_REC) != 0
        )
    }

    #[cfg(any(test, feature = "verify-caches"))]
    pub(crate) fn compare(&mut self, a: V, b: V) -> R<bool> {
        let spill_base = self.h.eq_path_spill.len();
        let r = self.compare_opt(a, b, spill_base);
        if self.h.eq_path_spill.len() != spill_base {
            self.h.eq_path_spill.truncate(spill_base);
        }
        self.ok_opt(r)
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
    fn compare_path_scan_opt(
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
    fn compare_scalar_compute_opt(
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
    fn compare_separated_opt(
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
            if self.separated(a, b) {
                return Some(true);
            }
        }
        Some(false)
    }

    /// Outlined numeric reduction step inside `compare_opt` (executed only when `na || nb`).
    /// Returns:
    /// - `None`: fatal error (stored in `self.last_err`)
    /// - `Some(0)`: continue comparison with updated `(a, b, ha, hb)`
    /// - `Some(1)`: `continue` loop immediately (`a` or `b` stepped)
    /// - `Some(2)`: disproved (`return Some(false)`)
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn compare_numeric_step_opt(
        &mut self,
        a: &mut V,
        b: &mut V,
        na: bool,
        nb: bool,
        ha: &mut Option<u32>,
        da: u32,
        hb: &mut Option<u32>,
        db: u32,
        observed: &mut bool,
    ) -> Option<u8> {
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
                            return Some(1);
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
                return Some(1);
            }
        }
        if nb && self.prim.nat_pred != 0 && matches!(self.node(*a), Val::App(_, _, 1)) {
            let rs = self.step_nat_sub_against_pred(*b, *a);
            if let Some(stepped) = self.try_opt(rs)? {
                if !self.tick_step_ok() {
                    return None;
                }
                *b = stepped;
                return Some(1);
            }
        }

        if na && !nb && hb.is_some() {
            if !self.tick_step_ok() {
                return None;
            }
            let next_b = self.delta_v_with_decl(*b, db);
            if next_b == 0 {
                return None;
            }
            *b = next_b;
            return Some(1);
        }
        if nb && !na && ha.is_some() {
            if !self.tick_step_ok() {
                return None;
            }
            let next_a = self.delta_v_with_decl(*a, da);
            if next_a == 0 {
                return None;
            }
            *a = next_a;
            return Some(1);
        }

        if na && self.is_nat_pow_app(*a) {
            let rd = self.disprove_nat_pow_eq(*a, *b);
            if self.try_opt(rd)? {
                return Some(2);
            }
        }
        if nb && self.is_nat_pow_app(*b) {
            let rd = self.disprove_nat_pow_eq(*b, *a);
            if self.try_opt(rd)? {
                return Some(2);
            }
        }

        let closed = self.top(*a) == 0 && self.top(*b) == 0;
        let try_nat_a = na
            && ((closed && self.allow_reduce_nat(*a, *b))
                || matches!(self.node(self.head(*a)), Val::Const(k, 0) if self.prim.nat_op(k) == Some(NatOp::Sub) || (self.p.v320 && k != 0 && (k == self.prim.byte_array_size || k == self.prim.byte_array_get_as_nat))));
        if try_nat_a && nb && self.is_nat_pow_app(*a) && !self.is_nat_pow_app(*b) {
            let try_nat_b_early = (closed && self.allow_reduce_nat(*b, *a))
                || matches!(self.node(self.head(*b)), Val::Const(k, 0) if self.prim.nat_op(k) == Some(NatOp::Sub) || (self.p.v320 && k != 0 && (k == self.prim.byte_array_size || k == self.prim.byte_array_get_as_nat)));
            if try_nat_b_early {
                let rn = self.reduce_nat(*b);
                match self.try_opt(rn)? {
                    NatStep::Reduced(v) if v != *b => {
                        *b = v;
                        return Some(1);
                    }
                    NatStep::DeferDelta => {
                        *hb = None;
                    }
                    NatStep::Reduced(_) | NatStep::Fallback => {}
                }
            }
        }
        if try_nat_a {
            let rn = self.reduce_nat(*a);
            match self.try_opt(rn)? {
                NatStep::Reduced(v) if v != *a => {
                    *a = v;
                    return Some(1);
                }
                NatStep::DeferDelta => {
                    *ha = None;
                }
                NatStep::Reduced(_) | NatStep::Fallback => {}
            }
        }
        let try_nat_b = nb
            && ((closed && self.allow_reduce_nat(*b, *a))
                || matches!(self.node(self.head(*b)), Val::Const(k, 0) if self.prim.nat_op(k) == Some(NatOp::Sub) || (self.p.v320 && k != 0 && (k == self.prim.byte_array_size || k == self.prim.byte_array_get_as_nat))));
        if try_nat_b {
            let rn = self.reduce_nat(*b);
            match self.try_opt(rn)? {
                NatStep::Reduced(v) if v != *b => {
                    *b = v;
                    return Some(1);
                }
                NatStep::DeferDelta => {
                    *hb = None;
                }
                NatStep::Reduced(_) | NatStep::Fallback => {}
            }
        }
        Some(0)
    }

    /// Outlined fallback for stuck non-delta terms (`expand_literal`, `v320` partial recursor
    /// eta, `struct_eta`, and `unit_like` type collapse).
    /// Returns:
    /// - `None`: fatal error (stored in `self.last_err`)
    /// - `Some(0)`: `false` (`return Some(false)`)
    /// - `Some(1)`: `true` (`return Some(true)`)
    /// - `Some(2)`: unit-like type comparison rewrite (`a = *out_a`, `b = *out_b`, reset path & continue)
    #[cold]
    #[inline(never)]
    fn compare_stuck_fallback_opt(
        &mut self,
        a: V,
        b: V,
        out_a: &mut V,
        out_b: &mut V,
    ) -> Option<u8> {
        match (self.node(a), self.node(b)) {
            (Val::Small(k), Val::App(f, sb, 1))
                if k > 0
                    && self.prim.nat_canonical
                    && self.prim.succ != 0
                    && matches!(self.node(f), Val::Const(c, 0) if c == self.prim.succ)
                    && self.decl(self.prim.succ).is_ok() =>
            {
                *out_a = self.v(Val::Small(k - 1));
                *out_b = self.h.args[sb as usize];
                return Some(3);
            }
            (Val::App(f, sa, 1), Val::Small(k))
                if k > 0
                    && self.prim.nat_canonical
                    && self.prim.succ != 0
                    && matches!(self.node(f), Val::Const(c, 0) if c == self.prim.succ)
                    && self.decl(self.prim.succ).is_ok() =>
            {
                *out_a = self.h.args[sa as usize];
                *out_b = self.v(Val::Small(k - 1));
                return Some(3);
            }
            (Val::Small(_) | Val::Big(_), _) => {
                let rx = self.expand_literal(a);
                let x = self.try_opt(rx)?;
                return if x == a {
                    Some(0)
                } else {
                    Some(u8::from(self.eq_args_opt(x, b)?))
                };
            }
            (Val::Str(_), _) if !self.p.v320 => {
                let rx = self.expand_literal(a);
                let x = self.try_opt(rx)?;
                return if x == a {
                    Some(0)
                } else {
                    Some(u8::from(self.eq_args_opt(x, b)?))
                };
            }
            (_, Val::Small(_) | Val::Big(_)) => {
                let ry = self.expand_literal(b);
                let y = self.try_opt(ry)?;
                return if y == b {
                    Some(0)
                } else {
                    Some(u8::from(self.eq_args_opt(a, y)?))
                };
            }
            (_, Val::Str(_)) if !self.p.v320 => {
                let ry = self.expand_literal(b);
                let y = self.try_opt(ry)?;
                return if y == b {
                    Some(0)
                } else {
                    Some(u8::from(self.eq_args_opt(a, y)?))
                };
            }
            _ => {}
        }

        if self.p.v320 {
            if self.is_rec_head(b) {
                let re = self.eta_expand_iota_reduce_recursor(b);
                if let Some(new_b) = self.try_opt(re)? {
                    self.eq_impure = true;
                    if self.eq_opt(a, new_b)? {
                        return Some(1);
                    }
                }
            }
            if self.is_rec_head(a) {
                let re = self.eta_expand_iota_reduce_recursor(a);
                if let Some(new_a) = self.try_opt(re)? {
                    self.eq_impure = true;
                    if self.eq_opt(new_a, b)? {
                        return Some(1);
                    }
                }
            }
        }

        if self.is_struct_ctor_head(a) {
            let rs1 = self.struct_eta(a, b);
            if self.try_opt(rs1)? {
                self.eq_impure = true;
                return Some(1);
            }
        }
        if self.is_struct_ctor_head(b) {
            let rs2 = self.struct_eta(b, a);
            if self.try_opt(rs2)? {
                self.eq_impure = true;
                return Some(1);
            }
        }

        if !self.not_unit_like_val(a) && !self.not_unit_like_val(b) {
            let ty = self.known_type_v(a);
            if ty == 0 {
                return None;
            }
            let w = self.whnf_v(ty);
            if w == 0 {
                return None;
            }
            let is_unit = if self.p.v320 {
                let ru = self.is_unit_like(w);
                self.try_opt(ru)?
            } else if let Val::Const(n, _) = self.node(self.head(w)) {
                matches!(self.structure(n), Some((_, 0)))
            } else {
                false
            };
            if is_unit {
                self.eq_impure = true;
                let t = self.known_type_v(b);
                if t == 0 {
                    return None;
                }
                *out_a = w;
                *out_b = t;
                return Some(2);
            }
        }

        Some(0)
    }

    pub(crate) fn compare_opt(&mut self, mut a: V, mut b: V, spill_base: usize) -> Option<bool> {
        let start_steps = self.steps;
        let mut proof_tested = false;
        let mut observed = false;
        let mut sep_tested = false;
        let mut spec_failed = false;
        let mut spec_skip: u32 = 0;
        let mut spec_backoff: u32 = 1;
        let mut path0: (V, V) = (0, 0);
        let mut path1: (V, V) = (0, 0);
        let mut path_len = 0usize;
        let mut path_heads_l: u64 = 0;
        let mut path_heads_r: u64 = 0;
        let mut prev_a: V = 0;
        let mut prev_b: V = 0;

        let use_uf = self.transparency == crate::TransparencyMode::All && !self.verify_bypass_eq();
        loop {
            if a == b
                || (path_len > 0
                    && ((use_uf && self.h.uf_same(a, b))
                        || path0.0 == b
                        || path0.1 == a
                        || (path_len > 1 && (path1.0 == b || path1.1 == a))
                        || (path_len > 2
                            && self.h.eq_path_spill[spill_base..spill_base + (path_len - 2)]
                                .iter()
                                .rev()
                                .any(|&(l, r)| l == b || r == a))))
            {
                return Some(true);
            }
            let mut spec_timed_out = false;
            let mut known_eq_prefix = 0usize;
            match (self.node(a), self.node(b)) {
                (Val::Sort(l), Val::Sort(r)) => {
                    let res = self.h.levels.eq(l, r);
                    return self.try_opt(res);
                }
                (Val::Pi(d, s), Val::Pi(e, t)) => return self.eq_binders_opt(d, s, e, t, true),
                (Val::Lam(d, s), Val::Lam(e, t)) => return self.eq_binders_opt(d, s, e, t, false),
                (Val::Small(i), Val::Small(j)) => return Some(i == j),
                (Val::Big(i), Val::Big(j)) => return Some(self.big(i) == self.big(j)),
                (Val::Str(i), Val::Str(j)) => {
                    return Some(self.p.strings[i as usize] == self.p.strings[j as usize]);
                }
                (Val::Bytes(i), Val::Bytes(j)) => {
                    return Some(self.p_bytes(i) == self.p_bytes(j));
                }
                (Val::App(f, sa, na), Val::App(g, sb, nb)) => {
                    if use_uf && na == nb && (f == g || self.h.uf_same(f, g)) {
                        let first_diff =
                            self.args_uf_first_diff(sa as usize, sb as usize, na as usize);
                        if first_diff == na as usize {
                            return Some(true);
                        }
                        if f == g {
                            known_eq_prefix = first_diff;
                        }
                    }
                    if f == g
                        && na == 1
                        && nb == 1
                        && self.prim.nat_canonical
                        && matches!(self.node(f), Val::Const(k, 0) if k == self.prim.succ && k != 0)
                    {
                        a = self.h.args[sa as usize];
                        b = self.h.args[sb as usize];
                        if a == b || (use_uf && self.h.uf_same(a, b)) {
                            return Some(true);
                        }
                        proof_tested = false;
                        sep_tested = false;
                        spec_failed = false;
                        spec_skip = 0;
                        spec_backoff = 1;
                        if path_len > 2 {
                            self.h.eq_path_spill.truncate(spill_base);
                        }
                        path_len = 0;
                        path_heads_l = 0;
                        path_heads_r = 0;
                        prev_a = 0;
                        prev_b = 0;
                        continue;
                    }
                    if f == g
                        && na == 1
                        && nb == 1
                        && matches!(
                            (
                                self.node(self.h.args[sa as usize]),
                                self.node(self.h.args[sb as usize])
                            ),
                            (Val::App(f2, _, 1), Val::App(g2, _, 1)) if f2 == f && g2 == f
                        )
                        && self.is_type_ctor_head(f)
                    {
                        let a0 = self.h.args[sa as usize];
                        let b0 = self.h.args[sb as usize];
                        let (na, nb, peeled) = self.peel_unary_type_ctor_chain(f, a0, b0);
                        self.steps = self.steps.saturating_add(1 + (peeled >> 8));
                        if self.steps >= self.budget {
                            return self.fail_opt(V2Error::BudgetExhausted);
                        }
                        a = na;
                        b = nb;
                        if a == b || (use_uf && self.h.uf_same(a, b)) {
                            return Some(true);
                        }
                        proof_tested = false;
                        sep_tested = false;
                        spec_failed = false;
                        spec_skip = 0;
                        spec_backoff = 1;
                        if path_len > 2 {
                            self.h.eq_path_spill.truncate(spill_base);
                        }
                        path_len = 0;
                        path_heads_l = 0;
                        path_heads_r = 0;
                        prev_a = 0;
                        prev_b = 0;
                        continue;
                    }
                    if f == g {
                        let fnode = self.node(f);
                        let fl = if let Val::Const(k, _) = fnode {
                            self.p.name_flag(k)
                        } else {
                            0
                        };
                        if (fl & (NAME_FLAG_IND | NAME_FLAG_TYPE_CTOR)) != 0 {
                            if na != nb {
                                return Some(false);
                            }
                            return self.eq_args_opt_from(a, b, known_eq_prefix);
                        }
                        if spec_skip == 0
                            && !matches!(fnode, Val::Lam(..) | Val::Let(..) | Val::Local(..))
                        {
                            if na != nb {
                                spec_failed = true;
                            } else {
                                let skip_can = !self.in_speculate
                                    && (fl
                                        & (NAME_FLAG_REC | crate::source::NAME_FLAG_DEF_TRIVIAL))
                                        == 0;
                                let steps_before = self.steps;
                                let rs =
                                    self.speculate_inner(a, b, true, known_eq_prefix, skip_can);
                                match self.try_opt(rs)? {
                                    Some(true) => return Some(true),
                                    None => {
                                        if self.steps > steps_before {
                                            spec_failed = true;
                                            spec_timed_out = true;
                                            spec_skip = spec_backoff;
                                            spec_backoff = spec_backoff.saturating_mul(2).min(1024);
                                        } else if (fl & crate::source::NAME_FLAG_DEF_TRIVIAL) == 0 {
                                            spec_failed = true;
                                        }
                                    }
                                    Some(false) => {}
                                }
                            }
                        }
                    }
                }
                (Val::Proj(n, i, x), Val::Proj(m, j, y)) if n == m && i == j => {
                    if use_uf && self.h.uf_same(x, y) {
                        return Some(true);
                    }
                    if spec_skip == 0 {
                        let steps_before = self.steps;
                        let rs = self.speculate(x, y, false);
                        match self.try_opt(rs)? {
                            Some(true) => return Some(true),
                            None => {
                                spec_failed = true;
                                if self.steps > steps_before {
                                    spec_timed_out = true;
                                    spec_skip = spec_backoff;
                                    spec_backoff = spec_backoff.saturating_mul(2).min(1024);
                                }
                            }
                            Some(false) => {}
                        }
                    }
                }
                _ => {}
            }

            if spec_timed_out {
                // Skip PathScan on the iteration that just exhausted a speculation budget.
            } else if spec_skip > 0 {
                spec_skip -= 1;
            } else if !self.in_speculate && path_len > 0 {
                let hb_head = if b != prev_b && matches!(self.node(b), Val::App(..)) {
                    self.head(b)
                } else {
                    0
                };
                let ha_head = if a != prev_a && matches!(self.node(a), Val::App(..)) {
                    self.head(a)
                } else {
                    0
                };
                let check_b = hb_head != 0 && (path_heads_l & (1u64 << (hb_head & 63))) != 0;
                let check_a = ha_head != 0 && (path_heads_r & (1u64 << (ha_head & 63))) != 0;
                if (check_b || check_a)
                    && self.compare_path_scan_opt(
                        a,
                        b,
                        spill_base,
                        path_len,
                        path0,
                        path1,
                        check_b,
                        check_a,
                        hb_head,
                        ha_head,
                        &mut spec_failed,
                        &mut spec_skip,
                        &mut spec_backoff,
                    )?
                {
                    return Some(true);
                }
            }
            prev_a = a;
            prev_b = b;
            if path_len == 0 {
                path0 = (a, b);
                path_len = 1;
                path_heads_l |= 1u64 << (self.head(a) & 63);
                path_heads_r |= 1u64 << (self.head(b) & 63);
            } else if path_len == 1 {
                path1 = (a, b);
                path_len = 2;
                path_heads_l |= 1u64 << (self.head(a) & 63);
                path_heads_r |= 1u64 << (self.head(b) & 63);
            } else if path_len < 32 {
                self.h.eq_path_spill.push((a, b));
                path_len += 1;
                path_heads_l |= 1u64 << (self.head(a) & 63);
                path_heads_r |= 1u64 << (self.head(b) & 63);
            }

            if !observed
                && !self.in_speculate
                && (self.is_scalar(a) || self.is_scalar(b))
                && self.compare_scalar_compute_opt(&mut a, &mut b, &mut observed)?
            {
                continue;
            }

            if !proof_tested && !self.not_proof_val(a) && !self.not_proof_val(b) {
                proof_tested = true;
                let t = self.known_type_v(a);
                if t == 0 {
                    return None;
                }
                if self.prop_opt(t)? {
                    self.eq_impure = true;
                    let s = self.known_type_v(b);
                    if s == 0 {
                        return None;
                    }
                    return self.eq_opt(t, s);
                }
            }

            if self.in_speculate {
                if matches!(self.node(a), Val::Proj(..)) {
                    let rm = self.matching_projection(a, b);
                    if let Some(v) = self.try_opt(rm)? {
                        b = v;
                        continue;
                    }
                }
                if matches!(self.node(b), Val::Proj(..)) {
                    let rm = self.matching_projection(b, a);
                    if let Some(v) = self.try_opt(rm)? {
                        a = v;
                        continue;
                    }
                }
            }

            let left = self.core_v(a);
            if left == 0 {
                return None;
            }
            let right = self.core_v(b);
            if right == 0 {
                return None;
            }
            if left != a || right != b {
                a = left;
                b = right;
                continue;
            }

            let (mut ha, da) = self.delta_height_decl(a);
            let (mut hb, db) = self.delta_height_decl(b);
            if ha.is_some() && self.is_struct_ctor_head(b) {
                let re = self.literal_eta(b, a);
                if self.try_opt(re)? {
                    self.eq_impure = true;
                    return Some(true);
                }
            }
            if hb.is_some() && self.is_struct_ctor_head(a) {
                let re = self.literal_eta(a, b);
                if self.try_opt(re)? {
                    self.eq_impure = true;
                    return Some(true);
                }
            }

            match (self.node(a), self.node(b)) {
                (Val::Lam(d, s), _) => {
                    self.eq_impure = true;
                    let re = self.eta(d, s, b);
                    return self.try_opt(re);
                }
                (_, Val::Lam(d, s)) => {
                    self.eq_impure = true;
                    let re = self.eta(d, s, a);
                    return self.try_opt(re);
                }
                _ => {}
            }

            if !sep_tested
                && !self.in_speculate
                && (ha.is_some() || hb.is_some())
                && (self.steps.saturating_sub(start_steps) >= 3072
                    || spec_failed
                    || (ha.is_some()
                        && hb.is_some()
                        && matches!(
                            (self.node(a), self.node(b)),
                            (Val::Const(_, 0), Val::Const(_, 0))
                        )))
                && self.compare_separated_opt(
                    a,
                    b,
                    ha,
                    hb,
                    self.steps.saturating_sub(start_steps),
                    spec_failed,
                    &mut sep_tested,
                )?
            {
                return Some(false);
            }
            let na = self.numeric(a);
            let nb = self.numeric(b);
            if na || nb {
                match self.compare_numeric_step_opt(
                    &mut a,
                    &mut b,
                    na,
                    nb,
                    &mut ha,
                    da,
                    &mut hb,
                    db,
                    &mut observed,
                )? {
                    1 => continue,
                    2 => return Some(false),
                    _ => {}
                }
            }

            if ha.is_none() && hb.is_none() && self.eq_args_opt(a, b)? {
                return Some(true);
            }
            if ha.is_some() || hb.is_some() {
                if !self.tick_step_ok() {
                    return None;
                }
                if ha.is_none() && !na && !nb && self.is_inert_for_whnf(a) {
                    let rw = self.whnf_for_eq(b);
                    let wb = self.try_opt(rw)?;
                    if wb != b {
                        b = wb;
                        continue;
                    }
                } else if hb.is_none() && !na && !nb && self.is_inert_for_whnf(b) {
                    let rw = self.whnf_for_eq(a);
                    let wa = self.try_opt(rw)?;
                    if wa != a {
                        a = wa;
                        continue;
                    }
                }
                if ha >= hb {
                    a = self.delta_v_with_decl(a, da);
                    if a == 0 {
                        return None;
                    }
                }
                if hb >= ha {
                    b = self.delta_v_with_decl(b, db);
                    if b == 0 {
                        return None;
                    }
                }
                continue;
            }

            let mut next_a = 0;
            let mut next_b = 0;
            match self.compare_stuck_fallback_opt(a, b, &mut next_a, &mut next_b)? {
                1 => return Some(true),
                2 => {
                    a = next_a;
                    b = next_b;
                    proof_tested = false;
                    observed = false;
                    spec_skip = 0;
                    spec_backoff = 1;
                    if path_len > 2 {
                        self.h.eq_path_spill.truncate(spill_base);
                    }
                    path_len = 0;
                    continue;
                }
                3 => {
                    a = next_a;
                    b = next_b;
                    if a == b || (use_uf && self.h.uf_same(a, b)) {
                        return Some(true);
                    }
                    if !self.tick_step_ok() {
                        return None;
                    }
                    proof_tested = false;
                    sep_tested = false;
                    spec_failed = false;
                    spec_skip = 0;
                    spec_backoff = 1;
                    if path_len > 2 {
                        self.h.eq_path_spill.truncate(spill_base);
                    }
                    path_len = 0;
                    path_heads_l = 0;
                    path_heads_r = 0;
                    prev_a = 0;
                    prev_b = 0;
                    continue;
                }
                _ => return Some(false),
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn eta(&mut self, domain: V, s: Scope, v: V) -> R<bool> {
        let ty = self.known_type(v)?;
        let ty = self.whnf(ty)?;
        let Val::Pi(d, _) = self.node(ty) else {
            return Ok(false);
        };
        if !self.eq(domain, d)? {
            return Ok(false);
        }
        let x = self.eigen(domain, merge(self.scope_top(s), self.top(v)));
        let a = self.inst(s, x)?;
        let b = self.app(v, x);
        self.eq(a, b)
    }

    #[cold]
    #[inline(never)]
    fn literal_eta(&mut self, v: V, x: V) -> R<bool> {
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

    /// Partial recursor eta-expansion + iota-reduction (`lean4#15374` / `3.2.0`):
    /// if `s` is a partial application of a K-like or `has_eta` structure recursor that
    /// can reduce on a neutral major, returns `Some(fun x_0 ... x_{k-1} => red)`.
    #[cold]
    #[inline(never)]
    fn eta_expand_iota_reduce_recursor(&mut self, s: V) -> R<Option<V>> {
        if !self.p.v320 {
            return Ok(None);
        }
        let head = self.head(s);
        let Val::Const(n, us) = self.node(head) else {
            return Ok(None);
        };
        if (self.p.name_flag(n) & NAME_FLAG_REC) == 0 {
            return Ok(None);
        }
        let d = self.decl(n)?;
        let DeclKind::Rec(ri) = d.kind else {
            return Ok(None);
        };
        let r = &self.p.recs[ri as usize];
        if r.rules.is_empty() {
            return Ok(None);
        }
        let Some(major) = r.checked_major() else {
            return Ok(None);
        };
        let Some(full_arity) = major.checked_add(1) else {
            return Ok(None);
        };
        let s_args_len = self.slice(s).len();
        if s_args_len > major {
            return Ok(None);
        }
        let major_ind = self.p.ctor(r.rules[0].ctor).map(|c| c.induct).unwrap_or(0);
        if !r.k && self.structure(major_ind).is_none() {
            return Ok(None);
        }
        let n_exps = full_arity - s_args_len;
        let s_ty_raw = self.known_type(s)?;
        let mut s_type = self.whnf(s_ty_raw)?;
        let mut fvars = crate::SmallArgs::new();
        for _ in 0..n_exps {
            let Val::Pi(dom, body) = self.node(s_type) else {
                return Ok(None);
            };
            let x = self.local(dom);
            fvars.push(x);
            let next_ty = self.inst(body, x)?;
            s_type = self.whnf(next_ty)?;
        }
        let full = self.apps(s, &fvars);
        match self.iota(full, d, r, us)? {
            crate::reduce::CoreStep::Continue(red) => Ok(Some(self.lams(&fvars, red))),
            crate::reduce::CoreStep::Done(_) => Ok(None),
        }
    }

    /// Iterative, memoized Lean `v4.38` (`#16896`) unit-like type recognizer:
    /// returns `true` iff `root` reduces (after peeling `Pi` arrows) to a `has_eta`
    /// structure whose every instantiated field type is either a `Prop` or itself unit-like.
    #[cold]
    #[inline(never)]
    fn is_unit_like(&mut self, root: V) -> R<bool> {
        const MAX_UNIT_LIKE_CACHE: usize = 65_536;
        let cache_ok = self.transparency == crate::TransparencyMode::All;
        if cache_ok {
            if let Some(&res) = self.h.unit_like.get(&root) {
                return Ok(res);
            }
        }
        struct Frame {
            orig: V,
            wh: V,
            ctor_ty: V,
        }
        let mut stack: Vec<Frame> = Vec::new();
        let mut visiting: rustc_hash::FxHashSet<V> = rustc_hash::FxHashSet::default();
        let mut cur_query = root;

        'dispatch: loop {
            if stack.len() as u32 + self.depth >= MAX_SEMANTIC_DEPTH {
                return Err(self.semantic_depth_exceeded());
            }
            self.tick_step()?;
            let orig = cur_query;
            let resolved: Option<bool> =
                if let Some(&res) = cache_ok.then(|| self.h.unit_like.get(&orig)).flatten() {
                    Some(res)
                } else {
                    let mut wh = self.whnf(orig)?;
                    while let Val::Pi(dom, body) = self.node(wh) {
                        self.tick_step()?;
                        let x = if (body.0 & crate::ABS) == 0 && (self.p.uses(body.0) & 1) == 0 {
                            1
                        } else {
                            self.eigen(dom, self.top(wh))
                        };
                        let next = self.inst(body, x)?;
                        wh = self.whnf(next)?;
                    }
                    if let Some(&res) = cache_ok.then(|| self.h.unit_like.get(&wh)).flatten() {
                        if self.h.unit_like.len() < MAX_UNIT_LIKE_CACHE {
                            self.h.unit_like.insert(orig, res);
                        }
                        Some(res)
                    } else if !visiting.insert(wh) {
                        Some(false)
                    } else {
                        let mut immediate: Option<bool> = None;
                        if let Val::Const(n, us) = self.node(self.head(wh)) {
                            if let Some((ctor_name, nfields)) = self.structure(n) {
                                if nfields == 0 {
                                    immediate = Some(true);
                                } else if let Some(info) = self.p.ind(n) {
                                    let (arg_start, arg_len) = self.arg_span(wh);
                                    if arg_len == info.params as usize {
                                        let mut ctor_ty = self.const_type(ctor_name, us)?;
                                        let mut ok_params = true;
                                        for pi in 0..arg_len {
                                            let p = self.h.args[arg_start + pi];
                                            let w_ct = self.whnf(ctor_ty)?;
                                            if let Val::Pi(_, s) = self.node(w_ct) {
                                                ctor_ty = self.inst(s, p)?;
                                            } else {
                                                ok_params = false;
                                                break;
                                            }
                                        }
                                        if ok_params {
                                            ctor_ty = self.whnf(ctor_ty)?;
                                            stack.push(Frame { orig, wh, ctor_ty });
                                        } else {
                                            immediate = Some(false);
                                        }
                                    } else {
                                        immediate = Some(false);
                                    }
                                } else {
                                    immediate = Some(false);
                                }
                            } else {
                                immediate = Some(false);
                            }
                        } else {
                            immediate = Some(false);
                        }
                        if let Some(res) = immediate {
                            visiting.remove(&wh);
                            if cache_ok && self.h.unit_like.len() < MAX_UNIT_LIKE_CACHE {
                                self.h.unit_like.insert(orig, res);
                                self.h.unit_like.insert(wh, res);
                            }
                        }
                        immediate
                    }
                };

            let mut child_res = resolved.unwrap_or(true);
            while let Some(mut frame) = stack.pop() {
                if !child_res {
                    visiting.remove(&frame.wh);
                    if cache_ok && self.h.unit_like.len() < MAX_UNIT_LIKE_CACHE {
                        self.h.unit_like.insert(frame.orig, false);
                        self.h.unit_like.insert(frame.wh, false);
                    }
                    continue;
                }
                while let Val::Pi(hd, s) = self.node(frame.ctor_ty) {
                    self.tick_step()?;
                    let x = if (s.0 & crate::ABS) == 0 && (self.p.uses(s.0) & 1) == 0 {
                        1
                    } else {
                        self.eigen(hd, self.top(frame.ctor_ty))
                    };
                    let next_ct = self.inst(s, x)?;
                    frame.ctor_ty = self.whnf(next_ct)?;
                    if self.prop(hd)? {
                        continue;
                    }
                    if let Some(&cached) = cache_ok.then(|| self.h.unit_like.get(&hd)).flatten() {
                        if cached {
                            continue;
                        }
                        child_res = false;
                        break;
                    }
                    stack.push(frame);
                    cur_query = hd;
                    continue 'dispatch;
                }
                visiting.remove(&frame.wh);
                if cache_ok && self.h.unit_like.len() < MAX_UNIT_LIKE_CACHE {
                    self.h.unit_like.insert(frame.orig, child_res);
                    self.h.unit_like.insert(frame.wh, child_res);
                }
            }
            return Ok(child_res);
        }
    }

    #[cold]
    #[inline(never)]
    fn struct_eta(&mut self, mut v: V, mut x: V) -> R<bool> {
        let Val::Const(n, _) = self.node(self.head(v)) else {
            return Ok(false);
        };
        let Some(c) = self.p.ctor(n) else {
            return Ok(false);
        };
        let owner = c.induct;
        if self.structure(owner).is_none() {
            return Ok(false);
        }
        let Some(num_ctor_args) = (c.params as usize).checked_add(c.fields as usize) else {
            return Ok(false);
        };
        let (mut arg_start, arg_len) = self.arg_span(v);
        if self.p.v320 {
            if arg_len > num_ctor_args {
                return Ok(false);
            }
        } else if arg_len != num_ctor_args {
            return Ok(false);
        }
        let mut t = self.known_type(v)?;
        let s = self.known_type(x)?;
        if !self.eq(t, s)? {
            return Ok(false);
        }
        if self.p.v320 && arg_len < num_ctor_args {
            let n_exps = num_ctor_args - arg_len;
            let mut fvars = crate::SmallArgs::new();
            t = self.whnf(t)?;
            for _ in 0..n_exps {
                let Val::Pi(dom, body) = self.node(t) else {
                    return Ok(false);
                };
                let fv = self.local(dom);
                fvars.push(fv);
                let next = self.inst(body, fv)?;
                t = self.whnf(next)?;
            }
            v = self.apps(v, &fvars);
            x = self.apps(x, &fvars);
            arg_start = self.arg_span(v).0;
        }
        let ctor_prop_mask = if (self.p.name_flag(n) & NAME_FLAG_HAS_PROP_DOM) != 0 {
            self.p.prop_dom(n)
        } else {
            0
        };
        for i in 0..c.fields {
            let arg_idx = c.params as usize + i as usize;
            if arg_idx < 64 && (ctor_prop_mask & (1u64 << arg_idx)) != 0 {
                self.eq_impure = true;
                continue;
            }
            let p = self.v(Val::Proj(owner, i, x));
            let field_val = self.h.args[arg_start + arg_idx];
            if !self.eq(field_val, p)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Heap-backed iterative definitional equality fallback for deep terms
    /// (`depth >= NATIVE_DEPTH_LIMIT`), guaranteeing O(1) OS stack on deep
    /// right-nested `App` chains (e.g. Church numerals), deep binders, and deep
    /// speculative congruence trials (e.g. `Nat.mul` / `BitVec` in `con-leche`).
    #[cold]
    pub(crate) fn eq_iter(&mut self, root_a: V, root_b: V) -> R<bool> {
        let saved_budget = self.budget;
        let saved_in_speculate = self.in_speculate;
        let saved_spec_depth = self.spec_depth;
        let saved_depth = self.depth;
        let res = self.with_depth_guard(|this| this.eq_iter_inner(root_a, root_b));
        if res.is_err() {
            self.budget = saved_budget;
            self.in_speculate = saved_in_speculate;
            self.spec_depth = saved_spec_depth;
            self.depth = saved_depth;
        }
        debug_assert_eq!(self.in_speculate, saved_in_speculate);
        debug_assert_eq!(self.spec_depth, saved_spec_depth);
        debug_assert_eq!(self.budget, saved_budget);
        res
    }

    #[cold]
    fn eq_iter_inner(&mut self, root_a: V, root_b: V) -> R<bool> {
        let mut stack: Vec<EqFrame> = Vec::new();
        let mut drive = EqDrive::Pair(root_a, root_b);

        loop {
            let step_res = match drive {
                EqDrive::Pair(cur_a, cur_b) => self.eq_iter_pair(&mut stack, cur_a, cur_b),
                EqDrive::Compare(cur_a, cur_b) => {
                    self.eq_iter_compare(&mut stack, cur_a, cur_b, None)
                }
                EqDrive::Resume(spec) => {
                    let a = spec.a;
                    let b = spec.b;
                    self.eq_iter_compare(&mut stack, a, b, Some(spec))
                }
                EqDrive::Deliver(res) => self.eq_iter_deliver(&mut stack, res),
                EqDrive::Done(res) => return Ok(res),
            };
            match step_res {
                Ok(next) => drive = next,
                Err(V2Error::BudgetExhausted) => {
                    let mut resumed = None;
                    while let Some(frame) = stack.pop() {
                        if let EqFrame::SpecResume(mut spec) = frame {
                            if spec.owns_budget {
                                self.in_speculate = false;
                                self.spec_depth = 0;
                                self.budget = spec.saved_budget;
                                self.depth = spec.saved_depth;
                                if self.steps >= spec.saved_budget {
                                    return Err(V2Error::BudgetExhausted);
                                }
                                self.steps = spec.saved_steps.saturating_add(256);
                                if self.steps >= spec.saved_budget {
                                    return Err(V2Error::BudgetExhausted);
                                }
                                spec.spec_skip = spec.spec_backoff;
                                spec.spec_backoff = spec.spec_backoff.saturating_mul(2).min(1024);
                                spec.stage = SpecStage::AfterPathScan;
                                resumed = Some(spec);
                                break;
                            }
                            if spec.nested_budget {
                                self.spec_depth = 1;
                                self.budget = spec.saved_budget;
                                self.depth = spec.saved_depth;
                                if self.steps >= spec.saved_budget {
                                    continue;
                                }
                                spec.spec_skip = spec.spec_backoff;
                                spec.spec_backoff = spec.spec_backoff.saturating_mul(2).min(1024);
                                spec.stage = SpecStage::AfterPathScan;
                                resumed = Some(spec);
                                break;
                            }
                        }
                    }
                    if let Some(spec) = resumed {
                        drive = EqDrive::Resume(spec);
                    } else {
                        return Err(V2Error::BudgetExhausted);
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    #[cold]
    fn eq_iter_pair(&mut self, stack: &mut Vec<EqFrame>, cur_a: V, cur_b: V) -> R<EqDrive> {
        if stack.len() as u32 + self.depth >= MAX_SEMANTIC_DEPTH {
            return Err(self.semantic_depth_exceeded());
        }
        self.steps += 1;
        if self.steps >= self.budget {
            return Err(V2Error::BudgetExhausted);
        }
        if cur_a == cur_b {
            return Ok(EqDrive::Deliver(true));
        }
        if self.verify_bypass_eq() {
            if let Some(cached) = self.verify_eq_memo_get(cur_a, cur_b) {
                return Ok(EqDrive::Deliver(cached));
            }
        } else {
            let use_uf = self.transparency == crate::TransparencyMode::All;
            if use_uf && self.h.uf_find(cur_a) == self.h.uf_find(cur_b) {
                if self.verify_active() {
                    self.verify_eq_hit(cur_a, cur_b)?;
                }
                return Ok(EqDrive::Deliver(true));
            }
            if let Some(cached) = self.h.equal.get(cur_a, cur_b) {
                if cached && self.verify_active() {
                    self.verify_eq_hit(cur_a, cur_b)?;
                }
                return Ok(EqDrive::Deliver(cached));
            }
        }
        stack.push(EqFrame::Memo { a: cur_a, b: cur_b });
        if self.steps >= 3072
            && !self.in_speculate
            && self.has_compute_budget()
            && self.top(cur_a) == 0
            && self.top(cur_b) == 0
            && matches!(
                (self.node(cur_a), self.node(cur_b)),
                (Val::Const(_, 0), Val::App(..))
                    | (Val::App(..), Val::Const(_, 0))
                    | (Val::Const(_, 0), Val::Const(_, 0))
            )
            && self.delta_height(cur_a).is_some()
            && self.delta_height(cur_b).is_some()
        {
            let t = self.known_type(cur_a)?;
            if let Val::Const(k, _) = self.node(self.head(t)) {
                if self.structure(k).is_some()
                    && self.known_type(cur_b)? == t
                    && self.separated(cur_a, cur_b)
                {
                    return Ok(EqDrive::Deliver(false));
                }
            }
        }
        Ok(EqDrive::Compare(cur_a, cur_b))
    }

    #[cold]
    fn eq_iter_compare(
        &mut self,
        stack: &mut Vec<EqFrame>,
        mut a: V,
        mut b: V,
        resumed: Option<Box<SpecResume>>,
    ) -> R<EqDrive> {
        let (
            mut proof_tested,
            mut observed,
            mut path_buf,
            mut path_len,
            mut stage,
            mut spec_skip,
            mut spec_backoff,
        ) = if let Some(state) = resumed {
            (
                state.proof_tested,
                state.observed,
                state.path_buf,
                state.path_len,
                state.stage,
                state.spec_skip,
                state.spec_backoff,
            )
        } else {
            (
                false,
                false,
                [(0u32, 0u32); 32],
                0usize,
                SpecStage::Start,
                0u32,
                1u32,
            )
        };

        let use_uf = self.transparency == crate::TransparencyMode::All && !self.verify_bypass_eq();
        loop {
            if matches!(stage, SpecStage::Start) {
                if a == b
                    || (use_uf && self.h.uf_find(a) == self.h.uf_find(b))
                    || path_buf[..path_len]
                        .iter()
                        .rev()
                        .any(|&(l, r)| l == b || r == a)
                {
                    return Ok(EqDrive::Deliver(true));
                }
                match (self.node(a), self.node(b)) {
                    (Val::Sort(l), Val::Sort(r)) => {
                        return Ok(EqDrive::Deliver(self.h.levels.eq(l, r)?));
                    }
                    (Val::Pi(d, s), Val::Pi(e, t)) | (Val::Lam(d, s), Val::Lam(e, t)) => {
                        stack.push(EqFrame::BinderDom { d, s, t });
                        return Ok(EqDrive::Pair(d, e));
                    }
                    (Val::Small(i), Val::Small(j)) => return Ok(EqDrive::Deliver(i == j)),
                    (Val::Big(i), Val::Big(j)) => {
                        return Ok(EqDrive::Deliver(self.big(i) == self.big(j)));
                    }
                    (Val::Str(i), Val::Str(j)) => {
                        return Ok(EqDrive::Deliver(
                            self.p.strings[i as usize] == self.p.strings[j as usize],
                        ));
                    }
                    (Val::Bytes(i), Val::Bytes(j)) => {
                        return Ok(EqDrive::Deliver(self.p_bytes(i) == self.p_bytes(j)));
                    }
                    (Val::App(f, sa, na), Val::App(g, sb, nb))
                        if use_uf
                            && na == nb
                            && (f == g || self.h.uf_find(f) == self.h.uf_find(g))
                            && self.args_uf_first_diff(sa as usize, sb as usize, na as usize)
                                == na as usize =>
                    {
                        return Ok(EqDrive::Deliver(true));
                    }
                    (Val::Proj(n, i, x), Val::Proj(m, j, y))
                        if n == m && i == j && use_uf && self.h.uf_find(x) == self.h.uf_find(y) =>
                    {
                        return Ok(EqDrive::Deliver(true));
                    }
                    (Val::App(f, ..), Val::App(g, ..))
                        if f == g
                            && self.prim.nat_canonical
                            && matches!(self.node(f), Val::Const(k, 0) if k == self.prim.succ && k != 0)
                            && self.slice(a).len() == 1
                            && self.slice(b).len() == 1 =>
                    {
                        a = self.slice(a)[0];
                        b = self.slice(b)[0];
                        proof_tested = false;
                        // Keep `observed` sticky across `Nat.succ` peeling (matching `compare_opt`)
                        // so open `Nat.succ^N` terms do not re-trigger `short_probe` at every layer.
                        spec_skip = 0;
                        spec_backoff = 1;
                        path_len = 0;
                        stage = SpecStage::Start;
                        continue;
                    }
                    (Val::App(f, sa, 1), Val::App(g, sb, 1))
                        if f == g
                            && matches!(
                                (
                                    self.node(self.h.args[sa as usize]),
                                    self.node(self.h.args[sb as usize])
                                ),
                                (Val::App(f2, _, 1), Val::App(g2, _, 1)) if f2 == f && g2 == f
                            )
                            && self.is_type_ctor_head(f) =>
                    {
                        let a0 = self.h.args[sa as usize];
                        let b0 = self.h.args[sb as usize];
                        let (na, nb, peeled) = self.peel_unary_type_ctor_chain(f, a0, b0);
                        self.steps = self.steps.saturating_add(1 + (peeled >> 8));
                        if self.steps >= self.budget {
                            return Err(V2Error::BudgetExhausted);
                        }
                        a = na;
                        b = nb;
                        if a == b {
                            return Ok(EqDrive::Deliver(true));
                        }
                        proof_tested = false;
                        observed = false;
                        spec_skip = 0;
                        spec_backoff = 1;
                        path_len = 0;
                        stage = SpecStage::Start;
                        continue;
                    }
                    (Val::App(f, ..), Val::App(g, ..))
                        if f == g
                            && (matches!(self.node(f), Val::Const(k, _) if (self.p.name_flag(k) & NAME_FLAG_IND) != 0)
                                || self.is_type_ctor_head(f)) =>
                    {
                        let n = self.slice(a).len();
                        if n != self.slice(b).len() {
                            return Ok(EqDrive::Deliver(false));
                        }
                        stack.push(EqFrame::Args {
                            a,
                            b,
                            next_i: 0,
                            n,
                            prop_mask: self.head_prop_dom(f),
                            fallthrough: None,
                        });
                        return Ok(EqDrive::Deliver(true));
                    }
                    (Val::App(..), Val::App(..))
                        if spec_skip == 0
                            && self.head(a) == self.head(b)
                            && !matches!(
                                self.node(self.head(a)),
                                Val::Lam(..) | Val::Let(..) | Val::Local(..)
                            )
                            && self.can_speculate_app(a, b) =>
                    {
                        let (pairs, skipped_prop) = self.collect_ordered_diff_args(a, b);
                        if skipped_prop {
                            self.eq_impure = true;
                        }
                        if pairs.is_empty() {
                            return Ok(EqDrive::Deliver(true));
                        }
                        let owns_budget = !self.in_speculate;
                        let mut nested_budget = false;
                        let saved_steps = self.steps;
                        let saved_depth = self.depth;
                        let (saved_budget, spec_budget) = if owns_budget {
                            self.begin_spec_frame()
                        } else if self.spec_depth == 1 {
                            let rem = self.budget.saturating_sub(self.steps);
                            if rem > 64 {
                                let sub_cap = rem / 2;
                                let sb = self.budget;
                                let nb = self.steps.saturating_add(sub_cap).min(sb);
                                self.budget = nb;
                                self.spec_depth = 2;
                                nested_budget = true;
                                (sb, nb)
                            } else {
                                (self.budget, self.budget)
                            }
                        } else {
                            (self.budget, self.budget)
                        };
                        stack.push(EqFrame::SpecResume(Box::new(SpecResume {
                            a,
                            b,
                            proof_tested,
                            observed,
                            path_buf,
                            path_len,
                            stage: SpecStage::AfterDirectApp,
                            spec_skip,
                            spec_backoff,
                            owns_budget,
                            nested_budget,
                            saved_steps,
                            saved_depth,
                            saved_budget,
                            spec_budget,
                        })));
                        stack.push(EqFrame::SpecArgs { pairs });
                        return Ok(EqDrive::Deliver(true));
                    }
                    _ => {}
                }
                stage = SpecStage::AfterDirectApp;
            }

            if matches!(stage, SpecStage::AfterDirectApp) {
                if !self.in_speculate && spec_skip == 0 {
                    if let (Val::Proj(n, i, x), Val::Proj(m, j, y)) = (self.node(a), self.node(b)) {
                        if n == m && i == j {
                            let saved_steps = self.steps;
                            let saved_depth = self.depth;
                            let (saved_budget, spec_budget) = self.begin_spec_frame();
                            stack.push(EqFrame::SpecResume(Box::new(SpecResume {
                                a,
                                b,
                                proof_tested,
                                observed,
                                path_buf,
                                path_len,
                                stage: SpecStage::AfterDirectProj,
                                spec_skip,
                                spec_backoff,
                                owns_budget: true,
                                nested_budget: false,
                                saved_steps,
                                saved_depth,
                                saved_budget,
                                spec_budget,
                            })));
                            return Ok(EqDrive::Pair(x, y));
                        }
                    }
                }
                stage = SpecStage::AfterDirectProj;
            }

            if matches!(stage, SpecStage::AfterDirectProj) {
                if spec_skip > 0 {
                    spec_skip -= 1;
                    stage = SpecStage::AfterPathScan;
                } else {
                    stage = SpecStage::PathScan {
                        next_idx: path_len,
                        try_right: false,
                    };
                }
            }

            if let SpecStage::PathScan {
                mut next_idx,
                mut try_right,
            } = stage
            {
                if !self.in_speculate && path_len > 0 {
                    let prev = path_buf[path_len - 1];
                    let check_b = b != prev.1 && matches!(self.node(b), Val::App(..));
                    let check_a = a != prev.0 && matches!(self.node(a), Val::App(..));
                    while next_idx > 0 && (check_b || check_a) {
                        let (l, r) = path_buf[next_idx - 1];
                        if !try_right {
                            if check_b
                                && l != a
                                && self.head(l) == self.head(b)
                                && self.can_speculate_app(l, b)
                            {
                                let (pairs, skipped_prop) = self.collect_ordered_diff_args(l, b);
                                if skipped_prop {
                                    self.eq_impure = true;
                                }
                                if pairs.is_empty() {
                                    return Ok(EqDrive::Deliver(true));
                                }
                                let saved_steps = self.steps;
                                let saved_depth = self.depth;
                                let (saved_budget, spec_budget) = self.begin_spec_frame();
                                stack.push(EqFrame::SpecResume(Box::new(SpecResume {
                                    a,
                                    b,
                                    proof_tested,
                                    observed,
                                    path_buf,
                                    path_len,
                                    stage: SpecStage::PathScan {
                                        next_idx,
                                        try_right: true,
                                    },
                                    spec_skip,
                                    spec_backoff,
                                    owns_budget: true,
                                    nested_budget: false,
                                    saved_steps,
                                    saved_depth,
                                    saved_budget,
                                    spec_budget,
                                })));
                                stack.push(EqFrame::SpecArgs { pairs });
                                return Ok(EqDrive::Deliver(true));
                            }
                            try_right = true;
                        } else {
                            if check_a
                                && r != b
                                && self.head(r) == self.head(a)
                                && self.can_speculate_app(a, r)
                            {
                                let (pairs, skipped_prop) = self.collect_ordered_diff_args(a, r);
                                if skipped_prop {
                                    self.eq_impure = true;
                                }
                                if pairs.is_empty() {
                                    return Ok(EqDrive::Deliver(true));
                                }
                                let saved_steps = self.steps;
                                let saved_depth = self.depth;
                                let (saved_budget, spec_budget) = self.begin_spec_frame();
                                stack.push(EqFrame::SpecResume(Box::new(SpecResume {
                                    a,
                                    b,
                                    proof_tested,
                                    observed,
                                    path_buf,
                                    path_len,
                                    stage: SpecStage::PathScan {
                                        next_idx: next_idx - 1,
                                        try_right: false,
                                    },
                                    spec_skip,
                                    spec_backoff,
                                    owns_budget: true,
                                    nested_budget: false,
                                    saved_steps,
                                    saved_depth,
                                    saved_budget,
                                    spec_budget,
                                })));
                                stack.push(EqFrame::SpecArgs { pairs });
                                return Ok(EqDrive::Deliver(true));
                            }
                            next_idx -= 1;
                            try_right = false;
                        }
                    }
                }
            }

            if path_len < 32 {
                path_buf[path_len] = (a, b);
                path_len += 1;
            }
            if !observed
                && !self.in_speculate
                && (self.budget == u64::MAX || self.has_compute_budget())
            {
                let candidate = |c: &Self, term: V, other: V| match c.node(term) {
                    Val::App(..) | Val::Let(..) | Val::Proj(..) => {
                        c.top(term) == 0
                            || (c.numeric(term) && matches!(c.node(other), Val::Small(_)))
                    }
                    Val::Const(k, 0) => {
                        !c.is_scalar(term) && (c.p.name_flag(k) & NAME_FLAG_DEF) != 0
                    }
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
                if self.is_scalar(a) && candidate(self, b, a) {
                    observed = true;
                    if let Some(v) = self.compute(b)? {
                        if v != b {
                            b = v;
                            stage = SpecStage::Start;
                            continue;
                        }
                    }
                } else if self.is_scalar(b) && candidate(self, a, b) {
                    observed = true;
                    if let Some(v) = self.compute(a)? {
                        if v != a {
                            a = v;
                            stage = SpecStage::Start;
                            continue;
                        }
                    }
                }
            }
            if !proof_tested && !self.not_proof_val(a) && !self.not_proof_val(b) {
                proof_tested = true;
                let ty_a = self.known_type(a)?;
                if self.prop(ty_a)? {
                    let ty_b = self.known_type(b)?;
                    a = ty_a;
                    b = ty_b;
                    proof_tested = false;
                    observed = false;
                    spec_skip = 0;
                    spec_backoff = 1;
                    path_len = 0;
                    stage = SpecStage::Start;
                    continue;
                }
            }
            if (self.delta_height(a).is_some()
                && self.is_struct_ctor_head(b)
                && self.literal_eta(b, a)?)
                || (self.delta_height(b).is_some()
                    && self.is_struct_ctor_head(a)
                    && self.literal_eta(a, b)?)
            {
                return Ok(EqDrive::Deliver(true));
            }
            if self.in_speculate {
                if let Some(v) = self.matching_projection(a, b)? {
                    b = v;
                    stage = SpecStage::Start;
                    continue;
                }
                if let Some(v) = self.matching_projection(b, a)? {
                    a = v;
                    stage = SpecStage::Start;
                    continue;
                }
            }
            let left = self.core(a)?;
            let right = self.core(b)?;
            if left != a || right != b {
                a = left;
                b = right;
                stage = SpecStage::Start;
                continue;
            }
            match (self.node(a), self.node(b)) {
                (Val::Lam(domain, s), _) => {
                    let ty = self.known_type(b)?;
                    let ty = self.whnf(ty)?;
                    let Val::Pi(d, _) = self.node(ty) else {
                        return Ok(EqDrive::Deliver(false));
                    };
                    stack.push(EqFrame::EtaDom { domain, s, v: b });
                    return Ok(EqDrive::Pair(domain, d));
                }
                (_, Val::Lam(domain, s)) => {
                    let ty = self.known_type(a)?;
                    let ty = self.whnf(ty)?;
                    let Val::Pi(d, _) = self.node(ty) else {
                        return Ok(EqDrive::Deliver(false));
                    };
                    stack.push(EqFrame::EtaDom { domain, s, v: a });
                    return Ok(EqDrive::Pair(domain, d));
                }
                _ => {}
            }
            let (mut ha, mut hb) = (self.delta_height(a), self.delta_height(b));
            let na = self.numeric(a);
            let nb = self.numeric(b);
            if (na || nb)
                && !observed
                && self.steps >= 3072
                && !self.in_speculate
                && self.has_compute_budget()
                && self.top(a) == 0
                && self.top(b) == 0
            {
                observed = true;
                if let Some(x) = self.compute(a)? {
                    if self.is_scalar(x) {
                        if let Some(y) = self.compute(b)? {
                            if self.is_scalar(y) {
                                a = x;
                                b = y;
                                stage = SpecStage::Start;
                                continue;
                            }
                        }
                    }
                }
            }
            if na && self.prim.nat_pred != 0 && matches!(self.node(b), Val::App(_, _, 1)) {
                if let Some(stepped) = self.step_nat_sub_against_pred(a, b)? {
                    self.tick_step()?;
                    a = stepped;
                    stage = SpecStage::Start;
                    continue;
                }
            }
            if nb && self.prim.nat_pred != 0 && matches!(self.node(a), Val::App(_, _, 1)) {
                if let Some(stepped) = self.step_nat_sub_against_pred(b, a)? {
                    self.tick_step()?;
                    b = stepped;
                    stage = SpecStage::Start;
                    continue;
                }
            }
            if na && !nb && hb.is_some() {
                self.tick_step()?;
                b = self.delta(b)?;
                stage = SpecStage::Start;
                continue;
            }
            if nb && !na && ha.is_some() {
                self.tick_step()?;
                a = self.delta(a)?;
                stage = SpecStage::Start;
                continue;
            }
            if (na && self.is_nat_pow_app(a) && self.disprove_nat_pow_eq(a, b)?)
                || (nb && self.is_nat_pow_app(b) && self.disprove_nat_pow_eq(b, a)?)
            {
                return Ok(EqDrive::Deliver(false));
            }
            let closed = (na || nb) && self.top(a) == 0 && self.top(b) == 0;
            let try_nat_a = na
                && ((closed && self.allow_reduce_nat(a, b))
                    || matches!(self.node(self.head(a)), Val::Const(k, 0) if self.prim.nat_op(k) == Some(NatOp::Sub) || (self.p.v320 && k != 0 && (k == self.prim.byte_array_size || k == self.prim.byte_array_get_as_nat))));
            if try_nat_a && nb && self.is_nat_pow_app(a) && !self.is_nat_pow_app(b) {
                let try_nat_b_early = (closed && self.allow_reduce_nat(b, a))
                    || matches!(self.node(self.head(b)), Val::Const(k, 0) if self.prim.nat_op(k) == Some(NatOp::Sub) || (self.p.v320 && k != 0 && (k == self.prim.byte_array_size || k == self.prim.byte_array_get_as_nat)));
                if try_nat_b_early {
                    match self.reduce_nat(b)? {
                        NatStep::Reduced(v) if v != b => {
                            b = v;
                            stage = SpecStage::Start;
                            continue;
                        }
                        NatStep::DeferDelta => {
                            hb = None;
                        }
                        NatStep::Reduced(_) | NatStep::Fallback => {}
                    }
                }
            }
            if try_nat_a {
                match self.reduce_nat(a)? {
                    NatStep::Reduced(v) if v != a => {
                        a = v;
                        stage = SpecStage::Start;
                        continue;
                    }
                    NatStep::DeferDelta => {
                        ha = None;
                    }
                    NatStep::Reduced(_) | NatStep::Fallback => {}
                }
            }
            let try_nat_b = nb
                && ((closed && self.allow_reduce_nat(b, a))
                    || matches!(self.node(self.head(b)), Val::Const(k, 0) if self.prim.nat_op(k) == Some(NatOp::Sub) || (self.p.v320 && k != 0 && (k == self.prim.byte_array_size || k == self.prim.byte_array_get_as_nat))));
            if try_nat_b {
                match self.reduce_nat(b)? {
                    NatStep::Reduced(v) if v != b => {
                        b = v;
                        stage = SpecStage::Start;
                        continue;
                    }
                    NatStep::DeferDelta => {
                        hb = None;
                    }
                    NatStep::Reduced(_) | NatStep::Fallback => {}
                }
            }
            if ha.is_some() || hb.is_some() {
                self.tick_step()?;
                if ha.is_none() && !na && !nb && self.is_inert_for_whnf(a) {
                    let wb = self.whnf_for_eq(b)?;
                    if wb != b {
                        b = wb;
                        stage = SpecStage::Start;
                        continue;
                    }
                } else if hb.is_none() && !na && !nb && self.is_inert_for_whnf(b) {
                    let wa = self.whnf_for_eq(a)?;
                    if wa != a {
                        a = wa;
                        stage = SpecStage::Start;
                        continue;
                    }
                }
                if ha >= hb {
                    a = self.delta(a)?;
                }
                if hb >= ha {
                    b = self.delta(b)?;
                }
                stage = SpecStage::Start;
                continue;
            }
            // Both non-delta: try `eq_args(a, b)` with fallthrough to literal/struct_eta/unit.
            let f = self.head(a);
            let g = self.head(b);
            let n = self.slice(a).len();
            let heads_can_match = if n != self.slice(b).len() {
                None
            } else if f == g {
                Some(None)
            } else {
                match (self.node(f), self.node(g)) {
                    (Val::Const(k, u), Val::Const(l, v))
                        if k == l && self.h.levels.same_args(u, v)? =>
                    {
                        Some(None)
                    }
                    (Val::Proj(k, i, x), Val::Proj(l, j, y)) if k == l && i == j => {
                        Some(Some((x, y)))
                    }
                    _ => None,
                }
            };
            if let Some(proj_head_pair) = heads_can_match {
                stack.push(EqFrame::Args {
                    a,
                    b,
                    next_i: 0,
                    n,
                    prop_mask: self.head_prop_dom(f),
                    fallthrough: Some((a, b)),
                });
                if let Some((px, py)) = proj_head_pair {
                    return Ok(EqDrive::Pair(px, py));
                }
                return Ok(EqDrive::Deliver(true));
            }
            // Iterative `Val::Small(k)` vs `Nat.succ y` peel in-place (parity with `compare_opt`):
            // avoids pushing 2 frames per layer on `stack` and keeps `observed` sticky.
            match (self.node(a), self.node(b)) {
                (Val::Small(k), Val::App(f, sb, 1))
                    if k > 0
                        && self.prim.nat_canonical
                        && self.prim.succ != 0
                        && matches!(self.node(f), Val::Const(c, 0) if c == self.prim.succ)
                        && self.decl(self.prim.succ).is_ok() =>
                {
                    a = self.v(Val::Small(k - 1));
                    b = self.h.args[sb as usize];
                    if a == b || (use_uf && self.h.uf_find(a) == self.h.uf_find(b)) {
                        return Ok(EqDrive::Deliver(true));
                    }
                    self.tick_step()?;
                    proof_tested = false;
                    spec_skip = 0;
                    spec_backoff = 1;
                    path_len = 0;
                    stage = SpecStage::Start;
                    continue;
                }
                (Val::App(f, sa, 1), Val::Small(k))
                    if k > 0
                        && self.prim.nat_canonical
                        && self.prim.succ != 0
                        && matches!(self.node(f), Val::Const(c, 0) if c == self.prim.succ)
                        && self.decl(self.prim.succ).is_ok() =>
                {
                    a = self.h.args[sa as usize];
                    b = self.v(Val::Small(k - 1));
                    if a == b || (use_uf && self.h.uf_find(a) == self.h.uf_find(b)) {
                        return Ok(EqDrive::Deliver(true));
                    }
                    self.tick_step()?;
                    proof_tested = false;
                    spec_skip = 0;
                    spec_backoff = 1;
                    path_len = 0;
                    stage = SpecStage::Start;
                    continue;
                }
                _ => {}
            }
            // Fall straight through to literal expansion / struct_eta / unit check.
            if let Some((na, nb)) = self.iter_post_args_fallback(a, b, stack)? {
                return Ok(EqDrive::Pair(na, nb));
            }
            return Ok(EqDrive::Deliver(false));
        }
    }

    #[cold]
    fn eq_iter_deliver(&mut self, stack: &mut Vec<EqFrame>, mut result: bool) -> R<EqDrive> {
        while let Some(frame) = stack.pop() {
            match frame {
                EqFrame::Memo { a, b } => {
                    if self.verify_bypass_eq() {
                        self.verify_eq_memo_put(a, b, result);
                    } else {
                        // Deep iterative `eq_iter` always records into pairwise `equal` rather than
                        // `uf_parent` (conservative: avoids tracking per-frame purity on deep stacks).
                        self.h.equal.put(a, b, result);
                    }
                }
                EqFrame::SpecResume(mut spec) => {
                    if spec.owns_budget {
                        let expired = self.steps >= spec.spec_budget;
                        self.in_speculate = false;
                        self.spec_depth = 0;
                        self.budget = spec.saved_budget;
                        self.depth = spec.saved_depth;
                        if self.steps >= spec.saved_budget {
                            return Err(V2Error::BudgetExhausted);
                        }
                        if result && !expired {
                            result = true;
                            continue;
                        }
                        if expired {
                            self.steps = spec.saved_steps.saturating_add(256);
                            if self.steps >= spec.saved_budget {
                                return Err(V2Error::BudgetExhausted);
                            }
                            spec.spec_skip = spec.spec_backoff;
                            spec.spec_backoff = spec.spec_backoff.saturating_mul(2).min(1024);
                            spec.stage = SpecStage::AfterPathScan;
                        }
                        return Ok(EqDrive::Resume(spec));
                    }
                    if spec.nested_budget {
                        let expired = self.steps >= spec.spec_budget;
                        self.spec_depth = 1;
                        self.budget = spec.saved_budget;
                        self.depth = spec.saved_depth;
                        if self.steps >= spec.saved_budget {
                            return Err(V2Error::BudgetExhausted);
                        }
                        if result && !expired {
                            result = true;
                            continue;
                        }
                        if expired {
                            spec.spec_skip = spec.spec_backoff;
                            spec.spec_backoff = spec.spec_backoff.saturating_mul(2).min(1024);
                            spec.stage = SpecStage::AfterPathScan;
                        }
                        return Ok(EqDrive::Resume(spec));
                    }
                    if result {
                        continue;
                    }
                    return Ok(EqDrive::Resume(spec));
                }
                EqFrame::SpecArgs { mut pairs } => {
                    if !result {
                        continue;
                    }
                    while let Some((x, y)) = pairs.pop() {
                        if x == y || self.proof_argument(x)? {
                            continue;
                        }
                        stack.push(EqFrame::SpecArgs { pairs });
                        return Ok(EqDrive::Pair(x, y));
                    }
                    result = true;
                }
                EqFrame::Args {
                    a,
                    b,
                    mut next_i,
                    n,
                    prop_mask,
                    fallthrough,
                } => {
                    if !result {
                        if let Some((fa, fb)) = fallthrough {
                            if let Some((na, nb)) = self.iter_post_args_fallback(fa, fb, stack)? {
                                return Ok(EqDrive::Pair(na, nb));
                            }
                        }
                        result = false;
                        continue;
                    }
                    while next_i < n {
                        let idx = next_i;
                        let x = self.slice(a)[idx];
                        let y = self.slice(b)[idx];
                        next_i += 1;
                        if x == y {
                            continue;
                        }
                        if idx < 64 && (prop_mask & (1u64 << idx)) != 0 {
                            self.eq_impure = true;
                            continue;
                        }
                        if self.proof_argument(x)? {
                            self.eq_impure = true;
                            continue;
                        }
                        stack.push(EqFrame::Args {
                            a,
                            b,
                            next_i,
                            n,
                            prop_mask,
                            fallthrough,
                        });
                        return Ok(EqDrive::Pair(x, y));
                    }
                    result = true;
                }
                EqFrame::BinderDom { d, s, t } => {
                    if !result {
                        result = false;
                        continue;
                    }
                    let x = self.eigen(d, merge(self.scope_top(s), self.scope_top(t)));
                    let na = self.inst(s, x)?;
                    let nb = self.inst(t, x)?;
                    return Ok(EqDrive::Pair(na, nb));
                }
                EqFrame::EtaDom { domain, s, v } => {
                    if !result {
                        result = false;
                        continue;
                    }
                    let x = self.eigen(domain, merge(self.scope_top(s), self.top(v)));
                    let na = self.inst(s, x)?;
                    let nb = self.app(v, x);
                    return Ok(EqDrive::Pair(na, nb));
                }
                EqFrame::StructEtaFields {
                    owner,
                    params,
                    nfields,
                    mut next_i,
                    prop_mask,
                    v,
                    x,
                    fallback_swap,
                } => {
                    if !result {
                        if let Some((sa, sb)) = fallback_swap {
                            stack.push(EqFrame::AfterStructEtaFirst { a: sa, b: sb });
                        }
                        result = false;
                        continue;
                    }
                    while next_i < nfields {
                        let arg_idx = params as usize + next_i as usize;
                        if arg_idx < 64 && (prop_mask & (1u64 << arg_idx)) != 0 {
                            self.eq_impure = true;
                            next_i += 1;
                            continue;
                        }
                        let arg_i = self.slice(v)[arg_idx];
                        let proj_i = self.v(Val::Proj(owner, next_i, x));
                        stack.push(EqFrame::StructEtaFields {
                            owner,
                            params,
                            nfields,
                            next_i: next_i + 1,
                            prop_mask,
                            v,
                            x,
                            fallback_swap,
                        });
                        return Ok(EqDrive::Pair(arg_i, proj_i));
                    }
                    result = true;
                }
                EqFrame::AfterRecEtaFirst { a, b } => {
                    if result {
                        continue;
                    }
                    if let Some(new_a) = self.eta_expand_iota_reduce_recursor(a)? {
                        stack.push(EqFrame::AfterRecEtaSecond { a, b });
                        return Ok(EqDrive::Pair(new_a, b));
                    }
                    if let Some((na, nb)) = self.iter_post_rec_eta_fallback(a, b, stack)? {
                        return Ok(EqDrive::Pair(na, nb));
                    }
                    result = false;
                }
                EqFrame::AfterRecEtaSecond { a, b } => {
                    if result {
                        continue;
                    }
                    if let Some((na, nb)) = self.iter_post_rec_eta_fallback(a, b, stack)? {
                        return Ok(EqDrive::Pair(na, nb));
                    }
                    result = false;
                }
                EqFrame::AfterStructEtaFirst { a, b } => {
                    if result {
                        continue;
                    }
                    if let Some((na, nb)) = self.iter_try_struct_eta(b, a, None, stack, true)? {
                        return Ok(EqDrive::Pair(na, nb));
                    }
                    if let Some((w, t)) = self.iter_unit_struct_pair(a, b)? {
                        return Ok(EqDrive::Pair(w, t));
                    }
                    result = false;
                }
                EqFrame::AfterStructEtaSecond { a, b } => {
                    if result {
                        continue;
                    }
                    if let Some((w, t)) = self.iter_unit_struct_pair(a, b)? {
                        return Ok(EqDrive::Pair(w, t));
                    }
                    result = false;
                }
            }
        }
        Ok(EqDrive::Done(result))
    }

    fn iter_post_args_fallback(
        &mut self,
        a: V,
        b: V,
        stack: &mut Vec<EqFrame>,
    ) -> R<Option<(V, V)>> {
        match (self.node(a), self.node(b)) {
            (Val::Small(_) | Val::Big(_), _) => {
                let x = self.expand_literal(a)?;
                if x == a {
                    return Ok(None);
                }
                return self.iter_push_strict_eq_args(x, b, stack);
            }
            (Val::Str(_), _) if !self.p.v320 => {
                let x = self.expand_literal(a)?;
                if x == a {
                    return Ok(None);
                }
                return self.iter_push_strict_eq_args(x, b, stack);
            }
            (_, Val::Small(_) | Val::Big(_)) => {
                let y = self.expand_literal(b)?;
                if y == b {
                    return Ok(None);
                }
                return self.iter_push_strict_eq_args(a, y, stack);
            }
            (_, Val::Str(_)) if !self.p.v320 => {
                let y = self.expand_literal(b)?;
                if y == b {
                    return Ok(None);
                }
                return self.iter_push_strict_eq_args(a, y, stack);
            }
            _ => {}
        }
        if self.p.v320 {
            if let Some(new_b) = self.eta_expand_iota_reduce_recursor(b)? {
                stack.push(EqFrame::AfterRecEtaFirst { a, b });
                return Ok(Some((a, new_b)));
            }
            if let Some(new_a) = self.eta_expand_iota_reduce_recursor(a)? {
                stack.push(EqFrame::AfterRecEtaSecond { a, b });
                return Ok(Some((new_a, b)));
            }
        }
        self.iter_post_rec_eta_fallback(a, b, stack)
    }

    fn iter_post_rec_eta_fallback(
        &mut self,
        a: V,
        b: V,
        stack: &mut Vec<EqFrame>,
    ) -> R<Option<(V, V)>> {
        if let Some(pair) = self.iter_try_struct_eta(a, b, Some((a, b)), stack, false)? {
            return Ok(Some(pair));
        }
        if let Some(pair) = self.iter_try_struct_eta(b, a, None, stack, true)? {
            return Ok(Some(pair));
        }
        self.iter_unit_struct_pair(a, b)
    }

    fn iter_push_strict_eq_args(
        &mut self,
        a: V,
        b: V,
        stack: &mut Vec<EqFrame>,
    ) -> R<Option<(V, V)>> {
        let f = self.head(a);
        let g = self.head(b);
        let n = self.slice(a).len();
        if n != self.slice(b).len() {
            return Ok(None);
        }
        if f != g {
            match (self.node(f), self.node(g)) {
                (Val::Const(k, u), Val::Const(l, v))
                    if k == l && self.h.levels.same_args(u, v)? => {}
                (Val::Proj(k, i, x), Val::Proj(l, j, y)) if k == l && i == j => {
                    stack.push(EqFrame::Args {
                        a,
                        b,
                        next_i: 0,
                        n,
                        prop_mask: 0,
                        fallthrough: None,
                    });
                    return Ok(Some((x, y)));
                }
                _ => return Ok(None),
            }
        }
        let prop_mask = self.head_prop_dom(f);
        for i in 0..n {
            let x = self.slice(a)[i];
            let y = self.slice(b)[i];
            if x == y {
                continue;
            }
            if i < 64 && (prop_mask & (1u64 << i)) != 0 {
                self.eq_impure = true;
                continue;
            }
            if self.proof_argument(x)? {
                self.eq_impure = true;
                continue;
            }
            stack.push(EqFrame::Args {
                a,
                b,
                next_i: i + 1,
                n,
                prop_mask,
                fallthrough: None,
            });
            return Ok(Some((x, y)));
        }
        // All arguments already matched: push a trivially-true self-pair so caller sees `true`.
        Ok(Some((a, a)))
    }

    fn iter_try_struct_eta(
        &mut self,
        v: V,
        x: V,
        first_fallback: Option<(V, V)>,
        stack: &mut Vec<EqFrame>,
        is_second: bool,
    ) -> R<Option<(V, V)>> {
        let Val::Const(n, _) = self.node(self.head(v)) else {
            return Ok(None);
        };
        let Some(c) = self.p.ctor(n) else {
            return Ok(None);
        };
        let owner = c.induct;
        let Some(num_ctor_args) = (c.params as usize).checked_add(c.fields as usize) else {
            return Ok(None);
        };
        let arg_len = self.slice(v).len();
        if self.structure(owner).is_none() {
            return Ok(None);
        }
        if self.p.v320 {
            if arg_len > num_ctor_args {
                return Ok(None);
            }
        } else if arg_len != num_ctor_args {
            return Ok(None);
        }
        let t = self.known_type(v)?;
        let s = self.known_type(x)?;
        let (v_full, x_full) = if self.p.v320 && arg_len < num_ctor_args {
            let n_exps = num_ctor_args - arg_len;
            let mut cur_t = self.whnf(t)?;
            let mut fvars = crate::SmallArgs::new();
            for _ in 0..n_exps {
                let Val::Pi(dom, body) = self.node(cur_t) else {
                    return Ok(None);
                };
                let fv = self.local(dom);
                fvars.push(fv);
                let next = self.inst(body, fv)?;
                cur_t = self.whnf(next)?;
            }
            (self.apps(v, &fvars), self.apps(x, &fvars))
        } else {
            (v, x)
        };
        if is_second {
            stack.push(EqFrame::AfterStructEtaSecond { a: x, b: v });
        }
        let prop_mask = if (self.p.name_flag(n) & NAME_FLAG_HAS_PROP_DOM) != 0 {
            self.p.prop_dom(n)
        } else {
            0
        };
        stack.push(EqFrame::StructEtaFields {
            owner,
            params: c.params,
            nfields: c.fields,
            next_i: 0,
            prop_mask,
            v: v_full,
            x: x_full,
            fallback_swap: first_fallback,
        });
        Ok(Some((t, s)))
    }

    fn iter_unit_struct_pair(&mut self, a: V, b: V) -> R<Option<(V, V)>> {
        if self.not_unit_like_val(a) || self.not_unit_like_val(b) {
            return Ok(None);
        }
        let ty = self.known_type(a)?;
        let w = self.whnf(ty)?;
        let is_unit = if self.p.v320 {
            self.is_unit_like(w)?
        } else if let Val::Const(n, _) = self.node(self.head(w)) {
            matches!(self.structure(n), Some((_, 0)))
        } else {
            false
        };
        if is_unit {
            let t = self.known_type(b)?;
            return Ok(Some((w, t)));
        }
        Ok(None)
    }
}

#[derive(Clone, Copy)]
enum SpecStage {
    Start,
    AfterDirectApp,
    AfterDirectProj,
    PathScan { next_idx: usize, try_right: bool },
    AfterPathScan,
}

struct SpecResume {
    a: V,
    b: V,
    proof_tested: bool,
    observed: bool,
    path_buf: [(V, V); 32],
    path_len: usize,
    stage: SpecStage,
    spec_skip: u32,
    spec_backoff: u32,
    owns_budget: bool,
    nested_budget: bool,
    saved_steps: u64,
    saved_depth: u32,
    saved_budget: u64,
    spec_budget: u64,
}

enum EqDrive {
    Pair(V, V),
    Compare(V, V),
    Resume(Box<SpecResume>),
    Deliver(bool),
    Done(bool),
}

enum EqFrame {
    Memo {
        a: V,
        b: V,
    },
    SpecResume(Box<SpecResume>),
    SpecArgs {
        pairs: Vec<(V, V)>,
    },
    Args {
        a: V,
        b: V,
        next_i: usize,
        n: usize,
        prop_mask: u64,
        fallthrough: Option<(V, V)>,
    },
    BinderDom {
        d: V,
        s: Scope,
        t: Scope,
    },
    EtaDom {
        domain: V,
        s: Scope,
        v: V,
    },
    StructEtaFields {
        owner: crate::source::Name,
        params: u32,
        nfields: u32,
        next_i: u32,
        prop_mask: u64,
        v: V,
        x: V,
        fallback_swap: Option<(V, V)>,
    },
    AfterRecEtaFirst {
        a: V,
        b: V,
    },
    AfterRecEtaSecond {
        a: V,
        b: V,
    },
    AfterStructEtaFirst {
        a: V,
        b: V,
    },
    AfterStructEtaSecond {
        a: V,
        b: V,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::GlobalArena;
    use crate::compute::SharedNaturals;
    use crate::nat::Primitives;
    use crate::source::OwnedProgram;
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, KernelOutcome, LevelId,
        LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };
    use crate::{CheckPolicy, MAX_NATIVE_OS_DEPTH};

    fn mk_wrap_arena() -> (GlobalArena, NameId, NameId, NameId, NameId, NameId, NameId) {
        let mut a = GlobalArena::new();
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(LevelNode::Param(nu));
        let su = a.intern_sort(lu);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);
        let nw = a.intern_name_str(NameId::ANONYMOUS, "Wrap");
        let nmk = a.intern_name_str(nw, "mk");
        let nrec = a.intern_name_str(nw, "rec");
        let cw = a.intern_const(nw, &[]);
        let cmk = a.intern_const(nmk, &[]);
        let ind_ty = a.intern_forall(nx, type0, type0, BinderInfo::Default);
        let w_b1 = a.intern_app(cw, b1);
        let mk_ty = {
            let t = a.intern_forall(nx, b0, w_b1, BinderInfo::Default);
            a.intern_forall(nx, type0, t, BinderInfo::Default)
        };
        let w_b0 = a.intern_app(cw, b0);
        let mot_ty = a.intern_forall(nx, w_b0, su, BinderInfo::Default);
        let mk_b2_b0 = {
            let t = a.intern_app(cmk, b2);
            a.intern_app(t, b0)
        };
        let min_ret = a.intern_app(b1, mk_b2_b0);
        let min_ty = a.intern_forall(nx, b1, min_ret, BinderInfo::Default);
        let w_b2 = a.intern_app(cw, b2);
        let rec_ret = a.intern_app(b2, b0);
        let rec_ty = {
            let t = a.intern_forall(nx, w_b2, rec_ret, BinderInfo::Default);
            let t = a.intern_forall(nx, min_ty, t, BinderInfo::Default);
            let t = a.intern_forall(nx, mot_ty, t, BinderInfo::Default);
            a.intern_forall(nx, type0, t, BinderInfo::Default)
        };
        let rhs_body = a.intern_app(b1, b0);
        let rhs = {
            let t = a.intern_lam(nx, b2, rhs_body, BinderInfo::Default);
            let t = a.intern_lam(nx, min_ty, t, BinderInfo::Default);
            let t = a.intern_lam(nx, mot_ty, t, BinderInfo::Default);
            a.intern_lam(nx, type0, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nw,
                level_params: Box::new([]),
                ty: ind_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([nw]),
                ctors: Box::new([nmk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: nmk,
                level_params: Box::new([]),
                ty: mk_ty,
                indep_ind: nw,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: nrec,
                level_params: Box::new([nu]),
                ty: rec_ty,
                all: Box::new([nw]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: nmk,
                    nfields: 1,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let na = a.intern_name_str(NameId::ANONYMOUS, "A");
        let nb = a.intern_name_str(NameId::ANONYMOUS, "B");
        let nwa = a.intern_name_str(NameId::ANONYMOUS, "wa");
        let nwb = a.intern_name_str(NameId::ANONYMOUS, "wb");
        let ea = a.intern_const(na, &[]);
        let eb = a.intern_const(nb, &[]);
        let ty_wa = a.intern_app(cw, ea);
        let ty_wb = a.intern_app(cw, eb);
        a.push_decl(Decl::Axiom {
            name: na,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nb,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nwa,
            level_params: Box::new([]),
            ty: ty_wa,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nwb,
            level_params: Box::new([]),
            ty: ty_wb,
            is_unsafe: false,
        });
        a.finalize_readonly();
        (a, nw, nmk, na, nb, nwa, nwb)
    }

    #[test]
    fn struct_eta_accepts_same_type() {
        let (a, nw, nmk, na, _nb, nwa, _nwb) = mk_wrap_arena();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;
        let vmk = c.v(Val::Const(nmk.0, 0));
        let va = c.v(Val::Const(na.0, 0));
        let vwa = c.v(Val::Const(nwa.0, 0));
        let p0 = c.v(Val::Proj(nw.0, 0, vwa));
        let reconstructed = c.apps(vmk, &[va, p0]);
        assert!(c.struct_eta(reconstructed, vwa).unwrap());
    }

    #[test]
    fn struct_eta_rejects_mismatched_types() {
        let (a, nw, nmk, na, _nb, _nwa, nwb) = mk_wrap_arena();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;
        let vmk = c.v(Val::Const(nmk.0, 0));
        let va = c.v(Val::Const(na.0, 0));
        let vwb = c.v(Val::Const(nwb.0, 0));
        let p0 = c.v(Val::Proj(nw.0, 0, vwb));
        // `Wrap.mk A (Wrap.0 wb)` has type `Wrap A`, while `wb` has type `Wrap B`.
        let mismatched = c.apps(vmk, &[va, p0]);
        assert!(
            !c.struct_eta(mismatched, vwb).unwrap(),
            "struct_eta must reject mismatched structure types"
        );
    }

    #[test]
    fn same_syntax_accepts_equal_const_levels() {
        let mut a = GlobalArena::new();
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let nfoo = a.intern_name_str(NameId::ANONYMOUS, "Foo");
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        let u = c.h.levels.param(nu.0);
        let u0 = c.h.levels.max(u, 0);
        let l1 = c.h.levels.lists.intern(&[u]);
        let l2 = c.h.levels.lists.intern(&[u0]);
        let c1 = c.v(Val::Const(nfoo.0, l1));
        let c2 = c.v(Val::Const(nfoo.0, l2));
        assert!(c.same_syntax(c1, c2).unwrap());
    }

    #[test]
    fn same_syntax_rejects_mismatched_const_levels() {
        let mut a = GlobalArena::new();
        let nfoo = a.intern_name_str(NameId::ANONYMOUS, "Foo");
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        let zero = 0;
        let one = c.h.levels.succ(0);
        let l0 = c.h.levels.lists.intern(&[zero]);
        let l1 = c.h.levels.lists.intern(&[one]);
        let c0 = c.v(Val::Const(nfoo.0, l0));
        let c1 = c.v(Val::Const(nfoo.0, l1));
        assert!(
            !c.same_syntax(c0, c1).unwrap(),
            "same_syntax must reject Val::Const with distinct universe arguments"
        );
    }

    #[test]
    fn same_syntax_does_not_capture_abs_binder() {
        let mut a = GlobalArena::new();
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        let prop = c.v(Val::Sort(0));
        let y = c.local(prop);
        let z = c.local(prop);

        // `fun y => y` vs `fun z => y` (free `y`!): MUST NOT conflate bound `y` with free `y`!
        let lam_id_y = c.abstract_lam(y, y);
        let lam_const_y = c.abstract_lam(z, y);
        let lam_id_z = c.abstract_lam(z, z);
        assert!(
            !c.same_syntax(lam_id_y, lam_const_y).unwrap(),
            "same_syntax must not capture free y in RHS when LHS binds y"
        );
        assert!(
            !c.same_syntax(lam_const_y, lam_id_y).unwrap(),
            "same_syntax must not capture free y in LHS when RHS binds y"
        );
        assert!(
            c.same_syntax(lam_id_y, lam_id_z).unwrap(),
            "alpha-equivalent ABS lambdas must remain equal under same_syntax"
        );

        // Same capture test for dependent `Pi`: `(y : Prop) -> y` vs `(z : Prop) -> y`.
        let pi_id_y = c.abstract_pi(y, y);
        let pi_const_y = c.abstract_pi(z, y);
        let pi_id_z = c.abstract_pi(z, z);
        assert!(!c.same_syntax(pi_id_y, pi_const_y).unwrap());
        assert!(!c.same_syntax(pi_const_y, pi_id_y).unwrap());
        assert!(c.same_syntax(pi_id_y, pi_id_z).unwrap());
    }

    fn mk_chain_arena(len: u32) -> (GlobalArena, NameId, NameId, NameId, NameId) {
        let mut a = GlobalArena::new();
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let nt = a.intern_name_str(NameId::ANONYMOUS, "T");
        let nc0 = a.intern_name_str(NameId::ANONYMOUS, "c0");
        let nc1 = a.intern_name_str(NameId::ANONYMOUS, "c1");
        let nconst_inner = a.intern_name_str(NameId::ANONYMOUS, "const_c0_inner");
        let nconst = a.intern_name_str(NameId::ANONYMOUS, "const_c0");
        let et = a.intern_const(nt, &[]);
        let ec0 = a.intern_const(nc0, &[]);
        let econst_inner = a.intern_const(nconst_inner, &[]);
        let b0 = a.intern_bvar(0);
        let t_to_t = a.intern_forall(nx, et, et, BinderInfo::Default);
        let const_inner_body = a.intern_lam(nx, et, ec0, BinderInfo::Default);
        // Non-trivial 1-hop wrapper `fun x => const_c0_inner x` so `can_speculate_app` still
        // enters speculation on `const_c0` (unlike `NAME_FLAG_DEF_TRIVIAL` direct constants).
        let wrap_app = a.intern_app(econst_inner, b0);
        let const_body = a.intern_lam(nx, et, wrap_app, BinderInfo::Default);
        a.push_decl(Decl::Axiom {
            name: nt,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nc0,
            level_params: Box::new([]),
            ty: et,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nc1,
            level_params: Box::new([]),
            ty: et,
            is_unsafe: false,
        });
        a.push_decl(Decl::Definition {
            name: nconst_inner,
            level_params: Box::new([]),
            ty: t_to_t,
            val: const_inner_body,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nconst_inner]),
        });
        a.push_decl(Decl::Definition {
            name: nconst,
            level_params: Box::new([]),
            ty: t_to_t,
            val: const_body,
            hints: ReducibilityHints::Regular(2),
            safety: DefinitionSafety::Safe,
            all: Box::new([nconst]),
        });
        let mut prev_name = nc0;
        let mut prev_expr = ec0;
        for i in 0..len {
            let nm = a.intern_name_str(NameId::ANONYMOUS, &format!("d_{i}"));
            a.push_decl(Decl::Definition {
                name: nm,
                level_params: Box::new([]),
                ty: et,
                val: prev_expr,
                hints: ReducibilityHints::Regular(i + 2),
                safety: DefinitionSafety::Safe,
                all: Box::new([nm]),
            });
            prev_name = nm;
            prev_expr = a.intern_const(nm, &[]);
        }
        a.finalize_readonly();
        (a, nc0, nc1, nconst, prev_name)
    }

    #[test]
    fn in_speculate_split_from_finite_budget_and_depth_errors() {
        let mut a = GlobalArena::new();
        let nfoo = a.intern_name_str(NameId::ANONYMOUS, "Foo");
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        assert!(!c.in_speculate);
        assert_eq!(c.budget, u64::MAX);

        c.budget = u64::MAX - 1;
        assert!(!c.in_speculate);
        assert!(matches!(
            c.semantic_depth_exceeded().into_outcome(),
            KernelOutcome::Declined(msg) if msg.contains("recursion depth")
        ));

        c.depth = MAX_NATIVE_OS_DEPTH;
        let err = c.start().unwrap_err();
        assert!(matches!(
            err.into_outcome(),
            KernelOutcome::Declined(msg) if msg.contains("recursion depth")
        ));

        // Only `in_speculate == true` maps depth limits to `BudgetExhausted`.
        c.in_speculate = true;
        assert!(matches!(
            c.semantic_depth_exceeded(),
            V2Error::BudgetExhausted
        ));
        assert!(matches!(c.start(), Err(V2Error::BudgetExhausted)));
        c.in_speculate = false;
        c.depth = 0;

        // `begin_spec_frame` clamps via `saturating_add` without overflowing `u64::MAX`.
        c.steps = u64::MAX - 5;
        c.budget = u64::MAX - 1;
        let (saved, cap) = c.begin_spec_frame();
        assert_eq!(saved, u64::MAX - 1);
        assert_eq!(cap, u64::MAX - 1);
        assert!(c.in_speculate);
        c.in_speculate = false;
        c.budget = saved;

        // `can_speculate_app` only suppresses tag-mismatched open apps when `in_speculate`.
        c.steps = 0;
        c.budget = u64::MAX - 1;
        let f = c.v(Val::Const(nfoo.0, 0));
        let loc = c.local(f);
        let s0 = c.v(Val::Small(0));
        let s1 = c.v(Val::Small(1));
        let app0 = c.apps(f, &[loc, s0]);
        let app1 = c.apps(f, &[loc, s1]);
        assert!(c.can_speculate_app(app0, app1));
        c.in_speculate = true;
        assert!(!c.can_speculate_app(app0, app1));
    }

    #[test]
    fn speculate_and_eq_iter_preserve_finite_budget_and_outer_exhaustion() {
        let (a, nc0, nc1, nconst, nd_last) = mk_chain_arena(4000);
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();

        for use_iter in [false, true] {
            // 1. Finite budget with speculation succeeding restores exact `budget` (not `u64::MAX`).
            let (a_small, sc0, sc1, sconst, sd_small) = mk_chain_arena(20);
            let owned_s = OwnedProgram::from_arena(&a_small, CheckPolicy::StrictArena, 1).unwrap();
            let view_s = owned_s.view(&a_small);
            let prim_s = Primitives::new(&view_s);
            let mut c = Check::new(&view_s, prim_s, &nats);
            c.limit = view_s.decls.len() as u32;
            c.budget = 50_000;
            let vf = c.v(Val::Const(sconst.0, 0));
            let vc0 = c.v(Val::Const(sc0.0, 0));
            let vc1 = c.v(Val::Const(sc1.0, 0));
            let vd = c.v(Val::Const(sd_small.0, 0));
            let lhs = c.app(vf, vd);
            let rhs_eq = c.app(vf, vc0);
            let rhs_ne = c.app(vf, vc1);
            let ok_eq = if use_iter {
                c.eq_iter(lhs, rhs_eq)
            } else {
                c.eq(lhs, rhs_eq)
            };
            assert!(ok_eq.unwrap());
            assert_eq!(c.budget, 50_000);
            assert!(!c.in_speculate);

            // Speculation returns `false` cleanly, then unfolds `const_c0` while keeping `budget`.
            let ok_ne = if use_iter {
                c.eq_iter(lhs, rhs_ne)
            } else {
                c.eq(lhs, rhs_ne)
            };
            assert!(ok_ne.unwrap());
            assert_eq!(c.budget, 50_000);
            assert!(!c.in_speculate);

            // 2. Outer finite budget (`400`, > 256 and < 3072) expires inside speculation:
            //    must propagate `BudgetExhausted` without rewinding `steps` to unfold `const_c0`.
            let mut c = Check::new(&view, prim.clone(), &nats);
            c.limit = view.decls.len() as u32;
            c.budget = 400;
            let vf = c.v(Val::Const(nconst.0, 0));
            let vc0 = c.v(Val::Const(nc0.0, 0));
            let vd = c.v(Val::Const(nd_last.0, 0));
            let lhs = c.app(vf, vd);
            let rhs = c.app(vf, vc0);
            let res = if use_iter {
                c.eq_iter(lhs, rhs)
            } else {
                c.eq(lhs, rhs)
            };
            assert!(matches!(res, Err(V2Error::BudgetExhausted)));
            assert!(c.steps >= 400, "steps must not rewind below outer budget");
            assert_eq!(c.budget, 400);
            assert!(!c.in_speculate);

            // 3. Inner `spec_budget` (3072) expires while outer finite budget (10_000) holds:
            //    rewinds to `saved_steps + 256`, restores `budget = 10_000`, unfolds `const_c0`.
            let mut c = Check::new(&view, prim.clone(), &nats);
            c.limit = view.decls.len() as u32;
            c.budget = 10_000;
            let vf = c.v(Val::Const(nconst.0, 0));
            let vc0 = c.v(Val::Const(nc0.0, 0));
            let vd = c.v(Val::Const(nd_last.0, 0));
            let lhs = c.app(vf, vd);
            let rhs = c.app(vf, vc0);
            let res = if use_iter {
                c.eq_iter(lhs, rhs)
            } else {
                c.eq(lhs, rhs)
            };
            assert!(res.unwrap());
            assert_eq!(c.budget, 10_000);
            assert!(!c.in_speculate);
            assert!(
                c.steps < 1000,
                "expected aborted speculation rewind, got {} steps",
                c.steps
            );

            // 4. Cached `delta` chain still charges steps in `compare` / `eq_iter_compare`
            //    when single-sided inert WHNF fast-forward does not apply (non-inert RHS).
            let mut c = Check::new(&view, prim.clone(), &nats);
            c.limit = view.decls.len() as u32;
            let vc0 = c.v(Val::Const(nc0.0, 0));
            let vc1 = c.v(Val::Const(nc1.0, 0));
            let vd = c.v(Val::Const(nd_last.0, 0));
            let non_inert = c.v(Val::Proj(nconst.0, 0, vc1));
            // Populate `delta` memo via `d_last =?= non_inert` (leaves `whnf[d_last]` absent).
            assert!(!c.eq(vd, non_inert).unwrap());
            let non_inert2 = c.v(Val::Proj(nconst.0, 0, vc0));
            c.steps = 0;
            c.budget = 10;
            let res = if use_iter {
                c.eq_iter(vd, non_inert2)
            } else {
                c.eq(vd, non_inert2)
            };
            assert!(matches!(res, Err(V2Error::BudgetExhausted)));
            assert!(!c.in_speculate);
        }

        // 5. Nested `eq_iter` entered while already speculating restores `in_speculate = true`.
        let mut c = Check::new(&view, prim.clone(), &nats);
        c.limit = view.decls.len() as u32;
        c.in_speculate = true;
        c.budget = 50;
        let vf = c.v(Val::Const(nconst.0, 0));
        let vc0 = c.v(Val::Const(nc0.0, 0));
        let vd = c.v(Val::Const(nd_last.0, 0));
        let lhs = c.app(vf, vd);
        let rhs = c.app(vf, vc0);
        assert!(matches!(c.eq_iter(lhs, rhs), Err(V2Error::BudgetExhausted)));
        assert!(c.in_speculate);
        assert_eq!(c.budget, 50);

        // 6. `matching_projection` returns `BudgetExhausted` instead of `Ok(None)` on budget hit.
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;
        c.budget = 5;
        let vc0 = c.v(Val::Const(nc0.0, 0));
        let vd = c.v(Val::Const(nd_last.0, 0));
        let proj = c.v(Val::Proj(nconst.0, 0, vc0));
        assert!(matches!(
            c.matching_projection(proj, vd),
            Err(V2Error::BudgetExhausted)
        ));
    }

    #[test]
    fn issue426_nested_speculate_geometric_halving_recovers_outer_and_restores_depth() {
        let mut a = GlobalArena::new();
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let anon = NameId::ANONYMOUS;
        let bi = BinderInfo::Default;

        let nt = a.intern_name_str(anon, "T");
        let et = a.intern_const(nt, &[]);
        a.push_decl(Decl::Axiom {
            name: nt,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let nc0 = a.intern_name_str(anon, "c0");
        let ec0 = a.intern_const(nc0, &[]);
        a.push_decl(Decl::Axiom {
            name: nc0,
            level_params: Box::new([]),
            ty: et,
            is_unsafe: false,
        });
        // Unfold chain of 2500 steps (`> 1536` nested half-budget, `< 3072` outer budget)
        // so inner `speculate(g d_last, g c0)` times out at `rem/2 = 1536`, letting `g` unfold
        // to `c0` while outer `speculate(outer (g d_last), outer (g c0))` still succeeds!
        let mut prev_e = ec0;
        let mut nd_last = nc0;
        for i in 0..2500u32 {
            let name = a.intern_name_num(anon, u64::from(i));
            a.push_decl(Decl::Definition {
                name,
                level_params: Box::new([]),
                ty: et,
                val: prev_e,
                hints: ReducibilityHints::Regular(i + 1),
                safety: DefinitionSafety::Safe,
                all: Box::new([name]),
            });
            prev_e = a.intern_const(name, &[]);
            nd_last = name;
        }
        // `g : T -> T := fun _ => c0`
        let ng = a.intern_name_str(anon, "g");
        let g_ty = a.intern_forall(anon, et, et, bi);
        let g_val = a.intern_lam(anon, et, ec0, bi);
        a.push_decl(Decl::Definition {
            name: ng,
            level_params: Box::new([]),
            ty: g_ty,
            val: g_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([ng]),
        });
        // `outer : T -> T` (opaque axiom, so `outer a == outer b` MUST succeed via congruence)
        let nouter = a.intern_name_str(anon, "outer");
        a.push_decl(Decl::Axiom {
            name: nouter,
            level_params: Box::new([]),
            ty: g_ty,
            is_unsafe: false,
        });
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();

        for use_iter in [false, true] {
            let mut c = Check::new(&view, prim.clone(), &nats);
            c.limit = view.decls.len() as u32;
            c.budget = 20_000;
            let vouter = c.v(Val::Const(nouter.0, 0));
            let vg = c.v(Val::Const(ng.0, 0));
            let vc0 = c.v(Val::Const(nc0.0, 0));
            let vd = c.v(Val::Const(nd_last.0, 0));
            let g_d = c.app(vg, vd);
            let g_0 = c.app(vg, vc0);
            let lhs = c.app(vouter, g_d);
            let rhs = c.app(vouter, g_0);
            let res = if use_iter {
                c.eq_iter(lhs, rhs)
            } else {
                c.eq(lhs, rhs)
            };
            assert!(
                res.unwrap(),
                "nested geometric halving must let outer congruence succeed (use_iter={use_iter})"
            );
            assert!(!c.in_speculate);
            assert_eq!(c.spec_depth, 0);
            assert_eq!(c.budget, 20_000);
            assert!(
                c.steps < 2500,
                "nested sub-budget must stop before full 2500-step chain (got {} steps, use_iter={use_iter})",
                c.steps
            );
        }
    }

    #[test]
    fn arena_unit_like_eta_fail_spec_timeout_backoff_bounds_steps() {
        // Regression test for Lean 4.38 Arena `perf/unit-like-eta-fail`:
        // A deep left-nested chain of a reducible binary definition `combine` whose right
        // summand `c (p i a)` vs `c (p i b)` ignores its differing argument exhausts the
        // 3072-step speculation window once depth exceeds ~510. Without geometric backoff and
        // `PathScan` short-circuiting on budget-exhausted speculation timeouts, each delta step
        // re-runs up to 65 × 3072 speculative steps (`PathScan` matching every earlier `combine`
        // entry in `path`), turning O(n) unfolding into ~195s at n=20,000.
        let mut a = GlobalArena::new();
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let anon = NameId::ANONYMOUS;
        let bi = BinderInfo::Default;

        let nt = a.intern_name_str(anon, "T");
        let et = a.intern_const(nt, &[]);
        a.push_decl(Decl::Axiom {
            name: nt,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let nc0 = a.intern_name_str(anon, "c0");
        let ec0 = a.intern_const(nc0, &[]);
        let nc1 = a.intern_name_str(anon, "c1");
        for n in [nc0, nc1] {
            a.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: et,
                is_unsafe: false,
            });
        }
        // `p : T -> T -> T` (opaque axiom producing distinct unconvertible arguments)
        let np = a.intern_name_str(anon, "p");
        let t_to_t = a.intern_forall(anon, et, et, bi);
        let t_to_t_to_t = a.intern_forall(anon, et, t_to_t, bi);
        a.push_decl(Decl::Axiom {
            name: np,
            level_params: Box::new([]),
            ty: t_to_t_to_t,
            is_unsafe: false,
        });
        // `c : T -> T := fun _ => c0` (ignores its argument; `c (p k a) == c (p j b)` via delta)
        let nc = a.intern_name_str(anon, "c");
        let c_val = a.intern_lam(anon, et, ec0, bi);
        a.push_decl(Decl::Definition {
            name: nc,
            level_params: Box::new([]),
            ty: t_to_t,
            val: c_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([nc]),
        });
        // `combine : T -> T -> T := fun x _ => x` (reducible binary def, left-nested chain)
        let ncomb = a.intern_name_str(anon, "combine");
        let b1 = a.intern_bvar(1);
        let comb_inner = a.intern_lam(anon, et, b1, bi);
        let comb_val = a.intern_lam(anon, et, comb_inner, bi);
        a.push_decl(Decl::Definition {
            name: ncomb,
            level_params: Box::new([]),
            ty: t_to_t_to_t,
            val: comb_val,
            hints: ReducibilityHints::Regular(2),
            safety: DefinitionSafety::Safe,
            all: Box::new([ncomb]),
        });
        // Distinct index constants `k_0 .. k_{N-1}` so each summand `p k_i a` is unique.
        const N: usize = 1_200;
        let mut keys = Vec::with_capacity(N);
        for i in 0..N {
            let nk = a.intern_name_num(anon, i as u64);
            a.push_decl(Decl::Axiom {
                name: nk,
                level_params: Box::new([]),
                ty: et,
                is_unsafe: false,
            });
            keys.push(nk);
        }
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();

        for use_iter in [false, true] {
            let mut c = Check::new(&view, prim.clone(), &nats);
            c.limit = view.decls.len() as u32;
            c.budget = 200_000;
            let vcomb = c.v(Val::Const(ncomb.0, 0));
            let vc = c.v(Val::Const(nc.0, 0));
            let vp = c.v(Val::Const(np.0, 0));
            let vc0 = c.v(Val::Const(nc0.0, 0));
            let vc1 = c.v(Val::Const(nc1.0, 0));

            let build_chain = |c: &mut Check<'_>, base: V, side: V| -> V {
                let mut acc = base;
                for &nk in &keys {
                    let vk = c.v(Val::Const(nk.0, 0));
                    let pks = c.apps(vp, &[vk, side]);
                    let rhs_arg = c.app(vc, pks);
                    acc = c.apps(vcomb, &[acc, rhs_arg]);
                }
                acc
            };

            // Positive: same base `c0`, differing opaque args `c0` vs `c1` under `c`.
            let lhs = build_chain(&mut c, vc0, vc0);
            let rhs = build_chain(&mut c, vc0, vc1);
            let res = if use_iter {
                c.eq_iter(lhs, rhs)
            } else {
                c.eq(lhs, rhs)
            };
            assert!(
                res.unwrap(),
                "deep left-nested def chain must accept under spec backoff (use_iter={use_iter})"
            );
            assert!(!c.in_speculate);
            assert_eq!(c.spec_depth, 0);
            assert!(
                c.steps < 50_000,
                "spec timeout backoff must bound steps (got {}, use_iter={use_iter})",
                c.steps
            );

            // Negative: differing base `c0` vs `c1` at the bottom of the 1200-deep chain.
            c.steps = 0;
            let rhs_bad = build_chain(&mut c, vc1, vc1);
            let res_bad = if use_iter {
                c.eq_iter(lhs, rhs_bad)
            } else {
                c.eq(lhs, rhs_bad)
            };
            assert!(
                !res_bad.unwrap(),
                "deep left-nested def chain with differing base must reject (use_iter={use_iter})"
            );
            assert!(
                c.steps < 50_000,
                "negative deep chain must also stay bounded (got {}, use_iter={use_iter})",
                c.steps
            );
        }
    }

    #[test]
    fn v12_rigid_ind_and_type_ctor_during_speculate_and_budget_exhausted() {
        use crate::types::{
            BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
            NameId, RecursorInfo, ReducibilityHints,
        };

        let mut a = GlobalArena::new();
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = a.intern_bvar(0);

        let na = a.intern_name_str(NameId::ANONYMOUS, "A");
        let nb = a.intern_name_str(NameId::ANONYMOUS, "B");
        let nva = a.intern_name_str(NameId::ANONYMOUS, "va");
        let nvb = a.intern_name_str(NameId::ANONYMOUS, "vb");
        let nid = a.intern_name_str(NameId::ANONYMOUS, "idT");
        let nwrap = a.intern_name_str(NameId::ANONYMOUS, "wrapT");
        let nwrap_box = a.intern_name_str(NameId::ANONYMOUS, "wrapBox");
        let nbox = a.intern_name_str(NameId::ANONYMOUS, "BoxInd");
        let nbox_mk = a.intern_name_str(nbox, "mk");
        let nbox_rec = a.intern_name_str(nbox, "rec");

        let ea = a.intern_const(na, &[]);
        let ebox = a.intern_const(nbox, &[]);
        let ebox_a = a.intern_app(ebox, ea);
        let ty_to_ty = a.intern_forall(nx, type0, type0, BinderInfo::Default);
        let box_to_box = a.intern_forall(nx, ebox_a, ebox_a, BinderInfo::Default);

        // Axioms A, B : Type and va, vb : A.
        for (nm, ty) in [(na, type0), (nb, type0), (nva, ea), (nvb, ea)] {
            a.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty,
                is_unsafe: false,
            });
        }

        // Inductive `BoxInd (α : Type) : Type` (`NAME_FLAG_IND`) with constructor
        // `BoxInd.mk (α : Type) (x : α) : BoxInd α` (`NAME_FLAG_TYPE_CTOR`).
        let box_mk_ty = {
            let ret = a.intern_app(ebox, b0);
            let t = a.intern_forall(nx, b0, ret, BinderInfo::Default);
            a.intern_forall(nx, type0, t, BinderInfo::Default)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nbox,
                level_params: Box::default(),
                ty: ty_to_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([nbox]),
                ctors: Box::new([nbox_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: nbox_mk,
                level_params: Box::default(),
                ty: box_mk_ty,
                indep_ind: nbox,
                cidx: 0,
                num_params: 1,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: nbox_rec,
                level_params: Box::default(),
                ty: type0,
                all: Box::new([nbox]),
                num_params: 1,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::default(),
                k: false,
                is_unsafe: false,
            }],
        );

        // Reducible definitions `idT (x : Type) := x`, `wrapT (x : Type) := x`, and
        // `wrapBox (x : BoxInd A) := x` so `eq(wrapT lhs, wrapT rhs)` / `eq(wrapBox lhs, wrapBox rhs)`
        // enter speculative argument comparison (`in_speculate = true`) before unfolding.
        let id_lam = a.intern_lam(nx, type0, b0, BinderInfo::Default);
        let id_box_lam = a.intern_lam(nx, ebox_a, b0, BinderInfo::Default);
        for (nm, ty, val, height) in [
            (nid, ty_to_ty, id_lam, 1u32),
            (nwrap, ty_to_ty, id_lam, 2u32),
            (nwrap_box, box_to_box, id_box_lam, 2u32),
        ] {
            a.push_decl(Decl::Definition {
                name: nm,
                level_params: Box::default(),
                ty,
                val,
                hints: ReducibilityHints::Regular(height),
                safety: DefinitionSafety::Safe,
                all: Box::new([nm]),
            });
        }
        // Deep reducible chains `deepA_ind` / `deepA_ctor := idT^40 A` (distinct constants so
        // `IND` restoration cannot warm-cache `TYPE_CTOR`'s fresh `BudgetExhausted` check).
        let eid = a.intern_const(nid, &[]);
        let mut deep_chain_a = ea;
        for _ in 0..40 {
            deep_chain_a = a.intern_app(eid, deep_chain_a);
        }
        let ndeep_ind = a.intern_name_str(NameId::ANONYMOUS, "deepA_ind");
        let ndeep_ctor = a.intern_name_str(NameId::ANONYMOUS, "deepA_ctor");
        for ndeep in [ndeep_ind, ndeep_ctor] {
            a.push_decl(Decl::Definition {
                name: ndeep,
                level_params: Box::default(),
                ty: type0,
                val: deep_chain_a,
                hints: ReducibilityHints::Regular(3),
                safety: DefinitionSafety::Safe,
                all: Box::new([ndeep]),
            });
        }
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        assert_ne!(view.name_flag(nbox.0) & NAME_FLAG_IND, 0);
        assert_ne!(view.name_flag(nbox_mk.0) & NAME_FLAG_TYPE_CTOR, 0);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();

        for use_iter in [false, true] {
            let mut c = Check::new(&view, prim.clone(), &nats);
            c.limit = view.decls.len() as u32;
            let va = c.v(Val::Const(na.0, 0));
            let vb = c.v(Val::Const(nb.0, 0));
            let vva = c.v(Val::Const(nva.0, 0));
            let vvb = c.v(Val::Const(nvb.0, 0));
            let vid = c.v(Val::Const(nid.0, 0));
            let vwrap = c.v(Val::Const(nwrap.0, 0));
            let vwrap_box = c.v(Val::Const(nwrap_box.0, 0));
            let vbox = c.v(Val::Const(nbox.0, 0));
            let vbox_mk = c.v(Val::Const(nbox_mk.0, 0));
            let vdeep_ind = c.v(Val::Const(ndeep_ind.0, 0));
            let vdeep_ctor = c.v(Val::Const(ndeep_ctor.0, 0));

            let run_eq = |c: &mut Check<'_>, x: V, y: V| {
                if use_iter {
                    c.eq_iter(x, y)
                } else {
                    c.eq(x, y)
                }
            };

            // 1. Positive under `in_speculate`: rigid `NAME_FLAG_IND` (`BoxInd`) and
            //    rigid `NAME_FLAG_TYPE_CTOR` (`BoxInd.mk`).
            let id_a = c.app(vid, va);
            let box_a = c.app(vbox, va);
            let box_ida = c.app(vbox, id_a);
            let box_b = c.app(vbox, vb);
            let w_box_a = c.app(vwrap, box_a);
            let w_box_ida = c.app(vwrap, box_ida);
            let w_box_b = c.app(vwrap, box_b);
            assert!(run_eq(&mut c, w_box_a, w_box_ida).unwrap());
            assert!(!c.in_speculate && c.spec_depth == 0);

            let mk_aa = c.apps(vbox_mk, &[va, vva]);
            let mk_ida_a = c.apps(vbox_mk, &[id_a, vva]);
            let mk_ab = c.apps(vbox_mk, &[va, vvb]);
            let mk_a1 = c.app(vbox_mk, va);
            let w_mk_aa = c.app(vwrap_box, mk_aa);
            let w_mk_ida_a = c.app(vwrap_box, mk_ida_a);
            let w_mk_ab = c.app(vwrap_box, mk_ab);
            let w_mk_a1 = c.app(vwrap_box, mk_a1);
            assert!(run_eq(&mut c, w_mk_aa, w_mk_ida_a).unwrap());
            assert!(!c.in_speculate && c.spec_depth == 0);

            // 2. Negative rigid `IND` and `TYPE_CTOR` + arity mismatch under `in_speculate`.
            assert!(!run_eq(&mut c, w_box_a, w_box_b).unwrap());
            assert!(!c.in_speculate && c.spec_depth == 0);
            assert!(!run_eq(&mut c, w_mk_aa, w_mk_ab).unwrap());
            assert!(!c.in_speculate && c.spec_depth == 0);
            assert!(!run_eq(&mut c, w_mk_aa, w_mk_a1).unwrap());
            assert!(!c.in_speculate && c.spec_depth == 0);

            // 3. `BudgetExhausted` during `in_speculate == true` hitting rigid `IND` / `TYPE_CTOR`
            //    must roll back `in_speculate`/`spec_depth` cleanly and leave caches unpoisoned.
            let box_deep = c.app(vbox, vdeep_ind);
            let w_box_deep = c.app(vwrap, box_deep);
            let mk_deep = c.apps(vbox_mk, &[vdeep_ctor, vva]);
            let w_mk_deep = c.app(vwrap_box, mk_deep);
            for (lhs, rhs, label) in [
                (w_box_a, w_box_deep, "IND"),
                (w_mk_aa, w_mk_deep, "TYPE_CTOR"),
            ] {
                let saved_budget = c.budget;
                c.steps = 0;
                c.budget = 6;
                let res = run_eq(&mut c, lhs, rhs);
                assert!(
                    matches!(res, Err(V2Error::BudgetExhausted)),
                    "tiny budget under speculate ({label}, use_iter={use_iter}) must return BudgetExhausted, got {res:?}"
                );
                assert!(
                    !c.in_speculate && c.spec_depth == 0,
                    "BudgetExhausted must restore speculate state ({label}, use_iter={use_iter})"
                );
                // Restoring budget must cleanly succeed (no poisoned negative cache).
                c.steps = 0;
                c.budget = saved_budget;
                assert!(
                    run_eq(&mut c, lhs, rhs).unwrap(),
                    "subsequent eq after BudgetExhausted rollback must succeed ({label}, use_iter={use_iter})"
                );
            }
        }
    }

    #[test]
    fn trivial_def_flag_skips_speculation_and_preserves_soundness() {
        use crate::source::{OwnedProgram, NAME_FLAG_DEF_TRIVIAL};
        use crate::types::{
            BinderInfo, Decl, DefinitionSafety, LevelId, LevelNode, NameId, ReducibilityHints,
        };
        use crate::{CheckPolicy, Primitives, SharedNaturals};

        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let nx = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);

        let na = arena.intern_name_str(NameId::ANONYMOUS, "A");
        let nb = arena.intern_name_str(NameId::ANONYMOUS, "B");
        let nc = arena.intern_name_str(NameId::ANONYMOUS, "C");
        let nf = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let n_const = arena.intern_name_str(NameId::ANONYMOUS, "constA");
        let n_fst = arena.intern_name_str(NameId::ANONYMOUS, "fst2");
        let n_snd = arena.intern_name_str(NameId::ANONYMOUS, "snd2");
        let n_nontriv = arena.intern_name_str(NameId::ANONYMOUS, "applyF");

        let ea = arena.intern_const(na, &[]);
        let ef = arena.intern_const(nf, &[]);

        let ty_t_t = arena.intern_forall(nx, type0, type0, BinderInfo::Default);
        let ty_t_t_t = arena.intern_forall(nx, type0, ty_t_t, BinderInfo::Default);

        let lam_const = arena.intern_lam(nx, type0, ea, BinderInfo::Default);
        let lam_fst_inner = arena.intern_lam(nx, type0, b1, BinderInfo::Default);
        let lam_fst = arena.intern_lam(nx, type0, lam_fst_inner, BinderInfo::Default);
        let lam_snd_inner = arena.intern_lam(nx, type0, b0, BinderInfo::Default);
        let lam_snd = arena.intern_lam(nx, type0, lam_snd_inner, BinderInfo::Default);
        let f_b0 = arena.intern_app(ef, b0);
        let lam_nontriv = arena.intern_lam(nx, type0, f_b0, BinderInfo::Default);

        for n in [na, nb, nc] {
            arena.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::default(),
                ty: type0,
                is_unsafe: false,
            });
        }
        arena.push_decl(Decl::Axiom {
            name: nf,
            level_params: Box::default(),
            ty: ty_t_t,
            is_unsafe: false,
        });
        for (n, ty, val) in [
            (n_const, ty_t_t, lam_const),
            (n_fst, ty_t_t_t, lam_fst),
            (n_snd, ty_t_t_t, lam_snd),
            (n_nontriv, ty_t_t, lam_nontriv),
        ] {
            arena.push_decl(Decl::Definition {
                name: n,
                level_params: Box::default(),
                ty,
                val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n]),
            });
        }

        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&arena);
        assert_ne!(view.name_flag(n_const.0) & NAME_FLAG_DEF_TRIVIAL, 0);
        assert_ne!(view.name_flag(n_fst.0) & NAME_FLAG_DEF_TRIVIAL, 0);
        assert_ne!(view.name_flag(n_snd.0) & NAME_FLAG_DEF_TRIVIAL, 0);
        assert_eq!(view.name_flag(n_nontriv.0) & NAME_FLAG_DEF_TRIVIAL, 0);

        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;

        let va = c.v(Val::Const(na.0, 0));
        let vb = c.v(Val::Const(nb.0, 0));
        let vc = c.v(Val::Const(nc.0, 0));
        let v_const = c.v(Val::Const(n_const.0, 0));
        let v_fst = c.v(Val::Const(n_fst.0, 0));
        let v_snd = c.v(Val::Const(n_snd.0, 0));
        let v_nontriv = c.v(Val::Const(n_nontriv.0, 0));

        // Full-arity trivial defs return `false` from `can_speculate_app_from` so unread
        // arguments are not speculatively compared; partial-arity & non-trivial defs allow it.
        let const_b = c.app(v_const, vb);
        let const_c = c.app(v_const, vc);
        assert!(!c.can_speculate_app_from(const_b, const_c, 0));
        assert!(c.eq(const_b, const_c).unwrap());
        assert!(c.eq_iter(const_b, const_c).unwrap());

        let fst_ab = c.apps(v_fst, &[va, vb]);
        let fst_ac = c.apps(v_fst, &[va, vc]);
        let fst_bc = c.apps(v_fst, &[vb, vc]);
        let fst_partial_a = c.app(v_fst, va);
        let fst_partial_b = c.app(v_fst, vb);
        assert!(!c.can_speculate_app_from(fst_ab, fst_ac, 0));
        assert!(c.can_speculate_app_from(fst_partial_a, fst_partial_b, 0));
        assert!(c.eq(fst_ab, fst_ac).unwrap());
        assert!(!c.eq(fst_ab, fst_bc).unwrap());

        let snd_ab = c.apps(v_snd, &[va, vb]);
        let snd_cb = c.apps(v_snd, &[vc, vb]);
        let snd_ac = c.apps(v_snd, &[va, vc]);
        assert!(!c.can_speculate_app_from(snd_ab, snd_cb, 0));
        assert!(c.eq(snd_ab, snd_cb).unwrap());
        assert!(!c.eq(snd_ab, snd_ac).unwrap());

        let nt_a = c.app(v_nontriv, va);
        let nt_b = c.app(v_nontriv, vb);
        assert!(c.can_speculate_app_from(nt_a, nt_b, 0));
        assert!(!c.eq(nt_a, nt_b).unwrap());
    }
}
