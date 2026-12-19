//! Weak-head normalization (`core`, `whnf`, `delta`, `iota`, `Quot`) in the `Val` domain.
//!
//! All reduction results are memoized directly into the flat parallel `Heap::memo[v]`
//! array (`core`, `wh`, `delta`) with zero hash lookups.

use super::nat::NatStep;
use super::source::{
    DeclEntry, DeclKind, List, Name, RecEntry, RecRuleEntry, BVAR_MASK, E, NAME_FLAG_DEF,
    NAME_FLAG_IND, NAME_FLAG_QUOT_ELIM, NAME_FLAG_REC, NAME_FLAG_THM, TAG_BVAR, TAG_LAM, TAG_PROJ,
};
use super::{
    Check, Env, SmallArgs, V2Error, Val, ABS, MAX_SEMANTIC_DEPTH, NATIVE_DEPTH_LIMIT, R, V,
};
use crate::types::QuotKind;

enum CoreStep {
    Done(V),
    Continue(V),
}

impl Check<'_> {
    /// Walk-first application of a checked source expression body directly to
    /// `self.h.args[start..start+len]`.
    ///
    /// Counts leading raw `TAG_LAM` binders first; for common shallow bodies
    /// (`BVar(< peeled)`, `Proj(_, BVar(< peeled))`, or closed bodies with no free bvars),
    /// resolves directly without allocating any `Binding`s or probing `Heap::eids`.
    pub(crate) fn apply_source_span(
        &mut self,
        e: E,
        mut env: Env,
        start: usize,
        len: usize,
    ) -> R<V> {
        let mut body_e = e;
        let mut peeled = 0usize;
        let mut bodies = [0u32; 8];
        while peeled < len {
            let raw = self.p.expr(body_e);
            if raw.tag() != TAG_LAM {
                break;
            }
            body_e = raw.b();
            if peeled < 8 {
                bodies[peeled] = body_e;
            }
            peeled += 1;
        }
        if peeled > 0 {
            let body_node = self.p.expr(body_e);
            if body_node.tag() == TAG_BVAR {
                let idx = body_node.b() as usize;
                if idx < peeled {
                    let arg = self.h.args[start + peeled - 1 - idx];
                    return Ok(self.apps_from_span(arg, start + peeled, len - peeled));
                }
            } else if body_node.tag() == TAG_PROJ {
                let inner = self.p.expr(body_node.b());
                if inner.tag() == TAG_BVAR {
                    let idx = inner.b() as usize;
                    if idx < peeled {
                        let (n, field) = self.p.projs[body_node.a() as usize];
                        let arg = self.h.args[start + peeled - 1 - idx];
                        let pv = self.v(Val::Proj(n, field, arg));
                        return Ok(self.apps_from_span(pv, start + peeled, len - peeled));
                    }
                }
            } else if (self.p.uses[body_e as usize] & BVAR_MASK) == 0 {
                let root_sub = self.h.roots[self.h.env[env as usize].sub as usize];
                let body = self.eval(body_e, root_sub)?;
                return Ok(self.apps_from_span(body, start + peeled, len - peeled));
            }
            let cached = peeled.min(8);
            for (i, &next_e) in bodies.iter().enumerate().take(cached) {
                let arg = self.h.args[start + i];
                env = self.extend(env, arg, next_e);
            }
            if peeled > 8 {
                let mut cur_e = bodies[7];
                for i in 8..peeled {
                    let next_e = self.p.expr(cur_e).b();
                    let arg = self.h.args[start + i];
                    env = self.extend(env, arg, next_e);
                    cur_e = next_e;
                }
            }
        }
        let body = self.eval(body_e, env)?;
        Ok(self.apps_from_span(body, start + peeled, len - peeled))
    }

    fn apply_rule_with_slice_fields(
        &mut self,
        rule: RecRuleEntry,
        us: List,
        d: DeclEntry,
        prefix: (usize, usize),
        fields: &[V],
        tail: (usize, usize),
    ) -> R<CoreStep> {
        let (prefix_start, prefix_len) = prefix;
        let (tail_start, tail_len) = tail;
        if rule.simple_minor != u32::MAX && (rule.simple_minor as usize) < prefix_len {
            let minor = self.h.args[prefix_start + rule.simple_minor as usize];
            if rule.rec_field == u8::MAX {
                let with_fields = self.apps(minor, fields);
                let result = self.apps_from_span(with_fields, tail_start, tail_len);
                return Ok(CoreStep::Continue(result));
            }
            let rf = rule.rec_field as usize;
            if rf < fields.len() {
                let rec_head = self.v(Val::Const(d.name, us));
                let ih =
                    self.reg_from_span_plus_one(rec_head, prefix_start, prefix_len, fields[rf]);
                let with_fields = self.apps(minor, fields);
                let with_ih = self.app(with_fields, ih);
                let result = self.apps_from_span(with_ih, tail_start, tail_len);
                return Ok(CoreStep::Continue(result));
            }
        }
        let mut env = self.root(d.params, us);
        let mut rhs = rule.rhs;
        for i in 0..prefix_len {
            let raw = self.p.expr(rhs);
            if raw.tag() != TAG_LAM {
                return Err(V2Error::invalid(
                    "BAD_REC_RULE",
                    "unabstracted recursor equation",
                ));
            }
            let arg = self.h.args[prefix_start + i];
            env = self.extend(env, arg, raw.b());
            rhs = raw.b();
        }
        for &arg in fields {
            let raw = self.p.expr(rhs);
            if raw.tag() != TAG_LAM {
                return Err(V2Error::invalid(
                    "BAD_REC_RULE",
                    "unabstracted recursor equation",
                ));
            }
            env = self.extend(env, arg, raw.b());
            rhs = raw.b();
        }
        let result = self.apply_source_span(rhs, env, tail_start, tail_len)?;
        Ok(CoreStep::Continue(result))
    }

    fn apply_rule_spans(
        &mut self,
        rule: RecRuleEntry,
        us: List,
        d: DeclEntry,
        prefix: (usize, usize),
        fields: (usize, usize),
        tail: (usize, usize),
    ) -> R<CoreStep> {
        let (prefix_start, prefix_len) = prefix;
        let (fields_start, fields_len) = fields;
        let (tail_start, tail_len) = tail;
        if rule.simple_minor != u32::MAX && (rule.simple_minor as usize) < prefix_len {
            let minor = self.h.args[prefix_start + rule.simple_minor as usize];
            if rule.rec_field == u8::MAX {
                let with_fields = self.apps_from_span(minor, fields_start, fields_len);
                let result = self.apps_from_span(with_fields, tail_start, tail_len);
                return Ok(CoreStep::Continue(result));
            }
            let rf = rule.rec_field as usize;
            if rf < fields_len {
                let rec_head = self.v(Val::Const(d.name, us));
                let rec_arg = self.h.args[fields_start + rf];
                let ih = self.reg_from_span_plus_one(rec_head, prefix_start, prefix_len, rec_arg);
                let with_ih = if !matches!(self.node(minor), Val::App(..)) {
                    self.reg_from_span_plus_one(minor, fields_start, fields_len, ih)
                } else {
                    let with_fields = self.apps_from_span(minor, fields_start, fields_len);
                    self.app(with_fields, ih)
                };
                let result = self.apps_from_span(with_ih, tail_start, tail_len);
                return Ok(CoreStep::Continue(result));
            }
        }
        let mut env = self.root(d.params, us);
        let mut rhs = rule.rhs;
        for i in 0..prefix_len {
            let raw = self.p.expr(rhs);
            if raw.tag() != TAG_LAM {
                return Err(V2Error::invalid(
                    "BAD_REC_RULE",
                    "unabstracted recursor equation",
                ));
            }
            let arg = self.h.args[prefix_start + i];
            env = self.extend(env, arg, raw.b());
            rhs = raw.b();
        }
        for i in 0..fields_len {
            let raw = self.p.expr(rhs);
            if raw.tag() != TAG_LAM {
                return Err(V2Error::invalid(
                    "BAD_REC_RULE",
                    "unabstracted recursor equation",
                ));
            }
            let arg = self.h.args[fields_start + i];
            env = self.extend(env, arg, raw.b());
            rhs = raw.b();
        }
        let result = self.apply_source_span(rhs, env, tail_start, tail_len)?;
        Ok(CoreStep::Continue(result))
    }

    /// Weak-head reduction without delta unfolding (`beta`, `zeta`, `proj`, `iota`, `quot`).
    /// Tail-peels `Let`, `Proj`, `beta`, `iota`, and `Quot` chains iteratively in O(1) OS stack.
    pub(crate) fn core(&mut self, root: V) -> R<V> {
        let cached = self.h.memo[root as usize].core(root);
        if cached != 0 {
            self.check_core_hit(root, cached);
            return Ok(cached);
        }
        match self.node(root) {
            Val::Let(..) | Val::Proj(..) | Val::App(..) => {
                if self.depth >= NATIVE_DEPTH_LIMIT {
                    return self.reduce_iter(root, false);
                }
                self.with_native_frame(|this| this.core_inner(root))
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_) => {
                self.h.memo[root as usize].set_core(root);
                Ok(root)
            }
        }
    }

    #[inline(always)]
    fn record_core(&mut self, t: V, v: V) {
        self.h.memo[t as usize].set_core(v);
        if v != t && !self.whnf_used_k && self.transparency == crate::TransparencyMode::All {
            self.h.uf_union(t, v);
        }
    }

    #[inline(always)]
    fn check_core_hit(&mut self, t: V, c: V) {
        if c != t
            && self.transparency == crate::TransparencyMode::All
            && self.h.uf_find(t) != self.h.uf_find(c)
        {
            self.whnf_used_k = true;
            self.eq_impure = true;
        }
    }

    #[inline(always)]
    fn check_whnf_hit(&mut self, t: V, w: V) {
        if w != t
            && self.transparency == crate::TransparencyMode::All
            && self.h.uf_find(t) != self.h.uf_find(w)
        {
            self.whnf_used_k = true;
            self.eq_impure = true;
        }
    }

    #[inline(always)]
    fn charge_step(&mut self) -> R<()> {
        self.steps += 1;
        if self.steps >= self.budget {
            return Err(V2Error::BudgetExhausted);
        }
        self.check_heap_capacity()
    }

    fn core_inner(&mut self, root: V) -> R<V> {
        let saved_k = self.whnf_used_k;
        self.whnf_used_k = false;
        let res = (|| -> R<V> {
            let mut t = root;
            let v = loop {
                let c = self.h.memo[t as usize].core(t);
                if c != 0 {
                    self.check_core_hit(t, c);
                    break c;
                }
                match self.node(t) {
                    Val::Let(_, _, b) => {
                        self.steps += 1;
                        if self.steps >= self.budget {
                            return Err(V2Error::BudgetExhausted);
                        }
                        t = b;
                        continue;
                    }
                    Val::Proj(_, i, x) => {
                        let a = self.whnf(x)?;
                        let a = self.expand_literal(a)?;
                        match self.node(self.head(a)) {
                            Val::Const(k, _) => {
                                if let Some(ctor) = self.p.ctor(k) {
                                    let Some(field) = self.arg_at(a, (ctor.params + i) as usize)
                                    else {
                                        return Err(V2Error::invalid(
                                            "PROJ_MISSING_FIELD",
                                            "constructor field missing",
                                        ));
                                    };
                                    self.steps += 1;
                                    if self.steps >= self.budget {
                                        return Err(V2Error::BudgetExhausted);
                                    }
                                    t = field;
                                    continue;
                                }
                                break t;
                            }
                            Val::Sort(_)
                            | Val::Local(..)
                            | Val::App(..)
                            | Val::Pi(..)
                            | Val::Lam(..)
                            | Val::Let(..)
                            | Val::Proj(..)
                            | Val::Small(_)
                            | Val::Big(_)
                            | Val::Str(_) => break t,
                        }
                    }
                    Val::App(..) => match self.reduce_app(t)? {
                        CoreStep::Done(res) => break res,
                        CoreStep::Continue(next) => {
                            self.steps += 1;
                            if self.steps >= self.budget {
                                return Err(V2Error::BudgetExhausted);
                            }
                            t = next;
                            continue;
                        }
                    },
                    Val::Sort(_)
                    | Val::Local(..)
                    | Val::Const(..)
                    | Val::Pi(..)
                    | Val::Lam(..)
                    | Val::Small(_)
                    | Val::Big(_)
                    | Val::Str(_) => break t,
                }
            };
            self.record_core(root, v);
            if t != root && self.h.memo[t as usize].core(t) == 0 {
                self.record_core(t, v);
            }
            Ok(v)
        })();
        self.whnf_used_k |= saved_k;
        res
    }

    fn reduce_app(&mut self, t: V) -> R<CoreStep> {
        let head = self.head(t);
        match self.node(head) {
            Val::Const(n, args) => {
                if let Some(&ix) = self.p.by_name.get(n as usize) {
                    if ix < self.limit
                        && (self.p.name_flag(n) & (NAME_FLAG_REC | NAME_FLAG_QUOT_ELIM)) == 0
                    {
                        return Ok(CoreStep::Done(t));
                    }
                }
                let d = self.decl(n)?;
                match d.kind {
                    DeclKind::Rec(i) => self.iota(t, d, &self.p.recs[i as usize], args),
                    DeclKind::Quot(qk @ (QuotKind::Lift | QuotKind::Ind)) => {
                        let (xs_start, xs_len) = self.arg_span(t);
                        let pos = if qk == QuotKind::Lift { 5 } else { 4 };
                        if xs_len <= pos {
                            return Ok(CoreStep::Done(t));
                        }
                        let major_q = self.h.args[xs_start + pos];
                        let q = self.whnf(major_q)?;
                        if let Val::Const(name, _) = self.node(self.head(q)) {
                            if matches!(self.decl(name)?.kind, DeclKind::Quot(QuotKind::Ctor)) {
                                if let [_, _, a] = *self.slice(q) {
                                    let fn_arg = self.h.args[xs_start + 3];
                                    let f = self.app(fn_arg, a);
                                    let r = self.apps_from_span(
                                        f,
                                        xs_start + pos + 1,
                                        xs_len - pos - 1,
                                    );
                                    return Ok(CoreStep::Continue(r));
                                }
                            }
                        }
                        Ok(CoreStep::Done(t))
                    }
                    DeclKind::Axiom
                    | DeclKind::Def { .. }
                    | DeclKind::Thm(_)
                    | DeclKind::Opaque(_)
                    | DeclKind::Quot(QuotKind::Type | QuotKind::Ctor)
                    | DeclKind::Ind(_)
                    | DeclKind::Ctor(_) => Ok(CoreStep::Done(t)),
                }
            }
            Val::Lam(..) | Val::Let(..) | Val::Proj(..) => {
                let (xs_start, xs_len) = self.arg_span(t);
                let mut f = head;
                for i in 0..xs_len {
                    f = self.core(f)?;
                    let x = self.h.args[xs_start + i];
                    match self.node(f) {
                        Val::Lam(_, s) if (s.0 & ABS) == 0 => {
                            let env = self.extend(s.1, x, s.0);
                            let y =
                                self.apply_source_span(s.0, env, xs_start + i + 1, xs_len - i - 1)?;
                            return Ok(CoreStep::Continue(y));
                        }
                        Val::Lam(_, s) => {
                            f = self.inst(s, x)?;
                            self.charge_step()?;
                        }
                        Val::Sort(_)
                        | Val::Local(..)
                        | Val::Const(..)
                        | Val::App(..)
                        | Val::Pi(..)
                        | Val::Let(..)
                        | Val::Proj(..)
                        | Val::Small(_)
                        | Val::Big(_)
                        | Val::Str(_) => {
                            let r = self.apps_from_span(f, xs_start + i, xs_len - i);
                            if r == t {
                                return Ok(CoreStep::Done(t));
                            }
                            return Ok(CoreStep::Continue(r));
                        }
                    }
                }
                Ok(CoreStep::Continue(f))
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_) => Ok(CoreStep::Done(t)),
        }
    }

    /// Returns `(ctor_name, num_fields)` iff `n` is a non-recursive, unindexed
    /// single-constructor inductive structure eligible for structure-eta.
    #[inline]
    pub(crate) fn structure(&self, n: Name) -> Option<(Name, u32)> {
        if (self.p.name_flag(n) & NAME_FLAG_IND) == 0 {
            return None;
        }
        let info = self.p.ind(n)?;
        if info.all.len() != 1
            || info.nested != 0
            || info.rec
            || info.indices != 0
            || info.ctors.len() != 1
        {
            return None;
        }
        let ctor = info.ctors[0];
        Some((ctor, self.p.ctor(ctor)?.fields))
    }

    fn iota(&mut self, t: V, d: DeclEntry, r: &RecEntry, us: List) -> R<CoreStep> {
        let (xs_start, xs_len) = self.arg_span(t);
        let pos = r.major();
        if pos >= xs_len {
            return Ok(CoreStep::Done(t));
        }
        let item = self.h.args[xs_start + pos];

        // Fast structure-eta shortcut for non-Prop non-recursive structures:
        // avoids normalizing `major` when its family syntactically lives in `Type`.
        if let [rule] = r.rules.as_ref() {
            let already_ctor =
                matches!(self.node(self.head(item)), Val::Const(k, _) if k == rule.ctor);
            if !r.k && !already_ctor {
                if let Some(c) = self.p.ctor(rule.ctor) {
                    if self.structure(c.induct).is_some() {
                        if let Some(fam) = self.p.get(c.induct) {
                            if self.p.returns_type(fam.ty) && d.group == fam.group {
                                self.eq_impure = true;
                                self.whnf_used_k = true;
                                let mut fields = SmallArgs::new();
                                for i in 0..rule.fields {
                                    fields.push(self.v(Val::Proj(c.induct, i, item)));
                                }
                                return self.apply_rule_with_slice_fields(
                                    *rule,
                                    us,
                                    d,
                                    (xs_start, pos),
                                    &fields,
                                    (xs_start + pos + 1, xs_len - pos - 1),
                                );
                            }
                        }
                    }
                }
            }
        }

        // For K-reduction, inspect the major's type before forcing the proof term.
        let mut major = if r.k {
            item
        } else {
            let m = self.whnf(item)?;
            self.expand_literal(m)?
        };

        if r.rules.len() == 1
            && (r.k
                || !matches!(
                    self.node(self.head(major)),
                    Val::Const(n, _) if self.p.ctor(n).is_some()
                ))
        {
            let name = r.rules[0].ctor;
            let info = self
                .p
                .ctor(name)
                .ok_or_else(|| V2Error::invalid("BAD_REC_CTOR", "recursor for non-constructor"))?;
            let ind = info.induct;
            if r.k || self.structure(ind).is_some() {
                let ty = self.known_type(item)?;
                let ty = self.whnf(ty)?;
                if let Val::Const(owner, ls) = self.node(self.head(ty)) {
                    if owner == ind {
                        let (ty_start, ty_len) = self.arg_span(ty);
                        let ctor = self.v(Val::Const(name, ls));
                        if ty_len < info.params as usize {
                            return Err(V2Error::invalid(
                                "UNSATURATED_MAJOR",
                                "unsaturated major premise type",
                            ));
                        }
                        let c = self.apps_from_span(ctor, ty_start, info.params as usize);
                        let mut projs = SmallArgs::new();
                        if r.k {
                            let ct = self.known_type(c)?;
                            if self.eq(ct, ty)? {
                                major = c;
                            }
                        } else if !self.prop(ty)? {
                            for i in 0..info.fields {
                                let p = self.v(Val::Proj(ind, i, major));
                                projs.push(p);
                            }
                            major = self.apps(c, &projs);
                            self.eq_impure = true;
                            self.whnf_used_k = true;
                        }
                    }
                }
            }
        }

        if r.k {
            if major == item {
                major = self.whnf(item)?;
            } else {
                self.eq_impure = true;
                self.whnf_used_k = true;
            }
        }

        let Val::Const(k, _) = self.node(self.head(major)) else {
            return Ok(CoreStep::Done(t));
        };
        let Some(&rule) = r.rules.iter().find(|rule| rule.ctor == k) else {
            return Ok(CoreStep::Done(t));
        };
        let (f_start, f_len) = self.arg_span(major);
        let Some(f_off) = f_len.checked_sub(rule.fields as usize) else {
            return Ok(CoreStep::Done(t));
        };
        self.apply_rule_spans(
            rule,
            us,
            d,
            (xs_start, pos - r.indices as usize),
            (f_start + f_off, rule.fields as usize),
            (xs_start + pos + 1, xs_len - pos - 1),
        )
    }

    #[inline(always)]
    pub(crate) fn delta_height(&self, t: V) -> Option<u32> {
        let Val::Const(n, _) = self.node(self.head(t)) else {
            return None;
        };
        if (self.p.name_flag(n) & (NAME_FLAG_DEF | NAME_FLAG_THM)) == 0 {
            return None;
        }
        let d = self.p.get(n)?;
        match d.kind {
            DeclKind::Def { height, .. } => match self.transparency {
                crate::TransparencyMode::All => Some(height),
                // Kernel IR has no `@[instance]` extension table; `Instances` matches `Default`.
                crate::TransparencyMode::Default | crate::TransparencyMode::Instances => {
                    (height > 0).then_some(height)
                }
                crate::TransparencyMode::Reducible => (height == u32::MAX).then_some(height),
            },
            DeclKind::Thm(_) => (self.transparency == crate::TransparencyMode::All).then_some(0),
            DeclKind::Axiom
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => None,
        }
    }

    pub(crate) fn delta(&mut self, t: V) -> R<V> {
        let cached = self.h.memo[t as usize].delta();
        if cached != 0 {
            return Ok(cached);
        }
        let Val::Const(n, us) = self.node(self.head(t)) else {
            return Ok(t);
        };
        let d = self.decl(n)?;
        match d.kind {
            DeclKind::Def { rhs, .. } | DeclKind::Thm(rhs) => {
                // Only Def/Thm-headed values have `core(t) == t` identically, so only
                // these variants may write the `ABS`-tagged `delta` slot in `Memo::step`.
                if !self.can_unfold_kind(d.kind) {
                    self.h.memo[t as usize].set_delta(t);
                    return Ok(t);
                }
                let root = self.root(d.params, us);
                let (args_start, args_len) = self.arg_span(t);
                let r = self.apply_source_span(rhs, root, args_start, args_len)?;
                self.h.memo[t as usize].set_delta(r);
                Ok(r)
            }
            DeclKind::Axiom
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => Ok(t),
        }
    }

    /// Full weak-head normal form (`core` + native `Nat` + `delta`), with Brent cycle detection.
    pub(crate) fn whnf(&mut self, t: V) -> R<V> {
        let cached = self.h.memo[t as usize].wh;
        if cached != 0 {
            self.check_whnf_hit(t, cached);
            return Ok(cached);
        }
        match self.node(t) {
            Val::Const(..) | Val::App(..) | Val::Let(..) | Val::Proj(..) => {
                if self.depth >= NATIVE_DEPTH_LIMIT {
                    return self.reduce_iter(t, true);
                }
                self.with_depth_guard(|this| this.whnf_inner(t))
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_) => {
                self.h.memo[t as usize].wh = t;
                Ok(t)
            }
        }
    }

    #[inline(always)]
    fn record_whnf(&mut self, t: V, v: V) {
        self.h.memo[t as usize].wh = v;
        if v != t && !self.whnf_used_k && self.transparency == crate::TransparencyMode::All {
            self.h.uf_union(t, v);
        }
    }

    #[inline]
    fn whnf_inner(&mut self, t: V) -> R<V> {
        let saved_k = self.whnf_used_k;
        self.whnf_used_k = false;
        let res = (|| -> R<V> {
            let mut v = self.core_inner(t)?;
            let mut anchor = v;
            let mut steps = 0u64;
            loop {
                let prev = self.h.memo[v as usize].wh;
                if prev != 0 {
                    self.check_whnf_hit(v, prev);
                    v = prev;
                    break;
                }
                match self.reduce_nat(v)? {
                    NatStep::Reduced(n) => {
                        v = n;
                        break;
                    }
                    NatStep::DeferDelta => {
                        break;
                    }
                    NatStep::Fallback => {}
                }
                let next = self.delta(v)?;
                if next == v {
                    break;
                }
                self.charge_step()?;
                v = self.core_inner(next)?;
                if v == anchor {
                    break;
                }
                steps += 1;
                if steps.is_power_of_two() {
                    anchor = v;
                }
            }
            self.record_whnf(t, v);
            Ok(v)
        })();
        self.whnf_used_k |= saved_k;
        res
    }

    /// Finish a recursor application once its `major` premise has been reduced.
    fn finish_iota(
        &mut self,
        t: V,
        d: DeclEntry,
        r: &RecEntry,
        us: List,
        pos: usize,
        major: V,
    ) -> R<CoreStep> {
        let Val::Const(k, _) = self.node(self.head(major)) else {
            return Ok(CoreStep::Done(t));
        };
        let Some(&rule) = r.rules.iter().find(|rule| rule.ctor == k) else {
            return Ok(CoreStep::Done(t));
        };
        let (f_start, f_len) = self.arg_span(major);
        let Some(f_off) = f_len.checked_sub(rule.fields as usize) else {
            return Ok(CoreStep::Done(t));
        };
        let (xs_start, xs_len) = self.arg_span(t);
        let Some(prefix_len) = pos.checked_sub(r.indices as usize) else {
            return Ok(CoreStep::Done(t));
        };
        let Some(tail_start) = pos.checked_add(1) else {
            return Ok(CoreStep::Done(t));
        };
        let Some(tail_len) = xs_len.checked_sub(tail_start) else {
            return Ok(CoreStep::Done(t));
        };
        self.apply_rule_spans(
            rule,
            us,
            d,
            (xs_start, prefix_len),
            (f_start + f_off, rule.fields as usize),
            (xs_start + tail_start, tail_len),
        )
    }

    /// Heap-backed iterative `core`/`whnf` fallback triggered when `self.depth >= NATIVE_DEPTH_LIMIT`.
    /// Eliminates OS-stack recursion across arbitrarily deep `Proj` / `Quot` / `App` / `iota` / `whnf` chains.
    #[cold]
    fn reduce_iter(&mut self, root: V, want_whnf: bool) -> R<V> {
        let saved_k = self.whnf_used_k;
        self.whnf_used_k = false;
        let res = self.with_depth_guard(|this| this.reduce_iter_inner(root, want_whnf));
        self.whnf_used_k |= saved_k;
        res
    }

    #[cold]
    fn reduce_iter_inner(&mut self, root: V, want_whnf: bool) -> R<V> {
        enum Goal {
            Core { root: V, cur: V },
            Whnf(V),
        }

        enum Frame {
            WhnfStep {
                orig: V,
                anchor: V,
                steps: u64,
                initialized: bool,
            },
            CoreProj {
                root: V,
                cur: V,
                idx: u32,
            },
            CoreQuot {
                root: V,
                cur: V,
                pos: usize,
            },
            CoreAppHead {
                root: V,
                cur: V,
                idx: usize,
            },
            CoreIotaMajor {
                root: V,
                cur: V,
                d: DeclEntry,
                rec_idx: u32,
                us: List,
                pos: usize,
                item: V,
            },
            CoreIotaStructType {
                root: V,
                cur: V,
                d: DeclEntry,
                rec_idx: u32,
                us: List,
                pos: usize,
                major: V,
                ctor_name: Name,
            },
            CoreIotaKType {
                root: V,
                cur: V,
                d: DeclEntry,
                rec_idx: u32,
                us: List,
                pos: usize,
                item: V,
                ctor_name: Name,
            },
            CoreIotaKMajor {
                root: V,
                cur: V,
                d: DeclEntry,
                rec_idx: u32,
                us: List,
                pos: usize,
            },
        }

        let mut stack: Vec<Frame> = Vec::new();
        let mut goal = if want_whnf {
            Goal::Whnf(root)
        } else {
            Goal::Core { root, cur: root }
        };
        let mut result: V;

        'dispatch: loop {
            if stack.len() as u32 + self.depth >= MAX_SEMANTIC_DEPTH {
                return Err(self.semantic_depth_exceeded());
            }

            match goal {
                Goal::Whnf(t) => {
                    let cached = self.h.memo[t as usize].wh;
                    if cached != 0 {
                        self.check_whnf_hit(t, cached);
                        result = cached;
                    } else if !matches!(
                        self.node(t),
                        Val::Const(..) | Val::App(..) | Val::Let(..) | Val::Proj(..)
                    ) {
                        self.h.memo[t as usize].wh = t;
                        result = t;
                    } else {
                        stack.push(Frame::WhnfStep {
                            orig: t,
                            anchor: 0,
                            steps: 0,
                            initialized: false,
                        });
                        goal = Goal::Core { root: t, cur: t };
                        continue 'dispatch;
                    }
                }
                Goal::Core {
                    root: croot,
                    mut cur,
                } => {
                    result = loop {
                        let c = self.h.memo[cur as usize].core(cur);
                        if c != 0 {
                            self.check_core_hit(cur, c);
                            self.record_core(croot, c);
                            break c;
                        }
                        match self.node(cur) {
                            Val::Let(_, _, b) => {
                                self.steps += 1;
                                if self.steps >= self.budget {
                                    return Err(V2Error::BudgetExhausted);
                                }
                                cur = b;
                                continue;
                            }
                            Val::Proj(_, idx, x) => {
                                stack.push(Frame::CoreProj {
                                    root: croot,
                                    cur,
                                    idx,
                                });
                                goal = Goal::Whnf(x);
                                continue 'dispatch;
                            }
                            Val::App(..) => {
                                let head = self.head(cur);
                                match self.node(head) {
                                    Val::Const(n, us) => {
                                        let d = self.decl(n)?;
                                        match d.kind {
                                            DeclKind::Rec(rec_idx) => {
                                                let r = &self.p.recs[rec_idx as usize];
                                                let pos = r.major();
                                                let (xs_start, xs_len) = self.arg_span(cur);
                                                if pos >= xs_len {
                                                    self.record_core(croot, cur);
                                                    if cur != croot {
                                                        self.h.memo[cur as usize].set_core(cur);
                                                    }
                                                    break cur;
                                                }
                                                let item = self.h.args[xs_start + pos];
                                                // Fast structure-eta shortcut (identical to `iota`).
                                                if let [rule] = r.rules.as_ref() {
                                                    let already_ctor = matches!(
                                                        self.node(self.head(item)),
                                                        Val::Const(k, _) if k == rule.ctor
                                                    );
                                                    if !r.k && !already_ctor {
                                                        if let Some(c) = self.p.ctor(rule.ctor) {
                                                            if self.structure(c.induct).is_some() {
                                                                if let Some(fam) =
                                                                    self.p.get(c.induct)
                                                                {
                                                                    if self.p.returns_type(fam.ty)
                                                                        && d.group == fam.group
                                                                    {
                                                                        self.eq_impure = true;
                                                                        self.whnf_used_k = true;
                                                                        let mut fields =
                                                                            SmallArgs::new();
                                                                        for i in 0..rule.fields {
                                                                            fields.push(self.v(
                                                                                Val::Proj(
                                                                                    c.induct, i,
                                                                                    item,
                                                                                ),
                                                                            ));
                                                                        }
                                                                        match self.apply_rule_with_slice_fields(
                                                                            *rule,
                                                                            us,
                                                                            d,
                                                                            (xs_start, pos),
                                                                            &fields,
                                                                            (xs_start + pos + 1, xs_len - pos - 1),
                                                                        )? {
                                                                            CoreStep::Done(res) => {
                                                                                self.record_core(
                                                                                    croot, res,
                                                                                );
                                                                                if cur != croot {
                                                                                    self.record_core(
                                                                                        cur, res,
                                                                                    );
                                                                                }
                                                                                break res;
                                                                            }
                                                                            CoreStep::Continue(
                                                                                next,
                                                                            ) => {
                                                                                self.steps += 1;
                                                                                if self.steps
                                                                                    >= self.budget
                                                                                {
                                                                                    return Err(V2Error::BudgetExhausted);
                                                                                }
                                                                                cur = next;
                                                                                continue;
                                                                            }
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                                if !r.k {
                                                    stack.push(Frame::CoreIotaMajor {
                                                        root: croot,
                                                        cur,
                                                        d,
                                                        rec_idx,
                                                        us,
                                                        pos,
                                                        item,
                                                    });
                                                    goal = Goal::Whnf(item);
                                                    continue 'dispatch;
                                                }
                                                // K-reduction path: normalize major's type iteratively on our heap stack.
                                                if r.rules.len() == 1 {
                                                    let ctor_name = r.rules[0].ctor;
                                                    if self.p.ctor(ctor_name).is_none() {
                                                        return Err(V2Error::invalid(
                                                            "BAD_REC_CTOR",
                                                            "recursor for non-constructor",
                                                        ));
                                                    }
                                                    let ty = self.known_type(item)?;
                                                    stack.push(Frame::CoreIotaKType {
                                                        root: croot,
                                                        cur,
                                                        d,
                                                        rec_idx,
                                                        us,
                                                        pos,
                                                        item,
                                                        ctor_name,
                                                    });
                                                    goal = Goal::Whnf(ty);
                                                    continue 'dispatch;
                                                }
                                                stack.push(Frame::CoreIotaKMajor {
                                                    root: croot,
                                                    cur,
                                                    d,
                                                    rec_idx,
                                                    us,
                                                    pos,
                                                });
                                                goal = Goal::Whnf(item);
                                                continue 'dispatch;
                                            }
                                            DeclKind::Quot(
                                                qk @ (QuotKind::Lift | QuotKind::Ind),
                                            ) => {
                                                let (xs_start, xs_len) = self.arg_span(cur);
                                                let pos = if qk == QuotKind::Lift { 5 } else { 4 };
                                                if xs_len <= pos {
                                                    self.record_core(croot, cur);
                                                    if cur != croot {
                                                        self.h.memo[cur as usize].set_core(cur);
                                                    }
                                                    break cur;
                                                }
                                                let major_q = self.h.args[xs_start + pos];
                                                stack.push(Frame::CoreQuot {
                                                    root: croot,
                                                    cur,
                                                    pos,
                                                });
                                                goal = Goal::Whnf(major_q);
                                                continue 'dispatch;
                                            }
                                            DeclKind::Axiom
                                            | DeclKind::Def { .. }
                                            | DeclKind::Thm(_)
                                            | DeclKind::Opaque(_)
                                            | DeclKind::Quot(QuotKind::Type | QuotKind::Ctor)
                                            | DeclKind::Ind(_)
                                            | DeclKind::Ctor(_) => {
                                                self.record_core(croot, cur);
                                                if cur != croot {
                                                    self.h.memo[cur as usize].set_core(cur);
                                                }
                                                break cur;
                                            }
                                        }
                                    }
                                    Val::Lam(..) | Val::Let(..) | Val::Proj(..) => {
                                        stack.push(Frame::CoreAppHead {
                                            root: croot,
                                            cur,
                                            idx: 0,
                                        });
                                        goal = Goal::Core {
                                            root: head,
                                            cur: head,
                                        };
                                        continue 'dispatch;
                                    }
                                    Val::Sort(_)
                                    | Val::Local(..)
                                    | Val::App(..)
                                    | Val::Pi(..)
                                    | Val::Small(_)
                                    | Val::Big(_)
                                    | Val::Str(_) => {
                                        self.record_core(croot, cur);
                                        if cur != croot {
                                            self.h.memo[cur as usize].set_core(cur);
                                        }
                                        break cur;
                                    }
                                }
                            }
                            Val::Sort(_)
                            | Val::Local(..)
                            | Val::Const(..)
                            | Val::Pi(..)
                            | Val::Lam(..)
                            | Val::Small(_)
                            | Val::Big(_)
                            | Val::Str(_) => {
                                self.record_core(croot, cur);
                                if cur != croot {
                                    self.h.memo[cur as usize].set_core(cur);
                                }
                                break cur;
                            }
                        }
                    };
                }
            }

            // Deliver `result` up the continuation stack.
            while let Some(frame) = stack.pop() {
                match frame {
                    Frame::WhnfStep {
                        orig,
                        mut anchor,
                        mut steps,
                        initialized,
                    } => {
                        let v = result;
                        if !initialized {
                            anchor = v;
                        } else {
                            if v == anchor {
                                self.record_whnf(orig, v);
                                result = v;
                                continue;
                            }
                            steps += 1;
                            if steps.is_power_of_two() {
                                anchor = v;
                            }
                        }
                        let prev = self.h.memo[v as usize].wh;
                        if prev != 0 {
                            self.check_whnf_hit(v, prev);
                            self.record_whnf(orig, prev);
                            result = prev;
                            continue;
                        }
                        match self.reduce_nat(v)? {
                            NatStep::Reduced(n) => {
                                self.record_whnf(orig, n);
                                result = n;
                                continue;
                            }
                            NatStep::DeferDelta => {
                                self.record_whnf(orig, v);
                                result = v;
                                continue;
                            }
                            NatStep::Fallback => {}
                        }
                        let next = self.delta(v)?;
                        if next == v {
                            self.record_whnf(orig, v);
                            result = v;
                            continue;
                        }
                        self.charge_step()?;
                        stack.push(Frame::WhnfStep {
                            orig,
                            anchor,
                            steps,
                            initialized: true,
                        });
                        goal = Goal::Core {
                            root: next,
                            cur: next,
                        };
                        continue 'dispatch;
                    }
                    Frame::CoreProj {
                        root: croot,
                        cur,
                        idx,
                    } => {
                        let a = self.expand_literal(result)?;
                        if let Val::Const(k, _) = self.node(self.head(a)) {
                            if let Some(ctor) = self.p.ctor(k) {
                                let Some(field) = self.arg_at(a, (ctor.params + idx) as usize)
                                else {
                                    return Err(V2Error::invalid(
                                        "PROJ_MISSING_FIELD",
                                        "constructor field missing",
                                    ));
                                };
                                self.charge_step()?;
                                goal = Goal::Core {
                                    root: croot,
                                    cur: field,
                                };
                                continue 'dispatch;
                            }
                        }
                        self.record_core(croot, cur);
                        if cur != croot {
                            self.h.memo[cur as usize].set_core(cur);
                        }
                        result = cur;
                    }
                    Frame::CoreQuot {
                        root: croot,
                        cur,
                        pos,
                    } => {
                        if let Val::Const(name, _) = self.node(self.head(result)) {
                            let kind = self.decl(name)?.kind;
                            if matches!(kind, DeclKind::Quot(QuotKind::Ctor)) {
                                if let [_, _, a] = *self.slice(result) {
                                    let (xs_start, xs_len) = self.arg_span(cur);
                                    let fn_arg = self.h.args[xs_start + 3];
                                    let f = self.app(fn_arg, a);
                                    let r = self.apps_from_span(
                                        f,
                                        xs_start + pos + 1,
                                        xs_len - pos - 1,
                                    );
                                    self.charge_step()?;
                                    goal = Goal::Core {
                                        root: croot,
                                        cur: r,
                                    };
                                    continue 'dispatch;
                                }
                            }
                        }
                        self.record_core(croot, cur);
                        if cur != croot {
                            self.h.memo[cur as usize].set_core(cur);
                        }
                        result = cur;
                    }
                    Frame::CoreAppHead {
                        root: croot,
                        cur,
                        idx,
                    } => {
                        let (xs_start, xs_len) = self.arg_span(cur);
                        match self.node(result) {
                            Val::Lam(_, s) if (s.0 & ABS) == 0 => {
                                let arg = self.h.args[xs_start + idx];
                                let env = self.extend(s.1, arg, s.0);
                                let y = self.apply_source_span(
                                    s.0,
                                    env,
                                    xs_start + idx + 1,
                                    xs_len - idx - 1,
                                )?;
                                self.charge_step()?;
                                goal = Goal::Core {
                                    root: croot,
                                    cur: y,
                                };
                                continue 'dispatch;
                            }
                            Val::Lam(_, s) => {
                                let arg = self.h.args[xs_start + idx];
                                let next_f = self.inst(s, arg)?;
                                self.charge_step()?;
                                if idx + 1 < xs_len {
                                    stack.push(Frame::CoreAppHead {
                                        root: croot,
                                        cur,
                                        idx: idx + 1,
                                    });
                                    goal = Goal::Core {
                                        root: next_f,
                                        cur: next_f,
                                    };
                                } else {
                                    goal = Goal::Core {
                                        root: croot,
                                        cur: next_f,
                                    };
                                }
                                continue 'dispatch;
                            }
                            Val::Sort(_)
                            | Val::Local(..)
                            | Val::Const(..)
                            | Val::App(..)
                            | Val::Pi(..)
                            | Val::Let(..)
                            | Val::Proj(..)
                            | Val::Small(_)
                            | Val::Big(_)
                            | Val::Str(_) => {
                                let r = self.apps_from_span(result, xs_start + idx, xs_len - idx);
                                if r == cur {
                                    self.record_core(croot, cur);
                                    if cur != croot {
                                        self.h.memo[cur as usize].set_core(cur);
                                    }
                                    result = cur;
                                } else {
                                    self.charge_step()?;
                                    goal = Goal::Core {
                                        root: croot,
                                        cur: r,
                                    };
                                    continue 'dispatch;
                                }
                            }
                        }
                    }
                    Frame::CoreIotaMajor {
                        root: croot,
                        cur,
                        d,
                        rec_idx,
                        us,
                        pos,
                        item,
                    } => {
                        let major = self.expand_literal(result)?;
                        let r = &self.p.recs[rec_idx as usize];
                        if r.rules.len() == 1
                            && !matches!(
                                self.node(self.head(major)),
                                Val::Const(n, _) if self.p.ctor(n).is_some()
                            )
                        {
                            let ctor_name = r.rules[0].ctor;
                            let info = self.p.ctor(ctor_name).ok_or_else(|| {
                                V2Error::invalid("BAD_REC_CTOR", "recursor for non-constructor")
                            })?;
                            if self.structure(info.induct).is_some() {
                                let ty = self.known_type(item)?;
                                stack.push(Frame::CoreIotaStructType {
                                    root: croot,
                                    cur,
                                    d,
                                    rec_idx,
                                    us,
                                    pos,
                                    major,
                                    ctor_name,
                                });
                                goal = Goal::Whnf(ty);
                                continue 'dispatch;
                            }
                        }
                        match self.finish_iota(cur, d, r, us, pos, major)? {
                            CoreStep::Done(res) => {
                                self.record_core(croot, res);
                                if cur != croot {
                                    self.record_core(cur, res);
                                }
                                result = res;
                            }
                            CoreStep::Continue(next) => {
                                self.charge_step()?;
                                goal = Goal::Core {
                                    root: croot,
                                    cur: next,
                                };
                                continue 'dispatch;
                            }
                        }
                    }
                    Frame::CoreIotaStructType {
                        root: croot,
                        cur,
                        d,
                        rec_idx,
                        us,
                        pos,
                        mut major,
                        ctor_name,
                    } => {
                        let ty = result;
                        let info = self.p.ctor(ctor_name).ok_or_else(|| {
                            V2Error::invalid("BAD_REC_CTOR", "recursor for non-constructor")
                        })?;
                        let ind = info.induct;
                        if let Val::Const(owner, ls) = self.node(self.head(ty)) {
                            if owner == ind {
                                let (ty_start, ty_len) = self.arg_span(ty);
                                let ctor = self.v(Val::Const(ctor_name, ls));
                                if ty_len < info.params as usize {
                                    return Err(V2Error::invalid(
                                        "UNSATURATED_MAJOR",
                                        "unsaturated major premise type",
                                    ));
                                }
                                let c = self.apps_from_span(ctor, ty_start, info.params as usize);
                                if !self.prop(ty)? {
                                    self.eq_impure = true;
                                    self.whnf_used_k = true;
                                    let mut projs = SmallArgs::new();
                                    for i in 0..info.fields {
                                        let p = self.v(Val::Proj(ind, i, major));
                                        projs.push(p);
                                    }
                                    major = self.apps(c, &projs);
                                }
                            }
                        }
                        let r = &self.p.recs[rec_idx as usize];
                        match self.finish_iota(cur, d, r, us, pos, major)? {
                            CoreStep::Done(res) => {
                                self.record_core(croot, res);
                                if cur != croot {
                                    self.record_core(cur, res);
                                }
                                result = res;
                            }
                            CoreStep::Continue(next) => {
                                self.charge_step()?;
                                goal = Goal::Core {
                                    root: croot,
                                    cur: next,
                                };
                                continue 'dispatch;
                            }
                        }
                    }
                    Frame::CoreIotaKType {
                        root: croot,
                        cur,
                        d,
                        rec_idx,
                        us,
                        pos,
                        item,
                        ctor_name,
                    } => {
                        let ty = result;
                        let info = self.p.ctor(ctor_name).ok_or_else(|| {
                            V2Error::invalid("BAD_REC_CTOR", "recursor for non-constructor")
                        })?;
                        let mut major = item;
                        if let Val::Const(owner, ls) = self.node(self.head(ty)) {
                            if owner == info.induct {
                                let (ty_start, ty_len) = self.arg_span(ty);
                                let ctor = self.v(Val::Const(ctor_name, ls));
                                if ty_len < info.params as usize {
                                    return Err(V2Error::invalid(
                                        "UNSATURATED_MAJOR",
                                        "unsaturated major premise type",
                                    ));
                                }
                                let c = self.apps_from_span(ctor, ty_start, info.params as usize);
                                let ct = self.known_type(c)?;
                                if self.eq(ct, ty)? {
                                    self.eq_impure = true;
                                    self.whnf_used_k = true;
                                    major = c;
                                }
                            }
                        }
                        if major == item {
                            stack.push(Frame::CoreIotaKMajor {
                                root: croot,
                                cur,
                                d,
                                rec_idx,
                                us,
                                pos,
                            });
                            goal = Goal::Whnf(item);
                            continue 'dispatch;
                        }
                        let r = &self.p.recs[rec_idx as usize];
                        match self.finish_iota(cur, d, r, us, pos, major)? {
                            CoreStep::Done(res) => {
                                self.record_core(croot, res);
                                if cur != croot {
                                    self.record_core(cur, res);
                                }
                                result = res;
                            }
                            CoreStep::Continue(next) => {
                                self.charge_step()?;
                                goal = Goal::Core {
                                    root: croot,
                                    cur: next,
                                };
                                continue 'dispatch;
                            }
                        }
                    }
                    Frame::CoreIotaKMajor {
                        root: croot,
                        cur,
                        d,
                        rec_idx,
                        us,
                        pos,
                    } => {
                        let r = &self.p.recs[rec_idx as usize];
                        match self.finish_iota(cur, d, r, us, pos, result)? {
                            CoreStep::Done(res) => {
                                self.record_core(croot, res);
                                if cur != croot {
                                    self.record_core(cur, res);
                                }
                                result = res;
                            }
                            CoreStep::Continue(next) => {
                                self.charge_step()?;
                                goal = Goal::Core {
                                    root: croot,
                                    cur: next,
                                };
                                continue 'dispatch;
                            }
                        }
                    }
                }
            }
            return Ok(result);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::GlobalArena;
    use crate::compute::SharedNaturals;
    use crate::nat::Primitives;
    use crate::source::OwnedProgram;
    use crate::{CheckPolicy, Scope};

    #[test]
    fn reduce_app_abs_lambda_charges_step_budget() {
        let mut arena = GlobalArena::new();
        arena.finalize_readonly();
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        let prop = c.v(Val::Sort(0));
        let l1 = c.h.levels.succ(0);
        let type0 = c.v(Val::Sort(l1));
        let mut lam = prop;
        for _ in 0..32 {
            // Abstracted binder unused in `prop` so `inst`/`replace` returns immediately via `absent`.
            let loc = c.local(type0);
            lam = c.v(Val::Lam(type0, Scope(ABS | loc, lam)));
        }
        let args = vec![prop; 32];
        let app = c.apps(lam, &args);
        c.budget = c.steps + 5;
        assert!(
            matches!(c.core(app), Err(V2Error::BudgetExhausted)),
            "ABS lambda beta reduction must respect step budget"
        );
        c.budget = u64::MAX;
        assert_eq!(c.core(app).unwrap(), prop);
        assert_eq!(c.depth, 0);
    }

    #[test]
    fn memo_16b_core_and_delta_do_not_clobber_rec_or_def() {
        use crate::types::{
            BinderInfo, ConstructorInfo, Decl, DefinitionSafety, InductiveInfo, LevelId, NameId,
            RecursorInfo, RecursorRule, ReducibilityHints,
        };
        assert_eq!(std::mem::size_of::<crate::Memo>(), 16);

        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let l1 = a.intern_level(crate::types::LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);

        // Simple 0-param, 0-field inductive `MyUnit : Type`, ctor `MyUnit.mk`, rec `MyUnit.rec`.
        let n_unit = a.intern_name_str(NameId::ANONYMOUS, "MyUnit");
        let n_mk = a.intern_name_str(n_unit, "mk");
        let n_rec = a.intern_name_str(n_unit, "rec");
        let n_motive = a.intern_name_str(NameId::ANONYMOUS, "motive");
        let n_minor = a.intern_name_str(NameId::ANONYMOUS, "h");
        let n_t = a.intern_name_str(NameId::ANONYMOUS, "t");
        let e_unit = a.intern_const(n_unit, &[]);
        let e_mk = a.intern_const(n_mk, &[]);
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let motive_ty = a.intern_forall(n_t, e_unit, type0, BinderInfo::Default);
        let minor_ty = a.intern_app(b0, e_mk);
        let b2 = a.intern_bvar(2);
        let res_ty = a.intern_app(b2, b0);
        let rec_ty_2 = a.intern_forall(n_t, e_unit, res_ty, BinderInfo::Default);
        let rec_ty_1 = a.intern_forall(n_minor, minor_ty, rec_ty_2, BinderInfo::Default);
        let rec_ty = a.intern_forall(n_motive, motive_ty, rec_ty_1, BinderInfo::Default);
        // rhs = λ motive h => h
        let rhs_inner = a.intern_lam(n_minor, minor_ty, b0, BinderInfo::Default);
        let rhs = a.intern_lam(n_motive, motive_ty, rhs_inner, BinderInfo::Default);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_unit,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_unit]),
                ctors: Box::new([n_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: n_mk,
                level_params: Box::new([]),
                ty: e_unit,
                indep_ind: n_unit,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: n_rec,
                level_params: Box::new([]),
                ty: rec_ty,
                all: Box::new([n_unit]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: n_mk,
                    nfields: 0,
                    rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        // Def `d : Type := Prop`
        let n_def = a.intern_name_str(NameId::ANONYMOUS, "d");
        a.push_decl(Decl::Definition {
            name: n_def,
            level_params: Box::new([]),
            ty: type0,
            val: prop,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_def]),
        });
        let _ = b1;
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;

        // 1. Def: delta then core, and core then delta, both preserve exact values in 16B Memo.
        let v_def = c.v(Val::Const(n_def.0, 0));
        let v_prop = c.v(Val::Sort(0));
        assert_eq!(c.core(v_def).unwrap(), v_def);
        assert_eq!(c.delta(v_def).unwrap(), v_prop);
        assert_eq!(c.core(v_def).unwrap(), v_def);
        assert_eq!(c.delta(v_def).unwrap(), v_prop);

        // 2. Rec application: calling `delta(rec_app)` BEFORE `core(rec_app)` MUST NOT write
        //    an `ABS` delta sentinel that blocks subsequent iota reduction in `core(rec_app)`!
        let v_rec = c.v(Val::Const(n_rec.0, 0));
        let v_unit = c.v(Val::Const(n_unit.0, 0));
        let v_mk = c.v(Val::Const(n_mk.0, 0));
        let l1 = c.h.levels.succ(0);
        let v_type0 = c.v(Val::Sort(l1));
        let loc_u = c.local(v_unit);
        let v_motive = c.v(Val::Lam(v_unit, Scope(ABS | loc_u, v_type0)));
        let rec_app = c.apps(v_rec, &[v_motive, v_prop, v_mk]);
        assert_eq!(c.delta(rec_app).unwrap(), rec_app);
        assert_eq!(
            c.core(rec_app).unwrap(),
            v_prop,
            "delta() on Rec must never clobber Memo::step and prevent iota reduction"
        );
    }
}
