//! Bidirectional type checking (`check`, `infer`, `known_type`, `sort`, `prop`)
//! directly in the unified `Val` domain.
//!
//! Includes iterative chain peeling for `Let`, `Lam`, and `Pi` telescopes so
//! deeply nested terms never exhaust native stack frames.

use super::level::U;
use super::locals::merge;
use super::source::{
    DeclEntry, DeclKind, List, Name, BVAR_MASK, E, HIGH_USE, OPEN_LEVELS, SORT_ARITY_MASK,
    SORT_ARITY_NONE, SORT_ARITY_TYPE_BIT, TAG_BVAR, TAG_LAM, TAG_PI,
};
use super::{
    Check, Env, Scope, SmallArgs, V2Error, Val, ABS, MAX_SEMANTIC_DEPTH, NATIVE_DEPTH_LIMIT, R, V,
};

const CHECKED_BINDERS_BITS: u32 = 15;
const CHECKED_BINDERS_LEN: usize = 1 << CHECKED_BINDERS_BITS;

impl Check<'_> {
    #[inline]
    fn decl_ctx(&mut self, d: DeclEntry) -> Env {
        // Canonical positional universe params `1..=k` allow unrelated declarations
        // in the same worker chunk to share memoized values and equality results.
        // Quot declarations keep source param names for structural signature checks.
        if matches!(d.kind, DeclKind::Quot(_)) {
            self.fresh(d).1
        } else if d.params == 0 {
            0
        } else {
            let n = self.p.lists.get(d.params).len();
            let mut xs = SmallArgs::new();
            for i in 1..=n {
                xs.push(self.h.levels.param(i as u32));
            }
            let args = self.h.levels.lists.intern(&xs);
            self.root(d.params, args)
        }
    }

    pub(crate) fn declaration(&mut self, d: DeclEntry) -> R<()> {
        let ctx = self.decl_ctx(d);
        match d.kind {
            DeclKind::Thm(e)
                if self.depth < NATIVE_DEPTH_LIMIT
                    && self.p.expr(d.ty).tag() == TAG_PI
                    && self.p.expr(e).tag() == TAG_LAM =>
            {
                return self.declaration_check_raw(d.ty, e, ctx, true);
            }
            DeclKind::Def { rhs: e, .. } | DeclKind::Opaque(e)
                if self.depth < NATIVE_DEPTH_LIMIT
                    && self.p.expr(d.ty).tag() == TAG_PI
                    && self.p.expr(e).tag() == TAG_LAM =>
            {
                return self.declaration_check_raw(d.ty, e, ctx, false);
            }
            DeclKind::Axiom
            | DeclKind::Def { .. }
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => {}
        }
        let ty = self.eval(d.ty, ctx)?;
        let level = self.sort(ty)?;
        match d.kind {
            DeclKind::Axiom => Ok(()),
            DeclKind::Thm(e) => {
                if level != 0 {
                    return Err(V2Error::invalid(
                        "NON_PROP_THEOREM",
                        "theorem type is not a proposition",
                    ));
                }
                let rhs = self.eval(e, ctx)?;
                self.check(rhs, ty)
            }
            DeclKind::Def { rhs: e, .. } | DeclKind::Opaque(e) => {
                let rhs = self.eval(e, ctx)?;
                self.check(rhs, ty)
            }
            DeclKind::Quot(qk) => self.quotient(d, qk, ty),
            DeclKind::Ind(_) | DeclKind::Ctor(_) | DeclKind::Rec(_) => Err(V2Error::invalid(
                "ORPHAN_IND_DECL",
                "orphaned structural declaration",
            )),
        }
    }

    /// Direct lockstep raw `TAG_PI`/`TAG_LAM` declaration checker: avoids building outermost
    /// `Val::Pi`/`Val::Lam` closures, `capture()`, `checked_binders`, and duplicate domain
    /// evaluation/sorting while preserving exact type-before-body error precedence.
    #[inline(never)]
    fn declaration_check_raw(&mut self, ty_e: E, rhs_e: E, ctx: Env, is_thm: bool) -> R<()> {
        let mut dom_levels = SmallArgs::new();
        let mut te = ty_e;
        let mut ve = rhs_e;
        let mut tenv = ctx;
        let mut venv = ctx;
        while self.p.expr(te).tag() == TAG_PI && self.p.expr(ve).tag() == TAG_LAM {
            let tnode = self.p.expr(te);
            let vnode = self.p.expr(ve);
            if tnode.a() != vnode.a() {
                break;
            }
            self.tick_step()?;
            let dom = self.eval(tnode.a(), tenv)?;
            let uk = self.sort(dom)?;
            dom_levels.push(uk);
            let next_te = tnode.b();
            let next_ve = vnode.b();
            let tu = self.p.uses[next_te as usize];
            let vu = self.p.uses[next_ve as usize];
            let t_zero = (tu & BVAR_MASK) == 0;
            let v_zero = (vu & BVAR_MASK) == 0;
            let t_b0 = (tu & 1) != 0;
            let v_b0 = (vu & 1) != 0;
            let x = if !t_b0 && !v_b0 {
                1
            } else {
                let used_top = merge(
                    merge(self.h.env[tenv as usize].top, self.h.env[venv as usize].top),
                    self.top(dom),
                );
                self.eigen(dom, used_top)
            };
            let was_same = tenv == venv;
            let next_tenv = self.extend(tenv, x, next_te);
            let same_env = was_same && t_zero == v_zero && (t_zero || t_b0 == v_b0);
            let next_venv = if same_env {
                next_tenv
            } else {
                self.extend(venv, x, next_ve)
            };
            te = next_te;
            ve = next_ve;
            tenv = next_tenv;
            venv = next_venv;
        }
        // Finish verifying the remaining type telescope before checking the body.
        let mut rem_te = te;
        let mut rem_tenv = tenv;
        while self.p.expr(rem_te).tag() == TAG_PI {
            self.tick_step()?;
            let pi = self.p.expr(rem_te);
            let dom = self.eval(pi.a(), rem_tenv)?;
            let uk = self.sort(dom)?;
            dom_levels.push(uk);
            let next_e = pi.b();
            let xk = if (self.p.uses[next_e as usize] & 1) == 0 {
                1
            } else {
                self.eigen(dom, self.h.env[rem_tenv as usize].top)
            };
            rem_te = next_e;
            rem_tenv = self.extend(rem_tenv, xk, rem_te);
        }
        let tail = self.eval(rem_te, rem_tenv)?;
        let mut level = self.sort(tail)?;
        if level != 0 {
            for &uk in dom_levels.iter().rev() {
                level = self.h.levels.imax(uk, level);
            }
        }
        if is_thm && level != 0 {
            return Err(V2Error::invalid(
                "NON_PROP_THEOREM",
                "theorem type is not a proposition",
            ));
        }
        let target_ty = if rem_te == te {
            tail
        } else {
            self.eval(te, tenv)?
        };
        let rhs = self.eval(ve, venv)?;
        self.check(rhs, target_ty)
    }

    /// Pass 2a for `OleanLibrary` compiler-generated partial definitions: verify `ty : Sort _`.
    pub(crate) fn declaration_type_only(&mut self, d: DeclEntry) -> R<()> {
        let ctx = self.decl_ctx(d);
        let ty = self.eval(d.ty, ctx)?;
        let _ = self.sort(ty)?;
        Ok(())
    }

    /// Pass 2b for `OleanLibrary` compiler-generated partial definitions: verify `val : ty`.
    pub(crate) fn declaration_body_only(&mut self, d: DeclEntry) -> R<()> {
        let ctx = self.decl_ctx(d);
        let ty = self.eval(d.ty, ctx)?;
        match d.kind {
            DeclKind::Opaque(e) | DeclKind::Def { rhs: e, .. } => {
                let rhs = self.eval(e, ctx)?;
                self.check(rhs, ty)
            }
            DeclKind::Axiom
            | DeclKind::Thm(_)
            | DeclKind::Quot(_)
            | DeclKind::Ind(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => Ok(()),
        }
    }

    #[inline(always)]
    pub(crate) fn sort(&mut self, t: V) -> R<U> {
        if self.verify_active() {
            self.verify_infer_cache_if_hit(t)?;
        }
        let ty = self.infer(t)?;
        if let Val::Sort(l) = self.node(ty) {
            return Ok(l);
        }
        self.sort_miss(t, ty)
    }

    #[inline(never)]
    fn sort_miss(&mut self, t: V, ty: V) -> R<U> {
        let w = self.whnf(ty)?;
        match self.node(w) {
            Val::Sort(l) => Ok(l),
            Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => Err(V2Error::invalid(
                "NOT_A_SORT",
                format!(
                    "expected a type, got {} : {}",
                    self.describe(t, 4),
                    self.describe(w, 4)
                ),
            )),
        }
    }

    /// Conversion-only type synthesis for terms already known to be well typed.
    /// Result is tagged with `ABS` in `memo[v].ty` so it can NEVER bypass
    /// full verification in `infer()` or `check()`.
    #[inline(always)]
    pub(crate) fn known_type(&mut self, v: V) -> R<V> {
        let ty = self.h.memo[v as usize].ty;
        if ty != 0 {
            let out = ty & !ABS;
            if self.verify_active() {
                self.verify_known_type_hit(v, out)?;
            }
            return Ok(out);
        }
        self.known_type_miss(v)
    }

    #[inline(never)]
    fn known_type_miss(&mut self, v: V) -> R<V> {
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.known_type_iter(v);
        }
        let t = match self.node(v) {
            Val::Local(_, ty) => ty,
            Val::Sort(l) => {
                let up = self.h.levels.succ(l);
                self.v(Val::Sort(up))
            }
            Val::Const(n, us) => self.const_type(n, us)?,
            Val::Small(_) | Val::Big(_) => self.v(Val::Const(self.prim.nat, 0)),
            Val::Str(_) => self.v(Val::Const(self.prim.string, 0)),
            Val::Bytes(_) => self.v(Val::Const(self.prim.byte_array, 0)),
            Val::App(..) | Val::Pi(..) | Val::Lam(..) | Val::Let(..) | Val::Proj(..) => {
                self.with_depth_guard(|this| this.known_type_inner(v))?
            }
        };
        self.h.memo[v as usize].ty = t | ABS;
        Ok(t)
    }

    /// Recompute `known_type(v)` bypassing `self.h.memo[v].ty` without adding a second
    /// call site to `known_type_inner` (preserving single-caller LLVM inlining).
    #[cfg(any(test, feature = "verify-caches"))]
    #[cold]
    #[inline(never)]
    pub(crate) fn known_type_uncached(&mut self, v: V) -> R<V> {
        let saved = self.h.memo[v as usize].ty;
        self.h.memo[v as usize].ty = 0;
        let res = self.known_type(v);
        self.h.memo[v as usize].ty = saved;
        res
    }

    #[inline(always)]
    fn known_type_inner(&mut self, v: V) -> R<V> {
        match self.node(v) {
            Val::App(..) => self.infer_app::<false>(v),
            Val::Pi(d, s) => {
                if (s.0 & ABS) != 0 {
                    let x = self.eigen(d, self.top(v));
                    let b = self.inst(s, x)?;
                    let w = self.known_sort(b)?;
                    if w == 0 {
                        return Ok(self.v(Val::Sort(0)));
                    }
                    let u = self.known_sort(d)?;
                    let level = self.h.levels.imax(u, w);
                    return Ok(self.v(Val::Sort(level)));
                }
                let x0 = if (self.p.uses[s.0 as usize] & 1) == 0 {
                    1
                } else {
                    self.eigen(d, self.top(v))
                };
                let mut e = s.0;
                let mut env = self.extend(s.1, x0, e);
                if self.p.expr(e).tag() != TAG_PI {
                    let b = self.eval(e, env)?;
                    let w = self.known_sort(b)?;
                    if w == 0 {
                        return Ok(self.v(Val::Sort(0)));
                    }
                    let u = self.known_sort(d)?;
                    let level = self.h.levels.imax(u, w);
                    return Ok(self.v(Val::Sort(level)));
                }
                // Peel contiguous raw `TAG_PI` spines without intermediate `Val::Pi` / `capture()`
                // allocations, and skip all domain `known_sort` calls when the body is `Prop`.
                let mut doms = SmallArgs::new();
                doms.push(d);
                while self.p.expr(e).tag() == TAG_PI {
                    self.tick_step()?;
                    let pi = self.p.expr(e);
                    let dom = self.eval(pi.a(), env)?;
                    doms.push(dom);
                    let next_e = pi.b();
                    let xk = if (self.p.uses[next_e as usize] & 1) == 0 {
                        1
                    } else {
                        self.eigen(dom, self.h.env[env as usize].top)
                    };
                    e = next_e;
                    env = self.extend(env, xk, e);
                }
                let tail = self.eval(e, env)?;
                let mut level = self.known_sort(tail)?;
                if level == 0 {
                    return Ok(self.v(Val::Sort(0)));
                }
                for &dom in doms.iter().rev() {
                    let uk = self.known_sort(dom)?;
                    level = self.h.levels.imax(uk, level);
                }
                Ok(self.v(Val::Sort(level)))
            }
            Val::Lam(d, s) => {
                if (s.0 & ABS) == 0 && self.p.expr(s.0).tag() == TAG_LAM {
                    let mut xs = SmallArgs::new();
                    let x0 = self.eigen(d, self.top(v));
                    let mut bound_top = merge(self.top(v), self.top(x0));
                    xs.push(x0);
                    let mut e = s.0;
                    let mut env = self.extend(s.1, x0, e);
                    while self.p.expr(e).tag() == TAG_LAM {
                        self.tick_step()?;
                        let lam = self.p.expr(e);
                        let dom = self.eval(lam.a(), env)?;
                        let xk = self.eigen(dom, merge(self.h.env[env as usize].top, bound_top));
                        bound_top = merge(bound_top, self.top(xk));
                        xs.push(xk);
                        e = lam.b();
                        env = self.extend(env, xk, e);
                    }
                    let b = self.eval(e, env)?;
                    let ty = self.known_type(b)?;
                    Ok(self.pis(&xs, ty))
                } else {
                    let x = self.eigen(d, self.top(v));
                    let b = self.inst(s, x)?;
                    let ty = self.known_type(b)?;
                    Ok(self.abstract_pi(x, ty))
                }
            }
            Val::Let(_, _, mut b) => {
                while let Val::Let(_, _, next) = self.node(b) {
                    let m = self.h.memo[b as usize].ty;
                    if m != 0 {
                        return Ok(m & !ABS);
                    }
                    b = next;
                }
                self.known_type(b)
            }
            Val::Proj(n, i, x) => self.project_type(n, i, x, true),
            Val::Local(..)
            | Val::Sort(_)
            | Val::Const(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => unreachable!("leaf cases handled in known_type"),
        }
    }

    fn known_sort(&mut self, v: V) -> R<U> {
        let t = self.known_type(v)?;
        if let Val::Sort(l) = self.node(t) {
            return Ok(l);
        }
        let w = self.whnf(t)?;
        match self.node(w) {
            Val::Sort(l) => Ok(l),
            Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => Err(V2Error::invalid("NOT_A_SORT", "expected a sort")),
        }
    }

    #[inline]
    pub(crate) fn prop(&mut self, mut t: V) -> R<bool> {
        let mut pi_peeled = 0u32;
        loop {
            match self.node(t) {
                Val::Sort(_) => return Ok(false),
                Val::Pi(d, s) if pi_peeled < 64 => {
                    // For any well-typed `∀ x : d, body`, `Sort(imax(u, w)) == Prop` iff `w == 0`.
                    // Peeling raw `TAG_PI` telescopes avoids intermediate `Val::Pi` / `capture()`
                    // allocations and skips evaluating unused non-dependent domains altogether.
                    pi_peeled += 1;
                    if (s.0 & ABS) == 0 {
                        let x0 = if (self.p.uses[s.0 as usize] & 1) == 0 {
                            1
                        } else {
                            self.eigen(d, self.top(t))
                        };
                        let mut e = s.0;
                        let mut env = self.extend(s.1, x0, e);
                        while pi_peeled < 64 && self.p.expr(e).tag() == TAG_PI {
                            pi_peeled += 1;
                            let pi = self.p.expr(e);
                            let next_e = pi.b();
                            let xk = if (self.p.uses[next_e as usize] & 1) == 0 {
                                1
                            } else {
                                let dom = self.eval(pi.a(), env)?;
                                self.eigen(dom, self.h.env[env as usize].top)
                            };
                            e = next_e;
                            env = self.extend(env, xk, e);
                        }
                        t = self.eval(e, env)?;
                    } else {
                        let x = self.eigen(d, self.top(t));
                        t = self.inst(s, x)?;
                    }
                    continue;
                }
                Val::Const(n, us) => {
                    if let Some(&idx) = self.p.by_name.get(n as usize) {
                        if idx < self.limit && idx < super::source::PARTIAL_BIT {
                            let ix = idx as usize;
                            let sa = self.p.decl_sort_arity[ix];
                            if sa != SORT_ARITY_NONE && (sa & SORT_ARITY_MASK) == 0 {
                                let d = self.p.decls[ix];
                                if self.p.lists.get(d.params).len()
                                    == self.h.levels.lists.get(us).len()
                                {
                                    return Ok((sa & SORT_ARITY_TYPE_BIT) == 0);
                                }
                            } else if let DeclKind::Ind(iidx) = self.p.decls[ix].kind {
                                let d = self.p.decls[ix];
                                let ind = &self.p.inds[iidx as usize];
                                if ind.params == 0
                                    && ind.indices == 0
                                    && self.p.lists.get(d.params).len()
                                        == self.h.levels.lists.get(us).len()
                                {
                                    if ind.returns_prop {
                                        return Ok(true);
                                    }
                                    if ind.returns_type {
                                        return Ok(false);
                                    }
                                }
                            }
                        }
                    }
                }
                Val::App(f, _, arity) => {
                    if let Val::Const(n, us) = self.node(f) {
                        if let Some(&idx) = self.p.by_name.get(n as usize) {
                            if idx < self.limit && idx < super::source::PARTIAL_BIT {
                                let ix = idx as usize;
                                let sa = self.p.decl_sort_arity[ix];
                                if sa != SORT_ARITY_NONE && u32::from(sa & SORT_ARITY_MASK) == arity
                                {
                                    let d = self.p.decls[ix];
                                    if self.p.lists.get(d.params).len()
                                        == self.h.levels.lists.get(us).len()
                                    {
                                        return Ok((sa & SORT_ARITY_TYPE_BIT) == 0);
                                    }
                                } else if let DeclKind::Ind(iidx) = self.p.decls[ix].kind {
                                    let d = self.p.decls[ix];
                                    let ind = &self.p.inds[iidx as usize];
                                    if ind.params.checked_add(ind.indices) == Some(arity)
                                        && self.p.lists.get(d.params).len()
                                            == self.h.levels.lists.get(us).len()
                                    {
                                        if ind.returns_prop {
                                            return Ok(true);
                                        }
                                        if ind.returns_type {
                                            return Ok(false);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Val::Local(..)
                | Val::Pi(..)
                | Val::Lam(..)
                | Val::Let(..)
                | Val::Proj(..)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_)
                | Val::Bytes(_) => {}
            }
            return Ok(self.known_sort(t)? == 0);
        }
    }

    /// Bidirectional checking `v : t` with fast non-binder path and iterative peeling for `Lam`/`Let`.
    #[inline(always)]
    pub(crate) fn check(&mut self, v: V, t: V) -> R<()> {
        let known = self.h.memo[v as usize].ty;
        if t == known {
            if self.verify_active() {
                self.verify_infer_hit(v, known)?;
            }
            return Ok(());
        }
        self.check_miss(v, t, known)
    }

    #[inline(never)]
    fn check_miss(&mut self, v: V, t: V, known: V) -> R<()> {
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.check_iter(v, t);
        }
        if (known == 0 || (known & ABS) != 0) && matches!(self.node(v), Val::Lam(..) | Val::Let(..))
        {
            return self.check_binders(v, t);
        }
        self.check_inferred(v, t)
    }

    #[inline(always)]
    fn check_inferred(&mut self, v: V, t: V) -> R<()> {
        if self.verify_active() {
            self.verify_infer_cache_if_hit(v)?;
        }
        {
            let ty = self.infer(v)?;
            if !self.eq(ty, t)? {
                return Err(V2Error::invalid(
                    "TYPE_MISMATCH",
                    format!(
                        "type mismatch: {} has type {} but expected {}",
                        self.describe(v, 4),
                        self.describe(ty, 5),
                        self.describe(t, 5)
                    ),
                ));
            }
        }
        Ok(())
    }

    #[inline(always)]
    fn get_checked_binder(&self, v: V) -> Option<V> {
        let idx = (v.wrapping_mul(0x9e37_79b1) >> (32 - CHECKED_BINDERS_BITS)) as usize;
        if let Some(&(k, t)) = self.h.checked_binders.get(idx) {
            if k == v {
                return Some(t);
            }
        }
        None
    }

    #[inline(always)]
    fn put_checked_binder(&mut self, v: V, t: V) {
        if self.h.checked_binders.is_empty() {
            self.h.checked_binders = vec![(0, 0); CHECKED_BINDERS_LEN];
        }
        let idx = (v.wrapping_mul(0x9e37_79b1) >> (32 - CHECKED_BINDERS_BITS)) as usize;
        self.h.checked_binders[idx] = (v, t);
    }

    #[inline(never)]
    fn check_binders(&mut self, mut v: V, mut t: V) -> R<()> {
        let mut peeled_first: Option<(V, V)> = None;
        let mut peeled_rest: Vec<(V, V)> = Vec::new();
        loop {
            let known = self.h.memo[v as usize].ty;
            if t == known {
                if self.verify_active() {
                    self.verify_infer_hit(v, known)?;
                }
                break;
            }
            if known == 0 || (known & ABS) != 0 {
                if matches!(self.node(v), Val::Lam(..) | Val::Let(..)) {
                    if let Some(prev) = self.get_checked_binder(v) {
                        if self.eq(prev, t)? {
                            break;
                        }
                    }
                }
                match self.node(v) {
                    Val::Lam(d, s) => {
                        let (e, r) = self.pi(t)?;
                        if d != e {
                            self.sort(d)?;
                            if !self.eq(d, e)? {
                                return Err(V2Error::invalid(
                                    "LAM_DOM_MISMATCH",
                                    format!(
                                        "lambda domain mismatch {} vs {}",
                                        self.describe(d, 4),
                                        self.describe(e, 4)
                                    ),
                                ));
                            }
                        }
                        if peeled_first.is_none() {
                            peeled_first = Some((v, t));
                        } else {
                            peeled_rest.push((v, t));
                        }
                        if (s.0 & ABS) == 0 && (r.0 & ABS) == 0 {
                            let x0 = if (self.p.uses[s.0 as usize] & 1) == 0
                                && (self.p.uses[r.0 as usize] & 1) == 0
                            {
                                1
                            } else {
                                self.eigen(d, merge(self.top(v), self.top(t)))
                            };
                            let mut ve = s.0;
                            let mut venv = self.extend(s.1, x0, ve);
                            let mut te = r.0;
                            let mut tenv = self.extend(r.1, x0, te);
                            while self.p.expr(ve).tag() == TAG_LAM
                                && self.p.expr(te).tag() == TAG_PI
                            {
                                self.tick_step()?;
                                let vnode = self.p.expr(ve);
                                let tnode = self.p.expr(te);
                                let vdom = vnode.a();
                                let tdom = tnode.a();
                                let next_ve = vnode.b();
                                let next_te = tnode.b();
                                let unused = (self.p.uses[next_ve as usize] & 1) == 0
                                    && (self.p.uses[next_te as usize] & 1) == 0;
                                let same_dom = vdom == tdom
                                    && (venv == tenv
                                        || (self.p.uses[vdom as usize]
                                            & (BVAR_MASK | OPEN_LEVELS))
                                            == 0
                                        || self.eval_cache_key(vdom, venv)
                                            == self.eval_cache_key(tdom, tenv));
                                let x = if same_dom {
                                    if unused {
                                        1
                                    } else {
                                        let vd = self.eval(vdom, venv)?;
                                        let used_top = merge(
                                            merge(
                                                self.h.env[venv as usize].top,
                                                self.h.env[tenv as usize].top,
                                            ),
                                            self.top(vd),
                                        );
                                        self.eigen(vd, used_top)
                                    }
                                } else {
                                    let vd = self.eval(vdom, venv)?;
                                    let td = self.eval(tdom, tenv)?;
                                    if vd != td {
                                        self.sort(vd)?;
                                        if !self.eq(vd, td)? {
                                            return Err(V2Error::invalid(
                                                "LAM_DOM_MISMATCH",
                                                format!(
                                                    "lambda domain mismatch {} vs {}",
                                                    self.describe(vd, 4),
                                                    self.describe(td, 4)
                                                ),
                                            ));
                                        }
                                    }
                                    if unused {
                                        1
                                    } else {
                                        let used_top = merge(
                                            merge(
                                                self.h.env[venv as usize].top,
                                                self.h.env[tenv as usize].top,
                                            ),
                                            self.top(td),
                                        );
                                        self.eigen(vd, used_top)
                                    }
                                };
                                ve = next_ve;
                                venv = self.extend(venv, x, ve);
                                te = next_te;
                                tenv = self.extend(tenv, x, te);
                            }
                            t = self.eval(te, tenv)?;
                            v = self.eval(ve, venv)?;
                            continue;
                        }
                        let x = self.eigen(d, merge(self.top(v), self.top(t)));
                        let rhs = self.inst(s, x)?;
                        let out = self.inst(r, x)?;
                        v = rhs;
                        t = out;
                        continue;
                    }
                    Val::Let(d, x, b) => {
                        self.with_native_frame(|this| {
                            this.sort(d)?;
                            this.check(x, d)
                        })?;
                        if peeled_first.is_none() {
                            peeled_first = Some((v, t));
                        } else {
                            peeled_rest.push((v, t));
                        }
                        v = b;
                        continue;
                    }
                    Val::Sort(_)
                    | Val::Local(..)
                    | Val::Const(..)
                    | Val::App(..)
                    | Val::Pi(..)
                    | Val::Proj(..)
                    | Val::Small(_)
                    | Val::Big(_)
                    | Val::Str(_)
                    | Val::Bytes(_) => {}
                }
            }
            self.check_inferred(v, t)?;
            break;
        }
        if let Some((bv, bt)) = peeled_first {
            self.put_checked_binder(bv, bt);
        }
        for (bv, bt) in peeled_rest {
            self.put_checked_binder(bv, bt);
        }
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn pi(&mut self, t: V) -> R<(V, Scope)> {
        if let Val::Pi(d, s) = self.node(t) {
            return Ok((d, s));
        }
        let cached = self.h.memo[t as usize].wh_raw();
        if cached != 0 && (cached & ABS) == 0 {
            if let Val::Pi(d, s) = self.node(cached) {
                return Ok((d, s));
            }
        }
        self.pi_miss(t)
    }

    #[inline(never)]
    fn pi_miss(&mut self, t: V) -> R<(V, Scope)> {
        let ty = self.whnf(t)?;
        match self.node(ty) {
            Val::Pi(d, s) => Ok((d, s)),
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => Err(V2Error::invalid(
                "FUNCTION_EXPECTED",
                format!("expected function type, got {}", self.describe(ty, 5)),
            )),
        }
    }

    pub(crate) fn const_type(&mut self, n: Name, us: List) -> R<V> {
        let d = self.decl(n)?;
        if self.p.lists.get(d.params).len() != self.h.levels.lists.get(us).len() {
            return Err(V2Error::invalid(
                "LEVEL_ARITY",
                format!("wrong number of universes for {}", self.p.display_name(n)),
            ));
        }
        let root = if (self.p.uses[d.ty as usize] & OPEN_LEVELS) != 0 {
            self.root(d.params, us)
        } else {
            0
        };
        self.eval(d.ty, root)
    }

    /// Walk saturated application spines over raw `Pi` source telescopes,
    /// allocating only the final instantiated codomain type (and avoiding `Binding`
    /// allocation altogether on pre-classified binder-free `Pi` telescopes).
    fn infer_app<const VERIFY: bool>(&mut self, v: V) -> R<V> {
        let Val::App(f, start, n) = self.node(v) else {
            unreachable!("infer_app requires Val::App")
        };
        let mut i = start as usize;
        let end = i + n as usize;
        let mut ty: V = 0;
        if VERIFY {
            if let Val::Const(cn, us) = self.node(f) {
                let d = self.decl(cn)?;
                if self.p.lists.get(d.params).len() != self.h.levels.lists.get(us).len() {
                    return Err(V2Error::invalid(
                        "LEVEL_ARITY",
                        format!("wrong number of universes for {}", self.p.display_name(cn)),
                    ));
                }
                let mut e = d.ty;
                if self.p.expr(e).tag() == TAG_PI {
                    let start_i = i;
                    let ty_open_lvls = (self.p.uses[e as usize] & OPEN_LEVELS) != 0;
                    let mut env = if ty_open_lvls {
                        self.root(d.params, us)
                    } else {
                        0
                    };
                    let mut peeled = 0usize;
                    while i < end {
                        let pi = self.p.expr(e);
                        if pi.tag() != TAG_PI {
                            break;
                        }
                        let dom_e = pi.a();
                        let dn = self.p.expr(dom_e);
                        let dom = if dn.tag() == TAG_BVAR && (dn.b() as usize) < peeled {
                            self.h.args[start_i + peeled - 1 - (dn.b() as usize)]
                        } else if dn.tag() != TAG_BVAR {
                            self.eval_loaded_non_bvar(dom_e, dn, env)?
                        } else {
                            self.slot(env, dn.b())?
                        };
                        let x = self.h.args[i];
                        self.check(x, dom)?;
                        e = pi.b();
                        peeled += 1;
                        i += 1;
                        let u = self.p.uses[e as usize];
                        if (u & (BVAR_MASK | OPEN_LEVELS)) == 0 {
                            env = 0;
                        } else if i < end
                            || ((u & BVAR_MASK) != 0 && {
                                let en = self.p.expr(e);
                                en.tag() != TAG_BVAR || (en.b() as usize) >= peeled
                            })
                        {
                            if peeled == 1 && (u & OPEN_LEVELS) == 0 {
                                env = 0;
                            }
                            env = self.extend_with_uses(env, x, u);
                        }
                    }
                    let tail_node = self.p.expr(e);
                    if tail_node.tag() == TAG_BVAR {
                        let idx = tail_node.b() as usize;
                        if idx < peeled {
                            ty = self.h.args[start_i + peeled - 1 - idx];
                        }
                    }
                    if ty == 0 {
                        ty = self.eval(e, env)?;
                    }
                }
            } else {
                let fm = self.h.memo[f as usize].ty;
                if fm != 0 && (fm & ABS) == 0 {
                    if self.verify_active() {
                        self.verify_infer_hit(f, fm)?;
                    }
                    ty = fm;
                }
            }
        } else if let Val::Const(cn, us) = self.node(f) {
            let d = self.decl(cn)?;
            if self.p.lists.get(d.params).len() != self.h.levels.lists.get(us).len() {
                return Err(V2Error::invalid(
                    "LEVEL_ARITY",
                    format!("wrong number of universes for {}", self.p.display_name(cn)),
                ));
            }
            let mut e = d.ty;
            if self.p.expr(e).tag() == TAG_PI {
                let start_i = i;
                let mut bodies = [0u32; 16];
                let mut peeled = 0usize;
                while i < end {
                    let pi = self.p.expr(e);
                    if pi.tag() != TAG_PI {
                        break;
                    }
                    e = pi.b();
                    if peeled < 16 {
                        bodies[peeled] = e;
                    }
                    peeled += 1;
                    i += 1;
                }
                let tail_node = self.p.expr(e);
                if tail_node.tag() == TAG_BVAR {
                    let idx = tail_node.b() as usize;
                    if idx < peeled {
                        ty = self.h.args[start_i + peeled - 1 - idx];
                    }
                }
                if ty == 0 {
                    let u = self.p.uses[e as usize];
                    let root_env = if (u & OPEN_LEVELS) != 0 {
                        self.root(d.params, us)
                    } else {
                        0
                    };
                    if (u & BVAR_MASK) == 0 {
                        ty = self.eval(e, root_env)?;
                    } else if (u & HIGH_USE) == 0 && peeled > 0 {
                        let need = u & BVAR_MASK;
                        let max_bvar = (u32::BITS - 1 - need.leading_zeros()) as usize;
                        let mut env = root_env;
                        if max_bvar < peeled {
                            for bvar in (0..=max_bvar).rev() {
                                let slot = if (need & (1u32 << bvar)) != 0 {
                                    self.h.args[start_i + peeled - 1 - bvar]
                                } else {
                                    1
                                };
                                env = self.push(env, slot);
                            }
                        } else {
                            let cached = peeled.min(16);
                            for (k, &next_e) in bodies.iter().enumerate().take(cached) {
                                let x = self.h.args[start_i + k];
                                env = self.extend(env, x, next_e);
                            }
                            if peeled > 16 {
                                let mut cur_e = bodies[15];
                                for k in 16..peeled {
                                    let next_e = self.p.expr(cur_e).b();
                                    let x = self.h.args[start_i + k];
                                    env = self.extend(env, x, next_e);
                                    cur_e = next_e;
                                }
                            }
                        }
                        ty = self.eval(e, env)?;
                    } else {
                        let mut env = root_env;
                        let cached = peeled.min(16);
                        for (k, &next_e) in bodies.iter().enumerate().take(cached) {
                            let x = self.h.args[start_i + k];
                            env = self.extend(env, x, next_e);
                        }
                        if peeled > 16 {
                            let mut cur_e = bodies[15];
                            for k in 16..peeled {
                                let next_e = self.p.expr(cur_e).b();
                                let x = self.h.args[start_i + k];
                                env = self.extend(env, x, next_e);
                                cur_e = next_e;
                            }
                        }
                        ty = self.eval(e, env)?;
                    }
                }
            }
        }
        if ty == 0 {
            ty = if VERIFY {
                if self.verify_active() {
                    self.verify_infer_cache_if_hit(f)?;
                }
                self.infer(f)?
            } else {
                self.known_type(f)?
            };
        }
        while i < end {
            let arg = self.h.args[i];
            i += 1;
            let (domain, scope) = self.pi(ty)?;
            if VERIFY {
                self.check(arg, domain)?;
            }
            if (scope.0 & ABS) != 0 {
                ty = self.inst(scope, arg)?;
                continue;
            }
            let start_peel = i - 1;
            let mut peeled = 1usize;
            let mut e = scope.0;
            let mut env = {
                let u = self.p.uses[e as usize];
                if (u & (BVAR_MASK | OPEN_LEVELS)) == 0 {
                    0
                } else if i < end
                    || ((u & BVAR_MASK) != 0 && {
                        let en = self.p.expr(e);
                        en.tag() != TAG_BVAR || (en.b() as usize) >= peeled
                    })
                {
                    self.extend(scope.1, arg, e)
                } else {
                    scope.1
                }
            };
            while i < end {
                let pi = self.p.expr(e);
                if pi.tag() != TAG_PI {
                    break;
                }
                let x = self.h.args[i];
                if VERIFY {
                    let d = self.eval(pi.a(), env)?;
                    self.check(x, d)?;
                }
                e = pi.b();
                i += 1;
                peeled += 1;
                let u = self.p.uses[e as usize];
                if (u & (BVAR_MASK | OPEN_LEVELS)) == 0 {
                    env = 0;
                } else if i < end
                    || ((u & BVAR_MASK) != 0 && {
                        let en = self.p.expr(e);
                        en.tag() != TAG_BVAR || (en.b() as usize) >= peeled
                    })
                {
                    env = self.extend(env, x, e);
                }
            }
            let tail_node = self.p.expr(e);
            if tail_node.tag() == TAG_BVAR && (tail_node.b() as usize) < peeled {
                ty = self.h.args[start_peel + peeled - 1 - (tail_node.b() as usize)];
            } else {
                ty = self.eval(e, env)?;
            }
        }
        Ok(ty)
    }

    /// Full type inference `infer(v) -> ty` with verified memoization in `memo[v].ty`.
    #[inline(always)]
    pub(crate) fn infer(&mut self, root: V) -> R<V> {
        let m = self.h.memo[root as usize].ty;
        if m != 0 && (m & ABS) == 0 {
            return Ok(m);
        }
        self.infer_miss(root)
    }

    #[inline(never)]
    fn infer_miss(&mut self, root: V) -> R<V> {
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.infer_iter(root);
        }
        self.start()?;
        let res = self.infer_inner(root);
        self.depth -= 1;
        let ty = res?;
        self.h.memo[root as usize].ty = ty;
        Ok(ty)
    }

    /// Recompute `infer(v)` bypassing `self.h.memo[v].ty` without adding a second call site
    /// to `infer_inner` (preserving single-caller LLVM inlining).
    #[cfg(any(test, feature = "verify-caches"))]
    #[cold]
    #[inline(never)]
    pub(crate) fn infer_uncached(&mut self, v: V) -> R<V> {
        let saved = self.h.memo[v as usize].ty;
        self.h.memo[v as usize].ty = 0;
        let res = self.infer(v);
        self.h.memo[v as usize].ty = saved;
        res
    }

    #[inline(always)]
    fn infer_inner(&mut self, v: V) -> R<V> {
        let ty = match self.node(v) {
            Val::Local(_, ty) => ty,
            Val::Sort(l) => {
                let up = self.h.levels.succ(l);
                self.v(Val::Sort(up))
            }
            Val::Const(n, us) => self.const_type(n, us)?,
            Val::App(..) => self.infer_app::<true>(v)?,
            Val::Pi(domain, s) => {
                let u0 = self.sort(domain)?;
                if (s.0 & ABS) != 0 {
                    let x = self.eigen(domain, self.top(v));
                    let body = self.inst(s, x)?;
                    let w = self.sort(body)?;
                    let level = self.h.levels.imax(u0, w);
                    self.v(Val::Sort(level))
                } else {
                    let x0 = if (self.p.uses[s.0 as usize] & 1) == 0 {
                        1
                    } else {
                        self.eigen(domain, self.top(v))
                    };
                    let mut e = s.0;
                    let mut env = self.extend(s.1, x0, e);
                    if self.p.expr(e).tag() != TAG_PI {
                        let body = self.eval(e, env)?;
                        let w = self.sort(body)?;
                        let level = self.h.levels.imax(u0, w);
                        self.v(Val::Sort(level))
                    } else {
                        let mut dom_levels = SmallArgs::new();
                        dom_levels.push(u0);
                        while self.p.expr(e).tag() == TAG_PI {
                            self.tick_step()?;
                            let pi = self.p.expr(e);
                            let dom = self.eval(pi.a(), env)?;
                            let uk = self.sort(dom)?;
                            dom_levels.push(uk);
                            let next_e = pi.b();
                            let xk = if (self.p.uses[next_e as usize] & 1) == 0 {
                                1
                            } else {
                                self.eigen(dom, self.h.env[env as usize].top)
                            };
                            e = next_e;
                            env = self.extend(env, xk, e);
                        }
                        let tail = self.eval(e, env)?;
                        let mut level = self.sort(tail)?;
                        if level != 0 {
                            for &uk in dom_levels.iter().rev() {
                                level = self.h.levels.imax(uk, level);
                            }
                        }
                        self.v(Val::Sort(level))
                    }
                }
            }
            Val::Lam(domain, s) => {
                self.sort(domain)?;
                if (s.0 & ABS) == 0 && self.p.expr(s.0).tag() == TAG_LAM {
                    let mut xs = SmallArgs::new();
                    let x0 = self.eigen(domain, self.top(v));
                    let mut bound_top = merge(self.top(v), self.top(x0));
                    xs.push(x0);
                    let mut e = s.0;
                    let mut env = self.extend(s.1, x0, e);
                    while self.p.expr(e).tag() == TAG_LAM {
                        self.tick_step()?;
                        let lam = self.p.expr(e);
                        let dom = self.eval(lam.a(), env)?;
                        self.sort(dom)?;
                        let xk = self.eigen(dom, merge(self.h.env[env as usize].top, bound_top));
                        bound_top = merge(bound_top, self.top(xk));
                        xs.push(xk);
                        e = lam.b();
                        env = self.extend(env, xk, e);
                    }
                    let body = self.eval(e, env)?;
                    if self.verify_active() {
                        self.verify_infer_cache_if_hit(body)?;
                    }
                    let ty = self.infer(body)?;
                    self.pis(&xs, ty)
                } else {
                    let x = self.eigen(domain, self.top(v));
                    let body = self.inst(s, x)?;
                    if self.verify_active() {
                        self.verify_infer_cache_if_hit(body)?;
                    }
                    let ty = self.infer(body)?;
                    self.abstract_pi(x, ty)
                }
            }
            Val::Let(t, x, b) => {
                self.sort(t)?;
                self.check(x, t)?;
                if self.verify_active() {
                    self.verify_infer_cache_if_hit(b)?;
                }
                self.infer(b)?
            }
            Val::Proj(n, i, x) => self.project_type(n, i, x, false)?,
            Val::Small(_) | Val::Big(_) => {
                self.validate_nat()?;
                self.v(Val::Const(self.prim.nat, 0))
            }
            Val::Str(_) => {
                self.validate_string()?;
                self.v(Val::Const(self.prim.string, 0))
            }
            Val::Bytes(_) => {
                self.validate_byte_array()?;
                self.v(Val::Const(self.prim.byte_array, 0))
            }
        };
        Ok(ty)
    }

    fn project_type(&mut self, n: Name, idx: u32, x: V, known: bool) -> R<V> {
        let ty = if known {
            self.known_type(x)?
        } else {
            if self.verify_active() {
                self.verify_infer_cache_if_hit(x)?;
            }
            self.infer(x)?
        };
        self.project_type_from_obj_ty(n, idx, x, ty)
    }

    fn project_type_from_obj_ty(&mut self, n: Name, idx: u32, x: V, obj_ty: V) -> R<V> {
        let ty = self.whnf(obj_ty)?;
        let Val::Const(owner, levels) = self.node(self.head(ty)) else {
            return Err(V2Error::invalid(
                "PROJ_NON_IND",
                "projection of a non-inductive type",
            ));
        };
        if owner != n {
            return Err(V2Error::invalid(
                "PROJ_NAME_MISMATCH",
                "projection type name mismatch",
            ));
        }
        let Some(info) = self.p.ind(n) else {
            return Err(V2Error::invalid(
                "PROJ_NON_IND",
                "projection type is not inductive",
            ));
        };
        if self.p.v320 {
            if !info.has_projections() {
                return Err(V2Error::invalid(
                    "PROJ_NOT_ALLOWED",
                    "projection is not enabled for this inductive type",
                ));
            }
            if info.ctors.len() != 1 || info.indices != 0 {
                return Err(V2Error::invalid(
                    "PROJ_NOT_STRUCT",
                    "projection requires a non-indexed single-constructor inductive",
                ));
            }
        } else if info.ctors.len() != 1 {
            return Err(V2Error::invalid(
                "PROJ_NOT_STRUCT",
                "projection requires exactly one constructor",
            ));
        }
        let ctor = info.ctors[0];
        let Some(c) = self.p.ctor(ctor) else {
            return Err(V2Error::invalid("UNKNOWN_CTOR", "unknown constructor"));
        };
        if idx >= c.fields {
            return Err(V2Error::invalid(
                "PROJ_OOB",
                format!("field {idx} does not exist"),
            ));
        }
        let (arg_start, arg_len) = self.arg_span(ty);
        if arg_len != (info.params + info.indices) as usize {
            return Err(V2Error::invalid(
                "PROJ_UNSATURATED",
                "unsaturated projection type",
            ));
        }
        let proof = if self.p.v320 { false } else { self.prop(ty)? };
        let ctor_decl = self.decl(ctor)?;
        if self.p.lists.get(ctor_decl.params).len() != self.h.levels.lists.get(levels).len() {
            return Err(V2Error::invalid(
                "LEVEL_ARITY",
                format!(
                    "wrong number of universes for {}",
                    self.p.display_name(ctor)
                ),
            ));
        }

        // Fast raw `TAG_PI` spine walk on the constructor type: skips allocating
        // intermediate `Val::Pi`s and evaluating unused parameter/earlier-field domains.
        let n_params = info.params as usize;
        let mut cur_e = ctor_decl.ty;
        let mut raw_ok = true;
        if !proof {
            // Walk all `n_params + idx` raw `TAG_PI` binders first; for any field whose type
            // is a direct parameter `BVar` (e.g. `Prod.fst`, `Prod.snd`, `Subtype.val`, `Sigma.fst`)
            // or closed expression (`Nat`, `Bool`, ...), resolve without `root()` or `extend()`.
            let total_steps = n_params + idx as usize;
            let mut step_bodies = [0u32; 24];
            for k in 0..total_steps {
                let node = self.p.expr(cur_e);
                if node.tag() != TAG_PI {
                    raw_ok = false;
                    break;
                }
                cur_e = node.b();
                if let Some(slot) = step_bodies.get_mut(k) {
                    *slot = cur_e;
                }
            }
            if raw_ok {
                let field_pi = self.p.expr(cur_e);
                if field_pi.tag() == TAG_PI {
                    let dom_e = field_pi.a();
                    let dom_node = self.p.expr(dom_e);
                    if dom_node.tag() == TAG_BVAR {
                        let bidx = dom_node.b() as usize;
                        if bidx >= idx as usize && bidx < total_steps {
                            let param_bidx = bidx - idx as usize;
                            return Ok(self.h.args[arg_start + n_params - 1 - param_bidx]);
                        }
                    }
                    let dom_uses = self.p.uses[dom_e as usize];
                    if (dom_uses & BVAR_MASK) == 0 {
                        let env = if (dom_uses & OPEN_LEVELS) == 0 {
                            0
                        } else {
                            self.root(ctor_decl.params, levels)
                        };
                        return self.eval(dom_e, env);
                    }
                    let mut env = self.root(ctor_decl.params, levels);
                    let mut ce = ctor_decl.ty;
                    for k in 0..total_steps {
                        let next_e = if k < step_bodies.len() {
                            step_bodies[k]
                        } else {
                            let body = self.p.expr(ce).b();
                            ce = body;
                            body
                        };
                        if k == step_bodies.len() - 1 {
                            ce = next_e;
                        }
                        let val = if k < n_params {
                            self.h.args[arg_start + k]
                        } else if (self.p.uses[next_e as usize] & 1) != 0 {
                            self.v(Val::Proj(n, (k - n_params) as u32, x))
                        } else {
                            1
                        };
                        env = self.extend(env, val, next_e);
                    }
                    return self.eval(dom_e, env);
                }
            }
        }
        // For `proof == true` (or if the raw `TAG_PI` fast path saw a non-`TAG_PI`),
        // instantiate `n_params` and run the single authoritative `for j in 0..=idx`
        // loop so `PROJ_DATA_FROM_PROP` and `PROJ_DEP_DATA_FROM_PROP` stay single-sourced.
        let mut r = {
            let mut env = self.root(ctor_decl.params, levels);
            let mut ce = ctor_decl.ty;
            let mut params_raw_ok = true;
            for pi in 0..n_params {
                let node = self.p.expr(ce);
                if node.tag() != TAG_PI {
                    params_raw_ok = false;
                    break;
                }
                let body = node.b();
                let p = self.h.args[arg_start + pi];
                env = self.extend(env, p, body);
                ce = body;
            }
            if params_raw_ok {
                self.eval(ce, env)?
            } else {
                let mut r = self.const_type(ctor, levels)?;
                for pi in 0..n_params {
                    let p = self.h.args[arg_start + pi];
                    let (_, s) = self.pi(r)?;
                    r = self.inst(s, p)?;
                }
                r
            }
        };
        for j in 0..=idx {
            let (field, s) = self.pi(r)?;
            if j == idx {
                if proof && !self.prop(field)? {
                    return Err(V2Error::invalid(
                        "PROJ_DATA_FROM_PROP",
                        "data projection from Prop",
                    ));
                }
                return Ok(field);
            }
            let dep_on_j = (s.0 & ABS) != 0 || (self.p.uses[s.0 as usize] & 1) != 0;
            if !dep_on_j && !proof {
                r = self.inst(s, 1)?;
                continue;
            }
            let p = if dep_on_j {
                self.v(Val::Proj(n, j, x))
            } else {
                1
            };
            let body = self.inst(s, p)?;
            if proof && !self.prop(field)? {
                let fresh = self.local(field);
                let alternate = self.inst(s, fresh)?;
                if !self.same_syntax(body, alternate)? {
                    return Err(V2Error::invalid(
                        "PROJ_DEP_DATA_FROM_PROP",
                        "dependent data projection from Prop",
                    ));
                }
            }
            r = body;
        }
        unreachable!("loop terminates at j == idx")
    }

    /// Heap-backed iterative `known_type` fallback for deep trees (`depth >= NATIVE_DEPTH_LIMIT`).
    #[cold]
    fn known_type_iter(&mut self, root: V) -> R<V> {
        self.with_depth_guard(|this| this.known_type_iter_inner(root))
    }

    #[cold]
    fn known_type_iter_inner(&mut self, root: V) -> R<V> {
        enum KFrame {
            AppHead {
                app_v: V,
                start: usize,
                end: usize,
            },
            Proj {
                proj_v: V,
                name: Name,
                idx: u32,
                x: V,
            },
            PiDom {
                pi_v: V,
                body: V,
            },
            PiBody {
                pi_v: V,
                u: U,
            },
            LamBody {
                lam_v: V,
                x: V,
            },
            LetChain {
                orig: V,
            },
        }

        let mut stack: Vec<KFrame> = Vec::with_capacity(64);
        let mut cur = root;
        let mut result: V;

        'dispatch: loop {
            if stack.len() as u32 + self.depth >= MAX_SEMANTIC_DEPTH {
                return Err(self.semantic_depth_exceeded());
            }
            self.steps += 1;
            if self.steps >= self.budget {
                return Err(V2Error::BudgetExhausted);
            }
            let orig = cur;
            while let Val::Let(_, _, b) = self.node(cur) {
                let m = self.h.memo[cur as usize].ty;
                if m != 0 {
                    break;
                }
                cur = b;
            }
            let cached = self.h.memo[cur as usize].ty;
            if cached != 0 {
                result = cached & !ABS;
                if self.verify_active() {
                    self.verify_known_type_hit(cur, result)?;
                }
                if orig != cur && self.h.memo[orig as usize].ty == 0 {
                    self.h.memo[orig as usize].ty = result | ABS;
                }
            } else {
                if orig != cur {
                    stack.push(KFrame::LetChain { orig });
                }
                match self.node(cur) {
                    Val::Local(_, ty) => {
                        self.h.memo[cur as usize].ty = ty | ABS;
                        result = ty;
                    }
                    Val::Sort(l) => {
                        let up = self.h.levels.succ(l);
                        let ty = self.v(Val::Sort(up));
                        self.h.memo[cur as usize].ty = ty | ABS;
                        result = ty;
                    }
                    Val::Const(n, us) => {
                        let ty = self.const_type(n, us)?;
                        self.h.memo[cur as usize].ty = ty | ABS;
                        result = ty;
                    }
                    Val::Small(_) | Val::Big(_) => {
                        let ty = self.v(Val::Const(self.prim.nat, 0));
                        self.h.memo[cur as usize].ty = ty | ABS;
                        result = ty;
                    }
                    Val::Str(_) => {
                        let ty = self.v(Val::Const(self.prim.string, 0));
                        self.h.memo[cur as usize].ty = ty | ABS;
                        result = ty;
                    }
                    Val::Bytes(_) => {
                        let ty = self.v(Val::Const(self.prim.byte_array, 0));
                        self.h.memo[cur as usize].ty = ty | ABS;
                        result = ty;
                    }
                    Val::App(f, start, n) => {
                        let st = start as usize;
                        stack.push(KFrame::AppHead {
                            app_v: cur,
                            start: st,
                            end: st + n as usize,
                        });
                        cur = f;
                        continue 'dispatch;
                    }
                    Val::Proj(name, idx, x) => {
                        stack.push(KFrame::Proj {
                            proj_v: cur,
                            name,
                            idx,
                            x,
                        });
                        cur = x;
                        continue 'dispatch;
                    }
                    Val::Pi(d, s) => {
                        let x = self.eigen(d, self.top(cur));
                        let body = self.inst(s, x)?;
                        stack.push(KFrame::PiDom { pi_v: cur, body });
                        cur = d;
                        continue 'dispatch;
                    }
                    Val::Lam(d, s) => {
                        let x = self.eigen(d, self.top(cur));
                        let body = self.inst(s, x)?;
                        stack.push(KFrame::LamBody { lam_v: cur, x });
                        cur = body;
                        continue 'dispatch;
                    }
                    Val::Let(..) => unreachable!("Let chain already peeled"),
                }
            }

            while let Some(frame) = stack.pop() {
                match frame {
                    KFrame::LetChain { orig } => {
                        if self.h.memo[orig as usize].ty == 0 {
                            self.h.memo[orig as usize].ty = result | ABS;
                        }
                    }
                    KFrame::AppHead { app_v, start, end } => {
                        let mut i = start;
                        let mut ty = result;
                        while i < end {
                            let arg = self.h.args[i];
                            i += 1;
                            let (_, scope) = self.pi(ty)?;
                            if (scope.0 & ABS) != 0 {
                                ty = self.inst(scope, arg)?;
                                continue;
                            }
                            let mut e = scope.0;
                            let mut env = self.extend(scope.1, arg, e);
                            while i < end {
                                let pi = self.p.expr(e);
                                if pi.tag() != TAG_PI {
                                    break;
                                }
                                let x = self.h.args[i];
                                i += 1;
                                e = pi.b();
                                env = self.extend(env, x, e);
                            }
                            ty = self.eval(e, env)?;
                        }
                        self.h.memo[app_v as usize].ty = ty | ABS;
                        result = ty;
                    }
                    KFrame::Proj {
                        proj_v,
                        name,
                        idx,
                        x,
                    } => {
                        let ty = self.project_type_from_obj_ty(name, idx, x, result)?;
                        self.h.memo[proj_v as usize].ty = ty | ABS;
                        result = ty;
                    }
                    KFrame::PiDom { pi_v, body } => {
                        let u = match self.node(result) {
                            Val::Sort(l) => l,
                            Val::Local(..)
                            | Val::Const(..)
                            | Val::App(..)
                            | Val::Pi(..)
                            | Val::Lam(..)
                            | Val::Let(..)
                            | Val::Proj(..)
                            | Val::Small(_)
                            | Val::Big(_)
                            | Val::Str(_)
                            | Val::Bytes(_) => {
                                let w = self.whnf(result)?;
                                let Val::Sort(l) = self.node(w) else {
                                    return Err(V2Error::invalid("NOT_A_SORT", "expected a sort"));
                                };
                                l
                            }
                        };
                        stack.push(KFrame::PiBody { pi_v, u });
                        cur = body;
                        continue 'dispatch;
                    }
                    KFrame::PiBody { pi_v, u } => {
                        let w_lvl = match self.node(result) {
                            Val::Sort(l) => l,
                            Val::Local(..)
                            | Val::Const(..)
                            | Val::App(..)
                            | Val::Pi(..)
                            | Val::Lam(..)
                            | Val::Let(..)
                            | Val::Proj(..)
                            | Val::Small(_)
                            | Val::Big(_)
                            | Val::Str(_)
                            | Val::Bytes(_) => {
                                let w = self.whnf(result)?;
                                let Val::Sort(l) = self.node(w) else {
                                    return Err(V2Error::invalid("NOT_A_SORT", "expected a sort"));
                                };
                                l
                            }
                        };
                        let level = self.h.levels.imax(u, w_lvl);
                        let ty = self.v(Val::Sort(level));
                        self.h.memo[pi_v as usize].ty = ty | ABS;
                        result = ty;
                    }
                    KFrame::LamBody { lam_v, x } => {
                        let ty = self.abstract_pi(x, result);
                        self.h.memo[lam_v as usize].ty = ty | ABS;
                        result = ty;
                    }
                }
            }
            return Ok(result);
        }
    }

    #[cold]
    fn infer_iter(&mut self, root: V) -> R<V> {
        self.with_depth_guard(|this| this.infer_check_driver(IterGoal::Infer(root)))
    }

    #[cold]
    fn check_iter(&mut self, v: V, expected: V) -> R<()> {
        let _ =
            self.with_depth_guard(|this| this.infer_check_driver(IterGoal::Check(v, expected)))?;
        Ok(())
    }

    /// Unified heap-backed iterative `infer` / `check` machine for deep terms
    /// (`depth >= NATIVE_DEPTH_LIMIT`), guaranteeing O(1) OS stack usage on arbitrarily
    /// deep right-nested `App` / `Lam` / `Pi` / `Let` / `Proj` terms.
    #[cold]
    fn infer_check_driver(&mut self, initial: IterGoal) -> R<V> {
        enum AppCont {
            Scope(Scope),
            Raw { e: E, env: Env },
        }

        enum Frame {
            VerifyCheck {
                v: V,
                expected: V,
            },
            AppHead {
                app_v: V,
                start: usize,
                end: usize,
            },
            AppArg {
                app_v: V,
                next_i: usize,
                end: usize,
                arg: V,
                cont: AppCont,
            },
            ProjObj {
                proj_v: V,
                name: Name,
                idx: u32,
                x: V,
            },
            PiDom {
                pi_v: V,
                d: V,
                s: Scope,
            },
            PiBody {
                pi_v: V,
                u: U,
            },
            LamDom {
                lam_v: V,
                d: V,
                s: Scope,
            },
            LamBody {
                lam_v: V,
                x: V,
            },
            LetDom {
                let_v: V,
                d: V,
                x: V,
                b: V,
                expected: Option<V>,
            },
            LetVal {
                let_v: V,
                b: V,
                expected: Option<V>,
            },
            LetBody {
                let_v: V,
                expected: Option<V>,
            },
            CheckLamDom {
                lam_v: V,
                d: V,
                e: V,
                s: Scope,
                r: Scope,
                t: V,
            },
            CheckLamBody {
                lam_v: V,
                t: V,
            },
            EndoChain {
                start: usize,
                ty: V,
            },
        }

        let mut stack: Vec<Frame> = Vec::with_capacity(128);
        let mut endo_nodes: Vec<V> = Vec::new();
        let mut goal = initial;
        let mut result: V;

        'dispatch: loop {
            if stack.len() as u32 + self.depth >= MAX_SEMANTIC_DEPTH {
                return Err(self.semantic_depth_exceeded());
            }
            self.steps += 1;
            if self.steps >= self.budget {
                return Err(V2Error::BudgetExhausted);
            }

            match goal {
                IterGoal::Check(v, t) => {
                    let known = self.h.memo[v as usize].ty;
                    if t == known {
                        result = t;
                    } else {
                        let mut handled = false;
                        result = 0;
                        if known == 0 || (known & ABS) != 0 {
                            if matches!(self.node(v), Val::Lam(..) | Val::Let(..)) {
                                if let Some(prev) = self.get_checked_binder(v) {
                                    if self.eq(prev, t)? {
                                        result = t;
                                        handled = true;
                                    }
                                }
                            }
                            if !handled {
                                match self.node(v) {
                                    Val::Lam(d, s) => {
                                        let (e, r) = self.pi(t)?;
                                        if d != e {
                                            stack.push(Frame::CheckLamDom {
                                                lam_v: v,
                                                d,
                                                e,
                                                s,
                                                r,
                                                t,
                                            });
                                            goal = IterGoal::Infer(d);
                                            continue 'dispatch;
                                        }
                                        let x = self.eigen(d, merge(self.top(v), self.top(t)));
                                        let rhs = self.inst(s, x)?;
                                        let out = self.inst(r, x)?;
                                        stack.push(Frame::CheckLamBody { lam_v: v, t });
                                        goal = IterGoal::Check(rhs, out);
                                        continue 'dispatch;
                                    }
                                    Val::Let(d, x, b) => {
                                        stack.push(Frame::LetDom {
                                            let_v: v,
                                            d,
                                            x,
                                            b,
                                            expected: Some(t),
                                        });
                                        goal = IterGoal::Infer(d);
                                        continue 'dispatch;
                                    }
                                    Val::Sort(_)
                                    | Val::Local(..)
                                    | Val::Const(..)
                                    | Val::App(..)
                                    | Val::Pi(..)
                                    | Val::Proj(..)
                                    | Val::Small(_)
                                    | Val::Big(_)
                                    | Val::Str(_)
                                    | Val::Bytes(_) => {}
                                }
                            }
                        }
                        if !handled {
                            stack.push(Frame::VerifyCheck { v, expected: t });
                            goal = IterGoal::Infer(v);
                            continue 'dispatch;
                        }
                    }
                }
                IterGoal::Infer(v) => {
                    let m = self.h.memo[v as usize].ty;
                    if m != 0 && (m & ABS) == 0 {
                        if self.verify_active() {
                            self.verify_infer_hit(v, m)?;
                        }
                        result = m;
                    } else {
                        match self.node(v) {
                            Val::Local(_, ty) => {
                                self.h.memo[v as usize].ty = ty;
                                result = ty;
                            }
                            Val::Sort(l) => {
                                let up = self.h.levels.succ(l);
                                let ty = self.v(Val::Sort(up));
                                self.h.memo[v as usize].ty = ty;
                                result = ty;
                            }
                            Val::Const(n, us) => {
                                let ty = self.const_type(n, us)?;
                                self.h.memo[v as usize].ty = ty;
                                result = ty;
                            }
                            Val::Small(_) | Val::Big(_) => {
                                self.validate_nat()?;
                                let ty = self.v(Val::Const(self.prim.nat, 0));
                                self.h.memo[v as usize].ty = ty;
                                result = ty;
                            }
                            Val::Str(_) => {
                                self.validate_string()?;
                                let ty = self.v(Val::Const(self.prim.string, 0));
                                self.h.memo[v as usize].ty = ty;
                                result = ty;
                            }
                            Val::Bytes(_) => {
                                self.validate_byte_array()?;
                                let ty = self.v(Val::Const(self.prim.byte_array, 0));
                                self.h.memo[v as usize].ty = ty;
                                result = ty;
                            }
                            Val::App(f, start, n) => {
                                let st = start as usize;
                                if n == 1 && !self.verify_active() {
                                    let fm = self.h.memo[f as usize].ty;
                                    if fm != 0 && (fm & ABS) == 0 {
                                        if let Val::Pi(domain, scope) = self.node(fm) {
                                            if (scope.0 & ABS) == 0
                                                && (self.p.uses[scope.0 as usize]
                                                    & (BVAR_MASK | OPEN_LEVELS))
                                                    == 0
                                            {
                                                let next_arg = self.h.args[st];
                                                if matches!(
                                                    self.node(next_arg),
                                                    Val::App(f2, _, 1) if f2 == f
                                                ) {
                                                    let ret = self.eval(scope.0, 0)?;
                                                    if ret == domain {
                                                        let endo_start = endo_nodes.len();
                                                        let mut cur = v;
                                                        while let Val::App(f2, s2, 1) =
                                                            self.node(cur)
                                                        {
                                                            if f2 != f {
                                                                break;
                                                            }
                                                            let cm = self.h.memo[cur as usize].ty;
                                                            if cm != 0 && (cm & ABS) == 0 {
                                                                break;
                                                            }
                                                            let chain_len =
                                                                endo_nodes.len() - endo_start;
                                                            if chain_len as u32
                                                                + stack.len() as u32
                                                                + self.depth
                                                                >= MAX_SEMANTIC_DEPTH
                                                            {
                                                                return Err(
                                                                    self.semantic_depth_exceeded()
                                                                );
                                                            }
                                                            endo_nodes.push(cur);
                                                            cur = self.h.args[s2 as usize];
                                                        }
                                                        let chain_len =
                                                            endo_nodes.len() - endo_start;
                                                        self.steps = self
                                                            .steps
                                                            .saturating_add(chain_len as u64);
                                                        if self.steps >= self.budget {
                                                            return Err(V2Error::BudgetExhausted);
                                                        }
                                                        stack.push(Frame::EndoChain {
                                                            start: endo_start,
                                                            ty: domain,
                                                        });
                                                        goal = IterGoal::Check(cur, domain);
                                                        continue 'dispatch;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                stack.push(Frame::AppHead {
                                    app_v: v,
                                    start: st,
                                    end: st + n as usize,
                                });
                                goal = IterGoal::Infer(f);
                                continue 'dispatch;
                            }
                            Val::Proj(name, idx, x) => {
                                stack.push(Frame::ProjObj {
                                    proj_v: v,
                                    name,
                                    idx,
                                    x,
                                });
                                goal = IterGoal::Infer(x);
                                continue 'dispatch;
                            }
                            Val::Pi(d, s) => {
                                stack.push(Frame::PiDom { pi_v: v, d, s });
                                goal = IterGoal::Infer(d);
                                continue 'dispatch;
                            }
                            Val::Lam(d, s) => {
                                stack.push(Frame::LamDom { lam_v: v, d, s });
                                goal = IterGoal::Infer(d);
                                continue 'dispatch;
                            }
                            Val::Let(d, x, b) => {
                                stack.push(Frame::LetDom {
                                    let_v: v,
                                    d,
                                    x,
                                    b,
                                    expected: None,
                                });
                                goal = IterGoal::Infer(d);
                                continue 'dispatch;
                            }
                        }
                    }
                }
            }

            // Deliver `result` up the continuation stack.
            while let Some(frame) = stack.pop() {
                match frame {
                    Frame::VerifyCheck { v, expected } => {
                        if !self.eq(result, expected)? {
                            return Err(V2Error::invalid(
                                "TYPE_MISMATCH",
                                format!(
                                    "type mismatch: {} has type {} but expected {}",
                                    self.describe(v, 4),
                                    self.describe(result, 5),
                                    self.describe(expected, 5)
                                ),
                            ));
                        }
                        result = expected;
                    }
                    Frame::AppHead { app_v, start, end } => {
                        if start >= end {
                            self.h.memo[app_v as usize].ty = result;
                        } else {
                            let arg = self.h.args[start];
                            let (domain, scope) = self.pi(result)?;
                            stack.push(Frame::AppArg {
                                app_v,
                                next_i: start + 1,
                                end,
                                arg,
                                cont: AppCont::Scope(scope),
                            });
                            goal = IterGoal::Check(arg, domain);
                            continue 'dispatch;
                        }
                    }
                    Frame::AppArg {
                        app_v,
                        next_i,
                        end,
                        arg,
                        cont,
                    } => match cont {
                        AppCont::Scope(scope) => {
                            if (scope.0 & ABS) != 0 {
                                let ty = self.inst(scope, arg)?;
                                if next_i >= end {
                                    self.h.memo[app_v as usize].ty = ty;
                                    result = ty;
                                } else {
                                    let next_arg = self.h.args[next_i];
                                    let (domain, next_scope) = self.pi(ty)?;
                                    stack.push(Frame::AppArg {
                                        app_v,
                                        next_i: next_i + 1,
                                        end,
                                        arg: next_arg,
                                        cont: AppCont::Scope(next_scope),
                                    });
                                    goal = IterGoal::Check(next_arg, domain);
                                    continue 'dispatch;
                                }
                            } else {
                                let e = scope.0;
                                let env = self.extend(scope.1, arg, e);
                                if next_i < end && self.p.expr(e).tag() == TAG_PI {
                                    let pi = self.p.expr(e);
                                    let next_arg = self.h.args[next_i];
                                    let d = self.eval(pi.a(), env)?;
                                    stack.push(Frame::AppArg {
                                        app_v,
                                        next_i: next_i + 1,
                                        end,
                                        arg: next_arg,
                                        cont: AppCont::Raw { e: pi.b(), env },
                                    });
                                    goal = IterGoal::Check(next_arg, d);
                                    continue 'dispatch;
                                }
                                let ty = self.eval(e, env)?;
                                if next_i >= end {
                                    self.h.memo[app_v as usize].ty = ty;
                                    result = ty;
                                } else {
                                    let next_arg = self.h.args[next_i];
                                    let (domain, next_scope) = self.pi(ty)?;
                                    stack.push(Frame::AppArg {
                                        app_v,
                                        next_i: next_i + 1,
                                        end,
                                        arg: next_arg,
                                        cont: AppCont::Scope(next_scope),
                                    });
                                    goal = IterGoal::Check(next_arg, domain);
                                    continue 'dispatch;
                                }
                            }
                        }
                        AppCont::Raw { e, env } => {
                            let next_env = self.extend(env, arg, e);
                            if next_i < end && self.p.expr(e).tag() == TAG_PI {
                                let pi = self.p.expr(e);
                                let next_arg = self.h.args[next_i];
                                let d = self.eval(pi.a(), next_env)?;
                                stack.push(Frame::AppArg {
                                    app_v,
                                    next_i: next_i + 1,
                                    end,
                                    arg: next_arg,
                                    cont: AppCont::Raw {
                                        e: pi.b(),
                                        env: next_env,
                                    },
                                });
                                goal = IterGoal::Check(next_arg, d);
                                continue 'dispatch;
                            }
                            let ty = self.eval(e, next_env)?;
                            if next_i >= end {
                                self.h.memo[app_v as usize].ty = ty;
                                result = ty;
                            } else {
                                let next_arg = self.h.args[next_i];
                                let (domain, next_scope) = self.pi(ty)?;
                                stack.push(Frame::AppArg {
                                    app_v,
                                    next_i: next_i + 1,
                                    end,
                                    arg: next_arg,
                                    cont: AppCont::Scope(next_scope),
                                });
                                goal = IterGoal::Check(next_arg, domain);
                                continue 'dispatch;
                            }
                        }
                    },
                    Frame::ProjObj {
                        proj_v,
                        name,
                        idx,
                        x,
                    } => {
                        let ty = self.project_type_from_obj_ty(name, idx, x, result)?;
                        self.h.memo[proj_v as usize].ty = ty;
                        result = ty;
                    }
                    Frame::PiDom { pi_v, d, s } => {
                        let u = self.expect_sort_val(d, result)?;
                        let x = self.eigen(d, self.top(pi_v));
                        let body = self.inst(s, x)?;
                        stack.push(Frame::PiBody { pi_v, u });
                        goal = IterGoal::Infer(body);
                        continue 'dispatch;
                    }
                    Frame::PiBody { pi_v, u } => {
                        let w = self.expect_sort_val(pi_v, result)?;
                        let level = self.h.levels.imax(u, w);
                        let ty = self.v(Val::Sort(level));
                        self.h.memo[pi_v as usize].ty = ty;
                        result = ty;
                    }
                    Frame::LamDom { lam_v, d, s } => {
                        let _ = self.expect_sort_val(d, result)?;
                        let x = self.eigen(d, self.top(lam_v));
                        let body = self.inst(s, x)?;
                        stack.push(Frame::LamBody { lam_v, x });
                        goal = IterGoal::Infer(body);
                        continue 'dispatch;
                    }
                    Frame::LamBody { lam_v, x } => {
                        let ty = self.abstract_pi(x, result);
                        self.h.memo[lam_v as usize].ty = ty;
                        result = ty;
                    }
                    Frame::LetDom {
                        let_v,
                        d,
                        x,
                        b,
                        expected,
                    } => {
                        let _ = self.expect_sort_val(d, result)?;
                        stack.push(Frame::LetVal { let_v, b, expected });
                        goal = IterGoal::Check(x, d);
                        continue 'dispatch;
                    }
                    Frame::LetVal { let_v, b, expected } => {
                        stack.push(Frame::LetBody { let_v, expected });
                        goal = match expected {
                            Some(t) => IterGoal::Check(b, t),
                            None => IterGoal::Infer(b),
                        };
                        continue 'dispatch;
                    }
                    Frame::LetBody { let_v, expected } => {
                        if let Some(t) = expected {
                            self.put_checked_binder(let_v, t);
                            result = t;
                        } else {
                            self.h.memo[let_v as usize].ty = result;
                        }
                    }
                    Frame::CheckLamDom {
                        lam_v,
                        d,
                        e,
                        s,
                        r,
                        t,
                    } => {
                        let _ = self.expect_sort_val(d, result)?;
                        if !self.eq(d, e)? {
                            return Err(V2Error::invalid(
                                "LAM_DOM_MISMATCH",
                                format!(
                                    "lambda domain mismatch {} vs {}",
                                    self.describe(d, 4),
                                    self.describe(e, 4)
                                ),
                            ));
                        }
                        let x = self.eigen(d, merge(self.top(lam_v), self.top(t)));
                        let rhs = self.inst(s, x)?;
                        let out = self.inst(r, x)?;
                        stack.push(Frame::CheckLamBody { lam_v, t });
                        goal = IterGoal::Check(rhs, out);
                        continue 'dispatch;
                    }
                    Frame::CheckLamBody { lam_v, t } => {
                        self.put_checked_binder(lam_v, t);
                        result = t;
                    }
                    Frame::EndoChain { start, ty } => {
                        for node in endo_nodes.drain(start..) {
                            self.h.memo[node as usize].ty = ty;
                        }
                        result = ty;
                    }
                }
            }
            return Ok(result);
        }
    }

    fn expect_sort_val(&mut self, term: V, ty: V) -> R<U> {
        if let Val::Sort(l) = self.node(ty) {
            return Ok(l);
        }
        let w = self.whnf(ty)?;
        match self.node(w) {
            Val::Sort(l) => Ok(l),
            Val::Local(..)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_)
            | Val::Bytes(_) => Err(V2Error::invalid(
                "NOT_A_SORT",
                format!(
                    "expected a type, got {} : {}",
                    self.describe(term, 4),
                    self.describe(w, 4)
                ),
            )),
        }
    }
}

enum IterGoal {
    Infer(V),
    Check(V, V),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::intern::GlobalArena;
    use crate::compute::SharedNaturals;
    use crate::nat::Primitives;
    use crate::source::OwnedProgram;
    use crate::types::{BinderInfo, Decl, LevelId, NameId};
    use crate::CheckPolicy;

    fn mk_pqf_arena() -> (GlobalArena, NameId, NameId, NameId, NameId, NameId) {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let np = a.intern_name_str(NameId::ANONYMOUS, "P");
        let nq = a.intern_name_str(NameId::ANONYMOUS, "Q");
        let nf = a.intern_name_str(NameId::ANONYMOUS, "f");
        let nhp = a.intern_name_str(NameId::ANONYMOUS, "hp");
        let nhq = a.intern_name_str(NameId::ANONYMOUS, "hq");
        let ep = a.intern_const(np, &[]);
        let eq = a.intern_const(nq, &[]);
        let f_ty = a.intern_forall(nx, ep, ep, BinderInfo::Default);
        a.push_decl(Decl::Axiom {
            name: np,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nq,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nf,
            level_params: Box::new([]),
            ty: f_ty,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nhp,
            level_params: Box::new([]),
            ty: ep,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: nhq,
            level_params: Box::new([]),
            ty: eq,
            is_unsafe: false,
        });
        a.finalize_readonly();
        (a, np, nq, nf, nhp, nhq)
    }

    #[test]
    fn valid_app_infers_and_caches() {
        let (a, np, _nq, nf, nhp, _nhq) = mk_pqf_arena();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;
        let vf = c.v(Val::Const(nf.0, 0));
        let vhp = c.v(Val::Const(nhp.0, 0));
        let good = c.app(vf, vhp);
        let vp = c.v(Val::Const(np.0, 0));
        assert_eq!(c.infer(good).unwrap(), vp);
        assert_eq!(c.infer(good).unwrap(), vp);
    }

    #[test]
    fn known_type_abs_tag_cannot_bypass_infer() {
        let (a, np, _nq, nf, _nhp, nhq) = mk_pqf_arena();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;
        let vf = c.v(Val::Const(nf.0, 0));
        let vhq = c.v(Val::Const(nhq.0, 0));
        let bad = c.app(vf, vhq);
        let vp = c.v(Val::Const(np.0, 0));
        // Conversion-only known_type skips argument verification and tags memo with ABS.
        assert_eq!(c.known_type(bad).unwrap(), vp);
        // Full infer MUST NOT treat the ABS-tagged memo entry as verified.
        assert!(
            c.infer(bad).is_err(),
            "known_type ABS tag must not bypass infer"
        );
    }

    #[test]
    fn prop_fast_path_matches_known_sort_across_prop_type_poly_and_arity() {
        use crate::types::{BinderInfo, InductiveInfo, LevelId, LevelNode, NameId};

        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(LevelNode::Param(nu));
        let lsu = a.intern_level(LevelNode::Succ(lu));
        let sort_u = a.intern_sort(lu);
        let type_u = a.intern_sort(lsu);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let na = a.intern_name_str(NameId::ANONYMOUS, "A");
        let b0 = a.intern_bvar(0);

        let n_p0 = a.intern_name_str(NameId::ANONYMOUS, "P0");
        let n_p2 = a.intern_name_str(NameId::ANONYMOUS, "P2");
        let n_t0 = a.intern_name_str(NameId::ANONYMOUS, "T0");
        let n_t1 = a.intern_name_str(NameId::ANONYMOUS, "T1");
        let n_poly = a.intern_name_str(NameId::ANONYMOUS, "Poly");

        // P2 : (A : Type) -> A -> Prop (1 param, 1 index)
        let p2_inner = a.intern_forall(nx, b0, prop, BinderInfo::Default);
        let p2_ty = a.intern_forall(na, type0, p2_inner, BinderInfo::Default);
        // T1.{u} : Type u -> Type u (1 param, 0 indices)
        let t1_ty = a.intern_forall(na, type_u, type_u, BinderInfo::Default);

        for (name, lps, ty, params, indices) in [
            (n_p0, &[][..], prop, 0u32, 0u32),
            (n_p2, &[][..], p2_ty, 1, 1),
            (n_t0, &[][..], type0, 0, 0),
            (n_t1, &[nu][..], t1_ty, 1, 0),
            (n_poly, &[nu][..], sort_u, 0, 0),
        ] {
            a.push_inductive_block(
                vec![InductiveInfo {
                    name,
                    level_params: lps.into(),
                    ty,
                    num_params: params,
                    num_indices: indices,
                    all: Box::new([name]),
                    ctors: Box::new([]),
                    num_nested: 0,
                    is_rec: false,
                    is_unsafe: false,
                    is_reflexive: false,
                }],
                vec![],
                vec![],
            );
        }
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        assert!(view.ind(n_p0.0).unwrap().returns_prop);
        assert!(!view.ind(n_p0.0).unwrap().returns_type);
        assert!(view.ind(n_p2.0).unwrap().returns_prop);
        assert!(!view.ind(n_p2.0).unwrap().returns_type);
        assert!(!view.ind(n_t0.0).unwrap().returns_prop);
        assert!(view.ind(n_t0.0).unwrap().returns_type);
        assert!(!view.ind(n_t1.0).unwrap().returns_prop);
        assert!(view.ind(n_t1.0).unwrap().returns_type);
        assert!(!view.ind(n_poly.0).unwrap().returns_prop);
        assert!(!view.ind(n_poly.0).unwrap().returns_type);

        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;

        let v_p0 = c.v(Val::Const(n_p0.0, 0));
        let v_t0 = c.v(Val::Const(n_t0.0, 0));
        let v_p2 = c.v(Val::Const(n_p2.0, 0));
        let v_p2_sat = c.apps(v_p2, &[v_t0, v_p0]);
        let v_p2_unsat = c.app(v_p2, v_t0);
        let v_p2_over = c.apps(v_p2, &[v_t0, v_p0, v_p0]);
        let l_zero_list = c.h.levels.lists.intern(&[0]);
        let l_one = c.h.levels.succ(0);
        let l_one_list = c.h.levels.lists.intern(&[l_one]);
        let v_t1 = c.v(Val::Const(n_t1.0, l_zero_list));
        let v_t1_sat = c.app(v_t1, v_t0);
        let v_poly_0 = c.v(Val::Const(n_poly.0, l_zero_list));
        let v_poly_1 = c.v(Val::Const(n_poly.0, l_one_list));

        assert_eq!(c.prop(v_p0).unwrap(), c.known_sort(v_p0).unwrap() == 0);
        assert!(c.prop(v_p0).unwrap());
        assert_eq!(
            c.prop(v_p2_sat).unwrap(),
            c.known_sort(v_p2_sat).unwrap() == 0
        );
        assert!(c.prop(v_p2_sat).unwrap());
        assert_eq!(c.prop(v_t0).unwrap(), c.known_sort(v_t0).unwrap() == 0);
        assert!(!c.prop(v_t0).unwrap());
        assert_eq!(
            c.prop(v_t1_sat).unwrap(),
            c.known_sort(v_t1_sat).unwrap() == 0
        );
        assert!(!c.prop(v_t1_sat).unwrap());
        assert!(c.prop(v_poly_0).unwrap());
        assert!(!c.prop(v_poly_1).unwrap());

        // Unsaturated and over-applied inductives must fall through and error identically.
        assert!(c.prop(v_p2).is_err());
        assert!(c.prop(v_p2_unsat).is_err());
        assert!(c.prop(v_p2_over).is_err());

        // Out-of-scope declaration (`limit = 0` on fresh heap) must still reject via `known_sort`.
        let mut c_out = Check::new(&view, Primitives::new(&view), &nats);
        let v_p0_out = c_out.v(Val::Const(n_p0.0, 0));
        assert!(c_out.prop(v_p0_out).is_err());
    }

    #[test]
    fn wave2_raw_pi_proj_type_fast_path_and_prop_guard() {
        use crate::types::{
            BinderInfo, ConstructorInfo, Decl, InductiveInfo, LevelId, LevelNode, NameId,
        };

        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let bi = BinderInfo::Default;
        let anon = NameId::ANONYMOUS;
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);

        // `T : Type`, `P : Prop`
        let n_t = a.intern_name_str(anon, "T");
        let n_p = a.intern_name_str(anon, "P");
        let e_t = a.intern_const(n_t, &[]);
        let e_p = a.intern_const(n_p, &[]);
        a.push_decl(Decl::Axiom {
            name: n_t,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });

        // `Box2 (α β : Type) : Type` with `Box2.mk : ∀ α β, α → β → Box2 α β`
        let n_box = a.intern_name_str(anon, "Box2");
        let n_box_mk = a.intern_name_str(n_box, "mk");
        let e_box = a.intern_const(n_box, &[]);
        let box_ty1 = a.intern_forall(anon, type0, type0, bi);
        let box_ty = a.intern_forall(anon, type0, box_ty1, bi);
        let b3 = a.intern_bvar(3);
        let box_b3 = a.intern_app(e_box, b3);
        let box_mk_ret = a.intern_app(box_b3, b2);
        let mk3 = a.intern_forall(anon, b1, box_mk_ret, bi);
        let mk2 = a.intern_forall(anon, b1, mk3, bi);
        let mk1 = a.intern_forall(anon, type0, mk2, bi);
        let box_mk_ty = a.intern_forall(anon, type0, mk1, bi);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_box,
                level_params: Box::new([]),
                ty: box_ty,
                num_params: 2,
                num_indices: 0,
                all: Box::new([n_box]),
                ctors: Box::new([n_box_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: n_box_mk,
                level_params: Box::new([]),
                ty: box_mk_ty,
                indep_ind: n_box,
                cidx: 0,
                num_params: 2,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![],
        );

        // `BadEx (α : Type) : Prop` with `BadEx.mk : ∀ α, α → P → BadEx α`
        // Field 0 is data (`α : Type`) inside `Prop` -> projection MUST be rejected!
        let n_bad = a.intern_name_str(anon, "BadEx");
        let n_bad_mk = a.intern_name_str(n_bad, "mk");
        let e_bad = a.intern_const(n_bad, &[]);
        let bad_ty = a.intern_forall(anon, type0, prop, bi);
        let bad_mk_ret = a.intern_app(e_bad, b2);
        let bad_mk_2 = a.intern_forall(anon, e_p, bad_mk_ret, bi);
        let bad_mk_1 = a.intern_forall(anon, b0, bad_mk_2, bi);
        let bad_mk_ty = a.intern_forall(anon, type0, bad_mk_1, bi);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_bad,
                level_params: Box::new([]),
                ty: bad_ty,
                num_params: 1,
                num_indices: 0,
                all: Box::new([n_bad]),
                ctors: Box::new([n_bad_mk]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: n_bad_mk,
                level_params: Box::new([]),
                ty: bad_mk_ty,
                indep_ind: n_bad,
                cidx: 0,
                num_params: 1,
                num_fields: 2,
                is_unsafe: false,
            }],
            vec![],
        );

        let n_x = a.intern_name_str(anon, "x");
        let e_box_t = a.intern_app(e_box, e_t);
        let e_box_tp = a.intern_app(e_box_t, e_p);
        a.push_decl(Decl::Axiom {
            name: n_x,
            level_params: Box::new([]),
            ty: e_box_tp,
            is_unsafe: false,
        });
        let n_h = a.intern_name_str(anon, "h");
        let e_bad_t = a.intern_app(e_bad, e_t);
        a.push_decl(Decl::Axiom {
            name: n_h,
            level_params: Box::new([]),
            ty: e_bad_t,
            is_unsafe: false,
        });
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;

        let vx = c.v(Val::Const(n_x.0, 0));
        let vh = c.v(Val::Const(n_h.0, 0));
        let vt = c.v(Val::Const(n_t.0, 0));
        let vp = c.v(Val::Const(n_p.0, 0));

        // Field 0 (`BVar` shortcut) and field 1 (`raw TAG_PI` walk) on `Box2 T P`.
        let p0 = c.v(Val::Proj(n_box.0, 0, vx));
        let p1 = c.v(Val::Proj(n_box.0, 1, vx));
        assert_eq!(c.infer(p0).unwrap(), vt);
        assert_eq!(c.infer(p1).unwrap(), vp);

        // Data projection from `Prop` (field 0) MUST fail with `PROJ_DATA_FROM_PROP`.
        let bad_p0 = c.v(Val::Proj(n_bad.0, 0, vh));
        assert!(c.infer(bad_p0).is_err());
        // Non-dependent `Prop` projection (field 1 = `P`) from `Prop` MUST succeed.
        let ok_p1 = c.v(Val::Proj(n_bad.0, 1, vh));
        assert_eq!(c.infer(ok_p1).unwrap(), vp);
    }
}
