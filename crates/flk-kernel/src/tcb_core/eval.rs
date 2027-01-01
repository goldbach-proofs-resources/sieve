//! Hybrid shallow-recursive / heap-iterative source-expression evaluator into `Val`.

use crate::heap::{EvalFrame, EvalScratch};
use crate::source::{
    self, SrcNodeExt as _, BVAR_MASK, E, HIGH_USE, LOW_USE_MASK, NAT_COLD_BIG, NAT_INLINE_U32,
    NAT_TABLE_U64, OPEN_LEVELS, TAG_APP, TAG_BVAR, TAG_BYTES, TAG_CONST, TAG_FVAR, TAG_LAM,
    TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};
use crate::{
    Check, Env, SmallArgs, V2Error, Val, ABS, MAX_CALL_ARITY, MAX_SEMANTIC_DEPTH,
    NATIVE_DEPTH_LIMIT, R, V,
};

impl Check<'_> {
    #[inline(always)]
    fn eval_cache_key_uses_nz(&self, usage: u32, env: Env) -> Env {
        if usage == 0 {
            0
        } else if (usage & 1) != 0 {
            if usage == 1 {
                self.h.env[env as usize].slots[0]
            } else {
                env
            }
        } else if (usage & BVAR_MASK) != 0 {
            let tz = usage.trailing_zeros();
            // Since `(usage & BVAR_MASK) != 0` and `(usage & 1) == 0`, at least one bit in
            // `1..=30` is set. Thus `(usage & (usage - 1)) == 0` guarantees `OPEN_LEVELS == 0`
            // and a single bit at `tz in 1..=30`; only `tz == 30` (`usage == HIGH_USE`)
            // summarizes multiple possible high BVars and must keep its env chain.
            if (usage & (usage - 1)) == 0 {
                if tz < 8 {
                    self.h.env[env as usize].slots[tz as usize]
                } else if tz < 30 {
                    let mut cur = env;
                    let mut rem = tz;
                    while rem >= 8 {
                        cur = self.h.env[cur as usize].out8;
                        rem -= 8;
                    }
                    self.h.env[cur as usize].slots[rem as usize]
                } else {
                    self.outer(env, tz)
                }
            } else {
                self.outer(env, tz)
            }
        } else {
            self.h.env[env as usize].sub
        }
    }

    #[inline(always)]
    pub(crate) fn eval_cache_key_uses(&self, usage: u32, env: Env) -> Env {
        if env == 0 {
            return 0;
        }
        self.eval_cache_key_uses_nz(usage, env)
    }

    #[inline(always)]
    pub(crate) fn eval_cache_key(&self, e: E, env: Env) -> Env {
        if env == 0 {
            return 0;
        }
        self.eval_cache_key_uses(self.p.uses(e), env)
    }

    #[cfg(test)]
    pub(crate) fn eval_loaded_non_bvar(
        &mut self,
        e: E,
        node: source::SrcExpr,
        uses: u32,
        env: Env,
    ) -> R<V> {
        let v = self.eval_loaded_non_bvar_v(e, node, uses, env);
        self.ok_v(v)
    }

    /// Evaluate a pre-loaded non-`TAG_BVAR` expression node returning `V` (`0` = error in `last_err`).
    #[inline(always)]
    pub(crate) fn eval_loaded_non_bvar_v(
        &mut self,
        e: E,
        node: source::SrcExpr,
        uses: u32,
        env: Env,
    ) -> V {
        const SORT_ZERO_RAW: u64 = source::SrcExpr::new(TAG_SORT, 0, 0).raw();
        debug_assert_ne!(node.tag(), TAG_BVAR);
        if node.raw() == SORT_ZERO_RAW {
            return 1;
        }
        let key = self.eval_cache_key_uses(uses, env);
        let (cache_key, slot_idx, cached) = self.h.eval.probe_slot(e, key);
        if let Some(cached) = cached {
            if self.verify_active() {
                if let Err(err) = self.verify_eval_hit(e, env, cached) {
                    return self.fail_v(err);
                }
            }
            return cached;
        }
        let child_env = if uses == 0 { 0 } else { env };
        if node.tag() == TAG_APP {
            if child_env == 0 {
                self.eval_app_closed_v(cache_key, slot_idx, node)
            } else {
                self.eval_app_v(child_env, cache_key, slot_idx, node)
            }
        } else {
            self.evaluate_v(e, child_env, cache_key, slot_idx, node, uses)
        }
    }

    /// Evaluate `e` under `env`, returning valid `V >= 1` in a single 32-bit register or `0` on
    /// cold error (stored in `self.last_err`).
    #[inline(always)]
    pub(crate) fn eval_v(&mut self, e: E, env: Env) -> V {
        const SORT_ZERO_RAW: u64 = source::SrcExpr::new(TAG_SORT, 0, 0).raw();
        let slot = &self.p.nodes[e as usize];
        let node = slot.expr();
        if node.tag() == TAG_BVAR {
            return self.slot_v(env, node.b());
        }
        if node.raw() == SORT_ZERO_RAW {
            return 1;
        }
        let key = if env == 0 {
            0
        } else {
            self.eval_cache_key_uses_nz(slot.uses, env)
        };
        let (cache_key, slot_idx, cached) = self.h.eval.probe_slot(e, key);
        if let Some(cached) = cached {
            if self.verify_active() {
                if let Err(err) = self.verify_eval_hit(e, env, cached) {
                    return self.fail_v(err);
                }
            }
            return cached;
        }
        let child_env = if slot.uses == 0 { 0 } else { env };
        if node.tag() == TAG_APP {
            if child_env == 0 {
                self.eval_app_closed_v(cache_key, slot_idx, node)
            } else {
                self.eval_app_v(child_env, cache_key, slot_idx, node)
            }
        } else {
            self.evaluate_v(e, child_env, cache_key, slot_idx, node, slot.uses)
        }
    }

    #[inline(always)]
    fn eval_child_v<const CLOSED: bool>(&mut self, e: E, env: Env) -> V {
        const SORT_ZERO_RAW: u64 = source::SrcExpr::new(TAG_SORT, 0, 0).raw();
        let slot = &self.p.nodes[e as usize];
        let node = slot.expr();
        if node.tag() == TAG_BVAR {
            return self.slot_v(if CLOSED { 0 } else { env }, node.b());
        }
        if node.raw() == SORT_ZERO_RAW {
            return 1;
        }
        if CLOSED {
            let (cache_key, slot_idx, cached) = self.h.eval.probe_slot(e, 0);
            if let Some(cached) = cached {
                if self.verify_active() {
                    if let Err(err) = self.verify_eval_hit(e, 0, cached) {
                        return self.fail_v(err);
                    }
                }
                return cached;
            }
            if node.tag() == TAG_APP {
                self.eval_app_closed_v(cache_key, slot_idx, node)
            } else {
                self.evaluate_v(e, 0, cache_key, slot_idx, node, slot.uses)
            }
        } else {
            let uses = slot.uses;
            let key = self.eval_cache_key_uses_nz(uses, env);
            let (cache_key, slot_idx, cached) = self.h.eval.probe_slot(e, key);
            if let Some(cached) = cached {
                if self.verify_active() {
                    if let Err(err) = self.verify_eval_hit(e, env, cached) {
                        return self.fail_v(err);
                    }
                }
                return cached;
            }
            if node.tag() == TAG_APP {
                self.eval_app_v(env, cache_key, slot_idx, node)
            } else {
                self.evaluate_v(e, env, cache_key, slot_idx, node, uses)
            }
        }
    }

    #[inline(always)]
    pub(crate) fn eval(&mut self, e: E, env: Env) -> R<V> {
        let v = self.eval_v(e, env);
        self.ok_v(v)
    }

    /// Extract up to 4 free-variable values from `env` according to `m` (where
    /// `0 < m.count_ones() <= 4` and `m < (1 << 61)`), in ascending de Bruijn order.
    /// Returns `None` if any referenced slot is unbound (`0`, i.e., loose BVar).
    #[inline(always)]
    fn extract_reads_4(&self, env: Env, m: u64) -> Option<[V; 4]> {
        let mut out = [0u32; 4];
        let mut k = 0usize;
        if m < 256 {
            let slots = &self.h.env[env as usize].slots;
            let mut rem = m as u32;
            while rem != 0 {
                let v = slots[rem.trailing_zeros() as usize];
                if v == 0 {
                    return None;
                }
                out[k] = v;
                k += 1;
                rem &= rem - 1;
            }
            return Some(out);
        }
        let mut cur = env;
        let mut rem = m;
        loop {
            let low = (rem as u32) & 0xFF;
            if low != 0 {
                let slots = &self.h.env[cur as usize].slots;
                let mut b = low;
                while b != 0 {
                    let v = slots[b.trailing_zeros() as usize];
                    if v == 0 {
                        return None;
                    }
                    out[k] = v;
                    k += 1;
                    b &= b - 1;
                }
            }
            rem >>= 8;
            if rem == 0 {
                break;
            }
            cur = self.h.env[cur as usize].out8;
        }
        Some(out)
    }

    /// Fast 1..=4-variable environment builder from already-extracted values `vals[..n_vars]`
    /// using `Binding::pad` for zero-hash placeholder slots.
    #[inline]
    fn env_of_small(&mut self, m: u64, vals: &[V; 4], n_vars: usize, sub: u32) -> Env {
        debug_assert!((1..=4).contains(&n_vars) && m.count_ones() as usize == n_vars);
        let hi_bit = 63 - m.leading_zeros();
        let mut out = self.h.roots[sub as usize];
        let mut idx = n_vars;
        for pos in (0..=hi_bit).rev() {
            if (m & (1u64 << pos)) != 0 {
                idx -= 1;
                out = self.push(out, vals[idx]);
            } else {
                let p = self.h.env[out as usize].pad;
                out = if p != 0 { p } else { self.push_pad_miss(out) };
            }
        }
        debug_assert_eq!(idx, 0);
        out
    }

    #[cold]
    #[inline(never)]
    fn eval_iter_v(&mut self, e: E, env: Env) -> V {
        match self.eval_iter(e, env) {
            Ok(v) => v,
            Err(err) => self.fail_v(err),
        }
    }

    #[cfg(test)]
    pub(crate) fn eval_app(&mut self, e: E, env: Env, key: Env, node: source::SrcExpr) -> R<V> {
        let (cache_key, slot_idx, _) = self.h.eval.probe_slot(e, key);
        let v = self.eval_app_v(env, cache_key, slot_idx, node);
        self.ok_v(v)
    }

    #[inline(never)]
    pub(crate) fn eval_app_v(
        &mut self,
        env: Env,
        cache_key: u64,
        slot_idx: u32,
        node: source::SrcExpr,
    ) -> V {
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.eval_iter_v(crate::index::ValueCache::expr_from_key(cache_key), env);
        }
        if !self.tick_step_ok() {
            return 0;
        }
        self.depth += 1;
        let v = self.eval_call_v::<false>(node, env);
        self.depth -= 1;
        if v == 0 {
            return 0;
        }
        self.h.eval.put_slot(slot_idx, cache_key, v);
        v
    }

    #[inline(never)]
    pub(crate) fn eval_app_closed_v(
        &mut self,
        cache_key: u64,
        slot_idx: u32,
        node: source::SrcExpr,
    ) -> V {
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.eval_iter_v(crate::index::ValueCache::expr_from_key(cache_key), 0);
        }
        if !self.tick_step_ok() {
            return 0;
        }
        self.depth += 1;
        let v = self.eval_call_v::<true>(node, 0);
        self.depth -= 1;
        if v == 0 {
            return 0;
        }
        self.h.eval.put_slot(slot_idx, cache_key, v);
        v
    }

    #[inline(never)]
    fn eval_const_miss_v(&mut self, node: source::SrcExpr, sub: u32, idx: usize) -> V {
        if !self.tick_step_ok() {
            return 0;
        }
        let a = node.a();
        let b = node.b();
        let d = match self.decl(a) {
            Ok(d) => d,
            Err(err) => return self.fail_v(err),
        };
        if self.p.decl_lists.len_of(d.params) != self.p.lists.len_of(b) {
            return self.fail_v(V2Error::invalid(
                "LEVEL_ARITY",
                format!("incorrect universe arity for {}", self.p.display_name(a)),
            ));
        }
        let v = if b == 0 {
            self.v_const(a, 0)
        } else {
            match self.h.levels.apply(self.p, b, sub) {
                Ok(us) => self.v_const(a, us),
                Err(err) => return self.fail_v(err),
            }
        };
        if !self.allow_partials && !self.verify_bypass_v9_caches() {
            let cache = self
                .h
                .const_eval_cache
                .get_or_insert_with(crate::Heap::alloc_const_eval_cache);
            cache[idx] = crate::heap::ConstEvalSlot {
                key0: node.raw(),
                sub,
                val: v,
            };
        }
        v
    }

    /// Canonical L2-resident `(SrcExpr::raw, sub) -> Val::Const` evaluation fast path:
    /// deduplicates across all uninterned `SrcExpr` IDs for the same `(name, src_list)` and
    /// eliminates `TAG_CONST` DRAM misses and eviction pollution in the 64 MiB `ValueCache`.
    #[inline(always)]
    pub(crate) fn eval_const_head_v(
        &mut self,
        e: E,
        node: source::SrcExpr,
        uses: u32,
        env: Env,
    ) -> V {
        self.eval_const_head_mode_v::<false>(e, node, uses, env)
    }

    #[inline(always)]
    fn eval_const_head_mode_v<const CLOSED: bool>(
        &mut self,
        e: E,
        node: source::SrcExpr,
        uses: u32,
        env: Env,
    ) -> V {
        debug_assert_eq!(node.tag(), TAG_CONST);
        let key0 = node.raw();
        let sub = if CLOSED || uses == 0 || env == 0 {
            0
        } else {
            self.h.env[env as usize].sub
        };
        let idx = ((key0 ^ (u64::from(sub) << 17)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            >> (64 - crate::heap::CONST_EVAL_BITS)) as usize;
        if !self.verify_bypass_v9_caches() {
            if let Some(cache) = self.h.const_eval_cache.as_deref() {
                let slot = cache[idx];
                if slot.key0 == key0 && slot.sub == sub {
                    if self.verify_active() {
                        if let Err(err) =
                            self.verify_eval_hit(e, if CLOSED { 0 } else { env }, slot.val)
                        {
                            return self.fail_v(err);
                        }
                    }
                    return slot.val;
                }
            }
        }
        self.eval_const_miss_v(node, sub, idx)
    }

    /// Outlined `arity > 16` tail for `eval_call_v`, keeping `SmallArgs` / AVX-512 reverse
    /// and `vzeroupper` completely out of the hot `arity 1..=16` `eval_app_v` body.
    #[cold]
    #[inline(never)]
    fn eval_call_wide_v(&mut self, mut call: source::SrcExpr, stack: &[V; 16], env: Env) -> V {
        let mut tail = SmallArgs::from_slice(stack);
        tail.reverse();
        loop {
            if tail.len() >= MAX_CALL_ARITY {
                return self.fail_v(V2Error::declined("application arity limit exceeded"));
            }
            let v = self.eval_v(call.b(), env);
            if v == 0 {
                return 0;
            }
            tail.push(v);
            let next_f = call.a();
            let nslot = &self.p.nodes[next_f as usize];
            call = nslot.expr();
            if call.tag() != TAG_APP {
                if call.tag() == TAG_CONST {
                    let head = self.eval_const_head_v(next_f, call, nslot.uses, env);
                    if head == 0 {
                        return 0;
                    }
                    tail.reverse();
                    return self.apps_non_app(head, &tail);
                }
                let head = self.eval_non_app_v(next_f, call, nslot.uses, env);
                if head == 0 {
                    return 0;
                }
                tail.reverse();
                return self.apps(head, &tail);
            }
        }
    }

    /// Evaluate a pre-loaded non-`TAG_APP` expression node without re-fetching `self.p.nodes[e]`
    /// or testing `TAG_APP`. Outlined as cold so `eval_call_v` does not inline 5 extra copies of
    /// `eval_cache_key_uses` and `ValueCache::probe_slot` into the hot `TAG_CONST`-head path.
    #[cold]
    #[inline(never)]
    fn eval_non_app_v(&mut self, e: E, node: source::SrcExpr, uses: u32, env: Env) -> V {
        const SORT_ZERO_RAW: u64 = source::SrcExpr::new(TAG_SORT, 0, 0).raw();
        debug_assert_ne!(node.tag(), TAG_APP);
        if node.tag() == TAG_BVAR {
            return self.slot_v(env, node.b());
        }
        if node.raw() == SORT_ZERO_RAW {
            return 1;
        }
        let key = self.eval_cache_key_uses(uses, env);
        let (cache_key, slot_idx, cached) = self.h.eval.probe_slot(e, key);
        if let Some(cached) = cached {
            if self.verify_active() {
                if let Err(err) = self.verify_eval_hit(e, env, cached) {
                    return self.fail_v(err);
                }
            }
            return cached;
        }
        self.evaluate_v(e, env, cache_key, slot_idx, node, uses)
    }

    /// Outlined `arity >= 9` tail for `eval_call_7plus_v`, keeping `[0u32; 16]` zero-init
    /// (`vmovdqu %ymm0` + `vzeroupper`) completely out of the hot arity `1..=8` paths.
    #[inline(never)]
    fn eval_call_9plus_v<const CLOSED: bool>(
        &mut self,
        mut call: source::SrcExpr,
        tail8: &[V; 8],
        env: Env,
    ) -> V {
        let mut stack = [0u32; 16];
        stack[8..16].copy_from_slice(tail8);
        for at in (0..8).rev() {
            let v = self.eval_child_v::<CLOSED>(call.b(), env);
            if v == 0 {
                return 0;
            }
            stack[at] = v;
            let next_f = call.a();
            let nslot = &self.p.nodes[next_f as usize];
            call = nslot.expr();
            if call.tag() != TAG_APP {
                if call.tag() == TAG_CONST {
                    let head = self.eval_const_head_mode_v::<CLOSED>(next_f, call, nslot.uses, env);
                    if head == 0 {
                        return 0;
                    }
                    return self.reg(head, &stack[at..]);
                }
                let head =
                    self.eval_non_app_v(next_f, call, nslot.uses, if CLOSED { 0 } else { env });
                if head == 0 {
                    return 0;
                }
                return self.apps_5plus_general(head, &stack[at..]);
            }
        }
        self.eval_call_wide_v(call, &stack, if CLOSED { 0 } else { env })
    }

    /// Outlined `arity >= 7` fast path for `eval_call_v`: peels arities `7..=8` into direct
    /// scalar locals (`reg_fixed::<7/8>` via `reg78_cache` with zero `[0u32; 16]` zero-init),
    /// delegating `arity >= 9` to `eval_call_9plus_v`.
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn eval_call_7plus_v<const CLOSED: bool>(
        &mut self,
        call: source::SrcExpr,
        a0: V,
        a1: V,
        a2: V,
        a3: V,
        a4: V,
        a5: V,
        env: Env,
    ) -> V {
        let a6 = self.eval_child_v::<CLOSED>(call.b(), env);
        if a6 == 0 {
            return 0;
        }
        let mut f = call.a();
        let mut pslot = &self.p.nodes[f as usize];
        let mut p = pslot.expr();
        if p.tag() != TAG_APP {
            if p.tag() == TAG_CONST {
                let head = self.eval_const_head_mode_v::<CLOSED>(f, p, pslot.uses, env);
                if head == 0 {
                    return 0;
                }
                return self.reg_fixed(head, &[a6, a0, a1, a2, a3, a4, a5]);
            }
            let head = self.eval_non_app_v(f, p, pslot.uses, if CLOSED { 0 } else { env });
            if head == 0 {
                return 0;
            }
            return self.fixed(head, &[a6, a0, a1, a2, a3, a4, a5]);
        }
        let a7 = self.eval_child_v::<CLOSED>(p.b(), env);
        if a7 == 0 {
            return 0;
        }
        f = p.a();
        pslot = &self.p.nodes[f as usize];
        p = pslot.expr();
        if p.tag() != TAG_APP {
            if p.tag() == TAG_CONST {
                let head = self.eval_const_head_mode_v::<CLOSED>(f, p, pslot.uses, env);
                if head == 0 {
                    return 0;
                }
                return self.reg_fixed(head, &[a7, a6, a0, a1, a2, a3, a4, a5]);
            }
            let head = self.eval_non_app_v(f, p, pslot.uses, if CLOSED { 0 } else { env });
            if head == 0 {
                return 0;
            }
            return self.fixed(head, &[a7, a6, a0, a1, a2, a3, a4, a5]);
        }
        self.eval_call_9plus_v::<CLOSED>(p, &[a7, a6, a0, a1, a2, a3, a4, a5], env)
    }

    /// Inline `arity 5..=6` fast path for `eval_call_v` (direct `reg_fixed::<5/6>` with zero
    /// `[0u32; 16]` / `ymm` / `vzeroupper`), delegating `arity >= 7` to `eval_call_7plus_v`.
    #[inline(always)]
    fn eval_call_5plus_v<const CLOSED: bool>(
        &mut self,
        call: source::SrcExpr,
        d: V,
        c: V,
        b: V,
        last: V,
        env: Env,
    ) -> V {
        let e = self.eval_child_v::<CLOSED>(call.b(), env);
        if e == 0 {
            return 0;
        }
        let mut f = call.a();
        let mut pslot = &self.p.nodes[f as usize];
        let mut p = pslot.expr();
        if p.tag() != TAG_APP {
            if p.tag() == TAG_CONST {
                let head = self.eval_const_head_mode_v::<CLOSED>(f, p, pslot.uses, env);
                if head == 0 {
                    return 0;
                }
                return self.reg_fixed(head, &[e, d, c, b, last]);
            }
            let head = self.eval_non_app_v(f, p, pslot.uses, if CLOSED { 0 } else { env });
            if head == 0 {
                return 0;
            }
            return self.fixed(head, &[e, d, c, b, last]);
        }
        let g = self.eval_child_v::<CLOSED>(p.b(), env);
        if g == 0 {
            return 0;
        }
        f = p.a();
        pslot = &self.p.nodes[f as usize];
        p = pslot.expr();
        if p.tag() != TAG_APP {
            if p.tag() == TAG_CONST {
                let head = self.eval_const_head_mode_v::<CLOSED>(f, p, pslot.uses, env);
                if head == 0 {
                    return 0;
                }
                return self.reg_fixed(head, &[g, e, d, c, b, last]);
            }
            let head = self.eval_non_app_v(f, p, pslot.uses, if CLOSED { 0 } else { env });
            if head == 0 {
                return 0;
            }
            return self.fixed(head, &[g, e, d, c, b, last]);
        }
        self.eval_call_7plus_v::<CLOSED>(p, g, e, d, c, b, last, env)
    }

    #[inline(always)]
    fn eval_call_v<const CLOSED: bool>(&mut self, call: source::SrcExpr, env: Env) -> V {
        let last = self.eval_child_v::<CLOSED>(call.b(), env);
        if last == 0 {
            return 0;
        }
        let mut f = call.a();
        let mut pslot = &self.p.nodes[f as usize];
        let mut p = pslot.expr();
        if p.tag() != TAG_APP {
            if p.tag() == TAG_CONST {
                let head = self.eval_const_head_mode_v::<CLOSED>(f, p, pslot.uses, env);
                if head == 0 {
                    return 0;
                }
                return self.reg1(head, last);
            }
            let head = self.eval_non_app_v(f, p, pslot.uses, if CLOSED { 0 } else { env });
            if head == 0 {
                return 0;
            }
            return self.app(head, last);
        }
        let b = self.eval_child_v::<CLOSED>(p.b(), env);
        if b == 0 {
            return 0;
        }
        f = p.a();
        pslot = &self.p.nodes[f as usize];
        p = pslot.expr();
        if p.tag() != TAG_APP {
            if p.tag() == TAG_CONST {
                let head = self.eval_const_head_mode_v::<CLOSED>(f, p, pslot.uses, env);
                if head == 0 {
                    return 0;
                }
                return self.reg2(head, b, last);
            }
            let head = self.eval_non_app_v(f, p, pslot.uses, if CLOSED { 0 } else { env });
            if head == 0 {
                return 0;
            }
            return self.app2(head, b, last);
        }
        let c = self.eval_child_v::<CLOSED>(p.b(), env);
        if c == 0 {
            return 0;
        }
        f = p.a();
        pslot = &self.p.nodes[f as usize];
        p = pslot.expr();
        if p.tag() != TAG_APP {
            if p.tag() == TAG_CONST {
                let head = self.eval_const_head_mode_v::<CLOSED>(f, p, pslot.uses, env);
                if head == 0 {
                    return 0;
                }
                return self.reg_fixed(head, &[c, b, last]);
            }
            let head = self.eval_non_app_v(f, p, pslot.uses, if CLOSED { 0 } else { env });
            if head == 0 {
                return 0;
            }
            return self.fixed(head, &[c, b, last]);
        }
        let d = self.eval_child_v::<CLOSED>(p.b(), env);
        if d == 0 {
            return 0;
        }
        f = p.a();
        pslot = &self.p.nodes[f as usize];
        p = pslot.expr();
        if p.tag() != TAG_APP {
            if p.tag() == TAG_CONST {
                let head = self.eval_const_head_mode_v::<CLOSED>(f, p, pslot.uses, env);
                if head == 0 {
                    return 0;
                }
                return self.reg_fixed(head, &[d, c, b, last]);
            }
            let head = self.eval_non_app_v(f, p, pslot.uses, if CLOSED { 0 } else { env });
            if head == 0 {
                return 0;
            }
            return self.fixed(head, &[d, c, b, last]);
        }
        self.eval_call_5plus_v::<CLOSED>(p, d, c, b, last, env)
    }

    #[cfg(test)]
    pub(crate) fn evaluate(&mut self, e: E, env: Env, key: Env, node: source::SrcExpr) -> R<V> {
        let uses = self.p.uses(e);
        let (cache_key, slot_idx, _) = self.h.eval.probe_slot(e, key);
        let v = self.evaluate_v(e, env, cache_key, slot_idx, node, uses);
        self.ok_v(v)
    }

    #[inline(never)]
    pub(crate) fn evaluate_v(
        &mut self,
        e: E,
        env: Env,
        cache_key: u64,
        slot_idx: u32,
        node: source::SrcExpr,
        uses: u32,
    ) -> V {
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.eval_iter_v(e, env);
        }
        let (a, b) = (node.a(), node.b());
        if node.tag() == TAG_LET && self.p.node(b).tag() == TAG_LET {
            return self.eval_let_chain_v(
                e,
                env,
                crate::index::ValueCache::env_from_key(cache_key),
            );
        }
        if node.tag() == TAG_FVAR {
            if let Some(v) = self.fvar_vals.as_ref().and_then(|m| m.get(&b).copied()) {
                self.h.eval.put_slot(slot_idx, cache_key, v);
                return v;
            }
            return self.fail_v(V2Error::invalid("LOOSE_FVAR", "unexpected FVar in source"));
        }
        if matches!(node.tag(), TAG_LAM | TAG_PI) && env != 0 && !self.verify_bypass_evp() {
            let u = uses;
            if (u & BVAR_MASK) != 0 && (u & LOW_USE_MASK).count_ones() <= 4 {
                let v = self.eval_open_binder_v(e, env, cache_key, slot_idx, node, u);
                if v != u32::MAX {
                    return v;
                }
            }
        }
        if !self.tick_step_ok() {
            return 0;
        }
        self.depth += 1;
        let v: V = match node.tag() {
            TAG_CONST => self.eval_const_head_mode_v::<false>(e, node, uses, env),
            TAG_SORT => {
                let sub = if (uses & OPEN_LEVELS) != 0 {
                    self.h.env[env as usize].sub
                } else {
                    0
                };
                match self.h.levels.instantiate(self.p, b, sub) {
                    Ok(u) => self.v(Val::Sort(u)),
                    Err(err) => self.fail_v(err),
                }
            }
            TAG_LAM => {
                let dom = self.eval_v(a, env);
                if dom == 0 {
                    0
                } else {
                    let body = self.canonical_closed_binder_body(b);
                    match self.capture(body, env) {
                        Ok(scope) => self.v_lam(dom, scope),
                        Err(err) => self.fail_v(err),
                    }
                }
            }
            TAG_PI => {
                let dom = self.eval_v(a, env);
                if dom == 0 {
                    0
                } else {
                    let body = self.canonical_closed_binder_body(b);
                    match self.capture(body, env) {
                        Ok(scope) => self.v_pi(dom, scope),
                        Err(err) => self.fail_v(err),
                    }
                }
            }
            TAG_LET => {
                let (ty_e, val_e) = self.p.lets[a as usize];
                let ty_v = self.eval_v(ty_e, env);
                if ty_v == 0 {
                    0
                } else {
                    let val_v = self.eval_v(val_e, env);
                    if val_v == 0 {
                        0
                    } else {
                        let env2 = self.push(env, val_v);
                        let body = self.eval_v(b, env2);
                        if body == 0 {
                            0
                        } else {
                            self.v(Val::Let(ty_v, val_v, body))
                        }
                    }
                }
            }
            TAG_NAT => match a {
                NAT_INLINE_U32 => self.v(Val::Small(u64::from(b))),
                NAT_TABLE_U64 => self.v(Val::Small(self.p.nat64s[b as usize])),
                NAT_COLD_BIG => self.v(Val::Big(b | ABS)),
                _ => self.fail_v(V2Error::invalid("INVALID_NAT", "invalid nat encoding")),
            },
            TAG_STR => self.v(Val::Str(b)),
            TAG_BYTES => self.v(Val::Bytes(b)),
            TAG_PROJ => {
                let (n, idx) = self.p.projs[a as usize];
                let inner = self.eval_v(b, env);
                if inner == 0 {
                    0
                } else {
                    self.v_proj(n, idx, inner)
                }
            }
            _ => self.fail_v(V2Error::invalid("INVALID_EXPR", "missing expression")),
        };
        self.depth -= 1;
        if v == 0 {
            return 0;
        }
        if matches!(node.tag(), TAG_LAM | TAG_PI) {
            self.record_memo_src(v, e);
        }
        self.h.eval.put_slot(slot_idx, cache_key, v);
        v
    }

    /// For a closed binder (whose body depends ONLY on `BVar(0)`), canonicalize nested
    /// binder bodies differing only in inner binder names/`BinderInfo` so `Scope(fc_b, root)`
    /// hash-conses to the exact same `Val::Lam`/`Val::Pi` with zero environment remapping.
    #[inline]
    fn canonical_closed_binder_body(&mut self, b: E) -> E {
        if self.verify_bypass_evp() {
            return b;
        }
        let bnode = self.p.node(b);
        if (bnode.uses & BVAR_MASK) != 1 {
            return b;
        }
        if !matches!(bnode.tag(), TAG_LAM | TAG_PI) {
            return b;
        }
        if let Some(fc_b) = self
            .h
            .copies
            .resolve(self.p, b, crate::copies::DEFAULT_COPY_BUDGET)
        {
            if fc_b != b && (self.p.uses(fc_b) & BVAR_MASK) == 1 {
                return fc_b;
            }
        }
        b
    }

    /// Canonicalize a compact open `TAG_LAM` or `TAG_PI` expression via bounded `CopyCache`
    /// paired with value-keyed `EvpCache` (`<= 4` free vars). Returns `u32::MAX` when bypassed
    /// (giant one-off proof lambdas), `0` on error (stored in `self.last_err`), or valid `V >= 1`.
    #[inline(never)]
    fn eval_open_binder_v(
        &mut self,
        e: E,
        env: Env,
        cache_key: u64,
        eval_slot_idx: u32,
        node: source::SrcExpr,
        u: u32,
    ) -> V {
        let m_e = if (u & HIGH_USE) == 0 {
            u64::from(u & LOW_USE_MASK)
        } else {
            match self.p.exact_mask61(e) {
                Some(m) => m,
                None => return u32::MAX,
            }
        };
        if m_e == 0 {
            return u32::MAX;
        }
        let n_vars = m_e.count_ones();
        if n_vars > 4 {
            return u32::MAX;
        }
        let Some(fc) = self
            .h
            .copies
            .resolve(self.p, e, crate::copies::DEFAULT_COPY_BUDGET)
        else {
            return u32::MAX;
        };
        let sub = if (u & OPEN_LEVELS) != 0 {
            self.h.env[env as usize].sub
        } else {
            0
        };
        let Some(vals) = self.extract_reads_4(env, m_e) else {
            return u32::MAX;
        };
        let (evp_slot_idx, cached) = self.h.evp.probe_small(fc, sub, vals, self.p.nodes.len());
        if cached != 0 {
            if self.verify_active() {
                if let Err(err) = self.verify_eval_hit(e, env, cached) {
                    return self.fail_v(err);
                }
            }
            self.h.eval.put_slot(eval_slot_idx, cache_key, cached);
            return cached;
        }

        let (target_e, target_node, target_env) = if fc == e {
            (e, node, env)
        } else if let Some(m_fc) = self.p.exact_mask61(fc) {
            if m_fc.count_ones() != n_vars {
                return u32::MAX;
            }
            let env_fc = if m_e == m_fc {
                env
            } else if m_e > m_fc && {
                let by = m_e.trailing_zeros().wrapping_sub(m_fc.trailing_zeros());
                by < 64 && (m_e >> by) == m_fc
            } {
                let by = m_e.trailing_zeros() - m_fc.trailing_zeros();
                self.outer(env, by)
            } else {
                self.env_of_small(m_fc, &vals, n_vars as usize, sub)
            };
            (fc, self.p.expr(fc), env_fc)
        } else {
            (e, node, env)
        };

        if !self.tick_step_ok() {
            return 0;
        }
        self.depth += 1;
        let dom = self.eval_v(target_node.a(), target_env);
        let v = if dom == 0 {
            0
        } else {
            match self.capture(target_node.b(), target_env) {
                Ok(scope) => {
                    if node.tag() == TAG_LAM {
                        self.v_lam(dom, scope)
                    } else {
                        self.v_pi(dom, scope)
                    }
                }
                Err(err) => self.fail_v(err),
            }
        };
        self.depth -= 1;
        if v == 0 {
            return 0;
        }
        self.record_memo_src(v, target_e);
        self.h.evp.put_at(evp_slot_idx, fc, sub, vals, v);
        self.h.eval.put_slot(eval_slot_idx, cache_key, v);
        v
    }

    /// Recompute `eval(e, env)` bypassing the cached slot for `(e, env)` without adding
    /// a second call site to `eval_call` (preserving single-caller LLVM inlining).
    #[cfg(any(test, feature = "verify-caches"))]
    #[cold]
    #[inline(never)]
    pub(crate) fn eval_uncached(&mut self, e: E, env: Env) -> R<V> {
        let key = self.eval_cache_key(e, env);
        let (idx, prev) = self.h.eval.take_slot(e, key);
        let prev_bypass = if let Some(st) = self.verify.as_deref_mut() {
            let p = (st.bypass_evp, st.bypass_v9_caches);
            st.bypass_evp = true;
            st.bypass_v9_caches = true;
            Some(p)
        } else {
            None
        };
        let res = self.eval(e, env);
        if let (Some((p_evp, p_v9)), Some(st)) = (prev_bypass, self.verify.as_deref_mut()) {
            st.bypass_evp = p_evp;
            st.bypass_v9_caches = p_v9;
        }
        self.h.eval.restore_slot(idx, prev);
        res
    }

    #[cold]
    #[inline(never)]
    fn eval_let_chain_v(&mut self, first_e: E, first_env: Env, first_key: Env) -> V {
        match self.eval_let_chain(first_e, first_env, first_key) {
            Ok(v) => v,
            Err(err) => self.fail_v(err),
        }
    }

    /// Peel arbitrary-length `let x := v in body` chains iteratively in O(1) OS stack.
    #[cold]
    #[inline(never)]
    fn eval_let_chain(&mut self, first_e: E, first_env: Env, first_key: Env) -> R<V> {
        let mut inline: [(E, Env, V, V); 16] = [(0, 0, 0, 0); 16];
        let mut inline_len = 0usize;
        let mut spill: Vec<(E, Env, V, V)> = Vec::new();
        let mut cur_e = first_e;
        let mut cur_env = first_env;
        let mut cur_key = first_key;
        let tail_val = loop {
            let node = self.p.expr(cur_e);
            if node.tag() != TAG_LET {
                break self.eval(cur_e, cur_env)?;
            }
            if inline_len > 0 {
                cur_key = self.eval_cache_key(cur_e, cur_env);
                let cached = self.h.eval.get(cur_e, cur_key);
                if cached != 0 {
                    break cached;
                }
            }
            self.start()?;
            let res: R<(V, V)> = (|| {
                let (ty_e, val_e) = self.p.lets[node.a() as usize];
                let ty_v = self.eval(ty_e, cur_env)?;
                let val_v = self.eval(val_e, cur_env)?;
                Ok((ty_v, val_v))
            })();
            self.depth -= 1;
            let (ty_v, val_v) = res?;
            let entry = (cur_e, cur_key, ty_v, val_v);
            if inline_len < inline.len() {
                inline[inline_len] = entry;
                inline_len += 1;
            } else {
                spill.push(entry);
            }
            cur_env = self.push(cur_env, val_v);
            cur_e = node.b();
        };
        let mut acc = tail_val;
        for (e, k, ty_v, val_v) in spill.into_iter().rev() {
            acc = self.v(Val::Let(ty_v, val_v, acc));
            self.h.eval.put(e, k, acc);
        }
        for &(e, k, ty_v, val_v) in inline[..inline_len].iter().rev() {
            acc = self.v(Val::Let(ty_v, val_v, acc));
            self.h.eval.put(e, k, acc);
        }
        Ok(acc)
    }

    /// Heap-backed iterative `eval` fallback triggered only when `self.depth >= NATIVE_DEPTH_LIMIT`.
    #[cold]
    pub(crate) fn eval_iter(&mut self, root_e: E, root_env: Env) -> R<V> {
        self.with_depth_guard(|this| this.eval_iter_inner(root_e, root_env))
    }

    #[cold]
    fn eval_iter_inner(&mut self, root_e: E, root_env: Env) -> R<V> {
        use EvalFrame as Frame;
        // Nested applications append disjoint suffixes. Each expression ID
        // is overwritten by its result, in head-to-tail evaluation order.
        // Taking scratch leaves an empty workspace behind on every error.
        let EvalScratch {
            mut stack,
            mut calls,
        } = std::mem::take(&mut self.h.deep_eval);
        let mut cur_e = root_e;
        let mut cur_env = root_env;
        let mut result: V;

        'dispatch: loop {
            if stack.len() as u32 + self.depth >= MAX_SEMANTIC_DEPTH {
                return Err(self.semantic_depth_exceeded());
            }
            self.tick_step()?;
            let node = self.p.node(cur_e);
            if node.tag() == TAG_BVAR {
                result = self.slot(cur_env, node.b())?;
            } else {
                let key = self.eval_cache_key_uses(node.uses, cur_env);
                let cached = self.h.eval.get(cur_e, key);
                if cached != 0 {
                    if self.verify_active() {
                        self.verify_eval_hit(cur_e, cur_env, cached)?;
                    }
                    result = cached;
                } else {
                    match node.tag() {
                        TAG_APP => {
                            let start = calls.len();
                            let mut cursor = node;
                            loop {
                                calls.push(cursor.b());
                                let next_f = cursor.a();
                                cursor = self.p.node(next_f);
                                if cursor.tag() != TAG_APP {
                                    calls.push(next_f);
                                    break;
                                }
                            }
                            calls[start..].reverse();
                            stack.push(Frame::App {
                                e: cur_e,
                                key,
                                env: cur_env,
                                start,
                                next: start,
                            });
                            cur_e = calls[start];
                            continue 'dispatch;
                        }
                        TAG_LAM => {
                            stack.push(Frame::Lam {
                                e: cur_e,
                                key,
                                env: cur_env,
                                body: node.b(),
                            });
                            cur_e = node.a();
                            continue 'dispatch;
                        }
                        TAG_PI => {
                            stack.push(Frame::Pi {
                                e: cur_e,
                                key,
                                env: cur_env,
                                body: node.b(),
                            });
                            cur_e = node.a();
                            continue 'dispatch;
                        }
                        TAG_LET => {
                            let (ty_e, val_e) = self.p.lets[node.a() as usize];
                            stack.push(Frame::LetTy {
                                e: cur_e,
                                key,
                                env: cur_env,
                                val_e,
                                body_e: node.b(),
                            });
                            cur_e = ty_e;
                            continue 'dispatch;
                        }
                        TAG_PROJ => {
                            let (name, idx) = self.p.projs[node.a() as usize];
                            stack.push(Frame::Proj {
                                e: cur_e,
                                key,
                                name,
                                idx,
                            });
                            cur_e = node.b();
                            continue 'dispatch;
                        }
                        TAG_CONST => {
                            let d = self.decl(node.a())?;
                            if self.p.decl_lists.len_of(d.params) != self.p.lists.len_of(node.b()) {
                                return Err(V2Error::invalid(
                                    "LEVEL_ARITY",
                                    format!(
                                        "incorrect universe arity for {}",
                                        self.p.display_name(node.a())
                                    ),
                                ));
                            }
                            let sub = if (node.uses & OPEN_LEVELS) != 0 {
                                self.h.env[cur_env as usize].sub
                            } else {
                                0
                            };
                            let us = self.h.levels.apply(self.p, node.b(), sub)?;
                            let v = self.v(Val::Const(node.a(), us));
                            self.h.eval.put(cur_e, key, v);
                            result = v;
                        }
                        TAG_SORT => {
                            let sub = if (node.uses & OPEN_LEVELS) != 0 {
                                self.h.env[cur_env as usize].sub
                            } else {
                                0
                            };
                            let u = self.h.levels.instantiate(self.p, node.b(), sub)?;
                            let v = self.v(Val::Sort(u));
                            self.h.eval.put(cur_e, key, v);
                            result = v;
                        }
                        TAG_NAT => {
                            let val = match node.a() {
                                NAT_INLINE_U32 => Val::Small(u64::from(node.b())),
                                NAT_TABLE_U64 => Val::Small(self.p.nat64s[node.b() as usize]),
                                NAT_COLD_BIG => Val::Big(node.b() | ABS),
                                _ => {
                                    return Err(V2Error::invalid(
                                        "INVALID_NAT",
                                        "invalid nat encoding",
                                    ));
                                }
                            };
                            let v = self.v(val);
                            self.h.eval.put(cur_e, key, v);
                            result = v;
                        }
                        TAG_STR => {
                            let v = self.v(Val::Str(node.b()));
                            self.h.eval.put(cur_e, key, v);
                            result = v;
                        }
                        TAG_BYTES => {
                            let v = self.v(Val::Bytes(node.b()));
                            self.h.eval.put(cur_e, key, v);
                            result = v;
                        }
                        TAG_FVAR => {
                            if let Some(v) = self
                                .fvar_vals
                                .as_ref()
                                .and_then(|m| m.get(&node.b()).copied())
                            {
                                self.h.eval.put(cur_e, key, v);
                                result = v;
                            } else {
                                return Err(V2Error::invalid(
                                    "LOOSE_FVAR",
                                    "unexpected FVar in source",
                                ));
                            }
                        }
                        _ => {
                            return Err(V2Error::invalid("INVALID_EXPR", "missing expression"));
                        }
                    }
                }
            }

            // Deliver `result` up the continuation stack.
            while let Some(frame) = stack.pop() {
                match frame {
                    Frame::App {
                        e,
                        key,
                        env,
                        start,
                        next,
                    } => {
                        calls[next] = result;
                        let next = next + 1;
                        if next < calls.len() {
                            stack.push(Frame::App {
                                e,
                                key,
                                env,
                                start,
                                next,
                            });
                            cur_e = calls[next];
                            cur_env = env;
                            continue 'dispatch;
                        }
                        let v = self.apps(calls[start], &calls[start + 1..]);
                        calls.truncate(start);
                        self.h.eval.put(e, key, v);
                        result = v;
                    }
                    Frame::Lam { e, key, env, body } => {
                        let scope = self.capture(body, env)?;
                        let v = self.v(Val::Lam(result, scope));
                        self.record_memo_src(v, e);
                        self.h.eval.put(e, key, v);
                        result = v;
                    }
                    Frame::Pi { e, key, env, body } => {
                        let scope = self.capture(body, env)?;
                        let v = self.v(Val::Pi(result, scope));
                        self.record_memo_src(v, e);
                        self.h.eval.put(e, key, v);
                        result = v;
                    }
                    Frame::LetTy {
                        e,
                        key,
                        env,
                        val_e,
                        body_e,
                    } => {
                        stack.push(Frame::LetVal {
                            e,
                            key,
                            env,
                            ty_v: result,
                            body_e,
                        });
                        cur_e = val_e;
                        cur_env = env;
                        continue 'dispatch;
                    }
                    Frame::LetVal {
                        e,
                        key,
                        env,
                        ty_v,
                        body_e,
                    } => {
                        let next_env = self.push(env, result);
                        stack.push(Frame::LetBody {
                            e,
                            key,
                            ty_v,
                            val_v: result,
                        });
                        cur_e = body_e;
                        cur_env = next_env;
                        continue 'dispatch;
                    }
                    Frame::LetBody {
                        e,
                        key,
                        ty_v,
                        val_v,
                    } => {
                        let v = self.v(Val::Let(ty_v, val_v, result));
                        self.h.eval.put(e, key, v);
                        result = v;
                    }
                    Frame::Proj { e, key, name, idx } => {
                        let v = self.v(Val::Proj(name, idx, result));
                        self.h.eval.put(e, key, v);
                        result = v;
                    }
                }
            }
            debug_assert!(calls.is_empty());
            if stack.capacity() <= 1024 && calls.capacity() <= 8192 {
                self.h.deep_eval = EvalScratch { stack, calls };
            }
            return Ok(result);
        }
    }
}
