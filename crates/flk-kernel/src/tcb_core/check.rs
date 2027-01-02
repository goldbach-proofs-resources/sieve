//! Core `Check<'a>` state, hash-consing value constructors, environments, and depth/heap guards.

use num_bigint::BigUint;
use rustc_hash::FxHashMap as Map;

use crate::compute::{ComputeScratch, SharedNaturals};
use crate::index::{
    app_hash_finish, app_hash_init, app_hash_pair, app_hash_slice, app_hash_step,
    app_hash_two_slices, hash2, hash3,
};
use crate::locals::{self, mark, merge};
use crate::nat::Primitives;
use crate::source::{
    self, DeclEntry, DeclKind, List, Name, ProgramView, SrcNodeExt as _, BVAR_MASK, E, PARTIAL_BIT,
    SKIPPED_PARTIAL, SKIPPED_UNSAFE, TAG_BVAR,
};
#[cfg(any(test, feature = "verify-caches"))]
use crate::verify_cache::CacheVerifyState;
use crate::{
    Binding, Env, Heap, Memo, Scope, SmallArgs, TransparencyMode, V2Error, Val, ValEntry, ABS,
    MAX_HEAP_ARGS, MAX_HEAP_ENVS, MAX_HEAP_VALS, MAX_NATIVE_OS_DEPTH, R, V,
};

#[repr(C)]
pub(crate) struct Check<'a> {
    // Hot L1 cache-line 0/1 scalars & pointers accessed on every eval/infer/eq step.
    pub(crate) p: &'a ProgramView<'a>,
    pub(crate) limit: u32,
    pub(crate) depth: u32,
    pub(crate) steps: u64,
    pub(crate) budget: u64,
    pub(crate) in_speculate: bool,
    pub(crate) spec_depth: u8,
    /// Tracks whether the current `eq()` derivation used any non-confluent / non-transitive
    /// rule (proof irrelevance, `struct_eta`, `literal_eta`, `fun_eta`, unit-struct eta,
    /// K-reduction, `compute`, iterative `eq_iter`, or an impure `EqCache` positive hit).
    /// Only 100% pure reduction/congruence equalities (`!eq_impure`) may merge into `uf_parent`,
    /// preserving Lean 4's non-transitive algorithmic DefEq invariant (Lean #14806/#14807).
    pub(crate) eq_impure: bool,
    /// Tracks whether the current `whnf_inner` / `eval_iter` invoked K-reduction (`r.k`),
    /// preventing K-reduced WHNF steps from merging into `uf_parent`.
    pub(crate) whnf_used_k: bool,
    pub(crate) transparency: TransparencyMode,
    pub(crate) allow_partials: bool,
    /// True only when `--verify-caches` / `--verify-sample <N>` is active (compiled out in
    /// default release builds so hot paths have zero extra branches or code-size growth).
    #[cfg(any(test, feature = "verify-caches"))]
    pub(crate) verify_active: bool,
    pub(crate) nat_valid_after: u32,
    pub(crate) string_valid_after: u32,
    pub(crate) string_expand_valid_after: u32,
    pub(crate) byte_array_valid_after: u32,
    // Hot worker heap immediately following scalars.
    pub(crate) h: Heap,
    // Cold fields (only touched on compute, LSP queries, or bounded prim certification).
    pub(crate) byte_array_expand_valid_after: u32,
    pub(crate) naturals: &'a SharedNaturals,
    pub(crate) compute: Option<ComputeScratch>,
    pub(crate) prim: Primitives,
    /// Cold state for `--verify-caches` / `--verify-sample <N>` (`None` when disabled).
    #[cfg(any(test, feature = "verify-caches"))]
    pub(crate) verify: Option<Box<CacheVerifyState>>,
    /// Memoized symbolic certification of `Nat.sub va (Nat.succ vb) ≡ Nat.pred (Nat.sub va vb)`
    /// keyed by `(sub_name, pred_name, min_limit)` for aligned `Nat.sub` / `Nat.pred` stepping.
    pub(crate) nat_sub_pred_cache: Option<(Name, Name, u32, bool)>,
    /// Cold free-variable environment bound ONLY during `V2Transaction` elaborator/LSP queries.
    /// Always `None` during declaration/module checking so `TAG_FVAR` strictly fails with `LOOSE_FVAR`.
    pub(crate) fvar_vals: Option<Map<u32, V>>,
    /// Optional per-instance heap capacity cap enforced in both debug and release builds
    /// (used by bounded primitive certification to bound worst-case memory on untrusted inputs).
    pub(crate) heap_cap: usize,
    /// Cold error side-channel populated ONLY on error paths (`V == 0` sentinel returns),
    /// allowing hot single-register `V` returns without `Result<V, V2Error>` tag shuffling.
    pub(crate) last_err: Option<V2Error>,
    /// Cooperative parallel-worker cancellation signal: points to the scheduler's shared
    /// `earliest_err: AtomicU32` and is polled ONLY on coarse periodic boundaries
    /// (`check_heap_capacity_slow`, compute fuel chunks/GC) for zero hot-path overhead.
    #[cfg(feature = "native-io")]
    pub(crate) cancel: Option<&'a std::sync::atomic::AtomicU32>,
    /// Declaration/entry index bound for this worker's current item: cancellation fires iff
    /// `*cancel <= cancel_bound`, so an earlier failing declaration immediately cancels
    /// dependent later workers without ever cancelling an earlier declaration.
    #[cfg(feature = "native-io")]
    pub(crate) cancel_bound: u32,
    #[cfg(test)]
    pub(crate) heap_cap_override: Option<usize>,
}

impl<'a> Check<'a> {
    pub(crate) fn new(
        p: &'a ProgramView<'a>,
        prim: Primitives,
        naturals: &'a SharedNaturals,
    ) -> Self {
        Self::with_heap(p, prim, naturals, Heap::new(), None)
    }

    pub(crate) fn with_heap(
        p: &'a ProgramView<'a>,
        prim: Primitives,
        naturals: &'a SharedNaturals,
        h: Heap,
        compute: Option<ComputeScratch>,
    ) -> Self {
        #[cfg(any(test, feature = "verify-caches"))]
        let (verify_active, verify) = {
            let verify_rate = prim.verify_cache_rate;
            if verify_rate != 0 {
                (true, Some(Box::new(CacheVerifyState::new(verify_rate))))
            } else {
                (false, None)
            }
        };
        Self {
            p,
            limit: 0,
            depth: 0,
            steps: 0,
            budget: u64::MAX,
            in_speculate: false,
            spec_depth: 0,
            eq_impure: false,
            whnf_used_k: false,
            transparency: TransparencyMode::All,
            allow_partials: false,
            #[cfg(any(test, feature = "verify-caches"))]
            verify_active,
            nat_valid_after: u32::MAX,
            string_valid_after: u32::MAX,
            string_expand_valid_after: u32::MAX,
            byte_array_valid_after: u32::MAX,
            h,
            byte_array_expand_valid_after: u32::MAX,
            naturals,
            compute,
            prim,
            #[cfg(any(test, feature = "verify-caches"))]
            verify,
            nat_sub_pred_cache: None,
            fvar_vals: None,
            heap_cap: usize::MAX,
            last_err: None,
            #[cfg(feature = "native-io")]
            cancel: None,
            #[cfg(feature = "native-io")]
            cancel_bound: u32::MAX,
            #[cfg(test)]
            heap_cap_override: None,
        }
    }

    #[cfg(feature = "native-io")]
    #[inline(always)]
    pub(crate) fn set_cancel(
        &mut self,
        earliest: Option<&'a std::sync::atomic::AtomicU32>,
        bound: u32,
    ) {
        self.cancel = earliest;
        self.cancel_bound = bound;
    }

    #[inline(always)]
    pub(crate) fn is_cancelled(&self) -> bool {
        #[cfg(feature = "native-io")]
        if let Some(earliest) = self.cancel {
            return earliest.load(std::sync::atomic::Ordering::Relaxed) <= self.cancel_bound;
        }
        false
    }

    #[inline(always)]
    pub(crate) fn can_unfold_kind(&self, kind: DeclKind) -> bool {
        match self.transparency {
            TransparencyMode::All => matches!(kind, DeclKind::Def { .. } | DeclKind::Thm(_)),
            // Kernel IR has no `@[instance]` extension table; `Instances` matches `Default`.
            TransparencyMode::Default | TransparencyMode::Instances => {
                matches!(kind, DeclKind::Def { height, .. } if height > 0)
            }
            TransparencyMode::Reducible => {
                matches!(
                    kind,
                    DeclKind::Def {
                        height: u32::MAX,
                        ..
                    }
                )
            }
        }
    }

    #[inline(always)]
    pub(crate) fn big(&self, i: u32) -> &BigUint {
        if (i & ABS) != 0 {
            &self.p.big[(i & !ABS) as usize]
        } else {
            &self.h.big[i as usize]
        }
    }

    #[inline(always)]
    pub(crate) fn p_bytes(&self, i: u32) -> &'a [u8] {
        if (i & ABS) != 0 {
            self.p.strings[(i & !ABS) as usize].as_bytes()
        } else {
            &self.p.byte_arrays[i as usize]
        }
    }

    #[inline(always)]
    pub(crate) fn node(&self, v: V) -> Val {
        self.h.slots[v as usize].val
    }

    #[inline(always)]
    pub(crate) fn top(&self, v: V) -> u32 {
        self.h.slots[v as usize].memo.top
    }

    #[inline(always)]
    pub(crate) fn memo_src(&self, v: V) -> E {
        self.h.memo_src.get(v as usize).copied().unwrap_or(u32::MAX)
    }

    #[inline(always)]
    pub(crate) fn record_memo_src(&mut self, v: V, e: E) {
        if !self.p.has_cold_binders() {
            return;
        }
        let idx = v as usize;
        if idx >= self.h.memo_src.len() {
            self.h.memo_src.resize(idx + 1, u32::MAX);
        }
        if self.h.memo_src[idx] == u32::MAX {
            self.h.memo_src[idx] = e;
        }
    }

    #[inline(always)]
    pub(crate) fn scope_top(&self, s: Scope) -> u32 {
        if (s.0 & ABS) != 0 {
            merge(self.top(s.1), self.top(s.0 & !ABS))
        } else {
            self.h.env[s.1 as usize].top
        }
    }

    #[inline]
    pub(crate) fn v(&mut self, t: Val) -> V {
        if let Val::Sort(u) = t {
            if u <= 1 {
                return u + 1;
            }
        }
        if let Some(existing) = self.h.ids.insert_val(&self.h.slots, t) {
            return existing;
        }
        self.v_insert_miss(t)
    }

    #[inline(never)]
    fn v_push_direct(&mut self, t: Val, ty: V, top: u32) -> V {
        let id = self.h.slots.len();
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        self.h.slots.push(ValEntry {
            val: t,
            memo: Memo {
                ty,
                top,
                ..Default::default()
            },
        });
        self.h.uf_parent.push(id as V);
        id as V
    }

    /// Push a structurally irreducible `Val` (`Lam`/`Pi`/`Local`) with `memo.step = id` and
    /// `memo.wh = id` pre-populated at allocation time (0 extra lookups, 0 extra branches).
    #[inline(never)]
    fn v_push_irred(&mut self, t: Val, ty: V, top: u32) -> V {
        let id = self.h.slots.len();
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let id_v = id as V;
        self.h.slots.push(ValEntry {
            val: t,
            memo: Memo {
                ty,
                step: id_v,
                wh: id_v,
                top,
            },
        });
        self.h.uf_parent.push(id_v);
        id_v
    }

    /// Push a `Val::Const` with `memo.step = id` (`core(id) == id`, `delta` uncached)
    /// pre-populated at allocation time (0 extra lookups, 0 extra branches).
    #[inline(never)]
    fn v_push_const(&mut self, n: Name, l: List) -> V {
        let id = self.h.slots.len();
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let id_v = id as V;
        self.h.slots.push(ValEntry {
            val: Val::Const(n, l),
            memo: Memo {
                ty: 0,
                step: id_v,
                wh: 0,
                top: 0,
            },
        });
        self.h.uf_parent.push(id_v);
        id_v
    }

    /// Monomorphic `Val::Const` interner with an L2-resident direct-mapped cache bypassing
    /// `DenseIndex` probes and `slots` indirection on repeated constant lookups.
    #[inline]
    pub(crate) fn v_const(&mut self, n: Name, l: List) -> V {
        let key = u64::from(n) | (u64::from(l) << 32);
        debug_assert!(
            key != u64::MAX,
            "Val::Const key collided with cache sentinel"
        );
        let idx = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - crate::heap::CONST_CACHE_BITS))
            as usize;
        if let Some(cache) = self.h.const_cache.as_deref() {
            let (ck, cv) = cache[idx];
            if ck == key {
                return cv;
            }
        }
        self.v_const_miss(n, l, key, idx)
    }

    #[inline(never)]
    fn v_const_miss(&mut self, n: Name, l: List, key: u64, idx: usize) -> V {
        let slots = &self.h.slots;
        let id = slots.len();
        let v = if let Some(existing) = self.h.ids.register(
            id,
            hash2(n ^ 0x615b_e7ab, l),
            |j| matches!(slots[j].val, Val::Const(n2, l2) if n2 == n && l2 == l),
        ) {
            existing
        } else {
            self.v_push_const(n, l)
        };
        let cache = self
            .h
            .const_cache
            .get_or_insert_with(Heap::alloc_const_cache);
        cache[idx] = (key, v);
        v
    }

    /// Monomorphic `Val::Lam` interner bypassing `Val::fingerprint` and `Val::eq` jump tables.
    #[inline]
    pub(crate) fn v_lam(&mut self, d: V, s: Scope) -> V {
        let slots = &self.h.slots;
        let id = slots.len();
        if let Some(existing) = self.h.ids.register(
            id,
            hash3(d ^ 0x537a_dc47, s.0, s.1),
            |j| matches!(slots[j].val, Val::Lam(d2, s2) if d2 == d && s2 == s),
        ) {
            return existing;
        }
        let top = merge(self.top(d), self.scope_top(s));
        self.v_push_irred(Val::Lam(d, s), 0, top)
    }

    /// Monomorphic `Val::Pi` interner bypassing `Val::fingerprint` and `Val::eq` jump tables.
    #[inline]
    pub(crate) fn v_pi(&mut self, d: V, s: Scope) -> V {
        let slots = &self.h.slots;
        let id = slots.len();
        if let Some(existing) = self.h.ids.register(
            id,
            hash3(d ^ 0x172d_7111, s.0, s.1),
            |j| matches!(slots[j].val, Val::Pi(d2, s2) if d2 == d && s2 == s),
        ) {
            return existing;
        }
        let top = merge(self.top(d), self.scope_top(s));
        self.v_push_irred(Val::Pi(d, s), 0, top)
    }

    /// Monomorphic `Val::Proj` interner bypassing `Val::fingerprint` and `Val::eq` jump tables.
    #[inline]
    pub(crate) fn v_proj(&mut self, n: Name, i: u32, x: V) -> V {
        let slots = &self.h.slots;
        let id = slots.len();
        if let Some(existing) = self.h.ids.register(
            id,
            hash3(n ^ 0xfb77_836d, i, x),
            |j| matches!(slots[j].val, Val::Proj(n2, i2, x2) if n2 == n && i2 == i && x2 == x),
        ) {
            return existing;
        }
        let top = self.top(x);
        self.v_push_direct(Val::Proj(n, i, x), 0, top)
    }

    /// Monomorphic `Val::Local` interner bypassing `Val::fingerprint` and `Val::eq` jump tables.
    #[inline]
    pub(crate) fn v_local(&mut self, i: u32, ty: V) -> V {
        let slots = &self.h.slots;
        let id = slots.len();
        if let Some(existing) = self.h.ids.register(
            id,
            hash2(i ^ 0x3972_5e09, ty),
            |j| matches!(slots[j].val, Val::Local(i2, t2) if i2 == i && t2 == ty),
        ) {
            return existing;
        }
        let top = merge(self.top(ty), mark(i));
        self.v_push_irred(Val::Local(i, ty), ty, top)
    }

    #[inline(never)]
    fn v_insert_miss(&mut self, t: Val) -> V {
        let id = self.h.slots.len();
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let id_v = id as V;
        let (ty, top, step, wh) = match t {
            Val::Local(i, ty) => (ty, merge(self.top(ty), mark(i)), id_v, id_v),
            Val::App(..) => unreachable!("App nodes must be created via reg()"),
            Val::Proj(_, _, x) => (0, self.top(x), 0, 0),
            Val::Pi(d, s) | Val::Lam(d, s) => {
                (0, merge(self.top(d), self.scope_top(s)), id_v, id_v)
            }
            Val::Let(d, x, b) => (0, merge(merge(self.top(d), self.top(x)), self.top(b)), 0, 0),
            Val::Const(..) => (0, 0, id_v, 0),
            Val::Sort(_) | Val::Small(_) | Val::Big(_) | Val::Str(_) | Val::Bytes(_) => {
                (0, 0, id_v, id_v)
            }
        };
        self.h.slots.push(ValEntry {
            val: t,
            memo: Memo { ty, step, wh, top },
        });
        self.h.uf_parent.push(id_v);
        id_v
    }

    #[inline(always)]
    pub(crate) fn app(&mut self, f: V, arg: V) -> V {
        if let Val::App(g, f_start, f_len) = self.node(f) {
            return self.apps_extend(f, g, f_start, f_len, &[arg]);
        }
        self.reg1(f, arg)
    }

    #[inline(always)]
    pub(crate) fn app2(&mut self, f: V, x0: V, x1: V) -> V {
        if let Val::App(g, f_start, f_len) = self.node(f) {
            return self.apps_extend(f, g, f_start, f_len, &[x0, x1]);
        }
        self.reg2(f, x0, x1)
    }

    #[cold]
    #[inline(never)]
    fn args_offset_overflow() -> ! {
        panic!("argument slice offset overflow")
    }

    #[cold]
    #[inline(never)]
    fn arity_overflow() -> ! {
        panic!("application arity overflow")
    }

    #[inline(always)]
    fn args_start_u32(&self) -> u32 {
        let n = self.h.args.len();
        if n > u32::MAX as usize {
            Self::args_offset_overflow();
        }
        n as u32
    }

    #[inline(always)]
    fn arity_u32(n: usize) -> u32 {
        if n > u32::MAX as usize {
            Self::arity_overflow();
        }
        n as u32
    }

    /// Zero-slice specialized 1-argument `Val::App` registration with L2-resident direct-mapped cache.
    #[inline]
    pub(crate) fn reg1(&mut self, f: V, x0: V) -> V {
        debug_assert!(f != 0 && x0 != 0);
        let key = u64::from(f) | (u64::from(x0) << 32);
        let mixed = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let idx = (mixed >> (64 - crate::heap::REG1_CACHE_BITS)) as usize;
        if let Some(cache) = self.h.reg1_cache.as_deref() {
            let (ck, cv) = cache[idx];
            if ck == key {
                return cv;
            }
        }
        self.reg1_miss(f, x0, key, (mixed >> 32) as u32, idx)
    }

    #[inline(never)]
    fn reg1_miss(&mut self, f: V, x0: V, key: u64, hash: u32, idx: usize) -> V {
        let slots = &self.h.slots;
        let args = &self.h.args;
        let id = slots.len();
        let v = if let Some(existing) = self.h.ids.register(
            id,
            hash,
            |j| matches!(slots[j].val, Val::App(g, start, 1) if f == g && args[start as usize] == x0),
        ) {
            existing
        } else {
            let top = merge(self.top(f), self.top(x0));
            assert!(id < ABS as usize, "value ID overlaps abstraction tag");
            let start = self.args_start_u32();
            self.h.args.push(x0);
            self.h.slots.push(ValEntry {
                val: Val::App(f, start, 1),
                memo: Memo {
                    top,
                    ..Default::default()
                },
            });
            self.h.uf_parent.push(id as V);
            id as V
        };
        let cache = self.h.reg1_cache.get_or_insert_with(Heap::alloc_reg1_cache);
        cache[idx] = (key, v);
        v
    }

    /// Zero-slice specialized 2-argument `Val::App` registration with L2-resident direct-mapped cache.
    #[inline]
    pub(crate) fn reg2(&mut self, f: V, x0: V, x1: V) -> V {
        debug_assert!(f != 0 && x0 != 0 && x1 != 0);
        let h0 = (u64::from(f) | (u64::from(x0) << 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mixed = (h0 ^ u64::from(x1)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let idx = (mixed >> (64 - crate::heap::REG2_CACHE_BITS)) as usize;
        if let Some(cache) = self.h.reg2_cache.as_deref() {
            let s = &cache[idx];
            if s.f == f && s.x0 == x0 && s.x1 == x1 {
                return s.v;
            }
        }
        self.reg2_miss(f, x0, x1, (mixed >> 32) as u32, idx)
    }

    #[inline(never)]
    fn reg2_miss(&mut self, f: V, x0: V, x1: V, hash: u32, idx: usize) -> V {
        let slots = &self.h.slots;
        let args = &self.h.args;
        let id = slots.len();
        let v = if let Some(existing) = self.h.ids.register(id, hash, |j| {
            matches!(slots[j].val, Val::App(g, start, 2)
                if f == g && args[start as usize] == x0 && args[start as usize + 1] == x1)
        }) {
            existing
        } else {
            let top = merge(merge(self.top(f), self.top(x0)), self.top(x1));
            assert!(id < ABS as usize, "value ID overlaps abstraction tag");
            let start = self.args_start_u32();
            self.h.args.extend_from_slice(&[x0, x1]);
            self.h.slots.push(ValEntry {
                val: Val::App(f, start, 2),
                memo: Memo {
                    top,
                    ..Default::default()
                },
            });
            self.h.uf_parent.push(id as V);
            id as V
        };
        let cache = self.h.reg2_cache.get_or_insert_with(Heap::alloc_reg2_cache);
        cache[idx] = crate::heap::Reg2Slot { f, x0, x1, v };
        v
    }

    #[inline(never)]
    fn apps_extend(&mut self, f: V, g: V, f_start: u32, f_len: u32, xs: &[V]) -> V {
        let f_s = f_start as usize;
        let f_n = f_len as usize;
        let total = f_n + xs.len();
        if total <= 8 {
            let mut buf = [0u32; 8];
            buf[..f_n].copy_from_slice(&self.h.args[f_s..f_s + f_n]);
            buf[f_n..total].copy_from_slice(xs);
            return match total {
                2 => self.reg2(g, buf[0], buf[1]),
                3 => self.reg_fixed::<3>(g, &[buf[0], buf[1], buf[2]]),
                4 => self.reg_fixed::<4>(g, &[buf[0], buf[1], buf[2], buf[3]]),
                5 => self.reg_fixed::<5>(g, &[buf[0], buf[1], buf[2], buf[3], buf[4]]),
                6 => self.reg_fixed::<6>(g, &[buf[0], buf[1], buf[2], buf[3], buf[4], buf[5]]),
                7 => self
                    .reg_fixed::<7>(g, &[buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6]]),
                8 => self.reg_fixed::<8>(g, &buf),
                _ => unreachable!(),
            };
        }
        let f_args = &self.h.args[f_s..f_s + f_n];
        let hash = app_hash_two_slices(g, f_args, xs);
        let n = Self::arity_u32(total);
        let slots = &self.h.slots;
        let args = &self.h.args;
        let id = slots.len();
        if let Some(existing) = self.h.ids.register(id, hash, |j| {
            matches!(slots[j].val, Val::App(h_g, start, k)
                if g == h_g && n == k
                    && args[start as usize..start as usize + f_n] == args[f_s..f_s + f_n]
                    && args[start as usize + f_n..start as usize + total] == *xs)
        }) {
            return existing;
        }
        let mut top = self.top(f);
        for &x in xs {
            top = merge(top, self.top(x));
        }
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let start = self.args_start_u32();
        self.h.args.reserve(total);
        self.h.args.extend_from_within(f_s..f_s + f_n);
        self.h.args.extend_from_slice(xs);
        self.h.slots.push(ValEntry {
            val: Val::App(g, start, n),
            memo: Memo {
                top,
                ..Default::default()
            },
        });
        self.h.uf_parent.push(id as V);
        id as V
    }

    #[inline]
    pub(crate) fn apps(&mut self, f: V, xs: &[V]) -> V {
        if xs.is_empty() {
            return f;
        }
        if let Val::App(g, f_start, f_len) = self.node(f) {
            return self.apps_extend(f, g, f_start, f_len, xs);
        }
        self.apps_non_app(f, xs)
    }

    /// Register `f` applied to `xs` when caller statically knows `f` is not `Val::App(..)`
    /// (e.g. `TAG_CONST` application head, avoiding a `slots[f]` load).
    #[inline]
    pub(crate) fn apps_non_app(&mut self, f: V, xs: &[V]) -> V {
        debug_assert!(!matches!(self.node(f), Val::App(..)));
        match xs.len() {
            1 => self.reg1(f, xs[0]),
            2 => self.reg2(f, xs[0], xs[1]),
            3 => self.reg_fixed::<3>(f, xs.try_into().unwrap()),
            4 => self.reg_fixed::<4>(f, xs.try_into().unwrap()),
            5 => self.reg_fixed::<5>(f, xs.try_into().unwrap()),
            6 => self.reg_fixed::<6>(f, xs.try_into().unwrap()),
            7 => self.reg_fixed::<7>(f, xs.try_into().unwrap()),
            8 => self.reg_fixed::<8>(f, xs.try_into().unwrap()),
            _ => self.reg(f, xs),
        }
    }

    /// Register `f` applied to `xs` when caller statically knows `f` is not `Val::App(..)`
    /// and `xs.len() >= 5` (used by `eval_call_v`'s `5..=16` loop without inlining dead `1..=4` arms).
    #[inline]
    pub(crate) fn apps_non_app_5plus(&mut self, f: V, xs: &[V]) -> V {
        debug_assert!(!matches!(self.node(f), Val::App(..)));
        debug_assert!(xs.len() >= 5);
        match xs.len() {
            5 => self.reg_fixed::<5>(f, xs.try_into().unwrap()),
            6 => self.reg_fixed::<6>(f, xs.try_into().unwrap()),
            7 => self.reg_fixed::<7>(f, xs.try_into().unwrap()),
            8 => self.reg_fixed::<8>(f, xs.try_into().unwrap()),
            _ => self.reg(f, xs),
        }
    }

    /// Outlined `arity >= 5` non-Const head registration so `eval_call_v` does not inline a
    /// duplicate copy of `reg_fixed::<5..=8>` for rare non-`Const` heads.
    #[inline(never)]
    pub(crate) fn apps_5plus_general(&mut self, f: V, xs: &[V]) -> V {
        if let Val::App(g, f_start, f_len) = self.node(f) {
            return self.apps_extend(f, g, f_start, f_len, xs);
        }
        self.apps_non_app_5plus(f, xs)
    }

    #[inline(always)]
    pub(crate) fn fixed<const N: usize>(&mut self, f: V, xs: &[V; N]) -> V {
        if let Val::App(g, f_start, f_len) = self.node(f) {
            return self.apps_extend(f, g, f_start, f_len, xs);
        }
        self.reg_fixed(f, xs)
    }

    /// Compile-time fixed-arity `Val::App` registration avoiding `bcmp` PLT calls on 3..=8-arg apps,
    /// fronted by L2/L3 direct-mapped caches (`reg36_cache` for arities `3..=6`, `reg78_cache` for
    /// arities `7..=8`).
    #[inline]
    pub(crate) fn reg_fixed<const N: usize>(&mut self, f: V, xs: &[V; N]) -> V {
        debug_assert!(N >= 1 && f != 0 && xs.iter().all(|&x| x != 0));
        let mut h = app_hash_init(f, xs[0]);
        let mut i = 1;
        while i + 1 < N {
            h = app_hash_pair(h, xs[i], xs[i + 1]);
            i += 2;
        }
        if i < N {
            h = app_hash_step(h, xs[i]);
        }
        let hash = app_hash_finish(h);
        if (3..=6).contains(&N) {
            let idx = (hash >> (32 - crate::heap::REG36_CACHE_BITS)) as usize;
            if let Some(cache) = self.h.reg36_cache.as_deref() {
                let s = &cache[idx];
                if s.f == f && s.xs[..N] == *xs && (N >= 6 || s.xs[N] == 0) {
                    return s.v;
                }
            }
            return self.reg_fixed36_miss::<N>(f, xs, hash, idx);
        }
        if (7..=8).contains(&N) {
            let idx = (hash >> self.h.reg78_cache.shift()) as usize;
            if let Some(s) = self.h.reg78_cache.get(idx) {
                if s.f == f && s.xs[..N] == *xs && (N >= 8 || s.xs[7] == 0) {
                    return s.v;
                }
            }
            return self.reg_fixed78_miss::<N>(f, xs, hash, idx);
        }
        self.reg_fixed_uncached::<N>(f, xs, hash)
    }

    #[inline(never)]
    fn reg_fixed36_miss<const N: usize>(&mut self, f: V, xs: &[V; N], hash: u32, idx: usize) -> V {
        let v = self.reg_fixed_uncached::<N>(f, xs, hash);
        let mut slot = crate::heap::Reg36Slot { f, xs: [0; 6], v };
        slot.xs[..N].copy_from_slice(xs);
        let cache = self
            .h
            .reg36_cache
            .get_or_insert_with(Heap::alloc_reg36_cache);
        cache[idx] = slot;
        v
    }

    #[cold]
    #[inline(never)]
    fn reg_fixed78_miss<const N: usize>(&mut self, f: V, xs: &[V; N], hash: u32, idx: usize) -> V {
        let v = self.reg_fixed_uncached::<N>(f, xs, hash);
        let mut slot = crate::heap::Reg78Slot { f, v, xs: [0; 8] };
        slot.xs[..N].copy_from_slice(xs);
        self.h.reg78_cache.put(idx, slot);
        v
    }

    #[inline(always)]
    fn reg_fixed_uncached<const N: usize>(&mut self, f: V, xs: &[V; N], hash: u32) -> V {
        let n = N as u32;
        let slots = &self.h.slots;
        let args = &self.h.args;
        let id = slots.len();
        if let Some(existing) = self.h.ids.register(id, hash, |j| {
            matches!(slots[j].val, Val::App(g, start, k)
                if f == g && n == k && args[start as usize..start as usize + N] == *xs)
        }) {
            return existing;
        }
        let mut top = self.top(f);
        for &x in xs {
            top = merge(top, self.top(x));
        }
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let start = self.args_start_u32();
        self.h.args.extend_from_slice(xs);
        self.h.slots.push(ValEntry {
            val: Val::App(f, start, n),
            memo: Memo {
                top,
                ..Default::default()
            },
        });
        self.h.uf_parent.push(id as V);
        id as V
    }

    #[inline]
    pub(crate) fn reg(&mut self, f: V, xs: &[V]) -> V {
        if xs.is_empty() {
            return f;
        }
        let hash = app_hash_slice(f, xs);
        let n = Self::arity_u32(xs.len());
        let slots = &self.h.slots;
        let args = &self.h.args;
        let id = slots.len();
        if let Some(existing) = self.h.ids.register(id, hash, |j| {
            matches!(slots[j].val, Val::App(g, start, k)
                if f == g && n == k && args[start as usize..start as usize + k as usize] == *xs)
        }) {
            return existing;
        }
        let mut top = self.top(f);
        for &x in xs {
            top = merge(top, self.top(x));
        }
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let start = self.args_start_u32();
        self.h.args.extend_from_slice(xs);
        self.h.slots.push(ValEntry {
            val: Val::App(f, start, n),
            memo: Memo {
                top,
                ..Default::default()
            },
        });
        self.h.uf_parent.push(id as V);
        id as V
    }

    /// Zero-copy `Val::App` registration when arguments already live at
    /// `self.h.args[span_start..span_start+span_len]`, aliasing the immutable slice directly
    /// instead of duplicating it at the tail of `self.h.args`.
    #[inline]
    pub(crate) fn reg_from_span(&mut self, f: V, span_start: usize, span_len: usize) -> V {
        if span_len == 0 {
            return f;
        }
        let sp = &self.h.args[span_start..span_start + span_len];
        let hash = app_hash_slice(f, sp);
        let n = Self::arity_u32(span_len);
        let slots = &self.h.slots;
        let args = &self.h.args;
        let id = slots.len();
        if let Some(existing) = self.h.ids.register(id, hash, |j| {
            matches!(slots[j].val, Val::App(g, start, k)
                if f == g && n == k
                    && args[start as usize..start as usize + k as usize] == args[span_start..span_start + span_len])
        }) {
            return existing;
        }
        let mut top = self.top(f);
        for &x in &self.h.args[span_start..span_start + span_len] {
            top = merge(top, self.top(x));
        }
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let start = u32::try_from(span_start).unwrap_or_else(|_| Self::args_offset_overflow());
        self.h.slots.push(ValEntry {
            val: Val::App(f, start, n),
            memo: Memo {
                top,
                ..Default::default()
            },
        });
        self.h.uf_parent.push(id as V);
        id as V
    }

    /// Zero-copy 1-arg `Val::App` registration aliasing `self.h.args[span_start]`, fronted by `reg1_cache`.
    #[inline]
    fn reg_from_span_1(&mut self, f: V, span_start: usize) -> V {
        let x0 = self.h.args[span_start];
        debug_assert!(f != 0 && x0 != 0);
        let key = u64::from(f) | (u64::from(x0) << 32);
        let mixed = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let idx = (mixed >> (64 - crate::heap::REG1_CACHE_BITS)) as usize;
        if let Some(cache) = self.h.reg1_cache.as_deref() {
            let (ck, cv) = cache[idx];
            if ck == key {
                return cv;
            }
        }
        self.reg_from_span_1_miss(f, span_start, x0, key, (mixed >> 32) as u32, idx)
    }

    #[inline(never)]
    fn reg_from_span_1_miss(
        &mut self,
        f: V,
        span_start: usize,
        x0: V,
        key: u64,
        hash: u32,
        idx: usize,
    ) -> V {
        let slots = &self.h.slots;
        let args = &self.h.args;
        let id = slots.len();
        let v = if let Some(existing) = self.h.ids.register(
            id,
            hash,
            |j| matches!(slots[j].val, Val::App(g, start, 1) if f == g && args[start as usize] == x0),
        ) {
            existing
        } else {
            let top = merge(self.top(f), self.top(x0));
            assert!(id < ABS as usize, "value ID overlaps abstraction tag");
            let start = u32::try_from(span_start).unwrap_or_else(|_| Self::args_offset_overflow());
            self.h.slots.push(ValEntry {
                val: Val::App(f, start, 1),
                memo: Memo {
                    top,
                    ..Default::default()
                },
            });
            self.h.uf_parent.push(id as V);
            id as V
        };
        let cache = self.h.reg1_cache.get_or_insert_with(Heap::alloc_reg1_cache);
        cache[idx] = (key, v);
        v
    }

    /// Zero-copy 2-arg `Val::App` registration aliasing `self.h.args[span_start..+2]`, fronted by `reg2_cache`.
    #[inline]
    fn reg_from_span_2(&mut self, f: V, span_start: usize) -> V {
        let x0 = self.h.args[span_start];
        let x1 = self.h.args[span_start + 1];
        debug_assert!(f != 0 && x0 != 0 && x1 != 0);
        let h0 = (u64::from(f) | (u64::from(x0) << 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mixed = (h0 ^ u64::from(x1)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let idx = (mixed >> (64 - crate::heap::REG2_CACHE_BITS)) as usize;
        if let Some(cache) = self.h.reg2_cache.as_deref() {
            let s = &cache[idx];
            if s.f == f && s.x0 == x0 && s.x1 == x1 {
                return s.v;
            }
        }
        self.reg_from_span_2_miss(f, span_start, x0, x1, (mixed >> 32) as u32, idx)
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn reg_from_span_2_miss(
        &mut self,
        f: V,
        span_start: usize,
        x0: V,
        x1: V,
        hash: u32,
        idx: usize,
    ) -> V {
        let slots = &self.h.slots;
        let args = &self.h.args;
        let id = slots.len();
        let v = if let Some(existing) = self.h.ids.register(id, hash, |j| {
            matches!(slots[j].val, Val::App(g, start, 2)
                if f == g && args[start as usize] == x0 && args[start as usize + 1] == x1)
        }) {
            existing
        } else {
            let top = merge(merge(self.top(f), self.top(x0)), self.top(x1));
            assert!(id < ABS as usize, "value ID overlaps abstraction tag");
            let start = u32::try_from(span_start).unwrap_or_else(|_| Self::args_offset_overflow());
            self.h.slots.push(ValEntry {
                val: Val::App(f, start, 2),
                memo: Memo {
                    top,
                    ..Default::default()
                },
            });
            self.h.uf_parent.push(id as V);
            id as V
        };
        let cache = self.h.reg2_cache.get_or_insert_with(Heap::alloc_reg2_cache);
        cache[idx] = crate::heap::Reg2Slot { f, x0, x1, v };
        v
    }

    /// Zero-copy fixed-arity `3..=6` `Val::App` registration aliasing `self.h.args[span_start..+N]`,
    /// fronted by `reg36_cache`.
    #[inline]
    fn reg_from_span_fixed<const N: usize>(&mut self, f: V, span_start: usize) -> V {
        debug_assert!((3..=6).contains(&N));
        let xs: [V; N] = self.h.args[span_start..span_start + N].try_into().unwrap();
        let mut h = app_hash_init(f, xs[0]);
        let mut i = 1;
        while i + 1 < N {
            h = app_hash_pair(h, xs[i], xs[i + 1]);
            i += 2;
        }
        if i < N {
            h = app_hash_step(h, xs[i]);
        }
        let hash = app_hash_finish(h);
        let idx = (hash >> (32 - crate::heap::REG36_CACHE_BITS)) as usize;
        if let Some(cache) = self.h.reg36_cache.as_deref() {
            let s = &cache[idx];
            if s.f == f && s.xs[..N] == xs && (N >= 6 || s.xs[N] == 0) {
                return s.v;
            }
        }
        self.reg_from_span_fixed36_miss::<N>(f, span_start, &xs, hash, idx)
    }

    #[inline(never)]
    fn reg_from_span_fixed36_miss<const N: usize>(
        &mut self,
        f: V,
        span_start: usize,
        xs: &[V; N],
        hash: u32,
        idx: usize,
    ) -> V {
        let n = N as u32;
        let slots = &self.h.slots;
        let args = &self.h.args;
        let id = slots.len();
        let v = if let Some(existing) = self.h.ids.register(id, hash, |j| {
            matches!(slots[j].val, Val::App(g, start, k)
                if f == g && n == k && args[start as usize..start as usize + N] == *xs)
        }) {
            existing
        } else {
            let mut top = self.top(f);
            for &x in xs {
                top = merge(top, self.top(x));
            }
            assert!(id < ABS as usize, "value ID overlaps abstraction tag");
            let start = u32::try_from(span_start).unwrap_or_else(|_| Self::args_offset_overflow());
            self.h.slots.push(ValEntry {
                val: Val::App(f, start, n),
                memo: Memo {
                    top,
                    ..Default::default()
                },
            });
            self.h.uf_parent.push(id as V);
            id as V
        };
        let mut slot = crate::heap::Reg36Slot { f, xs: [0; 6], v };
        slot.xs[..N].copy_from_slice(xs);
        let cache = self
            .h
            .reg36_cache
            .get_or_insert_with(Heap::alloc_reg36_cache);
        cache[idx] = slot;
        v
    }

    /// Zero-copy fixed-arity `7..=8` `Val::App` registration aliasing `self.h.args[span_start..+N]`,
    /// fronted by `reg78_cache`. Outlined so `apps_from_span` callers stay compact.
    #[inline(never)]
    fn reg_from_span_fixed78<const N: usize>(&mut self, f: V, span_start: usize) -> V {
        debug_assert!((7..=8).contains(&N));
        let xs: [V; N] = self.h.args[span_start..span_start + N].try_into().unwrap();
        let mut h = app_hash_init(f, xs[0]);
        let mut i = 1;
        while i + 1 < N {
            h = app_hash_pair(h, xs[i], xs[i + 1]);
            i += 2;
        }
        if i < N {
            h = app_hash_step(h, xs[i]);
        }
        let hash = app_hash_finish(h);
        let idx = (hash >> self.h.reg78_cache.shift()) as usize;
        if let Some(s) = self.h.reg78_cache.get(idx) {
            if s.f == f && s.xs[..N] == xs && (N >= 8 || s.xs[7] == 0) {
                return s.v;
            }
        }
        self.reg_from_span_fixed78_miss::<N>(f, span_start, &xs, hash, idx)
    }

    #[cold]
    #[inline(never)]
    fn reg_from_span_fixed78_miss<const N: usize>(
        &mut self,
        f: V,
        span_start: usize,
        xs: &[V; N],
        hash: u32,
        idx: usize,
    ) -> V {
        let n = N as u32;
        let slots = &self.h.slots;
        let args = &self.h.args;
        let id = slots.len();
        let v = if let Some(existing) = self.h.ids.register(id, hash, |j| {
            matches!(slots[j].val, Val::App(g, start, k)
                if f == g && n == k && args[start as usize..start as usize + N] == *xs)
        }) {
            existing
        } else {
            let mut top = self.top(f);
            for &x in xs {
                top = merge(top, self.top(x));
            }
            assert!(id < ABS as usize, "value ID overlaps abstraction tag");
            let start = u32::try_from(span_start).unwrap_or_else(|_| Self::args_offset_overflow());
            self.h.slots.push(ValEntry {
                val: Val::App(f, start, n),
                memo: Memo {
                    top,
                    ..Default::default()
                },
            });
            self.h.uf_parent.push(id as V);
            id as V
        };
        let mut slot = crate::heap::Reg78Slot { f, v, xs: [0; 8] };
        slot.xs[..N].copy_from_slice(xs);
        self.h.reg78_cache.put(idx, slot);
        v
    }
    #[inline]
    #[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
    pub(crate) fn reg_from_span_plus_one(
        &mut self,
        f: V,
        span_start: usize,
        span_len: usize,
        extra: V,
    ) -> V {
        let sp = &self.h.args[span_start..span_start + span_len];
        let hash = if sp.is_empty() {
            hash2(f, extra)
        } else {
            app_hash_two_slices(f, sp, &[extra])
        };
        let total = span_len + 1;
        let n = Self::arity_u32(total);
        let slots = &self.h.slots;
        let args = &self.h.args;
        let id = slots.len();
        if let Some(existing) = self.h.ids.register(id, hash, |j| {
            matches!(slots[j].val, Val::App(g, start, k)
                if f == g && n == k
                    && args[start as usize..start as usize + span_len] == args[span_start..span_start + span_len]
                    && args[start as usize + span_len] == extra)
        }) {
            return existing;
        }
        let mut top = merge(self.top(f), self.top(extra));
        for &x in &self.h.args[span_start..span_start + span_len] {
            top = merge(top, self.top(x));
        }
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let start = self.args_start_u32();
        self.h.args.reserve(total);
        self.h
            .args
            .extend_from_within(span_start..span_start + span_len);
        self.h.args.push(extra);
        self.h.slots.push(ValEntry {
            val: Val::App(f, start, n),
            memo: Memo {
                top,
                ..Default::default()
            },
        });
        self.h.uf_parent.push(id as V);
        id as V
    }

    #[inline(never)]
    fn apps_from_span_extend(
        &mut self,
        f: V,
        g: V,
        f_start: u32,
        f_len: u32,
        span_start: usize,
        span_len: usize,
    ) -> V {
        let f_s = f_start as usize;
        let f_n = f_len as usize;
        let total = f_n + span_len;
        if total <= 8 {
            let mut buf = [0u32; 8];
            buf[..f_n].copy_from_slice(&self.h.args[f_s..f_s + f_n]);
            buf[f_n..total].copy_from_slice(&self.h.args[span_start..span_start + span_len]);
            return match total {
                2 => self.reg2(g, buf[0], buf[1]),
                3 => self.reg_fixed::<3>(g, &[buf[0], buf[1], buf[2]]),
                4 => self.reg_fixed::<4>(g, &[buf[0], buf[1], buf[2], buf[3]]),
                5 => self.reg_fixed::<5>(g, &[buf[0], buf[1], buf[2], buf[3], buf[4]]),
                6 => self.reg_fixed::<6>(g, &[buf[0], buf[1], buf[2], buf[3], buf[4], buf[5]]),
                7 => self
                    .reg_fixed::<7>(g, &[buf[0], buf[1], buf[2], buf[3], buf[4], buf[5], buf[6]]),
                8 => self.reg_fixed::<8>(g, &buf),
                _ => unreachable!(),
            };
        }
        let f_args = &self.h.args[f_s..f_s + f_n];
        let s_args = &self.h.args[span_start..span_start + span_len];
        let hash = app_hash_two_slices(g, f_args, s_args);
        let n = Self::arity_u32(total);
        let slots = &self.h.slots;
        let args = &self.h.args;
        let id = slots.len();
        if let Some(existing) = self.h.ids.register(id, hash, |j| {
            matches!(slots[j].val, Val::App(h_g, start, k)
                if g == h_g && n == k
                    && args[start as usize..start as usize + f_n] == args[f_s..f_s + f_n]
                    && args[start as usize + f_n..start as usize + total] == args[span_start..span_start + span_len])
        }) {
            return existing;
        }
        let mut top = self.top(f);
        for &x in &self.h.args[span_start..span_start + span_len] {
            top = merge(top, self.top(x));
        }
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let start = self.args_start_u32();
        self.h.args.reserve(total);
        self.h.args.extend_from_within(f_s..f_s + f_n);
        self.h
            .args
            .extend_from_within(span_start..span_start + span_len);
        self.h.slots.push(ValEntry {
            val: Val::App(g, start, n),
            memo: Memo {
                top,
                ..Default::default()
            },
        });
        self.h.uf_parent.push(id as V);
        id as V
    }

    /// Zero-copy `apps` appending `self.h.args[span_start..span_start+span_len]` to `f`
    /// without allocating a temporary `SmallArgs` / `Vec` when `len > 8`.
    #[inline]
    pub(crate) fn apps_from_span(&mut self, f: V, span_start: usize, span_len: usize) -> V {
        if span_len == 0 {
            return f;
        }
        if let Val::App(g, f_start, f_len) = self.node(f) {
            return self.apps_from_span_extend(f, g, f_start, f_len, span_start, span_len);
        }
        match span_len {
            1 => self.reg_from_span_1(f, span_start),
            2 => self.reg_from_span_2(f, span_start),
            3 => self.reg_from_span_fixed::<3>(f, span_start),
            4 => self.reg_from_span_fixed::<4>(f, span_start),
            5 => self.reg_from_span_fixed::<5>(f, span_start),
            6 => self.reg_from_span_fixed::<6>(f, span_start),
            7 => self.reg_from_span_fixed78::<7>(f, span_start),
            8 => self.reg_from_span_fixed78::<8>(f, span_start),
            _ => self.reg_from_span(f, span_start, span_len),
        }
    }

    #[inline(always)]
    pub(crate) fn arg_span(&self, v: V) -> (usize, usize) {
        if let Val::App(_, start, n) = self.node(v) {
            (start as usize, n as usize)
        } else {
            (0, 0)
        }
    }

    #[inline(always)]
    pub(crate) fn arg_at(&self, v: V, idx: usize) -> Option<V> {
        let (start, len) = self.arg_span(v);
        (idx < len).then(|| self.h.args[start + idx])
    }

    #[inline(always)]
    pub(crate) fn head(&self, v: V) -> V {
        if let Val::App(f, ..) = self.node(v) {
            f
        } else {
            v
        }
    }

    #[inline(always)]
    pub(crate) fn slice(&self, v: V) -> &[V] {
        if let Val::App(_, start, n) = self.node(v) {
            &self.h.args[start as usize..][..n as usize]
        } else {
            &[]
        }
    }

    #[inline(always)]
    pub(crate) fn args(&self, v: V) -> SmallArgs {
        SmallArgs::from_slice(self.slice(v))
    }

    /// Allocate an unconditionally unique local variable (tests only; production code MUST use [`Self::try_local`]).
    #[cfg(test)]
    #[inline]
    pub(crate) fn local(&mut self, ty: V) -> V {
        let next = self
            .h
            .unique
            .checked_add(1)
            .expect("unique local counter overflow");
        assert!(next < ABS, "unique local counter exceeded 31-bit tag space");
        self.h.unique = next;
        self.v_local(ABS | next, ty)
    }

    /// Fallible unique local allocation returning `Declined` instead of panicking on 31-bit exhaustion.
    #[inline]
    pub(crate) fn try_local(&mut self, ty: V) -> R<V> {
        let Some(next) = self.h.unique.checked_add(1) else {
            return Err(V2Error::declined("unique local counter limit"));
        };
        if next >= ABS {
            return Err(V2Error::declined("unique local counter limit"));
        }
        self.h.unique = next;
        Ok(self.v_local(ABS | next, ty))
    }

    /// Allocate a deterministic reusable eigen-variable avoiding all slots in `top` and `domain`.
    #[inline(always)]
    pub(crate) fn eigen(&mut self, domain: V, top: u32) -> V {
        let used = merge(top, self.top(domain));
        let id = locals::fresh(used, domain);
        let key = (u64::from(id) << 32) | u64::from(domain);
        let idx = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - crate::heap::EIGEN_CACHE_BITS))
            as usize;
        if let Some(cache) = self.h.eigen_cache.as_deref() {
            let (ck, cv) = cache[idx];
            if ck == key {
                return cv;
            }
        }
        self.eigen_miss(id, domain, key, idx)
    }

    #[inline(never)]
    fn eigen_miss(&mut self, id: u32, domain: V, key: u64, idx: usize) -> V {
        let v = self.v_local(id, domain);
        let cache = self
            .h
            .eigen_cache
            .get_or_insert_with(Heap::alloc_eigen_cache);
        cache[idx] = (key, v);
        v
    }

    #[inline]
    pub(crate) fn abstract_pi(&mut self, x: V, body: V) -> V {
        let Val::Local(_, ty) = self.node(x) else {
            unreachable!("abstract_pi requires Local")
        };
        self.v_pi(ty, Scope(ABS | x, body))
    }

    #[inline]
    pub(crate) fn abstract_lam(&mut self, x: V, body: V) -> V {
        let Val::Local(_, ty) = self.node(x) else {
            unreachable!("abstract_lam requires Local")
        };
        self.v_lam(ty, Scope(ABS | x, body))
    }

    pub(crate) fn pis(&mut self, xs: &[V], mut body: V) -> V {
        for &x in xs.iter().rev() {
            body = self.abstract_pi(x, body);
        }
        body
    }

    pub(crate) fn lams(&mut self, xs: &[V], mut body: V) -> V {
        for &x in xs.iter().rev() {
            body = self.abstract_lam(x, body);
        }
        body
    }

    #[inline(always)]
    pub(crate) fn binding(&mut self, b: Binding) -> Env {
        let id = self.h.env.len();
        assert!(
            id < ABS as usize,
            "environment ID overlaps ValueCache key bits"
        );
        self.h.env.push(b);
        id as Env
    }

    #[inline]
    pub(crate) fn check_env_room(&self, extra: usize) -> R<()> {
        let projected = self.h.env.len().saturating_add(extra);
        #[cfg(test)]
        if let Some(cap) = self.heap_cap_override {
            if projected >= cap {
                return Err(V2Error::declined("checker heap capacity limit"));
            }
        }
        if projected >= MAX_HEAP_ENVS {
            return Err(V2Error::declined("checker heap capacity limit"));
        }
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn root(&mut self, params: List, us: List) -> Env {
        if params == 0 && us == 0 {
            return 0;
        }
        self.root_nonempty(params, us)
    }

    #[inline(never)]
    fn root_nonempty(&mut self, params: List, us: List) -> Env {
        let key = (u64::from(params) << 32) | u64::from(us);
        let idx = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - crate::heap::ROOT_CACHE_BITS))
            as usize;
        if let Some(cache) = self.h.root_cache.as_deref() {
            let (ck, ce) = cache[idx];
            if ck == key {
                return ce;
            }
        }
        self.root_miss(params, us, key, idx)
    }

    #[inline(never)]
    fn root_miss(&mut self, params: List, us: List, key: u64, idx: usize) -> Env {
        let sub = self.h.levels.bind(params, us);
        let ridx = sub as usize;
        let env = if ridx >= self.h.roots.len() || self.h.roots[ridx] == 0 {
            let id = self.h.env.len() as Env;
            let env = self.binding(Binding {
                slots: [0; 8],
                out: [id; 4],
                out8: id,
                pad: 0,
                sub,
                top: 0,
            });
            if ridx >= self.h.roots.len() {
                self.h.roots.resize(ridx + 1, 0);
            }
            self.h.roots[ridx] = env;
            env
        } else {
            self.h.roots[ridx]
        };
        let cache = self.h.root_cache.get_or_insert_with(Heap::alloc_root_cache);
        cache[idx] = (key, env);
        env
    }

    pub(crate) fn fresh(&mut self, d: DeclEntry) -> (List, Env) {
        let args = self.h.levels.fresh(self.p, d.params);
        (args, self.root(d.params, args))
    }

    #[inline]
    pub(crate) fn push(&mut self, env: Env, x: V) -> Env {
        if x == 1 {
            let v = self.h.env[env as usize].pad;
            if v != 0 {
                return v;
            }
            return self.push_pad_miss(env);
        }
        let key = u64::from(x) | (u64::from(env) << 32);
        let mixed = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let pidx = (mixed >> (64 - crate::heap::PUSH_CACHE_BITS)) as usize;
        if let Some(cache) = self.h.push_cache.as_deref() {
            let (ck, cid) = cache[pidx];
            if ck == key {
                return cid;
            }
        }
        self.push_miss(env, x, key, (mixed >> 32) as u32, pidx)
    }

    #[inline(never)]
    pub(crate) fn push_pad_miss(&mut self, env: Env) -> Env {
        let next_id = self.h.env.len() as Env;
        let parent = &self.h.env[env as usize];
        let out8 = self.h.env[parent.out[2] as usize].out[3];
        let b = Binding {
            slots: [
                1,
                parent.slots[0],
                parent.slots[1],
                parent.slots[2],
                parent.slots[3],
                parent.slots[4],
                parent.slots[5],
                parent.slots[6],
            ],
            out: [env, parent.out[0], parent.out[1], parent.out[2]],
            out8,
            pad: 0,
            sub: parent.sub,
            top: parent.top,
        };
        self.h.env[env as usize].pad = next_id;
        self.binding(b)
    }

    #[inline(never)]
    fn push_miss(&mut self, env: Env, x: V, key: u64, hash: u32, pidx: usize) -> Env {
        let nodes = &self.h.env;
        let res = if let Some(id) = self.h.eids.register(nodes.len(), hash, |i| {
            nodes[i].out[0] == env && nodes[i].slots[0] == x
        }) {
            id
        } else {
            let parent = &self.h.env[env as usize];
            let out8 = self.h.env[parent.out[2] as usize].out[3];
            let b = Binding {
                slots: [
                    x,
                    parent.slots[0],
                    parent.slots[1],
                    parent.slots[2],
                    parent.slots[3],
                    parent.slots[4],
                    parent.slots[5],
                    parent.slots[6],
                ],
                out: [env, parent.out[0], parent.out[1], parent.out[2]],
                out8,
                pad: 0,
                sub: parent.sub,
                top: merge(parent.top, self.top(x)),
            };
            self.binding(b)
        };
        let cache = self.h.push_cache.get_or_insert_with(Heap::alloc_push_cache);
        cache[pidx] = (key, res);
        res
    }

    #[inline(always)]
    pub(crate) fn extend_with_uses(&mut self, env: Env, x: V, body_uses: u32) -> Env {
        if (body_uses & 1) != 0 {
            self.push(env, x)
        } else if (body_uses & BVAR_MASK) == 0 {
            if env == 0 {
                0
            } else {
                self.h.roots[self.h.env[env as usize].sub as usize]
            }
        } else {
            self.push(env, 1)
        }
    }

    #[inline(always)]
    pub(crate) fn extend(&mut self, env: Env, x: V, body: E) -> Env {
        self.extend_with_uses(env, x, self.p.uses(body))
    }

    #[inline(always)]
    pub(crate) fn inst_v(&mut self, s: Scope, arg: V) -> V {
        if (s.0 & ABS) != 0 {
            let r = self.replace(s.1, s.0 & !ABS, arg);
            return self.try_v(r);
        }
        let slot = self.p.node(s.0);
        let node = slot.expr();
        let uses = slot.uses;
        let env = self.extend_with_uses(s.1, arg, uses);
        if node.tag() == TAG_BVAR {
            return self.slot_v(env, node.b());
        }
        self.eval_loaded_non_bvar_v(s.0, node, uses, env)
    }

    #[inline(always)]
    pub(crate) fn inst(&mut self, s: Scope, arg: V) -> R<V> {
        let v = self.inst_v(s, arg);
        self.ok_v(v)
    }

    #[inline(always)]
    pub(crate) fn check_heap_capacity(&self) -> R<()> {
        if (self.steps & 0x3fff) == 0 {
            return self.check_heap_capacity_slow();
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn check_heap_capacity_slow(&self) -> R<()> {
        if self.is_cancelled() {
            return Err(V2Error::CANCELLED);
        }
        #[cfg(test)]
        if let Some(cap) = self.heap_cap_override {
            if self.h.slots.len() >= cap || self.h.args.len() >= cap || self.h.env.len() >= cap {
                return Err(V2Error::declined("checker heap capacity limit"));
            }
        }
        if self.h.slots.len() >= self.heap_cap
            || self.h.args.len() >= self.heap_cap
            || self.h.env.len() >= self.heap_cap
        {
            return Err(V2Error::BudgetExhausted);
        }
        if self.h.slots.len() >= MAX_HEAP_VALS
            || self.h.args.len() >= MAX_HEAP_ARGS
            || self.h.env.len() >= MAX_HEAP_ENVS
        {
            return Err(V2Error::declined("checker heap capacity limit"));
        }
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn start(&mut self) -> R<()> {
        self.steps += 1;
        if self.steps >= self.budget {
            return Err(V2Error::BudgetExhausted);
        }
        self.check_heap_capacity()?;
        if self.depth >= MAX_NATIVE_OS_DEPTH {
            return Err(self.semantic_depth_exceeded());
        }
        self.depth += 1;
        Ok(())
    }

    /// Account for one native OS-stack frame AND one logical step (for recursive `eval`/`replace`/`infer`).
    #[inline]
    pub(crate) fn with_native_frame<T>(&mut self, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        self.start()?;
        let res = f(self);
        self.depth -= 1;
        res
    }

    /// Account for one native OS-stack frame WITHOUT inflating `self.steps`, so speculative
    /// step budgets remain calibrated while mutual recursion stays bounded by `MAX_NATIVE_OS_DEPTH`.
    #[inline(always)]
    pub(crate) fn with_depth_guard<T>(&mut self, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        if self.depth >= MAX_NATIVE_OS_DEPTH {
            return Err(self.semantic_depth_exceeded());
        }
        self.depth += 1;
        let res = f(self);
        self.depth -= 1;
        res
    }

    /// Error returned when an iterative driver reaches `MAX_SEMANTIC_DEPTH`.
    /// Under a speculative trial (`self.in_speculate`), cleanly aborts speculation
    /// via `BudgetExhausted` instead of declining the enclosing declaration.
    #[cold]
    #[inline(never)]
    pub(crate) fn semantic_depth_exceeded(&self) -> V2Error {
        if self.in_speculate {
            V2Error::BudgetExhausted
        } else {
            V2Error::declined("checker recursion depth limit")
        }
    }

    /// Charge one step against `self.budget` and periodically enforce heap capacity.
    #[inline(always)]
    pub(crate) fn tick_step(&mut self) -> R<()> {
        self.steps += 1;
        if self.steps >= self.budget {
            return Err(V2Error::BudgetExhausted);
        }
        self.check_heap_capacity()
    }

    /// Whether enough step budget remains to cover `compute.rs`'s isolated,
    /// uncharged `Machine` fuel cap (`2_000_000_000` in `Machine::new`).
    #[inline(always)]
    pub(crate) fn has_compute_budget(&self) -> bool {
        self.budget.saturating_sub(self.steps) >= 2_000_000_000
    }

    #[cold]
    #[inline(never)]
    fn unknown_const_err(&self, n: Name) -> V2Error {
        V2Error::invalid(
            "UNKNOWN_CONST",
            format!("unknown constant {}", self.p.display_name(n)),
        )
    }

    #[cold]
    #[inline(never)]
    fn decl_special(&self, n: Name, ix: u32) -> R<&'a DeclEntry> {
        if ix == u32::MAX || ix == SKIPPED_UNSAFE || ix == SKIPPED_PARTIAL || !self.allow_partials {
            return Err(self.unknown_const_err(n));
        }
        Ok(&self.p.compiler_partials[(ix & !PARTIAL_BIT) as usize])
    }

    #[inline(always)]
    pub(crate) fn decl(&self, n: Name) -> R<&'a DeclEntry> {
        let Some(&ix) = self.p.by_name.get(n as usize) else {
            return Err(self.unknown_const_err(n));
        };
        if ix >= PARTIAL_BIT {
            return self.decl_special(n, ix);
        }
        if ix >= self.limit {
            return Err(V2Error::invalid(
                "UNKNOWN_CONST",
                format!("unknown constant {}", self.p.display_name(n)),
            ));
        }
        Ok(&self.p.decls[ix as usize])
    }

    #[inline(always)]
    pub(crate) fn outer(&self, mut env: Env, mut n: u32) -> Env {
        if n <= 4 {
            return if n == 0 {
                env
            } else {
                self.h.env[env as usize].out[(n - 1) as usize]
            };
        }
        while n >= 8 {
            env = self.h.env[env as usize].out8;
            n -= 8;
        }
        if n > 4 {
            env = self.h.env[env as usize].out[3];
            n -= 4;
        }
        if n > 0 {
            env = self.h.env[env as usize].out[(n - 1) as usize];
        }
        env
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn fail_v(&mut self, err: V2Error) -> V {
        if self.last_err.is_none() {
            self.last_err = Some(err);
        }
        0
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn take_err(&mut self) -> V2Error {
        self.last_err.take().unwrap_or_else(|| {
            V2Error::invalid("INTERNAL", "missing error payload on fault sentinel")
        })
    }

    #[inline(always)]
    pub(crate) fn ok_v(&mut self, v: V) -> R<V> {
        if v != 0 {
            Ok(v)
        } else {
            Err(self.take_err())
        }
    }

    #[inline(always)]
    pub(crate) fn try_v(&mut self, r: R<V>) -> V {
        match r {
            Ok(v) => v,
            Err(err) => self.fail_v(err),
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn fail_bool(&mut self, err: V2Error) -> bool {
        if self.last_err.is_none() {
            self.last_err = Some(err);
        }
        false
    }

    #[inline(always)]
    pub(crate) fn ok_unit(&mut self, ok: bool) -> R<()> {
        if ok {
            Ok(())
        } else {
            Err(self.take_err())
        }
    }

    #[inline(always)]
    pub(crate) fn try_ok(&mut self, r: R<()>) -> bool {
        match r {
            Ok(()) => true,
            Err(err) => self.fail_bool(err),
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn fail_opt<T>(&mut self, err: V2Error) -> Option<T> {
        if self.last_err.is_none() {
            self.last_err = Some(err);
        }
        None
    }

    #[inline(always)]
    pub(crate) fn ok_opt<T>(&mut self, v: Option<T>) -> R<T> {
        match v {
            Some(x) => Ok(x),
            None => Err(self.take_err()),
        }
    }

    #[inline(always)]
    pub(crate) fn try_opt<T>(&mut self, r: R<T>) -> Option<T> {
        match r {
            Ok(x) => Some(x),
            Err(err) => self.fail_opt(err),
        }
    }

    #[inline(always)]
    pub(crate) fn start_ok(&mut self) -> bool {
        if !self.tick_step_ok() {
            return false;
        }
        if self.depth >= MAX_NATIVE_OS_DEPTH {
            let err = self.semantic_depth_exceeded();
            self.fail_v(err);
            return false;
        }
        self.depth += 1;
        true
    }

    #[cold]
    #[inline(never)]
    fn fail_loose_bvar_v(&mut self, i: u32) -> V {
        self.fail_v(Self::loose_bvar_err(i))
    }

    #[inline(always)]
    pub(crate) fn slot_v(&mut self, mut env: Env, i: u32) -> V {
        if i < 8 {
            let v = self.h.env[env as usize].slots[i as usize];
            if v != 0 {
                return v;
            }
            return self.fail_loose_bvar_v(i);
        }
        if i >= env {
            return self.fail_loose_bvar_v(i);
        }
        let mut rem = i;
        while rem >= 8 {
            env = self.h.env[env as usize].out8;
            rem -= 8;
        }
        let v = self.h.env[env as usize].slots[rem as usize];
        if v == 0 {
            return self.fail_loose_bvar_v(i);
        }
        v
    }

    #[inline(always)]
    pub(crate) fn tick_step_ok(&mut self) -> bool {
        self.steps += 1;
        if self.steps >= self.budget {
            self.fail_v(V2Error::BudgetExhausted);
            return false;
        }
        if (self.steps & 0x3fff) == 0 {
            if let Err(err) = self.check_heap_capacity_slow() {
                self.fail_v(err);
                return false;
            }
        }
        true
    }

    #[cold]
    #[inline(never)]
    fn loose_bvar_err(i: u32) -> V2Error {
        V2Error::invalid("LOOSE_BVAR", format!("loose bound variable {i}"))
    }

    #[inline(always)]
    pub(crate) fn slot(&self, mut env: Env, i: u32) -> R<V> {
        if i < 8 {
            let v = self.h.env[env as usize].slots[i as usize];
            if v != 0 {
                return Ok(v);
            }
            return Err(Self::loose_bvar_err(i));
        }
        if i >= env {
            return Err(Self::loose_bvar_err(i));
        }
        let mut rem = i;
        while rem >= 8 {
            env = self.h.env[env as usize].out8;
            rem -= 8;
        }
        let v = self.h.env[env as usize].slots[rem as usize];
        if v == 0 {
            return Err(Self::loose_bvar_err(i));
        }
        Ok(v)
    }

    pub(crate) fn check_group(&mut self, g: source::Group) -> R<usize> {
        let first_decl = self.p.decls[g.first as usize];
        self.steps = 0;
        self.depth = 0;
        self.budget = u64::MAX;
        self.in_speculate = false;
        self.last_err = None;
        self.limit = g.first;
        self.allow_partials = false;
        let res = match first_decl.kind {
            DeclKind::Ind(_) => match self.try_quick_inductive(g) {
                Ok(true) => Ok(()),
                Ok(false) => {
                    if self.limit > g.first {
                        self.h.clear_const_eval_cache();
                    }
                    self.limit = g.first;
                    self.last_err = None;
                    self.inductive(g)
                }
                Err(err) => Err(err),
            },
            DeclKind::Axiom
            | DeclKind::Def { .. }
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => self.declaration(first_decl),
        };
        if let Err(err) = res {
            if err.is_cancelled() {
                return Err(err);
            }
            let name = self.p.display_name(first_decl.name);
            return Err(err.at(&name));
        }
        debug_assert!(self.last_err.is_none());
        self.h.maybe_clear();
        Ok((g.end - g.first) as usize)
    }

    pub(crate) fn check_partial_type(&mut self, d: DeclEntry) -> R<()> {
        self.steps = 0;
        self.depth = 0;
        self.budget = u64::MAX;
        self.in_speculate = false;
        self.last_err = None;
        self.limit = self.p.decls.len() as u32;
        self.allow_partials = true;
        if let Err(err) = self.declaration_type_only(d) {
            if err.is_cancelled() {
                return Err(err);
            }
            let name = self.p.display_name(d.name);
            return Err(err.at(&name));
        }
        debug_assert!(self.last_err.is_none());
        self.h.maybe_clear();
        Ok(())
    }

    pub(crate) fn check_partial_body(&mut self, d: DeclEntry) -> R<()> {
        self.steps = 0;
        self.depth = 0;
        self.budget = u64::MAX;
        self.in_speculate = false;
        self.last_err = None;
        self.limit = self.p.decls.len() as u32;
        self.allow_partials = true;
        if let Err(err) = self.declaration_body_only(d) {
            if err.is_cancelled() {
                return Err(err);
            }
            let name = self.p.display_name(d.name);
            return Err(err.at(&name));
        }
        debug_assert!(self.last_err.is_none());
        self.h.maybe_clear();
        Ok(())
    }

    pub(crate) fn check_extra_theorem(&mut self, d: DeclEntry) -> R<()> {
        self.steps = 0;
        self.depth = 0;
        self.budget = u64::MAX;
        self.in_speculate = false;
        self.last_err = None;
        self.limit = self.p.decls.len() as u32;
        self.allow_partials = false;
        if let Err(err) = self.declaration(d) {
            if err.is_cancelled() {
                return Err(err);
            }
            let name = self.p.display_name(d.name);
            return Err(err.at(&name));
        }
        debug_assert!(self.last_err.is_none());
        self.h.maybe_clear();
        Ok(())
    }
}

#[cfg(test)]
mod span_cache_and_irred_memo_tests {
    use super::*;
    use crate::arena::intern::GlobalArena;
    use crate::compute::SharedNaturals;
    use crate::nat::Primitives;
    use crate::source::OwnedProgram;
    use crate::types::{Decl, DefinitionSafety, LevelId, NameId, ReducibilityHints};
    use crate::{CheckPolicy, Scope};

    #[test]
    fn apps_from_span_and_extend_share_reg_caches_and_alias_zero_copy() {
        let mut arena = GlobalArena::new();
        let n_f = arena.intern_name_str(NameId::ANONYMOUS, "f");
        let n_g = arena.intern_name_str(NameId::ANONYMOUS, "g");
        arena.finalize_readonly();
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);

        let f = c.v_const(n_f.0, 0);
        let g = c.v_const(n_g.0, 0);
        let xs: [V; 8] = [
            c.v(Val::Small(10)),
            c.v(Val::Small(20)),
            c.v(Val::Small(30)),
            c.v(Val::Small(40)),
            c.v(Val::Small(50)),
            c.v(Val::Small(60)),
            c.v(Val::Small(70)),
            c.v(Val::Small(80)),
        ];

        // Create a source span via `apps(g, &xs)`.
        let src_app = c.apps(g, &xs);
        let (span_start, span_len) = c.arg_span(src_app);
        assert_eq!(span_len, 8);

        // 1. `apps_from_span` for arities 1..=8 must alias `span_start` zero-copy on miss
        //    AND match `apps(f, &xs[..k])` via `reg1`/`reg2`/`reg36`/`reg78` cache hits!
        for k in 1..=8 {
            let args_len_before = c.h.args.len();
            let v_span = c.apps_from_span(f, span_start, k);
            assert_eq!(
                c.h.args.len(),
                args_len_before,
                "apps_from_span(arity={k}) must alias span zero-copy without growing h.args"
            );
            let v_direct = c.apps(f, &xs[..k]);
            assert_eq!(v_span, v_direct, "cache parity mismatch for arity={k}");
            // Repeat `apps_from_span` to exercise the direct-mapped cache hit path.
            assert_eq!(c.apps_from_span(f, span_start, k), v_direct);
        }

        // 2. `apps_extend` and `apps_from_span_extend` for total arities 2..=8 must hit
        //    the exact same `Val` IDs produced by `apps`.
        for split in 1..8 {
            let prefix = c.apps(f, &xs[..split]);
            for total in (split + 1)..=8 {
                let expected = c.apps(f, &xs[..total]);
                let via_extend = c.apps(prefix, &xs[split..total]);
                let via_span_extend = c.apps_from_span(prefix, span_start + split, total - split);
                assert_eq!(via_extend, expected, "apps_extend({split}->{total})");
                assert_eq!(
                    via_span_extend, expected,
                    "apps_from_span_extend({split}->{total})"
                );
            }
        }
    }

    #[test]
    fn irred_memo_init_preserves_core_whnf_and_const_delta() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(crate::types::LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let n_def = arena.intern_name_str(NameId::ANONYMOUS, "my_def");
        arena.push_decl(Decl::Definition {
            name: n_def,
            level_params: Box::new([]),
            ty: type0,
            val: prop,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_def]),
        });
        arena.finalize_readonly();
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;

        let v_prop = c.v(Val::Sort(0));
        let v_l1 = c.h.levels.succ(0);
        let v_type0 = c.v(Val::Sort(v_l1));
        let v_loc = c.v_local(7, v_prop);
        let v_lam = c.v_lam(v_prop, Scope(ABS | v_loc, v_prop));
        let v_pi = c.v_pi(v_prop, Scope(ABS | v_loc, v_prop));
        let v_small = c.v(Val::Small(42));

        // Structurally irreducible variants have `memo.core(v) == v` and `memo.wh_raw() == v` immediately.
        for v in [v_type0, v_loc, v_lam, v_pi, v_small] {
            let m = c.h.slots[v as usize].memo;
            assert_eq!(m.core(v), v);
            assert_eq!(m.wh_raw(), v);
            assert_eq!(c.core(v).unwrap(), v);
            assert_eq!(c.whnf(v).unwrap(), v);
        }

        // `Val::Const` has `memo.core(v) == v` immediately, `memo.delta() == 0`, `memo.wh_raw() == 0`,
        // and still unfolds cleanly via `delta()` and `whnf()`.
        let v_def = c.v_const(n_def.0, 0);
        let m_def = c.h.slots[v_def as usize].memo;
        assert_eq!(m_def.core(v_def), v_def);
        assert_eq!(m_def.delta(), 0);
        assert_eq!(m_def.wh_raw(), 0);
        assert_eq!(c.delta(v_def).unwrap(), v_prop);
        assert_eq!(c.whnf(v_def).unwrap(), v_prop);
        assert_eq!(c.core(v_def).unwrap(), v_def);
    }

    #[test]
    #[cfg(not(feature = "force-iter"))]
    fn const_eval_cache_visibility_reset_partials_and_verify_caches_audit() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(crate::types::LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let n_a = arena.intern_name_str(NameId::ANONYMOUS, "A");
        let n_b = arena.intern_name_str(NameId::ANONYMOUS, "B");
        let e_a = arena.intern_const(n_a, &[]);
        let e_b = arena.intern_const(n_b, &[]);
        arena.push_decl(Decl::Axiom {
            name: n_a,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_b,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        arena.finalize_readonly();
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&arena);
        let mut prim = Primitives::new(&view);
        prim.verify_cache_rate = 1;
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = 2;

        // 1. Evaluate `e_a` and `e_b` to populate `const_eval_cache`.
        let va = c.eval(e_a.0, 0).unwrap();
        let vb = c.eval(e_b.0, 0).unwrap();
        assert_ne!(va, vb);
        assert!(c.h.const_eval_cache.is_some());

        // 2. Visibility reset: after `clear_const_eval_cache()` and lowering `limit = 1`,
        //    `e_b` (decl_ix = 1 >= limit) MUST be rejected cleanly as unknown constant.
        c.h.eval.clear();
        c.h.clear_const_eval_cache();
        c.limit = 1;
        assert!(c.eval(e_b.0, 0).is_err());

        // 3. `allow_partials == true` must NEVER populate `const_eval_cache`.
        c.h.clear();
        c.limit = 2;
        c.allow_partials = true;
        let _ = c.eval(e_b.0, 0).unwrap();
        assert!(
            c.h.const_eval_cache
                .as_deref()
                .is_none_or(|slots| slots.iter().all(|s| s.sub == u32::MAX)),
            "allow_partials must not populate const_eval_cache"
        );
        c.allow_partials = false;

        // 4. Live `--verify-caches` replay (`eval_uncached` bypassing `const_eval_cache`):
        //    corrupting the cached value for `e_a` must trigger `CACHE_VERIFY_MISMATCH`.
        let va2 = c.eval(e_a.0, 0).unwrap();
        let vb2 = c.eval(e_b.0, 0).unwrap();
        c.h.eval.clear();
        let node_a = view.node(e_a.0).expr();
        let key0 = node_a.raw();
        let idx = (key0.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - crate::heap::CONST_EVAL_BITS))
            as usize;
        c.h.const_eval_cache.as_deref_mut().unwrap()[idx].val = vb2;
        let err = c
            .eval(e_a.0, 0)
            .expect_err("corrupted const_eval_cache entry must be caught by verify_eval_hit");
        assert_eq!(err.into_kernel_error().code, "CACHE_VERIFY_MISMATCH");
        // Restore and confirm normal hit succeeds.
        c.h.const_eval_cache.as_deref_mut().unwrap()[idx].val = va2;
        c.h.eval.clear();
        assert_eq!(c.eval(e_a.0, 0).unwrap(), va2);
    }

    #[test]
    fn prop_opt_and_proof_argument_memo_ty_shortcut_matches_full_check() {
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(crate::types::LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_hp = arena.intern_name_str(NameId::ANONYMOUS, "hp");
        let n_t = arena.intern_name_str(NameId::ANONYMOUS, "T");
        let n_xt = arena.intern_name_str(NameId::ANONYMOUS, "xt");
        let e_p = arena.intern_const(n_p, &[]);
        let e_t = arena.intern_const(n_t, &[]);
        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_hp,
            level_params: Box::new([]),
            ty: e_p,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_t,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_xt,
            level_params: Box::new([]),
            ty: e_t,
            is_unsafe: false,
        });
        arena.finalize_readonly();
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        c.limit = view.decls.len() as u32;

        let vp = c.v_const(n_p.0, 0);
        let vhp = c.v_const(n_hp.0, 0);
        let vt = c.v_const(n_t.0, 0);
        let vxt = c.v_const(n_xt.0, 0);
        let loc_p = c.v_local(1, vp);
        let loc_t = c.v_local(2, vt);

        // Prime `memo.ty` via `infer`: `vp : Prop (1)`, `vt : Type 0 (2)`, `vhp : vp`, `vxt : vt`.
        assert_eq!(c.infer(vp).unwrap(), 1);
        assert_eq!(c.infer(vt).unwrap(), 2);
        assert_eq!(c.infer(vhp).unwrap(), vp);
        assert_eq!(c.infer(vxt).unwrap(), vt);

        // Verify `prop_opt` and `proof_argument` agree on memoized `Prop`/`Type 0` terms & locals.
        assert!(c.prop(vp).unwrap());
        assert!(!c.prop(vt).unwrap());
        assert!(!c.prop(1).unwrap()); // `Prop : Type 0`
        assert!(c.proof_argument(vhp).unwrap());
        assert!(!c.proof_argument(vxt).unwrap());
        assert!(c.proof_argument(loc_p).unwrap());
        assert!(!c.proof_argument(loc_t).unwrap());
    }
}
