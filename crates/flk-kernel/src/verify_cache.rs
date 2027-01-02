//! Cross-audit cache verification (`--verify-caches` / `--verify-sample <N>`).
//!
//! Gated at compile time behind `#[cfg(any(test, feature = "verify-caches"))]` so default
//! release builds incur literally zero hot-path instructions and zero LLVM inlining drift.
//! Attempting to request `verify_cache_rate != 0` in a build without `--features verify-caches`
//! fails closed with `KernelOutcome::Declined`.

use std::cell::Cell;

#[cfg(any(test, feature = "verify-caches"))]
use rustc_hash::FxHashMap as Map;

use crate::arena::intern::GlobalArena;
use crate::decl::{CheckConfig, CheckStats};
#[cfg(all(feature = "accel-vm", any(test, feature = "verify-caches")))]
use crate::source::OPEN_LEVELS;
#[cfg(feature = "accel-vm")]
use crate::source::{DeclEntry, Group, List};
use crate::source::{Name, E};
#[cfg(feature = "accel-vm")]
use crate::telescope::TeleHeader;
use crate::types::KernelOutcome;
use crate::{Check, Env, R, V};
#[cfg(any(test, feature = "verify-caches"))]
use crate::{V2Error, MAX_NATIVE_OS_DEPTH, NATIVE_DEPTH_LIMIT};

/// True when cache cross-audit instrumentation (`--verify-caches` / `--verify-sample`) is
/// compiled into this binary (always true in `#[cfg(test)]` and `--features verify-caches`).
pub const VERIFY_CACHES_COMPILED: bool = cfg!(any(test, feature = "verify-caches"));

pub const VERIFY_CACHES_UNAVAILABLE_MSG: &str =
    "cache verification (--verify-caches / --verify-sample) requires rebuilding with `--features verify-caches`";

/// Heap-boxed cold verification state, allocated only when `--verify-caches` or
/// `--verify-sample <N>` is enabled.
#[cfg(any(test, feature = "verify-caches"))]
pub(crate) struct CacheVerifyState {
    pub(crate) rate: u32,
    pub(crate) counter: u64,
    pub(crate) in_verify: bool,
    pub(crate) bypass_eq_cache: bool,
    pub(crate) bypass_evp: bool,
    pub(crate) bypass_checked_binders: bool,
    pub(crate) bypass_v9_caches: bool,
    pub(crate) eq_memo: Map<(V, V), bool>,
}

#[cfg(any(test, feature = "verify-caches"))]
impl CacheVerifyState {
    pub(crate) fn new(rate: u32) -> Self {
        Self {
            rate,
            counter: 0,
            in_verify: false,
            bypass_eq_cache: false,
            bypass_evp: false,
            bypass_checked_binders: false,
            bypass_v9_caches: false,
            eq_memo: Map::default(),
        }
    }
}

thread_local! {
    static SCOPED_VERIFY_CACHE_RATE: Cell<u32> = const { Cell::new(0) };
}

pub(crate) struct VerifyRateScope {
    prev: u32,
}

impl VerifyRateScope {
    pub(crate) fn enter(rate: u32) -> Self {
        let prev = SCOPED_VERIFY_CACHE_RATE.with(|c| c.replace(rate));
        Self { prev }
    }
}

impl Drop for VerifyRateScope {
    fn drop(&mut self) {
        SCOPED_VERIFY_CACHE_RATE.with(|c| c.set(self.prev));
    }
}

#[inline]
pub(crate) fn current_scoped_verify_rate() -> u32 {
    SCOPED_VERIFY_CACHE_RATE.with(Cell::get)
}

/// Top-level `GlobalArena` verification wrapper scoping `config.verify_cache_rate`
/// into `Primitives::new` inside `scheduler::check_arena_v2`.
pub fn check_arena_v2(arena: &GlobalArena, config: CheckConfig) -> (KernelOutcome, CheckStats) {
    if config.verify_cache_rate != 0 && !VERIFY_CACHES_COMPILED {
        return (
            KernelOutcome::Declined(VERIFY_CACHES_UNAVAILABLE_MSG.to_string()),
            CheckStats::default(),
        );
    }
    let _guard = VerifyRateScope::enter(config.verify_cache_rate);
    crate::scheduler::check_arena_v2(arena, config)
}

/// Consuming `GlobalArena` verification wrapper scoping `config.verify_cache_rate`.
pub fn check_arena_v2_consuming(
    arena: &mut GlobalArena,
    config: CheckConfig,
) -> (KernelOutcome, CheckStats) {
    if config.verify_cache_rate != 0 && !VERIFY_CACHES_COMPILED {
        return (
            KernelOutcome::Declined(VERIFY_CACHES_UNAVAILABLE_MSG.to_string()),
            CheckStats::default(),
        );
    }
    let _guard = VerifyRateScope::enter(config.verify_cache_rate);
    crate::scheduler::check_arena_v2_consuming(arena, config)
}

/// Consuming `GlobalArena` verification wrapper with post-check callback, scoping
/// `config.verify_cache_rate`.
pub fn check_arena_v2_consuming_with_post_check(
    arena: &mut GlobalArena,
    config: CheckConfig,
    post_check: impl FnOnce(
        &crate::audit_support::AuditProgramView<'_>,
    ) -> Result<(), crate::types::KernelError>,
) -> (KernelOutcome, CheckStats) {
    if config.verify_cache_rate != 0 && !VERIFY_CACHES_COMPILED {
        return (
            KernelOutcome::Declined(VERIFY_CACHES_UNAVAILABLE_MSG.to_string()),
            CheckStats::default(),
        );
    }
    let _guard = VerifyRateScope::enter(config.verify_cache_rate);
    crate::scheduler::check_arena_v2_consuming_with_post_check(arena, config, post_check)
}

/// Consuming incremental verification wrapper verifying strictly `only_check_names` with
/// post-check callback, scoping `config.verify_cache_rate`.
pub fn check_arena_v2_subset_consuming_with_post_check(
    arena: &mut GlobalArena,
    config: CheckConfig,
    only_check_names: &rustc_hash::FxHashSet<crate::types::NameId>,
    post_check: impl FnOnce(
        &crate::audit_support::AuditProgramView<'_>,
    ) -> Result<(), crate::types::KernelError>,
) -> (KernelOutcome, CheckStats) {
    if config.verify_cache_rate != 0 && !VERIFY_CACHES_COMPILED {
        return (
            KernelOutcome::Declined(VERIFY_CACHES_UNAVAILABLE_MSG.to_string()),
            CheckStats::default(),
        );
    }
    let _guard = VerifyRateScope::enter(config.verify_cache_rate);
    crate::scheduler::check_arena_v2_subset_consuming_with_post_check(
        arena,
        config,
        only_check_names,
        post_check,
    )
}

/// Non-consuming incremental verification wrapper verifying strictly `only_check_names`,
/// scoping `config.verify_cache_rate`.
pub fn check_arena_v2_subset(
    arena: &GlobalArena,
    config: CheckConfig,
    only_check_names: &rustc_hash::FxHashSet<crate::types::NameId>,
) -> (KernelOutcome, CheckStats) {
    if config.verify_cache_rate != 0 && !VERIFY_CACHES_COMPILED {
        return (
            KernelOutcome::Declined(VERIFY_CACHES_UNAVAILABLE_MSG.to_string()),
            CheckStats::default(),
        );
    }
    let _guard = VerifyRateScope::enter(config.verify_cache_rate);
    crate::scheduler::check_arena_v2_subset(arena, config, only_check_names)
}

impl Check<'_> {
    #[inline(always)]
    pub(crate) fn verify_active(&self) -> bool {
        #[cfg(any(test, feature = "verify-caches"))]
        {
            self.verify_active
        }
        #[cfg(not(any(test, feature = "verify-caches")))]
        {
            false
        }
    }

    #[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn set_verify_active(&mut self, active: bool) -> bool {
        #[cfg(any(test, feature = "verify-caches"))]
        {
            let prev = self.verify_active;
            self.verify_active = active;
            prev
        }
        #[cfg(not(any(test, feature = "verify-caches")))]
        {
            let _ = active;
            false
        }
    }

    #[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
    #[inline(always)]
    pub(crate) fn verify_bypass_evp(&self) -> bool {
        #[cfg(any(test, feature = "verify-caches"))]
        {
            self.verify.as_deref().is_some_and(|st| st.bypass_evp)
        }
        #[cfg(not(any(test, feature = "verify-caches")))]
        {
            false
        }
    }

    #[inline(always)]
    pub(crate) fn verify_bypass_eq(&self) -> bool {
        #[cfg(any(test, feature = "verify-caches"))]
        {
            self.verify_active && self.verify_bypass_eq_cold()
        }
        #[cfg(not(any(test, feature = "verify-caches")))]
        {
            false
        }
    }

    #[inline(always)]
    pub(crate) fn verify_bypass_checked_binders(&self) -> bool {
        #[cfg(any(test, feature = "verify-caches"))]
        {
            self.verify_active && self.verify_bypass_checked_binders_cold()
        }
        #[cfg(not(any(test, feature = "verify-caches")))]
        {
            false
        }
    }

    #[inline(always)]
    pub(crate) fn verify_bypass_v9_caches(&self) -> bool {
        #[cfg(any(test, feature = "verify-caches"))]
        {
            self.verify_active && self.verify_bypass_v9_caches_cold()
        }
        #[cfg(not(any(test, feature = "verify-caches")))]
        {
            false
        }
    }
}

#[cfg(any(test, feature = "verify-caches"))]
impl Check<'_> {
    #[cold]
    #[inline(never)]
    fn verify_bypass_eq_cold(&self) -> bool {
        self.verify.as_deref().is_some_and(|st| st.bypass_eq_cache)
    }

    #[cold]
    #[inline(never)]
    fn verify_bypass_checked_binders_cold(&self) -> bool {
        self.verify
            .as_deref()
            .is_some_and(|st| st.bypass_checked_binders)
    }

    #[cold]
    #[inline(never)]
    fn verify_bypass_v9_caches_cold(&self) -> bool {
        self.verify.as_deref().is_some_and(|st| st.bypass_v9_caches)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn verify_eq_memo_get(&self, a: V, b: V) -> Option<bool> {
        let pair = if a <= b { (a, b) } else { (b, a) };
        self.verify
            .as_deref()
            .and_then(|st| st.eq_memo.get(&pair).copied())
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn verify_eq_memo_put(&mut self, a: V, b: V, val: bool) {
        let pair = if a <= b { (a, b) } else { (b, a) };
        if let Some(st) = self.verify.as_deref_mut() {
            st.eq_memo.insert(pair, val);
        }
    }

    #[inline]
    fn should_verify_cache_hit(&mut self) -> bool {
        if self.heap_cap != usize::MAX || self.depth >= MAX_NATIVE_OS_DEPTH.saturating_sub(32) {
            return false;
        }
        let Some(st) = self.verify.as_deref_mut() else {
            return false;
        };
        if st.in_verify || st.rate == 0 {
            return false;
        }
        st.counter = st.counter.wrapping_add(1);
        let rate = u64::from(st.rate);
        rate == 1 || st.counter.is_multiple_of(rate)
    }

    fn with_cache_verify<T>(&mut self, bypass_eq: bool, f: impl FnOnce(&mut Self) -> R<T>) -> R<T> {
        self.with_cache_verify_flags(bypass_eq, false, false, f)
    }

    fn with_cache_verify_flags<T>(
        &mut self,
        bypass_eq: bool,
        bypass_checked_binders: bool,
        bypass_v9_caches: bool,
        f: impl FnOnce(&mut Self) -> R<T>,
    ) -> R<T> {
        let saved_active = self.verify_active;
        let (saved_in_verify, saved_bypass_eq, saved_bypass_evp, saved_bypass_cb, saved_bypass_v9) = {
            let st = self.verify.as_deref_mut().expect("verify state present");
            let prev = (
                st.in_verify,
                st.bypass_eq_cache,
                st.bypass_evp,
                st.bypass_checked_binders,
                st.bypass_v9_caches,
            );
            st.in_verify = true;
            st.bypass_eq_cache = bypass_eq;
            st.bypass_evp = bypass_v9_caches;
            st.bypass_checked_binders = bypass_checked_binders;
            st.bypass_v9_caches = bypass_v9_caches;
            if bypass_eq {
                st.eq_memo.clear();
            }
            prev
        };
        let saved_steps = self.steps;
        let saved_budget = self.budget;
        let saved_in_spec = self.in_speculate;
        let saved_spec_depth = self.spec_depth;
        let saved_eq_impure = self.eq_impure;
        let saved_whnf_used_k = self.whnf_used_k;
        let saved_last_err = self.last_err.take();

        self.verify_active = bypass_eq || bypass_checked_binders || bypass_v9_caches;
        self.steps = 0;
        self.budget = u64::MAX;
        self.in_speculate = false;
        self.spec_depth = 0;
        self.eq_impure = false;
        self.whnf_used_k = false;

        let res = f(self);

        if let Some(st) = self.verify.as_deref_mut() {
            if bypass_eq {
                st.eq_memo.clear();
            }
            st.in_verify = saved_in_verify;
            st.bypass_eq_cache = saved_bypass_eq;
            st.bypass_evp = saved_bypass_evp;
            st.bypass_checked_binders = saved_bypass_cb;
            st.bypass_v9_caches = saved_bypass_v9;
        }
        self.verify_active = saved_active;
        self.steps = saved_steps;
        self.budget = saved_budget;
        self.in_speculate = saved_in_spec;
        self.spec_depth = saved_spec_depth;
        self.eq_impure = saved_eq_impure;
        self.whnf_used_k = saved_whnf_used_k;
        self.last_err = saved_last_err;
        res
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn eq_verifying(&mut self, a: V, b: V) -> R<bool> {
        if self.verify_bypass_eq_cold() {
            if let Some(v) = self.verify_eq_memo_get(a, b) {
                return Ok(v);
            }
            let yes = if self.depth >= NATIVE_DEPTH_LIMIT {
                self.eq_iter(a, b)?
            } else {
                self.start()?;
                let res = self.compare(a, b);
                self.depth -= 1;
                res?
            };
            self.verify_eq_memo_put(a, b, yes);
            return Ok(yes);
        }
        let use_uf = self.transparency == crate::TransparencyMode::All;
        if use_uf && self.h.uf_find(a) == self.h.uf_find(b) {
            self.verify_eq_hit(a, b)?;
            return Ok(true);
        }
        if let Some(v) = self.h.equal.get(a, b) {
            if v {
                self.verify_eq_hit(a, b)?;
                self.eq_impure = true;
            }
            return Ok(v);
        }
        if self.depth >= NATIVE_DEPTH_LIMIT {
            let yes = self.eq_iter(a, b)?;
            if yes {
                self.eq_impure = true;
            }
            return Ok(yes);
        }
        let saved_impure = self.eq_impure;
        self.eq_impure = false;
        self.start()?;
        let res = self.compare(a, b);
        self.depth -= 1;
        let child_impure = self.eq_impure;
        let yes = match res {
            Ok(v) => v,
            Err(err) => {
                self.eq_impure = saved_impure;
                return Err(err);
            }
        };
        if use_uf && yes && !child_impure {
            self.h.uf_union(a, b);
            self.eq_impure = saved_impure;
        } else {
            self.h.equal.put(a, b, yes);
            self.eq_impure = saved_impure || (yes && child_impure);
        }
        Ok(yes)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn verify_eval_hit(&mut self, e: E, env: Env, cached: V) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        self.with_cache_verify_flags(false, false, true, |this| {
            let recomputed = match this.eval_uncached(e, env) {
                Ok(v) => v,
                Err(err) if err.is_cancelled() => return Err(err),
                Err(err) => {
                    return Err(V2Error::invalid(
                        "CACHE_VERIFY_MISMATCH",
                        format!(
                            "cache verification mismatch: eval hit recomputation failed: {err:?}"
                        ),
                    ));
                }
            };
            if recomputed != cached && !this.same_syntax(recomputed, cached)? {
                return Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: eval hit {} != recomputed {}",
                        this.describe(cached, 4),
                        this.describe(recomputed, 4)
                    ),
                ));
            }
            Ok(())
        })
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn verify_infer_cache_if_hit(&mut self, v: V) -> R<()> {
        let m = self.h.slots[v as usize].memo.ty;
        if m != 0 && (m & crate::ABS) == 0 {
            self.verify_infer_hit(v, m)?;
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn verify_infer_hit(&mut self, v: V, cached_ty: V) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        self.with_cache_verify(false, |this| {
            let recomputed = match this.infer_uncached(v) {
                Ok(ty) => ty,
                Err(err) if err.is_cancelled() => return Err(err),
                Err(err) => {
                    return Err(V2Error::invalid(
                        "CACHE_VERIFY_MISMATCH",
                        format!(
                            "cache verification mismatch: infer hit recomputation failed: {err:?}"
                        ),
                    ));
                }
            };
            if recomputed != cached_ty && !this.eq(recomputed, cached_ty)? {
                return Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: infer hit {} != recomputed {}",
                        this.describe(cached_ty, 4),
                        this.describe(recomputed, 4)
                    ),
                ));
            }
            Ok(())
        })
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn verify_known_type_hit(&mut self, v: V, cached_ty: V) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        self.with_cache_verify(false, |this| {
            let recomputed = match this.known_type_uncached(v) {
                Ok(ty) => ty,
                Err(err) if err.is_cancelled() => return Err(err),
                Err(err) => {
                    return Err(V2Error::invalid(
                        "CACHE_VERIFY_MISMATCH",
                        format!(
                            "cache verification mismatch: known_type hit recomputation failed: {err:?}"
                        ),
                    ));
                }
            };
            if recomputed != cached_ty && !this.eq(recomputed, cached_ty)? {
                return Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: known_type hit {} != recomputed {}",
                        this.describe(cached_ty, 4),
                        this.describe(recomputed, 4)
                    ),
                ));
            }
            Ok(())
        })
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn verify_eq_hit(&mut self, a: V, b: V) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        self.with_cache_verify(true, |this| {
            let ok = this.eq_uncached(a, b)?;
            if !ok {
                return Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: eq hit claimed {} == {}, uncached check returned false",
                        this.describe(a, 4),
                        this.describe(b, 4)
                    ),
                ));
            }
            Ok(())
        })
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn verify_checked_binder_hit(
        &mut self,
        v: V,
        prev: V,
        t: V,
        saved_limit: u32,
    ) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        self.with_cache_verify_flags(false, true, false, |this| {
            // Replay `check(v, t)` at the current `self.limit` with `checked_binders`
            // completely bypassed (both reads and writes).
            if let Err(err) = this.check(v, t) {
                if err.is_cancelled() {
                    return Err(err);
                }
                return Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: checked_binders hit for {} : {} failed replay: {err:?}",
                        this.describe(v, 4),
                        this.describe(t, 4)
                    ),
                ));
            }
            // When the hit bridged `prev != t` under `saved_limit <= self.limit`, also replay
            // the original cached `check(v, prev)` at `saved_limit` so poisoned `prev` slots
            // are audited directly.
            if prev != t {
                let saved_cur_limit = this.limit;
                this.limit = saved_limit;
                let res = this.check(v, prev);
                this.limit = saved_cur_limit;
                if let Err(err) = res {
                    if err.is_cancelled() {
                        return Err(err);
                    }
                    return Err(V2Error::invalid(
                        "CACHE_VERIFY_MISMATCH",
                        format!(
                            "cache verification mismatch: checked_binders cached {} : {} failed replay at limit {}: {err:?}",
                            this.describe(v, 4),
                            this.describe(prev, 4),
                            saved_limit
                        ),
                    ));
                }
            }
            Ok(())
        })
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn verify_whnf_hit(&mut self, t: V, cached_v: V) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        self.with_cache_verify(false, |this| {
            let recomputed = this.whnf_uncached(t)?;
            if recomputed != cached_v && !this.eq(recomputed, cached_v)? {
                return Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: whnf hit {} != recomputed {}",
                        this.describe(cached_v, 4),
                        this.describe(recomputed, 4)
                    ),
                ));
            }
            Ok(())
        })
    }

    #[cfg(feature = "accel-vm")]
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_fast_prefix_hit(
        &mut self,
        f: V,
        decl_ix: usize,
        hdr: TeleHeader,
        params: List,
        us: List,
        start: usize,
        start_k: usize,
    ) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        self.with_cache_verify_flags(false, false, true, |this| {
            let (_, ty) =
                this.infer_app_tele_fast_verify(f, decl_ix, hdr, params, us, start, start_k);
            if ty == 0 {
                let err = this.take_err();
                if err.is_cancelled() {
                    return Err(err);
                }
                return Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: fast_prefix_cache hit for {} (prefix len {}) failed replay: {err:?}",
                        this.describe(f, 4),
                        start_k
                    ),
                ));
            }
            Ok(())
        })
    }

    #[cfg(feature = "accel-vm")]
    #[cold]
    #[inline(never)]
    pub(crate) fn verify_slow_prefix_hit(
        &mut self,
        d: &DeclEntry,
        us: List,
        start: usize,
        start_k: usize,
        pfx_idx: usize,
        cached_env: Env,
    ) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        let cached_envs = self
            .h
            .accel_l1
            .slow_prefix_cache
            .as_deref()
            .map(|c| c[pfx_idx].envs)
            .ok_or_else(|| {
                V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    "slow_prefix_cache missing during hit verification",
                )
            })?;
        self.with_cache_verify_flags(false, false, true, |this| {
            match this.replay_slow_prefix_envs(d, us, start, start_k) {
                Ok(replayed_envs)
                    if replayed_envs[..start_k] == cached_envs[..start_k]
                        && replayed_envs[start_k - 1] == cached_env =>
                {
                    Ok(())
                }
                Ok(replayed_envs) => Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: slow_prefix_cache envs {:?} (env {}) != replayed {:?} for {} (prefix len {})",
                        &cached_envs[..start_k],
                        cached_env,
                        &replayed_envs[..start_k],
                        this.p.display_name(d.name),
                        start_k
                    ),
                )),
                Err(err) if err.is_cancelled() => Err(err),
                Err(err) => Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: slow_prefix_cache hit for {} (prefix len {}) failed replay: {err:?}",
                        this.p.display_name(d.name),
                        start_k
                    ),
                )),
            }
        })
    }

    #[cold]
    #[inline(never)]
    #[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
    pub(crate) fn verify_proj_step_hit(
        &mut self,
        base: V,
        sname: Name,
        field_idx: u32,
        cached: V,
    ) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        self.with_cache_verify_flags(false, false, true, |this| {
            let saved_base_wh = this.h.slots[base as usize].memo.wh;
            let proj_v = this.v_proj(sname, field_idx, base);
            let saved_proj_wh = this.h.slots[proj_v as usize].memo.wh;
            let saved_proj_step = this.h.slots[proj_v as usize].memo.step;
            this.h.slots[proj_v as usize].memo.wh = 0;
            this.h.slots[proj_v as usize].memo.step = 0;
            let res: R<bool> = (|| {
                let expected = this.whnf_uncached(proj_v)?;
                let got = this.whnf_uncached(cached)?;
                Ok(expected == got || this.eq(expected, got)?)
            })();
            this.h.slots[proj_v as usize].memo.wh = saved_proj_wh;
            this.h.slots[proj_v as usize].memo.step = saved_proj_step;
            if saved_base_wh == 0 {
                this.h.slots[base as usize].memo.wh = 0;
            }
            match res {
                Ok(true) => Ok(()),
                Ok(false) => Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: proj_step_cache hit {} != whnf(Proj({}, {}, {}))",
                        this.describe(cached, 4),
                        this.p.display_name(sname),
                        field_idx,
                        this.describe(base, 4),
                    ),
                )),
                Err(err) if err.is_cancelled() => Err(err),
                Err(err) => Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: proj_step_cache replay for Proj({}, {}, {}) failed: {err:?}",
                        this.p.display_name(sname),
                        field_idx,
                        this.describe(base, 4),
                    ),
                )),
            }
        })
    }

    #[cfg(feature = "accel-vm")]
    #[cold]
    #[inline(never)]
    pub(crate) fn verify_head_ret_hit(
        &mut self,
        f: V,
        hdr: TeleHeader,
        params: List,
        us: List,
        cached: V,
    ) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        self.with_cache_verify_flags(false, false, true, |this| {
            let mut sub = u32::MAX;
            let expected = this.compute_tele_return_head_uncached(hdr, params, us, &mut sub);
            if expected == 0 {
                let err = this.take_err();
                if err.is_cancelled() {
                    return Err(err);
                }
                return Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: head_ret_cache replay for {} failed: {err:?}",
                        this.describe(f, 4),
                    ),
                ));
            }
            if expected == cached {
                Ok(())
            } else {
                Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: head_ret_cache hit {} != expected {} for {}",
                        this.describe(cached, 4),
                        this.describe(expected, 4),
                        this.describe(f, 4),
                    ),
                ))
            }
        })
    }

    #[cfg(feature = "accel-vm")]
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_def_plan_hit(
        &mut self,
        rhs: E,
        params: List,
        us: List,
        args_start: usize,
        args_len: usize,
        plan_v: V,
    ) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        self.with_cache_verify_flags(true, true, true, |this| {
            let root = if (this.p.uses(rhs) & OPEN_LEVELS) != 0 {
                this.root(params, us)
            } else {
                0
            };
            let expected = this.apply_source_span_v(rhs, root, args_start, args_len);
            if expected == 0 {
                let err = this.take_err();
                if err.is_cancelled() {
                    return Err(err);
                }
                return Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!("cache verification mismatch: DEF_PLAN replay failed: {err:?}"),
                ));
            }
            if expected != plan_v && !this.same_syntax(expected, plan_v)? {
                return Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: DEF_PLAN {} != apply_source_span {}",
                        this.describe(plan_v, 4),
                        this.describe(expected, 4),
                    ),
                ));
            }
            Ok(())
        })
    }

    #[cfg(feature = "accel-vm")]
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_ret_plan_hit(
        &mut self,
        ret_e: E,
        arity: usize,
        args_start: usize,
        params: List,
        us: List,
        plan_v: V,
    ) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        self.with_cache_verify_flags(true, true, true, |this| {
            let ret_u = this.p.uses(ret_e);
            let env = this.build_sparse_ret_env(ret_u, args_start, arity, params, us);
            let expected = match this.eval_uncached(ret_e, env) {
                Ok(v) => v,
                Err(err) if err.is_cancelled() => return Err(err),
                Err(err) => {
                    return Err(V2Error::invalid(
                        "CACHE_VERIFY_MISMATCH",
                        format!("cache verification mismatch: RET_PLAN replay failed: {err:?}"),
                    ));
                }
            };
            if expected != plan_v && !this.same_syntax(expected, plan_v)? {
                return Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: RET_PLAN {} != eval_uncached {}",
                        this.describe(plan_v, 4),
                        this.describe(expected, 4),
                    ),
                ));
            }
            Ok(())
        })
    }

    #[cfg(feature = "accel-vm")]
    #[cold]
    #[inline(never)]
    pub(crate) fn verify_cases_vm_hit(&mut self, v: V, cases_v: V) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        self.with_cache_verify_flags(true, true, true, |this| {
            let saved_v_wh = this.h.slots[v as usize].memo.wh;
            let saved_v_step = this.h.slots[v as usize].memo.step;
            let saved_c_wh = this.h.slots[cases_v as usize].memo.wh;
            let saved_c_step = this.h.slots[cases_v as usize].memo.step;
            this.h.slots[v as usize].memo.wh = 0;
            this.h.slots[v as usize].memo.step = 0;
            this.h.slots[cases_v as usize].memo.wh = 0;
            this.h.slots[cases_v as usize].memo.step = 0;
            let res: R<(V, V, bool)> = (|| {
                let expected = this.whnf_uncached(v)?;
                let got = this.whnf_uncached(cases_v)?;
                let ok = expected == got || this.same_syntax(expected, got)?;
                Ok((expected, got, ok))
            })();
            this.h.slots[v as usize].memo.wh = saved_v_wh;
            this.h.slots[v as usize].memo.step = saved_v_step;
            this.h.slots[cases_v as usize].memo.wh = saved_c_wh;
            this.h.slots[cases_v as usize].memo.step = saved_c_step;
            match res? {
                (_, _, true) => Ok(()),
                (expected, got, false) => Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: CasesVm {} (whnf {}) != whnf({}) = {}",
                        this.describe(cases_v, 4),
                        this.describe(got, 4),
                        this.describe(v, 4),
                        this.describe(expected, 4),
                    ),
                )),
            }
        })
    }

    #[cfg(feature = "accel-vm")]
    #[cold]
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_tele_pat_hit(
        &mut self,
        dom_e: E,
        actual: V,
        start: usize,
        k: usize,
        params: List,
        us: List,
    ) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        self.with_cache_verify_flags(true, true, true, |this| {
            let slot = this.p.node(dom_e);
            let env = this.build_sparse_ret_env(slot.uses, start, k, params, us);
            let expected = match this.eval_uncached(dom_e, env) {
                Ok(v) => v,
                Err(err) if err.is_cancelled() => return Err(err),
                Err(err) => {
                    return Err(V2Error::invalid(
                        "CACHE_VERIFY_MISMATCH",
                        format!("cache verification mismatch: TelePatNode replay failed: {err:?}"),
                    ));
                }
            };
            if actual != expected && !this.eq(actual, expected)? {
                return Err(V2Error::invalid(
                    "CACHE_VERIFY_MISMATCH",
                    format!(
                        "cache verification mismatch: TelePatNode matched {} != expected {}",
                        this.describe(actual, 4),
                        this.describe(expected, 4),
                    ),
                ));
            }
            Ok(())
        })
    }

    #[cfg(feature = "accel-vm")]
    #[cold]
    #[inline(never)]
    pub(crate) fn verify_quick_ind_accept(&mut self, g: Group) -> R<()> {
        if !self.should_verify_cache_hit() {
            return Ok(());
        }
        let saved_limit = self.limit;
        self.limit = g.first;
        let res = self.with_cache_verify_flags(true, true, true, |this| this.inductive(g));
        self.limit = saved_limit;
        res.map_err(|err| {
            if err.is_cancelled() {
                return err;
            }
            V2Error::invalid(
                "CACHE_VERIFY_MISMATCH",
                format!("cache verification mismatch: quick_ind accepted block rejected by Ring 0 inductive(): {err:?}"),
            )
        })
    }
}

#[cfg(not(any(test, feature = "verify-caches")))]
impl Check<'_> {
    #[inline(always)]
    pub(crate) fn verify_eq_memo_get(&self, _a: V, _b: V) -> Option<bool> {
        None
    }

    #[inline(always)]
    pub(crate) fn verify_eq_memo_put(&mut self, _a: V, _b: V, _val: bool) {}

    #[inline(always)]
    pub(crate) fn eq_verifying(&mut self, _a: V, _b: V) -> R<bool> {
        Ok(false)
    }

    #[inline(always)]
    pub(crate) fn verify_eval_hit(&mut self, _e: E, _env: Env, _cached: V) -> R<()> {
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn verify_infer_cache_if_hit(&mut self, _v: V) -> R<()> {
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn verify_infer_hit(&mut self, _v: V, _cached_ty: V) -> R<()> {
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn verify_known_type_hit(&mut self, _v: V, _cached_ty: V) -> R<()> {
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn verify_eq_hit(&mut self, _a: V, _b: V) -> R<()> {
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn verify_checked_binder_hit(
        &mut self,
        _v: V,
        _prev: V,
        _t: V,
        _saved_limit: u32,
    ) -> R<()> {
        Ok(())
    }

    #[inline(always)]
    pub(crate) fn verify_whnf_hit(&mut self, _t: V, _cached_v: V) -> R<()> {
        Ok(())
    }

    #[cfg(feature = "accel-vm")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_fast_prefix_hit(
        &mut self,
        _f: V,
        _decl_ix: usize,
        _hdr: TeleHeader,
        _params: List,
        _us: List,
        _start: usize,
        _start_k: usize,
    ) -> R<()> {
        Ok(())
    }

    #[cfg(feature = "accel-vm")]
    #[inline(always)]
    pub(crate) fn verify_slow_prefix_hit(
        &mut self,
        _d: &DeclEntry,
        _us: List,
        _start: usize,
        _start_k: usize,
        _pfx_idx: usize,
        _cached_env: Env,
    ) -> R<()> {
        Ok(())
    }

    #[inline(always)]
    #[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
    pub(crate) fn verify_proj_step_hit(
        &mut self,
        _base: V,
        _sname: Name,
        _field_idx: u32,
        _cached: V,
    ) -> R<()> {
        Ok(())
    }

    #[cfg(feature = "accel-vm")]
    #[inline(always)]
    pub(crate) fn verify_head_ret_hit(
        &mut self,
        _f: V,
        _hdr: TeleHeader,
        _params: List,
        _us: List,
        _cached: V,
    ) -> R<()> {
        Ok(())
    }

    #[cfg(feature = "accel-vm")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_def_plan_hit(
        &mut self,
        _rhs: E,
        _params: List,
        _us: List,
        _args_start: usize,
        _args_len: usize,
        _plan_v: V,
    ) -> R<()> {
        Ok(())
    }

    #[cfg(feature = "accel-vm")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_ret_plan_hit(
        &mut self,
        _ret_e: E,
        _arity: usize,
        _args_start: usize,
        _params: List,
        _us: List,
        _plan_v: V,
    ) -> R<()> {
        Ok(())
    }

    #[cfg(feature = "accel-vm")]
    #[inline(always)]
    pub(crate) fn verify_cases_vm_hit(&mut self, _v: V, _cases_v: V) -> R<()> {
        Ok(())
    }

    #[cfg(feature = "accel-vm")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn verify_tele_pat_hit(
        &mut self,
        _dom_e: E,
        _actual: V,
        _start: usize,
        _k: usize,
        _params: List,
        _us: List,
    ) -> R<()> {
        Ok(())
    }

    #[cfg(feature = "accel-vm")]
    #[inline(always)]
    pub(crate) fn verify_quick_ind_accept(&mut self, _g: Group) -> R<()> {
        Ok(())
    }
}

#[cfg(all(test, feature = "native-io"))]
mod tests {
    use std::sync::atomic::AtomicU32;

    use super::*;
    use crate::arena::intern::ExprInput;
    use crate::nat::Primitives;
    use crate::source::OwnedProgram;
    use crate::types::{
        BinderInfo, ConstructorInfo, Decl, DefinitionSafety, ExprId, InductiveInfo, LevelId,
        LevelNode, NameId, RecursorInfo, RecursorRule, ReducibilityHints,
    };
    use crate::{CheckPolicy, SharedNaturals, Val};

    fn intern_path(a: &mut GlobalArena, segs: &[&str]) -> NameId {
        let mut cur = NameId::ANONYMOUS;
        for &seg in segs {
            cur = a.intern_name_str(cur, seg);
        }
        cur
    }

    fn app_many(a: &mut GlobalArena, mut f: ExprId, args: &[ExprId]) -> ExprId {
        for &arg in args {
            f = a.intern_app(f, arg);
        }
        f
    }

    #[test]
    fn issue600_verify_cache_helpers_propagate_cancellation_without_mismatch() {
        let mut a = GlobalArena::new();
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let l2 = a.intern_level(LevelNode::Succ(l1));
        let prop = a.intern_sort(LevelId::ZERO);
        let type0 = a.intern_sort(l1);
        let u = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(LevelNode::Param(u));
        let sort_u = a.intern_sort(lu);
        let b0 = a.intern_expr(ExprInput::BVar(0));
        let b1 = a.intern_expr(ExprInput::BVar(1));
        let b2 = a.intern_expr(ExprInput::BVar(2));
        let b3 = a.intern_expr(ExprInput::BVar(3));
        let b4 = a.intern_expr(ExprInput::BVar(4));

        // Canonical Nat + Nat.rec.
        let nat = intern_path(&mut a, &["Nat"]);
        let zero = intern_path(&mut a, &["Nat", "zero"]);
        let succ = intern_path(&mut a, &["Nat", "succ"]);
        let rec = intern_path(&mut a, &["Nat", "rec"]);
        let nc = a.intern_const(nat, &[]);
        let zc = a.intern_const(zero, &[]);
        let sc = a.intern_const(succ, &[]);
        let nat_to_nat = a.intern_forall(NameId::ANONYMOUS, nc, nc, BinderInfo::Default);
        let motive_ty = a.intern_forall(NameId::ANONYMOUS, nc, sort_u, BinderInfo::Default);
        let m_zero = a.intern_app(b0, zc);
        let m_n = a.intern_app(b2, b0);
        let succ_b1 = a.intern_app(sc, b1);
        let m_succ = a.intern_app(b3, succ_b1);
        let minor_s_inner = a.intern_forall(NameId::ANONYMOUS, m_n, m_succ, BinderInfo::Default);
        let minor_s = a.intern_forall(NameId::ANONYMOUS, nc, minor_s_inner, BinderInfo::Default);
        let m_major = a.intern_app(b3, b0);
        let rec_ty = a.intern_forall(NameId::ANONYMOUS, nc, m_major, BinderInfo::Default);
        let rec_ty = a.intern_forall(NameId::ANONYMOUS, minor_s, rec_ty, BinderInfo::Default);
        let rec_ty = a.intern_forall(NameId::ANONYMOUS, m_zero, rec_ty, BinderInfo::Default);
        let rec_ty = a.intern_forall(NameId::ANONYMOUS, motive_ty, rec_ty, BinderInfo::Implicit);
        let r_zero = a.intern_lam(NameId::ANONYMOUS, minor_s, b1, BinderInfo::Default);
        let r_zero = a.intern_lam(NameId::ANONYMOUS, m_zero, r_zero, BinderInfo::Default);
        let r_zero = a.intern_lam(NameId::ANONYMOUS, motive_ty, r_zero, BinderInfo::Implicit);
        let rec_u = a.intern_const(rec, &[lu]);
        let r_rec = app_many(&mut a, rec_u, &[b3, b2, b1, b0]);
        let r_step = app_many(&mut a, b1, &[b0, r_rec]);
        let r_succ = a.intern_lam(NameId::ANONYMOUS, nc, r_step, BinderInfo::Default);
        let r_succ = a.intern_lam(NameId::ANONYMOUS, minor_s, r_succ, BinderInfo::Default);
        let r_succ = a.intern_lam(NameId::ANONYMOUS, m_zero, r_succ, BinderInfo::Default);
        let r_succ = a.intern_lam(NameId::ANONYMOUS, motive_ty, r_succ, BinderInfo::Implicit);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: nat,
                level_params: Box::default(),
                ty: type0,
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
                    level_params: Box::default(),
                    ty: nc,
                    indep_ind: nat,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: succ,
                    level_params: Box::default(),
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
                level_params: vec![u].into_boxed_slice(),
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
                        rhs: r_zero,
                    },
                    RecursorRule {
                        ctor: succ,
                        nfields: 1,
                        rhs: r_succ,
                    },
                ]
                .into_boxed_slice(),
                k: false,
                is_unsafe: false,
            }],
        );

        // Eq + Eq.refl + BoxNat.
        let eq = intern_path(&mut a, &["Eq"]);
        let eq_refl = intern_path(&mut a, &["Eq", "refl"]);
        let eq_rec = intern_path(&mut a, &["Eq", "rec"]);
        let eq_ty = a.intern_forall(NameId::ANONYMOUS, b1, prop, BinderInfo::Default);
        let eq_ty = a.intern_forall(NameId::ANONYMOUS, b0, eq_ty, BinderInfo::Default);
        let eq_ty = a.intern_forall(NameId::ANONYMOUS, sort_u, eq_ty, BinderInfo::Implicit);
        let eq_u = a.intern_const(eq, &[lu]);
        let eq_refl_body = app_many(&mut a, eq_u, &[b1, b0, b0]);
        let eq_refl_ty = a.intern_forall(NameId::ANONYMOUS, b0, eq_refl_body, BinderInfo::Default);
        let eq_refl_ty =
            a.intern_forall(NameId::ANONYMOUS, sort_u, eq_refl_ty, BinderInfo::Implicit);
        let v_lvl = a.intern_name_str(NameId::ANONYMOUS, "v");
        let lv = a.intern_level(LevelNode::Param(v_lvl));
        let sort_v = a.intern_sort(lv);
        let eq_a_b_inner = app_many(&mut a, eq_u, &[b2, b1, b0]);
        let eq_mot_ty =
            a.intern_forall(NameId::ANONYMOUS, eq_a_b_inner, sort_v, BinderInfo::Default);
        let eq_mot_ty = a.intern_forall(NameId::ANONYMOUS, b1, eq_mot_ty, BinderInfo::Default);
        let eq_refl_u = a.intern_const(eq_refl, &[lu]);
        let refl_a = app_many(&mut a, eq_refl_u, &[b2, b1]);
        let eq_minor_ty = app_many(&mut a, b0, &[b1, refl_a]);
        let eq_a_x = app_many(&mut a, eq_u, &[b4, b3, b0]);
        let eq_ret = app_many(&mut a, b3, &[b1, b0]);
        let eq_rec_ty = a.intern_forall(NameId::ANONYMOUS, eq_a_x, eq_ret, BinderInfo::Default);
        let eq_rec_ty = a.intern_forall(NameId::ANONYMOUS, b3, eq_rec_ty, BinderInfo::Implicit);
        let eq_rec_ty = a.intern_forall(
            NameId::ANONYMOUS,
            eq_minor_ty,
            eq_rec_ty,
            BinderInfo::Default,
        );
        let eq_rec_ty = a.intern_forall(
            NameId::ANONYMOUS,
            eq_mot_ty,
            eq_rec_ty,
            BinderInfo::Implicit,
        );
        let eq_rec_ty = a.intern_forall(NameId::ANONYMOUS, b0, eq_rec_ty, BinderInfo::Implicit);
        let eq_rec_ty = a.intern_forall(NameId::ANONYMOUS, sort_u, eq_rec_ty, BinderInfo::Implicit);
        let eq_rec_rhs = a.intern_lam(NameId::ANONYMOUS, eq_minor_ty, b0, BinderInfo::Default);
        let eq_rec_rhs = a.intern_lam(
            NameId::ANONYMOUS,
            eq_mot_ty,
            eq_rec_rhs,
            BinderInfo::Implicit,
        );
        let eq_rec_rhs = a.intern_lam(NameId::ANONYMOUS, b0, eq_rec_rhs, BinderInfo::Implicit);
        let eq_rec_rhs = a.intern_lam(NameId::ANONYMOUS, sort_u, eq_rec_rhs, BinderInfo::Implicit);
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
                level_params: vec![v_lvl, u].into_boxed_slice(),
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

        let box_n = intern_path(&mut a, &["BoxNat"]);
        let box_mk = intern_path(&mut a, &["BoxNat", "mk"]);
        let box_rec = intern_path(&mut a, &["BoxNat", "rec"]);
        let box_c = a.intern_const(box_n, &[]);
        let box_mk_c = a.intern_const(box_mk, &[]);
        let box_mk_ty = a.intern_forall(NameId::ANONYMOUS, nc, box_c, BinderInfo::Default);
        let box_mot_ty = a.intern_forall(NameId::ANONYMOUS, box_c, sort_u, BinderInfo::Default);
        let box_mk_b0 = a.intern_app(box_mk_c, b0);
        let box_min_ret = a.intern_app(b1, box_mk_b0);
        let box_minor_ty = a.intern_forall(NameId::ANONYMOUS, nc, box_min_ret, BinderInfo::Default);
        let box_rec_ret = a.intern_app(b2, b0);
        let box_rec_ty =
            a.intern_forall(NameId::ANONYMOUS, box_c, box_rec_ret, BinderInfo::Default);
        let box_rec_ty = a.intern_forall(
            NameId::ANONYMOUS,
            box_minor_ty,
            box_rec_ty,
            BinderInfo::Default,
        );
        let box_rec_ty = a.intern_forall(
            NameId::ANONYMOUS,
            box_mot_ty,
            box_rec_ty,
            BinderInfo::Implicit,
        );
        let box_rec_call = a.intern_app(b1, b0);
        let box_rec_rhs = a.intern_lam(NameId::ANONYMOUS, nc, box_rec_call, BinderInfo::Default);
        let box_rec_rhs = a.intern_lam(
            NameId::ANONYMOUS,
            box_minor_ty,
            box_rec_rhs,
            BinderInfo::Default,
        );
        let box_rec_rhs = a.intern_lam(
            NameId::ANONYMOUS,
            box_mot_ty,
            box_rec_rhs,
            BinderInfo::Implicit,
        );
        a.push_inductive_block(
            vec![InductiveInfo {
                name: box_n,
                level_params: Box::default(),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: vec![box_n].into_boxed_slice(),
                ctors: vec![box_mk].into_boxed_slice(),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: box_mk,
                level_params: Box::default(),
                ty: box_mk_ty,
                indep_ind: box_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: box_rec,
                level_params: vec![u].into_boxed_slice(),
                ty: box_rec_ty,
                all: vec![box_n].into_boxed_slice(),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: vec![RecursorRule {
                    ctor: box_mk,
                    nfields: 1,
                    rhs: box_rec_rhs,
                }]
                .into_boxed_slice(),
                k: false,
                is_unsafe: false,
            }],
        );

        // Linear unaccelerated `MySlow.iter : Nat -> Nat -> Nat` taking >65,536 compute fuel
        // and >16,384 NbE steps at n=30_000.
        let slow_iter = intern_path(&mut a, &["MySlow", "iter"]);
        let slow_iter_ty = a.intern_forall(NameId::ANONYMOUS, nc, nat_to_nat, BinderInfo::Default);
        let rec1 = a.intern_const(rec, &[l1]);
        let mot_const_nat = a.intern_lam(NameId::ANONYMOUS, nc, nc, BinderInfo::Default);
        let succ_ih = a.intern_app(sc, b0);
        let step_lam = a.intern_lam(NameId::ANONYMOUS, nc, succ_ih, BinderInfo::Default);
        let step_lam = a.intern_lam(NameId::ANONYMOUS, nc, step_lam, BinderInfo::Default);
        let iter_body = app_many(&mut a, rec1, &[mot_const_nat, b0, step_lam, b1]);
        let iter_val = a.intern_lam(NameId::ANONYMOUS, nc, iter_body, BinderInfo::Default);
        let iter_val = a.intern_lam(NameId::ANONYMOUS, nc, iter_val, BinderInfo::Default);
        a.push_decl(Decl::Definition {
            name: slow_iter,
            level_params: Box::default(),
            ty: slow_iter_ty,
            val: iter_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: vec![slow_iter].into_boxed_slice(),
        });

        // Deep 16,500-node expression to trigger `check_heap_capacity_slow` inside `eval_uncached`.
        let mut deep_expr = zc;
        for _ in 0..16_500 {
            deep_expr = a.intern_app(sc, deep_expr);
        }
        let deep_def = intern_path(&mut a, &["MySlow", "deep"]);
        a.push_decl(Decl::Definition {
            name: deep_def,
            level_params: Box::default(),
            ty: nc,
            val: deep_expr,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: vec![deep_def].into_boxed_slice(),
        });

        // Construct `(fun (_ : Eq Nat (MySlow.iter 30000 0) 0) => 0) (Eq.refl Nat 0)`.
        let slow_iter_c = a.intern_const(slow_iter, &[]);
        let n30k_e = a.intern_nat_u64(30_000);
        let slow_call_e = app_many(&mut a, slow_iter_c, &[n30k_e, zc]);
        let eq1 = a.intern_const(eq, &[l1]);
        let slow_eq_e = app_many(&mut a, eq1, &[nc, slow_call_e, zc]);
        let fast_eq_e = app_many(&mut a, eq1, &[nc, zc, zc]);
        let refl1 = a.intern_const(eq_refl, &[l1]);
        let refl0_e = app_many(&mut a, refl1, &[nc, zc]);
        let lam_slow_e = a.intern_lam(NameId::ANONYMOUS, slow_eq_e, zc, BinderInfo::Default);
        let app_slow_e = a.intern_app(lam_slow_e, refl0_e);
        let app_slow_def = intern_path(&mut a, &["MySlow", "appSlow"]);
        a.push_decl(Decl::Definition {
            name: app_slow_def,
            level_params: Box::default(),
            ty: nc,
            val: app_slow_e,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: vec![app_slow_def].into_boxed_slice(),
        });
        let helper_fast_eq = intern_path(&mut a, &["MySlow", "fastEq"]);
        a.push_decl(Decl::Definition {
            name: helper_fast_eq,
            level_params: Box::default(),
            ty: prop,
            val: fast_eq_e,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: vec![helper_fast_eq].into_boxed_slice(),
        });
        let helper_slow_eq = intern_path(&mut a, &["MySlow", "slowEq"]);
        a.push_decl(Decl::Definition {
            name: helper_slow_eq,
            level_params: Box::default(),
            ty: prop,
            val: slow_eq_e,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: vec![helper_slow_eq].into_boxed_slice(),
        });
        let helper_refl0 = intern_path(&mut a, &["MySlow", "refl0"]);
        a.push_decl(Decl::Definition {
            name: helper_refl0,
            level_params: Box::default(),
            ty: fast_eq_e,
            val: refl0_e,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: vec![helper_refl0].into_boxed_slice(),
        });

        // Slow-to-WHNF function type `MySlow.ty : Type 0` + axiom `MySlow.f : MySlow.ty`
        // so `known_type_uncached(MySlow.f 0)` must WHNF `MySlow.ty` (>16,384 steps / >65,536 fuel).
        let rec2 = a.intern_const(rec, &[l2]);
        let mot_type0 = a.intern_lam(NameId::ANONYMOUS, nc, type0, BinderInfo::Default);
        let id_step = a.intern_lam(NameId::ANONYMOUS, type0, b0, BinderInfo::Default);
        let id_step = a.intern_lam(NameId::ANONYMOUS, nc, id_step, BinderInfo::Default);
        let slow_ty_val = app_many(&mut a, rec2, &[mot_type0, nat_to_nat, id_step, n30k_e]);
        let slow_ty_def = intern_path(&mut a, &["MySlow", "ty"]);
        a.push_decl(Decl::Definition {
            name: slow_ty_def,
            level_params: Box::default(),
            ty: type0,
            val: slow_ty_val,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: vec![slow_ty_def].into_boxed_slice(),
        });
        let slow_ty_c = a.intern_const(slow_ty_def, &[]);
        let slow_f_ax = intern_path(&mut a, &["MySlow", "f"]);
        a.push_decl(Decl::Axiom {
            name: slow_f_ax,
            level_params: Box::default(),
            ty: slow_ty_c,
            is_unsafe: false,
        });

        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let _guard = VerifyRateScope::enter(1);
        let prim = Primitives::new(&view);
        let naturals = SharedNaturals::default();
        let mut checker = Check::new(&view, prim, &naturals);
        checker.limit = view.decls.len() as u32;

        let get_rhs = |name: NameId| -> E {
            match view.get(name.0).unwrap().kind {
                crate::source::DeclKind::Def { rhs, .. } => rhs,
                _ => panic!("expected def"),
            }
        };
        let deep_rhs = get_rhs(deep_def);
        let app_slow_rhs = get_rhs(app_slow_def);
        let fast_eq_rhs = get_rhs(helper_fast_eq);
        let slow_eq_rhs = get_rhs(helper_slow_eq);
        let refl0_rhs = get_rhs(helper_refl0);

        let app_slow_v = checker.eval(app_slow_rhs, 0).unwrap();
        let fast_eq_v = checker.eval(fast_eq_rhs, 0).unwrap();
        let slow_eq_v = checker.eval(slow_eq_rhs, 0).unwrap();
        let refl0_v = checker.eval(refl0_rhs, 0).unwrap();
        let nat_v = checker.v(Val::Const(nat.0, 0));
        let z0_v = checker.v(Val::Small(0));
        let slow_iter_v = checker.v(Val::Const(slow_iter.0, 0));
        let n30k_v = checker.v(Val::Small(30_000));
        let slow_call_v = checker.apps(slow_iter_v, &[n30k_v, z0_v]);
        let box_mk_v = checker.v(Val::Const(box_mk.0, 0));
        let boxed_slow_v = checker.app(box_mk_v, slow_call_v);
        let slow_f_v = checker.v(Val::Const(slow_f_ax.0, 0));
        let slow_f_app_v = checker.app(slow_f_v, z0_v);

        let earliest = AtomicU32::new(50);
        checker.set_cancel(Some(&earliest), 100);

        // 1. `verify_checked_binder_hit` (both `prev == t` and `prev != t` branches).
        let err = checker
            .verify_checked_binder_hit(refl0_v, slow_eq_v, slow_eq_v, checker.limit)
            .expect_err("cancelled verify_checked_binder_hit must fail");
        assert!(
            err.is_cancelled(),
            "expected CANCELLED, got {:?}",
            err.into_kernel_error()
        );
        let err = checker
            .verify_checked_binder_hit(refl0_v, slow_eq_v, fast_eq_v, checker.limit)
            .expect_err("cancelled verify_checked_binder_hit (prev != t) must fail");
        assert!(
            err.is_cancelled(),
            "expected CANCELLED on prev replay, got {:?}",
            err.into_kernel_error()
        );

        // 2. `verify_infer_hit` & `verify_known_type_hit`.
        let err = checker
            .verify_infer_hit(app_slow_v, nat_v)
            .expect_err("cancelled verify_infer_hit must fail");
        assert!(
            err.is_cancelled(),
            "expected CANCELLED from verify_infer_hit, got {:?}",
            err.into_kernel_error()
        );
        let err = checker
            .verify_known_type_hit(slow_f_app_v, nat_v)
            .expect_err("cancelled verify_known_type_hit must fail");
        assert!(
            err.is_cancelled(),
            "expected CANCELLED from verify_known_type_hit, got {:?}",
            err.into_kernel_error()
        );

        // 3. `verify_proj_step_hit`.
        let err = checker
            .verify_proj_step_hit(boxed_slow_v, box_n.0, 0, z0_v)
            .expect_err("cancelled verify_proj_step_hit must fail");
        assert!(
            err.is_cancelled(),
            "expected CANCELLED from verify_proj_step_hit, got {:?}",
            err.into_kernel_error()
        );

        // 4. `verify_eval_hit`.
        let err = checker
            .verify_eval_hit(deep_rhs, 0, z0_v)
            .expect_err("cancelled verify_eval_hit must fail");
        assert!(
            err.is_cancelled(),
            "expected CANCELLED from verify_eval_hit, got {:?}",
            err.into_kernel_error()
        );

        // 5. Control: when NOT cancelled, a genuinely poisoned cache hit still triggers
        //    `CACHE_VERIFY_MISMATCH`.
        checker.set_cancel(None, u32::MAX);
        let err = checker
            .verify_checked_binder_hit(z0_v, fast_eq_v, fast_eq_v, checker.limit)
            .expect_err("poisoned binder hit must still fail when uncancelled");
        assert!(!err.is_cancelled());
        assert_eq!(err.into_kernel_error().code, "CACHE_VERIFY_MISMATCH");
    }
}
