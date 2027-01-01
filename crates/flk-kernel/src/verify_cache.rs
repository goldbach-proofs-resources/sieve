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

pub(crate) const VERIFY_CACHES_UNAVAILABLE_MSG: &str =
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
