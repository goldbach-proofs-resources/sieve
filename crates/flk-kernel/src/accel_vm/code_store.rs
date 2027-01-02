//! Two-Tier L1/L2 Cross-Worker Code Cache (`WorkerAccelCache` + `SharedCodeStore`).
//!
//! - **L2 (`SharedCodeStore` on `OwnedProgram`)**: 100% `#![forbid(unsafe_code)]`, `wasm32`-clean
//!   compact 512-entry paged `OnceLock<Option<Box<...>>>` (`16 B`/slot = `8 KiB`/page, ~32× smaller
//!   than unboxed 4,096-entry pages) + `AtomicU8` store shared across all `-j N` workers.
//!   Guarantees every `DEF_PLAN`, `RET_PLAN`, `CasesPlan`, `TeleHeader`, and promoted `TelePatNode`
//!   tree is compiled **at most once globally** across all worker threads.
//! - **L1 (`WorkerAccelCache` on `Heap`)**: Zero-atomic, zero-`OnceLock` compact `Vec<u16>` +
//!   contiguous bytecode slices giving 1-instruction L1 index hits and direct `&[PlanOp]` /
//!   `&[CasesRule]` execution on 99.99% of calls.

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::OnceLock;

use super::cases_vm::{CasesHeader, CasesRule};
use super::copies::EvpCache;
use super::plan_vm::{PlanHeader, PlanOp, PLAN_CANNOT};
use crate::source::Name;
use crate::telescope::{TeleApp, TeleBinder, TeleHeader, TelePatNode};
use crate::{Env, V};

pub(crate) const PROJ_DEF_BITS: u32 = 14;
pub(crate) const PROJ_DEF_LEN: usize = 1 << PROJ_DEF_BITS;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const FAST_PREFIX_BITS: u32 = 16;
#[cfg(target_arch = "wasm32")]
pub(crate) const FAST_PREFIX_BITS: u32 = 13;
pub(crate) const FAST_PREFIX_LEN: usize = 1 << FAST_PREFIX_BITS;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const SLOW_PREFIX_BITS: u32 = 15;
#[cfg(target_arch = "wasm32")]
pub(crate) const SLOW_PREFIX_BITS: u32 = 12;
pub(crate) const SLOW_PREFIX_LEN: usize = 1 << SLOW_PREFIX_BITS;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const PROJ_STEP_BITS: u32 = 14;
#[cfg(target_arch = "wasm32")]
pub(crate) const PROJ_STEP_BITS: u32 = 12;
pub(crate) const PROJ_STEP_LEN: usize = 1 << PROJ_STEP_BITS;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const HEAD_RET_BITS: u32 = 13;
#[cfg(target_arch = "wasm32")]
pub(crate) const HEAD_RET_BITS: u32 = 11;
pub(crate) const HEAD_RET_LEN: usize = 1 << HEAD_RET_BITS;

/// 16-byte direct-mapped value-level projection step cache for `reduce_proj_chain_step`
/// (`(base, sname, field_idx) -> result` under `TransparencyMode::All && !allow_partials`,
/// pure `!whnf_used_k`). Generation-tagged via `WorkerAccelCache::prefix_gen` (high 16 bits
/// of `fidx_gen`) for O(1) invalidation on `Heap::clear()`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ProjStepSlot {
    pub(crate) base: V,
    pub(crate) sname: Name,
    pub(crate) fidx_gen: u32,
    pub(crate) result: V,
}

const _: () = assert!(std::mem::size_of::<ProjStepSlot>() == 16);

/// 16-byte direct-mapped checked leading-prefix entry for `infer_app_tele_fast_verify`
/// (`all_binders_fast == 1`). References immutable `Heap::args[prev_start..+prev_steps]`
/// within the current `Heap` session (`gen` bumped O(1) on `Heap::clear()`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct FastPrefixSlot {
    pub(crate) f: V,
    pub(crate) prev_start: u32,
    pub(crate) arg0: V,
    pub(crate) prev_steps: u16,
    pub(crate) gen: u16,
}

const _: () = assert!(std::mem::size_of::<FastPrefixSlot>() == 16);

/// 64-byte (1 cache line) direct-mapped checked leading-prefix entry for `infer_app_slow_verify`
/// (`all_binders_fast == 0`), caching the exact incremental `Env` after each of the first
/// `saved_len <= 12` verified binders so sibling calls skip domain `eval`, `check_ok`, and `push`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SlowPrefixSlot {
    pub(crate) f: V,
    pub(crate) prev_start: u32,
    pub(crate) arg0: V,
    pub(crate) gen: u16,
    pub(crate) saved_len: u8,
    pub(crate) _pad: u8,
    pub(crate) envs: [Env; 12],
}

const _: () = assert!(std::mem::size_of::<SlowPrefixSlot>() == 64);

/// Cached syntactic single-field extraction for `try_lazy_proj_def_chain`.
/// Keyed by `(def_name, sname, field_idx, args_len)`; immutable per `ProgramView`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ProjDefCacheSlot {
    pub(crate) key: u64,
    pub(crate) sname: Name,
    pub(crate) ctor_name: Name,
    /// `u32::MAX` denotes a cached negative (non-matching) result; otherwise `field_e`
    /// (when `(peeled_flags & PROJ_DEF_EXTRA_BIT) == 0`) or `extra_off` (when set).
    pub(crate) target: u32,
    /// Low 24 bits: `peeled`, bit 29: `is_binder_free` known, bit 30: `is_binder_free`,
    /// bit 31: `extra_off` mode.
    pub(crate) peeled_flags: u32,
}

pub(crate) const PROJ_DEF_BF_KNOWN_BIT: u32 = 1 << 29;
pub(crate) const PROJ_DEF_BF_BIT: u32 = 1 << 30;
pub(crate) const PROJ_DEF_EXTRA_BIT: u32 = 1 << 31;
pub(crate) const PROJ_DEF_PEELED_MASK: u32 = (1 << 24) - 1;

pub(crate) const DECL_PAGE_BITS: u32 = 9;
pub(crate) const DECL_PAGE_LEN: usize = 1 << DECL_PAGE_BITS; // 512 decls / page (8 KiB LockPage)
pub(crate) const MAX_DECL_PAGES: usize = 2048; // up to 1,048,576 declarations

/// Immutable L2-published `PlanVm` bytecode artifact (`None` inside `OnceLock` = `PLAN_CANNOT`).
#[derive(Debug)]
pub(crate) struct SharedPlan {
    pub(crate) hdr: PlanHeader,
    pub(crate) ops: Box<[PlanOp]>,
    pub(crate) operands: Box<[u8]>,
}

/// Immutable L2-published `CasesVm` decision-tree artifact (`None` inside `OnceLock` = `PLAN_CANNOT`).
#[derive(Debug)]
pub(crate) struct SharedCases {
    pub(crate) hdr: CasesHeader,
    pub(crate) rules: Box<[CasesRule]>,
}

/// Immutable L2-published base constant telescope (`0`-based relative `binders` and `apps` offsets).
/// Stored as `Option<Box<SharedTeleData>>` in `OnceLock` (`None` = `NotPi`, `16 B`/slot).
#[derive(Debug)]
pub(crate) struct SharedTeleData {
    pub(crate) hdr: TeleHeader,
    pub(crate) binders: Box<[TeleBinder]>,
    pub(crate) apps: Box<[TeleApp]>,
}

/// Immutable L2-published promoted `all_binders_fast = 1` telescope extension (`0`-based relative
/// `binders`, `apps`, and `pats` offsets).
#[derive(Debug)]
pub(crate) struct SharedTelePromo {
    pub(crate) binders: Box<[TeleBinder]>,
    pub(crate) apps: Box<[TeleApp]>,
    pub(crate) pats: Box<[TelePatNode]>,
}

type HitsPage = Box<[AtomicU8; DECL_PAGE_LEN]>;
type LockPage<T> = Box<[OnceLock<Option<Box<T>>>; DECL_PAGE_LEN]>;

#[cold]
#[inline(never)]
fn alloc_hits_page() -> HitsPage {
    let v: Vec<AtomicU8> = (0..DECL_PAGE_LEN).map(|_| AtomicU8::new(0)).collect();
    v.into_boxed_slice()
        .try_into()
        .expect("fixed HitsPage size")
}

#[cold]
#[inline(never)]
fn alloc_lock_page<T>() -> LockPage<T> {
    let v: Vec<OnceLock<Option<Box<T>>>> = (0..DECL_PAGE_LEN).map(|_| OnceLock::new()).collect();
    v.into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| panic!("fixed LockPage size"))
}

fn alloc_outer_dir<T>() -> Box<[OnceLock<T>; MAX_DECL_PAGES]> {
    let v: Vec<OnceLock<T>> = (0..MAX_DECL_PAGES).map(|_| OnceLock::new()).collect();
    v.into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| panic!("fixed outer OnceLock dir size"))
}

struct SharedCodeTables {
    def_hits: Box<[OnceLock<HitsPage>; MAX_DECL_PAGES]>,
    def_plans: Box<[OnceLock<LockPage<SharedPlan>>; MAX_DECL_PAGES]>,

    ret_hits: Box<[OnceLock<HitsPage>; MAX_DECL_PAGES]>,
    ret_plans: Box<[OnceLock<LockPage<SharedPlan>>; MAX_DECL_PAGES]>,

    cases_hits: Box<[OnceLock<HitsPage>; MAX_DECL_PAGES]>,
    cases_plans: Box<[OnceLock<LockPage<SharedCases>>; MAX_DECL_PAGES]>,

    tele_base: Box<[OnceLock<LockPage<SharedTeleData>>; MAX_DECL_PAGES]>,
    tele_promo_hits: Box<[OnceLock<HitsPage>; MAX_DECL_PAGES]>,
    tele_promo: Box<[OnceLock<LockPage<SharedTelePromo>>; MAX_DECL_PAGES]>,
}

impl SharedCodeTables {
    #[cold]
    #[inline(never)]
    fn new_boxed() -> Box<Self> {
        Box::new(Self {
            def_hits: alloc_outer_dir(),
            def_plans: alloc_outer_dir(),
            ret_hits: alloc_outer_dir(),
            ret_plans: alloc_outer_dir(),
            cases_hits: alloc_outer_dir(),
            cases_plans: alloc_outer_dir(),
            tele_base: alloc_outer_dir(),
            tele_promo_hits: alloc_outer_dir(),
            tele_promo: alloc_outer_dir(),
        })
    }
}

pub(crate) struct SharedCodeStore {
    sharing_enabled: AtomicBool,
    tables: OnceLock<Box<SharedCodeTables>>,
}

impl Default for SharedCodeStore {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedCodeStore {
    pub(crate) fn new() -> Self {
        Self {
            sharing_enabled: AtomicBool::new(false),
            tables: OnceLock::new(),
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn is_allocated(&self) -> bool {
        self.tables.get().is_some()
    }

    #[inline(always)]
    pub(crate) fn enable_sharing(&self) {
        self.sharing_enabled.store(true, Ordering::Relaxed);
    }

    #[inline(always)]
    pub(crate) fn is_sharing_enabled(&self) -> bool {
        self.sharing_enabled.load(Ordering::Relaxed)
    }

    #[inline]
    pub(crate) fn reset_all(&mut self) {
        // Short-circuit when no L2 tables were ever allocated (0 B churn on unshared /
        // incremental single-threaded sessions) and preserve `sharing_enabled` across
        // rollbacks and per-theorem `set_decl_kind` upgrades.
        if self.tables.get().is_some() {
            self.tables = OnceLock::new();
        }
    }

    #[inline]
    fn tables_or_init(&self) -> &SharedCodeTables {
        self.tables.get_or_init(SharedCodeTables::new_boxed)
    }

    #[inline]
    fn get_locked<T>(
        dir: &[OnceLock<LockPage<T>>; MAX_DECL_PAGES],
        decl_ix: usize,
    ) -> Option<&Option<Box<T>>> {
        let p = decl_ix >> DECL_PAGE_BITS;
        if p >= MAX_DECL_PAGES {
            return None;
        }
        dir[p].get()?[decl_ix & (DECL_PAGE_LEN - 1)].get()
    }

    #[cold]
    #[inline(never)]
    fn set_locked<T>(
        dir: &[OnceLock<LockPage<T>>; MAX_DECL_PAGES],
        decl_ix: usize,
        val: Option<T>,
    ) -> Option<&Option<Box<T>>> {
        let p = decl_ix >> DECL_PAGE_BITS;
        if p >= MAX_DECL_PAGES {
            return None;
        }
        let page = dir[p].get_or_init(alloc_lock_page);
        let cell = &page[decl_ix & (DECL_PAGE_LEN - 1)];
        let _ = cell.set(val.map(Box::new));
        cell.get()
    }

    /// Increment 8-bit global hotness counter (`< thresh`) via CAS; returns `true` exclusively
    /// to the single worker thread that transitions `cur -> u8::MAX` (claiming compilation).
    #[inline]
    fn bump_and_claim(
        dir: &[OnceLock<HitsPage>; MAX_DECL_PAGES],
        decl_ix: usize,
        thresh: u8,
    ) -> bool {
        let p = decl_ix >> DECL_PAGE_BITS;
        if p >= MAX_DECL_PAGES {
            return false;
        }
        let page = dir[p].get_or_init(alloc_hits_page);
        let cell = &page[decl_ix & (DECL_PAGE_LEN - 1)];
        let mut cur = cell.load(Ordering::Relaxed);
        loop {
            if cur == u8::MAX {
                return false;
            }
            let next = cur + 1;
            let target = if next >= thresh { u8::MAX } else { next };
            match cell.compare_exchange_weak(cur, target, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => return target == u8::MAX,
                Err(actual) => cur = actual,
            }
        }
    }

    #[inline]
    pub(crate) fn get_def_plan(&self, decl_ix: usize) -> Option<&Option<Box<SharedPlan>>> {
        Self::get_locked(&self.tables.get()?.def_plans, decl_ix)
    }

    #[inline]
    pub(crate) fn bump_or_claim_def(&self, decl_ix: usize, thresh: u8) -> bool {
        Self::bump_and_claim(&self.tables_or_init().def_hits, decl_ix, thresh)
    }

    #[inline]
    pub(crate) fn publish_def_plan(
        &self,
        decl_ix: usize,
        plan: Option<SharedPlan>,
    ) -> Option<&Option<Box<SharedPlan>>> {
        Self::set_locked(&self.tables_or_init().def_plans, decl_ix, plan)
    }

    #[inline]
    pub(crate) fn get_ret_plan(&self, decl_ix: usize) -> Option<&Option<Box<SharedPlan>>> {
        Self::get_locked(&self.tables.get()?.ret_plans, decl_ix)
    }

    #[inline]
    pub(crate) fn bump_or_claim_ret(&self, decl_ix: usize, thresh: u8) -> bool {
        Self::bump_and_claim(&self.tables_or_init().ret_hits, decl_ix, thresh)
    }

    #[inline]
    pub(crate) fn publish_ret_plan(
        &self,
        decl_ix: usize,
        plan: Option<SharedPlan>,
    ) -> Option<&Option<Box<SharedPlan>>> {
        Self::set_locked(&self.tables_or_init().ret_plans, decl_ix, plan)
    }

    #[inline]
    pub(crate) fn get_cases_plan(&self, decl_ix: usize) -> Option<&Option<Box<SharedCases>>> {
        Self::get_locked(&self.tables.get()?.cases_plans, decl_ix)
    }

    #[inline]
    pub(crate) fn bump_or_claim_cases(&self, decl_ix: usize, thresh: u8) -> bool {
        Self::bump_and_claim(&self.tables_or_init().cases_hits, decl_ix, thresh)
    }

    #[inline]
    pub(crate) fn publish_cases_plan(
        &self,
        decl_ix: usize,
        plan: Option<SharedCases>,
    ) -> Option<&Option<Box<SharedCases>>> {
        Self::set_locked(&self.tables_or_init().cases_plans, decl_ix, plan)
    }

    #[inline]
    pub(crate) fn get_tele(&self, decl_ix: usize) -> Option<&Option<Box<SharedTeleData>>> {
        Self::get_locked(&self.tables.get()?.tele_base, decl_ix)
    }

    #[inline]
    pub(crate) fn publish_tele(&self, decl_ix: usize, tele: Option<SharedTeleData>) {
        let _ = Self::set_locked(&self.tables_or_init().tele_base, decl_ix, tele);
    }

    #[inline]
    pub(crate) fn get_tele_promo(&self, decl_ix: usize) -> Option<&Option<Box<SharedTelePromo>>> {
        Self::get_locked(&self.tables.get()?.tele_promo, decl_ix)
    }

    #[inline]
    pub(crate) fn bump_or_claim_tele_promo(&self, decl_ix: usize, thresh: u8) -> bool {
        Self::bump_and_claim(&self.tables_or_init().tele_promo_hits, decl_ix, thresh)
    }

    #[inline]
    pub(crate) fn publish_tele_promo(&self, decl_ix: usize, promo: Option<SharedTelePromo>) {
        let _ = Self::set_locked(&self.tables_or_init().tele_promo, decl_ix, promo);
    }
}

/// Worker-local L1 flat contiguous bytecode mirror & Ring 1 direct-mapped caches
/// (`0` atomics, `0` `OnceLock` on hot hits; stored inline inside `Heap`, zero-sized under
/// `--no-default-features --features minimal-tcb`).
pub(crate) struct WorkerAccelCache {
    /// L2-resident 384 KiB direct-mapped `(def_name, field_idx, args_len, sname)` cache for
    /// `try_lazy_proj_def_chain` (immutable per `ProgramView`; cleared on program invalidation).
    pub(crate) proj_def_cache: Option<Box<[ProjDefCacheSlot; PROJ_DEF_LEN]>>,
    /// Lazily allocated 1 MiB (128 KiB on wasm32) direct-mapped checked leading-prefix cache
    /// for `all_binders_fast`.
    pub(crate) fast_prefix_cache: Option<Box<[FastPrefixSlot; FAST_PREFIX_LEN]>>,
    /// Lazily allocated 2 MiB (256 KiB on wasm32) direct-mapped checked leading-prefix cache
    /// for `!all_binders_fast`.
    pub(crate) slow_prefix_cache: Option<Box<[SlowPrefixSlot; SLOW_PREFIX_LEN]>>,
    /// Lazily allocated 256 KiB (64 KiB on wasm32) direct-mapped value-level projection-step
    /// cache (`reduce_proj_chain_step`).
    pub(crate) proj_step_cache: Option<Box<[ProjStepSlot; PROJ_STEP_LEN]>>,
    /// Lazily allocated 64 KiB (16 KiB on wasm32) direct-mapped `f -> ret_ty` cache for
    /// argument-independent telescope return types (`Sort(u)` / polymorphic `Const`).
    pub(crate) head_ret_cache: Option<Box<[(V, V); HEAD_RET_LEN]>>,
    pub(crate) evp: EvpCache,
    pub(crate) prefix_gen: u16,

    pub(crate) by_def: Vec<u16>,
    pub(crate) def_hits_local: Vec<u8>,
    pub(crate) by_ret: Vec<u16>,
    pub(crate) ret_hits_local: Vec<u8>,
    pub(crate) plan_hdrs: Vec<PlanHeader>,
    pub(crate) plan_ops: Vec<PlanOp>,
    pub(crate) plan_operands: Vec<u8>,

    pub(crate) by_cases: Vec<u16>,
    pub(crate) cases_hits_local: Vec<u8>,
    pub(crate) cases_hdrs: Vec<CasesHeader>,
    pub(crate) cases_rules: Vec<CasesRule>,
    /// Reusable unified register file for non-reentrant `exec_plan_args`:
    /// `plan_regs[0..arity]` holds call arguments and `plan_regs[arity..arity + op_count]`
    /// holds op outputs (power-of-two length `128 >= MAX_PLAN_ARITY + MAX_PLAN_OPS` enables
    /// branchless `& 127` zero-bounds-check reads with zero stack zero-init / `vzeroupper`).
    pub(crate) plan_regs: [crate::V; 128],
}

impl Default for WorkerAccelCache {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkerAccelCache {
    pub(crate) const DEFAULT_EVP_BITS: u32 = EvpCache::DEFAULT_BITS;

    pub(crate) fn new() -> Self {
        Self::with_evp_bits(Self::DEFAULT_EVP_BITS)
    }

    pub(crate) fn with_evp_bits(evp_target_bits: u32) -> Self {
        Self {
            proj_def_cache: None,
            fast_prefix_cache: None,
            slow_prefix_cache: None,
            proj_step_cache: None,
            head_ret_cache: None,
            evp: EvpCache::with_bits(evp_target_bits),
            prefix_gen: 1,
            by_def: Vec::new(),
            def_hits_local: Vec::new(),
            by_ret: Vec::new(),
            ret_hits_local: Vec::new(),
            plan_hdrs: vec![PlanHeader::default()],
            plan_ops: Vec::new(),
            plan_operands: Vec::new(),
            by_cases: Vec::new(),
            cases_hits_local: Vec::new(),
            cases_hdrs: vec![CasesHeader::default()],
            cases_rules: Vec::new(),
            plan_regs: [0; 128],
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_proj_def_cache() -> Box<[ProjDefCacheSlot; PROJ_DEF_LEN]> {
        vec![ProjDefCacheSlot::default(); PROJ_DEF_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed proj_def_cache size")
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_fast_prefix_cache() -> Box<[FastPrefixSlot; FAST_PREFIX_LEN]> {
        vec![FastPrefixSlot::default(); FAST_PREFIX_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed fast_prefix_cache size")
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_slow_prefix_cache() -> Box<[SlowPrefixSlot; SLOW_PREFIX_LEN]> {
        vec![SlowPrefixSlot::default(); SLOW_PREFIX_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed slow_prefix_cache size")
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_head_ret_cache() -> Box<[(V, V); HEAD_RET_LEN]> {
        vec![(0, 0); HEAD_RET_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed head_ret_cache size")
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_proj_step_cache() -> Box<[ProjStepSlot; PROJ_STEP_LEN]> {
        vec![ProjStepSlot::default(); PROJ_STEP_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed proj_step_cache size")
    }

    /// O(1) generation bump invalidating `fast_prefix_cache`, `slow_prefix_cache`, and
    /// `proj_step_cache` (clearing slots only on `u16::MAX` wraparound).
    #[inline]
    pub(crate) fn invalidate_prefix_caches(&mut self) {
        if self.fast_prefix_cache.is_some()
            || self.slow_prefix_cache.is_some()
            || self.proj_step_cache.is_some()
        {
            if self.prefix_gen == u16::MAX {
                if let Some(c) = self.fast_prefix_cache.as_deref_mut() {
                    c.fill(FastPrefixSlot::default());
                }
                if let Some(c) = self.slow_prefix_cache.as_deref_mut() {
                    c.fill(SlowPrefixSlot::default());
                }
                if let Some(c) = self.proj_step_cache.as_deref_mut() {
                    c.fill(ProjStepSlot::default());
                }
                self.prefix_gen = 1;
            } else {
                self.prefix_gen += 1;
            }
        }
    }

    #[inline]
    pub(crate) fn clear_evp(&mut self) {
        self.evp.clear();
    }

    /// Invalidate all `Val`-session-scoped caches (`head_ret_cache`, prefix/proj-step caches,
    /// and `evp`) while keeping warm backing storage and program-immutable `proj_def_cache`
    /// and `PlanVm`/`CasesVm` tables intact.
    #[inline]
    pub(crate) fn clear_ephemeral(&mut self) {
        if let Some(cache) = self.head_ret_cache.as_deref_mut() {
            cache.fill((0, 0));
        }
        self.invalidate_prefix_caches();
        self.evp.clear();
    }

    /// Release all 5 direct-mapped cache allocations and `evp` storage on program invalidation
    /// or daemon reuse reset (`prefix_gen` reset to `1`).
    pub(crate) fn drop_storage(&mut self) {
        self.proj_def_cache = None;
        self.fast_prefix_cache = None;
        self.slow_prefix_cache = None;
        self.proj_step_cache = None;
        self.head_ret_cache = None;
        self.prefix_gen = 1;
        self.evp.drop_storage();
    }

    /// Spike reset during `Heap::clear()`: drops all 5 direct-mapped caches + `evp` storage
    /// (preserving `evp_target_bits`) while retaining compiled `PlanVm`/`CasesVm` tables.
    pub(crate) fn drop_caches_keep_plans(&mut self, evp_target_bits: u32) {
        self.proj_def_cache = None;
        self.fast_prefix_cache = None;
        self.slow_prefix_cache = None;
        self.proj_step_cache = None;
        self.head_ret_cache = None;
        self.prefix_gen = 1;
        self.evp = EvpCache::with_bits(evp_target_bits);
    }

    /// Spike reset during `Heap::clear_for_wave_reuse()`: drops ephemeral `Val`-keyed caches
    /// while retaining durable declaration-keyed `proj_def_cache` and `PlanVm`/`CasesVm` tables.
    pub(crate) fn drop_ephemeral_keep_durable(&mut self, evp_target_bits: u32) {
        self.fast_prefix_cache = None;
        self.slow_prefix_cache = None;
        self.proj_step_cache = None;
        self.head_ret_cache = None;
        self.prefix_gen = 1;
        self.evp = EvpCache::with_bits(evp_target_bits);
    }

    pub(crate) fn clear_plans(&mut self) {
        self.by_def.clear();
        if self.by_def.capacity() > 8_192 {
            self.by_def.shrink_to(256);
        }
        self.def_hits_local.clear();
        if self.def_hits_local.capacity() > 8_192 {
            self.def_hits_local.shrink_to(256);
        }
        self.by_ret.clear();
        if self.by_ret.capacity() > 8_192 {
            self.by_ret.shrink_to(256);
        }
        self.ret_hits_local.clear();
        if self.ret_hits_local.capacity() > 8_192 {
            self.ret_hits_local.shrink_to(256);
        }
        self.plan_hdrs.truncate(1);
        if self.plan_hdrs.capacity() > 4_096 {
            self.plan_hdrs.shrink_to(256);
        }
        self.plan_ops.clear();
        if self.plan_ops.capacity() > 16_384 {
            self.plan_ops.shrink_to(1_024);
        }
        self.plan_operands.clear();
        if self.plan_operands.capacity() > 8_192 {
            self.plan_operands.shrink_to(512);
        }
        self.by_cases.clear();
        if self.by_cases.capacity() > 8_192 {
            self.by_cases.shrink_to(256);
        }
        self.cases_hits_local.clear();
        if self.cases_hits_local.capacity() > 8_192 {
            self.cases_hits_local.shrink_to(256);
        }
        self.cases_hdrs.truncate(1);
        if self.cases_hdrs.capacity() > 2_048 {
            self.cases_hdrs.shrink_to(128);
        }
        self.cases_rules.clear();
        if self.cases_rules.capacity() > 8_192 {
            self.cases_rules.shrink_to(512);
        }
    }

    #[inline(always)]
    pub(crate) fn lookup_def(&self, decl_ix: usize) -> u16 {
        self.by_def.get(decl_ix).copied().unwrap_or(0)
    }

    #[inline(always)]
    pub(crate) fn lookup_ret(&self, decl_ix: usize) -> u16 {
        self.by_ret.get(decl_ix).copied().unwrap_or(0)
    }

    #[inline(always)]
    pub(crate) fn lookup_cases(&self, decl_ix: usize) -> u16 {
        self.by_cases.get(decl_ix).copied().unwrap_or(0)
    }

    /// Import an L2 `SharedPlan` into this worker's L1 contiguous `plan_ops` / `plan_operands`,
    /// returning the local `plan_id >= 1` (`PLAN_CANNOT` on overflow).
    #[cold]
    #[inline(never)]
    pub(crate) fn import_shared_plan(&mut self, sp: &SharedPlan) -> u16 {
        if self.plan_hdrs.len() >= (PLAN_CANNOT as usize - 1) {
            return PLAN_CANNOT;
        }
        let opnd_base = match u32::try_from(self.plan_operands.len()) {
            Ok(o) => o,
            Err(_) => return PLAN_CANNOT,
        };
        self.plan_operands.extend_from_slice(&sp.operands);
        let ops_base = match u32::try_from(self.plan_ops.len()) {
            Ok(o) => o,
            Err(_) => return PLAN_CANNOT,
        };
        for &op in &sp.ops {
            let mut local_op = op;
            if local_op.uses_operand_offset() {
                local_op.c += opnd_base;
            }
            self.plan_ops.push(local_op);
        }
        let local_id = self.plan_hdrs.len() as u16;
        let mut hdr = sp.hdr;
        hdr.op_start = ops_base;
        self.plan_hdrs.push(hdr);
        local_id
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn import_shared_cases(&mut self, sc: &SharedCases) -> u16 {
        if self.cases_hdrs.len() >= (PLAN_CANNOT as usize - 1) {
            return PLAN_CANNOT;
        }
        let rule_base = match u32::try_from(self.cases_rules.len()) {
            Ok(o) => o,
            Err(_) => return PLAN_CANNOT,
        };
        self.cases_rules.extend_from_slice(&sc.rules);
        let local_id = self.cases_hdrs.len() as u16;
        let mut hdr = sc.hdr;
        hdr.rule_start = rule_base;
        self.cases_hdrs.push(hdr);
        local_id
    }
}
