//! Unified persistent `Val`-domain heap, 16-byte `Memo` table, and tiered retention limits.

use num_bigint::BigUint;
use rustc_hash::{FxHashMap as Map, FxHashSet as Set};

use crate::capture::Captures;
use crate::copies::CopyCache;
use crate::index::{DenseIndex, EqCache, EvpCache, SparseIndex, ValueCache};
use crate::level::{Levels, U};
use crate::source::{List, Name, E};
use crate::telescope::TelescopeTable;
use crate::{Env, ABS, MAX_HEAP_ENVS, MAX_HEAP_VALS, V};

/// Either a delayed source closure `Scope(body_src_e, env)` (`0 & ABS == 0`),
/// or a checked value abstracted over a local `Scope(ABS | local_v, body_v)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Scope(pub(crate) u32, pub(crate) u32);

/// Unified hash-consed kernel value node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Val {
    Sort(U),
    Local(u32, V),
    Const(Name, List),
    App(V, u32, u32),
    Pi(V, Scope),
    Lam(V, Scope),
    Let(V, V, V),
    Proj(Name, u32, V),
    Small(u64),
    Big(u32),
    Str(u32),
    /// ByteArray literal value: `(i & ABS) == 0` indexes `ProgramView::byte_arrays[i]`,
    /// `(i & ABS) != 0` aliases `ProgramView::strings[i & !ABS].as_bytes()` (from `String.toByteArray` / `proj% String 0`).
    Bytes(u32),
}

const _: () = assert!(std::mem::size_of::<Val>() == 16);

/// Cache-line-aligned 64-byte (`shl $6`, zero `imul $0x2c`, zero line splits) 8-slot lexical
/// environment block with 8-step ancestor skip & `pad` cache:
/// - `slots[0..8]` cache `BVar(0)..BVar(7)` inline (`0` = past root) for zero-hop `slot(0..8)`
///   and single-load 8-wide `evp` variable extraction (`m < 256`).
/// - `out[0..4]` cache `outer(self, 1..=4)` and `out8` caches `outer(self, 8)` (self on root),
///   giving O(1) `outer(1..=4)` and 8-step hops for deep `BVar(8+)` lookups.
/// - `pad` caches `push(self, 1)` directly without polluting `push_cache` or `Heap::eids`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Binding {
    pub(crate) slots: [V; 8],
    pub(crate) out: [Env; 4],
    pub(crate) out8: Env,
    pub(crate) pad: Env,
    pub(crate) sub: u32,
    pub(crate) top: u32,
}

const _: () = assert!(std::mem::size_of::<Binding>() == 64);

impl Binding {
    #[inline(always)]
    pub(crate) fn parent(self) -> Env {
        self.out[0]
    }
}

/// Zero-hash flat 16-byte per-value memoization slot indexed directly by `V`,
/// co-locating `top` with `ty`/`step`/`wh` in one cache-line-aligned Vec (4 slots per 64B line).
///
/// `step` merges `core` and `delta` via the `ABS` bit (`1 << 31`):
/// - `step == 0`: neither `core` nor `delta` is cached.
/// - `(step & ABS) == 0` (`step != 0`): `core(v) == step`, `delta(v)` uncached.
/// - `(step & ABS) != 0`: `v` is `Def`/`Thm`-headed (so `core(v) == v` identically),
///   and `delta(v) == step & !ABS`.
///
/// `wh` caches weak-head normal form and encodes K/compute/non-`All` impurity in bit 31 (`ABS`):
/// - `wh == 0`: uncached.
/// - `(wh & ABS) == 0` (`wh != 0`): pure WHNF `wh` (already unioned into `uf_parent` if `wh != v`).
/// - `(wh & ABS) != 0`: impure WHNF `wh & !ABS` (must propagate `whnf_used_k`/`eq_impure` on hit).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Memo {
    pub(crate) ty: V,
    pub(crate) step: V,
    pub(crate) wh: V,
    pub(crate) top: u32,
}

const _: () = assert!(std::mem::size_of::<Memo>() == 16);

impl Memo {
    #[inline(always)]
    pub(crate) fn core(self, self_v: V) -> V {
        if (self.step & ABS) != 0 {
            self_v
        } else {
            self.step
        }
    }

    #[inline(always)]
    pub(crate) fn delta(self) -> V {
        if (self.step & ABS) != 0 {
            self.step & !ABS
        } else {
            0
        }
    }

    #[inline(always)]
    pub(crate) fn set_core(&mut self, v: V) {
        if (self.step & ABS) == 0 {
            self.step = v;
        }
    }

    #[inline(always)]
    pub(crate) fn set_delta(&mut self, v: V) {
        debug_assert!(v != 0 && (v & ABS) == 0);
        self.step = v | ABS;
    }

    #[inline(always)]
    pub(crate) fn wh_raw(self) -> V {
        self.wh
    }

    #[inline(always)]
    pub(crate) fn set_wh_pure(&mut self, v: V) {
        debug_assert!(v != 0 && (v & ABS) == 0);
        self.wh = v;
    }

    #[inline(always)]
    pub(crate) fn set_wh_impure(&mut self, v: V) {
        debug_assert!(v != 0 && (v & ABS) == 0);
        self.wh = v | ABS;
    }

    #[inline(always)]
    pub(crate) fn set_wh_maybe_impure(&mut self, owner: V, v: V) {
        debug_assert!(v != 0 && (v & ABS) == 0);
        self.wh = if v != owner { v | ABS } else { v };
    }
}

/// Unified 32-byte value + memoization entry (`#[repr(C)]`, exact power-of-two stride `shl $5`,
/// two entries per 64B cache line, 0 extra bytes vs separate `Vec<Val>` + `Vec<Memo>`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValEntry {
    pub(crate) val: Val,
    pub(crate) memo: Memo,
}

const _: () = assert!(std::mem::size_of::<ValEntry>() == 32);

pub(crate) const MAX_CHECKED_BINDERS: usize = 65_536;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) const PUSH_CACHE_BITS: u32 = 17;
#[cfg(target_arch = "wasm32")]
pub(crate) const PUSH_CACHE_BITS: u32 = 13;
pub(crate) const PUSH_CACHE_LEN: usize = 1 << PUSH_CACHE_BITS;
pub(crate) const ROOT_CACHE_BITS: u32 = 15;
pub(crate) const ROOT_CACHE_LEN: usize = 1 << ROOT_CACHE_BITS;
pub(crate) const EIGEN_CACHE_BITS: u32 = 12;
pub(crate) const EIGEN_CACHE_LEN: usize = 1 << EIGEN_CACHE_BITS;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const CONST_CACHE_BITS: u32 = 14;
#[cfg(target_arch = "wasm32")]
pub(crate) const CONST_CACHE_BITS: u32 = 12;
pub(crate) const CONST_CACHE_LEN: usize = 1 << CONST_CACHE_BITS;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const CONST_EVAL_BITS: u32 = 15;
#[cfg(target_arch = "wasm32")]
pub(crate) const CONST_EVAL_BITS: u32 = 12;
pub(crate) const CONST_EVAL_LEN: usize = 1 << CONST_EVAL_BITS;

/// 16-byte direct-mapped canonical `(SrcExpr::raw, sub) -> Val::Const` evaluation cache slot
/// bypassing the 64 MiB `ValueCache` for uninterned `TAG_CONST` `SrcExpr` nodes.
/// `sub == u32::MAX` denotes an empty slot (all valid `Env::sub` IDs are `< ABS`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConstEvalSlot {
    pub(crate) key0: u64,
    pub(crate) sub: u32,
    pub(crate) val: V,
}

impl Default for ConstEvalSlot {
    #[inline(always)]
    fn default() -> Self {
        Self {
            key0: 0,
            sub: u32::MAX,
            val: 0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<ConstEvalSlot>() == 16);
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const REG1_CACHE_BITS: u32 = 16;
#[cfg(target_arch = "wasm32")]
pub(crate) const REG1_CACHE_BITS: u32 = 12;
pub(crate) const REG1_CACHE_LEN: usize = 1 << REG1_CACHE_BITS;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const REG2_CACHE_BITS: u32 = 16;
#[cfg(target_arch = "wasm32")]
pub(crate) const REG2_CACHE_BITS: u32 = 12;
pub(crate) const REG2_CACHE_LEN: usize = 1 << REG2_CACHE_BITS;

/// 16-byte direct-mapped binary application interning slot for `Check::reg2`.
/// `f == 0` denotes an empty slot (all valid `Val` IDs are `>= 1`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Reg2Slot {
    pub(crate) f: V,
    pub(crate) x0: V,
    pub(crate) x1: V,
    pub(crate) v: V,
}

const _: () = assert!(std::mem::size_of::<Reg2Slot>() == 16);

#[cfg(not(target_arch = "wasm32"))]
pub(crate) const REG36_CACHE_BITS: u32 = 16;
#[cfg(target_arch = "wasm32")]
pub(crate) const REG36_CACHE_BITS: u32 = 12;
pub(crate) const REG36_CACHE_LEN: usize = 1 << REG36_CACHE_BITS;

/// 32-byte direct-mapped 3..=6-argument application interning slot for `Check::reg_fixed::<3..=6>`.
/// `f == 0` denotes an empty slot; unused trailing `xs[N..6]` are `0` (all valid `Val` IDs are `>= 1`),
/// uniquely distinguishing arities 3, 4, 5, and 6 with zero tag/padding bytes.
#[repr(C, align(32))]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Reg36Slot {
    pub(crate) f: V,
    pub(crate) xs: [V; 6],
    pub(crate) v: V,
}

const _: () = assert!(std::mem::size_of::<Reg36Slot>() == 32);

#[cfg(not(target_arch = "wasm32"))]
pub(crate) const REG78_CACHE_BITS_LARGE: u32 = 14;
pub(crate) const REG78_CACHE_BITS_SMALL: u32 = 12;

/// 40-byte direct-mapped 7..=8-argument application interning slot for `Check::reg_fixed::<7..=8>`.
/// `f == 0` denotes an empty slot; unused `xs[7] == 0` for arity 7 (all valid `Val` IDs are `>= 1`),
/// uniquely distinguishing arities 7 and 8 with zero tag bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Reg78Slot {
    pub(crate) f: V,
    pub(crate) v: V,
    pub(crate) xs: [V; 8],
}

const _: () = assert!(std::mem::size_of::<Reg78Slot>() == 40);

/// Tiered lazily-allocated direct-mapped cache for 7..=8-argument `Val::App` interning
/// (`16,384` slots = `640 KiB` for `1..=4` workers on native; `4,096` slots = `160 KiB` for
/// `workers >= 5`, tight session budgets, or `wasm32`).
pub(crate) struct Reg78Cache {
    slots: Box<[Reg78Slot]>,
    shift: u32,
    bits: u32,
}

impl Reg78Cache {
    #[inline]
    pub(crate) fn with_bits(bits: u32) -> Self {
        debug_assert!((1..=31).contains(&bits));
        Self {
            slots: Box::new([]),
            shift: 32 - bits,
            bits,
        }
    }

    #[inline(always)]
    pub(crate) fn shift(&self) -> u32 {
        self.shift
    }

    #[inline(always)]
    pub(crate) fn get(&self, idx: usize) -> Option<&Reg78Slot> {
        self.slots.get(idx)
    }

    #[cfg(test)]
    pub(crate) fn is_allocated(&self) -> bool {
        !self.slots.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub(crate) fn put(&mut self, idx: usize, slot: Reg78Slot) {
        if self.slots.is_empty() {
            self.alloc();
        }
        self.slots[idx] = slot;
    }

    #[cold]
    #[inline(never)]
    fn alloc(&mut self) {
        self.slots = vec![Reg78Slot::default(); 1usize << self.bits].into_boxed_slice();
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        if !self.slots.is_empty() {
            self.slots.fill(Reg78Slot::default());
        }
    }

    #[inline]
    pub(crate) fn drop_storage(&mut self) {
        if !self.slots.is_empty() {
            self.slots = Box::new([]);
        }
    }
}

#[inline]
fn reg78_bits_for_tier(val_limit: usize) -> u32 {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = val_limit;
        REG78_CACHE_BITS_SMALL
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        if val_limit >= MODERATE_PARALLEL_HEAP_VAL_LIMIT {
            REG78_CACHE_BITS_LARGE
        } else {
            REG78_CACHE_BITS_SMALL
        }
    }
}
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
/// 16-byte exact open-addressing substitution memo slot `(v, local, arg) -> res`.
/// `v == 0` denotes an empty slot (all valid `Val` IDs are `>= 1`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ReplaceSlot {
    pub(crate) v: V,
    pub(crate) local: V,
    pub(crate) arg: V,
    pub(crate) res: V,
}

const _: () = assert!(std::mem::size_of::<ReplaceSlot>() == 16);

/// Compact, 100% exact open-addressing substitution memo table replacing
/// `FxHashMap<(V, V, V), V>`. Guarantees zero evictions (`O(V)` worst-case DAG
/// complexity on `con-leche` and adversarial DAGs) with single 2-mul hashing,
/// 4 slots per 64B cache line, and zero `hashbrown` control-byte indirection.
#[derive(Default)]
pub(crate) struct ReplaceTable {
    slots: Vec<ReplaceSlot>,
    len: usize,
    grow_at: usize,
    mask: usize,
}

impl ReplaceTable {
    const MIN_CAP: usize = 4_096;

    #[inline(always)]
    fn hash(v: V, local: V, arg: V) -> usize {
        let h0 = (u64::from(v) | (u64::from(local) << 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (((h0 ^ u64::from(arg)).wrapping_mul(0x9e37_79b9_7f4a_7c15)) >> 32) as usize
    }

    #[inline(always)]
    fn threshold(cap: usize) -> usize {
        if cap < 65_536 {
            cap / 2
        } else {
            (cap / 4) * 3
        }
    }

    #[inline(always)]
    pub(crate) fn capacity(&self) -> usize {
        self.slots.len()
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        if self.len != 0 {
            self.slots.fill(ReplaceSlot::default());
            self.len = 0;
        }
    }

    #[cold]
    #[inline(never)]
    fn rehash(&mut self, new_cap: usize) {
        let cap = new_cap.max(Self::MIN_CAP).next_power_of_two();
        let mask = cap - 1;
        let mut next = vec![ReplaceSlot::default(); cap];
        for s in &self.slots {
            if s.v == 0 {
                continue;
            }
            let mut idx = Self::hash(s.v, s.local, s.arg) & mask;
            while next[idx].v != 0 {
                idx = (idx + 1) & mask;
            }
            next[idx] = *s;
        }
        self.slots = next;
        self.mask = mask;
        self.grow_at = Self::threshold(cap);
    }

    #[cfg(test)]
    pub(crate) fn reserve(&mut self, additional: usize) {
        let need = self.len.saturating_add(additional);
        if need > self.grow_at {
            let cap = need
                .saturating_mul(2)
                .max(Self::MIN_CAP)
                .next_power_of_two();
            self.rehash(cap);
        }
    }

    #[inline(always)]
    pub(crate) fn get(&self, v: V, local: V, arg: V) -> V {
        if self.len == 0 {
            return 0;
        }
        let mask = self.mask;
        let slots = self.slots.as_slice();
        let mut idx = Self::hash(v, local, arg) & mask;
        loop {
            let s = slots[idx];
            if s.v == 0 {
                return 0;
            }
            if s.v == v && s.local == local && s.arg == arg {
                return s.res;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline(always)]
    pub(crate) fn insert(&mut self, key: (V, V, V), res: V) {
        let (v, local, arg) = key;
        debug_assert!(v != 0 && res != 0);
        if self.len >= self.grow_at {
            let next_cap = if self.slots.is_empty() {
                Self::MIN_CAP
            } else {
                self.slots.len() * 2
            };
            self.rehash(next_cap);
        }
        let mask = self.mask;
        let slots = self.slots.as_mut_slice();
        let mut idx = Self::hash(v, local, arg) & mask;
        loop {
            let s = &mut slots[idx];
            if s.v == 0 {
                *s = ReplaceSlot { v, local, arg, res };
                self.len += 1;
                return;
            }
            if s.v == v && s.local == local && s.arg == arg {
                s.res = res;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }
}

/// 16-byte direct-mapped value-level projection step cache for `reduce_proj_chain_step`
/// (`(base, sname, field_idx) -> result` under `TransparencyMode::All && !allow_partials`,
/// pure `!whnf_used_k`). Generation-tagged via `Heap::prefix_gen` (high 16 bits of `fidx_gen`)
/// for O(1) invalidation on `Heap::clear()`.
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

/// 64-byte (1 cache line) direct-mapped checked leading-prefix entry for `infer_app_v::<true>`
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
#[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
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

#[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
pub(crate) const PROJ_DEF_BF_KNOWN_BIT: u32 = 1 << 29;
#[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
pub(crate) const PROJ_DEF_BF_BIT: u32 = 1 << 30;
#[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
pub(crate) const PROJ_DEF_EXTRA_BIT: u32 = 1 << 31;
#[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
pub(crate) const PROJ_DEF_PEELED_MASK: u32 = (1 << 24) - 1;

pub(crate) enum EvalFrame {
    App {
        e: E,
        key: Env,
        env: Env,
        start: usize,
        next: usize,
    },
    Lam {
        e: E,
        key: Env,
        env: Env,
        body: E,
    },
    Pi {
        e: E,
        key: Env,
        env: Env,
        body: E,
    },
    LetTy {
        e: E,
        key: Env,
        env: Env,
        val_e: E,
        body_e: E,
    },
    LetVal {
        e: E,
        key: Env,
        env: Env,
        ty_v: V,
        body_e: E,
    },
    LetBody {
        e: E,
        key: Env,
        ty_v: V,
        val_v: V,
    },
    Proj {
        e: E,
        key: Env,
        name: Name,
        idx: u32,
    },
}

#[derive(Default)]
pub(crate) struct EvalScratch {
    pub(crate) stack: Vec<EvalFrame>,
    pub(crate) calls: Vec<u32>,
}

// Concurrency-tiered `Heap` retention limits strictly decoupled from the 75% `DenseIndex`/`Index`
// grow threshold (`limit * 4 < table_cap * 3`) so neither `ids` nor `eids` ever doubles mid-cycle
// and then gets dropped by `clear_and_shrink`, eliminating `munmap/mmap` thrashing while keeping
// `ValueCache` at its monomorphic, zero-dispatch L3-friendly 18-bit (`6 MiB`) backing array.
//
// Tier 1 (Default / daemon `V2Session` / `workers > 8` / `wasm32`): keeps `val`/`memo`/`uf_parent`
// in 524K buffers and `ids`/`eids` at 1M (`8 MiB` each; 75% grow threshold = `786_432`).
pub(crate) const DEFAULT_HEAP_VAL_LIMIT: usize = 520_000;
pub(crate) const DEFAULT_HEAP_ENV_LIMIT: usize = 750_000;
const DEFAULT_HEAP_TABLE_CAP: usize = 1_048_576;

// Tier 2b (Wide parallel `5..=8` workers, e.g. `-j 8` Arena/workstation): keeps `val`/`memo`/
// `uf_parent`/`env` at `1.04M` (`< 2^20`, half of Tier 2 so `8 * 1.04M == 4 * 2.08M == 8.32M`
// constant total working set across `-j 1`, `-j 4`, and `-j 8`) and `ids`/`eids` at 2M (`16 MiB`
// each; 75% grow threshold = `1_572_864`), eliminating the 4× Heap / 32× EvpCache+CopyCache cliff
// at `-j 8` while preserving low ~3.5 GiB RSS and adding ~0 MiB on small corpora via lazy growth.
pub(crate) const WIDE_PARALLEL_HEAP_VAL_LIMIT: usize = 1_040_000;
const WIDE_PARALLEL_HEAP_ENV_LIMIT: usize = 1_040_000;
const WIDE_PARALLEL_HEAP_TABLE_CAP: usize = 2_097_152;

// Tier 2 (Moderate parallel `2..=4` workers, e.g. `-j 4`): keeps `val`/`memo`/`uf_parent`/`env`
// strictly below `2^21` (`2_097_152`, zero 2x Vec doubling vs `1.5M` `env_limit`) and `ids`/`eids`
// at 4M (`32 MiB` each; 75% grow threshold = `3_145_728`), halving `-j 4` `Heap::clear()` resets
// on Mathlib while keeping Peak RSS ~3.1 GiB and adding ~0 MiB on small corpora via lazy growth.
pub(crate) const MODERATE_PARALLEL_HEAP_VAL_LIMIT: usize = 2_080_000;
const MODERATE_PARALLEL_HEAP_ENV_LIMIT: usize = 2_080_000;
const MODERATE_PARALLEL_HEAP_TABLE_CAP: usize = 4_194_304;

// Tier 3 (Single-thread native `-j 1`): owns the full L3/RAM budget; keeps `val`/`memo`/`uf_parent`
// in 8M buffers (`< 2^23`) and `ids`/`eids` at 16M (`128 MiB` each; 75% grow threshold = `12_582_912`),
// cutting Mathlib `Heap::clear()` resets in half (`-8.0 B` instr) while keeping `-j 1` Peak RSS
// at ~2.7 GiB and zero extra RSS on small/medium corpora or `-j 4`/daemon/`wasm32`.
// On `wasm32`, stays at the compact default tier to protect linear memory.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const SINGLE_THREAD_HEAP_VAL_LIMIT: usize = 8_300_000;
#[cfg(not(target_arch = "wasm32"))]
const SINGLE_THREAD_HEAP_ENV_LIMIT: usize = 11_000_000;
#[cfg(not(target_arch = "wasm32"))]
const SINGLE_THREAD_HEAP_TABLE_CAP: usize = 16_777_216;

#[cfg(target_arch = "wasm32")]
pub(crate) const SINGLE_THREAD_HEAP_VAL_LIMIT: usize = DEFAULT_HEAP_VAL_LIMIT;
#[cfg(target_arch = "wasm32")]
const SINGLE_THREAD_HEAP_ENV_LIMIT: usize = DEFAULT_HEAP_ENV_LIMIT;
#[cfg(target_arch = "wasm32")]
const SINGLE_THREAD_HEAP_TABLE_CAP: usize = DEFAULT_HEAP_TABLE_CAP;

// Compile-time zero-mid-cycle-grow & index-range invariants across all four tiers.
const _: () = {
    assert!(DEFAULT_HEAP_TABLE_CAP.is_power_of_two());
    assert!(DEFAULT_HEAP_VAL_LIMIT * 4 < DEFAULT_HEAP_TABLE_CAP * 3);
    assert!(DEFAULT_HEAP_ENV_LIMIT * 4 < DEFAULT_HEAP_TABLE_CAP * 3);
    assert!(WIDE_PARALLEL_HEAP_TABLE_CAP.is_power_of_two());
    assert!(WIDE_PARALLEL_HEAP_VAL_LIMIT * 4 < WIDE_PARALLEL_HEAP_TABLE_CAP * 3);
    assert!(WIDE_PARALLEL_HEAP_ENV_LIMIT * 4 < WIDE_PARALLEL_HEAP_TABLE_CAP * 3);
    assert!(MODERATE_PARALLEL_HEAP_TABLE_CAP.is_power_of_two());
    assert!(MODERATE_PARALLEL_HEAP_VAL_LIMIT * 4 < MODERATE_PARALLEL_HEAP_TABLE_CAP * 3);
    assert!(MODERATE_PARALLEL_HEAP_ENV_LIMIT * 4 < MODERATE_PARALLEL_HEAP_TABLE_CAP * 3);
    assert!(SINGLE_THREAD_HEAP_TABLE_CAP.is_power_of_two());
    assert!(SINGLE_THREAD_HEAP_VAL_LIMIT * 4 < SINGLE_THREAD_HEAP_TABLE_CAP * 3);
    assert!(SINGLE_THREAD_HEAP_ENV_LIMIT * 4 < SINGLE_THREAD_HEAP_TABLE_CAP * 3);
    assert!(SINGLE_THREAD_HEAP_VAL_LIMIT < EqCache::MAX_VAL as usize);
    assert!(SINGLE_THREAD_HEAP_VAL_LIMIT < MAX_HEAP_VALS);
    assert!(SINGLE_THREAD_HEAP_ENV_LIMIT < MAX_HEAP_ENVS);
};

pub(crate) struct Heap {
    pub(crate) slots: Vec<ValEntry>,
    pub(crate) args: Vec<V>,
    /// Pure-safe Union-Find parent array (`uf_parent[v] == v` for roots), parallel to `slots`.
    /// Merges proven definitional equalities under `TransparencyMode::All` for O(α(n)) transitivity
    /// and zero-fuel E-graph congruence closure.
    pub(crate) uf_parent: Vec<V>,
    pub(crate) ids: DenseIndex,
    pub(crate) env: Vec<Binding>,
    pub(crate) roots: Vec<Env>,
    pub(crate) captures: Captures,
    pub(crate) eids: SparseIndex,
    /// L3-resident direct-mapped `(env << 32 | slot) -> child_env` fast-hit cache
    /// (2 MiB / 131,072 entries on native; 128 KiB / 8,192 on wasm32, zero bounds checks)
    /// avoiding 64 MiB `eids` probes on `Check::push`.
    pub(crate) push_cache: Option<Box<[(u64, Env); PUSH_CACHE_LEN]>>,
    /// Direct-mapped `(params << 32 | us) -> root_env` cache bypassing `Levels::bind` and
    /// `Heap::roots[sub]` indirection on `Check::root`.
    pub(crate) root_cache: Option<Box<[(u64, Env); ROOT_CACHE_LEN]>>,
    /// L1/L2-resident 64 KiB direct-mapped `(local_id << 32 | domain) -> Val::Local` cache
    /// (zero bounds checks) bypassing `DenseIndex` probes on repeated `Check::eigen` allocations.
    pub(crate) eigen_cache: Option<Box<[(u64, V); EIGEN_CACHE_LEN]>>,
    /// L2-resident 256 KiB (64 KiB on wasm32) direct-mapped `(levels << 32 | name) -> Val::Const`
    /// cache bypassing large `DenseIndex` probes and `slots` chasing on repeated `Check::v_const`.
    pub(crate) const_cache: Option<Box<[(u64, V); CONST_CACHE_LEN]>>,
    /// L2-resident 512 KiB (64 KiB on wasm32) direct-mapped `(name, src_list, sub) -> Val::Const`
    /// evaluation cache bypassing the 64 MiB `ValueCache` for uninterned `TAG_CONST` `SrcExpr`s.
    pub(crate) const_eval_cache: Option<Box<[ConstEvalSlot; CONST_EVAL_LEN]>>,
    /// L2/L3-resident 1 MiB (64 KiB on wasm32) direct-mapped `(x0 << 32 | f) -> Val::App(f, [x0])`
    /// cache bypassing `DenseIndex` + `slots` + `args` triple-indirection on `Check::reg1`.
    pub(crate) reg1_cache: Option<Box<[(u64, V); REG1_CACHE_LEN]>>,
    /// L2/L3-resident 1 MiB (64 KiB on wasm32) direct-mapped `(f, x0, x1) -> Val::App(f, [x0, x1])`
    /// cache bypassing `DenseIndex` + `slots` + `args` triple-indirection on `Check::reg2`.
    pub(crate) reg2_cache: Option<Box<[Reg2Slot; REG2_CACHE_LEN]>>,
    /// L3-resident 2 MiB (128 KiB on wasm32) direct-mapped 3..=6-argument application cache
    /// for `Check::reg_fixed::<3..=6>`.
    pub(crate) reg36_cache: Option<Box<[Reg36Slot; REG36_CACHE_LEN]>>,
    /// Tiered direct-mapped 7..=8-argument application cache for `Check::reg_fixed::<7..=8>`
    /// (`640 KiB` at `-j 1..=4` native, `160 KiB` at `-j 5+` / compact / `wasm32`).
    pub(crate) reg78_cache: Reg78Cache,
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
    pub(crate) prefix_gen: u16,
    pub(crate) eval: ValueCache,
    pub(crate) evp: EvpCache,
    pub(crate) copies: CopyCache,
    pub(crate) replaced: ReplaceTable,
    /// Cold deep-binder `replace` negative memoization: tracks up to 16 hot local variables
    /// whose substitution exceeded 4,096 steps, marking values proven to lack each local.
    /// Lazily allocated (0 bytes and 0 work on ordinary declarations).
    pub(crate) replace_lacks_locals: [V; 16],
    pub(crate) replace_lacks_len: u8,
    pub(crate) replace_lacks: Vec<u16>,
    pub(crate) big: Vec<BigUint>,
    pub(crate) big_bytes: usize,
    pub(crate) equal: EqCache,
    /// Direct-mapped 384 KiB `(binder_val, checked_type, decl_limit)` cache avoiding `FxHashMap`
    /// rehashing and probe overhead in `check_binders` while preserving `AnyPlace` visibility.
    pub(crate) checked_binders: Vec<(V, V, u32)>,
    /// Memoized Lean `v4.38` (`#16896`) `is_unit_like` results (`type_val -> bool`) for
    /// recursive unit-like eta without exponential blowup on deeply nested structs.
    pub(crate) unit_like: Map<V, bool>,
    /// String literal indices already constructively verified via Tier-2 Ring 0 witness
    /// (`List.utf8Encode [Char.ofNat c_0, ...] ≡ ByteArray.mk (Array.mk [UInt8.ofNat b_0, ...])`),
    /// mapped to `min_limit_after` so out-of-order `RelatedOrder` checking preserves strict
    /// prefix visibility (`self.limit > valid_after`). Empty (zero allocation) on Tier-1 runs.
    pub(crate) verified_str_lits: Map<u32, u32>,
    pub(crate) levels: Levels,
    pub(crate) telescopes: TelescopeTable,
    pub(crate) accel_l1: crate::accel_vm::WorkerAccelCache,
    pub(crate) unique: u32,
    /// Cold lazy binder source map (`Val` -> enclosing `Lam`/`Pi` `ExprId`, `u32::MAX` if absent),
    /// kept out of hot `Memo` cache lines and only grown on `Lam`/`Pi` evaluation.
    pub(crate) memo_src: Vec<E>,
    /// Rare values whose cached `Memo::step` (`core`) reduction used K-reduction, non-Prop
    /// `struct_eta`, or non-`All` transparency. Empty on 99.9%+ of declarations so `check_core_hit`
    /// reduces to a single `is_empty()` branch instead of two `uf_find()` probes.
    pub(crate) k_impure_core: Set<V>,
    pub(crate) clear_count: u64,
    pub(crate) val_limit: usize,
    pub(crate) env_limit: usize,
    pub(crate) table_cap: usize,
    eq_bits: u32,
    eval_target_bits: u32,
    evp_target_bits: u32,
    copy_memo_bits: u32,
    copy_dedup_bits: u32,
    pub(crate) deep_eval: EvalScratch,
    /// Reusable cold spill buffer for `compare_opt` paths of length `3..32`, keeping the
    /// hot `eq_miss_opt` stack frame small and free of 256-byte `Option<[(V, V); 31]>` init.
    pub(crate) eq_path_spill: Vec<(V, V)>,
}

impl Default for Heap {
    fn default() -> Self {
        Self::new()
    }
}

impl Heap {
    pub(crate) fn new() -> Self {
        Self::with_limits(
            DEFAULT_HEAP_VAL_LIMIT,
            DEFAULT_HEAP_ENV_LIMIT,
            DEFAULT_HEAP_TABLE_CAP,
        )
    }

    #[cfg(any(test, feature = "native-io"))]
    #[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
    pub(crate) fn for_workers(workers: usize) -> Self {
        Self::for_program_workers_with_budget(0, 0, workers, 0)
    }

    #[cfg_attr(all(not(test), feature = "accel-vm"), allow(dead_code))]
    pub(crate) fn for_workers_with_budget(workers: usize, session_budget_mib: usize) -> Self {
        Self::for_program_workers_with_budget(0, 0, workers, session_budget_mib)
    }

    /// Compute first-session `(vec_vals, vec_envs, ids_bits, eids_bits)` pre-sizing once at
    /// construction time (single `init()` call, zero double-allocation). Caps `program_nodes`
    /// by `program_decls * 256` so dead-AST adversarial inputs with few declarations cannot
    /// amplify upfront worker allocations.
    fn compute_presize(
        program_nodes: usize,
        program_decls: usize,
        workers: usize,
        val_limit: usize,
        env_limit: usize,
        table_cap: usize,
    ) -> Option<(usize, usize, u32, u32)> {
        let eff_nodes = program_nodes.min(program_decls.saturating_mul(256));
        if cfg!(target_arch = "wasm32") || eff_nodes < 262_144 || !presize_enabled() {
            return None;
        }
        let per_w_nodes = eff_nodes / workers.max(1);
        let est_vals = (per_w_nodes / 3).min(val_limit);
        let est_eids = (per_w_nodes / 6).min(env_limit / 2);
        let ids_slots = est_vals
            .saturating_mul(2)
            .checked_next_power_of_two()
            .unwrap_or(table_cap)
            .min(table_cap);
        let eids_slots = est_eids
            .saturating_mul(2)
            .checked_next_power_of_two()
            .unwrap_or(table_cap)
            .min(table_cap);
        let ids_bits = ids_slots.trailing_zeros().clamp(11, 25);
        let eids_bits = eids_slots.trailing_zeros().clamp(14, 25);
        if ids_bits > 11 || eids_bits > 14 {
            let vec_vals = est_vals.clamp(4_096, 1_048_576);
            let vec_envs = est_eids.clamp(2_048, 524_288);
            Some((vec_vals, vec_envs, ids_bits, eids_bits))
        } else {
            None
        }
    }

    pub(crate) fn for_program_workers_with_budget(
        program_nodes: usize,
        program_decls: usize,
        workers: usize,
        session_budget_mib: usize,
    ) -> Self {
        let (val_limit, env_limit, table_cap, eq_bits, eval_bits, evp_bits, cm_bits, cd_bits) =
            if session_budget_mib == 0 || cfg!(target_arch = "wasm32") {
                if workers <= 1 {
                    (
                        SINGLE_THREAD_HEAP_VAL_LIMIT,
                        SINGLE_THREAD_HEAP_ENV_LIMIT,
                        SINGLE_THREAD_HEAP_TABLE_CAP,
                        EqCache::DEFAULT_BITS,
                        if cfg!(target_arch = "wasm32") { 18 } else { 22 },
                        if cfg!(target_arch = "wasm32") { 14 } else { 20 },
                        if cfg!(target_arch = "wasm32") { 14 } else { 20 },
                        if cfg!(target_arch = "wasm32") { 14 } else { 20 },
                    )
                } else if workers <= 4 && !cfg!(target_arch = "wasm32") {
                    // Unbudgeted Tier-2 (`-j 2..=4`) pairs `2.08M` `val`/`env` retention with lazy
                    // 19-bit `eq`/`evp`/`copy` tables (`eval = 21`); explicit budgeted tiers below
                    // stay tighter (`18`-bit at `per_w >= 320`) to honor strict `--session-budget` caps.
                    (
                        MODERATE_PARALLEL_HEAP_VAL_LIMIT,
                        MODERATE_PARALLEL_HEAP_ENV_LIMIT,
                        MODERATE_PARALLEL_HEAP_TABLE_CAP,
                        19,
                        21,
                        19,
                        19,
                        19,
                    )
                } else if workers <= 8 && !cfg!(target_arch = "wasm32") {
                    // Unbudgeted Tier-2b (`-j 5..=8`) preserves the same ~8.3M aggregate value
                    // working set as `-j 1` and `-j 4` (`8 * 1.04M = 8.32M`) with 18-bit lazy
                    // `eq`/`evp`/`copy` tables (`eval = 20`), eliminating the `-j 8` cache cliff.
                    (
                        WIDE_PARALLEL_HEAP_VAL_LIMIT,
                        WIDE_PARALLEL_HEAP_ENV_LIMIT,
                        WIDE_PARALLEL_HEAP_TABLE_CAP,
                        18,
                        20,
                        18,
                        18,
                        18,
                    )
                } else {
                    (
                        DEFAULT_HEAP_VAL_LIMIT,
                        DEFAULT_HEAP_ENV_LIMIT,
                        DEFAULT_HEAP_TABLE_CAP,
                        EqCache::DEFAULT_BITS,
                        ValueCache::DEFAULT_BITS,
                        EvpCache::DEFAULT_BITS,
                        CopyCache::DEFAULT_MEMO_BITS,
                        CopyCache::DEFAULT_DEDUP_BITS,
                    )
                }
            } else {
                // Budgeted high-throughput session tiers calibrated to power-of-two Vec boundaries
                // (`< 2^k` avoids 2x Vec doubling; `table_cap = 2^(k+1)` keeps `ids` load <= 50%
                // for minimal linear-probe chains):
                let per_w = session_budget_mib / workers.max(1);
                if per_w >= 7_800 {
                    (47_000_000, 47_000_000, 67_108_864, 21, 25, 21, 21, 21)
                } else if per_w >= 4_800 {
                    (33_000_000, 33_000_000, 67_108_864, 21, 25, 21, 21, 21)
                } else if per_w >= 2_500 {
                    (16_500_000, 16_500_000, 33_554_432, 20, 23, 20, 20, 20)
                } else if per_w >= 1_300 {
                    (8_300_000, 8_300_000, 16_777_216, 19, 22, 20, 20, 20)
                } else if per_w >= 650 {
                    (4_160_000, 4_160_000, 8_388_608, 19, 22, 19, 19, 19)
                } else if per_w >= 320 {
                    (2_080_000, 2_080_000, 4_194_304, 18, 21, 18, 18, 18)
                } else if per_w >= 160 {
                    (1_040_000, 1_040_000, 2_097_152, 18, 20, 17, 17, 17)
                } else {
                    (520_000, 750_000, 1_048_576, 17, 19, 16, 16, 16)
                }
            };
        let presize = Self::compute_presize(
            program_nodes,
            program_decls,
            workers,
            val_limit,
            env_limit,
            table_cap,
        );
        Self::with_tuning_and_presize(
            val_limit, env_limit, table_cap, eq_bits, eval_bits, evp_bits, cm_bits, cd_bits,
            presize,
        )
    }

    fn with_limits(val_limit: usize, env_limit: usize, table_cap: usize) -> Self {
        Self::with_tuning(
            val_limit,
            env_limit,
            table_cap,
            EqCache::DEFAULT_BITS,
            ValueCache::DEFAULT_BITS,
            EvpCache::DEFAULT_BITS,
            CopyCache::DEFAULT_MEMO_BITS,
            CopyCache::DEFAULT_DEDUP_BITS,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_tuning(
        val_limit: usize,
        env_limit: usize,
        table_cap: usize,
        eq_bits: u32,
        eval_target_bits: u32,
        evp_target_bits: u32,
        copy_memo_bits: u32,
        copy_dedup_bits: u32,
    ) -> Self {
        Self::with_tuning_and_presize(
            val_limit,
            env_limit,
            table_cap,
            eq_bits,
            eval_target_bits,
            evp_target_bits,
            copy_memo_bits,
            copy_dedup_bits,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn with_tuning_and_presize(
        val_limit: usize,
        env_limit: usize,
        table_cap: usize,
        eq_bits: u32,
        eval_target_bits: u32,
        evp_target_bits: u32,
        copy_memo_bits: u32,
        copy_dedup_bits: u32,
        presize: Option<(usize, usize, u32, u32)>,
    ) -> Self {
        let (vec_vals, vec_envs, ids, eids) = match presize {
            Some((vv, ve, ids_bits, eids_bits)) => (
                vv,
                ve,
                DenseIndex::with_initial_bits_and_limit(ids_bits, table_cap),
                SparseIndex::with_initial_bits_and_limit(eids_bits, table_cap),
            ),
            None => (
                4096,
                2048,
                DenseIndex::with_half_cap_limit(table_cap),
                SparseIndex::with_half_cap_limit(table_cap),
            ),
        };
        let mut s = Self {
            slots: Vec::with_capacity(vec_vals),
            args: Vec::with_capacity(vec_vals.saturating_mul(2)),
            uf_parent: Vec::with_capacity(vec_vals),
            ids,
            env: Vec::with_capacity(vec_envs),
            roots: Vec::with_capacity(64),
            captures: Captures::default(),
            eids,
            push_cache: None,
            root_cache: None,
            eigen_cache: None,
            const_cache: None,
            const_eval_cache: None,
            reg1_cache: None,
            reg2_cache: None,
            reg36_cache: None,
            reg78_cache: Reg78Cache::with_bits(reg78_bits_for_tier(val_limit)),
            proj_def_cache: None,
            fast_prefix_cache: None,
            slow_prefix_cache: None,
            proj_step_cache: None,
            head_ret_cache: None,
            prefix_gen: 1,
            eval: ValueCache::default(),
            evp: EvpCache::with_bits(evp_target_bits),
            copies: CopyCache::with_bits(copy_memo_bits, copy_dedup_bits),
            replaced: ReplaceTable::default(),
            replace_lacks_locals: [0; 16],
            replace_lacks_len: 0,
            replace_lacks: Vec::new(),
            big: Vec::new(),
            big_bytes: 0,
            equal: EqCache::with_bits(eq_bits),
            checked_binders: Vec::new(),
            unit_like: Map::default(),
            verified_str_lits: Map::default(),
            levels: Levels::new(),
            telescopes: TelescopeTable::new(),
            accel_l1: crate::accel_vm::WorkerAccelCache::new(),
            unique: 0,
            memo_src: Vec::new(),
            k_impure_core: Set::default(),
            clear_count: 0,
            val_limit,
            env_limit,
            table_cap,
            eq_bits,
            eval_target_bits,
            evp_target_bits,
            copy_memo_bits,
            copy_dedup_bits,
            deep_eval: EvalScratch::default(),
            eq_path_spill: Vec::new(),
        };
        s.init();
        s
    }

    #[inline(never)]
    fn uf_find_slow(&mut self, mut x: V, mut p: V) -> V {
        while p != x {
            let gp = self.uf_parent[p as usize];
            self.uf_parent[x as usize] = gp;
            x = gp;
            p = self.uf_parent[x as usize];
        }
        x
    }

    #[inline(always)]
    pub(crate) fn uf_find(&mut self, x: V) -> V {
        let p = self.uf_parent[x as usize];
        if p == x {
            x
        } else {
            self.uf_find_slow(x, p)
        }
    }

    #[inline(always)]
    pub(crate) fn uf_same(&mut self, a: V, b: V) -> bool {
        let pa = self.uf_parent[a as usize];
        let pb = self.uf_parent[b as usize];
        if pa == pb {
            return true;
        }
        if pa == a && pb == b {
            return false;
        }
        let ra = if pa == a { a } else { self.uf_find_slow(a, pa) };
        let rb = if pb == b { b } else { self.uf_find_slow(b, pb) };
        ra == rb
    }

    #[inline(always)]
    pub(crate) fn uf_union(&mut self, a: V, b: V) {
        let ra = self.uf_find(a);
        let rb = self.uf_find(b);
        if ra != rb {
            if ra < rb {
                self.uf_parent[rb as usize] = ra;
            } else {
                self.uf_parent[ra as usize] = rb;
            }
        }
    }

    fn init(&mut self) {
        // ID 0: reserved empty sentinel (`Sort(0)` never returned by `v()`).
        self.slots.push(ValEntry {
            val: Val::Sort(0),
            memo: Memo::default(),
        });
        self.uf_parent.push(0);
        // ID 1: canonical `Sort(0)` (`Prop`), also used as the closed unused-slot pad.
        // Its type is always `Sort(1)` (`ID 2`), pre-populated to avoid `infer_miss_v(1)`.
        let _ = self.ids.insert_val(&self.slots, Val::Sort(0));
        self.slots.push(ValEntry {
            val: Val::Sort(0),
            memo: Memo {
                ty: 2,
                step: 1,
                wh: 1,
                top: 0,
            },
        });
        self.uf_parent.push(1);
        // ID 2: canonical `Sort(1)` (`Type 0`), matching `Levels::new()` pre-interned `U = 1`.
        let _ = self.ids.insert_val(&self.slots, Val::Sort(1));
        self.slots.push(ValEntry {
            val: Val::Sort(1),
            memo: Memo {
                ty: 0,
                step: 2,
                wh: 2,
                top: 0,
            },
        });
        self.uf_parent.push(2);
        // Env 0: empty root environment with empty universe substitution `sub = 0`.
        self.roots.push(0);
        self.env.push(Binding {
            slots: [0; 8],
            out: [0; 4],
            out8: 0,
            pad: 0,
            sub: 0,
            top: 0,
        });
    }

    fn clear_tables(
        &mut self,
        ids_cap: usize,
        eids_cap: usize,
        clear_levels: bool,
        clear_telescopes: bool,
    ) {
        self.env.clear();
        if self.env.capacity() > eids_cap {
            self.env.shrink_to(eids_cap.min(262_144));
        }
        self.slots.clear();
        if self.slots.capacity() > ids_cap {
            self.slots.shrink_to(ids_cap.min(262_144));
        }
        self.uf_parent.clear();
        if self.uf_parent.capacity() > ids_cap {
            self.uf_parent.shrink_to(ids_cap.min(262_144));
        }
        self.memo_src.clear();
        if self.memo_src.capacity() > ids_cap {
            self.memo_src = Vec::new();
        }
        if self.k_impure_core.capacity() > 1_024 {
            self.k_impure_core = Set::default();
        } else {
            self.k_impure_core.clear();
        }
        if self.verified_str_lits.capacity() > 1_024 {
            self.verified_str_lits = Map::default();
        } else {
            self.verified_str_lits.clear();
        }
        self.args.clear();
        let args_cap = ids_cap.saturating_mul(2);
        if self.args.capacity() > args_cap {
            self.args.shrink_to(args_cap.min(524_288));
        }
        self.ids.clear_and_shrink(ids_cap);
        self.eids.clear_and_shrink(eids_cap);
        if let Some(cache) = self.push_cache.as_deref_mut() {
            cache.fill((0, 0));
        }
        if let Some(cache) = self.root_cache.as_deref_mut() {
            cache.fill((u64::MAX, 0));
        }
        if let Some(cache) = self.eigen_cache.as_deref_mut() {
            cache.fill((0, 0));
        }
        if let Some(cache) = self.const_cache.as_deref_mut() {
            cache.fill((u64::MAX, 0));
        }
        if let Some(cache) = self.const_eval_cache.as_deref_mut() {
            cache.fill(ConstEvalSlot::default());
        }
        if let Some(cache) = self.reg1_cache.as_deref_mut() {
            cache.fill((0, 0));
        }
        if let Some(cache) = self.reg2_cache.as_deref_mut() {
            cache.fill(Reg2Slot::default());
        }
        if let Some(cache) = self.reg36_cache.as_deref_mut() {
            cache.fill(Reg36Slot::default());
        }
        self.reg78_cache.clear();
        if let Some(cache) = self.head_ret_cache.as_deref_mut() {
            cache.fill((0, 0));
        }
        self.invalidate_prefix_caches();
        self.eval.clear();
        self.evp.clear();
        self.roots.clear();
        if self.roots.capacity() > 1_024 {
            self.roots.shrink_to(64);
        }
        self.captures.clear_sparse();
        if self.replaced.capacity() > 32_768 {
            self.replaced = ReplaceTable::default();
        } else {
            self.replaced.clear();
        }
        self.replace_lacks_len = 0;
        if self.replace_lacks.capacity() > 65_536 {
            self.replace_lacks = Vec::new();
        } else {
            self.replace_lacks.clear();
        }
        self.big_bytes = 0;
        self.big.clear();
        if self.big.capacity() > 1_024 {
            self.big.shrink_to(64);
        }
        self.equal.clear();
        if self.checked_binders.capacity() > MAX_CHECKED_BINDERS {
            self.checked_binders = Vec::new();
        } else if !self.checked_binders.is_empty() {
            self.checked_binders.fill((0, 0, 0));
        }
        if self.unit_like.capacity() > 4_096 {
            self.unit_like = Map::default();
        } else {
            self.unit_like.clear();
        }
        if clear_levels {
            self.levels.clear();
        } else {
            self.levels.trim_memo_caches();
        }
        if clear_telescopes {
            self.telescopes.clear();
            self.accel_l1.clear();
        }
        self.eq_path_spill.clear();
        if self.eq_path_spill.capacity() > 1_024 {
            self.eq_path_spill = Vec::new();
        }
        self.unique = 0;
    }

    #[cfg(all(feature = "accel-vm", any(feature = "native-io", test)))]
    #[inline(always)]
    pub(crate) fn is_empty_for_visibility_reset(&self) -> bool {
        self.slots.len() <= 3
            && self.slots.get(1).is_none_or(|e| e.memo.ty == 2)
            && self.slots.get(2).is_none_or(|e| e.memo.ty == 0)
            && self.env.len() <= 1
            && self.roots.len() <= 1
            && self.args.is_empty()
            && self.memo_src.is_empty()
            && self.k_impure_core.is_empty()
            && self.verified_str_lits.is_empty()
            && self.big.is_empty()
            && self.unit_like.is_empty()
            && self.unique == 0
            && !self.equal.is_dirty()
            && !self.eval.is_dirty()
            && self.eq_path_spill.is_empty()
            && self.levels.is_empty_for_reset()
    }

    pub(crate) fn clear(&mut self) {
        let next_clear = self.clear_count.wrapping_add(1);
        let spike_vals = self.table_cap.saturating_mul(2);
        let spike_envs = self.table_cap.saturating_mul(2);
        let keep_levels = !self.levels.should_clear_on_heap_reset();
        if self.slots.len() > spike_vals || self.env.len() > spike_envs {
            let saved_levels = keep_levels.then(|| {
                self.levels.trim_memo_caches();
                std::mem::take(&mut self.levels)
            });
            let saved_telescopes = std::mem::take(&mut self.telescopes);
            let saved_accel_l1 = std::mem::take(&mut self.accel_l1);
            *self = Self::with_tuning(
                self.val_limit,
                self.env_limit,
                self.table_cap,
                self.eq_bits,
                self.eval_target_bits,
                self.evp_target_bits,
                self.copy_memo_bits,
                self.copy_dedup_bits,
            );
            if let Some(levels) = saved_levels {
                self.levels = levels;
            }
            self.telescopes = saved_telescopes;
            self.accel_l1 = saved_accel_l1;
            self.clear_count = next_clear;
            return;
        }
        self.clear_tables(self.table_cap, self.table_cap, !keep_levels, false);
        self.clear_count = next_clear;
        self.init();
    }

    /// Clear all worker state including `SrcExpr`-keyed capture masks when a `Heap`
    /// may be reused against a mutated or rolled-back arena (`V2Transaction`).
    pub(crate) fn clear_for_new_program(&mut self) {
        let next_clear = self.clear_count.wrapping_add(1);
        let spike_vals = self.table_cap.saturating_mul(2);
        let spike_envs = self.table_cap.saturating_mul(2);
        if self.slots.len() > spike_vals || self.env.len() > spike_envs {
            *self = Self::with_tuning(
                self.val_limit,
                self.env_limit,
                self.table_cap,
                self.eq_bits,
                self.eval_target_bits,
                self.evp_target_bits,
                self.copy_memo_bits,
                self.copy_dedup_bits,
            );
            self.clear_count = next_clear;
            return;
        }
        self.push_cache = None;
        self.const_cache = None;
        self.const_eval_cache = None;
        self.reg1_cache = None;
        self.reg2_cache = None;
        self.reg36_cache = None;
        self.reg78_cache.drop_storage();
        self.clear_tables(self.table_cap, self.table_cap, true, true);
        if self.env.capacity() > 131_072 {
            self.env.shrink_to(65_536);
        }
        self.proj_def_cache = None;
        self.fast_prefix_cache = None;
        self.slow_prefix_cache = None;
        self.proj_step_cache = None;
        self.head_ret_cache = None;
        self.evp.drop_storage();
        self.copies.drop_storage();
        self.captures.clear_all();
        self.clear_count = next_clear;
        self.init();
    }

    /// Monotonic cross-wave reset for `--lazy-proofs` `WorkerSlot` reuse: clears all
    /// `ExprId`/`LevelId`/`NameId`-bearing heap tables (protecting against post-wave
    /// proof-tail rollback) while retaining durable declaration-keyed `accel_l1` (`PlanVm` /
    /// `CasesVm`), `proj_def_cache`, and warm fixed-size cache allocations so consecutive waves
    /// avoid repeated multi-MiB `calloc`/page-fault churn and plan recompilation.
    pub(crate) fn clear_for_wave_reuse(&mut self) {
        let next_clear = self.clear_count.wrapping_add(1);
        if self.slots.len() > self.table_cap || self.env.len() > self.table_cap {
            let saved_accel_l1 = std::mem::take(&mut self.accel_l1);
            let saved_proj_def = self.proj_def_cache.take();
            *self = Self::with_tuning(
                self.val_limit,
                self.env_limit,
                self.table_cap,
                self.eq_bits,
                self.eval_target_bits,
                self.evp_target_bits,
                self.copy_memo_bits,
                self.copy_dedup_bits,
            );
            self.accel_l1 = saved_accel_l1;
            self.proj_def_cache = saved_proj_def;
            self.clear_count = next_clear;
            return;
        }
        // Clear all `ExprId`/`LevelId`/`Val`-bearing tables, retaining `accel_l1` and
        // `proj_def_cache` (which are keyed strictly by monotonic durable `DeclEntry`s) plus
        // warm fixed-size cache buffers (`push`/`const`/`reg*`/`prefix`/`head_ret`) in place.
        self.clear_tables(131_072, 131_072, true, false);
        self.telescopes.clear();
        if self.slots.capacity() > 131_072 {
            self.slots.shrink_to(65_536);
        }
        if self.uf_parent.capacity() > 131_072 {
            self.uf_parent.shrink_to(65_536);
        }
        if self.memo_src.capacity() > 131_072 {
            self.memo_src = Vec::new();
        }
        if self.env.capacity() > 65_536 {
            self.env.shrink_to(32_768);
        }
        if self.args.capacity() > 262_144 {
            self.args.shrink_to(65_536);
        }
        if self.checked_binders.capacity() > 16_384 {
            self.checked_binders = Vec::new();
        }
        self.evp.clear();
        self.copies.clear();
        self.captures.clear_all();
        self.clear_count = next_clear;
        self.init();
    }

    /// Compact reset for `V2Session` reusable daemon/batch worker heaps: keeps warm backing
    /// allocations (especially the 4 MiB `ValueCache`) while shrinking large spikes.
    pub(crate) fn clear_for_reuse(&mut self) {
        let next_clear = self.clear_count.wrapping_add(1);
        if self.slots.len() > self.table_cap || self.env.len() > self.table_cap {
            *self = Self::with_tuning(
                self.val_limit,
                self.env_limit,
                self.table_cap,
                self.eq_bits,
                self.eval_target_bits,
                self.evp_target_bits,
                self.copy_memo_bits,
                self.copy_dedup_bits,
            );
            self.clear_count = next_clear;
            return;
        }
        self.push_cache = None;
        self.const_cache = None;
        self.const_eval_cache = None;
        self.reg1_cache = None;
        self.reg2_cache = None;
        self.reg36_cache = None;
        self.reg78_cache.drop_storage();
        self.clear_tables(131_072, 131_072, true, true);
        if self.slots.capacity() > 65_536 {
            self.slots.shrink_to(16_384);
        }
        if self.uf_parent.capacity() > 65_536 {
            self.uf_parent.shrink_to(16_384);
        }
        if self.memo_src.capacity() > 65_536 {
            self.memo_src = Vec::new();
        }
        if self.env.capacity() > 32_768 {
            self.env.shrink_to(16_384);
        }
        if self.args.capacity() > 131_072 {
            self.args.shrink_to(32_768);
        }
        if self.checked_binders.capacity() > 16_384 {
            self.checked_binders = Vec::new();
        }
        self.proj_def_cache = None;
        self.fast_prefix_cache = None;
        self.slow_prefix_cache = None;
        self.proj_step_cache = None;
        self.head_ret_cache = None;
        self.evp.drop_storage();
        self.copies.drop_storage();
        self.captures.clear_all();
        self.clear_count = next_clear;
        self.init();
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_push_cache() -> Box<[(u64, Env); PUSH_CACHE_LEN]> {
        vec![(0, 0); PUSH_CACHE_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed push_cache size")
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_const_eval_cache() -> Box<[ConstEvalSlot; CONST_EVAL_LEN]> {
        vec![ConstEvalSlot::default(); CONST_EVAL_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed const_eval_cache size")
    }

    #[inline]
    pub(crate) fn clear_const_eval_cache(&mut self) {
        if let Some(cache) = self.const_eval_cache.as_deref_mut() {
            cache.fill(ConstEvalSlot::default());
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_root_cache() -> Box<[(u64, Env); ROOT_CACHE_LEN]> {
        vec![(u64::MAX, 0); ROOT_CACHE_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed root_cache size")
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_eigen_cache() -> Box<[(u64, V); EIGEN_CACHE_LEN]> {
        vec![(0, 0); EIGEN_CACHE_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed eigen_cache size")
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_const_cache() -> Box<[(u64, V); CONST_CACHE_LEN]> {
        vec![(u64::MAX, 0); CONST_CACHE_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed const_cache size")
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_reg1_cache() -> Box<[(u64, V); REG1_CACHE_LEN]> {
        vec![(0, 0); REG1_CACHE_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed reg1_cache size")
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_reg2_cache() -> Box<[Reg2Slot; REG2_CACHE_LEN]> {
        vec![Reg2Slot::default(); REG2_CACHE_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed reg2_cache size")
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_reg36_cache() -> Box<[Reg36Slot; REG36_CACHE_LEN]> {
        vec![Reg36Slot::default(); REG36_CACHE_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed reg36_cache size")
    }

    #[cfg(feature = "accel-vm")]
    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_proj_def_cache() -> Box<[ProjDefCacheSlot; PROJ_DEF_LEN]> {
        vec![ProjDefCacheSlot::default(); PROJ_DEF_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed proj_def_cache size")
    }

    /// O(1) generation bump invalidating `fast_prefix_cache`, `slow_prefix_cache`, and
    /// `proj_step_cache` (clearing slots only on `u16::MAX` wraparound). Must be called
    /// whenever `Check::limit` decreases or a warm heap crosses a transactional boundary
    /// without a full `Heap::clear()`.
    #[inline]
    pub(crate) fn invalidate_prefix_caches(&mut self) {
        if !self.verified_str_lits.is_empty() {
            self.verified_str_lits.clear();
        }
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

    #[cfg(feature = "accel-vm")]
    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_fast_prefix_cache() -> Box<[FastPrefixSlot; FAST_PREFIX_LEN]> {
        vec![FastPrefixSlot::default(); FAST_PREFIX_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed fast_prefix_cache size")
    }

    #[cfg(feature = "accel-vm")]
    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_slow_prefix_cache() -> Box<[SlowPrefixSlot; SLOW_PREFIX_LEN]> {
        vec![SlowPrefixSlot::default(); SLOW_PREFIX_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed slow_prefix_cache size")
    }

    #[cfg(feature = "accel-vm")]
    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_head_ret_cache() -> Box<[(V, V); HEAD_RET_LEN]> {
        vec![(0, 0); HEAD_RET_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed head_ret_cache size")
    }

    #[cfg_attr(not(feature = "accel-vm"), allow(dead_code))]
    #[cold]
    #[inline(never)]
    pub(crate) fn alloc_proj_step_cache() -> Box<[ProjStepSlot; PROJ_STEP_LEN]> {
        vec![ProjStepSlot::default(); PROJ_STEP_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed proj_step_cache size")
    }

    #[inline]
    pub(crate) fn maybe_clear(&mut self) {
        if self.eval.bits() < self.eval_target_bits && self.slots.len() > 131_072 {
            self.eval.upgrade(self.eval_target_bits);
        }
        if self.slots.len() > self.val_limit
            || self.env.len() > self.env_limit
            || self.big_bytes > (24 << 20)
        {
            self.clear();
        }
    }
}

#[inline]
fn presize_enabled() -> bool {
    #[cfg(feature = "native-io")]
    {
        use std::sync::OnceLock;
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("FLK_NO_PRESIZE").is_none())
    }
    #[cfg(not(feature = "native-io"))]
    {
        false
    }
}

#[cfg(all(test, feature = "accel-vm"))]
mod v7_tests {
    use super::*;

    #[test]
    fn v7_persistent_levels_and_telescopes_across_heap_clear() {
        let mut h = Heap::new();
        // Populate warm `Levels` entries below the reset cap and a synthetic telescope header.
        let u2 = h.levels.succ(1);
        let u3 = h.levels.succ(u2);
        assert!(u3 > u2);
        assert!(!h.levels.should_clear_on_heap_reset());
        h.telescopes.headers.push(crate::telescope::TeleHeader {
            binder_start: 0,
            ret_a: 1,
            ret_b: 0,
            ret_e: 0,
            root_pi: 0,
            arity: 1,
            ret_kind: 0,
            all_binders_fast: 1,
        });
        let saved_nodes = h.levels.nodes_len();
        let saved_hdrs = h.telescopes.headers.len();

        // 1. Ordinary `Heap::clear()` retains warm `Levels` and `TelescopeTable` when under cap.
        h.clear();
        assert_eq!(h.levels.nodes_len(), saved_nodes);
        assert_eq!(h.telescopes.headers.len(), saved_hdrs);

        // 2. `clear_for_new_program()` and `clear_for_reuse()` MUST unconditionally clear both.
        h.clear_for_new_program();
        assert!(h.levels.nodes_len() < saved_nodes);
        assert_eq!(h.telescopes.headers.len(), 1);

        let _ = h.levels.succ(1);
        h.telescopes.headers.push(crate::telescope::TeleHeader {
            binder_start: 0,
            ret_a: 2,
            ret_b: 0,
            ret_e: 0,
            root_pi: 0,
            arity: 2,
            ret_kind: 0,
            all_binders_fast: 1,
        });
        h.clear_for_reuse();
        assert_eq!(h.telescopes.headers.len(), 1);
    }

    #[test]
    fn clear_for_wave_reuse_evicts_ephemeral_tables_and_retains_durable_accel() {
        let mut h = Heap::new();
        let _ = h.levels.succ(1);
        h.telescopes.headers.push(crate::telescope::TeleHeader {
            binder_start: 0,
            ret_a: 3,
            ret_b: 0,
            ret_e: 0,
            root_pi: 0,
            arity: 1,
            ret_kind: 0,
            all_binders_fast: 1,
        });
        h.accel_l1.by_def.resize(43, 0);
        h.accel_l1.by_def[42] = 7;
        h.proj_def_cache = Some(Heap::alloc_proj_def_cache());
        let before_clear = h.clear_count;

        h.clear_for_wave_reuse();
        assert_eq!(h.clear_count, before_clear + 1);
        // Ephemeral tables cleared (telescopes reset to sentinel 1, levels reset).
        assert_eq!(h.telescopes.headers.len(), 1);
        // Monotonic declaration-keyed durable caches retained across waves.
        assert_eq!(h.accel_l1.by_def.get(42).copied(), Some(7));
        assert!(h.proj_def_cache.is_some());
    }

    #[test]
    fn is_empty_for_visibility_reset_tracks_mutable_state() {
        let mut h = Heap::new();
        assert!(h.is_empty_for_visibility_reset());

        // Dirtying `equal` makes the heap non-empty until cleared.
        h.equal.put(1, 1, true);
        assert!(!h.is_empty_for_visibility_reset());
        h.clear();
        assert!(h.is_empty_for_visibility_reset());

        // Dirtying `eval` (`ValueCache`) makes the heap non-empty until cleared.
        h.eval.put(3, 0, 1);
        assert!(!h.is_empty_for_visibility_reset());
        h.clear();
        assert!(h.is_empty_for_visibility_reset());

        // Dirtying `slots[2].memo.ty` or `unit_like` or `unique` makes it non-empty.
        h.slots[2].memo.ty = 3;
        assert!(!h.is_empty_for_visibility_reset());
        h.clear();
        assert!(h.is_empty_for_visibility_reset());

        h.unit_like.insert(1, false);
        assert!(!h.is_empty_for_visibility_reset());
        h.clear();
        assert!(h.is_empty_for_visibility_reset());

        // Interning a level node makes it non-empty; note ordinary `Heap::clear()` retains
        // warm `Levels` under cap, so it stays non-empty until `clear_for_new_program()`.
        let _ = h.levels.param(42);
        assert!(!h.is_empty_for_visibility_reset());
        h.clear_for_new_program();
        assert!(h.is_empty_for_visibility_reset());
    }
}
