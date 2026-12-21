//! `kernel_v2`: Single-Value-Domain Lean 4 Type Checker.
//!
//! Architecture highlights:
//! - **Hot/Cold separation**: Compact 8-byte hot `SrcExpr` over untouched
//!   `GlobalArena` cold tables (`cold_binders`, `BinderInfo`, `names`).
//! - **Unified persistent `Val` domain**: Zero `ExprPool <-> NbeArena` readback
//!   or rollback churn; `infer`, `check`, `whnf`, `eq`, `quot`, and `inductive`
//!   all execute in one hash-consed `Val` space.
//! - **Zero-hash flat `Memo[v]`**: 16-byte cache-line-aligned parallel array storing
//!   `{ty, core, wh, delta}` alongside a dense `top[v]` bitset indexed directly by `V = u32`.
//! - **Hybrid stack execution**: Inline telescope/chain peeling (`Let`/`Lam`/`Pi`/`App`)
//!   plus native recursion for shallow depths and heap-backed iterative
//!   fallback for deep trees, keeping stack usage safe on Windows and WASM32.
//! - **Parallel inductive & declaration verification**: Lock-free group chunk
//!   scheduler over immutable `ProgramView<'a>` with zero serial Stage 1 bottleneck.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]

pub(crate) use flk_ir::arena;
pub use flk_ir::nat_fast;
pub(crate) use flk_ir::types;

pub use self::direct::{check_direct_program, DirectProgram, DirectProgramBuilder};
pub use self::readback::{format_level, pretty_print_expr, PrettyPrinter};
mod bignat_slab;
mod capture;
mod compute;
pub mod decl;
mod direct;
mod equality;
mod index;
mod inductive;
mod infer;
pub mod level;
mod locals;
mod nat;
mod quot;
mod readback;
mod reduce;
mod source;

/// Policy governing `unsafe`/`partial` declarations and compiler-trust axioms.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CheckPolicy {
    /// Strict Arena semantics (default for `.ndjson` and `check_arena`):
    /// - `unsafe` / `partial` declarations -> `KernelOutcome::Rejected` (exit 1)
    /// - `Lean.trustCompiler` / `ofReduceBool` / `ofReduceNat` -> `KernelOutcome::Declined` (exit 2)
    #[default]
    StrictArena,
    /// Real Lean library (`.olean`) semantics:
    /// - All safe declarations (`Safe Definition`, `Theorem`, `Safe Opaque`, `Safe Axiom`,
    ///   `Safe Inductive`, `Quot`) undergo full kernel verification.
    /// - `Lean.trustCompiler` / `ofReduceBool` / `ofReduceNat` have their types verified and
    ///   are counted in `CheckStats::trust_axioms`.
    /// - `Partial` definitions have their types and bodies verified and remain opaque.
    ///   Lean's compiler-only recursive implementations are invisible to logical declarations.
    ///   Their signatures and bodies are checked in a temporary implementation-only environment.
    /// - `Unsafe` declarations (`is_unsafe` / `DefinitionSafety::Unsafe`) are skipped during
    ///   body verification (counted in `CheckStats::unsafe_skipped`) and remain invisible to
    ///   safe declarations.
    OleanLibrary,
}

/// Delta-unfolding transparency mode for `V2Transaction` elaborator / LSP queries.
///
/// Kernel declaration verification always executes in `TransparencyMode::All`.
///
/// Note on `Default` vs `Instances`: kernel IR declarations carry only
/// `ReducibilityHints::{Abbrev, Regular(height), Opaque}` and do not carry Lean 4
/// elaborator `@[instance]` environment extension metadata. Consequently, at the
/// kernel query layer `TransparencyMode::Instances` intentionally behaves identically
/// to `TransparencyMode::Default` (unfolding `Abbrev` and `Regular` definitions while
/// keeping `Opaque`-hint definitions and theorems opaque). Callers requiring
/// Lean-elaborator `@[instance]` filtering must manage that attribute table above the
/// kernel.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum TransparencyMode {
    /// Full kernel transparency: unfold all definitions (`Abbrev`, `Regular`, `Opaque`-hint defs) and theorems.
    #[default]
    All,
    /// Default elaborator transparency: unfold `Abbrev` and `Regular` definitions, keeping `Opaque`-hint defs and theorems opaque.
    Default,
    /// Kernel-level instance transparency: identical to `Default` because kernel IR lacks
    /// elaborator `@[instance]` metadata (unfolds `Abbrev` and `Regular`, keeps `Opaque` and theorems opaque).
    Instances,
    /// Reducible-only transparency: unfold only `ReducibilityHints::Abbrev` (`height == u32::MAX`) definitions.
    Reducible,
}

use std::ops::{Deref, DerefMut};
#[cfg(feature = "native-io")]
use std::sync::{
    atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering},
    Condvar, Mutex,
};
use std::time::Duration;
#[cfg(feature = "native-io")]
use std::time::Instant;

use num_bigint::BigUint;
use rustc_hash::{FxHashMap as Map, FxHashSet as Set};

use self::decl::{
    check_header_without_dup, check_reexport_and_upgrade_cycles, check_wave_theorem_cycles,
    check_wave_theorem_cycles_with_deps, collect_unit_direct_deps,
    collect_wave_theorem_deps_indexed, decl_unit_span, expr_has_loose_bvar_exact,
    map_kernel_outcome, prefix_decl_name, validate_extra_theorems_against_arena, CacheStats,
    CheckConfig, CheckStats, ElidedDepsCheckpoint, ElidedProofDepGraph,
};
use crate::arena::intern::{ArenaCheckpoint, GlobalArena, InductiveBlockSpan};
use crate::types::{
    ConstructorInfo, Decl, DeclId, ExprId, ExprTag, FVarId, InductiveInfo, KernelError,
    KernelOutcome, NameId, RecursorInfo,
};

use self::capture::Captures;
use self::compute::{ComputeScratch, SharedNaturals};
use self::index::{fold, mix, DenseIndex, EqCache, Index, ValueCache};
use self::level::{Levels, U};
use self::locals::{absent, mark, merge};
use self::nat::Primitives;
use self::readback::{format_name, ReadbackScratch};
use self::source::{
    DeclEntry, DeclKind, List, Name, OwnedFullCheckpoint, OwnedProgram, ProgramView, BVAR_MASK, E,
    NAT_COLD_BIG, NAT_INLINE_U32, NAT_TABLE_U64, PARTIAL_BIT, SKIPPED_UNSAFE, TAG_APP, TAG_BVAR,
    TAG_CONST, TAG_FVAR, TAG_LAM, TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};

pub(crate) type V = u32;
pub(crate) type Env = u32;

/// High bit distinguishing:
/// - In `Scope(tag, body)`: `tag & ABS != 0` => abstracted local `x = tag & !ABS`;
///   `tag & ABS == 0` => delayed source expression `e = tag` with `env = body`.
/// - In `Memo::ty`: `ty & ABS != 0` => conversion-only `known_type` (cannot bypass `infer`).
/// - In `Val::Local(id, _)`: `id & ABS != 0` => unconditionally unique local token.
/// - In `Val::Big(idx)`: `idx & ABS != 0` => source `GlobalArena::cold_bignats[idx & !ABS]`.
pub(crate) const ABS: u32 = 1 << 31;

/// Maximum native Rust recursion depth before switching to heap-backed iteration.
/// Keeps peak stack usage well under 1 MiB in release (Windows/WASM-safe) and
/// under 2 MiB in unoptimized debug test threads.
/// Under `--features force-iter`, pinned to `0` so every recursive/iterative
/// dual path exercises the heap-backed iterative driver (differential gate).
#[cfg(feature = "force-iter")]
pub(crate) const NATIVE_DEPTH_LIMIT: u32 = 0;
#[cfg(all(not(feature = "force-iter"), debug_assertions))]
pub(crate) const NATIVE_DEPTH_LIMIT: u32 = 20;
#[cfg(all(
    not(feature = "force-iter"),
    not(debug_assertions),
    target_arch = "wasm32"
))]
pub(crate) const NATIVE_DEPTH_LIMIT: u32 = 96;
#[cfg(all(
    not(feature = "force-iter"),
    not(debug_assertions),
    not(target_arch = "wasm32")
))]
pub(crate) const NATIVE_DEPTH_LIMIT: u32 = 256;

/// Soft capacity thresholds leaving 1 Mi-entry headroom before 31/32-bit index limits
/// so untrusted huge inputs decline cleanly instead of aborting on table overflow.
const MAX_HEAP_VALS: usize = (ABS as usize) - (1 << 20);
const MAX_HEAP_ARGS: usize = (u32::MAX as usize) - (1 << 20);
pub(crate) const MAX_HEAP_ENVS: usize = (ABS as usize) - (1 << 20);
const MAX_CALL_ARITY: usize = 1 << 24;

/// Hard cap on native OS-stack recursion (`self.depth`) to prevent `SIGABRT` stack
/// overflow across mutually recursive subsystems even under default 1–8 MiB stacks.
#[cfg(debug_assertions)]
pub(crate) const MAX_NATIVE_OS_DEPTH: u32 = 128;
#[cfg(not(debug_assertions))]
pub(crate) const MAX_NATIVE_OS_DEPTH: u32 = 1024;

/// Hard semantic depth cap (even on heap-backed iteration) to guard pathological inputs.
pub(crate) const MAX_SEMANTIC_DEPTH: u32 = 65_536;

/// Stack-inline small argument list (zero unsafe, zero external crates).
#[derive(Clone, Debug)]
pub(crate) enum SmallArgs {
    Inline { buf: [V; 8], len: u8 },
    Heap(Vec<V>),
}

impl Default for SmallArgs {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl SmallArgs {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self::Inline {
            buf: [0; 8],
            len: 0,
        }
    }

    #[inline(always)]
    pub(crate) fn from_slice(xs: &[V]) -> Self {
        if xs.len() <= 8 {
            let mut buf = [0u32; 8];
            buf[..xs.len()].copy_from_slice(xs);
            Self::Inline {
                buf,
                len: xs.len() as u8,
            }
        } else {
            Self::Heap(xs.to_vec())
        }
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, v: V) {
        match self {
            Self::Inline { buf, len } => {
                let l = *len as usize;
                if l < 8 {
                    buf[l] = v;
                    *len = (l + 1) as u8;
                } else {
                    let mut vec = Vec::with_capacity(16);
                    vec.extend_from_slice(buf);
                    vec.push(v);
                    *self = Self::Heap(vec);
                }
            }
            Self::Heap(vec) => vec.push(v),
        }
    }

    #[inline]
    pub(crate) fn to_vec(&self) -> Vec<V> {
        self.deref().to_vec()
    }
}

impl Deref for SmallArgs {
    type Target = [V];

    #[inline(always)]
    fn deref(&self) -> &[V] {
        match self {
            Self::Inline { buf, len } => &buf[..(*len as usize)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }
}

impl DerefMut for SmallArgs {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [V] {
        match self {
            Self::Inline { buf, len } => &mut buf[..(*len as usize)],
            Self::Heap(vec) => vec.as_mut_slice(),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct V2Diagnostic {
    pub(crate) code: &'static str,
    pub(crate) detail: String,
}

#[derive(Clone, Debug)]
pub(crate) enum V2ErrorKind {
    Invalid(V2Diagnostic),
    Declined(String),
}

/// Thin 1-word cold error type (`BudgetExhausted` uses the `Box` null-pointer niche)
/// so `R<V> = Result<V, V2Error>` fits in 2 registers (`<= 16` bytes on 64-bit).
#[derive(Clone, Debug)]
pub(crate) enum V2Error {
    Boxed(Box<V2ErrorKind>),
    BudgetExhausted,
}

impl V2Error {
    #[cold]
    #[inline(never)]
    pub(crate) fn invalid(code: &'static str, detail: impl Into<String>) -> Self {
        Self::Boxed(Box::new(V2ErrorKind::Invalid(V2Diagnostic {
            code,
            detail: detail.into(),
        })))
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn declined(detail: impl Into<String>) -> Self {
        Self::Boxed(Box::new(V2ErrorKind::Declined(detail.into())))
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn at(self, decl_name: &str) -> Self {
        match self {
            Self::Boxed(mut kind) => {
                match &mut *kind {
                    V2ErrorKind::Invalid(d) => {
                        let mut err = KernelError::new(d.code, std::mem::take(&mut d.detail));
                        prefix_decl_name(&mut err, decl_name);
                        d.detail = err.detail;
                    }
                    V2ErrorKind::Declined(msg) => {
                        *msg = format!("[decl={decl_name}] {msg}");
                    }
                }
                Self::Boxed(kind)
            }
            Self::BudgetExhausted => Self::BudgetExhausted,
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn into_outcome(self) -> KernelOutcome {
        match self {
            Self::Boxed(kind) => match *kind {
                V2ErrorKind::Invalid(d) => {
                    KernelOutcome::Rejected(KernelError::new(d.code, d.detail))
                }
                V2ErrorKind::Declined(s) => KernelOutcome::Declined(s),
            },
            Self::BudgetExhausted => KernelOutcome::Declined("speculation budget exhausted".into()),
        }
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn into_kernel_error(self) -> KernelError {
        match self {
            Self::Boxed(kind) => match *kind {
                V2ErrorKind::Invalid(d) => KernelError::new(d.code, d.detail),
                V2ErrorKind::Declined(msg) => KernelError::new("DECLINED", msg),
            },
            Self::BudgetExhausted => KernelError::new("BUDGET", "budget exhausted"),
        }
    }
}

pub(crate) type R<T> = Result<T, V2Error>;

const _: () = assert!(std::mem::size_of::<V2Error>() == std::mem::size_of::<usize>());
const _: () = assert!(std::mem::size_of::<R<V>>() <= 16);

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
}

/// Lexical environment binding with 8-step ancestor skip pointers (`jump[0] = self`,
/// `jump[1] = parent`, ..., `jump[8] = 8th ancestor`) for branchless O(1) near `BVar` lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Binding {
    pub(crate) slot: V,
    pub(crate) sub: u32,
    pub(crate) jump: [Env; 9],
    pub(crate) pad: Env,
    pub(crate) top: u32,
}

impl Binding {
    #[inline(always)]
    pub(crate) fn parent(self) -> Env {
        self.jump[1]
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
    wh: V,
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

pub(crate) const MAX_CHECKED_BINDERS: usize = 65_536;

enum EvalFrame {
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
struct EvalScratch {
    stack: Vec<EvalFrame>,
    calls: Vec<u32>,
}

// Concurrency-tiered `Heap` retention limits strictly decoupled from the 75% `DenseIndex`/`Index`
// grow threshold (`limit * 4 < table_cap * 3`) so neither `ids` nor `eids` ever doubles mid-cycle
// and then gets dropped by `clear_and_shrink`, eliminating `munmap/mmap` thrashing while keeping
// `ValueCache` at its monomorphic, zero-dispatch L3-friendly 18-bit (`4 MiB`) backing array.
//
// Tier 1 (Default / daemon `V2Session` / `workers > 4` / `wasm32`): keeps `val`/`memo`/`uf_parent`
// in 524K buffers and `ids`/`eids` at 1M (`8 MiB` each; 75% grow threshold = `786_432`).
const DEFAULT_HEAP_VAL_LIMIT: usize = 520_000;
const DEFAULT_HEAP_ENV_LIMIT: usize = 750_000;
const DEFAULT_HEAP_TABLE_CAP: usize = 1_048_576;

// Tier 2 (Moderate parallel `2..=4` workers, e.g. `-j 4`): keeps `val`/`memo`/`uf_parent` in 1M
// buffers (`< 2^20`) and `ids`/`eids` at 2M (`16 MiB` each; 75% grow threshold = `1_572_864`).
const MODERATE_PARALLEL_HEAP_VAL_LIMIT: usize = 1_040_000;
const MODERATE_PARALLEL_HEAP_ENV_LIMIT: usize = 1_500_000;
const MODERATE_PARALLEL_HEAP_TABLE_CAP: usize = 2_097_152;

// Tier 3 (Single-thread native `-j 1`): owns the full L3/RAM budget; keeps `val`/`memo`/`uf_parent`
// in 4M buffers (`< 2^22`) and `ids`/`eids` at 8M (`64 MiB` each; 75% grow threshold = `6_291_456`),
// balancing `-15G` Mathlib instruction savings with `< 1.9 GiB` Peak RSS and bounded medium-corpus
// memory. On `wasm32`, stays at the compact default tier to protect linear memory.
#[cfg(not(target_arch = "wasm32"))]
const SINGLE_THREAD_HEAP_VAL_LIMIT: usize = 4_160_000;
#[cfg(not(target_arch = "wasm32"))]
const SINGLE_THREAD_HEAP_ENV_LIMIT: usize = 6_000_000;
#[cfg(not(target_arch = "wasm32"))]
const SINGLE_THREAD_HEAP_TABLE_CAP: usize = 8_388_608;

#[cfg(target_arch = "wasm32")]
const SINGLE_THREAD_HEAP_VAL_LIMIT: usize = DEFAULT_HEAP_VAL_LIMIT;
#[cfg(target_arch = "wasm32")]
const SINGLE_THREAD_HEAP_ENV_LIMIT: usize = DEFAULT_HEAP_ENV_LIMIT;
#[cfg(target_arch = "wasm32")]
const SINGLE_THREAD_HEAP_TABLE_CAP: usize = DEFAULT_HEAP_TABLE_CAP;

// Compile-time zero-mid-cycle-grow & index-range invariants across all three tiers.
const _: () = {
    assert!(DEFAULT_HEAP_TABLE_CAP.is_power_of_two());
    assert!(DEFAULT_HEAP_VAL_LIMIT * 4 < DEFAULT_HEAP_TABLE_CAP * 3);
    assert!(DEFAULT_HEAP_ENV_LIMIT * 4 < DEFAULT_HEAP_TABLE_CAP * 3);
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
    pub(crate) val: Vec<Val>,
    pub(crate) args: Vec<V>,
    pub(crate) memo: Vec<Memo>,
    /// Pure-safe Union-Find parent array (`uf_parent[v] == v` for roots), parallel to `val`/`memo`.
    /// Merges proven definitional equalities under `TransparencyMode::All` for O(α(n)) transitivity
    /// and zero-fuel E-graph congruence closure.
    pub(crate) uf_parent: Vec<V>,
    pub(crate) ids: DenseIndex,
    pub(crate) env: Vec<Binding>,
    pub(crate) roots: Vec<Env>,
    pub(crate) captures: Captures,
    pub(crate) eids: Index,
    pub(crate) eval: ValueCache,
    pub(crate) replaced: Map<(V, V, V), V>,
    pub(crate) big: Vec<BigUint>,
    pub(crate) big_bytes: usize,
    pub(crate) equal: EqCache,
    pub(crate) checked_binders: Map<V, V>,
    pub(crate) levels: Levels,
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
    deep_eval: EvalScratch,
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

    pub(crate) fn new_single_thread() -> Self {
        Self::with_limits(
            SINGLE_THREAD_HEAP_VAL_LIMIT,
            SINGLE_THREAD_HEAP_ENV_LIMIT,
            SINGLE_THREAD_HEAP_TABLE_CAP,
        )
    }

    pub(crate) fn for_workers(workers: usize) -> Self {
        if workers <= 1 {
            Self::new_single_thread()
        } else if workers <= 4 && !cfg!(target_arch = "wasm32") {
            Self::with_limits(
                MODERATE_PARALLEL_HEAP_VAL_LIMIT,
                MODERATE_PARALLEL_HEAP_ENV_LIMIT,
                MODERATE_PARALLEL_HEAP_TABLE_CAP,
            )
        } else {
            Self::new()
        }
    }

    fn with_limits(val_limit: usize, env_limit: usize, table_cap: usize) -> Self {
        let mut s = Self {
            val: Vec::with_capacity(4096),
            args: Vec::with_capacity(8192),
            memo: Vec::with_capacity(4096),
            uf_parent: Vec::with_capacity(4096),
            ids: DenseIndex::default(),
            env: Vec::with_capacity(2048),
            roots: Vec::with_capacity(64),
            captures: Captures::default(),
            eids: Index::default(),
            eval: ValueCache::default(),
            replaced: Map::default(),
            big: Vec::new(),
            big_bytes: 0,
            equal: EqCache::default(),
            checked_binders: Map::default(),
            levels: Levels::new(),
            unique: 0,
            memo_src: Vec::new(),
            k_impure_core: Set::default(),
            clear_count: 0,
            val_limit,
            env_limit,
            table_cap,
            deep_eval: EvalScratch::default(),
        };
        s.init();
        s
    }

    #[inline(always)]
    pub(crate) fn uf_find(&mut self, mut x: V) -> V {
        let mut p = self.uf_parent[x as usize];
        while p != x {
            let gp = self.uf_parent[p as usize];
            self.uf_parent[x as usize] = gp;
            x = gp;
            p = self.uf_parent[x as usize];
        }
        x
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
        self.val.push(Val::Sort(0));
        self.memo.push(Memo::default());
        self.uf_parent.push(0);
        // ID 1: canonical `Sort(0)` (`Prop`), also used as the closed unused-slot pad.
        let _ = self.ids.insert(&self.val, Val::Sort(0));
        self.val.push(Val::Sort(0));
        self.memo.push(Memo {
            ty: 0,
            step: 1,
            wh: 1,
            top: 0,
        });
        self.uf_parent.push(1);
        // Env 0: empty root environment with empty universe substitution `sub = 0`.
        self.roots.push(0);
        self.env.push(Binding {
            slot: 0,
            jump: [0; 9],
            sub: 0,
            pad: 0,
            top: 0,
        });
    }

    fn clear_tables(&mut self, ids_cap: usize, eids_cap: usize) {
        self.env.clear();
        if self.env.capacity() > eids_cap {
            self.env.shrink_to(eids_cap.min(262_144));
        }
        self.val.clear();
        if self.val.capacity() > ids_cap {
            self.val.shrink_to(ids_cap.min(262_144));
        }
        self.memo.clear();
        if self.memo.capacity() > ids_cap {
            self.memo.shrink_to(ids_cap.min(262_144));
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
        self.args.clear();
        let args_cap = ids_cap.saturating_mul(2);
        if self.args.capacity() > args_cap {
            self.args.shrink_to(args_cap.min(524_288));
        }
        self.ids.clear_and_shrink(ids_cap);
        self.eids.clear_and_shrink(eids_cap);
        self.eval.clear();
        self.roots.clear();
        if self.roots.capacity() > 1_024 {
            self.roots.shrink_to(64);
        }
        self.captures.clear_sparse();
        if self.replaced.capacity() > 32_768 {
            self.replaced = Map::default();
        } else {
            self.replaced.clear();
        }
        self.big_bytes = 0;
        self.big.clear();
        if self.big.capacity() > 1_024 {
            self.big.shrink_to(64);
        }
        self.equal.clear();
        if self.checked_binders.capacity() > MAX_CHECKED_BINDERS {
            self.checked_binders = Map::default();
        } else {
            self.checked_binders.clear();
        }
        self.levels.clear();
        self.unique = 0;
    }

    pub(crate) fn clear(&mut self) {
        let next_clear = self.clear_count.wrapping_add(1);
        let spike_vals = self.table_cap.saturating_mul(2);
        let spike_envs = self.table_cap.saturating_mul(2);
        if self.val.len() > spike_vals || self.env.len() > spike_envs {
            *self = Self::with_limits(self.val_limit, self.env_limit, self.table_cap);
            self.clear_count = next_clear;
            return;
        }
        self.clear_tables(self.table_cap, self.table_cap);
        self.clear_count = next_clear;
        self.init();
    }

    /// Clear all worker state including `SrcExpr`-keyed capture masks when a `Heap`
    /// may be reused against a mutated or rolled-back arena (`V2Transaction`).
    pub(crate) fn clear_for_new_program(&mut self) {
        let next_clear = self.clear_count.wrapping_add(1);
        let spike_vals = self.table_cap.saturating_mul(2);
        let spike_envs = self.table_cap.saturating_mul(2);
        if self.val.len() > spike_vals || self.env.len() > spike_envs {
            *self = Self::with_limits(self.val_limit, self.env_limit, self.table_cap);
            self.clear_count = next_clear;
            return;
        }
        self.clear_tables(self.table_cap, self.table_cap);
        if self.env.capacity() > 131_072 {
            self.env.shrink_to(65_536);
        }
        self.captures.clear_all();
        self.clear_count = next_clear;
        self.init();
    }

    /// Compact reset for `V2Session` cross-wave `WorkerSlot` reuse: retains modest L2-friendly
    /// capacities (~6 MiB total per worker) so large proof-wave spikes do not stay pinned in RSS
    /// or inflate per-wave table clearing overhead.
    pub(crate) fn clear_for_wave_reuse(&mut self) {
        self.clear_for_reuse();
    }

    /// Compact reset for `V2Session` reusable daemon/batch worker heaps: keeps warm backing
    /// allocations (especially the 4 MiB `ValueCache`) while shrinking large spikes.
    pub(crate) fn clear_for_reuse(&mut self) {
        let next_clear = self.clear_count.wrapping_add(1);
        if self.val.len() > self.table_cap || self.env.len() > self.table_cap {
            *self = Self::with_limits(self.val_limit, self.env_limit, self.table_cap);
            self.clear_count = next_clear;
            return;
        }
        self.clear_tables(131_072, 131_072);
        if self.val.capacity() > 65_536 {
            self.val.shrink_to(16_384);
        }
        if self.memo.capacity() > 65_536 {
            self.memo.shrink_to(16_384);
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
            self.checked_binders = Map::default();
        }
        self.captures.clear_all();
        self.clear_count = next_clear;
        self.init();
    }

    #[inline]
    pub(crate) fn maybe_clear(&mut self) {
        if self.val.len() > self.val_limit
            || self.env.len() > self.env_limit
            || self.big_bytes > (24 << 20)
        {
            self.clear();
        }
    }
}

pub(crate) struct Check<'a> {
    pub(crate) p: &'a ProgramView<'a>,
    pub(crate) h: Heap,
    pub(crate) compute: Option<ComputeScratch>,
    pub(crate) limit: u32,
    pub(crate) allow_partials: bool,
    pub(crate) prim: Primitives,
    pub(crate) nat_valid_after: u32,
    pub(crate) string_valid_after: u32,
    pub(crate) string_expand_valid_after: u32,
    pub(crate) naturals: &'a SharedNaturals,
    pub(crate) depth: u32,
    pub(crate) steps: u64,
    pub(crate) budget: u64,
    pub(crate) in_speculate: bool,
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
    /// Cold free-variable environment bound ONLY during `V2Transaction` elaborator/LSP queries.
    /// Always `None` during declaration/module checking so `TAG_FVAR` strictly fails with `LOOSE_FVAR`.
    pub(crate) fvar_vals: Option<Map<u32, V>>,
    #[cfg(test)]
    heap_cap_override: Option<usize>,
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
        Self {
            p,
            h,
            compute,
            limit: 0,
            allow_partials: false,
            prim,
            nat_valid_after: u32::MAX,
            string_valid_after: u32::MAX,
            string_expand_valid_after: u32::MAX,
            naturals,
            depth: 0,
            steps: 0,
            budget: u64::MAX,
            in_speculate: false,
            eq_impure: false,
            whnf_used_k: false,
            transparency: TransparencyMode::All,
            fvar_vals: None,
            #[cfg(test)]
            heap_cap_override: None,
        }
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
    pub(crate) fn node(&self, v: V) -> Val {
        self.h.val[v as usize]
    }

    #[inline(always)]
    pub(crate) fn top(&self, v: V) -> u32 {
        self.h.memo[v as usize].top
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
        if let Some(existing) = self.h.ids.insert(&self.h.val, t) {
            return existing;
        }
        let id = self.h.val.len();
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let (ty, top) = match t {
            Val::Local(i, ty) => (ty, merge(self.top(ty), mark(i))),
            Val::App(..) => unreachable!("App nodes must be created via reg()"),
            Val::Proj(_, _, x) => (0, self.top(x)),
            Val::Pi(d, s) | Val::Lam(d, s) => (0, merge(self.top(d), self.scope_top(s))),
            Val::Let(d, x, b) => (0, merge(merge(self.top(d), self.top(x)), self.top(b))),
            Val::Sort(_) | Val::Const(..) | Val::Small(_) | Val::Big(_) | Val::Str(_) => (0, 0),
        };
        self.h.memo.push(Memo {
            ty,
            top,
            ..Default::default()
        });
        self.h.val.push(t);
        self.h.uf_parent.push(id as V);
        id as V
    }

    #[inline(always)]
    pub(crate) fn app(&mut self, f: V, arg: V) -> V {
        if matches!(self.node(f), Val::App(..)) {
            return self.apps(f, &[arg]);
        }
        self.reg1(f, arg)
    }

    #[inline(always)]
    pub(crate) fn app2(&mut self, f: V, x0: V, x1: V) -> V {
        if matches!(self.node(f), Val::App(..)) {
            return self.apps(f, &[x0, x1]);
        }
        self.reg2(f, x0, x1)
    }

    /// Zero-slice specialized 1-argument `Val::App` registration.
    #[inline]
    pub(crate) fn reg1(&mut self, f: V, x0: V) -> V {
        let h = fold(f, x0);
        let vals = &self.h.val;
        let args = &self.h.args;
        let id = vals.len();
        if let Some(existing) = self.h.ids.register(
            id,
            mix(h, 1),
            |j| matches!(vals[j], Val::App(g, start, 1) if f == g && args[start as usize] == x0),
        ) {
            return existing;
        }
        let top = merge(self.top(f), self.top(x0));
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let start = u32::try_from(self.h.args.len()).expect("argument slice offset overflow");
        self.h.args.push(x0);
        self.h.val.push(Val::App(f, start, 1));
        self.h.memo.push(Memo {
            top,
            ..Default::default()
        });
        self.h.uf_parent.push(id as V);
        id as V
    }

    /// Zero-slice specialized 2-argument `Val::App` registration.
    #[inline]
    pub(crate) fn reg2(&mut self, f: V, x0: V, x1: V) -> V {
        let h = fold(fold(f, x0), x1);
        let vals = &self.h.val;
        let args = &self.h.args;
        let id = vals.len();
        if let Some(existing) = self.h.ids.register(id, mix(h, 2), |j| {
            matches!(vals[j], Val::App(g, start, 2)
                if f == g && args[start as usize] == x0 && args[start as usize + 1] == x1)
        }) {
            return existing;
        }
        let top = merge(merge(self.top(f), self.top(x0)), self.top(x1));
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let start = u32::try_from(self.h.args.len()).expect("argument slice offset overflow");
        self.h.args.push(x0);
        self.h.args.push(x1);
        self.h.val.push(Val::App(f, start, 2));
        self.h.memo.push(Memo {
            top,
            ..Default::default()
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
            let f_s = f_start as usize;
            let f_n = f_len as usize;
            let total = f_n + xs.len();
            let mut h = g;
            for &x in &self.h.args[f_s..f_s + f_n] {
                h = fold(h, x);
            }
            for &x in xs {
                h = fold(h, x);
            }
            let n = u32::try_from(total).expect("application arity overflow");
            let vals = &self.h.val;
            let args = &self.h.args;
            let id = vals.len();
            if let Some(existing) = self.h.ids.register(id, mix(h, n), |j| {
                matches!(vals[j], Val::App(h_g, start, k)
                    if g == h_g && n == k
                        && args[f_s..f_s + f_n] == args[start as usize..][..f_n]
                        && *xs == args[start as usize + f_n..][..xs.len()])
            }) {
                return existing;
            }
            let mut top = self.top(f);
            for &x in xs {
                top = merge(top, self.top(x));
            }
            assert!(id < ABS as usize, "value ID overlaps abstraction tag");
            let start = u32::try_from(self.h.args.len()).expect("argument slice offset overflow");
            self.h.args.reserve(total);
            self.h.args.extend_from_within(f_s..f_s + f_n);
            self.h.args.extend_from_slice(xs);
            self.h.val.push(Val::App(g, start, n));
            self.h.memo.push(Memo {
                top,
                ..Default::default()
            });
            self.h.uf_parent.push(id as V);
            return id as V;
        }
        self.reg(f, xs)
    }

    #[inline(always)]
    fn fixed<const N: usize>(&mut self, f: V, xs: &[V; N]) -> V {
        if matches!(self.node(f), Val::App(..)) {
            return self.apps(f, xs);
        }
        self.reg(f, xs)
    }

    #[inline(always)]
    pub(crate) fn reg(&mut self, f: V, xs: &[V]) -> V {
        let mut h = f;
        for &x in xs {
            h = fold(h, x);
        }
        let n = u32::try_from(xs.len()).expect("application arity overflow");
        let vals = &self.h.val;
        let args = &self.h.args;
        let id = vals.len();
        if let Some(existing) = self.h.ids.register(id, mix(h, n), |j| {
            matches!(vals[j], Val::App(g, start, k)
                if f == g && n == k && *xs == args[start as usize..][..k as usize])
        }) {
            return existing;
        }
        let mut top = self.top(f);
        for &x in xs {
            top = merge(top, self.top(x));
        }
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let start = u32::try_from(self.h.args.len()).expect("argument slice offset overflow");
        self.h.args.extend_from_slice(xs);
        self.h.val.push(Val::App(f, start, n));
        self.h.memo.push(Memo {
            top,
            ..Default::default()
        });
        self.h.uf_parent.push(id as V);
        id as V
    }

    /// Zero-copy `Val::App` registration when arguments already live at `self.h.args[span_start..span_start+span_len]`.
    #[inline]
    pub(crate) fn reg_from_span(&mut self, f: V, span_start: usize, span_len: usize) -> V {
        let mut h = f;
        for &x in &self.h.args[span_start..span_start + span_len] {
            h = fold(h, x);
        }
        let n = u32::try_from(span_len).expect("application arity overflow");
        let vals = &self.h.val;
        let args = &self.h.args;
        let id = vals.len();
        if let Some(existing) = self.h.ids.register(id, mix(h, n), |j| {
            matches!(vals[j], Val::App(g, start, k)
                if f == g && n == k && args[span_start..span_start + span_len] == args[start as usize..][..k as usize])
        }) {
            return existing;
        }
        let mut top = self.top(f);
        for &x in &self.h.args[span_start..span_start + span_len] {
            top = merge(top, self.top(x));
        }
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let start = u32::try_from(self.h.args.len()).expect("argument slice offset overflow");
        self.h
            .args
            .extend_from_within(span_start..span_start + span_len);
        self.h.val.push(Val::App(f, start, n));
        self.h.memo.push(Memo {
            top,
            ..Default::default()
        });
        self.h.uf_parent.push(id as V);
        id as V
    }

    /// Zero-copy `Val::App` registration for `f` applied to `args[span_start..+span_len]` plus one extra arg.
    #[inline]
    pub(crate) fn reg_from_span_plus_one(
        &mut self,
        f: V,
        span_start: usize,
        span_len: usize,
        extra: V,
    ) -> V {
        let mut h = f;
        for &x in &self.h.args[span_start..span_start + span_len] {
            h = fold(h, x);
        }
        h = fold(h, extra);
        let total = span_len + 1;
        let n = u32::try_from(total).expect("application arity overflow");
        let vals = &self.h.val;
        let args = &self.h.args;
        let id = vals.len();
        if let Some(existing) = self.h.ids.register(id, mix(h, n), |j| {
            matches!(vals[j], Val::App(g, start, k)
                if f == g && n == k
                    && args[span_start..span_start + span_len] == args[start as usize..][..span_len]
                    && args[start as usize + span_len] == extra)
        }) {
            return existing;
        }
        let mut top = merge(self.top(f), self.top(extra));
        for &x in &self.h.args[span_start..span_start + span_len] {
            top = merge(top, self.top(x));
        }
        assert!(id < ABS as usize, "value ID overlaps abstraction tag");
        let start = u32::try_from(self.h.args.len()).expect("argument slice offset overflow");
        self.h.args.reserve(total);
        self.h
            .args
            .extend_from_within(span_start..span_start + span_len);
        self.h.args.push(extra);
        self.h.val.push(Val::App(f, start, n));
        self.h.memo.push(Memo {
            top,
            ..Default::default()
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
            let f_s = f_start as usize;
            let f_n = f_len as usize;
            let total = f_n + span_len;
            let mut h = g;
            for &x in &self.h.args[f_s..f_s + f_n] {
                h = fold(h, x);
            }
            for &x in &self.h.args[span_start..span_start + span_len] {
                h = fold(h, x);
            }
            let n = u32::try_from(total).expect("application arity overflow");
            let vals = &self.h.val;
            let args = &self.h.args;
            let id = vals.len();
            if let Some(existing) = self.h.ids.register(id, mix(h, n), |j| {
                matches!(vals[j], Val::App(h_g, start, k)
                    if g == h_g && n == k
                        && args[f_s..f_s + f_n] == args[start as usize..][..f_n]
                        && args[span_start..span_start + span_len] == args[start as usize + f_n..][..span_len])
            }) {
                return existing;
            }
            let mut top = self.top(f);
            for &x in &self.h.args[span_start..span_start + span_len] {
                top = merge(top, self.top(x));
            }
            assert!(id < ABS as usize, "value ID overlaps abstraction tag");
            let start = u32::try_from(self.h.args.len()).expect("argument slice offset overflow");
            self.h.args.reserve(total);
            self.h.args.extend_from_within(f_s..f_s + f_n);
            self.h
                .args
                .extend_from_within(span_start..span_start + span_len);
            self.h.val.push(Val::App(g, start, n));
            self.h.memo.push(Memo {
                top,
                ..Default::default()
            });
            self.h.uf_parent.push(id as V);
            return id as V;
        }
        self.reg_from_span(f, span_start, span_len)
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

    /// Allocate an unconditionally unique local variable (inductive/alpha paths).
    #[inline]
    pub(crate) fn local(&mut self, ty: V) -> V {
        let next = self
            .h
            .unique
            .checked_add(1)
            .expect("unique local counter overflow");
        assert!(next < ABS, "unique local counter exceeded 31-bit tag space");
        self.h.unique = next;
        self.v(Val::Local(ABS | next, ty))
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
        Ok(self.v(Val::Local(ABS | next, ty)))
    }

    /// Allocate a deterministic reusable eigen-variable avoiding all slots in `top` and `domain`.
    #[inline(always)]
    pub(crate) fn eigen(&mut self, domain: V, top: u32) -> V {
        let used = merge(top, self.top(domain));
        self.v(Val::Local(locals::fresh(used, domain), domain))
    }

    #[inline]
    pub(crate) fn abstract_pi(&mut self, x: V, body: V) -> V {
        let Val::Local(_, ty) = self.node(x) else {
            unreachable!("abstract_pi requires Local")
        };
        self.v(Val::Pi(ty, Scope(ABS | x, body)))
    }

    #[inline]
    pub(crate) fn abstract_lam(&mut self, x: V, body: V) -> V {
        let Val::Local(_, ty) = self.node(x) else {
            unreachable!("abstract_lam requires Local")
        };
        self.v(Val::Lam(ty, Scope(ABS | x, body)))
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
    fn binding(&mut self, b: Binding) -> Env {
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

    pub(crate) fn root(&mut self, params: List, us: List) -> Env {
        if params == 0 && us == 0 {
            return 0;
        }
        let sub = self.h.levels.bind(params, us);
        if self.h.roots.len() <= sub as usize {
            let id = self.h.env.len() as Env;
            let env = self.binding(Binding {
                slot: 0,
                jump: [id; 9],
                sub,
                pad: 0,
                top: 0,
            });
            self.h.roots.resize(sub as usize + 1, 0);
            self.h.roots[sub as usize] = env;
            return env;
        }
        self.h.roots[sub as usize]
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
        } else {
            let key = u64::from(x) | (u64::from(env) << 32);
            let hash = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as u32;
            let nodes = &self.h.env;
            if let Some(id) = self.h.eids.register(nodes.len(), hash, |i| {
                nodes[i].jump[1] == env && nodes[i].slot == x
            }) {
                return id;
            }
        }
        let next_id = self.h.env.len() as Env;
        let parent = self.h.env[env as usize];
        let jump = [
            next_id,
            env,
            parent.jump[1],
            parent.jump[2],
            parent.jump[3],
            parent.jump[4],
            parent.jump[5],
            parent.jump[6],
            parent.jump[7],
        ];
        let b = Binding {
            slot: x,
            sub: parent.sub,
            jump,
            pad: 0,
            top: merge(parent.top, self.top(x)),
        };
        if x == 1 {
            self.h.env[env as usize].pad = next_id;
        }
        self.binding(b)
    }

    #[inline(always)]
    pub(crate) fn extend(&mut self, env: Env, x: V, body: E) -> Env {
        match self.p.uses[body as usize] & BVAR_MASK {
            0 => self.h.roots[self.h.env[env as usize].sub as usize],
            mask if (mask & 1) == 0 => self.push(env, 1),
            _ => self.push(env, x),
        }
    }

    #[inline(always)]
    pub(crate) fn inst(&mut self, s: Scope, arg: V) -> R<V> {
        if (s.0 & ABS) != 0 {
            return self.replace(s.1, s.0 & !ABS, arg);
        }
        let env = self.extend(s.1, arg, s.0);
        self.eval(s.0, env)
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
    fn check_heap_capacity_slow(&self) -> R<()> {
        #[cfg(test)]
        if let Some(cap) = self.heap_cap_override {
            if self.h.val.len() >= cap || self.h.args.len() >= cap || self.h.env.len() >= cap {
                return Err(V2Error::declined("checker heap capacity limit"));
            }
        }
        if self.h.val.len() >= MAX_HEAP_VALS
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

    #[inline(always)]
    pub(crate) fn decl(&self, n: Name) -> R<DeclEntry> {
        let Some(&ix) = self.p.by_name.get(n as usize) else {
            return Err(V2Error::invalid(
                "UNKNOWN_CONST",
                format!("unknown constant {}", self.p.display_name(n)),
            ));
        };
        if ix == u32::MAX || ix == SKIPPED_UNSAFE {
            return Err(V2Error::invalid(
                "UNKNOWN_CONST",
                format!("unknown constant {}", self.p.display_name(n)),
            ));
        }
        if (ix & PARTIAL_BIT) != 0 {
            if !self.allow_partials {
                return Err(V2Error::invalid(
                    "UNKNOWN_CONST",
                    format!("unknown constant {}", self.p.display_name(n)),
                ));
            }
            return Ok(self.p.compiler_partials[(ix & !PARTIAL_BIT) as usize]);
        }
        if ix >= self.limit {
            return Err(V2Error::invalid(
                "UNKNOWN_CONST",
                format!("unknown constant {}", self.p.display_name(n)),
            ));
        }
        Ok(self.p.decls[ix as usize])
    }

    #[inline(always)]
    pub(crate) fn outer(&self, mut env: Env, mut n: u32) -> Env {
        while n >= 8 {
            env = self.h.env[env as usize].jump[8];
            n -= 8;
        }
        self.h.env[env as usize].jump[(n & 7) as usize]
    }

    #[inline(always)]
    pub(crate) fn slot(&self, env: Env, i: u32) -> R<V> {
        if i >= env {
            return Err(V2Error::invalid(
                "LOOSE_BVAR",
                format!("loose bound variable {i}"),
            ));
        }
        let e = self.outer(env, i);
        let v = self.h.env[e as usize].slot;
        if v == 0 {
            return Err(V2Error::invalid(
                "LOOSE_BVAR",
                format!("loose bound variable {i}"),
            ));
        }
        Ok(v)
    }

    #[inline(always)]
    fn eval_cache_key(&self, e: E, env: Env) -> Env {
        let usage = self.p.uses[e as usize];
        if (usage & 1) != 0 {
            if usage == 1 {
                self.h.env[env as usize].slot
            } else {
                env
            }
        } else if (usage & BVAR_MASK) != 0 {
            let first = self.outer(env, usage.trailing_zeros());
            // For this fixed expression a single low bit and no open
            // universes make that slot the entire substitution. HIGH_USE
            // summarizes multiple possible slots and must keep its chain.
            if usage < source::HIGH_USE && usage.is_power_of_two() {
                self.h.env[first as usize].slot
            } else {
                first
            }
        } else if usage == 0 {
            0
        } else {
            self.h.env[env as usize].sub
        }
    }

    #[inline(always)]
    pub(crate) fn eval(&mut self, e: E, env: Env) -> R<V> {
        let node = self.p.expr(e);
        if node.tag() == TAG_BVAR {
            return self.slot(env, node.b());
        }
        let key = self.eval_cache_key(e, env);
        let cached = self.h.eval.get(e, key);
        if cached != 0 {
            return Ok(cached);
        }
        if node.tag() == TAG_APP {
            self.eval_app(e, env, key, node)
        } else {
            self.evaluate(e, env, key, node)
        }
    }

    #[inline(never)]
    fn eval_app(&mut self, e: E, env: Env, key: Env, node: source::SrcExpr) -> R<V> {
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.eval_iter(e, env);
        }
        self.tick_step()?;
        self.depth += 1;
        let res = self.eval_call(node, env);
        self.depth -= 1;
        let v = res?;
        self.h.eval.put(e, key, v);
        Ok(v)
    }

    #[inline(always)]
    fn eval_call(&mut self, mut call: source::SrcExpr, env: Env) -> R<V> {
        let last = self.eval(call.b(), env)?;
        let mut p = self.p.expr(call.a());
        if p.tag() != TAG_APP {
            let f = self.eval(call.a(), env)?;
            return Ok(self.app(f, last));
        }
        let b = self.eval(p.b(), env)?;
        let mut f = p.a();
        p = self.p.expr(f);
        if p.tag() != TAG_APP {
            let head = self.eval(f, env)?;
            return Ok(self.app2(head, b, last));
        }
        let c = self.eval(p.b(), env)?;
        f = p.a();
        p = self.p.expr(f);
        if p.tag() != TAG_APP {
            let head = self.eval(f, env)?;
            return Ok(self.fixed(head, &[c, b, last]));
        }
        let d = self.eval(p.b(), env)?;
        f = p.a();
        p = self.p.expr(f);
        if p.tag() != TAG_APP {
            let head = self.eval(f, env)?;
            return Ok(self.fixed(head, &[d, c, b, last]));
        }
        let mut stack = [0u32; 16];
        stack[15] = last;
        stack[14] = b;
        stack[13] = c;
        stack[12] = d;
        call = p;
        for at in (0..12).rev() {
            stack[at] = self.eval(call.b(), env)?;
            let next_f = call.a();
            call = self.p.expr(next_f);
            if call.tag() != TAG_APP {
                let head = self.eval(next_f, env)?;
                return Ok(self.apps(head, &stack[at..]));
            }
        }
        let mut tail = SmallArgs::from_slice(&stack);
        tail.reverse();
        loop {
            if tail.len() >= MAX_CALL_ARITY {
                return Err(V2Error::declined("application arity limit exceeded"));
            }
            tail.push(self.eval(call.b(), env)?);
            let next_f = call.a();
            call = self.p.expr(next_f);
            if call.tag() != TAG_APP {
                let head = self.eval(next_f, env)?;
                tail.reverse();
                return Ok(self.apps(head, &tail));
            }
        }
    }

    #[inline(never)]
    fn evaluate(&mut self, e: E, env: Env, key: Env, node: source::SrcExpr) -> R<V> {
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.eval_iter(e, env);
        }
        let (a, b) = (node.a(), node.b());
        if node.tag() == TAG_LET && self.p.expr(b).tag() == TAG_LET {
            return self.eval_let_chain(e, env, key);
        }
        if node.tag() == TAG_FVAR {
            if let Some(v) = self.fvar_vals.as_ref().and_then(|m| m.get(&b).copied()) {
                self.h.eval.put(e, key, v);
                return Ok(v);
            }
            return Err(V2Error::invalid("LOOSE_FVAR", "unexpected FVar in source"));
        }
        self.tick_step()?;
        self.depth += 1;
        let res: R<Val> = (|| match node.tag() {
            TAG_CONST => {
                let d = self.decl(a)?;
                if self.p.lists.get(d.params).len() != self.p.lists.get(b).len() {
                    return Err(V2Error::invalid(
                        "LEVEL_ARITY",
                        format!("incorrect universe arity for {}", self.p.display_name(a)),
                    ));
                }
                let us = if b == 0 {
                    0
                } else {
                    self.h
                        .levels
                        .apply(self.p, b, self.h.env[env as usize].sub)?
                };
                Ok(Val::Const(a, us))
            }
            TAG_SORT => {
                let u = self
                    .h
                    .levels
                    .instantiate(self.p, b, self.h.env[env as usize].sub)?;
                Ok(Val::Sort(u))
            }
            TAG_LAM => {
                let dom = self.eval(a, env)?;
                let scope = self.capture(b, env)?;
                Ok(Val::Lam(dom, scope))
            }
            TAG_PI => {
                let dom = self.eval(a, env)?;
                let scope = self.capture(b, env)?;
                Ok(Val::Pi(dom, scope))
            }
            TAG_LET => {
                let (ty_e, val_e) = self.p.lets[a as usize];
                let ty_v = self.eval(ty_e, env)?;
                let val_v = self.eval(val_e, env)?;
                let env2 = self.push(env, val_v);
                Ok(Val::Let(ty_v, val_v, self.eval(b, env2)?))
            }
            TAG_NAT => match a {
                NAT_INLINE_U32 => Ok(Val::Small(u64::from(b))),
                NAT_TABLE_U64 => Ok(Val::Small(self.p.nat64s[b as usize])),
                NAT_COLD_BIG => Ok(Val::Big(b | ABS)),
                _ => Err(V2Error::invalid("INVALID_NAT", "invalid nat encoding")),
            },
            TAG_STR => Ok(Val::Str(b)),
            TAG_PROJ => {
                let (n, idx) = self.p.projs[a as usize];
                let inner = self.eval(b, env)?;
                Ok(Val::Proj(n, idx, inner))
            }
            _ => Err(V2Error::invalid("INVALID_EXPR", "missing expression")),
        })();
        self.depth -= 1;
        let val = res?;
        let v = self.v(val);
        if matches!(node.tag(), TAG_LAM | TAG_PI) {
            self.record_memo_src(v, e);
        }
        self.h.eval.put(e, key, v);
        Ok(v)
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
    fn eval_iter(&mut self, root_e: E, root_env: Env) -> R<V> {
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
            let node = self.p.expr(cur_e);
            if node.tag() == TAG_BVAR {
                result = self.slot(cur_env, node.b())?;
            } else {
                let key = self.eval_cache_key(cur_e, cur_env);
                let cached = self.h.eval.get(cur_e, key);
                if cached != 0 {
                    result = cached;
                } else {
                    match node.tag() {
                        TAG_APP => {
                            let start = calls.len();
                            let mut cursor = node;
                            loop {
                                calls.push(cursor.b());
                                let next_f = cursor.a();
                                cursor = self.p.expr(next_f);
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
                            let sub = self.h.env[cur_env as usize].sub;
                            if self.p.lists.get(d.params).len() != self.p.lists.get(node.b()).len()
                            {
                                return Err(V2Error::invalid(
                                    "LEVEL_ARITY",
                                    format!(
                                        "incorrect universe arity for {}",
                                        self.p.display_name(node.a())
                                    ),
                                ));
                            }
                            let us = self.h.levels.apply(self.p, node.b(), sub)?;
                            let v = self.v(Val::Const(node.a(), us));
                            self.h.eval.put(cur_e, key, v);
                            result = v;
                        }
                        TAG_SORT => {
                            let u = self.h.levels.instantiate(
                                self.p,
                                node.b(),
                                self.h.env[cur_env as usize].sub,
                            )?;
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

    /// Capture-avoiding substitution `v[local := arg]` in the `Val` domain.
    pub(crate) fn replace(&mut self, v: V, local: V, arg: V) -> R<V> {
        if v == local {
            return Ok(arg);
        }
        if v < local || arg == local {
            return Ok(v);
        }
        if let Val::Local(i, _) = self.node(local) {
            if absent(self.top(v), i) {
                return Ok(v);
            }
        }
        if let Some(&r) = self.h.replaced.get(&(v, local, arg)) {
            return Ok(r);
        }
        if self.depth >= NATIVE_DEPTH_LIMIT {
            return self.replace_iter(v, local, arg);
        }
        let r = self.with_native_frame(|this| match this.node(v) {
            Val::App(f, ..) => {
                let mut xs = this.args(v);
                let g = this.replace(f, local, arg)?;
                for x in xs.iter_mut() {
                    *x = this.replace(*x, local, arg)?;
                }
                Ok(this.apps(g, &xs))
            }
            Val::Proj(n, i, x) => {
                let nx = this.replace(x, local, arg)?;
                Ok(this.v(Val::Proj(n, i, nx)))
            }
            Val::Lam(d, s) => {
                let nd = this.replace(d, local, arg)?;
                let ns = this.replace_scope(s, local, arg, nd)?;
                Ok(this.v(Val::Lam(nd, ns)))
            }
            Val::Pi(d, s) => {
                let nd = this.replace(d, local, arg)?;
                let ns = this.replace_scope(s, local, arg, nd)?;
                Ok(this.v(Val::Pi(nd, ns)))
            }
            Val::Let(d, x, b) => {
                let nd = this.replace(d, local, arg)?;
                let nx = this.replace(x, local, arg)?;
                let nb = this.replace(b, local, arg)?;
                Ok(this.v(Val::Let(nd, nx, nb)))
            }
            Val::Sort(_)
            | Val::Local(..)
            | Val::Const(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_) => Ok(v),
        })?;
        self.h.replaced.insert((v, local, arg), r);
        Ok(r)
    }

    #[cold]
    fn replace_iter(&mut self, root: V, local: V, arg: V) -> R<V> {
        self.with_depth_guard(|this| this.replace_iter_inner(root, local, arg))
    }

    #[cold]
    fn replace_iter_inner(&mut self, root: V, local: V, arg: V) -> R<V> {
        enum Frame {
            App {
                orig: V,
                pending: Vec<V>,
                done: Vec<V>,
            },
            Proj {
                orig: V,
                name: Name,
                idx: u32,
            },
            Let1 {
                orig: V,
                x: V,
                b: V,
            },
            Let2 {
                orig: V,
                nd: V,
                b: V,
            },
            Let3 {
                orig: V,
                nd: V,
                nx: V,
            },
            BinderDom {
                orig: V,
                is_pi: bool,
                scope: Scope,
            },
            BinderAbsBody {
                orig: V,
                is_pi: bool,
                nd: V,
                bound: V,
            },
            BinderEnv {
                orig: V,
                is_pi: bool,
                nd: V,
                body_e: E,
                root_env: Env,
                pending: Vec<V>,
                done: Vec<V>,
            },
        }

        let local_id = match self.node(local) {
            Val::Local(i, _) => Some(i),
            Val::Sort(_)
            | Val::Const(..)
            | Val::App(..)
            | Val::Pi(..)
            | Val::Lam(..)
            | Val::Let(..)
            | Val::Proj(..)
            | Val::Small(_)
            | Val::Big(_)
            | Val::Str(_) => None,
        };

        let mut stack: Vec<Frame> = Vec::with_capacity(64);
        let mut cur = root;
        let mut result: V;

        'dispatch: loop {
            if stack.len() as u32 + self.depth >= MAX_SEMANTIC_DEPTH {
                return Err(self.semantic_depth_exceeded());
            }
            self.tick_step()?;
            if cur == local {
                result = arg;
            } else if cur < local
                || arg == local
                || local_id.is_some_and(|i| absent(self.top(cur), i))
            {
                result = cur;
            } else if let Some(&cached) = self.h.replaced.get(&(cur, local, arg)) {
                result = cached;
            } else {
                match self.node(cur) {
                    Val::App(f, ..) => {
                        let slice = self.slice(cur);
                        let mut pending = Vec::with_capacity(slice.len());
                        for &x in slice.iter().rev() {
                            pending.push(x);
                        }
                        let cap = slice.len() + 1;
                        stack.push(Frame::App {
                            orig: cur,
                            pending,
                            done: Vec::with_capacity(cap),
                        });
                        cur = f;
                        continue 'dispatch;
                    }
                    Val::Proj(name, idx, x) => {
                        stack.push(Frame::Proj {
                            orig: cur,
                            name,
                            idx,
                        });
                        cur = x;
                        continue 'dispatch;
                    }
                    Val::Let(d, x, b) => {
                        stack.push(Frame::Let1 { orig: cur, x, b });
                        cur = d;
                        continue 'dispatch;
                    }
                    Val::Lam(d, scope) => {
                        stack.push(Frame::BinderDom {
                            orig: cur,
                            is_pi: false,
                            scope,
                        });
                        cur = d;
                        continue 'dispatch;
                    }
                    Val::Pi(d, scope) => {
                        stack.push(Frame::BinderDom {
                            orig: cur,
                            is_pi: true,
                            scope,
                        });
                        cur = d;
                        continue 'dispatch;
                    }
                    Val::Sort(_)
                    | Val::Local(..)
                    | Val::Const(..)
                    | Val::Small(_)
                    | Val::Big(_)
                    | Val::Str(_) => {
                        result = cur;
                    }
                }
            }

            while let Some(frame) = stack.pop() {
                match frame {
                    Frame::App {
                        orig,
                        mut pending,
                        mut done,
                    } => {
                        done.push(result);
                        if let Some(next_v) = pending.pop() {
                            stack.push(Frame::App {
                                orig,
                                pending,
                                done,
                            });
                            cur = next_v;
                            continue 'dispatch;
                        }
                        let r = self.apps(done[0], &done[1..]);
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                    Frame::Proj { orig, name, idx } => {
                        let r = self.v(Val::Proj(name, idx, result));
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                    Frame::Let1 { orig, x, b } => {
                        stack.push(Frame::Let2 {
                            orig,
                            nd: result,
                            b,
                        });
                        cur = x;
                        continue 'dispatch;
                    }
                    Frame::Let2 { orig, nd, b } => {
                        stack.push(Frame::Let3 {
                            orig,
                            nd,
                            nx: result,
                        });
                        cur = b;
                        continue 'dispatch;
                    }
                    Frame::Let3 { orig, nd, nx } => {
                        let r = self.v(Val::Let(nd, nx, result));
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                    Frame::BinderDom { orig, is_pi, scope } => {
                        let nd = result;
                        if (scope.0 & ABS) != 0 {
                            let y = scope.0 & !ABS;
                            if y == local {
                                let node = if is_pi {
                                    Val::Pi(nd, scope)
                                } else {
                                    Val::Lam(nd, scope)
                                };
                                let r = self.v(node);
                                self.h.replaced.insert((orig, local, arg), r);
                                result = r;
                            } else if !self.captures(arg, y) {
                                stack.push(Frame::BinderAbsBody {
                                    orig,
                                    is_pi,
                                    nd,
                                    bound: y,
                                });
                                cur = scope.1;
                                continue 'dispatch;
                            } else {
                                // Rare capture-avoiding alpha rename: delegate to `replace_scope`
                                // with the authoritative substituted outer domain `nd`.
                                let ns = self.replace_scope(scope, local, arg, nd)?;
                                let node = if is_pi {
                                    Val::Pi(nd, ns)
                                } else {
                                    Val::Lam(nd, ns)
                                };
                                let r = self.v(node);
                                self.h.replaced.insert((orig, local, arg), r);
                                result = r;
                            }
                        } else {
                            let mut env = scope.1;
                            let mut slots = Vec::new();
                            while self.h.env[env as usize].slot != 0 {
                                let row = self.h.env[env as usize];
                                slots.push(row.slot);
                                env = row.parent();
                            }
                            if let Some(first_slot) = slots.pop() {
                                let cap = slots.len() + 1;
                                stack.push(Frame::BinderEnv {
                                    orig,
                                    is_pi,
                                    nd,
                                    body_e: scope.0,
                                    root_env: env,
                                    pending: slots,
                                    done: Vec::with_capacity(cap),
                                });
                                cur = first_slot;
                                continue 'dispatch;
                            } else {
                                let node = if is_pi {
                                    Val::Pi(nd, scope)
                                } else {
                                    Val::Lam(nd, scope)
                                };
                                let r = self.v(node);
                                self.h.replaced.insert((orig, local, arg), r);
                                result = r;
                            }
                        }
                    }
                    Frame::BinderAbsBody {
                        orig,
                        is_pi,
                        nd,
                        bound,
                    } => {
                        let ns = Scope(ABS | bound, result);
                        let node = if is_pi {
                            Val::Pi(nd, ns)
                        } else {
                            Val::Lam(nd, ns)
                        };
                        let r = self.v(node);
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                    Frame::BinderEnv {
                        orig,
                        is_pi,
                        nd,
                        body_e,
                        root_env,
                        mut pending,
                        mut done,
                    } => {
                        done.push(result);
                        if let Some(next_slot) = pending.pop() {
                            stack.push(Frame::BinderEnv {
                                orig,
                                is_pi,
                                nd,
                                body_e,
                                root_env,
                                pending,
                                done,
                            });
                            cur = next_slot;
                            continue 'dispatch;
                        }
                        let mut env = root_env;
                        for &slot in &done {
                            env = self.push(env, slot);
                        }
                        let ns = Scope(body_e, env);
                        let node = if is_pi {
                            Val::Pi(nd, ns)
                        } else {
                            Val::Lam(nd, ns)
                        };
                        let r = self.v(node);
                        self.h.replaced.insert((orig, local, arg), r);
                        result = r;
                    }
                }
            }
            return Ok(result);
        }
    }

    pub(crate) fn captures(&self, v: V, y: V) -> bool {
        if v <= y {
            return v == y;
        }
        let Val::Local(i, _) = self.node(y) else {
            unreachable!("captures expects Local")
        };
        if absent(self.top(v), i) {
            return false;
        }
        let mut todo: Vec<V> = vec![v];
        let mut seen: Set<V> = Set::default();
        while let Some(t) = todo.pop() {
            if t == y {
                return true;
            }
            if t < y || !seen.insert(t) {
                continue;
            }
            match self.node(t) {
                Val::App(f, ..) => {
                    todo.push(f);
                    todo.extend_from_slice(self.slice(t));
                }
                Val::Proj(_, _, a) => todo.push(a),
                Val::Let(d, x, b) => {
                    todo.push(d);
                    todo.push(x);
                    todo.push(b);
                }
                Val::Lam(d, s) | Val::Pi(d, s) => {
                    todo.push(d);
                    if (s.0 & ABS) != 0 {
                        if (s.0 & !ABS) != y {
                            todo.push(s.1);
                        }
                    } else {
                        let mut env = s.1;
                        while self.h.env[env as usize].slot != 0 {
                            let row = self.h.env[env as usize];
                            todo.push(row.slot);
                            env = row.parent();
                        }
                    }
                }
                Val::Sort(_)
                | Val::Local(..)
                | Val::Const(..)
                | Val::Small(_)
                | Val::Big(_)
                | Val::Str(_) => {}
            }
        }
        false
    }

    /// Substitute `x := a` into binder scope `s`, given the already-substituted outer
    /// domain `nd` of the enclosing `Val::Pi(nd, s)` / `Val::Lam(nd, s)`.
    ///
    /// # Binder Domain Invariant (`ABS` scopes)
    /// For `Scope(ABS | y, body)`, the enclosing `Val::Pi(d, s)` / `Val::Lam(d, s)` owns
    /// the sole authoritative binder domain `d`. The abstracted token `y` is strictly an
    /// opaque binder placeholder that is never extracted as a typed local (`same_syntax`,
    /// `infer`, `equality`, `inductive`, and `readback` always open scopes via `inst` with
    /// a fresh local of type `d` or a checked argument of type `d`).
    ///
    /// Leaving `y` unrefreshed on the non-capturing path preserves O(N) linear substitution
    /// on deep dependent telescopes (eagerly refreshing `y` on every dependent binder causes
    /// O(2^N) blowup because `replace(s.1, y, z)` triggers recursive re-renaming at every
    /// nested binder). On the capture-avoiding path (`self.captures(a, y)`), the fresh
    /// binder `z` is created directly from the authoritative substituted domain `nd` rather
    /// than `y`'s original stored type, so chained non-capturing + capturing substitutions
    /// always keep `local_type(z) == nd`.
    fn replace_scope(&mut self, s: Scope, x: V, a: V, nd: V) -> R<Scope> {
        if (s.0 & ABS) != 0 {
            let y = s.0 & !ABS;
            if x == y {
                return Ok(s);
            }
            if !self.captures(a, y) {
                return Ok(Scope(s.0, self.replace(s.1, x, a)?));
            }
            let z = self.local(nd);
            let t = self.replace(s.1, y, z)?;
            return Ok(Scope(ABS | z, self.replace(t, x, a)?));
        }
        let mut env = s.1;
        let mut args = SmallArgs::new();
        while self.h.env[env as usize].slot != 0 {
            let row = self.h.env[env as usize];
            args.push(self.replace(row.slot, x, a)?);
            env = row.parent();
        }
        for &k in args.iter().rev() {
            env = self.push(env, k);
        }
        Ok(Scope(s.0, env))
    }

    fn check_group(&mut self, g: source::Group) -> R<usize> {
        let first_decl = self.p.decls[g.first as usize];
        self.steps = 0;
        self.depth = 0;
        self.budget = u64::MAX;
        self.in_speculate = false;
        self.limit = g.first;
        self.allow_partials = false;
        let res = match first_decl.kind {
            DeclKind::Ind(_) => self.inductive(g),
            DeclKind::Axiom
            | DeclKind::Def { .. }
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => self.declaration(first_decl),
        };
        if let Err(err) = res {
            let name = self.p.display_name(first_decl.name);
            return Err(err.at(&name));
        }
        self.h.maybe_clear();
        Ok((g.end - g.first) as usize)
    }

    fn check_partial_type(&mut self, d: DeclEntry) -> R<()> {
        self.steps = 0;
        self.depth = 0;
        self.budget = u64::MAX;
        self.in_speculate = false;
        self.limit = self.p.decls.len() as u32;
        self.allow_partials = true;
        if let Err(err) = self.declaration_type_only(d) {
            let name = self.p.display_name(d.name);
            return Err(err.at(&name));
        }
        self.h.maybe_clear();
        Ok(())
    }

    fn check_partial_body(&mut self, d: DeclEntry) -> R<()> {
        self.steps = 0;
        self.depth = 0;
        self.budget = u64::MAX;
        self.in_speculate = false;
        self.limit = self.p.decls.len() as u32;
        self.allow_partials = true;
        if let Err(err) = self.declaration_body_only(d) {
            let name = self.p.display_name(d.name);
            return Err(err.at(&name));
        }
        self.h.maybe_clear();
        Ok(())
    }

    fn check_extra_theorem(&mut self, d: DeclEntry) -> R<()> {
        self.steps = 0;
        self.depth = 0;
        self.budget = u64::MAX;
        self.in_speculate = false;
        self.limit = self.p.decls.len() as u32;
        self.allow_partials = false;
        if let Err(err) = self.declaration(d) {
            let name = self.p.display_name(d.name);
            return Err(err.at(&name));
        }
        self.h.maybe_clear();
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Timer {
    #[cfg(feature = "native-io")]
    start: Instant,
}

impl Timer {
    #[inline]
    fn now() -> Self {
        Self {
            #[cfg(feature = "native-io")]
            start: Instant::now(),
        }
    }

    #[inline]
    fn elapsed(self) -> Duration {
        #[cfg(feature = "native-io")]
        {
            self.start.elapsed()
        }
        #[cfg(not(feature = "native-io"))]
        {
            Duration::ZERO
        }
    }
}

#[inline]
fn resolve_threads(requested: usize) -> usize {
    #[cfg(feature = "native-io")]
    {
        let hw = std::thread::available_parallelism().map_or(1, |n| n.get());
        let ceiling = hw.clamp(16, 256);
        if requested == 0 {
            hw.clamp(1, ceiling)
        } else {
            requested.clamp(1, ceiling)
        }
    }
    #[cfg(not(feature = "native-io"))]
    {
        let _ = requested;
        1
    }
}

fn run_groups(
    program: &ProgramView<'_>,
    groups: &[source::Group],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
) -> R<usize> {
    if groups.is_empty() {
        return Ok(0);
    }
    let eff = workers.min(groups.len());
    if eff <= 1 {
        let mut checker = Check::new(program, prim.clone(), naturals);
        let mut checked = 0usize;
        for &g in groups {
            checked += checker.check_group(g)?;
        }
        return Ok(checked);
    }
    #[cfg(feature = "native-io")]
    {
        run_parallel_groups(program, groups, prim, naturals, eff)
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

fn run_compiler_partials(
    program: &ProgramView<'_>,
    partials: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
) -> R<usize> {
    if partials.is_empty() {
        return Ok(0);
    }
    // Pass 2a (all types) MUST complete before Pass 2b (all bodies) so cross-partial
    // references (`csimp` signatures) only observe validated `Sort` types.
    let eff = workers.min(partials.len());
    if eff <= 1 || partials.len() < 16 {
        let mut checker = Check::new(program, prim.clone(), naturals);
        for &d in partials {
            checker.check_partial_type(d)?;
        }
        for &d in partials {
            checker.check_partial_body(d)?;
        }
        return Ok(partials.len());
    }
    #[cfg(feature = "native-io")]
    {
        run_parallel_entries(program, partials, prim, naturals, eff, |c, d| {
            c.check_partial_type(d)
        })?;
        run_parallel_entries(program, partials, prim, naturals, eff, |c, d| {
            c.check_partial_body(d)
        })?;
        Ok(partials.len())
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

fn run_theorems(
    program: &ProgramView<'_>,
    entries: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
) -> R<usize> {
    if entries.is_empty() {
        return Ok(0);
    }
    let eff = workers.min(entries.len());
    if eff <= 1 || entries.len() < 8 {
        let mut checker = Check::new(program, prim.clone(), naturals);
        for &d in entries {
            checker.check_extra_theorem(d)?;
        }
        return Ok(entries.len());
    }
    #[cfg(feature = "native-io")]
    {
        run_parallel_entries(program, entries, prim, naturals, eff, |c, d| {
            c.check_extra_theorem(d)
        })?;
        Ok(entries.len())
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

/// Reusable per-worker `Heap` + `ComputeScratch` slot owned by `V2Session` across waves.
struct WorkerSlot {
    heap: Option<Heap>,
    compute: Option<ComputeScratch>,
    dirty: bool,
}

impl WorkerSlot {
    fn new() -> Self {
        Self {
            heap: None,
            compute: None,
            dirty: false,
        }
    }

    fn take_clean(&mut self) -> (Heap, Option<ComputeScratch>) {
        let mut heap = self.heap.take().unwrap_or_default();
        let mut compute = self.compute.take();
        if self.dirty {
            heap.clear_for_wave_reuse();
            if let Some(c) = compute.as_mut() {
                c.clear_for_new_program();
            }
            self.dirty = false;
        }
        (heap, compute)
    }

    fn put_back(&mut self, heap: Heap, compute: Option<ComputeScratch>, dirty: bool) {
        self.heap = Some(heap);
        self.compute = compute;
        self.dirty = dirty;
    }
}

fn run_durable_wave_with_slots(
    program: &ProgramView<'_>,
    groups: &[source::Group],
    partials: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    slots: &mut [WorkerSlot],
    workers: usize,
) -> R<usize> {
    let has_partials = program.first_decline.is_none() && !partials.is_empty();
    if groups.is_empty() && !has_partials {
        return Ok(0);
    }
    let max_work = groups
        .len()
        .max(if has_partials { partials.len() } else { 0 });
    let eff = workers.min(max_work).min(slots.len()).max(1);
    if eff <= 1 {
        let (heap, compute) = slots[0].take_clean();
        let mut checker = Check::with_heap(program, prim.clone(), naturals, heap, compute);
        let res = (|| -> R<usize> {
            let mut checked = 0usize;
            for &g in groups {
                checked += checker.check_group(g)?;
            }
            if has_partials {
                for &d in partials {
                    checker.check_partial_type(d)?;
                }
                for &d in partials {
                    checker.check_partial_body(d)?;
                }
                // Phase 2b ran with `allow_partials = true`; clear cached partial
                // constants before subsequent logical theorem verification.
                checker.h.clear();
                if let Some(c) = checker.compute.as_mut() {
                    c.clear_for_new_program();
                }
                checked += partials.len();
            }
            Ok(checked)
        })();
        slots[0].put_back(checker.h, checker.compute, res.is_err());
        return res;
    }

    #[cfg(feature = "native-io")]
    {
        const WORKER_STACK: usize = 8 * 1024 * 1024;
        let has_groups = !groups.is_empty();
        let plan = DualQueuePlan::build(program, groups, eff);
        let q1_next = AtomicUsize::new(0);
        let g_earliest_err = AtomicU32::new(u32::MAX);

        let p2a_next = AtomicUsize::new(0);
        let p2a_earliest_err = AtomicU32::new(u32::MAX);
        let p2b_next = AtomicUsize::new(0);
        let p2b_earliest_err = AtomicU32::new(u32::MAX);

        let barrier = PhaseBarrier::new(eff);

        std::thread::scope(|scope| {
            let mut spawn_guard = BarrierAbortGuard {
                barrier: &barrier,
                armed: true,
            };
            let mut joins = Vec::with_capacity(eff);
            for (worker_id, slot) in slots[..eff].iter_mut().enumerate() {
                let plan = &plan;
                let q1_next = &q1_next;
                let g_earliest_err = &g_earliest_err;
                let p2a_next = &p2a_next;
                let p2a_earliest_err = &p2a_earliest_err;
                let p2b_next = &p2b_next;
                let p2b_earliest_err = &p2b_earliest_err;
                let barrier = &barrier;
                let prim = prim.clone();
                let join = std::thread::Builder::new()
                    .name(format!("kernel-v2-w-{worker_id}"))
                    .stack_size(WORKER_STACK)
                    .spawn_scoped(scope, move || -> (usize, Option<(u32, V2Error)>) {
                        let mut guard = BarrierAbortGuard {
                            barrier,
                            armed: true,
                        };
                        let (heap, compute) = slot.take_clean();
                        let mut checker = Check::with_heap(program, prim, naturals, heap, compute);

                        let (checked_g, err_g) = if has_groups {
                            run_dual_queue_worker(
                                &mut checker,
                                groups,
                                plan,
                                worker_id,
                                q1_next,
                                g_earliest_err,
                            )
                        } else {
                            (0, None)
                        };
                        if !has_partials {
                            slot.put_back(checker.h, checker.compute, err_g.is_some());
                            guard.armed = false;
                            return (checked_g, err_g);
                        }
                        if has_groups {
                            if !barrier.wait() {
                                slot.put_back(checker.h, checker.compute, true);
                                guard.armed = false;
                                return (checked_g, err_g);
                            }
                            if g_earliest_err.load(Ordering::Acquire) != u32::MAX {
                                slot.put_back(checker.h, checker.compute, true);
                                guard.armed = false;
                                return (checked_g, err_g);
                            }
                        }

                        let err_2a = run_tapered_entries_worker(
                            &mut checker,
                            partials,
                            eff,
                            p2a_next,
                            p2a_earliest_err,
                            &|c, d| c.check_partial_type(d),
                        );
                        if !barrier.wait() {
                            slot.put_back(checker.h, checker.compute, true);
                            guard.armed = false;
                            return (checked_g, err_2a);
                        }
                        if p2a_earliest_err.load(Ordering::Acquire) != u32::MAX {
                            slot.put_back(checker.h, checker.compute, true);
                            guard.armed = false;
                            return (checked_g, err_2a);
                        }

                        let err_2b = run_tapered_entries_worker(
                            &mut checker,
                            partials,
                            eff,
                            p2b_next,
                            p2b_earliest_err,
                            &|c, d| c.check_partial_body(d),
                        );
                        // Phase 2b ran with `allow_partials = true`; clear cached partial
                        // constants before subsequent logical theorem verification.
                        checker.h.clear();
                        if let Some(c) = checker.compute.as_mut() {
                            c.clear_for_new_program();
                        }
                        slot.put_back(checker.h, checker.compute, err_2b.is_some());
                        guard.armed = false;
                        (checked_g, err_2b)
                    })
                    .map_err(|e| {
                        V2Error::declined(format!("failed to spawn worker thread: {e}"))
                    })?;
                joins.push(join);
            }
            spawn_guard.armed = false;

            let mut best_err: Option<(u32, V2Error)> = None;
            let mut total_checked = 0usize;
            let mut panicked = false;
            for join in joins {
                match join.join() {
                    Ok((n, err_opt)) => {
                        total_checked += n;
                        if let Some((idx, e)) = err_opt {
                            record_earliest_err(&mut best_err, idx, e);
                        }
                    }
                    Err(_) => {
                        panicked = true;
                    }
                }
            }
            if let Some((_, err)) = best_err {
                return Err(err);
            }
            if panicked {
                return Err(V2Error::declined("kernel_v2 worker thread panicked"));
            }
            if has_partials {
                total_checked += partials.len();
            }
            Ok(total_checked)
        })
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

/// Run wave theorem verification using warm durable worker slots, then clear every used
/// worker slot in parallel right before returning so zero ephemeral `ExprId`s survive
/// `OwnedProgram::rollback_ephemeral` and peak RSS drops immediately.
fn run_theorems_with_slots(
    program: &ProgramView<'_>,
    entries: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    slots: &mut [WorkerSlot],
    workers: usize,
) -> R<usize> {
    if entries.is_empty() {
        return Ok(0);
    }
    let eff = if entries.len() < 8 {
        1
    } else {
        workers.min(entries.len()).min(slots.len()).max(1)
    };
    for slot in &mut slots[eff..] {
        slot.compute = None;
    }
    if eff <= 1 {
        let (heap, compute) = slots[0].take_clean();
        let mut checker = Check::with_heap(program, prim.clone(), naturals, heap, compute);
        let res = (|| -> R<usize> {
            for &d in entries {
                checker.check_extra_theorem(d)?;
            }
            Ok(entries.len())
        })();
        checker.h.clear_for_wave_reuse();
        slots[0].put_back(checker.h, None, false);
        return res;
    }

    #[cfg(feature = "native-io")]
    {
        const WORKER_STACK: usize = 8 * 1024 * 1024;
        let next = AtomicUsize::new(0);
        let earliest_err = AtomicU32::new(u32::MAX);

        std::thread::scope(|scope| {
            let mut joins = Vec::with_capacity(eff);
            for (worker_id, slot) in slots[..eff].iter_mut().enumerate() {
                let next = &next;
                let earliest_err = &earliest_err;
                let prim = prim.clone();
                let join = std::thread::Builder::new()
                    .name(format!("kernel-v2-t-{worker_id}"))
                    .stack_size(WORKER_STACK)
                    .spawn_scoped(scope, move || -> Option<(u32, V2Error)> {
                        let (heap, compute) = slot.take_clean();
                        let mut checker = Check::with_heap(program, prim, naturals, heap, compute);
                        let err_opt = run_tapered_entries_worker(
                            &mut checker,
                            entries,
                            eff,
                            next,
                            earliest_err,
                            &|c, d| c.check_extra_theorem(d),
                        );
                        checker.h.clear_for_wave_reuse();
                        slot.put_back(checker.h, None, false);
                        err_opt
                    })
                    .map_err(|e| {
                        V2Error::declined(format!("failed to spawn worker thread: {e}"))
                    })?;
                joins.push(join);
            }

            let mut best_err: Option<(u32, V2Error)> = None;
            let mut panicked = false;
            for join in joins {
                match join.join() {
                    Ok(err_opt) => {
                        if let Some((idx, e)) = err_opt {
                            record_earliest_err(&mut best_err, idx, e);
                        }
                    }
                    Err(_) => {
                        panicked = true;
                    }
                }
            }
            if let Some((_, err)) = best_err {
                return Err(err);
            }
            if panicked {
                return Err(V2Error::declined("kernel_v2 worker thread panicked"));
            }
            Ok(entries.len())
        })
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

/// Verify an immutable `GlobalArena` using the unified single-value-domain `kernel_v2`.
/// One-shot arena verification that immediately releases `GlobalArena::expr_hot` and expression
/// lookup tables right after lowering into compact 8-byte `SrcExpr` tables, cutting peak
/// expression residency during checking from ~28 B/expr down to ~10 B/expr (`SrcExpr` + `uses`).
pub fn check_arena_v2_consuming(
    arena: &mut GlobalArena,
    config: CheckConfig,
) -> (KernelOutcome, CheckStats) {
    let mut stats = CheckStats {
        total_decls: arena.decls.len(),
        ..CheckStats::default()
    };
    let setup_start = Timer::now();
    let workers = resolve_threads(config.num_threads);
    let owned = match OwnedProgram::from_arena(arena, config.policy, workers) {
        Ok(p) => p,
        Err(err) => {
            stats.dag_time = setup_start.elapsed();
            return (err.into_outcome(), stats);
        }
    };
    if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
        if let Err(outcome) =
            validate_extra_theorems_against_arena(arena, &arena.extra_theorems, arena.decls.len())
        {
            stats.dag_time = setup_start.elapsed();
            return (outcome, stats);
        }
        if let Err(outcome) = check_reexport_and_upgrade_cycles(arena, &[], &arena.extra_theorems) {
            stats.dag_time = setup_start.elapsed();
            return (outcome, stats);
        }
    }
    // Lowering and pre-validation are complete; drop 16B `expr_hot` + hash tables before checking!
    arena.release_expr_hot_and_tables();

    let program = owned.view(arena);
    stats.unsafe_skipped = program.unsafe_skipped;
    stats.trust_axioms = program.trust_axioms;
    stats.inductive_blocks = program.inductive_block_count;
    stats.dag_time = setup_start.elapsed();

    let check_start = Timer::now();
    let prim = Primitives::new(&program);
    let naturals = SharedNaturals::default();

    let checked_res: R<usize> = run_program_phases(&program, &prim, &naturals, workers);

    stats.check_time = check_start.elapsed();
    match checked_res {
        Ok(checked) => {
            stats.safe_checked = checked;
            if let Some(decline_name) = program.first_decline {
                return (
                    KernelOutcome::Declined(format!(
                        "unsupported compiler axiom: {}",
                        format_name(arena, decline_name)
                    )),
                    stats,
                );
            }
            (KernelOutcome::Accepted, stats)
        }
        Err(e) => (e.into_outcome(), stats),
    }
}

pub fn check_arena_v2(arena: &GlobalArena, config: CheckConfig) -> (KernelOutcome, CheckStats) {
    let mut stats = CheckStats {
        total_decls: arena.decls.len(),
        ..CheckStats::default()
    };
    let setup_start = Timer::now();
    let workers = resolve_threads(config.num_threads);
    let owned = match OwnedProgram::from_arena(arena, config.policy, workers) {
        Ok(p) => p,
        Err(err) => {
            stats.dag_time = setup_start.elapsed();
            return (err.into_outcome(), stats);
        }
    };
    if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
        if let Err(outcome) =
            validate_extra_theorems_against_arena(arena, &arena.extra_theorems, arena.decls.len())
        {
            stats.dag_time = setup_start.elapsed();
            return (outcome, stats);
        }
        if let Err(outcome) = check_reexport_and_upgrade_cycles(arena, &[], &arena.extra_theorems) {
            stats.dag_time = setup_start.elapsed();
            return (outcome, stats);
        }
    }
    let program = owned.view(arena);
    stats.unsafe_skipped = program.unsafe_skipped;
    stats.trust_axioms = program.trust_axioms;
    stats.inductive_blocks = program.inductive_block_count;
    stats.dag_time = setup_start.elapsed();

    let check_start = Timer::now();
    let prim = Primitives::new(&program);
    let naturals = SharedNaturals::default();

    let checked_res: R<usize> = run_program_phases(&program, &prim, &naturals, workers);

    stats.check_time = check_start.elapsed();
    match checked_res {
        Ok(checked) => {
            stats.safe_checked = checked;
            if let Some(decline_name) = program.first_decline {
                return (
                    KernelOutcome::Declined(format!(
                        "unsupported compiler axiom: {}",
                        format_name(arena, decline_name)
                    )),
                    stats,
                );
            }
            (KernelOutcome::Accepted, stats)
        }
        Err(e) => (e.into_outcome(), stats),
    }
}

/// Execute all verification phases (`groups`, `compiler_partials` Pass 2a + 2b, and
/// `extra_theorems`) inside a single scoped worker pool so `Check` + `Heap` + `ComputeScratch`
/// persist across phases without repeated OS thread spawn/teardown overhead.
fn run_program_phases(
    program: &ProgramView<'_>,
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
) -> R<usize> {
    let has_partials = program.first_decline.is_none() && !program.compiler_partials.is_empty();
    let has_extras = program.first_decline.is_none() && !program.extra_theorems.is_empty();
    let max_work = program
        .groups
        .len()
        .max(if has_partials {
            program.compiler_partials.len()
        } else {
            0
        })
        .max(if has_extras {
            program.extra_theorems.len()
        } else {
            0
        });
    if max_work == 0 {
        return Ok(0);
    }
    let eff = workers.min(max_work);
    if eff <= 1 {
        let mut checker =
            Check::with_heap(program, prim.clone(), naturals, Heap::for_workers(1), None);
        let mut checked = 0usize;
        for &g in program.groups.iter() {
            checked += checker.check_group(g)?;
        }
        if has_partials {
            for &d in program.compiler_partials.iter() {
                checker.check_partial_type(d)?;
            }
            for &d in program.compiler_partials.iter() {
                checker.check_partial_body(d)?;
            }
            checked += program.compiler_partials.len();
            if has_extras {
                // Phase 2a/2b ran with `allow_partials = true`; clear cached partial
                // constants before checking logical `extra_theorems`.
                checker.h.clear();
            }
        }
        if has_extras {
            for &d in program.extra_theorems.iter() {
                checker.check_extra_theorem(d)?;
            }
            checked += program.extra_theorems.len();
        }
        return Ok(checked);
    }
    #[cfg(feature = "native-io")]
    {
        run_parallel_program_phases(program, prim, naturals, eff, has_partials, has_extras)
    }
    #[cfg(not(feature = "native-io"))]
    {
        unreachable!()
    }
}

#[cfg(feature = "native-io")]
struct PhaseBarrierState {
    generation: usize,
    arrived: usize,
    aborted: bool,
}

/// Abortable reusable barrier so spawn errors or panics can never deadlock waiting workers.
#[cfg(feature = "native-io")]
struct PhaseBarrier {
    total: usize,
    state: Mutex<PhaseBarrierState>,
    cv: Condvar,
}

#[cfg(feature = "native-io")]
impl PhaseBarrier {
    fn new(total: usize) -> Self {
        Self {
            total,
            state: Mutex::new(PhaseBarrierState {
                generation: 0,
                arrived: 0,
                aborted: false,
            }),
            cv: Condvar::new(),
        }
    }

    fn wait(&self) -> bool {
        let mut s = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if s.aborted {
            return false;
        }
        let generation = s.generation;
        s.arrived += 1;
        if s.arrived == self.total {
            s.arrived = 0;
            s.generation = generation.wrapping_add(1);
            self.cv.notify_all();
            return true;
        }
        while s.generation == generation && !s.aborted {
            s = match self.cv.wait(s) {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
        }
        !s.aborted
    }

    fn abort(&self) {
        let mut s = match self.state.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        s.aborted = true;
        self.cv.notify_all();
    }
}

#[cfg(feature = "native-io")]
struct BarrierAbortGuard<'a> {
    barrier: &'a PhaseBarrier,
    armed: bool,
}

#[cfg(feature = "native-io")]
impl Drop for BarrierAbortGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.barrier.abort();
        }
    }
}

#[cfg(feature = "native-io")]
#[derive(Clone, Copy, Default)]
struct HeavyProofHeads {
    eq_refl: Option<u32>,
    of_decide: Option<u32>,
    decide: Option<u32>,
    bv_verify: Option<u32>,
}

#[cfg(feature = "native-io")]
impl HeavyProofHeads {
    fn from_program(program: &ProgramView<'_>) -> Self {
        Self {
            eq_refl: program.well_known.eq_refl.map(|n| n.0),
            of_decide: program.lookup_path(&["of_decide_eq_true"]),
            decide: program.lookup_path(&["Decidable", "decide"]),
            bv_verify: program.lookup_path(&[
                "Std",
                "Tactic",
                "BVDecide",
                "Reflect",
                "Bool",
                "verifyCert",
            ]),
        }
    }

    #[inline]
    fn compute_proof_bonus(
        &self,
        program: &ProgramView<'_>,
        ty: E,
        mut rhs: E,
        delta_e: u64,
    ) -> u64 {
        if self.eq_refl.is_none()
            && self.of_decide.is_none()
            && self.decide.is_none()
            && self.bv_verify.is_none()
        {
            return 4;
        }
        // Peel up to 8 outer lambdas, then up to 8 app spines to inspect the proof root head.
        let mut n_lams = 0u32;
        for _ in 0..8 {
            let n = program.expr(rhs);
            if n.tag() == TAG_LAM {
                rhs = n.b();
                n_lams += 1;
            } else {
                break;
            }
        }
        let mut cur = rhs;
        for _ in 0..8 {
            let n = program.expr(cur);
            match n.tag() {
                TAG_APP => cur = n.a(),
                TAG_CONST => {
                    let k = Some(n.a());
                    if k == self.of_decide || k == self.decide || k == self.bv_verify {
                        return 8192;
                    }
                    if k == self.eq_refl {
                        if delta_e >= 256 || n_lams == 0 {
                            // Keep computational `rfl` theorems (ground or large-delta) in Queue 1
                            // while preventing trivial syntactic `x = x` theorems from thrashing Q1.
                            let tn = program.expr(ty);
                            if tn.tag() == TAG_APP {
                                let lhs_app = program.expr(tn.a());
                                if lhs_app.tag() == TAG_APP && lhs_app.b() == tn.b() {
                                    return 4;
                                }
                            }
                            return 4096;
                        }
                        // Quantified `fun ... => Eq.refl _` theorems with non-syntactic Eq types
                        // on small compute-heavy corpora (e.g. reachability) still benefit from Q1
                        // when their body references definitions; otherwise keep them in Q2.
                        if program.groups.len() < 16_384 {
                            return 4096;
                        }
                    }
                    return 4;
                }
                _ => return 4,
            }
        }
        4
    }
}

/// O(1)-amortized static cost estimate for a verification group (inductive block or decl).
#[cfg(feature = "native-io")]
fn estimate_group_weight(
    program: &ProgramView<'_>,
    g: source::Group,
    prev_max_e: &mut u32,
    heavy_heads: &HeavyProofHeads,
) -> u64 {
    let span = (g.end - g.first) as u64;
    let first = program.decls[g.first as usize];
    let mut cur_max_e = first.ty;
    let mut bonus = 1u64;
    let mut thm_rhs: Option<E> = None;
    match first.kind {
        DeclKind::Def { rhs, height, .. } => {
            cur_max_e = cur_max_e.max(rhs);
            bonus = (height as u64).saturating_mul(32).saturating_add(4);
        }
        DeclKind::Thm(rhs) | DeclKind::Opaque(rhs) => {
            cur_max_e = cur_max_e.max(rhs);
            thm_rhs = Some(rhs);
        }
        DeclKind::Ind(ind_idx) => {
            for ix in (g.first + 1)..g.end {
                let d = program.decls[ix as usize];
                cur_max_e = cur_max_e.max(d.ty);
                if let DeclKind::Rec(rec_idx) = d.kind {
                    for rule in program.recs[rec_idx as usize].rules.iter() {
                        cur_max_e = cur_max_e.max(rule.rhs);
                    }
                }
            }
            let ind = &program.inds[ind_idx as usize];
            bonus = 256u64
                .saturating_add(span.saturating_mul(128))
                .saturating_add(
                    ((ind.ctors.len() as u64) + (ind.params as u64) + (ind.indices as u64))
                        .saturating_mul(32),
                )
                .saturating_add((ind.nested as u64).saturating_mul(128));
        }
        DeclKind::Axiom | DeclKind::Quot(_) | DeclKind::Ctor(_) | DeclKind::Rec(_) => {}
    }
    let delta_e = cur_max_e.saturating_sub(*prev_max_e) as u64;
    *prev_max_e = (*prev_max_e).max(cur_max_e);
    if let Some(rhs) = thm_rhs {
        bonus = heavy_heads.compute_proof_bonus(program, first.ty, rhs, delta_e);
    }
    delta_e.saturating_add(bonus)
}

#[cfg(feature = "native-io")]
#[repr(align(64))]
struct PartitionState {
    /// Lock-free packed `(head: u32) << 32 | (tail: u32)` range `[head, tail)` inside `plan.light`.
    bounds: AtomicU64,
}

#[cfg(feature = "native-io")]
impl PartitionState {
    #[inline]
    fn new(start: usize, end: usize) -> Self {
        let s = u32::try_from(start).expect("q2 partition start fits in u32");
        let e = u32::try_from(end).expect("q2 partition end fits in u32");
        Self {
            bounds: AtomicU64::new((u64::from(s) << 32) | u64::from(e)),
        }
    }

    #[inline(always)]
    fn unpack(raw: u64) -> (usize, usize) {
        ((raw >> 32) as usize, (raw as u32) as usize)
    }

    #[inline(always)]
    fn pack(head: usize, tail: usize) -> u64 {
        ((head as u64) << 32) | u64::from(tail as u32)
    }

    #[inline(always)]
    fn snapshot(&self) -> (usize, usize) {
        Self::unpack(self.bounds.load(Ordering::Relaxed))
    }

    #[inline(always)]
    fn reset(&self, start: usize, end: usize) {
        self.bounds.store(Self::pack(start, end), Ordering::Release);
    }

    #[inline(always)]
    fn clear_empty(&self) {
        self.bounds.store(0, Ordering::Release);
    }

    /// Owner claims an ascending batch `[head, head + take)` from the front.
    #[inline]
    fn claim_front(&self, max_batch: usize) -> Option<(usize, usize)> {
        let mut cur = self.bounds.load(Ordering::Relaxed);
        loop {
            let (head, tail) = Self::unpack(cur);
            if head >= tail {
                return None;
            }
            let rem = tail - head;
            let take = (rem / 16).clamp(1, max_batch).min(rem);
            let next = Self::pack(head + take, tail);
            match self
                .bounds
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return Some((head, head + take)),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Idle thief splits and claims the upper contiguous half `[tail - take, tail)` from the
    /// busiest victim so the thief can drain its new sub-partition strictly ascending with
    /// O(log N) total `Heap::clear()` transitions instead of wiping `Heap` on every small steal.
    #[inline]
    fn steal_upper_half(&self) -> Option<(usize, usize)> {
        let mut cur = self.bounds.load(Ordering::Relaxed);
        loop {
            let (head, tail) = Self::unpack(cur);
            if head >= tail {
                return None;
            }
            let rem = tail - head;
            let take = rem.div_ceil(2);
            let next_tail = tail - take;
            let next = Self::pack(head, next_tail);
            match self
                .bounds
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => return Some((next_tail, tail)),
                Err(actual) => cur = actual,
            }
        }
    }
}

#[cfg(feature = "native-io")]
struct DualQueuePlan {
    /// Queue 1 (Heavy-LPT): indices into `groups`, sorted descending by static weight.
    heavy: Vec<usize>,
    /// Queue 2 (Contiguous Equal-Weight Macro-Partitions): remaining indices into `groups`, strictly ascending.
    light: Vec<usize>,
    /// One contiguous partition per worker covering `0..light.len()`, with lock-free tail stealing.
    partitions: Vec<PartitionState>,
}

#[cfg(feature = "native-io")]
impl DualQueuePlan {
    fn make_partitions(
        light: &[usize],
        weights: Option<&[u64]>,
        workers: usize,
    ) -> Vec<PartitionState> {
        let w_cnt = workers.max(1);
        let q2_len = light.len();
        let mut parts = Vec::with_capacity(w_cnt);
        if q2_len == 0 {
            for _ in 0..w_cnt {
                parts.push(PartitionState::new(0, 0));
            }
            return parts;
        }
        if w_cnt == 1 || q2_len < w_cnt {
            parts.push(PartitionState::new(0, q2_len));
            for _ in 1..w_cnt {
                parts.push(PartitionState::new(q2_len, q2_len));
            }
            return parts;
        }
        let Some(ws) = weights else {
            let mut start = 0usize;
            for w in 0..w_cnt {
                let end = ((w + 1) * q2_len) / w_cnt;
                parts.push(PartitionState::new(start, end));
                start = end;
            }
            return parts;
        };
        let total_w: u128 = light.iter().map(|&gi| u128::from(ws[gi].max(1))).sum();
        let mut start = 0usize;
        let mut acc = 0u128;
        let mut idx = 0usize;
        for w in 0..w_cnt {
            if w + 1 == w_cnt {
                parts.push(PartitionState::new(start, q2_len));
                break;
            }
            let target = (total_w * ((w + 1) as u128)) / (w_cnt as u128);
            while idx < q2_len && acc < target {
                acc += u128::from(ws[light[idx]].max(1));
                idx += 1;
            }
            parts.push(PartitionState::new(start, idx));
            start = idx;
        }
        parts
    }

    fn build(program: &ProgramView<'_>, groups: &[source::Group], workers: usize) -> Self {
        let n = groups.len();
        if workers <= 1 || n < 16 {
            let light: Vec<usize> = (0..n).collect();
            let partitions = Self::make_partitions(&light, None, workers);
            return Self {
                heavy: Vec::new(),
                light,
                partitions,
            };
        }
        let mut weights = Vec::with_capacity(n);
        let mut prev_max_e = 0u32;
        let mut sum = 0u64;
        let heavy_heads = HeavyProofHeads::from_program(program);
        for &g in groups {
            let w = estimate_group_weight(program, g, &mut prev_max_e, &heavy_heads);
            weights.push(w);
            sum = sum.saturating_add(w);
        }
        let avg = sum / (n as u64);
        let heavy_threshold = avg.saturating_mul(2).max(32);
        let k_max = (workers.saturating_mul(16))
            .min(n / 4)
            .max(workers.saturating_mul(2))
            .min(256)
            .min(n);

        let mut heavy_pairs: Vec<(usize, u64)> = Vec::new();
        for (idx, &w) in weights.iter().enumerate() {
            if w >= heavy_threshold {
                heavy_pairs.push((idx, w));
            }
        }
        if heavy_pairs.is_empty() {
            let light: Vec<usize> = (0..n).collect();
            let partitions = Self::make_partitions(&light, Some(&weights), workers);
            return Self {
                heavy: Vec::new(),
                light,
                partitions,
            };
        }
        if heavy_pairs.len() > k_max {
            heavy_pairs
                .select_nth_unstable_by(k_max, |a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            heavy_pairs.truncate(k_max);
        }
        heavy_pairs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut is_heavy = vec![false; n];
        let mut heavy = Vec::with_capacity(heavy_pairs.len());
        for (idx, _) in heavy_pairs {
            is_heavy[idx] = true;
            heavy.push(idx);
        }
        let mut light = Vec::with_capacity(n - heavy.len());
        for (idx, &h) in is_heavy.iter().enumerate() {
            if !h {
                light.push(idx);
            }
        }
        let partitions = Self::make_partitions(&light, Some(&weights), workers);
        Self {
            heavy,
            light,
            partitions,
        }
    }
}

#[cfg(feature = "native-io")]
#[inline]
fn record_earliest_err(slot: &mut Option<(u32, V2Error)>, decl_idx: u32, err: V2Error) {
    if slot.as_ref().is_none_or(|(prev, _)| decl_idx < *prev) {
        *slot = Some((decl_idx, err));
    }
}

/// Worker loop for Dual-Queue Heavy-LPT (Queue 1, 1-by-1 with `h_max_decl` monotonicity guard)
/// followed by a single `Heap::clear()` transition into Contiguous Equal-Weight Queue 2
/// with tail work-stealing (preserving strict `q2_max_decl` backward-steal visibility monotonicity).
#[cfg(feature = "native-io")]
fn run_dual_queue_worker(
    checker: &mut Check<'_>,
    groups: &[source::Group],
    plan: &DualQueuePlan,
    worker_id: usize,
    q1_next: &AtomicUsize,
    earliest_err: &AtomicU32,
) -> (usize, Option<(u32, V2Error)>) {
    let mut checked = 0usize;
    let mut best_err: Option<(u32, V2Error)> = None;

    // Queue 1: Heavy-LPT (popped 1-by-1; `h_max_decl` guards non-monotonic visibility).
    let q1_len = plan.heavy.len();
    let mut h_max_decl = 0u32;
    let mut ran_q1 = false;
    if q1_len > 0 {
        loop {
            let pos = q1_next.fetch_add(1, Ordering::Relaxed);
            if pos >= q1_len {
                break;
            }
            let g = groups[plan.heavy[pos]];
            if g.first >= earliest_err.load(Ordering::Acquire) {
                continue;
            }
            if g.first < h_max_decl {
                checker.h.clear();
            }
            h_max_decl = g.first;
            ran_q1 = true;
            match checker.check_group(g) {
                Ok(n) => checked += n,
                Err(e) => {
                    earliest_err.fetch_min(g.first, Ordering::AcqRel);
                    record_earliest_err(&mut best_err, g.first, e);
                }
            }
        }
    }

    // Single Q1 -> Q2 transition clear before contiguous Queue 2.
    let q2_len = plan.light.len();
    if ran_q1 && q2_len > 0 {
        checker.h.clear();
    }
    if q2_len == 0 {
        return (checked, best_err);
    }

    // Queue 2: Contiguous equal-weight macro-partition per worker (strictly ascending `g.first`,
    // maximizing intra-module Heap/ValueCache locality) plus tail work-stealing on idle workers.
    let max_owner_batch: usize = if q2_len < 512 {
        16
    } else if q2_len < 16_384 {
        64
    } else {
        128
    };
    let mut q2_max_decl = 0u32;

    let mut run_batch = |checker: &mut Check<'_>, s: usize, e: usize| {
        if s >= e {
            return;
        }
        let first_decl = groups[plan.light[s]].first;
        if first_decl >= earliest_err.load(Ordering::Acquire) {
            return;
        }
        if first_decl < q2_max_decl {
            checker.h.clear();
            q2_max_decl = 0;
        }
        for &gi in &plan.light[s..e] {
            let g = groups[gi];
            if g.first >= earliest_err.load(Ordering::Acquire) {
                break;
            }
            q2_max_decl = g.first;
            match checker.check_group(g) {
                Ok(n) => checked += n,
                Err(e) => {
                    earliest_err.fetch_min(g.first, Ordering::AcqRel);
                    record_earliest_err(&mut best_err, g.first, e);
                    break;
                }
            }
        }
    };

    // Drain own contiguous partition monotonically from front; when empty, split the upper half
    // off the busiest remaining partition and install it as our new contiguous ascending partition.
    let num_parts = plan.partitions.len();
    loop {
        if let Some(my_part) = plan.partitions.get(worker_id) {
            while let Some((s, e)) = my_part.claim_front(max_owner_batch) {
                if groups[plan.light[s]].first >= earliest_err.load(Ordering::Acquire) {
                    my_part.clear_empty();
                    break;
                }
                run_batch(checker, s, e);
            }
        }
        if num_parts <= 1 {
            break;
        }
        let err_bound = earliest_err.load(Ordering::Acquire);
        let mut best_victim = None;
        let mut best_rem = 0usize;
        for (v, part) in plan.partitions.iter().enumerate() {
            if v == worker_id {
                continue;
            }
            let (h, t) = part.snapshot();
            let rem = t.saturating_sub(h);
            if rem > best_rem && groups[plan.light[h]].first < err_bound {
                best_rem = rem;
                best_victim = Some(v);
            }
        }
        let Some(victim) = best_victim else {
            break;
        };
        if let Some((s, e)) = plan.partitions[victim].steal_upper_half() {
            if groups[plan.light[s]].first < earliest_err.load(Ordering::Acquire) {
                // Immediately consume at least one local ascending batch before publishing any
                // remainder back into `my_part`, eliminating single-element tail-steal ping-pong
                // livelocks and avoiding redundant atomic publish/claim round-trips on small tails.
                let rem = e - s;
                let take = (rem / 16).clamp(1, max_owner_batch).min(rem);
                if s + take < e {
                    if let Some(my_part) = plan.partitions.get(worker_id) {
                        my_part.reset(s + take, e);
                    } else {
                        run_batch(checker, s, e);
                        continue;
                    }
                }
                run_batch(checker, s, s + take);
            }
        }
    }

    (checked, best_err)
}

#[cfg(feature = "native-io")]
fn run_tapered_entries_worker<F>(
    checker: &mut Check<'_>,
    entries: &[DeclEntry],
    workers: usize,
    next: &AtomicUsize,
    earliest_err: &AtomicU32,
    check_one: &F,
) -> Option<(u32, V2Error)>
where
    F: Fn(&mut Check<'_>, DeclEntry) -> R<()>,
{
    let count = entries.len();
    if count == 0 {
        return None;
    }
    let max_chunk = if count < 256 {
        8
    } else if count < 8_192 {
        32
    } else {
        512
    };
    let denom = workers.saturating_mul(4).max(1);
    let mut best_err: Option<(u32, V2Error)> = None;
    loop {
        let cur = next.load(Ordering::Relaxed);
        if cur >= count {
            break;
        }
        if (cur as u32) >= earliest_err.load(Ordering::Acquire) {
            break;
        }
        let remaining = count - cur;
        let chunk = (remaining / denom).clamp(1, max_chunk);
        let end = (cur + chunk).min(count);
        if next
            .compare_exchange_weak(cur, end, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            for (idx, &entry) in entries.iter().enumerate().take(end).skip(cur) {
                let idx_u32 = idx as u32;
                if idx_u32 >= earliest_err.load(Ordering::Acquire) {
                    break;
                }
                if let Err(e) = check_one(checker, entry) {
                    earliest_err.fetch_min(idx_u32, Ordering::AcqRel);
                    record_earliest_err(&mut best_err, idx_u32, e);
                    break;
                }
            }
        }
    }
    best_err
}

#[cfg(feature = "native-io")]
fn run_parallel_program_phases(
    program: &ProgramView<'_>,
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
    has_partials: bool,
    has_extras: bool,
) -> R<usize> {
    const WORKER_STACK: usize = 8 * 1024 * 1024;
    let plan = DualQueuePlan::build(program, &program.groups, workers);
    let q1_next = AtomicUsize::new(0);
    let g_earliest_err = AtomicU32::new(u32::MAX);

    let p2a_next = AtomicUsize::new(0);
    let p2a_earliest_err = AtomicU32::new(u32::MAX);
    let p2b_next = AtomicUsize::new(0);
    let p2b_earliest_err = AtomicU32::new(u32::MAX);
    let p3_next = AtomicUsize::new(0);
    let p3_earliest_err = AtomicU32::new(u32::MAX);

    let need_barrier = has_partials || has_extras;
    let barrier = PhaseBarrier::new(workers);

    std::thread::scope(|scope| {
        let mut spawn_guard = BarrierAbortGuard {
            barrier: &barrier,
            armed: true,
        };
        let mut joins = Vec::with_capacity(workers);
        for worker_id in 0..workers {
            let plan = &plan;
            let q1_next = &q1_next;
            let g_earliest_err = &g_earliest_err;
            let p2a_next = &p2a_next;
            let p2a_earliest_err = &p2a_earliest_err;
            let p2b_next = &p2b_next;
            let p2b_earliest_err = &p2b_earliest_err;
            let p3_next = &p3_next;
            let p3_earliest_err = &p3_earliest_err;
            let barrier = &barrier;
            let prim = prim.clone();
            let join = std::thread::Builder::new()
                .name(format!("kernel-v2-{worker_id}"))
                .stack_size(WORKER_STACK)
                .spawn_scoped(scope, move || -> (usize, Option<(u32, V2Error)>) {
                    let mut guard = BarrierAbortGuard {
                        barrier,
                        armed: true,
                    };
                    let mut checker =
                        Check::with_heap(program, prim, naturals, Heap::for_workers(workers), None);

                    // Phase 1: Safe groups (Dual-Queue Heavy-LPT + Contiguous Equal-Weight Q2).
                    let (checked_g, err_g) = run_dual_queue_worker(
                        &mut checker,
                        &program.groups,
                        plan,
                        worker_id,
                        q1_next,
                        g_earliest_err,
                    );
                    if !need_barrier {
                        guard.armed = false;
                        return (checked_g, err_g);
                    }
                    if !barrier.wait() {
                        guard.armed = false;
                        return (checked_g, err_g);
                    }
                    if g_earliest_err.load(Ordering::Acquire) != u32::MAX {
                        guard.armed = false;
                        return (checked_g, err_g);
                    }

                    // Phase 2a & 2b: Compiler-only `partial` definitions (all types, then all bodies).
                    if has_partials {
                        let err_2a = run_tapered_entries_worker(
                            &mut checker,
                            &program.compiler_partials,
                            workers,
                            p2a_next,
                            p2a_earliest_err,
                            &|c, d| c.check_partial_type(d),
                        );
                        if !barrier.wait() {
                            guard.armed = false;
                            return (checked_g, err_2a);
                        }
                        if p2a_earliest_err.load(Ordering::Acquire) != u32::MAX {
                            guard.armed = false;
                            return (checked_g, err_2a);
                        }

                        let err_2b = run_tapered_entries_worker(
                            &mut checker,
                            &program.compiler_partials,
                            workers,
                            p2b_next,
                            p2b_earliest_err,
                            &|c, d| c.check_partial_body(d),
                        );
                        if !has_extras {
                            guard.armed = false;
                            return (checked_g, err_2b);
                        }
                        if !barrier.wait() {
                            guard.armed = false;
                            return (checked_g, err_2b);
                        }
                        if p2b_earliest_err.load(Ordering::Acquire) != u32::MAX {
                            guard.armed = false;
                            return (checked_g, err_2b);
                        }
                        // Phase 2b ran with `allow_partials = true`; clear cached partial
                        // constants before Phase 3 (`allow_partials = false`).
                        checker.h.clear();
                    }

                    // Phase 3: Extra theorem proofs (logical visibility).
                    let err_3 = if has_extras {
                        run_tapered_entries_worker(
                            &mut checker,
                            &program.extra_theorems,
                            workers,
                            p3_next,
                            p3_earliest_err,
                            &|c, d| c.check_extra_theorem(d),
                        )
                    } else {
                        None
                    };
                    guard.armed = false;
                    (checked_g, err_3)
                })
                .map_err(|e| V2Error::declined(format!("failed to spawn worker thread: {e}")))?;
            joins.push(join);
        }
        spawn_guard.armed = false;

        let mut best_err: Option<(u32, V2Error)> = None;
        let mut total_checked = 0usize;
        let mut panicked = false;
        for join in joins {
            match join.join() {
                Ok((n, err_opt)) => {
                    total_checked += n;
                    if let Some((idx, e)) = err_opt {
                        record_earliest_err(&mut best_err, idx, e);
                    }
                }
                Err(_) => {
                    panicked = true;
                }
            }
        }
        if let Some((_, err)) = best_err {
            return Err(err);
        }
        if panicked {
            return Err(V2Error::declined("kernel_v2 worker thread panicked"));
        }
        if has_partials {
            total_checked += program.compiler_partials.len();
        }
        if has_extras {
            total_checked += program.extra_theorems.len();
        }
        Ok(total_checked)
    })
}

#[cfg(feature = "native-io")]
fn run_parallel_groups(
    program: &ProgramView<'_>,
    groups: &[source::Group],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
) -> R<usize> {
    const WORKER_STACK: usize = 8 * 1024 * 1024;
    let plan = DualQueuePlan::build(program, groups, workers);
    let q1_next = AtomicUsize::new(0);
    let earliest_err = AtomicU32::new(u32::MAX);

    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(workers);
        for worker_id in 0..workers {
            let plan = &plan;
            let q1_next = &q1_next;
            let earliest_err = &earliest_err;
            let prim = prim.clone();
            let join = std::thread::Builder::new()
                .name(format!("kernel-v2-{worker_id}"))
                .stack_size(WORKER_STACK)
                .spawn_scoped(scope, move || -> (usize, Option<(u32, V2Error)>) {
                    let mut checker =
                        Check::with_heap(program, prim, naturals, Heap::for_workers(workers), None);
                    run_dual_queue_worker(
                        &mut checker,
                        groups,
                        plan,
                        worker_id,
                        q1_next,
                        earliest_err,
                    )
                })
                .map_err(|e| V2Error::declined(format!("failed to spawn worker thread: {e}")))?;
            joins.push(join);
        }

        let mut best_err: Option<(u32, V2Error)> = None;
        let mut total_checked = 0usize;
        let mut panicked = false;
        for join in joins {
            match join.join() {
                Ok((n, err_opt)) => {
                    total_checked += n;
                    if let Some((idx, e)) = err_opt {
                        record_earliest_err(&mut best_err, idx, e);
                    }
                }
                Err(_) => {
                    panicked = true;
                }
            }
        }
        if let Some((_, err)) = best_err {
            return Err(err);
        }
        if panicked {
            return Err(V2Error::declined("kernel_v2 worker thread panicked"));
        }
        Ok(total_checked)
    })
}

#[cfg(feature = "native-io")]
fn run_parallel_entries<F>(
    program: &ProgramView<'_>,
    entries: &[DeclEntry],
    prim: &Primitives,
    naturals: &SharedNaturals,
    workers: usize,
    check_one: F,
) -> R<()>
where
    F: Fn(&mut Check<'_>, DeclEntry) -> R<()> + Sync,
{
    const WORKER_STACK: usize = 8 * 1024 * 1024;
    let next = AtomicUsize::new(0);
    let earliest_err = AtomicU32::new(u32::MAX);

    std::thread::scope(|scope| {
        let mut joins = Vec::with_capacity(workers);
        for worker_id in 0..workers {
            let next = &next;
            let earliest_err = &earliest_err;
            let prim = prim.clone();
            let check_one = &check_one;
            let join = std::thread::Builder::new()
                .name(format!("kernel-v2-e-{worker_id}"))
                .stack_size(WORKER_STACK)
                .spawn_scoped(scope, move || -> Option<(u32, V2Error)> {
                    let mut checker =
                        Check::with_heap(program, prim, naturals, Heap::for_workers(workers), None);
                    run_tapered_entries_worker(
                        &mut checker,
                        entries,
                        workers,
                        next,
                        earliest_err,
                        check_one,
                    )
                })
                .map_err(|e| V2Error::declined(format!("failed to spawn worker thread: {e}")))?;
            joins.push(join);
        }

        let mut best_err: Option<(u32, V2Error)> = None;
        let mut panicked = false;
        for join in joins {
            match join.join() {
                Ok(err_opt) => {
                    if let Some((idx, e)) = err_opt {
                        record_earliest_err(&mut best_err, idx, e);
                    }
                }
                Err(_) => {
                    panicked = true;
                }
            }
        }
        if let Some((_, err)) = best_err {
            return Err(err);
        }
        if panicked {
            return Err(V2Error::declined("kernel_v2 worker thread panicked"));
        }
        Ok(())
    })
}

fn collect_reachable_items_through_durable(
    arena: &GlobalArena,
    root_unit: usize,
    min_unit: usize,
    unit_to_item: &Map<usize, usize>,
    memo: &mut Map<usize, Vec<usize>>,
    visiting: &mut Set<usize>,
) -> Vec<usize> {
    if let Some(cached) = memo.get(&root_unit) {
        return cached.clone();
    }
    if root_unit < min_unit || !visiting.insert(root_unit) {
        return Vec::new();
    }
    struct Frame {
        unit: usize,
        deps: Vec<usize>,
        next_idx: usize,
        acc: Set<usize>,
    }
    let mut stack = vec![Frame {
        unit: root_unit,
        deps: collect_unit_direct_deps(arena, root_unit, min_unit),
        next_idx: 0,
        acc: Set::default(),
    }];
    while let Some(frame) = stack.last_mut() {
        if frame.next_idx < frame.deps.len() {
            let dep_u = frame.deps[frame.next_idx];
            frame.next_idx += 1;
            if let Some(&item_idx) = unit_to_item.get(&dep_u) {
                frame.acc.insert(item_idx);
            } else if dep_u >= min_unit {
                if let Some(cached) = memo.get(&dep_u) {
                    frame.acc.extend(cached.iter().copied());
                } else if visiting.insert(dep_u) {
                    let child_deps = collect_unit_direct_deps(arena, dep_u, min_unit);
                    stack.push(Frame {
                        unit: dep_u,
                        deps: child_deps,
                        next_idx: 0,
                        acc: Set::default(),
                    });
                }
            }
        } else {
            let finished = stack.pop().expect("non-empty frame stack");
            visiting.remove(&finished.unit);
            let mut out: Vec<usize> = finished.acc.into_iter().collect();
            out.sort_unstable();
            memo.insert(finished.unit, out.clone());
            if let Some(parent) = stack.last_mut() {
                parent.acc.extend(out);
            } else {
                return out;
            }
        }
    }
    Vec::new()
}

/// Partition distinct verification units (`item_units[i]` = arena `unit_start`) into
/// dependency-ordered topological levels so every unit runs strictly AFTER all units it
/// depends on (directly or transitively through intermediate durable declarations).
fn partition_work_levels(arena: &GlobalArena, item_units: &[usize]) -> Vec<Vec<usize>> {
    let n = item_units.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![vec![0]];
    }
    let mut unit_to_item: Map<usize, usize> = Map::with_capacity_and_hasher(n, Default::default());
    let mut min_unit = usize::MAX;
    for (idx, &u) in item_units.iter().enumerate() {
        unit_to_item.insert(u, idx);
        min_unit = min_unit.min(u);
    }

    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut in_deg: Vec<usize> = vec![0; n];
    let mut reach_memo: Map<usize, Vec<usize>> = Map::default();
    let mut visiting: Set<usize> = Set::default();
    let mut item_deps: Set<usize> = Set::default();

    for (item_i, &u0) in item_units.iter().enumerate() {
        item_deps.clear();
        for dep_u in collect_unit_direct_deps(arena, u0, min_unit) {
            if dep_u == u0 {
                continue;
            }
            if let Some(&dep_item) = unit_to_item.get(&dep_u) {
                if dep_item != item_i {
                    item_deps.insert(dep_item);
                }
            } else if dep_u >= min_unit {
                for dep_item in collect_reachable_items_through_durable(
                    arena,
                    dep_u,
                    min_unit,
                    &unit_to_item,
                    &mut reach_memo,
                    &mut visiting,
                ) {
                    if dep_item != item_i {
                        item_deps.insert(dep_item);
                    }
                }
            }
        }
        in_deg[item_i] = item_deps.len();
        for &dep_item in &item_deps {
            succs[dep_item].push(item_i);
        }
    }

    let mut current: Vec<usize> = (0..n).filter(|&i| in_deg[i] == 0).collect();
    let mut levels: Vec<Vec<usize>> = Vec::new();
    let mut emitted = vec![false; n];
    while !current.is_empty() {
        let mut next: Vec<usize> = Vec::new();
        for &u in &current {
            emitted[u] = true;
            for &v in &succs[u] {
                in_deg[v] -= 1;
                if in_deg[v] == 0 {
                    next.push(v);
                }
            }
        }
        levels.push(current);
        current = next;
    }
    let leftover: Vec<usize> = (0..n).filter(|&i| !emitted[i]).collect();
    if !leftover.is_empty() {
        levels.push(leftover);
    }
    levels
}

/// Compute the durable expression high-water mark (`max reachable ExprId + 1`, floored at
/// `floor`) across all durable declarations in `wave_decl_start..arena.decls.len()`, excluding
/// ephemeral `val` bodies of `wave_materialized_set`.
fn compute_durable_expr_hi(
    arena: &GlobalArena,
    wave_decl_start: usize,
    wave_materialized_set: &Set<usize>,
    floor: usize,
) -> usize {
    let total = arena.expr_hot.len();
    let mut hi = floor.min(total);
    let mut stack: Vec<ExprId> = Vec::new();
    let mut seen: Set<ExprId> = Set::default();
    for (off, decl) in arena.decls[wave_decl_start..].iter().enumerate() {
        let decl_idx = wave_decl_start + off;
        let is_ephem = wave_materialized_set.contains(&decl_idx);
        match decl {
            Decl::Axiom { ty, .. } | Decl::Quot { ty, .. } => stack.push(*ty),
            Decl::Definition { ty, val, .. } | Decl::Opaque { ty, val, .. } => {
                stack.push(*ty);
                stack.push(*val);
            }
            Decl::Theorem { ty, val, .. } => {
                stack.push(*ty);
                if !is_ephem {
                    stack.push(*val);
                }
            }
            Decl::Inductive(info) => stack.push(info.ty),
            Decl::Constructor(info) => stack.push(info.ty),
            Decl::Recursor(info) => {
                stack.push(info.ty);
                for r in info.rules.iter() {
                    stack.push(r.rhs);
                }
            }
        }
    }
    while let Some(eid) = stack.pop() {
        let idx = eid.0 as usize;
        if idx >= total || idx < floor || !seen.insert(eid) {
            continue;
        }
        hi = hi.max(idx + 1);
        let e = arena.expr_hot[idx];
        match e.tag {
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                stack.push(ExprId(e.a));
                stack.push(ExprId(e.b));
            }
            ExprTag::LetE => {
                stack.push(ExprId(e.a));
                stack.push(ExprId(e.b));
                stack.push(ExprId(e.c));
            }
            ExprTag::Proj => stack.push(ExprId(e.c)),
            ExprTag::MData => stack.push(ExprId(e.a)),
            ExprTag::BVar
            | ExprTag::Sort
            | ExprTag::Const
            | ExprTag::LitNat
            | ExprTag::LitStr
            | ExprTag::FVar => {}
        }
    }
    hi
}

#[derive(Clone, Copy, Debug)]
pub struct V2Checkpoint {
    owned: OwnedFullCheckpoint,
    elided_deps: ElidedDepsCheckpoint,
    names_cutoff: u32,
    verified_decl_len: usize,
    waves_verified: usize,
    stats: CheckStats,
    failed: bool,
}

struct PendingDeltaUndo {
    ckpt: V2Checkpoint,
    by_name_undo: Vec<(u32, u32)>,
    decl_upgrade_undo: Vec<(usize, DeclEntry)>,
}

/// Incremental, transactional multi-wave `kernel_v2` verification session backing:
/// - `--lazy-proofs` streaming wave verification with ephemeral proof reclamation,
/// - `.olean + .kproof` overlays with axiom-to-theorem upgrades,
/// - `--serve-kproof` persistent JSONL daemon with zero-leak per-request rollback.
pub struct V2Session {
    config: CheckConfig,
    owned: OwnedProgram,
    naturals: SharedNaturals,
    elided_proof_deps: ElidedProofDepGraph,
    worker_slots: Vec<WorkerSlot>,
    arena_decl_by_name: Vec<u32>,
    decl_unit_start: Vec<u32>,
    synced_decl_index_len: usize,
    synced_decl_blocks_len: usize,
    tx_cache: Option<Box<TxQueryCache>>,
    reusable_heaps: Vec<Option<Heap>>,
    arena_id: Option<u64>,
    verified_decl_len: usize,
    waves_verified: usize,
    stats: CheckStats,
    failed: bool,
    pending_delta: Option<Box<PendingDeltaUndo>>,
}

/// Backwards-compatible alias for `--lazy-proofs` callers and existing tests.
pub type StreamingV2Session = V2Session;

impl V2Session {
    pub fn new(config: CheckConfig) -> Self {
        Self {
            config,
            owned: OwnedProgram::new(),
            naturals: SharedNaturals::default(),
            elided_proof_deps: ElidedProofDepGraph::default(),
            worker_slots: Vec::new(),
            arena_decl_by_name: Vec::new(),
            decl_unit_start: Vec::new(),
            synced_decl_index_len: 0,
            synced_decl_blocks_len: 0,
            tx_cache: None,
            reusable_heaps: Vec::new(),
            arena_id: None,
            verified_decl_len: 0,
            waves_verified: 0,
            stats: CheckStats::default(),
            failed: false,
            pending_delta: None,
        }
    }

    /// Verify a base `GlobalArena` once and return a persistent `V2Session` ready for
    /// incremental `.kproof` deltas / `--serve-kproof` requests with O(delta) rollback.
    pub fn from_arena(
        arena: &GlobalArena,
        config: CheckConfig,
    ) -> (Result<Self, KernelOutcome>, CheckStats) {
        let mut stats = CheckStats {
            total_decls: arena.decls.len(),
            ..CheckStats::default()
        };
        let setup_start = Timer::now();
        let workers = resolve_threads(config.num_threads);
        let owned = match OwnedProgram::from_arena_unfrozen(arena, config.policy, workers) {
            Ok(p) => p,
            Err(err) => {
                stats.dag_time = setup_start.elapsed();
                return (Err(err.into_outcome()), stats);
            }
        };
        if !arena.extra_theorems.is_empty() {
            if let Err(outcome) = validate_extra_theorems_against_arena(
                arena,
                &arena.extra_theorems,
                arena.decls.len(),
            ) {
                stats.dag_time = setup_start.elapsed();
                return (Err(outcome), stats);
            }
            if let Err(outcome) =
                check_reexport_and_upgrade_cycles(arena, &[], &arena.extra_theorems)
            {
                stats.dag_time = setup_start.elapsed();
                return (Err(outcome), stats);
            }
        }
        stats.dag_time = setup_start.elapsed();
        stats.unsafe_skipped = owned.unsafe_skipped;
        stats.trust_axioms = owned.trust_axioms;
        stats.inductive_blocks = owned.inductive_block_count;

        let check_start = Timer::now();
        let naturals = SharedNaturals::default();
        let checked_res: R<usize> = {
            let program = owned.view(arena);
            let prim = Primitives::new(&program);
            run_program_phases(&program, &prim, &naturals, workers)
        };
        stats.check_time = check_start.elapsed();

        match checked_res {
            Ok(checked) => {
                stats.safe_checked = checked;
                if let Some(decline_name) = owned.first_decline {
                    return (
                        Err(KernelOutcome::Declined(format!(
                            "unsupported compiler axiom: {}",
                            format_name(arena, decline_name)
                        ))),
                        stats,
                    );
                }
                let session = Self {
                    config,
                    owned,
                    naturals,
                    elided_proof_deps: ElidedProofDepGraph::default(),
                    worker_slots: Vec::new(),
                    arena_decl_by_name: Vec::new(),
                    decl_unit_start: Vec::new(),
                    synced_decl_index_len: 0,
                    synced_decl_blocks_len: 0,
                    tx_cache: None,
                    reusable_heaps: Vec::new(),
                    arena_id: Some(arena.arena_id()),
                    verified_decl_len: arena.decls.len(),
                    waves_verified: 0,
                    stats,
                    failed: false,
                    pending_delta: None,
                };
                (Ok(session), stats)
            }
            Err(e) => (Err(e.into_outcome()), stats),
        }
    }

    /// Restore a `V2Session` from a pre-verified `.flksnap` snapshot arena **without** re-running
    /// type checking over the base declarations in `arena`.
    ///
    /// # Trust Boundary
    /// Unlike [`Self::from_arena`], this constructor only rebuilds `OwnedProgram` indices and
    /// checks `config.policy` decline axioms; it **does not** type-check `arena` or verify
    /// snapshot authenticity/integrity. Callers must pass only an arena restored from a trusted,
    /// already-verified snapshot whose policy matches `config.policy`. Passing an untrusted or
    /// unverified arena bypasses kernel verification for all base declarations; only subsequent
    /// `.kproof` deltas, `--serve-kproof` requests, and `V2Transaction` additions/queries are
    /// freshly type-checked against this restored environment.
    pub fn from_verified_snapshot(
        arena: &GlobalArena,
        config: CheckConfig,
    ) -> (Result<Self, KernelOutcome>, CheckStats) {
        Self::from_verified_snapshot_with_elided_deps(arena, config, &[])
    }

    /// Like [`Self::from_verified_snapshot`], additionally restoring `ElidedProofDepGraph` edges
    /// persisted in a `--lazy-proofs` `FLKSNAP\x02` snapshot so subsequent `.kproof` overlays
    /// and `--serve-kproof` requests retain full cross-wave cycle detection soundness.
    pub fn from_verified_snapshot_with_elided_deps(
        arena: &GlobalArena,
        config: CheckConfig,
        elided_proof_deps: &[(u32, Vec<u32>)],
    ) -> (Result<Self, KernelOutcome>, CheckStats) {
        let mut stats = CheckStats {
            total_decls: arena.decls.len(),
            ..CheckStats::default()
        };
        let setup_start = Timer::now();
        let elided_graph = match ElidedProofDepGraph::from_entries(arena, elided_proof_deps) {
            Ok(g) => g,
            Err(err) => {
                stats.dag_time = setup_start.elapsed();
                return (Err(KernelOutcome::Rejected(err)), stats);
            }
        };
        let workers = resolve_threads(config.num_threads);
        let owned = match OwnedProgram::from_arena_unfrozen(arena, config.policy, workers) {
            Ok(p) => p,
            Err(err) => {
                stats.dag_time = setup_start.elapsed();
                return (Err(err.into_outcome()), stats);
            }
        };
        stats.dag_time = setup_start.elapsed();
        stats.unsafe_skipped = owned.unsafe_skipped;
        stats.trust_axioms = owned.trust_axioms;
        stats.inductive_blocks = owned.inductive_block_count;
        if let Some(decline_name) = owned.first_decline {
            return (
                Err(KernelOutcome::Declined(format!(
                    "unsupported compiler axiom: {}",
                    format_name(arena, decline_name)
                ))),
                stats,
            );
        }
        let session = Self {
            config,
            owned,
            naturals: SharedNaturals::default(),
            elided_proof_deps: elided_graph,
            worker_slots: Vec::new(),
            arena_decl_by_name: Vec::new(),
            decl_unit_start: Vec::new(),
            synced_decl_index_len: 0,
            synced_decl_blocks_len: 0,
            tx_cache: None,
            reusable_heaps: Vec::new(),
            arena_id: Some(arena.arena_id()),
            verified_decl_len: arena.decls.len(),
            waves_verified: 0,
            stats,
            failed: false,
            pending_delta: None,
        };
        (Ok(session), stats)
    }

    /// Export sorted, deduplicated per-slot elided theorem proof unit dependencies recorded
    /// during `--lazy-proofs` streaming verification for `FLKSNAP\x02` persistence.
    pub fn export_elided_proof_deps(&self) -> Vec<(u32, Vec<u32>)> {
        self.elided_proof_deps.export_entries()
    }

    #[inline]
    pub fn cache_stats(&self) -> CacheStats {
        CacheStats::default()
    }

    pub fn checkpoint(&self, arena: &GlobalArena) -> V2Checkpoint {
        V2Checkpoint {
            owned: self.owned.full_checkpoint(),
            elided_deps: self.elided_proof_deps.checkpoint(),
            names_cutoff: arena.names.len() as u32,
            verified_decl_len: self.verified_decl_len,
            waves_verified: self.waves_verified,
            stats: self.stats,
            failed: self.failed,
        }
    }

    fn restore_checkpoint(
        &mut self,
        ckpt: V2Checkpoint,
        by_name_undo: &mut Vec<(u32, u32)>,
        decl_upgrade_undo: &mut Vec<(usize, DeclEntry)>,
    ) {
        for &(_, old_entry) in decl_upgrade_undo.iter() {
            self.naturals.remove_name(old_entry.name);
        }
        for &(name_idx, _) in by_name_undo.iter() {
            self.naturals.remove_name(name_idx);
        }
        self.naturals.retain_names_below(ckpt.names_cutoff);
        self.owned
            .rollback_full(ckpt.owned, by_name_undo, decl_upgrade_undo);
        self.elided_proof_deps.rollback(ckpt.elided_deps);
        self.mark_worker_slots_dirty();
        self.invalidate_decl_index();
        if let Some(cache) = self.tx_cache.as_mut() {
            cache.invalidate();
        }
        self.verified_decl_len = ckpt.verified_decl_len;
        self.waves_verified = ckpt.waves_verified;
        self.stats = ckpt.stats;
        self.failed |= ckpt.failed;
    }

    fn ensure_worker_slots(&mut self, count: usize) {
        if self.worker_slots.len() < count {
            self.worker_slots.resize_with(count, WorkerSlot::new);
        }
    }

    fn mark_worker_slots_dirty(&mut self) {
        for slot in &mut self.worker_slots {
            slot.dirty = true;
        }
    }

    fn invalidate_decl_index(&mut self) {
        self.arena_decl_by_name.clear();
        self.decl_unit_start.clear();
        self.synced_decl_index_len = 0;
        self.synced_decl_blocks_len = 0;
    }

    fn sync_decl_index(&mut self, arena: &GlobalArena) {
        let decl_len = arena.decls.len();
        let blocks_len = arena.inductive_blocks.len();
        if self.synced_decl_index_len > decl_len || self.synced_decl_blocks_len > blocks_len {
            self.invalidate_decl_index();
        }
        if self.synced_decl_index_len == decl_len && self.synced_decl_blocks_len == blocks_len {
            if self.arena_decl_by_name.len() < arena.names.len() {
                self.arena_decl_by_name.resize(arena.names.len(), u32::MAX);
            }
            return;
        }
        if self.arena_decl_by_name.len() < arena.names.len() {
            self.arena_decl_by_name.resize(arena.names.len(), u32::MAX);
        }
        let old_decls = self.synced_decl_index_len;
        self.decl_unit_start.reserve(decl_len - old_decls);
        for (idx, decl) in arena
            .decls
            .iter()
            .enumerate()
            .take(decl_len)
            .skip(old_decls)
        {
            self.decl_unit_start.push(idx as u32);
            let n = decl.name().0 as usize;
            if self.arena_decl_by_name[n] == u32::MAX {
                self.arena_decl_by_name[n] = idx as u32;
            }
        }
        for &span in &arena.inductive_blocks[self.synced_decl_blocks_len..blocks_len] {
            let start = span.types_start as usize;
            let end = (span.recs_end as usize).min(self.decl_unit_start.len());
            if start < end {
                for slot in &mut self.decl_unit_start[start..end] {
                    *slot = span.types_start;
                }
            }
        }
        self.synced_decl_index_len = decl_len;
        self.synced_decl_blocks_len = blocks_len;
    }

    /// Begin an RAII transaction over `(self, arena)` that automatically rolls back both
    /// `V2Session` and `GlobalArena` on `Drop` unless `commit()` is called.
    ///
    /// If `self` has already failed (`failed == true`) or holds an uncommitted `pending_delta`,
    /// the returned transaction is marked unusable (`ensure_tx_ready` / `verify_delta_with_policy` /
    /// `try_commit` fail with `SESSION_FAILED` or `PENDING_DELTA`, `commit()` becomes a safe no-op
    /// rollback, and `Drop` preserves the pre-existing session state including `failed`).
    /// Prefer [`Self::try_begin_tx`] to reject those states eagerly.
    pub fn begin_tx<'a>(&'a mut self, arena: &'a mut GlobalArena) -> V2Transaction<'a> {
        let preexisting_failed = self.failed;
        let preexisting_pending_delta = self.pending_delta.is_some();
        let initial_arena_id = arena.arena_id();
        let expected_arena_epoch = arena.mutation_epoch();
        let arena_ckpt = arena.checkpoint();
        let v2_ckpt = self.checkpoint(arena);
        let mut query_cache = self.tx_cache.take().map(|b| *b).unwrap_or_default();
        if let Some((cached_len, cached_epoch, _)) = query_cache.prim.as_ref() {
            if *cached_len != self.owned.decls.len() || *cached_epoch != expected_arena_epoch {
                query_cache.invalidate();
            }
        } else if query_cache.local_ctx.is_some() {
            query_cache.invalidate();
        }
        if query_cache.transparency != TransparencyMode::All {
            query_cache.invalidate_heap_and_ctx();
            query_cache.transparency = TransparencyMode::All;
        }
        V2Transaction {
            session: self,
            arena,
            initial_arena_id,
            expected_arena_epoch,
            arena_ckpt,
            v2_ckpt,
            by_name_undo: Vec::new(),
            decl_upgrade_undo: Vec::new(),
            preexisting_failed,
            preexisting_pending_delta,
            tx_delta_verified: false,
            tx_delta_failed: false,
            committed: false,
            transparency: TransparencyMode::All,
            step_budget: u64::MAX,
            query_cache,
        }
    }

    /// Fallible variant of `begin_tx` that immediately rejects starting a transaction
    /// while `self` is in a failed state or holds an uncommitted `pending_delta`.
    pub fn try_begin_tx<'a>(
        &'a mut self,
        arena: &'a mut GlobalArena,
    ) -> Result<V2Transaction<'a>, KernelError> {
        if self.failed {
            return Err(KernelError::new(
                "SESSION_FAILED",
                "cannot begin V2Transaction on a streaming v2 session aborted after a prior error",
            ));
        }
        if self.pending_delta.is_some() {
            return Err(KernelError::new(
                "PENDING_DELTA",
                "cannot begin V2Transaction while session has an uncommitted pending delta; call rollback_delta() first",
            ));
        }
        Ok(self.begin_tx(arena))
    }

    /// Convenience wrapper over `check_delta_with_policy` using the session's configured policy.
    pub fn check_delta(
        &mut self,
        arena: &GlobalArena,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_indices: &[usize],
    ) -> (KernelOutcome, CheckStats) {
        self.check_delta_with_policy(
            arena,
            num_threads,
            extra_theorems,
            upgraded_indices,
            self.config.policy,
        )
    }

    /// Verify a `.kproof` delta (newly appended decls `verified_decl_len..arena.decls.len()`,
    /// plus `upgraded_indices` and `extra_theorems`) under `wave_policy` without poisoning
    /// the committed base on error. Caller MUST invoke `rollback_delta()` before rolling
    /// back `arena` (matching `KProofDaemonBackend::rollback_after_check`).
    pub fn check_delta_with_policy(
        &mut self,
        arena: &GlobalArena,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_indices: &[usize],
        wave_policy: CheckPolicy,
    ) -> (KernelOutcome, CheckStats) {
        self.check_delta_with_policy_impl(
            arena,
            num_threads,
            extra_theorems,
            upgraded_indices,
            wave_policy,
            true,
        )
    }

    /// Ephemeral daemon variant of [`Self::check_delta_with_policy`] for callers that always
    /// immediately invoke [`Self::rollback_delta`] (such as `--serve-kproof`): skips recording
    /// `ElidedProofDepGraph` theorem val dependencies that would be immediately discarded on rollback.
    pub fn check_delta_ephemeral_with_policy(
        &mut self,
        arena: &GlobalArena,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_indices: &[usize],
        wave_policy: CheckPolicy,
    ) -> (KernelOutcome, CheckStats) {
        self.check_delta_with_policy_impl(
            arena,
            num_threads,
            extra_theorems,
            upgraded_indices,
            wave_policy,
            false,
        )
    }

    fn check_delta_with_policy_impl(
        &mut self,
        arena: &GlobalArena,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_indices: &[usize],
        wave_policy: CheckPolicy,
        record_elided_deps: bool,
    ) -> (KernelOutcome, CheckStats) {
        if self.failed {
            return (
                KernelOutcome::Rejected(KernelError::new(
                    "SESSION_FAILED",
                    "streaming v2 session already aborted after a prior error",
                )),
                CheckStats::default(),
            );
        }
        if self.pending_delta.is_some() {
            self.rollback_delta();
        }
        let wave_decl_start = self.verified_decl_len;
        let base_ckpt = self.checkpoint(arena);
        if let Some(cache) = self.tx_cache.as_mut() {
            cache.invalidate();
        }
        let mut by_name_undo: Vec<(u32, u32)> = Vec::new();
        let mut decl_upgrade_undo: Vec<(usize, DeclEntry)> = Vec::new();

        let (outcome, delta_stats) = self.verify_delta_inner(
            arena,
            wave_decl_start,
            num_threads,
            upgraded_indices,
            extra_theorems,
            wave_policy,
            Some(&mut by_name_undo),
            Some(&mut decl_upgrade_undo),
            false,
            record_elided_deps,
        );

        // Always stash undo state so `rollback_delta()` restores the base identically whether
        // the delta request was Accepted, Rejected, or Declined.
        self.pending_delta = Some(Box::new(PendingDeltaUndo {
            ckpt: base_ckpt,
            by_name_undo,
            decl_upgrade_undo,
        }));
        (outcome, delta_stats)
    }

    /// Verify a batch of independent candidate `Decl::Theorem` proofs staged above the base
    /// checkpoint in `arena` in parallel across `num_threads` workers over one shared read-only
    /// `ProgramView`.
    ///
    /// Every candidate runs with `checker.limit = base_decls_len` and `allow_partials = false`
    /// without mutating `by_name` or `base_decls`, guaranteeing mathematical cross-candidate
    /// isolation even when multiple candidates share the same theorem name or contain malformed
    /// proofs. Unconditionally rolls back ephemeral expressions before returning.
    pub fn check_batch_theorems_parallel(
        &mut self,
        arena: &GlobalArena,
        candidate_theorems: &[Decl],
        num_threads: usize,
    ) -> Vec<KernelOutcome> {
        let count = candidate_theorems.len();
        if count == 0 {
            return Vec::new();
        }
        if self.failed {
            return vec![
                KernelOutcome::Rejected(KernelError::new(
                    "SESSION_FAILED",
                    "streaming v2 session already aborted after a prior error",
                ));
                count
            ];
        }
        if self.pending_delta.is_some() {
            return vec![
                KernelOutcome::Rejected(KernelError::new(
                    "PENDING_DELTA",
                    "cannot check batch while session has an uncommitted pending delta; call rollback_delta() first",
                ));
                count
            ];
        }
        let was_failed = self.failed;
        if let Err(outcome) = self.check_arena_identity(arena) {
            self.failed = was_failed;
            return vec![outcome; count];
        }
        if self.verified_decl_len != arena.decls.len() {
            return vec![
                KernelOutcome::Rejected(KernelError::new(
                    "INVALID_WAVE_RANGE",
                    format!(
                        "batch theorem check requires verified_decl_len ({}) == arena.decls.len() ({})",
                        self.verified_decl_len,
                        arena.decls.len()
                    ),
                ));
                count
            ];
        }

        let ckpt = self.owned.checkpoint();
        if let Err(err) = self.owned.sync_exprs(arena) {
            self.owned.rollback_ephemeral(ckpt);
            return vec![err.into_outcome(); count];
        }
        self.owned.refresh_well_known(arena);

        let mut outcomes: Vec<Option<KernelOutcome>> = vec![None; count];
        let mut valid_tasks: Vec<(usize, DeclEntry)> = Vec::with_capacity(count);
        for (idx, decl) in candidate_theorems.iter().enumerate() {
            match self.owned.translate_theorem_decl(arena, decl) {
                Ok(entry) => valid_tasks.push((idx, entry)),
                Err(err) => {
                    let name = format_name(arena, decl.name());
                    outcomes[idx] = Some(err.at(&name).into_outcome());
                }
            }
        }

        if !valid_tasks.is_empty() {
            let workers = resolve_threads(num_threads).min(valid_tasks.len()).max(1);
            if self.reusable_heaps.len() < workers {
                self.reusable_heaps.resize_with(workers, || None);
            }
            let program = self.owned.view(arena);
            let prim = Primitives::new(&program);

            #[cfg(feature = "native-io")]
            let use_parallel = workers > 1;
            #[cfg(not(feature = "native-io"))]
            let use_parallel = false;

            if !use_parallel {
                let heap = self.reusable_heaps[0].take().unwrap_or_default();
                let mut checker = Check::with_heap(&program, prim, &self.naturals, heap, None);
                for &(orig_idx, entry) in &valid_tasks {
                    match checker.check_extra_theorem(entry) {
                        Ok(()) => {
                            outcomes[orig_idx] = Some(KernelOutcome::Accepted);
                            if checker.h.val.len() > 32_768 || checker.h.env.len() > 32_768 {
                                checker.h.clear_for_reuse();
                            }
                        }
                        Err(err) => {
                            outcomes[orig_idx] = Some(err.into_outcome());
                            // Clear worker heap on any failure so a failed/malicious candidate can
                            // never pollute caches for subsequent candidates on this worker.
                            checker.h.clear_for_reuse();
                        }
                    }
                }
                checker.h.clear_for_reuse();
                self.reusable_heaps[0] = Some(checker.h);
            } else {
                #[cfg(feature = "native-io")]
                {
                    const WORKER_STACK: usize = 8 * 1024 * 1024;
                    let next = AtomicUsize::new(0);
                    let worker_results: Vec<Vec<(usize, KernelOutcome)>> =
                        std::thread::scope(|scope| {
                            let mut joins = Vec::with_capacity(workers);
                            for (worker_id, heap_slot) in
                                self.reusable_heaps[..workers].iter_mut().enumerate()
                            {
                                let next = &next;
                                let valid_tasks = &valid_tasks;
                                let program = &program;
                                let prim = prim.clone();
                                let naturals = &self.naturals;
                                let join = std::thread::Builder::new()
                                    .name(format!("kernel-v2-b-{worker_id}"))
                                    .stack_size(WORKER_STACK)
                                    .spawn_scoped(scope, move || -> Vec<(usize, KernelOutcome)> {
                                        let heap = heap_slot.take().unwrap_or_default();
                                        let mut checker =
                                            Check::with_heap(program, prim, naturals, heap, None);
                                        let mut local_out = Vec::new();
                                        loop {
                                            let i = next.fetch_add(1, Ordering::Relaxed);
                                            let Some(&(orig_idx, entry)) = valid_tasks.get(i)
                                            else {
                                                break;
                                            };
                                            match checker.check_extra_theorem(entry) {
                                                Ok(()) => {
                                                    local_out
                                                        .push((orig_idx, KernelOutcome::Accepted));
                                                    if checker.h.val.len() > 32_768
                                                        || checker.h.env.len() > 32_768
                                                    {
                                                        checker.h.clear_for_reuse();
                                                    }
                                                }
                                                Err(err) => {
                                                    local_out.push((orig_idx, err.into_outcome()));
                                                    checker.h.clear_for_reuse();
                                                }
                                            }
                                        }
                                        checker.h.clear_for_reuse();
                                        *heap_slot = Some(checker.h);
                                        local_out
                                    });
                                match join {
                                    Ok(h) => joins.push(h),
                                    Err(_) => break,
                                }
                            }
                            let mut all = Vec::with_capacity(joins.len().max(1));
                            if joins.is_empty() {
                                // Fallback if OS refused to spawn any worker thread: never skip
                                // verification of remaining tasks.
                                let mut checker = Check::new(&program, prim, &self.naturals);
                                let mut local_out = Vec::new();
                                loop {
                                    let i = next.fetch_add(1, Ordering::Relaxed);
                                    let Some(&(orig_idx, entry)) = valid_tasks.get(i) else {
                                        break;
                                    };
                                    match checker.check_extra_theorem(entry) {
                                        Ok(()) => {
                                            local_out.push((orig_idx, KernelOutcome::Accepted))
                                        }
                                        Err(err) => {
                                            local_out.push((orig_idx, err.into_outcome()));
                                            checker.h.clear_for_reuse();
                                        }
                                    }
                                }
                                all.push(local_out);
                            } else {
                                for j in joins {
                                    if let Ok(part) = j.join() {
                                        all.push(part);
                                    }
                                }
                            }
                            all
                        });
                    for part in worker_results {
                        for (orig_idx, outcome) in part {
                            outcomes[orig_idx] = Some(outcome);
                        }
                    }
                }
            }
        }

        self.owned.rollback_ephemeral(ckpt);
        outcomes
            .into_iter()
            .map(|opt| {
                opt.unwrap_or_else(|| {
                    KernelOutcome::Declined("kernel_v2 worker thread panicked".to_string())
                })
            })
            .collect()
    }

    /// Roll back the most recent `check_delta_with_policy()` call in O(delta) time,
    /// restoring `OwnedProgram`, `by_name`, upgraded base decls, `SharedNaturals`, and
    /// `ElidedProofDepGraph` to the committed base checkpoint.
    ///
    /// When no `pending_delta` exists, this is a strict no-op and never clears `self.failed`.
    /// When a `pending_delta` is rolled back, `self.failed` is restored to its pre-delta value
    /// (preserving `true` if the session was already poisoned prior to or outside the delta).
    pub fn rollback_delta(&mut self) {
        let Some(mut undo) = self.pending_delta.take() else {
            return;
        };
        self.restore_checkpoint(
            undo.ckpt,
            &mut undo.by_name_undo,
            &mut undo.decl_upgrade_undo,
        );
    }

    #[inline]
    pub fn stats(&self) -> CheckStats {
        self.stats
    }

    #[inline]
    pub fn verified_decl_len(&self) -> usize {
        self.verified_decl_len
    }

    #[inline]
    pub fn waves_verified(&self) -> usize {
        self.waves_verified
    }

    #[inline]
    pub fn arena_id(&self) -> Option<u64> {
        self.arena_id
    }

    fn check_arena_identity(&mut self, arena: &GlobalArena) -> Result<(), KernelOutcome> {
        match self.arena_id {
            Some(expected) if expected != arena.arena_id() => {
                self.failed = true;
                Err(KernelOutcome::Rejected(KernelError::new(
                    "ARENA_MISMATCH",
                    format!(
                        "arena identity {} does not match streaming v2 session arena {expected}",
                        arena.arena_id()
                    ),
                )))
            }
            None => {
                self.arena_id = Some(arena.arena_id());
                Ok(())
            }
            Some(_) => Ok(()),
        }
    }

    /// Phase-A2 durable wave verification: incrementally synchronize durable declarations
    /// in `wave_decl_start..arena.decls.len()` and verify all new logical groups + compiler
    /// partials before ephemeral theorem proofs are materialized.
    ///
    /// On any error or `Declined` outcome, atomically rolls back all wave mutations to
    /// `self.owned` (including `by_name` and `first_decline`), `SharedNaturals`, and `stats`,
    /// and poisons the session (`failed = true`).
    pub fn verify_wave_durable(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
    ) -> KernelOutcome {
        if self.failed {
            return KernelOutcome::Rejected(KernelError::new(
                "SESSION_FAILED",
                "streaming v2 session already aborted after a prior error",
            ));
        }
        if self.pending_delta.is_some() {
            return KernelOutcome::Rejected(KernelError::new(
                "PENDING_DELTA",
                "cannot verify durable wave while session has an uncommitted pending delta; call rollback_delta() first",
            ));
        }
        if let Err(outcome) = self.check_arena_identity(arena) {
            return outcome;
        }
        if wave_decl_start != self.verified_decl_len || wave_decl_start > arena.decls.len() {
            self.failed = true;
            return KernelOutcome::Rejected(KernelError::new(
                "INVALID_WAVE_RANGE",
                format!(
                    "wave_decl_start {wave_decl_start} does not match verified_decl_len {} (arena has {} decls)",
                    self.verified_decl_len,
                    arena.decls.len()
                ),
            ));
        }

        let base_ckpt = self.checkpoint(arena);
        if let Some(cache) = self.tx_cache.as_mut() {
            cache.invalidate();
        }
        let mut by_name_undo: Vec<(u32, u32)> = Vec::new();
        let rollback_wave = |session: &mut Self, mut by_name_undo: Vec<(u32, u32)>| {
            for decl in &arena.decls[wave_decl_start..] {
                session.naturals.remove_name(decl.name().0);
            }
            let mut empty_upgrades = Vec::new();
            session.restore_checkpoint(base_ckpt, &mut by_name_undo, &mut empty_upgrades);
            session.failed = true;
        };

        let setup_start = Timer::now();
        let workers = resolve_threads(self.config.num_threads);
        let wave_decls = arena.decls.len() - wave_decl_start;
        self.stats.total_decls += wave_decls;

        if let Err(err) = self.owned.sync_exprs_parallel(arena, workers) {
            rollback_wave(self, by_name_undo);
            return err.into_outcome();
        }
        let delta = match self.owned.sync_decls_tracked(
            arena,
            wave_decl_start,
            self.config.policy,
            Some(&mut by_name_undo),
            None,
        ) {
            Ok(d) => d,
            Err(err) => {
                rollback_wave(self, by_name_undo);
                return err.into_outcome();
            }
        };
        self.stats.unsafe_skipped += delta.unsafe_skipped;
        self.stats.trust_axioms += delta.trust_axioms;
        self.stats.inductive_blocks += delta.inductive_blocks;
        self.stats.dag_time += setup_start.elapsed();

        let check_start = Timer::now();
        self.ensure_worker_slots(workers);
        let checked_res: R<usize> = {
            let program = self.owned.view(arena);
            let prim = Primitives::new(&program);
            run_durable_wave_with_slots(
                &program,
                &program.groups[delta.groups_start..],
                &program.compiler_partials[delta.partials_start..],
                &prim,
                &self.naturals,
                &mut self.worker_slots,
                workers,
            )
        };
        self.stats.check_time += check_start.elapsed();

        match checked_res {
            Ok(checked) => {
                self.stats.safe_checked += checked;
                if let Some(decline_name) = self.owned.first_decline {
                    let msg = format!(
                        "unsupported compiler axiom: {}",
                        format_name(arena, decline_name)
                    );
                    rollback_wave(self, by_name_undo);
                    return KernelOutcome::Declined(msg);
                }
                self.verified_decl_len = arena.decls.len();
                KernelOutcome::Accepted
            }
            Err(e) => {
                rollback_wave(self, by_name_undo);
                e.into_outcome()
            }
        }
    }

    /// Phase-C ephemeral theorem verification: cycle-check and verify all materialized wave
    /// theorem proof bodies + `extra_theorems`, then unconditionally restore swapped slots and
    /// roll back ephemeral expressions before Phase-D arena rollback.
    pub fn verify_wave_theorems_with_extras(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
    ) -> KernelOutcome {
        self.verify_wave_theorems_with_extras_and_deps(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            extra_theorems,
            None,
        )
    }

    /// Phase-C ephemeral theorem verification that optionally returns exact per-theorem
    /// declaration-index dependencies collected in the same parallel pass as cycle checking,
    /// eliminating duplicate AST traversals for CLI axiom/receipt auditing.
    pub fn verify_wave_theorems_with_extras_and_deps(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
        out_exact_deps: Option<&mut Vec<(usize, Vec<usize>)>>,
    ) -> KernelOutcome {
        if self.failed {
            return KernelOutcome::Rejected(KernelError::new(
                "SESSION_FAILED",
                "streaming v2 session already aborted after a prior error",
            ));
        }
        if self.pending_delta.is_some() {
            return KernelOutcome::Rejected(KernelError::new(
                "PENDING_DELTA",
                "cannot verify wave theorems while session has an uncommitted pending delta; call rollback_delta() first",
            ));
        }
        if let Some(cache) = self.tx_cache.as_mut() {
            cache.invalidate();
        }
        if let Err(outcome) = self.check_arena_identity(arena) {
            return outcome;
        }
        let durable_end = self.verified_decl_len;
        if durable_end != arena.decls.len() || wave_decl_start > durable_end {
            self.failed = true;
            return KernelOutcome::Rejected(KernelError::new(
                "INVALID_WAVE_RANGE",
                format!(
                    "verify_wave_theorems requires verified_decl_len ({durable_end}) == arena.decls.len() ({}) and wave_decl_start ({wave_decl_start}) <= durable_end",
                    arena.decls.len()
                ),
            ));
        }
        if materialized_theorem_slots.is_empty() && extra_theorems.is_empty() {
            if let Some(out) = out_exact_deps {
                out.clear();
            }
            for slot in &mut self.worker_slots {
                slot.compute = None;
            }
            self.waves_verified += 1;
            return KernelOutcome::Accepted;
        }

        let setup_start = Timer::now();
        for &slot in materialized_theorem_slots {
            if slot >= durable_end {
                self.stats.dag_time += setup_start.elapsed();
                self.failed = true;
                return KernelOutcome::Rejected(KernelError::new(
                    "INVALID_WAVE_RANGE",
                    format!("materialized theorem slot {slot} exceeds durable_end {durable_end}"),
                ));
            }
            if decl_unit_span(arena, slot).2 {
                let name = format_name(arena, arena.decls[slot].name());
                let mut err = KernelError::new(
                    "INVALID_MATERIALIZED_THEOREM",
                    format!(
                        "materialized slot {slot} ({name}) cannot be inside an inductive block"
                    ),
                );
                prefix_decl_name(&mut err, &name);
                self.stats.dag_time += setup_start.elapsed();
                self.failed = true;
                return KernelOutcome::Rejected(err);
            }
            match &arena.decls[slot] {
                Decl::Theorem {
                    name,
                    level_params,
                    ty,
                    val,
                    ..
                } => {
                    if let Err(outcome) = map_kernel_outcome(
                        arena,
                        *name,
                        check_header_without_dup(arena, *name, level_params, &[*ty, *val]),
                    ) {
                        self.stats.dag_time += setup_start.elapsed();
                        self.failed = true;
                        return outcome;
                    }
                }
                other @ Decl::Axiom { .. }
                | other @ Decl::Definition { .. }
                | other @ Decl::Opaque { .. }
                | other @ Decl::Quot { .. }
                | other @ Decl::Inductive(_)
                | other @ Decl::Constructor(_)
                | other @ Decl::Recursor(_) => {
                    let name = format_name(arena, other.name());
                    let mut err = KernelError::new(
                        "INVALID_MATERIALIZED_THEOREM",
                        format!("materialized slot {slot} ({name}) must be a Theorem"),
                    );
                    prefix_decl_name(&mut err, &name);
                    self.stats.dag_time += setup_start.elapsed();
                    self.failed = true;
                    return KernelOutcome::Rejected(err);
                }
            }
        }

        let workers = resolve_threads(self.config.num_threads);
        if let Err(outcome) =
            validate_extra_theorems_against_arena(arena, extra_theorems, durable_end)
        {
            self.stats.dag_time += setup_start.elapsed();
            self.failed = true;
            return outcome;
        }
        self.sync_decl_index(arena);
        let wave_deps = collect_wave_theorem_deps_indexed(
            arena,
            materialized_theorem_slots,
            extra_theorems,
            workers,
            Some(&self.arena_decl_by_name),
            Some(&self.decl_unit_start),
            out_exact_deps.is_some(),
        );
        if let Err(outcome) = check_wave_theorem_cycles_with_deps(
            arena,
            materialized_theorem_slots,
            extra_theorems,
            &wave_deps,
            &self.elided_proof_deps,
            Some(&self.arena_decl_by_name),
            Some(&self.decl_unit_start),
        ) {
            self.stats.dag_time += setup_start.elapsed();
            self.failed = true;
            return outcome;
        }

        let ckpt = self.owned.checkpoint();
        if let Err(err) = self.owned.sync_exprs_ephemeral_parallel(arena, workers) {
            self.owned.rollback_ephemeral(ckpt);
            self.mark_worker_slots_dirty();
            self.stats.dag_time += setup_start.elapsed();
            self.failed = true;
            return err.into_outcome();
        }

        let mut seen_v2: Set<usize> = Set::default();
        let mut ranked_entries: Vec<(usize, bool, DeclEntry)> =
            Vec::with_capacity(materialized_theorem_slots.len() + extra_theorems.len());

        let prep_res: R<()> = (|| {
            for &slot in materialized_theorem_slots {
                let decl = &arena.decls[slot];
                let name = decl.name();
                let raw = self
                    .owned
                    .by_name
                    .get(name.0 as usize)
                    .copied()
                    .unwrap_or(u32::MAX);
                if raw >= PARTIAL_BIT {
                    return Err(V2Error::invalid(
                        "INVALID_MATERIALIZED_THEOREM",
                        format!(
                            "materialized theorem {} has no logical declaration slot",
                            format_name(arena, name)
                        ),
                    ));
                }
                let v2_idx = raw as usize;
                if !seen_v2.insert(v2_idx) {
                    continue;
                }
                let entry = self.owned.translate_theorem_decl(arena, decl)?;
                let mut target_entry = self.owned.decls[v2_idx];
                target_entry.kind = entry.kind;
                ranked_entries.push((v2_idx, false, target_entry));
            }
            for td in extra_theorems {
                let raw = self
                    .owned
                    .by_name
                    .get(td.name().0 as usize)
                    .copied()
                    .unwrap_or(u32::MAX);
                let v2_idx = if raw < PARTIAL_BIT {
                    raw as usize
                } else {
                    usize::MAX
                };
                let entry = self.owned.translate_theorem_decl(arena, td)?;
                ranked_entries.push((v2_idx, true, entry));
            }
            Ok(())
        })();
        // Sort in deterministic ascending topological declaration order (`v2_idx`, primaries before
        // extra re-exports) so error reporting is independent of caller slot ordering and earlier
        // failing theorems deterministically preempt dependent sibling theorems.
        ranked_entries.sort_by_key(|&(v2_idx, is_extra, _)| (v2_idx, is_extra));
        let all_entries: Vec<DeclEntry> = ranked_entries.into_iter().map(|(_, _, e)| e).collect();
        self.stats.dag_time += setup_start.elapsed();

        let check_start = Timer::now();
        self.ensure_worker_slots(workers);
        // Theorems live in `Prop` and remain opaque (`DeclKind::Axiom` stubs in `self.owned.decls`,
        // matching all earlier demoted waves), so every theorem proof in this wave is independent
        // and runs in ONE parallel pool reusing warm durable `Heap`s from `verify_wave_durable`.
        let check_res: R<()> = match prep_res {
            Ok(()) => {
                let program = self.owned.view(arena);
                let prim = Primitives::new(&program);
                run_theorems_with_slots(
                    &program,
                    &all_entries,
                    &prim,
                    &self.naturals,
                    &mut self.worker_slots,
                    workers,
                )
                .map(|_| ())
            }
            Err(e) => {
                self.mark_worker_slots_dirty();
                Err(e)
            }
        };
        self.stats.check_time += check_start.elapsed();

        // Unconditionally roll back ephemeral proof expressions before Phase-D arena rollback.
        self.owned.rollback_ephemeral(ckpt);

        match check_res {
            Ok(()) => {
                self.stats.safe_checked += extra_theorems.len();
                self.elided_proof_deps.record_precomputed(&wave_deps);
                if let Some(out) = out_exact_deps {
                    *out = wave_deps.exact_decl_deps;
                }
                self.waves_verified += 1;
                KernelOutcome::Accepted
            }
            Err(e) => {
                self.mark_worker_slots_dirty();
                self.failed = true;
                e.into_outcome()
            }
        }
    }

    /// Convenience wrapper over `verify_wave_theorems_with_extras` with no extra theorems.
    pub fn verify_wave_theorems(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
    ) -> KernelOutcome {
        self.verify_wave_theorems_with_extras(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            &[],
        )
    }

    /// Convenience wrapper over `verify_wave_with_extras_and_policy` using the session's policy.
    pub fn verify_wave(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
    ) -> KernelOutcome {
        self.verify_wave_with_extras_and_policy(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            &[],
            self.config.policy,
        )
    }

    /// Convenience wrapper over `verify_wave_with_extras_and_policy` with `extra_theorems`
    /// under the session's configured policy.
    pub fn verify_wave_with_extras(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
    ) -> KernelOutcome {
        self.verify_wave_with_extras_and_policy(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            extra_theorems,
            self.config.policy,
        )
    }

    /// Incrementally verify newly appended wave declarations `wave_decl_start..arena.decls.len()`
    /// plus any upgraded base theorem slots (`< wave_decl_start`) and `extra_theorems` under an
    /// explicit `wave_policy` (e.g., `CheckPolicy::StrictArena` for `.kproof` overlays).
    pub fn verify_wave_with_extras_and_policy(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
        wave_policy: CheckPolicy,
    ) -> KernelOutcome {
        if self.failed {
            return KernelOutcome::Rejected(KernelError::new(
                "SESSION_FAILED",
                "streaming v2 session already aborted after a prior error",
            ));
        }
        if self.pending_delta.is_some() {
            return KernelOutcome::Rejected(KernelError::new(
                "PENDING_DELTA",
                "cannot verify wave while session has an uncommitted pending delta; call rollback_delta() first",
            ));
        }
        let (outcome, _) = self.verify_delta_inner(
            arena,
            wave_decl_start,
            self.config.num_threads,
            materialized_theorem_slots,
            extra_theorems,
            wave_policy,
            None,
            None,
            true,
            true,
        );
        outcome
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_delta_inner(
        &mut self,
        arena: &GlobalArena,
        wave_decl_start: usize,
        num_threads: usize,
        materialized_theorem_slots: &[usize],
        extra_theorems: &[Decl],
        wave_policy: CheckPolicy,
        by_name_undo: Option<&mut Vec<(u32, u32)>>,
        mut decl_upgrade_undo: Option<&mut Vec<(usize, DeclEntry)>>,
        poison_on_error: bool,
        record_elided_deps: bool,
    ) -> (KernelOutcome, CheckStats) {
        let mut delta_stats = CheckStats::default();
        if self.failed {
            return (
                KernelOutcome::Rejected(KernelError::new(
                    "SESSION_FAILED",
                    "streaming v2 session already aborted after a prior error",
                )),
                delta_stats,
            );
        }
        let was_failed = self.failed;
        if let Err(outcome) = self.check_arena_identity(arena) {
            if !poison_on_error {
                self.failed = was_failed;
            }
            return (outcome, delta_stats);
        }
        if let Some(cache) = self.tx_cache.as_mut() {
            cache.invalidate();
        }
        if wave_decl_start != self.verified_decl_len || wave_decl_start > arena.decls.len() {
            if poison_on_error {
                self.failed = true;
            }
            return (
                KernelOutcome::Rejected(KernelError::new(
                    "INVALID_WAVE_RANGE",
                    format!(
                        "wave_decl_start {wave_decl_start} does not match verified_decl_len {} (arena has {} decls)",
                        self.verified_decl_len,
                        arena.decls.len()
                    ),
                )),
                delta_stats,
            );
        }

        let setup_start = Timer::now();
        let mut upgraded_base_indices = Vec::new();
        let mut seen_upgraded: Set<usize> = Set::default();
        let mut wave_materialized_slots = Vec::new();
        let mut wave_materialized_set: Set<usize> = Set::default();
        for &slot in materialized_theorem_slots {
            if slot >= arena.decls.len() {
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (
                    KernelOutcome::Rejected(KernelError::new(
                        "INVALID_WAVE_RANGE",
                        format!(
                            "materialized theorem slot {slot} exceeds arena decl count {}",
                            arena.decls.len()
                        ),
                    )),
                    delta_stats,
                );
            }
            if decl_unit_span(arena, slot).2 {
                let name = format_name(arena, arena.decls[slot].name());
                let mut err = KernelError::new(
                    "INVALID_MATERIALIZED_THEOREM",
                    format!(
                        "materialized slot {slot} ({name}) cannot be inside an inductive block"
                    ),
                );
                prefix_decl_name(&mut err, &name);
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (KernelOutcome::Rejected(err), delta_stats);
            }
            if !matches!(arena.decls[slot], Decl::Theorem { .. }) {
                let name = format_name(arena, arena.decls[slot].name());
                let mut err = KernelError::new(
                    "INVALID_MATERIALIZED_THEOREM",
                    format!("materialized slot {slot} ({name}) must be a Theorem"),
                );
                prefix_decl_name(&mut err, &name);
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (KernelOutcome::Rejected(err), delta_stats);
            }
            if slot < wave_decl_start {
                if seen_upgraded.insert(slot) {
                    upgraded_base_indices.push(slot);
                }
            } else if wave_materialized_set.insert(slot) {
                wave_materialized_slots.push(slot);
            }
        }

        if let Err(outcome) =
            validate_extra_theorems_against_arena(arena, extra_theorems, arena.decls.len())
        {
            let dt = setup_start.elapsed();
            self.stats.dag_time += dt;
            delta_stats.dag_time = dt;
            if poison_on_error {
                self.failed = true;
            }
            return (outcome, delta_stats);
        }
        if let Err(outcome) = check_wave_theorem_cycles(
            arena,
            wave_decl_start,
            materialized_theorem_slots,
            extra_theorems,
            &self.elided_proof_deps,
        ) {
            let dt = setup_start.elapsed();
            self.stats.dag_time += dt;
            delta_stats.dag_time = dt;
            if poison_on_error {
                self.failed = true;
            }
            return (outcome, delta_stats);
        }

        let wave_decls = arena.decls.len() - wave_decl_start;
        self.stats.total_decls += wave_decls;
        delta_stats.total_decls = wave_decls;

        // In persistent single-phase streaming (`poison_on_error == true`), any materialized
        // theorems or extra theorems may have their proof-exclusive expressions reclaimed by
        // the caller in Phase D (`arena.rollback(proof_ckpt)`). Sync durable expressions first,
        // checkpoint before syncing ephemeral proof expressions, and unconditionally roll back
        // ephemeral expressions + restore theorem stubs after verification.
        let reclaim_ephemeral = poison_on_error
            && (!materialized_theorem_slots.is_empty() || !extra_theorems.is_empty());
        let ephem_set_opt = if wave_materialized_set.is_empty() {
            None
        } else {
            Some(&wave_materialized_set)
        };

        let (delta, ephem_ckpt) = if reclaim_ephemeral {
            let durable_expr_hi = compute_durable_expr_hi(
                arena,
                wave_decl_start,
                &wave_materialized_set,
                self.owned.synced_exprs,
            );
            if let Err(err) = self.owned.sync_exprs_up_to(arena, durable_expr_hi) {
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (err.into_outcome(), delta_stats);
            }
            let delta = match self.owned.sync_decls_tracked(
                arena,
                wave_decl_start,
                wave_policy,
                by_name_undo,
                ephem_set_opt,
            ) {
                Ok(d) => d,
                Err(err) => {
                    let dt = setup_start.elapsed();
                    self.stats.dag_time += dt;
                    delta_stats.dag_time = dt;
                    if poison_on_error {
                        self.failed = true;
                    }
                    return (err.into_outcome(), delta_stats);
                }
            };
            let ckpt = self.owned.checkpoint();
            if let Err(err) = self.owned.sync_exprs(arena) {
                self.owned.rollback_ephemeral(ckpt);
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (err.into_outcome(), delta_stats);
            }
            (delta, Some(ckpt))
        } else {
            if let Err(err) = self.owned.sync_exprs(arena) {
                let dt = setup_start.elapsed();
                self.stats.dag_time += dt;
                delta_stats.dag_time = dt;
                if poison_on_error {
                    self.failed = true;
                }
                return (err.into_outcome(), delta_stats);
            }
            let delta = match self.owned.sync_decls_tracked(
                arena,
                wave_decl_start,
                wave_policy,
                by_name_undo,
                ephem_set_opt,
            ) {
                Ok(d) => d,
                Err(err) => {
                    let dt = setup_start.elapsed();
                    self.stats.dag_time += dt;
                    delta_stats.dag_time = dt;
                    if poison_on_error {
                        self.failed = true;
                    }
                    return (err.into_outcome(), delta_stats);
                }
            };
            (delta, None)
        };

        self.stats.unsafe_skipped += delta.unsafe_skipped;
        self.stats.trust_axioms += delta.trust_axioms;
        self.stats.inductive_blocks += delta.inductive_blocks;
        delta_stats.unsafe_skipped = delta.unsafe_skipped;
        delta_stats.trust_axioms = delta.trust_axioms;
        delta_stats.inductive_blocks = delta.inductive_blocks;

        enum DeltaWorkItem {
            Group(source::Group),
            Theorem {
                v2_idx: usize,
                entry: DeclEntry,
                counts_safe: bool,
            },
        }

        let need_level_sched =
            !upgraded_base_indices.is_empty() || !wave_materialized_slots.is_empty();
        let mut work_items: Vec<DeltaWorkItem> = Vec::new();
        let mut work_units: Vec<usize> = Vec::new();
        let mut extra_entries: Vec<DeclEntry> = Vec::with_capacity(extra_theorems.len());

        let prep_res: R<()> = (|| {
            if need_level_sched {
                let groups_len = self.owned.groups.len();
                for gi in delta.groups_start..groups_len {
                    let g = self.owned.groups[gi];
                    let first_name = NameId(self.owned.decls[g.first as usize].name);
                    let slot = arena
                        .get_decl_id(first_name)
                        .map(|d| d.0 as usize)
                        .unwrap_or(usize::MAX);
                    if wave_materialized_set.contains(&slot) {
                        continue;
                    }
                    let unit = if slot < arena.decls.len() {
                        decl_unit_span(arena, slot).0
                    } else {
                        slot
                    };
                    work_items.push(DeltaWorkItem::Group(g));
                    work_units.push(unit);
                }
                for &slot in &wave_materialized_slots {
                    let decl = &arena.decls[slot];
                    let name = decl.name();
                    let raw = self
                        .owned
                        .by_name
                        .get(name.0 as usize)
                        .copied()
                        .unwrap_or(u32::MAX);
                    if raw == u32::MAX && self.owned.first_decline.is_some() {
                        continue;
                    }
                    if raw >= PARTIAL_BIT {
                        return Err(V2Error::invalid(
                            "INVALID_MATERIALIZED_THEOREM",
                            format!(
                                "materialized theorem {} has no logical declaration slot",
                                format_name(arena, name)
                            ),
                        ));
                    }
                    let v2_idx = raw as usize;
                    let entry = self.owned.translate_theorem_decl(arena, decl)?;
                    let mut target_entry = self.owned.decls[v2_idx];
                    target_entry.kind = entry.kind;
                    work_items.push(DeltaWorkItem::Theorem {
                        v2_idx,
                        entry: target_entry,
                        counts_safe: true,
                    });
                    work_units.push(slot);
                }
                for &slot in &upgraded_base_indices {
                    let decl = &arena.decls[slot];
                    let name = decl.name();
                    let raw = self
                        .owned
                        .by_name
                        .get(name.0 as usize)
                        .copied()
                        .unwrap_or(u32::MAX);
                    if raw >= PARTIAL_BIT {
                        return Err(V2Error::invalid(
                            "INVALID_MATERIALIZED_THEOREM",
                            format!(
                                "upgraded theorem {} has no logical declaration slot",
                                format_name(arena, name)
                            ),
                        ));
                    }
                    let v2_idx = raw as usize;
                    let entry = self.owned.translate_theorem_decl(arena, decl)?;
                    let mut target_entry = self.owned.decls[v2_idx];
                    target_entry.kind = entry.kind;
                    work_items.push(DeltaWorkItem::Theorem {
                        v2_idx,
                        entry: target_entry,
                        counts_safe: !poison_on_error,
                    });
                    work_units.push(slot);
                }
            }
            for td in extra_theorems {
                let entry = self.owned.translate_theorem_decl(arena, td)?;
                extra_entries.push(entry);
            }
            Ok(())
        })();
        let levels = if prep_res.is_ok() && need_level_sched {
            partition_work_levels(arena, &work_units)
        } else {
            Vec::new()
        };
        let dt = setup_start.elapsed();
        self.stats.dag_time += dt;
        delta_stats.dag_time = dt;
        if let Err(e) = prep_res {
            if let Some(ckpt) = ephem_ckpt {
                self.owned.rollback_ephemeral(ckpt);
            }
            if poison_on_error {
                self.failed = true;
            }
            return (e.into_outcome(), delta_stats);
        }

        let check_start = Timer::now();
        let workers = resolve_threads(num_threads);
        let mut swapped: Vec<(usize, DeclKind)> = Vec::new();
        let checked_res: R<usize> = (|| {
            let mut checked = 0usize;
            if !need_level_sched {
                let program = self.owned.view(arena);
                let prim = Primitives::new(&program);
                let groups = &program.groups[delta.groups_start..];
                if workers.min(groups.len()) <= 1 {
                    let heap = self
                        .reusable_heaps
                        .iter_mut()
                        .find_map(Option::take)
                        .filter(|h| !h.val.is_empty())
                        .unwrap_or_default();
                    let mut checker = Check::with_heap(&program, prim, &self.naturals, heap, None);
                    let res = (|| -> R<usize> {
                        let mut n = 0usize;
                        for &g in groups {
                            n += checker.check_group(g)?;
                        }
                        Ok(n)
                    })();
                    checker.h.clear_for_reuse();
                    if let Some(slot) = self.reusable_heaps.iter_mut().find(|s| s.is_none()) {
                        *slot = Some(checker.h);
                    } else {
                        self.reusable_heaps.push(Some(checker.h));
                    }
                    checked += res?;
                } else {
                    checked += run_groups(&program, groups, &prim, &self.naturals, workers)?;
                }
            } else {
                for level in levels {
                    let mut lvl_groups: Vec<source::Group> = Vec::new();
                    let mut lvl_thms: Vec<(usize, DeclEntry, bool)> = Vec::new();
                    for item_idx in level {
                        match work_items[item_idx] {
                            DeltaWorkItem::Group(g) => lvl_groups.push(g),
                            DeltaWorkItem::Theorem {
                                v2_idx,
                                entry,
                                counts_safe,
                            } => lvl_thms.push((v2_idx, entry, counts_safe)),
                        }
                    }
                    {
                        let program = self.owned.view(arena);
                        let prim = Primitives::new(&program);
                        if !lvl_groups.is_empty() {
                            checked +=
                                run_groups(&program, &lvl_groups, &prim, &self.naturals, workers)?;
                        }
                        if !lvl_thms.is_empty() {
                            let entries: Vec<DeclEntry> =
                                lvl_thms.iter().map(|&(_, e, _)| e).collect();
                            let _ =
                                run_theorems(&program, &entries, &prim, &self.naturals, workers)?;
                            for &(_, _, counts_safe) in &lvl_thms {
                                if counts_safe {
                                    checked += 1;
                                }
                            }
                        }
                    }
                    // Expose verified theorem bodies ONLY after their topological level passes.
                    for (v2_idx, entry, _) in lvl_thms {
                        let old_entry = self.owned.decls[v2_idx];
                        if !reclaim_ephemeral {
                            if let Some(undo) = decl_upgrade_undo.as_deref_mut() {
                                undo.push((v2_idx, old_entry));
                            }
                        }
                        self.owned.set_decl_kind(v2_idx, entry.kind);
                        if reclaim_ephemeral {
                            swapped.push((v2_idx, old_entry.kind));
                        }
                    }
                }
            }
            if !extra_entries.is_empty() {
                let program = self.owned.view(arena);
                let prim = Primitives::new(&program);
                checked += run_theorems(&program, &extra_entries, &prim, &self.naturals, workers)?;
            }
            if self.owned.first_decline.is_none()
                && delta.partials_start < self.owned.compiler_partials.len()
            {
                let program = self.owned.view(arena);
                let prim = Primitives::new(&program);
                checked += run_compiler_partials(
                    &program,
                    &program.compiler_partials[delta.partials_start..],
                    &prim,
                    &self.naturals,
                    workers,
                )?;
            }
            Ok(checked)
        })();
        let ct = check_start.elapsed();
        self.stats.check_time += ct;
        delta_stats.check_time = ct;

        if let Some(ckpt) = ephem_ckpt {
            for (v2_idx, old_kind) in swapped.into_iter().rev() {
                self.owned.set_decl_kind(v2_idx, old_kind);
            }
            self.owned.rollback_ephemeral(ckpt);
            self.mark_worker_slots_dirty();
        } else if !upgraded_base_indices.is_empty() {
            self.mark_worker_slots_dirty();
        }
        self.invalidate_decl_index();

        match checked_res {
            Ok(checked) => {
                self.stats.safe_checked += checked;
                delta_stats.safe_checked = checked;
                if let Some(decline_name) = self.owned.first_decline {
                    if poison_on_error {
                        self.failed = true;
                    }
                    return (
                        KernelOutcome::Declined(format!(
                            "unsupported compiler axiom: {}",
                            format_name(arena, decline_name)
                        )),
                        delta_stats,
                    );
                }
                self.verified_decl_len = arena.decls.len();
                if record_elided_deps {
                    self.elided_proof_deps.record_theorem_vals(
                        arena,
                        materialized_theorem_slots,
                        extra_theorems,
                    );
                }
                self.waves_verified += 1;
                (KernelOutcome::Accepted, delta_stats)
            }
            Err(e) => {
                if poison_on_error {
                    self.failed = true;
                }
                (e.into_outcome(), delta_stats)
            }
        }
    }
}

/// Single local declaration (`FVarId` hypothesis or `let`-binding) inside a `LocalCtx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalDecl {
    pub fvar_id: FVarId,
    pub user_name: NameId,
    pub ty: ExprId,
    pub let_val: Option<ExprId>,
}

/// Checkpoint token for O(delta) rollback of a `LocalCtx`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocalCtxCheckpoint {
    len: usize,
}

/// Ordered local context mapping free variables (`FVarId`) to their declared types
/// and optional `let`-values for elaborator / LSP queries on `V2Transaction`.
#[derive(Clone, Debug, Default)]
pub struct LocalCtx {
    decls: Vec<LocalDecl>,
    by_id: Map<FVarId, usize>,
}

impl LocalCtx {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.decls.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.decls.is_empty()
    }

    #[inline]
    pub fn decls(&self) -> &[LocalDecl] {
        &self.decls
    }

    #[inline]
    pub fn get(&self, id: FVarId) -> Option<&LocalDecl> {
        self.by_id.get(&id).map(|&idx| &self.decls[idx])
    }

    /// Push a local hypothesis `(fvar_id : ty)`. Rejects duplicate `FVarId`s.
    pub fn push_local(
        &mut self,
        fvar_id: FVarId,
        user_name: NameId,
        ty: ExprId,
    ) -> Result<(), KernelError> {
        if self.by_id.contains_key(&fvar_id) {
            return Err(KernelError::new(
                "DUPLICATE_FVAR",
                format!("duplicate local FVarId {}", fvar_id.0),
            ));
        }
        let idx = self.decls.len();
        self.decls.push(LocalDecl {
            fvar_id,
            user_name,
            ty,
            let_val: None,
        });
        self.by_id.insert(fvar_id, idx);
        Ok(())
    }

    /// Push a local `let`-binding `(fvar_id : ty := val)`. Rejects duplicate `FVarId`s.
    pub fn push_let(
        &mut self,
        fvar_id: FVarId,
        user_name: NameId,
        ty: ExprId,
        val: ExprId,
    ) -> Result<(), KernelError> {
        if self.by_id.contains_key(&fvar_id) {
            return Err(KernelError::new(
                "DUPLICATE_FVAR",
                format!("duplicate local FVarId {}", fvar_id.0),
            ));
        }
        let idx = self.decls.len();
        self.decls.push(LocalDecl {
            fvar_id,
            user_name,
            ty,
            let_val: Some(val),
        });
        self.by_id.insert(fvar_id, idx);
        Ok(())
    }

    /// Pop the most recently pushed local declaration.
    pub fn pop(&mut self) -> Option<LocalDecl> {
        let decl = self.decls.pop()?;
        self.by_id.remove(&decl.fvar_id);
        Some(decl)
    }

    #[inline]
    pub fn checkpoint(&self) -> LocalCtxCheckpoint {
        LocalCtxCheckpoint {
            len: self.decls.len(),
        }
    }

    /// Roll back all locals pushed after `ckpt`.
    pub fn rollback(&mut self, ckpt: LocalCtxCheckpoint) {
        while self.decls.len() > ckpt.len {
            if let Some(d) = self.decls.pop() {
                self.by_id.remove(&d.fvar_id);
            }
        }
    }
}

fn validate_tx_expr(arena: &GlobalArena, expr: ExprId) -> R<()> {
    let Some(hot) = arena.expr_hot.get(expr.0 as usize) else {
        return Err(V2Error::invalid(
            "INVALID_EXPR",
            format!("expression id {} out of bounds", expr.0),
        ));
    };
    if hot.loose_bvar_range > 0
        && (hot.loose_bvar_range != u16::MAX || expr_has_loose_bvar_exact(arena, expr))
    {
        return Err(V2Error::invalid(
            "LOOSE_BVAR",
            format!("expression {} contains loose bound variables", expr.0),
        ));
    }
    Ok(())
}

struct CachedLocalCtx {
    decls: Vec<LocalDecl>,
    level_params: Vec<NameId>,
    params_list: List,
    root_env: Env,
    fvar_vals: Map<u32, V>,
    local_to_fvar: Map<u32, FVarId>,
}

#[derive(Default)]
struct TxQueryCache {
    heap: Option<Heap>,
    compute: Option<ComputeScratch>,
    readback: ReadbackScratch,
    prim: Option<(usize, u64, Primitives)>,
    local_ctx: Option<CachedLocalCtx>,
    transparency: TransparencyMode,
}

impl TxQueryCache {
    fn invalidate(&mut self) {
        if let Some(h) = self.heap.as_mut() {
            h.clear_for_new_program();
        }
        self.compute = None;
        self.readback.prepare();
        self.prim = None;
        self.local_ctx = None;
    }

    fn invalidate_heap_and_ctx(&mut self) {
        if let Some(h) = self.heap.as_mut() {
            h.clear_for_new_program();
        }
        self.compute = None;
        self.local_ctx = None;
    }
}

impl Check<'_> {
    fn bind_query_level_params(&mut self, params: List) -> Env {
        if params == 0 {
            return 0;
        }
        let n = self.p.lists.get(params).len();
        let mut xs = SmallArgs::new();
        for i in 1..=n {
            xs.push(self.h.levels.param(i as u32));
        }
        let args = self.h.levels.lists.intern(&xs);
        self.root(params, args)
    }

    /// Incrementally synchronize `cached` with `(ctx, level_params)`, reusing the longest common
    /// prefix of already typechecked locals in O(1) for unchanged contexts and O(delta) on pushes.
    fn sync_local_ctx(
        &mut self,
        ctx: &LocalCtx,
        level_params: &[NameId],
        params_list: List,
        cached_slot: &mut Option<CachedLocalCtx>,
    ) -> R<Env> {
        let needs_reset = match cached_slot.as_ref() {
            Some(c) => c.level_params.as_slice() != level_params,
            None => true,
        };
        if needs_reset {
            self.h.clear();
            let root_env = self.bind_query_level_params(params_list);
            *cached_slot = Some(CachedLocalCtx {
                decls: Vec::with_capacity(ctx.len()),
                level_params: level_params.to_vec(),
                params_list,
                root_env,
                fvar_vals: Map::default(),
                local_to_fvar: Map::default(),
            });
        }

        let cached = cached_slot.as_mut().expect("cached local ctx initialized");
        let lcp = cached
            .decls
            .iter()
            .zip(ctx.decls().iter())
            .take_while(|(a, b)| a == b)
            .count();

        if lcp < cached.decls.len() {
            for removed in cached.decls.drain(lcp..) {
                if let Some(old_v) = cached.fvar_vals.remove(&removed.fvar_id.0) {
                    if removed.let_val.is_none() {
                        if let Val::Local(raw_id, _) = self.node(old_v) {
                            cached.local_to_fvar.remove(&raw_id);
                        }
                    }
                }
            }
            // Clear `ExprId -> Val` cache so removed or replaced FVars cannot hit stale entries.
            self.h.eval.clear();
        }

        let root_env = cached.root_env;
        let tail = &ctx.decls()[lcp..];
        let mut fvar_vals = std::mem::take(&mut cached.fvar_vals);

        if tail.is_empty() {
            self.fvar_vals = Some(fvar_vals);
            return Ok(root_env);
        }

        self.fvar_vals = Some(fvar_vals);
        let mut pushed_decls: Vec<LocalDecl> = Vec::with_capacity(tail.len());
        let mut pushed_locals: Vec<u32> = Vec::new();

        let arena = self
            .p
            .arena_ref()
            .expect("V2Transaction requires GlobalArena-backed ProgramView");
        let res: R<()> = (|| {
            for &decl in tail {
                validate_tx_expr(arena, decl.ty)?;
                let ty_v = self.eval(decl.ty.0, root_env)?;
                let _ = self.sort(ty_v)?;
                if let Some(val_e) = decl.let_val {
                    validate_tx_expr(arena, val_e)?;
                    let val_v = self.eval(val_e.0, root_env)?;
                    self.check(val_v, ty_v)?;
                    self.fvar_vals
                        .as_mut()
                        .expect("fvar_vals initialized")
                        .insert(decl.fvar_id.0, val_v);
                } else {
                    let lv = self.try_local(ty_v)?;
                    let Val::Local(raw_id, _) = self.node(lv) else {
                        unreachable!("local returns Val::Local")
                    };
                    cached.local_to_fvar.insert(raw_id, decl.fvar_id);
                    pushed_locals.push(raw_id);
                    self.fvar_vals
                        .as_mut()
                        .expect("fvar_vals initialized")
                        .insert(decl.fvar_id.0, lv);
                }
                pushed_decls.push(decl);
            }
            Ok(())
        })();

        if let Err(err) = res {
            fvar_vals = self.fvar_vals.take().unwrap_or_default();
            for d in &pushed_decls {
                fvar_vals.remove(&d.fvar_id.0);
            }
            for raw_id in pushed_locals {
                cached.local_to_fvar.remove(&raw_id);
            }
            self.h.eval.clear();
            cached.fvar_vals = fvar_vals;
            return Err(err);
        }

        cached.decls.extend(pushed_decls);
        Ok(root_env)
    }
}

/// RAII transactional guard over `(V2Session, GlobalArena)`.
/// Automatically rolls back both `V2Session` and `GlobalArena` on `Drop` unless `commit()` is called.
pub struct V2Transaction<'a> {
    session: &'a mut V2Session,
    arena: &'a mut GlobalArena,
    initial_arena_id: u64,
    expected_arena_epoch: u64,
    arena_ckpt: ArenaCheckpoint,
    v2_ckpt: V2Checkpoint,
    by_name_undo: Vec<(u32, u32)>,
    decl_upgrade_undo: Vec<(usize, DeclEntry)>,
    preexisting_failed: bool,
    preexisting_pending_delta: bool,
    tx_delta_verified: bool,
    tx_delta_failed: bool,
    committed: bool,
    transparency: TransparencyMode,
    step_budget: u64,
    query_cache: TxQueryCache,
}

impl<'a> V2Transaction<'a> {
    #[inline]
    pub fn arena(&self) -> &GlobalArena {
        self.arena
    }

    /// Borrow the underlying `GlobalArena` mutably to intern query/declaration terms or stage
    /// new declarations prior to [`Self::verify_delta_with_policy`].
    ///
    /// # Append-Only Trust Boundary
    /// Callers must treat the arena as strictly append-only above the transaction checkpoint and
    /// must not mutate, reorder, replace, or truncate entries in `0..verified_decl_len`, leave
    /// unverified `extra_theorems` or `inductive_blocks` appended at commit time, swap the arena,
    /// or call [`GlobalArena::rollback`] directly (let [`V2Transaction`] manage rollback on drop).
    /// O(1) identity, `mutation_epoch`, and watermark checks reject direct `rollback`, arena
    /// replacement, and truncation below the checkpoint or verified/synced prefix without an O(N)
    /// scan over large bases; because `GlobalArena`'s `Vec` fields are `pub`, in-place overwrites
    /// inside `0..verified_decl_len` are outside this O(1) guard (matching the trust boundary of
    /// `V2Session`, whose caller owns the arena between calls).
    #[inline]
    pub fn arena_mut(&mut self) -> &mut GlobalArena {
        self.arena
    }

    /// Return the current delta-unfolding transparency mode for local queries.
    #[inline]
    pub fn transparency(&self) -> TransparencyMode {
        self.transparency
    }

    /// Set the delta-unfolding transparency mode for `infer_expr` / `check_expr` / `is_def_eq` / `whnf`.
    /// Invalidates cached query reduction memos when the mode changes.
    #[inline]
    pub fn set_transparency(&mut self, mode: TransparencyMode) {
        if self.transparency != mode {
            self.transparency = mode;
            self.query_cache.invalidate_heap_and_ctx();
        }
    }

    /// Return the configured step budget per local query (`u64::MAX` = unlimited).
    #[inline]
    pub fn step_budget(&self) -> u64 {
        self.step_budget
    }

    /// Set a per-query step budget for `infer_expr` / `check_expr` / `is_def_eq` / `whnf`.
    /// Queries exceeding this budget cleanly return `Err(KernelError { code: "BUDGET", .. })`
    /// without poisoning the transaction.
    #[inline]
    pub fn set_step_budget(&mut self, budget: u64) {
        self.step_budget = budget.max(1);
    }

    #[inline]
    fn invalidate_query_cache(&mut self) {
        self.query_cache.invalidate();
    }

    fn run_tx_query<T>(
        &mut self,
        ctx: &LocalCtx,
        level_params: &[NameId],
        f: impl FnOnce(&mut Check<'_>, Env, &Map<u32, FVarId>, &mut ReadbackScratch) -> R<T>,
    ) -> Result<T, KernelError> {
        self.ensure_tx_ready()?;
        let expr_ckpt = self.session.owned.checkpoint();
        if let Err(err) = self.session.owned.sync_exprs(self.arena) {
            self.session.owned.rollback_ephemeral(expr_ckpt);
            self.query_cache.invalidate();
            return Err(err.into_kernel_error());
        }
        // Keep `OwnedProgram`'s cached `WellKnownNames` / type annotations synchronized
        // before constructing `ProgramView`, preventing ~24 hash rescans per query when
        // new names were interned into `arena`.
        self.session.owned.refresh_well_known(self.arena);

        let decl_len = self.session.owned.decls.len();
        let arena_epoch = self.arena.mutation_epoch();
        let prim_valid = matches!(
            self.query_cache.prim.as_ref(),
            Some((cached_len, cached_epoch, _))
                if *cached_len == decl_len && *cached_epoch == arena_epoch
        );
        if !prim_valid {
            self.query_cache.invalidate_heap_and_ctx();
            self.query_cache.prim = None;
        }

        let params_list = match self.query_cache.local_ctx.as_ref() {
            Some(c) if c.level_params.as_slice() == level_params => c.params_list,
            _ => self.intern_query_level_params(level_params)?,
        };

        let program = self.session.owned.view(self.arena);
        let prim = match self.query_cache.prim.take() {
            Some((_, _, p)) => p,
            None => Primitives::new(&program),
        };

        let mut heap = self.query_cache.heap.take().unwrap_or_default();
        if heap.val.len() > 262_144 || heap.env.len() > 262_144 || heap.big_bytes > (16 << 20) {
            heap.clear();
            self.query_cache.local_ctx = None;
        }
        let compute = self.query_cache.compute.take();
        let mut checker = Check::with_heap(&program, prim, &self.session.naturals, heap, compute);
        checker.limit = decl_len as u32;
        checker.allow_partials = false;
        checker.transparency = self.transparency;
        checker.steps = 0;
        checker.depth = 0;
        checker.budget = self.step_budget;
        checker.in_speculate = false;

        let mut cached_ctx = self.query_cache.local_ctx.take();
        let readback_scratch = &mut self.query_cache.readback;
        let res = match checker.sync_local_ctx(ctx, level_params, params_list, &mut cached_ctx) {
            Ok(root_env) => {
                let clears_after_sync = checker.h.clear_count;
                let local_to_fvar = &cached_ctx
                    .as_ref()
                    .expect("cached local ctx populated")
                    .local_to_fvar;
                let out = f(&mut checker, root_env, local_to_fvar, readback_scratch);
                if checker.h.clear_count != clears_after_sync {
                    cached_ctx = None;
                } else if let Some(c) = cached_ctx.as_mut() {
                    c.fvar_vals = checker.fvar_vals.take().unwrap_or_default();
                }
                out
            }
            Err(e) => Err(e),
        };

        let reset_heap = match &res {
            Err(V2Error::BudgetExhausted) => true,
            Err(V2Error::Boxed(kind)) => matches!(kind.as_ref(), V2ErrorKind::Declined(_)),
            Ok(_) => false,
        };
        self.query_cache.prim = Some((decl_len, arena_epoch, checker.prim));
        self.query_cache.transparency = self.transparency;
        if reset_heap {
            checker.h.clear();
            self.query_cache.heap = Some(checker.h);
            self.query_cache.compute = None;
            self.query_cache.local_ctx = None;
        } else {
            self.query_cache.heap = Some(checker.h);
            self.query_cache.compute = checker.compute;
            self.query_cache.local_ctx = cached_ctx;
        }

        res.map_err(V2Error::into_kernel_error)
    }

    #[inline]
    fn arena_prefix_lengths_intact(&self) -> bool {
        let c = self.arena_ckpt;
        let a = &*self.arena;
        c.names_len >= 1
            && a.names.len() >= c.names_len
            && c.levels_len >= 1
            && a.levels.len() >= c.levels_len
            && a.level_has_param.len() >= c.levels_len
            && a.expr_hot.len() >= c.exprs_len
            && a.cold_binders.len() >= c.cold_binders_len
            && a.cold_levels.len() >= c.cold_levels_len
            && a.cold_bignats.len() >= c.cold_bignats_len
            && a.cold_strings.len() >= c.cold_strings_len
            && a.decls.len() >= c.decls_len
            && a.decl_meta.len() >= c.decls_len
            && a.inductive_blocks.len() >= c.inductive_blocks_len
            && a.extra_theorems.len() >= c.extra_theorems_len
    }

    fn check_session_arena_identity(&mut self) -> Result<(), KernelError> {
        let was_failed = self.session.failed;
        match self.session.check_arena_identity(self.arena) {
            Ok(()) => Ok(()),
            Err(outcome) => {
                self.session.failed = was_failed;
                Err(match outcome {
                    KernelOutcome::Rejected(err) => err,
                    KernelOutcome::Declined(msg) => KernelError::new("DECLINED", msg),
                    KernelOutcome::Accepted => unreachable!(),
                })
            }
        }
    }

    fn check_arena_intact(&mut self) -> Result<(), KernelError> {
        if self.arena.mutation_epoch() != self.expected_arena_epoch
            || !self.arena_prefix_lengths_intact()
        {
            self.query_cache.invalidate();
            self.session.failed = true;
            return Err(KernelError::new(
                "ARENA_MUTATED",
                "GlobalArena was rolled back or truncated below its transaction checkpoint via arena_mut()",
            ));
        }
        if self.arena.decls.len() < self.session.verified_decl_len
            || self.arena.expr_hot.len() < self.session.owned.synced_exprs
        {
            self.query_cache.invalidate();
            self.session.failed = true;
            return Err(KernelError::new(
                "ARENA_MUTATED",
                "GlobalArena shrunk below the verified/synced prefix during V2Transaction",
            ));
        }
        Ok(())
    }

    fn ensure_tx_ready(&mut self) -> Result<(), KernelError> {
        if self.preexisting_failed || self.session.failed {
            return Err(KernelError::new(
                "SESSION_FAILED",
                "streaming v2 session already aborted after a prior error",
            ));
        }
        if self.preexisting_pending_delta {
            return Err(KernelError::new(
                "PENDING_DELTA",
                "cannot use V2Transaction while session has an uncommitted pending delta; call rollback_delta() first",
            ));
        }
        if self.tx_delta_failed {
            return Err(KernelError::new(
                "TX_DELTA_FAILED",
                "transaction delta verification failed; roll back this transaction before retrying",
            ));
        }
        if self.arena.arena_id() != self.initial_arena_id {
            self.query_cache.invalidate();
            self.session.failed = true;
            return Err(KernelError::new(
                "ARENA_MISMATCH",
                format!(
                    "arena identity {} changed during V2Transaction (expected {})",
                    self.arena.arena_id(),
                    self.initial_arena_id
                ),
            ));
        }
        self.check_session_arena_identity()?;
        self.check_arena_intact()
    }

    fn intern_query_level_params(&mut self, level_params: &[NameId]) -> Result<List, KernelError> {
        if level_params.is_empty() {
            return Ok(0);
        }
        let mut raw = SmallArgs::new();
        if level_params.len() <= 16 {
            for (i, &n) in level_params.iter().enumerate() {
                if (n.0 as usize) >= self.arena.names.len() {
                    return Err(KernelError::new(
                        "INVALID_LEVEL_PARAM",
                        format!("level parameter name {} out of bounds", n.0),
                    ));
                }
                if level_params[..i].contains(&n) {
                    return Err(KernelError::new(
                        "DUPLICATE_LEVEL_PARAM",
                        format!("duplicate level parameter {}", format_name(self.arena, n)),
                    ));
                }
                raw.push(n.0);
            }
        } else {
            let mut seen: Set<NameId> = Set::default();
            for &n in level_params {
                if (n.0 as usize) >= self.arena.names.len() {
                    return Err(KernelError::new(
                        "INVALID_LEVEL_PARAM",
                        format!("level parameter name {} out of bounds", n.0),
                    ));
                }
                if !seen.insert(n) {
                    return Err(KernelError::new(
                        "DUPLICATE_LEVEL_PARAM",
                        format!("duplicate level parameter {}", format_name(self.arena, n)),
                    ));
                }
                raw.push(n.0);
            }
        }
        Ok(self.session.owned.lists.intern(&raw))
    }

    /// Infer the type of `expr` under local context `ctx` and universe parameters `level_params`,
    /// reading the resulting `Val` back into `GlobalArena`.
    pub fn infer_expr(
        &mut self,
        ctx: &LocalCtx,
        expr: ExprId,
        level_params: &[NameId],
    ) -> Result<ExprId, KernelError> {
        validate_tx_expr(self.arena, expr).map_err(V2Error::into_kernel_error)?;
        let readback = self.run_tx_query(
            ctx,
            level_params,
            |checker, root_env, local_to_fvar, rb_scratch| {
                let v = checker.eval(expr.0, root_env)?;
                let ty = checker.infer(v)?;
                checker.readback_val_with_scratch(ty, level_params, local_to_fvar, rb_scratch)
            },
        )?;
        Ok(readback.intern_into(self.arena))
    }

    /// Verify that `expected_ty` is a valid type (`Sort _`) and `expr : expected_ty`
    /// under `ctx` and `level_params`.
    pub fn check_expr(
        &mut self,
        ctx: &LocalCtx,
        expr: ExprId,
        expected_ty: ExprId,
        level_params: &[NameId],
    ) -> Result<(), KernelError> {
        validate_tx_expr(self.arena, expected_ty).map_err(V2Error::into_kernel_error)?;
        validate_tx_expr(self.arena, expr).map_err(V2Error::into_kernel_error)?;
        self.run_tx_query(ctx, level_params, |checker, root_env, _, _| {
            let exp_v = checker.eval(expected_ty.0, root_env)?;
            let _ = checker.sort(exp_v)?;
            let v = checker.eval(expr.0, root_env)?;
            checker.check(v, exp_v)
        })
    }

    /// Decide definitional equality `lhs ≡ rhs` under `ctx` and `level_params`.
    pub fn is_def_eq(
        &mut self,
        ctx: &LocalCtx,
        lhs: ExprId,
        rhs: ExprId,
        level_params: &[NameId],
    ) -> Result<bool, KernelError> {
        validate_tx_expr(self.arena, lhs).map_err(V2Error::into_kernel_error)?;
        validate_tx_expr(self.arena, rhs).map_err(V2Error::into_kernel_error)?;
        self.run_tx_query(ctx, level_params, |checker, root_env, _, _| {
            let lv = checker.eval(lhs.0, root_env)?;
            let rv = checker.eval(rhs.0, root_env)?;
            checker.eq(lv, rv)
        })
    }

    /// Reduce `expr` to weak-head normal form under `ctx` and `level_params`,
    /// reading the reduced value back into `GlobalArena`.
    pub fn whnf(
        &mut self,
        ctx: &LocalCtx,
        expr: ExprId,
        level_params: &[NameId],
    ) -> Result<ExprId, KernelError> {
        validate_tx_expr(self.arena, expr).map_err(V2Error::into_kernel_error)?;
        let readback = self.run_tx_query(
            ctx,
            level_params,
            |checker, root_env, local_to_fvar, rb_scratch| {
                let v = checker.eval(expr.0, root_env)?;
                let w = checker.whnf(v)?;
                checker.readback_val_with_scratch(w, level_params, local_to_fvar, rb_scratch)
            },
        )?;
        Ok(readback.intern_into(self.arena))
    }

    fn verify_appended_tx_slice(
        &mut self,
        decl_start: usize,
        sub_names_cutoff: u32,
        sub_arena_ckpt: ArenaCheckpoint,
        sub_owned_ckpt: OwnedFullCheckpoint,
        sub_by_name_len: usize,
        sub_stats: CheckStats,
    ) -> Result<(), KernelError> {
        let policy = self.session.config.policy;
        let tx_transparency = self.transparency;
        let res: Result<(), KernelError> = (|| {
            self.session
                .owned
                .sync_exprs(self.arena)
                .map_err(V2Error::into_kernel_error)?;
            let delta = self
                .session
                .owned
                .sync_decls_tracked(
                    self.arena,
                    decl_start,
                    policy,
                    Some(&mut self.by_name_undo),
                    None,
                )
                .map_err(V2Error::into_kernel_error)?;

            let arena_epoch = self.arena.mutation_epoch();
            let (checked, new_prim, out_heap, out_compute, cleared_after) = {
                let program = self.session.owned.view(self.arena);
                let new_prim = Primitives::new(&program);
                let prim_or_epoch_changed = match self.query_cache.prim.as_ref() {
                    Some((_, cached_epoch, old)) => {
                        *old != new_prim || *cached_epoch != arena_epoch
                    }
                    None => true,
                };
                let delta_touches_prim = self.arena.decls[decl_start..]
                    .iter()
                    .any(|d| new_prim.tracks_name(d.name().0));

                let mut heap = self.query_cache.heap.take().unwrap_or_default();
                let mut compute = self.query_cache.compute.take();
                // Kernel declaration checking ALWAYS runs in `TransparencyMode::All`.
                // - Clear `heap`, `compute`, and `local_ctx` whenever transparency differs, the
                //   cached `Primitives` / arena epoch changed, any newly appended declaration
                //   touches a built-in/literal companion (preventing stale `memo[v_str].ty` from
                //   bypassing `validate_string()` after e.g. a later `Char.ofNat`), or heap size
                //   exceeds the warm threshold.
                // - Otherwise retain warm base evaluations while clearing `heap.eval` and
                //   `heap.equal` in O(1) so `Env = 0` query `FVar` evaluations and pre-definition
                //   negative `EqCache` entries cannot leak across `add_decl`.
                if tx_transparency != TransparencyMode::All
                    || prim_or_epoch_changed
                    || delta_touches_prim
                    || heap.val.len() > 262_144
                    || heap.env.len() > 262_144
                    || heap.big_bytes > (16 << 20)
                {
                    heap.clear();
                    compute = None;
                    self.query_cache.local_ctx = None;
                } else {
                    heap.eval.clear();
                    heap.equal.clear();
                }
                let mut checker = Check::with_heap(
                    &program,
                    new_prim.clone(),
                    &self.session.naturals,
                    heap,
                    compute,
                );
                let clears_before = checker.h.clear_count;
                let mut n = 0usize;
                let check_res: Result<(), KernelError> = (|| {
                    for &g in &program.groups[delta.groups_start..] {
                        n += checker.check_group(g).map_err(V2Error::into_kernel_error)?;
                    }
                    if program.first_decline.is_none() {
                        let partials = &program.compiler_partials[delta.partials_start..];
                        for &d in partials {
                            checker
                                .check_partial_type(d)
                                .map_err(V2Error::into_kernel_error)?;
                        }
                        for &d in partials {
                            checker
                                .check_partial_body(d)
                                .map_err(V2Error::into_kernel_error)?;
                        }
                        n += partials.len();
                    }
                    Ok(())
                })();
                let has_partials = program.first_decline.is_none()
                    && delta.partials_start < program.compiler_partials.len();
                if let Err(err) = check_res {
                    checker.h.clear_for_new_program();
                    self.query_cache.heap = Some(checker.h);
                    return Err(err);
                }
                // Clear cached evaluations after `allow_partials = true` OR if the transaction's
                // active transparency mode is stricter than `TransparencyMode::All`.
                // Also detect any `Heap::maybe_clear()` inside `check_group` so `CachedLocalCtx`
                // never retains dangling `Env` / `V` handles pointing into a cleared heap!
                let need_clear_after = has_partials || tx_transparency != TransparencyMode::All;
                if need_clear_after {
                    checker.h.clear();
                    checker.compute = None;
                }
                let heap_was_cleared = need_clear_after || checker.h.clear_count != clears_before;
                (n, new_prim, checker.h, checker.compute, heap_was_cleared)
            };

            if let Some(decline_name) = self.session.owned.first_decline {
                let mut h = out_heap;
                h.clear_for_new_program();
                self.query_cache.heap = Some(h);
                return Err(KernelError::new(
                    "DECLINED",
                    format!(
                        "unsupported compiler axiom: {}",
                        format_name(self.arena, decline_name)
                    ),
                ));
            }
            self.session.stats.total_decls += self.arena.decls.len() - decl_start;
            self.session.stats.safe_checked += checked;
            self.session.stats.unsafe_skipped += delta.unsafe_skipped;
            self.session.stats.trust_axioms += delta.trust_axioms;
            self.session.stats.inductive_blocks += delta.inductive_blocks;
            self.session.verified_decl_len = self.arena.decls.len();

            self.query_cache.heap = Some(out_heap);
            self.query_cache.compute = out_compute;
            self.query_cache.prim = Some((
                self.session.owned.decls.len(),
                self.arena.mutation_epoch(),
                new_prim,
            ));
            if cleared_after {
                self.query_cache.local_ctx = None;
            }
            Ok(())
        })();

        if res.is_err() {
            for decl in &self.arena.decls[decl_start..] {
                self.session.naturals.remove_name(decl.name().0);
            }
            self.session.naturals.retain_names_below(sub_names_cutoff);
            let mut tail_by_name = self.by_name_undo.split_off(sub_by_name_len);
            let mut empty_upgrades = Vec::new();
            self.session.owned.rollback_full(
                sub_owned_ckpt,
                &mut tail_by_name,
                &mut empty_upgrades,
            );
            self.session.stats = sub_stats;
            self.session.verified_decl_len = decl_start;
            self.arena.rollback(sub_arena_ckpt);
            self.expected_arena_epoch = self.arena.mutation_epoch();
            self.query_cache.invalidate();
        }
        res
    }

    /// Incrementally add and type-check a single non-inductive declaration inside this transaction.
    /// On error, atomically rolls back just this declaration so the transaction remains clean.
    pub fn add_decl(&mut self, decl: Decl) -> Result<DeclId, KernelError> {
        self.ensure_tx_ready()?;
        if matches!(
            decl,
            Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_)
        ) {
            return Err(KernelError::new(
                "ORPHAN_IND_DECL",
                "use add_inductive_block for Inductive/Constructor/Recursor declarations",
            ));
        }
        if self.session.verified_decl_len != self.arena.decls.len() {
            return Err(KernelError::new(
                "INVALID_WAVE_RANGE",
                "arena contains unverified declarations before add_decl",
            ));
        }
        let decl_start = self.arena.decls.len();
        let sub_names_cutoff = self.arena.names.len() as u32;
        let sub_arena_ckpt = self.arena.checkpoint();
        let sub_owned_ckpt = self.session.owned.full_checkpoint();
        let sub_by_name_len = self.by_name_undo.len();
        let sub_stats = self.session.stats;

        let id = self.arena.push_decl(decl);
        self.verify_appended_tx_slice(
            decl_start,
            sub_names_cutoff,
            sub_arena_ckpt,
            sub_owned_ckpt,
            sub_by_name_len,
            sub_stats,
        )?;
        Ok(id)
    }

    /// Incrementally add and type-check a complete inductive family block (`types`, `ctors`, `recs`)
    /// inside this transaction. On error, atomically rolls back just this block.
    pub fn add_inductive_block(
        &mut self,
        types: Vec<InductiveInfo>,
        ctors: Vec<ConstructorInfo>,
        recs: Vec<RecursorInfo>,
    ) -> Result<InductiveBlockSpan, KernelError> {
        self.ensure_tx_ready()?;
        if types.is_empty() {
            return Err(KernelError::new(
                "INVALID_IND_BLOCK_SPAN",
                "inductive block must contain at least one inductive type",
            ));
        }
        if self.session.verified_decl_len != self.arena.decls.len() {
            return Err(KernelError::new(
                "INVALID_WAVE_RANGE",
                "arena contains unverified declarations before add_inductive_block",
            ));
        }
        let decl_start = self.arena.decls.len();
        let sub_names_cutoff = self.arena.names.len() as u32;
        let sub_arena_ckpt = self.arena.checkpoint();
        let sub_owned_ckpt = self.session.owned.full_checkpoint();
        let sub_by_name_len = self.by_name_undo.len();
        let sub_stats = self.session.stats;

        let types_start = self.arena.decls.len() as u32;
        for ind in types {
            self.arena.push_decl(Decl::Inductive(ind));
        }
        let types_end = self.arena.decls.len() as u32;
        let ctors_start = types_end;
        for ctor in ctors {
            self.arena.push_decl(Decl::Constructor(ctor));
        }
        let ctors_end = self.arena.decls.len() as u32;
        let recs_start = ctors_end;
        for rec in recs {
            self.arena.push_decl(Decl::Recursor(rec));
        }
        let recs_end = self.arena.decls.len() as u32;
        let span = InductiveBlockSpan {
            types_start,
            types_end,
            ctors_start,
            ctors_end,
            recs_start,
            recs_end,
        };
        self.arena.inductive_blocks.push(span);

        self.verify_appended_tx_slice(
            decl_start,
            sub_names_cutoff,
            sub_arena_ckpt,
            sub_owned_ckpt,
            sub_by_name_len,
            sub_stats,
        )?;
        Ok(span)
    }

    pub fn verify_delta_with_policy(
        &mut self,
        num_threads: usize,
        extra_theorems: &[Decl],
        upgraded_indices: &[usize],
        wave_policy: CheckPolicy,
    ) -> (KernelOutcome, CheckStats) {
        if let Err(err) = self.ensure_tx_ready() {
            return (KernelOutcome::Rejected(err), CheckStats::default());
        }
        if self.tx_delta_verified || self.session.pending_delta.is_some() {
            return (
                KernelOutcome::Rejected(KernelError::new(
                    "PENDING_DELTA",
                    "verify_delta_with_policy already called in this transaction; commit or roll back first",
                )),
                CheckStats::default(),
            );
        }
        self.invalidate_query_cache();
        let (outcome, stats) = self.session.check_delta_with_policy(
            self.arena,
            num_threads,
            extra_theorems,
            upgraded_indices,
            wave_policy,
        );
        if matches!(outcome, KernelOutcome::Accepted) {
            self.tx_delta_verified = true;
        } else {
            // Immediately undo session mutations so rejected/declined declarations can never
            // linger in `session.owned` or be committed by a subsequent `commit()`.
            self.session.rollback_delta();
            self.tx_delta_failed = true;
        }
        (outcome, stats)
    }

    /// Commit verified transaction mutations, returning an error (and rolling back on `Drop`)
    /// if the session is failed, started with an uncommitted `pending_delta`, failed delta
    /// verification, had its arena mutated/rolled back/swapped via `arena_mut()`, or has
    /// unverified arena declarations, `extra_theorems`, or `inductive_blocks`.
    pub fn try_commit(mut self) -> Result<(), KernelError> {
        self.ensure_tx_ready()?;
        if self.arena.decls.len() != self.session.verified_decl_len {
            return Err(KernelError::new(
                "UNVERIFIED_TX_DECLS",
                format!(
                    "cannot commit V2Transaction with unverified arena declarations (arena={}, verified={})",
                    self.arena.decls.len(),
                    self.session.verified_decl_len
                ),
            ));
        }
        if self.arena.extra_theorems.len() != self.arena_ckpt.extra_theorems_len {
            return Err(KernelError::new(
                "UNVERIFIED_TX_DECLS",
                format!(
                    "cannot commit V2Transaction with unverified arena extra_theorems (arena={}, baseline={})",
                    self.arena.extra_theorems.len(),
                    self.arena_ckpt.extra_theorems_len
                ),
            ));
        }
        if self.arena.inductive_blocks.len() != self.session.owned.synced_blocks {
            return Err(KernelError::new(
                "UNVERIFIED_TX_DECLS",
                format!(
                    "cannot commit V2Transaction with unverified arena inductive_blocks (arena={}, synced={})",
                    self.arena.inductive_blocks.len(),
                    self.session.owned.synced_blocks
                ),
            ));
        }
        self.session.pending_delta = None;
        self.by_name_undo.clear();
        self.decl_upgrade_undo.clear();
        self.query_cache.transparency = self.transparency;
        let cache = std::mem::take(&mut self.query_cache);
        self.session.tx_cache = Some(Box::new(cache));
        self.committed = true;
        Ok(())
    }

    /// Commit verified transaction mutations; safely rolls back on `Drop` if any delta failed
    /// or unverified declarations are present in the arena.
    pub fn commit(self) {
        let _ = self.try_commit();
    }

    pub fn rollback(self) {
        drop(self);
    }
}

impl Drop for V2Transaction<'_> {
    fn drop(&mut self) {
        if !self.committed {
            let can_rollback_arena = self.arena.arena_id() == self.initial_arena_id
                && self.arena.mutation_epoch() == self.expected_arena_epoch
                && self.arena_prefix_lengths_intact();
            let same_session_arena = self.session.arena_id == Some(self.arena.arena_id());
            let prefix_shrunk = same_session_arena
                && (self.arena.decls.len() < self.session.verified_decl_len
                    || self.arena.expr_hot.len() < self.session.owned.synced_exprs);

            if self.preexisting_failed || self.preexisting_pending_delta {
                // Preserve pre-existing session state (including `failed` and any uncommitted
                // `pending_delta`) untouched; only restore arena mutations made inside this
                // unusable transaction handle.
                if can_rollback_arena {
                    self.arena.rollback(self.arena_ckpt);
                } else {
                    self.session.pending_delta = None;
                    self.session.failed = true;
                }
                return;
            }
            if self.session.pending_delta.is_some() {
                self.session.rollback_delta();
            }
            let base_decls = self.v2_ckpt.verified_decl_len.min(self.arena.decls.len());
            for decl in &self.arena.decls[base_decls..] {
                self.session.naturals.remove_name(decl.name().0);
            }
            self.session.restore_checkpoint(
                self.v2_ckpt,
                &mut self.by_name_undo,
                &mut self.decl_upgrade_undo,
            );
            if !can_rollback_arena || prefix_shrunk {
                self.session.failed = true;
                return;
            }
            self.arena.rollback(self.arena_ckpt);
            self.query_cache.invalidate();
            let cache = std::mem::take(&mut self.query_cache);
            self.session.tx_cache = Some(Box::new(cache));
        }
    }
}

/// Thin internal adapter allowing the non-TCB `flk-builtins-audit` crate to run pure non-native
/// symbolic reduction and `Eq`/quotient verification without exposing kernel internals.
#[doc(hidden)]
pub mod audit_support {
    use super::{
        Check, DeclId, ExprId, GlobalArena, KernelError, Map, NameId, OwnedProgram, Primitives,
        Scope, SharedNaturals, Val, ABS, E, V,
    };

    pub use super::level::{Levels, U};
    pub use super::nat::NatOp;

    pub fn format_name(arena: &GlobalArena, name: NameId) -> String {
        super::readback::format_name(arena, name)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub struct AuditVal(V);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct AuditScope(Scope);

    pub struct AuditProgram {
        owned: OwnedProgram,
        uses: Vec<u16>,
        expr_map: Map<u32, E>,
    }

    impl AuditProgram {
        pub fn from_arena_subset(
            arena: &GlobalArena,
            ordered_decls: &[DeclId],
        ) -> Result<Self, KernelError> {
            let (owned, uses, expr_map) = OwnedProgram::from_arena_subset(arena, ordered_decls)
                .map_err(super::V2Error::into_kernel_error)?;
            Ok(Self {
                owned,
                uses,
                expr_map,
            })
        }

        pub fn with_eval<R>(&self, arena: &GlobalArena, f: impl FnOnce(AuditEval<'_>) -> R) -> R {
            let view = self.owned.view_with_uses(arena, &self.uses);
            let mut prim = Primitives::new(&view);
            prim.clear_ops();
            let naturals = SharedNaturals::default();
            let mut c = Check::new(&view, prim, &naturals);
            c.limit = u32::MAX;
            c.allow_partials = false;
            let eval = AuditEval {
                c,
                expr_map: &self.expr_map,
                next_token: 1,
            };
            f(eval)
        }
    }

    pub struct AuditEval<'a> {
        c: Check<'a>,
        expr_map: &'a Map<u32, E>,
        next_token: u32,
    }

    impl AuditEval<'_> {
        pub fn check_quotient_eq(&mut self) -> Result<(), KernelError> {
            self.c.quotient_eq().map(|_| ()).map_err(|e| {
                KernelError::new("BUILTINS_PIN_ERROR", format!("{:?}", e.into_outcome()))
            })
        }

        pub fn check_quot_decl(
            &mut self,
            name: NameId,
            kind: crate::types::QuotKind,
            label: &str,
        ) -> Result<(), KernelError> {
            let d_entry = self.c.p.get(name.0).ok_or_else(|| {
                KernelError::new(
                    "BUILTINS_PIN_ERROR",
                    format!("`{label}` missing from scoped program"),
                )
            })?;
            let (_, env) = self.c.fresh(d_entry);
            let ty_v = self.c.eval(d_entry.ty, env).map_err(|e| {
                KernelError::new(
                    "BUILTINS_PIN_ERROR",
                    format!("`{label}` type eval failed: {:?}", e.into_outcome()),
                )
            })?;
            self.c.quotient(d_entry, kind, ty_v).map_err(|e| {
                KernelError::new(
                    "BUILTINS_PIN_ERROR",
                    format!("`{label}` failed pin check: {:?}", e.into_outcome()),
                )
            })
        }

        pub fn enable_nat_op(&mut self, name: NameId, op: NatOp) {
            self.c.prim.insert_op(name.0, op);
        }

        pub fn clear_heap(&mut self) {
            self.c.h.clear();
        }

        #[inline]
        pub fn level_one(&mut self) -> U {
            self.c.h.levels.succ(0)
        }

        #[inline]
        pub fn mk_sort(&mut self, u: U) -> AuditVal {
            AuditVal(self.c.v(Val::Sort(u)))
        }

        #[inline]
        pub fn mk_const(&mut self, name: NameId, levels: &[U]) -> AuditVal {
            let us = if levels.is_empty() {
                0
            } else {
                self.c.h.levels.lists.intern(levels)
            };
            AuditVal(self.c.v(Val::Const(name.0, us)))
        }

        #[inline]
        pub fn mk_app(&mut self, f: AuditVal, a: AuditVal) -> AuditVal {
            AuditVal(self.c.app(f.0, a.0))
        }

        #[inline]
        pub fn mk_proj(&mut self, struct_n: NameId, idx: u32, obj: AuditVal) -> AuditVal {
            AuditVal(self.c.v(Val::Proj(struct_n.0, idx, obj.0)))
        }

        #[inline]
        pub fn mk_nat_u64(&mut self, k: u64) -> AuditVal {
            AuditVal(self.c.v(Val::Small(k)))
        }

        #[inline]
        pub fn push_local(&mut self, ty: AuditVal) -> AuditVal {
            let tok = self.next_token;
            self.next_token = self.next_token.wrapping_add(1).max(1);
            AuditVal(self.c.v(Val::Local(ABS | tok, ty.0)))
        }

        #[inline]
        pub fn mk_pi(&mut self, local_v: AuditVal, body: AuditVal) -> AuditVal {
            AuditVal(self.c.abstract_pi(local_v.0, body.0))
        }

        #[inline]
        pub fn mk_lam(&mut self, local_v: AuditVal, body: AuditVal) -> AuditVal {
            AuditVal(self.c.abstract_lam(local_v.0, body.0))
        }

        #[inline]
        pub fn expect_forall(&self, ty: AuditVal) -> Option<(AuditVal, AuditScope)> {
            if let Val::Pi(d, s) = self.c.node(ty.0) {
                Some((AuditVal(d), AuditScope(s)))
            } else {
                None
            }
        }

        #[inline]
        pub fn inst(&mut self, scope: AuditScope, arg: AuditVal) -> Result<AuditVal, KernelError> {
            self.c.inst(scope.0, arg.0).map(AuditVal).map_err(|e| {
                KernelError::new(
                    "BUILTINS_PIN_ERROR",
                    format!("instantiation failed: {:?}", e.into_outcome()),
                )
            })
        }

        #[inline]
        pub fn eval_expr(&mut self, clean_expr: ExprId) -> Result<AuditVal, KernelError> {
            let &src_e = self.expr_map.get(&clean_expr.0).ok_or_else(|| {
                KernelError::new(
                    "BUILTINS_PIN_ERROR",
                    "built-in expression missing from scoped program",
                )
            })?;
            self.c.eval(src_e, 0).map(AuditVal).map_err(|err| {
                KernelError::new(
                    "BUILTINS_PIN_ERROR",
                    format!("expr eval failed: {:?}", err.into_outcome()),
                )
            })
        }

        #[inline]
        pub fn whnf(&mut self, v: AuditVal) -> Result<AuditVal, KernelError> {
            self.c.steps = 0;
            self.c.depth = 0;
            self.c.budget = u64::MAX;
            self.c.in_speculate = false;
            self.c.whnf(v.0).map(AuditVal).map_err(|e| {
                KernelError::new(
                    "BUILTINS_PIN_ERROR",
                    format!("whnf failed: {:?}", e.into_outcome()),
                )
            })
        }

        #[inline]
        pub fn infer_type(&mut self, v: AuditVal) -> Result<AuditVal, KernelError> {
            self.c.steps = 0;
            self.c.depth = 0;
            self.c.budget = u64::MAX;
            self.c.in_speculate = false;
            self.c.known_type(v.0).map(AuditVal).map_err(|e| {
                KernelError::new(
                    "BUILTINS_PIN_ERROR",
                    format!("infer_type failed: {:?}", e.into_outcome()),
                )
            })
        }

        #[inline]
        pub fn is_prop_type(&mut self, ty: AuditVal) -> bool {
            self.c.steps = 0;
            self.c.depth = 0;
            self.c.budget = u64::MAX;
            self.c.in_speculate = false;
            self.c.prop(ty.0).unwrap_or(false)
        }

        #[inline]
        pub fn def_eq_ok(&mut self, lhs: AuditVal, rhs: AuditVal) -> bool {
            self.c.steps = 0;
            self.c.depth = 0;
            self.c.budget = u64::MAX;
            self.c.in_speculate = false;
            self.c.eq(lhs.0, rhs.0).unwrap_or(false)
        }

        #[inline]
        pub fn unwrap_spine(&self, v: AuditVal, out: &mut Vec<AuditVal>) -> AuditVal {
            out.clear();
            if let Val::App(f, ..) = self.c.node(v.0) {
                out.extend(self.c.slice(v.0).iter().copied().map(AuditVal));
                AuditVal(f)
            } else {
                v
            }
        }

        #[inline]
        pub fn head_const_name(&self, v: AuditVal) -> Option<NameId> {
            if let Val::Const(n, _) = self.c.node(v.0) {
                Some(NameId(n))
            } else {
                None
            }
        }

        #[inline]
        pub fn head_const_no_levels(&self, v: AuditVal) -> Option<NameId> {
            if let Val::Const(n, 0) = self.c.node(v.0) {
                Some(NameId(n))
            } else {
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replace_scope_non_capturing_substitutes() {
        let mut a = GlobalArena::new();
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        let prop = c.v(Val::Sort(0));
        let x = c.local(prop);
        let y = c.local(prop);
        let w = c.local(prop);
        let z = c.local(prop);
        let body = c.app(x, y);
        let scope = Scope(ABS | y, body);
        let replaced = c.replace_scope(scope, x, w, prop).unwrap();
        let inst = c.inst(replaced, z).unwrap();
        assert_eq!(inst, c.app(w, z));
    }

    #[test]
    fn replace_scope_avoids_variable_capture() {
        let mut a = GlobalArena::new();
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        let prop = c.v(Val::Sort(0));
        let f = c.local(prop);
        let x = c.local(prop);
        let y = c.local(prop);
        let w = c.local(prop);
        // `fun y => f x`: substituting `x := y` MUST alpha-rename binder `y` so `y` is NOT captured!
        let body = c.app(f, x);
        let scope = Scope(ABS | y, body);
        let replaced = c.replace_scope(scope, x, y, prop).unwrap();
        assert_ne!(
            replaced.0,
            ABS | y,
            "binder y must be alpha-renamed to avoid capture"
        );
        let inst = c.inst(replaced, w).unwrap();
        assert_eq!(
            inst,
            c.app(f, y),
            "instantiating renamed binder with w must preserve free y"
        );
    }

    #[test]
    fn replace_scope_chained_capture_uses_authoritative_domain_and_scales_linearly() {
        let mut a = GlobalArena::new();
        a.finalize_readonly();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        let type0 = c.v(Val::Sort(1));
        let prop = c.v(Val::Sort(0));
        let x = c.local(type0);
        let w = c.local(type0);
        let u = c.local(type0);
        let y = c.local(x); // dependent binder: `y : x`
        let body = c.app(u, y);
        let lam = c.abstract_lam(y, body);
        let pi = c.abstract_pi(y, body);

        // 1. Chained non-capturing `[x := w]` followed by capturing `[u := y]` on both
        //    recursive and iterative paths must mint the renamed binder from the updated
        //    authoritative domain `w`, never stale `y`'s original type `x`.
        for force_iter in [false, true] {
            c.h.replaced.clear();
            c.depth = if force_iter { NATIVE_DEPTH_LIMIT } else { 0 };

            let lam1 = c.replace(lam, x, w).unwrap();
            let lam2 = c.replace(lam1, u, y).unwrap();
            let Val::Lam(dom, scope) = c.node(lam2) else {
                panic!("expected Val::Lam");
            };
            assert_eq!(dom, w);
            assert_ne!(scope.0 & ABS, 0);
            let renamed = scope.0 & !ABS;
            assert_ne!(renamed, y, "capturing substitution must alpha-rename y");
            let Val::Local(_, renamed_ty) = c.node(renamed) else {
                panic!("expected Val::Local for renamed binder");
            };
            assert_eq!(
                renamed_ty,
                w,
                "renamed binder must inherit authoritative substituted domain w (force_iter={force_iter})"
            );
            let fresh = c.local(dom);
            assert_eq!(c.inst(scope, fresh).unwrap(), c.app(y, fresh));

            let pi1 = c.replace(pi, x, w).unwrap();
            let pi2 = c.replace(pi1, u, y).unwrap();
            let Val::Pi(pdom, pscope) = c.node(pi2) else {
                panic!("expected Val::Pi");
            };
            assert_eq!(pdom, w);
            let prenamed = pscope.0 & !ABS;
            assert_ne!(prenamed, y);
            let Val::Local(_, prenamed_ty) = c.node(prenamed) else {
                panic!("expected Val::Local for renamed Pi binder");
            };
            assert_eq!(prenamed_ty, w);
        }

        // 2. Linear scaling on a 64-deep dependent Pi telescope `(x1 : P x0) -> ... -> (x64 : P x63) -> Prop`:
        //    non-capturing substitution `[x0 := w]` must remain O(N) instead of O(2^N).
        c.h.replaced.clear();
        c.depth = 0;
        let pred = c.local(type0);
        let x0 = c.local(type0);
        let mut vars = Vec::with_capacity(64);
        let mut prev = x0;
        for _ in 0..64 {
            let d = c.app(pred, prev);
            let v = c.local(d);
            vars.push(v);
            prev = v;
        }
        let mut tele = prop;
        for &v in vars.iter().rev() {
            tele = c.abstract_pi(v, tele);
        }
        let mut cur = c.replace(tele, x0, w).unwrap();
        let mut expected_prev = w;
        for _ in 0..64 {
            let Val::Pi(dom, sc) = c.node(cur) else {
                panic!("expected Val::Pi in dependent telescope");
            };
            assert_eq!(dom, c.app(pred, expected_prev));
            let next_local = c.local(dom);
            cur = c.inst(sc, next_local).unwrap();
            expected_prev = next_local;
        }
        assert_eq!(cur, prop);
    }

    #[test]
    fn dual_queue_deterministic_earliest_error_across_threads() {
        use crate::types::{BinderInfo, DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

        let mut a = GlobalArena::new_uninterned();
        let prop = a.push_uninterned_sort(LevelId::ZERO);
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.push_uninterned_sort(l1);
        let x_name = a.intern_name_str(NameId::ANONYMOUS, "x");
        let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
        let p_const = a.push_uninterned_const(p_name, &[]);
        a.push_decl(Decl::Axiom {
            name: p_name,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });

        // 40 declarations:
        // - index 3 is a light decl with an intentional type mismatch (`Prop : Prop` is invalid)
        // - index 35 is a HUGE heavy decl (200 nested binders -> guaranteed Queue 1 Heavy-LPT)
        //   that ALSO has a type mismatch!
        // Across all thread counts, deterministic earliest-error selection MUST report index 3!
        for i in 1..40usize {
            let name = a.intern_name_str(NameId::ANONYMOUS, &format!("d_{i}"));
            if i == 3 {
                a.push_decl(Decl::Definition {
                    name,
                    level_params: Box::new([]),
                    ty: p_const,
                    val: prop, // invalid: `Prop : Type`, not `P`
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([name]),
                });
            } else if i == 35 {
                let mut e = a.push_uninterned_bvar(0);
                for _ in 0..200 {
                    e = a.push_uninterned_lam(x_name, prop, e, BinderInfo::Default);
                }
                a.push_decl(Decl::Definition {
                    name,
                    level_params: Box::new([]),
                    ty: p_const,
                    val: e, // invalid heavy decl!
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([name]),
                });
            } else {
                let ty = a.push_uninterned_sort(if i % 2 == 0 { LevelId::ZERO } else { l1 });
                let _ = type0;
                a.push_decl(Decl::Axiom {
                    name,
                    level_params: Box::new([]),
                    ty,
                    is_unsafe: false,
                });
            }
        }
        a.finalize_readonly();

        let (base_out, _) = check_arena_v2(
            &a,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let KernelOutcome::Rejected(base_err) = base_out else {
            panic!("expected Rejected on 1T, got {base_out:?}");
        };
        assert!(
            base_err.detail.contains("[decl=d_3]"),
            "expected earliest decl d_3, got: {}",
            base_err.detail
        );

        for threads in [2, 4, 8] {
            let (out, _) = check_arena_v2(
                &a,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    ..CheckConfig::default()
                },
            );
            let KernelOutcome::Rejected(err) = out else {
                panic!("expected Rejected on {threads}T, got {out:?}");
            };
            assert_eq!(err.code, base_err.code);
            assert!(
                err.detail.contains("[decl=d_3]"),
                "{threads}T must deterministically report earliest decl d_3 (not heavy d_35): {}",
                err.detail
            );
        }
    }

    #[test]
    fn dual_queue_heavy_lpt_monotonicity_prevents_visibility_leak() {
        use crate::types::{BinderInfo, DefinitionSafety, LevelId, ReducibilityHints};

        let mut a = GlobalArena::new_uninterned();
        let prop = a.push_uninterned_sort(LevelId::ZERO);
        let x_name = a.intern_name_str(NameId::ANONYMOUS, "x");
        let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
        let p_const = a.push_uninterned_const(p_name, &[]);
        a.push_decl(Decl::Axiom {
            name: p_name,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });

        let late_name = a.intern_name_str(NameId::ANONYMOUS, "late_helper");
        let late_const = a.push_uninterned_const(late_name, &[]);

        // Build 32 decls:
        // - d_10 is heavy (~180 nodes) and illegally references `late_helper` (at index 28).
        // - d_28 (`late_helper`) is even heavier (~400 nodes) so Queue 1 pops d_28 BEFORE d_10!
        // `h_max_decl` monotonicity MUST clear `checker.h` before d_10 so d_10 cannot see `late_helper`.
        for i in 1..32usize {
            if i == 10 {
                let d10 = a.intern_name_str(NameId::ANONYMOUS, "d_10");
                let mut body = late_const;
                let mut ty = p_const;
                for _ in 0..90 {
                    body = a.push_uninterned_lam(x_name, prop, body, BinderInfo::Default);
                    ty = a.push_uninterned_forall(x_name, prop, ty, BinderInfo::Default);
                }
                a.push_decl(Decl::Definition {
                    name: d10,
                    level_params: Box::new([]),
                    ty,
                    val: body,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([d10]),
                });
            } else if i == 28 {
                let mut body = a.push_uninterned_bvar(0);
                let mut ty = p_const;
                for _ in 0..200 {
                    body = a.push_uninterned_lam(x_name, p_const, body, BinderInfo::Default);
                    ty = a.push_uninterned_forall(x_name, p_const, ty, BinderInfo::Default);
                }
                a.push_decl(Decl::Definition {
                    name: late_name,
                    level_params: Box::new([]),
                    ty,
                    val: body,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([late_name]),
                });
            } else {
                let n = a.intern_name_str(NameId::ANONYMOUS, &format!("ok_{i}"));
                a.push_decl(Decl::Axiom {
                    name: n,
                    level_params: Box::new([]),
                    ty: prop,
                    is_unsafe: false,
                });
            }
        }
        a.finalize_readonly();

        for threads in [1, 2, 4] {
            let (out, _) = check_arena_v2(
                &a,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::StrictArena,
                    ..CheckConfig::default()
                },
            );
            let KernelOutcome::Rejected(err) = out else {
                panic!("expected UNKNOWN_CONST on {threads}T, got {out:?}");
            };
            assert_eq!(err.code, "UNKNOWN_CONST", "{err}");
            assert!(err.detail.contains("[decl=d_10]"), "{err}");
        }
    }

    #[test]
    fn single_scoped_pool_enforces_partial_to_extra_theorem_soundness_barrier() {
        use crate::types::{BinderInfo, DefinitionSafety, LevelId, ReducibilityHints};

        let mut a = GlobalArena::new_uninterned();
        let prop = a.push_uninterned_sort(LevelId::ZERO);
        let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
        let p_const = a.push_uninterned_const(p_name, &[]);
        let x_name = a.intern_name_str(NameId::ANONYMOUS, "x");
        a.push_decl(Decl::Axiom {
            name: p_name,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let p_to_p = a.push_uninterned_forall(x_name, p_const, p_const, BinderInfo::Default);
        let b0 = a.push_uninterned_bvar(0);
        let id_p = a.push_uninterned_lam(x_name, p_const, b0, BinderInfo::Default);

        for i in 0..20usize {
            let n = a.intern_name_str(NameId::ANONYMOUS, &format!("ax_{i}"));
            a.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
        }
        let part_name = a.intern_name_str(NameId::ANONYMOUS, "my_partial");
        let part_const = a.push_uninterned_const(part_name, &[]);
        let part_b0 = a.push_uninterned_bvar(0);
        let part_rec_app = a.push_uninterned_app(part_const, part_b0);
        let part_body = a.push_uninterned_lam(x_name, p_const, part_rec_app, BinderInfo::Default);
        a.push_decl(Decl::Definition {
            name: part_name,
            level_params: Box::new([]),
            ty: p_to_p,
            val: part_body,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Partial,
            all: Box::new([part_name]),
        });
        // A valid theorem in main arena, plus an extra theorem whose proof illegally references
        // `my_partial` — MUST be rejected after Phase 2b -> Phase 3 heap clear!
        let thm_name = a.intern_name_str(NameId::ANONYMOUS, "t_extra");
        a.push_decl(Decl::Theorem {
            name: thm_name,
            level_params: Box::new([]),
            ty: p_to_p,
            val: id_p,
            all: Box::new([thm_name]),
        });
        a.extra_theorems.push(Decl::Theorem {
            name: thm_name,
            level_params: Box::new([]),
            ty: p_to_p,
            val: part_const,
            all: Box::new([thm_name]),
        });
        a.finalize_readonly();

        for threads in [1, 2, 4] {
            let (out, _) = check_arena_v2(
                &a,
                CheckConfig {
                    num_threads: threads,
                    policy: CheckPolicy::OleanLibrary,
                    ..CheckConfig::default()
                },
            );
            let KernelOutcome::Rejected(err) = out else {
                panic!("expected Rejected on {threads}T, got {out:?}");
            };
            assert_eq!(err.code, "UNKNOWN_CONST", "{err}");
            assert!(err.detail.contains("[decl=t_extra]"), "{err}");
        }
    }

    #[test]
    fn v2_tx_local_ctx_infer_check_whnf_defeq_and_unbound_fvar_rejection() {
        use crate::types::{BinderInfo, LevelId, LevelNode};

        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let t_name = arena.intern_name_str(NameId::ANONYMOUS, "T");
        let p_name = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let t_const = arena.intern_const(t_name, &[]);
        let p_const = arena.intern_const(p_name, &[]);
        arena.push_decl(Decl::Axiom {
            name: t_name,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: p_name,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });

        let (session, _) = V2Session::from_arena(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let mut session = session.expect("base session valid");

        {
            let mut tx = session.begin_tx(&mut arena);
            let x_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "x");
            let f_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "f");
            let y_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "y");
            let z_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "z");
            let u_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "u");
            let t_to_t =
                tx.arena_mut()
                    .intern_forall(z_name, t_const, t_const, BinderInfo::Default);
            let fv_x = tx.arena_mut().intern_fvar(FVarId(10));
            let fv_f = tx.arena_mut().intern_fvar(FVarId(11));
            let fv_y = tx.arena_mut().intern_fvar(FVarId(12));
            let fv_hp1 = tx.arena_mut().intern_fvar(FVarId(13));
            let fv_hp2 = tx.arena_mut().intern_fvar(FVarId(14));
            let fv_unbound = tx.arena_mut().intern_fvar(FVarId(999));
            let fx = tx.arena_mut().intern_app(fv_f, fv_x);
            let b0 = tx.arena_mut().intern_bvar(0);
            let f_b0 = tx.arena_mut().intern_app(fv_f, b0);
            let lam_f = tx
                .arena_mut()
                .intern_lam(z_name, t_const, f_b0, BinderInfo::Default);
            let beta_redex = tx.arena_mut().intern_app(lam_f, fv_x);

            let mut ctx = LocalCtx::new();
            ctx.push_local(FVarId(10), x_name, t_const).unwrap();
            ctx.push_local(FVarId(11), f_name, t_to_t).unwrap();
            ctx.push_local(FVarId(13), x_name, p_const).unwrap();
            ctx.push_local(FVarId(14), y_name, p_const).unwrap();
            assert_eq!(
                ctx.push_local(FVarId(10), x_name, t_const)
                    .unwrap_err()
                    .code,
                "DUPLICATE_FVAR"
            );
            let ckpt = ctx.checkpoint();
            ctx.push_let(FVarId(12), y_name, t_const, fx).unwrap();

            // 1. infer_expr + check_expr
            let inferred_fx = tx.infer_expr(&ctx, fx, &[]).unwrap();
            assert!(tx.is_def_eq(&ctx, inferred_fx, t_const, &[]).unwrap());
            let inferred_lam = tx.infer_expr(&ctx, lam_f, &[]).unwrap();
            assert!(tx.is_def_eq(&ctx, inferred_lam, t_to_t, &[]).unwrap());
            tx.check_expr(&ctx, fv_y, t_const, &[]).unwrap();
            assert_eq!(
                tx.check_expr(&ctx, fv_x, prop, &[]).unwrap_err().code,
                "TYPE_MISMATCH"
            );

            // 2. whnf unfolds let-binding `y := f x` and reduces beta-redex `(fun z => f z) x`
            let whnf_y = tx.whnf(&ctx, fv_y, &[]).unwrap();
            assert!(tx.is_def_eq(&ctx, whnf_y, fx, &[]).unwrap());
            assert_eq!(pretty_print_expr(tx.arena(), whnf_y, 8), "_f11 _f10");
            let whnf_beta = tx.whnf(&ctx, beta_redex, &[]).unwrap();
            assert_eq!(pretty_print_expr(tx.arena(), whnf_beta, 8), "_f11 _f10");

            // 3. is_def_eq distinguishes distinct `Type` terms and respects proof irrelevance in `Prop`
            assert!(tx.is_def_eq(&ctx, fv_y, fx, &[]).unwrap());
            assert!(tx.is_def_eq(&ctx, beta_redex, fv_y, &[]).unwrap());
            assert!(!tx.is_def_eq(&ctx, fv_x, fx, &[]).unwrap());
            assert!(tx.is_def_eq(&ctx, fv_hp1, fv_hp2, &[]).unwrap());

            // 4. Unbound FVar strictly fails with LOOSE_FVAR
            assert_eq!(
                tx.infer_expr(&ctx, fv_unbound, &[]).unwrap_err().code,
                "LOOSE_FVAR"
            );
            assert_eq!(
                tx.whnf(&ctx, fv_unbound, &[]).unwrap_err().code,
                "LOOSE_FVAR"
            );

            // 5. LocalCtx rollback removes `y`, turning `fv_y` into LOOSE_FVAR
            ctx.rollback(ckpt);
            assert_eq!(ctx.len(), 4);
            assert_eq!(
                tx.infer_expr(&ctx, fv_y, &[]).unwrap_err().code,
                "LOOSE_FVAR"
            );

            // 6. Universe-polymorphic infer_expr (`Sort u : Sort (u + 1)`)
            let u_lv = tx.arena_mut().intern_level(LevelNode::Param(u_name));
            let sort_u = tx.arena_mut().intern_sort(u_lv);
            let sort_u_ty = tx.infer_expr(&ctx, sort_u, &[u_name]).unwrap();
            assert_eq!(pretty_print_expr(tx.arena(), sort_u_ty, 8), "Type u");
            assert_eq!(
                tx.infer_expr(&ctx, sort_u, &[]).unwrap_err().code,
                "UNDECLARED_LEVEL_PARAM"
            );
        }
        // Transaction dropped without commit -> arena restored to base state.
        assert_eq!(arena.decls.len(), 2);
    }

    #[test]
    fn v2_tx_add_decl_add_inductive_block_and_raii_rollback() {
        use crate::types::{
            BinderInfo, ConstructorInfo, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
            RecursorInfo, RecursorRule, ReducibilityHints,
        };

        let mut arena = GlobalArena::new();
        let (session, _) = V2Session::from_arena(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let mut session = session.expect("empty session valid");

        // Helper to build a valid `MyBool` inductive block inside any transaction.
        let build_my_bool = |tx: &mut V2Transaction<'_>| {
            let l1 = tx.arena_mut().intern_level(LevelNode::Succ(LevelId::ZERO));
            let type0 = tx.arena_mut().intern_sort(l1);
            let u_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "u");
            let u_lv = tx.arena_mut().intern_level(LevelNode::Param(u_name));
            let sort_u = tx.arena_mut().intern_sort(u_lv);

            let mb = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "MyBool");
            let mb_f = tx.arena_mut().intern_name_str(mb, "false");
            let mb_t = tx.arena_mut().intern_name_str(mb, "true");
            let mb_rec = tx.arena_mut().intern_name_str(mb, "rec");
            let m_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "motive");
            let mf_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "h_false");
            let mt_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "h_true");
            let t_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "t");

            let mb_c = tx.arena_mut().intern_const(mb, &[]);
            let mb_fc = tx.arena_mut().intern_const(mb_f, &[]);
            let mb_tc = tx.arena_mut().intern_const(mb_t, &[]);
            let b0 = tx.arena_mut().intern_bvar(0);
            let b1 = tx.arena_mut().intern_bvar(1);
            let b3 = tx.arena_mut().intern_bvar(3);

            let motive_ty = tx
                .arena_mut()
                .intern_forall(t_name, mb_c, sort_u, BinderInfo::Default);
            // Recursor type: `∀ (motive : MyBool → Sort u) (h_false : motive MyBool.false)
            //   (h_true : motive MyBool.true) (t : MyBool), motive t`
            let m_t = tx.arena_mut().intern_app(b3, b0);
            let pi_t = tx
                .arena_mut()
                .intern_forall(t_name, mb_c, m_t, BinderInfo::Default);
            let m_true = tx.arena_mut().intern_app(b1, mb_tc);
            let pi_ht = tx
                .arena_mut()
                .intern_forall(mt_name, m_true, pi_t, BinderInfo::Default);
            let m_false = tx.arena_mut().intern_app(b0, mb_fc);
            let pi_hf = tx
                .arena_mut()
                .intern_forall(mf_name, m_false, pi_ht, BinderInfo::Default);
            let rec_ty =
                tx.arena_mut()
                    .intern_forall(m_name, motive_ty, pi_hf, BinderInfo::Implicit);

            // Rule rhs for `false`: `fun motive h_false h_true => h_false` (b1)
            let rhs_f2 = tx
                .arena_mut()
                .intern_lam(mt_name, m_true, b1, BinderInfo::Default);
            let rhs_f1 = tx
                .arena_mut()
                .intern_lam(mf_name, m_false, rhs_f2, BinderInfo::Default);
            let rhs_f = tx
                .arena_mut()
                .intern_lam(m_name, motive_ty, rhs_f1, BinderInfo::Implicit);

            // Rule rhs for `true`: `fun motive h_false h_true => h_true` (b0)
            let rhs_t2 = tx
                .arena_mut()
                .intern_lam(mt_name, m_true, b0, BinderInfo::Default);
            let rhs_t1 = tx
                .arena_mut()
                .intern_lam(mf_name, m_false, rhs_t2, BinderInfo::Default);
            let rhs_t = tx
                .arena_mut()
                .intern_lam(m_name, motive_ty, rhs_t1, BinderInfo::Implicit);

            let ind = InductiveInfo {
                name: mb,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([mb]),
                ctors: Box::new([mb_f, mb_t]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            };
            let c_false = ConstructorInfo {
                name: mb_f,
                level_params: Box::new([]),
                ty: mb_c,
                indep_ind: mb,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            };
            let c_true = ConstructorInfo {
                name: mb_t,
                level_params: Box::new([]),
                ty: mb_c,
                indep_ind: mb,
                cidx: 1,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            };
            let rec = RecursorInfo {
                name: mb_rec,
                level_params: Box::new([u_name]),
                ty: rec_ty,
                all: Box::new([mb]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: mb_f,
                        nfields: 0,
                        rhs: rhs_f,
                    },
                    RecursorRule {
                        ctor: mb_t,
                        nfields: 0,
                        rhs: rhs_t,
                    },
                ]),
                k: false,
                is_unsafe: false,
            };
            (
                mb,
                mb_f,
                mb_t,
                mb_rec,
                vec![ind],
                vec![c_false, c_true],
                vec![rec],
            )
        };

        // 1. Add inductive block + valid decl + failed decl inside a rolled-back transaction.
        {
            let mut tx = session.begin_tx(&mut arena);
            let (mb, mb_f, mb_t, mb_rec, inds, ctors, recs) = build_my_bool(&mut tx);
            let span = tx.add_inductive_block(inds, ctors, recs).unwrap();
            assert_eq!((span.types_start, span.recs_end), (0, 4));

            // Add valid definition `my_id : MyBool → MyBool := fun b => b`.
            let mb_c = tx.arena_mut().intern_const(mb, &[]);
            let b_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "b");
            let mb_to_mb = tx
                .arena_mut()
                .intern_forall(b_name, mb_c, mb_c, BinderInfo::Default);
            let b0 = tx.arena_mut().intern_bvar(0);
            let id_body = tx
                .arena_mut()
                .intern_lam(b_name, mb_c, b0, BinderInfo::Default);
            let id_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "my_id");
            tx.add_decl(Decl::Definition {
                name: id_name,
                level_params: Box::new([]),
                ty: mb_to_mb,
                val: id_body,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([id_name]),
            })
            .unwrap();

            // Failed `add_decl` rolls back cleanly without poisoning the transaction!
            let bad_name = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "bad_def");
            let prop = tx.arena_mut().intern_sort(LevelId::ZERO);
            let err = tx
                .add_decl(Decl::Definition {
                    name: bad_name,
                    level_params: Box::new([]),
                    ty: mb_c,
                    val: prop, // invalid!
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([bad_name]),
                })
                .unwrap_err();
            assert_eq!(err.code, "TYPE_MISMATCH");

            // Transaction is still healthy: verify `MyBool.rec` iota-reduces `MyBool.true` to `MyBool.false`!
            let l1 = tx.arena_mut().intern_level(LevelNode::Succ(LevelId::ZERO));
            let rec_c = tx.arena_mut().intern_const(mb_rec, &[l1]);
            let motive = tx
                .arena_mut()
                .intern_lam(b_name, mb_c, mb_c, BinderInfo::Default);
            let mb_fc = tx.arena_mut().intern_const(mb_f, &[]);
            let mb_tc = tx.arena_mut().intern_const(mb_t, &[]);
            let e1 = tx.arena_mut().intern_app(rec_c, motive);
            let e2 = tx.arena_mut().intern_app(e1, mb_tc); // h_false = true
            let e3 = tx.arena_mut().intern_app(e2, mb_fc); // h_true = false
            let not_true = tx.arena_mut().intern_app(e3, mb_tc);
            let ctx = LocalCtx::new();
            let reduced = tx.whnf(&ctx, not_true, &[]).unwrap();
            assert!(tx.is_def_eq(&ctx, reduced, mb_fc, &[]).unwrap());
            // Drop `tx` without calling `commit()` -> full RAII rollback!
        }

        // Verify zero state leaked into `arena` or `session`.
        assert_eq!(arena.decls.len(), 0);
        assert_eq!(session.verified_decl_len(), 0);

        // 2. Commit a transaction and verify persistence!
        {
            let mut tx = session.begin_tx(&mut arena);
            let (_, _, _, _, inds, ctors, recs) = build_my_bool(&mut tx);
            tx.add_inductive_block(inds, ctors, recs).unwrap();
            tx.commit();
        }
        assert_eq!(arena.decls.len(), 4);
        assert_eq!(session.verified_decl_len(), 4);
    }

    #[test]
    fn issue321_v2_tx_rollback_naturals_rejected_delta_commit_and_unique_limit() {
        use crate::types::{DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

        let mut arena = GlobalArena::new();
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let prop = arena.intern_sort(LevelId::ZERO);
        let a_n = arena.intern_name_str(NameId::ANONYMOUS, "BaseA");
        arena.push_decl(Decl::Axiom {
            name: a_n,
            level_params: Box::new([]),
            ty: type0,
            is_unsafe: false,
        });
        let (session_res, _) = V2Session::from_arena(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let mut session = session_res.expect("base session valid");

        // 1. Failed `add_decl` rolls back cleanly and `try_commit` rejects unverified decls.
        {
            let mut tx = session.begin_tx(&mut arena);
            let bad_n = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "BadDef");
            let err = tx
                .add_decl(Decl::Definition {
                    name: bad_n,
                    level_params: Box::new([]),
                    ty: type0,
                    val: type0, // ill-typed: Type 0 : Type 1 != Type 0
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([bad_n]),
                })
                .unwrap_err();
            assert_eq!(err.code, "TYPE_MISMATCH");
            let unverified_n = tx
                .arena_mut()
                .intern_name_str(NameId::ANONYMOUS, "Unverified");
            tx.arena_mut().push_decl(Decl::Axiom {
                name: unverified_n,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
            let err = tx.try_commit().unwrap_err();
            assert_eq!(err.code, "UNVERIFIED_TX_DECLS");
        }
        assert_eq!(arena.decls.len(), 1);
        assert_eq!(session.verified_decl_len(), 1);

        // 2. Rejected `verify_delta_with_policy` must immediately roll back `session` and block `commit()`.
        {
            let mut tx = session.begin_tx(&mut arena);
            let bad_delta = tx
                .arena_mut()
                .intern_name_str(NameId::ANONYMOUS, "BadDelta");
            tx.arena_mut().push_decl(Decl::Definition {
                name: bad_delta,
                level_params: Box::new([]),
                ty: prop,
                val: type0, // invalid!
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([bad_delta]),
            });
            let (out, _) = tx.verify_delta_with_policy(1, &[], &[], CheckPolicy::StrictArena);
            assert!(matches!(out, KernelOutcome::Rejected(_)), "{out:?}");
            // Calling `commit()` after rejection MUST NOT commit the rejected decl!
            tx.commit();
        }
        assert_eq!(
            arena.decls.len(),
            1,
            "rejected delta must not survive commit()"
        );
        assert_eq!(session.verified_decl_len(), 1);
        assert!(session.pending_delta.is_none());

        // 3. `begin_tx` / `try_begin_tx` while `session.pending_delta.is_some()` must refuse cleanly
        //    without corrupting the pre-existing delta.
        let ok_n = arena.intern_name_str(NameId::ANONYMOUS, "PendingOk");
        let ckpt = arena.checkpoint();
        arena.push_decl(Decl::Axiom {
            name: ok_n,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        let (out, _) =
            session.check_delta_with_policy(&arena, 1, &[], &[], CheckPolicy::StrictArena);
        assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");
        assert!(session.pending_delta.is_some());
        assert_eq!(
            session.try_begin_tx(&mut arena).err().unwrap().code,
            "PENDING_DELTA"
        );
        {
            let mut tx = session.begin_tx(&mut arena);
            let err = tx
                .add_decl(Decl::Axiom {
                    name: a_n,
                    level_params: Box::new([]),
                    ty: prop,
                    is_unsafe: false,
                })
                .unwrap_err();
            assert_eq!(err.code, "PENDING_DELTA");
            tx.commit();
        }
        // Pre-existing pending delta is preserved untouched until explicit `rollback_delta()`.
        assert!(session.pending_delta.is_some());
        session.rollback_delta();
        arena.rollback(ckpt);
        assert_eq!(arena.decls.len(), 1);
        assert_eq!(session.verified_decl_len(), 1);

        // 4. `try_local` rejects 31-bit tag-space exhaustion cleanly without wrapping into `ABS | 0`.
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&arena);
        let prim = Primitives::new(&view);
        let nats = SharedNaturals::default();
        let mut c = Check::new(&view, prim, &nats);
        let p_val = c.v(Val::Sort(0));
        c.h.unique = ABS - 1;
        let err = c.try_local(p_val).unwrap_err();
        assert!(matches!(err.into_outcome(), KernelOutcome::Declined(_)));

        // 5. Error paths in `evaluate` / `eval_app` must never leak `self.depth`.
        let bad_fvar = arena.intern_fvar(FVarId(777));
        let owned2 = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let view2 = owned2.view(&arena);
        let prim2 = Primitives::new(&view2);
        let mut c2 = Check::new(&view2, prim2, &nats);
        assert!(c2.eval(bad_fvar.0, 0).is_err());
        assert_eq!(c2.depth, 0, "eval error must not leak Check::depth");
    }

    #[test]
    fn issue344_internal_owned_rollback_pending_delta_guard_and_compute_cache() {
        use crate::types::{
            DefinitionSafety, ExprHot, ExprTag, LevelId, LevelNode, ReducibilityHints,
        };

        let make_base = || {
            let mut arena = GlobalArena::new();
            let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
            let prop = arena.intern_sort(LevelId::ZERO);
            let type0 = arena.intern_sort(l1);
            let n_base = arena.intern_name_str(NameId::ANONYMOUS, "BaseA");
            arena.push_decl(Decl::Axiom {
                name: n_base,
                level_params: Box::new([]),
                ty: type0,
                is_unsafe: false,
            });
            let mut session = V2Session::new(CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            });
            assert!(matches!(
                session.verify_wave_durable(&arena, 0),
                KernelOutcome::Accepted
            ));
            (arena, session, prop, type0)
        };

        // 1. Ill-typed wave in `verify_wave_durable` rolls back `owned` (including `by_name`).
        {
            let (mut arena, mut session, prop, type0) = make_base();
            let base_by_name_len = session.owned.by_name.len();
            let base_exprs_len = session.owned.exprs.len();
            let n_good = arena.intern_name_str(NameId::ANONYMOUS, "GoodBeforeBad");
            let n_bad = arena.intern_name_str(NameId::ANONYMOUS, "BadDef");
            arena.push_decl(Decl::Axiom {
                name: n_good,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
            arena.push_decl(Decl::Definition {
                name: n_bad,
                level_params: Box::new([]),
                ty: type0,
                val: type0,
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([n_bad]),
            });
            let out = session.verify_wave_durable(&arena, 1);
            assert!(matches!(out, KernelOutcome::Rejected(_)), "{out:?}");
            assert!(session.failed);
            assert_eq!(session.owned.decls.len(), 1);
            assert_eq!(session.owned.synced_decls, 1);
            assert_eq!(session.owned.by_name.len(), base_by_name_len);
            assert_eq!(session.owned.exprs.len(), base_exprs_len);
            assert_eq!(session.owned.synced_exprs, base_exprs_len);
            assert!(session.owned.first_decline.is_none());
            assert_eq!(session.stats.total_decls, 1);

            session.rollback_delta();
            assert!(session.failed);
            drop(session.begin_tx(&mut arena));
            assert!(session.failed);
        }

        // 2. Declined wave (`first_decline`) rolls back `owned` and clears `first_decline`.
        {
            let (mut arena, mut session, prop, _type0) = make_base();
            let base_by_name_len = session.owned.by_name.len();
            let n_before = arena.intern_name_str(NameId::ANONYMOUS, "BeforeDecline");
            let n_lean = arena.intern_name_str(NameId::ANONYMOUS, "Lean");
            let n_trust = arena.intern_name_str(n_lean, "trustCompiler");
            arena.push_decl(Decl::Axiom {
                name: n_before,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
            arena.push_decl(Decl::Axiom {
                name: n_trust,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
            let out = session.verify_wave_durable(&arena, 1);
            assert!(matches!(out, KernelOutcome::Declined(_)), "{out:?}");
            assert!(session.failed);
            assert_eq!(session.owned.decls.len(), 1);
            assert_eq!(session.owned.synced_decls, 1);
            assert_eq!(session.owned.by_name.len(), base_by_name_len);
            assert!(session.owned.first_decline.is_none());
            assert_eq!(session.stats.total_decls, 1);
        }

        // 3. `sync_exprs` failure mid-wave rolls back partially synced `exprs`.
        {
            let (mut arena, mut session, _prop, _type0) = make_base();
            let base_exprs_len = session.owned.exprs.len();
            let _valid = arena.intern_bvar(0);
            arena.expr_hot.push(ExprHot {
                tag: ExprTag::Sort,
                flags: 0,
                loose_bvar_range: 0,
                a: 999,
                b: 0,
                c: 0,
            });
            let out = session.verify_wave_durable(&arena, 1);
            assert!(matches!(out, KernelOutcome::Rejected(_)), "{out:?}");
            assert!(session.failed);
            assert_eq!(session.owned.exprs.len(), base_exprs_len);
            assert_eq!(session.owned.synced_exprs, base_exprs_len);
            assert_eq!(session.owned.decls.len(), 1);
        }

        // 4. `verify_wave*` refuses to interleave while `pending_delta` is active.
        {
            let (mut arena, mut session, prop, _type0) = make_base();
            let ckpt = arena.checkpoint();
            let n_d = arena.intern_name_str(NameId::ANONYMOUS, "PendingD");
            arena.push_decl(Decl::Axiom {
                name: n_d,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
            let (out, _) = session.check_delta(&arena, 1, &[], &[]);
            assert!(matches!(out, KernelOutcome::Accepted), "{out:?}");
            assert!(session.pending_delta.is_some());

            assert!(matches!(
                session.verify_wave_durable(&arena, 2),
                KernelOutcome::Rejected(ref e) if e.code == "PENDING_DELTA"
            ));
            assert!(matches!(
                session.verify_wave_theorems(&arena, 0, &[]),
                KernelOutcome::Rejected(ref e) if e.code == "PENDING_DELTA"
            ));
            assert!(matches!(
                session.verify_wave(&arena, 2, &[]),
                KernelOutcome::Rejected(ref e) if e.code == "PENDING_DELTA"
            ));
            assert!(!session.failed);
            assert!(session.pending_delta.is_some());

            session.rollback_delta();
            arena.rollback(ckpt);
            assert!(!session.failed);
            assert!(session.pending_delta.is_none());
            assert_eq!(session.owned.decls.len(), 1);
        }

        // 5. `rollback_delta()` with a pre-failed checkpoint never clears `failed`.
        {
            let (arena, mut session, _prop, _type0) = make_base();
            session.failed = true;
            let failed_ckpt = session.checkpoint(&arena);
            session.pending_delta = Some(Box::new(PendingDeltaUndo {
                ckpt: failed_ckpt,
                by_name_undo: Vec::new(),
                decl_upgrade_undo: Vec::new(),
            }));
            session.rollback_delta();
            assert!(session.failed);
            assert!(session.pending_delta.is_none());
        }

        // 6. `TxQueryCache` invalidation, `set_transparency`, and `add_decl` clear `compute`.
        {
            let mut cache = TxQueryCache {
                compute: Some(ComputeScratch::default()),
                ..TxQueryCache::default()
            };
            cache.invalidate_heap_and_ctx();
            assert!(cache.compute.is_none());
            cache.compute = Some(ComputeScratch::default());
            cache.invalidate();
            assert!(cache.compute.is_none());

            let (mut arena, mut session, prop, _type0) = make_base();
            let mut tx = session.try_begin_tx(&mut arena).unwrap();
            tx.query_cache.compute = Some(ComputeScratch::default());
            tx.set_transparency(TransparencyMode::Reducible);
            assert!(tx.query_cache.compute.is_none());

            tx.query_cache.compute = Some(ComputeScratch::default());
            let n_ok = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "OkAx");
            tx.add_decl(Decl::Axiom {
                name: n_ok,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            })
            .unwrap();
            assert!(tx.query_cache.compute.is_none());

            // Failed `add_decl` updates `expected_arena_epoch` so subsequent commit succeeds.
            let n_bad = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "BadAx");
            assert!(tx
                .add_decl(Decl::Definition {
                    name: n_bad,
                    level_params: Box::new([]),
                    ty: prop,
                    val: prop,
                    hints: ReducibilityHints::Opaque,
                    safety: DefinitionSafety::Safe,
                    all: Box::new([n_bad]),
                })
                .is_err());
            tx.try_commit().unwrap();
            assert_eq!(session.verified_decl_len(), 2);
        }
    }
}

#[cfg(test)]
mod eval_workspace_tests {
    use super::*;
    use crate::arena::intern::ExprInput;

    #[test]
    fn compact_capture_trims_all_low_masks_and_preserves_shared_suffixes() {
        let mut arena = GlobalArena::new();
        let mut bodies = vec![arena.intern_expr(ExprInput::BVar(0))];
        for i in 1..source::HIGH_USE.trailing_zeros() {
            let arg_id = arena.intern_expr(ExprInput::BVar(i));
            for j in 0..bodies.len() {
                let fn_id = bodies[j];
                bodies.push(arena.intern_expr(ExprInput::App { fn_id, arg_id }));
            }
        }
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&arena);
        let ns = SharedNaturals::default();
        let mut c = Check::new(&p, Primitives::new(&p), &ns);
        let mut rows = vec![0];
        for i in 0..15 {
            let x = if i % 4 == 0 { 1 } else { c.v(Val::Small(i)) };
            rows.push(c.push(*rows.last().unwrap(), x));
        }
        for (mask, body) in bodies.into_iter().enumerate() {
            let len = (usize::BITS - mask.leading_zeros()) as usize;
            for env in [rows[len], rows[15]] {
                let mut expected = 0;
                for n in (0..len).rev() {
                    let v = c.slot(env, n as u32).unwrap();
                    expected = c.push(expected, if mask & (1 << n) == 0 { 1 } else { v });
                }
                assert_eq!(c.capture(body.0, env).unwrap(), Scope(body.0, expected));
            }
            if len > 1 {
                assert!(c.capture(body.0, rows[len - 1]).is_err());
            }
        }
    }

    #[test]
    fn ancestor_and_single_slot_keys_respect_free_variables() {
        let mut arena = GlobalArena::new();
        let b = arena.intern_expr(ExprInput::BVar(3));
        let single = arena.intern_expr(ExprInput::App {
            fn_id: b,
            arg_id: b,
        });
        let hi = arena.intern_expr(ExprInput::BVar(17));
        let high = arena.intern_expr(ExprInput::App {
            fn_id: hi,
            arg_id: hi,
        });
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&arena);
        let ns = SharedNaturals::default();
        let mut c = Check::new(&p, Primitives::new(&p), &ns);
        let mut rows = vec![0];
        for i in 0..64 {
            let x = c.v(Val::Small(i));
            rows.push(c.push(*rows.last().unwrap(), x));
        }
        for (i, &env) in rows.iter().enumerate() {
            for n in 0..=i + 3 {
                assert_eq!(c.outer(env, n as u32), rows[i.saturating_sub(n)]);
            }
        }
        let mut a = rows[32];
        let mut b = rows[64];
        for _ in 0..16 {
            a = c.push(a, 1);
            b = c.push(b, 1);
        }
        let v = c.eval(single.0, a).unwrap();
        let key = c.eval_cache_key(single.0, b);
        assert_eq!(c.h.eval.get(single.0, key), v);
        assert_eq!(c.eval(single.0, b).unwrap(), v);
        assert!(c.eval(single.0, 0).is_err());
        assert_ne!(c.eval(high.0, a).unwrap(), c.eval(high.0, b).unwrap());
    }

    #[test]
    fn deep_calls_restore_outer_arguments_and_discard_partial_results() {
        let mut arena = GlobalArena::new();
        let f = arena.intern_expr(ExprInput::BVar(2));
        let x = arena.intern_expr(ExprInput::BVar(1));
        let y = arena.intern_expr(ExprInput::BVar(0));
        let mut body = x;
        for _ in 0..180 {
            let a = arena.intern_expr(ExprInput::App {
                fn_id: f,
                arg_id: y,
            });
            let b = arena.intern_expr(ExprInput::App {
                fn_id: a,
                arg_id: body,
            });
            body = arena.intern_expr(ExprInput::App {
                fn_id: b,
                arg_id: x,
            });
        }
        let owned = OwnedProgram::from_arena(&arena, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&arena);
        let ns = SharedNaturals::default();
        let mut c = Check::new(&p, Primitives::new(&p), &ns);
        let f = c.v(Val::Small(1));
        let x = c.v(Val::Small(2));
        let y = c.v(Val::Small(3));
        let e = c.push(0, f);
        let e = c.push(e, x);
        let e = c.push(e, y);
        c.budget = 100;
        assert!(matches!(
            c.eval_iter(body.0, e),
            Err(V2Error::BudgetExhausted)
        ));
        c.budget = u64::MAX;
        let mut v = c.eval_iter(body.0, e).unwrap();
        for _ in 0..180 {
            assert_eq!(c.head(v), f);
            let args = c.slice(v);
            assert_eq!((args.len(), args[0], args[2]), (3, y, x));
            v = args[1];
        }
        assert_eq!(v, x);
    }

    #[test]
    fn ind205_validate_tx_expr_saturated_u16_max_exact_fallback() {
        use crate::types::{BinderInfo, LevelId};

        // 1. Real 65,536-nested closed lambda saturating `loose_bvar_range` to `u16::MAX`
        //    must be accepted by `validate_tx_expr` via `expr_has_loose_bvar_exact`.
        let mut a = GlobalArena::new_uninterned();
        let prop = a.push_uninterned_sort(LevelId::ZERO);
        let mut closed = a.push_uninterned_bvar(65_535);
        for _ in 0..65_536 {
            closed = a.push_uninterned_lam(NameId::ANONYMOUS, prop, closed, BinderInfo::Default);
        }
        assert_eq!(a.loose_bvar_range(closed), u16::MAX);
        validate_tx_expr(&a, closed).expect(
            "closed 65,536-binder lambda with saturated u16::MAX must pass validate_tx_expr",
        );

        // 2. Real 65,536-nested OPEN lambda (`BVar(65_536)` escapes by 1) with saturated
        //    `loose_bvar_range == u16::MAX` must still be rejected with `LOOSE_BVAR`.
        let mut open = a.push_uninterned_bvar(65_536);
        for _ in 0..65_536 {
            open = a.push_uninterned_lam(NameId::ANONYMOUS, prop, open, BinderInfo::Default);
        }
        assert_eq!(a.loose_bvar_range(open), u16::MAX);
        let err = validate_tx_expr(&a, open)
            .expect_err("open 65,536-binder lambda must be rejected with LOOSE_BVAR");
        assert!(
            matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "LOOSE_BVAR"),
            "expected LOOSE_BVAR for escaping BVar(65_536)"
        );

        // 3. End-to-end through `V2Transaction::infer_expr`: a closed term whose `loose_bvar_range`
        //    saturated to `u16::MAX` still typechecks cleanly.
        let mut a2 = GlobalArena::new();
        let prop2 = a2.intern_sort(LevelId::ZERO);
        let mut session = V2Session::new(CheckConfig::default());
        assert!(matches!(
            session.verify_wave_durable(&a2, 0),
            KernelOutcome::Accepted
        ));
        let mut tx = session.try_begin_tx(&mut a2).unwrap();
        let lam_closed =
            tx.arena_mut()
                .intern_lam(NameId::ANONYMOUS, prop2, prop2, BinderInfo::Default);
        tx.arena_mut().expr_hot[lam_closed.0 as usize].loose_bvar_range = u16::MAX;
        let ctx = LocalCtx::new();
        assert!(tx.infer_expr(&ctx, lam_closed, &[]).is_ok());
    }

    #[test]
    fn captures_free_cleared_on_program_invalidation() {
        // Program 1: `e` is `App(Sort(0), BVar(20))` (HIGH_USE, free bit 20).
        let mut a1 = GlobalArena::new();
        let prop1 = a1.intern_expr(ExprInput::Sort(crate::types::LevelId::ZERO));
        let b20 = a1.intern_expr(ExprInput::BVar(20));
        let e1 = a1.intern_expr(ExprInput::App {
            fn_id: prop1,
            arg_id: b20,
        });
        let owned1 = OwnedProgram::from_arena(&a1, CheckPolicy::StrictArena, 1).unwrap();
        let p1 = owned1.view(&a1);
        let ns = SharedNaturals::default();
        let mut c1 = Check::new(&p1, Primitives::new(&p1), &ns);
        let mut env1 = 0;
        for i in 0..25u64 {
            let v = c1.v(Val::Small(100 + i));
            env1 = c1.push(env1, v);
        }
        let s1 = c1.capture(e1.0, env1).unwrap();
        assert_ne!(s1.1, 0);

        // Reuse the same `Heap` on Program 2 where the SAME `ExprId` (`e1.0`) holds a
        // DIFFERENT `HIGH_USE` expression (`App(Sort(0), BVar(22))`).
        let mut heap = c1.h;
        heap.clear_for_new_program();
        let mut a2 = GlobalArena::new();
        let prop2 = a2.intern_expr(ExprInput::Sort(crate::types::LevelId::ZERO));
        let b22 = a2.intern_expr(ExprInput::BVar(22));
        let e2 = a2.intern_expr(ExprInput::App {
            fn_id: prop2,
            arg_id: b22,
        });
        assert_eq!(e1.0, e2.0);
        let owned2 = OwnedProgram::from_arena(&a2, CheckPolicy::StrictArena, 1).unwrap();
        let p2 = owned2.view(&a2);
        let mut c2 = Check::with_heap(&p2, Primitives::new(&p2), &ns, heap, None);
        let mut env2 = 0;
        for i in 0..25u64 {
            let v = c2.v(Val::Small(200 + i));
            env2 = c2.push(env2, v);
        }
        // Only slot 21 (22 - 1) must be kept; slot 19 (20 - 1) must be padded to 1.
        let s2 = c2.capture(e2.0, env2).unwrap();
        assert_eq!(c2.slot(s2.1, 19).unwrap(), 1);
        assert_eq!(c2.slot(s2.1, 21).unwrap(), c2.slot(env2, 21).unwrap());
    }

    #[test]
    fn heap_lazy_captures_maybe_clear_env_bound_and_spike_shrink() {
        // 1. Fresh Heap must not eagerly allocate capture or equality caches.
        let mut h = Heap::new();
        assert_eq!(h.captures.free.capacity(), 0);
        assert_eq!(h.equal.capacity_slots(), 0);

        // 2. `Heap::maybe_clear()` must bound cross-declaration `env` growth even when
        //    `val.len() <= 350_000`, AND must NOT spuriously clear warm heaps on repeated
        //    fixed-size `ValueCache::put()` writes alone.
        for i in 0..800_000u32 {
            h.eval.put(i & 0xff, 1, 2);
        }
        h.maybe_clear();
        assert_eq!(
            h.eval.get(0, 1),
            2,
            "Heap::maybe_clear must not wipe warm fixed-size ValueCache on cumulative writes"
        );
        let dummy = Binding {
            slot: 1,
            sub: 0,
            jump: [0; 9],
            pad: 0,
            top: 0,
        };
        let env_trigger = h.env_limit + 1;
        h.env.resize(env_trigger, dummy);
        assert!(h.val.len() <= h.val_limit);
        h.maybe_clear();
        assert!(
            h.env.len() <= 4,
            "Heap::maybe_clear must reset env when env.len() > env_limit (got {})",
            h.env.len()
        );
        // Oversized `env` spike (> table_cap) must shrink in `Heap::clear()`.
        h.env.reserve(h.table_cap + 200_000);
        h.clear();
        assert!(
            h.env.capacity() <= 262_144,
            "Heap::clear must shrink env spike capacity (got {})",
            h.env.capacity()
        );

        // 3. `Heap::clear()` must shrink peak capacities across `val`, `memo`, `uf_parent`,
        //    `roots`, `big`, `replaced`, and `checked_binders` on spikes above `table_cap`,
        //    and clear `equal`.
        h.val.reserve(h.table_cap + 200_000);
        h.memo.reserve(h.table_cap + 200_000);
        h.uf_parent.reserve(h.table_cap + 200_000);
        h.roots.reserve(4_096);
        h.big.reserve(4_096);
        h.replaced.reserve(65_536);
        h.equal.put(1, 2, true);
        h.checked_binders.reserve(MAX_CHECKED_BINDERS + 8_192);
        h.clear();
        assert!(h.val.capacity() <= 262_144);
        assert!(h.memo.capacity() <= 262_144);
        assert!(h.uf_parent.capacity() <= 262_144);
        assert!(h.roots.capacity() <= 256);
        assert!(h.big.capacity() <= 256);
        assert_eq!(h.replaced.capacity(), 0);
        assert_eq!(h.equal.get(1, 2), None);
        assert_eq!(h.checked_binders.capacity(), 0);
    }

    #[test]
    fn uf_parent_transitivity_congruence_transparency_isolation_and_clear() {
        use crate::types::{DefinitionSafety, LevelId, ReducibilityHints};

        let mut a = GlobalArena::new();
        let l1 = a.intern_level(crate::types::LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let t_n = a.intern_name_str(NameId::ANONYMOUS, "T");
        let x_n = a.intern_name_str(NameId::ANONYMOUS, "x");
        let f_n = a.intern_name_str(NameId::ANONYMOUS, "f");
        let d1_n = a.intern_name_str(NameId::ANONYMOUS, "d1");
        let d2_n = a.intern_name_str(NameId::ANONYMOUS, "d2");
        let t_c = a.intern_const(t_n, &[]);
        let x_c = a.intern_const(x_n, &[]);
        let f_c = a.intern_const(f_n, &[]);
        let d1_c = a.intern_const(d1_n, &[]);
        let d2_c = a.intern_const(d2_n, &[]);
        let f_ty = a.intern_expr(ExprInput::ForallE {
            binder_name: x_n,
            domain_ty: t_c,
            body: t_c,
            binder_info: crate::types::BinderInfo::Default,
        });
        a.push_decl(Decl::Axiom {
            name: t_n,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: x_n,
            level_params: Box::default(),
            ty: t_c,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: f_n,
            level_params: Box::default(),
            ty: f_ty,
            is_unsafe: false,
        });
        // Opaque-hint defs: equal under `TransparencyMode::All`, NOT under `TransparencyMode::Reducible`!
        a.push_decl(Decl::Definition {
            name: d1_n,
            level_params: Box::default(),
            ty: t_c,
            val: x_c,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d1_n]),
        });
        a.push_decl(Decl::Definition {
            name: d2_n,
            level_params: Box::default(),
            ty: t_c,
            val: d1_c,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([d2_n]),
        });
        let f_d2 = a.intern_app(f_c, d2_c);
        let f_x = a.intern_app(f_c, x_c);
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&a);
        let ns = SharedNaturals::default();
        let mut c = Check::new(&p, Primitives::new(&p), &ns);
        c.limit = owned.decls.len() as u32;

        let vx = c.eval(x_c.0, 0).unwrap();
        let vd1 = c.eval(d1_c.0, 0).unwrap();
        let vd2 = c.eval(d2_c.0, 0).unwrap();
        let v_fd2 = c.eval(f_d2.0, 0).unwrap();
        let v_fx = c.eval(f_x.0, 0).unwrap();

        // 1. Prove `d1 ≡ x` and `d2 ≡ d1` under `All`.
        assert!(c.eq(vd1, vx).unwrap());
        assert!(c.eq(vd2, vd1).unwrap());
        #[cfg(not(feature = "force-iter"))]
        {
            // Pure reduction equalities merge in `uf_parent` without polluting `EqCache`.
            assert_eq!(c.h.uf_find(vd2), c.h.uf_find(vx));
            assert_eq!(c.h.equal.get(vd1, vx), None);
            // Zero-fuel `args_uf_congruent` immediately proves `f d2 ≡ f x` in a single `start()`
            // step with zero recursive argument comparisons or unfolding.
            let steps_before = c.steps;
            assert!(c.eq(v_fd2, v_fx).unwrap());
            assert_eq!(c.steps, steps_before + 1);
        }
        #[cfg(feature = "force-iter")]
        {
            // Under `force-iter`, `eq_iter` stays conservatively pairwise in `EqCache`, while
            // `whnf` still records pure WHNF reductions into `uf_parent`.
            assert_eq!(c.h.equal.get(vd1, vx), Some(true));
            assert_eq!(c.whnf(vd2).unwrap(), vx);
            assert_eq!(c.h.uf_find(vd2), c.h.uf_find(vx));
            assert!(c.eq(v_fd2, v_fx).unwrap());
            c.h.equal.clear();
        }

        // 2. Switching to `TransparencyMode::Reducible` MUST ignore `uf_parent` (soundness isolation!).
        c.transparency = TransparencyMode::Reducible;
        c.h.memo[vd1 as usize] = Memo::default();
        c.h.memo[vd2 as usize] = Memo::default();
        assert!(
            !c.eq(vd1, vx).unwrap(),
            "Reducible query must not inherit TransparencyMode::All uf_parent union"
        );
        assert!(
            !c.eq(v_fd2, v_fx).unwrap(),
            "Reducible query must not inherit TransparencyMode::All args_uf_congruent"
        );

        // 3. `Heap::clear()` resets `uf_parent` cleanly.
        c.h.clear();
        assert_eq!(c.h.uf_parent.len(), c.h.val.len());
        assert_eq!(c.h.uf_find(1), 1);
    }

    #[test]
    fn uf_parent_negative_cache_not_poisoned_by_struct_eta_asymmetry() {
        use crate::types::{BinderInfo, ConstructorInfo, InductiveInfo, LevelId};

        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let l1 = a.intern_level(crate::types::LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);

        let p_n = a.intern_name_str(NameId::ANONYMOUS, "P");
        let pf_n = a.intern_name_str(NameId::ANONYMOUS, "pf");
        let box_n = a.intern_name_str(NameId::ANONYMOUS, "PBox");
        let mk_n = a.intern_name_str(box_n, "mk");
        let x_n = a.intern_name_str(NameId::ANONYMOUS, "x");
        let y_n = a.intern_name_str(NameId::ANONYMOUS, "y");

        let p_c = a.intern_const(p_n, &[]);
        let pf_c = a.intern_const(pf_n, &[]);
        let box_c = a.intern_const(box_n, &[]);
        let mk_c = a.intern_const(mk_n, &[]);
        let x_c = a.intern_const(x_n, &[]);
        let y_c = a.intern_const(y_n, &[]);
        let mk_ty = a.intern_expr(ExprInput::ForallE {
            binder_name: pf_n,
            domain_ty: p_c,
            body: box_c,
            binder_info: BinderInfo::Default,
        });
        let c_expr = a.intern_app(mk_c, pf_c);

        a.push_decl(Decl::Axiom {
            name: p_n,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: pf_n,
            level_params: Box::default(),
            ty: p_c,
            is_unsafe: false,
        });
        a.push_inductive_block(
            vec![InductiveInfo {
                name: box_n,
                level_params: Box::default(),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([box_n]),
                ctors: Box::new([mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: mk_n,
                level_params: Box::default(),
                ty: mk_ty,
                indep_ind: box_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![],
        );
        a.push_decl(Decl::Axiom {
            name: x_n,
            level_params: Box::default(),
            ty: box_c,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: y_n,
            level_params: Box::default(),
            ty: box_c,
            is_unsafe: false,
        });
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&a);
        let ns = SharedNaturals::default();
        let mut c = Check::new(&p, Primitives::new(&p), &ns);
        c.limit = owned.decls.len() as u32;

        let vc = c.eval(c_expr.0, 0).unwrap();
        let vx = c.eval(x_c.0, 0).unwrap();
        let vy = c.eval(y_c.0, 0).unwrap();

        // 1. `PBox.mk pf ≡ x` succeeds via 1-field `struct_eta` + proof irrelevance — impure,
        //    so it records in pairwise `EqCache` and MUST NOT merge `{vc, vx}` into `uf_parent`.
        assert!(c.eq(vc, vx).unwrap());
        assert_ne!(c.h.uf_find(vc), c.h.uf_find(vx));
        assert_eq!(c.h.equal.get(vc, vx), Some(true));

        // 2. Comparing two stuck neutrals `(x, y)` fails `struct_eta` (neither side is a constructor)
        //    and caches `false` on raw `(vx, vy)` — MUST NOT poison `(vc, vy)`!
        assert!(!c.eq(vx, vy).unwrap());

        // 3. `PBox.mk pf ≡ y` must still succeed (regression for Mathlib `normalizationDiagram._proof_5`).
        assert!(
            c.eq(vc, vy).unwrap(),
            "negative EqCache entry on stuck neutrals must not poison constructor struct_eta pair"
        );
        assert_ne!(c.h.uf_find(vc), c.h.uf_find(vy));

        // 4. Because both `vc ≡ vx` and `vc ≡ vy` used non-confluent `struct_eta` + proof irrelevance,
        //    neither entered `uf_parent`, so `(vx, vy)` MUST remain `false` (no transitive UF pollution).
        assert!(!c.eq(vx, vy).unwrap());
    }

    #[test]
    fn uf_parent_k_reduce_memo_core_hit_and_iota_struct_eta_stay_impure() {
        use crate::types::{
            BinderInfo, ConstructorInfo, InductiveInfo, LevelId, LevelNode, RecursorInfo,
            RecursorRule,
        };
        let mut a = GlobalArena::new();
        let l0 = LevelId::ZERO;
        let l1 = a.intern_level(LevelNode::Succ(l0));
        let l2 = a.intern_level(LevelNode::Succ(l1));
        let u_name = a.intern_name_str(NameId::ANONYMOUS, "u");
        let lu = a.intern_level(LevelNode::Param(u_name));
        let prop = a.intern_sort(l0);
        let type0 = a.intern_sort(l1);
        let type1 = a.intern_sort(l2);
        let sort_u = a.intern_sort(lu);
        let bi = BinderInfo::Default;
        let anon = NameId::ANONYMOUS;
        let b0 = a.intern_bvar(0);
        let b1 = a.intern_bvar(1);
        let b2 = a.intern_bvar(2);

        // 1. K-reducible `True : Prop` (`True.intro : True`, `True.rec` with `k: true`).
        let true_n = a.intern_name_str(anon, "MyTrue");
        let true_intro_n = a.intern_name_str(true_n, "intro");
        let true_rec_n = a.intern_name_str(true_n, "rec");
        let true_c = a.intern_const(true_n, &[]);
        let true_intro_c = a.intern_const(true_intro_n, &[]);
        let true_rec_c = a.intern_const(true_rec_n, &[]);
        let true_mot_ty = a.intern_forall(anon, true_c, type0, bi);
        let true_rec_ty = {
            let m_app_intro = a.intern_app(b0, true_intro_c);
            let m_app_t = a.intern_app(b2, b0);
            let p_t = a.intern_forall(anon, true_c, m_app_t, bi);
            let p_min = a.intern_forall(anon, m_app_intro, p_t, bi);
            a.intern_forall(anon, true_mot_ty, p_min, bi)
        };
        let true_rec_rhs = {
            let inner = a.intern_lam(anon, type0, b0, bi);
            a.intern_lam(anon, true_mot_ty, inner, bi)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: true_n,
                level_params: Box::default(),
                ty: prop,
                num_params: 0,
                num_indices: 0,
                all: Box::new([true_n]),
                ctors: Box::new([true_intro_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: true_intro_n,
                level_params: Box::default(),
                ty: true_c,
                indep_ind: true_n,
                cidx: 0,
                num_params: 0,
                num_fields: 0,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: true_rec_n,
                level_params: Box::default(),
                ty: true_rec_ty,
                all: Box::new([true_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: true_intro_n,
                    nfields: 0,
                    rhs: true_rec_rhs,
                }]),
                k: true,
                is_unsafe: false,
            }],
        );
        let h_n = a.intern_name_str(anon, "hTrue");
        a.push_decl(Decl::Axiom {
            name: h_n,
            level_params: Box::default(),
            ty: true_c,
            is_unsafe: false,
        });
        let h_c = a.intern_const(h_n, &[]);

        // 2. Non-Prop single-ctor structure `Box : Type 0` (triggers fast `returns_type` eta shortcut).
        let box_n = a.intern_name_str(anon, "TBox");
        let box_mk_n = a.intern_name_str(box_n, "mk");
        let box_rec_n = a.intern_name_str(box_n, "rec");
        let box_c = a.intern_const(box_n, &[]);
        let box_rec_c = a.intern_const(box_rec_n, &[]);
        let box_mk_ty = a.intern_forall(anon, prop, box_c, bi);
        let box_mot_ty = a.intern_forall(anon, box_c, type0, bi);
        let prop_to_type0 = a.intern_forall(anon, prop, type0, bi);
        let box_rec_ty = {
            let p_t = a.intern_forall(anon, box_c, type0, bi);
            let p_min = a.intern_forall(anon, prop_to_type0, p_t, bi);
            a.intern_forall(anon, box_mot_ty, p_min, bi)
        };
        let box_rec_rhs = {
            let app = a.intern_app(b1, b0);
            let lam_f = a.intern_lam(anon, prop, app, bi);
            let lam_m = a.intern_lam(anon, prop_to_type0, lam_f, bi);
            a.intern_lam(anon, box_mot_ty, lam_m, bi)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: box_n,
                level_params: Box::default(),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([box_n]),
                ctors: Box::new([box_mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: box_mk_n,
                level_params: Box::default(),
                ty: box_mk_ty,
                indep_ind: box_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: box_rec_n,
                level_params: Box::default(),
                ty: box_rec_ty,
                all: Box::new([box_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: box_mk_n,
                    nfields: 1,
                    rhs: box_rec_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let xb_n = a.intern_name_str(anon, "xBox");
        a.push_decl(Decl::Axiom {
            name: xb_n,
            level_params: Box::default(),
            ty: box_c,
            is_unsafe: false,
        });
        let xb_c = a.intern_const(xb_n, &[]);

        // 3. Polymorphic single-ctor structure `PolyBox.{u} : Sort u` (instantiated at `l1`,
        //    so `returns_type(fam.ty)` is false and `iota` takes the `!self.prop(ty)` fallback).
        let pbox_n = a.intern_name_str(anon, "PolyBox");
        let pbox_mk_n = a.intern_name_str(pbox_n, "mk");
        let pbox_rec_n = a.intern_name_str(pbox_n, "rec");
        let pbox_u = a.intern_const(pbox_n, &[lu]);
        let pbox_1 = a.intern_const(pbox_n, &[l1]);
        let pbox_rec_1 = a.intern_const(pbox_rec_n, &[l1]);
        let pbox_mk_ty = a.intern_forall(anon, prop, pbox_u, bi);
        let pbox_mot_ty = a.intern_forall(anon, pbox_u, type0, bi);
        let pbox_rec_ty = {
            let p_t = a.intern_forall(anon, pbox_u, type0, bi);
            let p_min = a.intern_forall(anon, prop_to_type0, p_t, bi);
            a.intern_forall(anon, pbox_mot_ty, p_min, bi)
        };
        let pbox_rec_rhs = {
            let app = a.intern_app(b1, b0);
            let lam_f = a.intern_lam(anon, prop, app, bi);
            let lam_m = a.intern_lam(anon, prop_to_type0, lam_f, bi);
            a.intern_lam(anon, pbox_mot_ty, lam_m, bi)
        };
        a.push_inductive_block(
            vec![InductiveInfo {
                name: pbox_n,
                level_params: Box::new([u_name]),
                ty: sort_u,
                num_params: 0,
                num_indices: 0,
                all: Box::new([pbox_n]),
                ctors: Box::new([pbox_mk_n]),
                num_nested: 0,
                is_rec: false,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![ConstructorInfo {
                name: pbox_mk_n,
                level_params: Box::new([u_name]),
                ty: pbox_mk_ty,
                indep_ind: pbox_n,
                cidx: 0,
                num_params: 0,
                num_fields: 1,
                is_unsafe: false,
            }],
            vec![RecursorInfo {
                name: pbox_rec_n,
                level_params: Box::new([u_name]),
                ty: pbox_rec_ty,
                all: Box::new([pbox_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 1,
                rules: Box::new([RecursorRule {
                    ctor: pbox_mk_n,
                    nfields: 1,
                    rhs: pbox_rec_rhs,
                }]),
                k: false,
                is_unsafe: false,
            }],
        );
        let xpb_n = a.intern_name_str(anon, "xPolyBox");
        a.push_decl(Decl::Axiom {
            name: xpb_n,
            level_params: Box::default(),
            ty: pbox_1,
            is_unsafe: false,
        });
        let xpb_c = a.intern_const(xpb_n, &[]);
        let f_prop_n = a.intern_name_str(anon, "fProp");
        a.push_decl(Decl::Axiom {
            name: f_prop_n,
            level_params: Box::default(),
            ty: prop_to_type0,
            is_unsafe: false,
        });
        let f_prop_c = a.intern_const(f_prop_n, &[]);

        let k_app = {
            let mot = a.intern_lam(anon, true_c, type1, bi);
            let r1 = a.intern_app(true_rec_c, mot);
            let r2 = a.intern_app(r1, prop);
            a.intern_app(r2, h_c)
        };
        let box_app = {
            let mot = a.intern_lam(anon, box_c, type0, bi);
            let r1 = a.intern_app(box_rec_c, mot);
            let r2 = a.intern_app(r1, f_prop_c);
            a.intern_app(r2, xb_c)
        };
        let pbox_app = {
            let mot = a.intern_lam(anon, pbox_1, type0, bi);
            let r1 = a.intern_app(pbox_rec_1, mot);
            let r2 = a.intern_app(r1, f_prop_c);
            a.intern_app(r2, xpb_c)
        };
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&a);
        let ns = SharedNaturals::default();
        let mut c = Check::new(&p, Primitives::new(&p), &ns);
        c.limit = owned.decls.len() as u32;

        // 1. K-reduction: call #1 warms `memo.core` while `memo.wh == 0`; call #2 hits `memo.core`
        //    from both `whnf()` and `eq()` — MUST stay impure and never merge into `uf_parent`.
        let vk = c.eval(k_app.0, 0).unwrap();
        let vprop = c.eval(prop.0, 0).unwrap();
        assert_eq!(c.core(vk).unwrap(), vprop);
        assert_eq!(c.h.memo[vk as usize].wh_raw(), 0);
        assert!(
            c.h.k_impure_core.contains(&vk),
            "K-reduced core() must record vk in k_impure_core"
        );
        assert_ne!(c.h.uf_find(vk), c.h.uf_find(vprop));
        assert_eq!(c.whnf(vk).unwrap(), vprop);
        assert_eq!(
            c.h.memo[vk as usize].wh_raw(),
            vprop | ABS,
            "whnf() hitting K-reduced core must tag Memo::wh with ABS"
        );
        assert_ne!(
            c.h.uf_find(vk),
            c.h.uf_find(vprop),
            "whnf() hitting K-reduced memo.core must not union into uf_parent"
        );
        assert!(c.eq(vk, vprop).unwrap());
        assert_ne!(
            c.h.uf_find(vk),
            c.h.uf_find(vprop),
            "eq() hitting K-reduced memo.core must not union into uf_parent"
        );

        // 2. Non-Prop `struct_eta` fast shortcut (`returns_type`): must stay impure across `core`/`whnf`/`eq`.
        let vbox = c.eval(box_app.0, 0).unwrap();
        let vbox_res = c.core(vbox).unwrap();
        assert_ne!(vbox_res, vbox);
        assert!(c.h.k_impure_core.contains(&vbox));
        assert_ne!(c.h.uf_find(vbox), c.h.uf_find(vbox_res));
        assert_eq!(c.whnf(vbox).unwrap(), vbox_res);
        assert_eq!(c.h.memo[vbox as usize].wh_raw(), vbox_res | ABS);
        assert_ne!(c.h.uf_find(vbox), c.h.uf_find(vbox_res));
        assert!(c.eq(vbox, vbox_res).unwrap());
        assert_ne!(c.h.uf_find(vbox), c.h.uf_find(vbox_res));

        // 3. Non-Prop `struct_eta` `!self.prop(ty)` fallback (`PolyBox.{1}`): must stay impure across `core`/`whnf`/`eq`.
        let vpbox = c.eval(pbox_app.0, 0).unwrap();
        let vpbox_res = c.core(vpbox).unwrap();
        assert_ne!(vpbox_res, vpbox);
        assert_ne!(c.h.uf_find(vpbox), c.h.uf_find(vpbox_res));
        assert_eq!(c.whnf(vpbox).unwrap(), vpbox_res);
        assert_ne!(c.h.uf_find(vpbox), c.h.uf_find(vpbox_res));
        assert!(c.eq(vpbox, vpbox_res).unwrap());
        assert_ne!(c.h.uf_find(vpbox), c.h.uf_find(vpbox_res));
    }

    #[test]
    fn iterative_free_mask_handles_deep_and_wide_bvars_without_recursion() {
        let mut a = GlobalArena::new();
        let prop = a.intern_expr(ExprInput::Sort(crate::types::LevelId::ZERO));
        // 1. Deep chain (> 192 layers) wrapping `BVar(20)` (HIGH_USE) must hit depth cap
        //    conservatively (`MASK_RETAIN_ENV` -> retains original `env`) without native recursion.
        let mut deep = a.intern_expr(ExprInput::BVar(20));
        for _ in 0..250 {
            deep = a.intern_expr(ExprInput::App {
                fn_id: prop,
                arg_id: deep,
            });
        }
        // 2. Wide `BVar(130)` (`>= 126`) must take `MASK_WIDE_BVAR` -> sparse fallback and
        //    keep exact slot 129 while padding slot 19.
        let b130 = a.intern_expr(ExprInput::BVar(130));
        let wide = a.intern_expr(ExprInput::App {
            fn_id: prop,
            arg_id: b130,
        });
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&a);
        let ns = SharedNaturals::default();
        let mut c = Check::new(&p, Primitives::new(&p), &ns);
        let mut env = 0;
        for i in 0..135u64 {
            let v = c.v(Val::Small(1000 + i));
            env = c.push(env, v);
        }
        let s_deep = c.capture(deep.0, env).unwrap();
        assert_eq!(
            s_deep.1, env,
            "depth > 192 HIGH_USE body must retain env conservatively"
        );
        let s_wide = c.capture(wide.0, env).unwrap();
        assert_eq!(c.slot(s_wide.1, 19).unwrap(), 1);
        assert_eq!(c.slot(s_wide.1, 129).unwrap(), c.slot(env, 129).unwrap());
    }

    #[test]
    fn start_eval_app_and_evaluate_enforce_heap_capacity() {
        let mut a = GlobalArena::new();
        let prop = a.intern_expr(ExprInput::Sort(crate::types::LevelId::ZERO));
        let app = a.intern_expr(ExprInput::App {
            fn_id: prop,
            arg_id: prop,
        });
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let p = owned.view(&a);
        let ns = SharedNaturals::default();
        let mut c = Check::new(&p, Primitives::new(&p), &ns);
        // Push values beyond our test override cap.
        for i in 0..8u64 {
            let _ = c.v(Val::Small(i));
        }
        c.heap_cap_override = Some(4);

        // 1. `start()` must enforce heap capacity when `(steps & 0x3fff) == 0`.
        c.steps = 0x3fff;
        let err = c.start().expect_err("start() must decline on heap cap");
        assert!(
            matches!(err.into_outcome(), KernelOutcome::Declined(ref msg) if msg.contains("heap capacity"))
        );

        // 2. Native `eval_app()` (depth = 0 < NATIVE_DEPTH_LIMIT) must enforce heap capacity.
        c.depth = 0;
        c.steps = 0x3fff;
        let err = c
            .eval_app(app.0, 0, 0, p.expr(app.0))
            .expect_err("eval_app() must decline on heap cap");
        assert!(
            matches!(err.into_outcome(), KernelOutcome::Declined(ref msg) if msg.contains("heap capacity"))
        );

        // 3. Native `evaluate()` (depth = 0 < NATIVE_DEPTH_LIMIT) must enforce heap capacity.
        c.depth = 0;
        c.steps = 0x3fff;
        let err = c
            .evaluate(prop.0, 0, 0, p.expr(prop.0))
            .expect_err("evaluate() must decline on heap cap");
        assert!(
            matches!(err.into_outcome(), KernelOutcome::Declined(ref msg) if msg.contains("heap capacity"))
        );
    }

    #[test]
    fn hybrid_free_mask_deep_tree_safe_on_1mib_stack() {
        let handle = std::thread::Builder::new()
            .name("free-mask-1mib".to_string())
            .stack_size(1024 * 1024)
            .spawn(|| {
                let mut a = GlobalArena::new();
                let prop = a.intern_expr(ExprInput::Sort(crate::types::LevelId::ZERO));
                let bv20 = a.intern_expr(ExprInput::BVar(20));

                // 1. Right-nested `App` chain with depth = 150 strictly inside
                //    `(FREE_NATIVE_DEPTH, FREE_DEPTH_LIMIT=192)` in EVERY profile (debug=24,
                //    wasm32=48, release=64), forcing a real `free_mask_rec -> free_mask_iter_inner`
                //    exact-mask handoff.
                let mut mid_app = bv20;
                for _ in 0..150 {
                    mid_app = a.intern_expr(ExprInput::App {
                        fn_id: prop,
                        arg_id: mid_app,
                    });
                }

                // 2. Left-leaning `App` spine combined with cross-boundary `Lam`/`ForallE` binders
                //    straddling `FREE_NATIVE_DEPTH` (depth = 150 < 192), verifying `spine_acc | tail`
                //    and `shift_under_binder` across the exact native->iterative handoff boundary.
                let mut mid_binder = a.intern_expr(ExprInput::BVar(23));
                for step in 0..150 {
                    if step == 63 || step == 64 || step == 23 || step == 24 {
                        mid_binder = if step % 2 == 0 {
                            a.intern_expr(ExprInput::Lam {
                                binder_name: NameId::ANONYMOUS,
                                domain_ty: prop,
                                body: mid_binder,
                                binder_info: crate::types::BinderInfo::Default,
                            })
                        } else {
                            a.intern_expr(ExprInput::ForallE {
                                binder_name: NameId::ANONYMOUS,
                                domain_ty: prop,
                                body: mid_binder,
                                binder_info: crate::types::BinderInfo::Default,
                            })
                        };
                    } else if step % 7 == 0 {
                        // Left-spine app node carrying an additional free var `BVar(17)` in arg
                        let bv17 = a.intern_expr(ExprInput::BVar(17));
                        mid_binder = a.intern_expr(ExprInput::App {
                            fn_id: mid_binder,
                            arg_id: bv17,
                        });
                    } else {
                        mid_binder = a.intern_expr(ExprInput::App {
                            fn_id: prop,
                            arg_id: mid_binder,
                        });
                    }
                }

                // 3. Very deep uncached chain (depth = 250 > 192) must hit depth cap conservatively
                //    on 1 MiB stack without relying on cached subtrees from `mid_app`.
                let mut deep = a.intern_expr(ExprInput::BVar(21));
                for _ in 0..250 {
                    deep = a.intern_expr(ExprInput::App {
                        fn_id: prop,
                        arg_id: deep,
                    });
                }

                let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
                let p = owned.view(&a);
                let ns = SharedNaturals::default();
                let mut c = Check::new(&p, Primitives::new(&p), &ns);
                let mut env = 0;
                for i in 0..25u64 {
                    let v = c.v(Val::Small(500 + i));
                    env = c.push(env, v);
                }

                // Exact bit-for-bit parity between hybrid `free_mask` and pure `free_mask_iter_inner`
                // across both handoff trees!
                let m_app_hyb = c.free_mask_for_test(mid_app.0);
                let m_app_iter = c.free_mask_iter_for_test(mid_app.0);
                assert_eq!(m_app_hyb, m_app_iter, "mid_app handoff mask mismatch");
                assert_eq!(m_app_hyb, 1u128 << 20);

                let m_bind_hyb = c.free_mask_for_test(mid_binder.0);
                let m_bind_iter = c.free_mask_iter_for_test(mid_binder.0);
                assert_eq!(
                    m_bind_hyb, m_bind_iter,
                    "mid_binder cross-boundary handoff mask mismatch"
                );
                assert_eq!(m_bind_hyb & (1u128 << 127), 0, "must compute exact mask");

                let s_mid = c.capture(mid_app.0, env).unwrap();
                assert_eq!(c.slot(s_mid.1, 18).unwrap(), 1);
                assert_eq!(c.slot(s_mid.1, 19).unwrap(), c.slot(env, 19).unwrap());
                let s_deep = c.capture(deep.0, env).unwrap();
                assert_eq!(s_deep.1, env);
            })
            .expect("spawn 1 MiB stack thread");
        handle.join().expect("1 MiB stack thread must not overflow");
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn contiguous_q2_tail_steal_makes_strict_progress_without_ping_pong_livelock() {
        use crate::types::LevelId;

        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        // Create 18 tiny axioms so Q2 partitions have 1-element tails across 4 workers and
        // repeatedly exercise `steal_upper_half()` + immediate local consumption.
        for i in 0..18 {
            let nm = a.intern_name_str(NameId::ANONYMOUS, &format!("ax_tail_{i}"));
            a.push_decl(Decl::Axiom {
                name: nm,
                level_params: Box::default(),
                ty: prop,
                is_unsafe: false,
            });
        }
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 4).unwrap();
        let p = owned.view(&a);
        let ns = SharedNaturals::default();
        for _ in 0..32 {
            let checked = run_program_phases(&p, &Primitives::new(&p), &ns, 4)
                .expect("4-worker Q2 tail steal must terminate without livelock");
            assert_eq!(checked, 18);
        }
    }

    #[cfg(feature = "native-io")]
    #[test]
    fn contiguous_q2_backward_steal_monotonicity_prevents_visibility_leak() {
        use crate::types::{DefinitionSafety, LevelId, ReducibilityHints};

        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let p_name = a.intern_name_str(NameId::ANONYMOUS, "P");
        let p_const = a.intern_const(p_name, &[]);
        let late_name = a.intern_name_str(NameId::ANONYMOUS, "late_axiom");
        // Interned `Const(late_axiom)` shared by BOTH `early_bad` (decl 1) and `late_ok` (decl 3)!
        let late_const = a.intern_const(late_name, &[]);

        // Decl 0: Axiom P : Prop
        a.push_decl(Decl::Axiom {
            name: p_name,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        // Decl 1: Def early_bad : P := late_axiom  (ILLEGAL forward reference!)
        let early_bad = a.intern_name_str(NameId::ANONYMOUS, "early_bad");
        a.push_decl(Decl::Definition {
            name: early_bad,
            level_params: Box::new([]),
            ty: p_const,
            val: late_const,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([early_bad]),
        });
        // Decl 2: Axiom late_axiom : P
        a.push_decl(Decl::Axiom {
            name: late_name,
            level_params: Box::new([]),
            ty: p_const,
            is_unsafe: false,
        });
        // Decl 3: Def late_ok : P := late_axiom  (VALID; populates Heap.eval & memo.ty for `late_const`)
        let late_ok = a.intern_name_str(NameId::ANONYMOUS, "late_ok");
        a.push_decl(Decl::Definition {
            name: late_ok,
            level_params: Box::new([]),
            ty: p_const,
            val: late_const,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Safe,
            all: Box::new([late_ok]),
        });
        a.finalize_readonly();

        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).unwrap();
        let view = owned.view(&a);
        let ns = SharedNaturals::default();
        let mut checker = Check::new(&view, Primitives::new(&view), &ns);

        // Construct a 2-partition Queue 2 plan where worker 1 owns `[2..4)` (`late_axiom`, `late_ok`)
        // and worker 0 owns `[0..2)` (`P`, `early_bad`). Running ONLY worker 1 forces it to check
        // `[2..4)` into its warm Heap first and then steal `[0..2)` backward.
        let plan = DualQueuePlan {
            heavy: Vec::new(),
            light: vec![0, 1, 2, 3],
            partitions: vec![PartitionState::new(0, 2), PartitionState::new(2, 4)],
        };
        let q1_next = AtomicUsize::new(0);
        let earliest_err = AtomicU32::new(u32::MAX);
        let (_, err_opt) = run_dual_queue_worker(
            &mut checker,
            &view.groups,
            &plan,
            1,
            &q1_next,
            &earliest_err,
        );
        let (decl_idx, err) = err_opt
            .expect("backward work-steal must clear warm Heap and reject forward ref `early_bad`");
        assert_eq!(decl_idx, 1);
        assert!(
            matches!(err.into_outcome(), KernelOutcome::Rejected(ref d) if d.code == "UNKNOWN_CONST"),
            "expected UNKNOWN_CONST on forward ref"
        );
    }

    #[test]
    fn verify_wave_durable_atomic_rollback_and_exact_deps_parity() {
        use crate::types::{BinderInfo, DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

        let mut a = GlobalArena::new_uninterned();
        let prop = a.intern_expr(ExprInput::Sort(LevelId::ZERO));
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_expr(ExprInput::Sort(l1));

        let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
        let n_hp = a.intern_name_str(NameId::ANONYMOUS, "hp");
        let n_t1 = a.intern_name_str(NameId::ANONYMOUS, "t1");
        let n_t2 = a.intern_name_str(NameId::ANONYMOUS, "t2");
        let n_bad = a.intern_name_str(NameId::ANONYMOUS, "bad_def");

        let e_p = a.intern_expr(ExprInput::Const {
            name: n_p,
            levels: &[],
        });
        let e_hp = a.intern_expr(ExprInput::Const {
            name: n_hp,
            levels: &[],
        });
        let e_t1 = a.intern_expr(ExprInput::Const {
            name: n_t1,
            levels: &[],
        });

        // Wave 0: durable `P : Prop`, `hp : P`, and theorem stubs `t1 : P`, `t2 : P`.
        a.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: n_hp,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: n_t1,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: n_t2,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        });

        let mut session = V2Session::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        });
        assert!(matches!(
            session.verify_wave_durable(&a, 0),
            KernelOutcome::Accepted
        ));
        assert_eq!(session.verified_decl_len(), 4);

        // Materialize `t1` (depends forward on `t2`? No, `t2` depends on `t1` and `hp`) and capture exact deps.
        let ckpt = a.checkpoint();
        let b0 = a.intern_expr(ExprInput::BVar(0));
        let e_lam_p = a.intern_expr(ExprInput::Lam {
            binder_name: n_p,
            binder_info: BinderInfo::Default,
            domain_ty: e_p,
            body: b0,
        });
        let e_val_t1 = a.intern_expr(ExprInput::App {
            fn_id: e_lam_p,
            arg_id: e_hp,
        });
        let e_val_t2 = a.intern_expr(ExprInput::App {
            fn_id: e_lam_p,
            arg_id: e_t1,
        });

        let stub_t1 = std::mem::replace(
            &mut a.decls[2],
            Decl::Theorem {
                name: n_t1,
                level_params: Box::default(),
                ty: e_p,
                val: e_val_t1,
                all: Box::new([n_t1]),
            },
        );
        let stub_t2 = std::mem::replace(
            &mut a.decls[3],
            Decl::Theorem {
                name: n_t2,
                level_params: Box::default(),
                ty: e_p,
                val: e_val_t2,
                all: Box::new([n_t2]),
            },
        );

        let mut exact_deps = Vec::new();
        assert!(matches!(
            session.verify_wave_theorems_with_extras_and_deps(
                &a,
                0,
                &[2, 3],
                &[],
                Some(&mut exact_deps),
            ),
            KernelOutcome::Accepted
        ));
        exact_deps.sort_by_key(|(slot, _)| *slot);
        assert_eq!(exact_deps.len(), 2);
        let mut d2 = exact_deps[0].1.clone();
        d2.sort_unstable();
        assert_eq!(exact_deps[0].0, 2);
        assert_eq!(d2, vec![0, 1]); // P (0), hp (1)
        let mut d3 = exact_deps[1].1.clone();
        d3.sort_unstable();
        assert_eq!(exact_deps[1].0, 3);
        assert_eq!(d3, vec![0, 2]); // P (0), t1 (2)

        a.decls[2] = stub_t1;
        a.decls[3] = stub_t2;
        a.rollback(ckpt);

        // Wave 1: ill-typed durable definition must fail `verify_wave_durable`, atomically
        // roll back session state to wave 0, mark worker slots dirty, and poison the session.
        let prev_stats = session.stats();
        let prev_decls_len = session.owned.decls.len();
        a.push_decl(Decl::Definition {
            name: n_bad,
            level_params: Box::default(),
            ty: type0,
            val: e_hp, // `hp : P`, NOT `Type 0`!
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_bad]),
        });
        let outcome = session.verify_wave_durable(&a, 4);
        assert!(matches!(outcome, KernelOutcome::Rejected(_)));
        assert_eq!(session.verified_decl_len(), 4);
        assert_eq!(session.owned.decls.len(), prev_decls_len);
        assert_eq!(session.stats().safe_checked, prev_stats.safe_checked);
        assert!(session.worker_slots.iter().all(|s| s.dirty));
        // Subsequent call must observe poisoned session state.
        assert!(matches!(
            session.verify_wave_durable(&a, 4),
            KernelOutcome::Rejected(err) if err.code == "SESSION_FAILED"
        ));
    }

    #[test]
    fn issue389_p0_mixed_verify_wave_and_verify_wave_theorems_detects_cross_wave_cycle() {
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(crate::types::LevelId::ZERO);
        let n_p = a.intern_name_str(NameId::ANONYMOUS, "P");
        let n_t0 = a.intern_name_str(NameId::ANONYMOUS, "T0");
        let n_a = a.intern_name_str(NameId::ANONYMOUS, "A");
        let n_t1 = a.intern_name_str(NameId::ANONYMOUS, "T1");
        let n_b = a.intern_name_str(NameId::ANONYMOUS, "B");
        let e_p = a.intern_const(n_p, &[]);
        let e_t0 = a.intern_const(n_t0, &[]);
        let e_a = a.intern_const(n_a, &[]);
        let e_b = a.intern_const(n_b, &[]);

        // Slot 0: P : Prop
        a.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        // Slot 1: T0 : P := A (forward upward edge 1 -> 2)
        a.push_decl(Decl::Theorem {
            name: n_t0,
            level_params: Box::default(),
            ty: e_p,
            val: e_a,
            all: Box::new([n_t0]),
        });
        // Slot 2: A : P (axiom stub, later upgraded to a cyclic theorem)
        a.push_decl(Decl::Axiom {
            name: n_a,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        });

        let mut session = V2Session::new(CheckConfig {
            num_threads: 2,
            policy: CheckPolicy::OleanLibrary,
            ..CheckConfig::default()
        });

        // Wave 0 via `verify_wave_with_extras` -> calls `record_theorem_vals` (does NOT merge
        // `merged_upward`, leaving `upward_edges = [(1, 2)]`, `merged_upward = []`,
        // `merged_upward_len = 0`).
        assert!(matches!(
            session.verify_wave_with_extras(&a, 0, &[1], &[]),
            KernelOutcome::Accepted
        ));
        // Demote T0 in arena back to Axiom stub as lazy wave Phase-D does.
        a.decls[1] = Decl::Axiom {
            name: n_t0,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        };

        // Wave 1 via `verify_wave_durable` + `verify_wave_theorems`:
        // Slot 3: T1 : P (axiom stub -> materialized as Theorem referencing slot 4 `B`),
        // Slot 4: B : P (axiom). Calls `record_precomputed` with upward edge `(3, 4)`.
        // Must NOT drop `(1, 2)` from `merged_upward`!
        a.push_decl(Decl::Axiom {
            name: n_t1,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        });
        a.push_decl(Decl::Axiom {
            name: n_b,
            level_params: Box::default(),
            ty: e_p,
            is_unsafe: false,
        });
        assert!(matches!(
            session.verify_wave_durable(&a, 3),
            KernelOutcome::Accepted
        ));
        let stub_t1 = std::mem::replace(
            &mut a.decls[3],
            Decl::Theorem {
                name: n_t1,
                level_params: Box::default(),
                ty: e_p,
                val: e_b,
                all: Box::new([n_t1]),
            },
        );
        let mut stale_deps = vec![(999, vec![1, 2])];
        assert!(matches!(
            session.verify_wave_theorems_with_extras_and_deps(
                &a,
                3,
                &[],
                &[],
                Some(&mut stale_deps),
            ),
            KernelOutcome::Accepted
        ));
        assert!(
            stale_deps.is_empty(),
            "empty theorem wave must clear caller's out_exact_deps buffer"
        );
        assert!(matches!(
            session.verify_wave_theorems(&a, 3, &[3]),
            KernelOutcome::Accepted
        ));
        a.decls[3] = stub_t1;

        // Wave 2 via `verify_wave_theorems`: upgrade `A` (slot 2) to `Theorem A : P := T0`
        // closing the cycle `1 (T0) -> 2 (A) -> 1 (T0)`. Must be REJECTED with `CYCLIC_DECL`!
        a.decls[2] = Decl::Theorem {
            name: n_a,
            level_params: Box::default(),
            ty: e_p,
            val: e_t0,
            all: Box::new([n_a]),
        };
        let cyc_outcome = session.verify_wave_theorems(&a, 5, &[2]);
        assert!(
            matches!(cyc_outcome, KernelOutcome::Rejected(ref err) if err.code == "CYCLIC_DECL"),
            "cross-wave cycle after mixed record_theorem_vals + record_precomputed must be rejected, got {cyc_outcome:?}"
        );
    }

    #[test]
    fn issue389_p1_heap_clear_for_wave_reuse_preserves_canonical_sort0() {
        let a = GlobalArena::new();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).expect("empty arena");
        let program = owned.view(&a);
        let prim = Primitives::new(&program);
        let naturals = SharedNaturals::default();
        let mut heap = Heap::new();
        // Force growth beyond wave-reuse shrink thresholds before resetting.
        for i in 0..70_000u32 {
            heap.val.push(Val::Sort(i));
            heap.memo.push(Memo::default());
        }
        heap.clear_for_wave_reuse();
        let mut checker = Check::with_heap(&program, prim, &naturals, heap, None);
        assert_eq!(checker.h.val.len(), 2);
        assert_eq!(
            checker.v(Val::Sort(0)),
            1,
            "canonical Val::Sort(0) must map to V=1 after clear_for_wave_reuse"
        );
        assert_eq!(
            checker.h.val.len(),
            2,
            "v(Val::Sort(0)) must hit existing ids entry instead of allocating duplicate V=2"
        );
    }

    #[test]
    fn issue390_v2tx_monotonic_add_decl_preserves_cache_and_rollback_invalidates() {
        use crate::types::{BinderInfo, DefinitionSafety, LevelId, ReducibilityHints};

        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(crate::types::LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let b0 = arena.intern_bvar(0);
        let n_x = arena.intern_name_str(NameId::ANONYMOUS, "x");
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");

        let n_a = arena.intern_name_str(NameId::ANONYMOUS, "BaseProp");
        arena.push_decl(Decl::Axiom {
            name: n_a,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        let e_a = arena.intern_const(n_a, &[]);
        // Regular (non-reducible) definition: `def RegDef : Prop := BaseProp`
        let n_reg = arena.intern_name_str(NameId::ANONYMOUS, "RegDef");
        arena.push_decl(Decl::Definition {
            name: n_reg,
            level_params: Box::default(),
            ty: prop,
            val: e_a,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: vec![n_reg].into(),
        });
        // Abbrev (reducible) definition: `abbrev AbbrDef : Prop := BaseProp`
        let n_abbr = arena.intern_name_str(NameId::ANONYMOUS, "AbbrDef");
        arena.push_decl(Decl::Definition {
            name: n_abbr,
            level_params: Box::default(),
            ty: prop,
            val: e_a,
            hints: ReducibilityHints::Abbrev,
            safety: DefinitionSafety::Safe,
            all: vec![n_abbr].into(),
        });
        // Opaque definition: `opaque OpaqueDef : Prop := BaseProp`
        let n_op = arena.intern_name_str(NameId::ANONYMOUS, "OpaqueDef");
        arena.push_decl(Decl::Opaque {
            name: n_op,
            level_params: Box::default(),
            ty: prop,
            val: e_a,
            is_unsafe: false,
            all: vec![n_op].into(),
        });

        let (session_res, _) = V2Session::from_arena(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let mut session = session_res.expect("base session");

        let e_reg = arena.intern_const(n_reg, &[]);
        let e_abbr = arena.intern_const(n_abbr, &[]);
        let e_op = arena.intern_const(n_op, &[]);

        // Tx 1: Warm query cache with FVar local context, then monotonic `add_decl`, verify
        // warm heap reuse, FVar non-leakage on Env=0, and TransparencyMode differential parity.
        {
            let mut tx = session.begin_tx(&mut arena);
            let mut lctx = LocalCtx::new();
            let fv = FVarId(1);
            lctx.push_local(fv, n_x, prop).expect("push local");
            let e_fv = tx.arena_mut().intern_fvar(fv);

            // Warm query in `All` mode (also evaluates `FVar` on `Env = 0`).
            let fv_ty = tx.infer_expr(&lctx, e_fv, &[]).expect("infer fvar");
            assert_eq!(fv_ty, prop);
            assert!(tx
                .is_def_eq(&lctx, e_reg, e_a, &[])
                .expect("reg == a in All"));
            assert!(tx
                .is_def_eq(&lctx, e_abbr, e_a, &[])
                .expect("abbr == a in All"));
            assert!(!tx.is_def_eq(&lctx, e_op, e_a, &[]).expect("opaque != a"));
            let vals_before_add = tx
                .query_cache
                .heap
                .as_ref()
                .map(|h| h.val.len())
                .unwrap_or(0);
            assert!(vals_before_add > 2, "heap should be warm before add_decl");

            // Monotonic `add_decl` in `TransparencyMode::All` must preserve warm `Heap` while
            // NOT leaking `FVar`s from `Env = 0`!
            let n_id_thm = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "IdThm");
            let id_ty = tx
                .arena_mut()
                .intern_forall(n_p, e_a, e_a, BinderInfo::Default);
            let id_val = tx.arena_mut().intern_lam(n_p, e_a, b0, BinderInfo::Default);
            tx.add_decl(Decl::Theorem {
                name: n_id_thm,
                level_params: Box::default(),
                ty: id_ty,
                val: id_val,
                all: vec![n_id_thm].into(),
            })
            .expect("monotonic add_decl succeeds");
            let vals_after_add = tx
                .query_cache
                .heap
                .as_ref()
                .map(|h| h.val.len())
                .unwrap_or(0);
            assert!(
                vals_after_add >= vals_before_add,
                "monotonic add_decl in All mode must preserve warm Heap: before={vals_before_add}, after={vals_after_add}"
            );

            // Adding an ill-typed decl mentioning `FVar` must still fail cleanly and roll back
            // ONLY that decl while leaving the transaction usable.
            let n_bad_fv = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "BadFv");
            let bad_res = tx.add_decl(Decl::Theorem {
                name: n_bad_fv,
                level_params: Box::default(),
                ty: prop,
                val: e_fv,
                all: vec![n_bad_fv].into(),
            });
            assert!(bad_res.is_err(), "FVar in closed decl must be rejected");

            // Switch to `Reducible` mode: `RegDef` must NOT unfold, `AbbrDef` MUST unfold,
            // AND adding a theorem whose proof relies on `RegDef == BaseProp` must still succeed
            // (declaration checking always uses `TransparencyMode::All`, then clears the heap so
            // `All` reductions never leak back into `Reducible` queries!).
            tx.set_transparency(TransparencyMode::Reducible);
            assert!(
                !tx.is_def_eq(&lctx, e_reg, e_a, &[])
                    .expect("reg != a in Reducible"),
                "RegDef must stay opaque in Reducible mode"
            );
            assert!(
                tx.is_def_eq(&lctx, e_abbr, e_a, &[])
                    .expect("abbr == a in Reducible"),
                "AbbrDef must unfold in Reducible mode"
            );

            let n_reg_thm = tx
                .arena_mut()
                .intern_name_str(NameId::ANONYMOUS, "RegEqThm");
            let reg_to_a = tx
                .arena_mut()
                .intern_forall(n_x, e_reg, e_a, BinderInfo::Default);
            let lam_reg = tx
                .arena_mut()
                .intern_lam(n_x, e_reg, b0, BinderInfo::Default);
            tx.add_decl(Decl::Theorem {
                name: n_reg_thm,
                level_params: Box::default(),
                ty: reg_to_a,
                val: lam_reg,
                all: vec![n_reg_thm].into(),
            })
            .expect("decl check in Reducible tx still uses All transparency");

            // After `add_decl` in `Reducible` mode, `RegDef` must STILL NOT unfold in queries!
            assert!(
                !tx.is_def_eq(&lctx, e_reg, e_a, &[])
                    .expect("reg != a after add_decl in Reducible"),
                "All-mode decl checking must NEVER leak into Reducible query cache"
            );
            assert_eq!(
                tx.whnf(&lctx, e_reg, &[]).expect("whnf reg in Reducible"),
                e_reg
            );
            assert_eq!(
                tx.whnf(&lctx, e_abbr, &[]).expect("whnf abbr in Reducible"),
                e_a
            );

            // Switch back to `All` and commit: warm cache must return to `V2Session`!
            tx.set_transparency(TransparencyMode::All);
            assert_eq!(tx.whnf(&lctx, e_reg, &[]).expect("whnf reg in All"), e_a);
            tx.try_commit().expect("commit tx 1");
        }
        assert!(
            session.tx_cache.is_some(),
            "committed tx must return warm tx_cache to V2Session"
        );

        // Tx 2: Add a new definition `TempDef : Type := Prop`, query it, then ROLLBACK (drop).
        let n_temp = arena.intern_name_str(NameId::ANONYMOUS, "TempDef");
        {
            let mut tx = session.begin_tx(&mut arena);
            tx.add_decl(Decl::Definition {
                name: n_temp,
                level_params: Box::default(),
                ty: type0,
                val: prop,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: vec![n_temp].into(),
            })
            .expect("add TempDef");
            let e_t = tx.arena_mut().intern_const(n_temp, &[]);
            assert_eq!(
                tx.whnf(&LocalCtx::new(), e_t, &[]).expect("whnf TempDef"),
                prop
            );
            tx.rollback();
        }
        // After rollback, `TempDef` must no longer exist in `session` or `arena`!
        let n_temp_again = arena.intern_name_str(NameId::ANONYMOUS, "TempDef");
        let e_temp = arena.intern_const(n_temp_again, &[]);
        {
            let mut tx = session.begin_tx(&mut arena);
            assert!(
                tx.infer_expr(&LocalCtx::new(), e_temp, &[]).is_err(),
                "rolled-back TempDef must not remain visible in next tx"
            );
            // Existing committed `RegEqThm` MUST still be visible and match fresh cold check.
            let n_reg_thm = tx
                .arena()
                .lookup_name_path(&["RegEqThm"])
                .expect("committed RegEqThm");
            let e_reg_thm = tx.arena_mut().intern_const(n_reg_thm, &[]);
            assert!(
                tx.infer_expr(&LocalCtx::new(), e_reg_thm, &[]).is_ok(),
                "committed RegEqThm must remain typeable"
            );
            tx.try_commit().expect("commit tx 2");
        }
    }

    #[test]
    fn issue390_p0_well_known_rollback_prevents_name_aliasing_and_trust_compiler_bypass() {
        use crate::types::{
            BinderInfo, DefinitionSafety, LevelId, LevelNode, RecursorRule, ReducibilityHints,
        };
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let u_name = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let l_u = arena.intern_level(LevelNode::Param(u_name));
        let sort_u = arena.intern_sort(l_u);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let b2 = arena.intern_bvar(2);
        let b3 = arena.intern_bvar(3);

        // Minimal canonical Nat + Eq base (intentionally WITHOUT `Nat.add` or `Lean.trustCompiler`).
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_zero = arena.intern_name_str(n_nat, "zero");
        let n_succ = arena.intern_name_str(n_nat, "succ");
        let n_nat_rec = arena.intern_name_str(n_nat, "rec");
        let e_nat = arena.intern_const(n_nat, &[]);
        let e_zero = arena.intern_const(n_zero, &[]);
        let e_succ = arena.intern_const(n_succ, &[]);
        let nat_to_nat = arena.intern_forall(NameId::ANONYMOUS, e_nat, e_nat, BinderInfo::Default);
        let mot_ty = arena.intern_forall(NameId::ANONYMOUS, e_nat, sort_u, BinderInfo::Default);
        // Nat.rec.{u} : (motive : Nat -> Sort u) -> motive 0 -> ((n : Nat) -> motive n -> motive (succ n)) -> (t : Nat) -> motive t
        let m_zero = arena.intern_app(b0, e_zero);
        let m_b0 = arena.intern_app(b2, b0);
        let succ_b1 = arena.intern_app(e_succ, b1);
        let m_succ_b1 = arena.intern_app(b3, succ_b1);
        let step_body =
            arena.intern_forall(NameId::ANONYMOUS, m_b0, m_succ_b1, BinderInfo::Default);
        let step_ty = arena.intern_forall(NameId::ANONYMOUS, e_nat, step_body, BinderInfo::Default);
        let m_t = arena.intern_app(b3, b0);
        let t_ty = arena.intern_forall(NameId::ANONYMOUS, e_nat, m_t, BinderInfo::Default);
        let rec_ty_2 = arena.intern_forall(NameId::ANONYMOUS, step_ty, t_ty, BinderInfo::Default);
        let rec_ty_1 =
            arena.intern_forall(NameId::ANONYMOUS, m_zero, rec_ty_2, BinderInfo::Default);
        let rec_ty = arena.intern_forall(NameId::ANONYMOUS, mot_ty, rec_ty_1, BinderInfo::Default);
        let rz_2 = arena.intern_lam(NameId::ANONYMOUS, step_ty, b1, BinderInfo::Default);
        let rz_1 = arena.intern_lam(NameId::ANONYMOUS, m_zero, rz_2, BinderInfo::Default);
        let rule_zero_rhs = arena.intern_lam(NameId::ANONYMOUS, mot_ty, rz_1, BinderInfo::Default);
        // rule_succ_rhs: fun motive z s n => s n (Nat.rec.{u} motive z s n)
        let e_nat_rec_u = arena.intern_const(n_nat_rec, &[l_u]);
        let r1 = arena.intern_app(e_nat_rec_u, b3);
        let r2 = arena.intern_app(r1, b2);
        let r3 = arena.intern_app(r2, b1);
        let rec_app = arena.intern_app(r3, b0);
        let s_n = arena.intern_app(b1, b0);
        let s_n_rec = arena.intern_app(s_n, rec_app);
        let rs_3 = arena.intern_lam(NameId::ANONYMOUS, e_nat, s_n_rec, BinderInfo::Default);
        let rs_2 = arena.intern_lam(NameId::ANONYMOUS, step_ty, rs_3, BinderInfo::Default);
        let rs_1 = arena.intern_lam(NameId::ANONYMOUS, m_zero, rs_2, BinderInfo::Default);
        let rule_succ_rhs = arena.intern_lam(NameId::ANONYMOUS, mot_ty, rs_1, BinderInfo::Default);
        arena.push_inductive_block(
            vec![InductiveInfo {
                name: n_nat,
                level_params: Box::default(),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_nat]),
                ctors: Box::new([n_zero, n_succ]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: n_zero,
                    level_params: Box::default(),
                    ty: e_nat,
                    indep_ind: n_nat,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: n_succ,
                    level_params: Box::default(),
                    ty: nat_to_nat,
                    indep_ind: n_nat,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: n_nat_rec,
                level_params: Box::new([u_name]),
                ty: rec_ty,
                all: Box::new([n_nat]),
                num_params: 0,
                num_indices: 0,
                num_motives: 1,
                num_minors: 2,
                rules: Box::new([
                    RecursorRule {
                        ctor: n_zero,
                        nfields: 0,
                        rhs: rule_zero_rhs,
                    },
                    RecursorRule {
                        ctor: n_succ,
                        nfields: 1,
                        rhs: rule_succ_rhs,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        let (session, _) = V2Session::from_arena(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let mut session = session.expect("canonical Nat base accepted");
        let base_ckpt = arena.checkpoint();

        // Step 1 (batch request): intern `"Nat.add"` ONLY as an ephemeral name (not a decl) so
        // `refresh_well_known` caches `nat_add = Some(NameId(N))`, then roll back!
        let n_nat_add_ephem = arena.intern_name_str(n_nat, "add");
        let n_ok = arena.intern_name_str(NameId::ANONYMOUS, "OkThm");
        // `∀ (P : Prop), P → P` lives in `Prop` (impredicative!), with `"Nat.add"` as binder name.
        let p_imp_p = arena.intern_forall(n_nat_add_ephem, b0, b1, BinderInfo::Default);
        let thm_ty = arena.intern_forall(n_nat_add_ephem, prop, p_imp_p, BinderInfo::Default);
        let lam_inner = arena.intern_lam(n_nat_add_ephem, b0, b0, BinderInfo::Default);
        let id_prop = arena.intern_lam(n_nat_add_ephem, prop, lam_inner, BinderInfo::Default);
        let ok_thm = Decl::Theorem {
            name: n_ok,
            level_params: Box::default(),
            ty: thm_ty,
            val: id_prop,
            all: Box::new([n_ok]),
        };
        let outs = session.check_batch_theorems_parallel(&arena, &[ok_thm], 1);
        assert!(
            matches!(outs.as_slice(), [KernelOutcome::Accepted]),
            "expected Accepted, got {outs:?}"
        );
        arena.rollback(base_ckpt);

        // Step 2 (subsequent tx): intern `"Evil"` occupying the EXACT SAME `NameId(N)` as
        // ephemeral `"Nat.add"`, define `def Evil (_ _ : Nat) : Nat := 0`, and check whether
        // `Evil 1 1` is falsely reduced via `NatOp::Add` to `2`!
        let n_evil = arena.intern_name_str(NameId::ANONYMOUS, "Evil");
        assert_eq!(
            n_evil, n_nat_add_ephem,
            "rolled-back slot must be reused by Evil to exercise NameId aliasing"
        );
        let nat_bin_inner =
            arena.intern_forall(NameId::ANONYMOUS, e_nat, e_nat, BinderInfo::Default);
        let nat_bin_ty =
            arena.intern_forall(NameId::ANONYMOUS, e_nat, nat_bin_inner, BinderInfo::Default);
        let evil_inner = arena.intern_lam(NameId::ANONYMOUS, e_nat, e_zero, BinderInfo::Default);
        let evil_val = arena.intern_lam(NameId::ANONYMOUS, e_nat, evil_inner, BinderInfo::Default);
        {
            let mut tx = session.begin_tx(&mut arena);
            tx.add_decl(Decl::Definition {
                name: n_evil,
                level_params: Box::default(),
                ty: nat_bin_ty,
                val: evil_val,
                hints: ReducibilityHints::Regular(1),
                safety: DefinitionSafety::Safe,
                all: Box::new([n_evil]),
            })
            .expect("Evil definition is well-typed");
            let e_evil = tx.arena_mut().intern_const(n_evil, &[]);
            let lit1 = tx.arena_mut().intern_nat_u64(1);
            let lit2 = tx.arena_mut().intern_nat_u64(2);
            let evil_1_1 = tx.arena_mut().intern_app(e_evil, lit1);
            let evil_1_1 = tx.arena_mut().intern_app(evil_1_1, lit1);
            assert!(
                !tx.is_def_eq(&LocalCtx::new(), evil_1_1, lit2, &[])
                    .expect("is_def_eq"),
                "Evil 1 1 must NEVER alias Nat.add and reduce to 2 after rollback!"
            );
            assert!(
                tx.is_def_eq(&LocalCtx::new(), evil_1_1, e_zero, &[])
                    .expect("is_def_eq zero"),
                "Evil 1 1 must reduce by its actual definition to 0"
            );
            tx.rollback();
        }

        // Step 3 (compiler axiom bypass test): intern `Lean.trustCompiler` in a rolled-back
        // transaction, then declare `axiom Lean.trustCompiler : Prop` at a shifted NameId and
        // verify StrictArena STILL declines it!
        {
            let mut tx = session.begin_tx(&mut arena);
            let n_lean = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "Lean");
            let _n_tc = tx.arena_mut().intern_name_str(n_lean, "trustCompiler");
            let _ = tx.infer_expr(&LocalCtx::new(), prop, &[]).expect("query");
            tx.rollback();
        }
        {
            let mut tx = session.begin_tx(&mut arena);
            let _pad1 = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "Pad1");
            let _pad2 = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "Pad2");
            let n_lean = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "Lean");
            let n_tc = tx.arena_mut().intern_name_str(n_lean, "trustCompiler");
            let err = tx
                .add_decl(Decl::Axiom {
                    name: n_tc,
                    level_params: Box::default(),
                    ty: prop,
                    is_unsafe: false,
                })
                .expect_err("Lean.trustCompiler must still be declined after prior rollback");
            assert_eq!(err.code, "DECLINED");
            tx.rollback();
        }
    }

    #[test]
    fn issue390_p0_tx_add_decl_heap_maybe_clear_invalidates_cached_local_ctx() {
        use crate::types::{BinderInfo, LevelId};
        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        let n_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let e_p = arena.intern_const(n_p, &[]);
        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        let (session, _) = V2Session::from_arena(&arena, CheckConfig::default());
        let mut session = session.expect("base ok");
        let mut tx = session.begin_tx(&mut arena);

        let mut lctx = LocalCtx::new();
        let fv = FVarId(1);
        lctx.push_local(fv, n_p, e_p).expect("push local");
        let e_fv = tx.arena_mut().intern_fvar(fv);

        // Prime `query_cache.local_ctx` with universe parameter `u` (so `root_env == Env(1)`).
        assert_eq!(
            tx.infer_expr(&lctx, e_fv, &[n_u]).expect("primed infer"),
            e_p
        );
        assert!(tx.query_cache.local_ctx.is_some());

        // Prime `query_cache.heap` right below `verify_appended_tx_slice`'s pre-check threshold
        // (`val.len() <= 262_144`), then type-check a shallow balanced theorem allocating ~102k
        // distinct `Val`s so `check_group` crosses `Heap::maybe_clear()`'s `350_000` trigger.
        let n_f2 = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "f2");
        let p_to_p = tx
            .arena_mut()
            .intern_forall(NameId::ANONYMOUS, e_p, e_p, BinderInfo::Default);
        let p_to_p_to_p =
            tx.arena_mut()
                .intern_forall(NameId::ANONYMOUS, e_p, p_to_p, BinderInfo::Default);
        tx.add_decl(Decl::Axiom {
            name: n_f2,
            level_params: Box::default(),
            ty: p_to_p_to_p,
            is_unsafe: false,
        })
        .expect("add f2");
        let mut leaves = Vec::with_capacity(320);
        for i in 0..320u32 {
            let ni = tx
                .arena_mut()
                .intern_name_str(NameId::ANONYMOUS, &format!("h{i}"));
            tx.add_decl(Decl::Axiom {
                name: ni,
                level_params: Box::default(),
                ty: e_p,
                is_unsafe: false,
            })
            .expect("add hi");
            leaves.push(tx.arena_mut().intern_const(ni, &[]));
        }
        // Re-prime `local_ctx` after adding `f2` and `h0..h319`.
        assert_eq!(
            tx.infer_expr(&lctx, e_fv, &[n_u]).expect("re-prime infer"),
            e_p
        );
        // Pre-fill `heap.val` to 260_000 (< 262_144 pre-check cap) with `val_limit = 350_000` and
        // build a shallow (depth <= 18) balanced tree over 102,400 distinct `f2 h_i h_j` pairs so
        // `check_group` crosses `val_limit` and fires `Heap::maybe_clear()` within depth limits.
        let h = tx.query_cache.heap.as_mut().expect("warm heap");
        h.val_limit = 350_000;
        let target_pre = 260_000usize;
        if h.val.len() < target_pre {
            let start = h.val.len();
            h.val.resize(target_pre, Val::Sort(0));
            h.memo.resize(target_pre, Memo::default());
            h.uf_parent.extend((start as u32)..(target_pre as u32));
        }
        let clears_before = h.clear_count;
        let e_f2 = tx.arena_mut().intern_const(n_f2, &[]);
        let mut layer: Vec<ExprId> = Vec::with_capacity(320 * 320);
        for &a in &leaves {
            let fa = tx.arena_mut().intern_app(e_f2, a);
            for &b in &leaves {
                layer.push(tx.arena_mut().intern_app(fa, b));
            }
        }
        while layer.len() > 1 {
            let mut next = Vec::with_capacity(layer.len().div_ceil(2));
            let mut it = layer.into_iter();
            while let Some(a) = it.next() {
                if let Some(b) = it.next() {
                    let fa = tx.arena_mut().intern_app(e_f2, a);
                    next.push(tx.arena_mut().intern_app(fa, b));
                } else {
                    next.push(a);
                }
            }
            layer = next;
        }
        let proof = layer[0];
        let n_heavy = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "Heavy");
        tx.add_decl(Decl::Theorem {
            name: n_heavy,
            level_params: Box::default(),
            ty: e_p,
            val: proof,
            all: Box::new([n_heavy]),
        })
        .expect("heavy theorem accepted");
        assert!(
            tx.query_cache.heap.as_ref().unwrap().clear_count > clears_before,
            "heavy add_decl must have triggered Heap::maybe_clear() inside check_group"
        );
        assert!(
            tx.query_cache.local_ctx.is_none(),
            "CachedLocalCtx must be invalidated when check_group triggers Heap::maybe_clear()"
        );
        // Subsequent query with the same `lctx` and `level_params = &[n_u]` must NOT panic OOB
        // or confuse FVar types!
        assert_eq!(
            tx.infer_expr(&lctx, e_fv, &[n_u])
                .expect("post-clear infer must succeed cleanly"),
            e_p
        );
        tx.rollback();
    }

    #[test]
    fn issue390_p1_heap_clear_for_reuse_preserves_canonical_sort0() {
        let a = GlobalArena::new();
        let owned = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 1).expect("empty arena");
        let program = owned.view(&a);
        let prim = Primitives::new(&program);
        let naturals = SharedNaturals::default();
        let mut heap = Heap::new();
        for i in 0..70_000u32 {
            heap.val.push(Val::Sort(i));
            heap.memo.push(Memo::default());
        }
        let prev_clears = heap.clear_count;
        heap.clear_for_reuse();
        assert_eq!(heap.clear_count, prev_clears + 1);
        let mut checker = Check::with_heap(&program, prim, &naturals, heap, None);
        assert_eq!(checker.h.val.len(), 2);
        assert_eq!(
            checker.v(Val::Sort(0)),
            1,
            "canonical Val::Sort(0) must remain V=1 after clear_for_reuse"
        );
        assert_eq!(checker.h.val.len(), 2);
    }

    #[test]
    fn issue408_heap_for_workers_tiers_and_zero_mid_cycle_grow_invariants() {
        let h1 = Heap::for_workers(1);
        let h4 = Heap::for_workers(4);
        let h8 = Heap::for_workers(8);
        let hdef = Heap::new();

        for h in [&h1, &h4, &h8, &hdef] {
            assert!(h.table_cap.is_power_of_two());
            assert!(
                h.val_limit * 4 < h.table_cap * 3,
                "val_limit {} must stay strictly below 75% of table_cap {}",
                h.val_limit,
                h.table_cap
            );
            assert!(
                h.env_limit * 4 < h.table_cap * 3,
                "env_limit {} must stay strictly below 75% of table_cap {}",
                h.env_limit,
                h.table_cap
            );
        }
        assert_eq!(hdef.val_limit, DEFAULT_HEAP_VAL_LIMIT);
        assert_eq!(hdef.env_limit, DEFAULT_HEAP_ENV_LIMIT);
        assert_eq!(h8.val_limit, DEFAULT_HEAP_VAL_LIMIT);
        assert_eq!(h4.val_limit, MODERATE_PARALLEL_HEAP_VAL_LIMIT);
        assert_eq!(h1.val_limit, SINGLE_THREAD_HEAP_VAL_LIMIT);
    }

    #[test]
    fn issue390_r2_p0_tx_add_decl_invalid_char_of_nat_invalidates_cached_string_memo() {
        use crate::types::{
            BinderInfo, ConstructorInfo, DefinitionSafety, InductiveInfo, LevelId, LevelNode,
            RecursorInfo, RecursorRule, ReducibilityHints,
        };

        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let l_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lvl_u = arena.intern_level(LevelNode::Param(l_u));
        let lvl_u_succ = arena.intern_level(LevelNode::Succ(lvl_u));
        let sort_u = arena.intern_sort(lvl_u);
        let sort_u_succ = arena.intern_sort(lvl_u_succ);

        // Minimal canonical `Nat`, `Char`, `List`, and `String` (with `String.mk : List Char -> String`)
        // WITHOUT declaring `Char.ofNat`.
        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_char = arena.intern_name_str(NameId::ANONYMOUS, "Char");
        let n_list = arena.intern_name_str(NameId::ANONYMOUS, "List");
        let n_str = arena.intern_name_str(NameId::ANONYMOUS, "String");
        let n_str_mk = arena.intern_name_str(n_str, "mk");
        let n_str_rec = arena.intern_name_str(n_str, "rec");
        arena.push_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_char,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        let list_ty = arena.intern_forall(
            NameId::ANONYMOUS,
            sort_u_succ,
            sort_u_succ,
            BinderInfo::Default,
        );
        arena.push_decl(Decl::Axiom {
            name: n_list,
            level_params: Box::new([l_u]),
            ty: list_ty,
            is_unsafe: false,
        });
        let e_char = arena.intern_const(n_char, &[]);
        let e_list_char = {
            let l_c = arena.intern_const(n_list, &[LevelId::ZERO]);
            arena.intern_app(l_c, e_char)
        };
        let e_str = arena.intern_const(n_str, &[]);
        let mk_ty = arena.intern_forall(NameId::ANONYMOUS, e_list_char, e_str, BinderInfo::Default);
        // String.rec.{u} : {motive : String -> Sort u} ->
        //   ((data : List Char) -> motive (String.mk data)) -> (t : String) -> motive t
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let motive_ty = arena.intern_forall(NameId::ANONYMOUS, e_str, sort_u, BinderInfo::Default);
        let e_str_mk = arena.intern_const(n_str_mk, &[]);
        let mk_b0 = arena.intern_app(e_str_mk, b0);
        let motive_mk_b0 = arena.intern_app(b1, mk_b0);
        let minor_ty = arena.intern_forall(
            NameId::ANONYMOUS,
            e_list_char,
            motive_mk_b0,
            BinderInfo::Default,
        );
        let b2 = arena.intern_bvar(2);
        let motive_t = arena.intern_app(b2, b0);
        let step_t = arena.intern_forall(NameId::ANONYMOUS, e_str, motive_t, BinderInfo::Default);
        let step_minor =
            arena.intern_forall(NameId::ANONYMOUS, minor_ty, step_t, BinderInfo::Default);
        let rec_ty = arena.intern_forall(
            NameId::ANONYMOUS,
            motive_ty,
            step_minor,
            BinderInfo::Implicit,
        );
        let rhs_body = arena.intern_app(b1, b0);
        let rhs_l1 = arena.intern_lam(
            NameId::ANONYMOUS,
            e_list_char,
            rhs_body,
            BinderInfo::Default,
        );
        let rhs_l2 = arena.intern_lam(NameId::ANONYMOUS, minor_ty, rhs_l1, BinderInfo::Default);
        let rec_rhs = arena.intern_lam(NameId::ANONYMOUS, motive_ty, rhs_l2, BinderInfo::Implicit);
        let _ = sort_u_succ;

        let block_start = arena.decls.len() as u32;
        arena.push_decl(Decl::Inductive(InductiveInfo {
            name: n_str,
            level_params: Box::default(),
            ty: type0,
            num_params: 0,
            num_indices: 0,
            all: Box::new([n_str]),
            ctors: Box::new([n_str_mk]),
            is_rec: false,
            is_unsafe: false,
            is_reflexive: false,
            num_nested: 0,
        }));
        arena.push_decl(Decl::Constructor(ConstructorInfo {
            name: n_str_mk,
            level_params: Box::default(),
            ty: mk_ty,
            indep_ind: n_str,
            cidx: 0,
            num_params: 0,
            num_fields: 1,
            is_unsafe: false,
        }));
        arena.push_decl(Decl::Recursor(RecursorInfo {
            name: n_str_rec,
            level_params: Box::new([l_u]),
            ty: rec_ty,
            all: Box::new([n_str]),
            num_params: 0,
            num_indices: 0,
            num_motives: 1,
            num_minors: 1,
            rules: Box::new([RecursorRule {
                ctor: n_str_mk,
                nfields: 1,
                rhs: rec_rhs,
            }]),
            k: false,
            is_unsafe: false,
        }));
        arena.inductive_blocks.push(InductiveBlockSpan {
            types_start: block_start,
            types_end: block_start + 1,
            ctors_start: block_start + 1,
            ctors_end: block_start + 2,
            recs_start: block_start + 2,
            recs_end: block_start + 3,
        });

        let (sess_res, _) = V2Session::from_arena(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let mut sess = sess_res.expect("base String env accepted");

        let mut tx = sess.begin_tx(&mut arena);
        let lit_str = tx.arena_mut().intern_expr(ExprInput::LitStr("hello"));
        // 1. Before `Char.ofNat` exists, `infer_expr("hello")` succeeds and caches `memo[v_str].ty`.
        assert_eq!(
            tx.infer_expr(&LocalCtx::new(), lit_str, &[])
                .expect("LitStr valid before invalid Char.ofNat"),
            e_str
        );
        // 2. Declare an ill-typed `axiom Char.ofNat : Prop` via `tx.add_decl`.
        let n_char_of_nat = tx.arena_mut().intern_name_str(n_char, "ofNat");
        tx.add_decl(Decl::Axiom {
            name: n_char_of_nat,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        })
        .expect("ill-typed Char.ofNat axiom itself is a valid Prop axiom");
        // 3. Subsequent `BadStr := "hello"` AND `infer_expr("hello")` MUST NOT hit stale
        //    `memo[v_str].ty` and MUST reject with `INVALID_STRING`!
        let n_bad_str = tx.arena_mut().intern_name_str(NameId::ANONYMOUS, "BadStr");
        let bad_err = tx
            .add_decl(Decl::Definition {
                name: n_bad_str,
                level_params: Box::default(),
                ty: e_str,
                val: lit_str,
                hints: ReducibilityHints::Opaque,
                safety: DefinitionSafety::Safe,
                all: Box::new([n_bad_str]),
            })
            .expect_err("BadStr must be rejected after invalid Char.ofNat");
        assert_eq!(bad_err.code, "INVALID_STRING");
        let infer_err = tx
            .infer_expr(&LocalCtx::new(), lit_str, &[])
            .expect_err("infer_expr(LitStr) must also reject after invalid Char.ofNat");
        assert_eq!(infer_err.code, "INVALID_STRING");
        tx.rollback();
    }

    #[test]
    fn issue390_r2_p1_tx_add_decl_clears_stale_eq_cache_for_new_def() {
        use crate::types::{BinderInfo, DefinitionSafety, LevelId, LevelNode, ReducibilityHints};

        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let l1 = arena.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = arena.intern_sort(l1);
        let l_u = arena.intern_name_str(NameId::ANONYMOUS, "u");
        let lvl_u = arena.intern_level(LevelNode::Param(l_u));
        let sort_u = arena.intern_sort(lvl_u);
        let b0 = arena.intern_bvar(0);
        let b1 = arena.intern_bvar(1);
        let b2 = arena.intern_bvar(2);

        let n_nat = arena.intern_name_str(NameId::ANONYMOUS, "Nat");
        let n_eq = arena.intern_name_str(NameId::ANONYMOUS, "Eq");
        let n_eq_refl = arena.intern_name_str(n_eq, "refl");
        arena.push_decl(Decl::Axiom {
            name: n_nat,
            level_params: Box::default(),
            ty: type0,
            is_unsafe: false,
        });
        let eq_ty = {
            let p2 = arena.intern_forall(NameId::ANONYMOUS, b1, prop, BinderInfo::Default);
            let p1 = arena.intern_forall(NameId::ANONYMOUS, b0, p2, BinderInfo::Default);
            arena.intern_forall(NameId::ANONYMOUS, sort_u, p1, BinderInfo::Implicit)
        };
        arena.push_decl(Decl::Axiom {
            name: n_eq,
            level_params: Box::new([l_u]),
            ty: eq_ty,
            is_unsafe: false,
        });
        let refl_ty = {
            let eq_u = arena.intern_const(n_eq, &[lvl_u]);
            let a1 = arena.intern_app(eq_u, b1);
            let a2 = arena.intern_app(a1, b0);
            let a3 = arena.intern_app(a2, b0);
            let p1 = arena.intern_forall(NameId::ANONYMOUS, b0, a3, BinderInfo::Default);
            arena.intern_forall(NameId::ANONYMOUS, sort_u, p1, BinderInfo::Implicit)
        };
        let _ = b2;
        arena.push_decl(Decl::Axiom {
            name: n_eq_refl,
            level_params: Box::new([l_u]),
            ty: refl_ty,
            is_unsafe: false,
        });
        // Two distinct base axioms `AxA`, `AxB` to populate `heap.equal` before `add_decl`,
        // plus `Foo` name interned ahead of declaration.
        let n_axa = arena.intern_name_str(NameId::ANONYMOUS, "AxA");
        let n_axb = arena.intern_name_str(NameId::ANONYMOUS, "AxB");
        let e_nat = arena.intern_const(n_nat, &[]);
        arena.push_decl(Decl::Axiom {
            name: n_axa,
            level_params: Box::default(),
            ty: e_nat,
            is_unsafe: false,
        });
        arena.push_decl(Decl::Axiom {
            name: n_axb,
            level_params: Box::default(),
            ty: e_nat,
            is_unsafe: false,
        });
        let e_axa = arena.intern_const(n_axa, &[]);
        let e_axb = arena.intern_const(n_axb, &[]);
        let n_foo = arena.intern_name_str(NameId::ANONYMOUS, "Foo");
        let e_foo = arena.intern_const(n_foo, &[]);

        let (sess_res, _) = V2Session::from_arena(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let mut sess = sess_res.expect("base Nat+Eq accepted");

        let mut tx = sess.begin_tx(&mut arena);
        // 1. Populate `EqCache` with `(v_axa, v_axb) -> false` (and verify the entry is cached).
        assert!(
            !tx.is_def_eq(&LocalCtx::new(), e_axa, e_axb, &[])
                .expect("is_def_eq(AxA, AxB) succeeds with false"),
            "distinct axioms AxA and AxB must not be def-eq"
        );
        let (v_axa, v_axb) = {
            let h = tx.query_cache.heap.as_ref().expect("warm heap");
            let va = h
                .val
                .iter()
                .position(|v| matches!(v, Val::Const(n, 0) if *n == n_axa.0))
                .expect("AxA interned in heap") as V;
            let vb = h
                .val
                .iter()
                .position(|v| matches!(v, Val::Const(n, 0) if *n == n_axb.0))
                .expect("AxB interned in heap") as V;
            assert_eq!(
                h.equal.get(va, vb),
                Some(false),
                "EqCache must hold (AxA, AxB) -> false before add_decl"
            );
            (va, vb)
        };
        // 2. Declare unrelated `def Foo : Nat := AxA` on the warm-heap fast path.
        tx.add_decl(Decl::Definition {
            name: n_foo,
            level_params: Box::default(),
            ty: e_nat,
            val: e_axa,
            hints: ReducibilityHints::Regular(1),
            safety: DefinitionSafety::Safe,
            all: Box::new([n_foo]),
        })
        .expect("def Foo : Nat := AxA accepted");
        assert_eq!(
            tx.query_cache
                .heap
                .as_ref()
                .expect("warm heap")
                .equal
                .get(v_axa, v_axb),
            None,
            "verify_appended_tx_slice must clear EqCache in O(1) across add_decl"
        );
        // 3. `is_def_eq(Foo, AxA)` returns `Ok(true)` and `FooEqAxA` is accepted!
        assert!(
            tx.is_def_eq(&LocalCtx::new(), e_foo, e_axa, &[])
                .expect("post-def is_def_eq succeeds"),
            "Foo ≡ AxA must hold after add_decl"
        );
        let eq_nat_foo_zero = {
            let eq0 = tx.arena_mut().intern_const(n_eq, &[l1]);
            let a1 = tx.arena_mut().intern_app(eq0, e_nat);
            let a2 = tx.arena_mut().intern_app(a1, e_foo);
            tx.arena_mut().intern_app(a2, e_axa)
        };
        let refl_nat_zero = {
            let r0 = tx.arena_mut().intern_const(n_eq_refl, &[l1]);
            let a1 = tx.arena_mut().intern_app(r0, e_nat);
            tx.arena_mut().intern_app(a1, e_axa)
        };
        let n_thm = tx
            .arena_mut()
            .intern_name_str(NameId::ANONYMOUS, "FooEqZero");
        tx.add_decl(Decl::Theorem {
            name: n_thm,
            level_params: Box::default(),
            ty: eq_nat_foo_zero,
            val: refl_nat_zero,
            all: Box::new([n_thm]),
        })
        .expect("FooEqZero theorem must be accepted without stale EqCache TYPE_MISMATCH");
        tx.rollback();
    }

    #[test]
    fn issue390_r2_p1_tx_query_rejects_oob_level_param_after_external_arena_rollback() {
        use crate::types::LevelId;

        let mut arena = GlobalArena::new();
        let prop = arena.intern_sort(LevelId::ZERO);
        let n_p = arena.intern_name_str(NameId::ANONYMOUS, "P");
        arena.push_decl(Decl::Axiom {
            name: n_p,
            level_params: Box::default(),
            ty: prop,
            is_unsafe: false,
        });
        let (sess_res, _) = V2Session::from_arena(
            &arena,
            CheckConfig {
                num_threads: 1,
                policy: CheckPolicy::StrictArena,
                ..CheckConfig::default()
            },
        );
        let mut sess = sess_res.expect("base session");
        let base_ckpt = arena.checkpoint();

        // tx1 interns `u` at `NameId(N)`, caches `local_ctx.params_list`, and commits.
        let n_u = {
            let mut tx1 = sess.begin_tx(&mut arena);
            let u = tx1.arena_mut().intern_name_str(NameId::ANONYMOUS, "u");
            tx1.infer_expr(&LocalCtx::new(), prop, &[u])
                .expect("tx1 infer with valid level param");
            tx1.try_commit().expect("tx1 commit");
            u
        };

        // External caller rolls back `arena` to `base_ckpt` (truncating `names.len()` back below
        // `n_u` and bumping `mutation_epoch` while leaving `decls` unchanged).
        arena.rollback(base_ckpt);
        assert!((n_u.0 as usize) >= arena.names.len());

        // tx2 MUST invalidate stale `local_ctx` BEFORE reading `params_list` and reject `n_u`!
        let mut tx2 = sess.begin_tx(&mut arena);
        let err = tx2
            .infer_expr(&LocalCtx::new(), prop, &[n_u])
            .expect_err("OOB level param after external arena rollback must be rejected");
        assert_eq!(err.code, "INVALID_LEVEL_PARAM");
        tx2.rollback();
    }
}
