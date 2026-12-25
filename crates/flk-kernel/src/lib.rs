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

#[doc(hidden)]
pub mod audit_support;
mod capture;
mod check;
mod compute;
mod copies;
pub mod decl;
mod direct;
mod equality;
mod error;
mod eval;
mod heap;
mod index;
mod inductive;
mod infer;
pub mod level;
mod locals;
mod nat;
mod prim_cert;
mod quot;
mod readback;
mod reduce;
mod replace;
mod scheduler;
mod session;
mod source;
mod tx;
mod verify_cache;

#[cfg(test)]
mod eval_workspace_tests;
#[cfg(test)]
mod tests;

pub use self::direct::{
    check_direct_program, DirectAppWriter, DirectProgram, DirectProgramBuilder,
};
pub use self::readback::{format_level, pretty_print_expr, PrettyPrinter};
pub use self::session::{StreamingV2Session, V2Checkpoint, V2Session};
pub use self::tx::{LocalCtx, LocalCtxCheckpoint, LocalDecl, V2Transaction};
pub use self::verify_cache::{
    check_arena_v2, check_arena_v2_consuming, check_arena_v2_consuming_with_post_check,
    VERIFY_CACHES_COMPILED,
};

pub(crate) use self::check::Check;
#[cfg(test)]
pub(crate) use self::compute::SharedNaturals;
pub(crate) use self::error::{SmallArgs, V2Error, R};
#[cfg(test)]
pub(crate) use self::heap::MAX_CHECKED_BINDERS;
pub(crate) use self::heap::{Binding, Heap, Memo, Scope, Val};
#[cfg(test)]
pub(crate) use self::nat::Primitives;
pub(crate) use self::scheduler::{resolve_threads, run_program_phases, Timer};
#[cfg(test)]
pub(crate) use self::source::OwnedProgram;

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
/// (and below `DenseStorage::B25`'s 75% load threshold on `wasm32`) so untrusted huge
/// inputs decline cleanly instead of aborting on table overflow or linear-memory OOM.
#[cfg(not(target_arch = "wasm32"))]
const MAX_HEAP_VALS: usize = (ABS as usize) - (1 << 20);
#[cfg(target_arch = "wasm32")]
const MAX_HEAP_VALS: usize = ((1usize << 25) / 4) * 3 - (1 << 20);
const MAX_HEAP_ARGS: usize = (u32::MAX as usize) - (1 << 20);
#[cfg(not(target_arch = "wasm32"))]
pub(crate) const MAX_HEAP_ENVS: usize = (ABS as usize) - (1 << 20);
#[cfg(target_arch = "wasm32")]
pub(crate) const MAX_HEAP_ENVS: usize = ((1usize << 25) / 4) * 3 - (1 << 20);
const MAX_CALL_ARITY: usize = 1 << 24;

/// Hard cap on native OS-stack recursion (`self.depth`) to prevent `SIGABRT` stack
/// overflow across mutually recursive subsystems even under default 1–8 MiB stacks.
#[cfg(debug_assertions)]
pub(crate) const MAX_NATIVE_OS_DEPTH: u32 = 128;
#[cfg(not(debug_assertions))]
pub(crate) const MAX_NATIVE_OS_DEPTH: u32 = 1024;

/// Hard semantic depth cap (even on heap-backed iteration) to guard pathological inputs.
pub(crate) const MAX_SEMANTIC_DEPTH: u32 = 65_536;
