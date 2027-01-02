//! `kernel_v2`: Physical Two-Ring Single-Value-Domain Lean 4 Type Checker.
//!
//! Architecture highlights:
//! - **Physical Two-Ring Isolation (`tcb_core/` vs `accel_vm/`)**:
//!   - **Ring 0 (`tcb_core/`)**: Minimal authoritative CIC type checker, DefEq,
//!     reduction, universe levels, inductive/quotient rules, and unified `Val`-domain
//!     heap (`--no-default-features --features minimal-tcb` compiles and verifies
//!     independently with zero Ring 1 accelerators).
//!   - **Ring 1 (`accel_vm/`)**: Strictly optional accelerators (`compute/`, `nat_fast`,
//!     `prim_cert`, `telescope`, `copies`, `scheduler` locality/parallel work-stealing)
//!     gated behind Cargo features (`accel-vm`, `compute-accel`, `prim-cert`).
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

#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::wildcard_enum_match_arm))]
#![cfg_attr(feature = "force-iter", allow(clippy::absurd_extreme_comparisons))]

#[cfg(all(
    feature = "minimal-tcb",
    any(feature = "accel-vm", feature = "compute-accel", feature = "prim-cert")
))]
compile_error!(
    "`minimal-tcb` cannot be combined with `accel-vm`, `compute-accel`, or `prim-cert`; pass `--no-default-features --features minimal-tcb`"
);

pub(crate) use flk_ir::arena;
pub(crate) use flk_ir::types;

/// Ring 1 optional performance accelerators (stubbed out under `--no-default-features --features minimal-tcb`).
pub(crate) mod accel_vm;
/// Ring 0 authoritative CIC Trusted Computing Base.
pub(crate) mod tcb_core;

pub use self::accel_vm::nat_fast;
pub use self::tcb_core::{decl, level};

#[allow(unused_imports)]
pub(crate) use self::accel_vm::{compute, copies, prim_cert, scheduler, telescope};
#[allow(unused_imports)]
pub(crate) use self::tcb_core::{
    capture, check, equality, error, eval, heap, index, inductive, infer, locals, nat, quot,
    reduce, replace,
};

#[doc(hidden)]
pub mod audit_support;
mod direct;
mod readback;
mod session;
mod source;
pub(crate) mod topo;
mod tx;
mod verify_cache;

#[cfg(test)]
mod eval_workspace_tests;
#[cfg(test)]
mod tests;

pub use self::direct::{
    check_direct_program, DirectAppWriter, DirectProgram, DirectProgramBuilder, DirectSlabWriter,
};
pub use self::readback::{format_level, pretty_print_expr, PrettyPrinter};
pub use self::session::{StreamingV2Session, V2Checkpoint, V2Session};
pub use self::tx::{LocalCtx, LocalCtxCheckpoint, LocalDecl, V2Transaction};
pub use self::verify_cache::{
    check_arena_v2, check_arena_v2_consuming, check_arena_v2_consuming_with_post_check,
    check_arena_v2_subset, check_arena_v2_subset_consuming_with_post_check, VERIFY_CACHES_COMPILED,
    VERIFY_CACHES_UNAVAILABLE_MSG,
};

/// Canonical compile-time feature profile string encoding every Ring 0 / Ring 1 feature flag
/// compiled into `flk-kernel`. Folded into `.olean` Merkle cache keys so binaries with different
/// verification configurations (e.g. `minimal-tcb` vs Ring 1 `accel-vm`, or `verify-caches`)
/// never share cache certificates.
pub const KERNEL_FEATURE_PROFILE: &str = concat!(
    "minimal-tcb=",
    cfg!(feature = "minimal-tcb"),
    ";accel-vm=",
    cfg!(feature = "accel-vm"),
    ";compute-accel=",
    cfg!(feature = "compute-accel"),
    ";prim-cert=",
    cfg!(feature = "prim-cert"),
    ";verify-caches=",
    cfg!(feature = "verify-caches"),
    ";force-iter=",
    cfg!(feature = "force-iter"),
    ";native-io=",
    cfg!(feature = "native-io"),
);

pub(crate) use self::check::Check;
#[cfg(test)]
pub(crate) use self::compute::SharedNaturals;
pub(crate) use self::error::{SmallArgs, V2Error, R};
#[cfg(test)]
pub(crate) use self::heap::MAX_CHECKED_BINDERS;
pub(crate) use self::heap::{Binding, Heap, Memo, Scope, Val, ValEntry};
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

/// Soft capacity thresholds leaving >= 2 Mi-entry headroom strictly below `DenseStorage`'s
/// maximum 75% grow threshold (`B31` -> 1.61B on 64-bit, `B25` -> 25.1M on 32-bit/`wasm32`)
/// so untrusted huge inputs decline cleanly before hitting max table capacity.
#[cfg(target_pointer_width = "64")]
pub(crate) const MAX_HEAP_VALS: usize = 1_500_000_000;
#[cfg(not(target_pointer_width = "64"))]
pub(crate) const MAX_HEAP_VALS: usize = 22_000_000;
const MAX_HEAP_ARGS: usize = (u32::MAX as usize) - (1 << 20);
#[cfg(target_pointer_width = "64")]
pub(crate) const MAX_HEAP_ENVS: usize = 1_500_000_000;
#[cfg(not(target_pointer_width = "64"))]
pub(crate) const MAX_HEAP_ENVS: usize = 22_000_000;
const MAX_CALL_ARITY: usize = 1 << 24;

/// Hard cap on native OS-stack recursion (`self.depth`) to prevent `SIGABRT` stack
/// overflow across mutually recursive subsystems even under default 1–8 MiB stacks.
#[cfg(debug_assertions)]
pub(crate) const MAX_NATIVE_OS_DEPTH: u32 = 128;
#[cfg(not(debug_assertions))]
pub(crate) const MAX_NATIVE_OS_DEPTH: u32 = 1024;

/// Hard semantic depth cap (even on heap-backed iteration) to guard pathological inputs.
pub(crate) const MAX_SEMANTIC_DEPTH: u32 = 65_536;
