//! Re-exports of unified hot expression IR (`flk_ir::src_ir`) plus kernel `by_name` sentinels.

#[cfg(feature = "accel-vm")]
pub(crate) use flk_ir::src_ir::TAG_INVALID;
pub(crate) use flk_ir::src_ir::{
    uses_bvar, uses_under_binder, ExprStore, List, Lists, ListsCheckpoint, Name, PagedHighUses,
    SrcNode, BVAR_MASK, E, HIGH_USE, HIGH_USE_HI_OVERFLOW, LOW_USE_MASK, MAX_28BIT, NAT_COLD_BIG,
    NAT_INLINE_U32, NAT_TABLE_U64, OPEN_LEVELS, TAG_APP, TAG_BVAR, TAG_BYTES, TAG_CONST, TAG_FVAR,
    TAG_LAM, TAG_LET, TAG_NAT, TAG_PI, TAG_PROJ, TAG_SORT, TAG_STR,
};

const A_MASK: u32 = (1 << 28) - 1;

/// Crate-local 8-byte hot source expression wrapper.
///
/// Kept local to `flk-kernel` alongside `SrcNodeExt::expr()` so `rustc` does not split
/// `(a_tag, b)` into two 32-bit loads via cross-crate MIR SROA before LLVM coalescing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SrcExpr(pub(crate) u64);

const _: () = assert!(std::mem::size_of::<SrcExpr>() == 8);

impl SrcExpr {
    #[inline(always)]
    pub(crate) const fn new(tag: u32, a: u32, b: u32) -> Self {
        Self((((tag << 28) | (a & A_MASK)) as u64) | ((b as u64) << 32))
    }

    #[inline(always)]
    pub(crate) const fn raw(self) -> u64 {
        self.0
    }

    #[inline(always)]
    pub(crate) const fn tag(self) -> u32 {
        (self.0 as u32) >> 28
    }

    #[inline(always)]
    pub(crate) const fn a(self) -> u32 {
        (self.0 as u32) & A_MASK
    }

    #[inline(always)]
    pub(crate) const fn b(self) -> u32 {
        (self.0 >> 32) as u32
    }
}

pub(crate) trait SrcNodeExt {
    fn expr(self) -> SrcExpr;
}

impl SrcNodeExt for SrcNode {
    #[inline(always)]
    fn expr(self) -> SrcExpr {
        SrcExpr((self.a_tag as u64) | ((self.b as u64) << 32))
    }
}

/// High bit in `by_name` denoting a compiler-generated partial definition stored in
/// `OwnedProgram::compiler_partials[raw & !PARTIAL_BIT]`.
pub(crate) const PARTIAL_BIT: u32 = 1 << 31;
/// Sentinel in `by_name` denoting a duplicate-checked unsafe declaration skipped under
/// `CheckPolicy::OleanLibrary` (invisible to all verification passes).
pub(crate) const SKIPPED_UNSAFE: u32 = u32::MAX - 1;
/// Sentinel in `by_name` denoting a `DefinitionSafety::Partial` declaration omitted from
/// subset `OwnedProgram`s (`from_arena_subset`) without adding a `compiler_partials` entry.
/// Preserves the invariant that any `(raw & PARTIAL_BIT) != 0` slot outside `{u32::MAX,
/// SKIPPED_UNSAFE, SKIPPED_PARTIAL}` holds a valid `compiler_partials` index.
pub(crate) const SKIPPED_PARTIAL: u32 = u32::MAX - 2;
