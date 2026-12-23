//! Frozen Core Type Contract for `fast-lean-kernel`
//!
//! OWNER: Role 0 (Lead Architect).
//! DO NOT MODIFY without Role 0 approval! All parallel agents (Roles 1/2/3/5)
//! compile against these exact handles, 16-byte hot layout, and traits.

use std::fmt;

/// Compact 32-bit interned handle for hierarchical Lean `Name`.
/// `NameId(0)` is always `Name::Anonymous`.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd, Debug, Default)]
#[repr(transparent)]
pub struct NameId(pub u32);

impl NameId {
    pub const ANONYMOUS: Self = Self(0);
}

/// Compact 32-bit interned handle for Universe `Level`.
/// `LevelId(0)` is always `Level::Zero`.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd, Debug, Default)]
#[repr(transparent)]
pub struct LevelId(pub u32);

impl LevelId {
    pub const ZERO: Self = Self(0);
}

/// Compact 32-bit interned handle for `Expr` in Tier-1 Global Arena.
/// Bit 31 (`0x8000_0000`) is reserved to distinguish thread-local scratch IDs if needed.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd, Debug, Default)]
#[repr(transparent)]
pub struct ExprId(pub u32);

impl ExprId {
    pub const INVALID: Self = Self(u32::MAX);
}

/// Declaration sequence ID (monotonically increasing in environment order).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd, Debug, Default)]
#[repr(transparent)]
pub struct DeclId(pub u32);

/// Unique local free-variable identifier allocated monotonically by `LocalCtx`.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd, Debug, Default)]
#[repr(transparent)]
pub struct FVarId(pub u32);

/// Worker-local hash-consed NbE Value handle.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd, Debug, Default)]
#[repr(transparent)]
pub struct ValId(pub u32);

/// Worker-local hash-consed NbE Environment handle.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd, Debug, Default)]
#[repr(transparent)]
pub struct EnvId(pub u32);

/// Worker-local hash-consed NbE Application Spine handle.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd, Debug, Default)]
#[repr(transparent)]
pub struct SpineId(pub u32);

/// Lean hierarchical Name node.
#[derive(Clone, Eq, PartialEq, Hash, Debug)]
pub enum NameNode {
    Anonymous,
    Str { parent: NameId, s: Box<str> },
    Num { parent: NameId, n: u64 },
}

/// Universe Level node.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum LevelNode {
    Zero,
    Succ(LevelId),
    Max(LevelId, LevelId),
    IMax(LevelId, LevelId),
    Param(NameId),
}

/// Compact 1-byte expression discriminant.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
#[repr(u8)]
pub enum ExprTag {
    BVar = 0,
    Sort = 1,
    Const = 2,
    App = 3,
    Lam = 4,
    ForallE = 5,
    LetE = 6,
    LitNat = 7,
    LitStr = 8,
    Proj = 9,
    MData = 10,
    FVar = 11,
    LitBytes = 12,
}

/// Per-inductive feature flags introduced by `lean4export` 3.2.0 (Lean v4.38, PR #16595).
pub mod ind_flags {
    /// Set iff explicit 3.2.0 per-inductive feature flags were provided (as opposed to 3.1.0).
    pub const HAS_EXPLICIT_V320: u8 = 1 << 0;
    pub const IS_IMPREDICATIVE: u8 = 1 << 1;
    pub const IS_K: u8 = 1 << 2;
    pub const HAS_PROJECTIONS: u8 = 1 << 3;
    pub const HAS_ETA: u8 = 1 << 4;
    pub const HAS_LARGE_ELIM: u8 = 1 << 5;
}

/// Bitflags packed into `ExprHot::flags`.
pub mod expr_flags {
    pub const HAS_FVAR: u8 = 1 << 0;
    pub const HAS_LEVEL_PARAM: u8 = 1 << 1;
    pub const NON_DEP_LET: u8 = 1 << 2;
}

/// Binder info (stored strictly in cold table, NEVER hashed into alpha-equivalence!).
#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug, Default)]
#[repr(u8)]
pub enum BinderInfo {
    #[default]
    Default = 0,
    Implicit = 1,
    StrictImplicit = 2,
    InstImplicit = 3,
}

/// Cache-aligned 16-byte hot expression node (4 nodes per 64B cache line!).
///
/// Field encoding by `tag`:
/// - `BVar`:    `a = de_bruijn_index`
/// - `Sort`:    `a = LevelId.0`
/// - `Const`:   `a = NameId.0`, `b = level_slice_start`, `c = level_slice_len`
/// - `App`:     `a = fn ExprId.0`, `b = arg ExprId.0`
/// - `Lam`:     `a = domain_ty ExprId.0`, `b = body ExprId.0`, `c = cold_binder_idx`
/// - `ForallE`: `a = domain_ty ExprId.0`, `b = body ExprId.0`, `c = cold_binder_idx`
/// - `LetE`:    `a = ty ExprId.0`, `b = value ExprId.0`, `c = body ExprId.0` (nonDep in flags)
/// - `LitNat`:  `a = low32`, `b = high32` (if `c == 0` inline u64; else `c - 1` = cold BigNat idx)
/// - `LitStr`:  `a = cold_str_idx`
/// - `LitBytes`:`a = cold_bytes_idx`
/// - `Proj`:    `a = struct_name NameId.0`, `b = field_idx`, `c = struct_expr ExprId.0`
/// - `MData`:   `a = inner ExprId.0` (transparent to kernel!)
/// - `FVar`:    `a = FVarId.0` (kernel-internal local free variable, `flags |= HAS_FVAR`)
#[derive(Copy, Clone, Eq, PartialEq, Debug)]
#[repr(C)]
pub struct ExprHot {
    pub tag: ExprTag,
    pub flags: u8,
    /// `loose_bvar_range`: 0 means closed (no loose bvars); `u16::MAX` saturates.
    pub loose_bvar_range: u16,
    pub a: u32,
    pub b: u32,
    pub c: u32,
}

// Compile-time guarantee: 16 bytes exact = 4 ExprHot per 64B cache line.
const _: () = assert!(std::mem::size_of::<ExprHot>() == 16);

#[derive(Copy, Clone, Eq, PartialEq, Debug)]
pub struct ColdBinder {
    pub name: NameId,
    pub info: BinderInfo,
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum ReducibilityHints {
    Opaque,
    Abbrev,
    Regular(u32),
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum DefinitionSafety {
    Unsafe,
    Safe,
    Partial,
}

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub enum QuotKind {
    Type,
    Ctor,
    Lift,
    Ind,
}

#[derive(Clone, Debug)]
pub struct RecursorRule {
    pub ctor: NameId,
    pub nfields: u32,
    pub rhs: ExprId,
}

#[derive(Clone, Debug)]
pub struct InductiveInfo {
    pub name: NameId,
    pub level_params: Box<[NameId]>,
    pub ty: ExprId,
    pub num_params: u32,
    pub num_indices: u32,
    pub all: Box<[NameId]>,
    pub ctors: Box<[NameId]>,
    pub num_nested: u32,
    pub is_rec: bool,
    pub is_unsafe: bool,
    pub is_reflexive: bool,
}

#[derive(Clone, Debug)]
pub struct ConstructorInfo {
    pub name: NameId,
    pub level_params: Box<[NameId]>,
    pub ty: ExprId,
    pub indep_ind: NameId,
    pub cidx: u32,
    pub num_params: u32,
    pub num_fields: u32,
    pub is_unsafe: bool,
}

#[derive(Clone, Debug)]
pub struct RecursorInfo {
    pub name: NameId,
    pub level_params: Box<[NameId]>,
    pub ty: ExprId,
    pub all: Box<[NameId]>,
    pub num_params: u32,
    pub num_indices: u32,
    pub num_motives: u32,
    pub num_minors: u32,
    pub rules: Box<[RecursorRule]>,
    pub k: bool,
    pub is_unsafe: bool,
}

/// Unified kernel declaration representation consumed from either NDJSON or `.olean`.
#[derive(Clone, Debug)]
pub enum Decl {
    Axiom {
        name: NameId,
        level_params: Box<[NameId]>,
        ty: ExprId,
        is_unsafe: bool,
    },
    Definition {
        name: NameId,
        level_params: Box<[NameId]>,
        ty: ExprId,
        val: ExprId,
        hints: ReducibilityHints,
        safety: DefinitionSafety,
        all: Box<[NameId]>,
    },
    Theorem {
        name: NameId,
        level_params: Box<[NameId]>,
        ty: ExprId,
        val: ExprId,
        all: Box<[NameId]>,
    },
    Opaque {
        name: NameId,
        level_params: Box<[NameId]>,
        ty: ExprId,
        val: ExprId,
        is_unsafe: bool,
        all: Box<[NameId]>,
    },
    Quot {
        name: NameId,
        level_params: Box<[NameId]>,
        ty: ExprId,
        kind: QuotKind,
    },
    Inductive(InductiveInfo),
    Constructor(ConstructorInfo),
    Recursor(RecursorInfo),
}

impl Decl {
    pub fn name(&self) -> NameId {
        match self {
            Decl::Axiom { name, .. }
            | Decl::Definition { name, .. }
            | Decl::Theorem { name, .. }
            | Decl::Opaque { name, .. }
            | Decl::Quot { name, .. } => *name,
            Decl::Inductive(i) => i.name,
            Decl::Constructor(c) => c.name,
            Decl::Recursor(r) => r.name,
        }
    }
}

/// Structured Kernel error (maps strictly to exit code 1 = Rejected).
#[derive(Clone, Debug)]
pub struct KernelError {
    pub code: &'static str,
    pub detail: String,
}

impl KernelError {
    pub fn new(code: &'static str, detail: impl Into<String>) -> Self {
        Self {
            code,
            detail: detail.into(),
        }
    }
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {}", self.code, self.detail)
    }
}

impl std::error::Error for KernelError {}

/// Arena Exit Code Contract:
/// - `Accepted` => exit 0
/// - `Rejected` => exit 1
/// - `Declined` => exit 2 (unsupported axiom / unsafe / unimplemented feature)
#[derive(Clone, Debug)]
pub enum KernelOutcome {
    Accepted,
    Rejected(KernelError),
    Declined(String),
}
