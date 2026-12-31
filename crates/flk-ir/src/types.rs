//! Frozen Core Type Contract for `fast-lean-kernel`
//!
//! OWNER: Role 0 (Lead Architect).
//! DO NOT MODIFY without Role 0 approval! All parallel agents (Roles 1/2/3/5)
//! compile against these exact handles, 16-byte hot layout, and traits.

use rustc_hash::FxHashMap;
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

/// Zero-allocation view over a `Const` expression's universe level arguments backed directly by
/// `ExprStore::lists` (`&[u32]`).
#[derive(Clone, Copy, Debug)]
pub struct ConstLevels<'a>(&'a [u32]);

impl<'a> ConstLevels<'a> {
    pub const EMPTY: Self = Self(&[]);

    #[inline(always)]
    pub const fn from_u32_slice(slice: &'a [u32]) -> Self {
        Self(slice)
    }

    #[inline(always)]
    pub const fn as_u32_slice(self) -> &'a [u32] {
        self.0
    }

    #[inline(always)]
    pub const fn len(self) -> usize {
        self.0.len()
    }

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.0.is_empty()
    }

    #[inline(always)]
    pub fn get(self, idx: usize) -> Option<LevelId> {
        self.0.get(idx).copied().map(LevelId)
    }

    #[inline(always)]
    pub fn iter(self) -> impl ExactSizeIterator<Item = LevelId> + DoubleEndedIterator + 'a {
        self.0.iter().copied().map(LevelId)
    }

    #[inline]
    pub fn to_vec(self) -> Vec<LevelId> {
        self.0.iter().copied().map(LevelId).collect()
    }
}

impl PartialEq for ConstLevels<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

impl Eq for ConstLevels<'_> {}

impl PartialEq<[LevelId]> for ConstLevels<'_> {
    #[inline]
    fn eq(&self, other: &[LevelId]) -> bool {
        self.0.len() == other.len() && self.0.iter().zip(other.iter()).all(|(&a, b)| a == b.0)
    }
}

impl PartialEq<&[LevelId]> for ConstLevels<'_> {
    #[inline]
    fn eq(&self, other: &&[LevelId]) -> bool {
        *self == **other
    }
}

impl<const N: usize> PartialEq<[LevelId; N]> for ConstLevels<'_> {
    #[inline]
    fn eq(&self, other: &[LevelId; N]) -> bool {
        *self == other.as_slice()
    }
}

impl<const N: usize> PartialEq<&[LevelId; N]> for ConstLevels<'_> {
    #[inline]
    fn eq(&self, other: &&[LevelId; N]) -> bool {
        *self == other.as_slice()
    }
}

/// Exact watermarks for [`WideStore`] cold metadata rollback.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WideCheckpoint {
    pub lets_len: usize,
    pub binder_entries_len: usize,
    pub fvar_exprs_len: usize,
    pub overflow_loose_len: usize,
}

/// Cold metadata side tables paired with [`crate::src_ir::ExprStore`] inside `GlobalArena`
/// (never read on the Ring 0 / Ring 1 kernel hot path).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WideStore {
    /// 1-bit-per-let `NON_DEP_LET` bitset parallel to `ExprStore::lets`.
    pub let_non_dep_bits: Vec<u64>,
    /// Sorted `(expr_id, packed_binder)` for `TAG_LAM` / `TAG_PI`:
    /// - bit 31 == 0: inline `(name.0 << 2) | (info as u32)` for `name.0 < 2^29`
    /// - bit 31 == 1: `(packed & 0x7FFF_FFFF)` indexes `GlobalArena::cold_binders`.
    pub binder_entries: Vec<(u32, u32)>,
    /// Sorted `expr_id` strictly for expressions carrying `expr_flags::HAS_FVAR`.
    pub fvar_exprs: Vec<u32>,
    /// Sorted `(expr_id, loose_bvar_range)` strictly for expressions whose `uses_hi` has
    /// `HIGH_USE_HI_OVERFLOW` set (`BVar >= 61`), guaranteeing O(log K) / O(1) `loose_bvar_range`
    /// even on adversarial 65k-deep lambda chains (empty on virtually all real Lean corpora).
    pub overflow_loose: Vec<(u32, u16)>,
    /// Sparse map `mdata_expr_id -> (raw_inner_id, canonical_non_mdata_id)` for cold
    /// `get_expr` / snapshot round-trips while `ExprStore::nodes` remains 100% MData-free.
    pub mdata_aliases: FxHashMap<u32, (u32, u32)>,
    /// Lowest `expr_id` carrying `MData` (or `u32::MAX` if no `MData` exists).
    pub first_mdata_expr: u32,
    /// Strictly test-only overrides populated exclusively by `push_forged_expr_hot` /
    /// `tamper_expr_for_test` (always empty in production).
    pub tampered: FxHashMap<u32, ExprHot>,
}

impl Default for WideStore {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl WideStore {
    pub const BINDER_COLD_BIT: u32 = 1 << 31;
    pub const BINDER_INLINE_NAME_MAX: u32 = 1 << 29;

    #[inline]
    pub fn new() -> Self {
        Self {
            let_non_dep_bits: Vec::new(),
            binder_entries: Vec::new(),
            fvar_exprs: Vec::new(),
            overflow_loose: Vec::new(),
            mdata_aliases: FxHashMap::default(),
            first_mdata_expr: u32::MAX,
            tampered: FxHashMap::default(),
        }
    }

    pub fn with_expr_capacity(exprs_cap: usize) -> Self {
        Self {
            let_non_dep_bits: Vec::new(),
            binder_entries: Vec::with_capacity(exprs_cap / 6),
            fvar_exprs: Vec::new(),
            overflow_loose: Vec::new(),
            mdata_aliases: FxHashMap::default(),
            first_mdata_expr: u32::MAX,
            tampered: FxHashMap::default(),
        }
    }

    #[inline(always)]
    pub const fn has_mdata(&self) -> bool {
        self.first_mdata_expr != u32::MAX
    }

    #[inline(always)]
    pub fn record_mdata(&mut self, expr_id: u32) {
        if expr_id < self.first_mdata_expr {
            self.first_mdata_expr = expr_id;
        }
    }

    #[inline(always)]
    pub fn resolve_mdata(&self, id: u32) -> u32 {
        if self.mdata_aliases.is_empty() {
            id
        } else {
            self.mdata_aliases.get(&id).map_or(id, |&(_, canon)| canon)
        }
    }

    #[inline(always)]
    pub fn mark_let_non_dep(&mut self, let_idx: u32, non_dep: bool) {
        if non_dep {
            let word = (let_idx as usize) >> 6;
            if self.let_non_dep_bits.len() <= word {
                self.let_non_dep_bits.resize(word + 1, 0);
            }
            self.let_non_dep_bits[word] |= 1u64 << (let_idx & 63);
        }
    }

    #[inline(always)]
    pub fn let_is_non_dep(&self, let_idx: u32) -> bool {
        self.let_non_dep_bits
            .get((let_idx as usize) >> 6)
            .is_some_and(|&w| (w & (1u64 << (let_idx & 63))) != 0)
    }

    /// Clear `NON_DEP_LET` across all `LetE` nodes (used by exporter parity tests).
    pub fn clear_all_let_non_dep(&mut self) {
        self.let_non_dep_bits.clear();
        for e in self.tampered.values_mut() {
            if e.tag == ExprTag::LetE {
                e.flags &= !expr_flags::NON_DEP_LET;
            }
        }
    }

    #[inline(always)]
    pub fn encode_binder(binder: ColdBinder, cold_binders: &mut Vec<ColdBinder>) -> u32 {
        if binder.name.0 < Self::BINDER_INLINE_NAME_MAX {
            (binder.name.0 << 2) | (binder.info as u32)
        } else {
            let idx = u32::try_from(cold_binders.len()).expect("GlobalArena cold_binders overflow");
            assert!(
                idx < Self::BINDER_COLD_BIT,
                "GlobalArena cold_binders index exceeds 31-bit limit"
            );
            cold_binders.push(binder);
            Self::BINDER_COLD_BIT | idx
        }
    }

    #[inline(always)]
    pub fn decode_binder(packed: u32, cold_binders: &[ColdBinder]) -> ColdBinder {
        if (packed & Self::BINDER_COLD_BIT) == 0 {
            let info = match packed & 3 {
                0 => BinderInfo::Default,
                1 => BinderInfo::Implicit,
                2 => BinderInfo::StrictImplicit,
                _ => BinderInfo::InstImplicit,
            };
            ColdBinder {
                name: NameId(packed >> 2),
                info,
            }
        } else {
            cold_binders[(packed & !Self::BINDER_COLD_BIT) as usize]
        }
    }

    #[inline(always)]
    pub fn push_binder(
        &mut self,
        expr_id: u32,
        binder: ColdBinder,
        cold_binders: &mut Vec<ColdBinder>,
    ) {
        let packed = Self::encode_binder(binder, cold_binders);
        self.binder_entries.push((expr_id, packed));
    }

    #[inline]
    pub fn find_binder_index(&self, expr_id: u32) -> Option<u32> {
        self.binder_entries
            .binary_search_by_key(&expr_id, |&(eid, _)| eid)
            .ok()
            .map(|pos| pos as u32)
    }

    #[inline]
    pub fn find_binder(&self, expr_id: u32, cold_binders: &[ColdBinder]) -> Option<ColdBinder> {
        let pos = self
            .binder_entries
            .binary_search_by_key(&expr_id, |&(eid, _)| eid)
            .ok()?;
        Some(Self::decode_binder(
            self.binder_entries[pos].1,
            cold_binders,
        ))
    }

    #[inline]
    pub fn binder_at(&self, idx: u32, cold_binders: &[ColdBinder]) -> ColdBinder {
        Self::decode_binder(self.binder_entries[idx as usize].1, cold_binders)
    }

    #[inline(always)]
    pub fn has_fvar(&self, expr_id: u32) -> bool {
        !self.fvar_exprs.is_empty() && self.fvar_exprs.binary_search(&expr_id).is_ok()
    }

    #[inline(always)]
    pub fn find_overflow_loose(&self, expr_id: u32) -> Option<u16> {
        if let Some(&(last_id, last_v)) = self.overflow_loose.last() {
            if last_id == expr_id {
                return Some(last_v);
            }
            if expr_id > last_id {
                return None;
            }
        } else {
            return None;
        }
        self.overflow_loose
            .binary_search_by_key(&expr_id, |&(eid, _)| eid)
            .ok()
            .map(|pos| self.overflow_loose[pos].1)
    }

    #[inline]
    pub fn checkpoint(&self, lets_len: usize) -> WideCheckpoint {
        WideCheckpoint {
            lets_len,
            binder_entries_len: self.binder_entries.len(),
            fvar_exprs_len: self.fvar_exprs.len(),
            overflow_loose_len: self.overflow_loose.len(),
        }
    }

    pub fn assert_checkpoint_valid(&self, ckpt: WideCheckpoint) {
        assert!(ckpt.binder_entries_len <= self.binder_entries.len());
        assert!(ckpt.fvar_exprs_len <= self.fvar_exprs.len());
        assert!(ckpt.overflow_loose_len <= self.overflow_loose.len());
    }

    pub fn rollback(&mut self, ckpt: WideCheckpoint, exprs_len: usize) {
        let words = ckpt.lets_len.div_ceil(64);
        if self.let_non_dep_bits.len() > words {
            self.let_non_dep_bits.truncate(words);
        }
        let rem = ckpt.lets_len & 63;
        if rem != 0 && self.let_non_dep_bits.len() == words {
            if let Some(last) = self.let_non_dep_bits.last_mut() {
                *last &= (1u64 << rem) - 1;
            }
        }
        self.binder_entries.truncate(ckpt.binder_entries_len);
        self.fvar_exprs.truncate(ckpt.fvar_exprs_len);
        self.overflow_loose.truncate(ckpt.overflow_loose_len);
        if !self.mdata_aliases.is_empty() {
            self.mdata_aliases.retain(|&k, _| (k as usize) < exprs_len);
            if self.mdata_aliases.is_empty() {
                if self.mdata_aliases.capacity() > 4_096 {
                    self.mdata_aliases = FxHashMap::default();
                }
            } else if self.mdata_aliases.capacity()
                > self
                    .mdata_aliases
                    .len()
                    .saturating_add(self.mdata_aliases.len() / 2)
                    .saturating_add(4_096)
            {
                self.mdata_aliases
                    .shrink_to(self.mdata_aliases.len() + self.mdata_aliases.len() / 4 + 1_024);
            }
        }
        if !self.tampered.is_empty() {
            self.tampered.retain(|&k, _| (k as usize) < exprs_len);
        }
        if (self.first_mdata_expr as usize) >= exprs_len {
            self.first_mdata_expr = u32::MAX;
        }

        #[inline]
        fn maybe_shrink<T>(v: &mut Vec<T>, base_len: usize, slack: usize) {
            let max_cap = base_len.saturating_add(base_len / 2).saturating_add(slack);
            if v.capacity() > max_cap {
                let target = base_len.saturating_add(base_len / 4).saturating_add(slack);
                v.shrink_to(target);
            }
        }

        maybe_shrink(&mut self.let_non_dep_bits, words, 1_024);
        maybe_shrink(&mut self.binder_entries, ckpt.binder_entries_len, 16_384);
        maybe_shrink(&mut self.fvar_exprs, ckpt.fvar_exprs_len, 1_024);
        maybe_shrink(&mut self.overflow_loose, ckpt.overflow_loose_len, 1_024);
    }

    pub fn shrink_excess_capacity(&mut self) {
        #[inline]
        fn shrink_vec<T>(v: &mut Vec<T>) {
            let slack = (v.len() / 8).max(1024);
            if v.capacity() > v.len().saturating_add(slack) {
                v.shrink_to_fit();
            }
        }
        shrink_vec(&mut self.let_non_dep_bits);
        shrink_vec(&mut self.binder_entries);
        shrink_vec(&mut self.fvar_exprs);
        shrink_vec(&mut self.overflow_loose);
    }

    /// Append `src_bits` (`src_let_count` bits) at bit offset `base_let` into `self.let_non_dep_bits`.
    pub fn append_let_non_dep_bits(&mut self, base_let: usize, src_bits: &[u64]) {
        if src_bits.is_empty() {
            return;
        }
        for (wi, &word) in src_bits.iter().enumerate() {
            if word == 0 {
                continue;
            }
            let mut w = word;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let dst_bit = base_let + wi * 64 + tz;
                let dst_word = dst_bit >> 6;
                if self.let_non_dep_bits.len() <= dst_word {
                    self.let_non_dep_bits.resize(dst_word + 1, 0);
                }
                self.let_non_dep_bits[dst_word] |= 1u64 << (dst_bit & 63);
                w &= w - 1;
            }
        }
    }
}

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
