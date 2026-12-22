//! Compact hot/cold `ProgramView` adapter over `GlobalArena`.
//!
//! - **Hot view**: 8-byte `SrcExpr(u32, u32)` nodes (8 per 64B cache line),
//!   transparent `MData` dereferencing, zero-copy `&[u16]` `uses` bitmask,
//!   deduplicated flat `Lists`, and dense `by_name: Vec<u32>` table.
//! - **Cold view**: Retains `&'a GlobalArena` untouched so binder names,
//!   `BinderInfo`, `MData`, and hierarchical `NameNode`s remain available for
//!   diagnostics, LSP, and future elaborator integration.

use std::borrow::Cow;
use std::ops::Deref;

use num_bigint::BigUint;
use rustc_hash::{FxHashMap, FxHashSet};

use super::direct::DirectCold;
use super::index::{fold, mix, Index};
use super::readback::{cold_binder_prefix, format_name};
use super::{V2Error, R};
use crate::arena::intern::{expr_uses, GlobalArena, WellKnownNames};
use crate::decl::expr_has_loose_bvar_exact;
use crate::types::{
    expr_flags, BinderInfo, Decl, DeclId, DefinitionSafety, ExprId, ExprTag, LevelNode, NameId,
    NameNode, QuotKind, ReducibilityHints,
};
use crate::CheckPolicy;

pub(crate) type E = u32;
pub(crate) type Name = u32;
pub(crate) type List = u32;

/// High bit in `by_name` denoting a compiler-generated partial definition stored in
/// `OwnedProgram::compiler_partials[raw & !PARTIAL_BIT]`.
pub(crate) const PARTIAL_BIT: u32 = 1 << 31;
/// Sentinel in `by_name` denoting a duplicate-checked unsafe declaration skipped under
/// `CheckPolicy::OleanLibrary` (invisible to all verification passes).
pub(crate) const SKIPPED_UNSAFE: u32 = u32::MAX - 1;

pub(crate) const TAG_BVAR: u32 = 0;
pub(crate) const TAG_SORT: u32 = 1;
pub(crate) const TAG_CONST: u32 = 2;
pub(crate) const TAG_APP: u32 = 3;
pub(crate) const TAG_LAM: u32 = 4;
pub(crate) const TAG_PI: u32 = 5;
pub(crate) const TAG_LET: u32 = 6;
pub(crate) const TAG_NAT: u32 = 7;
pub(crate) const TAG_STR: u32 = 8;
pub(crate) const TAG_PROJ: u32 = 9;
pub(crate) const TAG_FVAR: u32 = 10;
pub(crate) const TAG_INVALID: u32 = 15;

pub(crate) const NAT_INLINE_U32: u32 = 0;
pub(crate) const NAT_TABLE_U64: u32 = 1;
pub(crate) const NAT_COLD_BIG: u32 = 2;

pub(crate) const MAX_28BIT: usize = 1 << 28;
const A_MASK: u32 = (1 << 28) - 1;

pub(crate) const HIGH_USE: u16 = expr_uses::HIGH;
pub(crate) const OPEN_LEVELS: u16 = expr_uses::OPEN_LEVELS;
pub(crate) const BVAR_MASK: u16 = expr_uses::LOW_MASK | expr_uses::HIGH;

/// Compact 8-byte hot source expression node (packed in a single `u64` so
/// `OwnedProgram::exprs: Vec<u64>` allocates via OS demand-zero CoW pages).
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
    pub(crate) const fn from_raw(raw: u64) -> Self {
        Self(raw)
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

/// Bit 31 of `List` marks an inline 1-element slice `&[id & !SINGLETON_BIT]` stored in
/// `Lists::singletons`, bypassing `Lists::index` hashing and rollback entirely.
const SINGLETON_BIT: u32 = 1 << 31;
/// Upper bound for direct singleton list encoding (`1M` covers all `LevelId`s and most `NameId`s).
const SINGLETON_CAP: usize = 1 << 20;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ListsCheckpoint {
    items_len: usize,
    spans_len: usize,
}

/// Deduplicated flat pool of `u32` slices (used for universe parameter/argument lists).
/// - List ID `0` is always `&[]`.
/// - List ID `SINGLETON_BIT | x` (for `x < SINGLETON_CAP`) encodes `&[x]` with zero hashing.
/// - List IDs `1..SINGLETON_BIT` index into `(spans, items)` deduplicated by `index`.
#[derive(Default)]
pub(crate) struct Lists {
    items: Vec<u32>,
    spans: Vec<(u32, u32)>,
    singletons: Vec<u32>,
    index: Index,
}

impl Lists {
    pub(crate) fn new() -> Self {
        let mut s = Self::default();
        s.spans.push((0, 0));
        s
    }

    pub(crate) fn with_singletons(count: usize) -> Self {
        let mut s = Self::new();
        s.ensure_singletons(count);
        s
    }

    #[inline]
    pub(crate) fn ensure_singletons(&mut self, count: usize) {
        let target = count.min(SINGLETON_CAP);
        if self.singletons.len() < target {
            let old = self.singletons.len() as u32;
            self.singletons.reserve(target - self.singletons.len());
            for i in old..target as u32 {
                self.singletons.push(i);
            }
        }
    }

    #[inline(always)]
    pub(crate) fn get(&self, id: List) -> &[u32] {
        if (id & SINGLETON_BIT) != 0 {
            let x = (id & !SINGLETON_BIT) as usize;
            return &self.singletons[x..x + 1];
        }
        let (start, len) = self.spans[id as usize];
        &self.items[start as usize..][..len as usize]
    }

    #[inline]
    fn hash_slice(slice: &[u32]) -> u32 {
        let mut h = slice.len() as u32;
        for &x in slice {
            h = fold(h, x);
        }
        mix(h, slice.len() as u32)
    }

    #[inline]
    pub(crate) fn intern(&mut self, slice: &[u32]) -> List {
        if slice.is_empty() {
            return 0;
        }
        if slice.len() == 1 && (slice[0] as usize) < SINGLETON_CAP {
            let x = slice[0] as usize;
            if x >= self.singletons.len() {
                self.ensure_singletons(x + 1);
            }
            return SINGLETON_BIT | slice[0];
        }
        let hash = Self::hash_slice(slice);
        let items = &self.items;
        let spans = &self.spans;
        let next_id = spans.len();
        if let Some(existing) = self.index.register(next_id, hash, |id| {
            let (st, ln) = spans[id];
            &items[st as usize..][..ln as usize] == slice
        }) {
            return existing;
        }
        let start = u32::try_from(self.items.len()).expect("Lists item overflow");
        let len = u32::try_from(slice.len()).expect("Lists slice overflow");
        self.items.extend_from_slice(slice);
        self.spans.push((start, len));
        next_id as List
    }

    pub(crate) fn checkpoint(&self) -> ListsCheckpoint {
        ListsCheckpoint {
            items_len: self.items.len(),
            spans_len: self.spans.len(),
        }
    }

    /// O(delta_lists) rollback using backward-shift deletion on `Index`.
    pub(crate) fn rollback(&mut self, ckpt: ListsCheckpoint) {
        if self.spans.len() <= ckpt.spans_len {
            return;
        }
        for id in (ckpt.spans_len..self.spans.len()).rev() {
            let (st, ln) = self.spans[id];
            let slice = &self.items[st as usize..][..ln as usize];
            let hash = Self::hash_slice(slice);
            self.index.remove(id, hash);
        }
        self.items.truncate(ckpt.items_len);
        self.spans.truncate(ckpt.spans_len);
        if self.items.capacity()
            > self
                .items
                .len()
                .saturating_add(self.items.len() / 2)
                .saturating_add(16_384)
        {
            self.items
                .shrink_to(self.items.len() + self.items.len() / 4 + 4_096);
        }
        if self.spans.capacity()
            > self
                .spans
                .len()
                .saturating_add(self.spans.len() / 2)
                .saturating_add(4_096)
        {
            self.spans
                .shrink_to(self.spans.len() + self.spans.len() / 4 + 1_024);
        }
    }

    /// Release dedup index storage and excess tail slack once read-only.
    pub(crate) fn freeze(&mut self) {
        self.index.drop_storage();
        self.items.shrink_to_fit();
        self.spans.shrink_to_fit();
    }

    /// Clear all interned lists in-place while preserving moderate reusable capacity.
    pub(crate) fn clear(&mut self) {
        self.items.clear();
        if self.items.capacity() > 65_536 {
            self.items.shrink_to(4_096);
        }
        self.spans.clear();
        if self.spans.capacity() > 16_384 {
            self.spans.shrink_to(1_024);
        }
        self.spans.push((0, 0));
        self.index.clear_and_shrink(32_768);
        if self.singletons.capacity() > 65_536 {
            self.singletons.truncate(4_096);
            self.singletons.shrink_to(4_096);
        }
    }
}

/// Pre-classified single-step `delta()` fast-path template for `DeclKind::Def`, computed
/// once at `OwnedProgram` / `DirectProgramBuilder` build time so `delta()` skips `root()`,
/// `TAG_LAM` peeling, `Binding` / `Heap::eids` allocation, and `ValueCache` pollution.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct DefFast {
    /// - Bits `30..32`: kind (`0 = None`, `1 = Proj1`, `2 = RetArg`, `3 = BinderFree`)
    /// - Bit `29`: `open_levels` (`uses[body_e] & OPEN_LEVELS != 0` for fast kinds)
    /// - Bits `16..29`: `arity` (`0..=8191`, number of leading `TAG_LAM`s)
    /// - Bits `0..16`: `arg_idx` (argument index `0..arity` for `Proj1`/`RetArg`)
    meta: u32,
    /// `proj_idx` into `projs` for `Proj1`, or `body_e: E` for `BinderFree`.
    payload: u32,
}

const _: () = assert!(std::mem::size_of::<DefFast>() == 8);

impl DefFast {
    pub(crate) const NONE: Self = Self {
        meta: 0,
        payload: 0,
    };
    pub(crate) const KIND_NONE: u32 = 0;
    pub(crate) const KIND_PROJ1: u32 = 1;
    pub(crate) const KIND_RET_ARG: u32 = 2;
    pub(crate) const KIND_BINDER_FREE: u32 = 3;
    const OPEN_BIT: u32 = 1 << 29;

    #[inline(always)]
    pub(crate) const fn kind(self) -> u32 {
        self.meta >> 30
    }

    #[inline(always)]
    pub(crate) const fn open_levels(self) -> bool {
        (self.meta & Self::OPEN_BIT) != 0
    }

    #[inline(always)]
    pub(crate) const fn arity(self) -> usize {
        ((self.meta >> 16) & 0x1fff) as usize
    }

    #[inline(always)]
    pub(crate) const fn arg_idx(self) -> usize {
        (self.meta & 0xffff) as usize
    }

    #[inline(always)]
    pub(crate) const fn payload(self) -> u32 {
        self.payload
    }

    #[inline]
    const fn proj1(arity: u16, arg_idx: u16, proj_idx: u32) -> Self {
        Self {
            meta: (Self::KIND_PROJ1 << 30) | ((arity as u32) << 16) | (arg_idx as u32),
            payload: proj_idx,
        }
    }

    #[inline]
    const fn ret_arg(arity: u16, arg_idx: u16) -> Self {
        Self {
            meta: (Self::KIND_RET_ARG << 30) | ((arity as u32) << 16) | (arg_idx as u32),
            payload: 0,
        }
    }

    #[inline]
    const fn binder_free(arity: u16, body: E, open_levels: bool) -> Self {
        let open = if open_levels { Self::OPEN_BIT } else { 0 };
        Self {
            meta: (Self::KIND_BINDER_FREE << 30) | open | ((arity as u32) << 16),
            payload: body,
        }
    }
}

fn is_def_body_binder_free(
    exprs: &[u64],
    uses: &[u16],
    e: E,
    arity: usize,
    depth: u8,
    fuel: &mut u8,
) -> bool {
    if *fuel == 0 {
        return false;
    }
    *fuel -= 1;
    let Some(&u) = uses.get(e as usize) else {
        return false;
    };
    if (u & BVAR_MASK) == 0 {
        return true;
    }
    let Some(&raw) = exprs.get(e as usize) else {
        return false;
    };
    let node = SrcExpr::from_raw(raw);
    match node.tag() {
        TAG_BVAR => (node.b() as usize) < arity,
        TAG_PROJ => {
            depth > 0 && is_def_body_binder_free(exprs, uses, node.b(), arity, depth - 1, fuel)
        }
        TAG_APP => {
            if depth == 0 {
                return false;
            }
            let mut cur = node;
            loop {
                if !is_def_body_binder_free(exprs, uses, cur.b(), arity, depth - 1, fuel) {
                    return false;
                }
                let next_e = cur.a();
                let Some(&nu) = uses.get(next_e as usize) else {
                    return false;
                };
                if (nu & BVAR_MASK) == 0 {
                    return true;
                }
                let Some(&nraw) = exprs.get(next_e as usize) else {
                    return false;
                };
                let next = SrcExpr::from_raw(nraw);
                if next.tag() == TAG_APP {
                    if *fuel == 0 {
                        return false;
                    }
                    *fuel -= 1;
                    cur = next;
                    continue;
                }
                return is_def_body_binder_free(exprs, uses, next_e, arity, depth - 1, fuel);
            }
        }
        _ => false,
    }
}

/// Classify a `Def` RHS once at build time into a zero-overhead `DefFast` template.
pub(crate) fn classify_def_fast(exprs: &[u64], uses: &[u16], rhs: E) -> DefFast {
    const MAX_ARITY: usize = 8191;
    let mut body_e = rhs;
    let mut arity = 0usize;
    while arity < MAX_ARITY {
        let Some(&raw) = exprs.get(body_e as usize) else {
            return DefFast::NONE;
        };
        let node = SrcExpr::from_raw(raw);
        if node.tag() != TAG_LAM {
            break;
        }
        body_e = node.b();
        arity += 1;
    }
    if arity == 0 {
        return DefFast::NONE;
    }
    let Some(&raw) = exprs.get(body_e as usize) else {
        return DefFast::NONE;
    };
    let node = SrcExpr::from_raw(raw);
    if node.tag() == TAG_BVAR {
        let idx = node.b() as usize;
        if idx < arity {
            return DefFast::ret_arg(arity as u16, (arity - 1 - idx) as u16);
        }
        return DefFast::NONE;
    }
    if node.tag() == TAG_PROJ {
        if let Some(&iraw) = exprs.get(node.b() as usize) {
            let inner = SrcExpr::from_raw(iraw);
            if inner.tag() == TAG_BVAR {
                let idx = inner.b() as usize;
                if idx < arity {
                    return DefFast::proj1(arity as u16, (arity - 1 - idx) as u16, node.a());
                }
            }
        }
    }
    let Some(&bu) = uses.get(body_e as usize) else {
        return DefFast::NONE;
    };
    let open_levels = (bu & OPEN_LEVELS) != 0;
    let mut fuel = 32u8;
    if is_def_body_binder_free(exprs, uses, body_e, arity, 10, &mut fuel) {
        return DefFast::binder_free(arity as u16, body_e, open_levels);
    }
    DefFast::NONE
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum DeclKind {
    Axiom,
    Def { rhs: E, height: u32, fast: DefFast },
    Thm(E),
    Opaque(E),
    Quot(QuotKind),
    Ind(u32),
    Ctor(u32),
    Rec(u32),
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DeclEntry {
    pub(crate) name: Name,
    pub(crate) params: List,
    pub(crate) ty: E,
    pub(crate) kind: DeclKind,
    pub(crate) group: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct IndEntry {
    pub(crate) params: u32,
    pub(crate) indices: u32,
    pub(crate) nested: u32,
    pub(crate) rec: bool,
    pub(crate) reflexive: bool,
    /// True iff `ty` is syntactically `∀ (params + indices binders), Sort(0)`.
    pub(crate) returns_prop: bool,
    /// True iff `ty` is syntactically `∀ (params + indices binders), Sort(l)` with `l` syntactically non-zero.
    pub(crate) returns_type: bool,
    pub(crate) ctors: Box<[Name]>,
    pub(crate) all: Box<[Name]>,
}

pub(crate) fn level_syntactically_nonzero(levels: &[LevelNode], l: u32, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    match levels.get(l as usize).copied() {
        Some(LevelNode::Succ(_)) => true,
        Some(LevelNode::Max(a, b)) => {
            level_syntactically_nonzero(levels, a.0, depth + 1)
                || level_syntactically_nonzero(levels, b.0, depth + 1)
        }
        Some(LevelNode::IMax(_, b)) => level_syntactically_nonzero(levels, b.0, depth + 1),
        Some(LevelNode::Zero | LevelNode::Param(_)) | None => false,
    }
}

/// Classify whether an inductive family type `ty` syntactically ends in `Sort(0)` (`returns_prop`)
/// or a syntactically non-zero `Sort(l)` (`returns_type`) after peeling exact `expected_pis`
/// (`num_params + num_indices`) `Pi` binders. Conservative: returns `(false, false)` otherwise.
pub(crate) fn classify_ind_sort(
    exprs: &[u64],
    levels: &[LevelNode],
    mut e: E,
    expected_pis: u32,
) -> (bool, bool) {
    let mut n_pis = 0u32;
    while n_pis < expected_pis {
        let Some(&raw) = exprs.get(e as usize) else {
            return (false, false);
        };
        let node = SrcExpr::from_raw(raw);
        if node.tag() != TAG_PI {
            return (false, false);
        }
        e = node.b();
        n_pis += 1;
    }
    let Some(&raw) = exprs.get(e as usize) else {
        return (false, false);
    };
    let node = SrcExpr::from_raw(raw);
    if node.tag() != TAG_SORT {
        return (false, false);
    }
    let lvl = node.b();
    let returns_prop = matches!(levels.get(lvl as usize), Some(LevelNode::Zero));
    let returns_type = !returns_prop && level_syntactically_nonzero(levels, lvl, 0);
    (returns_prop, returns_type)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct CtorEntry {
    pub(crate) induct: Name,
    pub(crate) idx: u32,
    pub(crate) params: u32,
    pub(crate) fields: u32,
}

/// 1-byte per-`Name` declaration class flags for O(1) L1-cache fast paths in
/// `delta_height`, `structure`, `proof_argument`, `reduce_app`, and `compare`.
pub(crate) const NAME_FLAG_DEF: u8 = 1 << 0;
pub(crate) const NAME_FLAG_THM: u8 = 1 << 1;
pub(crate) const NAME_FLAG_IND: u8 = 1 << 2;
pub(crate) const NAME_FLAG_CTOR: u8 = 1 << 3;
pub(crate) const NAME_FLAG_REC: u8 = 1 << 4;
pub(crate) const NAME_FLAG_QUOT_ELIM: u8 = 1 << 5;

#[inline]
pub(crate) fn decl_kind_flag(kind: DeclKind, _inds: &[IndEntry]) -> u8 {
    match kind {
        DeclKind::Def { .. } => NAME_FLAG_DEF,
        DeclKind::Thm(_) => NAME_FLAG_THM,
        DeclKind::Ind(_) => NAME_FLAG_IND,
        DeclKind::Ctor(_) => NAME_FLAG_CTOR,
        DeclKind::Rec(_) => NAME_FLAG_REC,
        DeclKind::Quot(QuotKind::Lift | QuotKind::Ind) => NAME_FLAG_QUOT_ELIM,
        DeclKind::Axiom | DeclKind::Opaque(_) | DeclKind::Quot(QuotKind::Type | QuotKind::Ctor) => {
            0
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct RecRuleEntry {
    pub(crate) ctor: Name,
    pub(crate) fields: u32,
    pub(crate) rhs: E,
    /// When `rhs` is syntactically:
    /// - `λ p_0 .. p_{P-1} f_0 .. f_{F-1} => p_m f_0 .. f_{F-1}` (`rec_field == u8::MAX`), OR
    /// - `λ p_0 .. p_{P-1} f_0 .. f_{F-1} => p_m f_0 .. f_{F-1} (Rec.{params} p_0 .. p_{P-1} f_r)`
    ///   for a non-indexed recursor (`rec_field == r < F`),
    ///   stores `m` (< `P`); otherwise `u32::MAX`.
    pub(crate) simple_minor: u32,
    /// Field index `r` passed to the single recursive `Rec` call (`u8::MAX` if non-recursive or complex).
    pub(crate) rec_field: u8,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn detect_rec_rule_shape(
    exprs: &[u64],
    lists: &Lists,
    levels: &[LevelNode],
    rec_name: Name,
    rec_level_params: &[NameId],
    num_indices: u32,
    rhs: E,
    n_prefix: u32,
    n_fields: u32,
) -> (u32, u8) {
    let Some(total_lams) = n_prefix.checked_add(n_fields) else {
        return (u32::MAX, u8::MAX);
    };
    let mut cur = rhs;
    for _ in 0..total_lams {
        let Some(&raw) = exprs.get(cur as usize) else {
            return (u32::MAX, u8::MAX);
        };
        let node = SrcExpr::from_raw(raw);
        if node.tag() != TAG_LAM {
            return (u32::MAX, u8::MAX);
        }
        cur = node.b();
    }
    let body_root = cur;

    // 1. Try standard non-recursive shape: `p_m f_0 .. f_{F-1}`.
    let check_head_and_fields = |mut c: E| -> u32 {
        for expected_bvar in 0..n_fields {
            let Some(&raw) = exprs.get(c as usize) else {
                return u32::MAX;
            };
            let node = SrcExpr::from_raw(raw);
            if node.tag() != TAG_APP {
                return u32::MAX;
            }
            let Some(&arg_raw) = exprs.get(node.b() as usize) else {
                return u32::MAX;
            };
            let arg = SrcExpr::from_raw(arg_raw);
            if arg.tag() != TAG_BVAR || arg.b() != expected_bvar {
                return u32::MAX;
            }
            c = node.a();
        }
        let Some(&head_raw) = exprs.get(c as usize) else {
            return u32::MAX;
        };
        let head = SrcExpr::from_raw(head_raw);
        if head.tag() != TAG_BVAR {
            return u32::MAX;
        }
        let bvar_idx = head.b();
        if bvar_idx < n_fields || bvar_idx >= total_lams {
            return u32::MAX;
        }
        total_lams - 1 - bvar_idx
    };

    let nonrec_minor = check_head_and_fields(body_root);
    if nonrec_minor != u32::MAX {
        return (nonrec_minor, u8::MAX);
    }

    // 2. Try standard 1-recursive-field non-indexed shape (e.g. `Nat.succ`, `List.cons`):
    //    `p_m f_0 .. f_{F-1} (rec_name.{rec_level_params} p_0 .. p_{P-1} f_r)`.
    if num_indices != 0 || n_fields == 0 || n_fields > u32::from(u8::MAX) {
        return (u32::MAX, u8::MAX);
    }
    let Some(&outer_raw) = exprs.get(body_root as usize) else {
        return (u32::MAX, u8::MAX);
    };
    let outer = SrcExpr::from_raw(outer_raw);
    if outer.tag() != TAG_APP {
        return (u32::MAX, u8::MAX);
    }
    let minor_idx = check_head_and_fields(outer.a());
    if minor_idx == u32::MAX {
        return (u32::MAX, u8::MAX);
    }
    // Verify `outer.b()` is `rec_name.{rec_level_params} p_0 .. p_{P-1} f_r`.
    let Some(&ih_raw) = exprs.get(outer.b() as usize) else {
        return (u32::MAX, u8::MAX);
    };
    let ih = SrcExpr::from_raw(ih_raw);
    if ih.tag() != TAG_APP {
        return (u32::MAX, u8::MAX);
    }
    let Some(&rf_raw) = exprs.get(ih.b() as usize) else {
        return (u32::MAX, u8::MAX);
    };
    let rf_node = SrcExpr::from_raw(rf_raw);
    if rf_node.tag() != TAG_BVAR || rf_node.b() >= n_fields {
        return (u32::MAX, u8::MAX);
    }
    let rec_field = (n_fields - 1 - rf_node.b()) as u8;
    let mut rc = ih.a();
    for p_from_end in 0..n_prefix {
        let Some(&r_raw) = exprs.get(rc as usize) else {
            return (u32::MAX, u8::MAX);
        };
        let r_node = SrcExpr::from_raw(r_raw);
        if r_node.tag() != TAG_APP {
            return (u32::MAX, u8::MAX);
        }
        let Some(&a_raw) = exprs.get(r_node.b() as usize) else {
            return (u32::MAX, u8::MAX);
        };
        let a_node = SrcExpr::from_raw(a_raw);
        if a_node.tag() != TAG_BVAR || a_node.b() != n_fields + p_from_end {
            return (u32::MAX, u8::MAX);
        }
        rc = r_node.a();
    }
    let Some(&head_raw) = exprs.get(rc as usize) else {
        return (u32::MAX, u8::MAX);
    };
    let head_node = SrcExpr::from_raw(head_raw);
    if head_node.tag() != TAG_CONST || head_node.a() != rec_name {
        return (u32::MAX, u8::MAX);
    }
    let us = lists.get(head_node.b());
    if us.len() != rec_level_params.len() {
        return (u32::MAX, u8::MAX);
    }
    for (&lid, &lp_name) in us.iter().zip(rec_level_params.iter()) {
        if !matches!(levels.get(lid as usize), Some(LevelNode::Param(n)) if *n == lp_name) {
            return (u32::MAX, u8::MAX);
        }
    }
    (minor_idx, rec_field)
}

#[derive(Clone, Debug)]
pub(crate) struct RecEntry {
    #[cfg_attr(not(feature = "compute-accel"), allow(dead_code))]
    pub(crate) name: Name,
    pub(crate) params: u32,
    pub(crate) indices: u32,
    pub(crate) motives: u32,
    pub(crate) minors: u32,
    pub(crate) k: bool,
    pub(crate) rules: Box<[RecRuleEntry]>,
    pub(crate) all: Box<[Name]>,
}

impl RecEntry {
    #[inline(always)]
    pub(crate) fn major(&self) -> usize {
        (self.params as usize)
            .saturating_add(self.motives as usize)
            .saturating_add(self.minors as usize)
            .saturating_add(self.indices as usize)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Group {
    pub(crate) first: u32,
    pub(crate) end: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct OwnedCheckpoint {
    pub(crate) exprs_len: usize,
    lets_len: usize,
    projs_len: usize,
    nat64s_len: usize,
    lists: ListsCheckpoint,
    cached_well_known: WellKnownNames,
    cached_type_anns: [Option<Name>; 4],
    cached_wk_names_len: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct OwnedFullCheckpoint {
    expr: OwnedCheckpoint,
    decls_len: usize,
    partials_len: usize,
    inds_len: usize,
    ctors_len: usize,
    recs_len: usize,
    groups_len: usize,
    by_name_len: usize,
    extra_theorems_len: usize,
    first_decline: Option<NameId>,
    unsafe_skipped: usize,
    trust_axioms: usize,
    inductive_block_count: usize,
    synced_decls: usize,
    synced_blocks: usize,
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SyncWaveDelta {
    pub(crate) groups_start: usize,
    pub(crate) partials_start: usize,
    pub(crate) unsafe_skipped: usize,
    pub(crate) trust_axioms: usize,
    pub(crate) inductive_blocks: usize,
}

/// Owned, incrementally extendable hot source tables for `kernel_v2`.
/// Shared by both one-shot `check_arena_v2` and multi-wave `StreamingV2Session`.
pub(crate) struct OwnedProgram {
    pub(crate) exprs: Vec<u64>,
    pub(crate) lets: Vec<(E, E)>,
    pub(crate) projs: Vec<(Name, u32)>,
    pub(crate) nat64s: Vec<u64>,
    pub(crate) lists: Lists,
    pub(crate) decls: Vec<DeclEntry>,
    pub(crate) compiler_partials: Vec<DeclEntry>,
    pub(crate) inds: Vec<IndEntry>,
    pub(crate) ctors: Vec<CtorEntry>,
    pub(crate) recs: Vec<RecEntry>,
    pub(crate) groups: Vec<Group>,
    /// 4-state dense lookup indexed by `NameId`:
    /// - `u32::MAX`: unseen / unregistered
    /// - `SKIPPED_UNSAFE`: duplicate-checked unsafe decl skipped under `OleanLibrary`
    /// - `PARTIAL_BIT | pidx`: `compiler_partials[pidx]`
    /// - `0..PARTIAL_BIT`: logical `decls[idx]`
    pub(crate) by_name: Vec<u32>,
    /// 1-byte declaration class flags indexed by `Name`, kept strictly synced with `by_name`.
    pub(crate) name_flags: Vec<u8>,
    pub(crate) extra_theorems: Vec<DeclEntry>,
    pub(crate) first_decline: Option<NameId>,
    pub(crate) unsafe_skipped: usize,
    pub(crate) trust_axioms: usize,
    pub(crate) inductive_block_count: usize,
    pub(crate) synced_exprs: usize,
    pub(crate) synced_decls: usize,
    pub(crate) synced_blocks: usize,
    pub(crate) has_any_mdata: bool,
    /// Compact 1-bit-per-expr bitset of all synced `ExprTag::MData` nodes (`0..synced_exprs`),
    /// eliminating random DRAM reads into `arena.expr_hot` across incremental waves.
    pub(crate) mdata_bits: Vec<u64>,
    /// Resolved non-`MData` inner target for each synced `ExprTag::MData` node.
    pub(crate) mdata_target: FxHashMap<u32, u32>,
    pub(crate) cached_well_known: WellKnownNames,
    pub(crate) cached_type_anns: [Option<Name>; 4],
    pub(crate) cached_wk_names_len: usize,
}

/// Cold name/metadata backend for `ProgramView`: either a full `GlobalArena`
/// (used by `.olean` / `.kproof` / `V2Session` / `V2Transaction`) or compact
/// `DirectCold` tables decoded straight from NDJSON without `GlobalArena`.
#[derive(Clone, Copy)]
pub(crate) enum ColdNames<'a> {
    Arena(&'a GlobalArena),
    Direct(&'a DirectCold),
}

pub(crate) struct ProgramView<'a> {
    pub(crate) owned: &'a OwnedProgram,
    pub(crate) cold: ColdNames<'a>,
    /// Direct slice caches eliminating double indirection through `owned` on the hottest reads.
    pub(crate) exprs: &'a [u64],
    pub(crate) decls: &'a [DeclEntry],
    pub(crate) by_name: &'a [u32],
    pub(crate) name_flags: &'a [u8],
    pub(crate) uses: Cow<'a, [u16]>,
    pub(crate) big: &'a [BigUint],
    pub(crate) strings: &'a [Box<str>],
    pub(crate) levels: &'a [LevelNode],
    pub(crate) well_known: WellKnownNames,
    pub(crate) type_anns: [Option<Name>; 4],
}

impl Deref for ProgramView<'_> {
    type Target = OwnedProgram;

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        self.owned
    }
}

#[inline]
fn strip_mdata(arena: &GlobalArena, mut id: u32) -> R<u32> {
    let mut hops = 0usize;
    loop {
        let Some(hot) = arena.expr_hot.get(id as usize) else {
            return Err(V2Error::invalid(
                "INVALID_EXPR",
                format!("ExprId({id}) out of bounds"),
            ));
        };
        if hot.tag != ExprTag::MData {
            return Ok(id);
        }
        id = hot.a;
        hops += 1;
        if hops > arena.expr_hot.len() {
            return Err(V2Error::invalid("INVALID_EXPR", "cyclic MData chain"));
        }
    }
}

fn check_dup_level_params(arena: &GlobalArena, decl_name: NameId, params: &[NameId]) -> R<()> {
    if params.len() <= 1 {
        return Ok(());
    }
    if params.len() <= 16 {
        for (i, &lp) in params.iter().enumerate() {
            if params[..i].contains(&lp) {
                return Err(V2Error::invalid(
                    "DUP_LEVEL_PARAM",
                    format!(
                        "duplicate level parameter {} in {}",
                        format_name(arena, lp),
                        format_name(arena, decl_name)
                    ),
                ));
            }
        }
    } else {
        let mut seen = FxHashSet::with_capacity_and_hasher(params.len(), Default::default());
        for &lp in params {
            if !seen.insert(lp) {
                return Err(V2Error::invalid(
                    "DUP_LEVEL_PARAM",
                    format!(
                        "duplicate level parameter {} in {}",
                        format_name(arena, lp),
                        format_name(arena, decl_name)
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn check_decl_root_expr(
    arena: &GlobalArena,
    decl_name: NameId,
    level_params: &[NameId],
    expr: ExprId,
) -> R<E> {
    let Some(hot) = arena.expr_hot.get(expr.0 as usize) else {
        return Err(V2Error::invalid(
            "INVALID_EXPR",
            format!(
                "ExprId({}) out of bounds in {}",
                expr.0,
                format_name(arena, decl_name)
            ),
        ));
    };
    if hot.loose_bvar_range != 0
        && (hot.loose_bvar_range != u16::MAX || expr_has_loose_bvar_exact(arena, expr))
    {
        return Err(V2Error::invalid(
            "LOOSE_BVAR",
            format!(
                "expression in {} contains loose BVar (range={})",
                format_name(arena, decl_name),
                hot.loose_bvar_range
            ),
        ));
    }
    if (hot.flags & expr_flags::HAS_FVAR) != 0 {
        return Err(V2Error::invalid(
            "LOOSE_FVAR",
            format!(
                "expression in {} contains free variable (FVar)",
                format_name(arena, decl_name)
            ),
        ));
    }
    if level_params.is_empty() && (hot.flags & expr_flags::HAS_LEVEL_PARAM) != 0 {
        return Err(V2Error::invalid(
            "UNDECLARED_LEVEL_PARAM",
            format!(
                "expression in {} references undeclared universe parameter",
                format_name(arena, decl_name)
            ),
        ));
    }
    if hot.tag == ExprTag::MData {
        strip_mdata(arena, expr.0)
    } else {
        Ok(expr.0)
    }
}

fn is_decl_unsafe(decl: &Decl) -> bool {
    match decl {
        Decl::Axiom { is_unsafe, .. } | Decl::Opaque { is_unsafe, .. } => *is_unsafe,
        Decl::Definition { safety, .. } => *safety == DefinitionSafety::Unsafe,
        Decl::Theorem { .. } | Decl::Quot { .. } => false,
        Decl::Inductive(i) => i.is_unsafe,
        Decl::Constructor(c) => c.is_unsafe,
        Decl::Recursor(r) => r.is_unsafe,
    }
}

fn expr_mentions_const(arena: &GlobalArena, root: ExprId, target: NameId) -> bool {
    let mut stack = vec![root];
    let mut seen = FxHashSet::default();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(e) = arena.expr_hot.get(id.0 as usize) else {
            continue;
        };
        match e.tag {
            ExprTag::Const => {
                if NameId(e.a) == target {
                    return true;
                }
            }
            ExprTag::Proj => stack.push(ExprId(e.c)),
            ExprTag::MData => stack.push(ExprId(e.a)),
            ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                stack.push(ExprId(e.a));
                stack.push(ExprId(e.b));
            }
            ExprTag::LetE => {
                stack.push(ExprId(e.a));
                stack.push(ExprId(e.b));
                stack.push(ExprId(e.c));
            }
            ExprTag::BVar | ExprTag::Sort | ExprTag::LitNat | ExprTag::LitStr | ExprTag::FVar => {}
        }
    }
    false
}

pub(crate) fn is_compiler_partial(arena: &GlobalArena, decl: &Decl) -> bool {
    matches!(
        decl,
        Decl::Definition {
            name,
            val,
            safety: DefinitionSafety::Partial,
            ..
        } if matches!(
            arena.names.get(name.0 as usize),
            Some(NameNode::Str { s, .. }) if s.as_ref() == "_unsafe_rec"
        ) || expr_mentions_const(arena, *val, *name)
    )
}

fn compute_uses_fallback(
    exprs: &[u64],
    lets: &[(E, E)],
    levels: &[LevelNode],
    lists: &Lists,
) -> Vec<u16> {
    let mut level_open = vec![false; levels.len()];
    for (i, &ln) in levels.iter().enumerate() {
        level_open[i] = match ln {
            LevelNode::Zero => false,
            LevelNode::Param(_) => true,
            LevelNode::Succ(x) => level_open.get(x.0 as usize).copied().unwrap_or(false),
            LevelNode::Max(x, y) | LevelNode::IMax(x, y) => {
                level_open.get(x.0 as usize).copied().unwrap_or(false)
                    || level_open.get(y.0 as usize).copied().unwrap_or(false)
            }
        };
    }
    // Conservative fixed-point / bottom-up uses computation when arena.expr_uses wasn't populated.
    let n = exprs.len();
    let mut uses = vec![0u16; n];
    let mut visited = vec![0u8; n]; // 0 = unvisited, 1 = on-stack, 2 = done
    let mut stack: Vec<(usize, bool)> = Vec::new();
    for root in 0..n {
        if visited[root] == 2 {
            continue;
        }
        stack.push((root, false));
        while let Some((i, post)) = stack.pop() {
            if !post {
                if visited[i] == 2 {
                    continue;
                }
                visited[i] = 1;
                stack.push((i, true));
                let node = SrcExpr::from_raw(exprs[i]);
                match node.tag() {
                    TAG_APP | TAG_LAM | TAG_PI => {
                        let a = node.a() as usize;
                        let b = node.b() as usize;
                        if a < n && visited[a] == 0 {
                            stack.push((a, false));
                        }
                        if b < n && visited[b] == 0 {
                            stack.push((b, false));
                        }
                    }
                    TAG_LET => {
                        let (ty, val) = lets[node.a() as usize];
                        for c in [ty as usize, val as usize, node.b() as usize] {
                            if c < n && visited[c] == 0 {
                                stack.push((c, false));
                            }
                        }
                    }
                    TAG_PROJ => {
                        let b = node.b() as usize;
                        if b < n && visited[b] == 0 {
                            stack.push((b, false));
                        }
                    }
                    _ => {}
                }
            } else {
                let node = SrcExpr::from_raw(exprs[i]);
                uses[i] = match node.tag() {
                    TAG_BVAR => expr_uses::bvar(node.b()),
                    TAG_SORT => {
                        if level_open.get(node.b() as usize).copied().unwrap_or(false) {
                            OPEN_LEVELS
                        } else {
                            0
                        }
                    }
                    TAG_CONST => {
                        let open = lists
                            .get(node.b())
                            .iter()
                            .any(|&u| level_open.get(u as usize).copied().unwrap_or(false));
                        if open {
                            OPEN_LEVELS
                        } else {
                            0
                        }
                    }
                    TAG_APP => {
                        uses.get(node.a() as usize).copied().unwrap_or(0)
                            | uses.get(node.b() as usize).copied().unwrap_or(0)
                    }
                    TAG_LAM | TAG_PI => {
                        uses.get(node.a() as usize).copied().unwrap_or(0)
                            | expr_uses::under_binder(
                                uses.get(node.b() as usize).copied().unwrap_or(0),
                            )
                    }
                    TAG_LET => {
                        let (ty, val) = lets[node.a() as usize];
                        uses.get(ty as usize).copied().unwrap_or(0)
                            | uses.get(val as usize).copied().unwrap_or(0)
                            | expr_uses::under_binder(
                                uses.get(node.b() as usize).copied().unwrap_or(0),
                            )
                    }
                    TAG_PROJ => uses.get(node.b() as usize).copied().unwrap_or(0),
                    _ => 0,
                };
                visited[i] = 2;
            }
        }
    }
    uses
}

#[inline]
fn intern_name_list(lists: &mut Lists, lvl_buf: &mut Vec<u32>, ns: &[NameId]) -> List {
    lvl_buf.clear();
    for &n in ns {
        lvl_buf.push(n.0);
    }
    lists.intern(lvl_buf)
}

fn check_decl_all(arena: &GlobalArena, decl_name: NameId, all: &[NameId]) -> R<()> {
    if all.is_empty() {
        return Err(V2Error::invalid(
            "INVALID_DECL_ALL",
            format!(
                "declaration group 'all' must not be empty in {}",
                format_name(arena, decl_name)
            ),
        ));
    }
    let mut contains_self = false;
    if all.len() <= 16 {
        for (i, &member) in all.iter().enumerate() {
            if (member.0 as usize) >= arena.names.len() {
                return Err(V2Error::invalid(
                    "INVALID_NAME",
                    format!(
                        "group member NameId({}) out of bounds in {}",
                        member.0,
                        format_name(arena, decl_name)
                    ),
                ));
            }
            if member == decl_name {
                contains_self = true;
            }
            if all[..i].contains(&member) {
                return Err(V2Error::invalid(
                    "INVALID_DECL_ALL",
                    format!(
                        "duplicate member {} in declaration group 'all' of {}",
                        format_name(arena, member),
                        format_name(arena, decl_name)
                    ),
                ));
            }
        }
    } else {
        let mut seen = FxHashSet::default();
        for &member in all {
            if (member.0 as usize) >= arena.names.len() {
                return Err(V2Error::invalid(
                    "INVALID_NAME",
                    format!(
                        "group member NameId({}) out of bounds in {}",
                        member.0,
                        format_name(arena, decl_name)
                    ),
                ));
            }
            if member == decl_name {
                contains_self = true;
            }
            if !seen.insert(member) {
                return Err(V2Error::invalid(
                    "INVALID_DECL_ALL",
                    format!(
                        "duplicate member {} in declaration group 'all' of {}",
                        format_name(arena, member),
                        format_name(arena, decl_name)
                    ),
                ));
            }
        }
    }
    if !contains_self {
        return Err(V2Error::invalid(
            "INVALID_DECL_ALL",
            format!(
                "declaration group 'all' must contain {} itself",
                format_name(arena, decl_name)
            ),
        ));
    }
    Ok(())
}

#[inline]
fn is_reserved_quot_name(arena: &GlobalArena, name: NameId) -> bool {
    let Some(crate::types::NameNode::Str { parent, s }) = arena.names.get(name.0 as usize) else {
        return false;
    };
    if *parent == NameId::ANONYMOUS {
        return s.as_ref() == "Quot";
    }
    if !matches!(s.as_ref(), "mk" | "lift" | "ind") {
        return false;
    }
    matches!(
        arena.names.get(parent.0 as usize),
        Some(crate::types::NameNode::Str {
            parent: NameId::ANONYMOUS,
            s,
        }) if s.as_ref() == "Quot"
    )
}

#[inline]
fn register_name(
    arena: &GlobalArena,
    by_name: &mut Vec<u32>,
    name: NameId,
    encoded_id: u32,
    is_quot: bool,
    undo: &mut Option<&mut Vec<(u32, u32)>>,
) -> R<()> {
    if !is_quot && is_reserved_quot_name(arena, name) {
        return Err(V2Error::invalid(
            "RESERVED_QUOT_NAME",
            format!(
                "quotient name {} is reserved for Decl::Quot",
                format_name(arena, name)
            ),
        ));
    }
    let ni = name.0 as usize;
    if ni >= by_name.len() {
        by_name.resize(ni + 1, u32::MAX);
    }
    let prev = by_name[ni];
    if prev != u32::MAX {
        return Err(V2Error::invalid(
            "DUP_DECL",
            format!("duplicate declaration: {}", format_name(arena, name)),
        ));
    }
    if let Some(log) = undo.as_deref_mut() {
        log.push((name.0, prev));
    }
    by_name[ni] = encoded_id;
    Ok(())
}

impl OwnedProgram {
    pub(crate) fn new() -> Self {
        Self {
            exprs: Vec::new(),
            lets: Vec::new(),
            projs: Vec::new(),
            nat64s: Vec::new(),
            lists: Lists::new(),
            decls: Vec::new(),
            compiler_partials: Vec::new(),
            inds: Vec::new(),
            ctors: Vec::new(),
            recs: Vec::new(),
            groups: Vec::new(),
            by_name: vec![u32::MAX],
            name_flags: vec![0],
            extra_theorems: Vec::new(),
            first_decline: None,
            unsafe_skipped: 0,
            trust_axioms: 0,
            inductive_block_count: 0,
            synced_exprs: 0,
            synced_decls: 0,
            synced_blocks: 0,
            has_any_mdata: false,
            mdata_bits: Vec::new(),
            mdata_target: FxHashMap::default(),
            cached_well_known: WellKnownNames::default(),
            cached_type_anns: [None; 4],
            cached_wk_names_len: 0,
        }
    }

    pub(crate) fn refresh_well_known(&mut self, arena: &GlobalArena) {
        let n = arena.names.len();
        if n == self.cached_wk_names_len {
            return;
        }
        if n < self.cached_wk_names_len {
            self.cached_well_known = WellKnownNames::from_arena(arena);
            self.cached_type_anns = [
                arena.lookup_name_path(&["outParam"]).map(|id| id.0),
                arena.lookup_name_path(&["semiOutParam"]).map(|id| id.0),
                arena.lookup_name_path(&["optParam"]).map(|id| id.0),
                arena.lookup_name_path(&["autoParam"]).map(|id| id.0),
            ];
            self.cached_wk_names_len = n;
            return;
        }
        self.cached_well_known.refresh_from_arena(arena);
        if self.cached_type_anns[0].is_none() {
            self.cached_type_anns[0] = arena.lookup_name_path(&["outParam"]).map(|id| id.0);
        }
        if self.cached_type_anns[1].is_none() {
            self.cached_type_anns[1] = arena.lookup_name_path(&["semiOutParam"]).map(|id| id.0);
        }
        if self.cached_type_anns[2].is_none() {
            self.cached_type_anns[2] = arena.lookup_name_path(&["optParam"]).map(|id| id.0);
        }
        if self.cached_type_anns[3].is_none() {
            self.cached_type_anns[3] = arena.lookup_name_path(&["autoParam"]).map(|id| id.0);
        }
        self.cached_wk_names_len = n;
    }

    pub(crate) fn from_arena(arena: &GlobalArena, policy: CheckPolicy, workers: usize) -> R<Self> {
        Self::from_arena_with_freeze(arena, policy, workers, true)
    }

    pub(crate) fn from_arena_unfrozen(
        arena: &GlobalArena,
        policy: CheckPolicy,
        workers: usize,
    ) -> R<Self> {
        Self::from_arena_with_freeze(arena, policy, workers, false)
    }

    fn from_arena_with_freeze(
        arena: &GlobalArena,
        policy: CheckPolicy,
        workers: usize,
        freeze: bool,
    ) -> R<Self> {
        let mut owned = Self::new();
        owned.lists = Lists::with_singletons(arena.levels.len());
        owned.decls.reserve(arena.decls.len());
        owned.groups.reserve(arena.decls.len());
        owned.inds.reserve(arena.inductive_blocks.len());
        owned.recs.reserve(arena.inductive_blocks.len());
        owned.ctors.reserve(arena.inductive_blocks.len() * 2);

        #[cfg(feature = "native-io")]
        {
            if workers > 1 && arena.expr_hot.len() >= 65_536 {
                owned.sync_exprs_up_to_parallel(arena, arena.expr_hot.len(), workers)?;
            } else {
                owned.exprs.reserve(arena.expr_hot.len());
                owned.sync_exprs(arena)?;
            }
        }
        #[cfg(not(feature = "native-io"))]
        {
            let _ = workers;
            owned.exprs.reserve(arena.expr_hot.len());
            owned.sync_exprs(arena)?;
        }

        let _ = owned.sync_decls(arena, 0, policy)?;
        if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
            owned.extra_theorems.reserve(arena.extra_theorems.len());
            for td in &arena.extra_theorems {
                if matches!(td, Decl::Theorem { .. }) {
                    let entry = owned.translate_theorem_decl(arena, td)?;
                    owned.extra_theorems.push(entry);
                }
            }
        }
        if freeze {
            owned.freeze();
        }
        Ok(owned)
    }

    pub(crate) fn sync_exprs_ephemeral_parallel(
        &mut self,
        arena: &GlobalArena,
        workers: usize,
    ) -> R<()> {
        let n = arena.expr_hot.len();
        if n > self.exprs.capacity() {
            self.exprs
                .reserve_exact((n - self.exprs.len()).saturating_add(262_144));
        }
        self.sync_exprs_up_to_parallel(arena, n, workers)
    }

    pub(crate) fn sync_exprs_parallel(&mut self, arena: &GlobalArena, workers: usize) -> R<()> {
        self.sync_exprs_up_to_parallel(arena, arena.expr_hot.len(), workers)
    }

    #[cfg(all(test, feature = "native-io"))]
    fn translate_exprs_parallel(&mut self, arena: &GlobalArena, workers: usize) -> R<()> {
        self.translate_exprs_range_parallel(arena, arena.expr_hot.len(), workers)
    }

    pub(crate) fn sync_exprs_up_to_parallel(
        &mut self,
        arena: &GlobalArena,
        limit: usize,
        workers: usize,
    ) -> R<()> {
        #[cfg(feature = "native-io")]
        {
            let start = self.synced_exprs;
            if workers > 1 && limit > start && (limit - start) >= 32_768 {
                return self.translate_exprs_range_parallel(arena, limit, workers);
            }
        }
        #[cfg(not(feature = "native-io"))]
        let _ = workers;
        self.sync_exprs_up_to(arena, limit)
    }

    #[cfg(feature = "native-io")]
    fn translate_exprs_range_parallel(
        &mut self,
        arena: &GlobalArena,
        limit: usize,
        workers: usize,
    ) -> R<()> {
        let ckpt = self.checkpoint();
        let res = self.translate_exprs_range_parallel_inner(arena, limit, workers);
        if res.is_err() {
            self.rollback_ephemeral(ckpt);
        }
        res
    }

    #[cfg(feature = "native-io")]
    fn translate_exprs_range_parallel_inner(
        &mut self,
        arena: &GlobalArena,
        limit: usize,
        workers: usize,
    ) -> R<()> {
        let total = arena.expr_hot.len();
        if limit > total {
            return Err(V2Error::invalid(
                "INVALID_EXPR_SYNC",
                format!("sync limit {limit} exceeds arena expr count {total}"),
            ));
        }
        let n = limit;
        if n >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "expression count {n} exceeds 28-bit index limit"
            )));
        }
        if arena.names.len() >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "name count {} exceeds 28-bit index limit",
                arena.names.len()
            )));
        }
        let start = self.synced_exprs;
        if start > n {
            return Err(V2Error::invalid(
                "INVALID_EXPR_SYNC",
                format!("synced_exprs {start} exceeds arena expr count {n}"),
            ));
        }
        if start == n {
            return Ok(());
        }
        let new_len = n - start;
        let n_u32 = n as u32;
        let num_names = arena.names.len();
        let num_levels = arena.levels.len();
        let num_bignats = arena.cold_bignats.len();
        let num_strings = arena.cold_strings.len();
        self.lists.ensure_singletons(num_levels);
        let reserved_singletons = self.lists.singletons.len();

        // When starting from empty (`start == 0`), allocate via OS demand-zero CoW
        // (`vec![0u64; n]`) so page faults happen in parallel across workers instead of
        // single-core memset.
        if start == 0 && self.exprs.is_empty() {
            self.exprs = vec![0u64; n];
        } else {
            self.exprs.resize(n, 0);
        }
        let eff = workers.min(16).min(new_len / 16_384).max(1);
        let chunk_len = new_len.div_ceil(eff);

        struct ChunkOut {
            lets: Vec<(E, E)>,
            let_pos: Vec<u32>,
            projs: Vec<(Name, u32)>,
            proj_pos: Vec<u32>,
            nat64s: Vec<u64>,
            nat64_pos: Vec<u32>,
            lists: Lists,
            const2_pos: Vec<(u32, List)>,
            mdata_pos: Vec<u32>,
        }

        let chunks_res: R<Vec<ChunkOut>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(eff);
            for (chunk_i, (hot_slice, out_slice)) in arena.expr_hot[start..n]
                .chunks(chunk_len)
                .zip(self.exprs[start..n].chunks_mut(chunk_len))
                .enumerate()
            {
                let base_idx = start + chunk_i * chunk_len;
                let cold_levels = &arena.cold_levels;
                handles.push(scope.spawn(move || -> R<ChunkOut> {
                    let mut out = ChunkOut {
                        lets: Vec::new(),
                        let_pos: Vec::new(),
                        projs: Vec::new(),
                        proj_pos: Vec::new(),
                        nat64s: Vec::new(),
                        nat64_pos: Vec::new(),
                        lists: Lists::new(),
                        const2_pos: Vec::new(),
                        mdata_pos: Vec::new(),
                    };
                    let mut lvl_buf: Vec<u32> = Vec::with_capacity(8);

                    for (off, (&hot, dst)) in hot_slice.iter().zip(out_slice.iter_mut()).enumerate()
                    {
                        let idx = base_idx + off;
                        let src_expr = match hot.tag {
                            ExprTag::BVar => SrcExpr::new(TAG_BVAR, 0, hot.a),
                            ExprTag::Sort => {
                                if (hot.a as usize) >= num_levels {
                                    return Err(V2Error::invalid(
                                        "INVALID_LEVEL",
                                        format!("LevelId({}) out of bounds in expr {idx}", hot.a),
                                    ));
                                }
                                SrcExpr::new(TAG_SORT, 0, hot.a)
                            }
                            ExprTag::Const => {
                                if (hot.a as usize) >= num_names {
                                    return Err(V2Error::invalid(
                                        "INVALID_NAME",
                                        format!(
                                            "NameId({}) out of bounds in Const expr {idx}",
                                            hot.a
                                        ),
                                    ));
                                }
                                let list_id = if hot.c == 0 {
                                    0
                                } else if hot.c == 1 {
                                    let Some(&lid) = cold_levels.get(hot.b as usize) else {
                                        return Err(V2Error::invalid(
                                            "INVALID_LEVEL_SLICE",
                                            format!(
                                                "Const level slice out of bounds in expr {idx}"
                                            ),
                                        ));
                                    };
                                    if (lid.0 as usize) >= num_levels {
                                        return Err(V2Error::invalid(
                                            "INVALID_LEVEL",
                                            format!(
                                                "LevelId({}) out of bounds in Const expr {idx}",
                                                lid.0
                                            ),
                                        ));
                                    }
                                    if (lid.0 as usize) < reserved_singletons {
                                        SINGLETON_BIT | lid.0
                                    } else {
                                        let local_id = out.lists.intern(&[lid.0]);
                                        out.const2_pos.push((off as u32, local_id));
                                        0
                                    }
                                } else {
                                    let ls = hot.b as usize;
                                    let le = ls.saturating_add(hot.c as usize);
                                    let Some(slice) = cold_levels.get(ls..le) else {
                                        return Err(V2Error::invalid(
                                            "INVALID_LEVEL_SLICE",
                                            format!(
                                                "Const level slice out of bounds in expr {idx}"
                                            ),
                                        ));
                                    };
                                    lvl_buf.clear();
                                    for &lid in slice {
                                        if (lid.0 as usize) >= num_levels {
                                            return Err(V2Error::invalid(
                                                "INVALID_LEVEL",
                                                format!(
                                                    "LevelId({}) out of bounds in Const expr {idx}",
                                                    lid.0
                                                ),
                                            ));
                                        }
                                        lvl_buf.push(lid.0);
                                    }
                                    let local_id = out.lists.intern(&lvl_buf);
                                    out.const2_pos.push((off as u32, local_id));
                                    0
                                };
                                SrcExpr::new(TAG_CONST, hot.a, list_id)
                            }
                            ExprTag::App => {
                                if hot.a >= n_u32 || hot.b >= n_u32 {
                                    return Err(V2Error::invalid(
                                        "INVALID_EXPR",
                                        format!("App child out of bounds in expr {idx}"),
                                    ));
                                }
                                SrcExpr::new(TAG_APP, hot.a, hot.b)
                            }
                            ExprTag::Lam => {
                                if hot.a >= n_u32 || hot.b >= n_u32 {
                                    return Err(V2Error::invalid(
                                        "INVALID_EXPR",
                                        format!("Lam child out of bounds in expr {idx}"),
                                    ));
                                }
                                SrcExpr::new(TAG_LAM, hot.a, hot.b)
                            }
                            ExprTag::ForallE => {
                                if hot.a >= n_u32 || hot.b >= n_u32 {
                                    return Err(V2Error::invalid(
                                        "INVALID_EXPR",
                                        format!("ForallE child out of bounds in expr {idx}"),
                                    ));
                                }
                                SrcExpr::new(TAG_PI, hot.a, hot.b)
                            }
                            ExprTag::LetE => {
                                if hot.a >= n_u32 || hot.b >= n_u32 || hot.c >= n_u32 {
                                    return Err(V2Error::invalid(
                                        "INVALID_EXPR",
                                        format!("LetE child out of bounds in expr {idx}"),
                                    ));
                                }
                                let local_idx = out.lets.len() as u32;
                                out.lets.push((hot.a, hot.b));
                                out.let_pos.push(off as u32);
                                SrcExpr::new(TAG_LET, local_idx, hot.c)
                            }
                            ExprTag::LitNat => {
                                if hot.c == 0 {
                                    if hot.b == 0 {
                                        SrcExpr::new(TAG_NAT, NAT_INLINE_U32, hot.a)
                                    } else {
                                        let v = u64::from(hot.a) | (u64::from(hot.b) << 32);
                                        let local_idx = out.nat64s.len() as u32;
                                        out.nat64s.push(v);
                                        out.nat64_pos.push(off as u32);
                                        SrcExpr::new(TAG_NAT, NAT_TABLE_U64, local_idx)
                                    }
                                } else {
                                    let big_idx = hot.c - 1;
                                    if (big_idx as usize) >= num_bignats {
                                        return Err(V2Error::invalid(
                                            "INVALID_BIGNAT",
                                            format!("cold_bignats index {big_idx} out of bounds"),
                                        ));
                                    }
                                    SrcExpr::new(TAG_NAT, NAT_COLD_BIG, big_idx)
                                }
                            }
                            ExprTag::LitStr => {
                                if (hot.a as usize) >= num_strings {
                                    return Err(V2Error::invalid(
                                        "INVALID_STRING",
                                        format!("cold_strings index {} out of bounds", hot.a),
                                    ));
                                }
                                SrcExpr::new(TAG_STR, 0, hot.a)
                            }
                            ExprTag::Proj => {
                                if hot.c >= n_u32 {
                                    return Err(V2Error::invalid(
                                        "INVALID_EXPR",
                                        format!("Proj child out of bounds in expr {idx}"),
                                    ));
                                }
                                let local_idx = out.projs.len() as u32;
                                out.projs.push((hot.a, hot.b));
                                out.proj_pos.push(off as u32);
                                SrcExpr::new(TAG_PROJ, local_idx, hot.c)
                            }
                            ExprTag::MData => {
                                out.mdata_pos.push(idx as u32);
                                SrcExpr::new(TAG_INVALID, 0, 0)
                            }
                            ExprTag::FVar => SrcExpr::new(TAG_FVAR, 0, hot.a),
                        };
                        *dst = src_expr.raw();
                    }
                    Ok(out)
                }));
            }
            let mut results = Vec::with_capacity(handles.len());
            for h in handles {
                results.push(
                    h.join().unwrap_or_else(|_| {
                        Err(V2Error::declined("ProgramView worker panicked"))
                    })?,
                );
            }
            Ok(results)
        });
        let chunks = match chunks_res {
            Ok(c) => c,
            Err(e) => {
                self.exprs.truncate(start);
                return Err(e);
            }
        };

        // Merge tiny per-chunk auxiliary tables and compute prefix offsets + list remaps.
        let let_start = self.lets.len();
        let total_lets: usize = chunks.iter().map(|c| c.lets.len()).sum();
        let total_projs: usize = chunks.iter().map(|c| c.projs.len()).sum();
        let total_nat64s: usize = chunks.iter().map(|c| c.nat64s.len()).sum();
        if let_start.saturating_add(total_lets) >= MAX_28BIT {
            self.exprs.truncate(start);
            return Err(V2Error::declined("Let node count exceeds 28-bit limit"));
        }
        if self.projs.len().saturating_add(total_projs) >= MAX_28BIT {
            self.exprs.truncate(start);
            return Err(V2Error::declined("Proj node count exceeds 28-bit limit"));
        }
        if self.nat64s.len().saturating_add(total_nat64s) > u32::MAX as usize {
            self.exprs.truncate(start);
            return Err(V2Error::declined("nat64 literal table overflow"));
        }

        self.lets.reserve(total_lets);
        self.projs.reserve(total_projs);
        self.nat64s.reserve(total_nat64s);

        struct PatchInfo {
            let_base: u32,
            proj_base: u32,
            nat64_base: u32,
            list_remap: Vec<List>,
        }
        let mut patches = Vec::with_capacity(chunks.len());
        let mut all_mdata: Vec<u32> = Vec::new();

        for chunk in &chunks {
            let let_base = self.lets.len() as u32;
            let proj_base = self.projs.len() as u32;
            let nat64_base = self.nat64s.len() as u32;
            self.lets.extend_from_slice(&chunk.lets);
            self.projs.extend_from_slice(&chunk.projs);
            self.nat64s.extend_from_slice(&chunk.nat64s);

            let mut list_remap = Vec::with_capacity(chunk.lists.spans.len());
            list_remap.push(0);
            for lid in 1..chunk.lists.spans.len() {
                let global_id = self.lists.intern(chunk.lists.get(lid as List));
                list_remap.push(global_id);
            }
            patches.push(PatchInfo {
                let_base,
                proj_base,
                nat64_base,
                list_remap,
            });
            all_mdata.extend_from_slice(&chunk.mdata_pos);
        }

        // Resolve new `MData` nodes into persistent `self.mdata_bits` + `self.mdata_target` so
        // parents pointing at any `MData` (in `0..n`) rewrite in parallel with L2-cached bit checks.
        if !all_mdata.is_empty() {
            self.has_any_mdata = true;
            self.mdata_target.reserve(all_mdata.len());
        }
        let has_mdata = self.has_any_mdata;
        if has_mdata {
            let words = n.div_ceil(64);
            if self.mdata_bits.len() < words {
                self.mdata_bits.resize(words, 0);
            }
            for &idx in &all_mdata {
                let inner = match strip_mdata(arena, idx) {
                    Ok(inner) => inner,
                    Err(e) => {
                        self.exprs.truncate(start);
                        return Err(e);
                    }
                };
                if (inner as usize) >= n {
                    self.exprs.truncate(start);
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("MData target ExprId({inner}) exceeds synced prefix {n}"),
                    ));
                }
                self.mdata_bits[(idx as usize) >> 6] |= 1u64 << (idx & 63);
                self.mdata_target.insert(idx, inner);
            }
        }
        let is_mdata_ref = &self.mdata_bits;
        let mdata_target_ref = &self.mdata_target;

        // Parallel sparse patch of relocated auxiliary indices + canonical MData child rewrite.
        std::thread::scope(|scope| {
            for ((out_slice, chunk), patch) in self.exprs[start..n]
                .chunks_mut(chunk_len)
                .zip(chunks.iter())
                .zip(patches.iter())
            {
                let need_let = patch.let_base != 0 && !chunk.let_pos.is_empty();
                let need_proj = patch.proj_base != 0 && !chunk.proj_pos.is_empty();
                let need_nat64 = patch.nat64_base != 0 && !chunk.nat64_pos.is_empty();
                if !has_mdata
                    && !need_let
                    && !need_proj
                    && !need_nat64
                    && chunk.const2_pos.is_empty()
                {
                    continue;
                }
                scope.spawn(move || {
                    if need_let {
                        for &off in &chunk.let_pos {
                            let cur = SrcExpr::from_raw(out_slice[off as usize]);
                            out_slice[off as usize] =
                                SrcExpr::new(TAG_LET, cur.a() + patch.let_base, cur.b()).raw();
                        }
                    }
                    if need_proj {
                        for &off in &chunk.proj_pos {
                            let cur = SrcExpr::from_raw(out_slice[off as usize]);
                            out_slice[off as usize] =
                                SrcExpr::new(TAG_PROJ, cur.a() + patch.proj_base, cur.b()).raw();
                        }
                    }
                    if need_nat64 {
                        for &off in &chunk.nat64_pos {
                            let cur = SrcExpr::from_raw(out_slice[off as usize]);
                            out_slice[off as usize] =
                                SrcExpr::new(TAG_NAT, NAT_TABLE_U64, cur.b() + patch.nat64_base)
                                    .raw();
                        }
                    }
                    for &(off, local_id) in &chunk.const2_pos {
                        let cur = SrcExpr::from_raw(out_slice[off as usize]);
                        let gid = patch.list_remap[local_id as usize];
                        out_slice[off as usize] = SrcExpr::new(TAG_CONST, cur.a(), gid).raw();
                    }
                    if has_mdata {
                        let resolve = |id: u32| -> u32 {
                            if (is_mdata_ref[(id as usize) >> 6] & (1u64 << (id & 63))) != 0 {
                                mdata_target_ref[&id]
                            } else {
                                id
                            }
                        };
                        for slot in out_slice.iter_mut() {
                            let cur = SrcExpr::from_raw(*slot);
                            match cur.tag() {
                                TAG_APP | TAG_LAM | TAG_PI => {
                                    let a = resolve(cur.a());
                                    let b = resolve(cur.b());
                                    if a != cur.a() || b != cur.b() {
                                        *slot = SrcExpr::new(cur.tag(), a, b).raw();
                                    }
                                }
                                TAG_LET | TAG_PROJ => {
                                    let b = resolve(cur.b());
                                    if b != cur.b() {
                                        *slot = SrcExpr::new(cur.tag(), cur.a(), b).raw();
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                });
            }
        });

        if has_mdata {
            for (ty, val) in &mut self.lets[let_start..] {
                if (self.mdata_bits[(*ty as usize) >> 6] & (1u64 << (*ty & 63))) != 0 {
                    *ty = self.mdata_target[ty];
                }
                if (self.mdata_bits[(*val as usize) >> 6] & (1u64 << (*val & 63))) != 0 {
                    *val = self.mdata_target[val];
                }
            }
            for idx in all_mdata {
                let inner = self.mdata_target[&idx];
                self.exprs[idx as usize] = self.exprs[inner as usize];
            }
        }

        self.synced_exprs = n;
        Ok(())
    }

    pub(crate) fn sync_exprs(&mut self, arena: &GlobalArena) -> R<()> {
        self.sync_exprs_up_to(arena, arena.expr_hot.len())
    }

    pub(crate) fn sync_exprs_up_to(&mut self, arena: &GlobalArena, limit: usize) -> R<()> {
        let ckpt = self.checkpoint();
        let res = self.sync_exprs_up_to_inner(arena, limit);
        if res.is_err() {
            self.rollback_ephemeral(ckpt);
        }
        res
    }

    fn sync_exprs_up_to_inner(&mut self, arena: &GlobalArena, limit: usize) -> R<()> {
        let total = arena.expr_hot.len();
        if limit > total {
            return Err(V2Error::invalid(
                "INVALID_EXPR_SYNC",
                format!("sync limit {limit} exceeds arena expr count {total}"),
            ));
        }
        let n = limit;
        if n >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "expression count {n} exceeds 28-bit index limit"
            )));
        }
        if arena.names.len() >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "name count {} exceeds 28-bit index limit",
                arena.names.len()
            )));
        }
        let start = self.synced_exprs;
        if start > n {
            return Err(V2Error::invalid(
                "INVALID_EXPR_SYNC",
                format!("synced_exprs {start} exceeds arena expr count {n}"),
            ));
        }
        if start == n {
            return Ok(());
        }

        let n_u32 = n as u32;
        let new_len = n - start;
        let let_start = self.lets.len();
        self.exprs.reserve(new_len);
        let mut lvl_buf: Vec<u32> = Vec::with_capacity(8);
        let mut mdata_indices: Vec<usize> = Vec::new();

        for (offset, hot) in arena.expr_hot[start..n].iter().enumerate() {
            let idx = start + offset;
            let src = match hot.tag {
                ExprTag::BVar => SrcExpr::new(TAG_BVAR, 0, hot.a),
                ExprTag::Sort => {
                    if (hot.a as usize) >= arena.levels.len() {
                        return Err(V2Error::invalid(
                            "INVALID_LEVEL",
                            format!("LevelId({}) out of bounds in expr {idx}", hot.a),
                        ));
                    }
                    SrcExpr::new(TAG_SORT, 0, hot.a)
                }
                ExprTag::Const => {
                    if (hot.a as usize) >= arena.names.len() {
                        return Err(V2Error::invalid(
                            "INVALID_NAME",
                            format!("NameId({}) out of bounds in Const expr {idx}", hot.a),
                        ));
                    }
                    let list_id = if hot.c == 0 {
                        0
                    } else if hot.c == 1 {
                        let Some(&lid) = arena.cold_levels.get(hot.b as usize) else {
                            return Err(V2Error::invalid(
                                "INVALID_LEVEL_SLICE",
                                format!("Const level slice out of bounds in expr {idx}"),
                            ));
                        };
                        if (lid.0 as usize) >= arena.levels.len() {
                            return Err(V2Error::invalid(
                                "INVALID_LEVEL",
                                format!("LevelId({}) out of bounds in Const expr {idx}", lid.0),
                            ));
                        }
                        self.lists.intern(&[lid.0])
                    } else {
                        let ls = hot.b as usize;
                        let le = ls.saturating_add(hot.c as usize);
                        let Some(slice) = arena.cold_levels.get(ls..le) else {
                            return Err(V2Error::invalid(
                                "INVALID_LEVEL_SLICE",
                                format!("Const level slice out of bounds in expr {idx}"),
                            ));
                        };
                        lvl_buf.clear();
                        for &lid in slice {
                            if (lid.0 as usize) >= arena.levels.len() {
                                return Err(V2Error::invalid(
                                    "INVALID_LEVEL",
                                    format!("LevelId({}) out of bounds in Const expr {idx}", lid.0),
                                ));
                            }
                            lvl_buf.push(lid.0);
                        }
                        self.lists.intern(&lvl_buf)
                    };
                    SrcExpr::new(TAG_CONST, hot.a, list_id)
                }
                ExprTag::App => {
                    if hot.a >= n_u32 || hot.b >= n_u32 {
                        return Err(V2Error::invalid(
                            "INVALID_EXPR",
                            format!("App child out of bounds in expr {idx}"),
                        ));
                    }
                    SrcExpr::new(TAG_APP, hot.a, hot.b)
                }
                ExprTag::Lam => {
                    if hot.a >= n_u32 || hot.b >= n_u32 {
                        return Err(V2Error::invalid(
                            "INVALID_EXPR",
                            format!("Lam child out of bounds in expr {idx}"),
                        ));
                    }
                    SrcExpr::new(TAG_LAM, hot.a, hot.b)
                }
                ExprTag::ForallE => {
                    if hot.a >= n_u32 || hot.b >= n_u32 {
                        return Err(V2Error::invalid(
                            "INVALID_EXPR",
                            format!("ForallE child out of bounds in expr {idx}"),
                        ));
                    }
                    SrcExpr::new(TAG_PI, hot.a, hot.b)
                }
                ExprTag::LetE => {
                    if hot.a >= n_u32 || hot.b >= n_u32 || hot.c >= n_u32 {
                        return Err(V2Error::invalid(
                            "INVALID_EXPR",
                            format!("LetE child out of bounds in expr {idx}"),
                        ));
                    }
                    let let_idx = self.lets.len();
                    if let_idx >= MAX_28BIT {
                        return Err(V2Error::declined("Let node count exceeds 28-bit limit"));
                    }
                    self.lets.push((hot.a, hot.b));
                    SrcExpr::new(TAG_LET, let_idx as u32, hot.c)
                }
                ExprTag::LitNat => {
                    if hot.c == 0 {
                        if hot.b == 0 {
                            SrcExpr::new(TAG_NAT, NAT_INLINE_U32, hot.a)
                        } else {
                            let v = u64::from(hot.a) | (u64::from(hot.b) << 32);
                            let idx64 = u32::try_from(self.nat64s.len())
                                .map_err(|_| V2Error::declined("nat64 literal table overflow"))?;
                            self.nat64s.push(v);
                            SrcExpr::new(TAG_NAT, NAT_TABLE_U64, idx64)
                        }
                    } else {
                        let big_idx = hot.c - 1;
                        if (big_idx as usize) >= arena.cold_bignats.len() {
                            return Err(V2Error::invalid(
                                "INVALID_BIGNAT",
                                format!("cold_bignats index {big_idx} out of bounds"),
                            ));
                        }
                        SrcExpr::new(TAG_NAT, NAT_COLD_BIG, big_idx)
                    }
                }
                ExprTag::LitStr => {
                    if (hot.a as usize) >= arena.cold_strings.len() {
                        return Err(V2Error::invalid(
                            "INVALID_STRING",
                            format!("cold_strings index {} out of bounds", hot.a),
                        ));
                    }
                    SrcExpr::new(TAG_STR, 0, hot.a)
                }
                ExprTag::Proj => {
                    if hot.c >= n_u32 {
                        return Err(V2Error::invalid(
                            "INVALID_EXPR",
                            format!("Proj child out of bounds in expr {idx}"),
                        ));
                    }
                    let proj_idx = self.projs.len();
                    if proj_idx >= MAX_28BIT {
                        return Err(V2Error::declined("Proj node count exceeds 28-bit limit"));
                    }
                    self.projs.push((hot.a, hot.b));
                    SrcExpr::new(TAG_PROJ, proj_idx as u32, hot.c)
                }
                ExprTag::MData => {
                    mdata_indices.push(idx);
                    SrcExpr::new(TAG_INVALID, 0, 0)
                }
                ExprTag::FVar => SrcExpr::new(TAG_FVAR, 0, hot.a),
            };
            self.exprs.push(src.raw());
        }

        // Canonically rewrite children pointing to `MData` so `ExprId` pointer equality
        // and `ValueCache` keys never fragment across `MData` wrappers.
        if !mdata_indices.is_empty() {
            self.has_any_mdata = true;
            self.mdata_target.reserve(mdata_indices.len());
        }
        if self.has_any_mdata {
            let words = n.div_ceil(64);
            if self.mdata_bits.len() < words {
                self.mdata_bits.resize(words, 0);
            }
            for &idx in &mdata_indices {
                let inner = strip_mdata(arena, idx as u32)?;
                if (inner as usize) >= n {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("MData target ExprId({inner}) exceeds synced prefix {n}"),
                    ));
                }
                self.mdata_bits[idx >> 6] |= 1u64 << (idx & 63);
                self.mdata_target.insert(idx as u32, inner);
            }
            let bits = &self.mdata_bits;
            let targets = &self.mdata_target;
            let resolve = |id: u32| -> u32 {
                if (bits[(id as usize) >> 6] & (1u64 << (id & 63))) != 0 {
                    targets[&id]
                } else {
                    id
                }
            };
            for slot in &mut self.exprs[start..n] {
                let cur = SrcExpr::from_raw(*slot);
                match cur.tag() {
                    TAG_APP | TAG_LAM | TAG_PI => {
                        let a = resolve(cur.a());
                        let b = resolve(cur.b());
                        if a != cur.a() || b != cur.b() {
                            *slot = SrcExpr::new(cur.tag(), a, b).raw();
                        }
                    }
                    TAG_LET | TAG_PROJ => {
                        let b = resolve(cur.b());
                        if b != cur.b() {
                            *slot = SrcExpr::new(cur.tag(), cur.a(), b).raw();
                        }
                    }
                    _ => {}
                }
            }
            for (ty, val) in &mut self.lets[let_start..] {
                *ty = resolve(*ty);
                *val = resolve(*val);
            }
            for idx in mdata_indices {
                let inner = self.mdata_target[&(idx as u32)];
                self.exprs[idx] = self.exprs[inner as usize];
            }
        }

        self.synced_exprs = n;
        Ok(())
    }

    pub(crate) fn sync_decls(
        &mut self,
        arena: &GlobalArena,
        decl_start: usize,
        policy: CheckPolicy,
    ) -> R<SyncWaveDelta> {
        self.sync_decls_tracked(arena, decl_start, policy, None, None)
    }

    pub(crate) fn sync_decls_tracked(
        &mut self,
        arena: &GlobalArena,
        decl_start: usize,
        policy: CheckPolicy,
        mut by_name_undo: Option<&mut Vec<(u32, u32)>>,
        ephemeral_theorem_slots: Option<&FxHashSet<usize>>,
    ) -> R<SyncWaveDelta> {
        if arena.decls.len() >= PARTIAL_BIT as usize {
            return Err(V2Error::invalid(
                "TOO_MANY_DECLS",
                format!(
                    "declaration count {} exceeds 31-bit capacity",
                    arena.decls.len()
                ),
            ));
        }
        if decl_start != self.synced_decls || decl_start > arena.decls.len() {
            return Err(V2Error::invalid(
                "INVALID_WAVE_RANGE",
                format!(
                    "decl_start {decl_start} does not match synced_decls {} (arena has {} decls)",
                    self.synced_decls,
                    arena.decls.len()
                ),
            ));
        }

        let target_names = arena.names.len().max(1);
        if self.by_name.len() < target_names {
            self.by_name.resize(target_names, u32::MAX);
        }

        self.refresh_well_known(arena);
        let well_known = self.cached_well_known;
        let mut lvl_buf: Vec<u32> = Vec::with_capacity(8);
        let decls_start = self.decls.len();
        let groups_start = self.groups.len();
        let partials_start = self.compiler_partials.len();
        let mut wave_unsafe_skipped = 0usize;
        let mut wave_trust_axioms = 0usize;
        let mut wave_inductive_blocks = 0usize;

        let mut prev_block_end = decl_start;
        for &span in &arena.inductive_blocks[self.synced_blocks..] {
            if (span.types_start as usize) < prev_block_end
                || span.types_start >= span.types_end
                || span.types_end != span.ctors_start
                || span.ctors_start > span.ctors_end
                || span.ctors_end != span.recs_start
                || span.recs_start > span.recs_end
                || (span.recs_end as usize) > arena.decls.len()
            {
                return Err(V2Error::invalid(
                    "INVALID_IND_BLOCK_SPAN",
                    "malformed, overlapping, or unsorted inductive block span",
                ));
            }
            prev_block_end = span.recs_end as usize;
        }

        let mut block_idx = self.synced_blocks;
        let mut decl_idx = decl_start;
        while decl_idx < arena.decls.len() {
            if let Some(span) = arena.inductive_blocks.get(block_idx).copied() {
                if (span.types_start as usize) < decl_start {
                    return Err(V2Error::invalid(
                        "INVALID_IND_BLOCK_SPAN",
                        "inductive block span starts before current wave",
                    ));
                }
                if span.types_start as usize == decl_idx {
                    if span.types_start >= span.types_end
                        || span.types_end != span.ctors_start
                        || span.ctors_start > span.ctors_end
                        || span.ctors_end != span.recs_start
                        || span.recs_start > span.recs_end
                        || (span.recs_end as usize) > arena.decls.len()
                    {
                        return Err(V2Error::invalid(
                            "INVALID_IND_BLOCK_SPAN",
                            "malformed inductive block span",
                        ));
                    }
                    let block_slice =
                        &arena.decls[span.types_start as usize..span.recs_end as usize];
                    let any_unsafe = block_slice.iter().any(is_decl_unsafe);
                    if any_unsafe {
                        match policy {
                            CheckPolicy::StrictArena => {
                                let uname = block_slice
                                    .iter()
                                    .find(|d| is_decl_unsafe(d))
                                    .map(|d| format_name(arena, d.name()))
                                    .unwrap_or_default();
                                return Err(V2Error::invalid(
                                    "UNSAFE_IND",
                                    format!("unsafe inductive declaration: {uname}"),
                                ));
                            }
                            CheckPolicy::OleanLibrary => {
                                for bd in block_slice {
                                    register_name(
                                        arena,
                                        &mut self.by_name,
                                        bd.name(),
                                        SKIPPED_UNSAFE,
                                        false,
                                        &mut by_name_undo,
                                    )?;
                                }
                                wave_unsafe_skipped += block_slice.len();
                                decl_idx = span.recs_end as usize;
                                block_idx += 1;
                                continue;
                            }
                        }
                    }

                    let group_id = self.groups.len() as u32;
                    let group_first = self.decls.len() as u32;
                    for raw_idx in span.types_start..span.recs_end {
                        let d = &arena.decls[raw_idx as usize];
                        let name = d.name();
                        let new_id = self.decls.len() as u32;
                        register_name(
                            arena,
                            &mut self.by_name,
                            name,
                            new_id,
                            false,
                            &mut by_name_undo,
                        )?;
                        let entry = match d {
                            Decl::Inductive(info) => {
                                check_dup_level_params(arena, info.name, &info.level_params)?;
                                let ty = check_decl_root_expr(
                                    arena,
                                    info.name,
                                    &info.level_params,
                                    info.ty,
                                )?;
                                let params = intern_name_list(
                                    &mut self.lists,
                                    &mut lvl_buf,
                                    &info.level_params,
                                );
                                let ind_id = self.inds.len() as u32;
                                let (returns_prop, returns_type) = info
                                    .num_params
                                    .checked_add(info.num_indices)
                                    .map_or((false, false), |n| {
                                        classify_ind_sort(&self.exprs, &arena.levels, ty, n)
                                    });
                                self.inds.push(IndEntry {
                                    params: info.num_params,
                                    indices: info.num_indices,
                                    nested: info.num_nested,
                                    rec: info.is_rec,
                                    reflexive: info.is_reflexive,
                                    returns_prop,
                                    returns_type,
                                    ctors: info.ctors.iter().map(|c| c.0).collect(),
                                    all: info.all.iter().map(|a| a.0).collect(),
                                });
                                DeclEntry {
                                    name: info.name.0,
                                    params,
                                    ty,
                                    kind: DeclKind::Ind(ind_id),
                                    group: group_id,
                                }
                            }
                            Decl::Constructor(info) => {
                                check_dup_level_params(arena, info.name, &info.level_params)?;
                                let ty = check_decl_root_expr(
                                    arena,
                                    info.name,
                                    &info.level_params,
                                    info.ty,
                                )?;
                                let params = intern_name_list(
                                    &mut self.lists,
                                    &mut lvl_buf,
                                    &info.level_params,
                                );
                                let ctor_id = self.ctors.len() as u32;
                                self.ctors.push(CtorEntry {
                                    induct: info.indep_ind.0,
                                    idx: info.cidx,
                                    params: info.num_params,
                                    fields: info.num_fields,
                                });
                                DeclEntry {
                                    name: info.name.0,
                                    params,
                                    ty,
                                    kind: DeclKind::Ctor(ctor_id),
                                    group: group_id,
                                }
                            }
                            Decl::Recursor(info) => {
                                check_dup_level_params(arena, info.name, &info.level_params)?;
                                let ty = check_decl_root_expr(
                                    arena,
                                    info.name,
                                    &info.level_params,
                                    info.ty,
                                )?;
                                let params = intern_name_list(
                                    &mut self.lists,
                                    &mut lvl_buf,
                                    &info.level_params,
                                );
                                let mut rules = Vec::with_capacity(info.rules.len());
                                for rule in info.rules.iter() {
                                    let rhs = check_decl_root_expr(
                                        arena,
                                        info.name,
                                        &info.level_params,
                                        rule.rhs,
                                    )?;
                                    let n_prefix = info
                                        .num_params
                                        .saturating_add(info.num_motives)
                                        .saturating_add(info.num_minors);
                                    let (simple_minor, rec_field) = detect_rec_rule_shape(
                                        &self.exprs,
                                        &self.lists,
                                        &arena.levels,
                                        info.name.0,
                                        &info.level_params,
                                        info.num_indices,
                                        rhs,
                                        n_prefix,
                                        rule.nfields,
                                    );
                                    rules.push(RecRuleEntry {
                                        ctor: rule.ctor.0,
                                        fields: rule.nfields,
                                        rhs,
                                        simple_minor,
                                        rec_field,
                                    });
                                }
                                let rec_id = self.recs.len() as u32;
                                self.recs.push(RecEntry {
                                    name: info.name.0,
                                    params: info.num_params,
                                    indices: info.num_indices,
                                    motives: info.num_motives,
                                    minors: info.num_minors,
                                    k: info.k,
                                    rules: rules.into_boxed_slice(),
                                    all: info.all.iter().map(|a| a.0).collect(),
                                });
                                DeclEntry {
                                    name: info.name.0,
                                    params,
                                    ty,
                                    kind: DeclKind::Rec(rec_id),
                                    group: group_id,
                                }
                            }
                            Decl::Axiom { .. }
                            | Decl::Definition { .. }
                            | Decl::Theorem { .. }
                            | Decl::Opaque { .. }
                            | Decl::Quot { .. } => {
                                return Err(V2Error::invalid(
                                    "INVALID_IND_BLOCK_SPAN",
                                    "non-inductive declaration inside inductive block",
                                ));
                            }
                        };
                        self.decls.push(entry);
                    }
                    let group_end = self.decls.len() as u32;
                    self.groups.push(Group {
                        first: group_first,
                        end: group_end,
                    });
                    wave_inductive_blocks += 1;
                    decl_idx = span.recs_end as usize;
                    block_idx += 1;
                    continue;
                }
            }

            let d = &arena.decls[decl_idx];
            match d {
                Decl::Axiom {
                    name,
                    level_params,
                    ty,
                    is_unsafe,
                } => {
                    if well_known.is_decline_axiom(*name) {
                        match policy {
                            CheckPolicy::StrictArena => {
                                self.first_decline = Some(*name);
                                break;
                            }
                            CheckPolicy::OleanLibrary => {
                                wave_trust_axioms += 1;
                            }
                        }
                    }
                    if *is_unsafe {
                        match policy {
                            CheckPolicy::StrictArena => {
                                return Err(V2Error::invalid(
                                    "UNSAFE_AXIOM",
                                    format!("unsafe axiom: {}", format_name(arena, *name)),
                                ));
                            }
                            CheckPolicy::OleanLibrary => {
                                register_name(
                                    arena,
                                    &mut self.by_name,
                                    *name,
                                    SKIPPED_UNSAFE,
                                    false,
                                    &mut by_name_undo,
                                )?;
                                wave_unsafe_skipped += 1;
                                decl_idx += 1;
                                continue;
                            }
                        }
                    }
                    let new_id = self.decls.len() as u32;
                    register_name(
                        arena,
                        &mut self.by_name,
                        *name,
                        new_id,
                        false,
                        &mut by_name_undo,
                    )?;
                    check_dup_level_params(arena, *name, level_params)?;
                    let ty_src = check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    let group_id = self.groups.len() as u32;
                    self.decls.push(DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_src,
                        kind: DeclKind::Axiom,
                        group: group_id,
                    });
                    self.groups.push(Group {
                        first: new_id,
                        end: new_id + 1,
                    });
                }
                Decl::Definition {
                    name,
                    level_params,
                    ty,
                    val,
                    hints,
                    safety,
                    all,
                } => {
                    match (policy, *safety) {
                        (CheckPolicy::StrictArena, DefinitionSafety::Safe) => {}
                        (
                            CheckPolicy::StrictArena,
                            DefinitionSafety::Unsafe | DefinitionSafety::Partial,
                        ) => {
                            return Err(V2Error::invalid(
                                "UNSAFE_DEF",
                                format!(
                                    "non-safe definition {} ({safety:?})",
                                    format_name(arena, *name)
                                ),
                            ));
                        }
                        (CheckPolicy::OleanLibrary, DefinitionSafety::Unsafe) => {
                            register_name(
                                arena,
                                &mut self.by_name,
                                *name,
                                SKIPPED_UNSAFE,
                                false,
                                &mut by_name_undo,
                            )?;
                            wave_unsafe_skipped += 1;
                            decl_idx += 1;
                            continue;
                        }
                        (CheckPolicy::OleanLibrary, DefinitionSafety::Partial) => {
                            if is_compiler_partial(arena, d) {
                                let pidx = self.compiler_partials.len() as u32;
                                if pidx >= PARTIAL_BIT {
                                    return Err(V2Error::invalid(
                                        "TOO_MANY_DECLS",
                                        "compiler partial count exceeds 31-bit capacity",
                                    ));
                                }
                                register_name(
                                    arena,
                                    &mut self.by_name,
                                    *name,
                                    PARTIAL_BIT | pidx,
                                    false,
                                    &mut by_name_undo,
                                )?;
                                check_dup_level_params(arena, *name, level_params)?;
                                let ty_src = check_decl_root_expr(arena, *name, level_params, *ty)?;
                                let val_src =
                                    check_decl_root_expr(arena, *name, level_params, *val)?;
                                let params =
                                    intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                                self.compiler_partials.push(DeclEntry {
                                    name: name.0,
                                    params,
                                    ty: ty_src,
                                    kind: DeclKind::Opaque(val_src),
                                    group: u32::MAX,
                                });
                                decl_idx += 1;
                                continue;
                            }
                        }
                        (CheckPolicy::OleanLibrary, DefinitionSafety::Safe) => {}
                    }
                    let new_id = self.decls.len() as u32;
                    register_name(
                        arena,
                        &mut self.by_name,
                        *name,
                        new_id,
                        false,
                        &mut by_name_undo,
                    )?;
                    check_dup_level_params(arena, *name, level_params)?;
                    check_decl_all(arena, *name, all)?;
                    let ty_src = check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let val_src = check_decl_root_expr(arena, *name, level_params, *val)?;
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    let kind = if *safety == DefinitionSafety::Partial {
                        DeclKind::Opaque(val_src)
                    } else {
                        let height = match *hints {
                            ReducibilityHints::Opaque => 0,
                            ReducibilityHints::Abbrev => u32::MAX,
                            ReducibilityHints::Regular(h) => h,
                        };
                        let fast = classify_def_fast(&self.exprs, &arena.expr_uses, val_src);
                        DeclKind::Def {
                            rhs: val_src,
                            height,
                            fast,
                        }
                    };
                    let group_id = self.groups.len() as u32;
                    self.decls.push(DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_src,
                        kind,
                        group: group_id,
                    });
                    self.groups.push(Group {
                        first: new_id,
                        end: new_id + 1,
                    });
                }
                Decl::Theorem {
                    name,
                    level_params,
                    ty,
                    val,
                    all,
                } => {
                    let new_id = self.decls.len() as u32;
                    register_name(
                        arena,
                        &mut self.by_name,
                        *name,
                        new_id,
                        false,
                        &mut by_name_undo,
                    )?;
                    check_dup_level_params(arena, *name, level_params)?;
                    check_decl_all(arena, *name, all)?;
                    let ty_src = check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let kind = if ephemeral_theorem_slots.is_some_and(|set| set.contains(&decl_idx))
                    {
                        DeclKind::Axiom
                    } else {
                        let val_src = check_decl_root_expr(arena, *name, level_params, *val)?;
                        DeclKind::Thm(val_src)
                    };
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    let group_id = self.groups.len() as u32;
                    self.decls.push(DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_src,
                        kind,
                        group: group_id,
                    });
                    self.groups.push(Group {
                        first: new_id,
                        end: new_id + 1,
                    });
                }
                Decl::Opaque {
                    name,
                    level_params,
                    ty,
                    val,
                    is_unsafe,
                    all,
                } => {
                    if *is_unsafe {
                        match policy {
                            CheckPolicy::StrictArena => {
                                return Err(V2Error::invalid(
                                    "UNSAFE_OPAQUE",
                                    format!("unsafe opaque: {}", format_name(arena, *name)),
                                ));
                            }
                            CheckPolicy::OleanLibrary => {
                                register_name(
                                    arena,
                                    &mut self.by_name,
                                    *name,
                                    SKIPPED_UNSAFE,
                                    false,
                                    &mut by_name_undo,
                                )?;
                                wave_unsafe_skipped += 1;
                                decl_idx += 1;
                                continue;
                            }
                        }
                    }
                    let new_id = self.decls.len() as u32;
                    register_name(
                        arena,
                        &mut self.by_name,
                        *name,
                        new_id,
                        false,
                        &mut by_name_undo,
                    )?;
                    check_dup_level_params(arena, *name, level_params)?;
                    check_decl_all(arena, *name, all)?;
                    let ty_src = check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let val_src = check_decl_root_expr(arena, *name, level_params, *val)?;
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    let group_id = self.groups.len() as u32;
                    self.decls.push(DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_src,
                        kind: DeclKind::Opaque(val_src),
                        group: group_id,
                    });
                    self.groups.push(Group {
                        first: new_id,
                        end: new_id + 1,
                    });
                }
                Decl::Quot {
                    name,
                    level_params,
                    ty,
                    kind,
                } => {
                    let new_id = self.decls.len() as u32;
                    register_name(
                        arena,
                        &mut self.by_name,
                        *name,
                        new_id,
                        true,
                        &mut by_name_undo,
                    )?;
                    check_dup_level_params(arena, *name, level_params)?;
                    let ty_src = check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    let group_id = self.groups.len() as u32;
                    self.decls.push(DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_src,
                        kind: DeclKind::Quot(*kind),
                        group: group_id,
                    });
                    self.groups.push(Group {
                        first: new_id,
                        end: new_id + 1,
                    });
                }
                Decl::Inductive(_) | Decl::Constructor(_) | Decl::Recursor(_) => {
                    return Err(V2Error::invalid(
                        "ORPHAN_IND_DECL",
                        "inductive/constructor/recursor declaration outside inductive block",
                    ));
                }
            }
            decl_idx += 1;
        }

        if self.first_decline.is_none() && block_idx != arena.inductive_blocks.len() {
            return Err(V2Error::invalid(
                "INVALID_IND_BLOCK_SPAN",
                "inductive block span did not align with declaration stream",
            ));
        }

        self.sync_name_flags_delta(decls_start, partials_start);
        self.unsafe_skipped += wave_unsafe_skipped;
        self.trust_axioms += wave_trust_axioms;
        self.inductive_block_count += wave_inductive_blocks;
        self.synced_decls = arena.decls.len();
        self.synced_blocks = block_idx;

        Ok(SyncWaveDelta {
            groups_start,
            partials_start,
            unsafe_skipped: wave_unsafe_skipped,
            trust_axioms: wave_trust_axioms,
            inductive_blocks: wave_inductive_blocks,
        })
    }

    pub(crate) fn translate_theorem_decl(
        &mut self,
        arena: &GlobalArena,
        td: &Decl,
    ) -> R<DeclEntry> {
        let Decl::Theorem {
            name,
            level_params,
            ty,
            val,
            all: _,
        } = td
        else {
            return Err(V2Error::invalid(
                "INVALID_EXTRA_THEOREM",
                format!(
                    "expected Theorem declaration, got {}",
                    format_name(arena, td.name())
                ),
            ));
        };
        check_dup_level_params(arena, *name, level_params)
            .map_err(|e| e.at(&format_name(arena, *name)))?;
        let ty_src = check_decl_root_expr(arena, *name, level_params, *ty)
            .map_err(|e| e.at(&format_name(arena, *name)))?;
        let val_src = check_decl_root_expr(arena, *name, level_params, *val)
            .map_err(|e| e.at(&format_name(arena, *name)))?;
        let mut lvl_buf: Vec<u32> = Vec::with_capacity(level_params.len());
        let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
        Ok(DeclEntry {
            name: name.0,
            params,
            ty: ty_src,
            kind: DeclKind::Thm(val_src),
            group: self.groups.len() as u32,
        })
    }

    pub(crate) fn checkpoint(&self) -> OwnedCheckpoint {
        OwnedCheckpoint {
            exprs_len: self.exprs.len(),
            lets_len: self.lets.len(),
            projs_len: self.projs.len(),
            nat64s_len: self.nat64s.len(),
            lists: self.lists.checkpoint(),
            cached_well_known: self.cached_well_known,
            cached_type_anns: self.cached_type_anns,
            cached_wk_names_len: self.cached_wk_names_len,
        }
    }

    pub(crate) fn rollback_ephemeral(&mut self, ckpt: OwnedCheckpoint) {
        #[inline]
        fn shrink_tail<T>(v: &mut Vec<T>, max_slack: usize, target_slack: usize) {
            let len = v.len();
            if v.capacity() > len.saturating_add(len / 2).saturating_add(max_slack) {
                v.shrink_to(len.saturating_add(len / 4).saturating_add(target_slack));
            }
        }

        self.exprs.truncate(ckpt.exprs_len);
        shrink_tail(&mut self.exprs, 262_144, 65_536);
        self.lets.truncate(ckpt.lets_len);
        shrink_tail(&mut self.lets, 16_384, 4_096);
        self.projs.truncate(ckpt.projs_len);
        shrink_tail(&mut self.projs, 16_384, 4_096);
        self.nat64s.truncate(ckpt.nat64s_len);
        shrink_tail(&mut self.nat64s, 4_096, 1_024);
        if !self.mdata_bits.is_empty() {
            let words = ckpt.exprs_len.div_ceil(64);
            self.mdata_bits.truncate(words);
            let rem = ckpt.exprs_len & 63;
            if rem != 0 {
                if let Some(last) = self.mdata_bits.last_mut() {
                    *last &= (1u64 << rem) - 1;
                }
            }
            shrink_tail(&mut self.mdata_bits, 8_192, 4_096);
        }
        if !self.mdata_target.is_empty() {
            self.mdata_target
                .retain(|&k, _| (k as usize) < ckpt.exprs_len);
            let len = self.mdata_target.len();
            if len == 0 {
                if self.mdata_target.capacity() > 4_096 {
                    self.mdata_target = FxHashMap::default();
                }
            } else if self.mdata_target.capacity()
                > len.saturating_add(len / 2).saturating_add(4_096)
            {
                self.mdata_target
                    .shrink_to(len.saturating_add(len / 4).saturating_add(1_024));
            }
        }
        self.has_any_mdata = !self.mdata_target.is_empty();
        self.lists.rollback(ckpt.lists);
        self.synced_exprs = ckpt.exprs_len;
        self.cached_well_known = ckpt.cached_well_known;
        self.cached_type_anns = ckpt.cached_type_anns;
        self.cached_wk_names_len = ckpt.cached_wk_names_len;
    }

    pub(crate) fn full_checkpoint(&self) -> OwnedFullCheckpoint {
        OwnedFullCheckpoint {
            expr: self.checkpoint(),
            decls_len: self.decls.len(),
            partials_len: self.compiler_partials.len(),
            inds_len: self.inds.len(),
            ctors_len: self.ctors.len(),
            recs_len: self.recs.len(),
            groups_len: self.groups.len(),
            by_name_len: self.by_name.len(),
            extra_theorems_len: self.extra_theorems.len(),
            first_decline: self.first_decline,
            unsafe_skipped: self.unsafe_skipped,
            trust_axioms: self.trust_axioms,
            inductive_block_count: self.inductive_block_count,
            synced_decls: self.synced_decls,
            synced_blocks: self.synced_blocks,
        }
    }

    pub(crate) fn rollback_full(
        &mut self,
        ckpt: OwnedFullCheckpoint,
        by_name_undo: &mut Vec<(u32, u32)>,
        decl_upgrade_undo: &mut Vec<(usize, DeclEntry)>,
    ) {
        for (v2_idx, old_entry) in decl_upgrade_undo.drain(..).rev() {
            if v2_idx < self.decls.len() {
                self.decls[v2_idx] = old_entry;
                let ni = old_entry.name as usize;
                if ni < self.name_flags.len() {
                    self.name_flags[ni] = decl_kind_flag(old_entry.kind, &self.inds);
                }
            }
        }
        for (name_idx, prev) in by_name_undo.drain(..).rev() {
            let ni = name_idx as usize;
            if ni < self.by_name.len() {
                self.by_name[ni] = prev;
                if ni < self.name_flags.len() {
                    self.name_flags[ni] = self.flag_for_encoded(prev);
                }
            }
        }
        self.by_name.truncate(ckpt.by_name_len);
        self.name_flags.truncate(ckpt.by_name_len);
        if self.name_flags.capacity()
            > self
                .name_flags
                .len()
                .saturating_mul(2)
                .saturating_add(16_384)
        {
            self.name_flags.shrink_to(self.name_flags.len() + 4_096);
        }
        if self.by_name.capacity() > self.by_name.len().saturating_mul(2).saturating_add(16_384) {
            self.by_name.shrink_to(self.by_name.len() + 4_096);
        }
        self.decls.truncate(ckpt.decls_len);
        if self.decls.capacity() > self.decls.len().saturating_mul(2).saturating_add(16_384) {
            self.decls.shrink_to(self.decls.len() + 4_096);
        }
        self.compiler_partials.truncate(ckpt.partials_len);
        self.inds.truncate(ckpt.inds_len);
        self.ctors.truncate(ckpt.ctors_len);
        self.recs.truncate(ckpt.recs_len);
        self.groups.truncate(ckpt.groups_len);
        if self.groups.capacity() > self.groups.len().saturating_mul(2).saturating_add(16_384) {
            self.groups.shrink_to(self.groups.len() + 4_096);
        }
        self.extra_theorems.truncate(ckpt.extra_theorems_len);
        self.first_decline = ckpt.first_decline;
        self.unsafe_skipped = ckpt.unsafe_skipped;
        self.trust_axioms = ckpt.trust_axioms;
        self.inductive_block_count = ckpt.inductive_block_count;
        self.synced_decls = ckpt.synced_decls;
        self.synced_blocks = ckpt.synced_blocks;
        self.rollback_ephemeral(ckpt.expr);
    }

    #[inline]
    fn flag_for_encoded(&self, encoded: u32) -> u8 {
        if encoded == u32::MAX || encoded == SKIPPED_UNSAFE {
            return 0;
        }
        let kind = if (encoded & PARTIAL_BIT) != 0 {
            self.compiler_partials[(encoded & !PARTIAL_BIT) as usize].kind
        } else {
            self.decls[encoded as usize].kind
        };
        decl_kind_flag(kind, &self.inds)
    }

    pub(crate) fn sync_name_flags_delta(&mut self, decls_start: usize, partials_start: usize) {
        if self.name_flags.len() < self.by_name.len() {
            self.name_flags.resize(self.by_name.len(), 0);
        }
        for &d in &self.decls[decls_start..] {
            let ni = d.name as usize;
            if ni < self.name_flags.len() {
                self.name_flags[ni] = decl_kind_flag(d.kind, &self.inds);
            }
        }
        for &d in &self.compiler_partials[partials_start..] {
            let ni = d.name as usize;
            if ni < self.name_flags.len() {
                self.name_flags[ni] = decl_kind_flag(d.kind, &self.inds);
            }
        }
    }

    #[inline]
    pub(crate) fn set_decl_kind(&mut self, v2_idx: usize, kind: DeclKind) {
        self.decls[v2_idx].kind = kind;
        let ni = self.decls[v2_idx].name as usize;
        if ni >= self.name_flags.len() {
            self.name_flags.resize(ni + 1, 0);
        }
        self.name_flags[ni] = decl_kind_flag(kind, &self.inds);
    }

    pub(crate) fn rebuild_name_flags(&mut self) {
        self.name_flags.clear();
        self.name_flags.resize(self.by_name.len(), 0);
        for &d in &self.decls {
            let ni = d.name as usize;
            if ni < self.name_flags.len() {
                self.name_flags[ni] = decl_kind_flag(d.kind, &self.inds);
            }
        }
        for &d in &self.compiler_partials {
            let ni = d.name as usize;
            if ni < self.name_flags.len() {
                self.name_flags[ni] = decl_kind_flag(d.kind, &self.inds);
            }
        }
    }

    pub(crate) fn freeze(&mut self) {
        self.lists.freeze();
        self.lets.shrink_to_fit();
        self.projs.shrink_to_fit();
        self.nat64s.shrink_to_fit();
        self.groups.shrink_to_fit();
        self.mdata_bits = Vec::new();
        self.mdata_target = FxHashMap::default();
    }

    pub(crate) fn view<'a>(&'a self, arena: &'a GlobalArena) -> ProgramView<'a> {
        let uses: Cow<'a, [u16]> = if arena.expr_uses.len() >= self.exprs.len() {
            Cow::Borrowed(&arena.expr_uses[..self.exprs.len()])
        } else {
            Cow::Owned(compute_uses_fallback(
                &self.exprs,
                &self.lets,
                &arena.levels,
                &self.lists,
            ))
        };
        let (well_known, type_anns) = if arena.names.len() == self.cached_wk_names_len {
            (self.cached_well_known, self.cached_type_anns)
        } else {
            let mut wk = if arena.names.len() > self.cached_wk_names_len {
                let mut copy = self.cached_well_known;
                copy.refresh_from_arena(arena);
                copy
            } else {
                WellKnownNames::from_arena(arena)
            };
            if self.cached_wk_names_len == 0 {
                wk = WellKnownNames::from_arena(arena);
            }
            let ta = [
                self.cached_type_anns[0]
                    .filter(|_| arena.names.len() >= self.cached_wk_names_len)
                    .or_else(|| arena.lookup_name_path(&["outParam"]).map(|n| n.0)),
                self.cached_type_anns[1]
                    .filter(|_| arena.names.len() >= self.cached_wk_names_len)
                    .or_else(|| arena.lookup_name_path(&["semiOutParam"]).map(|n| n.0)),
                self.cached_type_anns[2]
                    .filter(|_| arena.names.len() >= self.cached_wk_names_len)
                    .or_else(|| arena.lookup_name_path(&["optParam"]).map(|n| n.0)),
                self.cached_type_anns[3]
                    .filter(|_| arena.names.len() >= self.cached_wk_names_len)
                    .or_else(|| arena.lookup_name_path(&["autoParam"]).map(|n| n.0)),
            ];
            (wk, ta)
        };
        ProgramView {
            owned: self,
            cold: ColdNames::Arena(arena),
            exprs: &self.exprs,
            decls: &self.decls,
            by_name: &self.by_name,
            name_flags: &self.name_flags,
            uses,
            big: &arena.cold_bignats,
            strings: &arena.cold_strings,
            levels: &arena.levels,
            well_known,
            type_anns,
        }
    }

    /// Translate only the declaration subset `ordered_decls` and their reachable expression
    /// sub-DAG into a compact self-contained `OwnedProgram` (used by non-TCB `flk-builtins-audit`).
    pub(crate) fn from_arena_subset(
        arena: &GlobalArena,
        ordered_decls: &[DeclId],
    ) -> R<(Self, Vec<u16>, FxHashMap<u32, E>)> {
        if arena.names.len() >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "name count {} exceeds 28-bit index limit",
                arena.names.len()
            )));
        }
        let mut owned = Self::new();
        owned.lists = Lists::with_singletons(arena.levels.len());
        owned.by_name.resize(arena.names.len().max(1), u32::MAX);
        let mut uses: Vec<u16> = Vec::new();
        let mut expr_map: FxHashMap<u32, E> = FxHashMap::default();
        let mut lvl_buf: Vec<u32> = Vec::with_capacity(8);
        let has_arena_uses = arena.expr_uses.len() == arena.expr_hot.len();

        let strip_mdata_local = |mut cur: ExprId| -> ExprId {
            let mut hops = 0usize;
            while hops < 1024 {
                let Some(hot) = arena.expr_hot.get(cur.0 as usize) else {
                    break;
                };
                if hot.tag == ExprTag::MData {
                    cur = ExprId(hot.a);
                    hops += 1;
                } else {
                    break;
                }
            }
            cur
        };

        let translate_expr = |root: ExprId,
                              owned: &mut OwnedProgram,
                              uses: &mut Vec<u16>,
                              expr_map: &mut FxHashMap<u32, E>,
                              lvl_buf: &mut Vec<u32>|
         -> R<E> {
            let root = strip_mdata_local(root);
            if let Some(&e) = expr_map.get(&root.0) {
                return Ok(e);
            }
            let mut work: Vec<(ExprId, bool)> = vec![(root, false)];
            let mut visiting: FxHashSet<u32> = FxHashSet::default();
            while let Some((raw, done)) = work.pop() {
                let id = strip_mdata_local(raw);
                if expr_map.contains_key(&id.0) {
                    continue;
                }
                let Some(&hot) = arena.expr_hot.get(id.0 as usize) else {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("expression id {} out of bounds", id.0),
                    ));
                };
                if !done {
                    match hot.tag {
                        ExprTag::App | ExprTag::Lam | ExprTag::ForallE => {
                            if !visiting.insert(id.0) {
                                return Err(V2Error::invalid(
                                    "CYCLIC_EXPR",
                                    format!("cyclic expression graph at ExprId({})", id.0),
                                ));
                            }
                            work.push((id, true));
                            work.push((ExprId(hot.b), false));
                            work.push((ExprId(hot.a), false));
                            continue;
                        }
                        ExprTag::LetE => {
                            if !visiting.insert(id.0) {
                                return Err(V2Error::invalid(
                                    "CYCLIC_EXPR",
                                    format!("cyclic expression graph at ExprId({})", id.0),
                                ));
                            }
                            work.push((id, true));
                            work.push((ExprId(hot.c), false));
                            work.push((ExprId(hot.b), false));
                            work.push((ExprId(hot.a), false));
                            continue;
                        }
                        ExprTag::Proj => {
                            if !visiting.insert(id.0) {
                                return Err(V2Error::invalid(
                                    "CYCLIC_EXPR",
                                    format!("cyclic expression graph at ExprId({})", id.0),
                                ));
                            }
                            work.push((id, true));
                            work.push((ExprId(hot.c), false));
                            continue;
                        }
                        ExprTag::MData => {
                            return Err(V2Error::invalid(
                                "INVALID_MDATA",
                                "cyclic or over-deep MData wrapper",
                            ));
                        }
                        ExprTag::BVar
                        | ExprTag::Sort
                        | ExprTag::Const
                        | ExprTag::FVar
                        | ExprTag::LitNat
                        | ExprTag::LitStr => {}
                    }
                } else {
                    visiting.remove(&id.0);
                }
                let src = match hot.tag {
                    ExprTag::BVar => SrcExpr::new(TAG_BVAR, 0, hot.a),
                    ExprTag::Sort => {
                        if (hot.a as usize) >= arena.levels.len() {
                            return Err(V2Error::invalid(
                                "INVALID_LEVEL",
                                format!("Sort level {} out of bounds", hot.a),
                            ));
                        }
                        SrcExpr::new(TAG_SORT, 0, hot.a)
                    }
                    ExprTag::FVar => SrcExpr::new(TAG_FVAR, 0, hot.a),
                    ExprTag::Const => {
                        if (hot.a as usize) >= arena.names.len() {
                            return Err(V2Error::invalid(
                                "INVALID_NAME",
                                format!("Const NameId({}) out of bounds", hot.a),
                            ));
                        }
                        let lid = if hot.c == 0 {
                            0
                        } else {
                            let ls = hot.b as usize;
                            let le = ls.saturating_add(hot.c as usize);
                            let Some(slice) = arena.cold_levels.get(ls..le) else {
                                return Err(V2Error::invalid(
                                    "INVALID_LEVEL",
                                    format!("Const level slice {}..{} out of bounds", ls, le),
                                ));
                            };
                            lvl_buf.clear();
                            for &l in slice {
                                if (l.0 as usize) >= arena.levels.len() {
                                    return Err(V2Error::invalid(
                                        "INVALID_LEVEL",
                                        format!("Const level {} out of bounds", l.0),
                                    ));
                                }
                                lvl_buf.push(l.0);
                            }
                            owned.lists.intern(lvl_buf)
                        };
                        SrcExpr::new(TAG_CONST, hot.a, lid)
                    }
                    ExprTag::App => {
                        let a = expr_map[&strip_mdata_local(ExprId(hot.a)).0];
                        let b = expr_map[&strip_mdata_local(ExprId(hot.b)).0];
                        SrcExpr::new(TAG_APP, a, b)
                    }
                    ExprTag::Lam => {
                        let a = expr_map[&strip_mdata_local(ExprId(hot.a)).0];
                        let b = expr_map[&strip_mdata_local(ExprId(hot.b)).0];
                        SrcExpr::new(TAG_LAM, a, b)
                    }
                    ExprTag::ForallE => {
                        let a = expr_map[&strip_mdata_local(ExprId(hot.a)).0];
                        let b = expr_map[&strip_mdata_local(ExprId(hot.b)).0];
                        SrcExpr::new(TAG_PI, a, b)
                    }
                    ExprTag::LetE => {
                        let ty = expr_map[&strip_mdata_local(ExprId(hot.a)).0];
                        let val = expr_map[&strip_mdata_local(ExprId(hot.b)).0];
                        let body = expr_map[&strip_mdata_local(ExprId(hot.c)).0];
                        let let_idx = owned.lets.len();
                        if let_idx >= MAX_28BIT {
                            return Err(V2Error::declined("Let node count exceeds 28-bit limit"));
                        }
                        owned.lets.push((ty, val));
                        SrcExpr::new(TAG_LET, let_idx as u32, body)
                    }
                    ExprTag::Proj => {
                        let obj = expr_map[&strip_mdata_local(ExprId(hot.c)).0];
                        let proj_idx = owned.projs.len();
                        if proj_idx >= MAX_28BIT {
                            return Err(V2Error::declined("Proj node count exceeds 28-bit limit"));
                        }
                        owned.projs.push((hot.a, hot.b));
                        SrcExpr::new(TAG_PROJ, proj_idx as u32, obj)
                    }
                    ExprTag::LitNat => {
                        if hot.c == 0 {
                            if hot.b == 0 {
                                SrcExpr::new(TAG_NAT, NAT_INLINE_U32, hot.a)
                            } else {
                                let v = u64::from(hot.a) | (u64::from(hot.b) << 32);
                                let idx64 = u32::try_from(owned.nat64s.len()).map_err(|_| {
                                    V2Error::declined("nat64 literal table overflow")
                                })?;
                                owned.nat64s.push(v);
                                SrcExpr::new(TAG_NAT, NAT_TABLE_U64, idx64)
                            }
                        } else {
                            let big_idx = hot.c - 1;
                            if (big_idx as usize) >= arena.cold_bignats.len() {
                                return Err(V2Error::invalid(
                                    "INVALID_BIGNAT",
                                    format!("cold_bignats index {big_idx} out of bounds"),
                                ));
                            }
                            SrcExpr::new(TAG_NAT, NAT_COLD_BIG, big_idx)
                        }
                    }
                    ExprTag::LitStr => {
                        if (hot.a as usize) >= arena.cold_strings.len() {
                            return Err(V2Error::invalid(
                                "INVALID_STRING",
                                format!("cold_strings index {} out of bounds", hot.a),
                            ));
                        }
                        SrcExpr::new(TAG_STR, 0, hot.a)
                    }
                    ExprTag::MData => unreachable!(),
                };
                if owned.exprs.len() >= MAX_28BIT {
                    return Err(V2Error::declined("subset expr count exceeds 28-bit limit"));
                }
                let e = owned.exprs.len() as E;
                owned.exprs.push(src.raw());
                let u = if has_arena_uses {
                    arena.expr_uses[id.0 as usize]
                } else {
                    expr_uses::UNKNOWN
                };
                uses.push(u);
                expr_map.insert(id.0, e);
            }
            Ok(expr_map[&root.0])
        };

        for &did in ordered_decls {
            let Some(decl) = arena.decls.get(did.0 as usize) else {
                continue;
            };
            let name = decl.name();
            let ni = name.0 as usize;
            if ni >= owned.by_name.len() || owned.by_name[ni] != u32::MAX {
                continue;
            }
            let new_id = owned.decls.len() as u32;
            let entry = match decl {
                Decl::Axiom {
                    level_params,
                    ty,
                    is_unsafe,
                    ..
                } => {
                    if *is_unsafe {
                        continue;
                    }
                    let ty_e =
                        translate_expr(*ty, &mut owned, &mut uses, &mut expr_map, &mut lvl_buf)?;
                    let params = intern_name_list(&mut owned.lists, &mut lvl_buf, level_params);
                    DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_e,
                        kind: DeclKind::Axiom,
                        group: new_id,
                    }
                }
                Decl::Definition {
                    level_params,
                    ty,
                    val,
                    hints,
                    safety,
                    ..
                } => {
                    if *safety == DefinitionSafety::Unsafe {
                        continue;
                    }
                    let ty_e =
                        translate_expr(*ty, &mut owned, &mut uses, &mut expr_map, &mut lvl_buf)?;
                    let val_e =
                        translate_expr(*val, &mut owned, &mut uses, &mut expr_map, &mut lvl_buf)?;
                    let params = intern_name_list(&mut owned.lists, &mut lvl_buf, level_params);
                    let kind = if *safety == DefinitionSafety::Partial {
                        DeclKind::Opaque(val_e)
                    } else {
                        let height = match *hints {
                            ReducibilityHints::Opaque => 0,
                            ReducibilityHints::Abbrev => u32::MAX,
                            ReducibilityHints::Regular(h) => h,
                        };
                        let fast = classify_def_fast(&owned.exprs, &uses, val_e);
                        DeclKind::Def {
                            rhs: val_e,
                            height,
                            fast,
                        }
                    };
                    DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_e,
                        kind,
                        group: new_id,
                    }
                }
                Decl::Theorem {
                    level_params,
                    ty,
                    val,
                    ..
                } => {
                    let ty_e =
                        translate_expr(*ty, &mut owned, &mut uses, &mut expr_map, &mut lvl_buf)?;
                    let val_e =
                        translate_expr(*val, &mut owned, &mut uses, &mut expr_map, &mut lvl_buf)?;
                    let params = intern_name_list(&mut owned.lists, &mut lvl_buf, level_params);
                    DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_e,
                        kind: DeclKind::Thm(val_e),
                        group: new_id,
                    }
                }
                Decl::Opaque {
                    level_params,
                    ty,
                    val,
                    is_unsafe,
                    ..
                } => {
                    if *is_unsafe {
                        continue;
                    }
                    let ty_e =
                        translate_expr(*ty, &mut owned, &mut uses, &mut expr_map, &mut lvl_buf)?;
                    let val_e =
                        translate_expr(*val, &mut owned, &mut uses, &mut expr_map, &mut lvl_buf)?;
                    let params = intern_name_list(&mut owned.lists, &mut lvl_buf, level_params);
                    DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_e,
                        kind: DeclKind::Opaque(val_e),
                        group: new_id,
                    }
                }
                Decl::Quot {
                    level_params,
                    ty,
                    kind,
                    ..
                } => {
                    let ty_e =
                        translate_expr(*ty, &mut owned, &mut uses, &mut expr_map, &mut lvl_buf)?;
                    let params = intern_name_list(&mut owned.lists, &mut lvl_buf, level_params);
                    DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_e,
                        kind: DeclKind::Quot(*kind),
                        group: new_id,
                    }
                }
                Decl::Inductive(info) => {
                    if info.is_unsafe {
                        continue;
                    }
                    let ty_e = translate_expr(
                        info.ty,
                        &mut owned,
                        &mut uses,
                        &mut expr_map,
                        &mut lvl_buf,
                    )?;
                    let params =
                        intern_name_list(&mut owned.lists, &mut lvl_buf, &info.level_params);
                    let ind_id = owned.inds.len() as u32;
                    let (returns_prop, returns_type) = info
                        .num_params
                        .checked_add(info.num_indices)
                        .map_or((false, false), |n| {
                            classify_ind_sort(&owned.exprs, &arena.levels, ty_e, n)
                        });
                    owned.inds.push(IndEntry {
                        params: info.num_params,
                        indices: info.num_indices,
                        nested: info.num_nested,
                        rec: info.is_rec,
                        reflexive: info.is_reflexive,
                        returns_prop,
                        returns_type,
                        ctors: info.ctors.iter().map(|c| c.0).collect(),
                        all: info.all.iter().map(|a| a.0).collect(),
                    });
                    DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_e,
                        kind: DeclKind::Ind(ind_id),
                        group: new_id,
                    }
                }
                Decl::Constructor(info) => {
                    if info.is_unsafe {
                        continue;
                    }
                    let ty_e = translate_expr(
                        info.ty,
                        &mut owned,
                        &mut uses,
                        &mut expr_map,
                        &mut lvl_buf,
                    )?;
                    let params =
                        intern_name_list(&mut owned.lists, &mut lvl_buf, &info.level_params);
                    let ctor_id = owned.ctors.len() as u32;
                    owned.ctors.push(CtorEntry {
                        induct: info.indep_ind.0,
                        idx: info.cidx,
                        params: info.num_params,
                        fields: info.num_fields,
                    });
                    DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_e,
                        kind: DeclKind::Ctor(ctor_id),
                        group: new_id,
                    }
                }
                Decl::Recursor(info) => {
                    if info.is_unsafe {
                        continue;
                    }
                    let ty_e = translate_expr(
                        info.ty,
                        &mut owned,
                        &mut uses,
                        &mut expr_map,
                        &mut lvl_buf,
                    )?;
                    let params =
                        intern_name_list(&mut owned.lists, &mut lvl_buf, &info.level_params);
                    let n_prefix = info
                        .num_params
                        .saturating_add(info.num_motives)
                        .saturating_add(info.num_minors);
                    let mut rules = Vec::with_capacity(info.rules.len());
                    for r in &info.rules {
                        let rhs_e = translate_expr(
                            r.rhs,
                            &mut owned,
                            &mut uses,
                            &mut expr_map,
                            &mut lvl_buf,
                        )?;
                        let (simple_minor, rec_field) = detect_rec_rule_shape(
                            &owned.exprs,
                            &owned.lists,
                            &arena.levels,
                            info.name.0,
                            &info.level_params,
                            info.num_indices,
                            rhs_e,
                            n_prefix,
                            r.nfields,
                        );
                        rules.push(RecRuleEntry {
                            ctor: r.ctor.0,
                            fields: r.nfields,
                            rhs: rhs_e,
                            simple_minor,
                            rec_field,
                        });
                    }
                    let rec_id = owned.recs.len() as u32;
                    owned.recs.push(RecEntry {
                        name: info.name.0,
                        params: info.num_params,
                        indices: info.num_indices,
                        motives: info.num_motives,
                        minors: info.num_minors,
                        k: info.k,
                        rules: rules.into_boxed_slice(),
                        all: info.all.iter().map(|a| a.0).collect(),
                    });
                    DeclEntry {
                        name: name.0,
                        params,
                        ty: ty_e,
                        kind: DeclKind::Rec(rec_id),
                        group: new_id,
                    }
                }
            };
            owned.by_name[ni] = new_id;
            owned.decls.push(entry);
        }

        owned.rebuild_name_flags();
        Ok((owned, uses, expr_map))
    }

    pub(crate) fn view_with_uses<'a>(
        &'a self,
        arena: &'a GlobalArena,
        uses: &'a [u16],
    ) -> ProgramView<'a> {
        let well_known = WellKnownNames::from_arena(arena);
        let type_anns = [
            arena.lookup_name_path(&["outParam"]).map(|n| n.0),
            arena.lookup_name_path(&["semiOutParam"]).map(|n| n.0),
            arena.lookup_name_path(&["optParam"]).map(|n| n.0),
            arena.lookup_name_path(&["autoParam"]).map(|n| n.0),
        ];
        ProgramView {
            owned: self,
            cold: ColdNames::Arena(arena),
            exprs: &self.exprs,
            decls: &self.decls,
            by_name: &self.by_name,
            name_flags: &self.name_flags,
            uses: Cow::Borrowed(uses),
            big: &arena.cold_bignats,
            strings: &arena.cold_strings,
            levels: &arena.levels,
            well_known,
            type_anns,
        }
    }
}

impl<'a> ProgramView<'a> {
    #[inline(always)]
    pub(crate) fn expr(&self, e: E) -> SrcExpr {
        SrcExpr::from_raw(self.exprs[e as usize])
    }

    #[inline(always)]
    pub(crate) fn name_flag(&self, n: Name) -> u8 {
        self.name_flags.get(n as usize).copied().unwrap_or(0)
    }

    #[inline(always)]
    pub(crate) fn get(&self, n: Name) -> Option<DeclEntry> {
        let idx = *self.by_name.get(n as usize)?;
        if idx >= PARTIAL_BIT {
            None
        } else {
            Some(self.decls[idx as usize])
        }
    }

    #[inline(always)]
    pub(crate) fn ind(&self, n: Name) -> Option<&IndEntry> {
        match self.get(n)?.kind {
            DeclKind::Ind(i) => Some(&self.inds[i as usize]),
            DeclKind::Axiom
            | DeclKind::Def { .. }
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ctor(_)
            | DeclKind::Rec(_) => None,
        }
    }

    #[inline(always)]
    pub(crate) fn ctor(&self, n: Name) -> Option<CtorEntry> {
        match self.get(n)?.kind {
            DeclKind::Ctor(i) => Some(self.ctors[i as usize]),
            DeclKind::Axiom
            | DeclKind::Def { .. }
            | DeclKind::Thm(_)
            | DeclKind::Opaque(_)
            | DeclKind::Quot(_)
            | DeclKind::Ind(_)
            | DeclKind::Rec(_) => None,
        }
    }

    /// Syntactic check: does a type expression visibly end in `Sort(l)` where `l`
    /// is syntactically guaranteed non-zero (`Succ`, or `Max` with a non-zero branch)?
    /// Used strictly as an optimization shortcut (conservative: false falls back to `prop()`).
    pub(crate) fn returns_type(&self, mut e: E) -> bool {
        let mut hops = 0usize;
        while hops < 1024 {
            let node = self.expr(e);
            if node.tag() == TAG_PI {
                e = node.b();
                hops += 1;
            } else {
                break;
            }
        }
        let node = self.expr(e);
        if node.tag() != TAG_SORT {
            return false;
        }
        level_syntactically_nonzero(self.levels, node.b(), 0)
    }

    #[inline]
    pub(crate) fn arena_ref(&self) -> Option<&'a GlobalArena> {
        match self.cold {
            ColdNames::Arena(a) => Some(a),
            ColdNames::Direct(_) => None,
        }
    }

    #[inline]
    pub(crate) fn lookup_child_str(&self, parent: Name, s: &str) -> Option<Name> {
        match self.cold {
            ColdNames::Arena(arena) => arena.lookup_name_str(NameId(parent), s).map(|id| id.0),
            ColdNames::Direct(direct) => direct.lookup_child_str(parent, s),
        }
    }

    #[inline]
    pub(crate) fn lookup_path(&self, path: &[&str]) -> Option<Name> {
        match self.cold {
            ColdNames::Arena(arena) => arena.lookup_name_path(path).map(|id| id.0),
            ColdNames::Direct(direct) => direct.lookup_path(path),
        }
    }

    #[inline]
    pub(crate) fn display_name(&self, n: Name) -> String {
        match self.cold {
            ColdNames::Arena(arena) => format_name(arena, NameId(n)),
            ColdNames::Direct(direct) => direct.format_name(n),
        }
    }

    #[inline(always)]
    pub(crate) fn has_cold_binders(&self) -> bool {
        matches!(self.cold, ColdNames::Arena(_))
    }

    #[cold]
    pub(crate) fn cold_binder_prefix(
        &self,
        src_expr_id: u32,
    ) -> Option<(String, &'static str, &'static str)> {
        match self.cold {
            ColdNames::Arena(arena) => cold_binder_prefix(arena, src_expr_id),
            ColdNames::Direct(_) => None,
        }
    }

    #[cold]
    pub(crate) fn cold_binder_meta(&self, src_expr_id: u32) -> (NameId, BinderInfo) {
        match self.cold {
            ColdNames::Arena(arena) => {
                if let Some(hot) = arena.expr_hot.get(src_expr_id as usize) {
                    if matches!(hot.tag, ExprTag::Lam | ExprTag::ForallE) {
                        if let Some(b) = arena.cold_binders.get(hot.c as usize) {
                            return (b.name, b.info);
                        }
                    }
                }
                (NameId::ANONYMOUS, BinderInfo::Default)
            }
            ColdNames::Direct(_) => (NameId::ANONYMOUS, BinderInfo::Default),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ExprHot, KernelOutcome, LevelId};

    #[test]
    fn ind205_const_name_out_of_bounds_28bit_alias_rejected() {
        let mut a = GlobalArena::new();
        let n_valid = a.intern_name_str(NameId::ANONYMOUS, "ValidAx");
        let prop = a.intern_sort(LevelId::ZERO);
        let d0 = a.push_decl(Decl::Axiom {
            name: n_valid,
            level_params: Box::new([]),
            ty: prop,
            is_unsafe: false,
        });
        // Positive baseline: valid Const passes all three translation paths.
        let valid_const = a.intern_const(n_valid, &[]);
        let n_ok = a.intern_name_str(NameId::ANONYMOUS, "UsesValid");
        let d_ok = a.push_decl(Decl::Axiom {
            name: n_ok,
            level_params: Box::new([]),
            ty: valid_const,
            is_unsafe: false,
        });
        assert!(OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 2).is_ok());
        assert!(OwnedProgram::from_arena_subset(&a, &[d0, d_ok]).is_ok());

        // Forge a Const whose `hot.a` sets bit 28 on top of `n_valid.0`; without bounds checking
        // `SrcExpr::new` would silently mask `hot.a & A_MASK` back to `n_valid.0`.
        let forged_name = (1u32 << 28) | n_valid.0;
        let forged_id = ExprId(a.expr_hot.len() as u32);
        a.expr_hot.push(ExprHot {
            tag: ExprTag::Const,
            flags: 0,
            loose_bvar_range: 0,
            a: forged_name,
            b: 0,
            c: 0,
        });
        if a.expr_uses.len() + 1 == a.expr_hot.len() {
            a.expr_uses.push(0);
        }
        let n_bad = a.intern_name_str(NameId::ANONYMOUS, "UsesForged");
        let d_bad = a.push_decl(Decl::Axiom {
            name: n_bad,
            level_params: Box::new([]),
            ty: forged_id,
            is_unsafe: false,
        });

        // 1. Parallel translation path (`translate_exprs_parallel` directly, plus `from_arena`).
        #[cfg(feature = "native-io")]
        {
            let mut par = OwnedProgram::new();
            let err_par_direct = par
                .translate_exprs_parallel(&a, 2)
                .expect_err("forged 28-bit aliasing Const must fail translate_exprs_parallel");
            assert!(
                matches!(err_par_direct.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "INVALID_NAME"),
                "expected INVALID_NAME from translate_exprs_parallel"
            );
        }
        let err_par = OwnedProgram::from_arena(&a, CheckPolicy::StrictArena, 2)
            .err()
            .expect("forged 28-bit aliasing Const must fail from_arena");
        assert!(
            matches!(err_par.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "INVALID_NAME"),
            "expected INVALID_NAME from from_arena"
        );

        // 2. Sequential incremental path (`sync_exprs`).
        let mut inc = OwnedProgram::new();
        let err_sync = inc
            .sync_exprs(&a)
            .expect_err("forged 28-bit aliasing Const must fail sync_exprs");
        assert!(
            matches!(err_sync.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "INVALID_NAME"),
            "expected INVALID_NAME from sync_exprs"
        );

        // 3. Subset translation path (`from_arena_subset`).
        let err_sub = OwnedProgram::from_arena_subset(&a, &[d0, d_bad])
            .err()
            .expect("forged 28-bit aliasing Const must fail from_arena_subset");
        assert!(
            matches!(err_sub.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "INVALID_NAME"),
            "expected INVALID_NAME from from_arena_subset"
        );
    }

    #[test]
    fn ind205_from_arena_subset_rejects_cycles_and_accepts_diamonds() {
        // 1. Valid shared DAG diamond: `App(d1, d1)` where `d1 = App(prop, prop)`.
        {
            let mut a = GlobalArena::new();
            let prop = a.intern_sort(LevelId::ZERO);
            let d1 = a.intern_app(prop, prop);
            let d2 = a.intern_app(d1, d1);
            let n = a.intern_name_str(NameId::ANONYMOUS, "Diamond");
            let did = a.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: d2,
                is_unsafe: false,
            });
            let (owned, _, map) = OwnedProgram::from_arena_subset(&a, &[did])
                .expect("valid shared DAG diamond must succeed");
            assert!(map.contains_key(&d2.0));
            assert_eq!(owned.decls.len(), 1);
        }

        // 2. Direct self-cycle: `e = App(e, e)`.
        {
            let mut a = GlobalArena::new();
            let cyc_id = ExprId(a.expr_hot.len() as u32);
            a.expr_hot.push(ExprHot {
                tag: ExprTag::App,
                flags: 0,
                loose_bvar_range: 0,
                a: cyc_id.0,
                b: cyc_id.0,
                c: 0,
            });
            if a.expr_uses.len() + 1 == a.expr_hot.len() {
                a.expr_uses.push(0);
            }
            let n = a.intern_name_str(NameId::ANONYMOUS, "SelfCycle");
            let did = a.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: cyc_id,
                is_unsafe: false,
            });
            let err = OwnedProgram::from_arena_subset(&a, &[did])
                .err()
                .expect("self-cyclic expression must be rejected");
            assert!(
                matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CYCLIC_EXPR"),
                "expected CYCLIC_EXPR for self-cycle"
            );
        }

        // 3. Mutual 2-cycle: `e0 = Lam(prop, e1)`, `e1 = App(e0, prop)`.
        {
            let mut a = GlobalArena::new();
            let prop = a.intern_sort(LevelId::ZERO);
            let e0 = ExprId(a.expr_hot.len() as u32);
            let e1 = ExprId(e0.0 + 1);
            a.expr_hot.push(ExprHot {
                tag: ExprTag::Lam,
                flags: 0,
                loose_bvar_range: 0,
                a: prop.0,
                b: e1.0,
                c: 0,
            });
            a.expr_hot.push(ExprHot {
                tag: ExprTag::App,
                flags: 0,
                loose_bvar_range: 0,
                a: e0.0,
                b: prop.0,
                c: 0,
            });
            while a.expr_uses.len() < a.expr_hot.len() {
                a.expr_uses.push(0);
            }
            let n = a.intern_name_str(NameId::ANONYMOUS, "MutualCycle");
            let did = a.push_decl(Decl::Axiom {
                name: n,
                level_params: Box::new([]),
                ty: e0,
                is_unsafe: false,
            });
            let err = OwnedProgram::from_arena_subset(&a, &[did])
                .err()
                .expect("mutual 2-cycle expression must be rejected");
            assert!(
                matches!(err.into_outcome(), KernelOutcome::Rejected(ref e) if e.code == "CYCLIC_EXPR"),
                "expected CYCLIC_EXPR for mutual cycle"
            );
        }
    }

    #[test]
    fn issue389_p1_mdata_error_rolls_back_mdata_tables_cleanly() {
        let build_bad_mdata_arena = |prefix_extra: usize| -> (GlobalArena, usize) {
            let mut a = GlobalArena::new();
            let prop = a.intern_sort(LevelId::ZERO);
            // Sync a clean prefix first.
            let mut cur = prop;
            for _ in 0..prefix_extra {
                cur = a.intern_app(cur, prop);
            }
            let prefix_len = a.expr_hot.len();
            // Add a valid MData followed by an out-of-bounds MData in the new tail.
            let valid_mdata_id = a.expr_hot.len() as u32;
            a.expr_hot.push(ExprHot {
                tag: ExprTag::MData,
                flags: 0,
                loose_bvar_range: 0,
                a: prop.0,
                b: 0,
                c: 0,
            });
            let bad_mdata_id = a.expr_hot.len() as u32;
            a.expr_hot.push(ExprHot {
                tag: ExprTag::MData,
                flags: 0,
                loose_bvar_range: 0,
                a: bad_mdata_id + 10, // out of bounds target
                b: 0,
                c: 0,
            });
            // Also include a LetE in the failing tail to verify auxiliary tables roll back too.
            a.expr_hot.push(ExprHot {
                tag: ExprTag::LetE,
                flags: 0,
                loose_bvar_range: 0,
                a: prop.0,
                b: valid_mdata_id,
                c: prop.0,
            });
            while a.expr_uses.len() < a.expr_hot.len() {
                a.expr_uses.push(0);
            }
            (a, prefix_len)
        };

        // 1. Sequential `sync_exprs_up_to` failure must roll back `mdata_bits`, `mdata_target`,
        // `has_any_mdata`, `exprs`, and `lets` cleanly.
        {
            let (a, prefix_len) = build_bad_mdata_arena(4);
            let mut owned = OwnedProgram::new();
            owned
                .sync_exprs_up_to(&a, prefix_len)
                .expect("clean prefix");
            let err = owned
                .sync_exprs_up_to(&a, a.expr_hot.len())
                .expect_err("malformed MData must fail sync_exprs_up_to");
            assert!(matches!(
                err.into_outcome(),
                KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXPR"
            ));
            assert_eq!(owned.synced_exprs, prefix_len);
            assert_eq!(owned.exprs.len(), prefix_len);
            assert!(owned.lets.is_empty());
            assert!(!owned.has_any_mdata);
            assert!(owned.mdata_target.is_empty());
            assert!(owned.mdata_bits.iter().all(|&w| w == 0));
        }

        // 2. Parallel `translate_exprs_range_parallel` failure must likewise leave zero stale state.
        #[cfg(feature = "native-io")]
        {
            let (a, prefix_len) = build_bad_mdata_arena(4);
            let mut owned = OwnedProgram::new();
            owned
                .sync_exprs_up_to(&a, prefix_len)
                .expect("clean prefix");
            let err = owned
                .translate_exprs_range_parallel(&a, a.expr_hot.len(), 2)
                .expect_err("malformed MData must fail translate_exprs_range_parallel");
            assert!(matches!(
                err.into_outcome(),
                KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXPR"
            ));
            assert_eq!(owned.synced_exprs, prefix_len);
            assert_eq!(owned.exprs.len(), prefix_len);
            assert!(owned.lets.is_empty());
            assert!(!owned.has_any_mdata);
            assert!(owned.mdata_target.is_empty());
            assert!(owned.mdata_bits.iter().all(|&w| w == 0));
        }
    }
}
