//! Compact hot/cold `ProgramView` adapter over `GlobalArena`.
//!
//! - **Hot view**: 8-byte `SrcExpr(u32, u32)` nodes (8 per 64B cache line),
//!   transparent `MData` dereferencing, zero-copy `&[u16]` `uses` bitmask,
//!   deduplicated flat `Lists`, and dense `by_name: Vec<u32>` table.
//! - **Cold view**: Retains `&'a GlobalArena` untouched so binder names,
//!   `BinderInfo`, `MData`, and hierarchical `NameNode`s remain available for
//!   diagnostics, LSP, and future elaborator integration.

use std::ops::Deref;

use num_bigint::BigUint;
use rustc_hash::{FxHashMap, FxHashSet};

use super::direct::DirectCold;
use super::index::{fold, mix, Index};
use super::readback::{cold_binder_prefix, format_name};
use super::{V2Error, R};
use crate::arena::intern::{expr_uses, GlobalArena, WellKnownNames};
use crate::decl::{
    check_reexport_and_upgrade_cycles, check_reexport_cycles_on_src, decl_unit_span,
    expr_has_loose_bvar_exact, expr_has_loose_bvar_exact_src,
    validate_extra_theorems_against_arena,
};
use crate::types::{
    ind_flags, packed_tag, BinderInfo, ConstructorInfo, Decl, DeclId, DefinitionSafety, ExprHot,
    ExprId, ExprTag, InductiveInfo, LevelId, LevelNode, NameId, PackedExpr, QuotKind, RecursorInfo,
    ReducibilityHints,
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
/// Sentinel in `by_name` denoting a `DefinitionSafety::Partial` declaration omitted from
/// subset `OwnedProgram`s (`from_arena_subset`) without adding a `compiler_partials` entry.
/// Preserves the invariant that any `(raw & PARTIAL_BIT) != 0` slot outside `{u32::MAX,
/// SKIPPED_UNSAFE, SKIPPED_PARTIAL}` holds a valid `compiler_partials` index.
pub(crate) const SKIPPED_PARTIAL: u32 = u32::MAX - 2;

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
pub(crate) const TAG_BYTES: u32 = 11;
pub(crate) const TAG_INVALID: u32 = 15;

pub(crate) const NAT_INLINE_U32: u32 = 0;
pub(crate) const NAT_TABLE_U64: u32 = 1;
pub(crate) const NAT_COLD_BIG: u32 = 2;

pub(crate) const MAX_28BIT: usize = 1 << 28;
const A_MASK: u32 = (1 << 28) - 1;

pub(crate) const LOW_USE_MASK: u32 = (1u32 << 30) - 1;
pub(crate) const HIGH_USE: u32 = 1u32 << 30;
pub(crate) const OPEN_LEVELS: u32 = 1u32 << 31;
pub(crate) const BVAR_MASK: u32 = LOW_USE_MASK | HIGH_USE;
pub(crate) const HIGH_USE_HI_OVERFLOW: u32 = 1u32 << 31;
pub(crate) const HIGH_USE_HI_MASK: u32 = !HIGH_USE_HI_OVERFLOW;

/// Compact 64-expression paged storage for exact free `BVar(30..60)` bitmasks plus a sticky
/// `>= 61` overflow bit (`HIGH_USE_HI_OVERFLOW`). Only allocated for 64-expression blocks that
/// actually contain a node with free `BVar >= 30` (~9.8% of Mathlib blocks), cutting memory
/// by ~70% vs flat `Vec<u64>` while giving O(1) exact 61-bit free-var masks on 98.7% of nodes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct PagedHighUses {
    pub(crate) page_idx: Vec<u32>,
    pub(crate) data: Vec<u32>,
}

impl PagedHighUses {
    #[inline(always)]
    pub(crate) fn get(&self, e: E) -> u32 {
        let blk = (e >> 6) as usize;
        let Some(&p) = self.page_idx.get(blk) else {
            return 0;
        };
        if p == u32::MAX {
            0
        } else {
            self.data[((p as usize) << 6) | ((e & 63) as usize)]
        }
    }

    #[inline(always)]
    pub(crate) fn set(&mut self, e: E, val: u32) {
        debug_assert_ne!(val, 0);
        let blk = (e >> 6) as usize;
        if blk >= self.page_idx.len() {
            self.page_idx.resize(blk + 1, u32::MAX);
        }
        let mut p = self.page_idx[blk];
        if p == u32::MAX {
            p = (self.data.len() >> 6) as u32;
            self.data.resize(self.data.len() + 64, 0);
            self.page_idx[blk] = p;
        }
        self.data[((p as usize) << 6) | ((e & 63) as usize)] = val;
    }

    pub(crate) fn truncate(&mut self, expr_len: usize) {
        #[inline]
        fn shrink_tail<T>(v: &mut Vec<T>, max_slack: usize, target_slack: usize) {
            let len = v.len();
            if len == 0 {
                if v.capacity() > max_slack {
                    *v = Vec::new();
                }
            } else if v.capacity() > len.saturating_add(len / 2).saturating_add(max_slack) {
                v.shrink_to(len.saturating_add(len / 4).saturating_add(target_slack));
            }
        }

        if expr_len == 0 {
            self.page_idx.clear();
            self.data.clear();
            shrink_tail(&mut self.page_idx, 4_096, 1_024);
            shrink_tail(&mut self.data, 16_384, 4_096);
            return;
        }

        let blocks = expr_len.div_ceil(64);
        if blocks < self.page_idx.len() {
            self.page_idx.truncate(blocks);
        }
        let rem = expr_len & 63;
        if rem != 0 && blocks > 0 {
            if let Some(&p) = self.page_idx.get(blocks - 1) {
                if p != u32::MAX {
                    let base = (p as usize) << 6;
                    self.data[base + rem..base + 64].fill(0);
                    if self.data[base..base + rem].iter().all(|&v| v == 0) {
                        self.page_idx[blocks - 1] = u32::MAX;
                    }
                }
            }
        }
        let max_p = self
            .page_idx
            .iter()
            .copied()
            .filter(|&p| p != u32::MAX)
            .max();
        let live_data_len = max_p.map_or(0, |p| (p as usize + 1) << 6);
        if live_data_len < self.data.len() {
            self.data.truncate(live_data_len);
        }
        shrink_tail(&mut self.page_idx, 4_096, 1_024);
        shrink_tail(&mut self.data, 16_384, 4_096);
    }

    pub(crate) fn shrink_to_fit(&mut self) {
        self.page_idx.shrink_to_fit();
        self.data.shrink_to_fit();
    }
}

#[inline(always)]
pub(crate) const fn uses_bvar(idx: u32) -> (u32, u32) {
    if idx < 30 {
        (1u32 << idx, 0)
    } else if idx < 61 {
        (HIGH_USE, 1u32 << (idx - 30))
    } else {
        (HIGH_USE, HIGH_USE_HI_OVERFLOW)
    }
}

#[inline(always)]
pub(crate) const fn uses_under_binder(body_lo: u32, body_hi: u32) -> (u32, u32) {
    if (body_lo & HIGH_USE) == 0 {
        (((body_lo & LOW_USE_MASK) >> 1) | (body_lo & OPEN_LEVELS), 0)
    } else {
        let h61 = body_hi & HIGH_USE_HI_OVERFLOW;
        let new_hi = ((body_hi & HIGH_USE_HI_MASK) >> 1) | (h61 >> 1) | h61;
        let high_bit = if new_hi != 0 { HIGH_USE } else { 0 };
        let carry = (body_hi & 1) << 29;
        let new_lo = ((body_lo & LOW_USE_MASK) >> 1) | carry | high_bit | (body_lo & OPEN_LEVELS);
        (new_lo, new_hi)
    }
}

/// Fused 12-byte hot source expression node pairing `(a_tag, b)` with its 32-bit
/// free-variable and open-level `uses` summary (zero extra RSS vs separate `Vec<u64>`
/// and `Vec<u32>`, while unifying bounds checks, pointer loads, cache-line fetches, and
/// `DirectAppWriter` pushes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SrcNode {
    pub(crate) a_tag: u32,
    pub(crate) b: u32,
    pub(crate) uses: u32,
}

const _: () = assert!(std::mem::size_of::<SrcNode>() == 12);

impl SrcNode {
    #[inline(always)]
    pub(crate) const fn new(tag: u32, a: u32, b: u32, uses: u32) -> Self {
        Self {
            a_tag: (tag << 28) | (a & A_MASK),
            b,
            uses,
        }
    }

    #[inline(always)]
    pub(crate) const fn from_expr(expr: SrcExpr, uses: u32) -> Self {
        Self {
            a_tag: expr.0 as u32,
            b: (expr.0 >> 32) as u32,
            uses,
        }
    }

    #[inline(always)]
    pub(crate) const fn expr(self) -> SrcExpr {
        SrcExpr((self.a_tag as u64) | ((self.b as u64) << 32))
    }

    #[inline(always)]
    pub(crate) const fn tag(self) -> u32 {
        self.a_tag >> 28
    }

    #[inline(always)]
    pub(crate) const fn a(self) -> u32 {
        self.a_tag & A_MASK
    }

    #[inline(always)]
    pub(crate) const fn b(self) -> u32 {
        self.b
    }
}

/// Compact 8-byte hot source expression node.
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

// Compile-time bit-identity contract between `flk_ir::types::PackedExpr` and `SrcExpr`
// enabling zero-copy `GlobalArena::expr_packed -> OwnedProgram::exprs` consuming moves.
const _: () = assert!(packed_tag::BVAR == TAG_BVAR);
const _: () = assert!(packed_tag::SORT == TAG_SORT);
const _: () = assert!(packed_tag::CONST == TAG_CONST);
const _: () = assert!(packed_tag::APP == TAG_APP);
const _: () = assert!(packed_tag::LAM == TAG_LAM);
const _: () = assert!(packed_tag::PI == TAG_PI);
const _: () = assert!(packed_tag::LET == TAG_LET);
const _: () = assert!(packed_tag::NAT == TAG_NAT);
const _: () = assert!(packed_tag::STR == TAG_STR);
const _: () = assert!(packed_tag::PROJ == TAG_PROJ);
const _: () = assert!(packed_tag::FVAR == TAG_FVAR);
const _: () = assert!(packed_tag::BYTES == TAG_BYTES);
const _: () = assert!(packed_tag::NAT_INLINE_U32 == NAT_INLINE_U32);
const _: () = assert!(packed_tag::NAT_TABLE_U64 == NAT_TABLE_U64);
const _: () = assert!(packed_tag::NAT_COLD_BIG == NAT_COLD_BIG);
const _: () = assert!(packed_tag::CONST_SINGLETON_BIT == SINGLETON_BIT);
/// Upper bound for direct singleton list encoding (`1M` covers all `LevelId`s and most `NameId`s).
const SINGLETON_CAP: usize = 1 << 20;

#[derive(Clone, Copy, Debug)]
pub(crate) struct ListsCheckpoint {
    items_len: usize,
    spans_len: usize,
}

/// Packed 24-byte 2-way L1-resident cache for 2-element `Lists::intern_pair(l0, l1)` calls
/// (`v == 0` marks an empty slot; valid 2-element list IDs are always `1..SINGLETON_BIT`).
#[derive(Clone, Copy, Debug, Default)]
struct PairBucket2 {
    k0: u64,
    k1: u64,
    v0: List,
    v1: List,
}

const _: () = assert!(std::mem::size_of::<PairBucket2>() == 24);
const PAIR_CACHE_BITS: u32 = 9;
const PAIR_CACHE_LEN: usize = 1 << PAIR_CACHE_BITS;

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
    pair_cache: Option<Box<[PairBucket2; PAIR_CACHE_LEN]>>,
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
    pub(crate) fn len_of(&self, id: List) -> usize {
        if id == 0 {
            0
        } else if (id & SINGLETON_BIT) != 0 {
            1
        } else {
            self.spans[id as usize].1 as usize
        }
    }

    #[inline(always)]
    pub(crate) fn get(&self, id: List) -> &[u32] {
        if (id & SINGLETON_BIT) != 0 {
            let x = (id & !SINGLETON_BIT) as usize;
            return &self.singletons[x..x + 1];
        }
        let (start, len) = self.spans[id as usize];
        let s = start as usize;
        &self.items[s..s + len as usize]
    }

    #[inline]
    fn hash_slice(slice: &[u32]) -> u32 {
        let mut h = slice.len() as u32;
        for &x in slice {
            h = fold(h, x);
        }
        mix(h, slice.len() as u32)
    }

    #[inline(always)]
    pub(crate) fn intern_singleton(&mut self, l0: u32) -> List {
        let x = l0 as usize;
        if x < SINGLETON_CAP {
            if x >= self.singletons.len() {
                self.ensure_singletons(x + 1);
            }
            return SINGLETON_BIT | l0;
        }
        self.intern(&[l0])
    }

    #[cold]
    #[inline(never)]
    fn alloc_pair_cache() -> Box<[PairBucket2; PAIR_CACHE_LEN]> {
        vec![PairBucket2::default(); PAIR_CACHE_LEN]
            .into_boxed_slice()
            .try_into()
            .expect("fixed Lists pair_cache size")
    }

    #[inline]
    pub(crate) fn intern_pair(&mut self, l0: u32, l1: u32) -> List {
        let key = (u64::from(l0) << 32) | u64::from(l1);
        let idx = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - PAIR_CACHE_BITS)) as usize;
        if let Some(cache) = self.pair_cache.as_deref() {
            let bkt = &cache[idx];
            if bkt.v0 != 0 && bkt.k0 == key {
                return bkt.v0;
            }
            if bkt.v1 != 0 && bkt.k1 == key {
                return bkt.v1;
            }
        }
        let id = self.intern(&[l0, l1]);
        let cache = self.pair_cache.get_or_insert_with(Self::alloc_pair_cache);
        let bkt = &mut cache[idx];
        if bkt.v0 != 0 {
            bkt.k1 = bkt.k0;
            bkt.v1 = bkt.v0;
        }
        bkt.k0 = key;
        bkt.v0 = id;
        id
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
        self.pair_cache = None;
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
        self.pair_cache = None;
        self.items.shrink_to_fit();
        self.spans.shrink_to_fit();
    }

    /// Clear all interned lists in-place while preserving moderate reusable capacity.
    pub(crate) fn clear(&mut self) {
        self.pair_cache = None;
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

pub(crate) fn is_def_body_binder_free(
    nodes: &[SrcNode],
    e: E,
    arity: usize,
    depth: u8,
    fuel: &mut u8,
) -> bool {
    if *fuel == 0 {
        return false;
    }
    *fuel -= 1;
    let Some(&node) = nodes.get(e as usize) else {
        return false;
    };
    if (node.uses & BVAR_MASK) == 0 {
        return true;
    }
    match node.tag() {
        TAG_BVAR => (node.b() as usize) < arity,
        TAG_PROJ => depth > 0 && is_def_body_binder_free(nodes, node.b(), arity, depth - 1, fuel),
        TAG_APP => {
            if depth == 0 {
                return false;
            }
            let mut cur = node;
            loop {
                if !is_def_body_binder_free(nodes, cur.b(), arity, depth - 1, fuel) {
                    return false;
                }
                let next_e = cur.a();
                let Some(&next) = nodes.get(next_e as usize) else {
                    return false;
                };
                if (next.uses & BVAR_MASK) == 0 {
                    return true;
                }
                if next.tag() == TAG_APP {
                    if *fuel == 0 {
                        return false;
                    }
                    *fuel -= 1;
                    cur = next;
                    continue;
                }
                return is_def_body_binder_free(nodes, next_e, arity, depth - 1, fuel);
            }
        }
        _ => false,
    }
}

/// Classify a `Def` RHS once at build time into a zero-overhead `DefFast` template.
pub(crate) fn classify_def_fast(nodes: &[SrcNode], rhs: E) -> DefFast {
    const MAX_ARITY: usize = 8191;
    let mut body_e = rhs;
    let mut arity = 0usize;
    while arity < MAX_ARITY {
        let Some(&node) = nodes.get(body_e as usize) else {
            return DefFast::NONE;
        };
        if node.tag() != TAG_LAM {
            break;
        }
        body_e = node.b();
        arity += 1;
    }
    if arity == 0 {
        return DefFast::NONE;
    }
    let Some(&node) = nodes.get(body_e as usize) else {
        return DefFast::NONE;
    };
    if node.tag() == TAG_BVAR {
        let idx = node.b() as usize;
        if idx < arity {
            return DefFast::ret_arg(arity as u16, (arity - 1 - idx) as u16);
        }
        return DefFast::NONE;
    }
    if node.tag() == TAG_PROJ {
        if let Some(&inner) = nodes.get(node.b() as usize) {
            if inner.tag() == TAG_BVAR {
                let idx = inner.b() as usize;
                if idx < arity {
                    return DefFast::proj1(arity as u16, (arity - 1 - idx) as u16, node.a());
                }
            }
        }
    }
    let open_levels = (node.uses & OPEN_LEVELS) != 0;
    let mut fuel = 32u8;
    if is_def_body_binder_free(nodes, body_e, arity, 10, &mut fuel) {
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
    /// Explicit Lean `v4.38` (`lean4export 3.2.0`) inductive flags bitmask (`ind_flags::*`).
    pub(crate) v320_flags: u8,
    /// True iff `ty` is syntactically `∀ (params + indices binders), Sort(0)`.
    pub(crate) returns_prop: bool,
    /// True iff `ty` is syntactically `∀ (params + indices binders), Sort(l)` with `l` syntactically non-zero.
    pub(crate) returns_type: bool,
    /// Bit `i` (`i < 64`) is set for single-constructor structures iff field `i`'s type
    /// syntactically ends in a WHNF-rigid non-`Pi` type (`Sort(_)` or fully-applied `Ind` with
    /// `returns_type`), guaranteeing `Proj(ind, i, _)` and any application of it is never a proof.
    pub(crate) not_proof_fields: u64,
    pub(crate) ctors: Box<[Name]>,
    pub(crate) all: Box<[Name]>,
}

impl IndEntry {
    #[inline(always)]
    pub(crate) fn has_explicit_v320(&self) -> bool {
        (self.v320_flags & ind_flags::HAS_EXPLICIT_V320) != 0
    }

    #[inline(always)]
    pub(crate) fn is_impredicative(&self) -> bool {
        (self.v320_flags & ind_flags::IS_IMPREDICATIVE) != 0
    }

    #[inline(always)]
    pub(crate) fn is_k(&self) -> bool {
        (self.v320_flags & ind_flags::IS_K) != 0
    }

    #[inline(always)]
    pub(crate) fn has_projections(&self) -> bool {
        (self.v320_flags & ind_flags::HAS_PROJECTIONS) != 0
    }

    #[inline(always)]
    pub(crate) fn has_eta(&self) -> bool {
        (self.v320_flags & ind_flags::HAS_ETA) != 0
    }

    #[inline(always)]
    pub(crate) fn has_large_elim(&self) -> bool {
        (self.v320_flags & ind_flags::HAS_LARGE_ELIM) != 0
    }
}

const LEVEL_WALK_FAST_LIMIT: u32 = 32;
// Memo encoding for depth-bounded level DAG predicates:
// - `0`: proven `false` (independent of depth)
// - `1`: proven `true` (independent of depth)
// - `2 + d`: truncated at depth `>= d` (so any visit at `depth >= d` returns `false`)
const LEVEL_MEMO_FALSE: u8 = 0;
const LEVEL_MEMO_TRUE: u8 = 1;
const LEVEL_MEMO_CUT_BASE: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LevelPredRes {
    Exact(bool),
    DepthCut,
}

fn level_is_always_zero_walk(
    levels: &[LevelNode],
    l: u32,
    depth: usize,
    steps: &mut u32,
    memo: &mut Option<rustc_hash::FxHashMap<u32, u8>>,
) -> LevelPredRes {
    if depth > 64 {
        return LevelPredRes::DepthCut;
    }
    if let Some(m) = memo.as_ref() {
        if let Some(&tag) = m.get(&l) {
            if tag == LEVEL_MEMO_TRUE {
                return LevelPredRes::Exact(true);
            }
            if tag == LEVEL_MEMO_FALSE {
                return LevelPredRes::Exact(false);
            }
            if depth >= (tag - LEVEL_MEMO_CUT_BASE) as usize {
                return LevelPredRes::DepthCut;
            }
        }
    }
    *steps = steps.saturating_add(1);
    if *steps > LEVEL_WALK_FAST_LIMIT && memo.is_none() {
        *memo = Some(rustc_hash::FxHashMap::default());
    }
    let res = match levels.get(l as usize).copied() {
        Some(LevelNode::Zero) => LevelPredRes::Exact(true),
        Some(LevelNode::Max(a, b)) => {
            if a.0 == b.0 {
                level_is_always_zero_walk(levels, a.0, depth + 1, steps, memo)
            } else {
                match level_is_always_zero_walk(levels, a.0, depth + 1, steps, memo) {
                    LevelPredRes::Exact(true) => {
                        level_is_always_zero_walk(levels, b.0, depth + 1, steps, memo)
                    }
                    LevelPredRes::Exact(false) => LevelPredRes::Exact(false),
                    LevelPredRes::DepthCut => LevelPredRes::DepthCut,
                }
            }
        }
        Some(LevelNode::IMax(_, b)) => {
            level_is_always_zero_walk(levels, b.0, depth + 1, steps, memo)
        }
        Some(LevelNode::Succ(_) | LevelNode::Param(_)) | None => LevelPredRes::Exact(false),
    };
    if let Some(m) = memo.as_mut() {
        match res {
            LevelPredRes::Exact(true) => {
                m.insert(l, LEVEL_MEMO_TRUE);
            }
            LevelPredRes::Exact(false) => {
                m.insert(l, LEVEL_MEMO_FALSE);
            }
            LevelPredRes::DepthCut => {
                let tag = LEVEL_MEMO_CUT_BASE + (depth as u8);
                m.entry(l)
                    .and_modify(|e| {
                        if *e >= LEVEL_MEMO_CUT_BASE && tag < *e {
                            *e = tag;
                        }
                    })
                    .or_insert(tag);
            }
        }
    }
    res
}

pub(crate) fn level_is_always_zero(levels: &[LevelNode], l: u32, depth: usize) -> bool {
    let mut steps = 0u32;
    let mut memo = None;
    matches!(
        level_is_always_zero_walk(levels, l, depth, &mut steps, &mut memo),
        LevelPredRes::Exact(true)
    )
}

fn level_inst_is_always_zero_walk(
    levels: &[LevelNode],
    l: u32,
    params: &[u32],
    args: &[u32],
    depth: usize,
    steps: &mut u32,
    memo: &mut Option<rustc_hash::FxHashMap<u32, u8>>,
) -> LevelPredRes {
    if depth > 64 {
        return LevelPredRes::DepthCut;
    }
    if let Some(m) = memo.as_ref() {
        if let Some(&tag) = m.get(&l) {
            if tag == LEVEL_MEMO_TRUE {
                return LevelPredRes::Exact(true);
            }
            if tag == LEVEL_MEMO_FALSE {
                return LevelPredRes::Exact(false);
            }
            if depth >= (tag - LEVEL_MEMO_CUT_BASE) as usize {
                return LevelPredRes::DepthCut;
            }
        }
    }
    *steps = steps.saturating_add(1);
    if *steps > LEVEL_WALK_FAST_LIMIT && memo.is_none() {
        *memo = Some(rustc_hash::FxHashMap::default());
    }
    let res = match levels.get(l as usize).copied() {
        Some(LevelNode::Zero) => LevelPredRes::Exact(true),
        Some(LevelNode::Max(a, b)) => {
            if a.0 == b.0 {
                level_inst_is_always_zero_walk(levels, a.0, params, args, depth + 1, steps, memo)
            } else {
                match level_inst_is_always_zero_walk(
                    levels,
                    a.0,
                    params,
                    args,
                    depth + 1,
                    steps,
                    memo,
                ) {
                    LevelPredRes::Exact(true) => level_inst_is_always_zero_walk(
                        levels,
                        b.0,
                        params,
                        args,
                        depth + 1,
                        steps,
                        memo,
                    ),
                    LevelPredRes::Exact(false) => LevelPredRes::Exact(false),
                    LevelPredRes::DepthCut => LevelPredRes::DepthCut,
                }
            }
        }
        Some(LevelNode::IMax(_, b)) => {
            level_inst_is_always_zero_walk(levels, b.0, params, args, depth + 1, steps, memo)
        }
        Some(LevelNode::Param(p)) => {
            let zero = params
                .iter()
                .position(|&q| q == p.0)
                .and_then(|pos| args.get(pos).copied())
                .is_some_and(|arg_l| level_is_always_zero(levels, arg_l, 0));
            LevelPredRes::Exact(zero)
        }
        Some(LevelNode::Succ(_)) | None => LevelPredRes::Exact(false),
    };
    if let Some(m) = memo.as_mut() {
        match res {
            LevelPredRes::Exact(true) => {
                m.insert(l, LEVEL_MEMO_TRUE);
            }
            LevelPredRes::Exact(false) => {
                m.insert(l, LEVEL_MEMO_FALSE);
            }
            LevelPredRes::DepthCut => {
                let tag = LEVEL_MEMO_CUT_BASE + (depth as u8);
                m.entry(l)
                    .and_modify(|e| {
                        if *e >= LEVEL_MEMO_CUT_BASE && tag < *e {
                            *e = tag;
                        }
                    })
                    .or_insert(tag);
            }
        }
    }
    res
}

fn level_inst_is_always_zero(
    levels: &[LevelNode],
    l: u32,
    params: &[u32],
    args: &[u32],
    depth: usize,
) -> bool {
    let mut steps = 0u32;
    let mut memo = None;
    matches!(
        level_inst_is_always_zero_walk(levels, l, params, args, depth, &mut steps, &mut memo),
        LevelPredRes::Exact(true)
    )
}

fn level_syntactically_nonzero_walk(
    levels: &[LevelNode],
    l: u32,
    depth: usize,
    steps: &mut u32,
    memo: &mut Option<rustc_hash::FxHashMap<u32, u8>>,
) -> LevelPredRes {
    if depth > 64 {
        return LevelPredRes::DepthCut;
    }
    if let Some(m) = memo.as_ref() {
        if let Some(&tag) = m.get(&l) {
            if tag == LEVEL_MEMO_TRUE {
                return LevelPredRes::Exact(true);
            }
            if tag == LEVEL_MEMO_FALSE {
                return LevelPredRes::Exact(false);
            }
            if depth >= (tag - LEVEL_MEMO_CUT_BASE) as usize {
                return LevelPredRes::DepthCut;
            }
        }
    }
    *steps = steps.saturating_add(1);
    if *steps > LEVEL_WALK_FAST_LIMIT && memo.is_none() {
        *memo = Some(rustc_hash::FxHashMap::default());
    }
    let res = match levels.get(l as usize).copied() {
        Some(LevelNode::Succ(_)) => LevelPredRes::Exact(true),
        Some(LevelNode::Max(a, b)) => {
            if a.0 == b.0 {
                level_syntactically_nonzero_walk(levels, a.0, depth + 1, steps, memo)
            } else {
                match level_syntactically_nonzero_walk(levels, a.0, depth + 1, steps, memo) {
                    LevelPredRes::Exact(true) => LevelPredRes::Exact(true),
                    LevelPredRes::Exact(false) => {
                        level_syntactically_nonzero_walk(levels, b.0, depth + 1, steps, memo)
                    }
                    LevelPredRes::DepthCut => {
                        match level_syntactically_nonzero_walk(levels, b.0, depth + 1, steps, memo)
                        {
                            LevelPredRes::Exact(true) => LevelPredRes::Exact(true),
                            LevelPredRes::Exact(false) | LevelPredRes::DepthCut => {
                                LevelPredRes::DepthCut
                            }
                        }
                    }
                }
            }
        }
        Some(LevelNode::IMax(_, b)) => {
            level_syntactically_nonzero_walk(levels, b.0, depth + 1, steps, memo)
        }
        Some(LevelNode::Zero | LevelNode::Param(_)) | None => LevelPredRes::Exact(false),
    };
    if let Some(m) = memo.as_mut() {
        match res {
            LevelPredRes::Exact(true) => {
                m.insert(l, LEVEL_MEMO_TRUE);
            }
            LevelPredRes::Exact(false) => {
                m.insert(l, LEVEL_MEMO_FALSE);
            }
            LevelPredRes::DepthCut => {
                let tag = LEVEL_MEMO_CUT_BASE + (depth as u8);
                m.entry(l)
                    .and_modify(|e| {
                        if *e >= LEVEL_MEMO_CUT_BASE && tag < *e {
                            *e = tag;
                        }
                    })
                    .or_insert(tag);
            }
        }
    }
    res
}

pub(crate) fn level_syntactically_nonzero(levels: &[LevelNode], l: u32, depth: usize) -> bool {
    let mut steps = 0u32;
    let mut memo = None;
    matches!(
        level_syntactically_nonzero_walk(levels, l, depth, &mut steps, &mut memo),
        LevelPredRes::Exact(true)
    )
}

/// Classify whether an inductive family type `ty` syntactically ends in `Sort(0)` (`returns_prop`)
/// or a syntactically non-zero `Sort(l)` (`returns_type`) after peeling exact `expected_pis`
/// (`num_params + num_indices`) `Pi` binders. Conservative: returns `(false, false)` otherwise.
pub(crate) fn classify_ind_sort(
    nodes: &[SrcNode],
    levels: &[LevelNode],
    mut e: E,
    expected_pis: u32,
) -> (bool, bool) {
    let mut n_pis = 0u32;
    while n_pis < expected_pis {
        let Some(&node) = nodes.get(e as usize) else {
            return (false, false);
        };
        if node.tag() != TAG_PI {
            return (false, false);
        }
        e = node.b();
        n_pis += 1;
    }
    let Some(&node) = nodes.get(e as usize) else {
        return (false, false);
    };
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

/// 2-byte per-`Name` declaration class & fast-path flags for O(1) L1-cache dispatch in
/// `delta_height`, `structure`, `proof_argument`, `reduce_app`, `infer_app`, and `compare`.
pub(crate) const NAME_FLAG_DEF: u16 = 1 << 0;
pub(crate) const NAME_FLAG_THM: u16 = 1 << 1;
pub(crate) const NAME_FLAG_IND: u16 = 1 << 2;
pub(crate) const NAME_FLAG_CTOR: u16 = 1 << 3;
pub(crate) const NAME_FLAG_REC: u16 = 1 << 4;
pub(crate) const NAME_FLAG_QUOT_ELIM: u16 = 1 << 5;
pub(crate) const NAME_FLAG_HAS_PROP_DOM: u16 = 1 << 6;
/// Set on `DeclKind::Def` whose body (after peeling leading `Lam` and `App` spines)
/// has a `DeclKind::Ctor` head, gating `reduce.rs::try_lazy_proj_def_chain` in O(1).
pub(crate) const NAME_FLAG_CTOR_DEF: u16 = 1 << 7;
/// Set on `DeclKind::Ctor` whose inductive family syntactically returns a nonzero `Sort` (`returns_type`).
pub(crate) const NAME_FLAG_TYPE_CTOR: u16 = 1 << 8;
/// Set on `DeclKind::Ctor` whose inductive family is an eta-eligible single-ctor structure.
pub(crate) const NAME_FLAG_STRUCT_CTOR: u16 = 1 << 9;
/// Set on `DeclKind::Rec` whose first rule's inductive family syntactically returns a nonzero `Sort`.
pub(crate) const NAME_FLAG_REC_TYPE_FAM: u16 = 1 << 10;
/// Set on declarations whose well-typed applications are guaranteed never to be proofs (`: Prop`):
/// `Ind`, `TYPE_CTOR`, `Quot::Type`, and `Def`/`Axiom`/`Opaque` whose type syntactically ends
/// (after peeling `Pi`s) in `Sort(_)` or a fully-applied `Ind` with `returns_type`.
pub(crate) const NAME_FLAG_NOT_PROOF: u16 = 1 << 11;
/// Set on declarations whose fully-applied or partially-applied type syntactically returns
/// a nonzero `Sort` (`Sort(>=1)`): `DeclKind::Ind` with `returns_type`, and `Def`/`Axiom`/`Opaque`
/// whose `decl_sort_arity` carries `SORT_ARITY_TYPE_BIT` (never `Prop`, never universe-polymorphic).
pub(crate) const NAME_FLAG_TYPE_IND: u16 = 1 << 12;

/// Encoded per-declaration syntactic sort return classification (`OwnedProgram::decl_sort_arity`):
/// - `SORT_ARITY_NONE` (`0xFF`): unknown / universe-polymorphic / `>= 127` binders / `Thm` / `Ctor` / `Rec`
/// - `0..=126`: `d.ty` is syntactically `Π x_0 .. x_{k-1}, Sort(0)` (universe-invariant `Prop`)
/// - `SORT_ARITY_TYPE_BIT | k` (`k <= 126`): `d.ty` is syntactically `Π x_0 .. x_{k-1}, Sort(l)` with `l > 0`
pub(crate) const SORT_ARITY_NONE: u8 = u8::MAX;
pub(crate) const SORT_ARITY_TYPE_BIT: u8 = 0x80;
pub(crate) const SORT_ARITY_MASK: u8 = 0x7F;

pub(crate) fn classify_decl_sort_arity(
    nodes: &[SrcNode],
    levels: &[LevelNode],
    ty: E,
    kind: DeclKind,
) -> u8 {
    if matches!(
        kind,
        DeclKind::Thm(_) | DeclKind::Ctor(_) | DeclKind::Rec(_)
    ) {
        return SORT_ARITY_NONE;
    }
    let mut e = ty;
    let mut n_pis = 0u8;
    loop {
        let Some(&node) = nodes.get(e as usize) else {
            return SORT_ARITY_NONE;
        };
        if node.tag() == TAG_PI {
            if n_pis >= 126 {
                return SORT_ARITY_NONE;
            }
            e = node.b();
            n_pis += 1;
        } else {
            break;
        }
    }
    let Some(&node) = nodes.get(e as usize) else {
        return SORT_ARITY_NONE;
    };
    if node.tag() != TAG_SORT {
        return SORT_ARITY_NONE;
    }
    let lvl = node.b();
    if level_is_always_zero(levels, lvl, 0) {
        n_pis
    } else if level_syntactically_nonzero(levels, lvl, 0) {
        SORT_ARITY_TYPE_BIT | n_pis
    } else {
        SORT_ARITY_NONE
    }
}

/// If `e` is syntactically a type `Π x_0 .. x_{k-1}, Sort(0)` (modulo certified reducible
/// `DefFast::KIND_RET_ARG` identity wrappers like `autoParam`/`optParam`/`outParam`),
/// return `k` (`0..=126`); otherwise return `SORT_ARITY_NONE`.
#[allow(clippy::too_many_arguments)]
fn pi_sort0_arity(
    nodes: &[SrcNode],
    levels: &[LevelNode],
    lists: &Lists,
    decls: &[DeclEntry],
    by_name: &[u32],
    mut e: E,
    depth: usize,
) -> u8 {
    if depth > 8 {
        return SORT_ARITY_NONE;
    }
    let mut n_pis = 0u8;
    loop {
        let Some(&node) = nodes.get(e as usize) else {
            return SORT_ARITY_NONE;
        };
        match node.tag() {
            TAG_PI => {
                if n_pis >= 126 {
                    return SORT_ARITY_NONE;
                }
                e = node.b();
                n_pis += 1;
            }
            TAG_SORT => {
                return if level_is_always_zero(levels, node.b(), 0) {
                    n_pis
                } else {
                    SORT_ARITY_NONE
                };
            }
            TAG_APP => {
                // Unwrap certified reducible identity wrappers (`fun α ... => α`, e.g. `outParam`).
                let mut rev_args = [0u32; 8];
                let mut arity = 0usize;
                let mut cur_e = e;
                let head = loop {
                    let Some(&n) = nodes.get(cur_e as usize) else {
                        return SORT_ARITY_NONE;
                    };
                    if n.tag() == TAG_APP {
                        if arity < 8 {
                            rev_args[arity] = n.b();
                        }
                        arity += 1;
                        cur_e = n.a();
                    } else {
                        break n;
                    }
                };
                if head.tag() != TAG_CONST || arity > 8 {
                    return SORT_ARITY_NONE;
                }
                let Some(&idx) = by_name.get(head.a() as usize) else {
                    return SORT_ARITY_NONE;
                };
                if idx >= PARTIAL_BIT {
                    return SORT_ARITY_NONE;
                }
                let d = decls[idx as usize];
                if lists.len_of(head.b()) != lists.len_of(d.params) {
                    return SORT_ARITY_NONE;
                }
                if let DeclKind::Def {
                    height: u32::MAX,
                    fast,
                    ..
                } = d.kind
                {
                    if fast.kind() == DefFast::KIND_RET_ARG {
                        let fa = fast.arity();
                        let fidx = fast.arg_idx();
                        if arity == fa && fidx < fa {
                            let inner_e = rev_args[fa - 1 - fidx];
                            let inner = pi_sort0_arity(
                                nodes,
                                levels,
                                lists,
                                decls,
                                by_name,
                                inner_e,
                                depth + 1,
                            );
                            if inner != SORT_ARITY_NONE {
                                return n_pis
                                    .checked_add(inner)
                                    .filter(|&s| s <= 126)
                                    .unwrap_or(SORT_ARITY_NONE);
                            }
                        }
                    }
                }
                return SORT_ARITY_NONE;
            }
            _ => return SORT_ARITY_NONE,
        }
    }
}

/// True iff syntactic domain expression `e` (under `bvar_prop_arity.len()` outer `TAG_PI` binders
/// plus `inner_pis` already-peeled inner `TAG_PI` binders) is mathematically guaranteed to inhabit
/// `Prop` (`Sort 0`) for ALL universe level instantiations and ALL well-typed outer arguments.
#[allow(clippy::too_many_arguments)]
fn expr_is_always_prop(
    nodes: &[SrcNode],
    levels: &[LevelNode],
    lists: &Lists,
    decls: &[DeclEntry],
    by_name: &[u32],
    decl_sort_arity: &[u8],
    bvar_prop_arity: &[u8],
    max_decl_idx: usize,
    mut e: E,
    mut inner_pis: usize,
    depth: usize,
) -> bool {
    if depth > 16 {
        return false;
    }
    let mut pi_hops = 0usize;
    while pi_hops < 64 {
        let Some(&node) = nodes.get(e as usize) else {
            return false;
        };
        if node.tag() == TAG_PI {
            e = node.b();
            inner_pis += 1;
            pi_hops += 1;
        } else {
            break;
        }
    }
    let mut rev_args = [0u32; 32];
    let mut arity = 0usize;
    let head = loop {
        let Some(&node) = nodes.get(e as usize) else {
            return false;
        };
        if node.tag() == TAG_APP {
            if arity < 32 {
                rev_args[arity] = node.b();
            }
            arity += 1;
            e = node.a();
        } else {
            break node;
        }
    };
    match head.tag() {
        TAG_CONST => {
            let Some(&idx) = by_name.get(head.a() as usize) else {
                return false;
            };
            if idx >= PARTIAL_BIT || (idx as usize) >= max_decl_idx {
                return false;
            }
            let ix = idx as usize;
            let d = decls[ix];
            let head_lvls = lists.get(head.b());
            let decl_params = lists.get(d.params);
            if head_lvls.len() != decl_params.len() {
                return false;
            }
            let sa = decl_sort_arity.get(ix).copied().unwrap_or(SORT_ARITY_NONE);
            if sa != SORT_ARITY_NONE && (sa & SORT_ARITY_TYPE_BIT) == 0 && arity == usize::from(sa)
            {
                return true;
            }
            // Instantiate universe-polymorphic `Sort`-returning constants (e.g. `autoParam.{0} P _`,
            // `optParam.{0} P _`, `outParam.{0} P`) at their explicit call-site level args.
            if sa == SORT_ARITY_NONE
                && !head_lvls.is_empty()
                && arity <= 32
                && !matches!(
                    d.kind,
                    DeclKind::Thm(_) | DeclKind::Ctor(_) | DeclKind::Rec(_)
                )
            {
                let mut cur = d.ty;
                let mut ok = true;
                for _ in 0..arity {
                    let Some(&n) = nodes.get(cur as usize) else {
                        ok = false;
                        break;
                    };
                    if n.tag() != TAG_PI {
                        ok = false;
                        break;
                    }
                    cur = n.b();
                }
                if ok {
                    if let Some(&tail) = nodes.get(cur as usize) {
                        if tail.tag() == TAG_SORT
                            && level_inst_is_always_zero(
                                levels,
                                tail.b(),
                                decl_params,
                                head_lvls,
                                0,
                            )
                        {
                            return true;
                        }
                    }
                }
            }
            if let DeclKind::Def {
                height: u32::MAX,
                fast,
                ..
            } = d.kind
            {
                if fast.kind() == DefFast::KIND_RET_ARG {
                    let fa = fast.arity();
                    let fidx = fast.arg_idx();
                    if arity == fa && arity <= 32 && fidx < fa {
                        let inner_e = rev_args[fa - 1 - fidx];
                        return expr_is_always_prop(
                            nodes,
                            levels,
                            lists,
                            decls,
                            by_name,
                            decl_sort_arity,
                            bvar_prop_arity,
                            max_decl_idx,
                            inner_e,
                            inner_pis,
                            depth + 1,
                        );
                    }
                }
            }
            false
        }
        TAG_BVAR => {
            let bidx = head.b() as usize;
            if bidx < inner_pis {
                return false;
            }
            let shifted = bidx - inner_pis;
            if shifted >= bvar_prop_arity.len() {
                return false;
            }
            let outer = bvar_prop_arity.len() - 1 - shifted;
            let pa = bvar_prop_arity[outer];
            pa != SORT_ARITY_NONE && arity == usize::from(pa)
        }
        _ => false,
    }
}

/// True iff `rhs` (after peeling leading `TAG_LAM`s and walking a `TAG_APP` spine)
/// heads a `DeclKind::Ctor` constant, gating `reduce.rs::try_lazy_proj_def_chain`.
fn def_rhs_heads_ctor(nodes: &[SrcNode], decls: &[DeclEntry], by_name: &[u32], mut e: E) -> bool {
    let mut hops = 0usize;
    while hops < 128 {
        let Some(&node) = nodes.get(e as usize) else {
            return false;
        };
        if node.tag() != TAG_LAM {
            break;
        }
        e = node.b();
        hops += 1;
    }
    let mut app_hops = 0usize;
    while app_hops < 128 {
        let Some(&node) = nodes.get(e as usize) else {
            return false;
        };
        if node.tag() == TAG_APP {
            e = node.a();
            app_hops += 1;
            continue;
        }
        if node.tag() != TAG_CONST {
            return false;
        }
        let Some(&idx) = by_name.get(node.a() as usize) else {
            return false;
        };
        return idx < PARTIAL_BIT && matches!(decls[idx as usize].kind, DeclKind::Ctor(_));
    }
    false
}

/// Precompute the 64-bit universe-invariant `Prop` parameter bitmask for declaration type `ty`.
/// Bit `i` (`0 <= i < 64`) is `1` iff parameter `i`'s domain is guaranteed to inhabit `Sort 0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_decl_prop_dom(
    nodes: &[SrcNode],
    levels: &[LevelNode],
    lists: &Lists,
    decls: &[DeclEntry],
    by_name: &[u32],
    decl_sort_arity: &[u8],
    max_decl_idx: usize,
    mut ty: E,
) -> u64 {
    let mut bvar_prop_arity = [SORT_ARITY_NONE; 64];
    let mut mask = 0u64;
    for i in 0..64 {
        let Some(&node) = nodes.get(ty as usize) else {
            break;
        };
        if node.tag() != TAG_PI {
            break;
        }
        let dom = node.a();
        if expr_is_always_prop(
            nodes,
            levels,
            lists,
            decls,
            by_name,
            decl_sort_arity,
            &bvar_prop_arity[..i],
            max_decl_idx,
            dom,
            0,
            0,
        ) {
            mask |= 1u64 << i;
        }
        bvar_prop_arity[i] = pi_sort0_arity(nodes, levels, lists, decls, by_name, dom, 0);
        ty = node.b();
    }
    mask
}

/// True iff `ty` (after peeling leading `Pi` binders) syntactically ends in a WHNF-rigid
/// non-`Pi` type whose sort is guaranteed nonzero: either `Sort(l)` for any `l` (since
/// `Sort(l) : Sort(l+1)` with `l+1 >= 1`) or a fully-applied `Ind` with `ind.returns_type`.
/// Neither `Sort(_)` nor a fully-applied `Ind` can reduce to a `Pi` type, so no well-typed
/// application of a declaration with this type can ever be a proof (`: Prop`).
fn ty_syntactically_not_proof(
    mut e: E,
    nodes: &[SrcNode],
    decls: &[DeclEntry],
    by_name: &[u32],
    inds: &[IndEntry],
) -> bool {
    let mut hops = 0usize;
    while hops < 256 {
        let Some(&node) = nodes.get(e as usize) else {
            return false;
        };
        if node.tag() == TAG_PI {
            e = node.b();
            hops += 1;
        } else {
            break;
        }
    }
    let Some(&node) = nodes.get(e as usize) else {
        return false;
    };
    if node.tag() == TAG_SORT {
        return true;
    }
    let mut cur = e;
    let mut arity = 0u32;
    while arity < 256 {
        let Some(&n) = nodes.get(cur as usize) else {
            return false;
        };
        match n.tag() {
            TAG_APP => {
                cur = n.a();
                arity += 1;
            }
            TAG_CONST => {
                let name = n.a() as usize;
                let Some(&ind_ix) = by_name.get(name) else {
                    return false;
                };
                if ind_ix >= PARTIAL_BIT {
                    return false;
                }
                let DeclKind::Ind(ii) = decls[ind_ix as usize].kind else {
                    return false;
                };
                let Some(ind) = inds.get(ii as usize) else {
                    return false;
                };
                return ind.returns_type && ind.params.checked_add(ind.indices) == Some(arity);
            }
            _ => return false,
        }
    }
    false
}

/// Compute `IndEntry::not_proof_fields` bitmask for a single-constructor structure `ind`:
/// bit `i < 64` is set iff field `i`'s domain type satisfies `ty_syntactically_not_proof`.
fn compute_ind_not_proof_fields(
    ind: &IndEntry,
    nodes: &[SrcNode],
    decls: &[DeclEntry],
    by_name: &[u32],
    inds: &[IndEntry],
) -> u64 {
    if ind.ctors.len() != 1 {
        return 0;
    }
    let ctor_name = ind.ctors[0] as usize;
    let Some(&ctor_ix) = by_name.get(ctor_name) else {
        return 0;
    };
    if ctor_ix >= PARTIAL_BIT {
        return 0;
    }
    let DeclKind::Ctor(_) = decls[ctor_ix as usize].kind else {
        return 0;
    };
    let mut e = decls[ctor_ix as usize].ty;
    for _ in 0..ind.params {
        let Some(&node) = nodes.get(e as usize) else {
            return 0;
        };
        if node.tag() != TAG_PI {
            return 0;
        }
        e = node.b();
    }
    let mut mask = 0u64;
    for fidx in 0..64u32 {
        let Some(&node) = nodes.get(e as usize) else {
            break;
        };
        if node.tag() != TAG_PI {
            break;
        }
        if ty_syntactically_not_proof(node.a(), nodes, decls, by_name, inds) {
            mask |= 1u64 << fidx;
        }
        e = node.b();
    }
    mask
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decl_kind_flag(
    kind: DeclKind,
    ty: E,
    nodes: &[SrcNode],
    decls: &[DeclEntry],
    by_name: &[u32],
    inds: &[IndEntry],
    ctors: &[CtorEntry],
    recs: &[RecEntry],
    v320: bool,
) -> u16 {
    match kind {
        DeclKind::Def { rhs, .. } => {
            let mut flags = if def_rhs_heads_ctor(nodes, decls, by_name, rhs) {
                NAME_FLAG_DEF | NAME_FLAG_CTOR_DEF
            } else {
                NAME_FLAG_DEF
            };
            if ty_syntactically_not_proof(ty, nodes, decls, by_name, inds) {
                flags |= NAME_FLAG_NOT_PROOF;
            }
            flags
        }
        DeclKind::Thm(_) => NAME_FLAG_THM,
        DeclKind::Ind(ii) => {
            if inds.get(ii as usize).is_some_and(|ind| ind.returns_type) {
                NAME_FLAG_IND | NAME_FLAG_NOT_PROOF | NAME_FLAG_TYPE_IND
            } else {
                NAME_FLAG_IND | NAME_FLAG_NOT_PROOF
            }
        }
        DeclKind::Ctor(ci) => {
            let mut flags = NAME_FLAG_CTOR;
            if let Some(c) = ctors.get(ci as usize) {
                if let Some(&ind_ix) = by_name.get(c.induct as usize) {
                    if ind_ix < PARTIAL_BIT {
                        if let DeclKind::Ind(ii) = decls[ind_ix as usize].kind {
                            if let Some(ind) = inds.get(ii as usize) {
                                if ind.returns_type {
                                    flags |= NAME_FLAG_TYPE_CTOR | NAME_FLAG_NOT_PROOF;
                                }
                                let is_struct = if v320 {
                                    ind.has_eta() && ind.ctors.len() == 1
                                } else {
                                    ind.all.len() == 1
                                        && ind.nested == 0
                                        && !ind.rec
                                        && ind.indices == 0
                                        && ind.ctors.len() == 1
                                };
                                if is_struct && (c.fields as usize) <= crate::MAX_CALL_ARITY {
                                    flags |= NAME_FLAG_STRUCT_CTOR;
                                }
                            }
                        }
                    }
                }
            }
            flags
        }
        DeclKind::Rec(ri) => {
            let mut flags = NAME_FLAG_REC;
            if let Some(rec) = recs.get(ri as usize) {
                if let Some(rule) = rec.rules.first() {
                    if let Some(&c_ix) = by_name.get(rule.ctor as usize) {
                        if c_ix < PARTIAL_BIT {
                            if let DeclKind::Ctor(ci) = decls[c_ix as usize].kind {
                                if let Some(c) = ctors.get(ci as usize) {
                                    if let Some(&ind_ix) = by_name.get(c.induct as usize) {
                                        if ind_ix < PARTIAL_BIT {
                                            if let DeclKind::Ind(ii) = decls[ind_ix as usize].kind {
                                                if let Some(ind) = inds.get(ii as usize) {
                                                    if ind.returns_type {
                                                        flags |= NAME_FLAG_REC_TYPE_FAM;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            flags
        }
        DeclKind::Quot(QuotKind::Lift | QuotKind::Ind) => NAME_FLAG_QUOT_ELIM,
        DeclKind::Quot(QuotKind::Type) => NAME_FLAG_NOT_PROOF,
        DeclKind::Quot(QuotKind::Ctor) => 0,
        DeclKind::Axiom | DeclKind::Opaque(_) => {
            if ty_syntactically_not_proof(ty, nodes, decls, by_name, inds) {
                NAME_FLAG_NOT_PROOF
            } else {
                0
            }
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
    nodes: &[SrcNode],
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
        let Some(&node) = nodes.get(cur as usize) else {
            return (u32::MAX, u8::MAX);
        };
        if node.tag() != TAG_LAM {
            return (u32::MAX, u8::MAX);
        }
        cur = node.b();
    }
    let body_root = cur;

    // 1. Try standard non-recursive shape: `p_m f_0 .. f_{F-1}`.
    let check_head_and_fields = |mut c: E| -> u32 {
        for expected_bvar in 0..n_fields {
            let Some(&node) = nodes.get(c as usize) else {
                return u32::MAX;
            };
            if node.tag() != TAG_APP {
                return u32::MAX;
            }
            let Some(&arg) = nodes.get(node.b() as usize) else {
                return u32::MAX;
            };
            if arg.tag() != TAG_BVAR || arg.b() != expected_bvar {
                return u32::MAX;
            }
            c = node.a();
        }
        let Some(&head) = nodes.get(c as usize) else {
            return u32::MAX;
        };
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
    let Some(&outer) = nodes.get(body_root as usize) else {
        return (u32::MAX, u8::MAX);
    };
    if outer.tag() != TAG_APP {
        return (u32::MAX, u8::MAX);
    }
    let minor_idx = check_head_and_fields(outer.a());
    if minor_idx == u32::MAX {
        return (u32::MAX, u8::MAX);
    }
    // Verify `outer.b()` is `rec_name.{rec_level_params} p_0 .. p_{P-1} f_r`.
    let Some(&ih) = nodes.get(outer.b() as usize) else {
        return (u32::MAX, u8::MAX);
    };
    if ih.tag() != TAG_APP {
        return (u32::MAX, u8::MAX);
    }
    let Some(&rf_node) = nodes.get(ih.b() as usize) else {
        return (u32::MAX, u8::MAX);
    };
    if rf_node.tag() != TAG_BVAR || rf_node.b() >= n_fields {
        return (u32::MAX, u8::MAX);
    }
    let rec_field = (n_fields - 1 - rf_node.b()) as u8;
    let mut rc = ih.a();
    for p_from_end in 0..n_prefix {
        let Some(&r_node) = nodes.get(rc as usize) else {
            return (u32::MAX, u8::MAX);
        };
        if r_node.tag() != TAG_APP {
            return (u32::MAX, u8::MAX);
        }
        let Some(&a_node) = nodes.get(r_node.b() as usize) else {
            return (u32::MAX, u8::MAX);
        };
        if a_node.tag() != TAG_BVAR || a_node.b() != n_fields + p_from_end {
            return (u32::MAX, u8::MAX);
        }
        rc = r_node.a();
    }
    let Some(&head_node) = nodes.get(rc as usize) else {
        return (u32::MAX, u8::MAX);
    };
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
    /// Precomputed `params + motives + minors + indices` (`u64` never overflows four `u32`s),
    /// eliminating LLVM's 256-bit `vpmovzxdq %ymm0` horizontal sum in `checked_major()` that
    /// previously emitted 221 `vzeroupper`s across PGO `eq_miss_opt`, while aligning `RecEntry`
    /// to an exact 64-byte power-of-two stride (`shl $6`, zero `imul $0x38`).
    pub(crate) major: u64,
    pub(crate) k: bool,
    pub(crate) rules: Box<[RecRuleEntry]>,
    pub(crate) all: Box<[Name]>,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(std::mem::size_of::<RecEntry>() == 64);

impl RecEntry {
    #[inline(always)]
    pub(crate) fn checked_major(&self) -> Option<usize> {
        usize::try_from(self.major).ok()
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
    pub(crate) nodes: Vec<SrcNode>,
    pub(crate) uses_hi: PagedHighUses,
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
    /// 5-state dense lookup indexed by `NameId`:
    /// - `u32::MAX`: unseen / unregistered
    /// - `SKIPPED_UNSAFE`: duplicate-checked unsafe decl skipped under `OleanLibrary`
    /// - `SKIPPED_PARTIAL`: partial decl omitted from subset programs (`from_arena_subset`)
    /// - `PARTIAL_BIT | pidx`: `compiler_partials[pidx]` (`pidx < SKIPPED_PARTIAL & !PARTIAL_BIT`)
    /// - `0..PARTIAL_BIT`: logical `decls[idx]`
    pub(crate) by_name: Vec<u32>,
    /// 2-byte declaration class & fast-path flags indexed by `Name`, kept strictly synced with `by_name`.
    pub(crate) name_flags: Vec<u16>,
    /// Per-declaration encoded syntactic `Sort` return arity (`decls[i]` -> `SORT_ARITY_*`).
    pub(crate) decl_sort_arity: Vec<u8>,
    /// Per-declaration 64-bit universe-invariant `Prop` parameter mask (`decls[i]`).
    pub(crate) decl_prop_dom: Vec<u64>,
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
    /// True when the program uses Lean `v4.38` (`lean4export 3.2.0`) semantics.
    pub(crate) v320: bool,
    /// Precomputed global `NamesOnlyEarlierConstants` certificate (`Some(true)` iff every
    /// `TAG_CONST`/`TAG_PROJ` reachable from every safe group strictly precedes its
    /// visibility limit and all nodes are DAG-ordered). `None` when not precomputed.
    pub(crate) no_forward_refs: Option<bool>,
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
    pub(crate) nodes: &'a [SrcNode],
    pub(crate) decls: &'a [DeclEntry],
    pub(crate) by_name: &'a [u32],
    pub(crate) name_flags: &'a [u16],
    pub(crate) decl_sort_arity: &'a [u8],
    pub(crate) decl_prop_dom: &'a [u64],
    pub(crate) uses_hi: &'a PagedHighUses,
    pub(crate) big: &'a [BigUint],
    pub(crate) strings: &'a [Box<str>],
    pub(crate) byte_arrays: &'a [Box<[u8]>],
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
fn strip_mdata_slices(exprs: &[u64], overflow: &[ExprHot], mut id: u32) -> R<u32> {
    let mut hops = 0usize;
    loop {
        let Some(&raw) = exprs.get(id as usize) else {
            return Err(V2Error::invalid(
                "INVALID_EXPR",
                format!("ExprId({id}) out of bounds"),
            ));
        };
        let p = PackedExpr::from_raw(raw);
        if p.tag() == packed_tag::MDATA {
            id = p.b();
        } else if p.tag() == packed_tag::WIDE {
            let Some(&hot) = overflow.get(p.b() as usize) else {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("Wide overflow index {} out of bounds", p.b()),
                ));
            };
            if hot.tag != ExprTag::MData {
                return Ok(id);
            }
            id = hot.a;
        } else {
            return Ok(id);
        }
        hops += 1;
        if hops > exprs.len() {
            return Err(V2Error::invalid("INVALID_EXPR", "cyclic MData chain"));
        }
    }
}

#[inline]
fn strip_mdata(arena: &GlobalArena, id: u32) -> R<u32> {
    strip_mdata_slices(&arena.expr_packed, &arena.expr_wide.overflow, id)
}

/// Lightweight name-table interface shared by `GlobalArena` (`source.rs`) and
/// `CompactNames` (`direct.rs`) so declaration registration, header validation,
/// and inductive/recursor lowering live in a single canonical implementation.
pub(crate) trait NameAccess {
    fn name_count(&self) -> usize;
    fn format_name_str(&self, name: NameId) -> String;
    fn is_reserved_quot(&self, name: NameId) -> bool;
}

impl NameAccess for GlobalArena {
    #[inline]
    fn name_count(&self) -> usize {
        self.names.len()
    }

    #[inline]
    fn format_name_str(&self, name: NameId) -> String {
        format_name(self, name)
    }

    #[inline]
    fn is_reserved_quot(&self, name: NameId) -> bool {
        self.names.is_reserved_quot_name(name)
    }
}

pub(crate) fn check_dup_level_params(
    names: &impl NameAccess,
    decl_name: NameId,
    params: &[NameId],
) -> R<()> {
    for &lp in params {
        if (lp.0 as usize) >= names.name_count() {
            return Err(V2Error::invalid(
                "INVALID_NAME",
                format!(
                    "level parameter NameId({}) out of bounds in {}",
                    lp.0,
                    names.format_name_str(decl_name)
                ),
            ));
        }
    }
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
                        names.format_name_str(lp),
                        names.format_name_str(decl_name)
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
                        names.format_name_str(lp),
                        names.format_name_str(decl_name)
                    ),
                ));
            }
        }
    }
    Ok(())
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
        let Some(&raw) = arena.expr_packed.get(id.0 as usize) else {
            continue;
        };
        let p = PackedExpr::from_raw(raw);
        match p.tag() {
            packed_tag::CONST => {
                if NameId(p.a()) == target {
                    return true;
                }
            }
            packed_tag::PROJ | packed_tag::MDATA => stack.push(ExprId(p.b())),
            packed_tag::APP | packed_tag::LAM | packed_tag::PI => {
                stack.push(ExprId(p.a()));
                stack.push(ExprId(p.b()));
            }
            packed_tag::LET => {
                if let Some(&(ty, val)) = arena.expr_wide.lets.get(p.a() as usize) {
                    stack.push(ExprId(ty));
                    stack.push(ExprId(val));
                }
                stack.push(ExprId(p.b()));
            }
            packed_tag::WIDE => {
                let Some(&e) = arena.expr_wide.overflow.get(p.b() as usize) else {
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
                    ExprTag::BVar
                    | ExprTag::Sort
                    | ExprTag::LitNat
                    | ExprTag::LitStr
                    | ExprTag::LitBytes
                    | ExprTag::FVar => {}
                }
            }
            _ => {}
        }
    }
    false
}

fn expr_mentions_const_src(
    nodes: &[SrcNode],
    lets: &[(E, E)],
    root: ExprId,
    target: NameId,
) -> bool {
    let mut stack = vec![root.0];
    let mut seen = FxHashSet::default();
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(&node) = nodes.get(id as usize) else {
            continue;
        };
        match node.tag() {
            TAG_CONST => {
                if node.a() == target.0 {
                    return true;
                }
            }
            TAG_PROJ => stack.push(node.b()),
            TAG_APP | TAG_LAM | TAG_PI => {
                stack.push(node.a());
                stack.push(node.b());
            }
            TAG_LET => {
                if let Some(&(ty, val)) = lets.get(node.a() as usize) {
                    stack.push(ty);
                    stack.push(val);
                }
                stack.push(node.b());
            }
            _ => {}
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
        } if arena.names.is_last_seg_str(*name, "_unsafe_rec")
            || expr_mentions_const(arena, *val, *name)
    )
}

fn compute_level_open(levels: &[LevelNode]) -> Vec<bool> {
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
    level_open
}

#[inline(always)]
fn compute_node_uses(
    node: SrcExpr,
    lets: &[(E, E)],
    lists: &Lists,
    level_open: &[bool],
    nodes: &[SrcNode],
    uses_hi: &PagedHighUses,
) -> (u32, u32) {
    match node.tag() {
        TAG_BVAR => uses_bvar(node.b()),
        TAG_SORT => {
            if level_open.get(node.b() as usize).copied().unwrap_or(false) {
                (OPEN_LEVELS, 0)
            } else {
                (0, 0)
            }
        }
        TAG_CONST => {
            let open = lists
                .get(node.b())
                .iter()
                .any(|&u| level_open.get(u as usize).copied().unwrap_or(false));
            if open {
                (OPEN_LEVELS, 0)
            } else {
                (0, 0)
            }
        }
        TAG_APP => {
            let a = node.a();
            let b = node.b();
            let ua = nodes.get(a as usize).map_or(0, |n| n.uses);
            let ub = nodes.get(b as usize).map_or(0, |n| n.uses);
            let lo = ua | ub;
            let hi = if (lo & HIGH_USE) != 0 {
                let ha = if (ua & HIGH_USE) != 0 {
                    uses_hi.get(a)
                } else {
                    0
                };
                let hb = if (ub & HIGH_USE) != 0 {
                    uses_hi.get(b)
                } else {
                    0
                };
                ha | hb
            } else {
                0
            };
            (lo, hi)
        }
        TAG_LAM | TAG_PI => {
            let a = node.a();
            let b = node.b();
            let ua = nodes.get(a as usize).map_or(0, |n| n.uses);
            let ub = nodes.get(b as usize).map_or(0, |n| n.uses);
            let hb = if (ub & HIGH_USE) != 0 {
                uses_hi.get(b)
            } else {
                0
            };
            let (blo, bhi) = uses_under_binder(ub, hb);
            let lo = ua | blo;
            let hi = if (lo & HIGH_USE) != 0 {
                let ha = if (ua & HIGH_USE) != 0 {
                    uses_hi.get(a)
                } else {
                    0
                };
                ha | bhi
            } else {
                0
            };
            (lo, hi)
        }
        TAG_LET => {
            let (ty, val) = lets[node.a() as usize];
            let b = node.b();
            let ut = nodes.get(ty as usize).map_or(0, |n| n.uses);
            let uv = nodes.get(val as usize).map_or(0, |n| n.uses);
            let ub = nodes.get(b as usize).map_or(0, |n| n.uses);
            let hb = if (ub & HIGH_USE) != 0 {
                uses_hi.get(b)
            } else {
                0
            };
            let (blo, bhi) = uses_under_binder(ub, hb);
            let lo = ut | uv | blo;
            let hi = if (lo & HIGH_USE) != 0 {
                let ht = if (ut & HIGH_USE) != 0 {
                    uses_hi.get(ty)
                } else {
                    0
                };
                let hv = if (uv & HIGH_USE) != 0 {
                    uses_hi.get(val)
                } else {
                    0
                };
                ht | hv | bhi
            } else {
                0
            };
            (lo, hi)
        }
        TAG_PROJ => {
            let b = node.b();
            let ub = nodes.get(b as usize).map_or(0, |n| n.uses);
            let hb = if (ub & HIGH_USE) != 0 {
                uses_hi.get(b)
            } else {
                0
            };
            (ub, hb)
        }
        _ => (0, 0),
    }
}

/// Populate exact 61-bit `(nodes[start..n].uses, uses_hi)` in place.
/// Fast-paths strictly topological arenas (`child < i`) in a single linear pass with zero
/// auxiliary stack/visited allocations, seamlessly falling back to iterative post-order DFS
/// if any node in `start..n` references a forward `ExprId >= i`.
fn sync_uses_range(
    nodes: &mut [SrcNode],
    lets: &[(E, E)],
    levels: &[LevelNode],
    lists: &Lists,
    start: usize,
    uses_hi: &mut PagedHighUses,
) {
    let n = nodes.len();
    if start >= n {
        return;
    }
    let level_open = compute_level_open(levels);

    let mut non_topo = false;
    for i in start..n {
        let node = nodes[i].expr();
        let has_fwd = match node.tag() {
            TAG_APP | TAG_LAM | TAG_PI => (node.a() as usize) >= i || (node.b() as usize) >= i,
            TAG_LET => {
                let (ty, val) = lets[node.a() as usize];
                (ty as usize) >= i || (val as usize) >= i || (node.b() as usize) >= i
            }
            TAG_PROJ => (node.b() as usize) >= i,
            _ => false,
        };
        if has_fwd {
            non_topo = true;
            break;
        }
        let (lo, hi) = compute_node_uses(node, lets, lists, &level_open, nodes, uses_hi);
        nodes[i].uses = lo;
        if hi != 0 {
            uses_hi.set(i as E, hi);
        }
    }
    if !non_topo {
        return;
    }

    // Fallback for crafted non-topological DAGs (`child >= i`).
    let mut visited = vec![0u8; n];
    visited[..start].fill(2);
    let mut stack: Vec<(usize, bool)> = Vec::new();
    for root in start..n {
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
                let node = nodes[i].expr();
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
                let node = nodes[i].expr();
                let (lo, hi) = compute_node_uses(node, lets, lists, &level_open, nodes, uses_hi);
                nodes[i].uses = lo;
                if hi != 0 {
                    uses_hi.set(i as E, hi);
                }
                visited[i] = 2;
            }
        }
    }
}

#[inline]
pub(crate) fn intern_name_list(lists: &mut Lists, lvl_buf: &mut Vec<u32>, ns: &[NameId]) -> List {
    if ns.is_empty() {
        return 0;
    }
    if ns.len() == 1 {
        return lists.intern(&[ns[0].0]);
    }
    lvl_buf.clear();
    for &n in ns {
        lvl_buf.push(n.0);
    }
    lists.intern(lvl_buf)
}

pub(crate) fn check_decl_all(names: &impl NameAccess, decl_name: NameId, all: &[NameId]) -> R<()> {
    // Lean 4's kernel does not require `def`/`thm`/`opaque` `.all` metadata to be
    // non-empty, duplicate-free, or contain `decl_name` itself (for example, Lean 4.38
    // `Mathlib.Util.CompileInductive` renames auxiliary definitions without rewriting
    // `.all`, leaving `all = [Option.recOn]` on `Option.recOn._@.Mathlib.Util.CompileInductive...`).
    // Validate only that every referenced `NameId` is interned and in bounds.
    let name_len = names.name_count();
    for &member in all {
        if (member.0 as usize) >= name_len {
            return Err(V2Error::invalid(
                "INVALID_NAME",
                format!(
                    "group member NameId({}) out of bounds in {}",
                    member.0,
                    names.format_name_str(decl_name)
                ),
            ));
        }
    }
    Ok(())
}

#[inline]
fn is_reserved_quot_name(names: &impl NameAccess, name: NameId) -> bool {
    names.is_reserved_quot(name)
}

#[inline]
pub(crate) fn register_name(
    names: &impl NameAccess,
    by_name: &mut Vec<u32>,
    name: NameId,
    encoded_id: u32,
    is_quot: bool,
    undo: &mut Option<&mut Vec<(u32, u32)>>,
) -> R<()> {
    let ni = name.0 as usize;
    if ni >= names.name_count() {
        return Err(V2Error::invalid(
            "INVALID_NAME",
            format!("NameId({}) out of bounds in declaration", name.0),
        ));
    }
    if !is_quot && is_reserved_quot_name(names, name) {
        return Err(V2Error::invalid(
            "RESERVED_QUOT_NAME",
            format!(
                "quotient name {} is reserved for Decl::Quot",
                names.format_name_str(name)
            ),
        ));
    }
    if ni >= by_name.len() {
        let target = names.name_count().max(ni + 1);
        by_name.resize(target, u32::MAX);
    }
    let prev = by_name[ni];
    if prev != u32::MAX {
        return Err(V2Error::invalid(
            "DUP_DECL",
            format!("duplicate declaration: {}", names.format_name_str(name)),
        ));
    }
    if let Some(log) = undo.as_deref_mut() {
        log.push((name.0, prev));
    }
    by_name[ni] = encoded_id;
    Ok(())
}

/// Sink trait parameterizing the unified `ExprHot -> SrcExpr` lowering across
/// parallel chunked translation, sequential incremental sync, and subset extraction.
trait ExprLowerSink {
    fn intern_single_level(&mut self, lid: u32) -> R<List>;
    fn intern_const_levels(
        &mut self,
        cold_levels: &[LevelId],
        num_levels: usize,
        start: usize,
        count: usize,
        idx: usize,
    ) -> R<List>;
    fn map_child(&self, child: u32, idx: usize, kind: &'static str) -> R<E>;
    fn push_let(&mut self, ty: E, val: E, idx: usize) -> R<u32>;
    fn push_proj(&mut self, sname: u32, fidx: u32, idx: usize) -> R<u32>;
    fn push_nat64(&mut self, v: u64, idx: usize) -> R<u32>;
    fn push_mdata(&mut self, idx: usize) -> R<SrcExpr>;
}

/// Validate a non-empty `Const` universe level slice from `cold_levels` into `lvl_buf`.
#[inline]
fn validate_const_level_slice(
    cold_levels: &[LevelId],
    num_levels: usize,
    start: usize,
    count: usize,
    idx: usize,
    lvl_buf: &mut Vec<u32>,
) -> R<()> {
    let end = start.saturating_add(count);
    let Some(slice) = cold_levels.get(start..end) else {
        return Err(V2Error::invalid(
            "INVALID_LEVEL_SLICE",
            format!("Const level slice out of bounds in expr {idx}"),
        ));
    };
    lvl_buf.clear();
    for &lid in slice {
        if (lid.0 as usize) >= num_levels {
            return Err(V2Error::invalid(
                "INVALID_LEVEL",
                format!("LevelId({}) out of bounds in Const expr {idx}", lid.0),
            ));
        }
        lvl_buf.push(lid.0);
    }
    Ok(())
}

/// Single canonical `ExprHot -> SrcExpr` lowering shared by `translate_exprs_range_parallel_inner`,
/// `sync_exprs_up_to_inner`, and `from_arena_subset`.
#[inline(always)]
fn lower_expr_hot<S: ExprLowerSink>(
    arena: &GlobalArena,
    hot: ExprHot,
    idx: usize,
    sink: &mut S,
) -> R<SrcExpr> {
    let num_names = arena.names.len();
    let num_levels = arena.levels.len();
    Ok(match hot.tag {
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
                    format!("NameId({}) out of bounds in Const expr {idx}", hot.a),
                ));
            }
            let list_id = if hot.c == 0 {
                0
            } else {
                sink.intern_const_levels(
                    &arena.cold_levels,
                    num_levels,
                    hot.b as usize,
                    hot.c as usize,
                    idx,
                )?
            };
            SrcExpr::new(TAG_CONST, hot.a, list_id)
        }
        ExprTag::App => {
            let a = sink.map_child(hot.a, idx, "App")?;
            let b = sink.map_child(hot.b, idx, "App")?;
            SrcExpr::new(TAG_APP, a, b)
        }
        ExprTag::Lam => {
            let a = sink.map_child(hot.a, idx, "Lam")?;
            let b = sink.map_child(hot.b, idx, "Lam")?;
            SrcExpr::new(TAG_LAM, a, b)
        }
        ExprTag::ForallE => {
            let a = sink.map_child(hot.a, idx, "ForallE")?;
            let b = sink.map_child(hot.b, idx, "ForallE")?;
            SrcExpr::new(TAG_PI, a, b)
        }
        ExprTag::LetE => {
            let ty = sink.map_child(hot.a, idx, "LetE")?;
            let val = sink.map_child(hot.b, idx, "LetE")?;
            let body = sink.map_child(hot.c, idx, "LetE")?;
            let let_idx = sink.push_let(ty, val, idx)?;
            SrcExpr::new(TAG_LET, let_idx, body)
        }
        ExprTag::LitNat => {
            if hot.c == 0 {
                if hot.b == 0 {
                    SrcExpr::new(TAG_NAT, NAT_INLINE_U32, hot.a)
                } else {
                    let v = u64::from(hot.a) | (u64::from(hot.b) << 32);
                    let idx64 = sink.push_nat64(v, idx)?;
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
        ExprTag::LitBytes => {
            if (hot.a as usize) >= arena.cold_bytes.len() {
                return Err(V2Error::invalid(
                    "INVALID_BYTES",
                    format!("cold_bytes index {} out of bounds", hot.a),
                ));
            }
            SrcExpr::new(TAG_BYTES, 0, hot.a)
        }
        ExprTag::Proj => {
            let obj = sink.map_child(hot.c, idx, "Proj")?;
            let proj_idx = sink.push_proj(hot.a, hot.b, idx)?;
            SrcExpr::new(TAG_PROJ, proj_idx, obj)
        }
        ExprTag::MData => sink.push_mdata(idx)?,
        ExprTag::FVar => SrcExpr::new(TAG_FVAR, 0, hot.a),
    })
}

/// Canonical `PackedExpr -> SrcExpr` lowering shared by `translate_exprs_range_parallel_inner`,
/// `sync_exprs_up_to_inner`, and `from_arena_subset`.
#[inline(always)]
fn lower_packed_expr<S: ExprLowerSink>(
    arena: &GlobalArena,
    p: PackedExpr,
    idx: usize,
    sink: &mut S,
) -> R<SrcExpr> {
    let num_names = arena.names.len();
    let num_levels = arena.levels.len();
    Ok(match p.tag() {
        packed_tag::BVAR => SrcExpr::new(TAG_BVAR, 0, p.b()),
        packed_tag::SORT => {
            if (p.b() as usize) >= num_levels {
                return Err(V2Error::invalid(
                    "INVALID_LEVEL",
                    format!("LevelId({}) out of bounds in expr {idx}", p.b()),
                ));
            }
            SrcExpr::new(TAG_SORT, 0, p.b())
        }
        packed_tag::CONST => {
            if (p.a() as usize) >= num_names {
                return Err(V2Error::invalid(
                    "INVALID_NAME",
                    format!("NameId({}) out of bounds in Const expr {idx}", p.a()),
                ));
            }
            let b = p.b();
            let list_id = if b == 0 {
                0
            } else if (b & packed_tag::CONST_SINGLETON_BIT) != 0 {
                let lid = b & !packed_tag::CONST_SINGLETON_BIT;
                if (lid as usize) >= num_levels {
                    return Err(V2Error::invalid(
                        "INVALID_LEVEL",
                        format!("LevelId({lid}) out of bounds in Const expr {idx}"),
                    ));
                }
                sink.intern_single_level(lid)?
            } else {
                let span_idx = (b - 1) as usize;
                let Some(&(start, count)) = arena.expr_wide.const_spans.get(span_idx) else {
                    return Err(V2Error::invalid(
                        "INVALID_LEVEL_SLICE",
                        format!("Const level span {span_idx} out of bounds in expr {idx}"),
                    ));
                };
                sink.intern_const_levels(
                    &arena.cold_levels,
                    num_levels,
                    start as usize,
                    count as usize,
                    idx,
                )?
            };
            SrcExpr::new(TAG_CONST, p.a(), list_id)
        }
        packed_tag::APP => {
            let a = sink.map_child(p.a(), idx, "App")?;
            let b = sink.map_child(p.b(), idx, "App")?;
            SrcExpr::new(TAG_APP, a, b)
        }
        packed_tag::LAM => {
            let a = sink.map_child(p.a(), idx, "Lam")?;
            let b = sink.map_child(p.b(), idx, "Lam")?;
            SrcExpr::new(TAG_LAM, a, b)
        }
        packed_tag::PI => {
            let a = sink.map_child(p.a(), idx, "ForallE")?;
            let b = sink.map_child(p.b(), idx, "ForallE")?;
            SrcExpr::new(TAG_PI, a, b)
        }
        packed_tag::LET => {
            let Some(&(raw_ty, raw_val)) = arena.expr_wide.lets.get(p.a() as usize) else {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("LetE wide index {} out of bounds in expr {idx}", p.a()),
                ));
            };
            let ty = sink.map_child(raw_ty, idx, "LetE")?;
            let val = sink.map_child(raw_val, idx, "LetE")?;
            let body = sink.map_child(p.b(), idx, "LetE")?;
            let let_idx = sink.push_let(ty, val, idx)?;
            SrcExpr::new(TAG_LET, let_idx, body)
        }
        packed_tag::NAT => match p.a() {
            packed_tag::NAT_INLINE_U32 => SrcExpr::new(TAG_NAT, NAT_INLINE_U32, p.b()),
            packed_tag::NAT_TABLE_U64 => {
                let Some(&v) = arena.expr_wide.nat64s.get(p.b() as usize) else {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("LitNat u64 index {} out of bounds in expr {idx}", p.b()),
                    ));
                };
                let idx64 = sink.push_nat64(v, idx)?;
                SrcExpr::new(TAG_NAT, NAT_TABLE_U64, idx64)
            }
            packed_tag::NAT_COLD_BIG => {
                let big_idx = p.b();
                if (big_idx as usize) >= arena.cold_bignats.len() {
                    return Err(V2Error::invalid(
                        "INVALID_BIGNAT",
                        format!("cold_bignats index {big_idx} out of bounds"),
                    ));
                }
                SrcExpr::new(TAG_NAT, NAT_COLD_BIG, big_idx)
            }
            _ => {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("invalid LitNat sub-kind {} in expr {idx}", p.a()),
                ));
            }
        },
        packed_tag::STR => {
            if (p.b() as usize) >= arena.cold_strings.len() {
                return Err(V2Error::invalid(
                    "INVALID_STRING",
                    format!("cold_strings index {} out of bounds", p.b()),
                ));
            }
            SrcExpr::new(TAG_STR, 0, p.b())
        }
        packed_tag::BYTES => {
            if (p.b() as usize) >= arena.cold_bytes.len() {
                return Err(V2Error::invalid(
                    "INVALID_BYTES",
                    format!("cold_bytes index {} out of bounds", p.b()),
                ));
            }
            SrcExpr::new(TAG_BYTES, 0, p.b())
        }
        packed_tag::PROJ => {
            let Some(&(sname, fidx)) = arena.expr_wide.projs.get(p.a() as usize) else {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("Proj wide index {} out of bounds in expr {idx}", p.a()),
                ));
            };
            let obj = sink.map_child(p.b(), idx, "Proj")?;
            let proj_idx = sink.push_proj(sname, fidx, idx)?;
            SrcExpr::new(TAG_PROJ, proj_idx, obj)
        }
        packed_tag::MDATA => sink.push_mdata(idx)?,
        packed_tag::FVAR => SrcExpr::new(TAG_FVAR, 0, p.b()),
        packed_tag::WIDE => {
            let Some(&hot) = arena.expr_wide.overflow.get(p.b() as usize) else {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("Wide overflow index {} out of bounds in expr {idx}", p.b()),
                ));
            };
            return lower_expr_hot(arena, hot, idx, sink);
        }
        _ => {
            return Err(V2Error::invalid(
                "INVALID_EXPR",
                format!("invalid packed expr tag {} in expr {idx}", p.tag()),
            ));
        }
    })
}

/// Zero-copy in-place validation for `OwnedProgram::from_arena_consuming`.
/// Verifies every field against bounds while leaving already-canonical `SrcExpr` slots untouched.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn validate_packed_expr_in_place(
    p: PackedExpr,
    idx: usize,
    n_u32: u32,
    num_names: usize,
    num_levels: usize,
    reserved_singletons: usize,
    lets: &[(E, E)],
    projs: &[(Name, u32)],
    nat64s_len: usize,
    const_spans: &[(u32, u32)],
    cold_levels: &[LevelId],
    cold_bignats_len: usize,
    cold_strings_len: usize,
    cold_bytes_len: usize,
    lvl_buf: &mut Vec<u32>,
    lists: &mut Lists,
    mut on_const_rewrite: impl FnMut(List),
    mut on_mdata: impl FnMut(u32),
) -> R<()> {
    match p.tag() {
        packed_tag::BVAR | packed_tag::FVAR => Ok(()),
        packed_tag::SORT => {
            if (p.b() as usize) >= num_levels {
                return Err(V2Error::invalid(
                    "INVALID_LEVEL",
                    format!("LevelId({}) out of bounds in expr {idx}", p.b()),
                ));
            }
            Ok(())
        }
        packed_tag::CONST => {
            if (p.a() as usize) >= num_names {
                return Err(V2Error::invalid(
                    "INVALID_NAME",
                    format!("NameId({}) out of bounds in Const expr {idx}", p.a()),
                ));
            }
            let b = p.b();
            if b == 0 {
                return Ok(());
            }
            if (b & packed_tag::CONST_SINGLETON_BIT) != 0 {
                let lid = b & !packed_tag::CONST_SINGLETON_BIT;
                if (lid as usize) >= num_levels {
                    return Err(V2Error::invalid(
                        "INVALID_LEVEL",
                        format!("LevelId({lid}) out of bounds in Const expr {idx}"),
                    ));
                }
                if (lid as usize) >= reserved_singletons {
                    let list_id = lists.intern(&[lid]);
                    on_const_rewrite(list_id);
                }
                return Ok(());
            }
            let span_idx = (b - 1) as usize;
            let Some(&(start, count)) = const_spans.get(span_idx) else {
                return Err(V2Error::invalid(
                    "INVALID_LEVEL_SLICE",
                    format!("Const level span {span_idx} out of bounds in expr {idx}"),
                ));
            };
            if count == 0 {
                on_const_rewrite(0);
                return Ok(());
            }
            if count == 1 {
                let Some(&lid) = cold_levels.get(start as usize) else {
                    return Err(V2Error::invalid(
                        "INVALID_LEVEL_SLICE",
                        format!("Const level slice out of bounds in expr {idx}"),
                    ));
                };
                if (lid.0 as usize) >= num_levels {
                    return Err(V2Error::invalid(
                        "INVALID_LEVEL",
                        format!("LevelId({}) out of bounds in Const expr {idx}", lid.0),
                    ));
                }
                if (lid.0 as usize) < reserved_singletons {
                    on_const_rewrite(SINGLETON_BIT | lid.0);
                } else {
                    let list_id = lists.intern(&[lid.0]);
                    on_const_rewrite(list_id);
                }
                return Ok(());
            }
            validate_const_level_slice(
                cold_levels,
                num_levels,
                start as usize,
                count as usize,
                idx,
                lvl_buf,
            )?;
            let list_id = lists.intern(lvl_buf);
            on_const_rewrite(list_id);
            Ok(())
        }
        packed_tag::APP => {
            if p.a() >= n_u32 || p.b() >= n_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("App child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        packed_tag::LAM => {
            if p.a() >= n_u32 || p.b() >= n_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("Lam child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        packed_tag::PI => {
            if p.a() >= n_u32 || p.b() >= n_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("ForallE child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        packed_tag::LET => {
            let Some(&(ty, val)) = lets.get(p.a() as usize) else {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("LetE wide index {} out of bounds in expr {idx}", p.a()),
                ));
            };
            if ty >= n_u32 || val >= n_u32 || p.b() >= n_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("LetE child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        packed_tag::NAT => match p.a() {
            packed_tag::NAT_INLINE_U32 => Ok(()),
            packed_tag::NAT_TABLE_U64 => {
                if (p.b() as usize) >= nat64s_len {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("LitNat u64 index {} out of bounds in expr {idx}", p.b()),
                    ));
                }
                Ok(())
            }
            packed_tag::NAT_COLD_BIG => {
                if (p.b() as usize) >= cold_bignats_len {
                    return Err(V2Error::invalid(
                        "INVALID_BIGNAT",
                        format!("cold_bignats index {} out of bounds", p.b()),
                    ));
                }
                Ok(())
            }
            _ => Err(V2Error::invalid(
                "INVALID_EXPR",
                format!("invalid LitNat sub-kind {} in expr {idx}", p.a()),
            )),
        },
        packed_tag::STR => {
            if (p.b() as usize) >= cold_strings_len {
                return Err(V2Error::invalid(
                    "INVALID_STRING",
                    format!("cold_strings index {} out of bounds", p.b()),
                ));
            }
            Ok(())
        }
        packed_tag::BYTES => {
            if (p.b() as usize) >= cold_bytes_len {
                return Err(V2Error::invalid(
                    "INVALID_BYTES",
                    format!("cold_bytes index {} out of bounds", p.b()),
                ));
            }
            Ok(())
        }
        packed_tag::PROJ => {
            if (p.a() as usize) >= projs.len() || p.b() >= n_u32 {
                return Err(V2Error::invalid(
                    "INVALID_EXPR",
                    format!("Proj child out of bounds in expr {idx}"),
                ));
            }
            Ok(())
        }
        packed_tag::MDATA => {
            on_mdata(idx as u32);
            Ok(())
        }
        _ => Err(V2Error::invalid(
            "INVALID_EXPR",
            format!("invalid packed expr tag {} in expr {idx}", p.tag()),
        )),
    }
}

impl OwnedProgram {
    pub(crate) fn new() -> Self {
        Self {
            nodes: Vec::new(),
            uses_hi: PagedHighUses::default(),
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
            decl_sort_arity: Vec::new(),
            decl_prop_dom: Vec::new(),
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
            v320: false,
            no_forward_refs: None,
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

    /// True zero-copy consuming lowering: moves `GlobalArena::expr_packed`, `lets`, `projs`,
    /// and `nat64s` directly into `OwnedProgram`, validates and selectively rewrites multi-level
    /// `Const`s and `MData` in place, and releases dead arena tables before checking.
    pub(crate) fn from_arena_consuming(
        arena: &mut GlobalArena,
        policy: CheckPolicy,
        workers: usize,
    ) -> R<Self> {
        if !arena.expr_wide.overflow.is_empty() {
            let owned = Self::from_arena(arena, policy, workers)?;
            if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
                validate_extra_theorems_against_arena(
                    arena,
                    &arena.extra_theorems,
                    arena.decls.len(),
                )
                .map_err(V2Error::from_outcome)?;
                check_reexport_and_upgrade_cycles(arena, &[], &arena.extra_theorems)
                    .map_err(V2Error::from_outcome)?;
            }
            arena.release_expr_hot_and_tables();
            return Ok(owned);
        }

        let n = arena.expr_packed.len();
        if arena.expr_uses.len() != n {
            return Err(V2Error::invalid(
                "INVALID_EXPR",
                format!(
                    "expr_uses length {} does not match expr_packed length {n}",
                    arena.expr_uses.len()
                ),
            ));
        }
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
        if arena.expr_wide.lets.len() >= MAX_28BIT {
            return Err(V2Error::declined("Let node count exceeds 28-bit limit"));
        }
        if arena.expr_wide.projs.len() >= MAX_28BIT {
            return Err(V2Error::declined("Proj node count exceeds 28-bit limit"));
        }
        if arena.expr_wide.nat64s.len() > u32::MAX as usize {
            return Err(V2Error::declined("nat64 literal table overflow"));
        }

        // Drop non-checking arena tables upfront to minimize peak RSS during lowering.
        // Keep `let_non_dep_bits` until after `extra_theorems` alpha-equiv validation if needed.
        arena.drop_expr_intern_tables();
        arena.cold_binders = Vec::new();
        arena.expr_wide.binder_entries = Vec::new();
        if arena.extra_theorems.is_empty() {
            arena.expr_wide.let_non_dep_bits = Vec::new();
        }

        let mut owned = Self::new();
        owned.v320 = arena.format_version.as_deref() == Some("3.2.0");
        owned.lists = Lists::with_singletons(arena.levels.len());
        let reserved_singletons = owned.lists.singletons.len();
        let mut raw_exprs = std::mem::take(&mut arena.expr_packed);
        owned.lets = std::mem::take(&mut arena.expr_wide.lets);
        owned.projs = std::mem::take(&mut arena.expr_wide.projs);
        owned.nat64s = std::mem::take(&mut arena.expr_wide.nat64s);
        owned.decls.reserve(arena.decls.len());
        owned.groups.reserve(arena.decls.len());
        owned.inds.reserve(arena.inductive_blocks.len());
        owned.recs.reserve(arena.inductive_blocks.len());
        owned.ctors.reserve(arena.inductive_blocks.len() * 2);

        let n_u32 = n as u32;
        let num_names = arena.names.len();
        let num_levels = arena.levels.len();
        let nat64s_len = owned.nat64s.len();
        let cold_bignats_len = arena.cold_bignats.len();
        let cold_strings_len = arena.cold_strings.len();
        let cold_bytes_len = arena.cold_bytes.len();

        #[cfg(feature = "native-io")]
        let use_parallel = workers > 1 && n >= 65_536;
        #[cfg(not(feature = "native-io"))]
        let use_parallel = {
            let _ = workers;
            false
        };

        if use_parallel {
            #[cfg(feature = "native-io")]
            {
                let eff = workers.min(16).min(n / 16_384).max(1);
                let chunk_len = n.div_ceil(eff);
                struct ConsumeChunk {
                    lists: Lists,
                    const2_pos: Vec<(u32, List)>,
                    mdata_pos: Vec<u32>,
                }
                let const_spans_ref = &arena.expr_wide.const_spans;
                let cold_levels_ref = &arena.cold_levels;
                let lets_ref = &owned.lets;
                let projs_ref = &owned.projs;

                let chunks: Vec<ConsumeChunk> = std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(eff);
                    for (chunk_i, slice) in raw_exprs.chunks(chunk_len).enumerate() {
                        let base_idx = chunk_i * chunk_len;
                        handles.push(scope.spawn(move || -> R<ConsumeChunk> {
                            let mut chunk = ConsumeChunk {
                                lists: Lists::new(),
                                const2_pos: Vec::new(),
                                mdata_pos: Vec::new(),
                            };
                            let mut lvl_buf = Vec::with_capacity(8);
                            for (off, &raw) in slice.iter().enumerate() {
                                let p = PackedExpr::from_raw(raw);
                                validate_packed_expr_in_place(
                                    p,
                                    base_idx + off,
                                    n_u32,
                                    num_names,
                                    num_levels,
                                    reserved_singletons,
                                    lets_ref,
                                    projs_ref,
                                    nat64s_len,
                                    const_spans_ref,
                                    cold_levels_ref,
                                    cold_bignats_len,
                                    cold_strings_len,
                                    cold_bytes_len,
                                    &mut lvl_buf,
                                    &mut chunk.lists,
                                    |local_id| chunk.const2_pos.push((off as u32, local_id)),
                                    |m_idx| chunk.mdata_pos.push(m_idx),
                                )?;
                            }
                            Ok(chunk)
                        }));
                    }
                    let mut results = Vec::with_capacity(handles.len());
                    for h in handles {
                        results.push(h.join().unwrap_or_else(|_| {
                            Err(V2Error::declined("ProgramView worker panicked"))
                        })?);
                    }
                    Ok(results)
                })?;

                let mut list_remaps: Vec<Vec<List>> = Vec::with_capacity(chunks.len());
                let mut all_mdata: Vec<u32> = Vec::new();
                for chunk in &chunks {
                    let mut remap = Vec::with_capacity(chunk.lists.spans.len());
                    remap.push(0);
                    for lid in 1..chunk.lists.spans.len() {
                        remap.push(owned.lists.intern(chunk.lists.get(lid as List)));
                    }
                    list_remaps.push(remap);
                    all_mdata.extend_from_slice(&chunk.mdata_pos);
                }

                if !all_mdata.is_empty() {
                    owned.has_any_mdata = true;
                    owned.mdata_bits.resize(n.div_ceil(64), 0);
                    owned.mdata_target.reserve(all_mdata.len());
                    for &idx in &all_mdata {
                        let inner = strip_mdata_slices(&raw_exprs, &[], idx)?;
                        if (inner as usize) >= n {
                            return Err(V2Error::invalid(
                                "INVALID_EXPR",
                                format!("MData target ExprId({inner}) exceeds synced prefix {n}"),
                            ));
                        }
                        owned.mdata_bits[(idx as usize) >> 6] |= 1u64 << (idx & 63);
                        owned.mdata_target.insert(idx, inner);
                    }
                }
                let has_mdata = owned.has_any_mdata;
                let is_mdata_ref = &owned.mdata_bits;
                let mdata_target_ref = &owned.mdata_target;

                std::thread::scope(|scope| {
                    for ((out_slice, chunk), remap) in raw_exprs
                        .chunks_mut(chunk_len)
                        .zip(chunks.iter())
                        .zip(list_remaps.iter())
                    {
                        if !has_mdata && chunk.const2_pos.is_empty() {
                            continue;
                        }
                        scope.spawn(move || {
                            for &(off, local_id) in &chunk.const2_pos {
                                let cur = SrcExpr::from_raw(out_slice[off as usize]);
                                let gid = if (local_id & SINGLETON_BIT) != 0 {
                                    local_id
                                } else {
                                    remap[local_id as usize]
                                };
                                out_slice[off as usize] =
                                    SrcExpr::new(TAG_CONST, cur.a(), gid).raw();
                            }
                            if has_mdata {
                                let resolve = |id: u32| -> u32 {
                                    if (is_mdata_ref[(id as usize) >> 6] & (1u64 << (id & 63))) != 0
                                    {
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
                    for (ty, val) in &mut owned.lets {
                        if (*ty as usize) < n
                            && (owned.mdata_bits[(*ty as usize) >> 6] & (1u64 << (*ty & 63))) != 0
                        {
                            *ty = owned.mdata_target[ty];
                        }
                        if (*val as usize) < n
                            && (owned.mdata_bits[(*val as usize) >> 6] & (1u64 << (*val & 63))) != 0
                        {
                            *val = owned.mdata_target[val];
                        }
                    }
                    for idx in all_mdata {
                        let inner = owned.mdata_target[&idx];
                        raw_exprs[idx as usize] = raw_exprs[inner as usize];
                    }
                }
            }
        } else {
            let mut lvl_buf = Vec::with_capacity(8);
            let mut all_mdata: Vec<u32> = Vec::new();
            let lets_ref = &owned.lets;
            let projs_ref = &owned.projs;
            let const_spans_ref = &arena.expr_wide.const_spans;
            let cold_levels_ref = &arena.cold_levels;
            for (idx, slot) in raw_exprs.iter_mut().enumerate() {
                let p = PackedExpr::from_raw(*slot);
                let mut rewrite_list: Option<List> = None;
                validate_packed_expr_in_place(
                    p,
                    idx,
                    n_u32,
                    num_names,
                    num_levels,
                    reserved_singletons,
                    lets_ref,
                    projs_ref,
                    nat64s_len,
                    const_spans_ref,
                    cold_levels_ref,
                    cold_bignats_len,
                    cold_strings_len,
                    cold_bytes_len,
                    &mut lvl_buf,
                    &mut owned.lists,
                    |gid| rewrite_list = Some(gid),
                    |m_idx| all_mdata.push(m_idx),
                )?;
                if let Some(gid) = rewrite_list {
                    *slot = SrcExpr::new(TAG_CONST, p.a(), gid).raw();
                }
            }
            if !all_mdata.is_empty() {
                owned.has_any_mdata = true;
                owned.mdata_bits.resize(n.div_ceil(64), 0);
                owned.mdata_target.reserve(all_mdata.len());
                for &idx in &all_mdata {
                    let inner = strip_mdata_slices(&raw_exprs, &[], idx)?;
                    if (inner as usize) >= n {
                        return Err(V2Error::invalid(
                            "INVALID_EXPR",
                            format!("MData target ExprId({inner}) exceeds synced prefix {n}"),
                        ));
                    }
                    owned.mdata_bits[(idx as usize) >> 6] |= 1u64 << (idx & 63);
                    owned.mdata_target.insert(idx, inner);
                }
                let bits = &owned.mdata_bits;
                let targets = &owned.mdata_target;
                let resolve = |id: u32| -> u32 {
                    if (bits[(id as usize) >> 6] & (1u64 << (id & 63))) != 0 {
                        targets[&id]
                    } else {
                        id
                    }
                };
                for slot in &mut raw_exprs {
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
                for (ty, val) in &mut owned.lets {
                    if (*ty as usize) < n {
                        *ty = resolve(*ty);
                    }
                    if (*val as usize) < n {
                        *val = resolve(*val);
                    }
                }
                for idx in all_mdata {
                    let inner = owned.mdata_target[&idx];
                    raw_exprs[idx as usize] = raw_exprs[inner as usize];
                }
            }
        }

        owned.nodes = raw_exprs
            .into_iter()
            .map(|r| SrcNode::from_expr(SrcExpr::from_raw(r), 0))
            .collect();
        owned.synced_exprs = n;
        owned.sync_uses_from(0, &arena.levels);
        // Drop level-span tables immediately before syncing declarations.
        arena.expr_wide.const_spans = Vec::new();
        arena.cold_levels = Vec::new();

        let _ = owned.sync_decls(arena, 0, policy)?;
        if owned.first_decline.is_none() && !arena.extra_theorems.is_empty() {
            owned.validate_extra_theorems_on_owned(arena)?;
            owned.extra_theorems.reserve(arena.extra_theorems.len());
            for td in &arena.extra_theorems {
                let entry = owned.translate_theorem_decl(arena, td)?;
                owned.extra_theorems.push(entry);
            }
            check_reexport_cycles_on_src(
                arena,
                &owned.nodes,
                &owned.lets,
                &owned.projs,
                &arena.extra_theorems,
            )
            .map_err(V2Error::from_outcome)?;
        }
        owned.freeze();
        arena.release_expr_hot_and_tables();
        Ok(owned)
    }

    fn expr_alpha_equiv_src(&self, arena: &GlobalArena, lhs: ExprId, rhs: ExprId) -> bool {
        let n = self.nodes.len();
        if (lhs.0 as usize) >= n || (rhs.0 as usize) >= n {
            return false;
        }
        if lhs == rhs {
            return true;
        }
        let mut stack: Vec<(u32, u32)> = vec![(lhs.0, rhs.0)];
        let mut seen: FxHashSet<(u32, u32)> = FxHashSet::default();
        while let Some((a, b)) = stack.pop() {
            if a == b || !seen.insert((a, b)) {
                continue;
            }
            let (Some(&ea), Some(&eb)) = (self.nodes.get(a as usize), self.nodes.get(b as usize))
            else {
                return false;
            };
            if ea.tag() != eb.tag() {
                return false;
            }
            match ea.tag() {
                TAG_BVAR | TAG_SORT | TAG_FVAR => {
                    if ea.b() != eb.b() {
                        return false;
                    }
                }
                TAG_CONST => {
                    if ea.a() != eb.a() || self.lists.get(ea.b()) != self.lists.get(eb.b()) {
                        return false;
                    }
                }
                TAG_APP | TAG_LAM | TAG_PI => {
                    stack.push((ea.b(), eb.b()));
                    stack.push((ea.a(), eb.a()));
                }
                TAG_LET => {
                    if arena.expr_wide.let_is_non_dep(ea.a())
                        != arena.expr_wide.let_is_non_dep(eb.a())
                    {
                        return false;
                    }
                    let (Some(&(ta, va)), Some(&(tb, vb))) = (
                        self.lets.get(ea.a() as usize),
                        self.lets.get(eb.a() as usize),
                    ) else {
                        return false;
                    };
                    stack.push((ea.b(), eb.b()));
                    stack.push((va, vb));
                    stack.push((ta, tb));
                }
                TAG_NAT => match (ea.a(), eb.a()) {
                    (NAT_INLINE_U32, NAT_INLINE_U32) => {
                        if ea.b() != eb.b() {
                            return false;
                        }
                    }
                    (NAT_TABLE_U64, NAT_TABLE_U64) => {
                        let (Some(&va), Some(&vb)) = (
                            self.nat64s.get(ea.b() as usize),
                            self.nat64s.get(eb.b() as usize),
                        ) else {
                            return false;
                        };
                        if va != vb {
                            return false;
                        }
                    }
                    (NAT_INLINE_U32, NAT_TABLE_U64) => {
                        if self.nat64s.get(eb.b() as usize).copied() != Some(u64::from(ea.b())) {
                            return false;
                        }
                    }
                    (NAT_TABLE_U64, NAT_INLINE_U32) => {
                        if self.nat64s.get(ea.b() as usize).copied() != Some(u64::from(eb.b())) {
                            return false;
                        }
                    }
                    (NAT_COLD_BIG, NAT_COLD_BIG) => {
                        let (Some(la), Some(lb)) = (
                            arena.cold_bignats.get(ea.b() as usize),
                            arena.cold_bignats.get(eb.b() as usize),
                        ) else {
                            return false;
                        };
                        if la != lb {
                            return false;
                        }
                    }
                    _ => return false,
                },
                TAG_STR => {
                    let (Some(sa), Some(sb)) = (
                        arena.cold_strings.get(ea.b() as usize),
                        arena.cold_strings.get(eb.b() as usize),
                    ) else {
                        return false;
                    };
                    if sa != sb {
                        return false;
                    }
                }
                TAG_BYTES => {
                    let (Some(ba), Some(bb)) = (
                        arena.cold_bytes.get(ea.b() as usize),
                        arena.cold_bytes.get(eb.b() as usize),
                    ) else {
                        return false;
                    };
                    if ba != bb {
                        return false;
                    }
                }
                TAG_PROJ => {
                    let (Some(&pa), Some(&pb)) = (
                        self.projs.get(ea.a() as usize),
                        self.projs.get(eb.a() as usize),
                    ) else {
                        return false;
                    };
                    if pa != pb {
                        return false;
                    }
                    stack.push((ea.b(), eb.b()));
                }
                _ => return false,
            }
        }
        true
    }

    fn validate_extra_theorems_on_owned(&self, arena: &GlobalArena) -> R<()> {
        let slot_bound = arena.decls.len();
        for extra in &arena.extra_theorems {
            let Decl::Theorem {
                name,
                level_params,
                ty,
                ..
            } = extra
            else {
                let nm = format_name(arena, extra.name());
                return Err(V2Error::invalid(
                    "INVALID_EXTRA_THEOREM",
                    format!("re-exported declaration {nm} must be a Theorem"),
                )
                .at(&nm));
            };
            let Some(did) = arena.get_decl_id(*name) else {
                let nm = format_name(arena, *name);
                return Err(V2Error::invalid(
                    "INVALID_EXTRA_THEOREM",
                    format!("re-exported theorem {nm} has no verified declaration slot"),
                )
                .at(&nm));
            };
            let idx = did.0 as usize;
            if idx >= slot_bound {
                let nm = format_name(arena, *name);
                return Err(V2Error::invalid(
                    "INVALID_EXTRA_THEOREM",
                    format!(
                        "re-exported theorem {nm} slot {idx} is outside verified range (< {slot_bound})"
                    ),
                )
                .at(&nm));
            }
            if decl_unit_span(arena, idx).2 {
                let nm = format_name(arena, *name);
                return Err(V2Error::invalid(
                    "INVALID_EXTRA_THEOREM",
                    format!(
                        "re-exported theorem {nm} target slot {idx} cannot be inside an inductive block"
                    ),
                )
                .at(&nm));
            }
            let (main_name, main_lps, main_ty) = match &arena.decls[idx] {
                Decl::Theorem {
                    name: main_name,
                    level_params: main_lps,
                    ty: main_ty,
                    ..
                } => (*main_name, main_lps.as_ref(), *main_ty),
                Decl::Axiom {
                    name: main_name,
                    level_params: main_lps,
                    ty: main_ty,
                    is_unsafe: false,
                } => (*main_name, main_lps.as_ref(), *main_ty),
                Decl::Axiom { .. }
                | Decl::Definition { .. }
                | Decl::Opaque { .. }
                | Decl::Quot { .. }
                | Decl::Inductive(_)
                | Decl::Constructor(_)
                | Decl::Recursor(_) => {
                    let nm = format_name(arena, *name);
                    return Err(V2Error::invalid(
                        "INVALID_EXTRA_THEOREM",
                        format!(
                            "re-exported theorem {nm} target slot {idx} must be a Theorem or safe Axiom"
                        ),
                    )
                    .at(&nm));
                }
            };
            if main_name != *name
                || level_params.as_ref() != main_lps
                || !self.expr_alpha_equiv_src(arena, *ty, main_ty)
            {
                let nm = format_name(arena, *name);
                return Err(V2Error::invalid(
                    "INVALID_EXTRA_THEOREM",
                    format!("re-exported theorem {nm} signature does not match target slot {idx}"),
                )
                .at(&nm));
            }
        }
        Ok(())
    }

    fn check_decl_root_expr(
        &self,
        arena: &GlobalArena,
        decl_name: NameId,
        level_params: &[NameId],
        expr: ExprId,
    ) -> R<E> {
        let idx = expr.0 as usize;
        if idx >= self.nodes.len() {
            return Err(V2Error::invalid(
                "INVALID_EXPR",
                format!(
                    "ExprId({}) out of bounds in {}",
                    expr.0,
                    format_name(arena, decl_name)
                ),
            ));
        }
        let (loose, has_fvar, has_lp) = if !arena.expr_wide.overflow.is_empty() {
            (
                arena.loose_bvar_range(expr),
                arena.expr_has_fvar(expr),
                arena.expr_has_level_param(expr),
            )
        } else {
            let u = arena
                .expr_uses
                .get(idx)
                .copied()
                .unwrap_or(expr_uses::UNKNOWN);
            let loose = if (u & expr_uses::HIGH) == 0 {
                expr_uses::exact_loose_range(u)
            } else {
                arena.expr_wide.find_high_loose(expr.0).unwrap_or(u16::MAX)
            };
            (
                loose,
                arena.expr_wide.has_fvar(expr.0),
                (u & expr_uses::OPEN_LEVELS) != 0,
            )
        };
        if loose != 0
            && (loose != u16::MAX
                || if !arena.expr_packed.is_empty() {
                    expr_has_loose_bvar_exact(arena, expr)
                } else {
                    expr_has_loose_bvar_exact_src(
                        &self.nodes,
                        &self.lets,
                        &arena.expr_uses,
                        &arena.expr_wide,
                        expr,
                    )
                })
        {
            return Err(V2Error::invalid(
                "LOOSE_BVAR",
                format!(
                    "expression in {} contains loose BVar (range={})",
                    format_name(arena, decl_name),
                    loose
                ),
            ));
        }
        if has_fvar {
            return Err(V2Error::invalid(
                "LOOSE_FVAR",
                format!(
                    "expression in {} contains free variable (FVar)",
                    format_name(arena, decl_name)
                ),
            ));
        }
        if level_params.is_empty() && has_lp {
            return Err(V2Error::invalid(
                "UNDECLARED_LEVEL_PARAM",
                format!(
                    "expression in {} references undeclared universe parameter",
                    format_name(arena, decl_name)
                ),
            ));
        }
        if self.has_any_mdata
            && (self.mdata_bits.get(idx >> 6).copied().unwrap_or(0) & (1u64 << (idx & 63))) != 0
        {
            return Ok(self.mdata_target[&expr.0]);
        }
        Ok(expr.0)
    }

    fn is_compiler_partial_src(&self, arena: &GlobalArena, decl: &Decl) -> bool {
        matches!(
            decl,
            Decl::Definition {
                name,
                val,
                safety: DefinitionSafety::Partial,
                ..
            } if arena.names.is_last_seg_str(*name, "_unsafe_rec")
                || expr_mentions_const_src(&self.nodes, &self.lets, *val, *name)
        )
    }

    fn from_arena_with_freeze(
        arena: &GlobalArena,
        policy: CheckPolicy,
        workers: usize,
        freeze: bool,
    ) -> R<Self> {
        let mut owned = Self::new();
        owned.v320 = arena.format_version.as_deref() == Some("3.2.0");
        owned.lists = Lists::with_singletons(arena.levels.len());
        owned.decls.reserve(arena.decls.len());
        owned.groups.reserve(arena.decls.len());
        owned.inds.reserve(arena.inductive_blocks.len());
        owned.recs.reserve(arena.inductive_blocks.len());
        owned.ctors.reserve(arena.inductive_blocks.len() * 2);

        #[cfg(feature = "native-io")]
        {
            if workers > 1 && arena.expr_packed.len() >= 65_536 {
                owned.sync_exprs_up_to_parallel(arena, arena.expr_packed.len(), workers)?;
            } else {
                owned.nodes.reserve(arena.expr_packed.len());
                owned.sync_exprs(arena)?;
            }
        }
        #[cfg(not(feature = "native-io"))]
        {
            let _ = workers;
            owned.nodes.reserve(arena.expr_packed.len());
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
        let n = arena.expr_packed.len();
        if n > self.nodes.capacity() {
            self.nodes
                .reserve_exact((n - self.nodes.len()).saturating_add(262_144));
        }
        self.sync_exprs_up_to_parallel(arena, n, workers)
    }

    pub(crate) fn sync_exprs_parallel(&mut self, arena: &GlobalArena, workers: usize) -> R<()> {
        self.sync_exprs_up_to_parallel(arena, arena.expr_packed.len(), workers)
    }

    #[cfg(all(test, feature = "native-io"))]
    fn translate_exprs_parallel(&mut self, arena: &GlobalArena, workers: usize) -> R<()> {
        self.translate_exprs_range_parallel(arena, arena.expr_packed.len(), workers)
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
        let total = arena.expr_packed.len();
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
        self.lists.ensure_singletons(arena.levels.len());
        let reserved_singletons = self.lists.singletons.len();

        // When starting from empty (`start == 0`), allocate via OS demand-zero CoW
        // (`vec![SrcNode::default(); n]`) so page faults happen in parallel across workers instead
        // of single-core memset.
        if start == 0 && self.nodes.is_empty() {
            self.nodes = vec![SrcNode::default(); n];
        } else {
            self.nodes.resize(n, SrcNode::default());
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

        struct ParChunkSink {
            out: ChunkOut,
            lvl_buf: Vec<u32>,
            n_u32: u32,
            reserved_singletons: usize,
            off: u32,
        }

        impl ExprLowerSink for ParChunkSink {
            #[inline]
            fn intern_single_level(&mut self, lid: u32) -> R<List> {
                if (lid as usize) < self.reserved_singletons {
                    return Ok(SINGLETON_BIT | lid);
                }
                let local_id = self.out.lists.intern(&[lid]);
                self.out.const2_pos.push((self.off, local_id));
                Ok(0)
            }

            #[inline]
            fn intern_const_levels(
                &mut self,
                cold_levels: &[LevelId],
                num_levels: usize,
                start: usize,
                count: usize,
                idx: usize,
            ) -> R<List> {
                if count == 1 {
                    let Some(&lid) = cold_levels.get(start) else {
                        return Err(V2Error::invalid(
                            "INVALID_LEVEL_SLICE",
                            format!("Const level slice out of bounds in expr {idx}"),
                        ));
                    };
                    if (lid.0 as usize) >= num_levels {
                        return Err(V2Error::invalid(
                            "INVALID_LEVEL",
                            format!("LevelId({}) out of bounds in Const expr {idx}", lid.0),
                        ));
                    }
                    if (lid.0 as usize) < self.reserved_singletons {
                        return Ok(SINGLETON_BIT | lid.0);
                    }
                    let local_id = self.out.lists.intern(&[lid.0]);
                    self.out.const2_pos.push((self.off, local_id));
                    return Ok(0);
                }
                validate_const_level_slice(
                    cold_levels,
                    num_levels,
                    start,
                    count,
                    idx,
                    &mut self.lvl_buf,
                )?;
                let local_id = self.out.lists.intern(&self.lvl_buf);
                self.out.const2_pos.push((self.off, local_id));
                Ok(0)
            }

            #[inline(always)]
            fn map_child(&self, child: u32, idx: usize, kind: &'static str) -> R<E> {
                if child >= self.n_u32 {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("{kind} child out of bounds in expr {idx}"),
                    ));
                }
                Ok(child)
            }

            #[inline]
            fn push_let(&mut self, ty: E, val: E, _idx: usize) -> R<u32> {
                let local_idx = self.out.lets.len() as u32;
                self.out.lets.push((ty, val));
                self.out.let_pos.push(self.off);
                Ok(local_idx)
            }

            #[inline]
            fn push_proj(&mut self, sname: u32, fidx: u32, _idx: usize) -> R<u32> {
                let local_idx = self.out.projs.len() as u32;
                self.out.projs.push((sname, fidx));
                self.out.proj_pos.push(self.off);
                Ok(local_idx)
            }

            #[inline]
            fn push_nat64(&mut self, v: u64, _idx: usize) -> R<u32> {
                let local_idx = self.out.nat64s.len() as u32;
                self.out.nat64s.push(v);
                self.out.nat64_pos.push(self.off);
                Ok(local_idx)
            }

            #[inline]
            fn push_mdata(&mut self, idx: usize) -> R<SrcExpr> {
                self.out.mdata_pos.push(idx as u32);
                Ok(SrcExpr::new(TAG_INVALID, 0, 0))
            }
        }

        let chunks_res: R<Vec<ChunkOut>> =
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(eff);
                for (chunk_i, (packed_slice, out_slice)) in arena.expr_packed[start..n]
                    .chunks(chunk_len)
                    .zip(self.nodes[start..n].chunks_mut(chunk_len))
                    .enumerate()
                {
                    let base_idx = start + chunk_i * chunk_len;
                    handles.push(scope.spawn(move || -> R<ChunkOut> {
                        let mut sink = ParChunkSink {
                            out: ChunkOut {
                                lets: Vec::new(),
                                let_pos: Vec::new(),
                                projs: Vec::new(),
                                proj_pos: Vec::new(),
                                nat64s: Vec::new(),
                                nat64_pos: Vec::new(),
                                lists: Lists::new(),
                                const2_pos: Vec::new(),
                                mdata_pos: Vec::new(),
                            },
                            lvl_buf: Vec::with_capacity(8),
                            n_u32,
                            reserved_singletons,
                            off: 0,
                        };
                        for (off, (&raw, dst)) in
                            packed_slice.iter().zip(out_slice.iter_mut()).enumerate()
                        {
                            sink.off = off as u32;
                            *dst = SrcNode::from_expr(
                                lower_packed_expr(
                                    arena,
                                    PackedExpr::from_raw(raw),
                                    base_idx + off,
                                    &mut sink,
                                )?,
                                0,
                            );
                        }
                        Ok(sink.out)
                    }));
                }
                let mut results = Vec::with_capacity(handles.len());
                for h in handles {
                    results.push(h.join().unwrap_or_else(|_| {
                        Err(V2Error::declined("ProgramView worker panicked"))
                    })?);
                }
                Ok(results)
            });
        let chunks = match chunks_res {
            Ok(c) => c,
            Err(e) => {
                self.nodes.truncate(start);
                return Err(e);
            }
        };

        // Merge tiny per-chunk auxiliary tables and compute prefix offsets + list remaps.
        let let_start = self.lets.len();
        let total_lets: usize = chunks.iter().map(|c| c.lets.len()).sum();
        let total_projs: usize = chunks.iter().map(|c| c.projs.len()).sum();
        let total_nat64s: usize = chunks.iter().map(|c| c.nat64s.len()).sum();
        if let_start.saturating_add(total_lets) >= MAX_28BIT {
            self.nodes.truncate(start);
            return Err(V2Error::declined("Let node count exceeds 28-bit limit"));
        }
        if self.projs.len().saturating_add(total_projs) >= MAX_28BIT {
            self.nodes.truncate(start);
            return Err(V2Error::declined("Proj node count exceeds 28-bit limit"));
        }
        if self.nat64s.len().saturating_add(total_nat64s) > u32::MAX as usize {
            self.nodes.truncate(start);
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
                        self.nodes.truncate(start);
                        return Err(e);
                    }
                };
                if (inner as usize) >= n {
                    self.nodes.truncate(start);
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
            for ((out_slice, chunk), patch) in self.nodes[start..n]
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
                            let cur = out_slice[off as usize];
                            out_slice[off as usize] =
                                SrcNode::new(TAG_LET, cur.a() + patch.let_base, cur.b(), 0);
                        }
                    }
                    if need_proj {
                        for &off in &chunk.proj_pos {
                            let cur = out_slice[off as usize];
                            out_slice[off as usize] =
                                SrcNode::new(TAG_PROJ, cur.a() + patch.proj_base, cur.b(), 0);
                        }
                    }
                    if need_nat64 {
                        for &off in &chunk.nat64_pos {
                            let cur = out_slice[off as usize];
                            out_slice[off as usize] =
                                SrcNode::new(TAG_NAT, NAT_TABLE_U64, cur.b() + patch.nat64_base, 0);
                        }
                    }
                    for &(off, local_id) in &chunk.const2_pos {
                        let cur = out_slice[off as usize];
                        let gid = patch.list_remap[local_id as usize];
                        out_slice[off as usize] = SrcNode::new(TAG_CONST, cur.a(), gid, 0);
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
                            let cur = *slot;
                            match cur.tag() {
                                TAG_APP | TAG_LAM | TAG_PI => {
                                    let a = resolve(cur.a());
                                    let b = resolve(cur.b());
                                    if a != cur.a() || b != cur.b() {
                                        *slot = SrcNode::new(cur.tag(), a, b, 0);
                                    }
                                }
                                TAG_LET | TAG_PROJ => {
                                    let b = resolve(cur.b());
                                    if b != cur.b() {
                                        *slot = SrcNode::new(cur.tag(), cur.a(), b, 0);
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
                self.nodes[idx as usize] = self.nodes[inner as usize];
            }
        }

        self.synced_exprs = n;
        self.sync_uses_from(start, &arena.levels);
        Ok(())
    }

    pub(crate) fn sync_uses_from(&mut self, start: usize, levels: &[LevelNode]) {
        sync_uses_range(
            &mut self.nodes,
            &self.lets,
            levels,
            &self.lists,
            start,
            &mut self.uses_hi,
        );
    }

    pub(crate) fn sync_exprs(&mut self, arena: &GlobalArena) -> R<()> {
        self.sync_exprs_up_to(arena, arena.expr_packed.len())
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
        let total = arena.expr_packed.len();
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
        self.nodes.reserve(new_len);

        struct SeqSyncSink<'a> {
            lists: &'a mut Lists,
            lets: &'a mut Vec<(E, E)>,
            projs: &'a mut Vec<(Name, u32)>,
            nat64s: &'a mut Vec<u64>,
            lvl_buf: Vec<u32>,
            mdata_indices: Vec<usize>,
            n_u32: u32,
        }

        impl ExprLowerSink for SeqSyncSink<'_> {
            #[inline]
            fn intern_single_level(&mut self, lid: u32) -> R<List> {
                Ok(self.lists.intern(&[lid]))
            }

            #[inline]
            fn intern_const_levels(
                &mut self,
                cold_levels: &[LevelId],
                num_levels: usize,
                start: usize,
                count: usize,
                idx: usize,
            ) -> R<List> {
                validate_const_level_slice(
                    cold_levels,
                    num_levels,
                    start,
                    count,
                    idx,
                    &mut self.lvl_buf,
                )?;
                Ok(self.lists.intern(&self.lvl_buf))
            }

            #[inline(always)]
            fn map_child(&self, child: u32, idx: usize, kind: &'static str) -> R<E> {
                if child >= self.n_u32 {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("{kind} child out of bounds in expr {idx}"),
                    ));
                }
                Ok(child)
            }

            #[inline]
            fn push_let(&mut self, ty: E, val: E, _idx: usize) -> R<u32> {
                let let_idx = self.lets.len();
                if let_idx >= MAX_28BIT {
                    return Err(V2Error::declined("Let node count exceeds 28-bit limit"));
                }
                self.lets.push((ty, val));
                Ok(let_idx as u32)
            }

            #[inline]
            fn push_proj(&mut self, sname: u32, fidx: u32, _idx: usize) -> R<u32> {
                let proj_idx = self.projs.len();
                if proj_idx >= MAX_28BIT {
                    return Err(V2Error::declined("Proj node count exceeds 28-bit limit"));
                }
                self.projs.push((sname, fidx));
                Ok(proj_idx as u32)
            }

            #[inline]
            fn push_nat64(&mut self, v: u64, _idx: usize) -> R<u32> {
                let idx64 = u32::try_from(self.nat64s.len())
                    .map_err(|_| V2Error::declined("nat64 literal table overflow"))?;
                self.nat64s.push(v);
                Ok(idx64)
            }

            #[inline]
            fn push_mdata(&mut self, idx: usize) -> R<SrcExpr> {
                self.mdata_indices.push(idx);
                Ok(SrcExpr::new(TAG_INVALID, 0, 0))
            }
        }

        let mdata_indices = {
            let mut sink = SeqSyncSink {
                lists: &mut self.lists,
                lets: &mut self.lets,
                projs: &mut self.projs,
                nat64s: &mut self.nat64s,
                lvl_buf: Vec::with_capacity(8),
                mdata_indices: Vec::new(),
                n_u32,
            };
            for (offset, &raw) in arena.expr_packed[start..n].iter().enumerate() {
                let src =
                    lower_packed_expr(arena, PackedExpr::from_raw(raw), start + offset, &mut sink)?;
                self.nodes.push(SrcNode::from_expr(src, 0));
            }
            sink.mdata_indices
        };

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
            for slot in &mut self.nodes[start..n] {
                let cur = *slot;
                match cur.tag() {
                    TAG_APP | TAG_LAM | TAG_PI => {
                        let a = resolve(cur.a());
                        let b = resolve(cur.b());
                        if a != cur.a() || b != cur.b() {
                            *slot = SrcNode::new(cur.tag(), a, b, 0);
                        }
                    }
                    TAG_LET | TAG_PROJ => {
                        let b = resolve(cur.b());
                        if b != cur.b() {
                            *slot = SrcNode::new(cur.tag(), cur.a(), b, 0);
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
                self.nodes[idx] = self.nodes[inner as usize];
            }
        }

        self.synced_exprs = n;
        self.sync_uses_from(start, &arena.levels);
        Ok(())
    }

    #[inline]
    pub(crate) fn push_single_decl(&mut self, name: NameId, params: List, ty: E, kind: DeclKind) {
        let new_id = self.decls.len() as u32;
        let group_id = self.groups.len() as u32;
        self.decls.push(DeclEntry {
            name: name.0,
            params,
            ty,
            kind,
            group: group_id,
        });
        self.groups.push(Group {
            first: new_id,
            end: new_id + 1,
        });
    }

    #[inline]
    pub(crate) fn build_def_kind(
        &self,
        val: E,
        hints: ReducibilityHints,
        safety: DefinitionSafety,
    ) -> DeclKind {
        if safety == DefinitionSafety::Partial {
            DeclKind::Opaque(val)
        } else {
            let height = match hints {
                ReducibilityHints::Opaque => 0,
                ReducibilityHints::Abbrev => u32::MAX,
                ReducibilityHints::Regular(h) => h,
            };
            let fast = classify_def_fast(&self.nodes, val);
            DeclKind::Def {
                rhs: val,
                height,
                fast,
            }
        }
    }

    pub(crate) fn build_ind_entry(
        &mut self,
        levels: &[LevelNode],
        info: &InductiveInfo,
        ty: E,
        params: List,
        group: u32,
        v320_flags: u8,
    ) -> DeclEntry {
        let ind_id = self.inds.len() as u32;
        let (returns_prop, returns_type) = info
            .num_params
            .checked_add(info.num_indices)
            .map_or((false, false), |n| {
                classify_ind_sort(&self.nodes, levels, ty, n)
            });
        self.inds.push(IndEntry {
            params: info.num_params,
            indices: info.num_indices,
            nested: info.num_nested,
            rec: info.is_rec,
            reflexive: info.is_reflexive,
            v320_flags,
            returns_prop,
            returns_type,
            not_proof_fields: 0,
            ctors: info.ctors.iter().map(|c| c.0).collect(),
            all: info.all.iter().map(|a| a.0).collect(),
        });
        DeclEntry {
            name: info.name.0,
            params,
            ty,
            kind: DeclKind::Ind(ind_id),
            group,
        }
    }

    pub(crate) fn build_ctor_entry(
        &mut self,
        info: &ConstructorInfo,
        ty: E,
        params: List,
        group: u32,
    ) -> DeclEntry {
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
            group,
        }
    }

    pub(crate) fn build_rec_entry(
        &mut self,
        levels: &[LevelNode],
        info: &RecursorInfo,
        ty: E,
        params: List,
        rule_rhss: &[E],
        group: u32,
    ) -> DeclEntry {
        let n_prefix = info
            .num_params
            .saturating_add(info.num_motives)
            .saturating_add(info.num_minors);
        let mut rules = Vec::with_capacity(info.rules.len());
        for (rule, &rhs) in info.rules.iter().zip(rule_rhss.iter()) {
            let (simple_minor, rec_field) = detect_rec_rule_shape(
                &self.nodes,
                &self.lists,
                levels,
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
        let major = u64::from(info.num_params)
            + u64::from(info.num_motives)
            + u64::from(info.num_minors)
            + u64::from(info.num_indices);
        self.recs.push(RecEntry {
            name: info.name.0,
            params: info.num_params,
            indices: info.num_indices,
            motives: info.num_motives,
            minors: info.num_minors,
            major,
            k: info.k,
            rules: rules.into_boxed_slice(),
            all: info.all.iter().map(|a| a.0).collect(),
        });
        DeclEntry {
            name: info.name.0,
            params,
            ty,
            kind: DeclKind::Rec(rec_id),
            group,
        }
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
        if arena.format_version.as_deref() == Some("3.2.0") {
            self.v320 = true;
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
                                let ty = self.check_decl_root_expr(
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
                                self.build_ind_entry(
                                    &arena.levels,
                                    info,
                                    ty,
                                    params,
                                    group_id,
                                    arena.ind_v320_flags(info.name),
                                )
                            }
                            Decl::Constructor(info) => {
                                check_dup_level_params(arena, info.name, &info.level_params)?;
                                let ty = self.check_decl_root_expr(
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
                                self.build_ctor_entry(info, ty, params, group_id)
                            }
                            Decl::Recursor(info) => {
                                check_dup_level_params(arena, info.name, &info.level_params)?;
                                let ty = self.check_decl_root_expr(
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
                                let mut rule_rhss = Vec::with_capacity(info.rules.len());
                                for rule in info.rules.iter() {
                                    rule_rhss.push(self.check_decl_root_expr(
                                        arena,
                                        info.name,
                                        &info.level_params,
                                        rule.rhs,
                                    )?);
                                }
                                self.build_rec_entry(
                                    &arena.levels,
                                    info,
                                    ty,
                                    params,
                                    &rule_rhss,
                                    group_id,
                                )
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
                    let ty_src = self.check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    self.push_single_decl(*name, params, ty_src, DeclKind::Axiom);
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
                            if self.is_compiler_partial_src(arena, d) {
                                let pidx = self.compiler_partials.len() as u32;
                                if pidx >= (SKIPPED_PARTIAL & !PARTIAL_BIT) {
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
                                let ty_src =
                                    self.check_decl_root_expr(arena, *name, level_params, *ty)?;
                                let val_src =
                                    self.check_decl_root_expr(arena, *name, level_params, *val)?;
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
                    let ty_src = self.check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let val_src = self.check_decl_root_expr(arena, *name, level_params, *val)?;
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    let kind = self.build_def_kind(val_src, *hints, *safety);
                    self.push_single_decl(*name, params, ty_src, kind);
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
                    let ty_src = self.check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let kind = if ephemeral_theorem_slots.is_some_and(|set| set.contains(&decl_idx))
                    {
                        DeclKind::Axiom
                    } else {
                        let val_src =
                            self.check_decl_root_expr(arena, *name, level_params, *val)?;
                        DeclKind::Thm(val_src)
                    };
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    self.push_single_decl(*name, params, ty_src, kind);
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
                    let ty_src = self.check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let val_src = self.check_decl_root_expr(arena, *name, level_params, *val)?;
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    self.push_single_decl(*name, params, ty_src, DeclKind::Opaque(val_src));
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
                    let ty_src = self.check_decl_root_expr(arena, *name, level_params, *ty)?;
                    let params = intern_name_list(&mut self.lists, &mut lvl_buf, level_params);
                    self.push_single_decl(*name, params, ty_src, DeclKind::Quot(*kind));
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

        self.sync_name_flags_delta(decls_start, partials_start, &arena.levels);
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
        let ty_src = self
            .check_decl_root_expr(arena, *name, level_params, *ty)
            .map_err(|e| e.at(&format_name(arena, *name)))?;
        let val_src = self
            .check_decl_root_expr(arena, *name, level_params, *val)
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
            exprs_len: self.nodes.len(),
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

        self.nodes.truncate(ckpt.exprs_len);
        shrink_tail(&mut self.nodes, 262_144, 65_536);
        self.uses_hi.truncate(ckpt.exprs_len);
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
                    self.name_flags[ni] = self.flag_for_encoded(v2_idx as u32);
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
        self.decl_sort_arity.truncate(ckpt.decls_len);
        if self.decl_sort_arity.capacity()
            > self
                .decl_sort_arity
                .len()
                .saturating_mul(2)
                .saturating_add(16_384)
        {
            self.decl_sort_arity
                .shrink_to(self.decl_sort_arity.len() + 4_096);
        }
        self.decl_prop_dom.truncate(ckpt.decls_len);
        if self.decl_prop_dom.capacity()
            > self
                .decl_prop_dom
                .len()
                .saturating_mul(2)
                .saturating_add(16_384)
        {
            self.decl_prop_dom
                .shrink_to(self.decl_prop_dom.len() + 4_096);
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
    fn flag_for_encoded(&self, encoded: u32) -> u16 {
        if encoded == u32::MAX || encoded == SKIPPED_UNSAFE || encoded == SKIPPED_PARTIAL {
            return 0;
        }
        if (encoded & PARTIAL_BIT) != 0 {
            let d = self.compiler_partials[(encoded & !PARTIAL_BIT) as usize];
            decl_kind_flag(
                d.kind,
                d.ty,
                &self.nodes,
                &self.decls,
                &self.by_name,
                &self.inds,
                &self.ctors,
                &self.recs,
                self.v320,
            )
        } else {
            let idx = encoded as usize;
            let d = self.decls[idx];
            let prop_bit = if self.decl_prop_dom.get(idx).copied().unwrap_or(0) != 0 {
                NAME_FLAG_HAS_PROP_DOM
            } else {
                0
            };
            let sa = self
                .decl_sort_arity
                .get(idx)
                .copied()
                .unwrap_or(SORT_ARITY_NONE);
            let type_bit = if sa != SORT_ARITY_NONE && (sa & SORT_ARITY_TYPE_BIT) != 0 {
                NAME_FLAG_TYPE_IND
            } else {
                0
            };
            decl_kind_flag(
                d.kind,
                d.ty,
                &self.nodes,
                &self.decls,
                &self.by_name,
                &self.inds,
                &self.ctors,
                &self.recs,
                self.v320,
            ) | prop_bit
                | type_bit
        }
    }

    pub(crate) fn sync_name_flags_delta(
        &mut self,
        decls_start: usize,
        partials_start: usize,
        levels: &[LevelNode],
    ) {
        if self.name_flags.len() < self.by_name.len() {
            self.name_flags.resize(self.by_name.len(), 0);
        }
        if self.decl_sort_arity.len() < self.decls.len() {
            self.decl_sort_arity
                .resize(self.decls.len(), SORT_ARITY_NONE);
        }
        if self.decl_prop_dom.len() < self.decls.len() {
            self.decl_prop_dom.resize(self.decls.len(), 0);
        }
        for (offset, &d) in self.decls[decls_start..].iter().enumerate() {
            let idx = decls_start + offset;
            self.decl_sort_arity[idx] = classify_decl_sort_arity(&self.nodes, levels, d.ty, d.kind);
            if let DeclKind::Ind(ii) = d.kind {
                let mask = compute_ind_not_proof_fields(
                    &self.inds[ii as usize],
                    &self.nodes,
                    &self.decls,
                    &self.by_name,
                    &self.inds,
                );
                self.inds[ii as usize].not_proof_fields = mask;
            }
        }
        for (offset, &d) in self.decls[decls_start..].iter().enumerate() {
            let idx = decls_start + offset;
            let mask = if matches!(d.kind, DeclKind::Thm(_)) {
                0
            } else {
                compute_decl_prop_dom(
                    &self.nodes,
                    levels,
                    &self.lists,
                    &self.decls,
                    &self.by_name,
                    &self.decl_sort_arity,
                    idx,
                    d.ty,
                )
            };
            self.decl_prop_dom[idx] = mask;
            let ni = d.name as usize;
            if ni < self.name_flags.len() {
                let prop_bit = if mask != 0 { NAME_FLAG_HAS_PROP_DOM } else { 0 };
                let sa = self.decl_sort_arity[idx];
                let type_bit = if sa != SORT_ARITY_NONE && (sa & SORT_ARITY_TYPE_BIT) != 0 {
                    NAME_FLAG_TYPE_IND
                } else {
                    0
                };
                self.name_flags[ni] = decl_kind_flag(
                    d.kind,
                    d.ty,
                    &self.nodes,
                    &self.decls,
                    &self.by_name,
                    &self.inds,
                    &self.ctors,
                    &self.recs,
                    self.v320,
                ) | prop_bit
                    | type_bit;
            }
        }
        for &d in &self.compiler_partials[partials_start..] {
            let ni = d.name as usize;
            if ni < self.name_flags.len() {
                self.name_flags[ni] = decl_kind_flag(
                    d.kind,
                    d.ty,
                    &self.nodes,
                    &self.decls,
                    &self.by_name,
                    &self.inds,
                    &self.ctors,
                    &self.recs,
                    self.v320,
                );
            }
        }
    }

    #[inline]
    pub(crate) fn set_decl_kind(&mut self, v2_idx: usize, kind: DeclKind) {
        self.decls[v2_idx].kind = kind;
        let ty = self.decls[v2_idx].ty;
        let ni = self.decls[v2_idx].name as usize;
        if ni >= self.name_flags.len() {
            self.name_flags.resize(ni + 1, 0);
        }
        if matches!(kind, DeclKind::Thm(_)) {
            if let Some(slot) = self.decl_sort_arity.get_mut(v2_idx) {
                *slot = SORT_ARITY_NONE;
            }
        }
        let prop_bit = if self.decl_prop_dom.get(v2_idx).copied().unwrap_or(0) != 0 {
            NAME_FLAG_HAS_PROP_DOM
        } else {
            0
        };
        let sa = self
            .decl_sort_arity
            .get(v2_idx)
            .copied()
            .unwrap_or(SORT_ARITY_NONE);
        let type_bit = if sa != SORT_ARITY_NONE && (sa & SORT_ARITY_TYPE_BIT) != 0 {
            NAME_FLAG_TYPE_IND
        } else {
            0
        };
        self.name_flags[ni] = decl_kind_flag(
            kind,
            ty,
            &self.nodes,
            &self.decls,
            &self.by_name,
            &self.inds,
            &self.ctors,
            &self.recs,
            self.v320,
        ) | prop_bit
            | type_bit;
    }

    pub(crate) fn rebuild_name_flags(&mut self, levels: &[LevelNode]) {
        self.name_flags.clear();
        self.name_flags.resize(self.by_name.len(), 0);
        self.decl_sort_arity.clear();
        self.decl_sort_arity
            .resize(self.decls.len(), SORT_ARITY_NONE);
        self.decl_prop_dom.clear();
        self.decl_prop_dom.resize(self.decls.len(), 0);
        for (idx, &d) in self.decls.iter().enumerate() {
            self.decl_sort_arity[idx] = classify_decl_sort_arity(&self.nodes, levels, d.ty, d.kind);
            if let DeclKind::Ind(ii) = d.kind {
                let mask = compute_ind_not_proof_fields(
                    &self.inds[ii as usize],
                    &self.nodes,
                    &self.decls,
                    &self.by_name,
                    &self.inds,
                );
                self.inds[ii as usize].not_proof_fields = mask;
            }
        }
        for (idx, &d) in self.decls.iter().enumerate() {
            let mask = if matches!(d.kind, DeclKind::Thm(_)) {
                0
            } else {
                compute_decl_prop_dom(
                    &self.nodes,
                    levels,
                    &self.lists,
                    &self.decls,
                    &self.by_name,
                    &self.decl_sort_arity,
                    idx,
                    d.ty,
                )
            };
            self.decl_prop_dom[idx] = mask;
            let ni = d.name as usize;
            if ni < self.name_flags.len() {
                let prop_bit = if mask != 0 { NAME_FLAG_HAS_PROP_DOM } else { 0 };
                let sa = self.decl_sort_arity[idx];
                let type_bit = if sa != SORT_ARITY_NONE && (sa & SORT_ARITY_TYPE_BIT) != 0 {
                    NAME_FLAG_TYPE_IND
                } else {
                    0
                };
                self.name_flags[ni] = decl_kind_flag(
                    d.kind,
                    d.ty,
                    &self.nodes,
                    &self.decls,
                    &self.by_name,
                    &self.inds,
                    &self.ctors,
                    &self.recs,
                    self.v320,
                ) | prop_bit
                    | type_bit;
            }
        }
        for &d in &self.compiler_partials {
            let ni = d.name as usize;
            if ni < self.name_flags.len() {
                self.name_flags[ni] = decl_kind_flag(
                    d.kind,
                    d.ty,
                    &self.nodes,
                    &self.decls,
                    &self.by_name,
                    &self.inds,
                    &self.ctors,
                    &self.recs,
                    self.v320,
                );
            }
        }
    }

    pub(crate) fn freeze(&mut self) {
        self.lists.freeze();
        self.uses_hi.shrink_to_fit();
        self.lets.shrink_to_fit();
        self.projs.shrink_to_fit();
        self.nat64s.shrink_to_fit();
        self.groups.shrink_to_fit();
        self.mdata_bits = Vec::new();
        self.mdata_target = FxHashMap::default();
    }

    pub(crate) fn view<'a>(&'a self, arena: &'a GlobalArena) -> ProgramView<'a> {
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
            nodes: &self.nodes,
            decls: &self.decls,
            by_name: &self.by_name,
            name_flags: &self.name_flags,
            decl_sort_arity: &self.decl_sort_arity,
            decl_prop_dom: &self.decl_prop_dom,
            uses_hi: &self.uses_hi,
            big: &arena.cold_bignats,
            strings: &arena.cold_strings,
            byte_arrays: &arena.cold_bytes,
            levels: &arena.levels,
            well_known,
            type_anns,
        }
    }

    /// Translate only the declaration subset `ordered_decls` and their reachable expression
    /// sub-DAG into a compact self-contained `OwnedProgram` (used by non-TCB `flk-builtins-audit`).
    pub(crate) fn from_arena_subset(arena: &GlobalArena, ordered_decls: &[DeclId]) -> R<Self> {
        if arena.names.len() >= MAX_28BIT {
            return Err(V2Error::declined(format!(
                "name count {} exceeds 28-bit index limit",
                arena.names.len()
            )));
        }
        let mut owned = Self::new();
        owned.v320 = arena.format_version.as_deref() == Some("3.2.0");
        owned.lists = Lists::with_singletons(arena.levels.len());
        owned.by_name.resize(arena.names.len().max(1), u32::MAX);
        let level_open = compute_level_open(&arena.levels);
        let mut expr_map: FxHashMap<u32, E> = FxHashMap::default();
        let mut lvl_buf: Vec<u32> = Vec::with_capacity(8);

        let strip_mdata_local = |mut cur: ExprId| -> ExprId {
            let mut hops = 0usize;
            while hops < 1024 {
                let Some(&raw) = arena.expr_packed.get(cur.0 as usize) else {
                    break;
                };
                let p = PackedExpr::from_raw(raw);
                if p.tag() == packed_tag::MDATA {
                    cur = ExprId(p.b());
                    hops += 1;
                } else if p.tag() == packed_tag::WIDE {
                    if let Some(hot) = arena.expr_wide.overflow.get(p.b() as usize) {
                        if hot.tag == ExprTag::MData {
                            cur = ExprId(hot.a);
                            hops += 1;
                            continue;
                        }
                    }
                    break;
                } else {
                    break;
                }
            }
            cur
        };

        let translate_expr = |root: ExprId,
                              owned: &mut OwnedProgram,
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
                let Some(&packed_raw) = arena.expr_packed.get(id.0 as usize) else {
                    return Err(V2Error::invalid(
                        "INVALID_EXPR",
                        format!("expression id {} out of bounds", id.0),
                    ));
                };
                let p = PackedExpr::from_raw(packed_raw);
                if !done {
                    match p.tag() {
                        packed_tag::APP | packed_tag::LAM | packed_tag::PI => {
                            if !visiting.insert(id.0) {
                                return Err(V2Error::invalid(
                                    "CYCLIC_EXPR",
                                    format!("cyclic expression graph at ExprId({})", id.0),
                                ));
                            }
                            work.push((id, true));
                            work.push((ExprId(p.b()), false));
                            work.push((ExprId(p.a()), false));
                            continue;
                        }
                        packed_tag::LET => {
                            if !visiting.insert(id.0) {
                                return Err(V2Error::invalid(
                                    "CYCLIC_EXPR",
                                    format!("cyclic expression graph at ExprId({})", id.0),
                                ));
                            }
                            let Some(&(ty, val)) = arena.expr_wide.lets.get(p.a() as usize) else {
                                return Err(V2Error::invalid(
                                    "INVALID_EXPR",
                                    format!("LetE wide index {} out of bounds", p.a()),
                                ));
                            };
                            work.push((id, true));
                            work.push((ExprId(p.b()), false));
                            work.push((ExprId(val), false));
                            work.push((ExprId(ty), false));
                            continue;
                        }
                        packed_tag::PROJ => {
                            if !visiting.insert(id.0) {
                                return Err(V2Error::invalid(
                                    "CYCLIC_EXPR",
                                    format!("cyclic expression graph at ExprId({})", id.0),
                                ));
                            }
                            work.push((id, true));
                            work.push((ExprId(p.b()), false));
                            continue;
                        }
                        packed_tag::MDATA => {
                            return Err(V2Error::invalid(
                                "INVALID_MDATA",
                                "cyclic or over-deep MData wrapper",
                            ));
                        }
                        packed_tag::WIDE => {
                            let Some(&hot) = arena.expr_wide.overflow.get(p.b() as usize) else {
                                return Err(V2Error::invalid(
                                    "INVALID_EXPR",
                                    format!("Wide overflow index {} out of bounds", p.b()),
                                ));
                            };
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
                                | ExprTag::LitStr
                                | ExprTag::LitBytes => {}
                            }
                        }
                        _ => {}
                    }
                } else {
                    visiting.remove(&id.0);
                }
                struct SubsetSink<'a> {
                    arena: &'a GlobalArena,
                    owned: &'a mut OwnedProgram,
                    expr_map: &'a FxHashMap<u32, E>,
                    lvl_buf: &'a mut Vec<u32>,
                }

                impl ExprLowerSink for SubsetSink<'_> {
                    #[inline]
                    fn intern_single_level(&mut self, lid: u32) -> R<List> {
                        Ok(self.owned.lists.intern(&[lid]))
                    }

                    #[inline]
                    fn intern_const_levels(
                        &mut self,
                        cold_levels: &[LevelId],
                        num_levels: usize,
                        start: usize,
                        count: usize,
                        idx: usize,
                    ) -> R<List> {
                        validate_const_level_slice(
                            cold_levels,
                            num_levels,
                            start,
                            count,
                            idx,
                            self.lvl_buf,
                        )?;
                        Ok(self.owned.lists.intern(self.lvl_buf))
                    }

                    #[inline]
                    fn map_child(&self, child: u32, _idx: usize, _kind: &'static str) -> R<E> {
                        let mut cur = ExprId(child);
                        let mut hops = 0usize;
                        while hops < 1024 {
                            let Some(&r) = self.arena.expr_packed.get(cur.0 as usize) else {
                                break;
                            };
                            let cp = PackedExpr::from_raw(r);
                            if cp.tag() == packed_tag::MDATA {
                                cur = ExprId(cp.b());
                                hops += 1;
                            } else if cp.tag() == packed_tag::WIDE {
                                if let Some(h) = self.arena.expr_wide.overflow.get(cp.b() as usize)
                                {
                                    if h.tag == ExprTag::MData {
                                        cur = ExprId(h.a);
                                        hops += 1;
                                        continue;
                                    }
                                }
                                break;
                            } else {
                                break;
                            }
                        }
                        Ok(self.expr_map[&cur.0])
                    }

                    #[inline]
                    fn push_let(&mut self, ty: E, val: E, _idx: usize) -> R<u32> {
                        let let_idx = self.owned.lets.len();
                        if let_idx >= MAX_28BIT {
                            return Err(V2Error::declined("Let node count exceeds 28-bit limit"));
                        }
                        self.owned.lets.push((ty, val));
                        Ok(let_idx as u32)
                    }

                    #[inline]
                    fn push_proj(&mut self, sname: u32, fidx: u32, _idx: usize) -> R<u32> {
                        let proj_idx = self.owned.projs.len();
                        if proj_idx >= MAX_28BIT {
                            return Err(V2Error::declined("Proj node count exceeds 28-bit limit"));
                        }
                        self.owned.projs.push((sname, fidx));
                        Ok(proj_idx as u32)
                    }

                    #[inline]
                    fn push_nat64(&mut self, v: u64, _idx: usize) -> R<u32> {
                        let idx64 = u32::try_from(self.owned.nat64s.len())
                            .map_err(|_| V2Error::declined("nat64 literal table overflow"))?;
                        self.owned.nat64s.push(v);
                        Ok(idx64)
                    }

                    #[inline]
                    fn push_mdata(&mut self, _idx: usize) -> R<SrcExpr> {
                        unreachable!()
                    }
                }

                let mut sink = SubsetSink {
                    arena,
                    owned,
                    expr_map,
                    lvl_buf,
                };
                let src = lower_packed_expr(arena, p, id.0 as usize, &mut sink)?;
                if owned.nodes.len() >= MAX_28BIT {
                    return Err(V2Error::declined("subset expr count exceeds 28-bit limit"));
                }
                let e = owned.nodes.len() as E;
                let (lo, hi) = compute_node_uses(
                    src,
                    &owned.lets,
                    &owned.lists,
                    &level_open,
                    &owned.nodes,
                    &owned.uses_hi,
                );
                owned.nodes.push(SrcNode::from_expr(src, lo));
                if hi != 0 {
                    owned.uses_hi.set(e, hi);
                }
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
                        owned.by_name[ni] = SKIPPED_UNSAFE;
                        continue;
                    }
                    let ty_e = translate_expr(*ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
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
                        owned.by_name[ni] = SKIPPED_UNSAFE;
                        continue;
                    }
                    if *safety == DefinitionSafety::Partial {
                        owned.by_name[ni] = SKIPPED_PARTIAL;
                        continue;
                    }
                    let ty_e = translate_expr(*ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let val_e = translate_expr(*val, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let params = intern_name_list(&mut owned.lists, &mut lvl_buf, level_params);
                    let kind = owned.build_def_kind(val_e, *hints, *safety);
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
                    let ty_e = translate_expr(*ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let val_e = translate_expr(*val, &mut owned, &mut expr_map, &mut lvl_buf)?;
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
                        owned.by_name[ni] = SKIPPED_UNSAFE;
                        continue;
                    }
                    let ty_e = translate_expr(*ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let val_e = translate_expr(*val, &mut owned, &mut expr_map, &mut lvl_buf)?;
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
                    let ty_e = translate_expr(*ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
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
                        owned.by_name[ni] = SKIPPED_UNSAFE;
                        continue;
                    }
                    let ty_e = translate_expr(info.ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let params =
                        intern_name_list(&mut owned.lists, &mut lvl_buf, &info.level_params);
                    owned.build_ind_entry(
                        &arena.levels,
                        info,
                        ty_e,
                        params,
                        new_id,
                        arena.ind_v320_flags(info.name),
                    )
                }
                Decl::Constructor(info) => {
                    if info.is_unsafe {
                        owned.by_name[ni] = SKIPPED_UNSAFE;
                        continue;
                    }
                    let ty_e = translate_expr(info.ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let params =
                        intern_name_list(&mut owned.lists, &mut lvl_buf, &info.level_params);
                    owned.build_ctor_entry(info, ty_e, params, new_id)
                }
                Decl::Recursor(info) => {
                    if info.is_unsafe {
                        owned.by_name[ni] = SKIPPED_UNSAFE;
                        continue;
                    }
                    let ty_e = translate_expr(info.ty, &mut owned, &mut expr_map, &mut lvl_buf)?;
                    let params =
                        intern_name_list(&mut owned.lists, &mut lvl_buf, &info.level_params);
                    let mut rule_rhss = Vec::with_capacity(info.rules.len());
                    for r in &info.rules {
                        rule_rhss.push(translate_expr(
                            r.rhs,
                            &mut owned,
                            &mut expr_map,
                            &mut lvl_buf,
                        )?);
                    }
                    owned.build_rec_entry(&arena.levels, info, ty_e, params, &rule_rhss, new_id)
                }
            };
            owned.by_name[ni] = new_id;
            owned.decls.push(entry);
        }

        owned.rebuild_name_flags(&arena.levels);
        Ok(owned)
    }
}

impl<'a> ProgramView<'a> {
    #[inline(always)]
    pub(crate) fn node(&self, e: E) -> &SrcNode {
        &self.nodes[e as usize]
    }

    #[inline(always)]
    pub(crate) fn expr(&self, e: E) -> SrcExpr {
        self.nodes[e as usize].expr()
    }

    #[inline(always)]
    pub(crate) fn uses(&self, e: E) -> u32 {
        self.nodes[e as usize].uses
    }

    #[inline(always)]
    pub(crate) fn exact_mask61(&self, e: E) -> Option<u64> {
        crate::copies::exact_mask61(self.nodes, self.uses_hi, e)
    }

    #[inline(always)]
    pub(crate) fn name_flag(&self, n: Name) -> u16 {
        self.name_flags.get(n as usize).copied().unwrap_or(0)
    }

    #[inline(always)]
    pub(crate) fn prop_dom(&self, n: Name) -> u64 {
        let Some(&idx) = self.by_name.get(n as usize) else {
            return 0;
        };
        if idx >= PARTIAL_BIT {
            0
        } else {
            self.decl_prop_dom.get(idx as usize).copied().unwrap_or(0)
        }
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
            ColdNames::Arena(arena) => arena
                .get_expr_binder(ExprId(src_expr_id))
                .map_or((NameId::ANONYMOUS, BinderInfo::Default), |b| {
                    (b.name, b.info)
                }),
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
        let forged_id = a.push_forged_expr_hot(
            ExprHot {
                tag: ExprTag::Const,
                flags: 0,
                loose_bvar_range: 0,
                a: forged_name,
                b: 0,
                c: 0,
            },
            0,
        );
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
            let owned = OwnedProgram::from_arena_subset(&a, &[did])
                .expect("valid shared DAG diamond must succeed");
            assert_eq!(owned.decls.len(), 1);
            assert!((owned.decls[0].ty as usize) < owned.nodes.len());
        }

        // 2. Direct self-cycle: `e = App(e, e)` (in normal `PackedExpr` storage).
        {
            let mut a = GlobalArena::new();
            let cyc_id = ExprId(a.expr_packed.len() as u32);
            a.expr_packed
                .push(PackedExpr::new(packed_tag::APP, cyc_id.0, cyc_id.0).raw());
            a.expr_uses.push(0);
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
            let e0 = ExprId(a.expr_packed.len() as u32);
            let e1 = ExprId(e0.0 + 1);
            a.push_forged_expr_hot(
                ExprHot {
                    tag: ExprTag::Lam,
                    flags: 0,
                    loose_bvar_range: 0,
                    a: prop.0,
                    b: e1.0,
                    c: 0,
                },
                0,
            );
            a.push_forged_expr_hot(
                ExprHot {
                    tag: ExprTag::App,
                    flags: 0,
                    loose_bvar_range: 0,
                    a: e0.0,
                    b: prop.0,
                    c: 0,
                },
                0,
            );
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
            let prefix_len = a.expr_packed.len();
            // Add a valid MData followed by an out-of-bounds MData in the new tail.
            let valid_mdata_id = a
                .push_forged_expr_hot(
                    ExprHot {
                        tag: ExprTag::MData,
                        flags: 0,
                        loose_bvar_range: 0,
                        a: prop.0,
                        b: 0,
                        c: 0,
                    },
                    0,
                )
                .0;
            let bad_mdata_id = a.expr_packed.len() as u32;
            a.push_forged_expr_hot(
                ExprHot {
                    tag: ExprTag::MData,
                    flags: 0,
                    loose_bvar_range: 0,
                    a: bad_mdata_id + 10, // out of bounds target
                    b: 0,
                    c: 0,
                },
                0,
            );
            // Also include a LetE in the failing tail to verify auxiliary tables roll back too.
            a.push_forged_expr_hot(
                ExprHot {
                    tag: ExprTag::LetE,
                    flags: 0,
                    loose_bvar_range: 0,
                    a: prop.0,
                    b: valid_mdata_id,
                    c: prop.0,
                },
                0,
            );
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
                .sync_exprs_up_to(&a, a.expr_packed.len())
                .expect_err("malformed MData must fail sync_exprs_up_to");
            assert!(matches!(
                err.into_outcome(),
                KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXPR"
            ));
            assert_eq!(owned.synced_exprs, prefix_len);
            assert_eq!(owned.nodes.len(), prefix_len);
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
                .translate_exprs_range_parallel(&a, a.expr_packed.len(), 2)
                .expect_err("malformed MData must fail translate_exprs_range_parallel");
            assert!(matches!(
                err.into_outcome(),
                KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXPR"
            ));
            assert_eq!(owned.synced_exprs, prefix_len);
            assert_eq!(owned.nodes.len(), prefix_len);
            assert!(owned.lets.is_empty());
            assert!(!owned.has_any_mdata);
            assert!(owned.mdata_target.is_empty());
            assert!(owned.mdata_bits.iter().all(|&w| w == 0));
        }
    }

    #[test]
    fn issue419_unified_decl_all_validates_member_name_bounds() {
        let mut a = GlobalArena::new();
        let n_a = a.intern_name_str(NameId::ANONYMOUS, "A");
        let n_b = a.intern_name_str(NameId::ANONYMOUS, "B");
        assert!(check_decl_all(&a, n_a, &[n_a]).is_ok());
        assert!(check_decl_all(&a, n_a, &[n_a, n_b]).is_ok());
        // Lean 4.38 official kernel & Mathlib.Util.CompileInductive allow non-self/empty/dup `.all`
        // metadata on `def`/`thm`/`opaque` as long as every `NameId` is interned and in bounds.
        assert!(check_decl_all(&a, n_a, &[]).is_ok());
        assert!(check_decl_all(&a, n_a, &[n_b]).is_ok());
        assert!(check_decl_all(&a, n_a, &[n_a, n_a]).is_ok());
        let oob = NameId(a.name_count() as u32);
        assert!(check_decl_all(&a, n_a, &[oob]).is_err());
        assert!(check_decl_all(&a, n_a, &[n_a, oob]).is_err());
    }

    #[test]
    fn pr436_subset_partial_sentinel_preserves_by_name_and_check_invariants() {
        use crate::audit_support::{AuditProgramView, AuditSlot};
        use crate::check::Check;
        use crate::nat::Primitives;
        use crate::SharedNaturals;

        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let n_part = a.intern_name_str(NameId::ANONYMOUS, "PartialWatched");
        let n_unsf = a.intern_name_str(NameId::ANONYMOUS, "UnsafeWatched");
        let d_part = a.push_decl(Decl::Definition {
            name: n_part,
            level_params: Box::default(),
            ty: prop,
            val: prop,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Partial,
            all: vec![n_part].into(),
        });
        let d_unsf = a.push_decl(Decl::Definition {
            name: n_unsf,
            level_params: Box::default(),
            ty: prop,
            val: prop,
            hints: ReducibilityHints::Opaque,
            safety: DefinitionSafety::Unsafe,
            all: vec![n_unsf].into(),
        });

        let mut owned = OwnedProgram::from_arena_subset(&a, &[d_part, d_unsf])
            .expect("subset with partial and unsafe decls must succeed");
        assert!(owned.compiler_partials.is_empty());
        assert_eq!(owned.by_name[n_part.0 as usize], SKIPPED_PARTIAL);
        assert_eq!(owned.by_name[n_unsf.0 as usize], SKIPPED_UNSAFE);

        // `flag_for_encoded` and `rebuild_name_flags` must not index empty `compiler_partials`.
        assert_eq!(owned.flag_for_encoded(SKIPPED_PARTIAL), 0);
        assert_eq!(owned.flag_for_encoded(SKIPPED_UNSAFE), 0);
        owned.rebuild_name_flags(&a.levels);
        assert_eq!(owned.name_flags[n_part.0 as usize], 0);
        assert_eq!(owned.name_flags[n_unsf.0 as usize], 0);

        let view = owned.view(&a);
        // `Check::decl` with `allow_partials = true` must return UNKNOWN_CONST, never panic OOB.
        let naturals = SharedNaturals::default();
        let prim = Primitives::new(&view);
        let mut check = Check::new(&view, prim, &naturals);
        check.limit = u32::MAX;
        check.allow_partials = true;
        for name in [n_part, n_unsf] {
            let err = check
                .decl(name.0)
                .expect_err("skipped partial/unsafe must return UNKNOWN_CONST");
            assert!(matches!(
                err.into_outcome(),
                KernelOutcome::Rejected(ref e) if e.code == "UNKNOWN_CONST"
            ));
        }

        // `AuditProgramView::get_slot` still distinguishes Partial vs Unsafe accurately.
        let audit_view = AuditProgramView::new(&view);
        assert!(matches!(audit_view.get_slot(n_part), AuditSlot::Partial));
        assert!(matches!(audit_view.get_slot(n_unsf), AuditSlot::Unsafe));
    }

    #[test]
    fn issue425_from_arena_consuming_zero_copy_parity_and_oob_rejection() {
        let build_rich = || -> GlobalArena {
            let mut a = GlobalArena::new_uninterned();
            let u_name = a.intern_name_str(NameId::ANONYMOUS, "u");
            let v_name = a.intern_name_str(NameId::ANONYMOUS, "v");
            let ax_name = a.intern_name_str(NameId::ANONYMOUS, "Ax425");
            let def_name = a.intern_name_str(NameId::ANONYMOUS, "Def425");
            let s_name = a.intern_name_str(NameId::ANONYMOUS, "S425");
            let lu = a.intern_level(LevelNode::Param(u_name));
            let lv = a.intern_level(LevelNode::Param(v_name));
            let prop = a.push_uninterned_sort(LevelId::ZERO);
            let c0 = a.push_uninterned_const(ax_name, &[]);
            let c1 = a.push_uninterned_const(ax_name, &[lu]);
            let c2 = a.push_uninterned_const(ax_name, &[lu, lv]);
            let md1 = a.push_uninterned_mdata(c1);
            let md2 = a.push_uninterned_mdata(md1);
            let app = a.push_uninterned_app(c0, md2);
            let n32 = a.push_uninterned_nat_u64(42);
            let n64 = a.push_uninterned_nat_u64(1u64 << 40);
            let nbig = a.push_uninterned_nat_big(&BigUint::from(1u128 << 80));
            let st = a.push_uninterned_str("hello425");
            let proj = a.push_uninterned_proj(s_name, 2, app);
            let let_e = a.push_uninterned_let(u_name, prop, n64, proj, true);
            let b0 = a.push_uninterned_bvar(0);
            let lam = a.push_uninterned_lam(u_name, prop, b0, BinderInfo::Implicit);
            let pi = a.push_uninterned_forall(v_name, prop, prop, BinderInfo::Default);
            let lhs0 = a.push_uninterned_app(c2, n32);
            let lhs = a.push_uninterned_app(lhs0, nbig);
            let rhs0 = a.push_uninterned_app(st, let_e);
            let rhs = a.push_uninterned_app(rhs0, lam);
            let _combo = a.push_uninterned_app(lhs, rhs);
            a.push_decl(Decl::Axiom {
                name: ax_name,
                level_params: Box::new([u_name, v_name]),
                ty: pi,
                is_unsafe: false,
            });
            a.push_decl(Decl::Definition {
                name: def_name,
                level_params: Box::new([u_name, v_name]),
                ty: pi,
                val: md2,
                hints: ReducibilityHints::Abbrev,
                safety: DefinitionSafety::Safe,
                all: Box::new([def_name]),
            });
            a
        };

        for workers in [1usize, 2usize] {
            let base = build_rich();
            let mut consumed = build_rich();
            let ref_owned =
                OwnedProgram::from_arena(&base, CheckPolicy::StrictArena, workers).unwrap();
            let con_owned = OwnedProgram::from_arena_consuming(
                &mut consumed,
                CheckPolicy::StrictArena,
                workers,
            )
            .unwrap();
            assert!(consumed.expr_packed.is_empty());
            assert!(consumed.decls.is_empty());
            assert_eq!(con_owned.nodes, ref_owned.nodes);
            assert_eq!(con_owned.lets, ref_owned.lets);
            assert_eq!(con_owned.projs, ref_owned.projs);
            assert_eq!(con_owned.nat64s, ref_owned.nat64s);
            assert_eq!(con_owned.decls.len(), ref_owned.decls.len());
            for (c, r) in con_owned.decls.iter().zip(ref_owned.decls.iter()) {
                assert_eq!(c.name, r.name);
                assert_eq!(c.ty, r.ty);
            }
        }

        // OOB Sort level rejected cleanly by `from_arena_consuming`.
        let mut bad = GlobalArena::new_uninterned();
        bad.expr_packed
            .push(PackedExpr::new(packed_tag::SORT, 0, 999).raw());
        bad.expr_uses.push(0);
        let err = OwnedProgram::from_arena_consuming(&mut bad, CheckPolicy::StrictArena, 1)
            .err()
            .expect("OOB Sort level must fail from_arena_consuming");
        assert!(matches!(
            err.into_outcome(),
            KernelOutcome::Rejected(ref e) if e.code == "INVALID_LEVEL"
        ));

        // Cyclic MData rejected cleanly by `from_arena_consuming`.
        let mut cyc = GlobalArena::new_uninterned();
        cyc.expr_packed
            .push(PackedExpr::new(packed_tag::MDATA, 0, 0).raw());
        cyc.expr_uses.push(0);
        let err = OwnedProgram::from_arena_consuming(&mut cyc, CheckPolicy::StrictArena, 1)
            .err()
            .expect("cyclic MData must fail from_arena_consuming");
        assert!(matches!(
            err.into_outcome(),
            KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXPR"
        ));
    }

    #[test]
    fn pr459_p0_consuming_parallel_singleton_in_const_spans_no_panic() {
        let mut a = GlobalArena::new_uninterned();
        let nu = a.intern_name_str(NameId::ANONYMOUS, "u");
        let nc = a.intern_name_str(NameId::ANONYMOUS, "C");
        let lu = a.intern_level(LevelNode::Param(nu));
        // Push >= 65_536 expressions so `from_arena_consuming` runs the parallel path.
        for _ in 0..65_540 {
            a.expr_packed
                .push(PackedExpr::new(packed_tag::SORT, 0, LevelId::ZERO.0).raw());
            a.expr_uses.push(0);
        }
        // Explicitly store a `count == 1` span with `lid < SINGLETON_CAP` AND a `count == 0` span
        // inside `const_spans` (previously panicked OOB on `remap[SINGLETON_BIT | lid]` in parallel path).
        a.cold_levels.push(lu);
        a.expr_wide.const_spans.push((0, 1)); // span_id = 1
        a.expr_wide.const_spans.push((0, 0)); // span_id = 2
        let c1_idx = a.expr_packed.len();
        a.expr_packed
            .push(PackedExpr::new(packed_tag::CONST, nc.0, 1).raw());
        a.expr_uses.push(expr_uses::OPEN_LEVELS);
        let c0_idx = a.expr_packed.len();
        a.expr_packed
            .push(PackedExpr::new(packed_tag::CONST, nc.0, 2).raw());
        a.expr_uses.push(0);

        let owned = OwnedProgram::from_arena_consuming(&mut a, CheckPolicy::StrictArena, 4)
            .expect("parallel consuming lowering must handle singleton/empty const_spans");
        let c1 = owned.nodes[c1_idx];
        let c0 = owned.nodes[c0_idx];
        assert_eq!(c1.tag(), TAG_CONST);
        assert_eq!(owned.lists.get(c1.b()), &[lu.0]);
        assert_eq!(c0.tag(), TAG_CONST);
        assert!(owned.lists.get(c0.b()).is_empty());
    }

    #[test]
    fn pr459_p1_consuming_unvalidated_arena_with_extra_theorems_rejects_cleanly() {
        use crate::arena::intern::InductiveBlockSpan;
        use crate::decl::CheckConfig;

        // 1. Invalid packed tag (14) + non-empty `extra_theorems` -> clean Reject, zero panic.
        {
            let mut a = GlobalArena::new_uninterned();
            let nt = a.intern_name_str(NameId::ANONYMOUS, "T");
            let prop = a.intern_sort(LevelId::ZERO);
            let bad_expr = ExprId(a.expr_packed.len() as u32);
            a.expr_packed.push(PackedExpr::new(14, 0, 0).raw());
            a.expr_uses.push(0);
            let td = Decl::Theorem {
                name: nt,
                level_params: Box::new([]),
                ty: bad_expr,
                val: prop,
                all: Box::new([nt]),
            };
            a.push_decl(td.clone());
            a.extra_theorems.push(td);
            let (outcome, _) = crate::check_arena_v2_consuming(&mut a, CheckConfig::default());
            assert!(
                matches!(outcome, KernelOutcome::Rejected(_)),
                "expected clean Rejected, got {outcome:?}"
            );
        }

        // 2. OOB `WIDE` overflow index + non-empty `extra_theorems` -> clean Reject, zero panic.
        {
            let mut a = GlobalArena::new_uninterned();
            let nt = a.intern_name_str(NameId::ANONYMOUS, "TWide");
            let prop = a.intern_sort(LevelId::ZERO);
            let bad_wide = ExprId(a.expr_packed.len() as u32);
            a.expr_packed
                .push(PackedExpr::new(packed_tag::WIDE, 0, 999).raw());
            a.expr_uses.push(0);
            let td = Decl::Theorem {
                name: nt,
                level_params: Box::new([]),
                ty: bad_wide,
                val: prop,
                all: Box::new([nt]),
            };
            a.push_decl(td.clone());
            a.extra_theorems.push(td);
            let (outcome, _) = crate::check_arena_v2_consuming(&mut a, CheckConfig::default());
            assert!(
                matches!(outcome, KernelOutcome::Rejected(_)),
                "expected clean Rejected, got {outcome:?}"
            );
        }

        // 3. OOB `inductive_blocks` span + non-empty `extra_theorems` -> clean Reject, zero panic.
        {
            let mut a = GlobalArena::new_uninterned();
            let nt = a.intern_name_str(NameId::ANONYMOUS, "TSpan");
            let prop = a.intern_sort(LevelId::ZERO);
            let td = Decl::Theorem {
                name: nt,
                level_params: Box::new([]),
                ty: prop,
                val: prop,
                all: Box::new([nt]),
            };
            a.push_decl(td.clone());
            a.inductive_blocks.push(InductiveBlockSpan {
                types_start: 0,
                types_end: 1,
                ctors_start: 1,
                ctors_end: 1,
                recs_start: 1,
                recs_end: 99,
            });
            a.extra_theorems.push(td);
            let (outcome, _) = crate::check_arena_v2_consuming(&mut a, CheckConfig::default());
            assert!(
                matches!(outcome, KernelOutcome::Rejected(_)),
                "expected clean Rejected, got {outcome:?}"
            );
        }

        // 4. Valid arena + cyclic `extra_theorems` -> still rejected with `CYCLIC_DECL`.
        {
            let mut a = GlobalArena::new();
            let nt = a.intern_name_str(NameId::ANONYMOUS, "TCycle");
            let prop = a.intern_sort(LevelId::ZERO);
            let self_ref = a.intern_const(nt, &[]);
            a.push_decl(Decl::Axiom {
                name: nt,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
            a.extra_theorems.push(Decl::Theorem {
                name: nt,
                level_params: Box::new([]),
                ty: prop,
                val: self_ref,
                all: Box::new([nt]),
            });
            let (outcome, _) = crate::check_arena_v2_consuming(&mut a, CheckConfig::default());
            assert!(
                matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "CYCLIC_DECL"),
                "expected CYCLIC_DECL, got {outcome:?}"
            );
        }

        // 5. Valid arena + mismatched signature `extra_theorems` -> rejected with `INVALID_EXTRA_THEOREM`.
        {
            let mut a = GlobalArena::new();
            let nt = a.intern_name_str(NameId::ANONYMOUS, "TMismatch");
            let prop = a.intern_sort(LevelId::ZERO);
            let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
            let type0 = a.intern_sort(l1);
            a.push_decl(Decl::Axiom {
                name: nt,
                level_params: Box::new([]),
                ty: prop,
                is_unsafe: false,
            });
            a.extra_theorems.push(Decl::Theorem {
                name: nt,
                level_params: Box::new([]),
                ty: type0,
                val: prop,
                all: Box::new([nt]),
            });
            let (outcome, _) = crate::check_arena_v2_consuming(&mut a, CheckConfig::default());
            assert!(
                matches!(outcome, KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXTRA_THEOREM"),
                "expected INVALID_EXTRA_THEOREM, got {outcome:?}"
            );
        }
    }

    #[test]
    fn pr459_p1_consuming_expr_uses_len_mismatch_and_unreferenced_oob_lets_mdata() {
        // 1. Truncated `expr_uses` must fail closed (`INVALID_EXPR`), never defaulting to 0.
        {
            let mut a = GlobalArena::new_uninterned();
            let bv0 = a.intern_bvar(0);
            let nt = a.intern_name_str(NameId::ANONYMOUS, "Loose");
            a.push_decl(Decl::Axiom {
                name: nt,
                level_params: Box::new([]),
                ty: bv0,
                is_unsafe: false,
            });
            a.expr_uses.clear();
            let err = OwnedProgram::from_arena_consuming(&mut a, CheckPolicy::StrictArena, 1)
                .err()
                .expect("expr_uses len mismatch must fail closed");
            assert!(matches!(
                err.into_outcome(),
                KernelOutcome::Rejected(ref e) if e.code == "INVALID_EXPR"
            ));
        }

        // 2. Unreferenced OOB `expr_wide.lets` entry with `MData` must not panic in sequential or parallel paths.
        for (extra_nodes, workers) in [(0usize, 1usize), (65_540usize, 4usize)] {
            let mut a = GlobalArena::new_uninterned();
            let prop = a.intern_sort(LevelId::ZERO);
            for _ in 0..extra_nodes {
                a.expr_packed
                    .push(PackedExpr::new(packed_tag::SORT, 0, LevelId::ZERO.0).raw());
                a.expr_uses.push(0);
            }
            let _md = a.intern_mdata(prop);
            // Push an unreferenced out-of-bounds entry into `expr_wide.lets`.
            a.expr_wide.lets.push((999_999, 999_999));
            let owned =
                OwnedProgram::from_arena_consuming(&mut a, CheckPolicy::StrictArena, workers)
                    .expect("unreferenced OOB lets entry must not panic MData rewrite");
            assert_eq!(owned.lets.last(), Some(&(999_999, 999_999)));
        }
    }

    #[test]
    fn pr460_p1_paged_high_uses_rollback_reclaims_data_and_bounds_capacity() {
        // 1. Direct `PagedHighUses::truncate` stress above a non-empty, non-64-aligned base.
        let mut hi = PagedHighUses::default();
        hi.set(5, 1u32 << 3); // base entry in block 0 (page 0)
        assert_eq!(hi.data.len(), 64);

        let base_expr_len = 70usize; // block 0 full + partial block 1 (rem = 6)
        for round in 0..500u32 {
            // Allocate in the shared partial block 1 (index 72 >= 70) AND many higher blocks.
            hi.set(72, 1u32 << 1);
            for k in 0..32u32 {
                hi.set(128 + k * 64 + (round % 64), 1u32 << (k % 30));
            }
            hi.truncate(base_expr_len);
            // Only base page 0 must survive; partial block 1 page (empty below rem=6) and all
            // higher pages must be reclaimed immediately.
            assert_eq!(hi.data.len(), 64);
            assert_eq!(hi.get(5), 1u32 << 3);
            assert_eq!(hi.get(72), 0);
            assert_eq!(hi.get(128), 0);
        }
        assert!(
            hi.data.capacity() <= 20_480,
            "PagedHighUses::data capacity must stay bounded after rollbacks (got {})",
            hi.data.capacity()
        );
        assert!(
            hi.page_idx.capacity() <= 5_120,
            "PagedHighUses::page_idx capacity must stay bounded after rollbacks (got {})",
            hi.page_idx.capacity()
        );

        // 2. End-to-end `OwnedProgram::rollback_ephemeral` with `BVar >= 30` above a non-empty base.
        let mut a = GlobalArena::new();
        let prop = a.intern_sort(LevelId::ZERO);
        let base_bv = a.intern_bvar(35);
        for _ in 0..70 {
            let _ = a.intern_app(prop, prop);
        }
        let mut owned = OwnedProgram::from_arena_unfrozen(&a, CheckPolicy::StrictArena, 1)
            .expect("base arena lowers cleanly");
        let base_data_len = owned.uses_hi.data.len();
        assert!(base_data_len > 0);
        assert_ne!(owned.uses_hi.get(base_bv.0), 0);

        let arena_ckpt = a.checkpoint();
        let owned_ckpt = owned.checkpoint();
        for _ in 0..100 {
            for k in 0..10u32 {
                let bv = a.intern_bvar(32 + (k % 25));
                let mut cur = bv;
                for _ in 0..64 {
                    cur = a.intern_app(cur, prop);
                }
            }
            owned
                .sync_exprs_up_to(&a, a.expr_packed.len())
                .expect("ephemeral high-bvar wave syncs");
            assert!(owned.uses_hi.data.len() > base_data_len);
            owned.rollback_ephemeral(owned_ckpt);
            a.rollback(arena_ckpt);
            assert_eq!(owned.uses_hi.data.len(), base_data_len);
            assert_ne!(owned.uses_hi.get(base_bv.0), 0);
        }
    }

    #[test]
    fn pr461_p2_rec_type_fam_name_flag_survives_rollback_and_set_decl_kind() {
        use crate::types::{
            BinderInfo, ConstructorInfo, InductiveInfo, LevelId, LevelNode, RecursorInfo,
            RecursorRule,
        };

        let mut a = GlobalArena::new();
        let l1 = a.intern_level(LevelNode::Succ(LevelId::ZERO));
        let type0 = a.intern_sort(l1);
        let nx = a.intern_name_str(NameId::ANONYMOUS, "x");
        let n_n = a.intern_name_str(NameId::ANONYMOUS, "N461");
        let n_o = a.intern_name_str(n_n, "O");
        let n_s = a.intern_name_str(n_n, "S");
        let n_rec = a.intern_name_str(n_n, "rec");
        let n_c = a.intern_const(n_n, &[]);
        let s_ty = a.intern_forall(nx, n_c, n_c, BinderInfo::Default);
        a.push_inductive_block(
            vec![InductiveInfo {
                name: n_n,
                level_params: Box::new([]),
                ty: type0,
                num_params: 0,
                num_indices: 0,
                all: Box::new([n_n]),
                ctors: Box::new([n_o, n_s]),
                num_nested: 0,
                is_rec: true,
                is_unsafe: false,
                is_reflexive: false,
            }],
            vec![
                ConstructorInfo {
                    name: n_o,
                    level_params: Box::new([]),
                    ty: n_c,
                    indep_ind: n_n,
                    cidx: 0,
                    num_params: 0,
                    num_fields: 0,
                    is_unsafe: false,
                },
                ConstructorInfo {
                    name: n_s,
                    level_params: Box::new([]),
                    ty: s_ty,
                    indep_ind: n_n,
                    cidx: 1,
                    num_params: 0,
                    num_fields: 1,
                    is_unsafe: false,
                },
            ],
            vec![RecursorInfo {
                name: n_rec,
                level_params: Box::new([]),
                ty: type0,
                all: Box::new([n_n]),
                num_params: 0,
                num_indices: 0,
                num_motives: 0,
                num_minors: 0,
                rules: Box::new([
                    RecursorRule {
                        ctor: n_o,
                        nfields: 0,
                        rhs: n_c,
                    },
                    RecursorRule {
                        ctor: n_s,
                        nfields: 1,
                        rhs: n_c,
                    },
                ]),
                k: false,
                is_unsafe: false,
            }],
        );

        let mut owned = OwnedProgram::from_arena_unfrozen(&a, CheckPolicy::StrictArena, 1).unwrap();
        let rec_encoded = owned.by_name[n_rec.0 as usize];
        let rec_idx = rec_encoded as usize;
        let rec_kind = owned.decls[rec_idx].kind;
        let expected_flags = owned.name_flags[n_rec.0 as usize];
        assert_ne!(
            expected_flags & NAME_FLAG_REC_TYPE_FAM,
            0,
            "initial sync must set NAME_FLAG_REC_TYPE_FAM on Type-valued recursor"
        );

        // 1. `set_decl_kind` must preserve `NAME_FLAG_REC_TYPE_FAM`.
        owned.name_flags[n_rec.0 as usize] = 0;
        owned.set_decl_kind(rec_idx, rec_kind);
        assert_eq!(owned.name_flags[n_rec.0 as usize], expected_flags);

        // 2. `rollback_full` replaying `by_name_undo` must preserve `NAME_FLAG_REC_TYPE_FAM`.
        let ckpt = owned.full_checkpoint();
        owned.name_flags[n_rec.0 as usize] = 0;
        let mut by_name_undo = vec![(n_rec.0, rec_encoded)];
        let mut decl_upgrade_undo = Vec::new();
        owned.rollback_full(ckpt, &mut by_name_undo, &mut decl_upgrade_undo);
        assert_eq!(owned.name_flags[n_rec.0 as usize], expected_flags);
    }

    #[test]
    fn issue487_level_zero_nonzero_dag_memo_diamond_and_lists_len_of() {
        // 1. Asymmetric 60-deep shared Max diamond (`L_{i+1} = Max(L_i, Max(L_i, base))`)
        //    would require 2^60 visits without DAG memoization; completes in O(V).
        let mut levels = vec![LevelNode::Zero];
        let mut prev = 0u32;
        for _ in 0..30 {
            let inner = levels.len() as u32;
            levels.push(LevelNode::Max(LevelId(prev), LevelId(0)));
            let next = levels.len() as u32;
            levels.push(LevelNode::Max(LevelId(prev), LevelId(inner)));
            prev = next;
        }
        assert!(level_is_always_zero(&levels, prev, 0));
        assert!(!level_syntactically_nonzero(&levels, prev, 0));

        // 2. Nonzero diamond (`base = Succ(Zero)`): `level_syntactically_nonzero == true`
        //    and `level_is_always_zero == false`, plus depth>64 truncation preserves exactness.
        let mut nz_levels = vec![LevelNode::Zero, LevelNode::Succ(LevelId(0))];
        let mut cur = 1u32;
        for _ in 0..30 {
            let inner = nz_levels.len() as u32;
            nz_levels.push(LevelNode::Max(LevelId(0), LevelId(cur)));
            let next = nz_levels.len() as u32;
            nz_levels.push(LevelNode::Max(LevelId(inner), LevelId(inner)));
            cur = next;
        }
        assert!(!level_is_always_zero(&nz_levels, cur, 0));
        assert!(level_syntactically_nonzero(&nz_levels, cur, 0));

        // 3. Parameter instantiation diamond (`Param(1)` instantiated to `Zero` vs `Succ(Zero)`).
        let mut p_levels = vec![
            LevelNode::Zero,
            LevelNode::Succ(LevelId(0)),
            LevelNode::Param(NameId(1)),
        ];
        let mut pcur = 2u32;
        for _ in 0..30 {
            let inner = p_levels.len() as u32;
            p_levels.push(LevelNode::Max(LevelId(pcur), LevelId(0)));
            let next = p_levels.len() as u32;
            p_levels.push(LevelNode::Max(LevelId(pcur), LevelId(inner)));
            pcur = next;
        }
        assert!(level_inst_is_always_zero(&p_levels, pcur, &[1], &[0], 0));
        assert!(!level_inst_is_always_zero(&p_levels, pcur, &[1], &[1], 0));

        // 4. `Lists::len_of` exact parity with `Lists::get().len()` across empty, singleton,
        //    pair, and multi-element spans (#505).
        let mut lists = Lists::new();
        assert_eq!(lists.len_of(0), 0);
        let s1 = lists.intern_singleton(42);
        let p2 = lists.intern_pair(1, 2);
        let m5 = lists.intern(&[10, 20, 30, 40, 50]);
        for id in [0, s1, p2, m5] {
            assert_eq!(lists.len_of(id), lists.get(id).len());
        }
    }
}
