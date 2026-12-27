//! Hot 8-byte `SrcExpr` / 12-byte `SrcNode` representation, `PagedHighUses`, and deduplicated `Lists`.

use crate::index::{fold, mix, Index};
use crate::types::packed_tag;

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
pub(super) const SINGLETON_BIT: u32 = 1 << 31;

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
    pub(super) spans: Vec<(u32, u32)>,
    pub(super) singletons: Vec<u32>,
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
