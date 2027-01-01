//! Unified hot expression IR (`SrcExpr`, `SrcNode`, `PagedHighUses`, `Lists`, `ExprStore`).
//!
//! Shared as the single authoritative expression storage format by both `GlobalArena`
//! (`.olean`, `--lazy-proofs`, `.kproof`, `FLKSNAP v2`, `V2Session`, `V2Transaction`) and
//! `DirectProgram` (NDJSON streaming), eliminating `GlobalArena -> OwnedProgram` expression
//! duplication and translation passes.

pub type E = u32;
pub type Name = u32;
pub type List = u32;

pub const TAG_BVAR: u32 = 0;
pub const TAG_SORT: u32 = 1;
pub const TAG_CONST: u32 = 2;
pub const TAG_APP: u32 = 3;
pub const TAG_LAM: u32 = 4;
pub const TAG_PI: u32 = 5;
pub const TAG_LET: u32 = 6;
pub const TAG_NAT: u32 = 7;
pub const TAG_STR: u32 = 8;
pub const TAG_PROJ: u32 = 9;
pub const TAG_FVAR: u32 = 10;
pub const TAG_BYTES: u32 = 11;
pub const TAG_INVALID: u32 = 15;

pub const NAT_INLINE_U32: u32 = 0;
pub const NAT_TABLE_U64: u32 = 1;
pub const NAT_COLD_BIG: u32 = 2;

pub const MAX_28BIT: usize = 1 << 28;
pub const A_MASK: u32 = (1 << 28) - 1;

pub const LOW_USE_MASK: u32 = (1u32 << 30) - 1;
pub const HIGH_USE: u32 = 1u32 << 30;
pub const OPEN_LEVELS: u32 = 1u32 << 31;
pub const BVAR_MASK: u32 = LOW_USE_MASK | HIGH_USE;
pub const HIGH_USE_HI_OVERFLOW: u32 = 1u32 << 31;
pub const HIGH_USE_HI_MASK: u32 = !HIGH_USE_HI_OVERFLOW;

/// Bit 31 of `List` marks an inline 1-element slice `&[id & !SINGLETON_BIT]` stored in
/// `Lists::singletons`, bypassing `Lists::index` hashing and rollback entirely.
pub const SINGLETON_BIT: u32 = 1 << 31;
/// Upper bound for direct singleton list encoding (`1M` covers all `LevelId`s and most `NameId`s).
pub const SINGLETON_CAP: usize = 1 << 20;

#[inline(always)]
pub const fn uses_bvar(idx: u32) -> (u32, u32) {
    if idx < 30 {
        (1u32 << idx, 0)
    } else if idx < 61 {
        (HIGH_USE, 1u32 << (idx - 30))
    } else {
        (HIGH_USE, HIGH_USE_HI_OVERFLOW)
    }
}

#[inline(always)]
pub const fn uses_under_binder(body_lo: u32, body_hi: u32) -> (u32, u32) {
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

/// Compact 64-expression paged storage for exact free `BVar(30..60)` bitmasks plus a sticky
/// `>= 61` overflow bit (`HIGH_USE_HI_OVERFLOW`). Only allocated for 64-expression blocks that
/// actually contain a node with free `BVar >= 30` (~9.8% of Mathlib blocks), cutting memory
/// by ~70% vs flat `Vec<u64>` while giving O(1) exact 61-bit free-var masks on 98.7% of nodes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PagedHighUses {
    pub page_idx: Vec<u32>,
    pub data: Vec<u32>,
}

impl PagedHighUses {
    #[inline(always)]
    pub fn get(&self, e: E) -> u32 {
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
    pub fn set(&mut self, e: E, val: u32) {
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

    #[inline(always)]
    pub fn clear_slot(&mut self, e: E) {
        let blk = (e >> 6) as usize;
        let Some(&p) = self.page_idx.get(blk) else {
            return;
        };
        if p != u32::MAX {
            self.data[((p as usize) << 6) | ((e & 63) as usize)] = 0;
        }
    }

    pub fn truncate(&mut self, expr_len: usize) {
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

    pub fn shrink_to_fit(&mut self) {
        self.page_idx.shrink_to_fit();
        self.data.shrink_to_fit();
    }
}

/// Fused 12-byte hot source expression node pairing `(a_tag, b)` with its 32-bit
/// free-variable and open-level `uses` summary.
///
/// Keeping `a_tag` and `b` as independent `u32` fields preserves the two-adjacent-store
/// SLP vectorization seed (`vpmullq`) in `flk-frontend`'s NDJSON app-run decoders; hot
/// `flk-kernel` evaluation unpacks `(a_tag, b)` via crate-local `SrcNodeExt::expr()` so
/// LLVM coalesces reads into a single 64-bit load without cross-crate MIR SROA splitting.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SrcNode {
    pub a_tag: u32,
    pub b: u32,
    pub uses: u32,
}

const _: () = assert!(std::mem::size_of::<SrcNode>() == 12);
const _: () = assert!(std::mem::align_of::<SrcNode>() == 4);

impl SrcNode {
    #[inline(always)]
    pub const fn new(tag: u32, a: u32, b: u32, uses: u32) -> Self {
        Self {
            a_tag: (tag << 28) | (a & A_MASK),
            b,
            uses,
        }
    }

    #[inline(always)]
    pub const fn from_expr(expr: SrcExpr, uses: u32) -> Self {
        Self {
            a_tag: expr.0 as u32,
            b: (expr.0 >> 32) as u32,
            uses,
        }
    }

    #[inline(always)]
    pub const fn tag(self) -> u32 {
        self.a_tag >> 28
    }

    #[inline(always)]
    pub const fn a(self) -> u32 {
        self.a_tag & A_MASK
    }

    #[inline(always)]
    pub const fn b(self) -> u32 {
        self.b
    }
}

/// Compact 8-byte hot source expression node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SrcExpr(pub u64);

const _: () = assert!(std::mem::size_of::<SrcExpr>() == 8);

impl SrcExpr {
    #[inline(always)]
    pub const fn new(tag: u32, a: u32, b: u32) -> Self {
        Self((((tag << 28) | (a & A_MASK)) as u64) | ((b as u64) << 32))
    }

    #[inline(always)]
    pub const fn raw(self) -> u64 {
        self.0
    }

    #[inline(always)]
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    #[inline(always)]
    pub const fn tag(self) -> u32 {
        (self.0 as u32) >> 28
    }

    #[inline(always)]
    pub const fn a(self) -> u32 {
        (self.0 as u32) & A_MASK
    }

    #[inline(always)]
    pub const fn b(self) -> u32 {
        (self.0 >> 32) as u32
    }
}

#[inline(always)]
fn fold32(x: u32, y: u32) -> u32 {
    x.wrapping_mul(0x9e37_79b1).rotate_left(11) ^ y
}

#[inline(always)]
fn mix32(x: u32, y: u32) -> u32 {
    fold32(x, y).wrapping_mul(0x85eb_ca6b)
}

/// Open-addressing index storing `(id << 32) | hash32` per slot (slot `0` = empty,
/// `id == 0` is reserved and never inserted) with backward-shift deletion for O(delta) rollback.
#[derive(Clone, Debug, Default)]
struct SliceIndex {
    entries: Vec<u64>,
    len: usize,
    shift: u32,
    mask: usize,
    grow_at: usize,
}

impl SliceIndex {
    #[cold]
    fn grow(&mut self) {
        let n = (self.entries.len() * 2).max(256);
        let mut dest = vec![0u64; n];
        let shift = n.leading_zeros() + 1 - (usize::BITS - 32);
        let mask = n - 1;
        for &slot in &self.entries {
            if slot == 0 {
                continue;
            }
            let mut j = ((slot as u32) >> shift) as usize;
            while dest[j] != 0 {
                j = (j + 1) & mask;
            }
            dest[j] = slot;
        }
        self.entries = dest;
        self.shift = shift;
        self.mask = mask;
        self.grow_at = if n < 32_768 { n / 2 } else { (n * 3) / 4 };
    }

    #[inline]
    fn lookup(&self, hash: u32, same: impl Fn(usize) -> bool) -> Option<u32> {
        if self.entries.is_empty() {
            return None;
        }
        let mask = self.mask;
        let mut pos = (hash >> self.shift) as usize;
        loop {
            let slot = self.entries[pos];
            if slot == 0 {
                return None;
            }
            if (slot as u32) == hash && same((slot >> 32) as usize) {
                return Some((slot >> 32) as u32);
            }
            pos = (pos + 1) & mask;
        }
    }

    #[inline]
    fn register(&mut self, next_id: usize, hash: u32, same: impl Fn(usize) -> bool) -> Option<u32> {
        if self.len + 1 >= self.grow_at {
            self.grow();
        }
        let mask = self.mask;
        let mut pos = (hash >> self.shift) as usize;
        loop {
            let slot = self.entries[pos];
            if slot == 0 {
                self.entries[pos] = u64::from(hash) | ((next_id as u64) << 32);
                self.len += 1;
                return None;
            }
            if (slot as u32) == hash && same((slot >> 32) as usize) {
                return Some((slot >> 32) as u32);
            }
            pos = (pos + 1) & mask;
        }
    }

    fn remove(&mut self, target_id: usize, hash: u32) {
        if self.entries.is_empty() {
            return;
        }
        let mask = self.mask;
        let shift = self.shift;
        let target = u64::from(hash) | ((target_id as u64) << 32);
        let mut pos = (hash >> shift) as usize;
        loop {
            let slot = self.entries[pos];
            if slot == 0 {
                return;
            }
            if slot == target {
                break;
            }
            pos = (pos + 1) & mask;
        }
        self.len -= 1;
        let mut hole = pos;
        let mut cur = (hole + 1) & mask;
        loop {
            let slot = self.entries[cur];
            if slot == 0 {
                self.entries[hole] = 0;
                return;
            }
            let home = ((slot as u32) >> shift) as usize;
            let dist_cur = cur.wrapping_sub(home) & mask;
            let dist_hole = hole.wrapping_sub(home) & mask;
            if dist_hole < dist_cur {
                self.entries[hole] = slot;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
    }

    fn drop_storage(&mut self) {
        self.entries = Vec::new();
        self.len = 0;
        self.shift = 0;
        self.mask = 0;
        self.grow_at = 0;
    }

    fn clear_and_shrink(&mut self, max_len: usize) {
        self.len = 0;
        if self.entries.len() > max_len {
            self.entries = Vec::new();
            self.shift = 0;
            self.mask = 0;
            self.grow_at = 0;
        } else {
            self.entries.fill(0);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListsCheckpoint {
    pub items_len: usize,
    pub spans_len: usize,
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
#[derive(Clone, Debug, Default)]
pub struct Lists {
    pub items: Vec<u32>,
    pub spans: Vec<(u32, u32)>,
    pub singletons: Vec<u32>,
    index: SliceIndex,
    pair_cache: Option<Box<[PairBucket2; PAIR_CACHE_LEN]>>,
}

impl Lists {
    pub fn new() -> Self {
        let mut s = Self::default();
        s.spans.push((0, 0));
        s
    }

    pub fn with_singletons(count: usize) -> Self {
        let mut s = Self::new();
        s.ensure_singletons(count);
        s
    }

    #[inline]
    #[cold]
    pub fn ensure_singletons(&mut self, count: usize) {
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
    pub fn len_of(&self, id: List) -> usize {
        if id == 0 {
            0
        } else if (id & SINGLETON_BIT) != 0 {
            1
        } else {
            self.spans[id as usize].1 as usize
        }
    }

    #[inline(always)]
    pub fn get(&self, id: List) -> &[u32] {
        if (id & SINGLETON_BIT) != 0 {
            let x = (id & !SINGLETON_BIT) as usize;
            return &self.singletons[x..x + 1];
        }
        let (start, len) = self.spans[id as usize];
        let s = start as usize;
        &self.items[s..s + len as usize]
    }

    #[inline]
    pub fn try_get(&self, id: List) -> Option<&[u32]> {
        if (id & SINGLETON_BIT) != 0 {
            let x = (id & !SINGLETON_BIT) as usize;
            return self.singletons.get(x..x + 1);
        }
        let &(start, len) = self.spans.get(id as usize)?;
        let s = start as usize;
        let e = s.checked_add(len as usize)?;
        self.items.get(s..e)
    }

    #[inline]
    fn hash_slice(slice: &[u32]) -> u32 {
        let mut h = slice.len() as u32;
        for &x in slice {
            h = fold32(h, x);
        }
        mix32(h, slice.len() as u32)
    }

    #[inline(always)]
    pub fn intern_singleton(&mut self, l0: u32) -> List {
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

    #[inline(always)]
    pub fn intern_pair(&mut self, l0: u32, l1: u32) -> List {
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
        self.intern_pair_miss(l0, l1, key, idx)
    }

    #[cold]
    #[inline(never)]
    fn intern_pair_miss(&mut self, l0: u32, l1: u32, key: u64, idx: usize) -> List {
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
    pub fn intern(&mut self, slice: &[u32]) -> List {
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
        assert!(
            next_id < (SINGLETON_BIT as usize),
            "Lists span ID space exhausted (>= 2^31)"
        );
        let start = u32::try_from(self.items.len()).expect("Lists item overflow");
        let len = u32::try_from(slice.len()).expect("Lists slice overflow");
        self.items.extend_from_slice(slice);
        self.spans.push((start, len));
        next_id as List
    }

    /// Fallible bounded variant of [`Self::intern_singleton`] for untrusted deserializers.
    #[inline(always)]
    pub fn try_intern_singleton_bounded(
        &mut self,
        l0: u32,
        max_items: usize,
    ) -> Result<List, &'static str> {
        let x = l0 as usize;
        if x < SINGLETON_CAP {
            if x >= self.singletons.len() {
                self.ensure_singletons(x + 1);
            }
            return Ok(SINGLETON_BIT | l0);
        }
        self.try_intern_bounded(&[l0], max_items)
    }

    /// Fallible bounded variant of [`Self::intern_pair`] for untrusted deserializers.
    #[inline(always)]
    pub fn try_intern_pair_bounded(
        &mut self,
        l0: u32,
        l1: u32,
        max_items: usize,
    ) -> Result<List, &'static str> {
        let key = (u64::from(l0) << 32) | u64::from(l1);
        let idx = (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - PAIR_CACHE_BITS)) as usize;
        if let Some(cache) = self.pair_cache.as_deref() {
            let bkt = &cache[idx];
            if bkt.v0 != 0 && bkt.k0 == key {
                return Ok(bkt.v0);
            }
            if bkt.v1 != 0 && bkt.k1 == key {
                return Ok(bkt.v1);
            }
        }
        self.try_intern_pair_bounded_miss(l0, l1, key, idx, max_items)
    }

    #[cold]
    #[inline(never)]
    fn try_intern_pair_bounded_miss(
        &mut self,
        l0: u32,
        l1: u32,
        key: u64,
        idx: usize,
        max_items: usize,
    ) -> Result<List, &'static str> {
        let id = self.try_intern_bounded(&[l0, l1], max_items)?;
        let cache = self.pair_cache.get_or_insert_with(Self::alloc_pair_cache);
        let bkt = &mut cache[idx];
        if bkt.v0 != 0 {
            bkt.k1 = bkt.k0;
            bkt.v1 = bkt.v0;
        }
        bkt.k0 = key;
        bkt.v0 = id;
        Ok(id)
    }

    /// Fallible bounded variant of [`Self::intern`] for untrusted deserializers (e.g. `.flksnap`).
    /// Validates `max_items`, `u32::MAX` item offset/length, and `SINGLETON_BIT` span capacity
    /// BEFORE mutating `items`, `spans`, or `index`.
    #[inline]
    pub fn try_intern_bounded(
        &mut self,
        slice: &[u32],
        max_items: usize,
    ) -> Result<List, &'static str> {
        if slice.is_empty() {
            return Ok(0);
        }
        if slice.len() == 1 && (slice[0] as usize) < SINGLETON_CAP {
            let x = slice[0] as usize;
            if x >= self.singletons.len() {
                self.ensure_singletons(x + 1);
            }
            return Ok(SINGLETON_BIT | slice[0]);
        }
        let hash = Self::hash_slice(slice);
        let items = &self.items;
        let spans = &self.spans;
        if let Some(existing) = self.index.lookup(hash, |id| {
            let (st, ln) = spans[id];
            &items[st as usize..][..ln as usize] == slice
        }) {
            return Ok(existing);
        }
        let next_id = self.spans.len();
        if next_id >= (SINGLETON_BIT as usize) {
            return Err("Lists span ID space exhausted (>= 2^31)");
        }
        let new_items_len = self
            .items
            .len()
            .checked_add(slice.len())
            .ok_or("Lists item overflow")?;
        if new_items_len > max_items {
            return Err("Lists item limit exceeded");
        }
        let start = u32::try_from(self.items.len()).map_err(|_| "Lists item overflow")?;
        let len = u32::try_from(slice.len()).map_err(|_| "Lists slice overflow")?;
        self.items
            .try_reserve(slice.len())
            .map_err(|_| "Lists items allocation failed")?;
        self.spans
            .try_reserve(1)
            .map_err(|_| "Lists spans allocation failed")?;
        let items = &self.items;
        let spans = &self.spans;
        if let Some(existing) = self.index.register(next_id, hash, |id| {
            let (st, ln) = spans[id];
            &items[st as usize..][..ln as usize] == slice
        }) {
            return Ok(existing);
        }
        self.items.extend_from_slice(slice);
        self.spans.push((start, len));
        Ok(next_id as List)
    }

    #[inline]
    pub fn checkpoint(&self) -> ListsCheckpoint {
        ListsCheckpoint {
            items_len: self.items.len(),
            spans_len: self.spans.len(),
        }
    }

    pub fn assert_checkpoint_valid(&self, ckpt: ListsCheckpoint) {
        assert!(
            ckpt.items_len <= self.items.len(),
            "ListsCheckpoint items_len ({}) > len ({})",
            ckpt.items_len,
            self.items.len()
        );
        assert!(
            ckpt.spans_len >= 1 && ckpt.spans_len <= self.spans.len(),
            "ListsCheckpoint spans_len ({}) out of bounds (1..={})",
            ckpt.spans_len,
            self.spans.len()
        );
    }

    /// O(delta_lists) rollback using backward-shift deletion on `SliceIndex`.
    pub fn rollback(&mut self, ckpt: ListsCheckpoint) {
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
    pub fn freeze(&mut self) {
        self.index.drop_storage();
        self.pair_cache = None;
        self.items.shrink_to_fit();
        self.spans.shrink_to_fit();
    }

    pub fn shrink_excess_capacity(&mut self) {
        #[inline]
        fn shrink_vec<T>(v: &mut Vec<T>) {
            let slack = (v.len() / 8).max(1024);
            if v.capacity() > v.len().saturating_add(slack) {
                v.shrink_to_fit();
            }
        }
        shrink_vec(&mut self.items);
        shrink_vec(&mut self.spans);
    }

    /// Clear all interned lists in-place while preserving moderate reusable capacity.
    pub fn clear(&mut self) {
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

/// Exact watermarks for O(delta) rollback of [`ExprStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExprStoreCheckpoint {
    pub nodes_len: usize,
    pub lets_len: usize,
    pub projs_len: usize,
    pub nat64s_len: usize,
    pub lists: ListsCheckpoint,
}

/// Unified rollback-capable hot expression storage shared by `GlobalArena` and `DirectProgram`.
#[derive(Clone, Debug)]
pub struct ExprStore {
    pub nodes: Vec<SrcNode>,
    pub uses_hi: PagedHighUses,
    pub lets: Vec<(E, E)>,
    pub projs: Vec<(Name, u32)>,
    pub nat64s: Vec<u64>,
    pub lists: Lists,
}

impl PartialEq for Lists {
    fn eq(&self, other: &Self) -> bool {
        self.items == other.items && self.spans == other.spans
    }
}

impl Eq for Lists {}

impl PartialEq for ExprStore {
    fn eq(&self, other: &Self) -> bool {
        if self.nodes != other.nodes
            || self.lets != other.lets
            || self.projs != other.projs
            || self.nat64s != other.nat64s
            || self.lists != other.lists
        {
            return false;
        }
        for (i, node) in self.nodes.iter().enumerate() {
            if (node.uses & HIGH_USE) != 0
                && self.uses_hi.get(i as u32) != other.uses_hi.get(i as u32)
            {
                return false;
            }
        }
        true
    }
}

impl Eq for ExprStore {}

impl Default for ExprStore {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl ExprStore {
    #[inline]
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            uses_hi: PagedHighUses::default(),
            lets: Vec::new(),
            projs: Vec::new(),
            nat64s: Vec::new(),
            lists: Lists::new(),
        }
    }

    pub fn with_capacity(exprs_cap: usize, levels_cap: usize) -> Self {
        Self {
            nodes: Vec::with_capacity(exprs_cap),
            uses_hi: PagedHighUses::default(),
            lets: Vec::new(),
            projs: Vec::new(),
            nat64s: Vec::new(),
            lists: Lists::with_singletons(levels_cap),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Exact `loose_bvar_range` up to `u16::MAX` (sticky saturation at `u16::MAX`, matching
    /// Lean 4 / `ExprHot` semantics). O(1) for `<= 61` free BVars; iterative memoized fallback
    /// only for the rare `<0.01%` subtrees carrying `HIGH_USE_HI_OVERFLOW` (`BVar >= 61`).
    #[inline(always)]
    pub fn loose_bvar_range(&self, e: E) -> u16 {
        let u = self.nodes[e as usize].uses;
        if (u & BVAR_MASK) == 0 {
            return 0;
        }
        if (u & HIGH_USE) == 0 {
            let low = u & LOW_USE_MASK;
            return (u32::BITS - low.leading_zeros()) as u16;
        }
        let hi = self.uses_hi.get(e);
        if (hi & HIGH_USE_HI_OVERFLOW) == 0 {
            if hi == 0 {
                let low = u & LOW_USE_MASK;
                if low == 0 {
                    0
                } else {
                    (u32::BITS - low.leading_zeros()) as u16
                }
            } else {
                (30 + (u32::BITS - hi.leading_zeros())) as u16
            }
        } else {
            self.exact_loose_bvar_range_slow(e)
        }
    }

    #[cold]
    #[inline(never)]
    fn exact_loose_bvar_range_slow(&self, root: E) -> u16 {
        #[inline(always)]
        fn dec_u16(r: u16) -> u16 {
            if r == 0 || r == u16::MAX {
                r
            } else {
                r - 1
            }
        }
        let mut memo: rustc_hash::FxHashMap<E, u16> = rustc_hash::FxHashMap::default();
        let mut visiting: rustc_hash::FxHashSet<E> = rustc_hash::FxHashSet::default();
        let mut stack: Vec<(E, bool)> = vec![(root, false)];
        while let Some((id, post)) = stack.pop() {
            if memo.contains_key(&id) {
                continue;
            }
            let Some(&node) = self.nodes.get(id as usize) else {
                memo.insert(id, u16::MAX);
                continue;
            };
            let u = node.uses;
            if (u & BVAR_MASK) == 0 {
                memo.insert(id, 0);
                continue;
            }
            if (u & HIGH_USE) == 0 {
                let low = u & LOW_USE_MASK;
                memo.insert(id, (u32::BITS - low.leading_zeros()) as u16);
                continue;
            }
            let hi = self.uses_hi.get(id);
            if (hi & HIGH_USE_HI_OVERFLOW) == 0 {
                let r = if hi == 0 {
                    let low = u & LOW_USE_MASK;
                    if low == 0 {
                        0
                    } else {
                        (u32::BITS - low.leading_zeros()) as u16
                    }
                } else {
                    (30 + (u32::BITS - hi.leading_zeros())) as u16
                };
                memo.insert(id, r);
                continue;
            }
            if !post {
                if !visiting.insert(id) {
                    // Guard against forged cyclic expression graphs.
                    memo.insert(id, u16::MAX);
                    continue;
                }
                match node.tag() {
                    TAG_BVAR => {
                        visiting.remove(&id);
                        memo.insert(id, node.b().saturating_add(1).min(u16::MAX as u32) as u16);
                    }
                    TAG_APP | TAG_LAM | TAG_PI => {
                        stack.push((id, true));
                        stack.push((node.b(), false));
                        stack.push((node.a(), false));
                    }
                    TAG_LET => {
                        if let Some(&(ty, val)) = self.lets.get(node.a() as usize) {
                            stack.push((id, true));
                            stack.push((node.b(), false));
                            stack.push((val, false));
                            stack.push((ty, false));
                        } else {
                            visiting.remove(&id);
                            memo.insert(id, u16::MAX);
                        }
                    }
                    TAG_PROJ => {
                        stack.push((id, true));
                        stack.push((node.b(), false));
                    }
                    _ => {
                        visiting.remove(&id);
                        memo.insert(id, 0);
                    }
                }
            } else {
                visiting.remove(&id);
                let get = |c: E| memo.get(&c).copied().unwrap_or(u16::MAX);
                let r = match node.tag() {
                    TAG_APP => get(node.a()).max(get(node.b())),
                    TAG_LAM | TAG_PI => get(node.a()).max(dec_u16(get(node.b()))),
                    TAG_LET => {
                        let (ty, val) = self.lets[node.a() as usize];
                        get(ty).max(get(val)).max(dec_u16(get(node.b())))
                    }
                    TAG_PROJ => get(node.b()),
                    _ => 0,
                };
                memo.insert(id, r);
            }
        }
        memo.get(&root).copied().unwrap_or(u16::MAX)
    }

    /// Exact (non-saturating `u32`) check for whether `root` contains any loose `BVar`.
    /// O(1) when `HIGH_USE_HI_OVERFLOW` is clear; iterative memoized DFS otherwise (handles
    /// terms with `> 65535` nested binders where `u16::MAX` sticky saturation would false-positive).
    pub fn has_loose_bvar_exact(&self, root: E) -> bool {
        let Some(&rnode) = self.nodes.get(root as usize) else {
            return true;
        };
        let ru = rnode.uses;
        if (ru & BVAR_MASK) == 0 {
            return false;
        }
        if (ru & HIGH_USE) == 0 {
            return true;
        }
        let rhi = self.uses_hi.get(root);
        if (rhi & HIGH_USE_HI_OVERFLOW) == 0 {
            return (ru & LOW_USE_MASK) != 0 || rhi != 0;
        }
        let mut memo: rustc_hash::FxHashMap<E, u32> = rustc_hash::FxHashMap::default();
        let mut visiting: rustc_hash::FxHashSet<E> = rustc_hash::FxHashSet::default();
        let mut stack: Vec<(E, bool)> = vec![(root, false)];
        while let Some((id, post)) = stack.pop() {
            if memo.contains_key(&id) {
                continue;
            }
            let Some(&node) = self.nodes.get(id as usize) else {
                memo.insert(id, u32::MAX);
                continue;
            };
            let u = node.uses;
            if (u & BVAR_MASK) == 0 {
                memo.insert(id, 0);
                continue;
            }
            if (u & HIGH_USE) == 0 {
                let low = u & LOW_USE_MASK;
                memo.insert(id, u32::BITS - low.leading_zeros());
                continue;
            }
            let hi = self.uses_hi.get(id);
            if (hi & HIGH_USE_HI_OVERFLOW) == 0 {
                let r = if hi == 0 {
                    let low = u & LOW_USE_MASK;
                    if low == 0 {
                        0
                    } else {
                        u32::BITS - low.leading_zeros()
                    }
                } else {
                    30 + (u32::BITS - hi.leading_zeros())
                };
                memo.insert(id, r);
                continue;
            }
            if !post {
                if !visiting.insert(id) {
                    memo.insert(id, u32::MAX);
                    continue;
                }
                match node.tag() {
                    TAG_BVAR => {
                        visiting.remove(&id);
                        memo.insert(id, node.b().saturating_add(1));
                    }
                    TAG_APP | TAG_LAM | TAG_PI => {
                        stack.push((id, true));
                        stack.push((node.b(), false));
                        stack.push((node.a(), false));
                    }
                    TAG_LET => {
                        if let Some(&(ty, val)) = self.lets.get(node.a() as usize) {
                            stack.push((id, true));
                            stack.push((node.b(), false));
                            stack.push((val, false));
                            stack.push((ty, false));
                        } else {
                            visiting.remove(&id);
                            memo.insert(id, u32::MAX);
                        }
                    }
                    TAG_PROJ => {
                        stack.push((id, true));
                        stack.push((node.b(), false));
                    }
                    _ => {
                        visiting.remove(&id);
                        memo.insert(id, 0);
                    }
                }
            } else {
                visiting.remove(&id);
                let get = |c: E| memo.get(&c).copied().unwrap_or(u32::MAX);
                let r = match node.tag() {
                    TAG_APP => get(node.a()).max(get(node.b())),
                    TAG_LAM | TAG_PI => get(node.a()).max(get(node.b()).saturating_sub(1)),
                    TAG_LET => {
                        let (ty, val) = self.lets[node.a() as usize];
                        get(ty).max(get(val)).max(get(node.b()).saturating_sub(1))
                    }
                    TAG_PROJ => get(node.b()),
                    _ => 0,
                };
                memo.insert(id, r);
            }
        }
        memo.get(&root).copied().unwrap_or(u32::MAX) != 0
    }

    /// Compute exact 16-bit legacy `expr_uses` bitmask for `FLKSNAP v2` wire serialization.
    #[inline(always)]
    pub fn legacy_uses_u16(&self, e: E) -> u16 {
        let u = self.nodes[e as usize].uses;
        let low14 = (u & ((1u32 << 14) - 1)) as u16;
        let high14 = if (u & (BVAR_MASK & !((1u32 << 14) - 1))) != 0 {
            1u16 << 14
        } else {
            0
        };
        let open = if (u & OPEN_LEVELS) != 0 {
            1u16 << 15
        } else {
            0
        };
        low14 | high14 | open
    }

    #[inline]
    pub fn checkpoint(&self) -> ExprStoreCheckpoint {
        ExprStoreCheckpoint {
            nodes_len: self.nodes.len(),
            lets_len: self.lets.len(),
            projs_len: self.projs.len(),
            nat64s_len: self.nat64s.len(),
            lists: self.lists.checkpoint(),
        }
    }

    pub fn assert_checkpoint_valid(&self, ckpt: ExprStoreCheckpoint) {
        assert!(ckpt.nodes_len <= self.nodes.len());
        assert!(ckpt.lets_len <= self.lets.len());
        assert!(ckpt.projs_len <= self.projs.len());
        assert!(ckpt.nat64s_len <= self.nat64s.len());
        self.lists.assert_checkpoint_valid(ckpt.lists);
    }

    pub fn rollback(&mut self, ckpt: ExprStoreCheckpoint) {
        #[inline]
        fn shrink_tail<T>(v: &mut Vec<T>, max_slack: usize, target_slack: usize) {
            let len = v.len();
            if v.capacity() > len.saturating_add(len / 2).saturating_add(max_slack) {
                v.shrink_to(len.saturating_add(len / 4).saturating_add(target_slack));
            }
        }

        self.nodes.truncate(ckpt.nodes_len);
        shrink_tail(&mut self.nodes, 65_536, 16_384);
        self.uses_hi.truncate(ckpt.nodes_len);
        self.lets.truncate(ckpt.lets_len);
        shrink_tail(&mut self.lets, 16_384, 4_096);
        self.projs.truncate(ckpt.projs_len);
        shrink_tail(&mut self.projs, 16_384, 4_096);
        self.nat64s.truncate(ckpt.nat64s_len);
        shrink_tail(&mut self.nat64s, 4_096, 1_024);
        self.lists.rollback(ckpt.lists);
    }

    pub fn freeze(&mut self) {
        self.lists.freeze();
        self.uses_hi.shrink_to_fit();
        self.lets.shrink_to_fit();
        self.projs.shrink_to_fit();
        self.nat64s.shrink_to_fit();
    }

    pub fn shrink_excess_capacity(&mut self) {
        #[inline]
        fn shrink_vec<T>(v: &mut Vec<T>) {
            let slack = (v.len() / 8).max(1024);
            if v.capacity() > v.len().saturating_add(slack) {
                v.shrink_to_fit();
            }
        }
        shrink_vec(&mut self.nodes);
        self.uses_hi.shrink_to_fit();
        shrink_vec(&mut self.lets);
        shrink_vec(&mut self.projs);
        shrink_vec(&mut self.nat64s);
        self.lists.shrink_excess_capacity();
    }
}
