//! Compact hash tables for one bounded-lifetime worker `Heap`.
//!
//! All hash fingerprints are lookup hints only; every hit checks full key equality.

use super::{Val, V};

pub(crate) trait Fingerprint: Eq {
    fn fingerprint(self) -> u32;
}

#[inline(always)]
pub(crate) fn fold(x: u32, y: u32) -> u32 {
    x.wrapping_mul(0x9e37_79b1).rotate_left(11) ^ y
}

#[inline(always)]
pub(crate) fn mix(x: u32, y: u32) -> u32 {
    fold(x, y).wrapping_mul(0x85eb_ca6b)
}

impl Fingerprint for Val {
    #[inline(always)]
    fn fingerprint(self) -> u32 {
        let (x, y) = match self {
            Val::App(..) => unreachable!("App nodes are interned via Check::reg"),
            Val::Pi(d, s) => (fold(d, s.0) ^ 0x172d_7111, s.1),
            Val::Lam(d, s) => (fold(d, s.0) ^ 0x537a_dc47, s.1),
            Val::Let(d, v, b) => (fold(d, v) ^ 0xed4e_7789, b),
            Val::Proj(n, i, v) => (fold(n, i) ^ 0xfb77_836d, v),
            Val::Const(n, l) => (n ^ 0x615b_e7ab, l),
            Val::Local(i, t) => (i ^ 0x3972_5e09, t),
            Val::Small(n) => (((n >> 32) as u32) ^ 0x1423_3e5d, n as u32),
            Val::Big(i) => (2, i),
            Val::Str(i) => (3, i),
            Val::Sort(u) => (4, u),
            Val::Bytes(i) => (5, i),
        };
        mix(x, y)
    }
}

/// Open-addressing index storing `(id << 32) | hash32` per slot so resizing
/// never revisits the backing value vector. Slot value `0` denotes empty
/// (value ID `0` is reserved and never inserted).
#[derive(Default)]
pub(crate) struct Index {
    entries: Vec<u64>,
    len: usize,
    shift: u32,
}

impl Index {
    pub(crate) fn with_capacity(expected_items: usize) -> Self {
        if expected_items == 0 {
            return Self::default();
        }
        let min_slots = (expected_items.saturating_mul(4) / 3)
            .saturating_add(1)
            .max(64);
        let Some(cap) = min_slots.checked_next_power_of_two() else {
            return Self::default();
        };
        let mut entries = Vec::new();
        if entries.try_reserve_exact(cap).is_err() {
            return Self::default();
        }
        entries.resize(cap, 0);
        let shift = cap.leading_zeros() + 1 - (usize::BITS - 32);
        Self {
            entries,
            len: 0,
            shift,
        }
    }

    #[cold]
    fn grow_with_min(&mut self, min_n: usize) {
        let n = (self.entries.len() * 2).max(min_n);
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
    }

    #[cold]
    fn grow(&mut self) {
        self.grow_with_min(16_384);
    }

    pub(crate) fn clear_and_shrink(&mut self, max_len: usize) {
        self.len = 0;
        if self.entries.len() > max_len {
            self.entries = Vec::new();
            self.shift = 0;
        } else {
            self.entries.fill(0);
        }
    }

    #[inline]
    pub(crate) fn is_empty_storage(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn drop_storage(&mut self) {
        self.entries = Vec::new();
        self.len = 0;
        self.shift = 0;
    }

    #[inline(always)]
    pub(crate) fn lookup(&self, hash: u32, same: impl Fn(usize) -> bool) -> Option<u32> {
        let cap = self.entries.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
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
    pub(crate) fn register(
        &mut self,
        next_id: usize,
        hash: u32,
        same: impl Fn(usize) -> bool,
    ) -> Option<u32> {
        if (self.len + 1) * 4 >= self.entries.len() * 3 {
            self.grow();
        }
        let mask = self.entries.len() - 1;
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

    #[inline(always)]
    pub(crate) fn register_small(
        &mut self,
        next_id: usize,
        hash: u32,
        same: impl Fn(usize) -> bool,
    ) -> Option<u32> {
        if (self.len + 1) * 4 >= self.entries.len() * 3 {
            self.grow_with_min(64);
        }
        let mask = self.entries.len() - 1;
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

    /// O(probe) backward-shift deletion for `(id, hash)` without rebuilding the table.
    pub(crate) fn remove(&mut self, id: usize, hash: u32) {
        if self.entries.is_empty() {
            return;
        }
        let target = u64::from(hash) | ((id as u64) << 32);
        let mask = self.entries.len() - 1;
        let mut pos = (hash >> self.shift) as usize;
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
        self.len = self.len.saturating_sub(1);
        let mut hole = pos;
        let mut cur = (hole + 1) & mask;
        loop {
            let slot = self.entries[cur];
            if slot == 0 {
                self.entries[hole] = 0;
                return;
            }
            let home = ((slot as u32) >> self.shift) as usize;
            let dist_cur = cur.wrapping_sub(home) & mask;
            let dist_hole = hole.wrapping_sub(home) & mask;
            if dist_hole < dist_cur {
                self.entries[hole] = slot;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }
    }
}

/// Dense open-addressing index for append-only tables without deletion or skipped IDs
/// (used exclusively by `Heap::ids`, where `val` IDs are strictly dense `1..val.len()`).
/// Keeps `Index` (with `len` tracking and `remove()`) strictly separated for sparse callers
/// like `Heap::eids`.
#[derive(Default)]
pub(crate) struct DenseIndex {
    entries: Vec<u64>,
    shift: u32,
}

impl DenseIndex {
    #[cold]
    fn grow(&mut self) {
        let n = (self.entries.len() * 2).max(2_048);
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
    }

    pub(crate) fn clear_and_shrink(&mut self, max_len: usize) {
        if self.entries.len() > max_len {
            self.entries = Vec::new();
            self.shift = 0;
        } else {
            self.entries.fill(0);
        }
    }

    #[inline]
    pub(crate) fn insert<T: Fingerprint + Copy>(&mut self, keys: &[T], k: T) -> Option<u32> {
        self.register(keys.len(), k.fingerprint(), |id| keys[id] == k)
    }

    #[inline]
    pub(crate) fn register(
        &mut self,
        next_id: usize,
        hash: u32,
        same: impl Fn(usize) -> bool,
    ) -> Option<u32> {
        if next_id * 4 >= self.entries.len() * 3 {
            self.grow();
        }
        let mask = self.entries.len() - 1;
        let mut pos = (hash >> self.shift) as usize;
        loop {
            let slot = self.entries[pos];
            if slot == 0 {
                self.entries[pos] = u64::from(hash) | ((next_id as u64) << 32);
                return None;
            }
            if (slot as u32) == hash && same((slot >> 32) as usize) {
                return Some((slot >> 32) as u32);
            }
            pos = (pos + 1) & mask;
        }
    }
}

/// Packed 24-byte 2-way `ValueCache` bucket (zero alignment padding vs 16B `(u64, V)`).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ValueBucket2 {
    k0: u64,
    k1: u64,
    v0: V,
    v1: V,
}

const _: () = assert!(std::mem::size_of::<ValueBucket2>() == 24);

/// Fixed-size 2-way set-associative evaluation cache `(src_expr, env_key) -> V`.
/// Packs a 5-bit non-zero generation (`1..=31`, bits 59..64), 28-bit `src_expr`
/// (`< MAX_28BIT`, bits 31..59), and 31-bit `env_key` (`< ABS`, bits 0..31) into
/// a single `u64` key per way. `1 << 18` 2-way buckets = `524,288` entries in `6.0 MiB`
/// on native targets (`1 << 17` = `262,144` entries in `3.0 MiB` on `wasm32`), keeping
/// multi-worker random-access tables L3-resident while doubling entry capacity vs 1-way.
pub(crate) struct ValueCache {
    buckets: Box<[ValueBucket2; 1 << Self::BITS]>,
    gen_tag: u64,
    dirty: bool,
}

impl Default for ValueCache {
    fn default() -> Self {
        Self {
            buckets: vec![ValueBucket2::default(); 1 << Self::BITS]
                .into_boxed_slice()
                .try_into()
                .expect("fixed ValueCache bucket count"),
            gen_tag: Self::GEN_STEP,
            dirty: false,
        }
    }
}

impl ValueCache {
    #[cfg(not(target_arch = "wasm32"))]
    const BITS: u32 = 18;
    #[cfg(target_arch = "wasm32")]
    const BITS: u32 = 17;
    const GEN_SHIFT: u32 = 59;
    const GEN_STEP: u64 = 1u64 << Self::GEN_SHIFT;
    const MAX_A: u32 = 1 << 28;
    const MAX_B: u32 = 1 << 31;

    #[inline(always)]
    fn pos(key: u64) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - Self::BITS)) as usize
    }

    #[inline(always)]
    pub(crate) fn get_opt(&self, a: u32, b: u32) -> Option<V> {
        debug_assert!(a < Self::MAX_A && b < Self::MAX_B);
        let key = self.gen_tag | ((a as u64) << 31) | (b as u64);
        let bkt = &self.buckets[Self::pos(key)];
        if bkt.k0 == key {
            Some(bkt.v0)
        } else if bkt.k1 == key {
            Some(bkt.v1)
        } else {
            None
        }
    }

    #[inline(always)]
    pub(crate) fn get(&self, a: u32, b: u32) -> V {
        self.get_opt(a, b).unwrap_or(0)
    }

    #[inline(always)]
    pub(crate) fn put(&mut self, a: u32, b: u32, v: V) {
        debug_assert!(a < Self::MAX_A && b < Self::MAX_B);
        self.dirty = true;
        let key = self.gen_tag | ((a as u64) << 31) | (b as u64);
        let bkt = &mut self.buckets[Self::pos(key)];
        if bkt.k0 != key {
            bkt.k1 = bkt.k0;
            bkt.v1 = bkt.v0;
            bkt.k0 = key;
        }
        bkt.v0 = v;
    }

    #[cfg(any(test, feature = "verify-caches"))]
    #[cold]
    #[inline(never)]
    pub(crate) fn take_slot(&mut self, a: u32, b: u32) -> (usize, ValueBucket2) {
        debug_assert!(a < Self::MAX_A && b < Self::MAX_B);
        let key = self.gen_tag | ((a as u64) << 31) | (b as u64);
        let idx = Self::pos(key);
        let prev = self.buckets[idx];
        self.buckets[idx] = ValueBucket2::default();
        (idx, prev)
    }

    #[cfg(any(test, feature = "verify-caches"))]
    #[cold]
    #[inline(never)]
    pub(crate) fn restore_slot(&mut self, idx: usize, prev: ValueBucket2) {
        self.buckets[idx] = prev;
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        if !self.dirty {
            return;
        }
        self.dirty = false;
        self.gen_tag = self.gen_tag.wrapping_add(Self::GEN_STEP);
        if self.gen_tag == 0 {
            self.buckets.fill(ValueBucket2::default());
            self.gen_tag = Self::GEN_STEP;
        }
    }
}

/// Fixed-size direct-mapped definitional-equality cache `(a, b) -> bool`.
///
/// Layout: `262_144` slots (`1 << 18`) × 8 bytes = 2 MiB fixed, allocated lazily on
/// first `put` so short-lived or fresh `Heap` instances pay 0 bytes.
///
/// Each 64-bit slot packs:
/// - bits `53..64` (11 bits): non-zero generation tag (`1..=2047`) for O(1) `clear()`
/// - bits `27..53` (26 bits): `lo = min(a, b)` (`< 1 << 26 = 67M`, > 4× `MAX_HEAP_VALS`)
/// - bits `1..27`  (26 bits): `hi = max(a, b)`
/// - bit  `0`      (1 bit):   cached `bool` result
pub(crate) struct EqCache {
    slots: Vec<u64>,
    shift: u32,
    bits: u32,
    gen_tag: u64,
    dirty: bool,
}

impl Default for EqCache {
    fn default() -> Self {
        Self::with_bits(Self::DEFAULT_BITS)
    }
}

impl EqCache {
    pub(crate) const DEFAULT_BITS: u32 = 18;
    #[cfg(test)]
    const SLOTS: usize = 1 << Self::DEFAULT_BITS;
    const GEN_SHIFT: u32 = 53;
    const GEN_STEP: u64 = 1u64 << Self::GEN_SHIFT;
    pub(crate) const MAX_VAL: u32 = 1 << 26;
    const VAL_OOB_MASK: u32 = !(Self::MAX_VAL - 1);

    pub(crate) fn with_bits(bits: u32) -> Self {
        let bits = bits.clamp(12, 22);
        Self {
            slots: Vec::new(),
            shift: 64 - bits,
            bits,
            gen_tag: Self::GEN_STEP,
            dirty: false,
        }
    }

    #[inline(always)]
    fn pos(&self, key_bits: u64) -> usize {
        ((key_bits ^ (key_bits >> 26)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> self.shift) as usize
    }

    #[cold]
    fn allocate(&mut self) {
        self.slots = vec![0u64; 1usize << self.bits];
    }

    #[inline(always)]
    pub(crate) fn get(&self, a: V, b: V) -> Option<bool> {
        if !self.dirty || ((a | b) & Self::VAL_OOB_MASK) != 0 {
            return None;
        }
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let key_bits = (u64::from(lo) << 27) | (u64::from(hi) << 1);
        let tag = self.gen_tag | key_bits;
        let slot = self.slots[self.pos(key_bits)];
        if (slot & !1) == tag {
            Some((slot & 1) != 0)
        } else {
            None
        }
    }

    #[inline(always)]
    pub(crate) fn put(&mut self, a: V, b: V, res: bool) {
        if ((a | b) & Self::VAL_OOB_MASK) != 0 {
            return;
        }
        if self.slots.is_empty() {
            self.allocate();
        }
        self.dirty = true;
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let key_bits = (u64::from(lo) << 27) | (u64::from(hi) << 1);
        let entry = self.gen_tag | key_bits | u64::from(res);
        let idx = self.pos(key_bits);
        self.slots[idx] = entry;
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        if !self.dirty {
            return;
        }
        self.dirty = false;
        self.gen_tag = self.gen_tag.wrapping_add(Self::GEN_STEP);
        if self.gen_tag == 0 {
            self.slots.fill(0);
            self.gen_tag = Self::GEN_STEP;
        }
    }

    #[cfg(test)]
    pub(crate) fn capacity_slots(&self) -> usize {
        self.slots.capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_sparse_next_id_does_not_bloat_table_and_tracks_len() {
        let mut idx = Index::default();
        // Simulate `Heap::eids` where `env.len()` jumps due to skipped root/pad bindings.
        for k in 0..32usize {
            let sparse_id = (k + 1) * 100_000;
            let hash = fold(sparse_id as u32, 7);
            assert_eq!(idx.register(sparse_id, hash, |_| false), None);
        }
        assert_eq!(idx.len, 32);
        assert_eq!(
            idx.entries.len(),
            16_384,
            "sparse next_id must not trigger spurious grow() rehashes (got {})",
            idx.entries.len()
        );
        // Removing an entry keeps `len` accurate.
        let id0 = 100_000usize;
        idx.remove(id0, fold(id0 as u32, 7));
        assert_eq!(idx.len, 31);
    }

    #[test]
    fn value_cache_o1_clear_and_generation_wraparound() {
        let mut cache = ValueCache::default();
        assert_eq!(cache.get(0, 0), 0);
        // Empty clear is a no-op and preserves generation.
        let gen0 = cache.gen_tag;
        cache.clear();
        assert_eq!(cache.gen_tag, gen0);

        cache.put(0, 0, 42);
        cache.put(7, 9, 123);
        assert_eq!(cache.get(0, 0), 42);
        assert_eq!(cache.get(7, 9), 123);
        assert!(cache.dirty);

        // O(1) generation-bumped clear invalidates prior entries without touching slots.
        cache.clear();
        assert!(!cache.dirty);
        assert_eq!(cache.get(0, 0), 0);
        assert_eq!(cache.get(7, 9), 0);

        // Cycle through all remaining 30 non-zero generations to verify wraparound zeroing.
        for i in 1..=31u32 {
            cache.put(5, 6, 70 + i);
            assert_eq!(cache.get(5, 6), 70 + i);
            cache.clear();
            assert_eq!(cache.get(5, 6), 0);
        }
        assert_eq!(cache.gen_tag, ValueCache::GEN_STEP * 2);

        // Repeated puts keep `dirty == true` with zero counter overflow risk (including 32-bit wasm32).
        cache.put(9, 10, 55);
        assert!(cache.dirty);
        assert_eq!(cache.get(9, 10), 55);
        cache.clear();
        assert!(!cache.dirty);
        assert_eq!(cache.get(9, 10), 0);
        assert_eq!(cache.get_opt(9, 10), None);
    }

    #[test]
    fn value_cache_two_way_retention_mru_eviction_and_get_opt() {
        let mut cache = ValueCache::default();
        let key0 = cache.gen_tag | (1u64 << 31) | 1u64;
        let target_bucket = ValueCache::pos(key0);
        let mut colliding = Vec::new();
        for b in 1u32..4_000_000 {
            let k = cache.gen_tag | (1u64 << 31) | u64::from(b);
            if ValueCache::pos(k) == target_bucket {
                colliding.push(b);
                if colliding.len() == 3 {
                    break;
                }
            }
        }
        assert_eq!(colliding.len(), 3, "must find 3 keys mapping to one bucket");

        // 2-way bucket retains both colliding keys simultaneously.
        cache.put(1, colliding[0], 100);
        cache.put(1, colliding[1], 200);
        assert_eq!(cache.get_opt(1, colliding[0]), Some(100));
        assert_eq!(cache.get_opt(1, colliding[1]), Some(200));

        // 3rd colliding key evicts the older way (`colliding[0]`) and keeps MRU (`colliding[1]`).
        cache.put(1, colliding[2], 300);
        assert_eq!(cache.get_opt(1, colliding[0]), None);
        assert_eq!(cache.get_opt(1, colliding[1]), Some(200));
        assert_eq!(cache.get_opt(1, colliding[2]), Some(300));

        // Updating MRU in-place must NOT evict way 1.
        cache.put(1, colliding[2], 301);
        assert_eq!(cache.get_opt(1, colliding[1]), Some(200));
        assert_eq!(cache.get_opt(1, colliding[2]), Some(301));

        cache.clear();
        assert_eq!(cache.get_opt(1, colliding[1]), None);
        assert_eq!(cache.get_opt(1, colliding[2]), None);
    }

    #[test]
    fn eq_cache_lazy_4way_eviction_gen_clear_wraparound_and_val_bound() {
        let mut cache = EqCache::default();
        // 1. Lazy allocation: fresh cache holds 0 bytes and empty clear does not allocate or bump gen.
        assert_eq!(cache.capacity_slots(), 0);
        assert_eq!(cache.get(1, 2), None);
        let gen0 = cache.gen_tag;
        cache.clear();
        assert_eq!(cache.capacity_slots(), 0);
        assert_eq!(cache.gen_tag, gen0);

        // 2. Symmetric lookup and in-place overwrite.
        cache.put(10, 3, true);
        assert_eq!(cache.capacity_slots(), EqCache::SLOTS);
        assert_eq!(cache.get(10, 3), Some(true));
        assert_eq!(cache.get(3, 10), Some(true));
        cache.put(3, 10, false);
        assert_eq!(cache.get(10, 3), Some(false));

        // 3. Direct-mapped collision replaces old entry without corrupting result bits.
        let target_key_bits = (u64::from(1u32) << 27) | (u64::from(2u32) << 1);
        let target_slot = cache.pos(target_key_bits);
        let mut colliding = Vec::new();
        for hi in 2u32..2_000_000 {
            let kb = (u64::from(1u32) << 27) | (u64::from(hi) << 1);
            if cache.pos(kb) == target_slot {
                colliding.push((1u32, hi));
                if colliding.len() == 2 {
                    break;
                }
            }
        }
        assert_eq!(
            colliding.len(),
            2,
            "must find 2 colliding pairs in one slot"
        );
        cache.put(colliding[0].0, colliding[0].1, true);
        assert_eq!(cache.get(colliding[0].0, colliding[0].1), Some(true));
        cache.put(colliding[1].0, colliding[1].1, false);
        assert_eq!(cache.get(colliding[0].0, colliding[0].1), None);
        assert_eq!(cache.get(colliding[1].0, colliding[1].1), Some(false));

        // 4. O(1) generation clear + full 11-bit generation wraparound zeroing (2047 cycles + wrap).
        cache.clear();
        assert_eq!(cache.get(colliding[1].0, colliding[1].1), None);
        // Re-dirtying EqCache with an unrelated pair must never resurrect pre-clear entries.
        cache.put(42, 43, true);
        assert_eq!(cache.get(42, 43), Some(true));
        assert_eq!(cache.get(colliding[1].0, colliding[1].1), None);
        cache.clear();
        assert_eq!(cache.get(42, 43), None);
        for i in 1u32..=2050 {
            cache.put(7, 8 + (i & 3), i % 2 == 0);
            assert_eq!(cache.get(7, 8 + (i & 3)), Some(i % 2 == 0));
            cache.clear();
            assert_eq!(cache.get(7, 8 + (i & 3)), None);
        }

        // 5. Out-of-range value IDs (>= 1 << 26) safely bypass caching.
        cache.put(EqCache::MAX_VAL, 1, true);
        assert_eq!(cache.get(EqCache::MAX_VAL, 1), None);
        cache.put(1, EqCache::MAX_VAL + 5, false);
        assert_eq!(cache.get(1, EqCache::MAX_VAL + 5), None);
    }
}
