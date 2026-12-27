//! Compact 4-byte-per-slot open-addressing hash-cons table (`InternTable`) and `mix64`.

pub(super) const EMPTY_SLOT: u32 = u32::MAX;
// Reserve the all-ones index so a packed entry can never equal EMPTY_SLOT.
pub(super) const PACKED_ID_MASK: u32 = 0x00ff_ffff;

/// Four bytes per slot: initially a 24-bit index and an 8-bit hash fingerprint.
/// Growing IDs progressively take fingerprint bits, up to a full 32-bit index.
/// Fingerprints only reject candidates;
/// every possible match still uses exact structural equality in the arena.
#[derive(Clone, Debug)]
pub(in crate::arena) struct InternTable {
    pub(super) slots: Vec<u32>,
    pub(super) len: usize,
    pub(super) id_mask: u32,
    // Unless EMPTY_SLOT, IDs are exactly dense_start..dense_start + len,
    // each present once. Only consecutive appends and tail removals preserve it.
    pub(super) dense_start: u32,
}

impl Default for InternTable {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            len: 0,
            id_mask: PACKED_ID_MASK,
            dense_start: EMPTY_SLOT,
        }
    }
}

impl InternTable {
    pub(in crate::arena) fn with_capacity(expected_items: usize) -> Self {
        if expected_items == 0 {
            return Self::default();
        }
        // Maintain <= 70% load factor.
        let min_slots = (expected_items.saturating_mul(10) / 7)
            .saturating_add(1)
            .max(64);
        let cap = min_slots
            .checked_next_power_of_two()
            .expect("InternTable capacity overflow");
        Self {
            slots: vec![EMPTY_SLOT; cap],
            ..Self::default()
        }
    }

    pub(in crate::arena) fn try_with_capacity(
        expected_items: usize,
    ) -> Result<Self, std::collections::TryReserveError> {
        if expected_items == 0 {
            return Ok(Self::default());
        }
        let min_slots = (expected_items.saturating_mul(10) / 7)
            .saturating_add(1)
            .max(64);
        let Some(cap) = min_slots.checked_next_power_of_two() else {
            let mut v = Vec::<u32>::new();
            v.try_reserve_exact(usize::MAX)?;
            unreachable!()
        };
        let mut slots = Vec::new();
        slots.try_reserve_exact(cap)?;
        slots.resize(cap, EMPTY_SLOT);
        Ok(Self {
            slots,
            ..Self::default()
        })
    }

    #[inline]
    pub(in crate::arena) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn record_insert(&mut self, id: u32) {
        if self.len == 0 {
            self.dense_start = id;
        } else if id.checked_sub(self.len as u32) != Some(self.dense_start) {
            // A sparse or repeated ID invalidates the range even if a future
            // insertion would make max - min + 1 equal to the entry count.
            self.dense_start = EMPTY_SLOT;
        }
        self.len += 1;
    }

    #[inline]
    pub(in crate::arena) fn find(&self, hash: u64, eq: impl FnMut(u32) -> bool) -> Option<u32> {
        self.find_or_slot(hash, eq).ok()
    }

    /// Probe once, returning `Ok(id)` on hit or `Err(empty_slot_idx)` on miss
    /// (`Err(usize::MAX)` when the table is still empty).
    #[inline]
    pub(in crate::arena) fn find_or_slot(
        &self,
        hash: u64,
        mut eq: impl FnMut(u32) -> bool,
    ) -> Result<u32, usize> {
        let cap = self.slots.len();
        if cap == 0 {
            return Err(usize::MAX);
        }
        let mask = cap - 1;
        let fingerprint_mask = !self.id_mask;
        let fingerprint = ((hash >> 32) as u32) & fingerprint_mask;
        let mut idx = (hash as usize) & mask;
        loop {
            let slot = self.slots[idx];
            if slot == EMPTY_SLOT {
                return Err(idx);
            }
            if slot & fingerprint_mask == fingerprint && eq(slot & self.id_mask) {
                return Ok(slot & self.id_mask);
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Insert `id` directly into the `empty_idx` returned by `find_or_slot`, avoiding a second
    /// linear probe on the common path when neither `widen_ids` nor `grow` is required.
    #[inline]
    pub(in crate::arena) fn insert_at_or_grow(
        &mut self,
        empty_idx: usize,
        hash: u64,
        id: u32,
        rehash_fn: impl Fn(u32) -> u64,
    ) {
        if id < self.id_mask
            && empty_idx < self.slots.len()
            && (self.len + 1) * 10 < self.slots.len() * 7
        {
            debug_assert_eq!(self.slots[empty_idx], EMPTY_SLOT);
            self.slots[empty_idx] = id | (((hash >> 32) as u32) & !self.id_mask);
            self.record_insert(id);
            return;
        }
        self.insert_unique(hash, id, rehash_fn);
    }

    #[inline]
    pub(in crate::arena) fn drop_storage(&mut self) {
        *self = Self::default();
    }

    #[inline]
    pub(in crate::arena) fn insert_unique(
        &mut self,
        hash: u64,
        id: u32,
        rehash_fn: impl Fn(u32) -> u64,
    ) {
        if id >= self.id_mask {
            self.widen_ids(id);
        }
        if self.slots.is_empty() || (self.len + 1) * 10 >= self.slots.len() * 7 {
            let new_cap = (self.slots.len() * 2).max(64);
            self.grow(new_cap, rehash_fn);
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            if self.slots[idx] == EMPTY_SLOT {
                self.slots[idx] = id | (((hash >> 32) as u32) & !self.id_mask);
                self.record_insert(id);
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[cold]
    fn widen_ids(&mut self, id: u32) {
        // Include an extra index value so an all-ones packed ID can never
        // collide with EMPTY_SLOT, even if its fingerprint is also all ones.
        let new_mask = u32::MAX >> id.saturating_add(1).leading_zeros();
        debug_assert!(new_mask > self.id_mask);
        if self.len != 0 {
            // Keep the original ID and the remaining high fingerprint bits.
            // No arena-node reads or rehashing are needed for this conversion.
            let keep = self.id_mask | !new_mask;
            for slot in &mut self.slots {
                if *slot != EMPTY_SLOT {
                    *slot &= keep;
                }
            }
        }
        self.id_mask = new_mask;
    }

    #[cold]
    pub(super) fn grow(&mut self, new_cap: usize, rehash_fn: impl Fn(u32) -> u64) {
        debug_assert!(new_cap.is_power_of_two());
        let mut new_slots = vec![EMPTY_SLOT; new_cap];
        let mask = new_cap - 1;
        let mut reinsert = |id: u32| {
            let h = rehash_fn(id);
            let mut idx = (h as usize) & mask;
            while new_slots[idx] != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            new_slots[idx] = id | (((h >> 32) as u32) & !self.id_mask);
        };

        // Consecutive IDs let us read the arena sequentially, without first
        // scanning the old table or chasing a random arena node per slot.
        if self.dense_start != EMPTY_SLOT {
            for offset in 0..self.len as u32 {
                reinsert(self.dense_start + offset);
            }
        } else {
            for &slot in &self.slots {
                if slot != EMPTY_SLOT {
                    reinsert(slot & self.id_mask);
                }
            }
        }
        self.slots = new_slots;
    }

    #[inline]
    pub(super) fn clear_slots(&mut self) {
        self.slots.fill(EMPTY_SLOT);
        self.len = 0;
        self.id_mask = PACKED_ID_MASK;
        self.dense_start = EMPTY_SLOT;
    }

    /// Remove `id` (hashed at `hash`) using backward-shift deletion so open-addressing
    /// probe chains remain intact with zero tombstones.
    pub(super) fn remove(&mut self, hash: u64, id: u32, rehash_fn: impl Fn(u32) -> u64) -> bool {
        let cap = self.slots.len();
        if cap == 0 {
            return false;
        }
        let mask = cap - 1;
        let mut pos = (hash as usize) & mask;
        loop {
            let slot = self.slots[pos];
            if slot == EMPTY_SLOT {
                return false;
            }
            if slot & self.id_mask == id {
                break;
            }
            pos = (pos + 1) & mask;
        }

        let mut gap = pos;
        let mut cur = (gap + 1) & mask;
        loop {
            let s = self.slots[cur];
            if s == EMPTY_SLOT {
                self.slots[gap] = EMPTY_SLOT;
                break;
            }
            let home = (rehash_fn(s & self.id_mask) as usize) & mask;
            if ((gap.wrapping_sub(home)) & mask) < ((cur.wrapping_sub(home)) & mask) {
                self.slots[gap] = s;
                gap = cur;
            }
            cur = (cur + 1) & mask;
        }
        self.len -= 1;
        if id.checked_sub(self.len as u32) != Some(self.dense_start) {
            self.dense_start = EMPTY_SLOT;
        }
        true
    }

    #[cold]
    fn maybe_shrink_after_rollback(&mut self, rehash_fn: impl Fn(u32) -> u64) {
        if self.slots.len() > 65_536 && self.len.saturating_mul(8) < self.slots.len() {
            let target_cap = if self.len == 0 {
                64
            } else {
                ((self.len * 10) / 7 + 1).max(64).next_power_of_two()
            };
            if target_cap < self.slots.len() {
                self.grow(target_cap, rehash_fn);
            }
        }
    }

    pub(in crate::arena) fn rollback_range(
        &mut self,
        start_base: usize,
        ckpt_len: usize,
        old_len: usize,
        indexed: impl Fn(usize) -> bool,
        rehash_fn: impl Fn(u32) -> u64,
    ) {
        if old_len <= ckpt_len || self.len == 0 {
            return;
        }
        if ckpt_len <= start_base {
            self.clear_slots();
        } else {
            let delta = old_len - ckpt_len;
            // Rebuilding scans the ID range, including any implicit entries.
            if delta.saturating_mul(2) >= old_len - start_base {
                self.clear_slots();
                for id in start_base..ckpt_len {
                    if !indexed(id) {
                        continue;
                    }
                    let h = rehash_fn(id as u32);
                    self.insert_unique(h, id as u32, &rehash_fn);
                }
            } else {
                // Pop the suffix in reverse so a dense prefix stays dense.
                for id in (ckpt_len..old_len).rev() {
                    if !indexed(id) {
                        continue;
                    }
                    let h = rehash_fn(id as u32);
                    self.remove(h, id as u32, &rehash_fn);
                }
            }
        }
        self.maybe_shrink_after_rollback(rehash_fn);
    }
}

/// SplitMix64 finalizer ensuring uniform entropy in low bits for power-of-2 masking.
#[inline]
pub(in crate::arena) fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}
