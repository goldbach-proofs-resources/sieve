//! Compact hash tables for one bounded-lifetime worker `Heap`.
//!
//! All hash fingerprints are lookup hints only; every hit checks full key equality.

use super::source::E;
use super::{Val, V};

pub(crate) trait Fingerprint: Eq {
    fn fingerprint(self) -> u32;
}

const HASH64_MUL: u64 = 0x9e37_79b9_7f4a_7c15;

#[inline(always)]
pub(crate) fn fold(x: u32, y: u32) -> u32 {
    x.wrapping_mul(0x9e37_79b1).rotate_left(11) ^ y
}

#[inline(always)]
pub(crate) fn mix(x: u32, y: u32) -> u32 {
    fold(x, y).wrapping_mul(0x85eb_ca6b)
}

#[inline(always)]
pub(crate) fn hash2(x: u32, y: u32) -> u32 {
    ((u64::from(x) | (u64::from(y) << 32)).wrapping_mul(HASH64_MUL) >> 32) as u32
}

#[inline(always)]
pub(crate) fn hash3(x: u32, y: u32, z: u32) -> u32 {
    let h = (u64::from(x) | (u64::from(y) << 32)).wrapping_mul(HASH64_MUL);
    ((h ^ u64::from(z)).wrapping_mul(HASH64_MUL) >> 32) as u32
}

#[inline(always)]
pub(crate) fn app_hash_init(f: u32, x0: u32) -> u64 {
    (u64::from(f) | (u64::from(x0) << 32)).wrapping_mul(HASH64_MUL)
}

#[inline(always)]
pub(crate) fn app_hash_pair(h: u64, x0: u32, x1: u32) -> u64 {
    (h ^ (u64::from(x0) | (u64::from(x1) << 32))).wrapping_mul(HASH64_MUL)
}

#[inline(always)]
pub(crate) fn app_hash_step(h: u64, x: u32) -> u64 {
    (h ^ u64::from(x)).wrapping_mul(HASH64_MUL)
}

#[inline(always)]
pub(crate) fn app_hash_finish(h: u64) -> u32 {
    (h >> 32) as u32
}

#[inline(always)]
pub(crate) fn app_hash_tail(mut h: u64, xs: &[u32]) -> u64 {
    let (chunks, rem) = xs.as_chunks::<2>();
    for &[x0, x1] in chunks {
        h = app_hash_pair(h, x0, x1);
    }
    if let [last] = *rem {
        h = app_hash_step(h, last);
    }
    h
}

#[inline(always)]
pub(crate) fn app_hash_slice(f: u32, xs: &[u32]) -> u32 {
    debug_assert!(!xs.is_empty());
    let h = app_hash_init(f, xs[0]);
    app_hash_finish(app_hash_tail(h, &xs[1..]))
}

#[inline(always)]
pub(crate) fn app_hash_two_slices(f: u32, first: &[u32], second: &[u32]) -> u32 {
    debug_assert!(!first.is_empty());
    let mut h = app_hash_init(f, first[0]);
    let (chunks, rem) = first[1..].as_chunks::<2>();
    for &[x0, x1] in chunks {
        h = app_hash_pair(h, x0, x1);
    }
    if let [pend] = *rem {
        if let Some((&s0, s_rest)) = second.split_first() {
            h = app_hash_pair(h, pend, s0);
            h = app_hash_tail(h, s_rest);
        } else {
            h = app_hash_step(h, pend);
        }
    } else {
        h = app_hash_tail(h, second);
    }
    app_hash_finish(h)
}

impl Fingerprint for Val {
    #[inline(always)]
    fn fingerprint(self) -> u32 {
        match self {
            Val::App(..) => unreachable!("App nodes are interned via Check::reg"),
            Val::Pi(d, s) => hash3(d ^ 0x172d_7111, s.0, s.1),
            Val::Lam(d, s) => hash3(d ^ 0x537a_dc47, s.0, s.1),
            Val::Let(d, v, b) => hash3(d ^ 0xed4e_7789, v, b),
            Val::Proj(n, i, v) => hash3(n ^ 0xfb77_836d, i, v),
            Val::Const(n, l) => hash2(n ^ 0x615b_e7ab, l),
            Val::Local(i, t) => hash2(i ^ 0x3972_5e09, t),
            Val::Small(n) => hash2(((n >> 32) as u32) ^ 0x1423_3e5d, n as u32),
            Val::Big(i) => hash2(0x243f_6a82, i),
            Val::Str(i) => hash2(0x243f_6a83, i),
            Val::Sort(u) => hash2(0x243f_6a84, u),
            Val::Bytes(i) => hash2(0x243f_6a85, i),
        }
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
    mask: usize,
    grow_at: usize,
    half_cap_limit: usize,
}

impl Index {
    #[cfg(test)]
    pub(crate) fn with_half_cap_limit(half_cap_limit: usize) -> Self {
        Self {
            entries: Vec::new(),
            len: 0,
            shift: 0,
            mask: 0,
            grow_at: 0,
            half_cap_limit,
        }
    }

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
            mask: cap - 1,
            grow_at: (cap * 3) / 4,
            half_cap_limit: 0,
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
        self.mask = mask;
        self.grow_at = if n < self.half_cap_limit {
            n / 2
        } else {
            (n * 3) / 4
        };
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
            self.mask = 0;
            self.grow_at = 0;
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
        self.mask = 0;
        self.grow_at = 0;
    }

    #[inline(always)]
    pub(crate) fn lookup(&self, hash: u32, same: impl Fn(usize) -> bool) -> Option<u32> {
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
    pub(crate) fn register(
        &mut self,
        next_id: usize,
        hash: u32,
        same: impl Fn(usize) -> bool,
    ) -> Option<u32> {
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

    #[inline(always)]
    pub(crate) fn register_small(
        &mut self,
        next_id: usize,
        hash: u32,
        same: impl Fn(usize) -> bool,
    ) -> Option<u32> {
        if self.len + 1 >= self.grow_at {
            self.grow_with_min(64);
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

#[cfg(target_pointer_width = "64")]
#[repr(u8)]
pub(crate) enum DenseStorage {
    B11(Box<[u64; 1 << 11]>) = 32 - 11,
    B12(Box<[u64; 1 << 12]>) = 32 - 12,
    B13(Box<[u64; 1 << 13]>) = 32 - 13,
    B14(Box<[u64; 1 << 14]>) = 32 - 14,
    B15(Box<[u64; 1 << 15]>) = 32 - 15,
    B16(Box<[u64; 1 << 16]>) = 32 - 16,
    B17(Box<[u64; 1 << 17]>) = 32 - 17,
    B18(Box<[u64; 1 << 18]>) = 32 - 18,
    B19(Box<[u64; 1 << 19]>) = 32 - 19,
    B20(Box<[u64; 1 << 20]>) = 32 - 20,
    B21(Box<[u64; 1 << 21]>) = 32 - 21,
    B22(Box<[u64; 1 << 22]>) = 32 - 22,
    B23(Box<[u64; 1 << 23]>) = 32 - 23,
    B24(Box<[u64; 1 << 24]>) = 32 - 24,
    B25(Box<[u64; 1 << 25]>) = 32 - 25,
    B26(Box<[u64; 1 << 26]>) = 32 - 26,
    B27(Box<[u64; 1 << 27]>) = 32 - 27,
    B28(Box<[u64; 1 << 28]>) = 32 - 28,
    B29(Box<[u64; 1 << 29]>) = 32 - 29,
    B30(Box<[u64; 1 << 30]>) = 32 - 30,
    B31(Box<[u64; 1 << 31]>) = 32 - 31,
}

#[cfg(not(target_pointer_width = "64"))]
#[repr(u8)]
pub(crate) enum DenseStorage {
    B11(Box<[u64; 1 << 11]>) = 32 - 11,
    B12(Box<[u64; 1 << 12]>) = 32 - 12,
    B13(Box<[u64; 1 << 13]>) = 32 - 13,
    B14(Box<[u64; 1 << 14]>) = 32 - 14,
    B15(Box<[u64; 1 << 15]>) = 32 - 15,
    B16(Box<[u64; 1 << 16]>) = 32 - 16,
    B17(Box<[u64; 1 << 17]>) = 32 - 17,
    B18(Box<[u64; 1 << 18]>) = 32 - 18,
    B19(Box<[u64; 1 << 19]>) = 32 - 19,
    B20(Box<[u64; 1 << 20]>) = 32 - 20,
    B21(Box<[u64; 1 << 21]>) = 32 - 21,
    B22(Box<[u64; 1 << 22]>) = 32 - 22,
    B23(Box<[u64; 1 << 23]>) = 32 - 23,
    B24(Box<[u64; 1 << 24]>) = 32 - 24,
    B25(Box<[u64; 1 << 25]>) = 32 - 25,
}

const _: () = assert!(std::mem::size_of::<DenseStorage>() == 2 * std::mem::size_of::<usize>());

impl DenseStorage {
    #[cfg(target_pointer_width = "64")]
    pub(crate) const MAX_BITS: u32 = 31;
    #[cfg(not(target_pointer_width = "64"))]
    pub(crate) const MAX_BITS: u32 = 25;

    fn alloc_array<const N: usize>() -> Box<[u64; N]> {
        vec![0u64; N]
            .into_boxed_slice()
            .try_into()
            .expect("fixed DenseIndex slot count")
    }

    fn new_bits(bits: u32) -> Self {
        assert!(
            bits <= Self::MAX_BITS,
            "DenseStorage capacity exceeded: 2^{bits} slots (max 2^{})",
            Self::MAX_BITS
        );
        #[cfg(target_pointer_width = "64")]
        match bits {
            0..=11 => Self::B11(Self::alloc_array::<{ 1 << 11 }>()),
            12 => Self::B12(Self::alloc_array::<{ 1 << 12 }>()),
            13 => Self::B13(Self::alloc_array::<{ 1 << 13 }>()),
            14 => Self::B14(Self::alloc_array::<{ 1 << 14 }>()),
            15 => Self::B15(Self::alloc_array::<{ 1 << 15 }>()),
            16 => Self::B16(Self::alloc_array::<{ 1 << 16 }>()),
            17 => Self::B17(Self::alloc_array::<{ 1 << 17 }>()),
            18 => Self::B18(Self::alloc_array::<{ 1 << 18 }>()),
            19 => Self::B19(Self::alloc_array::<{ 1 << 19 }>()),
            20 => Self::B20(Self::alloc_array::<{ 1 << 20 }>()),
            21 => Self::B21(Self::alloc_array::<{ 1 << 21 }>()),
            22 => Self::B22(Self::alloc_array::<{ 1 << 22 }>()),
            23 => Self::B23(Self::alloc_array::<{ 1 << 23 }>()),
            24 => Self::B24(Self::alloc_array::<{ 1 << 24 }>()),
            25 => Self::B25(Self::alloc_array::<{ 1 << 25 }>()),
            26 => Self::B26(Self::alloc_array::<{ 1 << 26 }>()),
            27 => Self::B27(Self::alloc_array::<{ 1 << 27 }>()),
            28 => Self::B28(Self::alloc_array::<{ 1 << 28 }>()),
            29 => Self::B29(Self::alloc_array::<{ 1 << 29 }>()),
            30 => Self::B30(Self::alloc_array::<{ 1 << 30 }>()),
            31 => Self::B31(Self::alloc_array::<{ 1 << 31 }>()),
            _ => unreachable!("bits > MAX_BITS checked above"),
        }
        #[cfg(not(target_pointer_width = "64"))]
        match bits {
            0..=11 => Self::B11(Self::alloc_array::<{ 1 << 11 }>()),
            12 => Self::B12(Self::alloc_array::<{ 1 << 12 }>()),
            13 => Self::B13(Self::alloc_array::<{ 1 << 13 }>()),
            14 => Self::B14(Self::alloc_array::<{ 1 << 14 }>()),
            15 => Self::B15(Self::alloc_array::<{ 1 << 15 }>()),
            16 => Self::B16(Self::alloc_array::<{ 1 << 16 }>()),
            17 => Self::B17(Self::alloc_array::<{ 1 << 17 }>()),
            18 => Self::B18(Self::alloc_array::<{ 1 << 18 }>()),
            19 => Self::B19(Self::alloc_array::<{ 1 << 19 }>()),
            20 => Self::B20(Self::alloc_array::<{ 1 << 20 }>()),
            21 => Self::B21(Self::alloc_array::<{ 1 << 21 }>()),
            22 => Self::B22(Self::alloc_array::<{ 1 << 22 }>()),
            23 => Self::B23(Self::alloc_array::<{ 1 << 23 }>()),
            24 => Self::B24(Self::alloc_array::<{ 1 << 24 }>()),
            25 => Self::B25(Self::alloc_array::<{ 1 << 25 }>()),
            _ => unreachable!("bits > MAX_BITS checked above"),
        }
    }

    #[inline(always)]
    fn bits(&self) -> u32 {
        32 - self.shift()
    }

    #[inline(always)]
    fn shift(&self) -> u32 {
        #[cfg(target_pointer_width = "64")]
        match self {
            Self::B11(_) => 32 - 11,
            Self::B12(_) => 32 - 12,
            Self::B13(_) => 32 - 13,
            Self::B14(_) => 32 - 14,
            Self::B15(_) => 32 - 15,
            Self::B16(_) => 32 - 16,
            Self::B17(_) => 32 - 17,
            Self::B18(_) => 32 - 18,
            Self::B19(_) => 32 - 19,
            Self::B20(_) => 32 - 20,
            Self::B21(_) => 32 - 21,
            Self::B22(_) => 32 - 22,
            Self::B23(_) => 32 - 23,
            Self::B24(_) => 32 - 24,
            Self::B25(_) => 32 - 25,
            Self::B26(_) => 32 - 26,
            Self::B27(_) => 32 - 27,
            Self::B28(_) => 32 - 28,
            Self::B29(_) => 32 - 29,
            Self::B30(_) => 32 - 30,
            Self::B31(_) => 32 - 31,
        }
        #[cfg(not(target_pointer_width = "64"))]
        match self {
            Self::B11(_) => 32 - 11,
            Self::B12(_) => 32 - 12,
            Self::B13(_) => 32 - 13,
            Self::B14(_) => 32 - 14,
            Self::B15(_) => 32 - 15,
            Self::B16(_) => 32 - 16,
            Self::B17(_) => 32 - 17,
            Self::B18(_) => 32 - 18,
            Self::B19(_) => 32 - 19,
            Self::B20(_) => 32 - 20,
            Self::B21(_) => 32 - 21,
            Self::B22(_) => 32 - 22,
            Self::B23(_) => 32 - 23,
            Self::B24(_) => 32 - 24,
            Self::B25(_) => 32 - 25,
        }
    }

    #[inline(always)]
    fn len(&self) -> usize {
        1usize << self.bits()
    }

    #[inline(always)]
    fn probe0_mut(&mut self, hash: u32) -> &mut u64 {
        #[cfg(target_pointer_width = "64")]
        match self {
            Self::B11(a) => &mut a[(hash >> (32 - 11)) as usize],
            Self::B12(a) => &mut a[(hash >> (32 - 12)) as usize],
            Self::B13(a) => &mut a[(hash >> (32 - 13)) as usize],
            Self::B14(a) => &mut a[(hash >> (32 - 14)) as usize],
            Self::B15(a) => &mut a[(hash >> (32 - 15)) as usize],
            Self::B16(a) => &mut a[(hash >> (32 - 16)) as usize],
            Self::B17(a) => &mut a[(hash >> (32 - 17)) as usize],
            Self::B18(a) => &mut a[(hash >> (32 - 18)) as usize],
            Self::B19(a) => &mut a[(hash >> (32 - 19)) as usize],
            Self::B20(a) => &mut a[(hash >> (32 - 20)) as usize],
            Self::B21(a) => &mut a[(hash >> (32 - 21)) as usize],
            Self::B22(a) => &mut a[(hash >> (32 - 22)) as usize],
            Self::B23(a) => &mut a[(hash >> (32 - 23)) as usize],
            Self::B24(a) => &mut a[(hash >> (32 - 24)) as usize],
            Self::B25(a) => &mut a[(hash >> (32 - 25)) as usize],
            Self::B26(a) => &mut a[(hash >> (32 - 26)) as usize],
            Self::B27(a) => &mut a[(hash >> (32 - 27)) as usize],
            Self::B28(a) => &mut a[(hash >> (32 - 28)) as usize],
            Self::B29(a) => &mut a[(hash >> (32 - 29)) as usize],
            Self::B30(a) => &mut a[(hash >> (32 - 30)) as usize],
            Self::B31(a) => &mut a[(hash >> (32 - 31)) as usize],
        }
        #[cfg(not(target_pointer_width = "64"))]
        match self {
            Self::B11(a) => &mut a[(hash >> (32 - 11)) as usize],
            Self::B12(a) => &mut a[(hash >> (32 - 12)) as usize],
            Self::B13(a) => &mut a[(hash >> (32 - 13)) as usize],
            Self::B14(a) => &mut a[(hash >> (32 - 14)) as usize],
            Self::B15(a) => &mut a[(hash >> (32 - 15)) as usize],
            Self::B16(a) => &mut a[(hash >> (32 - 16)) as usize],
            Self::B17(a) => &mut a[(hash >> (32 - 17)) as usize],
            Self::B18(a) => &mut a[(hash >> (32 - 18)) as usize],
            Self::B19(a) => &mut a[(hash >> (32 - 19)) as usize],
            Self::B20(a) => &mut a[(hash >> (32 - 20)) as usize],
            Self::B21(a) => &mut a[(hash >> (32 - 21)) as usize],
            Self::B22(a) => &mut a[(hash >> (32 - 22)) as usize],
            Self::B23(a) => &mut a[(hash >> (32 - 23)) as usize],
            Self::B24(a) => &mut a[(hash >> (32 - 24)) as usize],
            Self::B25(a) => &mut a[(hash >> (32 - 25)) as usize],
        }
    }

    #[inline(always)]
    fn as_mut_slice(&mut self) -> &mut [u64] {
        #[cfg(target_pointer_width = "64")]
        match self {
            Self::B11(a) => a.as_mut_slice(),
            Self::B12(a) => a.as_mut_slice(),
            Self::B13(a) => a.as_mut_slice(),
            Self::B14(a) => a.as_mut_slice(),
            Self::B15(a) => a.as_mut_slice(),
            Self::B16(a) => a.as_mut_slice(),
            Self::B17(a) => a.as_mut_slice(),
            Self::B18(a) => a.as_mut_slice(),
            Self::B19(a) => a.as_mut_slice(),
            Self::B20(a) => a.as_mut_slice(),
            Self::B21(a) => a.as_mut_slice(),
            Self::B22(a) => a.as_mut_slice(),
            Self::B23(a) => a.as_mut_slice(),
            Self::B24(a) => a.as_mut_slice(),
            Self::B25(a) => a.as_mut_slice(),
            Self::B26(a) => a.as_mut_slice(),
            Self::B27(a) => a.as_mut_slice(),
            Self::B28(a) => a.as_mut_slice(),
            Self::B29(a) => a.as_mut_slice(),
            Self::B30(a) => a.as_mut_slice(),
            Self::B31(a) => a.as_mut_slice(),
        }
        #[cfg(not(target_pointer_width = "64"))]
        match self {
            Self::B11(a) => a.as_mut_slice(),
            Self::B12(a) => a.as_mut_slice(),
            Self::B13(a) => a.as_mut_slice(),
            Self::B14(a) => a.as_mut_slice(),
            Self::B15(a) => a.as_mut_slice(),
            Self::B16(a) => a.as_mut_slice(),
            Self::B17(a) => a.as_mut_slice(),
            Self::B18(a) => a.as_mut_slice(),
            Self::B19(a) => a.as_mut_slice(),
            Self::B20(a) => a.as_mut_slice(),
            Self::B21(a) => a.as_mut_slice(),
            Self::B22(a) => a.as_mut_slice(),
            Self::B23(a) => a.as_mut_slice(),
            Self::B24(a) => a.as_mut_slice(),
            Self::B25(a) => a.as_mut_slice(),
        }
    }
}

const _: () = {
    let max_grow_at = ((1usize << DenseStorage::MAX_BITS) / 4) * 3;
    assert!(crate::MAX_HEAP_VALS + (2 << 20) < max_grow_at);
    assert!(crate::MAX_HEAP_ENVS + (2 << 20) < max_grow_at);
};

/// Zero-bounds-check open-addressing index for append-only tables with sparse IDs
/// (used exclusively by `Heap::eids`, where `push_pad_miss` creates env IDs that skip `eids`).
/// Tracks exact inserted `len` so sparse IDs never trigger spurious growth, while sharing
/// `DenseStorage`'s compile-time power-of-two tiers to eliminate probe-loop bounds checks.
pub(crate) struct SparseIndex {
    storage: DenseStorage,
    len: usize,
    grow_at: usize,
    half_cap_limit: usize,
}

impl SparseIndex {
    const MIN_BITS: u32 = 14;

    #[inline]
    fn threshold(cap: usize, half_cap_limit: usize) -> usize {
        if cap < half_cap_limit {
            cap / 2
        } else {
            (cap / 4) * 3
        }
    }

    pub(crate) fn with_half_cap_limit(half_cap_limit: usize) -> Self {
        let cap = 1usize << Self::MIN_BITS;
        Self {
            storage: DenseStorage::new_bits(Self::MIN_BITS),
            len: 0,
            grow_at: Self::threshold(cap, half_cap_limit),
            half_cap_limit,
        }
    }

    #[cold]
    fn grow(&mut self) {
        let old_len = self.storage.len();
        let next_bits = self.storage.bits() + 1;
        let mut next = DenseStorage::new_bits(next_bits);
        let shift = next.shift();
        let dest = next.as_mut_slice();
        let n = dest.len();
        assert!(
            n > old_len,
            "SparseIndex::grow must strictly increase capacity"
        );
        let mask = n - 1;
        for &slot in self.storage.as_mut_slice().iter() {
            if slot == 0 {
                continue;
            }
            let mut j = ((slot as u32) >> shift) as usize & mask;
            while dest[j] != 0 {
                j = (j + 1) & mask;
            }
            dest[j] = slot;
        }
        self.storage = next;
        self.grow_at = Self::threshold(n, self.half_cap_limit);
    }

    pub(crate) fn clear_and_shrink(&mut self, max_len: usize) {
        self.len = 0;
        if self.storage.len() > max_len {
            let cap = 1usize << Self::MIN_BITS;
            self.storage = DenseStorage::new_bits(Self::MIN_BITS);
            self.grow_at = Self::threshold(cap, self.half_cap_limit);
        } else {
            self.storage.as_mut_slice().fill(0);
        }
    }

    #[inline]
    pub(crate) fn register(
        &mut self,
        next_id: usize,
        hash: u32,
        same: impl Fn(usize) -> bool,
    ) -> Option<u32> {
        let next_len = self.len + 1;
        if next_len >= self.grow_at {
            self.grow();
        }
        let slot_ref = self.storage.probe0_mut(hash);
        let slot = *slot_ref;
        if slot == 0 {
            *slot_ref = u64::from(hash) | ((next_id as u64) << 32);
            self.len = next_len;
            return None;
        }
        if (slot as u32) == hash && same((slot >> 32) as usize) {
            return Some((slot >> 32) as u32);
        }
        let shift = self.storage.shift();
        let entries = self.storage.as_mut_slice();
        let mask = entries.len() - 1;
        let mut pos = (((hash >> shift) as usize) + 1) & mask;
        loop {
            let slot_ref = &mut entries[pos];
            let slot = *slot_ref;
            if slot == 0 {
                *slot_ref = u64::from(hash) | ((next_id as u64) << 32);
                self.len = next_len;
                return None;
            }
            if (slot as u32) == hash && same((slot >> 32) as usize) {
                return Some((slot >> 32) as u32);
            }
            pos = (pos + 1) & mask;
        }
    }
}

/// Dense open-addressing index for append-only tables without deletion or skipped IDs
/// (used exclusively by `Heap::ids`, where `val` IDs are strictly dense `1..val.len()`).
/// Uses compile-time power-of-two `DenseStorage` tiers so probe 0 compiles to a single
/// branchless `movzbl + shrx` with zero slice bounds checks and zero `mask` load.
pub(crate) struct DenseIndex {
    storage: DenseStorage,
    grow_at: usize,
    half_cap_limit: usize,
}

impl Default for DenseIndex {
    fn default() -> Self {
        Self::with_half_cap_limit(0)
    }
}

impl DenseIndex {
    const MIN_BITS: u32 = 11;

    #[inline]
    fn threshold(cap: usize, half_cap_limit: usize) -> usize {
        if cap < half_cap_limit {
            cap / 2
        } else {
            (cap / 4) * 3
        }
    }

    pub(crate) fn with_half_cap_limit(half_cap_limit: usize) -> Self {
        let cap = 1usize << Self::MIN_BITS;
        Self {
            storage: DenseStorage::new_bits(Self::MIN_BITS),
            grow_at: Self::threshold(cap, half_cap_limit),
            half_cap_limit,
        }
    }

    #[cold]
    fn grow(&mut self) {
        let old_len = self.storage.len();
        let next_bits = self.storage.bits() + 1;
        let mut next = DenseStorage::new_bits(next_bits);
        let shift = next.shift();
        let dest = next.as_mut_slice();
        let n = dest.len();
        assert!(
            n > old_len,
            "DenseIndex::grow must strictly increase capacity"
        );
        let mask = n - 1;
        for &slot in self.storage.as_mut_slice().iter() {
            if slot == 0 {
                continue;
            }
            let mut j = ((slot as u32) >> shift) as usize & mask;
            while dest[j] != 0 {
                j = (j + 1) & mask;
            }
            dest[j] = slot;
        }
        self.storage = next;
        self.grow_at = Self::threshold(n, self.half_cap_limit);
    }

    pub(crate) fn clear_and_shrink(&mut self, max_len: usize) {
        if self.storage.len() > max_len {
            let cap = 1usize << Self::MIN_BITS;
            self.storage = DenseStorage::new_bits(Self::MIN_BITS);
            self.grow_at = Self::threshold(cap, self.half_cap_limit);
        } else {
            self.storage.as_mut_slice().fill(0);
        }
    }

    #[cfg(test)]
    pub(crate) fn capacity(&self) -> usize {
        self.storage.len()
    }

    #[inline]
    pub(crate) fn insert_val(&mut self, slots: &[crate::ValEntry], k: Val) -> Option<u32> {
        self.register(slots.len(), k.fingerprint(), |id| slots[id].val == k)
    }

    #[inline]
    pub(crate) fn register(
        &mut self,
        next_id: usize,
        hash: u32,
        same: impl Fn(usize) -> bool,
    ) -> Option<u32> {
        if next_id >= self.grow_at {
            self.grow();
        }
        let slot_ref = self.storage.probe0_mut(hash);
        let slot = *slot_ref;
        if slot == 0 {
            *slot_ref = u64::from(hash) | ((next_id as u64) << 32);
            return None;
        }
        if (slot as u32) == hash && same((slot >> 32) as usize) {
            return Some((slot >> 32) as u32);
        }
        let shift = self.storage.shift();
        let entries = self.storage.as_mut_slice();
        let mask = entries.len() - 1;
        let mut pos = (((hash >> shift) as usize) + 1) & mask;
        loop {
            let slot_ref = &mut entries[pos];
            let slot = *slot_ref;
            if slot == 0 {
                *slot_ref = u64::from(hash) | ((next_id as u64) << 32);
                return None;
            }
            if (slot as u32) == hash && same((slot >> 32) as usize) {
                return Some((slot >> 32) as u32);
            }
            pos = (pos + 1) & mask;
        }
    }
}

/// Cache-line-aligned 16-byte direct-mapped `ValueCache` slot (4 slots per 64B cache line,
/// zero cache-line splits, single-compare `get_opt`, and branchless blind-store `put`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ValueSlot {
    k: u64,
    v: V,
    _pad: u32,
}

const _: () = assert!(std::mem::size_of::<ValueSlot>() == 16);

#[cfg(not(target_arch = "wasm32"))]
#[repr(u8)]
enum ValueStorage {
    B18(Box<[ValueSlot; 1 << 18]>) = 64 - 18,
    B19(Box<[ValueSlot; 1 << 19]>) = 64 - 19,
    B20(Box<[ValueSlot; 1 << 20]>) = 64 - 20,
    B21(Box<[ValueSlot; 1 << 21]>) = 64 - 21,
    B22(Box<[ValueSlot; 1 << 22]>) = 64 - 22,
    B23(Box<[ValueSlot; 1 << 23]>) = 64 - 23,
    B24(Box<[ValueSlot; 1 << 24]>) = 64 - 24,
    B25(Box<[ValueSlot; 1 << 25]>) = 64 - 25,
}

#[cfg(target_arch = "wasm32")]
enum ValueStorage {
    B18(Box<[ValueSlot; 1 << 18]>),
}

impl ValueStorage {
    fn alloc_array<const N: usize>() -> Box<[ValueSlot; N]> {
        vec![ValueSlot::default(); N]
            .into_boxed_slice()
            .try_into()
            .expect("fixed ValueCache slot count")
    }

    fn new_bits(bits: u32) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if bits >= 25 {
                Self::B25(Self::alloc_array::<{ 1 << 25 }>())
            } else if bits >= 24 {
                Self::B24(Self::alloc_array::<{ 1 << 24 }>())
            } else if bits >= 23 {
                Self::B23(Self::alloc_array::<{ 1 << 23 }>())
            } else if bits >= 22 {
                Self::B22(Self::alloc_array::<{ 1 << 22 }>())
            } else if bits >= 21 {
                Self::B21(Self::alloc_array::<{ 1 << 21 }>())
            } else if bits >= 20 {
                Self::B20(Self::alloc_array::<{ 1 << 20 }>())
            } else if bits >= 19 {
                Self::B19(Self::alloc_array::<{ 1 << 19 }>())
            } else {
                Self::B18(Self::alloc_array::<{ 1 << 18 }>())
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = bits;
            Self::B18(Self::alloc_array::<{ 1 << 18 }>())
        }
    }

    #[inline(always)]
    fn bits(&self) -> u32 {
        #[cfg(not(target_arch = "wasm32"))]
        match self {
            Self::B18(_) => 18,
            Self::B19(_) => 19,
            Self::B20(_) => 20,
            Self::B21(_) => 21,
            Self::B22(_) => 22,
            Self::B23(_) => 23,
            Self::B24(_) => 24,
            Self::B25(_) => 25,
        }
        #[cfg(target_arch = "wasm32")]
        match self {
            Self::B18(_) => 18,
        }
    }
}

/// Fixed-tier, zero-bounds-check direct-mapped 16B evaluation cache `(src_expr, env_key) -> V`.
/// Packs a 5-bit non-zero generation (`1..=31`, bits 59..64), 28-bit `src_expr`
/// (`< MAX_28BIT`, bits 31..59), and 31-bit `env_key` (`< ABS`, bits 0..31) into
/// a single `u64` key per slot. Starts at `1 << 19` slots (`8 MiB`, or `1 << 18` = `4 MiB`
/// on `wasm32`) and promotes lazily on large corpora to `1 << 22` (`64 MiB`) or `1 << 25`
/// (`512 MiB` under large `--session-budget`) using compile-time constant shifts with zero
/// runtime slice bounds checks and zero cache-line splits.
pub(crate) struct ValueCache {
    storage: ValueStorage,
    gen_tag: u64,
    dirty: bool,
}

impl Default for ValueCache {
    fn default() -> Self {
        Self::with_bits(Self::DEFAULT_BITS)
    }
}

impl ValueCache {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) const DEFAULT_BITS: u32 = 19;
    #[cfg(target_arch = "wasm32")]
    pub(crate) const DEFAULT_BITS: u32 = 18;
    const GEN_SHIFT: u32 = 59;
    const GEN_STEP: u64 = 1u64 << Self::GEN_SHIFT;
    const MAX_A: u32 = 1 << 28;
    const MAX_B: u32 = 1 << 31;

    pub(crate) fn with_bits(bits: u32) -> Self {
        Self {
            storage: ValueStorage::new_bits(bits),
            gen_tag: Self::GEN_STEP,
            dirty: false,
        }
    }

    #[inline(always)]
    pub(crate) fn bits(&self) -> u32 {
        self.storage.bits()
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn upgrade(&mut self, bits: u32) {
        if bits > self.storage.bits() {
            self.storage = ValueStorage::new_bits(bits);
            self.gen_tag = Self::GEN_STEP;
            self.dirty = false;
        }
    }

    #[cfg(test)]
    #[inline(always)]
    fn pos(&self, key: u64) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - self.bits())) as usize
    }

    #[inline(always)]
    pub(crate) const fn expr_from_key(key: u64) -> u32 {
        ((key >> 31) & ((Self::MAX_A - 1) as u64)) as u32
    }

    #[inline(always)]
    pub(crate) const fn env_from_key(key: u64) -> u32 {
        (key & ((Self::MAX_B - 1) as u64)) as u32
    }

    /// Single-hash lookup returning `(full_key, slot_idx, Option<V>)` so evaluation miss
    /// paths can write directly via `put_slot` without rebuilding `key` or re-multiplying.
    #[inline(always)]
    pub(crate) fn probe_slot(&self, a: u32, b: u32) -> (u64, u32, Option<V>) {
        debug_assert!(a < Self::MAX_A && b < Self::MAX_B);
        let key = self.gen_tag | ((a as u64) << 31) | (b as u64);
        let h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        #[cfg(not(target_arch = "wasm32"))]
        let (idx, slot) = match &self.storage {
            ValueStorage::B18(arr) => {
                let idx = (h >> (64 - 18)) as usize;
                (idx, &arr[idx])
            }
            ValueStorage::B19(arr) => {
                let idx = (h >> (64 - 19)) as usize;
                (idx, &arr[idx])
            }
            ValueStorage::B20(arr) => {
                let idx = (h >> (64 - 20)) as usize;
                (idx, &arr[idx])
            }
            ValueStorage::B21(arr) => {
                let idx = (h >> (64 - 21)) as usize;
                (idx, &arr[idx])
            }
            ValueStorage::B22(arr) => {
                let idx = (h >> (64 - 22)) as usize;
                (idx, &arr[idx])
            }
            ValueStorage::B23(arr) => {
                let idx = (h >> (64 - 23)) as usize;
                (idx, &arr[idx])
            }
            ValueStorage::B24(arr) => {
                let idx = (h >> (64 - 24)) as usize;
                (idx, &arr[idx])
            }
            ValueStorage::B25(arr) => {
                let idx = (h >> (64 - 25)) as usize;
                (idx, &arr[idx])
            }
        };
        #[cfg(target_arch = "wasm32")]
        let (idx, slot) = match &self.storage {
            ValueStorage::B18(arr) => {
                let idx = (h >> (64 - 18)) as usize;
                (idx, &arr[idx])
            }
        };
        let hit = if slot.k == key { Some(slot.v) } else { None };
        (key, idx as u32, hit)
    }

    /// Write `v` directly to a slot precomputed by `probe_slot` within the same `ValueCache`
    /// epoch (no `clear()` or `upgrade()` in between).
    #[inline(always)]
    pub(crate) fn put_slot(&mut self, slot_idx: u32, key: u64, v: V) {
        debug_assert_eq!(key >> Self::GEN_SHIFT, self.gen_tag >> Self::GEN_SHIFT);
        debug_assert!((slot_idx as usize) < (1usize << self.storage.bits()));
        self.dirty = true;
        let idx = slot_idx as usize;
        #[cfg(not(target_arch = "wasm32"))]
        let slot = match &mut self.storage {
            ValueStorage::B18(arr) => &mut arr[idx & ((1 << 18) - 1)],
            ValueStorage::B19(arr) => &mut arr[idx & ((1 << 19) - 1)],
            ValueStorage::B20(arr) => &mut arr[idx & ((1 << 20) - 1)],
            ValueStorage::B21(arr) => &mut arr[idx & ((1 << 21) - 1)],
            ValueStorage::B22(arr) => &mut arr[idx & ((1 << 22) - 1)],
            ValueStorage::B23(arr) => &mut arr[idx & ((1 << 23) - 1)],
            ValueStorage::B24(arr) => &mut arr[idx & ((1 << 24) - 1)],
            ValueStorage::B25(arr) => &mut arr[idx & ((1 << 25) - 1)],
        };
        #[cfg(target_arch = "wasm32")]
        let slot = match &mut self.storage {
            ValueStorage::B18(arr) => &mut arr[idx & ((1 << 18) - 1)],
        };
        slot.k = key;
        slot.v = v;
    }

    #[inline(always)]
    pub(crate) fn get_opt(&self, a: u32, b: u32) -> Option<V> {
        debug_assert!(a < Self::MAX_A && b < Self::MAX_B);
        let key = self.gen_tag | ((a as u64) << 31) | (b as u64);
        let h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        #[cfg(not(target_arch = "wasm32"))]
        let slot = match &self.storage {
            ValueStorage::B18(arr) => &arr[(h >> (64 - 18)) as usize],
            ValueStorage::B19(arr) => &arr[(h >> (64 - 19)) as usize],
            ValueStorage::B20(arr) => &arr[(h >> (64 - 20)) as usize],
            ValueStorage::B21(arr) => &arr[(h >> (64 - 21)) as usize],
            ValueStorage::B22(arr) => &arr[(h >> (64 - 22)) as usize],
            ValueStorage::B23(arr) => &arr[(h >> (64 - 23)) as usize],
            ValueStorage::B24(arr) => &arr[(h >> (64 - 24)) as usize],
            ValueStorage::B25(arr) => &arr[(h >> (64 - 25)) as usize],
        };
        #[cfg(target_arch = "wasm32")]
        let slot = match &self.storage {
            ValueStorage::B18(arr) => &arr[(h >> (64 - 18)) as usize],
        };
        if slot.k == key {
            Some(slot.v)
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
        let h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        #[cfg(not(target_arch = "wasm32"))]
        let slot = match &mut self.storage {
            ValueStorage::B18(arr) => &mut arr[(h >> (64 - 18)) as usize],
            ValueStorage::B19(arr) => &mut arr[(h >> (64 - 19)) as usize],
            ValueStorage::B20(arr) => &mut arr[(h >> (64 - 20)) as usize],
            ValueStorage::B21(arr) => &mut arr[(h >> (64 - 21)) as usize],
            ValueStorage::B22(arr) => &mut arr[(h >> (64 - 22)) as usize],
            ValueStorage::B23(arr) => &mut arr[(h >> (64 - 23)) as usize],
            ValueStorage::B24(arr) => &mut arr[(h >> (64 - 24)) as usize],
            ValueStorage::B25(arr) => &mut arr[(h >> (64 - 25)) as usize],
        };
        #[cfg(target_arch = "wasm32")]
        let slot = match &mut self.storage {
            ValueStorage::B18(arr) => &mut arr[(h >> (64 - 18)) as usize],
        };
        slot.k = key;
        slot.v = v;
    }

    #[cfg(any(test, feature = "verify-caches"))]
    #[cold]
    #[inline(never)]
    pub(crate) fn take_slot(&mut self, a: u32, b: u32) -> (usize, ValueSlot) {
        debug_assert!(a < Self::MAX_A && b < Self::MAX_B);
        let key = self.gen_tag | ((a as u64) << 31) | (b as u64);
        let h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        #[cfg(not(target_arch = "wasm32"))]
        let (idx, slot) = match &mut self.storage {
            ValueStorage::B18(arr) => {
                let idx = (h >> (64 - 18)) as usize;
                (idx, &mut arr[idx])
            }
            ValueStorage::B19(arr) => {
                let idx = (h >> (64 - 19)) as usize;
                (idx, &mut arr[idx])
            }
            ValueStorage::B20(arr) => {
                let idx = (h >> (64 - 20)) as usize;
                (idx, &mut arr[idx])
            }
            ValueStorage::B21(arr) => {
                let idx = (h >> (64 - 21)) as usize;
                (idx, &mut arr[idx])
            }
            ValueStorage::B22(arr) => {
                let idx = (h >> (64 - 22)) as usize;
                (idx, &mut arr[idx])
            }
            ValueStorage::B23(arr) => {
                let idx = (h >> (64 - 23)) as usize;
                (idx, &mut arr[idx])
            }
            ValueStorage::B24(arr) => {
                let idx = (h >> (64 - 24)) as usize;
                (idx, &mut arr[idx])
            }
            ValueStorage::B25(arr) => {
                let idx = (h >> (64 - 25)) as usize;
                (idx, &mut arr[idx])
            }
        };
        #[cfg(target_arch = "wasm32")]
        let (idx, slot) = match &mut self.storage {
            ValueStorage::B18(arr) => {
                let idx = (h >> (64 - 18)) as usize;
                (idx, &mut arr[idx])
            }
        };
        let prev = *slot;
        *slot = ValueSlot::default();
        (idx, prev)
    }

    #[cfg(any(test, feature = "verify-caches"))]
    #[cold]
    #[inline(never)]
    pub(crate) fn restore_slot(&mut self, idx: usize, prev: ValueSlot) {
        #[cfg(not(target_arch = "wasm32"))]
        match &mut self.storage {
            ValueStorage::B18(arr) => arr[idx] = prev,
            ValueStorage::B19(arr) => arr[idx] = prev,
            ValueStorage::B20(arr) => arr[idx] = prev,
            ValueStorage::B21(arr) => arr[idx] = prev,
            ValueStorage::B22(arr) => arr[idx] = prev,
            ValueStorage::B23(arr) => arr[idx] = prev,
            ValueStorage::B24(arr) => arr[idx] = prev,
            ValueStorage::B25(arr) => arr[idx] = prev,
        }
        #[cfg(target_arch = "wasm32")]
        match &mut self.storage {
            ValueStorage::B18(arr) => arr[idx] = prev,
        }
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        if !self.dirty {
            return;
        }
        self.dirty = false;
        self.gen_tag = self.gen_tag.wrapping_add(Self::GEN_STEP);
        if self.gen_tag == 0 {
            #[cfg(not(target_arch = "wasm32"))]
            match &mut self.storage {
                ValueStorage::B18(arr) => arr.fill(ValueSlot::default()),
                ValueStorage::B19(arr) => arr.fill(ValueSlot::default()),
                ValueStorage::B20(arr) => arr.fill(ValueSlot::default()),
                ValueStorage::B21(arr) => arr.fill(ValueSlot::default()),
                ValueStorage::B22(arr) => arr.fill(ValueSlot::default()),
                ValueStorage::B23(arr) => arr.fill(ValueSlot::default()),
                ValueStorage::B24(arr) => arr.fill(ValueSlot::default()),
                ValueStorage::B25(arr) => arr.fill(ValueSlot::default()),
            }
            #[cfg(target_arch = "wasm32")]
            match &mut self.storage {
                ValueStorage::B18(arr) => arr.fill(ValueSlot::default()),
            }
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
        let slots = self.slots.as_slice();
        let len = slots.len();
        if !self.dirty || len == 0 || ((a | b) & Self::VAL_OOB_MASK) != 0 {
            return None;
        }
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        let key_bits = (u64::from(lo) << 27) | (u64::from(hi) << 1);
        let tag = self.gen_tag | key_bits;
        let slot = slots[self.pos(key_bits) & (len - 1)];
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
        let slots = self.slots.as_mut_slice();
        let len = slots.len();
        if len != 0 {
            slots[idx & (len - 1)] = entry;
        }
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

/// Direct-mapped 32-byte `EvpCache` slot (2 slots per 64B cache line) storing
/// `(fc, sub, vals[0..4]) -> V` for compact `<= 4`-var open binders canonicalized
/// by `CopyCache`. Uses a 32-bit generation counter for O(1) instant `clear()`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EvpSlot {
    pub(crate) vals: [V; 4],
    pub(crate) fc: E,
    pub(crate) sub: u32,
    pub(crate) val: V,
    pub(crate) gen: u32,
}

const _: () = assert!(std::mem::size_of::<EvpSlot>() == 32);

/// Lazily allocated, direct-mapped value-keyed cross-copy binder evaluation cache (`evp`).
pub(crate) struct EvpCache {
    slots: Vec<EvpSlot>,
    mask: usize,
    gen: u32,
    target_bits: u32,
}

impl Default for EvpCache {
    fn default() -> Self {
        Self::with_bits(Self::DEFAULT_BITS)
    }
}

impl EvpCache {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) const DEFAULT_BITS: u32 = 16;
    #[cfg(target_arch = "wasm32")]
    pub(crate) const DEFAULT_BITS: u32 = 14;

    pub(crate) fn with_bits(target_bits: u32) -> Self {
        Self {
            slots: Vec::new(),
            mask: 0,
            gen: 1,
            target_bits,
        }
    }

    #[cold]
    #[inline(never)]
    fn ensure_alloc(&mut self, exprs_len: usize) {
        let cap_bits = (exprs_len / 8)
            .max(1)
            .next_power_of_two()
            .trailing_zeros()
            .max(13);
        let len = 1usize << self.target_bits.min(cap_bits);
        self.slots = vec![EvpSlot::default(); len];
        self.mask = len - 1;
        self.gen = 1;
    }

    #[inline(always)]
    fn hash_small(fc: E, sub: u32, vals: [V; 4]) -> usize {
        let k0 = u64::from(fc) | (u64::from(sub) << 32);
        let k1 = u64::from(vals[0]) | (u64::from(vals[1]) << 32);
        let k2 = u64::from(vals[2]) | (u64::from(vals[3]) << 32);
        let mut h = k0.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= k1.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= k2.wrapping_mul(0x94d0_49bb_1331_11eb);
        h ^= h >> 31;
        h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (h >> 32) as usize
    }

    /// Probe the `<= 4`-variable value-keyed slot. Returns `(slot_idx, cached_val_or_0)`.
    #[inline(always)]
    pub(crate) fn probe_small(
        &mut self,
        fc: E,
        sub: u32,
        vals: [V; 4],
        exprs_len: usize,
    ) -> (usize, V) {
        if self.slots.is_empty() {
            self.ensure_alloc(exprs_len);
        }
        let idx = Self::hash_small(fc, sub, vals) & self.mask;
        let s = &self.slots[idx];
        if s.gen == self.gen && s.fc == fc && s.sub == sub && s.vals == vals {
            (idx, s.val)
        } else {
            (idx, 0)
        }
    }

    #[inline(always)]
    pub(crate) fn put_at(&mut self, idx: usize, fc: E, sub: u32, vals: [V; 4], val: V) {
        debug_assert!(idx < self.slots.len());
        self.slots[idx] = EvpSlot {
            vals,
            fc,
            sub,
            val,
            gen: self.gen,
        };
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        if self.slots.is_empty() {
            return;
        }
        if self.gen == u32::MAX {
            self.slots.fill(EvpSlot::default());
            self.gen = 1;
        } else {
            self.gen += 1;
        }
    }

    pub(crate) fn drop_storage(&mut self) {
        self.slots = Vec::new();
        self.mask = 0;
        self.gen = 1;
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
    fn value_cache_direct_mapped_collision_overwrite_and_get_opt() {
        let mut cache = ValueCache::default();
        let key0 = cache.gen_tag | (1u64 << 31) | 1u64;
        let target_slot = cache.pos(key0);
        let mut colliding = Vec::new();
        for b in 1u32..4_000_000 {
            let k = cache.gen_tag | (1u64 << 31) | u64::from(b);
            if cache.pos(k) == target_slot {
                colliding.push(b);
                if colliding.len() == 2 {
                    break;
                }
            }
        }
        assert_eq!(colliding.len(), 2, "must find 2 keys mapping to one slot");

        // Direct-mapped 16B slot stores and hits first key.
        cache.put(1, colliding[0], 100);
        assert_eq!(cache.get_opt(1, colliding[0]), Some(100));

        // Colliding key cleanly overwrites slot without stale hit.
        cache.put(1, colliding[1], 200);
        assert_eq!(cache.get_opt(1, colliding[0]), None);
        assert_eq!(cache.get_opt(1, colliding[1]), Some(200));

        // In-place update preserves exact key match.
        cache.put(1, colliding[1], 201);
        assert_eq!(cache.get_opt(1, colliding[1]), Some(201));

        cache.clear();
        assert_eq!(cache.get_opt(1, colliding[1]), None);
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

    #[test]
    fn dense_index_and_index_half_cap_limit_transitions_50_to_75_percent() {
        // DenseIndex: grows at 50% while cap < half_cap_limit (4096), then allows up to 75% at 4096.
        let mut dense = DenseIndex::with_half_cap_limit(4_096);
        let mut vals = vec![0u32];
        for i in 1u32..=1_024 {
            let h = mix(i, 17);
            assert_eq!(dense.register(i as usize, h, |j| vals[j] == i), None);
            vals.push(i);
        }
        assert_eq!(
            dense.capacity(),
            4_096,
            "at next_id=1024 with half_cap_limit=4096, 2048 table must grow at 50% to 4096"
        );
        // Reaching 2,500 items (61% load, > 50% and < 75%) must NOT double past 4096.
        for i in 1_025u32..=2_500 {
            let h = mix(i, 17);
            assert_eq!(dense.register(i as usize, h, |j| vals[j] == i), None);
            vals.push(i);
        }
        assert_eq!(
            dense.capacity(),
            4_096,
            "at cap == half_cap_limit (4096), load up to 75% must not double"
        );
        // Reaching 3,072 items (75% load) doubles to 8192.
        for i in 2_501u32..=3_072 {
            let h = mix(i, 17);
            assert_eq!(dense.register(i as usize, h, |j| vals[j] == i), None);
            vals.push(i);
        }
        assert_eq!(dense.capacity(), 8_192);
        // Verify lookup still finds earlier items across resizes.
        assert_eq!(
            dense.register(vals.len(), mix(42, 17), |j| vals[j] == 42),
            Some(42)
        );

        // Index: grows at 50% while cap < half_cap_limit (32_768), then allows up to 75% at 32_768.
        let mut idx = Index::with_half_cap_limit(32_768);
        let mut keys = vec![0u32];
        for i in 1u32..=8_192 {
            let h = mix(i, 29);
            assert_eq!(idx.register(i as usize, h, |j| keys[j] == i), None);
            keys.push(i);
        }
        assert_eq!(idx.entries.len(), 32_768);
        for i in 8_193u32..=20_000 {
            let h = mix(i, 29);
            assert_eq!(idx.register(i as usize, h, |j| keys[j] == i), None);
            keys.push(i);
        }
        assert_eq!(
            idx.entries.len(),
            32_768,
            "Index at cap == half_cap_limit must retain 32_768 up to 75% load"
        );
        assert_eq!(
            idx.lookup(mix(12_345, 29), |j| keys[j] == 12_345),
            Some(12_345)
        );
        // SparseIndex: sparse IDs must not trigger spurious growth; grows 50% below half_cap_limit
        // (32_768) and retains 32_768 up to 75% load, shrinking back to MIN_BITS on clear_and_shrink.
        let mut sparse = SparseIndex::with_half_cap_limit(32_768);
        for k in 0..32usize {
            let sparse_id = (k + 1) * 100_000;
            let h = fold(sparse_id as u32, 7);
            assert_eq!(sparse.register(sparse_id, h, |_| false), None);
        }
        assert_eq!(sparse.len, 32);
        assert_eq!(sparse.storage.len(), 16_384);
        sparse.clear_and_shrink(16_384);
        assert_eq!(sparse.len, 0);

        let mut skeys = vec![0u32];
        for i in 1u32..=8_192 {
            let h = mix(i, 31);
            assert_eq!(sparse.register(i as usize, h, |j| skeys[j] == i), None);
            skeys.push(i);
        }
        assert_eq!(sparse.storage.len(), 32_768);
        for i in 8_193u32..=20_000 {
            let h = mix(i, 31);
            assert_eq!(sparse.register(i as usize, h, |j| skeys[j] == i), None);
            skeys.push(i);
        }
        assert_eq!(sparse.storage.len(), 32_768);
        assert_eq!(
            sparse.register(skeys.len(), mix(12_345, 31), |j| skeys[j] == 12_345),
            Some(12_345)
        );
        sparse.clear_and_shrink(16_384);
        assert_eq!(sparse.storage.len(), 16_384);
        assert_eq!(sparse.len, 0);
    }

    #[test]
    #[should_panic(expected = "DenseStorage capacity exceeded")]
    fn dense_storage_rejects_growth_past_max_bits_instead_of_clamping() {
        let _ = DenseStorage::new_bits(DenseStorage::MAX_BITS + 1);
    }

    #[test]
    fn dense_storage_max_tier_bounds_and_overflow_safe_threshold() {
        let max_cap = 1usize << DenseStorage::MAX_BITS;
        let max_grow_at = DenseIndex::threshold(max_cap, 0);
        assert_eq!(max_grow_at, (max_cap / 4) * 3);
        assert_eq!(SparseIndex::threshold(max_cap, 0), max_grow_at);
        assert!(
            crate::MAX_HEAP_VALS + (2 << 20) < max_grow_at,
            "MAX_HEAP_VALS must stay strictly below max DenseStorage 75% grow_at with headroom"
        );
        assert!(
            crate::MAX_HEAP_ENVS + (2 << 20) < max_grow_at,
            "MAX_HEAP_ENVS must stay strictly below max DenseStorage 75% grow_at with headroom"
        );
    }

    #[test]
    fn value_cache_tiered_upgrade_clears_entries_and_is_monotonic() {
        let mut cache = ValueCache::default();
        assert_eq!(cache.bits(), ValueCache::DEFAULT_BITS);
        cache.put(11, 22, 99);
        assert_eq!(cache.get_opt(11, 22), Some(99));
        assert!(cache.dirty);

        // Downgrade or same-tier upgrade must be a no-op preserving entries.
        cache.upgrade(ValueCache::DEFAULT_BITS);
        assert_eq!(cache.get_opt(11, 22), Some(99));

        #[cfg(not(target_arch = "wasm32"))]
        {
            for target_bits in [20u32, 21, 22] {
                cache.put(33, target_bits, 500 + target_bits);
                assert_eq!(cache.get_opt(33, target_bits), Some(500 + target_bits));
                cache.upgrade(target_bits);
                assert_eq!(cache.bits(), target_bits);
                assert!(!cache.dirty, "upgrade must reset dirty flag");
                assert_eq!(
                    cache.get_opt(33, target_bits),
                    None,
                    "upgrade must discard pre-upgrade entries cleanly"
                );
                cache.put(44, target_bits, 700 + target_bits);
                assert_eq!(cache.get_opt(44, target_bits), Some(700 + target_bits));
                cache.clear();
                assert_eq!(cache.get_opt(44, target_bits), None);
            }
            // Monotonic: requesting a lower tier after upgrading to 22 keeps tier 22.
            cache.upgrade(20);
            assert_eq!(cache.bits(), 22);
        }
    }

    #[test]
    fn evp_cache_o1_clear_generation_wraparound_and_exact_key_match() {
        let mut evp = EvpCache::with_bits(8);
        // Empty clear is a no-op and stays lazily unallocated.
        evp.clear();
        assert!(evp.slots.is_empty());

        let vals = [11, 22, 0, 0];
        let (idx, hit) = evp.probe_small(7, 3, vals, 1024);
        assert_eq!(hit, 0);
        evp.put_at(idx, 7, 3, vals, 99);
        assert_eq!(evp.probe_small(7, 3, vals, 1024).1, 99);
        // Distinct sub, fc, or vals must miss.
        assert_eq!(evp.probe_small(7, 4, vals, 1024).1, 0);
        assert_eq!(evp.probe_small(8, 3, vals, 1024).1, 0);
        assert_eq!(evp.probe_small(7, 3, [11, 23, 0, 0], 1024).1, 0);

        // O(1) clear invalidates prior generation without zeroing slots.
        evp.clear();
        assert_eq!(evp.probe_small(7, 3, vals, 1024).1, 0);

        // Generation wraparound at `u32::MAX` zeroes storage and resets generation to 1.
        let (idx2, _) = evp.probe_small(7, 3, vals, 1024);
        evp.put_at(idx2, 7, 3, vals, 123);
        evp.gen = u32::MAX;
        evp.clear();
        assert_eq!(evp.gen, 1);
        assert_eq!(evp.probe_small(7, 3, vals, 1024).1, 0);

        evp.drop_storage();
        assert!(evp.slots.is_empty());
    }

    #[test]
    fn app_hash_two_wide_bit_identical_across_all_entry_points_and_splits() {
        let f = 0x1234_5679u32;
        let args: Vec<u32> = (1u32..=16)
            .map(|k| k.wrapping_mul(0x9e37_79b1) | 1)
            .collect();

        // Arity 1 and 2 must match specialized `hash2` and `hash3` used by `reg1` / `reg2`.
        assert_eq!(app_hash_slice(f, &args[..1]), hash2(f, args[0]));
        assert_eq!(app_hash_slice(f, &args[..2]), hash3(f, args[0], args[1]));

        for arity in 1..=args.len() {
            let full = &args[..arity];
            let expected = app_hash_slice(f, full);

            // Verify fixed-arity pair loop matches `app_hash_slice`.
            let mut h = app_hash_init(f, full[0]);
            let mut i = 1;
            while i + 1 < arity {
                h = app_hash_pair(h, full[i], full[i + 1]);
                i += 2;
            }
            if i < arity {
                h = app_hash_step(h, full[i]);
            }
            assert_eq!(
                app_hash_finish(h),
                expected,
                "fixed loop mismatch at arity {arity}"
            );

            // Verify every two-slice split `(first, second)` with `first.len() >= 1` matches.
            for split in 1..=arity {
                assert_eq!(
                    app_hash_two_slices(f, &full[..split], &full[split..]),
                    expected,
                    "two-slice seam mismatch at arity={arity}, split={split}"
                );
            }
        }
    }
}
