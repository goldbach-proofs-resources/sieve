//! Pure-safe contiguous 64-bit limb arena (`BigNatSlab`) for `compute.rs`.
//!
//! Replaces per-value heap-allocated `num_bigint::BigUint` objects inside `ComputeScratch`
//! with a flat `Vec<u64>` limb pool + `Vec<(u32, u32)>` span table:
//! - Zero per-bigint `malloc`/`free` during reduction and GC evacuation;
//! - 64-bit native limb arithmetic (`add`, `sub`, `mul_small`, `div_rem_small`,
//!   `bitand`, `bitor`, `bitxor`, `shl`, `shr`, `slice_bits`, `cmp`, `eq`);
//! - Clean conversion to/from `num_bigint::BigUint` for Karatsuba/NTT/GCD in `crate::nat_fast`.

use std::cmp::Ordering;

use num_bigint::BigUint;

use crate::nat::MAX_BITS;

/// Maximum `u64` limbs allowed per `BigNat` (`MAX_BITS / 64`, 2 MiB per value).
pub(crate) const MAX_LIMBS: usize = (MAX_BITS as usize).div_ceil(64);

/// Result of a slab operation that may collapse down to an inline `u64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlabNat {
    Small(u64),
    Slab(u32),
}

/// Contiguous arena of normalized little-endian `u64` limb slices (canonical: no trailing
/// zero limbs, and every stored entry represents a value `> u64::MAX`, i.e. `len >= 2`).
#[derive(Default)]
pub(crate) struct BigNatSlab {
    limbs: Vec<u64>,
    used_limbs: usize,
    spans: Vec<(u32, u32)>,
}

impl BigNatSlab {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.used_limbs = 0;
        self.spans.clear();
    }

    #[inline]
    pub(crate) fn shrink_if_oversized(&mut self, max_limbs: usize, max_spans: usize) {
        self.used_limbs = 0;
        if self.limbs.capacity() > max_limbs {
            self.limbs = Vec::new();
        }
        self.spans.clear();
        if self.spans.capacity() > max_spans {
            self.spans = Vec::new();
        }
    }

    #[inline(always)]
    fn ensure_region(&mut self, st: usize, extra: usize) -> Option<usize> {
        let end = st.checked_add(extra)?;
        if end > self.limbs.len() {
            self.grow_limbs(end);
        }
        Some(end)
    }

    #[cold]
    #[inline(never)]
    fn grow_limbs(&mut self, min_len: usize) {
        let step = (self.limbs.len() >> 2).clamp(64, 65_536);
        let grow_to = min_len.max(self.limbs.len().saturating_add(step));
        self.limbs.resize(grow_to, 0);
    }

    #[inline]
    pub(crate) fn limbs(&self, id: u32) -> &[u64] {
        let (st, ln) = self.spans[id as usize];
        &self.limbs[st as usize..][..ln as usize]
    }

    #[inline]
    pub(crate) fn bit_len(&self, id: u32) -> u64 {
        limbs_bit_len(self.limbs(id))
    }

    /// Copy an existing slab entry from `src` into `self` (used during Cheney GC evacuation).
    #[inline]
    pub(crate) fn copy_from(&mut self, src: &Self, id: u32) -> Option<(u32, usize)> {
        let slice = src.limbs(id);
        let n = slice.len();
        let st = self.used_limbs;
        let st32 = u32::try_from(st).ok()?;
        let ln32 = u32::try_from(n).ok()?;
        let new_id = u32::try_from(self.spans.len()).ok()?;
        let end = self.ensure_region(st, n)?;
        self.limbs[st..end].copy_from_slice(slice);
        self.used_limbs = end;
        self.spans.push((st32, ln32));
        Some((new_id, n.saturating_mul(8)))
    }

    /// Push normalized little-endian `u64` limbs; collapses to `SlabNat::Small(u64)` if `<= u64::MAX`.
    pub(crate) fn push_limbs(&mut self, mut slice: &[u64]) -> Option<(SlabNat, usize)> {
        while slice.last() == Some(&0) {
            slice = &slice[..slice.len() - 1];
        }
        match slice.len() {
            0 => Some((SlabNat::Small(0), 0)),
            1 => Some((SlabNat::Small(slice[0]), 0)),
            n if n > MAX_LIMBS || limbs_bit_len(slice) > MAX_BITS => None,
            n => {
                let st = self.used_limbs;
                let st32 = u32::try_from(st).ok()?;
                let ln32 = u32::try_from(n).ok()?;
                let id = u32::try_from(self.spans.len()).ok()?;
                let end = self.ensure_region(st, n)?;
                self.limbs[st..end].copy_from_slice(slice);
                self.used_limbs = end;
                self.spans.push((st32, ln32));
                Some((SlabNat::Slab(id), n.saturating_mul(8)))
            }
        }
    }

    /// Ingest a `num_bigint::BigUint` into contiguous 64-bit limbs.
    pub(crate) fn push_biguint(&mut self, b: &BigUint) -> Option<(SlabNat, usize)> {
        let bits = b.bits();
        if bits > MAX_BITS {
            return None;
        }
        if bits == 0 {
            return Some((SlabNat::Small(0), 0));
        }
        let st = self.used_limbs;
        let est = (bits as usize).div_ceil(64);
        self.ensure_region(st, est)?;
        let mut written = 0usize;
        for w in b.iter_u64_digits() {
            let pos = st.checked_add(written)?;
            if pos >= self.limbs.len() {
                self.grow_limbs(pos.checked_add(1)?);
            }
            self.limbs[pos] = w;
            written += 1;
        }
        self.finish_pushed_span(st, written)
    }

    /// Convert slab entry to `BigUint` (used only for rare large mul/div/rem/gcd/pow or final readback).
    pub(crate) fn to_biguint(&self, id: u32) -> BigUint {
        limbs_to_biguint(self.limbs(id))
    }

    /// Finalize a limb span written into `self.limbs[st..st + len]`, trimming trailing zero limbs
    /// and collapsing `<= u64::MAX` values to `SlabNat::Small`. Leaves `self.used_limbs` untouched
    /// on collapse or overflow.
    #[inline]
    fn finish_pushed_span(&mut self, st: usize, mut len: usize) -> Option<(SlabNat, usize)> {
        let slice = &self.limbs[st..st + len];
        while len > 0 && slice[len - 1] == 0 {
            len -= 1;
        }
        match len {
            0 => Some((SlabNat::Small(0), 0)),
            1 => Some((SlabNat::Small(self.limbs[st]), 0)),
            n if n > MAX_LIMBS || limbs_bit_len(&self.limbs[st..st + n]) > MAX_BITS => None,
            n => {
                let st32 = u32::try_from(st).ok()?;
                let ln32 = u32::try_from(n).ok()?;
                let id = u32::try_from(self.spans.len()).ok()?;
                self.used_limbs = st + n;
                self.spans.push((st32, ln32));
                Some((SlabNat::Slab(id), n.saturating_mul(8)))
            }
        }
    }

    /// Direct-into-slab addition `limbs(ia) + limbs(ib)` via `split_at_mut` without zeroing output.
    pub(crate) fn push_add_ids(&mut self, ia: u32, ib: u32) -> Option<(SlabNat, usize)> {
        let (sa, la) = self.spans[ia as usize];
        let (sb, lb) = self.spans[ib as usize];
        let ((sh, lh), (sl, ll)) = if la >= lb {
            ((sa as usize, la as usize), (sb as usize, lb as usize))
        } else {
            ((sb as usize, lb as usize), (sa as usize, la as usize))
        };
        if lh > MAX_LIMBS {
            return None;
        }
        let st = self.used_limbs;
        self.ensure_region(st, lh + 1)?;
        let carry = {
            let (prev, tail) = self.limbs.split_at_mut(st);
            let dst = &mut tail[..lh];
            let hi = &prev[sh..sh + lh];
            let lo = &prev[sl..sl + ll];
            let mut carry = false;
            let (dc16, rem16) = dst[..ll].as_chunks_mut::<16>();
            let (hc16, hrem16) = hi[..ll].as_chunks::<16>();
            let (lc16, lrem16) = lo.as_chunks::<16>();
            let n16 = dc16.len();
            let mut idx = 0usize;
            while idx < n16 {
                while idx < n16 {
                    let h = &hc16[idx];
                    let l = &lc16[idx];
                    let s0 = [
                        h[0].wrapping_add(l[0]),
                        h[1].wrapping_add(l[1]),
                        h[2].wrapping_add(l[2]),
                        h[3].wrapping_add(l[3]),
                        h[4].wrapping_add(l[4]),
                        h[5].wrapping_add(l[5]),
                        h[6].wrapping_add(l[6]),
                        h[7].wrapping_add(l[7]),
                    ];
                    let s1 = [
                        h[8].wrapping_add(l[8]),
                        h[9].wrapping_add(l[9]),
                        h[10].wrapping_add(l[10]),
                        h[11].wrapping_add(l[11]),
                        h[12].wrapping_add(l[12]),
                        h[13].wrapping_add(l[13]),
                        h[14].wrapping_add(l[14]),
                        h[15].wrapping_add(l[15]),
                    ];
                    let ov = [
                        (s0[0] < h[0]) | (s1[0] < h[8]),
                        (s0[1] < h[1]) | (s1[1] < h[9]),
                        (s0[2] < h[2]) | (s1[2] < h[10]),
                        (s0[3] < h[3]) | (s1[3] < h[11]),
                        (s0[4] < h[4]) | (s1[4] < h[12]),
                        (s0[5] < h[5]) | (s1[5] < h[13]),
                        (s0[6] < h[6]) | (s1[6] < h[14]),
                        (s0[7] < h[7]) | (s1[7] < h[15]),
                    ];
                    if ov != [false; 8] {
                        break;
                    }
                    let d = &mut dc16[idx];
                    d[..8].copy_from_slice(&s0);
                    d[8..].copy_from_slice(&s1);
                    idx += 1;
                }
                if idx < n16 {
                    carry = add_chunk16_carry(&mut dc16[idx], &hc16[idx], &lc16[idx], carry);
                    idx += 1;
                    while carry && idx < n16 {
                        carry = add_chunk16_carry(&mut dc16[idx], &hc16[idx], &lc16[idx], carry);
                        idx += 1;
                    }
                }
            }
            let (dc, dr) = rem16.as_chunks_mut::<8>();
            let (hc, hr) = hrem16.as_chunks::<8>();
            let (lc, lr) = lrem16.as_chunks::<8>();
            for ((d, h), l) in dc.iter_mut().zip(hc).zip(lc) {
                if !carry {
                    let s = [
                        h[0].wrapping_add(l[0]),
                        h[1].wrapping_add(l[1]),
                        h[2].wrapping_add(l[2]),
                        h[3].wrapping_add(l[3]),
                        h[4].wrapping_add(l[4]),
                        h[5].wrapping_add(l[5]),
                        h[6].wrapping_add(l[6]),
                        h[7].wrapping_add(l[7]),
                    ];
                    let ov = [
                        s[0] < h[0],
                        s[1] < h[1],
                        s[2] < h[2],
                        s[3] < h[3],
                        s[4] < h[4],
                        s[5] < h[5],
                        s[6] < h[6],
                        s[7] < h[7],
                    ];
                    if ov == [false; 8] {
                        *d = s;
                        continue;
                    }
                }
                carry = add_chunk8_carry(d, h, l, carry);
            }
            for ((d, &x), &y) in dr.iter_mut().zip(hr).zip(lr) {
                let (sum, c) = adc_u64(x, y, carry);
                *d = sum;
                carry = c;
            }
            let mut i = ll;
            while carry && i < lh {
                let (sum, c) = hi[i].overflowing_add(1);
                dst[i] = sum;
                carry = c;
                i += 1;
            }
            if i < lh {
                dst[i..].copy_from_slice(&hi[i..]);
            }
            carry
        };
        if carry {
            self.limbs[st + lh] = 1;
            self.finish_pushed_span(st, lh + 1)
        } else {
            self.finish_pushed_span(st, lh)
        }
    }

    /// Direct-into-slab saturating subtraction `limbs(ia).saturating_sub(limbs(ib))`.
    pub(crate) fn push_sub_ids(&mut self, ia: u32, ib: u32) -> Option<(SlabNat, usize)> {
        if limbs_cmp(self.limbs(ia), self.limbs(ib)) != Ordering::Greater {
            return Some((SlabNat::Small(0), 0));
        }
        let (sa, la) = self.spans[ia as usize];
        let (sb, lb) = self.spans[ib as usize];
        let (sa, la, sb, lb) = (sa as usize, la as usize, sb as usize, lb as usize);
        let st = self.used_limbs;
        self.ensure_region(st, la)?;
        {
            let (prev, tail) = self.limbs.split_at_mut(st);
            let dst = &mut tail[..la];
            let a = &prev[sa..sa + la];
            let b = &prev[sb..sb + lb];
            let mut borrow = false;
            let (dc16, rem16) = dst[..lb].as_chunks_mut::<16>();
            let (ac16, arem16) = a[..lb].as_chunks::<16>();
            let (bc16, brem16) = b.as_chunks::<16>();
            let n16 = dc16.len();
            let mut idx = 0usize;
            while idx < n16 {
                while idx < n16 {
                    let x = &ac16[idx];
                    let y = &bc16[idx];
                    let d0 = [
                        x[0].wrapping_sub(y[0]),
                        x[1].wrapping_sub(y[1]),
                        x[2].wrapping_sub(y[2]),
                        x[3].wrapping_sub(y[3]),
                        x[4].wrapping_sub(y[4]),
                        x[5].wrapping_sub(y[5]),
                        x[6].wrapping_sub(y[6]),
                        x[7].wrapping_sub(y[7]),
                    ];
                    let d1 = [
                        x[8].wrapping_sub(y[8]),
                        x[9].wrapping_sub(y[9]),
                        x[10].wrapping_sub(y[10]),
                        x[11].wrapping_sub(y[11]),
                        x[12].wrapping_sub(y[12]),
                        x[13].wrapping_sub(y[13]),
                        x[14].wrapping_sub(y[14]),
                        x[15].wrapping_sub(y[15]),
                    ];
                    let uf = [
                        (x[0] < y[0]) | (x[8] < y[8]),
                        (x[1] < y[1]) | (x[9] < y[9]),
                        (x[2] < y[2]) | (x[10] < y[10]),
                        (x[3] < y[3]) | (x[11] < y[11]),
                        (x[4] < y[4]) | (x[12] < y[12]),
                        (x[5] < y[5]) | (x[13] < y[13]),
                        (x[6] < y[6]) | (x[14] < y[14]),
                        (x[7] < y[7]) | (x[15] < y[15]),
                    ];
                    if uf != [false; 8] {
                        break;
                    }
                    let d = &mut dc16[idx];
                    d[..8].copy_from_slice(&d0);
                    d[8..].copy_from_slice(&d1);
                    idx += 1;
                }
                if idx < n16 {
                    borrow = sub_chunk16_borrow(&mut dc16[idx], &ac16[idx], &bc16[idx], borrow);
                    idx += 1;
                    while borrow && idx < n16 {
                        borrow = sub_chunk16_borrow(&mut dc16[idx], &ac16[idx], &bc16[idx], borrow);
                        idx += 1;
                    }
                }
            }
            let (dc, dr) = rem16.as_chunks_mut::<8>();
            let (ac, ar) = arem16.as_chunks::<8>();
            let (bc, br) = brem16.as_chunks::<8>();
            for ((d, x), y) in dc.iter_mut().zip(ac).zip(bc) {
                if !borrow {
                    let diff = [
                        x[0].wrapping_sub(y[0]),
                        x[1].wrapping_sub(y[1]),
                        x[2].wrapping_sub(y[2]),
                        x[3].wrapping_sub(y[3]),
                        x[4].wrapping_sub(y[4]),
                        x[5].wrapping_sub(y[5]),
                        x[6].wrapping_sub(y[6]),
                        x[7].wrapping_sub(y[7]),
                    ];
                    let uf = [
                        x[0] < y[0],
                        x[1] < y[1],
                        x[2] < y[2],
                        x[3] < y[3],
                        x[4] < y[4],
                        x[5] < y[5],
                        x[6] < y[6],
                        x[7] < y[7],
                    ];
                    if uf == [false; 8] {
                        *d = diff;
                        continue;
                    }
                }
                borrow = sub_chunk8_borrow(d, x, y, borrow);
            }
            for ((d, &x), &y) in dr.iter_mut().zip(ar).zip(br) {
                let (diff, c) = sbb_u64(x, y, borrow);
                *d = diff;
                borrow = c;
            }
            let mut i = lb;
            while borrow && i < la {
                let (d, c) = a[i].overflowing_sub(1);
                dst[i] = d;
                borrow = c;
                i += 1;
            }
            if i < la {
                dst[i..].copy_from_slice(&a[i..]);
            }
        }
        self.finish_pushed_span(st, la)
    }

    /// Direct-into-slab `limbs(id) + y` (zero temporary `Vec`).
    pub(crate) fn push_add_small_id(&mut self, id: u32, y: u64) -> Option<(SlabNat, usize)> {
        let (sa, la) = self.spans[id as usize];
        let (sa, la) = (sa as usize, la as usize);
        if la > MAX_LIMBS {
            return None;
        }
        let st = self.used_limbs;
        self.ensure_region(st, la + 1)?;
        let carry = {
            let (prev, tail) = self.limbs.split_at_mut(st);
            let dst = &mut tail[..la];
            let src = &prev[sa..sa + la];
            let mut carry = y;
            let mut i = 0usize;
            while carry != 0 && i < la {
                let (sum, c) = src[i].overflowing_add(carry);
                dst[i] = sum;
                carry = u64::from(c);
                i += 1;
            }
            if i < la {
                dst[i..].copy_from_slice(&src[i..]);
            }
            carry
        };
        if carry != 0 {
            self.limbs[st + la] = carry;
            self.finish_pushed_span(st, la + 1)
        } else {
            self.finish_pushed_span(st, la)
        }
    }

    /// Direct-into-slab `limbs(id).saturating_sub(y)` (zero temporary `Vec`).
    pub(crate) fn push_sub_small_id(&mut self, id: u32, y: u64) -> Option<(SlabNat, usize)> {
        let (sa, la) = self.spans[id as usize];
        let (sa, la) = (sa as usize, la as usize);
        if la == 0 {
            return Some((SlabNat::Small(0), 0));
        }
        let st = self.used_limbs;
        self.ensure_region(st, la)?;
        let underflow = {
            let (prev, tail) = self.limbs.split_at_mut(st);
            let dst = &mut tail[..la];
            let src = &prev[sa..sa + la];
            let mut borrow = y;
            let mut i = 0usize;
            while borrow != 0 && i < la {
                let (diff, b) = src[i].overflowing_sub(borrow);
                dst[i] = diff;
                borrow = u64::from(b);
                i += 1;
            }
            if borrow != 0 {
                true
            } else {
                if i < la {
                    dst[i..].copy_from_slice(&src[i..]);
                }
                false
            }
        };
        if underflow {
            Some((SlabNat::Small(0), 0))
        } else {
            self.finish_pushed_span(st, la)
        }
    }

    /// Direct-into-slab `limbs(id) * y` (zero temporary `Vec`).
    pub(crate) fn push_mul_small_id(&mut self, id: u32, y: u64) -> Option<(SlabNat, usize)> {
        if y == 0 {
            return Some((SlabNat::Small(0), 0));
        }
        let (sa, la) = self.spans[id as usize];
        let (sa, la) = (sa as usize, la as usize);
        if la == 0 {
            return Some((SlabNat::Small(0), 0));
        }
        let st = self.used_limbs;
        self.ensure_region(st, la + 1)?;
        let carry = {
            let (prev, tail) = self.limbs.split_at_mut(st);
            let dst = &mut tail[..la];
            let src = &prev[sa..sa + la];
            let mut carry = 0u128;
            let y128 = u128::from(y);
            for (d, &w) in dst.iter_mut().zip(src) {
                let prod = u128::from(w) * y128 + carry;
                *d = prod as u64;
                carry = prod >> 64;
            }
            carry as u64
        };
        if carry != 0 {
            self.limbs[st + la] = carry;
            self.finish_pushed_span(st, la + 1)
        } else {
            self.finish_pushed_span(st, la)
        }
    }

    /// Direct-into-slab `limbs(id) / y` (zero temporary `Vec`).
    pub(crate) fn push_div_small_id(&mut self, id: u32, y: u64) -> Option<(SlabNat, usize)> {
        if y == 0 {
            return Some((SlabNat::Small(0), 0));
        }
        if y == 1 {
            return Some((SlabNat::Slab(id), 0));
        }
        let (sa, la) = self.spans[id as usize];
        let (sa, la) = (sa as usize, la as usize);
        if la == 0 {
            return Some((SlabNat::Small(0), 0));
        }
        let st = self.used_limbs;
        self.ensure_region(st, la)?;
        {
            let (prev, tail) = self.limbs.split_at_mut(st);
            let dst = &mut tail[..la];
            let src = &prev[sa..sa + la];
            let mut rem = 0u128;
            let d = u128::from(y);
            for i in (0..la).rev() {
                let cur = (rem << 64) | u128::from(src[i]);
                dst[i] = (cur / d) as u64;
                rem = cur % d;
            }
        }
        self.finish_pushed_span(st, la)
    }

    /// Direct-into-slab `limbs(id) << shift` (bounded by `MAX_BITS`, zero temporary `Vec`).
    pub(crate) fn push_shl_id(&mut self, id: u32, shift: u32) -> Option<(SlabNat, usize)> {
        let bits = self.bit_len(id);
        if bits == 0 {
            return Some((SlabNat::Small(0), 0));
        }
        if bits.checked_add(u64::from(shift))? > MAX_BITS {
            return None;
        }
        if shift == 0 {
            return Some((SlabNat::Slab(id), 0));
        }
        let (sa, la) = self.spans[id as usize];
        let (sa, la) = (sa as usize, la as usize);
        let word = (shift / 64) as usize;
        let bit = shift % 64;
        let out_len = word.checked_add(la)?.checked_add(usize::from(bit != 0))?;
        let st = self.used_limbs;
        self.ensure_region(st, out_len)?;
        {
            let (prev, tail) = self.limbs.split_at_mut(st);
            let dst = &mut tail[..out_len];
            let src = &prev[sa..sa + la];
            dst[..word].fill(0);
            if bit == 0 {
                dst[word..word + la].copy_from_slice(src);
            } else {
                let r = 64 - bit;
                let mut carry = 0u64;
                for (d, &w) in dst[word..word + la].iter_mut().zip(src) {
                    *d = (w << bit) | carry;
                    carry = w >> r;
                }
                dst[word + la] = carry;
            }
        }
        self.finish_pushed_span(st, out_len)
    }

    /// Direct-into-slab bitwise AND `limbs(ia) & limbs(ib)`.
    /// Uses explicit 8-limb fixed chunks so LLVM SLP vectorization emits SIMD even in
    /// PGO-cold functions where `LoopVectorize` is disabled.
    pub(crate) fn push_bitand_ids(&mut self, ia: u32, ib: u32) -> Option<(SlabNat, usize)> {
        let (sa, la) = self.spans[ia as usize];
        let (sb, lb) = self.spans[ib as usize];
        let n = (la as usize).min(lb as usize);
        let (sa, sb) = (sa as usize, sb as usize);
        let st = self.used_limbs;
        self.ensure_region(st, n)?;
        {
            let (prev, tail) = self.limbs.split_at_mut(st);
            let dst = &mut tail[..n];
            let a = &prev[sa..sa + n];
            let b = &prev[sb..sb + n];
            let (dc16, rem16) = dst.as_chunks_mut::<16>();
            let (ac16, arem16) = a.as_chunks::<16>();
            let (bc16, brem16) = b.as_chunks::<16>();
            for ((d, x), y) in dc16.iter_mut().zip(ac16).zip(bc16) {
                *d = [
                    x[0] & y[0],
                    x[1] & y[1],
                    x[2] & y[2],
                    x[3] & y[3],
                    x[4] & y[4],
                    x[5] & y[5],
                    x[6] & y[6],
                    x[7] & y[7],
                    x[8] & y[8],
                    x[9] & y[9],
                    x[10] & y[10],
                    x[11] & y[11],
                    x[12] & y[12],
                    x[13] & y[13],
                    x[14] & y[14],
                    x[15] & y[15],
                ];
            }
            let (dc, dr) = rem16.as_chunks_mut::<8>();
            let (ac, ar) = arem16.as_chunks::<8>();
            let (bc, br) = brem16.as_chunks::<8>();
            for ((d, x), y) in dc.iter_mut().zip(ac).zip(bc) {
                *d = [
                    x[0] & y[0],
                    x[1] & y[1],
                    x[2] & y[2],
                    x[3] & y[3],
                    x[4] & y[4],
                    x[5] & y[5],
                    x[6] & y[6],
                    x[7] & y[7],
                ];
            }
            for ((d, &x), &y) in dr.iter_mut().zip(ar).zip(br) {
                *d = x & y;
            }
        }
        self.finish_pushed_span(st, n)
    }

    /// Direct-into-slab bitwise OR `limbs(ia) | limbs(ib)`.
    pub(crate) fn push_bitor_ids(&mut self, ia: u32, ib: u32) -> Option<(SlabNat, usize)> {
        let (sa, la) = self.spans[ia as usize];
        let (sb, lb) = self.spans[ib as usize];
        let ((sh, lh), (sl, ll)) = if la >= lb {
            ((sa as usize, la as usize), (sb as usize, lb as usize))
        } else {
            ((sb as usize, lb as usize), (sa as usize, la as usize))
        };
        let st = self.used_limbs;
        self.ensure_region(st, lh)?;
        {
            let (prev, tail) = self.limbs.split_at_mut(st);
            let dst = &mut tail[..lh];
            let hi = &prev[sh..sh + lh];
            let lo = &prev[sl..sl + ll];
            let (dc16, rem16) = dst[..ll].as_chunks_mut::<16>();
            let (hc16, hrem16) = hi[..ll].as_chunks::<16>();
            let (lc16, lrem16) = lo.as_chunks::<16>();
            for ((d, x), y) in dc16.iter_mut().zip(hc16).zip(lc16) {
                *d = [
                    x[0] | y[0],
                    x[1] | y[1],
                    x[2] | y[2],
                    x[3] | y[3],
                    x[4] | y[4],
                    x[5] | y[5],
                    x[6] | y[6],
                    x[7] | y[7],
                    x[8] | y[8],
                    x[9] | y[9],
                    x[10] | y[10],
                    x[11] | y[11],
                    x[12] | y[12],
                    x[13] | y[13],
                    x[14] | y[14],
                    x[15] | y[15],
                ];
            }
            let (dc, dr) = rem16.as_chunks_mut::<8>();
            let (hc, hr) = hrem16.as_chunks::<8>();
            let (lc, lr) = lrem16.as_chunks::<8>();
            for ((d, x), y) in dc.iter_mut().zip(hc).zip(lc) {
                *d = [
                    x[0] | y[0],
                    x[1] | y[1],
                    x[2] | y[2],
                    x[3] | y[3],
                    x[4] | y[4],
                    x[5] | y[5],
                    x[6] | y[6],
                    x[7] | y[7],
                ];
            }
            for ((d, &x), &y) in dr.iter_mut().zip(hr).zip(lr) {
                *d = x | y;
            }
            dst[ll..].copy_from_slice(&hi[ll..]);
        }
        self.finish_pushed_span(st, lh)
    }

    /// Direct-into-slab bitwise XOR `limbs(ia) ^ limbs(ib)`.
    pub(crate) fn push_bitxor_ids(&mut self, ia: u32, ib: u32) -> Option<(SlabNat, usize)> {
        let (sa, la) = self.spans[ia as usize];
        let (sb, lb) = self.spans[ib as usize];
        let ((sh, lh), (sl, ll)) = if la >= lb {
            ((sa as usize, la as usize), (sb as usize, lb as usize))
        } else {
            ((sb as usize, lb as usize), (sa as usize, la as usize))
        };
        let st = self.used_limbs;
        self.ensure_region(st, lh)?;
        {
            let (prev, tail) = self.limbs.split_at_mut(st);
            let dst = &mut tail[..lh];
            let hi = &prev[sh..sh + lh];
            let lo = &prev[sl..sl + ll];
            let (dc16, rem16) = dst[..ll].as_chunks_mut::<16>();
            let (hc16, hrem16) = hi[..ll].as_chunks::<16>();
            let (lc16, lrem16) = lo.as_chunks::<16>();
            for ((d, x), y) in dc16.iter_mut().zip(hc16).zip(lc16) {
                *d = [
                    x[0] ^ y[0],
                    x[1] ^ y[1],
                    x[2] ^ y[2],
                    x[3] ^ y[3],
                    x[4] ^ y[4],
                    x[5] ^ y[5],
                    x[6] ^ y[6],
                    x[7] ^ y[7],
                    x[8] ^ y[8],
                    x[9] ^ y[9],
                    x[10] ^ y[10],
                    x[11] ^ y[11],
                    x[12] ^ y[12],
                    x[13] ^ y[13],
                    x[14] ^ y[14],
                    x[15] ^ y[15],
                ];
            }
            let (dc, dr) = rem16.as_chunks_mut::<8>();
            let (hc, hr) = hrem16.as_chunks::<8>();
            let (lc, lr) = lrem16.as_chunks::<8>();
            for ((d, x), y) in dc.iter_mut().zip(hc).zip(lc) {
                *d = [
                    x[0] ^ y[0],
                    x[1] ^ y[1],
                    x[2] ^ y[2],
                    x[3] ^ y[3],
                    x[4] ^ y[4],
                    x[5] ^ y[5],
                    x[6] ^ y[6],
                    x[7] ^ y[7],
                ];
            }
            for ((d, &x), &y) in dr.iter_mut().zip(hr).zip(lr) {
                *d = x ^ y;
            }
            dst[ll..].copy_from_slice(&hi[ll..]);
        }
        self.finish_pushed_span(st, lh)
    }

    /// Direct-into-slab fused `((limbs(ia) >> shift) & ((1 << max_bits) - 1)) & limbs(ib)`.
    pub(crate) fn push_shifted_masked_bitand_ids(
        &mut self,
        ia: u32,
        shift: u64,
        max_bits: Option<u32>,
        ib: u32,
    ) -> Option<(SlabNat, usize)> {
        let Ok(word_shift) = usize::try_from(shift / 64) else {
            return Some((SlabNat::Small(0), 0));
        };
        let (sa, la) = self.spans[ia as usize];
        let (sb, lb) = self.spans[ib as usize];
        let (sa, la, sb, lb) = (sa as usize, la as usize, sb as usize, lb as usize);
        if word_shift >= la || lb == 0 {
            return Some((SlabNat::Small(0), 0));
        }
        let avail = la - word_shift;
        let (n, top_word_idx, top_mask) = if let Some(mb) = max_bits {
            if mb == 0 {
                return Some((SlabNat::Small(0), 0));
            }
            let max_words = (mb as usize).div_ceil(64);
            let rem = mb % 64;
            let tm = if rem == 0 {
                u64::MAX
            } else {
                (1u64 << rem) - 1
            };
            (avail.min(lb).min(max_words), max_words - 1, tm)
        } else {
            (avail.min(lb), usize::MAX, u64::MAX)
        };
        if n == 0 {
            return Some((SlabNat::Small(0), 0));
        }
        let bit_shift = (shift % 64) as u32;
        let st = self.used_limbs;
        self.ensure_region(st, n)?;
        {
            let (prev, tail) = self.limbs.split_at_mut(st);
            let dst = &mut tail[..n];
            let a = &prev[sa..sa + la];
            let mask = &prev[sb..sb + lb];
            if bit_shift == 0 {
                let (dc, dr) = dst.as_chunks_mut::<8>();
                let (xc, xr) = a[word_shift..word_shift + n].as_chunks::<8>();
                let (mc, mr) = mask[..n].as_chunks::<8>();
                for ((d, x), m) in dc.iter_mut().zip(xc).zip(mc) {
                    *d = [
                        x[0] & m[0],
                        x[1] & m[1],
                        x[2] & m[2],
                        x[3] & m[3],
                        x[4] & m[4],
                        x[5] & m[5],
                        x[6] & m[6],
                        x[7] & m[7],
                    ];
                }
                for ((d, &x), &m) in dr.iter_mut().zip(xr).zip(mr) {
                    *d = x & m;
                }
            } else {
                let r = bit_shift;
                let l = 64 - r;
                let n_full = n.min(la - word_shift - 1);
                let (dc, dr) = dst[..n_full].as_chunks_mut::<8>();
                let (loc, lor) = a[word_shift..word_shift + n_full].as_chunks::<8>();
                let (hic, hir) = a[word_shift + 1..word_shift + 1 + n_full].as_chunks::<8>();
                let (mc, mr) = mask[..n_full].as_chunks::<8>();
                for (((d, lo), hi), m) in dc.iter_mut().zip(loc).zip(hic).zip(mc) {
                    *d = [
                        ((lo[0] >> r) | (hi[0] << l)) & m[0],
                        ((lo[1] >> r) | (hi[1] << l)) & m[1],
                        ((lo[2] >> r) | (hi[2] << l)) & m[2],
                        ((lo[3] >> r) | (hi[3] << l)) & m[3],
                        ((lo[4] >> r) | (hi[4] << l)) & m[4],
                        ((lo[5] >> r) | (hi[5] << l)) & m[5],
                        ((lo[6] >> r) | (hi[6] << l)) & m[6],
                        ((lo[7] >> r) | (hi[7] << l)) & m[7],
                    ];
                }
                for (((d, &lo), &hi), &m) in dr.iter_mut().zip(lor).zip(hir).zip(mr) {
                    *d = ((lo >> r) | (hi << l)) & m;
                }
                if n_full < n {
                    dst[n_full] = (a[word_shift + n_full] >> r) & mask[n_full];
                }
            }
            if top_word_idx < n {
                dst[top_word_idx] &= top_mask;
            }
        }
        self.finish_pushed_span(st, n)
    }

    /// Direct-into-slab materialization of a strictly ascending list of bit positions
    /// (typically produced by intersecting a shifted operand against a sparse mask).
    pub(crate) fn push_sparse_bit_positions(
        &mut self,
        positions: &[u32],
    ) -> Option<(SlabNat, usize)> {
        let Some(&last_pos32) = positions.last() else {
            return Some((SlabNat::Small(0), 0));
        };
        let last_pos = last_pos32 as usize;
        if (last_pos as u64) >= MAX_BITS {
            return None;
        }
        if last_pos < 64 {
            let mut acc = 0u64;
            for &pos32 in positions {
                acc |= 1u64 << (pos32 & 63);
            }
            return Some((SlabNat::Small(acc), 0));
        }
        let n = (last_pos >> 6) + 1;
        if n > MAX_LIMBS {
            return None;
        }
        let st = self.used_limbs;
        let st32 = u32::try_from(st).ok()?;
        let ln32 = u32::try_from(n).ok()?;
        let id = u32::try_from(self.spans.len()).ok()?;
        let end = self.ensure_region(st, n)?;
        let dst = &mut self.limbs[st..end];
        dst.fill(0);
        for &pos32 in positions {
            let p = pos32 as usize;
            dst[p >> 6] |= 1u64 << (p & 63);
        }
        self.used_limbs = end;
        self.spans.push((st32, ln32));
        Some((SlabNat::Slab(id), n.saturating_mul(8)))
    }

    /// Direct-into-slab disjoint sparse splice `short * sparse_long`, where every adjacent
    /// bit in `positions` is strictly ascending and spaced by `>= limbs_bit_len(short)`.
    pub(crate) fn push_mul_disjoint_sparse_slice(
        &mut self,
        short: &[u64],
        long_len: usize,
        positions: &[u32],
    ) -> Option<(SlabNat, usize)> {
        let slen = short.len();
        let Some(&last_pos) = positions.last() else {
            return Some((SlabNat::Small(0), 0));
        };
        if slen == 0 || long_len == 0 {
            return Some((SlabNat::Small(0), 0));
        }
        let out_len = slen.checked_add(long_len)?;
        if out_len > MAX_LIMBS + 1 {
            return None;
        }
        let max_end = ((last_pos as usize) >> 6)
            .checked_add(slen)?
            .checked_add(1)?
            .min(out_len);
        let st = self.used_limbs;
        self.ensure_region(st, max_end)?;
        let dst = &mut self.limbs[st..st + max_end];
        dst.fill(0);
        splice_disjoint_sparse(short, positions, dst);
        self.finish_pushed_span(st, max_end)
    }

    /// Direct-into-slab disjoint sparse splice `limbs(short_id) * sparse_long` using
    /// `split_at_mut` so zero intermediate scratch buffer is touched.
    pub(crate) fn push_mul_disjoint_sparse_id(
        &mut self,
        short_id: u32,
        long_len: usize,
        positions: &[u32],
    ) -> Option<(SlabNat, usize)> {
        let (s_st, s_ln) = self.spans[short_id as usize];
        let slen = s_ln as usize;
        let Some(&last_pos) = positions.last() else {
            return Some((SlabNat::Small(0), 0));
        };
        if slen == 0 || long_len == 0 {
            return Some((SlabNat::Small(0), 0));
        }
        let out_len = slen.checked_add(long_len)?;
        if out_len > MAX_LIMBS + 1 {
            return None;
        }
        let max_end = ((last_pos as usize) >> 6)
            .checked_add(slen)?
            .checked_add(1)?
            .min(out_len);
        let st = self.used_limbs;
        self.ensure_region(st, max_end)?;
        {
            let (prev, tail) = self.limbs.split_at_mut(st);
            let dst = &mut tail[..max_end];
            dst.fill(0);
            let short = &prev[s_st as usize..s_st as usize + slen];
            splice_disjoint_sparse(short, positions, dst);
        }
        self.finish_pushed_span(st, max_end)
    }
}

#[inline(always)]
fn adc_u64(x: u64, y: u64, carry: bool) -> (u64, bool) {
    let (s1, c1) = x.overflowing_add(y);
    let (s2, c2) = s1.overflowing_add(u64::from(carry));
    (s2, c1 | c2)
}

#[inline(always)]
fn sbb_u64(x: u64, y: u64, borrow: bool) -> (u64, bool) {
    let (d1, b1) = x.overflowing_sub(y);
    let (d2, b2) = d1.overflowing_sub(u64::from(borrow));
    (d2, b1 | b2)
}

#[inline(never)]
fn add_chunk16_carry(d: &mut [u64; 16], h: &[u64; 16], l: &[u64; 16], mut carry: bool) -> bool {
    for k in 0..16 {
        let (sum, c) = adc_u64(h[k], l[k], carry);
        d[k] = sum;
        carry = c;
    }
    carry
}

#[inline(never)]
fn add_chunk8_carry(d: &mut [u64; 8], h: &[u64; 8], l: &[u64; 8], mut carry: bool) -> bool {
    for k in 0..8 {
        let (sum, c) = adc_u64(h[k], l[k], carry);
        d[k] = sum;
        carry = c;
    }
    carry
}

#[inline(never)]
fn sub_chunk16_borrow(d: &mut [u64; 16], x: &[u64; 16], y: &[u64; 16], mut borrow: bool) -> bool {
    for k in 0..16 {
        let (diff, c) = sbb_u64(x[k], y[k], borrow);
        d[k] = diff;
        borrow = c;
    }
    borrow
}

#[inline(never)]
fn sub_chunk8_borrow(d: &mut [u64; 8], x: &[u64; 8], y: &[u64; 8], mut borrow: bool) -> bool {
    for k in 0..8 {
        let (diff, c) = sbb_u64(x[k], y[k], borrow);
        d[k] = diff;
        borrow = c;
    }
    borrow
}

/// Splice strictly-ascending disjoint bit-shifted copies of `short` into zeroed `out`.
/// Hoists `short` limbs into loop-invariant vectors and avoids stride-64B gather/scatter
/// even under Init+Std PGO.
#[inline]
fn splice_disjoint_sparse(short: &[u64], positions: &[u32], out: &mut [u64]) {
    let slen = short.len();
    let n = slen - 1;
    if (12..16).contains(&n) {
        splice_disjoint_sparse_12_15(short, n, positions, out);
    } else if n < 12 {
        splice_disjoint_sparse_lt12(short, n, positions, out);
    } else {
        splice_disjoint_sparse_wide(short, n, positions, out);
    }
}

/// Vectorized loop-free splice for `slen in 13..=16` (`n = slen - 1 in 12..=15`, e.g.
/// `769..=1024`-bit multiplicands).
///
/// Writes `seg[1..9]` (`&mut [u64; 8]`) and `seg[9..13]` (`&mut [u64; 4]`) BEFORE the scalar
/// `seg[0] |= ...` update so LLVM SLP vectorizes the exact 8-limb and 4-limb shift-OR groups
/// cleanly under both Native and PGO-cold (without fusing `seg[0]` into `seg[1..8]`).
#[inline(never)]
fn splice_disjoint_sparse_12_15(short: &[u64], n: usize, positions: &[u32], out: &mut [u64]) {
    let slen = n + 1;
    assert!((13..=16).contains(&slen) && short.len() == slen);
    let lo8: &[u64; 8] = short[0..8].try_into().unwrap();
    let hi8: &[u64; 8] = short[1..9].try_into().unwrap();
    let lo4: &[u64; 4] = short[8..12].try_into().unwrap();
    let hi4: &[u64; 4] = short[9..13].try_into().unwrap();
    let s0 = short[0];
    let s_last = short[n];
    let tail = n - 12;
    for &pos32 in positions {
        let pos = pos32 as usize;
        let j = pos >> 6;
        let tz = (pos & 63) as u32;
        if tz == 0 {
            let seg = &mut out[j..j + slen];
            let d8: &mut [u64; 8] = (&mut seg[..8]).try_into().unwrap();
            *d8 = *lo8;
            let d4: &mut [u64; 4] = (&mut seg[8..12]).try_into().unwrap();
            *d4 = *lo4;
            seg[12] = short[12];
            if tail != 0 {
                seg[13] = short[13];
                if tail >= 2 {
                    seg[14] = short[14];
                    if tail >= 3 {
                        seg[15] = short[15];
                    }
                }
            }
        } else {
            let r = 64 - tz;
            let seg = &mut out[j..=j + slen];
            let d8: &mut [u64; 8] = (&mut seg[1..9]).try_into().unwrap();
            *d8 = [
                (lo8[0] >> r) | (hi8[0] << tz),
                (lo8[1] >> r) | (hi8[1] << tz),
                (lo8[2] >> r) | (hi8[2] << tz),
                (lo8[3] >> r) | (hi8[3] << tz),
                (lo8[4] >> r) | (hi8[4] << tz),
                (lo8[5] >> r) | (hi8[5] << tz),
                (lo8[6] >> r) | (hi8[6] << tz),
                (lo8[7] >> r) | (hi8[7] << tz),
            ];
            let d4: &mut [u64; 4] = (&mut seg[9..13]).try_into().unwrap();
            *d4 = [
                (lo4[0] >> r) | (hi4[0] << tz),
                (lo4[1] >> r) | (hi4[1] << tz),
                (lo4[2] >> r) | (hi4[2] << tz),
                (lo4[3] >> r) | (hi4[3] << tz),
            ];
            if tail != 0 {
                seg[13] = (short[12] >> r) | (short[13] << tz);
                if tail >= 2 {
                    seg[14] = (short[13] >> r) | (short[14] << tz);
                    if tail >= 3 {
                        seg[15] = (short[14] >> r) | (short[15] << tz);
                    }
                }
            }
            seg[0] |= s0 << tz;
            seg[slen] = s_last >> r;
        }
    }
}

#[inline(never)]
fn splice_disjoint_sparse_lt12(short: &[u64], n: usize, positions: &[u32], out: &mut [u64]) {
    let slen = n + 1;
    let s0 = short[0];
    let s_last = short[n];
    for &pos32 in positions {
        let pos = pos32 as usize;
        let j = pos >> 6;
        let tz = (pos & 63) as u32;
        if tz == 0 {
            out[j..j + slen].copy_from_slice(short);
        } else {
            let r = 64 - tz;
            let seg = &mut out[j..=j + slen];
            let mid = &mut seg[1..slen];
            let mut i = 0usize;
            if n >= 8 {
                let s = &short[..9];
                mid[..8].copy_from_slice(&[
                    (s[0] >> r) | (s[1] << tz),
                    (s[1] >> r) | (s[2] << tz),
                    (s[2] >> r) | (s[3] << tz),
                    (s[3] >> r) | (s[4] << tz),
                    (s[4] >> r) | (s[5] << tz),
                    (s[5] >> r) | (s[6] << tz),
                    (s[6] >> r) | (s[7] << tz),
                    (s[7] >> r) | (s[8] << tz),
                ]);
                i = 8;
            }
            if i + 4 <= n {
                let s = &short[i..i + 5];
                mid[i..i + 4].copy_from_slice(&[
                    (s[0] >> r) | (s[1] << tz),
                    (s[1] >> r) | (s[2] << tz),
                    (s[2] >> r) | (s[3] << tz),
                    (s[3] >> r) | (s[4] << tz),
                ]);
                i += 4;
            }
            while i < n {
                mid[i] = (short[i] >> r) | (short[i + 1] << tz);
                i += 1;
            }
            seg[0] |= s0 << tz;
            seg[slen] = s_last >> r;
        }
    }
}

#[cold]
#[inline(never)]
fn splice_disjoint_sparse_wide(short: &[u64], n: usize, positions: &[u32], out: &mut [u64]) {
    let slen = n + 1;
    for &pos32 in positions {
        let pos = pos32 as usize;
        let j = pos >> 6;
        let tz = (pos & 63) as u32;
        if tz == 0 {
            out[j..j + slen].copy_from_slice(short);
        } else {
            let r = 64 - tz;
            let seg = &mut out[j..=j + slen];
            seg[0] |= short[0] << tz;
            for i in 0..n {
                seg[1 + i] = (short[i] >> r) | (short[i + 1] << tz);
            }
            seg[slen] = short[n] >> r;
        }
    }
}

#[inline]
pub(crate) fn limbs_bit_len(xs: &[u64]) -> u64 {
    let Some(&top) = xs.last() else {
        return 0;
    };
    let top_bits = u64::from(64 - top.leading_zeros());
    ((xs.len() as u64) - 1) * 64 + top_bits
}

pub(crate) fn limbs_to_biguint(xs: &[u64]) -> BigUint {
    if xs.is_empty() {
        return BigUint::default();
    }
    let mut digits = Vec::with_capacity(xs.len() * 2);
    for &w in xs {
        digits.push(w as u32);
        digits.push((w >> 32) as u32);
    }
    BigUint::new(digits)
}

#[inline]
pub(crate) fn limbs_cmp(a: &[u64], b: &[u64]) -> Ordering {
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

/// Return the low 64 bits of `xs >> shift` without allocating.
#[inline]
pub(crate) fn limbs_shr_to_u64(xs: &[u64], shift: u64) -> u64 {
    let Ok(word) = usize::try_from(shift / 64) else {
        return 0;
    };
    if word >= xs.len() {
        return 0;
    }
    let bit = (shift % 64) as u32;
    let lo = xs[word];
    if bit == 0 {
        lo
    } else {
        let hi = xs.get(word + 1).copied().unwrap_or(0);
        (lo >> bit) | (hi << (64 - bit))
    }
}

/// Extract `(xs >> shift) & ((1 << width) - 1)` into normalized 64-bit limbs, reusing `out`.
pub(crate) fn limbs_slice_bits_into(
    xs: &[u64],
    shift: u64,
    width: u32,
    out: &mut Vec<u64>,
) -> Option<()> {
    out.clear();
    let bits = limbs_bit_len(xs);
    if width == 0 || shift >= bits {
        return Some(());
    }
    if u64::from(width) > MAX_BITS {
        return None;
    }
    let avail = bits - shift;
    let take = avail.min(u64::from(width));
    let n_words = (take as usize).div_ceil(64);
    let word_shift = usize::try_from(shift / 64).ok()?;
    let bit_shift = (shift % 64) as u32;
    out.resize(n_words, 0);
    if bit_shift == 0 {
        for (i, dst) in out.iter_mut().enumerate() {
            *dst = xs.get(word_shift + i).copied().unwrap_or(0);
        }
    } else {
        let mut lo = xs.get(word_shift).copied().unwrap_or(0);
        for (i, dst) in out.iter_mut().enumerate() {
            let hi = xs.get(word_shift + i + 1).copied().unwrap_or(0);
            *dst = (lo >> bit_shift) | (hi << (64 - bit_shift));
            lo = hi;
        }
    }
    let rem = (take % 64) as u32;
    if rem != 0 {
        if let Some(last) = out.last_mut() {
            *last &= (1u64 << rem) - 1;
        }
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    Some(())
}

/// Extract `(xs >> shift) & ((1 << width) - 1)` into normalized 64-bit limbs.
pub(crate) fn limbs_slice_bits(xs: &[u64], shift: u64, width: u32) -> Option<Vec<u64>> {
    let mut out = Vec::new();
    limbs_slice_bits_into(xs, shift, width, &mut out)?;
    Some(out)
}

/// Right-shift `xs >> shift` into normalized 64-bit limbs.
pub(crate) fn limbs_shr(xs: &[u64], shift: u64) -> Vec<u64> {
    let Ok(word) = usize::try_from(shift / 64) else {
        return Vec::new();
    };
    if word >= xs.len() {
        return Vec::new();
    }
    let bit = (shift % 64) as u32;
    let len = xs.len() - word;
    let mut out = Vec::with_capacity(len);
    if bit == 0 {
        out.extend_from_slice(&xs[word..]);
    } else {
        for i in word..xs.len() {
            let lo = xs[i];
            let hi = xs.get(i + 1).copied().unwrap_or(0);
            out.push((lo >> bit) | (hi << (64 - bit)));
        }
        while out.last() == Some(&0) {
            out.pop();
        }
    }
    out
}

/// Branchless 4-at-a-time sparse-mask bit extraction into pre-sized `dst` (`dst.len() >= active.len() + 3`).
/// Evaluates each lane sequentially into `d4` to keep live register count low (zero stack spills).
#[inline(never)]
pub(crate) fn filter_sparse_bits(
    a: &[u64],
    shift: usize,
    active: &[u32],
    dst: &mut [u32],
) -> usize {
    assert!(dst.len() >= active.len().saturating_add(3));
    let mut out_len = 0usize;
    let (chunks, rem) = active.as_chunks::<4>();
    for &[p0, p1, p2, p3] in chunks {
        let d4 = &mut dst[out_len..out_len + 4];
        let s0 = (p0 as usize) + shift;
        d4[0] = p0;
        let o1 = ((a[s0 >> 6] >> (s0 & 63)) & 1) as usize;
        let s1 = (p1 as usize) + shift;
        d4[o1] = p1;
        let o2 = o1 + (((a[s1 >> 6] >> (s1 & 63)) & 1) as usize);
        let s2 = (p2 as usize) + shift;
        d4[o2] = p2;
        let o3 = o2 + (((a[s2 >> 6] >> (s2 & 63)) & 1) as usize);
        let s3 = (p3 as usize) + shift;
        d4[o3] = p3;
        out_len += o3 + (((a[s3 >> 6] >> (s3 & 63)) & 1) as usize);
    }
    for &pos32 in rem {
        let src_bit = (pos32 as usize) + shift;
        let bit = ((a[src_bit >> 6] >> (src_bit & 63)) & 1) as usize;
        dst[out_len] = pos32;
        out_len += bit;
    }
    out_len
}

#[cfg(test)]
pub(crate) fn limbs_add_into(a: &[u64], b: &[u64], out: &mut Vec<u64>) {
    out.clear();
    let (hi, lo) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let n = lo.len();
    out.resize(hi.len(), 0);
    let mut carry = 0u64;
    for ((d, &x), &y) in out[..n].iter_mut().zip(&hi[..n]).zip(lo) {
        let sum = u128::from(x) + u128::from(y) + u128::from(carry);
        *d = sum as u64;
        carry = (sum >> 64) as u64;
    }
    let mut i = n;
    while carry != 0 && i < hi.len() {
        let (sum, c) = hi[i].overflowing_add(carry);
        out[i] = sum;
        carry = u64::from(c);
        i += 1;
    }
    if i < hi.len() {
        out[i..].copy_from_slice(&hi[i..]);
    } else if carry != 0 {
        out.push(carry);
    }
}

/// Saturating subtraction `a.saturating_sub(b)` into reusable `out`.
#[cfg(test)]
pub(crate) fn limbs_sub_into(a: &[u64], b: &[u64], out: &mut Vec<u64>) {
    out.clear();
    if limbs_cmp(a, b) != Ordering::Greater {
        return;
    }
    let n = b.len();
    out.resize(a.len(), 0);
    let mut borrow = 0u64;
    for ((d, &x), &y) in out[..n].iter_mut().zip(&a[..n]).zip(b) {
        let (d1, c1) = x.overflowing_sub(y);
        let (d2, c2) = d1.overflowing_sub(borrow);
        *d = d2;
        borrow = u64::from(c1 || c2);
    }
    let mut i = n;
    while borrow != 0 && i < a.len() {
        let (d, c) = a[i].overflowing_sub(borrow);
        out[i] = d;
        borrow = u64::from(c);
        i += 1;
    }
    if i < a.len() {
        out[i..].copy_from_slice(&a[i..]);
    }
    while out.last() == Some(&0) {
        out.pop();
    }
}

#[cfg(test)]
pub(crate) fn limbs_add(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::new();
    limbs_add_into(a, b, &mut out);
    out
}

/// Saturating subtraction `a.saturating_sub(b)` matching Lean 4 `Nat.sub`.
#[cfg(test)]
pub(crate) fn limbs_sub(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::new();
    limbs_sub_into(a, b, &mut out);
    out
}

#[cfg(test)]
pub(crate) fn limbs_mul_small(xs: &[u64], y: u64) -> Vec<u64> {
    if xs.is_empty() || y == 0 {
        return Vec::new();
    }
    if y == 1 {
        return xs.to_vec();
    }
    let mut out = Vec::with_capacity(xs.len() + 1);
    let mut carry = 0u128;
    let y128 = u128::from(y);
    for &w in xs {
        let prod = u128::from(w) * y128 + carry;
        out.push(prod as u64);
        carry = prod >> 64;
    }
    if carry != 0 {
        out.push(carry as u64);
    }
    out
}

/// Single-pass 8-limb-chunked scan collecting every set bit position `pos = j * 64 + tz` of
/// `sparse` while tracking the exact minimum adjacent gap. Returns `0` immediately on the first
/// pair with `pos - prev < min_req_gap`, `usize::MAX` if `sparse` has a single set bit, or the
/// exact minimum gap `>= min_req_gap` otherwise (zero allocations on dense inputs failing chunk 0).
#[inline]
pub(crate) fn collect_disjoint_sparse_bits_min_gap(
    sparse: &[u64],
    min_req_gap: usize,
    positions: &mut Vec<u32>,
) -> usize {
    positions.clear();
    let mut prev: Option<usize> = None;
    let mut first_pos: Option<u32> = None;
    let mut min_gap = usize::MAX;
    let (chunks, rem) = sparse.as_chunks::<8>();
    let rem_start = chunks.len() * 8;
    for (ci, chunk) in chunks.iter().enumerate() {
        if (chunk[0] | chunk[1] | chunk[2] | chunk[3] | chunk[4] | chunk[5] | chunk[6] | chunk[7])
            == 0
        {
            continue;
        }
        let base_j = ci * 8;
        for (k, &w) in chunk.iter().enumerate() {
            if w != 0
                && !push_disjoint_sparse_word_gap(
                    w,
                    base_j + k,
                    min_req_gap,
                    &mut prev,
                    &mut min_gap,
                    &mut first_pos,
                    positions,
                )
            {
                return 0;
            }
        }
    }
    for (k, &w) in rem.iter().enumerate() {
        if w != 0
            && !push_disjoint_sparse_word_gap(
                w,
                rem_start + k,
                min_req_gap,
                &mut prev,
                &mut min_gap,
                &mut first_pos,
                positions,
            )
        {
            return 0;
        }
    }
    if let Some(first) = first_pos {
        positions.push(first);
    }
    if positions.is_empty() {
        0
    } else {
        min_gap
    }
}

#[inline(always)]
fn push_disjoint_sparse_word_gap(
    mut bits: u64,
    j: usize,
    width: usize,
    prev: &mut Option<usize>,
    min_gap: &mut usize,
    first_pos: &mut Option<u32>,
    positions: &mut Vec<u32>,
) -> bool {
    if width >= 64 && (bits & (bits - 1)) != 0 {
        return false;
    }
    while bits != 0 {
        let tz = bits.trailing_zeros() as usize;
        let pos = j * 64 + tz;
        if let Some(p) = *prev {
            if pos - p < width {
                return false;
            }
        }
        if let Some(p) = *prev {
            let gap = pos - p;
            if gap < *min_gap {
                *min_gap = gap;
            }
        }
        *prev = Some(pos);
        let Ok(pos32) = u32::try_from(pos) else {
            return false;
        };
        if let Some(first) = first_pos.take() {
            positions.reserve(64);
            positions.push(first);
            positions.push(pos32);
        } else if positions.is_empty() {
            *first_pos = Some(pos32);
        } else {
            positions.push(pos32);
        }
        bits &= bits - 1;
    }
    true
}

/// Single-pass 8-limb-chunked scan collecting every set bit position `pos = j * 64 + tz` of
/// `sparse` while verifying every adjacent pair satisfies `pos - prev >= width`. Returns `false`
/// immediately on the first violation (zero allocations on dense inputs that fail on chunk 0 or
/// have only a single bit before failing).
#[inline]
fn collect_disjoint_sparse_bits(sparse: &[u64], width: usize, positions: &mut Vec<u32>) -> bool {
    collect_disjoint_sparse_bits_min_gap(sparse, width, positions) != 0
}

/// Sparse-aware schoolbook multiplication directly on 64-bit limbs into reusable `out`.
/// When `TRY_SPARSE` is true and all set bits in `long` are spaced by at least `limbs_bit_len(short)`
/// (zero carry overlap between shifted copies of `short`), splices copies via decoupled
/// register-resident shift-OR; otherwise runs sparse-aware schoolbook multiplication.
pub(crate) fn limbs_mul_into_opt<const TRY_SPARSE: bool>(a: &[u64], b: &[u64], out: &mut Vec<u64>) {
    out.clear();
    if a.is_empty() || b.is_empty() {
        return;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let slen = short.len();
    if slen == 1 {
        let s0 = short[0];
        if s0 == 0 {
            return;
        }
        if s0 == 1 {
            out.extend_from_slice(long);
            while out.last() == Some(&0) {
                out.pop();
            }
            return;
        }
        out.reserve(long.len() + 1);
        let y128 = u128::from(s0);
        let mut carry = 0u128;
        for &w in long {
            let prod = u128::from(w) * y128 + carry;
            out.push(prod as u64);
            carry = prod >> 64;
        }
        if carry != 0 {
            out.push(carry as u64);
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        return;
    }
    out.resize(slen + long.len(), 0);
    if TRY_SPARSE {
        let short_bits = limbs_bit_len(short) as usize;
        // Require `slen >= 2` and `short_bits >= 65` so `width >= 65` guarantees at most 1 bit per
        // 64-bit word (`positions.len() <= MAX_BITS / 65` ≈ 1 MiB cap) and avoids any transient
        // multi-million-entry `positions` allocation on `slen == 1` / narrow `short`.
        if long.len() > slen && short_bits >= 65 {
            let mut positions = Vec::new();
            if collect_disjoint_sparse_bits(long, short_bits, &mut positions) {
                splice_disjoint_sparse(short, &positions, out);
                while out.last() == Some(&0) {
                    out.pop();
                }
                return;
            }
        }
    }
    let outer_long = long.len() > slen.saturating_mul(4)
        && short.iter().filter(|&&w| w != 0).count().saturating_mul(4) >= slen;
    if outer_long {
        for (j, &bj) in long.iter().enumerate() {
            if bj == 0 {
                continue;
            }
            let bj128 = u128::from(bj);
            let mut carry = 0u128;
            let dst = &mut out[j..j + short.len()];
            for (d, &ai) in dst.iter_mut().zip(short.iter()) {
                let prod = u128::from(*d) + u128::from(ai) * bj128 + carry;
                *d = prod as u64;
                carry = prod >> 64;
            }
            debug_assert_eq!(out[j + short.len()], 0);
            out[j + short.len()] = carry as u64;
        }
    } else {
        for (i, &ai) in short.iter().enumerate() {
            if ai == 0 {
                continue;
            }
            let ai128 = u128::from(ai);
            let mut carry = 0u128;
            let dst = &mut out[i..i + long.len()];
            for (d, &bj) in dst.iter_mut().zip(long.iter()) {
                let prod = u128::from(*d) + ai128 * u128::from(bj) + carry;
                *d = prod as u64;
                carry = prod >> 64;
            }
            out[i + long.len()] = carry as u64;
        }
    }
    while out.last() == Some(&0) {
        out.pop();
    }
}

#[cfg(test)]
pub(crate) fn limbs_mul_into(a: &[u64], b: &[u64], out: &mut Vec<u64>) {
    limbs_mul_into_opt::<true>(a, b, out);
}

#[cfg(test)]
pub(crate) fn limbs_mul(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = Vec::new();
    limbs_mul_into(a, b, &mut out);
    out
}

pub(crate) fn limbs_rem_small(xs: &[u64], y: u64) -> Option<u64> {
    if y == 0 {
        return None;
    }
    if y == 1 {
        return Some(0);
    }
    if y.is_power_of_two() {
        return Some(xs.first().copied().unwrap_or(0) & (y - 1));
    }
    let mut rem = 0u128;
    let d = u128::from(y);
    for &w in xs.iter().rev() {
        rem = ((rem << 64) | u128::from(w)) % d;
    }
    Some(rem as u64)
}

#[cfg(test)]
pub(crate) fn limbs_div_small(xs: &[u64], y: u64) -> Vec<u64> {
    if y == 0 || xs.is_empty() {
        return Vec::new();
    }
    if y == 1 {
        return xs.to_vec();
    }
    if y.is_power_of_two() {
        return limbs_shr(xs, u64::from(y.trailing_zeros()));
    }
    let mut out = vec![0u64; xs.len()];
    let mut rem = 0u128;
    let d = u128::from(y);
    for i in (0..xs.len()).rev() {
        let cur = (rem << 64) | u128::from(xs[i]);
        out[i] = (cur / d) as u64;
        rem = cur % d;
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    out
}

#[cfg(test)]
pub(crate) fn limbs_bitand_into(a: &[u64], b: &[u64], out: &mut Vec<u64>) {
    out.clear();
    let n = a.len().min(b.len());
    out.resize(n, 0);
    for ((d, &x), &y) in out.iter_mut().zip(&a[..n]).zip(&b[..n]) {
        *d = x & y;
    }
    while out.last() == Some(&0) {
        out.pop();
    }
}

#[cfg(test)]
pub(crate) fn limbs_bitor_into(a: &[u64], b: &[u64], out: &mut Vec<u64>) {
    out.clear();
    let (hi, lo) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let n = lo.len();
    out.resize(hi.len(), 0);
    for ((d, &x), &y) in out[..n].iter_mut().zip(&hi[..n]).zip(lo) {
        *d = x | y;
    }
    out[n..].copy_from_slice(&hi[n..]);
}

#[cfg(test)]
pub(crate) fn limbs_bitxor_into(a: &[u64], b: &[u64], out: &mut Vec<u64>) {
    out.clear();
    let (hi, lo) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let n = lo.len();
    out.resize(hi.len(), 0);
    for ((d, &x), &y) in out[..n].iter_mut().zip(&hi[..n]).zip(lo) {
        *d = x ^ y;
    }
    out[n..].copy_from_slice(&hi[n..]);
    while out.last() == Some(&0) {
        out.pop();
    }
}

/// Fused `((a >> shift) & ((1 << max_bits) - 1)) & mask` directly on 64-bit limbs into reusable
/// `out` using contiguous slice loops so LLVM auto-vectorizes across AVX2/AVX-512/NEON.
#[cfg(test)]
pub(crate) fn limbs_shifted_masked_bitand_into(
    a: &[u64],
    shift: u64,
    max_bits: Option<u32>,
    mask: &[u64],
    out: &mut Vec<u64>,
) {
    out.clear();
    let Ok(word_shift) = usize::try_from(shift / 64) else {
        return;
    };
    if word_shift >= a.len() || mask.is_empty() {
        return;
    }
    let avail = a.len() - word_shift;
    let (n, top_word_idx, top_mask) = if let Some(mb) = max_bits {
        if mb == 0 {
            return;
        }
        let max_words = (mb as usize).div_ceil(64);
        let rem = mb % 64;
        let tm = if rem == 0 {
            u64::MAX
        } else {
            (1u64 << rem) - 1
        };
        (avail.min(mask.len()).min(max_words), max_words - 1, tm)
    } else {
        (avail.min(mask.len()), usize::MAX, u64::MAX)
    };
    if n == 0 {
        return;
    }
    let bit_shift = (shift % 64) as u32;
    out.resize(n, 0);
    if bit_shift == 0 {
        for ((d, &x), &m) in out
            .iter_mut()
            .zip(&a[word_shift..word_shift + n])
            .zip(&mask[..n])
        {
            *d = x & m;
        }
    } else {
        let r = bit_shift;
        let l = 64 - r;
        let n_full = n.min(a.len() - word_shift - 1);
        for (((d, &lo), &hi), &m) in out[..n_full]
            .iter_mut()
            .zip(&a[word_shift..word_shift + n_full])
            .zip(&a[word_shift + 1..word_shift + 1 + n_full])
            .zip(&mask[..n_full])
        {
            *d = ((lo >> r) | (hi << l)) & m;
        }
        if n_full < n {
            out[n_full] = (a[word_shift + n_full] >> r) & mask[n_full];
        }
    }
    if top_word_idx < n {
        out[top_word_idx] &= top_mask;
    }
    while out.last() == Some(&0) {
        out.pop();
    }
}

/// Fused `(a >> shift) & mask` directly on 64-bit limbs without allocating shifted `a`.
#[cfg(test)]
pub(crate) fn limbs_shifted_bitand(a: &[u64], shift: u64, mask: &[u64]) -> Vec<u64> {
    let mut out = Vec::new();
    limbs_shifted_masked_bitand_into(a, shift, None, mask, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bignat_slab_roundtrip_ops_and_shifted_bitand() {
        let mut slab = BigNatSlab::default();
        let a_big = (BigUint::from(1u64) << 193usize) + BigUint::from(0xdead_beef_cafe_babe_u64);
        let b_big = (BigUint::from(1u64) << 130usize) + BigUint::from(0x1234_5678_9abc_def0_u64);

        let (SlabNat::Slab(ia), _) = slab.push_biguint(&a_big).unwrap() else {
            panic!("expected Slab");
        };
        let (SlabNat::Slab(ib), _) = slab.push_biguint(&b_big).unwrap() else {
            panic!("expected Slab");
        };
        assert_eq!(slab.to_biguint(ia), a_big);
        assert_eq!(slab.to_biguint(ib), b_big);
        assert_eq!(slab.bit_len(ia), a_big.bits());

        let sum = limbs_add(slab.limbs(ia), slab.limbs(ib));
        assert_eq!(limbs_to_biguint(&sum), &a_big + &b_big);
        let diff = limbs_sub(slab.limbs(ia), slab.limbs(ib));
        assert_eq!(limbs_to_biguint(&diff), &a_big - &b_big);
        assert!(limbs_sub(slab.limbs(ib), slab.limbs(ia)).is_empty());

        let prod = limbs_mul_small(slab.limbs(ia), 1_000_000_007);
        assert_eq!(limbs_to_biguint(&prod), &a_big * 1_000_000_007u64);
        let prod_ab = limbs_mul(slab.limbs(ia), slab.limbs(ib));
        assert_eq!(limbs_to_biguint(&prod_ab), &a_big * &b_big);
        let q = limbs_div_small(slab.limbs(ia), 1_000_000_007);
        let r = limbs_rem_small(slab.limbs(ia), 1_000_000_007).unwrap();
        assert_eq!(limbs_rem_small(slab.limbs(ia), 0), None);
        assert_eq!(limbs_to_biguint(&q), &a_big / 1_000_000_007u64);
        assert_eq!(BigUint::from(r), &a_big % 1_000_000_007u64);

        // Huge shifts must never truncate on 32-bit targets or panic.
        assert_eq!(limbs_shr_to_u64(slab.limbs(ia), u64::MAX), 0);
        assert!(limbs_shr(slab.limbs(ia), u64::MAX).is_empty());
        assert!(limbs_shifted_bitand(slab.limbs(ia), u64::MAX, slab.limbs(ib)).is_empty());

        let sliced = limbs_slice_bits(slab.limbs(ia), 37, 130).unwrap();
        let expected_slice = (&a_big >> 37usize) & ((BigUint::from(1u64) << 130usize) - 1u64);
        assert_eq!(limbs_to_biguint(&sliced), expected_slice);

        let masked = limbs_shifted_bitand(slab.limbs(ia), 65, slab.limbs(ib));
        assert_eq!(limbs_to_biguint(&masked), (&a_big >> 65usize) & &b_big);

        // Cheney GC copy_from preserves exact limbs cleanly.
        let mut dst = BigNatSlab::default();
        let (nia, bytes) = dst.copy_from(&slab, ia).unwrap();
        assert_eq!(dst.to_biguint(nia), a_big);
        assert_eq!(bytes, dst.limbs(nia).len() * 8);
    }

    #[test]
    fn issue426_limbs_mul_into_sparse_dense_and_shifted_masked_bitand_reuse() {
        // Sparse long (32 limbs, only 3 non-zero) × dense short (4 limbs) exercises `outer_long = true`.
        let mut sparse_long = vec![0u64; 32];
        sparse_long[0] = 0xfeed_face_dead_beef;
        sparse_long[15] = 0x0123_4567_89ab_cdef;
        sparse_long[31] = 0xffff_ffff_ffff_ffff;
        let dense_short = [
            0xa5a5_5a5a_f0f0_0f0f_u64,
            0x1111_2222_3333_4444,
            0x5555_6666_7777_8888,
            0x9999_aaaa_bbbb_cccc,
        ];
        let mut scratch = vec![0xdead_beef; 7];
        limbs_mul_into(&sparse_long, &dense_short, &mut scratch);
        let expected_sparse = limbs_to_biguint(&sparse_long) * limbs_to_biguint(&dense_short);
        assert_eq!(limbs_to_biguint(&scratch), expected_sparse);

        // Balanced dense × dense exercises `outer_long = false` and reuses `scratch`.
        let dense_a = [0xffff_ffff_ffff_ffff_u64, 0x1234_5678, 0x9abc_def0, 0x42];
        let dense_b = [0x8000_0000_0000_0001_u64, 0x0, 0xfedc_ba98, 0x7654_3210];
        limbs_mul_into(&dense_a, &dense_b, &mut scratch);
        let expected_dense = limbs_to_biguint(&dense_a) * limbs_to_biguint(&dense_b);
        assert_eq!(limbs_to_biguint(&scratch), expected_dense);

        // Empty operand produces empty output cleanly.
        limbs_mul_into(&[], &dense_b, &mut scratch);
        assert!(scratch.is_empty());

        // `limbs_shifted_masked_bitand_into` with sparse mask (zero limbs), aligned/unaligned shift,
        // and bounded `max_bits`.
        let big_a = limbs_to_biguint(&sparse_long);
        let mask_limbs = [0u64, 0x0f0f_f0f0_aaaa_5555, 0u64, 0xffff_0000_ffff_0000];
        let big_mask = limbs_to_biguint(&mask_limbs);
        for &(shift, max_bits) in &[
            (0u64, None),
            (64, None),
            (37, None),
            (37, Some(150u32)),
            (64, Some(128u32)),
            (950, Some(200u32)),
            (0, Some(0u32)),
        ] {
            limbs_shifted_masked_bitand_into(
                &sparse_long,
                shift,
                max_bits,
                &mask_limbs,
                &mut scratch,
            );
            let mut expected = &big_a >> (shift as usize);
            if let Some(w) = max_bits {
                expected &= (BigUint::from(1u64) << (w as usize)) - 1u64;
            }
            expected &= &big_mask;
            assert_eq!(
                limbs_to_biguint(&scratch),
                expected,
                "mismatch for shift={shift}, max_bits={max_bits:?}"
            );
        }

        // `limbs_slice_bits_into` scratch reuse parity.
        let mut slice_out = vec![99u64; 5];
        assert!(limbs_slice_bits_into(&sparse_long, 37, 130, &mut slice_out).is_some());
        let exp_slice = (&big_a >> 37usize) & ((BigUint::from(1u64) << 130usize) - 1u64);
        assert_eq!(limbs_to_biguint(&slice_out), exp_slice);
        assert!(limbs_slice_bits_into(&sparse_long, 64, 64, &mut slice_out).is_some());
        let exp_slice2 = (&big_a >> 64usize) & ((BigUint::from(1u64) << 64usize) - 1u64);
        assert_eq!(limbs_to_biguint(&slice_out), exp_slice2);
    }

    fn limbs_from_biguint(b: &BigUint) -> Vec<u64> {
        b.iter_u64_digits().collect()
    }

    #[test]
    fn issue489_disjoint_sparse_mul_positive_identities() {
        let mut scratch = Vec::new();
        // Strictly disjoint gaps (`gap == w` and `gap == w + 1`) across 1, 63, 64, 65, 128, 781 bits,
        // exercising word-aligned (`tz == 0`) and unaligned (`tz == 1`, `tz == 63`) copies,
        // single-limb `short.len() == 1`, multi-limb `short`, and both operand orders.
        for &w in &[1usize, 7, 63, 64, 65, 127, 128, 129, 779, 781] {
            let short_big = (BigUint::from(1u64) << w) - 1u64;
            let short = limbs_from_biguint(&short_big);
            for &gap in &[w, w + 1] {
                for &start_off in &[0usize, 1, 63, 64] {
                    let mut long_big = BigUint::default();
                    for k in 0..5usize {
                        long_big |= BigUint::from(1u64) << (start_off + k * gap);
                    }
                    let long = limbs_from_biguint(&long_big);
                    let expected = &short_big * &long_big;
                    limbs_mul_into(&short, &long, &mut scratch);
                    assert_eq!(
                        limbs_to_biguint(&scratch),
                        expected,
                        "disjoint mul failed (short*long) w={w} gap={gap} start={start_off}"
                    );
                    limbs_mul_into(&long, &short, &mut scratch);
                    assert_eq!(
                        limbs_to_biguint(&scratch),
                        expected,
                        "disjoint mul failed (long*short) w={w} gap={gap} start={start_off}"
                    );
                }
            }
        }
    }

    #[test]
    fn issue489_disjoint_sparse_mul_overlap_and_all_ones_boundaries() {
        let mut scratch = Vec::new();
        // 1. Overlapping boundary (`gap == w - 1`) with all-ones `short = (1 << w) - 1`:
        //    forces a carry at bit `p + w - 1` so relaxing `pos - p < width` by even 1 bit
        //    produces the wrong product and kills the mutant cleanly.
        for &w in &[2usize, 3, 63, 64, 65, 127, 128, 129, 779, 781] {
            let short_big = (BigUint::from(1u64) << w) - 1u64;
            let short = limbs_from_biguint(&short_big);
            for &start_off in &[0usize, 1, 63, 64] {
                // Ensure `long.len() > short.len()` so the disjoint fast path is tested on `w - 1`.
                let mut long_big = (BigUint::from(1u64) << start_off)
                    | (BigUint::from(1u64) << (start_off + (w - 1)))
                    | (BigUint::from(1u64) << (start_off + 3 * w + 128));
                let long = limbs_from_biguint(&long_big);
                let expected = &short_big * &long_big;
                limbs_mul_into(&short, &long, &mut scratch);
                assert_eq!(
                    limbs_to_biguint(&scratch),
                    expected,
                    "overlap (w-1) mul failed (short*long) w={w} start={start_off}"
                );
                limbs_mul_into(&long, &short, &mut scratch);
                assert_eq!(
                    limbs_to_biguint(&scratch),
                    expected,
                    "overlap (w-1) mul failed (long*short) w={w} start={start_off}"
                );

                // Also test dense all-ones `long` and sparse-prefix-then-overlap `long`.
                long_big |= (BigUint::from(1u64) << (start_off + 3 * w + 129))
                    | (BigUint::from(1u64) << (start_off + 3 * w + 130));
                let long_late = limbs_from_biguint(&long_big);
                let expected_late = &short_big * &long_big;
                limbs_mul_into(&short, &long_late, &mut scratch);
                assert_eq!(limbs_to_biguint(&scratch), expected_late);
            }
        }

        // 2. Vectorized `limbs_{add,sub,bitand,bitor,bitxor,shifted_masked_bitand}_into` parity
        //    across varied limb counts (0..=19 limbs, crossing 1/2/4/8-limb SIMD boundaries).
        let mut a = Vec::new();
        let mut b = Vec::new();
        for len_a in [0usize, 1, 2, 7, 8, 9, 15, 16, 19] {
            a.clear();
            for i in 0..len_a {
                a.push(
                    (i as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(0xa5a5_5a5a_0101_ff01),
                );
            }
            if let Some(last) = a.last_mut() {
                *last |= 1;
            }
            let ba = limbs_to_biguint(&a);
            for len_b in [0usize, 1, 3, 8, 12, 17] {
                b.clear();
                for j in 0..len_b {
                    b.push(
                        (j as u64)
                            .wrapping_mul(0xbf58_476d_1ce4_e5b9)
                            .wrapping_add(0x5555_aaaa_1234_5678),
                    );
                }
                if let Some(last) = b.last_mut() {
                    *last |= 1;
                }
                let bb = limbs_to_biguint(&b);

                limbs_add_into(&a, &b, &mut scratch);
                assert_eq!(limbs_to_biguint(&scratch), &ba + &bb);

                limbs_sub_into(&a, &b, &mut scratch);
                let exp_sub = if ba > bb {
                    &ba - &bb
                } else {
                    BigUint::default()
                };
                assert_eq!(limbs_to_biguint(&scratch), exp_sub);

                limbs_bitand_into(&a, &b, &mut scratch);
                assert_eq!(limbs_to_biguint(&scratch), &ba & &bb);

                limbs_bitor_into(&a, &b, &mut scratch);
                assert_eq!(limbs_to_biguint(&scratch), &ba | &bb);

                limbs_bitxor_into(&a, &b, &mut scratch);
                assert_eq!(limbs_to_biguint(&scratch), &ba ^ &bb);

                for &(sh, mb) in &[
                    (0u64, None),
                    (1, None),
                    (63, None),
                    (64, None),
                    (65, Some(128u32)),
                    (131, Some(300u32)),
                ] {
                    limbs_shifted_masked_bitand_into(&a, sh, mb, &b, &mut scratch);
                    let mut exp = &ba >> (sh as usize);
                    if let Some(w) = mb {
                        exp &= (BigUint::from(1u64) << (w as usize)) - 1u64;
                    }
                    exp &= &bb;
                    assert_eq!(limbs_to_biguint(&scratch), exp);
                }
            }
        }
    }

    #[test]
    fn issue489_limbs_mul_slen_1_dense_long_zero_sparse_alloc_exact() {
        let mut out = Vec::new();
        for long in [
            vec![u64::MAX; 1024],
            vec![0x5555_5555_5555_5555u64; 1024],
            vec![0x0001_0001_0001_0001u64; 512],
        ] {
            let bl = limbs_to_biguint(&long);
            for s0 in [0u64, 1, 2, 3, 7, 1u64 << 63, u64::MAX] {
                let short = [s0];
                limbs_mul_into(&long, &short, &mut out);
                let expected = &bl * BigUint::from(s0);
                assert_eq!(limbs_to_biguint(&out), expected);
                limbs_mul_into(&short, &long, &mut out);
                assert_eq!(limbs_to_biguint(&out), expected);
            }
        }
    }

    #[test]
    fn issue573_direct_slab_ops_and_sparse_min_gap_parity() {
        let mut slab = BigNatSlab::default();
        let a_big = (BigUint::from(1u64) << 781usize)
            + (BigUint::from(0xdead_beef_cafe_babe_u64) << 128usize)
            + BigUint::from(0xffff_ffff_ffff_ffff_u64);
        let b_big = (BigUint::from(1u64) << 512usize)
            + (BigUint::from(0x1234_5678_9abc_def0_u64) << 64usize)
            + BigUint::from(0x0000_0000_0000_0001_u64);
        let (SlabNat::Slab(ia), _) = slab.push_biguint(&a_big).unwrap() else {
            panic!("expected Slab for a_big");
        };
        let (SlabNat::Slab(ib), _) = slab.push_biguint(&b_big).unwrap() else {
            panic!("expected Slab for b_big");
        };
        let to_big = |s: &BigNatSlab, sn: SlabNat| match sn {
            SlabNat::Small(k) => BigUint::from(k),
            SlabNat::Slab(id) => s.to_biguint(id),
        };

        let (sum_sn, _) = slab.push_add_ids(ia, ib).unwrap();
        assert_eq!(to_big(&slab, sum_sn), &a_big + &b_big);
        let (sub_sn, _) = slab.push_sub_ids(ia, ib).unwrap();
        assert_eq!(to_big(&slab, sub_sn), &a_big - &b_big);
        let (sub_zero, _) = slab.push_sub_ids(ib, ia).unwrap();
        assert_eq!(sub_zero, SlabNat::Small(0));
        let (and_sn, _) = slab.push_bitand_ids(ia, ib).unwrap();
        assert_eq!(to_big(&slab, and_sn), &a_big & &b_big);
        let (or_sn, _) = slab.push_bitor_ids(ia, ib).unwrap();
        assert_eq!(to_big(&slab, or_sn), &a_big | &b_big);
        let (xor_sn, _) = slab.push_bitxor_ids(ia, ib).unwrap();
        assert_eq!(to_big(&slab, xor_sn), &a_big ^ &b_big);
        // Self-XOR collapses cleanly to `SlabNat::Small(0)` without leaving garbage in slab.
        let (xor_self, _) = slab.push_bitxor_ids(ia, ia).unwrap();
        assert_eq!(xor_self, SlabNat::Small(0));

        for &(sh, mb) in &[
            (0u64, None),
            (37, None),
            (64, Some(256u32)),
            (129, Some(300u32)),
        ] {
            let (sh_sn, _) = slab.push_shifted_masked_bitand_ids(ia, sh, mb, ib).unwrap();
            let mut exp = &a_big >> (sh as usize);
            if let Some(w) = mb {
                exp &= (BigUint::from(1u64) << (w as usize)) - 1u64;
            }
            exp &= &b_big;
            assert_eq!(to_big(&slab, sh_sn), exp);
        }

        // Disjoint sparse scan `min_gap` exactness + direct-into-slab splice (`id` and `slice`).
        let mut ci_big = BigUint::default();
        for k in 0..8usize {
            ci_big |= BigUint::from(1u64) << (k * 781);
        }
        let (SlabNat::Slab(i_ci), _) = slab.push_biguint(&ci_big).unwrap() else {
            panic!("expected Slab for ci_big");
        };
        let mut positions = Vec::new();
        let min_gap = collect_disjoint_sparse_bits_min_gap(slab.limbs(i_ci), 65, &mut positions);
        assert_eq!(min_gap, 781);
        assert_eq!(positions.len(), 8);

        let row_big = (BigUint::from(1u64) << 780usize) + BigUint::from(0xabcd_ef01_2345_6789_u64);
        let (SlabNat::Slab(i_row), _) = slab.push_biguint(&row_big).unwrap() else {
            panic!("expected Slab for row_big");
        };
        let ci_len = slab.limbs(i_ci).len();
        let (prod_id, _) = slab
            .push_mul_disjoint_sparse_id(i_row, ci_len, &positions)
            .unwrap();
        assert_eq!(to_big(&slab, prod_id), &row_big * &ci_big);
        let row_limbs: Vec<u64> = slab.limbs(i_row).to_vec();
        let (prod_slice, _) = slab
            .push_mul_disjoint_sparse_slice(&row_limbs, ci_len, &positions)
            .unwrap();
        assert_eq!(to_big(&slab, prod_slice), &row_big * &ci_big);

        // Single-bit sparse returns `usize::MAX`; overlapping bits (`gap < 65`) return `0`.
        let single_bit = [0u64, 0u64, 1u64 << 17];
        assert_eq!(
            collect_disjoint_sparse_bits_min_gap(&single_bit, 65, &mut positions),
            usize::MAX
        );
        let dense = [0u64, (1u64 << 10) | (1u64 << 20), 0u64];
        assert_eq!(
            collect_disjoint_sparse_bits_min_gap(&dense, 65, &mut positions),
            0
        );
    }

    #[test]
    fn bignat_slab_clear_reuse_never_leaks_stale_limbs() {
        let mut slab = BigNatSlab::default();
        let to_big = |s: &BigNatSlab, sn: SlabNat| match sn {
            SlabNat::Small(k) => BigUint::from(k),
            SlabNat::Slab(id) => s.to_biguint(id),
        };
        // Fill backing `limbs` with all-1s (`u64::MAX`), then `clear()` (zero-memset) so every
        // subsequent allocation writes over dirty non-zero memory from a previous GC generation.
        let poison = vec![u64::MAX; 4096];
        let _ = slab.push_limbs(&poison).unwrap();
        let _ = slab.push_limbs(&poison).unwrap();
        slab.clear();
        assert_eq!(slab.used_limbs, 0);
        assert!(slab.limbs.len() >= 8192);
        assert!(slab.limbs[..8192].iter().all(|&w| w == u64::MAX));

        // 1. `push_limbs`, `push_biguint`, `copy_from`.
        let a_big = (BigUint::from(1u64) << 1200usize)
            + (BigUint::from(0x0001_0002_0003_0004_u64) << 256usize)
            + BigUint::from(0x1111_2222_3333_4444_u64);
        let b_big = (BigUint::from(1u64) << 900usize)
            + (BigUint::from(0x0102_0304_0506_0708_u64) << 128usize)
            + BigUint::from(0x0000_0000_0000_0007_u64);
        let (SlabNat::Slab(ia), _) = slab.push_biguint(&a_big).unwrap() else {
            panic!("expected Slab for a_big");
        };
        let b_limbs = limbs_from_biguint(&b_big);
        let (SlabNat::Slab(ib), _) = slab.push_limbs(&b_limbs).unwrap() else {
            panic!("expected Slab for b_big");
        };
        assert_eq!(slab.to_biguint(ia), a_big);
        assert_eq!(slab.to_biguint(ib), b_big);

        let mut dst_slab = BigNatSlab::default();
        let _ = dst_slab.push_limbs(&poison).unwrap();
        dst_slab.clear();
        let (copied_id, _) = dst_slab.copy_from(&slab, ia).unwrap();
        assert_eq!(dst_slab.to_biguint(copied_id), a_big);

        // 2. Direct-into-slab binary & small-u64 ops over dirty backing limbs.
        for (sn, expected, label) in [
            (slab.push_add_ids(ia, ib).unwrap().0, &a_big + &b_big, "add"),
            (slab.push_sub_ids(ia, ib).unwrap().0, &a_big - &b_big, "sub"),
            (
                slab.push_sub_ids(ia, ia).unwrap().0,
                BigUint::default(),
                "sub_self",
            ),
            (
                slab.push_bitand_ids(ia, ib).unwrap().0,
                &a_big & &b_big,
                "bitand",
            ),
            (
                slab.push_bitor_ids(ia, ib).unwrap().0,
                &a_big | &b_big,
                "bitor",
            ),
            (
                slab.push_bitxor_ids(ia, ib).unwrap().0,
                &a_big ^ &b_big,
                "bitxor",
            ),
            (
                slab.push_bitxor_ids(ia, ia).unwrap().0,
                BigUint::default(),
                "bitxor_self",
            ),
            (
                slab.push_add_small_id(ia, u64::MAX).unwrap().0,
                &a_big + BigUint::from(u64::MAX),
                "add_small",
            ),
            (
                slab.push_sub_small_id(ia, u64::MAX).unwrap().0,
                &a_big - BigUint::from(u64::MAX),
                "sub_small",
            ),
            (
                slab.push_mul_small_id(ia, 0).unwrap().0,
                BigUint::default(),
                "mul_small_0",
            ),
            (
                slab.push_mul_small_id(ia, u64::MAX).unwrap().0,
                &a_big * BigUint::from(u64::MAX),
                "mul_small_max",
            ),
            (
                slab.push_div_small_id(ia, 0).unwrap().0,
                BigUint::default(),
                "div_small_0",
            ),
            (
                slab.push_div_small_id(ia, 1).unwrap().0,
                a_big.clone(),
                "div_small_1",
            ),
            (
                slab.push_div_small_id(ia, 0x9e37_79b9_7f4a_7c15_u64)
                    .unwrap()
                    .0,
                &a_big / BigUint::from(0x9e37_79b9_7f4a_7c15_u64),
                "div_small",
            ),
        ] {
            assert_eq!(to_big(&slab, sn), expected, "dirty slab mismatch: {label}");
        }

        // 3. `push_shl_id` across word and non-word shifts over dirty backing limbs.
        for shift in [0u32, 1, 31, 63, 64, 65, 128, 191] {
            let (sn, _) = slab.push_shl_id(ib, shift).unwrap();
            assert_eq!(
                to_big(&slab, sn),
                &b_big << (shift as usize),
                "dirty slab push_shl_id shift={shift}"
            );
        }

        // 4. `push_shifted_masked_bitand_ids` over dirty backing limbs.
        for &(sh, mb) in &[
            (0u64, None),
            (1, None),
            (63, None),
            (64, None),
            (65, Some(64u32)),
            (65, Some(65u32)),
            (193, Some(512u32)),
        ] {
            let (sn, _) = slab.push_shifted_masked_bitand_ids(ia, sh, mb, ib).unwrap();
            let mut exp = &a_big >> (sh as usize);
            if let Some(w) = mb {
                exp &= (BigUint::from(1u64) << (w as usize)) - 1u64;
            }
            exp &= &b_big;
            assert_eq!(
                to_big(&slab, sn),
                exp,
                "dirty slab shifted_masked_bitand sh={sh} mb={mb:?}"
            );
        }

        // 5. `push_sparse_bit_positions` over dirty backing limbs (untouched gap limbs MUST be 0).
        let sparse_pos = [3u32, 64, 193, 1025, 2500];
        let (sn_sparse, _) = slab.push_sparse_bit_positions(&sparse_pos).unwrap();
        let mut exp_sparse = BigUint::default();
        for &p in &sparse_pos {
            exp_sparse |= BigUint::from(1u64) << (p as usize);
        }
        assert_eq!(to_big(&slab, sn_sparse), exp_sparse);

        // 6. `push_mul_disjoint_sparse_{id,slice}` over dirty backing limbs across ALL three
        //    splice tiers (`lt12`: slen 2..=12, `12_15`: slen 13..=16, `wide`: slen 17..=20)
        //    with large untouched zero gaps between shifted copies.
        for slen in [2usize, 5, 9, 12, 13, 14, 15, 16, 17, 20] {
            let mut short_limbs = vec![0u64; slen];
            for (k, w) in short_limbs.iter_mut().enumerate() {
                *w = (k as u64 + 1).wrapping_mul(0x517c_c1b7_2722_0a95);
            }
            short_limbs[slen - 1] |= 1u64 << 37;
            let short_big = limbs_to_biguint(&short_limbs);
            let gap = (limbs_bit_len(&short_limbs) as u32) + 257;
            let positions = [0u32, gap, 2 * gap + 1, 3 * gap + 63];
            let long_len = ((positions[3] as usize) >> 6) + 1;
            let mut long_big = BigUint::default();
            for &p in &positions {
                long_big |= BigUint::from(1u64) << (p as usize);
            }
            let expected = &short_big * &long_big;

            // Dirty-poison the tail of the slab before every splice test.
            let used_before = slab.used_limbs;
            let need = used_before + slen + long_len + 16;
            if slab.limbs.len() < need {
                slab.limbs.resize(need, u64::MAX);
            }
            slab.limbs[used_before..need].fill(u64::MAX);

            let (SlabNat::Slab(sid), _) = slab.push_limbs(&short_limbs).unwrap() else {
                panic!("expected Slab for short_limbs slen={slen}");
            };
            let (prod_id, _) = slab
                .push_mul_disjoint_sparse_id(sid, long_len, &positions)
                .unwrap();
            assert_eq!(
                to_big(&slab, prod_id),
                expected,
                "dirty slab push_mul_disjoint_sparse_id slen={slen}"
            );

            let used_mid = slab.used_limbs;
            let need2 = used_mid + slen + long_len + 16;
            if slab.limbs.len() < need2 {
                slab.limbs.resize(need2, u64::MAX);
            }
            slab.limbs[used_mid..need2].fill(u64::MAX);
            let (prod_sl, _) = slab
                .push_mul_disjoint_sparse_slice(&short_limbs, long_len, &positions)
                .unwrap();
            assert_eq!(
                to_big(&slab, prod_sl),
                expected,
                "dirty slab push_mul_disjoint_sparse_slice slen={slen}"
            );
        }
    }

    #[test]
    fn push_add_sub_16_and_8_chunk_carry_borrow_edges() {
        let mut slab = BigNatSlab::default();
        let to_big = |s: &BigNatSlab, sn: SlabNat| match sn {
            SlabNat::Small(k) => BigUint::from(k),
            SlabNat::Slab(id) => s.to_biguint(id),
        };
        let check_add_sub = |slab: &mut BigNatSlab, a: &[u64], b: &[u64], tag: &str| {
            let ba = limbs_to_biguint(a);
            let bb = limbs_to_biguint(b);
            let (SlabNat::Slab(ia), _) = slab.push_limbs(a).unwrap() else {
                panic!("expected Slab a ({tag})");
            };
            let (SlabNat::Slab(ib), _) = slab.push_limbs(b).unwrap() else {
                panic!("expected Slab b ({tag})");
            };
            let (add_sn, _) = slab.push_add_ids(ia, ib).unwrap();
            assert_eq!(to_big(slab, add_sn), &ba + &bb, "add mismatch ({tag})");
            let (add_rev, _) = slab.push_add_ids(ib, ia).unwrap();
            assert_eq!(to_big(slab, add_rev), &ba + &bb, "add rev mismatch ({tag})");
            let (sub_sn, _) = slab.push_sub_ids(ia, ib).unwrap();
            let exp_ab = if ba > bb {
                &ba - &bb
            } else {
                BigUint::default()
            };
            assert_eq!(to_big(slab, sub_sn), exp_ab, "sub ab mismatch ({tag})");
            let (sub_ba, _) = slab.push_sub_ids(ib, ia).unwrap();
            let exp_ba = if bb > ba {
                &bb - &ba
            } else {
                BigUint::default()
            };
            assert_eq!(to_big(slab, sub_ba), exp_ba, "sub ba mismatch ({tag})");
        };

        // 1. Pure carry-free across 43 limbs (2*16 + 8 + 3).
        let a_cf = vec![0x1111_2222_3333_4444u64; 43];
        let b_cf = vec![0x0101_0202_0303_0404u64; 43];
        check_add_sub(&mut slab, &a_cf, &b_cf, "carry-free-43");

        // 2. Single carry/borrow injected at every boundary lane (0, 7, 8, 15, 16, 31, 32, 39).
        for &lane in &[0usize, 7, 8, 15, 16, 23, 24, 31, 32, 39, 41] {
            let mut a = vec![0x1000_0000_0000_0000u64; 43];
            let mut b = vec![0x0100_0000_0000_0000u64; 43];
            a[lane] = u64::MAX;
            b[lane] = 1;
            check_add_sub(&mut slab, &a, &b, &format!("carry-at-{lane}"));

            // Multi-chunk ripple across chunk boundary (lane -> lane+18 -> stop -> carry-free tail).
            let mut a_rip = vec![0x0000_0000_0000_0001u64; 52];
            let mut b_rip = vec![0x0000_0000_0000_0001u64; 52];
            for k in lane..(lane + 18).min(50) {
                a_rip[k] = u64::MAX;
                b_rip[k] = 0;
            }
            b_rip[lane] = 1;
            check_add_sub(&mut slab, &a_rip, &b_rip, &format!("ripple-at-{lane}"));

            // Borrow ripple across chunk boundary.
            let mut a_brw = vec![0u64; 52];
            let mut b_brw = vec![0u64; 52];
            a_brw[51] = 1;
            b_brw[lane] = 2;
            b_brw[50] = 1;
            check_add_sub(&mut slab, &a_brw, &b_brw, &format!("borrow-at-{lane}"));
        }

        // 3. Full carry cascade into extra top limb (`lh + 1`) across 32, 40, and 43 limbs.
        for &n in &[16usize, 24, 32, 40, 43] {
            let a_max = vec![u64::MAX; n];
            let mut b_one = vec![0u64; n];
            b_one[0] = 1;
            b_one[n - 1] = 0;
            let mut b_two = vec![0u64; 2];
            b_two[0] = 1;
            b_two[1] = 1;
            check_add_sub(&mut slab, &a_max, &b_two, &format!("full-carry-short-{n}"));
            let mut a_hi = vec![0u64; n + 1];
            a_hi[n] = 1;
            let mut b_almost = vec![u64::MAX; n];
            b_almost[0] = u64::MAX - 41;
            check_add_sub(&mut slab, &a_hi, &b_almost, &format!("collapse-small-{n}"));
        }
    }

    #[test]
    fn filter_sparse_bits_and_splice_all_widths_exact() {
        // 1. `filter_sparse_bits` exactness across lengths (0..=100) and shifts.
        let mut src = vec![0u64; 64];
        for (i, w) in src.iter_mut().enumerate() {
            *w = (i as u64 + 1)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .rotate_left((i % 63) as u32);
        }
        let src_bits = limbs_bit_len(&src) as usize;
        for &shift in &[0usize, 1, 31, 63, 64, 65, 193] {
            for &count in &[0usize, 1, 2, 3, 4, 5, 7, 8, 9, 17, 100] {
                let mut active = Vec::with_capacity(count);
                for k in 0..count {
                    let p = k * 37 + (k % 5);
                    if p + shift < src_bits {
                        active.push(p as u32);
                    }
                }
                let mut dst = vec![0xdead_beefu32; active.len() + 3];
                let got_len = filter_sparse_bits(&src, shift, &active, &mut dst);
                let expected: Vec<u32> = active
                    .iter()
                    .copied()
                    .filter(|&p| {
                        let sb = (p as usize) + shift;
                        ((src[sb >> 6] >> (sb & 63)) & 1) == 1
                    })
                    .collect();
                assert_eq!(
                    &dst[..got_len],
                    expected.as_slice(),
                    "filter_sparse_bits mismatch shift={shift} count={count}"
                );
            }
        }

        // 2. Tight-gap (`gap == short_bits`, exercising `prev_j + slen == j` boundary) across
        //    every `slen in 2..=20` and initial offsets `0, 1, 31, 63`.
        let mut slab = BigNatSlab::default();
        for slen in 2usize..=20 {
            let mut short = vec![0u64; slen];
            for (k, w) in short.iter_mut().enumerate() {
                *w = 0xaaaa_5555_1234_5678u64.wrapping_add((k as u64) * 0x0101_0101_0101_0101);
            }
            for &top_bit in &[0u32, 13, 62, 63] {
                short[slen - 1] = (1u64 << top_bit) | (short[slen - 1] & ((1u64 << top_bit) - 1));
                let short_big = limbs_to_biguint(&short);
                let sbits = limbs_bit_len(&short) as u32;
                for &start in &[0u32, 1, 31, 63] {
                    // Exact tight gap `sbits`, plus `sbits + 1`, plus aligned `tz == 0`.
                    let p0 = start;
                    let p1 = p0 + sbits;
                    let p2 = p1 + sbits + 1;
                    let p3 = (p2 + sbits).div_ceil(64) * 64; // tz == 0
                    let p4 = p3 + sbits;
                    let positions = [p0, p1, p2, p3, p4];
                    let long_len = ((p4 as usize) >> 6) + 1;
                    let mut long_big = BigUint::default();
                    for &p in &positions {
                        long_big |= BigUint::from(1u64) << (p as usize);
                    }
                    let (sn, _) = slab
                        .push_mul_disjoint_sparse_slice(&short, long_len, &positions)
                        .unwrap();
                    let got = match sn {
                        SlabNat::Small(k) => BigUint::from(k),
                        SlabNat::Slab(id) => slab.to_biguint(id),
                    };
                    assert_eq!(
                        got,
                        &short_big * &long_big,
                        "tight-gap splice failed slen={slen} top_bit={top_bit} start={start}"
                    );
                }
            }
        }
    }
}
