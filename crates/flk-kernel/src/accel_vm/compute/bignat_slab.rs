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
    spans: Vec<(u32, u32)>,
}

impl BigNatSlab {
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.limbs.clear();
        self.spans.clear();
    }

    #[inline]
    pub(crate) fn shrink_if_oversized(&mut self, max_limbs: usize, max_spans: usize) {
        self.limbs.clear();
        if self.limbs.capacity() > max_limbs {
            self.limbs = Vec::new();
        }
        self.spans.clear();
        if self.spans.capacity() > max_spans {
            self.spans = Vec::new();
        }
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
        let st = u32::try_from(self.limbs.len()).ok()?;
        let ln = u32::try_from(slice.len()).ok()?;
        let new_id = u32::try_from(self.spans.len()).ok()?;
        self.limbs.extend_from_slice(slice);
        self.spans.push((st, ln));
        Some((new_id, slice.len().saturating_mul(8)))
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
                let st = u32::try_from(self.limbs.len()).ok()?;
                let ln = u32::try_from(n).ok()?;
                let id = u32::try_from(self.spans.len()).ok()?;
                self.limbs.extend_from_slice(slice);
                self.spans.push((st, ln));
                Some((SlabNat::Slab(id), n.saturating_mul(8)))
            }
        }
    }

    /// Ingest a `num_bigint::BigUint` into contiguous 64-bit limbs.
    pub(crate) fn push_biguint(&mut self, b: &BigUint) -> Option<(SlabNat, usize)> {
        if b.bits() > MAX_BITS {
            return None;
        }
        let st = u32::try_from(self.limbs.len()).ok()?;
        for w in b.iter_u64_digits() {
            self.limbs.push(w);
        }
        while self.limbs.len() > st as usize && self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        let n = self.limbs.len() - st as usize;
        match n {
            0 => Some((SlabNat::Small(0), 0)),
            1 => {
                let v = self.limbs.pop().unwrap_or(0);
                Some((SlabNat::Small(v), 0))
            }
            _ => {
                let Some(ln) = u32::try_from(n).ok() else {
                    self.limbs.truncate(st as usize);
                    return None;
                };
                let Some(id) = u32::try_from(self.spans.len()).ok() else {
                    self.limbs.truncate(st as usize);
                    return None;
                };
                self.spans.push((st, ln));
                Some((SlabNat::Slab(id), n.saturating_mul(8)))
            }
        }
    }

    /// Convert slab entry to `BigUint` (used only for rare large mul/div/rem/gcd/pow or final readback).
    pub(crate) fn to_biguint(&self, id: u32) -> BigUint {
        limbs_to_biguint(self.limbs(id))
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

/// Left-shift `xs << shift` (bounded by `MAX_BITS`).
pub(crate) fn limbs_shl(xs: &[u64], shift: u32) -> Option<Vec<u64>> {
    let bits = limbs_bit_len(xs);
    if bits == 0 {
        return Some(Vec::new());
    }
    if bits.checked_add(u64::from(shift))? > MAX_BITS {
        return None;
    }
    let word = (shift / 64) as usize;
    let bit = shift % 64;
    let mut out = vec![0u64; word + xs.len() + usize::from(bit != 0)];
    if bit == 0 {
        out[word..word + xs.len()].copy_from_slice(xs);
    } else {
        let mut carry = 0u64;
        for (i, &w) in xs.iter().enumerate() {
            out[word + i] = (w << bit) | carry;
            carry = w >> (64 - bit);
        }
        out[word + xs.len()] = carry;
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    Some(out)
}

pub(crate) fn limbs_add_small(xs: &[u64], y: u64) -> Vec<u64> {
    if xs.is_empty() {
        return if y == 0 { Vec::new() } else { vec![y] };
    }
    let mut out = Vec::with_capacity(xs.len() + 1);
    let mut carry = y;
    for &w in xs {
        let (sum, c) = w.overflowing_add(carry);
        out.push(sum);
        carry = u64::from(c);
    }
    if carry != 0 {
        out.push(carry);
    }
    out
}

pub(crate) fn limbs_sub_small(xs: &[u64], y: u64) -> Vec<u64> {
    if xs.is_empty() {
        return Vec::new();
    }
    if xs.len() == 1 {
        let d = xs[0].saturating_sub(y);
        return if d == 0 { Vec::new() } else { vec![d] };
    }
    let mut out = Vec::with_capacity(xs.len());
    let mut borrow = y;
    for &w in xs {
        let (diff, b) = w.overflowing_sub(borrow);
        out.push(diff);
        borrow = u64::from(b);
    }
    if borrow != 0 {
        return Vec::new();
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    out
}

pub(crate) fn limbs_add_into(a: &[u64], b: &[u64], out: &mut Vec<u64>) {
    out.clear();
    let (hi, lo) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    out.reserve(hi.len() + 1);
    let mut carry = 0u64;
    for i in 0..lo.len() {
        let sum = u128::from(hi[i]) + u128::from(lo[i]) + u128::from(carry);
        out.push(sum as u64);
        carry = (sum >> 64) as u64;
    }
    for &w in &hi[lo.len()..] {
        let (sum, c) = w.overflowing_add(carry);
        out.push(sum);
        carry = u64::from(c);
    }
    if carry != 0 {
        out.push(carry);
    }
}

/// Saturating subtraction `a.saturating_sub(b)` into reusable `out`.
pub(crate) fn limbs_sub_into(a: &[u64], b: &[u64], out: &mut Vec<u64>) {
    out.clear();
    if limbs_cmp(a, b) != Ordering::Greater {
        return;
    }
    out.reserve(a.len());
    let mut borrow = 0u64;
    for i in 0..b.len() {
        let (d1, c1) = a[i].overflowing_sub(b[i]);
        let (d2, c2) = d1.overflowing_sub(borrow);
        out.push(d2);
        borrow = u64::from(c1 || c2);
    }
    for &w in &a[b.len()..] {
        let (d, c) = w.overflowing_sub(borrow);
        out.push(d);
        borrow = u64::from(c);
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

/// Sparse-aware schoolbook multiplication directly on 64-bit limbs into reusable `out`.
/// When `long` is much longer than a dense `short`, iterates outer over `long` so zero limbs
/// in a sparse multiplicand skip the entire inner loop.
pub(crate) fn limbs_mul_into(a: &[u64], b: &[u64], out: &mut Vec<u64>) {
    out.clear();
    if a.is_empty() || b.is_empty() {
        return;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    out.resize(short.len() + long.len(), 0);
    let outer_long = long.len() > short.len().saturating_mul(4)
        && short.iter().filter(|&&w| w != 0).count().saturating_mul(4) >= short.len();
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

pub(crate) fn limbs_bitand_into(a: &[u64], b: &[u64], out: &mut Vec<u64>) {
    out.clear();
    let n = a.len().min(b.len());
    out.reserve(n);
    for i in 0..n {
        out.push(a[i] & b[i]);
    }
    while out.last() == Some(&0) {
        out.pop();
    }
}

pub(crate) fn limbs_bitor_into(a: &[u64], b: &[u64], out: &mut Vec<u64>) {
    out.clear();
    let (hi, lo) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    out.reserve(hi.len());
    for i in 0..lo.len() {
        out.push(hi[i] | lo[i]);
    }
    out.extend_from_slice(&hi[lo.len()..]);
}

pub(crate) fn limbs_bitxor_into(a: &[u64], b: &[u64], out: &mut Vec<u64>) {
    out.clear();
    let (hi, lo) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    out.reserve(hi.len());
    for i in 0..lo.len() {
        out.push(hi[i] ^ lo[i]);
    }
    out.extend_from_slice(&hi[lo.len()..]);
    while out.last() == Some(&0) {
        out.pop();
    }
}

/// Fused `((a >> shift) & ((1 << max_bits) - 1)) & mask` directly on 64-bit limbs into reusable
/// `out`, skipping shift/combine work whenever `mask[i] == 0`.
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
    let bit_shift = (shift % 64) as u32;
    out.reserve(n);
    if bit_shift == 0 {
        for i in 0..n {
            let mut m = mask[i];
            if i == top_word_idx {
                m &= top_mask;
            }
            if m == 0 {
                out.push(0);
            } else {
                out.push(a[word_shift + i] & m);
            }
        }
    } else {
        for i in 0..n {
            let mut m = mask[i];
            if i == top_word_idx {
                m &= top_mask;
            }
            if m == 0 {
                out.push(0);
                continue;
            }
            let lo = a[word_shift + i];
            let hi = a.get(word_shift + i + 1).copied().unwrap_or(0);
            let shifted = (lo >> bit_shift) | (hi << (64 - bit_shift));
            out.push(shifted & m);
        }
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
}
