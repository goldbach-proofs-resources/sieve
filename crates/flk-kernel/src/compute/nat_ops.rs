use num_bigint::BigUint;
use num_traits::{ToPrimitive, Zero};

use super::bignat_slab::{
    limbs_add, limbs_add_small, limbs_bit_len, limbs_bitand, limbs_bitor, limbs_bitxor, limbs_cmp,
    limbs_div_small, limbs_mul, limbs_mul_small, limbs_rem_small, limbs_shifted_bitand, limbs_shl,
    limbs_shr_to_u64, limbs_sub, limbs_sub_small,
};
use super::state::*;
use crate::nat::{power_count, shift_count, NatOp, MAX_BITS};
use crate::nat_fast;
use crate::source::{DeclKind, E, TAG_APP, TAG_CONST};
use crate::types::QuotKind;

/// Extract `(a >> shift) & ((1 << width) - 1)` reading only the relevant limbs.
pub(super) fn slice_big_bits(a: &BigUint, shift: u64, width: u32) -> Option<BigUint> {
    if width == 0 || shift >= a.bits() {
        return Some(BigUint::zero());
    }
    if u64::from(width) > MAX_BITS {
        return None;
    }
    let avail = a.bits() - shift;
    let take_bits = avail.min(u64::from(width));
    let n_u32 = take_bits.div_ceil(32) as usize;
    let word_shift = usize::try_from(shift / 32).ok()?;
    let bit_shift = (shift % 32) as u32;
    let mut out = vec![0u32; n_u32];
    let mut src = a.iter_u32_digits().skip(word_shift);
    if bit_shift == 0 {
        for dst in &mut out {
            *dst = src.next().unwrap_or(0);
        }
    } else {
        let mut lo = src.next().unwrap_or(0);
        for dst in &mut out {
            let hi = src.next().unwrap_or(0);
            *dst = (lo >> bit_shift) | (hi << (32 - bit_shift));
            lo = hi;
        }
    }
    let rem_bits = (take_bits % 32) as u32;
    if rem_bits != 0 {
        if let Some(last) = out.last_mut() {
            *last &= (1u32 << rem_bits) - 1;
        }
    }
    Some(BigUint::new(out))
}

impl<'a> Machine<'a> {
    pub(super) fn same_endpoint(&self, a: T, b: T) -> bool {
        let mut work: Option<Vec<(T, T)>> = None;
        let mut visited = 0usize;
        let mut cur = (a, b);
        loop {
            let mut next = None;
            if !self.same_endpoint_one(cur.0, cur.1, &mut next, &mut work, &mut visited) {
                return false;
            }
            if let Some(pair) = next {
                cur = pair;
                continue;
            }
            let Some(pair) = work.as_mut().and_then(Vec::pop) else {
                return true;
            };
            cur = pair;
        }
    }

    pub(super) fn same_endpoint_one(
        &self,
        a: T,
        b: T,
        next: &mut Option<(T, T)>,
        work: &mut Option<Vec<(T, T)>>,
        visited: &mut usize,
    ) -> bool {
        const MAX_PAIRS: usize = 4096;
        let a = self.deref(a);
        let b = self.deref(b);
        // Soundness guard: erased proof / empty sentinel `0` MUST NEVER equate with `0`.
        if a == 0 || b == 0 {
            return false;
        }
        if a == b {
            if (a & KIND) == SYM_TAG {
                // Unevaluated `SYM_TAG` drops universe arguments; only equate monomorphic constants.
                let n = a & ID_MASK;
                return self.p.by_name.get(n as usize).is_some_and(|&ix| {
                    ix < self.limit
                        && self
                            .p
                            .lists
                            .get(self.p.decls[ix as usize].params)
                            .is_empty()
                });
            }
            return true;
        }
        if let Some(eq) = self.nat_eq_opt(a, b) {
            return eq;
        }
        if (a & KIND) == 0 && (b & KIND) == 0 {
            return match (self.s.cells[a as usize], self.s.cells[b as usize]) {
                (Cell::TypeConst(na), Cell::TypeConst(nb)) => na == nb,
                (Cell::Quot(na, lx), Cell::Quot(nb, ly)) if na == nb => {
                    *visited += 1;
                    if *visited > MAX_PAIRS {
                        return false;
                    }
                    *next = Some((lx, ly));
                    true
                }
                (Cell::Data1(na, fa0), Cell::Data1(nb, fb0)) if na == nb => {
                    if self.p.ctor(na).is_some_and(|c| c.params == 0) {
                        *visited += 1;
                        if *visited > MAX_PAIRS {
                            return false;
                        }
                        *next = Some((fa0, fb0));
                        true
                    } else {
                        false
                    }
                }
                (Cell::Data2(na, fa0, fa1), Cell::Data2(nb, fb0, fb1)) if na == nb => {
                    if self.p.ctor(na).is_some_and(|c| c.params == 0) {
                        *visited += 2;
                        if *visited > MAX_PAIRS {
                            return false;
                        }
                        work.get_or_insert_with(Vec::new).push((fa1, fb1));
                        *next = Some((fa0, fb0));
                        true
                    } else {
                        false
                    }
                }
                (Cell::Data(na, fa), Cell::Data(nb, fb)) if na == nb && fa.len == fb.len => {
                    let is_quot_ctor = self.p.by_name.get(na as usize).is_some_and(|&ix| {
                        ix < self.limit
                            && matches!(
                                self.p.decls[ix as usize].kind,
                                DeclKind::Quot(QuotKind::Ctor)
                            )
                    });
                    if is_quot_ctor {
                        let sa = fa.slice(&self.s.packed);
                        let sb = fb.slice(&self.s.packed);
                        if let (Some(&lx), Some(&ly)) = (sa.first(), sb.first()) {
                            *visited += 1;
                            if *visited > MAX_PAIRS {
                                return false;
                            }
                            *next = Some((lx, ly));
                            return true;
                        }
                        false
                    } else if let Some(c) = self.p.ctor(na) {
                        if c.params == 0 {
                            let sa = fa.slice(&self.s.packed);
                            let sb = fb.slice(&self.s.packed);
                            let stack = work.get_or_insert_with(Vec::new);
                            for (&fx, &fy) in sa.iter().zip(sb.iter()) {
                                *visited += 1;
                                if *visited > MAX_PAIRS {
                                    return false;
                                }
                                stack.push((fx, fy));
                            }
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
                _ => false,
            };
        }
        false
    }

    /// Fast symbolic/concrete equality check between two `Nat` values.
    /// Returns `Some(true/false)` iff BOTH `a` and `b` are concrete `Nat` values.
    pub(super) fn nat_eq_opt(&self, a: T, b: T) -> Option<bool> {
        let a = self.deref(a);
        let b = self.deref(b);
        if let (Some(x), Some(y)) = (self.as_u64(a), self.as_u64(b)) {
            return Some(x == y);
        }
        let ca = ((a & KIND) == 0 && a != 0).then(|| self.s.cells[a as usize]);
        let cb = ((b & KIND) == 0 && b != 0).then(|| self.s.cells[b as usize]);
        match (ca, cb) {
            (Some(Cell::Power(k1)), Some(Cell::Power(k2))) => return Some(k1 == k2),
            (Some(Cell::Ones(k1)), Some(Cell::Ones(k2))) => return Some(k1 == k2),
            (Some(Cell::Power(k)), _) if k >= 64 && self.as_u64(b).is_some() => return Some(false),
            (_, Some(Cell::Power(k))) if k >= 64 && self.as_u64(a).is_some() => return Some(false),
            (Some(Cell::Ones(k)), _) if k > 64 && self.as_u64(b).is_some() => return Some(false),
            (_, Some(Cell::Ones(k))) if k > 64 && self.as_u64(a).is_some() => return Some(false),
            _ => {}
        }
        // Native 64-bit `BigNatSlab` equality without materializing `BigUint`.
        if let Some((ia, off_a)) = self.big_slab_ref(a) {
            if off_a == 0 {
                if let Some((ib, 0)) = self.big_slab_ref(b) {
                    return Some(self.s.bigs.limbs(ia) == self.s.bigs.limbs(ib));
                }
            }
            if self.as_u64(b).is_some()
                && self.s.bigs.bit_len(ia).saturating_sub(u64::from(off_a)) > 64
            {
                return Some(false);
            }
        }
        if let Some((ib, off_b)) = self.big_slab_ref(b) {
            if self.as_u64(a).is_some()
                && self.s.bigs.bit_len(ib).saturating_sub(u64::from(off_b)) > 64
            {
                return Some(false);
            }
        }
        let x = self.operand(a)?;
        let y = self.operand(b)?;
        Some(x.as_ref() == y.as_ref())
    }

    pub(super) fn op_bits(&mut self, op: NatOp, a: T, b: T) -> Option<T> {
        use NatOp::*;
        let a = self.deref(a);
        let b = self.deref(b);
        let ca = ((a & KIND) == 0 && a != 0).then(|| self.s.cells[a as usize]);
        let cb = ((b & KIND) == 0 && b != 0).then(|| self.s.cells[b as usize]);

        // Constructing symbolic `Power(k)` = `1 << k`.
        if matches!(op, Shl) {
            if self.as_u64(a) == Some(1) {
                if let Some(y) = self.as_u64(b) {
                    if y < MAX_BITS {
                        return self.alloc(Cell::Power(y as u32));
                    }
                    return None;
                }
            }
            if let (Some(Cell::Power(k)), Some(y)) = (ca, self.as_u64(b)) {
                let sum = u64::from(k).checked_add(y)?;
                if sum < MAX_BITS {
                    return self.alloc(Cell::Power(sum as u32));
                }
                return None;
            }
        }
        if matches!(op, Pow) && self.as_u64(a) == Some(2) {
            if let Some(y) = self.as_u64(b) {
                if y < MAX_BITS {
                    return self.alloc(Cell::Power(y as u32));
                }
                return None;
            }
        }
        // `Power(k) - 1 == Ones(k)`, `Ones(k) + 1 == Power(k)`.
        if matches!(op, Sub) {
            if let (Some(Cell::Power(k)), Some(1)) = (ca, self.as_u64(b)) {
                return if k <= 64 {
                    self.num(if k == 64 { u64::MAX } else { (1u64 << k) - 1 })
                } else {
                    self.alloc(Cell::Ones(k))
                };
            }
        }
        if matches!(op, Add) {
            if let (Some(Cell::Ones(k)), Some(1)) = (ca, self.as_u64(b)) {
                return if k < 64 {
                    self.num(1u64 << k)
                } else if u64::from(k) < MAX_BITS {
                    self.alloc(Cell::Power(k))
                } else {
                    None
                };
            }
            if let (Some(1), Some(Cell::Ones(k))) = (self.as_u64(a), cb) {
                return if k < 64 {
                    self.num(1u64 << k)
                } else if u64::from(k) < MAX_BITS {
                    self.alloc(Cell::Power(k))
                } else {
                    None
                };
            }
        }
        // `Shr` on `Power(k)` / `Ones(k)`.
        if matches!(op, Shr) {
            if let Some(s) = self.as_u64(b) {
                match ca {
                    Some(Cell::Power(k)) => {
                        if s > u64::from(k) {
                            return Some(NUM_TAG);
                        }
                        let rem = u64::from(k) - s;
                        return if rem < 64 {
                            self.num(1u64 << rem)
                        } else {
                            self.alloc(Cell::Power(rem as u32))
                        };
                    }
                    Some(Cell::Ones(k)) => {
                        if s >= u64::from(k) {
                            return Some(NUM_TAG);
                        }
                        let rem = u64::from(k) - s;
                        return if rem <= 64 {
                            self.num(if rem == 64 {
                                u64::MAX
                            } else {
                                (1u64 << rem) - 1
                            })
                        } else {
                            self.alloc(Cell::Ones(rem as u32))
                        };
                    }
                    Some(Cell::MaskedShift(base, off, width)) => {
                        if s >= u64::from(width) {
                            return Some(NUM_TAG);
                        }
                        let ns = u32::try_from(s).ok()?;
                        let noff = off.checked_add(ns)?;
                        let nw = width - ns;
                        if nw <= 64 {
                            let mask = if nw == 64 { u64::MAX } else { (1u64 << nw) - 1 };
                            if let Some((ib, ex)) = self.big_slab_ref(base) {
                                let total = u64::from(noff.checked_add(ex)?);
                                return self
                                    .num(limbs_shr_to_u64(self.s.bigs.limbs(ib), total) & mask);
                            }
                            if let Some((xb, ex)) = self.big_ref(base) {
                                let total = u64::from(noff.checked_add(ex)?);
                                return self.num(nat_fast::big_shr_to_u64(xb, total) & mask);
                            }
                        } else {
                            return self.alloc(Cell::MaskedShift(base, noff, nw));
                        }
                    }
                    _ => {}
                }
            }
        }
        // `Xor` with `Ones(w)` creates `Inverted(base, w)`.
        if matches!(op, Xor) {
            if let (Some(Cell::Ones(w)), Some(x)) = (ca, self.as_u64(b)) {
                if w > 64 {
                    return self.alloc(Cell::Inverted(b, w));
                }
                let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                return self.num(mask ^ x);
            }
            if let (Some(x), Some(Cell::Ones(w))) = (self.as_u64(a), cb) {
                if w > 64 {
                    return self.alloc(Cell::Inverted(a, w));
                }
                let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
                return self.num(mask ^ x);
            }
        }
        // `And` on `Power(k)` / `Ones(k)`.
        if matches!(op, And) {
            if let (Some(Cell::Power(k)), Some(y)) = (ca, self.as_u64(b)) {
                return if k >= 64 {
                    Some(NUM_TAG)
                } else {
                    self.num((1u64 << k) & y)
                };
            }
            if let (Some(x), Some(Cell::Power(k))) = (self.as_u64(a), cb) {
                return if k >= 64 {
                    Some(NUM_TAG)
                } else {
                    self.num(x & (1u64 << k))
                };
            }
            if let (Some(Cell::Power(k)), Some(Cell::Ones(w))) = (ca, cb) {
                return if k >= w { Some(NUM_TAG) } else { Some(a) };
            }
            if let (Some(Cell::Ones(w)), Some(Cell::Power(k))) = (ca, cb) {
                return if k >= w { Some(NUM_TAG) } else { Some(b) };
            }
            if let Some(Cell::Ones(k)) = cb {
                if let Some(x) = self.as_u64(a) {
                    if k >= 64 {
                        return Some(a);
                    }
                    return self.num(x & ((1u64 << k) - 1));
                }
                if let Some(Cell::MaskedShift(base, off, w)) = ca {
                    let nw = w.min(k);
                    if nw <= 64 {
                        let mask = if nw == 64 { u64::MAX } else { (1u64 << nw) - 1 };
                        if let Some((ib, ex)) = self.big_slab_ref(base) {
                            let total = u64::from(off.checked_add(ex)?);
                            return self.num(limbs_shr_to_u64(self.s.bigs.limbs(ib), total) & mask);
                        }
                        if let Some((xb, ex)) = self.big_ref(base) {
                            let total = u64::from(off.checked_add(ex)?);
                            return self.num(nat_fast::big_shr_to_u64(xb, total) & mask);
                        }
                    } else {
                        return self.alloc(Cell::MaskedShift(base, off, nw));
                    }
                }
                if let Some((ia, offset)) = self.big_slab_ref(a) {
                    if k <= 64 {
                        let mask = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
                        return self.num(
                            limbs_shr_to_u64(self.s.bigs.limbs(ia), u64::from(offset)) & mask,
                        );
                    }
                    let base = if let Cell::Shifted(inner, _) = self.s.cells[a as usize] {
                        inner
                    } else {
                        a
                    };
                    return self.alloc(Cell::MaskedShift(base, offset, k));
                }
                if let Some((x, offset)) = self.big_ref(a) {
                    if k <= 64 {
                        let mask = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
                        return self.num(nat_fast::big_shr_to_u64(x, u64::from(offset)) & mask);
                    }
                    let base = if let Cell::Shifted(inner, _) = self.s.cells[a as usize] {
                        inner
                    } else {
                        a
                    };
                    return self.alloc(Cell::MaskedShift(base, offset, k));
                }
            }
            if let Some(Cell::Ones(k)) = ca {
                if let Some(y) = self.as_u64(b) {
                    if k >= 64 {
                        return Some(b);
                    }
                    return self.num(y & ((1u64 << k) - 1));
                }
                if let Some(Cell::MaskedShift(base, off, w)) = cb {
                    let nw = w.min(k);
                    if nw <= 64 {
                        let mask = if nw == 64 { u64::MAX } else { (1u64 << nw) - 1 };
                        if let Some((ib, ex)) = self.big_slab_ref(base) {
                            let total = u64::from(off.checked_add(ex)?);
                            return self.num(limbs_shr_to_u64(self.s.bigs.limbs(ib), total) & mask);
                        }
                        if let Some((xb, ex)) = self.big_ref(base) {
                            let total = u64::from(off.checked_add(ex)?);
                            return self.num(nat_fast::big_shr_to_u64(xb, total) & mask);
                        }
                    } else {
                        return self.alloc(Cell::MaskedShift(base, off, nw));
                    }
                }
                if let Some((ib, offset)) = self.big_slab_ref(b) {
                    if k <= 64 {
                        let mask = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
                        return self.num(
                            limbs_shr_to_u64(self.s.bigs.limbs(ib), u64::from(offset)) & mask,
                        );
                    }
                    let base = if let Cell::Shifted(inner, _) = self.s.cells[b as usize] {
                        inner
                    } else {
                        b
                    };
                    return self.alloc(Cell::MaskedShift(base, offset, k));
                }
                if let Some((y, offset)) = self.big_ref(b) {
                    if k <= 64 {
                        let mask = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
                        return self.num(nat_fast::big_shr_to_u64(y, u64::from(offset)) & mask);
                    }
                    let base = if let Cell::Shifted(inner, _) = self.s.cells[b as usize] {
                        inner
                    } else {
                        b
                    };
                    return self.alloc(Cell::MaskedShift(base, offset, k));
                }
            }
            if let (Some(Cell::MaskedShift(base, off, _w)), Some(y)) = (ca, self.as_u64(b)) {
                if let Some((ib, ex)) = self.big_slab_ref(base) {
                    let total = u64::from(off.checked_add(ex)?);
                    return self.num(limbs_shr_to_u64(self.s.bigs.limbs(ib), total) & y);
                }
                if let Some((xb, ex)) = self.big_ref(base) {
                    let total = u64::from(off.checked_add(ex)?);
                    return self.num(nat_fast::big_shr_to_u64(xb, total) & y);
                }
            }
            if let (Some(x), Some(Cell::MaskedShift(base, off, _w))) = (self.as_u64(a), cb) {
                if let Some((ib, ex)) = self.big_slab_ref(base) {
                    let total = u64::from(off.checked_add(ex)?);
                    return self.num(limbs_shr_to_u64(self.s.bigs.limbs(ib), total) & x);
                }
                if let Some((xb, ex)) = self.big_ref(base) {
                    let total = u64::from(off.checked_add(ex)?);
                    return self.num(nat_fast::big_shr_to_u64(xb, total) & x);
                }
            }
        }
        // `Mod` by `Power(k)` or `Power(k) % y`.
        if matches!(op, Mod) {
            if let (Some(Cell::Power(k)), Some(Cell::Power(w))) = (ca, cb) {
                return if k >= w { Some(NUM_TAG) } else { Some(a) };
            }
            if let (Some(Cell::Power(k)), Some(y)) = (ca, self.as_u64(b)) {
                if y == 0 {
                    return Some(a);
                }
                if y.is_power_of_two() && k >= y.trailing_zeros() {
                    return Some(NUM_TAG);
                }
            }
            if let (Some(Cell::MaskedShift(base, off, _w)), Some(y)) = (ca, self.as_u64(b)) {
                if y == 0 {
                    return Some(a);
                }
                if y.is_power_of_two() {
                    if let Some((ib, ex)) = self.big_slab_ref(base) {
                        let total = u64::from(off.checked_add(ex)?);
                        return self.num(limbs_shr_to_u64(self.s.bigs.limbs(ib), total) & (y - 1));
                    }
                    if let Some((xb, ex)) = self.big_ref(base) {
                        let total = u64::from(off.checked_add(ex)?);
                        return self.num(nat_fast::big_shr_to_u64(xb, total) & (y - 1));
                    }
                }
            }
            if let Some(Cell::Power(k)) = cb {
                if let Some(x) = self.as_u64(a) {
                    if k >= 64 {
                        return Some(a);
                    }
                    return self.num(x & ((1u64 << k) - 1));
                }
                if let Some(Cell::MaskedShift(base, off, w)) = ca {
                    let nw = w.min(k);
                    if nw <= 64 {
                        let mask = if nw == 64 { u64::MAX } else { (1u64 << nw) - 1 };
                        if let Some((ib, ex)) = self.big_slab_ref(base) {
                            let total = u64::from(off.checked_add(ex)?);
                            return self.num(limbs_shr_to_u64(self.s.bigs.limbs(ib), total) & mask);
                        }
                        if let Some((xb, ex)) = self.big_ref(base) {
                            let total = u64::from(off.checked_add(ex)?);
                            return self.num(nat_fast::big_shr_to_u64(xb, total) & mask);
                        }
                    } else {
                        return self.alloc(Cell::MaskedShift(base, off, nw));
                    }
                }
                if let Some((ia, offset)) = self.big_slab_ref(a) {
                    if k <= 64 {
                        let mask = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
                        return self.num(
                            limbs_shr_to_u64(self.s.bigs.limbs(ia), u64::from(offset)) & mask,
                        );
                    }
                    let base = if let Cell::Shifted(inner, _) = self.s.cells[a as usize] {
                        inner
                    } else {
                        a
                    };
                    return self.alloc(Cell::MaskedShift(base, offset, k));
                }
                if let Some((x, offset)) = self.big_ref(a) {
                    if k <= 64 {
                        let mask = if k == 64 { u64::MAX } else { (1u64 << k) - 1 };
                        return self.num(nat_fast::big_shr_to_u64(x, u64::from(offset)) & mask);
                    }
                    let base = if let Cell::Shifted(inner, _) = self.s.cells[a as usize] {
                        inner
                    } else {
                        a
                    };
                    return self.alloc(Cell::MaskedShift(base, offset, k));
                }
            }
        }
        if matches!(op, Div) {
            if let Some(Cell::Power(k)) = cb {
                let shift_cell = self.num(u64::from(k))?;
                return self.eval_nat_op(Shr, a, shift_cell);
            }
            if let (Some(Cell::Power(_)), Some(y)) = (ca, self.as_u64(b)) {
                if y == 0 {
                    return Some(NUM_TAG);
                }
                if y.is_power_of_two() {
                    let shift_cell = self.num(u64::from(y.trailing_zeros()))?;
                    return self.eval_nat_op(Shr, a, shift_cell);
                }
            }
        }
        // Fast `Beq`/`Ble` on `Power`/`Ones`.
        match (op, ca, cb) {
            (Beq, Some(Cell::Power(k1)), Some(Cell::Power(k2))) => return self.boolean(k1 == k2),
            (Ble, Some(Cell::Power(k1)), Some(Cell::Power(k2))) => return self.boolean(k1 <= k2),
            (Beq, Some(Cell::Ones(k1)), Some(Cell::Ones(k2))) => return self.boolean(k1 == k2),
            (Ble, Some(Cell::Ones(k1)), Some(Cell::Ones(k2))) => return self.boolean(k1 <= k2),
            (Beq, Some(Cell::Power(k)), _) if k >= 64 && self.as_u64(b).is_some() => {
                return self.boolean(false);
            }
            (Beq, _, Some(Cell::Power(k))) if k >= 64 && self.as_u64(a).is_some() => {
                return self.boolean(false);
            }
            (Ble, Some(Cell::Power(k)), _) if k >= 64 && self.as_u64(b).is_some() => {
                return self.boolean(false);
            }
            (Ble, _, Some(Cell::Power(k))) if k >= 64 && self.as_u64(a).is_some() => {
                return self.boolean(true);
            }
            _ => {}
        }
        None
    }

    pub(super) fn eval_nat_op(&mut self, op: NatOp, a: T, b: T) -> Option<T> {
        let a = self.deref(a);
        let b = self.deref(b);
        if let (Some(x), Some(y)) = (self.as_u64(a), self.as_u64(b)) {
            let small = match op {
                NatOp::Add => x.checked_add(y),
                NatOp::Sub => Some(x.saturating_sub(y)),
                NatOp::Mul => x.checked_mul(y),
                NatOp::Div => Some(x.checked_div(y).unwrap_or(0)),
                NatOp::Mod => Some(x.checked_rem(y).unwrap_or(x)),
                NatOp::Pow if y <= u64::from(u32::MAX) => x.checked_pow(y as u32),
                NatOp::Pow => None,
                NatOp::Gcd => Some(nat_fast::gcd_u64(x, y)),
                NatOp::And => Some(x & y),
                NatOp::Or => Some(x | y),
                NatOp::Xor => Some(x ^ y),
                NatOp::Shl => {
                    if y < 64 && y <= u64::from(x.leading_zeros()) {
                        Some(x << y)
                    } else {
                        None
                    }
                }
                NatOp::Shr => Some(if y >= 64 { 0 } else { x >> y }),
                NatOp::Beq => return self.boolean(x == y),
                NatOp::Ble => return self.boolean(x <= y),
            };
            if let Some(z) = small {
                return self.num(z);
            }
        }
        self.eval_nat_op_big(op, a, b)
    }

    #[cold]
    pub(super) fn eval_nat_op_big(&mut self, op: NatOp, a: T, b: T) -> Option<T> {
        if let Some(v) = self.op_bits(op, a, b) {
            return Some(v);
        }
        // Native 64-bit `BigNatSlab` fast paths (zero `BigUint` heap allocations).
        if let (Some((ia, offset)), Some(y)) = (self.big_slab_ref(a), self.as_u64(b)) {
            let x_bits = self.s.bigs.bit_len(ia);
            let rem_bits = x_bits.saturating_sub(u64::from(offset));
            match op {
                NatOp::Shr => {
                    if y >= rem_bits {
                        return Some(NUM_TAG);
                    }
                    let shift = offset.checked_add(u32::try_from(y).ok()?)?;
                    if x_bits.saturating_sub(u64::from(shift)) <= 64 {
                        return self.num(limbs_shr_to_u64(self.s.bigs.limbs(ia), u64::from(shift)));
                    }
                    let base = if let Cell::Shifted(k, _) = self.s.cells[a as usize] {
                        k
                    } else {
                        a
                    };
                    return self.alloc(Cell::Shifted(base, shift));
                }
                NatOp::And => {
                    return self
                        .num(limbs_shr_to_u64(self.s.bigs.limbs(ia), u64::from(offset)) & y);
                }
                NatOp::Mod if y == 0 => return Some(a),
                NatOp::Mod if y.is_power_of_two() => {
                    return self
                        .num(limbs_shr_to_u64(self.s.bigs.limbs(ia), u64::from(offset)) & (y - 1));
                }
                NatOp::Mod if offset == 0 => {
                    return self.num(limbs_rem_small(self.s.bigs.limbs(ia), y)?);
                }
                NatOp::Div if y == 0 => return Some(NUM_TAG),
                NatOp::Div if y.is_power_of_two() => {
                    let amt = self.num(u64::from(y.trailing_zeros()))?;
                    return self.eval_nat_op_big(NatOp::Shr, a, amt);
                }
                NatOp::Div if offset == 0 => {
                    let q = limbs_div_small(self.s.bigs.limbs(ia), y);
                    return self.big_limbs(&q);
                }
                NatOp::Mul if y == 0 => return Some(NUM_TAG),
                NatOp::Mul if y == 1 => return Some(a),
                NatOp::Mul if offset == 0 => {
                    let p = limbs_mul_small(self.s.bigs.limbs(ia), y);
                    return self.big_limbs(&p);
                }
                NatOp::Add if y == 0 => return Some(a),
                NatOp::Add if offset == 0 => {
                    let s = limbs_add_small(self.s.bigs.limbs(ia), y);
                    return self.big_limbs(&s);
                }
                NatOp::Sub if y == 0 => return Some(a),
                NatOp::Sub if offset == 0 => {
                    let d = limbs_sub_small(self.s.bigs.limbs(ia), y);
                    return self.big_limbs(&d);
                }
                NatOp::Shl if offset == 0 => {
                    let bits = shift_count(x_bits, y)?;
                    let shifted = limbs_shl(self.s.bigs.limbs(ia), bits)?;
                    return self.big_limbs(&shifted);
                }
                NatOp::Beq | NatOp::Ble if rem_bits > 64 => return self.boolean(false),
                NatOp::Add
                | NatOp::Sub
                | NatOp::Mul
                | NatOp::Pow
                | NatOp::Div
                | NatOp::Mod
                | NatOp::Gcd
                | NatOp::Beq
                | NatOp::Ble
                | NatOp::Or
                | NatOp::Xor
                | NatOp::Shl => {}
            }
        }
        if let (Some(x), Some((ib, offset))) = (self.as_u64(a), self.big_slab_ref(b)) {
            let y_bits = self.s.bigs.bit_len(ib);
            let rem_bits = y_bits.saturating_sub(u64::from(offset));
            match op {
                NatOp::Beq if rem_bits > 64 => return self.boolean(false),
                NatOp::Ble if rem_bits > 64 => return self.boolean(true),
                NatOp::Mod if rem_bits > 64 => return Some(a),
                NatOp::Div | NatOp::Sub | NatOp::Shr if rem_bits > 64 => return Some(NUM_TAG),
                NatOp::And => {
                    return self
                        .num(limbs_shr_to_u64(self.s.bigs.limbs(ib), u64::from(offset)) & x);
                }
                NatOp::Mul if x == 0 => return Some(NUM_TAG),
                NatOp::Mul if x == 1 => return Some(b),
                NatOp::Mul if offset == 0 => {
                    let p = limbs_mul_small(self.s.bigs.limbs(ib), x);
                    return self.big_limbs(&p);
                }
                NatOp::Add if x == 0 => return Some(b),
                NatOp::Add if offset == 0 => {
                    let s = limbs_add_small(self.s.bigs.limbs(ib), x);
                    return self.big_limbs(&s);
                }
                NatOp::Add
                | NatOp::Sub
                | NatOp::Mul
                | NatOp::Pow
                | NatOp::Div
                | NatOp::Mod
                | NatOp::Gcd
                | NatOp::Beq
                | NatOp::Ble
                | NatOp::Or
                | NatOp::Xor
                | NatOp::Shl
                | NatOp::Shr => {}
            }
        }
        // Native 64-bit `(BigNatSlab, BigNatSlab)` ops (`Add`, `Sub`, `And`, `Or`, `Xor`, `Beq`, `Ble`,
        // and fused `(Shifted(Big, off) & Big)`).
        if let (Some((ia, off_a)), Some((ib, off_b))) = (self.big_slab_ref(a), self.big_slab_ref(b))
        {
            if off_a == 0 && off_b == 0 {
                let la = self.s.bigs.limbs(ia);
                let lb = self.s.bigs.limbs(ib);
                match op {
                    NatOp::Beq => return self.boolean(la == lb),
                    NatOp::Ble => {
                        return self.boolean(limbs_cmp(la, lb) != std::cmp::Ordering::Greater);
                    }
                    NatOp::Add => {
                        let s = limbs_add(la, lb);
                        return self.big_limbs(&s);
                    }
                    NatOp::Sub => {
                        let d = limbs_sub(la, lb);
                        return self.big_limbs(&d);
                    }
                    NatOp::And => {
                        let r = limbs_bitand(la, lb);
                        return self.big_limbs(&r);
                    }
                    NatOp::Or => {
                        let r = limbs_bitor(la, lb);
                        return self.big_limbs(&r);
                    }
                    NatOp::Xor => {
                        let r = limbs_bitxor(la, lb);
                        return self.big_limbs(&r);
                    }
                    NatOp::Mul => {
                        if limbs_bit_len(la).saturating_add(limbs_bit_len(lb)) > MAX_BITS {
                            return None;
                        }
                        if la.len().min(lb.len()) <= 64 {
                            let prod = limbs_mul(la, lb);
                            return self.big_limbs(&prod);
                        }
                        let xa = self.s.bigs.to_biguint(ia);
                        let xb = self.s.bigs.to_biguint(ib);
                        let prod = self.sparse_factors.mul_refs(&xa, &xb, ia, ib);
                        return self.bigint(prod);
                    }
                    NatOp::Pow | NatOp::Div | NatOp::Mod | NatOp::Gcd | NatOp::Shl | NatOp::Shr => {
                    }
                }
            } else if matches!(op, NatOp::And) && (off_a == 0 || off_b == 0) {
                let res = if off_a > 0 {
                    limbs_shifted_bitand(
                        self.s.bigs.limbs(ia),
                        u64::from(off_a),
                        self.s.bigs.limbs(ib),
                    )
                } else {
                    limbs_shifted_bitand(
                        self.s.bigs.limbs(ib),
                        u64::from(off_b),
                        self.s.bigs.limbs(ia),
                    )
                };
                return self.big_limbs(&res);
            }
        }
        // Fast `(Saved/Shifted, small)` shortcuts without copying shifted BigUints.
        if let (Some((x, offset)), Some(y)) = (self.big_ref(a), self.as_u64(b)) {
            let rem_bits = x.bits().saturating_sub(u64::from(offset));
            match op {
                NatOp::Shr => {
                    if y >= rem_bits {
                        return Some(NUM_TAG);
                    }
                    let shift = offset.checked_add(u32::try_from(y).ok()?)?;
                    if x.bits().saturating_sub(u64::from(shift)) <= 64 {
                        return self.num(nat_fast::big_shr_to_u64(x, u64::from(shift)));
                    }
                    let base = if let Cell::Shifted(k, _) = self.s.cells[a as usize] {
                        k
                    } else {
                        a
                    };
                    return self.alloc(Cell::Shifted(base, shift));
                }
                NatOp::And => {
                    return self.num(nat_fast::big_shr_to_u64(x, u64::from(offset)) & y);
                }
                NatOp::Mod if y == 0 => return Some(a),
                NatOp::Mod if y.is_power_of_two() => {
                    return self.num(nat_fast::big_shr_to_u64(x, u64::from(offset)) & (y - 1));
                }
                NatOp::Mod if offset == 0 => return self.num(nat_fast::big_rem_u64(x, y)),
                NatOp::Div if y == 0 => return Some(NUM_TAG),
                NatOp::Div if y.is_power_of_two() => {
                    let amt = self.num(u64::from(y.trailing_zeros()))?;
                    return self.eval_nat_op_big(NatOp::Shr, a, amt);
                }
                NatOp::Div if offset == 0 => {
                    let nv = nat_fast::div_big_u64_ref(x, y);
                    return self.nat_val_to_t(nv);
                }
                NatOp::Mul if y == 0 => return Some(NUM_TAG),
                NatOp::Mul if y == 1 => return Some(a),
                NatOp::Mul if offset == 0 => {
                    let prod = nat_fast::mul_big_small_ref(x, y);
                    return self.bigint(prod);
                }
                NatOp::Add if y == 0 => return Some(a),
                NatOp::Add if offset == 0 => {
                    let sum = nat_fast::add_big_small_ref(x, y);
                    return self.bigint(sum);
                }
                NatOp::Sub if y == 0 => return Some(a),
                NatOp::Sub if offset == 0 => {
                    let diff = nat_fast::sub_big_small_ref(x, y);
                    return self.nat_val_to_t(diff);
                }
                NatOp::Beq | NatOp::Ble if rem_bits > 64 => return self.boolean(false),
                NatOp::Add
                | NatOp::Sub
                | NatOp::Mul
                | NatOp::Pow
                | NatOp::Div
                | NatOp::Mod
                | NatOp::Gcd
                | NatOp::Beq
                | NatOp::Ble
                | NatOp::Or
                | NatOp::Xor
                | NatOp::Shl => {}
            }
        }
        // Fast `(small, Big/Shifted)` shortcuts.
        if let (Some(x), Some((y, offset))) = (self.as_u64(a), self.big_ref(b)) {
            let rem_bits = y.bits().saturating_sub(u64::from(offset));
            match op {
                NatOp::Beq if rem_bits > 64 => return self.boolean(false),
                NatOp::Ble if rem_bits > 64 => return self.boolean(true),
                NatOp::Mod if rem_bits > 64 => return Some(a),
                NatOp::Div | NatOp::Sub | NatOp::Shr if rem_bits > 64 => return Some(NUM_TAG),
                NatOp::And => {
                    return self.num(nat_fast::big_shr_to_u64(y, u64::from(offset)) & x);
                }
                NatOp::Mul if x == 0 => return Some(NUM_TAG),
                NatOp::Mul if x == 1 => return Some(b),
                NatOp::Mul if offset == 0 => {
                    let prod = nat_fast::mul_big_small_ref(y, x);
                    return self.bigint(prod);
                }
                NatOp::Add if x == 0 => return Some(b),
                NatOp::Add if offset == 0 => {
                    let sum = nat_fast::add_big_small_ref(y, x);
                    return self.bigint(sum);
                }
                NatOp::Add
                | NatOp::Sub
                | NatOp::Mul
                | NatOp::Pow
                | NatOp::Div
                | NatOp::Mod
                | NatOp::Gcd
                | NatOp::Beq
                | NatOp::Ble
                | NatOp::Or
                | NatOp::Xor
                | NatOp::Shl
                | NatOp::Shr => {}
            }
        }

        // Fast `(Shifted, Big)` masked right shift without copying unmasked upper limbs.
        if matches!(op, NatOp::And) {
            if let (Some((x, off_x)), Some((y, 0))) = (self.big_ref(a), self.big_ref(b)) {
                if off_x > 0 {
                    if let Some(res) = nat_fast::masked_shr(x, u64::from(off_x), y) {
                        return self.bigint(res);
                    }
                    let res = nat_fast::shifted_land_big(x, u64::from(off_x), y);
                    return self.bigint(res);
                }
            }
            if let (Some((x, 0)), Some((y, off_y))) = (self.big_ref(a), self.big_ref(b)) {
                if off_y > 0 {
                    if let Some(res) = nat_fast::masked_shr(y, u64::from(off_y), x) {
                        return self.bigint(res);
                    }
                    let res = nat_fast::shifted_land_big(y, u64::from(off_y), x);
                    return self.bigint(res);
                }
            }
        }

        // General `BigUint` fallback borrowing operands via `Cow::Borrowed` (zero BigUint clones!).
        let left = self.operand(a)?;
        let right = self.operand(b)?;
        let (x, y) = (left.as_ref(), right.as_ref());
        match op {
            NatOp::Beq => self.boolean(x == y),
            NatOp::Ble => self.boolean(x <= y),
            NatOp::Add => self.bigint(nat_fast::add_big_ref(x, y)),
            NatOp::Sub => self.nat_val_to_t(nat_fast::sub_big_ref(x, y)),
            NatOp::Mul => {
                if x.bits().saturating_add(y.bits()) > MAX_BITS {
                    return None;
                }
                self.bigint(nat_fast::mul_big_ref(x, y))
            }
            NatOp::Div => self.nat_val_to_t(nat_fast::div_big_ref(x, y)),
            NatOp::Mod => self.nat_val_to_t(nat_fast::rem_big_ref(x, y)),
            NatOp::Gcd => self.nat_val_to_t(nat_fast::gcd_big_ref(x, y)),
            NatOp::And => self.bigint(x & y),
            NatOp::Or => self.bigint(x | y),
            NatOp::Xor => self.bigint(x ^ y),
            NatOp::Shr => {
                if let Some(s) = y.to_u64() {
                    if s >= x.bits() {
                        Some(NUM_TAG)
                    } else {
                        self.bigint(x >> (s as usize))
                    }
                } else {
                    Some(NUM_TAG)
                }
            }
            NatOp::Shl => {
                let xb = x.bits();
                if xb == 0 {
                    return Some(NUM_TAG);
                }
                let count = y.to_u64()?;
                let bits = shift_count(xb, count)?;
                self.bigint(nat_fast::shift_left_big_u32_checked(x, bits)?)
            }
            NatOp::Pow => {
                let xb = x.bits();
                if xb == 0 {
                    return self.num(u64::from(y.is_zero()));
                }
                if xb == 1 {
                    return Some(NUM_TAG | 1);
                }
                let k = y.to_u32()?;
                let exp = power_count(xb, k)?;
                self.bigint(nat_fast::pow_big_u32_ref(x, exp)?)
            }
        }
    }

    #[inline(always)]
    pub(super) fn lookup_binary(&mut self, bin_fn: E) -> Option<NatOp> {
        let slot = (bin_fn.wrapping_mul(0x9e37_79b1) >> 22) as usize;
        let (k, min_l, tag) = self.s.prims.binary_ops[slot];
        if k == bin_fn && tag != 0 && self.limit >= min_l {
            return decode_binop_tag(tag)?;
        }
        self.resolve_binary(bin_fn, slot)
    }

    #[inline]
    pub(super) fn lookup_binary_with_limit(&mut self, bin_fn: E) -> Option<(NatOp, u32)> {
        let slot = (bin_fn.wrapping_mul(0x9e37_79b1) >> 22) as usize;
        let (k, min_l, tag) = self.s.prims.binary_ops[slot];
        if k == bin_fn && tag != 0 && self.limit >= min_l {
            return decode_binop_tag(tag)?.map(|op| (op, min_l));
        }
        let op = self.resolve_binary(bin_fn, slot)?;
        let (k2, min_l2, _) = self.s.prims.binary_ops[slot];
        if k2 == bin_fn {
            Some((op, min_l2))
        } else {
            Some((op, self.limit))
        }
    }

    #[inline]
    pub(super) fn bin_fn_candidate_ok(&self, bin_fn: E) -> bool {
        let mut cur = bin_fn;
        for _ in 0..16 {
            let node = self.p.expr(cur);
            match node.tag() {
                TAG_APP => cur = node.a(),
                TAG_CONST => {
                    let name = node.a();
                    if cur == bin_fn && self.prim.nat_op(name).is_some() {
                        return false;
                    }
                    let Some(&ix) = self.p.by_name.get(name as usize) else {
                        return false;
                    };
                    return ix < self.limit
                        && matches!(
                            self.p.decls[ix as usize].kind,
                            DeclKind::Def { .. } | DeclKind::Rec(_)
                        );
                }
                _ => return false,
            }
        }
        false
    }

    #[cold]
    pub(super) fn resolve_binary(&mut self, bin_fn: E, slot: usize) -> Option<NatOp> {
        if !self.bin_fn_candidate_ok(bin_fn) {
            if self.s.prims.binary_ops[slot].2 <= 1 {
                self.s.prims.binary_ops[slot] = (bin_fn, 0, 1);
            }
            return None;
        }
        let mut probe_scratch = self
            .s
            .probe_scratch
            .take()
            .unwrap_or_else(|| Box::new(ComputeScratch::new_symbolic()));
        let (found, min_l) = {
            let mut test = Machine::new_symbolic_probe(
                self.p,
                self.prim,
                self.naturals,
                self.limit,
                &mut probe_scratch,
                128,
                SymMode::BinOp,
            );
            // Reserve two opaque distinct cells `1` and `2`, push `[2, 1]` onto args
            // (so first arg popped is `1`, second arg popped is `2`).
            test.s.cells.push(Cell::Empty); // 1
            test.s.cells.push(Cell::Empty); // 2
            test.s.args.push(2);
            test.s.args.push(1);
            test.drive::<true>(Control::Code(bin_fn, 0));
            (test.found_binop, test.max_decl_seen.saturating_add(1))
        };
        self.s.probe_scratch = Some(probe_scratch);
        let tag = encode_binop_tag(found);
        if found.is_some() || self.s.prims.binary_ops[slot].2 <= 1 {
            self.s.prims.binary_ops[slot] = (bin_fn, min_l, tag);
        }
        found
    }
}
