use num_traits::{ToPrimitive, Zero};

use super::bignat_slab::{
    collect_disjoint_sparse_bits_min_gap, limbs_add_small, limbs_bit_len, limbs_cmp,
    limbs_div_small, limbs_mul_into_opt, limbs_mul_small, limbs_rem_small, limbs_shl,
    limbs_shr_to_u64, limbs_slice_bits_into, limbs_sub_small, SlabNat,
};
use super::state::*;
use crate::nat::{power_count, shift_count, NatOp, MAX_BITS};
use crate::nat_fast;
use crate::source::{DeclKind, E, TAG_APP, TAG_CONST};
use crate::types::QuotKind;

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
                            .decl_lists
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
                (Cell::Bytes(i), Cell::Bytes(j)) => self
                    .p_bytes_opt(i)
                    .is_some_and(|ba| self.p_bytes_opt(j) == Some(ba)),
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
            }
            if let (Some(Cell::MaskedShift(base, off, _w)), Some(y)) = (ca, self.as_u64(b)) {
                if let Some((ib, ex)) = self.big_slab_ref(base) {
                    let total = u64::from(off.checked_add(ex)?);
                    return self.num(limbs_shr_to_u64(self.s.bigs.limbs(ib), total) & y);
                }
            }
            if let (Some(x), Some(Cell::MaskedShift(base, off, _w))) = (self.as_u64(a), cb) {
                if let Some((ib, ex)) = self.big_slab_ref(base) {
                    let total = u64::from(off.checked_add(ex)?);
                    return self.num(limbs_shr_to_u64(self.s.bigs.limbs(ib), total) & x);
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
        // Native 64-bit `(Big/Shifted/MaskedShift, Big/Shifted/MaskedShift)` ops directly in
        // `BigNatSlab` with reusable limb scratch buffers (zero `BigUint` round-trip).
        if let (Some((ia, off_a, max_a)), Some((ib, off_b, max_b))) =
            (self.big_slab_slice_ref(a), self.big_slab_slice_ref(b))
        {
            if off_a == 0 && off_b == 0 && max_a.is_none() && max_b.is_none() {
                match op {
                    NatOp::Beq => {
                        return self.boolean(self.s.bigs.limbs(ia) == self.s.bigs.limbs(ib));
                    }
                    NatOp::Ble => {
                        return self.boolean(
                            limbs_cmp(self.s.bigs.limbs(ia), self.s.bigs.limbs(ib))
                                != std::cmp::Ordering::Greater,
                        );
                    }
                    NatOp::Add => {
                        let (sn, bytes) = self.s.bigs.push_add_ids(ia, ib)?;
                        self.big_bytes += bytes;
                        return self.slab_nat_to_t(sn);
                    }
                    NatOp::Sub => {
                        let (sn, bytes) = self.s.bigs.push_sub_ids(ia, ib)?;
                        self.big_bytes += bytes;
                        return self.slab_nat_to_t(sn);
                    }
                    NatOp::And => {
                        let (sn, bytes) = self.s.bigs.push_bitand_ids(ia, ib)?;
                        self.big_bytes += bytes;
                        return self.slab_nat_to_t(sn);
                    }
                    NatOp::Or => {
                        let (sn, bytes) = self.s.bigs.push_bitor_ids(ia, ib)?;
                        self.big_bytes += bytes;
                        return self.slab_nat_to_t(sn);
                    }
                    NatOp::Xor => {
                        let (sn, bytes) = self.s.bigs.push_bitxor_ids(ia, ib)?;
                        self.big_bytes += bytes;
                        return self.slab_nat_to_t(sn);
                    }
                    NatOp::Mul => {
                        let la = self.s.bigs.limbs(ia);
                        let lb = self.s.bigs.limbs(ib);
                        if limbs_bit_len(la).saturating_add(limbs_bit_len(lb)) > MAX_BITS {
                            return None;
                        }
                        if la.len().min(lb.len()) <= 64 {
                            let (short_id, long_id) = if la.len() <= lb.len() {
                                (ia, ib)
                            } else {
                                (ib, ia)
                            };
                            let short_len = self.s.bigs.limbs(short_id).len();
                            let short_bits = self.s.bigs.bit_len(short_id) as usize;
                            let long_len = self.s.bigs.limbs(long_id).len();
                            if long_len > short_len && short_bits >= 65 {
                                if let Some(cache_idx) =
                                    self.find_or_scan_sparse_slab(long_id, short_bits)
                                {
                                    let positions = std::mem::take(
                                        &mut self.s.slab_sparse_cache[cache_idx].positions,
                                    );
                                    let pushed = self.s.bigs.push_mul_disjoint_sparse_id(
                                        short_id, long_len, &positions,
                                    );
                                    self.s.slab_sparse_cache[cache_idx].positions = positions;
                                    let (sn, bytes) = pushed?;
                                    self.big_bytes += bytes;
                                    return self.slab_nat_to_t(sn);
                                }
                            }
                            let mut buf = std::mem::take(&mut self.s.limb_scratch);
                            limbs_mul_into_opt::<false>(
                                self.s.bigs.limbs(ia),
                                self.s.bigs.limbs(ib),
                                &mut buf,
                            );
                            let res = self.big_limbs(&buf);
                            self.s.limb_scratch = buf;
                            return res;
                        }
                        let xa = self.s.bigs.to_biguint(ia);
                        let xb = self.s.bigs.to_biguint(ib);
                        let prod = self.sparse_factors.mul_refs(&xa, &xb, ia, ib);
                        return self.bigint(prod);
                    }
                    NatOp::Pow | NatOp::Div | NatOp::Mod | NatOp::Gcd | NatOp::Shl | NatOp::Shr => {
                    }
                }
            } else if matches!(op, NatOp::Beq | NatOp::Ble) {
                // High-word-first zero-allocation slice comparison for `(Big|Shifted|MaskedShift)`
                // pairs without materializing either operand into a temporary `Vec` or `BigUint`.
                let la = self.s.bigs.limbs(ia);
                let lb = self.s.bigs.limbs(ib);
                let bits_a = limbs_bit_len(la);
                let bits_b = limbs_bit_len(lb);
                if max_a
                    .is_some_and(|w| w != 0 && u64::from(off_a) < bits_a && u64::from(w) > MAX_BITS)
                    || max_b.is_some_and(|w| {
                        w != 0 && u64::from(off_b) < bits_b && u64::from(w) > MAX_BITS
                    })
                {
                    return None;
                }
                let avail_a = bits_a.saturating_sub(u64::from(off_a));
                let avail_b = bits_b.saturating_sub(u64::from(off_b));
                let eff_a = match max_a {
                    Some(w) => avail_a.min(u64::from(w)),
                    None => avail_a,
                };
                let eff_b = match max_b {
                    Some(w) => avail_b.min(u64::from(w)),
                    None => avail_b,
                };
                let words_a = (eff_a as usize).div_ceil(64);
                let words_b = (eff_b as usize).div_ceil(64);
                let n_words = words_a.max(words_b);
                let mut ord = std::cmp::Ordering::Equal;
                for w_idx in (0..n_words).rev() {
                    let bit_pos = (w_idx as u64) * 64;
                    let wa = if bit_pos >= eff_a {
                        0
                    } else {
                        let rem = eff_a - bit_pos;
                        let raw = u64::from(off_a)
                            .checked_add(bit_pos)
                            .map_or(0, |sh| limbs_shr_to_u64(la, sh));
                        if rem >= 64 {
                            raw
                        } else {
                            raw & ((1u64 << rem) - 1)
                        }
                    };
                    let wb = if bit_pos >= eff_b {
                        0
                    } else {
                        let rem = eff_b - bit_pos;
                        let raw = u64::from(off_b)
                            .checked_add(bit_pos)
                            .map_or(0, |sh| limbs_shr_to_u64(lb, sh));
                        if rem >= 64 {
                            raw
                        } else {
                            raw & ((1u64 << rem) - 1)
                        }
                    };
                    if wa != wb {
                        ord = wa.cmp(&wb);
                        break;
                    }
                }
                return self.boolean(if matches!(op, NatOp::Beq) {
                    ord == std::cmp::Ordering::Equal
                } else {
                    ord != std::cmp::Ordering::Greater
                });
            } else if matches!(op, NatOp::And)
                && ((off_b == 0 && max_b.is_none()) || (off_a == 0 && max_a.is_none()))
            {
                let (sn, bytes) = if off_b == 0 && max_b.is_none() {
                    self.s
                        .bigs
                        .push_shifted_masked_bitand_ids(ia, u64::from(off_a), max_a, ib)?
                } else {
                    self.s
                        .bigs
                        .push_shifted_masked_bitand_ids(ib, u64::from(off_b), max_b, ia)?
                };
                self.big_bytes += bytes;
                return self.slab_nat_to_t(sn);
            } else if matches!(op, NatOp::Mul) {
                // Direct slab multiply when one operand is a plain `Big` and the other is a
                // bounded `MaskedShift` (`<= 4096` bits = `<= 64` limbs): avoids `BigUint`
                // materialization and skips zero limbs in sparse multiplicands.
                let slice_mul = if off_a == 0 && max_a.is_none() {
                    max_b.filter(|&w| w <= 4096).map(|w| (ia, ib, off_b, w))
                } else if off_b == 0 && max_b.is_none() {
                    max_a.filter(|&w| w <= 4096).map(|w| (ib, ia, off_a, w))
                } else {
                    None
                };
                if let Some((full_i, slice_i, slice_off, slice_w)) = slice_mul {
                    let full_bits = self.s.bigs.bit_len(full_i);
                    if full_bits.saturating_add(u64::from(slice_w)) > MAX_BITS {
                        return None;
                    }
                    let mut buf2 = std::mem::take(&mut self.s.limb_scratch2);
                    let ok = limbs_slice_bits_into(
                        self.s.bigs.limbs(slice_i),
                        u64::from(slice_off),
                        slice_w,
                        &mut buf2,
                    );
                    if ok.is_none() {
                        self.s.limb_scratch2 = buf2;
                        return None;
                    }
                    let short_bits = limbs_bit_len(&buf2) as usize;
                    let full_len = self.s.bigs.limbs(full_i).len();
                    if full_len > buf2.len() && buf2.len() >= 2 && short_bits >= 65 {
                        if let Some(cache_idx) = self.find_or_scan_sparse_slab(full_i, short_bits) {
                            let positions =
                                std::mem::take(&mut self.s.slab_sparse_cache[cache_idx].positions);
                            let pushed = self
                                .s
                                .bigs
                                .push_mul_disjoint_sparse_slice(&buf2, full_len, &positions);
                            self.s.slab_sparse_cache[cache_idx].positions = positions;
                            self.s.limb_scratch2 = buf2;
                            let (sn, bytes) = pushed?;
                            self.big_bytes += bytes;
                            return self.slab_nat_to_t(sn);
                        }
                    }
                    let mut buf = std::mem::take(&mut self.s.limb_scratch);
                    limbs_mul_into_opt::<false>(self.s.bigs.limbs(full_i), &buf2, &mut buf);
                    let res = self.big_limbs(&buf);
                    self.s.limb_scratch = buf;
                    self.s.limb_scratch2 = buf2;
                    return res;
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
    fn slab_nat_to_t(&mut self, sn: SlabNat) -> Option<T> {
        match sn {
            SlabNat::Small(k) => self.num(k),
            SlabNat::Slab(idx) => self.alloc(Cell::Big(idx)),
        }
    }

    /// Look up or scan `long_id` in the 4-slot GC-cleared positive-only `slab_sparse_cache`,
    /// returning its cache index iff all adjacent set bits in `long_id` are spaced by `>= short_bits`.
    /// Dense operands (`min_gap == 0`, which fail on chunk 0 in ~3 ns) are never inserted so they
    /// never evict hot sparse constants such as GF(3) column-indicator masks (`CI`).
    #[inline]
    fn find_or_scan_sparse_slab(&mut self, long_id: u32, short_bits: usize) -> Option<usize> {
        for (idx, e) in self.s.slab_sparse_cache.iter().enumerate() {
            if e.slab_id == long_id {
                return (e.min_gap >= short_bits && !e.positions.is_empty()).then_some(idx);
            }
        }
        let mut positions = Vec::new();
        let min_gap =
            collect_disjoint_sparse_bits_min_gap(self.s.bigs.limbs(long_id), 65, &mut positions);
        if min_gap == 0 || positions.is_empty() {
            return None;
        }
        let idx = if self.s.slab_sparse_cache.len() < 4 {
            let i = self.s.slab_sparse_cache.len();
            self.s.slab_sparse_cache.push(SlabSparseEntry {
                slab_id: long_id,
                min_gap,
                positions,
            });
            i
        } else {
            self.s.slab_sparse_cache.rotate_left(1);
            let last = self.s.slab_sparse_cache.len() - 1;
            self.s.slab_sparse_cache[last] = SlabSparseEntry {
                slab_id: long_id,
                min_gap,
                positions,
            };
            last
        };
        let e = &self.s.slab_sparse_cache[idx];
        (e.min_gap >= short_bits).then_some(idx)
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
