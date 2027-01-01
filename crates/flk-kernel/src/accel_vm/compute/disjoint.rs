use num_traits::ToPrimitive;

use super::state::*;

impl<'a> Machine<'a> {
    pub(super) fn extract_scalar(&self, t: T) -> Option<Scalar> {
        let t = self.deref(t);
        if let Some(k) = self.as_u64(t) {
            return Some(Scalar::Small(k));
        }
        let kind = t & KIND;
        if kind == DATA0_TAG {
            let n = t & ID_MASK;
            if n == 0 {
                return None;
            }
            if n == self.prim.yes && self.has_canonical_bool() {
                return Some(Scalar::Bool(true));
            }
            if n == self.prim.no && self.has_canonical_bool() {
                return Some(Scalar::Bool(false));
            }
            return None;
        }
        let b = self.operand(t)?.into_owned();
        if let Some(k) = b.to_u64() {
            Some(Scalar::Small(k))
        } else {
            Some(Scalar::Big(b))
        }
    }

    /// Structural disjointness probe inside one shared GC'd machine.
    ///
    /// Returns `DisjointStatus::Disjoint` ONLY when both terms reduce to provably unequal
    /// concrete `Nat`s, `Bool`s, or distinct constructors of a syntactically non-`Prop`
    /// inductive (`returns_type(fam.ty) == true`). Never claims disjointness on `0`/erased
    /// proofs, `Prop` inductives, `Quot.mk`, or lambdas.
    pub(super) fn disjoint(&mut self, ta: T, tb: T, max_pairs: usize) -> DisjointStatus {
        self.s.extra_roots.clear();
        self.s.extra_roots.push(ta);
        self.s.extra_roots.push(tb);
        let mut saw_unknown = false;
        let mut pairs = 0usize;

        while self.s.extra_roots.len() >= 2 {
            if pairs >= max_pairs {
                return DisjointStatus::Unknown;
            }
            pairs += 1;
            let y = self.s.extra_roots.pop().unwrap();
            let x = self.s.extra_roots.pop().unwrap();
            let x = self.deref(x);
            let y = self.deref(y);
            if x == y {
                continue;
            }

            // Keep `y` GC-rooted across `drive(x)`.
            self.s.extra_roots.push(y);
            self.base = self.s.args.len();
            self.update = 0;
            let Some(vx) = self.drive::<false>(Control::Atom(x)) else {
                self.s.extra_roots.clear();
                return DisjointStatus::Unknown;
            };
            let y = self.s.extra_roots.pop().unwrap();

            // Keep `vx` GC-rooted across `drive(y)`.
            self.s.extra_roots.push(vx);
            self.base = self.s.args.len();
            self.update = 0;
            let Some(vy) = self.drive::<false>(Control::Atom(y)) else {
                self.s.extra_roots.clear();
                return DisjointStatus::Unknown;
            };
            let vx = self.s.extra_roots.pop().unwrap();

            let mut vx = self.deref(vx);
            let mut vy = self.deref(vy);
            if vx == vy {
                continue;
            }
            if vx == 0 || vy == 0 {
                saw_unknown = true;
                continue;
            }

            if (vx & KIND) == 0 && matches!(self.s.cells[vx as usize], Cell::ListSnoc(..)) {
                self.s.extra_roots.push(vy);
                self.base = self.s.args.len();
                self.update = 0;
                let Some(flat_x) = self.drive_flatten_list_snoc(vx) else {
                    self.s.extra_roots.clear();
                    return DisjointStatus::Unknown;
                };
                let popped_y = self.s.extra_roots.pop().unwrap();
                vy = self.deref(popped_y);
                vx = self.deref(flat_x);
                if vx == vy {
                    continue;
                }
            }
            if (vy & KIND) == 0 && matches!(self.s.cells[vy as usize], Cell::ListSnoc(..)) {
                self.s.extra_roots.push(vx);
                self.base = self.s.args.len();
                self.update = 0;
                let Some(flat_y) = self.drive_flatten_list_snoc(vy) else {
                    self.s.extra_roots.clear();
                    return DisjointStatus::Unknown;
                };
                let popped_x = self.s.extra_roots.pop().unwrap();
                vx = self.deref(popped_x);
                vy = self.deref(flat_y);
                if vx == vy {
                    continue;
                }
            }

            // 1. Concrete / symbolic `Nat` comparison.
            if let Some(eq) = self.nat_eq_opt(vx, vy) {
                if !eq {
                    self.s.extra_roots.clear();
                    return DisjointStatus::Disjoint;
                }
                continue;
            }

            // 2. Concrete `Bool` comparison (only when `Bool : Type 0` is canonical).
            if self.has_canonical_bool() {
                let bt = DATA0_TAG | self.prim.yes;
                let bf = DATA0_TAG | self.prim.no;
                if (vx == bt || vx == bf) && (vy == bt || vy == bf) {
                    if vx != vy {
                        self.s.extra_roots.clear();
                        return DisjointStatus::Disjoint;
                    }
                    continue;
                }
            }

            // 2b. Concrete `ByteArray` literal comparison (`v320`).
            if self.p.v320 && self.byte_array_valid && (vx & KIND) == 0 && (vy & KIND) == 0 {
                if let (Cell::Bytes(i), Cell::Bytes(j)) =
                    (self.s.cells[vx as usize], self.s.cells[vy as usize])
                {
                    if let (Some(bi), Some(bj)) = (self.p_bytes_opt(i), self.p_bytes_opt(j)) {
                        if bi != bj {
                            self.s.extra_roots.clear();
                            return DisjointStatus::Disjoint;
                        }
                        continue;
                    }
                }
            }

            // 3. Constructor comparison on syntactically non-`Prop` inductives (`returns_type`).
            if let (Some((n1, f1)), Some((n2, f2))) = (self.ctor_head(vx), self.ctor_head(vy)) {
                if let (Some(c1), Some(c2)) = (self.p.ctor(n1), self.p.ctor(n2)) {
                    if c1.induct == c2.induct
                        && self
                            .p
                            .get(c1.induct)
                            .is_some_and(|fam| self.p.returns_type(fam.ty))
                    {
                        if n1 != n2 {
                            self.s.extra_roots.clear();
                            return DisjointStatus::Disjoint;
                        }
                        match (f1, f2) {
                            (RecFields::Empty, RecFields::Empty) => continue,
                            (RecFields::One(a0), RecFields::One(b0)) => {
                                if a0 != b0 {
                                    self.s.extra_roots.push(a0);
                                    self.s.extra_roots.push(b0);
                                }
                                continue;
                            }
                            (RecFields::Two(a0, a1), RecFields::Two(b0, b1)) => {
                                // Push field 1 first so field 0 (`head`) stays on top and is checked first.
                                if a1 != b1 {
                                    self.s.extra_roots.push(a1);
                                    self.s.extra_roots.push(b1);
                                }
                                if a0 != b0 {
                                    self.s.extra_roots.push(a0);
                                    self.s.extra_roots.push(b0);
                                }
                                continue;
                            }
                            (RecFields::Packed(f1), RecFields::Packed(f2)) if f1.len == f2.len => {
                                // `Fields` are stored in reversed stack order (`f[len-1]` is field 0).
                                // Pushing `i = 0..len` leaves field 0 on top of `extra_roots` so it is
                                // checked first (e.g., `List.cons.head` before `List.cons.tail`).
                                let len = f1.len as usize;
                                let s1 = f1.start as usize;
                                let s2 = f2.start as usize;
                                for i in 0..len {
                                    let a_i = self.s.packed[s1 + i];
                                    let b_i = self.s.packed[s2 + i];
                                    if a_i != b_i {
                                        self.s.extra_roots.push(a_i);
                                        self.s.extra_roots.push(b_i);
                                    }
                                }
                                continue;
                            }
                            _ => {}
                        }
                    }
                }
            }

            saw_unknown = true;
        }

        self.s.extra_roots.clear();
        if saw_unknown {
            DisjointStatus::Unknown
        } else {
            DisjointStatus::Equal
        }
    }
}
