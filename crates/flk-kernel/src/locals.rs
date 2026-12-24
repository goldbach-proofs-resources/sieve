//! Deterministic reusable local-variable slot tracking for `kernel_v2`.
//!
//! Each `Val` and `Binding` carries a compact `u32` summary (`top`) of the free
//! local identifiers appearing anywhere inside it (including types and captured
//! environments). `0` represents the empty set (strictly closed term).
//!
//! - Slots `0..31` are tracked as exact bits in bits `0..31` (bit 31 = `0`).
//! - Once all 31 slots are occupied, `top >= ABS` encodes a monotonic high-water
//!   mark covering all slots `0..=(top - ABS + 31)`.
//! - Unconditionally unique tokens (`id | ABS`, used by inductive validation and
//!   capture-avoiding alpha-renaming) hash into bits `0..16`, which is strictly
//!   conservative (never causes a false `absent` result).

use super::ABS;

#[inline(always)]
pub(crate) fn merge(a: u32, b: u32) -> u32 {
    let both = a | b;
    if both >= ABS {
        a.max(b)
    } else {
        both
    }
}

#[inline(always)]
pub(crate) fn mark(id: u32) -> u32 {
    if (id & ABS) != 0 {
        return 1u32 << (id & 15);
    }
    if id < 31 {
        1u32 << id
    } else {
        ABS + (id - 31)
    }
}

#[inline(always)]
pub(crate) fn absent(mask: u32, id: u32) -> bool {
    if mask >= ABS {
        return id < ABS && id > (mask - ABS) + 31;
    }
    (mark(id) & mask) == 0
}

/// Select a deterministic unoccupied local slot, Fibonacci-hashed by `domain` to
/// scatter consecutive domain `Val` IDs across slots `0..31` and avoid primary-clustering
/// collisions across unrelated binder domains in deep telescopes.
#[inline(always)]
pub(crate) fn fresh(used: u32, domain: u32) -> u32 {
    if used >= ABS - 1 {
        used - (ABS - 1) + 31
    } else {
        let off = domain.wrapping_mul(0x9e37_79b1) >> 27;
        (off + (used | ABS).rotate_right(off).trailing_ones()) & 31
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_weakening_is_fresh_and_deterministic() {
        for hint in 0..32u32 {
            let mut set = 0u32;
            for i in 0..512u32 {
                let x = fresh(set, hint);
                assert!(absent(set, x));
                if i >= 31 {
                    assert_eq!(i, x);
                }
                set = merge(set, mark(x));
                assert!(!absent(set, x));
            }
            for k in 0..512u32 {
                assert!(!absent(set, k));
            }
        }
    }

    #[test]
    fn merging_never_drops_token() {
        let ids = [0, 1, 15, 16, 30, 31, 32, 100, ABS | 1, ABS | 31, ABS | 9999];
        for x in ids {
            for y in ids {
                let combined = merge(mark(x), mark(y));
                assert!(!absent(combined, x));
                assert!(!absent(combined, y));
                for hint in 0..32 {
                    assert!(absent(combined, fresh(combined, hint)));
                }
            }
        }
    }

    #[test]
    fn fibonacci_scatter_avoids_consecutive_domain_clustering_and_preserves_freshness() {
        // Consecutive domain IDs must scatter non-sequentially across slots `0..31`
        // rather than colliding linearly at `(d & 31) + 1` in deep telescopes.
        let mut first_slots = Vec::new();
        for dom in 1..=16u32 {
            first_slots.push(fresh(0, dom));
        }
        let mut unique = first_slots.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(
            unique.len(),
            16,
            "16 consecutive domains must scatter without colliding"
        );
        assert!(
            first_slots.windows(2).any(|w| w[1] != ((w[0] + 1) & 31)),
            "scatter must not degenerate to sequential domain & 31"
        );

        // Nested same-domain shadowing across 40 binders must always allocate fresh slots.
        let mut used = 0u32;
        let mut allocated = Vec::new();
        for _ in 0..40 {
            let x = fresh(used, 42);
            assert!(absent(used, x));
            assert!(!allocated.contains(&x));
            allocated.push(x);
            used = merge(used, mark(x));
            assert!(!absent(used, x));
        }
    }
}
