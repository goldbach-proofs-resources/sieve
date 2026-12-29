//! Fast Nat arithmetic: inline u64 register fast-path + BigUint overflow fallback.
//! OWNER: Role 2 (`nbe-defeq`).
//!
//! Semantics strictly match the Lean 4 kernel (`src/kernel/type_checker.cpp` `reduce_nat`
//! and `Init/Prelude.lean` / `Init/Data/Nat/`):
//! - Truncating subtraction: `a - b = 0` when `a <= b`; `pred 0 = 0`
//! - Total division by zero: `a / 0 = 0`
//! - Total modulo by zero: `a % 0 = a` (preserving `b * (a / b) + a % b = a`)
//! - Total exponentiation at zero: `0 ^ 0 = 1`, `0 ^ n = 0` (`n >= 1`), `1 ^ n = 1`
//! - Canonical representation invariant: `NatVal::Big(b)` ALWAYS satisfies `b > u64::MAX`.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::fmt;
use std::hash::{Hash, Hasher};

use num_bigint::BigUint;
use num_traits::{One, ToPrimitive, Zero};

/// Lookup table of `10^k` for `k in 0..=19` (all fit in `u64`).
const POW10_U64: [u64; 20] = [
    1,
    10,
    100,
    1_000,
    10_000,
    100_000,
    1_000_000,
    10_000_000,
    100_000_000,
    1_000_000_000,
    10_000_000_000,
    100_000_000_000,
    1_000_000_000_000,
    10_000_000_000_000,
    100_000_000_000_000,
    1_000_000_000_000_000,
    10_000_000_000_000_000,
    100_000_000_000_000_000,
    1_000_000_000_000_000_000,
    10_000_000_000_000_000_000,
];

/// Validate and parse 8 ASCII decimal digits simultaneously via SWAR (zero `unsafe`).
#[inline(always)]
fn parse_8_digits_swar(chunk: [u8; 8]) -> Option<u64> {
    const HIGH_BITS: u64 = 0x8080_8080_8080_8080;
    let raw = u64::from_le_bytes(chunk);
    // All 8 bytes lie in 0x30..=0x39 iff:
    // - none has bit 7 set (`raw & HIGH_BITS == 0`),
    // - none exceeds 0x39 (`(raw + 0x46..) & HIGH_BITS == 0`, no cross-lane carry when < 0x80),
    // - none is below 0x30 (`((raw | HIGH_BITS) - 0x30..) & HIGH_BITS == HIGH_BITS`, no borrow).
    let invalid = (raw
        | raw.wrapping_add(0x4646_4646_4646_4646)
        | !(raw | HIGH_BITS).wrapping_sub(0x3030_3030_3030_3030))
        & HIGH_BITS;
    if invalid != 0 {
        return None;
    }
    let val = raw - 0x3030_3030_3030_3030;
    let val = (val * 10 + (val >> 8)) & 0x00FF_00FF_00FF_00FF;
    let val = (val * 100 + (val >> 16)) & 0x0000_FFFF_0000_FFFF;
    Some(((val as u32) as u64) * 10_000 + (val >> 32))
}

/// Validate and parse 4 ASCII decimal digits simultaneously via SWAR (zero `unsafe`).
#[inline(always)]
fn parse_4_digits_swar(chunk: [u8; 4]) -> Option<u64> {
    const HIGH_BITS: u32 = 0x8080_8080;
    let raw = u32::from_le_bytes(chunk);
    let invalid =
        (raw | raw.wrapping_add(0x4646_4646) | !(raw | HIGH_BITS).wrapping_sub(0x3030_3030))
            & HIGH_BITS;
    if invalid != 0 {
        return None;
    }
    let val = raw - 0x3030_3030;
    let val = (val * 10 + (val >> 8)) & 0x00FF_00FF;
    Some(((val as u16) as u64) * 100 + (val >> 16) as u64)
}

/// Branchless parser for an exact 19-byte ASCII decimal chunk (`< 10^19 < u64::MAX`).
#[inline(always)]
fn parse_19_digits_exact(bytes: &[u8]) -> Option<u64> {
    debug_assert_eq!(bytes.len(), 19);
    let c0: [u8; 8] = bytes[0..8].try_into().unwrap();
    let c1: [u8; 8] = bytes[8..16].try_into().unwrap();
    let v0 = parse_8_digits_swar(c0)?;
    let v1 = parse_8_digits_swar(c1)?;
    let d16 = bytes[16].wrapping_sub(b'0');
    let d17 = bytes[17].wrapping_sub(b'0');
    let d18 = bytes[18].wrapping_sub(b'0');
    if d16 > 9 || d17 > 9 || d18 > 9 {
        return None;
    }
    let tail = (d16 as u64) * 100 + (d17 as u64) * 10 + (d18 as u64);
    Some((v0 * 100_000_000 + v1) * 1_000 + tail)
}

/// Parse `1..=19` ASCII decimal digits into `u64` with SWAR 8/4-digit acceleration.
/// Caller must ensure `bytes.len() <= 19` so `acc` can never overflow `u64`.
#[inline]
fn parse_u64_up_to_19(mut bytes: &[u8]) -> Option<u64> {
    if bytes.len() == 19 {
        return parse_19_digits_exact(bytes);
    }
    let mut acc: u64 = 0;
    while let Some((chunk, rest)) = bytes.split_first_chunk::<8>() {
        let v = parse_8_digits_swar(*chunk)?;
        acc = acc * 100_000_000 + v;
        bytes = rest;
    }
    if let Some((chunk, rest)) = bytes.split_first_chunk::<4>() {
        let v = parse_4_digits_swar(*chunk)?;
        acc = acc * 10_000 + v;
        bytes = rest;
    }
    for &b in bytes {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc * 10 + d as u64;
    }
    Some(acc)
}

/// Maximum permitted result bit-width (`16,777,216` bits = `2 MiB`) for native `Nat.pow` and
/// `Nat.shiftLeft` reduction in the kernel, preventing OOM-abort DoS on adversarial inputs such as
/// `(2^64) ^ u32::MAX` or `1 <<< u32::MAX` while remaining generous for legitimate big-integer proofs.
pub const MAX_NAT_RESULT_BITS: u64 = 1 << 24;

#[inline(always)]
fn pow_result_exceeds_bit_cap(base_bits: u64, exp: u32, is_power_of_two: bool) -> bool {
    if base_bits <= 1 || exp <= 1 {
        return false;
    }
    let e = exp as u64;
    if is_power_of_two {
        return (base_bits - 1)
            .checked_mul(e)
            .is_none_or(|shift| shift >= MAX_NAT_RESULT_BITS);
    }
    // Lower bound: a >= 2^(base_bits - 1) + 1 => bits(a^e) >= (base_bits - 1) * e + 1.
    if (base_bits - 1)
        .checked_mul(e)
        .is_none_or(|lb| lb >= MAX_NAT_RESULT_BITS)
    {
        return true;
    }
    // Tight guard for `base == 3` (`base_bits == 2`, log2(3) > 1.58496).
    if base_bits == 2 && e.saturating_mul(158) / 100 >= MAX_NAT_RESULT_BITS {
        return true;
    }
    false
}

/// Fast, zero-allocation conversion of a `BigUint` to `u128` when it fits in `<= 2` 64-bit limbs.
#[inline(always)]
pub fn big_to_u128(b: &BigUint) -> Option<u128> {
    let mut it = b.iter_u64_digits();
    match (it.next(), it.next(), it.next()) {
        (None, _, _) => Some(0),
        (Some(lo), None, _) => Some(lo as u128),
        (Some(lo), Some(hi), None) => Some((lo as u128) | ((hi as u128) << 64)),
        _ => None,
    }
}

/// Extract the low 64 bits of `a >> s` without allocating. Callers using
/// the full quotient must first check that it fits in 64 bits.
#[inline(always)]
pub fn big_shr_to_u64(a: &BigUint, s: u64) -> u64 {
    let Ok(word) = usize::try_from(s / 64) else {
        return 0;
    };
    let bit = (s % 64) as u32;
    let mut it = a.iter_u64_digits();
    let lo = it.nth(word).unwrap_or(0);
    if bit == 0 {
        lo
    } else {
        let hi = it.next().unwrap_or(0);
        (lo >> bit) | (hi << (64 - bit))
    }
}

/// Return (a >> shift) & mask without constructing the unmasked quotient.
/// Only read the source limbs that can affect a short mask.
pub fn masked_shr(a: &BigUint, shift: u64, mask: &BigUint) -> Option<BigUint> {
    let n = mask.iter_u64_digits().len();
    if n > 128 || a.bits().saturating_sub(shift) <= 2 * mask.bits() {
        return None;
    }
    let mut out = [0; 128];
    let mut src = a.iter_u64_digits().skip((shift / 64) as usize);
    let bit = (shift % 64) as u32;
    if bit == 0 {
        for ((dst, m), v) in out.iter_mut().zip(mask.iter_u64_digits()).zip(src) {
            *dst = v & m;
        }
    } else {
        let mut lo = src.next().unwrap_or_default();
        for (dst, m) in out.iter_mut().zip(mask.iter_u64_digits()) {
            let hi = src.next().unwrap_or_default();
            *dst = ((lo >> bit) | (hi << (64 - bit))) & m;
            lo = hi;
        }
    }
    Some(limbs_to_biguint_small::<256>(&out[..n]))
}

/// Return `(a >> shift) & mask` for arbitrary-width masks without allocating the
/// unmasked shifted quotient, skipping zero limbs of `mask`.
pub fn shifted_land_big(a: &BigUint, shift: u64, mask: &BigUint) -> BigUint {
    let a_bits = a.bits();
    if shift >= a_bits || mask.is_zero() {
        return BigUint::ZERO;
    }
    let rem_limbs = ((a_bits - shift) as usize).div_ceil(64);
    let n = mask.iter_u64_digits().len().min(rem_limbs);
    if n == 0 {
        return BigUint::ZERO;
    }
    let word = (shift / 64) as usize;
    let bit = (shift % 64) as u32;
    with_mul_scratch(|sc| {
        sc.u32_pack.clear();
        sc.u32_pack.resize(2 * n, 0);
        let (out, _) = sc.u32_pack.as_chunks_mut::<2>();
        let mut src = a.iter_u64_digits();
        if word >= src.len() {
            return BigUint::ZERO;
        }
        let mut cur_idx = word;
        let mut lo = src.nth(word).unwrap_or(0);
        let mut last_nz = 0usize;
        for (j, (dst, m)) in out.iter_mut().zip(mask.iter_u64_digits()).enumerate() {
            if m == 0 {
                continue;
            }
            let target = word + j;
            if target > cur_idx {
                let skip = target - cur_idx - 1;
                lo = src.nth(skip).unwrap_or(0);
                cur_idx = target;
            }
            let v = if bit == 0 {
                lo
            } else {
                let hi = src.next().unwrap_or(0);
                cur_idx += 1;
                let combined = (lo >> bit) | (hi << (64 - bit));
                lo = hi;
                combined
            };
            let masked = v & m;
            if masked != 0 {
                *dst = [masked as u32, (masked >> 32) as u32];
                last_nz = j + 1;
            }
        }
        if last_nz == 0 {
            BigUint::ZERO
        } else {
            BigUint::from_slice(&sc.u32_pack[..2 * last_nz])
        }
    })
}

/// Extract `(a >> s) as u128` with zero heap allocation.
/// Caller must guarantee `a.bits() - s <= 128` (i.e., `a >> s <= u128::MAX`).
#[inline(always)]
pub fn big_shr_to_u128(a: &BigUint, s: u64) -> u128 {
    let word = (s / 64) as usize;
    let bit = (s % 64) as u32;
    let mut it = a.iter_u64_digits();
    let d0 = it.nth(word).unwrap_or(0);
    let d1 = it.next().unwrap_or(0);
    if bit == 0 {
        (d0 as u128) | ((d1 as u128) << 64)
    } else {
        let d2 = it.next().unwrap_or(0);
        let lo = (d0 >> bit) | (d1 << (64 - bit));
        let hi = (d1 >> bit) | (d2 << (64 - bit));
        (lo as u128) | ((hi as u128) << 64)
    }
}

/// Zero-allocation exact remainder `a % b` for `a: &BigUint`, `b: u64` (`b > 0`).
///
/// Avoids `num-bigint`'s `BigUint % u64` path which clones `a` on the heap to compute
/// and immediately discard the full quotient. Uses:
/// - 1-instruction bitmask for power-of-two `b`,
/// - direct `u128` remainder for 2-limb `BigUint`,
/// - `num-bigint`'s zero-alloc `Rem<u32> for &BigUint` (`rem_digit`) when `b <= u32::MAX`,
/// - normalized Möller–Granlund 2-by-1 reciprocal reduction (zero `unsafe`, zero heap alloc)
///   for multi-limb `a` and `b > u32::MAX`.
#[inline]
pub fn big_rem_u64(a: &BigUint, b: u64) -> u64 {
    debug_assert!(b != 0);
    if b == 1 {
        return 0;
    }
    if b.is_power_of_two() {
        return a.iter_u64_digits().next().unwrap_or(0) & (b - 1);
    }
    if let Some(a128) = big_to_u128(a) {
        return (a128 % (b as u128)) as u64;
    }
    if b <= u32::MAX as u64 {
        return (a % (b as u32)).to_u64().unwrap_or(0);
    }
    big_rem_u64_preinv(a, b)
}

/// Möller–Granlund (2011) Algorithm 4 normalized 2-by-1 reciprocal remainder step.
#[inline(always)]
fn rem_2by1_preinv(u1: u64, u0: u64, dn: u64, v: u64) -> u64 {
    debug_assert!(u1 < dn);
    let q = (u1 as u128) * (v as u128) + (((u1 as u128) << 64) | (u0 as u128));
    let q1 = ((q >> 64) as u64).wrapping_add(1);
    let mut r = u0.wrapping_sub(q1.wrapping_mul(dn));
    if r > (q as u64) {
        r = r.wrapping_add(dn);
    }
    if r >= dn {
        r = r.wrapping_sub(dn);
    }
    r
}

/// Möller–Granlund (2011) Algorithm 4 normalized 2-by-1 reciprocal division step:
/// returns `(q, r)` satisfying `q * dn + r == (u1 << 64) | u0` and `r < dn`,
/// given `u1 < dn`, `dn >= 2^63`, and `v = floor((2^128 - 1) / dn) - 2^64`.
#[inline(always)]
fn div_rem_2by1_preinv(u1: u64, u0: u64, dn: u64, v: u64) -> (u64, u64) {
    debug_assert!(u1 < dn);
    let q = (u1 as u128) * (v as u128) + (((u1 as u128) << 64) | (u0 as u128));
    let mut q1 = ((q >> 64) as u64).wrapping_add(1);
    let q0 = q as u64;
    let mut r = u0.wrapping_sub(q1.wrapping_mul(dn));
    if r > q0 {
        q1 = q1.wrapping_sub(1);
        r = r.wrapping_add(dn);
    }
    if r >= dn {
        q1 = q1.wrapping_add(1);
        r = r.wrapping_sub(dn);
    }
    (q1, r)
}

/// Möller–Granlund (2011) Algorithm 4 normalized 2-by-1 reciprocal remainder:
/// computes `a % b` over 64-bit limbs with ONE reciprocal division and 2 `u128`
/// multiplies per limb (zero heap allocations, zero `unsafe`).
fn big_rem_u64_preinv(a: &BigUint, b: u64) -> u64 {
    debug_assert!(b > u32::MAX as u64);
    let lz = b.leading_zeros();
    let dn = b << lz; // normalized divisor: MSB is 1 (dn >= 2^63)

    // Reciprocal v = floor((2^128 - 1) / dn) - 2^64 = floor(((!dn) << 64 | u64::MAX) / dn).
    let v = ((((!dn) as u128) << 64) | (u64::MAX as u128)) / (dn as u128);
    let v = v as u64;

    let mut rem: u64 = 0;
    if lz == 0 {
        for d in a.iter_u64_digits().rev() {
            rem = rem_2by1_preinv(rem, d, dn, v);
        }
        rem
    } else {
        // Shift `a` left by `lz` bits on the fly while streaming limbs MSB -> LSB.
        let rshift = 64 - lz;
        let mut it = a.iter_u64_digits().rev();
        if let Some(mut prev) = it.next() {
            // Top `lz` bits of the most-significant limb are strictly < 2^lz <= 2^63 <= dn.
            rem = prev >> rshift;
            for d in it {
                let shifted = (prev << lz) | (d >> rshift);
                rem = rem_2by1_preinv(rem, shifted, dn, v);
                prev = d;
            }
            rem = rem_2by1_preinv(rem, prev << lz, dn, v);
        }
        rem >> lz
    }
}

/// Zero-allocation exact remainder `limbs % b` on a little-endian `u64` limb slice (`b > 0`).
#[inline]
fn limbs_rem_u64(limbs: &[u64], b: u64) -> u64 {
    debug_assert!(b != 0);
    if b == 1 || limbs.is_empty() {
        return 0;
    }
    if b.is_power_of_two() {
        return limbs[0] & (b - 1);
    }
    if limbs.len() == 1 {
        return limbs[0] % b;
    }
    if limbs.len() == 2 {
        let v = (limbs[0] as u128) | ((limbs[1] as u128) << 64);
        return (v % (b as u128)) as u64;
    }
    let lz = b.leading_zeros();
    let dn = b << lz;
    let v = ((((!dn) as u128) << 64) | (u64::MAX as u128)) / (dn as u128);
    let v = v as u64;
    let mut rem: u64 = 0;
    if lz == 0 {
        for &d in limbs.iter().rev() {
            rem = rem_2by1_preinv(rem, d, dn, v);
        }
        rem
    } else {
        let rshift = 64 - lz;
        let mut it = limbs.iter().rev();
        if let Some(&first) = it.next() {
            let mut prev = first;
            rem = prev >> rshift;
            for &d in it {
                let shifted = (prev << lz) | (d >> rshift);
                rem = rem_2by1_preinv(rem, shifted, dn, v);
                prev = d;
            }
            rem = rem_2by1_preinv(rem, prev << lz, dn, v);
        }
        rem >> lz
    }
}

/// Binary GCD (Stein's algorithm) on `u128` registers with parallel `sub`/`tzcnt`
/// and instant drop-in to `gcd_u64`.
#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    b >>= b.trailing_zeros();
    while a != b {
        if (a | b) <= u64::MAX as u128 {
            return (gcd_u64(a as u64, b as u64) as u128) << shift;
        }
        let d1 = a.wrapping_sub(b);
        let d2 = b.wrapping_sub(a);
        let tz = d1.trailing_zeros();
        let diff = if a > b { d1 } else { d2 };
        a = a.min(b);
        b = diff >> tz;
    }
    a << shift
}

// ============================================================================
// High-Performance u64-Limb Multi-Precision Kernels (Zero `unsafe`, Zero Deps)
//
// - Bounds-check-free `addmul_1` / `addmul_2` / `addmul_4` over `u64` limbs (`u128` MAC)
// - Sparse-aware streaming schoolbook for unbalanced operands (e.g. GF(3) matrix products)
// - Upper-triangle schoolbook & single-scratch Karatsuba for squaring and medium multiply
// - Exact 2-prime 62-bit Radix-4 Shoup + Montgomery NTT with Garner CRT for huge operands
// - Left-to-right limb-native exponentiation (minimizes multiplication operand width)
// - Stack-allocated Knuth Algorithm D remainder for small `Big % Big` and Lehmer GCD
// ============================================================================

/// Maximum retained per-thread scratch capacity (in `u64`/`u32` elements) after giant one-off calls.
const SCRATCH_RETAIN_CAP: usize = 131_072;
/// Maximum retained NTT twiddle table length per thread (covers up to 16,384 `u64` limbs).
const TWIDDLE_RETAIN_CAP: usize = 65_536;
/// Maximum safe NTT transform size (`2^26`, covers up to 16M `u64` limbs = 1B bits).
const NTT_MAX_TRANSFORM_LEN: usize = 1 << 26;

/// Schoolbook -> Karatsuba crossover for general balanced `u64`-limb multiplication.
const KARATSUBA_MUL_CUTOFF: usize = 32;
/// Schoolbook -> Karatsuba crossover for `u64`-limb squaring.
const KARATSUBA_SQR_CUTOFF: usize = 48;
/// Karatsuba/Toom -> Radix-4 2-prime NTT crossover for general balanced multiplication.
const NTT_MUL_CUTOFF: usize = 1536;
/// Karatsuba -> Radix-4 2-prime NTT crossover for squaring.
const NTT_SQR_CUTOFF: usize = 1024;

// Two 62-bit NTT primes `P1 < P2 < 2^62` with `2^32 | (P_i - 1)`:
// `P1 * P2 > 2^123`, giving exact 32-bit-chunk convolution up to `2^26` chunks (and far beyond)
// with zero floating-point rounding error and branchless `< 2P` lazy butterflies.
const NTT_P1: u64 = 0x3FFF_FFB4_0000_0001; // 1073741748 * 2^32 + 1
const NTT_P1_INV_NEG: u64 = 0x3FFF_FFB3_FFFF_FFFF; // -P1^{-1} mod 2^64
const NTT_G1: u64 = 19;

const NTT_P2: u64 = 0x3FFF_FFEE_0000_0001; // 1073741806 * 2^32 + 1
const NTT_P2_INV_NEG: u64 = 0x3FFF_FFED_FFFF_FFFF; // -P2^{-1} mod 2^64
const NTT_G2: u64 = 3;

/// `P1^{-1} mod P2` for 2-prime Garner CRT reconstruction.
const NTT_INV_P1_MOD_P2: u64 = 0x08D3_DCAE_12C2_34F7;

struct BigMulScratch {
    u64_a: Vec<u64>,
    u64_b: Vec<u64>,
    u64_out: Vec<u64>,
    u64_work: Vec<u64>,
    u32_pack: Vec<u32>,
    ntt_a1: Vec<u64>,
    ntt_a2: Vec<u64>,
    ntt_b: Vec<u64>,
    tw1_fwd: Vec<(u64, u64)>,
    tw1_inv: Vec<(u64, u64)>,
    tw2_fwd: Vec<(u64, u64)>,
    tw2_inv: Vec<(u64, u64)>,
    tw_max_n: usize,
}

impl BigMulScratch {
    const fn new() -> Self {
        Self {
            u64_a: Vec::new(),
            u64_b: Vec::new(),
            u64_out: Vec::new(),
            u64_work: Vec::new(),
            u32_pack: Vec::new(),
            ntt_a1: Vec::new(),
            ntt_a2: Vec::new(),
            ntt_b: Vec::new(),
            tw1_fwd: Vec::new(),
            tw1_inv: Vec::new(),
            tw2_fwd: Vec::new(),
            tw2_inv: Vec::new(),
            tw_max_n: 0,
        }
    }

    #[inline]
    fn trim_if_huge(&mut self) {
        fn shrink_u64(v: &mut Vec<u64>) {
            if v.capacity() > SCRATCH_RETAIN_CAP {
                v.clear();
                v.shrink_to(SCRATCH_RETAIN_CAP);
            }
        }
        shrink_u64(&mut self.u64_a);
        shrink_u64(&mut self.u64_b);
        shrink_u64(&mut self.u64_out);
        shrink_u64(&mut self.u64_work);
        shrink_u64(&mut self.ntt_a1);
        shrink_u64(&mut self.ntt_a2);
        shrink_u64(&mut self.ntt_b);
        if self.u32_pack.capacity() > SCRATCH_RETAIN_CAP * 2 {
            self.u32_pack.clear();
            self.u32_pack.shrink_to(SCRATCH_RETAIN_CAP * 2);
        }
        if self.tw_max_n > TWIDDLE_RETAIN_CAP {
            self.tw1_fwd = Vec::new();
            self.tw1_inv = Vec::new();
            self.tw2_fwd = Vec::new();
            self.tw2_inv = Vec::new();
            self.tw_max_n = 0;
        }
    }
}

thread_local! {
    static BIG_MUL_SCRATCH: RefCell<BigMulScratch> = const { RefCell::new(BigMulScratch::new()) };
}

#[inline]
fn with_mul_scratch<R>(f: impl FnOnce(&mut BigMulScratch) -> R) -> R {
    BIG_MUL_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut guard) => {
            let res = f(&mut guard);
            guard.trim_if_huge();
            res
        }
        Err(_) => {
            let mut fallback = BigMulScratch::new();
            f(&mut fallback)
        }
    })
}

#[inline(always)]
fn trim_limbs_len(mut s: &[u64]) -> usize {
    while let Some(&0) = s.last() {
        s = &s[..s.len() - 1];
    }
    s.len()
}

/// Convert normalized/unnormalized `u64` limbs to `BigUint` using a stack `[u32; U32_CAP]`
/// (single heap allocation inside `BigUint::from_slice`, zero temporary `Vec<u32>`).
#[inline]
fn limbs_to_biguint_small<const U32_CAP: usize>(limbs: &[u64]) -> BigUint {
    let len = trim_limbs_len(limbs);
    match len {
        0 => BigUint::ZERO,
        1 => BigUint::from(limbs[0]),
        2 => BigUint::from((limbs[0] as u128) | ((limbs[1] as u128) << 64)),
        _ => {
            debug_assert!(len * 2 <= U32_CAP);
            let mut buf = [0u32; U32_CAP];
            for (dst, &d) in buf[..len * 2]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&limbs[..len])
            {
                dst[0] = d as u32;
                dst[1] = (d >> 32) as u32;
            }
            let u32_len = if (limbs[len - 1] >> 32) == 0 {
                len * 2 - 1
            } else {
                len * 2
            };
            BigUint::from_slice(&buf[..u32_len])
        }
    }
}

/// Convert `u64` limbs to `BigUint` using stack for `<= 128` limbs or a reusable `pack` buffer.
#[inline]
fn limbs_to_biguint_with_pack(limbs: &[u64], pack: &mut Vec<u32>) -> BigUint {
    let len = trim_limbs_len(limbs);
    match len {
        0 => BigUint::ZERO,
        1 => BigUint::from(limbs[0]),
        2 => BigUint::from((limbs[0] as u128) | ((limbs[1] as u128) << 64)),
        _ if len <= 128 => limbs_to_biguint_small::<256>(&limbs[..len]),
        _ => {
            let u32_len = if (limbs[len - 1] >> 32) == 0 {
                len * 2 - 1
            } else {
                len * 2
            };
            pack.resize(len * 2, 0);
            for (dst, &d) in pack[..len * 2]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&limbs[..len])
            {
                dst[0] = d as u32;
                dst[1] = (d >> 32) as u32;
            }
            BigUint::from_slice(&pack[..u32_len])
        }
    }
}

/// Bounds-check-free 4×-unrolled `acc += x * m` over `u64` limbs (`acc.len() > x.len()`).
#[inline(always)]
fn addmul_1(acc: &mut [u64], x: &[u64], m: u64) {
    let m128 = m as u128;
    let mut carry: u64 = 0;
    let (acc_lo, acc_hi) = acc.split_at_mut(x.len());
    let (a_chunks, a_rem) = acc_lo.as_chunks_mut::<4>();
    let (x_chunks, x_rem) = x.as_chunks::<4>();
    for (ac, xc) in a_chunks.iter_mut().zip(x_chunks.iter()) {
        let p0 = (xc[0] as u128) * m128 + (ac[0] as u128) + (carry as u128);
        ac[0] = p0 as u64;
        let p1 = (xc[1] as u128) * m128 + (ac[1] as u128) + (p0 >> 64);
        ac[1] = p1 as u64;
        let p2 = (xc[2] as u128) * m128 + (ac[2] as u128) + (p1 >> 64);
        ac[2] = p2 as u64;
        let p3 = (xc[3] as u128) * m128 + (ac[3] as u128) + (p2 >> 64);
        ac[3] = p3 as u64;
        carry = (p3 >> 64) as u64;
    }
    for (a, &xi) in a_rem.iter_mut().zip(x_rem.iter()) {
        let p = (xi as u128) * m128 + (*a as u128) + (carry as u128);
        *a = p as u64;
        carry = (p >> 64) as u64;
    }
    for a in acc_hi {
        if carry == 0 {
            break;
        }
        let (s, ovf) = a.overflowing_add(carry);
        *a = s;
        carry = u64::from(ovf);
    }
    debug_assert_eq!(carry, 0);
}

/// Bounds-check-free `acc += x * (m0 + m1 * 2^64)` with single load/store per limb of `acc`.
#[inline(always)]
fn addmul_2(acc: &mut [u64], x: &[u64], m0: u64, m1: u64) {
    let m0 = m0 as u128;
    let m1 = m1 as u128;
    let mut c0: u64 = 0;
    let mut c1: u64 = 0;
    let (acc_lo, acc_hi) = acc.split_at_mut(x.len());
    for (a, &xi) in acc_lo.iter_mut().zip(x) {
        let xi = xi as u128;
        let p0 = xi * m0 + (*a as u128) + (c0 as u128);
        *a = p0 as u64;
        let p1 = xi * m1 + (p0 >> 64) + (c1 as u128);
        c0 = p1 as u64;
        c1 = (p1 >> 64) as u64;
    }
    let (s0, o0) = acc_hi[0].overflowing_add(c0);
    acc_hi[0] = s0;
    let (s1, o1) = acc_hi[1].overflowing_add(c1);
    let (s1, o2) = s1.overflowing_add(u64::from(o0));
    acc_hi[1] = s1;
    let mut carry = u64::from(o1) + u64::from(o2);
    for a in &mut acc_hi[2..] {
        if carry == 0 {
            break;
        }
        let (s, ovf) = a.overflowing_add(carry);
        *a = s;
        carry = u64::from(ovf);
    }
    debug_assert_eq!(carry, 0);
}

/// Bounds-check-free `acc += x * (m0 + m1*B + m2*B^2 + m3*B^3)` (`B = 2^64`).
#[inline(always)]
fn addmul_4(acc: &mut [u64], x: &[u64], m0: u64, m1: u64, m2: u64, m3: u64) {
    let m0 = m0 as u128;
    let m1 = m1 as u128;
    let m2 = m2 as u128;
    let m3 = m3 as u128;
    let mut c0: u64 = 0;
    let mut c1: u64 = 0;
    let mut c2: u64 = 0;
    let mut c3: u64 = 0;
    let (acc_lo, acc_hi) = acc.split_at_mut(x.len());
    for (a, &xi) in acc_lo.iter_mut().zip(x) {
        let xi = xi as u128;
        let p0 = xi * m0 + (*a as u128) + (c0 as u128);
        *a = p0 as u64;
        let p1 = xi * m1 + (p0 >> 64) + (c1 as u128);
        c0 = p1 as u64;
        let p2 = xi * m2 + (p1 >> 64) + (c2 as u128);
        c1 = p2 as u64;
        let p3 = xi * m3 + (p2 >> 64) + (c3 as u128);
        c2 = p3 as u64;
        c3 = (p3 >> 64) as u64;
    }
    let mut carry: u64 = 0;
    for (a, c) in acc_hi[..4].iter_mut().zip([c0, c1, c2, c3]) {
        let (s1, o1) = a.overflowing_add(c);
        let (s2, o2) = s1.overflowing_add(carry);
        *a = s2;
        carry = u64::from(o1) + u64::from(o2);
    }
    for a in &mut acc_hi[4..] {
        if carry == 0 {
            break;
        }
        let (s, ovf) = a.overflowing_add(carry);
        *a = s;
        carry = u64::from(ovf);
    }
    debug_assert_eq!(carry, 0);
}

#[inline]
fn add_assign_limbs(dst: &mut [u64], src: &[u64]) -> u64 {
    let mut carry = 0u64;
    let (dst_lo, dst_hi) = dst.split_at_mut(src.len());
    for (d, &s) in dst_lo.iter_mut().zip(src) {
        let (s1, o1) = d.overflowing_add(s);
        let (s2, o2) = s1.overflowing_add(carry);
        *d = s2;
        carry = u64::from(o1) + u64::from(o2);
    }
    for d in dst_hi {
        if carry == 0 {
            break;
        }
        let (s, ovf) = d.overflowing_add(carry);
        *d = s;
        carry = u64::from(ovf);
    }
    carry
}

#[inline]
fn sub_assign_limbs(dst: &mut [u64], src: &[u64]) -> u64 {
    let mut borrow = 0u64;
    let (dst_lo, dst_hi) = dst.split_at_mut(src.len());
    for (d, &s) in dst_lo.iter_mut().zip(src) {
        let (d1, b1) = d.overflowing_sub(s);
        let (d2, b2) = d1.overflowing_sub(borrow);
        *d = d2;
        borrow = u64::from(b1) + u64::from(b2);
    }
    for d in dst_hi {
        if borrow == 0 {
            break;
        }
        let (r, b) = d.overflowing_sub(borrow);
        *d = r;
        borrow = u64::from(b);
    }
    borrow
}

#[inline]
fn cmp_limbs(a: &[u64], b: &[u64]) -> Ordering {
    let al = trim_limbs_len(a);
    let bl = trim_limbs_len(b);
    al.cmp(&bl).then_with(|| {
        for i in (0..al).rev() {
            match a[i].cmp(&b[i]) {
                Ordering::Equal => continue,
                ord @ Ordering::Less | ord @ Ordering::Greater => return ord,
            }
        }
        Ordering::Equal
    })
}

/// Computes `out = |a - b|`, returning `(a < b, normalized_len)`.
fn abs_diff_limbs(out: &mut [u64], a: &[u64], b: &[u64]) -> (bool, usize) {
    let al = trim_limbs_len(a);
    let bl = trim_limbs_len(b);
    let (hi, lo, neg) = match cmp_limbs(&a[..al], &b[..bl]) {
        Ordering::Less => (&b[..bl], &a[..al], true),
        Ordering::Greater => (&a[..al], &b[..bl], false),
        Ordering::Equal => return (false, 0),
    };
    let mut borrow = 0u64;
    for i in 0..lo.len() {
        let (d1, b1) = hi[i].overflowing_sub(lo[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = u64::from(b1) + u64::from(b2);
    }
    for i in lo.len()..hi.len() {
        let (d, b) = hi[i].overflowing_sub(borrow);
        out[i] = d;
        borrow = u64::from(b);
    }
    debug_assert_eq!(borrow, 0);
    (neg, trim_limbs_len(&out[..hi.len()]))
}

/// In-place `limbs[..len] = limbs[..len] * mul + add`; returns new normalized length.
#[inline]
fn mul_u64_add_u64_in_place(limbs: &mut [u64], len: usize, mul: u64, add: u64) -> usize {
    let m128 = mul as u128;
    let mut carry = add as u128;
    for slot in &mut limbs[..len] {
        let p = (*slot as u128) * m128 + carry;
        *slot = p as u64;
        carry = p >> 64;
    }
    if carry != 0 {
        limbs[len] = carry as u64;
        len + 1
    } else {
        len
    }
}

/// In-place `limbs *= m` on a `Vec<u64>`.
#[inline]
fn mul_u64_vec_in_place(limbs: &mut Vec<u64>, m: u64) {
    let m128 = m as u128;
    let mut carry = 0u64;
    for slot in limbs.iter_mut() {
        let p = (*slot as u128) * m128 + (carry as u128);
        *slot = p as u64;
        carry = (p >> 64) as u64;
    }
    if carry != 0 {
        limbs.push(carry);
    }
}

/// Schoolbook `acc += a * b` with zero-skipping outer loop and 4/2-limb register blocking.
#[inline]
fn mul_schoolbook(acc: &mut [u64], a: &[u64], b: &[u64]) {
    let (x, y) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    if x.is_empty() || y.is_empty() {
        return;
    }
    let yn = y.len();
    let mut j = 0;
    while j < yn {
        let y0 = y[j];
        if y0 == 0 {
            j += 1;
            continue;
        }
        if j + 4 <= yn && y[j + 1] != 0 && y[j + 2] != 0 && y[j + 3] != 0 {
            addmul_4(&mut acc[j..], x, y0, y[j + 1], y[j + 2], y[j + 3]);
            j += 4;
        } else if j + 2 <= yn && y[j + 1] != 0 {
            addmul_2(&mut acc[j..], x, y0, y[j + 1]);
            j += 2;
        } else {
            addmul_1(&mut acc[j..], x, y0);
            j += 1;
        }
    }
}

/// Schoolbook squaring `acc = x * x` (`acc` must be zeroed and len >= 2 * x.len()).
/// Computes only the upper triangle + bit-shift + diagonal squares (~1.7x-2x fewer muls).
#[inline]
fn sqr_schoolbook(acc: &mut [u64], x: &[u64]) {
    let n = x.len();
    if n == 0 {
        return;
    }
    let mut i = 0;
    while i + 1 < n {
        let xi = x[i];
        if xi == 0 {
            i += 1;
            continue;
        }
        if i + 2 < n && x[i + 1] != 0 {
            let x1 = x[i + 1];
            let p = (xi as u128) * (x1 as u128) + (acc[2 * i + 1] as u128);
            acc[2 * i + 1] = p as u64;
            let (s, ovf) = acc[2 * i + 2].overflowing_add((p >> 64) as u64);
            acc[2 * i + 2] = s;
            if ovf {
                for a in &mut acc[2 * i + 3..] {
                    let (sv, o) = a.overflowing_add(1);
                    *a = sv;
                    if !o {
                        break;
                    }
                }
            }
            addmul_2(&mut acc[2 * i + 2..], &x[i + 2..], xi, x1);
            i += 2;
        } else {
            addmul_1(&mut acc[2 * i + 1..], &x[i + 1..], xi);
            i += 1;
        }
    }
    let mut carry = 0u64;
    for slot in &mut acc[1..2 * n] {
        let v = *slot;
        *slot = (v << 1) | carry;
        carry = v >> 63;
    }
    let mut c = 0u64;
    for (pair, &xi) in acc[..2 * n].as_chunks_mut::<2>().0.iter_mut().zip(x) {
        let sq = (xi as u128) * (xi as u128);
        let (s0, o0) = pair[0].overflowing_add(sq as u64);
        let (s0, o1) = s0.overflowing_add(c);
        pair[0] = s0;
        let c1 = u64::from(o0) + u64::from(o1);
        let (s1, o2) = pair[1].overflowing_add((sq >> 64) as u64);
        let (s1, o3) = s1.overflowing_add(c1);
        pair[1] = s1;
        c = u64::from(o2) + u64::from(o3);
    }
    debug_assert_eq!(c, 0);
}

#[inline]
fn karatsuba_work_len(n: usize) -> usize {
    5 * n + 128
}

/// Zero-allocation scratch-based Karatsuba `acc += a * b`.
fn mul_karatsuba_rec(acc: &mut [u64], mut a: &[u64], mut b: &[u64], work: &mut [u64]) {
    let al = trim_limbs_len(a);
    let bl = trim_limbs_len(b);
    if al == 0 || bl == 0 {
        return;
    }
    a = &a[..al];
    b = &b[..bl];
    let (x, y) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let xn = x.len();
    let yn = y.len();
    if xn <= KARATSUBA_MUL_CUTOFF {
        mul_schoolbook(acc, x, y);
        return;
    }
    if yn >= 2 * xn {
        let mut off = 0;
        while off < yn {
            let end = (off + xn).min(yn);
            let chunk = &y[off..end];
            if trim_limbs_len(chunk) > 0 {
                mul_karatsuba_rec(&mut acc[off..], x, chunk, work);
            }
            off = end;
        }
        return;
    }
    let m = yn.div_ceil(2);
    if xn <= m {
        mul_karatsuba_rec(acc, x, &y[..m], work);
        mul_karatsuba_rec(&mut acc[m..], x, &y[m..], work);
        return;
    }
    let (x0, x1) = x.split_at(m);
    let (y0, y1) = y.split_at(m);
    let p_len = 2 * m + 2;
    let (p, rest) = work.split_at_mut(p_len);
    let (d0, rest) = rest.split_at_mut(m);
    let (d1, rec_work) = rest.split_at_mut(m);

    let p2_len = x1.len() + y1.len();
    p[..p2_len].fill(0);
    mul_karatsuba_rec(&mut p[..p2_len], x1, y1, rec_work);
    let p2_nz = trim_limbs_len(&p[..p2_len]);
    if p2_nz > 0 {
        add_assign_limbs(&mut acc[m..], &p[..p2_nz]);
        add_assign_limbs(&mut acc[2 * m..], &p[..p2_nz]);
    }

    let p0_len = x0.len() + y0.len();
    p[..p0_len].fill(0);
    mul_karatsuba_rec(&mut p[..p0_len], x0, y0, rec_work);
    let p0_nz = trim_limbs_len(&p[..p0_len]);
    if p0_nz > 0 {
        add_assign_limbs(acc, &p[..p0_nz]);
        add_assign_limbs(&mut acc[m..], &p[..p0_nz]);
    }

    let (neg0, d0_len) = abs_diff_limbs(d0, x1, x0);
    let (neg1, d1_len) = abs_diff_limbs(d1, y1, y0);
    if d0_len > 0 && d1_len > 0 {
        let p1_len = d0_len + d1_len;
        p[..p1_len].fill(0);
        mul_karatsuba_rec(&mut p[..p1_len], &d0[..d0_len], &d1[..d1_len], rec_work);
        let p1_nz = trim_limbs_len(&p[..p1_len]);
        if p1_nz > 0 {
            if neg0 == neg1 {
                sub_assign_limbs(&mut acc[m..], &p[..p1_nz]);
            } else {
                add_assign_limbs(&mut acc[m..], &p[..p1_nz]);
            }
        }
    }
}

/// Zero-allocation scratch-based Karatsuba squaring `acc = x * x` (`acc` zeroed).
fn sqr_karatsuba_rec(acc: &mut [u64], mut x: &[u64], work: &mut [u64]) {
    let xn = trim_limbs_len(x);
    if xn == 0 {
        return;
    }
    x = &x[..xn];
    if xn <= KARATSUBA_SQR_CUTOFF {
        sqr_schoolbook(acc, x);
        return;
    }
    let m = xn.div_ceil(2);
    let (x0, x1) = x.split_at(m);
    let p_len = 2 * m + 2;
    let (p, rest) = work.split_at_mut(p_len);
    let (d0, rec_work) = rest.split_at_mut(m);

    let p2_len = 2 * x1.len();
    p[..p2_len].fill(0);
    sqr_karatsuba_rec(&mut p[..p2_len], x1, rec_work);
    let p2_nz = trim_limbs_len(&p[..p2_len]);
    if p2_nz > 0 {
        add_assign_limbs(&mut acc[m..], &p[..p2_nz]);
        add_assign_limbs(&mut acc[2 * m..], &p[..p2_nz]);
    }

    let p0_len = 2 * x0.len();
    p[..p0_len].fill(0);
    sqr_karatsuba_rec(&mut p[..p0_len], x0, rec_work);
    let p0_nz = trim_limbs_len(&p[..p0_len]);
    if p0_nz > 0 {
        add_assign_limbs(acc, &p[..p0_nz]);
        add_assign_limbs(&mut acc[m..], &p[..p0_nz]);
    }

    let (_, d0_len) = abs_diff_limbs(d0, x1, x0);
    if d0_len > 0 {
        let p1_len = 2 * d0_len;
        p[..p1_len].fill(0);
        sqr_karatsuba_rec(&mut p[..p1_len], &d0[..d0_len], rec_work);
        let p1_nz = trim_limbs_len(&p[..p1_len]);
        if p1_nz > 0 {
            sub_assign_limbs(&mut acc[m..], &p[..p1_nz]);
        }
    }
}

// ---------- Exact 2-Prime 62-bit Radix-4 Shoup + Montgomery NTT ----------

/// Lazy Montgomery multiplication: for `a < 2*p`, `b < 2*p`, `p < 2^62`,
/// returns `a * b * 2^{-64} mod p` strictly in `[0, 2*p)` with zero branches.
#[inline(always)]
fn mont_mul_lazy(a: u64, b: u64, p: u64, p_inv_neg: u64) -> u64 {
    let t = (a as u128) * (b as u128);
    let q = (t as u64).wrapping_mul(p_inv_neg);
    ((t + (q as u128) * (p as u128)) >> 64) as u64
}

#[inline(always)]
fn ntt_mod_mul_setup(a: u64, b: u64, p: u64) -> u64 {
    (((a as u128) * (b as u128)) % (p as u128)) as u64
}

fn ntt_mod_pow(mut base: u64, mut exp: u64, p: u64) -> u64 {
    let mut res = 1u64;
    while exp > 0 {
        if exp & 1 == 1 {
            res = ntt_mod_mul_setup(res, base, p);
        }
        base = ntt_mod_mul_setup(base, base, p);
        exp >>= 1;
    }
    res
}

#[inline(always)]
fn shoup_pre(w: u64, p: u64) -> u64 {
    (((w as u128) << 64) / (p as u128)) as u64
}

/// Shoup's preconditioned modular multiply: for ANY `a: u64`, `w < p < 2^62`,
/// returns `a * w mod p` strictly in `[0, 2*p)` using only two multiplies and zero divisions.
#[inline(always)]
fn shoup_mul(a: u64, w: u64, w_pre: u64, p: u64) -> u64 {
    let q = (((a as u128) * (w_pre as u128)) >> 64) as u64;
    a.wrapping_mul(w).wrapping_sub(q.wrapping_mul(p))
}

#[inline(always)]
fn reduce_2p(x: u64, p2: u64) -> u64 {
    if x >= p2 {
        x - p2
    } else {
        x
    }
}

type NttTwiddlePair = (Vec<(u64, u64)>, Vec<(u64, u64)>);

fn build_ntt_twiddles(max_n: usize, p: u64, g: u64) -> NttTwiddlePair {
    let mut fwd = vec![(0u64, 0u64); max_n];
    let mut inv = vec![(0u64, 0u64); max_n];
    let mut half = 1usize;
    while half < max_n {
        let m = half * 2;
        let step_f = ntt_mod_pow(g, (p - 1) / (m as u64), p);
        let step_i = ntt_mod_pow(step_f, p - 2, p);
        let step_f_pre = shoup_pre(step_f, p);
        let step_i_pre = shoup_pre(step_i, p);
        let mut wf = 1u64;
        let mut wi = 1u64;
        for j in 0..half {
            fwd[half + j] = (wf, shoup_pre(wf, p));
            inv[half + j] = (wi, shoup_pre(wi, p));
            wf = shoup_mul(wf, step_f, step_f_pre, p);
            if wf >= p {
                wf -= p;
            }
            wi = shoup_mul(wi, step_i, step_i_pre, p);
            if wi >= p {
                wi -= p;
            }
        }
        half = m;
    }
    (fwd, inv)
}

/// Radix-4 + Radix-2 Decimation-In-Frequency forward NTT (maintains `< 2*p`, no bit-reversal).
#[inline]
fn ntt_dif_r4(a: &mut [u64], p: u64, tw: &[(u64, u64)]) {
    let n = a.len();
    let p2 = p * 2;
    let (j4, j4_pre) = tw[3];
    let mut len = n;
    while len >= 8 {
        let q = len >> 2;
        let half = len >> 1;
        let tw_half = &tw[half..len];
        let tw_q = &tw[q..half];
        for chunk in a.chunks_exact_mut(len) {
            let (ab, cd) = chunk.split_at_mut(half);
            let (s0, s1) = ab.split_at_mut(q);
            let (s2, s3) = cd.split_at_mut(q);
            for ((((a0, a1), (a2, a3)), (&(w1, w1p), &(w3, w3p))), &(w2, w2p)) in s0
                .iter_mut()
                .zip(s1.iter_mut())
                .zip(s2.iter_mut().zip(s3.iter_mut()))
                .zip(tw_half[..q].iter().zip(tw_half[q..].iter()))
                .zip(tw_q.iter())
            {
                let x0 = *a0;
                let x1 = *a1;
                let x2 = *a2;
                let x3 = *a3;
                let u0 = reduce_2p(x0 + x2, p2);
                let u1 = reduce_2p(x1 + x3, p2);
                let d0 = shoup_mul(x0 + p2 - x2, w1, w1p, p);
                let d1 = shoup_mul(x1 + p2 - x3, w3, w3p, p);
                *a0 = reduce_2p(u0 + u1, p2);
                *a1 = shoup_mul(u0 + p2 - u1, w2, w2p, p);
                *a2 = reduce_2p(d0 + d1, p2);
                *a3 = shoup_mul(d0 + p2 - d1, w2, w2p, p);
            }
        }
        len = q;
    }
    if len == 4 {
        for c in a.as_chunks_mut::<4>().0 {
            let x0 = c[0];
            let x1 = c[1];
            let x2 = c[2];
            let x3 = c[3];
            let u0 = reduce_2p(x0 + x2, p2);
            let u1 = reduce_2p(x1 + x3, p2);
            let d0 = reduce_2p(x0 + p2 - x2, p2);
            let d1 = shoup_mul(x1 + p2 - x3, j4, j4_pre, p);
            c[0] = reduce_2p(u0 + u1, p2);
            c[1] = reduce_2p(u0 + p2 - u1, p2);
            c[2] = reduce_2p(d0 + d1, p2);
            c[3] = reduce_2p(d0 + p2 - d1, p2);
        }
    } else if len == 2 {
        for c in a.as_chunks_mut::<2>().0 {
            let x = c[0];
            let y = c[1];
            c[0] = reduce_2p(x + y, p2);
            c[1] = reduce_2p(x + p2 - y, p2);
        }
    }
}

/// Radix-4 + Radix-2 Decimation-In-Time inverse NTT with fused Montgomery `R = 2^64` cancellation.
#[inline]
fn ntt_dit_inv_r4(a: &mut [u64], p: u64, tw_inv: &[(u64, u64)]) {
    let n = a.len();
    let p2 = p * 2;
    let (ij4, ij4_pre) = tw_inv[3];
    let log_n = n.trailing_zeros();
    let mut len = if log_n & 1 == 1 {
        for c in a.as_chunks_mut::<2>().0 {
            let x = c[0];
            let y = c[1];
            c[0] = reduce_2p(x + y, p2);
            c[1] = reduce_2p(x + p2 - y, p2);
        }
        2usize
    } else {
        for c in a.as_chunks_mut::<4>().0 {
            let x0 = c[0];
            let x1 = c[1];
            let x2 = c[2];
            let x3 = c[3];
            let u0 = reduce_2p(x0 + x1, p2);
            let u1 = reduce_2p(x0 + p2 - x1, p2);
            let v0 = reduce_2p(x2 + x3, p2);
            let v1 = shoup_mul(x2 + p2 - x3, ij4, ij4_pre, p);
            c[0] = reduce_2p(u0 + v0, p2);
            c[1] = reduce_2p(u1 + v1, p2);
            c[2] = reduce_2p(u0 + p2 - v0, p2);
            c[3] = reduce_2p(u1 + p2 - v1, p2);
        }
        4usize
    };
    while len < n {
        let q = len;
        let half = len << 1;
        let step = len << 2;
        let tw_q = &tw_inv[q..half];
        let tw_half = &tw_inv[half..step];
        for chunk in a.chunks_exact_mut(step) {
            let (ab, cd) = chunk.split_at_mut(half);
            let (s0, s1) = ab.split_at_mut(q);
            let (s2, s3) = cd.split_at_mut(q);
            for ((((a0, a1), (a2, a3)), (&(w1, w1p), &(w3, w3p))), &(w2, w2p)) in s0
                .iter_mut()
                .zip(s1.iter_mut())
                .zip(s2.iter_mut().zip(s3.iter_mut()))
                .zip(tw_half[..q].iter().zip(tw_half[q..].iter()))
                .zip(tw_q.iter())
            {
                let x0 = *a0;
                let t1 = shoup_mul(*a1, w2, w2p, p);
                let x2 = *a2;
                let t3 = shoup_mul(*a3, w2, w2p, p);
                let u0 = reduce_2p(x0 + t1, p2);
                let u1 = reduce_2p(x0 + p2 - t1, p2);
                let v0 = shoup_mul(x2 + t3, w1, w1p, p);
                let v1 = shoup_mul(x2 + p2 - t3, w3, w3p, p);
                *a0 = reduce_2p(u0 + v0, p2);
                *a1 = reduce_2p(u1 + v1, p2);
                *a2 = reduce_2p(u0 + p2 - v0, p2);
                *a3 = reduce_2p(u1 + p2 - v1, p2);
            }
        }
        len = step;
    }
    // Scale by `(n^{-1} * 2^64) mod p`, canceling both transform length `n` and `mont_mul_lazy`'s `2^{-64}`.
    let inv_n = ntt_mod_pow(n as u64, p - 2, p);
    let r_mod_p = ((1u128 << 64) % (p as u128)) as u64;
    let scale = ntt_mod_mul_setup(inv_n, r_mod_p, p);
    let scale_pre = shoup_pre(scale, p);
    for slot in a.iter_mut() {
        let v = shoup_mul(*slot, scale, scale_pre, p);
        *slot = if v >= p { v - p } else { v };
    }
}

fn ensure_ntt_twiddles(sc: &mut BigMulScratch, n: usize) {
    if sc.tw_max_n < n {
        let target = n.next_power_of_two().max(4);
        let (f1, i1) = build_ntt_twiddles(target, NTT_P1, NTT_G1);
        let (f2, i2) = build_ntt_twiddles(target, NTT_P2, NTT_G2);
        sc.tw1_fwd = f1;
        sc.tw1_inv = i1;
        sc.tw2_fwd = f2;
        sc.tw2_inv = i2;
        sc.tw_max_n = target;
    }
}

/// Exact integer multiplication/squaring of `u64` limb slices via 2-prime 62-bit Radix-4 NTT + Garner CRT.
fn mul_ntt_into_limbs(
    sc: &mut BigMulScratch,
    a: &[u64],
    b: &[u64],
    is_sqr: bool,
    out: &mut Vec<u64>,
) {
    let need = (a.len() + b.len()) * 2;
    let n = need.next_power_of_two().max(4);
    debug_assert!(n <= NTT_MAX_TRANSFORM_LEN);
    ensure_ntt_twiddles(sc, n);

    // Prime 1 completely first (keeps L2 working set minimal).
    sc.ntt_a1.clear();
    sc.ntt_a1.resize(n, 0);
    for (dst, &d) in sc.ntt_a1[..a.len() * 2]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(a)
    {
        dst[0] = (d as u32) as u64;
        dst[1] = d >> 32;
    }
    ntt_dif_r4(&mut sc.ntt_a1, NTT_P1, &sc.tw1_fwd);
    if is_sqr {
        for slot in &mut sc.ntt_a1 {
            let v = *slot;
            *slot = mont_mul_lazy(v, v, NTT_P1, NTT_P1_INV_NEG);
        }
    } else {
        sc.ntt_b.clear();
        sc.ntt_b.resize(n, 0);
        for (dst, &d) in sc.ntt_b[..b.len() * 2]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(b)
        {
            dst[0] = (d as u32) as u64;
            dst[1] = d >> 32;
        }
        ntt_dif_r4(&mut sc.ntt_b, NTT_P1, &sc.tw1_fwd);
        for (x, &y) in sc.ntt_a1.iter_mut().zip(&sc.ntt_b) {
            *x = mont_mul_lazy(*x, y, NTT_P1, NTT_P1_INV_NEG);
        }
    }
    ntt_dit_inv_r4(&mut sc.ntt_a1, NTT_P1, &sc.tw1_inv);

    // Prime 2 (reusing `sc.ntt_b`).
    sc.ntt_a2.clear();
    sc.ntt_a2.resize(n, 0);
    for (dst, &d) in sc.ntt_a2[..a.len() * 2]
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(a)
    {
        dst[0] = (d as u32) as u64;
        dst[1] = d >> 32;
    }
    ntt_dif_r4(&mut sc.ntt_a2, NTT_P2, &sc.tw2_fwd);
    if is_sqr {
        for slot in &mut sc.ntt_a2 {
            let v = *slot;
            *slot = mont_mul_lazy(v, v, NTT_P2, NTT_P2_INV_NEG);
        }
    } else {
        sc.ntt_b.fill(0);
        for (dst, &d) in sc.ntt_b[..b.len() * 2]
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(b)
        {
            dst[0] = (d as u32) as u64;
            dst[1] = d >> 32;
        }
        ntt_dif_r4(&mut sc.ntt_b, NTT_P2, &sc.tw2_fwd);
        for (x, &y) in sc.ntt_a2.iter_mut().zip(&sc.ntt_b) {
            *x = mont_mul_lazy(*x, y, NTT_P2, NTT_P2_INV_NEG);
        }
    }
    ntt_dit_inv_r4(&mut sc.ntt_a2, NTT_P2, &sc.tw2_inv);

    // Garner CRT + base-2^32 carry propagation directly into `u64` limbs.
    let inv_pre = shoup_pre(NTT_INV_P1_MOD_P2, NTT_P2);
    out.clear();
    out.reserve(a.len() + b.len() + 2);
    let mut carry: u128 = 0;
    for (c1, c2) in sc.ntt_a1[..need]
        .as_chunks::<2>()
        .0
        .iter()
        .zip(sc.ntt_a2[..need].as_chunks::<2>().0.iter())
    {
        let r1_0 = c1[0];
        let r2_0 = c2[0];
        let diff0 = if r2_0 >= r1_0 {
            r2_0 - r1_0
        } else {
            r2_0 + NTT_P2 - r1_0
        };
        let mut k0 = shoup_mul(diff0, NTT_INV_P1_MOD_P2, inv_pre, NTT_P2);
        if k0 >= NTT_P2 {
            k0 -= NTT_P2;
        }
        let v0 = (r1_0 as u128) + (k0 as u128) * (NTT_P1 as u128) + carry;
        let lo = v0 as u32;
        carry = v0 >> 32;

        let r1_1 = c1[1];
        let r2_1 = c2[1];
        let diff1 = if r2_1 >= r1_1 {
            r2_1 - r1_1
        } else {
            r2_1 + NTT_P2 - r1_1
        };
        let mut k1 = shoup_mul(diff1, NTT_INV_P1_MOD_P2, inv_pre, NTT_P2);
        if k1 >= NTT_P2 {
            k1 -= NTT_P2;
        }
        let v1 = (r1_1 as u128) + (k1 as u128) * (NTT_P1 as u128) + carry;
        let hi = v1 as u32;
        carry = v1 >> 32;

        out.push((lo as u64) | ((hi as u64) << 32));
    }
    while carry != 0 {
        out.push(carry as u64);
        carry >>= 64;
    }
    let len = trim_limbs_len(out);
    out.truncate(len);
}

/// Square `src` limbs into `dst` using schoolbook -> Karatsuba -> Radix-4 NTT.
fn sqr_limbs_into(sc: &mut BigMulScratch, src: &[u64], dst: &mut Vec<u64>) {
    let n = trim_limbs_len(src);
    if n == 0 {
        dst.clear();
        return;
    }
    let src = &src[..n];
    let ntt_len = (n * 4).next_power_of_two();
    if n >= NTT_SQR_CUTOFF && ntt_len <= NTT_MAX_TRANSFORM_LEN {
        mul_ntt_into_limbs(sc, src, src, true, dst);
        return;
    }
    dst.clear();
    dst.resize(2 * n, 0);
    if n <= KARATSUBA_SQR_CUTOFF {
        sqr_schoolbook(dst, src);
    } else {
        let wl = karatsuba_work_len(n);
        sc.u64_work.clear();
        sc.u64_work.resize(wl, 0);
        sqr_karatsuba_rec(dst, src, &mut sc.u64_work);
    }
    let len = trim_limbs_len(dst);
    dst.truncate(len);
}

/// Multiply `a` and `b` limbs into `dst` using schoolbook -> Karatsuba -> Radix-4 NTT.
fn mul_limbs_into(sc: &mut BigMulScratch, a: &[u64], b: &[u64], dst: &mut Vec<u64>) {
    let al = trim_limbs_len(a);
    let bl = trim_limbs_len(b);
    if al == 0 || bl == 0 {
        dst.clear();
        return;
    }
    let a = &a[..al];
    let b = &b[..bl];
    let (min_n, max_n) = if al <= bl { (al, bl) } else { (bl, al) };
    let ntt_len = ((al + bl) * 2).next_power_of_two();
    if min_n >= NTT_MUL_CUTOFF && max_n < 4 * min_n && ntt_len <= NTT_MAX_TRANSFORM_LEN {
        mul_ntt_into_limbs(sc, a, b, false, dst);
        return;
    }
    dst.clear();
    dst.resize(al + bl, 0);
    if min_n <= KARATSUBA_MUL_CUTOFF {
        mul_schoolbook(dst, a, b);
    } else {
        let wl = karatsuba_work_len(max_n);
        sc.u64_work.clear();
        sc.u64_work.resize(wl, 0);
        mul_karatsuba_rec(dst, a, b, &mut sc.u64_work);
    }
    let len = trim_limbs_len(dst);
    dst.truncate(len);
}

/// Zero-allocation Knuth Algorithm D remainder `u[..na] = u[..na] % d[..nb]` in-place.
///
/// Caller guarantees `2 <= nb <= na`, `u.len() > na` (extra top limb `u[na]` available),
/// `d.len() >= nb`, and `d[nb - 1] != 0`. Uses stack `d_norm` for `nb <= 16`.
/// Returns normalized limb length of the remainder stored in `u[..nb]`.
fn limbs_rem_in_place_small(u: &mut [u64], na: usize, d_src: &[u64]) -> usize {
    let nb = d_src.len();
    debug_assert!((2..=16).contains(&nb) && na >= nb && u.len() > na);
    let mut d = [0u64; 16];
    let shift = d_src[nb - 1].leading_zeros();
    if shift != 0 {
        let rsh = 64 - shift;
        let mut prev = 0u64;
        for (dst, &v) in d[..nb].iter_mut().zip(d_src) {
            *dst = (v << shift) | prev;
            prev = v >> rsh;
        }
        let mut uprev = 0u64;
        for slot in &mut u[..na] {
            let v = *slot;
            *slot = (v << shift) | uprev;
            uprev = v >> rsh;
        }
        u[na] = uprev;
    } else {
        d[..nb].copy_from_slice(d_src);
        u[na] = 0;
    }

    let d1 = d[nb - 1];
    let d0 = d[nb - 2];
    let v_inv = ((((!d1) as u128) << 64) | (u64::MAX as u128)) / (d1 as u128);
    let v_inv = v_inv as u64;

    for j in (0..=(na - nb)).rev() {
        let u2 = u[j + nb];
        let u1 = u[j + nb - 1];
        let u0 = u[j + nb - 2];
        let (mut qhat, mut rhat, mut rhat_ovf) = if u2 >= d1 {
            let (r, ovf) = u1.overflowing_add(d1);
            (u64::MAX, r, ovf)
        } else {
            let (q, r) = div_rem_2by1_preinv(u2, u1, d1, v_inv);
            (q, r, false)
        };
        while !rhat_ovf && (qhat as u128) * (d0 as u128) > (((rhat as u128) << 64) | (u0 as u128)) {
            qhat -= 1;
            let (nr, ovf) = rhat.overflowing_add(d1);
            rhat = nr;
            rhat_ovf = ovf;
        }
        if qhat == 0 {
            continue;
        }
        let q128 = qhat as u128;
        let mut borrow: u64 = 0;
        for i in 0..nb {
            let p = (d[i] as u128) * q128 + (borrow as u128);
            let (diff, b) = u[j + i].overflowing_sub(p as u64);
            u[j + i] = diff;
            borrow = ((p >> 64) as u64) + u64::from(b);
        }
        let (top_diff, underflow) = u[j + nb].overflowing_sub(borrow);
        u[j + nb] = top_diff;
        if underflow {
            let mut carry = 0u64;
            for i in 0..nb {
                let (s1, o1) = u[j + i].overflowing_add(d[i]);
                let (s2, o2) = s1.overflowing_add(carry);
                u[j + i] = s2;
                carry = u64::from(o1) + u64::from(o2);
            }
            u[j + nb] = u[j + nb].wrapping_add(carry);
        }
    }

    if shift != 0 {
        let lsh = 64 - shift;
        for i in 0..nb - 1 {
            u[i] = (u[i] >> shift) | (u[i + 1] << lsh);
        }
        u[nb - 1] >>= shift;
    }
    trim_limbs_len(&u[..nb])
}

/// Fast `Big × Big` squaring (`a * a`) using upper-triangle schoolbook (`7..=48` limbs),
/// single-scratch Karatsuba (`49..1024` limbs), and 2-prime 62-bit Radix-4 NTT (`>= 1024` limbs).
#[inline]
pub fn sqr_big_ref(a: &BigUint) -> BigUint {
    let ia = a.iter_u64_digits();
    let na = ia.len();
    if na <= 6 {
        return a * a;
    }
    if na <= 16 {
        let mut abuf = [0u64; 16];
        for (dst, d) in abuf[..na].iter_mut().zip(ia) {
            *dst = d;
        }
        let mut out = [0u64; 32];
        sqr_schoolbook(&mut out[..2 * na], &abuf[..na]);
        return limbs_to_biguint_small::<64>(&out[..2 * na]);
    }
    if na <= 32 {
        let mut abuf = [0u64; 32];
        for (dst, d) in abuf[..na].iter_mut().zip(ia) {
            *dst = d;
        }
        let mut out = [0u64; 64];
        sqr_schoolbook(&mut out[..2 * na], &abuf[..na]);
        return limbs_to_biguint_small::<128>(&out[..2 * na]);
    }
    if na <= 64 {
        let mut abuf = [0u64; 64];
        for (dst, d) in abuf[..na].iter_mut().zip(ia) {
            *dst = d;
        }
        let mut out = [0u64; 128];
        if na <= KARATSUBA_SQR_CUTOFF {
            sqr_schoolbook(&mut out[..2 * na], &abuf[..na]);
        } else {
            let mut work = [0u64; 512];
            sqr_karatsuba_rec(&mut out[..2 * na], &abuf[..na], &mut work);
        }
        return limbs_to_biguint_small::<256>(&out[..2 * na]);
    }
    with_mul_scratch(|sc| {
        sc.u64_a.clear();
        sc.u64_a.extend(ia);
        let a_s = std::mem::take(&mut sc.u64_a);
        let mut out = std::mem::take(&mut sc.u64_out);
        sqr_limbs_into(sc, &a_s, &mut out);
        let res = limbs_to_biguint_with_pack(&out, &mut sc.u32_pack);
        sc.u64_a = a_s;
        sc.u64_out = out;
        res
    })
}

/// Scoped to a single evaluator. An arena index identifies an immutable
/// integer only until the next collection. Drop all keys before recycling
/// handles, including when an evaluation returns to its caller.
#[derive(Default)]
pub struct SparseFactors(Option<Box<SparseRows>>);

#[derive(Default)]
struct SparseRows {
    // Each gap counts the zero limbs before the next nonzero row. Two
    // factors with at most 512 gaps each need at most 2 KiB of gap data.
    rows: [(Option<u32>, Vec<u16>); 2],
    next: usize,
}

impl SparseFactors {
    #[inline]
    pub fn invalidate(&mut self) {
        if let Some(cache) = self.0.as_mut() {
            for (key, _) in &mut cache.rows {
                *key = None;
            }
        }
    }

    pub fn mul_refs(&mut self, a: &BigUint, b: &BigUint, i: u32, j: u32) -> BigUint {
        mul_big_inner(a, b, Some((self, i, j)))
    }

    #[cfg(test)]
    pub(super) fn mul(&mut self, values: &[BigUint], i: u32, j: u32) -> BigUint {
        mul_big_inner(&values[i as usize], &values[j as usize], Some((self, i, j)))
    }
}

/// Accumulate a sparse product in the digit format consumed by
/// BigUint::from_slice. Each pair stores a little-endian base-2^64 limb.
/// This avoids a second full-size output buffer and packing pass even
/// when only a few of the multiplier's limbs are nonzero.
fn mul_sparse_packed(
    x: &[u64],
    y: &BigUint,
    pack: &mut Vec<u32>,
    cache: Option<(&mut SparseFactors, u32)>,
) -> BigUint {
    #[inline(always)]
    fn step(dst: &mut [u32; 2], v: u64, m: u64, carry: u64) -> u64 {
        let acc = dst[0] as u64 | ((dst[1] as u64) << 32);
        let p = v as u128 * m as u128 + acc as u128 + carry as u128;
        *dst = [p as u32, (p >> 32) as u32];
        (p >> 64) as u64
    }

    #[inline(always)]
    fn add_row(out: &mut [[u32; 2]], x: &[u64], j: usize, m: u64) {
        let (row, tail) = out[j..].split_at_mut(x.len());
        let mut carry = 0u64;
        let (rows, rem) = row.as_chunks_mut::<4>();
        let (xs, xrem) = x.as_chunks::<4>();
        for (dst, src) in rows.iter_mut().zip(xs) {
            carry = step(&mut dst[0], src[0], m, carry);
            carry = step(&mut dst[1], src[1], m, carry);
            carry = step(&mut dst[2], src[2], m, carry);
            carry = step(&mut dst[3], src[3], m, carry);
        }
        for (dst, &v) in rem.iter_mut().zip(xrem) {
            carry = step(dst, v, m, carry);
        }
        // Earlier rows end strictly before j + x.len(). This limb is
        // still zero, so the final carry needs no propagation.
        tail[0] = [carry as u32, (carry >> 32) as u32];
    }

    let mut digits = y.iter_u64_digits();
    let n = digits.len();
    pack.clear();
    pack.resize(2 * (x.len() + n), 0);
    let (out, _) = pack.as_chunks_mut::<2>();
    if let Some((cache, id)) = cache {
        let cache = cache.0.get_or_insert_with(Box::default);
        for (key, gaps) in &cache.rows {
            if *key == Some(id) {
                let mut next = 0;
                for &gap in gaps {
                    let j = next + gap as usize;
                    let m = digits.nth(gap as usize).expect("cached sparse row");
                    add_row(out, x, j, m);
                    next = j + 1;
                }
                return BigUint::from_slice(pack);
            }
        }
        let (key, gaps) = &mut cache.rows[cache.next];
        cache.next ^= 1;
        *key = None;
        gaps.clear();
        let limit = (n / 8).min(512);
        let mut next = 0;
        let mut complete = true;
        for (j, m) in digits.enumerate() {
            if m != 0 {
                add_row(out, x, j, m);
                // Sampling is only a hint. Never publish an incomplete list.
                if gaps.len() < limit && j - next <= u16::MAX as usize {
                    gaps.push((j - next) as u16);
                    next = j + 1;
                } else {
                    complete = false;
                }
            }
        }
        if complete {
            *key = Some(id);
        }
    } else {
        for (j, m) in digits.enumerate() {
            if m != 0 {
                add_row(out, x, j, m);
            }
        }
    }
    BigUint::from_slice(pack)
}

/// Fast `Big × Big` multiplication (`a * b`) with:
/// - squaring fast path when `std::ptr::eq(a, b)`,
/// - sparse-aware zero-skipping streaming `u64`-limb schoolbook for unbalanced sparse operands
///   (e.g. `gf3-matrix-product`: ~5× faster than `num-bigint::mac3`),
/// - single-scratch Karatsuba (`33..=512` limbs),
/// - exact 2-prime 62-bit Radix-4 Shoup+Montgomery NTT (`>= 1536` limbs, up to 3×+ faster).
#[inline]
pub fn mul_big_ref(a: &BigUint, b: &BigUint) -> BigUint {
    mul_big_inner(a, b, None)
}

#[inline]
fn mul_big_inner(
    a: &BigUint,
    b: &BigUint,
    cache: Option<(&mut SparseFactors, u32, u32)>,
) -> BigUint {
    if std::ptr::eq(a, b) {
        return sqr_big_ref(a);
    }
    let mut ia = a.iter_u64_digits();
    let mut ib = b.iter_u64_digits();
    let na = ia.len();
    let nb = ib.len();
    if na == 0 || nb == 0 {
        return BigUint::ZERO;
    }
    if na == 1 {
        let av = ia.next().unwrap();
        return mul_big_small_ref(b, av);
    }
    if nb == 1 {
        let bv = ib.next().unwrap();
        return mul_big_small_ref(a, bv);
    }

    let (min_n, max_n) = if na <= nb { (na, nb) } else { (nb, na) };

    // Fast O(1) sparsity probe on long operand for unbalanced multiplies (e.g. bit-packed matrices).
    // If >= 25% of sampled limbs in the long operand are zero, stream long operand skipping zeros!
    if min_n <= 128 && max_n >= 64 {
        let (short_big, long_big) = if na <= nb { (a, b) } else { (b, a) };
        let step = (max_n / 16).max(1);
        let zeros = long_big
            .iter_u64_digits()
            .step_by(step)
            .take(16)
            .filter(|&d| d == 0)
            .count();
        if zeros >= 4 {
            let mut xbuf = [0u64; 128];
            for (dst, d) in xbuf[..min_n].iter_mut().zip(short_big.iter_u64_digits()) {
                *dst = d;
            }
            let x = &xbuf[..min_n];
            let rows = cache
                .filter(|_| zeros >= 14 && max_n >= 256)
                .map(|(cache, i, j)| (cache, if na <= nb { j } else { i }));
            return with_mul_scratch(|sc| mul_sparse_packed(x, long_big, &mut sc.u32_pack, rows));
        }
        if min_n <= KARATSUBA_MUL_CUTOFF {
            return a * b;
        }
    }

    // Large balanced 2-prime Radix-4 NTT path.
    let ntt_len = ((na + nb) * 2).next_power_of_two();
    if min_n >= NTT_MUL_CUTOFF && max_n < 4 * min_n && ntt_len <= NTT_MAX_TRANSFORM_LEN {
        return with_mul_scratch(|sc| {
            sc.u64_a.clear();
            sc.u64_a.extend(ia);
            sc.u64_b.clear();
            sc.u64_b.extend(ib);
            let a_s = std::mem::take(&mut sc.u64_a);
            let b_s = std::mem::take(&mut sc.u64_b);
            let mut out = std::mem::take(&mut sc.u64_out);
            mul_ntt_into_limbs(sc, &a_s, &b_s, false, &mut out);
            let res = limbs_to_biguint_with_pack(&out, &mut sc.u32_pack);
            sc.u64_a = a_s;
            sc.u64_b = b_s;
            sc.u64_out = out;
            res
        });
    }

    // Medium balanced single-scratch Karatsuba (`33..=512` limbs beats num-bigint by ~1.10-1.18x).
    if min_n > KARATSUBA_MUL_CUTOFF && min_n <= 512 && max_n <= 1024 {
        return with_mul_scratch(|sc| {
            sc.u64_a.clear();
            sc.u64_a.extend(ia);
            sc.u64_b.clear();
            sc.u64_b.extend(ib);
            let out_len = na + nb;
            let wl = karatsuba_work_len(max_n);
            sc.u64_out.clear();
            sc.u64_out.resize(out_len, 0);
            sc.u64_work.clear();
            sc.u64_work.resize(wl, 0);
            let sc_ref = &mut *sc;
            mul_karatsuba_rec(
                &mut sc_ref.u64_out[..out_len],
                &sc_ref.u64_a,
                &sc_ref.u64_b,
                &mut sc_ref.u64_work,
            );
            limbs_to_biguint_with_pack(&sc_ref.u64_out[..out_len], &mut sc_ref.u32_pack)
        });
    }

    a * b
}

/// Fast `Big × u64` multiplication (`b * a`), using a zero-clone stack `u64`-limb pass
/// for `<= 16` limbs (~1.4x-1.8x faster than `num-bigint`'s clone+scalar_mul).
#[inline]
pub fn mul_big_small_ref(b: &BigUint, a: u64) -> BigUint {
    if a == 0 {
        return BigUint::ZERO;
    }
    if a == 1 {
        return b.clone();
    }
    if a.is_power_of_two() {
        let shift = a.trailing_zeros();
        if let Some(bv) = big_to_u128(b) {
            if bv.leading_zeros() >= shift {
                return BigUint::from(bv << shift);
            }
        }
        return b << (shift as usize);
    }
    let mut it = b.iter_u64_digits();
    let nb = it.len();
    if nb == 0 {
        return BigUint::ZERO;
    }
    if nb == 1 {
        let lo = it.next().unwrap();
        return BigUint::from((lo as u128) * (a as u128));
    }
    if nb == 2 {
        let lo = it.next().unwrap() as u128;
        let hi = it.next().unwrap() as u128;
        let bv = lo | (hi << 64);
        if let Some(p) = bv.checked_mul(a as u128) {
            return BigUint::from(p);
        }
        let m128 = a as u128;
        let p0 = lo * m128;
        let p1 = hi * m128 + (p0 >> 64);
        let r0 = p0 as u64;
        let r1 = p1 as u64;
        let r2 = (p1 >> 64) as u64;
        return limbs_to_biguint_small::<6>(&[r0, r1, r2]);
    }
    if nb <= 16 {
        let mut buf = [0u32; 34];
        let m128 = a as u128;
        let mut carry = 0u64;
        let mut idx = 0usize;
        for d in it {
            let p = (d as u128) * m128 + (carry as u128);
            let lo = p as u64;
            carry = (p >> 64) as u64;
            buf[idx] = lo as u32;
            buf[idx + 1] = (lo >> 32) as u32;
            idx += 2;
        }
        if carry != 0 {
            buf[idx] = carry as u32;
            buf[idx + 1] = (carry >> 32) as u32;
            idx += if (carry >> 32) == 0 { 1 } else { 2 };
        } else if buf[idx - 1] == 0 {
            idx -= 1;
        }
        return BigUint::from_slice(&buf[..idx]);
    }
    b * a
}

/// Left-to-right `u128 -> stack [u64; 18] -> Vec<u64>` binary exponentiation for `base_u64 >= 3`,
/// `exp >= 2`, followed by a left shift of `shift` bits.
///
/// Left-to-right (MSB-first) ensures every `1`-bit multiplies by the single-limb `base_u64`
/// (`O(n)` scalar mul) instead of a full `Big × Big` multiply, while squarings automatically
/// dispatch through schoolbook -> Karatsuba -> Radix-4 NTT.
fn pow_odd_u64_shifted(base_u64: u64, exp: u32, shift: usize) -> Option<BigUint> {
    let shift_u64 = shift as u64;
    if shift_u64 >= MAX_NAT_RESULT_BITS {
        return None;
    }
    let max_unshifted_bits = MAX_NAT_RESULT_BITS - shift_u64;
    let top_bit = 31 - exp.leading_zeros();
    let mut acc128: u128 = base_u64 as u128;
    let mut bit = top_bit;
    let base128 = base_u64 as u128;

    while bit > 0 {
        bit -= 1;
        let Some(sq) = acc128.checked_mul(acc128) else {
            return pow_odd_u64_finish_limbs(base_u64, exp, acc128, bit + 1, false, shift);
        };
        if (exp >> bit) & 1 == 1 {
            match sq.checked_mul(base128) {
                Some(v) => acc128 = v,
                None => {
                    return pow_odd_u64_finish_limbs(base_u64, exp, sq, bit, true, shift);
                }
            }
        } else {
            acc128 = sq;
        }
    }

    let acc_bits = (128 - acc128.leading_zeros()) as u64;
    if acc_bits > max_unshifted_bits {
        return None;
    }
    Some(if shift == 0 {
        BigUint::from(acc128)
    } else if shift < 128 && (acc128.leading_zeros() as usize) >= shift {
        BigUint::from(acc128 << shift)
    } else {
        BigUint::from(acc128) << shift
    })
}

/// Inline 2-limb squaring `out[..4] = a[..2]^2`, returning normalized limb length (3 or 4).
#[inline(always)]
fn sqr_2_limbs(out: &mut [u64], a0: u64, a1: u64) -> usize {
    let p00 = (a0 as u128) * (a0 as u128);
    let p01 = (a0 as u128) * (a1 as u128);
    let p11 = (a1 as u128) * (a1 as u128);
    let (dbl_lo, dbl_c) = (p01 as u64).overflowing_add(p01 as u64);
    let (r1, c1) = dbl_lo.overflowing_add((p00 >> 64) as u64);
    let p01_hi = p01 >> 64;
    let hi = p11 + p01_hi + p01_hi + (u64::from(dbl_c) as u128) + (u64::from(c1) as u128);
    out[0] = p00 as u64;
    out[1] = r1;
    out[2] = hi as u64;
    let r3 = (hi >> 64) as u64;
    out[3] = r3;
    if r3 != 0 {
        4
    } else {
        3
    }
}

/// Finish left-to-right `base_u64 ^ exp` starting from `seed` (`u128`) with `rem_bits` bits left
/// (and optional pending `mul_first` by `base_u64`), staying on the stack for `<= 1024`-bit results.
fn pow_odd_u64_finish_limbs(
    base_u64: u64,
    exp: u32,
    seed: u128,
    mut rem_bits: u32,
    mul_first: bool,
    shift: usize,
) -> Option<BigUint> {
    let shift_u64 = shift as u64;
    if shift_u64 >= MAX_NAT_RESULT_BITS {
        return None;
    }
    let max_unshifted_bits = MAX_NAT_RESULT_BITS - shift_u64;
    let max_limbs = (max_unshifted_bits as usize).div_ceil(64);
    let base_bits = (64 - base_u64.leading_zeros()) as u64;
    let est_bits = base_bits.saturating_mul(exp as u64);

    // Compact zero-allocation stack path for `<= 384`-bit results (<= 6 u64 limbs).
    if est_bits <= 384 {
        let mut a = [0u64; 8];
        let mut b = [0u64; 8];
        a[0] = seed as u64;
        a[1] = (seed >> 64) as u64;
        let mut len = if a[1] != 0 { 2 } else { 1 };
        if mul_first {
            len = mul_u64_add_u64_in_place(&mut a, len, base_u64, 0);
        }
        while rem_bits > 0 {
            rem_bits -= 1;
            if len == 2 {
                len = sqr_2_limbs(&mut b, a[0], a[1]);
            } else {
                b[..2 * len].fill(0);
                sqr_schoolbook(&mut b[..2 * len], &a[..len]);
                len = trim_limbs_len(&b[..2 * len]);
            }
            if (exp >> rem_bits) & 1 == 1 {
                len = mul_u64_add_u64_in_place(&mut b, len, base_u64, 0);
            }
            std::mem::swap(&mut a, &mut b);
        }
        let res = limbs_to_biguint_small::<16>(&a[..len]);
        if res.bits() > max_unshifted_bits {
            return None;
        }
        return Some(if shift == 0 { res } else { res << shift });
    }

    // Zero-allocation stack path for `385..=1024`-bit results (<= 16 u64 limbs).
    if est_bits <= 1024 {
        let mut a = [0u64; 18];
        let mut b = [0u64; 18];
        a[0] = seed as u64;
        a[1] = (seed >> 64) as u64;
        let mut len = if a[1] != 0 { 2 } else { 1 };
        if mul_first {
            len = mul_u64_add_u64_in_place(&mut a, len, base_u64, 0);
        }
        while rem_bits > 0 {
            rem_bits -= 1;
            if len == 2 {
                len = sqr_2_limbs(&mut b, a[0], a[1]);
            } else {
                b[..2 * len].fill(0);
                sqr_schoolbook(&mut b[..2 * len], &a[..len]);
                len = trim_limbs_len(&b[..2 * len]);
            }
            if (exp >> rem_bits) & 1 == 1 {
                len = mul_u64_add_u64_in_place(&mut b, len, base_u64, 0);
            }
            std::mem::swap(&mut a, &mut b);
        }
        let res = limbs_to_biguint_small::<36>(&a[..len]);
        if res.bits() > max_unshifted_bits {
            return None;
        }
        return Some(if shift == 0 { res } else { res << shift });
    }

    let res = with_mul_scratch(|sc| -> Option<BigUint> {
        let mut acc = if (seed >> 64) != 0 {
            vec![seed as u64, (seed >> 64) as u64]
        } else {
            vec![seed as u64]
        };
        if mul_first {
            mul_u64_vec_in_place(&mut acc, base_u64);
        }
        if acc.len() > max_limbs || limbs_bit_len(&acc) > max_unshifted_bits {
            return None;
        }
        let mut tmp = Vec::new();
        while rem_bits > 0 {
            let cur_bits = limbs_bit_len(&acc);
            // Exact mathematical lower bound: after `rem_bits` remaining squarings,
            // `acc^(2^rem_bits) >= 2^((cur_bits - 1) * 2^rem_bits)` has at least
            // `(cur_bits - 1) * 2^rem_bits + 1` bits, so `lb >= max_unshifted_bits`
            // guarantees exceeding `MAX_NAT_RESULT_BITS`.
            if acc.len().saturating_mul(2).saturating_sub(1) > max_limbs
                || rem_bits >= 64
                || cur_bits
                    .saturating_sub(1)
                    .checked_mul(1u64 << rem_bits)
                    .is_none_or(|lb| lb >= max_unshifted_bits)
            {
                return None;
            }
            rem_bits -= 1;
            sqr_limbs_into(sc, &acc, &mut tmp);
            std::mem::swap(&mut acc, &mut tmp);
            if acc.len() > max_limbs || limbs_bit_len(&acc) > max_unshifted_bits {
                return None;
            }
            if (exp >> rem_bits) & 1 == 1 {
                if limbs_bit_len(&acc)
                    .saturating_add(base_bits)
                    .saturating_sub(1)
                    > max_unshifted_bits
                {
                    return None;
                }
                mul_u64_vec_in_place(&mut acc, base_u64);
                if acc.len() > max_limbs || limbs_bit_len(&acc) > max_unshifted_bits {
                    return None;
                }
            }
        }
        Some(limbs_to_biguint_with_pack(&acc, &mut sc.u32_pack))
    })?;
    if res.bits() > max_unshifted_bits {
        return None;
    }
    Some(if shift == 0 { res } else { res << shift })
}

/// Fast `Big ^ e` (`e: u32`) using squaring fast path, power-of-two shift extraction,
/// and left-to-right limb-native binary exponentiation.
/// Returns `None` if the result would exceed [`MAX_NAT_RESULT_BITS`] (DoS / OOM protection).
pub fn pow_big_u32_ref(a: &BigUint, e: u32) -> Option<BigUint> {
    if e == 0 || a.is_one() {
        return Some(BigUint::ONE);
    }
    if a.is_zero() {
        return Some(BigUint::ZERO);
    }
    if e == 1 {
        return Some(a.clone());
    }
    let bits = a.bits();
    let tz = a.trailing_zeros().unwrap_or(0);
    let is_pow2 = tz == bits - 1;
    if pow_result_exceeds_bit_cap(bits, e, is_pow2) {
        return None;
    }
    if e == 2 {
        return Some(sqr_big_ref(a));
    }
    if is_pow2 {
        let shift = (bits - 1)
            .checked_mul(e as u64)
            .filter(|&s| s < MAX_NAT_RESULT_BITS)
            .and_then(|s| usize::try_from(s).ok())?;
        return Some(BigUint::ONE << shift);
    }
    let total_shift = if tz == 0 {
        0usize
    } else {
        tz.checked_mul(e as u64)
            .filter(|&s| s < MAX_NAT_RESULT_BITS)
            .and_then(|s| usize::try_from(s).ok())?
    };
    let odd_owned;
    let base_ref = if tz == 0 {
        a
    } else {
        odd_owned = a >> (tz as usize);
        &odd_owned
    };
    if let Some(u) = base_ref.to_u64() {
        return pow_odd_u64_shifted(u, e, total_shift);
    }

    let max_limbs = (MAX_NAT_RESULT_BITS as usize).div_ceil(64);
    let res = with_mul_scratch(|sc| -> Option<BigUint> {
        let base_limbs: Vec<u64> = base_ref.iter_u64_digits().collect();
        let mut acc = base_limbs.clone();
        let mut tmp = Vec::new();
        let mut bit = 31 - e.leading_zeros();
        while bit > 0 {
            bit -= 1;
            if acc.len().saturating_mul(2) > max_limbs + 1 {
                return None;
            }
            sqr_limbs_into(sc, &acc, &mut tmp);
            std::mem::swap(&mut acc, &mut tmp);
            if (e >> bit) & 1 == 1 {
                if acc.len().saturating_add(base_limbs.len()) > max_limbs + 1 {
                    return None;
                }
                mul_limbs_into(sc, &acc, &base_limbs, &mut tmp);
                std::mem::swap(&mut acc, &mut tmp);
            }
        }
        Some(limbs_to_biguint_with_pack(&acc, &mut sc.u32_pack))
    })?;
    let shifted = if total_shift == 0 {
        res
    } else {
        if res
            .bits()
            .checked_add(total_shift as u64)
            .is_none_or(|b| b > MAX_NAT_RESULT_BITS)
        {
            return None;
        }
        res << total_shift
    };
    (shifted.bits() <= MAX_NAT_RESULT_BITS).then_some(shifted)
}

/// Compute `dst = u * cu - v * cv` in a single fused pass over little-endian `u64` limbs
/// with zero heap allocation (caller guarantees `u * cu >= v * cv`).
/// Returns the normalized limb length of `dst`.
#[inline]
fn limbs_lincomb_sub(dst: &mut [u64], u: &[u64], cu: u64, v: &[u64], cv: u64) -> usize {
    let max_len = u.len().max(v.len());
    let mut c_pos: u64 = 0;
    let mut c_neg: u64 = 0;
    let mut borrow: u64 = 0;

    for (i, slot) in dst.iter_mut().enumerate().take(max_len) {
        let ui = *u.get(i).unwrap_or(&0) as u128;
        let vi = *v.get(i).unwrap_or(&0) as u128;
        let p = ui * (cu as u128) + (c_pos as u128);
        let q = vi * (cv as u128) + (c_neg as u128);
        let p_lo = p as u64;
        let q_lo = q as u64;
        c_pos = (p >> 64) as u64;
        c_neg = (q >> 64) as u64;

        let (d1, b1) = p_lo.overflowing_sub(q_lo);
        let (d2, b2) = d1.overflowing_sub(borrow);
        *slot = d2;
        borrow = (b1 as u64) + (b2 as u64);
    }

    let mut len = max_len;
    let top = c_pos - c_neg - borrow;
    if top != 0 {
        dst[max_len] = top;
        len = max_len + 1;
    }
    while len > 0 && dst[len - 1] == 0 {
        len -= 1;
    }
    len
}

#[inline(always)]
fn limbs_bit_len(limbs: &[u64]) -> u64 {
    match limbs.last() {
        None => 0,
        Some(&top) => ((limbs.len() - 1) as u64) * 64 + (64 - top.leading_zeros()) as u64,
    }
}

#[inline(always)]
fn limbs_shr_to_u64(limbs: &[u64], s: u64) -> u64 {
    let word = (s / 64) as usize;
    let bit = (s % 64) as u32;
    let lo = *limbs.get(word).unwrap_or(&0);
    if bit == 0 {
        lo
    } else {
        let hi = *limbs.get(word + 1).unwrap_or(&0);
        (lo >> bit) | (hi << (64 - bit))
    }
}

fn limbs_to_biguint(limbs: &[u64]) -> BigUint {
    let len = trim_limbs_len(limbs);
    if len <= 128 {
        limbs_to_biguint_small::<256>(&limbs[..len])
    } else {
        with_mul_scratch(|sc| limbs_to_biguint_with_pack(&limbs[..len], &mut sc.u32_pack))
    }
}

fn limbs_to_natval(limbs: &[u64]) -> NatVal {
    match limbs {
        [] => NatVal::ZERO,
        [d0] => NatVal::Small(*d0),
        [d0, d1] => NatVal::Big(BigUint::from((*d0 as u128) | ((*d1 as u128) << 64))),
        _ => NatVal::Big(limbs_to_biguint(limbs)),
    }
}

/// Core in-place Lehmer GCD over pre-allocated limb slices (stack `[u64; 9]` for `<= 512`-bit
/// inputs, zero heap allocation inside the entire loop!).
/// Caller guarantees `x[..x_len] >= y[..y_len] > 0`, normalized (top limb non-zero).
fn gcd_limbs_in_place<'a>(
    mut x: &'a mut [u64],
    mut x_len: usize,
    mut y: &'a mut [u64],
    mut y_len: usize,
    mut t1: &'a mut [u64],
    mut t2: &'a mut [u64],
) -> NatVal {
    loop {
        if y_len == 0 {
            return limbs_to_natval(&x[..x_len]);
        }
        if y_len == 1 {
            let yu = y[0];
            return NatVal::Small(gcd_u64(yu, limbs_rem_u64(&x[..x_len], yu)));
        }
        if x_len <= 2 && y_len <= 2 {
            let xu = (x[0] as u128) | ((x[1] as u128) << 64);
            let yu = (y[0] as u128) | ((y[1] as u128) << 64);
            return NatVal::from_u128(gcd_u128(xu, yu));
        }

        let x_bits = limbs_bit_len(&x[..x_len]);
        let y_bits = limbs_bit_len(&y[..y_len]);

        // Unbalanced sizes: 1 exact Euclidean reduction shrinks x_bits - y_bits immediately.
        if x_bits - y_bits >= 32 {
            let r_len = if x_len <= 16 && y_len >= 2 {
                t1[..x_len].copy_from_slice(&x[..x_len]);
                limbs_rem_in_place_small(t1, x_len, &y[..y_len])
            } else {
                let rem = limbs_to_biguint(&x[..x_len]) % limbs_to_biguint(&y[..y_len]);
                let mut len = 0usize;
                for d in rem.iter_u64_digits() {
                    t1[len] = d;
                    len += 1;
                }
                len
            };
            std::mem::swap(&mut x, &mut y);
            x_len = y_len;
            std::mem::swap(&mut y, &mut t1);
            y_len = r_len;
            continue;
        }

        // 63-bit Lehmer co-factor loop with single-division certification:
        //   even == true  => X_cur = ca*x - cb*y, Y_cur = cd*y - cc*x
        //   even == false => X_cur = cb*y - ca*x, Y_cur = cc*x - cd*y
        let shift = x_bits - 63;
        let mut xh = limbs_shr_to_u64(&x[..x_len], shift);
        let mut yh = limbs_shr_to_u64(&y[..y_len], shift);

        let mut ca: u64 = 1;
        let mut cb: u64 = 0;
        let mut cc: u64 = 0;
        let mut cd: u64 = 1;
        let mut even = true;

        loop {
            let q = if even {
                if yh <= cc || xh < cb {
                    break;
                }
                let q = (xh - cb) / (yh + cd);
                let denom_hi = yh - cc;
                if (xh + ca) - q * denom_hi >= denom_hi {
                    break;
                }
                q
            } else {
                if yh <= cd || xh < ca {
                    break;
                }
                let q = (xh - ca) / (yh + cc);
                let denom_hi = yh - cd;
                if (xh + cb) - q * denom_hi >= denom_hi {
                    break;
                }
                q
            };

            let next_c = ca + q * cc;
            let next_d = cb + q * cd;
            ca = cc;
            cb = cd;
            cc = next_c;
            cd = next_d;

            let next_yh = xh - q * yh;
            xh = yh;
            yh = next_yh;
            even = !even;
        }

        if cb == 0 {
            // No Lehmer step certified; fall back to 1 exact Euclidean reduction.
            let r_len = if x_len <= 16 && y_len >= 2 {
                t1[..x_len].copy_from_slice(&x[..x_len]);
                limbs_rem_in_place_small(t1, x_len, &y[..y_len])
            } else {
                let rem = limbs_to_biguint(&x[..x_len]) % limbs_to_biguint(&y[..y_len]);
                let mut len = 0usize;
                for d in rem.iter_u64_digits() {
                    t1[len] = d;
                    len += 1;
                }
                len
            };
            std::mem::swap(&mut x, &mut y);
            x_len = y_len;
            std::mem::swap(&mut y, &mut t1);
            y_len = r_len;
        } else if !even && ca == 0 {
            // Single certified step (ca = 0, cb = 1, cc = 1, cd = q): (y, x - q*y).
            let ny_len = limbs_lincomb_sub(t2, &x[..x_len], 1, &y[..y_len], cd);
            std::mem::swap(&mut x, &mut y);
            x_len = y_len;
            std::mem::swap(&mut y, &mut t2);
            y_len = ny_len;
        } else {
            let (nx_len, ny_len) = if even {
                (
                    limbs_lincomb_sub(t1, &x[..x_len], ca, &y[..y_len], cb),
                    limbs_lincomb_sub(t2, &y[..y_len], cd, &x[..x_len], cc),
                )
            } else {
                (
                    limbs_lincomb_sub(t1, &y[..y_len], cb, &x[..x_len], ca),
                    limbs_lincomb_sub(t2, &x[..x_len], cc, &y[..y_len], cd),
                )
            };
            std::mem::swap(&mut x, &mut t1);
            x_len = nx_len;
            std::mem::swap(&mut y, &mut t2);
            y_len = ny_len;
        }
    }
}

/// Fast `Big × Big` GCD using stack-allocated Lehmer co-factor acceleration (zero heap
/// allocations for `<= 512`-bit inputs), single-step Euclidean reduction for unbalanced sizes,
/// and instant `u64` / `u128` register drop-in.
pub fn gcd_big_ref(a: &BigUint, b: &BigUint) -> NatVal {
    if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
        return NatVal::from_u128(gcd_u128(av, bv));
    }
    if a.is_zero() {
        return NatVal::from_biguint(b.clone());
    }
    if b.is_zero() {
        return NatVal::from_biguint(a.clone());
    }
    if let Some(av) = a.to_u64() {
        return NatVal::Small(gcd_u64(av, big_rem_u64(b, av)));
    }
    if let Some(bv) = b.to_u64() {
        return NatVal::Small(gcd_u64(bv, big_rem_u64(a, bv)));
    }

    let (hi, lo) = match a.cmp(b) {
        Ordering::Equal => return NatVal::from_biguint(a.clone()),
        Ordering::Greater => (a, b),
        Ordering::Less => (b, a),
    };

    // Stack-allocated fast path for all operands up to 512 bits (<= 8 u64 limbs): zero mallocs,
    // including unbalanced Euclidean reductions via `limbs_rem_in_place_small`!
    let hi_limbs = hi.iter_u64_digits().len();
    if hi_limbs <= 8 {
        let lo_limbs = lo.iter_u64_digits().len();
        let mut x_buf = [0u64; 9];
        let mut y_buf = [0u64; 9];
        let mut t1_buf = [0u64; 9];
        let mut t2_buf = [0u64; 9];
        for (dst, d) in x_buf.iter_mut().zip(hi.iter_u64_digits()) {
            *dst = d;
        }
        for (dst, d) in y_buf.iter_mut().zip(lo.iter_u64_digits()) {
            *dst = d;
        }
        return gcd_limbs_in_place(
            &mut x_buf,
            hi_limbs,
            &mut y_buf,
            lo_limbs,
            &mut t1_buf,
            &mut t2_buf,
        );
    }

    // If large operand sizes are far apart, shrink `hi` by one exact `%` before entering Lehmer.
    let y_owned: BigUint;
    let (x_src, y_src): (&BigUint, &BigUint) = if hi.bits() - lo.bits() >= 32 {
        let r = hi % lo;
        if r.is_zero() {
            return NatVal::from_biguint(lo.clone());
        }
        if let Some(ru) = r.to_u64() {
            return NatVal::Small(gcd_u64(ru, big_rem_u64(lo, ru)));
        }
        if let (Some(lu), Some(ru)) = (big_to_u128(lo), big_to_u128(&r)) {
            return NatVal::from_u128(gcd_u128(lu, ru));
        }
        y_owned = r;
        (lo, &y_owned)
    } else {
        (hi, lo)
    };

    let x_limbs_len = x_src.iter_u64_digits().len();
    let y_limbs_len = y_src.iter_u64_digits().len();

    if x_limbs_len <= 8 {
        let mut x_buf = [0u64; 9];
        let mut y_buf = [0u64; 9];
        let mut t1_buf = [0u64; 9];
        let mut t2_buf = [0u64; 9];
        for (dst, d) in x_buf.iter_mut().zip(x_src.iter_u64_digits()) {
            *dst = d;
        }
        for (dst, d) in y_buf.iter_mut().zip(y_src.iter_u64_digits()) {
            *dst = d;
        }
        gcd_limbs_in_place(
            &mut x_buf,
            x_limbs_len,
            &mut y_buf,
            y_limbs_len,
            &mut t1_buf,
            &mut t2_buf,
        )
    } else {
        let cap = x_limbs_len + 1;
        let mut x_buf = vec![0u64; cap];
        let mut y_buf = vec![0u64; cap];
        let mut t1_buf = vec![0u64; cap];
        let mut t2_buf = vec![0u64; cap];
        for (dst, d) in x_buf.iter_mut().zip(x_src.iter_u64_digits()) {
            *dst = d;
        }
        for (dst, d) in y_buf.iter_mut().zip(y_src.iter_u64_digits()) {
            *dst = d;
        }
        gcd_limbs_in_place(
            &mut x_buf,
            x_limbs_len,
            &mut y_buf,
            y_limbs_len,
            &mut t1_buf,
            &mut t2_buf,
        )
    }
}

/// Ref-based `Big + u64` helper (fast `u128` path, fallback `b + a`).
#[inline]
pub fn add_big_small_ref(b: &BigUint, a: u64) -> BigUint {
    if a == 0 {
        return b.clone();
    }
    if let Some(bv) = big_to_u128(b) {
        if let Some(s) = bv.checked_add(a as u128) {
            return BigUint::from(s);
        }
    }
    b + a
}

/// Ref-based `Big + Big` helper (fast `u128` path, fallback `a + b`).
#[inline]
pub fn add_big_ref(a: &BigUint, b: &BigUint) -> BigUint {
    if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
        if let Some(s) = av.checked_add(bv) {
            return BigUint::from(s);
        }
    }
    a + b
}

/// Ref-based Lean 4 truncating `Big - u64` returning canonical `NatVal`.
#[inline]
pub fn sub_big_small_ref(b: &BigUint, a: u64) -> NatVal {
    if a == 0 {
        return NatVal::from_biguint(b.clone());
    }
    if let Some(bv) = big_to_u128(b) {
        return NatVal::from_u128(bv.saturating_sub(a as u128));
    }
    NatVal::from_biguint(b - a)
}

/// Ref-based Lean 4 truncating `Big - Big` returning canonical `NatVal`.
#[inline]
pub fn sub_big_ref(a: &BigUint, b: &BigUint) -> NatVal {
    if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
        return NatVal::from_u128(av.saturating_sub(bv));
    }
    if a <= b {
        NatVal::ZERO
    } else {
        NatVal::from_biguint(a - b)
    }
}

/// Ref-based Lean 4 total `Big / u64` (`a / 0 = 0`) returning canonical `NatVal`.
#[inline]
pub fn div_big_u64_ref(a: &BigUint, b: u64) -> NatVal {
    if b == 0 {
        return NatVal::ZERO;
    }
    if b == 1 {
        return NatVal::from_biguint(a.clone());
    }
    if b.is_power_of_two() {
        let s = b.trailing_zeros() as u64;
        let bits = a.bits();
        if bits <= s {
            return NatVal::ZERO;
        }
        if bits - s <= 64 {
            return NatVal::Small(big_shr_to_u64(a, s));
        }
        if bits - s <= 128 {
            return NatVal::Big(BigUint::from(big_shr_to_u128(a, s)));
        }
        return NatVal::Big(a >> (s as usize));
    }
    if let Some(av) = big_to_u128(a) {
        return NatVal::from_u128(av / (b as u128));
    }
    if b <= u32::MAX as u64 {
        NatVal::from_biguint(a / (b as u32))
    } else {
        NatVal::from_biguint(a / b)
    }
}

/// Ref-based Lean 4 total `Big / Big` (`a / 0 = 0`) returning canonical `NatVal`.
#[inline]
pub fn div_big_ref(a: &BigUint, b: &BigUint) -> NatVal {
    if b.is_zero() {
        return NatVal::ZERO;
    }
    if let Some(bu) = b.to_u64() {
        return div_big_u64_ref(a, bu);
    }
    if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
        return NatVal::from_u128(av / bv);
    }
    if a < b {
        NatVal::ZERO
    } else {
        NatVal::from_biguint(a / b)
    }
}

/// Ref-based Lean 4 total `Big % Big` (`a % 0 = a`) returning canonical `NatVal`,
/// using zero-allocation stack Knuth Algorithm D for small multi-limb operands (`<= 8` limbs).
#[inline]
pub fn rem_big_ref(a: &BigUint, b: &BigUint) -> NatVal {
    if b.is_zero() {
        return NatVal::from_biguint(a.clone());
    }
    if let Some(bu) = b.to_u64() {
        return NatVal::Small(big_rem_u64(a, bu));
    }
    if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
        return NatVal::from_u128(av % bv);
    }
    if a < b {
        return NatVal::from_biguint(a.clone());
    }
    let na = a.iter_u64_digits().len();
    let nb = b.iter_u64_digits().len();
    if na <= 8 && nb >= 2 {
        let mut u = [0u64; 9];
        let mut d = [0u64; 8];
        for (dst, v) in u[..na].iter_mut().zip(a.iter_u64_digits()) {
            *dst = v;
        }
        for (dst, v) in d[..nb].iter_mut().zip(b.iter_u64_digits()) {
            *dst = v;
        }
        let r_len = limbs_rem_in_place_small(&mut u, na, &d[..nb]);
        return limbs_to_natval(&u[..r_len]);
    }
    NatVal::from_biguint(a % b)
}

#[inline]
fn add_big_small(b: &BigUint, a: u64) -> NatVal {
    NatVal::Big(add_big_small_ref(b, a))
}

#[inline]
fn add_big_big(a: &BigUint, b: &BigUint) -> NatVal {
    NatVal::Big(add_big_ref(a, b))
}

#[inline]
fn sub_big_big(a: &BigUint, b: &BigUint) -> NatVal {
    sub_big_ref(a, b)
}

#[inline]
fn mul_big_small(b: &BigUint, a: u64) -> NatVal {
    if a == 0 {
        return NatVal::ZERO;
    }
    NatVal::Big(mul_big_small_ref(b, a))
}

#[inline(never)]
fn shift_left_u64_overflow(a: u64, s_u32: u32) -> Option<NatVal> {
    let a_bits = (64 - a.leading_zeros()) as u64;
    if a_bits
        .checked_add(s_u32 as u64)
        .is_none_or(|b| b > MAX_NAT_RESULT_BITS)
    {
        return None;
    }
    if s_u32 < 128 && (a as u128).leading_zeros() >= s_u32 {
        Some(NatVal::Big(BigUint::from((a as u128) << s_u32)))
    } else {
        let big = BigUint::from(a) << (s_u32 as usize);
        debug_assert!(big.to_u64().is_none());
        Some(NatVal::Big(big))
    }
}

/// Checked `Big << s_u32` enforcing [`MAX_NAT_RESULT_BITS`] before allocating.
#[inline(never)]
pub fn shift_left_big_u32_checked(a: &BigUint, s_u32: u32) -> Option<BigUint> {
    if a.is_zero() {
        return Some(BigUint::ZERO);
    }
    if a.bits()
        .checked_add(s_u32 as u64)
        .is_none_or(|b| b > MAX_NAT_RESULT_BITS)
    {
        return None;
    }
    if s_u32 < 64 {
        if let Some(av) = big_to_u128(a) {
            if av.leading_zeros() >= s_u32 {
                return Some(BigUint::from(av << s_u32));
            }
        }
    }
    Some(a << (s_u32 as usize))
}

#[inline(never)]
fn shift_left_big_u32(a: &BigUint, s_u32: u32) -> Option<NatVal> {
    let big = shift_left_big_u32_checked(a, s_u32)?;
    debug_assert!(big.to_u64().is_none());
    Some(NatVal::Big(big))
}

/// Out-of-line `Big(a).checked_pow(e)` helper so `Small × Small` `checked_pow` stays register-only.
#[inline(never)]
fn pow_big_u32(a: &BigUint, e: u32) -> Option<NatVal> {
    let big = pow_big_u32_ref(a, e)?;
    debug_assert!(big.to_u64().is_none());
    Some(NatVal::Big(big))
}

/// Overflow path for `Small(a).checked_pow(e)` when `a^e > u64::MAX` (`a >= 2, e >= 2`).
#[cold]
#[inline(never)]
fn pow_u64_overflow(a: u64, e: u32) -> Option<NatVal> {
    let a_bits = (64 - a.leading_zeros()) as u64;
    if pow_result_exceeds_bit_cap(a_bits, e, a.is_power_of_two()) {
        return None;
    }
    if a.is_power_of_two() {
        let shift = (a.trailing_zeros() as u64) * (e as u64);
        if shift >= MAX_NAT_RESULT_BITS {
            return None;
        }
        if shift < 128 {
            return Some(NatVal::Big(BigUint::from(1u128 << shift)));
        }
        let shift_usize = usize::try_from(shift).ok()?;
        return Some(NatVal::Big(BigUint::ONE << shift_usize));
    }
    if e == 2 {
        return Some(NatVal::Big(BigUint::from((a as u128) * (a as u128))));
    }
    if e == 3 {
        let sq = (a as u128) * (a as u128);
        return Some(match sq.checked_mul(a as u128) {
            Some(cube) => NatVal::Big(BigUint::from(cube)),
            None => NatVal::Big(BigUint::from(sq) * a),
        });
    }
    let tz = a.trailing_zeros();
    let odd = a >> tz;
    let shift = if tz == 0 {
        0usize
    } else {
        let s = (tz as u64).checked_mul(e as u64)?;
        if s >= MAX_NAT_RESULT_BITS {
            return None;
        }
        usize::try_from(s).ok()?
    };
    let big = pow_odd_u64_shifted(odd, e, shift)?;
    debug_assert!(big.bits() <= MAX_NAT_RESULT_BITS);
    debug_assert!(big.to_u64().is_none());
    Some(NatVal::Big(big))
}

/// Natural number with inline `u64` fast-path and `BigUint` overflow fallback.
///
/// Canonical invariant: `NatVal::Big(b)` strictly satisfies `b > u64::MAX`.
/// Every constructor and operation demotes results `<= u64::MAX` back to `NatVal::Small`.
#[derive(Clone, Debug)]
pub enum NatVal {
    Small(u64),
    Big(BigUint),
}

impl Default for NatVal {
    #[inline]
    fn default() -> Self {
        Self::ZERO
    }
}

impl NatVal {
    pub const ZERO: Self = Self::Small(0);
    pub const ONE: Self = Self::Small(1);

    /// Construct from `u64` (zero-cost).
    #[inline(always)]
    pub const fn from_u64(v: u64) -> Self {
        Self::Small(v)
    }

    /// Construct from `u128`, preserving the canonical invariant.
    #[inline]
    pub fn from_u128(v: u128) -> Self {
        if v <= u64::MAX as u128 {
            Self::Small(v as u64)
        } else {
            Self::Big(BigUint::from(v))
        }
    }

    /// Construct from `BigUint`, demoting to `Small(u64)` whenever it fits.
    #[inline]
    pub fn from_biguint(b: BigUint) -> Self {
        match b.to_u64() {
            Some(v) => Self::Small(v),
            None => Self::Big(b),
        }
    }

    /// Decode directly from `ExprHot` `LitNat` layout (`a = low32`, `b = high32`,
    /// `c == 0` => inline `u64`, else `c - 1` => index in `cold_bignats`).
    #[inline]
    pub fn from_lit_parts(a: u32, b: u32, c: u32, cold_bignats: &[BigUint]) -> Self {
        if c == 0 {
            Self::Small((a as u64) | ((b as u64) << 32))
        } else {
            Self::from_biguint(cold_bignats[(c - 1) as usize].clone())
        }
    }

    /// Parse an ASCII decimal string slice (e.g. `"0"`, `"18446744073709551616"`).
    ///
    /// Convenience wrapper over [`Self::from_decimal_bytes`].
    #[inline]
    pub fn from_decimal_str(s: &str) -> Option<Self> {
        Self::from_decimal_bytes(s.as_bytes())
    }

    /// Parse an ASCII decimal byte slice (e.g. `b"0"`, `b"18446744073709551616"`).
    ///
    /// Returns `None` on empty input or any non-ASCII-digit byte.
    /// Fast-paths single digits, uses SWAR 8/4-digit chunk parsing for `<= 19`-digit `u64`
    /// and `20..=38`-digit `u128` inputs, and accumulates longer inputs in-place by `10^19`.
    pub fn from_decimal_bytes(bytes: &[u8]) -> Option<Self> {
        let orig_len = bytes.len();
        if orig_len == 0 {
            return None;
        }
        // Ultra-hot single-digit fast path ("0".."9").
        if orig_len == 1 {
            let d = bytes[0].wrapping_sub(b'0');
            return if d <= 9 {
                Some(Self::Small(d as u64))
            } else {
                None
            };
        }

        // Skip leading ASCII zeros; avoid loop entirely when first byte is non-'0'.
        let trimmed = if bytes[0] != b'0' {
            bytes
        } else {
            let mut start = 1usize;
            while start < orig_len && bytes[start] == b'0' {
                start += 1;
            }
            if start == orig_len {
                return Some(Self::ZERO);
            }
            &bytes[start..]
        };

        let len = trimmed.len();

        // <= 19 digits: strictly < 10^19 < u64::MAX, cannot overflow u64.
        if len <= 19 {
            return Some(Self::Small(parse_u64_up_to_19(trimmed)?));
        }

        // Exactly 20 digits: may fit in u64 (up to 18_446_744_073_709_551_615).
        if len == 20 {
            let hi = parse_19_digits_exact(&trimmed[..19])?;
            let last = trimmed[19].wrapping_sub(b'0');
            if last > 9 {
                return None;
            }
            return match hi.checked_mul(10).and_then(|v| v.checked_add(last as u64)) {
                Some(v) => Some(Self::Small(v)),
                None => Some(Self::Big(BigUint::from((hi as u128) * 10 + (last as u128)))),
            };
        }

        // 21..=38 digits: guaranteed > u64::MAX and < 10^38 < u128::MAX.
        // Pure u128 fast path with a single BigUint::from allocation.
        if len <= 38 {
            let hi = parse_19_digits_exact(&trimmed[..19])?;
            let tail = &trimmed[19..];
            let lo = parse_u64_up_to_19(tail)?;
            let val = (hi as u128) * (POW10_U64[tail.len()] as u128) + (lo as u128);
            return Some(Self::Big(BigUint::from(val)));
        }

        // Out-of-line cold path for >= 39 significant digits so the hot <= 38-digit stack frame stays minimal.
        Self::parse_decimal_ge_39(trimmed)
    }

    #[cold]
    #[inline(never)]
    fn parse_decimal_ge_39(trimmed: &[u8]) -> Option<Self> {
        let len = trimmed.len();
        let hi = parse_19_digits_exact(&trimmed[..19])?;
        let mid = parse_19_digits_exact(&trimmed[19..38])?;
        let seed = (hi as u128) * (POW10_U64[19] as u128) + (mid as u128);
        if len <= 152 {
            let mut limbs = [0u64; 10];
            limbs[0] = seed as u64;
            limbs[1] = (seed >> 64) as u64;
            let mut limb_len = 2usize;
            let mut rest = &trimmed[38..];
            while rest.len() >= 19 {
                let chunk_val = parse_19_digits_exact(&rest[..19])?;
                limb_len = mul_u64_add_u64_in_place(&mut limbs, limb_len, POW10_U64[19], chunk_val);
                rest = &rest[19..];
            }
            if !rest.is_empty() {
                let chunk_val = parse_u64_up_to_19(rest)?;
                limb_len = mul_u64_add_u64_in_place(
                    &mut limbs,
                    limb_len,
                    POW10_U64[rest.len()],
                    chunk_val,
                );
            }
            let big = limbs_to_biguint_small::<20>(&limbs[..limb_len]);
            debug_assert!(big.to_u64().is_none());
            return Some(Self::Big(big));
        }

        let mut big = BigUint::from(seed);
        let mut rest = &trimmed[38..];
        while rest.len() >= 19 {
            let chunk_val = parse_19_digits_exact(&rest[..19])?;
            big *= POW10_U64[19];
            big += chunk_val;
            rest = &rest[19..];
        }
        if !rest.is_empty() {
            let chunk_val = parse_u64_up_to_19(rest)?;
            big *= POW10_U64[rest.len()];
            big += chunk_val;
        }
        debug_assert!(big.to_u64().is_none());
        Some(Self::Big(big))
    }

    #[inline(always)]
    pub const fn is_zero(&self) -> bool {
        matches!(self, Self::Small(0))
    }

    #[inline(always)]
    pub const fn is_one(&self) -> bool {
        matches!(self, Self::Small(1))
    }

    #[inline(always)]
    pub const fn is_small(&self) -> bool {
        matches!(self, Self::Small(_))
    }

    #[inline(always)]
    pub const fn to_u64(&self) -> Option<u64> {
        match self {
            Self::Small(v) => Some(*v),
            Self::Big(_) => None,
        }
    }

    #[inline]
    pub fn to_u128(&self) -> Option<u128> {
        match self {
            Self::Small(v) => Some(*v as u128),
            Self::Big(b) => big_to_u128(b),
        }
    }

    #[inline(always)]
    pub const fn to_u32_parts(&self) -> Option<(u32, u32)> {
        match self {
            Self::Small(v) => Some((*v as u32, (*v >> 32) as u32)),
            Self::Big(_) => None,
        }
    }

    #[inline]
    pub fn to_biguint(&self) -> BigUint {
        match self {
            Self::Small(v) => BigUint::from(*v),
            Self::Big(b) => b.clone(),
        }
    }

    #[inline]
    pub fn into_biguint(self) -> BigUint {
        match self {
            Self::Small(v) => BigUint::from(v),
            Self::Big(b) => b,
        }
    }

    /// Number of bits required to represent `self` (`0` for `0`).
    #[inline]
    pub fn bit_len(&self) -> u64 {
        match self {
            Self::Small(v) => (64 - v.leading_zeros()) as u64,
            Self::Big(b) => b.bits(),
        }
    }

    /// `Nat.succ n = n + 1`.
    #[inline]
    pub fn succ(&self) -> Self {
        match self {
            Self::Small(a) => match a.checked_add(1) {
                Some(s) => Self::Small(s),
                None => Self::Big(BigUint::from(u64::MAX as u128 + 1)),
            },
            Self::Big(a) => {
                if let Some(v) = big_to_u128(a) {
                    if let Some(s) = v.checked_add(1) {
                        return Self::Big(BigUint::from(s));
                    }
                }
                Self::Big(a + 1u64)
            }
        }
    }

    /// `Nat.pred n = max(0, n - 1)` (saturates at `0`, demotes `2^64 - 1` to `Small(u64::MAX)`).
    #[inline]
    pub fn pred(&self) -> Self {
        match self {
            Self::Small(a) => Self::Small(a.saturating_sub(1)),
            Self::Big(a) => {
                if let Some(v) = big_to_u128(a) {
                    return Self::from_u128(v - 1);
                }
                Self::from_biguint(a - 1u64)
            }
        }
    }

    /// `Nat.add a b = a + b`.
    #[inline]
    pub fn add(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(b)) => match a.checked_add(*b) {
                Some(s) => Self::Small(s),
                None => Self::Big(BigUint::from(*a as u128 + *b as u128)),
            },
            (Self::Small(a), Self::Big(b)) | (Self::Big(b), Self::Small(a)) => add_big_small(b, *a),
            (Self::Big(a), Self::Big(b)) => add_big_big(a, b),
        }
    }

    /// `Nat.sub a b = max(0, a - b)` (truncating subtraction).
    #[inline]
    pub fn sub(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(b)) => Self::Small(a.saturating_sub(*b)),
            // Canonical invariant: Small <= u64::MAX < Big, so Small - Big == 0.
            (Self::Small(_), Self::Big(_)) => Self::ZERO,
            (Self::Big(a), Self::Small(0)) => Self::Big(a.clone()),
            (Self::Big(a), Self::Small(b)) => sub_big_small_ref(a, *b),
            (Self::Big(a), Self::Big(b)) => sub_big_big(a, b),
        }
    }

    /// `Nat.mul a b = a * b`.
    #[inline]
    pub fn mul(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(b)) => {
                let prod = (*a as u128) * (*b as u128);
                if prod <= u64::MAX as u128 {
                    Self::Small(prod as u64)
                } else {
                    Self::Big(BigUint::from(prod))
                }
            }
            (Self::Small(a), Self::Big(b)) | (Self::Big(b), Self::Small(a)) => mul_big_small(b, *a),
            (Self::Big(a), Self::Big(b)) => Self::Big(mul_big_ref(a, b)),
        }
    }

    /// `Nat.div a b`: Euclidean quotient with Lean 4's total rule `a / 0 = 0`.
    #[inline]
    pub fn div(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(_), Self::Small(0)) | (Self::Big(_), Self::Small(0)) => Self::ZERO,
            (Self::Small(a), Self::Small(b)) => Self::Small(*a / *b),
            // Canonical invariant: Small < Big, so Small / Big == 0.
            (Self::Small(_), Self::Big(_)) => Self::ZERO,
            (Self::Big(a), Self::Small(1)) => Self::Big(a.clone()),
            (Self::Big(a), Self::Small(b)) => div_big_u64_ref(a, *b),
            (Self::Big(a), Self::Big(b)) => div_big_ref(a, b),
        }
    }

    /// `Nat.mod a b`: Euclidean remainder with Lean 4's total rule `a % 0 = a`.
    #[inline]
    pub fn mod_(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(0)) => Self::Small(*a),
            (Self::Big(a), Self::Small(0)) => Self::Big(a.clone()),
            (Self::Small(a), Self::Small(b)) => Self::Small(*a % *b),
            // Canonical invariant: Small < Big, so Small % Big == Small.
            (Self::Small(a), Self::Big(_)) => Self::Small(*a),
            (Self::Big(_), Self::Small(1)) => Self::ZERO,
            // Zero-allocation Big % Small fast path!
            (Self::Big(a), Self::Small(b)) => Self::Small(big_rem_u64(a, *b)),
            (Self::Big(a), Self::Big(b)) => rem_big_ref(a, b),
        }
    }

    /// Checked `Nat.pow self exp` matching Lean 4 C++ kernel `nat_pow`:
    /// - `a ^ 0 = 1` (including `0 ^ 0 = 1`)
    /// - `0 ^ e = 0` for all `e >= 1` (even huge `Big` exponents)
    /// - `1 ^ e = 1` for all `e` (even huge `Big` exponents)
    /// - For `self >= 2`, returns `None` if `exp > u32::MAX` (prevents OOM DoS in kernel).
    #[inline]
    pub fn checked_pow(&self, exp: &Self) -> Option<Self> {
        match (self, exp) {
            (Self::Small(a), Self::Small(e_u64)) => {
                if *e_u64 == 0 || *a == 1 {
                    return Some(Self::ONE);
                }
                if *a == 0 {
                    return Some(Self::ZERO);
                }
                if *e_u64 == 1 {
                    return Some(Self::Small(*a));
                }
                let e = u32::try_from(*e_u64).ok()?;
                if *a == 2 && e < 64 {
                    return Some(Self::Small(1u64 << e));
                }
                if let Some(res) = a.checked_pow(e) {
                    return Some(Self::Small(res));
                }
                pow_u64_overflow(*a, e)
            }
            (Self::Small(0), Self::Big(_)) => Some(Self::ZERO),
            (Self::Small(1), Self::Big(_)) => Some(Self::ONE),
            (Self::Small(_), Self::Big(_)) => None,
            (Self::Big(_), Self::Small(0)) => Some(Self::ONE),
            (Self::Big(a), Self::Small(1)) => Some(Self::Big(a.clone())),
            (Self::Big(a), Self::Small(e_u64)) => {
                let e = u32::try_from(*e_u64).ok()?;
                pow_big_u32(a, e)
            }
            (Self::Big(_), Self::Big(_)) => None,
        }
    }

    /// `Nat.pow self exp`.
    ///
    /// Panics if `self >= 2` and `exp > u32::MAX` (use [`Self::checked_pow`] in kernel WHNF).
    #[inline]
    pub fn pow(&self, exp: &Self) -> Self {
        self.checked_pow(exp)
            .expect("NatVal::pow: exponent exceeds u32::MAX for base >= 2")
    }

    /// `Nat.gcd a b`: branchless Binary GCD (Stein's algorithm) for `u64`,
    /// zero-allocation modular reduction + `gcd_u64` for mixed `Big`/`Small`,
    /// `u128` Binary GCD for 65..=128-bit `Big`/`Big`, and Lehmer-accelerated
    /// Euclidean GCD with instant `u64`/`u128` drop-in for larger `Big`/`Big`.
    pub fn gcd(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(b)) => Self::Small(gcd_u64(*a, *b)),
            (Self::Small(0), Self::Big(b)) => Self::Big(b.clone()),
            (Self::Big(a), Self::Small(0)) => Self::Big(a.clone()),
            (Self::Small(a), Self::Big(b)) => Self::Small(gcd_u64(*a, big_rem_u64(b, *a))),
            (Self::Big(a), Self::Small(b)) => Self::Small(gcd_u64(*b, big_rem_u64(a, *b))),
            (Self::Big(a), Self::Big(b)) => gcd_big_ref(a, b),
        }
    }

    /// `Nat.beq a b` (`a == b`).
    #[inline(always)]
    pub fn beq(&self, rhs: &Self) -> bool {
        self == rhs
    }

    /// `Nat.ble a b` (`a <= b`).
    #[inline(always)]
    pub fn ble(&self, rhs: &Self) -> bool {
        self <= rhs
    }

    /// `Nat.land a b` (bitwise AND).
    ///
    /// Fast-paths `Small & Big` by masking only the least-significant 64-bit digit of `Big`,
    /// and demotes `Big & Big` to `Small` with zero heap allocation whenever all high limbs cancel.
    #[inline]
    pub fn land(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(b)) => Self::Small(*a & *b),
            (Self::Small(a), Self::Big(b)) | (Self::Big(b), Self::Small(a)) => {
                let lo = b.iter_u64_digits().next().unwrap_or(0);
                Self::Small(*a & lo)
            }
            (Self::Big(a), Self::Big(b)) => {
                if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
                    return Self::from_u128(av & bv);
                }
                let mut ia = a.iter_u64_digits();
                let mut ib = b.iter_u64_digits();
                let lo = ia.next().unwrap_or(0) & ib.next().unwrap_or(0);
                if ia.zip(ib).all(|(da, db)| (da & db) == 0) {
                    return Self::Small(lo);
                }
                Self::Big(a & b)
            }
        }
    }

    /// `Nat.lor a b` (bitwise OR).
    #[inline(always)]
    pub fn lor(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(b)) => Self::Small(*a | *b),
            (Self::Small(0), Self::Big(b)) | (Self::Big(b), Self::Small(0)) => Self::Big(b.clone()),
            (Self::Small(a), Self::Big(b)) | (Self::Big(b), Self::Small(a)) => {
                if let Some(value) = big_to_u128(b) {
                    return Self::Big(BigUint::from(value | (*a as u128)));
                }
                Self::Big(b | &BigUint::from(*a))
            }
            (Self::Big(a), Self::Big(b)) => Self::Big(a | b),
        }
    }

    /// `Nat.xor a b` (bitwise XOR).
    #[inline(always)]
    pub fn xor(&self, rhs: &Self) -> Self {
        match (self, rhs) {
            (Self::Small(a), Self::Small(b)) => Self::Small(*a ^ *b),
            (Self::Small(0), Self::Big(b)) | (Self::Big(b), Self::Small(0)) => Self::Big(b.clone()),
            // Big has at least one bit at position >= 64; XOR with Small leaves all bits >= 64 intact.
            (Self::Small(a), Self::Big(b)) | (Self::Big(b), Self::Small(a)) => {
                if let Some(value) = big_to_u128(b) {
                    return Self::Big(BigUint::from(value ^ (*a as u128)));
                }
                Self::Big(b ^ &BigUint::from(*a))
            }
            (Self::Big(a), Self::Big(b)) => {
                if let (Some(av), Some(bv)) = (big_to_u128(a), big_to_u128(b)) {
                    return Self::from_u128(av ^ bv);
                }
                let mut ia = a.iter_u64_digits();
                let mut ib = b.iter_u64_digits();
                if ia.len() == ib.len() {
                    let lo = ia.next().unwrap_or(0) ^ ib.next().unwrap_or(0);
                    if ia.eq(ib) {
                        return Self::Small(lo);
                    }
                }
                Self::from_biguint(a ^ b)
            }
        }
    }

    /// Checked `Nat.shiftLeft self rhs` matching Lean 4 C++ kernel `nat_shiftl`:
    /// - `0 << anything = 0` (even for huge `Big` shifts)
    /// - `a << 0 = a`
    /// - For `self > 0`, returns `None` if `rhs > u32::MAX` (prevents OOM DoS in kernel).
    #[inline]
    pub fn checked_shift_left(&self, rhs: &Self) -> Option<Self> {
        match (self, rhs) {
            (Self::Small(0), _) => Some(Self::ZERO),
            (Self::Small(a), Self::Small(0)) => Some(Self::Small(*a)),
            (Self::Small(a), Self::Small(s_u64)) => {
                let s_u32 = u32::try_from(*s_u64).ok()?;
                if s_u32 < 64 && a.leading_zeros() >= s_u32 {
                    Some(Self::Small(*a << s_u32))
                } else {
                    shift_left_u64_overflow(*a, s_u32)
                }
            }
            (Self::Small(_), Self::Big(_)) => None,
            (Self::Big(a), Self::Small(0)) => Some(Self::Big(a.clone())),
            (Self::Big(a), Self::Small(s_u64)) => {
                let s_u32 = u32::try_from(*s_u64).ok()?;
                shift_left_big_u32(a, s_u32)
            }
            (Self::Big(_), Self::Big(_)) => None,
        }
    }

    /// `Nat.shiftLeft self rhs`.
    ///
    /// Panics if `self > 0` and `rhs > u32::MAX` (use [`Self::checked_shift_left`] in kernel WHNF).
    #[inline]
    pub fn shift_left(&self, rhs: &Self) -> Self {
        self.checked_shift_left(rhs)
            .expect("NatVal::shift_left: shift amount exceeds u32::MAX for non-zero value")
    }

    /// `Nat.shiftRight self rhs` (logical right shift; never panics on `rhs >= 64` or `Big`).
    #[inline]
    pub fn shift_right(&self, rhs: &Self) -> Self {
        if rhs.is_zero() {
            return self.clone();
        }
        match (self, rhs) {
            (Self::Small(a), Self::Small(s)) => {
                if *s >= 64 {
                    Self::ZERO
                } else {
                    Self::Small(*a >> *s)
                }
            }
            (Self::Small(_), Self::Big(_)) => Self::ZERO,
            (Self::Big(a), Self::Small(s)) => {
                let bits = a.bits();
                if *s >= bits {
                    Self::ZERO
                } else if bits - *s <= 64 {
                    // Zero-allocation direct extraction into Small(u64).
                    Self::Small(big_shr_to_u64(a, *s))
                } else if bits - *s <= 128 {
                    Self::Big(BigUint::from(big_shr_to_u128(a, *s)))
                } else {
                    Self::Big(a >> (*s as usize))
                }
            }
            // BigUint::bits() returns u64, and rhs > u64::MAX >= a.bits(), so shift yields 0.
            (Self::Big(_), Self::Big(_)) => Self::ZERO,
        }
    }
}

/// Branchless Binary GCD (Stein's algorithm) on `u64` registers — zero division
/// instructions, parallel `sub`/`tzcnt`, and bare `bsf`/`tzcnt` without zero-guard.
#[inline]
pub fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    b >>= b.trailing_zeros();
    while a != b {
        let d1 = a.wrapping_sub(b);
        let d2 = b.wrapping_sub(a);
        let tz = d1.trailing_zeros();
        let diff = if a > b { d1 } else { d2 };
        a = a.min(b);
        b = diff >> tz;
    }
    a << shift
}

impl PartialEq for NatVal {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Small(a), Self::Small(b)) => a == b,
            (Self::Big(a), Self::Big(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for NatVal {}

impl PartialOrd for NatVal {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for NatVal {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Small(a), Self::Small(b)) => a.cmp(b),
            (Self::Small(_), Self::Big(_)) => Ordering::Less,
            (Self::Big(_), Self::Small(_)) => Ordering::Greater,
            (Self::Big(a), Self::Big(b)) => a.cmp(b),
        }
    }
}

impl Hash for NatVal {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Self::Small(v) => {
                0u8.hash(state);
                v.hash(state);
            }
            Self::Big(b) => {
                1u8.hash(state);
                b.hash(state);
            }
        }
    }
}

impl fmt::Display for NatVal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Small(v) => write!(f, "{v}"),
            Self::Big(b) => write!(f, "{b}"),
        }
    }
}

impl From<u64> for NatVal {
    #[inline(always)]
    fn from(v: u64) -> Self {
        Self::Small(v)
    }
}

impl From<u128> for NatVal {
    #[inline]
    fn from(v: u128) -> Self {
        Self::from_u128(v)
    }
}

impl From<BigUint> for NatVal {
    #[inline]
    fn from(b: BigUint) -> Self {
        Self::from_biguint(b)
    }
}

// ============================================================================
// Unit Tests (25 cases covering 0, 1, u64::MAX, BigUint overflow/demotion,
// div/mod by 0, pow/shift bounds, bitwise ops, GCD, and decimal parsing)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masked_shift_agrees_with_full_quotient_across_limbs() {
        let words: Vec<_> = (0..1024u32).map(|i| i.wrapping_mul(0x9e37_79b9)).collect();
        let a = BigUint::from_slice(&words);
        for s in [0u64, 1, 31, 32, 33, 63, 64, 65, 255, 4077, 8192] {
            let full = &a >> s;
            assert_eq!(
                big_shr_to_u64(&a, s),
                full.iter_u64_digits().next().unwrap()
            );
            for n in [1, 2, 3, 7, 63, 127, 128] {
                let mask = BigUint::from_slice(&words[1..=2 * n]);
                assert_eq!(masked_shr(&a, s, &mask), Some(&full & &mask));
                assert_eq!(shifted_land_big(&a, s, &mask), &full & &mask);
            }
            // Sparse wide mask (> 128 limbs) with isolated & consecutive nonzero limbs.
            let mut sparse_w = vec![0u32; 600];
            for idx in [0, 1, 2, 17, 18, 130, 299] {
                sparse_w[2 * idx] = 0xDEAD_BEEF;
                sparse_w[2 * idx + 1] = 0x1234_5678;
            }
            let sparse_mask = BigUint::from_slice(&sparse_w);
            assert_eq!(shifted_land_big(&a, s, &sparse_mask), &full & &sparse_mask);
        }
        assert_eq!(shifted_land_big(&a, a.bits() + 5, &a), BigUint::ZERO);
        assert_eq!(masked_shr(&a, 7, &a), None);
        assert_eq!(masked_shr(&a, 7, &(BigUint::from(1u64) << 8192usize)), None);
        assert_eq!(masked_shr(&a, u64::MAX, &BigUint::from(1u64)), None);
    }

    #[test]
    fn sparse_factors_reuse_rows_and_drop_recycled_keys() {
        fn sparse(n: usize, rows: &[usize]) -> BigUint {
            let mut v = vec![0u32; 2 * n];
            for &i in rows.iter().chain([&(n - 1)]) {
                v[2 * i..2 * i + 2].fill(u32::MAX);
            }
            BigUint::from_slice(&v)
        }
        let mut cache = SparseFactors::default();
        let mut values = vec![
            sparse(257, &[0, 1, 7, 8, 9]),
            sparse(1025, &[3, 4, 5, 6]),
            sparse(300, &[7, 11]),
            sparse(5, &[0, 1, 2, 3]),
            sparse(128, &[1, 9, 63]),
        ];
        let check = |cache: &mut SparseFactors, values: &[BigUint], i: u32, j: u32| {
            let expected = &values[i as usize] * &values[j as usize];
            assert_eq!(cache.mul(values, i, j), expected);
            assert_eq!(cache.mul(values, j, i), expected);
        };
        check(&mut cache, &values, 3, 4);
        assert!(cache.0.is_none());
        for i in [0, 1, 0, 2] {
            check(&mut cache, &values, i, 3);
            check(&mut cache, &values, 4, i);
        }
        let rows = &cache.0.as_ref().unwrap().rows;
        assert_eq!([rows[0].0, rows[1].0], [Some(2), Some(1)]);
        cache.invalidate();
        assert!(cache.0.as_ref().unwrap().rows.iter().all(|r| r.0.is_none()));
        values[2] = sparse(300, &[1, 2, 3, 13]);
        check(&mut cache, &values, 2, 4);

        // A deceptively sparse probe must not cache a partial factor.
        for (n, positions, fits) in [
            (
                256,
                (1..255).filter(|i| i % 16 != 0).collect::<Vec<_>>(),
                false,
            ),
            (8192, (1..512).collect(), true),
            (8192, (1..513).collect(), false),
            (65536, vec![], true),
            (65537, vec![], false),
            (65541, vec![0, 65538], false),
        ] {
            cache.invalidate();
            values[0] = sparse(n, &positions);
            check(&mut cache, &values, 0, 3);
            let rows = &cache.0.as_ref().unwrap().rows;
            assert_eq!(rows.iter().any(|r| r.0 == Some(0)), fits);
            assert!(rows.iter().all(|r| r.1.len() <= 512));
        }
    }

    fn n(v: u64) -> NatVal {
        NatVal::Small(v)
    }

    fn n128(v: u128) -> NatVal {
        NatVal::from_u128(v)
    }

    fn dec(s: &str) -> NatVal {
        NatVal::from_decimal_bytes(s.as_bytes()).expect("valid decimal")
    }

    #[test]
    fn test_01_canonical_invariant_and_conversions() {
        let max = n(u64::MAX);
        assert!(max.is_small());
        assert_eq!(max.to_u64(), Some(u64::MAX));
        assert_eq!(max.to_u32_parts(), Some((u32::MAX, u32::MAX)));

        let max_from_big = NatVal::from_biguint(BigUint::from(u64::MAX));
        assert!(max_from_big.is_small());
        assert_eq!(max_from_big, max);

        let two64 = n128(1u128 << 64);
        assert!(!two64.is_small());
        assert_eq!(two64.to_u64(), None);
        assert_eq!(two64.to_u128(), Some(1u128 << 64));
        assert_eq!(two64.bit_len(), 65);
        assert_eq!(NatVal::ZERO.bit_len(), 0);
        assert_eq!(NatVal::ONE.bit_len(), 1);
    }

    #[test]
    fn test_02_succ_and_pred_boundaries() {
        assert_eq!(NatVal::ZERO.pred(), NatVal::ZERO);
        assert_eq!(NatVal::ZERO.succ(), NatVal::ONE);
        assert_eq!(NatVal::ONE.pred(), NatVal::ZERO);

        let max = n(u64::MAX);
        let two64 = max.succ();
        assert!(!two64.is_small());
        assert_eq!(two64, n128(u64::MAX as u128 + 1));

        // Demotion back to Small(u64::MAX)
        let back = two64.pred();
        assert!(back.is_small());
        assert_eq!(back, max);

        // Big succ stays Big
        let two64_plus_1 = two64.succ();
        assert!(!two64_plus_1.is_small());
        assert_eq!(two64_plus_1.pred(), two64);
    }

    #[test]
    fn test_03_add_small_and_overflow_to_big() {
        assert_eq!(n(0).add(&n(0)), n(0));
        assert_eq!(n(123).add(&n(456)), n(579));
        assert_eq!(n(u64::MAX).add(&n(0)), n(u64::MAX));

        // Overflow u64::MAX + 1 -> 2^64 (Big)
        let r1 = n(u64::MAX).add(&n(1));
        assert!(!r1.is_small());
        assert_eq!(r1, n128(1u128 << 64));

        // u64::MAX + u64::MAX = 2^65 - 2
        let r2 = n(u64::MAX).add(&n(u64::MAX));
        assert_eq!(r2, n128((u64::MAX as u128) * 2));

        // Mixed Small/Big and Big/Big
        assert_eq!(r1.add(&n(0)), r1);
        assert_eq!(n(0).add(&r1), r1);
        assert_eq!(n(5).add(&r1), n128((1u128 << 64) + 5));
        assert_eq!(r1.add(&r1), n128(1u128 << 65));
    }

    #[test]
    fn test_04_sub_truncating_and_demotion() {
        assert_eq!(n(0).sub(&n(0)), n(0));
        assert_eq!(n(0).sub(&n(1)), n(0));
        assert_eq!(n(5).sub(&n(10)), n(0));
        assert_eq!(n(10).sub(&n(3)), n(7));
        assert_eq!(n(u64::MAX).sub(&n(u64::MAX)), n(0));

        let two64 = n128(1u128 << 64);
        let two64_plus_5 = n128((1u128 << 64) + 5);

        // Small - Big == 0 always
        assert_eq!(n(u64::MAX).sub(&two64), n(0));

        // Big - Small demoting to Small
        let d1 = two64.sub(&n(1));
        assert!(d1.is_small());
        assert_eq!(d1, n(u64::MAX));

        // Big - Big demoting to Small
        let d2 = two64_plus_5.sub(&two64);
        assert!(d2.is_small());
        assert_eq!(d2, n(5));

        // Big - bigger Big == 0
        assert_eq!(two64.sub(&two64_plus_5), n(0));
        assert_eq!(two64.sub(&two64), n(0));
    }

    #[test]
    fn test_05_mul_small_overflow_and_zero_identities() {
        assert_eq!(n(0).mul(&n(u64::MAX)), n(0));
        assert_eq!(n(u64::MAX).mul(&n(0)), n(0));
        assert_eq!(n(1).mul(&n(u64::MAX)), n(u64::MAX));
        assert_eq!(
            n(1u64 << 32).mul(&n((1u64 << 32) - 1)),
            n((1u64 << 32) * ((1u64 << 32) - 1))
        );

        // Exact overflow boundary: 2^32 * 2^32 = 2^64 (Big)
        let r = n(1u64 << 32).mul(&n(1u64 << 32));
        assert!(!r.is_small());
        assert_eq!(r, n128(1u128 << 64));

        // u64::MAX * u64::MAX
        let sq = n(u64::MAX).mul(&n(u64::MAX));
        assert_eq!(sq, n128((u64::MAX as u128) * (u64::MAX as u128)));

        // Big * 0 == 0, Big * 1 == Big, Big * Big
        assert_eq!(r.mul(&n(0)), n(0));
        assert_eq!(n(0).mul(&r), n(0));
        assert_eq!(r.mul(&n(1)), r);
        assert_eq!(n(1).mul(&r), r);
        assert_eq!(r.mul(&r), dec("340282366920938463463374607431768211456")); // 2^128
    }

    #[test]
    fn test_06_div_by_zero_returns_zero() {
        assert_eq!(n(0).div(&n(0)), n(0));
        assert_eq!(n(1).div(&n(0)), n(0));
        assert_eq!(n(u64::MAX).div(&n(0)), n(0));

        let big = dec("123456789012345678901234567890");
        assert_eq!(big.div(&n(0)), n(0));
    }

    #[test]
    fn test_07_mod_by_zero_returns_dividend() {
        assert_eq!(n(0).mod_(&n(0)), n(0));
        assert_eq!(n(42).mod_(&n(0)), n(42));
        assert_eq!(n(u64::MAX).mod_(&n(0)), n(u64::MAX));

        let big = dec("9999999999999999999999999999999");
        assert_eq!(big.mod_(&n(0)), big);
    }

    #[test]
    fn test_08_div_and_mod_euclidean_identity() {
        let two64 = n128(1u128 << 64);
        let big_a = dec("340282366920938463463374607431768211457"); // 2^128 + 1
        let big_b = dec("18446744073709551619"); // 2^64 + 3

        let pairs = [
            (n(0), n(5)),
            (n(17), n(5)),
            (n(u64::MAX), n(1)),
            (n(u64::MAX), n(u64::MAX)),
            (n(42), two64.clone()),
            (two64.clone(), n(2)),
            (two64.clone(), n(3)),
            (big_a.clone(), n(0)),
            (big_a.clone(), n(1)),
            (big_a.clone(), n(97)),
            (big_a.clone(), big_b.clone()),
            (big_b.clone(), big_a.clone()),
        ];

        for (a, b) in pairs {
            let q = a.div(&b);
            let r = a.mod_(&b);
            // Lean 4 fundamental theorem `Nat.div_add_mod`: b * (a / b) + a % b = a (even when b = 0!)
            assert_eq!(b.mul(&q).add(&r), a, "div_add_mod failed for {a}, {b}");
            if !b.is_zero() {
                assert!(r < b, "remainder must be < divisor for {a}, {b}");
            }
        }

        // Verify demotion on Big / Small: 2^64 / 2 = 2^63 (Small)
        let half = two64.div(&n(2));
        assert!(half.is_small());
        assert_eq!(half, n(1u64 << 63));
    }

    #[test]
    fn test_09_pow_zero_one_and_overflow() {
        // 0 ^ 0 == 1 in Lean 4!
        assert_eq!(n(0).pow(&n(0)), n(1));
        assert_eq!(n(1).pow(&n(0)), n(1));
        assert_eq!(n(u64::MAX).pow(&n(0)), n(1));

        // 0 ^ k == 0 for k >= 1, even huge Big exponent
        let huge = dec("999999999999999999999999999999999999999999");
        assert_eq!(n(0).pow(&n(1)), n(0));
        assert_eq!(n(0).pow(&huge), n(0));

        // 1 ^ k == 1 for any k, even huge Big exponent
        assert_eq!(n(1).pow(&huge), n(1));

        // Powers of 2 across u64 boundary
        assert_eq!(n(2).pow(&n(63)), n(1u64 << 63));
        assert!(n(2).pow(&n(63)).is_small());
        let p64 = n(2).pow(&n(64));
        assert!(!p64.is_small());
        assert_eq!(p64, n128(1u128 << 64));

        // 3 ^ 40 fits in u64; 3 ^ 41 overflows u64 into Big
        assert!(n(3).pow(&n(40)).is_small());
        let p3_41 = n(3).pow(&n(41));
        assert!(!p3_41.is_small());
        assert_eq!(p3_41, n(3).pow(&n(40)).mul(&n(3)));

        // Big ^ 2
        assert_eq!(p64.pow(&n(2)), n(2).pow(&n(128)));

        // checked_pow rejects > u32::MAX for base >= 2 (kernel DoS guard)
        assert_eq!(n(2).checked_pow(&n(u32::MAX as u64 + 1)), None);
        assert_eq!(n(2).checked_pow(&huge), None);
    }

    #[test]
    fn test_10_gcd_small_mixed_and_big() {
        assert_eq!(n(0).gcd(&n(0)), n(0));
        assert_eq!(n(0).gcd(&n(17)), n(17));
        assert_eq!(n(17).gcd(&n(0)), n(17));
        assert_eq!(n(48).gcd(&n(18)), n(6));
        assert_eq!(n(18).gcd(&n(48)), n(6));
        assert_eq!(n(17).gcd(&n(31)), n(1));
        assert_eq!(n(u64::MAX).gcd(&n(u64::MAX)), n(u64::MAX));
        assert_eq!(n(u64::MAX).gcd(&n(u64::MAX - 1)), n(1));

        // Big with 0
        let big = n(2).pow(&n(100));
        assert_eq!(big.gcd(&n(0)), big);
        assert_eq!(n(0).gcd(&big), big);

        // Mixed Big & Small
        assert_eq!(big.gcd(&n(1u64 << 40)), n(1u64 << 40));
        assert_eq!(n(1u64 << 40).gcd(&big), n(1u64 << 40));
        assert_eq!(big.add(&n(1)).gcd(&n(2)), n(1));

        // Big & Big: gcd(6 * 2^80, 9 * 2^70) = 3 * 2^70 (still Big!)
        let g1 = n(6).mul(&n(2).pow(&n(80)));
        let g2 = n(9).mul(&n(2).pow(&n(70)));
        let expected_big = n(3).mul(&n(2).pow(&n(70)));
        assert_eq!(g1.gcd(&g2), expected_big);

        // Big & Big demoting to Small:
        // 2^80 ≡ 6 (mod 10), so 2^80 + 9 ≡ 5 (mod 10) and 2^80 + 19 ≡ 5 (mod 10);
        // difference is 10, both odd and divisible by 5 => gcd == 5!
        let h1 = n(2).pow(&n(80)).add(&n(9));
        let h2 = n(2).pow(&n(80)).add(&n(19));
        let res = h1.gcd(&h2);
        assert!(res.is_small());
        assert_eq!(res, n(5));
    }

    #[test]
    fn test_11_beq_and_ble_total_order() {
        let vals = [
            n(0),
            n(1),
            n(42),
            n(u64::MAX - 1),
            n(u64::MAX),
            n128(1u128 << 64),
            n128((1u128 << 64) + 1),
            n(2).pow(&n(128)),
        ];

        for (i, a) in vals.iter().enumerate() {
            for (j, b) in vals.iter().enumerate() {
                assert_eq!(a.beq(b), i == j);
                assert_eq!(a.ble(b), i <= j);
            }
        }
    }

    #[test]
    fn test_12_bitwise_land_small_mixed_big() {
        assert_eq!(n(0b1100).land(&n(0b1010)), n(0b1000));
        assert_eq!(n(u64::MAX).land(&n(0)), n(0));
        assert_eq!(n(u64::MAX).land(&n(u64::MAX)), n(u64::MAX));

        // Small & Big: zero-alloc low-64 fast path
        let big = n128((0xDEAD_BEEFu128 << 64) | 0xF0F0_1234u128);
        assert_eq!(n(0xFFFF_00FF).land(&big), n(0xF0F0_0034));
        assert_eq!(big.land(&n(0xFFFF_00FF)), n(0xF0F0_0034));

        // Big & Big demoting to Small
        let b1 = n128((1u128 << 64) | 0xAA);
        let b2 = n128((2u128 << 64) | 0xFF);
        let r = b1.land(&b2);
        assert!(r.is_small());
        assert_eq!(r, n(0xAA));

        // Big & Big staying Big
        let b3 = n128((3u128 << 64) | 0x0F);
        let r2 = b1.land(&b3);
        assert!(!r2.is_small());
        assert_eq!(r2, n128((1u128 << 64) | 0x0A));
    }

    #[test]
    fn test_13_bitwise_lor_small_mixed_big() {
        assert_eq!(n(0b1100).lor(&n(0b1010)), n(0b1110));
        assert_eq!(n(0).lor(&n(u64::MAX)), n(u64::MAX));

        let two64 = n128(1u128 << 64);
        assert_eq!(two64.lor(&n(0)), two64);
        assert_eq!(n(0).lor(&two64), two64);
        assert_eq!(two64.lor(&n(0x1234)), n128((1u128 << 64) | 0x1234));
        assert_eq!(n(0x1234).lor(&two64), n128((1u128 << 64) | 0x1234));
        assert_eq!(two64.lor(&n128(2u128 << 64)), n128(3u128 << 64));
    }

    #[test]
    fn test_14_bitwise_xor_small_mixed_big_and_demotion() {
        assert_eq!(n(0b1100).xor(&n(0b1010)), n(0b0110));
        assert_eq!(n(u64::MAX).xor(&n(u64::MAX)), n(0));

        let b1 = n128((1u128 << 64) | 0xF0);
        let b2 = n128((1u128 << 64) | 0x0F);

        // Mixed Big ^ Small always stays Big
        let m = b1.xor(&n(0xFF));
        assert!(!m.is_small());
        assert_eq!(m, b2);
        assert_eq!(n(0xFF).xor(&b1), b2);

        // Big ^ Big cancelling top bit MUST demote to Small!
        let d = b1.xor(&b2);
        assert!(d.is_small());
        assert_eq!(d, n(0xFF));

        // Big ^ same Big == 0 (Small)
        let z = b1.xor(&b1);
        assert!(z.is_small());
        assert_eq!(z, n(0));
    }

    #[test]
    fn test_15_shift_left_boundaries_and_overflow() {
        let huge = dec("99999999999999999999999999999");
        // 0 << anything == 0
        assert_eq!(n(0).shift_left(&n(0)), n(0));
        assert_eq!(n(0).shift_left(&n(100)), n(0));
        assert_eq!(n(0).shift_left(&huge), n(0));

        // x << 0 == x
        assert_eq!(n(u64::MAX).shift_left(&n(0)), n(u64::MAX));
        assert_eq!(n128(1u128 << 64).shift_left(&n(0)), n128(1u128 << 64));

        // Exact u64 bit-width edge: 1 << 63 fits in u64; 1 << 64 overflows to Big
        let s63 = n(1).shift_left(&n(63));
        assert!(s63.is_small());
        assert_eq!(s63, n(1u64 << 63));

        let s64 = n(1).shift_left(&n(64));
        assert!(!s64.is_small());
        assert_eq!(s64, n128(1u128 << 64));

        // 3 << 62 fits in u64; 3 << 63 overflows to Big
        assert!(n(3).shift_left(&n(62)).is_small());
        assert_eq!(n(3).shift_left(&n(62)), n(3u64 << 62));
        assert!(!n(3).shift_left(&n(63)).is_small());
        assert_eq!(n(3).shift_left(&n(63)), n128(3u128 << 63));

        // u64::MAX << 1 overflows to Big
        assert_eq!(n(u64::MAX).shift_left(&n(1)), n128((u64::MAX as u128) << 1));

        // Big << 64
        assert_eq!(s64.shift_left(&n(64)), n(2).pow(&n(128)));

        // checked_shift_left DoS guard
        assert_eq!(n(1).checked_shift_left(&n(u32::MAX as u64 + 1)), None);
        assert_eq!(n(1).checked_shift_left(&huge), None);
    }

    #[test]
    fn test_16_shift_right_boundaries_and_demotion() {
        let huge = dec("99999999999999999999999999999");

        // Small >> s with s >= 64 or Big must yield 0 without panic!
        assert_eq!(n(u64::MAX).shift_right(&n(0)), n(u64::MAX));
        assert_eq!(n(u64::MAX).shift_right(&n(1)), n(u64::MAX >> 1));
        assert_eq!(n(u64::MAX).shift_right(&n(63)), n(1));
        assert_eq!(n(u64::MAX).shift_right(&n(64)), n(0));
        assert_eq!(n(u64::MAX).shift_right(&n(1000)), n(0));
        assert_eq!(n(u64::MAX).shift_right(&n(u64::MAX)), n(0));
        assert_eq!(n(u64::MAX).shift_right(&huge), n(0));

        // Big >> s demoting to Small
        let two64 = n128(1u128 << 64);
        let half = two64.shift_right(&n(1));
        assert!(half.is_small());
        assert_eq!(half, n(1u64 << 63));
        assert_eq!(two64.shift_right(&n(64)), n(1));
        assert_eq!(two64.shift_right(&n(65)), n(0));
        assert_eq!(two64.shift_right(&n(u64::MAX)), n(0));
        assert_eq!(two64.shift_right(&huge), n(0));
    }

    #[test]
    fn test_17_from_decimal_bytes_valid_edges() {
        assert_eq!(NatVal::from_decimal_bytes(b"0"), Some(n(0)));
        assert_eq!(NatVal::from_decimal_bytes(b"0000"), Some(n(0)));
        assert_eq!(NatVal::from_decimal_bytes(b"007"), Some(n(7)));
        assert_eq!(NatVal::from_decimal_bytes(b"1"), Some(n(1)));
        assert_eq!(
            NatVal::from_decimal_bytes(b"9999999999999999999"),
            Some(n(9_999_999_999_999_999_999))
        );

        // Exact u64::MAX (20 digits) -> Small
        let max = NatVal::from_decimal_bytes(b"18446744073709551615").unwrap();
        assert!(max.is_small());
        assert_eq!(max, n(u64::MAX));

        // u64::MAX + 1 (20 digits) -> Big
        let max_p1 = NatVal::from_decimal_bytes(b"18446744073709551616").unwrap();
        assert!(!max_p1.is_small());
        assert_eq!(max_p1, n128(1u128 << 64));

        // 21 digits (10^20) -> Big
        let p20 = NatVal::from_decimal_bytes(b"100000000000000000000").unwrap();
        assert!(!p20.is_small());
        assert_eq!(p20, n(10).pow(&n(20)));

        // Leading zeros + 40-digit number
        let big40 =
            NatVal::from_decimal_bytes(b"0001234567890123456789012345678901234567890").unwrap();
        assert_eq!(
            big40.to_string(),
            "1234567890123456789012345678901234567890"
        );
    }

    #[test]
    fn test_18_from_decimal_bytes_invalid_inputs() {
        assert_eq!(NatVal::from_decimal_bytes(b""), None);
        assert_eq!(NatVal::from_decimal_bytes(b" "), None);
        assert_eq!(NatVal::from_decimal_bytes(b"-1"), None);
        assert_eq!(NatVal::from_decimal_bytes(b"+1"), None);
        assert_eq!(NatVal::from_decimal_bytes(b"12a34"), None);
        assert_eq!(NatVal::from_decimal_bytes(b"00a"), None);
        assert_eq!(NatVal::from_decimal_bytes(b"1844674407370955161a"), None);
        assert_eq!(
            NatVal::from_decimal_bytes(b"1234567890123456789012345x"),
            None
        );
        assert_eq!(NatVal::from_decimal_bytes(b"123\n"), None);
    }

    #[test]
    fn test_19_from_lit_parts_inline_and_cold_bignat() {
        let cold = vec![BigUint::from(1u128 << 64), BigUint::from(42u64)];
        // Inline u64: c == 0
        let v_inline = NatVal::from_lit_parts(0xDEAD_BEEF, 0x1234_5678, 0, &cold);
        assert_eq!(v_inline, n(0x1234_5678_DEAD_BEEF));

        // Cold BigNat: c == 1 -> cold[0] = 2^64 (stays Big)
        let v_big = NatVal::from_lit_parts(0, 0, 1, &cold);
        assert!(!v_big.is_small());
        assert_eq!(v_big, n128(1u128 << 64));

        // Cold BigNat that fits in u64: c == 2 -> cold[1] = 42 (demoted to Small)
        let v_demoted = NatVal::from_lit_parts(0, 0, 2, &cold);
        assert!(v_demoted.is_small());
        assert_eq!(v_demoted, n(42));
    }

    #[test]
    fn test_20_hash_and_eq_consistency() {
        use rustc_hash::FxHashMap;
        let mut map = FxHashMap::default();
        let a = n(u64::MAX);
        let b = n128(1u128 << 64);
        map.insert(a.clone(), "max");
        map.insert(b.clone(), "two64");

        // Reconstructed via arithmetic must hash & compare identically
        assert_eq!(map.get(&b.pred()), Some(&"max"));
        assert_eq!(map.get(&a.succ()), Some(&"two64"));
        assert_eq!(map.get(&n(2).pow(&n(64))), Some(&"two64"));
    }

    #[test]
    fn test_21_display_roundtrip_with_from_decimal_bytes() {
        let samples = [
            n(0),
            n(1),
            n(999_999),
            n(u64::MAX),
            n128(1u128 << 64),
            n(10).pow(&n(50)).sub(&n(1)),
            n(2).pow(&n(256)),
        ];
        for v in samples {
            let s = v.to_string();
            let parsed = NatVal::from_decimal_bytes(s.as_bytes()).unwrap();
            assert_eq!(parsed, v);
        }
    }

    #[test]
    fn test_22_shift_div_mul_identities_across_boundary() {
        // For all x and k: (x << k) >> k == x, x << k == x * 2^k, x >> k == x / 2^k
        let xs = [
            n(0),
            n(1),
            n(0xABCD_1234),
            n(u64::MAX),
            n(2).pow(&n(70)).add(&n(12345)),
        ];
        for x in &xs {
            for k in [0u64, 1, 7, 32, 63, 64, 65, 100] {
                let kv = n(k);
                let two_k = n(2).pow(&kv);
                let shl = x.shift_left(&kv);
                assert_eq!(shl, x.mul(&two_k));
                assert_eq!(shl.shift_right(&kv), *x);
                assert_eq!(x.shift_right(&kv), x.div(&two_k));
            }
        }
    }

    #[test]
    fn test_23_bitwise_de_morgan_and_identities_big() {
        let a = dec("1234567890123456789012345678901234567890");
        let b = dec("9876543210987654321098765432109876543210");
        // (a & b) + (a | b) == a + b
        assert_eq!(a.land(&b).add(&a.lor(&b)), a.add(&b));
        // (a ^ b) + 2 * (a & b) == a + b
        assert_eq!(a.xor(&b).add(&a.land(&b).mul(&n(2))), a.add(&b));
        // (a ^ b) ^ b == a
        assert_eq!(a.xor(&b).xor(&b), a);
    }

    #[test]
    fn test_24_gcd_divisibility_and_coprimality_big() {
        let a = dec("314159265358979323846264338327950288");
        let b = dec("271828182845904523536028747135266249");
        let g = a.gcd(&b);
        assert_eq!(a.mod_(&g), n(0));
        assert_eq!(b.mod_(&g), n(0));
        // (a / g) and (b / g) must be coprime!
        assert_eq!(a.div(&g).gcd(&b.div(&g)), n(1));
    }

    #[test]
    fn test_25_large_multi_chunk_decimal_parsing() {
        // 100-digit decimal string (tests 6 chunks of 19 + remainder)
        let s = "9876543210".repeat(10);
        let v = NatVal::from_decimal_bytes(s.as_bytes()).unwrap();
        assert!(!v.is_small());
        assert_eq!(v.to_string(), s);
        // Verify arithmetic on 100-digit value: (v + 1) - 1 == v
        assert_eq!(v.succ().pred(), v);
    }

    #[test]
    fn issue270_pow_odd_u64_early_stops_on_bit_cap() {
        // `7^8_000_000`: `base_bits = 3`, `(3 - 1) * 8_000_000 = 16_000_000 < 16_777_216`,
        // so it bypasses `pow_result_exceeds_bit_cap`, while actual bit-width is ~22.46M bits
        // (> MAX_NAT_RESULT_BITS). With loop early-stop, this must return `None` in < 50ms
        // instead of computing a full 22.5M-bit FFT square!
        let start = std::time::Instant::now();
        assert_eq!(
            NatVal::Small(7).checked_pow(&NatVal::Small(8_000_000)),
            None
        );
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(100),
            "pow(7, 8_000_000) should early-stop rapidly, took {elapsed:?}"
        );

        // Also test shifted odd base `(7 << 10) ^ 1_500_000`: shift = 15_000_000,
        // `7^1_500_000` has ~4.21M bits => total ~19.21M > 16.77M bits.
        let start2 = std::time::Instant::now();
        assert_eq!(
            NatVal::Small(7 << 10).checked_pow(&NatVal::Small(1_500_000)),
            None
        );
        let elapsed2 = start2.elapsed();
        assert!(
            elapsed2 < std::time::Duration::from_millis(100),
            "pow(7<<10, 1_500_000) should early-stop rapidly, took {elapsed2:?}"
        );

        // Exact boundary sanity: values under `MAX_NAT_RESULT_BITS` still succeed accurately.
        let ok = NatVal::Small(7).checked_pow(&NatVal::Small(500)).unwrap();
        assert_eq!(ok.to_biguint(), BigUint::from(7u64).pow(500));
    }
}
