//! Black-box boundary & regression tests for `sieve::kernel::level`
//! and `sieve::kernel::nat_fast`.

use std::cmp::Ordering;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use num_bigint::BigUint;
use sieve::kernel::level::{Levels, U as LId};
use sieve::kernel::nat_fast::{gcd_u64, NatVal};

fn nat(v: u64) -> NatVal {
    NatVal::from_u64(v)
}

fn nat128(v: u128) -> NatVal {
    NatVal::from_u128(v)
}

fn dec(s: &str) -> NatVal {
    NatVal::from_decimal_bytes(s.as_bytes()).expect("valid decimal literal")
}

fn hash_of<T: Hash>(val: &T) -> u64 {
    let mut h = DefaultHasher::new();
    val.hash(&mut h);
    h.finish()
}

// ============================================================================
// NatVal Boundary Tests
// ============================================================================

#[test]
fn nat_u64_max_promotion_to_big_across_ops() {
    let max = nat(u64::MAX);
    assert!(max.is_small());
    assert!(!max.is_zero());
    assert!(!max.is_one());
    assert_eq!(max.to_u64(), Some(u64::MAX));
    assert_eq!(max.to_u128(), Some(u64::MAX as u128));
    assert_eq!(max.to_u32_parts(), Some((u32::MAX, u32::MAX)));
    assert_eq!(max.bit_len(), 64);

    let expected_2_64 = nat128((u64::MAX as u128) + 1);
    assert!(!expected_2_64.is_small());
    assert_eq!(expected_2_64.to_u64(), None);
    assert_eq!(expected_2_64.to_u32_parts(), None);
    assert_eq!(expected_2_64.to_u128(), Some(1u128 << 64));
    assert_eq!(expected_2_64.bit_len(), 65);

    // succ(u64::MAX) -> Big(2^64)
    let from_succ = max.succ();
    assert!(!from_succ.is_small());
    assert_eq!(from_succ, expected_2_64);

    // add(u64::MAX, 1) -> Big(2^64)
    let from_add = max.add(&NatVal::ONE);
    assert!(!from_add.is_small());
    assert_eq!(from_add, expected_2_64);

    // mul(2^32, 2^32 - 1) stays Small; mul(2^32, 2^32) -> Big(2^64)
    let two32 = nat(1u64 << 32);
    let below = two32.mul(&nat((1u64 << 32) - 1));
    assert!(below.is_small());
    let from_mul = two32.mul(&two32);
    assert!(!from_mul.is_small());
    assert_eq!(from_mul, expected_2_64);

    // pow(2, 63) stays Small; pow(2, 64) -> Big(2^64)
    let p63 = nat(2).checked_pow(&nat(63)).unwrap();
    assert!(p63.is_small());
    assert_eq!(p63, nat(1u64 << 63));
    let from_pow = nat(2).checked_pow(&nat(64)).unwrap();
    assert!(!from_pow.is_small());
    assert_eq!(from_pow, expected_2_64);

    // shift_left(1, 63) stays Small; shift_left(1, 64) -> Big(2^64)
    let shl63 = NatVal::ONE.checked_shift_left(&nat(63)).unwrap();
    assert!(shl63.is_small());
    let from_shl = NatVal::ONE.checked_shift_left(&nat(64)).unwrap();
    assert!(!from_shl.is_small());
    assert_eq!(from_shl, expected_2_64);

    // Decimal boundary: 18446744073709551615 (Small) vs 18446744073709551616 (Big)
    let dec_max = dec("18446744073709551615");
    assert!(dec_max.is_small());
    assert_eq!(dec_max, max);
    let dec_max_p1 = dec("18446744073709551616");
    assert!(!dec_max_p1.is_small());
    assert_eq!(dec_max_p1, expected_2_64);
}

#[test]
fn nat_demotion_back_to_small_on_sub_div_mod_xor_shift_right_and_more() {
    let max = nat(u64::MAX);
    let two64 = nat128(1u128 << 64);
    let two64_plus_42 = nat128((1u128 << 64) + 42);

    // pred(2^64) -> Small(u64::MAX)
    let pred_res = two64.pred();
    assert!(pred_res.is_small());
    assert_eq!(pred_res, max);

    // sub: Big - Small and Big - Big demote to Small when <= u64::MAX
    let sub_small = two64.sub(&NatVal::ONE);
    assert!(sub_small.is_small());
    assert_eq!(sub_small, max);

    let sub_big = two64_plus_42.sub(&two64);
    assert!(sub_big.is_small());
    assert_eq!(sub_big, nat(42));

    let sub_eq = two64.sub(&two64);
    assert!(sub_eq.is_small());
    assert_eq!(sub_eq, NatVal::ZERO);

    // div: Big / Small and Big / Big demote to Small when <= u64::MAX
    let div_small = two64.div(&nat(2));
    assert!(div_small.is_small());
    assert_eq!(div_small, nat(1u64 << 63));

    let div_big = two64_plus_42.div(&two64);
    assert!(div_big.is_small());
    assert_eq!(div_big, NatVal::ONE);

    let div_smaller = max.div(&two64);
    assert!(div_smaller.is_small());
    assert_eq!(div_smaller, NatVal::ZERO);

    // mod_: Big % Small and Big % Big demote to Small
    let mod_small = two64_plus_42.mod_(&nat(100));
    assert!(mod_small.is_small());
    assert_eq!(
        mod_small,
        nat((two64_plus_42.to_u128().unwrap() % 100) as u64)
    );

    let mod_big = two64_plus_42.mod_(&two64);
    assert!(mod_big.is_small());
    assert_eq!(mod_big, nat(42));

    let mod_one = two64.mod_(&NatVal::ONE);
    assert!(mod_one.is_small());
    assert_eq!(mod_one, NatVal::ZERO);

    // xor: Big ^ Big canceling high bits demotes to Small
    let b1 = nat128((1u128 << 64) | 0xA5A5_00FF);
    let b2 = nat128((1u128 << 64) | 0x5A5A_00F0);
    let xor_res = b1.xor(&b2);
    assert!(xor_res.is_small());
    assert_eq!(xor_res, nat(0xFFFF_000F));

    let xor_self = two64.xor(&two64);
    assert!(xor_self.is_small());
    assert_eq!(xor_self, NatVal::ZERO);

    // Mixed Small ^ Big stays Big
    let xor_mixed = b1.xor(&nat(0xFF));
    assert!(!xor_mixed.is_small());
    assert_eq!(xor_mixed, nat128((1u128 << 64) | 0xA5A5_0000));

    // shift_right: Big >> k demotes to Small
    let shr1 = two64.shift_right(&NatVal::ONE);
    assert!(shr1.is_small());
    assert_eq!(shr1, nat(1u64 << 63));

    let shr64 = two64.shift_right(&nat(64));
    assert!(shr64.is_small());
    assert_eq!(shr64, NatVal::ONE);

    let shr65 = two64.shift_right(&nat(65));
    assert!(shr65.is_small());
    assert_eq!(shr65, NatVal::ZERO);

    // land: Big & Big canceling high bits and Small & Big demote to Small
    let and_big = nat128((1u128 << 64) | 0xFF).land(&nat128((2u128 << 64) | 0x0F));
    assert!(and_big.is_small());
    assert_eq!(and_big, nat(0x0F));
    let and_mixed = max.land(&two64);
    assert!(and_mixed.is_small());
    assert_eq!(and_mixed, NatVal::ZERO);

    // gcd: Big & Big with small gcd demotes to Small
    let g1 = nat(2).checked_pow(&nat(80)).unwrap().add(&nat(9));
    let g2 = nat(2).checked_pow(&nat(80)).unwrap().add(&nat(19));
    let g = g1.gcd(&g2);
    assert!(g.is_small());
    assert_eq!(g, nat(5));

    // Constructors demote <= u64::MAX
    let from_big = NatVal::from_biguint(BigUint::from(u64::MAX));
    assert!(from_big.is_small());
    assert_eq!(from_big, max);

    let cold = vec![BigUint::from(42u64), BigUint::from(1u128 << 64)];
    let lit_demoted = NatVal::from_lit_parts(0, 0, 1, &cold);
    assert!(lit_demoted.is_small());
    assert_eq!(lit_demoted, nat(42));
    let lit_big = NatVal::from_lit_parts(0, 0, 2, &cold);
    assert!(!lit_big.is_small());
    assert_eq!(lit_big, two64);
}

#[test]
fn nat_total_div_mod_zero_and_truncating_sub() {
    let big = dec("340282366920938463463374607431768211457"); // 2^128 + 1
    let two64 = nat128(1u128 << 64);

    // div(x, 0) == 0
    assert_eq!(NatVal::ZERO.div(&NatVal::ZERO), NatVal::ZERO);
    assert_eq!(NatVal::ONE.div(&NatVal::ZERO), NatVal::ZERO);
    assert_eq!(nat(u64::MAX).div(&NatVal::ZERO), NatVal::ZERO);
    assert_eq!(two64.div(&NatVal::ZERO), NatVal::ZERO);
    assert_eq!(big.div(&NatVal::ZERO), NatVal::ZERO);

    // mod_(x, 0) == x
    assert_eq!(NatVal::ZERO.mod_(&NatVal::ZERO), NatVal::ZERO);
    assert_eq!(NatVal::ONE.mod_(&NatVal::ZERO), NatVal::ONE);
    assert_eq!(nat(u64::MAX).mod_(&NatVal::ZERO), nat(u64::MAX));
    assert_eq!(two64.mod_(&NatVal::ZERO), two64);
    assert_eq!(big.mod_(&NatVal::ZERO), big);

    // sub(0, x) == 0 and pred(0) == 0
    assert_eq!(NatVal::ZERO.pred(), NatVal::ZERO);
    assert_eq!(NatVal::ZERO.sub(&NatVal::ZERO), NatVal::ZERO);
    assert_eq!(NatVal::ZERO.sub(&NatVal::ONE), NatVal::ZERO);
    assert_eq!(NatVal::ZERO.sub(&nat(u64::MAX)), NatVal::ZERO);
    assert_eq!(NatVal::ZERO.sub(&two64), NatVal::ZERO);
    assert_eq!(NatVal::ZERO.sub(&big), NatVal::ZERO);
    assert_eq!(nat(u64::MAX).sub(&two64), NatVal::ZERO);
    assert_eq!(two64.sub(&big), NatVal::ZERO);

    // Euclidean identity b * (a / b) + (a % b) == a across zero and non-zero divisors
    let samples = [
        NatVal::ZERO,
        NatVal::ONE,
        nat(7),
        nat(u64::MAX),
        two64.clone(),
        big.clone(),
    ];
    for a in &samples {
        for b in &samples {
            let q = a.div(b);
            let r = a.mod_(b);
            assert_eq!(b.mul(&q).add(&r), *a);
            if !b.is_zero() {
                assert!(r < *b);
            }
        }
    }
}

#[test]
fn nat_pow_and_checked_pow_boundaries() {
    let huge = dec("99999999999999999999999999999999999999");
    let over_u32 = nat(u32::MAX as u64 + 1);

    // pow(0, 0) == 1
    assert_eq!(NatVal::ZERO.checked_pow(&NatVal::ZERO), Some(NatVal::ONE));

    // pow(0, k >= 1) == 0
    assert_eq!(NatVal::ZERO.checked_pow(&NatVal::ONE), Some(NatVal::ZERO));
    assert_eq!(NatVal::ZERO.checked_pow(&nat(u64::MAX)), Some(NatVal::ZERO));
    assert_eq!(NatVal::ZERO.checked_pow(&huge), Some(NatVal::ZERO));
    assert_eq!(NatVal::ZERO.checked_pow(&over_u32), Some(NatVal::ZERO));

    // pow(1, k) == 1 for all k including u64::MAX and Big
    assert_eq!(NatVal::ONE.checked_pow(&NatVal::ZERO), Some(NatVal::ONE));
    assert_eq!(NatVal::ONE.checked_pow(&nat(u64::MAX)), Some(NatVal::ONE));
    assert_eq!(NatVal::ONE.checked_pow(&huge), Some(NatVal::ONE));

    // x^0 == 1 and x^1 == x
    assert_eq!(nat(u64::MAX).checked_pow(&NatVal::ZERO), Some(NatVal::ONE));
    assert_eq!(huge.checked_pow(&NatVal::ZERO), Some(NatVal::ONE));
    assert_eq!(huge.checked_pow(&NatVal::ONE), Some(huge.clone()));

    // checked_pow DoS bound: base >= 2 with exp > u32::MAX -> None
    assert_eq!(nat(2).checked_pow(&over_u32), None);
    assert_eq!(nat(u64::MAX).checked_pow(&over_u32), None);
    assert_eq!(huge.checked_pow(&over_u32), None);
    assert_eq!(nat(2).checked_pow(&nat(u64::MAX)), None);
    assert_eq!(nat(2).checked_pow(&huge), None);
}

#[test]
fn nat_checked_shift_left_and_shift_right_boundaries() {
    let over_u32 = nat(u32::MAX as u64 + 1);
    let huge = dec("99999999999999999999999999999999999999");
    let two64 = nat128(1u128 << 64);

    // checked_shift_left(0, anything) == Some(Small(0))
    let z0 = NatVal::ZERO.checked_shift_left(&NatVal::ZERO);
    assert_eq!(z0, Some(NatVal::Small(0)));
    let zmax = NatVal::ZERO.checked_shift_left(&nat(u64::MAX));
    assert_eq!(zmax, Some(NatVal::Small(0)));
    assert!(zmax.unwrap().is_small());
    assert_eq!(
        NatVal::ZERO.checked_shift_left(&huge),
        Some(NatVal::Small(0))
    );

    // checked_shift_left(x > 0, > u32::MAX) == None
    assert_eq!(NatVal::ONE.checked_shift_left(&over_u32), None);
    assert_eq!(nat(u64::MAX).checked_shift_left(&over_u32), None);
    assert_eq!(two64.checked_shift_left(&over_u32), None);
    assert_eq!(NatVal::ONE.checked_shift_left(&huge), None);

    // x << 0 == x
    assert_eq!(
        nat(u64::MAX).checked_shift_left(&NatVal::ZERO),
        Some(nat(u64::MAX))
    );
    assert_eq!(two64.checked_shift_left(&NatVal::ZERO), Some(two64.clone()));

    // Bit-width edge for Small -> Big promotion
    assert!(nat(3).checked_shift_left(&nat(62)).unwrap().is_small());
    let s3_63 = nat(3).checked_shift_left(&nat(63)).unwrap();
    assert!(!s3_63.is_small());
    assert_eq!(s3_63, nat128(3u128 << 63));

    // shift_right boundaries (never panics on huge shift amounts)
    assert_eq!(nat(u64::MAX).shift_right(&NatVal::ZERO), nat(u64::MAX));
    assert_eq!(nat(u64::MAX).shift_right(&nat(63)), NatVal::ONE);
    assert_eq!(nat(u64::MAX).shift_right(&nat(64)), NatVal::ZERO);
    assert_eq!(nat(u64::MAX).shift_right(&nat(u64::MAX)), NatVal::ZERO);
    assert_eq!(nat(u64::MAX).shift_right(&huge), NatVal::ZERO);
    assert_eq!(two64.shift_right(&nat(u64::MAX)), NatVal::ZERO);
    assert_eq!(two64.shift_right(&huge), NatVal::ZERO);
}

#[test]
fn nat_remaining_ops_gcd_cmp_bitwise_hash_display_decimal() {
    // gcd & gcd_u64
    assert_eq!(gcd_u64(0, 0), 0);
    assert_eq!(gcd_u64(0, u64::MAX), u64::MAX);
    assert_eq!(gcd_u64(u64::MAX, u64::MAX - 1), 1);
    assert_eq!(nat(48).gcd(&nat(18)), nat(6));
    let big = nat(2).checked_pow(&nat(100)).unwrap();
    assert_eq!(big.gcd(&NatVal::ZERO), big);
    assert_eq!(NatVal::ZERO.gcd(&big), big);
    assert_eq!(big.gcd(&nat(1u64 << 32)), nat(1u64 << 32));
    assert_eq!(nat(1u64 << 32).gcd(&big), nat(1u64 << 32));

    // beq, ble, Ord, PartialOrd
    let two64 = nat128(1u128 << 64);
    assert!(nat(u64::MAX).ble(&two64));
    assert!(!two64.ble(&nat(u64::MAX)));
    assert!(two64.beq(&nat(u64::MAX).succ()));
    assert!(!two64.beq(&nat(u64::MAX)));
    assert_eq!(nat(u64::MAX).cmp(&two64), Ordering::Less);
    assert_eq!(two64.cmp(&nat(u64::MAX)), Ordering::Greater);
    assert_eq!(two64.partial_cmp(&two64), Some(Ordering::Equal));

    // lor & land & xor identities
    let a = dec("123456789012345678901234567890");
    let b = dec("987654321098765432109876543210");
    assert_eq!(a.land(&b).add(&a.lor(&b)), a.add(&b));
    assert_eq!(a.xor(&b).add(&a.land(&b).mul(&nat(2))), a.add(&b));
    assert_eq!(two64.lor(&NatVal::ZERO), two64);
    assert_eq!(NatVal::ZERO.lor(&two64), two64);

    // Hash consistency across promotion/demotion
    assert_eq!(hash_of(&nat(u64::MAX)), hash_of(&two64.pred()));
    assert_eq!(hash_of(&two64), hash_of(&nat(u64::MAX).succ()));

    // Default, From, Display, into_biguint, to_biguint
    assert_eq!(NatVal::default(), NatVal::ZERO);
    assert_eq!(NatVal::from(42u64), nat(42));
    assert_eq!(NatVal::from(1u128 << 64), two64);
    assert_eq!(NatVal::from(BigUint::from(u64::MAX)), nat(u64::MAX));
    assert_eq!(two64.to_string(), "18446744073709551616");
    assert_eq!(two64.to_biguint(), two64.clone().into_biguint());

    // from_decimal_bytes edge cases
    assert_eq!(NatVal::from_decimal_bytes(b""), None);
    assert_eq!(NatVal::from_decimal_bytes(b"0000"), Some(NatVal::ZERO));
    assert_eq!(
        NatVal::from_decimal_bytes(b"00018446744073709551615"),
        Some(nat(u64::MAX))
    );
    assert_eq!(NatVal::from_decimal_bytes(b"1844674407370955161a"), None);
}

// ============================================================================
// Levels Boundary Tests
// ============================================================================

const U_ID: u32 = 1;
const V_ID: u32 = 2;
const W_ID: u32 = 3;
const Z_ID: u32 = 4;

fn add_offset(p: &mut Levels, mut base: LId, k: u32) -> LId {
    for _ in 0..k {
        base = p.succ(base);
    }
    base
}

#[test]
fn level_imax_zero_and_succ_identities() {
    let mut p = Levels::new();
    let zero = 0;
    let one = p.succ(zero);
    let u = p.param(U_ID);
    let v = p.param(V_ID);
    let su = p.succ(u);
    let sv = p.succ(v);

    // imax(u, 0) == 0
    assert_eq!(p.imax(u, zero), zero);
    assert_eq!(p.imax(su, zero), zero);
    assert!(!p.nonzero(zero));
    assert!(!p.nonzero(u));

    // imax(u, succ(v)) == max(u, succ(v))
    let im_sv = p.imax(u, sv);
    let mx_sv = p.max(u, sv);
    assert_eq!(im_sv, mx_sv);
    assert!(p.is_eq(im_sv, mx_sv).unwrap());
    assert!(p.nonzero(im_sv));

    // imax(u, succ(u)) == succ(u)
    assert_eq!(p.imax(u, su), su);

    // imax(0, v) == v, imax(1, v) == v, imax(u, u) == u
    assert_eq!(p.imax(zero, v), v);
    let im_1v = p.imax(one, v);
    assert!(p.is_eq(im_1v, v).unwrap());
    assert_eq!(p.imax(u, u), u);
}

#[test]
fn level_max_idempotency_zero_and_offset_subsumption() {
    let mut p = Levels::default();
    let zero = 0;
    let c2 = add_offset(&mut p, zero, 2);
    let u = p.param(U_ID);
    let v = p.param(V_ID);
    let su = p.succ(u);
    let sv = p.succ(v);
    let u2 = add_offset(&mut p, u, 2);
    let u5 = add_offset(&mut p, u, 5);

    // max(u, u) == u
    assert_eq!(p.max(u, u), u);

    // max(0, u) == u == max(u, 0)
    assert_eq!(p.max(zero, u), u);
    assert_eq!(p.max(u, zero), u);

    // Offset subsumption: max(u + 2, u + 5) == u + 5, max(2, u + 2) == u + 2
    let m_u2_u5 = p.max(u2, u5);
    let m_u5_u2 = p.max(u5, u2);
    let m_c2_u2 = p.max(c2, u2);
    let m_u2_c2 = p.max(u2, c2);
    assert!(p.is_eq(m_u2_u5, u5).unwrap());
    assert!(p.is_eq(m_u5_u2, u5).unwrap());
    assert!(p.is_eq(m_c2_u2, u2).unwrap());
    assert!(p.is_eq(m_u2_c2, u2).unwrap());

    // Common outer Succ extraction: max(succ(u), succ(v)) == succ(max(u, v))
    let m_su_sv = p.max(su, sv);
    let m_uv = p.max(u, v);
    let s_m_uv = p.succ(m_uv);
    assert!(p.is_eq(m_su_sv, s_m_uv).unwrap());
}

#[test]
fn level_is_leq_with_imax_parameter_case_splitting() {
    let mut p = Levels::new();
    let u = p.param(U_ID);
    let v = p.param(V_ID);
    let w = p.param(W_ID);
    let z = p.param(Z_ID);
    let su = p.succ(u);

    // u <= succ(u), not succ(u) <= u
    assert!(p.is_leq(u, su).unwrap());
    assert!(!p.is_leq(su, u).unwrap());

    // imax(u, v) <= max(u, v), NOT max(u, v) <= imax(u, v)
    let im_uv = p.imax(u, v);
    let mx_uv = p.max(u, v);
    assert!(p.is_leq(im_uv, mx_uv).unwrap());
    assert!(!p.is_leq(mx_uv, im_uv).unwrap());
    assert!(!p.is_eq(im_uv, mx_uv).unwrap());

    // u <= imax(succ(u), u) <= succ(u), both strict
    let im_su_u = p.imax(su, u);
    assert!(p.is_leq(u, im_su_u).unwrap());
    assert!(!p.is_leq(im_su_u, u).unwrap());
    assert!(p.is_leq(im_su_u, su).unwrap());
    assert!(!p.is_leq(su, im_su_u).unwrap());

    // Symmetric max equivalence: max(imax(u, v), imax(v, u)) == max(u, v)
    let im_vu = p.imax(v, u);
    let sym = p.max(im_uv, im_vu);
    assert!(p.is_leq(sym, mx_uv).unwrap());
    assert!(p.is_leq(mx_uv, sym).unwrap());
    assert!(p.is_eq(sym, mx_uv).unwrap());

    // Non-associativity of imax: imax(imax(u, v), w) <= imax(u, imax(v, w)), strict
    let im_vw = p.imax(v, w);
    let lhs_assoc = p.imax(im_uv, w);
    let rhs_assoc = p.imax(u, im_vw);
    assert!(p.is_leq(lhs_assoc, rhs_assoc).unwrap());
    assert!(!p.is_leq(rhs_assoc, lhs_assoc).unwrap());

    // Distributivity laws under eq
    let mx_vw = p.max(v, w);
    let im_uw = p.imax(u, w);
    let rdist_lhs = p.imax(u, mx_vw);
    let rdist_rhs = p.max(im_uv, im_uw);
    assert!(p.is_eq(rdist_lhs, rdist_rhs).unwrap());

    let ldist_lhs = p.imax(mx_uv, w);
    let ldist_rhs = p.max(im_uw, im_vw);
    assert!(p.is_eq(ldist_lhs, ldist_rhs).unwrap());

    // Multi-parameter splitting: max(imax(u,v), max(imax(v,w), imax(w,z))) <= max(u, max(v, max(w, z)))
    let im_wz = p.imax(w, z);
    let im_vw_wz = p.max(im_vw, im_wz);
    let chain_im = p.max(im_uv, im_vw_wz);
    let mx_wz = p.max(w, z);
    let mx_vwz = p.max(v, mx_wz);
    let chain_mx = p.max(u, mx_vwz);
    assert!(p.is_leq(chain_im, chain_mx).unwrap());
    assert!(!p.is_leq(chain_mx, chain_im).unwrap());
}

#[test]
fn level_deep_chains_and_diamond_dag() {
    let mut p = Levels::new();
    let u = p.param(U_ID);
    let v = p.param(V_ID);
    let c2 = add_offset(&mut p, 0, 2);

    // 4,000-deep Succ chain (within depth limit 8192)
    let deep_4k = add_offset(&mut p, u, 4_000);
    let deep_4k_1 = p.succ(deep_4k);
    assert!(p.nonzero(deep_4k));
    assert!(p.is_leq(deep_4k, deep_4k_1).unwrap());
    assert!(!p.is_leq(deep_4k_1, deep_4k).unwrap());

    // 10,000-deep Max chain collapses to `u`
    let mut max_chain = 0;
    for i in 0..10_000u32 {
        let term = if i % 250 == 0 { u } else { 0 };
        max_chain = p.max(max_chain, term);
    }
    assert!(p.is_eq(max_chain, u).unwrap());

    // 1,000-deep IMax chain: imax(...imax(2, u)..., u) == imax(2, u)
    let mut imax_chain = c2;
    for _ in 0..1_000 {
        imax_chain = p.imax(imax_chain, u);
    }
    let im_2_u = p.imax(c2, u);
    assert!(p.is_eq(imax_chain, im_2_u).unwrap());
    let mx_2_u = p.max(c2, u);
    assert!(p.is_leq(imax_chain, mx_2_u).unwrap());

    // 1,000-deep diamond DAG (2^1000 paths)
    let base = p.max(u, v);
    let mut dag = base;
    for _ in 0..1_000 {
        dag = p.max(dag, dag);
    }
    assert!(!p.nonzero(dag));
    assert!(p.is_eq(dag, base).unwrap());
}

#[test]
fn level_leq_deep_nested_max_on_1mib_stack() {
    let handle = std::thread::Builder::new()
        .name("level-leq-1mib".into())
        .stack_size(1024 * 1024)
        .spawn(|| {
            // 1. Depth-8,192 left-nested (and right-nested) Max DAG chains:
            // `left < right` keeps `left` on the LHS of `KLevel::Max`, while
            // `w < right` keeps `right` on the RHS, exercising both shapes and
            // `self.le` diamond-sharing at the exact depth limit (8,192).
            let mut p = Levels::new();
            let u = p.param(U_ID);
            let v = p.param(V_ID);
            let w = p.param(W_ID);
            let mut left = u;
            let mut right = v;
            for _ in 0..8_191 {
                let next_left = p.max(left, right);
                let next_right = p.max(right, w);
                left = next_left;
                right = next_right;
            }
            let uv = p.max(u, v);
            let uvw = p.max(uv, w);
            let vw = p.max(v, w);
            let uw = p.max(u, w);
            assert!(p.is_leq(left, uvw).unwrap());
            assert!(!p.is_leq(left, vw).unwrap());
            assert!(!p.is_leq(left, uw).unwrap());
            assert!(p.is_leq(right, vw).unwrap());
            assert!(!p.is_leq(right, w).unwrap());

            // Depth 8,193 exceeds the comparison depth limit -> Declined.
            let over_left = p.max(left, right);
            let err = p.is_leq(over_left, uvw).unwrap_err();
            assert_eq!(err.code, "DECLINED");

            // 2. Non-diamond left-nested Max chain of 8,192 distinct fresh params.
            let mut p = Levels::new();
            let first = p.param(100);
            let mut acc = first;
            let mut last = first;
            for i in 1..8_192u32 {
                let fresh = p.param(100 + i);
                acc = p.max(acc, fresh);
                last = fresh;
            }
            assert!(!p.is_leq(acc, last).unwrap());
            assert!(!p.is_leq(acc, first).unwrap());
            let extra = p.param(100 + 8_192);
            let over = p.max(acc, extra);
            assert_eq!(p.is_leq(over, extra).unwrap_err().code, "DECLINED");

            // 3. Non-diamond left-nested Max chain: verify every leaf is checked
            // (true when all match, false when first or last leaf is omitted).
            let mut p = Levels::new();
            let mut acc = p.param(1_000);
            let mut leaves = vec![acc];
            for i in 1..256u32 {
                let fresh = p.param(1_000 + i);
                leaves.push(fresh);
                acc = p.max(acc, fresh);
            }
            let mut rhs_all = 0;
            for &leaf in leaves.iter().rev() {
                rhs_all = p.max(rhs_all, leaf);
            }
            assert!(p.is_leq(acc, rhs_all).unwrap());
            let mut rhs_missing_last = 0;
            for &leaf in leaves[..255].iter().rev() {
                rhs_missing_last = p.max(rhs_missing_last, leaf);
            }
            assert!(!p.is_leq(acc, rhs_missing_last).unwrap());
            let mut rhs_missing_first = 0;
            for &leaf in leaves[1..].iter().rev() {
                rhs_missing_first = p.max(rhs_missing_first, leaf);
            }
            assert!(!p.is_leq(acc, rhs_missing_first).unwrap());

            // 4. `Succ`-under-`Max` peeling preserves exact results.
            let mut p = Levels::new();
            let u = p.param(U_ID);
            let v = p.param(V_ID);
            let w = p.param(W_ID);
            let uv = p.max(u, v);
            let uvw = p.max(uv, w);
            let su = p.succ(u);
            let sv = p.succ(v);
            let sw = p.succ(w);
            let s_uv = p.succ(uv);
            let s_uvw = p.succ(uvw);
            let lhs = p.max(s_uv, sw);
            assert!(p.is_leq(lhs, s_uvw).unwrap());
            let m_su_sv = p.max(su, sv);
            assert!(!p.is_leq(lhs, m_su_sv).unwrap());
        })
        .expect("spawn 1 MiB stack thread");
    handle
        .join()
        .expect("deep Max test should not overflow stack");
}

fn guarded_succ_pair(p: &mut Levels, base_param: u32, count: u32, include_x: bool) -> (LId, LId) {
    let x = p.param(base_param);
    let sx = p.succ(x);
    let mut lhs_inner = 0;
    let mut rhs = if include_x { sx } else { 0 };
    for i in 0..count {
        let g = p.param(base_param + 1 + i);
        let im = p.imax(x, g);
        lhs_inner = p.max(lhs_inner, im);
        let sg = p.succ(g);
        rhs = p.max(rhs, sg);
    }
    // Include a bare non-`Succ` parameter `z` on both sides so `Levels::max`
    // normalization (`max(Succ(a), Succ(b)) -> Succ(max(a, b))`) does not peel
    // the outer `Succ` and trivialize the `decide` branch/depth budget stress test.
    let z = p.param(base_param + 1 + count);
    let s_lhs = p.succ(lhs_inner);
    (p.max(s_lhs, z), p.max(rhs, z))
}

#[test]
fn level_decide_imax_branch_and_depth_budget_on_1mib_stack() {
    let handle = std::thread::Builder::new()
        .name("level-imax-1mib".into())
        .stack_size(1024 * 1024)
        .spawn(|| {
            // 1. 32 distinct undecided `IMax` guards wrapped in `succ` on the LHS
            // (with `max` on RHS so outer `Succ` is not peeled): every branch holds,
            // so the exponential `2^32` search must be declined by the branch budget.
            let mut p = Levels::new();
            let (lhs, rhs) = guarded_succ_pair(&mut p, 10, 32, true);
            let err = p.is_leq(lhs, rhs).unwrap_err();
            assert_eq!(err.code, "DECLINED");
            assert!(
                err.detail.contains("branch limit"),
                "unexpected decline detail: {}",
                err.detail
            );

            // 2. When the inequality is false (missing `succ(x)` on RHS), DFS exits
            // with `Ok(false)` quickly without exhausting the branch budget.
            let mut p = Levels::new();
            let (lhs_false, rhs_false) = guarded_succ_pair(&mut p, 10, 32, false);
            assert!(!p.is_leq(lhs_false, rhs_false).unwrap());

            // 3. 600 distinct undecided guards hit the split depth limit (512) without
            // overflowing the 1 MiB thread stack.
            let mut p = Levels::new();
            let (lhs_deep, rhs_deep) = guarded_succ_pair(&mut p, 100, 600, true);
            let err = p.is_leq(lhs_deep, rhs_deep).unwrap_err();
            assert_eq!(err.code, "DECLINED");
            assert!(
                err.detail.contains("depth limit"),
                "unexpected decline detail: {}",
                err.detail
            );

            // 4. Budget is shared across `Max` fanout: three independent 12-guard
            // obligations exceed 16,384 total split branches in one `is_leq` call.
            let mut p = Levels::new();
            let (l1, r1) = guarded_succ_pair(&mut p, 1_000, 12, true);
            let (l2, r2) = guarded_succ_pair(&mut p, 2_000, 12, true);
            let (l3, r3) = guarded_succ_pair(&mut p, 3_000, 12, true);
            let l12 = p.max(l1, l2);
            let l123 = p.max(l12, l3);
            let r12 = p.max(r1, r2);
            let r123 = p.max(r12, r3);
            let err = p.is_leq(l123, r123).unwrap_err();
            assert_eq!(err.code, "DECLINED");
            assert!(
                err.detail.contains("branch limit"),
                "unexpected decline detail: {}",
                err.detail
            );

            // 5. Small nested `IMax` obligations (including undecided RHS guards)
            // preserve exact semantics with `flatten` early-return.
            let mut p = Levels::new();
            let (lhs_ok, rhs_ok) = guarded_succ_pair(&mut p, 10, 6, true);
            assert!(p.is_leq(lhs_ok, rhs_ok).unwrap());
            let u = p.param(U_ID);
            let v = p.param(V_ID);
            let x = p.param(W_ID);
            let y = p.param(Z_ID);
            let im_xu = p.imax(x, u);
            let im_yv = p.imax(y, v);
            let im_xv = p.imax(x, v);
            let im_yu = p.imax(y, u);
            let m_a = p.max(im_xu, im_yv);
            let lhs_a = p.succ(m_a);
            let s_xu = p.succ(im_xu);
            let s_yv = p.succ(im_yv);
            let s_xv = p.succ(im_xv);
            let s_yu = p.succ(im_yu);
            let rhs_same = p.max(s_xu, s_yv);
            let rhs_swap = p.max(s_xv, s_yu);
            assert!(p.is_leq(lhs_a, rhs_same).unwrap());
            assert!(p.is_eq(lhs_a, rhs_same).unwrap());
            assert!(!p.is_leq(lhs_a, rhs_swap).unwrap());
            assert!(!p.is_leq(lhs_a, s_xu).unwrap());
        })
        .expect("spawn 1 MiB stack thread");
    handle
        .join()
        .expect("IMax budget test should not overflow stack");
}

// ============================================================================
// #507 Complete Finite-Assignment Oracle for Mixed IMax + Large Succ Offsets
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum RawLevel {
    Zero,
    Param(u32),
    Succ(usize),
    Max(usize, usize),
    IMax(usize, usize),
}

#[derive(Debug)]
struct LevelCounterexample {
    pos_mask: u32,
    assignment: Vec<(u32, u32)>,
    lhs_val: u32,
    rhs_val: u32,
}

fn raw_max_succ_depth(nodes: &[RawLevel], root: usize, memo: &mut [Option<u32>]) -> u32 {
    if let Some(d) = memo[root] {
        return d;
    }
    let d = match nodes[root] {
        RawLevel::Zero | RawLevel::Param(_) => 0,
        RawLevel::Succ(x) => raw_max_succ_depth(nodes, x, memo) + 1,
        RawLevel::Max(x, y) | RawLevel::IMax(x, y) => {
            raw_max_succ_depth(nodes, x, memo).max(raw_max_succ_depth(nodes, y, memo))
        }
    };
    memo[root] = Some(d);
    d
}

/// Independent concrete evaluator over a raw level DAG (never invokes production
/// `flatten`, `positive`, `at`, or `HIGH_VALUE`).
fn eval_raw_level(
    nodes: &[RawLevel],
    root: usize,
    params: &[u32],
    vals: &[u32],
    memo: &mut [Option<u32>],
) -> u32 {
    if let Some(v) = memo[root] {
        return v;
    }
    let v = match nodes[root] {
        RawLevel::Zero => 0,
        RawLevel::Param(p) => {
            let idx = params
                .iter()
                .position(|&x| x == p)
                .expect("raw param present in params");
            vals[idx]
        }
        RawLevel::Succ(x) => eval_raw_level(nodes, x, params, vals, memo) + 1,
        RawLevel::Max(x, y) => eval_raw_level(nodes, x, params, vals, memo)
            .max(eval_raw_level(nodes, y, params, vals, memo)),
        RawLevel::IMax(x, y) => {
            let r = eval_raw_level(nodes, y, params, vals, memo);
            if r == 0 {
                0
            } else {
                r.max(eval_raw_level(nodes, x, params, vals, memo))
            }
        }
    };
    memo[root] = Some(v);
    v
}

/// Complete finite-assignment oracle for `lhs <= rhs` over all `N^k`:
/// Let `D` be the max `Succ` count along any root-to-leaf path in `lhs` and `rhs`.
/// For every positive-parameter subset `S ⊆ params`, test the base point
/// (`p ∈ S => 1, else 0`) and each single-lift point (`q ∈ S => D + 2`, others in `S => 1`).
/// Returns `Ok(())` iff `lhs <= rhs` universally, or `Err(counterexample)` with a concrete
/// witnessing assignment where `lhs_val > rhs_val`.
fn oracle_raw_leq_with_high(
    nodes: &[RawLevel],
    lhs: usize,
    rhs: usize,
    params: &[u32],
    high: u32,
) -> Result<(), LevelCounterexample> {
    assert!(
        params.len() <= 6,
        "finite oracle expects <= 6 parameters (<= 256 assignments)"
    );
    let mut vals = vec![0u32; params.len()];
    let mut eval_memo = vec![None; nodes.len()];

    let mut check_point = |mask: u32, vals: &[u32]| -> Result<(), LevelCounterexample> {
        eval_memo.fill(None);
        let lv = eval_raw_level(nodes, lhs, params, vals, &mut eval_memo);
        let rv = eval_raw_level(nodes, rhs, params, vals, &mut eval_memo);
        if lv > rv {
            return Err(LevelCounterexample {
                pos_mask: mask,
                assignment: params.iter().copied().zip(vals.iter().copied()).collect(),
                lhs_val: lv,
                rhs_val: rv,
            });
        }
        Ok(())
    };

    for mask in 0u32..(1u32 << params.len()) {
        for (i, slot) in vals.iter_mut().enumerate() {
            *slot = u32::from(((mask >> i) & 1) != 0);
        }
        check_point(mask, &vals)?;
        for i in 0..params.len() {
            if ((mask >> i) & 1) != 0 {
                vals[i] = high;
                check_point(mask, &vals)?;
                vals[i] = 1;
            }
        }
    }
    Ok(())
}

fn oracle_raw_leq(
    nodes: &[RawLevel],
    lhs: usize,
    rhs: usize,
    params: &[u32],
) -> Result<(), LevelCounterexample> {
    let mut depth_memo = vec![None; nodes.len()];
    let max_d = raw_max_succ_depth(nodes, lhs, &mut depth_memo).max(raw_max_succ_depth(
        nodes,
        rhs,
        &mut depth_memo,
    ));
    oracle_raw_leq_with_high(nodes, lhs, rhs, params, max_d + 2)
}

fn lower_raw_dag(p: &mut Levels, nodes: &[RawLevel]) -> Vec<LId> {
    let mut out = Vec::with_capacity(nodes.len());
    for &node in nodes {
        let id = match node {
            RawLevel::Zero => 0,
            RawLevel::Param(pid) => p.param(pid),
            RawLevel::Succ(x) => p.succ(out[x]),
            RawLevel::Max(x, y) => p.max(out[x], out[y]),
            RawLevel::IMax(x, y) => p.imax(out[x], out[y]),
        };
        out.push(id);
    }
    out
}

fn raw_add_succ(nodes: &mut Vec<RawLevel>, mut base: usize, k: u32) -> usize {
    for _ in 0..k {
        let id = nodes.len();
        nodes.push(RawLevel::Succ(base));
        base = id;
    }
    base
}

fn verify_raw_pair_against_oracle(
    label: &str,
    nodes: &[RawLevel],
    lhs: usize,
    rhs: usize,
    params: &[u32],
    warm_pool: &mut Levels,
) {
    let exp_lr = oracle_raw_leq(nodes, lhs, rhs, params);
    let exp_rl = oracle_raw_leq(nodes, rhs, lhs, params);
    let exp_eq = exp_lr.is_ok() && exp_rl.is_ok();

    // 1. Fresh pool (cold cache miss)
    let mut fresh = Levels::new();
    let f_ids = lower_raw_dag(&mut fresh, nodes);
    let got_lr_fresh = fresh.is_leq(f_ids[lhs], f_ids[rhs]).unwrap();
    let got_rl_fresh = fresh.is_leq(f_ids[rhs], f_ids[lhs]).unwrap();
    let got_eq_fresh = fresh.is_eq(f_ids[lhs], f_ids[rhs]).unwrap();
    assert_eq!(
        got_lr_fresh,
        exp_lr.is_ok(),
        "[{label}] fresh is_leq(lhs, rhs) mismatch: prod={got_lr_fresh}, oracle={exp_lr:?}, nodes={nodes:?}"
    );
    assert_eq!(
        got_rl_fresh,
        exp_rl.is_ok(),
        "[{label}] fresh is_leq(rhs, lhs) mismatch: prod={got_rl_fresh}, oracle={exp_rl:?}, nodes={nodes:?}"
    );
    assert_eq!(
        got_eq_fresh, exp_eq,
        "[{label}] fresh is_eq(lhs, rhs) mismatch: prod={got_eq_fresh}, oracle_lr={exp_lr:?}, oracle_rl={exp_rl:?}"
    );

    // 2. Warm pool (replayed twice to verify cache-miss and cache-hit parity)
    let w_ids = lower_raw_dag(warm_pool, nodes);
    for replay in 0..2 {
        let got_lr = warm_pool.is_leq(w_ids[lhs], w_ids[rhs]).unwrap();
        let got_rl = warm_pool.is_leq(w_ids[rhs], w_ids[lhs]).unwrap();
        let got_eq = warm_pool.is_eq(w_ids[lhs], w_ids[rhs]).unwrap();
        assert_eq!(
            got_lr,
            exp_lr.is_ok(),
            "[{label}] warm(replay={replay}) is_leq(lhs, rhs) mismatch: prod={got_lr}, oracle={exp_lr:?}"
        );
        assert_eq!(
            got_rl,
            exp_rl.is_ok(),
            "[{label}] warm(replay={replay}) is_leq(rhs, lhs) mismatch: prod={got_rl}, oracle={exp_rl:?}"
        );
        assert_eq!(
            got_eq, exp_eq,
            "[{label}] warm(replay={replay}) is_eq(lhs, rhs) mismatch"
        );
    }
}

#[test]
fn issue507_complete_finite_assignment_oracle_mixed_imax_and_large_succ() {
    let mut warm = Levels::new();

    // 1. Targeted 63/64/65 Succ-offset boundary regressions that fool fixed grids up to 64,
    //    such as `u <= max(65, imax(u, v))` (counterexample `u = 67, v = 0`).
    for offset in [63u32, 64, 65] {
        let mut nodes = vec![RawLevel::Zero, RawLevel::Param(1), RawLevel::Param(2)];
        let c_off = raw_add_succ(&mut nodes, 0, offset);
        let im_uv = nodes.len();
        nodes.push(RawLevel::IMax(1, 2));
        let rhs = nodes.len();
        nodes.push(RawLevel::Max(c_off, im_uv));

        let ce = oracle_raw_leq(&nodes, 1, rhs, &[1, 2])
            .expect_err("u <= max(k, imax(u, v)) must be falsified when v = 0 and u > k");
        assert_eq!(ce.pos_mask, 1);
        assert!(ce.lhs_val > ce.rhs_val);
        assert_eq!(ce.assignment[1], (2, 0));
        assert!(ce.assignment[0].1 > offset);
        verify_raw_pair_against_oracle(
            &format!("u_vs_max_{offset}_imax_uv"),
            &nodes,
            1,
            rhs,
            &[1, 2],
            &mut warm,
        );

        // `u + offset <= max(offset, imax(u + offset, v))` must also be false when v = 0,
        // while `imax(u + offset, v) <= max(offset, imax(u + offset, v))` is true.
        let u_off = raw_add_succ(&mut nodes, 1, offset);
        let im_uoff_v = nodes.len();
        nodes.push(RawLevel::IMax(u_off, 2));
        let rhs2 = nodes.len();
        nodes.push(RawLevel::Max(c_off, im_uoff_v));
        assert!(oracle_raw_leq(&nodes, u_off, rhs2, &[1, 2]).is_err());
        assert!(oracle_raw_leq(&nodes, im_uoff_v, rhs2, &[1, 2]).is_ok());
        verify_raw_pair_against_oracle(
            &format!("uoff_vs_max_{offset}_imax"),
            &nodes,
            u_off,
            rhs2,
            &[1, 2],
            &mut warm,
        );
        verify_raw_pair_against_oracle(
            &format!("imax_uoff_vs_max_{offset}"),
            &nodes,
            im_uoff_v,
            rhs2,
            &[1, 2],
            &mut warm,
        );
    }

    // 2. Nested IMax guards, parameter-order permutations, shared DAG subgraphs, 6 params.
    {
        let params = [11u32, 22, 33, 44, 55, 66];
        let mut nodes = vec![RawLevel::Zero];
        let p_idx: Vec<usize> = params
            .iter()
            .map(|&pid| {
                let id = nodes.len();
                nodes.push(RawLevel::Param(pid));
                id
            })
            .collect();
        let u63 = raw_add_succ(&mut nodes, p_idx[0], 63);
        let v64 = raw_add_succ(&mut nodes, p_idx[1], 64);
        let w65 = raw_add_succ(&mut nodes, p_idx[2], 65);
        // Shared DAG diamond + nested IMax across all 6 params
        let sh = nodes.len();
        nodes.push(RawLevel::IMax(u63, p_idx[3]));
        let g2 = nodes.len();
        nodes.push(RawLevel::IMax(v64, p_idx[4]));
        let lhs = nodes.len();
        nodes.push(RawLevel::IMax(sh, g2));
        let mx_sh_w = nodes.len();
        nodes.push(RawLevel::Max(sh, w65));
        let rhs_true = nodes.len();
        nodes.push(RawLevel::Max(mx_sh_w, g2));
        let rhs_swap = nodes.len();
        nodes.push(RawLevel::IMax(g2, sh));
        let nested6 = nodes.len();
        nodes.push(RawLevel::IMax(rhs_true, p_idx[5]));

        assert!(oracle_raw_leq(&nodes, lhs, rhs_true, &params).is_ok());
        assert!(oracle_raw_leq(&nodes, lhs, rhs_swap, &params).is_err());
        assert!(oracle_raw_leq(&nodes, nested6, rhs_true, &params).is_err());
        verify_raw_pair_against_oracle("nested6_true", &nodes, lhs, rhs_true, &params, &mut warm);
        verify_raw_pair_against_oracle("nested6_swap", &nodes, lhs, rhs_swap, &params, &mut warm);
        verify_raw_pair_against_oracle(
            "nested6_param6",
            &nodes,
            nested6,
            rhs_true,
            &params,
            &mut warm,
        );
    }

    // 3. Oracle sensitivity check on the 3 named mutations (shrinking high value, swapping
    //    IMax operands, dropping a Succ offset) using concrete counterexamples.
    {
        // Tightness of `high = D + 2`: `imax(u, v) <= max(succ^65(v), imax(u, w))` has `D = 65`.
        // At `v = 1, w = 0`, `rhs = 66 = D + 1`, so shrinking `high` to `D + 1 = 66` falsely
        // accepts across all base+single-lift points, while `high = D + 2 = 67` catches it
        // (`u = 67, v = 1, w = 0 => lhs = 67 > 66 = rhs`).
        let mut tnodes = vec![
            RawLevel::Zero,
            RawLevel::Param(1),
            RawLevel::Param(2),
            RawLevel::Param(3),
        ];
        let lhs_tight = tnodes.len();
        tnodes.push(RawLevel::IMax(1, 2));
        let v65 = raw_add_succ(&mut tnodes, 2, 65);
        let im_uw = tnodes.len();
        tnodes.push(RawLevel::IMax(1, 3));
        let rhs_tight = tnodes.len();
        tnodes.push(RawLevel::Max(v65, im_uw));
        assert!(
            oracle_raw_leq_with_high(&tnodes, lhs_tight, rhs_tight, &[1, 2, 3], 66).is_ok(),
            "shrinking high from D+2 (67) to D+1 (66) must miss the tight counterexample"
        );
        let ce_high = oracle_raw_leq(&tnodes, lhs_tight, rhs_tight, &[1, 2, 3])
            .expect_err("exact high = D+2 (67) must catch imax(u,v) <= max(succ^65(v), imax(u,w))");
        assert_eq!(ce_high.lhs_val, 67);
        assert_eq!(ce_high.rhs_val, 66);
        verify_raw_pair_against_oracle(
            "tight_high_d_plus_2",
            &tnodes,
            lhs_tight,
            rhs_tight,
            &[1, 2, 3],
            &mut warm,
        );

        let mut nodes = vec![RawLevel::Zero, RawLevel::Param(1), RawLevel::Param(2)];
        let im_uv = nodes.len();
        nodes.push(RawLevel::IMax(1, 2));
        let im_vu = nodes.len();
        nodes.push(RawLevel::IMax(2, 1));
        let su = nodes.len();
        nodes.push(RawLevel::Succ(1));
        let ce_swap = oracle_raw_leq(&nodes, im_uv, im_vu, &[1, 2])
            .expect_err("swapped IMax operands must produce counterexample");
        assert!(ce_swap.lhs_val > ce_swap.rhs_val);
        let ce_succ = oracle_raw_leq(&nodes, su, 1, &[1, 2])
            .expect_err("dropped Succ offset must produce counterexample");
        assert!(ce_succ.lhs_val > ce_succ.rhs_val);
    }

    // 4. Deterministic 256-pair mixed-IMax + large-Succ corpus over up to 6 parameters
    //    with shared DAG subgraphs and permuted parameter IDs.
    let mut seed: u64 = 0x507d_cafe_1234_5678;
    let mut next_u64 = || {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        seed
    };
    let param_orders: [&[u32]; 4] = [
        &[1, 2, 3, 4],
        &[4, 2, 1, 3],
        &[10, 20, 30, 40, 50],
        &[6, 5, 4, 3, 2, 1],
    ];
    for case_idx in 0..256usize {
        let params = param_orders[case_idx % param_orders.len()];
        let mut nodes = vec![RawLevel::Zero];
        for &pid in params {
            nodes.push(RawLevel::Param(pid));
        }
        // Build shared DAG nodes including large Succ jumps (63/64/65) and nested IMax/Max.
        let n_build = 10 + (next_u64() as usize % 8);
        for _ in 0..n_build {
            let cur_len = nodes.len();
            let op = (next_u64() >> 16) % 10;
            if op < 2 {
                let x = (next_u64() as usize) % cur_len;
                let k = match (next_u64() >> 24) % 6 {
                    0 => 1,
                    1 => 2,
                    2 => 63,
                    3 => 64,
                    4 => 65,
                    _ => 3,
                };
                // Cap total succ depth <= 140 so DAG stays compact and fast.
                let mut dm = vec![None; nodes.len()];
                if raw_max_succ_depth(&nodes, x, &mut dm) + k <= 140 {
                    let _ = raw_add_succ(&mut nodes, x, k);
                } else {
                    nodes.push(RawLevel::Succ(x));
                }
            } else if op < 6 {
                let x = (next_u64() as usize) % cur_len;
                let y = (next_u64() as usize) % cur_len;
                nodes.push(RawLevel::Max(x, y));
            } else {
                let x = (next_u64() as usize) % cur_len;
                let y = (next_u64() as usize) % cur_len;
                nodes.push(RawLevel::IMax(x, y));
            }
        }
        let lhs = nodes.len() - 1;
        let rhs = (next_u64() as usize) % nodes.len();
        verify_raw_pair_against_oracle(
            &format!("mixed_imax_pair_{case_idx}"),
            &nodes,
            lhs,
            rhs,
            params,
            &mut warm,
        );
    }
}
