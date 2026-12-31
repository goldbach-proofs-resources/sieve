use num_bigint::BigUint;
use sieve::kernel::{level::Levels, nat_fast::NatVal};

#[test]
fn nat_arithmetic_across_word_boundaries() {
    let mut values = vec![BigUint::from(0u8), BigUint::from(1u8)];
    for bits in [32, 63, 64, 128] {
        let power = BigUint::from(1u8) << bits as usize;
        values.extend([&power - 1u8, power.clone(), &power + 1u8]);
    }
    for a in &values {
        for b in &values {
            let lhs = NatVal::from_biguint(a.clone());
            let rhs = NatVal::from_biguint(b.clone());
            let zero = BigUint::default();
            for (op, actual, expected) in [
                ("add", lhs.add(&rhs), a + b),
                (
                    "sub",
                    lhs.sub(&rhs),
                    if a < b { zero.clone() } else { a - b },
                ),
                ("mul", lhs.mul(&rhs), a * b),
                (
                    "div",
                    lhs.div(&rhs),
                    if b == &zero { zero.clone() } else { a / b },
                ),
                (
                    "mod",
                    lhs.mod_(&rhs),
                    if b == &zero { a.clone() } else { a % b },
                ),
            ] {
                assert_eq!(actual.is_small(), expected.bits() <= 64, "{a} {op} {b}");
                assert_eq!(actual.into_biguint(), expected, "{a} {op} {b}");
            }
        }
    }
}

#[test]
fn decimal_parsing_across_chunks_and_word_boundaries() {
    for text in [
        "0",
        "18446744073709551615",
        "18446744073709551616",
        "340282366920938463463374607431768211455",
        "340282366920938463463374607431768211456",
    ] {
        let padded = format!("{}{text}", "0".repeat(20));
        let parsed = NatVal::from_decimal_bytes(padded.as_bytes()).expect(text);
        let expected = BigUint::parse_bytes(text.as_bytes(), 10).expect(text);
        assert_eq!(parsed.is_small(), expected.bits() <= 64, "{text}");
        assert_eq!(parsed.into_biguint(), expected, "{text}");
    }
    let decimal = b"340282366920938463463374607431768211456";
    for index in [0, 18, 19, 37, 38] {
        let mut invalid = *decimal;
        invalid[index] = b':';
        assert!(
            NatVal::from_decimal_bytes(&invalid).is_none(),
            "byte {index}"
        );
    }
}

#[test]
fn nested_imax_instantiation_matches_concrete_levels() {
    let mut l = Levels::new();
    let u = l.param(1);
    let v = l.param(2);
    let w = l.param(3);
    let succ_u = l.succ(u);
    let inner = l.imax(succ_u, v);
    let root = l.imax(inner, w);

    let mk_const = |l: &mut Levels, n: u32| {
        let mut cur = 0;
        for _ in 0..n {
            cur = l.succ(cur);
        }
        cur
    };
    for a in 0..=3 {
        for b in 0..=3 {
            for c in 0..=3 {
                let la = mk_const(&mut l, a);
                let lb = mk_const(&mut l, b);
                let lc = mk_const(&mut l, c);
                let sa = l.succ(la);
                let in_v = l.imax(sa, lb);
                let got = l.imax(in_v, lc);
                let inner_value = if b == 0 { 0 } else { (a + 1).max(b) };
                let expected = if c == 0 { 0 } else { inner_value.max(c) };
                let canonical = mk_const(&mut l, expected);
                assert!(l.is_eq(got, canonical).unwrap(), "levels {a}, {b}, {c}");
            }
        }
    }
    assert!(l.is_leq(w, root).unwrap());
    assert!(!l.is_leq(root, w).unwrap());
    assert!(!l.is_leq(inner, root).unwrap());
}

#[test]
fn level_zero_nonzero_and_succ_monotonicity() {
    let mut l = Levels::new();
    let u = l.param(1);
    assert!(!l.nonzero(0));
    assert!(!l.nonzero(u));
    let im_u0 = l.imax(u, 0);
    assert_eq!(im_u0, 0);
    assert!(!l.nonzero(im_u0));
    let su = l.succ(u);
    assert!(l.nonzero(su));
    assert!(l.is_leq(u, su).unwrap());
    assert!(!l.is_leq(su, u).unwrap());
    assert!(!l.is_leq(u, 0).unwrap());
    assert!(!l.is_leq(1, 0).unwrap());
}
