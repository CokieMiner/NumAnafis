//! Represented values, conversions, comparison, and component retention.

extern crate std;

use core::{
    cmp::Ordering,
    hash::{Hash, Hasher},
};
use std::collections::hash_map::DefaultHasher;

use proptest::prelude::*;

use crate::types::{Complex, Number, RationalType, Real, c, i, n, r};

use super::super::RealDistance;

fn hash(value: &Number) -> u64 {
    let mut state = DefaultHasher::new();
    value.hash(&mut state);
    state.finish()
}

#[test]
fn represented_values_compare_without_float_rounding() {
    let a = n(1_i64 << 53);
    let b = n(a.to_f64());
    let c = n((1_i64 << 53) + 1);
    assert_eq!(a, b);
    assert_ne!(b, c);
    assert_eq!(a.total_cmp(&c), Ordering::Less);
    assert_ne!(r(1, 10), n(0.1));
    assert!(r(1, 10) < n(0.1));
    for (lhs, rhs) in [(n(1), n(1.0)), (n(0), n(-0.0)), (r(1, 2), n(0.5))] {
        assert_eq!(lhs, rhs);
        assert_eq!(hash(&lhs), hash(&rhs));
    }
    assert_ne!(Number::nan(), Number::nan());
    assert_eq!(Number::nan().partial_cmp(&n(1)), None);
}

#[test]
fn integer_inspection_distinguishes_value_from_exactness_and_components() {
    assert!(n(2.0).is_int());
    assert!(n(2.0).is_float());
    assert!(!n(2.000_000_000_000_000_4).is_int());
    // The fraction has already rounded away; inspection cannot recover it.
    let rounded = n(9_007_199_254_740_992.0 + 0.5);
    assert!(rounded.is_int());
    assert!(rounded.is_float());
    for value in [Number::nan(), n(f64::INFINITY), n(f64::NEG_INFINITY)] {
        assert!(!value.is_int());
        assert!(!value.is_int_ring());
    }
    assert!(n(-0.0).is_int());
    assert!(n(3).is_int_ring());
    assert!(c(2, 3).is_int_ring());
    assert!(!c(2, 3).is_int());
    assert!(c(2.0, 3.0).is_int_ring());
    assert!(!c(2, r(3, 2)).is_int_ring());
    assert!(!r(3, 2).is_int_ring());
    let integer_fraction = RationalType::from_integer(5);
    assert_eq!(*integer_fraction.numer(), 5);
    assert_eq!(*integer_fraction.denom(), 1);
    assert_eq!(Number::from_rational(integer_fraction), n(5));
    let typed = n(5).to_complex();
    assert_eq!(typed.re, Real::from_int(5));
    assert!(typed.im.is_zero());
}

#[test]
fn extrema_require_real_values_rather_than_an_artificial_complex_order() {
    assert_eq!(n(-3).max(&n(-2)), n(-2));
    assert_eq!(r(1, 2).min(&n(1)), r(1, 2));
    assert_eq!(n(2).clamp(&n(0), &n(1)), n(1));
    for value in [i(), c(2, 3), Number::nan()] {
        assert_eq!(
            value.partial_cmp(&value),
            (!value.is_nan()).then_some(Ordering::Equal)
        );
        assert!(value.max(&value).is_nan());
        assert!(value.min(&value).is_nan());
        assert!(value.max(&n(3)).is_nan());
        assert!(n(3).min(&value).is_nan());
        assert!(value.clamp(&n(0), &n(1)).is_nan());
    }
}

proptest! {
    #[test]
    fn dyadic_values_share_equality_and_hash(numer in -100_000_i64..100_000,power in 0_u32..20) {
        let value=r(numer,1_i64<<power);
        let approximate=n(value.to_f64());
        prop_assert_eq!(&value,&approximate);
        prop_assert_eq!(hash(&value),hash(&approximate));
    }
}

#[test]
fn standard_conversions_preserve_values_and_reject_unsigned_capacity_loss() {
    let integer: Number = 42_i64.into();
    let approximate: Number = 42.0_f64.into();
    assert!(integer.is_int());
    assert!(approximate.is_float());
    assert_eq!(Number::try_from(42_u64).expect("native capacity"), integer);
    assert_eq!(
        Number::try_from(42_usize).expect("native capacity"),
        integer
    );
    assert!(
        Number::try_from(u64::MAX).is_err(),
        "conversion must not silently approximate"
    );
}

#[test]
fn decimal_literals_take_their_tier_from_the_spelling_and_negate_before_range_checks() {
    let decimal = |spelling: &str| Number::from_decimal(spelling, false);
    for (spelling, value) in [
        ("0", 0),
        ("42", 42),
        ("007", 7),
        ("9223372036854775807", i64::MAX),
    ] {
        let parsed = decimal(spelling).expect("integer literal");
        assert!(parsed.is_exact(), "spelling: {spelling}");
        assert_eq!(parsed, n(value));
    }
    for (spelling, value) in [
        ("2.0", 2.0),
        (".25", 0.25),
        ("5.", 5.0),
        ("1e3", 1000.0),
        ("2.5E-1", 0.25),
        ("1e+2", 100.0),
    ] {
        let parsed = decimal(spelling).expect("approximate literal");
        assert!(parsed.is_float(), "spelling: {spelling}");
        assert_eq!(parsed, n(value));
    }
    assert_eq!(decimal("9223372036854775808"), None);
    assert_eq!(
        Number::from_decimal("9223372036854775808", true),
        Some(n(i64::MIN))
    );
    assert_eq!(Number::from_decimal("9223372036854775809", true), None);
    let negative_zero = Number::from_decimal("0.0", true).expect("approximate literal");
    assert_eq!(negative_zero.to_f64().to_bits(), (-0.0_f64).to_bits());
    for spelling in [
        "", ".", "-1", "+1", "1_0", "inf", "NaN", "1e", "1e+", "1.2.3", "1e999", "0x10", " 1",
    ] {
        assert_eq!(decimal(spelling), None, "spelling: {spelling}");
    }
}

#[test]
fn positive_imaginary_zero_preserves_the_exact_real_tier() {
    for value in [n((1_i64 << 53) + 1), n(i64::MAX), r(1, 3)] {
        let normalized = c(value.clone(), 0.0);
        assert_eq!(normalized, value);
        assert!(!normalized.is_float());
    }
    assert!(c(2.0, 0.0).is_float());
    assert!(c(2, -0.0).components().1.to_f64().is_sign_negative());
}

#[test]
fn approximate_distance_does_not_wrap_or_narrow_exact_components() {
    assert!(!n(i64::MIN).approx_eq_number(&n(i64::MAX), &n(1)));
    assert!(!c(i64::MIN, 0).approx_eq_number(&c(i64::MAX, 1), &n(1)));
    assert!(!n((1_i64 << 53) + 1).approx_eq_number(&n(9_007_199_254_740_992.0), &n(0)));
    assert!(!n(0.1).approx_eq_number(&n(0), &r(1, 10)));
    let a = Real::from_rational(
        RationalType::from_parts(i64::MIN, u64::MAX).expect("nonzero denominator"),
    );
    let b = Real::from_rational(
        RationalType::from_parts(i64::MAX, u64::MAX - 2).expect("nonzero denominator"),
    );
    assert!(!a.distance_within(&b, &Real::one()));
    assert!(a.distance_within(&b, &Real::from_float(f64::from_bits(1.0_f64.to_bits() + 1))));
    let tiny_positive =
        Real::from_rational(RationalType::from_parts(1, u64::MAX).expect("nonzero denominator"));
    let tiny_negative = Real::from_rational(
        RationalType::from_parts(-1, u64::MAX - 2).expect("nonzero denominator"),
    );
    let bound = f64::from_bits(0x3c00_0000_0000_0000);
    assert!(!tiny_positive.distance_within(&tiny_negative, &Real::from_float(bound)));
    assert!(tiny_positive.distance_within(
        &tiny_negative,
        &Real::from_float(f64::from_bits(bound.to_bits() + 1))
    ));
    assert!(!tiny_positive.distance_within(&tiny_negative, &Real::from_float(f64::from_bits(1))));
}

proptest! {
    #[test]
    fn float_component_construction_preserves_bits(re_bits in any::<u64>(), im_bits in any::<u64>()) {
        let value = Number::from_complex(
            Number::from_float(f64::from_bits(re_bits)),
            Number::from_float(f64::from_bits(im_bits)),
        );
        let (real, imaginary) = value.components();
        prop_assert_eq!(real.to_f64().to_bits(), re_bits);
        prop_assert_eq!(imaginary.to_f64().to_bits(), im_bits);
        prop_assert_eq!(value.is_float(), im_bits == 0);
    }
}

proptest! {
    #[test]
    fn float_tier_order_matches_native_ieee_comparison(a_bits in any::<u64>(), b_bits in any::<u64>()) {
        let a = f64::from_bits(a_bits);
        let b = f64::from_bits(b_bits);
        prop_assert_eq!(Real::from_float(a).partial_cmp(&Real::from_float(b)), a.partial_cmp(&b));
    }
}

proptest! {
    #[test]
    fn exact_distances_match_unsigned_cross_products(a in -1000_i64..1000, b in -1000_i64..1000, da in 1_u64..1000, db in 1_u64..1000, t in -1000_i64..1000, dt in 1_u64..1000) {
        let first = Real::from_rational(
            RationalType::from_parts(a, da).expect("positive denominator"),
        );
        let second = Real::from_rational(
            RationalType::from_parts(b, db).expect("positive denominator"),
        );
        let bound = Real::from_rational(
            RationalType::from_parts(t, dt).expect("positive denominator"),
        )
        .abs();
        let numerator = (i128::from(a) * i128::from(db) - i128::from(b) * i128::from(da)).unsigned_abs();
        let expected = numerator * u128::from(dt) <= u128::from(t.unsigned_abs()) * u128::from(da) * u128::from(db);
        prop_assert_eq!(first.distance_within(&second, &bound), expected);
    }
}

#[test]
fn complex_component_construction_preserves_flattening_and_normalization() {
    let imaginary = c(5, 7);
    let with_real = Number::from_complex(n(2), imaginary);
    assert_eq!(with_real, c(-5, 5));

    let real = c(2, 3);
    let with_imaginary = Number::from_complex(real, n(4));
    assert_eq!(with_imaginary, c(2, 7));

    let two_real = c(2, 3);
    let two_complex = Number::from_complex(two_real, c(5, 7));
    assert_eq!(two_complex, c(-5, 8));
    assert_eq!(Number::from_complex(c(7, -5), c(5, 2)), n(5));

    let positive_zero = Number::from(Complex {
        re: Real::one(),
        im: Real::from_float(0.0),
    });
    assert_eq!(positive_zero, n(1));
    let negative_zero = Number::from(Complex {
        re: Real::one(),
        im: Real::from_float(-0.0),
    });
    // A signed zero remains mathematically real, while its IEEE sign is part
    // of the component representation used by branch-cut-sensitive kernels.
    assert!(negative_zero.im().to_f64().is_sign_negative());
    assert_eq!(negative_zero.im().to_f64().to_bits(), (-0.0_f64).to_bits());

    // Symmetric constants, predicates, and single-rounding f32 projections across Real, Complex, Number.
    assert_eq!(Real::e().to_f64().to_bits(), Number::e().to_f64().to_bits());
    assert!(
        Real::from_rational(RationalType::from_parts(2, 3).expect("nonzero denominator"))
            .is_rational()
    );
    assert!(!Real::from_int(2).is_rational());
    assert!(Complex::nan().is_nan());
    assert!(Complex::zero().is_zero() && Complex::zero().is_exact() && Complex::zero().is_finite());
    assert!(Complex::new(f64::INFINITY, 1).is_infinite());
    let approx_complex = Complex::new(3, 4).to_float();
    assert!(approx_complex.re.is_float() && approx_complex.im.is_float());

    let trap = (1_i64 << 62) + (1_i64 << 39) + (1_i64 << 38) - 512;
    assert_eq!(
        Real::from_int(trap).to_f32().to_bits(),
        n(trap).to_f32().to_bits()
    );
    assert_eq!(
        <f32 as crate::traits::Numeric>::from_number(&n(trap)).map(f32::to_bits),
        Some(n(trap).to_f32().to_bits())
    );
}
