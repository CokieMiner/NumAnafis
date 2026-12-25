//! Reduced rational capacity, arithmetic, and primitive projections.

use proptest::prelude::*;

use crate::types::{RationalType, Real, n, r};

use super::super::RationalMath;

#[test]
fn positive_denominator_preserves_const_reference_access() {
    const DENOMINATOR: u64 = *RationalType::from_integer(7).denom();
    assert_eq!(DENOMINATOR, 1);
    for denominator in [1, 3, 1_u64 << 63, u64::MAX] {
        let value = RationalType::from_parts(1, denominator).expect("nonzero denominator");
        let borrowed = value.denom();
        assert_eq!(*borrowed, denominator);
        assert_eq!(value.clone().denom(), borrowed);
    }
}

#[test]
fn signed_unsigned_rationals_reduce_before_narrowing() {
    let a = RationalType::from_parts(1, 1_u64 << 32).expect("nonzero denominator");
    assert_eq!(
        RationalMath::checked_add(&a, &a),
        RationalType::from_parts(1, 1_u64 << 31)
    );
    assert_eq!(
        RationalType::new(1, i64::MIN),
        RationalType::from_parts(-1, 1_u64 << 63)
    );
    assert_eq!(
        RationalType::new(i64::MIN, i64::MIN),
        Some(RationalType::from_integer(1))
    );
    assert_eq!(
        RationalType::from_parts(1, u64::MAX)
            .expect("nonzero denominator")
            .to_integer(),
        0
    );
    assert_eq!(r(3, 2).to_int(), 1);
    assert_eq!(r(-3, 2).to_int(), -1);
    assert_eq!(r(-3, 2).floor(), n(-2));
    assert_eq!(r(-3, 2).ceil(), n(-1));
    assert_eq!(r(-3, 2).round(), n(-2));
}

proptest! {
    #[test]
    fn rational_order_and_projection_use_quotients(numer in -100_000_i64..100_000,denom in 1_i64..10_000) {
        let ratio = RationalType::new(numer, denom).expect("positive denominator");
        prop_assert_eq!(ratio.to_integer(),numer.checked_div(denom).expect("bounded nonzero positive denominator"));
        let real=Real::from_rational(ratio);
        prop_assert!(real.floor()<=real);
        prop_assert!(real.ceil()>=real);
    }
}

#[test]
fn rational_native_projections_cover_backend_edges() {
    for numerator in [i64::MIN, i64::MIN + 1, -3, -1, 0, 1, 3, i64::MAX] {
        for denominator in [1, 2, 3, 1_u64 << 63, u64::MAX] {
            check_projection(
                &RationalType::from_parts(numerator, denominator).expect("nonzero denominator"),
            );
        }
    }
}

fn check_projection(value: &RationalType) {
    let numerator = i128::from(*value.numer());
    let denominator = i128::from(*value.denom());
    let quotient = numerator
        .checked_div(denominator)
        .expect("positive denominator");
    let remainder = numerator % denominator;
    assert_eq!(i128::from(value.to_integer()), quotient);
    assert_eq!(
        value.fract(),
        RationalType::from_parts(
            i64::try_from(remainder).expect("bounded remainder"),
            *value.denom(),
        )
        .expect("nonzero denominator")
    );
    assert_eq!(
        i128::from(value.floor().to_integer()),
        quotient - i128::from(numerator < 0 && remainder != 0)
    );
    assert_eq!(
        i128::from(value.ceil().to_integer()),
        quotient + i128::from(numerator > 0 && remainder != 0)
    );
    let increment = remainder.unsigned_abs() * 2 >= denominator.unsigned_abs();
    let rounded = quotient + if increment { numerator.signum() } else { 0 };
    assert_eq!(i128::from(value.round().to_integer()), rounded);
}

proptest! {
    #[test]
    fn rational_negation_preserves_reduction(numerator in (i64::MIN + 1)..=i64::MAX, denominator in 1_u64..=u64::MAX) {
        let original =
            RationalType::from_parts(numerator, denominator).expect("positive denominator");
        let negated = RationalMath::checked_neg(&original).expect("numerator above i64::MIN");
        prop_assert_eq!(negated.numer(), &-original.numer());
        prop_assert_eq!(negated.denom(), original.denom());
        prop_assert_eq!(RationalMath::checked_neg(&negated), Some(original));
    }
}

proptest! {
    #[test]
    fn native_projections_match_wide_reference(numerator in any::<i64>(), denominator in 1_u64..=u64::MAX) {
        check_projection(
            &RationalType::from_parts(numerator, denominator).expect("nonzero denominator"),
        );
    }
}

#[test]
fn capacity_failures_project_to_floats_instead_of_panicking() {
    let minimum = RationalType::from_parts(i64::MIN, u64::MAX).expect("nonzero denominator");
    assert_eq!(RationalMath::checked_neg(&minimum), None);
    let negated = -Real::from_rational(minimum.clone());
    assert!(negated.is_float());
    assert_eq!(
        negated,
        Real::from_float(-Real::from_rational(minimum).to_f64())
    );
    let two_pow_63 = f64::from_bits(0x43e0_0000_0000_0000);
    assert_eq!(r(i64::MIN, -1), n(two_pow_63));
    assert_eq!(r(i64::MIN, -3), n(two_pow_63 / 3.0));
    assert!((n(i64::MIN) / n(-1)).is_float());
    let wide = RationalType::from_parts(1, u64::MAX).expect("nonzero denominator");
    let sum = Real::from_rational(wide.clone())
        + Real::from_rational(
            RationalType::from_parts(1, u64::MAX - 1).expect("nonzero denominator"),
        );
    assert!(sum.is_float());
    let product = Real::from_rational(wide.clone()) * Real::from_rational(wide);
    assert!(product.is_float() && product.is_positive());

    // An unnormalized Real::Rational(1/1) still reports !is_rational() and
    // follows exact integer branch-cut semantics.
    let unnormalized = Real::Rational(RationalType::from_integer(1));
    assert!(!unnormalized.is_rational() && unnormalized.is_int());
    let at_one = crate::Complex {
        re: unnormalized,
        im: Real::zero(),
    }
    .atanh();
    assert!(at_one.re.is_infinite() && at_one.re.is_positive());
    assert!(at_one.im.is_zero());
}

#[test]
fn rational_constructors_return_none_on_invalid_inputs() {
    assert_eq!(RationalType::new(1, 0), None);
    assert_eq!(RationalType::from_parts(1, 0), None);
    assert_eq!(RationalType::new(i64::MIN, -1), None);
}
