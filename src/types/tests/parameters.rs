//! Discrete parameter rounding, projection, capacity, and continuous arguments.

use proptest::prelude::*;

use crate::{
    traits::Numeric,
    types::{Complex, Number, RationalType, Real, c, n},
};

use super::super::RealProjection;

#[test]
fn rounded_integer_arguments_retain_full_native_range() {
    assert_eq!(Real::from_int(i64::MAX).rounded_integer(), Some(i64::MAX));
    assert_eq!(Real::from_int(i64::MIN).rounded_integer(), Some(i64::MIN));
    let upper_boundary = f64::from_bits(0x43e0_0000_0000_0000);
    assert_eq!(Real::from_float(upper_boundary).rounded_integer(), None);
    assert_eq!(
        Real::from_float(-upper_boundary).rounded_integer(),
        Some(i64::MIN)
    );
    assert_eq!(
        Real::from_float(f64::from_bits(upper_boundary.to_bits() - 1)).rounded_integer(),
        Some(i64::MAX - 1023)
    );
    for invalid in [
        Real::nan(),
        Real::from_float(f64::INFINITY),
        Real::from_float(f64::NEG_INFINITY),
        Real::from_float(-f64::from_bits(upper_boundary.to_bits() + 1)),
    ] {
        assert_eq!(invalid.rounded_integer(), None);
    }
}

#[test]
fn parameter_rounding_uses_nearest_with_ties_away_from_zero() {
    for (value, integer) in [
        (2.9, 3),
        (2.5, 3),
        (-2.9, -3),
        (-2.5, -3),
        (0.49, 0),
        (-0.49, 0),
        (0.5, 1),
        (-0.5, -1),
        (0.0, 0),
        (-0.0, 0),
        (f64::from_bits(1), 0),
        (-f64::from_bits(1), 0),
    ] {
        assert_eq!(Real::from_float(value).rounded_integer(), Some(integer));
    }
    for (numerator, expected) in [(5, 3), (-5, -3), (1, 1), (-1, -1)] {
        let exact = Real::from_rational(
            RationalType::from_parts(numerator, 2).expect("nonzero denominator"),
        );
        assert_eq!(exact.rounded_integer(), Some(expected));
    }
    // Both project to binary64 midpoint 0.5, but the exact remainder distinguishes them.
    for numerator in [4_611_686_018_427_387_903_i64, -4_611_686_018_427_387_903] {
        let below_half = Real::from_rational(
            RationalType::from_parts(numerator, i64::MAX.unsigned_abs())
                .expect("nonzero denominator"),
        );
        assert_eq!(below_half.to_f64().abs().to_bits(), 0.5_f64.to_bits());
        assert_eq!(below_half.rounded_integer(), Some(0));
    }
    let near_one = Real::from_rational(
        RationalType::from_parts(i64::MAX, i64::MAX.unsigned_abs() + 1)
            .expect("nonzero denominator"),
    );
    assert_eq!(near_one.rounded_integer(), Some(1));
    assert!(
        !near_one.is_int(),
        "parameter coercion does not change integer membership"
    );
}

proptest! {
    #[test]
    #[expect(
        clippy::integer_division,
        reason = "The independent rounding oracle needs the truncated exact integer quotient"
    )]
    fn rational_parameter_rounding_matches_exact_widened_arithmetic(numerator in any::<i64>(), denominator in 1_u64..=u64::MAX) {
        let wide_numerator = i128::from(numerator);
        let wide_denominator = i128::from(denominator);
        let quotient = wide_numerator / wide_denominator;
        let remainder = wide_numerator % wide_denominator;
        let expected = quotient + if 2 * remainder.abs() >= wide_denominator { wide_numerator.signum() } else { 0 };
        let actual = Real::from_rational(
            RationalType::from_parts(numerator, denominator).expect("positive denominator"),
        );
        prop_assert_eq!(actual.rounded_integer(), Some(i64::try_from(expected).expect("rounded rational fits i64")));
    }
}

fn assert_order_coercion<T: Numeric + PartialEq + core::fmt::Debug>(
    value: &T,
    parameter: &T,
    expected: &T,
) {
    assert_eq!(
        value.polygamma(parameter),
        value.polygamma(expected),
        "polygamma uses the rounded real order"
    );
    assert_eq!(
        value.zeta_deriv(parameter),
        value.zeta_deriv(expected),
        "zeta_deriv uses the rounded real order"
    );
}

#[test]
fn discrete_families_round_real_complex_and_number_parameters() {
    let real = Real::from_float(1.25);
    let complex = Complex {
        re: real.clone(),
        im: Real::from_float(0.25),
    };
    for (parameter, k) in [
        (Real::from_float(1.9), 2),
        (
            Real::from_rational(RationalType::from_parts(3, 2).expect("nonzero denominator")),
            2,
        ),
        (Real::from_float(0.9), 1),
        (
            Real::from_rational(RationalType::from_parts(1, 2).expect("nonzero denominator")),
            1,
        ),
        (Real::from_float(-0.49), 0),
    ] {
        let integer = Real::from_int(k);
        assert_order_coercion(&real, &parameter, &integer);
        assert_order_coercion(&n(1.25), &Number::from(parameter.clone()), &n(k));
        assert_order_coercion(
            &complex,
            &Complex {
                re: parameter,
                im: Real::zero(),
            },
            &Complex {
                re: integer,
                im: Real::zero(),
            },
        );
    }
    let two = Real::from_int(2);
    for imaginary in [4.0, f64::INFINITY, f64::NAN] {
        let parameter = Complex {
            re: Real::from_float(1.9),
            im: Real::from_float(imaginary),
        };
        assert_order_coercion(
            &complex,
            &parameter,
            &Complex {
                re: two.clone(),
                im: Real::zero(),
            },
        );
        assert_order_coercion(&n(1.25), &Number::from(parameter.clone()), &n(2));
        assert_order_coercion(&c(1.25, 0.25), &Number::from(parameter), &n(2));
    }
}

#[test]
fn discrete_arguments_reject_nonfinite_real_components_and_capacity_loss() {
    let input = n(1.25);
    for invalid in [
        Number::nan(),
        n(f64::INFINITY),
        n(f64::NEG_INFINITY),
        n(f64::from_bits(0x43e0_0000_0000_0000)),
        c(f64::NAN, 2),
        c(f64::INFINITY, 2),
    ] {
        for output in [
            input.polygamma(&invalid),
            input.zeta_deriv(&invalid),
            input.lambert_w(&invalid),
        ] {
            assert!(output.is_nan(), "invalid discrete input must be rejected");
        }
    }
    for parameter in [n(-0.5), c(-0.5, 4)] {
        assert!(input.polygamma(&parameter).is_nan());
        assert!(input.zeta_deriv(&parameter).is_nan());
        assert!(input.lambert_w(&parameter).is_nan());
    }
    assert_order_coercion(&input, &c(-0.49, 4), &n(0));
    assert_eq!(
        input.polygamma(&n(i64::from(i32::MAX) + 1)),
        n(f64::NEG_INFINITY)
    );
    assert_eq!(input.polygamma(&n(i64::MAX)), n(f64::INFINITY));
    assert!(input.polygamma(&n(i64::from(i32::MIN) - 1)).is_nan());
    assert_eq!(
        input.zeta_deriv(&n(i64::from(i32::MAX) + 1)),
        n(f64::INFINITY)
    );
    assert_eq!(input.zeta_deriv(&n(i64::MAX)), n(f64::NEG_INFINITY));
    assert!(input.zeta_deriv(&n(i64::from(i32::MIN) - 1)).is_nan());
}

#[test]
fn continuous_parameters_retain_fractional_and_imaginary_components() {
    let input = c(1.25, 0.3);
    let other = c(0.5, 0.25);
    let expected_beta = Numeric::beta(
        &Complex {
            re: 1.25_f64,
            im: 0.3,
        },
        &Complex {
            re: 0.5_f64,
            im: 0.25,
        },
    );
    let actual_beta = input.beta(&other);
    assert!(actual_beta.is_finite());
    assert_eq!(
        actual_beta.re().to_f64().to_bits(),
        expected_beta.re.to_bits()
    );
    assert_eq!(
        actual_beta.im().to_f64().to_bits(),
        expected_beta.im.to_bits()
    );

    let half = Number::from(Real::from_rational(
        RationalType::from_parts(1, 2).expect("nonzero denominator"),
    ));
    let fractional_beta = n(1).beta(&half);
    assert!((fractional_beta.to_f64() - 2.0).abs() < 2e-15);
    assert_ne!(fractional_beta, n(1).beta(&n(1)));
    assert!(n(1).beta(&other).is_complex());
    assert!(input.beta(&c(0.5, f64::NAN)).is_nan());

    let continued_pow = n(-1).pow(&half);
    assert!(continued_pow.is_complex());
    assert!(continued_pow.re().to_f64().abs() < 2e-15);
    assert!((continued_pow.im().to_f64() - 1.0).abs() < 2e-15);

    let real_legendre = n(0.4).assoc_legendre(&n(1.5), &n(1));
    assert!(real_legendre.is_real());
    assert_eq!(
        real_legendre.to_f64().to_bits(),
        Numeric::assoc_legendre(&0.4_f64, &1.5, &1.0).to_bits()
    );

    // Unproved continuous-parameter families return NaN cleanly across domains.
    for stub in [
        input.bessel_j(&other),
        input.bessel_y(&other),
        input.bessel_i(&other),
        input.bessel_k(&other),
        input.hermite(&other),
        c(0.4, 0.1).assoc_legendre(&c(1.5, 0.25), &c(0.3, -0.2)),
    ] {
        assert!(stub.is_nan());
    }
}
