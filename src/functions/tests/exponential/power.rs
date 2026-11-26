//! Real powers: the special values of IEEE 754-2019 `pow`, exact results,
//! the limits of the format, binary64 against `std`, and binary32 against
//! binary64.

use proptest::prelude::*;

use super::{
    Exponentiation,
    support::{CASES, binade64, exact_product, same32, same64, ulp},
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Exponents of both operands in $[-12, 12)$. The value and the `std`
    /// reference lie within $1.03$ ulps of the exact power together; the
    /// powers $1$, $1/2$, and $-1$ are $x$, $\sqrt x$, and $1/x$.
    #[test]
    fn binary64_agrees_with_std(x in binade64(-12..12).prop_map(f64::abs), y in binade64(-12..12)) {
        let (value, reference) = (Exponentiation::pow(x, y), x.powf(y));
        if reference.is_finite() && reference != 0.0 {
            prop_assert!((value - reference).abs() <= 2.0 * ulp(reference));
        } else {
            prop_assert!(same64(value, reference));
        }
        prop_assert!(same64(Exponentiation::pow(x, 1.0), x));
        let root = Exponentiation::pow(x, 0.5);
        prop_assert!((root - x.sqrt()).abs() <= ulp(root));
        let reciprocal = Exponentiation::pow(x, -1.0);
        prop_assert!((reciprocal - 1.0 / x).abs() <= ulp(reciprocal));
    }

    /// The binary64 value is within $2^{-11}$ binary32 ulps of the exact one,
    /// so the two roundings differ only next to a rounding boundary.
    #[test]
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "the references narrow binary64 values of binary32 operands"
    )]
    fn binary32_agrees_with_binary64(x in binade64(-12..12), y in binade64(-12..12)) {
        let (base, exponent) = (x as f32, y as f32);
        let value = Exponentiation::pow(base, exponent);
        let reference = Exponentiation::pow(f64::from(base), f64::from(exponent)) as f32;
        prop_assert!(same32(value, reference) || value.to_bits().abs_diff(reference.to_bits()) == 1);
    }
}

#[test]
fn special_values_follow_ieee_754() {
    let infinity = f64::INFINITY;
    for x in [f64::NAN, 0.0, -0.0, 1.0, -3.5, infinity, -infinity] {
        assert!(same64(Exponentiation::pow(x, 0.0), 1.0), "{x:e}");
        assert!(same64(Exponentiation::pow(x, -0.0), 1.0), "{x:e}");
    }
    for y in [f64::NAN, 0.5, -7.0, infinity, -infinity, 1e300] {
        assert!(same64(Exponentiation::pow(1.0, y), 1.0), "{y:e}");
    }
    for (x, y, expected) in [
        (-1.0, infinity, 1.0),
        (-1.0, -infinity, 1.0),
        (0.5, infinity, 0.0),
        (-0.5, infinity, 0.0),
        (2.0, infinity, infinity),
        (-2.0, -infinity, 0.0),
        (0.5, -infinity, infinity),
        (infinity, 2.5, infinity),
        (infinity, -2.5, 0.0),
        (-infinity, 3.0, -infinity),
        (-infinity, 2.0, infinity),
        (-infinity, 2.5, infinity),
        (-infinity, -3.0, -0.0),
        (-infinity, -2.0, 0.0),
        (0.0, -3.0, infinity),
        (-0.0, -3.0, -infinity),
        (-0.0, -2.0, infinity),
        (-0.0, -2.5, infinity),
        (0.0, 3.0, 0.0),
        (-0.0, 3.0, -0.0),
        (-0.0, 2.0, 0.0),
        (-0.0, 2.5, 0.0),
        (-8.0, 3.0, -512.0),
        (-8.0, 2.0, 64.0),
        (-8.0, -1.0, -0.125),
        // From 2^53 every binary64 value is an even integer.
        (-1.0, 9_007_199_254_740_994.0, 1.0),
        (-1.0, 9_007_199_254_740_991.0, -1.0),
        (-1.5, 1e300, infinity),
        (-1.5, -1e300, 0.0),
        (0.5, 1e300, 0.0),
        (2.0, f64::from_bits(1), 1.0),
        (f64::NAN, 1.0, f64::NAN),
        (2.0, f64::NAN, f64::NAN),
        (-8.0, 0.5, f64::NAN),
        (-8.0, 1.0 / 3.0, f64::NAN),
        (-f64::MIN_POSITIVE, -0.5, f64::NAN),
    ] {
        assert!(
            same64(Exponentiation::pow(x, y), expected),
            "pow({x:e}, {y:e}) = {:e}",
            Exponentiation::pow(x, y)
        );
    }
}

#[test]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "the binary32 cases narrow exact binary64 values"
)]
fn representable_powers_and_the_limits_of_the_format_are_exact() {
    // A value within 0.5 + 2^-5 ULP of a representable value that is not a
    // power of two is that value.
    for base in [3.0_f64, 5.0, 6.0, 7.0, 10.0, 12.0, 1.5, 2.5, 0.75] {
        let mut expected = 1.0_f64;
        for exponent in 1..=20_i32 {
            let (product, error) = exact_product(expected, base);
            if error != 0.0 {
                break;
            }
            expected = product;
            let y = f64::from(exponent);
            assert!(
                same64(Exponentiation::pow(base, y), expected),
                "{base}^{exponent}"
            );
            assert!(
                same64(
                    Exponentiation::pow(-base, y),
                    if exponent % 2 == 0 {
                        expected
                    } else {
                        -expected
                    }
                ),
                "(-{base})^{exponent}"
            );
            if expected < 16_777_216.0 {
                assert!(
                    same32(Exponentiation::pow(base as f32, y as f32), expected as f32),
                    "{base}^{exponent} in binary32"
                );
            }
        }
    }
    assert!(same64(Exponentiation::pow(2.0, -1074.0), f64::from_bits(1)));
    assert!(same64(Exponentiation::pow(2.0, 1024.0), f64::INFINITY));
    assert!(Exponentiation::pow(2.0_f64, f64::from_bits(0x408f_ffff_ffff_ffff)).is_finite());
    assert!(same64(Exponentiation::pow(2.0, -1080.0), 0.0));
    assert!(same32(
        Exponentiation::pow(2.0_f32, -149.0),
        f32::from_bits(1)
    ));
    assert!(same32(Exponentiation::pow(2.0_f32, 128.0), f32::INFINITY));
    assert!(same32(Exponentiation::pow(2.0_f32, -160.0), 0.0));
}
