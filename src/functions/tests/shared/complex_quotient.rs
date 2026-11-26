//! Complex quotients and reciprocals against exact references: the binary64
//! bound at every scale, the binary32 kernels rounded once, and special
//! values and zero signs.
//!
//! A quotient component $Q = N/D$ is checked through its residual $N - qD$,
//! the exact sum of twelve words (`quotient_distance`), so
//! $|q - Q| = |N - qD|/D$.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    ComplexQuotient,
    support::{CASES, binade64, complex_operands, quotient_distance, ulp, ulp32},
};

/// The error of `computed`, unscaled by `unscale`, in ulps of the exact
/// quotient, with its bound: a subnormal result is rounded once more onto the
/// subnormal grid, whose spacing is $2^{-1074}$ before unscaling.
fn quotient_ulps(
    numerator: [f64; 4],
    denominator: [f64; 2],
    computed: f64,
    unscale: f64,
) -> (f64, f64) {
    let (exact, distance) = quotient_distance(numerator, denominator, computed * unscale);
    if computed.abs() < f64::MIN_POSITIVE {
        (distance / (f64::from_bits(1) * unscale), 0.750_001)
    } else {
        (distance / ulp(exact), 0.500_001)
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Random and cancelling operands at three pairs of scales of the
    /// numerator and the denominator.
    #[test]
    fn binary64_quotient_stays_within_its_bound(operands in complex_operands()) {
        for (left, right) in operands {
            for (up, down) in [(0_i64, 0_i64), (600, -300), (-700, 200)] {
                let numerator_scale = f64::from_bits((1023 + up).cast_unsigned() << 52);
                let denominator_scale = f64::from_bits((1023 + down).cast_unsigned() << 52);
                let unscale = f64::from_bits((1023 - up + down).cast_unsigned() << 52);
                let quotient = ComplexQuotient::quotient(
                    Complex { re: left.re * numerator_scale, im: left.im * numerator_scale },
                    Complex { re: right.re * denominator_scale, im: right.im * denominator_scale },
                );
                let (a, b, c, d) = (left.re, left.im, right.re, right.im);
                for (computed, numerator) in [(quotient.re, [a, c, b, d]), (quotient.im, [b, c, -a, d])] {
                    let (ulps, bound) = quotient_ulps(numerator, [c, d], computed, unscale);
                    prop_assert!(ulps < bound, "({up}, {down}): {ulps} ulp");
                }
            }
        }
    }

    /// $1/(z 2^s) = (1/z) 2^{-s}$, with numerators $c$ and $-d$; binary32
    /// rounds once in binary64.
    #[test]
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing a moderate binary64 value gives a moderate binary32 value"
    )]
    fn reciprocals_stay_within_the_quotient_bound(c in binade64(-32..32), d in binade64(-32..32)) {
        for scale in [0_i64, 600, -700] {
            let up = f64::from_bits((1023 + scale).cast_unsigned() << 52);
            let reciprocal = ComplexQuotient::reciprocal(Complex { re: c * up, im: d * up });
            for (computed, numerator) in [(reciprocal.re, [1.0, c, 0.0, d]), (reciprocal.im, [0.0, c, -1.0, d])] {
                let (ulps, bound) = quotient_ulps(numerator, [c, d], computed, up);
                prop_assert!(ulps < bound, "scale {scale}: {ulps} ulp");
            }
        }
        let narrow = Complex { re: c as f32, im: d as f32 };
        let reciprocal = ComplexQuotient::reciprocal(narrow);
        let (re, im) = (f64::from(narrow.re), f64::from(narrow.im));
        for (computed, numerator) in [(reciprocal.re, [1.0, re, 0.0, im]), (reciprocal.im, [0.0, re, -1.0, im])] {
            let (exact, distance) = quotient_distance(numerator, [re, im], f64::from(computed));
            prop_assert!(distance <= 0.500_000_01 * ulp32(exact));
        }
    }

    #[test]
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing moderate binary64 values gives moderate binary32 values"
    )]
    fn binary32_quotient_rounds_once_in_binary64(
        components in (binade64(-32..32), binade64(-32..32), binade64(-32..32), binade64(-32..32)),
    ) {
        let (first, second, third, fourth) = components;
        let left = Complex { re: first as f32, im: second as f32 };
        let right = Complex { re: third as f32, im: fourth as f32 };
        let (a, b) = (f64::from(left.re), f64::from(left.im));
        let (c, d) = (f64::from(right.re), f64::from(right.im));
        let quotient = ComplexQuotient::quotient(left, right);
        for (computed, numerator) in [(quotient.re, [a, c, b, d]), (quotient.im, [b, c, -a, d])] {
            let (exact, distance) = quotient_distance(numerator, [c, d], f64::from(computed));
            prop_assert!(distance <= 0.500_000_01 * ulp32(exact));
        }
    }
}

/// Signed zeros and units: every product, sum, and quotient is exact, so the
/// textbook formula gives the IEEE value of each component; reciprocals take
/// the signs of the conjugate; infinities and zero denominators follow the
/// C11 Annex G recovery.
#[test]
#[cfg_attr(
    feature = "std",
    expect(
        clippy::suboptimal_flops,
        reason = "The unfused textbook formula is the IEEE reference here"
    )
)]
fn special_values_and_zero_signs_follow_the_ieee_textbook() {
    let values = [0.0_f64, -0.0, 1.0, -1.0];
    for bits in 0..256_u32 {
        let [a, b, c, d] = [0, 2, 4, 6].map(|shift| {
            values
                .get(usize::try_from((bits >> shift) & 3).unwrap_or(0))
                .copied()
                .unwrap_or(0.0)
        });
        if c != 0.0 || d != 0.0 {
            let quotient =
                ComplexQuotient::quotient(Complex { re: a, im: b }, Complex { re: c, im: d });
            let denominator = c * c + d * d;
            let textbook = ((a * c + b * d) / denominator, (b * c - a * d) / denominator);
            assert_eq!(
                (quotient.re.to_bits(), quotient.im.to_bits()),
                (textbook.0.to_bits(), textbook.1.to_bits()),
                "({a}, {b}) / ({c}, {d})"
            );
        }
    }
    for (re, im) in [
        (0.0_f64, 1.0_f64),
        (-0.0, 1.0),
        (2.0, 0.0),
        (2.0, -0.0),
        (-0.0, -0.0),
    ] {
        let wide = ComplexQuotient::reciprocal(Complex { re, im });
        assert_eq!(
            (wide.re.is_sign_negative(), wide.im.is_sign_negative()),
            (re.is_sign_negative(), !im.is_sign_negative()),
            "1 / ({re}, {im}) = {wide:?}"
        );
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "Small integers and signed zeros are binary32 values"
        )]
        let narrow = ComplexQuotient::reciprocal(Complex {
            re: re as f32,
            im: im as f32,
        });
        assert_eq!(
            (narrow.re.is_sign_negative(), narrow.im.is_sign_negative()),
            (re.is_sign_negative(), !im.is_sign_negative()),
            "binary32 1 / ({re}, {im}) = {narrow:?}"
        );
    }
    let unit = Complex {
        re: 1.0_f64,
        im: 1.0,
    };
    let infinite = Complex {
        re: f64::INFINITY,
        im: f64::NAN,
    };
    let over_zero = ComplexQuotient::quotient(unit, Complex { re: 0.0, im: 0.0 });
    assert!(
        over_zero.re.is_infinite() && over_zero.im.is_infinite(),
        "{over_zero:?}"
    );
    let over_finite = ComplexQuotient::quotient(infinite, unit);
    assert!(
        over_finite.re.is_infinite() || over_finite.im.is_infinite(),
        "{over_finite:?}"
    );
    let over_infinite = ComplexQuotient::quotient(unit, infinite);
    assert!(
        over_infinite.re == 0.0 && over_infinite.im == 0.0,
        "{over_infinite:?}"
    );
    let narrow = ComplexQuotient::quotient(
        Complex {
            re: 1.0_f32,
            im: 0.0,
        },
        Complex { re: 0.0, im: 0.0 },
    );
    assert!(narrow.re.is_infinite(), "{narrow:?}");
    let zero = ComplexQuotient::reciprocal(Complex {
        re: 0.0_f64,
        im: 0.0,
    });
    assert!(zero.re.is_infinite(), "{zero:?}");
    let reciprocal = ComplexQuotient::reciprocal(Complex {
        re: f64::INFINITY,
        im: 1.0,
    });
    assert!(
        reciprocal.re == 0.0 && reciprocal.im == 0.0,
        "{reciprocal:?}"
    );
    let narrow_reciprocal = ComplexQuotient::reciprocal(Complex {
        re: f32::INFINITY,
        im: 1.0,
    });
    assert!(
        narrow_reciprocal.re == 0.0 && narrow_reciprocal.im == 0.0,
        "{narrow_reciprocal:?}"
    );
}
