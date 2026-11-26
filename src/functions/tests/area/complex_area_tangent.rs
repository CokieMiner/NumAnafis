//! Complex inverse tangent kernels: Annex G special values, symmetry, the axes
//! against the real kernels, the regimes of the cold path with known results,
//! cancelling $1 - a^2 - b^2$ against an exact reference, and the binary32
//! kernels against the binary64 ones.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4};

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    Arctangent, AreaTangent, ComplexArctangent, ComplexAreaTangent, Logarithm,
    support::{
        CASES, accurate_sum, any32, binade64, exact_product, near_circle32, same64, ulp, within32,
    },
};

/// $\operatorname{atanh} z$, $\operatorname{acoth} z$, $\arctan z$, and
/// $\operatorname{arccot} z$ of a binary64 operand.
fn all64(re: f64, im: f64) -> [Complex<f64>; 4] {
    let z = Complex { re, im };
    [
        ComplexAreaTangent::atanh(z),
        ComplexAreaTangent::acoth(z),
        ComplexArctangent::atan(z),
        ComplexArctangent::acot(z),
    ]
}

/// Equal components, NaN matching NaN.
fn same(value: Complex<f64>, re: f64, im: f64) -> bool {
    same64(value.re, re) && same64(value.im, im)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Oddness and conjugation bit for bit; on the real axis the real
    /// functions, on the imaginary axis $i\arctan b$ and $-i\operatorname{arccot} b$;
    /// $\operatorname{Re}\operatorname{acoth} = \operatorname{Re}\operatorname{atanh}$
    /// and the angles differ by $\pi/2$.
    #[test]
    fn inverse_tangents_are_odd_and_conjugate_symmetric_and_real_on_the_axes(
        re in binade64(-1022..1023),
        im in binade64(-1022..1023),
    ) {
        let values = all64(re, im);
        for (value, (negated, conjugate)) in values
            .into_iter()
            .zip(all64(-re, -im).into_iter().zip(all64(re, -im)))
        {
            prop_assert!(same(negated, -value.re, -value.im));
            prop_assert!(same(conjugate, value.re, -value.im));
        }
        let [tangent, cotangent, arctangent, arccotangent] = all64(re, 0.0);
        let (inside, outside) = if re.abs() < 1.0 {
            ((AreaTangent::atanh(re), 0.0), (AreaTangent::atanh(re), -FRAC_PI_2))
        } else {
            ((AreaTangent::acoth(re), FRAC_PI_2), (AreaTangent::acoth(re), -0.0))
        };
        prop_assert!(same(tangent, inside.0, inside.1));
        prop_assert!(same(cotangent, outside.0, outside.1));
        prop_assert!(same(arctangent, Arctangent::atan(re), 0.0));
        prop_assert!(same(arccotangent, Arctangent::acot(re), -0.0));
        let [across, across_cotangent, ..] = all64(0.0, im);
        prop_assert!(same(across, 0.0, Arctangent::atan(im)));
        prop_assert!(same(across_cotangent, 0.0, -Arctangent::acot(im)));
        prop_assert!(same64(values[1].re, values[0].re));
        let gap = values[0].im - values[1].im;
        prop_assert!((gap.abs() - FRAC_PI_2).abs() <= 2.0 * ulp(FRAC_PI_2));
    }

    /// The angle of $(D, 2b)$ with $D = 1 - a^2 - b^2$ from the exact squares,
    /// and $\ln(1 + 4a/A)/4$ with $A = (1 - a)^2 + b^2$ away from the pole.
    #[test]
    fn parts_agree_with_the_real_kernels(
        re in binade64(-64..64).prop_map(f64::abs),
        im in binade64(-64..64).prop_map(f64::abs),
    ) {
        let value = ComplexAreaTangent::atanh(Complex { re, im });
        let (square, square_error) = exact_product(re, re);
        let (other, other_error) = exact_product(im, im);
        let difference = accurate_sum([1.0, -square, -square_error, -other, -other_error]);
        let angle = 0.5 * Arctangent::atan2(im + im, difference);
        prop_assert!((value.im - angle).abs() <= 2.0 * ulp(angle), "{} vs {angle}", value.im);
        let complement = 1.0 - re;
        let denominator = complement.mul_add(complement, im * im);
        let real = 0.25 * Logarithm::ln_1p(4.0 * re / denominator);
        if (1.0 - re).abs() > 0.5 || im > 0.5 {
            prop_assert!((value.re - real).abs() <= 4.0 * ulp(real), "{} vs {real}", value.re);
        }
    }

    /// Points within $2^{-30}$ of the unit circle and next to the poles: the
    /// angle of $(D, 2b)$ with $D$ from the exact squares, within one rounding
    /// of `atan2`. `near` is $2^{-52}$, $2^{-44}$, $2^{-36}$, or $2^{-28}$.
    #[test]
    fn cancelling_differences_are_exact(word in any::<u64>(), steps in 0..8_u8, level in 0..4_u64) {
        let turn = f64::from_bits(0x3ff0_0000_0000_0000 | (word >> 12)) - 1.0;
        let (sine, cosine) = (turn * FRAC_PI_2).sin_cos();
        let step = f64::from_bits(0x3cb0_0000_0000_0000) * f64::from(steps);
        let near = f64::from_bits(0x3cb0_0000_0000_0000 + (level << 55));
        for (re, im) in [
            (cosine + step, sine),
            (cosine, sine - step),
            (1.0 - near, near * turn),
            (1.0 + near, near * turn),
        ] {
            if re > 0.0 && im > 0.0 {
                let (square, square_error) = exact_product(re, re);
                let (other, other_error) = exact_product(im, im);
                let difference = accurate_sum([1.0, -square, -square_error, -other, -other_error]);
                let [tangent, cotangent, ..] = all64(re, im);
                for (value, sign) in [(tangent, 1.0), (cotangent, -1.0)] {
                    let angle = 0.5 * Arctangent::atan2(im + im, sign * difference);
                    prop_assert!((value.im.abs() - angle).abs() <= ulp(angle), "{} vs {angle}", value.im);
                }
            }
        }
    }

    /// Within $0.5 + 2^{-18}$ binary32 ULP of the binary64 functions, for
    /// every operand and next to the unit circle, where $1 - a^2 - b^2$
    /// cancels.
    #[test]
    fn binary32_inverse_tangents_stay_within_their_bound_of_binary64(
        (re, im) in prop_oneof![(any32(), any32()), near_circle32()],
    ) {
        let narrow = Complex { re, im };
        let wide = all64(f64::from(re), f64::from(im));
        let values = [
            ComplexAreaTangent::atanh(narrow),
            ComplexAreaTangent::acoth(narrow),
            ComplexArctangent::atan(narrow),
            ComplexArctangent::acot(narrow),
        ];
        let excess = f64::from_bits(0x3ed0_0000_0000_0000);
        for (value, reference) in values.into_iter().zip(wide) {
            prop_assert!(within32(value.re, reference.re, excess), "{value:?} against {reference:?}");
            prop_assert!(within32(value.im, reference.im, excess), "{value:?} against {reference:?}");
        }
    }
}

#[test]
fn special_values_follow_annex_g() {
    let (infinity, nan) = (f64::INFINITY, f64::NAN);
    // atanh (C11 G.6.2.3) and acoth = atanh(1/z) at the first-quadrant
    // operands; the others follow by symmetry.
    for (re, im, atanh, acoth) in [
        (0.0, 0.0, (0.0, 0.0), (0.0, -FRAC_PI_2)),
        (0.0, nan, (0.0, nan), (nan, nan)),
        (1.0, 0.0, (infinity, 0.0), (infinity, -0.0)),
        (1.0, infinity, (0.0, FRAC_PI_2), (0.0, -0.0)),
        (1.0, nan, (nan, nan), (nan, nan)),
        (infinity, 1.0, (0.0, FRAC_PI_2), (0.0, -0.0)),
        (infinity, infinity, (0.0, FRAC_PI_2), (0.0, -0.0)),
        (infinity, nan, (0.0, nan), (0.0, 0.0)),
        (nan, 1.0, (nan, nan), (nan, nan)),
        (nan, infinity, (0.0, FRAC_PI_2), (0.0, -0.0)),
        (nan, nan, (nan, nan), (nan, nan)),
    ] {
        let [tangent, cotangent, ..] = all64(re, im);
        // A zero with a NaN operand may have either sign.
        let matches = |value: Complex<f64>, (real, imaginary): (f64, f64)| {
            let zero = |left: f64, right: f64| {
                same64(left, right) || (left == 0.0 && right == 0.0 && (re.is_nan() || im.is_nan()))
            };
            zero(value.re, real) && zero(value.im, imaginary)
        };
        assert!(matches(tangent, atanh), "atanh({re}, {im}): {tangent:?}");
        assert!(
            matches(cotangent, acoth),
            "acoth({re}, {im}): {cotangent:?}"
        );
    }
    // The poles and the cuts take the side of the signed zero.
    assert!(same(all64(-1.0, -0.0)[0], -infinity, -0.0));
    assert!(same(
        all64(2.0, -0.0)[0],
        AreaTangent::acoth(2.0),
        -FRAC_PI_2
    ));
    assert!(same(
        all64(-0.5, 0.0)[1],
        AreaTangent::atanh(-0.5),
        -FRAC_PI_2
    ));
    assert!(same(all64(-0.0, -0.0)[1], -0.0, FRAC_PI_2));
    // atan at +-i and on its cut, and acot at zero.
    assert!(same(all64(0.0, 1.0)[2], 0.0, infinity));
    assert!(same(
        all64(-0.0, -2.0)[2],
        -FRAC_PI_2,
        -AreaTangent::acoth(2.0)
    ));
    assert!(same(all64(0.0, -0.0)[3], FRAC_PI_2, 0.0));
    assert!(same(all64(-0.0, 0.0)[3], -FRAC_PI_2, -0.0));
}

#[test]
fn cold_regimes_give_their_limits() {
    let tiny = f64::from_bits(0x2d30_0000_0000_0000);
    let huge = f64::from_bits(0x52b0_0000_0000_0000);
    let (quotient, least) = (0.5 / huge, f64::from_bits(1));
    for (re, im, atanh, acoth) in [
        // 1/z beyond 2^248: a/|z|^2 and pi/2, or -b/|z|^2.
        (huge, huge, (quotient, FRAC_PI_2), (quotient, -quotient)),
        (
            huge,
            1.0,
            (1.0 / huge, FRAC_PI_2),
            (1.0 / huge, -(1.0 / huge / huge)),
        ),
        // z below 2^-248: z, and z - i pi/2 for acoth.
        (tiny, -tiny, (tiny, -tiny), (tiny, FRAC_PI_2)),
        // Next to the real axis: the real functions and b/|1 - a^2|.
        (
            0.5,
            tiny,
            (AreaTangent::atanh(0.5), 4.0 / 3.0 * tiny),
            (AreaTangent::atanh(0.5), -FRAC_PI_2),
        ),
        (
            2.0,
            tiny,
            (AreaTangent::acoth(2.0), FRAC_PI_2),
            (AreaTangent::acoth(2.0), -(tiny / 3.0)),
        ),
        // Next to the imaginary axis: a/(1 + b^2) and atan b or acot b,
        // also subnormal.
        (
            least,
            0.5,
            (least, Arctangent::atan(0.5)),
            (least, -Arctangent::acot(0.5)),
        ),
        (
            tiny,
            3.0,
            (tiny / 10.0, Arctangent::atan(3.0)),
            (tiny / 10.0, -Arctangent::acot(3.0)),
        ),
    ] {
        let [tangent, cotangent, ..] = all64(re, im);
        assert!(
            same(tangent, atanh.0, atanh.1),
            "atanh({re:e}, {im:e}): {tangent:?}"
        );
        assert!(
            same(cotangent, acoth.0, acoth.1),
            "acoth({re:e}, {im:e}): {cotangent:?}"
        );
    }
    // At the pole: ln(2/b)/2 and pi/4.
    let [tangent, cotangent, ..] = all64(1.0, tiny);
    let real = 0.5 * Logarithm::ln(2.0 / tiny);
    assert!((tangent.re - real).abs() <= ulp(real), "{tangent:?}");
    assert!(same64(tangent.im, FRAC_PI_4) && same64(cotangent.im, -FRAC_PI_4));
    // A subnormal b: ln(2^1075)/2.
    let pole = ComplexAreaTangent::atanh(Complex {
        re: -1.0,
        im: f64::from_bits(1),
    });
    let subnormal = -0.5 * (1075.0 * core::f64::consts::LN_2);
    assert!(
        (pole.re - subnormal).abs() <= 2.0 * ulp(subnormal),
        "{pole:?}"
    );
    assert!(same64(pole.im, FRAC_PI_4), "{pole:?}");
}
