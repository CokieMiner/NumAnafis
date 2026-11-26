//! Complex exponentials $e^z$, $2^z$, and $10^z$: conjugate symmetry and the
//! real axis, the binary32 kernels against the binary64 ones, the powers of
//! 2 and 10 against $e^{z\ln b}$, and the Annex G special values.

use core::f64::consts::{LN_2, LN_10};

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    ComplexExponential, Exponential,
    support::{CASES, any32, any64, binade32, offset32, offset64, same32, same64, within32},
};

/// A complex base-$b$ exponential, its real kernel, and $\ln b$.
type Base = (fn(Complex<f64>) -> Complex<f64>, fn(f64) -> f64, f64);

/// The bases 2 and 10.
const BASES: [Base; 2] = [
    (ComplexExponential::exp2, Exponential::exp2, LN_2),
    (ComplexExponential::exp10, Exponential::exp10, LN_10),
];

/// $e^z$ of a binary64 operand, as its components.
fn complex64(re: f64, im: f64) -> (f64, f64) {
    let value = ComplexExponential::exp(Complex { re, im });
    (value.re, value.im)
}

fn complex32(re: f32, im: f32) -> (f32, f32) {
    let value = ComplexExponential::exp(Complex { re, im });
    (value.re, value.im)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Real parts in $[-800, 1500)$, past both limits and the shift at 1024
    /// (binary32: $[-150, 150)$), and imaginary parts from every encoding.
    #[test]
    fn complex_exponential_is_conjugate_symmetric_and_real_on_the_real_axis(
        re in offset64(-800..1500),
        im in any64(),
        narrow in offset32(-150..150),
        narrow_im in any32(),
    ) {
        let (value_re, value_im) = complex64(re, im);
        let (conjugate_re, conjugate_im) = complex64(re, -im);
        prop_assert!(same64(conjugate_re, value_re) && same64(conjugate_im, -value_im));
        let (axis_re, axis_im) = complex64(re, -0.0);
        prop_assert!(same64(axis_re, Exponential::exp(re)) && same64(axis_im, -0.0));
        let (narrow_re, narrow_value_im) = complex32(narrow, narrow_im);
        let (mirror_re, mirror_im) = complex32(narrow, -narrow_im);
        prop_assert!(same32(mirror_re, narrow_re) && same32(mirror_im, -narrow_value_im));
    }

    /// Binary64 components err by at most $0.5 + 2^{-5}$ ulp (`complex.md`),
    /// below $2^{-52}$ relative; the binary32 bound is $0.5 + 2^{-17}$ ULP.
    /// Imaginary exponents in $[-149, 60]$: tiny, moderate, and Payne-Hanek
    /// angles.
    #[test]
    fn binary32_complex_exponential_stays_within_its_bound_of_binary64(
        re in offset32(-150..150),
        im in binade32(-127..61),
    ) {
        let (narrow_re, narrow_im) = complex32(re, im);
        let (wide_re, wide_im) = complex64(f64::from(re), f64::from(im));
        for (value, reference) in [(narrow_re, wide_re), (narrow_im, wide_im)] {
            if value.is_infinite() {
                prop_assert!(reference.abs() > f64::from(f32::MAX));
            } else {
                prop_assert!(
                    within32(value, reference, f64::from_bits(0x3ee0_0000_0000_0000)),
                    "{value} against {reference}"
                );
            }
        }
    }

    /// $2^z$ and $10^z$: conjugate symmetry, the real kernels on the real
    /// axis, $e^{z\ln b}$ with the rounded product for $|b| < 1$ (whose angle
    /// errs by a few ulps of $a\ln b$ and $b\ln b$, against components of
    /// size about $b^a$), and $\cos^2 + \sin^2 = 1$ at huge angles.
    #[test]
    fn complex_powers_of_two_and_ten_follow_the_exponential(
        re in offset64(-300..300),
        im in any64(),
        word in any::<u64>(),
    ) {
        for (function, real, logarithm) in BASES {
            let value = function(Complex { re, im });
            let conjugate = function(Complex { re, im: -im });
            prop_assert!(same64(conjugate.re, value.re) && same64(conjugate.im, -value.im));
            let axis = function(Complex { re, im: 0.0 });
            prop_assert!(same64(axis.re, real(re)) && same64(axis.im, 0.0));
            let small = Complex {
                re: re / 64.0,
                im: im.abs().min(1.0).copysign(im) * f64::from(u8::from(im.is_finite())),
            };
            let scaled = function(small);
            let reference = ComplexExponential::exp(Complex {
                re: small.re * logarithm,
                im: small.im * logarithm,
            });
            let scale = real(small.re) * f64::EPSILON * 32.0;
            prop_assert!((scaled.re - reference.re).abs() <= scale && (scaled.im - reference.im).abs() <= scale);
            let angle = f64::from_bits((word & 0x800f_ffff_ffff_ffff) | 0x4400_0000_0000_0000);
            let huge = function(Complex { re: 0.0, im: angle });
            prop_assert!((huge.re.mul_add(huge.re, huge.im * huge.im) - 1.0).abs() < 1e-15);
        }
    }
}

/// $e^z$ follows C11 Annex G (G.6.3.1): $+0\operatorname{cis} b$ and
/// $+\infty\operatorname{cis} b$ take the signs of $\cos b$ and $\sin b$, and
/// the zeros at $-\infty + i(\infty\text{ or NaN})$ the sign of $b$; $2^z$
/// and $10^z$ take the special values of $e^{z\ln b}$.
#[test]
fn complex_special_values_follow_annex_g() {
    let (infinity, nan) = (f32::INFINITY, f32::NAN);
    for (re, im, expected_re, expected_im) in [
        (0.0, 0.0, 1.0, 0.0),
        (-0.0, -0.0, 1.0, -0.0),
        (infinity, 0.0, infinity, 0.0),
        (-infinity, -0.0, 0.0, -0.0),
        (nan, -0.0, nan, -0.0),
        (1.0, infinity, nan, nan),
        (1.0, nan, nan, nan),
        (nan, 1.0, nan, nan),
        (infinity, -infinity, infinity, nan),
        (infinity, nan, infinity, nan),
        (-infinity, infinity, 0.0, 0.0),
        (-infinity, -infinity, 0.0, -0.0),
        (-infinity, 2.0, -0.0, 0.0),
        (infinity, -4.0, -infinity, infinity),
    ] {
        let (wide_re, wide_im) = complex64(f64::from(re), f64::from(im));
        assert!(
            same64(wide_re, f64::from(expected_re)) && same64(wide_im, f64::from(expected_im)),
            "exp({re} + {im}i) = {wide_re} + {wide_im}i"
        );
        let (narrow_re, narrow_im) = complex32(re, im);
        assert!(
            same32(narrow_re, expected_re) && same32(narrow_im, expected_im),
            "exp({re} + {im}i) = {narrow_re} + {narrow_im}i"
        );
    }
    for (function, _, logarithm) in BASES {
        for (re, im) in [
            (f64::INFINITY, -4.0),
            (f64::NEG_INFINITY, 2.0),
            (1.0, f64::INFINITY),
            (f64::NEG_INFINITY, f64::NAN),
            (f64::NAN, 0.0),
        ] {
            let value = function(Complex { re, im });
            let expected = ComplexExponential::exp(Complex {
                re: re * logarithm,
                im: im * logarithm,
            });
            assert!(
                same64(value.re.signum(), expected.re.signum())
                    && value.re.is_nan() == expected.re.is_nan()
                    && same64(value.im.signum(), expected.im.signum())
                    && value.im.is_nan() == expected.im.is_nan(),
                "({re} + {im}i)"
            );
        }
    }
}
