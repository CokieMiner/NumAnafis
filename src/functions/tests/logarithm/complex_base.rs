//! Complex `log(z, b)`: conjugation, a positive real base against the real
//! kernels, $\log_{z} z = 1$, both components against $\ln z/\ln b$ through
//! the complex `ln` and `/`, binary32 against binary64, special values, and
//! the cold path.
//!
//! The quotient of the rounded logarithms is within a few ulps of the
//! magnitude $S$ of the terms of each numerator over $|\ln b|^2$, enough to
//! check both components; `tools/ulp` measures the bounds against MPC.

use core::f64::consts::PI;

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    ComplexBaseLogarithm, ComplexLogarithm, ComplexQuotient, Logarithm,
    support::{CASES, any32, binade64, positive64, same64, ulp, ulp32, within, within32},
};

/// $\log_{b} z$ of binary64 components.
fn log(re: f64, im: f64, base_re: f64, base_im: f64) -> Complex<f64> {
    ComplexBaseLogarithm::log(
        Complex { re, im },
        Complex {
            re: base_re,
            im: base_im,
        },
    )
}

/// $\ln z/\ln b$ through the complex `ln` and `/`.
fn quotient(re: f64, im: f64, base_re: f64, base_im: f64) -> Complex<f64> {
    ComplexQuotient::quotient(
        ComplexLogarithm::ln(Complex { re, im }),
        ComplexLogarithm::ln(Complex {
            re: base_re,
            im: base_im,
        }),
    )
}

/// Equal components, or both NaN.
fn same(left: Complex<f64>, right: Complex<f64>) -> bool {
    same64(left.re, right.re) && same64(left.im, right.im)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// $\log_{\bar b}\bar z = \overline{\log_{b} z}$, bit for bit off the zero
    /// components.
    #[test]
    fn log_is_conjugate_symmetric(
        re in binade64(-1023..1024),
        im in binade64(-1023..1024),
        base_re in binade64(-1023..1024),
        base_im in binade64(-1023..1024),
    ) {
        let value = log(re, im, base_re, base_im);
        let mirror = log(re, -im, base_re, -base_im);
        prop_assert!(same64(mirror.re, value.re));
        if value.im != 0.0 {
            prop_assert!(same64(mirror.im, -value.im), "{value:?} against {mirror:?}");
        }
    }

    /// A positive real base: the complex `ln` of $z$ over the real `ln` of
    /// $b$, within two ulps per component (and the rounding of subnormal parts
    /// of $\ln z$), and the real `log` on the positive axis within one ulp.
    #[test]
    fn positive_base_divides_by_the_real_logarithm(
        re in binade64(-1023..1024),
        im in binade64(-1023..1024),
        base in positive64(),
    ) {
        prop_assume!(base.to_bits() != 1.0_f64.to_bits());
        let value = log(re, im, base, 0.0);
        let numerator = ComplexLogarithm::ln(Complex { re, im });
        let denominator = Logarithm::ln(base);
        // A subnormal part of ln z is rounded by up to 2^-1075 in the reference.
        let floor = f64::from_bits(1) / denominator.abs();
        for (part, reference) in [(value.re, numerator.re / denominator), (value.im, numerator.im / denominator)] {
            prop_assert!((part - reference).abs() <= ulp(reference).mul_add(2.0, floor),
                "{value:?} against {reference}");
        }
        let positive = log(re.abs(), 0.0, base, 0.0);
        prop_assert!(within(positive.re, Logarithm::log(re.abs(), base), 1.0),
            "{positive:?} against {}", Logarithm::log(re.abs(), base));
    }

    /// Both components within $2^{-48}$ of $S$ of $\ln z/\ln b$ (and the
    /// rounding of subnormal parts of the logarithms), and $\log_{z} z = 1 + 0i$
    /// exactly.
    #[test]
    fn log_follows_the_quotient_of_logarithms(
        re in binade64(-1023..1024),
        im in binade64(-1023..1024),
        base_re in binade64(-1023..1024),
        base_im in binade64(-1023..1024),
    ) {
        let value = log(re, im, base_re, base_im);
        let reference = quotient(re, im, base_re, base_im);
        let (first, second) = (
            ComplexLogarithm::ln(Complex { re, im }),
            ComplexLogarithm::ln(Complex { re: base_re, im: base_im }),
        );
        let norm = second.re.mul_add(second.re, second.im * second.im);
        let sizes = [
            (first.re * second.re).abs() + (first.im * second.im).abs(),
            (first.im * second.re).abs() + (first.re * second.im).abs(),
        ];
        let tolerance = f64::from_bits(0x3cf0_0000_0000_0000);
        // Subnormal parts of the rounded logarithms move the reference by up
        // to 2^-1075 times the other parts over the norm.
        let total = first.re.abs() + first.im.abs() + second.re.abs() + second.im.abs();
        let floor = f64::from_bits(1) * (4.0 + total / norm);
        for ((part, expected), size) in [(value.re, reference.re), (value.im, reference.im)].into_iter().zip(sizes) {
            prop_assert!((part - expected).abs() <= tolerance.mul_add((size / norm).max(part.abs()), floor),
                "{value:?} against {reference:?}");
        }
        if re.to_bits() != 1.0_f64.to_bits() || im != 0.0 {
            let unit = log(re, im, re, im);
            prop_assert!(same(unit, Complex { re: 1.0, im: 0.0 }), "{unit:?}");
        }
    }

    /// The binary32 kernel within half a binary32 ulp plus $2^{-15}$ ulps of
    /// $|\log_{b} z|$ (at least the magnitude $S$ of each component) of the
    /// binary64 one, equal where it narrows the binary64 kernel, or infinite
    /// beyond the binary32 range; zero components reach the axes.
    #[test]
    fn binary32_log_follows_binary64(
        [re, im, base_re, base_im] in [(); 4].map(|()| prop_oneof![6 => any32(), 1 => Just(0.0), 1 => Just(-0.0)]),
    ) {
        let narrow = ComplexBaseLogarithm::log(Complex { re, im }, Complex { re: base_re, im: base_im });
        let wide = log(f64::from(re), f64::from(im), f64::from(base_re), f64::from(base_im));
        let size = wide.re.hypot(wide.im);
        let limit = f64::from(f32::MAX);
        for (value, reference) in [(narrow.re, wide.re), (narrow.im, wide.im)] {
            let tolerance = size.mul_add(
                f64::from_bits(0x3cc0_0000_0000_0000),
                ulp32(f64::from(value).abs().max(reference.abs()))
                    .mul_add(0.5, ulp32(size) / 32768.0),
            );
            prop_assert!(within32(value, reference, 0.0)
                || (f64::from(value) - reference).abs() <= tolerance
                || (value.is_infinite() && reference.abs() > limit),
                "{narrow:?} against {wide:?}");
        }
    }
}

#[test]
fn special_values_follow_the_quotient_of_the_logarithms() {
    let (infinity, nan) = (f64::INFINITY, f64::NAN);
    // Zero, infinite, and NaN operands, and the base 1: ln z/ln b by the
    // complex `/`.
    let specials = [0.0, -0.0, infinity, -infinity, nan, 1.0, -2.5];
    for re in specials {
        for im in specials {
            for (base_re, base_im) in [(2.0, 0.0), (1.0, 0.0), (0.0, 0.0), (-1.0, 0.5), (re, im)] {
                let special =
                    |a: f64, b: f64| !a.is_finite() || !b.is_finite() || (a == 0.0 && b == 0.0);
                if special(re, im)
                    || special(base_re, base_im)
                    || (base_re.to_bits() == 1.0_f64.to_bits() && base_im == 0.0)
                {
                    let value = log(re, im, base_re, base_im);
                    let reference = quotient(re, im, base_re, base_im);
                    assert!(
                        same(value, reference),
                        "({re}, {im}) base ({base_re}, {base_im}): {value:?} against {reference:?}"
                    );
                }
            }
        }
    }
    // Exact zeros take the sign of the IEEE numerator.
    let one = log(1.0, 0.0, 2.0, 0.0);
    assert_eq!((one.re.to_bits(), one.im.to_bits()), (0, 0));
    // 0 (-ln 2) - 0 0 = -0, and (-0) 0 - 0 pi = -0.
    let reversed = log(1.0, 0.0, 0.5, 0.0);
    assert!(
        same(reversed, Complex { re: 0.0, im: -0.0 }),
        "{reversed:?}"
    );
    let turned = log(1.0, -0.0, -1.0, 0.0);
    assert!(same(turned, Complex { re: 0.0, im: -0.0 }), "{turned:?}");
}

/// The cold path: $|z|^2$ next to 1, tiny angles, components beyond
/// $2^{\pm 500}$, and subnormal operands.
#[test]
fn cold_path_keeps_the_values() {
    let ln2 = Logarithm::ln(2.0);
    // |z|^2 = 1 + 2^-60: ln|z| = 2^-61 - 2^-122 + O(2^-182).
    let near = log(1.0, f64::from_bits(0x3e10_0000_0000_0000), 2.0, 0.0);
    let expected =
        (f64::from_bits(0x3c20_0000_0000_0000) - f64::from_bits(0x3850_0000_0000_0000)) / ln2;
    assert!(
        within(near.re, expected, 2.0),
        "{near:?} against {expected}"
    );
    assert!(
        within(near.im, f64::from_bits(0x3e10_0000_0000_0000) / ln2, 2.0),
        "{near:?}"
    );
    // A tiny angle: Im ln z = 2^-1000/3.
    let flat = log(3.0, f64::from_bits(0x0170_0000_0000_0000), 2.0, 0.0);
    let slope = f64::from_bits(0x0170_0000_0000_0000) / 3.0 / ln2;
    assert!(within(flat.im, slope, 2.0), "{flat:?} against {slope}");
    // Exact integers: log_2 2^-1074 = -1074 and log_i of 2^900 (1 + i) has
    // real part 1/2.
    let smallest = log(f64::from_bits(1), 0.0, 2.0, 0.0);
    assert!(
        same(
            smallest,
            Complex {
                re: -1074.0,
                im: 0.0
            }
        ),
        "{smallest:?}"
    );
    let huge = f64::from_bits(0x7830_0000_0000_0000);
    let turn = log(huge, huge, 0.0, 1.0);
    let modulus = -2.0 * 900.5 * ln2 / PI;
    assert!(same64(turn.re, 0.5), "{turn:?}");
    assert!(within(turn.im, modulus, 2.0), "{turn:?} against {modulus}");
}
