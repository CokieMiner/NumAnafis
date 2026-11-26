//! Complex `pow`: conjugation, binary64 against $e^{w\ln z}$ through the
//! complex `ln` and `exp`, against the real `pow` and the half turns on the
//! axes, $x^{it}$ for large $t$, binary32 against binary64, special values,
//! exact angles, and exponents beyond the `Wide` cold path.
//!
//! The references through rounded logarithms are within a few ulps of
//! $(|c| + |d|)(|\ln|z|| + |\arg z|)$ times $S = |z^w|$, enough to check both
//! components; `tools/ulp` measures the bounds against MPC.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    Circular, ComplexExponential, ComplexLogarithm, ComplexPower, ComplexProduct, Exponentiation,
    support::{CASES, binade32, binade64, positive64, same64, ulp32, within},
};

/// $z^w$ of binary64 components.
fn pow(re: f64, im: f64, c: f64, d: f64) -> Complex<f64> {
    ComplexPower::pow(Complex { re, im }, Complex { re: c, im: d })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// $\bar z^{\bar w} = \overline{z^w}$, bit for bit.
    #[test]
    fn pow_is_conjugate_symmetric(
        re in binade64(-1023..1024),
        im in binade64(-1023..1024),
        c in binade64(-1023..12),
        d in binade64(-1023..12),
    ) {
        let value = pow(re, im, c, d);
        let mirror = pow(re, -im, c, -d);
        prop_assert!(same64(mirror.re, value.re), "{value:?} against {mirror:?}");
        prop_assert!(same64(mirror.im, -value.im), "{value:?} against {mirror:?}");
    }

    /// Both components within $2^{-46}(1 + T)S$ of $e^{w\ln z}$ formed from
    /// the rounded complex `ln` with fused products, $T$ the terms of the
    /// exponent, and $z^2$ within $2^{-50}|z|^2$ of the complex product.
    #[test]
    fn pow_follows_the_exponential_of_the_logarithm(
        re in binade64(-12..12),
        im in binade64(-12..12),
        c in binade64(-20..4),
        d in binade64(-20..4),
    ) {
        let value = pow(re, im, c, d);
        let Complex { re: lambda, im: theta } = ComplexLogarithm::ln(Complex { re, im });
        let reference = ComplexExponential::exp(Complex {
            re: c.mul_add(lambda, -(d * theta)),
            im: c.mul_add(theta, d * lambda),
        });
        let size = reference.re.hypot(reference.im);
        let terms = (c.abs() + d.abs()) * (lambda.abs() + theta.abs());
        let tolerance = f64::from_bits(0x3d10_0000_0000_0000) * (1.0 + terms) * size;
        for (part, expected) in [(value.re, reference.re), (value.im, reference.im)] {
            prop_assert!((part - expected).abs() <= tolerance, "{value:?} against {reference:?}");
        }
        let square = pow(re, im, 2.0, 0.0);
        let product = ComplexProduct::product(Complex { re, im }, Complex { re, im });
        let norm = re.mul_add(re, im * im);
        for (part, expected) in [(square.re, product.re), (square.im, product.im)] {
            prop_assert!((part - expected).abs() <= f64::from_bits(0x3cd0_0000_0000_0000) * norm,
                "{square:?} against {product:?}");
        }
    }

    /// On the positive axis the real `pow` and a zero of the sign of $c$; on
    /// the negative axis $|x|^c$ times `cos_pi` and `sin_pi` of $c$; each
    /// within two ulps where $|x|^c$ is in $[2^{-959}, 2^{1021})$.
    #[test]
    fn real_exponents_on_the_axes_follow_the_real_kernels(
        x in binade64(-30..30),
        c in binade64(-30..4),
    ) {
        let magnitude = x.abs();
        let modulus = Exponentiation::pow(magnitude, c);
        // Away from the limits, where the references round twice.
        prop_assume!((f64::from_bits(0x0400_0000_0000_0000)..f64::from_bits(0x7fc0_0000_0000_0000)).contains(&modulus));
        let positive = pow(magnitude, 0.0, c, 0.0);
        prop_assert!(within(positive.re, modulus, 2.0), "{positive:?} against {modulus}");
        prop_assert!(same64(positive.im, 0.0_f64.copysign(c)), "{positive:?}");
        let negative = pow(-magnitude, 0.0, c, 0.0);
        let cosine = modulus * Circular::cos_pi(c);
        let sine = modulus * Circular::sin_pi(c);
        prop_assert!(within(negative.re, cosine, 2.0),
            "{negative:?} against ({cosine}, {sine})");
        prop_assert!(within(negative.im, sine, 2.0),
            "{negative:?} against ({cosine}, {sine})");
    }

    /// The binary32 kernel within half a binary32 ulp plus $2^{-15}$ ulps of
    /// $S$ of the binary64 kernel, where $S$ stays in the binary32 range.
    #[test]
    fn binary32_pow_follows_binary64(
        re in binade32(-6..6),
        im in binade32(-6..6),
        c in binade32(-10..2),
        d in binade32(-10..2),
    ) {
        let narrow = ComplexPower::pow(Complex { re, im }, Complex { re: c, im: d });
        let wide = pow(f64::from(re), f64::from(im), f64::from(c), f64::from(d));
        let size = wide.re.hypot(wide.im);
        prop_assume!(size < f64::from(f32::MAX) / 2.0);
        for (value, reference) in [(narrow.re, wide.re), (narrow.im, wide.im)] {
            let tolerance = size.mul_add(
                f64::from_bits(0x3cb0_0000_0000_0000),
                ulp32(reference).mul_add(0.5, ulp32(size) / 32768.0),
            );
            prop_assert!((f64::from(value) - reference).abs() <= tolerance,
                "{narrow:?} against {wide:?}");
        }
    }
}

proptest! {
    // Each case runs the fixed-point path of `complex_power_fixed.rs` twice.
    #![proptest_config(ProptestConfig::with_cases(CASES >> 6))]

    /// $x^{it}$ for $x > 0$ and $|t| \ge 2^{36}$, where the terms of the
    /// exponent leave the `Wide` path for most $x$: modulus 1, and
    /// $x^{2it} = (x^{it})^2$, each component within $2^{-48}$.
    #[test]
    fn large_imaginary_exponents_stay_on_the_unit_circle(
        x in positive64(),
        t in binade64(36..1022),
    ) {
        let single = pow(x, 0.0, 0.0, t);
        let double = pow(x, 0.0, 0.0, 2.0 * t);
        let square = ComplexProduct::product(single, single);
        let tolerance = f64::from_bits(0x3cf0_0000_0000_0000);
        prop_assert!((single.re.hypot(single.im) - 1.0).abs() <= tolerance, "{single:?}");
        for (part, expected) in [(double.re, square.re), (double.im, square.im)] {
            prop_assert!((part - expected).abs() <= tolerance, "{double:?} against {square:?}");
        }
    }
}

#[test]
fn special_values_compose_the_logarithm_and_the_exponential() {
    let (infinity, nan) = (f64::INFINITY, f64::NAN);
    let same =
        |value: Complex<f64>, (re, im): (f64, f64)| same64(value.re, re) && same64(value.im, im);
    for (z, w, expected) in [
        // IEEE 754 pow: x^0 = 1 and 1^y = 1, NaN included.
        ((nan, nan), (0.0, 0.0), (1.0, 0.0)),
        ((1.0, 0.0), (nan, 2.0), (1.0, 0.0)),
        // 0^2 = e^(-inf + 0i), 0^-1 = e^(inf - 0i), 0^i = e^(0 - i inf).
        ((0.0, 0.0), (2.0, 0.0), (0.0, 0.0)),
        ((0.0, 0.0), (-1.0, 0.0), (infinity, -0.0)),
        ((0.0, 0.0), (0.0, 1.0), (nan, nan)),
        ((0.0, -0.0), (2.0, 0.0), (0.0, -0.0)),
        // Infinite bases and exponents: 0 times an infinity is 0.
        ((infinity, 0.0), (2.0, 0.0), (infinity, 0.0)),
        ((2.0, 0.0), (infinity, 0.0), (infinity, 0.0)),
        ((0.5, 0.0), (infinity, 0.0), (0.0, 0.0)),
        ((2.0, 1.0), (infinity, 0.0), (infinity, nan)),
        ((nan, 1.0), (2.0, 0.0), (nan, nan)),
    ] {
        let value = pow(z.0, z.1, w.0, w.1);
        assert!(
            same(value, expected),
            "{z:?}^{w:?} = {value:?}, expected {expected:?}"
        );
    }
}

#[test]
fn exact_angles_give_exact_components() {
    let same =
        |value: Complex<f64>, (re, im): (f64, f64)| same64(value.re, re) && same64(value.im, im);
    // On the axes in half turns, with the zeros of cos_pi and sin_pi.
    assert!(same(pow(-1.0, 0.0, 0.5, 0.0), (0.0, 1.0)));
    assert!(same(pow(0.0, 1.0, 2.0, 0.0), (-1.0, 0.0)));
    assert!(same(pow(-2.0, 0.0, 3.0, 0.0), (-8.0, 0.0)));
    assert!(same(pow(-2.0, -0.0, 3.0, 0.0), (-8.0, -0.0)));
    assert!(same(pow(4.0, 0.0, -0.5, 0.0), (0.5, -0.0)));
    let odd = f64::from_bits(0x4330_0000_0000_0001);
    assert!(same(pow(-1.0, 0.0, odd, 0.0), (-1.0, 0.0)));
    let root = pow(-8.0, 0.0, 1.0 / 3.0, 0.0);
    assert!(
        within(root.re, 1.0, 1.0) && within(root.im, 3.0_f64.sqrt(), 1.0),
        "{root:?}"
    );
    // On the diagonals in quarter turns: (1 + i)^2 = 2i and (1 + i)^4 = -4.
    let square = pow(1.0, 1.0, 2.0, 0.0);
    assert!(
        square.re.to_bits() == 0 && within(square.im, 2.0, 1.0),
        "{square:?}"
    );
    let fourth = pow(1.0, 1.0, 4.0, 0.0);
    assert!(
        within(fourth.re, -4.0, 1.0) && fourth.im.to_bits() == 0,
        "{fourth:?}"
    );
    let tiny = f64::from_bits(0x3050_0000_0000_0000);
    let small = pow(tiny, tiny, 4.0, 0.0);
    assert!(small.im.to_bits() == 0 && small.re < 0.0, "{small:?}");
}

#[test]
fn large_exponents_keep_the_angle_beyond_the_wide_path() {
    let wide = |exponent: u64| f64::from_bits((1023 + exponent) << 52);
    // |z| = 1 + 2^-61 and arg z = 2^-30: B' = 2^30 c, within 2^36 of the
    // terms for c = 2^30 and beyond them for c = 2^70, where
    // A = 2^70 ln(1 + 2^-60)/2 = 512 - 2^-52.
    let near = f64::from_bits(0x3e10_0000_0000_0000);
    let inside = pow(1.0, near, wide(30), 0.0);
    let reference = ComplexExponential::exp(Complex {
        re: wide(30) * f64::from_bits(0x3c20_0000_0000_0000),
        im: 1.0,
    });
    assert!(
        (inside.re - reference.re).abs() < 1e-12 && (inside.im - reference.im).abs() < 1e-12,
        "{inside:?} against {reference:?}"
    );
    let beyond = pow(1.0, near, wide(70), 0.0);
    let size = beyond.re.hypot(beyond.im) / 512.0_f64.exp();
    assert!(
        (size - 1.0).abs() < f64::from_bits(0x3cf0_0000_0000_0000),
        "{beyond:?}"
    );
    // e^A overflows or vanishes in the direction of the angle.
    let overflow = pow(2.0, 1.0, wide(60), 0.0);
    assert!(
        overflow.re.is_infinite() && overflow.im.is_infinite(),
        "{overflow:?}"
    );
    let underflow = pow(0.5, 0.25, wide(60), 0.0);
    assert!(underflow.re == 0.0 && underflow.im == 0.0, "{underflow:?}");
    // (-2^-600 + 2^-1074 i)^-2 = 2^1200 cis(2 arg z): the half turns of c q
    // keep the sign of the real part beyond the range.
    let edge = pow(
        -f64::from_bits(0x1a70_0000_0000_0000),
        f64::from_bits(1),
        -2.0,
        0.0,
    );
    assert!(same64(edge.re, f64::INFINITY), "{edge:?}");
}
