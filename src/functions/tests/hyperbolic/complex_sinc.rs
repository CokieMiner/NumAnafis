//! Complex `sinc`: parity and conjugation, the axes against the real kernels,
//! both forms against $\sin z/z$ through the complex `sin` and `/`, binary32
//! against binary64, special values, and the regimes of the cold path.
//!
//! The quotient of the rounded $\sin z$ by $z$ is within a few ulps of the
//! magnitude $S$ of the terms of $\bar z\sin z/|z|^2$, enough to check both
//! forms; `tools/ulp` measures the bounds against MPC.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    Circular, ComplexCardinalSine, ComplexCircular, ComplexQuotient, Hyperbolic,
    support::{CASES, any32, binade64, same64, ulp, within32},
};

/// `sinc` of binary64 components.
fn sinc(re: f64, im: f64) -> Complex<f64> {
    ComplexCardinalSine::sinc(Complex { re, im })
}

/// The magnitudes $S$ of the terms of both components in binary64.
fn magnitudes(a: f64, b: f64) -> (f64, f64) {
    let (sine, cosine) = Circular::sin_cos(a);
    let (growth, spread) = (Hyperbolic::sinh(b), Hyperbolic::cosh(b));
    let norm = a.mul_add(a, b * b);
    (
        ((a * sine * spread).abs() + (b * cosine * growth).abs()) / norm,
        ((a * cosine * growth).abs() + (b * sine * spread).abs()) / norm,
    )
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// $\operatorname{sinc}(-z) = \operatorname{sinc} z$ and
    /// $\operatorname{sinc}\bar z = \overline{\operatorname{sinc} z}$, bit for bit.
    #[test]
    fn sinc_is_even_and_conjugate(re in binade64(-1023..1024), im in binade64(-1023..12)) {
        let value = sinc(re, im);
        let negated = sinc(-re, -im);
        let conjugate = sinc(re, -im);
        prop_assert!(same64(negated.re, value.re) && same64(negated.im, value.im));
        prop_assert!(same64(conjugate.re, value.re) && same64(conjugate.im, -value.im));
    }

    /// On the real axis the real `sinc` with the zero of $-ab$; on the
    /// imaginary axis $\sinh b/b$ and the zero of $-ab$.
    #[test]
    fn axes_follow_the_real_kernels(x in binade64(-1023..1024), sign in any::<bool>()) {
        let zero = if sign { -0.0 } else { 0.0 };
        let real = sinc(x, zero);
        prop_assert!(same64(real.re, Circular::sinc(x)));
        prop_assert_eq!(real.im.to_bits(), (-(x * zero)).to_bits() & 0x8000_0000_0000_0000);
        let across = sinc(zero, x);
        prop_assert_eq!(across.im.to_bits(), (-(x * zero)).to_bits() & 0x8000_0000_0000_0000);
        if x.abs() < 700.0 {
            let expected = Hyperbolic::sinh(x) / x;
            prop_assert!((across.re - expected).abs() <= 2.0 * ulp(expected), "{across:?} against {expected}");
        }
    }

    /// Both forms against $\sin z/z$ from the complex `sin` and `/`: within
    /// $2^{-48}$ of $S$, and inside the disk within $2^{-42}$ of $|ab|/|z|^2$
    /// for the imaginary part, where the quotient cancels to $|z|^2/3$ of its
    /// terms.
    #[test]
    fn sinc_follows_the_quotient(re in binade64(-12..6), im in binade64(-12..6)) {
        let value = sinc(re, im);
        let z = Complex { re, im };
        let quotient = ComplexQuotient::quotient(ComplexCircular::sin(z), z);
        let (real, imaginary) = magnitudes(re, im);
        let tolerance = f64::from_bits(0x3cf0_0000_0000_0000);
        prop_assert!((value.re - quotient.re).abs() <= tolerance * real.max(value.re.abs()),
            "{value:?} against {quotient:?}");
        let norm = re.mul_add(re, im * im);
        let scale = if norm <= 1.0 { (re * im).abs() / norm } else { imaginary };
        prop_assert!((value.im - quotient.im).abs() <= tolerance * scale.max(value.im.abs()) * 64.0,
            "{value:?} against {quotient:?}");
    }

    /// Within $0.5 + 2^{-18}$ binary32 ULP of the binary64 kernel, plus
    /// $2^{-18}$ binary32 ULP of $S$ outside the disk.
    #[test]
    fn binary32_sinc_follows_binary64(re in any32(), im in any32()) {
        let narrow = ComplexCardinalSine::sinc(Complex { re, im });
        let (a, b) = (f64::from(re), f64::from(im));
        let wide = sinc(a, b);
        let excess = f64::from_bits(0x3ed0_0000_0000_0000);
        if a.mul_add(a, b * b) <= 1.0 || !wide.re.is_finite() || !wide.im.is_finite() {
            prop_assert!(within32(narrow.re, wide.re, excess), "{narrow:?} against {wide:?}");
            prop_assert!(within32(narrow.im, wide.im, excess), "{narrow:?} against {wide:?}");
        } else {
            let (real, imaginary) = magnitudes(a, b);
            for (value, reference, size) in [(narrow.re, wide.re, real), (narrow.im, wide.im, imaginary)] {
                let allowance = f64::from_bits(0x3e70_0000_0000_0000) * size;
                prop_assert!(within32(value, reference, excess)
                    || (f64::from(value) - reference).abs() <= ulp(reference).mul_add(2e9, allowance),
                    "{narrow:?} against {wide:?}");
            }
        }
    }
}

#[test]
fn special_values_follow_the_quotient_of_the_sine() {
    let (infinity, nan) = (f64::INFINITY, f64::NAN);
    let same = |value: Complex<f64>, re: f64, im: f64| same64(value.re, re) && same64(value.im, im);
    // Zeros: 1 with the zero of -ab.
    assert!(same(sinc(0.0, 0.0), 1.0, -0.0));
    assert!(same(sinc(-0.0, 0.0), 1.0, 0.0));
    assert!(same(sinc(-0.0, -0.0), 1.0, -0.0));
    // The real axis: the real sinc, +0 at infinities, NaN at NaN.
    assert!(same(sinc(infinity, 0.0), 0.0, -0.0));
    assert!(sinc(nan, 0.0).re.is_nan());
    // Infinite and NaN components off the real axis: sin z/z with Annex G.
    let upright = sinc(1.0, infinity);
    assert!(upright.re.is_nan() && upright.im.is_nan(), "{upright:?}");
    let undefined = sinc(nan, 1.0);
    assert!(
        undefined.re.is_nan() && undefined.im.is_nan(),
        "{undefined:?}"
    );
    // The imaginary axis outside the disk: sinh b/b and the zero of -ab.
    let across = sinc(0.0, 2.0);
    assert!((across.re - Hyperbolic::sinh(2.0) / 2.0).abs() <= ulp(across.re));
    assert_eq!(across.im.to_bits(), (-0.0_f64).to_bits());
}

/// The cold regimes: a tiny $ab$ inside the disk, a tiny $b$ outside it,
/// $|b|$ beyond 708 (finite with a huge $a$, infinite otherwise), and beyond
/// 2800.
#[test]
fn cold_regimes_keep_their_values() {
    // Inside the disk with |ab| < 2^-960: Im = 2abJ with
    // J = c1 + 2 c2 r + 3 c3 r^2 + O(r^3) at r = a^2 - b^2 = -1/4.
    let tiny = f64::from_bits(0x0170_0000_0000_0000);
    let inner = sinc(tiny, 0.5);
    let expected = 2.0 * tiny * 0.5 * (-1.0 / 6.0 - 0.25 / 60.0 - 3.0 * 0.0625 / 5040.0);
    assert!(
        (inner.im - expected).abs() <= 1e-5 * expected.abs(),
        "{inner:?}"
    );
    // A tiny b outside the disk: Im = b (a cos a - sin a)/a^2 to first order.
    let near = sinc(3.0, 1e-300);
    let (sine, cosine) = Circular::sin_cos(3.0);
    let slope = 1e-300 * 3.0_f64.mul_add(cosine, -sine) / 9.0;
    assert!((near.im - slope).abs() <= 1e-14 * slope.abs(), "{near:?}");
    assert!(
        (near.re - Circular::sinc(3.0)).abs() <= ulp(near.re),
        "{near:?}"
    );
    // |b| from 708: e^|b|/(2|z|) is finite for a huge a, and overflows otherwise.
    let wide = sinc(1e300, 720.0);
    assert!(
        wide.re.is_finite() && wide.im.is_finite() && wide.re != 0.0,
        "{wide:?}"
    );
    let steep = sinc(0.5, 900.0);
    assert!(
        steep.re.is_infinite() && steep.im.is_infinite(),
        "{steep:?}"
    );
    // Beyond 2800: infinities, and the exact zero of the imaginary part at a = 0.
    let far = sinc(0.5, 3000.0);
    assert!(far.re.is_infinite() && far.im.is_infinite(), "{far:?}");
    let upright = sinc(0.0, 5000.0);
    assert!(
        upright.re == f64::INFINITY && upright.im == 0.0,
        "{upright:?}"
    );
}
