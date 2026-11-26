//! Complex $e^z - 1$: conjugate symmetry, the real and imaginary axes, the
//! binary32 kernel against the binary64 one, the special values of $e^z$
//! less one, and the cancellation of the real part next to zero.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    Circular, ComplexExponentialMinusOne, Exponential,
    support::{CASES, any32, any64, binade32, offset32, offset64, same32, same64, ulp},
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Conjugation bit for bit, the real `exp_m1` on the real axis, and on the
    /// imaginary axis the real part $\cos b - 1 = -2\sin^2(b/2)$, whose
    /// cancellation does not reach the kernel.
    #[test]
    fn complex_exp_m1_is_conjugate_symmetric_and_keeps_its_terms(
        re in offset64(-800..800),
        im in any64(),
        narrow in offset32(-150..150),
        narrow_im in any32(),
    ) {
        let value = ComplexExponentialMinusOne::exp_m1(Complex { re, im });
        let conjugate = ComplexExponentialMinusOne::exp_m1(Complex { re, im: -im });
        prop_assert!(same64(conjugate.re, value.re) && same64(conjugate.im, -value.im));
        let axis = ComplexExponentialMinusOne::exp_m1(Complex { re, im: -0.0 });
        prop_assert!(same64(axis.re, Exponential::exp_m1(re)) && same64(axis.im, -0.0));
        let narrow_value = ComplexExponentialMinusOne::exp_m1(Complex { re: narrow, im: narrow_im });
        let narrow_conjugate = ComplexExponentialMinusOne::exp_m1(Complex { re: narrow, im: -narrow_im });
        prop_assert!(same32(narrow_conjugate.re, narrow_value.re) && same32(narrow_conjugate.im, -narrow_value.im));
        if im.is_finite() && im.abs() < 1e6 {
            let half = Circular::sin(im / 2.0);
            let expected = -2.0 * half * half;
            let pure = ComplexExponentialMinusOne::exp_m1(Complex { re: 0.0, im });
            prop_assert!((pure.re - expected).abs() <= 4.0 * ulp(expected), "{pure:?} against {expected}");
        }
    }

    /// Binary32: $0.5 + 2^{-20}$ ulp (imaginary) and $0.5$ ulp plus $2^{-19}$
    /// ulp of $S$ (real); the binary64 values err by far less. Real exponents
    /// in $[-27, 5]$, imaginary parts below 2.
    #[test]
    fn binary32_complex_exp_m1_stays_within_its_bound_of_binary64(
        re in binade32(-27..6),
        im in any::<u32>().prop_map(|bits| f32::from_bits(bits & 0xbfff_ffff)),
    ) {
        let narrow = ComplexExponentialMinusOne::exp_m1(Complex { re, im });
        let (a, b) = (f64::from(re), f64::from(im));
        let wide = ComplexExponentialMinusOne::exp_m1(Complex { re: a, im: b });
        let half = Circular::sin(b / 2.0);
        let size = (2.0 * half).mul_add(half, (Exponential::exp_m1(a) * Circular::cos(b)).abs());
        // The binary32 ulp of a binary64 magnitude: 2^29 binary64 ulps, down to 2^-149.
        let unit = |value: f64| (ulp(value) * 536_870_912.0).max(f64::from(f32::from_bits(1)));
        prop_assert!(
            (f64::from(narrow.re) - wide.re).abs() <= unit(wide.re).mul_add(0.5, unit(size) / 256.0),
            "{narrow:?} against {wide:?}"
        );
        prop_assert!(
            (f64::from(narrow.im) - wide.im).abs() <= 0.5001 * unit(wide.im),
            "{narrow:?} against {wide:?}"
        );
    }
}

/// The special values of $e^z$ less one in the real part, the real `exp_m1`
/// on the real axis, and $-1$ at $-\infty$.
#[test]
fn complex_exp_m1_takes_the_special_values_of_the_exponential_less_one() {
    let (infinity, nan) = (f32::INFINITY, f32::NAN);
    for (re, im, expected_re, expected_im) in [
        (0.0, 0.0, 0.0, 0.0),
        (-0.0, -0.0, -0.0, -0.0),
        (infinity, 0.0, infinity, 0.0),
        (-infinity, -0.0, -1.0, -0.0),
        (nan, -0.0, nan, -0.0),
        (1.0, infinity, nan, nan),
        (nan, 1.0, nan, nan),
        (infinity, nan, infinity, nan),
        (-infinity, -infinity, -1.0, -0.0),
        (-infinity, 2.0, -1.0, 0.0),
        (infinity, -4.0, -infinity, infinity),
    ] {
        let wide = ComplexExponentialMinusOne::exp_m1(Complex {
            re: f64::from(re),
            im: f64::from(im),
        });
        assert!(
            same64(wide.re, f64::from(expected_re)) && same64(wide.im, f64::from(expected_im)),
            "exp_m1({re} + {im}i) = {wide:?}"
        );
        let narrow = ComplexExponentialMinusOne::exp_m1(Complex { re, im });
        assert!(
            same32(narrow.re, expected_re) && same32(narrow.im, expected_im),
            "exp_m1({re} + {im}i) = {narrow:?}"
        );
    }
}

/// At $a = b^2/2$ the real part is $-b^4/12 - b^6/45 + O(b^8)$, against terms
/// of size $b^2/2$; the bound allows $2^{-4}$ ulp of $S = b^2$ plus half an
/// ulp. Below $|b| = 2^{-500}$ the real part is $a - b^2/2$ rounded once: $-0$
/// where it vanishes (the value is $-b^4/12$), and exact when representable.
#[test]
fn complex_exp_m1_resolves_the_cancellation_near_zero() {
    for exponent in [-5, -8, -10, -15, -20, -26] {
        let b = f64::from_bits(u64::try_from(1023 + exponent).unwrap_or(0) << 52);
        let square = b * b;
        let value = ComplexExponentialMinusOne::exp_m1(Complex {
            re: square / 2.0,
            im: b,
        });
        let expected = -(square * square) * (1.0 / 12.0 + square / 45.0);
        let allowance = ulp(square) / 8.0 + ulp(expected) / 2.0 + square.powi(4);
        assert!(
            (value.re - expected).abs() <= allowance,
            "exp_m1({} + {b}i) = {value:?} against {expected}",
            square / 2.0
        );
    }
    let tiny = f64::from_bits(u64::try_from(1023 - 510).unwrap_or(0) << 52);
    let zero = ComplexExponentialMinusOne::exp_m1(Complex {
        re: tiny * tiny / 2.0,
        im: tiny,
    });
    assert!(same64(zero.re, -0.0) && same64(zero.im, tiny), "{zero:?}");
    let smaller = f64::from_bits(u64::try_from(1023 - 520).unwrap_or(0) << 52);
    let half_square = ComplexExponentialMinusOne::exp_m1(Complex {
        re: 0.0,
        im: smaller,
    });
    assert!(
        same64(half_square.re, -(smaller * smaller / 2.0)) && same64(half_square.im, smaller),
        "{half_square:?}"
    );
}
