//! Complex error functions (`erf`, `erfc`, `erfcx`, `erfi`, `dawson`,
//! `faddeeva`): symmetries and cross-function identities, the axes against the
//! real kernels, binary64 against the complex power series inside the unit disk
//! and Laplace's continued fraction in the upper half plane, binary32 against
//! binary64, special values, and the partition seams and cold regimes.

use core::f64::consts::FRAC_2_SQRT_PI;

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    ComplexErrorFunction, ComplexExponential, ComplexProduct, ComplexQuotient, DawsonIntegral,
    ErrorFunction,
    support::{CASES, any32, any64, binade64, same64, ulp, within32},
};

/// Construct a `Complex<f64>`.
const fn z64(re: f64, im: f64) -> Complex<f64> {
    Complex { re, im }
}

/// Bitwise equality of both components, NaN matching NaN.
fn same_complex64(left: Complex<f64>, right: Complex<f64>) -> bool {
    same64(left.re, right.re) && same64(left.im, right.im)
}

/// $\operatorname{erf} z = \frac{2}{\sqrt\pi}\sum_{n = 0}^{35} (-1)^n z^{2n+1}/(n!(2n+1))$
/// for $|z| \le 1.5$.
fn series_erf(z: Complex<f64>) -> Complex<f64> {
    let square = ComplexProduct::product(z, z);
    let mut term = z;
    let mut sum = z;
    for n in 1..36_u32 {
        let factor = -1.0 / f64::from(n);
        let next = ComplexProduct::product(term, square);
        term = z64(next.re * factor, next.im * factor);
        let denom = f64::from(2 * n + 1);
        sum = z64(sum.re + term.re / denom, sum.im + term.im / denom);
    }
    z64(FRAC_2_SQRT_PI * sum.re, FRAC_2_SQRT_PI * sum.im)
}

/// $w(z)$ in the upper half plane ($\operatorname{Im} z \ge 1$) by Laplace's
/// continued fraction $w(z) = \frac{i/\sqrt\pi}{z - \frac{1/2}{z - \frac{1}{z - \cdots}}}$
/// from 200 levels.
fn continued_fraction_w(z: Complex<f64>) -> Complex<f64> {
    let mut denom = z;
    for k in (1..200_u32).rev() {
        let quotient = ComplexQuotient::quotient(z64(0.5 * f64::from(k), 0.0), denom);
        denom = z64(z.re - quotient.re, z.im - quotient.im);
    }
    ComplexQuotient::quotient(z64(0.0, FRAC_2_SQRT_PI / 2.0), denom)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 2))]

    /// Conjugation, parity, and exact rotation identities hold bit for bit
    /// across the whole plane, and the analytic relations hold on moderate
    /// operands.
    #[test]
    fn symmetries_and_relations_hold(
        re in any64(),
        im in any64(),
        a in binade64(-8..3),
        b in binade64(-8..3),
    ) {
        let z = z64(re, im);
        let neg = z64(-re, -im);
        let conj = z64(re, -im);
        let mirror = z64(-re, im);
        let turned = z64(-im, re);

        let w = ComplexErrorFunction::faddeeva(z);
        let w_mirror = ComplexErrorFunction::faddeeva(mirror);
        prop_assert!(same_complex64(w_mirror, z64(w.re, -w.im)), "w({z:?})");

        let d = ComplexErrorFunction::dawson(z);
        prop_assert!(same_complex64(ComplexErrorFunction::dawson(neg), z64(-d.re, -d.im)));
        prop_assert!(same_complex64(ComplexErrorFunction::dawson(conj), z64(d.re, -d.im)));

        let e = ComplexErrorFunction::erf(z);
        prop_assert!(same_complex64(ComplexErrorFunction::erf(neg), z64(-e.re, -e.im)));
        prop_assert!(same_complex64(ComplexErrorFunction::erf(conj), z64(e.re, -e.im)));

        let ec = ComplexErrorFunction::erfc(z);
        prop_assert!(same_complex64(ComplexErrorFunction::erfc(conj), z64(ec.re, -ec.im)));

        prop_assert!(same_complex64(
            ComplexErrorFunction::erfcx(z),
            ComplexErrorFunction::faddeeva(turned)
        ));
        let e_turned = ComplexErrorFunction::erf(turned);
        prop_assert!(same_complex64(
            ComplexErrorFunction::erfi(z),
            z64(e_turned.im, -e_turned.re)
        ));

        // Analytic relations on moderate operands: erf + erfc = 1,
        // w(z) + w(-z) = 2 e^(-z^2), w(z) = e^(-z^2) + i (2/sqrt(pi)) D(z).
        let u = z64(a, b);
        let neg_square = z64(b.mul_add(b, -(a * a)), -2.0 * a * b);
        let exp = ComplexExponential::exp(neg_square);
        let e_u = ComplexErrorFunction::erf(u);
        let ec_u = ComplexErrorFunction::erfc(u);
        let w_u = ComplexErrorFunction::faddeeva(u);
        let w_neg = ComplexErrorFunction::faddeeva(z64(-a, -b));
        let d_u = ComplexErrorFunction::dawson(u);
        let scale = 1.0_f64.max(exp.re.hypot(exp.im)).max(w_u.re.hypot(w_u.im));
        let tol = 1e-12 * scale;
        prop_assert!((e_u.re + ec_u.re - 1.0).abs() <= tol && (e_u.im + ec_u.im).abs() <= tol);
        prop_assert!(
            2.0_f64.mul_add(-exp.re, w_u.re + w_neg.re).abs() <= tol
                && 2.0_f64.mul_add(-exp.im, w_u.im + w_neg.im).abs() <= tol
        );
        prop_assert!(
            (w_u.re - FRAC_2_SQRT_PI.mul_add(-d_u.im, exp.re)).abs() <= tol
                && (w_u.im - FRAC_2_SQRT_PI.mul_add(d_u.re, exp.im)).abs() <= tol
        );
    }

    /// On the axes the complex kernels match the real kernels bit for bit,
    /// with the signed zeros of `complex_error.md`.
    #[test]
    fn axes_match_the_real_kernels(x in any64(), negative_zero in any::<bool>()) {
        let zero = if negative_zero { -0.0 } else { 0.0 };
        let pair = |re: f64, im: f64| {
            if x.is_nan() {
                z64(f64::NAN, f64::NAN)
            } else {
                z64(re, im)
            }
        };
        prop_assert!(same_complex64(
            ComplexErrorFunction::faddeeva(z64(zero, x)),
            pair(ErrorFunction::erfcx(x), zero)
        ));
        prop_assert!(same_complex64(
            ComplexErrorFunction::dawson(z64(x, zero)),
            pair(DawsonIntegral::dawson(x), zero)
        ));
        prop_assert!(same_complex64(
            ComplexErrorFunction::erf(z64(x, zero)),
            pair(ErrorFunction::erf(x), zero)
        ));
        prop_assert!(same_complex64(
            ComplexErrorFunction::erf(z64(zero, x)),
            pair(zero, DawsonIntegral::erfi(x))
        ));
        prop_assert!(same_complex64(
            ComplexErrorFunction::erfc(z64(x, zero)),
            pair(ErrorFunction::erfc(x), -zero)
        ));
        prop_assert!(same_complex64(
            ComplexErrorFunction::erfc(z64(zero, x)),
            pair(1.0, -DawsonIntegral::erfi(x))
        ));
    }

    /// Binary64 agrees with the complex power series inside the unit square
    /// and with Laplace's continued fraction for $w(z)$ in the upper half
    /// plane ($\operatorname{Im} z \ge 1$).
    #[test]
    fn binary64_agrees_with_series_and_continued_fraction(
        a in binade64(-8..0),
        b in binade64(-8..0),
        x in binade64(-4..4),
        y in binade64(0..4),
    ) {
        let small = z64(a, b);
        let erf_val = ComplexErrorFunction::erf(small);
        let erf_ref = series_erf(small);
        let tol_small = 1e-13 * (1.0 + erf_ref.re.hypot(erf_ref.im));
        prop_assert!(
            (erf_val.re - erf_ref.re).abs() <= tol_small
                && (erf_val.im - erf_ref.im).abs() <= tol_small,
            "erf({small:?}) = {erf_val:?} against {erf_ref:?}"
        );
        let upper = z64(x, y.abs());
        let w_val = ComplexErrorFunction::faddeeva(upper);
        let w_ref = continued_fraction_w(upper);
        prop_assert!(
            (w_val.re - w_ref.re).abs() <= 32.0 * ulp(w_ref.re)
                && (w_val.im - w_ref.im).abs() <= 32.0 * ulp(w_ref.im),
            "w({upper:?}) = {w_val:?} against {w_ref:?}"
        );
    }

    /// Binary32 stays within $0.5 + 2^{-13}$ ULP of binary64 on each
    /// component, or within $2^{-35}$ of $3(1 + e^{|x^2 - y^2|})$, which bounds
    /// every magnitude $S$ of `complex_error.md` ($|w| \le 1$ in the closed
    /// upper half plane); next to the overflow threshold both share a sign.
    #[test]
    fn binary32_kernels_stay_within_their_bound_of_binary64(re in any32(), im in any32()) {
        let narrow = Complex { re, im };
        let (x, y) = (f64::from(re), f64::from(im));
        let wide = z64(x, y);
        let scale = 3.0 * (1.0 + y.mul_add(y, -(x * x)).abs().exp());
        let close = |value: f32, reference: f64| {
            within32(value, reference, 1.0 / 8192.0)
                || (scale.is_finite()
                    && (f64::from(value) - reference).abs()
                        <= scale * f64::from_bits(0x3dc0_0000_0000_0000))
                || (f64::from(value).abs() >= f64::from(f32::MAX) / 2.0
                    && reference.abs() >= f64::from(f32::MAX) / 2.0
                    && value.is_sign_negative() == reference.is_sign_negative())
        };
        let pairs = [
            (ComplexErrorFunction::erf(narrow), ComplexErrorFunction::erf(wide)),
            (ComplexErrorFunction::erfc(narrow), ComplexErrorFunction::erfc(wide)),
            (ComplexErrorFunction::erfcx(narrow), ComplexErrorFunction::erfcx(wide)),
            (ComplexErrorFunction::erfi(narrow), ComplexErrorFunction::erfi(wide)),
            (ComplexErrorFunction::dawson(narrow), ComplexErrorFunction::dawson(wide)),
            (ComplexErrorFunction::faddeeva(narrow), ComplexErrorFunction::faddeeva(wide)),
        ];
        for (value, reference) in pairs {
            prop_assert!(
                close(value.re, reference.re) && close(value.im, reference.im),
                "{narrow:?}: {value:?} against {reference:?}"
            );
        }
    }
}

#[test]
fn special_values_follow_the_contract() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    // NaN in either component gives (NaN, NaN) in all six functions.
    for z in [z64(nan, 0.0), z64(0.0, nan), z64(nan, inf), z64(inf, nan)] {
        for value in [
            ComplexErrorFunction::erf(z),
            ComplexErrorFunction::erfc(z),
            ComplexErrorFunction::erfcx(z),
            ComplexErrorFunction::erfi(z),
            ComplexErrorFunction::dawson(z),
            ComplexErrorFunction::faddeeva(z),
        ] {
            assert!(value.re.is_nan() && value.im.is_nan(), "{z:?} -> {value:?}");
        }
    }
    // Infinite components off the axes and on the imaginary axis of Dawson.
    assert!(same_complex64(
        ComplexErrorFunction::faddeeva(z64(inf, 1.0)),
        z64(0.0, 0.0)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::faddeeva(z64(-inf, 1.0)),
        z64(0.0, -0.0)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::faddeeva(z64(inf, -1.0)),
        z64(-0.0, 0.0)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::faddeeva(z64(1.0, inf)),
        z64(0.0, 0.0)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::faddeeva(z64(1.0, -inf)),
        z64(nan, nan)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::faddeeva(z64(0.0, -inf)),
        z64(inf, 0.0)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::faddeeva(z64(-0.0, -inf)),
        z64(inf, -0.0)
    ));

    assert!(same_complex64(
        ComplexErrorFunction::dawson(z64(inf, 1.0)),
        z64(0.0, -0.0)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::dawson(z64(-inf, -1.0)),
        z64(-0.0, 0.0)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::dawson(z64(0.0, inf)),
        z64(0.0, inf)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::dawson(z64(-0.0, -inf)),
        z64(-0.0, -inf)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::dawson(z64(1.0, inf)),
        z64(nan, nan)
    ));

    assert!(same_complex64(
        ComplexErrorFunction::erf(z64(inf, 1.0)),
        z64(1.0, 0.0)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::erf(z64(-inf, -1.0)),
        z64(-1.0, -0.0)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::erf(z64(1.0, inf)),
        z64(nan, nan)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::erfc(z64(inf, 1.0)),
        z64(0.0, -0.0)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::erfc(z64(-inf, 1.0)),
        z64(2.0, -0.0)
    ));
    assert!(same_complex64(
        ComplexErrorFunction::erfc(z64(1.0, inf)),
        z64(nan, nan)
    ));
}

#[test]
fn partition_seams_and_cold_regimes_stay_continuous() {
    let before = |x: f64| f64::from_bits(x.to_bits() - 1);
    let after = |x: f64| f64::from_bits(x.to_bits() + 1);
    // P1/P2/P3/P4 seams of w(z): x = 1/2, y = 1/2, |z| = 8, y = 2^-15, x = 26.
    for (x, y) in [
        (0.5, 3.0),
        (3.0, 0.5),
        (0.5, 0.5),
        (6.0, 5.291_502_622_129_181),
        (15.0, f64::from_bits(0x3f00_0000_0000_0000)),
        (26.0, 1e-10),
    ] {
        let left = ComplexErrorFunction::faddeeva(z64(before(x), y));
        let right = ComplexErrorFunction::faddeeva(z64(after(x), y));
        assert!(
            (left.re - right.re).abs() <= 1e-12 * left.re.abs().max(1e-300)
                && (left.im - right.im).abs() <= 1e-12 * left.im.abs().max(1e-300),
            "seam ({x}, {y}): {left:?} against {right:?}"
        );
    }
    // Cold regimes: tiny lifted component, huge component, huge-against-tiny,
    // and the diagonal |x| = |y| up to 1e300.
    let tiny = f64::from_bits(1);
    let near_axis = ComplexErrorFunction::erf(z64(tiny, 1.0));
    assert!(
        near_axis.re > 0.0 && near_axis.re.is_finite() && near_axis.im.is_finite(),
        "{near_axis:?}"
    );
    let lifted = ComplexErrorFunction::faddeeva(z64(30.0, f64::from_bits(0x0490_0000_0000_0000)));
    assert!(
        lifted.re > 0.0 && lifted.im > 0.0 && lifted.re.is_finite(),
        "{lifted:?}"
    );
    let extreme_phase = ComplexErrorFunction::erf(z64(
        f64::from_bits(0x0170_0000_0000_0000),
        f64::from_bits(0x7e70_0000_0000_0000),
    ));
    assert!(
        extreme_phase.re.is_infinite() && extreme_phase.im.is_infinite(),
        "{extreme_phase:?}"
    );
    let diagonal = ComplexErrorFunction::faddeeva(z64(1e300, 1e300));
    let expected = FRAC_2_SQRT_PI / (4.0 * 1e300);
    assert!(
        (diagonal.re - expected).abs() <= 4.0 * ulp(expected)
            && (diagonal.im - expected).abs() <= 4.0 * ulp(expected),
        "{diagonal:?} against {expected}"
    );
}
