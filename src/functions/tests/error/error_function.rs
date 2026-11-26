//! Error function kernels (`erf`, `erfc`, `erfcx`): symmetries and identities,
//! binary64 against the Taylor series in double words below 1 and against
//! Laplace's continued fraction above, the binary32 kernels against the
//! binary64 ones, special values, thresholds, and tiny/huge asymptotics.

use core::f64::consts::FRAC_2_SQRT_PI;

use proptest::prelude::*;

use super::{
    ErrorFunction, Exponential,
    support::{
        CASES, accurate_sum, any32, any64, binade64, double_distance, double_quotient,
        exact_product, offset64, same32, same64, within, within32,
    },
};

/// $2/\sqrt\pi$ as a double word.
const TWO_OVER_ROOT_PI: (f64, f64) = (
    f64::from_bits(0x3ff2_0dd7_5042_9b6d),
    f64::from_bits(0x3c71_ae3a_914f_ed80),
);

/// The thresholds of `erf.rs`: `SATURATION`, `DOUBLED`, `UNDERFLOW`, `OVERFLOW`.
const SATURATION: f64 = f64::from_bits(0x4017_afb4_8dc9_6627);
const DOUBLED: f64 = f64::from_bits(0x4017_744f_8f74_e94b);
const UNDERFLOW: f64 = f64::from_bits(0x403b_39dc_41e4_8bfd);
const OVERFLOW: f64 = f64::from_bits(0x403a_a0f4_d2e0_63cf);

/// The same thresholds of binary32.
const SATURATION32: f32 = f32::from_bits(0x407a_d445);
const DOUBLED32: f32 = f32::from_bits(0x4075_47cb);
const UNDERFLOW32: f32 = f32::from_bits(0x4120_ddfc);

/// The product of two double words, to about $2^{-104}$ relative.
fn double_product((a, a_low): (f64, f64), (b, b_low): (f64, f64)) -> (f64, f64) {
    let (product, error) = exact_product(a, b);
    let low = a.mul_add(b_low, a_low * b) + error;
    let sum = product + low;
    (sum, low - (sum - product))
}

/// $\operatorname{erf} x$ for $|x| \le 1$ as a double word: the alternating
/// series $\frac{2}{\sqrt\pi}\sum (-1)^n x^{2n+1}/(n!(2n + 1))$ to 32 terms
/// (the rest is below $2^{-117}$), each term a double word, summed
/// accurately.
fn taylor(x: f64) -> (f64, f64) {
    let square = exact_product(x, x);
    let mut term = (x, 0.0);
    let mut parts = [0.0; 65];
    let (pairs, _) = parts.as_chunks_mut::<2>();
    for (n, [first, second]) in (0..32_u32).zip(pairs) {
        if n > 0 {
            term = double_quotient(double_product(term, square), (f64::from(n), 0.0));
        }
        let (high, low) = double_quotient(term, (f64::from(2 * n + 1), 0.0));
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        *first = sign * high;
        *second = sign * low;
    }
    let high = accurate_sum(parts);
    if let Some(last) = parts.last_mut() {
        *last = -high;
    }
    double_product((high, accurate_sum(parts)), TWO_OVER_ROOT_PI)
}

/// $\operatorname{erfcx} x = e^{x^2}\operatorname{erfc} x$ for $x \ge 1$:
/// Laplace's continued fraction
/// $\sqrt\pi F(x) = 1/(x + \tfrac{1}{2}/(x + 1/(x + \tfrac{3}{2}/(x + \cdots))))$
/// (Abramowitz and Stegun 7.1.14) from 400 levels. All terms are positive: the
/// value is within a few ulps.
fn continued_fraction_scaled(x: f64) -> f64 {
    let mut denominator = x;
    for k in (1..400_u32).rev() {
        denominator = x + f64::from(k) / 2.0 / denominator;
    }
    (FRAC_2_SQRT_PI / 2.0) / denominator
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// `erf` is odd to the bit, $\operatorname{erfc}(-x) = 2 - \operatorname{erfc} x$
    /// within an ulp of 2, $\operatorname{erf} x + \operatorname{erfc} x = 1$
    /// within $2^{-51}$ ($2^{-22}$ in binary32), and
    /// $\operatorname{erfcx}(-x) + \operatorname{erfcx} x = 2e^{x^2}$ for
    /// $|x| < 26$ within 5 ulps.
    #[test]
    fn symmetries_and_the_complement_identity_hold(x in any64(), narrow in any32()) {
        let (value, complement) = (ErrorFunction::erf(x), ErrorFunction::erfc(x));
        prop_assert!(same64(ErrorFunction::erf(-x), -value));
        if x.is_finite() {
            let pair = complement + ErrorFunction::erfc(-x);
            prop_assert!((pair - 2.0).abs() <= f64::EPSILON * 2.0, "erfc({x}) + erfc(-x) = {pair}");
            let one = value + complement;
            prop_assert!((one - 1.0).abs() <= f64::EPSILON * 2.0, "erf + erfc at {x}: {one}");
            if x.abs() < 26.0 {
                let (square, low) = exact_product(x, x);
                let growth = Exponential::exp(square);
                let expected = 2.0 * growth.mul_add(low, growth);
                let sum = ErrorFunction::erfcx(x) + ErrorFunction::erfcx(-x);
                prop_assert!(within(sum, expected, 5.0), "erfcx({x}) + erfcx(-x) = {sum} against {expected}");
            }
        }
        let (narrow_value, narrow_complement) = (ErrorFunction::erf(narrow), ErrorFunction::erfc(narrow));
        prop_assert!(same32(ErrorFunction::erf(-narrow), -narrow_value));
        if narrow.is_finite() {
            let pair = narrow_complement + ErrorFunction::erfc(-narrow);
            prop_assert!((pair - 2.0).abs() <= f32::EPSILON * 2.0, "erfc({narrow}) + erfc(-x) = {pair}");
            let one = narrow_value + narrow_complement;
            prop_assert!((one - 1.0).abs() <= f32::EPSILON * 2.0, "erf + erfc at {narrow}: {one}");
        }
    }

    /// Below 1 the kernels stay within their bounds of the double-word
    /// series ($0.5 + 2^{-7}$ and $0.5 + 2^{-5}$ ULP, `erf.md`), and `erfcx`
    /// agrees with $e^{x^2}\operatorname{erfc} x$ within 3 ulps. Exponents
    /// from $-969$ keep the reference products exact.
    #[test]
    fn binary64_agrees_with_the_taylor_series(x in binade64(-969..0)) {
        let reference = taylor(x);
        let distance = double_distance(ErrorFunction::erf(x), reference);
        prop_assert!(distance <= 0.5 + 1.0 / 128.0, "erf({x}): {distance} ulp");
        let one = accurate_sum([1.0, -reference.0, -reference.1]);
        let complement = (one, accurate_sum([1.0, -reference.0, -reference.1, -one]));
        let complement_distance = double_distance(ErrorFunction::erfc(x), complement);
        prop_assert!(complement_distance <= 0.5 + 1.0 / 32.0, "erfc({x}): {complement_distance} ulp");
        let scaled_reference = Exponential::exp(x * x) * (complement.0 + complement.1);
        prop_assert!(
            within(ErrorFunction::erfcx(x), scaled_reference, 3.0),
            "erfcx({x}) = {} against {scaled_reference}",
            ErrorFunction::erfcx(x)
        );
    }

    /// From 1 to 26 `erfcx` stays within 3 ulps of Laplace's continued
    /// fraction, `erfc` within 6 ulps of $e^{-x^2}$ times it (the reference
    /// adds its own exponential and product roundings), and `erf` within 3
    /// ulps of $1 - \operatorname{erfc}$.
    #[test]
    fn binary64_agrees_with_the_continued_fraction(x in offset64(1..26)) {
        let scaled = continued_fraction_scaled(x);
        let scaled_value = ErrorFunction::erfcx(x);
        prop_assert!(
            within(scaled_value, scaled, 3.0),
            "erfcx({x}) = {scaled_value} against {scaled}"
        );
        let (square, low) = exact_product(x, x);
        let factor = Exponential::exp(-square);
        let reference = factor.mul_add(-low, factor) * scaled;
        let complement = ErrorFunction::erfc(x);
        prop_assert!(
            within(complement, reference, 6.0),
            "erfc({x}) = {complement} against {reference}"
        );
        let value = ErrorFunction::erf(x);
        prop_assert!(
            within(value, 1.0 - reference, 3.0),
            "erf({x}) = {value} against {}",
            1.0 - reference
        );
    }

    /// The binary32 kernels stay within $0.5 + 2^{-21}$, $0.5 + 2^{-17}$, and
    /// $0.5 + 2^{-17}$ binary32 ULP of the binary64 ones, which err by less
    /// than $2^{-52}$ relative.
    #[test]
    fn binary32_kernels_stay_within_their_bound_of_binary64(narrow in any32()) {
        let wide = f64::from(narrow);
        prop_assert!(within32(ErrorFunction::erf(narrow), ErrorFunction::erf(wide), 1.0 / 2_097_152.0));
        prop_assert!(within32(ErrorFunction::erfc(narrow), ErrorFunction::erfc(wide), 1.0 / 131_072.0));
        let scaled_narrow = ErrorFunction::erfcx(narrow);
        let scaled_wide = ErrorFunction::erfcx(wide);
        if scaled_narrow.is_infinite() {
            prop_assert!(scaled_wide > f64::from(f32::MAX) || scaled_wide.is_infinite());
        } else {
            prop_assert!(within32(scaled_narrow, scaled_wide, 1.0 / 131_072.0));
        }
    }
}

#[test]
fn special_values_follow_the_contract() {
    assert!(
        ErrorFunction::erf(f64::NAN).is_nan()
            && ErrorFunction::erfc(f64::NAN).is_nan()
            && ErrorFunction::erfcx(f64::NAN).is_nan()
    );
    assert!(
        ErrorFunction::erf(f32::NAN).is_nan()
            && ErrorFunction::erfc(f32::NAN).is_nan()
            && ErrorFunction::erfcx(f32::NAN).is_nan()
    );
    for sign in [1.0, -1.0] {
        let zero = 0.0 * sign;
        assert!(
            same64(ErrorFunction::erf(zero), zero)
                && same64(ErrorFunction::erfc(zero), 1.0)
                && same64(ErrorFunction::erfcx(zero), 1.0)
        );
        assert!(same64(ErrorFunction::erf(f64::INFINITY * sign), sign));
        assert!(same64(
            ErrorFunction::erfc(f64::INFINITY * sign),
            1.0 - sign
        ));
        let narrow = if sign > 0.0 { 0.0_f32 } else { -0.0_f32 };
        assert!(
            same32(ErrorFunction::erf(narrow), narrow)
                && same32(ErrorFunction::erfc(narrow), 1.0)
                && same32(ErrorFunction::erfcx(narrow), 1.0)
        );
    }
    assert!(
        same64(ErrorFunction::erfcx(f64::INFINITY), 0.0)
            && same64(ErrorFunction::erfcx(f64::NEG_INFINITY), f64::INFINITY)
    );
    assert!(
        same32(ErrorFunction::erf(-0.0_f32), -0.0)
            && same32(ErrorFunction::erf(f32::INFINITY), 1.0)
            && same32(ErrorFunction::erf(f32::NEG_INFINITY), -1.0)
    );
    assert!(
        same32(ErrorFunction::erfc(f32::INFINITY), 0.0)
            && same32(ErrorFunction::erfc(f32::NEG_INFINITY), 2.0)
    );
    assert!(
        same32(ErrorFunction::erfcx(f32::INFINITY), 0.0)
            && same32(ErrorFunction::erfcx(f32::NEG_INFINITY), f32::INFINITY)
    );
}

#[test]
fn thresholds_round_like_the_exact_values() {
    let before = |x: f64| f64::from_bits(x.to_bits() - 1);
    let before32 = |x: f32| f32::from_bits(x.to_bits() - 1);
    assert!(same64(ErrorFunction::erf(SATURATION), 1.0));
    assert!(same64(
        ErrorFunction::erf(before(SATURATION)),
        1.0 - f64::EPSILON / 2.0
    ));
    assert!(same64(ErrorFunction::erfc(-DOUBLED), 2.0));
    assert!(same64(
        ErrorFunction::erfc(-before(DOUBLED)),
        2.0 - f64::EPSILON
    ));
    assert!(same64(ErrorFunction::erfc(UNDERFLOW), 0.0));
    assert!(same64(
        ErrorFunction::erfc(before(UNDERFLOW)),
        f64::from_bits(1)
    ));
    assert!(same64(ErrorFunction::erfcx(-OVERFLOW), f64::INFINITY));
    assert!(ErrorFunction::erfcx(-before(OVERFLOW)).is_finite());
    assert!(same32(ErrorFunction::erf(SATURATION32), 1.0));
    assert!(same32(
        ErrorFunction::erf(before32(SATURATION32)),
        1.0 - f32::EPSILON / 2.0
    ));
    assert!(same32(ErrorFunction::erfc(-DOUBLED32), 2.0));
    assert!(same32(
        ErrorFunction::erfc(-before32(DOUBLED32)),
        2.0 - f32::EPSILON
    ));
    assert!(same32(ErrorFunction::erfc(UNDERFLOW32), 0.0));
    assert!(same32(
        ErrorFunction::erfc(before32(UNDERFLOW32)),
        f32::from_bits(1)
    ));
    // Binary32 erfcx crossing near -9.3824148.
    let overflow32 = f32::from_bits(0x4116_1e5f);
    assert!(same32(ErrorFunction::erfcx(-overflow32), f32::INFINITY));
    assert!(ErrorFunction::erfcx(-before32(overflow32)).is_finite());
    // The edges of the binary64 paths: 1/4, 1/2, 25, and 32.
    for x in [0.25, 0.5, 25.0, 32.0] {
        let below = before(x);
        for (left, right) in [
            (ErrorFunction::erf(below), ErrorFunction::erf(x)),
            (ErrorFunction::erfc(x), ErrorFunction::erfc(below)),
            (ErrorFunction::erfcx(x), ErrorFunction::erfcx(below)),
        ] {
            assert!(left <= right, "{x}");
        }
    }
}

#[test]
fn tiny_and_huge_operands_follow_their_asymptotics() {
    // Below 2^-900 erf x rounds (2/sqrt(pi)) x, and erfc and erfcx are 1.
    for x in [f64::from_bits(1), f64::from_bits(3), 1e-310, 1e-300, 2e-272] {
        let expected = double_product((x, 0.0), TWO_OVER_ROOT_PI).0;
        let tolerance = if x < 1e-300 { 1.0 } else { 0.5 };
        assert!(within(ErrorFunction::erf(x), expected, tolerance), "{x}");
        assert!(
            same64(ErrorFunction::erf(-x), -ErrorFunction::erf(x))
                && same64(ErrorFunction::erfc(x), 1.0)
                && same64(ErrorFunction::erfcx(x), 1.0)
                && same64(ErrorFunction::erfcx(-x), 1.0)
        );
    }
    assert!(same64(
        ErrorFunction::erf(f64::from_bits(1)),
        f64::from_bits(1)
    ));
    assert!(same32(
        ErrorFunction::erf(f32::from_bits(1)),
        f32::from_bits(1)
    ));
    assert!(
        same32(ErrorFunction::erfc(f32::from_bits(1)), 1.0)
            && same32(ErrorFunction::erfcx(f32::from_bits(1)), 1.0)
    );
    // From 2^900 on, erfcx x rounds 1/(x sqrt(pi)) once, into subnormals.
    for x in [
        f64::from_bits(0x7830_0000_0000_0000),
        f64::from_bits(0x7e40_0000_0000_0000),
        f64::from_bits(0x7e70_0000_0000_0000),
        1e305,
        1e308,
        f64::MAX,
    ] {
        let expected = (0.5 * TWO_OVER_ROOT_PI.0) / x;
        assert!(
            within(ErrorFunction::erfcx(x), expected, 1.0),
            "erfcx({x}) = {} against {expected}",
            ErrorFunction::erfcx(x)
        );
    }
}
