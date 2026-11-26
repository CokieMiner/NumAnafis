//! Dawson's integral and the imaginary error function: symmetries and the
//! scaling identity, binary64 against the Taylor series in double words below
//! 1 and Rybicki's approximation above, binary32 against binary64, special
//! values, thresholds and the peak of $D$, and tiny/huge asymptotics.

use core::f64::consts::FRAC_2_SQRT_PI;

use proptest::prelude::*;

use super::{
    DawsonIntegral, Exponential,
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

/// The overflow threshold of binary64 `erfi` (`dawson.rs`).
const OVERFLOW: f64 = f64::from_bits(0x403a_b6ca_dfb6_2b44);

/// The product of two double words, to about $2^{-104}$ relative.
fn double_product((a, a_low): (f64, f64), (b, b_low): (f64, f64)) -> (f64, f64) {
    let (product, error) = exact_product(a, b);
    let low = a.mul_add(b_low, a_low * b) + error;
    let sum = product + low;
    (sum, low - (sum - product))
}

/// $D(x) = \sum_{n \ge 0} (-2)^n x^{2n + 1} / (2n + 1)!!$ for $|x| \le 1$ as a
/// double word (40 terms, the rest below $2^{-122}$).
fn taylor_dawson(x: f64) -> (f64, f64) {
    let square = exact_product(x, x);
    let mut term = (x, 0.0);
    let mut parts = [0.0; 81];
    let (pairs, _) = parts.as_chunks_mut::<2>();
    for (n, [first, second]) in (0..40_u32).zip(pairs) {
        if n > 0 {
            let scaled = double_product(term, square);
            term = double_quotient(
                (-2.0 * scaled.0, -2.0 * scaled.1),
                (f64::from(2 * n + 1), 0.0),
            );
        }
        *first = term.0;
        *second = term.1;
    }
    let high = accurate_sum(parts);
    if let Some(last) = parts.last_mut() {
        *last = -high;
    }
    (high, accurate_sum(parts))
}

/// $\operatorname{erfi} x = \frac{2}{\sqrt\pi}\sum_{n \ge 0} x^{2n + 1}/(n!(2n + 1))$
/// for $|x| \le 1$ as a double word (32 terms, the rest below $2^{-117}$).
fn taylor_erfi(x: f64) -> (f64, f64) {
    let square = exact_product(x, x);
    let mut term = (x, 0.0);
    let mut parts = [0.0; 65];
    let (pairs, _) = parts.as_chunks_mut::<2>();
    for (n, [first, second]) in (0..32_u32).zip(pairs) {
        if n > 0 {
            term = double_quotient(double_product(term, square), (f64::from(n), 0.0));
        }
        let (high, low) = double_quotient(term, (f64::from(2 * n + 1), 0.0));
        *first = high;
        *second = low;
    }
    let high = accurate_sum(parts);
    if let Some(last) = parts.last_mut() {
        *last = -high;
    }
    double_product((high, accurate_sum(parts)), TWO_OVER_ROOT_PI)
}

/// $D(x)$ for $x \in [1, 32)$ by Rybicki's approximation
/// $D(x) \approx \frac{1}{\sqrt\pi}\sum_{k\text{ odd}} e^{-(x - kh)^2}/k$
/// with $h = 1/4$ ($e^{-\pi^2/(2h)^2} < 2^{-57}$), centered on the nearest
/// even integer to $x/h$ so no denominator vanishes.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "x / (2h) < 64 fits i32 with a wide margin"
)]
fn rybicki(x: f64) -> f64 {
    const H: f64 = 0.25;
    let center = 2 * ((x / (2.0 * H) + 0.5) as i32);
    let mut total = 0.0;
    for offset in -28..28_i32 {
        let index = center + 2 * offset + 1;
        let shifted = f64::from(index).mul_add(-H, x);
        total += Exponential::exp(-(shifted * shifted)) / f64::from(index);
    }
    (FRAC_2_SQRT_PI / 2.0) * total
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Both kernels are odd to the bit in both formats, and
    /// $\operatorname{erfi} x = \frac{2}{\sqrt\pi}e^{x^2}D(x)$ for $|x| < 26$
    /// within 5 ulps.
    #[test]
    fn symmetries_and_scaling_identity_hold(x in any64(), narrow in any32()) {
        let (d, imaginary) = (DawsonIntegral::dawson(x), DawsonIntegral::erfi(x));
        prop_assert!(same64(DawsonIntegral::dawson(-x), -d));
        prop_assert!(same64(DawsonIntegral::erfi(-x), -imaginary));
        if x.is_finite() && x.abs() < 26.0 {
            let (square, low) = exact_product(x, x);
            let growth = Exponential::exp(square);
            let expected = FRAC_2_SQRT_PI * growth.mul_add(low, growth) * d;
            prop_assert!(
                within(imaginary, expected, 5.0),
                "erfi({x}) = {imaginary} against {expected}"
            );
        }
        prop_assert!(same32(DawsonIntegral::dawson(-narrow), -DawsonIntegral::dawson(narrow)));
        prop_assert!(same32(DawsonIntegral::erfi(-narrow), -DawsonIntegral::erfi(narrow)));
    }

    /// Below 1 the binary64 kernels stay within their proved bounds of the
    /// double-word series ($0.5 + 2^{-6}$ and $0.5 + 2^{-4}$ ULP, `dawson.md`).
    #[test]
    fn binary64_agrees_with_the_taylor_series(x in binade64(-969..0)) {
        let dawson_distance = double_distance(DawsonIntegral::dawson(x), taylor_dawson(x));
        prop_assert!(dawson_distance <= 0.5 + 1.0 / 64.0, "dawson({x}): {dawson_distance} ulp");
        let erfi_distance = double_distance(DawsonIntegral::erfi(x), taylor_erfi(x));
        prop_assert!(erfi_distance <= 0.5 + 1.0 / 16.0, "erfi({x}): {erfi_distance} ulp");
    }

    /// From 1 to 32 `dawson` agrees with Rybicki's approximation within 16
    /// ulps, and from 32 to $2^{500}$ with the asymptotic series
    /// $\frac{1}{2x}(1 + \frac{1}{2x^2} + \frac{3}{4x^4} + \frac{15}{8x^6})$
    /// within 4 ulps.
    #[test]
    fn binary64_agrees_with_rybicki_and_asymptotic(
        moderate in offset64(1..32),
        large in binade64(5..500),
    ) {
        let reference = rybicki(moderate);
        let value = DawsonIntegral::dawson(moderate);
        prop_assert!(
            within(value, reference, 16.0),
            "dawson({moderate}) = {value} against {reference}"
        );
        let r = 1.0 / (large * large);
        let series = r.mul_add(
            r.mul_add(
                r.mul_add(
                    r.mul_add(
                        r.mul_add(
                            r.mul_add(r.mul_add(1_055.742_187_5, 162.421_875), 29.531_25),
                            6.5625,
                        ),
                        1.875,
                    ),
                    0.75,
                ),
                0.5,
            ),
            1.0,
        );
        let far_reference = series / (2.0 * large);
        let far_value = DawsonIntegral::dawson(large);
        prop_assert!(
            within(far_value, far_reference, 4.0),
            "dawson({large}) = {far_value} against {far_reference}"
        );
    }

    /// The binary32 kernels stay within $0.5 + 2^{-14}$ and $0.5 + 2^{-16}$
    /// binary32 ULP of the binary64 ones.
    #[test]
    fn binary32_kernels_stay_within_their_bound_of_binary64(narrow in any32()) {
        let wide = f64::from(narrow);
        prop_assert!(within32(
            DawsonIntegral::dawson(narrow),
            DawsonIntegral::dawson(wide),
            1.0 / 16_384.0
        ));
        let erfi_narrow = DawsonIntegral::erfi(narrow);
        let erfi_wide = DawsonIntegral::erfi(wide);
        if erfi_narrow.is_infinite() {
            prop_assert!(erfi_wide.abs() > f64::from(f32::MAX) || erfi_wide.is_infinite());
            prop_assert_eq!(erfi_narrow.is_sign_negative(), erfi_wide.is_sign_negative());
        } else {
            prop_assert!(within32(erfi_narrow, erfi_wide, 1.0 / 65_536.0));
        }
    }
}

#[test]
fn special_values_follow_the_contract() {
    assert!(DawsonIntegral::dawson(f64::NAN).is_nan() && DawsonIntegral::erfi(f64::NAN).is_nan());
    assert!(DawsonIntegral::dawson(f32::NAN).is_nan() && DawsonIntegral::erfi(f32::NAN).is_nan());
    for sign in [1.0, -1.0] {
        let zero = 0.0 * sign;
        assert!(same64(DawsonIntegral::dawson(zero), zero));
        assert!(same64(DawsonIntegral::erfi(zero), zero));
        assert!(same64(DawsonIntegral::dawson(f64::INFINITY * sign), zero));
        assert!(same64(
            DawsonIntegral::erfi(f64::INFINITY * sign),
            f64::INFINITY * sign
        ));
        let narrow = if sign > 0.0 { 0.0_f32 } else { -0.0_f32 };
        let infinite = if sign > 0.0 {
            f32::INFINITY
        } else {
            f32::NEG_INFINITY
        };
        assert!(same32(DawsonIntegral::dawson(narrow), narrow));
        assert!(same32(DawsonIntegral::erfi(narrow), narrow));
        assert!(same32(DawsonIntegral::dawson(infinite), narrow));
        assert!(same32(DawsonIntegral::erfi(infinite), infinite));
    }
}

#[test]
fn thresholds_and_peak_match_their_values() {
    let before = |x: f64| f64::from_bits(x.to_bits() - 1);
    let before32 = |x: f32| f32::from_bits(x.to_bits() - 1);
    assert!(same64(DawsonIntegral::erfi(OVERFLOW), f64::INFINITY));
    assert!(same64(DawsonIntegral::erfi(-OVERFLOW), f64::NEG_INFINITY));
    assert!(DawsonIntegral::erfi(before(OVERFLOW)).is_finite());
    // Binary32 erfi crossing near 9.5680771.
    let overflow32 = f32::from_bits(0x4119_16d8);
    assert!(same32(DawsonIntegral::erfi(overflow32), f32::INFINITY));
    assert!(DawsonIntegral::erfi(before32(overflow32)).is_finite());
    // Maximum of D near x0 = 0.9241388730045918, where 2 x0 D(x0) = 1.
    let peak = 0.924_138_873_004_591_8;
    let maximum = DawsonIntegral::dawson(peak);
    assert!(within(2.0 * peak * maximum, 1.0, 2.0), "{maximum}");
    assert!(DawsonIntegral::dawson(peak - 1e-6) < maximum);
    assert!(DawsonIntegral::dawson(peak + 1e-6) < maximum);
    // Monotonicity across the regime edges 1/4, 26, and 32.
    for x in [0.25, 26.0, 32.0] {
        let below = before(x);
        if x < 0.5 {
            assert!(DawsonIntegral::dawson(below) <= DawsonIntegral::dawson(x));
        } else {
            assert!(DawsonIntegral::dawson(x) <= DawsonIntegral::dawson(below));
        }
        if x <= 26.0 {
            assert!(DawsonIntegral::erfi(below) <= DawsonIntegral::erfi(x));
        }
    }
}

#[test]
fn tiny_and_huge_operands_follow_their_asymptotics() {
    for x in [f64::from_bits(1), f64::from_bits(3), 1e-310, 1e-300, 2e-272] {
        assert!(same64(DawsonIntegral::dawson(x), x), "{x}");
        let expected = double_product((x, 0.0), TWO_OVER_ROOT_PI).0;
        let tolerance = if x < 1e-300 { 1.0 } else { 0.5 };
        assert!(within(DawsonIntegral::erfi(x), expected, tolerance), "{x}");
    }
    for x in [
        f64::from_bits(0x7830_0000_0000_0000),
        f64::from_bits(0x7e40_0000_0000_0000),
        f64::from_bits(0x7e70_0000_0000_0000),
        1e305,
        1e308,
        f64::MAX,
    ] {
        assert!(same64(DawsonIntegral::dawson(x), 0.5 / x), "{x}");
        assert!(same64(DawsonIntegral::dawson(-x), -0.5 / x), "{x}");
    }
}
