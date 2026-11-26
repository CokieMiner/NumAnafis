//! Real hyperbolic kernels: symmetry and the shared reduction of
//! `sinh_cosh`, binary64 against sums of exponentials, the binary32 kernels
//! against the binary64 ones, special values, and the limits of each format.

use proptest::prelude::*;

use super::{
    Exponential, Hyperbolic,
    support::{CASES, any32, binade32, binade64, same32, same64, ulp},
};

/// $\sinh$, $\cosh$, $\tanh$, $\coth$, $\operatorname{sech}$,
/// $\operatorname{csch}$.
fn all64(x: f64) -> [f64; 6] {
    [
        Hyperbolic::sinh(x),
        Hyperbolic::cosh(x),
        Hyperbolic::tanh(x),
        Hyperbolic::coth(x),
        Hyperbolic::sech(x),
        Hyperbolic::csch(x),
    ]
}

fn all32(x: f32) -> [f32; 6] {
    [
        Hyperbolic::sinh(x),
        Hyperbolic::cosh(x),
        Hyperbolic::tanh(x),
        Hyperbolic::coth(x),
        Hyperbolic::sech(x),
        Hyperbolic::csch(x),
    ]
}

/// Whether each function is odd.
const ODD: [bool; 6] = [true, false, true, true, false, true];

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Operands across every path: tiny, around the reduction grids,
    /// moderate, the thresholds 22 and 708, and beyond overflow.
    #[test]
    fn odd_and_even_functions_are_symmetric_and_the_pair_matches(
        x in binade64(-1007..10),
        narrow in any32(),
    ) {
        let (sine, cosine) = Hyperbolic::sinh_cosh(x);
        let values = all64(x);
        prop_assert!(same64(sine, values[0]) && same64(cosine, values[1]));
        for ((value, mirror), odd) in values.into_iter().zip(all64(-x)).zip(ODD) {
            let expected = if odd { -value } else { value };
            prop_assert!(same64(mirror, expected));
        }
        let (narrow_sine, narrow_cosine) = Hyperbolic::sinh_cosh(narrow);
        let narrow_values = all32(narrow);
        prop_assert!(same32(narrow_sine, narrow_values[0]) && same32(narrow_cosine, narrow_values[1]));
        for ((value, mirror), odd) in narrow_values.into_iter().zip(all32(-narrow)).zip(ODD) {
            let expected = if odd { -value } else { value };
            prop_assert!(same32(mirror, expected) || value.is_nan());
        }
    }

    /// $(e^x - 1 - (e^{-x} - 1))/2$ adds two terms of opposite signs, so its
    /// relative error is at most about $0.52u$ from each term plus one
    /// rounding: within $1.1$ ulp of $\sinh x$; $\cosh x = (e^x + e^{-x})/2$
    /// likewise. Exponents in $[-40, 8]$: small operands, the cancelling grid
    /// cells, and moderate ones.
    #[test]
    fn binary64_agrees_with_sums_of_exponentials(x in binade64(-40..9)) {
        let sine = (Exponential::exp_m1(x) - Exponential::exp_m1(-x)) / 2.0;
        let cosine = Exponential::exp(x).midpoint(Exponential::exp(-x));
        let (value, other) = (Hyperbolic::sinh(x), Hyperbolic::cosh(x));
        prop_assert!((value - sine).abs() <= 1.1 * ulp(sine), "sinh: {value} against {sine}");
        prop_assert!((other - cosine).abs() <= 1.1 * ulp(cosine), "cosh: {other} against {cosine}");
    }

    /// The binary64 kernels err by less than $0.5 + 2^{-8}$ binary64 ULP
    /// (`sinh.md`), below $2^{-52}$ relative; the binary32 bound is at
    /// most $0.5 + 2^{-19}$ ULP. Exponents in $[-30, 7]$ give every binary32
    /// result, from subnormal to overflow.
    #[test]
    fn binary32_kernels_stay_within_their_bound_of_binary64(narrow in binade32(-30..8)) {
        let wide = all64(f64::from(narrow));
        for (value, reference) in all32(narrow).into_iter().zip(wide) {
            if value.is_infinite() {
                prop_assert!(reference.abs() > f64::from(f32::MAX));
            } else {
                let magnitude = f64::from(value).abs().max(reference.abs());
                // One binary32 ulp of the larger magnitude, or the subnormal spacing.
                let exponent = (magnitude.to_bits() >> 52).saturating_sub(23);
                let spacing = f64::from_bits(exponent.max(1023 - 149) << 52);
                let allowance = spacing * (0.5 + f64::from_bits(0x3ec0_0000_0000_0000));
                let reference_error = magnitude * f64::from_bits(0x3cb0_0000_0000_0000);
                prop_assert!(
                    (f64::from(value) - reference).abs() <= allowance + reference_error,
                    "{value} against {reference}"
                );
            }
        }
    }
}

#[test]
fn special_values_follow_the_contract() {
    assert!(all64(f64::NAN).iter().all(|value| value.is_nan()));
    assert!(all32(f32::NAN).iter().all(|value| value.is_nan()));
    for sign in [1.0, -1.0] {
        let infinity = f64::INFINITY * sign;
        let expected = [infinity, f64::INFINITY, sign, sign, 0.0, 0.0 * sign];
        let zero = 0.0 * sign;
        let at_zero = [zero, 1.0, zero, infinity, 1.0, infinity];
        for (index, (value, (limit, origin))) in all64(infinity)
            .into_iter()
            .zip(all64(zero))
            .zip(expected.into_iter().zip(at_zero))
            .enumerate()
        {
            assert!(same64(value.0, limit), "function {index} at {infinity}");
            assert!(same64(value.1, origin), "function {index} at {zero}");
        }
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "The expected values are exact in binary32"
        )]
        for (index, (value, (limit, origin))) in all32(infinity as f32)
            .into_iter()
            .zip(all32(zero as f32))
            .zip(expected.into_iter().zip(at_zero))
            .enumerate()
        {
            assert!(
                same32(value.0, limit as f32),
                "function {index} at {infinity}"
            );
            assert!(same32(value.1, origin as f32), "function {index} at {zero}");
        }
    }
}

#[test]
fn limits_of_each_format_round_like_the_exact_values() {
    // sinh and cosh reach the overflow threshold at 710.4758600739 (binary64)
    // and 89.4159862624 (binary32); 2 e^-a reaches half the least subnormal
    // at 745.8263662825 and 104.6652242646.
    for function in [Hyperbolic::sinh, Hyperbolic::cosh] {
        assert!(function(710.475_f64).is_finite() && same64(function(710.476), f64::INFINITY));
    }
    for function in [Hyperbolic::sinh, Hyperbolic::cosh] {
        assert!(function(89.415_f32).is_finite() && same32(function(89.416), f32::INFINITY));
    }
    let least = f64::from_bits(1);
    for function in [Hyperbolic::sech, Hyperbolic::csch] {
        assert!(same64(function(745.5_f64), least) && same64(function(745.9), 0.0));
    }
    let least32 = f32::from_bits(1);
    for function in [Hyperbolic::sech, Hyperbolic::csch] {
        assert!(same32(function(104.5_f32), least32) && same32(function(104.7), 0.0));
    }
    for x in [19.1, 21.99, 22.0, 1e300] {
        assert!(
            same64(Hyperbolic::tanh(x), 1.0) && same64(Hyperbolic::coth(x), 1.0),
            "{x}"
        );
    }
    // Below 2^-27 the cubic terms are below a quarter ulp.
    for x in [2e-9, 1e-200, 3e-320, f64::from_bits(1)] {
        assert!(
            same64(Hyperbolic::sinh(x), x) && same64(Hyperbolic::tanh(x), x),
            "{x}"
        );
        assert!(
            same64(Hyperbolic::cosh(x), 1.0) && same64(Hyperbolic::sech(x), 1.0),
            "{x}"
        );
    }
    // coth x and csch x are 1/x within a relative x^2/3.
    let tiny = 1e-300;
    assert!(
        same64(Hyperbolic::coth(tiny), 1.0 / tiny) && same64(Hyperbolic::csch(-tiny), -1.0 / tiny)
    );
    assert!(same64(Hyperbolic::coth(f64::from_bits(1)), f64::INFINITY));
    assert!(same32(Hyperbolic::coth(f32::from_bits(1)), f32::INFINITY));
}
