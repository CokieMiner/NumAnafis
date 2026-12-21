//! Circular kernels: the shared reduction, symmetries, exact values, and the
//! binary32 kernels against the binary64 ones.

use core::f64::consts::PI;

use proptest::prelude::*;

use super::{
    Circular,
    support::{CASES, binade32, binade64, same32, same64, within},
};

/// The nine one-value functions, in the order of `Circular`.
fn all64(x: f64) -> [f64; 9] {
    [
        Circular::sin(x),
        Circular::cos(x),
        Circular::tan(x),
        Circular::cot(x),
        Circular::sec(x),
        Circular::csc(x),
        Circular::sin_pi(x),
        Circular::cos_pi(x),
        Circular::sinc(x),
    ]
}

fn all32(x: f32) -> [f32; 9] {
    [
        Circular::sin(x),
        Circular::cos(x),
        Circular::tan(x),
        Circular::cot(x),
        Circular::sec(x),
        Circular::csc(x),
        Circular::sin_pi(x),
        Circular::cos_pi(x),
        Circular::sinc(x),
    ]
}

/// `sin`, `tan`, `cot`, `csc`, and `sin_pi` are odd; `cos`, `sec`, `cos_pi`,
/// and `sinc` are even.
const PARITY: [bool; 9] = [true, false, true, true, false, true, true, false, false];

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Exponents in $[-40, 80]$ (binary32: $[-30, 60]$) cover both reductions
    /// and the half-turn cut at $2^{45}$.
    #[test]
    fn functions_have_their_parity_and_sin_cos_pairs_them(
        x in binade64(-40..81),
        narrow in binade32(-30..61),
    ) {
        for ((positive, negative), odd) in all64(x).into_iter().zip(all64(-x)).zip(PARITY) {
            let expected = if odd { -positive } else { positive };
            prop_assert!(same64(negative, expected));
        }
        for ((positive, negative), odd) in all32(narrow).into_iter().zip(all32(-narrow)).zip(PARITY) {
            let expected = if odd { -positive } else { positive };
            prop_assert!(same32(negative, expected));
        }
        let (sine, cosine) = Circular::sin_cos(x);
        prop_assert!(same64(sine, Circular::sin(x)) && same64(cosine, Circular::cos(x)));
        let (narrow_sine, narrow_cosine) = Circular::sin_cos(narrow);
        prop_assert!(same32(narrow_sine, Circular::sin(narrow)) && same32(narrow_cosine, Circular::cos(narrow)));
    }

    /// Binary64 circular kernels match `std` on both Cody-Waite and Payne-Hanek
    /// ranges; reciprocals and `sinc` match their definitions, and `sin_pi` /
    /// `cos_pi` preserve the Pythagorean identity and agree with `std` on small
    /// arguments.
    #[test]
    fn binary64_kernels_match_std(x in binade64(-40..40), small in binade64(-40..-2)) {
        let [sine, cosine, tangent, cotangent, secant, cosecant, sin_pi, cos_pi, cardinal] =
            all64(x);
        let (std_sin, std_cos) = x.sin_cos();
        let std_tan = x.tan();
        prop_assert!(within(sine, std_sin, 2.0), "sin({x}): {sine} vs {std_sin}");
        prop_assert!(within(cosine, std_cos, 2.0), "cos({x}): {cosine} vs {std_cos}");
        prop_assert!(within(tangent, std_tan, 2.0), "tan({x}): {tangent} vs {std_tan}");
        for (value, reference, label) in [
            (cotangent, 1.0 / std_tan, "cot"),
            (secant, 1.0 / std_cos, "sec"),
            (cosecant, 1.0 / std_sin, "csc"),
            (cardinal, std_sin / x, "sinc"),
        ] {
            if reference.is_normal() {
                prop_assert!(within(value, reference, 4.0), "{label}({x}): {value} vs {reference}");
            }
        }
        prop_assert!(
            within(sin_pi.mul_add(sin_pi, cos_pi * cos_pi), 1.0, 4.0),
            "sin_pi^2 + cos_pi^2 at {x}"
        );
        prop_assert!(within(Circular::sin_pi(small), (PI * small).sin(), 4.0));
        prop_assert!(within(Circular::cos_pi(small), (PI * small).cos(), 4.0));
    }

    /// The binary64 kernels err by at most $0.5 + 2^{-6}$ binary64 ULP
    /// (`sine.md`), below $2^{-52}$ relative; the binary32 bound is
    /// $0.5 + 2^{-20}$ ULP.
    #[test]
    fn binary32_kernels_stay_within_their_bound_of_binary64(narrow in binade32(-30..61)) {
        let wide = all64(f64::from(narrow));
        for (value, reference) in all32(narrow).into_iter().zip(wide) {
            let magnitude = f64::from(value).abs().max(reference.abs());
            // One binary32 ulp of the larger magnitude, for normal results.
            let exponent = (magnitude.to_bits() >> 52).saturating_sub(23);
            let spacing = f64::from_bits(exponent.max(1023 - 149) << 52);
            let error = (f64::from(value) - reference).abs();
            let allowance = spacing * (0.5 + f64::from_bits(0x3eb0_0000_0000_0000));
            let reference_error = magnitude * f64::from_bits(0x3cb0_0000_0000_0000);
            prop_assert!(error <= allowance + reference_error, "{value} against {reference}");
        }
    }
}

#[test]
fn special_values_follow_the_contract() {
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let values = all64(x);
        assert!(values.iter().take(8).all(|value| value.is_nan()), "{x}");
        assert!(
            same64(values[8], if x.is_nan() { f64::NAN } else { 0.0 }),
            "sinc({x})"
        );
    }
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let values = all32(x);
        assert!(values.iter().take(8).all(|value| value.is_nan()), "{x}");
        assert!(
            same32(values[8], if x.is_nan() { f32::NAN } else { 0.0 }),
            "sinc({x})"
        );
    }
    for x in [
        0.0,
        -0.0,
        f64::from_bits(1),
        -f64::from_bits(0x1fff_ffff_ffff_ffff),
    ] {
        let [
            sine,
            cosine,
            tangent,
            cotangent,
            secant,
            cosecant,
            _,
            half_cosine,
            cardinal,
        ] = all64(x);
        assert!(same64(sine, x) && same64(tangent, x), "{x}");
        assert!(
            same64(cosine, 1.0) && same64(secant, 1.0) && same64(cardinal, 1.0),
            "{x}"
        );
        assert!(
            same64(cotangent, 1.0 / x) && same64(cosecant, 1.0 / x),
            "{x}"
        );
        assert!(same64(half_cosine, 1.0), "{x}");
    }
    for x in [
        0.0_f32,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(0x0080_0000),
    ] {
        let [
            sine,
            cosine,
            tangent,
            cotangent,
            secant,
            cosecant,
            _,
            half_cosine,
            cardinal,
        ] = all32(x);
        assert!(same32(sine, x) && same32(tangent, x), "{x}");
        assert!(
            same32(cosine, 1.0) && same32(secant, 1.0) && same32(cardinal, 1.0),
            "{x}"
        );
        assert!(
            same32(cotangent, 1.0 / x) && same32(cosecant, 1.0 / x),
            "{x}"
        );
        assert!(same32(half_cosine, 1.0), "{x}");
    }
}

#[test]
fn half_turns_are_exact_at_multiples_of_one_half() {
    // Twice the first operand of each run; past 2^53 (binary64) and 2^24
    // (binary32) every value is an even integer.
    for start in [0.0, 2048.0, 7e13, 3.5e14, 9e15, 1.8e16, 2e300] {
        for step in 0..2048_i32 {
            let x = f64::midpoint(start, f64::from(step));
            let whole = x.fract().to_bits() == 0;
            let base = if whole { x } else { x - 0.5 };
            let sign = if (base % 2.0).to_bits() == 0 {
                1.0
            } else {
                -1.0
            };
            for value in [x, -x] {
                let (sine, cosine) = (Circular::sin_pi(value), Circular::cos_pi(value));
                if whole {
                    assert!(same64(sine, 0.0_f64.copysign(value)), "sin_pi({value})");
                    assert!(same64(cosine, sign), "cos_pi({value})");
                } else {
                    assert!(
                        same64(sine, 1.0_f64.copysign(value) * sign),
                        "sin_pi({value})"
                    );
                    assert!(same64(cosine, 0.0), "cos_pi({value})");
                }
            }
        }
    }
    for start in [0.0_f32, 2048.0, 8.4e6, 3.3e7, 2e30] {
        for step in 0..2048_u16 {
            let x = f32::midpoint(start, f32::from(step));
            let whole = x.fract().to_bits() == 0;
            let base = if whole { x } else { x - 0.5 };
            let sign = if (base % 2.0).to_bits() == 0 {
                1.0
            } else {
                -1.0
            };
            for value in [x, -x] {
                let (sine, cosine) = (Circular::sin_pi(value), Circular::cos_pi(value));
                if whole {
                    assert!(same32(sine, 0.0_f32.copysign(value)), "sin_pi({value})");
                    assert!(same32(cosine, sign), "cos_pi({value})");
                } else {
                    assert!(
                        same32(sine, 1.0_f32.copysign(value) * sign),
                        "sin_pi({value})"
                    );
                    assert!(same32(cosine, 0.0), "cos_pi({value})");
                }
            }
        }
    }
}
