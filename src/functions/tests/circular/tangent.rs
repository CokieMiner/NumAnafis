//! Complex hyperbolic tangent, cotangent, secant, and cosecant, and the
//! complex circular functions built on them: special values, symmetry, the
//! real and imaginary axes, the defining quotients of the real kernels, and
//! the binary32 kernels against the binary64 ones.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    Circular, ComplexCircular, ComplexTangent, Hyperbolic,
    support::{CASES, any64, binade32, binade64, offset64, same32, same64},
};

/// Complex $\tanh$, $\coth$, $\operatorname{sech}$, $\operatorname{csch}$,
/// $\tan$, $\cot$, $\sec$, $\csc$ of a binary64 operand, as pairs of
/// components.
fn all64(re: f64, im: f64) -> [(f64, f64); 8] {
    let z = Complex { re, im };
    [
        ComplexTangent::tanh(z),
        ComplexTangent::coth(z),
        ComplexTangent::sech(z),
        ComplexTangent::csch(z),
        ComplexCircular::tan(z),
        ComplexCircular::cot(z),
        ComplexCircular::sec(z),
        ComplexCircular::csc(z),
    ]
    .map(|value| (value.re, value.im))
}

fn all32(re: f32, im: f32) -> [(f32, f32); 8] {
    let z = Complex { re, im };
    [
        ComplexTangent::tanh(z),
        ComplexTangent::coth(z),
        ComplexTangent::sech(z),
        ComplexTangent::csch(z),
        ComplexCircular::tan(z),
        ComplexCircular::cot(z),
        ComplexCircular::sec(z),
        ComplexCircular::csc(z),
    ]
    .map(|value| (value.re, value.im))
}

/// Whether each function of `all64` is odd; the others are even.
const ODD: [bool; 8] = [true, true, false, true, true, true, false, true];

/// Real parts across every regime: zero or subnormal, below $2^{-199}$, next
/// to 32, moderate, up to 1500, and every encoding.
fn real_part() -> impl Strategy<Value = f64> {
    prop_oneof![
        any::<u64>().prop_map(|word| f64::from_bits(word & 0x800f_ffff_ffff_ffff)),
        binade64(-1022..-199),
        binade64(4..6),
        binade64(-10..11),
        offset64(-1500..1500),
        any64(),
    ]
}

/// Imaginary parts from every encoding, or below $2^{-199}$.
fn imaginary_part() -> impl Strategy<Value = f64> {
    prop_oneof![3 => any64(), 1 => binade64(-1022..-199)]
}

/// Operands where every value of `quotients` is normal: one component below
/// $2^{-500}$ and the other at least $2^{-200}$, both moderate, or $a$ up to
/// 300 with $b$ away from zero.
fn normal_quotients() -> impl Strategy<Value = (f64, f64)> {
    prop_oneof![
        (binade64(-700..-500), binade64(-200..30)),
        (binade64(-200..5), binade64(-700..-500)),
        (binade64(-400..5), binade64(-400..30)),
        (
            binade64(5..9).prop_map(|a| a.clamp(-300.0, 300.0)),
            binade64(-30..30)
        ),
    ]
}

/// The defining quotients from the real kernels, each value rounded: within
/// about $9u$ of the exact components where every value is normal.
fn quotients(re: f64, im: f64) -> [(f64, f64); 4] {
    let (sinh_a, cosh_a) = (Hyperbolic::sinh(re), Hyperbolic::cosh(re));
    let (sin_b, cos_b) = Circular::sin_cos(im);
    let (hyperbolic, cosine, sine) = (sinh_a * sinh_a, cos_b * cos_b, sin_b * sin_b);
    let (tangent, cotangent) = (hyperbolic + cosine, hyperbolic + sine);
    [
        (sinh_a * cosh_a / tangent, sin_b * cos_b / tangent),
        (sinh_a * cosh_a / cotangent, -(sin_b * cos_b) / cotangent),
        (cosh_a * cos_b / tangent, -(sinh_a * sin_b) / tangent),
        (sinh_a * cos_b / cotangent, -(cosh_a * sin_b) / cotangent),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Parity and conjugation bit for bit; $\tan z = -i\tanh(iz)$,
    /// $\cot z = i\coth(iz)$, $\sec z = \operatorname{sech}(iz)$, and
    /// $\csc z = i\operatorname{csch}(iz)$ with $iz = -b + ia$; on the real axis
    /// the real functions with the zero signed as the numerator, and on the
    /// imaginary axis the real circular functions.
    #[test]
    fn complex_functions_are_symmetric_and_rotated_on_the_axes(re in real_part(), im in imaginary_part()) {
        let values = all64(re, im);
        for ((value, odd), (negated, conjugate)) in values
            .into_iter()
            .zip(ODD)
            .zip(all64(-re, -im).into_iter().zip(all64(re, -im)))
        {
            let sign = if odd { -1.0 } else { 1.0 };
            prop_assert!(same64(negated.0, sign * value.0) && same64(negated.1, sign * value.1));
            prop_assert!(same64(conjugate.0, value.0) && same64(conjugate.1, -value.1));
        }
        let [tanh_iz, coth_iz, sech_iz, csch_iz, ..] = all64(-im, re);
        let [.., tan, cot, sec, csc] = values;
        for (circular, rotated) in [
            (tan, (tanh_iz.1, -tanh_iz.0)),
            (cot, (-coth_iz.1, coth_iz.0)),
            (sec, sech_iz),
            (csc, (-csch_iz.1, csch_iz.0)),
        ] {
            prop_assert!(same64(circular.0, rotated.0) && same64(circular.1, rotated.1));
        }
        if re.is_finite() {
            let real = [
                (Hyperbolic::tanh(re), 0.0),
                (Hyperbolic::coth(re), -0.0),
                (Hyperbolic::sech(re), 0.0_f64.copysign(-re)),
                (Hyperbolic::csch(re), -0.0),
            ];
            for (value, expected) in all64(re, 0.0).into_iter().zip(real) {
                prop_assert!(same64(value.0, expected.0) && same64(value.1, expected.1));
            }
        }
        if im.is_finite() && im != 0.0 {
            let (sin, cos) = Circular::sin_cos(im);
            let circular = [
                (0.0, Circular::tan(im)),
                (0.0, -Circular::cot(im)),
                (Circular::sec(im), -0.0_f64.copysign(sin)),
                (0.0_f64.copysign(cos), -Circular::csc(im)),
            ];
            for (value, expected) in all64(0.0, im).into_iter().zip(circular) {
                prop_assert!(same64(value.0, expected.0) && same64(value.1, expected.1));
            }
        }
    }

    #[test]
    fn binary64_kernels_follow_their_defining_quotients((re, im) in normal_quotients()) {
        for (value, reference) in all64(re, im).into_iter().zip(quotients(re, im)) {
            for (component, expected) in [(value.0, reference.0), (value.1, reference.1)] {
                prop_assert!(
                    (component - expected).abs() <= expected.abs() * f64::from_bits(0x3ce0_0000_0000_0000),
                    "{component} against {expected}"
                );
            }
        }
    }

    /// Binary64 components err by at most $0.5 + 2^{-5}$ ulp (`tangent.md`),
    /// below $2^{-52}$ relative; the binary32 bound is $0.5 + 2^{-19}$ ULP.
    /// Exponents in $[-149, 60]$: tiny, moderate, large, and Payne-Hanek.
    #[test]
    fn binary32_complex_kernels_stay_within_their_bound_of_binary64(re in binade32(-127..61), im in binade32(-127..61)) {
        let wide = all64(f64::from(re), f64::from(im));
        for (value, reference) in all32(re, im).into_iter().zip(wide) {
            for (component, expected) in [(value.0, reference.0), (value.1, reference.1)] {
                if component.is_infinite() || component.is_nan() {
                    prop_assert!(expected.abs() > f64::from(f32::MAX) || expected.is_nan());
                } else {
                    let magnitude = f64::from(component).abs().max(expected.abs());
                    let exponent = (magnitude.to_bits() >> 52).saturating_sub(23);
                    let spacing = f64::from_bits(exponent.max(1023 - 149) << 52);
                    let allowance = spacing * (0.5 + f64::from_bits(0x3ec0_0000_0000_0000));
                    let reference_error = magnitude * f64::from_bits(0x3cb0_0000_0000_0000);
                    prop_assert!(
                        (f64::from(component) - expected).abs() <= allowance + reference_error,
                        "{component} against {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn complex_special_values_follow_annex_g() {
    let (infinity, nan) = (f64::INFINITY, f64::NAN);
    // z, then tanh z (G.6.2.6); at a = +-inf the zero is signed as sin 2b,
    // or as b where b is infinite or NaN (Annex G leaves it open).
    let tangents = [
        (0.0, 0.0, (0.0, 0.0)),
        (-0.0, 0.0, (-0.0, 0.0)),
        (0.0, -0.0, (0.0, -0.0)),
        (0.0, infinity, (0.0, nan)),
        (-0.0, nan, (-0.0, nan)),
        (1.0, infinity, (nan, nan)),
        (1.0, nan, (nan, nan)),
        (infinity, 1.0, (1.0, 0.0)),
        (infinity, 2.0, (1.0, -0.0)),
        (-infinity, 2.0, (-1.0, -0.0)),
        (infinity, infinity, (1.0, 0.0)),
        (infinity, -infinity, (1.0, -0.0)),
        (-infinity, nan, (-1.0, 0.0)),
        (nan, 0.0, (nan, 0.0)),
        (nan, -0.0, (nan, -0.0)),
        (nan, 1.0, (nan, nan)),
        (nan, nan, (nan, nan)),
    ];
    // z, then sech z and csch z: reciprocals of cosh z and sinh z, and zeros
    // signed as the numerators at infinite a with infinite or NaN b.
    let reciprocals = [
        (infinity, infinity, (0.0, -0.0), (0.0, -0.0)),
        (infinity, -infinity, (0.0, 0.0), (0.0, 0.0)),
        (-infinity, infinity, (0.0, 0.0), (-0.0, -0.0)),
        (-infinity, nan, (0.0, 0.0), (-0.0, -0.0)),
        (-infinity, 2.0, (-0.0, 0.0), (0.0, -0.0)),
        (infinity, 2.0, (-0.0, -0.0), (-0.0, -0.0)),
        (infinity, 0.0, (0.0, -0.0), (0.0, -0.0)),
        (nan, 1.0, (nan, nan), (nan, nan)),
    ];
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "The operands and expected values are exact in binary32"
    )]
    let narrow = |value: f64| value as f32;
    let check = |re: f64, im: f64, index: usize, expected: (f64, f64)| {
        let wide = all64(re, im).get(index).copied().unwrap_or_default();
        let short = all32(narrow(re), narrow(im))
            .get(index)
            .copied()
            .unwrap_or_default();
        assert!(
            same64(wide.0, expected.0) && same64(wide.1, expected.1),
            "function {index} at {re} + {im}i: {} + {}i",
            wide.0,
            wide.1
        );
        assert!(
            same32(short.0, narrow(expected.0)) && same32(short.1, narrow(expected.1)),
            "binary32 function {index} at {re} + {im}i: {} + {}i",
            short.0,
            short.1
        );
    };
    for (re, im, expected) in tangents {
        check(re, im, 0, expected);
        // coth z = 1/tanh z = +-1 -+ i0 at infinite a.
        if re.is_infinite() {
            check(re, im, 1, (expected.0, -expected.1));
        }
    }
    for (re, im, secant, cosecant) in reciprocals {
        check(re, im, 2, secant);
        check(re, im, 3, cosecant);
    }
}
