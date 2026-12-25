//! Complex hyperbolic sine and cosine and the complex sine and cosine built
//! on them, in radians and half turns: symmetry and the real axis, the
//! binary32 kernels against the binary64 ones, exact zeros of the half-turn
//! forms against the products of the real kernels, and the Annex G special
//! values.

use core::f64::consts::PI;

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    Circular, ComplexCircular, ComplexHyperbolic, Hyperbolic,
    support::{CASES, any64, binade32, binade64, offset64, same32, same64, ulp},
};

/// Complex $\sinh$, $\cosh$, $\sin$, $\cos$ of a binary64 operand, as pairs
/// of components.
fn complex64(re: f64, im: f64) -> [(f64, f64); 4] {
    let z = Complex { re, im };
    [
        ComplexHyperbolic::sinh(z),
        ComplexHyperbolic::cosh(z),
        ComplexCircular::sin(z),
        ComplexCircular::cos(z),
    ]
    .map(|value| (value.re, value.im))
}

fn complex32(re: f32, im: f32) -> [(f32, f32); 4] {
    let z = Complex { re, im };
    [
        ComplexHyperbolic::sinh(z),
        ComplexHyperbolic::cosh(z),
        ComplexCircular::sin(z),
        ComplexCircular::cos(z),
    ]
    .map(|value| (value.re, value.im))
}

/// Real parts across every regime: zero or subnormal, tiny to beyond 708,
/// up to 1500, and every encoding.
fn real_part() -> impl Strategy<Value = f64> {
    prop_oneof![
        any::<u64>().prop_map(|word| f64::from_bits(word & 0x800f_ffff_ffff_ffff)),
        binade64(-1007..10),
        offset64(-1500..1500),
        any64(),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// `sinh` and `sin` are odd, `cosh` and `cos` even, and all commute with
    /// conjugation; on the real axis they are the real functions, with the
    /// zero signed as $\cosh a\sin b$, $\sinh a\sin b$, $\cos a\sinh b$, or
    /// $-\sin a\sinh b$.
    #[test]
    fn complex_functions_are_symmetric_and_real_on_the_axes(re in real_part(), im in any64()) {
        let values = complex64(re, im);
        let z = Complex { re, im };
        let (pair_sh, pair_ch) = ComplexHyperbolic::sinh_cosh(z);
        let (pair_s, pair_c) = ComplexCircular::sin_cos(z);
        prop_assert!(same64(pair_sh.re, values[0].0) && same64(pair_sh.im, values[0].1));
        prop_assert!(same64(pair_ch.re, values[1].0) && same64(pair_ch.im, values[1].1));
        prop_assert!(same64(pair_s.re, values[2].0) && same64(pair_s.im, values[2].1));
        prop_assert!(same64(pair_c.re, values[3].0) && same64(pair_c.im, values[3].1));
        for ((index, value), (negated, conjugate)) in values
            .into_iter()
            .enumerate()
            .zip(complex64(-re, -im).into_iter().zip(complex64(re, -im)))
        {
            let sign = if index % 2 == 0 { -1.0 } else { 1.0 };
            prop_assert!(same64(negated.0, sign * value.0) && same64(negated.1, sign * value.1));
            prop_assert!(same64(conjugate.0, value.0) && same64(conjugate.1, -value.1));
        }
        if re.is_finite() {
            let [sine, cosine, circular_sine, circular_cosine] = complex64(re, 0.0);
            let (sin, cos) = Circular::sin_cos(re);
            prop_assert!(same64(sine.0, Hyperbolic::sinh(re)) && same64(sine.1, 0.0));
            prop_assert!(same64(cosine.0, Hyperbolic::cosh(re)) && same64(cosine.1, 0.0_f64.copysign(re)));
            prop_assert!(same64(circular_sine.0, sin) && same64(circular_sine.1, 0.0_f64.copysign(cos)));
            prop_assert!(same64(circular_cosine.0, cos) && same64(circular_cosine.1, -0.0_f64.copysign(sin)));
        }
    }

    /// Binary64 components err by at most $0.5 + 2^{-6}$ ulp
    /// (`complex_hyperbolic.md`), below $2^{-52}$ relative; the binary32 bound
    /// is $0.5 + 2^{-19}$ ULP. Exponents in $[-149, 60]$: tiny, moderate,
    /// large, and Payne-Hanek.
    #[test]
    fn binary32_complex_kernels_stay_within_their_bound_of_binary64(
        re in binade32(-127..61),
        im in binade32(-127..61),
    ) {
        let wide = complex64(f64::from(re), f64::from(im));
        let narrow = complex32(re, im);
        let z32 = Complex { re, im };
        let (sh32, ch32) = ComplexHyperbolic::sinh_cosh(z32);
        let (s32, c32) = ComplexCircular::sin_cos(z32);
        prop_assert!(same32(sh32.re, narrow[0].0) && same32(sh32.im, narrow[0].1));
        prop_assert!(same32(ch32.re, narrow[1].0) && same32(ch32.im, narrow[1].1));
        prop_assert!(same32(s32.re, narrow[2].0) && same32(s32.im, narrow[2].1));
        prop_assert!(same32(c32.re, narrow[3].0) && same32(c32.im, narrow[3].1));
        for (value, reference) in narrow.into_iter().zip(wide) {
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

    /// At integers $\sin(\pi a)$ is an exact zero with the sign of $a$, also
    /// against an infinite $\cosh$, and at half-integers $\cos(\pi a)$ is $+0$;
    /// the real axis gives the real kernels; parities and conjugation hold bit
    /// for bit; and the components follow the products of the real kernels,
    /// where the rounding of $\pi b$ moves $\sinh$ and $\cosh$ by up to
    /// $4|\pi b|$ ulps.
    #[test]
    fn complex_half_turns_vanish_exactly_and_follow_the_products(
        whole in -1000..1001_i32,
        b in -4.0..4.0_f64,
    ) {
        let integer = f64::from(whole);
        for im in [b, f64::INFINITY, -f64::INFINITY] {
            let sine = ComplexCircular::sin_pi(Complex { re: integer, im });
            prop_assert!(sine.re == 0.0 && sine.re.is_sign_negative() == integer.is_sign_negative());
            let cosine = ComplexCircular::cos_pi(Complex { re: integer + 0.5, im });
            prop_assert!(same64(cosine.re, 0.0));
        }
        let a = integer.mul_add(0.001, b);
        let axis = ComplexCircular::sin_pi(Complex { re: a, im: 0.0 });
        prop_assert!(same64(axis.re, Circular::sin_pi(a)) && axis.im == 0.0);
        let z = Complex { re: a, im: b };
        let value = ComplexCircular::sin_pi(z);
        let negated = ComplexCircular::sin_pi(Complex { re: -a, im: -b });
        let conjugate = ComplexCircular::sin_pi(Complex { re: a, im: -b });
        prop_assert!(same64(negated.re, -value.re) && same64(negated.im, -value.im));
        prop_assert!(same64(conjugate.re, value.re) && same64(conjugate.im, -value.im));
        let cosine = ComplexCircular::cos_pi(z);
        let even = ComplexCircular::cos_pi(Complex { re: -a, im: -b });
        prop_assert!(same64(even.re, cosine.re) && same64(even.im, cosine.im));
        let (sinh_b, cosh_b) = (Hyperbolic::sinh(PI * b), Hyperbolic::cosh(PI * b));
        let expected = [
            Circular::sin_pi(a) * cosh_b,
            Circular::cos_pi(a) * sinh_b,
            Circular::cos_pi(a) * cosh_b,
            -(Circular::sin_pi(a) * sinh_b),
        ];
        let allowance = 8.0 * (1.0 + (PI * b).abs()) * f64::EPSILON;
        for (computed, reference) in [value.re, value.im, cosine.re, cosine.im].into_iter().zip(expected) {
            prop_assert!((computed - reference).abs() <= allowance * reference.abs(), "{computed} against {reference}");
        }
    }

    /// Binary32 components err by at most $0.5 + 2^{-19}$ ulp, and the
    /// binary64 ones by far less.
    #[test]
    fn binary32_complex_half_turns_stay_within_their_bound_of_binary64(
        re in binade32(-20..6),
        im in binade32(-20..4),
    ) {
        let narrow = Complex { re, im };
        let wide = Complex { re: f64::from(re), im: f64::from(im) };
        for (value, exact) in [
            (ComplexCircular::sin_pi(narrow), ComplexCircular::sin_pi(wide)),
            (ComplexCircular::cos_pi(narrow), ComplexCircular::cos_pi(wide)),
        ] {
            for (component, reference) in [(value.re, exact.re), (value.im, exact.im)] {
                let unit = (ulp(reference) * 536_870_912.0).max(f64::from(f32::from_bits(1)));
                prop_assert!((f64::from(component) - reference).abs() <= 0.5001 * unit, "{component} against {reference}");
            }
        }
    }
}

#[test]
fn complex_special_values_follow_annex_g() {
    let (infinity, nan) = (f64::INFINITY, f64::NAN);
    // z, then sinh z and cosh z (G.6.2.5, G.6.2.4); where Annex G leaves a sign
    // open, sinh keeps the zero or infinity of a, cosh gives +inf and the zero
    // sign of sinh a sin b.
    let cases = [
        (0.0, 0.0, (0.0, 0.0), (1.0, 0.0)),
        (-0.0, 0.0, (-0.0, 0.0), (1.0, -0.0)),
        (-0.0, -0.0, (-0.0, -0.0), (1.0, 0.0)),
        (0.0, infinity, (0.0, nan), (nan, 0.0)),
        (-0.0, nan, (-0.0, nan), (nan, -0.0)),
        (1.0, infinity, (nan, nan), (nan, nan)),
        (1.0, nan, (nan, nan), (nan, nan)),
        (infinity, 0.0, (infinity, 0.0), (infinity, 0.0)),
        (-infinity, -0.0, (-infinity, -0.0), (infinity, 0.0)),
        (infinity, 2.0, (-infinity, infinity), (-infinity, infinity)),
        (-infinity, 2.0, (infinity, infinity), (-infinity, -infinity)),
        (infinity, infinity, (infinity, nan), (infinity, nan)),
        (-infinity, nan, (-infinity, nan), (infinity, nan)),
        (nan, 0.0, (nan, 0.0), (nan, 0.0)),
        (nan, -0.0, (nan, -0.0), (nan, -0.0)),
        (nan, 1.0, (nan, nan), (nan, nan)),
        (nan, nan, (nan, nan), (nan, nan)),
    ];
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "The operands and expected values are exact in binary32"
    )]
    for (re, im, sine, cosine) in cases {
        let [wide_sine, wide_cosine, ..] = complex64(re, im);
        let [narrow_sine, narrow_cosine, ..] = complex32(re as f32, im as f32);
        for (value, narrow, expected, name) in [
            (wide_sine, narrow_sine, sine, "sinh"),
            (wide_cosine, narrow_cosine, cosine, "cosh"),
        ] {
            assert!(
                same64(value.0, expected.0) && same64(value.1, expected.1),
                "{name}({re} + {im}i) = {} + {}i",
                value.0,
                value.1
            );
            assert!(
                same32(narrow.0, expected.0 as f32) && same32(narrow.1, expected.1 as f32),
                "{name}({re} + {im}i) = {} + {}i",
                narrow.0,
                narrow.1
            );
        }
    }
}
