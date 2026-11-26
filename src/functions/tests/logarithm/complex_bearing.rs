//! Complex `atan2`: symmetries, scaling across the fast and exact paths, the
//! real axis, the sheet and the logarithm against direct binary64 formulas,
//! binary32 against binary64, and special values.
//!
//! The direct formulas take $\operatorname{Arg} u - \operatorname{Arg}(uv)/2$
//! modulo $2\pi$ and $(\ln|v|^2 - \ln|u|^2)/4$ from rounded components: they
//! are accurate to about $10^{-14}$ absolute, enough to tell the sheets and to
//! check the magnitude, while `tools/ulp` measures the bound against MPC.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    Arctangent, ComplexArctangent, ComplexBearing,
    support::{CASES, any32, binade64, same64, ulp, within32},
};

/// The components of $A(y, x)$ as words.
fn bits(value: Complex<f64>) -> (u64, u64) {
    (value.re.to_bits(), value.im.to_bits())
}

/// $A(y, x)$ of binary64 components, `y` first.
fn atan2(c: f64, d: f64, a: f64, b: f64) -> Complex<f64> {
    ComplexBearing::atan2(Complex { re: c, im: d }, Complex { re: a, im: b })
}

/// A second operand $y = c + id$ for $x = a + ib$: random, or with $d$ moved
/// by `word`'s low bits in ulps from where $ac + bd$, $ad - bc$, or $ab + cd$
/// cancels, from $d = \pm a$, or from a branch point $y = \pm ix$.
fn companion(a: f64, b: f64, c: f64, d: f64, word: u64, kind: u8) -> (f64, f64) {
    let step =
        |value: f64| f64::from_bits(value.to_bits().wrapping_add((word & 7).wrapping_sub(3)));
    match kind {
        0 => (c, d),
        1 => (c, step(-(a * c) / b)),
        2 => (c, step(b * c / a)),
        3 => (c, step(-(a * b) / c)),
        4 => (c, step(if word & 8 == 0 { a } else { -a })),
        _ => (step(-b), step(a)),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// $A(-y, x) = -A(y, x)$ and $A(\bar y, \bar x) = \overline{A(y, x)}$, bit for
    /// bit off the zero components, and $A(2^{k}y, 2^{k}x) = A(y, x)$ bit for bit
    /// inside the fast path.
    #[test]
    fn atan2_is_odd_conjugate_and_homogeneous(
        a in binade64(-32..32),
        b in binade64(-32..32),
        re in binade64(-32..32),
        im in binade64(-32..32),
        word in any::<u64>(),
        kind in 0..6_u8,
        shift in -100_i64..100,
    ) {
        let (c, d) = companion(a, b, re, im, word, kind);
        let value = atan2(c, d, a, b);
        let negated = atan2(-c, -d, a, b);
        let conjugate = atan2(c, -d, a, -b);
        if value.re != 0.0 && value.im != 0.0 && value.re.abs() < PI {
            prop_assert_eq!(bits(negated), bits(Complex { re: -value.re, im: -value.im }));
            prop_assert_eq!(bits(conjugate), bits(Complex { re: value.re, im: -value.im }));
        }
        let scale = f64::from_bits((1023 + shift).cast_unsigned() << 52);
        let scaled = atan2(c * scale, d * scale, a * scale, b * scale);
        prop_assert!(same64(scaled.re, value.re) && same64(scaled.im, value.im),
            "{value:?} against {scaled:?} at 2^{shift}");
    }

    /// The cold path (operands scaled by $2^{\pm 600}$, formed exactly) is within
    /// $1.02$ ulp of the fast path, also where $ac + bd$, $ad - bc$, or $ab + cd$
    /// cancels.
    #[test]
    fn exact_path_agrees_with_the_fast_path(
        a in binade64(-32..32),
        b in binade64(-32..32),
        re in binade64(-32..32),
        im in binade64(-32..32),
        word in any::<u64>(),
        kind in 0..6_u8,
        up in any::<bool>(),
    ) {
        let (c, d) = companion(a, b, re, im, word, kind);
        let value = atan2(c, d, a, b);
        let scale = f64::from_bits(if up { 0x6570_0000_0000_0000 } else { 0x1a70_0000_0000_0000 });
        let scaled = atan2(c * scale, d * scale, a * scale, b * scale);
        for (left, right) in [(value.re, scaled.re), (value.im, scaled.im)] {
            prop_assert!(same64(left, right) || (left - right).abs() <= 1.02 * ulp(left),
                "{value:?} against {scaled:?}");
        }
    }

    /// On the real axis the real `atan2`, bit for bit, with the IEEE difference
    /// of the zeros $ad$ and $bc$.
    #[test]
    fn real_axis_is_the_real_atan2(
        a in binade64(-1023..1024),
        c in binade64(-1023..1024),
        signs in 0..4_u8,
    ) {
        let (b, d) = (
            if signs & 1 == 0 { 0.0 } else { -0.0 },
            if signs & 2 == 0 { 0.0 } else { -0.0 },
        );
        let value = atan2(c, d, a, b);
        prop_assert!(same64(value.re, Arctangent::atan2(c, a)));
        let zero = 0.0_f64.copysign(a).mul_add(d, -(0.0_f64.copysign(c) * b));
        prop_assert_eq!(value.im.to_bits(), zero.to_bits());
    }

    /// The sheet: the real part is $\operatorname{Arg} u - \operatorname{Arg}(uv)/2$
    /// modulo $2\pi$, and the imaginary part is $(\ln|v|^2 - \ln|u|^2)/4$, both
    /// from rounded binary64 components.
    #[test]
    fn parts_follow_the_direct_formulas(
        a in binade64(-8..8),
        b in binade64(-8..8),
        c in binade64(-8..8),
        d in binade64(-8..8),
    ) {
        let value = atan2(c, d, a, b);
        let (along_u, across_u, along_v, across_v) = (a - d, b + c, a + d, b - c);
        let product = (
            along_u.mul_add(along_v, -(across_u * across_v)),
            along_u.mul_add(across_v, across_u * along_v),
        );
        let direct = Arctangent::atan2(product.1, product.0).mul_add(-0.5, Arctangent::atan2(across_u, along_u));
        let gap = (value.re - direct).rem_euclid(TAU);
        prop_assert!(gap.min(TAU - gap) <= 1e-9, "{value:?} against {direct}");
        let first = along_u.mul_add(along_u, across_u * across_u);
        let second = along_v.mul_add(along_v, across_v * across_v);
        let logarithm = 0.25 * (second.ln() - first.ln());
        prop_assert!((value.im - logarithm).abs() <= 1e-12 * (1.0 + first.ln().abs() + second.ln().abs()),
            "{value:?} against {logarithm}");
    }

    /// Within $0.5 + 2^{-18}$ binary32 ULP of the binary64 kernel.
    #[test]
    fn binary32_atan2_follows_binary64(
        a in any32(), b in any32(), c in any32(), d in any32(),
    ) {
        let narrow = ComplexBearing::atan2(Complex { re: c, im: d }, Complex { re: a, im: b });
        let wide = atan2(f64::from(c), f64::from(d), f64::from(a), f64::from(b));
        let excess = f64::from_bits(0x3ed0_0000_0000_0000);
        prop_assert!(within32(narrow.re, wide.re, excess), "{narrow:?} against {wide:?}");
        prop_assert!(within32(narrow.im, wide.im, excess), "{narrow:?} against {wide:?}");
    }
}

#[test]
fn special_values_follow_the_documented_conventions() {
    let (infinity, nan) = (f64::INFINITY, f64::NAN);
    let same = |value: Complex<f64>, re: f64, im: f64| same64(value.re, re) && same64(value.im, im);
    // The real axis: Annex F signed zeros and infinities, and the IEEE
    // difference of the zeros ad and bc.
    assert!(same(atan2(0.0, 0.0, -1.0, 0.0), PI, -0.0));
    assert!(same(atan2(-0.0, 0.0, -1.0, 0.0), -PI, 0.0));
    assert!(same(atan2(0.0, -0.0, 1.0, 0.0), 0.0, -0.0));
    assert!(same(atan2(-0.0, 0.0, -0.0, -0.0), -PI, -0.0));
    assert!(same(atan2(infinity, 0.0, 1.0, 0.0), FRAC_PI_2, 0.0));
    assert!(same(atan2(1.0, 0.0, nan, 0.0), nan, 0.0));
    // Infinite and NaN components off the real axis.
    assert!(same(atan2(infinity, 1.0, 1.0, 0.0), nan, nan));
    assert!(same(atan2(1.0, 1.0, nan, 1.0), nan, nan));
    // Branch points x + iy = 0 and x - iy = 0.
    assert!(same(atan2(-2.0, 1.0, 1.0, 2.0), nan, infinity));
    assert!(same(atan2(2.0, -1.0, 1.0, 2.0), nan, -infinity));
    assert!(same(atan2(0.0, 1.0, 1.0, 0.0), nan, infinity));
    // D = 0 off the axis: +0, or the IEEE difference of zero products.
    let parallel = atan2(2.0, 2.0, 1.0, 1.0);
    assert!((parallel.re - Arctangent::atan(2.0)).abs() <= ulp(parallel.re));
    assert_eq!(parallel.im.to_bits(), 0.0_f64.to_bits());
    assert!(same(atan2(0.0, 1.0, -0.0, 1.0), FRAC_PI_4, -0.0));
    // I = 0: alpha = 0, +0 on the even sheet and pi on the odd one, or pi/2.
    assert!(same(atan2(0.0, 0.0, 1.0, 1.0), 0.0, 0.0));
    assert!(same(atan2(0.0, 0.0, -1.0, 1.0), PI, -0.0));
    let steep = atan2(0.0, 2.0, 1.0, 0.0);
    assert!(same64(steep.re, FRAC_PI_2));
    assert!(
        3.0_f64.ln().mul_add(-0.5, steep.im).abs() <= ulp(steep.im),
        "{steep:?}"
    );
}

/// $A(y, 1) = \arctan y$ off the cuts, and $A(y, x)$ at $x > 0$ real is
/// $\arctan(y/x)$; points next to the branch points and the exact path.
#[test]
fn hard_cases_agree_with_the_inverse_tangent() {
    for (re, im) in [
        (0.5, 0.25),
        (-3.0, 0.5),
        (1e-5, 0.999_999),
        (0.25, -7.0),
        (1e-300, 1e-300),
    ] {
        let value = atan2(re, im, 1.0, 0.0);
        let atan = ComplexArctangent::atan(Complex { re, im });
        assert!(
            (value.re - atan.re).abs() <= 2.0 * ulp(atan.re),
            "{value:?} against {atan:?}"
        );
        assert!(
            (value.im - atan.im).abs() <= 2.0 * ulp(atan.im),
            "{value:?} against {atan:?}"
        );
        let scaled = atan2(re * 4.0, im * 4.0, 4.0, 0.0);
        assert!(same64(scaled.re, value.re) && same64(scaled.im, value.im));
    }
    // Next to y = ix: u = -2^-52, v = (2 + 2^-52) + i, and
    // Im A = ln(|v|^2/|u|^2)/4.
    let epsilon = f64::from_bits(0x3cb0_0000_0000_0000);
    let x = Complex { re: 1.0, im: 0.5 };
    let y = Complex {
        re: -0.5,
        im: 1.0 + epsilon,
    };
    let value = ComplexBearing::atan2(y, x);
    let expected = 0.25 * ((2.0 + epsilon).mul_add(2.0 + epsilon, 1.0) / (epsilon * epsilon)).ln();
    assert!(
        (value.im - expected).abs() <= 2.0 * ulp(expected),
        "{value:?} against {expected}"
    );
}
