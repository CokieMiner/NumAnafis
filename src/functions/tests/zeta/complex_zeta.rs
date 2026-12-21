//! Complex Riemann zeta function: special values, conjugation symmetry,
//! real-axis agreement, first nontrivial Riemann zeros, pole neighborhood
//! near $z = 1$, Riemann-Siegel high-$|t|$, far-RHP/far-LHP extreme inputs,
//! and binary32 against binary64.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    ComplexZetaFunction, ZetaFunction,
    support::{CASES, any32, any64, same32, same64, ulp32, within},
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Conjugation symmetry $\zeta(\bar z) = \overline{\zeta(z)}$ and exact
    /// real-axis agreement with real `zeta` hold bit for bit in both formats.
    #[test]
    fn conjugation_and_real_axis_match(
        re in -40.0_f64..60.0,
        im in -100.0_f64..100.0,
        axis in any64(),
        axis32 in any32(),
    ) {
        let upper = Complex { re, im }.zeta();
        let lower = Complex { re, im: -im }.zeta();
        prop_assert!(same64(upper.re, lower.re) && same64(upper.im, -lower.im));

        let real_val = axis.zeta();
        let on_pos = Complex { re: axis, im: 0.0 }.zeta();
        let on_neg = Complex { re: axis, im: -0.0 }.zeta();
        if real_val.is_nan() {
            prop_assert!(on_pos.re.is_nan() && on_pos.im.is_nan());
            prop_assert!(on_neg.re.is_nan() && on_neg.im.is_nan());
        } else {
            prop_assert!(same64(on_pos.re, real_val) && same64(on_pos.im, 0.0));
            prop_assert!(same64(on_neg.re, real_val) && same64(on_neg.im, -0.0));
        }

        let real32 = axis32.zeta();
        let pos32 = Complex { re: axis32, im: 0.0_f32 }.zeta();
        let neg32 = Complex { re: axis32, im: -0.0_f32 }.zeta();
        if real32.is_nan() {
            prop_assert!(pos32.re.is_nan() && pos32.im.is_nan());
            prop_assert!(neg32.re.is_nan() && neg32.im.is_nan());
        } else {
            prop_assert!(same32(pos32.re, real32) && same32(pos32.im, 0.0));
            prop_assert!(same32(neg32.re, real32) && same32(neg32.im, -0.0));
        }
    }

    /// Binary32 complex `zeta` stays within its proved mixed bound of binary64
    /// across the right half-plane.
    #[test]
    fn binary32_matches_binary64(re in 2.0_f32..24.0, im in -64.0_f32..64.0) {
        let narrow = Complex { re, im }.zeta();
        let wide = Complex { re: f64::from(re), im: f64::from(im) }.zeta();
        let scale = wide.re.hypot(wide.im) + 2.0;
        let allowance = ulp32(scale) / 256.0;
        for (actual, reference) in [(narrow.re, wide.re), (narrow.im, wide.im)] {
            prop_assert!(
                (f64::from(actual) - reference).abs()
                    <= 0.6_f64.mul_add(ulp32(reference), allowance),
                "zeta({re} + {im}i): {narrow:?} vs {wide:?}"
            );
        }
    }
}

/// Selected complex values $\zeta(x + iy)$ certified in Arb.
const KNOWN: [(f64, f64, f64, f64); 6] = [
    // zeta(0.5 + 14.134725141734695i) ~ 0 (first nontrivial zero!)
    (0.5, 14.134_725_141_734_695, 0.0, 0.0),
    // zeta(2 + 3i)
    (2.0, 3.0, 0.798_021_985_146_275_8, -0.113_744_308_052_938_5),
    // zeta(-1.5 + 2.5i)
    (-1.5, 2.5, 0.166_021_106_020_301_2, 0.033_314_385_898_210_91),
    // zeta(0.5 + 1000i) (Riemann-Siegel regime)
    (
        0.5,
        1000.0,
        0.356_334_367_194_396_04,
        0.931_997_831_232_993_6,
    ),
    // zeta(10 + 100000i) (convergent RHP high |t|)
    (
        10.0,
        100_000.0,
        1.000_198_590_762_593_2,
        0.000_964_076_385_394_247_2,
    ),
    // zeta(1 + 1e-10 i): Re ~ gamma, Im ~ -1e10
    (1.0, 1.0e-10, f64::from_bits(0x3fe2_788c_fc6f_b619), -1.0e10),
];

#[test]
fn special_values_and_conjugation() {
    let nan = Complex {
        re: f64::NAN,
        im: 1.0,
    }
    .zeta();
    assert!(nan.re.is_nan() && nan.im.is_nan());

    let pole = Complex {
        re: 1.0_f64,
        im: 0.0,
    }
    .zeta();
    assert!(pole.re.is_nan() && pole.im.is_nan());

    let inf_pos = Complex {
        re: f64::INFINITY,
        im: 3.0,
    }
    .zeta();
    assert!(same64(inf_pos.re, 1.0) && same64(inf_pos.im, 0.0));

    let inf_neg = Complex {
        re: f64::NEG_INFINITY,
        im: 3.0,
    }
    .zeta();
    assert!(inf_neg.re.is_nan() && inf_neg.im.is_nan());

    let inf_im = Complex {
        re: 2.0,
        im: f64::INFINITY,
    }
    .zeta();
    assert!(inf_im.re.is_nan() && inf_im.im.is_nan());

    // Uncomputable critical strip above 2^28 returns (NaN, NaN).
    let strip_huge = Complex {
        re: 0.5_f64,
        im: 1.0e12,
    }
    .zeta();
    assert!(strip_huge.re.is_nan() && strip_huge.im.is_nan());

    // Far-RHP above x = 55 works even at astronomical y = 1e200!
    let far_rhp = Complex {
        re: 60.0,
        im: 1.0e200,
    }
    .zeta();
    assert!(same64(far_rhp.re, 1.0) && far_rhp.im.is_finite());

    // Real axis agreement and conjugation symmetry.
    for &x in &[-13.5, -2.0, -0.5, 0.0, 0.5, 2.0, 54.0] {
        let on_pos = Complex { re: x, im: 0.0 }.zeta();
        let on_neg = Complex { re: x, im: -0.0 }.zeta();
        assert!(same64(on_pos.re, x.zeta()) && same64(on_pos.im, 0.0));
        assert!(same64(on_neg.re, x.zeta()) && same64(on_neg.im, -0.0));
    }
    for &(x, y) in &[(-10.25, 3.5), (0.25, 14.0), (2.5, 500.0), (20.0, 100.0)] {
        let upper = Complex { re: x, im: y }.zeta();
        let lower = Complex { re: x, im: -y }.zeta();
        assert!(same64(upper.re, lower.re) && same64(upper.im, -lower.im));
    }

    // Pole subnormal imaginary height: Re ~ gamma, Im = -inf.
    let subnormal_pole = Complex {
        re: 1.0_f64,
        im: f64::from_bits(1),
    }
    .zeta();
    assert!(within(
        subnormal_pole.re,
        f64::from_bits(0x3fe2_788c_fc6f_b619),
        2.0
    ));
    assert!(subnormal_pole.im.is_infinite() && subnormal_pole.im.is_sign_negative());

    // Exact even negative integer near tiny y keeps exact Re sign on overflow.
    let tiny_even = Complex {
        re: -1.002_964_6e26_f64,
        im: 2.971_707_9e-37,
    }
    .zeta();
    assert!(tiny_even.re.is_infinite() && tiny_even.re.is_sign_positive());
    assert!(tiny_even.im.is_infinite() && tiny_even.im.is_sign_positive());

    // Binary32 real-axis bit-for-bit agreement (including rounding-edge inputs) and conjugation.
    for x32 in [2.0_f32, f32::from_bits(0x4000_02d2), -2.0_f32, 0.0_f32] {
        let on_pos = Complex {
            re: x32,
            im: 0.0_f32,
        }
        .zeta();
        let on_neg = Complex {
            re: x32,
            im: -0.0_f32,
        }
        .zeta();
        assert!(same32(on_pos.re, x32.zeta()) && same32(on_pos.im, 0.0));
        assert!(same32(on_neg.re, x32.zeta()) && same32(on_neg.im, -0.0));
    }
    let pole32 = Complex {
        re: 1.0_f32,
        im: 0.0_f32,
    }
    .zeta();
    assert!(pole32.re.is_nan() && pole32.im.is_nan());
}

#[test]
fn known_complex_values() {
    // First Riemann zero: |zeta(0.5 + i*gamma_1)| < 1e-13.
    let zero = Complex {
        re: KNOWN[0].0,
        im: KNOWN[0].1,
    }
    .zeta();
    assert!(
        zero.re.abs() < 1.0e-13 && zero.im.abs() < 1.0e-13,
        "{zero:?}"
    );

    for &(x, y, exp_re, exp_im) in &KNOWN[1..] {
        let actual = Complex { re: x, im: y }.zeta();
        assert!(
            within(actual.re, exp_re, 4.0) && within(actual.im, exp_im, 4.0),
            "zeta({x}+{y}i): actual=({}, {}), expected=({exp_re}, {exp_im})",
            actual.re,
            actual.im
        );
    }

    // Reflection with nonzero low word in 1 - x (y = 246.35): must preserve full double-word 1 - x.
    let refl = Complex {
        re: -1.092_670_466_673_416_6_f64,
        im: 246.354_627_582_170_45_f64,
    }
    .zeta();
    let exp_re = -412.861_001_190_192_3_f64;
    let exp_im = -86.413_684_236_097_76_f64;
    assert!(
        (refl.re - exp_re).abs() < 2.0e-14 && (refl.im - exp_im).abs() < 1.5e-14,
        "refl={refl:?}, exact=({exp_re}, {exp_im})"
    );
}
