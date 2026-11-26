//! Complex `digamma`, `trigamma`, and `tetragamma`: conjugation, the
//! recurrence, the real axis against the real kernels, binary32 against
//! binary64, special values, and values against Arb.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    ComplexPolygammaFunction, ComplexProduct, ComplexQuotient, PolygammaFunction,
    support::{CASES, accurate_sum, binade64, mixed_within, same64, ulp, within32},
};

/// Orders, operands, and the double words of the components of Arb's values.
const ARB: [(u8, (f64, f64), [u64; 4]); 11] = [
    (
        0,
        (0.5, 1.0),
        [
            0xbfaa_8080_cc6a_7ac0,
            0x3c41_81c3_7f3f_5804,
            0x3ff9_09ff_1183_45a9,
            0xbc38_59ff_3fe1_f608,
        ],
    ),
    (
        0,
        (-2.5, 0.25),
        [
            0x3ff1_b455_a6fd_365e,
            0xbc9d_785b_442e_8ee4,
            0x3fff_a532_5238_3bea,
            0xbc92_35b1_85e4_b9d2,
        ],
    ),
    (
        0,
        (30.0, -4.0),
        [
            0x400b_25fa_d75c_54c5,
            0x3ca0_7a47_1fb7_a0cf,
            0xbfc1_3fc6_7e5c_5fbe,
            0x3c3b_9a2b_911c_1b2f,
        ],
    ),
    (
        1,
        (0.5, 1.0),
        [
            0x3fa2_cd8f_7b18_04b1,
            0xbc26_ae6b_998a_9d6a,
            0xbff1_df83_628c_3c67,
            0xbc8d_7495_e860_ac8c,
        ],
    ),
    (
        1,
        (-2.5, 0.25),
        [
            0x4015_2ff8_eaab_7547,
            0xbc81_114b_7afe_c1f1,
            0xbf9b_8522_ae3e_a5c9,
            0xbc3b_404e_419b_866d,
        ],
    ),
    (
        1,
        (30.0, -4.0),
        [
            0x3fa1_0a86_1d55_41e5,
            0xbc02_c71e_970f_ac00,
            0x3f72_7b57_07d4_370f,
            0xbbcc_96ba_a876_f22c,
        ],
    ),
    (
        2,
        (0.5, 1.0),
        [
            0x3ff5_a053_4200_438c,
            0x3c80_33ad_2ff6_077d,
            0x3fcd_6cef_91be_2bfc,
            0x3c6e_1916_300a_1ebe,
        ],
    ),
    (
        2,
        (-2.5, 0.25),
        [
            0xbfbb_2977_d0ee_dd2e,
            0x3c59_72d2_93d5_cdc0,
            0x4037_2911_6daf_418a,
            0xbcde_ad04_2356_684b,
        ],
    ),
    (
        2,
        (30.0, -4.0),
        [
            0xbf51_d09d_51fb_251c,
            0x3bf4_1817_c8a3_d133,
            0xbf33_ae4a_e815_e0f4,
            0xbbba_4f68_a767_f374,
        ],
    ),
    (
        2,
        (7.020_175_973_646_639, 5.993_408_153_329_113),
        [
            0xbf52_35f2_7876_44b8,
            0x3bdd_eac9_4232_9ec7,
            0x3f8a_011b_fefd_c796,
            0x3c13_be54_d275_93e1,
        ],
    ),
    (
        2,
        (1.277_671_867_746_465_6, 0.906_712_032_194_488_9),
        [
            0xbf7a_92ae_81ca_aafe,
            0xbc1f_e435_67aa_3e60,
            0x3fe6_0b83_6412_55d2,
            0xbc6f_e13d_1398_1ea8,
        ],
    ),
];

/// $\psi^{(m)}(z)$ of binary64 components for $m = 0, 1, 2$.
fn polygamma(m: u8, re: f64, im: f64) -> Complex<f64> {
    let z = Complex { re, im };
    match m {
        0 => ComplexPolygammaFunction::digamma(z),
        1 => ComplexPolygammaFunction::trigamma(z),
        _ => ComplexPolygammaFunction::tetragamma(z),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// $\psi^{(m)}(\bar z) = \overline{\psi^{(m)}(z)}$, bit for bit.
    #[test]
    fn polygamma_is_conjugate_symmetric(re in binade64(-1074..1024), im in binade64(-1074..1024)) {
        for m in 0..3 {
            let (value, mirror) = (polygamma(m, re, im), polygamma(m, re, -im));
            prop_assert!(same64(mirror.re, value.re) && same64(mirror.im, -value.im), "psi^({m}): {value:?} against {mirror:?}");
        }
    }

    /// $\psi^{(m)}(z + 1) = \psi^{(m)}(z) + (-1)^{m}m!/z^{m + 1}$ within $2^{-46}$
    /// of the magnitudes of the terms.
    #[test]
    fn recurrence(re in binade64(-6..6), im in binade64(-6..6)) {
        let reciprocal = ComplexQuotient::reciprocal(Complex { re, im });
        let square = ComplexProduct::product(reciprocal, reciprocal);
        let cube = ComplexProduct::product(square, reciprocal);
        let terms = [(reciprocal.re, reciprocal.im), (-square.re, -square.im), (2.0 * cube.re, 2.0 * cube.im)];
        for (m, (term_re, term_im)) in (0..3).zip(terms) {
            let (value, next) = (polygamma(m, re, im), polygamma(m, re + 1.0, im));
            let size = value.re.abs() + value.im.abs() + next.re.abs() + next.im.abs() + term_re.abs() + term_im.abs();
            let tolerance = f64::from_bits(0x3d10_0000_0000_0000) * size;
            prop_assert!(accurate_sum([next.re, -value.re, -term_re]).abs() <= tolerance, "psi^({m})({re}, {im})");
            prop_assert!(accurate_sum([next.im, -value.im, -term_im]).abs() <= tolerance, "psi^({m})({re}, {im})");
        }
    }

    /// On the real axis the real kernels with an imaginary zero of the sign
    /// of $y$.
    #[test]
    fn real_axis_matches_the_real_kernels(x in binade64(-1074..1024), negative in any::<bool>()) {
        let zero = if negative { -0.0 } else { 0.0 };
        let reals = [PolygammaFunction::digamma(x), PolygammaFunction::trigamma(x), PolygammaFunction::tetragamma(x)];
        for (m, real) in (0..3).zip(reals) {
            let value = polygamma(m, x, zero);
            prop_assert!(same64(value.re, real), "psi^({m})({x})");
            prop_assert!(real.is_nan() || same64(value.im, zero), "psi^({m})({x})");
        }
    }

    /// Binary32 within $0.5 + 2^{-20}$ binary32 ULP of the binary64 kernels,
    /// plus $2^{-24}$ of the magnitude of the result.
    #[test]
    fn binary32_agrees_with_binary64(re in binade64(-30..8), im in binade64(-30..8)) {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "Operands rounded to binary32"
        )]
        let narrow = Complex { re: re as f32, im: im as f32 };
        let values = [
            ComplexPolygammaFunction::digamma(narrow),
            ComplexPolygammaFunction::trigamma(narrow),
            ComplexPolygammaFunction::tetragamma(narrow),
        ];
        for (m, value) in (0..3).zip(values) {
            let reference = polygamma(m, f64::from(narrow.re), f64::from(narrow.im));
            let size = reference.re.abs() + reference.im.abs();
            for (part, exact) in [(value.re, reference.re), (value.im, reference.im)] {
                let slack = (f64::from(part) - exact).abs() <= size * f64::from_bits(0x3e70_0000_0000_0000);
                prop_assert!(within32(part, exact, 1.0 / 1_048_576.0) || slack, "psi^({m})({narrow:?})");
            }
        }
    }
}

/// Special values: NaN, poles off and on the axis, and infinite components.
#[test]
fn special_values() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let value1 = polygamma(0, nan, 1.0);
    assert!(value1.re.is_nan() && value1.im.is_nan());
    let value2 = polygamma(1, -3.0, 0.0);
    assert!(same64(value2.re, inf) && same64(value2.im, 0.0));
    let value3 = polygamma(0, -3.0, 0.0);
    assert!(value3.re.is_nan() && value3.im.is_nan());
    let value4 = polygamma(1, inf, 1.0);
    assert!(same64(value4.re, 0.0) && same64(value4.im, -0.0));
    let value5 = polygamma(2, inf, 1.0);
    assert!(same64(value5.re, -0.0) && same64(value5.im, 0.0));
    let value6 = polygamma(0, f64::NEG_INFINITY, 1.0);
    assert!(value6.re.is_nan() && value6.im.is_nan());
    let value7 = polygamma(0, 1.0, inf);
    assert!(same64(value7.re, inf) && (value7.im - core::f64::consts::FRAC_PI_2).abs() <= ulp(1.0));
    let order = ComplexPolygammaFunction::polygamma(
        Complex { re: 0.5, im: 1.0 },
        Complex { re: 1.4, im: 7.0 },
    );
    let trigamma = polygamma(1, 0.5, 1.0);
    assert!(same64(order.re, trigamma.re) && same64(order.im, trigamma.im));
}

/// Values against the double words of Arb, within half an ULP plus $2^{-4}$
/// ULP of the modulus of the result.
#[test]
fn values_against_arb() {
    for (m, (re, im), [a, b, c, d]) in ARB {
        let value = polygamma(m, re, im);
        let size = value.re.hypot(value.im);
        for (part, high, low) in [(value.re, a, b), (value.im, c, d)] {
            assert!(
                mixed_within(part, (f64::from_bits(high), f64::from_bits(low)), size),
                "psi^({m})({re}, {im}) = {value:?}"
            );
        }
    }
    // On Re z = 1/2 these coordinates have independent reflection formulas.
    let tri = polygamma(1, 0.5, 20.0);
    let tetra = polygamma(2, 0.5, 20.0);
    let tri_re = 5.251_405_895_353_712e-54;
    let tetra_im = 3.299_555_636_372_271e-53;
    assert!((tri.re - tri_re).abs() <= ulp(tri_re), "{tri:?}");
    assert!((tetra.im - tetra_im).abs() <= ulp(tetra_im), "{tetra:?}");
    assert!(same64(polygamma(1, 0.5, 118.0).re, f64::from_bits(406)));
    assert!(same64(polygamma(2, 0.5, -120.0).im, -0.0));
    assert!(same64(
        polygamma(2, 0.5, f64::from_bits(1)).im,
        f64::from_bits(97)
    ));
    let lower = polygamma(1, 0.5, 8.0);
    let expected = 2.919_497_311_011_99e-21;
    assert!((lower.re - expected).abs() <= ulp(expected), "{lower:?}");
}

/// Subnormal components of $-1/z^2$ near the diagonal, pole diagonal offsets,
/// and subnormal reflection terms below `VANISHING` round on the final grid.
#[test]
fn tetragamma_subnormal_cancellation() {
    let scale = f64::from_bits(0x6120_0000_0000_0000);
    let value = polygamma(2, 45.0 * scale, 46.0 * scale);
    assert!(same64(value.re, 0.0), "{value:?}");
    assert!(same64(value.im, f64::from_bits(1)), "{value:?}");
    let offset = f64::from_bits(0x3cb0_0000_0000_0000);
    let diag = polygamma(1, -2.0 + offset, offset);
    assert!(diag.re.is_finite() && diag.im < -1.0e30, "{diag:?}");
    let refl = polygamma(1, -1.0e305, 108.0);
    assert!(refl.re < -1.0e-294 && same64(refl.im, -0.0), "{refl:?}");
}
