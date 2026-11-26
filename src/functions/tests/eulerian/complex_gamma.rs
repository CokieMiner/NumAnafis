//! Complex `gamma` and `lgamma`: conjugation, the recurrence, the real axis
//! against the real kernels, binary32 against binary64, special values, and
//! values against Arb.
//!
//! The recurrence references are within a few ulps of the magnitude of the
//! terms; `tools/ulp` measures the mixed bounds against Arb.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    ComplexGammaFunction, ComplexLogarithm, ComplexProduct, GammaFunction,
    support::{CASES, binade64, mixed_within, same64, ulp, within32},
};

/// $\Gamma(z)$ and $\ln\Gamma(z)$ of binary64 components.
fn gamma(re: f64, im: f64) -> Complex<f64> {
    ComplexGammaFunction::gamma(Complex { re, im })
}

fn lgamma(re: f64, im: f64) -> Complex<f64> {
    ComplexGammaFunction::lgamma(Complex { re, im })
}

/// An operand, the expected $\Gamma$, and the expected $\ln\Gamma$.
type Special = ((f64, f64), (f64, f64), (f64, f64));

/// Operands and the double words of the components of Arb's $\ln\Gamma$.
const LGAMMA: [((f64, f64), [u64; 4]); 4] = [
    (
        (0.5, 1.0),
        [
            0xbfe4_e3a9_347f_c300,
            0x3c7a_bfff_d808_7aca,
            0xbfee_8f6c_5bef_51a7,
            0xbc7a_9872_f268_fbe7,
        ],
    ),
    (
        (-2.5, 0.25),
        [
            0xbfd4_ee5e_4113_5240,
            0x3c77_c3cf_3a77_dd96,
            0xc022_4c23_6613_6d04,
            0xbcc4_95b6_9c41_7e7c,
        ],
    ),
    (
        (10.0, -30.0),
        [
            0xc02b_7ac2_4d5b_bbf8,
            0xbcc4_2b71_b4d7_ebbb,
            0xc055_5eb4_73f2_f075,
            0x3cb0_95f4_baea_5fbb,
        ],
    ),
    (
        (-100.75, 3.0),
        [
            0xc077_6be0_436d_ef6f,
            0x3cf8_450c_ee09_f8dd,
            0xc073_03ba_7a8c_4fe2,
            0x3d18_335a_35f7_0c16,
        ],
    ),
];

/// Operands and the double words of the components of Arb's $\Gamma$.
const GAMMA: [((f64, f64), [u64; 4]); 5] = [
    (
        (0.5, 1.0),
        [
            0x3fd3_3e94_a2cd_efae,
            0xbc6a_4ff8_9390_08f5,
            0xbfdb_32ac_7a01_01d9,
            0xbc57_ef16_e649_5491,
        ],
    ),
    (
        (-2.5, 0.25),
        [
            0xbfe6_3329_53f3_0266,
            0xbc42_0810_43a1_f85c,
            0xbfc9_2843_28f6_10fe,
            0x3c5e_0b76_bb76_0761,
        ],
    ),
    (
        (5.0, 7.0),
        [
            0x3fd5_e663_ac05_452e,
            0xbc70_8271_d32c_e777,
            0xbfb4_bf79_75ac_c47f,
            0xbc18_2ea6_d8df_0412,
        ],
    ),
    (
        (-20.5, 1.5),
        [
            0x3b8d_2a19_a648_eaf1,
            0xb814_c944_9340_ddb7,
            0x3bb9_1b7e_b771_6e14,
            0x385f_10fd_ef8a_a522,
        ],
    ),
    (
        (170.0, f64::from_bits(0x3b90_0000_0000_0000)),
        [
            0x7f2f_2054_eb4d_96ec,
            0x7bc5_e1f8_5633_6480,
            0x7af3_f889_2990_3659,
            0xf777_92cc_51e1_715b,
        ],
    ),
];

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// $\Gamma(\bar z) = \overline{\Gamma(z)}$ and the same for $\ln\Gamma$, bit
    /// for bit.
    #[test]
    fn gamma_is_conjugate_symmetric(re in binade64(-1074..1024), im in binade64(-1074..1024)) {
        for (value, mirror) in [(gamma(re, im), gamma(re, -im)), (lgamma(re, im), lgamma(re, -im))] {
            prop_assert!(same64(mirror.re, value.re) && same64(mirror.im, -value.im), "{value:?} against {mirror:?}");
        }
    }

    /// $\ln\Gamma(z + 1) = \ln\Gamma(z) + \ln z$ for $x > 0$ and
    /// $\Gamma(z + 1) = z\Gamma(z)$, within $2^{-46}$ of the magnitudes of the
    /// terms.
    #[test]
    fn recurrence(grid in 1..(32_u32 << 16), im in binade64(-8..6)) {
        let re = f64::from(grid) * f64::from_bits(0x3ef0_0000_0000_0000);
        let next = lgamma(re + 1.0, im);
        let value = lgamma(re, im);
        let logarithm = ComplexLogarithm::ln(Complex { re, im });
        let scale = f64::from_bits(0x3d10_0000_0000_0000);
        let size = next.re.abs() + next.im.abs() + value.re.abs() + value.im.abs() + 1.0;
        prop_assert!((next.re - value.re - logarithm.re).abs() <= scale * size, "ln Gamma({re}, {im})");
        prop_assert!((next.im - value.im - logarithm.im).abs() <= scale * size, "ln Gamma({re}, {im})");
        let shifted = gamma(re + 1.0, im);
        let product = ComplexProduct::product(Complex { re, im }, gamma(re, im));
        let magnitude = shifted.re.hypot(shifted.im);
        prop_assert!((shifted.re - product.re).abs() <= scale * magnitude, "Gamma({re}, {im})");
        prop_assert!((shifted.im - product.im).abs() <= scale * magnitude, "Gamma({re}, {im})");
    }

    /// On the real axis the real kernels: $\ln|\Gamma(x)| \pm i\pi\lfloor x\rfloor$
    /// and $\Gamma(x) \pm i0$, the signs of $\pm 0$.
    #[test]
    fn real_axis_matches_the_real_kernels(x in binade64(-1074..1024), negative in any::<bool>()) {
        let zero = if negative { -0.0 } else { 0.0 };
        let value = gamma(x, zero);
        let real = GammaFunction::gamma(x);
        prop_assert!(same64(value.re, real), "Gamma({x})");
        prop_assert!(real.is_nan() || same64(value.im, zero), "Gamma({x})");
        let logarithm = lgamma(x, zero);
        prop_assert!(same64(logarithm.re, GammaFunction::lgamma(x)), "ln Gamma({x})");
    }

    /// Binary32 within $0.5 + 2^{-20}$ binary32 ULP of the binary64 kernels,
    /// plus $2^{-20}$ ULP of the magnitude of the result.
    #[test]
    fn binary32_agrees_with_binary64(re in binade64(-30..8), im in binade64(-30..8)) {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "Operands rounded to binary32"
        )]
        let narrow = Complex { re: re as f32, im: im as f32 };
        let wide = (f64::from(narrow.re), f64::from(narrow.im));
        for (value, reference) in [
            (ComplexGammaFunction::gamma(narrow), gamma(wide.0, wide.1)),
            (ComplexGammaFunction::lgamma(narrow), lgamma(wide.0, wide.1)),
        ] {
            let size = reference.re.abs() + reference.im.abs();
            for (part, exact) in [(value.re, reference.re), (value.im, reference.im)] {
                let slack = (f64::from(part) - exact).abs() <= size * f64::from_bits(0x3e70_0000_0000_0000);
                prop_assert!(within32(part, exact, 1.0 / 1_048_576.0) || slack, "{narrow:?}: {value:?} against {reference:?}");
            }
        }
    }
}

/// Special values: NaN, the axes, the poles, and infinite components.
#[test]
fn special_values() {
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let tiny = -1.872_031_984_859_899_6e-305;
    let log_magnitude = GammaFunction::lgamma(tiny);
    let cases: [Special; 10] = [
        ((nan, 1.0), (nan, nan), (nan, nan)),
        ((1.0, 0.0), (1.0, 0.0), (0.0, 0.0)),
        (
            (-0.5, -0.0),
            (GammaFunction::gamma(-0.5), -0.0),
            (GammaFunction::lgamma(-0.5), core::f64::consts::PI),
        ),
        (
            (tiny, 0.0),
            (1.0 / tiny, 0.0),
            (log_magnitude, -core::f64::consts::PI),
        ),
        (
            (tiny, -0.0),
            (1.0 / tiny, -0.0),
            (log_magnitude, core::f64::consts::PI),
        ),
        ((-2.0, 0.0), (nan, nan), (inf, -2.0 * core::f64::consts::PI)),
        ((inf, 1.0), (nan, nan), (inf, inf)),
        ((1.0, inf), (0.0, 0.0), (-inf, inf)),
        ((f64::NEG_INFINITY, 1.0), (0.0, 0.0), (-inf, -inf)),
        ((2.0, -inf), (0.0, -0.0), (-inf, -inf)),
    ];
    for ((re, im), expected_gamma, expected_log) in cases {
        let value = gamma(re, im);
        assert!(
            same64(value.re, expected_gamma.0) && same64(value.im, expected_gamma.1),
            "Gamma({re}, {im}) = {value:?}"
        );
        let logarithm = lgamma(re, im);
        assert!(
            same64(logarithm.re, expected_log.0),
            "ln Gamma({re}, {im}) = {logarithm:?}"
        );
        assert!(
            same64(logarithm.im, expected_log.1)
                || (logarithm.im - expected_log.1).abs() <= ulp(expected_log.1),
            "ln Gamma({re}, {im}) = {logarithm:?}"
        );
    }
}

/// When the real part has overflowed, the imaginary part still rounds on its
/// own, including on either side of the overflow midpoint (Arb intervals).
#[test]
fn imaginary_overflow_next_to_the_real_axis() {
    for (re, bits, upper) in [
        (229.0, 0x2464_69e7_b534_9f31, f64::INFINITY),
        (230.0, 0x23e6_cd5d_e4b2_b58f, f64::MAX),
        (320.0, 1, f64::INFINITY),
    ] {
        let im = f64::from_bits(bits);
        for (y, expected) in [(im, upper), (-im, -upper)] {
            let value = gamma(re, y);
            assert!(
                same64(value.re, f64::INFINITY) && same64(value.im, expected),
                "{value:?}"
            );
        }
    }
}

/// Values against the double words of Arb, within half an ULP plus $2^{-4}$
/// ULP of $|\Gamma|$ or of $|\ln\Gamma| + |z|(1 + |\ln|z||) + 1$.
#[test]
fn values_against_arb() {
    for ((re, im), [a, b, c, d]) in LGAMMA {
        let value = lgamma(re, im);
        let modulus = re.hypot(im);
        let size = modulus.mul_add(
            1.0 + modulus.ln().abs(),
            value.re.abs() + value.im.abs() + 1.0,
        );
        assert!(
            mixed_within(value.re, (f64::from_bits(a), f64::from_bits(b)), size),
            "ln Gamma({re}, {im}) = {value:?}"
        );
        assert!(
            mixed_within(value.im, (f64::from_bits(c), f64::from_bits(d)), size),
            "ln Gamma({re}, {im}) = {value:?}"
        );
    }
    for ((re, im), [a, b, c, d]) in GAMMA {
        let value = gamma(re, im);
        let size = value.re.hypot(value.im);
        assert!(
            mixed_within(value.re, (f64::from_bits(a), f64::from_bits(b)), size),
            "Gamma({re}, {im}) = {value:?}"
        );
        assert!(
            mixed_within(value.im, (f64::from_bits(c), f64::from_bits(d)), size),
            "Gamma({re}, {im}) = {value:?}"
        );
    }
}
