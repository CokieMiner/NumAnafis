//! The gamma function and the logarithm of its magnitude: the recurrence and
//! the logarithm of the magnitude, binary64 against exact factorials and
//! half-integer values, binary32 against binary64, special values and
//! thresholds, and the logarithm next to its negative zeros.

use proptest::prelude::*;

use super::{
    GammaFunction, Logarithm,
    support::{
        CASES, any32, double_distance, double_quotient, exact_product, offset64, same32, same64,
        within, within32,
    },
};

/// $\sqrt\pi$ as a double word.
const ROOT_PI: (f64, f64) = (
    f64::from_bits(0x3ffc_5bf8_91b4_ef6b),
    f64::from_bits(0xbc96_18f1_3eb7_ca89),
);

/// The binary32 overflow threshold $(2 - 2^{-24})2^{127}$.
const OMEGA32: f64 = f64::from_bits(0x47ef_ffff_f000_0000);

/// The least binary64 and binary32 values from which $\Gamma$ and $\ln\Gamma$
/// overflow (`gamma.rs`).
const OVERFLOW: f64 = f64::from_bits(0x4065_73fa_e561_f648);
const LOG_OVERFLOW: f64 = f64::from_bits(0x7f57_54d9_278b_51a8);
const OVERFLOW32: f32 = f32::from_bits(0x420c_2910);
const LOG_OVERFLOW32: f32 = f32::from_bits(0x7c44_af8e);

/// The binary64 values nearest the zeros of $\ln|\Gamma|$ in $(-n - 1, -n)$,
/// $2 \le n \le 15$, and $\ln|\Gamma|$ there as double words (Arb).
const ZEROS: [(u64, u64, u64); 28] = [
    (
        0xc005_fb41_0a1b_d901,
        0x3ca8_fb85_30ba_7689,
        0xb945_4b6b_c0de_e03b,
    ),
    (
        0xc003_a7fc_9600_f86c,
        0x3c90_323b_6d1f_e86d,
        0xb925_e924_9f81_4074,
    ),
    (
        0xc00f_a471_547c_2fe5,
        0xbcbd_dc03_3698_0b58,
        0xb953_4638_e998_09ac,
    ),
    (
        0xc009_260d_bc9e_59af,
        0x3cde_9605_e3ae_7a62,
        0xb961_3379_bc14_bc17,
    ),
    (
        0xc013_f757_7a6e_eafd,
        0x3d13_e8f4_cd45_ea7b,
        0x39ab_97a7_1bb6_057f,
    ),
    (
        0xc010_284e_7859_9581,
        0xbcf9_82d0_5a2f_456b,
        0xb992_bde6_0d0b_100d,
    ),
    (
        0xc017_fe92_f591_f40d,
        0xbd50_b134_f9ff_c148,
        0x39e7_9e5d_1f36_a83e,
    ),
    (
        0xc014_086a_57f0_b6d9,
        0x3cf8_6782_7fdc_0e93,
        0xb999_0ce5_981a_2166,
    ),
    (
        0xc01b_ffcb_f76b_86f0,
        0x3d2d_e8db_1b99_53d0,
        0x39b9_6c52_4723_0ffd,
    ),
    (
        0xc018_016b_2589_7c8d,
        0xbd2a_23d2_367f_f1e9,
        0xb9cc_a3a0_9e9e_ea91,
    ),
    (
        0xc01f_fff9_7f81_59cf,
        0xbd82_a8c2_4e01_5bf0,
        0xba28_bbd9_5651_9537,
    ),
    (
        0xc01c_0033_fded_fe1f,
        0xbd76_38f6_c2b4_fb95,
        0xb9f5_25a3_d1dd_6862,
    ),
    (
        0xc021_ffff_a388_4bd0,
        0xbdd6_211e_6b51_db52,
        0xba76_a4dd_586c_5c1c,
    ),
    (
        0xc020_0003_4028_b3f9,
        0x3db3_4e93_5f3e_5a5d,
        0xba47_8688_2080_6c86,
    ),
    (
        0xc023_ffff_f6c0_d7c0,
        0x3e1e_7123_4a0c_85f6,
        0xba9b_3491_af3f_682f,
    ),
    (
        0xc022_0000_5c77_68fb,
        0x3dc2_ef5e_a4b4_dd94,
        0x3a5b_c0bb_c61f_6672,
    ),
    (
        0xc025_ffff_ff28_cdd4,
        0x3e41_02aa_0e23_a287,
        0xbaec_5843_5753_e84b,
    ),
    (
        0xc024_0000_093f_2777,
        0x3e15_c377_c9a7_9b5a,
        0xbab8_5e4d_5be9_d683,
    ),
    (
        0xc027_ffff_ffee_1127,
        0xbe69_c4f8_9e03_9ea6,
        0xbb04_239d_b473_5e92,
    ),
    (
        0xc026_0000_00d7_322a,
        0x3e5d_5cec_19a5_810c,
        0x3ad2_8803_b5fe_ae6c,
    ),
    (
        0xc029_ffff_fffe_9edc,
        0x3ed1_9f5f_5342_8584,
        0xbb20_4721_3923_718a,
    ),
    (
        0xc028_0000_0011_eed9,
        0xbe6f_6e87_484c_2c6d,
        0x3afa_4fba_c245_038d,
    ),
    (
        0xc02b_ffff_ffff_e6c7,
        0x3f12_8003_7eb4_492d,
        0xbba0_b7a7_ee4b_af7d,
    ),
    (
        0xc02a_0000_0001_6124,
        0x3ed1_9e79_86b5_458c,
        0xbb4c_0f1c_d595_4dd7,
    ),
    (
        0xc02d_ffff_ffff_fe52,
        0x3f52_ed7d_83e6_1be3,
        0xbbf7_1f46_f703_a449,
    ),
    (
        0xc02c_0000_0000_1939,
        0x3f12_8002_70e3_42a1,
        0xbbb7_a517_83d0_2cdc,
    ),
    (
        0xc02f_ffff_ffff_ffe5,
        0xbf6c_8cd6_0c47_431a,
        0x3bd3_ded4_f451_4d3b,
    ),
    (
        0xc02e_0000_0000_01ae,
        0x3f52_ed7d_82bf_7333,
        0xbbe7_2961_b1c5_13b5,
    ),
];

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// $\Gamma(x + 1) = x\Gamma(x)$ within 2 ulps where $x + 1$ is exact and
    /// both are normal, and $\ln|\Gamma(x)| = \ln|\Gamma(x)|$ computed from
    /// `gamma` within 2 ulps where $|\ln|\Gamma|| \ge 1$, in both formats.
    #[test]
    fn recurrence_and_logarithm_agree(x in offset64(-40..40), narrow in any32()) {
        let value = GammaFunction::gamma(x);
        let next = x + 1.0;
        if same64(next - 1.0, x) && value.is_normal() && GammaFunction::gamma(next).is_normal() {
            prop_assert!(
                within(GammaFunction::gamma(next), x * value, 2.0),
                "gamma({next}) = {} against {x} gamma({x})", GammaFunction::gamma(next)
            );
        }
        let logarithm = GammaFunction::lgamma(x);
        if value.is_normal() && logarithm.abs() >= 1.0 {
            prop_assert!(
                within(logarithm, Logarithm::ln(value.abs()), 2.0),
                "lgamma({x}) = {logarithm} against ln|gamma| {}", Logarithm::ln(value.abs())
            );
        }
        let wide = f64::from(narrow);
        let narrow_value = f64::from(GammaFunction::gamma(narrow));
        let narrow_logarithm = GammaFunction::lgamma(narrow);
        if narrow_value.is_normal()
            && narrow_value.abs() > 1e-30
            && f64::from(narrow_logarithm).abs() >= 1.0
        {
            let expected = Logarithm::ln(narrow_value.abs());
            prop_assert!(
                within32(narrow_logarithm, expected, 1.5),
                "lgamma({wide}) = {narrow_logarithm} against ln|gamma| {expected}"
            );
        }
    }

    /// $\Gamma(n + 1) = n!$ exactly for $n \le 22$ (binary32: $n \le 13$, where
    /// $n!$ is a binary32 value), $\ln\Gamma(n + 1) = \ln n!$ within 2 ulps, and
    /// $\Gamma(\pm m + 1/2)$, $\sqrt\pi(2m - 1)!!/2^m$ and its reflection
    /// $(-2)^m\sqrt\pi/(2m - 1)!!$, within the proved $0.5 + 2^{-4}$ ulps of the
    /// double words.
    #[test]
    fn binary64_matches_exact_values(n in 0..23_u32, m in 0..13_i32) {
        let factorial = (1..=n).fold(1.0, |product, k| product * f64::from(k));
        let operand = f64::from(n) + 1.0;
        prop_assert!(same64(GammaFunction::gamma(operand), factorial), "gamma({operand})");
        if n >= 2 {
            prop_assert!(within(GammaFunction::lgamma(operand), Logarithm::ln(factorial), 2.0));
        }
        if n <= 13 {
            let small = u16::try_from(n).unwrap_or(0);
            let narrow = (1..=small).fold(1.0_f32, |product, k| product * f32::from(k));
            prop_assert!(same32(GammaFunction::gamma(f32::from(small) + 1.0), narrow));
        }
        let odd = (1..=m).fold(1.0, |product, k| product * f64::from(2 * k - 1));
        let scale = f64::from_bits((1023 - u64::from(m.unsigned_abs())) << 52);
        let (high, error) = exact_product(odd, ROOT_PI.0);
        let low = odd.mul_add(ROOT_PI.1, error);
        let half = GammaFunction::gamma(f64::from(m) + 0.5);
        let distance = double_distance(half, (high * scale, low * scale));
        prop_assert!(distance <= 0.5 + 1.0 / 16.0, "gamma({m} + 1/2): {distance} ulp");
        let (quotient, quotient_low) = double_quotient(ROOT_PI, (odd, 0.0));
        let factor = f64::from_bits((1023 + u64::from(m.unsigned_abs())) << 52) * if m % 2 == 0 { 1.0 } else { -1.0 };
        let reflected = GammaFunction::gamma(0.5 - f64::from(m));
        let reflected_distance = double_distance(reflected, (quotient * factor, quotient_low * factor));
        prop_assert!(reflected_distance <= 0.5 + 1.0 / 16.0, "gamma(1/2 - {m}): {reflected_distance} ulp");
    }

    /// Binary32 within its proved bounds of the binary64 kernels
    /// ($0.5 + 2^{-15}$ and $0.5 + 2^{-13}$ ULP), infinite beyond the binary32
    /// overflow threshold.
    #[test]
    fn binary32_agrees_with_binary64(x in any32()) {
        let wide = f64::from(x);
        for (value, reference, excess) in [
            (GammaFunction::gamma(x), GammaFunction::gamma(wide), 1.0 / 32768.0),
            (GammaFunction::lgamma(x), GammaFunction::lgamma(wide), 1.0 / 8192.0),
        ] {
            if reference.abs() >= OMEGA32 {
                prop_assert!(same64(f64::from(value), reference.signum() * f64::INFINITY), "{x}: {value}");
            } else {
                prop_assert!(within32(value, reference, excess), "{x}: {value} against {reference}");
            }
        }
    }
}

/// Special values and thresholds of both formats: NaN, signed zeros and
/// infinities, the poles, the exact zeros of $\ln\Gamma$ at 1 and 2, the
/// overflow thresholds and their predecessors, and tiny operands.
#[test]
fn special_values_and_thresholds() {
    let gamma: [(f64, f64); 12] = [
        (f64::NAN, f64::NAN),
        (0.0, f64::INFINITY),
        (-0.0, f64::NEG_INFINITY),
        (f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::NAN),
        (-1.0, f64::NAN),
        (-170.0, f64::NAN),
        (-f64::from_bits(0x4330_0000_0000_0001), f64::NAN),
        (1.0, 1.0),
        (2.0, 1.0),
        (OVERFLOW, f64::INFINITY),
        (f64::from_bits(1), f64::INFINITY),
    ];
    for (x, expected) in gamma {
        assert!(same64(GammaFunction::gamma(x), expected), "gamma({x})");
    }
    assert!(GammaFunction::gamma(f64::from_bits(OVERFLOW.to_bits() - 1)).is_finite());
    assert!(same64(
        GammaFunction::gamma(-f64::from_bits(1)),
        f64::NEG_INFINITY
    ));
    let logarithm: [(f64, f64); 10] = [
        (f64::NAN, f64::NAN),
        (0.0, f64::INFINITY),
        (-0.0, f64::INFINITY),
        (f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::INFINITY),
        (-1.0, f64::INFINITY),
        (-4.0, f64::INFINITY),
        (1.0, 0.0),
        (2.0, 0.0),
        (LOG_OVERFLOW, f64::INFINITY),
    ];
    for (x, expected) in logarithm {
        assert!(same64(GammaFunction::lgamma(x), expected), "lgamma({x})");
    }
    assert!(GammaFunction::lgamma(f64::from_bits(LOG_OVERFLOW.to_bits() - 1)).is_finite());
    let narrow: [(f32, f32, f32); 7] = [
        (f32::NAN, f32::NAN, f32::NAN),
        (0.0, f32::INFINITY, f32::INFINITY),
        (-0.0, f32::NEG_INFINITY, f32::INFINITY),
        (f32::NEG_INFINITY, f32::NAN, f32::INFINITY),
        (-3.0, f32::NAN, f32::INFINITY),
        (1.0, 1.0, 0.0),
        (2.0, 1.0, 0.0),
    ];
    for (x, expected, expected_logarithm) in narrow {
        assert!(same32(GammaFunction::gamma(x), expected), "gamma({x})");
        assert!(
            same32(GammaFunction::lgamma(x), expected_logarithm),
            "lgamma({x})"
        );
    }
    assert!(same32(GammaFunction::gamma(OVERFLOW32), f32::INFINITY));
    assert!(GammaFunction::gamma(f32::from_bits(OVERFLOW32.to_bits() - 1)).is_finite());
    assert!(same32(GammaFunction::lgamma(LOG_OVERFLOW32), f32::INFINITY));
    assert!(GammaFunction::lgamma(f32::from_bits(LOG_OVERFLOW32.to_bits() - 1)).is_finite());
    for (word, expected) in [
        (0x0020_0000, f32::INFINITY.to_bits()),
        (0x8020_0000, f32::NEG_INFINITY.to_bits()),
        (0x0020_0001, 0x7f7f_fff8),
        (0x8020_0001, 0xff7f_fff8),
        (0x3d00_0000, 0x41fb_9f68),
        (0xbd00_0000, 0xc202_6fa8),
    ] {
        let x = f32::from_bits(word);
        assert!(
            same32(GammaFunction::gamma(x), f32::from_bits(expected)),
            "gamma({x})"
        );
    }
}

/// At the pole near zero, the additive correction to the reciprocal and to
/// $-\ln|x|$ is negligible, including at the two operands straddling overflow
/// and across the $2^{-960}$ threshold.
#[test]
fn reciprocal_near_zero() {
    let limit = f64::from_bits(0x03f0_0000_0000_0000); // 2^-960
    let overflow = f64::from_bits(0x0004_0000_0000_0000); // 2^-1024
    for magnitude in [
        f64::from_bits(1),
        overflow,
        f64::from_bits(overflow.to_bits() + 1),
        f64::from_bits(0x0020_0000_0000_0000), // 2^-1021
        7.295_531_805_321_57e-304,
        f64::from_bits(limit.to_bits() - 1),
        limit,
        f64::from_bits(limit.to_bits() + 1),
    ] {
        let log_expected = -Logarithm::ln(magnitude);
        for x in [magnitude, -magnitude] {
            assert!(same64(GammaFunction::gamma(x), 1.0 / x), "gamma({x:e})");
            assert!(
                within(GammaFunction::lgamma(x), log_expected, 1.0),
                "lgamma({x:e})"
            );
        }
    }
}

/// $\ln|\Gamma|$ at the binary64 values nearest its negative zeros, where the
/// result is as small as $2^{-56}$: within the proved $0.5 + 2^{-7}$ ULP of
/// the double words of Arb, and with the sign of the exact value.
#[test]
fn logarithm_next_to_negative_zeros() {
    for (word, high, low) in ZEROS {
        let x = f64::from_bits(word);
        let reference = (f64::from_bits(high), f64::from_bits(low));
        let value = GammaFunction::lgamma(x);
        let distance = double_distance(value, reference);
        assert!(
            distance <= 0.5 + 1.0 / 128.0,
            "lgamma({x}) = {value}: {distance} ulp"
        );
        assert!(
            value.signum() == reference.0.signum(),
            "lgamma({x}) = {value}"
        );
    }
}
