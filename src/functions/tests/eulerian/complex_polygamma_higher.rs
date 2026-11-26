//! Complex `polygamma` of integer orders $n \ge 3$: conjugation, recurrence,
//! real-axis agreement, exact nonpositive-integer and half-integer line
//! symmetries, binary32 against binary64, special values, and Arb checks.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    ComplexPolygammaFunction, ComplexProduct, ComplexQuotient, PolygammaFunction,
    support::{CASES, accurate_sum, binade64, mixed_within, same64, ulp, within32},
};

/// Orders, operands, and Arb double words of real and imaginary parts.
const ARB: [(i64, (f64, f64), [u64; 4]); 10] = [
    (
        3,
        (0.5, 1.0),
        [
            0xbff6_f033_85a6_8787,
            0xbc9e_48e7_af1e_7914,
            0x4008_f5c0_43b5_ff79,
            0x3c71_601f_e87a_20c6,
        ],
    ),
    (
        3,
        (3.75, 5.0),
        [
            0xbf83_22fd_570e_e34d,
            0xbc2c_566a_4ecd_24ab,
            0xbf5a_7e59_b570_7424,
            0x3bfe_922f_3be8_78c5,
        ],
    ),
    (
        4,
        (-2.25, 0.5),
        [
            0x4076_8036_93dd_efad,
            0xbd1b_7eed_6994_daf1,
            0xc071_bfdc_a87b_120a,
            0x3d12_6100_0d90_d24f,
        ],
    ),
    (
        5,
        (-0.5, 0.125),
        [
            0x4094_4f51_48b6_f05f,
            0x3d37_4ae9_5731_d5ea,
            0xc014_6406_5e07_ad4b,
            0x3cb7_2f62_75c4_47d0,
        ],
    ),
    (
        6,
        (0.0, 0.75),
        [
            0x4041_0697_d255_4c11,
            0xbcbb_d5c3_0fd3_aece,
            0xc0b5_a340_38a8_57cb,
            0xbd52_5287_d528_e6d8,
        ],
    ),
    (
        15,
        (-10.375, 20.0),
        [
            0x3df8_b665_2e63_2a35,
            0xba61_7083_a21f_d7ec,
            0x3de3_026c_aec5_06b5,
            0xba88_8c5d_ec1c_1955,
        ],
    ),
    (
        40,
        (-1.25, 2.0),
        [
            0xc74a_2485_9766_08cc,
            0xc3af_524e_49a1_2048,
            0x4730_ed3d_ff98_458d,
            0xc3bc_8443_6a52_c652,
        ],
    ),
    (
        10,
        (9.0, 12.0),
        [
            0x3ea9_cb72_4535_5bab,
            0x3b25_c235_0aae_3481,
            0xbe74_b90a_6985_9d15,
            0x3b0e_a16b_32ad_8829,
        ],
    ),
    (
        157,
        (44.5, 44.5),
        [
            0xbe7c_f148_9e5c_2d3c,
            0xbb16_0d59_2127_1647,
            0x3ea6_47f3_da2e_f008,
            0x3b2d_5ed4_c61d_9e20,
        ],
    ),
    (
        160,
        (70.0, 15.0),
        [
            0x3d06_5989_68a5_a7ed,
            0x3980_0fb0_9463_fe4c,
            0x3d00_3852_0d1f_00ca,
            0xb987_45b8_4c90_f34d,
        ],
    ),
];

/// Arb checks for both components in the cold high-order regions.
const ARB_WEDGE: &[(i64, f64, f64, f64, f64)] = {
    let inf = f64::INFINITY;
    let tiny = f64::from_bits(1);
    &[
        // Either the reflected term or the Fourier term can saturate on its own.
        (1_080, -5.3, 157.2, inf, -inf),
        (1_080, -10.32, 156.989_657_405_358, inf, inf),
        // The second harmonic is finite on this quarter line.
        (10_000, -10_000.25, 2014.0, inf, -30.263_108_817_377_734),
        // The diagonal's minor component uses the shifted sum. The last shift
        // crosses the direct cutoff.
        (8_191, 0.5, 0.5, inf, -inf),
        (16_391, 0.5, 0.5, inf, -inf),
        (16_393, 0.5, 0.5, -inf, -inf),
        (16_391, 45.25, 45.25, inf, -inf),
        (16_384, 200.0, 200.0, -inf, inf),
        // Adjacent heights bracket a zero of the imaginary coordinate.
        (
            16_384,
            200.0,
            f64::from_bits(0x3fa3_a23d_d4e7_5a37),
            inf,
            inf,
        ),
        (
            16_384,
            200.0,
            f64::from_bits(0x3fa3_a23d_d4e7_5a38),
            inf,
            -inf,
        ),
        (16_385, 200.0, 200.0, -inf, -inf),
        (16_384, 100.0, 200.0, -inf, inf),
        // The imaginary part is about 9.22e-15 of the leading term; both parts overflow.
        (
            16_384,
            200.0,
            f64::from_bits(0x4078_f2b3_5826_e156),
            -inf,
            inf,
        ),
        // On either side of the half-line and of a zero farther into the
        // right half-plane, the normalized imaginary part is smaller than 2^-50.
        (
            200_000,
            f64::from_bits(0x3fdf_ffff_ffff_ffff),
            40_000.0,
            -inf,
            inf,
        ),
        (
            200_000,
            f64::from_bits(0x3fe0_0000_0000_0001),
            40_000.0,
            -inf,
            -inf,
        ),
        (
            200_000,
            f64::from_bits(0x3ff2_0d89_6921_1b6f),
            40_000.0,
            inf,
            -inf,
        ),
        (
            200_000,
            f64::from_bits(0x3ff2_0d89_6921_1b70),
            40_000.0,
            inf,
            inf,
        ),
        (
            200_000_000,
            f64::from_bits(0x3fdf_ffff_ffff_ffff),
            40_000_000.0,
            -inf,
            inf,
        ),
        (
            200_000_000,
            f64::from_bits(0x3fe0_0000_0000_0001),
            40_000_000.0,
            -inf,
            -inf,
        ),
        (
            200_000_000,
            f64::from_bits(0x3ff2_0d97_b7a4_15a2),
            40_000_000.0,
            inf,
            -inf,
        ),
        (
            200_000_000,
            f64::from_bits(0x3ff2_0d97_b7a4_15a3),
            40_000_000.0,
            inf,
            inf,
        ),
        (
            200_000_000,
            f64::from_bits(0x3ff3_afcd_54a0_aaf8),
            31_000_000.0,
            -inf,
            -inf,
        ),
        (
            200_000_000,
            f64::from_bits(0x3ff3_afcd_54a0_aaf9),
            31_000_000.0,
            inf,
            -inf,
        ),
        (
            1_000_000_000,
            f64::from_bits(0x3ff3_afcd_3770_c4e5),
            155_000_000.0,
            -inf,
            -inf,
        ),
        (
            1_000_000_000,
            f64::from_bits(0x3ff2_8e45_b913_0f9e),
            140_000_000.0,
            -inf,
            -inf,
        ),
        (
            1_000_000_000,
            f64::from_bits(0x3ff2_8e45_b913_0f9f),
            140_000_000.0,
            inf,
            -inf,
        ),
        (
            1_000_000_000,
            f64::from_bits(0x3fef_fff8_5465_cd09),
            159_154_943.0,
            inf,
            inf,
        ),
        (
            1_000_000_000,
            f64::from_bits(0x3fef_fff8_5465_cd0a),
            159_154_943.0,
            -inf,
            inf,
        ),
        (
            10_000_000_000,
            f64::from_bits(0x3ff0_0000_3bf6_1957),
            1_591_549_431.0,
            inf,
            inf,
        ),
        (
            100_000_000_000,
            f64::from_bits(0x3fef_fffe_b764_6e61),
            15_915_494_309.0,
            -inf,
            inf,
        ),
        (
            100_000_000_000,
            f64::from_bits(0x3ff4_004a_092b_056f),
            15_916_994_309.0,
            -inf,
            inf,
        ),
        (
            100_000_000_000,
            f64::from_bits(0x3ff4_004a_092e_4362),
            15_916_994_310.0,
            inf,
            inf,
        ),
        (
            100_000_000_000,
            f64::from_bits(0x3ff4_004a_5126_77b6),
            15_916_999_993.0,
            -inf,
            inf,
        ),
        (
            100_000_000_000,
            f64::from_bits(0x3ff4_0051_63fe_6c34),
            15_917_142_999.0,
            -inf,
            inf,
        ),
        (
            100_000_000_000,
            f64::from_bits(0x3ff4_00c5_9edf_34bc),
            15_919_494_309.0,
            inf,
            inf,
        ),
        (
            100_000_000_000,
            f64::from_bits(0x3ff4_00c5_9edf_34bd),
            15_919_494_309.0,
            -inf,
            inf,
        ),
        (
            1_i64 << 62,
            f64::from_bits(0x3ff1_0b24_429c_0718),
            f64::from_bits(0x43a4_5f30_6dde_f84f),
            inf,
            inf,
        ),
        (
            1_i64 << 62,
            f64::from_bits(0x3ff1_0b84_5a6f_e945),
            f64::from_bits(0x43a4_5f30_6ddf_0020),
            inf,
            inf,
        ),
        (
            1_i64 << 62,
            f64::from_bits(0x3ff1_0eec_f61a_077b),
            f64::from_bits(0x43a4_5f30_6ddf_4725),
            -inf,
            inf,
        ),
        // The imaginary component is about -2.40e-19 in leading-term units.
        (
            1_i64 << 62,
            f64::from_bits(0x3ff4_104f_ad91_5d94),
            f64::from_bits(0x43ae_b851_eb85_1f5d),
            inf,
            -inf,
        ),
        (16_385, 300.0, 4000.0, -inf, -inf),
        (16_384, 1.0, 5500.0, -inf, -inf),
        (16_385, 0.5, 4700.0, 3.440_066_255_175_092e253, -inf),
        (16_384, -200.0, 5500.0, -inf, inf),
        (16_385, -0.125, 5500.0, -inf, inf),
        (16_384, -1500.0, 3000.0, inf, inf),
        (16_384, -4200.125, 2800.0, inf, inf),
        (16_385, -1500.125, 3000.0, -inf, inf),
        (16_385, -1500.25, 3000.0, inf, inf),
        (16_385, -100.0, 3000.0, -inf, inf),
        (16_384, -600.0, 50.0, inf, inf),
        (16_385, -600.0, 50.0, -inf, -inf),
        (16_384, -600.125, 50.0, -inf, -inf),
        (16_385, -600.125, 50.0, inf, -inf),
        (16_384, -600.5, 50.0, inf, inf),
        (16_385, -600.5, 50.0, -inf, -inf),
        (16_384, -0.5, 64.0, -inf, -inf),
        (16_384, -0.125, 64.0, inf, inf),
        (16_385, 0.125, 64.0, -inf, -inf),
        (16_384, -350.125, 800.0, inf, -inf),
        (16_385, -350.0, 800.0, -inf, -inf),
        (16_384, 0.125, 800.0, inf, -inf),
        (16_384, -0.125, 800.0, inf, -inf),
        (16_385, 0.0, 1_000.0, -inf, inf),
        (16_384, -0.5, 1_000.0, inf, -inf),
        (32_768, -0.49, 3_400.0, -inf, inf),
        (16_384, -40.125, 800.0, inf, -inf),
        (16_385, -40.5, 800.0, inf, -inf),
        (16_384, -20.0, 1_000.0, inf, inf),
        (65_536, -60.0625, 1_800.0, inf, -inf),
        (16_384, -1_600.25, 2_000.0, inf, -inf),
        (16_385, -1_600.75, 2_000.0, inf, -inf),
        (16_384, -1_200.25, 1_500.0, inf, -inf),
        (32_768, -2.125, 90.5, inf, inf),
        (32_769, -3_000.25, 90.5, inf, inf),
        (16_384, -1_000.125, 500.0, -inf, -inf),
        (16_385, -800.5, 300.0, inf, -inf),
        (16_384, -2_000.0, 450.0, -inf, inf),
        (16_387, -127.0, 128.0, inf, -inf),
        (
            16_384,
            -6_000.5,
            500.0,
            f64::from_bits(0xc09b_541f_b4e8_244d),
            -inf,
        ),
        (
            16_385,
            -6_000.0,
            500.0,
            -inf,
            f64::from_bits(0x4120_3701_663b_bfd5),
        ),
        (32_768, 1.0, 10_000.0, inf, -inf),
        (32_768, -100.0, 10_000.0, inf, inf),
        (32_769, -100.25, 10_000.0, inf, inf),
        (32_768, 1.0, 6400.0, inf, -inf),
        (300_000, 1.0, 40_000.0, -inf, -inf),
        (320_000, 50.0, 45_000.0, inf, inf),
        (2_000_000, 1_000.0, 200_000.0, -inf, -inf),
        (100_000_000, 1.0, 10_000_000.0, inf, -inf),
        (100_000_000, 1_100.0, 10_000_000.0, inf, -inf),
        (100_000_000, -0.25, 10_000_000.0, inf, -inf),
        (100_000_001, -0.5, 10_000_000.0, -inf, -inf),
        (16_396, 0.5, 1_808.770_650_051_437_8, inf, -inf),
        (16_399, 0.5, 1_809.101_603_451_666_7, inf, -inf),
        (16_413, 0.5, 1_810.646_052_652_735_3, inf, inf),
        (16_392, 0.5, 750.524_503_270_839, inf, inf),
        (16_866, 0.5, 1_860.620_016_087_311, -inf, -inf),
        (17_803, 0.5, 1_963.987_794_758_828_2, inf, -inf),
        (18_452, 0.5, 1_190.740_334_566_104, -inf, inf),
        (16_462, 0.5, 753.729_524_941_712_5, -inf, inf),
        (200_000_000, 0.75, 31_943_528.317_335, -inf, -inf),
        (200_000_000, 1.5, 31_774_719.007_633_515, inf, inf),
        (1_000_000_000, 110_000.22, 159_180_107.857_115_12, inf, inf),
        (100_000_000, 1.0, 15_915_494.468_344_478, inf, inf),
        (100_000_000, 0.5, 15_915_494.468_344_478, -inf, -inf),
        (100_000_000, 80.0, 15_915_494.468_344_478, inf, inf),
        (100_000_000, 1_100.0, 15_915_494.468_344_478, inf, inf),
        (100_000_000, 1.0, 15_916_494.468_344_478, inf, inf),
        (100_000_000, 1.0, 15_914_494.468_344_478, -inf, inf),
        (10_000_000_000, 1.0, 1_591_549_431.078_108_3, inf, inf),
        (10_000_000_000, 0.5, 1_591_549_431.078_108_3, -inf, -inf),
        (10_000_000_000, 80.0, 1_591_549_431.078_108_3, inf, inf),
        (10_000_000_000, 1.0, 1_591_550_431.078_108_3, inf, inf),
        (10_000_000_000, 1.0, 1_591_548_431.078_108_3, -inf, inf),
        (10_000_000_000, -1.5, 1_591_549_431.078_108_3, -inf, -inf),
        (10_000_000_000, -10.25, 1_591_549_431.078_108_3, inf, -inf),
        // Detuned steep angles with width > 2048 and variation > 64 where
        // steep_geometric fails in one coordinate (resolved by steep_differences).
        (200_000_000, 1.229_248_046_875, 31_000_000.0, -inf, -inf),
        (200_000_000, -0.231_689_453_125, 31_000_000.0, inf, inf),
        (200_000_000, 1_000.200_927_734_375, 31_000_000.0, -inf, inf),
        (200_000_000, -99.009_521_484_375, 35_000_000.0, inf, inf),
        (32_769, -100.25, 6400.0, -inf, -inf),
        (32_768, 0.5, 3_614.893_672_901_042, inf, inf),
        (32_768, 0.5, 3_614.893_672_901_045_6, inf, -inf),
        (4_456_830, 0.5, 125_013.076_351_001_99, -inf, -inf),
        (1_000_000, 1.0, 700.0, -inf, -inf),
        (1_000_000, 1000.0, 125_000.0, -inf, -inf),
        (1_i64 << 60, 1.0, 1_073_741_824.0, inf, inf),
        (16_384, 5600.0, 0.536_860_510_039_661_5, -inf, inf),
        (
            16_384,
            5600.0,
            f64::from_bits(0x3ff1_2e01_7ea8_94c6),
            inf,
            inf,
        ),
        (
            16_384,
            5600.0,
            f64::from_bits(0x3ff1_2e01_7ea8_94c7),
            inf,
            -inf,
        ),
        (
            16_384,
            5600.0,
            tiny,
            -inf,
            f64::from_bits(0x694a_ce8b_59fd_5b37),
        ),
        (
            16_384,
            5642.0,
            tiny,
            -inf,
            f64::from_bits(0x5e41_3e0f_b5da_6710),
        ),
        (
            16_385,
            -5641.0,
            tiny,
            -inf,
            f64::from_bits(0xde59_09ca_267f_4cf3),
        ),
        (
            16_385,
            -5641.5,
            tiny,
            inf,
            f64::from_bits(0xde37_713e_8a02_621c),
        ),
        (
            16_384,
            -5799.0,
            tiny,
            f64::from_bits(0xf879_ec4b_b66f_8641),
            inf,
        ),
    ]
};

/// Evaluate complex $\psi^{(n)}(a + ib)$ via `polygamma_order`.
fn cpoly(order: i64, re: f64, im: f64) -> Complex<f64> {
    ComplexPolygammaFunction::polygamma_order(Complex { re, im }, order)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Conjugation bit for bit, real-axis agreement with real `polygamma`, and
    /// recurrence $\psi^{(n)}(z + 1) - \psi^{(n)}(z) = (-1)^{n}n!/z^{n + 1}$.
    #[test]
    fn conjugation_recurrence_and_real_axis(
        re in binade64(-1074..1024),
        im in binade64(-1074..1024),
        order in prop_oneof![18 => 3..40_i64, 1 => 154..160_i64, 1 => 319..324_i64],
        neg_zero in any::<bool>(),
    ) {
        let val = cpoly(order, re, im);
        let conj = cpoly(order, re, -im);
        prop_assert!(
            same64(conj.re, val.re) && same64(conj.im, -val.im),
            "conjugation psi^({order})({re}, {im}): {val:?} vs {conj:?}"
        );

        let zero = if neg_zero { -0.0 } else { 0.0 };
        let axis_val = cpoly(order, re, zero);
        let real_val = PolygammaFunction::polygamma_order(re, order);
        prop_assert!(same64(axis_val.re, real_val), "axis re psi^({order})({re})");
        prop_assert!(real_val.is_nan() || same64(axis_val.im, zero), "axis im psi^({order})({re})");

        if (3..=10).contains(&order)
            && (0.0625..16.0).contains(&re.abs())
            && (0.0625..16.0).contains(&im.abs())
        {
            let next = cpoly(order, re + 1.0, im);
            let inv = ComplexQuotient::reciprocal(Complex { re, im });
            let mut pow = inv;
            let mut fac = 1.0_f64;
            for k in 1..=order {
                pow = ComplexProduct::product(pow, inv);
                #[expect(
                    clippy::as_conversions,
                    clippy::cast_precision_loss,
                    reason = "Order k in 1..=10 converts without rounding"
                )]
                let kf = k as f64;
                fac *= kf;
            }
            let sign = if order & 1 != 0 { -fac } else { fac };
            let (term_re, term_im) = (sign * pow.re, sign * pow.im);
            let size = val.re.abs() + val.im.abs() + next.re.abs() + next.im.abs() + term_re.abs() + term_im.abs();
            let tol = f64::from_bits(0x3d30_0000_0000_0000) * size;
            prop_assert!(accurate_sum([next.re, -val.re, -term_re]).abs() <= tol);
            prop_assert!(accurate_sum([next.im, -val.im, -term_im]).abs() <= tol);
        }
    }

    /// Exact pole-free component identities on the vertical lines $x = -m$ and
    /// $x = -m - 1/2$ ($m \ge 0$ integer) down to tiny $y > 0$.
    #[test]
    fn pole_and_half_integer_line_symmetries(
        m in 0..8_u8,
        y_raw in binade64(-300..5),
        order in 3..45_i64,
    ) {
        let y = y_raw.abs();
        prop_assume!(y > 0.0);
        let neg_m = -f64::from(m);
        let refl_m = f64::from(m) + 1.0;
        let at_pole = cpoly(order, neg_m, y);
        let at_refl = cpoly(order, refl_m, y);
        if order & 1 != 0 && at_refl.im.is_finite() {
            prop_assert!(
                (at_pole.im - at_refl.im).abs() <= 2.0 * ulp(at_refl.im),
                "odd pole line psi^({order})({neg_m} + {y}i): {} vs {}",
                at_pole.im,
                at_refl.im
            );
        } else if order & 1 == 0 && at_refl.re.is_finite() {
            prop_assert!(
                (at_pole.re - at_refl.re).abs() <= 2.0 * ulp(at_refl.re),
                "even pole line psi^({order})({neg_m} + {y}i): {} vs {}",
                at_pole.re,
                at_refl.re
            );
        }

        let half_x = neg_m - 0.5;
        let half_refl = f64::from(m) + 1.5;
        let at_half = cpoly(order, half_x, y);
        let at_hrefl = cpoly(order, half_refl, y);
        if order & 1 != 0 && at_hrefl.im.is_finite() {
            prop_assert!(
                (at_half.im - at_hrefl.im).abs() <= 2.0 * ulp(at_hrefl.im),
                "odd half line psi^({order})({half_x} + {y}i): {} vs {}",
                at_half.im,
                at_hrefl.im
            );
        } else if order & 1 == 0 && at_hrefl.re.is_finite() {
            prop_assert!(
                (at_half.re - at_hrefl.re).abs() <= 2.0 * ulp(at_hrefl.re),
                "even half line psi^({order})({half_x} + {y}i): {} vs {}",
                at_half.re,
                at_hrefl.re
            );
        }
    }

    /// Binary32 within $0.5 + 2^{-14}$ binary32 ULP of binary64 plus mixed
    /// slack on the Moderate / near-pole domain.
    #[test]
    fn binary32_agrees_with_binary64(
        re in binade64(-20..7),
        im in binade64(-20..7),
        order in 3..42_u16,
    ) {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "Operands narrowed to binary32"
        )]
        let narrow = Complex {
            re: re as f32,
            im: im as f32,
        };
        let value = ComplexPolygammaFunction::polygamma(
            narrow,
            Complex {
                re: f32::from(order),
                im: 3.0,
            },
        );
        let reference = cpoly(i64::from(order), f64::from(narrow.re), f64::from(narrow.im));
        if reference.re.is_finite() && reference.im.is_finite() {
            let size = if narrow.re < 0.5 && narrow.im != 0.0 {
                let refl = cpoly(
                    i64::from(order),
                    1.0 - f64::from(narrow.re),
                    f64::from(narrow.im.abs()),
                );
                2.0_f64.mul_add(
                    refl.re.abs() + refl.im.abs(),
                    reference.re.abs() + reference.im.abs(),
                )
            } else {
                reference.re.abs() + reference.im.abs()
            };
            let slack_scale = f64::from_bits(0x3e30_0000_0000_0000);
            for (part, exact) in [(value.re, reference.re), (value.im, reference.im)] {
                let slack = (f64::from(part) - exact).abs() <= size * slack_scale;
                prop_assert!(
                    within32(part, exact, 1.0 / 64.0) || slack,
                    "psi^({order})({narrow:?}) = {value:?} vs {reference:?}"
                );
            }
        }
    }
}

/// Off-axis infinities, quadrant zero signs modulo 4, NaN propagation, and
/// `i64::MAX` parity forwarding.
#[test]
fn special_values_and_quadrant_zeros() {
    let (inf, neg_inf, nan) = (f64::INFINITY, f64::NEG_INFINITY, f64::NAN);
    for order in [3_i64, 4, 5, 6, i64::MAX, i64::MAX - 1] {
        let nan1 = cpoly(order, nan, 1.0);
        assert!(nan1.re.is_nan() && nan1.im.is_nan());
        let nan2 = cpoly(order, neg_inf, 2.0);
        assert!(nan2.re.is_nan() && nan2.im.is_nan());
        let pos_inf = cpoly(order, inf, 2.0);
        if order & 1 != 0 {
            assert!(same64(pos_inf.re, 0.0) && same64(pos_inf.im, -0.0));
        } else {
            assert!(same64(pos_inf.re, -0.0) && same64(pos_inf.im, 0.0));
        }
    }
    let expected_imag_inf: [(i64, f64, (f64, f64)); 8] = [
        (4, 2.0, (-0.0, -0.0)),
        (4, -2.0, (-0.0, 0.0)),
        (5, 2.0, (0.0, -0.0)),
        (5, -2.0, (-0.0, -0.0)),
        (6, 2.0, (0.0, 0.0)),
        (6, -2.0, (0.0, -0.0)),
        (3, 2.0, (-0.0, 0.0)),
        (3, -2.0, (0.0, 0.0)),
    ];
    for (order, x, (want_re, want_im)) in expected_imag_inf {
        let got = cpoly(order, x, inf);
        assert!(
            same64(got.re, want_re) && same64(got.im, want_im),
            "psi^({order})({x} + inf i) = {got:?}"
        );
    }
    for (x, want_im) in [(0.25, 0.0), (0.5, -0.0), (0.75, -0.0)] {
        let up = cpoly(4, x, inf);
        let down = cpoly(4, x, neg_inf);
        assert!(same64(up.re, -0.0) && same64(up.im, want_im), "{x}: {up:?}");
        assert!(
            same64(down.re, -0.0) && same64(down.im, -want_im),
            "{x}: {down:?}"
        );
    }
    let rounded = ComplexPolygammaFunction::polygamma(
        Complex { re: 0.5, im: 1.0 },
        Complex { re: 2.5, im: nan },
    );
    let order3 = cpoly(3, 0.5, 1.0);
    assert!(same64(rounded.re, order3.re) && same64(rounded.im, order3.im));
}

/// Arb double-word checks and high-order bridged / super-overflow wedge checks.
#[test]
fn arb_values_and_high_order_wedge() {
    for (order, (re, im), [a, b, c, d]) in ARB {
        let value = cpoly(order, re, im);
        let size = value.re.hypot(value.im);
        for (part, high, low) in [(value.re, a, b), (value.im, c, d)] {
            assert!(
                mixed_within(part, (f64::from_bits(high), f64::from_bits(low)), size),
                "psi^({order})({re}, {im}) = {value:?}"
            );
        }
    }
    let bridged = cpoly(1_000, 340.0, 10.0);
    assert!(bridged.re.is_finite() && bridged.im.is_finite());
    let bridged_overflow = cpoly(16_383, 5638.0, 10.0);
    assert!(!bridged_overflow.re.is_nan() && !bridged_overflow.im.is_nan());
    let bridged_conj = cpoly(16_383, 5638.0, -10.0);
    assert!(
        same64(bridged_conj.re, bridged_overflow.re)
            && same64(bridged_conj.im, -bridged_overflow.im)
    );
    for &(order, x, y, re, im) in ARB_WEDGE {
        for (height, expected_im) in [(y, im), (-y, -im)] {
            let value = cpoly(order, x, height);
            let matches = same64(value.re, re) && same64(value.im, expected_im);
            assert!(matches, "{order} {x} {height:e}: {value:?}");
        }
    }
    let hurwitz = cpoly(16_384, 1.5, 1.0);
    assert!(hurwitz.re.is_infinite() || hurwitz.im.is_infinite());
    let asymp = cpoly(16_384, 7000.0, 1000.0);
    assert!(asymp.re.is_finite() && asymp.im.is_finite());

    // The first Hurwitz term dominates and has phase -pi/4 before the even-order sign.
    let huge_order = cpoly(1_i64 << 60, 0.125, 0.125);
    assert!(
        huge_order.re == f64::NEG_INFINITY && huge_order.im == f64::INFINITY,
        "{huge_order:?}"
    );
}

/// A one-element batch, the periodic half-integer reflection, and an exact
/// Fourier quadrant zero when the other component overflows.
#[test]
fn batch_boundary_and_reflection_components() {
    // The fused entry test is just below the cutoff; the batch test is on it.
    let at_boundary = cpoly(3, 7.999_719_078_376_863, 6.606_445_312_5);
    let boundary_re = -0.001_115_004_245_047_301;
    let boundary_im = -0.001_662_702_381_469_728_5;
    assert!(
        (at_boundary.re - boundary_re).abs() <= ulp(boundary_re),
        "{at_boundary:?}"
    );
    assert!(
        (at_boundary.im - boundary_im).abs() <= ulp(boundary_im),
        "{at_boundary:?}"
    );
    for re in [3.75_f32.next_down(), 3.75, 3.75_f32.next_up()] {
        let boundary = ComplexPolygammaFunction::polygamma_order(Complex { re, im: 5.0 }, 3);
        let reference = cpoly(3, f64::from(re), 5.0);
        assert!(
            within32(boundary.re, reference.re, 1.0 / 64.0),
            "{boundary:?}"
        );
        assert!(
            within32(boundary.im, reference.im, 1.0 / 64.0),
            "{boundary:?}"
        );
    }

    let at_half = cpoly(4, -0.5, 0.125);
    let expected_im = 1_243.127_094_148_454_4;
    assert!(
        (at_half.im - expected_im).abs() <= ulp(expected_im),
        "{at_half:?}"
    );
    let z = Complex {
        re: -0.5_f32,
        im: 0.125,
    };
    let at_half32 = ComplexPolygammaFunction::polygamma_order(z, 4);
    assert!(
        within32(at_half32.im, expected_im, 1.0 / 64.0),
        "{at_half32:?}"
    );

    let at_fourier = cpoly(1_100, -1_000.5, 150.0);
    assert!(
        at_fourier.re == 0.0 && at_fourier.im == f64::NEG_INFINITY,
        "{at_fourier:?}"
    );
    let at_quarter = cpoly(4_096, -3_000.25, 530.0);
    assert!(
        at_quarter.re == f64::INFINITY && at_quarter.im == f64::NEG_INFINITY,
        "{at_quarter:?}"
    );

    let tiny = f64::from(f32::from_bits(1));
    let on_diagonal = cpoly(2_099_739, -tiny, -tiny);
    assert!(
        on_diagonal.re == f64::NEG_INFINITY && on_diagonal.im == f64::INFINITY,
        "{on_diagonal:?}"
    );

    // On Re z = 1/2, reflection gives the smaller coordinate from the Fourier
    // series alone. The reference values use Arb with a bounded Fourier tail.
    for (order, y, expected) in [
        (3, 13.0, -2.617_606_002_477_870_3e-33),
        (4, 12.0, -8.807_179_623_501_217e-30),
        (34, 13.25, 3.015_032_653_847_565e-9),
        (35, 15.0, -3.178_005_540_182_879e-13),
        (36, 16.0, -3.728_909_220_190_254_5e-15),
        (319, 64.0, -2.994_708_720_003_990_6e80),
        (320, 64.0, -1.881_630_982_881_166e81),
        (999, 360.0, -3.371_813_897_351_781_7e-185),
        (16_000, 4770.0, -1.677_366_446_838_178_8e-245),
        (16_001, 4770.0, 1.053_920_421_352_967_4e-244),
        (16_002, 4770.0, 6.621_977_306_381_484e-244),
        (16_003, 4770.0, -4.160_711_051_593_279e-243),
    ] {
        let value = cpoly(order, 0.5, y);
        let component = if order & 1 != 0 { value.re } else { value.im };
        assert!(
            (component - expected).abs() <= ulp(expected),
            "{order}: {value:?}"
        );
    }
    let half_line32 = Complex {
        re: 0.5_f32,
        im: 13.0,
    };
    let narrowed = ComplexPolygammaFunction::polygamma_order(half_line32, 3);
    assert_eq!(narrowed.re.to_bits(), (-2.617_606e-33_f32).to_bits());
    let max_order = cpoly(i64::MAX, 0.5, 2.697_902_912_735_490_6e18);
    assert!(
        same64(max_order.re, -f64::from_bits(0x7392_4d6c_f20e_45cc)),
        "{max_order:?}"
    );
    assert!(same64(cpoly(2999, 0.5, 1050.0).re, -0.0));

    // The nearest pole is exactly on an axis. The other coordinate's sign
    // follows from summing the remaining terms in Arb with an integral tail bound.
    let d = 1.0 / 1024.0;
    let inf = f64::INFINITY;
    for (order, x, expected) in [
        (323, -1.0 - d, Complex { re: -inf, im: -inf }),
        (323, -1.0 + d, Complex { re: -inf, im: inf }),
        (325, -1.0 - d, Complex { re: inf, im: -inf }),
        (16_387, -1.0 - d, Complex { re: -inf, im: inf }),
    ] {
        let value = cpoly(order, x, d);
        assert_eq!(value, expected, "{order}: {x}");
        let conjugate = cpoly(order, x, -d);
        assert!(same64(conjugate.re, expected.re) && same64(conjugate.im, -expected.im));
    }
}

#[test]
fn huge_order_fourier_dominance() {
    // Huge order where the leading Fourier harmonic's binary exponent exceeds i64::MAX
    // and dominates the reflected term: real part comes from reflection (+inf),
    // imaginary part comes from the Fourier harmonic (+inf).
    let huge_fourier = cpoly(9_000_000_000_000_000_000, -2.95e18, 1.16e18);
    assert_eq!(
        huge_fourier,
        Complex {
            re: f64::INFINITY,
            im: f64::INFINITY,
        },
        "{huge_fourier:?}"
    );
    let conjugate = cpoly(9_000_000_000_000_000_000, -2.95e18, -1.16e18);
    assert_eq!(
        conjugate,
        Complex {
            re: f64::INFINITY,
            im: f64::NEG_INFINITY,
        },
        "{conjugate:?}"
    );
}
