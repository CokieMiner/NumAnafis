//! Tests for the real Bessel kernels $J_{\nu}(x)$, $Y_{\nu}(x)$, $I_{\nu}(x)$,
//! and $K_{\nu}(x)$: order/argument symmetries, Wronskians and three-term
//! recurrences, half-integer closed forms, binary32 against binary64, special
//! values, and FLINT-certified hard-case references.

use core::f64::consts::PI;

use proptest::prelude::*;

use super::{
    BesselFunction,
    support::{CASES, any32, binade64, same64, ulp, within, within32},
};

const J: u8 = 0;
const Y: u8 = 1;
const I: u8 = 2;
const K: u8 = 3;

/// Certified reference values `(kind, x_bits, nu_bits, expected_bits)`
/// across every regime: hot $\nu \in \lbrace 0, 1\rbrace$, small $x$, dyadic
/// panels, roots, turning points, negative orders, near-integers, large $x$
/// up to `f64::MAX`, tiny $x$, subnormal $K$, and huge-order Laplace frontier.
const REFERENCES: [(u8, u64, u64, u64); 90] = [
    (
        J,
        0x3fe0_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3fee_07f1_d54c_3f34,
    ),
    (
        J,
        0x4000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3fcc_a873_fb24_cef8,
    ),
    (
        J,
        0x4003_3d15_2e97_1b40,
        0x0000_0000_0000_0000,
        0xbc91_9b79_21f0_3c8e,
    ),
    (
        J,
        0x4024_0000_0000_0000,
        0x0000_0000_0000_0000,
        0xbfcf_7ad2_b89e_1e54,
    ),
    (
        J,
        0x4050_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3fb7_b3fa_a267_777f,
    ),
    (
        J,
        0x426d_1a94_a200_0000,
        0x0000_0000_0000_0000,
        0x3e7b_4acb_8dde_304d,
    ),
    (
        J,
        0x7e37_e43c_8800_759c,
        0x0000_0000_0000_0000,
        0xa0c4_95b8_404e_b577,
    ),
    (
        J,
        0x3fe0_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x3fcf_02a7_1f48_70d7,
    ),
    (
        J,
        0x400e_a755_75af_6f09,
        0x3ff0_0000_0000_0000,
        0xbc91_b9c1_c3fb_286f,
    ),
    (
        J,
        0x4059_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0xbfb3_bfcc_3bf0_6394,
    ),
    (
        J,
        0x3ff8_0000_0000_0000,
        0x4004_0000_0000_0000,
        0x3fbf_dbb7_7570_b911,
    ),
    (
        J,
        0x4018_0000_0000_0000,
        0x4024_0000_0000_0000,
        0x3f7c_8643_6a82_ddaf,
    ),
    (
        J,
        0x402e_0000_0000_0000,
        0x402e_0000_0000_0000,
        0x3fc7_350b_d3a2_a843,
    ),
    (
        J,
        0x4049_0000_0000_0000,
        0x403e_4000_0000_0000,
        0x3f95_01d2_1fae_6f52,
    ),
    (
        J,
        0x4059_0000_0000_0000,
        0x4049_0000_0000_0000,
        0xbfa3_d044_cf16_4779,
    ),
    (
        J,
        0x4072_c000_0000_0000,
        0x4070_0800_0000_0000,
        0xbfa7_a029_cadf_5b88,
    ),
    (
        J,
        0x412e_8480_0000_0000,
        0x4082_c000_0000_0000,
        0x3f3d_dcc7_f4b7_aa15,
    ),
    (
        Y,
        0x412e_8480_0000_0000,
        0x4082_c000_0000_0000,
        0xbf45_7650_1002_1b41,
    ),
    (
        J,
        0x412e_8480_0000_0000,
        0x408f_4000_0000_0000,
        0x3f44_ecad_322b_e743,
    ),
    (
        Y,
        0x412e_8480_0000_0000,
        0x408f_4000_0000_0000,
        0xbf3f_5a00_3bf8_3854,
    ),
    (
        J,
        0x4197_d784_0000_0000,
        0x408f_4000_0000_0000,
        0x3f00_9df9_5ba7_25bf,
    ),
    (
        Y,
        0x4197_d784_0000_0000,
        0x408f_4000_0000_0000,
        0x3f13_31ee_b370_e6f1,
    ),
    (
        J,
        0x4080_0000_0000_0000,
        0x4080_0000_0000_0000,
        0x3fac_a0a8_d533_cbb6,
    ),
    (
        J,
        0x400c_0000_0000_0000,
        0xc004_0000_0000_0000,
        0x3fc6_302d_ed3a_4836,
    ),
    (
        J,
        0x4020_0000_0000_0000,
        0xc049_4000_0000_0000,
        0x46c2_5dcf_cc25_0221,
    ),
    (
        J,
        0x4028_0000_0000_0000,
        0xc00a_0000_0000_0000,
        0xbfbe_46c5_430d_0083,
    ),
    (
        J,
        0x4014_0000_0000_0000,
        0x3ff0_0000_0000_1198,
        0xbfd4_f70e_7cb3_9bc4,
    ),
    (
        J,
        0x3ddb_7cdf_d9d7_bdbb,
        0x3fd0_0000_0000_0000,
        0x3f68_087e_ed20_b66a,
    ),
    (
        J,
        0x2b2b_ff2e_e48e_0530,
        0x3ff0_0000_0000_0000,
        0x2b1b_ff2e_e48e_0530,
    ),
    (
        Y,
        0x3fe0_0000_0000_0000,
        0x0000_0000_0000_0000,
        0xbfdc_72fe_b3b7_b8a2,
    ),
    (
        Y,
        0x3fec_982e_b8d4_17ea,
        0x0000_0000_0000_0000,
        0xbc7a_f74b_fa0f_1304,
    ),
    (
        Y,
        0x4000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3fe0_54ff_5cd6_8c8d,
    ),
    (
        Y,
        0x4050_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3fa2_fa75_9847_4f17,
    ),
    (
        Y,
        0x426d_1a94_a200_0000,
        0x0000_0000_0000_0000,
        0xbeaa_8de7_9d39_d6d9,
    ),
    (
        Y,
        0x7e37_e43c_8800_759c,
        0x0000_0000_0000_0000,
        0xa09c_a97b_6c94_53b7,
    ),
    (
        Y,
        0x3fe0_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0xbff7_8b26_a2b7_c4df,
    ),
    (
        Y,
        0x4001_93be_d4df_f243,
        0x3ff0_0000_0000_0000,
        0x3c7c_f9f8_d5e1_a475,
    ),
    (
        Y,
        0x1668_7e92_154e_f7ac,
        0x3ff0_0000_0000_0000,
        0xe96a_9d3a_7607_47a9,
    ),
    (
        Y,
        0x3ff8_0000_0000_0000,
        0x4004_0000_0000_0000,
        0xbff5_0a64_73ba_95c1,
    ),
    (
        Y,
        0x4018_0000_0000_0000,
        0x4024_0000_0000_0000,
        0xc017_112a_6904_aa9e,
    ),
    (
        Y,
        0x402e_0000_0000_0000,
        0x402e_0000_0000_0000,
        0xbfd4_1cbf_321f_dcdd,
    ),
    (
        Y,
        0x4049_0000_0000_0000,
        0x403e_4000_0000_0000,
        0xbfbf_ef95_62fa_fdbe,
    ),
    (
        Y,
        0x4080_0000_0000_0000,
        0x4080_0000_0000_0000,
        0xbfb8_cad8_916d_eb42,
    ),
    (
        Y,
        0x400c_0000_0000_0000,
        0xc004_0000_0000_0000,
        0x3fdd_239b_661e_9773,
    ),
    (
        Y,
        0x4020_0000_0000_0000,
        0xc049_4000_0000_0000,
        0x38a6_c76c_bf60_d1bd,
    ),
    (
        Y,
        0x4028_0000_0000_0000,
        0xc00a_0000_0000_0000,
        0xbfc9_eeed_aeec_eae6,
    ),
    (
        Y,
        0x4014_0000_0000_0000,
        0x3ff0_0000_0000_1198,
        0x3fc2_ed2d_f293_54b9,
    ),
    (
        Y,
        0x3fff_ffff_ffff_fffe,
        0xbd71_9799_812d_ea11,
        0x3fe0_54ff_5cd6_98ec,
    ),
    (
        I,
        0x3fe0_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3ff1_0407_2392_c800,
    ),
    (
        I,
        0x4010_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x4026_9a95_839c_bd73,
    ),
    (
        I,
        0x4050_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x4570_1b46_3374_7590,
    ),
    (
        I,
        0x4085_e000_0000_0000,
        0x0000_0000_0000_0000,
        0x7eac_8cde_eadb_5df0,
    ),
    (
        I,
        0x3fe0_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x3fd0_8157_1dde_a056,
    ),
    (
        I,
        0x4010_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x4023_84d8_9ddb_3976,
    ),
    (
        I,
        0x4050_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x456f_f5dd_d8cc_b0a7,
    ),
    (
        I,
        0x4085_e000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x7eac_87a5_f5ce_b9df,
    ),
    (
        I,
        0x3ff8_0000_0000_0000,
        0x4004_0000_0000_0000,
        0x3fc5_f905_69a1_c969,
    ),
    (
        I,
        0x4034_0000_0000_0000,
        0x4024_8000_0000_0000,
        0x4147_da2c_2b14_85be,
    ),
    (
        I,
        0x4054_0000_0000_0000,
        0x4049_0000_0000_0000,
        0x457e_7705_cfdb_9777,
    ),
    (
        I,
        0x407f_4000_0000_0000,
        0x4079_0800_0000_0000,
        0x5ed5_e5ce_a2c8_8285,
    ),
    (
        I,
        0x3ff8_0000_0000_0000,
        0xc004_0000_0000_0000,
        0x3fe9_a66f_205b_be25,
    ),
    (
        I,
        0x4008_0000_0000_0000,
        0xbfe0_0000_0000_0000,
        0x4012_8d10_5ea3_244b,
    ),
    (
        I,
        0x4024_0000_0000_0000,
        0xc00e_0000_0000_0000,
        0x4095_29ae_091d_cd8a,
    ),
    (
        I,
        0x3ddb_7cdf_d9d7_bdbb,
        0xbd71_9799_812d_ea11,
        0x3ff0_0000_0001_971d,
    ),
    (
        I,
        0x40f0_2e25_70a3_d70a,
        0x40f8_6a00_0000_0000,
        0x3f52_ce1d_0152_9891,
    ),
    (
        I,
        0x4134_39ae_cccc_cccd,
        0x413e_8480_0000_0000,
        0x3f2f_794e_7bd1_0ae1,
    ),
    (
        K,
        0x3fe0_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3fed_94d7_4dd7_16b0,
    ),
    (
        K,
        0x4000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3fbd_2826_1aac_8d58,
    ),
    (
        K,
        0x4050_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x39ff_ca0f_923b_db0d,
    ),
    (
        K,
        0x4086_5800_0000_0000,
        0x0000_0000_0000_0000,
        0x0000_0042_9bdd_e642,
    ),
    (
        K,
        0x4087_2000_0000_0000,
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0004,
    ),
    (
        K,
        0x3fe0_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x3ffa_80c8_6762_9ee1,
    ),
    (
        K,
        0x4000_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x3fc1_e720_0e1d_3482,
    ),
    (
        K,
        0x4050_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x3a00_04b2_8ac6_efb9,
    ),
    (
        K,
        0x4087_2000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x0000_0000_0000_0004,
    ),
    (
        K,
        0x1668_7e92_154e_f7ac,
        0x3ff0_0000_0000_0000,
        0x6974_e718_d7d7_625a,
    ),
    (
        K,
        0x3ff8_0000_0000_0000,
        0x4004_0000_0000_0000,
        0x3fef_a997_042b_5172,
    ),
    (
        K,
        0x3fff_ffff_ffff_fffe,
        0xbd71_9799_812d_ea11,
        0x3fbd_2826_1aac_8d5c,
    ),
    (
        K,
        0x4034_0000_0000_0000,
        0x4024_8000_0000_0000,
        0x3e3e_9076_71e4_c92d,
    ),
    (
        K,
        0x4054_0000_0000_0000,
        0x4049_0000_0000_0000,
        0x39e6_cd72_40a1_83f5,
    ),
    (
        K,
        0x407f_4000_0000_0000,
        0x4079_0800_0000_0000,
        0x2062_afda_547a_032e,
    ),
    (
        K,
        0x40f0_2e25_70a3_d70a,
        0x40f8_6a00_0000_0000,
        0x3f6d_bf26_f6ca_82fc,
    ),
    (
        K,
        0x4134_39ae_cccc_cccd,
        0x413e_8480_0000_0000,
        0x3f4c_6fe4_9421_000b,
    ),
    (
        J,
        0x7fef_ffff_ffff_ffff,
        0x0000_0000_0000_0000,
        0x9fe1_f6d9_ce52_9e67,
    ),
    (
        J,
        0x7fef_ffff_ffff_ffff,
        0x3ff0_0000_0000_0000,
        0x1fe2_24b7_b086_d598,
    ),
    (
        J,
        0x7fef_ffff_ffff_ffff,
        0x4004_0000_0000_0000,
        0x9f70_3761_fcb0_c393,
    ),
    (
        J,
        0x7fef_ffff_ffff_ffff,
        0x4059_0000_0000_0000,
        0x9fe1_f6d9_ce52_9e67,
    ),
    (
        Y,
        0x7fef_ffff_ffff_ffff,
        0x0000_0000_0000_0000,
        0x1fe2_24b7_b086_d598,
    ),
    (
        Y,
        0x7fef_ffff_ffff_ffff,
        0x4004_0000_0000_0000,
        0x9fe9_8830_9a75_91fc,
    ),
    (
        K,
        0x0171_24e6_3593_f5e1,
        0x3fe0_0000_0000_0000,
        0x5f33_5f51_b17d_0cb0,
    ),
];

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 6))]

    /// Symmetries: $K_{-\nu}(x) = K_{\nu}(x)$ identically, integer reflections
    /// $J_{-n} = (-1)^{n}J_{n}$, $Y_{-n} = (-1)^{n}Y_{n}$, $I_{-n} = I_{n}$,
    /// and argument parity $J_{n}(-x) = (-1)^{n}J_{n}(x)$,
    /// $I_{n}(-x) = (-1)^{n}I_{n}(x)$.
    #[test]
    fn symmetries_hold_across_orders_and_arguments(
        x_raw in binade64(-10..10),
        nu_raw in binade64(-10..9),
        n in 0_u32..=120,
    ) {
        let x = x_raw.abs().max(f64::MIN_POSITIVE);
        let nu = nu_raw.clamp(-512.0, 512.0);
        prop_assert!(same64(x.bessel_k(nu), x.bessel_k(-nu)));

        let nf = f64::from(n);
        let odd = (n & 1) == 1;
        let jp = x.bessel_j(nf);
        let jn = x.bessel_j(-nf);
        let jnegx = (-x).bessel_j(nf);
        let j_exp = if odd { -jp } else { jp };
        prop_assert!(same64(jn, j_exp));
        prop_assert!(same64(jnegx, j_exp));

        let yp = x.bessel_y(nf);
        let yn = x.bessel_y(-nf);
        let y_exp = if odd { -yp } else { yp };
        prop_assert!(same64(yn, y_exp));

        let ip = x.bessel_i(nf);
        let ineg = x.bessel_i(-nf);
        let inegx = (-x).bessel_i(nf);
        let i_exp_x = if odd { -ip } else { ip };
        prop_assert!(same64(ineg, ip));
        prop_assert!(same64(inegx, i_exp_x));
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 7))]

    /// Wronskians $J_{\nu}Y_{\nu + 1} - J_{\nu + 1}Y_{\nu} = -2/(\pi x)$ and
    /// $I_{\nu}K_{\nu + 1} + I_{\nu + 1}K_{\nu} = 1/x$, and three-term
    /// recurrences across continuous real orders.
    #[test]
    fn wronskians_and_recurrences_hold_across_continuous_orders(
        x in 0.25_f64..120.0,
        nu_scaled in -2048_i32..=2048,
    ) {
        let nu = f64::from(nu_scaled) * 0.031_25;
        let j0 = x.bessel_j(nu);
        let j1 = x.bessel_j(nu + 1.0);
        let y0 = x.bessel_y(nu);
        let y1 = x.bessel_y(nu + 1.0);
        if j0.is_finite() && j1.is_finite() && y0.is_finite() && y1.is_finite() {
            let w_jy = j0.mul_add(y1, -(j1 * y0));
            let target = -2.0 / (PI * x);
            let scale = (j0 * y1).abs().max((j1 * y0).abs()).max(target.abs());
            if scale.is_finite() && scale > 0.0 {
                prop_assert!(
                    (w_jy - target).abs() <= 32.0 * ulp(scale),
                    "J/Y Wronskian at x={x:e}, nu={nu:e}: {w_jy:e} vs {target:e}"
                );
            }
            let jm = x.bessel_j(nu - 1.0);
            if jm.is_finite() {
                let lhs = jm + j1;
                let rhs = (2.0 * nu / x) * j0;
                let s = jm.abs().max(j1.abs()).max(rhs.abs());
                if s.is_finite() && s > 0.0 {
                    prop_assert!((lhs - rhs).abs() <= 32.0 * ulp(s));
                }
            }
        }

        let i0 = x.bessel_i(nu);
        let i1 = x.bessel_i(nu + 1.0);
        let k0 = x.bessel_k(nu);
        let k1 = x.bessel_k(nu + 1.0);
        if i0.is_finite() && i1.is_finite() && k0.is_finite() && k1.is_finite() {
            let w_ik = i0.mul_add(k1, i1 * k0);
            let target = 1.0 / x;
            let scale = (i0 * k1).abs().max((i1 * k0).abs()).max(target);
            if scale.is_finite() && scale > 0.0 {
                prop_assert!(
                    (w_ik - target).abs() <= 32.0 * ulp(scale),
                    "I/K Wronskian at x={x:e}, nu={nu:e}: {w_ik:e} vs {target:e}"
                );
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 6))]

    /// Half-integer order $\nu = 1/2$ matches the elementary closed forms
    /// $\sqrt{2/(\pi x)}\sin x$, $-\sqrt{2/(\pi x)}\cos x$,
    /// $\sqrt{2/(\pi x)}\sinh x$, and $\sqrt{\pi/(2x)}e^{-x}$.
    #[test]
    fn half_integer_orders_match_elementary_closed_forms(x in 0.01_f64..200.0) {
        let amp = (2.0 / (PI * x)).sqrt();
        let j_ref = amp * x.sin();
        let y_ref = -amp * x.cos();
        prop_assert!(within(x.bessel_j(0.5), j_ref, 4.0));
        prop_assert!(within(x.bessel_y(0.5), y_ref, 4.0));
        prop_assert!(within(x.bessel_j(-0.5), -y_ref, 4.0));
        prop_assert!(within(x.bessel_y(-0.5), j_ref, 4.0));
        let i_ref = amp * x.sinh();
        let k_ref = (0.5 * PI / x).sqrt() * (-x).exp();
        prop_assert!(within(x.bessel_i(0.5), i_ref, 4.0));
        prop_assert!(within(x.bessel_k(0.5), k_ref, 4.0));
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 4))]

    /// Binary32 matches the widened binary64 kernel rounded once across all
    /// four Bessel functions and arbitrary bit patterns.
    #[test]
    fn binary32_matches_binary64(x in any32(), nu in any32()) {
        for (got, expected) in [
            (x.bessel_j(nu), f64::from(x).bessel_j(f64::from(nu))),
            (x.bessel_y(nu), f64::from(x).bessel_y(f64::from(nu))),
            (x.bessel_i(nu), f64::from(x).bessel_i(f64::from(nu))),
            (x.bessel_k(nu), f64::from(x).bessel_k(f64::from(nu))),
        ] {
            if expected.is_finite() && expected.abs() < f64::from_bits(0x47ef_ffff_f000_0000) {
                prop_assert!(within32(got, expected, 1.0));
            } else if expected.is_nan() {
                prop_assert!(got.is_nan());
            } else {
                let inf = if expected.is_sign_negative() {
                    f32::NEG_INFINITY
                } else {
                    f32::INFINITY
                };
                prop_assert_eq!(got.to_bits(), inf.to_bits());
            }
        }
    }
}

/// Special values: NaN, infinities, $x = \pm 0$ (including signed zero
/// preservation for odd integer orders and $Y_{-(k + 1/2)}(\pm 0) = +0$),
/// negative arguments, and overflow/underflow boundaries.
#[test]
fn special_values_follow_the_bessel_contract() {
    for (kind, x, nu, expected) in [
        (J, f64::NAN, 0.0, f64::NAN),
        (J, 1.0, f64::NAN, f64::NAN),
        (J, 1.0, f64::INFINITY, f64::NAN),
        (J, 0.0, 0.0, 1.0),
        (J, -0.0, 0.0, 1.0),
        (J, 0.0, 1.0, 0.0),
        (J, -0.0, 1.0, -0.0),
        (J, -0.0, -1.0, 0.0),
        (J, 0.0, -1.0, -0.0),
        (J, 0.0, 2.5, 0.0),
        (J, 0.0, -0.5, f64::INFINITY),
        (J, 0.0, -1.5, f64::NEG_INFINITY),
        (J, f64::INFINITY, 2.5, 0.0),
        (J, f64::NEG_INFINITY, 2.0, 0.0),
        (J, f64::NEG_INFINITY, 2.5, f64::NAN),
        (J, -2.0, 2.5, f64::NAN),
        (Y, f64::NAN, 0.0, f64::NAN),
        (Y, -1.0, 0.0, f64::NAN),
        (Y, 0.0, 0.0, f64::NEG_INFINITY),
        (Y, 0.0, 2.5, f64::NEG_INFINITY),
        (Y, 0.0, -0.5, 0.0),
        (Y, 0.0, -2.5, 0.0),
        (Y, 0.0, -1.0, f64::INFINITY),
        (Y, 0.0, -2.0, f64::NEG_INFINITY),
        (Y, f64::INFINITY, 3.0, 0.0),
        (I, 0.0, 0.0, 1.0),
        (I, -0.0, 1.0, -0.0),
        (I, -0.0, -1.0, -0.0),
        (I, 0.0, -0.5, f64::INFINITY),
        (I, 0.0, -1.5, f64::NEG_INFINITY),
        (I, f64::INFINITY, 2.5, f64::INFINITY),
        (I, f64::NEG_INFINITY, 3.0, f64::NEG_INFINITY),
        (I, f64::NEG_INFINITY, 4.0, f64::INFINITY),
        (I, f64::NEG_INFINITY, 2.5, f64::NAN),
        (I, -2.0, 2.5, f64::NAN),
        (I, 720.0, 0.0, f64::INFINITY),
        (I, 1400.0, 1400.0, f64::INFINITY),
        (K, -1.0, 0.0, f64::NAN),
        (K, 0.0, 0.0, f64::INFINITY),
        (K, 0.0, -3.5, f64::INFINITY),
        (K, f64::INFINITY, 5.0, 0.0),
        (K, 750.0, 0.0, 0.0),
    ] {
        let got = match kind {
            J => x.bessel_j(nu),
            Y => x.bessel_y(nu),
            I => x.bessel_i(nu),
            _ => x.bessel_k(nu),
        };
        assert!(
            same64(got, expected),
            "kind={kind} ({x:e}, {nu:e}) = {got:e} ({:#018x}), expected {expected:e} ({:#018x})",
            got.to_bits(),
            expected.to_bits()
        );
    }
}

/// Hard-case reference values certified in FLINT across every regime of all
/// four Bessel kernels, checked within $0.5 + 2^{-7}$ ULP.
#[test]
fn certified_hard_cases_match_flint_references() {
    for (kind, x_bits, nu_bits, expected_bits) in REFERENCES {
        let x = f64::from_bits(x_bits);
        let nu = f64::from_bits(nu_bits);
        let expected = f64::from_bits(expected_bits);
        let got = match kind {
            J => x.bessel_j(nu),
            Y => x.bessel_y(nu),
            I => x.bessel_i(nu),
            _ => x.bessel_k(nu),
        };
        let ok = if expected.is_finite() {
            within(got, expected, 1.0 / 128.0)
        } else {
            same64(got, expected)
        };
        assert!(
            ok,
            "kind={kind} ({x:e}, {nu:e}) = {got:e} ({:#018x}) vs {expected:e} ({:#018x})",
            got.to_bits(),
            expected_bits
        );
    }
}
