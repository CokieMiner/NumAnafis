//! Complex Riemann zeta derivative $\zeta^{(n)}(z)$: conjugation symmetry,
//! real-axis and order-zero consistency, binary32 against binary64, special
//! values, Arb-certified values across every kernel regime, and hard cases.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    ComplexZetaDerivFunction, ComplexZetaFunction, ZetaDerivFunction,
    support::{CASES, any32, any64, same32, same64, within, within32},
};

/// Reference complex values $\zeta^{(n)}(x + iy)$ spanning Stieltjes
/// fast/`Wide`, pole-only disk, fast/cold/peak RHP Dirichlet, critical-strip
/// Saddle-Radius Cauchy ($y \le 256$ and $y > 256$), Shifted Differentiated
/// Riemann–Siegel, LHP merged jet ($H_{-}$ and paired $H_{-} - e^{i\pi z}H_{+}$),
/// and tiny-$y$ real-axis linearization.
#[rustfmt::skip]
const KNOWN: [(f64, f64, u64, f64, f64); 82] = [
    // Stieltjes fast + wide
    (1.5, 0.5, 1, f64::from_bits(0x3fb1_60bb_b3cb_2056), f64::from_bits(0x3fff_ea72_d32a_5a99)),
    (1.5, 0.5, 5, f64::from_bits(0xbf4d_720f_4e42_6460), f64::from_bits(0xc08e_0000_0142_8be7)),
    (1.5, 0.5, 15, f64::from_bits(0xc2f3_0777_7580_0000), f64::from_bits(0xbf18_a90b_efde_0da6)),
    (1.5, 0.5, 26, f64::from_bits(0xc644_d984_9ea3_7eeb), f64::from_bits(0xc644_d984_9ea3_7eeb)),
    (0.25, 0.75, 1, f64::from_bits(0x3fb4_9869_d98b_8e71), f64::from_bits(0xbfec_a125_d8f3_8f6a)),
    (0.25, 0.75, 12, f64::from_bits(0x41a2_c712_74aa_6099), f64::from_bits(0x41a2_c712_74aa_5e40)),
    (1.0, 1.0e-8, 1, f64::from_bits(0x4341_c379_37e0_8000), f64::from_bits(0xbdda_a2fc_a480_2282)),
    (0.999_999, 1.0e-6, 3, f64::from_bits(0x44f3_da32_9b5e_4eee), f64::from_bits(0xc2d3_9d68_663f_2c28)),
    // Pole-only disk (finite and overflow)
    (1.0001, 0.0001, 25, f64::from_bits(0x577c_3194_0475_bee1), f64::from_bits(0x59f1_e6de_9504_605e)),
    (1.05, 0.05, 100, f64::from_bits(0xf8d3_6c6a_2240_1903), f64::from_bits(0x78d3_6c6a_2240_1737)),
    (1.001, 0.002, 100, f64::INFINITY, f64::INFINITY),
    // Fast & cold RHP Dirichlet
    (25.0, 10.0, 1, f64::from_bits(0xbe51_ae40_21e2_26af), f64::from_bits(0x3e4a_c899_9b68_7234)),
    (35.0, 20.0, 10, f64::from_bits(0x3d4c_639d_9790_216d), f64::from_bits(0xbd69_3c5d_c181_8bba)),
    (50.0, 5.0, 35, f64::from_bits(0x3ba5_192f_1fd6_7651), f64::from_bits(0xbb8d_b1d1_3f2b_27db)),
    (100.0, 1.0e10, 10, f64::from_bits(0x3921_733c_7ce1_c6f8), f64::from_bits(0x395a_1fd7_5021_b400)),
    (100.0, 1.0e100, 1, f64::from_bits(0x399c_546d_b7eb_e1a1), f64::from_bits(0x39a1_1194_608b_7491)),
    (200.0, 123.45, 100, f64::from_bits(0xb019_9941_0521_f98d), f64::from_bits(0x3017_a86c_61ac_11f9)),
    (600.0, 50.0, 1500, f64::from_bits(0xb44c_56ca_ac95_a775), f64::from_bits(0x348c_c611_a1fb_efe6)),
    (514.0, 1.0e-6, 2000, f64::INFINITY, -1.468_698_610_013_231_2e307),
    (500.0, f64::from_bits(1), 2000, f64::INFINITY, -82_868_591_361_140.86),
    // Shifted high-order peaks, including a tiny height and n/x near 8.8
    (18_100.0, 0.001, 50_000, f64::INFINITY, f64::NEG_INFINITY),
    (17_500.0, 1.0e-30, 50_000, f64::INFINITY, f64::NEG_INFINITY),
    (5_682.0, 0.125, 50_000, f64::INFINITY, f64::NEG_INFINITY),
    (100_000.0, 1.0, 500_000, f64::INFINITY, f64::INFINITY),
    (f64::from_bits(0x4389_9999_9999_999a), 1.0, 1 << 60, f64::INFINITY, f64::INFINITY),
    (18_110.0, 1.0e-30, 50_000, f64::INFINITY, -1.266_718_145_459_904_4e308),
    (183_675.0, 0.001, 500_000, f64::INFINITY, -1.683_099_596_714_618_5e307),
    (183_420.0, f64::from_bits(1), 500_000, f64::INFINITY, -6.655_275_878_693_141e286),
    (183_350.0, f64::from_bits(1), 500_000, f64::INFINITY, f64::NEG_INFINITY),
    (18_393.0, 123.45, 50_000, f64::from_bits(0x4004_dc76_2613_afe9), f64::from_bits(0xc022_ca43_b368_3e2e)),
    (367_879.0, 1.0e10, 1_000_000, f64::from_bits(0xbf65_b92f_c6ff_261c), f64::from_bits(0xbf43_e4d2_125c_f251)),
    // Critical strip Saddle-Radius Cauchy (y <= 256)
    (0.5, 14.134_725_141_734_695, 1, f64::from_bits(0x3fe9_10c3_d8b1_45d5), f64::from_bits(0x3fbf_ec53_fa95_cd15)),
    (0.5, 14.134_725_141_734_695, 5, f64::from_bits(0x3fc8_b307_2c59_e82d), f64::from_bits(0x3fdd_8580_09a7_a384)),
    (0.5, 14.134_725_141_734_695, 10, f64::from_bits(0x3fe7_82c8_9635_f436), f64::from_bits(0xbfc4_edd3_544c_f37f)),
    (0.5, 14.134_725_141_734_695, 35, f64::from_bits(0x40bf_d8ec_0095_374f), f64::from_bits(0x40b8_5640_3690_fe95)),
    (0.5, 14.134_725_141_734_695, 100, f64::from_bits(0x4886_3201_2e50_79a7), f64::from_bits(0x4898_37e7_4384_0527)),
    (2.0, 3.0, 1, f64::from_bits(0x3fc1_efc4_3360_d4a4), f64::from_bits(0x3f96_07f1_9e5f_588b)),
    (2.0, 3.0, 10, f64::from_bits(0x4011_c61e_9793_3428), f64::from_bits(0xc025_28cd_7970_ef1f)),
    (2.0, 3.0, 35, f64::from_bits(0xc473_6763_aad6_58f9), f64::from_bits(0x447d_2415_27d1_e600)),
    (2.0, 3.0, 100, f64::from_bits(0x563c_62b1_9640_816c), f64::from_bits(0xd62e_4662_7d68_8622)),
    (0.5, 200.0, 1, f64::from_bits(0xc019_b924_c53b_e8d1), f64::from_bits(0x401e_c725_e447_cd6f)),
    (0.5, 200.0, 20, f64::from_bits(0x4218_3797_bad3_eb27), f64::from_bits(0xc229_c754_ed00_2b53)),
    (10.0, 100.0, 35, f64::from_bits(0xc0c6_9a95_c41b_55aa), f64::from_bits(0xc06c_639e_f7bb_6933)),
    (-2.0, 5.0, 1, f64::from_bits(0x3fd1_ebbe_e358_3019), f64::from_bits(0xbfb2_dca7_3fef_9e75)),
    (-2.0, 5.0, 10, f64::from_bits(0xbfa2_41c5_ea23_e54f), f64::from_bits(0xbf94_0273_f27f_bdcd)),
    (-2.0, 5.0, 35, f64::from_bits(0xc280_c48c_5b18_3f09), f64::from_bits(0x4277_378b_e4aa_3234)),
    // Cauchy at y > 256 outside (-6, 7)
    (10.0, 1000.0, 1, f64::from_bits(0x3f31_aad3_5c71_84e3), f64::from_bits(0x3f43_ad2f_c4a3_43bd)),
    (10.0, 1000.0, 10, f64::from_bits(0x3ee1_0599_069d_18f0), f64::from_bits(0x3ef5_5ff7_d0bf_57c7)),
    (-10.0, 1000.0, 1, f64::from_bits(0x44db_9da1_cf13_310a), f64::from_bits(0xc4d6_012c_928c_d30f)),
    (-10.0, 1000.0, 10, f64::from_bits(0xc62d_9c2b_14e4_c719), f64::from_bits(0x4626_a2a5_cc17_725c)),
    // Shifted Differentiated Riemann-Siegel (-6 < x < 7, 256 < y <= 2^28)
    (0.5, 300.0, 1, f64::from_bits(0x4005_6e3c_38c3_ffbc), f64::from_bits(0xc010_03fd_5052_5ed5)),
    (0.5, 300.0, 35, f64::from_bits(0x441c_4fe3_f6ee_9196), f64::from_bits(0xc432_1fda_07bd_7435)),
    (0.5, 300.0, 150, f64::from_bits(0xd228_c377_6ac1_83ae), f64::from_bits(0xd23a_e958_7281_1b36)),
    (0.5, 1000.0, 1, f64::from_bits(0x400c_5fed_72a1_32b4), f64::from_bits(0xc010_4187_02af_7712)),
    (0.5, 1000.0, 35, f64::from_bits(0x4507_d536_c9fc_073e), f64::from_bits(0xc504_385a_62d5_89b6)),
    (0.5, 1000.0, 200, f64::from_bits(0xdd35_49d8_0c78_ca1a), f64::from_bits(0xdced_8a08_02b3_98c9)),
    (0.5, 100_000.0, 1, f64::from_bits(0x4025_88af_3f82_cf2c), f64::from_bits(0xc03e_ed53_556c_1dfa)),
    (0.5, 100_000.0, 35, f64::from_bits(0x4716_87e7_d937_ac56), f64::from_bits(0xc704_2a9b_097d_f837)),
    (-5.5, 1000.0, 1, f64::from_bits(0x42cc_7bfd_a10e_1e54), f64::from_bits(0xc2c8_23be_106a_9705)),
    (-5.5, 1000.0, 35, f64::from_bits(0x47c7_128a_1c90_3fea), f64::from_bits(0xc7c1_7534_7a2b_0248)),
    (6.5, 1000.0, 1, f64::from_bits(0x3f66_6217_fa89_c824), f64::from_bits(0x3f79_5468_dfc7_764e)),
    (6.5, 1000.0, 35, f64::from_bits(0x424b_1b9e_8d41_2415), f64::from_bits(0xc240_e41b_ca39_5bb9)),
    // LHP merged jet: single H_- (EM and direct Dirichlet), paired H_-/H_+, tiny y
    (-320.0, f64::from_bits(1), 1, f64::INFINITY, -1.571_729_432_227_348_6e86),
    (-10.0, 50.0, 1, f64::from_bits(0xc1c4_ad08_5c0e_4dc5), f64::from_bits(0x41f8_2bca_46bf_1c62)),
    (-10.0, 50.0, 35, f64::from_bits(0x4459_2337_df28_aefa), f64::from_bits(0x4454_653b_002c_db4f)),
    (-10.0, 50.0, 100, f64::from_bits(0x4998_0ccd_953a_6a75), f64::from_bits(0x4983_adff_ef5e_1d8b)),
    (-1.0, 200.0, 1, f64::from_bits(0xc076_aafd_2fcb_95c0), f64::from_bits(0x4087_075d_ec7a_ef05)),
    (-1.0, 200.0, 35, f64::from_bits(0xc447_1459_e50f_be66), f64::from_bits(0x444c_33e1_76d5_fe5c)),
    (-40.0, 50.0, 1, f64::from_bits(0xc7ed_8f47_d6e4_231f), f64::from_bits(0xc795_5170_af3c_be29)),
    (-40.0, 50.0, 20, f64::from_bits(0x4974_fe3e_2f2b_c0ea), f64::from_bits(0xc972_5c49_be82_ccfc)),
    (-40.0, 1.0e10, 1, f64::NEG_INFINITY, f64::NEG_INFINITY),
    (-40.0, 1.0e10, 10, f64::INFINITY, f64::INFINITY),
    (-100.0, 50.0, 1, f64::from_bits(0xd617_18f1_a263_99d4), f64::from_bits(0x5601_fd1c_4558_fba7)),
    (-100.0, 50.0, 35, f64::from_bits(0xd995_552f_2d4b_0cb2), f64::from_bits(0x598c_8224_8aa5_8701)),
    (-15.0, 5.0, 1, f64::from_bits(0x4075_edf1_91f4_7838), f64::from_bits(0xc06a_0059_93e3_f248)),
    (-15.0, 5.0, 10, f64::from_bits(0xc0da_5b2d_6319_acbf), f64::from_bits(0xc0d0_19b7_da7f_f6a0)),
    (-15.0, 5.0, 35, f64::from_bits(0xc230_b85e_f429_b187), f64::from_bits(0xc240_8ee5_5f45_bdb4)),
    (-20.0, 0.1, 1, f64::from_bits(0x4060_60ff_01c9_aa9e), f64::from_bits(0xc03f_626a_9a80_01b5)),
    (-20.0, 0.1, 10, f64::from_bits(0xc0e6_2c57_b5c4_7998), f64::from_bits(0xc091_be95_1b1c_a926)),
    (-20.0, 1.0e-20, 1, f64::from_bits(0x4060_88fd_ee7a_5b36), f64::from_bits(0xbc4c_dbbf_c1d0_eb71)),
    (-20.0, 1.0e-20, 10, f64::from_bits(0xc0e5_ae78_b8f0_f356), f64::from_bits(0xbca1_968c_6975_0490)),
    (-3.5, 1.0e-20, 1, f64::from_bits(0x3f82_bf71_c14a_2141), f64::from_bits(0xbb35_9c12_323d_b40f)),
];

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 6))]

    #[test]
    fn symmetries(
        x in any64().prop_filter("moderate x", |v| v.is_finite() && v.abs() <= 128.0),
        y in any64().prop_filter("moderate y", |v| v.is_finite() && v.abs() <= 128.0),
        order in 0_i64..=35,
    ) {
        let z = Complex { re: x, im: y };
        let conj_z = Complex { re: x, im: -y };
        let w = z.zeta_deriv_order(order);
        let cw = conj_z.zeta_deriv_order(order);
        prop_assert!(same64(w.re, cw.re) && same64(w.im, -cw.im));

        // Order 0 matches ComplexZetaFunction::zeta bit for bit.
        let z0 = z.zeta_deriv_order(0);
        let zz = z.zeta();
        prop_assert!(same64(z0.re, zz.re) && same64(z0.im, zz.im));

        // Real axis agrees with real zeta_deriv bit for bit.
        let on_pos = Complex { re: x, im: 0.0 }.zeta_deriv_order(order);
        let on_neg = Complex { re: x, im: -0.0 }.zeta_deriv_order(order);
        let real_val = x.zeta_deriv_order(order);
        prop_assert!(same64(on_pos.re, real_val));
        prop_assert!(same64(on_neg.re, real_val));
        if real_val.is_nan() {
            prop_assert!(on_pos.im.is_nan() && on_neg.im.is_nan());
        } else {
            prop_assert!(same64(on_pos.im, 0.0) && same64(on_neg.im, -0.0));
        }
    }

    #[test]
    fn binary32_matches_binary64(
        x in any32().prop_filter("moderate x32", |v| v.is_finite() && v.abs() <= 64.0),
        y in any32().prop_filter("moderate y32", |v| v.is_finite() && v.abs() <= 64.0),
        order in 0_i64..=35,
    ) {
        let z32 = Complex { re: x, im: y };
        let got = z32.zeta_deriv_order(order);
        let ref64 = Complex { re: f64::from(x), im: f64::from(y) }.zeta_deriv_order(order);
        let scale = ref64.re.abs().max(ref64.im.abs());
        // Binary64 may reject by a documented gate where binary32 returns a
        // certified finite value (verified against Arb by the ULP checker).
        let check = |g: f32, r: f64| -> bool {
            if r.is_nan() {
                true
            } else if g.is_nan() {
                false
            } else if r.is_infinite() || r.abs() >= f64::from(f32::MAX) {
                g.is_infinite() && g.is_sign_positive() == r.is_sign_positive()
            } else {
                within32(g, r, 1.0)
                    || (scale.is_finite()
                        && (f64::from(g) - r).abs()
                            <= 3.0 * f64::from(f32::EPSILON) * scale.max(f64::from(f32::MIN_POSITIVE)))
            }
        };
        prop_assert!(
            check(got.re, ref64.re) && check(got.im, ref64.im),
            "z=({x}, {y}), n={order}: got={got:?}, ref64={ref64:?}"
        );
    }
}

#[test]
fn special_values() {
    let nan_z = Complex {
        re: f64::NAN,
        im: 1.0,
    }
    .zeta_deriv_order(1);
    assert!(nan_z.re.is_nan() && nan_z.im.is_nan());

    let neg_ord = Complex {
        re: 2.0_f64,
        im: 3.0,
    }
    .zeta_deriv_order(-1);
    assert!(neg_ord.re.is_nan() && neg_ord.im.is_nan());

    let pole_odd = Complex {
        re: 1.0_f64,
        im: 0.0,
    }
    .zeta_deriv_order(1);
    assert!(same64(pole_odd.re, f64::NEG_INFINITY) && same64(pole_odd.im, 0.0));

    let pole_even = Complex {
        re: 1.0_f64,
        im: 0.0,
    }
    .zeta_deriv_order(2);
    assert!(pole_even.re.is_nan() && pole_even.im.is_nan());

    // +inf + i*y -> ((-1)^n * 0.0, 0.0 * sgn(y)) for n >= 1.
    let inf_odd = Complex {
        re: f64::INFINITY,
        im: 3.0,
    }
    .zeta_deriv_order(1);
    assert!(same64(inf_odd.re, -0.0) && same64(inf_odd.im, 0.0));
    let inf_even = Complex {
        re: f64::INFINITY,
        im: 3.0,
    }
    .zeta_deriv_order(2);
    assert!(same64(inf_even.re, 0.0) && same64(inf_even.im, 0.0));
    let inf_odd_neg = Complex {
        re: f64::INFINITY,
        im: -3.0,
    }
    .zeta_deriv_order(1);
    assert!(same64(inf_odd_neg.re, -0.0) && same64(inf_odd_neg.im, -0.0));
    let inf_even_neg = Complex {
        re: f64::INFINITY,
        im: -3.0,
    }
    .zeta_deriv_order(2);
    assert!(same64(inf_even_neg.re, 0.0) && same64(inf_even_neg.im, -0.0));

    let inf_neg = Complex {
        re: f64::NEG_INFINITY,
        im: 3.0,
    }
    .zeta_deriv_order(1);
    assert!(inf_neg.re.is_nan() && inf_neg.im.is_nan());
    let inf_im = Complex {
        re: 2.0,
        im: f64::INFINITY,
    }
    .zeta_deriv_order(1);
    assert!(inf_im.re.is_nan() && inf_im.im.is_nan());

    // Unsupported high-|y| strip returns (NaN, NaN).
    let strip = Complex {
        re: 0.5_f64,
        im: 1.0e12,
    }
    .zeta_deriv_order(1);
    assert!(strip.re.is_nan() && strip.im.is_nan());

    // Complex zeta_deriv with Complex order uses round(Re(order)), ties away from zero.
    let via_complex = Complex { re: 2.0, im: 3.0 }.zeta_deriv(Complex { re: 1.5, im: 99.0 });
    let via_int = Complex { re: 2.0, im: 3.0 }.zeta_deriv_order(2);
    assert!(same64(via_complex.re, via_int.re) && same64(via_complex.im, via_int.im));

    // Binary32 real-axis bit-for-bit agreement and pole.
    for x32 in [2.0_f32, -2.0_f32, 0.0_f32, 0.5_f32] {
        for n in [0_i64, 1, 5, 20] {
            let on_pos = Complex {
                re: x32,
                im: 0.0_f32,
            }
            .zeta_deriv_order(n);
            let on_neg = Complex {
                re: x32,
                im: -0.0_f32,
            }
            .zeta_deriv_order(n);
            let real_val = x32.zeta_deriv_order(n);
            assert!(same32(on_pos.re, real_val) && same32(on_pos.im, 0.0));
            assert!(same32(on_neg.re, real_val) && same32(on_neg.im, -0.0));
        }
    }
    let pole32_odd = Complex {
        re: 1.0_f32,
        im: 0.0_f32,
    }
    .zeta_deriv_order(1);
    assert!(same32(pole32_odd.re, f32::NEG_INFINITY) && same32(pole32_odd.im, 0.0));
    let pole32_even = Complex {
        re: 1.0_f32,
        im: 0.0_f32,
    }
    .zeta_deriv_order(2);
    assert!(pole32_even.re.is_nan() && pole32_even.im.is_nan());
}

#[test]
fn known_values() {
    for &(x, y, order, exp_re, exp_im) in &KNOWN {
        let ord_i64 = i64::try_from(order).unwrap_or(0);
        let got = Complex { re: x, im: y }.zeta_deriv_order(ord_i64);
        let scale = exp_re.abs().max(exp_im.abs());
        let check = |g: f64, e: f64| -> bool {
            if e.is_nan() {
                g.is_nan()
            } else if e.is_infinite() {
                same64(g, e)
            } else {
                within(g, e, 2.0) || (scale.is_finite() && (g - e).abs() <= f64::EPSILON * scale)
            }
        };
        assert!(
            check(got.re, exp_re) && check(got.im, exp_im),
            "zeta^({order})({x} + {y}i): got=({:e}, {:e}), exp=({exp_re:e}, {exp_im:e})",
            got.re,
            got.im
        );
        let conj_got = Complex { re: x, im: -y }.zeta_deriv_order(ord_i64);
        assert!(same64(got.re, conj_got.re) && same64(got.im, -conj_got.im));
    }
}

#[test]
fn hard_cases() {
    // The EM jet needs the full precision of the logarithms through its cutoff.
    let strip = Complex {
        re: 0.772_716_312_623_801_5_f64,
        im: -85.700_710_813_032,
    }
    .zeta_deriv_order(30);
    assert!(within(strip.re, 154_242_620_770.241_58, 1.0));
    assert!(within(strip.im, -1_696_634_394_487.123_8, 1.0));

    // The next real derivative overflows before multiplying by the height.
    let near_axis = Complex {
        re: -259.625_f64,
        im: 1.0e-20,
    }
    .zeta_deriv_order(1);
    assert!(within(near_axis.re, -6.839_731_032_731_889e307, 1.0));
    assert!(within(near_axis.im, -3.043_324_289_662_328_4e288, 1.0));

    // Subnormal imaginary part at tiny-y real-axis linearization (-3.5 + 1e-300 i, n = 1).
    let tiny = Complex {
        re: -3.5_f64,
        im: 1.0e-300,
    }
    .zeta_deriv_order(1);
    assert!(within(tiny.re, f64::from_bits(0x3f82_bf71_c14a_2141), 1.0));
    assert!(within(tiny.im, f64::from_bits(0x8113_9cec_c157_88dc), 1.0));

    // Pole subnormal imaginary height: Re ~ +inf, Im ~ -gamma_1.
    let sub_pole = Complex {
        re: 1.0_f64,
        im: f64::from_bits(1),
    }
    .zeta_deriv_order(1);
    assert!(sub_pole.re.is_infinite() && sub_pole.re.is_sign_positive());
    assert!(sub_pole.im.is_finite());

    // Pole-only disk with a purely real pole (z = 1 + 1e-9i, n = 35): minor component is NaN.
    let axis_pole = Complex {
        re: 1.0_f64,
        im: 1.0e-9,
    }
    .zeta_deriv_order(35);
    assert!(same64(axis_pole.re, f64::NEG_INFINITY) && axis_pole.im.is_nan());

    // Pole-gap minor components (n = 29): component > 50 bits below norm is NaN.
    let gap_re = Complex {
        re: 1.5_f64,
        im: 0.5,
    }
    .zeta_deriv_order(29);
    assert!(gap_re.re.is_nan());
    assert!(within(
        gap_re.im,
        f64::from_bits(0xc74b_e651_8687_a785),
        1.0
    ));
    let gap_im = Complex {
        re: 1.0_f64,
        im: 0.5,
    }
    .zeta_deriv_order(29);
    assert!(within(
        gap_im.re,
        f64::from_bits(0x483b_e651_8687_a785),
        1.0
    ));
    assert!(gap_im.im.is_nan());

    // Super-overflow pole disk n = 1000: certified phase infinities.
    let super_pole = Complex {
        re: 1.01_f64,
        im: 0.02,
    }
    .zeta_deriv_order(1000);
    assert!(super_pole.re.is_infinite() && super_pole.im.is_infinite());

    // Pole disk at 0.5 + 0.5i: n = 600 overflows both; n = 601 cancels real part -> NaN.
    let ord600 = Complex {
        re: 0.5_f64,
        im: 0.5,
    }
    .zeta_deriv_order(600);
    assert_eq!(ord600.re, f64::NEG_INFINITY);
    assert_eq!(ord600.im, f64::NEG_INFINITY);
    let ord601 = Complex {
        re: 0.5_f64,
        im: 0.5,
    }
    .zeta_deriv_order(601);
    assert!(ord601.re.is_nan());
    assert_eq!(ord601.im, f64::NEG_INFINITY);

    // Unshifted Dirichlet window at n = 601.
    let window = Complex {
        re: 69.0_f64,
        im: 0.5,
    }
    .zeta_deriv_order(601);
    assert!(within(window.re, 1.426_116_696_997_245_7e307, 1.0));
    assert!(within(window.im, -4.849_751_271_792_269e307, 1.0));

    // Riemann–Siegel regime point.
    let rs_point = Complex {
        re: 1.389_958_859_683_862_8_f64,
        im: -763.751_360_109_810_3,
    }
    .zeta_deriv_order(3);
    assert!(within(rs_point.re, -0.019_883_368_978_004_59, 1.0));
    assert!(within(rs_point.im, 0.106_327_549_582_637_22, 1.0));

    // High-n peak order n = 2^62 well above underflow gate returns signed zero.
    let huge_n = Complex {
        re: 1.0e20_f64,
        im: 1.0e100,
    }
    .zeta_deriv_order(1_i64 << 62);
    assert!(same64(huge_n.re, 0.0) && same64(huge_n.im, 0.0));
}

#[test]
fn pole_window_and_high_lhp_regressions() {
    let diag_step = 57.0_f32 / 8192.0_f32;
    let diag_z = Complex {
        re: 1.0_f32 + diag_step,
        im: diag_step,
    };
    // Binary32 pole-only diagonal angle (arg(z - 1) = pi/4, n = 27): exact pole
    // is purely real, so single-word FMA rounding must not overflow Im to -inf.
    let diag27 = diag_z.zeta_deriv_order(27);
    assert!(diag27.re.is_infinite() && diag27.re.is_sign_positive());
    assert!(diag27.im.is_nan());

    // Binary32 Stieltjes diagonal angle (n = 23): dominant Re overflows while Im stays finite.
    let diag23 = diag_z.zeta_deriv_order(23);
    assert!(diag23.re.is_infinite() && diag23.re.is_sign_negative());
    assert!(diag23.im.is_finite());

    // Supported complex Dirichlet window with 8x < n <= 8.8x at n = 1500.
    let high_win = Complex {
        re: 180.0_f64,
        im: 1.0,
    }
    .zeta_deriv_order(1500);
    assert_eq!(high_win.re, f64::NEG_INFINITY);
    assert_eq!(high_win.im, f64::NEG_INFINITY);

    // High-height LHP point z = -30 + 2^29 i, n = 1: finite components.
    let high_lhp = Complex {
        re: -30.0_f64,
        im: f64::from(1_u32 << 29),
    }
    .zeta_deriv_order(1);
    assert!(high_lhp.re.is_finite() && high_lhp.im.is_finite());

    // High-|y| RHP Dirichlet extension (14 <= x < 23.5 + 0.7n, y > 256).
    for (x, y, order, exp_re, exp_im) in [
        (
            16.0,
            1.0e4,
            1_i64,
            -4.597_424_580_765_991e-6,
            9.513_592_321_747_525e-6,
        ),
        (
            23.0,
            1.0e4,
            1_i64,
            -3.610_665_933_175_918e-8,
            7.431_798_018_201_332e-8,
        ),
        (
            24.894,
            4.72e7,
            4_i64,
            3.826_636_065_678_665e-9,
            -6.339_529_526_243_316e-9,
        ),
    ] {
        let got = Complex { re: x, im: y }.zeta_deriv_order(order);
        assert!(within(got.re, exp_re, 1.0) && within(got.im, exp_im, 1.0));
    }

    // Finite pole-only branch (n = 30) keeps ordinary subdominant components instead of NaN.
    let subdom = Complex {
        re: 1.249_679_126_792_763_2_f64,
        im: 0.012_662_292_209_678_178_f64,
    }
    .zeta_deriv_order(30);
    assert!(subdom.re.is_finite() && subdom.im.is_finite());
    assert!(within(subdom.im, -1.223_262_904_943_767_5e51, 1.0));
}
