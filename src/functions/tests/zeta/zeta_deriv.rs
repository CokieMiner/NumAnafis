//! Real Riemann zeta derivatives $\zeta^{(n)}(x)$: order-0 delegation,
//! binary32 against binary64, special values, Arb-certified values across
//! every branch (Stieltjes, pole-only, Dirichlet, Euler–Maclaurin, peak
//! regimes, negative functional-equation jet, `Quad` cancellation recovery,
//! and far-negative overflow), and subnormal / near-zero hard cases.

use proptest::prelude::*;

use super::{
    ZetaDerivFunction, ZetaFunction,
    support::{CASES, any32, any64, same32, same64, within, within32},
};

/// Known values $\zeta^{(n)}(x)$ across all regimes (Arb): `(x, n, expected)`.
const KNOWN: [(f64, i64, f64); 55] = [
    // Near pole and Stieltjes disk |x - 1| <= 2
    (1.000_000_000_1, 1, f64::from_bits(0xc415_af1d_3c81_f467)),
    (0.999_999_999_9, 1, f64::from_bits(0xc415_af1d_3c81_f467)),
    (0.999_999_999_9, 2, f64::from_bits(0xc639_3e58_d080_5e2f)),
    (0.0, 1, f64::from_bits(0xbfed_67f1_c864_beb5)),
    (0.0, 2, f64::from_bits(0xc000_0d04_9d11_f77a)),
    (0.0, 10, f64::from_bits(0xc14b_af7f_ffee_3306)),
    (0.0, 26, f64::from_bits(0xc574_d984_9ea3_7eeb)),
    (0.0, 27, f64::from_bits(0xc5c1_9787_e5d9_f316)),
    (0.0, 35, f64::from_bits(0xc83e_5dcb_e8a8_bc8c)),
    (0.5, 1, f64::from_bits(0xc00f_6194_4c8d_78c5)),
    (0.5, 20, f64::from_bits(0xc510_e1b3_be41_5a00)),
    (2.0, 1, f64::from_bits(0xbfee_0065_3256_ab8a)),
    (2.0, 35, f64::from_bits(0xc83e_5dcb_e8a8_bc8c)),
    (2.0, 170, f64::from_bits(0x7fa4_ab78_6441_8639)),
    (-1.0, 1, f64::from_bits(0xbfc5_2c85_2121_5341)),
    (-1.0, 26, f64::from_bits(0xc3c4_d984_9ea3_7eeb)),
    (-1.0, 35, f64::from_bits(0xc5fe_5dcb_e8a8_bc8c)),
    // Positive tail: fast EM, fast Dirichlet (K=16, 8, 4), cold EM (N=32, 64), window, peak
    (3.5, 1, f64::from_bits(0xbfbc_f560_be04_7964)),
    (3.5, 35, f64::from_bits(0xc544_2e92_f090_02b3)),
    (10.0, 10, f64::from_bits(0x3f1e_a808_8af8_89f9)),
    (30.0, 5, f64::from_bits(0xbde4_7b3d_f67c_b6ed)),
    (45.0, 10, f64::from_bits(0x3cca_371e_e65b_5b2c)),
    (60.0, 4, f64::from_bits(0x3c0d_8c01_27ad_3d90)),
    (10.0, 100, f64::from_bits(0x4cb8_4b6f_ba84_ebf6)),
    (50.0, 200, f64::from_bits(0x473c_5251_31cb_9205)),
    (100.0, 150, f64::from_bits(0x37ec_7286_5ea7_de9d)),
    (200.0, 300, f64::from_bits(0x2fd6_7a63_cd8a_e06d)),
    (500.0, 1000, f64::from_bits(0x2447_0ca4_7381_2372)),
    (800.0, 2000, f64::from_bits(0x30e2_ecca_e639_6639)),
    (18_393.84, 50_000, f64::from_bits(0x3ff0_0ab7_1648_4a73)),
    (183_938.4, 500_000, f64::from_bits(0x3ff0_6939_9e47_f4e7)),
    (
        367_876_818_733.0,
        1_000_000_000_000,
        f64::from_bits(0x3ffe_bd26_5009_c6f0),
    ),
    (
        1.696_532_381_455_634_7e18,
        4_611_686_018_427_387_904,
        f64::from_bits(0x2b3c_6371_e628_80c6),
    ),
    (1070.0, 1, f64::from_bits(0x8000_0000_0000_000b)),
    (18_668.0, 50_000, f64::from_bits(0x0000_0000_0000_0008)),
    // Negative half-line: fast jet, cold Wide jet, real zeros (Quad recovery), n > 2(1-x)
    (-2.0, 1, f64::from_bits(0xbf9f_2de1_5d1e_2a9f)),
    (-2.0, 2, f64::from_bits(0xbfb0_d5e0_b74b_825b)),
    (-4.0, 5, f64::from_bits(0xbf70_4caf_3f88_4061)),
    (-10.0, 10, f64::from_bits(0xbfe9_0a1e_317c_6987)),
    (-10.0, 35, f64::from_bits(0x4117_ef50_1b3c_5ac3)),
    (-63.5, 35, f64::from_bits(0x4ac5_caad_d47b_4812)),
    // Real zeros of zeta^(n): Quad separation gate rejects inside D.
    (-2.717_262_829_204_574, 1, f64::NAN),
    (
        -2.717_262_830_204_574_3,
        1,
        f64::from_bits(0x3dba_9d84_2136_2b59),
    ),
    (
        -2.717_262_828_204_574,
        1,
        f64::from_bits(0xbdba_9d83_da7f_9f82),
    ),
    (-3.595_770_861_650_855, 2, f64::NAN),
    (
        -3.595_770_862_650_855,
        2,
        f64::from_bits(0x3db3_87d5_d0da_fb3a),
    ),
    (
        -3.595_770_860_650_855,
        2,
        f64::from_bits(0xbdb3_87d6_3a1f_3dab),
    ),
    (-8.550_034_529_603_774, 10, f64::NAN),
    (-10.0, 80, f64::from_bits(0xc718_7820_edc0_7347)),
    (-20.0, 150, f64::from_bits(0xcd08_9528_42cc_004f)),
    (-100.0, 150, f64::from_bits(0xe03c_289b_158b_511f)),
    (-150.0, 200, f64::from_bits(0xf4d3_738a_6970_b0ef)),
    (-180.0, 100, f64::from_bits(0x724c_b916_7f1e_439e)),
    (-250.0, 10, f64::from_bits(0xfde2_8d06_2a97_904a)),
    (-258.5, 1, f64::from_bits(0xff9d_0e85_a046_302b)),
];

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 5))]

    #[test]
    fn order_zero_matches_zeta(x in any64()) {
        prop_assert!(same64(x.zeta_deriv(0.0), x.zeta()));
        prop_assert!(same64(x.zeta_deriv(-0.0), x.zeta()));
        prop_assert!(same64(x.zeta_deriv(0.49), x.zeta()));
        prop_assert!(same64(x.zeta_deriv(-0.49), x.zeta()));
    }

    #[test]
    fn positive_tail_has_alternating_sign(
        x in 1.0001_f64..200.0,
        order in 1_i64..=40,
    ) {
        let val = x.zeta_deriv_order(order);
        if order & 1 != 0 {
            prop_assert!(val <= 0.0 && val.is_sign_negative(), "x={x}, n={order}, val={val}");
        } else {
            prop_assert!(val >= 0.0 && val.is_sign_positive(), "x={x}, n={order}, val={val}");
        }
    }

    #[test]
    fn binary32_matches_binary64(
        x in any32(),
        order in prop_oneof![
            0_i64..=40,
            Just(50_i64),
            Just(50_000_i64),
        ],
    ) {
        let actual = x.zeta_deriv_order(order);
        let wide = f64::from(x).zeta_deriv_order(order);
        if wide.is_nan() {
            prop_assert!(actual.is_nan(), "x={x}, n={order}, actual={actual}");
        } else if wide.is_infinite() || wide == 0.0 || wide.abs() >= f64::from(f32::MAX) {
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                reason = "Checking exact sign of zero or overflow in binary32"
            )]
            let reference = wide as f32;
            prop_assert!(
                same32(actual, reference),
                "x={x}, n={order}, actual={actual}, ref={reference}"
            );
        } else {
            prop_assert!(
                within32(actual, wide, 1.0),
                "x={x}, n={order}, actual={actual:e}, wide={wide:e}"
            );
        }
    }
}

#[test]
fn special_values() {
    // Invalid orders: negative, non-finite, >= 2^63.
    for &bad_order in &[
        -1.0_f64,
        -0.5,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(0x43e0_0000_0000_0000),
    ] {
        assert!(2.0_f64.zeta_deriv(bad_order).is_nan());
    }
    assert!(2.0_f64.zeta_deriv_order(-1).is_nan());
    assert!(2.0_f32.zeta_deriv(-0.5_f32).is_nan());
    assert!(2.0_f32.zeta_deriv(f32::from_bits(0x5f00_0000)).is_nan());

    // Special x values for odd and even n >= 1.
    for &order in &[1_i64, 2, 3, 20, 35, 100] {
        let odd = order & 1 != 0;
        assert!(f64::NAN.zeta_deriv_order(order).is_nan());
        assert!(f64::NEG_INFINITY.zeta_deriv_order(order).is_nan());
        assert!(same64(
            f64::INFINITY.zeta_deriv_order(order),
            if odd { -0.0 } else { 0.0 }
        ));
        if odd {
            assert_eq!(1.0_f64.zeta_deriv_order(order), f64::NEG_INFINITY);
            assert_eq!(1.0_f32.zeta_deriv_order(order), f32::NEG_INFINITY);
        } else {
            assert!(1.0_f64.zeta_deriv_order(order).is_nan());
            assert!(1.0_f32.zeta_deriv_order(order).is_nan());
        }
        assert!(same32(
            f32::INFINITY.zeta_deriv_order(order),
            if odd { -0.0 } else { 0.0 }
        ));
    }

    // -0.0 gives the same zeta^(n)(0) values as +0.0 (no signed-zero rule):
    // zeta'(0) = -0.9189385332046727, zeta''(0) = -2.0063564559085849.
    assert!(same64(
        (-0.0_f64).zeta_deriv_order(1),
        f64::from_bits(0xbfed_67f1_c864_beb5)
    ));
    assert!(same64(
        (-0.0_f64).zeta_deriv_order(2),
        f64::from_bits(0xc000_0d04_9d11_f77a)
    ));

    // Halfway rounding away from zero: 0.5 -> 1, 1.5 -> 2.
    assert!(same64(2.0_f64.zeta_deriv(0.5), 2.0_f64.zeta_deriv_order(1)));
    assert!(same64(2.0_f64.zeta_deriv(1.5), 2.0_f64.zeta_deriv_order(2)));
    assert!(same32(2.0_f32.zeta_deriv(0.5), 2.0_f32.zeta_deriv_order(1)));
}

#[test]
fn known_values() {
    for (x, order, expected) in KNOWN {
        let actual = x.zeta_deriv_order(order);
        if expected.is_nan() {
            assert!(
                actual.is_nan(),
                "zeta^({order})({x}): actual={actual:e}, expected=NaN (gate)"
            );
            continue;
        }
        assert!(
            within(actual, expected, 1.0),
            "zeta^({order})({x}): actual={actual:e} ({:#018x}), expected={expected:e} ({:#018x})",
            actual.to_bits(),
            expected.to_bits()
        );
    }
}

#[test]
fn hard_cases() {
    // Pole overflow thresholds: 2.0 at n = 171 overflows f64; 0.0 at n = 35 overflows f32.
    assert_eq!(2.0_f64.zeta_deriv_order(171), f64::NEG_INFINITY);
    assert_eq!(0.0_f64.zeta_deriv_order(171), f64::NEG_INFINITY);
    assert_eq!(0.0_f64.zeta_deriv_order(172), f64::NEG_INFINITY);
    assert_eq!(2.0_f64.zeta_deriv_order(172), f64::INFINITY);
    assert_eq!(0.0_f32.zeta_deriv_order(35), f32::NEG_INFINITY);
    assert_eq!(2.0_f32.zeta_deriv_order(35), f32::NEG_INFINITY);
    assert_eq!(2.0_f32.zeta_deriv_order(36), f32::INFINITY);

    // Far-negative overflow signs: exact even integers <= -2^53 and moderate x <= -270.
    assert_eq!((-275.0_f64).zeta_deriv_order(1), f64::NEG_INFINITY);
    assert_eq!((-275.0_f64).zeta_deriv_order(2), f64::INFINITY);
    assert_eq!((-275.0_f64).zeta_deriv_order(600), f64::NEG_INFINITY);
    // At x = -270 exactly the sign test clears for n = 1, 2 (signed overflow
    // with the true signs), but not for n = 600: Quad fallback is outside D
    // (w = 271), so the kernel returns NaN there.
    assert_eq!((-270.0_f64).zeta_deriv_order(1), f64::NEG_INFINITY);
    assert_eq!((-270.0_f64).zeta_deriv_order(2), f64::INFINITY);
    assert!((-270.0_f64).zeta_deriv_order(600).is_nan());
    let even53 = -f64::from_bits(0x4340_0000_0000_0000);
    assert_eq!(even53.zeta_deriv_order(1), f64::INFINITY);
    assert_eq!((even53 - 2.0).zeta_deriv_order(1), f64::NEG_INFINITY);
    assert_eq!((-f64::MAX).zeta_deriv_order(1), f64::INFINITY);

    // Unsupported negative order > 600 outside pole disk returns NaN.
    assert!((-1000.0_f64).zeta_deriv_order(601).is_nan());
    // Inside pole disk for n = 1000 (R_pole(1000) ~ 28.8): pole-only overflow with exact sign.
    assert_eq!((-20.0_f64).zeta_deriv_order(1000), f64::NEG_INFINITY);
    assert_eq!((20.0_f64).zeta_deriv_order(1000), f64::INFINITY);
}
