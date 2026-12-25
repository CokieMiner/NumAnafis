//! Tests for the real Hermite kernel $H_{\nu}(x)$: integer parity,
//! continuous three-term recurrence, binary32 against binary64, special
//! values, and FLINT-certified hard-case references.

use proptest::prelude::*;

use super::{
    HermiteFunction,
    support::{CASES, any32, any64, same32, same64, ulp, within, within32},
};

/// Certified reference values `(x_bits, nu_bits, expected_bits)` across every
/// regime: origin, small-integer irrational roots, integer recurrence up to
/// subnormal $H_{491}(2^{-1074})$, negative-degree saddle/shifted/asymptotic
/// paths, tiny degrees, positive upward recurrence, and negative-$x$
/// Kummer $M$ / `Quad` paths.
const REFERENCES: [(u64, u64, u64); 51] = [
    (
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3ff0_0000_0000_0000,
    ),
    (
        0x0000_0000_0000_0000,
        0x4000_0000_0000_0000,
        0xc000_0000_0000_0000,
    ),
    (
        0x0000_0000_0000_0000,
        0x4010_0000_0000_0000,
        0x4028_0000_0000_0000,
    ),
    (
        0x0000_0000_0000_0000,
        0x4024_0000_0000_0000,
        0xc0dd_8800_0000_0000,
    ),
    (
        0x0000_0000_0000_0000,
        0x4059_0000_0000_0000,
        0x5357_8975_494d_fc4f,
    ),
    (
        0x0000_0000_0000_0000,
        0x4071_6000_0000_0000,
        0xfff0_0000_0000_0000,
    ),
    (
        0x0000_0000_0000_0000,
        0xbfe0_0000_0000_0000,
        0x3ff0_5d3f_8993_2909,
    ),
    (
        0x0000_0000_0000_0000,
        0xbff0_0000_0000_0000,
        0x3fec_5bf8_91b4_ef6b,
    ),
    (
        0x0000_0000_0000_0000,
        0xc030_0000_0000_0000,
        0x3e20_8db4_8ebe_51c7,
    ),
    (
        0x0000_0000_0000_0000,
        0xc059_0000_0000_0000,
        0x2c85_c0c6_e137_7238,
    ),
    (
        0x0000_0000_0000_0000,
        0xc071_8000_0000_0000,
        0x0000_0000_0000_0000,
    ),
    (
        0x0000_0000_0000_0000,
        0x3fe0_0000_0000_0000,
        0x3fe6_1fae_65d5_de9c,
    ),
    (
        0x0000_0000_0000_0000,
        0x3ff8_0000_0000_0000,
        0xbff0_5d3f_8993_2909,
    ),
    (
        0x0000_0000_0000_0000,
        0x4071_5000_0000_0001,
        0xffa8_1a25_6897_d72f,
    ),
    (
        0x3fe6_a09e_667f_3bcd,
        0x4000_0000_0000_0000,
        0x3cb3_b3ef_bf5e_2229,
    ),
    (
        0xbfe6_a09e_667f_3bcc,
        0x4000_0000_0000_0000,
        0xbcb9_8d4d_0da0_5570,
    ),
    (
        0x3ff3_988e_1409_212e,
        0x4008_0000_0000_0000,
        0xbce7_7096_4b3c_964e,
    ),
    (
        0x3fe0_c9e9_cffc_872c,
        0x4010_0000_0000_0000,
        0xbcda_5b4f_732f_3f8d,
    ),
    (
        0x3ffa_692f_8fc3_f260,
        0x4010_0000_0000_0000,
        0x3d10_2f32_a18d_4535,
    ),
    (
        0x3fee_aca0_294b_9956,
        0x4014_0000_0000_0000,
        0xbcb9_34f4_f256_21f9,
    ),
    (
        0x4000_2955_a304_62e7,
        0x4014_0000_0000_0000,
        0xbd29_b833_900e_eaa7,
    ),
    (
        0x3ff8_0000_0000_0000,
        0x4024_0000_0000_0000,
        0xc0f4_d990_0000_0000,
    ),
    (
        0xbff8_0000_0000_0000,
        0x4026_0000_0000_0000,
        0x4113_191c_0000_0000,
    ),
    (
        0x4014_0000_0000_0000,
        0x4049_0000_0000_0000,
        0x492c_a843_0472_81a7,
    ),
    (
        0x4024_0000_0000_0000,
        0x4059_0000_0000_0000,
        0xd7de_6fda_a778_0bb3,
    ),
    (
        0x0000_0000_0000_0001,
        0x407e_b000_0000_0000,
        0xff85_f010_9e3b_8c2d,
    ),
    (
        0x3ff0_0000_0000_0000,
        0xbfe0_0000_0000_0000,
        0x3fe4_366b_2b8c_06e5,
    ),
    (
        0x4014_0000_0000_0000,
        0xc004_0000_0000_0000,
        0x3f67_e18b_bbff_9a0d,
    ),
    (
        0x4028_0000_0000_0000,
        0xc016_0000_0000_0000,
        0x3e59_e81b_bd2f_bed6,
    ),
    (
        0x3ff0_0000_0000_0000,
        0xc030_0000_0000_0000,
        0x3da9_a8d9_8b0a_385e,
    ),
    (
        0x4023_8e11_c215_53d1,
        0xc030_0001_d766_66a0,
        0x3b95_7721_de6a_0f20,
    ),
    (
        0xbff0_0000_0000_0000,
        0xbfe0_0000_0000_0000,
        0x4008_373a_bf4c_40e6,
    ),
    (
        0xc014_0000_0000_0000,
        0xc004_0000_0000_0000,
        0x426f_798e_f5d3_39a7,
    ),
    (
        0xc02a_0000_0000_0000,
        0xc016_0000_0000_0000,
        0x4fe8_882c_6cf8_ce0f,
    ),
    (
        0xc024_0000_0000_0000,
        0xc059_0000_0000_0000,
        0x3ebd_c51c_a153_c65f,
    ),
    (
        0xc03e_0000_0000_0000,
        0xc069_0000_0000_0000,
        0x7ff0_0000_0000_0000,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x3fd0_0000_0000_0000,
        0x3ff1_65b0_d12a_2523,
    ),
    (
        0x4008_0000_0000_0000,
        0x3fd0_0000_0000_0000,
        0x3ff9_2a09_ade3_e013,
    ),
    (
        0x401e_0000_0000_0000,
        0x3fd0_0000_0000_0000,
        0x3fff_8388_77cb_391d,
    ),
    (
        0x402e_0000_0000_0000,
        0x3fd0_0000_0000_0000,
        0x4002_ba06_f6f6_7fb6,
    ),
    (
        0x3ff0_0000_0000_0000,
        0x400c_0000_0000_0000,
        0xc026_6ff0_9199_ca40,
    ),
    (
        0x4023_8e11_c215_53d1,
        0x405e_3fff_8a26_6658,
        0xdcae_9f66_80a1_3711,
    ),
    (
        0x4039_0000_0000_0000,
        0x4059_2000_0000_0000,
        0x62fe_0356_0ebc_7159,
    ),
    (
        0x4049_0000_0000_0000,
        0x406f_5000_0000_0000,
        0x7ff0_0000_0000_0000,
    ),
    (
        0xbff0_0000_0000_0000,
        0x3fe0_0000_0000_0000,
        0xbff0_3365_7c55_1d93,
    ),
    (
        0xc014_0000_0000_0000,
        0x4016_0000_0000_0000,
        0x41c2_3e99_cc0b_b0d0,
    ),
    (
        0xc02a_0000_0000_0000,
        0x4016_0000_0000_0000,
        0x4e22_8b0e_1d01_f7d0,
    ),
    (
        0xc024_0000_0000_0000,
        0x4049_4000_0000_0000,
        0xccc0_d359_881a_de8e,
    ),
    (
        0xc02e_0000_0000_0000,
        0x4069_1000_0000_0000,
        0x7743_ed8e_5384_3129,
    ),
    (
        0xc027_cccc_cccc_cccd,
        0xb4bd_1bac_9446_ef79,
        0x4155_6d70_ef54_9c1b,
    ),
    (
        0xc027_cccc_cccc_cccd,
        0x3370_0000_0000_0000,
        0xbfff_1cd7_1eb6_4e0b,
    ),
];

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 2))]

    /// Integer degrees satisfy exact parity $H_{n}(-x) = (-1)^{n}H_{n}(x)$ in
    /// both formats.
    #[test]
    fn integer_degrees_obey_parity(
        x in any64(),
        n in 0_u32..=200,
        narrow_x in any32(),
        narrow_n in 0_u16..=60,
    ) {
        let deg = f64::from(n);
        let pos = x.hermite(deg);
        let neg = (-x).hermite(deg);
        let expected = if n & 1 == 1 { -pos } else { pos };
        prop_assert!(same64(neg, expected), "H_{n}({x:e}): neg={neg:e} vs {expected:e}");

        let deg32 = f32::from(narrow_n);
        let pos32 = narrow_x.hermite(deg32);
        let neg32 = (-narrow_x).hermite(deg32);
        let expected32 = if narrow_n & 1 == 1 { -pos32 } else { pos32 };
        prop_assert!(same32(neg32, expected32), "f32 H_{narrow_n}({narrow_x:e})");
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 5))]

    /// Continuous degrees satisfy $H_{\nu + 1}(x) = 2x H_{\nu}(x) - 2\nu H_{\nu - 1}(x)$
    /// across both signs of $x$ and $\nu$ on exact $\pm 1$ shifts.
    #[test]
    fn continuous_degrees_satisfy_the_three_term_recurrence(
        x in -13.0_f64..13.0,
        nu_scaled in -20_971_520_i32..=20_971_520,
    ) {
        let nu = f64::from(nu_scaled) * f64::from_bits(0x3eb0_0000_0000_0000);
        let prev = x.hermite(nu - 1.0);
        let curr = x.hermite(nu);
        let next = x.hermite(nu + 1.0);
        prop_assume!(prev.is_finite() && curr.is_finite() && next.is_finite());
        let lhs = (2.0 * x).mul_add(curr, -(2.0 * nu) * prev);
        let scale = (2.0 * x * curr).abs().max((2.0 * nu * prev).abs()).max(next.abs());
        prop_assume!(scale.is_finite() && scale > 0.0);
        prop_assert!(
            (next - lhs).abs() <= 16.0 * ulp(scale),
            "recurrence at x={x:e}, nu={nu:e}: next={next:e} vs lhs={lhs:e}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 2))]

    /// Binary32 matches the widened binary64 kernel rounded once across all
    /// operands.
    #[test]
    fn binary32_matches_binary64(x in any32(), nu in any32()) {
        let got = x.hermite(nu);
        let expected = f64::from(x).hermite(f64::from(nu));
        if expected.is_finite() && expected.abs() < f64::from_bits(0x47ef_ffff_f000_0000) {
            prop_assert!(
                within32(got, expected, 1.0),
                "f32 hermite({x:e}, {nu:e}) = {got:e} vs {expected:e}"
            );
        } else if expected.is_nan() {
            prop_assert!(got.is_nan(), "f32 hermite({x:e}, {nu:e}) = {got:e} vs NaN");
        } else {
            let inf = if expected.is_sign_negative() {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
            prop_assert!(
                same32(got, inf),
                "f32 hermite({x:e}, {nu:e}) = {got:e} vs {expected:e}"
            );
        }
    }
}

/// Special values: NaN, infinite degree, $H_{0}$, $H_{1}$, infinite $x$,
/// signed zeros at odd integer degrees, and large-degree overflow boundaries.
#[test]
fn special_values_follow_the_hermite_contract() {
    for (x, nu, expected) in [
        (f64::NAN, 2.0, f64::NAN),
        (1.0, f64::NAN, f64::NAN),
        (1.0, f64::INFINITY, f64::NAN),
        (1.0, f64::NEG_INFINITY, f64::NAN),
        (f64::INFINITY, 0.0, 1.0),
        (f64::NEG_INFINITY, -0.0, 1.0),
        (0.0, 1.0, 0.0),
        (-0.0, 1.0, -0.0),
        (0.0, 3.0, -0.0),
        (-0.0, 3.0, 0.0),
        (0.0, 5.0, 0.0),
        (-0.0, 5.0, -0.0),
        (f64::INFINITY, 2.5, f64::INFINITY),
        (f64::INFINITY, -2.5, 0.0),
        (f64::from_bits(0x5fe0_0000_0000_0000), 2.0, f64::INFINITY),
        (-f64::from_bits(0x5fe0_0000_0000_0000), 2.0, f64::INFINITY),
        (f64::NEG_INFINITY, 2.0, f64::INFINITY),
        (f64::NEG_INFINITY, 3.0, f64::NEG_INFINITY),
        (f64::NEG_INFINITY, -0.5, f64::INFINITY),
        (f64::NEG_INFINITY, 0.5, f64::NEG_INFINITY),
        (f64::NEG_INFINITY, 1.5, f64::INFINITY),
        (0.0, -285.0, 0.0),
        (0.0, 280.0, f64::INFINITY),
        (0.0, 282.0, f64::NEG_INFINITY),
        (100.0, 600.0, f64::INFINITY),
        (-100.0, 601.0, f64::NEG_INFINITY),
        (-100.0, 600.5, f64::NEG_INFINITY),
        (-100.0, 601.5, f64::INFINITY),
        (1.0, 600.0, f64::NAN),
    ] {
        let got = x.hermite(nu);
        assert!(
            same64(got, expected),
            "hermite({x:e}, {nu:e}) = {got:e} ({:#018x}), expected {expected:e} ({:#018x})",
            got.to_bits(),
            expected.to_bits()
        );
    }
    assert!(same32((-0.0_f32).hermite(3.0_f32), 0.0_f32));
    assert!(same32(0.0_f32.hermite(3.0_f32), -0.0_f32));
}

/// Hard-case reference values certified in FLINT across every regime of the
/// kernel, checked within 1 ULP.
#[test]
fn certified_hard_cases_match_flint_references() {
    for (x_bits, nu_bits, expected_bits) in REFERENCES {
        let x = f64::from_bits(x_bits);
        let nu = f64::from_bits(nu_bits);
        let expected = f64::from_bits(expected_bits);
        let got = x.hermite(nu);
        let ok = if expected.is_finite() {
            within(got, expected, 1.0 / 128.0)
        } else {
            same64(got, expected)
        };
        assert!(
            ok,
            "hermite({x:e}, {nu:e}) = {got:e} ({:#018x}) vs {expected:e} ({:#018x})",
            got.to_bits(),
            expected_bits
        );
    }
}
