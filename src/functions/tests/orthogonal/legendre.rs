//! Tests for the real associated Legendre kernel $P_{\nu}^{\mu}(x)$:
//! degree symmetry, integer parity, three-term degree recurrence, binary32
//! against binary64, special values, and FLINT-certified hard-case references.

use proptest::prelude::*;

use super::{
    LegendreFunction,
    support::{CASES, any32, any64, same32, same64, ulp, within, within32},
};

/// Certified reference values `(x_bits, nu_bits, mu_bits, expected_bits)`
/// across every regime: origin $x = 0$, closed forms $\nu' \in \lbrace 0, 1, 2\rbrace$,
/// integer recurrence, roots of $P_{2}^{0}$ and $P_{3}^{0}$, continuous
/// $x > 0$ ($\mu \le 0$ and $\mu > 0$), continuous $x < 0$ (integer $m \ge 0$,
/// negative integer $m$, non-integer $\mu$, near-integer $\mu$), Hobson, and
/// large-$\nu$ near-endpoint paths.
const REFERENCES: [(u64, u64, u64, u64); 56] = [
    (
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3ff0_0000_0000_0000,
    ),
    (
        0x0000_0000_0000_0000,
        0x4000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0xbfe0_0000_0000_0000,
    ),
    (
        0x0000_0000_0000_0000,
        0x4008_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x3ff8_0000_0000_0000,
    ),
    (
        0x0000_0000_0000_0000,
        0x4004_0000_0000_0000,
        0x3fe0_0000_0000_0000,
        0x0000_0000_0000_0000,
    ),
    (
        0x0000_0000_0000_0000,
        0x4004_0000_0000_0000,
        0xbfe0_0000_0000_0000,
        0xbfd1_0583_77e2_cee0,
    ),
    (
        0x0000_0000_0000_0000,
        0xbfe0_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3ff2_e2ac_d2ee_a497,
    ),
    (
        0x0000_0000_0000_0000,
        0x4059_1000_0000_0000,
        0x3ff8_0000_0000_0000,
        0xc052_9123_5d0b_f375,
    ),
    (
        0x0000_0000_0000_0000,
        0x407f_4800_0000_0000,
        0xc024_8000_0000_0000,
        0xb9e1_baa0_bd18_4f89,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3fe0_0000_0000_0000,
        0x3fe7_c2af_570e_d39b,
    ),
    (
        0xbfe0_0000_0000_0000,
        0x0000_0000_0000_0000,
        0xbfe0_0000_0000_0000,
        0x3ff7_c2af_570e_d39b,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0xbfeb_b67a_e858_4caa,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0xbff0_0000_0000_0000,
        0x3fdb_b67a_e858_4caa,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x3fd0_0000_0000_0000,
        0x3fd3_f8c1_78ec_75ba,
    ),
    (
        0xbfe8_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0xbff8_0000_0000_0000,
        0x3fef_1411_9b31_d543,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x4000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0xbfc0_0000_0000_0000,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x4000_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0xbff4_c8dc_2e42_3980,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x4000_0000_0000_0000,
        0xbff0_0000_0000_0000,
        0x3fcb_b67a_e858_4caa,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x4000_0000_0000_0000,
        0x4000_0000_0000_0000,
        0x4002_0000_0000_0000,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x4000_0000_0000_0000,
        0xc000_0000_0000_0000,
        0x3fb8_0000_0000_0000,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x4014_0000_0000_0000,
        0x4000_0000_0000_0000,
        0xc013_b000_0000_0000,
    ),
    (
        0xbfe0_0000_0000_0000,
        0x4014_0000_0000_0000,
        0xc000_0000_0000_0000,
        0x3f78_0000_0000_0000,
    ),
    (
        0x3fd3_3333_3333_3333,
        0x4024_0000_0000_0000,
        0x4008_0000_0000_0000,
        0x4035_99ce_cbb9_ae6c,
    ),
    (
        0x3fe6_6666_6666_6666,
        0x4049_0000_0000_0000,
        0x4024_0000_0000_0000,
        0x4345_96c9_b090_259d,
    ),
    (
        0xbfd0_0000_0000_0000,
        0x4059_0000_0000_0000,
        0xc034_0000_0000_0000,
        0x3766_cca2_8633_92b1,
    ),
    (
        0x3fef_ae14_7ae1_47ae,
        0x4069_0000_0000_0000,
        0x4014_0000_0000_0000,
        0xc206_4dac_5c24_ca27,
    ),
    (
        0x3fe0_0000_0000_0000,
        0xc018_0000_0000_0000,
        0x4000_0000_0000_0000,
        0xc013_b000_0000_0000,
    ),
    (
        0x3fe2_79a7_4590_331c,
        0x4000_0000_0000_0000,
        0x0000_0000_0000_0000,
        0xbc90_b30a_0d71_bf68,
    ),
    (
        0x3fe8_c97e_f43f_7248,
        0x4008_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3c97_8e53_fdbb_0d5e,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x3fe0_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3fe9_72ad_d69a_d676,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x400a_0000_0000_0000,
        0xbff8_0000_0000_0000,
        0x3fa4_1ac3_82b8_dbae,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x400a_0000_0000_0000,
        0x3ff8_0000_0000_0000,
        0x4004_fcef_e080_c7c7,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x4025_8000_0000_0000,
        0x400a_0000_0000_0000,
        0xc080_284f_76c9_079c,
    ),
    (
        0x3fe9_9999_9999_999a,
        0x4039_4ccc_cccc_cccd,
        0x4013_ffff_ffff_ffff,
        0x4138_2ef2_6791_e3f7,
    ),
    (
        0x3fb9_9999_9999_999a,
        0x4029_0000_0000_0000,
        0xbfe0_0000_0000_0000,
        0x3f90_b8da_b36d_11e1,
    ),
    (
        0x3fef_f7ce_d916_872b,
        0x4044_4000_0000_0000,
        0x4004_0000_0000_0000,
        0x40c3_e86e_61c2_8aa2,
    ),
    (
        0xbfe0_0000_0000_0000,
        0x400a_0000_0000_0000,
        0x0000_0000_0000_0000,
        0x3fd3_8e5a_467b_83f1,
    ),
    (
        0xbfe0_0000_0000_0000,
        0x400a_0000_0000_0000,
        0x4000_0000_0000_0000,
        0xc016_08fa_49c9_9063,
    ),
    (
        0xbfe0_0000_0000_0000,
        0x400a_0000_0000_0000,
        0xc000_0000_0000_0000,
        0xbfa1_4960_6b81_abdc,
    ),
    (
        0xbfe0_0000_0000_0000,
        0x400a_0000_0000_0000,
        0x3ff8_0000_0000_0000,
        0xc009_b8b3_17d2_74e0,
    ),
    (
        0xbfe0_0000_0000_0000,
        0x400a_0000_0000_0000,
        0xbff8_0000_0000_0000,
        0xbf84_b22d_513f_147b,
    ),
    (
        0xbfe8_0000_0000_0000,
        0x4000_0000_0000_0000,
        0xc010_0000_0000_0000,
        0x3fe0_bddd_dddd_ddde,
    ),
    (
        0xbfe0_0000_0000_0000,
        0x4015_0000_0000_0000,
        0x3ff0_0000_0000_1198,
        0x4000_17d4_5f7c_6024,
    ),
    (
        0xbfe9_9999_9999_999a,
        0x4029_0000_0000_0000,
        0xbfef_ffff_ffff_dcd1,
        0x3f75_185e_1730_f73f,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x4059_0000_0000_0000,
        0x0000_0000_0000_0000,
        0xbfae_fc37_fca6_3b81,
    ),
    (
        0x3fe0_0000_0000_0000,
        0x4059_2000_0000_0000,
        0x0000_0000_0000_0000,
        0xbf96_abac_bc07_522c,
    ),
    (
        0xbfe0_0000_0000_0000,
        0x4059_2000_0000_0000,
        0x0000_0000_0000_0000,
        0xbfb5_1777_c2b3_101f,
    ),
    (
        0x3fd3_3333_3333_3333,
        0x408f_4000_0000_0000,
        0x0000_0000_0000_0000,
        0xbf9a_4904_abd9_391b,
    ),
    (
        0x3fd3_3333_3333_3333,
        0x40f8_6a00_0000_0000,
        0x0000_0000_0000_0000,
        0xbf5a_a8e3_e02e_e9c6,
    ),
    (
        0x3fef_fffd_e721_0be9,
        0x408f_4000_0000_0000,
        0x0000_0000_0000_0000,
        0x3fe1_e145_cd45_6db2,
    ),
    (
        0xbfef_fffd_e721_0be9,
        0x408f_4000_0000_0000,
        0x0000_0000_0000_0000,
        0x3fe1_e145_cd45_6db2,
    ),
    (
        0x0000_0000_0000_0000,
        0x0000_0000_0000_0001,
        0x4008_0000_0000_0000,
        0x8000_0000_0000_0002,
    ),
    (
        0x0000_0000_0000_0000,
        0x800f_ffff_ffff_ffff,
        0x3ff0_0000_0000_0000,
        0x000f_ffff_ffff_ffff,
    ),
    (
        0x0000_0000_0000_0001,
        0x3fe0_0000_0000_0000,
        0x3fe0_0000_0000_0000,
        0x0000_0000_0000_0001,
    ),
    (
        0x8000_0000_0000_0001,
        0x4008_0000_0000_0000,
        0x8010_0000_0000_0000,
        0x800a_aaaa_aaaa_aaa9,
    ),
    (
        0x8010_0000_0000_0000,
        0x4008_0000_0000_0000,
        0x0010_0000_0000_0000,
        0x0021_5555_5555_5555,
    ),
    (
        0x0000_0000_0000_0000,
        0xffef_ffff_ffff_ffff,
        0x3ff0_0000_0000_0000,
        0x5fe9_8845_33d4_3650,
    ),
];

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 7))]

    /// Degree symmetry $P_{-\nu - 1}^{\mu}(x) = P_{\nu}^{\mu}(x)$ holds
    /// across exact shifts in both formats.
    #[test]
    fn degree_symmetry_matches_exactly(
        x in -1.0_f64..=1.0,
        nu_scaled in -4_096_i32..=4_096,
        mu_scaled in -1_024_i32..=1_024,
    ) {
        let nu = f64::from(nu_scaled) * 0.015_625;
        let mu = f64::from(mu_scaled) * 0.015_625;
        let lhs = x.assoc_legendre(nu, mu);
        let rhs = x.assoc_legendre(-1.0 - nu, mu);
        prop_assert!(
            same64(lhs, rhs),
            "P_{nu}^{mu}({x:e}) = {lhs:e} vs P_{} = {rhs:e}",
            -1.0 - nu
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 3))]

    /// Integer degrees and orders with $|m| \le n$ obey
    /// $P_{n}^{m}(-x) = (-1)^{n + m} P_{n}^{m}(x)$ in both formats.
    #[test]
    fn integer_degrees_obey_parity(
        x in any64(),
        n in 0_u32..=120,
        m_unit in 0_u32..=240,
        narrow_x in any32(),
        narrow_n in 0_u16..=60,
        narrow_m_unit in 0_u16..=120,
    ) {
        let x_unit = if x.abs() <= 1.0 { x } else { 1.0 / x };
        let span = 2 * n + 1;
        let m = i32::try_from(m_unit % span).unwrap_or(0) - i32::try_from(n).unwrap_or(0);
        let pos = x_unit.assoc_legendre(f64::from(n), f64::from(m));
        let neg = (-x_unit).assoc_legendre(f64::from(n), f64::from(m));
        let odd = ((i64::from(n) + i64::from(m)) & 1) != 0;
        let expected = if odd && pos != 0.0 { -pos } else { pos };
        if pos.is_finite() {
            prop_assert!(
                within(neg, expected, 1.0 / 64.0),
                "P_{n}^{m}({x_unit:e}): neg={neg:e} vs {expected:e}"
            );
        } else {
            prop_assert!(same64(neg, expected));
        }

        let x32 = if narrow_x.abs() <= 1.0 { narrow_x } else { 1.0 / narrow_x };
        let span32 = 2 * narrow_n + 1;
        let narrow_m = i16::try_from(narrow_m_unit % span32).unwrap_or(0)
            - i16::try_from(narrow_n).unwrap_or(0);
        let p32 = x32.assoc_legendre(f32::from(narrow_n), f32::from(narrow_m));
        let n32 = (-x32).assoc_legendre(f32::from(narrow_n), f32::from(narrow_m));
        let odd32 = ((i32::from(narrow_n) + i32::from(narrow_m)) & 1) != 0;
        let exp32 = if odd32 && p32 != 0.0 { -p32 } else { p32 };
        if p32.is_finite() {
            prop_assert!(
                within32(n32, f64::from(exp32), 1.0),
                "f32 P_{narrow_n}^{narrow_m}({x32:e}): {n32:e} vs {exp32:e}"
            );
        } else {
            prop_assert!(same32(n32, exp32));
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 7))]

    /// Continuous degrees satisfy the three-term recurrence
    /// $(\nu - \mu + 1)P_{\nu + 1}^{\mu}(x) = (2\nu + 1)x P_{\nu}^{\mu}(x) - (\nu + \mu)P_{\nu - 1}^{\mu}(x)$
    /// on exact $\pm 1$ shifts across both signs of $x$, $\nu$, and $\mu$.
    #[test]
    fn continuous_degrees_satisfy_the_three_term_recurrence(
        x in -0.99_f64..0.99,
        nu_scaled in -2_048_i32..=2_048,
        mu_scaled in -1_024_i32..=1_024,
    ) {
        let nu = f64::from(nu_scaled) * 0.015_625;
        let mu = f64::from(mu_scaled) * 0.015_625;
        let prev = x.assoc_legendre(nu - 1.0, mu);
        let curr = x.assoc_legendre(nu, mu);
        let next = x.assoc_legendre(nu + 1.0, mu);
        prop_assume!(prev.is_finite() && curr.is_finite() && next.is_finite());
        let lhs = (nu - mu + 1.0) * next;
        let two_nu_p1 = 2.0_f64.mul_add(nu, 1.0);
        let rhs = (two_nu_p1 * x).mul_add(curr, -(nu + mu) * prev);
        let scale = lhs
            .abs()
            .max((two_nu_p1 * x * curr).abs())
            .max(((nu + mu) * prev).abs());
        prop_assume!(scale.is_finite() && scale > 0.0);
        prop_assert!(
            (lhs - rhs).abs() <= 32.0 * ulp(scale),
            "recurrence at x={x:e}, nu={nu:e}, mu={mu:e}: lhs={lhs:e} vs rhs={rhs:e}"
        );
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 3))]

    /// Binary32 matches the widened binary64 kernel rounded once across all
    /// operands.
    #[test]
    fn binary32_matches_binary64(x in any32(), nu in any32(), mu in any32()) {
        let got = x.assoc_legendre(nu, mu);
        let expected = f64::from(x).assoc_legendre(f64::from(nu), f64::from(mu));
        if expected.is_finite() && expected.abs() < f64::from_bits(0x47ef_ffff_f000_0000) {
            prop_assert!(
                within32(got, expected, 1.0),
                "f32 assoc_legendre({x:e}, {nu:e}, {mu:e}) = {got:e} vs {expected:e}"
            );
        } else if expected.is_nan() {
            prop_assert!(
                got.is_nan(),
                "f32 assoc_legendre({x:e}, {nu:e}, {mu:e}) = {got:e} vs NaN"
            );
        } else {
            let inf = if expected.is_sign_negative() {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
            prop_assert!(
                same32(got, inf),
                "f32 assoc_legendre({x:e}, {nu:e}, {mu:e}) = {got:e} vs {expected:e}"
            );
        }
    }
}

/// Special values: domain outside $[-1, 1]$, nonfinite operands, endpoints
/// $x = \pm 1$, vanishing integer orders $m > n$, and strict underflow on
/// $x > 0, \mu \le -180$.
#[test]
fn special_values_follow_the_legendre_contract() {
    for (x, nu, mu, expected) in [
        (f64::NAN, 2.0, 1.0, f64::NAN),
        (0.5, f64::NAN, 1.0, f64::NAN),
        (0.5, 2.0, f64::NAN, f64::NAN),
        (0.5, f64::INFINITY, 0.0, f64::NAN),
        (0.5, 2.0, f64::NEG_INFINITY, f64::NAN),
        (1.0 + f64::EPSILON, 2.0, 0.0, f64::NAN),
        (-1.0 - f64::EPSILON, 2.0, 0.0, f64::NAN),
        (0.5, 3.0, 4.0, 0.0),
        (0.5, -4.0, 4.0, 0.0),
        (1.0, 3.5, 0.0, 1.0),
        (1.0, 3.5, 2.0, 0.0),
        (1.0, 3.5, -0.5, 0.0),
        (1.0, 3.5, 0.5, f64::INFINITY),
        (1.0, 3.5, 1.5, f64::NEG_INFINITY),
        (-1.0, 3.0, 0.0, -1.0),
        (-1.0, 4.0, 0.0, 1.0),
        (-1.0, 0.5, 0.0, f64::NEG_INFINITY),
        (-1.0, 1.5, 0.0, f64::INFINITY),
        (-1.0, 3.0, 2.0, 0.0),
        (-1.0, 3.0, -2.0, 0.0),
        (-1.0, 2.5, 1.0, f64::NEG_INFINITY),
        (-1.0, 2.5, -1.0, f64::INFINITY),
        (-1.0, -2.0, -7.13e-150, f64::NEG_INFINITY),
        (
            0.0,
            f64::from(1.405_231e38_f32),
            f64::from(2.517_759_7e25_f32),
            f64::INFINITY,
        ),
        (
            f64::from_bits(0x000f_ffff_ffff_ffff),
            -f64::MAX,
            f64::MAX,
            0.0,
        ),
        (
            f64::from_bits(1),
            -1.0,
            5.443_217_394_190_558e14,
            f64::NEG_INFINITY,
        ),
        (0.5, 100.5, -180.0, 0.0),
        (0.5, 1e200, -500.0, 0.0),
        (
            -1.0,
            -(f64::from_bits(0x4340_0000_0000_0000) + 2.0),
            -f64::from_bits(0x4340_0000_0000_0000),
            0.0,
        ),
        (
            -1.0,
            -(f64::from_bits(0x4340_0000_0000_0000) + 2.0),
            -(f64::from_bits(0x4340_0000_0000_0000) + 2.0),
            f64::INFINITY,
        ),
        (
            -1.0,
            -(f64::from_bits(0x4340_0000_0000_0000) + 4.0),
            -(f64::from_bits(0x4340_0000_0000_0000) + 4.0),
            f64::INFINITY,
        ),
    ] {
        let got = x.assoc_legendre(nu, mu);
        assert!(
            same64(got, expected),
            "assoc_legendre({x:e}, {nu:e}, {mu:e}) = {got:e} ({:#018x}), expected {expected:e} ({:#018x})",
            got.to_bits(),
            expected.to_bits()
        );
    }
}

/// Hard-case reference values certified in FLINT across every regime of the
/// kernel, checked within $0.5 + 2^{-7}$ ULP.
#[test]
fn certified_hard_cases_match_flint_references() {
    for (x_bits, nu_bits, mu_bits, expected_bits) in REFERENCES {
        let x = f64::from_bits(x_bits);
        let nu = f64::from_bits(nu_bits);
        let mu = f64::from_bits(mu_bits);
        let expected = f64::from_bits(expected_bits);
        let got = x.assoc_legendre(nu, mu);
        let ok = if expected.is_finite() {
            within(got, expected, 1.0 / 128.0)
        } else {
            same64(got, expected)
        };
        assert!(
            ok,
            "assoc_legendre({x:e}, {nu:e}, {mu:e}) = {got:e} ({:#018x}) vs {expected:e} ({:#018x})",
            got.to_bits(),
            expected_bits
        );
    }
}
