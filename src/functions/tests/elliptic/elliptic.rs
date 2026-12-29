//! Elliptic kernel tests: special values, mpmath reference values on a grid
//! across every regime, the Legendre relation, monotonicity, binary32 against
//! binary64, and the domain classification of arbitrary operands.

use core::f64::consts::FRAC_PI_2;

use proptest::prelude::*;

use super::{
    EllipticIntegral,
    support::{CASES, any32, any64, binade64, same32, same64, within, within32},
};

/// Proved ULP bound for $K$ (`elliptic.md`: $0.5 + 2^{-7}$ ULP).
const K_BOUND: f64 = 0.5 + 0.007_812_5;

/// Proved ULP bound for $E$ (`elliptic.md`: $0.5 + 2^{-7}$ ULP).
const E_BOUND: f64 = 0.5 + 0.007_812_5;

/// $(m, K(m), E(m))$ from mpmath at 80 digits, as binary64 words.
const REFERENCES: [(u64, u64, u64); 30] = [
    (
        0x0000_0000_0000_0000,
        0x3ff9_21fb_5444_2d18,
        0x3ff9_21fb_5444_2d18,
    ), // 0.0
    (
        0x3fd0_0000_0000_0000,
        0x3ffa_f8d5_5d32_3f79,
        0x3ff7_7ab9_a753_a8f1,
    ), // 0.25
    (
        0x3fe0_0000_0000_0000,
        0x3ffd_aa4a_3575_9e4b,
        0x3ff5_9c3c_c21a_46c8,
    ), // 0.5
    (
        0x3fe8_0000_0000_0000,
        0x4001_408b_469a_95fb,
        0x3ff3_607c_4900_7bbb,
    ), // 0.75
    (
        0x3fec_cccc_cccc_cccd,
        0x4004_9fee_c207_3f58,
        0x3ff1_ad28_4526_9404,
    ), // 0.9
    (
        0x3fef_ae14_7ae1_47ae,
        0x400d_90aa_525f_5668,
        0x3ff0_4182_728d_497c,
    ), // 0.99
    (
        0x3fef_f7ce_d916_872b,
        0x4013_5d51_da9c_a835,
        0x3ff0_08e4_3d3a_3f13,
    ), // 0.999
    (
        0x3fef_fffd_e721_0be9,
        0x4020_968d_e9d7_03d7,
        0x3ff0_0004_1619_9971,
    ), // 1-1e-6
    (
        0x3fef_ffff_ffff_fff7,
        0x4032_a7f5_036c_0b6a,
        0x3ff0_0000_0000_0029,
    ), // 1-1e-15
    (
        0x3fef_f000_0000_0000,
        0x4012_0757_9a54_74b3,
        0x3ff0_1008_2841_fb43,
    ), // 1-2^-9
    (
        0x3fef_f800_0000_0000,
        0x4013_6971_47f5_a0d4,
        0x3ff0_08b4_f250_b5c2,
    ), // 1-2^-10
    (
        0x3fef_fffe_0000_0000,
        0x4020_a2b2_79c6_7673,
        0x3ff0_0003_e8ac_a583,
    ), // 1-2^-20
    (
        0x3fef_ffff_ffff_e000,
        0x402e_7f9c_1e98_16c9,
        0x3ff0_0000_0000_75fe,
    ), // 1-2^-40
    (
        0x3fef_ffff_ffff_ffff,
        0x4033_c133_ab16_db99,
        0x3ff0_0000_0000_0005,
    ), // nextafter(1,0)
    (
        0x8000_0000_0000_0001,
        0x3ff9_21fb_5444_2d18,
        0x3ff9_21fb_5444_2d18,
    ), // -5e-324
    (
        0xbeb0_c6f7_a0b5_ed8d,
        0x3ff9_21fa_eada_1dad,
        0x3ff9_21fb_bdae_3f1b,
    ), // -1e-6
    (
        0xbfd0_0000_0000_0000,
        0x3ff7_c027_4b31_fa58,
        0x3ffa_a2fc_bb6c_df9c,
    ), // -0.25
    (
        0xbfe0_0000_0000_0000,
        0x3ff6_a6dc_0f1e_b793,
        0x3ffc_0741_5132_e730,
    ), // -0.5
    (
        0xbff0_0000_0000_0000,
        0x3ff4_f9f9_4f9f_50b0,
        0x3ffe_8fc3_dbc1_0116,
    ), // -1.0
    (
        0xc000_0000_0000_0000,
        0x3ff2_be22_fc74_9b6c,
        0x4001_79ba_b479_d6dd,
    ), // -2.0
    (
        0xc059_0000_0000_0000,
        0x3fd7_90e7_77a2_2c4e,
        0x4024_6b24_3f4d_de72,
    ), // -100.0
    (
        0xc07f_f000_0000_0000,
        0x3fc9_7f14_5c3a_ad28,
        0x4036_b74a_8e23_ca23,
    ), // -511.0
    (
        0xc080_0000_0000_0000,
        0x3fc9_7a1f_3f64_703b,
        0x4036_bced_bfc3_96b6,
    ), // -512.0
    (
        0xc08f_f800_0000_0000,
        0x3fc3_6971_47f5_a0d4,
        0x4040_08b4_f250_b5c2,
    ), // -1023.0
    (
        0xc090_0000_0000_0000,
        0x3fc3_6784_3896_6e80,
        0x4040_0ab3_fbb3_6970,
    ), // -1024.0
    (
        0xc12e_8480_0000_0000,
        0x3f80_fc78_40fd_5f4c,
        0x408f_4009_014e_9e37,
    ), // -1e6
    (
        0xc30c_6bf5_2634_0000,
        0x3ea3_cb95_a29b_95a3,
        0x417e_2867_89a0_7f81,
    ), // -1e15
    (
        0xd4b2_49ad_2594_c37d,
        0x35fb_3efb_97cf_4219,
        0x4a51_1b0e_c57e_649a,
    ), // -1e100
    (
        0xfe37_e43c_8800_759c,
        0x2151_bc81_fe02_a013,
        0x5f13_8d35_2e50_96af,
    ), // -1e300
    (
        0xffef_ffff_ffff_ffff,
        0x2076_4471_41f9_3429,
        0x5fef_ffff_ffff_ffff,
    ), // -f64::MAX
];

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// The Legendre relation
    /// $K(m)E(1-m) + E(m)K(1-m) - K(m)K(1-m) = \pi/2$ on random
    /// $m \in (0, 1)$, within $10^{-14}$ absolute (the terms cancel up to
    /// $K \approx 20$; the measured maximum over 20000 random operands is
    /// $2.5 \cdot 10^{-15}$, near $m = 1$ where the cancellation is
    /// strongest).
    #[test]
    fn legendre_relation_holds(m in binade64(-53..0).prop_map(f64::abs)) {
        let complement = 1.0 - m;
        let k = EllipticIntegral::elliptic_k(m);
        let e = EllipticIntegral::elliptic_e(m);
        let kc = EllipticIntegral::elliptic_k(complement);
        let ec = EllipticIntegral::elliptic_e(complement);
        let lhs = k.mul_add(ec, e.mul_add(kc, -(k * kc)));
        prop_assert!(
            (lhs - FRAC_PI_2).abs() <= 1e-14,
            "Legendre at m={m}: {lhs} against {FRAC_PI_2}"
        );
    }

    /// $K$ is nondecreasing and $E$ nonincreasing on $[0, 1)$: spaced pairs
    /// stay ordered (adjacent operands may tie within the kernel ULP error).
    #[test]
    fn monotone_on_the_unit_interval(
        m in binade64(-53..0).prop_map(f64::abs),
        step in 1e-9_f64..1e-3_f64,
    ) {
        let top = f64::from_bits(0x3fef_ffff_ffff_ffff);
        let other = (m + step).min(top);
        prop_assume!(other > m);
        prop_assert!(
            EllipticIntegral::elliptic_k(m) <= EllipticIntegral::elliptic_k(other),
            "K({m}) > K({other})"
        );
        prop_assert!(
            EllipticIntegral::elliptic_e(m) >= EllipticIntegral::elliptic_e(other),
            "E({m}) < E({other})"
        );
    }

    /// On the negative axis $K$ increases towards $\pi/2$ and $E$ decreases
    /// towards $\pi/2$ as $m \to 0^-$.
    #[test]
    fn monotone_on_the_negative_axis(
        m in binade64(-10..12).prop_map(|x| -x.abs()),
        step in 1e-9_f64..1e-4_f64,
    ) {
        let other = m + step;
        prop_assert!(other < 0.0);
        prop_assert!(
            EllipticIntegral::elliptic_k(m) <= EllipticIntegral::elliptic_k(other),
            "K({m}) > K({other})"
        );
        prop_assert!(
            EllipticIntegral::elliptic_e(m) >= EllipticIntegral::elliptic_e(other),
            "E({m}) < E({other})"
        );
    }

    /// The binary32 kernels stay within the certified half-ULP budget of the
    /// binary64 ones.
    ///
    /// `elliptic.py` certifies the binary32 kernels to `0.5 + 2^-18.7` ULP of
    /// the exact value, not to correct rounding: a value closer than that to a
    /// binary32 rounding boundary may take the neighbouring binary32 value, so
    /// the binary64 result narrowed is not a valid reference below one ULP.
    /// `narrow = -1.1265885e18` is such a value, `2.2e-7` ULP below the
    /// boundary, and the kernel is `3.8e-7` ULP above it.
    #[test]
    fn binary32_stays_within_the_certified_budget_of_the_binary64_kernel(narrow in any32()) {
        let wide = f64::from(narrow);
        prop_assert!(within32(
            EllipticIntegral::elliptic_k(narrow),
            EllipticIntegral::elliptic_k(wide),
            0.5
        ));
        prop_assert!(within32(
            EllipticIntegral::elliptic_e(narrow),
            EllipticIntegral::elliptic_e(wide),
            0.5
        ));
    }

    /// Arbitrary operands classify into the documented domain: NaN and
    /// $m > 1$ give NaN, $m = 1$ gives $(+\infty, 1)$, $m = -\infty$ gives
    /// $(+0, +\infty)$, and finite $m < 1$ gives finite positive results
    /// with $K \ge \pi/2 \iff m \ge 0$ up to the kernel ULP error.
    #[test]
    fn domain_classification(m in any64()) {
        let k = EllipticIntegral::elliptic_k(m);
        let e = EllipticIntegral::elliptic_e(m);
        if m.is_nan() || m > 1.0 {
            prop_assert!(k.is_nan() && e.is_nan(), "m={m}: K={k} E={e}");
        } else if m.to_bits() == 1.0_f64.to_bits() {
            prop_assert!(
                same64(k, f64::INFINITY) && same64(e, 1.0),
                "m={m}: K={k} E={e}"
            );
        } else if m.is_infinite() {
            prop_assert!(
                same64(k, 0.0) && same64(e, f64::INFINITY),
                "m={m}: K={k} E={e}"
            );
        } else {
            prop_assert!(k.is_finite() && e.is_finite(), "m={m}: K={k} E={e}");
            prop_assert!(k > 0.0 && e > 0.0, "m={m}: K={k} E={e}");
            // Eight ULPs of $\pi/2$.
            let tolerance = 8.0 * f64::from_bits(0x3cb0_0000_0000_0000);
            if m >= 0.0 {
                prop_assert!(k >= FRAC_PI_2 - tolerance, "m={m}: K={k}");
                prop_assert!(e <= FRAC_PI_2 + tolerance, "m={m}: E={e}");
                prop_assert!(e >= 1.0 - tolerance, "m={m}: E={e}");
            } else {
                prop_assert!(k <= FRAC_PI_2 + tolerance, "m={m}: K={k}");
                prop_assert!(e >= FRAC_PI_2 - tolerance, "m={m}: E={e}");
            }
        }
    }
}

#[test]
fn special_values_follow_the_contract() {
    assert!(EllipticIntegral::elliptic_k(f64::NAN).is_nan());
    assert!(EllipticIntegral::elliptic_e(f64::NAN).is_nan());
    assert!(EllipticIntegral::elliptic_k(f32::NAN).is_nan());
    assert!(EllipticIntegral::elliptic_e(f32::NAN).is_nan());
    for m in [1.5, 2.0, f64::INFINITY, f64::MAX] {
        assert!(EllipticIntegral::elliptic_k(m).is_nan(), "K({m})");
        assert!(EllipticIntegral::elliptic_e(m).is_nan(), "E({m})");
    }
    for m in [1.5_f32, 2.0_f32, f32::INFINITY, f32::MAX] {
        assert!(EllipticIntegral::elliptic_k(m).is_nan(), "K({m})");
        assert!(EllipticIntegral::elliptic_e(m).is_nan(), "E({m})");
    }
    assert!(same64(EllipticIntegral::elliptic_k(1.0), f64::INFINITY));
    assert!(same64(EllipticIntegral::elliptic_e(1.0), 1.0));
    assert!(same32(EllipticIntegral::elliptic_k(1.0_f32), f32::INFINITY));
    assert!(same32(EllipticIntegral::elliptic_e(1.0_f32), 1.0_f32));
    assert!(same64(EllipticIntegral::elliptic_k(f64::NEG_INFINITY), 0.0));
    assert!(same64(
        EllipticIntegral::elliptic_e(f64::NEG_INFINITY),
        f64::INFINITY
    ));
    assert!(same32(
        EllipticIntegral::elliptic_k(f32::NEG_INFINITY),
        0.0_f32
    ));
    assert!(same32(
        EllipticIntegral::elliptic_e(f32::NEG_INFINITY),
        f32::INFINITY
    ));
    // $m = \pm 0$ gives exactly $\pi/2$ for both integrals.
    for zero in [0.0, -0.0] {
        assert!(same64(EllipticIntegral::elliptic_k(zero), FRAC_PI_2));
        assert!(same64(EllipticIntegral::elliptic_e(zero), FRAC_PI_2));
    }
    // $\operatorname{RN}_{32}(\pi/2)$.
    let half_pi32 = f32::from_bits(0x3fc9_0fdb);
    for zero in [0.0_f32, -0.0_f32] {
        assert!(same32(EllipticIntegral::elliptic_k(zero), half_pi32));
        assert!(same32(EllipticIntegral::elliptic_e(zero), half_pi32));
    }
}

#[test]
fn reference_values_match_mpmath() {
    for &(word, k, e) in &REFERENCES {
        let m = f64::from_bits(word);
        let reference_k = f64::from_bits(k);
        let reference_e = f64::from_bits(e);
        let value_k = EllipticIntegral::elliptic_k(m);
        let value_e = EllipticIntegral::elliptic_e(m);
        assert!(
            within(value_k, reference_k, K_BOUND),
            "K({m}) = {value_k} against {reference_k}"
        );
        assert!(
            within(value_e, reference_e, E_BOUND),
            "E({m}) = {value_e} against {reference_e}"
        );
    }
}

#[test]
fn regimes_agree_at_their_boundaries() {
    // $1 - 2^{-10}$ (AGM below, series above) and $-1023$ (AGM above, series
    // below): the two regimes approximate the same continuous function. Near
    // $m = 1$ the slope $K' \approx 510$ legitimately moves $K$ by about 64
    // ULPs per ULP of $m$, so the agreement bound allows for that.
    for boundary in [
        f64::from_bits(0x3fef_f800_0000_0000),
        f64::from_bits(0xc08f_f800_0000_0000),
    ] {
        let k_boundary = EllipticIntegral::elliptic_k(boundary);
        let e_boundary = EllipticIntegral::elliptic_e(boundary);
        assert!(k_boundary.is_finite() && e_boundary.is_finite());
        for step in 1..=2_u64 {
            for side in [
                f64::from_bits(boundary.to_bits() - step),
                f64::from_bits(boundary.to_bits() + step),
            ] {
                let k = EllipticIntegral::elliptic_k(side);
                let e = EllipticIntegral::elliptic_e(side);
                assert!(k.is_finite() && e.is_finite());
                assert!(
                    within(k, k_boundary, 160.0),
                    "K discontinuity at {boundary}: {k} vs {k_boundary}"
                );
                assert!(
                    within(e, e_boundary, 32.0),
                    "E discontinuity at {boundary}: {e} vs {e_boundary}"
                );
            }
        }
    }
    // Next to $m = 1$ the kernel stays finite and $E \to 1$ (the true value
    // at `top` is $1 + 5$ ULPs, its mpmath reference in `REFERENCES`).
    let top = f64::from_bits(0x3fef_ffff_ffff_ffff);
    assert!(EllipticIntegral::elliptic_k(top).is_finite());
    assert!(within(
        EllipticIntegral::elliptic_e(top),
        f64::from_bits(0x3ff0_0000_0000_0005),
        E_BOUND
    ));
}
