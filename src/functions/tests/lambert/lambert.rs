//! Tests for the Lambert $W$ kernel: branch rounding, the defining identity
//! $we^{w} = z$ on well-conditioned operands, binary32 against binary64,
//! special values, exact branch indices, and hard-case reference values.

use proptest::prelude::*;

use super::{
    Exponential, LambertFunction, Rounding,
    support::{CASES, any32, any64, binade64, offset64, same32, same64, ulp, within, within32},
};

/// $-\operatorname{RN_{64}}(1/e)$: strictly below $-1/e$, so out of domain.
const BELOW_BRANCH: u64 = 0xbfd7_8b56_362c_ef38;

/// $-\operatorname{RN_{32}}(1/e)$: strictly below $-1/e$, so out of domain.
const BELOW_BRANCH32: u32 = 0xbebc_5ab2;

/// Words of $-1$, the rounded branch index of $W_{-1}$.
const NEGATIVE_ONE: u64 = 0xbff0_0000_0000_0000;
const NEGATIVE_ONE32: u32 = 0xbf80_0000;

/// Certified reference values as `(z, is_wm1, expected)` binary64 words across
/// every region of $W_{0}$ and $W_{-1}$ (near zero, subnormals, branch-point
/// neighbours, moderate intervals, and asymptotic extremes).
const REFERENCES: [(u64, bool, u64); 40] = [
    // $W_{0}$.
    (0x3ff0_0000_0000_0000, false, 0x3fe2_2609_af8e_9657), // $W_{0}(1) = \Omega$
    (0x3fe0_0000_0000_0000, false, 0x3fd6_82ce_1cad_d300), // $0.5$
    (0x4000_0000_0000_0000, false, 0x3feb_488b_5571_3c52), // $2$
    (0x4020_0000_0000_0000, false, 0x3ff9_b167_eb7b_83a0), // $8$
    (0x4059_0000_0000_0000, false, 0x400b_15c5_4147_2e67), // $100$
    (0x4202_a05f_2000_0000, false, 0x4034_0757_ed60_045b), // $10^{10}$
    (0x54b2_49ad_2594_c37d, false, 0x406c_1afa_ba5e_1a96), // $10^{100}$
    (0x7fe1_ccf3_85eb_c8a0, false, 0x4085_f521_826b_0b14), // $10^{308}$
    (0x7fef_ffff_ffff_ffff, false, 0x4085_f9d0_f6bb_80c7), // largest binary64
    (0xbfb9_9999_9999_999a, false, 0xbfbc_a10f_0037_3a29), // $-0.1$
    (0xbfc9_9999_9999_999a, false, 0xbfd0_9642_6398_65b6), // $-0.2$
    (0xbfd0_0000_0000_0000, false, 0xbfd6_dfb0_a612_bd03), // $-0.25$, region edge
    (0xbfd3_3333_3333_3333, false, 0xbfdf_525d_b815_078b), // $-0.3$
    (0xbfd6_6666_6666_6666, false, 0xbfe6_eeb4_86f7_22ad), // $-0.35$
    (0xbfd7_8b56_362c_ef37, false, 0xbfef_ffff_f7c8_996e), // least in-domain binary64
    (0xbfd7_8b56_362c_ef36, false, 0xbfef_ffff_f392_0739), // next above
    (0xbfd7_8b56_362c_a8da, false, 0xbfef_fffb_1c3b_138f), // $-1/e + 10^{-12}$
    (0xbfd7_8b52_046f_070b, false, 0xbfef_ece9_fc0a_aad2), // $-1/e + 10^{-6}$
    (0xbfd7_7af3_e859_fd8e, false, 0xbfed_b257_5050_6d9c), // $-1/e + 10^{-3}$
    (0x01a5_6e1f_c2f8_f359, false, 0x01a5_6e1f_c2f8_f359), // $10^{-300}$
    (0x0000_0000_0000_0001, false, 0x0000_0000_0000_0001), // least subnormal
    (0x81a5_6e1f_c2f8_f359, false, 0x81a5_6e1f_c2f8_f359), // $-10^{-300}$
    (0x8000_0000_0000_0001, false, 0x8000_0000_0000_0001), // negative least subnormal
    // $W_{-1}$.
    (0xbfd7_8b56_362c_ef37, true, 0xbff0_0000_041b_b34a), // least in-domain binary64
    (0xbfd7_8b56_362c_ef36, true, 0xbff0_0000_0636_fc65), // next above
    (0xbfd7_8b56_362c_a8da, true, 0xbff0_0002_71e2_b5fb), // $-1/e + 10^{-12}$
    (0xbfd7_8b52_046f_070b, true, 0xbff0_098e_cee4_3242), // $-1/e + 10^{-6}$
    (0xbfd7_7af3_e859_fd8e, true, 0xbff1_35b1_b89a_e868), // $-1/e + 10^{-3}$
    (0xbfd6_6666_6666_6666, true, 0xbff5_9871_1e10_33ff), // $-0.35$
    (0xbfd3_3333_3333_3333, true, 0xbffc_805b_402b_ff7f), // $-0.3$
    (0xbfd0_0000_0000_0000, true, 0xc001_39f1_58d4_a4d1), // $-0.25$, region edge
    (0xbfb9_9999_9999_999a, true, 0xc00c_9e01_e6bc_1fba), // $-0.1$
    (0xbf84_7ae1_47ae_147b, true, 0xc019_e41f_2986_89d0), // $-0.01$
    (0xbeb0_c6f7_a0b5_ed8d, true, 0xc030_a062_e32a_0c34), // $-10^{-6}$
    (0xbddb_7cdf_d9d7_bdbb, true, 0xc03a_4b94_c571_2cda), // $-10^{-10}$
    (0xab2b_ff2e_e48e_0530, true, 0xc06d_7713_bbc7_493c), // $-10^{-100}$
    (0x81a5_6e1f_c2f8_f359, true, 0xc085_ca95_0bbd_0767), // $-10^{-300}$
    (0x8000_1268_8b70_e62b, true, 0xc086_830c_9d3d_a3cc), // $-10^{-310}$
    (0x8000_0000_0000_07e8, true, 0xc087_3b82_1a6d_f697), // $-10^{-320}$
    (0x8000_0000_0000_0001, true, 0xc087_787e_12ed_944d), // negative least subnormal
];

/// The binary64 kernel at widened operands, rounded once to binary32.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Narrowing rounds the binary64 result to nearest binary32"
)]
fn narrow(value: f64) -> f32 {
    value as f32
}

/// Residual $we^{w} - z$ within a derivative-scaled tolerance.
fn residual_within(z: f64, w: f64) -> bool {
    let growth = Exponential::exp(w);
    let residual = w.mul_add(growth, -z);
    let slope = (growth * (w + 1.0)).abs();
    let tolerance = slope.mul_add(ulp(w), 2.0 * ulp(z));
    residual.abs() <= tolerance
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Branch rounding (nearest integer, ties away from zero) agrees with
    /// `lambert_w_branch` in both formats.
    #[test]
    fn branch_rounding_matches_the_validated_kernel(
        z in any64(),
        branch in any64(),
        narrow_z in any32(),
        narrow_branch in any32(),
    ) {
        let rounded = Rounding::round(branch);
        let value = z.lambert_w(branch);
        if rounded == 0.0 {
            prop_assert!(same64(value, z.lambert_w_branch(0)));
        } else if rounded.to_bits() == NEGATIVE_ONE {
            prop_assert!(same64(value, z.lambert_w_branch(-1)));
        } else {
            prop_assert!(value.is_nan(), "lambert_w({z:?}, {branch:?}) = {value:?}");
        }
        let rounded32 = Rounding::round(narrow_branch);
        let value32 = narrow_z.lambert_w(narrow_branch);
        if rounded32 == 0.0 {
            prop_assert!(same32(value32, narrow_z.lambert_w_branch(0)));
        } else if rounded32.to_bits() == NEGATIVE_ONE32 {
            prop_assert!(same32(value32, narrow_z.lambert_w_branch(-1)));
        } else {
            prop_assert!(value32.is_nan(), "lambert_w({narrow_z:?}, {narrow_branch:?}) = {value32:?}");
        }
    }

    /// Defining identity $we^{w} = z$ on well-conditioned $W_{0}$ operands.
    #[test]
    fn residual_identity_holds_on_w0(
        positive in prop_oneof![
            offset64(0..32),
            binade64(-20..100).prop_map(f64::abs),
            binade64(100..1000).prop_map(f64::abs),
        ],
        small_negative in (0.0_f64..0.2).prop_map(|x| -x),
    ) {
        for z in [positive, small_negative] {
            let w = z.lambert_w(0.0);
            prop_assert!(w.is_finite() && w > -1.0, "lambert_w({z:?}) = {w:?}");
            prop_assert!(
                residual_within(z, w),
                "lambert_w({z:?}) = {w:?}: residual outside derivative-scaled tolerance"
            );
        }
    }

    /// Defining identity $we^{w} = z$ on well-conditioned $W_{-1}$ operands.
    #[test]
    fn residual_identity_holds_on_wm1(
        z in prop_oneof![
            (1e-10_f64..0.2).prop_map(|x| -x),
            binade64(-40..-3).prop_map(|x| -x.abs()),
        ],
    ) {
        let w = z.lambert_w(-1.0);
        prop_assert!(w.is_finite() && w < -1.0, "lambert_w({z:?}, -1) = {w:?}");
        prop_assert!(
            residual_within(z, w),
            "lambert_w({z:?}, -1) = {w:?}: residual outside derivative-scaled tolerance"
        );
    }

    /// Binary32 agrees with the binary64 kernel at widened operands within 1 ULP
    /// (and matches NaN, infinities, and signed zeros bit-for-bit).
    #[test]
    fn binary32_matches_binary64(z in any32(), branch in any32()) {
        let value = z.lambert_w(branch);
        let wide = f64::from(z).lambert_w(f64::from(branch));
        let expected = narrow(wide);
        if value.is_finite() && wide.is_finite() && value != 0.0 && wide != 0.0 {
            prop_assert!(
                within32(value, wide, 0.5),
                "lambert_w({z:?}, {branch:?}) = {value:?} against {wide:?}"
            );
        } else {
            prop_assert!(
                same32(value, expected),
                "lambert_w({z:?}, {branch:?}) = {value:?} against {expected:?}"
            );
        }
    }
}

#[test]
fn special_values_follow_the_contract() {
    let negative_zero = f64::from_bits(1_u64 << 63);
    let negative_zero32 = f32::from_bits(1_u32 << 31);
    // NaN propagates on both branches in both formats.
    assert!(f64::NAN.lambert_w(0.0).is_nan() && f64::NAN.lambert_w(-1.0).is_nan());
    assert!(f32::NAN.lambert_w(0.0).is_nan() && f32::NAN.lambert_w(-1.0).is_nan());
    // $W_{0}$: $+\infty \to +\infty$, $-\infty \to$ NaN, $\pm 0$ kept.
    assert!(same64(f64::INFINITY.lambert_w(0.0), f64::INFINITY));
    assert!(f64::NEG_INFINITY.lambert_w(0.0).is_nan());
    assert!(same64(0.0_f64.lambert_w(0.0), 0.0));
    assert!(same64(negative_zero.lambert_w(0.0), negative_zero));
    assert!(same32(f32::INFINITY.lambert_w(0.0), f32::INFINITY));
    assert!(same32(0.0_f32.lambert_w(0.0), 0.0));
    assert!(same32(negative_zero32.lambert_w(0.0), negative_zero32));
    // $-\operatorname{RN}(1/e) < -1/e$ is strictly outside $[-1/e, \infty)$: NaN.
    assert!(f64::from_bits(BELOW_BRANCH).lambert_w(0.0).is_nan());
    assert!(f64::from_bits(BELOW_BRANCH).lambert_w(-1.0).is_nan());
    assert!(f32::from_bits(BELOW_BRANCH32).lambert_w(0.0).is_nan());
    assert!(f32::from_bits(BELOW_BRANCH32).lambert_w(-1.0).is_nan());
    assert!(f64::from_bits(BELOW_BRANCH + 1).lambert_w(0.0).is_nan());
    assert!(f64::from_bits(BELOW_BRANCH + 1).lambert_w(-1.0).is_nan());
    assert!(f32::from_bits(BELOW_BRANCH32 + 1).lambert_w(0.0).is_nan());
    assert!(f32::from_bits(BELOW_BRANCH32 + 1).lambert_w(-1.0).is_nan());
    // Least representable values strictly above $-1/e$ are in domain and finite.
    assert!(f64::from_bits(BELOW_BRANCH - 1).lambert_w(0.0).is_finite());
    assert!(f64::from_bits(BELOW_BRANCH - 1).lambert_w(-1.0).is_finite());
    assert!(f32::from_bits(BELOW_BRANCH32 - 1).lambert_w(0.0).is_finite());
    assert!(f32::from_bits(BELOW_BRANCH32 - 1).lambert_w(-1.0).is_finite());
    assert!((-1.0_f64).lambert_w(0.0).is_nan() && (-0.5_f64).lambert_w(-1.0).is_nan());
    // $W_{-1}$: $-\infty$ at $\pm 0$, NaN at positive $z$ and at $\pm\infty$.
    assert!(same64(0.0_f64.lambert_w(-1.0), f64::NEG_INFINITY));
    assert!(same64(negative_zero.lambert_w(-1.0), f64::NEG_INFINITY));
    assert!((1.0_f64).lambert_w(-1.0).is_nan());
    assert!(f64::INFINITY.lambert_w(-1.0).is_nan());
    assert!(f64::NEG_INFINITY.lambert_w(-1.0).is_nan());
    assert!(same32(0.0_f32.lambert_w(-1.0), f32::NEG_INFINITY));
    assert!(same32(negative_zero32.lambert_w(-1.0), f32::NEG_INFINITY));
    assert!((1.0_f32).lambert_w(-1.0).is_nan());
    assert!(f32::INFINITY.lambert_w(-1.0).is_nan());
    // Exact integer branches outside $\lbrace -1, 0\rbrace$, including `i64` extremes.
    for branch in [1_i64, -2, i64::MAX, i64::MIN] {
        assert!(1.0_f64.lambert_w_branch(branch).is_nan());
        assert!((-0.1_f64).lambert_w_branch(branch).is_nan());
        assert!(1.0_f32.lambert_w_branch(branch).is_nan());
    }
}

#[test]
fn branch_is_rounded_then_validated() {
    assert!(same64(1.0_f64.lambert_w(0.4), 1.0_f64.lambert_w(0.0)));
    assert!(same64(1.0_f64.lambert_w(-0.49), 1.0_f64.lambert_w(0.0)));
    assert!(same64((-0.1_f64).lambert_w(-0.6), (-0.1_f64).lambert_w(-1.0)));
    assert!(same64((-0.1_f64).lambert_w(-0.5), (-0.1_f64).lambert_w(-1.0)));
    assert!(same64((-0.1_f64).lambert_w(-1.4), (-0.1_f64).lambert_w(-1.0)));
    assert!(1.0_f64.lambert_w(0.5).is_nan());
    assert!(1.0_f64.lambert_w(1.0).is_nan());
    assert!(1.0_f64.lambert_w(-1.5).is_nan());
    assert!(1.0_f64.lambert_w(2.0).is_nan());
    assert!(1.0_f64.lambert_w(f64::NAN).is_nan());
    assert!(1.0_f64.lambert_w(f64::INFINITY).is_nan());
    assert!(1.0_f64.lambert_w(f64::NEG_INFINITY).is_nan());
    assert!(same32(1.0_f32.lambert_w(0.4), 1.0_f32.lambert_w(0.0)));
    assert!(same32((-0.1_f32).lambert_w(-0.6), (-0.1_f32).lambert_w(-1.0)));
    assert!(same32((-0.1_f32).lambert_w(-0.5), (-0.1_f32).lambert_w(-1.0)));
    assert!(1.0_f32.lambert_w(0.5).is_nan());
    assert!(1.0_f32.lambert_w(1.0).is_nan());
    assert!(1.0_f32.lambert_w(-1.5).is_nan());
    assert!(1.0_f32.lambert_w(f32::NAN).is_nan());
    assert!(1.0_f32.lambert_w(f32::INFINITY).is_nan());
    assert!(1.0_f32.lambert_w(f32::NEG_INFINITY).is_nan());
}

#[test]
fn hard_case_reference_values_meet_bound() {
    for &(word, negative, expected) in &REFERENCES {
        let z = f64::from_bits(word);
        let branch = if negative { -1.0 } else { 0.0 };
        let value = z.lambert_w(branch);
        assert!(
            within(value, f64::from_bits(expected), 0.5 + 1.0 / 128.0),
            "lambert_w({z:?}, {branch}) = {value:?}, expected {:?}",
            f64::from_bits(expected)
        );
    }
}
