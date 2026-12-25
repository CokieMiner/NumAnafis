//! Complex `beta`: symmetry, conjugation, the gamma quotient, the real axes
//! against the real kernel, binary32 against binary64, special values, and
//! values against Arb.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    BetaFunction, ComplexBetaFunction, ComplexGammaFunction, ComplexProduct, ComplexQuotient,
    support::{CASES, binade64, mixed_within, same64, within32},
};

/// Two operands and the double words of the components of Arb's value.
type Case = ((f64, f64), (f64, f64), [u64; 4]);

/// Two operands and the components of Arb's value rounded to binary64.
type OverflowCase = ((f64, f64), (f64, f64), (f64, f64));

const INF: f64 = f64::INFINITY;

/// Independent Arb references for the signs and finite components near poles.
const POLE_OVERFLOW_CASES: [OverflowCase; 19] = [
    (
        (-1.020_377_191_045_831_3e8, 2.582_249_878_086_907_7e120),
        (-195.0, 4.055_004_537_348_359_4e-194),
        (INF, INF),
    ),
    (
        (7.159_124_326_740_191e-9, 2.582_249_878_086_91e120),
        (-5.0, 1.420_779_340_202_173_2e-262),
        (-INF, -INF),
    ),
    (
        (2.413_772_045_448_488_2e281, 4.959_925_820_783_817e238),
        (-26.0, 5.593_201_018_858_294e-217),
        (INF, -INF),
    ),
    (
        (-f64::from_bits(0x44f0_0000_0000_0000), 1.0 / 1024.0),
        (-16.0, f64::from_bits(0x2d30_0000_0000_0000)),
        (-INF, -INF),
    ),
    (
        (1.134_286_592_039_629_8e286, 7.901_061_223_063_612e34),
        (-194.000_000_081_140_5, 9.439_170_280_966_52e-139),
        (-INF, -INF),
    ),
    (
        (2.217_242_945_762_473e253, 3.096_568_837_290_849e171),
        (-141.000_000_001_136_44, 4.792_548_412_123_716_5e-57),
        (INF, INF),
    ),
    (
        (3.625_762_266_761_690_5e123, 7.388_727_063_687_144e28),
        (-1_561_362.279_200_949_7, 3.872_591_914_849_318_3e-121),
        (-INF, -INF),
    ),
    (
        (1.686_194_977_776_222_3e228, 8.627_394_067_141_71e68),
        (-51.594_093_490_097_7, 3.872_591_914_849_318e-121),
        (INF, -INF),
    ),
    (
        (-205_735_721_582.840_67, 3.872_591_914_849_321e-121),
        (4.818_430_005_550_514e215, 6.322_877_336_511_278e127),
        (-INF, -INF),
    ),
    (
        (-163.0, 9.124_197_456_384_63e-116),
        (-408_880_148.475_824_5, 2.582_249_878_086_909e120),
        (INF, INF),
    ),
    (
        (-139.000_000_017_780_28, 8.358_609_426_098_492e-75),
        (1_176_717_228_658.658_2, 3.872_591_914_849_319e-121),
        (INF, INF),
    ),
    (
        (4.327_687_125_902_378_4e199, 278_975_800_442_489.78),
        (-8.0, 6.623_148_744_080_08e-190),
        (INF, -INF),
    ),
    (
        (-111.0, 7.702_834_457_695_471e-293),
        (-145.0, 2.392_988_862_286_803_6e-157),
        (f64::from_bits(0xeb89_e9c0_8670_0ca8), -INF),
    ),
    (
        (-128.0, f64::from_bits(0x1689)),
        (-107.0, 7.606_748_999_030_393e-99),
        (f64::from_bits(0xfc38_30b9_c889_72a2), -INF),
    ),
    (
        (-110.0, 4.229_735_151_809_845_5e-287),
        (-124.0, 2.074_566_602_617_134_4e-114),
        (f64::from_bits(0xf211_a788_ea67_878e), -INF),
    ),
    (
        (-197.0, 2.269_780_735_164_631_8e-284),
        (-169.0, 3.619_776_106_518_672_4e-93),
        (f64::from_bits(0xfe19_4664_554f_1c16), -INF),
    ),
    (
        (-1.0, 2.039_743_376_288_854e-91),
        (-3.292_457_030_788_013e234, 1.163_600_962_872_759_6e27),
        (f64::from_bits(0xf131_75dd_2acb_6133), -INF),
    ),
    (
        (-4.726_402_596_889_58e192, 1.238_765_906_618_232_1e6),
        (-1.008_576_835_013_268_9e30, -3.636_446_198_848_918e18),
        (-INF, INF),
    ),
    (
        (-f64::from_bits(0x4c70_0000_0000_0000), f64::from_bits(1)),
        (5.0, 0.0),
        (-2.239_832_684_407_725_3e-300, -0.0),
    ),
];

/// $B(a, b)$ of binary64 components.
fn beta(a: (f64, f64), b: (f64, f64)) -> Complex<f64> {
    ComplexBetaFunction::beta(Complex { re: a.0, im: a.1 }, Complex { re: b.0, im: b.1 })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES >> 3))]

    /// $B(a, b) = B(b, a)$ and $B(\bar a, \bar b) = \overline{B(a, b)}$, bit for
    /// bit.
    #[test]
    fn beta_is_symmetric(
        a in binade64(-20..8), b in binade64(-20..8), c in binade64(-20..8), d in binade64(-20..8),
    ) {
        let value = beta((a, b), (c, d));
        let swapped = beta((c, d), (a, b));
        let mirror = beta((a, -b), (c, -d));
        prop_assert!(same64(value.re, swapped.re) && same64(value.im, swapped.im), "{value:?} against {swapped:?}");
        prop_assert!(same64(mirror.re, value.re) && same64(mirror.im, -value.im), "{value:?} against {mirror:?}");
    }

    /// $B(a, b) = \Gamma(a)\Gamma(b)/\Gamma(a + b)$ through the complex kernels
    /// for moderate operands, within $2^{-46}$ of $|B|$.
    #[test]
    fn beta_is_the_gamma_quotient(a in 1..8_u32, b in binade64(-4..2), c in 1..8_u32, d in binade64(-4..2)) {
        let (first, second) = (Complex { re: f64::from(a), im: b }, Complex { re: f64::from(c), im: d });
        let value = beta((first.re, first.im), (second.re, second.im));
        let numerator = ComplexProduct::product(ComplexGammaFunction::gamma(first), ComplexGammaFunction::gamma(second));
        let sum = Complex { re: first.re + second.re, im: first.im + second.im };
        let reference = ComplexQuotient::quotient(numerator, ComplexGammaFunction::gamma(sum));
        let size = reference.re.hypot(reference.im);
        let tolerance = f64::from_bits(0x3d10_0000_0000_0000) * size;
        prop_assert!((value.re - reference.re).abs() <= tolerance, "{value:?} against {reference:?}");
        prop_assert!((value.im - reference.im).abs() <= tolerance, "{value:?} against {reference:?}");
    }

    /// On the real axes the real beta, with the imaginary zero of the sum of
    /// the imaginary zeros.
    #[test]
    fn real_axes_match_the_real_kernel(a in binade64(-20..12), c in binade64(-20..12)) {
        let value = beta((a, 0.0), (c, -0.0));
        prop_assert!(same64(value.re, BetaFunction::beta(a, c)) && same64(value.im, 0.0), "B({a}, {c})");
    }

    /// Binary32 within $0.5 + 2^{-20}$ binary32 ULP of the binary64 kernel,
    /// plus $2^{-24}$ of $|B|$.
    #[test]
    fn binary32_agrees_with_binary64(a in binade64(-10..5), b in binade64(-10..5), c in binade64(-10..5), d in binade64(-10..5)) {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "Operands rounded to binary32"
        )]
        let (first, second) = (Complex { re: a as f32, im: b as f32 }, Complex { re: c as f32, im: d as f32 });
        let value = ComplexBetaFunction::beta(first, second);
        let reference = beta((f64::from(first.re), f64::from(first.im)), (f64::from(second.re), f64::from(second.im)));
        let size = reference.re.abs() + reference.im.abs();
        for (part, exact) in [(value.re, reference.re), (value.im, reference.im)] {
            let slack = (f64::from(part) - exact).abs() <= size * f64::from_bits(0x3e70_0000_0000_0000);
            prop_assert!(within32(part, exact, 1.0 / 1_048_576.0) || slack, "B({first:?}, {second:?})");
        }
    }
}

/// Special values and values against the double words of Arb, within half
/// an ULP plus $2^{-4}$ ULP of $|B|$.
#[test]
fn special_values_and_values_against_arb() {
    let undefined = beta((f64::NAN, 1.0), (1.0, 1.0));
    assert!(undefined.re.is_nan() && undefined.im.is_nan());
    let infinite = beta((f64::INFINITY, 1.0), (1.0, 1.0));
    assert!(infinite.re.is_nan() && infinite.im.is_nan());
    let zero_sum = beta((-1.5, 1.0), (-0.5, -1.0));
    assert!(same64(zero_sum.re, 0.0) && same64(zero_sum.im, 0.0));
    let flipped_zero_sum = beta((-3.596_334_543_740_928e31, -1.0), (3.0, 1.0));
    assert!(same64(flipped_zero_sum.re, 0.0) && same64(flipped_zero_sum.im, 0.0));
    let cases: [Case; 5] = [
        (
            (1.5, 0.5),
            (2.0, -1.0),
            [
                0x3fc7_4aee_ece1_d8c9,
                0x3c5d_5574_a97b_1a47,
                0x3f93_9625_9b4e_e35a,
                0x3c37_7531_eaf8_41a9,
            ],
        ),
        (
            (-1.5, 0.5),
            (3.0, 0.25),
            [
                0x4003_f567_1ae8_4588,
                0xbc94_0282_6b4d_d179,
                0x3ff6_362b_ffce_c266,
                0xbc9c_0a03_9045_2e37,
            ],
        ),
        (
            (80.0, 10.0),
            (70.0, -5.0),
            [
                0xb66b_c33e_3b33_b0fa,
                0xb308_220b_16e8_d772,
                0xb666_50f6_ec9b_db46,
                0xb30b_3510_f2ab_2329,
            ],
        ),
        (
            (1.0, f64::from_bits(0x4c70_0000_0000_0000)),
            (1.0, f64::from_bits(0x4910_0000_0000_0000)),
            [
                0x380e_1b5f_3986_2089,
                0x34a4_84c8_3a5f_6444,
                0xb80a_7f1f_cdba_f93d,
                0x349a_8055_5542_927f,
            ],
        ),
        (
            (-64.25, f64::from_bits(0x23d0_0000_0000_0000)),
            (f64::from_bits(0x3fd0_0000_0000_0040), 0.0),
            [
                0xbd16_b99c_a75e_f90e,
                0x3982_20ba_f28f_8175,
                0xa3f6_b99c_a75e_f955,
                0xa09c_8080_194c_85ca,
            ],
        ),
    ];
    for (a, b, [p, q, r, s]) in cases {
        let value = beta(a, b);
        let size = value.re.hypot(value.im);
        for (part, high, low) in [(value.re, p, q), (value.im, r, s)] {
            assert!(
                mixed_within(part, (f64::from_bits(high), f64::from_bits(low)), size),
                "B({a:?}, {b:?}) = {value:?}"
            );
        }
    }
}

/// The reciprocal identity, fixed-point reflection, and componentwise
/// overflow at tiny offsets from poles.
#[test]
fn tiny_pole_offsets() {
    let tiny = (
        f64::from_bits(0x0170_0000_0000_0000),
        f64::from_bits(0x20b0_0000_0000_0000),
    );
    let one = (1.0, 0.0);
    for value in [beta(tiny, one), beta(one, tiny)] {
        assert!(same64(value.re, 1.0), "{value:?}");
        assert!(
            same64(value.im, -f64::from_bits(0x5f30_0000_0000_0000)),
            "{value:?}"
        );
    }
    let origin = beta(tiny, (0.5, 0.0));
    assert!(origin.re.is_finite(), "{origin:?}");
    assert!(
        mixed_within(
            origin.im,
            (-f64::from_bits(0x5f30_0000_0000_0000), 0.0),
            origin.im.abs()
        ),
        "{origin:?}"
    );
    let value = beta((-200.0, f64::from_bits(0x1a70_0000_0000_0000)), (0.5, 0.0));
    let exact = (
        f64::from_bits(0xe524_69bf_c819_0174),
        f64::from_bits(0x61c6_a624_bbc4_79d8),
    );
    assert!(mixed_within(value.im, exact, exact.0.abs()), "{value:?}");

    for (a, b, (re, im)) in POLE_OVERFLOW_CASES {
        for (left, right) in [(a, b), (b, a)] {
            let upper = beta(left, right);
            assert!(
                same64(upper.re, re) && same64(upper.im, im),
                "{left:?}, {right:?}: {upper:?}"
            );
            let lower = beta((left.0, -left.1), (right.0, -right.1));
            assert!(
                same64(lower.re, re) && same64(lower.im, -im),
                "{left:?}, {right:?}: {lower:?}"
            );
        }
    }
}

/// The denominator exceeds the finite binary64 range, crosses from the
/// reflected to the direct Stirling series, or has widely separated operands.
#[test]
fn large_denominator_and_reflection_seam() {
    let magnitude = f64::MAX;
    let cases: [Case; 5] = [
        (
            (0.0, magnitude),
            (0.0, magnitude),
            [
                0x200c_3918_7acc_2f9d,
                0x9cae_1e57_66d9_8d16,
                0x1fd6_3608_ee31_3ac9,
                0x1c76_25a3_ec00_3766,
            ],
        ),
        (
            (-1.0, magnitude),
            (-1.0, magnitude),
            [
                0x202c_3918_7acc_2f9d,
                0x9cce_1e57_66d9_8d16,
                0x1ff6_3608_ee31_3ac9,
                0x1c96_25a3_ec00_3766,
            ],
        ),
        (
            (0.0, magnitude),
            (0.0, magnitude.next_down()),
            [
                0xa002_c1f6_70f4_0647,
                0x9ca9_267c_0265_40fd,
                0x2005_4507_3e5a_6fa2,
                0x9c9b_796f_c18e_4c69,
            ],
        ),
        (
            (-160.0, 32.0),
            (0.5, -0.125),
            [
                0x3fb3_96e0_27e7_1794,
                0x3c16_79fe_0abb_5c05,
                0xbfaa_882d_15f4_496b,
                0x3c49_0383_1c3e_74e6,
            ],
        ),
        (
            (-160.0, 32.0_f64.next_down()),
            (0.5, -0.125),
            [
                0x3fb3_96e0_27e7_1794,
                0xbc17_5f53_c4de_349c,
                0xbfaa_882d_15f4_496b,
                0x3c41_5f5f_83b7_538b,
            ],
        ),
    ];
    for (a, b, [p, q, r, s]) in cases {
        let value = beta(a, b);
        let size = f64::from_bits(p).hypot(f64::from_bits(r));
        for (part, high, low) in [(value.re, p, q), (value.im, r, s)] {
            assert!(
                mixed_within(part, (f64::from_bits(high), f64::from_bits(low)), size),
                "B({a:?}, {b:?}) = {value:?}"
            );
        }
    }
    let pole = beta((-magnitude, 1.0), (-magnitude, -1.0));
    assert!(same64(pole.re, 0.0) && same64(pole.im, 0.0));

    // Both inputs run enough ratio powers to exceed 256 nonzero additive words.
    // Arb encloses the log magnitude below -10^23 and determines both signs.
    let a = (
        f64::from_bits(0x4c70_0000_0000_0000),
        f64::from_bits(0x4c60_0000_0000_0000),
    );
    let b_re = f64::from_bits(0x4450_0000_0000_0000);
    for (b_im, re) in [(0x4430_0000_0000_0000, 0.0), (0x4440_0000_0000_0000, -0.0)] {
        let value = beta(a, (b_re, f64::from_bits(b_im)));
        assert!(same64(value.re, re) && same64(value.im, -0.0), "{value:?}");
    }

    // Finite sum whose unhalved TwoSum error overflows to NaN: must take the
    // halved path and overflow positively rather than returning signed zero.
    let overflow = beta(
        (-5.0e-324, magnitude),
        (-magnitude, -2.470_635_910_516_694e307),
    );
    assert!(
        same64(overflow.re, f64::INFINITY) && overflow.im.is_infinite(),
        "{overflow:?}"
    );
}
