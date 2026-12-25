//! Backend facade contracts: integer construction, exact roots, overflow, and
//! agreement with native integers in range; correctly rounded rational projection.

use core::num::NonZeroU64;

use proptest::prelude::*;

use crate::{
    traits::NonZeroU64Ext,
    types::{FloatMath, IntMath, RationalMath, RationalType},
};

#[test]
fn decimal_spellings_denote_exact_integers() {
    let int = IntMath::from_i64;
    assert_eq!(IntMath::from_decimal("42", false), Some(int(42)));
    assert_eq!(IntMath::from_decimal("42", true), Some(int(-42)));
    assert_eq!(IntMath::from_decimal("000", true), Some(int(0)));
    assert_eq!(
        IntMath::from_decimal("9223372036854775808", true),
        Some(int(i64::MIN))
    );
    for malformed in ["", "4a", "-1", "1_000"] {
        assert_eq!(IntMath::from_decimal(malformed, false), None);
    }
}

#[test]
fn exact_roots_and_lengths_accept_only_perfect_powers() {
    let int = IntMath::from_i64;
    assert_eq!(IntMath::perfect_square(&int(49)), Some(int(7)));
    assert_eq!(IntMath::perfect_square(&int(0)), Some(int(0)));
    assert_eq!(IntMath::perfect_square(&int(50)), None);
    assert_eq!(IntMath::perfect_square(&int(-4)), None);
    assert_eq!(IntMath::perfect_cube(&int(-27)), Some(int(-3)));
    assert_eq!(IntMath::perfect_cube(&i64::MIN), Some(-(1_i64 << 21)));
    assert_eq!(IntMath::perfect_cube(&i64::MAX), None);
    assert_eq!(NonZeroU64::MAX.perfect_cube(), None);
    assert_eq!(IntMath::perfect_cube(&int(0)), Some(int(0)));
    assert_eq!(IntMath::perfect_cube(&int(26)), None);
    assert_eq!(IntMath::perfect_hypot(&int(-3), &int(4)), Some(int(5)));
    assert_eq!(IntMath::perfect_hypot(&int(1), &int(1)), None);
    assert_eq!(
        IntMath::perfect_complex_sqrt(&int(3), &int(4)),
        Some((int(2), int(1)))
    );
    assert_eq!(
        IntMath::perfect_complex_sqrt(&int(-3), &int(-4)),
        Some((int(1), int(-2)))
    );
    assert_eq!(
        IntMath::perfect_complex_sqrt(&int(-4), &int(0)),
        Some((int(0), int(2)))
    );
    assert_eq!(IntMath::perfect_complex_sqrt(&int(2), &int(1)), None);
}

#[test]
fn native_overflow_wraps_or_declines() {
    assert_eq!(IntMath::checked_add(&i64::MAX, &1), None);
    assert_eq!(IntMath::add(&i64::MAX, &1), i64::MIN);
    assert_eq!(IntMath::checked_mul(&i64::MAX, &2), None);
    assert_eq!(IntMath::checked_neg(&i64::MIN), None);
    assert_eq!(IntMath::wrapping_neg(&i64::MIN), i64::MIN);
    assert_eq!(IntMath::from_decimal("9223372036854775808", false), None);
}

proptest! {
    #[test]
    fn arithmetic_matches_native_integers_in_range(left in any::<i32>(), right in any::<i32>()) {
        let int = IntMath::from_i64;
        let (a, b) = (i64::from(left), i64::from(right));
        let (x, y) = (int(a), int(b));
        prop_assert_eq!(IntMath::add(&x, &y), int(a + b));
        prop_assert_eq!(IntMath::sub(&x, &y), int(a - b));
        prop_assert_eq!(IntMath::mul(&x, &y), int(a * b));
        prop_assert_eq!(IntMath::checked_add(&x, &y), Some(int(a + b)));
        prop_assert_eq!(IntMath::checked_sub(&x, &y), Some(int(a - b)));
        prop_assert_eq!(IntMath::checked_mul(&x, &y), Some(int(a * b)));
        prop_assert_eq!(IntMath::checked_neg(&x), Some(int(-a)));
        prop_assert_eq!(IntMath::wrapping_neg(&x), int(-a));
        prop_assert_eq!(IntMath::cmp(&x, &y), a.cmp(&b));
        let mut accumulator = int(a);
        IntMath::add_assign(&mut accumulator, &y);
        prop_assert_eq!(&accumulator, &int(a + b));
        IntMath::sub_assign(&mut accumulator, &y);
        prop_assert_eq!(&accumulator, &x);
    }

    #[test]
    fn perfect_cubes_are_detected_exactly(root in -2_097_152_i64..2_097_152) {
        let int = IntMath::from_i64;
        let cube = root.pow(3);
        prop_assert_eq!(IntMath::perfect_cube(&int(cube)), Some(int(root)));
        if root.unsigned_abs() > 1 {
            prop_assert_eq!(IntMath::perfect_cube(&int(cube + 1)), None);
        }
    }
}

/// Lowest terms of `±numer/denom` by Euclid in u128, when they fit the native
/// rational; an independent oracle for the cross-cancelling kernels.
fn wide_reference(negative: bool, numer: u128, denom: u128) -> Option<(i64, u64)> {
    let (mut left, mut right) = (numer, denom);
    while let Some(remainder) = left.checked_rem(right) {
        (left, right) = (right, remainder);
    }
    let magnitude = u64::try_from(numer.checked_div(left)?).ok()?;
    let denominator = u64::try_from(denom.checked_div(left)?).ok()?;
    let signed = if negative {
        0_i64.checked_sub_unsigned(magnitude)?
    } else {
        i64::try_from(magnitude).ok()?
    };
    Some((signed, denominator))
}

/// Wide sign and magnitudes of `a/b ± c/d` over `b d`.
fn wide_sum(lhs: &RationalType, rhs: &RationalType, subtract: bool) -> (bool, u128, u128) {
    let a = u128::from(lhs.numer().unsigned_abs()) * u128::from(*rhs.denom());
    let b = u128::from(rhs.numer().unsigned_abs()) * u128::from(*lhs.denom());
    let a_negative = lhs.numer().is_negative();
    let b_negative = rhs.numer().is_negative() != subtract;
    let (negative, magnitude) = if a_negative == b_negative {
        (a_negative, a + b)
    } else if a >= b {
        (a_negative, a - b)
    } else {
        (b_negative, b - a)
    };
    (
        negative,
        magnitude,
        u128::from(*lhs.denom()) * u128::from(*rhs.denom()),
    )
}

fn check_rational_kernels(lhs: &RationalType, rhs: &RationalType) -> Result<(), TestCaseError> {
    let parts = |ratio: RationalType| (*ratio.numer(), *ratio.denom());
    let negative = lhs.numer().is_negative() != rhs.numer().is_negative();
    let (sum_sign, sum, sum_denom) = wide_sum(lhs, rhs, false);
    prop_assert_eq!(
        RationalMath::checked_add(lhs, rhs).map(parts),
        wide_reference(sum_sign, sum, sum_denom)
    );
    let (difference_sign, difference, difference_denom) = wide_sum(lhs, rhs, true);
    prop_assert_eq!(
        RationalMath::checked_sub(lhs, rhs).map(parts),
        wide_reference(difference_sign, difference, difference_denom)
    );
    let product = u128::from(lhs.numer().unsigned_abs()) * u128::from(rhs.numer().unsigned_abs());
    let product_denom = u128::from(*lhs.denom()) * u128::from(*rhs.denom());
    prop_assert_eq!(
        RationalMath::checked_mul(lhs, rhs).map(parts),
        wide_reference(negative, product, product_denom)
    );
    let quotient = u128::from(lhs.numer().unsigned_abs()) * u128::from(*rhs.denom());
    let quotient_denom = u128::from(*lhs.denom()) * u128::from(rhs.numer().unsigned_abs());
    let expected = (quotient_denom != 0)
        .then(|| wide_reference(negative, quotient, quotient_denom))
        .flatten();
    prop_assert_eq!(RationalMath::checked_div(lhs, rhs).map(parts), expected);
    Ok(())
}

/// Whether `value` is `numer/denom` rounded to nearest, ties to even, for a
/// normal result below one ULP of 2^11; the check runs in exact integers.
fn rounds_to_nearest_even(value: f64, numer: u64, denom: u64) -> bool {
    let bits = value.to_bits();
    let significand = u128::from((bits & ((1 << 52) - 1)) | (1 << 52));
    let scale = 1075 - ((bits >> 52) & 0x7ff);
    let target = u128::from(numer) << scale;
    let candidate = u128::from(denom) * significand;
    let twice_error = 2 * target.abs_diff(candidate);
    twice_error < u128::from(denom) || (twice_error == u128::from(denom) && significand & 1 == 0)
}

#[test]
fn rational_projection_rounds_once() {
    let ratio = |numer: i64, denom: u64| {
        FloatMath::from_ratio(
            &numer,
            NonZeroU64::new(denom).expect("nonzero test denominator"),
        )
    };
    // Separate conversions of these operands round twice and miss by one ULP.
    let cases = [
        (
            1_752_995_421_792_014_503,
            4_936_061_809_763_318_005,
            0x3fd6_ba9f_301e_a6d0_u64,
        ),
        (
            44_434_678_869_186_677,
            49_139_111_718_440_202,
            0x3fec_efb8_e2ce_d475,
        ),
        (
            587_355_766_552_735_909,
            84_155_495_593_813_548,
            0x401b_eaea_a394_4a53,
        ),
        (1_152_921_504_606_847_009, 3, 0x4395_5555_5555_5556),
    ];
    for (numer, denom, expected) in cases {
        assert_eq!(ratio(numer, denom).to_bits(), expected);
        assert_eq!(ratio(-numer, denom).to_bits(), expected | (1 << 63));
    }
    // Integers above 2^53 at the midpoint of two doubles round to the even one.
    assert_eq!(ratio((1 << 53) + 1, 1), 9_007_199_254_740_992.0);
    assert_eq!(ratio((1 << 53) + 3, 1), 9_007_199_254_740_996.0);
    assert_eq!(
        ratio(i64::MIN, 1).to_bits(),
        (-1.0_f64).to_bits() + (63 << 52)
    );
    assert_eq!(ratio(1, u64::MAX), 5.421_010_862_427_522e-20);
    assert_eq!(ratio(0, u64::MAX).to_bits(), 0);
}

/// Whether `value` is `numer/denom` rounded to nearest `f32`, ties to even,
/// for a normal result below one ULP of 2^41; the check runs in exact integers.
fn rounds_to_nearest_even_f32(value: f32, numer: u64, denom: u64) -> bool {
    let bits = value.to_bits();
    let significand = u128::from((bits & ((1 << 23) - 1)) | (1 << 23));
    let scale = 150_i32 - ((bits >> 23) & 0xff).cast_signed();
    let (target, candidate, unit) = if scale >= 0 {
        (
            u128::from(numer) << scale.cast_unsigned(),
            u128::from(denom) * significand,
            u128::from(denom),
        )
    } else {
        let shift = scale.unsigned_abs();
        (
            u128::from(numer),
            (u128::from(denom) * significand) << shift,
            u128::from(denom) << shift,
        )
    };
    let twice_error = 2 * target.abs_diff(candidate);
    twice_error < unit || (twice_error == unit && significand & 1 == 0)
}

#[test]
fn rational_and_integer_f32_projections_round_once() {
    // Exact integer strictly below an f32 midpoint whose f64 rounding lands on
    // that midpoint with an odd f32 significand: double-rounding via f64 misses by 1 ULP.
    let trap: i64 = (1_i64 << 62) + (1_i64 << 39) + (1_i64 << 38) - 512;
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "Demonstrates the exact difference between single-rounded sitofp and f64->f32 double rounding"
    )]
    let (single_expected, double_rounded) = (trap as f32, (trap as f64) as f32);
    assert_ne!(single_expected.to_bits(), double_rounded.to_bits());
    assert_eq!(
        FloatMath::from_int_f32(&trap).to_bits(),
        single_expected.to_bits()
    );
    assert_eq!(
        FloatMath::from_ratio_f32(&trap, NonZeroU64::MIN).to_bits(),
        single_expected.to_bits()
    );
}

proptest! {
    #[test]
    fn rational_kernels_match_the_wide_reference(
        a in any::<i64>(), b in 1_u64..=u64::MAX, c in any::<i64>(), d in 1_u64..=u64::MAX,
    ) {
        check_rational_kernels(
            &RationalType::from_parts(a, b).expect("positive denominator"),
            &RationalType::from_parts(c, d).expect("positive denominator"),
        )?;
    }

    #[test]
    fn moderate_rational_kernels_match_the_wide_reference(
        a in -(1_i64 << 32)..(1_i64 << 32), b in 1_u64..(1 << 32),
        c in -(1_i64 << 32)..(1_i64 << 32), d in 1_u64..(1 << 32),
    ) {
        check_rational_kernels(
            &RationalType::from_parts(a, b).expect("positive denominator"),
            &RationalType::from_parts(c, d).expect("positive denominator"),
        )?;
    }

    #[test]
    fn wide_rational_projection_is_correctly_rounded(
        numer in (1_u64 << 53)..(1_u64 << 63),
        denom in (1_u64 << 53)..=u64::MAX,
    ) {
        let signed = i64::try_from(numer).expect("numerator below 2^63");
        let nonzero = NonZeroU64::new(denom).expect("denominator above 2^53");
        let value = FloatMath::from_ratio(&signed, nonzero);
        prop_assert!(rounds_to_nearest_even(value, numer, denom));
        prop_assert_eq!(FloatMath::from_ratio(&-signed, nonzero).to_bits(), (-value).to_bits());
    }

    #[test]
    fn wide_rational_f32_projection_is_correctly_rounded(
        numer in (1_u64 << 24)..(1_u64 << 63),
        denom in (1_u64 << 24)..=u64::MAX,
    ) {
        let signed = i64::try_from(numer).expect("numerator below 2^63");
        let nonzero = NonZeroU64::new(denom).expect("denominator above 2^24");
        let value = FloatMath::from_ratio_f32(&signed, nonzero);
        prop_assert!(rounds_to_nearest_even_f32(value, numer, denom));
        prop_assert_eq!(FloatMath::from_ratio_f32(&-signed, nonzero).to_bits(), (-value).to_bits());
    }

    #[test]
    fn integer_projection_matches_native_conversion(value in any::<i64>()) {
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "the native conversion rounds to nearest, ties to even"
        )]
        let (native64, native32) = (value as f64, value as f32);
        prop_assert_eq!(FloatMath::from_ratio(&value, NonZeroU64::MIN).to_bits(), native64.to_bits());
        prop_assert_eq!(FloatMath::from_ratio_f32(&value, NonZeroU64::MIN).to_bits(), native32.to_bits());
    }
}
