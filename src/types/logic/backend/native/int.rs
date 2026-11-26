//! Native integer arithmetic and exact roots.

#![cfg_attr(
    target_pointer_width = "64",
    expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "Arithmetic facades accept borrowed operands so a multiprecision backend shares the same interface"
    )
)]

use core::{cmp::Ordering, num::NonZeroU64};

use crate::traits::NonZeroU64Ext;

use super::IntType;

/// Zero-sized namespace for integer arithmetic over [`IntType`].
///
/// Addition, subtraction, multiplication, and negation wrap on overflow in the
/// native backend.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct IntMath;

impl IntMath {
    /// Converts an `i64` into [`IntType`].
    #[inline]
    #[must_use]
    pub const fn from_i64(value: i64) -> IntType {
        value
    }

    /// Exact integer of the ASCII decimal `digits`, negated when `negative`,
    /// or `None` when it exceeds the backend range. Negation precedes the
    /// range check, so `i64::MIN` has a spelling.
    #[inline]
    #[must_use]
    pub fn from_decimal(digits: &str, negative: bool) -> Option<IntType> {
        let magnitude = digits.parse::<u64>().ok()?;
        if negative {
            0_i64.checked_sub_unsigned(magnitude)
        } else {
            i64::try_from(magnitude).ok()
        }
    }

    /// Adds two integers, wrapping on overflow.
    #[inline]
    #[must_use]
    pub const fn add(lhs: &IntType, rhs: &IntType) -> IntType {
        (*lhs).wrapping_add(*rhs)
    }

    /// Subtracts two integers, wrapping on overflow.
    #[inline]
    #[must_use]
    pub const fn sub(lhs: &IntType, rhs: &IntType) -> IntType {
        (*lhs).wrapping_sub(*rhs)
    }

    /// Multiplies two integers, wrapping on overflow.
    #[inline]
    #[must_use]
    pub const fn mul(lhs: &IntType, rhs: &IntType) -> IntType {
        (*lhs).wrapping_mul(*rhs)
    }

    /// Wrapping negation: `i64::MIN` wraps to itself (modular semantics).
    #[inline]
    #[must_use]
    pub const fn wrapping_neg(value: &IntType) -> IntType {
        (*value).wrapping_neg()
    }

    /// Updates an integer accumulator, wrapping on overflow.
    #[inline]
    pub const fn add_assign(lhs: &mut IntType, rhs: &IntType) {
        *lhs = Self::add(lhs, rhs);
    }

    /// Subtracts from an integer accumulator, wrapping on overflow.
    #[inline]
    pub const fn sub_assign(lhs: &mut IntType, rhs: &IntType) {
        *lhs = Self::sub(lhs, rhs);
    }

    /// Exact sum, or `None` when it exceeds the backend range.
    #[inline]
    #[must_use]
    pub const fn checked_add(lhs: &IntType, rhs: &IntType) -> Option<IntType> {
        lhs.checked_add(*rhs)
    }

    /// Exact difference, or `None` when it exceeds the backend range.
    #[inline]
    #[must_use]
    pub const fn checked_sub(lhs: &IntType, rhs: &IntType) -> Option<IntType> {
        lhs.checked_sub(*rhs)
    }

    /// Exact product, or `None` when it exceeds the backend range.
    #[inline]
    #[must_use]
    pub const fn checked_mul(lhs: &IntType, rhs: &IntType) -> Option<IntType> {
        lhs.checked_mul(*rhs)
    }

    /// Exact negation, or `None` for the backend minimum.
    #[inline]
    #[must_use]
    pub const fn checked_neg(value: &IntType) -> Option<IntType> {
        value.checked_neg()
    }

    /// Compares two integers.
    #[inline]
    #[must_use]
    pub fn cmp(lhs: &IntType, rhs: &IntType) -> Ordering {
        lhs.cmp(rhs)
    }

    /// Returns the integer square root if `value` is a perfect square.
    #[inline]
    #[must_use]
    pub fn perfect_square(value: &IntType) -> Option<IntType> {
        if *value < 0 {
            return None;
        }
        // The argument is nonnegative and its integer square root fits i64.
        let root = value.cast_unsigned().isqrt().cast_signed();
        (root * root == *value).then_some(root)
    }

    /// Returns the integer cube root if `value` is a perfect cube.
    #[inline]
    #[must_use]
    pub fn perfect_cube(value: &IntType) -> Option<IntType> {
        let Some(magnitude) = NonZeroU64::new(value.unsigned_abs()) else {
            return Some(0);
        };
        magnitude.perfect_cube().map(|root| {
            // Cube roots of native integer magnitudes fit in the signed backend.
            let signed = root.get().cast_signed();
            if *value < 0 { -signed } else { signed }
        })
    }

    /// Exact length of an integer pair, when the result fits the integer backend.
    #[inline]
    #[must_use]
    pub fn perfect_hypot(re: &IntType, im: &IntType) -> Option<IntType> {
        let squared = u128::from(re.unsigned_abs()).pow(2) + u128::from(im.unsigned_abs()).pow(2);
        let root = squared.isqrt();
        if root * root != squared {
            return None;
        }
        IntType::try_from(root).ok()
    }

    /// Returns an exact principal square root of a Gaussian integer.
    ///
    /// For `z = a + bi`, an integer root `u + vi` must satisfy
    /// `u² = (|z| + a) / 2` and `v² = (|z| - a) / 2`, with the sign of
    /// `v` selected by `b`. The norm and both intermediate sums are widened
    /// before any narrowing conversion, so values whose exact root fits in
    /// `IntType` cannot overflow the calculation.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Native component magnitudes are at most 2^63; accepted Gaussian square-root components are below 2^33 and fit i64"
    )]
    #[must_use]
    pub fn perfect_complex_sqrt(re: &IntType, im: &IntType) -> Option<(IntType, IntType)> {
        let real_magnitude = u128::from(re.unsigned_abs());
        let imaginary_magnitude = u128::from(im.unsigned_abs());
        // Each square is at most 2^126 and their sum at most 2^127.
        let norm = real_magnitude * real_magnitude + imaginary_magnitude * imaginary_magnitude;
        let magnitude_root = norm.isqrt();
        if magnitude_root * magnitude_root != norm {
            return None;
        }

        let magnitude = magnitude_root.cast_signed();
        let real = i128::from(*re);
        // An accepted exact norm is >= |re|; both sums are nonnegative and
        // below 2^65. Parity, unlike nonnegativity, remains a real precondition.
        let twice_real = magnitude + real;
        let twice_imaginary = magnitude - real;
        if twice_real & 1 != 0 || twice_imaginary & 1 != 0 {
            return None;
        }

        let real_squared = (twice_real >> 1).cast_unsigned();
        let imaginary_squared = (twice_imaginary >> 1).cast_unsigned();
        let real_root_wide = real_squared.isqrt();
        let imaginary_root_wide = imaginary_squared.isqrt();
        if real_root_wide * real_root_wide != real_squared
            || imaginary_root_wide * imaginary_root_wide != imaginary_squared
        {
            return None;
        }

        let real_root = real_root_wide as i64;
        let imaginary_root_unsigned = imaginary_root_wide as i64;
        let imaginary_root = if *im < 0 {
            -imaginary_root_unsigned
        } else {
            imaginary_root_unsigned
        };
        Some((real_root, imaginary_root))
    }
}
