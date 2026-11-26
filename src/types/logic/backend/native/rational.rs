//! Exact rational arithmetic on reduced native fractions.
//!
//! The kernels cancel common factors before multiplying (Knuth, *The Art of
//! Computer Programming*, vol. 2, §4.5.1), so every gcd runs on native 64-bit
//! words and at most one remainder is 128-bit.

use core::{cmp::Ordering, num::NonZeroU64};

use crate::traits::NonZeroU64Ext;

use super::{IntMath, IntType, RationalConstruction, RationalType};

/// Native rational arithmetic with reduced signed/unsigned results.
///
/// Operands are reduced with positive denominators, and so are results; a
/// result outside native capacity is `None`.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct RationalMath;

impl RationalMath {
    /// Exact integer fraction.
    #[inline]
    #[must_use]
    pub const fn from_integer(value: IntType) -> RationalType {
        RationalType::from_integer(value)
    }

    /// Exact sum, or `None` when the reduced result exceeds native capacity.
    #[inline]
    #[must_use]
    pub fn checked_add(lhs: &RationalType, rhs: &RationalType) -> Option<RationalType> {
        Self::checked_sum(lhs, rhs, false)
    }

    /// Exact difference, or `None` when the reduced result exceeds native capacity.
    #[inline]
    #[must_use]
    pub fn checked_sub(lhs: &RationalType, rhs: &RationalType) -> Option<RationalType> {
        Self::checked_sum(lhs, rhs, true)
    }

    /// Exact product, or `None` when the reduced result exceeds native capacity.
    ///
    /// For `a/b` and `c/d`, cancelling `gcd(a, d)` and `gcd(c, b)` leaves
    /// coprime factors, so the product is already in lowest terms.
    #[must_use]
    pub fn checked_mul(lhs: &RationalType, rhs: &RationalType) -> Option<RationalType> {
        let (Some(left), Some(right)) = (
            NonZeroU64::new(lhs.numer().unsigned_abs()),
            NonZeroU64::new(rhs.numer().unsigned_abs()),
        ) else {
            return Some(RationalType::from_integer(0));
        };
        let (left_numer, right_denom) = left.cofactors(rhs.positive_denominator());
        let (right_numer, left_denom) = right.cofactors(lhs.positive_denominator());
        Self::signed(
            lhs.numer().is_negative() != rhs.numer().is_negative(),
            left_numer.checked_mul(right_numer)?,
            left_denom.checked_mul(right_denom)?,
        )
    }

    /// Exact quotient, or `None` for a zero divisor or a reduced result
    /// outside native capacity.
    ///
    /// For `(a/b)/(c/d) = (a d)/(b c)`, cancelling `gcd(a, c)` and `gcd(b, d)`
    /// leaves the quotient in lowest terms.
    #[must_use]
    pub fn checked_div(lhs: &RationalType, rhs: &RationalType) -> Option<RationalType> {
        let divisor = NonZeroU64::new(rhs.numer().unsigned_abs())?;
        let Some(dividend) = NonZeroU64::new(lhs.numer().unsigned_abs()) else {
            return Some(RationalType::from_integer(0));
        };
        let (left_numer, right_numer) = dividend.cofactors(divisor);
        let (left_denom, right_denom) = lhs
            .positive_denominator()
            .cofactors(rhs.positive_denominator());
        Self::signed(
            lhs.numer().is_negative() != rhs.numer().is_negative(),
            left_numer.checked_mul(right_denom)?,
            left_denom.checked_mul(right_numer)?,
        )
    }

    /// Exact negation, or `None` when the numerator is the backend minimum.
    #[inline]
    #[must_use]
    pub fn checked_neg(value: &RationalType) -> Option<RationalType> {
        let numerator = value.numer().checked_neg()?;
        // Negation preserves gcd(|numer|, denom) = 1 and the positive denominator.
        Some(RationalType::from_reduced(
            numerator,
            value.positive_denominator(),
        ))
    }

    /// Exact comparison without intermediate overflow.
    #[inline]
    #[must_use]
    pub fn cmp(lhs: &RationalType, rhs: &RationalType) -> Ordering {
        lhs.cmp(rhs)
    }

    /// Compares a rational with an integer using one signed cross-product.
    /// `|rhs| <= 2^63` and `denom <= 2^64-1`, so the product fits i128.
    #[inline]
    #[must_use]
    #[cfg_attr(
        target_pointer_width = "64",
        expect(
            clippy::trivially_copy_pass_by_ref,
            reason = "The integer arithmetic facade borrows operands independently of backend representation"
        )
    )]
    pub fn cmp_integer(lhs: &RationalType, rhs: &IntType) -> Ordering {
        i128::from(*lhs.numer()).cmp(&(i128::from(*rhs) * i128::from(*lhs.denom())))
    }

    /// Exact square root of a fraction whose reduced numerator and
    /// denominator are perfect squares.
    #[inline]
    #[must_use]
    pub fn perfect_square(value: &RationalType) -> Option<RationalType> {
        let numer = IntMath::perfect_square(value.numer())?;
        let denom = value.positive_denominator().perfect_square()?;
        // Coprime perfect squares have coprime roots; denom remains positive.
        Some(RationalType::from_reduced(numer, denom))
    }

    /// Exact real cube root of a fraction whose reduced numerator and
    /// denominator are perfect cubes.
    #[inline]
    #[must_use]
    pub fn perfect_cube(value: &RationalType) -> Option<RationalType> {
        let numer = IntMath::perfect_cube(value.numer())?;
        let denom = value.positive_denominator().perfect_cube()?;
        // Coprime perfect cubes have coprime roots; denom remains positive.
        Some(RationalType::from_reduced(numer, denom))
    }

    /// Henrici's sum (Knuth, vol. 2, §4.5.1). For `a/b ± c/d` with
    /// `g = gcd(b, d)`, the numerator `t = a(d/g) ± c(b/g)` is coprime to
    /// `b/g` and to `d/g`. Hence `gcd(t, b) = gcd(t, g)`, and dividing `t` and
    /// `b` by it leaves `t' / ((b/g2)(d/g))` in lowest terms.
    fn checked_sum(lhs: &RationalType, rhs: &RationalType, subtract: bool) -> Option<RationalType> {
        let (left_scale, right_scale) = rhs
            .positive_denominator()
            .cofactors(lhs.positive_denominator());
        // Each product of an i64 numerator and a u64 cofactor has magnitude
        // below 2^127. A combination outside i128 has magnitude at least 2^127,
        // so dividing it by a gcd below 2^64 cannot fit i64 either.
        let left = i128::from(*lhs.numer()) * i128::from(left_scale.get());
        let right = i128::from(*rhs.numer()) * i128::from(right_scale.get());
        let combined = if subtract {
            left.checked_sub(right)
        } else {
            left.checked_add(right)
        }?;
        let (numer, left_denom) = lhs.positive_denominator().reduce(combined);
        Some(RationalType::from_reduced(
            IntType::try_from(numer).ok()?,
            left_denom.checked_mul(left_scale)?,
        ))
    }

    /// The reduced fraction `±magnitude/denom`, or `None` when the signed
    /// numerator exceeds `i64`.
    #[inline]
    fn signed(negative: bool, magnitude: NonZeroU64, denom: NonZeroU64) -> Option<RationalType> {
        let numer = if negative {
            0_i64.checked_sub_unsigned(magnitude.get())
        } else {
            i64::try_from(magnitude.get()).ok()
        }?;
        Some(RationalType::from_reduced(numer, denom))
    }
}
