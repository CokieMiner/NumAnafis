//! Native floating-point arithmetic, single-rounding conversions, and constants.

#![cfg_attr(
    target_pointer_width = "64",
    expect(
        clippy::trivially_copy_pass_by_ref,
        reason = "Arithmetic facades accept borrowed operands so a multiprecision backend shares the same interface"
    )
)]

use core::{
    cmp::Ordering,
    f64::consts::{E, PI},
    num::NonZeroU64,
};

use super::{FloatType, IntType, RationalConstruction, RationalType};

/// Primitive arithmetic, single-rounding projections, and machine constants for the float backend.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct FloatMath;

impl FloatMath {
    /// Explicit projection to the primitive `f64` representation.
    #[inline]
    #[must_use]
    pub const fn to_f64(value: &FloatType) -> f64 {
        *value
    }

    /// Explicit narrowing projection to `f32`.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Explicit narrowing float projection"
    )]
    #[inline]
    #[must_use]
    pub const fn to_f32(value: &FloatType) -> f32 {
        *value as f32
    }

    /// Backend NaN.
    #[inline]
    #[must_use]
    pub const fn nan() -> FloatType {
        f64::NAN
    }

    /// Backend approximation to $\pi$.
    #[inline]
    #[must_use]
    pub const fn pi() -> FloatType {
        PI
    }

    /// Backend approximation to Euler's number $e$.
    #[inline]
    #[must_use]
    pub const fn e() -> FloatType {
        E
    }

    /// Machine epsilon of the active backend.
    #[inline]
    #[must_use]
    pub const fn epsilon() -> FloatType {
        f64::EPSILON
    }

    /// The binary64 value nearest to the decimal `spelling` (ties to even),
    /// negated when `negative`, or `None` when the spelling is malformed or
    /// the value is not finite.
    #[inline]
    #[must_use]
    pub fn from_decimal(spelling: &str, negative: bool) -> Option<FloatType> {
        let magnitude = spelling
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())?;
        Some(if negative { -magnitude } else { magnitude })
    }

    /// Total order of approximate backend values, including signed zeros and NaNs.
    #[inline]
    #[must_use]
    pub fn total_cmp(lhs: &FloatType, rhs: &FloatType) -> Ordering {
        lhs.total_cmp(rhs)
    }

    /// Sign bit, including negative zero.
    #[inline]
    #[must_use]
    pub const fn is_sign_negative(value: &FloatType) -> bool {
        value.is_sign_negative()
    }

    /// Approximate addition.
    #[inline]
    #[must_use]
    pub fn add(lhs: &FloatType, rhs: &FloatType) -> FloatType {
        lhs + rhs
    }

    /// Approximate subtraction.
    #[inline]
    #[must_use]
    pub fn sub(lhs: &FloatType, rhs: &FloatType) -> FloatType {
        lhs - rhs
    }

    /// Approximate multiplication.
    #[inline]
    #[must_use]
    pub fn mul(lhs: &FloatType, rhs: &FloatType) -> FloatType {
        lhs * rhs
    }

    /// Approximate division.
    #[inline]
    #[must_use]
    pub fn div(lhs: &FloatType, rhs: &FloatType) -> FloatType {
        lhs / rhs
    }

    /// Approximate negation.
    #[inline]
    #[must_use]
    pub fn neg(value: &FloatType) -> FloatType {
        -value
    }

    /// Updates an approximate accumulator in place.
    #[inline]
    pub fn add_assign(lhs: &mut FloatType, rhs: &FloatType) {
        *lhs += rhs;
    }

    /// Subtracts from an approximate accumulator in place.
    #[inline]
    pub fn sub_assign(lhs: &mut FloatType, rhs: &FloatType) {
        *lhs -= rhs;
    }

    /// Converts an exact integer to the approximate backend, rounding once.
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "Explicit approximate projection rounds integers once to f64"
    )]
    #[inline]
    #[must_use]
    pub const fn from_int(value: &IntType) -> FloatType {
        *value as FloatType
    }

    /// Converts an exact integer to `f32`, rounding once (ties to even).
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "Explicit approximate projection rounds integers once to f32"
    )]
    #[inline]
    #[must_use]
    pub const fn from_int_f32(value: &IntType) -> f32 {
        *value as f32
    }

    /// Rounds a reduced rational once to the active float backend.
    #[inline]
    #[must_use]
    pub fn from_rational(value: &RationalType) -> FloatType {
        Self::from_ratio(value.numer(), value.positive_denominator())
    }

    /// Rounds a reduced rational once to `f32`.
    #[inline]
    #[must_use]
    pub fn from_rational_f32(value: &RationalType) -> f32 {
        Self::from_ratio_f32(value.numer(), value.positive_denominator())
    }

    /// The rational `numer/denom` rounded once to the nearest binary64, ties
    /// to even.
    ///
    /// Operands of at most 53 bits convert exactly, so one IEEE division rounds
    /// correctly; wider operands use [`Self::wide_ratio`].
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "Operands of at most 53 bits convert to f64 without rounding"
    )]
    #[inline]
    #[must_use]
    pub fn from_ratio(numer: &IntType, denom: NonZeroU64) -> FloatType {
        let magnitude = numer.unsigned_abs();
        let divisor = denom.get();
        if magnitude == 0 || magnitude.max(divisor) <= 1 << 53 {
            return *numer as FloatType / divisor as FloatType;
        }
        let (significand, exponent) = Self::wide_ratio::<53>(magnitude, divisor);
        // The value is significand * 2^exponent with significand in [2^52, 2^53),
        // so the biased exponent exponent + 52 + 1023 lies in [959, 1087].
        let biased = u64::from((exponent + 1075).cast_unsigned());
        let fraction = significand & ((1 << 52) - 1);
        let sign = u64::from(numer.is_negative()) << 63;
        f64::from_bits(sign | biased << 52 | fraction)
    }

    /// The rational `numer/denom` rounded once to the nearest binary32, ties
    /// to even.
    ///
    /// Operands of at most 24 bits convert without rounding, so one IEEE
    /// division rounds once; wider operands use [`Self::wide_ratio`].
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "Operands of at most 24 bits convert to f32 without rounding; wide significands are below 2^24"
    )]
    #[inline]
    #[must_use]
    pub fn from_ratio_f32(numer: &IntType, denom: NonZeroU64) -> f32 {
        let magnitude = numer.unsigned_abs();
        let divisor = denom.get();
        if magnitude == 0 || magnitude.max(divisor) <= 1 << 24 {
            return *numer as f32 / divisor as f32;
        }
        let (significand, exponent) = Self::wide_ratio::<24>(magnitude, divisor);
        // Quotient magnitudes lie in (2^-64, 2^63], so biased exponent + 23 + 127
        // lies in [63, 190], strictly inside the normal binary32 range.
        let biased = (exponent + 150).cast_unsigned();
        let fraction = (significand as u32) & ((1 << 23) - 1);
        let sign = u32::from(numer.is_negative()) << 31;
        f32::from_bits(sign | biased << 23 | fraction)
    }

    /// Correctly rounded `BITS`-bit significand and binary exponent of
    /// `magnitude/divisor` (`magnitude * divisor > 0`).
    ///
    /// The operands are scaled by `2^shift` so that the integer quotient holds
    /// `BITS + 1` or `BITS + 2` bits; its low bits and the remainder decide
    /// ties-to-even rounding.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::integer_division,
        reason = "The scaled quotient truncates and its remainder is the sticky bit; the rounded significand is at most 2^BITS and fits u64"
    )]
    #[cold]
    fn wide_ratio<const BITS: u32>(magnitude: u64, divisor: u64) -> (u64, i32) {
        // n/d lies in (2^(bits(n)-bits(d)-1), 2^(bits(n)-bits(d)+1)), so the
        // quotient scaled by 2^shift lies in [2^BITS, 2^(BITS+2)). The scaled
        // dividend has at most (BITS + 1) + 64 <= 118 bits.
        let shift = BITS.cast_signed() + 1 + magnitude.leading_zeros().cast_signed()
            - divisor.leading_zeros().cast_signed();
        let (dividend, scaled_divisor) = if shift >= 0 {
            (
                u128::from(magnitude) << shift.cast_unsigned(),
                u128::from(divisor),
            )
        } else {
            (
                u128::from(magnitude),
                u128::from(divisor) << shift.unsigned_abs(),
            )
        };
        let quotient = dividend / scaled_divisor;
        let sticky = dividend % scaled_divisor != 0;
        // One or two quotient bits lie below the BITS-bit significand.
        let extra = (128 - BITS) - quotient.leading_zeros();
        let half = 1_u128 << (extra - 1);
        let discarded = quotient & ((half << 1) - 1);
        let mut significand = (quotient >> extra) as u64;
        if discarded > half || (discarded == half && (sticky || significand & 1 != 0)) {
            significand += 1;
        }
        let mut exponent = extra.cast_signed() - shift;
        if significand == 1_u64 << BITS {
            significand >>= 1;
            exponent += 1;
        }
        (significand, exponent)
    }
}
