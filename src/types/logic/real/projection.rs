//! Checked integer rounding and native approximate projection of real components.

use crate::traits::Numeric;

use super::{FloatMath, FloatType, Real, RealProjection};

impl RealProjection for Real {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "A rounded native float in [-2^63, 2^63) is an exactly representable i64"
    )]
    #[inline]
    fn rounded_integer(&self) -> Option<i64> {
        match self {
            Self::Int(integer) => Some(*integer),
            // A rational's magnitude is at most 2^63. Denominator one already
            // fits i64; a larger denominator leaves enough room to round away.
            Self::Rational(value) => Some(*value.round().numer()),
            Self::Float(value) => {
                let rounded = Numeric::round(value);
                let upper = f64::from_bits(0x43e0_0000_0000_0000);
                // The half-open range rejects NaNs, infinities, and saturation.
                if !(-upper..upper).contains(&rounded) {
                    return None;
                }
                Some(rounded as i64)
            }
        }
    }

    #[inline]
    fn float_value(&self) -> FloatType {
        match self {
            Self::Int(value) => FloatMath::from_int(value),
            Self::Rational(value) => FloatMath::from_rational(value),
            Self::Float(value) => *value,
        }
    }

    #[inline]
    fn float32_value(&self) -> f32 {
        match self {
            Self::Int(value) => FloatMath::from_int_f32(value),
            Self::Rational(value) => FloatMath::from_rational_f32(value),
            Self::Float(value) => FloatMath::to_f32(value),
        }
    }

    fn unit_root(&self) -> FloatType {
        let unit = if self.is_negative() {
            Self::neg_one()
        } else {
            Self::one()
        };
        let difference = (self - &unit).abs().to_f64();
        let sum = self.float_value().abs() + 1.0;
        Numeric::sqrt(&(difference * sum))
    }
}
