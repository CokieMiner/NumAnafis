//! Public real representation, constructors, predicates, and projections.

use crate::traits::Numeric;

use super::{FloatMath, FloatType, IntType, RationalType, RealProjection};

/// A real component with exact integer and rational tiers.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Real {
    /// Exact native integer.
    Int(IntType),
    /// Reduced exact rational with unsigned positive denominator.
    /// Construct via [`Real::from_rational`] so denominator-one fractions
    /// normalize to [`Real::Int`].
    Rational(RationalType),
    /// Approximate value, including signed zeros, infinities, and NaNs.
    Float(FloatType),
}

impl From<IntType> for Real {
    #[inline]
    fn from(value: IntType) -> Self {
        Self::from_int(value)
    }
}

impl From<RationalType> for Real {
    #[inline]
    fn from(value: RationalType) -> Self {
        Self::from_rational(value)
    }
}

impl From<FloatType> for Real {
    #[inline]
    fn from(value: FloatType) -> Self {
        Self::from_float(value)
    }
}

impl Real {
    /// Exact zero.
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self::Int(0)
    }

    /// Exact one.
    #[inline]
    #[must_use]
    pub const fn one() -> Self {
        Self::Int(1)
    }

    /// Exact negative one.
    #[inline]
    #[must_use]
    pub const fn neg_one() -> Self {
        Self::Int(-1)
    }

    /// IEEE NaN.
    #[inline]
    #[must_use]
    pub const fn nan() -> Self {
        Self::Float(FloatMath::nan())
    }

    /// Approximate $\pi$.
    #[inline]
    #[must_use]
    pub const fn pi() -> Self {
        Self::Float(FloatMath::pi())
    }

    /// Approximate Euler's number $e$.
    #[inline]
    #[must_use]
    pub const fn e() -> Self {
        Self::Float(FloatMath::e())
    }

    /// Native machine epsilon.
    #[inline]
    #[must_use]
    pub const fn epsilon() -> Self {
        Self::Float(FloatMath::epsilon())
    }

    /// Exact native integer.
    #[inline]
    #[must_use]
    pub const fn from_int(value: IntType) -> Self {
        Self::Int(value)
    }

    /// Normalizes a denominator-one exact rational.
    #[inline]
    #[must_use]
    pub const fn from_rational(value: RationalType) -> Self {
        if value.is_int() {
            Self::Int(*value.numer())
        } else {
            Self::Rational(value)
        }
    }

    /// Approximate value; integral floats remain floats.
    #[inline]
    #[must_use]
    pub const fn from_float(value: FloatType) -> Self {
        Self::Float(value)
    }

    /// Whether the value is an exact integer or rational.
    #[inline]
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        !self.is_float()
    }

    /// Whether the reduced non-integral rational representation is active.
    #[inline]
    #[must_use]
    pub const fn is_rational(&self) -> bool {
        matches!(self, Self::Rational(value) if !value.is_int())
    }

    /// Whether the approximate representation is active.
    #[inline]
    #[must_use]
    pub const fn is_float(&self) -> bool {
        matches!(self, Self::Float(_))
    }

    /// Explicit projection to `f64`, rounded once from exact tiers.
    #[inline]
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        FloatMath::to_f64(&self.float_value())
    }

    /// Explicit projection to `f32`, rounded once from exact tiers.
    #[inline]
    #[must_use]
    pub fn to_f32(&self) -> f32 {
        self.float32_value()
    }

    /// Explicit conversion to the approximate representation.
    #[inline]
    #[must_use]
    pub fn to_float(&self) -> Self {
        Self::Float(self.float_value())
    }

    /// Truncating primitive projection with saturating float conversion.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Explicit truncating float-to-integer projection"
    )]
    #[inline]
    #[must_use]
    pub const fn to_int(&self) -> IntType {
        match self {
            Self::Int(value) => *value,
            Self::Rational(value) => value.to_integer(),
            Self::Float(value) => *value as i64,
        }
    }

    /// Whether the represented value is numerically zero.
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        match self {
            Self::Int(value) => *value == 0,
            Self::Rational(value) => *value.numer() == 0,
            Self::Float(value) => *value == 0.0,
        }
    }

    /// Whether the represented value is numerically one.
    #[inline]
    #[must_use]
    pub fn is_one(&self) -> bool {
        match self {
            Self::Int(value) => *value == 1,
            Self::Rational(value) => value.is_int() && *value.numer() == 1,
            Self::Float(value) => value.total_cmp(&1.0).is_eq(),
        }
    }

    /// Whether the represented value is numerically negative one.
    #[inline]
    #[must_use]
    pub fn is_neg_one(&self) -> bool {
        match self {
            Self::Int(value) => *value == -1,
            Self::Rational(value) => value.is_int() && *value.numer() == -1,
            Self::Float(value) => value.total_cmp(&-1.0).is_eq(),
        }
    }

    /// Whether the value is strictly negative; signed zero is excluded.
    #[inline]
    #[must_use]
    pub const fn is_negative(&self) -> bool {
        match self {
            Self::Int(value) => *value < 0,
            Self::Rational(value) => *value.numer() < 0,
            Self::Float(value) => *value < 0.0,
        }
    }

    /// Whether the value is strictly positive.
    #[inline]
    #[must_use]
    pub const fn is_positive(&self) -> bool {
        match self {
            Self::Int(value) => *value > 0,
            Self::Rational(value) => *value.numer() > 0,
            Self::Float(value) => *value > 0.0,
        }
    }

    /// Whether the value is NaN.
    #[inline]
    #[must_use]
    pub const fn is_nan(&self) -> bool {
        matches!(self, Self::Float(value) if value.is_nan())
    }

    /// Whether the value is infinite.
    #[inline]
    #[must_use]
    pub const fn is_infinite(&self) -> bool {
        matches!(self, Self::Float(value) if value.is_infinite())
    }

    /// Whether the value is finite.
    #[inline]
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        match self {
            Self::Float(value) => value.is_finite(),
            Self::Int(_) | Self::Rational(_) => true,
        }
    }

    /// Whether the represented value is integral, including finite integral floats.
    #[inline]
    #[must_use]
    pub fn is_int(&self) -> bool {
        match self {
            Self::Int(_) => true,
            Self::Rational(value) => value.is_int(),
            Self::Float(value) => value.is_finite() && Numeric::fract(value) == 0.0,
        }
    }
}
