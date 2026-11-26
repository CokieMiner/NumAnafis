//! Checked real arithmetic.
//!
//! Integer and rational operands produce exact results, or `None` when the
//! result exceeds the backend capacity. A float operand follows IEEE 754, as
//! the unchecked operators do, and always succeeds.

use super::{FloatMath, IntMath, RationalMath, Real};

impl Real {
    /// `self + rhs`, or `None` when an exact sum exceeds the backend capacity.
    #[must_use]
    pub fn checked_add(&self, rhs: &Self) -> Option<Self> {
        match (self, rhs) {
            (Self::Int(a), Self::Int(b)) => IntMath::checked_add(a, b).map(Self::Int),
            (Self::Int(a), Self::Rational(b)) => {
                RationalMath::checked_add(&RationalMath::from_integer(*a), b)
                    .map(Self::from_rational)
            }
            (Self::Rational(a), Self::Int(b)) => {
                RationalMath::checked_add(a, &RationalMath::from_integer(*b))
                    .map(Self::from_rational)
            }
            (Self::Rational(a), Self::Rational(b)) => {
                RationalMath::checked_add(a, b).map(Self::from_rational)
            }
            (Self::Float(_), _) | (_, Self::Float(_)) => Some(self + rhs),
        }
    }

    /// `self - rhs`, or `None` when an exact difference exceeds the backend capacity.
    #[must_use]
    pub fn checked_sub(&self, rhs: &Self) -> Option<Self> {
        match (self, rhs) {
            (Self::Int(a), Self::Int(b)) => IntMath::checked_sub(a, b).map(Self::Int),
            (Self::Int(a), Self::Rational(b)) => {
                RationalMath::checked_sub(&RationalMath::from_integer(*a), b)
                    .map(Self::from_rational)
            }
            (Self::Rational(a), Self::Int(b)) => {
                RationalMath::checked_sub(a, &RationalMath::from_integer(*b))
                    .map(Self::from_rational)
            }
            (Self::Rational(a), Self::Rational(b)) => {
                RationalMath::checked_sub(a, b).map(Self::from_rational)
            }
            (Self::Float(_), _) | (_, Self::Float(_)) => Some(self - rhs),
        }
    }

    /// `self * rhs`, or `None` when an exact product exceeds the backend capacity.
    #[must_use]
    pub fn checked_mul(&self, rhs: &Self) -> Option<Self> {
        match (self, rhs) {
            (Self::Int(a), Self::Int(b)) => IntMath::checked_mul(a, b).map(Self::Int),
            (Self::Int(a), Self::Rational(b)) => {
                RationalMath::checked_mul(&RationalMath::from_integer(*a), b)
                    .map(Self::from_rational)
            }
            (Self::Rational(a), Self::Int(b)) => {
                RationalMath::checked_mul(a, &RationalMath::from_integer(*b))
                    .map(Self::from_rational)
            }
            (Self::Rational(a), Self::Rational(b)) => {
                RationalMath::checked_mul(a, b).map(Self::from_rational)
            }
            (Self::Float(_), _) | (_, Self::Float(_)) => Some(self * rhs),
        }
    }

    /// `self / rhs`, or `None` when the divisor is an exact zero or an exact
    /// quotient exceeds the backend capacity. A float divisor, including a
    /// float zero, follows IEEE 754.
    #[must_use]
    pub fn checked_div(&self, rhs: &Self) -> Option<Self> {
        match (self, rhs) {
            (_, Self::Float(_)) | (Self::Float(_), _) => {
                (rhs.is_float() || !rhs.is_zero()).then(|| self / rhs)
            }
            (Self::Int(a), Self::Int(b)) => RationalMath::checked_div(
                &RationalMath::from_integer(*a),
                &RationalMath::from_integer(*b),
            )
            .map(Self::from_rational),
            (Self::Int(a), Self::Rational(b)) => {
                RationalMath::checked_div(&RationalMath::from_integer(*a), b)
                    .map(Self::from_rational)
            }
            (Self::Rational(a), Self::Int(b)) => {
                RationalMath::checked_div(a, &RationalMath::from_integer(*b))
                    .map(Self::from_rational)
            }
            (Self::Rational(a), Self::Rational(b)) => {
                RationalMath::checked_div(a, b).map(Self::from_rational)
            }
        }
    }

    /// `-self`, or `None` when the exact negation exceeds the backend capacity.
    #[must_use]
    pub fn checked_neg(&self) -> Option<Self> {
        match self {
            Self::Int(value) => IntMath::checked_neg(value).map(Self::Int),
            Self::Rational(value) => RationalMath::checked_neg(value).map(Self::from_rational),
            Self::Float(value) => Some(Self::Float(FloatMath::neg(value))),
        }
    }
}
