//! Public real operators across native integer, rational, and float tiers.
//!
//! Integers wrap. Exact rational results that exceed native capacity, and any
//! float operand, give the float operation on the projected operands, so the
//! operators never panic.

use core::{
    fmt::{Display, Formatter, Result as FmtResult},
    ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign},
};

use super::{FloatMath, FloatType, IntMath, RationalMath, Real, RealProjection};

impl Add for &Real {
    type Output = Real;

    #[inline]
    fn add(self, rhs: Self) -> Real {
        match (self, rhs) {
            (Real::Int(a), Real::Int(b)) => Real::Int(IntMath::add(a, b)),
            (Real::Float(a), Real::Float(b)) => Real::Float(FloatMath::add(a, b)),
            _ => self.mixed_binary(rhs, Real::checked_add, FloatMath::add),
        }
    }
}

impl Add for Real {
    type Output = Self;

    #[inline]
    fn add(mut self, rhs: Self) -> Self {
        self += &rhs;
        self
    }
}

impl Add<&Self> for Real {
    type Output = Self;

    #[inline]
    fn add(mut self, rhs: &Self) -> Self {
        self += rhs;
        self
    }
}

impl Add<Real> for &Real {
    type Output = Real;

    #[inline]
    fn add(self, rhs: Real) -> Real {
        self + &rhs
    }
}

impl Sub for &Real {
    type Output = Real;

    #[inline]
    fn sub(self, rhs: Self) -> Real {
        match (self, rhs) {
            (Real::Int(a), Real::Int(b)) => Real::Int(IntMath::sub(a, b)),
            (Real::Float(a), Real::Float(b)) => Real::Float(FloatMath::sub(a, b)),
            _ => self.mixed_binary(rhs, Real::checked_sub, FloatMath::sub),
        }
    }
}

impl Sub for Real {
    type Output = Self;

    #[inline]
    fn sub(mut self, rhs: Self) -> Self {
        self -= &rhs;
        self
    }
}

impl Sub<&Self> for Real {
    type Output = Self;

    #[inline]
    fn sub(mut self, rhs: &Self) -> Self {
        self -= rhs;
        self
    }
}

impl Sub<Real> for &Real {
    type Output = Real;

    #[inline]
    fn sub(self, rhs: Real) -> Real {
        self - &rhs
    }
}

impl Mul for &Real {
    type Output = Real;

    #[inline]
    fn mul(self, rhs: Self) -> Real {
        match (self, rhs) {
            (Real::Int(a), Real::Int(b)) => Real::Int(IntMath::mul(a, b)),
            (Real::Float(a), Real::Float(b)) => Real::Float(FloatMath::mul(a, b)),
            _ => self.mixed_binary(rhs, Real::checked_mul, FloatMath::mul),
        }
    }
}

impl Mul for Real {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        &self * &rhs
    }
}

impl Mul<&Self> for Real {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: &Self) -> Self {
        &self * rhs
    }
}

impl Mul<Real> for &Real {
    type Output = Real;

    #[inline]
    fn mul(self, rhs: Real) -> Real {
        self * &rhs
    }
}

impl Div for &Real {
    type Output = Real;

    #[inline]
    fn div(self, rhs: Self) -> Real {
        if let (Real::Float(a), Real::Float(b)) = (self, rhs) {
            return Real::Float(FloatMath::div(a, b));
        }
        // An exact zero divisor declines the exact quotient and follows IEEE 754.
        self.mixed_binary(rhs, Real::checked_div, FloatMath::div)
    }
}

impl Div for Real {
    type Output = Self;

    #[inline]
    fn div(self, rhs: Self) -> Self {
        &self / &rhs
    }
}

impl Div<&Self> for Real {
    type Output = Self;

    #[inline]
    fn div(self, rhs: &Self) -> Self {
        &self / rhs
    }
}

impl Div<Real> for &Real {
    type Output = Real;

    #[inline]
    fn div(self, rhs: Real) -> Real {
        self / &rhs
    }
}

impl Neg for &Real {
    type Output = Real;

    #[inline]
    fn neg(self) -> Real {
        match self {
            Real::Int(value) => Real::Int(IntMath::wrapping_neg(value)),
            Real::Rational(value) => RationalMath::checked_neg(value).map_or_else(
                || Real::Float(FloatMath::neg(&self.float_value())),
                Real::from_rational,
            ),
            Real::Float(value) => Real::Float(FloatMath::neg(value)),
        }
    }
}

impl Neg for Real {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        -&self
    }
}

impl AddAssign<&Self> for Real {
    #[inline]
    fn add_assign(&mut self, rhs: &Self) {
        match (self, rhs) {
            (Self::Int(lhs), Self::Int(other)) => IntMath::add_assign(lhs, other),
            (Self::Float(lhs), other) => FloatMath::add_assign(lhs, &other.float_value()),
            (target, other) => *target = &*target + other,
        }
    }
}

impl AddAssign for Real {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self += &rhs;
    }
}

impl SubAssign<&Self> for Real {
    #[inline]
    fn sub_assign(&mut self, rhs: &Self) {
        match (self, rhs) {
            (Self::Int(lhs), Self::Int(other)) => IntMath::sub_assign(lhs, other),
            (Self::Float(lhs), other) => FloatMath::sub_assign(lhs, &other.float_value()),
            (target, other) => *target = &*target - other,
        }
    }
}

impl SubAssign for Real {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self -= &rhs;
    }
}

impl Real {
    /// Mixed-tier operation: the exact result when both operands are exact and
    /// it fits native capacity, otherwise the float operation on the projected
    /// operands. Kept out of line so the homogeneous operator arms inline.
    #[inline(never)]
    fn mixed_binary(
        &self,
        rhs: &Self,
        exact: impl FnOnce(&Self, &Self) -> Option<Self>,
        approximate: impl FnOnce(&FloatType, &FloatType) -> FloatType,
    ) -> Self {
        if self.is_exact()
            && rhs.is_exact()
            && let Some(result) = exact(self, rhs)
        {
            return result;
        }
        Self::Float(approximate(&self.float_value(), &rhs.float_value()))
    }
}

impl Display for Real {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self {
            Self::Int(value) => Display::fmt(value, f),
            Self::Rational(value) => Display::fmt(value, f),
            Self::Float(value) => Display::fmt(value, f),
        }
    }
}
