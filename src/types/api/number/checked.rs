//! Checked Number arithmetic.
//!
//! Each operation follows the dispatch of its unchecked operator and applies
//! checked [`Real`] arithmetic to every component. It returns `None` when an
//! exact component exceeds the backend capacity or a divisor is an exact zero;
//! otherwise the result equals the unchecked operator.

use super::{Complex, ComplexArithmetic, Number, NumberRepr, NumberStorage, Real, RealArithmetic};

impl Number {
    /// `self + rhs`, or `None` on exact overflow.
    #[must_use]
    pub fn checked_add(&self, rhs: &Self) -> Option<Self> {
        Some(match (self.representation(), rhs.representation()) {
            (NumberRepr::Real(a), NumberRepr::Real(b)) => a.checked_add(b)?.into(),
            (NumberRepr::Complex(a), NumberRepr::Complex(b)) => a.checked_add(b)?.into(),
            (NumberRepr::Complex(value), NumberRepr::Real(scalar))
            | (NumberRepr::Real(scalar), NumberRepr::Complex(value)) => Complex {
                re: value.re.checked_add(scalar)?,
                im: value.im.clone(),
            }
            .into(),
        })
    }

    /// `self - rhs`, or `None` on exact overflow.
    #[must_use]
    pub fn checked_sub(&self, rhs: &Self) -> Option<Self> {
        Some(match (self.representation(), rhs.representation()) {
            (NumberRepr::Real(a), NumberRepr::Real(b)) => a.checked_sub(b)?.into(),
            (NumberRepr::Complex(a), NumberRepr::Complex(b)) => a.checked_sub(b)?.into(),
            (NumberRepr::Complex(value), NumberRepr::Real(scalar)) => Complex {
                re: value.re.checked_sub(scalar)?,
                im: value.im.clone(),
            }
            .into(),
            (NumberRepr::Real(scalar), NumberRepr::Complex(value)) => Complex {
                re: scalar.checked_sub(&value.re)?,
                im: value.im.checked_neg()?,
            }
            .into(),
        })
    }

    /// `self * rhs`, or `None` on exact overflow.
    #[must_use]
    pub fn checked_mul(&self, rhs: &Self) -> Option<Self> {
        Some(match (self.representation(), rhs.representation()) {
            (NumberRepr::Real(a), NumberRepr::Real(b)) => a.checked_mul(b)?.into(),
            (NumberRepr::Complex(a), NumberRepr::Complex(b)) => a.checked_mul(b)?.into(),
            (NumberRepr::Complex(value), NumberRepr::Real(scalar))
            | (NumberRepr::Real(scalar), NumberRepr::Complex(value)) => Complex {
                re: value.re.checked_mul(scalar)?,
                im: value.im.checked_mul(scalar)?,
            }
            .into(),
        })
    }

    /// `self / rhs`, or `None` for an exact zero divisor or on exact overflow.
    #[must_use]
    pub fn checked_div(&self, rhs: &Self) -> Option<Self> {
        Some(match (self.representation(), rhs.representation()) {
            (NumberRepr::Real(a), NumberRepr::Real(b)) => a.checked_div(b)?.into(),
            (NumberRepr::Complex(a), NumberRepr::Complex(b)) => a.checked_div(b)?.into(),
            (NumberRepr::Complex(value), NumberRepr::Real(scalar)) => {
                if scalar.is_zero() || !scalar.is_finite() {
                    value.checked_div(&Complex {
                        re: scalar.clone(),
                        im: Real::zero(),
                    })?
                } else {
                    Complex {
                        re: value.re.checked_div(scalar)?,
                        im: value.im.checked_div(scalar)?,
                    }
                }
                .into()
            }
            (NumberRepr::Real(scalar), NumberRepr::Complex(value)) => {
                if scalar.is_float() || value.re.is_float() || value.im.is_float() {
                    Complex {
                        re: scalar.clone(),
                        im: Real::zero(),
                    }
                    .checked_div(value)?
                } else {
                    // Exact scalars need no cross product with a zero imaginary part.
                    let norm = value
                        .re
                        .checked_mul(&value.re)?
                        .checked_add(&value.im.checked_mul(&value.im)?)?;
                    Complex {
                        re: scalar.checked_mul(&value.re)?.checked_div(&norm)?,
                        im: scalar
                            .checked_mul(&value.im)?
                            .checked_neg()?
                            .checked_div(&norm)?,
                    }
                }
                .into()
            }
        })
    }

    /// `-self`, or `None` when an exact component cannot be negated.
    #[must_use]
    pub fn checked_neg(&self) -> Option<Self> {
        Some(match self.representation() {
            NumberRepr::Real(value) => value.checked_neg()?.into(),
            NumberRepr::Complex(value) => value.checked_neg()?.into(),
        })
    }

    /// `self^exponent`, or `None` when an exact integer power overflows or
    /// divides by an exact zero.
    ///
    /// An exact base with an exact integer exponent uses repeated squaring with
    /// checked products; every other case equals [`Self::pow`].
    #[must_use]
    pub fn checked_pow(&self, exponent: &Self) -> Option<Self> {
        let NumberRepr::Real(Real::Int(power)) = exponent.representation() else {
            return Some(self.pow(exponent));
        };
        match self.representation() {
            NumberRepr::Real(base) if base.is_exact() => {
                RealArithmetic::exact_power(base, *power).map(Self::from)
            }
            NumberRepr::Complex(base) if base.re.is_exact() && base.im.is_exact() => {
                ComplexArithmetic::exact_power(base, *power).map(Self::from)
            }
            NumberRepr::Real(_) | NumberRepr::Complex(_) => Some(self.pow(exponent)),
        }
    }
}
