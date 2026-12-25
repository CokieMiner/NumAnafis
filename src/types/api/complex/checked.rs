//! Checked complex arithmetic.
//!
//! Each component uses the checked [`Real`] operations, so an exact component
//! that exceeds the backend capacity yields `None`. Results equal the
//! unchecked operators whenever every component succeeds.

use super::{Complex, ComplexStorage, Real};

impl Complex {
    /// `(a + bi) + (c + di) = (a + c) + (b + d)i`, or `None` on exact overflow.
    #[inline]
    #[must_use]
    pub fn checked_add(&self, rhs: &Self) -> Option<Self> {
        Some(Self {
            re: self.re.checked_add(&rhs.re)?,
            im: self.im.checked_add(&rhs.im)?,
        })
    }

    /// `(a + bi) - (c + di) = (a - c) + (b - d)i`, or `None` on exact overflow.
    #[inline]
    #[must_use]
    pub fn checked_sub(&self, rhs: &Self) -> Option<Self> {
        Some(Self {
            re: self.re.checked_sub(&rhs.re)?,
            im: self.im.checked_sub(&rhs.im)?,
        })
    }

    /// `(a + bi)(c + di) = (ac - bd) + (ad + bc)i`, or `None` on exact overflow.
    /// Float components use the same scaled native product as the unchecked operator.
    #[inline]
    #[must_use]
    pub fn checked_mul(&self, rhs: &Self) -> Option<Self> {
        if self.re.is_float() || self.im.is_float() || rhs.re.is_float() || rhs.im.is_float() {
            let product = self.float_components() * rhs.float_components();
            return Some(Self {
                re: Real::from_float(product.re),
                im: Real::from_float(product.im),
            });
        }
        let re = self
            .re
            .checked_mul(&rhs.re)?
            .checked_sub(&self.im.checked_mul(&rhs.im)?)?;
        let im = self
            .re
            .checked_mul(&rhs.im)?
            .checked_add(&self.im.checked_mul(&rhs.re)?)?;
        Some(Self { re, im })
    }

    /// `(a + bi) / (c + di) = ((ac + bd) + (bc - ad)i) / (c^2 + d^2)`, or `None`
    /// for an exact zero divisor or on exact overflow. Float components use the
    /// same scaled native division as the unchecked operator.
    #[must_use]
    pub fn checked_div(&self, rhs: &Self) -> Option<Self> {
        if self.re.is_float() || self.im.is_float() || rhs.re.is_float() || rhs.im.is_float() {
            let quotient = self.float_components() / rhs.float_components();
            return Some(Self {
                re: Real::from_float(quotient.re),
                im: Real::from_float(quotient.im),
            });
        }
        if matches!(rhs.im, Real::Int(0)) {
            return Some(Self {
                re: self.re.checked_div(&rhs.re)?,
                im: self.im.checked_div(&rhs.re)?,
            });
        }
        let norm = rhs
            .re
            .checked_mul(&rhs.re)?
            .checked_add(&rhs.im.checked_mul(&rhs.im)?)?;
        let re = self
            .re
            .checked_mul(&rhs.re)?
            .checked_add(&self.im.checked_mul(&rhs.im)?)?
            .checked_div(&norm)?;
        let im = self
            .im
            .checked_mul(&rhs.re)?
            .checked_sub(&self.re.checked_mul(&rhs.im)?)?
            .checked_div(&norm)?;
        Some(Self { re, im })
    }

    /// `-(a + bi) = -a - bi`, or `None` when an exact component cannot be negated.
    #[inline]
    #[must_use]
    pub fn checked_neg(&self) -> Option<Self> {
        Some(Self {
            re: self.re.checked_neg()?,
            im: self.im.checked_neg()?,
        })
    }
}
