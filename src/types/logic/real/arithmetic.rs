//! Tier-preserving scalar multiply-add kernels.

use crate::traits::Numeric;

use super::{IntMath, IntType, RationalMath, RationalType, Real, RealProjection};

/// Multiply-add dispatch for real and complex components.
pub struct RealArithmetic;

impl RealArithmetic {
    /// Exact integer power of an exact base by repeated squaring; a negative
    /// exponent inverts the base. Returns `None` for an exact zero base with a
    /// negative exponent or when a step exceeds native capacity. A needed
    /// factor never exceeds the result in numerator or denominator, so `None`
    /// means the result itself is unrepresentable.
    pub fn exact_power(base: &Real, exponent: IntType) -> Option<Real> {
        let mut remaining = exponent.unsigned_abs();
        let mut factor = if exponent < 0 {
            Real::one().checked_div(base)?
        } else {
            base.clone()
        };
        let mut result = Real::one();
        while remaining != 0 {
            if remaining & 1 != 0 {
                result = result.checked_mul(&factor)?;
            }
            remaining >>= 1;
            if remaining != 0 {
                factor = factor.checked_mul(&factor)?;
            }
        }
        Some(result)
    }

    /// Forms `a * b + addend`, fusing native arithmetic before rounding.
    /// Integer arithmetic wraps; unrepresentable rational intermediates select
    /// native FMA from the original operands instead of a partial result.
    #[expect(
        clippy::inline_always,
        reason = "Release consumer IR retains three enum temporaries unless this short tier dispatch is inlined; mixed rational arithmetic has a separate kernel"
    )]
    #[inline(always)]
    pub fn mul_add(a: &Real, b: &Real, addend: &Real) -> Real {
        if let (Real::Float(lhs), Real::Float(rhs), Real::Float(constant)) = (a, b, addend) {
            return Real::from_float(Numeric::mul_add(lhs, rhs, constant));
        }
        if let (Real::Int(lhs), Real::Int(rhs), Real::Int(constant)) = (a, b, addend) {
            let product = IntMath::mul(lhs, rhs);
            return Real::from_int(IntMath::add(&product, constant));
        }
        Self::mixed_mul_add(a, b, addend)
    }

    /// Forms `a*b +/- c*d + addend` for exact factors and an optional float addend.
    /// Exact tiers preserve product, product-combination, then addition order;
    /// rational capacity failure or a float addend projects the original operands.
    pub fn product_sum<const SUBTRACT: bool>(
        a: &Real,
        b: &Real,
        c: &Real,
        d: &Real,
        addend: &Real,
    ) -> Real {
        if let (
            Real::Int(lhs),
            Real::Int(rhs),
            Real::Int(third),
            Real::Int(fourth),
            Real::Int(constant),
        ) = (a, b, c, d, addend)
        {
            let first = IntMath::mul(lhs, rhs);
            let second = IntMath::mul(third, fourth);
            let product = if SUBTRACT {
                IntMath::sub(&first, &second)
            } else {
                IntMath::add(&first, &second)
            };
            return Real::from_int(IntMath::add(&product, constant));
        }
        if ![a, b, c, d, addend].iter().any(|value| value.is_float()) {
            let exact = Self::exact_binary::<true, false>(a, b).and_then(|first| {
                let second = Self::exact_binary::<true, false>(c, d)?;
                let product = Self::exact_binary::<false, SUBTRACT>(&first, &second)?;
                Self::exact_binary::<false, false>(&product, addend)
            });
            if let Some(result) = exact {
                return result;
            }
        }
        let third = c.float_value();
        let signed = if SUBTRACT { -third } else { third };
        let tail = Numeric::mul_add(&signed, &d.float_value(), &addend.float_value());
        Real::from_float(Numeric::mul_add(&a.float_value(), &b.float_value(), &tail))
    }

    /// Computes mixed-tier accumulation, including exact capacity recovery.
    /// This kernel keeps rational work outside the homogeneous native dispatch.
    fn mixed_mul_add(a: &Real, b: &Real, addend: &Real) -> Real {
        if !a.is_float() && !b.is_float() && !addend.is_float() {
            let exact = Self::exact_binary::<true, false>(a, b)
                .and_then(|product| Self::exact_binary::<false, false>(&product, addend));
            if let Some(result) = exact {
                return result;
            }
        }
        Real::from_float(Numeric::mul_add(
            &a.float_value(),
            &b.float_value(),
            &addend.float_value(),
        ))
    }

    /// Exact product (`PRODUCT`), difference (`SUBTRACT`), or sum, with
    /// wrapping integers and checked rational capacity.
    fn exact_binary<const PRODUCT: bool, const SUBTRACT: bool>(a: &Real, b: &Real) -> Option<Real> {
        let rational = |lhs: &RationalType, rhs: &RationalType| {
            if PRODUCT {
                RationalMath::checked_mul(lhs, rhs)
            } else if SUBTRACT {
                RationalMath::checked_sub(lhs, rhs)
            } else {
                RationalMath::checked_add(lhs, rhs)
            }
        };
        let fraction = match (a, b) {
            (Real::Int(lhs), Real::Int(rhs)) => {
                let integer = if PRODUCT {
                    IntMath::mul(lhs, rhs)
                } else if SUBTRACT {
                    IntMath::sub(lhs, rhs)
                } else {
                    IntMath::add(lhs, rhs)
                };
                return Some(Real::from_int(integer));
            }
            (Real::Int(lhs), Real::Rational(rhs)) => {
                rational(&RationalMath::from_integer(*lhs), rhs)
            }
            (Real::Rational(lhs), Real::Int(rhs)) => {
                rational(lhs, &RationalMath::from_integer(*rhs))
            }
            (Real::Rational(lhs), Real::Rational(rhs)) => rational(lhs, rhs),
            _ => None,
        };
        fraction.map(Real::from_rational)
    }
}
