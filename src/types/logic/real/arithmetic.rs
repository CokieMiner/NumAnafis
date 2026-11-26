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

    /// Adds or subtracts one product, fusing native arithmetic before rounding.
    /// Integer arithmetic wraps; unrepresentable rational intermediates select
    /// native FMA from the original operands instead of a partial result.
    #[expect(
        clippy::inline_always,
        reason = "Release consumer IR retains three enum temporaries unless this short tier dispatch is inlined; mixed rational arithmetic has a separate kernel"
    )]
    #[inline(always)]
    pub fn mul_add(a: &Real, b: &Real, addend: &Real, negative: bool) -> Real {
        if let (Real::Float(lhs), Real::Float(rhs), Real::Float(constant)) = (a, b, addend) {
            let signed = if negative { -*lhs } else { *lhs };
            return Real::from_float(Numeric::mul_add(&signed, rhs, constant));
        }
        if let (Real::Int(lhs), Real::Int(rhs), Real::Int(constant)) = (a, b, addend) {
            let product = IntMath::mul(lhs, rhs);
            return Real::from_int(if negative {
                IntMath::sub(constant, &product)
            } else {
                IntMath::add(&product, constant)
            });
        }
        Self::mixed_mul_add(a, b, addend, negative)
    }

    /// Forms `a*b +/- c*d + addend`, using two nested native FMAs.
    /// Exact tiers preserve product, product-combination, then addition order.
    /// Rational capacity failure projects the five original operands to floats.
    #[expect(
        clippy::inline_always,
        reason = "The component dispatch must expose homogeneous primitive operands to LLVM; mixed rational arithmetic has a separate kernel"
    )]
    #[inline(always)]
    pub fn product_sum<const SUBTRACT: bool>(
        a: &Real,
        b: &Real,
        c: &Real,
        d: &Real,
        addend: &Real,
    ) -> Real {
        if let (
            Real::Float(lhs),
            Real::Float(rhs),
            Real::Float(third),
            Real::Float(fourth),
            Real::Float(constant),
        ) = (a, b, c, d, addend)
        {
            let signed = if SUBTRACT { -*third } else { *third };
            let tail = Numeric::mul_add(&signed, fourth, constant);
            return Real::from_float(Numeric::mul_add(lhs, rhs, &tail));
        }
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
        Self::mixed_product_sum::<SUBTRACT>(a, b, c, d, addend)
    }

    /// Computes mixed-tier signed accumulation, including exact capacity recovery.
    /// This kernel keeps rational work outside the homogeneous native dispatch.
    fn mixed_mul_add(a: &Real, b: &Real, addend: &Real, negative: bool) -> Real {
        if !a.is_float() && !b.is_float() && !addend.is_float() {
            let exact = Self::exact_binary::<true, false>(a, b).and_then(|product| {
                if negative {
                    Self::exact_binary::<false, true>(addend, &product)
                } else {
                    Self::exact_binary::<false, false>(&product, addend)
                }
            });
            if let Some(result) = exact {
                return result;
            }
        }
        let first = a.float_value();
        let signed = if negative { -first } else { first };
        Real::from_float(Numeric::mul_add(
            &signed,
            &b.float_value(),
            &addend.float_value(),
        ))
    }

    /// Computes a mixed-tier Cartesian component, recovering from rational capacity loss.
    /// Accepted exact intermediates retain their existing operation order.
    fn mixed_product_sum<const SUBTRACT: bool>(
        a: &Real,
        b: &Real,
        c: &Real,
        d: &Real,
        addend: &Real,
    ) -> Real {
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
