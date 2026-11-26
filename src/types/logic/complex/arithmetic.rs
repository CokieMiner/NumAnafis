//! Exact complex arithmetic shared by the evaluator: multiply-add and integer powers.

use crate::traits::Numeric;

use super::{Complex, IntMath, IntType, Real, RealArithmetic};

/// Exact complex arithmetic shared by the evaluator.
pub struct ComplexArithmetic;

impl ComplexArithmetic {
    /// Evaluates a complex product plus an addend without cloning scalar storage.
    /// Each component retains exact arithmetic or uses two nested native FMAs.
    /// Rational capacity failure selects the native component from its original operands.
    #[inline]
    pub fn mul_add_parts(
        value: (&Real, &Real),
        multiplier: (&Real, &Real),
        addend: (&Real, &Real),
    ) -> Complex {
        if let (
            (Real::Float(a), Real::Float(b)),
            (Real::Float(c), Real::Float(d)),
            (Real::Float(e), Real::Float(f)),
        ) = (value, multiplier, addend)
        {
            let result = Numeric::mul_add(
                &Complex { re: *a, im: *b },
                &Complex { re: *c, im: *d },
                &Complex { re: *e, im: *f },
            );
            return Complex {
                re: Real::from_float(result.re),
                im: Real::from_float(result.im),
            };
        }
        if let (
            (Real::Int(a), Real::Int(b)),
            (Real::Int(c), Real::Int(d)),
            (Real::Int(e), Real::Int(f)),
        ) = (value, multiplier, addend)
        {
            let real_product = IntMath::sub(&IntMath::mul(a, c), &IntMath::mul(b, d));
            let imaginary_product = IntMath::add(&IntMath::mul(a, d), &IntMath::mul(b, c));
            return Complex {
                re: Real::from_int(IntMath::add(&real_product, e)),
                im: Real::from_int(IntMath::add(&imaginary_product, f)),
            };
        }
        Complex {
            re: RealArithmetic::product_sum::<true>(
                value.0,
                multiplier.0,
                value.1,
                multiplier.1,
                addend.0,
            ),
            im: RealArithmetic::product_sum::<false>(
                value.0,
                multiplier.1,
                value.1,
                multiplier.0,
                addend.1,
            ),
        }
    }

    /// Exact integer power of an exact complex base by repeated squaring; a
    /// negative exponent inverts the base. Returns `None` for an exact zero
    /// base with a negative exponent or when an exact component step exceeds
    /// native capacity.
    pub fn exact_power(base: &Complex, exponent: IntType) -> Option<Complex> {
        let mut remaining = exponent.unsigned_abs();
        let mut factor = if exponent < 0 {
            Complex::one().checked_div(base)?
        } else {
            base.clone()
        };
        let mut result = Complex::one();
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
}
