//! `Numeric` for `Number`: real evaluation, promoted to complex where the real result is NaN.
//!
//! A real value evaluates the `Real` function. When that result is NaN for
//! non-NaN arguments the mathematical value is not real, and the function is
//! evaluated on the complex embedding instead; a complex result with both
//! components NaN carries no more information, so the real NaN is kept.
//! Domain knowledge stays in the kernels.

use crate::traits::Numeric;

use super::{Complex, ComplexArithmetic, Number, NumberRepr, NumberStorage, Real, RealProjection};

/// One argument, promoted to complex where the real result is NaN.
macro_rules! unary {
    ($($name:ident),* $(,)?) => { $(
        #[inline]
        fn $name(&self) -> Self {
            match self.representation() {
                NumberRepr::Real(value) => {
                    let result = Numeric::$name(value);
                    if !result.is_nan() || value.is_nan() {
                        return result.into();
                    }
                    promote(result, Numeric::$name(&Complex { re: value.clone(), im: Real::zero() }))
                }
                NumberRepr::Complex(value) => Numeric::$name(value).into(),
            }
        }
    )* };
}

/// Two continuous arguments, promoted to complex where the real result is NaN.
macro_rules! binary {
    ($($name:ident),* $(,)?) => { $(
        #[inline]
        fn $name(&self, other: &Self) -> Self {
            if let (NumberRepr::Real(value), NumberRepr::Real(argument)) = (self.representation(), other.representation()) {
                let result = Numeric::$name(value, argument);
                if !result.is_nan() || value.is_nan() || argument.is_nan() {
                    return result.into();
                }
                return promote(
                    result,
                    Numeric::$name(
                        &Complex { re: value.clone(), im: Real::zero() },
                        &Complex { re: argument.clone(), im: Real::zero() },
                    ),
                );
            }
            self.with_complex(|value| {
                other.with_complex(|argument| Numeric::$name(value, argument).into())
            })
        }
    )* };
}

/// Discrete second argument (`round(Re(order))`, ignoring `Im(order)`),
/// keeping the receiver's domain unless the real result promotes to complex.
macro_rules! discrete {
    ($($name:ident),* $(,)?) => { $(
        #[inline]
        fn $name(&self, order: &Self) -> Self {
            let Some(index) = order.components().0.rounded_integer() else {
                return Self::nan();
            };
            let exact_order = Real::from_int(index);
            match self.representation() {
                NumberRepr::Real(value) => {
                    let result = Numeric::$name(value, &exact_order);
                    if !result.is_nan() || value.is_nan() {
                        return result.into();
                    }
                    promote(
                        result,
                        Numeric::$name(
                            &Complex { re: value.clone(), im: Real::zero() },
                            &Complex { re: exact_order, im: Real::zero() },
                        ),
                    )
                }
                NumberRepr::Complex(value) => Numeric::$name(
                    value,
                    &Complex { re: exact_order, im: Real::zero() },
                )
                .into(),
            }
        }
    )* };
}

/// Two simultaneous results, promoted to complex where a real result is NaN.
macro_rules! pair {
    ($($name:ident),* $(,)?) => { $(
        #[inline]
        fn $name(&self) -> (Self, Self) {
            match self.representation() {
                NumberRepr::Real(value) => {
                    let (first, second) = Numeric::$name(value);
                    if (!first.is_nan() && !second.is_nan()) || value.is_nan() {
                        return (first.into(), second.into());
                    }
                    let (complex_first, complex_second) = Numeric::$name(&Complex { re: value.clone(), im: Real::zero() });
                    (promote(first, complex_first), promote(second, complex_second))
                }
                NumberRepr::Complex(value) => {
                    let (first, second) = Numeric::$name(value);
                    (first.into(), second.into())
                }
            }
        }
    )* };
}

/// Two arguments evaluated strictly on the real axis, returning NaN off the real axis.
macro_rules! real_only_binary {
    (promote: $($name:ident),* $(,)?) => { $(
        #[inline]
        fn $name(&self, other: &Self) -> Self {
            let (left, left_im) = self.components();
            let (right, right_im) = other.components();
            if !left_im.is_zero() || !right_im.is_zero() {
                return Self::nan();
            }
            if left_im.is_float() || right_im.is_float() {
                Real::from_float(Numeric::$name(&left.to_f64(), &right.to_f64())).into()
            } else {
                Numeric::$name(left, right).into()
            }
        }
    )* };
    (select: $($name:ident),* $(,)?) => { $(
        #[inline]
        fn $name(&self, other: &Self) -> Self {
            let (left, left_im) = self.components();
            let (right, right_im) = other.components();
            if !left_im.is_zero() || !right_im.is_zero() {
                return Self::nan();
            }
            Numeric::$name(left, right).into()
        }
    )* };
}

/// The complex value unless both of its components are NaN, then the real NaN.
#[inline]
fn promote(real: Real, complex: Complex) -> Number {
    if complex.re.is_nan() && complex.im.is_nan() {
        real.into()
    } else {
        complex.into()
    }
}

impl Numeric for Number {
    #[inline]
    fn from_number(value: &Number) -> Option<Self> {
        Some(value.clone())
    }

    #[inline]
    fn mul_add(&self, multiplier: &Self, addend: &Self) -> Self {
        if let (NumberRepr::Real(a), NumberRepr::Real(b), NumberRepr::Real(c)) = (
            self.representation(),
            multiplier.representation(),
            addend.representation(),
        ) {
            return a.mul_add(b, c).into();
        }
        ComplexArithmetic::mul_add_parts(
            self.components(),
            multiplier.components(),
            addend.components(),
        )
        .into()
    }

    #[inline]
    fn re(&self) -> Self {
        match self.representation() {
            NumberRepr::Real(value) => value.clone().into(),
            NumberRepr::Complex(value) => value.re.clone().into(),
        }
    }

    #[inline]
    fn im(&self) -> Self {
        match self.representation() {
            NumberRepr::Real(_) => Self::zero(),
            NumberRepr::Complex(value) => value.im.clone().into(),
        }
    }

    #[inline]
    fn conj(&self) -> Self {
        match self.representation() {
            NumberRepr::Real(_) => self.clone(),
            NumberRepr::Complex(value) => Numeric::conj(value).into(),
        }
    }

    #[inline]
    fn heaviside(&self) -> Self {
        match self.representation() {
            NumberRepr::Real(value) => Numeric::heaviside(value).into(),
            NumberRepr::Complex(value) if value.im.is_zero() => {
                if value.im.is_float() {
                    Real::from_float(Numeric::heaviside(&value.re.to_f64())).into()
                } else {
                    Numeric::heaviside(&value.re).into()
                }
            }
            NumberRepr::Complex(_) => Self::nan(),
        }
    }

    real_only_binary!(select: max, min);
    real_only_binary!(promote: modulo, rem);

    #[inline]
    fn clamp(&self, min: &Self, max: &Self) -> Self {
        Numeric::min(&Numeric::max(self, min), max)
    }

    unary!(
        recip, sqrt, rsqrt, cbrt, abs, signum, floor, ceil, round, trunc, fract, exp, exp2, exp10,
        exp_m1, ln, log2, log10, ln_1p, sin, cos, tan, cot, sec, csc, sin_pi, cos_pi, sinc, asin,
        acos, atan, acot, asec, acsc, sinh, cosh, tanh, coth, sech, csch, asinh, acosh, atanh,
        acoth, asech, acsch, erf, erfc, erfcx, erfi, dawson, faddeeva, gamma, lgamma, digamma,
        trigamma, tetragamma, zeta, elliptic_k, elliptic_e
    );

    binary!(
        hypot, pow, log, atan2, beta, bessel_j, bessel_y, bessel_i, bessel_k, hermite
    );

    discrete!(polygamma, zeta_deriv, lambert_w);

    pair!(sin_cos, sinh_cosh);

    fn assoc_legendre(&self, degree: &Self, order: &Self) -> Self {
        if let (NumberRepr::Real(value), NumberRepr::Real(nu), NumberRepr::Real(mu)) = (
            self.representation(),
            degree.representation(),
            order.representation(),
        ) {
            let result = Numeric::assoc_legendre(value, nu, mu);
            if !result.is_nan() || value.is_nan() || nu.is_nan() || mu.is_nan() {
                return result.into();
            }
            return promote(
                result,
                Numeric::assoc_legendre(
                    &Complex {
                        re: value.clone(),
                        im: Real::zero(),
                    },
                    &Complex {
                        re: nu.clone(),
                        im: Real::zero(),
                    },
                    &Complex {
                        re: mu.clone(),
                        im: Real::zero(),
                    },
                ),
            );
        }
        self.with_complex(|value| {
            degree.with_complex(|nu| {
                order.with_complex(|mu| Numeric::assoc_legendre(value, nu, mu).into())
            })
        })
    }
}
