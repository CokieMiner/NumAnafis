//! Native complex arithmetic and `Numeric` for `Complex<f32>` and `Complex<f64>`.

use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::{
    traits::Numeric,
    types::{Complex, Number},
};

use super::{
    ComplexArcsine, ComplexArctangent, ComplexAreaSine, ComplexAreaTangent, ComplexBaseLogarithm,
    ComplexBearing, ComplexBetaFunction, ComplexCardinalSine, ComplexCircular,
    ComplexErrorFunction, ComplexExponential, ComplexExponentialMinusOne, ComplexFused,
    ComplexGammaFunction, ComplexHyperbolic, ComplexHypotenuse, ComplexLogarithm, ComplexNorm,
    ComplexPolygammaFunction, ComplexPower, ComplexProduct, ComplexQuotient, ComplexTangent,
    ComplexZetaDerivFunction, ComplexZetaFunction, CubeRoot, Hypotenuse, Rounding,
};

/// Componentwise addition, subtraction, and negation; products and quotients
/// with componentwise error bounds (`ComplexProduct`, `ComplexQuotient`).
macro_rules! impl_complex_operators {
    (@binary $float:ty, $trait:ident :: $method:ident, $op:tt, |$lhs:ident, $rhs:ident| $body:expr) => {
        impl $trait for Complex<$float> {
            type Output = Self;

            #[inline]
            fn $method(self, rhs: Self) -> Self {
                let ($lhs, $rhs) = (self, rhs);
                $body
            }
        }

        impl $trait<&Self> for Complex<$float> {
            type Output = Self;

            #[inline]
            fn $method(self, rhs: &Self) -> Self {
                self $op *rhs
            }
        }
    };
    ($float:ty) => {
        impl_complex_operators!(@binary $float, Add::add, +, |a, b| Self { re: a.re + b.re, im: a.im + b.im });
        impl_complex_operators!(@binary $float, Sub::sub, -, |a, b| Self { re: a.re - b.re, im: a.im - b.im });
        impl_complex_operators!(@binary $float, Mul::mul, *, |a, b| ComplexProduct::product(a, b));
        impl_complex_operators!(@binary $float, Div::div, /, |a, b| ComplexQuotient::quotient(a, b));

        impl Neg for Complex<$float> {
            type Output = Self;

            #[inline]
            fn neg(self) -> Self {
                Self {
                    re: -self.re,
                    im: -self.im,
                }
            }
        }
    };
}

impl_complex_operators!(f32);
impl_complex_operators!(f64);

/// Bind every function to its native complex kernel.
macro_rules! impl_numeric_complex {
    ($float:ty, $projection:ident) => {
        impl Numeric for Complex<$float> {
            #[inline]
            fn from_number(value: &Number) -> Option<Self> {
                let (re, im) = value.components();
                Some(Self {
                    re: re.$projection(),
                    im: im.$projection(),
                })
            }

            #[inline]
            fn mul_add(&self, multiplier: &Self, addend: &Self) -> Self {
                ComplexFused::mul_add(*self, *multiplier, *addend)
            }

            #[inline]
            fn recip(&self) -> Self {
                ComplexQuotient::reciprocal(*self)
            }

            #[inline]
            fn abs(&self) -> Self {
                Self {
                    re: Hypotenuse::hypot(self.re, self.im),
                    im: 0.0,
                }
            }

            #[inline]
            fn re(&self) -> Self {
                Self {
                    re: self.re,
                    im: 0.0,
                }
            }

            #[inline]
            fn im(&self) -> Self {
                Self {
                    re: self.im,
                    im: 0.0,
                }
            }

            #[inline]
            fn conj(&self) -> Self {
                Self {
                    re: self.re,
                    im: -self.im,
                }
            }

            impl_numeric_complex!(@real_unary $float: heaviside);
            impl_numeric_complex!(@real_binary $float: max min modulo rem);

            #[inline]
            fn clamp(&self, min: &Self, max: &Self) -> Self {
                Numeric::min(&Numeric::max(self, min), max)
            }

            #[inline]
            fn sin_cos(&self) -> (Self, Self) {
                ComplexCircular::sin_cos(*self)
            }

            #[inline]
            fn sinh_cosh(&self) -> (Self, Self) {
                ComplexHyperbolic::sinh_cosh(*self)
            }

            impl_numeric_complex!(@unary
                ComplexNorm: sqrt rsqrt signum;
                CubeRoot: cbrt;
                ComplexExponential: exp exp2 exp10;
                ComplexExponentialMinusOne: exp_m1;
                ComplexLogarithm: ln log2 log10 ln_1p;
                ComplexCircular: sin cos tan cot sec csc sin_pi cos_pi;
                ComplexCardinalSine: sinc;
                ComplexArcsine: asin acos asec acsc;
                ComplexArctangent: atan acot;
                ComplexHyperbolic: sinh cosh;
                ComplexTangent: tanh coth sech csch;
                ComplexAreaSine: asinh acosh asech acsch;
                ComplexAreaTangent: atanh acoth;
                ComplexErrorFunction: erf erfc erfcx erfi dawson faddeeva;
                ComplexGammaFunction: gamma lgamma;
                ComplexPolygammaFunction: digamma trigamma tetragamma;
                ComplexZetaFunction: zeta;
            );
            impl_numeric_complex!(@componentwise Rounding: floor ceil round trunc fract);

            impl_numeric_complex!(@binary
                ComplexHypotenuse: hypot;
                ComplexPower: pow;
                ComplexBaseLogarithm: log;
                ComplexBearing: atan2;
                ComplexPolygammaFunction: polygamma;
                ComplexBetaFunction: beta;
                ComplexZetaDerivFunction: zeta_deriv;
            );
            impl_numeric_complex!(@real_unary $float: elliptic_k elliptic_e);
            impl_numeric_complex!(@real_binary $float: bessel_j bessel_y bessel_i bessel_k hermite);
            impl_numeric_complex!(@real_ternary $float: assoc_legendre);

            #[inline]
            fn lambert_w(&self, branch: &Self) -> Self {
                if self.im == 0.0 {
                    let result = Numeric::lambert_w(&self.re, &branch.re);
                    if !result.is_nan() {
                        return Self { re: result, im: 0.0 };
                    }
                }
                Self {
                    re: <$float>::NAN,
                    im: <$float>::NAN,
                }
            }
        }
    };
    (@unary $($family:ident: $($name:ident)+;)+) => { $($(
        #[inline]
        fn $name(&self) -> Self {
            $family::$name(*self)
        }
    )+)+ };
    (@binary $($family:ident: $($name:ident)+;)+) => { $($(
        #[inline]
        fn $name(&self, other: &Self) -> Self {
            $family::$name(*self, *other)
        }
    )+)+ };
    (@componentwise $family:ident: $($name:ident)+) => { $(
        #[inline]
        fn $name(&self) -> Self {
            Self {
                re: $family::$name(self.re),
                im: $family::$name(self.im),
            }
        }
    )+ };
    (@real_unary $float:ty: $($name:ident)+) => { $(
        #[inline]
        fn $name(&self) -> Self {
            if self.im == 0.0 {
                let result = Numeric::$name(&self.re);
                if !result.is_nan() {
                    return Self { re: result, im: 0.0 };
                }
            }
            Self { re: <$float>::NAN, im: <$float>::NAN }
        }
    )+ };
    (@real_binary $float:ty: $($name:ident)+) => { $(
        #[inline]
        fn $name(&self, other: &Self) -> Self {
            if self.im == 0.0 && other.im == 0.0 {
                let result = Numeric::$name(&self.re, &other.re);
                if !result.is_nan() {
                    return Self { re: result, im: 0.0 };
                }
            }
            Self { re: <$float>::NAN, im: <$float>::NAN }
        }
    )+ };
    (@real_ternary $float:ty: $($name:ident)+) => { $(
        #[inline]
        fn $name(&self, first: &Self, second: &Self) -> Self {
            if self.im == 0.0 && first.im == 0.0 && second.im == 0.0 {
                let result = Numeric::$name(&self.re, &first.re, &second.re);
                if !result.is_nan() {
                    return Self { re: result, im: 0.0 };
                }
            }
            Self { re: <$float>::NAN, im: <$float>::NAN }
        }
    )+ };
}

impl_numeric_complex!(f32, to_f32);
impl_numeric_complex!(f64, to_f64);
