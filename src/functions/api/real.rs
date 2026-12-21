//! `Numeric` for binary32 and binary64.
//!
//! On primitive receivers, call these methods as `Numeric::name(&x)`: with
//! `std`, the inherent `f64` methods of the same names take precedence.

use crate::{traits::Numeric, types::Number};

use super::{
    Arcsine, Arctangent, AreaSine, AreaTangent, BetaFunction, Circular, CubeRoot, DawsonIntegral,
    EllipticIntegral, ErrorFunction, Exponential, Exponentiation, Fused, GammaFunction,
    HermiteFunction, Hyperbolic, Hypotenuse, LambertFunction, LegendreFunction, Logarithm,
    PolygammaFunction, Root, Rounding, ZetaDerivFunction, ZetaFunction,
};

/// Bind every function to its native real kernel.
macro_rules! impl_numeric_real {
    ($float:ty, $projection:ident) => {
        impl Numeric for $float {
            #[inline]
            fn from_number(value: &Number) -> Option<Self> {
                value.is_real().then(|| value.$projection())
            }

            #[inline]
            fn mul_add(&self, multiplier: &Self, addend: &Self) -> Self {
                Fused::mul_add(*self, *multiplier, *addend)
            }

            /// IEEE division rounds once, so the reciprocal is correctly rounded.
            #[inline]
            fn recip(&self) -> Self {
                1.0 / *self
            }

            #[inline]
            fn abs(&self) -> Self {
                <$float>::abs(*self)
            }

            #[inline]
            fn signum(&self) -> Self {
                if *self == 0.0 || self.is_nan() {
                    *self
                } else {
                    <$float>::copysign(1.0, *self)
                }
            }

            #[inline]
            fn re(&self) -> Self {
                *self
            }

            #[inline]
            fn im(&self) -> Self {
                0.0
            }

            #[inline]
            fn conj(&self) -> Self {
                *self
            }

            #[inline]
            fn heaviside(&self) -> Self {
                if self.is_nan() {
                    *self
                } else if *self < 0.0 {
                    0.0
                } else if *self > 0.0 {
                    1.0
                } else {
                    0.5
                }
            }

            #[inline]
            fn max(&self, other: &Self) -> Self {
                if self.is_nan() || other.is_nan() {
                    <$float>::NAN
                } else if self.total_cmp(other).is_lt() {
                    *other
                } else {
                    *self
                }
            }

            #[inline]
            fn min(&self, other: &Self) -> Self {
                if self.is_nan() || other.is_nan() {
                    <$float>::NAN
                } else if self.total_cmp(other).is_gt() {
                    *other
                } else {
                    *self
                }
            }

            #[inline]
            fn clamp(&self, min: &Self, max: &Self) -> Self {
                Numeric::min(&Numeric::max(self, min), max)
            }

            #[inline]
            fn modulo(&self, other: &Self) -> Self {
                if !self.is_finite() || other.is_nan() || *other == 0.0 {
                    return <$float>::NAN;
                }
                if other.is_infinite() {
                    return if *self == 0.0 {
                        <$float>::copysign(0.0, *other)
                    } else if self.is_sign_negative() == other.is_sign_negative() {
                        *self
                    } else {
                        *other
                    };
                }
                let remainder = *self % *other;
                if remainder == 0.0 {
                    <$float>::copysign(0.0, *other)
                } else if (remainder < 0.0) != (*other < 0.0) {
                    let shifted = remainder + *other;
                    if shifted.to_bits() == other.to_bits() {
                        <$float>::copysign(0.0, *other)
                    } else {
                        shifted
                    }
                } else {
                    remainder
                }
            }

            #[inline]
            fn rem(&self, other: &Self) -> Self {
                *self % *other
            }

            impl_numeric_real!(@unary
                Root: sqrt rsqrt;
                CubeRoot: cbrt;
                Rounding: floor ceil round trunc fract;
                Exponential: exp exp2 exp10 exp_m1;
                Logarithm: ln log2 log10 ln_1p;
                Circular: sin cos tan cot sec csc sin_pi cos_pi sinc;
                Arcsine: asin acos asec acsc;
                Arctangent: atan acot;
                Hyperbolic: sinh cosh tanh coth sech csch;
                AreaSine: asinh acosh asech acsch;
                AreaTangent: atanh acoth;
                ErrorFunction: erf erfc erfcx;
                DawsonIntegral: dawson erfi;
                GammaFunction: gamma lgamma;
                PolygammaFunction: digamma trigamma tetragamma;
                ZetaFunction: zeta;
            );

            /// $w(x) = e^{-x^2} + \frac{2i}{\sqrt\pi}D(x)$ is real only at 0.
            #[inline]
            fn faddeeva(&self) -> Self {
                if *self == 0.0 { 1.0 } else { <$float>::NAN }
            }

            impl_numeric_real!(@binary
                Hypotenuse: hypot;
                Exponentiation: pow;
                Logarithm: log;
                Arctangent: atan2;
                PolygammaFunction: polygamma;
                BetaFunction: beta;
                ZetaDerivFunction: zeta_deriv;
                LambertFunction: lambert_w;
                HermiteFunction: hermite;
            );
            impl_numeric_real!(@pair Circular: sin_cos; Hyperbolic: sinh_cosh;);
            impl_numeric_real!(@unary EllipticIntegral: elliptic_k elliptic_e;);
            impl_numeric_real!(@ternary LegendreFunction: assoc_legendre;);
            impl_numeric_real!(@nan <$float>::NAN;
                binary: bessel_j bessel_y bessel_i bessel_k;
            );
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
    (@pair $($family:ident: $name:ident;)+) => { $(
        #[inline]
        fn $name(&self) -> (Self, Self) {
            $family::$name(*self)
        }
    )+ };
    (@ternary $($family:ident: $name:ident;)+) => { $(
        #[inline]
        fn $name(&self, first: &Self, second: &Self) -> Self {
            $family::$name(*self, *first, *second)
        }
    )+ };
    (@nan $nan:expr; binary: $($b:ident)+;) => {
        $( #[inline] fn $b(&self, _other: &Self) -> Self { $nan } )+
    };
}

impl_numeric_real!(f32, to_f32);
impl_numeric_real!(f64, to_f64);
