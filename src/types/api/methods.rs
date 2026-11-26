//! Inherent forms of every [`Numeric`] method, so values need no trait import.
//!
//! `Real`, `Number`, and every `Complex<T>` implementing `Numeric` expose each
//! trait method under the same name; the trait documents their behaviour.

use crate::traits::Numeric;

use super::{Complex, Number, Real};

/// Expand one inherent impl forwarding each `Numeric` method of the given header.
macro_rules! numeric_methods {
    (@unary $($name:ident)*) => { $(
        #[doc = concat!("See [`Numeric::", stringify!($name), "`].")]
        #[inline]
        #[must_use]
        pub fn $name(&self) -> Self {
            <Self as Numeric>::$name(self)
        }
    )* };
    (@binary $($name:ident)*) => { $(
        #[doc = concat!("See [`Numeric::", stringify!($name), "`].")]
        #[inline]
        #[must_use]
        pub fn $name(&self, other: &Self) -> Self {
            <Self as Numeric>::$name(self, other)
        }
    )* };
    (@pair $($name:ident)*) => { $(
        #[doc = concat!("See [`Numeric::", stringify!($name), "`].")]
        #[inline]
        #[must_use]
        pub fn $name(&self) -> (Self, Self) {
            <Self as Numeric>::$name(self)
        }
    )* };
    (@ternary $($name:ident)*) => { $(
        #[doc = concat!("See [`Numeric::", stringify!($name), "`].")]
        #[inline]
        #[must_use]
        pub fn $name(&self, first: &Self, second: &Self) -> Self {
            <Self as Numeric>::$name(self, first, second)
        }
    )* };
    ($($header:tt)*) => {
        #[expect(
            clippy::same_name_method,
            reason = "Inherent forms of the Numeric methods let callers skip the trait import"
        )]
        impl $($header)* {
            numeric_methods!(@unary
                recip sqrt rsqrt cbrt abs signum floor ceil round trunc fract
                re im conj heaviside
                exp exp2 exp10 exp_m1 ln log2 log10 ln_1p
                sin cos tan cot sec csc sin_pi cos_pi sinc asin acos atan acot asec acsc
                sinh cosh tanh coth sech csch asinh acosh atanh acoth asech acsch
                erf erfc erfcx erfi dawson faddeeva
                gamma lgamma digamma trigamma tetragamma zeta elliptic_k elliptic_e);
            numeric_methods!(@binary
                hypot max min modulo rem pow log atan2 polygamma beta zeta_deriv lambert_w
                bessel_j bessel_y bessel_i bessel_k hermite);
            numeric_methods!(@pair sin_cos sinh_cosh);
            numeric_methods!(@ternary mul_add clamp assoc_legendre);

            #[doc = "See [`Numeric::from_number`]."]
            #[inline]
            #[must_use]
            pub fn from_number(value: &Number) -> Option<Self> {
                <Self as Numeric>::from_number(value)
            }
        }
    };
}

numeric_methods!(Real);
numeric_methods!(Number);
numeric_methods!(<T> Complex<T> where Self: Numeric);
