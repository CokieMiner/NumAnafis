//! Constructor shortcuts and primitive conversions for [`Number`].

use core::num::TryFromIntError;

use super::{FloatType, IntMath, Number, Real};

macro_rules! impl_from_exact {
    ($($ty:ty),*) => {
        $(
            impl From<$ty> for Number {
                #[inline]
                fn from(value: $ty) -> Self {
                    Self::from_int(IntMath::from_i64(i64::from(value)))
                }
            }
        )*
    };
}
impl_from_exact!(i8, i16, i32, u8, u16, u32);

impl From<i64> for Number {
    #[inline]
    fn from(value: i64) -> Self {
        Self::from_int(IntMath::from_i64(value))
    }
}

impl TryFrom<u64> for Number {
    type Error = TryFromIntError;

    #[inline]
    fn try_from(value: u64) -> Result<Self, Self::Error> {
        i64::try_from(value).map(Self::from)
    }
}

impl TryFrom<usize> for Number {
    type Error = TryFromIntError;

    #[inline]
    fn try_from(value: usize) -> Result<Self, Self::Error> {
        i64::try_from(value).map(Self::from)
    }
}

impl From<f32> for Number {
    #[inline]
    fn from(value: f32) -> Self {
        Self::from_float(FloatType::from(value))
    }
}

impl From<f64> for Number {
    #[inline]
    fn from(value: f64) -> Self {
        Self::from_float(value)
    }
}

/// Create a [`Number`] from any convertible numeric value.
#[inline]
#[must_use]
pub fn n<T: Into<Number>>(val: T) -> Number {
    val.into()
}

/// Create the reduced exact rational `num/den` as a [`Number`].
///
/// A zero denominator returns NaN. A reduced value outside native capacity
/// (`i64::MIN` over a negative odd denominator) returns its float approximation.
#[inline]
#[must_use]
pub fn r(num: i64, den: i64) -> Number {
    if den == 0 {
        return Number::nan();
    }
    (Real::from_int(IntMath::from_i64(num)) / Real::from_int(IntMath::from_i64(den))).into()
}

/// Create a complex [`Number`] from real and imaginary parts.
#[inline]
#[must_use]
pub fn c<R: Into<Number>, I: Into<Number>>(re: R, im: I) -> Number {
    Number::from_complex(re.into(), im.into())
}

/// Returns the imaginary unit $i = 0 + 1i$.
#[inline]
#[must_use]
pub const fn i() -> Number {
    Number::i()
}
