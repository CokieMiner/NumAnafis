//! Public Number representation, constructors, and domain normalization.

use super::{
    Complex, FloatMath, FloatType, IntMath, IntType, NumberRepr, NumberStorage, RationalType, Real,
};

/// One real or complex evaluator value, with real-only complex components.
#[derive(Clone)]
#[non_exhaustive]
pub struct Number(NumberRepr);

impl Number {
    /// Exact native integer.
    #[inline]
    #[must_use]
    pub const fn from_int(value: IntType) -> Self {
        Self(NumberRepr::Real(Real::Int(value)))
    }

    /// Reduced rational, normalized to integer when its denominator is one.
    #[inline]
    #[must_use]
    pub const fn from_rational(value: RationalType) -> Self {
        Self(NumberRepr::Real(Real::from_rational(value)))
    }

    /// Approximate value; integral floats remain floats.
    #[inline]
    #[must_use]
    pub const fn from_float(value: FloatType) -> Self {
        Self(NumberRepr::Real(Real::Float(value)))
    }

    /// Value of the decimal literal `spelling`, negated when `negative`.
    ///
    /// ASCII digits alone denote an exact integer. A spelling with a decimal
    /// point, an exponent (`e` or `E`, optionally signed), or both denotes the
    /// nearest approximate value. Signs, digit separators, and names such as
    /// `inf` are not part of a literal. Negation precedes the range check, so
    /// the least integer of the backend has a literal.
    ///
    /// Returns `None` for a malformed spelling, an integer outside the integer
    /// backend, or a value without a finite approximation.
    ///
    /// ```
    /// use num_anafis::{Number, n};
    /// assert_eq!(Number::from_decimal("42", false), Some(n(42)));
    /// assert_eq!(Number::from_decimal(".5", true), Some(n(-0.5)));
    /// assert!(Number::from_decimal("2e3", false).is_some_and(|value| value.is_float()));
    /// assert_eq!(Number::from_decimal("-1", false), None);
    /// assert_eq!(Number::from_decimal("1_000", false), None);
    /// ```
    #[must_use]
    pub fn from_decimal(spelling: &str, negative: bool) -> Option<Self> {
        if !matches!(spelling.as_bytes().first(), Some(b'0'..=b'9' | b'.')) {
            return None;
        }
        if spelling.as_bytes().iter().all(u8::is_ascii_digit) {
            IntMath::from_decimal(spelling, negative).map(Self::from_int)
        } else {
            FloatMath::from_decimal(spelling, negative).map(Self::from_float)
        }
    }

    /// Exact zero.
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self::from_int(0)
    }

    /// Exact one.
    #[inline]
    #[must_use]
    pub const fn one() -> Self {
        Self::from_int(1)
    }

    /// Exact negative one.
    #[inline]
    #[must_use]
    pub const fn neg_one() -> Self {
        Self::from_int(-1)
    }

    /// IEEE NaN.
    #[inline]
    #[must_use]
    pub const fn nan() -> Self {
        Self::from_float(FloatMath::nan())
    }

    /// Approximate $\pi$.
    #[inline]
    #[must_use]
    pub const fn pi() -> Self {
        Self::from_float(FloatMath::pi())
    }

    /// Approximate value of Euler's number $e$.
    #[inline]
    #[must_use]
    pub const fn e() -> Self {
        Self::from_float(FloatMath::e())
    }

    /// Machine epsilon of the native float backend.
    #[inline]
    #[must_use]
    pub const fn epsilon() -> Self {
        Self::from_float(FloatMath::epsilon())
    }

    /// Exact scalar imaginary unit with integer components.
    #[inline]
    #[must_use]
    pub const fn i() -> Self {
        Self(NumberRepr::Complex(Complex::i()))
    }

    /// Constructs `re + i*im`, flattening scalar complex arguments.
    ///
    /// An exact or positive floating imaginary zero collapses to [`Real`].
    /// A negative floating imaginary zero retains [`Complex`] so branch cuts
    /// can distinguish the two sides of the real axis.
    #[inline]
    #[must_use]
    pub fn from_complex(re: Self, im: Self) -> Self {
        match (re.0, im.0) {
            (NumberRepr::Real(a), NumberRepr::Real(b)) => {
                Self::from_complex_value(Complex { re: a, im: b })
            }
            (NumberRepr::Real(a), NumberRepr::Complex(b)) => Self::from_complex_value(Complex {
                re: a - b.im,
                im: b.re,
            }),
            (NumberRepr::Complex(a), NumberRepr::Real(b)) => Self::from_complex_value(Complex {
                re: a.re,
                im: a.im + b,
            }),
            (NumberRepr::Complex(a), NumberRepr::Complex(b)) => Self::from_complex_value(Complex {
                re: a.re - b.im,
                im: a.im + b.re,
            }),
        }
    }

    /// Whether the rational representation is active.
    #[inline]
    #[must_use]
    pub const fn is_rational(&self) -> bool {
        matches!(self.0, NumberRepr::Real(Real::Rational(_)))
    }

    /// Whether the real float representation is active.
    #[inline]
    #[must_use]
    pub const fn is_float(&self) -> bool {
        matches!(self.0, NumberRepr::Real(Real::Float(_)))
    }

    /// Whether any component is NaN.
    #[inline]
    #[must_use]
    pub const fn is_nan(&self) -> bool {
        match &self.0 {
            NumberRepr::Real(value) => value.is_nan(),
            NumberRepr::Complex(value) => value.is_nan(),
        }
    }

    /// Whether any component is infinite.
    #[inline]
    #[must_use]
    pub const fn is_infinite(&self) -> bool {
        match &self.0 {
            NumberRepr::Real(value) => value.is_infinite(),
            NumberRepr::Complex(value) => value.is_infinite(),
        }
    }

    /// Whether all components are finite.
    #[inline]
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        match &self.0 {
            NumberRepr::Real(value) => value.is_finite(),
            NumberRepr::Complex(value) => value.is_finite(),
        }
    }

    /// Collapses an imaginary positive zero and preserves other complex components.
    #[inline]
    fn from_complex_value(value: Complex) -> Self {
        let positive_zero = match &value.im {
            Real::Int(component) => *component == 0,
            Real::Rational(component) => *component.numer() == 0,
            Real::Float(component) => component.to_bits() == 0,
        };
        if positive_zero {
            value.re.into()
        } else {
            Self(NumberRepr::Complex(value))
        }
    }
}

impl From<Real> for Number {
    #[inline]
    fn from(component: Real) -> Self {
        Self(NumberRepr::Real(match component {
            Real::Rational(value) => Real::from_rational(value),
            value @ (Real::Int(_) | Real::Float(_)) => value,
        }))
    }
}

impl From<Complex> for Number {
    #[inline]
    fn from(value: Complex) -> Self {
        Self::from_complex_value(value)
    }
}

impl NumberStorage for Number {
    #[inline]
    fn representation(&self) -> &NumberRepr {
        &self.0
    }

    #[inline]
    fn into_representation(self) -> NumberRepr {
        self.0
    }

    #[inline]
    fn with_complex(&self, operation: impl FnOnce(&Complex) -> Self) -> Self {
        match &self.0 {
            NumberRepr::Real(value) => operation(&Complex {
                re: value.clone(),
                im: Real::zero(),
            }),
            NumberRepr::Complex(value) => operation(value),
        }
    }
}
