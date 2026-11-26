//! Public complex representation, construction, predicates, and projection.

use super::Real;

/// A complex number $z = a + bi$ with components of type `T`.
///
/// `Complex` (`Complex<Real>`) keeps exact integer and rational components;
/// `Complex<f64>` and `Complex<f32>` are native binary64 and binary32 values.
///
/// ```
/// use num_anafis::Complex;
///
/// let sum = Complex { re: 1.0_f64, im: -2.0 } + Complex { re: 0.5, im: 0.5 };
/// assert_eq!(sum, Complex { re: 1.5, im: -1.5 });
/// ```
#[derive(Clone, Copy, Debug)]
#[repr(C)]
#[expect(
    clippy::exhaustive_structs,
    reason = "A complex number is exactly its two components; callers construct native values with a struct literal"
)]
pub struct Complex<T = Real> {
    /// The real component $a = \operatorname{Re}(z)$.
    pub re: T,
    /// The imaginary component $b = \operatorname{Im}(z)$.
    pub im: T,
}

impl Complex {
    /// Constructs $a + bi$ from real components, preserving both
    /// representations, including signed zeros on branch cuts.
    #[inline]
    #[must_use]
    pub fn new(re: impl Into<Real>, im: impl Into<Real>) -> Self {
        Self {
            re: re.into(),
            im: im.into(),
        }
    }

    /// Creates a complex zero $0 + 0i$.
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            re: Real::zero(),
            im: Real::zero(),
        }
    }

    /// Creates a complex one $1 + 0i$.
    #[inline]
    #[must_use]
    pub const fn one() -> Self {
        Self {
            re: Real::one(),
            im: Real::zero(),
        }
    }

    /// Creates the imaginary unit $i = 0 + 1i$.
    #[inline]
    #[must_use]
    pub const fn i() -> Self {
        Self {
            re: Real::zero(),
            im: Real::one(),
        }
    }

    /// Creates an approximate complex NaN.
    #[inline]
    #[must_use]
    pub const fn nan() -> Self {
        Self {
            re: Real::nan(),
            im: Real::nan(),
        }
    }

    /// Whether both components are exact integers or rationals.
    #[inline]
    #[must_use]
    pub const fn is_exact(&self) -> bool {
        self.re.is_exact() && self.im.is_exact()
    }

    /// Whether both components are numerically zero.
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero()
    }

    /// Whether either component is NaN.
    #[inline]
    #[must_use]
    pub const fn is_nan(&self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }

    /// Whether either component is infinite.
    #[inline]
    #[must_use]
    pub const fn is_infinite(&self) -> bool {
        self.re.is_infinite() || self.im.is_infinite()
    }

    /// Whether both components are finite.
    #[inline]
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    /// Explicit conversion of both components to their approximate tier.
    #[inline]
    #[must_use]
    pub fn to_float(&self) -> Self {
        Self {
            re: self.re.to_float(),
            im: self.im.to_float(),
        }
    }
}
