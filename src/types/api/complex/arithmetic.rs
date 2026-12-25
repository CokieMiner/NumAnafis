//! Public complex arithmetic, scalar norms, comparisons, hashing, and formatting.

use core::{
    cmp::Ordering,
    fmt::{Display, Formatter, Result as FmtResult},
    hash::{Hash, Hasher},
    ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign},
};

use crate::traits::Numeric;

use super::{Complex, ComplexStorage, Real};

impl Complex {
    /// Returns the squared modulus $|z|^2 = a^2 + b^2$.
    #[inline]
    #[must_use]
    pub fn norm_sq(&self) -> Real {
        &self.re * &self.re + &self.im * &self.im
    }

    /// Returns the modulus $|z| = \sqrt{a^2 + b^2}$ as a real value.
    #[inline]
    #[must_use]
    pub fn modulus(&self) -> Real {
        Numeric::hypot(&self.re, &self.im)
    }

    /// Returns the principal argument $\operatorname{Arg}(z) = \operatorname{atan2}(b, a)$.
    ///
    /// The range is $[-\pi, \pi]$. On the negative real axis, a positive
    /// imaginary zero selects $+\pi$ and a negative imaginary zero selects
    /// $-\pi$; the sign of an imaginary zero is also retained on the positive axis.
    #[inline]
    #[must_use]
    pub fn arg(&self) -> Real {
        self.im.atan2(&self.re)
    }
}

impl<T: PartialEq> PartialEq for Complex<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.re == other.re && self.im == other.im
    }
}

impl PartialOrd for Complex {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.im.is_zero() && other.im.is_zero() {
            self.re.partial_cmp(&other.re)
        } else {
            (self == other).then_some(Ordering::Equal)
        }
    }
}

impl<T: Hash> Hash for Complex<T> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.re.hash(state);
        self.im.hash(state);
    }
}

impl Display for Complex {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        if self.re.is_zero() {
            if self.im.is_one() {
                write!(f, "i")
            } else if self.im.is_neg_one() {
                write!(f, "-i")
            } else {
                write!(f, "{}*i", self.im)
            }
        } else if self.im.is_zero() {
            write!(f, "{}", self.re)
        } else if self.im.is_negative() {
            let neg_im = -&self.im;
            if neg_im.is_one() {
                write!(f, "{} - i", self.re)
            } else {
                write!(f, "{} - {}*i", self.re, neg_im)
            }
        } else if self.im.is_one() {
            write!(f, "{} + i", self.re)
        } else {
            write!(f, "{} + {}*i", self.re, self.im)
        }
    }
}

impl Add for &Complex {
    type Output = Complex;

    #[inline]
    fn add(self, rhs: Self) -> Complex {
        Complex {
            re: &self.re + &rhs.re,
            im: &self.im + &rhs.im,
        }
    }
}

impl Sub for &Complex {
    type Output = Complex;

    #[inline]
    fn sub(self, rhs: Self) -> Complex {
        Complex {
            re: &self.re - &rhs.re,
            im: &self.im - &rhs.im,
        }
    }
}

impl Mul for &Complex {
    type Output = Complex;

    #[inline]
    fn mul(self, rhs: Self) -> Complex {
        if self.re.is_float() || self.im.is_float() || rhs.re.is_float() || rhs.im.is_float() {
            let product = self.float_components() * rhs.float_components();
            return Complex {
                re: Real::from_float(product.re),
                im: Real::from_float(product.im),
            };
        }
        Complex {
            re: &self.re * &rhs.re - &self.im * &rhs.im,
            im: &self.re * &rhs.im + &self.im * &rhs.re,
        }
    }
}

impl Div for &Complex {
    type Output = Complex;

    #[inline]
    fn div(self, rhs: Self) -> Complex {
        if let Some(exact) = self.checked_div(rhs) {
            return exact;
        }
        let quotient = self.float_components() / rhs.float_components();
        Complex {
            re: Real::from_float(quotient.re),
            im: Real::from_float(quotient.im),
        }
    }
}

macro_rules! complex_ownership {
    ($trait:ident, $method:ident, $op:tt) => {
        impl $trait for Complex {
            type Output = Self;

            #[inline]
            fn $method(self, rhs: Self) -> Self {
                &self $op &rhs
            }
        }

        impl $trait<&Self> for Complex {
            type Output = Self;

            #[inline]
            fn $method(self, rhs: &Self) -> Self {
                &self $op rhs
            }
        }

        impl $trait<Complex> for &Complex {
            type Output = Complex;

            #[inline]
            fn $method(self, rhs: Complex) -> Complex {
                self $op &rhs
            }
        }
    };
}

complex_ownership!(Add, add, +);
complex_ownership!(Sub, sub, -);
complex_ownership!(Mul, mul, *);
complex_ownership!(Div, div, /);

/// Scales both components by a real scalar, preserving their arithmetic tiers.
impl Mul<&Real> for &Complex {
    type Output = Complex;

    #[inline]
    fn mul(self, rhs: &Real) -> Complex {
        Complex {
            re: &self.re * rhs,
            im: &self.im * rhs,
        }
    }
}

impl Neg for Complex {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl Neg for &Complex {
    type Output = Complex;

    #[inline]
    fn neg(self) -> Complex {
        Complex {
            re: -&self.re,
            im: -&self.im,
        }
    }
}

impl AddAssign<&Self> for Complex {
    #[inline]
    fn add_assign(&mut self, rhs: &Self) {
        self.re += &rhs.re;
        self.im += &rhs.im;
    }
}

impl AddAssign for Complex {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self += &rhs;
    }
}

impl SubAssign<&Self> for Complex {
    #[inline]
    fn sub_assign(&mut self, rhs: &Self) {
        self.re -= &rhs.re;
        self.im -= &rhs.im;
    }
}

impl SubAssign for Complex {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self -= &rhs;
    }
}
