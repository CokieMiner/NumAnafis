//! Public Number operators with native dispatch and direct component arithmetic.

use core::{
    cmp::Ordering,
    fmt::{Debug, Display, Formatter, Result as FmtResult},
    hash::{Hash, Hasher},
    ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign},
};

use super::{Complex, IntMath, Number, NumberRepr, NumberStorage, Real};

// Trait methods select ownership; the kernels below own tier dispatch and reuse.
macro_rules! binary_arithmetic {
    ($trait:ident, $method:ident, $borrowed:ident, $owned:ident, $left_owned:ident, $right_owned:ident) => {
        impl $trait for &Number {
            type Output = Number;

            #[inline]
            fn $method(self, rhs: Self) -> Number {
                self.$borrowed(rhs)
            }
        }

        impl $trait for Number {
            type Output = Self;

            #[inline]
            fn $method(self, rhs: Self) -> Self {
                self.$owned(rhs)
            }
        }

        impl $trait<&Self> for Number {
            type Output = Self;

            #[inline]
            fn $method(self, rhs: &Self) -> Self {
                self.$left_owned(rhs)
            }
        }

        impl $trait<Number> for &Number {
            type Output = Number;

            #[inline]
            fn $method(self, rhs: Number) -> Number {
                self.$right_owned(rhs)
            }
        }
    };
}

macro_rules! binary_kernels {
    ($borrowed:ident, $owned:ident, $left_owned:ident, $right_owned:ident,
     $complex_real:expr, $real_complex:expr,
     $operator:tt $(, $integer:path)?) => {
        #[inline]
        fn $borrowed(&self, rhs: &Self) -> Self {
            match (self.representation(), rhs.representation()) {
                (NumberRepr::Real(a), NumberRepr::Real(b)) => (a $operator b).into(),
                (NumberRepr::Complex(a), NumberRepr::Complex(b)) => (a $operator b).into(),
                (NumberRepr::Complex(a), NumberRepr::Real(b)) => ($complex_real)(a, b).into(),
                (NumberRepr::Real(a), NumberRepr::Complex(b)) => ($real_complex)(a, b).into(),
            }
        }

        #[inline]
        fn $owned(self, rhs: Self) -> Self {
            match (self.into_representation(), rhs.into_representation()) {
                (NumberRepr::Real(a), NumberRepr::Real(b)) => {
                    $(if let (Real::Int(lhs), Real::Int(other)) = (&a, &b) {
                        return Self::from_int($integer(lhs, other));
                    })?
                    (a $operator b).into()
                }
                (NumberRepr::Complex(a), NumberRepr::Complex(b)) => (a $operator b).into(),
                (NumberRepr::Complex(a), NumberRepr::Real(b)) => ($complex_real)(&a, &b).into(),
                (NumberRepr::Real(a), NumberRepr::Complex(b)) => ($real_complex)(&a, &b).into(),
            }
        }

        #[inline]
        fn $left_owned(self, rhs: &Self) -> Self {
            match (self.into_representation(), rhs.representation()) {
                (NumberRepr::Real(a), NumberRepr::Real(b)) => (a $operator b).into(),
                (NumberRepr::Complex(a), NumberRepr::Complex(b)) => (a $operator b).into(),
                (NumberRepr::Complex(a), NumberRepr::Real(b)) => ($complex_real)(&a, b).into(),
                (NumberRepr::Real(a), NumberRepr::Complex(b)) => ($real_complex)(&a, b).into(),
            }
        }

        #[inline]
        fn $right_owned(&self, rhs: Self) -> Self {
            match (self.representation(), rhs.into_representation()) {
                (NumberRepr::Real(a), NumberRepr::Real(b)) => (a $operator b).into(),
                (NumberRepr::Complex(a), NumberRepr::Complex(b)) => (a $operator b).into(),
                (NumberRepr::Real(a), NumberRepr::Complex(b)) => ($real_complex)(a, &b).into(),
                (NumberRepr::Complex(a), NumberRepr::Real(b)) => ($complex_real)(a, &b).into(),
            }
        }
    };
}

binary_arithmetic!(
    Add,
    add,
    add_borrowed,
    add_owned,
    add_owned_borrowed,
    add_borrowed_owned
);
binary_arithmetic!(
    Sub,
    sub,
    sub_borrowed,
    sub_owned,
    sub_owned_borrowed,
    sub_borrowed_owned
);
binary_arithmetic!(
    Mul,
    mul,
    mul_borrowed,
    mul_owned,
    mul_owned_borrowed,
    mul_borrowed_owned
);
binary_arithmetic!(
    Div,
    div,
    div_borrowed,
    div_owned,
    div_owned_borrowed,
    div_borrowed_owned
);

impl Number {
    binary_kernels!(
        add_borrowed,
        add_owned,
        add_owned_borrowed,
        add_borrowed_owned,
        |value: &Complex, scalar: &Real| Complex {
            re: &value.re + scalar,
            im: value.im.clone(),
        },
        |scalar: &Real, value: &Complex| Complex {
            re: &value.re + scalar,
            im: value.im.clone(),
        },
        +,
        IntMath::add
    );
    binary_kernels!(
        sub_borrowed,
        sub_owned,
        sub_owned_borrowed,
        sub_borrowed_owned,
        |value: &Complex, scalar: &Real| Complex {
            re: &value.re - scalar,
            im: value.im.clone(),
        },
        |scalar: &Real, value: &Complex| Complex {
            re: scalar - &value.re,
            im: -&value.im,
        },
        -,
        IntMath::sub
    );
    binary_kernels!(
        mul_borrowed,
        mul_owned,
        mul_owned_borrowed,
        mul_borrowed_owned,
        |value: &Complex, scalar: &Real| value * scalar,
        |scalar: &Real, value: &Complex| value * scalar,
        *,
        IntMath::mul
    );
    binary_kernels!(
        div_borrowed,
        div_owned,
        div_owned_borrowed,
        div_borrowed_owned,
        Self::div_real,
        Self::real_div,
        /
    );

    /// Divides each component by a finite nonzero scalar without squaring it,
    /// and delegates zero or nonfinite divisors to Annex G complex division.
    #[inline]
    fn div_real(value: &Complex, scalar: &Real) -> Complex {
        if scalar.is_zero() || !scalar.is_finite() {
            return value
                / Complex {
                    re: scalar.clone(),
                    im: Real::zero(),
                };
        }
        Complex {
            re: &value.re / scalar,
            im: &value.im / scalar,
        }
    }

    /// Divides a real scalar by a complex value through checked/scaled complex division.
    #[inline]
    fn real_div(scalar: &Real, value: &Complex) -> Complex {
        Complex {
            re: scalar.clone(),
            im: Real::zero(),
        } / value
    }
}

// Primitive literals use the same dispatch as Number operands. Keep operand
// order explicit so subtraction and division retain meaning.
macro_rules! literal_arithmetic {
    ($trait:ident, $method:ident, $operator:tt; $($ty:ty),*) => {
        $(
            impl $trait<$ty> for Number {
                type Output = Self;

                #[inline]
                fn $method(self, rhs: $ty) -> Self { self $operator Self::from(rhs) }
            }
            impl $trait<$ty> for &Number {
                type Output = Number;

                #[inline]
                fn $method(self, rhs: $ty) -> Number { self $operator &Number::from(rhs) }
            }
            impl $trait<Number> for $ty {
                type Output = Number;

                #[inline]
                fn $method(self, rhs: Number) -> Number { Number::from(self) $operator rhs }
            }
            impl $trait<&Number> for $ty {
                type Output = Number;

                #[inline]
                fn $method(self, rhs: &Number) -> Number { &Number::from(self) $operator rhs }
            }
        )*
    };
}
literal_arithmetic!(Add, add, +; i64, f64);
literal_arithmetic!(Sub, sub, -; i64, f64);
literal_arithmetic!(Mul, mul, *; i64, f64);
literal_arithmetic!(Div, div, /; i64, f64);

impl AddAssign<&Self> for Number {
    #[inline]
    fn add_assign(&mut self, rhs: &Self) {
        *self = &*self + rhs;
    }
}

impl AddAssign for Number {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = &*self + rhs;
    }
}

impl SubAssign<&Self> for Number {
    #[inline]
    fn sub_assign(&mut self, rhs: &Self) {
        *self = &*self - rhs;
    }
}

impl SubAssign for Number {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = &*self - rhs;
    }
}

impl Neg for Number {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        match self.into_representation() {
            NumberRepr::Real(v) => (-v).into(),
            NumberRepr::Complex(mut v) => {
                v.re = -&v.re;
                v.im = -&v.im;
                Self::from(v)
            }
        }
    }
}

impl Neg for &Number {
    type Output = Number;

    #[inline]
    fn neg(self) -> Number {
        match self.representation() {
            NumberRepr::Real(value) => (-value).into(),
            NumberRepr::Complex(value) => (-value).into(),
        }
    }
}

impl PartialEq for Number {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        let (a, b) = self.components();
        let (c, d) = other.components();
        a == c && b == d
    }
}

impl PartialOrd for Number {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        let (a, b) = self.components();
        let (c, d) = other.components();
        if b.is_zero() && d.is_zero() {
            a.partial_cmp(c)
        } else {
            (self == other).then_some(Ordering::Equal)
        }
    }
}

impl Hash for Number {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        let (re, im) = self.components();
        0_u8.hash(state);
        re.hash(state);
        im.hash(state);
    }
}

impl Display for Number {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self.representation() {
            NumberRepr::Real(v) => Display::fmt(v, f),
            NumberRepr::Complex(v) => Display::fmt(v, f),
        }
    }
}

impl Debug for Number {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match self.representation() {
            NumberRepr::Real(v) => Debug::fmt(v, f),
            NumberRepr::Complex(v) => Debug::fmt(v, f),
        }
    }
}
