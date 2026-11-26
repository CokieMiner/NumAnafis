//! Public Number inspection, projections, and scalar component access.

use core::{cmp::Ordering, hash::Hasher};

use crate::traits::Numeric;

use super::{
    Complex, FloatMath, IntType, Number, NumberRepr, NumberStorage, Real, RealDistance,
    RealProjection,
};

macro_rules! scalar_predicate {
    ($name:ident, |$parts:pat_param| $test:expr, $doc:literal) => {
        #[doc = $doc]
        #[inline]
        #[must_use]
        pub fn $name(&self) -> bool {
            let $parts = self.components();
            $test
        }
    };
}

impl Number {
    /// Borrows the real and imaginary components. A real value has an exact
    /// zero imaginary component.
    #[inline]
    #[must_use]
    pub fn components(&self) -> (&Real, &Real) {
        match self.representation() {
            NumberRepr::Real(value) => (value, &Real::Int(0)),
            NumberRepr::Complex(value) => (&value.re, &value.im),
        }
    }

    /// Copies the components into a typed complex value.
    #[inline]
    #[must_use]
    pub fn to_complex(&self) -> Complex {
        let (re, im) = self.components();
        Complex {
            re: re.clone(),
            im: im.clone(),
        }
    }

    /// Whether every component is an exact integer or rational.
    #[inline]
    #[must_use]
    pub fn is_exact(&self) -> bool {
        let (re, im) = self.components();
        re.is_exact() && im.is_exact()
    }

    /// Total order of representations, comparing the real and then the
    /// imaginary component with [`Real::representation_cmp`].
    #[inline]
    #[must_use]
    pub fn representation_cmp(&self, other: &Self) -> Ordering {
        let (a, b) = self.components();
        let (c, d) = other.components();
        a.representation_cmp(c)
            .then_with(|| b.representation_cmp(d))
    }

    /// Hash consistent with [`Self::representation_cmp`].
    #[inline]
    pub fn representation_hash<H: Hasher>(&self, state: &mut H) {
        let (re, im) = self.components();
        re.representation_hash(state);
        im.representation_hash(state);
    }

    scalar_predicate!(
        is_real,
        |(_, im)| im.is_zero(),
        "Whether this is an ordinary real scalar."
    );
    scalar_predicate!(
        is_complex,
        |(_, im)| !im.is_zero(),
        "Whether this is an ordinary scalar with nonzero imaginary part."
    );
    scalar_predicate!(
        is_int,
        |(re, im)| im.is_zero() && re.is_int(),
        "Whether this value is a real integer. Finite floats pass only when their stored value has no fractional part; this does not establish computation exactness."
    );
    scalar_predicate!(
        is_one,
        |(re, im)| im.is_zero() && re.is_one(),
        "Whether the value is the multiplicative identity."
    );
    scalar_predicate!(
        is_neg_one,
        |(re, im)| im.is_zero() && re.is_neg_one(),
        "Whether the value is negative one."
    );
    scalar_predicate!(
        is_negative,
        |(re, im)| im.is_zero() && re.is_negative(),
        "Whether the value is a strictly negative real scalar."
    );
    scalar_predicate!(
        is_positive,
        |(re, im)| im.is_zero() && re.is_positive(),
        "Whether the value is a strictly positive real scalar."
    );

    /// Whether every component is zero.
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        match self.representation() {
            NumberRepr::Real(v) => v.is_zero(),
            NumberRepr::Complex(v) => v.is_zero(),
        }
    }

    /// Whether every real component is an integer, including integral floats.
    /// For complex values this tests membership in the Gaussian integers.
    /// Membership follows the represented components, including approximate integral floats.
    #[inline]
    #[must_use]
    pub fn is_int_ring(&self) -> bool {
        match self.representation() {
            NumberRepr::Real(value) => value.is_int(),
            NumberRepr::Complex(value) => value.re.is_int() && value.im.is_int(),
        }
    }

    /// Squared modulus, `re² + im²`.
    #[inline]
    #[must_use]
    pub fn norm_sq(&self) -> Self {
        match self.representation() {
            NumberRepr::Real(v) => (v * v).into(),
            NumberRepr::Complex(v) => v.norm_sq().into(),
        }
    }

    /// Principal argument, `atan2(im, re)`.
    #[inline]
    #[must_use]
    pub fn arg(&self) -> Self {
        let (re, im) = self.components();
        im.atan2(re).into()
    }

    /// Explicit projection to the real scalar component as `f64`, rounded once.
    #[inline]
    #[must_use]
    pub fn to_f64(&self) -> f64 {
        self.components().0.to_f64()
    }

    /// Explicit real-component projection to `f32`, rounded once from exact tiers.
    #[inline]
    #[must_use]
    pub fn to_f32(&self) -> f32 {
        self.components().0.to_f32()
    }

    /// Truncating real-component projection to `i64`.
    #[inline]
    #[must_use]
    pub fn to_int(&self) -> IntType {
        self.components().0.to_int()
    }

    /// Explicit approximate conversion preserving every component.
    #[inline]
    #[must_use]
    pub fn to_float(&self) -> Self {
        match self.representation() {
            NumberRepr::Real(v) => v.to_float().into(),
            NumberRepr::Complex(v) => v.to_float().into(),
        }
    }

    /// Total order by magnitude, then real and imaginary components.
    #[inline]
    #[must_use]
    pub fn total_cmp(&self, other: &Self) -> Ordering {
        let (a, b) = self.components();
        let (c, d) = other.components();
        FloatMath::total_cmp(
            &Numeric::hypot(&a.float_value(), &b.float_value()),
            &Numeric::hypot(&c.float_value(), &d.float_value()),
        )
        .then_with(|| a.total_cmp(c))
        .then_with(|| b.total_cmp(d))
    }

    /// Finite complex distance bounded by the modulus of `tolerance`.
    #[must_use]
    pub fn approx_eq_number(&self, other: &Self, tolerance: &Self) -> bool {
        if !self.is_finite() || !other.is_finite() || !tolerance.is_finite() {
            return false;
        }
        let (re, im) = self.components();
        let (other_re, other_im) = other.components();
        let (tr, ti) = tolerance.components();
        if im == other_im && ti.is_zero() {
            return re.distance_within(other_re, &tr.abs());
        }
        if tolerance.is_zero() {
            return self == other;
        }
        Numeric::hypot(&re.distance_float(other_re), &im.distance_float(other_im))
            <= Numeric::hypot(&tr.float_value(), &ti.float_value())
    }
}
