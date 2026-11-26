//! Internal representation access for public numeric values.

use core::num::NonZeroU64;

use super::{Complex, FloatType, IntType, Real};

/// Storage of a [`super::Number`]: a real value, or a complex value whose
/// imaginary part is not a positive zero.
#[derive(Clone, Debug)]
pub enum NumberRepr {
    /// A real value; the imaginary part is an exact zero.
    Real(Real),
    /// A complex value whose imaginary part is nonzero or a negative float zero.
    Complex(Complex),
}

/// Representation access for the modules that implement [`super::Number`].
pub trait NumberStorage: Sized {
    /// Borrows the representation.
    fn representation(&self) -> &NumberRepr;

    /// Moves the representation out.
    fn into_representation(self) -> NumberRepr;

    /// Borrows complex storage, or embeds real storage for one evaluation.
    fn with_complex(&self, operation: impl FnOnce(&Complex) -> Self) -> Self;
}

/// Checked discrete indices and native approximations from the real representation.
pub trait RealProjection {
    /// Rounds to nearest, with ties away from zero, without projecting exact tiers to float.
    /// Rejects nonfinite values and rounded results outside the i64 range.
    fn rounded_integer(&self) -> Option<i64>;

    /// Copies a float or rounds an exact integer or rational once to `f64`.
    fn float_value(&self) -> FloatType;

    /// Projects a float or rounds an exact integer or rational once to `f32`.
    fn float32_value(&self) -> f32;

    /// Native sqrt(|x²-1|), retaining the exact shift when x is a rational neighbor of ±1.
    fn unit_root(&self) -> FloatType;
}

/// Native projection and storage of exact complex values.
pub trait ComplexStorage {
    /// Store a native result, storing a zero component as exact zero where
    /// `exact_zero` marks it as established by an exact identity.
    fn from_native_components(native: Complex<FloatType>, exact_zero: [bool; 2]) -> Self;

    /// Float-backend projection of both components.
    fn float_components(&self) -> Complex<FloatType>;
}

/// Exact rational construction across the private representation boundary.
pub trait RationalConstruction {
    /// Constructs a reduced fraction with a positive denominator.
    fn from_reduced(numer: IntType, denom: NonZeroU64) -> Self;

    /// The positive native denominator, retaining its nonzero type invariant.
    fn positive_denominator(&self) -> NonZeroU64;
}

impl ComplexStorage for Complex {
    #[inline]
    fn from_native_components(native: Complex<FloatType>, exact_zero: [bool; 2]) -> Self {
        let Complex {
            re: real,
            im: imaginary,
        } = native;
        let [real_zero, imaginary_zero] = exact_zero;
        Self {
            re: if real_zero && real == 0.0 {
                Real::zero()
            } else {
                Real::from_float(real)
            },
            im: if imaginary_zero && imaginary == 0.0 {
                Real::zero()
            } else {
                Real::from_float(imaginary)
            },
        }
    }

    #[inline]
    fn float_components(&self) -> Complex<FloatType> {
        Complex {
            re: self.re.float_value(),
            im: self.im.float_value(),
        }
    }
}
