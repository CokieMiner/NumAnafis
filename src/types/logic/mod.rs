//! Native arithmetic, real and complex values, and evaluator dispatch.

mod backend;
mod complex;
mod interfaces;
mod number;
mod real;

pub use super::{Complex, FloatType, IntType, Number, RationalType, Real};
pub use backend::{FloatMath, IntMath, RationalMath};
pub use complex::ComplexArithmetic;
pub use interfaces::{
    ComplexStorage, NumberRepr, NumberStorage, RationalConstruction, RealProjection,
};
pub use real::{FiniteKey, RealArithmetic, RealDistance};
