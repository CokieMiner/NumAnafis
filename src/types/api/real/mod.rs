//! Public real representation, operators, comparison, and elementary evaluation.

mod arithmetic;
mod checked;
mod comparison;
mod value;

pub use super::{
    FiniteKey, FloatMath, FloatType, IntMath, IntType, RationalMath, RationalType, RealProjection,
};
pub use value::Real;
