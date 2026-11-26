//! Real tier arithmetic, exact comparisons, projections, and `Numeric` for `Real`.

mod arithmetic;
mod comparison;
mod numeric;
mod projection;

pub use super::{
    FloatMath, FloatType, IntMath, IntType, Number, RationalConstruction, RationalMath,
    RationalType, Real, RealProjection,
};
pub use arithmetic::RealArithmetic;
pub use comparison::{FiniteKey, RealDistance};
