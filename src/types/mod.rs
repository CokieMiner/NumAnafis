//! Numeric API and native real and complex implementations.

mod api;
mod logic;

pub use api::{Complex, FloatType, IntType, Number, RationalType, Real, c, i, n, r};
pub use logic::{
    ComplexArithmetic, ComplexStorage, FiniteKey, FloatMath, IntMath, NumberRepr, NumberStorage,
    RationalConstruction, RationalMath, RealArithmetic, RealDistance, RealProjection,
};

#[cfg(test)]
mod tests;
