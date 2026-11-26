//! Integer, rational, and floating-point arithmetic facades of the backend.

mod native;

pub use super::{FloatType, IntType, RationalConstruction, RationalType};
pub use native::{FloatMath, IntMath, RationalMath};
