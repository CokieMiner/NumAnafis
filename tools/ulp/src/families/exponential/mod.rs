//! Exponential, hyperbolic, and power functions: table entries, references,
//! and hard operands.

use super::{
    AlgebraicReference, Bound, CircularHard, Draw, Function, LogarithmHard, Operands, Rng,
};

mod hard;
mod reference;
mod table;

pub use hard::{ExponentialHard, PowerBase};
pub use reference::{ExponentialReference, Reciprocal};
