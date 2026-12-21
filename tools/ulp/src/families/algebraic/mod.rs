//! Algebraic functions: table entries, references, and hard operands.

use super::{Bound, Draw, Function, Operands, Rng};

mod hard;
mod reference;
mod table;

pub use hard::AlgebraicHard;
pub use reference::AlgebraicReference;
