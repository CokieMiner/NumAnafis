//! Error, Dawson, and Faddeeva functions: table entries, Arb references, and
//! hard operands.

use super::{Ball, Bound, Case, Disc, Draw, Function, Operands, Rng};

mod hard;
mod reference;
mod table;

pub use hard::ErrorHard;
pub use reference::{ComplexError, RealError};
