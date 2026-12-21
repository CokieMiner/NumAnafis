//! Operand generation: a counter-based generator, so each sample depends only
//! on the seed and its index, and the input modes.

use super::{Case, Native, Operands};

mod inputs;
mod rng;

pub use inputs::{Draw, Hard, Inputs};
pub use rng::Rng;
