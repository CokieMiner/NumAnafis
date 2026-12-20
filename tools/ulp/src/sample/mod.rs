//! Operand generation: a counter-based generator, so each sample depends only
//! on the seed and its index; the input modes; and the hard operands of each
//! family.

use super::{Case, Native, Operands};

mod hard;
mod inputs;
mod rng;

pub use hard::{
    AlgebraicHard, CircularHard, EllipticHard, ErrorHard, EulerianHard, ExponentialHard,
    HermiteHard, LambertHard, LogarithmHard, PowerBase, ZetaHard,
};
pub use inputs::{Draw, Hard, Inputs};
pub use rng::Rng;
