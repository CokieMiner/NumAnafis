//! Measured function families: each family owns its table entries, proved
//! bounds (`docs/BOUNDS.md`), MPFR/MPC/Arb reference values, and hard-operand
//! generators.

use super::{Ball, Bound, Case, Disc, Draw, Function, Operands, Rng};

mod algebraic;
mod circular;
mod elliptic;
mod error;
mod eulerian;
mod exponential;
mod hermite;
mod lambert;
mod legendre;
mod logarithm;
mod zeta;

pub use algebraic::AlgebraicReference;
pub use circular::CircularHard;
pub use exponential::{ExponentialHard, ExponentialReference, Reciprocal};
pub use logarithm::LogarithmHard;
