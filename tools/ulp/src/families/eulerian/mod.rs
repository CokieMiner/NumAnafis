//! Eulerian functions (gamma, lgamma, polygamma, beta): table entries, Arb
//! references, and hard operands.

use super::{Ball, Bound, Case, Disc, Draw, Function, Operands, Rng};

mod hard;
mod polygamma_higher;
mod polygamma_higher_arb;
mod reference;
mod table;

pub use hard::EulerianHard;
pub use polygamma_higher_arb::HigherPolygammaArb;
pub use reference::{ComplexEulerian, RealEulerian};
