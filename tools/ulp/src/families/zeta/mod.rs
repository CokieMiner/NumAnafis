//! Riemann zeta function and its derivatives: table entries, Arb references,
//! gates, and hard operands.

use super::{Ball, Bound, Disc, Draw, Function, Operands, Rng};

mod hard;
mod reference;
mod table;
mod zeta_deriv;

pub use hard::ZetaHard;
pub use reference::ZetaReference;
