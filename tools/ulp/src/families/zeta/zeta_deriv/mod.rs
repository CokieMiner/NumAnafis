//! Arb references, mixed-bound magnitudes, and gate predicates for real and
//! complex $\zeta^{(n)}(z)$ (`zeta_deriv.md`, `complex_zeta_deriv.md`).

use super::{Ball, Disc, ZetaReference};

mod arb_dirichlet;
mod arb_eval;
mod dispatch;
mod gates;

pub use arb_eval::ZetaDerivArb;
pub use dispatch::ZetaDerivRef;
pub use gates::ZetaDerivGate;

#[cfg(test)]
mod tests;
