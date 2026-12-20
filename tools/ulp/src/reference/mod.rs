//! Reference values and mixed-bound magnitudes beyond plain MPFR and MPC.
//!
//! Each family mirrors `table/` (`algebraic`, `circular`, `exponential`,
//! `logarithm`, `error`, `eulerian`). The first four implement the kernels'
//! documented special-value conventions and mixed-bound magnitudes over MPFR
//! and MPC; `error` and `eulerian` use Arb (FLINT 3) through the private `arb`
//! wrapper, the sole module in the tool that touches FFI.

use super::Operands;

mod algebraic;
mod arb;
mod circular;
mod elliptic;
mod error;
mod eulerian;
mod exponential;
mod hermite;
mod lambert;
mod logarithm;
mod polygamma_higher;
mod polygamma_higher_arb;
mod zeta;
mod zeta_deriv;

pub use algebraic::AlgebraicReference;
pub use arb::{Ball, Disc};
pub use circular::CircularReference;
pub use elliptic::EllipticReference;
pub use error::{ComplexError, RealError};
pub use eulerian::{ComplexEulerian, RealEulerian};
pub use exponential::{ExponentialReference, Reciprocal};
pub use hermite::HermiteReference;
pub use lambert::LambertReference;
pub use logarithm::LogarithmReference;
pub use polygamma_higher_arb::HigherPolygammaArb;
pub use zeta::ZetaReference;
