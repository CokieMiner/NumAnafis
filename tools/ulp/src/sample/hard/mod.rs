//! Hard operands: where a kernel changes regime, cancels, or rounds close to
//! a midpoint. Each family mirrors `table/` (`algebraic`, `circular`,
//! `exponential`, `logarithm`, `error`, `eulerian`) and exposes generators of
//! type `Hard`.

use super::{Draw, Operands, Rng};

mod algebraic;
mod circular;
mod elliptic;
mod error;
mod eulerian;
mod exponential;
mod hermite;
mod lambert;
mod logarithm;
mod zeta;

pub use algebraic::AlgebraicHard;
pub use circular::CircularHard;
pub use elliptic::EllipticHard;
pub use error::ErrorHard;
pub use eulerian::EulerianHard;
pub use exponential::{ExponentialHard, PowerBase};
pub use hermite::HermiteHard;
pub use lambert::LambertHard;
pub use logarithm::LogarithmHard;
pub use zeta::ZetaHard;
