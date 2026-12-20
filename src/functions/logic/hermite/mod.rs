//! Real Hermite function $H_{\nu}(x)$ for continuous degree $\nu$ and real
//! argument $x$, reducing to the physicists' Hermite polynomials at
//! nonnegative integer degrees.
//!
//! `hermite.rs` owns validation, special values, fast small integer degrees
//! $n \in \lbrace 0, \dots, 5\rbrace$, scaled double-word recurrence with
//! 256-bit `Quad` root-cancellation fallback for integer $n \in [6, 512]$,
//! and dispatch. `hermite_continuous.rs` implements the negative-degree
//! saddle-point quadrature, Olver $F_{2,0}$ asymptotics, positive-argument
//! upward recurrence, and Kummer $M(a, b, z)$ power series. `hermite_cold.rs` holds
//! the 256-bit `Quad` cold paths and the `FixedPower` large-parameter
//! frontier.

use super::{
    Angle, Binary, Dekker, FixedPower, Gamma, Kernel, Multiplier, NATURAL_LOGARITHM, Power, Quad,
    Reduction, Root, Rounding, Tables, Wide,
};

#[expect(
    clippy::module_inception,
    reason = "The real kernel keeps its function name beside hermite.md and hermite.py"
)]
mod hermite;
mod hermite_cold;
mod hermite_continuous;
mod hermite_saddle;

pub use hermite::HermiteFunction;
pub use hermite_cold::HermiteCold;
pub use hermite_continuous::HermiteContinuous;
pub use hermite_saddle::HermiteSaddle;
