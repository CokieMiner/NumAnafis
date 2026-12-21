//! Real associated Legendre (Ferrers) function $P_{\nu}^{\mu}(x)$ on $[-1, 1]$
//! with the Condon–Shortley phase (NIST DLMF 14.3.1).
//!
//! `legendre.rs` owns validation, exact degree symmetry
//! $P_{-\nu - 1}^{\mu}(x) = P_{\nu}^{\mu}(x)$, endpoint limits at $x = \pm 1$,
//! the exact origin formula at $x = 0$, closed forms for $\nu' \in \lbrace 0, 1, 2\rbrace$,
//! fast integer recurrences for $0 \le |m| \le n \le 512$, and shared
//! double-word helpers. `legendre_continuous.rs` implements the super-stable
//! $x > 0$ hypergeometric and upward $\nu/\mu$ recurrences, Hobson's
//! trigonometric expansion (Abramowitz & Stegun 8.10.7), the pole-free
//! integer-order connection series (DLMF 15.8.10/15.8.12), and the general
//! $x < 0$ connection formula. `legendre_cold.rs` and `legendre_quad.rs` hold
//! the 256-bit `Quad` fallbacks for deep cancellation and near-integer orders.

use super::{
    Angle, Arcsine, Binary, DIGAMMA, Gamma, Kernel, Multiplier, NATURAL_LOGARITHM, Polygamma,
    Power, Quad, Reduction, Root, Rounding, Tables, Wide,
};

#[expect(
    clippy::module_inception,
    reason = "The real kernel keeps its function name beside legendre.md and legendre.py"
)]
mod legendre;
mod legendre_cold;
mod legendre_continuous;
mod legendre_math;
mod legendre_quad;

pub use legendre::LegendreFunction;
pub use legendre_cold::LegendreCold;
pub use legendre_continuous::LegendreContinuous;
pub use legendre_math::LegendreMath;
pub use legendre_quad::LegendreQuad;
