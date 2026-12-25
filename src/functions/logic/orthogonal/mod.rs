//! Orthogonal polynomial functions: the Hermite function $H_{\nu}(x)$ and
//! the associated Legendre (Ferrers) function $P_{\nu}^{\mu}(x)$.
//!
//! Each kernel file has its proof beside it in a `.md` file of the same name.

use super::{
    Angle, Arcsine, Binary, DIGAMMA, FixedPower, Gamma, Kernel, Multiplier, NATURAL_LOGARITHM,
    Polygamma, Power, Quad, Reduction, Root, Rounding, Tables, Wide,
};

mod hermite;
mod legendre;

pub use hermite::HermiteFunction;
pub use legendre::LegendreFunction;
