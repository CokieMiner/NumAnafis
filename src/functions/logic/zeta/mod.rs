//! The Riemann zeta function $\zeta$ and its derivatives $\zeta^{(n)}$.
//!
//! Each kernel file has its proof beside it in a `.md` file of the same name.

use super::{
    Angle, Bearing, Beta, Binary, ComplexGamma, ComplexQuotient, Dekker, FixedPower, Gamma, Kernel,
    Multiplier, NATURAL_LOGARITHM, Power, Reduction, Root, Rounding, SHIFT, Tables, Wide,
};

mod complex_zeta;
mod complex_zeta_f32;
mod complex_zeta_rs;
mod complex_zeta_series;
#[expect(
    clippy::module_inception,
    reason = "The real kernel keeps its function name beside zeta.md and zeta.py"
)]
mod zeta;

pub use complex_zeta::ComplexZetaFunction;
pub use complex_zeta_f32::ComplexZetaF32;
pub use complex_zeta_rs::{ComplexZetaCold, RS_T_MAX};
pub use complex_zeta_series::ComplexZetaSeries;
pub use zeta::ZetaFunction;
