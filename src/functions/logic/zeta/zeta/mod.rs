//! Real and complex Riemann zeta kernels $\zeta(z)$, series, and Riemann–Siegel.

use super::{
    Angle, Bearing, Beta, Binary, ComplexGamma, ComplexQuotient, FixedPower, Gamma, Kernel,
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
pub use complex_zeta_rs::{
    ComplexZetaCold, DirichletFixed, FarLhp, FarRhpFixed, RS_T_MAX, RiemannSiegel,
};
pub use complex_zeta_series::ComplexZetaSeries;
pub use zeta::ZetaFunction;
