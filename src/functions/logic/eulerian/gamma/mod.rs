//! Real and complex gamma and log-gamma kernels, series, and Euler reflection.

use super::{
    Angle, Bearing, Beta, Binary, ComplexLogarithm, ComplexQuotient, DIGAMMA, Dekker, FixedPower,
    HyperbolicPair, Kernel, Multiplier, NATURAL_BASE, NATURAL_LOGARITHM, Polygamma,
    PolygammaFunction, Power, Reduction, Rounding, SHIFT, Scaled, Tables,
};

mod complex_gamma;
mod complex_gamma_series;
#[expect(
    clippy::module_inception,
    reason = "The real kernel keeps its function name beside gamma.md and gamma.py"
)]
mod gamma;
mod gamma_reflection;

pub use complex_gamma::ComplexGammaFunction;
pub use complex_gamma_series::ComplexGamma;
pub use gamma::{GAMMA, Gamma, GammaFunction, LOGARITHM};
pub use gamma_reflection::Reflection;
