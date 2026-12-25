//! Real and complex polygamma kernels ($\psi^{(m)}$, $m = 0, 1, 2$), series,
//! and reflection.

use super::{
    Angle, Bearing, Binary, Binary32ComplexHigherPolygamma, Binary32HigherPolygamma,
    Binary64ComplexHigherPolygamma, Binary64HigherPolygamma, ComplexGamma, ComplexLogarithm,
    HalfLineFourier, Kernel, Multiplier, NATURAL_LOGARITHM, Power, Quad, Reduction, Rounding,
    SHIFT, Tables, Wide,
};

mod complex_polygamma;
mod complex_polygamma_series;
#[expect(
    clippy::module_inception,
    reason = "Keeps the low-order kernel, proof, and certificate under the same name"
)]
mod polygamma;
mod polygamma_reflection;

pub use complex_polygamma::ComplexPolygammaFunction;
pub use polygamma::{DIGAMMA, Polygamma, PolygammaFunction, TETRAGAMMA, TRIGAMMA};
pub use polygamma_reflection::CompletePolygamma;
