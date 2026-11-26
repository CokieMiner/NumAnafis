//! Inverse hyperbolic (area) functions and the complex inverse circular and
//! inverse hyperbolic functions built on logarithms and angles.
//!
//! Each kernel file has its proof beside it in a `.md` file of the same name.

use super::{
    Arcsine, Arctangent, Bearing, Binary, Dekker, Kernel, Logarithm, Multiplier, NATURAL_LOGARITHM,
    Reduction, Root, Scaled, Tables,
};

mod area_sine;
mod area_tangent;
mod complex_area_sine;
mod complex_area_sine_window;
mod complex_area_tangent;

pub use area_sine::AreaSine;
pub use area_tangent::AreaTangent;
pub use complex_area_sine::{ComplexArcsine, ComplexAreaSine};
pub use complex_area_sine_window::Window;
pub use complex_area_tangent::{ComplexArctangent, ComplexAreaTangent};
