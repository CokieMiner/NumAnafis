//! Logarithms: $\ln x$, $\log_{2} x$, $\log_{10} x$, $\ln(1 + x)$, and
//! $\log_{b} x$, real and complex, and the complex `atan2`.
//!
//! Each kernel file has its proof beside it in a `.md` file of the same name.

use super::{
    Accumulator, Arctangent, Bearing, Binary, ComplexQuotient, Dekker, Kernel, Multiplier, Scaled,
    Tables, Wide,
};

mod complex;
mod complex_base;
mod complex_bearing;
mod complex_binary32;
mod log;
mod log_reduction;

pub use complex::ComplexLogarithm;
pub use complex_base::ComplexBaseLogarithm;
pub use complex_bearing::ComplexBearing;
pub use log::{BINARY_LOGARITHM, DECIMAL_LOGARITHM, Logarithm, NATURAL_LOGARITHM};
pub use log_reduction::Reduction;
