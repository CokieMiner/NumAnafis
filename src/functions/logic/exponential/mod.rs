//! Exponential functions: $e^x$, $2^x$, $10^x$, $e^x - 1$, real powers $x^y$,
//! complex exponentials, $e^z - 1$, and complex powers $z^w$.
//!
//! Each kernel file has its proof beside it in a `.md` file of the same name.

use super::{
    Angle, BINARY_BASE, Bearing, Binary, ComplexLogarithm, Dekker, Kernel, Multiplier, NATURAL_BASE,
    NATURAL_LOGARITHM, Reduction, Rounding, SHIFT, Scaled, Tables, Wide,
};

mod complex;
mod complex_power;
mod complex_power_fixed;
mod complex_power_wide;
mod exp;
mod fixed_arithmetic;
mod minus_one;
mod pow;

pub use complex::ComplexExponential;
pub use complex_power::ComplexPower;
pub use complex_power_fixed::FixedPower;
pub use complex_power_wide::WidePower;
pub use exp::{DECIMAL_BASE, Exponential, MINUS_ONE_BASE, Power};
pub use fixed_arithmetic::FixedWord;
pub use minus_one::ComplexExponentialMinusOne;
pub use pow::Exponentiation;
