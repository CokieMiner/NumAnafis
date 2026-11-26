//! Algebraic functions: `hypot` and `cbrt`, real and complex square roots,
//! and the complex `hypot`.
//!
//! Each kernel file has its proof beside it in a `.md` file of the same name.

use super::{
    Accumulator, Binary, ComplexQuotient, Dekker, Kernel, Multiplier, Root, SHIFT, Tables,
};

mod cbrt;
mod complex_hypot;
mod norm;

pub use cbrt::CubeRoot;
pub use complex_hypot::ComplexHypotenuse;
pub use norm::{ComplexNorm, Hypotenuse, SquareRoot};
