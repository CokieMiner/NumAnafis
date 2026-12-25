//! Error functions: $\operatorname{erf}$, $\operatorname{erfc}$,
//! $\operatorname{erfcx}$, Dawson's integral, $\operatorname{erfi}$, and the
//! Faddeeva function, real and complex, and the shared steps of their kernels.
//!
//! Each kernel file has its proof beside it in a `.md` file of the same name.

use super::{Angle, Binary, Kernel, Multiplier, Power, SHIFT, Scaled, Tables, Wide};

mod complex_error;
mod dawson;
mod erf;
mod faddeeva;
mod faddeeva_narrow;
mod faddeeva_series;
mod faddeeva_wide;
mod gaussian;

pub use complex_error::ComplexErrorFunction;
pub use dawson::DawsonIntegral;
pub use erf::ErrorFunction;
pub use faddeeva::{Faddeeva, PhaseTurns};
pub use faddeeva_wide::{WideDawson, WideExponential, WideFaddeeva};
pub use gaussian::Gaussian;
