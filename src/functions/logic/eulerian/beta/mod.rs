//! Real and complex beta kernels, series, and Euler reflection.

use super::{
    Angle, Binary, ComplexGamma, ComplexQuotient, DIGAMMA, FixedPower, GAMMA, Gamma, Kernel,
    Multiplier, NATURAL_LOGARITHM, Polygamma, Power, Reduction, Rounding, SHIFT, TRIGAMMA, Tables,
    Wide,
};

#[expect(
    clippy::module_inception,
    reason = "The real kernel keeps its function name beside beta.md and beta.py"
)]
mod beta;
mod beta_reflection;
mod complex_beta;
mod complex_beta_series;

pub use beta::{Beta, BetaFunction};
pub use beta_reflection::{CompleteBeta, FastReflectedBeta};
pub use complex_beta::ComplexBetaFunction;
