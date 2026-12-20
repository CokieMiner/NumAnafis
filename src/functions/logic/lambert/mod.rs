//! The Lambert $W$ function, the solution of $we^w = z$, on its real
//! branches $W_{0}$ and $W_{-1}$.
//!
//! Each kernel file has its proof beside it in a `.md` file of the same name.

use super::{Binary, Kernel, Multiplier, NATURAL_LOGARITHM, Reduction, Root, Tables};

#[expect(
    clippy::module_inception,
    reason = "The kernel keeps its function name beside its proof and certificate"
)]
mod lambert;

pub use lambert::LambertFunction;
