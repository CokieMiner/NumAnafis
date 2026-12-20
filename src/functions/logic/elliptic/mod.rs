//! Complete elliptic integrals of the first and second kind, $K(m)$ and
//! $E(m)$, with parameter $m = k^2$.
//!
//! Each kernel file has its proof beside it in a `.md` file of the same name.

use super::{Binary, Kernel, Multiplier, NATURAL_LOGARITHM, Reduction, Root, SHIFT, Tables};

#[expect(
    clippy::module_inception,
    reason = "The kernel keeps its function name beside its proof and certificate"
)]
mod elliptic;

pub use elliptic::EllipticIntegral;
