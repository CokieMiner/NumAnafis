//! Real Bessel function kernels $J_{\nu}(x)$, $Y_{\nu}(x)$, $I_{\nu}(x)$, and
//! $K_{\nu}(x)$ for continuous real order $\nu$ and real argument $x$.

use super::{
    Angle, Binary, Gamma, Kernel, Multiplier, NATURAL_BASE, NATURAL_LOGARITHM, Power, Quad,
    Reduction, Root, Rounding, Tables, Wide,
};

#[expect(
    clippy::module_inception,
    reason = "The family facade re-exports the kernel of the same name"
)]
mod bessel;
mod bessel_math;
mod bessel_modified;
mod bessel_ordinary;
mod bessel_quad;
mod bessel_zero_one;

pub use bessel::BesselFunction;
pub use bessel_math::BesselMath;
pub use bessel_modified::BesselModified;
pub use bessel_ordinary::BesselOrdinary;
pub use bessel_quad::BesselQuad;
pub use bessel_zero_one::BesselZeroOne;
