//! The Riemann zeta function $\zeta$ and its derivatives $\zeta^{(n)}$.
//!
//! Each kernel file has its proof beside it in a `.md` file of the same name.

use super::{
    Angle, Bearing, Beta, Binary, ComplexGamma, ComplexQuotient, Dekker, FixedPower, Gamma, Kernel,
    Multiplier, NATURAL_LOGARITHM, Power, Quad, Reduction, Root, Rounding, SHIFT, Tables, Wide,
};

#[expect(
    clippy::module_inception,
    reason = "Groups the zeta value kernels beside zeta_deriv"
)]
mod zeta;
mod zeta_deriv;

pub use zeta::{ComplexZetaCold, ComplexZetaFunction, RS_T_MAX, ZetaFunction};
pub use zeta_deriv::{ComplexZetaDerivFunction, ZetaDerivFunction};
