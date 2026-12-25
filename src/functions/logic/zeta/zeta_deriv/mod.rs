//! Real and complex Riemann zeta derivative kernels $\zeta^{(n)}(z)$ ($n \ge 1$).

use super::{
    Angle, Bearing, Binary, ComplexGamma, ComplexZetaCold, ComplexZetaFunction, FixedPower, Gamma,
    Kernel, Multiplier, NATURAL_LOGARITHM, Power, Quad, RS_T_MAX, Reduction, Root, Rounding,
    Tables, Wide, ZetaFunction,
};

mod complex_zeta_deriv;
mod complex_zeta_deriv_cauchy;
mod complex_zeta_deriv_cold;
mod complex_zeta_deriv_f32;
mod complex_zeta_deriv_fast;
mod complex_zeta_deriv_jet;
mod complex_zeta_deriv_lhp;
mod complex_zeta_deriv_rs;
#[expect(
    clippy::module_inception,
    reason = "The real kernel keeps its function name beside zeta_deriv.md and zeta_deriv.py"
)]
mod zeta_deriv;
mod zeta_deriv_cold;
mod zeta_deriv_f32;
mod zeta_deriv_neg;
mod zeta_deriv_neg_cold;
mod zeta_deriv_quad;

pub use complex_zeta_deriv::{
    Binary64ComplexZetaDeriv, ComplexZetaDeriv, ComplexZetaDerivFunction,
};
pub use complex_zeta_deriv_cauchy::{CauchyCold, CauchyGate, CauchyGateState};
pub use complex_zeta_deriv_cold::CompleteComplexZetaDeriv;
pub use complex_zeta_deriv_f32::Binary32ComplexZetaDeriv;
pub use complex_zeta_deriv_fast::{CauchyFast, RhpFast};
pub use complex_zeta_deriv_jet::{LhpJet, RhpJet};
pub use complex_zeta_deriv_lhp::LhpFast;
pub use complex_zeta_deriv_rs::{HMinus, RsEval, ValueMinusOneWide};
pub use zeta_deriv::{Binary64ZetaDeriv, ZetaDeriv, ZetaDerivFunction};
pub use zeta_deriv_cold::CompleteZetaDeriv;
pub use zeta_deriv_f32::Binary32ZetaDeriv;
pub use zeta_deriv_neg::NegFast;
pub use zeta_deriv_neg_cold::NegCold;
pub use zeta_deriv_quad::{QUAD_MAX_ORDER, QuadFarNegFirst, QuadRiemann};
