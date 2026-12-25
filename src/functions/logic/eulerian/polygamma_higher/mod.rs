//! Higher-order real and complex polygamma kernels ($\psi^{(n)}$, $n \ge 3$).

use super::{
    Angle, Beta, Binary, FixedPower, Gamma, Kernel, Multiplier, NATURAL_LOGARITHM, Polygamma,
    Power, Reduction, Root, Rounding, SHIFT, Tables, Wide,
};

mod complex_polygamma_fourier;
mod complex_polygamma_higher;
mod complex_polygamma_higher_cold;
mod complex_polygamma_higher_wide;
mod complex_polygamma_overflow;
mod complex_polygamma_steep;
#[expect(
    clippy::module_inception,
    reason = "Keeps the higher-order kernel, proof, and certificate under the same name"
)]
mod polygamma_higher;
mod polygamma_higher_cold;
mod polygamma_higher_reflection;

pub use complex_polygamma_fourier::{
    BridgedFourierLhp, FourierLhpHigh, FourierWindowOverflow, HalfLineFourier, LowerFourierLhp,
    PoleWindowOverflow,
};
pub use complex_polygamma_higher::{
    Binary32ComplexHigherPolygamma, Binary64ComplexHigherPolygamma, ComplexHigherPolygamma,
};
pub use complex_polygamma_higher_cold::{CompleteComplexHigherPolygamma, RhpHigh};
pub use complex_polygamma_higher_wide::{BridgedComplexUnit, ComplexEm, ComplexWideComplete};
pub use complex_polygamma_overflow::{
    ComplexWedgeOverflow, HurwitzTerm, HurwitzTerms, OverflowState, WEDGE_MARGIN,
};
pub use complex_polygamma_steep::SteepOverflow;
pub use polygamma_higher::{Binary32HigherPolygamma, Binary64HigherPolygamma, HigherPolygamma};
pub use polygamma_higher_cold::CompleteHigherPolygamma;
pub use polygamma_higher_reflection::ReflectionCompleteHigher;
