//! Eulerian integrals: the gamma function $\Gamma$, the logarithm of its
//! magnitude, the polygamma functions $\psi^{(m)}$, and the beta function $B$,
//! real and complex.
//!
//! Each kernel file has its proof beside it in a `.md` file of the same name.

use super::{
    Angle, Bearing, Binary, ComplexLogarithm, ComplexQuotient, Dekker, FixedPower, HyperbolicPair,
    Kernel, Multiplier, NATURAL_BASE, NATURAL_LOGARITHM, Power, Quad, Reduction, Root, Rounding,
    SHIFT, Scaled, Tables, Wide,
};

mod beta;
mod complex_narrow;
mod gamma;
mod polygamma;
mod polygamma_higher;

pub use beta::{Beta, BetaFunction, ComplexBetaFunction};
pub use gamma::{ComplexGamma, ComplexGammaFunction, GAMMA, Gamma, GammaFunction};
pub use polygamma::{ComplexPolygammaFunction, DIGAMMA, Polygamma, PolygammaFunction, TRIGAMMA};
pub use polygamma_higher::{
    Binary32ComplexHigherPolygamma, Binary32HigherPolygamma, Binary64ComplexHigherPolygamma,
    Binary64HigherPolygamma, ComplexHigherPolygamma,
};
