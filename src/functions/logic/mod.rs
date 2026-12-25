//! Kernels for the native formats, one folder per function family.
//!
//! Internal dependencies form an acyclic computational hierarchy:
//! - `tables` — certified `const` lookup tables and mathematical constants;
//! - `shared` — exact/double-word/wide/quad arithmetic, rounding, roots, FMA dispatch;
//! - `circular`, `logarithm`, `exponential` — elementary kernels (`exponential` builds on `circular`/`logarithm`);
//! - `algebraic`, `hyperbolic`, `area` — norm/cbrt, hyperbolic/complex circular, inverse hyperbolic/circular;
//! - `error`, `eulerian`, `zeta`, `elliptic`, `lambert`, `orthogonal`, `bessel` — special functions building on the elementary layers above.

mod algebraic;
mod area;
mod bessel;
mod circular;
mod elliptic;
mod error;
mod eulerian;
mod exponential;
mod hyperbolic;
mod lambert;
mod logarithm;
mod orthogonal;
mod shared;
mod tables;
mod zeta;

pub use algebraic::{ComplexHypotenuse, ComplexNorm, CubeRoot, Hypotenuse};
pub use area::{
    AreaSine, AreaTangent, ComplexArcsine, ComplexArctangent, ComplexAreaSine, ComplexAreaTangent,
};
pub use bessel::BesselFunction;
pub use circular::{Angle, Arcsine, Arctangent, Bearing, Circular};
pub use elliptic::EllipticIntegral;
pub use error::{ComplexErrorFunction, DawsonIntegral, ErrorFunction};
pub use eulerian::{
    Beta, BetaFunction, ComplexBetaFunction, ComplexGamma, ComplexGammaFunction,
    ComplexPolygammaFunction, DIGAMMA, Gamma, GammaFunction, Polygamma, PolygammaFunction,
};
pub use exponential::{
    ComplexExponential, ComplexExponentialMinusOne, ComplexPower, Exponential, Exponentiation,
    FixedPower, Power,
};
pub use hyperbolic::{
    ComplexCardinalSine, ComplexCircular, ComplexHyperbolic, ComplexTangent, Hyperbolic,
    HyperbolicPair,
};
pub use lambert::LambertFunction;
pub use logarithm::{
    ComplexBaseLogarithm, ComplexBearing, ComplexLogarithm, Logarithm, NATURAL_LOGARITHM, Reduction,
};
pub use orthogonal::{HermiteFunction, LegendreFunction};
pub use shared::{
    Accumulator, BINARY_BASE, Binary, ComplexFused, ComplexProduct, ComplexQuotient, Fused, Kernel,
    Multiplier, NATURAL_BASE, Quad, Root, Rounding, SHIFT, Scaled, Wide,
};
pub use tables::Tables;
pub use zeta::{ComplexZetaDerivFunction, ComplexZetaFunction, ZetaDerivFunction, ZetaFunction};
