//! Kernels for the native formats, one folder per function family.
//!
//! Internal dependencies form an acyclic computational hierarchy:
//! - `tables` — certified `const` lookup tables and mathematical constants;
//! - `shared` — exact/double-word/wide/quad arithmetic, rounding, roots, FMA dispatch;
//! - `circular`, `logarithm`, `exponential` — elementary kernels (`exponential` builds on `circular`/`logarithm`);
//! - `algebraic`, `hyperbolic`, `area` — norm/cbrt, hyperbolic/complex circular, inverse hyperbolic/circular;
//! - `error`, `eulerian`, `zeta`, `elliptic`, `lambert`, `hermite`, `legendre` — special functions building on the elementary layers above.

mod algebraic;
mod area;
mod circular;
mod elliptic;
mod error;
mod eulerian;
mod exponential;
mod hermite;
mod hyperbolic;
mod lambert;
mod legendre;
mod logarithm;
mod shared;
mod tables;
mod zeta;

pub use algebraic::{ComplexHypotenuse, ComplexNorm, CubeRoot, Hypotenuse};
pub use area::{
    AreaSine, AreaTangent, ComplexArcsine, ComplexArctangent, ComplexAreaSine, ComplexAreaTangent,
};
pub use circular::{Angle, Arcsine, Arctangent, Bearing, Circular};
pub use elliptic::EllipticIntegral;
pub use error::{ComplexErrorFunction, DawsonIntegral, ErrorFunction};
pub use eulerian::{
    Beta, BetaFunction, ComplexBetaFunction, ComplexGamma, ComplexGammaFunction,
    ComplexPolygammaFunction, DIGAMMA, Gamma, GammaFunction, Polygamma, PolygammaFunction,
};
pub use exponential::{
    BINARY_BASE, ComplexExponential, ComplexExponentialMinusOne, ComplexPower, Exponential,
    Exponentiation, FixedPower, NATURAL_BASE, Power,
};
pub use hermite::HermiteFunction;
pub use hyperbolic::{
    ComplexCardinalSine, ComplexCircular, ComplexHyperbolic, ComplexTangent, Hyperbolic,
    HyperbolicPair,
};
pub use lambert::LambertFunction;
pub use legendre::LegendreFunction;
pub use logarithm::{
    ComplexBaseLogarithm, ComplexBearing, ComplexLogarithm, Logarithm, NATURAL_LOGARITHM, Reduction,
};
pub use shared::{
    Accumulator, Binary, ComplexFused, ComplexProduct, ComplexQuotient, Dekker, Fused, Kernel,
    Multiplier, Quad, Root, Rounding, SHIFT, Scaled, Wide,
};
pub use tables::Tables;
pub use zeta::{ComplexZetaDerivFunction, ComplexZetaFunction, ZetaDerivFunction, ZetaFunction};
