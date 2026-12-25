//! Native kernels: `Numeric` for `f32`, `f64`, `Complex<f32>`, and `Complex<f64>`.
//!
//! `api` binds each `Numeric` method to its kernel. `logic` holds the kernels,
//! one folder per function family, each with its error proof beside it.
//! Functions without a proved kernel return NaN.

mod api;
mod logic;

pub use logic::{
    Arcsine, Arctangent, AreaSine, AreaTangent, BesselFunction, BetaFunction, Circular,
    ComplexArcsine, ComplexArctangent, ComplexAreaSine, ComplexAreaTangent, ComplexBaseLogarithm,
    ComplexBearing, ComplexBetaFunction, ComplexCardinalSine, ComplexCircular,
    ComplexErrorFunction, ComplexExponential, ComplexExponentialMinusOne, ComplexFused,
    ComplexGammaFunction, ComplexHyperbolic, ComplexHypotenuse, ComplexLogarithm, ComplexNorm,
    ComplexPolygammaFunction, ComplexPower, ComplexProduct, ComplexQuotient, ComplexTangent,
    ComplexZetaDerivFunction, ComplexZetaFunction, CubeRoot, DawsonIntegral, EllipticIntegral,
    ErrorFunction, Exponential, Exponentiation, Fused, GammaFunction, HermiteFunction, Hyperbolic,
    Hypotenuse, LambertFunction, LegendreFunction, Logarithm, PolygammaFunction, Root, Rounding,
    ZetaDerivFunction, ZetaFunction,
};

#[cfg(test)]
mod tests;
