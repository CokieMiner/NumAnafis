//! Hyperbolic functions, their complex counterparts, the complex circular
//! functions rotated from them (C11 Annex G), and the complex cardinal sine.
//!
//! Each kernel file has its proof beside it in a `.md` file of the same name.

use super::{
    Angle, Binary, Circular, ComplexQuotient, Dekker, Kernel, Multiplier, NATURAL_BASE, Power,
    SHIFT, Scaled, Tables, Wide,
};

mod complex_hyperbolic;
mod complex_sinc;
mod sinh;
mod tangent;

pub use complex_hyperbolic::ComplexHyperbolic;
pub use complex_sinc::ComplexCardinalSine;
pub use sinh::{Hyperbolic, HyperbolicPair};
pub use tangent::{ComplexCircular, ComplexTangent};
