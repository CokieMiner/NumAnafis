//! Circular functions: sine, cosine, and the functions built on them.
//!
//! Each kernel file has its proof beside it in a `.md` file of the same name.

use super::{
    BINARY_BASE, Binary, Dekker, Kernel, Multiplier, NATURAL_BASE, Root, Rounding, SHIFT, Tables,
};

mod arcsine;
mod arctangent;
mod half_turns;
mod reduction;
mod sine;

pub use arcsine::Arcsine;
pub use arctangent::{Arctangent, Bearing};
pub use half_turns::{Binary32HalfTurns, Binary64HalfTurns};
pub use reduction::Angle;
pub use sine::Circular;
