//! Correctly rounded and exact operations, error-free transformations,
//! complex products, quotients, and fused multiply-adds, and the FMA dispatch
//! that every family builds on.
//!
//! Each kernel file has its proof beside it in a `.md` file of the same name.

#[cfg(all(
    not(feature = "std"),
    any(
        test,
        not(any(
            target_feature = "sse2",
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))
    )
))]
use super::Tables;

mod accumulator;
mod binary;
mod complex_fused;
mod dispatch;
mod fused;
mod multiplier;
mod product;
mod quad;
mod quotient;
mod root;
mod rounding;
mod scaled;
mod wide;

pub use accumulator::Accumulator;
pub use binary::{Binary, SHIFT};
pub use complex_fused::ComplexFused;
pub use dispatch::Kernel;
pub use fused::Fused;
#[cfg(all(
    feature = "std",
    any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
))]
pub use multiplier::Fma;
pub use multiplier::{Dekker, Multiplier};
pub use product::ComplexProduct;
pub use quad::Quad;
pub use quotient::ComplexQuotient;
pub use root::Root;
pub use rounding::Rounding;
pub use scaled::Scaled;
pub use wide::Wide;
