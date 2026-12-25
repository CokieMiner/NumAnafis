//! Certified constants of the kernels: tables, reduction constants, and
//! polynomial coefficients, all associated constants of `Tables`, grouped by
//! kernel family.
//!
//! The script `<kernel>.py` beside each kernel certifies the words of its
//! file here, and generates those defined by a rule.

mod algebraic;
mod area;
mod bessel;
mod circular;
mod constants;
mod elliptic;
mod error;
mod eulerian;
mod exponential;
mod hyperbolic;
mod lambert;
mod logarithm;
mod orthogonal;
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
mod shared;
mod zeta;

pub use constants::Tables;
