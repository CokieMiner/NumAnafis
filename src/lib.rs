//! Numeric values for symbolic evaluation, with exact native integer/rational
//! arithmetic and real-component complex values.
//!
//! [`Number`] stores real and complex domains in one evaluator value. [`Real`]
//! supplies its integer, rational, and approximate tiers, and [`Complex`] pairs
//! two components of any type. [`Numeric`] is the elementary and special
//! function contract of every value type: `f32`, `f64`, `Complex<f32>`,
//! `Complex<f64>`, [`Real`], [`Complex`], and [`Number`]. Values other than the
//! primitive floats also expose each function as a direct method.
//!
//! Native numbers and function kernels use inline storage and bounded stack
//! workspaces. The Rust numeric library is allocation-free and its `no_std`
//! build requires no allocator.

#![cfg_attr(not(feature = "std"), no_std)]

mod functions;
mod traits;
mod types;

pub use traits::{NonZeroU64Ext, Numeric};
pub use types::{Complex, FloatType, IntType, Number, RationalType, Real, c, i, n, r};
