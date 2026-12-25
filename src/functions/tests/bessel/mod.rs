//! Tests of the real Bessel function kernels.

use super::{super::logic::BesselFunction, support};

#[expect(
    clippy::module_inception,
    reason = "The kernel keeps its function name beside its proof and certificate"
)]
mod bessel;
