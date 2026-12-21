//! Tests of the real associated Legendre kernel.

use super::{super::logic::LegendreFunction, support};

#[expect(
    clippy::module_inception,
    reason = "The kernel keeps its function name beside its proof and certificate"
)]
mod legendre;
