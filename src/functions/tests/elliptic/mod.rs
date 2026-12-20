//! Elliptic kernel tests.

use super::{super::logic::EllipticIntegral, support};

#[expect(
    clippy::module_inception,
    reason = "The kernel keeps its function name beside its proof and certificate"
)]
mod elliptic;
