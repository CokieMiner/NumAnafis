//! Hermite kernel tests.

use super::{super::logic::HermiteFunction, support};

#[expect(
    clippy::module_inception,
    reason = "The kernel keeps its function name beside its proof and certificate"
)]
mod hermite;
