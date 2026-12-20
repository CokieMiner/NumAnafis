//! Certified constants of the real Hermite kernel.

use super::Tables;

#[expect(
    clippy::module_inception,
    reason = "The table file mirrors hermite/hermite.rs"
)]
mod hermite;
