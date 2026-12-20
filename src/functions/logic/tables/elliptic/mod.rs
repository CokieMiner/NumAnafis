//! Certified constants of the complete elliptic integral kernels.

use super::Tables;

#[expect(
    clippy::module_inception,
    reason = "The table file mirrors elliptic/elliptic.rs"
)]
mod elliptic;
