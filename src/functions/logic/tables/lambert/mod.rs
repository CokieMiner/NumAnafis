//! Certified constants of the Lambert $W$ kernels.

use super::Tables;

#[expect(
    clippy::module_inception,
    reason = "The table file mirrors lambert/lambert.rs"
)]
mod lambert;
