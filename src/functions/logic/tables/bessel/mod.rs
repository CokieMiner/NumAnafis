//! Certified constants and polynomial tables of the real Bessel kernels.

use super::Tables;

#[expect(
    clippy::module_inception,
    reason = "The table family facade keeps the kernel table file of the same name"
)]
mod bessel;
