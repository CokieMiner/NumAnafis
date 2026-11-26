//! Certified constants of the Riemann zeta kernels.

use super::Tables;

mod complex_zeta;
#[expect(
    clippy::module_inception,
    reason = "The table file mirrors zeta/zeta.rs"
)]
mod zeta;
