//! Certified constants of the real associated Legendre kernel.

use super::Tables;

#[expect(
    clippy::module_inception,
    reason = "The table file mirrors legendre/legendre.rs"
)]
mod legendre;
