//! Tests of the Riemann zeta function and its derivatives.

use super::{
    super::{ComplexZetaFunction, ZetaFunction},
    support,
};

mod complex_zeta;
#[expect(
    clippy::module_inception,
    reason = "The real test file mirrors logic/zeta/zeta.rs"
)]
mod zeta;
