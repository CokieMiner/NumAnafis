//! Tests of the Riemann zeta function and its derivatives.

use super::{
    super::{ComplexZetaDerivFunction, ComplexZetaFunction, ZetaDerivFunction, ZetaFunction},
    support,
};

mod complex_zeta;
mod complex_zeta_deriv;
#[expect(
    clippy::module_inception,
    reason = "The real test file mirrors logic/zeta/zeta.rs"
)]
mod zeta;
mod zeta_deriv;
