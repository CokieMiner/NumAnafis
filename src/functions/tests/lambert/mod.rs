//! Lambert $W$ kernel tests.

use super::{
    super::logic::{Exponential, LambertFunction, Rounding},
    support,
};

#[expect(
    clippy::module_inception,
    reason = "The kernel keeps its function name beside its proof and certificate"
)]
mod lambert;
