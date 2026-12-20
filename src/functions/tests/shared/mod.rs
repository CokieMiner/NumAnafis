//! Shared primitive kernel tests.

use super::{
    super::logic::{
        Binary, ComplexFused, ComplexProduct, ComplexQuotient, Dekker, Fused, Multiplier, Quad,
        Root, Rounding,
    },
    support,
};

mod complex_fused;
mod complex_product;
mod complex_quotient;
mod kernels;
