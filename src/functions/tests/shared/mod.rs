//! Shared primitive kernel tests.

use super::{
    super::logic::{
        Binary, ComplexFused, ComplexProduct, ComplexQuotient, Fused, Kernel, Multiplier, Quad,
        Root, Rounding, Wide,
    },
    support,
};

mod complex_fused;
mod complex_product;
mod complex_quotient;
mod kernels;
