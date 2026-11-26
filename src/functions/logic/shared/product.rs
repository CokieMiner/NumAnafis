//! Complex products $(a+bi)(c+di) = (ac - bd) + (ad + bc)i$ with
//! componentwise error bounds.
//!
//! Binary64 evaluates each component with `Multiplier::sum_of_products` when
//! every component is zero or has magnitude in $[2^{-400}, 2^{400}]$; other
//! finite operands scale each component's products by powers of two, and
//! infinite or NaN operands follow C11 Annex G. Binary32 forms the exact
//! products in binary64. The proofs are in `product.md`.

use crate::types::Complex;

use super::{Binary, Fused, Kernel, Multiplier};

/// Componentwise-accurate complex product.
pub trait ComplexProduct {
    /// `self * other`.
    fn product(self, other: Self) -> Self;
}

impl ComplexProduct for Complex<f64> {
    #[inline]
    fn product(self, other: Self) -> Self {
        Binary64Product::evaluate(self, other, ())
    }
}

/// The products of binary32 components are exact in binary64, so each
/// component is one binary64 rounding followed by narrowing.
impl ComplexProduct for Complex<f32> {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 component to nearest binary32"
    )]
    #[cfg_attr(
        feature = "std",
        expect(
            clippy::suboptimal_flops,
            reason = "Both products are exact; the sum is the only rounding"
        )
    )]
    #[inline]
    fn product(self, other: Self) -> Self {
        let (a, b) = (f64::from(self.re), f64::from(self.im));
        let (c, d) = (f64::from(other.re), f64::from(other.im));
        let textbook = (a * c - b * d, a * d + b * c);
        let (re, im) = if textbook.0.is_nan() && textbook.1.is_nan() {
            infinite_product(a, b, c, d)
        } else {
            textbook
        };
        Self {
            re: re as f32,
            im: im as f32,
        }
    }
}

/// Binary64 product, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Product;

impl Kernel for Binary64Product {
    type First = Complex<f64>;
    type Second = Complex<f64>;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(left: Complex<f64>, right: Complex<f64>, (): ()) -> Complex<f64> {
        let Complex { re: a, im: b } = left;
        let Complex { re: c, im: d } = right;
        // Zero, or a magnitude in [2^-400, 2^400]; NaN fails the upper bound.
        let ab = a.to_bits() & 0x7fff_ffff_ffff_ffff;
        let bb = b.to_bits() & 0x7fff_ffff_ffff_ffff;
        let cb = c.to_bits() & 0x7fff_ffff_ffff_ffff;
        let db = d.to_bits() & 0x7fff_ffff_ffff_ffff;
        let largest = ab.max(bb).max(cb.max(db));
        let smallest = ab
            .wrapping_sub(1)
            .min(bb.wrapping_sub(1))
            .min(cb.wrapping_sub(1).min(db.wrapping_sub(1)));
        if largest <= 0x58f0_0000_0000_0000 && smallest >= 0x26ef_ffff_ffff_ffff {
            Complex {
                re: M::sum_of_products(a, c, -b, d),
                im: M::sum_of_products(a, d, b, c),
            }
        } else {
            extreme_product(a, b, c, d)
        }
    }
}

/// Operands outside the moderate range: scaled products for finite operands,
/// Annex G otherwise.
#[cold]
#[inline(never)]
fn extreme_product(a: f64, b: f64, c: f64, d: f64) -> Complex<f64> {
    if a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite() {
        Complex {
            re: scaled_sum_of_products(a, c, -b, d),
            im: scaled_sum_of_products(a, d, b, c),
        }
    } else {
        let (re, im) = infinite_product(a, b, c, d);
        Complex { re, im }
    }
}

/// $ab + cd$ for finite operands of any magnitude: Kahan's algorithm on the
/// products scaled so the larger lies in $[1, 4)$, then scaled back once.
fn scaled_sum_of_products(a: f64, b: f64, c: f64, d: f64) -> f64 {
    if a == 0.0 || b == 0.0 {
        return Fused::mul_add(c, d, a * b);
    }
    if c == 0.0 || d == 0.0 {
        return Fused::mul_add(a, b, c * d);
    }
    let (a_exponent, b_exponent) = (a.exponent(), b.exponent());
    let (c_exponent, d_exponent) = (c.exponent(), d.exponent());
    let first = a_exponent + b_exponent;
    let second = c_exponent + d_exponent;
    let top = first.max(second);
    // Factors in [1, 2), except that b and d carry each product's distance below the top.
    let (a_scaled, b_scaled) = (a.scale(-a_exponent), b.scale(first - top - b_exponent));
    let (c_scaled, d_scaled) = (c.scale(-c_exponent), d.scale(second - top - d_exponent));
    let sum = if first.min(second) - top < -900 {
        // The smaller product is below 2^-898 of the larger, whose exact value
        // is a multiple of 2^-104: only the smaller one's sign decides the rounding.
        let (larger, smaller) = if first > second {
            ((a_scaled, b_scaled), c.to_bits() ^ d.to_bits())
        } else {
            ((c_scaled, d_scaled), a.to_bits() ^ b.to_bits())
        };
        Fused::mul_add(
            larger.0,
            larger.1,
            f64::from_bits(1 | (smaller & (1 << 63))),
        )
    } else {
        let rounded = c_scaled * d_scaled;
        let residual = Fused::mul_add(c_scaled, d_scaled, -rounded);
        Fused::mul_add(a_scaled, b_scaled, rounded) + residual
    };
    sum.scale(top)
}

/// The textbook product with C11 Annex G (G.5.1) recovery: an infinite
/// operand times a nonzero operand is infinite even where the textbook
/// formula gives NaN in both components.
#[cfg_attr(
    feature = "std",
    expect(
        clippy::suboptimal_flops,
        reason = "Annex G specifies the separately rounded textbook formula"
    )
)]
#[cold]
#[inline(never)]
fn infinite_product(a: f64, b: f64, c: f64, d: f64) -> (f64, f64) {
    let textbook = (a * c - b * d, a * d + b * c);
    let left_infinite = a.is_infinite() || b.is_infinite();
    let right_infinite = c.is_infinite() || d.is_infinite();
    if !(textbook.0.is_nan() && textbook.1.is_nan()) || !(left_infinite || right_infinite) {
        return textbook;
    }
    // An infinite operand becomes its unit direction; a NaN component of the
    // other operand becomes a signed zero.
    let unit = |value: f64| f64::copysign(if value.is_infinite() { 1.0 } else { 0.0 }, value);
    let zero_nan = |value: f64| {
        if value.is_nan() {
            f64::copysign(0.0, value)
        } else {
            value
        }
    };
    let (left_re, left_im) = if left_infinite {
        (unit(a), unit(b))
    } else {
        (zero_nan(a), zero_nan(b))
    };
    let (right_re, right_im) = if right_infinite {
        (unit(c), unit(d))
    } else {
        (zero_nan(c), zero_nan(d))
    };
    (
        f64::INFINITY * (left_re * right_re - left_im * right_im),
        f64::INFINITY * (left_re * right_im + left_im * right_re),
    )
}
