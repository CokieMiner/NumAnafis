//! Fused multiply-add $\operatorname{RN}(xy + z)$, rounded once.
//!
//! With `std` and a compile-time fused instruction, the compiler emits it
//! directly; for binary64 with `std` on x86, `Fused::mul_add` also lowers to
//! the hardware instruction inside `#[target_feature(enable = "fma")]`
//! dispatchers and calls the platform `fma` elsewhere. For binary32 without a
//! compile-time fused instruction (and without `std`), the kernel narrows an
//! odd-rounded binary64 sum inline. Without `std`, binary64 uses Dekker's exact
//! product with Boldo–Melquiond round-to-odd in the normal window and sums
//! integer significands (`Scaled`) elsewhere. The proofs are in `fused.md`.

#[cfg(not(feature = "std"))]
use super::{Binary, Dekker, Multiplier, Scaled};

/// Correctly rounded fused multiply-add.
pub trait Fused: Sized {
    /// `self * multiplier + addend`, rounded once to nearest, ties to even.
    fn mul_add(self, multiplier: Self, addend: Self) -> Self;
}

#[cfg(all(feature = "std", any(target_feature = "fma", target_arch = "aarch64")))]
impl Fused for f32 {
    #[expect(
        clippy::inline_always,
        reason = "Hardware fused multiply-add lowers to a single instruction"
    )]
    #[inline(always)]
    fn mul_add(self, multiplier: Self, addend: Self) -> Self {
        Self::mul_add(self, multiplier, addend)
    }
}

#[cfg(feature = "std")]
impl Fused for f64 {
    #[expect(
        clippy::inline_always,
        reason = "Inlining into the FMA-enabled dispatcher turns `mul_add` into the instruction"
    )]
    #[inline(always)]
    fn mul_add(self, multiplier: Self, addend: Self) -> Self {
        Self::mul_add(self, multiplier, addend)
    }
}

/// The binary64 product of two binary32 values is exact; the sum is rounded
/// to odd, which binary32 rounding then makes correct.
#[cfg(not(all(feature = "std", any(target_feature = "fma", target_arch = "aarch64"))))]
impl Fused for f32 {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds the odd-rounded binary64 sum to nearest binary32"
    )]
    #[inline]
    fn mul_add(self, multiplier: Self, addend: Self) -> Self {
        let product = f64::from(self) * f64::from(multiplier);
        let summand = f64::from(addend);
        let sum = product + summand;
        // Knuth's TwoSum: `sum + error` is exactly `product + summand`.
        let summand_part = sum - product;
        let error = (product - (sum - summand_part)) + (summand - summand_part);
        let bits = sum.to_bits();
        let odd = if sum.is_finite() && error != 0.0 && bits & 1 == 0 {
            // The exact sum lies strictly between `sum` and its neighbour in
            // the direction of `error`; that neighbour has an odd significand.
            if (bits ^ error.to_bits()) >> 63 == 0 {
                f64::from_bits(bits + 1)
            } else {
                f64::from_bits(bits - 1)
            }
        } else {
            sum
        };
        odd as Self
    }
}

/// Normal-range fast path via Dekker's `two_product` and Boldo–Melquiond
/// round-to-odd; cold fallback via `Scaled` for extremes and special values.
#[cfg(not(feature = "std"))]
impl Fused for f64 {
    #[inline]
    fn mul_add(self, multiplier: Self, addend: Self) -> Self {
        let mask = 0x7fff_ffff_ffff_ffff_u64;
        // |x|, |y| in [2^-450, 2^450) and |z| in [2^-900, 2^900):
        // Dekker's splitting and every intermediate TwoSum stay finite and normal.
        if (self.to_bits() & mask).wrapping_sub(0x23d0_0000_0000_0000) < 0x3840_0000_0000_0000
            && (multiplier.to_bits() & mask).wrapping_sub(0x23d0_0000_0000_0000)
                < 0x3840_0000_0000_0000
            && (addend.to_bits() & mask).wrapping_sub(0x07b0_0000_0000_0000) < 0x7080_0000_0000_0000
        {
            let (product, product_error) = Dekker::two_product(self, multiplier);
            let (sum, sum_error) = product.two_sum(addend);
            let (tail, tail_error) = sum_error.two_sum(product_error);
            let bits = tail.to_bits();
            let odd = if tail_error != 0.0 && bits & 1 == 0 {
                if (bits ^ tail_error.to_bits()) >> 63 == 0 {
                    Self::from_bits(bits + 1)
                } else {
                    Self::from_bits(bits - 1)
                }
            } else {
                tail
            };
            return sum + odd;
        }
        mul_add_extreme(self, multiplier, addend)
    }
}

/// Special values, zeros, and extreme exponents of portable binary64 `mul_add`.
#[cfg(not(feature = "std"))]
#[cold]
#[inline(never)]
fn mul_add_extreme(x: f64, y: f64, z: f64) -> f64 {
    if !(x.is_finite() && y.is_finite()) || z.is_nan() {
        return x * y + z;
    }
    if z.is_infinite() {
        return z;
    }
    if x == 0.0 || y == 0.0 {
        return x * y + z;
    }
    if z == 0.0 {
        return x * y;
    }
    Scaled::product(x, y).add(Scaled::float(z)).round()
}
