//! Native binary formats: error-free sums and binary scaling.
//!
//! The proofs are in `binary.md`.

use core::ops::{Add, Mul, Neg, Sub};

use super::Fused;

/// $1.5 \cdot 2^{52}$: adding it to a value below $2^{51}$ in magnitude
/// rounds that value to an integer, held in the low bits of the sum's word.
pub const SHIFT: f64 = f64::from_bits(0x4338_0000_0000_0000);

/// Base selectors shared between circular argument reduction and exponentials.
pub const NATURAL_BASE: u8 = 0;
pub const BINARY_BASE: u8 = 1;

/// A native binary floating-point format.
pub trait Binary:
    Fused
    + Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Neg<Output = Self>
{
    /// Positive zero.
    const ZERO: Self;

    /// Veltkamp's splitting constant $2^{\lceil p/2 \rceil} + 1$.
    const SPLITTER: Self;

    /// Knuth's `TwoSum`: `(s, e)` with $s = \operatorname{RN}(x + y)$ and
    /// $s + e = x + y$ exactly, for finite operands whose sum does not overflow.
    #[inline]
    fn two_sum(self, other: Self) -> (Self, Self) {
        let sum = self + other;
        let other_part = sum - self;
        (sum, (self - (sum - other_part)) + (other - other_part))
    }

    /// Dekker's `Fast2Sum`: `(s, e)` with $s = \operatorname{RN}(x + y)$ and
    /// $s + e = x + y$ exactly when $|y| \le |x|$ or $x = 0$, for finite
    /// operands whose sum does not overflow.
    #[inline]
    fn fast_two_sum(self, low: Self) -> (Self, Self) {
        let sum = self + low;
        (sum, (self - sum) + low)
    }

    /// $(x + x_{l}) + (y + y_{l})$ as an unevaluated sum: `TwoSum` on the high
    /// words and rounded addition of the low words.
    #[inline]
    fn double_sum(
        (first, first_low): (Self, Self),
        (second, second_low): (Self, Self),
    ) -> (Self, Self) {
        let (sum, error) = first.two_sum(second);
        (sum, error + (first_low + second_low))
    }

    /// $(x + x_{l}) - (y + y_{l})$ as an unevaluated sum: `TwoSum` on the high
    /// words and rounded subtraction of the low words.
    #[inline]
    fn double_difference(
        (first, first_low): (Self, Self),
        (second, second_low): (Self, Self),
    ) -> (Self, Self) {
        let (sum, error) = first.two_sum(-second);
        (sum, error + (first_low - second_low))
    }

    /// The exponent $e$ with $2^e \le |x| < 2^{e+1}$ of a finite nonzero value,
    /// subnormals included. Zero maps to an exponent below the least subnormal
    /// binade, so differences and maxima against finite exponents stay finite
    /// and very negative instead of wrapping.
    fn exponent(self) -> i64;

    /// $x 2^n$, rounded once to nearest even.
    fn scale(self, exponent: i64) -> Self;
}

/// Bind `Binary` to one format.
///
/// The arguments are the float, its bit word, the number of fraction bits, the
/// exponent bias, the words of the splitting constant, $2^{e_{\max}}$, and
/// $2^{e_{\min} + p}$, and that last exponent.
macro_rules! impl_binary {
    ($float:ty, $bits:ty, $fraction:literal, $bias:literal, $splitter:literal, $largest:literal, $lift:literal, $lift_exponent:literal) => {
        impl Binary for $float {
            const ZERO: Self = 0.0;
            const SPLITTER: Self = <$float>::from_bits($splitter);

            #[inline]
            fn exponent(self) -> i64 {
                let magnitude = self.to_bits() & (<$bits>::MAX >> 1);
                if magnitude == 0 {
                    // Two below the least subnormal binade: binary64 $-1076$,
                    // binary32 $-151$. The
                    // subnormal branch below would wrap the word-width
                    // subtraction for a zero magnitude.
                    return -($bias + $fraction + 1);
                }
                let field = i64::from((magnitude >> $fraction).cast_signed());
                if field == 0 {
                    i64::from(<$bits>::BITS - 1 - magnitude.leading_zeros())
                        - ($bias + $fraction - 1)
                } else {
                    field - $bias
                }
            }

            #[inline]
            fn scale(self, exponent: i64) -> Self {
                let mut value = self;
                let mut remaining = exponent;
                if remaining > $bias {
                    value *= <$float>::from_bits($largest);
                    remaining -= $bias;
                    if remaining > $bias {
                        value *= <$float>::from_bits($largest);
                        remaining = (remaining - $bias).min($bias);
                    }
                } else if remaining < 1 - $bias {
                    value *= <$float>::from_bits($lift);
                    remaining -= $lift_exponent;
                    if remaining < 1 - $bias {
                        value *= <$float>::from_bits($lift);
                        remaining = (remaining - $lift_exponent).max(1 - $bias);
                    }
                }
                // The branches leave the exponent in [1 - bias, bias], so the
                // biased exponent fits the word and the conversion succeeds.
                <$bits>::try_from($bias + remaining).map_or(<$float>::NAN, |biased| {
                    value * <$float>::from_bits(biased << $fraction)
                })
            }
        }
    };
}

// 2^12 + 1, 2^127, 2^-102.
impl_binary!(
    f32,
    u32,
    23,
    127,
    0x4580_0800,
    0x7f00_0000,
    0x0c80_0000,
    -102
);
// 2^27 + 1, 2^1023, 2^-969.
impl_binary!(
    f64,
    u64,
    52,
    1023,
    0x41a0_0000_0200_0000,
    0x7fe0_0000_0000_0000,
    0x0360_0000_0000_0000,
    -969
);
