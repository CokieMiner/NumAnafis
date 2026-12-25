//! Reduction of an angle modulo $2\pi$ to the grid of multiples of $\pi/64$.
//!
//! An angle is written $x = k\pi/64 + y$, with $k$ an integer nearest to
//! $64x/\pi$ (kept modulo 128) and $y$ a double word,
//! $|y| \le (1 + 2^{-28})\pi/128$. Binary64 operands below $2^{18}$ subtract
//! $k\pi/64$ in three parts (Cody–Waite): the first has 30 bits, so its
//! product with $k$ and the difference are exact; the second product is
//! formed exactly, the third rounded. Binary32 operands subtract parts of 30,
//! 30, and 53 bits in binary64. Larger finite operands take $k$ and the
//! fraction of $64x/\pi$ from a 192-bit window of the bits of $1/\pi$
//! (Payne–Hanek). A half-turn angle $\pi x$ is reduced exactly. The angles
//! $x\ln 2$ and $x\ln 10$ of the exponentials $2^{ix}$ and $10^{ix}$ take the
//! fraction of $64x\ln b/\pi$ from three exact parts of the product
//! (below $2^{18}$) or from the bits of $\ln b/\pi$ (Payne–Hanek). The proofs
//! are in `reduction.md`, and `reduction.py` certifies the constants and the
//! distance of binary64 and binary32 values, and of their products with
//! $\ln 2$ and $\ln 10$, from the multiples of $\pi/2$.

use super::{BINARY_BASE, Binary, Kernel, Multiplier, NATURAL_BASE, Rounding, SHIFT, Tables};

/// An angle $x = k\pi/64 + y$ modulo $2\pi$.
#[derive(Clone, Copy, Debug)]
pub struct Angle {
    /// $k \bmod 128$.
    pub index: usize,
    /// High word of $y$.
    pub high: f64,
    /// Low word of $y$.
    pub low: f64,
}

impl Angle {
    /// $x\ln b$ for $2^{-500} \le |x| < \infty$ ($b = e, 2, 10$ by `BASE`):
    /// `radians` or `scaled` below $2^{18}$, and Payne–Hanek `large` from
    /// $2^{18}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn reduce<M: Multiplier, const BASE: u8>(x: f64) -> Self {
        if x.to_bits() & 0x7fff_ffff_ffff_ffff >= 0x4110_0000_0000_0000 {
            Self::large::<BASE>(x)
        } else if BASE == NATURAL_BASE {
            Self::radians::<M>(x)
        } else {
            Self::scaled::<M, BASE>(x)
        }
    }

    /// Binary32 $x\ln b$ widened to binary64, for $0 < |x| < \infty$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn reduce_binary32<M: Multiplier, const BASE: u8>(x: f64) -> Self {
        if x.to_bits() & 0x7fff_ffff_ffff_ffff >= 0x4110_0000_0000_0000 {
            Self::large::<BASE>(x)
        } else if BASE == NATURAL_BASE {
            Self::radians_binary32::<M>(x)
        } else {
            Self::scaled_binary32::<M, BASE>(x)
        }
    }

    /// The angle $x + x_{l}$ in radians, $|x| < 2^{18}$ and
    /// $|x_{l}| \le 2^{-36}$: `radians` of $x$, with $x_{l}$ joining the low
    /// word and the two words renormalized by `TwoSum`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn radians_sum<M: Multiplier>(x: f64, low: f64) -> Self {
        let angle = Self::radians::<M>(x);
        let (high, error) = angle.high.two_sum(angle.low + low);
        Self {
            index: angle.index,
            high,
            low: error,
        }
    }

    /// A binary64 angle in radians with $|x| < 2^{18}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn radians<M: Multiplier>(x: f64) -> Self {
        let shifted = M::mul_add(x, Tables::REDUCTION_GRID, SHIFT);
        let nearest = shifted - SHIFT;
        let index = usize::try_from(shifted.to_bits() & 127).unwrap_or(0);
        if M::FUSED {
            let [first, second, third] = Tables::REDUCTION_STEP;
            let remainder = M::mul_add(-nearest, first, x);
            let (product, product_error) = M::two_product(nearest, second);
            let (high, high_error) = remainder.two_sum(-product);
            Self {
                index,
                high,
                low: M::mul_add(-nearest, third, high_error - product_error),
            }
        } else {
            // 30-30-30-53 split: |k| < 2^23 makes k*P1, k*Q2, and k*Q3 exact,
            // and |Q2| > 2^31 |Q3| makes Fast2Sum(k*Q2, k*Q3) exact without Dekker splitting.
            let [first, second, third, fourth] = Tables::REDUCTION_STEP_PORTABLE;
            let remainder = M::mul_add(-nearest, first, x);
            let (product, product_error) = (nearest * second).fast_two_sum(nearest * third);
            let (high, high_error) = remainder.two_sum(-product);
            Self {
                index,
                high,
                low: M::mul_add(-nearest, fourth, high_error - product_error),
            }
        }
    }

    /// A binary32 angle in radians with $|x| < 2^{18}$, widened; $y$ is one
    /// binary64 word.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn radians_binary32<M: Multiplier>(x: f64) -> Self {
        let shifted = M::mul_add(x, Tables::REDUCTION_GRID, SHIFT);
        let nearest = shifted - SHIFT;
        let [first, second, third] = Tables::REDUCTION_STEP32;
        let remainder = M::mul_add(-nearest, first, x);
        Self {
            index: usize::try_from(shifted.to_bits() & 127).unwrap_or(0),
            high: M::mul_add(-nearest, third, M::mul_add(-nearest, second, remainder)),
            low: 0.0,
        }
    }

    /// The angle $\pi x$ for $x = 0$ or $2^{-960} \le |x| < 2^{45}$: $64x$
    /// and its distance $f$ to the nearest integer are exact, and
    /// $y = f\pi/64$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn half_turns<M: Multiplier>(x: f64) -> Self {
        let scaled = x * 64.0;
        let shifted = scaled + SHIFT;
        let fraction = scaled - (shifted - SHIFT);
        let (high, low) = M::scale_double(fraction, Tables::REDUCTION_SPACING.into());
        Self {
            index: usize::try_from(shifted.to_bits() & 127).unwrap_or(0),
            high,
            low,
        }
    }

    /// The angle $\pi x$ of a binary32 $|x| < 2^{24}$ widened to binary64:
    /// $64x$ and its distance $f$ to the nearest integer are exact, and
    /// $y = \operatorname{RN}(f H)$ in one binary64 word.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn half_turns_binary32(x: f64) -> Self {
        let scaled = x * 64.0;
        let shifted = scaled + SHIFT;
        let fraction = scaled - (shifted - SHIFT);
        Self {
            index: usize::try_from(shifted.to_bits() & 127).unwrap_or(0),
            high: fraction * Tables::REDUCTION_SPACING[0],
            low: 0.0,
        }
    }

    /// The angle $x\ln b$ of a binary64 $x$ with $2^{-500} \le |x| < 2^{18}$
    /// for $b = 2$ (`BASE` = `BINARY_BASE`) or 10: with $G = 64\ln b/\pi$ in
    /// three parts, the products $x G_{1}$ and $x G_{2}$ are exact, $k$ is nearest
    /// to $x G_{1}$, and $f = xG - k$ is summed as a double word, then
    /// $y = f\pi/64$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn scaled<M: Multiplier, const BASE: u8>(x: f64) -> Self {
        let [[binary, binary_second, binary_third], decimal] = Tables::REDUCTION_GRIDS;
        let [first, second, third] = if BASE == BINARY_BASE {
            [binary, binary_second, binary_third]
        } else {
            decimal
        };
        let (product, error) = M::two_product(x, first);
        let shifted = product + SHIFT;
        let (next, next_error) = M::two_product(x, second);
        let (middle, middle_error) = error.two_sum(next);
        let (high, high_error) = (product - (shifted - SHIFT)).two_sum(middle);
        let low = high_error + (middle_error + M::mul_add(x, third, next_error));
        let [spacing, spacing_low] = Tables::REDUCTION_SPACING;
        let (head, head_error) = M::two_product(high, spacing);
        let rest = M::mul_add(low, spacing, M::mul_add(high, spacing_low, head_error));
        // Fast2Sum: |rest| < 4u |head|.
        let (sum, sum_low) = head.fast_two_sum(rest);
        Self {
            index: usize::try_from(shifted.to_bits() & 127).unwrap_or(0),
            high: sum,
            low: sum_low,
        }
    }

    /// The angle $x\ln b$ of a binary32 $x$ with $0 < |x| < 2^{18}$, widened
    /// to binary64, for $b = 2$ (`BASE` = `BINARY_BASE`) or 10: one exact
    /// product $x G_{1} = p + e$, $k$ nearest $p$, $f = (p - k) + (x G_{2} + e)$,
    /// and $y = \operatorname{RN}(f H)$ in one binary64 word.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn scaled_binary32<M: Multiplier, const BASE: u8>(x: f64) -> Self {
        let [[binary, binary_second, _], [decimal, decimal_second, _]] = Tables::REDUCTION_GRIDS;
        let (first, second) = if BASE == BINARY_BASE {
            (binary, binary_second)
        } else {
            (decimal, decimal_second)
        };
        let (product, error) = M::two_product(x, first);
        let shifted = product + SHIFT;
        let fraction = (product - (shifted - SHIFT)) + M::mul_add(x, second, error);
        Self {
            index: usize::try_from(shifted.to_bits() & 127).unwrap_or(0),
            high: fraction * Tables::REDUCTION_SPACING[0],
            low: 0.0,
        }
    }

    /// A finite binary64 angle $x\ln b$ with $|x| \ge 2^{18}$ (Payne–Hanek),
    /// for $b = e$, 2, or 10 by the base index `BASE` of `exp.rs` ($x$ in
    /// radians for $b = e$), dispatched out of line with hardware FMA when
    /// available. With $|x| = M 2^{E - 52}$, the bits of $\ln b/\pi$ from
    /// position $E - 52$ on give $64|x|\ln b/\pi$ modulo 128 to within
    /// $2^{-127}$; the angle of $-x$ is $-k$, $-y$.
    #[inline]
    pub fn large<const BASE: u8>(x: f64) -> Self {
        LargeAngle::<BASE>::evaluate_cold(x, (), ())
    }

    /// The angle $x = k\pi/64 + y$ from the three top words of a 192-bit
    /// window product $P$ with $64|x|/\pi \equiv P2^{-185} \pmod{128}$, for $x$
    /// of sign bit `negative`: bits 185 to 191 of $P$ are $k$, bits 57 to 184
    /// the 128-bit fraction $F \ne 0$, rounded to nearest by its sign (read in
    /// two's complement), and $y = \hat f\pi/64$ as a double word; the angle of
    /// $-x$ is $-k$, $-y$.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        clippy::inline_always,
        reason = "Words are cut from wider products, 53-bit integers convert exactly, and callers run inside an FMA dispatcher"
    )]
    #[inline(always)]
    pub fn fraction<M: Multiplier>([low, middle, high]: [u64; 3], negative: u64) -> Self {
        let integer = high >> 57;
        let fraction =
            (((u128::from(high) << 64) | u128::from(middle)) << 7) | u128::from(low >> 57);
        let signed = fraction as i128;
        let magnitude = signed.unsigned_abs();
        let zeros = magnitude.leading_zeros();
        let normal = magnitude << zeros;
        // y has the sign of the fraction times that of x.
        let sign = negative ^ u64::from(signed < 0);
        let scale = f64::from_bits((sign << 63) | ((1023 - 53 - u64::from(zeros)) << 52));
        let leading = ((normal >> 75) as u64 as f64) * scale;
        let trailing = ((((normal >> 22) as u64) & 0x001f_ffff_ffff_ffff) as f64)
            * (scale * f64::from_bits(0x3ca0_0000_0000_0000));
        let [spacing, spacing_low] = Tables::REDUCTION_SPACING;
        let (product, error) = M::two_product(leading, spacing);
        let rest = error + M::mul_add(trailing, spacing, leading * spacing_low);
        // Fast2Sum: |rest| < 3.6u |product|.
        let (head, head_low) = product.fast_two_sum(rest);
        Self {
            // k for |x|, negated modulo 128 for negative x.
            index: usize::try_from(
                (integer + (fraction >> 127) as u64).wrapping_mul(1 | negative.wrapping_neg())
                    & 127,
            )
            .unwrap_or(0),
            high: head,
            low: head_low,
        }
    }

    /// $\sin(\pi b)$ and $\cos(\pi b)$ for any finite nonnegative $b$, with
    /// the exponent of the sine: from $2^{53}$ every $b$ is an even integer,
    /// from $2^{45}$ the reduction takes $b$ modulo 2 (exact), and below
    /// $2^{-500}$ the sine is $2^{500}\pi b$ as a double word with exponent
    /// $-500$ and the cosine is 1, both within $2^{-997}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
    )]
    #[inline(always)]
    pub fn cold_turns<M: Multiplier>(b: f64) -> ([(f64, f64); 2], i64) {
        if b >= f64::from_bits(0x4340_0000_0000_0000) {
            ([(0.0, 0.0), (1.0, 0.0)], 0)
        } else if b >= f64::from_bits(0x42c0_0000_0000_0000) {
            let remainder = M::mul_add(-2.0, Rounding::trunc(b * 0.5), b);
            (Self::half_turns::<M>(remainder).sine_cosine::<M>(), 0)
        } else if b == 0.0 || b >= f64::from_bits(0x20b0_0000_0000_0000) {
            (Self::half_turns::<M>(b).sine_cosine::<M>(), 0)
        } else {
            let scaled = b * f64::from_bits(0x5f30_0000_0000_0000);
            (
                [M::scale_double(scaled, Tables::PI.into()), (1.0, 0.0)],
                -500,
            )
        }
    }
}

/// Out-of-line Payne–Hanek reduction kernel for `Angle::large`.
#[derive(Clone, Copy, Debug)]
struct LargeAngle<const BASE: u8>;

impl<const BASE: u8> Kernel for LargeAngle<BASE> {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = Angle;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Words are cut from wider products; dispatched inside the cold FMA entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> Angle {
        let bits = x.to_bits();
        let significand = u128::from((bits & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000);
        // Bit E - 52 of ln b/pi sits at position E + 11 of its row, E >= 18.
        // At most 1034, so every word read below is inside the 20-word row.
        let position = usize::try_from(((bits >> 52) & 0x7ff).saturating_sub(1012)).unwrap_or(0);
        let (word, shift) = (position >> 6, position & 63);
        let [w0, w1, w2, w3] = Tables::REDUCTION_TURNS
            .get(usize::from(BASE))
            .and_then(|row| row.get(word..word + 4))
            .and_then(|slice| <[u64; 4]>::try_from(slice).ok())
            .unwrap_or([0; 4]);
        let (d0, d1, d2, d3) = (
            u128::from(w0),
            u128::from(w1),
            u128::from(w2),
            u128::from(w3),
        );
        let win0 = (((d0 << 64) | d1) << shift) >> 64;
        let win1 = (((d1 << 64) | d2) << shift) >> 64;
        let win2 = (((d2 << 64) | d3) << shift) >> 64;
        // The 245-bit product P = M W of the 53-bit significand and the 192-bit
        // window: 64x ln b/pi = P 2^-185 modulo 128, plus a tail below 2^-132.
        let low = significand * win2;
        let middle = significand * win1 + (low >> 64);
        let high = significand * win0 + (middle >> 64);
        Angle::fraction::<M>([low as u64, middle as u64, high as u64], bits >> 63)
    }
}
