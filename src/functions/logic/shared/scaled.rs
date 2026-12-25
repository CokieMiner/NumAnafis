//! Binary64 values and products held exactly as integers times powers of two,
//! summed with truncation only far below the rounding position, and rounded
//! once; quotients rounded once through them.
//!
//! The proof is in `scaled.md`.

use core::mem::swap;

use super::{Multiplier, Wide};

/// $\pm (M + \delta) 2^g$ with the integer `magnitude` $M$ on the grid
/// $2^g$ (`exponent`), where $\delta = 0$ when `sticky` is clear and
/// $0 < \delta < 1$ when it is set.
#[derive(Clone, Copy, Debug)]
pub struct Scaled {
    negative: bool,
    magnitude: u128,
    exponent: i64,
    sticky: bool,
}

impl Scaled {
    /// Construct a `Scaled` value directly from its sign, integer significand,
    /// grid exponent, and sticky flag (`Accumulator::pair`).
    #[inline]
    pub const fn from_parts(negative: bool, magnitude: u128, exponent: i64, sticky: bool) -> Self {
        Self {
            negative,
            magnitude,
            exponent,
            sticky,
        }
    }

    /// $2^{n}p/(q + q_{l})$ rounded once, also to a subnormal value or zero,
    /// for $p \ge 0$ and $q > 0$ with $|q_{l}| \le 3uq$: one division, the
    /// exact remainder, and the sum of the two words. The value before the
    /// rounding is within a relative $2^{-101}$ of the exact one when $p$ and
    /// $p/q$ are at least $2^{-969}$ (`scaled.md`).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the caller's FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn quotient<M: Multiplier>(
        numerator: f64,
        (denominator, denominator_low): (f64, f64),
        shift: i64,
    ) -> f64 {
        let quotient = numerator / denominator;
        let remainder = M::exact_mul_add(-quotient, denominator, numerator);
        let quotient_low = M::mul_add(-quotient, denominator_low, remainder) / denominator;
        Self::float(quotient)
            .add(Self::float(quotient_low))
            .scale(shift)
            .round()
    }

    /// The exact value of a finite float.
    #[inline]
    pub fn float(value: f64) -> Self {
        let (significand, exponent) = Self::decode(value);
        Self {
            negative: value.is_sign_negative(),
            magnitude: u128::from(significand),
            exponent,
            sticky: false,
        }
    }

    /// The exact product of two finite floats.
    #[inline]
    pub fn product(left: f64, right: f64) -> Self {
        let (left_significand, left_exponent) = Self::decode(left);
        let (right_significand, right_exponent) = Self::decode(right);
        Self {
            negative: (left.to_bits() ^ right.to_bits()) >> 63 != 0,
            magnitude: u128::from(left_significand) * u128::from(right_significand),
            exponent: left_exponent + right_exponent,
            sticky: false,
        }
    }

    /// The sum of three exact terms (`float` or `product`), truncated only far
    /// below its rounding position. When the second-largest term does not fit
    /// on the grid of the largest, the two smaller terms are summed first.
    #[inline]
    pub fn sum(terms: [Self; 3]) -> Self {
        let [mut first, mut second, mut third] = terms;
        if first.top() < second.top() {
            swap(&mut first, &mut second);
        }
        if second.top() < third.top() {
            swap(&mut second, &mut third);
        }
        if first.top() < second.top() {
            swap(&mut first, &mut second);
        }
        if second.magnitude == 0 || second.exponent >= first.top() - 123 {
            first.add(second).add(third)
        } else {
            first.add(second.add(third))
        }
    }

    /// The sum on the grid that puts the leading bit of the operand with the
    /// higher leading bit at position 123 (or keeps its grid when it is
    /// longer). That operand must be exact; the other is truncated below the
    /// grid, which callers allow only when it is below $2^{-17}$ of the first.
    /// Both magnitudes are below $2^{125}$.
    #[inline]
    pub fn add(self, other: Self) -> Self {
        let (larger, smaller) = if self.top() >= other.top() {
            (self, other)
        } else {
            (other, self)
        };
        if smaller.magnitude == 0 {
            return larger;
        }
        let grid = larger.exponent.min(larger.top() - 123);
        let (large, _) = align(larger.magnitude, larger.exponent - grid);
        let (small, truncated) = align(smaller.magnitude, smaller.exponent - grid);
        let sticky = smaller.sticky || truncated;
        let (magnitude, negative) = if larger.negative == smaller.negative {
            (large + small, larger.negative)
        } else if large >= small {
            // An inexact smaller operand lies strictly between `small` and `small + 1`.
            (large - small - u128::from(sticky), larger.negative)
        } else {
            (small - large, smaller.negative)
        };
        Self {
            negative: negative && magnitude != 0,
            magnitude,
            exponent: grid,
            sticky,
        }
    }

    /// The value times $2^n$, exactly.
    #[inline]
    pub const fn scale(self, shift: i64) -> Self {
        Self {
            exponent: self.exponent + shift,
            ..self
        }
    }

    /// Rounded once to nearest, ties to even, with overflow to infinity and
    /// underflow to a signed zero. The magnitude is below $2^{126}$.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "The rounded significand is at most 2^53"
    )]
    #[inline]
    pub fn round(self) -> f64 {
        let sign = if self.negative { 1 << 63 } else { 0 };
        let top = self.top();
        if top < -1075 {
            return f64::from_bits(sign);
        }
        let quantum = (top - 52).max(-1074);
        let shift = quantum - self.exponent;
        let significand = if shift > 0 {
            let kept = self.magnitude >> shift;
            let remainder = self.magnitude & ((1 << shift) - 1);
            let half = 1 << (shift - 1);
            kept + u128::from(
                remainder > half || (remainder == half && (self.sticky || kept & 1 == 1)),
            )
        } else {
            self.magnitude << -shift
        };
        let bits = ((quantum + 1074).cast_unsigned() << 52) + significand as u64;
        f64::from_bits(bits.min(0x7ff0_0000_0000_0000) | sign)
    }

    /// Rounded to a normalized double word `(high, low)`: `high = round(self)`
    /// and `low = round(self - high)`.
    #[inline]
    pub fn pair(self) -> (f64, f64) {
        let high = self.round();
        let low = self.add(Self::float(-high)).round();
        (high, low)
    }

    /// Normalized into `Wide` over the entire exponent range without trial
    /// shifts.
    #[inline]
    pub fn to_wide(self) -> Wide {
        let top = self.top();
        if top == i64::MIN {
            let zero = f64::from_bits(if self.negative { 1 << 63 } else { 0 });
            return Wide::new((zero, 0.0), 0);
        }
        Wide::new(self.scale(-top).pair(), top)
    }

    /// `|value| = significand * 2^exponent` with `significand` in $[2^{52}, 2^{53})$
    /// for finite nonzero `value`, and `0` for zero.
    #[inline]
    pub fn decode(value: f64) -> (u64, i64) {
        let bits = value.to_bits();
        let field = ((bits << 1) >> 53).cast_signed();
        let fraction = bits & 0x000f_ffff_ffff_ffff;
        if field == 0 {
            let shift = fraction.leading_zeros() - 11;
            (fraction << shift, -1074 - i64::from(shift))
        } else {
            (fraction | 1 << 52, field - 1075)
        }
    }

    /// The exponent of the leading bit, or `i64::MIN` for zero.
    #[expect(
        clippy::manual_ilog2,
        reason = "The magnitude is nonzero; `ilog2` would add a zero-operand panic path"
    )]
    #[inline]
    fn top(&self) -> i64 {
        if self.magnitude == 0 {
            i64::MIN
        } else {
            self.exponent + i64::from(127 - self.magnitude.leading_zeros())
        }
    }
}

/// `value * 2^shift` on the integer grid, and whether a nonzero fraction was
/// discarded.
const fn align(value: u128, shift: i64) -> (u128, bool) {
    if shift >= 0 {
        (value << shift, false)
    } else if shift > -128 {
        (value >> -shift, value & ((1 << -shift) - 1) != 0)
    } else {
        (0, true)
    }
}
