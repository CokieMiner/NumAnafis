//! Double words with a separate `i64` binary exponent: products, sums,
//! quotients, powers, and complex arithmetic over the full exponent range,
//! rounded once at the end.
//!
//! The proof is in `wide.md`.

use super::{Binary, Multiplier, Scaled};

/// $(h + l)2^{e}$ with $|h| \in [1, 2)$ or $h = l = 0$: a double word with a
/// separate exponent: products, sums, and quotients over the whole exponent
/// range, rounded once at the end.
#[derive(Clone, Copy, Debug)]
pub struct Wide {
    high: f64,
    low: f64,
    exponent: i64,
}

impl Wide {
    /// $2^{e}(h + l)$ of an unevaluated sum, renormalized by `TwoSum`.
    pub fn new((high, low): (f64, f64), exponent: i64) -> Self {
        let (sum, error) = high.two_sum(low);
        if sum == 0.0 {
            return Self {
                high: 0.0,
                low: 0.0,
                exponent: 0,
            };
        }
        let shift = sum.exponent();
        Self {
            high: sum.scale(-shift),
            low: error.scale(-shift),
            exponent: exponent + shift,
        }
    }

    /// Exact high and low `f64` split `(hi, lo)` of any `u64` (`hi + lo == value`).
    #[inline]
    pub fn split_u64(value: u64) -> (f64, f64) {
        let hi_u32 = u32::try_from(value >> 32).unwrap_or(0);
        let lo_u32 = u32::try_from(value & 0xffff_ffff).unwrap_or(0);
        (f64::from(hi_u32) * 4_294_967_296.0, f64::from(lo_u32))
    }

    /// The high word, which carries the sign; zero for a zero value.
    pub const fn high(self) -> f64 {
        self.high
    }

    /// The exponent $e$, with $2^{e} \le |v| < 2^{e + 1}$ for a nonzero value.
    pub const fn exponent(self) -> i64 {
        self.exponent
    }

    /// The magnitude.
    pub const fn size(self) -> Self {
        if self.high < 0.0 {
            self.negated()
        } else {
            self
        }
    }

    /// The value with the sign of the high word reversed.
    pub const fn negated(self) -> Self {
        Self {
            high: -self.high,
            low: -self.low,
            exponent: self.exponent,
        }
    }

    /// The value times $2^n$, keeping zero unchanged.
    #[inline]
    pub const fn scale(self, shift: i64) -> Self {
        if self.high == 0.0 {
            self
        } else {
            Self {
                exponent: self.exponent + shift,
                ..self
            }
        }
    }

    /// The sum on the grid of the larger exponent; a term below $2^{-900}$ of
    /// the other is dropped.
    pub fn plus(self, other: Self) -> Self {
        let (large, small) =
            if self.high == 0.0 || (other.high != 0.0 && other.exponent > self.exponent) {
                (other, self)
            } else {
                (self, other)
            };
        let gap = small.exponent - large.exponent;
        if small.high == 0.0 || gap < -900 {
            return large;
        }
        let (sum, error) = large.high.two_sum(small.high.scale(gap));
        Self::new(
            (sum, error + (large.low + small.low.scale(gap))),
            large.exponent,
        )
    }

    /// The product: the exact product of the high words and the rounded
    /// cross terms, the larger high word first so that it commutes.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn times<M: Multiplier>(self, other: Self) -> Self {
        // The larger high word first, so that the product commutes.
        let (left, right) = if self.high.abs() >= other.high.abs() {
            (self, other)
        } else {
            (other, self)
        };
        Self::new(
            M::double_product((left.high, left.low), (right.high, right.low)),
            self.exponent + other.exponent,
        )
    }

    /// The quotient by a nonzero value: the rounded quotient of the high
    /// words, the exact remainder, and the low words.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn over<M: Multiplier>(self, other: Self) -> Self {
        Self::new(
            M::double_divide(
                (self.high, self.low),
                (other.high, other.low),
                1.0 / other.high,
            ),
            self.exponent - other.exponent,
        )
    }

    /// Square root $\sqrt{v}$ for $v \ge 0$ via `M::double_sqrt`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn sqrt<M: Multiplier>(self) -> Self {
        if self.high <= 0.0 {
            return Self::new((0.0, 0.0), 0);
        }
        let parity = self.exponent & 1;
        let half = self.exponent >> 1;
        let pair = (self.high.scale(parity), self.low.scale(parity));
        Self::new(M::double_sqrt(pair), half)
    }

    /// $v^{p}$ for an integer $p \ge 0$ by binary exponentiation.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn power<M: Multiplier>(mut self, mut exponent: u64) -> Self {
        if exponent == 0 {
            return Self::new((1.0, 0.0), 0);
        }
        while exponent & 1 == 0 {
            self = self.times::<M>(self);
            exponent >>= 1;
        }
        let mut acc = self;
        exponent >>= 1;
        while exponent != 0 {
            self = self.times::<M>(self);
            if exponent & 1 != 0 {
                acc = acc.times::<M>(self);
            }
            exponent >>= 1;
        }
        acc
    }

    /// $(a + ib)^{2} = (a^{2} - b^{2}) + 2abi$ in `[Wide; 2]`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn complex_square<M: Multiplier>([re, im]: [Self; 2]) -> [Self; 2] {
        [
            re.times::<M>(re).plus(im.times::<M>(im).negated()),
            re.times::<M>(im).scale(1),
        ]
    }

    /// $(a_{r} + ia_{i})(b_{r} + ib_{i})$ in `[Wide; 2]`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn complex_product<M: Multiplier>(
        [a_re, a_im]: [Self; 2],
        [b_re, b_im]: [Self; 2],
    ) -> [Self; 2] {
        [
            a_re.times::<M>(b_re).plus(a_im.times::<M>(b_im).negated()),
            a_re.times::<M>(b_im).plus(a_im.times::<M>(b_re)),
        ]
    }

    /// $1/(a + ib) = (a - ib)/(a^2 + b^2)$ in `[Wide; 2]`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn complex_reciprocal<M: Multiplier>(re: Self, im: Self) -> [Self; 2] {
        let norm = re.times::<M>(re).plus(im.times::<M>(im));
        let inverse = 1.0 / norm.high;
        let denominator = (norm.high, norm.low);
        [
            Self::new(
                M::double_divide((re.high, re.low), denominator, inverse),
                re.exponent - norm.exponent,
            ),
            Self::new(
                M::double_divide((-im.high, -im.low), denominator, inverse),
                im.exponent - norm.exponent,
            ),
        ]
    }

    /// $(a + ib)^{p}$ in `[Wide; 2]` for an integer $p \ge 0$ by binary
    /// exponentiation.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn complex_power<M: Multiplier>(mut base: [Self; 2], mut exponent: u64) -> [Self; 2] {
        if exponent == 0 {
            return [Self::new((1.0, 0.0), 0), Self::new((0.0, 0.0), 0)];
        }
        while exponent & 1 == 0 {
            base = Self::complex_square::<M>(base);
            exponent >>= 1;
        }
        let mut acc = base;
        exponent >>= 1;
        while exponent != 0 {
            base = Self::complex_square::<M>(base);
            if exponent & 1 != 0 {
                acc = Self::complex_product::<M>(acc, base);
            }
            exponent >>= 1;
        }
        acc
    }

    /// The value rounded once, with overflow to infinity and underflow to a
    /// subnormal value or a signed zero; exponents beyond the range of
    /// `Scaled` saturate first.
    pub fn round(self) -> f64 {
        if self.exponent > 1024 {
            f64::INFINITY.copysign(self.high)
        } else if self.exponent < -1100 {
            0.0_f64.copysign(self.high)
        } else {
            Scaled::float(self.high)
                .add(Scaled::float(self.low))
                .scale(self.exponent)
                .round()
        }
    }

    /// The double word $(2^{e + n}h, 2^{e + n}l)$ for the shift $n$, each word
    /// scaled once (`Binary::scale`), so beyond the range of the format the
    /// words overflow or round toward the subnormal grid.
    pub fn pair(self, shift: i64) -> (f64, f64) {
        (
            self.high.scale(self.exponent + shift),
            self.low.scale(self.exponent + shift),
        )
    }
}
