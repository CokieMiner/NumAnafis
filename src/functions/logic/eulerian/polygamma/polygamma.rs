//! The polygamma functions $\psi^{(m)}(x)$ of real operands for $m = 0, 1, 2$:
//! digamma, trigamma, and tetragamma.
//!
//! Binary64 forms $\psi^{(m)}$ as a double word and rounds it once. On
//! $[1/2, 16)$ the rows of `POLYGAMMA_DIGAMMA`, `POLYGAMMA_TRIGAMMA`, and
//! `POLYGAMMA_TETRAGAMMA` (sixteen per binade) give $F_{0} = \psi/(x - x_{0})$,
//! $F_{1} = \psi'$, and $F_{2} = \psi''$, with $x_{0}$ the positive zero of
//! $\psi$ in three words: the factor $x - x_{0}$ keeps the relative accuracy
//! of $\psi$ about its zero. For $-1/4 \le x < 1/2$ the same rows give
//! $\psi^{(m)}(1 + x)$ at the double word $1 + x$, and
//! $\psi^{(m)}(x) = \psi^{(m)}(1 + x) + (-1)^{m + 1}m!/x^{m + 1}$. From 16 on,
//! the asymptotic series in $x^{-2}$ (DLMF 5.11.2, 5.15.8, 5.15.9), with the double-word
//! logarithm of `log.rs` for $\psi$. Below $-1/4$ and on the cold boundaries,
//! `polygamma_reflection.rs`. Binary32 evaluates the same formulas in binary64
//! with single words, the rows truncated to degree 9, and rounds once. The
//! proofs are in `polygamma.md`, and `polygamma.py` generates the tables and
//! certifies the thresholds and the error sums.

use super::{
    Binary, Binary32HigherPolygamma, Binary64HigherPolygamma, CompletePolygamma, Kernel,
    Multiplier, NATURAL_LOGARITHM, Reduction, Rounding, SHIFT, Tables,
};

/// The order $m$ of a polygamma kernel.
pub const DIGAMMA: u8 = 0;
pub const TRIGAMMA: u8 = 1;
pub const TETRAGAMMA: u8 = 2;

/// The word of $1/2$ shifted by 48: the row of $x \in [1/2, 16)$ is the word
/// of $x$ shifted by 48, less this.
const BASE: usize = 0x3fe0;

/// 16: from it the asymptotic series.
const ASYMPTOTIC: f64 = 16.0;

/// $-1/4$: below it the reflection.
const NEGATIVE: f64 = -0.25;

/// $-2^{51}$: from it down every value is an integer or a half-integer.
const HALVES: f64 = f64::from_bits(0xc320_0000_0000_0000);

/// The least $|x|$ of the shifted path of each order, from which $1/x$,
/// $1/x^2$, and $1/x^3$ and their exact remainders (including `Dekker`
/// splitting) stay finite and normal: $2^{-995}$, $2^{-484}$, and $2^{-323}$.
const TINY: f64 = f64::from_bits(0x01c0_0000_0000_0000);
const TINY_SQUARE: f64 = f64::from_bits(0x21b0_0000_0000_0000);
const TINY_CUBE: f64 = f64::from_bits(0x2bc0_0000_0000_0000);

/// The bound of the asymptotic path, from which the error-free products of
/// $1/x$ and $1/x^2$ underflow: $2^{969}$ for $m \le 1$, $2^{484}$ for $m = 2$.
const LARGE: f64 = f64::from_bits(0x7c80_0000_0000_0000);
const LARGE_SQUARE: f64 = f64::from_bits(0x5e30_0000_0000_0000);

/// The polygamma functions of order 0, 1, 2 of one native format.
pub trait PolygammaFunction: Sized {
    /// $\psi(x) = \Gamma'(x)/\Gamma(x)$: $\mp\infty$ at $\pm 0$, NaN at the
    /// negative integers and $-\infty$, $+\infty$ at $+\infty$.
    fn digamma(self) -> Self;

    /// $\psi'(x)$: $+\infty$ at the poles, $+0$ at $+\infty$, NaN at
    /// $-\infty$.
    fn trigamma(self) -> Self;

    /// $\psi''(x)$: $\mp\infty$ at $\pm 0$, NaN at the negative integers and
    /// $-\infty$, $-0$ at $+\infty$.
    fn tetragamma(self) -> Self;

    /// $\psi^{(n)}(x)$ for the integer $n$ nearest `order`, halfway cases away
    /// from zero: NaN for a negative, nonfinite, or out-of-`i64` order.
    fn polygamma(self, order: Self) -> Self;

    /// $\psi^{(n)}(x)$ for an exact signed integer `order` ($n < 0$ returns NaN).
    fn polygamma_order(self, order: i64) -> Self;
}

impl PolygammaFunction for f32 {
    #[inline]
    fn digamma(self) -> Self {
        Binary32Polygamma::<DIGAMMA>::evaluate(self, (), ())
    }

    #[inline]
    fn trigamma(self) -> Self {
        Binary32Polygamma::<TRIGAMMA>::evaluate(self, (), ())
    }

    #[inline]
    fn tetragamma(self) -> Self {
        Binary32Polygamma::<TETRAGAMMA>::evaluate(self, (), ())
    }

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "A rounded binary32 value in [0, 2^63) is an exact nonnegative i64"
    )]
    fn polygamma(self, order: Self) -> Self {
        let rounded = Rounding::round(order);
        if !(0.0..Self::from_bits(0x5f00_0000)).contains(&rounded) {
            return Self::NAN;
        }
        self.polygamma_order(rounded as i64)
    }

    fn polygamma_order(self, order: i64) -> Self {
        match order {
            0 => self.digamma(),
            1 => self.trigamma(),
            2 => self.tetragamma(),
            3.. => Binary32HigherPolygamma::evaluate(self, order.cast_unsigned(), ()),
            _ => Self::NAN,
        }
    }
}

impl PolygammaFunction for f64 {
    #[inline]
    fn digamma(self) -> Self {
        Binary64Polygamma::<DIGAMMA>::evaluate(self, (), ())
    }

    #[inline]
    fn trigamma(self) -> Self {
        Binary64Polygamma::<TRIGAMMA>::evaluate(self, (), ())
    }

    #[inline]
    fn tetragamma(self) -> Self {
        Binary64Polygamma::<TETRAGAMMA>::evaluate(self, (), ())
    }

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "A rounded binary64 value in [0, 2^63) is an exact nonnegative i64"
    )]
    fn polygamma(self, order: Self) -> Self {
        let rounded = Rounding::round(order);
        if !(0.0..Self::from_bits(0x43e0_0000_0000_0000)).contains(&rounded) {
            return Self::NAN;
        }
        self.polygamma_order(rounded as i64)
    }

    fn polygamma_order(self, order: i64) -> Self {
        match order {
            0 => self.digamma(),
            1 => self.trigamma(),
            2 => self.tetragamma(),
            3.. => Binary64HigherPolygamma::evaluate(self, order.cast_unsigned(), ()),
            _ => Self::NAN,
        }
    }
}

/// Binary32 $\psi^{(m)}$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Polygamma<const ORDER: u8>;

impl<const ORDER: u8> Kernel for Binary32Polygamma<ORDER> {
    type First = f32;
    type Second = ();
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds the binary64 value to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, (): (), (): ()) -> f32 {
        let wide = f64::from(x);
        let value = if wide >= 0.5 {
            if wide < ASYMPTOTIC {
                Polygamma::value32::<M, ORDER>(wide)
            } else if wide < f64::INFINITY {
                Polygamma::asymptotic32::<M, ORDER>(wide)
            } else {
                Polygamma::complete32::<ORDER>(wide)
            }
        } else if wide >= NEGATIVE {
            if x == 0.0 {
                Polygamma::complete32::<ORDER>(wide)
            } else {
                let pole = match ORDER {
                    DIGAMMA => -1.0 / wide,
                    TRIGAMMA => 1.0 / (wide * wide),
                    _ => -2.0 / (wide * wide * wide),
                };
                pole + Polygamma::value32::<M, ORDER>(1.0 + wide)
            }
        } else if wide > -8_388_608.0 {
            Polygamma::reflection32::<M, ORDER>(wide)
        } else {
            Polygamma::complete32::<ORDER>(wide)
        };
        value as f32
    }
}

/// Binary64 $\psi^{(m)}$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Polygamma<const ORDER: u8>;

impl<const ORDER: u8> Kernel for Binary64Polygamma<ORDER> {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        let (tiny, large) = match ORDER {
            DIGAMMA => (TINY, LARGE),
            TRIGAMMA => (TINY_SQUARE, LARGE),
            _ => (TINY_CUBE, LARGE_SQUARE),
        };
        if x >= 0.5 {
            if x < ASYMPTOTIC {
                let (high, low) = Polygamma::value::<M, ORDER, false>(x, 0.0);
                high + low
            } else if x < large {
                let (high, low) = Polygamma::asymptotic::<M, ORDER, false>(x, 0.0);
                high + low
            } else {
                CompletePolygamma::<ORDER>::evaluate_cold(x, (), ())
            }
        } else if x >= NEGATIVE {
            if x.abs() >= tiny {
                Polygamma::shifted::<M, ORDER>(x)
            } else {
                CompletePolygamma::<ORDER>::evaluate_cold(x, (), ())
            }
        } else if x > HALVES {
            let fraction = x - ((x + SHIFT) - SHIFT);
            if fraction == 0.0 {
                if ORDER == TRIGAMMA {
                    f64::INFINITY
                } else {
                    f64::NAN
                }
            } else {
                Polygamma::reflection::<M, ORDER>(x, fraction)
            }
        } else {
            CompletePolygamma::<ORDER>::evaluate_cold(x, (), ())
        }
    }
}

/// The steps of the polygamma kernels.
#[derive(Clone, Copy, Debug)]
pub struct Polygamma;

impl Polygamma {
    /// $\psi^{(m)}(x) = \psi^{(m)}(1 + x) + (-1)^{m + 1}m!/x^{m + 1}$ for
    /// $-1/4 \le x < 1/2$ above the tiny bound: $1 + x$ an exact double word
    /// (`Fast2Sum`), the pole term the quotient of the power's double word with
    /// its exact remainder.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn shifted<M: Multiplier, const ORDER: u8>(x: f64) -> f64 {
        let s = 1.0 + x;
        let (value, value_low) = Self::value::<M, ORDER, true>(s, (1.0 - s) + x);
        let (pole, pole_low) = match ORDER {
            DIGAMMA => {
                let inverse = 1.0 / x;
                let remainder = M::exact_mul_add(-inverse, x, 1.0);
                (-inverse, -(remainder * inverse))
            }
            TRIGAMMA => {
                let (square, square_error) = M::two_product(x, x);
                let inverse = 1.0 / square;
                let remainder = M::mul_add(
                    -inverse,
                    square_error,
                    M::exact_mul_add(-inverse, square, 1.0),
                );
                (inverse, remainder * inverse)
            }
            _ => {
                let (square, square_error) = M::two_product(x, x);
                let (cube, cube_error) = M::two_product(square, x);
                let inverse = 1.0 / cube;
                let remainder = M::mul_add(
                    -inverse,
                    M::mul_add(square_error, x, cube_error),
                    M::exact_mul_add(-inverse, cube, 1.0),
                );
                (-2.0 * inverse, -2.0 * (remainder * inverse))
            }
        };
        // Fast2Sum: |pole| > 2 exceeds |value| (`polygamma.md`).
        let sum = pole + value;
        sum + (((pole - sum) + value) + (pole_low + value_low))
    }

    /// $\psi^{(m)}(s + s_{l})$ for $s \in [1/2, 16)$: the row, times
    /// $s + s_{l} - x_{0}$ for $\psi$. The difference $s - x_{0, h}$ is a `TwoSum`
    /// (exact on $[0.731, 2.92]$ by Sterbenz's lemma), and it is 0 or at least
    /// $2^{-53} > |x_{0, m}|$, so `Fast2Sum` takes $x_{0, m}$ off.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn value<M: Multiplier, const ORDER: u8, const SUM: bool>(
        s: f64,
        s_low: f64,
    ) -> (f64, f64) {
        let (ratio, ratio_low) = Self::row::<M, ORDER, SUM>(s, s_low);
        if ORDER == DIGAMMA {
            let [zero, zero_middle, zero_low] = Tables::POLYGAMMA_ZERO;
            let (difference, difference_error) = s.two_sum(-zero);
            let (head, head_low) = if SUM {
                let (mid, mid_error) = s_low.two_sum(-zero_middle);
                let (high, error) = difference.two_sum(mid);
                (high, error + (difference_error + (mid_error - zero_low)))
            } else {
                let high = difference - zero_middle;
                (
                    high,
                    ((difference - high) - zero_middle) + (difference_error - zero_low),
                )
            };
            let (product, product_error) = M::two_product(head, ratio);
            let tail = M::mul_add(head, ratio_low, M::mul_add(head_low, ratio, product_error));
            if SUM {
                product.fast_two_sum(tail)
            } else {
                (product, tail)
            }
        } else if SUM {
            ratio.fast_two_sum(ratio_low)
        } else {
            (ratio, ratio_low)
        }
    }

    /// $F_{m}(s + s_{l})$ for $s \in [1/2, 16)$ as the unevaluated sum $(H, T)$:
    /// $a_{0} + a_{1}t$ by `Fast2Sum` on the exact product's high word, the rest
    /// in the low word, $t = s - c$ exact; with `SUM`, the low word gains
    /// $(a_{1} + 2a_{2}t)s_{l}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn row<M: Multiplier, const ORDER: u8, const SUM: bool>(s: f64, s_low: f64) -> (f64, f64) {
        let bits = s.to_bits();
        let index = usize::try_from(bits >> 48).unwrap_or(0).wrapping_sub(BASE);
        let t = s - f64::from_bits((bits & 0xffff_0000_0000_0000) | 0x0000_8000_0000_0000);
        let table = match ORDER {
            DIGAMMA => Tables::POLYGAMMA_DIGAMMA,
            TRIGAMMA => Tables::POLYGAMMA_TRIGAMMA,
            _ => Tables::POLYGAMMA_TETRAGAMMA,
        };
        let [
            a0,
            a0_low,
            a1,
            a1_low,
            a2,
            w5,
            w6,
            w7,
            w8,
            w9,
            w10,
            w11,
            w12,
            w13,
        ] = table.get(index).copied().unwrap_or_default();
        let square = t * t;
        let fourth = square * square;
        let series = M::mul_add(
            fourth,
            M::mul_add(
                fourth,
                M::mul_add(t, w13, w12),
                M::mul_add(square, M::mul_add(t, w11, w10), M::mul_add(t, w9, w8)),
            ),
            M::mul_add(square, M::mul_add(t, w7, w6), M::mul_add(t, w5, a2)),
        );
        let (product, product_error) = M::two_product(a1, t);
        // Fast2Sum: |a1 t| < |a0|.
        let head = a0 + product;
        let rest = ((a0 - head) + product) + (product_error + a0_low);
        let linear = if SUM {
            M::mul_add(M::mul_add(a2 + a2, t, a1), s_low, rest)
        } else {
            rest
        };
        (
            head,
            M::mul_add(square, series, M::mul_add(a1_low, t, linear)),
        )
    }

    /// $\psi^{(m)}(x + x_{l})$ for $16 \le x$ below the asymptotic bound, by the
    /// asymptotic series with $r = 1/x$, $s = r^2$:
    /// $\ln x - r/2 + sP(s)$, $r(1 + r/2 + sP(s))$, and
    /// $-r^2(1 + r + sP(s))$, $P$ to $s^8$; with `SUM` the operand has the low
    /// word $x_{l}$, $|x_{l}| \le ux$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn asymptotic<M: Multiplier, const ORDER: u8, const SUM: bool>(
        x: f64,
        x_low: f64,
    ) -> (f64, f64) {
        let (inverse, inverse_low) = M::double_reciprocal((x, x_low));
        let square = inverse * inverse;
        let fourth = square * square;
        let eighth = fourth * fourth;
        let [c1, c2, c3, c4, c5, c6, c7, c8, c9, ..] = Tables::POLYGAMMA_SERIES
            .get(usize::from(ORDER))
            .copied()
            .unwrap_or_default();
        let series = M::mul_add(
            eighth * eighth,
            c9,
            M::mul_add(
                eighth,
                M::mul_add(
                    fourth,
                    M::mul_add(square, c8, c7),
                    M::mul_add(square, c6, c5),
                ),
                M::mul_add(
                    fourth,
                    M::mul_add(square, c4, c3),
                    M::mul_add(square, c2, c1),
                ),
            ),
        );
        match ORDER {
            DIGAMMA => {
                let reduction = Reduction::new::<M, NATURAL_LOGARITHM>(x.to_bits());
                let (logarithm, logarithm_low) = if SUM {
                    reduction.extended_sum::<M>(x_low)
                } else {
                    reduction.extended::<M>(-0.0)
                };
                let half = 0.5 * inverse;
                let high = logarithm - half;
                (
                    high,
                    ((logarithm - high) - half)
                        + (logarithm_low + M::mul_add(square, series, -0.5 * inverse_low)),
                )
            }
            TRIGAMMA => {
                let half = 0.5 * inverse;
                let head = 1.0 + half;
                let head_low =
                    ((1.0 - head) + half) + M::mul_add(square, series, 0.5 * inverse_low);
                let (product, product_error) = M::two_product(inverse, head);
                (
                    product,
                    M::mul_add(
                        inverse,
                        head_low,
                        M::mul_add(inverse_low, head, product_error),
                    ),
                )
            }
            _ => {
                let head = 1.0 + inverse;
                let head_low = ((1.0 - head) + inverse) + M::mul_add(square, series, inverse_low);
                let (power, power_error) = M::two_product(inverse, inverse);
                let power_low = M::mul_add(inverse + inverse, inverse_low, power_error);
                let (product, product_error) = M::two_product(power, head);
                (
                    -product,
                    -M::mul_add(power, head_low, M::mul_add(power_low, head, product_error)),
                )
            }
        }
    }

    /// $\psi^{(m)}(s)$ for $s \in [1/2, 16)$ in single words: the row
    /// polynomial to degree 9, times $(s - x_{0, h}) - x_{0, m}$ for $\psi$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn value32<M: Multiplier, const ORDER: u8>(s: f64) -> f64 {
        let bits = s.to_bits();
        let index = usize::try_from(bits >> 48).unwrap_or(0).wrapping_sub(BASE);
        let t = s - f64::from_bits((bits & 0xffff_0000_0000_0000) | 0x0000_8000_0000_0000);
        let table = match ORDER {
            DIGAMMA => Tables::POLYGAMMA_DIGAMMA,
            TRIGAMMA => Tables::POLYGAMMA_TRIGAMMA,
            _ => Tables::POLYGAMMA_TETRAGAMMA,
        };
        let [w0, _, w2, _, w4, w5, w6, w7, w8, w9, w10, w11, ..] =
            table.get(index).copied().unwrap_or_default();
        let square = t * t;
        let fourth = square * square;
        let ratio = M::mul_add(
            fourth,
            M::mul_add(
                fourth,
                M::mul_add(t, w11, w10),
                M::mul_add(square, M::mul_add(t, w9, w8), M::mul_add(t, w7, w6)),
            ),
            M::mul_add(square, M::mul_add(t, w5, w4), M::mul_add(t, w2, w0)),
        );
        if ORDER == DIGAMMA {
            let [zero_high, zero_middle, _] = Tables::POLYGAMMA_ZERO;
            ((s - zero_high) - zero_middle) * ratio
        } else {
            ratio
        }
    }

    /// $\psi^{(m)}(x)$ for $x \ge 16$ by the asymptotic series in single
    /// words, $P$ to $s^3$, with the binary32 logarithm of `log.rs` for $\psi$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn asymptotic32<M: Multiplier, const ORDER: u8>(x: f64) -> f64 {
        let inverse = 1.0 / x;
        let square = inverse * inverse;
        let [c1, c2, c3, c4, ..] = Tables::POLYGAMMA_SERIES
            .get(usize::from(ORDER))
            .copied()
            .unwrap_or_default();
        let series = square
            * M::mul_add(
                square * square,
                M::mul_add(square, c4, c3),
                M::mul_add(square, c2, c1),
            );
        match ORDER {
            DIGAMMA => {
                Reduction::new::<M, NATURAL_LOGARITHM>(x.to_bits())
                    .evaluate32::<M, NATURAL_LOGARITHM>()
                    + M::mul_add(-0.5, inverse, series)
            }
            TRIGAMMA => inverse * (1.0 + M::mul_add(0.5, inverse, series)),
            _ => -(square * (1.0 + (inverse + series))),
        }
    }
}
