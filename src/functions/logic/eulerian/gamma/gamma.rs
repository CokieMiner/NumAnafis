//! The gamma function $\Gamma(x)$ and the logarithm of its magnitude
//! $\ln|\Gamma(x)|$ of real operands.
//!
//! Binary64 forms $L = \ln\Gamma$ as a double word and returns $L$ or
//! $e^{L}$ (`Power::exponential_sum`). On $[1/2, 8)$,
//! $L = (x - 1)(x - 2)R(x)$ with $R$ the polynomial of the row of
//! `GAMMA_TABLE` (sixteen per binade): $R$ is analytic and positive there, so
//! the zeros at 1 and 2 are exact. For $|x| < 1/2$ the same rows give
//! $\ln\Gamma(1 + x) = x(x - 1)R(1 + x)$ at the double word $1 + x$, and
//! $\Gamma(x) = e^{\ln\Gamma(1 + x)}/x$, $\ln|\Gamma(x)| = \ln\Gamma(1 + x) - \ln|x|$.
//! From 8 on, Stirling's series with the double-word logarithm of `log.rs`
//! (`Reduction::extended`). Negative operands from $-1/2$ down reflect
//! (`gamma_reflection.rs`). Binary32 evaluates the same formulas in binary64
//! with single words, the rows truncated to degree 7, and rounds once. The
//! proofs are in `gamma.md`, and `gamma.py` generates the tables and
//! certifies the thresholds and the error sums.

use super::{Binary, Kernel, Multiplier, NATURAL_LOGARITHM, Power, Reduction, Reflection, Tables};

/// The function a gamma kernel evaluates.
pub const GAMMA: u8 = 0;
pub const LOGARITHM: u8 = 1;

/// Near-zero limit ($2^{-960}$) and `extended_sum` lower bound ($2^{-1021}$).
const NEAR_ZERO: f64 = f64::from_bits(0x03f0_0000_0000_0000);
const TINY: f64 = f64::from_bits(0x0020_0000_0000_0000);

/// Row offset of $1/2$ (`>> 48`), $169$ ($\ln\Gamma < 700$), and $2^{900}$
/// (Stirling overflow guard).
const BASE: usize = 0x3fe0;
const LIMIT: f64 = 169.0;
const HUGE: f64 = f64::from_bits(0x7830_0000_0000_0000);

/// Overflow thresholds of $\Gamma$ and $\ln\Gamma$ in binary64 and binary32 (`gamma.py`),
/// and $2^{-5}$ (binary32 near-zero series radius).
const OVERFLOW: f64 = f64::from_bits(0x4065_73fa_e561_f648);
const LOG_OVERFLOW: f64 = f64::from_bits(0x7f57_54d9_278b_51a8);
const OVERFLOW32: f64 = f64::from_bits(0x4041_8522_0000_0000);
const LOG_OVERFLOW32: f64 = f64::from_bits(0x4788_95f1_c000_0000);
const NEAR_ZERO32: f64 = 0.03125;

/// The gamma function of one native format.
pub trait GammaFunction: Sized {
    /// $\Gamma(x)$: $\pm\infty$ at $\pm 0$, NaN at the negative integers and
    /// $-\infty$, $+\infty$ at $+\infty$.
    fn gamma(self) -> Self;

    /// $\ln|\Gamma(x)|$: $+\infty$ at the poles and at $\pm\infty$, $+0$ at 1
    /// and 2.
    fn lgamma(self) -> Self;
}

impl GammaFunction for f32 {
    #[inline]
    fn gamma(self) -> Self {
        Binary32Gamma::<GAMMA>::evaluate(self, (), ())
    }

    #[inline]
    fn lgamma(self) -> Self {
        Binary32Gamma::<LOGARITHM>::evaluate(self, (), ())
    }
}

impl GammaFunction for f64 {
    #[inline]
    fn gamma(self) -> Self {
        Binary64Gamma::<GAMMA>::evaluate(self, (), ())
    }

    #[inline]
    fn lgamma(self) -> Self {
        Binary64Gamma::<LOGARITHM>::evaluate(self, (), ())
    }
}

/// Binary64 $\Gamma$ or $\ln|\Gamma|$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Gamma<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64Gamma<FUNCTION> {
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
        if x >= 0.5 {
            if x < if FUNCTION == GAMMA { LIMIT } else { HUGE } {
                let (high, low) = Gamma::lgamma::<M, false>(x, 0.0);
                if FUNCTION == GAMMA {
                    let (sum, tail) = high.fast_two_sum(low);
                    Power::exponential_sum::<M>(sum, tail)
                } else {
                    high + low
                }
            } else {
                CompleteGamma::<FUNCTION>::evaluate_cold(x, (), ())
            }
        } else if x > -0.5 {
            let magnitude = x.abs();
            if magnitude < NEAR_ZERO {
                if FUNCTION == GAMMA {
                    // The additive correction is negligible here, and the
                    // reciprocal can be too large for Dekker's splitter.
                    1.0 / x
                } else {
                    CompleteGamma::<LOGARITHM>::evaluate_cold(magnitude, (), ())
                }
            } else if FUNCTION == GAMMA {
                let (high, low) = Gamma::shifted::<M, false>(x, 0.0);
                let (sum, tail) = high.fast_two_sum(low);
                let power = Power::reduce_sum::<M>(sum, tail);
                let scale = power.scale();
                M::divide((scale, scale * power.tail), (x, 0.0), 1.0 / x)
            } else {
                let (high, low) = Gamma::shifted::<M, false>(x, 0.0);
                let (logarithm, logarithm_low) =
                    Reduction::new::<M, NATURAL_LOGARITHM>(magnitude.to_bits()).extended::<M>(-0.0);
                // Fast2Sum: |ln|x|| >= ln 2 exceeds |ln Gamma(1 + x)| <= 0.573.
                let sum = high - logarithm;
                sum + (((-logarithm - sum) + high) + (low - logarithm_low))
            }
        } else if x > Reflection::LIMIT {
            Reflection::fast::<M, FUNCTION>(x)
        } else {
            CompleteGamma::<FUNCTION>::evaluate_cold(x, (), ())
        }
    }
}

/// Binary32 $\Gamma$ or $\ln|\Gamma|$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Gamma<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32Gamma<FUNCTION> {
    type First = f32;
    type Second = ();
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, (): (), (): ()) -> f32 {
        let wide = f64::from(x);
        let value = if wide >= 0.5 {
            let bound = if FUNCTION == GAMMA {
                OVERFLOW32
            } else {
                LOG_OVERFLOW32
            };
            if wide < bound {
                let logarithm = Gamma::lgamma32::<M>(wide);
                if FUNCTION == GAMMA {
                    Power::exponential32::<M>(logarithm)
                } else {
                    logarithm
                }
            } else {
                complete32::<FUNCTION>(wide)
            }
        } else if wide > -0.5 {
            if x == 0.0 {
                complete32::<FUNCTION>(wide)
            } else if FUNCTION == GAMMA && wide.abs() <= NEAR_ZERO32 {
                let [c1, c2, c3, c4, c5, c6, c7, c8] = Tables::GAMMA_NEAR_ZERO32;
                let square = wide * wide;
                let low = M::mul_add(square, M::mul_add(wide, c3, c2), M::mul_add(wide, c1, 1.0));
                let high = M::mul_add(
                    square,
                    M::mul_add(square, c8, M::mul_add(wide, c7, c6)),
                    M::mul_add(wide, c5, c4),
                );
                M::mul_add(square * square, high, low) / wide
            } else {
                // x(x - 1) is exact, and so is 1 + x for |x| >= 2^-29; below, R
                // at RN(1 + x) is within a relative 2^-52 of R(1 + x).
                let logarithm = wide * (wide - 1.0) * Gamma::row32::<M>(1.0 + wide);
                if FUNCTION == GAMMA {
                    Power::exponential32::<M>(logarithm) / wide
                } else {
                    logarithm
                        - Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(wide.abs()))
                            .evaluate32::<M, NATURAL_LOGARITHM>()
                }
            }
        } else if wide > -8_388_608.0 {
            Reflection::fast32::<M, FUNCTION>(wide)
        } else {
            complete32::<FUNCTION>(wide)
        };
        value as f32
    }
}

/// Cold binary64 $\Gamma$ or $\ln|\Gamma|$: NaN, infinities, $\ln|\Gamma|$
/// below $2^{-960}$, $\Gamma$ from 169, $\ln\Gamma$ from $2^{900}$, and
/// negative operands from $-164$ down, dispatched via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
struct CompleteGamma<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for CompleteGamma<FUNCTION> {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        if x.is_nan() {
            x + x
        } else if x < 0.0 {
            Reflection::complete::<M, FUNCTION>(x)
        } else if FUNCTION == GAMMA {
            if x < OVERFLOW {
                let (high, low) = Gamma::stirling::<M, false>(x, 0.0);
                let (sum, tail) = high.two_sum(low);
                Power::exponential_wide::<M>(sum, tail)
            } else {
                f64::INFINITY
            }
        } else if x == 0.0 {
            f64::INFINITY
        } else if x < NEAR_ZERO {
            let (high, _) =
                Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(x)).extended::<M>(-0.0);
            -high
        } else if x < LOG_OVERFLOW {
            let (logarithm, logarithm_low) =
                Reduction::new::<M, NATURAL_LOGARITHM>(x.to_bits()).extended::<M>(-0.0);
            let scaled = x * f64::from_bits(0x3bf0_0000_0000_0000);
            let (product, product_error) = M::two_product(scaled, logarithm - 1.0);
            let low = M::mul_add(
                -0.5 * logarithm,
                f64::from_bits(0x3bf0_0000_0000_0000),
                M::mul_add(scaled, logarithm_low, product_error),
            );
            (product + low) * f64::from_bits(0x43f0_0000_0000_0000)
        } else {
            f64::INFINITY
        }
    }
}

/// The binary64 value of the binary32 result at NaN, zeros, the overflow
/// thresholds and beyond, and negative operands from $-2^{23}$ down.
#[cold]
#[inline(never)]
fn complete32<const FUNCTION: u8>(wide: f64) -> f64 {
    if wide.is_nan() {
        wide + wide
    } else if wide == 0.0 {
        if FUNCTION == GAMMA {
            1.0 / wide
        } else {
            f64::INFINITY
        }
    } else if wide > 0.0 || FUNCTION == LOGARITHM {
        f64::INFINITY
    } else {
        f64::NAN
    }
}

/// The steps of the gamma kernels.
#[derive(Clone, Copy, Debug)]
pub struct Gamma;

impl Gamma {
    /// $\ln\Gamma(x + x_{l})$ for a positive operand (`SUM` enables $x_{l}$,
    /// $|x_{l}| \le 2^{-52}x$, $x_{l} = 0$ below $2^{-1021}$): Stirling's
    /// series from 8; $(x - 1)(x - 2)R(x)$ on $[1/2, 8)$; and
    /// $\ln\Gamma(1 + x) - \ln x$ below $1/2$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn lgamma<M: Multiplier, const SUM: bool>(x: f64, x_low: f64) -> (f64, f64) {
        if x >= 8.0 {
            return Self::stirling::<M, SUM>(x, x_low);
        }
        if x >= 0.5 {
            let (ratio, ratio_low) = Self::row::<M, SUM>(x, x_low);
            let (first, first_low) = if SUM {
                (x - 1.0).two_sum(x_low)
            } else {
                (x - 1.0, 0.0)
            };
            // Fast2Sum: |-2| >= x where x - 2 is inexact (x < 1).
            let second = x - 2.0;
            let second_low = ((-2.0 - second) + x) + if SUM { x_low } else { 0.0 };
            let (factor, factor_error) = M::two_product(first, second);
            let factor_low = if SUM {
                M::mul_add(
                    first,
                    second_low,
                    M::mul_add(first_low, second, factor_error),
                )
            } else {
                M::mul_add(first, second_low, factor_error)
            };
            let (product, product_error) = M::two_product(factor, ratio);
            return (
                product,
                M::mul_add(
                    factor,
                    ratio_low,
                    M::mul_add(factor_low, ratio, product_error),
                ),
            );
        }
        let (product, product_low) = Self::shifted::<M, SUM>(x, x_low);
        let (logarithm, logarithm_low) = if SUM && x >= TINY {
            Reduction::new::<M, NATURAL_LOGARITHM>(x.to_bits()).extended_sum::<M>(x_low)
        } else {
            Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(x)).extended::<M>(-0.0)
        };
        // Fast2Sum: |ln x| >= ln 2 exceeds |ln Gamma(1 + x)| <= 0.13.
        let high = product - logarithm;
        (
            high,
            ((-logarithm - high) + product) + (product_low - logarithm_low),
        )
    }

    /// $\ln\Gamma(1 + x + x_{l}) = (x + x_{l})(x + x_{l} - 1)R(1 + x + x_{l})$
    /// for $|x| < 1/2$, with $1 + x$ and $x - 1$ exact double words (`Fast2Sum`);
    /// `SUM` enables $x_{l}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn shifted<M: Multiplier, const SUM: bool>(x: f64, x_low: f64) -> (f64, f64) {
        let s = 1.0 + x;
        let s_low = ((1.0 - s) + x) + if SUM { x_low } else { 0.0 };
        let (ratio, ratio_low) = Self::row::<M, true>(s, s_low);
        let second = x - 1.0;
        let second_low = ((-1.0 - second) + x) + if SUM { x_low } else { 0.0 };
        let (factor, factor_error) = M::two_product(x, second);
        let factor_low = if SUM {
            M::mul_add(x, second_low, M::mul_add(x_low, second, factor_error))
        } else {
            M::mul_add(x, second_low, factor_error)
        };
        let (product, product_error) = M::two_product(factor, ratio);
        (
            product,
            M::mul_add(
                factor,
                ratio_low,
                M::mul_add(factor_low, ratio, product_error),
            ),
        )
    }

    /// $R(s + s_{l})$ for $s \in [1/2, 8)$ as the unevaluated sum $(H, T)$:
    /// $a_{0} + a_{1}t$ by `Fast2Sum` on the exact product's high word, the rest
    /// in the low word, $t = s - c$ exact; with `SUM`, the low word gains
    /// $(a_{1} + 2a_{2}t)s_{l}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn row<M: Multiplier, const SUM: bool>(s: f64, s_low: f64) -> (f64, f64) {
        let bits = s.to_bits();
        let index = usize::try_from(bits >> 48).unwrap_or(0).wrapping_sub(BASE);
        let t = s - f64::from_bits((bits & 0xffff_0000_0000_0000) | 0x0000_8000_0000_0000);
        let [w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11, w12] =
            Tables::GAMMA_TABLE.get(index).copied().unwrap_or_default();
        let square = t * t;
        let fourth = square * square;
        let series = M::mul_add(
            fourth,
            M::mul_add(
                fourth,
                w12,
                M::mul_add(square, M::mul_add(t, w11, w10), M::mul_add(t, w9, w8)),
            ),
            M::mul_add(square, M::mul_add(t, w7, w6), M::mul_add(t, w5, w4)),
        );
        let (product, product_error) = M::two_product(w2, t);
        // Fast2Sum: |a1 t| < a0.
        let head = w0 + product;
        let rest = ((w0 - head) + product) + (product_error + w1);
        let linear = if SUM {
            M::mul_add(M::mul_add(w4 + w4, t, w2), s_low, rest)
        } else {
            rest
        };
        (head, M::mul_add(square, series, M::mul_add(w3, t, linear)))
    }

    /// $\ln\Gamma(x + x_{l})$ for $x \ge 8$ by Stirling's series,
    /// $(x - 1/2)\ln x - x + \ln\sqrt{2\pi} + \mu(x)$, as an unevaluated sum; with
    /// `SUM` the operand has the low word $x_{l}$, $|x_{l}| \le u x$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn stirling<M: Multiplier, const SUM: bool>(x: f64, x_low: f64) -> (f64, f64) {
        let reduction = Reduction::new::<M, NATURAL_LOGARITHM>(x.to_bits());
        let (logarithm, logarithm_low) = if SUM {
            reduction.extended_sum::<M>(x_low)
        } else {
            reduction.extended::<M>(-0.0)
        };
        // x - 1/2 as a double word (Fast2Sum), with the low word of x.
        let half = x - 0.5;
        let half_low = ((x - half) - 0.5) + x_low;
        let (product, product_error) = M::two_product(half, logarithm);
        let product_low = M::mul_add(
            half,
            logarithm_low,
            M::mul_add(half_low, logarithm, product_error),
        );
        // Fast2Sum: (x - 1/2) ln x > 1.9x.
        let difference = product - x;
        let difference_low = ((product - difference) - x) + (product_low - x_low);
        let (mu, mu_low) = Self::correction::<M>(x, x_low);
        let [constant, constant_low] = Tables::LOG_ROOT_TWO_PI;
        // Fast2Sum: ln sqrt(2 pi) > 0.91 exceeds mu <= 1/96.
        let (sum, sum_err) = constant.fast_two_sum(mu);
        let sum_low = (sum_err + constant_low) + mu_low;
        // Fast2Sum: the difference exceeds 7.5.
        let (high, high_err) = difference.fast_two_sum(sum);
        (high, high_err + (difference_low + sum_low))
    }

    /// $\mu(x + x_{l}) = (c_{0} + sQ(s))/x$ for $x \ge 8$, $s = 1/x^2$, the
    /// remainder of Stirling's series, as an unevaluated sum: $c_{0}r$ exact
    /// with $1/x = r + r_{l}$, the rest in the low word.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn correction<M: Multiplier>(x: f64, x_low: f64) -> (f64, f64) {
        let (inverse, inverse_low) = M::double_reciprocal((x, x_low));
        let square = inverse * inverse;
        let fourth = square * square;
        let eighth = fourth * fourth;
        let [c0, c0_low, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11] = Tables::GAMMA_STIRLING;
        // Q(s) = c_1 + ... + c_11 s^10: pairs in s, joined by s^2, s^4, s^8.
        let series = M::mul_add(
            eighth,
            M::mul_add(
                eighth,
                M::mul_add(fourth, c11, M::mul_add(square, c10, c9)),
                M::mul_add(
                    fourth,
                    M::mul_add(square, c8, c7),
                    M::mul_add(square, c6, c5),
                ),
            ),
            M::mul_add(
                fourth,
                M::mul_add(square, c4, c3),
                M::mul_add(square, c2, c1),
            ),
        );
        let (mu, mu_error) = M::two_product(inverse, c0);
        let mu_low = M::mul_add(
            inverse,
            M::mul_add(square, series, c0_low),
            M::mul_add(inverse_low, c0, mu_error),
        );
        (mu, mu_low)
    }

    /// $\ln\Gamma(x)$ in binary64 single words for $x > 0$ on the binary32 or
    /// $2^{-37}$ grid, where $1 + x$, $x - 1$, and $x - 2$ are exact.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn lgamma32<M: Multiplier>(x: f64) -> f64 {
        if x >= 8.0 {
            Self::stirling32::<M>(x)
        } else if x >= 0.5 {
            // Adding +0 makes the zeros at 1 and 2 +0.
            M::mul_add((x - 1.0) * (x - 2.0), Self::row32::<M>(x), 0.0)
        } else {
            M::mul_add(
                x * (x - 1.0),
                Self::row32::<M>(1.0 + x),
                -Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(x))
                    .evaluate32::<M, NATURAL_LOGARITHM>(),
            )
        }
    }

    /// $R(s)$ for $s \in [1/2, 8)$ in single words: the row polynomial to
    /// degree 7.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn row32<M: Multiplier>(s: f64) -> f64 {
        let bits = s.to_bits();
        let index = usize::try_from(bits >> 48).unwrap_or(0).wrapping_sub(BASE);
        let t = s - f64::from_bits((bits & 0xffff_0000_0000_0000) | 0x0000_8000_0000_0000);
        let [w0, _, w2, _, w4, w5, w6, w7, w8, w9, ..] =
            Tables::GAMMA_TABLE.get(index).copied().unwrap_or_default();
        let square = t * t;
        M::mul_add(
            square * square,
            M::mul_add(square, M::mul_add(t, w9, w8), M::mul_add(t, w7, w6)),
            M::mul_add(square, M::mul_add(t, w5, w4), M::mul_add(t, w2, w0)),
        )
    }

    /// $\ln\Gamma(x)$ for $x \ge 8$ by Stirling's series in single words, to
    /// $c_{4}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn stirling32<M: Multiplier>(x: f64) -> f64 {
        let (logarithm, logarithm_low) = Reduction::new::<M, NATURAL_LOGARITHM>(x.to_bits())
            .evaluate::<M, NATURAL_LOGARITHM>(-0.0);
        let [constant, _] = Tables::LOG_ROOT_TWO_PI;
        let mu = Self::correction32::<M>(x);
        M::mul_add(x - 0.5, logarithm + logarithm_low, (constant + mu) - x)
    }

    /// $\mu(x) = \sum_{k = 0}^{4} c_{k}x^{-2k - 1}$ for $x \ge 8$ in single words.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn correction32<M: Multiplier>(x: f64) -> f64 {
        let inverse = 1.0 / x;
        let square = inverse * inverse;
        let fourth = square * square;
        let [c0, _, c1, c2, c3, c4, ..] = Tables::GAMMA_STIRLING;
        inverse
            * M::mul_add(
                fourth,
                M::mul_add(fourth, c4, M::mul_add(square, c3, c2)),
                M::mul_add(square, c1, c0),
            )
    }
}
