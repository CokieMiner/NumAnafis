//! $\Gamma(x)$ and $\ln|\Gamma(x)|$ for $x \le -1/2$.
//!
//! Euler's reflection $\Gamma(x)\Gamma(1 - x) = \pi/\sin\pi x$: with $y = 1 - x$
//! an exact double word, $L = \ln\Gamma(y)$ comes from the rows of `gamma.rs`
//! below 8, where $(y - 1)(y - 2) = x(x + 1)$ has exact factors, and from
//! Stirling's series above; $\sin\pi x$ from the reduction in half turns of
//! `reduction.rs` (`Angle::half_turns`). Then $\Gamma(x) = \pi e^{-L}/\sin\pi x$
//! and $\ln|\Gamma(x)| = \ln(\pi/|\sin\pi x|) - L$.
//!
//! $\ln|\Gamma(x)|$ for $-18 < x \le -1/2$ avoids the error of the sine: with
//! $x = r + f$, $r$ the nearest integer, the recurrence
//! $\ln|\Gamma(x)| = \ln\Gamma(1 + f) - \ln\left|\prod_{j=0}^{-r}(x + j)\right|$
//! has exact factors. Near the 32 zeros of $\ln|\Gamma|$ there (two in each
//! $(-n - 1, -n)$, $2 \le n \le 17$) the result is formed relative to the
//! zero: on $(-3, -2)$ as $(t - t_{l})(t - t_{r})R_{2}(t)$ with $t = x + 3$; from
//! $n = 3$ on, at the distance $d = e - q$ from the zero, $e = x - P = f$ the
//! distance to the nearer pole $P = r$ and $q$ that of the zero, as
//! $dS(d) - \ln(1 + d/q)$, $S$ smooth. Binary32 evaluates the same in binary64
//! single words. The proofs are in `gamma_reflection.md`.

use super::{
    Angle, Binary, Dekker, GAMMA, Gamma, LOGARITHM, Multiplier, NATURAL_LOGARITHM, Power,
    Reduction, SHIFT, Tables,
};

/// The sign bit of a binary64 word.
const SIGN: u64 = 0x8000_0000_0000_0000;

/// $-164$: above it $1 - x < 165$, $\ln\Gamma(1 - x) < 680$, and the fast
/// path holds.
const LIMIT: f64 = -164.0;

/// $-18$: above it $\ln|\Gamma|$ takes the recurrence, which has at most 19
/// factors.
const RECURRENCE: f64 = -18.0;

/// The low bits of the word of `SHIFT` plus $r$ are $2^{51} + r$: this word
/// less them is $1 - r$, the count of the factors of the recurrence.
const COUNT: u64 = 0x0008_0000_0000_0001;

/// $2^{52}$: from $-2^{52}$ down every binary64 value is an integer, and
/// subtracting it rounds an operand of $(-2^{52}, 0)$ to an integer, whose
/// parity is the low bit of the word.
const INTEGERS: f64 = f64::from_bits(0x4330_0000_0000_0000);

/// The ends of the rows of $(-3, -2)$, $t = x + 3 \in [3/16, 5/8)$.
const TWO_LOW: f64 = -2.8125;
const TWO_HIGH: f64 = -2.375;

/// $2^{-20}$: below it $\ln(1 + \rho)$ is its series to $\rho^4$.
const SMALL: f64 = f64::from_bits(0x3eb0_0000_0000_0000);

/// The reflection of the gamma kernels.
#[derive(Clone, Copy, Debug)]
pub struct Reflection;

impl Reflection {
    /// $\Gamma(x)$ or $\ln|\Gamma(x)|$ for $-164 < x \le -1/2$ inside the
    /// FMA-enabled dispatcher (`LIMIT` $= -164$).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn fast<M: Multiplier, const FUNCTION: u8>(x: f64) -> f64 {
        if FUNCTION == LOGARITHM && x > RECURRENCE {
            Self::recurrence::<M>(x)
        } else if x > LIMIT {
            let [(sine_high, sine_low), _] = Angle::half_turns::<M>(x).sine_cosine::<M>();
            if sine_high == 0.0 {
                return if FUNCTION == GAMMA {
                    f64::NAN
                } else {
                    f64::INFINITY
                };
            }
            // The sum of `sine_cosine` has |l| <= 0.000703|h|: renormalized by
            // Fast2Sum.
            let sum = sine_high + sine_low;
            let sine = (sum, (sine_high - sum) + sine_low);
            let (high, low) = Self::complement::<M>(x);
            if FUNCTION == GAMMA {
                let total = high + low;
                let power = Power::reduce_sum::<M>(-total, (total - high) - low);
                let scale = f64::from_bits(
                    power
                        .table
                        .wrapping_add((power.exponent << 52).cast_unsigned()),
                );
                let [pi, pi_low] = Tables::PI;
                let (numerator, numerator_error) = M::two_product(pi, scale);
                let numerator_low = M::mul_add(
                    numerator,
                    power.tail,
                    M::mul_add(pi_low, scale, numerator_error),
                );
                let quotient = numerator / sine.0;
                let remainder = M::exact_mul_add(-quotient, sine.0, numerator);
                quotient + (M::mul_add(-quotient, sine.1, remainder) + numerator_low) / sine.0
            } else {
                let (value, value_low) = Self::logarithm::<M>(sine, high, low);
                value + value_low
            }
        } else {
            Self::complete::<FUNCTION>(x)
        }
    }

    /// The binary64 value of the binary32 $\Gamma(x)$ or $\ln|\Gamma(x)|$ for
    /// $-2^{23} < x \le -1/2$ inside the FMA-enabled dispatcher.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn fast32<M: Multiplier, const FUNCTION: u8>(x: f64) -> f64 {
        if FUNCTION == LOGARITHM
            && x > RECURRENCE
            && let Some(value) = Self::zero32::<M>(x)
        {
            return value;
        }
        let [(sine_high, sine_low), _] = Angle::half_turns::<M>(x).sine_cosine::<M>();
        if sine_high == 0.0 {
            return if FUNCTION == GAMMA {
                f64::NAN
            } else {
                f64::INFINITY
            };
        }
        let sine = sine_high + sine_low;
        // 1 - x is exact, and so is (y - 1)(y - 2) = x(x + 1).
        let y = 1.0 - x;
        let logarithm = if y < 8.0 {
            x * (x + 1.0) * Gamma::row32::<M>(y)
        } else {
            Gamma::stirling32::<M>(y)
        };
        let [pi, _] = Tables::PI;
        if FUNCTION == GAMMA {
            // ln Gamma(y) >= 122 puts pi e^{-L}/|sin(pi x)| below 2^-151
            // (gamma_reflection.md), which rounds to zero in binary32.
            if logarithm < 122.0 {
                pi * Power::exponential_sum::<M>(-logarithm, 0.0) / sine
            } else {
                0.0_f64.copysign(sine)
            }
        } else {
            let (high, low) = Reduction::new::<M, NATURAL_LOGARITHM>((pi / sine.abs()).to_bits())
                .evaluate::<M, NATURAL_LOGARITHM>(-0.0);
            high + (low - logarithm)
        }
    }

    /// $\ln|\Gamma(x)|$ for $-18 < x \le -1/2$ (`gamma_reflection.md`): $+\infty$ at the
    /// poles; the rows of $(-3, -2)$ and the windows of the zeros; otherwise
    /// $\ln\Gamma(1 + f) - \ln|\prod_{j=0}^{-r}(x + j)|$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn recurrence<M: Multiplier>(x: f64) -> f64 {
        let shifted = x + SHIFT;
        let fraction = x - (shifted - SHIFT);
        if fraction == 0.0 {
            return f64::INFINITY;
        }
        if (TWO_LOW..TWO_HIGH).contains(&x) {
            return Self::two::<M>(x + 3.0);
        }
        let count = COUNT.wrapping_sub(shifted.to_bits() & 0x000f_ffff_ffff_ffff);
        let index = (count << 1).wrapping_sub(if fraction > 0.0 { 10 } else { 7 });
        if let Some(row) = Tables::GAMMA_ZEROS.get(usize::try_from(index).unwrap_or(usize::MAX))
            && (row[3]..=row[4]).contains(&fraction)
        {
            return Self::zero::<M>(fraction, row);
        }
        let (high, low) = Gamma::shifted::<M, false>(fraction, 0.0);
        // Each x + j is exact: a multiple of the ulp of x, below |x|.
        let mut factor = x;
        let mut product = x;
        let mut product_low = 0.0;
        for _ in 1..count {
            factor += 1.0;
            let (next, error) = M::two_product(product, factor);
            product_low = M::mul_add(product_low, factor, error);
            product = next;
        }
        // Fast2Sum: |product_low| <= 19u|product|.
        let sum = product + product_low;
        let sign = sum.to_bits() & SIGN;
        let sum_low = f64::from_bits((((product - sum) + product_low).to_bits()) ^ sign);
        let (logarithm, logarithm_low) =
            Reduction::new::<M, NATURAL_LOGARITHM>(sum.to_bits() ^ sign).extended_sum::<M>(sum_low);
        let (difference, error) = high.two_sum(-logarithm);
        difference + (error + (low - logarithm_low))
    }

    /// $\ln|\Gamma(t - 3)| = (t - t_{l})(t - t_{r})R_{2}(t)$ for
    /// $t \in [3/16, 5/8)$, from the rows of `GAMMA_TWO_ROWS`: $t$ is exact, and
    /// so is $t - t_{l,h}$ and $t - t_{r,h}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn two<M: Multiplier>(t: f64) -> f64 {
        let scaled = M::mul_add(32.0, t, -0.5);
        let shifted = scaled + SHIFT;
        let v = scaled - (shifted - SHIFT);
        let index = (shifted.to_bits() & 0x000f_ffff_ffff_ffff).wrapping_sub(0x0008_0000_0000_0006);
        let [
            a0,
            a0_low,
            a1,
            a1_low,
            a2,
            a2_low,
            a3,
            a4,
            a5,
            a6,
            a7,
            a8,
            a9,
            a10,
            a11,
            a12,
            a13,
        ] = Tables::GAMMA_TWO_ROWS
            .get(usize::try_from(index).unwrap_or(usize::MAX))
            .copied()
            .unwrap_or_default();
        let (square, square_error) = M::two_product(v, v);
        let fourth = square * square;
        let series = M::mul_add(
            fourth * fourth,
            M::mul_add(square, a13, M::mul_add(v, a12, a11)),
            M::mul_add(
                fourth,
                M::mul_add(square, M::mul_add(v, a10, a9), M::mul_add(v, a8, a7)),
                M::mul_add(square, M::mul_add(v, a6, a5), M::mul_add(v, a4, a3)),
            ),
        );
        let (linear, linear_error) = M::two_product(a1, v);
        let (quadratic, quadratic_error) = M::two_product(a2, square);
        let partial = a0 + linear;
        let ratio = partial + quadratic;
        let errors = (((a0 - partial) + linear) + ((partial - ratio) + quadratic))
            + (linear_error + quadratic_error);
        let small = M::mul_add(
            a2,
            square_error,
            M::mul_add(a2_low, square, M::mul_add(a1_low, v, a0_low)),
        );
        let ratio_low = M::mul_add(square * v, series, errors + small);
        let [l0, l1, l2, r0, r1, r2] = Tables::GAMMA_TWO;
        let (first, first_error) = (t - l0).two_sum(-l1);
        let first_low = first_error - l2;
        let (second, second_error) = (t - r0).two_sum(-r1);
        let second_low = second_error - r2;
        let (factor, factor_error) = M::two_product(first, second);
        let factor_low = M::mul_add(
            first,
            second_low,
            M::mul_add(first_low, second, factor_error),
        );
        let (product, product_error) = M::two_product(factor, ratio);
        product
            + M::mul_add(
                factor,
                ratio_low,
                M::mul_add(factor_low, ratio, product_error),
            )
    }

    /// $\ln|\Gamma(x)| = dS(d) - \ln(1 + \rho)$, $\rho = d/q$, $d = e - q$, in
    /// the window of a zero, from its row of `GAMMA_ZEROS`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn zero<M: Multiplier>(e: f64, row: &[f64; 18]) -> f64 {
        let [
            q,
            q_middle,
            q_low,
            _,
            _,
            s0,
            s0_low,
            s1,
            s1_low,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            s8,
            s9,
            s10,
        ] = *row;
        // e - q_h is exact (Sterbenz: e/q_h lies in [0.86, 1.16]).
        let (d, d_error) = (e - q).two_sum(-q_middle);
        let d_low = d_error - q_low;
        let rho = d / q;
        let rho_low = (M::exact_mul_add(-rho, q, d) + M::mul_add(-rho, q_middle, d_low)) / q;
        let (logarithm, logarithm_low) = if rho.abs() < SMALL {
            let tail = rho * rho * M::mul_add(rho, M::mul_add(rho, -0.25, Tables::THIRD), -0.5);
            (rho, rho_low + tail)
        } else {
            let sum = 1.0 + rho;
            Reduction::new::<M, NATURAL_LOGARITHM>(sum.to_bits())
                .extended_sum::<M>(((1.0 - sum) + rho) + rho_low)
        };
        let square = d * d;
        let fourth = square * square;
        let rest = M::mul_add(
            fourth,
            M::mul_add(
                fourth,
                s10,
                M::mul_add(square, M::mul_add(d, s9, s8), M::mul_add(d, s7, s6)),
            ),
            M::mul_add(square, M::mul_add(d, s5, s4), M::mul_add(d, s3, s2)),
        );
        let tail = d * rest;
        let linear = s1 + tail;
        let linear_low = ((s1 - linear) + tail) + s1_low;
        let (step, step_error) = M::two_product(d, linear);
        let step_low = M::mul_add(d, linear_low, M::mul_add(d_low, linear, step_error));
        let smooth = s0 + step;
        let smooth_low = ((s0 - smooth) + step) + (s0_low + step_low);
        let (product, product_error) = M::two_product(d, smooth);
        let product_low = M::mul_add(d, smooth_low, M::mul_add(d_low, smooth, product_error));
        // Fast2Sum: |dS(d)| < |ln(1 + rho)|.
        let difference = product - logarithm;
        difference + (((-logarithm - difference) + product) + (product_low - logarithm_low))
    }

    /// The binary64 value of the binary32 $\ln|\Gamma(x)|$ in the rows of
    /// $(-3, -2)$ and the windows of the zeros, in single words; `None`
    /// elsewhere and at the poles.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn zero32<M: Multiplier>(x: f64) -> Option<f64> {
        if (TWO_LOW..TWO_HIGH).contains(&x) {
            let t = x + 3.0;
            let scaled = M::mul_add(32.0, t, -0.5);
            let shifted = scaled + SHIFT;
            let v = scaled - (shifted - SHIFT);
            let index =
                (shifted.to_bits() & 0x000f_ffff_ffff_ffff).wrapping_sub(0x0008_0000_0000_0006);
            let [a0, _, a1, _, a2, _, a3, a4, a5, a6, a7, a8, a9, ..] = Tables::GAMMA_TWO_ROWS
                .get(usize::try_from(index).unwrap_or(usize::MAX))
                .copied()
                .unwrap_or_default();
            let square = v * v;
            let fourth = square * square;
            let ratio = M::mul_add(
                fourth * fourth,
                M::mul_add(v, a9, a8),
                M::mul_add(
                    fourth,
                    M::mul_add(square, M::mul_add(v, a7, a6), M::mul_add(v, a5, a4)),
                    M::mul_add(square, M::mul_add(v, a3, a2), M::mul_add(v, a1, a0)),
                ),
            );
            let [l0, l1, _, r0, r1, _] = Tables::GAMMA_TWO;
            return Some(((t - l0) - l1) * ((t - r0) - r1) * ratio);
        }
        let shifted = x + SHIFT;
        let e = x - (shifted - SHIFT);
        let count = COUNT.wrapping_sub(shifted.to_bits() & 0x000f_ffff_ffff_ffff);
        let index = (count << 1).wrapping_sub(if e > 0.0 { 10 } else { 7 });
        let [q, q_middle, _, lo, hi, s0, _, s1, _, s2, s3, s4, s5, ..] =
            *Tables::GAMMA_ZEROS.get(usize::try_from(index).unwrap_or(usize::MAX))?;
        if !(lo..=hi).contains(&e) {
            return None;
        }
        let d = (e - q) - q_middle;
        let smooth = M::mul_add(
            d,
            M::mul_add(
                d,
                M::mul_add(d, M::mul_add(d, M::mul_add(d, s5, s4), s3), s2),
                s1,
            ),
            s0,
        );
        Some(M::mul_add(d, smooth, -Reduction::ln_1p::<M>(d / q)))
    }

    /// $\ln\Gamma(1 - x)$ for $-2^{52} < x \le -1/2$ as an unevaluated sum.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn complement<M: Multiplier>(x: f64) -> (f64, f64) {
        let (y, y_low) = 1.0_f64.two_sum(-x);
        if y < 8.0 {
            // (y - 1)(y - 2) = x(x + 1) with x + 1 exact.
            let (ratio, ratio_low) = Gamma::row::<M, true>(y, y_low);
            let (factor, factor_error) = M::two_product(x, x + 1.0);
            let (product, product_error) = M::two_product(factor, ratio);
            (
                product,
                M::mul_add(
                    factor,
                    ratio_low,
                    M::mul_add(factor_error, ratio, product_error),
                ),
            )
        } else {
            Gamma::stirling::<M, true>(y, y_low)
        }
    }

    /// $\ln(\pi/|\sin\pi x|) - L$ for the double word of $\sin\pi x$ and
    /// $L = H + T$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn logarithm<M: Multiplier>((sine, sine_low): (f64, f64), high: f64, low: f64) -> (f64, f64) {
        let magnitude = sine.abs();
        let magnitude_low = f64::from_bits(sine_low.to_bits() ^ (sine.to_bits() & SIGN));
        let (quotient, quotient_low) = M::double_divide(
            Tables::PI.into(),
            (magnitude, magnitude_low),
            1.0 / magnitude,
        );
        let (logarithm, logarithm_low) = Reduction::new::<M, NATURAL_LOGARITHM>(quotient.to_bits())
            .extended_sum::<M>(quotient_low);
        let (difference, error) = logarithm.two_sum(-high);
        (difference, error + (logarithm_low - low))
    }

    /// $x \le -164$ with `Dekker`: $\ln|\Gamma(x)|$ as above, with $\sin\pi x$
    /// from the distance to the nearest integer; $\Gamma(x)$ as the exponential
    /// of it, signed, with `Power::exponential_wide`.
    #[cold]
    #[inline(never)]
    pub fn complete<const FUNCTION: u8>(x: f64) -> f64 {
        if x <= -INTEGERS {
            return if FUNCTION == GAMMA {
                f64::NAN
            } else {
                f64::INFINITY
            };
        }
        let shifted = x - INTEGERS;
        let fraction = x - (shifted + INTEGERS);
        if fraction == 0.0 {
            return if FUNCTION == GAMMA {
                f64::NAN
            } else {
                f64::INFINITY
            };
        }
        let [(sine_high, sine_low), _] =
            Angle::half_turns::<Dekker>(fraction).sine_cosine::<Dekker>();
        let parity = shifted.to_bits() << 63;
        let sum = sine_high + sine_low;
        let sine = (
            f64::from_bits(sum.to_bits() ^ parity),
            f64::from_bits(((sine_high - sum) + sine_low).to_bits() ^ parity),
        );
        let (high, low) = Self::complement::<Dekker>(x);
        let (logarithm, logarithm_low) = Self::logarithm::<Dekker>(sine, high, low);
        if FUNCTION == GAMMA {
            let (exp_high, exp_low) = logarithm.two_sum(logarithm_low);
            let magnitude = Power::exponential_wide::<Dekker>(exp_high, exp_low);
            f64::from_bits(magnitude.to_bits() | (sine.0.to_bits() & SIGN))
        } else {
            logarithm + logarithm_low
        }
    }
}
