//! The beta function $B(a, b) = \Gamma(a)\Gamma(b)/\Gamma(a + b)$ of real
//! operands.
//!
//! Binary64 forms $L = \ln|B(a, b)|$ as a double word and returns $\pm e^{L}$
//! (`Power::exponential_wide`). For positive double words $u \le v$ and
//! $w = u + v$:
//!
//! - $v < 8$: $\ln\Gamma(u) + \ln\Gamma(v) - \ln\Gamma(w)$, from
//!   `Gamma::lgamma`;
//! - $u < 8 \le v$: $\ln\Gamma(u)$ plus the difference of Stirling's series
//!   $\ln\Gamma(v) - \ln\Gamma(w) = -(v - 1/2)\ln(1 + u/v) - u(\ln w - 1) + \mu(v) - \mu(w)$;
//! - $u \ge 8$: $\ln\sqrt{2\pi} - \frac{1}{2}\ln w - (u - 1/2)\ln(1 + v/u) - (v - 1/2)\ln(1 + u/v) + \mu(u) + \mu(v) - \mu(w)$
//!   (DLMF 5.11.1, 5.12.1),
//!
//! where the large terms share one sign. Negative operands and the cold
//! boundaries reduce in `beta_reflection.rs`. Binary32 evaluates the same
//! formulas in binary64 single words on $\pm[2^{-14}, 2^{14})$, and rounds the
//! binary64 value once elsewhere. The proofs are in `beta.md`, and `beta.py`
//! certifies the constants and the error sums.

use super::{Binary, Gamma, Kernel, Multiplier, NATURAL_LOGARITHM, Power, Reduction, Tables};

/// 8: from it Stirling's series.
const STIRLING: f64 = 8.0;

/// $2^{-960}$: below it $B(a, b)$ is $(a + b)/(ab)$ or $1/a$ within a relative
/// $2^{-905}$, and above it $p + q \ne 0$ stays normal (`>= 2^-1013`).
const TINY: f64 = f64::from_bits(0x03f0_0000_0000_0000);

/// $2^{996}$: below it Dekker's splitting $(2^{27} + 1)v$ is finite.
const BOUND: f64 = f64::from_bits(0x7e30_0000_0000_0000);

/// $2^{51}$: below it `SHIFT` rounds to the nearest integer.
const HALVES: f64 = f64::from_bits(0x4320_0000_0000_0000);

/// The binary32 fast-path word window $[2^{-14}, 2^{14})$, where sums and
/// complements of widened binary32 values are exact in binary64.
const NARROW_MIN: u32 = 0x3880_0000;
const NARROW_SPAN: u32 = 0x4680_0000 - NARROW_MIN;

/// The beta function of one native format.
pub trait BetaFunction: Sized {
    /// $B(a, b) = \Gamma(a)\Gamma(b)/\Gamma(a + b)$, symmetric: $\pm\infty$
    /// at a signed zero beside a value that is not a nonpositive integer, NaN
    /// at two such poles; at a negative integer $-m$ finite only beside an
    /// integer $1 \le n \le m$ and NaN otherwise; $+0$ where $a + b$ is a
    /// nonpositive integer. With $b = +\infty$: $+0$ for $a > 0$, the
    /// infinity of the sign of $\Gamma(a)$ for $a < 0$ (NaN at the
    /// integers); NaN at $-\infty$ and at two infinities.
    fn beta(self, other: Self) -> Self;
}

impl BetaFunction for f32 {
    #[inline]
    fn beta(self, other: Self) -> Self {
        Binary32Beta::evaluate(self, other, ())
    }
}

impl BetaFunction for f64 {
    #[inline]
    fn beta(self, other: Self) -> Self {
        Binary64Beta::evaluate(self, other, ())
    }
}

/// Binary32 $B(a, b)$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Beta;

impl Kernel for Binary32Beta {
    type First = f32;
    type Second = f32;
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(a: f32, b: f32, (): ()) -> f32 {
        if (a.to_bits() & 0x7fff_ffff).wrapping_sub(NARROW_MIN) < NARROW_SPAN
            && (b.to_bits() & 0x7fff_ffff).wrapping_sub(NARROW_MIN) < NARROW_SPAN
            && let Some(value) = Beta::fast32::<M>(f64::from(a), f64::from(b))
        {
            return value;
        }
        Binary64Beta::run::<M>(f64::from(a), f64::from(b), ()) as f32
    }
}

/// Binary64 $B(a, b)$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Beta;

impl Kernel for Binary64Beta {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(a: f64, b: f64, (): ()) -> f64 {
        let (p, q) = if a <= b { (a, b) } else { (b, a) };
        if p >= TINY && q < BOUND {
            let (high, low) = Beta::positive::<M>((p, 0.0), (q, 0.0));
            let (sum, tail) = high.two_sum(low);
            Power::exponential_wide::<M>(sum, tail)
        } else if p > -HALVES && p <= -TINY && q.abs() >= TINY && q < HALVES {
            Beta::fast_reflected::<M>(p, q)
        } else {
            Beta::complete(a, b)
        }
    }
}

/// The steps of the beta kernel.
#[derive(Clone, Copy, Debug)]
pub struct Beta;

impl Beta {
    /// $\ln B(u, v)$ for positive double words $u \le v < 2^{996}$, as an
    /// unevaluated sum (the module documentation).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn positive<M: Multiplier>((u, u_low): (f64, f64), (v, v_low): (f64, f64)) -> (f64, f64) {
        let (sum, sum_error) = u.two_sum(v);
        let rest = sum_error + (u_low + v_low);
        // Fast2Sum: |rest| <= 2^-51 sum.
        let w = sum + rest;
        let w_low = (sum - w) + rest;
        if v < STIRLING {
            let (first, first_low) = Gamma::lgamma::<M, true>(u, u_low);
            let (second, second_low) = Gamma::lgamma::<M, true>(v, v_low);
            let (third, third_low) = Gamma::lgamma::<M, true>(w, w_low);
            let (head, head_error) = first.two_sum(second);
            let (high, error) = head.two_sum(-third);
            (
                high,
                error + (head_error + ((first_low + second_low) - third_low)),
            )
        } else if u < STIRLING {
            let (first, first_low) = Gamma::lgamma::<M, true>(u, u_low);
            let (second, second_low) = Self::difference::<M>((u, u_low), (v, v_low), (w, w_low));
            let (high, error) = first.two_sum(second);
            (high, error + (first_low + second_low))
        } else {
            Self::symmetric::<M>((u, u_low), (v, v_low), (w, w_low))
        }
    }

    /// $\ln\Gamma(v) - \ln\Gamma(w)$ for $v \ge 8$ and $w = v + u$:
    /// $-(v - 1/2)\ln(1 + u/v) - u(\ln w - 1) + \mu(v) - \mu(w)$, whose first
    /// two terms are negative and exceed the third.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn difference<M: Multiplier>(
        (u, u_low): (f64, f64),
        (v, v_low): (f64, f64),
        (w, w_low): (f64, f64),
    ) -> (f64, f64) {
        let (first, first_low) =
            Self::weighted::<M>((v, v_low), Self::growth::<M>((u, u_low), (v, v_low)));
        let (logarithm, logarithm_low) =
            Reduction::new::<M, NATURAL_LOGARITHM>(w.to_bits()).extended_sum::<M>(w_low);
        let reduced = logarithm - 1.0;
        let (second, second_error) = M::two_product(u, reduced);
        let second_low = M::mul_add(u, logarithm_low, M::mul_add(u_low, reduced, second_error));
        let (near, near_low) = Gamma::correction::<M>(v, v_low);
        let (far, far_low) = Gamma::correction::<M>(w, w_low);
        let (gap, gap_error) = near.two_sum(-far);
        let (sum, sum_error) = first.two_sum(second);
        let high = gap - sum;
        (
            high,
            ((-sum - high) + gap)
                + ((gap_error + (near_low - far_low)) - (sum_error + (first_low + second_low))),
        )
    }

    /// $\ln B(u, v)$ for $8 \le u \le v$ by Stirling's series: the three
    /// logarithmic terms are negative and exceed
    /// $\ln\sqrt{2\pi} + \mu(u) + \mu(v) - \mu(w) < 0.95$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn symmetric<M: Multiplier>(
        (u, u_low): (f64, f64),
        (v, v_low): (f64, f64),
        (w, w_low): (f64, f64),
    ) -> (f64, f64) {
        let (first, first_low) =
            Self::weighted::<M>((u, u_low), Self::growth::<M>((v, v_low), (u, u_low)));
        let (second, second_low) =
            Self::weighted::<M>((v, v_low), Self::growth::<M>((u, u_low), (v, v_low)));
        let (logarithm, logarithm_low) =
            Reduction::new::<M, NATURAL_LOGARITHM>(w.to_bits()).extended_sum::<M>(w_low);
        let (head, head_error) = first.two_sum(second);
        let (negative, negative_error) = head.two_sum(0.5 * logarithm);
        let negative_low =
            negative_error + (head_error + M::mul_add(0.5, logarithm_low, first_low + second_low));
        let (left, left_low) = Gamma::correction::<M>(u, u_low);
        let (right, right_low) = Gamma::correction::<M>(v, v_low);
        let (far, far_low) = Gamma::correction::<M>(w, w_low);
        let (pair, pair_error) = left.two_sum(right);
        let (corrections, corrections_error) = pair.two_sum(-far);
        let [constant, constant_low] = Tables::LOG_ROOT_TWO_PI;
        let (positive, positive_err) = constant.fast_two_sum(corrections);
        let positive_low = positive_err
            + (constant_low
                + ((corrections_error + pair_error) + ((left_low + right_low) - far_low)));
        let high = positive - negative;
        (
            high,
            ((-negative - high) + positive) + (positive_low - negative_low),
        )
    }

    /// $(x - 1/2)g$ for $x \ge 8$ and the double word $g$, with $x - 1/2$ by
    /// `Fast2Sum`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn weighted<M: Multiplier>(
        (x, x_low): (f64, f64),
        (growth, growth_low): (f64, f64),
    ) -> (f64, f64) {
        let (half, half_err) = x.fast_two_sum(-0.5);
        M::double_product((half, half_err + x_low), (growth, growth_low))
    }

    /// $\ln(1 + n/d)$ for positive double words: the quotient of the high
    /// words corrected by its exact remainder; below $2^{-29}$ the cubic
    /// series $\rho - \rho^2/2 + \rho^3/3$ keeps the low word, and from
    /// $2^{-29}$ on $1 + n/d$ by `TwoSum` enters the extended logarithm of
    /// `log_reduction.rs`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn growth<M: Multiplier>(
        (numerator, numerator_low): (f64, f64),
        (denominator, denominator_low): (f64, f64),
    ) -> (f64, f64) {
        let ratio = numerator / denominator;
        let ratio_low = (M::exact_mul_add(-ratio, denominator, numerator)
            + M::mul_add(-ratio, denominator_low, numerator_low))
            / denominator;
        if ratio < f64::from_bits(0x3e20_0000_0000_0000) {
            let square = ratio * ratio;
            let tail = M::mul_add(square, M::mul_add(ratio, Tables::THIRD, -0.5), ratio_low);
            return ratio.fast_two_sum(tail);
        }
        let (sum, sum_error) = 1.0_f64.two_sum(ratio);
        Reduction::new::<M, NATURAL_LOGARITHM>(sum.to_bits())
            .extended_sum::<M>(sum_error + ratio_low)
    }

    /// $\ln B(u, v)$ in binary64 single words for exact positive
    /// $2^{-14} \le u \le v \le 2^{15}$, where $w = u + v$ is exact.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn positive32<M: Multiplier>(u: f64, v: f64) -> f64 {
        let w = u + v;
        if v < STIRLING {
            return (Gamma::lgamma32::<M>(u) + Gamma::lgamma32::<M>(v)) - Gamma::lgamma32::<M>(w);
        }
        let log_w = Reduction::new::<M, NATURAL_LOGARITHM>(w.to_bits())
            .evaluate32::<M, NATURAL_LOGARITHM>();
        if u < STIRLING {
            let main = M::mul_add(
                -(v - 0.5),
                Reduction::ln_1p32::<M>(u / v),
                M::mul_add(-u, log_w - 1.0, Gamma::lgamma32::<M>(u)),
            );
            main + (Gamma::correction32::<M>(v) - Gamma::correction32::<M>(w))
        } else {
            let [constant, _] = Tables::LOG_ROOT_TWO_PI;
            let logs = M::mul_add(
                u - 0.5,
                Reduction::ln_1p32::<M>(v / u),
                M::mul_add(v - 0.5, Reduction::ln_1p32::<M>(u / v), 0.5 * log_w),
            );
            let corrections = (Gamma::correction32::<M>(u) + Gamma::correction32::<M>(v))
                - Gamma::correction32::<M>(w);
            (constant + corrections) - logs
        }
    }
}
