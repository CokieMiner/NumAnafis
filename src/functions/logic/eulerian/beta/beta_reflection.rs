//! Euler's reflection and boundary paths of the real beta function
//! (`beta.rs`).
//!
//! Negative operands reduce to a positive beta by Euler's reflection
//! (DLMF 5.5.3), with $s = p + q$: for $p < 0 < q$,
//! $B(p, q) = \pi/(q\sin(\pi p)B(1 - p, s))$ if $s > 0$ and
//! $\sin(\pi s)B(q, 1 - s)/\sin(\pi p)$ if $s < 0$; for $p, q < 0$,
//! $B(p, q) = \pi\sin(\pi s)/(\sin(\pi p)\sin(\pi q)(1 - s)B(1 - p, 1 - q))$.
//! Each operand is split into its integer part and exact fractional part
//! before summing, so $\sin\pi(p + q) = (-1)^{r_{p} + r_{q}}\sin\pi(f_{p} + f_{q})$
//! with $|f_{p} + f_{q}| \le 2$. At a negative integer $-m$,
//! $B(-m, n) = (-1)^{n}B(n, m - n + 1)$ for integers $1 \le n \le m$, and NaN
//! otherwise. The proofs are in `beta_reflection.md`.

use super::{
    Angle, Beta, Binary, Gamma, Kernel, Multiplier, NATURAL_LOGARITHM, Power, Reduction, Rounding,
    SHIFT, Tables, Wide,
};

/// $2^{-960}$: below it $B(a, b)$ is $(a + b)/(ab)$ or $1/a$ within a relative
/// $2^{-905}$, and above it $p + q \ne 0$ stays normal (`>= 2^-1013`).
const TINY: f64 = f64::from_bits(0x03f0_0000_0000_0000);

/// $2^{996}$: below it Dekker's splitting $(2^{27} + 1)v$ is finite.
const BOUND: f64 = f64::from_bits(0x7e30_0000_0000_0000);

/// $2^{52}$: adding it to an integer below it in magnitude puts the parity
/// of that integer in the last bit.
const INTEGERS: f64 = f64::from_bits(0x4330_0000_0000_0000);

/// Binary32 overflow threshold $(2 - 2^{-24})\cdot 2^{127}$ and a wide safety
/// band around it (`~2^-28` relative).
const F32_OVERFLOW: f64 = f64::from_bits(0x47ef_ffff_f000_0000);
const F32_CLIFF: f64 = 1.0e30;

/// The sign bit.
const SIGN: u64 = 0x8000_0000_0000_0000;

/// Outlined fast reflection path for $-2^{51} < p \le -2^{-960}$ and
/// $2^{-960} \le |q| < 2^{51}$ with $p \le q$; `None` at negative-integer `p`.
#[derive(Clone, Copy, Debug)]
pub struct FastReflectedBeta;

impl Kernel for FastReflectedBeta {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = Option<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own outlined FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(p: f64, q: f64, (): ()) -> Option<f64> {
        let p_shifted = p + SHIFT;
        let p_fraction = p - (p_shifted - SHIFT);
        if p_fraction == 0.0 {
            return None;
        }
        let q_shifted = q + SHIFT;
        let q_fraction = q - (q_shifted - SHIFT);
        if q < 0.0 && q_fraction == 0.0 {
            return Some(f64::NAN);
        }
        let (fraction, fraction_low) = p_fraction.two_sum(q_fraction);
        let (sum, sum_low) = p.two_sum(q);
        // p + q is a nonpositive integer iff fraction_low == 0 and fraction in {-1, 0, 1}.
        if sum <= 0.0
            && fraction_low == 0.0
            && (fraction == 0.0 || fraction.abs().to_bits() == 0x3ff0_0000_0000_0000)
        {
            return Some(0.0);
        }
        let p_parity = p_shifted.to_bits() << 63;
        let q_parity = q_shifted.to_bits() << 63;
        Some(Beta::reflected_core::<M, false>(
            p,
            q,
            (sum, sum_low),
            p_fraction,
            q_fraction,
            (fraction, fraction_low),
            p_parity,
            q_parity,
        ))
    }
}

/// Cold binary64 $B(a, b)$: NaN, infinities, zeros, tiny operands, operands
/// from $2^{51}$ (negative) or $2^{996}$ (positive), and negative integers.
#[derive(Clone, Copy, Debug)]
pub struct CompleteBeta;

impl Kernel for CompleteBeta {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(a: f64, b: f64, (): ()) -> f64 {
        if a.is_nan() || b.is_nan() {
            return a + b;
        }
        let (p, q) = if a <= b { (a, b) } else { (b, a) };
        if p == f64::NEG_INFINITY || q == f64::INFINITY {
            return if p.is_infinite() || p.is_nan() {
                f64::NAN
            } else if p > 0.0 {
                0.0
            } else if p == 0.0 {
                f64::INFINITY.copysign(p)
            } else if Rounding::fract(p) == 0.0 {
                f64::NAN
            } else {
                // Non-integer p < 0 has p - trunc(p) in (-1, 0), where sin(pi(p - trunc(p))) < 0.
                f64::from_bits(f64::INFINITY.to_bits() | (SIGN ^ Beta::parity(Rounding::trunc(p))))
            };
        }
        if p == 0.0 || q == 0.0 {
            let (zero, other) = if p == 0.0 { (p, q) } else { (q, p) };
            return if other <= 0.0 && Rounding::fract(other) == 0.0 {
                f64::NAN
            } else {
                f64::INFINITY.copysign(zero)
            };
        }
        if p < 0.0 && Rounding::fract(p) == 0.0 {
            return if q > 0.0 && Rounding::fract(q) == 0.0 && q <= -p {
                let (difference, error) = (-p).two_sum(-q);
                let (rest, rest_error) = difference.two_sum(1.0);
                let (high, low) = Beta::sorted::<M>((q, 0.0), (rest, rest_error + error));
                let (sum, tail) = high.two_sum(low);
                let magnitude = Power::exponential_wide::<M>(sum, tail);
                f64::from_bits(magnitude.to_bits() | Beta::parity(q))
            } else {
                f64::NAN
            };
        }
        if q < 0.0 && Rounding::fract(q) == 0.0 {
            return f64::NAN;
        }
        if p.abs() < TINY || q.abs() < TINY {
            return Beta::tiny::<M>(p, q);
        }
        if p > 0.0 {
            return if p >= BOUND {
                0.0
            } else {
                let (high, low) = Beta::sorted::<M>((p, 0.0), (q, 0.0));
                let (sum, tail) = high.two_sum(low);
                Power::exponential_wide::<M>(sum, tail)
            };
        }
        Beta::reflected_cold::<M>(p, q)
    }
}

impl Beta {
    /// Binary32 $B(a, b)$ in binary64 single words for widened operands in
    /// $\pm[2^{-14}, 2^{14})$; `None` at negative-integer `p` or right on the
    /// binary32 overflow cliff.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    pub fn fast32<M: Multiplier>(ua: f64, ub: f64) -> Option<f32> {
        let (p, q) = if ua <= ub { (ua, ub) } else { (ub, ua) };
        if p > 0.0 {
            let logarithm = Self::positive32::<M>(p, q);
            return if logarithm <= -105.0 {
                Some(0.0)
            } else if logarithm >= 89.0 {
                Some(f32::INFINITY)
            } else {
                let value = Power::exponential32::<M>(logarithm);
                ((value - F32_OVERFLOW).abs() > F32_CLIFF).then_some(value as f32)
            };
        }
        let p_fraction = p - ((p + SHIFT) - SHIFT);
        if p_fraction == 0.0 {
            return None;
        }
        if q < 0.0 && q - ((q + SHIFT) - SHIFT) == 0.0 {
            return Some(f32::NAN);
        }
        let sum = p + q;
        if sum <= 0.0 && sum - ((sum + SHIFT) - SHIFT) == 0.0 {
            return Some(0.0);
        }
        // Keep `sum` inside `positive32`'s certified domain |u| >= 2^-14.
        if sum.abs() < f64::from_bits(0x3f10_0000_0000_0000) {
            return None;
        }
        let [log_pi, log_pi_low] = Tables::LOG_PI;
        let constant = log_pi + log_pi_low;
        let (sine_p, _) = Angle::half_turns::<M>(p).sine_cosine_binary32::<M>();
        let log_sine_p = Reduction::new::<M, NATURAL_LOGARITHM>(sine_p.abs().to_bits())
            .evaluate32::<M, NATURAL_LOGARITHM>();
        let one_minus_p = 1.0 - p;
        let (logarithm, sign) = if q > 0.0 {
            if sum > 0.0 {
                let (left, right) = if one_minus_p <= sum {
                    (one_minus_p, sum)
                } else {
                    (sum, one_minus_p)
                };
                let log_q = Reduction::new::<M, NATURAL_LOGARITHM>(q.to_bits())
                    .evaluate32::<M, NATURAL_LOGARITHM>();
                (
                    (constant - log_sine_p) - (log_q + Self::positive32::<M>(left, right)),
                    sine_p,
                )
            } else {
                let (sine_sum, _) = Angle::half_turns::<M>(sum).sine_cosine_binary32::<M>();
                let log_sine_sum = Reduction::new::<M, NATURAL_LOGARITHM>(sine_sum.abs().to_bits())
                    .evaluate32::<M, NATURAL_LOGARITHM>();
                let rest = 1.0 - sum;
                let (left, right) = if q <= rest { (q, rest) } else { (rest, q) };
                (
                    (log_sine_sum - log_sine_p) + Self::positive32::<M>(left, right),
                    sine_sum * sine_p,
                )
            }
        } else {
            let (sine_q, _) = Angle::half_turns::<M>(q).sine_cosine_binary32::<M>();
            let (sine_sum, _) = Angle::half_turns::<M>(sum).sine_cosine_binary32::<M>();
            let log_sine_q = Reduction::new::<M, NATURAL_LOGARITHM>(sine_q.abs().to_bits())
                .evaluate32::<M, NATURAL_LOGARITHM>();
            let log_sine_sum = Reduction::new::<M, NATURAL_LOGARITHM>(sine_sum.abs().to_bits())
                .evaluate32::<M, NATURAL_LOGARITHM>();
            let rest = 1.0 - sum;
            let one_minus_q = 1.0 - q;
            let (left, right) = if one_minus_p <= one_minus_q {
                (one_minus_p, one_minus_q)
            } else {
                (one_minus_q, one_minus_p)
            };
            let log_rest = Reduction::new::<M, NATURAL_LOGARITHM>(rest.to_bits())
                .evaluate32::<M, NATURAL_LOGARITHM>();
            (
                (constant + (log_sine_sum - (log_sine_p + log_sine_q)))
                    - (log_rest + Self::positive32::<M>(left, right)),
                sine_sum * sine_p * sine_q,
            )
        };
        if logarithm <= -105.0 {
            Some((0.0_f64.copysign(sign)) as f32)
        } else if logarithm >= 89.0 {
            Some(f32::INFINITY.copysign(sign as f32))
        } else {
            let value = Power::exponential32::<M>(logarithm);
            ((value - F32_OVERFLOW).abs() > F32_CLIFF).then_some(value.copysign(sign) as f32)
        }
    }

    /// Signed high word of $S = (-1)^{r}\sin\pi(f + f_{l})$ and the double-word
    /// $\ln|S|$ for $|f| \le 2$ and $|f_{l}| \le 2^{-44}$, with `parity` the
    /// sign bit of $(-1)^{r}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn sine_logarithm<M: Multiplier, const LOW: bool>(
        f: f64,
        f_low: f64,
        parity: u64,
    ) -> (f64, f64, f64) {
        let [(sine, sine_low), (cosine, cosine_low)] = Angle::half_turns::<M>(f).sine_cosine::<M>();
        let (high, low) = if LOW {
            let delta = M::scale_double(f_low, Tables::PI.into());
            let term = M::double_product(delta, (cosine, cosine_low));
            let (sum, err) = f64::double_sum((sine, sine_low), term);
            sum.fast_two_sum(err)
        } else {
            sine.fast_two_sum(sine_low)
        };
        let signed = f64::from_bits(high.to_bits() ^ parity);
        let (log, log_low) = Reduction::new::<M, NATURAL_LOGARITHM>(high.abs().to_bits())
            .extended_sum::<M>(f64::from_bits(low.to_bits() ^ (high.to_bits() & SIGN)));
        (signed, log, log_low)
    }

    /// The sign bit of $(-1)^{n}$ for an integer $n$: from $2^{53}$ on every
    /// binary64 integer is even; below $2^{52}$ the last bit of $|n| + 2^{52}$
    /// is the parity, and on $[2^{52}, 2^{53})$ the last bit of $|n|$.
    #[inline]
    pub fn parity(whole: f64) -> u64 {
        let magnitude = whole.abs();
        let odd = if magnitude < INTEGERS {
            (magnitude + INTEGERS).to_bits() & 1
        } else {
            magnitude.to_bits() & u64::from(magnitude < 2.0 * INTEGERS)
        };
        odd << 63
    }

    /// Cold reflection for non-integers $p < 0$ and $q > p$ outside the fast
    /// window, $|p|, |q| \ge 2^{-1021}$.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn reflected_cold<M: Multiplier>(p: f64, q: f64) -> f64 {
        let p_whole = Rounding::trunc(p);
        let p_fraction = p - p_whole;
        let p_parity = Self::parity(p_whole);
        let (q_fraction, q_parity) = if q.abs() < 2.0 * INTEGERS {
            let q_whole = Rounding::trunc(q);
            (q - q_whole, Self::parity(q_whole))
        } else {
            (0.0, 0)
        };
        let (fraction, fraction_low) = p_fraction.two_sum(q_fraction);
        let (sum, sum_low) = p.two_sum(q);
        if sum <= 0.0
            && fraction_low == 0.0
            && (fraction == 0.0 || fraction.abs().to_bits() == 0x3ff0_0000_0000_0000)
        {
            return 0.0;
        }
        Self::reflected_core::<M, true>(
            p,
            q,
            (sum, sum_low),
            p_fraction,
            q_fraction,
            (fraction, fraction_low),
            p_parity,
            q_parity,
        )
    }

    /// Shared Euler reflection log-assembly for both fast (`COLD = false`) and
    /// full-range (`COLD = true`) non-integer negative operands.
    #[expect(
        clippy::inline_always,
        clippy::too_many_arguments,
        reason = "Fast path stays inside the FMA dispatcher and shares the 3-branch reflection assembly"
    )]
    #[inline(always)]
    fn reflected_core<M: Multiplier, const COLD: bool>(
        p: f64,
        q: f64,
        (sum, sum_low): (f64, f64),
        p_fraction: f64,
        q_fraction: f64,
        (fraction, fraction_low): (f64, f64),
        p_parity: u64,
        q_parity: u64,
    ) -> f64 {
        let [log_pi, log_pi_low] = Tables::LOG_PI;
        let (left_sine, left_log, left_log_low) =
            Self::sine_logarithm::<M, false>(p_fraction, 0.0, p_parity);
        let one_minus_p = 1.0_f64.two_sum(-p);
        let (base_h, base_l, arg_a, arg_b, subtract_pos, sign) = if q > 0.0 {
            if sum > 0.0 {
                let (log_q, log_q_low) = if !COLD || q < BOUND {
                    Reduction::new::<M, NATURAL_LOGARITHM>(q.to_bits()).extended::<M>(-0.0)
                } else {
                    let (scaled, scaled_low) =
                        Reduction::new::<M, NATURAL_LOGARITHM>(q.scale(-64).to_bits())
                            .extended::<M>(-0.0);
                    let [two, two_low] = Tables::LN_2;
                    let (high_q, error_q) = scaled.two_sum(64.0 * two);
                    (high_q, error_q + M::mul_add(64.0, two_low, scaled_low))
                };
                let (head, head_err) = log_pi.two_sum(-left_log);
                let (base, base_err) = head.two_sum(-log_q);
                (
                    base,
                    base_err + (head_err + ((log_pi_low - left_log_low) - log_q_low)),
                    one_minus_p,
                    (sum, sum_low),
                    true,
                    left_sine,
                )
            } else {
                let (total_sine, total_log, total_log_low) =
                    Self::sine_logarithm::<M, true>(fraction, fraction_low, p_parity ^ q_parity);
                let (rest_h, rest_err) = 1.0_f64.two_sum(-sum);
                let rest = (rest_h, rest_err - sum_low);
                let (ratio, ratio_err) = total_log.two_sum(-left_log);
                (
                    ratio,
                    ratio_err + (total_log_low - left_log_low),
                    (q, 0.0),
                    rest,
                    false,
                    total_sine * left_sine,
                )
            }
        } else {
            let (right_sine, right_log, right_log_low) =
                Self::sine_logarithm::<M, false>(q_fraction, 0.0, q_parity);
            let (total_sine, total_log, total_log_low) =
                Self::sine_logarithm::<M, true>(fraction, fraction_low, p_parity ^ q_parity);
            let (rest_h, rest_err) = 1.0_f64.two_sum(-sum);
            let (fac, fac_low) = Reduction::new::<M, NATURAL_LOGARITHM>(rest_h.to_bits())
                .extended_sum::<M>(rest_err - sum_low);
            let one_minus_q = 1.0_f64.two_sum(-q);
            let (num, num_err) = log_pi.two_sum(total_log);
            let (sines, sines_err) = left_log.two_sum(right_log);
            let (den, den_err) = sines.two_sum(fac);
            let (base, base_err) = num.two_sum(-den);
            let num_tail = num_err + (log_pi_low + total_log_low);
            let den_tail = den_err + (sines_err + (left_log_low + right_log_low)) + fac_low;
            (
                base,
                base_err + (num_tail - den_tail),
                one_minus_p,
                one_minus_q,
                true,
                total_sine * left_sine * right_sine,
            )
        };
        let (u, v) = if arg_a.0 <= arg_b.0 {
            (arg_a, arg_b)
        } else {
            (arg_b, arg_a)
        };
        let (pos, pos_low) = if COLD {
            Self::sorted::<M>(u, v)
        } else {
            Self::positive::<M>(u, v)
        };
        let (signed_pos, signed_pos_low) = if subtract_pos {
            (-pos, -pos_low)
        } else {
            (pos, pos_low)
        };
        let (logarithm, err) = base_h.two_sum(signed_pos);
        let logarithm_low = err + (base_l + signed_pos_low);
        let (exp_high, exp_low) = logarithm.two_sum(logarithm_low);
        let magnitude = Power::exponential_wide::<M>(exp_high, exp_low);
        f64::from_bits(magnitude.to_bits() | (sign.to_bits() & SIGN))
    }

    /// $\ln B(u, v)$ for positive double words in either order, $u \le v$:
    /// `positive` below $v = 2^{996}$; from it on $\ln\Gamma(u) - u\ln v$ for
    /// $u < 2^{52}$, and $-2^{60}$ for larger $u$.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn sorted<M: Multiplier>(first: (f64, f64), second: (f64, f64)) -> (f64, f64) {
        let ((u, u_low), (v, v_low)) = if first.0 <= second.0 {
            (first, second)
        } else {
            (second, first)
        };
        if v < BOUND {
            return Self::positive::<M>((u, u_low), (v, v_low));
        }
        if u >= INTEGERS {
            return (f64::from_bits(0xc3b0_0000_0000_0000), 0.0);
        }
        let (gamma, gamma_low) = Gamma::lgamma::<M, true>(u, u_low);
        let (scaled, scaled_low) = Reduction::new::<M, NATURAL_LOGARITHM>(v.scale(-64).to_bits())
            .extended_sum::<M>(v_low.scale(-64));
        let [two, two_low] = Tables::LN_2;
        let (logarithm, logarithm_error) = scaled.two_sum(64.0 * two);
        let logarithm_low = logarithm_error + M::mul_add(64.0, two_low, scaled_low);
        let (product, product_low) = M::double_product((u, u_low), (logarithm, logarithm_low));
        let (high, high_error) = gamma.two_sum(-product);
        (high, high_error + (gamma_low - product_low))
    }

    /// $B(a, b)$ where a nonzero operand is below $2^{-960}$ in magnitude and
    /// neither is a nonpositive integer: $1/a$ when $|b| \ge 2^{-60}$, and
    /// $(a + b)/(ab)$ via `Wide` when both lie below $2^{-60}$.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn tiny<M: Multiplier>(p: f64, q: f64) -> f64 {
        let (small, other) = if p.abs() < q.abs() { (p, q) } else { (q, p) };
        if other.abs() >= f64::from_bits(0x3c30_0000_0000_0000) {
            return 1.0 / small;
        }
        let (left, right) = (Wide::new((small, 0.0), 0), Wide::new((other, 0.0), 0));
        let sum = left.plus(right);
        if sum.high() == 0.0 {
            0.0
        } else {
            sum.over::<M>(left.times::<M>(right)).round()
        }
    }
}
