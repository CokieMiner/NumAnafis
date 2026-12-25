//! 256-bit `Quad` Riemann-integral evaluator and far-negative first-derivative
//! resolver for real $\zeta^{(n)}(x)$ on $x \le -1$.
//!
//! Invoked only on the cold zero-cancellation fallback ($x \le -1$,
//! $1 \le n \le 600$) when double-word evaluation cancels below its separation
//! threshold, and for near-zero far-negative inputs ($n = 1$,
//! $-2^{53} < x \le -270$).
//!
//! Uses the negative-half-plane integral obtained from the reflection formula
//! (DLMF 25.4.2) and Mellin integral (DLMF 25.5.1), differentiated $n$ times:
//!
//! $$
//! \zeta^{(n)}(x) = 2(-1)^{n}\operatorname{Im}\Bigl[e^{i\pi x/2}
//! \int_{-\infty}^{\infty}\frac{(t - i\pi/2)^{n}\thinspace e^{(1 - x)t}}{e^{2\pi e^{t}} - 1}\thinspace dt\Bigr].
//! $$
//!
//! The proof is in `zeta_deriv_quad.md`; `zeta_deriv.py` certifies the
//! 256-bit constants and the trapezoidal aliasing bound on the certified
//! domain $D$ there.

use super::{
    Kernel, Multiplier, NATURAL_LOGARITHM, Power, Quad, Reduction, Rounding, Tables, ZetaDeriv,
};

/// Maximum negative real order supported by the `Quad` Riemann integral.
pub const QUAD_MAX_ORDER: u64 = 600;

/// Sign bit of a binary64 word.
const SIGN: u64 = 0x8000_0000_0000_0000;

impl ZetaDeriv {
    /// Per-tier envelope-separation gate in bits: accept only when the
    /// value exponent is at least `env_exp - quad_separation_bits(order)`.
    pub const fn quad_separation_bits(order: u64) -> i64 {
        match order {
            1..=35 => 48,
            36..=100 | 201..=300 => 49,
            101..=200 => 52,
            301..=400 => 36,
            401..=500 => 41,
            _ => 54,
        }
    }
}

/// Evaluate $\zeta^{(n)}(x)$ in 256-bit `Quad` for real $x \le -1$ and
/// $1 \le n \le 600$ via the trapezoidal rule on Riemann's integral.
///
/// Returns `(value, env_exp)` where `env_exp` is the binary exponent of
/// the sum-absolute trap envelope
/// $E_{\text{Quad}} = 2h\sum_{k} (\lvert\operatorname{Re}T_{k}\rvert + \lvert\operatorname{Im}T_{k}\rvert)$
/// over kept terms $T_{k}$.
#[derive(Clone, Copy, Debug)]
pub struct QuadRiemann;

impl Kernel for QuadRiemann {
    type First = f64;
    type Second = u64;
    type Third = ();
    type Output = (Quad, i64);

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, order: u64, (): ()) -> (Quad, i64) {
        let pi_half = Quad::PI.scale(-1);
        let two_pi = Quad::PI.scale(1);

        let (h_shift, h_f64): (i32, f64) = if order <= 35 {
            (-4, 1.0 / 16.0)
        } else if order <= 200 {
            (-5, 1.0 / 32.0)
        } else {
            (-6, 1.0 / 64.0)
        };
        let h_quad = Quad::ONE.scale(i64::from(h_shift));

        let w_f64 = 1.0 - x;
        let w_quad = Quad::ONE.add(Quad::from_f64(-x));
        let n_f64 = f64::from(u32::try_from(order).unwrap_or(0));

        // Locate peak and support [k_lo, k_hi] where log|integrand| >= peak - 195.
        let (k_lo, k_hi, cutoff) = bracket_support::<M>(x, w_f64, n_f64, h_f64);

        let step_exp = h_quad.exp();
        let step_weight_exp = w_quad.mul(h_quad).exp();
        let mut cur_exp = Quad::ZERO;
        let mut cur_weight = Quad::ZERO;

        let mut sum_re = Quad::ZERO;
        let mut sum_im = Quad::ZERO;
        let mut env_acc = Quad::ZERO;
        let mut since_anchor = 64_u32;

        for k in k_lo..=k_hi {
            let t_f64 = f64::from(k) * h_f64;
            if approx_log_mag::<M>(t_f64, w_f64, n_f64) < cutoff - 5.0 {
                since_anchor = 64;
                continue;
            }
            let t_quad = Quad::from_f64(t_f64);
            if since_anchor >= 64 {
                cur_exp = t_quad.exp();
                cur_weight = w_quad.mul(t_quad).exp();
                since_anchor = 0;
            } else {
                cur_exp = cur_exp.mul(step_exp);
                cur_weight = cur_weight.mul(step_weight_exp);
                since_anchor += 1;
            }
            let u = two_pi.mul(cur_exp);
            let den = quad_expm1(u);
            let weight = cur_weight.mul(den.recip());
            let (pr, pi) = quad_complex_pow((t_quad, pi_half.negated()), order);
            let tr = pr.mul(weight);
            let ti = pi.mul(weight);
            env_acc = env_acc.add(tr.abs()).add(ti.abs());
            sum_re = sum_re.add(tr);
            sum_im = sum_im.add(ti);
        }

        // Exact half-turn angle reduction of x/2 = m + f, |f| <= 1/2.
        let half = 0.5 * x;
        let m = Rounding::round(half);
        let f = half - m;
        let (mut sin_q, mut cos_q) = Quad::from_f64(f).sin_cos_pi();
        if Rounding::fract(0.5 * m) != 0.0 {
            sin_q = sin_q.negated();
            cos_q = cos_q.negated();
        }
        // Im[ e^{i*pi*x/2} * (sum_re + i*sum_im) ] = sin(pi*x/2)*sum_re + cos(pi*x/2)*sum_im.
        let im_part = sin_q.mul(sum_re).add(cos_q.mul(sum_im));
        // Multiply by 2 * (-1)^n * h.
        let mut total = im_part.mul(h_quad).scale(1);
        if order & 1 != 0 {
            total = total.negated();
        }
        let env_exp = if env_acc.is_zero() {
            i64::MIN
        } else {
            env_acc.exponent() + i64::from(h_shift) + 1
        };
        (total, env_exp)
    }
}

/// Resolve real $\zeta'(x)$ for $-2^{53} < x \le -270$ in 256-bit `Quad`
/// when the double-word bracket $\frac{\pi}{2}\cos\frac{\pi x}{2} - A(x)\sin\frac{\pi x}{2}$
/// cancels. Returns certified signed infinity, a finite value if $G(x)\cdot\text{bracket}$
/// stays in range, or `NaN` if unseparated past $2^{-205}$.
#[derive(Clone, Copy, Debug)]
pub struct QuadFarNegFirst;

impl Kernel for QuadFarNegFirst {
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
        let pi_half = Quad::PI.scale(-1);
        let ln_two_pi = Quad::from_parts(false, 0, Tables::ZETA_DERIV_QUAD_CONSTS[2]);

        let w_val = Quad::ONE.add(Quad::from_f64(-x));
        let inv_w = w_val.recip();
        let inv_w2 = inv_w.mul(inv_w);

        // psi(w) = ln(w) - 1/(2w) - sum_{m=1}^{12} (B_{2m}/(2m)) w^{-2m}
        // For w >= 271, 12 Bernoulli terms leave remainder < 2^-260;
        // |zeta'(w)/zeta(w)| < 2^-270.
        let mut psi = w_val.ln().add(inv_w.scale(-1).negated());
        let mut pw = inv_w2;
        for &[b_hi, b_lo] in &Tables::ZETA_DERIV_BERNOULLI_DIGAMMA {
            let coeff = Quad::from_f64(b_hi).add(Quad::from_f64(b_lo));
            psi = psi.add(coeff.mul(pw).negated());
            pw = pw.mul(inv_w2);
        }
        let a_val = psi.add(ln_two_pi.negated());

        let half = 0.5 * x;
        let whole = Rounding::round(half);
        let frac = half - whole;
        let (mut sin_q, mut cos_q) = Quad::from_f64(frac).sin_cos_pi();
        if Rounding::fract(0.5 * whole) != 0.0 {
            sin_q = sin_q.negated();
            cos_q = cos_q.negated();
        }
        let bracket = pi_half.mul(cos_q).add(a_val.mul(sin_q).negated());
        if bracket.is_zero() || bracket.exponent() < -205 {
            return f64::NAN;
        }
        // Check log2(G(x)) + bracket.exponent() for overflow (for x <= -270, log2 G >= 1079).
        let w_f = 1.0 - x;
        let (ln_w_hi, ln_w_lo) =
            Reduction::new::<M, NATURAL_LOGARITHM>(w_f.to_bits()).extended::<M>(-0.0);
        let stirling_lead = M::mul_add(w_f - 0.5, ln_w_hi + ln_w_lo, -w_f);
        let approx_lg_g =
            M::mul_add(x, Tables::LOG_TWO_PI[0], stirling_lead) * Tables::ZETA_DERIV_INV_LN_2;
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "Only comparing order of magnitude against 1040"
        )]
        let est_exp = approx_lg_g + (bracket.exponent() as f64);
        if est_exp > 1040.0 {
            let neg = bracket.round().is_sign_negative();
            return f64::from_bits(f64::INFINITY.to_bits() | if neg { SIGN } else { 0 });
        }
        // Rare finite cancellation right on a zero of zeta'(x) in (-305, -270]:
        // compute G(x) in Quad via Stirling and multiply by bracket!
        let ln_pi = ln_two_pi.add(Quad::LN_2.negated());
        let mut lg = w_val
            .add(Quad::ONE.scale(-1).negated())
            .mul(w_val.ln())
            .add(w_val.negated())
            .add(ln_two_pi.scale(-1));
        let mut p_st = inv_w;
        for (idx, &[b_hi, b_lo]) in Tables::ZETA_DERIV_BERNOULLI_DIGAMMA.iter().enumerate() {
            let denom = u64::try_from(2 * idx + 1).unwrap_or(1);
            let coeff = Quad::from_f64(b_hi)
                .add(Quad::from_f64(b_lo))
                .mul(Quad::from_u64(denom).recip());
            lg = lg.add(coeff.mul(p_st));
            p_st = p_st.mul(inv_w2);
        }
        let ln_g = lg
            .add(Quad::from_f64(x).mul(ln_two_pi))
            .add(ln_pi.negated());
        ln_g.exp().mul(bracket).round()
    }
}

/// Locate the support $[k_{\text{lo}}, k_{\text{hi}}]$ enclosing both the
/// negative-$t$ peak and the positive-$t$ peak where the integrand exceeds
/// $e^{-195}$ of its global peak.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn bracket_support<M: Multiplier>(x: f64, w_f64: f64, n_f64: f64, h_f64: f64) -> (i32, i32, f64) {
    let mut peak = f64::NEG_INFINITY;
    let mut best_t = 0.0_f64;
    for step in -1600_i32..=32_i32 {
        let t_val = f64::from(step) * 0.25;
        let lm = approx_log_mag::<M>(t_val, w_f64, n_f64);
        if lm > peak {
            peak = lm;
            best_t = t_val;
        }
    }
    let neg_peak = -n_f64 / (-x).max(1.0);
    if neg_peak < -350.0 {
        let lm = approx_log_mag::<M>(neg_peak, w_f64, n_f64);
        if lm > peak {
            peak = lm;
            best_t = neg_peak;
        }
    }
    let cutoff = peak - 195.0;
    // Leftmost active grid point across both peaks.
    let mut left_t = best_t.min(neg_peak);
    for step in -1600_i32..=32_i32 {
        let t_val = f64::from(step) * 0.25;
        if approx_log_mag::<M>(t_val, w_f64, n_f64) > cutoff {
            left_t = left_t.min(t_val);
            break;
        }
    }
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "left_t / h_f64 lies well inside i32 for x in [-270, -1], order <= 600"
    )]
    let mut k_lo = (left_t / h_f64) as i32;
    while k_lo > -200_000 && approx_log_mag::<M>(f64::from(k_lo) * h_f64, w_f64, n_f64) > cutoff {
        k_lo -= 16;
    }
    // Rightmost active grid point scanned inward from t = +7.5 so a valley near t = 0
    // never truncates the positive-t peak.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "7.5 / h_f64 <= 480 fits cleanly in i32"
    )]
    let mut k_hi = (7.5 / h_f64) as i32;
    while k_hi > k_lo && approx_log_mag::<M>(f64::from(k_hi) * h_f64, w_f64, n_f64) < cutoff {
        k_hi -= 16;
    }
    k_hi += 16;
    (k_lo, k_hi, cutoff)
}

/// Rough binary64 estimate of $\ln|(t - i\pi/2)^{n} e^{wt} / (e^{2\pi e^{t}} - 1)|$
/// used only to bracket the quadrature support in `QuadRiemann`.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn approx_log_mag<M: Multiplier>(t_val: f64, w_val: f64, n_val: f64) -> f64 {
    if t_val > 7.5 {
        return f64::NEG_INFINITY;
    }
    let pi2 = Tables::HALF_PI[0];
    let r2 = M::mul_add(t_val, t_val, pi2 * pi2);
    let (r2_hi, r2_lo) = Reduction::new::<M, NATURAL_LOGARITHM>(r2.to_bits()).extended::<M>(-0.0);
    let lead = M::mul_add(0.5 * n_val, r2_hi + r2_lo, w_val * t_val);
    let exp_arg = Tables::TWO_PI_TRIPLE[0] * Power::exponential_wide::<M>(t_val, 0.0);
    if exp_arg > 700.0 {
        lead - exp_arg
    } else {
        let denom = if exp_arg < 1.0e-6 {
            exp_arg
        } else {
            Power::exponential_wide::<M>(exp_arg, 0.0) - 1.0
        };
        let (d_hi, d_lo) =
            Reduction::new::<M, NATURAL_LOGARITHM>(denom.to_bits()).extended::<M>(-0.0);
        lead - (d_hi + d_lo)
    }
}

/// 256-bit `Quad` $e^{x} - 1$ without cancellation near zero.
fn quad_expm1(x: Quad) -> Quad {
    if !x.is_zero() && x.exponent() < -2 {
        let mut sum = x;
        let mut term = x;
        for j in 2_u64..=36 {
            term = term.mul(x).mul(Quad::from_u64(j).recip());
            sum = sum.add(term);
            if !term.is_zero() && term.exponent() < sum.exponent() - 265 {
                break;
            }
        }
        return sum;
    }
    x.exp().add(Quad::ONE.negated())
}

/// Complex integer power $(a + ib)^{p}$ in 256-bit `Quad` by binary exponentiation.
fn quad_complex_pow((mut ar, mut ai): (Quad, Quad), mut p: u64) -> (Quad, Quad) {
    let (mut rr, mut ri) = (Quad::ONE, Quad::ZERO);
    while p != 0 {
        if p & 1 != 0 {
            let nr = rr.mul(ar).add(ri.mul(ai).negated());
            let ni = rr.mul(ai).add(ri.mul(ar));
            (rr, ri) = (nr, ni);
        }
        p >>= 1;
        if p != 0 {
            let nr = ar.mul(ar).add(ai.mul(ai).negated());
            let ni = ar.mul(ai).scale(1);
            (ar, ai) = (nr, ni);
        }
    }
    (rr, ri)
}
