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
    Dekker, Multiplier, NATURAL_LOGARITHM, Power, Quad, Reduction, Rounding, Tables, ZetaDeriv,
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

    /// Evaluate $\zeta^{(n)}(x)$ in 256-bit `Quad` for real $x \le -1$ and
    /// $1 \le n \le 600$ via the trapezoidal rule on Riemann's integral.
    ///
    /// Returns `(value, env_exp)` where `env_exp` is the binary exponent of
    /// the sum-absolute trap envelope
    /// $E_{\text{Quad}} = 2h\sum_{k} (\lvert\operatorname{Re}T_{k}\rvert + \lvert\operatorname{Im}T_{k}\rvert)$
    /// over kept terms $T_{k}$.
    #[cold]
    #[inline(never)]
    pub fn quad_riemann(x: f64, order: u64) -> (Quad, i64) {
        let pi_half = quad_const(0, 0);
        let two_pi = quad_const(0, 2);
        let ln2 = quad_const(1, -1);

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
        let (k_lo, k_hi, cutoff) = bracket_support(x, w_f64, n_f64, h_f64);

        let step_exp = quad_exp(h_quad, ln2);
        let step_weight_exp = quad_exp(w_quad.mul(h_quad), ln2);
        let mut cur_exp = Quad::ZERO;
        let mut cur_weight = Quad::ZERO;

        let mut sum_re = Quad::ZERO;
        let mut sum_im = Quad::ZERO;
        let mut env_acc = Quad::ZERO;
        let mut since_anchor = 64_u32;

        for k in k_lo..=k_hi {
            let t_f64 = f64::from(k) * h_f64;
            if approx_log_mag(t_f64, w_f64, n_f64) < cutoff - 5.0 {
                since_anchor = 64;
                continue;
            }
            let t_quad = Quad::from_f64(t_f64);
            if since_anchor >= 64 {
                cur_exp = quad_exp(t_quad, ln2);
                cur_weight = quad_exp(w_quad.mul(t_quad), ln2);
                since_anchor = 0;
            } else {
                cur_exp = cur_exp.mul(step_exp);
                cur_weight = cur_weight.mul(step_weight_exp);
                since_anchor += 1;
            }
            let u = two_pi.mul(cur_exp);
            let den = quad_expm1(u, ln2);
            let weight = cur_weight.mul(den.recip());
            let (pr, pi) = quad_complex_pow((t_quad, pi_half.negated()), order);
            let tr = pr.mul(weight);
            let ti = pi.mul(weight);
            env_acc = env_acc.add(quad_abs(tr)).add(quad_abs(ti));
            sum_re = sum_re.add(tr);
            sum_im = sum_im.add(ti);
        }

        // Exact half-turn angle reduction of x/2 = m + f, |f| <= 1/2.
        let half = 0.5 * x;
        let m = Rounding::round(half);
        let f = half - m;
        let (mut sin_q, mut cos_q) = quad_sin_cos_half_turn(f, pi_half);
        if Self::is_odd_int(m) {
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

    /// Resolve real $\zeta'(x)$ for $-2^{53} < x \le -270$ in 256-bit `Quad`
    /// when the double-word bracket $\frac{\pi}{2}\cos\frac{\pi x}{2} - A(x)\sin\frac{\pi x}{2}$
    /// cancels. Returns certified signed infinity, a finite value if $G(x)\cdot\text{bracket}$
    /// stays in range, or `NaN` if unseparated past $2^{-205}$.
    #[cold]
    #[inline(never)]
    pub fn quad_far_neg_first(x: f64) -> f64 {
        let pi_half = quad_const(0, 0);
        let ln2 = quad_const(1, -1);
        let ln_two_pi = quad_const(2, 0);

        let w_val = Quad::ONE.add(Quad::from_f64(-x));
        let inv_w = w_val.recip();
        let inv_w2 = inv_w.mul(inv_w);

        // psi(w) = ln(w) - 1/(2w) - sum_{m=1}^{12} (B_{2m}/(2m)) w^{-2m}
        // For w >= 271, 12 Bernoulli terms leave remainder < 2^-260;
        // |zeta'(w)/zeta(w)| < 2^-270.
        let mut psi = quad_ln(w_val, ln2).add(inv_w.scale(-1).negated());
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
        let (mut sin_q, mut cos_q) = quad_sin_cos_half_turn(frac, pi_half);
        if Self::is_odd_int(whole) {
            sin_q = sin_q.negated();
            cos_q = cos_q.negated();
        }
        let bracket = pi_half.mul(cos_q).add(a_val.mul(sin_q).negated());
        if bracket.is_zero() || bracket.exponent() < -205 {
            return f64::NAN;
        }
        // Check log2(G(x)) + bracket.exponent() for overflow (for x <= -270, log2 G >= 1079).
        let w_f = 1.0 - x;
        let stirling_lead = Dekker::mul_add(w_f - 0.5, approx_ln(w_f), -w_f);
        let approx_lg_g =
            Dekker::mul_add(x, Tables::LOG_TWO_PI[0], stirling_lead) * Tables::ZETA_DERIV_INV_LN_2;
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
        let ln_pi = ln_two_pi.add(ln2.negated());
        let mut lg = w_val
            .add(Quad::ONE.scale(-1).negated())
            .mul(quad_ln(w_val, ln2))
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
        quad_exp(ln_g, ln2).mul(bracket).round()
    }
}

/// Absolute value of a `Quad` (via the sign of its binary64 rounding, which
/// preserves the sign bit of every nonzero value, including signed zero
/// results for tiny exponents).
fn quad_abs(v: Quad) -> Quad {
    if v.is_zero() || !v.round().is_sign_negative() {
        v
    } else {
        v.negated()
    }
}

/// Locate the support $[k_{\text{lo}}, k_{\text{hi}}]$ enclosing both the
/// negative-$t$ peak and the positive-$t$ peak where the integrand exceeds
/// $e^{-195}$ of its global peak.
fn bracket_support(x: f64, w_f64: f64, n_f64: f64, h_f64: f64) -> (i32, i32, f64) {
    let mut peak = f64::NEG_INFINITY;
    let mut best_t = 0.0_f64;
    for step in -1600_i32..=32_i32 {
        let t_val = f64::from(step) * 0.25;
        let lm = approx_log_mag(t_val, w_f64, n_f64);
        if lm > peak {
            peak = lm;
            best_t = t_val;
        }
    }
    let neg_peak = -n_f64 / (-x).max(1.0);
    if neg_peak < -350.0 {
        let lm = approx_log_mag(neg_peak, w_f64, n_f64);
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
        if approx_log_mag(t_val, w_f64, n_f64) > cutoff {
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
    while k_lo > -200_000 && approx_log_mag(f64::from(k_lo) * h_f64, w_f64, n_f64) > cutoff {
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
    while k_hi > k_lo && approx_log_mag(f64::from(k_hi) * h_f64, w_f64, n_f64) < cutoff {
        k_hi -= 16;
    }
    k_hi += 16;
    (k_lo, k_hi, cutoff)
}

/// Reconstruct a 256-bit `Quad` constant from `Tables::ZETA_DERIV_QUAD_CONSTS`.
fn quad_const(index: usize, exp: i64) -> Quad {
    let [w0, w1, w2, w3] = Tables::ZETA_DERIV_QUAD_CONSTS
        .get(index)
        .copied()
        .unwrap_or([0; 4]);
    Quad::from_u64(w0)
        .scale(exp - 63)
        .add(Quad::from_u64(w1).scale(exp - 127))
        .add(Quad::from_u64(w2).scale(exp - 191))
        .add(Quad::from_u64(w3).scale(exp - 255))
}

/// Rough binary64 estimate of $\ln|(t - i\pi/2)^{n} e^{wt} / (e^{2\pi e^{t}} - 1)|$
/// used only to bracket the quadrature support in `riemann`.
fn approx_log_mag(t_val: f64, w_val: f64, n_val: f64) -> f64 {
    if t_val > 7.5 {
        return f64::NEG_INFINITY;
    }
    let pi2 = Tables::HALF_PI[0];
    let r2 = Dekker::mul_add(t_val, t_val, pi2 * pi2);
    let lead = Dekker::mul_add(0.5 * n_val, approx_ln(r2), w_val * t_val);
    let exp_arg = Tables::TWO_PI_TRIPLE[0] * Power::exponential_wide::<Dekker>(t_val, 0.0);
    if exp_arg > 700.0 {
        lead - exp_arg
    } else if exp_arg < 1.0e-6 {
        lead - approx_ln(exp_arg)
    } else {
        lead - approx_ln(Power::exponential_wide::<Dekker>(exp_arg, 0.0) - 1.0)
    }
}

/// Fast binary64 natural logarithm helper for positive normal `v` (support bracketing only).
fn approx_ln(v: f64) -> f64 {
    if v <= 0.0 || !v.is_finite() {
        return f64::NEG_INFINITY;
    }
    let (hi, lo) =
        Reduction::new::<Dekker, NATURAL_LOGARITHM>(v.to_bits()).extended::<Dekker>(-0.0);
    hi + lo
}

/// 256-bit `Quad` exponential $e^{x}$ via $x = k\ln 2 + 16r$ ($|r| < 0.022$, 28 Taylor terms).
fn quad_exp(x: Quad, ln2: Quad) -> Quad {
    let xf = x.round();
    let k_f = Rounding::round(xf * Tables::ZETA_DERIV_INV_LN_2);
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Exponents encountered in Quad Riemann/Stirling stay well inside i64"
    )]
    let k = k_f as i64;
    let r = x.add(Quad::from_f64(k_f).mul(ln2).negated()).scale(-4);
    let mut sum = Quad::ONE;
    let mut term = Quad::ONE;
    for j in 1_u64..=28 {
        term = term.mul(r).mul(Quad::from_u64(j).recip());
        sum = sum.add(term);
        if !term.is_zero() && term.exponent() < -265 {
            break;
        }
    }
    for _ in 0..4 {
        sum = sum.mul(sum);
    }
    sum.scale(k)
}

/// 256-bit `Quad` $e^{x} - 1$ without cancellation near zero.
fn quad_expm1(x: Quad, ln2: Quad) -> Quad {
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
    quad_exp(x, ln2).add(Quad::ONE.negated())
}

/// 256-bit `Quad` natural logarithm of a positive `Quad` via $2\operatorname{atanh}((m - 1)/(m + 1))$.
fn quad_ln(a: Quad, ln2: Quad) -> Quad {
    let exp = a.exponent() + 1;
    let m = a.unit_fraction();
    // m in [1/2, 1), v = (1 - m)/(1 + m) in (0, 1/3], v^2 <= 1/9.
    let num = Quad::ONE.add(m.negated());
    let den = Quad::ONE.add(m);
    let v = num.mul(den.recip());
    let v2 = v.mul(v);
    let mut sum = v;
    let mut pow = v;
    for k in 1_u64..=86 {
        pow = pow.mul(v2);
        let term = pow.mul(Quad::from_u64(2 * k + 1).recip());
        sum = sum.add(term);
        if !term.is_zero() && term.exponent() < sum.exponent() - 265 {
            break;
        }
    }
    let ln_m = sum.scale(1).negated();
    let exp_q = if exp < 0 {
        Quad::from_u64(exp.unsigned_abs()).negated()
    } else {
        Quad::from_u64(exp.cast_unsigned())
    };
    exp_q.mul(ln2).add(ln_m)
}

/// 256-bit `Quad` $(\sin(\pi f), \cos(\pi f))$ for $|f| \le 1/2$.
fn quad_sin_cos_half_turn(f: f64, pi_half: Quad) -> (Quad, Quad) {
    let pi = pi_half.scale(1);
    let neg = f < 0.0;
    let af = f.abs();
    let (reduced, swap) = if af > 0.25 {
        (0.5 - af, true)
    } else {
        (af, false)
    };
    let u = Quad::from_f64(reduced).mul(pi);
    let u2 = u.mul(u);
    let (mut s_acc, mut s_term) = (u, u);
    let (mut c_acc, mut c_term) = (Quad::ONE, Quad::ONE);
    for k in 1_u64..=28 {
        let two_k = 2 * k;
        c_term = c_term
            .mul(u2)
            .mul(Quad::from_u64((two_k - 1) * two_k).recip())
            .negated();
        s_term = s_term
            .mul(u2)
            .mul(Quad::from_u64(two_k * (two_k + 1)).recip())
            .negated();
        c_acc = c_acc.add(c_term);
        s_acc = s_acc.add(s_term);
    }
    let (s_out, c_out) = if swap { (c_acc, s_acc) } else { (s_acc, c_acc) };
    (if neg { s_out.negated() } else { s_out }, c_out)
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
