//! 256-bit `Quad` cold paths and `FixedPower` large-parameter frontier for
//! real $H_{\nu}(x)$ (`hermite_cold.md`).

use super::{
    Binary, FixedPower, Gamma, HermiteSaddle, Kernel, Multiplier, NATURAL_LOGARITHM, Power, Quad,
    Reduction, Rounding, Tables, Wide,
};

/// 256-bit $\sqrt{\pi}$ (`exp = 0`, certified in `hermite.py`).
const SQRT_PI_QUAD: Quad = Quad::from_parts(false, 0, Tables::HERMITE_SQRT_PI_QUAD);

/// $2^{-140}$: below this $|\nu|$, $c_{0} = 1$ and $c_{1} = \nu\sqrt{\pi}$ to
/// $> 139$ bits without shifting $\nu$ against $32$.
const TINY_NU_QUAD: f64 = f64::from_bits(0x3730_0000_0000_0000);

/// $2^{24}$: above this $p$, negative-degree saddle log prefactors use
/// `FixedPower` to avoid cancellation in $t_{0}^{2} + p\ln(t_{0}/p)$.
const TWO_POW_24: f64 = f64::from_bits(0x4170_0000_0000_0000);

/// Cold 256-bit `Quad` and `FixedPower` helpers for `hermite`.
#[derive(Clone, Copy, Debug)]
pub struct HermiteCold;

impl HermiteCold {
    /// Nonnegative integer $H_{n}(y)$ ($n \le 512$, $y > 0$) by exact-operand
    /// three-term recurrence in 256-bit `Quad`, signed by `neg`.
    #[cold]
    #[inline(never)]
    pub fn integer_quad(y: f64, n: u32, neg: bool) -> f64 {
        let two_y = Quad::from_f64(y).scale(1);
        let mut h0 = Quad::ONE;
        let mut h1 = two_y;
        for k in 1..n {
            let two_k = Quad::from_u64(u64::from(2 * k));
            let next = two_y.mul(h1).add(two_k.mul(h0).negated());
            h0 = h1;
            h1 = next;
        }
        let signed = if neg { h1.negated() } else { h1 };
        signed.round()
    }
}

/// Positive non-integer $H_{\nu}(x)$ ($x > 0$, $0 < \nu \le 512$) via
/// unnormalized 256-bit `Quad` saddle-point base and upward recurrence.
#[derive(Clone, Copy, Debug)]
pub struct PosUpwardQuad;

impl Kernel for PosUpwardQuad {
    type First = f64;
    type Second = f64;
    type Third = u32;
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu: f64, m: u32) -> f64 {
        let alpha_q = Quad::from_f64(nu).add(Quad::from_u64(u64::from(m)).negated());
        let shift = 32_u32;
        let q = Quad::from_u64(u64::from(shift)).add(alpha_q.negated());
        let (mut h_curr, mut h_prev, c_wide) =
            QuadSaddleUnnorm::evaluate_cold(Quad::from_f64(x), q, ());
        let two_x = Quad::from_f64(x).scale(1);
        for step in 0..(shift + m) {
            let mu = Quad::from_u64(u64::from(step)).add(q.negated());
            let h_next = two_x.mul(h_curr).add(mu.scale(1).mul(h_prev).negated());
            h_prev = h_curr;
            h_curr = h_next;
        }
        h_curr.to_wide().times::<M>(c_wide).round()
    }
}

/// Positive non-integer $H_{\nu}(x)$ ($0 < \nu \le 320$, finite nonzero $x$)
/// via 256-bit `Quad` Kummer $M(a, b, z)$ series and unnormalized origin recurrence.
#[derive(Clone, Copy, Debug)]
pub struct Pos1f1Quad;

impl Kernel for Pos1f1Quad {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::inline_always,
        reason = "0 < nu <= 320 implies ceil(nu) lies in [1, 320]; stays in cold FMA dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu: f64, (): ()) -> f64 {
        let nu_q = Quad::from_f64(nu);
        let (c0_q, c1_q, c_wide) = if nu < TINY_NU_QUAD {
            (Quad::ONE, nu_q.mul(SQRT_PI_QUAD), Wide::new((1.0, 0.0), 0))
        } else {
            let m = Rounding::ceil(nu) as u32;
            let alpha_q = nu_q.add(Quad::from_u64(u64::from(m)).negated());
            let shift = 32_u32;
            let q = Quad::from_u64(u64::from(shift)).add(alpha_q.negated());
            let (mut h_curr, mut h_prev, c_w) = QuadSaddleUnnorm::evaluate_cold(Quad::ZERO, q, ());
            for step in 0..(shift + m) {
                let mu = Quad::from_u64(u64::from(step)).add(q.negated());
                let h_next = mu.scale(1).mul(h_prev).negated();
                h_prev = h_curr;
                h_curr = h_next;
            }
            (h_curr, nu_q.scale(1).mul(h_prev), c_w)
        };
        let x_q = Quad::from_f64(x);
        let z_q = x_q.mul(x_q);
        let a1 = nu_q.scale(-1).negated();
        let a2 = Quad::ONE.add(nu_q.negated()).scale(-1);
        let (s1, p1_exp) = quad_1f1(a1, Quad::ONE.scale(-1), z_q, nu * 0.5);
        let (s2, p2_exp) = quad_1f1(a2, Quad::from_u64(3).scale(-1), z_q, nu * 0.5);
        let e_term = c0_q.mul(s1);
        let o_term = c1_q.mul(x_q).mul(s2);
        let tot = e_term.add(o_term);
        let e_peak = if c0_q.is_zero() {
            i64::MIN >> 2
        } else {
            c0_q.exponent() + p1_exp
        };
        let o_peak = if c1_q.is_zero() {
            i64::MIN >> 2
        } else {
            c1_q.exponent() + x_q.exponent() + p2_exp
        };
        let peak_exp = e_peak.max(o_peak);
        let cancel = if tot.is_zero() {
            256
        } else {
            peak_exp - tot.exponent()
        };
        let res = tot.to_wide().times::<M>(c_wide);
        if res.exponent() > 1024 {
            if cancel < 225 {
                f64::INFINITY.copysign(res.high())
            } else {
                f64::NAN
            }
        } else if cancel <= 195 {
            res.round()
        } else {
            f64::NAN
        }
    }
}

/// Negative degree $H_{-p}(x)$ for large parameters ($p \ge 16$ with
/// $|x| \ge 2^{200}$ or $p \ge 2^{24}$), resolving cancellation in
/// $t_{0}^{2} + p\ln(t_{0}/p)$ through `FixedPower` and `Quad`.
#[derive(Clone, Copy, Debug)]
pub struct NegSaddleHuge;

impl Kernel for NegSaddleHuge {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, p: f64, (): ()) -> f64 {
        if x >= 0.0 {
            return 0.0;
        }
        let y = -x;
        if p < TWO_POW_24 {
            return f64::INFINITY;
        }
        let y_q = Quad::from_f64(y);
        let p_q = Quad::from_f64(p);
        let t0 = y_q.add(y_q.mul(y_q).add(p_q.scale(1)).sqrt()).scale(-1);
        let two_t0_exp = 2 * t0.exponent();
        if two_t0_exp > p_q.exponent() + 10 {
            return f64::INFINITY;
        }
        if two_t0_exp < p_q.exponent() + 2 {
            return 0.0;
        }
        let phi = {
            let h0 = t0.round();
            let h0_q = Quad::from_f64(h0);
            let delta = t0.add(h0_q.negated()).mul(h0_q.recip());
            let mut rem = t0.mul(t0).add(p_q.mul(quad_ln_1p_tiny(delta)));
            let mut fp = FixedPower::new();
            fp.base((h0, 0.0), (0.0, 0.0), 0, &[(p, 0.0)]);
            fp.base((p, 0.0), (0.0, 0.0), 0, &[(-p, 0.0)]);
            for _ in 0..5 {
                if rem.is_zero() {
                    break;
                }
                let exp = rem.exponent();
                let unit = rem.scale(-exp).round();
                fp.term(unit, 0.0, exp);
                rem = rem.add(Quad::from_f64(unit).scale(exp).negated());
            }
            fp.real_exponent_wide::<M>()
        };
        let phi_hi = phi.round();
        if phi_hi > 750.0 {
            return f64::INFINITY;
        }
        if phi_hi < -790.0 {
            return 0.0;
        }
        let n_q = t0.mul(t0).scale(1).add(p_q);
        let (ln_r_hi, ln_r_lo) = wide_ln::<M>(p_q.mul(n_q.recip()).to_wide());
        let (mu_hi, mu_lo) = Gamma::correction::<M>(p, 0.0);
        let base_corr = f64::double_difference((0.5 * ln_r_hi, 0.5 * ln_r_lo), (mu_hi, mu_lo));
        let ln_corr = if n_q.exponent() >= 70 {
            (0.0, 0.0)
        } else {
            let trap = saddle_trap_frontier::<M>(t0.to_wide(), p, n_q.to_wide());
            let (lt_hi, lt_lo) =
                Reduction::new::<M, NATURAL_LOGARITHM>(trap.0.to_bits()).extended_sum::<M>(trap.1);
            f64::double_difference((lt_hi, lt_lo), Tables::LOG_ROOT_TWO_PI.into())
        };
        let (corr_hi, corr_lo) = f64::double_sum(base_corr, ln_corr);
        let (tot_hi, tot_lo) = f64::double_sum(phi.pair(0), corr_hi.two_sum(corr_lo));
        let (sum_hi, sum_lo) = tot_hi.two_sum(tot_lo);
        Power::exponential_wide::<M>(sum_hi, sum_lo)
    }
}

/// Unnormalized 256-bit `Quad` saddle-point pair $(H_{-q}(x)/C, H_{-q-1}(x)/C)$
/// and `Wide` scalar $C = t_{0}^{q} e^{t_{0}^{2} - q} \sigma / \Gamma(q)$ for
/// $q \in (32, 34)$ and $x \ge 0$, dispatched once via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
struct QuadSaddleUnnorm;

impl Kernel for QuadSaddleUnnorm {
    type First = Quad;
    type Second = Quad;
    type Third = ();
    type Output = (Quad, Quad, Wide);

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: Quad, q: Quad, (): ()) -> (Quad, Quad, Wide) {
        let t0 = if x.is_zero() {
            q.scale(-1).sqrt()
        } else {
            q.mul(x.add(x.mul(x).add(q.scale(1)).sqrt()).recip())
        };
        let t0_sq = t0.mul(t0);
        let n_q = t0_sq.scale(1).add(q);
        let sig = n_q.sqrt().recip();
        let step = sig.scale(-3);
        let mut j0 = Quad::ONE;
        let mut j1 = Quad::ONE;
        for neg_dir in [false, true] {
            let ds = if neg_dir { step.negated() } else { step };
            let mut s = Quad::ZERO;
            for _ in 1..2048 {
                s = s.add(ds);
                let (em1, em1_sub) = quad_expm1_sub(s);
                let psi = t0_sq.mul(em1.mul(em1)).add(q.mul(em1_sub)).negated();
                if psi.round() < -180.0 {
                    break;
                }
                let e0 = psi.exp();
                j0 = j0.add(e0);
                j1 = j1.add(e0.mul(em1.add(Quad::ONE)));
            }
        }
        let u0 = j0.scale(-3);
        let u1 = j1.scale(-3).mul(t0).mul(q.recip());
        let t0_w = t0.to_wide();
        let q_w = q.to_wide();
        let n_w = n_q.to_wide();
        let t0_sq_pair = t0_w.times::<M>(t0_w).pair(0);
        let (q_hi, q_lo) = q_w.pair(0);
        let q_ln_rat = M::double_product_norm((q_hi, q_lo), wide_ln::<M>(t0_w.over::<M>(q_w)));
        let (ln_qn_hi, ln_qn_lo) = wide_ln::<M>(q_w.over::<M>(n_w));
        let (mu_hi, mu_lo) = Gamma::correction::<M>(q_hi, q_lo);
        let s1 = f64::double_sum(t0_sq_pair, q_ln_rat);
        let s2 = f64::double_difference(
            (0.5 * ln_qn_hi, 0.5 * ln_qn_lo),
            Tables::LOG_ROOT_TWO_PI.into(),
        );
        let s3 = f64::double_difference(s2, (mu_hi, mu_lo));
        let (ln_c_hi, ln_c_lo) = f64::double_sum(s1.0.two_sum(s1.1), s3.0.two_sum(s3.1));
        let (c_hi, c_lo) = ln_c_hi.two_sum(ln_c_lo);
        let c_wide = Power::wide_exp::<M>(c_hi, c_lo);
        (u0, u1, c_wide)
    }
}

/// 256-bit `Quad` pair $(e^{s} - 1, e^{s} - 1 - s)$ without cancellation near 0.
fn quad_expm1_sub(s: Quad) -> (Quad, Quad) {
    if s.is_zero() {
        return (Quad::ZERO, Quad::ZERO);
    }
    if s.exponent() < -2 {
        let mut acc = Quad::ONE;
        let mut fact = Quad::ONE;
        for j in (3..=44_u64).rev() {
            fact = fact.mul(Quad::from_u64(j));
            acc = acc.mul(s).add(fact);
        }
        let em1_sub = s.mul(s).mul(acc).mul(fact.scale(1).recip());
        (s.add(em1_sub), em1_sub)
    } else {
        let e_s = s.exp();
        let em1 = e_s.add(Quad::ONE.negated());
        let em1_sub = em1.add(s.negated());
        (em1, em1_sub)
    }
}

/// 256-bit `Quad` $\ln(1 + \delta)$ for $|\delta| \le 2^{-52}$ (5 terms give $< 2^{-260}$).
fn quad_ln_1p_tiny(delta: Quad) -> Quad {
    if delta.is_zero() {
        return Quad::ZERO;
    }
    let mut sum = delta;
    let mut pow = delta;
    for k in 2..=5_u64 {
        pow = pow.mul(delta);
        let term = pow.mul(Quad::from_u64(k).recip());
        sum = sum.add(if k & 1 == 0 { term.negated() } else { term });
    }
    sum
}

/// 256-bit `Quad` Kummer $M(a, b, z)$ returning `(sum, peak_exponent)`.
fn quad_1f1(a: Quad, b: Quad, z: Quad, min_k: f64) -> (Quad, i64) {
    let mut sum = Quad::ONE;
    let mut term = Quad::ONE;
    let mut peak_exp = 0_i64;
    let mut a_k = a;
    let mut b_k = b;
    let stop_k = min_k.max(z.round()) + 2.0;
    for k in 0..3000_u32 {
        let den = b_k.mul(Quad::from_u64(u64::from(k + 1)));
        term = term.mul(a_k).mul(z).mul(den.recip());
        if !term.is_zero() {
            sum = sum.add(term);
            if term.exponent() > peak_exp {
                peak_exp = term.exponent();
            }
        }
        a_k = a_k.add(Quad::ONE);
        b_k = b_k.add(Quad::ONE);
        if f64::from(k) > stop_k && (term.is_zero() || term.exponent() < peak_exp - 260) {
            break;
        }
    }
    (sum, peak_exp)
}

/// Double-word trapezoidal sum for $2^{24} \le N < 2^{70}$ in the
/// large-parameter frontier (always $|s| < 2^{-8}$).
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn saddle_trap_frontier<M: Multiplier>(t0: Wide, p: f64, n_w: Wide) -> (f64, f64) {
    let parity = n_w.exponent() & 1;
    let half = n_w.exponent() >> 1;
    let (nh, nl) = n_w.pair(-n_w.exponent() + parity);
    let sig_w = Wide::new(M::double_reciprocal(M::double_sqrt((nh, nl))), -half);
    let t0_sq = t0.times::<M>(t0);
    let p_w = Wide::new((p, 0.0), 0);
    let h = 0.3125_f64;
    let mut sum = (1.0_f64, 0.0_f64);
    for sign in [1.0_f64, -1.0_f64] {
        for k in 1..256_u32 {
            let u = sign * f64::from(k) * h;
            let s_w = sig_w.times::<M>(Wide::new((u, 0.0), 0));
            let s_hi = s_w.round();
            let poly = HermiteSaddle::expm1_sub_poly::<M>(s_hi);
            let coeff = Wide::new(0.5_f64.fast_two_sum(s_hi * poly), 0);
            let em1_sub = s_w.times::<M>(s_w).times::<M>(coeff);
            let em1 = s_w.plus(em1_sub);
            let psi_w = t0_sq
                .times::<M>(em1)
                .times::<M>(em1)
                .plus(p_w.times::<M>(em1_sub))
                .negated();
            let (psi_hi, psi_lo) = psi_w.pair(0);
            if !psi_hi.is_finite() || psi_hi < -56.0 {
                break;
            }
            let term = Power::reduce_sum::<M>(psi_hi, psi_lo).pair();
            let (sh, sl) = f64::double_sum(sum, term);
            sum = sh.two_sum(sl);
        }
    }
    let (hi, lo) = M::scale_double(h, sum);
    hi.two_sum(lo)
}

/// $\ln(w)$ as a normalized double word for positive `Wide` $w = (h + l)2^{e}$.
#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::inline_always,
    reason = "Wide exponents of finite Hermite intermediates have |e| < 2^20; stays in FMA dispatcher"
)]
#[inline(always)]
fn wide_ln<M: Multiplier>(w: Wide) -> (f64, f64) {
    let (h, l) = w.pair(-w.exponent());
    let lm = Reduction::new::<M, NATURAL_LOGARITHM>(h.to_bits()).extended_sum::<M>(l);
    let exp_ln2 = M::scale_double(w.exponent() as f64, Tables::LN_2.into());
    let (high, low) = f64::double_sum(exp_ln2, lm);
    high.two_sum(low)
}
