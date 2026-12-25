//! 256-bit `Quad` cold paths for real $P_{\nu}^{\mu}(x)$ (`legendre_quad.md`).
//!
//! All helpers operate on `Quad` (integer arithmetic) so only one cold path is emitted.

use super::{Arcsine, Quad, Rounding};

/// Cold 256-bit `Quad` kernels for `assoc_legendre`.
#[derive(Clone, Copy, Debug)]
pub struct LegendreQuad;

impl LegendreQuad {
    /// Integer $P_{n}^{m}(x)$ ($0 \le |m| \le n \le 512$, $|x| < 1$) by exact
    /// 256-bit upward degree recurrence.
    #[cold]
    #[inline(never)]
    pub fn integer_quad(x: f64, n: u32, m: i32) -> f64 {
        let (k, qf) = (m.unsigned_abs(), |v: u32| Quad::from_u64(u64::from(v)));
        let x_q = Quad::from_f64(x);
        let omx2 = Quad::ONE.add(x_q.negated()).mul(Quad::ONE.add(x_q));
        let mut pk = omx2.pow(u64::from(k >> 1));
        if k & 1 == 1 {
            pk = pk.mul(omx2.sqrt());
        }
        for j in 0..k {
            pk = pk.mul(qf(2 * j + 1));
        }
        if m >= 0 && (k & 1) == 1 {
            pk = pk.negated();
        }
        if m < 0 {
            let mut denom = Quad::ONE;
            for j in (n - k + 1)..=(n + k) {
                denom = denom.mul(qf(j));
            }
            pk = pk.mul(denom.recip());
        }
        if n == k {
            return pk.round();
        }
        let mut p0 = pk;
        let mut p1 = x_q.mul(qf(2 * k + 1)).mul(pk);
        for j in (k + 2)..=n {
            let num = qf(2 * j - 1)
                .mul(x_q)
                .mul(p1)
                .add(qf(j + k - 1).mul(p0).negated());
            p0 = p1;
            p1 = num.mul(qf(j - k).recip());
        }
        p1.round()
    }

    /// General $P_{\nu}^{\mu}(x)$ on $x \in (0, 1)$ in 256-bit `Quad`
    /// ($|\nu'| \le 512$, $|\mu| \le 512$, or small $\nu'\sqrt{t}$).
    #[cold]
    #[inline(never)]
    pub fn pos_quad(x: f64, nu_dw: (f64, f64), mu: f64) -> f64 {
        let nu_q = Quad::from_f64(nu_dw.0).add(Quad::from_f64(nu_dw.1));
        eval_pos_q(x, nu_q, Quad::from_f64(mu)).round()
    }

    /// Finite polynomial $P_{n}^{-k}(x)$ for integer $0 \le n < k \le 512$
    /// across $x \in (-1, 1)$ in 256-bit `Quad` via the all-positive
    /// DLMF 15.8.7 transformation in $s = (1 + x)/2$.
    #[cold]
    #[inline(never)]
    pub fn poly_neg_order_quad(x: f64, n: u32, k: u32) -> f64 {
        let (x_q, qf) = (Quad::from_f64(x), |v: u32| Quad::from_u64(u64::from(v)));
        let (one_p, one_m) = (Quad::ONE.add(x_q), Quad::ONE.add(x_q.negated()));
        let (step_s, ratio) = (one_p.scale(-1), one_m.mul(one_p.recip()));
        let mut scale = ratio.pow(u64::from(k >> 1));
        if k & 1 == 1 {
            scale = scale.mul(ratio.sqrt());
        }
        let (mut num_fac, mut den_fac, mut sum, mut term) =
            (Quad::ONE, Quad::ONE, Quad::ONE, Quad::ONE);
        for j in (k - n)..k {
            num_fac = num_fac.mul(qf(j));
        }
        for j in 2..=(k + n) {
            den_fac = den_fac.mul(qf(j));
        }
        for j in 0..n {
            term = term
                .mul(qf(n - j).mul(qf(n + 1 + j)))
                .mul(step_s)
                .mul(qf(j + 1).mul(qf(k - 1 - j)).recip());
            sum = sum.add(term);
        }
        scale.mul(num_fac).mul(den_fac.recip()).mul(sum).round()
    }

    /// Analytic $x = 0$ even/odd hypergeometric expansion (DLMF 14.5.1–14.5.2)
    /// in 256-bit `Quad` for $0 < |x| < 2^{-8}$ and $|\nu'|, |\mu| \le 512$.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Rounded nu', mu in [-512, 512] convert exactly to i32"
    )]
    #[cold]
    #[inline(never)]
    pub fn near_zero_quad(x: f64, nu_dw: (f64, f64), mu: f64) -> f64 {
        let x_q = Quad::from_f64(x);
        let nu_q = Quad::from_f64(nu_dw.0);
        let mu_q = Quad::from_f64(mu);
        let (ni_f, mi_f) = (Rounding::round(nu_dw.0), Rounding::round(mu));
        let (ni, nf, mi, mf) = (ni_f as i32, nu_dw.0 - ni_f, mi_f as i32, mu - mi_f);
        let rgamma_half = |k0: i32, s_nu: i32| -> Quad {
            let num_i = k0 + s_nu * ni - mi;
            let num_f = Quad::from_f64(if s_nu < 0 { -nf } else { nf }).add(Quad::from_f64(-mf));
            let rem = num_i.rem_euclid(2);
            let q = (num_i - rem) >> 1;
            let eps = num_f.scale(-1);
            if rem == 0 && q <= 0 && (eps.is_zero() || eps.exponent() < -110) {
                if eps.is_zero() {
                    return Quad::ZERO;
                }
                let k = q.unsigned_abs();
                let res = Quad::lgamma_pos(Quad::from_u64(u64::from(k) + 1))
                    .exp()
                    .mul(eps);
                return if k & 1 == 1 { res.negated() } else { res };
            }
            let frac = Quad::from_u64(u64::from(rem.cast_unsigned()))
                .add(num_f)
                .scale(-1);
            Quad::rgamma(Quad::from_i64(i64::from(q)).add(frac))
        };
        let x2 = x_q.mul(x_q);
        let p0 = rgamma_half(2, 1).mul(rgamma_half(1, -1));
        let dp0 = rgamma_half(1, 1).mul(rgamma_half(0, -1)).scale(1).negated();
        let mut sum = Quad::ZERO;
        if !p0.is_zero() {
            let par_a = nu_q.add(mu_q).negated().scale(-1);
            let par_b = nu_q.add(mu_q.negated()).add(Quad::ONE).scale(-1);
            sum = sum.add(p0.mul(hypergeometric_2f1_q(
                par_a,
                par_b,
                Quad::ONE.scale(-1),
                x2,
                200,
            )));
        }
        if !dp0.is_zero() {
            let par_a = Quad::ONE.add(nu_q.negated()).add(mu_q.negated()).scale(-1);
            let par_b = nu_q.add(mu_q.negated()).add(Quad::from_u64(2)).scale(-1);
            let odd = hypergeometric_2f1_q(par_a, par_b, Quad::from_f64(1.5), x2, 200);
            sum = sum.add(dp0.mul(x_q).mul(odd));
        }
        let mut neg_ln_1mx2 = Quad::ZERO;
        if x2.exponent() >= -265 {
            let mut pow = x2;
            for k in 1_u64..=18 {
                neg_ln_1mx2 = neg_ln_1mx2.add(pow.mul(Quad::from_u64(k).recip()));
                pow = pow.mul(x2);
            }
        }
        mu_q.mul(Quad::LN_2.add(neg_ln_1mx2.scale(-1)))
            .exp()
            .mul(Quad::PI.sqrt())
            .mul(sum)
            .round()
    }

    /// Exact integer-degree reflection
    /// $P_{n}^{\mu}(x) = (-1)^{n}(\Gamma(n + 1 + \mu)/\Gamma(n + 1 - \mu)) P_{n}^{-\mu}(-x)$
    /// on $x \in (-1, 0)$ for integer $n \ge 2$ and non-integer $\mu$ in 256-bit `Quad`.
    #[cold]
    #[inline(never)]
    pub fn neg_int_nu_quad(x: f64, nu_dw: (f64, f64), mu: f64) -> f64 {
        let nu_q = Quad::from_f64(nu_dw.0).add(Quad::from_f64(nu_dw.1));
        let mu_q = Quad::from_f64(mu);
        let a_sum = nu_q.add(mu_q).add(Quad::ONE);
        let a_diff = nu_q.add(mu_q.negated()).add(Quad::ONE);
        let ratio = if a_sum.round() >= 1.0 && a_diff.round() >= 1.0 {
            Quad::lgamma_pos(a_sum)
                .add(Quad::lgamma_pos(a_diff).negated())
                .exp()
        } else {
            Quad::rgamma(a_diff).mul(Quad::rgamma(a_sum).recip())
        };
        let val = ratio.mul(eval_pos_q(-x, nu_q, mu_q.negated())).round();
        if Rounding::fract(0.5 * nu_dw.0) == 0.0 {
            val
        } else {
            -val
        }
    }

    /// Non-integer $\mu$ connection formula on $x \in (-1, 0)$ in 256-bit `Quad`
    /// ($|\mu - \operatorname{round}(\mu)| \ge 2^{-170}$).
    #[cold]
    #[inline(never)]
    pub fn neg_connection_quad(x: f64, nu_dw: (f64, f64), mu: f64) -> f64 {
        let nu_q = Quad::from_f64(nu_dw.0).add(Quad::from_f64(nu_dw.1));
        let mu_q = Quad::from_f64(mu);
        let p_pos = eval_pos_q(-x, nu_q, mu_q);
        let p_neg = eval_pos_q(-x, nu_q, mu_q.negated());
        let (sin_ord, sin_deg) = (mu_q.sin_cos_pi().0, nu_q.sin_cos_pi().0);
        let a_sum = nu_q.add(mu_q).add(Quad::ONE);
        let a_diff = nu_q.add(mu_q.negated()).add(Quad::ONE);
        let t_neg = if a_sum.round() >= 1.0 && a_diff.round() >= 1.0 {
            let ratio = Quad::lgamma_pos(a_sum)
                .add(Quad::lgamma_pos(a_diff).negated())
                .exp();
            nu_q.add(mu_q).sin_cos_pi().0.mul(ratio).mul(p_neg)
        } else {
            Quad::PI
                .negated()
                .mul(Quad::rgamma(nu_q.negated().add(mu_q.negated())))
                .mul(Quad::rgamma(a_diff))
                .mul(p_neg)
        };
        t_neg
            .add(sin_deg.negated().mul(p_pos))
            .mul(sin_ord.recip())
            .round()
    }

    /// Pole-free integer-order DLMF 15.8.10/15.8.12 formula on $x \in (-1, 0)$ in
    /// 256-bit `Quad` for integer order $m = \pm k$ ($0 \le k \le 512$; when
    /// `neg_order` is true, applies exact reflection DLMF 14.9.3 from $+k$ to $-k$).
    #[cold]
    #[inline(never)]
    pub fn neg_int_m_quad(x: f64, nu_dw: (f64, f64), k: u32, neg_order: bool) -> f64 {
        let nu_q = Quad::from_f64(nu_dw.0).add(Quad::from_f64(nu_dw.1));
        let pk = eval_neg_int_m_auto_q(x, nu_q, k);
        if !neg_order {
            return pk.round();
        }
        let res = pk.mul(pochhammer_2m_q(nu_q, k).recip());
        (if k & 1 == 1 { res.negated() } else { res }).round()
    }

    /// 256-bit `Quad` Hobson trigonometric expansion (Abramowitz & Stegun 8.10.7)
    /// for cancelling zeros when $\nu' \in [24, 2^{36}]$, $\nu'\sin\theta \ge 45$,
    /// and $|\mu| \le 64$.
    #[cold]
    #[inline(never)]
    pub fn hobson_quad(x: f64, nu_dw: (f64, f64), mu: f64) -> f64 {
        let (x_q, mu_q) = (Quad::from_f64(x), Quad::from_f64(mu));
        let nu_q = Quad::from_f64(nu_dw.0).add(Quad::from_f64(nu_dw.1));
        let st = Quad::ONE.add(x_q.negated()).mul(Quad::ONE.add(x_q)).sqrt();
        let (mut theta, inv_st) = (Quad::from_f64(Arcsine::acos(x)), st.recip());
        for _ in 0..3 {
            theta = theta.add(theta.sin_cos_rad().1.add(x_q.negated()).mul(inv_st));
        }
        let half = Quad::ONE.scale(-1);
        let phi0 = nu_q
            .add(half)
            .mul(theta)
            .add(mu_q.add(half.negated()).mul(Quad::PI.scale(-1)));
        let (mut sp, mut cp) = phi0.sin_cos_rad();
        let half_inv_st = inv_st.scale(-1);
        let (mut coeff, mut sum, mut peak) = (Quad::ONE, Quad::ZERO, -10_000_i64);
        for k in 0_u64..240 {
            let term = coeff.mul(cp);
            if !term.is_zero() {
                sum = sum.add(term);
                peak = peak.max(term.exponent());
            }
            let kf = Quad::from_u64(k);
            let num = half.add(mu_q).add(kf).mul(half.add(mu_q.negated()).add(kf));
            let den = Quad::from_u64(k + 1).mul(nu_q.add(Quad::from_f64(1.5)).add(kf));
            let next_c = coeff.mul(num).mul(den.recip()).mul(half_inv_st);
            if k > 8
                && !next_c.is_zero()
                && !coeff.is_zero()
                && next_c.exponent() > coeff.exponent()
                && kf.round() > mu.abs() + 2.0
            {
                break;
            }
            coeff = next_c;
            (cp, sp) = (
                cp.mul(st).add(sp.mul(x_q)),
                sp.mul(st).add(cp.mul(x_q).negated()),
            );
            if k > 6 && (coeff.is_zero() || coeff.exponent() < peak - 250) {
                break;
            }
        }
        let ratio = Quad::lgamma_pos(nu_q.add(mu_q).add(Quad::ONE))
            .add(Quad::lgamma_pos(nu_q.add(Quad::from_f64(1.5))).negated())
            .exp();
        ratio
            .mul(Quad::from_u64(2).mul(Quad::PI.mul(st).recip()).sqrt())
            .mul(sum)
            .round()
    }
}

/// Core 256-bit `Quad` evaluator on $x \in (0, 1)$ for all real $(\nu, \mu)$
/// with $\nu \ge -1/2$. Exact positive integer orders use DLMF 14.9.3 from
/// $-\mu < 0$ with zero loss; non-integer $\mu > 0$ uses upward $m$-recurrence.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Rounded/ceiled shifts in [0, 512] convert exactly to u32"
)]
fn eval_pos_q(x: f64, nu_q: Quad, mu_q: Quad) -> Quad {
    let mu_f = mu_q.round();
    if mu_f <= 0.5 {
        return eval_pos_neg_mu_q(x, nu_q, mu_q);
    }
    if Rounding::fract(mu_f) == 0.0 {
        let m = mu_f as u32;
        let val = eval_pos_neg_mu_q(x, nu_q, mu_q.negated()).mul(pochhammer_2m_q(nu_q, m));
        return if m & 1 == 1 { val.negated() } else { val };
    }
    let m_steps = Rounding::ceil(mu_f) as u32;
    let beta = mu_q.add(Quad::from_u64(u64::from(m_steps)).negated());
    let p_prev = eval_pos_neg_mu_q(x, nu_q, beta.add(Quad::ONE.negated()));
    let p_curr = eval_pos_neg_mu_q(x, nu_q, beta);
    upward_m_q(x, nu_q, beta, p_prev, p_curr, m_steps)
}

/// Core 256-bit `Quad` evaluator on $x \in (0, 1)$ for $\mu \le 0$.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Rounded degree shift in [2, 512] converts exactly to u32"
)]
fn eval_pos_neg_mu_q(x: f64, nu_q: Quad, mu_q: Quad) -> Quad {
    let nu_f = nu_q.round();
    let nu_int = (2.0..=512.0).contains(&nu_f)
        && Rounding::fract(nu_f) == 0.0
        && nu_q.add(Quad::from_f64(nu_f).negated()).is_zero();
    let t_f = (1.0 - x) * 0.5;
    if !(nu_int && x < 0.5) && (nu_f <= 2.0 || nu_f > 512.0 || nu_f * nu_f * t_f <= 16.0) {
        return ferrers_2f1_q(x, nu_q, mu_q);
    }
    let n_steps = Rounding::round(nu_f) as u32;
    let alpha = nu_q.add(Quad::from_u64(u64::from(n_steps)).negated());
    let (p0, p1) = if alpha.is_zero() {
        let x_q = Quad::from_f64(x);
        let par_c = Quad::ONE.add(mu_q.negated());
        let lratio = Quad::ONE
            .add(x_q)
            .mul(Quad::ONE.add(x_q.negated()).recip())
            .ln();
        let p0_q = mu_q
            .scale(-1)
            .mul(lratio)
            .add(Quad::lgamma_pos(par_c).negated())
            .exp();
        (p0_q, p0_q.mul(x_q.add(mu_q.negated())).mul(par_c.recip()))
    } else {
        (
            ferrers_2f1_q(x, alpha, mu_q),
            ferrers_2f1_q(x, alpha.add(Quad::ONE), mu_q),
        )
    };
    upward_nu_q(x, alpha, mu_q, p0, p1, n_steps)
}

/// Direct DLMF 14.3.1 series in 256-bit `Quad` for $x \in (0, 1)$ and $\mu \le 0$
/// ($1 - \mu \ge 1$, zero poles).
fn ferrers_2f1_q(x: f64, nu_q: Quad, mu_q: Quad) -> Quad {
    let x_q = Quad::from_f64(x);
    let (one_p, one_m) = (Quad::ONE.add(x_q), Quad::ONE.add(x_q.negated()));
    let par_c = Quad::ONE.add(mu_q.negated());
    let sum = hypergeometric_2f1_q(
        nu_q.add(Quad::ONE),
        nu_q.negated(),
        par_c,
        one_m.scale(-1),
        1200,
    );
    mu_q.scale(-1)
        .mul(one_p.mul(one_m.recip()).ln())
        .add(Quad::lgamma_pos(par_c).negated())
        .exp()
        .mul(sum)
}

/// Convergent Gauss hypergeometric series $F(a, b; c; z)$ in 256-bit `Quad`.
fn hypergeometric_2f1_q(par_a: Quad, par_b: Quad, par_c: Quad, z: Quad, max_k: u64) -> Quad {
    let (mut sum, mut term, mut peak) = (Quad::ONE, Quad::ONE, 0_i64);
    for k in 0_u64..max_k {
        let kf = Quad::from_u64(k);
        let den = par_c.add(kf).mul(Quad::from_u64(k + 1));
        term = term
            .mul(par_a.add(kf))
            .mul(par_b.add(kf))
            .mul(z)
            .mul(den.recip());
        if !term.is_zero() {
            sum = sum.add(term);
            peak = peak.max(term.exponent());
        }
        if k > 4 && (term.is_zero() || term.exponent() < peak - 265) {
            break;
        }
    }
    sum
}

/// Zero-swelling 256-bit integer-order $P_{\nu}^{m}(x)$ on $x \in (-1, 0)$:
/// uses direct DLMF 15.8.10/15.8.12 when $\nu^{2}s \le 16$ (or $\nu \notin (2, 512]$),
/// and otherwise seeds $P_{\alpha}^{0}, P_{\alpha}^{-1}$ at $|\alpha| \le 1/2$
/// followed by upward $\nu$- and $m$-recurrences.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Rounded degree shift in [2, 512] converts exactly to u32"
)]
fn eval_neg_int_m_auto_q(x: f64, nu_q: Quad, ord: u32) -> Quad {
    let nu_f = nu_q.round();
    let s_f = f64::midpoint(1.0, x);
    if nu_f <= 2.0 || nu_f > 512.0 || nu_f * nu_f * s_f <= 16.0 {
        return eval_neg_int_m_q(x, nu_q, ord);
    }
    let n_steps = Rounding::round(nu_f) as u32;
    let alpha = nu_q.add(Quad::from_u64(u64::from(n_steps)).negated());
    let a1 = alpha.add(Quad::ONE);
    let p_nu_0 = upward_nu_q(
        x,
        alpha,
        Quad::ZERO,
        eval_neg_int_m_q(x, alpha, 0),
        eval_neg_int_m_q(x, a1, 0),
        n_steps,
    );
    if ord == 0 {
        return p_nu_0;
    }
    let x_q = Quad::from_f64(x);
    let p0_m1 = if alpha.is_zero() {
        Quad::ONE
            .add(x_q.negated())
            .mul(Quad::ONE.add(x_q).recip())
            .sqrt()
    } else {
        eval_neg_int_m_q(x, alpha, 1)
            .mul(alpha.mul(a1).recip())
            .negated()
    };
    let p1_m1 = eval_neg_int_m_q(x, a1, 1)
        .mul(a1.mul(a1.add(Quad::ONE)).recip())
        .negated();
    let p_nu_m1 = upward_nu_q(x, alpha, Quad::ONE.negated(), p0_m1, p1_m1, n_steps);
    upward_m_q(x, nu_q, Quad::ZERO, p_nu_m1, p_nu_0, ord)
}

/// Core 256-bit `Quad` pole-free DLMF 15.8.10/15.8.12 series on $x \in (-1, 0)$ for
/// integer $m \ge 0$.
fn eval_neg_int_m_q(x: f64, nu_q: Quad, ord: u32) -> Quad {
    let qf = |v: u32| Quad::from_u64(u64::from(v));
    let x_q = Quad::from_f64(x);
    let step_s = Quad::ONE.add(x_q).scale(-1);
    let one_minus_s = Quad::ONE.add(x_q.negated()).scale(-1);
    let (par_a, par_b) = (nu_q.add(Quad::ONE), nu_q.negated());
    let (sin_nu, cos_nu) = nu_q.sin_cos_pi();
    let sin_term = sin_nu.negated().mul(Quad::PI.recip());

    let mut p1 = Quad::ZERO;
    if ord > 0 {
        let (ord_q, mut fac_top) = (qf(ord), Quad::ONE);
        for step in 2..ord {
            fac_top = fac_top.mul(qf(step));
        }
        let (mut poch, mut s_pow, mut k_fac) = (Quad::ONE, Quad::ONE, Quad::ONE);
        for step in 0..ord {
            if step > 0 {
                k_fac = k_fac.mul(qf(step));
                fac_top = fac_top.mul(qf(ord - step).recip());
            }
            p1 = p1.add(poch.mul(fac_top).mul(k_fac.recip()).mul(s_pow));
            let kf = qf(step);
            poch = poch
                .mul(par_a.add(ord_q.negated()).add(kf))
                .mul(par_b.add(ord_q.negated()).add(kf));
            s_pow = s_pow.mul(step_s.negated());
        }
        p1 = p1.mul(step_s.pow(u64::from(ord)).recip()).mul(sin_term);
    }

    let (mut p_term, mut m_fac, mut hm) = (Quad::ONE, Quad::ONE, Quad::ZERO);
    for step in 0..ord {
        let (jf, j1) = (qf(step), qf(step + 1));
        p_term = p_term.mul(nu_q.add(jf.negated())).mul(par_a.add(jf));
        m_fac = m_fac.mul(j1);
        hm = hm.add(j1.recip());
    }
    let h0_reg = hm
        .add(
            Quad::EULER_GAMMA
                .add(Quad::digamma_pos(par_a))
                .scale(1)
                .negated(),
        )
        .add(step_s.ln().negated());
    let base = p_term.mul(m_fac.recip());
    let (mut u_term, mut v_term) = (
        base.mul(sin_term),
        base.mul(sin_term.mul(h0_reg).add(cos_nu)),
    );
    let (mut p2, mut peak) = (Quad::ZERO, -10_000_i64);
    for step in 0_u64..1200 {
        if !v_term.is_zero() {
            p2 = p2.add(v_term);
            peak = peak.max(v_term.exponent());
        }
        if step > 8
            && (v_term.is_zero() || v_term.exponent() < peak - 260)
            && (u_term.is_zero() || u_term.exponent() < peak - 260)
        {
            break;
        }
        let kf = Quad::from_u64(step);
        let (ak, bk) = (par_a.add(kf), par_b.add(kf));
        let (d1, d2) = (
            Quad::from_u64(step + 1),
            Quad::from_u64(step + u64::from(ord) + 1),
        );
        let (inv_den, ab) = (step_s.mul(d1.mul(d2).recip()), ak.mul(bk));
        let inv_sum = d1.recip().add(d2.recip());
        let diff = ab.mul(inv_sum).add(ak.add(bk).negated());
        v_term = v_term.mul(ab).add(u_term.mul(diff)).mul(inv_den);
        u_term = u_term.mul(ab).mul(inv_den);
    }
    let ratio = step_s.mul(one_minus_s.recip());
    let mut pow = ratio.pow(u64::from(ord >> 1));
    if ord & 1 == 1 {
        pow = pow.mul(ratio.sqrt());
    }
    pow.mul(p1.add(p2))
}

/// Shared 256-bit upward degree recurrence advancing $(P_{\alpha}^{\mu}, P_{\alpha + 1}^{\mu})$
/// by `n_steps - 1` steps to $P_{\alpha + n}^{\mu}(x)$.
fn upward_nu_q(x: f64, alpha: Quad, mu_q: Quad, mut p0: Quad, mut p1: Quad, n_steps: u32) -> Quad {
    let x_q = Quad::from_f64(x);
    for k in 1..n_steps {
        let ak = alpha.add(Quad::from_u64(u64::from(k)));
        let num = ak
            .scale(1)
            .add(Quad::ONE)
            .mul(x_q)
            .mul(p1)
            .add(ak.add(mu_q).mul(p0).negated());
        p0 = p1;
        p1 = num.mul(ak.add(mu_q.negated()).add(Quad::ONE).recip());
    }
    p1
}

/// Shared 256-bit upward order recurrence (DLMF 14.10.1) advancing
/// $(P_{\nu}^{\beta - 1}, P_{\nu}^{\beta})$ by `m_steps` steps to $P_{\nu}^{\beta + m}(x)$.
fn upward_m_q(
    x: f64,
    nu_q: Quad,
    beta: Quad,
    mut p_prev: Quad,
    mut p_curr: Quad,
    m_steps: u32,
) -> Quad {
    let x_q = Quad::from_f64(x);
    let st = Quad::ONE.add(x_q.negated()).mul(Quad::ONE.add(x_q)).sqrt();
    let cot_fac = x_q.scale(1).mul(st.recip());
    for j in 0..m_steps {
        let mj = beta.add(Quad::from_u64(u64::from(j)));
        let c1 = mj.mul(cot_fac).mul(p_curr).negated();
        let c2 = nu_q
            .add(mj)
            .mul(nu_q.add(mj.negated()).add(Quad::ONE))
            .mul(p_prev)
            .negated();
        p_prev = p_curr;
        p_curr = c1.add(c2);
    }
    p_curr
}

/// Rising factorial $\prod_{j=0}^{2m-1} (\nu - m + 1 + j)$ in 256-bit `Quad`
/// for DLMF 14.9.3.
fn pochhammer_2m_q(nu_q: Quad, m: u32) -> Quad {
    let base = nu_q
        .add(Quad::from_u64(u64::from(m)).negated())
        .add(Quad::ONE);
    let mut prod = Quad::ONE;
    for j in 0..(2 * m) {
        prod = prod.mul(base.add(Quad::from_u64(u64::from(j))));
    }
    prod
}
