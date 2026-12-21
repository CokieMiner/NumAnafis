//! Continuous-degree and general-order real associated Legendre kernels
//! (`legendre_continuous.md`).

use super::{
    Angle, Arcsine, Binary, DIGAMMA, LegendreCold, LegendreMath, Multiplier, NATURAL_LOGARITHM,
    Polygamma, Power, Reduction, Root, Rounding, Tables, Wide,
};

/// $2^{36}$: maximum degree for Hobson trigonometric expansion.
const MAX_HOBSON_NU: f64 = f64::from_bits(0x4230_0000_0000_0000);

/// $2^{-170}$: below this $|\mu|$ at non-integer $\nu$, $x < 0$ uses the $m = 0$ formula.
const TINY_MU: f64 = f64::from_bits(0x3550_0000_0000_0000);

/// Continuous and general-order evaluation for real $P_{\nu}^{\mu}(x)$ on
/// $x \in (-1, 1) \setminus \lbrace 0\rbrace$ with $\nu' \ge -1/2$.
#[derive(Clone, Copy, Debug)]
pub struct LegendreContinuous;

impl LegendreContinuous {
    /// Evaluate $P_{\nu}^{\mu}(x)$ for $x \in (-1, 1) \setminus \lbrace 0\rbrace$
    /// and reduced degree $\nu' = \nu_{h} + \nu_{l} \ge -1/2$.
    #[inline]
    pub fn eval<M: Multiplier>(
        x: f64,
        nu_dw: (f64, f64),
        nu_is_int: bool,
        mu: f64,
        mu_is_int: bool,
    ) -> f64 {
        if x > 0.0 && mu <= -180.0 {
            // Proved strict underflow via DLMF 14.12.1 (`legendre.py`).
            return 0.0;
        }
        let sin_t = Root::sqrt((1.0 - x) * (1.0 + x));
        let hobson_min = 45.0_f64.max(0.25 * mu * mu);
        if nu_dw.0 >= 24.0
            && nu_dw.0 <= MAX_HOBSON_NU
            && mu.abs() <= 64.0
            && nu_dw.0 + mu + 1.0 > 0.25
            && nu_dw.0 * sin_t >= hobson_min
        {
            if nu_dw.0 <= 1024.0
                && let Some(val) = eval_hobson_wide::<M>(x, nu_dw, mu)
            {
                return val;
            }
            if nu_dw.0 > 512.0 && nu_dw.0 * Root::sqrt((1.0 - x.abs()) * 0.5) > 32.0 {
                return LegendreCold::hobson_quad(x, nu_dw, mu);
            }
        }
        if nu_dw.0 > 512.0 {
            return eval_large_nu::<M>(x, nu_dw, nu_is_int, mu, mu_is_int);
        }
        if mu.abs() > 512.0 {
            return f64::NAN;
        }
        if x.abs() < 0.003_906_25 {
            return LegendreCold::near_zero_quad(x, nu_dw, mu);
        }
        if x > 0.0 {
            let (val, cancel) = eval_pos_wide::<M>(x, nu_dw, mu);
            if cancel <= 6 {
                return val.round();
            }
            return LegendreCold::pos_quad(x, nu_dw, mu);
        }
        eval_neg::<M>(x, nu_dw, nu_is_int, mu, mu_is_int)
    }
}

/// Large degree $\nu' \in (512, 2^{36}]$ outside Hobson (i.e. near $x = \pm 1$
/// with $\nu'\sin\theta < 45$ and $|\mu| \le 64$).
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Integer |m| <= 64 converts to u32"
)]
#[inline]
fn eval_large_nu<M: Multiplier>(
    x: f64,
    nu_dw: (f64, f64),
    nu_is_int: bool,
    mu: f64,
    mu_is_int: bool,
) -> f64 {
    if nu_dw.0 > MAX_HOBSON_NU || mu.abs() > 64.0 {
        return f64::NAN;
    }
    let y = x.abs();
    let t = (1.0 - y) * 0.5;
    if nu_dw.0 * Root::sqrt(t) > 32.0 {
        return f64::NAN;
    }
    if x > 0.0 {
        if mu <= 0.0 && nu_dw.0 * nu_dw.0 * t <= 16.0 {
            let (val, cancel) = ferrers_2f1_wide::<M>(x, nu_dw, (mu, 0.0));
            if cancel <= 6 {
                return val.round();
            }
        }
        return LegendreCold::pos_quad(x, nu_dw, mu);
    }
    if nu_is_int && !mu_is_int {
        return LegendreCold::neg_int_nu_quad(x, nu_dw, mu);
    }
    if mu.abs() < TINY_MU || (mu_is_int && mu >= 0.0) {
        let m = if mu.abs() < TINY_MU { 0_u32 } else { mu as u32 };
        return LegendreCold::neg_int_m_quad(x, nu_dw, m);
    }
    if mu_is_int && mu < 0.0 {
        let k = (-mu) as u32;
        if !nu_is_int || nu_dw.0 >= f64::from(k) {
            return LegendreCold::neg_neg_int_m_quad(x, nu_dw, k);
        }
    }
    LegendreCold::neg_connection_quad(x, nu_dw, mu)
}

/// Evaluate $P_{\nu}^{\mu}(x)$ on $x \in (0, 1)$ in `Wide` for $|\nu'|, |\mu| \le 512$,
/// returning `(value, cancellation_bits)`.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    reason = "Ceiled mu in (0, 512] converts exactly to u32; exact trunc detects integer order"
)]
#[inline]
fn eval_pos_wide<M: Multiplier>(x: f64, nu_dw: (f64, f64), mu: f64) -> (Wide, i64) {
    if mu <= 0.5 {
        return eval_pos_neg_mu_wide::<M>(x, nu_dw, (mu, 0.0));
    }
    if Rounding::trunc(mu) == mu {
        let m = mu as u32;
        let (p_neg, c_neg) = eval_pos_neg_mu_wide::<M>(x, nu_dw, (-mu, 0.0));
        let base_dw = LegendreMath::sum_norm(LegendreMath::diff_norm(nu_dw, (f64::from(m), 0.0)), (1.0, 0.0));
        let (base, mut prod) = (Wide::new(base_dw, 0), Wide::new((1.0, 0.0), 0));
        for j in 0..(2 * m) {
            prod = prod.times(base.plus(Wide::new((f64::from(j), 0.0), 0)));
        }
        let val = p_neg.times(prod);
        return (if m & 1 == 1 { val.negated() } else { val }, c_neg);
    }
    if (mu - Rounding::round(mu)).abs() < 1e-3 {
        return (Wide::new((0.0, 0.0), 0), 128);
    }
    let m_steps = Rounding::ceil(mu) as u32;
    let beta_dw = mu.two_sum(-f64::from(m_steps));
    let beta_m1_dw = LegendreMath::diff_norm(beta_dw, (1.0, 0.0));
    let (mut p_prev, c_prev) = eval_pos_neg_mu_wide::<M>(x, nu_dw, beta_m1_dw);
    let (mut p_curr, c_curr) = eval_pos_neg_mu_wide::<M>(x, nu_dw, beta_dw);
    let omx2 = M::double_product_norm(1.0_f64.two_sum(-x), 1.0_f64.two_sum(x));
    let st = M::double_sqrt(omx2);
    let cot_raw = M::double_divide((2.0 * x, 0.0), st.0.two_sum(st.1), 1.0 / st.0);
    let (cot_w, deg_w, one_w) = (
        Wide::new(cot_raw.0.two_sum(cot_raw.1), 0),
        Wide::new(nu_dw, 0),
        Wide::new((1.0, 0.0), 0),
    );
    let (mut peak, mut step_cancel) = (p_prev.exponent().max(p_curr.exponent()), c_prev.max(c_curr));
    for j in 0..m_steps {
        let mj = Wide::new(LegendreMath::sum_norm(beta_dw, (f64::from(j), 0.0)), 0);
        let c1 = mj.times(cot_w).times(p_curr).negated();
        let c2 = deg_w.plus(mj).times(deg_w.plus(mj.negated()).plus(one_w)).times(p_prev).negated();
        let next = c1.plus(c2);
        let step_peak = c1.exponent().max(c2.exponent());
        if next.high() == 0.0 {
            step_cancel = 128;
        } else if step_peak > next.exponent() {
            step_cancel += step_peak - next.exponent();
        }
        p_prev = p_curr;
        p_curr = next;
        if p_curr.high() != 0.0 && p_curr.exponent() > peak {
            peak = p_curr.exponent();
        }
    }
    let cancel = if p_curr.high() == 0.0 {
        128
    } else {
        (peak - p_curr.exponent()).max(step_cancel)
    };
    (p_curr, cancel)
}

/// Evaluate $P_{\nu}^{\mu}(x)$ on $x \in (0, 1)$ in `Wide` for $\mu \le 0$ and
/// $\nu' \le 512$ via the Ferrers hypergeometric base and super-stable upward
/// $\nu$-recurrence.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    reason = "Rounded nu in [2, 512] converts exactly to u32; exact trunc tests integer degree"
)]
#[inline]
fn eval_pos_neg_mu_wide<M: Multiplier>(
    x: f64,
    nu_dw: (f64, f64),
    mu_dw: (f64, f64),
) -> (Wide, i64) {
    let nu_int = nu_dw.1 == 0.0 && Rounding::trunc(nu_dw.0) == nu_dw.0;
    let t = (1.0 - x) * 0.5;
    if !(nu_int && nu_dw.0 >= 2.0 && x < 0.5) && (nu_dw.0 <= 2.0 || nu_dw.0 * nu_dw.0 * t <= 12.0) {
        return ferrers_2f1_wide::<M>(x, nu_dw, mu_dw);
    }
    let n_steps = Rounding::round(nu_dw.0) as u32;
    let alpha = LegendreMath::diff_norm(nu_dw, (f64::from(n_steps), 0.0));
    let (mut p0, c0, mut p1, c1) = if alpha.0 == 0.0 && alpha.1 == 0.0 {
        let ln_r = LegendreMath::ln_one_plus_over_minus::<M>(x);
        let c_dw = LegendreMath::diff_norm((1.0, 0.0), mu_dw);
        let (lrg, _) = LegendreMath::ln_rgamma_dw::<M>(c_dw);
        let expo = LegendreMath::sum_norm(
            M::double_product_norm((0.5 * mu_dw.0, 0.5 * mu_dw.1), ln_r),
            lrg,
        );
        let p0_w = Power::wide_exp::<M>(expo.0, expo.1);
        let p1_w = p0_w
            .times(Wide::new(LegendreMath::diff_norm((x, 0.0), mu_dw), 0))
            .over(Wide::new(c_dw, 0));
        (p0_w, 0_i64, p1_w, 0_i64)
    } else {
        let (p0_w, c0) = ferrers_2f1_wide::<M>(x, alpha, mu_dw);
        let (p1_w, c1) = ferrers_2f1_wide::<M>(x, LegendreMath::sum_norm(alpha, (1.0, 0.0)), mu_dw);
        (p0_w, c0, p1_w, c1)
    };
    let (x_w, ord_w, one_w) = (Wide::new((x, 0.0), 0), Wide::new(mu_dw, 0), Wide::new((1.0, 0.0), 0));
    let mut peak = if p0.high() != 0.0 && p1.high() != 0.0 {
        p0.exponent().max(p1.exponent())
    } else if p0.high() != 0.0 {
        p0.exponent()
    } else {
        p1.exponent()
    };
    for k in 1..n_steps {
        let ak = Wide::new(LegendreMath::sum_norm(alpha, (f64::from(k), 0.0)), 0);
        let num = ak.scale(1).plus(one_w).times(x_w).times(p1).plus(ak.plus(ord_w).times(p0).negated());
        let next = num.over(ak.plus(ord_w.negated()).plus(one_w));
        p0 = p1;
        p1 = next;
        if p1.high() != 0.0 && p1.exponent() > peak {
            peak = p1.exponent();
        }
    }
    let cancel = if p1.high() == 0.0 { 128 } else { (peak - p1.exponent()).max(c0).max(c1) };
    (p1, cancel)
}

/// Direct DLMF 14.3.1 series in `Wide` for $x \in (0, 1)$ and $\mu < 0.5$
/// ($c = 1 - \mu > 0.5$, zero poles).
#[inline]
fn ferrers_2f1_wide<M: Multiplier>(
    x: f64,
    nu_dw: (f64, f64),
    mu_dw: (f64, f64),
) -> (Wide, i64) {
    let t_w = Wide::new(1.0_f64.two_sum(-x), -1);
    let a0 = Wide::new(LegendreMath::sum_norm(nu_dw, (1.0, 0.0)), 0);
    let b0 = Wide::new((-nu_dw.0, -nu_dw.1), 0);
    let c_dw = LegendreMath::diff_norm((1.0, 0.0), mu_dw);
    let c0 = Wide::new(c_dw, 0);
    let one_w = Wide::new((1.0, 0.0), 0);
    let mut sum = one_w;
    let mut term = one_w;
    let mut peak = 0_i64;
    let mut ak = a0;
    let mut bk = b0;
    let mut ck = c0;
    for k in 0_u32..400 {
        let den = ck.times(Wide::new((f64::from(k + 1), 0.0), 0));
        term = term.times(ak).times(bk).times(t_w).over(den);
        if term.high() != 0.0 {
            sum = sum.plus(term);
            if term.exponent() > peak {
                peak = term.exponent();
            }
        }
        ak = ak.plus(one_w);
        bk = bk.plus(one_w);
        ck = ck.plus(one_w);
        if k > 4 && (term.high() == 0.0 || term.exponent() < peak - 110) {
            break;
        }
    }
    let ln_r = LegendreMath::ln_one_plus_over_minus::<M>(x);
    let t1 = M::double_product_norm((0.5 * mu_dw.0, 0.5 * mu_dw.1), ln_r);
    let (lrg, _) = LegendreMath::ln_rgamma_dw::<M>(c_dw);
    let expo = LegendreMath::sum_norm(t1, lrg);
    let pre = Power::wide_exp::<M>(expo.0, expo.1);
    let val = pre.times(sum);
    let cancel = if sum.high() == 0.0 {
        128
    } else {
        peak - sum.exponent()
    };
    (val, cancel)
}

/// General $x \in (-1, 0)$ evaluation for $|\nu'|, |\mu| \le 512$.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Integer |m| <= 512 converts exactly to u32"
)]
#[inline]
fn eval_neg<M: Multiplier>(
    x: f64,
    nu_dw: (f64, f64),
    nu_is_int: bool,
    mu: f64,
    mu_is_int: bool,
) -> f64 {
    if nu_is_int && !mu_is_int {
        return LegendreCold::neg_int_nu_quad(x, nu_dw, mu);
    }
    if mu.abs() < TINY_MU || (mu_is_int && mu >= 0.0) {
        let m = if mu.abs() < TINY_MU { 0_u32 } else { mu as u32 };
        if let Some(val) = eval_neg_int_m_wide_raw::<M>(x, nu_dw, m) {
            return val.round();
        }
        return LegendreCold::neg_int_m_quad(x, nu_dw, m);
    }
    if mu_is_int && mu < 0.0 {
        let k = (-mu) as u32;
        if nu_is_int && nu_dw.0 < f64::from(k) {
            let n = nu_dw.0.abs() as u32;
            return LegendreCold::poly_neg_order_quad(x, n, k);
        }
        if let Some(pk) = eval_neg_int_m_wide_raw::<M>(x, nu_dw, k) {
            let base = Wide::new(
                LegendreMath::sum_norm(
                    LegendreMath::diff_norm(nu_dw, (f64::from(k), 0.0)),
                    (1.0, 0.0),
                ),
                0,
            );
            let mut prod = Wide::new((1.0, 0.0), 0);
            for j in 0..(2 * k) {
                prod = prod.times(base.plus(Wide::new((f64::from(j), 0.0), 0)));
            }
            let res = pk.over(prod);
            return (if k & 1 == 1 { res.negated() } else { res }).round();
        }
        return LegendreCold::neg_neg_int_m_quad(x, nu_dw, k);
    }
    let dist_int = (mu - Rounding::round(mu)).abs();
    if dist_int < 0.05 {
        return LegendreCold::neg_connection_quad(x, nu_dw, mu);
    }
    let y = -x;
    let (p_pos, c_pos) = eval_pos_wide::<M>(y, nu_dw, mu);
    let (p_neg, c_neg) = eval_pos_wide::<M>(y, nu_dw, -mu);
    if c_pos > 6 || c_neg > 6 {
        return LegendreCold::neg_connection_quad(x, nu_dw, mu);
    }
    let [sin_ord, _] = LegendreMath::sin_cos_pi_dw::<M>((mu, 0.0));
    let [sin_deg, _] = LegendreMath::sin_cos_pi_dw::<M>(nu_dw);
    let a_sum = LegendreMath::sum_norm(LegendreMath::sum_norm(nu_dw, (mu, 0.0)), (1.0, 0.0));
    let a_diff = LegendreMath::diff_norm(LegendreMath::sum_norm(nu_dw, (1.0, 0.0)), (mu, 0.0));
    let t_neg = if a_sum.0 >= 16.0 && a_diff.0 >= 16.0 {
        let [sin_nm, _] = LegendreMath::sin_cos_pi_dw::<M>(LegendreMath::sum_norm(nu_dw, (mu, 0.0)));
        let lrat = LegendreMath::log_gamma_ratio::<M>(a_diff, (2.0 * mu, 0.0));
        Power::wide_exp::<M>(lrat.0, lrat.1).times(Wide::new(sin_nm, 0)).times(p_neg)
    } else {
        let (l1, s1) = LegendreMath::ln_rgamma_dw::<M>(LegendreMath::diff_norm((-nu_dw.0, -nu_dw.1), (mu, 0.0)));
        let (l2, s2) = LegendreMath::ln_rgamma_dw::<M>(a_diff);
        if s1 * s2 == 0.0 {
            Wide::new((0.0, 0.0), 0)
        } else {
            let lsum = LegendreMath::sum_norm(l1, l2);
            let mag = Power::wide_exp::<M>(lsum.0, lsum.1).times(Wide::new(Tables::PI.into(), 0)).times(p_neg);
            if s1 * s2 > 0.0 { mag.negated() } else { mag }
        }
    };
    let t_pos = Wide::new(sin_deg, 0).times(p_pos).negated();
    let num = t_neg.plus(t_pos);
    let peak = t_neg.exponent().max(t_pos.exponent());
    if num.high() == 0.0 || peak - num.exponent() > 4 {
        return LegendreCold::neg_connection_quad(x, nu_dw, mu);
    }
    num.over(Wide::new(sin_ord, 0)).round()
}

/// Finite $k = 0 \dots m - 1$ polynomial sum of DLMF 15.8.10/15.8.12 in `Wide`,
/// returning `(p1, peak_exponent)`.
#[inline]
fn neg_int_m_poly(s_w: Wide, par_a: Wide, par_b: Wide, sin_term: Wide, ord: u32) -> (Wide, i64) {
    if ord == 0 {
        return (Wide::new((0.0, 0.0), 0), -10_000_i64);
    }
    let one_w = Wide::new((1.0, 0.0), 0);
    let ord_w = Wide::new((f64::from(ord), 0.0), 0);
    let mut fac_top = one_w;
    for step in 2..ord {
        fac_top = fac_top.times(Wide::new((f64::from(step), 0.0), 0));
    }
    let (mut p1, mut peak) = (Wide::new((0.0, 0.0), 0), -10_000_i64);
    let (mut poch, mut s_pow, mut k_fac) = (one_w, one_w, one_w);
    for step in 0..ord {
        if step > 0 {
            k_fac = k_fac.times(Wide::new((f64::from(step), 0.0), 0));
            fac_top = fac_top.over(Wide::new((f64::from(ord - step), 0.0), 0));
        }
        let add = poch.times(fac_top).over(k_fac).times(s_pow);
        if add.high() != 0.0 {
            p1 = p1.plus(add);
            peak = peak.max(add.exponent());
        }
        let kf = Wide::new((f64::from(step), 0.0), 0);
        poch = poch
            .times(par_a.plus(ord_w.negated()).plus(kf))
            .times(par_b.plus(ord_w.negated()).plus(kf));
        s_pow = s_pow.times(s_w.negated());
    }
    let scale_p1 = sin_term.over(LegendreMath::wide_pow(s_w, ord));
    p1 = p1.times(scale_p1);
    if scale_p1.high() != 0.0 {
        peak += scale_p1.exponent();
    }
    (p1, peak)
}

/// Raw `Wide` result of pole-free DLMF 15.8.10/15.8.12 on $x \in (-1, 0)$ for $m \ge 0$.
#[inline]
fn eval_neg_int_m_wide_raw<M: Multiplier>(x: f64, nu_dw: (f64, f64), ord: u32) -> Option<Wide> {
    let step_s = f64::midpoint(1.0, x);
    if nu_dw.0 * nu_dw.0 * step_s > 16.0 {
        return None;
    }
    let (s_dw, oms_dw) = (1.0_f64.two_sum(x), 1.0_f64.two_sum(-x));
    let (half_s, half_oms) = (Wide::new(s_dw, -1), Wide::new(oms_dw, -1));
    let par_a_dw = LegendreMath::sum_norm(nu_dw, (1.0, 0.0));
    let (par_a, par_b) = (Wide::new(par_a_dw, 0), Wide::new((-nu_dw.0, -nu_dw.1), 0));
    let [sin_nu, cos_nu] = LegendreMath::sin_cos_pi_dw::<M>(nu_dw);
    let sin_term = Wide::new(sin_nu, 0).negated().over(Wide::new(Tables::PI.into(), 0));
    let (cos_w, one_w) = (Wide::new(cos_nu, 0), Wide::new((1.0, 0.0), 0));
    let (p1, mut peak) = neg_int_m_poly(half_s, par_a, par_b, sin_term, ord);

    let (mut pref, mut m_fac, mut hm) = (one_w, one_w, Wide::new((0.0, 0.0), 0));
    let deg_w = Wide::new(nu_dw, 0);
    for step in 0..ord {
        let jf = Wide::new((f64::from(step), 0.0), 0);
        pref = pref.times(deg_w.plus(jf.negated())).times(par_a.plus(jf));
        let j1 = Wide::new((f64::from(step + 1), 0.0), 0);
        m_fac = m_fac.times(j1);
        hm = hm.plus(one_w.over(j1));
    }
    let psi_a = if par_a_dw.0 < 16.0 {
        Polygamma::value::<M, DIGAMMA, true>(par_a_dw.0, par_a_dw.1)
    } else {
        Polygamma::asymptotic::<M, DIGAMMA, true>(par_a_dw.0, par_a_dw.1)
    };
    let ln_s = LegendreMath::diff_norm(
        Reduction::new::<M, NATURAL_LOGARITHM>(s_dw.0.to_bits()).extended_sum::<M>(s_dw.1),
        Tables::LN_2.into(),
    );
    let h0_reg = Wide::new(Tables::EULER_GAMMA.into(), 1)
        .negated()
        .plus(hm)
        .plus(Wide::new(psi_a, 1).negated())
        .plus(Wide::new(ln_s, 0).negated());
    let base = pref.over(m_fac);
    let mut u_term = base.times(sin_term);
    let mut v_term = base.times(sin_term.times(h0_reg).plus(cos_w));
    let mut p2 = Wide::new((0.0, 0.0), 0);
    for step in 0_u32..400 {
        if v_term.high() != 0.0 {
            p2 = p2.plus(v_term);
            peak = peak.max(v_term.exponent());
        }
        if step > 8
            && (v_term.high() == 0.0 || v_term.exponent() < peak - 108)
            && (u_term.high() == 0.0 || u_term.exponent() < peak - 108)
        {
            break;
        }
        let kf = Wide::new((f64::from(step), 0.0), 0);
        let (ak, bk) = (par_a.plus(kf), par_b.plus(kf));
        let (d1, d2) = (Wide::new((f64::from(step + 1), 0.0), 0), Wide::new((f64::from(step + ord + 1), 0.0), 0));
        let (inv_den, ab) = (half_s.over(d1.times(d2)), ak.times(bk));
        let inv_sum = one_w.over(d1).plus(one_w.over(d2));
        let v_next = v_term.times(ab).plus(u_term.times(ab.times(inv_sum).plus(ak.plus(bk).negated()))).times(inv_den);
        u_term = u_term.times(ab).times(inv_den);
        v_term = v_next;
    }
    let total = p1.plus(p2);
    if total.high() == 0.0 || peak - total.exponent() > 6 {
        return None;
    }
    let ratio = half_s.over(half_oms);
    let mut pow = LegendreMath::wide_pow(ratio, ord >> 1);
    if ord & 1 == 1 {
        let r_dw = M::double_divide(s_dw, oms_dw, 1.0 / oms_dw.0);
        let sq = M::double_sqrt(r_dw.0.two_sum(r_dw.1));
        pow = pow.times(Wide::new(sq.0.two_sum(sq.1), 0));
    }
    Some(pow.times(total))
}

/// Hobson trigonometric expansion (Abramowitz & Stegun 8.10.7) in `Wide` with
/// 1-step Newton 105-bit $\theta = \arccos(x)$ and zero-trig phase step, returning
/// `None` if cancellation exceeds 4 bits or the series fails to converge to $2^{-96}$.
#[inline]
fn eval_hobson_wide<M: Multiplier>(x: f64, nu_dw: (f64, f64), mu: f64) -> Option<f64> {
    let omx2 = M::double_product_norm(1.0_f64.two_sum(-x), 1.0_f64.two_sum(x));
    let st_raw = M::double_sqrt(omx2);
    let st = st_raw.0.two_sum(st_raw.1);
    let th0 = Arcsine::acos(x);
    let [_, c0] = Angle::radians::<M>(th0).sine_cosine_double::<M>();
    let st_w = Wide::new(st, 0);
    let x_w = Wide::new((x, 0.0), 0);
    let dth = M::double_divide(LegendreMath::diff_norm(c0, (x, 0.0)), st, 1.0 / st.0);
    let theta = LegendreMath::sum_norm((th0, 0.0), dth.0.two_sum(dth.1));

    let th_over_pi = M::double_product_norm(theta, Tables::INV_PI.into());
    let n_half = LegendreMath::sum_norm(nu_dw, (0.5, 0.0));
    let term_a = M::double_product_norm(n_half, th_over_pi);
    let mu_m_half = LegendreMath::diff_norm((mu, 0.0), (0.5, 0.0));
    let phi_turns = LegendreMath::sum_norm(term_a, (0.5 * mu_m_half.0, 0.5 * mu_m_half.1));
    let [sp0, cp0] = LegendreMath::sin_cos_pi_dw::<M>(phi_turns);
    if cp0.0.abs() < 0.125 {
        return None;
    }

    let inv_2st = Wide::new((1.0, 0.0), 0).over(st_w.scale(1));
    let half_w = Wide::new((0.5, 0.0), 0);
    let mu_w = Wide::new((mu, 0.0), 0);
    let nu_p15 = Wide::new(LegendreMath::sum_norm(nu_dw, (1.5, 0.0)), 0);

    let mut cp = Wide::new(cp0, 0);
    let mut sp = Wide::new(sp0, 0);
    let mut coeff = Wide::new((1.0, 0.0), 0);
    let mut sum = Wide::new((0.0, 0.0), 0);
    let mut peak = -10_000_i64;
    let mut converged = false;
    for k in 0_u32..140 {
        let term = coeff.times(cp);
        if term.high() != 0.0 {
            sum = sum.plus(term);
            peak = peak.max(term.exponent());
        }
        let kf = Wide::new((f64::from(k), 0.0), 0);
        let num = half_w
            .plus(mu_w)
            .plus(kf)
            .times(half_w.plus(mu_w.negated()).plus(kf));
        let den = Wide::new((f64::from(k + 1), 0.0), 0).times(nu_p15.plus(kf));
        let next_c = coeff.times(num).over(den).times(inv_2st);
        if k > 8
            && next_c.high() != 0.0
            && coeff.high() != 0.0
            && next_c.exponent() > coeff.exponent()
            && f64::from(k) > mu.abs() + 2.0
        {
            break;
        }
        coeff = next_c;
        let ncp = cp.times(st_w).plus(sp.times(x_w));
        let nsp = sp.times(st_w).plus(cp.times(x_w).negated());
        cp = ncp;
        sp = nsp;
        if k > 4 && (coeff.high() == 0.0 || coeff.exponent() < peak - 96) {
            converged = true;
            break;
        }
    }
    if !converged || sum.high() == 0.0 || peak - sum.exponent() > 4 {
        return None;
    }
    let z1 = LegendreMath::sum_norm(LegendreMath::sum_norm(nu_dw, (mu, 0.0)), (1.0, 0.0));
    let z2 = LegendreMath::sum_norm(nu_dw, (1.5, 0.0));
    let ln_ratio = if z1.0 >= 16.0 {
        LegendreMath::log_gamma_ratio::<M>(z2, mu.two_sum(-0.5))
    } else {
        let (lrg1, _) = LegendreMath::ln_rgamma_dw::<M>(z1);
        let (lrg2, _) = LegendreMath::ln_rgamma_dw::<M>(z2);
        LegendreMath::diff_norm(lrg2, lrg1)
    };
    let pre_exp = Power::wide_exp::<M>(ln_ratio.0, ln_ratio.1);
    let pi_st = M::double_product_norm(Tables::PI.into(), st);
    let rad_raw = M::double_divide((2.0, 0.0), pi_st, 1.0 / pi_st.0);
    let rad_sq = M::double_sqrt(rad_raw.0.two_sum(rad_raw.1));
    let rad_w = Wide::new(rad_sq.0.two_sum(rad_sq.1), 0);
    Some(pre_exp.times(rad_w).times(sum).round())
}
