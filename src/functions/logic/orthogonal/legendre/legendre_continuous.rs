//! Continuous-degree and general-order real associated Legendre kernels
//! (`legendre_continuous.md`).

use super::{
    Angle, Arcsine, Binary, DIGAMMA, Gamma, Kernel, LegendreMath, LegendreQuad, Multiplier,
    NATURAL_LOGARITHM, Polygamma, Power, Reduction, Root, Rounding, Tables, Wide,
};

/// $2^{36}$: maximum degree for Hobson trigonometric expansion.
const MAX_HOBSON_NU: f64 = f64::from_bits(0x4230_0000_0000_0000);

/// $2^{-170}$: below this $|\mu|$ at non-integer $\nu$, $x < 0$ uses the $m = 0$ formula.
const TINY_MU: f64 = f64::from_bits(0x3550_0000_0000_0000);

/// Continuous and general-order evaluation for real $P_{\nu}^{\mu}(x)$ on
/// $x \in (-1, 1) \setminus \lbrace 0\rbrace$ with $\nu' \ge -1/2$,
/// dispatched via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
pub struct LegendreContinuous;

impl Kernel for LegendreContinuous {
    type First = f64;
    type Second = (f64, f64);
    type Third = (f64, bool, bool);
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        x: f64,
        nu_dw: (f64, f64),
        (mu, nu_is_int, mu_is_int): (f64, bool, bool),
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
                && let Some(val) = EvalHobsonWide::evaluate_cold(x, nu_dw, mu)
            {
                return val;
            }
            if nu_dw.0 > 512.0 && nu_dw.0 * Root::sqrt((1.0 - x.abs()) * 0.5) > 32.0 {
                return LegendreQuad::hobson_quad(x, nu_dw, mu);
            }
        }
        if nu_dw.0 > 512.0 {
            return eval_large_nu::<M>(x, nu_dw, nu_is_int, mu, mu_is_int);
        }
        if mu.abs() > 512.0 {
            return f64::NAN;
        }
        if x.abs() < 0.003_906_25 {
            return LegendreQuad::near_zero_quad(x, nu_dw, mu);
        }
        if x > 0.0 {
            let (val, cancel) = EvalPosWide::evaluate_cold(x, nu_dw, mu);
            if cancel <= 6 {
                return val.round();
            }
            return LegendreQuad::pos_quad(x, nu_dw, mu);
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
    clippy::inline_always,
    reason = "Integer |m| <= 64 converts to u32; stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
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
            let (val, cancel) = Ferrers2f1Wide::evaluate_cold(x, nu_dw, (mu, 0.0));
            if cancel <= 6 {
                return val.round();
            }
        }
        return LegendreQuad::pos_quad(x, nu_dw, mu);
    }
    if nu_is_int && !mu_is_int {
        return LegendreQuad::neg_int_nu_quad(x, nu_dw, mu);
    }
    if mu.abs() < TINY_MU || (mu_is_int && mu >= 0.0) {
        let m = if mu.abs() < TINY_MU { 0_u32 } else { mu as u32 };
        return LegendreQuad::neg_int_m_quad(x, nu_dw, m, false);
    }
    if mu_is_int && mu < 0.0 {
        let k = (-mu) as u32;
        if !nu_is_int || nu_dw.0 >= f64::from(k) {
            return LegendreQuad::neg_int_m_quad(x, nu_dw, k, true);
        }
    }
    LegendreQuad::neg_connection_quad(x, nu_dw, mu)
}

/// Evaluate $P_{\nu}^{\mu}(x)$ on $x \in (0, 1)$ in `Wide` for $|\nu'|, |\mu| \le 512$,
/// returning `(value, cancellation_bits)`.
#[derive(Clone, Copy, Debug)]
struct EvalPosWide;

impl Kernel for EvalPosWide {
    type First = f64;
    type Second = (f64, f64);
    type Third = f64;
    type Output = (Wide, i64);

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::inline_always,
        reason = "Ceiled mu in (0, 512] converts exactly to u32; dispatched inside the FMA cold entry"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu_dw: (f64, f64), mu: f64) -> (Wide, i64) {
        if mu <= 0.5 {
            return EvalPosNegMuWide::evaluate_cold(x, nu_dw, (mu, 0.0));
        }
        if Rounding::fract(mu) == 0.0 {
            let m = mu as u32;
            let (p_neg, c_neg) = EvalPosNegMuWide::evaluate_cold(x, nu_dw, (-mu, 0.0));
            let val = p_neg.times::<M>(pochhammer_2m_wide::<M>(nu_dw, m));
            return (if m & 1 == 1 { val.negated() } else { val }, c_neg);
        }
        if (mu - Rounding::round(mu)).abs() < 1e-3 {
            return (Wide::new((0.0, 0.0), 0), 128);
        }
        let m_steps = Rounding::ceil(mu) as u32;
        let beta_dw = mu.two_sum(-f64::from(m_steps));
        let (mut p_prev, c_prev) = EvalPosNegMuWide::evaluate_cold(
            x,
            nu_dw,
            f64::double_difference_norm(beta_dw, (1.0, 0.0)),
        );
        let (mut p_curr, c_curr) = EvalPosNegMuWide::evaluate_cold(x, nu_dw, beta_dw);
        let st = M::double_sqrt(M::double_product_norm(
            1.0_f64.two_sum(-x),
            1.0_f64.two_sum(x),
        ));
        let cot_w = Wide::new(M::double_divide_norm((2.0 * x, 0.0), st.0.two_sum(st.1)), 0);
        let (deg_w, one_w) = (Wide::new(nu_dw, 0), Wide::new((1.0, 0.0), 0));
        let (mut peak, mut step_cancel) =
            (p_prev.exponent().max(p_curr.exponent()), c_prev.max(c_curr));
        for j in 0..m_steps {
            let mj = Wide::new(f64::double_sum_norm(beta_dw, (f64::from(j), 0.0)), 0);
            let c1 = mj.times::<M>(cot_w).times::<M>(p_curr).negated();
            let c2 = deg_w
                .plus(mj)
                .times::<M>(deg_w.plus(mj.negated()).plus(one_w))
                .times::<M>(p_prev)
                .negated();
            let next = c1.plus(c2);
            let step_peak = c1.exponent().max(c2.exponent());
            if next.high() == 0.0 {
                step_cancel = 128;
            } else if step_peak > next.exponent() {
                step_cancel += step_peak - next.exponent();
            }
            (p_prev, p_curr) = (p_curr, next);
            if p_curr.high() != 0.0 {
                peak = peak.max(p_curr.exponent());
            }
        }
        let cancel = if p_curr.high() == 0.0 {
            128
        } else {
            (peak - p_curr.exponent()).max(step_cancel)
        };
        (p_curr, cancel)
    }
}

/// Evaluate $P_{\nu}^{\mu}(x)$ on $x \in (0, 1)$ in `Wide` for $\mu \le 0$ and
/// $\nu' \le 512$ via the Ferrers hypergeometric base and super-stable upward
/// $\nu$-recurrence.
#[derive(Clone, Copy, Debug)]
struct EvalPosNegMuWide;

impl Kernel for EvalPosNegMuWide {
    type First = f64;
    type Second = (f64, f64);
    type Third = (f64, f64);
    type Output = (Wide, i64);

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::inline_always,
        reason = "Rounded nu in [2, 512] converts exactly to u32; dispatched inside the FMA cold entry"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu_dw: (f64, f64), mu_dw: (f64, f64)) -> (Wide, i64) {
        let nu_int = nu_dw.1 == 0.0 && Rounding::fract(nu_dw.0) == 0.0;
        let t = (1.0 - x) * 0.5;
        if !(nu_int && nu_dw.0 >= 2.0 && x < 0.5)
            && (nu_dw.0 <= 2.0 || nu_dw.0 * nu_dw.0 * t <= 12.0)
        {
            return Ferrers2f1Wide::evaluate_cold(x, nu_dw, mu_dw);
        }
        let n_steps = Rounding::round(nu_dw.0) as u32;
        let alpha = f64::double_difference_norm(nu_dw, (f64::from(n_steps), 0.0));
        let (mut p0, c0, mut p1, c1) = if alpha.0 == 0.0 && alpha.1 == 0.0 {
            let c_dw = f64::double_difference_norm((1.0, 0.0), mu_dw);
            let t1 = M::double_product_norm(
                (0.5 * mu_dw.0, 0.5 * mu_dw.1),
                LegendreMath::ln_one_plus_over_minus::<M>(x),
            );
            let lg = Gamma::lgamma::<M, true>(c_dw.0, c_dw.1);
            let expo = f64::double_sum_norm(t1, (-lg.0).two_sum(-lg.1));
            let p0_w = Power::wide_exp::<M>(expo.0, expo.1);
            let p1_w = p0_w
                .times::<M>(Wide::new(f64::double_difference_norm((x, 0.0), mu_dw), 0))
                .over::<M>(Wide::new(c_dw, 0));
            (p0_w, 0_i64, p1_w, 0_i64)
        } else {
            let (p0_w, c0) = Ferrers2f1Wide::evaluate_cold(x, alpha, mu_dw);
            let (p1_w, c1) =
                Ferrers2f1Wide::evaluate_cold(x, f64::double_sum_norm(alpha, (1.0, 0.0)), mu_dw);
            (p0_w, c0, p1_w, c1)
        };
        let (x_w, ord_w, one_w) = (
            Wide::new((x, 0.0), 0),
            Wide::new(mu_dw, 0),
            Wide::new((1.0, 0.0), 0),
        );
        let mut peak = if p0.high() == 0.0 {
            i64::MIN
        } else {
            p0.exponent()
        };
        if p1.high() != 0.0 {
            peak = peak.max(p1.exponent());
        }
        for k in 1..n_steps {
            let ak = Wide::new(f64::double_sum_norm(alpha, (f64::from(k), 0.0)), 0);
            let num = ak
                .scale(1)
                .plus(one_w)
                .times::<M>(x_w)
                .times::<M>(p1)
                .plus(ak.plus(ord_w).times::<M>(p0).negated());
            (p0, p1) = (p1, num.over::<M>(ak.plus(ord_w.negated()).plus(one_w)));
            if p1.high() != 0.0 {
                peak = peak.max(p1.exponent());
            }
        }
        let cancel = if p1.high() == 0.0 {
            128
        } else {
            (peak - p1.exponent()).max(c0).max(c1)
        };
        (p1, cancel)
    }
}

/// Direct DLMF 14.3.1 series in `Wide` for $x \in (0, 1)$ and $\mu < 0.5$
/// ($c = 1 - \mu > 0.5$, zero poles).
#[derive(Clone, Copy, Debug)]
struct Ferrers2f1Wide;

impl Kernel for Ferrers2f1Wide {
    type First = f64;
    type Second = (f64, f64);
    type Third = (f64, f64);
    type Output = (Wide, i64);

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu_dw: (f64, f64), mu_dw: (f64, f64)) -> (Wide, i64) {
        let t_w = Wide::new(1.0_f64.two_sum(-x), -1);
        let a0 = Wide::new(f64::double_sum_norm(nu_dw, (1.0, 0.0)), 0);
        let b0 = Wide::new((-nu_dw.0, -nu_dw.1), 0);
        let c_dw = f64::double_difference_norm((1.0, 0.0), mu_dw);
        let c0 = Wide::new(c_dw, 0);
        let one_w = Wide::new((1.0, 0.0), 0);
        let mut sum = one_w;
        let mut term = one_w;
        let mut peak = 0_i64;
        let mut ak = a0;
        let mut bk = b0;
        let mut ck = c0;
        for k in 0_u32..400 {
            let den = ck.times::<M>(Wide::new((f64::from(k + 1), 0.0), 0));
            term = term
                .times::<M>(ak)
                .times::<M>(bk)
                .times::<M>(t_w)
                .over::<M>(den);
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
        let t1 = M::double_product_norm(
            (0.5 * mu_dw.0, 0.5 * mu_dw.1),
            LegendreMath::ln_one_plus_over_minus::<M>(x),
        );
        let lg = Gamma::lgamma::<M, true>(c_dw.0, c_dw.1);
        let expo = f64::double_sum_norm(t1, (-lg.0).two_sum(-lg.1));
        let val = Power::wide_exp::<M>(expo.0, expo.1).times::<M>(sum);
        let cancel = if sum.high() == 0.0 {
            128
        } else {
            peak - sum.exponent()
        };
        (val, cancel)
    }
}

/// General $x \in (-1, 0)$ dispatch for $|\nu'|, |\mu| \le 512$.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::inline_always,
    reason = "Integer |m| <= 512 converts exactly to u32; stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_neg<M: Multiplier>(
    x: f64,
    nu_dw: (f64, f64),
    nu_is_int: bool,
    mu: f64,
    mu_is_int: bool,
) -> f64 {
    if nu_is_int && !mu_is_int {
        return LegendreQuad::neg_int_nu_quad(x, nu_dw, mu);
    }
    if mu.abs() < TINY_MU || (mu_is_int && mu >= 0.0) {
        let m = if mu.abs() < TINY_MU { 0_u32 } else { mu as u32 };
        if let Some(val) = EvalNegIntMWide::evaluate_cold(x, nu_dw, m) {
            return val.round();
        }
        return LegendreQuad::neg_int_m_quad(x, nu_dw, m, false);
    }
    if mu_is_int && mu < 0.0 {
        let k = (-mu) as u32;
        if nu_is_int && nu_dw.0 < f64::from(k) {
            return LegendreQuad::poly_neg_order_quad(x, nu_dw.0.abs() as u32, k);
        }
        if let Some(pk) = EvalNegIntMWide::evaluate_cold(x, nu_dw, k) {
            let res = pk.over::<M>(pochhammer_2m_wide::<M>(nu_dw, k));
            return (if k & 1 == 1 { res.negated() } else { res }).round();
        }
        return LegendreQuad::neg_int_m_quad(x, nu_dw, k, true);
    }
    if (mu - Rounding::round(mu)).abs() < 0.05 {
        return LegendreQuad::neg_connection_quad(x, nu_dw, mu);
    }
    EvalNegConnectionWide::evaluate_cold(x, nu_dw, mu)
}

/// Non-integer $\mu$ connection formula on $x \in (-1, 0)$ in `Wide`,
/// dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
struct EvalNegConnectionWide;

impl Kernel for EvalNegConnectionWide {
    type First = f64;
    type Second = (f64, f64);
    type Third = f64;
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu_dw: (f64, f64), mu: f64) -> f64 {
        let ((p_pos, c_pos), (p_neg, c_neg)) = (
            EvalPosWide::evaluate_cold(-x, nu_dw, mu),
            EvalPosWide::evaluate_cold(-x, nu_dw, -mu),
        );
        if c_pos > 6 || c_neg > 6 {
            return LegendreQuad::neg_connection_quad(x, nu_dw, mu);
        }
        let [sin_ord, _] = Angle::sin_cos_pi_double::<M>((mu, 0.0));
        let [sin_deg, _] = Angle::sin_cos_pi_double::<M>(nu_dw);
        let a_sum = f64::double_sum_norm(f64::double_sum_norm(nu_dw, (mu, 0.0)), (1.0, 0.0));
        let a_diff =
            f64::double_difference_norm(f64::double_sum_norm(nu_dw, (1.0, 0.0)), (mu, 0.0));
        let t_neg = if a_sum.0 >= 16.0 && a_diff.0 >= 16.0 {
            let [sin_nm, _] = Angle::sin_cos_pi_double::<M>(f64::double_sum_norm(nu_dw, (mu, 0.0)));
            let lrat = LegendreMath::log_gamma_ratio::<M>(a_diff, (2.0 * mu, 0.0));
            Power::wide_exp::<M>(lrat.0, lrat.1)
                .times::<M>(Wide::new(sin_nm, 0))
                .times::<M>(p_neg)
        } else {
            let (l1, s1) = LegendreMath::ln_rgamma_dw::<M>(f64::double_difference_norm(
                (-nu_dw.0, -nu_dw.1),
                (mu, 0.0),
            ));
            let (l2, s2) = LegendreMath::ln_rgamma_dw::<M>(a_diff);
            if s1 * s2 == 0.0 {
                Wide::new((0.0, 0.0), 0)
            } else {
                let lsum = f64::double_sum_norm(l1, l2);
                let mag = Power::wide_exp::<M>(lsum.0, lsum.1)
                    .times::<M>(Wide::new(Tables::PI.into(), 0))
                    .times::<M>(p_neg);
                if s1 * s2 > 0.0 { mag.negated() } else { mag }
            }
        };
        let t_pos = Wide::new(sin_deg, 0).times::<M>(p_pos).negated();
        let num = t_neg.plus(t_pos);
        let peak = t_neg.exponent().max(t_pos.exponent());
        if num.high() == 0.0 || peak - num.exponent() > 4 {
            return LegendreQuad::neg_connection_quad(x, nu_dw, mu);
        }
        num.over::<M>(Wide::new(sin_ord, 0)).round()
    }
}

/// Raw `Wide` result of pole-free DLMF 15.8.10/15.8.12 on $x \in (-1, 0)$ for $m \ge 0$,
/// dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
struct EvalNegIntMWide;

impl Kernel for EvalNegIntMWide {
    type First = f64;
    type Second = (f64, f64);
    type Third = u32;
    type Output = Option<Wide>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu_dw: (f64, f64), ord: u32) -> Option<Wide> {
        if nu_dw.0 * nu_dw.0 * f64::midpoint(1.0, x) > 16.0 {
            return None;
        }
        let wf = |v: u32| Wide::new((f64::from(v), 0.0), 0);
        let (s_dw, oms_dw) = (1.0_f64.two_sum(x), 1.0_f64.two_sum(-x));
        let (half_s, half_oms) = (Wide::new(s_dw, -1), Wide::new(oms_dw, -1));
        let par_a_dw = f64::double_sum_norm(nu_dw, (1.0, 0.0));
        let (par_a, par_b) = (Wide::new(par_a_dw, 0), Wide::new((-nu_dw.0, -nu_dw.1), 0));
        let [sin_nu, cos_nu] = Angle::sin_cos_pi_double::<M>(nu_dw);
        let sin_term = Wide::new(sin_nu, 0)
            .negated()
            .over::<M>(Wide::new(Tables::PI.into(), 0));
        let (cos_w, one_w) = (Wide::new(cos_nu, 0), wf(1));
        let (p1, mut peak) = neg_int_m_poly::<M>(half_s, par_a, par_b, sin_term, ord);
        let (mut pref, mut m_fac, mut hm, deg_w) = (one_w, one_w, wf(0), Wide::new(nu_dw, 0));
        for step in 0..ord {
            let (jf, j1) = (wf(step), wf(step + 1));
            pref = pref
                .times::<M>(deg_w.plus(jf.negated()))
                .times::<M>(par_a.plus(jf));
            m_fac = m_fac.times::<M>(j1);
            hm = hm.plus(one_w.over::<M>(j1));
        }
        let psi_a = if par_a_dw.0 < 16.0 {
            Polygamma::value::<M, DIGAMMA, true>(par_a_dw.0, par_a_dw.1)
        } else {
            Polygamma::asymptotic::<M, DIGAMMA, true>(par_a_dw.0, par_a_dw.1)
        };
        let ln_s = f64::double_difference_norm(
            Reduction::new::<M, NATURAL_LOGARITHM>(s_dw.0.to_bits()).extended_sum::<M>(s_dw.1),
            Tables::LN_2.into(),
        );
        let h0_reg = Wide::new(Tables::EULER_GAMMA.into(), 1)
            .negated()
            .plus(hm)
            .plus(Wide::new(psi_a, 1).negated())
            .plus(Wide::new(ln_s, 0).negated());
        let base = pref.over::<M>(m_fac);
        let (mut u_term, mut v_term, mut p2) = (
            base.times::<M>(sin_term),
            base.times::<M>(sin_term.times::<M>(h0_reg).plus(cos_w)),
            wf(0),
        );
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
            let kf = wf(step);
            let (ak, bk) = (par_a.plus(kf), par_b.plus(kf));
            let (d1, d2) = (wf(step + 1), wf(step + ord + 1));
            let (inv_den, ab) = (half_s.over::<M>(d1.times::<M>(d2)), ak.times::<M>(bk));
            let inv_sum = one_w.over::<M>(d1).plus(one_w.over::<M>(d2));
            let v_next = v_term
                .times::<M>(ab)
                .plus(u_term.times::<M>(ab.times::<M>(inv_sum).plus(ak.plus(bk).negated())))
                .times::<M>(inv_den);
            (u_term, v_term) = (u_term.times::<M>(ab).times::<M>(inv_den), v_next);
        }
        let total = p1.plus(p2);
        if total.high() == 0.0 || peak - total.exponent() > 6 {
            return None;
        }
        let ratio = half_s.over::<M>(half_oms);
        let mut pow = ratio.power::<M>(u64::from(ord >> 1));
        if ord & 1 == 1 {
            pow = pow.times::<M>(ratio.sqrt::<M>());
        }
        Some(pow.times::<M>(total))
    }
}

/// Hobson trigonometric expansion (Abramowitz & Stegun 8.10.7) in `Wide` with
/// 1-step Newton 105-bit $\theta = \arccos(x)$ and zero-trig phase step,
/// returning `None` if cancellation exceeds 4 bits or the series fails to
/// converge to $2^{-96}$, dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
struct EvalHobsonWide;

impl Kernel for EvalHobsonWide {
    type First = f64;
    type Second = (f64, f64);
    type Third = f64;
    type Output = Option<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu_dw: (f64, f64), mu: f64) -> Option<f64> {
        let omx2 = M::double_product_norm(1.0_f64.two_sum(-x), 1.0_f64.two_sum(x));
        let (st_hi, st_lo) = M::double_sqrt(omx2);
        let st = st_hi.two_sum(st_lo);
        let th0 = Arcsine::acos(x);
        let [_, c0] = Angle::radians::<M>(th0).sine_cosine_double::<M>();
        let (st_w, x_w) = (Wide::new(st, 0), Wide::new((x, 0.0), 0));
        let dth = M::double_divide_norm(f64::double_difference_norm(c0, (x, 0.0)), st);
        let theta = f64::double_sum_norm((th0, 0.0), dth);

        let th_over_pi = M::double_product_norm(theta, Tables::INV_PI.into());
        let term_a = M::double_product_norm(f64::double_sum_norm(nu_dw, (0.5, 0.0)), th_over_pi);
        let mu_m_half = f64::double_difference_norm((mu, 0.0), (0.5, 0.0));
        let phi_turns = f64::double_sum_norm(term_a, (0.5 * mu_m_half.0, 0.5 * mu_m_half.1));
        let [sp0, cp0] = Angle::sin_cos_pi_double::<M>(phi_turns);
        if cp0.0.abs() < 0.125 {
            return None;
        }

        let inv_2st = Wide::new((1.0, 0.0), 0).over::<M>(st_w.scale(1));
        let (half_w, mu_w) = (Wide::new((0.5, 0.0), 0), Wide::new((mu, 0.0), 0));
        let nu_p15 = Wide::new(f64::double_sum_norm(nu_dw, (1.5, 0.0)), 0);
        let (mut cp, mut sp) = (Wide::new(cp0, 0), Wide::new(sp0, 0));
        let (mut coeff, mut sum, mut peak) = (
            Wide::new((1.0, 0.0), 0),
            Wide::new((0.0, 0.0), 0),
            -10_000_i64,
        );
        let mut converged = false;
        for k in 0_u32..140 {
            let term = coeff.times::<M>(cp);
            if term.high() != 0.0 {
                sum = sum.plus(term);
                peak = peak.max(term.exponent());
            }
            let kf = Wide::new((f64::from(k), 0.0), 0);
            let num = half_w
                .plus(mu_w)
                .plus(kf)
                .times::<M>(half_w.plus(mu_w.negated()).plus(kf));
            let den = Wide::new((f64::from(k + 1), 0.0), 0).times::<M>(nu_p15.plus(kf));
            let next_c = coeff.times::<M>(num).over::<M>(den).times::<M>(inv_2st);
            if k > 8
                && next_c.high() != 0.0
                && coeff.high() != 0.0
                && next_c.exponent() > coeff.exponent()
                && f64::from(k) > mu.abs() + 2.0
            {
                break;
            }
            coeff = next_c;
            (cp, sp) = (
                cp.times::<M>(st_w).plus(sp.times::<M>(x_w)),
                sp.times::<M>(st_w).plus(cp.times::<M>(x_w).negated()),
            );
            if k > 4 && (coeff.high() == 0.0 || coeff.exponent() < peak - 96) {
                converged = true;
                break;
            }
        }
        if !converged || sum.high() == 0.0 || peak - sum.exponent() > 4 {
            return None;
        }
        let z1 = f64::double_sum_norm(f64::double_sum_norm(nu_dw, (mu, 0.0)), (1.0, 0.0));
        let z2 = f64::double_sum_norm(nu_dw, (1.5, 0.0));
        let ln_ratio = if z1.0 >= 16.0 {
            LegendreMath::log_gamma_ratio::<M>(z2, mu.two_sum(-0.5))
        } else {
            let (arg1, shift_ln) = if z1.0 >= 0.5 {
                (z1, (0.0, 0.0))
            } else {
                (
                    f64::double_sum_norm(z1, (1.0, 0.0)),
                    Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(z1.0))
                        .extended_sum::<M>(z1.1),
                )
            };
            let lg1 = Gamma::lgamma::<M, true>(arg1.0, arg1.1);
            let lg2 = Gamma::lgamma::<M, true>(z2.0, z2.1);
            f64::double_difference_norm(
                f64::double_difference_norm(lg1.0.two_sum(lg1.1), shift_ln),
                lg2.0.two_sum(lg2.1),
            )
        };
        let pre_exp = Power::wide_exp::<M>(ln_ratio.0, ln_ratio.1);
        let rad_w = Wide::new((2.0, 0.0), 0)
            .over::<M>(Wide::new(M::double_product_norm(Tables::PI.into(), st), 0))
            .sqrt::<M>();
        Some(pre_exp.times::<M>(rad_w).times::<M>(sum).round())
    }
}

/// Finite $k = 0 \dots m - 1$ polynomial sum of DLMF 15.8.10/15.8.12 in `Wide`,
/// returning `(p1, peak_exponent)`.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn neg_int_m_poly<M: Multiplier>(
    s_w: Wide,
    par_a: Wide,
    par_b: Wide,
    sin_term: Wide,
    ord: u32,
) -> (Wide, i64) {
    if ord == 0 {
        return (Wide::new((0.0, 0.0), 0), -10_000_i64);
    }
    let wf = |v: u32| Wide::new((f64::from(v), 0.0), 0);
    let (one_w, ord_w) = (wf(1), wf(ord));
    let mut fac_top = one_w;
    for step in 2..ord {
        fac_top = fac_top.times::<M>(wf(step));
    }
    let (mut p1, mut peak) = (Wide::new((0.0, 0.0), 0), -10_000_i64);
    let (mut poch, mut s_pow, mut k_fac) = (one_w, one_w, one_w);
    for step in 0..ord {
        if step > 0 {
            k_fac = k_fac.times::<M>(wf(step));
            fac_top = fac_top.over::<M>(wf(ord - step));
        }
        let add = poch.times::<M>(fac_top).over::<M>(k_fac).times::<M>(s_pow);
        if add.high() != 0.0 {
            p1 = p1.plus(add);
            peak = peak.max(add.exponent());
        }
        let kf = wf(step);
        poch = poch
            .times::<M>(par_a.plus(ord_w.negated()).plus(kf))
            .times::<M>(par_b.plus(ord_w.negated()).plus(kf));
        s_pow = s_pow.times::<M>(s_w.negated());
    }
    let scale_p1 = sin_term.over::<M>(s_w.power::<M>(u64::from(ord)));
    p1 = p1.times::<M>(scale_p1);
    if scale_p1.high() != 0.0 {
        peak += scale_p1.exponent();
    }
    (p1, peak)
}

/// Rising factorial $\prod_{j=0}^{2m-1} (\nu - m + 1 + j)$ in `Wide` for DLMF 14.9.3.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn pochhammer_2m_wide<M: Multiplier>(nu_dw: (f64, f64), m: u32) -> Wide {
    let base_dw = f64::double_sum_norm(
        f64::double_difference_norm(nu_dw, (f64::from(m), 0.0)),
        (1.0, 0.0),
    );
    let (base, mut prod) = (Wide::new(base_dw, 0), Wide::new((1.0, 0.0), 0));
    for j in 0..(2 * m) {
        prod = prod.times::<M>(base.plus(Wide::new((f64::from(j), 0.0), 0)));
    }
    prod
}
