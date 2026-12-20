//! Cold paths and shared `Wide` building blocks for real Riemann zeta
//! derivatives $\zeta^{(n)}(x)$ across all finite $x \ne 1$ and
//! $1 \le n \le 2^{63} - 1$.
//!
//! Covers:
//! - Certified pole-dominance evaluation and overflow ($|x - 1| \le R_{\text{pole}}(n)$,
//!   all $n \ge 20$ up to $2^{63} - 1$).
//! - `Wide` Stieltjes evaluation on $|x - 1| \le 2$ for $1 \le n \le 26$ when
//!   $|x - 1|^{n + 1}$ exceeds double-word exponent range.
//! - Positive tail $x > 3$ for $x \ge 64$ or $n \ge 36$: unimodal overflow and
//!   underflow gates, 4-word `Quad`-exponent peak evaluation for $n \ge 50000$
//!   (single term $k = 15$ for $n \ge 500000$), active Dirichlet window for
//!   $n \ge 1500$ or $x \ge 180$, and `Wide` differentiated Euler–Maclaurin
//!   ($N = 32, M = 16$ on $(3, 64)$; $N = 64, M = 20$ on $[64, 180)$).
//! - Negative half-line $x < -1$ outside $R_{\text{pole}}(n)$, delegated to
//!   `ZetaDeriv::neg_cold`.
//!
//! The proof is in `zeta_deriv_cold.md`, and `zeta_deriv.py` certifies all
//! thresholds, constants, and remainders.

use super::{
    Binary, ComplexZetaCold, Dekker, Gamma, Multiplier, Power, Quad, Rounding, Tables, Wide,
    ZetaDeriv,
};

/// Sign bit of a binary64 word.
const SIGN: u64 = 0x8000_0000_0000_0000;

impl ZetaDeriv {
    /// Cold evaluation of finite real $\zeta^{(n)}(x)$ ($x \ne 1$, $n \ge 1$).
    #[cold]
    #[inline(never)]
    pub fn complete(x: f64, order: u64) -> f64 {
        let odd = order & 1 != 0;
        let tail_sign = if odd { SIGN } else { 0 };
        let (d_hi, d_lo) = x.two_sum(-1.0);
        let radius = d_hi.abs();

        // 1. Pole-dominance region (|x - 1| <= R_pole(n), n >= 20).
        if order >= 20 && radius <= Self::pole_radius(order) {
            let res_sign = if x < 1.0 { SIGN } else { tail_sign };
            if order >= 600 {
                return f64::from_bits(f64::INFINITY.to_bits() | res_sign);
            }
            let abs_d = if d_hi < 0.0 {
                (-d_hi, -d_lo)
            } else {
                (d_hi, d_lo)
            };
            let val = Self::factorial_wide(order)
                .over(Self::pow_wide(abs_d, order + 1))
                .round();
            return f64::from_bits(val.to_bits() | res_sign);
        }

        // 2. Remaining Stieltjes disk |x - 1| <= 2 (1 <= n <= 26, small |x - 1|).
        // The order bound is what keeps the 52-row Stieltjes table in range:
        // pole_radius(n) >= 2 from n = 27 makes branch 1 win there.
        if order <= 26 && radius <= 2.0 {
            return stieltjes_wide((d_hi, d_lo), order);
        }

        // 3. Positive tail x > 3 (every term has sign (-1)^n, zero cancellation).
        if x > 1.0 {
            let mag = positive_cold(x, order);
            return f64::from_bits(mag.to_bits() | tail_sign);
        }

        // 4. Negative half-line x < -1 outside R_pole(n).
        Self::neg_cold(x, order, 1.0)
    }
}

/// `Wide` Pole + Stieltjes on $|x - 1| \le 2$ for $1 \le n \le 26$ (handles $|x - 1| < 2^{-19}$).
fn stieltjes_wide(delta: (f64, f64), order: u64) -> f64 {
    // Caller guarantees $1 \le n \le 26$: `complete` routes $n \ge 27$ to the
    // pole-dominance branch on this disk.
    debug_assert!(
        (1..=26).contains(&order),
        "Caller guarantees 1 <= n <= 26 for the Stieltjes sum"
    );
    let n_ord = usize::try_from(order).unwrap_or(0);
    let pole_base = Wide::new((1.0, 0.0), 0).over(ZetaDeriv::pow_wide(delta, order + 1));
    let pole_signed = if order & 1 != 0 {
        pole_base.negated()
    } else {
        pole_base
    };
    #[expect(
        clippy::indexing_slicing,
        reason = "pole dominance covers |x - 1| <= 2 from n = 27, so n_ord <= 26"
    )]
    let lead: (f64, f64) = Tables::ZETA_DERIV_STIELTJES[n_ord].into();
    let mut sum = Wide::new(lead, 0);
    let delta_w = Wide::new(delta, 0);
    let mut delta_pow = Wide::new((1.0, 0.0), 0);
    let mut binom = 1.0_f64;
    let limit = 52_usize.saturating_sub(n_ord);
    for j_idx in 1..limit {
        delta_pow = delta_pow.times(delta_w);
        binom = (binom * f64::from(u32::try_from(n_ord + j_idx).unwrap_or(0)))
            / f64::from(u32::try_from(j_idx).unwrap_or(1));
        #[expect(
            clippy::indexing_slicing,
            reason = "limit = 52 - n_ord keeps n_ord + j_idx <= 51"
        )]
        let coeff: (f64, f64) = Tables::ZETA_DERIV_STIELTJES[n_ord + j_idx].into();
        let term = Wide::new(Dekker::scale_double(binom, coeff), 0).times(delta_pow);
        sum = sum.plus(term);
        if j_idx >= 6 && term.exponent() < pole_signed.exponent() - 90 {
            break;
        }
    }
    let fac = ZetaDeriv::factorial_wide(order);
    fac.times(pole_signed.plus(sum)).round()
}

/// Magnitude $|\zeta^{(n)}(x)|$ for real $x > 3$, $1 \le n \le 2^{63} - 1$.
fn positive_cold(x: f64, order: u64) -> f64 {
    if order >= 500_000 {
        let (eh, el) = ZetaDeriv::peak_exponent_dw(2, order, x);
        if eh > 712.0 {
            return f64::INFINITY;
        }
        if eh < -748.0 {
            return 0.0;
        }
        return ZetaDeriv::exp_wide(eh, el).round();
    }

    if order >= 50_000 {
        let (e15, _) = ZetaDeriv::peak_exponent_dw(2, order, x);
        if e15 > 712.0 {
            return f64::INFINITY;
        }
        let (nh, nl) = ZetaDeriv::split_u64(order);
        if x > Dekker::mul_add(0.3679, nh + nl, 300.0) {
            return 0.0;
        }
        let mut sum = Wide::new((0.0, 0.0), 0);
        for idx in 0..6 {
            let (eh, el) = ZetaDeriv::peak_exponent_dw(idx, order, x);
            if eh > e15 - 60.0 {
                sum = sum.plus(ZetaDeriv::exp_wide(eh, el));
            }
        }
        return sum.round();
    }

    if order >= 1500 {
        return positive_dirichlet_window(x, order, 8.0);
    }

    let nf = f64::from(u32::try_from(order).unwrap_or(0));
    if x > Dekker::mul_add(0.3679, nf, 1100.0) {
        return 0.0;
    }
    if x >= 180.0 || (nf < 1.8 * x && x >= Dekker::mul_add(0.7, nf, 23.5)) {
        return positive_dirichlet_window(x, order, 5.8);
    }
    positive_em_wide(x, order)
}

/// Active Dirichlet window in `Wide` around $k_{\ast} = \operatorname{round}(e^{n/x})$.
fn positive_dirichlet_window(x: f64, order: u64, max_ratio: f64) -> f64 {
    let nf = f64::from(u32::try_from(order).unwrap_or(0));
    if nf > max_ratio * x {
        return f64::INFINITY;
    }
    if x > Dekker::mul_add(0.3679, nf, 1100.0) {
        return 0.0;
    }
    let t_star = Power::exponential_wide::<Dekker>(nf / x, 0.0);
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "t_star <= exp(8) < 2982 fits cleanly in usize"
    )]
    let k_star = (Rounding::round(t_star) as usize).max(2);
    let (p_hi, p_lo) = ZetaDeriv::dirichlet_term_exp(k_star, (0.0, nf), x).0;
    let peak = p_hi + p_lo;
    if peak > 712.0 {
        return f64::INFINITY;
    }
    if peak < -760.0 {
        return 0.0;
    }
    let mut sum = ZetaDeriv::exp_wide(p_hi, p_lo);
    let mut up = k_star + 1;
    while up <= 10_000 {
        let (eh, el) = ZetaDeriv::dirichlet_term_exp(up, (0.0, nf), x).0;
        if eh + el < peak - 62.0 {
            break;
        }
        sum = sum.plus(ZetaDeriv::exp_wide(eh, el));
        up += 1;
    }
    let mut down = k_star;
    while down > 2 {
        down -= 1;
        let (eh, el) = ZetaDeriv::dirichlet_term_exp(down, (0.0, nf), x).0;
        if eh + el < peak - 62.0 {
            break;
        }
        sum = sum.plus(ZetaDeriv::exp_wide(eh, el));
    }
    sum.round()
}

/// Differentiated Euler–Maclaurin in `Wide` for real $x \in (3, 180)$ and $1 \le n < 1500$.
fn positive_em_wide(x: f64, order: u64) -> f64 {
    let nf = f64::from(u32::try_from(order).unwrap_or(0));
    let delta = x.two_sum(-1.0);

    let (ln_fac_hi, ln_fac_lo) = log_factorial_dw(order);
    let (log_delta_hi, log_delta_lo) = ZetaDeriv::ln_dw_pair(delta);
    let (p_hi, p_lo) = Dekker::scale_double(nf + 1.0, (log_delta_hi, log_delta_lo));
    let ln_int_est = (ln_fac_hi - p_hi) + (ln_fac_lo - p_lo);
    if ln_int_est > 715.0 && (x - 1.0) <= nf {
        return f64::INFINITY;
    }

    let (cutoff, m_terms): (usize, usize) = if x >= 64.0 { (64, 20) } else { (32, 16) };
    let mut sum = Wide::new((0.0, 0.0), 0);
    for idx in 2..cutoff {
        let (eh, el) = ZetaDeriv::dirichlet_term_exp(idx, (0.0, nf), x).0;
        sum = sum.plus(ZetaDeriv::exp_wide(eh, el));
    }

    #[expect(clippy::indexing_slicing, reason = "cutoff is 32 or 64")]
    let log_cut: (f64, f64) = Tables::ZETA_DERIV_LOGS[cutoff].into();
    let width_pair = Dekker::double_product_norm(delta, log_cut);
    let width_val = Wide::new(width_pair, 0);
    let mut term = Wide::new((1.0, 0.0), 0);
    let mut isum = term;
    for step in 1..=order {
        let step_f = f64::from(u32::try_from(step).unwrap_or(1));
        term = term.times(width_val).over(Wide::new((step_f, 0.0), 0));
        isum = isum.plus(term);
    }
    let (diff_hi, diff_err) = ln_fac_hi.two_sum(-p_hi);
    let (int_hi, int_err) = diff_hi.two_sum(-width_pair.0);
    let int_lo = (diff_err + int_err) + ((ln_fac_lo - p_lo) - width_pair.1);
    let (li_fin_h, li_fin_l) = int_hi.two_sum(int_lo);
    sum = sum.plus(ZetaDeriv::exp_wide(li_fin_h, li_fin_l).times(isum));

    let (bh, bl) = ZetaDeriv::dirichlet_term_exp(cutoff, (0.0, nf), x).0;
    sum = sum.plus(ZetaDeriv::exp_wide(bh, bl).scale(-1));

    let (b0_h, b0_l) = ZetaDeriv::dirichlet_term_exp(cutoff, (0.0, nf), x - 1.0).0;
    let base_scale = ZetaDeriv::exp_wide(b0_h, b0_l);
    sum.plus(em_bernoulli_wide(
        x, order, cutoff, m_terms, log_cut, base_scale,
    ))
    .round()
}

/// `Wide` Euler–Maclaurin Bernoulli corrections ($m = 1, \dots, M \le 20$).
fn em_bernoulli_wide(
    x: f64,
    order: u64,
    cutoff: usize,
    m_terms: usize,
    log_cut: (f64, f64),
    base_scale: Wide,
) -> Wide {
    let zero = Wide::new((0.0, 0.0), 0);
    let cut_f = f64::from(u32::try_from(cutoff).unwrap_or(1));
    let inv_n2 = Wide::new((1.0 / (cut_f * cut_f), 0.0), 0);
    let inv_neg_ln = Wide::new((1.0, 0.0), 0).over(Wide::new((-log_cut.0, -log_cut.1), 0));

    let mut poly = [zero; 40];
    poly[0] = Wide::new((x, 0.0), 0);
    poly[1] = Wide::new((1.0, 0.0), 0);
    let mut deg: usize = 1;
    let mut n_fac = base_scale.times(inv_n2);
    let mut acc = zero;

    for (m_idx, &b_row) in Tables::ZETA_DERIV_BERNOULLI
        .iter()
        .take(m_terms)
        .enumerate()
    {
        if m_idx > 0 {
            for add in [2 * m_idx - 1, 2 * m_idx] {
                let shift = Wide::new(x.two_sum(f64::from(u32::try_from(add).unwrap_or(0))), 0);
                for idx in (1..=(deg + 1)).rev() {
                    let prev = poly.get(idx - 1).copied().unwrap_or(zero);
                    let cur = poly.get(idx).copied().unwrap_or(zero);
                    if let Some(slot) = poly.get_mut(idx) {
                        *slot = cur.times(shift).plus(prev);
                    }
                }
                poly[0] = poly[0].times(shift);
                deg += 1;
            }
            n_fac = n_fac.times(inv_n2);
        }
        let max_r = deg.min(usize::try_from(order).unwrap_or(usize::MAX));
        let mut bsum = zero;
        let mut fall = Wide::new((1.0, 0.0), 0);
        let mut pw = Wide::new((1.0, 0.0), 0);
        for idx in 0..=max_r {
            let pr = poly.get(idx).copied().unwrap_or(zero);
            bsum = bsum.plus(fall.times(pw).times(pr));
            let factor =
                f64::from(u32::try_from(order - u64::try_from(idx).unwrap_or(0)).unwrap_or(0));
            fall = fall.times(Wide::new((factor, 0.0), 0));
            pw = pw.times(inv_neg_ln);
        }
        acc = acc.plus(Wide::new(b_row.into(), 0).times(n_fac).times(bsum));
    }
    acc
}

/// Double-word $\ln(n!)$ for $1 \le n < 1500$.
fn log_factorial_dw(order: u64) -> (f64, f64) {
    if let Some(&row) =
        Tables::ZETA_DERIV_FACTORIALS.get(usize::try_from(order).unwrap_or(usize::MAX))
    {
        return ZetaDeriv::ln_dw_pair(row.into());
    }
    let arg = f64::from(u32::try_from(order + 1).unwrap_or(0));
    Gamma::stirling::<Dekker, true>(arg, 0.0)
}

impl ZetaDeriv {
    /// Certified pole-dominance radius $R_{\text{pole}}(n)$ where
    /// $|h^{(n)}(z)| < 2^{-68}\cdot n!/|z - 1|^{n + 1}$ (`zeta_deriv.py`).
    pub fn pole_radius(order: u64) -> f64 {
        if order < 20 {
            0.0
        } else if order < 27 {
            1.0
        } else if order < 50 {
            2.0
        } else {
            let (hi, lo) = Self::split_u64(order);
            let nf = hi + lo;
            let (lh, ll) = ComplexZetaCold::ln_dw(nf);
            // 0.199 stays strictly below the certified 0.20 * n / ln(n) despite rounding.
            (0.199 * nf) / (lh + ll)
        }
    }

    /// Exact split of `u64` into two non-overlapping exact `f64` values ($v_{h} + v_{l} = v$).
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "Each 32-bit half converts exactly to f64"
    )]
    #[inline]
    pub const fn split_u64(val: u64) -> (f64, f64) {
        let hi = (val & 0xffff_ffff_0000_0000) as f64;
        let lo = (val & 0x0000_0000_ffff_ffff) as f64;
        (hi, lo)
    }

    /// 104-bit double-word $\ln(v_{h} + v_{l})$ for a positive normalized double word.
    pub fn ln_dw_pair((vh, vl): (f64, f64)) -> (f64, f64) {
        let (hi, lo) = ComplexZetaCold::ln_dw(vh);
        let sum = f64::double_sum((hi, lo), (vl / vh, 0.0));
        sum.0.two_sum(sum.1)
    }

    /// Exact-to-$2^{-90}$ `Wide` factorial $n!$ for $0 \le n \le 600$.
    pub fn factorial_wide(order: u64) -> Wide {
        debug_assert!(order <= 600, "Caller guarantees 0 <= n <= 600");
        if let Some(&row) =
            Tables::ZETA_DERIV_FACTORIALS.get(usize::try_from(order).unwrap_or(usize::MAX))
        {
            return Wide::new(row.into(), 0);
        }
        let mut acc = Wide::new(Tables::ZETA_DERIV_FACTORIALS[35].into(), 0);
        for factor in 36..=order {
            acc = acc.times(Wide::new(
                (f64::from(u32::try_from(factor).unwrap_or(0)), 0.0),
                0,
            ));
        }
        acc
    }

    /// Positive `Wide` integer power $(a_{h} + a_{l})^{p}$ by binary exponentiation.
    pub fn pow_wide(base: (f64, f64), mut power: u64) -> Wide {
        let mut acc = Wide::new((1.0, 0.0), 0);
        let mut cur = Wide::new(base, 0);
        while power != 0 {
            if power & 1 != 0 {
                acc = acc.times(cur);
            }
            power >>= 1;
            if power != 0 {
                cur = cur.times(cur);
            }
        }
        acc
    }

    /// 104-bit `Wide` exponential $\exp(e_{h} + e_{l})$ for arbitrary finite double-word exponent.
    pub fn exp_wide(eh: f64, el: f64) -> Wide {
        let total = eh + el;
        if total > 1_000_000.0 {
            return Wide::new((1.0, 0.0), 1_000_000);
        }
        if total < -1_000_000.0 {
            return Wide::new((0.0, 0.0), 0);
        }
        let k_f = Rounding::round(total * Tables::ZETA_DERIV_INV_LN_2);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "|total| <= 1e6 so |k_f| < 1.5e6 fits cleanly in i64"
        )]
        let shift = k_f as i64;
        let (kl_hi, kl_lo) = Dekker::scale_double(k_f, Tables::LN_2.into());
        let (rh, re) = eh.two_sum(-kl_hi);
        let (red_h, red_l) = rh.two_sum(re + (el - kl_lo));
        // Scale by 2^-4 so |u| <= ln(2)/32 < 0.0217; 13-term Wide Taylor has |R| < 2^-113.8.
        let step_u = Wide::new((red_h, red_l), -4);
        let mut sum = Wide::new((1.0, 0.0), 0);
        let mut term = sum;
        for step in 1_u32..=13 {
            term = term
                .times(step_u)
                .over(Wide::new((f64::from(step), 0.0), 0));
            sum = sum.plus(term);
        }
        sum = sum.times(sum);
        sum = sum.times(sum);
        sum = sum.times(sum);
        sum = sum.times(sum);
        sum.scale(shift)
    }

    /// Compute $n\ln\ln k - x\ln k$ for $k = 13 + \text{idx}$ ($\text{idx} \in 0..6$)
    /// in 256-bit `Quad` arithmetic, returning `(hi, lo)` with $> 140$ bits accuracy
    /// all the way to $n = 2^{63} - 1$.
    pub fn peak_exponent_dw(idx: usize, order: u64, x: f64) -> (f64, f64) {
        #[expect(clippy::indexing_slicing, reason = "idx < 6 selects k = 13 + idx")]
        let [ln0, ln1, ln2, ln3] = Tables::ZETA_DERIV_PEAK_LN[idx];
        #[expect(clippy::indexing_slicing, reason = "idx < 6 selects k = 13 + idx")]
        let [ll0, ll1, ll2, ll3] = Tables::ZETA_DERIV_PEAK_LNLN[idx];
        let ln_q = Quad::from_f64(ln0)
            .add(Quad::from_f64(ln1))
            .add(Quad::from_f64(ln2))
            .add(Quad::from_f64(ln3));
        let lnln_q = Quad::from_f64(ll0)
            .add(Quad::from_f64(ll1))
            .add(Quad::from_f64(ll2))
            .add(Quad::from_f64(ll3));
        let diff = Quad::from_u64(order)
            .mul(lnln_q)
            .add(Quad::from_f64(x).mul(ln_q).negated());
        let hi = diff.round();
        if !hi.is_finite() {
            return (hi, 0.0);
        }
        let lo = diff.add(Quad::from_f64(hi).negated()).round();
        (hi, lo)
    }

    /// Double-word $(n\ln\ln k - x\ln k, \ln k)$ for split order `(nh, nl)` and $2 \le k \le 4\cdot 10^{6}$.
    pub fn dirichlet_term_exp(
        idx: usize,
        (nh, nl): (f64, f64),
        x: f64,
    ) -> ((f64, f64), (f64, f64)) {
        let log_k: (f64, f64) = if let Some(&row) = Tables::ZETA_DERIV_LOGS.get(idx) {
            row.into()
        } else {
            ComplexZetaCold::ln_dw(f64::from(u32::try_from(idx).unwrap_or(2)))
        };
        let iter_log = Self::ln_dw_pair(log_k);
        let n_log = if nh == 0.0 {
            Dekker::scale_double(nl, iter_log)
        } else {
            f64::double_sum(
                Dekker::scale_double(nh, iter_log),
                Dekker::scale_double(nl, iter_log),
            )
        };
        let (eh, el) = f64::double_sum(n_log, Dekker::scale_double(-x, log_k));
        (eh.two_sum(el), log_k)
    }
}
