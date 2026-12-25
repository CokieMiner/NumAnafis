//! Fast negative half-line evaluator for binary64 real $\zeta^{(n)}(x)$ on
//! $x \in (-64, -1)$, $1 \le n \le 35$ via the merged complex-exponential
//! double-word functional-equation jet, plus shared 104-bit FMA primitives.
//!
//! Ordered top-down by execution:
//! 1. `NegFast`: 104-bit double-word jet ($N = 32, M = 16$,
//!    prime-factorized Dirichlet, $28$-bit running-envelope guard).
//! 2. Jet builders: `exp_merged_jet_fast`, `fill_stirling_log_fast`,
//!    `fill_zeta_jet_fast`.
//! 3. Shared 104-bit FMA leaf primitives: `exp_dw`, `sin_cos_half_turn_dw`.
//!
//! The proof is in `zeta_deriv_neg.md`.

use super::{
    Binary, Gamma, Kernel, Multiplier, NATURAL_LOGARITHM, Reduction, Root, Rounding, Tables,
    ZetaDeriv,
};

/// Fast 104-bit double-word merged complex-exponential jet on $x \in (-64, -1)$,
/// $1 \le n \le 35$. Outlined to keep `Binary64ZetaDeriv` stack frames compact;
/// returns `None` if projection cancels past $28$ bits.
#[derive(Clone, Copy, Debug)]
pub struct NegFast;

impl Kernel for NegFast {
    type First = f64;
    type Second = u64;
    type Third = ();
    type Output = Option<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own outlined FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, order: u64, (): ()) -> Option<f64> {
        let n_ord = usize::try_from(order).unwrap_or(0);
        let arg_w = 1.0_f64.two_sum(-x);

        let mut inv_k = [(0.0_f64, 0.0_f64); 36];
        for idx in 1..=n_ord {
            let kf = f64::from(u32::try_from(idx).unwrap_or(1));
            if let Some(slot) = inv_k.get_mut(idx) {
                *slot = M::double_reciprocal((kf, 0.0));
            }
        }

        let mut l_arr = [(0.0_f64, 0.0_f64); 36];
        fill_stirling_log_fast::<M>(arg_w, n_ord, &inv_k, &mut l_arr);

        let norm_est = l_arr[1].0.abs() + Tables::HALF_PI[0];
        let shift = norm_est.exponent() + 1;
        let step_s = 1.0_f64.scale(-shift);

        let mut f_re = [(0.0_f64, 0.0_f64); 36];
        let mut f_im = [(0.0_f64, 0.0_f64); 36];
        let mut g_env = [0.0_f64; 36];
        exp_merged_jet_fast::<M>(
            &mut l_arr, step_s, n_ord, &inv_k, &mut f_re, &mut f_im, &mut g_env,
        );

        // Reuse dead l_arr storage for the scaled zeta(w - st) jet.
        for slot in l_arr.iter_mut().take(n_ord + 1) {
            *slot = (0.0, 0.0);
        }
        fill_zeta_jet_fast::<M>(arg_w, step_s, n_ord, &inv_k, &mut l_arr);

        let mut h_re = (0.0_f64, 0.0_f64);
        let mut h_im = (0.0_f64, 0.0_f64);
        let mut total_env = 0.0_f64;
        for j_idx in 0..=n_ord {
            let re_val = f_re.get(j_idx).copied().unwrap_or_default();
            let im_val = f_im.get(j_idx).copied().unwrap_or_default();
            let gv = g_env.get(j_idx).copied().unwrap_or(0.0);
            let zval = l_arr.get(n_ord - j_idx).copied().unwrap_or_default();
            let hr = f64::double_sum(h_re, M::double_product_norm(re_val, zval));
            let hi = f64::double_sum(h_im, M::double_product_norm(im_val, zval));
            h_re = hr.0.two_sum(hr.1);
            h_im = hi.0.two_sum(hi.1);
            total_env = M::mul_add(gv, zval.0.abs(), total_env);
        }

        let (cos_dw, sin_dw) = ZetaDeriv::sin_cos_half_turn_dw::<M>((0.5 * x, 0.0));
        let t_sin = M::double_product_norm(sin_dw, h_re.0.two_sum(h_re.1));
        let t_cos = M::double_product_norm(cos_dw, h_im.0.two_sum(h_im.1));
        let combined = f64::double_sum(t_sin, t_cos);
        // 2^-28 running-envelope guard: leaves >= 61 accurate bits (>= 100 - 11 - 28).
        if combined.0.abs() < total_env * f64::from_bits(0x3e30_0000_0000_0000) {
            return None;
        }

        let (gam_hi, gam_lo) = Gamma::lgamma::<M, true>(arg_w.0, arg_w.1);
        let (xlog_hi, xlog_lo) = M::scale_double(x, Tables::LOG_TWO_PI.into());
        let [lpi_hi, lpi_lo] = Tables::LOG_PI;
        let (r1, e1) = gam_hi.two_sum(xlog_hi);
        let (r2, e2) = r1.two_sum(-lpi_hi);
        let ln_f = r2.two_sum((e1 + e2) + ((gam_lo + xlog_lo) - lpi_lo));
        let f_x = ZetaDeriv::exp_dw::<M>(ln_f);
        let factorial = Tables::ZETA_DERIV_FACTORIALS
            .get(n_ord)
            .copied()
            .unwrap_or([0.0, 0.0]);
        let inv_s_pow = 1.0_f64.scale(shift * i64::try_from(order).unwrap_or(0));
        let fac_scaled = (factorial[0] * inv_s_pow, factorial[1] * inv_s_pow);
        let scale_dw = M::double_product_norm(fac_scaled, f_x);
        let res = M::double_product_norm(scale_dw, combined.0.two_sum(combined.1));
        let out = res.0 + res.1;
        out.is_finite().then_some(out)
    }
}

/// Exponentiate the merged complex log-jet (scaling `l_arr` in place) and
/// propagate its running envelope `g_env`.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn exp_merged_jet_fast<M: Multiplier>(
    l_arr: &mut [(f64, f64); 36],
    step_s: f64,
    n_ord: usize,
    inv_k: &[(f64, f64); 36],
    f_re: &mut [(f64, f64); 36],
    f_im: &mut [(f64, f64); 36],
    g_env: &mut [f64; 36],
) {
    let mut s_pow = step_s;
    for idx in 1..=n_ord {
        if let Some(slot) = l_arr.get_mut(idx) {
            *slot = M::scale_double(f64::from(u32::try_from(idx).unwrap_or(0)) * s_pow, *slot);
        }
        s_pow *= step_s;
    }
    let l1_im = M::scale_double(step_s, Tables::HALF_PI.into());
    let l1_env = Root::sqrt(M::mul_add(l_arr[1].0, l_arr[1].0, l1_im.0 * l1_im.0)) * 1.000_01;

    f_re[0] = (1.0, 0.0);
    g_env[0] = 1.0;
    for k_idx in 1..=n_ord {
        let prev_re = f_re.get(k_idx - 1).copied().unwrap_or_default();
        let prev_im = f_im.get(k_idx - 1).copied().unwrap_or_default();
        let prev_g = g_env.get(k_idx - 1).copied().unwrap_or(0.0);
        let p1 = M::double_product_norm(l_arr[1], prev_re);
        let p2 = M::double_product_norm(l1_im, prev_im);
        let p3 = M::double_product_norm(l_arr[1], prev_im);
        let p4 = M::double_product_norm(l1_im, prev_re);
        let mut acc_re = f64::double_sum(p1, (-p2.0, -p2.1));
        let mut acc_im = f64::double_sum(p3, p4);
        let mut acc_g = l1_env * prev_g;
        for j_idx in 2..=k_idx {
            let lj = l_arr.get(j_idx).copied().unwrap_or_default();
            let re_val = f_re.get(k_idx - j_idx).copied().unwrap_or_default();
            let im_val = f_im.get(k_idx - j_idx).copied().unwrap_or_default();
            let gv = g_env.get(k_idx - j_idx).copied().unwrap_or(0.0);
            acc_re = f64::double_sum(acc_re, M::double_product_norm(lj, re_val));
            acc_im = f64::double_sum(acc_im, M::double_product_norm(lj, im_val));
            acc_g = M::mul_add(lj.0.abs(), gv, acc_g);
        }
        let ik = inv_k.get(k_idx).copied().unwrap_or_default();
        if let (Some(sr), Some(si), Some(sg)) = (
            f_re.get_mut(k_idx),
            f_im.get_mut(k_idx),
            g_env.get_mut(k_idx),
        ) {
            *sr = M::double_product_norm(acc_re.0.two_sum(acc_re.1), ik);
            *si = M::double_product_norm(acc_im.0.two_sum(acc_im.1), ik);
            *sg = acc_g * ik.0;
        }
    }
}

/// Fast double-word $l_{1} = \ln(2\pi) - \psi(w)$, $l_{k} = \zeta(k, w)/k$ ($2 \le k \le n \le 35$).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn fill_stirling_log_fast<M: Multiplier>(
    arg_w: (f64, f64),
    n_ord: usize,
    inv_k: &[(f64, f64); 36],
    out: &mut [(f64, f64); 36],
) {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "shifts is in 0..=14 for arg_w.0 > 2"
    )]
    let shifts = if arg_w.0 < 16.0 {
        Rounding::ceil(16.0 - arg_w.0) as usize
    } else {
        0
    };
    let (uh, ue) = arg_w
        .0
        .two_sum(f64::from(u32::try_from(shifts).unwrap_or(0)));
    let shifted = uh.two_sum(ue + arg_w.1);
    let inv_u = M::double_reciprocal(shifted);
    let inv_u2 = M::double_product_norm(inv_u, inv_u);

    let (ln_h, ln_l) =
        Reduction::new::<M, NATURAL_LOGARITHM>(shifted.0.to_bits()).extended_sum::<M>(shifted.1);
    let mut psi = f64::double_sum(ln_h.two_sum(ln_l), (-0.5 * inv_u.0, -0.5 * inv_u.1));
    let mut u_even = inv_u2;
    for &b_row in Tables::ZETA_DERIV_BERNOULLI_DIGAMMA.iter().take(10) {
        let term = M::double_product_norm(b_row.into(), u_even);
        psi = f64::double_sum(psi, (-term.0, -term.1));
        u_even = M::double_product_norm(u_even, inv_u2);
    }
    let l1 = f64::double_sum(Tables::LOG_TWO_PI.into(), (-psi.0, -psi.1));
    out[1] = l1.0.two_sum(l1.1);

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "m_hurwitz <= 42 for arg_w > 2 and n_ord <= 35"
    )]
    let m_hurwitz = if n_ord >= 2 {
        let nf = f64::from(u32::try_from(n_ord).unwrap_or(2));
        Rounding::ceil(M::mul_add(0.8, nf, 15.0) - arg_w.0).max(0.0) as usize
    } else {
        0
    };
    if n_ord >= 2 {
        let (uhk, uek) = arg_w
            .0
            .two_sum(f64::from(u32::try_from(m_hurwitz).unwrap_or(0)));
        let reciprocal_shifted = M::double_reciprocal(uhk.two_sum(uek + arg_w.1));
        let reciprocal_shifted2 = M::double_product_norm(reciprocal_shifted, reciprocal_shifted);
        let mut u_pow = reciprocal_shifted;
        for k_idx in 2..=n_ord {
            let ik = inv_k.get(k_idx).copied().unwrap_or_default();
            let ikm1 = inv_k.get(k_idx - 1).copied().unwrap_or_default();
            let t0 = M::double_product_norm(u_pow, M::double_product_norm(ik, ikm1));
            let uk = M::double_product_norm(u_pow, reciprocal_shifted);
            let t1 = M::double_product_norm((0.5 * uk.0, 0.5 * uk.1), ik);
            let mut val = f64::double_sum(t0, t1);
            let mut rf = (1.0_f64, 0.0_f64);
            let mut up = M::double_product_norm(u_pow, reciprocal_shifted2);
            for (m_idx, &b_row) in Tables::ZETA_DERIV_BERNOULLI.iter().take(24).enumerate() {
                let term = M::double_product_norm(b_row.into(), M::double_product_norm(rf, up));
                val = f64::double_sum(val, term);
                let f1 = f64::from(u32::try_from(k_idx + 2 * m_idx + 1).unwrap_or(0));
                rf = M::scale_double(f1 * (f1 + 1.0), rf);
                up = M::double_product_norm(up, reciprocal_shifted2);
                if term.0.abs() < val.0.abs() * f64::from_bits(0x3960_0000_0000_0000) {
                    break;
                }
            }
            if let Some(slot) = out.get_mut(k_idx) {
                *slot = val.0.two_sum(val.1);
            }
            u_pow = uk;
        }
    }

    let m_top = shifts.max(m_hurwitz);
    for j_idx in 0..m_top {
        let (wjh, wje) = arg_w
            .0
            .two_sum(f64::from(u32::try_from(j_idx).unwrap_or(0)));
        let inv_wj = M::double_reciprocal(wjh.two_sum(wje + arg_w.1));
        let mut pw = inv_wj;
        if j_idx < shifts {
            let sum = f64::double_sum(out[1], pw);
            out[1] = sum.0.two_sum(sum.1);
        }
        if j_idx < m_hurwitz {
            for k_idx in 2..=n_ord {
                pw = M::double_product_norm(pw, inv_wj);
                let ik = inv_k.get(k_idx).copied().unwrap_or_default();
                let add = M::double_product_norm(pw, ik);
                if let Some(slot) = out.get_mut(k_idx) {
                    if j_idx > 0
                        && add.0.abs() < slot.0.abs() * f64::from_bits(0x3960_0000_0000_0000)
                    {
                        break;
                    }
                    let sum = f64::double_sum(*slot, add);
                    *slot = sum.0.two_sum(sum.1);
                }
            }
        }
    }
}

/// Fast 104-bit scaled double-word $\zeta(w - st)$ jet for $w \in (2, 65)$, $n \le 35$
/// ($N = 32, M = 16$ EM for $w < 36$, prime-factorized Dirichlet prefix).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn fill_zeta_jet_fast<M: Multiplier>(
    arg_w: (f64, f64),
    step_s: f64,
    n_ord: usize,
    inv_k: &[(f64, f64); 36],
    out: &mut [(f64, f64); 36],
) {
    out[0] = (1.0, 0.0);
    let end: usize = if arg_w.0 >= 48.0 {
        9
    } else if arg_w.0 >= 36.0 {
        17
    } else {
        32
    };
    {
        // Composite factors of idx < 32 satisfy p_fac, q_fac <= 15.
        let mut pows = [(0.0_f64, 0.0_f64); 16];
        pows[1] = (1.0, 0.0);
        for idx in 2..end {
            #[expect(clippy::indexing_slicing, reason = "idx < end <= 32")]
            let log_m: (f64, f64) = Tables::ZETA_DERIV_LOGS[idx].into();
            let (p_fac, q_fac) = Tables::ZETA_DERIV_FACTOR_PAIR
                .get(idx)
                .copied()
                .unwrap_or((0, 0));
            let base = if p_fac == 0 {
                ZetaDeriv::exp_dw::<M>(M::double_product_norm((-arg_w.0, -arg_w.1), log_m))
            } else {
                M::double_product_norm(
                    pows.get(usize::from(p_fac)).copied().unwrap_or_default(),
                    pows.get(usize::from(q_fac)).copied().unwrap_or_default(),
                )
            };
            if let Some(slot) = pows.get_mut(idx) {
                *slot = base;
            }
            let step = M::scale_double(step_s, log_m);
            let mut term = base;
            for (k_idx, slot) in out.iter_mut().take(n_ord + 1).enumerate() {
                *slot = f64::double_sum(*slot, term);
                let ik = inv_k.get(k_idx + 1).copied().unwrap_or_default();
                term = M::double_product_norm(M::double_product_norm(term, step), ik);
            }
        }
    }
    if arg_w.0 >= 36.0 {
        return;
    }

    let log_n: (f64, f64) = Tables::ZETA_DERIV_LOGS[32].into();
    let (wm1_h, wm1_e) = arg_w.0.two_sum(-1.0);
    let wm1 = wm1_h.two_sum(wm1_e + arg_w.1);
    let inv_wm1 = M::double_reciprocal(wm1);
    let n_pow = ZetaDeriv::exp_dw::<M>(M::double_product_norm((-wm1.0, -wm1.1), log_n));
    let step_n = M::scale_double(step_s, log_n);

    let mut eln = [(0.0_f64, 0.0_f64); 36];
    eln[0] = (1.0, 0.0);
    for k_idx in 1..=n_ord {
        let ik = inv_k.get(k_idx).copied().unwrap_or_default();
        let prev = eln.get(k_idx - 1).copied().unwrap_or_default();
        if let Some(slot) = eln.get_mut(k_idx) {
            *slot = M::double_product_norm(M::double_product_norm(prev, step_n), ik);
        }
    }

    let mut ik_acc = M::double_product_norm(n_pow, inv_wm1);
    let bnd_base = (n_pow.0 * 0.015_625, n_pow.1 * 0.015_625);
    out[0] = f64::double_sum(out[0], f64::double_sum(ik_acc, bnd_base));
    for k_idx in 1..=n_ord {
        let ek = eln.get(k_idx).copied().unwrap_or_default();
        let num = f64::double_sum(
            M::scale_double(step_s, ik_acc),
            M::double_product_norm(n_pow, ek),
        );
        ik_acc = M::double_product_norm(num.0.two_sum(num.1), inv_wm1);
        if let Some(slot) = out.get_mut(k_idx) {
            *slot = f64::double_sum(
                *slot,
                f64::double_sum(ik_acc, M::double_product_norm(bnd_base, ek)),
            );
        }
    }
    add_bernoulli_jet_fast::<M>(arg_w, step_s, n_ord, n_pow, &eln, out);
}

/// Hybrid double-word ($m = 1 \dots 6$) and single-word ($m = 7 \dots 16$)
/// Euler–Maclaurin Bernoulli jet corrections at $N = 32$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn add_bernoulli_jet_fast<M: Multiplier>(
    arg_w: (f64, f64),
    step_s: f64,
    n_ord: usize,
    n_pow: (f64, f64),
    eln: &[(f64, f64); 36],
    out: &mut [(f64, f64); 36],
) {
    let inv_n2 = 1.0 / 1024.0;
    let mut poly = [(0.0_f64, 0.0_f64); 13];
    poly[0] = arg_w;
    poly[1] = (-step_s, 0.0);
    let mut deg: usize = 1;
    let mut n_fac = (n_pow.0 * inv_n2, n_pow.1 * inv_n2);
    for (m_idx, &b_row) in Tables::ZETA_DERIV_BERNOULLI.iter().take(6).enumerate() {
        if m_idx > 0 {
            for add in [2 * m_idx - 1, 2 * m_idx] {
                let (ch, ce) = arg_w.0.two_sum(f64::from(u32::try_from(add).unwrap_or(0)));
                let sh = ch.two_sum(ce + arg_w.1);
                let next_deg = (deg + 1).min(n_ord);
                for idx in (1..=next_deg).rev() {
                    let prev = poly.get(idx - 1).copied().unwrap_or_default();
                    let cur = poly.get(idx).copied().unwrap_or_default();
                    let t = f64::double_sum(
                        M::double_product_norm(cur, sh),
                        M::scale_double(-step_s, prev),
                    );
                    if let Some(slot) = poly.get_mut(idx) {
                        *slot = t.0.two_sum(t.1);
                    }
                }
                poly[0] = M::double_product_norm(poly[0], sh);
                deg = next_deg;
            }
            n_fac = (n_fac.0 * inv_n2, n_fac.1 * inv_n2);
        }
        let bcoeff = M::double_product_norm(b_row.into(), n_fac);
        for (k_idx, slot) in out.iter_mut().take(n_ord + 1).enumerate() {
            let max_r = k_idx.min(deg);
            let mut conv = (0.0_f64, 0.0_f64);
            for r_idx in 0..=max_r {
                let pr = poly.get(r_idx).copied().unwrap_or_default();
                let ek = eln.get(k_idx - r_idx).copied().unwrap_or_default();
                conv = f64::double_sum(conv, M::double_product_norm(pr, ek));
            }
            *slot = f64::double_sum(
                *slot,
                M::double_product_norm(bcoeff, conv.0.two_sum(conv.1)),
            );
        }
    }
    let mut poly_sw = [0.0_f64; 33];
    for (dst, &src) in poly_sw.iter_mut().zip(poly.iter()) {
        *dst = src.0 + src.1;
    }
    let mut n_fac_sw = n_fac.0 + n_fac.1;
    for m_idx in 6..16 {
        for add in [2 * m_idx - 1, 2 * m_idx] {
            let sh = arg_w.0 + f64::from(u32::try_from(add).unwrap_or(0));
            let next_deg = (deg + 1).min(n_ord);
            for idx in (1..=next_deg).rev() {
                let prev = poly_sw.get(idx - 1).copied().unwrap_or(0.0);
                let cur = poly_sw.get(idx).copied().unwrap_or(0.0);
                if let Some(slot) = poly_sw.get_mut(idx) {
                    *slot = M::mul_add(cur, sh, -(step_s * prev));
                }
            }
            poly_sw[0] *= sh;
            deg = next_deg;
        }
        n_fac_sw *= inv_n2;
        let b_hi = Tables::ZETA_DERIV_BERNOULLI
            .get(m_idx)
            .copied()
            .unwrap_or([0.0; 2])[0];
        let bcoeff = b_hi * n_fac_sw;
        for (k_idx, slot) in out.iter_mut().take(n_ord + 1).enumerate() {
            let max_r = k_idx.min(deg);
            let mut conv = 0.0_f64;
            for r_idx in 0..=max_r {
                let pr = poly_sw.get(r_idx).copied().unwrap_or(0.0);
                let ek = eln.get(k_idx - r_idx).copied().unwrap_or_default().0;
                conv = M::mul_add(pr, ek, conv);
            }
            *slot = f64::double_sum(*slot, (bcoeff * conv, 0.0));
        }
    }
}

impl ZetaDeriv {
    /// 104-bit FMA double-word $e^{h + l}$ for $|h| \le 650$ via `Tables::EXP_TABLE`
    /// ($|r| \le \ln 2 / 256$, degree-$9$ Taylor remainder $\le 2^{-107.1}$).
    #[inline(always)]
    pub fn exp_dw<M: Multiplier>((hi, lo): (f64, f64)) -> (f64, f64) {
        const ROUND_SHIFT: f64 = f64::from_bits(0x4338_0000_0000_0000);
        let [inv_step, l0, l1, l2] = Tables::EXP_NATURAL;
        let shifted = M::mul_add(hi, inv_step, ROUND_SHIFT);
        let k_f = shifted - ROUND_SHIFT;
        let k_int = shifted
            .to_bits()
            .wrapping_sub(ROUND_SHIFT.to_bits())
            .cast_signed();
        let q = k_int >> 7;
        let idx = usize::try_from(k_int & 127).unwrap_or(0);
        let r0 = M::mul_add(-k_f, l0, hi);
        let (r1, e1) = r0.two_sum(-(k_f * l1));
        let r = r1.two_sum(e1 + M::mul_add(-k_f, l2, lo));

        let r2 = M::double_product_norm(r, r);
        let r3 = M::double_product_norm(r2, r);
        let r4 = M::double_product_norm(r2, r2);
        let inv3 = M::double_reciprocal((3.0, 0.0));
        let s34 = f64::double_sum((0.5 * r3.0, 0.5 * r3.1), (0.125 * r4.0, 0.125 * r4.1));
        let t34 = M::double_product_norm(inv3, s34.0.two_sum(s34.1));
        let rh = r.0;
        let [e5, e6, e7, e8, e9] = Tables::ZETA_DERIV_EXP_TAIL;
        let tail = (r4.0 * rh)
            * M::mul_add(
                rh,
                M::mul_add(rh, M::mul_add(rh, M::mul_add(rh, e9, e8), e7), e6),
                e5,
            );
        let p_lo = f64::double_sum(t34, (tail, 0.0));
        let p_mid = f64::double_sum((0.5 * r2.0, 0.5 * r2.1), p_lo.0.two_sum(p_lo.1));
        let erm1_u = f64::double_sum(r, p_mid.0.two_sum(p_mid.1));
        let erm1 = erm1_u.0.two_sum(erm1_u.1);
        let [t_bits, d_bits] = Tables::EXP_TABLE
            .get(idx)
            .copied()
            .unwrap_or([0x3ff0_0000_0000_0000, 0]);
        let (t, d) = (f64::from_bits(t_bits), f64::from_bits(d_bits));
        let corr_u = f64::double_sum(erm1, d.two_sum(d * erm1.0));
        let res = f64::double_sum((t, 0.0), M::scale_double(t, corr_u.0.two_sum(corr_u.1)));
        let norm = res.0.two_sum(res.1);
        (norm.0.scale(q), norm.1.scale(q))
    }

    /// 104-bit FMA double-word $(\cos(\pi t), \sin(\pi t))$ via `Tables::SINE_TABLE`
    /// ($|y| \le \pi/128$, degree-$12/11$ Taylor remainders $\le 2^{-102}$).
    #[inline(always)]
    pub fn sin_cos_half_turn_dw<M: Multiplier>(
        (t_hi, t_lo): (f64, f64),
    ) -> ((f64, f64), (f64, f64)) {
        const ROUND_SHIFT: f64 = f64::from_bits(0x4338_0000_0000_0000);
        let shifted_w = t_hi + ROUND_SHIFT;
        let whole = shifted_w - ROUND_SHIFT;
        let odd_offset = if shifted_w.to_bits() & 1 != 0 {
            64_i64
        } else {
            0_i64
        };
        let (rem_h, rem_l) = (t_hi - whole).two_sum(t_lo);
        let (sc_h, sc_l) = (rem_h * 64.0, rem_l * 64.0);
        let shifted_k = sc_h + ROUND_SHIFT;
        let k_f = shifted_k - ROUND_SHIFT;
        let (fh, fl) = (sc_h - k_f).two_sum(sc_l);
        let y = M::double_product_norm((fh, fl), Tables::REDUCTION_SPACING.into());
        let y2 = M::double_product_norm(y, y);
        let y3 = M::double_product_norm(y2, y);
        let y4 = M::double_product_norm(y2, y2);
        let y5 = M::double_product_norm(y4, y);
        let y6 = M::double_product_norm(y4, y2);
        let inv45 = M::double_reciprocal((45.0, 0.0));

        let [c8, c10, c12] = Tables::ZETA_DERIV_COS_TAIL;
        let cm_u = f64::double_sum(M::scale_double(1.875, y4), (-0.0625 * y6.0, -0.0625 * y6.1));
        let c_mid = M::double_product_norm(inv45, cm_u.0.two_sum(cm_u.1));
        let c_tail = (y4.0 * y4.0) * M::mul_add(y2.0, M::mul_add(y2.0, c12, c10), c8);
        let c_lo = f64::double_sum(c_mid, (c_tail, 0.0));
        let c_hi = f64::double_sum((-0.5 * y2.0, -0.5 * y2.1), c_lo.0.two_sum(c_lo.1));
        let cos_u = f64::double_sum((1.0, 0.0), c_hi.0.two_sum(c_hi.1));
        let cos_y = cos_u.0.two_sum(cos_u.1);

        let [s7, s9, s11] = Tables::ZETA_DERIV_SIN_TAIL;
        let sm_u = f64::double_sum(M::scale_double(-7.5, y3), M::scale_double(0.375, y5));
        let s_mid = M::double_product_norm(inv45, sm_u.0.two_sum(sm_u.1));
        let s_tail = (y6.0 * y.0) * M::mul_add(y2.0, M::mul_add(y2.0, s11, s9), s7);
        let s_lo = f64::double_sum(s_mid, (s_tail, 0.0));
        let sin_u = f64::double_sum(y, s_lo.0.two_sum(s_lo.1));
        let sin_y = sin_u.0.two_sum(sin_u.1);

        let k_int = shifted_k
            .to_bits()
            .wrapping_sub(ROUND_SHIFT.to_bits())
            .cast_signed();
        let idx = usize::try_from((k_int + odd_offset) & 127).unwrap_or(0);
        let s_tab: (f64, f64) = Tables::SINE_TABLE
            .get(idx)
            .copied()
            .unwrap_or([0.0; 2])
            .into();
        let c_tab: (f64, f64) = Tables::SINE_TABLE
            .get((idx + 32) & 127)
            .copied()
            .unwrap_or([0.0; 2])
            .into();
        let cos_t = f64::double_sum(
            M::double_product_norm(c_tab, cos_y),
            M::double_product_norm((-s_tab.0, -s_tab.1), sin_y),
        );
        let sin_t = f64::double_sum(
            M::double_product_norm(s_tab, cos_y),
            M::double_product_norm(c_tab, sin_y),
        );
        (cos_t.0.two_sum(cos_t.1), sin_t.0.two_sum(sin_t.1))
    }
}
