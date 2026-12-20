//! Complex merged functional-equation jets for $\zeta^{(n)}(x + iy)$
//! ($x < -1/2$, $y > 0$, $1 \le n \le 600$) and shared `[Wide; 2]` jet
//! primitives (`stirling_log_jet`, `exp_jet`, `convolve`).
//!
//! Ordered top-down by execution:
//! 1. `ComplexZetaDeriv::lhp_jet` and `ComplexZetaDeriv::rhp_jet`:
//!    functional-equation and direct Euler–Maclaurin `Wide` jets.
//! 2. `fill_complex_zeta_jet` and `add_em_bernoulli_jet_wide`: scaled
//!    $\zeta(w - s\tau)$ jet via direct Dirichlet or certified 5-tier EM.
//! 3. Shared `[Wide; 2]` jet building blocks on `ComplexZetaDeriv`:
//!    `stirling_log_jet`, `exp_jet`, `convolve` (reused by `rs_eval`).
//!
//! The proof is in `complex_zeta_deriv_jet.md`.

use crate::types::Complex;

use super::{
    Binary, ComplexZetaDeriv, Dekker, Multiplier, Root, Rounding, Tables, Wide, ZetaDeriv,
};

impl ComplexZetaDeriv {
    /// Merged complex-exponential LHP functional-equation jet for $x < -1/2$, $y > 0$,
    /// $\max(1 - x, y) \ge 12$, $1 \le n \le 600$. Returns `None` if the augmented
    /// running error envelope exponent exceeds the result exponent by more than $26$,
    /// or for $n > 35$ in the Euler–Maclaurin regime.
    #[cold]
    #[inline(never)]
    pub fn lhp_jet(x: f64, y: f64, order: u64) -> Option<Complex<f64>> {
        let zero = Wide::new((0.0, 0.0), 0);
        let n_ord = usize::try_from(order).unwrap_or(0);
        let w_re = 1.0_f64.two_sum(-x);
        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        let dirichlet_edge = Dekker::mul_add(0.7, nf, 24.5);
        if w_re.0 < dirichlet_edge && (n_ord > 35 || y > 256.0) {
            return None;
        }

        let (mut l_re, mut l_im, mut l_err) = ([zero; 601], [zero; 601], [zero; 601]);
        Self::stirling_log_jet(
            w_re,
            -y,
            n_ord,
            (0.0, 0.0),
            &mut l_re,
            &mut l_im,
            &mut l_err,
        );

        // Exact power-of-two scale s = 2^{-shift}.
        let l1_abs = ZetaDeriv::hypot_f64::<Dekker>(l_re[1].round().abs(), l_im[1].round().abs());
        let shift = (l1_abs + Tables::HALF_PI[0]).exponent() + 1;
        let step_s = 1.0_f64.scale(-shift);

        let (mut f_re, mut f_im, mut g_env) = ([zero; 601], [zero; 601], [zero; 601]);
        Self::exp_jet(
            &l_re, &l_im, &l_err, shift, n_ord, &mut f_re, &mut f_im, &mut g_env,
        );

        let (mut z_re, mut z_im, mut zav) = ([zero; 601], [zero; 601], [zero; 601]);
        let mut eln = [zero; 601];
        let _ = fill_complex_zeta_jet(
            w_re, y, step_s, n_ord, &mut eln, &mut z_re, &mut z_im, &mut zav,
        );
        let (h_re, h_im, total_env) =
            Self::convolve(&f_re, &f_im, &g_env, &z_re, &z_im, &zav, n_ord);

        let (comb_re, comb_im, comb_env) = if y >= 24.0 {
            (h_re, h_im, total_env)
        } else {
            // 0 < y < 24: pair H_- - e^{i*pi*z} H_+, reusing z and f buffers.
            l_im[1] = l_im[1].plus(Wide::new(Tables::PI.into(), 0));
            Self::exp_jet(
                &l_re, &l_im, &l_err, shift, n_ord, &mut f_re, &mut f_im, &mut g_env,
            );
            let (pos_re, pos_im, pos_env) =
                Self::convolve(&f_re, &f_im, &g_env, &z_re, &z_im, &zav, n_ord);
            let neg_py = Dekker::scale_double(-y, Tables::PI.into());
            let decay = ZetaDeriv::exp_wide(neg_py.0, neg_py.1);
            let (cx, sx) = Self::unit_half_turn_wide((x, 0.0));
            let [sub_re, sub_im] =
                Wide::complex_product([decay.times(cx), decay.times(sx)], [pos_re, pos_im]);
            (
                h_re.plus(sub_re.negated()),
                h_im.plus(sub_im.negated()),
                total_env.plus(decay.times(pos_env)),
            )
        };

        let comb_norm = comb_re.size().plus(comb_im.size());
        if comb_norm.high() == 0.0 || comb_env.exponent() > comb_norm.exponent() + 26 {
            return None;
        }
        let [prod_re, prod_im] =
            Wide::complex_product(Self::h_minus((x, 0.0), (y, 0.0)), [comb_re, comb_im]);
        let fac = ZetaDeriv::factorial_wide(order);
        let scale_exp = shift * i64::try_from(order).unwrap_or(0);
        let fin_re = prod_re.times(fac).scale(scale_exp);
        let fin_im = prod_im.times(fac).scale(scale_exp);
        let (re, im) = (fin_re.round(), fin_im.round());
        if re.is_finite() && im.is_finite() {
            return Some(Complex { re, im });
        }
        let max_exp = fin_re.size().exponent().max(fin_im.size().exponent());
        let safe_gap = 45 + (comb_env.exponent() - comb_norm.exponent()).max(0);
        let classify = |comp: Wide, rounded: f64| -> f64 {
            if comp.high() == 0.0 || comp.exponent() < max_exp - safe_gap {
                f64::NAN
            } else {
                rounded
            }
        };
        Some(Complex {
            re: classify(fin_re, re),
            im: classify(fin_im, im),
        })
    }

    /// Direct complex Euler–Maclaurin jet on $\operatorname{Re} z \ge -1/2$, $0 < y \le 256$,
    /// $1 \le n \le 35$. Returns `None` if the augmented envelope exponent exceeds the
    /// result exponent by more than $26$ ($88 - 62$).
    #[cold]
    #[inline(never)]
    pub fn rhp_jet(x: f64, y: f64, order: u64) -> Option<Complex<f64>> {
        let zero = Wide::new((0.0, 0.0), 0);
        let n_ord = usize::try_from(order).unwrap_or(0);
        let (mut z_re, mut z_im, mut eln, mut zav) =
            ([zero; 36], [zero; 36], [zero; 36], [zero; 36]);
        let env = fill_complex_zeta_jet(
            (x, 0.0),
            y,
            0.25,
            n_ord,
            &mut eln,
            &mut z_re,
            &mut z_im,
            &mut zav,
        );
        let zr = z_re.get(n_ord).copied().unwrap_or(zero);
        let zi = z_im.get(n_ord).copied().unwrap_or(zero);
        let z_norm = zr.size().plus(zi.size());
        let env_aug = env.plus(env.scale(-88));
        if z_norm.high() == 0.0 || env_aug.exponent() > z_norm.exponent() + 26 {
            return None;
        }
        let fac = ZetaDeriv::factorial_wide(order);
        let scale_exp = 2 * i64::try_from(order).unwrap_or(0);
        let (re_w, im_w) = if order & 1 != 0 {
            (zr.negated(), zi)
        } else {
            (zr, zi.negated())
        };
        Some(Complex {
            re: re_w.times(fac).scale(scale_exp).round(),
            im: im_w.times(fac).scale(scale_exp).round(),
        })
    }
}

/// Fill scaled complex $\zeta(w - s\tau)$ jet ($w = w_{\text{re}} - iy$):
/// direct Dirichlet ($K = 17$) when $w_{\text{re}} \ge 24.5 + 0.7n$, else certified 5-tier EM ($y \le 256$).
#[expect(
    clippy::too_many_arguments,
    reason = "Fixed stack buffers avoid heap allocation inside the cold jet"
)]
fn fill_complex_zeta_jet(
    w_re: (f64, f64),
    y: f64,
    step_s: f64,
    n_ord: usize,
    eln: &mut [Wide],
    out_re: &mut [Wide],
    out_im: &mut [Wide],
    zav: &mut [Wide],
) -> Wide {
    let zero = Wide::new((0.0, 0.0), 0);
    let mut env = zero;
    if let Some(slot) = out_re.first_mut() {
        *slot = Wide::new((1.0, 0.0), 0);
    }
    if let Some(slot) = zav.first_mut() {
        *slot = slot.plus(Wide::new((1.0, 0.0), 0));
    }
    let s_w = Wide::new((step_s, 0.0), 0);
    let nf = f64::from(u32::try_from(n_ord).unwrap_or(0));
    let (cutoff, m_terms): (usize, usize) = if w_re.0 >= Dekker::mul_add(0.7, nf, 24.5) {
        (17, 0)
    } else if y <= 16.0 {
        (28, 24)
    } else if y <= 32.0 {
        (40, 26)
    } else if y <= 64.0 {
        (60, 28)
    } else if y <= 128.0 {
        (96, 30)
    } else {
        (160, 32)
    };

    // 1. Direct Dirichlet prefix sum_{m=2}^{cutoff-1} m^{-w} (s ln m)^k / k!.
    for idx in 2..cutoff {
        if w_re.0 > 1_048_576.0 {
            break;
        }
        #[expect(clippy::indexing_slicing, reason = "idx < cutoff <= 160")]
        let log_m: (f64, f64) = Tables::ZETA_DERIV_LOGS[idx].into();
        let (e1, e2) = Dekker::double_product_norm((-w_re.0, -w_re.1), log_m);
        let mag = ZetaDeriv::exp_wide(e1, e2);
        let [ph_re, ph_im] = ComplexZetaDeriv::unit_phase_wide(idx, log_m, (y, 0.0));
        let (mut t_re, mut t_im) = (mag.times(ph_re), mag.times(ph_im.negated()));
        let step = Wide::new(log_m, 0).times(s_w);
        for k_idx in 0..=n_ord {
            if let (Some(sr), Some(si)) = (out_re.get_mut(k_idx), out_im.get_mut(k_idx)) {
                *sr = sr.plus(t_re);
                *si = si.plus(t_im);
            }
            let mag_k = t_re.size().plus(t_im.size());
            if let Some(slot) = zav.get_mut(k_idx) {
                *slot = slot.plus(mag_k);
            }
            if k_idx == n_ord {
                env = env.plus(mag_k);
                break;
            }
            let fac = step.over(Wide::new(
                (f64::from(u32::try_from(k_idx + 1).unwrap_or(1)), 0.0),
                0,
            ));
            (t_re, t_im) = (t_re.times(fac), t_im.times(fac));
        }
    }
    if m_terms == 0 {
        return env;
    }

    // 2. Euler–Maclaurin integral + boundary + Bernoulli stages.
    let (n_pow, cut_f, int_env) =
        add_em_integral_jet_wide(w_re, y, s_w, cutoff, n_ord, eln, out_re, out_im, zav);
    env.plus(int_env).plus(add_em_bernoulli_jet_wide(
        w_re, y, s_w, cut_f, n_pow, m_terms, n_ord, eln, out_re, out_im, zav,
    ))
}

/// Euler–Maclaurin integral and boundary stage of `fill_complex_zeta_jet`.
#[expect(
    clippy::too_many_arguments,
    reason = "Fixed stack buffers avoid heap allocation inside the cold jet"
)]
fn add_em_integral_jet_wide(
    w_re: (f64, f64),
    y: f64,
    s_w: Wide,
    cutoff: usize,
    n_ord: usize,
    eln: &mut [Wide],
    out_re: &mut [Wide],
    out_im: &mut [Wide],
    zav: &mut [Wide],
) -> ([Wide; 2], f64, Wide) {
    let zero = Wide::new((0.0, 0.0), 0);
    let mut env = zero;
    let cut_f = f64::from(u32::try_from(cutoff).unwrap_or(1));
    #[expect(
        clippy::indexing_slicing,
        reason = "all Euler–Maclaurin cutoffs are at most 160"
    )]
    let log_n: (f64, f64) = Tables::ZETA_DERIV_LOGS[cutoff].into();
    let (wm1_h, wm1_e) = w_re.0.two_sum(-1.0);
    let wm1 = wm1_h.two_sum(wm1_e + w_re.1);
    let inv_wm1 = Wide::complex_reciprocal(Wide::new(wm1, 0), Wide::new((-y, 0.0), 0));
    let (ep_h, ep_l) = Dekker::double_product_norm((-wm1.0, -wm1.1), log_n);
    let mag_n = ZetaDeriv::exp_wide(ep_h, ep_l);
    let [ph_re, ph_im] = ComplexZetaDeriv::unit_phase_wide(cutoff, log_n, (y, 0.0));
    let n_pow = [mag_n.times(ph_re), mag_n.times(ph_im.negated())];
    let step_n = Wide::new(log_n, 0).times(s_w);

    if let Some(first) = eln.first_mut() {
        *first = Wide::new((1.0, 0.0), 0);
    }
    for k_idx in 1..=n_ord {
        let kf = f64::from(u32::try_from(k_idx).unwrap_or(1));
        let prev = eln.get(k_idx - 1).copied().unwrap_or(zero);
        if let Some(slot) = eln.get_mut(k_idx) {
            *slot = prev.times(step_n).over(Wide::new((kf, 0.0), 0));
        }
    }
    let bnd_scale = Wide::new((0.5, 0.0), 0).over(Wide::new((cut_f, 0.0), 0));
    let bnd = [n_pow[0].times(bnd_scale), n_pow[1].times(bnd_scale)];
    let mut ik = Wide::complex_product(n_pow, inv_wm1);
    if let (Some(sr), Some(si)) = (out_re.first_mut(), out_im.first_mut()) {
        *sr = sr.plus(ik[0]).plus(bnd[0]);
        *si = si.plus(ik[1]).plus(bnd[1]);
    }
    if let Some(slot) = zav.first_mut() {
        *slot = slot
            .plus(ik[0].size())
            .plus(ik[1].size())
            .plus(bnd[0].size())
            .plus(bnd[1].size());
    }
    for k_idx in 1..=n_ord {
        let ek = eln.get(k_idx).copied().unwrap_or(zero);
        let num = [
            ik[0].times(s_w).plus(n_pow[0].times(ek)),
            ik[1].times(s_w).plus(n_pow[1].times(ek)),
        ];
        ik = Wide::complex_product(num, inv_wm1);
        let (b_re, b_im) = (bnd[0].times(ek), bnd[1].times(ek));
        let term_env = ik[0]
            .size()
            .plus(ik[1].size())
            .plus(b_re.size())
            .plus(b_im.size());
        if let (Some(sr), Some(si)) = (out_re.get_mut(k_idx), out_im.get_mut(k_idx)) {
            *sr = sr.plus(ik[0]).plus(b_re);
            *si = si.plus(ik[1]).plus(b_im);
        }
        if let Some(slot) = zav.get_mut(k_idx) {
            *slot = slot.plus(term_env);
        }
        if k_idx == n_ord {
            env = env.plus(term_env);
        }
    }
    (n_pow, cut_f, env)
}

/// Bernoulli stage of `fill_complex_zeta_jet` in `[Wide; 2]`.
#[expect(
    clippy::too_many_arguments,
    reason = "Fixed stack buffers avoid heap allocation inside the cold jet"
)]
fn add_em_bernoulli_jet_wide(
    w_re: (f64, f64),
    y: f64,
    s_w: Wide,
    cut_f: f64,
    n_pow: [Wide; 2],
    m_terms: usize,
    n_ord: usize,
    eln: &[Wide],
    out_re: &mut [Wide],
    out_im: &mut [Wide],
    zav: &mut [Wide],
) -> Wide {
    let zero = Wide::new((0.0, 0.0), 0);
    let mut env = zero;
    let inv_n2 = Wide::new((1.0, 0.0), 0).over(Wide::new((cut_f * cut_f, 0.0), 0));
    let mut poly_re = [zero; 65];
    let mut poly_im = [zero; 65];
    poly_re[0] = Wide::new(w_re, 0);
    poly_im[0] = Wide::new((-y, 0.0), 0);
    poly_re[1] = s_w.negated();
    let mut deg: usize = 1;
    let mut n_fac = [n_pow[0].times(inv_n2), n_pow[1].times(inv_n2)];
    for (m_idx, &b_row) in Tables::ZETA_DERIV_BERNOULLI
        .iter()
        .take(m_terms)
        .enumerate()
    {
        if m_idx > 0 {
            for add in [2 * m_idx - 1, 2 * m_idx] {
                let (ch, ce) = w_re.0.two_sum(f64::from(u32::try_from(add).unwrap_or(0)));
                let shift_w = [
                    Wide::new(ch.two_sum(ce + w_re.1), 0),
                    Wide::new((-y, 0.0), 0),
                ];
                for idx in (1..=(deg + 1)).rev() {
                    let prev_r = poly_re.get(idx - 1).copied().unwrap_or(zero);
                    let prev_i = poly_im.get(idx - 1).copied().unwrap_or(zero);
                    let cur_r = poly_re.get(idx).copied().unwrap_or(zero);
                    let cur_i = poly_im.get(idx).copied().unwrap_or(zero);
                    let [mr, mi] = Wide::complex_product([cur_r, cur_i], shift_w);
                    if let (Some(dr), Some(di)) = (poly_re.get_mut(idx), poly_im.get_mut(idx)) {
                        *dr = mr.plus(prev_r.times(s_w).negated());
                        *di = mi.plus(prev_i.times(s_w).negated());
                    }
                }
                let [p0r, p0i] = Wide::complex_product([poly_re[0], poly_im[0]], shift_w);
                poly_re[0] = p0r;
                poly_im[0] = p0i;
                deg += 1;
            }
            n_fac = [n_fac[0].times(inv_n2), n_fac[1].times(inv_n2)];
        }
        let bw = Wide::new(b_row.into(), 0);
        let b_fac = [n_fac[0].times(bw), n_fac[1].times(bw)];
        let b_norm = b_fac[0].size().plus(b_fac[1].size());
        for k_idx in 0..=n_ord {
            let max_r = k_idx.min(deg);
            let (mut conv_r, mut conv_i, mut conv_env) = (zero, zero, zero);
            for r_idx in 0..=max_r {
                let pr = poly_re.get(r_idx).copied().unwrap_or(zero);
                let pi = poly_im.get(r_idx).copied().unwrap_or(zero);
                let ek = eln.get(k_idx - r_idx).copied().unwrap_or(zero);
                let tr = pr.times(ek);
                let ti = pi.times(ek);
                conv_r = conv_r.plus(tr);
                conv_i = conv_i.plus(ti);
                conv_env = conv_env.plus(tr.size()).plus(ti.size());
            }
            let [add_r, add_i] = Wide::complex_product(b_fac, [conv_r, conv_i]);
            if let (Some(sr), Some(si)) = (out_re.get_mut(k_idx), out_im.get_mut(k_idx)) {
                *sr = sr.plus(add_r);
                *si = si.plus(add_i);
            }
            let add_env = b_norm.times(conv_env);
            if let Some(slot) = zav.get_mut(k_idx) {
                *slot = slot.plus(add_env);
            }
            if k_idx == n_ord {
                env = env.plus(add_env);
            }
        }
    }
    env
}

impl ComplexZetaDeriv {
    /// Complex Stirling log-derivative jet $l_{1} = \ln(2\pi) + \Delta_{1} - i\pi/2 - \psi(w)$
    /// (with $\Delta_{1}$ given by `shift_l1`) and $l_{k} = \zeta(k, w)/k$ ($2 \le k \le n \le 600$) in `[Wide; 2]` (DLMF 5.11.2).
    pub fn stirling_log_jet(
        w_re: (f64, f64),
        w_im: f64,
        n_ord: usize,
        shift_l1: (f64, f64),
        out_re: &mut [Wide],
        out_im: &mut [Wide],
        out_err: &mut [Wide],
    ) {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "shifts is in 0..=34 when w_re.0 >= -6"
        )]
        let shifts = if w_im.abs() < 28.0 {
            let min_re = Root::sqrt(Dekker::mul_add(-w_im, w_im, 28.0 * 28.0));
            Rounding::ceil(min_re - w_re.0).max(0.0) as usize
        } else if w_re.0 < 1.0 {
            Rounding::ceil(1.0 - w_re.0).max(0.0) as usize
        } else {
            0
        };
        let (sh_hi, sh_err) = w_re
            .0
            .two_sum(f64::from(u32::try_from(shifts).unwrap_or(0)));
        let shifted_re = sh_hi.two_sum(sh_err + w_re.1);
        let inv_u = Wide::complex_reciprocal(Wide::new(shifted_re, 0), Wide::new((w_im, 0.0), 0));
        let inv_u2 = Wide::complex_square(inv_u);

        let (ln_abs, arg_u) = Self::complex_ln_dw_wide(shifted_re, (w_im, 0.0));
        let mut psi = [
            Wide::new(ln_abs, 0).plus(inv_u[0].scale(-1).negated()),
            Wide::new(arg_u, 0).plus(inv_u[1].scale(-1).negated()),
        ];
        let mut u_even = inv_u2;
        for &b_row in &Tables::ZETA_DERIV_BERNOULLI_DIGAMMA {
            let bw = Wide::new(b_row.into(), 0);
            let t_re = bw.times(u_even[0]);
            let t_im = bw.times(u_even[1]);
            psi[0] = psi[0].plus(t_re.negated());
            psi[1] = psi[1].plus(t_im.negated());
            let psi_exp = psi[0].size().exponent().max(psi[1].size().exponent());
            let t_exp = t_re.size().exponent().max(t_im.size().exponent());
            if (t_re.high() == 0.0 && t_im.high() == 0.0) || t_exp < psi_exp - 105 {
                break;
            }
            u_even = Wide::complex_product(u_even, inv_u2);
        }
        if let (Some(sr), Some(si)) = (out_re.get_mut(1), out_im.get_mut(1)) {
            *sr = Wide::new(Tables::LOG_TWO_PI.into(), 0)
                .plus(Wide::new(shift_l1, 0))
                .plus(psi[0].negated());
            *si = Wide::new(Tables::HALF_PI.into(), 0)
                .negated()
                .plus(psi[1].negated());
        }
        if let Some(slot) = out_err.get_mut(1) {
            *slot = Wide::new((1.0, 0.0), -92);
        }
        stirling_hurwitz_jet_wide(w_re, w_im, shifts, n_ord, out_re, out_im, out_err);
    }

    /// Complex exponential jet recurrence $f_{k} = \frac{1}{k}\sum_{j = 1}^{k}(j s^{j}l_{j})f_{k - j}$
    /// together with its certified Euclidean running error envelope $g_{k}$.
    #[expect(
        clippy::too_many_arguments,
        reason = "Fixed stack buffers avoid heap allocation inside the cold jet"
    )]
    pub fn exp_jet(
        l_re: &[Wide; 601],
        l_im: &[Wide; 601],
        l_err: &[Wide; 601],
        shift: i64,
        n_ord: usize,
        f_re: &mut [Wide; 601],
        f_im: &mut [Wide; 601],
        g_env: &mut [Wide; 601],
    ) {
        let zero = Wide::new((0.0, 0.0), 0);
        let mut scaled_re = [zero; 601];
        let mut scaled_im = [zero; 601];
        let mut scaled_abs = [zero; 601];
        for idx in 1..=n_ord {
            let lr = l_re.get(idx).copied().unwrap_or(zero);
            let li = l_im.get(idx).copied().unwrap_or(zero);
            let kf = f64::from(u32::try_from(idx).unwrap_or(1));
            let idx_i64 = i64::try_from(idx).unwrap_or(0);
            let sr = lr.times(Wide::new((kf, 0.0), 0)).scale(-shift * idx_i64);
            let si = li.times(Wide::new((kf, 0.0), 0)).scale(-shift * idx_i64);
            let de = l_err.get(idx).copied().unwrap_or(zero);
            if let (Some(dr), Some(di), Some(da)) = (
                scaled_re.get_mut(idx),
                scaled_im.get_mut(idx),
                scaled_abs.get_mut(idx),
            ) {
                *dr = sr;
                *di = si;
                *da = Self::wide_hypot(sr, si)
                    .plus(de.times(Wide::new((kf, 0.0), 0)).scale(-shift * idx_i64));
            }
        }

        f_re[0] = Wide::new((1.0, 0.0), 0);
        g_env[0] = Wide::new((1.0, 0.0), 0);
        for k_idx in 1..=n_ord {
            let (mut acc_re, mut acc_im, mut acc_g) = (zero, zero, zero);
            for j_idx in 1..=k_idx {
                let la = scaled_abs.get(j_idx).copied().unwrap_or(zero);
                if la.high() == 0.0 {
                    continue;
                }
                let lr = scaled_re.get(j_idx).copied().unwrap_or(zero);
                let li = scaled_im.get(j_idx).copied().unwrap_or(zero);
                let fr = f_re.get(k_idx - j_idx).copied().unwrap_or(zero);
                let fi = f_im.get(k_idx - j_idx).copied().unwrap_or(zero);
                let gv = g_env.get(k_idx - j_idx).copied().unwrap_or(zero);
                let [pr, pi] = Wide::complex_product([lr, li], [fr, fi]);
                acc_re = acc_re.plus(pr);
                acc_im = acc_im.plus(pi);
                acc_g = acc_g.plus(la.times(gv));
            }
            let denom = Wide::new((f64::from(u32::try_from(k_idx).unwrap_or(1)), 0.0), 0);
            if let (Some(sr), Some(si), Some(sg)) = (
                f_re.get_mut(k_idx),
                f_im.get_mut(k_idx),
                g_env.get_mut(k_idx),
            ) {
                *sr = acc_re.over(denom);
                *si = acc_im.over(denom);
                *sg = acc_g.over(denom);
            }
        }
    }

    /// Complex convolution $\sum_{j = 0}^{n} f_{j} z_{n - j}$ and augmented
    /// envelope $\sum_{j = 0}^{n} g_{j}(|z_{n - j}| + 2^{-88}\operatorname{Zav_{n - j}})$.
    pub fn convolve(
        f_re: &[Wide; 601],
        f_im: &[Wide; 601],
        g_env: &[Wide; 601],
        z_re: &[Wide; 601],
        z_im: &[Wide; 601],
        zav: &[Wide],
        n_ord: usize,
    ) -> (Wide, Wide, Wide) {
        let zero = Wide::new((0.0, 0.0), 0);
        let (mut acc_re, mut acc_im, mut tot_env) = (zero, zero, zero);
        for j_idx in 0..=n_ord {
            let fr = f_re.get(j_idx).copied().unwrap_or(zero);
            let fi = f_im.get(j_idx).copied().unwrap_or(zero);
            let gv = g_env.get(j_idx).copied().unwrap_or(zero);
            let zr = z_re.get(n_ord - j_idx).copied().unwrap_or(zero);
            let zi = z_im.get(n_ord - j_idx).copied().unwrap_or(zero);
            let zv = zav.get(n_ord - j_idx).copied().unwrap_or(zero);
            let [pr, pi] = Wide::complex_product([fr, fi], [zr, zi]);
            acc_re = acc_re.plus(pr);
            acc_im = acc_im.plus(pi);
            let mag = Self::wide_hypot(zr, zi).plus(zv.scale(-88));
            tot_env = tot_env.plus(gv.times(mag));
        }
        (acc_re, acc_im, tot_env)
    }
}

/// Hurwitz stage $l_{k} = \zeta(k, w)/k$ ($2 \le k \le n$) and incremental
/// shift-back for `ComplexZetaDeriv::stirling_log_jet`.
fn stirling_hurwitz_jet_wide(
    w_re: (f64, f64),
    w_im: f64,
    shifts: usize,
    n_ord: usize,
    out_re: &mut [Wide],
    out_im: &mut [Wide],
    out_err: &mut [Wide],
) {
    let zero = Wide::new((0.0, 0.0), 0);
    let mut mags = [zero; 601];
    let target_r = f64::from(u32::try_from(n_ord + 48).unwrap_or(648));
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "mh <= 660 for w_re > -6 and n_ord <= 600"
    )]
    let mh = if n_ord >= 2 && w_im.abs() < target_r {
        let min_re = Root::sqrt(Dekker::mul_add(-w_im, w_im, target_r * target_r));
        Rounding::ceil(min_re - w_re.0).max(0.0) as usize
    } else if n_ord >= 2 && w_re.0 < 1.0 {
        Rounding::ceil(1.0 - w_re.0).max(0.0) as usize
    } else {
        0
    };
    let w_im_w = Wide::new((w_im, 0.0), 0);
    if n_ord >= 2 {
        let (sh, se) = w_re.0.two_sum(f64::from(u32::try_from(mh).unwrap_or(0)));
        let inv_u = Wide::complex_reciprocal(Wide::new(sh.two_sum(se + w_re.1), 0), w_im_w);
        let inv_u2 = Wide::complex_square(inv_u);
        let mut u_pow = inv_u;
        for k_idx in 2..=n_ord {
            let kf = f64::from(u32::try_from(k_idx).unwrap_or(2));
            let d0 = Wide::new((kf * (kf - 1.0), 0.0), 0);
            let d1 = Wide::new((kf, 0.0), 0);
            let uk = Wide::complex_product(u_pow, inv_u);
            let (t0r, t0i) = (u_pow[0].over(d0), u_pow[1].over(d0));
            let (t1r, t1i) = (uk[0].scale(-1).over(d1), uk[1].scale(-1).over(d1));
            let (mut vr, mut vi) = (t0r.plus(t1r), t0i.plus(t1i));
            let mut mag = t0r
                .size()
                .plus(t0i.size())
                .plus(t1r.size())
                .plus(t1i.size());
            let mut rf = Wide::new((1.0, 0.0), 0);
            let mut up = Wide::complex_product(u_pow, inv_u2);
            for (m_idx, &b_row) in Tables::ZETA_DERIV_BERNOULLI.iter().take(24).enumerate() {
                let wgt = Wide::new(b_row.into(), 0).times(rf);
                let (tr, ti) = (wgt.times(up[0]), wgt.times(up[1]));
                (vr, vi) = (vr.plus(tr), vi.plus(ti));
                let tmag = tr.size().plus(ti.size());
                mag = mag.plus(tmag);
                if tmag.high() == 0.0
                    || tmag.exponent() < vr.size().exponent().max(vi.size().exponent()) - 105
                {
                    break;
                }
                let f1 = f64::from(u32::try_from(k_idx + 2 * m_idx + 1).unwrap_or(0));
                rf = rf.times(Wide::new((f1 * (f1 + 1.0), 0.0), 0));
                up = Wide::complex_product(up, inv_u2);
            }
            if let (Some(sr), Some(si)) = (out_re.get_mut(k_idx), out_im.get_mut(k_idx)) {
                (*sr, *si) = (vr, vi);
            }
            if let Some(sm) = mags.get_mut(k_idx) {
                *sm = mag;
            }
            u_pow = uk;
        }
    }

    for j_idx in 0..shifts.max(mh) {
        let (wh, we) = w_re.0.two_sum(f64::from(u32::try_from(j_idx).unwrap_or(0)));
        let inv_wj = Wide::complex_reciprocal(Wide::new(wh.two_sum(we + w_re.1), 0), w_im_w);
        let mut pw = inv_wj;
        if j_idx < shifts
            && let (Some(sr), Some(si)) = (out_re.get_mut(1), out_im.get_mut(1))
        {
            (*sr, *si) = (sr.plus(pw[0]), si.plus(pw[1]));
        }
        if j_idx < mh {
            for k_idx in 2..=n_ord {
                pw = Wide::complex_product(pw, inv_wj);
                let denom = Wide::new((f64::from(u32::try_from(k_idx).unwrap_or(1)), 0.0), 0);
                let (ar, ai) = (pw[0].over(denom), pw[1].over(denom));
                let tmag = ar.size().plus(ai.size());
                let cur = mags.get(k_idx).copied().unwrap_or(zero);
                if w_re.0 > 0.0
                    && j_idx > 0
                    && cur.high() != 0.0
                    && tmag.exponent() < cur.exponent() - 105
                {
                    break;
                }
                if let (Some(sr), Some(si)) = (out_re.get_mut(k_idx), out_im.get_mut(k_idx)) {
                    (*sr, *si) = (sr.plus(ar), si.plus(ai));
                }
                if let Some(sm) = mags.get_mut(k_idx) {
                    *sm = cur.plus(tmag);
                }
            }
        }
    }
    for k_idx in 2..=n_ord {
        if let (Some(slot), Some(&mag)) = (out_err.get_mut(k_idx), mags.get(k_idx)) {
            *slot = mag.scale(-93);
        }
    }
}
