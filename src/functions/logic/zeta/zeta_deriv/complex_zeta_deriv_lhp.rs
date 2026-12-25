//! Fast FMA double-word complex LHP merged functional-equation jet for
//! binary64 $\zeta^{(n)}(x + iy)$ on $-64 < x < -1/2$, $0 < y < 64$, $1 \le n \le 35$.
//!
//! Ordered top-down by execution:
//! 1. `LhpFast`: reflection $\zeta(z) = H_{-}(z)[\dots]$
//!    (DLMF 25.4.2) with single branch for $y \ge 24$ ($e^{-\pi y} < 2^{-108.7}$)
//!    and paired $H_{-} - e^{i\pi z} H_{+}$ for $0 < y < 24$.
//! 2. `stirling_log_dw`, `stirling_hurwitz_dw`, `exp_jet_dw`,
//!    `fill_zeta_jet_dw`, `add_em_bernoulli_jet_dw`, and `convolve_dw`.
//!
//! The proof is in `complex_zeta_deriv_lhp.md`.

use core::marker::PhantomData;

use crate::types::Complex;

use super::{
    Binary, ComplexZetaDeriv, HMinus, Kernel, Multiplier, Root, Rounding, Tables, Wide, ZetaDeriv,
};

/// Borrowed jet buffers passed to `LhpPlusBranch` to keep its scratch frame
/// separate from `LhpFast`.
struct LhpPlusBufs<'buf> {
    l_re: &'buf [(f64, f64); 36],
    l_im: &'buf mut [(f64, f64); 36],
    l_delta: &'buf mut [f64; 36],
    f_re: &'buf mut [(f64, f64); 36],
    f_im: &'buf mut [(f64, f64); 36],
    g_env: &'buf mut [f64; 36],
}

/// Borrowed output buffers passed to `FillZetaJetDw` to keep its prime-power
/// and Bernoulli frames off `LhpFast`'s stack.
struct ZetaJetDwOut<'buf> {
    out_re: &'buf mut [(f64, f64); 36],
    out_im: &'buf mut [(f64, f64); 36],
    zav: &'buf mut [f64; 36],
}

/// Merged complex-exponential double-word LHP jet on $-64 < x < -1/2$,
/// $0 < y < 64$, $1 \le n \le 35$. Outlined to keep `Binary64ComplexZetaDeriv`
/// and `Binary32ComplexZetaDeriv` stack frames compact; returns `None` if the
/// augmented envelope exceeds $2^{28}$ times the result ($92 - 62 = 30$).
#[derive(Clone, Copy, Debug)]
pub struct LhpFast;

impl Kernel for LhpFast {
    type First = f64;
    type Second = f64;
    type Third = u64;
    type Output = Option<Complex<f64>>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own outlined FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, order: u64) -> Option<Complex<f64>> {
        let n_ord = usize::try_from(order).unwrap_or(0);
        let w_re = 1.0_f64.two_sum(-x);
        let (mut l_re, mut l_im) = ([(0.0_f64, 0.0_f64); 36], [(0.0_f64, 0.0_f64); 36]);
        let mut l_delta = [0.0_f64; 36];
        stirling_log_dw::<M>(w_re, -y, n_ord, &mut l_re, &mut l_im, &mut l_delta);

        let l1_abs = Root::sqrt(M::mul_add(l_re[1].0, l_re[1].0, l_im[1].0 * l_im[1].0));
        let shift = (l1_abs + Tables::HALF_PI[0]).exponent() + 1;
        let step_s = 1.0_f64.scale(-shift);

        let (mut f_re, mut f_im, mut g_env) = (
            [(0.0_f64, 0.0_f64); 36],
            [(0.0_f64, 0.0_f64); 36],
            [0.0_f64; 36],
        );
        exp_jet_dw::<M>(
            &mut l_re,
            &mut l_im,
            &mut l_delta,
            step_s,
            n_ord,
            false,
            &mut f_re,
            &mut f_im,
            &mut g_env,
        );

        // By linearity of convolution, fold H_- - e^{i*pi*z} H_+ into (f, g)
        // before reusing dead l_* storage for the scaled zeta(w - s*tau) jet.
        if y < 24.0 {
            LhpPlusBranch::evaluate_outlined(
                (x, y),
                (step_s, n_ord),
                LhpPlusBufs {
                    l_re: &l_re,
                    l_im: &mut l_im,
                    l_delta: &mut l_delta,
                    f_re: &mut f_re,
                    f_im: &mut f_im,
                    g_env: &mut g_env,
                },
            );
        }

        for idx in 0..=n_ord {
            if let (Some(zr), Some(zi), Some(zv)) =
                (l_re.get_mut(idx), l_im.get_mut(idx), l_delta.get_mut(idx))
            {
                *zr = (0.0, 0.0);
                *zi = (0.0, 0.0);
                *zv = 0.0;
            }
        }
        FillZetaJetDw::evaluate_outlined(
            w_re,
            (y, step_s, n_ord),
            ZetaJetDwOut {
                out_re: &mut l_re,
                out_im: &mut l_im,
                zav: &mut l_delta,
            },
        );

        let (comb_re, comb_im, comb_env) =
            convolve_dw::<M>(&f_re, &f_im, &g_env, &l_re, &l_im, &l_delta, n_ord);
        let max_loss = f64::from_bits(0x41b0_0000_0000_0000);
        let comb_norm = comb_re.0.abs() + comb_im.0.abs();
        if comb_norm == 0.0 || !comb_norm.is_finite() || comb_env > comb_norm * max_loss {
            return None;
        }
        let [pr, pi] = Wide::complex_product::<M>(
            HMinus::evaluate_cold((x, 0.0), (y, 0.0), ()),
            [Wide::new(comb_re, 0), Wide::new(comb_im, 0)],
        );
        let fac = ZetaDeriv::factorial_wide::<M>(order);
        let scale_exp = shift * i64::try_from(order).unwrap_or(0);
        let (re, im) = (
            pr.times::<M>(fac).scale(scale_exp).round(),
            pi.times::<M>(fac).scale(scale_exp).round(),
        );
        (re.is_finite() && im.is_finite()).then_some(Complex { re, im })
    }
}

/// Outlined $H_{+}$ exponential-jet branch ($0 < y < 24$), folding
/// $-e^{i\pi z} f^{+}$ and $+e^{-\pi y} g^{+}$ into `bufs.{f_re, f_im, g_env}`.
#[derive(Clone, Copy, Debug)]
struct LhpPlusBranch<'buf>(PhantomData<&'buf mut ()>);

impl<'buf> Kernel for LhpPlusBranch<'buf> {
    type First = (f64, f64);
    type Second = (f64, usize);
    type Third = LhpPlusBufs<'buf>;
    type Output = ();

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own outlined FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (x, y): (f64, f64),
        (step_s, n_ord): (f64, usize),
        bufs: LhpPlusBufs<'buf>,
    ) {
        bufs.l_im[1] =
            f64::double_sum_norm(bufs.l_im[1], M::scale_double(step_s, Tables::PI.into()));
        let l1_r = bufs.l_re[1].0;
        let l1_i = bufs.l_im[1].0;
        bufs.l_delta[1] = M::mul_add(
            step_s,
            1.0_f64.scale(-92),
            Root::sqrt(M::mul_add(l1_r, l1_r, l1_i * l1_i)) * 1.000_01,
        );
        let (mut pf_re, mut pf_im, mut pg) = (
            [(0.0_f64, 0.0_f64); 36],
            [(0.0_f64, 0.0_f64); 36],
            [0.0_f64; 36],
        );
        exp_jet_dw_prescaled::<M>(
            bufs.l_re,
            bufs.l_im,
            bufs.l_delta,
            n_ord,
            &mut pf_re,
            &mut pf_im,
            &mut pg,
        );
        let decay = ZetaDeriv::exp_dw::<M>(M::scale_double(-y, Tables::PI.into()));
        let (cx, sx) = ZetaDeriv::sin_cos_half_turn_dw::<M>((x, 0.0));
        let factor = [
            M::double_product_norm(decay, cx),
            M::double_product_norm(decay, sx),
        ];
        for idx in 0..=n_ord {
            let pfr = pf_re.get(idx).copied().unwrap_or_default();
            let pfi = pf_im.get(idx).copied().unwrap_or_default();
            let pgi = pg.get(idx).copied().unwrap_or(0.0);
            let sub = M::double_complex_product(factor, [pfr, pfi]);
            if let (Some(fr), Some(fi), Some(ge)) = (
                bufs.f_re.get_mut(idx),
                bufs.f_im.get_mut(idx),
                bufs.g_env.get_mut(idx),
            ) {
                *fr = f64::double_sum_norm(*fr, (-sub[0].0, -sub[0].1));
                *fi = f64::double_sum_norm(*fi, (-sub[1].0, -sub[1].1));
                *ge = M::mul_add(decay.0, pgi, *ge);
            }
        }
    }
}

/// Outlined FMA double-word scaled $\zeta(w - s\tau)$ jet for
/// $w = w_{\text{re}} - iy$, $w_{\text{re}} > 1.5$, $y < 64$.
#[derive(Clone, Copy, Debug)]
struct FillZetaJetDw<'buf>(PhantomData<&'buf mut ()>);

impl<'buf> Kernel for FillZetaJetDw<'buf> {
    type First = (f64, f64);
    type Second = (f64, f64, usize);
    type Third = ZetaJetDwOut<'buf>;
    type Output = ();

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own outlined FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        w_re: (f64, f64),
        (y, step_s, n_ord): (f64, f64, usize),
        out: ZetaJetDwOut<'buf>,
    ) {
        let mut inv_k = [(0.0_f64, 0.0_f64); 36];
        for idx in 1..=n_ord {
            if let Some(slot) = inv_k.get_mut(idx) {
                *slot = M::double_reciprocal((f64::from(u32::try_from(idx).unwrap_or(1)), 0.0));
            }
        }
        fill_zeta_jet_dw::<M>(
            w_re, y, step_s, n_ord, &inv_k, out.out_re, out.out_im, out.zav,
        );
    }
}

/// FMA double-word Stirling log-derivative jet $l_{1\dots n}$ ($n \le 35$).
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside FMA-enabled dispatcher"
)]
#[inline(always)]
fn stirling_log_dw<M: Multiplier>(
    w_re: (f64, f64),
    w_im: f64,
    n_ord: usize,
    out_re: &mut [(f64, f64); 36],
    out_im: &mut [(f64, f64); 36],
    out_delta: &mut [f64; 36],
) {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "shifts is in 0..=27 when w_re.0 > 1.5"
    )]
    let shifts = if w_im.abs() < 28.0 {
        let min_re = Root::sqrt(M::mul_add(-w_im, w_im, 28.0 * 28.0));
        Rounding::ceil(min_re - w_re.0).max(0.0) as usize
    } else {
        0
    };
    let (sh_h, sh_e) = w_re
        .0
        .two_sum(f64::from(u32::try_from(shifts).unwrap_or(0)));
    let ur = sh_h.two_sum(sh_e + w_re.1);
    let inv_u = M::double_complex_reciprocal(ur, (w_im, 0.0));
    let inv_u2 = M::double_complex_square(inv_u);
    let (ln_abs, arg_u) = ComplexZetaDeriv::complex_ln_dw::<M>(ur, (w_im, 0.0));
    let mut psi_r = f64::double_sum_norm(ln_abs, (-0.5 * inv_u[0].0, -0.5 * inv_u[0].1));
    let mut psi_i = f64::double_sum_norm(arg_u, (-0.5 * inv_u[1].0, -0.5 * inv_u[1].1));
    let mut ue = inv_u2;
    for &b_row in &Tables::ZETA_DERIV_BERNOULLI_DIGAMMA {
        let tr = M::double_product_norm(b_row.into(), ue[0]);
        let ti = M::double_product_norm(b_row.into(), ue[1]);
        psi_r = f64::double_sum_norm(psi_r, (-tr.0, -tr.1));
        psi_i = f64::double_sum_norm(psi_i, (-ti.0, -ti.1));
        if tr.0.abs() + ti.0.abs()
            < (psi_r.0.abs() + psi_i.0.abs()) * f64::from_bits(0x3960_0000_0000_0000)
        {
            break;
        }
        ue = M::double_complex_product(ue, inv_u2);
    }
    out_re[1] = f64::double_sum_norm(Tables::LOG_TWO_PI.into(), (-psi_r.0, -psi_r.1));
    out_im[1] = f64::double_sum_norm(
        (-Tables::HALF_PI[0], -Tables::HALF_PI[1]),
        (-psi_i.0, -psi_i.1),
    );
    if let Some(slot) = out_delta.get_mut(1) {
        *slot = 1.0_f64.scale(-92);
    }
    stirling_hurwitz_dw::<M>(w_re, w_im, shifts, n_ord, out_re, out_im, out_delta);
}

/// Hurwitz stage $l_{k} = \zeta(k, w)/k$ ($2 \le k \le n$) and shift-back for `stirling_log_dw`.
#[expect(
    clippy::inline_always,
    clippy::too_many_lines,
    reason = "Cohesive Hurwitz + shift-back stage stays inside FMA-enabled dispatcher"
)]
#[inline(always)]
fn stirling_hurwitz_dw<M: Multiplier>(
    w_re: (f64, f64),
    w_im: f64,
    shifts: usize,
    n_ord: usize,
    out_re: &mut [(f64, f64); 36],
    out_im: &mut [(f64, f64); 36],
    out_delta: &mut [f64; 36],
) {
    let mut inv_k = [(0.0_f64, 0.0_f64); 36];
    for idx in 1..=n_ord {
        if let Some(slot) = inv_k.get_mut(idx) {
            *slot = M::double_reciprocal((f64::from(u32::try_from(idx).unwrap_or(1)), 0.0));
        }
    }
    let mut mags = [0.0_f64; 36];
    let target_r = M::mul_add(0.8, f64::from(u32::try_from(n_ord).unwrap_or(35)), 37.0);
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "m_hurwitz <= 64 for w_re > 1.5 and n_ord <= 35"
    )]
    let m_hurwitz = if n_ord >= 2 && w_im.abs() < target_r {
        let min_re = Root::sqrt(M::mul_add(-w_im, w_im, target_r * target_r));
        Rounding::ceil(min_re - w_re.0).max(0.0) as usize
    } else {
        0
    };
    if n_ord >= 2 {
        let (sh_hi, sh_err) = w_re
            .0
            .two_sum(f64::from(u32::try_from(m_hurwitz).unwrap_or(0)));
        let reciprocal_shifted =
            M::double_complex_reciprocal(sh_hi.two_sum(sh_err + w_re.1), (w_im, 0.0));
        let reciprocal_shifted2 = M::double_complex_square(reciprocal_shifted);
        let mut u_pow = reciprocal_shifted;
        for k_idx in 2..=n_ord {
            let ik = inv_k.get(k_idx).copied().unwrap_or_default();
            let ikm1 = inv_k.get(k_idx - 1).copied().unwrap_or_default();
            let c0 = M::double_product_norm(ik, ikm1);
            let uk = M::double_complex_product(u_pow, reciprocal_shifted);
            let t0r = M::double_product_norm(u_pow[0], c0);
            let t0i = M::double_product_norm(u_pow[1], c0);
            let t1r = M::double_product_norm((0.5 * uk[0].0, 0.5 * uk[0].1), ik);
            let t1i = M::double_product_norm((0.5 * uk[1].0, 0.5 * uk[1].1), ik);
            let mut vr = f64::double_sum(t0r, t1r);
            let mut vi = f64::double_sum(t0i, t1i);
            let mut mag = t0r.0.abs() + t0i.0.abs() + t1r.0.abs() + t1i.0.abs();
            let mut rf = (1.0_f64, 0.0_f64);
            let mut up = M::double_complex_product(u_pow, reciprocal_shifted2);
            for (m_idx, &b_row) in Tables::ZETA_DERIV_BERNOULLI.iter().take(24).enumerate() {
                let wgt = M::double_product_norm(b_row.into(), rf);
                let tr = M::double_product_norm(wgt, up[0]);
                let ti = M::double_product_norm(wgt, up[1]);
                vr = f64::double_sum_norm(vr, tr);
                vi = f64::double_sum_norm(vi, ti);
                let tmag = tr.0.abs() + ti.0.abs();
                mag += tmag;
                if tmag < (vr.0.abs() + vi.0.abs()) * f64::from_bits(0x3960_0000_0000_0000) {
                    break;
                }
                let f1 = f64::from(u32::try_from(k_idx + 2 * m_idx + 1).unwrap_or(0));
                rf = M::scale_double(f1 * (f1 + 1.0), rf);
                up = M::double_complex_product(up, reciprocal_shifted2);
            }
            if let (Some(sr), Some(si)) = (out_re.get_mut(k_idx), out_im.get_mut(k_idx)) {
                *sr = vr.0.two_sum(vr.1);
                *si = vi.0.two_sum(vi.1);
            }
            if let Some(slot) = mags.get_mut(k_idx) {
                *slot = mag;
            }
            u_pow = uk;
        }
    }
    let m_top = shifts.max(m_hurwitz);
    for j_idx in 0..m_top {
        let (wh, we) = w_re.0.two_sum(f64::from(u32::try_from(j_idx).unwrap_or(0)));
        let inv_wj = M::double_complex_reciprocal(wh.two_sum(we + w_re.1), (w_im, 0.0));
        let mut pw = inv_wj;
        if j_idx < shifts {
            out_re[1] = f64::double_sum_norm(out_re[1], pw[0]);
            out_im[1] = f64::double_sum_norm(out_im[1], pw[1]);
        }
        if j_idx < m_hurwitz {
            for k_idx in 2..=n_ord {
                pw = M::double_complex_product(pw, inv_wj);
                let ik = inv_k.get(k_idx).copied().unwrap_or_default();
                let tmag = (pw[0].0.abs() + pw[1].0.abs()) * ik.0.abs();
                if j_idx > 0
                    && tmag
                        < mags.get(k_idx).copied().unwrap_or(0.0)
                            * f64::from_bits(0x3960_0000_0000_0000)
                {
                    break;
                }
                if let (Some(sr), Some(si)) = (out_re.get_mut(k_idx), out_im.get_mut(k_idx)) {
                    *sr = f64::double_sum_norm(*sr, M::double_product_norm(pw[0], ik));
                    *si = f64::double_sum_norm(*si, M::double_product_norm(pw[1], ik));
                }
                if let Some(slot) = mags.get_mut(k_idx) {
                    *slot += tmag;
                }
            }
        }
    }
    for k_idx in 2..=n_ord {
        if let (Some(slot), Some(&mag)) = (out_delta.get_mut(k_idx), mags.get(k_idx)) {
            *slot = mag.scale(-95);
        }
    }
}

/// FMA double-word complex exponential jet and Euclidean error envelope ($n \le 35$).
/// When `prescaled` is `false`, scales `l_re`, `l_im`, and `l_delta` in place.
#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "In-place scaling avoids heap allocation and extra scratch arrays inside the FMA dispatcher"
)]
#[inline(always)]
fn exp_jet_dw<M: Multiplier>(
    l_re: &mut [(f64, f64); 36],
    l_im: &mut [(f64, f64); 36],
    l_delta: &mut [f64; 36],
    step_s: f64,
    n_ord: usize,
    prescaled: bool,
    f_re: &mut [(f64, f64); 36],
    f_im: &mut [(f64, f64); 36],
    g_env: &mut [f64; 36],
) {
    if !prescaled {
        let mut s_pow = step_s;
        for idx in 1..=n_ord {
            let coeff = f64::from(u32::try_from(idx).unwrap_or(1)) * s_pow;
            let sr = M::scale_double(coeff, l_re.get(idx).copied().unwrap_or_default());
            let si = M::scale_double(coeff, l_im.get(idx).copied().unwrap_or_default());
            if let (Some(dr), Some(di), Some(da)) =
                (l_re.get_mut(idx), l_im.get_mut(idx), l_delta.get_mut(idx))
            {
                *dr = sr;
                *di = si;
                *da = M::mul_add(
                    coeff,
                    *da,
                    Root::sqrt(M::mul_add(sr.0, sr.0, si.0 * si.0)) * 1.000_01,
                );
            }
            s_pow *= step_s;
        }
    }
    exp_jet_dw_prescaled::<M>(l_re, l_im, l_delta, n_ord, f_re, f_im, g_env);
}

/// Exponential jet recurrence over already-scaled `(l_re, l_im, l_delta)` arrays.
#[expect(
    clippy::inline_always,
    reason = "Shared inner recurrence stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn exp_jet_dw_prescaled<M: Multiplier>(
    l_re: &[(f64, f64); 36],
    l_im: &[(f64, f64); 36],
    l_delta: &[f64; 36],
    n_ord: usize,
    f_re: &mut [(f64, f64); 36],
    f_im: &mut [(f64, f64); 36],
    g_env: &mut [f64; 36],
) {
    f_re[0] = (1.0, 0.0);
    g_env[0] = 1.0;
    for k_idx in 1..=n_ord {
        let (mut ar, mut ai, mut ag) = ((0.0_f64, 0.0_f64), (0.0_f64, 0.0_f64), 0.0_f64);
        for j_idx in 1..=k_idx {
            let pr = M::double_complex_product(
                [
                    l_re.get(j_idx).copied().unwrap_or_default(),
                    l_im.get(j_idx).copied().unwrap_or_default(),
                ],
                [
                    f_re.get(k_idx - j_idx).copied().unwrap_or_default(),
                    f_im.get(k_idx - j_idx).copied().unwrap_or_default(),
                ],
            );
            ar = f64::double_sum_norm(ar, pr[0]);
            ai = f64::double_sum_norm(ai, pr[1]);
            ag = M::mul_add(
                l_delta.get(j_idx).copied().unwrap_or(0.0),
                g_env.get(k_idx - j_idx).copied().unwrap_or(0.0),
                ag,
            );
        }
        let ik = M::double_reciprocal((f64::from(u32::try_from(k_idx).unwrap_or(1)), 0.0));
        if let (Some(dr), Some(di), Some(dg)) = (
            f_re.get_mut(k_idx),
            f_im.get_mut(k_idx),
            g_env.get_mut(k_idx),
        ) {
            *dr = M::double_product_norm(ar.0.two_sum(ar.1), ik);
            *di = M::double_product_norm(ai.0.two_sum(ai.1), ik);
            *dg = ag * ik.0;
        }
    }
}

/// FMA double-word scaled $\zeta(w - s\tau)$ jet for $w = w_{\text{re}} - iy$, $w_{\text{re}} > 1.5$, $y < 64$.
#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "Fixed stack buffers avoid heap allocation inside the hot FMA dispatcher"
)]
#[inline(always)]
fn fill_zeta_jet_dw<M: Multiplier>(
    w_re: (f64, f64),
    y: f64,
    step_s: f64,
    n_ord: usize,
    inv_k: &[(f64, f64); 36],
    out_re: &mut [(f64, f64); 36],
    out_im: &mut [(f64, f64); 36],
    zav: &mut [f64; 36],
) {
    out_re[0] = (1.0, 0.0);
    zav[0] += 1.0;
    let nf = f64::from(u32::try_from(n_ord).unwrap_or(0));
    let (shift_n, cutoff, m_terms): (i64, usize, usize) = if w_re.0 >= M::mul_add(0.7, nf, 24.5) {
        (
            0,
            if w_re.0 >= M::mul_add(0.5, nf, 110.0) {
                5
            } else if w_re.0 >= M::mul_add(0.5, nf, 80.0) {
                9
            } else {
                17
            },
            0,
        )
    } else if y <= 4.0 {
        (5, 32, 18)
    } else if y <= 16.0 {
        (5, 32, 21)
    } else if y <= 32.0 {
        (6, 64, 18)
    } else {
        (6, 64, 24)
    };
    {
        // Composite factors of idx < 64 satisfy p_fac, q_fac <= 31; scoped off EM stack.
        let mut pows = [[(0.0_f64, 0.0_f64); 2]; 32];
        pows[1] = [(1.0, 0.0), (0.0, 0.0)];
        for idx in 2..cutoff {
            #[expect(clippy::indexing_slicing, reason = "idx < cutoff <= 64")]
            let log_m: (f64, f64) = Tables::ZETA_DERIV_LOGS[idx].into();
            let (p_fac, q_fac) = Tables::ZETA_DERIV_FACTOR_PAIR
                .get(idx)
                .copied()
                .unwrap_or((0, 0));
            let base = if p_fac == 0 {
                let mag = ZetaDeriv::exp_dw::<M>(M::double_product_norm((-w_re.0, -w_re.1), log_m));
                let turns =
                    M::double_product_norm(M::scale_double(y, log_m), Tables::INV_PI.into());
                let (c, s) = ZetaDeriv::sin_cos_half_turn_dw::<M>(turns);
                [
                    M::double_product_norm(mag, c),
                    M::double_product_norm(mag, s),
                ]
            } else {
                M::double_complex_product(
                    pows.get(usize::from(p_fac)).copied().unwrap_or_default(),
                    pows.get(usize::from(q_fac)).copied().unwrap_or_default(),
                )
            };
            if let Some(slot) = pows.get_mut(idx) {
                *slot = base;
            }
            let step = M::scale_double(step_s, log_m);
            let [mut tr, mut ti] = base;
            for k_idx in 0..=n_ord {
                if let (Some(sr), Some(si)) = (out_re.get_mut(k_idx), out_im.get_mut(k_idx)) {
                    *sr = f64::double_sum_norm(*sr, tr);
                    *si = f64::double_sum_norm(*si, ti);
                }
                if let Some(slot) = zav.get_mut(k_idx) {
                    *slot += tr.0.abs() + ti.0.abs();
                }
                if k_idx == n_ord {
                    break;
                }
                let fac =
                    M::double_product_norm(step, inv_k.get(k_idx + 1).copied().unwrap_or_default());
                (tr, ti) = (
                    M::double_product_norm(tr, fac),
                    M::double_product_norm(ti, fac),
                );
            }
        }
    }
    if m_terms == 0 {
        return;
    }
    let inv_n = 1.0_f64.scale(-shift_n);
    let mut eln = [(0.0_f64, 0.0_f64); 36];
    let n_pow = add_em_integral_jet_dw::<M>(
        w_re, y, step_s, inv_n, cutoff, n_ord, inv_k, &mut eln, out_re, out_im, zav,
    );
    add_em_bernoulli_jet_dw::<M>(
        w_re, y, step_s, inv_n, n_pow, m_terms, n_ord, &eln, out_re, out_im, zav,
    );
}

/// Euler–Maclaurin integral and boundary stage of `fill_zeta_jet_dw`.
#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "Fixed stack buffers avoid heap allocation inside the hot FMA dispatcher"
)]
#[inline(always)]
fn add_em_integral_jet_dw<M: Multiplier>(
    w_re: (f64, f64),
    y: f64,
    step_s: f64,
    inv_n: f64,
    cutoff: usize,
    n_ord: usize,
    inv_k: &[(f64, f64); 36],
    eln: &mut [(f64, f64); 36],
    out_re: &mut [(f64, f64); 36],
    out_im: &mut [(f64, f64); 36],
    zav: &mut [f64; 36],
) -> [(f64, f64); 2] {
    #[expect(
        clippy::indexing_slicing,
        reason = "m_terms > 0 leaves cutoff at 32 or 64"
    )]
    let log_n: (f64, f64) = Tables::ZETA_DERIV_LOGS[cutoff].into();
    let (wm1_h, wm1_e) = w_re.0.two_sum(-1.0);
    let wm1 = wm1_h.two_sum(wm1_e + w_re.1);
    let inv_wm1 = M::double_complex_reciprocal(wm1, (-y, 0.0));
    let mag_n = ZetaDeriv::exp_dw::<M>(M::double_product_norm((-wm1.0, -wm1.1), log_n));
    let (cn, sn) = ZetaDeriv::sin_cos_half_turn_dw::<M>(M::double_product_norm(
        M::scale_double(y, log_n),
        Tables::INV_PI.into(),
    ));
    let n_pow = [
        M::double_product_norm(mag_n, cn),
        M::double_product_norm(mag_n, sn),
    ];
    let step_n = M::scale_double(step_s, log_n);
    eln[0] = (1.0, 0.0);
    for k_idx in 1..=n_ord {
        let prev = eln.get(k_idx - 1).copied().unwrap_or_default();
        let ik = inv_k.get(k_idx).copied().unwrap_or_default();
        if let Some(slot) = eln.get_mut(k_idx) {
            *slot = M::double_product_norm(M::double_product_norm(prev, step_n), ik);
        }
    }
    let bnd = [
        (0.5 * inv_n * n_pow[0].0, 0.5 * inv_n * n_pow[0].1),
        (0.5 * inv_n * n_pow[1].0, 0.5 * inv_n * n_pow[1].1),
    ];
    let mut ik_v = M::double_complex_product(n_pow, inv_wm1);
    out_re[0] = f64::double_sum_norm(out_re[0], f64::double_sum_norm(ik_v[0], bnd[0]));
    out_im[0] = f64::double_sum_norm(out_im[0], f64::double_sum_norm(ik_v[1], bnd[1]));
    zav[0] += ik_v[0].0.abs() + ik_v[1].0.abs() + bnd[0].0.abs() + bnd[1].0.abs();
    for k_idx in 1..=n_ord {
        let ek = eln.get(k_idx).copied().unwrap_or_default();
        let nr = f64::double_sum_norm(
            M::scale_double(step_s, ik_v[0]),
            M::double_product_norm(n_pow[0], ek),
        );
        let ni = f64::double_sum_norm(
            M::scale_double(step_s, ik_v[1]),
            M::double_product_norm(n_pow[1], ek),
        );
        ik_v = M::double_complex_product([nr, ni], inv_wm1);
        let (bnd_re, bnd_im) = (
            M::double_product_norm(bnd[0], ek),
            M::double_product_norm(bnd[1], ek),
        );
        if let (Some(sr), Some(si)) = (out_re.get_mut(k_idx), out_im.get_mut(k_idx)) {
            *sr = f64::double_sum_norm(*sr, f64::double_sum_norm(ik_v[0], bnd_re));
            *si = f64::double_sum_norm(*si, f64::double_sum_norm(ik_v[1], bnd_im));
        }
        if let Some(slot) = zav.get_mut(k_idx) {
            *slot += ik_v[0].0.abs() + ik_v[1].0.abs() + bnd_re.0.abs() + bnd_im.0.abs();
        }
    }
    n_pow
}

/// Bernoulli stage of `fill_zeta_jet_dw` in FMA double words.
#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "Fixed stack buffers avoid heap allocation inside the hot FMA dispatcher"
)]
#[inline(always)]
fn add_em_bernoulli_jet_dw<M: Multiplier>(
    w_re: (f64, f64),
    y: f64,
    step_s: f64,
    inv_n: f64,
    n_pow: [(f64, f64); 2],
    m_terms: usize,
    n_ord: usize,
    eln: &[(f64, f64); 36],
    out_re: &mut [(f64, f64); 36],
    out_im: &mut [(f64, f64); 36],
    zav: &mut [f64; 36],
) {
    let s_sc = step_s * inv_n;
    let mut poly = [[(0.0_f64, 0.0_f64); 2]; 36];
    poly[0] = [(w_re.0 * inv_n, w_re.1 * inv_n), (-y * inv_n, 0.0)];
    poly[1] = [(-s_sc, 0.0), (0.0, 0.0)];
    let mut deg: usize = 1;
    let mut eln_max = [0.0_f64; 36];
    let mut run_e = 0.0_f64;
    for k_idx in 0..=n_ord {
        run_e = run_e.max(eln.get(k_idx).copied().unwrap_or_default().0.abs());
        if let Some(slot) = eln_max.get_mut(k_idx) {
            *slot = run_e;
        }
    }
    let n_sc = [
        (n_pow[0].0 * inv_n, n_pow[0].1 * inv_n),
        (n_pow[1].0 * inv_n, n_pow[1].1 * inv_n),
    ];
    for (m_idx, &b_row) in Tables::ZETA_DERIV_BERNOULLI
        .iter()
        .take(m_terms)
        .enumerate()
    {
        if m_idx > 0 {
            for add in [2 * m_idx - 1, 2 * m_idx] {
                let (ch, ce) = w_re.0.two_sum(f64::from(u32::try_from(add).unwrap_or(0)));
                let sr = ch.two_sum(ce + w_re.1);
                let sh = [(sr.0 * inv_n, sr.1 * inv_n), (-y * inv_n, 0.0)];
                let next_deg = (deg + 1).min(n_ord);
                for idx in (1..=next_deg).rev() {
                    let prev = poly.get(idx - 1).copied().unwrap_or_default();
                    let cur = poly.get(idx).copied().unwrap_or_default();
                    let pr = M::double_complex_product(cur, sh);
                    let nr = f64::double_sum(pr[0], M::scale_double(-s_sc, prev[0]));
                    let ni = f64::double_sum(pr[1], M::scale_double(-s_sc, prev[1]));
                    if let Some(slot) = poly.get_mut(idx) {
                        *slot = [nr.0.two_sum(nr.1), ni.0.two_sum(ni.1)];
                    }
                }
                poly[0] = M::double_complex_product(poly[0], sh);
                deg = next_deg;
            }
        }
        let b_fac = [
            M::double_product_norm(n_sc[0], b_row.into()),
            M::double_product_norm(n_sc[1], b_row.into()),
        ];
        let b_norm = b_fac[0].0.abs() + b_fac[1].0.abs();
        let mut p_max = 0.0_f64;
        for p in poly.iter().take(deg + 1) {
            p_max = p_max.max(p[0].0.abs() + p[1].0.abs());
        }
        let bp_max = b_norm * p_max;
        for k_idx in 0..=n_ord {
            let max_r = k_idx.min(deg);
            let k_bound = bp_max
                * f64::from(u32::try_from(max_r + 1).unwrap_or(36))
                * eln_max.get(k_idx).copied().unwrap_or(0.0);
            let cur_zav = zav.get(k_idx).copied().unwrap_or(0.0);
            if k_bound <= cur_zav * f64::from_bits(0x3cd0_0000_0000_0000) {
                let (mut cr, mut ci, mut cenv) = (0.0_f64, 0.0_f64, 0.0_f64);
                for r_idx in 0..=max_r {
                    let p = poly.get(r_idx).copied().unwrap_or_default();
                    let ek = eln.get(k_idx - r_idx).copied().unwrap_or_default().0;
                    let (pr, pi) = (p[0].0 * ek, p[1].0 * ek);
                    cr += pr;
                    ci += pi;
                    cenv += pr.abs() + pi.abs();
                }
                let add_r = M::mul_add(b_fac[0].0, cr, -(b_fac[1].0 * ci));
                let add_i = M::mul_add(b_fac[0].0, ci, b_fac[1].0 * cr);
                if let (Some(sr), Some(si)) = (out_re.get_mut(k_idx), out_im.get_mut(k_idx)) {
                    *sr = f64::double_sum_norm(*sr, (add_r, 0.0));
                    *si = f64::double_sum_norm(*si, (add_i, 0.0));
                }
                if let Some(slot) = zav.get_mut(k_idx) {
                    *slot = M::mul_add(b_norm, cenv, *slot);
                }
                continue;
            }
            let (mut cr, mut ci) = ((0.0_f64, 0.0_f64), (0.0_f64, 0.0_f64));
            let mut cenv = 0.0_f64;
            for r_idx in 0..=max_r {
                let p = poly.get(r_idx).copied().unwrap_or_default();
                let ek = eln.get(k_idx - r_idx).copied().unwrap_or_default();
                let pr = M::double_product_norm(p[0], ek);
                let pi = M::double_product_norm(p[1], ek);
                cr = f64::double_sum_norm(cr, pr);
                ci = f64::double_sum_norm(ci, pi);
                cenv += pr.0.abs() + pi.0.abs();
            }
            let add = M::double_complex_product(b_fac, [cr, ci]);
            if let (Some(sr), Some(si)) = (out_re.get_mut(k_idx), out_im.get_mut(k_idx)) {
                *sr = f64::double_sum_norm(*sr, add[0]);
                *si = f64::double_sum_norm(*si, add[1]);
            }
            if let Some(slot) = zav.get_mut(k_idx) {
                *slot = M::mul_add(b_norm, cenv, *slot);
            }
        }
    }
}

/// FMA double-word complex convolution $\sum f_{j}z_{n - j}$ and augmented
/// envelope $\sum g_{j}(|z_{n - j}| + 2^{-88}\operatorname{Zav_{n - j}})$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside FMA-enabled dispatcher"
)]
#[inline(always)]
fn convolve_dw<M: Multiplier>(
    f_re: &[(f64, f64); 36],
    f_im: &[(f64, f64); 36],
    g_env: &[f64; 36],
    z_re: &[(f64, f64); 36],
    z_im: &[(f64, f64); 36],
    zav: &[f64; 36],
    n_ord: usize,
) -> ((f64, f64), (f64, f64), f64) {
    let (mut ar, mut ai, mut env) = ((0.0_f64, 0.0_f64), (0.0_f64, 0.0_f64), 0.0_f64);
    for j_idx in 0..=n_ord {
        let fr = f_re.get(j_idx).copied().unwrap_or_default();
        let fi = f_im.get(j_idx).copied().unwrap_or_default();
        let gv = g_env.get(j_idx).copied().unwrap_or(0.0);
        let zr = z_re.get(n_ord - j_idx).copied().unwrap_or_default();
        let zi = z_im.get(n_ord - j_idx).copied().unwrap_or_default();
        let zv = zav.get(n_ord - j_idx).copied().unwrap_or(0.0);
        let pr = M::double_complex_product([fr, fi], [zr, zi]);
        ar = f64::double_sum(ar, pr[0]);
        ai = f64::double_sum(ai, pr[1]);
        let za = M::mul_add(
            Root::sqrt(M::mul_add(zr.0, zr.0, zi.0 * zi.0)),
            1.000_01,
            zv.scale(-88),
        );
        env = M::mul_add(gv, za, env);
    }
    (ar.0.two_sum(ar.1), ai.0.two_sum(ai.1), env)
}
