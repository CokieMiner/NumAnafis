//! Complex merged functional-equation jets for $\zeta^{(n)}(x + iy)$
//! ($x < -1/2$, $y > 0$, $1 \le n \le 600$) and shared `[Wide; 2]` jet
//! primitives (`stirling_log_jet`, `exp_jet`, `convolve`).
//!
//! Ordered top-down by execution:
//! 1. `LhpJet` and `RhpJet`:
//!    functional-equation and direct Euler–Maclaurin `Wide` jets.
//! 2. `FillComplexZetaJet` and `add_em_bernoulli_jet_wide`: scaled
//!    $\zeta(w - s\tau)$ jet via direct Dirichlet or certified 5-tier EM.
//! 3. Shared `[Wide; 2]` jet building blocks on `ComplexZetaDeriv`:
//!    `stirling_log_jet`, `exp_jet`, `convolve` (reused by `rs_eval`).
//!
//! The proof is in `complex_zeta_deriv_jet.md`.

use core::marker::PhantomData;

use crate::types::Complex;

use super::{
    Binary, ComplexZetaDeriv, HMinus, Kernel, Multiplier, Root, Rounding, Tables, Wide, ZetaDeriv,
};

/// Borrowed stack workspace shared between `CAP = 65` and `CAP = 601` frames
/// so `LhpJetRun` compiles once instead of twice.
struct LhpJetBufs<'buf> {
    l_re: &'buf mut [Wide],
    l_im: &'buf mut [Wide],
    l_err: &'buf mut [Wide],
    f_re: &'buf mut [Wide],
    f_im: &'buf mut [Wide],
    g_env: &'buf mut [Wide],
    z_re: &'buf mut [Wide],
    z_im: &'buf mut [Wide],
    zav: &'buf mut [Wide],
}

/// Borrowed output buffers for `FillComplexZetaJet`.
struct ZetaJetOut<'buf> {
    out_re: &'buf mut [Wide],
    out_im: &'buf mut [Wide],
    zav: &'buf mut [Wide],
}

/// Borrowed input/output buffers for `StirlingLogJet`.
struct StirlingJetOut<'buf> {
    re: &'buf mut [Wide],
    im: &'buf mut [Wide],
    err: &'buf mut [Wide],
}

/// Borrowed input/output buffers for `ExpJet`.
struct ExpJetBufs<'buf> {
    l_re: &'buf mut [Wide],
    l_im: &'buf mut [Wide],
    l_err: &'buf mut [Wide],
    f_re: &'buf mut [Wide],
    f_im: &'buf mut [Wide],
    g_env: &'buf mut [Wide],
}

/// Merged complex-exponential LHP functional-equation jet for $x < -1/2$, $y > 0$,
/// $\max(1 - x, y) \ge 12$, $1 \le n \le 600$. Dispatches $n \le 64$ to a compact
/// 65-slot frame and $n > 64$ to a 601-slot frame; returns `None` if the augmented
/// running error envelope exponent exceeds the result exponent by more than $26$,
/// or for $n > 35$ in the Euler–Maclaurin regime.
#[derive(Clone, Copy, Debug)]
pub struct LhpJet;

impl Kernel for LhpJet {
    type First = f64;
    type Second = f64;
    type Third = u64;
    type Output = Option<Complex<f64>>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatches immediately into its sized cold FMA-enabled frame"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, order: u64) -> Option<Complex<f64>> {
        if order <= 64 {
            lhp_jet_alloc::<65>(x, y, order)
        } else {
            lhp_jet_alloc::<601>(x, y, order)
        }
    }
}

/// Allocate `[Wide; CAP]` stack workspace (`CAP = 65` or `601`) and delegate to
/// the single non-generic `LhpJetRun` kernel.
#[cold]
#[inline(never)]
fn lhp_jet_alloc<const CAP: usize>(x: f64, y: f64, order: u64) -> Option<Complex<f64>> {
    let zero = Wide::new((0.0, 0.0), 0);
    let (mut l_re, mut l_im, mut l_err) = ([zero; CAP], [zero; CAP], [zero; CAP]);
    let (mut f_re, mut f_im, mut g_env) = ([zero; CAP], [zero; CAP], [zero; CAP]);
    let (mut z_re, mut z_im, mut zav) = ([zero; CAP], [zero; CAP], [zero; CAP]);
    LhpJetRun::evaluate_cold(
        (x, y),
        order,
        LhpJetBufs {
            l_re: &mut l_re,
            l_im: &mut l_im,
            l_err: &mut l_err,
            f_re: &mut f_re,
            f_im: &mut f_im,
            g_env: &mut g_env,
            z_re: &mut z_re,
            z_im: &mut z_im,
            zav: &mut zav,
        },
    )
}

/// Merged complex-exponential LHP functional-equation jet over borrowed slices.
#[derive(Clone, Copy, Debug)]
struct LhpJetRun<'buf>(PhantomData<&'buf mut ()>);

impl<'buf> Kernel for LhpJetRun<'buf> {
    type First = (f64, f64);
    type Second = u64;
    type Third = LhpJetBufs<'buf>;
    type Output = Option<Complex<f64>>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (x, y): (f64, f64),
        order: u64,
        bufs: LhpJetBufs<'buf>,
    ) -> Option<Complex<f64>> {
        let zero = Wide::new((0.0, 0.0), 0);
        let n_ord = usize::try_from(order).unwrap_or(0);
        let w_re = 1.0_f64.two_sum(-x);
        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        let dirichlet_edge = M::mul_add(0.7, nf, 24.5);
        if w_re.0 < dirichlet_edge && (n_ord > 35 || y > 256.0) {
            return None;
        }

        ComplexZetaDeriv::stirling_log_jet(
            w_re,
            -y,
            n_ord,
            (0.0, 0.0),
            bufs.l_re,
            bufs.l_im,
            bufs.l_err,
        );

        // Exact power-of-two scale s = 2^{-shift}.
        let l1_abs = ZetaDeriv::hypot_f64::<M>(
            bufs.l_re.get(1).copied().unwrap_or(zero).round().abs(),
            bufs.l_im.get(1).copied().unwrap_or(zero).round().abs(),
        );
        let shift = (l1_abs + Tables::HALF_PI[0]).exponent() + 1;
        let step_s = 1.0_f64.scale(-shift);

        ComplexZetaDeriv::exp_jet(
            bufs.l_re, bufs.l_im, bufs.l_err, shift, n_ord, false, bufs.f_re, bufs.f_im, bufs.g_env,
        );

        let _ = FillComplexZetaJet::evaluate_cold(
            w_re,
            (y, step_s, n_ord),
            ZetaJetOut {
                out_re: bufs.z_re,
                out_im: bufs.z_im,
                zav: bufs.zav,
            },
        );
        let (h_re, h_im, total_env) = ComplexZetaDeriv::convolve::<M>(
            bufs.f_re, bufs.f_im, bufs.g_env, bufs.z_re, bufs.z_im, bufs.zav, n_ord,
        );

        let (comb_re, comb_im, comb_env) = if y >= 24.0 {
            (h_re, h_im, total_env)
        } else {
            // 0 < y < 24: pair H_- - e^{i*pi*z} H_+, updating scaled l_im[1] & l_err[1] in place.
            if let (Some(lr1), Some(li1), Some(le1)) = (
                bufs.l_re.get(1).copied(),
                bufs.l_im.get_mut(1),
                bufs.l_err.get_mut(1),
            ) {
                *li1 = li1.plus(Wide::new(Tables::PI.into(), -shift));
                *le1 = ComplexZetaDeriv::wide_hypot::<M>(lr1, *li1)
                    .plus(Wide::new((1.0, 0.0), -92 - shift));
            }
            ComplexZetaDeriv::exp_jet(
                bufs.l_re, bufs.l_im, bufs.l_err, shift, n_ord, true, bufs.f_re, bufs.f_im,
                bufs.g_env,
            );
            let (pos_re, pos_im, pos_env) = ComplexZetaDeriv::convolve::<M>(
                bufs.f_re, bufs.f_im, bufs.g_env, bufs.z_re, bufs.z_im, bufs.zav, n_ord,
            );
            let neg_py = M::scale_double(-y, Tables::PI.into());
            let decay = ZetaDeriv::exp_wide::<M>(neg_py.0, neg_py.1);
            let (cx, sx) = ComplexZetaDeriv::unit_half_turn_wide::<M>((x, 0.0));
            let [sub_re, sub_im] = Wide::complex_product::<M>(
                [decay.times::<M>(cx), decay.times::<M>(sx)],
                [pos_re, pos_im],
            );
            (
                h_re.plus(sub_re.negated()),
                h_im.plus(sub_im.negated()),
                total_env.plus(decay.times::<M>(pos_env)),
            )
        };

        let comb_norm = comb_re.size().plus(comb_im.size());
        if comb_norm.high() == 0.0 || comb_env.exponent() > comb_norm.exponent() + 26 {
            return None;
        }
        let [prod_re, prod_im] = Wide::complex_product::<M>(
            HMinus::evaluate_cold((x, 0.0), (y, 0.0), ()),
            [comb_re, comb_im],
        );
        let fac = ZetaDeriv::factorial_wide::<M>(order);
        let scale_exp = shift * i64::try_from(order).unwrap_or(0);
        let fin_re = prod_re.times::<M>(fac).scale(scale_exp);
        let fin_im = prod_im.times::<M>(fac).scale(scale_exp);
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
}

/// Direct complex Euler–Maclaurin jet on $\operatorname{Re} z \ge -1/2$, $0 < y \le 256$,
/// $1 \le n \le 35$. Returns `None` if the augmented envelope exponent exceeds the
/// result exponent by more than $26$ ($88 - 62$).
#[derive(Clone, Copy, Debug)]
pub struct RhpJet;

impl Kernel for RhpJet {
    type First = f64;
    type Second = f64;
    type Third = u64;
    type Output = Option<Complex<f64>>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, order: u64) -> Option<Complex<f64>> {
        let zero = Wide::new((0.0, 0.0), 0);
        let n_ord = usize::try_from(order).unwrap_or(0);
        let (mut z_re, mut z_im, mut zav) = ([zero; 36], [zero; 36], [zero; 36]);
        let env = FillComplexZetaJet::evaluate_cold(
            (x, 0.0),
            (y, 0.25, n_ord),
            ZetaJetOut {
                out_re: &mut z_re,
                out_im: &mut z_im,
                zav: &mut zav,
            },
        );
        let zr = z_re.get(n_ord).copied().unwrap_or(zero);
        let zi = z_im.get(n_ord).copied().unwrap_or(zero);
        let z_norm = zr.size().plus(zi.size());
        let env_aug = env.plus(env.scale(-88));
        if z_norm.high() == 0.0 || env_aug.exponent() > z_norm.exponent() + 26 {
            return None;
        }
        let fac = ZetaDeriv::factorial_wide::<M>(order);
        let scale_exp = 2 * i64::try_from(order).unwrap_or(0);
        let (re_w, im_w) = if order & 1 != 0 {
            (zr.negated(), zi)
        } else {
            (zr, zi.negated())
        };
        Some(Complex {
            re: re_w.times::<M>(fac).scale(scale_exp).round(),
            im: im_w.times::<M>(fac).scale(scale_exp).round(),
        })
    }
}

/// Outlined cold `Kernel` filling the scaled complex $\zeta(w - s\tau)$ jet
/// ($w = w_{\text{re}} - iy$) via direct Dirichlet ($K = 17$) when
/// $w_{\text{re}} \ge 24.5 + 0.7n$, else certified 5-tier EM ($y \le 256, n \le 35$).
#[derive(Clone, Copy, Debug)]
struct FillComplexZetaJet<'buf>(PhantomData<&'buf mut ()>);

impl<'buf> Kernel for FillComplexZetaJet<'buf> {
    type First = (f64, f64);
    type Second = (f64, f64, usize);
    type Third = ZetaJetOut<'buf>;
    type Output = Wide;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        w_re: (f64, f64),
        (y, step_s, n_ord): (f64, f64, usize),
        out: ZetaJetOut<'buf>,
    ) -> Wide {
        let zero = Wide::new((0.0, 0.0), 0);
        let mut env = zero;
        if let Some(slot) = out.out_re.first_mut() {
            *slot = Wide::new((1.0, 0.0), 0);
        }
        if let Some(slot) = out.zav.first_mut() {
            *slot = slot.plus(Wide::new((1.0, 0.0), 0));
        }
        let s_w = Wide::new((step_s, 0.0), 0);
        let nf = f64::from(u32::try_from(n_ord).unwrap_or(0));
        let (cutoff, m_terms): (usize, usize) = if w_re.0 >= M::mul_add(0.7, nf, 24.5) {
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
            let (e1, e2) = M::double_product_norm((-w_re.0, -w_re.1), log_m);
            let mag = ZetaDeriv::exp_wide::<M>(e1, e2);
            let [ph_re, ph_im] = ComplexZetaDeriv::unit_phase_wide::<M>(idx, log_m, (y, 0.0));
            let (mut t_re, mut t_im) = (mag.times::<M>(ph_re), mag.times::<M>(ph_im.negated()));
            let step = Wide::new(log_m, 0).times::<M>(s_w);
            for k_idx in 0..=n_ord {
                if let (Some(sr), Some(si)) = (out.out_re.get_mut(k_idx), out.out_im.get_mut(k_idx))
                {
                    *sr = sr.plus(t_re);
                    *si = si.plus(t_im);
                }
                let mag_k = t_re.size().plus(t_im.size());
                if let Some(slot) = out.zav.get_mut(k_idx) {
                    *slot = slot.plus(mag_k);
                }
                if k_idx == n_ord {
                    env = env.plus(mag_k);
                    break;
                }
                let fac = step.over::<M>(Wide::new(
                    (f64::from(u32::try_from(k_idx + 1).unwrap_or(1)), 0.0),
                    0,
                ));
                (t_re, t_im) = (t_re.times::<M>(fac), t_im.times::<M>(fac));
            }
        }
        if m_terms == 0 {
            return env;
        }

        // 2. Euler–Maclaurin integral + boundary + Bernoulli stages (n_ord <= 35).
        let mut eln = [zero; 36];
        let (n_pow, cut_f, int_env) = add_em_integral_jet_wide::<M>(
            w_re, y, s_w, cutoff, n_ord, &mut eln, out.out_re, out.out_im, out.zav,
        );
        env.plus(int_env).plus(add_em_bernoulli_jet_wide::<M>(
            w_re, y, s_w, cut_f, n_pow, m_terms, n_ord, &eln, out.out_re, out.out_im, out.zav,
        ))
    }
}

/// Euler–Maclaurin integral and boundary stage of `fill_complex_zeta_jet`.
#[expect(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "Fixed stack buffers avoid heap allocation inside the cold FMA-enabled jet"
)]
#[inline(always)]
fn add_em_integral_jet_wide<M: Multiplier>(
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
    let inv_wm1 = Wide::complex_reciprocal::<M>(Wide::new(wm1, 0), Wide::new((-y, 0.0), 0));
    let (ep_h, ep_l) = M::double_product_norm((-wm1.0, -wm1.1), log_n);
    let mag_n = ZetaDeriv::exp_wide::<M>(ep_h, ep_l);
    let [ph_re, ph_im] = ComplexZetaDeriv::unit_phase_wide::<M>(cutoff, log_n, (y, 0.0));
    let n_pow = [mag_n.times::<M>(ph_re), mag_n.times::<M>(ph_im.negated())];
    let step_n = Wide::new(log_n, 0).times::<M>(s_w);

    if let Some(first) = eln.first_mut() {
        *first = Wide::new((1.0, 0.0), 0);
    }
    for k_idx in 1..=n_ord {
        let kf = f64::from(u32::try_from(k_idx).unwrap_or(1));
        let prev = eln.get(k_idx - 1).copied().unwrap_or(zero);
        if let Some(slot) = eln.get_mut(k_idx) {
            *slot = prev.times::<M>(step_n).over::<M>(Wide::new((kf, 0.0), 0));
        }
    }
    let bnd_scale = Wide::new((0.5, 0.0), 0).over::<M>(Wide::new((cut_f, 0.0), 0));
    let bnd = [
        n_pow[0].times::<M>(bnd_scale),
        n_pow[1].times::<M>(bnd_scale),
    ];
    let mut ik = Wide::complex_product::<M>(n_pow, inv_wm1);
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
            ik[0].times::<M>(s_w).plus(n_pow[0].times::<M>(ek)),
            ik[1].times::<M>(s_w).plus(n_pow[1].times::<M>(ek)),
        ];
        ik = Wide::complex_product::<M>(num, inv_wm1);
        let (b_re, b_im) = (bnd[0].times::<M>(ek), bnd[1].times::<M>(ek));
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
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "Fixed stack buffers avoid heap allocation inside the cold FMA-enabled jet"
)]
#[inline(always)]
fn add_em_bernoulli_jet_wide<M: Multiplier>(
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
    let inv_n2 = Wide::new((1.0, 0.0), 0).over::<M>(Wide::new((cut_f * cut_f, 0.0), 0));
    // Truncating polynomial degree at n_ord <= 35 is exact because convolution
    // only reads indices r <= k_idx <= n_ord.
    let mut poly_re = [zero; 36];
    let mut poly_im = [zero; 36];
    poly_re[0] = Wide::new(w_re, 0);
    poly_im[0] = Wide::new((-y, 0.0), 0);
    poly_re[1] = s_w.negated();
    let mut deg: usize = 1;
    let mut n_fac = [n_pow[0].times::<M>(inv_n2), n_pow[1].times::<M>(inv_n2)];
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
                let next_deg = (deg + 1).min(n_ord);
                for idx in (1..=next_deg).rev() {
                    let prev_r = poly_re.get(idx - 1).copied().unwrap_or(zero);
                    let prev_i = poly_im.get(idx - 1).copied().unwrap_or(zero);
                    let cur_r = poly_re.get(idx).copied().unwrap_or(zero);
                    let cur_i = poly_im.get(idx).copied().unwrap_or(zero);
                    let [mr, mi] = Wide::complex_product::<M>([cur_r, cur_i], shift_w);
                    if let (Some(dr), Some(di)) = (poly_re.get_mut(idx), poly_im.get_mut(idx)) {
                        *dr = mr.plus(prev_r.times::<M>(s_w).negated());
                        *di = mi.plus(prev_i.times::<M>(s_w).negated());
                    }
                }
                let [p0r, p0i] = Wide::complex_product::<M>([poly_re[0], poly_im[0]], shift_w);
                poly_re[0] = p0r;
                poly_im[0] = p0i;
                deg = next_deg;
            }
            n_fac = [n_fac[0].times::<M>(inv_n2), n_fac[1].times::<M>(inv_n2)];
        }
        let bw = Wide::new(b_row.into(), 0);
        let b_fac = [n_fac[0].times::<M>(bw), n_fac[1].times::<M>(bw)];
        let b_norm = b_fac[0].size().plus(b_fac[1].size());
        for k_idx in 0..=n_ord {
            let max_r = k_idx.min(deg);
            let (mut conv_r, mut conv_i, mut conv_env) = (zero, zero, zero);
            for r_idx in 0..=max_r {
                let pr = poly_re.get(r_idx).copied().unwrap_or(zero);
                let pi = poly_im.get(r_idx).copied().unwrap_or(zero);
                let ek = eln.get(k_idx - r_idx).copied().unwrap_or(zero);
                let tr = pr.times::<M>(ek);
                let ti = pi.times::<M>(ek);
                conv_r = conv_r.plus(tr);
                conv_i = conv_i.plus(ti);
                conv_env = conv_env.plus(tr.size()).plus(ti.size());
            }
            let [add_r, add_i] = Wide::complex_product::<M>(b_fac, [conv_r, conv_i]);
            if let (Some(sr), Some(si)) = (out_re.get_mut(k_idx), out_im.get_mut(k_idx)) {
                *sr = sr.plus(add_r);
                *si = si.plus(add_i);
            }
            let add_env = b_norm.times::<M>(conv_env);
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
    /// (with $\Delta_{1}$ given by `shift_l1`) and $l_{k} = \zeta(k, w)/k$ ($2 \le k \le n \le 600$)
    /// in `[Wide; 2]` (DLMF 5.11.2), dispatched out of line so `LhpJetRun` and `RsEvalRun` share one instantiation.
    pub fn stirling_log_jet(
        w_re: (f64, f64),
        w_im: f64,
        n_ord: usize,
        shift_l1: (f64, f64),
        out_re: &mut [Wide],
        out_im: &mut [Wide],
        out_err: &mut [Wide],
    ) {
        StirlingLogJet::evaluate_cold(
            (w_re, w_im),
            (n_ord, shift_l1),
            StirlingJetOut {
                re: out_re,
                im: out_im,
                err: out_err,
            },
        );
    }

    /// Complex exponential jet recurrence $f_{k} = \frac{1}{k}\sum_{j = 1}^{k}(j s^{j}l_{j})f_{k - j}$
    /// together with its certified Euclidean running error envelope $g_{k}$,
    /// dispatched out of line so `LhpJetRun` and `RsEvalRun` share one instantiation.
    /// When `prescaled` is `false`, scales `l_re`, `l_im`, and `l_err` in place
    /// into $(j s^{j}l_{j}, |j s^{j}l_{j}| + j s^{j}\delta_{j})$ with zero extra arrays.
    #[expect(
        clippy::too_many_arguments,
        reason = "In-place scaling avoids heap allocation and 43 KB of scratch stack buffers"
    )]
    pub fn exp_jet(
        l_re: &mut [Wide],
        l_im: &mut [Wide],
        l_err: &mut [Wide],
        shift: i64,
        n_ord: usize,
        prescaled: bool,
        f_re: &mut [Wide],
        f_im: &mut [Wide],
        g_env: &mut [Wide],
    ) {
        ExpJet::evaluate_cold(
            shift,
            (n_ord, prescaled),
            ExpJetBufs {
                l_re,
                l_im,
                l_err,
                f_re,
                f_im,
                g_env,
            },
        );
    }

    /// Complex convolution $\sum_{j = 0}^{n} f_{j} z_{n - j}$ and augmented
    /// envelope $\sum_{j = 0}^{n} g_{j}(|z_{n - j}| + 2^{-88}\operatorname{Zav_{n - j}})$.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the caller's cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn convolve<M: Multiplier>(
        f_re: &[Wide],
        f_im: &[Wide],
        g_env: &[Wide],
        z_re: &[Wide],
        z_im: &[Wide],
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
            let [pr, pi] = Wide::complex_product::<M>([fr, fi], [zr, zi]);
            acc_re = acc_re.plus(pr);
            acc_im = acc_im.plus(pi);
            let mag = Self::wide_hypot::<M>(zr, zi).plus(zv.scale(-88));
            tot_env = tot_env.plus(gv.times::<M>(mag));
        }
        (acc_re, acc_im, tot_env)
    }
}

/// Outlined cold `Kernel` for `ComplexZetaDeriv::stirling_log_jet`.
#[derive(Clone, Copy, Debug)]
struct StirlingLogJet<'buf>(PhantomData<&'buf mut ()>);

impl<'buf> Kernel for StirlingLogJet<'buf> {
    type First = ((f64, f64), f64);
    type Second = (usize, (f64, f64));
    type Third = StirlingJetOut<'buf>;
    type Output = ();

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (w_re, w_im): ((f64, f64), f64),
        (n_ord, shift_l1): (usize, (f64, f64)),
        out: StirlingJetOut<'buf>,
    ) {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "shifts is in 0..=34 when w_re.0 >= -6"
        )]
        let shifts = if w_im.abs() < 28.0 {
            let min_re = Root::sqrt(M::mul_add(-w_im, w_im, 28.0 * 28.0));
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
        let inv_u =
            Wide::complex_reciprocal::<M>(Wide::new(shifted_re, 0), Wide::new((w_im, 0.0), 0));
        let inv_u2 = Wide::complex_square::<M>(inv_u);

        let (ln_abs, arg_u) = ComplexZetaDeriv::complex_ln_dw_wide::<M>(shifted_re, (w_im, 0.0));
        let mut psi = [
            Wide::new(ln_abs, 0).plus(inv_u[0].scale(-1).negated()),
            Wide::new(arg_u, 0).plus(inv_u[1].scale(-1).negated()),
        ];
        let mut u_even = inv_u2;
        for &b_row in &Tables::ZETA_DERIV_BERNOULLI_DIGAMMA {
            let bw = Wide::new(b_row.into(), 0);
            let t_re = bw.times::<M>(u_even[0]);
            let t_im = bw.times::<M>(u_even[1]);
            psi[0] = psi[0].plus(t_re.negated());
            psi[1] = psi[1].plus(t_im.negated());
            let psi_exp = psi[0].size().exponent().max(psi[1].size().exponent());
            let t_exp = t_re.size().exponent().max(t_im.size().exponent());
            if (t_re.high() == 0.0 && t_im.high() == 0.0) || t_exp < psi_exp - 105 {
                break;
            }
            u_even = Wide::complex_product::<M>(u_even, inv_u2);
        }
        if let (Some(sr), Some(si)) = (out.re.get_mut(1), out.im.get_mut(1)) {
            *sr = Wide::new(Tables::LOG_TWO_PI.into(), 0)
                .plus(Wide::new(shift_l1, 0))
                .plus(psi[0].negated());
            *si = Wide::new(Tables::HALF_PI.into(), 0)
                .negated()
                .plus(psi[1].negated());
        }
        if let Some(slot) = out.err.get_mut(1) {
            *slot = Wide::new((1.0, 0.0), -92);
        }
        stirling_hurwitz_jet_wide::<M>(w_re, w_im, shifts, n_ord, out.re, out.im, out.err);
    }
}

/// Outlined cold `Kernel` for `ComplexZetaDeriv::exp_jet`.
#[derive(Clone, Copy, Debug)]
struct ExpJet<'buf>(PhantomData<&'buf mut ()>);

impl<'buf> Kernel for ExpJet<'buf> {
    type First = i64;
    type Second = (usize, bool);
    type Third = ExpJetBufs<'buf>;
    type Output = ();

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(shift: i64, (n_ord, prescaled): (usize, bool), bufs: ExpJetBufs<'buf>) {
        let zero = Wide::new((0.0, 0.0), 0);
        if !prescaled {
            for idx in 1..=n_ord {
                let lr = bufs.l_re.get(idx).copied().unwrap_or(zero);
                let li = bufs.l_im.get(idx).copied().unwrap_or(zero);
                let kf = f64::from(u32::try_from(idx).unwrap_or(1));
                let idx_i64 = i64::try_from(idx).unwrap_or(0);
                let sr = lr
                    .times::<M>(Wide::new((kf, 0.0), 0))
                    .scale(-shift * idx_i64);
                let si = li
                    .times::<M>(Wide::new((kf, 0.0), 0))
                    .scale(-shift * idx_i64);
                let de = bufs.l_err.get(idx).copied().unwrap_or(zero);
                if let (Some(dr), Some(di), Some(da)) = (
                    bufs.l_re.get_mut(idx),
                    bufs.l_im.get_mut(idx),
                    bufs.l_err.get_mut(idx),
                ) {
                    *dr = sr;
                    *di = si;
                    *da = ComplexZetaDeriv::wide_hypot::<M>(sr, si).plus(
                        de.times::<M>(Wide::new((kf, 0.0), 0))
                            .scale(-shift * idx_i64),
                    );
                }
            }
        }

        if let Some(slot) = bufs.f_re.first_mut() {
            *slot = Wide::new((1.0, 0.0), 0);
        }
        if let Some(slot) = bufs.f_im.first_mut() {
            *slot = zero;
        }
        if let Some(slot) = bufs.g_env.first_mut() {
            *slot = Wide::new((1.0, 0.0), 0);
        }
        for k_idx in 1..=n_ord {
            let (mut acc_re, mut acc_im, mut acc_g) = (zero, zero, zero);
            for j_idx in 1..=k_idx {
                let la = bufs.l_err.get(j_idx).copied().unwrap_or(zero);
                if la.high() == 0.0 {
                    continue;
                }
                let lr = bufs.l_re.get(j_idx).copied().unwrap_or(zero);
                let li = bufs.l_im.get(j_idx).copied().unwrap_or(zero);
                let fr = bufs.f_re.get(k_idx - j_idx).copied().unwrap_or(zero);
                let fi = bufs.f_im.get(k_idx - j_idx).copied().unwrap_or(zero);
                let gv = bufs.g_env.get(k_idx - j_idx).copied().unwrap_or(zero);
                let [pr, pi] = Wide::complex_product::<M>([lr, li], [fr, fi]);
                acc_re = acc_re.plus(pr);
                acc_im = acc_im.plus(pi);
                acc_g = acc_g.plus(la.times::<M>(gv));
            }
            let denom = Wide::new((f64::from(u32::try_from(k_idx).unwrap_or(1)), 0.0), 0);
            if let (Some(sr), Some(si), Some(sg)) = (
                bufs.f_re.get_mut(k_idx),
                bufs.f_im.get_mut(k_idx),
                bufs.g_env.get_mut(k_idx),
            ) {
                *sr = acc_re.over::<M>(denom);
                *si = acc_im.over::<M>(denom);
                *sg = acc_g.over::<M>(denom);
            }
        }
    }
}

/// Hurwitz stage $l_{k} = \zeta(k, w)/k$ ($2 \le k \le n$) and incremental
/// shift-back for `ComplexZetaDeriv::stirling_log_jet`, accumulating term
/// magnitudes in place in `out_err[2..=n]` before scaling by $2^{-93}$.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn stirling_hurwitz_jet_wide<M: Multiplier>(
    w_re: (f64, f64),
    w_im: f64,
    shifts: usize,
    n_ord: usize,
    out_re: &mut [Wide],
    out_im: &mut [Wide],
    out_err: &mut [Wide],
) {
    let zero = Wide::new((0.0, 0.0), 0);
    let target_r = f64::from(u32::try_from(n_ord + 48).unwrap_or(648));
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "mh <= 660 for w_re > -6 and n_ord <= 600"
    )]
    let mh = if n_ord >= 2 && w_im.abs() < target_r {
        let min_re = Root::sqrt(M::mul_add(-w_im, w_im, target_r * target_r));
        Rounding::ceil(min_re - w_re.0).max(0.0) as usize
    } else if n_ord >= 2 && w_re.0 < 1.0 {
        Rounding::ceil(1.0 - w_re.0).max(0.0) as usize
    } else {
        0
    };
    let w_im_w = Wide::new((w_im, 0.0), 0);
    if n_ord >= 2 {
        let (sh, se) = w_re.0.two_sum(f64::from(u32::try_from(mh).unwrap_or(0)));
        let inv_u = Wide::complex_reciprocal::<M>(Wide::new(sh.two_sum(se + w_re.1), 0), w_im_w);
        let inv_u2 = Wide::complex_square::<M>(inv_u);
        let mut u_pow = inv_u;
        for k_idx in 2..=n_ord {
            let kf = f64::from(u32::try_from(k_idx).unwrap_or(2));
            let d0 = Wide::new((kf * (kf - 1.0), 0.0), 0);
            let d1 = Wide::new((kf, 0.0), 0);
            let uk = Wide::complex_product::<M>(u_pow, inv_u);
            let (t0r, t0i) = (u_pow[0].over::<M>(d0), u_pow[1].over::<M>(d0));
            let (t1r, t1i) = (uk[0].scale(-1).over::<M>(d1), uk[1].scale(-1).over::<M>(d1));
            let (mut vr, mut vi) = (t0r.plus(t1r), t0i.plus(t1i));
            let mut mag = t0r
                .size()
                .plus(t0i.size())
                .plus(t1r.size())
                .plus(t1i.size());
            let mut rf = Wide::new((1.0, 0.0), 0);
            let mut up = Wide::complex_product::<M>(u_pow, inv_u2);
            for (m_idx, &b_row) in Tables::ZETA_DERIV_BERNOULLI.iter().take(24).enumerate() {
                let wgt = Wide::new(b_row.into(), 0).times::<M>(rf);
                let (tr, ti) = (wgt.times::<M>(up[0]), wgt.times::<M>(up[1]));
                (vr, vi) = (vr.plus(tr), vi.plus(ti));
                let tmag = tr.size().plus(ti.size());
                mag = mag.plus(tmag);
                if tmag.high() == 0.0
                    || tmag.exponent() < vr.size().exponent().max(vi.size().exponent()) - 105
                {
                    break;
                }
                let f1 = f64::from(u32::try_from(k_idx + 2 * m_idx + 1).unwrap_or(0));
                rf = rf.times::<M>(Wide::new((f1 * (f1 + 1.0), 0.0), 0));
                up = Wide::complex_product::<M>(up, inv_u2);
            }
            if let (Some(sr), Some(si)) = (out_re.get_mut(k_idx), out_im.get_mut(k_idx)) {
                (*sr, *si) = (vr, vi);
            }
            if let Some(sm) = out_err.get_mut(k_idx) {
                *sm = mag;
            }
            u_pow = uk;
        }
    }

    for j_idx in 0..shifts.max(mh) {
        let (wh, we) = w_re.0.two_sum(f64::from(u32::try_from(j_idx).unwrap_or(0)));
        let inv_wj = Wide::complex_reciprocal::<M>(Wide::new(wh.two_sum(we + w_re.1), 0), w_im_w);
        let mut pw = inv_wj;
        if j_idx < shifts
            && let (Some(sr), Some(si)) = (out_re.get_mut(1), out_im.get_mut(1))
        {
            (*sr, *si) = (sr.plus(pw[0]), si.plus(pw[1]));
        }
        if j_idx < mh {
            for k_idx in 2..=n_ord {
                pw = Wide::complex_product::<M>(pw, inv_wj);
                let denom = Wide::new((f64::from(u32::try_from(k_idx).unwrap_or(1)), 0.0), 0);
                let (ar, ai) = (pw[0].over::<M>(denom), pw[1].over::<M>(denom));
                let tmag = ar.size().plus(ai.size());
                let cur = out_err.get(k_idx).copied().unwrap_or(zero);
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
                if let Some(sm) = out_err.get_mut(k_idx) {
                    *sm = cur.plus(tmag);
                }
            }
        }
    }
    for slot in out_err.iter_mut().take(n_ord + 1).skip(2) {
        *slot = slot.scale(-93);
    }
}
