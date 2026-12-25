//! Shifted differentiated Gaussian-trapezoidal Riemann–Siegel for
//! $\zeta^{(n)}(x + iy)$ ($-13 < x < 14$, $256 < y \le 2^{28}$, $1 \le n \le 600$),
//! double-word $\zeta(w) - 1$ evaluation (`value_minus_one_wide`), and
//! fixed-point $H_{-}(w)$ (`h_minus`).
//!
//! Ordered top-down by execution:
//! 1. `RsEval`: absorbs $w_{0}^{+\varepsilon}$ into
//!    $\chi(z + \varepsilon)$ and $w_{0}^{-\varepsilon}$ into
//!    $\overline{\mathcal{R}(1 - \bar z - \bar\varepsilon)}$ using
//!    `ZETA_RS_WEIGHTS` + `COMPLEX_ZETA_DERIV_RS_LO` ($< 2^{-113.9}$).
//! 2. `ValueMinusOneWide`, `HMinus`, and
//!    `ComplexZetaDeriv::{finish_fixed_wide, gamma_correction_dw}`: shared
//!    double-word building blocks.
//! 3. `RsMainSumsJet`, `RsContourJet`, `log1p_cubic_wide`, and
//!    `phase_cos_sin_dw`: leaf evaluators.
//!
//! The proof is in `complex_zeta_deriv_rs.md`.

use core::marker::PhantomData;

use crate::types::Complex;

use super::{
    Binary, ComplexGamma, ComplexZetaCold, ComplexZetaDeriv, FixedPower, Kernel, Multiplier, Root,
    Rounding, Tables, Wide, ZetaDeriv,
};

/// Quadrature half-count $M = 84$ ($|r| \le 3.5$ at step $h = 1/24$).
const RS_M: i32 = 84;

/// Borrowed stack workspace shared between `CAP = 65` and `CAP = 601` frames
/// so `RsEvalRun` compiles once instead of twice.
struct RsEvalBufs<'buf> {
    l_re: &'buf mut [Wide],
    l_im: &'buf mut [Wide],
    l_err: &'buf mut [Wide],
    f_re: &'buf mut [Wide],
    f_im: &'buf mut [Wide],
    g_env: &'buf mut [Wide],
    r1_re: &'buf mut [Wide],
    r1_im: &'buf mut [Wide],
}

/// Borrowed Riemann–Siegel jet accumulators shared by `RsMainSumsJet` and `RsContourJet`.
struct RsJetOut<'buf> {
    r1_re: &'buf mut [Wide],
    r1_im: &'buf mut [Wide],
    r2_re: &'buf mut [Wide],
    r2_im: &'buf mut [Wide],
}

/// Shifted differentiated Riemann–Siegel for $-13 < x < 14$, $256 < y \le 2^{28}$,
/// $1 \le n \le 600$. Dispatches $n \le 64$ to a compact 65-slot frame and
/// $n > 64$ to a 601-slot frame; returns `None` if conditioning exceeds 24 bits.
#[derive(Clone, Copy, Debug)]
pub struct RsEval;

impl Kernel for RsEval {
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
            rs_eval_alloc::<65>(x, y, order)
        } else {
            rs_eval_alloc::<601>(x, y, order)
        }
    }
}

/// Allocate `[Wide; CAP]` stack workspace (`CAP = 65` or `601`) and delegate to
/// the single non-generic `RsEvalRun` kernel.
#[cold]
#[inline(never)]
fn rs_eval_alloc<const CAP: usize>(x: f64, y: f64, order: u64) -> Option<Complex<f64>> {
    let zero = Wide::new((0.0, 0.0), 0);
    let (mut l_re, mut l_im, mut l_err) = ([zero; CAP], [zero; CAP], [zero; CAP]);
    let (mut f_re, mut f_im, mut g_env) = ([zero; CAP], [zero; CAP], [zero; CAP]);
    let (mut r1_re, mut r1_im) = ([zero; CAP], [zero; CAP]);
    RsEvalRun::evaluate_cold(
        (x, y),
        order,
        RsEvalBufs {
            l_re: &mut l_re,
            l_im: &mut l_im,
            l_err: &mut l_err,
            f_re: &mut f_re,
            f_im: &mut f_im,
            g_env: &mut g_env,
            r1_re: &mut r1_re,
            r1_im: &mut r1_im,
        },
    )
}

/// Shifted differentiated Riemann–Siegel kernel over borrowed slices.
#[derive(Clone, Copy, Debug)]
struct RsEvalRun<'buf>(PhantomData<&'buf mut ()>);

impl<'buf> Kernel for RsEvalRun<'buf> {
    type First = (f64, f64);
    type Second = u64;
    type Third = RsEvalBufs<'buf>;
    type Output = Option<Complex<f64>>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (x, y): (f64, f64),
        order: u64,
        bufs: RsEvalBufs<'buf>,
    ) -> Option<Complex<f64>> {
        let zero = Wide::new((0.0, 0.0), 0);
        let n_ord = usize::try_from(order).unwrap_or(0);
        let a_root = Root::sqrt(y / Tables::TWO_PI_TRIPLE[0]);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "6 <= a_root <= 6537 on 256 < y <= 2^28"
        )]
        let n_int = a_root as usize;
        let w0 = f64::from(u32::try_from(n_int).unwrap_or(0)) + 0.5;
        let ln_w0 = ComplexZetaCold::ln_dw::<M>((w0, 0.0));
        let shift = ln_w0.0.exponent() + 1;
        let step_s = 1.0_f64.scale(-shift);

        // 1. Shifted chi(z + s*tau) * w0^{+s*tau} jet (l_1 shifted by +ln_w0).
        let w_re = 1.0_f64.two_sum(-x);
        ComplexZetaDeriv::stirling_log_jet(
            w_re, -y, n_ord, ln_w0, bufs.l_re, bufs.l_im, bufs.l_err,
        );
        ComplexZetaDeriv::exp_jet(
            bufs.l_re, bufs.l_im, bufs.l_err, shift, n_ord, false, bufs.f_re, bufs.f_im, bufs.g_env,
        );
        let fn_norm = bufs
            .f_re
            .get(n_ord)
            .copied()
            .unwrap_or(zero)
            .size()
            .plus(bufs.f_im.get(n_ord).copied().unwrap_or(zero).size());
        let gn_val = bufs.g_env.get(n_ord).copied().unwrap_or(zero);
        if fn_norm.high() == 0.0 || gn_val.exponent() > fn_norm.exponent() + 24 {
            return None;
        }

        // 2. Main sums + contour quadrature: reuse dead l_re / l_im / l_err as r2_re / r2_im / zav2.
        for (sr, si) in bufs
            .l_re
            .iter_mut()
            .zip(bufs.l_im.iter_mut())
            .take(n_ord + 1)
        {
            *sr = zero;
            *si = zero;
        }
        RsMainSumsJet::evaluate_cold(
            ((x, 0.0), (y, 0.0)),
            (n_int, ln_w0, step_s, n_ord),
            RsJetOut {
                r1_re: bufs.r1_re,
                r1_im: bufs.r1_im,
                r2_re: bufs.l_re,
                r2_im: bufs.l_im,
            },
        );
        RsContourJet::evaluate_cold(
            ((x, 0.0), (y, 0.0)),
            (n_int, w0, ln_w0, step_s, n_ord),
            RsJetOut {
                r1_re: bufs.r1_re,
                r1_im: bufs.r1_im,
                r2_re: bufs.l_re,
                r2_im: bufs.l_im,
            },
        );

        // 3. Convolve f with r2, multiply by chi(z) = H_-(z), add r1[n], scale by n! * 2^{shift*n}.
        for (idx, slot) in bufs.l_err.iter_mut().enumerate().take(n_ord + 1) {
            let mag = ComplexZetaDeriv::wide_hypot::<M>(
                bufs.l_re.get(idx).copied().unwrap_or(zero),
                bufs.l_im.get(idx).copied().unwrap_or(zero),
            );
            *slot = mag.plus(mag.scale(-90));
        }
        let (conv_re, conv_im, _) = ComplexZetaDeriv::convolve::<M>(
            bufs.f_re, bufs.f_im, bufs.g_env, bufs.l_re, bufs.l_im, bufs.l_err, n_ord,
        );
        let [prod_re, prod_im] = Wide::complex_product::<M>(
            HMinus::evaluate_cold((x, 0.0), (y, 0.0), ()),
            [conv_re, conv_im],
        );
        let main_re = bufs.r1_re.get(n_ord).copied().unwrap_or(zero);
        let main_im = bufs.r1_im.get(n_ord).copied().unwrap_or(zero);
        let tot_re = main_re.plus(prod_re);
        let tot_im = main_im.plus(prod_im);
        let scale_norm = main_re
            .size()
            .plus(main_im.size())
            .plus(prod_re.size())
            .plus(prod_im.size());
        let tot_norm = tot_re.size().plus(tot_im.size());
        if scale_norm.high() != 0.0
            && (tot_norm.high() == 0.0 || scale_norm.exponent() > tot_norm.exponent() + 24)
        {
            return None;
        }
        let fac = ZetaDeriv::factorial_wide::<M>(order);
        let ord_i64 = i64::try_from(order).unwrap_or(0);
        Some(Complex {
            re: tot_re.times::<M>(fac).scale(shift * ord_i64).round(),
            im: tot_im.times::<M>(fac).scale(shift * ord_i64).round(),
        })
    }
}

/// Double-word $\zeta((x_{h} + x_{l}) + i(y_{h} + y_{l})) - 1$ in `[Wide; 2]` for
/// $1/2 \le x < 14$, $256 < y \le 2^{28} + 600$ ($> 90$ bits relative to $|\zeta - 1|$).
#[derive(Clone, Copy, Debug)]
pub struct ValueMinusOneWide;

impl Kernel for ValueMinusOneWide {
    type First = (f64, f64);
    type Second = (f64, f64);
    type Third = ();
    type Output = [Wide; 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(wx: (f64, f64), wy: (f64, f64), (): ()) -> [Wide; 2] {
        let zero = Wide::new((0.0, 0.0), 0);
        let a_root = Root::sqrt(wy.0 / Tables::TWO_PI_TRIPLE[0]);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "6 <= a_root <= 6538 on 256 < y <= 2^28 + 600"
        )]
        let n_int = a_root as usize;
        let w0 = f64::from(u32::try_from(n_int).unwrap_or(0)) + 0.5;
        let ln_w0 = ComplexZetaCold::ln_dw::<M>((w0, 0.0));
        let (mut r1_re, mut r1_im) = ([zero; 1], [zero; 1]);
        let (mut r2_re, mut r2_im) = ([zero; 1], [zero; 1]);
        RsMainSumsJet::evaluate_cold(
            (wx, wy),
            (n_int, ln_w0, 1.0, 0),
            RsJetOut {
                r1_re: &mut r1_re,
                r1_im: &mut r1_im,
                r2_re: &mut r2_re,
                r2_im: &mut r2_im,
            },
        );
        RsContourJet::evaluate_cold(
            (wx, wy),
            (n_int, w0, ln_w0, 1.0, 0),
            RsJetOut {
                r1_re: &mut r1_re,
                r1_im: &mut r1_im,
                r2_re: &mut r2_re,
                r2_im: &mut r2_im,
            },
        );
        let [prod_re, prod_im] =
            Wide::complex_product::<M>(HMinus::evaluate_cold(wx, wy, ()), [r2_re[0], r2_im[0]]);
        [r1_re[0].plus(prod_re), r1_im[0].plus(prod_im)]
    }
}

/// Fixed-point $H_{-}(w) = i\thinspace (2\pi)^{w - 1} e^{-i\pi w / 2} \Gamma(1 - w)$ in
/// `[Wide; 2]` for double-word $w = (w_{x}, w_{y})$ with $w_{x} < 1/2$, $w_{y} \ge 0$
/// (or $w_{y} \ge 12$). Equals $\chi(w)$ to $> 108.7$ bits whenever $w_{y} \ge 24$.
#[derive(Clone, Copy, Debug)]
pub struct HMinus;

impl Kernel for HMinus {
    type First = (f64, f64);
    type Second = (f64, f64);
    type Third = ();
    type Output = [Wide; 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(wx: (f64, f64), wy: (f64, f64), (): ()) -> [Wide; 2] {
        let (oh, oe) = 1.0_f64.two_sum(-wx.0);
        let w_re = oh.two_sum(oe - wx.1);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "shifts is in 0..=12 when w_re.0 >= 0.5"
        )]
        let shifts = if w_re.0.max(wy.0) < 12.0 {
            Rounding::ceil(12.5 - w_re.0).max(0.0) as usize
        } else {
            0
        };
        let shifts_f = f64::from(u32::try_from(shifts).unwrap_or(0));
        let (uh, ue) = w_re.0.two_sum(shifts_f);
        let u_re = uh.two_sum(ue + w_re.1);
        let [(mu_re, mu_re_lo), (mu_im, mu_im_lo)] =
            ComplexZetaDeriv::gamma_correction_dw::<M>(u_re, wy);
        let mut power = FixedPower::new();
        power.base(
            u_re,
            (-wy.0, -wy.1),
            0,
            &[(0.5 + shifts_f, 0.0), (-wx.0, -wy.0), (-wx.1, -wy.1)],
        );
        power.pi_scaled(wx.0, wy.0, Some(&Tables::ZETA_LOG_TWO_PI_FIXED));
        power.pi_scaled(wx.1, wy.1, Some(&Tables::ZETA_LOG_TWO_PI_FIXED));
        power.pi_scaled(-0.5, 0.0, Some(&Tables::ZETA_LOG_TWO_PI_FIXED));
        power.term(wx.0, wy.0, 0);
        power.term(wx.1, wy.1, 0);
        power.term(-1.0 - shifts_f, 0.0, 0);
        power.term(mu_re, mu_im, 0);
        power.term(mu_re_lo, mu_im_lo, 0);
        power.pi_scaled(0.5 * wy.0, 0.5, None);
        power.pi_scaled(0.5 * wy.1, 0.0, None);
        power.pi_scaled(0.0, -0.5 * wx.0, None);
        power.pi_scaled(0.0, -0.5 * wx.1, None);
        let val = ComplexZetaDeriv::finish_fixed_wide::<M>(&power);
        if shifts == 0 {
            return val;
        }
        let mut denom = [Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
        let neg_wy = Wide::new((-wy.0, -wy.1), 0);
        for step in 0..shifts {
            let (sh_h, sh_e) = w_re.0.two_sum(f64::from(u32::try_from(step).unwrap_or(0)));
            let fac = [Wide::new(sh_h.two_sum(sh_e + w_re.1), 0), neg_wy];
            denom = Wide::complex_product::<M>(denom, fac);
        }
        Wide::complex_product::<M>(val, Wide::complex_reciprocal::<M>(denom[0], denom[1]))
    }
}

impl ComplexZetaDeriv {
    /// 105-bit `[Wide; 2]` exponentiation of a `FixedPower` accumulator via
    /// `real_exponent_wide` and `phase_quadrant` ($|\text{res}| \le 33\pi/128$).
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the caller's cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn finish_fixed_wide<M: Multiplier>(power: &FixedPower) -> [Wide; 2] {
        let exp_w = power.real_exponent_wide::<M>();
        let mag = if exp_w.high() == 0.0 {
            Wide::new((1.0, 0.0), 0)
        } else if exp_w.exponent() >= 20 {
            if exp_w.high() > 0.0 {
                Wide::new((1.0, 0.0), 1_000_000)
            } else {
                Wide::new((0.0, 0.0), 0)
            }
        } else {
            let (eh, el) = exp_w.pair(0);
            ZetaDeriv::exp_wide::<M>(eh, el)
        };
        let (quarter, res) = power.phase_quadrant::<M>();
        let neg_r2 = res.times::<M>(res).negated();
        let mut cos_r = Wide::new((1.0, 0.0), 0);
        let mut sin_r = res;
        let mut c_term = cos_r;
        let mut s_term = res;
        for step in 1_u32..=14 {
            let c_den = f64::from((2 * step - 1) * (2 * step));
            let s_den = f64::from((2 * step) * (2 * step + 1));
            c_term = c_term
                .times::<M>(neg_r2)
                .over::<M>(Wide::new((c_den, 0.0), 0));
            s_term = s_term
                .times::<M>(neg_r2)
                .over::<M>(Wide::new((s_den, 0.0), 0));
            cos_r = cos_r.plus(c_term);
            sin_r = sin_r.plus(s_term);
        }
        let (cos_w, sin_w) = match quarter & 3 {
            0 => (cos_r, sin_r),
            1 => (sin_r.negated(), cos_r),
            2 => (cos_r.negated(), sin_r.negated()),
            _ => (sin_r, cos_r.negated()),
        };
        [mag.times::<M>(cos_w), mag.times::<M>(sin_w)]
    }

    /// Double-word Stirling correction $\mu(u_{\text{re}} - i(y_{h} + y_{l}))$ for
    /// $\max(u_{\text{re}}, y_{h}) \ge 12$, normalized and including first-order $y_{l}$ correction.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the caller's cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn gamma_correction_dw<M: Multiplier>(u_re: (f64, f64), wy: (f64, f64)) -> [(f64, f64); 2] {
        let [(mu_re_raw, mu_re_lo), (mu_im_raw, mu_im_lo)] =
            ComplexGamma::correction::<M>(u_re.0, u_re.1, wy.0);
        let (mut mu_re, mut mu_re_tail) = mu_re_raw.two_sum(mu_re_lo);
        let (mut mu_im, mut mu_im_tail) = (-mu_im_raw).two_sum(-mu_im_lo);
        if wy.1 != 0.0 {
            let inv_r2 = 1.0 / M::mul_add(u_re.0, u_re.0, wy.0 * wy.0);
            let ir = u_re.0 * inv_r2;
            let ii = wy.0 * inv_r2;
            let i2r = M::mul_add(ir, ir, -(ii * ii));
            let i2i = 2.0 * ir * ii;
            let b1 = Tables::ZETA_DERIV_BERNOULLI_DIGAMMA[0][0];
            let b2 = Tables::ZETA_DERIV_BERNOULLI_DIGAMMA[1][0];
            let p_re = M::mul_add(b2, i2r, b1);
            let p_im = b2 * i2i;
            let d_re = -wy.1 * M::mul_add(i2r, p_im, i2i * p_re);
            let d_im = wy.1 * M::mul_add(i2r, p_re, -(i2i * p_im));
            let (rh, re) = mu_re.two_sum(d_re);
            let (ih, ie) = mu_im.two_sum(d_im);
            (mu_re, mu_re_tail) = rh.two_sum(re + mu_re_tail);
            (mu_im, mu_im_tail) = ih.two_sum(ie + mu_im_tail);
        }
        [(mu_re, mu_re_tail), (mu_im, mu_im_tail)]
    }
}

/// Outlined cold `Kernel` for shifted Riemann–Siegel main sums into `r1[0..=n]`
/// (unshifted) and `r2[0..=n]` (shifted by $w_{0}^{-s\tau}$), shared by `RsEvalRun`
/// and `ValueMinusOneWide`.
#[derive(Clone, Copy, Debug)]
struct RsMainSumsJet<'buf>(PhantomData<&'buf mut ()>);

impl<'buf> Kernel for RsMainSumsJet<'buf> {
    type First = ((f64, f64), (f64, f64));
    type Second = (usize, (f64, f64), f64, usize);
    type Third = RsJetOut<'buf>;
    type Output = ();

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (wx, wy): ((f64, f64), (f64, f64)),
        (n_max, ln_w0, step_s, n_ord): (usize, (f64, f64), f64, usize),
        out: RsJetOut<'buf>,
    ) {
        let one = Wide::new((1.0, 0.0), 0);
        let step_one = Wide::new(M::scale_double(-step_s, ln_w0), 0);
        let mut t_one = one;
        for k_idx in 0..=n_ord {
            if let Some(slot) = out.r2_re.get_mut(k_idx) {
                *slot = slot.plus(t_one);
            }
            if k_idx < n_ord {
                let denom = Wide::new((f64::from(u32::try_from(k_idx + 1).unwrap_or(1)), 0.0), 0);
                t_one = t_one.times::<M>(step_one).over::<M>(denom);
            }
        }

        let (oh, oe) = 1.0_f64.two_sum(-wx.0);
        let one_m_x = oh.two_sum(oe - wx.1);
        let s_w = Wide::new((step_s, 0.0), 0);
        let ln_w0_w = Wide::new(ln_w0, 0);
        for idx in 2..=n_max {
            let ln_m =
                ComplexZetaCold::ln_dw::<M>((f64::from(u32::try_from(idx).unwrap_or(2)), 0.0));
            let [cos_w, sin_w] = phase_cos_sin_dw::<M>(wy, ln_m, 0.0);
            let (e1h, e1l) = M::double_product_norm((-wx.0, -wx.1), ln_m);
            let (e2h, e2l) = M::double_product_norm((-one_m_x.0, -one_m_x.1), ln_m);
            let mag1 = ZetaDeriv::exp_wide::<M>(e1h, e1l);
            let mag2 = ZetaDeriv::exp_wide::<M>(e2h, e2l);
            let mut t1_re = mag1.times::<M>(cos_w);
            let mut t1_im = mag1.times::<M>(sin_w);
            let mut t2_re = mag2.times::<M>(cos_w);
            let mut t2_im = mag2.times::<M>(sin_w.negated());

            let ln_m_w = Wide::new(ln_m, 0);
            let step1 = ln_m_w.times::<M>(s_w).negated();
            let step2 = ln_m_w.plus(ln_w0_w.negated()).times::<M>(s_w);
            for k_idx in 0..=n_ord {
                if let (Some(s1r), Some(s1i)) = (out.r1_re.get_mut(k_idx), out.r1_im.get_mut(k_idx))
                {
                    *s1r = s1r.plus(t1_re);
                    *s1i = s1i.plus(t1_im);
                }
                if let (Some(s2r), Some(s2i)) = (out.r2_re.get_mut(k_idx), out.r2_im.get_mut(k_idx))
                {
                    *s2r = s2r.plus(t2_re);
                    *s2i = s2i.plus(t2_im);
                }
                if k_idx < n_ord {
                    let denom =
                        Wide::new((f64::from(u32::try_from(k_idx + 1).unwrap_or(1)), 0.0), 0);
                    let f1 = step1.over::<M>(denom);
                    let f2 = step2.over::<M>(denom);
                    t1_re = t1_re.times::<M>(f1);
                    t1_im = t1_im.times::<M>(f1);
                    t2_re = t2_re.times::<M>(f2);
                    t2_im = t2_im.times::<M>(f2);
                }
            }
        }
    }
}

/// Outlined cold `Kernel` for shifted Riemann–Siegel double-word contour quadrature
/// (`ZETA_RS_WEIGHTS` + `COMPLEX_ZETA_DERIV_RS_LO`) adding into `r1[0..=n]` and `r2[0..=n]`,
/// shared by `RsEvalRun` and `ValueMinusOneWide`.
#[derive(Clone, Copy, Debug)]
struct RsContourJet<'buf>(PhantomData<&'buf mut ()>);

impl<'buf> Kernel for RsContourJet<'buf> {
    type First = ((f64, f64), (f64, f64));
    type Second = (usize, f64, (f64, f64), f64, usize);
    type Third = RsJetOut<'buf>;
    type Output = ();

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (wx, wy): ((f64, f64), (f64, f64)),
        (n_int, w0, ln_w0, step_s, n_ord): (usize, f64, (f64, f64), f64, usize),
        out: RsJetOut<'buf>,
    ) {
        let [tau0, tau1, tau2] = Tables::TWO_PI_TRIPLE;
        let w0_sq = w0 * w0;
        let (tw0, tw0_err) = M::two_product(tau0, w0_sq);
        let (diff_hi, diff_err) = tw0.two_sum(-wy.0);
        let diff_lo = (diff_err - wy.1) + M::mul_add(tau1, w0_sq, M::mul_add(tau2, w0_sq, tw0_err));
        let delta = Wide::new(diff_hi.two_sum(diff_lo), 0).over::<M>(Wide::new((w0, 0.0), 0));
        let t_over_w0_sq = Wide::new(wy, 0).over::<M>(Wide::new((w0_sq, 0.0), 0));

        let [bcos, bsin] = phase_cos_sin_dw::<M>(wy, ln_w0, 0.25);
        let base_ph = if n_int & 1 == 0 {
            [bcos.negated(), bsin.negated()]
        } else {
            [bcos, bsin]
        };
        let (oh, oe) = 1.0_f64.two_sum(-wx.0);
        let one_m_x = oh.two_sum(oe - wx.1);
        let (e1h, e1l) = M::double_product_norm((-wx.0, -wx.1), ln_w0);
        let (e2h, e2l) = M::double_product_norm((-one_m_x.0, -one_m_x.1), ln_w0);
        let scale1 = ZetaDeriv::exp_wide::<M>(e1h, e1l);
        let scale2 = ZetaDeriv::exp_wide::<M>(e2h, e2l);
        let pref1 = [scale1.times::<M>(base_ph[0]), scale1.times::<M>(base_ph[1])];
        let pref2 = [scale2.times::<M>(base_ph[0]), scale2.times::<M>(base_ph[1])];

        let inv_w0 = Wide::new((1.0, 0.0), 0).over::<M>(Wide::new((w0, 0.0), 0));
        let (ln_w0_w, s_w) = (Wide::new(ln_w0, 0), Wide::new((step_s, 0.0), 0));
        let (x_w, omx_w, y_w) = (Wide::new(wx, 0), Wide::new(one_m_x, 0), Wide::new(wy, 0));
        let step_h = Wide::new(Tables::COMPLEX_ZETA_DERIV_RS_STEP_H.into(), 0);
        let z_step = Wide::new(Tables::COMPLEX_ZETA_DERIV_RS_Z_STEP.into(), 0);

        for j_step in -RS_M..=RS_M {
            let j_w = Wide::new((f64::from(j_step), 0.0), 0);
            let r_w = step_h.times::<M>(j_w);
            let z_comp = z_step.times::<M>(j_w);
            let (ln1p_re, ln1p_im, cub_re, cub_im) =
                log1p_cubic_wide::<M>(z_comp.times::<M>(inv_w0));
            let quad_re = t_over_w0_sq
                .times::<M>(r_w.times::<M>(r_w).scale(-1))
                .negated();
            let base_re = y_w
                .times::<M>(cub_im)
                .plus(delta.times::<M>(z_comp).negated())
                .plus(quad_re);
            let base_im = delta
                .times::<M>(z_comp)
                .plus(y_w.times::<M>(cub_re).negated());
            let idx = usize::try_from(j_step.unsigned_abs()).unwrap_or(0);
            let [w_hi_re, w_hi_im] = Tables::ZETA_RS_WEIGHTS
                .get(idx)
                .copied()
                .unwrap_or([0.0; 2]);
            let [w_lo_re, w_lo_im] = Tables::COMPLEX_ZETA_DERIV_RS_LO
                .get(idx)
                .copied()
                .unwrap_or([0.0; 2]);
            let weight = [
                Wide::new((w_hi_re, w_lo_re), 0),
                Wide::new((w_hi_im, w_lo_im), 0),
            ];

            let mut t1 = Wide::complex_product::<M>(
                rs_cexp::<M>(
                    base_re.plus(x_w.times::<M>(ln1p_re).negated()),
                    base_im.plus(x_w.times::<M>(ln1p_im).negated()),
                ),
                Wide::complex_product::<M>(weight, pref1),
            );
            let raw2 = Wide::complex_product::<M>(
                rs_cexp::<M>(
                    base_re.plus(omx_w.times::<M>(ln1p_re).negated()),
                    base_im.plus(omx_w.times::<M>(ln1p_im).negated()),
                ),
                Wide::complex_product::<M>(weight, pref2),
            );
            let mut t2 = [raw2[0], raw2[1].negated()];
            let step1 = [
                ln_w0_w.plus(ln1p_re).times::<M>(s_w).negated(),
                ln1p_im.times::<M>(s_w).negated(),
            ];
            let step2 = [ln1p_re.times::<M>(s_w), ln1p_im.times::<M>(s_w).negated()];

            for k_idx in 0..=n_ord {
                if let (Some(s1r), Some(s1i)) = (out.r1_re.get_mut(k_idx), out.r1_im.get_mut(k_idx))
                {
                    *s1r = s1r.plus(t1[0]);
                    *s1i = s1i.plus(t1[1]);
                }
                if let (Some(s2r), Some(s2i)) = (out.r2_re.get_mut(k_idx), out.r2_im.get_mut(k_idx))
                {
                    *s2r = s2r.plus(t2[0]);
                    *s2i = s2i.plus(t2[1]);
                }
                if k_idx < n_ord {
                    let denom =
                        Wide::new((f64::from(u32::try_from(k_idx + 1).unwrap_or(1)), 0.0), 0);
                    t1 = Wide::complex_product::<M>(
                        t1,
                        [step1[0].over::<M>(denom), step1[1].over::<M>(denom)],
                    );
                    t2 = Wide::complex_product::<M>(
                        t2,
                        [step2[0].over::<M>(denom), step2[1].over::<M>(denom)],
                    );
                }
            }
        }
    }
}

/// Complex exponential $\exp(\text{re} + i\thinspace\text{im})$ in `[Wide; 2]` for `RsContourJet`,
/// forced inline so baseline x86 builds never outline it outside the `#[target_feature]` dispatcher.
#[expect(
    clippy::inline_always,
    reason = "Must stay inside RsContourJet's FMA-enabled dispatcher"
)]
#[inline(always)]
fn rs_cexp<M: Multiplier>(re_w: Wide, im_w: Wide) -> [Wide; 2] {
    let (re_h, re_l) = re_w.pair(0);
    if re_h < -1000.0 {
        return [Wide::new((0.0, 0.0), 0); 2];
    }
    let mag = ZetaDeriv::exp_wide::<M>(re_h, re_l);
    let turns = M::double_product_norm(im_w.pair(0), Tables::INV_PI.into());
    let (cos_w, sin_w) = ComplexZetaDeriv::unit_half_turn_wide::<M>(turns);
    [mag.times::<M>(cos_w), mag.times::<M>(sin_w)]
}

/// Double-word $\ln(1 + q)$ and $\ln(1 + q) - q + q^{2}/2$ for $q = u(1 + i)$ in `Wide`.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn log1p_cubic_wide<M: Multiplier>(u_w: Wide) -> (Wide, Wide, Wide, Wide) {
    let one = Wide::new((1.0, 0.0), 0);
    let zero = Wide::new((0.0, 0.0), 0);
    if u_w.size().round() < 0.2 {
        let q = [u_w, u_w];
        let q2 = [zero, u_w.times::<M>(u_w).scale(1)];
        let q3 = Wide::complex_product::<M>(q2, q);
        let neg_q = [u_w.negated(), u_w.negated()];
        let mut pw = [one, zero];
        let mut acc = [zero; 2];
        for step in 0_u32..28 {
            let den = Wide::new((f64::from(step + 3), 0.0), 0);
            acc[0] = acc[0].plus(pw[0].over::<M>(den));
            acc[1] = acc[1].plus(pw[1].over::<M>(den));
            pw = Wide::complex_product::<M>(pw, neg_q);
        }
        let cub = Wide::complex_product::<M>(q3, acc);
        (
            u_w.plus(cub[0]),
            u_w.plus(u_w.times::<M>(u_w).negated()).plus(cub[1]),
            cub[0],
            cub[1],
        )
    } else {
        let (ln_abs, arg_v) =
            ComplexZetaDeriv::complex_ln_dw_wide::<M>(one.plus(u_w).pair(0), u_w.pair(0));
        let lr = Wide::new(ln_abs, 0);
        let li = Wide::new(arg_v, 0);
        (
            lr,
            li,
            lr.plus(u_w.negated()),
            li.plus(u_w.negated()).plus(u_w.times::<M>(u_w)),
        )
    }
}

/// 104-bit $(\cos(-(y_{h} + y_{l})\ln + \pi\cdot\text{offset}), \sin(\dots))$ in `[Wide; 2]`.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn phase_cos_sin_dw<M: Multiplier>(wy: (f64, f64), ln: (f64, f64), offset: f64) -> [Wide; 2] {
    let (raw_q, raw_q_lo) = M::double_product(ln, Tables::INV_PI.into());
    let quot = raw_q.two_sum(raw_q_lo);
    let (p_hi, p_lo) = M::double_product((-wy.0, -wy.1), quot);
    let (phase_hi, phase_lo) = p_hi.two_sum(p_lo);
    let even = 2.0 * Rounding::round(0.5 * phase_hi);
    let (base, err) = (phase_hi - even).two_sum(offset);
    let red = base.two_sum(err + phase_lo);
    ComplexZetaDeriv::unit_half_turn_wide::<M>(red).into()
}
