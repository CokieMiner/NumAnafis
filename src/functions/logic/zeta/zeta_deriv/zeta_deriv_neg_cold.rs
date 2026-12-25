//! Cold negative half-line evaluator for real $\zeta^{(n)}(x)$ ($x < -1$,
//! $1 \le n \le 600$) via the merged complex-exponential `Wide` functional-equation
//! jet and certified far-negative overflow tests.
//!
//! Covers:
//! - Far-negative first derivative ($x \le -270, n = 1$) via double-word
//!   bracket separation and 256-bit `QuadFarNegFirst` fallback.
//! - Far-negative higher derivatives ($x \le -270, 2 \le n \le 600$) via the
//!   merged `Wide` exponential jet (zero underflow down to $-\Omega_{64}$,
//!   $\zeta(1 - x - \varepsilon) = 1$ to $> 135$ bits), returning `NaN`
//!   when the overflow-sign test does not clear (the `Quad` fallback always
//!   rejects there: $w \ge 271$ is outside the certified domain $D$).
//! - Moderate negative half-line ($-270 < x < -1, 1 \le n \le 600$): merged
//!   `Wide` jet when $n \le 60$ or $n \le 2(1 - x)$ with running-envelope guard,
//!   falling back to `QuadRiemann` on cancellation or $n > 2(1 - x)$
//!   subject to the $D$-domain and per-tier separation gates (pre-scale).
//!
//! The proof is in `zeta_deriv_neg_cold.md`.

use core::marker::PhantomData;

use super::{
    Angle, Binary, ComplexZetaCold, ComplexZetaDeriv, Gamma, Kernel, Multiplier, QUAD_MAX_ORDER,
    Quad, QuadFarNegFirst, QuadRiemann, Root, Rounding, Tables, Wide, ZetaDeriv,
};

/// $2^{53}$: every binary64 float $\le -2^{53}$ is an exact even integer.
const EVEN_INTEGERS: f64 = f64::from_bits(0x4340_0000_0000_0000);

/// Round $s\zeta^{(n)}(x)$ on the negative real half-line $x < -1$ outside
/// $R_{\text{pole}}(n)$, for $0 < s \le 1$; $s = 1$ when $n = 1$.
#[derive(Clone, Copy, Debug)]
pub struct NegCold;

impl Kernel for NegCold {
    type First = f64;
    type Second = u64;
    type Third = f64;
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, order: u64, scale: f64) -> f64 {
        if order > QUAD_MAX_ORDER {
            return f64::NAN;
        }
        if x <= -270.0 {
            if order == 1 {
                return far_neg_first_fast::<M>(x);
            }
            let val = if order <= 64 {
                neg_jet_alloc::<65>(x, scale, order, true)
            } else {
                neg_jet_alloc::<601>(x, scale, order, true)
            };
            if let Some(out) = val {
                return out;
            }
            return quad_gated(x, order, scale);
        }
        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        if (x <= -64.0 || order > 35) && (order <= 60 || nf <= 2.0 * (1.0 - x)) {
            let val = if order <= 64 {
                neg_jet_alloc::<65>(x, scale, order, false)
            } else {
                neg_jet_alloc::<601>(x, scale, order, false)
            };
            if let Some(out) = val {
                return out;
            }
        }
        quad_gated(x, order, scale)
    }
}

/// Far-negative first derivative $\zeta'(x)$ for $x \le -270$.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn far_neg_first_fast<M: Multiplier>(x: f64) -> f64 {
    if x <= -EVEN_INTEGERS {
        let half_abs = -0.5 * x;
        let odd_m = half_abs < EVEN_INTEGERS && Rounding::fract(0.5 * half_abs) != 0.0;
        return if odd_m {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let half = 0.5 * x;
    let whole = Rounding::round(half);
    let frac = half - whole;
    let [(sh, sl), (ch, cl)] = Angle::half_turns::<M>(frac).sine_cosine::<M>();
    let (sin_hi, sin_lo, cos_hi, cos_lo) = if Rounding::fract(0.5 * whole) == 0.0 {
        (sh, sl, ch, cl)
    } else {
        (-sh, -sl, -ch, -cl)
    };
    let arg_w = 1.0_f64.two_sum(-x);
    let (ln_w_hi, ln_w_lo) = ComplexZetaCold::ln_dw::<M>(arg_w);
    let inv_w = 1.0 / arg_w.0;
    let inv_w2 = inv_w * inv_w;
    let b_tail = M::mul_add(
        inv_w2,
        M::mul_add(
            inv_w2,
            Tables::ZETA_DERIV_BERNOULLI_DIGAMMA[2][0],
            Tables::ZETA_DERIV_BERNOULLI_DIGAMMA[1][0],
        ),
        Tables::ZETA_DERIV_BERNOULLI_DIGAMMA[0][0],
    ) * inv_w2;
    let [l2p_hi, l2p_lo] = Tables::LOG_TWO_PI;
    let (a1, e1) = ln_w_hi.two_sum(-l2p_hi);
    let tail_corr = M::mul_add(-0.5, inv_w, e1 + (ln_w_lo - l2p_lo)) - b_tail;
    let a_dw = a1.two_sum(tail_corr);
    let t_cos = M::double_product_norm(Tables::HALF_PI.into(), (cos_hi, cos_lo));
    let t_sin = M::double_product_norm(a_dw, (sin_hi, sin_lo));
    let bracket = (t_cos.0 - t_sin.0) + (t_cos.1 - t_sin.1);
    let scale = a_dw.0.abs() + 2.0;
    if bracket.abs() > scale * f64::from_bits(0x3dc0_0000_0000_0000) {
        return if bracket < 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    QuadFarNegFirst::evaluate_cold(x, (), ())
}

/// Borrowed stack workspace shared between `CAP = 65` and `CAP = 601` frames
/// so `NegJetRun` compiles once instead of twice.
struct NegJetBufs<'buf> {
    l_arr: &'buf mut [Wide],
    f_re: &'buf mut [Wide],
    f_im: &'buf mut [Wide],
    g_env: &'buf mut [Wide],
}

/// Allocate `[Wide; CAP]` stack workspace (`CAP = 65` or `601`) and delegate to
/// the single non-generic `NegJetRun` kernel.
#[cold]
#[inline(never)]
fn neg_jet_alloc<const CAP: usize>(x: f64, scale: f64, order: u64, far_only: bool) -> Option<f64> {
    let zero = Wide::new((0.0, 0.0), 0);
    let mut l_arr = [zero; CAP];
    let mut f_re = [zero; CAP];
    let mut f_im = [zero; CAP];
    let mut g_env = [zero; CAP];
    NegJetRun::evaluate_cold(
        (x, scale),
        (order, far_only),
        NegJetBufs {
            l_arr: &mut l_arr,
            f_re: &mut f_re,
            f_im: &mut f_im,
            g_env: &mut g_env,
        },
    )
}

/// Merged complex-exponential `Wide` functional-equation jet for $x < -1$,
/// $1 \le n \le 600$, instantiated once over borrowed slices.
#[derive(Clone, Copy, Debug)]
struct NegJetRun<'buf>(PhantomData<&'buf mut ()>);

impl<'buf> Kernel for NegJetRun<'buf> {
    type First = (f64, f64);
    type Second = (u64, bool);
    type Third = NegJetBufs<'buf>;
    type Output = Option<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (x, scale): (f64, f64),
        (order, far_only): (u64, bool),
        bufs: NegJetBufs<'buf>,
    ) -> Option<f64> {
        let zero = Wide::new((0.0, 0.0), 0);
        let n_ord = usize::try_from(order).unwrap_or(0);
        let arg_w = 1.0_f64.two_sum(-x);
        fill_stirling_log_jet_wide::<M>(arg_w, n_ord, bufs.l_arr);

        let l1_abs = bufs.l_arr.get(1).copied().unwrap_or(zero).size().round();
        let shift = (l1_abs + Tables::HALF_PI[0]).exponent() + 1;
        let step_s = 1.0_f64.scale(-shift);

        exp_merged_jet_wide::<M>(bufs.l_arr, shift, n_ord, bufs.f_re, bufs.f_im, bufs.g_env);

        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        let (h_re, h_im, total_env) = if far_only || arg_w.0 >= M::mul_add(0.35, nf, 120.0) {
            (
                bufs.f_re.get(n_ord).copied().unwrap_or(zero),
                bufs.f_im.get(n_ord).copied().unwrap_or(zero),
                bufs.g_env.get(n_ord).copied().unwrap_or(zero),
            )
        } else {
            for slot in bufs.l_arr.iter_mut().take(n_ord + 1) {
                *slot = zero;
            }
            convolve_zeta_jet_wide::<M>(
                arg_w, step_s, n_ord, bufs.l_arr, bufs.f_re, bufs.f_im, bufs.g_env,
            )
        };

        let (sin_w, cos_w) = half_pi_sin_cos_wide::<M>(x);
        let combined = sin_w.times::<M>(h_re).plus(cos_w.times::<M>(h_im));
        if combined.high() == 0.0 {
            return None;
        }
        let guard_bits: i64 = if far_only {
            24
        } else if order <= 60 {
            28
        } else {
            18
        };
        if combined.exponent() < total_env.exponent() - guard_bits {
            return None;
        }
        if far_only && (scale >= 1.0 || x <= -512.0) {
            return Some(if combined.high() < 0.0 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            });
        }

        let (gam_hi, gam_lo) = Gamma::lgamma::<M, true>(arg_w.0, arg_w.1);
        let (xlog_hi, xlog_lo) = M::scale_double(x, Tables::LOG_TWO_PI.into());
        let [lpi_hi, lpi_lo] = Tables::LOG_PI;
        let (r1, e1) = gam_hi.two_sum(xlog_hi);
        let (r2, e2) = r1.two_sum(-lpi_hi);
        let (ln_f_hi, ln_f_lo) = r2.two_sum((e1 + e2) + ((gam_lo + xlog_lo) - lpi_lo));
        let f_x = ZetaDeriv::exp_wide::<M>(ln_f_hi, ln_f_lo);
        let ord_i64 = i64::try_from(order).unwrap_or(0);
        Some(
            ZetaDeriv::factorial_wide::<M>(order)
                .times::<M>(f_x)
                .times::<M>(combined)
                .scale(shift * ord_i64)
                .times::<M>(Wide::new((scale, 0.0), 0))
                .round(),
        )
    }
}

/// Evaluate $s\zeta^{(n)}(x)$ through the `Quad` integral, accepting only
/// inside $D$ and when the unscaled value exponent clears the per-tier
/// separation gate `env_exp - ZetaDeriv::quad_separation_bits(order)`;
/// otherwise `NaN`.
fn quad_gated(x: f64, order: u64, scale: f64) -> f64 {
    let w = 1.0 - x;
    let in_domain = match order {
        1..=35 => w <= 12.0,
        36..=100 => w <= 110.0,
        101..=160 => w <= 64.0,
        161..=200 => w <= 16.0,
        201..=300 => w <= 260.0,
        301..=400 => w <= 146.0,
        401..=500 => w <= 18.0,
        _ => w <= 6.0,
    };
    if !in_domain {
        return f64::NAN;
    }
    let (val, env_exp) = QuadRiemann::evaluate_cold(x, order, ());
    if val.is_zero() || val.exponent() < env_exp - ZetaDeriv::quad_separation_bits(order) {
        return f64::NAN;
    }
    val.mul(Quad::from_f64(scale)).round()
}

/// `Wide` $(\sin(\pi x/2), \cos(\pi x/2))$ for all $x < -1$ (including $x \le -2^{53}$).
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn half_pi_sin_cos_wide<M: Multiplier>(x: f64) -> (Wide, Wide) {
    let half = 0.5 * x;
    if x <= -EVEN_INTEGERS {
        let half_abs = -half;
        let odd_m = half_abs < EVEN_INTEGERS && Rounding::fract(0.5 * half_abs) != 0.0;
        return (
            Wide::new((0.0, 0.0), 0),
            Wide::new((if odd_m { -1.0 } else { 1.0 }, 0.0), 0),
        );
    }
    let (cos_w, sin_w) = ComplexZetaDeriv::unit_half_turn_wide::<M>((half, 0.0));
    (sin_w, cos_w)
}

/// Exponentiate the merged complex log-jet (scaling `l_arr` in place) and its
/// running error envelope `g_env` in `Wide` arithmetic for $1 \le n \le 600$.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn exp_merged_jet_wide<M: Multiplier>(
    l_arr: &mut [Wide],
    shift: i64,
    n_ord: usize,
    f_re: &mut [Wide],
    f_im: &mut [Wide],
    g_env: &mut [Wide],
) {
    let zero = Wide::new((0.0, 0.0), 0);
    for idx in 1..=n_ord {
        if let Some(slot) = l_arr.get_mut(idx) {
            let kf = f64::from(u32::try_from(idx).unwrap_or(0));
            let idx_i64 = i64::try_from(idx).unwrap_or(0);
            *slot = slot
                .times::<M>(Wide::new((kf, 0.0), 0))
                .scale(-shift * idx_i64);
        }
    }
    let l1_re = l_arr.get(1).copied().unwrap_or(zero);
    let l1_im = Wide::new(Tables::HALF_PI.into(), -shift);
    let l1_re_f = l1_re.round();
    let l1_im_f = l1_im.round();
    let l1_norm_f = Root::sqrt(M::mul_add(l1_re_f, l1_re_f, l1_im_f * l1_im_f)) * 1.000_01;
    let l1_env = Wide::new((l1_norm_f, 0.0), 0);

    if let Some(slot) = f_re.first_mut() {
        *slot = Wide::new((1.0, 0.0), 0);
    }
    if let Some(slot) = g_env.first_mut() {
        *slot = Wide::new((1.0, 0.0), 0);
    }
    for k_idx in 1..=n_ord {
        let prev_re = f_re.get(k_idx - 1).copied().unwrap_or(zero);
        let prev_im = f_im.get(k_idx - 1).copied().unwrap_or(zero);
        let prev_g = g_env.get(k_idx - 1).copied().unwrap_or(zero);
        let mut acc_re = l1_re
            .times::<M>(prev_re)
            .plus(l1_im.times::<M>(prev_im).negated());
        let mut acc_im = l1_re.times::<M>(prev_im).plus(l1_im.times::<M>(prev_re));
        let mut acc_g = l1_env.times::<M>(prev_g);
        for j_idx in 2..=k_idx {
            let lj = l_arr.get(j_idx).copied().unwrap_or(zero);
            if lj.high() == 0.0 {
                continue;
            }
            let re_val = f_re.get(k_idx - j_idx).copied().unwrap_or(zero);
            let im_val = f_im.get(k_idx - j_idx).copied().unwrap_or(zero);
            let g_val = g_env.get(k_idx - j_idx).copied().unwrap_or(zero);
            acc_re = acc_re.plus(lj.times::<M>(re_val));
            acc_im = acc_im.plus(lj.times::<M>(im_val));
            acc_g = acc_g.plus(lj.size().times::<M>(g_val));
        }
        let denom = Wide::new((f64::from(u32::try_from(k_idx).unwrap_or(1)), 0.0), 0);
        if let Some(slot) = f_re.get_mut(k_idx) {
            *slot = acc_re.over::<M>(denom);
        }
        if let Some(slot) = f_im.get_mut(k_idx) {
            *slot = acc_im.over::<M>(denom);
        }
        if let Some(slot) = g_env.get_mut(k_idx) {
            *slot = acc_g.over::<M>(denom);
        }
    }
}

/// Convolve $f$ and its running error envelope `g_env` with the scaled
/// $\zeta(w - st)$ jet, reusing `z_arr` storage from the caller.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn convolve_zeta_jet_wide<M: Multiplier>(
    arg_w: (f64, f64),
    step_s: f64,
    n_ord: usize,
    z_arr: &mut [Wide],
    f_re: &[Wide],
    f_im: &[Wide],
    g_env: &[Wide],
) -> (Wide, Wide, Wide) {
    let zero = Wide::new((0.0, 0.0), 0);
    fill_zeta_jet_wide::<M>(arg_w, step_s, n_ord, z_arr);
    let mut acc_re = zero;
    let mut acc_im = zero;
    let mut total_env = zero;
    for j_idx in 0..=n_ord {
        let re_val = f_re.get(j_idx).copied().unwrap_or(zero);
        let im_val = f_im.get(j_idx).copied().unwrap_or(zero);
        let g_val = g_env.get(j_idx).copied().unwrap_or(zero);
        let zval = z_arr.get(n_ord - j_idx).copied().unwrap_or(zero);
        acc_re = acc_re.plus(re_val.times::<M>(zval));
        acc_im = acc_im.plus(im_val.times::<M>(zval));
        total_env = total_env.plus(g_val.times::<M>(zval.size()));
    }
    (acc_re, acc_im, total_env)
}

/// Fill $l_{1} = \ln(2\pi) - \psi(w)$ and $l_{k} = \zeta(k, w)/k$ ($2 \le k \le n \le 600$)
/// in `Wide` arithmetic (never underflows even at $w = 10^{308}$).
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn fill_stirling_log_jet_wide<M: Multiplier>(arg_w: (f64, f64), n_ord: usize, out: &mut [Wide]) {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "shifts is in 0..=15 for arg_w.0 > 1"
    )]
    let shifts = if arg_w.0 < 16.0 {
        Rounding::ceil(16.0 - arg_w.0).max(0.0) as usize
    } else {
        0
    };
    let (u_hi, u_err) = arg_w
        .0
        .two_sum(f64::from(u32::try_from(shifts).unwrap_or(0)));
    let shifted = u_hi.two_sum(u_err + arg_w.1);
    let inv_u = Wide::new((1.0, 0.0), 0).over::<M>(Wide::new(shifted, 0));
    let inv_u2 = inv_u.times::<M>(inv_u);

    let ln_u = Wide::new(ComplexZetaCold::ln_dw::<M>(shifted), 0);
    let mut psi = ln_u.plus(inv_u.scale(-1).negated());
    let mut u_even = inv_u2;
    for &b_row in &Tables::ZETA_DERIV_BERNOULLI_DIGAMMA {
        let term = Wide::new(b_row.into(), 0).times::<M>(u_even);
        psi = psi.plus(term.negated());
        u_even = u_even.times::<M>(inv_u2);
        if term.high() == 0.0 || term.exponent() < psi.exponent() - 105 {
            break;
        }
    }
    if let Some(slot) = out.get_mut(1) {
        *slot = Wide::new(Tables::LOG_TWO_PI.into(), 0).plus(psi.negated());
    }
    fill_stirling_hurwitz_wide::<M>(arg_w, shifts, n_ord, out);
}

/// Hurwitz stage $l_{k} = \zeta(k, w)/k$ ($2 \le k \le n$) and shift-back
/// for `fill_stirling_log_jet_wide`.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn fill_stirling_hurwitz_wide<M: Multiplier>(
    arg_w: (f64, f64),
    shifts: usize,
    n_ord: usize,
    out: &mut [Wide],
) {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "m_hurwitz <= 648 for arg_w > 2 and n_ord <= 600"
    )]
    let m_hurwitz = if n_ord >= 2 {
        let nf = f64::from(u32::try_from(n_ord).unwrap_or(2));
        Rounding::ceil(nf + 48.0 - arg_w.0).max(0.0) as usize
    } else {
        0
    };
    if n_ord >= 2 {
        let (sh_hi, sh_err) = arg_w
            .0
            .two_sum(f64::from(u32::try_from(m_hurwitz).unwrap_or(0)));
        let reciprocal_shifted =
            Wide::new((1.0, 0.0), 0).over::<M>(Wide::new(sh_hi.two_sum(sh_err + arg_w.1), 0));
        let reciprocal_shifted2 = reciprocal_shifted.times::<M>(reciprocal_shifted);
        let mut u_pow = reciprocal_shifted;
        for k_idx in 2..=n_ord {
            let kf = f64::from(u32::try_from(k_idx).unwrap_or(2));
            let t0 = u_pow.over::<M>(Wide::new((kf * (kf - 1.0), 0.0), 0));
            let uk = u_pow.times::<M>(reciprocal_shifted);
            let t1 = uk.scale(-1).over::<M>(Wide::new((kf, 0.0), 0));
            let mut val = t0.plus(t1);
            let mut rf = Wide::new((1.0, 0.0), 0);
            let mut up = u_pow.times::<M>(reciprocal_shifted2);
            for (m_idx, &b_row) in Tables::ZETA_DERIV_BERNOULLI.iter().take(24).enumerate() {
                let term = Wide::new(b_row.into(), 0).times::<M>(rf).times::<M>(up);
                val = val.plus(term);
                if term.high() == 0.0 || term.exponent() < val.exponent() - 105 {
                    break;
                }
                let f1 = f64::from(u32::try_from(k_idx + 2 * m_idx + 1).unwrap_or(0));
                rf = rf.times::<M>(Wide::new((f1 * (f1 + 1.0), 0.0), 0));
                up = up.times::<M>(reciprocal_shifted2);
            }
            if let Some(slot) = out.get_mut(k_idx) {
                *slot = val;
            }
            u_pow = uk;
        }
    }

    let m_top = shifts.max(m_hurwitz);
    for j_idx in 0..m_top {
        let (wj_h, wj_e) = arg_w
            .0
            .two_sum(f64::from(u32::try_from(j_idx).unwrap_or(0)));
        let inv_wj = Wide::new((1.0, 0.0), 0).over::<M>(Wide::new(wj_h.two_sum(wj_e + arg_w.1), 0));
        let mut pw = inv_wj;
        if j_idx < shifts
            && let Some(slot) = out.get_mut(1)
        {
            *slot = slot.plus(pw);
        }
        if j_idx < m_hurwitz {
            for k_idx in 2..=n_ord {
                pw = pw.times::<M>(inv_wj);
                let add = pw.over::<M>(Wide::new(
                    (f64::from(u32::try_from(k_idx).unwrap_or(1)), 0.0),
                    0,
                ));
                if let Some(slot) = out.get_mut(k_idx) {
                    if j_idx > 0 && slot.high() != 0.0 && add.exponent() < slot.exponent() - 105 {
                        break;
                    }
                    *slot = slot.plus(add);
                }
            }
        }
    }
}

/// Fill scaled $z_{k} = s^{k}[\varepsilon^{k}]\zeta(w - \varepsilon)$ in `Wide` for $w \in (2, 120 + 0.35n)$.
#[inline(always)]
fn fill_zeta_jet_wide<M: Multiplier>(
    arg_w: (f64, f64),
    step_s: f64,
    n_ord: usize,
    out: &mut [Wide],
) {
    const N_CUT: usize = 32;
    let zero = Wide::new((0.0, 0.0), 0);
    if let Some(slot) = out.first_mut() {
        *slot = Wide::new((1.0, 0.0), 0);
    }
    let s_w = Wide::new((step_s, 0.0), 0);
    if arg_w.0 >= 48.0 {
        let limit: usize = if arg_w.0 >= 110.0 {
            4
        } else if arg_w.0 >= 80.0 {
            8
        } else {
            16
        };
        add_dirichlet_jet_wide::<M>(arg_w, s_w, n_ord, limit + 1, out);
        return;
    }

    // NegCold guarantees order <= 60 or order <= 2*(1 - x) < 96 whenever arg_w < 48.
    debug_assert!(
        n_ord < 97,
        "Caller guarantees n_ord <= 95 for arg_w < 48 Euler-Maclaurin"
    );
    add_dirichlet_jet_wide::<M>(arg_w, s_w, n_ord, N_CUT, out);
    let log_n: (f64, f64) = Tables::ZETA_DERIV_LOGS[N_CUT].into();
    let (wm1_h, wm1_e) = arg_w.0.two_sum(-1.0);
    let wm1 = wm1_h.two_sum(wm1_e + arg_w.1);
    let inv_wm1 = Wide::new(M::double_reciprocal(wm1), 0);
    let (ep_h, ep_l) = M::double_product_norm((-wm1.0, -wm1.1), log_n);
    let n_pow = ZetaDeriv::exp_wide::<M>(ep_h, ep_l);
    let step_n = Wide::new(log_n, 0).times::<M>(s_w);

    let mut eln = [zero; 97];
    eln[0] = Wide::new((1.0, 0.0), 0);
    for k_idx in 1..=n_ord {
        let kf = f64::from(u32::try_from(k_idx).unwrap_or(1));
        let prev = eln.get(k_idx - 1).copied().unwrap_or(zero);
        if let Some(slot) = eln.get_mut(k_idx) {
            *slot = prev.times::<M>(step_n).over::<M>(Wide::new((kf, 0.0), 0));
        }
    }
    let mut ik = n_pow.times::<M>(inv_wm1);
    if let Some(slot) = out.first_mut() {
        *slot = slot.plus(ik);
    }
    for k_idx in 1..=n_ord {
        let ek = eln.get(k_idx).copied().unwrap_or(zero);
        ik = ik
            .times::<M>(s_w)
            .plus(n_pow.times::<M>(ek))
            .times::<M>(inv_wm1);
        if let Some(slot) = out.get_mut(k_idx) {
            *slot = slot.plus(ik);
        }
    }

    let bnd_base = n_pow.scale(-6);
    for (k_idx, slot) in out.iter_mut().take(n_ord + 1).enumerate() {
        let ek = eln.get(k_idx).copied().unwrap_or(zero);
        *slot = slot.plus(bnd_base.times::<M>(ek));
    }

    add_bernoulli_jet_wide::<M>(arg_w, s_w, n_ord, n_pow, &eln, out);
}

/// Accumulate `Wide` Dirichlet jet terms $m = 2, \dots, \text{end} - 1$.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn add_dirichlet_jet_wide<M: Multiplier>(
    arg_w: (f64, f64),
    s_w: Wide,
    n_ord: usize,
    end: usize,
    out: &mut [Wide],
) {
    for idx in 2..end {
        let log_m: (f64, f64) = Tables::ZETA_DERIV_LOGS
            .get(idx)
            .copied()
            .unwrap_or([0.0, 0.0])
            .into();
        let (e1, e2) = M::double_product_norm((-arg_w.0, -arg_w.1), log_m);
        let mut term = ZetaDeriv::exp_wide::<M>(e1, e2);
        let step = Wide::new(log_m, 0).times::<M>(s_w);
        for (k_idx, slot) in out.iter_mut().take(n_ord + 1).enumerate() {
            *slot = slot.plus(term);
            let kp1 = f64::from(u32::try_from(k_idx + 1).unwrap_or(1));
            term = term.times::<M>(step).over::<M>(Wide::new((kp1, 0.0), 0));
        }
    }
}

/// Add `Wide` Euler–Maclaurin Bernoulli jet terms ($N = 32, M = 20$) into `out`.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn add_bernoulli_jet_wide<M: Multiplier>(
    arg_w: (f64, f64),
    s_w: Wide,
    n_ord: usize,
    n_pow: Wide,
    eln: &[Wide],
    out: &mut [Wide],
) {
    let zero = Wide::new((0.0, 0.0), 0);
    let inv_n2 = Wide::new((1.0, 0.0), -10);
    let mut poly = [zero; 41];
    poly[0] = Wide::new(arg_w, 0);
    poly[1] = s_w.negated();
    let mut deg: usize = 1;
    let mut n_fac = n_pow.times::<M>(inv_n2);
    for (m_idx, &b_row) in Tables::ZETA_DERIV_BERNOULLI.iter().take(20).enumerate() {
        if m_idx > 0 {
            for add in [2 * m_idx - 1, 2 * m_idx] {
                let (ch, ce) = arg_w.0.two_sum(f64::from(u32::try_from(add).unwrap_or(0)));
                let shift = Wide::new(ch.two_sum(ce + arg_w.1), 0);
                for idx in (1..=(deg + 1)).rev() {
                    let prev = poly.get(idx - 1).copied().unwrap_or(zero);
                    let cur = poly.get(idx).copied().unwrap_or(zero);
                    if let Some(slot) = poly.get_mut(idx) {
                        *slot = cur.times::<M>(shift).plus(prev.times::<M>(s_w).negated());
                    }
                }
                poly[0] = poly[0].times::<M>(shift);
                deg += 1;
            }
            n_fac = n_fac.times::<M>(inv_n2);
        }
        let bcoeff = Wide::new(b_row.into(), 0).times::<M>(n_fac);
        for (k_idx, slot) in out.iter_mut().take(n_ord + 1).enumerate() {
            let max_r = k_idx.min(deg);
            let mut conv = zero;
            for r_idx in 0..=max_r {
                let pr = poly.get(r_idx).copied().unwrap_or(zero);
                let ek = eln.get(k_idx - r_idx).copied().unwrap_or(zero);
                conv = conv.plus(pr.times::<M>(ek));
            }
            *slot = slot.plus(bcoeff.times::<M>(conv));
        }
    }
}
