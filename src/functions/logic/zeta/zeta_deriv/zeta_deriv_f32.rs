//! Binary32 real Riemann zeta derivatives $\zeta^{(n)}(x)$ ($1 \le n \le 2^{63} - 1$).
//!
//! Ordered top-down by execution:
//! 1. `Binary32ZetaDeriv`: validation, binary32 factorial overflow gate, and
//!    dispatch across Stieltjes ($[-1, 3]$), positive tail ($(3, 64)$),
//!    negative half-line jet ($(-64, -1)$), and binary64 fallback.
//! 2. `stieltjes_fast32`, `positive_fast32`, and `neg_fast32`: single-word
//!    binary64 evaluators narrowed once to binary32.
//!
//! The proof is in `zeta_deriv_f32.md`, certified by `zeta_deriv.py`.

use super::{
    Angle, Binary, Binary64ZetaDeriv, Gamma, Kernel, Multiplier, NATURAL_LOGARITHM, Power,
    Reduction, Root, Rounding, Tables, ZetaDeriv,
};

/// Maximum order handled on the single-word binary64 fast path.
const FAST_ORDER: u64 = 35;

/// Binary32 $\zeta^{(n)}(x)$ for $n \ge 1$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
pub struct Binary32ZetaDeriv;

impl Kernel for Binary32ZetaDeriv {
    type First = f32;
    type Second = u64;
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, order: u64, (): ()) -> f32 {
        let wide = f64::from(x);
        if wide.is_nan() || wide == f64::NEG_INFINITY {
            return f32::NAN;
        }
        let odd = order & 1 != 0;
        if wide == f64::INFINITY {
            return if odd { -0.0 } else { 0.0 };
        }
        if wide.to_bits() == 1.0_f64.to_bits() {
            return if odd { f32::NEG_INFINITY } else { f32::NAN };
        }
        // Binary32 factorial overflow gate on [0, 2] \ {1} for n >= 35.
        if order >= 35 && (0.0..=2.0).contains(&wide) {
            return if wide < 1.0 || odd {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
        }
        if order <= FAST_ORDER && wide > -64.0 && wide < 64.0 {
            if (-1.0..=3.0).contains(&wide)
                && let Some(val) = stieltjes_fast32::<M>(wide, order)
            {
                return val as f32;
            }
            if wide > 3.0 {
                return positive_fast32::<M>(wide, order) as f32;
            }
            if wide < -1.0
                && let Some(val) = NegFast32::evaluate_outlined(wide, order, ())
            {
                return val as f32;
            }
        }
        Binary64ZetaDeriv::evaluate(wide, order, ()) as f32
    }
}

/// Single-word binary64 Pole + Stieltjes for `f32` on $[-1, 3] \setminus \lbrace 1 \rbrace$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn stieltjes_fast32<M: Multiplier>(x: f64, order: u64) -> Option<f64> {
    let delta = x - 1.0;
    if delta.abs() < 0.000_976_562_5 {
        return None;
    }
    let n_ord = usize::try_from(order).unwrap_or(0);
    let pole_base = ZetaDeriv::sw_pow(1.0 / delta, order + 1);
    if !pole_base.is_finite() || pole_base.abs() > 1.0e100 {
        return None;
    }
    let pole_signed = if order & 1 != 0 {
        -pole_base
    } else {
        pole_base
    };
    let fac = Tables::ZETA_DERIV_FACTORIALS
        .get(n_ord)
        .copied()
        .unwrap_or([0.0, 0.0])[0];
    if order >= 27 {
        return Some(fac * pole_signed);
    }
    let mut sum = Tables::ZETA_DERIV_STIELTJES
        .get(n_ord)
        .copied()
        .unwrap_or([0.0, 0.0])[0];
    let mut delta_pow = 1.0_f64;
    let mut binom = 1.0_f64;
    let thresh = pole_base.abs() * 1.0e-13;
    let limit = 36_usize.saturating_sub(n_ord);
    for j_idx in 1..limit {
        delta_pow *= delta;
        binom = (binom * f64::from(u32::try_from(n_ord + j_idx).unwrap_or(0)))
            / f64::from(u32::try_from(j_idx).unwrap_or(1));
        let coeff = Tables::ZETA_DERIV_STIELTJES
            .get(n_ord + j_idx)
            .copied()
            .unwrap_or([0.0, 0.0])[0];
        let term = binom * coeff * delta_pow;
        sum = M::mul_add(binom * coeff, delta_pow, sum);
        if j_idx >= 4 && term.abs() < thresh {
            break;
        }
    }
    Some(fac * (pole_signed + sum))
}

/// Single-word binary64 positive-tail evaluator for `f32` on $(3, 64)$, $1 \le n \le 35$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn positive_fast32<M: Multiplier>(x: f64, order: u64) -> f64 {
    let nf = f64::from(u32::try_from(order).unwrap_or(0));
    let mag = if x >= M::mul_add(0.7, nf, 16.0) {
        let limit: usize = if x >= M::mul_add(0.7, nf, 32.0) {
            5
        } else {
            10
        };
        let mut sum = 0.0_f64;
        for idx in 2..=limit {
            let lk = Tables::ZETA_DERIV_LOGS
                .get(idx)
                .copied()
                .unwrap_or([0.0, 0.0])[0];
            sum = M::mul_add(
                ZetaDeriv::sw_pow(lk, order),
                Power::exponential_sum::<M>(-x * lk, 0.0),
                sum,
            );
        }
        sum
    } else {
        let n_ord = usize::try_from(order).unwrap_or(0);
        let mut sum = 0.0_f64;
        for idx in 2..12 {
            let lk = Tables::ZETA_DERIV_LOGS
                .get(idx)
                .copied()
                .unwrap_or([0.0, 0.0])[0];
            sum = M::mul_add(
                ZetaDeriv::sw_pow(lk, order),
                Power::exponential_sum::<M>(-x * lk, 0.0),
                sum,
            );
        }
        let ln_n = Tables::ZETA_DERIV_LOGS[12][0];
        let delta = x - 1.0;
        let width = delta * ln_n;
        let mut term = 1.0_f64;
        let mut isum = 1.0_f64;
        for step in 1..=n_ord {
            term = (term * width) / f64::from(u32::try_from(step).unwrap_or(1));
            isum += term;
        }
        let n_1mx = Power::exponential_sum::<M>(-width, 0.0);
        let fac = Tables::ZETA_DERIV_FACTORIALS
            .get(n_ord)
            .copied()
            .unwrap_or([0.0, 0.0])[0];
        sum = M::mul_add(
            fac * ZetaDeriv::sw_pow(1.0 / delta, order + 1),
            n_1mx * isum,
            sum,
        );
        let base_n = ZetaDeriv::sw_pow(ln_n, order) * n_1mx;
        sum = M::mul_add(base_n, 1.0 / 24.0, sum);
        sum + ZetaDeriv::em_bernoulli_f64::<M>(x, n_ord, base_n, 1.0 / 144.0, ln_n, 10)
    };
    if order & 1 != 0 { -mag } else { mag }
}

/// Single-word binary64 negative half-line jet for `f32` ($x \in (-64, -1)$,
/// $1 \le n \le 35$). Outlined to keep `Binary32ZetaDeriv` stack frames small;
/// returns `None` if projection cancels past $10$ bits.
#[derive(Clone, Copy, Debug)]
struct NegFast32;

impl Kernel for NegFast32 {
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
        let w = 1.0 - x;
        let mut inv_k = [0.0_f64; 36];
        for idx in 1..=n_ord {
            if let Some(slot) = inv_k.get_mut(idx) {
                *slot = 1.0 / f64::from(u32::try_from(idx).unwrap_or(1));
            }
        }

        let mut l_arr = [0.0_f64; 36];
        fill_stirling_f32::<M>(w, n_ord, &inv_k, &mut l_arr);

        let shift = (l_arr[1].abs() + Tables::HALF_PI[0]).exponent() + 1;
        let step_s = 1.0_f64.scale(-shift);
        let (mut f_re, mut f_im, mut g_env) = ([0.0_f64; 36], [0.0_f64; 36], [0.0_f64; 36]);
        exp_merged_f32::<M>(
            &l_arr, step_s, n_ord, &inv_k, &mut f_re, &mut f_im, &mut g_env,
        );

        let mut z_arr = [0.0_f64; 36];
        fill_zeta_f32::<M>(w, step_s, n_ord, &inv_k, &mut z_arr);

        let (mut h_re, mut h_im, mut total_env) = (0.0_f64, 0.0_f64, 0.0_f64);
        for j_idx in 0..=n_ord {
            let fr = f_re.get(j_idx).copied().unwrap_or(0.0);
            let fi = f_im.get(j_idx).copied().unwrap_or(0.0);
            let gv = g_env.get(j_idx).copied().unwrap_or(0.0);
            let zv = z_arr.get(n_ord - j_idx).copied().unwrap_or(0.0);
            h_re = M::mul_add(fr, zv, h_re);
            h_im = M::mul_add(fi, zv, h_im);
            total_env = M::mul_add(gv, zv.abs(), total_env);
        }
        let half = 0.5 * x;
        let whole = Rounding::round(half);
        let [(sh_hi, sh_lo), (ch_hi, ch_lo)] =
            Angle::half_turns::<M>(half - whole).sine_cosine::<M>();
        let (sh, ch) = (sh_hi + sh_lo, ch_hi + ch_lo);
        let (sin_v, cos_v) = if Rounding::fract(0.5 * whole) == 0.0 {
            (sh, ch)
        } else {
            (-sh, -ch)
        };
        let combined = M::mul_add(sin_v, h_re, cos_v * h_im);
        if combined.abs() < total_env * f64::from_bits(0x3f50_0000_0000_0000) {
            return None;
        }
        let (gam_hi, gam_lo) = Gamma::lgamma::<M, true>(w, 0.0);
        let ln_f = (gam_hi + gam_lo) + M::mul_add(x, Tables::LOG_TWO_PI[0], -Tables::LOG_PI[0]);
        let f_x = Power::exponential_wide::<M>(ln_f, 0.0);
        let fac = Tables::ZETA_DERIV_FACTORIALS
            .get(n_ord)
            .copied()
            .unwrap_or([0.0; 2])[0];
        let inv_s_pow = 1.0_f64.scale(shift * i64::try_from(order).unwrap_or(0));
        let out = ((fac * inv_s_pow) * f_x) * combined;
        out.is_finite().then_some(out)
    }
}

/// Single-word Stirling log-derivative jet $l_{1\dots n}$ ($w > 2$, $n \le 35$).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn fill_stirling_f32<M: Multiplier>(
    w: f64,
    n_ord: usize,
    inv_k: &[f64; 36],
    l_arr: &mut [f64; 36],
) {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "shifts is in 0..=14 for w > 2"
    )]
    let shifts = if w < 16.0 {
        Rounding::ceil(16.0 - w) as usize
    } else {
        0
    };
    let u = w + f64::from(u32::try_from(shifts).unwrap_or(0));
    let inv_u = 1.0 / u;
    let inv_u2 = inv_u * inv_u;
    let (ln_h, ln_l) = Reduction::new::<M, NATURAL_LOGARITHM>(u.to_bits()).extended::<M>(-0.0);
    let mut psi = M::mul_add(-0.5, inv_u, ln_h + ln_l);
    let mut u_even = inv_u2;
    for &[b_hi, _] in Tables::ZETA_DERIV_BERNOULLI_DIGAMMA.iter().take(6) {
        psi = M::mul_add(-b_hi, u_even, psi);
        u_even *= inv_u2;
    }
    l_arr[1] = Tables::LOG_TWO_PI[0] - psi;
    let mut u_pow = inv_u;
    for k_idx in 2..=n_ord {
        let ik = inv_k.get(k_idx).copied().unwrap_or(0.0);
        let ikm1 = inv_k.get(k_idx - 1).copied().unwrap_or(0.0);
        let uk = u_pow * inv_u;
        let mut val = M::mul_add(0.5 * uk, ik, u_pow * (ik * ikm1));
        let mut rf = 1.0_f64;
        let mut up = u_pow * inv_u2;
        for (m_idx, &[b_hi, _]) in Tables::ZETA_DERIV_BERNOULLI.iter().take(6).enumerate() {
            val = M::mul_add(b_hi * rf, up, val);
            let f1 = f64::from(u32::try_from(k_idx + 2 * m_idx + 1).unwrap_or(0));
            rf *= f1 * (f1 + 1.0);
            up *= inv_u2;
        }
        if let Some(slot) = l_arr.get_mut(k_idx) {
            *slot = val;
        }
        u_pow = uk;
    }
    for j_idx in 0..shifts {
        let inv_wj = 1.0 / (w + f64::from(u32::try_from(j_idx).unwrap_or(0)));
        let mut pw = inv_wj;
        for k_idx in 1..=n_ord {
            let ik = inv_k.get(k_idx).copied().unwrap_or(0.0);
            if let Some(slot) = l_arr.get_mut(k_idx) {
                *slot = M::mul_add(pw, ik, *slot);
            }
            pw *= inv_wj;
        }
    }
}

/// Single-word merged complex-exponential recurrence and running envelope.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn exp_merged_f32<M: Multiplier>(
    l_arr: &[f64; 36],
    step_s: f64,
    n_ord: usize,
    inv_k: &[f64; 36],
    f_re: &mut [f64; 36],
    f_im: &mut [f64; 36],
    g_env: &mut [f64; 36],
) {
    let mut l_sc = [0.0_f64; 36];
    let mut s_pow = step_s;
    for idx in 1..=n_ord {
        if let (Some(&lk), Some(dst)) = (l_arr.get(idx), l_sc.get_mut(idx)) {
            *dst = (f64::from(u32::try_from(idx).unwrap_or(0)) * s_pow) * lk;
        }
        s_pow *= step_s;
    }
    let l1_im = step_s * Tables::HALF_PI[0];
    let l1_env = Root::sqrt(M::mul_add(l_sc[1], l_sc[1], l1_im * l1_im)) * 1.000_01;
    f_re[0] = 1.0;
    g_env[0] = 1.0;
    for k_idx in 1..=n_ord {
        let pr = f_re.get(k_idx - 1).copied().unwrap_or(0.0);
        let pi = f_im.get(k_idx - 1).copied().unwrap_or(0.0);
        let pg = g_env.get(k_idx - 1).copied().unwrap_or(0.0);
        let mut ar = M::mul_add(l_sc[1], pr, -(l1_im * pi));
        let mut ai = M::mul_add(l_sc[1], pi, l1_im * pr);
        let mut ag = l1_env * pg;
        for j_idx in 2..=k_idx {
            let lj = l_sc.get(j_idx).copied().unwrap_or(0.0);
            let fr = f_re.get(k_idx - j_idx).copied().unwrap_or(0.0);
            let fi = f_im.get(k_idx - j_idx).copied().unwrap_or(0.0);
            let gv = g_env.get(k_idx - j_idx).copied().unwrap_or(0.0);
            ar = M::mul_add(lj, fr, ar);
            ai = M::mul_add(lj, fi, ai);
            ag = M::mul_add(lj.abs(), gv, ag);
        }
        let ik = inv_k.get(k_idx).copied().unwrap_or(0.0);
        if let (Some(sr), Some(si), Some(sg)) = (
            f_re.get_mut(k_idx),
            f_im.get_mut(k_idx),
            g_env.get_mut(k_idx),
        ) {
            *sr = ar * ik;
            *si = ai * ik;
            *sg = ag * ik;
        }
    }
}

/// Single-word $\zeta(w - st)$ jet ($N = 16, M = 10$ EM for $w < 24$; Dirichlet for $w \ge 24$).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn fill_zeta_f32<M: Multiplier>(
    w: f64,
    step_s: f64,
    n_ord: usize,
    inv_k: &[f64; 36],
    z_arr: &mut [f64; 36],
) {
    z_arr[0] = 1.0;
    let dir_end: usize = if w >= 40.0 {
        6
    } else if w >= 24.0 {
        11
    } else {
        16
    };
    let mut pows = [0.0_f64; 16];
    pows[1] = 1.0;
    for idx in 2..dir_end {
        #[expect(clippy::indexing_slicing, reason = "idx < dir_end <= 16")]
        let log_m = Tables::ZETA_DERIV_LOGS[idx][0];
        let (p_fac, q_fac) = Tables::ZETA_DERIV_FACTOR_PAIR
            .get(idx)
            .copied()
            .unwrap_or((0, 0));
        let base = if p_fac == 0 {
            Power::exponential_wide::<M>(-w * log_m, 0.0)
        } else {
            pows.get(usize::from(p_fac)).copied().unwrap_or(0.0)
                * pows.get(usize::from(q_fac)).copied().unwrap_or(0.0)
        };
        if let Some(slot) = pows.get_mut(idx) {
            *slot = base;
        }
        let step = step_s * log_m;
        let mut term = base;
        for (k_idx, slot) in z_arr.iter_mut().take(n_ord + 1).enumerate() {
            *slot += term;
            term = (term * step) * inv_k.get(k_idx + 1).copied().unwrap_or(0.0);
        }
    }
    if w >= 24.0 {
        return;
    }

    let log_n = Tables::ZETA_DERIV_LOGS[16][0];
    let inv_wm1 = 1.0 / (w - 1.0);
    let n_pow = Power::exponential_wide::<M>(-(w - 1.0) * log_n, 0.0);
    let step_n = step_s * log_n;
    let mut eln = [0.0_f64; 36];
    eln[0] = 1.0;
    for k_idx in 1..=n_ord {
        let prev = eln.get(k_idx - 1).copied().unwrap_or(0.0);
        let ik = inv_k.get(k_idx).copied().unwrap_or(0.0);
        if let Some(slot) = eln.get_mut(k_idx) {
            *slot = (prev * step_n) * ik;
        }
    }
    let mut ik_acc = n_pow * inv_wm1;
    let bnd_base = n_pow * 0.031_25;
    z_arr[0] += ik_acc + bnd_base;
    for k_idx in 1..=n_ord {
        let ek = eln.get(k_idx).copied().unwrap_or(0.0);
        ik_acc = M::mul_add(step_s, ik_acc, n_pow * ek) * inv_wm1;
        if let Some(slot) = z_arr.get_mut(k_idx) {
            *slot += M::mul_add(bnd_base, ek, ik_acc);
        }
    }
    let mut poly = [0.0_f64; 21];
    poly[0] = w;
    poly[1] = -step_s;
    let mut deg: usize = 1;
    let mut n_fac = n_pow * (1.0 / 256.0);
    for (m_idx, &[b_hi, _]) in Tables::ZETA_DERIV_BERNOULLI.iter().take(10).enumerate() {
        if m_idx > 0 {
            for add in [2 * m_idx - 1, 2 * m_idx] {
                let sh = w + f64::from(u32::try_from(add).unwrap_or(0));
                for idx in (1..=(deg + 1)).rev() {
                    let prev = poly.get(idx - 1).copied().unwrap_or(0.0);
                    let cur = poly.get(idx).copied().unwrap_or(0.0);
                    if let Some(slot) = poly.get_mut(idx) {
                        *slot = M::mul_add(cur, sh, -(step_s * prev));
                    }
                }
                poly[0] *= sh;
                deg += 1;
            }
            n_fac *= 1.0 / 256.0;
        }
        let bcoeff = b_hi * n_fac;
        for (k_idx, slot) in z_arr.iter_mut().take(n_ord + 1).enumerate() {
            let max_r = k_idx.min(deg);
            let mut conv = 0.0_f64;
            for r_idx in 0..=max_r {
                let pr = poly.get(r_idx).copied().unwrap_or(0.0);
                let ek = eln.get(k_idx - r_idx).copied().unwrap_or(0.0);
                conv = M::mul_add(pr, ek, conv);
            }
            *slot = M::mul_add(bcoeff, conv, *slot);
        }
    }
}
