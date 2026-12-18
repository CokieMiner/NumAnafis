//! Fast FMA double-word complex RHP Euler–Maclaurin and Saddle-Radius Cauchy
//! evaluators for binary64 $\zeta^{(n)}(x + iy)$ ($|x| < 64$, $0 < y < 64$,
//! $1 \le n \le 35$).
//!
//! Ordered top-down by execution:
//! 1. `ComplexZetaDeriv::rhp_fast`: direct single-order Euler–Maclaurin on
//!    $x \ge -1/2$ ($N \in \lbrace 32, 64, 128 \rbrace$, prime-factorized
//!    Dirichlet, $26$-bit augmented-envelope guard).
//! 2. `ComplexZetaDeriv::cauchy_fast`: FMA double-word Saddle-Radius Cauchy on
//!    strongly cancelling strip operands ($y + R \le 96$, $1 - x + R \le 114$),
//!    gated by `ComplexZetaDeriv::cauchy_gates_pass`.
//! 3. `zeta_minus_one_dw` and `chi_dw`: inner Cauchy integrand and reflection.
//! 4. Shared FMA double-word complex primitives (`complex_ln_dw`, `dd_add`,
//!    `dw_cmul`, `dw_crecip`).
//!
//! The proof is in `complex_zeta_deriv_fast.md`.

use crate::types::Complex;

use super::{
    Bearing, Binary, CauchyGate, CauchyGateState, ComplexZetaDeriv, Multiplier, NATURAL_LOGARITHM,
    Reduction, Rounding, Tables, Wide, ZetaDeriv,
};

/// Double-word complex pair `((re_hi, re_lo), (im_hi, im_lo))`.
pub type DwComplex = ((f64, f64), (f64, f64));

/// Fast double-word Cauchy gate configuration (`complex_zeta_deriv_cauchy.md`).
const FAST_DW_GATE: CauchyGate = CauchyGate {
    u_pad: 24.0,
    phase_shift: -95,
    floor_shift: -89,
    em_bits: -84.0,
    saddle_bits: 16.0,
    rem_bits: -62.0,
};

impl ComplexZetaDeriv {
    /// Direct single-order complex Euler–Maclaurin on $-1/2 \le x < 23.5 + 0.7n$,
    /// $0 < y < 64$, $1 \le n \le 35$. Returns `None` if the augmented envelope
    /// $E_{n} + \delta_{n}$ ($\delta_{n} \le 2^{-88}E_{n}$) exceeds $2^{26}$
    /// times the result ($88 - 62$).
    #[expect(
        clippy::inline_always,
        reason = "Hot FMA double-word EM cascade stays inside the dispatcher"
    )]
    #[inline(always)]
    pub fn rhp_fast<M: Multiplier>(x: f64, y: f64, order: u64) -> Option<Complex<f64>> {
        let n_ord = usize::try_from(order).unwrap_or(0);
        let (shift_n, m_terms): (i64, usize) = if y <= 16.0 {
            (5, 21)
        } else if y <= 32.0 {
            (6, 18)
        } else {
            (7, 18)
        };
        let cutoff: usize = 1_usize << usize::try_from(shift_n).unwrap_or(5);
        let inv_n = 1.0_f64.scale(-shift_n);

        // 1. Prime-factorized Dirichlet prefix sum_{m=2}^{N-1} (ln m)^n * m^{-z}.
        let mut pows = [((0.0_f64, 0.0_f64), (0.0_f64, 0.0_f64)); 128];
        pows[1] = ((1.0, 0.0), (0.0, 0.0));
        let mut sum_re = (0.0_f64, 0.0_f64);
        let mut sum_im = (0.0_f64, 0.0_f64);
        let mut env = 0.0_f64;
        for idx in 2..cutoff {
            let (p_fac, q_fac) = Tables::ZETA_DERIV_FACTOR_PAIR
                .get(idx)
                .copied()
                .unwrap_or((0, 0));
            #[expect(clippy::indexing_slicing, reason = "idx < cutoff <= 128 < 161")]
            let log_m: (f64, f64) = Tables::ZETA_DERIV_LOGS[idx].into();
            let base = if p_fac == 0 {
                let mag = ZetaDeriv::exp_dw::<M>(M::scale_double(-x, log_m));
                let turns =
                    M::double_product_norm(M::scale_double(-y, log_m), Tables::INV_PI.into());
                let (c, s) = ZetaDeriv::sin_cos_half_turn_dw::<M>(turns);
                (
                    M::double_product_norm(mag, c),
                    M::double_product_norm(mag, s),
                )
            } else {
                Self::dw_cmul::<M>(
                    pows.get(usize::from(p_fac)).copied().unwrap_or_default(),
                    pows.get(usize::from(q_fac)).copied().unwrap_or_default(),
                )
            };
            if let Some(slot) = pows.get_mut(idx) {
                *slot = base;
            }
            let ln_pow = ZetaDeriv::dw_pow::<M>(log_m, order);
            let tr = M::double_product_norm(base.0, ln_pow);
            let ti = M::double_product_norm(base.1, ln_pow);
            sum_re = Self::dd_add(sum_re, tr);
            sum_im = Self::dd_add(sum_im, ti);
            env += tr.0.abs() + ti.0.abs();
        }

        // 2. Integral + boundary + single-order-n scaled Bernoulli tail, times n! * N^{1 - z}.
        let log_n = M::scale_double(
            f64::from(i32::try_from(shift_n).unwrap_or(5)),
            Tables::LN_2.into(),
        );
        let dx = x.two_sum(-1.0);
        let (tail_re, tail_im, tail_env, last_b_env) =
            rhp_tail_dw::<M>(x, dx, y, inv_n, log_n, n_ord, m_terms);

        let mag_n = ZetaDeriv::exp_dw::<M>(M::double_product_norm((-dx.0, -dx.1), log_n));
        let turns_n = M::double_product_norm(M::scale_double(-y, log_n), Tables::INV_PI.into());
        let (cn, sn) = ZetaDeriv::sin_cos_half_turn_dw::<M>(turns_n);
        let fac: (f64, f64) = Tables::ZETA_DERIV_FACTORIALS
            .get(n_ord)
            .copied()
            .unwrap_or([0.0; 2])
            .into();
        let sc_mag = M::double_product_norm(fac, mag_n);
        let n_fac = (
            M::double_product_norm(sc_mag, cn),
            M::double_product_norm(sc_mag, sn),
        );
        let add = Self::dw_cmul::<M>(n_fac, (tail_re, tail_im));
        sum_re = Self::dd_add(sum_re, add.0);
        sum_im = Self::dd_add(sum_im, add.1);
        let n_norm = n_fac.0.0.abs() + n_fac.1.0.abs();
        env = M::mul_add(n_norm, tail_env, env);

        let z_norm = sum_re.0.abs() + sum_im.0.abs();
        let env_aug = env + env.scale(-88);
        if z_norm == 0.0
            || !z_norm.is_finite()
            || env_aug > z_norm * f64::from_bits(0x4190_0000_0000_0000)
            || n_norm * last_b_env > z_norm * f64::from_bits(0x3c10_0000_0000_0000)
        {
            return None;
        }
        let (re, im) = (sum_re.0 + sum_re.1, sum_im.0 + sum_im.1);
        Some(if order & 1 != 0 {
            Complex { re: -re, im: -im }
        } else {
            Complex { re, im }
        })
    }

    /// Fast FMA double-word Saddle-Radius Cauchy on $|x| < 64$, $0 < y < 64$, $1 \le n \le 35$.
    /// Returns `None` if circle nodes exceed $y \le 96$ or $1 - x \le 114$, or
    /// when any of the four Cauchy gates fails.
    #[expect(
        clippy::inline_always,
        reason = "Hot FMA double-word Cauchy cascade stays inside the dispatcher"
    )]
    #[inline(always)]
    pub fn cauchy_fast<M: Multiplier>(x: f64, y: f64, order: u64) -> Option<Complex<f64>> {
        let n_ord = usize::try_from(order).unwrap_or(0);
        let (rad, m_nodes, subtract_pole) = Self::saddle_radius_and_nodes(x, y, order, 70.0);
        if y + rad > 96.0 || (1.0 - x + rad) > 114.0 || m_nodes > 400 {
            return None;
        }
        let m_f64 = f64::from(u32::try_from(m_nodes).unwrap_or(1));
        let inv_m = M::double_reciprocal((m_f64, 0.0));
        let step_th = ZetaDeriv::sin_cos_half_turn_dw::<M>((2.0 * inv_m.0, 2.0 * inv_m.1));
        let rot_turn = M::scale_double(2.0 * f64::from(u32::try_from(n_ord).unwrap_or(0)), inv_m);
        let (rc, rs) = ZetaDeriv::sin_cos_half_turn_dw::<M>(rot_turn);
        let rot_step: DwComplex = (rc, (-rs.0, -rs.1));

        let dx0 = x.two_sum(-1.0);
        let (mut cur_th, mut cur_rot): (DwComplex, DwComplex) =
            (((1.0, 0.0), (0.0, 0.0)), ((1.0, 0.0), (0.0, 0.0)));
        let (mut acc_re, mut acc_im) = ((0.0_f64, 0.0_f64), (0.0_f64, 0.0_f64));
        let (mut h_max, mut c_max) = (0.0_f64, 1.0_f64);
        for idx in 0..m_nodes {
            if idx > 0 {
                if idx.trailing_zeros() >= 4 {
                    let turn =
                        M::scale_double(2.0 * f64::from(u32::try_from(idx).unwrap_or(0)), inv_m);
                    cur_th = ZetaDeriv::sin_cos_half_turn_dw::<M>(turn);
                    let r_idx = f64::from(u32::try_from((idx * n_ord) % m_nodes).unwrap_or(0));
                    let (c, s) =
                        ZetaDeriv::sin_cos_half_turn_dw::<M>(M::scale_double(2.0 * r_idx, inv_m));
                    cur_rot = (c, (-s.0, -s.1));
                } else {
                    cur_th = Self::dw_cmul::<M>(cur_th, step_th);
                    cur_rot = Self::dw_cmul::<M>(cur_rot, rot_step);
                }
            }
            let wx = Self::dd_add((x, 0.0), M::scale_double(rad, cur_th.0));
            let wy = Self::dd_add((y, 0.0), M::scale_double(rad, cur_th.1));
            let (z_val, chi_mag) = zeta_minus_one_dw::<M>(wx, wy);
            if !z_val.0.0.is_finite() || !z_val.1.0.is_finite() {
                return None;
            }
            if let Some(mag) = chi_mag {
                c_max = c_max.max(mag);
            }
            let h_val = if subtract_pole {
                let p = Self::dw_crecip::<M>(Self::dd_add(dx0, M::scale_double(rad, cur_th.0)), wy);
                (
                    Self::dd_add(z_val.0, (-p.0.0, -p.0.1)),
                    Self::dd_add(z_val.1, (-p.1.0, -p.1.1)),
                )
            } else {
                z_val
            };
            h_max = h_max.max(ZetaDeriv::hypot_f64::<M>(h_val.0.0, h_val.1.0) * 1.000_01);
            let prod = Self::dw_cmul::<M>(h_val, cur_rot);
            acc_re = Self::dd_add(acc_re, prod.0);
            acc_im = Self::dd_add(acc_im, prod.1);
        }
        if !acc_re.0.is_finite() || !acc_im.0.is_finite() {
            return None;
        }
        let fac = ZetaDeriv::factorial_wide(order);
        let scale = fac
            .times(Wide::new(inv_m, 0))
            .over(ZetaDeriv::pow_wide((rad, 0.0), order));
        let h_re = Wide::new(acc_re.0.two_sum(acc_re.1), 0).times(scale);
        let h_im = Wide::new(acc_im.0.two_sum(acc_im.1), 0).times(scale);
        let (tot_re, tot_im, log2_pole) = if subtract_pole {
            let [pr, pi] = Self::pole_term_wide(dx0, y, order, fac);
            (
                pr.plus(h_re),
                pi.plus(h_im),
                Some(Self::log2_wide_abs::<M>(Self::wide_hypot(pr, pi))),
            )
        } else {
            (h_re, h_im, None)
        };
        let state = CauchyGateState {
            x,
            y,
            order,
            rad,
            m_f64,
            subtract_pole,
            log2_fac: Self::log2_wide_abs::<M>(fac),
            log2_h: if h_max > 0.0 {
                Self::log2_f64_pos::<M>(h_max)
            } else {
                f64::NEG_INFINITY
            },
            log2_h3: if h_max.is_finite() {
                Self::log2_f64_pos::<M>(h_max + 3.0)
            } else {
                f64::INFINITY
            },
            log2_c: Self::log2_f64_pos::<M>(c_max.max(1.0)),
            log2_s: Self::log2_wide_abs::<M>(tot_re).max(Self::log2_wide_abs::<M>(tot_im)),
            log2_pole,
        };
        if !Self::cauchy_gates_pass::<M>(FAST_DW_GATE, state) {
            return None;
        }
        let (re, im) = (tot_re.round(), tot_im.round());
        (re.is_finite() && im.is_finite()).then_some(Complex { re, im })
    }
}

/// Scaled single-order-$n$ double-word Euler–Maclaurin tail (integral,
/// boundary, and Bernoulli terms) for `rhp_fast`.
#[expect(
    clippy::inline_always,
    reason = "Euler–Maclaurin tail stage of rhp_fast stays inside the FMA dispatcher"
)]
#[inline(always)]
fn rhp_tail_dw<M: Multiplier>(
    x: f64,
    dx: (f64, f64),
    y: f64,
    inv_n: f64,
    log_n: (f64, f64),
    n_ord: usize,
    m_terms: usize,
) -> ((f64, f64), (f64, f64), f64, f64) {
    let mut eln = [(0.0_f64, 0.0_f64); 36];
    eln[0] = (1.0, 0.0);
    for k_idx in 1..=n_ord {
        let ik = M::double_reciprocal((f64::from(u32::try_from(k_idx).unwrap_or(1)), 0.0));
        let prev = eln.get(k_idx - 1).copied().unwrap_or_default();
        if let Some(slot) = eln.get_mut(k_idx) {
            *slot = M::double_product_norm(M::double_product_norm(prev, log_n), ik);
        }
    }
    let inv_zm1 = ComplexZetaDeriv::dw_crecip::<M>(dx, (y, 0.0));
    let mut ik = inv_zm1;
    for k_idx in 1..=n_ord {
        let nr = f64::double_sum(ik.0, eln.get(k_idx).copied().unwrap_or_default());
        ik = ComplexZetaDeriv::dw_cmul::<M>((nr.0.two_sum(nr.1), ik.1), inv_zm1);
    }
    let en = eln.get(n_ord).copied().unwrap_or_default();
    let bnd_re = (0.5 * inv_n * en.0, 0.5 * inv_n * en.1);
    let (mut tail_re, mut tail_im) = (ComplexZetaDeriv::dd_add(ik.0, bnd_re), ik.1);
    let mut tail_env = ik.0.0.abs() + ik.1.0.abs() + bnd_re.0.abs();
    let mut last_b_env = 0.0_f64;
    let mut poly = [((0.0_f64, 0.0_f64), (0.0_f64, 0.0_f64)); 36];
    poly[0] = ((x * inv_n, 0.0), (y * inv_n, 0.0));
    poly[1] = ((-inv_n, 0.0), (0.0, 0.0));
    let mut deg: usize = 1;
    for (m_idx, &b_row) in Tables::ZETA_DERIV_BERNOULLI
        .iter()
        .take(m_terms)
        .enumerate()
    {
        if m_idx > 0 {
            for add in [2 * m_idx - 1, 2 * m_idx] {
                let (ch, ce) = x.two_sum(f64::from(u32::try_from(add).unwrap_or(0)));
                let sh: DwComplex = ((ch * inv_n, ce * inv_n), (y * inv_n, 0.0));
                let next_deg = (deg + 1).min(n_ord);
                for idx in (1..=next_deg).rev() {
                    let prev = poly.get(idx - 1).copied().unwrap_or_default();
                    let prod = ComplexZetaDeriv::dw_cmul::<M>(
                        poly.get(idx).copied().unwrap_or_default(),
                        sh,
                    );
                    if let Some(slot) = poly.get_mut(idx) {
                        *slot = (
                            ComplexZetaDeriv::dd_add(
                                prod.0,
                                (-inv_n * prev.0.0, -inv_n * prev.0.1),
                            ),
                            ComplexZetaDeriv::dd_add(
                                prod.1,
                                (-inv_n * prev.1.0, -inv_n * prev.1.1),
                            ),
                        );
                    }
                }
                poly[0] = ComplexZetaDeriv::dw_cmul::<M>(poly[0], sh);
                deg = next_deg;
            }
        }
        let (mut cr, mut ci, mut cenv) = ((0.0_f64, 0.0_f64), (0.0_f64, 0.0_f64), 0.0_f64);
        for r_idx in 0..=n_ord.min(deg) {
            let p = poly.get(r_idx).copied().unwrap_or_default();
            let ek = eln.get(n_ord - r_idx).copied().unwrap_or_default();
            let (tr, ti) = (
                M::double_product_norm(p.0, ek),
                M::double_product_norm(p.1, ek),
            );
            cr = ComplexZetaDeriv::dd_add(cr, tr);
            ci = ComplexZetaDeriv::dd_add(ci, ti);
            cenv += tr.0.abs() + ti.0.abs();
        }
        let b_sc = (b_row[0] * inv_n, b_row[1] * inv_n);
        tail_re = ComplexZetaDeriv::dd_add(tail_re, M::double_product_norm(b_sc, cr));
        tail_im = ComplexZetaDeriv::dd_add(tail_im, M::double_product_norm(b_sc, ci));
        last_b_env = b_sc.0.abs() * cenv;
        tail_env += last_b_env;
    }
    (tail_re, tail_im, tail_env, last_b_env)
}

/// FMA double-word $\zeta(w) - 1$ for $-114 \le w_{x} \le 114$, $|w_{y}| \le 96$.
/// Also returns $|\chi(w)|$ on reflected nodes for the node-remainder gate.
#[expect(
    clippy::inline_always,
    reason = "Inner Cauchy integrand stays inside FMA-enabled dispatcher"
)]
#[inline(always)]
fn zeta_minus_one_dw<M: Multiplier>(wx: (f64, f64), wy: (f64, f64)) -> (DwComplex, Option<f64>) {
    let neg_im = wy.0 < 0.0 || (wy.0 == 0.0 && wy.1 < 0.0);
    let wy_pos = if neg_im { (-wy.0, -wy.1) } else { wy };
    let reflect = wx.0 < 0.5;
    let ex = if reflect {
        let (rh, re) = 1.0_f64.two_sum(-wx.0);
        rh.two_sum(re - wx.1)
    } else {
        wx
    };
    let (cutoff, m_terms): (usize, usize) = if ex.0 >= 24.0 {
        (
            if ex.0 >= 60.0 {
                5
            } else if ex.0 >= 40.0 {
                9
            } else if ex.0 >= 30.0 {
                17
            } else {
                27
            },
            0,
        )
    } else if wy_pos.0 <= 16.0 {
        (28, 16)
    } else if wy_pos.0 <= 32.0 {
        (40, 18)
    } else if wy_pos.0 <= 64.0 {
        (60, 20)
    } else {
        (80, 20)
    };
    let mut pows = [((0.0_f64, 0.0_f64), (0.0_f64, 0.0_f64)); 80];
    pows[1] = ((1.0, 0.0), (0.0, 0.0));
    let (mut sr, mut si) = ((0.0_f64, 0.0_f64), (0.0_f64, 0.0_f64));
    for idx in 2..cutoff {
        let (p_fac, q_fac) = Tables::ZETA_DERIV_FACTOR_PAIR
            .get(idx)
            .copied()
            .unwrap_or((0, 0));
        #[expect(clippy::indexing_slicing, reason = "idx < cutoff <= 80 < 161")]
        let log_k: (f64, f64) = Tables::ZETA_DERIV_LOGS[idx].into();
        let base = if p_fac == 0 {
            let mag = ZetaDeriv::exp_dw::<M>(M::double_product_norm((-ex.0, -ex.1), log_k));
            let turns = M::double_product_norm(
                M::double_product_norm((-wy_pos.0, -wy_pos.1), log_k),
                Tables::INV_PI.into(),
            );
            let (c, s) = ZetaDeriv::sin_cos_half_turn_dw::<M>(turns);
            (
                M::double_product_norm(mag, c),
                M::double_product_norm(mag, s),
            )
        } else {
            ComplexZetaDeriv::dw_cmul::<M>(
                pows.get(usize::from(p_fac)).copied().unwrap_or_default(),
                pows.get(usize::from(q_fac)).copied().unwrap_or_default(),
            )
        };
        if let Some(slot) = pows.get_mut(idx) {
            *slot = base;
        }
        sr = ComplexZetaDeriv::dd_add(sr, base.0);
        si = ComplexZetaDeriv::dd_add(si, base.1);
    }
    if m_terms != 0 {
        let (tr, ti) = zeta_em_tail_dw::<M>(ex, wy_pos, cutoff, m_terms);
        sr = ComplexZetaDeriv::dd_add(sr, tr);
        si = ComplexZetaDeriv::dd_add(si, ti);
    }
    let (res, chi_mag) = if reflect {
        let z1 = ComplexZetaDeriv::dd_add((1.0, 0.0), sr);
        let chi = chi_dw::<M>(wx, wy_pos);
        let mag = ZetaDeriv::hypot_f64::<M>(chi.0.0, chi.1.0) * 1.000_01;
        let prod = ComplexZetaDeriv::dw_cmul::<M>(chi, (z1, (-si.0, -si.1)));
        (
            (ComplexZetaDeriv::dd_add(prod.0, (-1.0, 0.0)), prod.1),
            Some(mag),
        )
    } else {
        ((sr, si), None)
    };
    if neg_im {
        ((res.0, (-res.1.0, -res.1.1)), chi_mag)
    } else {
        (res, chi_mag)
    }
}

/// FMA double-word Euler–Maclaurin tail (integral, boundary, and Bernoulli
/// terms) for `zeta_minus_one_dw`.
#[expect(
    clippy::inline_always,
    reason = "Inner Cauchy EM tail stays inside FMA-enabled dispatcher"
)]
#[inline(always)]
fn zeta_em_tail_dw<M: Multiplier>(
    ex: (f64, f64),
    wy_pos: (f64, f64),
    cutoff: usize,
    m_terms: usize,
) -> DwComplex {
    let cut_f = f64::from(u32::try_from(cutoff).unwrap_or(1));
    #[expect(clippy::indexing_slicing, reason = "cutoff <= 80 < 161")]
    let log_n: (f64, f64) = Tables::ZETA_DERIV_LOGS[cutoff].into();
    let (wm1_h, wm1_e) = ex.0.two_sum(-1.0);
    let wm1 = wm1_h.two_sum(wm1_e + ex.1);
    let mag_n = ZetaDeriv::exp_dw::<M>(M::double_product_norm((-wm1.0, -wm1.1), log_n));
    let turns_n = M::double_product_norm(
        M::double_product_norm((-wy_pos.0, -wy_pos.1), log_n),
        Tables::INV_PI.into(),
    );
    let (cn, sn) = ZetaDeriv::sin_cos_half_turn_dw::<M>(turns_n);
    let n_top: DwComplex = (
        M::double_product_norm(mag_n, cn),
        M::double_product_norm(mag_n, sn),
    );
    let integ =
        ComplexZetaDeriv::dw_cmul::<M>(n_top, ComplexZetaDeriv::dw_crecip::<M>(wm1, wy_pos));
    let inv_n = M::double_reciprocal((cut_f, 0.0));
    let n_bnd: DwComplex = (
        M::double_product_norm(n_top.0, inv_n),
        M::double_product_norm(n_top.1, inv_n),
    );
    let mut sr = ComplexZetaDeriv::dd_add(integ.0, (0.5 * n_bnd.0.0, 0.5 * n_bnd.0.1));
    let mut si = ComplexZetaDeriv::dd_add(integ.1, (0.5 * n_bnd.1.0, 0.5 * n_bnd.1.1));
    let mut ex_sc = M::double_product_norm(ex, inv_n);
    let wy_sc = M::double_product_norm(wy_pos, inv_n);
    let mut term = ComplexZetaDeriv::dw_cmul::<M>((ex_sc, wy_sc), n_bnd);
    for (m_idx, &b_row) in Tables::ZETA_DERIV_BERNOULLI
        .iter()
        .take(m_terms)
        .enumerate()
    {
        if m_idx > 0 {
            for _ in 0..2 {
                ex_sc = ComplexZetaDeriv::dd_add(ex_sc, inv_n);
                term = ComplexZetaDeriv::dw_cmul::<M>(term, (ex_sc, wy_sc));
            }
        }
        sr = ComplexZetaDeriv::dd_add(sr, M::double_product_norm(b_row.into(), term.0));
        si = ComplexZetaDeriv::dd_add(si, M::double_product_norm(b_row.into(), term.1));
    }
    (sr, si)
}

/// FMA double-word $\chi(w) = H_{-}(w)(1 - e^{i\pi w})$ for $-114 \le w_{x} < 1/2$, $0 \le w_{y} \le 96$.
#[expect(
    clippy::inline_always,
    reason = "Inner Cauchy reflection factor stays inside FMA-enabled dispatcher"
)]
#[inline(always)]
fn chi_dw<M: Multiplier>(wx: (f64, f64), wy: (f64, f64)) -> DwComplex {
    let (rh, re) = 1.0_f64.two_sum(-wx.0);
    let wr = rh.two_sum(re - wx.1);
    let wi = (-wy.0, -wy.1);
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "shifts is in 0..=24 when wr.0 > 0.5"
    )]
    let shifts = if wr.0 < 24.0 && wy.0 < 24.0 {
        Rounding::ceil(24.0 - wr.0).max(0.0) as usize
    } else {
        0
    };
    let (uh, ue) = wr.0.two_sum(f64::from(u32::try_from(shifts).unwrap_or(0)));
    let ur = uh.two_sum(ue + wr.1);
    let (ln_abs, arg_u) = ComplexZetaDeriv::complex_ln_dw::<M>(ur, wi);
    let inv_u = ComplexZetaDeriv::dw_crecip::<M>(ur, wi);
    let inv_u2 = ComplexZetaDeriv::dw_cmul::<M>(inv_u, inv_u);
    let (umh, ume) = ur.0.two_sum(-0.5);
    let lg_lead = ComplexZetaDeriv::dw_cmul::<M>((umh.two_sum(ume + ur.1), wi), (ln_abs, arg_u));
    let mut lg_re = ComplexZetaDeriv::dd_add(
        ComplexZetaDeriv::dd_add(lg_lead.0, (-ur.0, -ur.1)),
        Tables::LOG_ROOT_TWO_PI.into(),
    );
    let mut lg_im = ComplexZetaDeriv::dd_add(lg_lead.1, (-wi.0, -wi.1));
    let mut up = inv_u;
    for (m_idx, &b_row) in Tables::ZETA_DERIV_BERNOULLI_DIGAMMA.iter().enumerate() {
        let c = M::double_product_norm(
            b_row.into(),
            M::double_reciprocal((f64::from(u32::try_from(2 * m_idx + 1).unwrap_or(1)), 0.0)),
        );
        lg_re = ComplexZetaDeriv::dd_add(lg_re, M::double_product_norm(c, up.0));
        lg_im = ComplexZetaDeriv::dd_add(lg_im, M::double_product_norm(c, up.1));
        up = ComplexZetaDeriv::dw_cmul::<M>(up, inv_u2);
    }
    let (wm1_h, wm1_e) = wx.0.two_sum(-1.0);
    let wm1 = wm1_h.two_sum(wm1_e + wx.1);
    let re_ln = ComplexZetaDeriv::dd_add(
        ComplexZetaDeriv::dd_add(
            lg_re,
            M::double_product_norm(wm1, Tables::LOG_TWO_PI.into()),
        ),
        M::double_product_norm(wy, Tables::HALF_PI.into()),
    );
    let im_ln = ComplexZetaDeriv::dd_add(
        ComplexZetaDeriv::dd_add(lg_im, M::double_product_norm(wy, Tables::LOG_TWO_PI.into())),
        M::double_product_norm(wr, Tables::HALF_PI.into()),
    );
    let mag = ZetaDeriv::exp_dw::<M>(re_ln);
    let turns = M::double_product_norm(im_ln, Tables::INV_PI.into());
    let (ch, sh) = ZetaDeriv::sin_cos_half_turn_dw::<M>(turns);
    let mut h_minus: DwComplex = (
        M::double_product_norm(mag, ch),
        M::double_product_norm(mag, sh),
    );
    if shifts > 0 {
        let mut denom: DwComplex = ((1.0, 0.0), (0.0, 0.0));
        for j_idx in 0..shifts {
            let (jh, je) = wr.0.two_sum(f64::from(u32::try_from(j_idx).unwrap_or(0)));
            denom = ComplexZetaDeriv::dw_cmul::<M>(denom, (jh.two_sum(je + wr.1), wi));
        }
        h_minus = ComplexZetaDeriv::dw_cmul::<M>(
            h_minus,
            ComplexZetaDeriv::dw_crecip::<M>(denom.0, denom.1),
        );
    }
    if wy.0 >= 24.0 {
        return h_minus;
    }
    let decay = ZetaDeriv::exp_dw::<M>(M::double_product_norm((-wy.0, -wy.1), Tables::PI.into()));
    let (cx, sx) = ZetaDeriv::sin_cos_half_turn_dw::<M>(wx);
    let neg_d = (-decay.0, -decay.1);
    ComplexZetaDeriv::dw_cmul::<M>(
        h_minus,
        (
            ComplexZetaDeriv::dd_add((1.0, 0.0), M::double_product_norm(neg_d, cx)),
            M::double_product_norm(neg_d, sx),
        ),
    )
}

impl ComplexZetaDeriv {
    /// 102-bit FMA double-word $(\ln|u|, \arg u)$ for moderate nonzero $u = u_{r} + i u_{i}$.
    #[expect(
        clippy::inline_always,
        reason = "Leaf complex log stays in FMA dispatcher"
    )]
    #[inline(always)]
    pub fn complex_ln_dw<M: Multiplier>(
        ur: (f64, f64),
        ui: (f64, f64),
    ) -> ((f64, f64), (f64, f64)) {
        let n2 = Self::dd_add(
            M::double_product_norm(ur, ur),
            M::double_product_norm(ui, ui),
        );
        let (lh, ll) =
            Reduction::new::<M, NATURAL_LOGARITHM>(n2.0.to_bits()).extended_sum::<M>(n2.1);
        let neg_im = ui.0 < 0.0 || (ui.0 == 0.0 && ui.1 < 0.0);
        let abs_ui = if neg_im { (-ui.0, -ui.1) } else { ui };
        let theta0 = Bearing::extended::<M>(abs_ui.0, ur.0);
        // One Newton rotation refines Bearing::extended (<= 2^-71) to > 100 bits
        // while absorbing the double-word low parts (ur.1, ui.1) directly.
        let turns = M::double_product_norm(theta0, Tables::INV_PI.into());
        let (cos0, sin0) = ZetaDeriv::sin_cos_half_turn_dw::<M>(turns);
        let rot_re = Self::dd_add(
            M::double_product_norm(ur, cos0),
            M::double_product_norm(abs_ui, sin0),
        );
        let rot_im = Self::dd_add(
            M::double_product_norm(abs_ui, cos0),
            M::double_product_norm((-ur.0, -ur.1), sin0),
        );
        let ang_abs = Self::dd_add(theta0, ((rot_im.0 + rot_im.1) / (rot_re.0 + rot_re.1), 0.0));
        let ang = if neg_im {
            (-ang_abs.0, -ang_abs.1)
        } else {
            ang_abs
        };
        ((0.5 * lh).two_sum(0.5 * ll), ang)
    }

    /// Normalized double-word sum $(a_{h} + a_{l}) + (b_{h} + b_{l})$.
    #[expect(clippy::inline_always, reason = "Leaf double-word op")]
    #[inline(always)]
    pub fn dd_add(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
        let s = f64::double_sum(a, b);
        s.0.two_sum(s.1)
    }

    /// FMA double-word complex product.
    #[expect(clippy::inline_always, reason = "Leaf double-word op")]
    #[inline(always)]
    pub fn dw_cmul<M: Multiplier>((ar, ai): DwComplex, (br, bi): DwComplex) -> DwComplex {
        (
            Self::dd_add(
                M::double_product_norm(ar, br),
                M::double_product_norm((-ai.0, -ai.1), bi),
            ),
            Self::dd_add(
                M::double_product_norm(ar, bi),
                M::double_product_norm(ai, br),
            ),
        )
    }

    /// FMA double-word complex reciprocal $1 / (re + i\thinspace im)$.
    #[expect(clippy::inline_always, reason = "Leaf double-word op")]
    #[inline(always)]
    pub fn dw_crecip<M: Multiplier>(re: (f64, f64), im: (f64, f64)) -> DwComplex {
        let inv = M::double_reciprocal(Self::dd_add(
            M::double_product_norm(re, re),
            M::double_product_norm(im, im),
        ));
        (
            M::double_product_norm(re, inv),
            M::double_product_norm((-im.0, -im.1), inv),
        )
    }
}
