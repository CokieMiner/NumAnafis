//! Binary32 complex Riemann zeta derivatives $\zeta^{(n)}(z)$ ($1 \le n \le 2^{63} - 1$).
//!
//! Ordered top-down by execution:
//! 1. `Binary32ComplexZetaDeriv`: conjugation symmetry, real-axis delegation,
//!    and single-word binary64 fast dispatch on $|x| < 64$, $0 < y < 64$, $1 \le n \le 35$.
//! 2. `stieltjes_fast32` and `dirichlet_fast32`: pole disk and far-right Dirichlet.
//! 3. `rhp_fast32` and `cauchy_fast32`: single-word binary64 direct RHP EM
//!    ($N \in \lbrace 32, 64 \rbrace$, $12$-bit guard) and Saddle-Radius Cauchy
//!    ($54$-bit aliasing node count, four-gate binary32 acceptance).
//! 4. `zeta_minus_one_f32` and `chi_f32`: inner single-word Cauchy helpers.
//!
//! The proof is in `complex_zeta_deriv_f32.md`, certified by `complex_zeta_deriv.py`.

use crate::types::Complex;

use super::{
    Angle, Bearing, Binary, Binary64ComplexZetaDeriv, CauchyGate, CauchyGateState,
    ComplexZetaDeriv, Kernel, LhpFast, Multiplier, NATURAL_LOGARITHM, Power, Reduction, Rounding,
    Tables, ZetaDeriv, ZetaDerivFunction,
};

/// Maximum order handled on the single-word binary64 fast path.
const FAST_ORDER: u64 = 35;

/// Binary32 Cauchy gate configuration (`complex_zeta_deriv_f32.md`).
const FAST_F32_GATE: CauchyGate = CauchyGate {
    u_pad: 16.0,
    phase_shift: -52,
    floor_shift: -47,
    em_bits: -49.0,
    saddle_bits: 12.0,
    rem_bits: -35.0,
};

/// Binary32 complex $\zeta^{(n)}(z)$ for $n \ge 1$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
pub struct Binary32ComplexZetaDeriv;

impl Kernel for Binary32ComplexZetaDeriv {
    type First = Complex<f32>;
    type Second = u64;
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f32>, order: u64, (): ()) -> Complex<f32> {
        if z.im == 0.0 {
            let re = z.re.zeta_deriv_order(order.cast_signed());
            return if re.is_nan() {
                Complex {
                    re: f32::NAN,
                    im: f32::NAN,
                }
            } else {
                Complex { re, im: z.im }
            };
        }
        let sign = z.im.to_bits() & 0x8000_0000;
        let (x, y) = (f64::from(z.re), f64::from(z.im).abs());
        if order <= FAST_ORDER && x.is_finite() && y > 0.0 && y < 64.0 && x > -64.0 && x < 64.0 {
            let dx = x - 1.0;
            let r2 = M::mul_add(dx, dx, y * y);
            let fast_val = if r2 <= 4.0 {
                stieltjes_fast32::<M>(dx, y, r2, order)
            } else {
                let nf = f64::from(u32::try_from(order).unwrap_or(0));
                if x >= M::mul_add(0.7, nf, 16.0) {
                    Some(dirichlet_fast32::<M>(x, y, order))
                } else if x >= -1.0 || y > f64::from_bits(0x3d20_0000_0000_0000) {
                    let fast = if x >= -0.5 {
                        RhpFast32::evaluate_outlined(x, y, order)
                    } else {
                        LhpFast::evaluate_outlined(x, y, order)
                    };
                    if fast.is_some() {
                        fast
                    } else {
                        CauchyFast32::evaluate_outlined(x, y, order)
                    }
                } else {
                    None
                }
            };
            if let Some(val) = fast_val {
                let im32 = val.im as f32;
                return Complex {
                    re: val.re as f32,
                    im: f32::from_bits(im32.to_bits() ^ sign),
                };
            }
        }
        let wide = Binary64ComplexZetaDeriv::evaluate(
            Complex {
                re: f64::from(z.re),
                im: f64::from(z.im),
            },
            order,
            (),
        );
        Complex {
            re: wide.re as f32,
            im: wide.im as f32,
        }
    }
}

/// Single-word binary64 complex Pole + Stieltjes on $|z - 1| \le 2$ ($1 \le n \le 35$).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn stieltjes_fast32<M: Multiplier>(dx: f64, y: f64, r2: f64, order: u64) -> Option<Complex<f64>> {
    if r2 < 1.0e-6 {
        return None;
    }
    let n_ord = usize::try_from(order).unwrap_or(0);
    let inv_r2 = 1.0 / r2;
    let pole_base = M::complex_power([dx * inv_r2, -y * inv_r2], order + 1);
    let pole_mag = pole_base[0].abs().max(pole_base[1].abs());
    if !pole_mag.is_finite() || pole_mag > 1.0e100 {
        return None;
    }
    let (mut tot_re, mut tot_im) = if order & 1 != 0 {
        (-pole_base[0], -pole_base[1])
    } else {
        pole_base.into()
    };
    let fac = Tables::ZETA_DERIV_FACTORIALS
        .get(n_ord)
        .copied()
        .unwrap_or([0.0; 2])[0];
    if order >= 27 {
        let (prod_re, prod_im) = (fac * tot_re, fac * tot_im);
        let norm_exp = prod_re.exponent().max(prod_im.exponent());
        // Single-word `M::complex_power` carries <= 2^-44 |pole| component rounding error
        // for n + 1 <= 36, which can mask a subdominant component or overflow
        // binary32 on an exact zero pole component. Accept only when both
        // components stay within 2^-10 of the dominant norm (>= 34 accurate
        // bits); otherwise delegate to 104-bit `Binary64ComplexZetaDeriv`.
        if prod_re == 0.0
            || prod_im == 0.0
            || prod_re.exponent().min(prod_im.exponent()) < norm_exp - 10
        {
            return None;
        }
        return Some(Complex {
            re: prod_re,
            im: prod_im,
        });
    }
    if fac * pole_mag > 1.0e36 {
        return None;
    }
    #[expect(
        clippy::indexing_slicing,
        reason = "order >= 27 returns above, so n_ord <= 26"
    )]
    let mut sum_re = Tables::ZETA_DERIV_STIELTJES[n_ord][0];
    let (mut sum_im, mut w_re, mut w_im, mut binom) = (0.0_f64, 1.0_f64, 0.0_f64, 1.0_f64);
    let limit = 52_usize.saturating_sub(n_ord);
    for j_idx in 1..limit {
        let nr = M::mul_add(w_re, dx, -(w_im * y));
        let ni = M::mul_add(w_re, y, w_im * dx);
        w_re = nr;
        w_im = ni;
        binom = (binom * f64::from(u32::try_from(n_ord + j_idx).unwrap_or(0)))
            / f64::from(u32::try_from(j_idx).unwrap_or(1));
        #[expect(clippy::indexing_slicing, reason = "n_ord + j_idx <= 51")]
        let coeff = Tables::ZETA_DERIV_STIELTJES[n_ord + j_idx][0];
        let weight = binom * coeff;
        sum_re = M::mul_add(weight, w_re, sum_re);
        sum_im = M::mul_add(weight, w_im, sum_im);
        let rs = tot_re.abs().max(sum_re.abs());
        let is = tot_im.abs().max(sum_im.abs());
        if j_idx >= 4
            && (weight * w_re).abs() < rs * 1.0e-13
            && (weight * w_im).abs() < is * 1.0e-13
        {
            break;
        }
    }
    tot_re += sum_re;
    tot_im += sum_im;
    Some(Complex {
        re: fac * tot_re,
        im: fac * tot_im,
    })
}

/// Single-word binary64 complex Dirichlet sum on $x \ge 16 + 0.7n$, $0 < y < 64$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn dirichlet_fast32<M: Multiplier>(x: f64, y: f64, order: u64) -> Complex<f64> {
    let limit: usize = if x >= M::mul_add(0.7, f64::from(u32::try_from(order).unwrap_or(0)), 32.0) {
        5
    } else {
        10
    };
    let (mut sum_re, mut sum_im) = (0.0_f64, 0.0_f64);
    for idx in 2..=limit {
        #[expect(clippy::indexing_slicing, reason = "idx <= limit <= 10 < 161")]
        let lk = Tables::ZETA_DERIV_LOGS[idx][0];
        let mag = ZetaDeriv::sw_pow(lk, order) * Power::exponential_sum::<M>(-x * lk, 0.0);
        let [(sh, sl), (ch, cl)] = Angle::radians::<M>(y * lk).sine_cosine::<M>();
        sum_re = M::mul_add(mag, ch + cl, sum_re);
        sum_im = M::mul_add(-mag, sh + sl, sum_im);
    }
    if order & 1 != 0 {
        Complex {
            re: -sum_re,
            im: -sum_im,
        }
    } else {
        Complex {
            re: sum_re,
            im: sum_im,
        }
    }
}

/// Single-word binary64 direct single-order complex RHP EM ($-1/2 \le x < 16 + 0.7n$,
/// $0 < y < 64$, $1 \le n \le 35$). Outlined to keep `Binary32ComplexZetaDeriv`
/// stack frames small; returns `None` if cancellation exceeds $12$ bits.
#[derive(Clone, Copy, Debug)]
struct RhpFast32;

impl Kernel for RhpFast32 {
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
        let (shift_n, m_terms): (i64, usize) = if y <= 16.0 {
            (5, 12)
        } else if y <= 32.0 {
            (5, 16)
        } else {
            (6, 16)
        };
        let cutoff: usize = 1_usize << usize::try_from(shift_n).unwrap_or(5);
        let inv_n = 1.0_f64.scale(-shift_n);

        let (mut sum_re, mut sum_im, mut env) = (0.0_f64, 0.0_f64, 0.0_f64);
        {
            // Composite factors of idx < 64 satisfy p_fac, q_fac <= 31; scoped off EM stack.
            let mut pows = [[0.0_f64; 2]; 32];
            pows[1] = [1.0, 0.0];
            for idx in 2..cutoff {
                #[expect(clippy::indexing_slicing, reason = "idx < cutoff <= 64")]
                let lk = Tables::ZETA_DERIV_LOGS[idx][0];
                let (p_fac, q_fac) = Tables::ZETA_DERIV_FACTOR_PAIR
                    .get(idx)
                    .copied()
                    .unwrap_or((0, 0));
                let base = if p_fac == 0 {
                    let mag = Power::exponential_wide::<M>(-x * lk, 0.0);
                    let [(sh, sl), (ch, cl)] = Angle::radians::<M>(y * lk).sine_cosine::<M>();
                    [mag * (ch + cl), -mag * (sh + sl)]
                } else {
                    M::complex_product(
                        pows.get(usize::from(p_fac)).copied().unwrap_or_default(),
                        pows.get(usize::from(q_fac)).copied().unwrap_or_default(),
                    )
                };
                if let Some(slot) = pows.get_mut(idx) {
                    *slot = base;
                }
                let lp = ZetaDeriv::sw_pow(lk, order);
                let (tr, ti) = (base[0] * lp, base[1] * lp);
                sum_re += tr;
                sum_im += ti;
                env += tr.abs() + ti.abs();
            }
        }

        #[expect(clippy::indexing_slicing, reason = "cutoff is 32 or 64")]
        let log_n = Tables::ZETA_DERIV_LOGS[cutoff][0];
        let dx = x - 1.0;
        let (tail_re, tail_im, tail_env) = rhp_tail32::<M>(x, dx, y, inv_n, log_n, n_ord, m_terms);

        let fac = Tables::ZETA_DERIV_FACTORIALS
            .get(n_ord)
            .copied()
            .unwrap_or([0.0; 2])[0];
        let mag_n = fac * Power::exponential_wide::<M>(-dx * log_n, 0.0);
        let [(sn_h, sn_l), (cn_h, cn_l)] = Angle::radians::<M>(y * log_n).sine_cosine::<M>();
        let n_fac = [mag_n * (cn_h + cn_l), -mag_n * (sn_h + sn_l)];
        let add = M::complex_product(n_fac, [tail_re, tail_im]);
        sum_re += add[0];
        sum_im += add[1];
        env = M::mul_add(n_fac[0].abs() + n_fac[1].abs(), tail_env, env);

        let z_norm = sum_re.abs() + sum_im.abs();
        if z_norm == 0.0 || !z_norm.is_finite() || env > z_norm * 4096.0 {
            return None;
        }
        Some(if order & 1 != 0 {
            Complex {
                re: -sum_re,
                im: -sum_im,
            }
        } else {
            Complex {
                re: sum_re,
                im: sum_im,
            }
        })
    }
}

/// Scaled single-order-$n$ binary64 Euler–Maclaurin tail (integral, boundary,
/// and Bernoulli terms) for `RhpFast32`.
#[expect(
    clippy::inline_always,
    reason = "Hot single-word RHP EM tail stays inside the FMA dispatcher"
)]
#[inline(always)]
fn rhp_tail32<M: Multiplier>(
    x: f64,
    dx: f64,
    y: f64,
    inv_n: f64,
    log_n: f64,
    n_ord: usize,
    m_terms: usize,
) -> (f64, f64, f64) {
    let mut eln = [0.0_f64; 36];
    eln[0] = 1.0;
    for k_idx in 1..=n_ord {
        let prev = eln.get(k_idx - 1).copied().unwrap_or(0.0);
        if let Some(slot) = eln.get_mut(k_idx) {
            *slot = (prev * log_n) / f64::from(u32::try_from(k_idx).unwrap_or(1));
        }
    }
    let inv_d = 1.0 / M::mul_add(dx, dx, y * y);
    let inv_zm1 = [dx * inv_d, -y * inv_d];
    let mut ik = inv_zm1;
    for k_idx in 1..=n_ord {
        ik = M::complex_product(
            [ik[0] + eln.get(k_idx).copied().unwrap_or(0.0), ik[1]],
            inv_zm1,
        );
    }
    let bnd_re = (0.5 * inv_n) * eln.get(n_ord).copied().unwrap_or(0.0);
    let (mut tail_re, mut tail_im) = (ik[0] + bnd_re, ik[1]);
    let mut tail_env = ik[0].abs() + ik[1].abs() + bnd_re.abs();

    let mut poly = [[0.0_f64; 2]; 36];
    poly[0] = [x * inv_n, y * inv_n];
    poly[1] = [-inv_n, 0.0];
    let mut deg: usize = 1;
    for (m_idx, &[b_hi, _]) in Tables::ZETA_DERIV_BERNOULLI
        .iter()
        .take(m_terms)
        .enumerate()
    {
        if m_idx > 0 {
            for add in [2 * m_idx - 1, 2 * m_idx] {
                let sh = [
                    (x + f64::from(u32::try_from(add).unwrap_or(0))) * inv_n,
                    y * inv_n,
                ];
                let next_deg = (deg + 1).min(n_ord);
                for idx in (1..=next_deg).rev() {
                    let prev = poly.get(idx - 1).copied().unwrap_or_default();
                    let pr = M::complex_product(poly.get(idx).copied().unwrap_or_default(), sh);
                    if let Some(slot) = poly.get_mut(idx) {
                        *slot = [
                            M::mul_add(-inv_n, prev[0], pr[0]),
                            M::mul_add(-inv_n, prev[1], pr[1]),
                        ];
                    }
                }
                poly[0] = M::complex_product(poly[0], sh);
                deg = next_deg;
            }
        }
        let (mut cr, mut ci, mut cenv) = (0.0_f64, 0.0_f64, 0.0_f64);
        for r_idx in 0..=n_ord.min(deg) {
            let p = poly.get(r_idx).copied().unwrap_or_default();
            let ek = eln.get(n_ord - r_idx).copied().unwrap_or(0.0);
            let (tr, ti) = (p[0] * ek, p[1] * ek);
            cr += tr;
            ci += ti;
            cenv += tr.abs() + ti.abs();
        }
        let b_sc = b_hi * inv_n;
        tail_re = M::mul_add(b_sc, cr, tail_re);
        tail_im = M::mul_add(b_sc, ci, tail_im);
        tail_env = M::mul_add(b_sc.abs(), cenv, tail_env);
    }
    (tail_re, tail_im, tail_env)
}

/// Single-word binary64 Saddle-Radius Cauchy for `Complex<f32>` ($|x| < 64$,
/// $0 < y < 64$, $1 \le n \le 35$, gated by `ComplexZetaDeriv::cauchy_gates_pass`).
#[derive(Clone, Copy, Debug)]
struct CauchyFast32;

impl Kernel for CauchyFast32 {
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
        let (rad, m_nodes, subtract_pole) =
            ComplexZetaDeriv::saddle_radius_and_nodes::<M>(x, y, order, 54.0);
        if y + rad > 96.0 || (1.0 - x + rad) > 114.0 || m_nodes > 400 {
            return None;
        }
        let m_f64 = f64::from(u32::try_from(m_nodes).unwrap_or(1));
        let inv_m = 1.0 / m_f64;
        let [(s1, s1l), (c1, c1l)] = Angle::half_turns::<M>(2.0 * inv_m).sine_cosine::<M>();
        let step_th = [c1 + c1l, s1 + s1l];
        let [(sr, srl), (cr, crl)] =
            Angle::half_turns::<M>((2.0 * f64::from(u32::try_from(n_ord).unwrap_or(0))) * inv_m)
                .sine_cosine::<M>();
        let rot_step = [cr + crl, -(sr + srl)];

        let (mut cur_th, mut cur_rot) = ([1.0_f64, 0.0_f64], [1.0_f64, 0.0_f64]);
        let (mut acc_re, mut acc_im) = (0.0_f64, 0.0_f64);
        let (mut h_max, mut c_max) = (0.0_f64, 1.0_f64);
        for idx in 0..m_nodes {
            if idx > 0 {
                cur_th = M::complex_product(cur_th, step_th);
                cur_rot = M::complex_product(cur_rot, rot_step);
            }
            let wx = M::mul_add(rad, cur_th[0], x);
            let wy = M::mul_add(rad, cur_th[1], y);
            let (z_val, chi_mag) = zeta_minus_one_f32::<M>(wx, wy);
            if !z_val[0].is_finite() || !z_val[1].is_finite() {
                return None;
            }
            if let Some(mag) = chi_mag
                && mag > c_max
            {
                c_max = mag;
            }
            let h_val = if subtract_pole {
                let dx = wx - 1.0;
                let inv_d = 1.0 / M::mul_add(dx, dx, wy * wy);
                [
                    M::mul_add(-dx, inv_d, z_val[0]),
                    M::mul_add(wy, inv_d, z_val[1]),
                ]
            } else {
                z_val
            };
            let node_mag = ZetaDeriv::hypot_f64::<M>(h_val[0], h_val[1]) * 1.000_01;
            if node_mag > h_max {
                h_max = node_mag;
            }
            let prod = M::complex_product(h_val, cur_rot);
            acc_re += prod[0];
            acc_im += prod[1];
        }
        let fac = Tables::ZETA_DERIV_FACTORIALS
            .get(n_ord)
            .copied()
            .unwrap_or([0.0; 2])[0];
        let scale = (fac * inv_m) / ZetaDeriv::sw_pow(rad, order);
        let (re, im, log2_pole) = if subtract_pole {
            let dx = x - 1.0;
            let inv_d = 1.0 / M::mul_add(dx, dx, y * y);
            let pole_b = M::complex_power([dx * inv_d, -y * inv_d], order + 1);
            let p_sc = if order & 1 != 0 { -fac } else { fac };
            let pmag = ZetaDeriv::hypot_f64::<M>(p_sc * pole_b[0], p_sc * pole_b[1]) * 1.000_01;
            (
                M::mul_add(p_sc, pole_b[0], acc_re * scale),
                M::mul_add(p_sc, pole_b[1], acc_im * scale),
                Some(ComplexZetaDeriv::log2_f64_pos::<M>(pmag)),
            )
        } else {
            (acc_re * scale, acc_im * scale, None)
        };
        let s_max = re.abs().max(im.abs());
        let state = CauchyGateState {
            x,
            y,
            order,
            rad,
            m_f64,
            subtract_pole,
            log2_fac: ComplexZetaDeriv::log2_f64_pos::<M>(fac.abs()),
            log2_h: if h_max > 0.0 {
                ComplexZetaDeriv::log2_f64_pos::<M>(h_max)
            } else {
                f64::NEG_INFINITY
            },
            log2_h3: ComplexZetaDeriv::log2_f64_pos::<M>(h_max + 3.0),
            log2_c: ComplexZetaDeriv::log2_f64_pos::<M>(c_max.max(1.0)),
            log2_s: if s_max > 0.0 {
                ComplexZetaDeriv::log2_f64_pos::<M>(s_max)
            } else {
                f64::NEG_INFINITY
            },
            log2_pole,
        };
        if !ComplexZetaDeriv::cauchy_gates_pass::<M>(FAST_F32_GATE, state) {
            return None;
        }
        (re.is_finite() && im.is_finite()).then_some(Complex { re, im })
    }
}

/// Single-word binary64 $\zeta(w) - 1$ ($|R| \le 2^{-49}$) for $-114 \le w_{x} \le 114$, $|w_{y}| \le 96$.
/// Also returns $|\chi(w)|$ on reflected nodes for the node-remainder gate.
#[expect(
    clippy::inline_always,
    reason = "Inner Cauchy integrand stays inside FMA-enabled dispatcher"
)]
#[inline(always)]
fn zeta_minus_one_f32<M: Multiplier>(wx: f64, wy: f64) -> ([f64; 2], Option<f64>) {
    let neg_im = wy < 0.0;
    let wy_pos = wy.abs();
    let reflect = wx < 0.5;
    let ex = if reflect { 1.0 - wx } else { wx };
    let (cutoff, m_terms): (usize, usize) = if ex >= 24.0 {
        (if ex >= 40.0 { 5 } else { 11 }, 0)
    } else if wy_pos <= 16.0 {
        (20, 10)
    } else if wy_pos <= 32.0 {
        (28, 12)
    } else if wy_pos <= 64.0 {
        (44, 14)
    } else {
        (60, 14)
    };
    // Composite factors of idx < 60 satisfy p_fac, q_fac <= 29.
    let mut pows = [[0.0_f64; 2]; 30];
    pows[1] = [1.0, 0.0];
    let (mut sr, mut si) = (0.0_f64, 0.0_f64);
    for idx in 2..cutoff {
        #[expect(clippy::indexing_slicing, reason = "idx < cutoff <= 60")]
        let lk = Tables::ZETA_DERIV_LOGS[idx][0];
        let (p_fac, q_fac) = Tables::ZETA_DERIV_FACTOR_PAIR
            .get(idx)
            .copied()
            .unwrap_or((0, 0));
        let base = if p_fac == 0 {
            let mag = Power::exponential_wide::<M>(-ex * lk, 0.0);
            let [(sh, sl), (ch, cl)] = Angle::radians::<M>(wy_pos * lk).sine_cosine::<M>();
            [mag * (ch + cl), -mag * (sh + sl)]
        } else {
            M::complex_product(
                pows.get(usize::from(p_fac)).copied().unwrap_or_default(),
                pows.get(usize::from(q_fac)).copied().unwrap_or_default(),
            )
        };
        if let Some(slot) = pows.get_mut(idx) {
            *slot = base;
        }
        sr += base[0];
        si += base[1];
    }
    if m_terms != 0 {
        let cut_f = f64::from(u32::try_from(cutoff).unwrap_or(1));
        #[expect(clippy::indexing_slicing, reason = "cutoff is at most 60")]
        let log_n = Tables::ZETA_DERIV_LOGS[cutoff][0];
        let mag_n = Power::exponential_wide::<M>(-(ex - 1.0) * log_n, 0.0);
        let [(sn, snl), (cn, cnl)] = Angle::radians::<M>(wy_pos * log_n).sine_cosine::<M>();
        let n_top = [mag_n * (cn + cnl), -mag_n * (sn + snl)];
        let dx = ex - 1.0;
        let inv_d = 1.0 / M::mul_add(dx, dx, wy_pos * wy_pos);
        let integ = M::complex_product(n_top, [dx * inv_d, -wy_pos * inv_d]);
        let inv_n = 1.0 / cut_f;
        let n_bnd = [n_top[0] * inv_n, n_top[1] * inv_n];
        sr += M::mul_add(0.5, n_bnd[0], integ[0]);
        si += M::mul_add(0.5, n_bnd[1], integ[1]);

        let mut term = M::complex_product([ex * inv_n, wy_pos * inv_n], n_bnd);
        for (m_idx, &[b_hi, _]) in Tables::ZETA_DERIV_BERNOULLI
            .iter()
            .take(m_terms)
            .enumerate()
        {
            if m_idx > 0 {
                for add in [2 * m_idx - 1, 2 * m_idx] {
                    let f = [
                        (ex + f64::from(u32::try_from(add).unwrap_or(0))) * inv_n,
                        wy_pos * inv_n,
                    ];
                    term = M::complex_product(term, f);
                }
            }
            sr = M::mul_add(b_hi, term[0], sr);
            si = M::mul_add(b_hi, term[1], si);
        }
    }
    let (res, chi_mag) = if reflect {
        let chi = chi_f32::<M>(wx, wy_pos);
        let mag = ZetaDeriv::hypot_f64::<M>(chi[0], chi[1]) * 1.000_01;
        let pr = M::complex_product(chi, [1.0 + sr, -si]);
        ([pr[0] - 1.0, pr[1]], Some(mag))
    } else {
        ([sr, si], None)
    };
    if neg_im {
        ([res[0], -res[1]], chi_mag)
    } else {
        (res, chi_mag)
    }
}

/// Single-word binary64 $\chi(w) = H_{-}(w)(1 - e^{i\pi w})$ for $-114 \le w_{x} < 1/2$, $0 \le w_{y} \le 96$.
#[expect(
    clippy::inline_always,
    reason = "Inner Cauchy reflection stays inside FMA-enabled dispatcher"
)]
#[inline(always)]
fn chi_f32<M: Multiplier>(wx: f64, wy: f64) -> [f64; 2] {
    let (wr, wi) = (1.0 - wx, -wy);
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "shifts is in 0..=12 when wr > 0.5"
    )]
    let shifts = if wr < 12.0 && wy < 32.0 {
        Rounding::ceil(12.0 - wr).max(0.0) as usize
    } else {
        0
    };
    let ur = wr + f64::from(u32::try_from(shifts).unwrap_or(0));
    let n2 = M::mul_add(ur, ur, wi * wi);
    let (lh, ll) = Reduction::new::<M, NATURAL_LOGARITHM>(n2.to_bits()).extended::<M>(-0.0);
    let (ah, al) = Bearing::extended::<M>(wi.abs(), ur);
    let ang = ah + al;
    let inv_norm2 = 1.0 / n2;
    let inv_u = [ur * inv_norm2, -wi * inv_norm2];
    let inv_u2 = M::complex_square(inv_u);
    let lead = M::complex_product(
        [ur - 0.5, wi],
        [f64::midpoint(lh, ll), if wi < 0.0 { -ang } else { ang }],
    );
    let mut lg_r = (lead[0] - ur) + Tables::LOG_ROOT_TWO_PI[0];
    let mut lg_i = lead[1] - wi;
    let mut up = inv_u;
    for (m_idx, &[b_hi, _]) in Tables::ZETA_DERIV_BERNOULLI_DIGAMMA
        .iter()
        .take(6)
        .enumerate()
    {
        let c = b_hi / f64::from(u32::try_from(2 * m_idx + 1).unwrap_or(1));
        lg_r = M::mul_add(c, up[0], lg_r);
        lg_i = M::mul_add(c, up[1], lg_i);
        up = M::complex_product(up, inv_u2);
    }
    let re_ln = M::mul_add(
        wy,
        Tables::HALF_PI[0],
        M::mul_add(wx - 1.0, Tables::LOG_TWO_PI[0], lg_r),
    );
    let im_ln = M::mul_add(
        wr,
        Tables::HALF_PI[0],
        M::mul_add(wy, Tables::LOG_TWO_PI[0], lg_i),
    );
    let mag = Power::exponential_wide::<M>(re_ln, 0.0);
    let [(sh, sl), (ch, cl)] = Angle::radians::<M>(im_ln).sine_cosine::<M>();
    let mut hm = [mag * (ch + cl), mag * (sh + sl)];
    if shifts > 0 {
        let mut denom = [1.0_f64, 0.0_f64];
        for j_idx in 0..shifts {
            denom = M::complex_product(
                denom,
                [wr + f64::from(u32::try_from(j_idx).unwrap_or(0)), wi],
            );
        }
        let inv_dn = 1.0 / M::mul_add(denom[0], denom[0], denom[1] * denom[1]);
        hm = M::complex_product(hm, [denom[0] * inv_dn, -denom[1] * inv_dn]);
    }
    if wy >= 16.0 {
        return hm;
    }
    let dec = Power::exponential_wide::<M>(-wy * Tables::PI[0], 0.0);
    let [(sx, sxl), (cx, cxl)] = Angle::half_turns::<M>(wx).sine_cosine::<M>();
    M::complex_product(hm, [M::mul_add(-dec, cx + cxl, 1.0), -dec * (sx + sxl)])
}
