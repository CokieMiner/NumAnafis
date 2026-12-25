//! Saddle-Radius Cauchy integration for complex $\zeta^{(n)}(z)$
//! ($1 \le n \le 600$, $-270 < x < 23.5 + 0.7n$, $0 < y \le 2^{28}$).
//!
//! Ordered top-down by execution:
//! 1. `CauchyCold`: selects the saddle radius $R$ and
//!    certified node count $M$, integrates $h(w) = \zeta(w) - 1/(w - 1)$ at
//!    106-bit double-word roots of unity and nodes, scales by $n! / (M R^{n})$,
//!    and adds the pole $(-1)^{n} n! / (z - 1)^{n + 1}$.
//! 2. `ZetaMinusOneWide`, `ZetaDirichletFixed`, `zeta_em_dw`, and
//!    `chi_wide_any`: inner evaluators.
//! 3. Shared Cauchy gate and saddle-radius helpers (`saddle_radius_and_nodes`,
//!    `cauchy_gates_pass`, `log2_f64_pos`, `log2_wide_abs`).
//!
//! The proof is in `complex_zeta_deriv_cauchy.md`.

use crate::types::Complex;

use super::{
    Binary, ComplexZetaDeriv, FixedPower, HMinus, Kernel, Multiplier, NATURAL_LOGARITHM, Power,
    Reduction, Rounding, Tables, ValueMinusOneWide, Wide, ZetaDeriv,
};

/// Complex `(NaN, NaN)` sentinel.
const NAN_COMPLEX: Complex<f64> = Complex {
    re: f64::NAN,
    im: f64::NAN,
};

/// Precision-tier configuration for the four Cauchy acceptance gates.
#[derive(Clone, Copy, Debug)]
pub struct CauchyGate {
    /// Padding added to $d_{1} + R$ to form $U_{\max}$.
    pub u_pad: f64,
    /// Exponent shift for the $\chi$-phase remainder ($-95$ or $-52$).
    pub phase_shift: i64,
    /// Exponent shift for the arithmetic remainder floor ($-90$, $-89$, or $-47$).
    pub floor_shift: i64,
    /// EM value remainder exponent ($-84.0$ or $-49.0$).
    pub em_bits: f64,
    /// Saddle/pole gate margin ($+16.0$ or $+12.0$).
    pub saddle_bits: f64,
    /// Node-remainder and alias gate margin ($-62.0$ or $-35.0$).
    pub rem_bits: f64,
}

/// Measured node and result magnitudes passed to `ComplexZetaDeriv::cauchy_gates_pass`.
#[derive(Clone, Copy, Debug)]
pub struct CauchyGateState {
    pub x: f64,
    pub y: f64,
    pub order: u64,
    pub rad: f64,
    pub m_f64: f64,
    pub subtract_pole: bool,
    pub log2_fac: f64,
    pub log2_h: f64,
    pub log2_h3: f64,
    pub log2_c: f64,
    pub log2_s: f64,
    pub log2_pole: Option<f64>,
}

/// Cold `Wide` Cauchy gate configuration (`complex_zeta_deriv_cauchy.md`).
const COLD_GATE: CauchyGate = CauchyGate {
    u_pad: 12.0,
    phase_shift: -95,
    floor_shift: -90,
    em_bits: -84.0,
    saddle_bits: 16.0,
    rem_bits: -62.0,
};

/// Evaluate $\zeta^{(n)}(x + iy)$ for $1 \le n \le 600$, $y > 0$ via
/// Saddle-Radius Cauchy integration of $h(w) = \zeta(w) - 1/(w - 1)$
/// (pole subtracted inside $2R$ only). Returns `(NaN, NaN)` when any
/// of the four acceptance gates of `complex_zeta_deriv_cauchy.md` fails.
#[derive(Clone, Copy, Debug)]
pub struct CauchyCold;

impl Kernel for CauchyCold {
    type First = f64;
    type Second = f64;
    type Third = u64;
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, order: u64) -> Complex<f64> {
        let zero = Wide::new((0.0, 0.0), 0);
        let n_ord = usize::try_from(order).unwrap_or(0);
        let (rad, m_nodes, subtract_pole) =
            ComplexZetaDeriv::saddle_radius_and_nodes::<M>(x, y, order, 85.0);

        let mut acc_re = zero;
        let mut acc_im = zero;
        let mut h_max = zero;
        let mut c_max = Wide::new((1.0, 0.0), 0);
        let m_f64 = f64::from(u32::try_from(m_nodes).unwrap_or(1));
        let inv_m_f64 = 1.0 / m_f64;
        let inv_nodes = Wide::new((1.0, 0.0), 0).over::<M>(Wide::new((m_f64, 0.0), 0));
        let rad_w = Wide::new((rad, 0.0), 0);
        let x_w = Wide::new((x, 0.0), 0);
        let xm1_w = Wide::new(x.two_sum(-1.0), 0);
        let y_w = Wide::new((y, 0.0), 0);

        for idx in 0..m_nodes {
            let idx_f = f64::from(u32::try_from(idx).unwrap_or(0));
            let turn = M::double_divide((2.0 * idx_f, 0.0), (m_f64, 0.0), inv_m_f64);
            let (cos_th, sin_th) = ComplexZetaDeriv::unit_half_turn_wide::<M>(turn);
            let wx = x_w.plus(cos_th.times::<M>(rad_w));
            let wy = y_w.plus(sin_th.times::<M>(rad_w));

            let ([z_re, z_im], chi_mag) =
                ZetaMinusOneWide::evaluate_cold(wx.pair(0), wy.pair(0), ());
            if !z_re.high().is_finite() || !z_im.high().is_finite() {
                return NAN_COMPLEX;
            }
            if let Some(mag) = chi_mag
                && wide_larger(mag, c_max)
            {
                c_max = mag;
            }
            let h_val = if subtract_pole {
                let dx = xm1_w.plus(cos_th.times::<M>(rad_w));
                let [p_re, p_im] = Wide::complex_reciprocal::<M>(dx, wy);
                [z_re.plus(p_re.negated()), z_im.plus(p_im.negated())]
            } else {
                [z_re, z_im]
            };
            let node_hypot = ComplexZetaDeriv::wide_hypot::<M>(h_val[0], h_val[1]);
            if wide_larger(node_hypot, h_max) {
                h_max = node_hypot;
            }

            let rot_idx = f64::from(u32::try_from((idx * n_ord) % m_nodes).unwrap_or(0));
            let rot_turn = M::double_divide((2.0 * rot_idx, 0.0), (m_f64, 0.0), inv_m_f64);
            let (r_cos, r_sin) = ComplexZetaDeriv::unit_half_turn_wide::<M>(rot_turn);
            let [t_re, t_im] = Wide::complex_product::<M>(h_val, [r_cos, r_sin.negated()]);
            acc_re = acc_re.plus(t_re);
            acc_im = acc_im.plus(t_im);
        }

        let fac = ZetaDeriv::factorial_wide::<M>(order);
        let rad_n = Wide::new((rad, 0.0), 0).power::<M>(order);
        let scale = fac.times::<M>(inv_nodes).over::<M>(rad_n);
        let h_re = acc_re.times::<M>(scale);
        let h_im = acc_im.times::<M>(scale);
        let (tot_re, tot_im, log2_pole) = if subtract_pole {
            let [pole_re, pole_im] =
                ComplexZetaDeriv::pole_term_wide::<M>(x.two_sum(-1.0), y, order, fac);
            let mag = ComplexZetaDeriv::wide_hypot::<M>(pole_re, pole_im);
            (
                pole_re.plus(h_re),
                pole_im.plus(h_im),
                Some(ComplexZetaDeriv::log2_wide_abs::<M>(mag)),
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
            log2_fac: ComplexZetaDeriv::log2_wide_abs::<M>(fac),
            log2_h: ComplexZetaDeriv::log2_wide_abs::<M>(h_max),
            log2_h3: ComplexZetaDeriv::log2_wide_abs::<M>(h_max.plus(Wide::new((3.0, 0.0), 0))),
            log2_c: ComplexZetaDeriv::log2_wide_abs::<M>(c_max),
            log2_s: ComplexZetaDeriv::log2_wide_abs::<M>(tot_re)
                .max(ComplexZetaDeriv::log2_wide_abs::<M>(tot_im)),
            log2_pole,
        };
        if !ComplexZetaDeriv::cauchy_gates_pass::<M>(COLD_GATE, state) {
            return NAN_COMPLEX;
        }
        Complex {
            re: tot_re.round(),
            im: tot_im.round(),
        }
    }
}

/// High-precision internal $\zeta((x_{h} + x_{l}) + i(y_{h} + y_{l})) - 1$ in `[Wide; 2]`
/// ($> 84$ bits across the entire Cauchy domain), evaluated non-recursively inside
/// a cold FMA-enabled dispatcher. Also returns $|\chi(w)|$ on reflected nodes.
#[derive(Clone, Copy, Debug)]
struct ZetaMinusOneWide;

impl Kernel for ZetaMinusOneWide {
    type First = (f64, f64);
    type Second = (f64, f64);
    type Third = ();
    type Output = ([Wide; 2], Option<Wide>);

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(wx: (f64, f64), wy: (f64, f64), (): ()) -> ([Wide; 2], Option<Wide>) {
        let neg_im = wy.0 < 0.0 || (wy.0 == 0.0 && wy.1 < 0.0);
        let wy_pos = if neg_im { (-wy.0, -wy.1) } else { wy };
        let reflect = wx.0 < 0.5;
        let ex = if reflect {
            let (rh, re) = 1.0_f64.two_sum(-wx.0);
            rh.two_sum(re - wx.1)
        } else {
            wx
        };

        // Evaluate zeta(ex + i*wy_pos) - 1 on Re >= 1/2, Im >= 0.
        let rhp = if ex.0 >= 24.0 {
            if ex.0 >= 115.0 {
                [Wide::new((0.0, 0.0), 0); 2]
            } else {
                let limit: usize = if ex.0 >= 60.0 {
                    4
                } else if ex.0 >= 40.0 {
                    8
                } else if ex.0 >= 30.0 {
                    16
                } else {
                    26
                };
                let mut sum_re = Wide::new((0.0, 0.0), 0);
                let mut sum_im = Wide::new((0.0, 0.0), 0);
                for idx in 2..=limit {
                    let log_k: (f64, f64) = Tables::ZETA_DERIV_LOGS
                        .get(idx)
                        .copied()
                        .unwrap_or([0.0, 0.0])
                        .into();
                    let (eh, el) = M::double_product_norm((-ex.0, -ex.1), log_k);
                    let mag = ZetaDeriv::exp_wide::<M>(eh, el);
                    if wy_pos.0 == 0.0 && wy_pos.1 == 0.0 {
                        sum_re = sum_re.plus(mag);
                    } else {
                        let [ph_re, ph_im] =
                            ComplexZetaDeriv::unit_phase_wide::<M>(idx, log_k, wy_pos);
                        sum_re = sum_re.plus(mag.times::<M>(ph_re));
                        sum_im = sum_im.plus(mag.times::<M>(ph_im));
                    }
                }
                [sum_re, sum_im]
            }
        } else if wy_pos.0 <= 256.0 {
            zeta_em_dw::<M>(ex, wy_pos)
        } else if ex.0 >= 14.0 {
            ZetaDirichletFixed::evaluate_cold(ex, wy_pos, ())
        } else {
            ValueMinusOneWide::evaluate_cold(ex, wy_pos, ())
        };

        let (res, chi_mag) = if reflect {
            let z_ref = [rhp[0].plus(Wide::new((1.0, 0.0), 0)), rhp[1].negated()];
            let [chi_re, chi_im] = chi_wide_any::<M>(wx, wy_pos);
            let chi_mag = ComplexZetaDeriv::wide_hypot::<M>(chi_re, chi_im);
            let [prod_re, prod_im] = Wide::complex_product::<M>([chi_re, chi_im], z_ref);
            (
                [prod_re.plus(Wide::new((-1.0, 0.0), 0)), prod_im],
                Some(chi_mag),
            )
        } else {
            (rhp, None)
        };
        if neg_im {
            ([res[0], res[1].negated()], chi_mag)
        } else {
            (res, chi_mag)
        }
    }
}

/// Outlined `FixedPower` Dirichlet sum for $\zeta(w) - 1$ on $14 \le w_{x} < 24$,
/// $w_{y} > 256$, keeping `FixedPower` off `ZetaMinusOneWide`'s stack frame.
#[derive(Clone, Copy, Debug)]
struct ZetaDirichletFixed;

impl Kernel for ZetaDirichletFixed {
    type First = (f64, f64);
    type Second = (f64, f64);
    type Third = ();
    type Output = [Wide; 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(wx: (f64, f64), wy: (f64, f64), (): ()) -> [Wide; 2] {
        let limit: usize = if wx.0 >= 20.0 {
            45
        } else if wx.0 >= 16.0 {
            104
        } else {
            190
        };
        let mut sum_re = Wide::new((0.0, 0.0), 0);
        let mut sum_im = Wide::new((0.0, 0.0), 0);
        for idx in 2..=limit {
            let kf = f64::from(u32::try_from(idx).unwrap_or(2));
            let mut power = FixedPower::new();
            power.base((kf, 0.0), (0.0, 0.0), 0, &[(-wx.0, -wy.0), (-wx.1, -wy.1)]);
            let [tr, ti] = ComplexZetaDeriv::finish_fixed_wide::<M>(&power);
            sum_re = sum_re.plus(tr);
            sum_im = sum_im.plus(ti);
        }
        [sum_re, sum_im]
    }
}

/// Certified double-word Euler–Maclaurin (DLMF 25.2.9) for $\zeta(w) - 1$ on
/// $1/2 \le \operatorname{Re} w < 24$, $0 \le \operatorname{Im} w \le 256$ ($|R| \le 2^{-84}$).
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn zeta_em_dw<M: Multiplier>(wx: (f64, f64), wy: (f64, f64)) -> [Wide; 2] {
    let (cutoff, m_terms): (usize, usize) = if wy.0 <= 16.0 {
        (28, 16)
    } else if wy.0 <= 32.0 {
        (40, 18)
    } else if wy.0 <= 64.0 {
        (60, 20)
    } else if wy.0 <= 128.0 {
        (96, 22)
    } else {
        (160, 24)
    };
    let mut sum_re = Wide::new((0.0, 0.0), 0);
    let mut sum_im = Wide::new((0.0, 0.0), 0);
    let is_real = wy.0 == 0.0 && wy.1 == 0.0;
    for idx in 2..cutoff {
        #[expect(clippy::indexing_slicing, reason = "idx < cutoff <= 160")]
        let log_k: (f64, f64) = Tables::ZETA_DERIV_LOGS[idx].into();
        let (eh, el) = M::double_product_norm((-wx.0, -wx.1), log_k);
        let mag = ZetaDeriv::exp_wide::<M>(eh, el);
        if is_real {
            sum_re = sum_re.plus(mag);
        } else {
            let [ph_re, ph_im] = ComplexZetaDeriv::unit_phase_wide::<M>(idx, log_k, wy);
            sum_re = sum_re.plus(mag.times::<M>(ph_re));
            sum_im = sum_im.plus(mag.times::<M>(ph_im));
        }
    }

    let cut_f = f64::from(u32::try_from(cutoff).unwrap_or(1));
    #[expect(
        clippy::indexing_slicing,
        reason = "all Euler–Maclaurin cutoffs are at most 160"
    )]
    let log_n: (f64, f64) = Tables::ZETA_DERIV_LOGS[cutoff].into();
    let (eh, el) = M::double_product_norm((-wx.0, -wx.1), log_n);
    let mag_n = ZetaDeriv::exp_wide::<M>(eh, el);
    let n_neg_s = if is_real {
        [mag_n, Wide::new((0.0, 0.0), 0)]
    } else {
        let [ph_re, ph_im] = ComplexZetaDeriv::unit_phase_wide::<M>(cutoff, log_n, wy);
        [mag_n.times::<M>(ph_re), mag_n.times::<M>(ph_im)]
    };

    // Integral N^{1 - s} / (s - 1) and boundary +0.5 * N^{-s}.
    let n_1ms = [
        n_neg_s[0].times::<M>(Wide::new((cut_f, 0.0), 0)),
        n_neg_s[1].times::<M>(Wide::new((cut_f, 0.0), 0)),
    ];
    let (xm1_h, xm1_e) = wx.0.two_sum(-1.0);
    let inv_sm1 =
        Wide::complex_reciprocal::<M>(Wide::new(xm1_h.two_sum(xm1_e + wx.1), 0), Wide::new(wy, 0));
    let [int_re, int_im] = Wide::complex_product::<M>(n_1ms, inv_sm1);
    sum_re = sum_re.plus(int_re).plus(n_neg_s[0].scale(-1));
    sum_im = sum_im.plus(int_im).plus(n_neg_s[1].scale(-1));

    // Bernoulli terms: sum_{m=1}^{m_terms} (B_{2m}/(2m)!) * (s)_{2m-1} * N^{1 - 2m - s}.
    let inv_n2 = Wide::new((1.0, 0.0), 0).over::<M>(Wide::new((cut_f * cut_f, 0.0), 0));
    let mut term = Wide::complex_product::<M>(
        [n_1ms[0].times::<M>(inv_n2), n_1ms[1].times::<M>(inv_n2)],
        [Wide::new(wx, 0), Wide::new(wy, 0)],
    );
    for (m_idx, &b_row) in Tables::ZETA_DERIV_BERNOULLI
        .iter()
        .take(m_terms)
        .enumerate()
    {
        if m_idx > 0 {
            let a1 = f64::from(u32::try_from(2 * m_idx - 1).unwrap_or(0));
            let a2 = f64::from(u32::try_from(2 * m_idx).unwrap_or(0));
            let (s1h, s1e) = wx.0.two_sum(a1);
            let (s2h, s2e) = wx.0.two_sum(a2);
            let f1 = [Wide::new(s1h.two_sum(s1e + wx.1), 0), Wide::new(wy, 0)];
            let f2 = [Wide::new(s2h.two_sum(s2e + wx.1), 0), Wide::new(wy, 0)];
            term = Wide::complex_product::<M>(Wide::complex_product::<M>(term, f1), f2);
            term = [term[0].times::<M>(inv_n2), term[1].times::<M>(inv_n2)];
        }
        let b_w = Wide::new(b_row.into(), 0);
        sum_re = sum_re.plus(term[0].times::<M>(b_w));
        sum_im = sum_im.plus(term[1].times::<M>(b_w));
    }
    [sum_re, sum_im]
}

/// Reflection factor $\chi(w) = 2^{w}\pi^{w - 1}\sin(\pi w/2)\Gamma(1 - w)$ for
/// double-word $w = (w_{x}, w_{y})$ with $w_{x} < 1/2, w_{y} \ge 0$.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn chi_wide_any<M: Multiplier>(wx: (f64, f64), wy: (f64, f64)) -> [Wide; 2] {
    if wy.0 >= 24.0 {
        return HMinus::evaluate_cold(wx, wy, ());
    }
    let (w_re_h, w_re_e) = 1.0_f64.two_sum(-wx.0);
    let w_re = w_re_h.two_sum(w_re_e - wx.1);
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "shifts is in 0..=12 when w_re.0 >= 0.5"
    )]
    let shifts = if w_re.0 < 12.5 {
        Rounding::ceil(12.5 - w_re.0).max(0.0) as usize
    } else {
        0
    };
    let (sh_hi, sh_err) = w_re
        .0
        .two_sum(f64::from(u32::try_from(shifts).unwrap_or(0)));
    let shifted_re = sh_hi.two_sum(sh_err + w_re.1);
    let [(mu_re, mu_re_lo), (mu_im, mu_im_lo)] =
        ComplexZetaDeriv::gamma_correction_dw::<M>(shifted_re, wy);

    let (ln_abs, arg_u) = ComplexZetaDeriv::complex_ln_dw_wide::<M>(shifted_re, (-wy.0, -wy.1));
    let umh = (shifted_re.0 - 0.5).two_sum(shifted_re.1);
    let p_re = f64::double_sum(
        M::double_product_norm(umh, ln_abs),
        M::double_product_norm(wy, arg_u),
    );
    let p_im = f64::double_sum(
        M::double_product_norm(umh, arg_u),
        M::double_product_norm((-wy.0, -wy.1), ln_abs),
    );
    let l2p: (f64, f64) = Tables::LOG_TWO_PI.into();
    let lg_re = f64::double_sum(
        f64::double_sum(p_re, (-shifted_re.0, -shifted_re.1)),
        f64::double_sum((0.5 * l2p.0, 0.5 * l2p.1), (mu_re, mu_re_lo)),
    );
    let lg_im = f64::double_sum(f64::double_sum(p_im, wy), (mu_im, mu_im_lo));

    let (zm1_h, zm1_e) = wx.0.two_sum(-1.0);
    let zm1 = zm1_h.two_sum(zm1_e + wx.1);
    let raw_re = f64::double_sum(
        lg_re,
        f64::double_sum(M::double_product_norm(zm1, l2p), Tables::LN_2.into()),
    );
    let raw_im = f64::double_sum(lg_im, M::double_product_norm(wy, l2p));
    let exp_re = raw_re.0.two_sum(raw_re.1);
    let exp_im = raw_im.0.two_sum(raw_im.1);
    let mag = ZetaDeriv::exp_wide::<M>(exp_re.0, exp_re.1);
    let im_turns = M::double_product_norm(exp_im, Tables::INV_PI.into());
    let (cos_e, sin_e) = ComplexZetaDeriv::unit_half_turn_wide::<M>(im_turns);
    let mut val = [mag.times::<M>(cos_e), mag.times::<M>(sin_e)];

    if shifts > 0 {
        let mut denom = [Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
        let neg_wy = Wide::new((-wy.0, -wy.1), 0);
        for step in 0..shifts {
            let (sh_h, sh_e) = w_re.0.two_sum(f64::from(u32::try_from(step).unwrap_or(0)));
            let fac = [Wide::new(sh_h.two_sum(sh_e + w_re.1), 0), neg_wy];
            denom = Wide::complex_product::<M>(denom, fac);
        }
        let inv_denom = Wide::complex_reciprocal::<M>(denom[0], denom[1]);
        val = Wide::complex_product::<M>(val, inv_denom);
    }

    let (cos_x, sin_x) = ComplexZetaDeriv::unit_half_turn_wide::<M>((0.5 * wx.0, 0.5 * wx.1));
    let py = M::double_product_norm(wy, Tables::HALF_PI.into());
    let ep = ZetaDeriv::exp_wide::<M>(py.0, py.1);
    let em = ZetaDeriv::exp_wide::<M>(-py.0, -py.1);
    let cosh_py = ep.plus(em).scale(-1);
    let sinh_py = if wy.0 < 0.25 {
        let t_w = Wide::new(py, 0);
        let t2 = t_w.times::<M>(t_w);
        let mut s_acc = t_w;
        let mut s_term = t_w;
        for step in 1_u32..=12 {
            let den_f = f64::from(2 * step * (2 * step + 1));
            s_term = s_term.times::<M>(t2).over::<M>(Wide::new((den_f, 0.0), 0));
            s_acc = s_acc.plus(s_term);
        }
        s_acc
    } else {
        ep.plus(em.negated()).scale(-1)
    };
    Wide::complex_product::<M>(val, [sin_x.times::<M>(cosh_py), cos_x.times::<M>(sinh_py)])
}

impl ComplexZetaDeriv {
    /// Saddle radius $R$ (nudged so $|w - 1| \ge 0.75$), certified node count $M$
    /// keeping Cauchy aliasing below $2^{-\text{alias bits}}$, and whether the pole lies within $2R$.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the caller's FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn saddle_radius_and_nodes<M: Multiplier>(
        x: f64,
        y: f64,
        order: u64,
        alias_bits: f64,
    ) -> (f64, usize, bool) {
        let n_ord = usize::try_from(order).unwrap_or(0);
        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        let inv_two_pi = Tables::INV_TWO_PI[0];
        let r_times_l = |r: f64| -> f64 {
            let arg = (ZetaDeriv::hypot_f64::<M>((1.0 - x + r).max(0.0), y) * inv_two_pi).max(1.8);
            r * approx_ln_pos::<M>(arg)
        };
        let mut lo = 0.75_f64;
        let mut hi = (2.0 * nf).max(1.5);
        let mut rad = if r_times_l(lo) >= nf {
            lo
        } else {
            for _ in 0..28 {
                let mid = f64::midpoint(lo, hi);
                if r_times_l(mid) < nf {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            f64::midpoint(lo, hi)
        };
        if x > 1.0 && rad < x - 0.5 {
            let r_dir = (nf * Tables::ZETA_DERIV_INV_LN_2).max(0.75);
            rad = (x - 0.5).min(r_dir);
        }
        let d1 = ZetaDeriv::hypot_f64::<M>(x - 1.0, y);
        if (rad - d1).abs() < 0.75 {
            rad = if rad >= d1 {
                d1 + 0.75
            } else {
                (d1 - 0.75).max(0.5)
            };
            if (rad - d1).abs() < 0.75 {
                rad = d1 + 0.75;
            }
        }
        let m_nodes = if M::mul_add(-2.0, rad, x) >= 2.0 {
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "rad + alias_bits + 5 is positive and bounded by 1000 for n <= 600"
            )]
            let needed = Rounding::ceil(rad + alias_bits + 5.0) as usize;
            needed.saturating_sub(n_ord).max((n_ord + 48).max(64))
        } else {
            let l2 = approx_ln_pos::<M>(
                (ZetaDeriv::hypot_f64::<M>(M::mul_add(2.0, rad, 1.0 - x).max(0.0), y) * inv_two_pi)
                    .max(2.0),
            );
            let bits_growth = (rad * (l2 + 2.2)) * Tables::ZETA_DERIV_INV_LN_2;
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "bits_growth + alias_bits is positive and bounded by 6000 for n <= 600"
            )]
            let needed = Rounding::ceil(bits_growth + alias_bits) as usize;
            let min_extra = if alias_bits < 60.0 { 32 } else { 56 };
            needed.saturating_sub(n_ord).max(n_ord + min_extra)
        };
        (rad, m_nodes, d1 <= 2.0 * rad)
    }

    /// Evaluate the four Cauchy acceptance gates of `complex_zeta_deriv_cauchy.md`
    /// for one precision tier (`COLD_GATE`, fast double-word, or fast binary32).
    #[expect(
        clippy::inline_always,
        clippy::neg_cmp_op_on_partial_ord,
        reason = "Incomparable (NaN) gate quantities must reject; stays in FMA dispatcher"
    )]
    #[inline(always)]
    pub fn cauchy_gates_pass<M: Multiplier>(cfg: CauchyGate, st: CauchyGateState) -> bool {
        let nf = f64::from(u32::try_from(st.order).unwrap_or(0));
        let d1 = ZetaDeriv::hypot_f64::<M>(st.x - 1.0, st.y);
        let log2_fact_nr = M::mul_add(-nf, Self::log2_f64_pos::<M>(st.rad), st.log2_fac);
        if st.log2_s == f64::NEG_INFINITY {
            return false;
        }
        if !(log2_fact_nr + st.log2_h + 4.0 <= st.log2_s + cfg.saddle_bits) {
            return false;
        }
        if let Some(log2_p) = st.log2_pole
            && !(log2_p + 4.0 <= st.log2_s + cfg.saddle_bits)
        {
            return false;
        }
        let u_max = d1 + st.rad + cfg.u_pad;
        let factor = u_max.scale(cfg.phase_shift) + 1.0_f64.scale(cfg.floor_shift);
        let term1 = cfg.em_bits + st.log2_c;
        let term2 = st.log2_h3 + Self::log2_f64_pos::<M>(factor);
        let log2_delta = log2_sum2::<M>(term1, term2);
        if !(log2_fact_nr + log2_delta + 4.0 <= st.log2_s + cfg.rem_bits) {
            return false;
        }
        if M::mul_add(-2.0, st.rad, st.x) < 2.0 {
            let two_r = 2.0 * st.rad;
            let big_w = ZetaDeriv::hypot_f64::<M>(st.x, st.y) + two_r;
            let mut log2_u2 = M::mul_add(2.0, Self::log2_f64_pos::<M>(big_w + 2.0), -3.0);
            if st.x < two_r {
                let big_d = d1 + two_r;
                let a_max = (1.0 - st.x) + two_r;
                let ln_ratio = (approx_ln_pos::<M>(big_d) - Tables::LOG_TWO_PI[0]).max(0.0);
                let lhp_chi = M::mul_add(
                    M::mul_add(a_max, ln_ratio, 2.62),
                    Tables::ZETA_DERIV_INV_LN_2,
                    Self::log2_f64_pos::<M>(f64::midpoint(big_d, 3.0)),
                );
                log2_u2 = log2_u2.max(log2_sum2::<M>(lhp_chi, 1.0));
            }
            if !st.subtract_pole {
                let denom = d1 - two_r;
                log2_u2 = if denom <= 0.0 {
                    f64::INFINITY
                } else {
                    log2_sum2::<M>(log2_u2, -Self::log2_f64_pos::<M>(denom))
                };
            }
            if !(log2_fact_nr + log2_u2 - (nf + st.m_f64) + 5.0 <= st.log2_s + cfg.rem_bits) {
                return false;
            }
        }
        true
    }

    /// $\log_{2} v$ for finite $v > 0$ via exponent and certified logarithm.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the caller's FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn log2_f64_pos<M: Multiplier>(v: f64) -> f64 {
        let e = v.exponent();
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "binary64 exponents convert to f64 exactly for gate logarithms"
        )]
        let ef = e as f64;
        M::mul_add(
            approx_ln_pos::<M>(v.scale(-e)),
            Tables::ZETA_DERIV_INV_LN_2,
            ef,
        )
    }

    /// $\log_{2}|v|$ for a `Wide` value ($-\infty$ for zero).
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the caller's FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn log2_wide_abs<M: Multiplier>(v: Wide) -> f64 {
        if v.high() == 0.0 {
            return f64::NEG_INFINITY;
        }
        let e = v.exponent();
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "Wide exponents encountered here convert to f64 well within gate slack"
        )]
        let ef = e as f64;
        M::mul_add(
            approx_ln_pos::<M>(v.size().scale(-e).round()),
            Tables::ZETA_DERIV_INV_LN_2,
            ef,
        )
    }
}

/// Binary64 $\ln v$ for $v > 0$ via the certified reduction (gate logarithms only).
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the caller's FMA-enabled dispatcher"
)]
#[inline(always)]
fn approx_ln_pos<M: Multiplier>(v: f64) -> f64 {
    let (hi, lo) = Reduction::new::<M, NATURAL_LOGARITHM>(v.to_bits()).extended::<M>(-0.0);
    hi + lo
}

/// $\log_{2}(2^{a} + 2^{b})$ in binary64.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the caller's FMA-enabled dispatcher"
)]
#[inline(always)]
fn log2_sum2<M: Multiplier>(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let hi = a.max(b);
    if !hi.is_finite() {
        return hi;
    }
    let diff = a.min(b) - hi;
    if diff < -60.0 {
        return hi;
    }
    let ratio = Power::exponential_wide::<M>(diff * Tables::LN_2[0], 0.0);
    hi + ComplexZetaDeriv::log2_f64_pos::<M>(1.0 + ratio)
}

/// Whether `Wide` magnitude `a` exceeds `b` (zero handled explicitly).
fn wide_larger(a: Wide, b: Wide) -> bool {
    if b.high() == 0.0 {
        return a.high() != 0.0;
    }
    if a.high() == 0.0 {
        return false;
    }
    a.exponent() > b.exponent() || (a.exponent() == b.exponent() && a.round() > b.round())
}
