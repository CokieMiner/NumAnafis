//! Arb evaluation kernels for real and complex $\zeta^{(n)}(z)$: pole disk,
//! high-$n$ peaks, reflection series, and Saddle-Radius Cauchy integration.

use core::f64::consts::{LN_2, TAU};

use rug::{Complex as Mpc, Float};

use super::{Ball, Disc, ZetaDerivRef};

/// Arb evaluators for real and complex $\zeta^{(n)}(z)$.
#[derive(Clone, Copy, Debug)]
pub struct ZetaDerivArb;

impl ZetaDerivArb {
    /// General complex Arb evaluation: jet / RS jet / Cauchy on RHP, reflection on LHP.
    pub fn complex_general(
        re: f64,
        y: f64,
        im_orig: f64,
        order: u64,
        precision: u32,
        unresolved: &mut [bool; 2],
    ) -> Mpc {
        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        let strip_edge = 0.7_f64.mul_add(nf, 23.5);
        let n_ord = usize::try_from(order).unwrap_or(0);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "log2 of finite f64 lies in [-1074, 1024]"
        )]
        let extra = re.abs().max(y).log2().max(0.0).ceil() as i64;
        let track_lhp_gap = re < -0.5 && (y > ZetaDerivRef::RS_T_MAX || re <= -270.0);
        let accuracy = if y > 4096.0 || re <= -270.0 {
            if precision <= 128 { 56 } else { 80 }
        } else {
            precision
        };
        let use_cauchy = y > 4096.0 && order >= 2 && re > -strip_edge;
        let start = if use_cauchy {
            i64::from(accuracy) + 96 + extra.min(64)
        } else {
            i64::from(precision) + 128 + extra.min(256) + i64::try_from(n_ord).unwrap_or(0) * 2
        };
        let max_doublings = if y > 4096.0 || re <= -270.0 { 4 } else { 8 };
        let (first, second) =
            Disc::converge_with(precision, accuracy, start, max_doublings, |working| {
                if re >= 0.0 || (re >= -0.5 && (y < 0.25 || y > 4096.0 || order <= 1)) {
                    if y > 4096.0 && order >= 2 {
                        return Self::cauchy_zeta_deriv(re, y, order, accuracy, working);
                    }
                    let s_disc = Disc::of(re, y);
                    let jet = if y > 4096.0 {
                        s_disc.zeta_jet_rs(n_ord + 1, working)
                    } else {
                        s_disc.zeta_jet(n_ord + 1, working, false)
                    };
                    let fac = Ball::factorial_u64(order, working);
                    jet.get(n_ord).map_or_else(
                        || Disc::of(f64::NAN, f64::NAN),
                        |entry| entry.mul_ball(&fac, working),
                    )
                } else {
                    let disc = Self::reflected_zeta_deriv(re, y, order, accuracy, working);
                    if track_lhp_gap {
                        *unresolved = disc.components_below_modulus(43, working);
                    }
                    disc
                }
            });
        Mpc::with_val(
            precision,
            (
                first,
                if im_orig.is_sign_negative() {
                    -second
                } else {
                    second
                },
            ),
        )
    }

    /// Pole term $(-1)^{n} n! (z - 1)^{-(n + 1)}$ at working precision.
    pub fn pole_disc(re: f64, y: f64, order: u64, working: i64) -> Disc {
        let fac = Ball::factorial_u64(order, working);
        let w = Disc::of(re, y).add(&Disc::of(-1.0, 0.0), working);
        let pole = w
            .pow_i64(-i64::try_from(order + 1).unwrap_or(0), working)
            .mul_ball(&fac, working);
        if order & 1 != 0 { pole.neg() } else { pole }
    }

    /// Super-overflow pole term $(-1)^{n} n! / (z - 1)^{n + 1}$ for $n > 600$.
    pub fn complex_super_pole_disc(re: f64, y: f64, order: u64, working: i64) -> Disc {
        let w = Disc::of(re, y).add(&Disc::of(-1.0, 0.0), working);
        let ln_w = w.ln(working);
        let np1 = Ball::of_u64(order + 1);
        let lg_fac = np1.lgamma(working);
        let exp_arg = ln_w
            .mul_ball(&np1.neg(), working)
            .add(&Disc::from_balls(&lg_fac, &Ball::of(0.0)), working);
        let val = exp_arg.exp(working);
        if order & 1 != 0 { val.neg() } else { val }
    }

    /// Real $\zeta^{(n)}(x)$ in the pole disk ($20 \le n \le 600$) via deflated Arb jet.
    pub fn real_pole(x: f64, order: u64, precision: u32) -> Float {
        let start = i64::from(precision) + 256 + i64::try_from(order).unwrap_or(0) * 2;
        Disc::converge_with_modulus(precision, 80, start, 6, |working| {
            pole_total_disc(x, 0.0, order, working)
        })
        .0
    }

    /// Complex $\zeta^{(n)}(z)$ in the pole disk ($20 \le n \le 2^{63} - 1$).
    pub fn complex_pole(
        re: f64,
        y: f64,
        im_orig: f64,
        order: u64,
        precision: u32,
        unresolved: &mut [bool; 2],
    ) -> Mpc {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "log2 of finite y lies in [-1074, 1024]"
        )]
        let extra = y.log2().max(0.0).ceil() as i64;
        let (first, second) = if order <= ZetaDerivRef::QUAD_MAX_ORDER {
            let start = i64::from(precision) + 256 + i64::try_from(order).unwrap_or(0) * 2;
            let (a, b) = Disc::converge_with_modulus(precision, 80, start, 6, |working| {
                pole_total_disc(re, y, order, working)
            });
            *unresolved = Self::pole_disc(re, y, order, start)
                .components_below_modulus(ZetaDerivRef::pole_gap(order), start);
            (a, b)
        } else {
            let phase_extra = i64::from(64 - order.leading_zeros());
            let start = i64::from(precision) + 192 + extra + phase_extra;
            let (a, b) = Disc::converge_with_modulus(precision, 48, start, 6, |working| {
                Self::complex_super_pole_disc(re, y, order, working)
            });
            *unresolved = Self::complex_super_pole_disc(re, y, order, start)
                .components_below_modulus(ZetaDerivRef::pole_gap(order), start);
            (a, b)
        };
        Mpc::with_val(
            precision,
            (
                first,
                if im_orig.is_sign_negative() {
                    -second
                } else {
                    second
                },
            ),
        )
    }

    /// Real high-$n$ peak ($n \ge 50000$, $x > 1$).
    pub fn real_peak(x: f64, order: u64, precision: u32) -> Float {
        let odd = order & 1 != 0;
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "order > 0.3679*n + 300 underflow gate is conservative"
        )]
        if x > 0.3679_f64.mul_add(order as f64, 300.0) {
            return Float::with_val(precision, if odd { -0.0 } else { 0.0 });
        }
        let e15 = Ball::converge(128, 128, |working| {
            let ln15 = Ball::of_u64(15).ln(working);
            Self::dirichlet_exponent(&ln15, &Ball::of_u64(order), &Ball::of(x), working)
        });
        if e15 > 760.0 {
            return Float::with_val(precision, Float::i_exp(if odd { -1 } else { 1 }, 4096));
        }
        Self::real_dirichlet_window(x, order, precision)
    }

    /// Complex high-$n$ peak ($n \ge 50000$, $x > 1$, all finite $y < 2^{1024}$).
    pub fn complex_peak(
        x: f64,
        y: f64,
        im_orig: f64,
        order: u64,
        precision: u32,
        unresolved: &mut [bool; 2],
    ) -> Mpc {
        let odd = order & 1 != 0;
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "conservative underflow gate"
        )]
        let nf = order as f64;
        if x > 0.3679_f64.mul_add(nf, 300.0) {
            return Mpc::with_val(
                precision,
                (if odd { -0.0 } else { 0.0 }, 0.0_f64.copysign(im_orig)),
            );
        }
        if nf > 8.8 * x {
            return Mpc::with_val(precision, (f64::NAN, f64::NAN));
        }
        let limit = if y <= ZetaDerivRef::TINY_DIRICHLET_Y && order >= 500_000 {
            1500.0
        } else {
            760.0
        };
        let n = Ball::of_u64(order);
        let real = Ball::of(x);
        let e15 = Ball::converge(128, 128, |working| {
            Self::dirichlet_exponent(&Ball::of(15.0).ln(working), &n, &real, working)
        });
        let (value, flags) = Self::shifted_dirichlet(x, im_orig, order, nf, precision);
        if e15.to_f64() > limit {
            *unresolved = flags;
        }
        value
    }

    /// Far-negative real $\zeta^{(n)}(x)$ for $x \le -270$, $1 \le n \le 600$.
    pub fn real_far_neg(x: f64, order: u64, precision: u32) -> Float {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "log2(|x|) <= 1024"
        )]
        let extra = x.abs().log2().max(0.0).ceil() as i64;
        let start = i64::from(precision) + 192 + extra + i64::try_from(order).unwrap_or(0) * 2;
        Ball::converge(precision, precision, |working| {
            Self::reflected_zeta_deriv(x, 0.0, order, precision, working.max(start)).real()
        })
    }

    /// Reflection factor $\chi(w) = 2^{w}\pi^{w - 1}\sin(\pi w/2)\Gamma(1 - w)$ in Arb.
    pub fn chi_disc(point: &Disc, working: i64) -> Disc {
        let one = Disc::of(1.0, 0.0);
        let shifted = point.add(&one.neg(), working);
        let pow_two = point
            .mul_ball(&Ball::of(2.0).ln(working), working)
            .exp(working);
        let pow_pi = shifted
            .mul_ball(&Ball::pi(working).ln(working), working)
            .exp(working);
        let sine_factor = point.mul_ball(&Ball::of(0.5), working).sin_pi(working);
        let gamma_factor = one.add(&point.neg(), working).gamma(working);
        pow_two
            .mul(&pow_pi, working)
            .mul(&sine_factor, working)
            .mul(&gamma_factor, working)
    }

    /// Exact Arb reflection series $\zeta^{(n)}(z)$ on $\operatorname{Re} z < 1/2$ ($1 \le n \le 600$).
    pub fn reflected_zeta_deriv(x: f64, y: f64, order: u64, accuracy: u32, working: i64) -> Disc {
        let n_ord = usize::try_from(order).unwrap_or(0);
        let len = n_ord + 1;
        let w = Disc::of(1.0, 0.0).add(&Disc::of(x, y).neg(), working);
        let w_re = 1.0 - x;
        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        if w_re < 0.7_f64.mul_add(nf, 24.5) && y > 4096.0 && order >= 2 {
            return Self::cauchy_zeta_deriv(x, y, order, accuracy, working);
        }
        let z_jet = reflected_zeta_jet(&w, w_re, y, nf, len, working);

        let w_poly = [w, Disc::of(-1.0, 0.0)];
        let mut lg = Disc::lgamma_series(&w_poly, len, working);
        let (lg0, lg0_im) = lg.first().map_or_else(
            || (Ball::of(0.0), Ball::of(0.0)),
            |head| (head.real(), head.imag()),
        );
        if let Some(head) = lg.first_mut() {
            *head = Disc::of(0.0, 0.0);
        }
        let gam_norm = Disc::exp_series(&lg, len, working);
        let (h_minus_z, trig_series) = reflected_chi_factor(x, y, &lg0, &lg0_im, len, working);

        let prod1 = Disc::poly_mullow(&trig_series, &gam_norm, len, working);
        let prod2 = Disc::poly_mullow(&prod1, &z_jet, len, working);
        let fac = Ball::factorial_u64(order, working);
        prod2.get(n_ord).map_or_else(
            || Disc::of(f64::NAN, f64::NAN),
            |term| term.mul(&h_minus_z, working).mul_ball(&fac, working),
        )
    }

    /// Arb Saddle-Radius Cauchy integration for $y > 4096$ and $n \ge 2$.
    pub fn cauchy_zeta_deriv(x: f64, y: f64, order: u64, accuracy: u32, working: i64) -> Disc {
        let n_ord = usize::try_from(order).unwrap_or(0);
        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        let inv_two_pi = 1.0 / TAU;
        let mut rad = (nf / (y * inv_two_pi).ln().max(1.0)).max(1.0);
        for _ in 0..4 {
            let cur_l = ((1.0 - x + rad).max(0.0).hypot(y) * inv_two_pi)
                .max(2.0)
                .ln();
            rad = (nf / cur_l).max(0.75);
        }
        if x > 1.0 && rad < x - 0.5 {
            rad = (x - 0.5).min((nf / LN_2).max(0.75));
        }
        let l2 = (2.0_f64.mul_add(rad, 1.0 - x).max(0.0).hypot(y) * inv_two_pi)
            .max(2.0)
            .ln();
        let guard = f64::from(accuracy) + 28.0;
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "node count fits cleanly in usize for n <= 600"
        )]
        let m_nodes = ((rad * (l2 + 2.5) / LN_2 + guard).ceil() as usize)
            .saturating_sub(n_ord)
            .max(n_ord + 64);

        let (z0, r_ball) = (Disc::of(x, y), Ball::of(rad));
        let inv_m = Ball::of_u64(u64::try_from(m_nodes).unwrap_or(1)).inv(working);
        let step = Ball::pi(working).scale(1).mul(&inv_m, working);
        let neg_one = Disc::of(-1.0, 0.0);
        let m_f64 = f64::from(u32::try_from(m_nodes).unwrap_or(1));
        let mut acc = Disc::of(0.0, 0.0);
        for k in 0..m_nodes {
            let theta = step.mul(&Ball::of_u64(u64::try_from(k).unwrap_or(0)), working);
            let e_th = Disc::from_balls(&Ball::of(0.0), &theta).exp(working);
            let w = z0.add(&e_th.mul_ball(&r_ball, working), working);
            let w_re_approx = rad.mul_add(
                (TAU * f64::from(u32::try_from(k).unwrap_or(0)) / m_f64).cos(),
                x,
            );
            let zw = if w_re_approx >= 16.0 {
                zeta_minus_one_dirichlet(&w, w_re_approx, accuracy, working)
            } else {
                w.zeta(working).add(&neg_one, working)
            };
            let rot_idx = u64::try_from((k * n_ord) % m_nodes).unwrap_or(0);
            let rot = Disc::from_balls(
                &Ball::of(0.0),
                &step.mul(&Ball::of_u64(rot_idx), working).neg(),
            )
            .exp(working);
            acc = acc.add(&zw.mul(&rot, working), working);
        }
        let fac = Ball::factorial_u64(order, working);
        let r_neg_n = Disc::from_balls(&r_ball, &Ball::of(0.0))
            .pow_i64(-i64::try_from(order).unwrap_or(0), working)
            .real();
        acc.mul_ball(&fac.mul(&inv_m, working).mul(&r_neg_n, working), working)
    }
}

/// Full $\zeta^{(n)}(z)$ in the pole disk ($n \le 600$): reflection on
/// $\operatorname{Re} z < -1/2$ (where Arb's deflated jet loses precision for
/// large $n$), and pole term plus deflated jet otherwise.
fn pole_total_disc(re: f64, y: f64, order: u64, working: i64) -> Disc {
    if re < -0.5 || (re < 0.0 && y >= 0.25) {
        return ZetaDerivArb::reflected_zeta_deriv(re, y, order, 80, working);
    }
    let fac = Ball::factorial_u64(order, working);
    let pole = ZetaDerivArb::pole_disc(re, y, order, working);
    let n_ord = usize::try_from(order).unwrap_or(0);
    let jet = Disc::of(re, y).zeta_jet(n_ord + 1, working, true);
    let regular = jet
        .get(n_ord)
        .map_or_else(|| Disc::of(0.0, 0.0), |entry| entry.mul_ball(&fac, working));
    pole.add(&regular, working)
}

/// $\zeta(w - \varepsilon)$ jet stage of `reflected_zeta_deriv`.
fn reflected_zeta_jet(w: &Disc, w_re: f64, y: f64, nf: f64, len: usize, working: i64) -> Vec<Disc> {
    if w_re >= 180.0 {
        let mut out: Vec<Disc> = (0..len).map(|_| Disc::of(0.0, 0.0)).collect();
        if let Some(first) = out.first_mut() {
            *first = Disc::of(1.0, 0.0);
        }
        return out;
    }
    if w_re >= 0.7_f64.mul_add(nf, 24.5) {
        let mut out: Vec<Disc> = (0..len).map(|_| Disc::of(0.0, 0.0)).collect();
        if let Some(first) = out.first_mut() {
            *first = Disc::of(1.0, 0.0);
        }
        let neg_w = w.neg();
        for k in 2_u64..=24 {
            let ln_k = Ball::of_u64(k).ln(working);
            let mut cur = neg_w.mul_ball(&ln_k, working).exp(working);
            for (j, slot) in out.iter_mut().enumerate() {
                *slot = slot.add(&cur, working);
                if j + 1 < len {
                    let denom = Ball::of_u64(u64::try_from(j + 1).unwrap_or(1)).inv(working);
                    cur = cur.mul_ball(&ln_k.mul(&denom, working), working);
                }
            }
        }
        return out;
    }
    let mut raw = if y > 4096.0 {
        // `acb_dirichlet_zeta_jet_rs` requires Im(w) > 0; conjugate w = (1 - x) - iy
        // to the upper half-plane and conjugate the resulting jet back.
        let mut conj = Disc::from_balls(&w.real(), &w.imag().neg()).zeta_jet_rs(len, working);
        for slot in &mut conj {
            *slot = Disc::from_balls(&slot.real(), &slot.imag().neg());
        }
        conj
    } else {
        w.zeta_jet(len, working, false)
    };
    for (j, slot) in raw.iter_mut().enumerate() {
        if j & 1 != 0 {
            *slot = slot.neg();
        }
    }
    raw
}

/// $H_{-}(z)$ prefactor and $(2\pi)^{\varepsilon}(e^{-i\pi\varepsilon/2} - e^{i\pi z}e^{i\pi\varepsilon/2})$ series.
fn reflected_chi_factor(
    x: f64,
    y: f64,
    lg0: &Ball,
    lg0_im: &Ball,
    len: usize,
    working: i64,
) -> (Disc, Vec<Disc>) {
    let pi = Ball::pi(working);
    let l2p = pi.scale(1).ln(working);
    let half_pi = pi.scale(-1);
    let xm1 = Ball::of(x).add(&Ball::of(-1.0), working);
    let ln_hm_re = lg0
        .add(&xm1.mul(&l2p, working), working)
        .add(&half_pi.mul(&Ball::of(y), working), working);
    let even_limit = f64::from_bits(0x4340_0000_0000_0000);
    let phase_half_pi = if x.abs() >= even_limit {
        let half_abs = -0.5 * x;
        let quarter = 0.5 * half_abs;
        let odd_m = half_abs < even_limit && (quarter - quarter.trunc()).abs() > 0.25;
        if odd_m {
            half_pi.neg()
        } else {
            half_pi.add(&Ball::of(0.0), working)
        }
    } else {
        half_pi.mul(&Ball::of(1.0).add(&Ball::of(-x), working), working)
    };
    let ln_hm_im = lg0_im
        .add(&Ball::of(y).mul(&l2p, working), working)
        .add(&phase_half_pi, working);
    let h_minus_z = Disc::from_balls(&ln_hm_re, &ln_hm_im).exp(working);

    let rate_m = Disc::from_balls(&l2p, &half_pi.neg());
    let mut exp_m = Vec::with_capacity(len);
    exp_m.push(Disc::of(1.0, 0.0));
    for j in 1..len {
        let inv_j = Ball::of_u64(u64::try_from(j).unwrap_or(1)).inv(working);
        let next = exp_m.last().map_or_else(
            || Disc::of(0.0, 0.0),
            |prev| prev.mul(&rate_m, working).mul_ball(&inv_j, working),
        );
        exp_m.push(next);
    }
    if y >= 256.0 {
        return (h_minus_z, exp_m);
    }
    let e_ipz = if x.abs() >= even_limit {
        Disc::from_balls(&pi.mul(&Ball::of(-y), working).exp(working), &Ball::of(0.0))
    } else {
        Disc::from_balls(
            &pi.mul(&Ball::of(-y), working),
            &pi.mul(&Ball::of(x), working),
        )
        .exp(working)
    };
    let rate_p = Disc::from_balls(&l2p, &half_pi);
    let mut cur_p = e_ipz;
    let mut out = Vec::with_capacity(len);
    for (j, em_term) in exp_m.iter().enumerate() {
        out.push(em_term.add(&cur_p.neg(), working));
        if j + 1 < len {
            let inv_j = Ball::of_u64(u64::try_from(j + 1).unwrap_or(1)).inv(working);
            cur_p = cur_p.mul(&rate_p, working).mul_ball(&inv_j, working);
        }
    }
    (h_minus_z, out)
}

/// Fast Arb $\zeta(w) - 1 = \sum_{k = 2}^{L} k^{-w}$ with rigorous tail ball for $\operatorname{Re} w \ge 16$.
fn zeta_minus_one_dirichlet(w: &Disc, w_re: f64, accuracy: u32, working: i64) -> Disc {
    let target = f64::from(accuracy) + 40.0;
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "dirichlet limit is clamped to [4, 256]"
    )]
    let limit = (2.0 * (target / (w_re - 1.0)).exp2())
        .ceil()
        .clamp(4.0, 256.0) as u64;
    let neg_w = w.neg();
    let mut sum = Disc::of(0.0, 0.0);
    for k in 2..=limit {
        let ln_k = Ball::of_u64(k).ln(working);
        sum = sum.add(&neg_w.mul_ball(&ln_k, working).exp(working), working);
    }
    let tail_exp = Ball::of(1.0 - w_re).mul(&Ball::of_u64(limit).ln(working), working);
    let tail = tail_exp
        .exp(working)
        .mul(&Ball::of(w_re - 1.0).inv(working), working);
    let (mut re, mut im) = (sum.real(), sum.imag());
    re.add_error(&tail);
    im.add_error(&tail);
    Disc::from_balls(&re, &im)
}
