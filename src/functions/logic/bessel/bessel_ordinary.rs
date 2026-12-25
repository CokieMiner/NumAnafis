//! General-order ordinary Bessel kernels $J_{\nu}(x)$ and $Y_{\nu}(x)$ for
//! continuous real order $\nu$ and finite $x > 0$ (`bessel_ordinary.md`).

use super::{
    Angle, BesselMath, BesselQuad, BesselZeroOne, Binary, Gamma, Kernel, Multiplier,
    NATURAL_LOGARITHM, Power, Reduction, Rounding, Tables, Wide,
};

/// Interior order cap for the turning-point and oscillatory recurrence bands.
const ORDER_CAP: f64 = 512.0;

/// Maximum bits of cancellation accepted in `Wide` (106 bits) before delegating
/// to 256-bit `BesselQuad`.
const WIDE_CANCEL_LIMIT: i64 = 28;

/// General-order ordinary Bessel evaluators for $x > 0$.
#[derive(Clone, Copy, Debug)]
pub struct BesselOrdinary;

impl BesselOrdinary {
    /// $J_{\nu}(x)$ for finite $x > 0$ and finite real $\nu$.
    #[expect(
        clippy::float_cmp,
        clippy::inline_always,
        reason = "Exact dispatch to certified nu = -1, 0, 1 fast paths inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn j_positive<M: Multiplier>(x: f64, nu: f64) -> f64 {
        if nu == 0.0 {
            return BesselZeroOne::j0::<M>(x);
        }
        if nu == 1.0 {
            return BesselZeroOne::j1::<M>(x);
        }
        if nu == -1.0 {
            return -BesselZeroOne::j1::<M>(x);
        }
        OrdinaryGeneral::evaluate_cold(x, nu, false)
    }

    /// $Y_{\nu}(x)$ for finite $x > 0$ and finite real $\nu$.
    #[expect(
        clippy::float_cmp,
        clippy::inline_always,
        reason = "Exact dispatch to certified nu = -1, 0, 1 fast paths inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn y_positive<M: Multiplier>(x: f64, nu: f64) -> f64 {
        if nu == 0.0 {
            return BesselZeroOne::y0::<M>(x);
        }
        if nu == 1.0 {
            return BesselZeroOne::y1::<M>(x);
        }
        if nu == -1.0 {
            return -BesselZeroOne::y1::<M>(x);
        }
        OrdinaryGeneral::evaluate_cold(x, nu, true)
    }
}

/// Out-of-line FMA-dispatched general-order ordinary Bessel kernel ($\nu \notin \lbrace -1, 0, 1\rbrace$).
#[derive(Clone, Copy, Debug)]
struct OrdinaryGeneral;

impl Kernel for OrdinaryGeneral {
    type First = f64;
    type Second = f64;
    type Third = bool;
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu: f64, is_y: bool) -> f64 {
        if nu.abs() > ORDER_CAP {
            BesselOrdinary::jy_large_order::<M>(x, nu, is_y)
        } else {
            BesselOrdinary::jy_dispatch::<M>(x, nu, is_y)
        }
    }
}

impl BesselOrdinary {
    /// High-order ($|\nu| > 512$) gate: direct Hankel asymptotic where Olver's
    /// bound converges, or certified Debye underflow ($J \to +0$) / overflow
    /// ($Y \to -\infty$) for $\nu > 512$ with $x < \nu$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn jy_large_order<M: Multiplier>(x: f64, nu: f64, is_y: bool) -> f64 {
        if let Some(val) = Self::try_hankel::<M>(x, nu, is_y) {
            return val;
        }
        if nu > ORDER_CAP && x < nu && BesselMath::debye_jy_exponent_approx::<M>(nu, x) > 760.0 {
            return if is_y { f64::NEG_INFINITY } else { 0.0 };
        }
        f64::NAN
    }

    /// Dispatch for $|\nu| \le 512$ and $x > 0$, handling negative-order
    /// symmetries and rotations cleanly.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn jy_dispatch<M: Multiplier>(x: f64, nu: f64, is_y: bool) -> f64 {
        if nu < 0.0 {
            let alpha = -nu;
            if Rounding::fract(alpha) == 0.0 {
                let val = Self::jy_nonneg_scalar::<M>(x, alpha, is_y);
                return if Rounding::fract(0.5 * alpha) == 0.0 {
                    val
                } else {
                    -val
                };
            }
            if Rounding::fract(2.0 * alpha) == 0.0 {
                let k_odd = Rounding::fract(0.5 * Rounding::floor(alpha)) != 0.0;
                let val = Self::jy_nonneg_scalar::<M>(x, alpha, !is_y);
                let flip = if is_y { k_odd } else { !k_odd };
                return if flip { -val } else { val };
            }
            let Some((j_pos, y_pos)) = JyNonnegPair::evaluate_cold(x, alpha, ()) else {
                return BesselQuad::eval_jy(nu, x, is_y);
            };
            let [sin_pa, cos_pa] = Angle::sin_cos_pi_double::<M>((alpha, 0.0));
            let s_w = Wide::new(sin_pa, 0);
            let c_w = Wide::new(cos_pa, 0);
            let (t1, t2) = if is_y {
                (s_w.times::<M>(j_pos), c_w.times::<M>(y_pos))
            } else {
                (c_w.times::<M>(j_pos), s_w.times::<M>(y_pos).negated())
            };
            let sum = t1.plus(t2);
            let peak = t1.exponent().max(t2.exponent());
            // sin_cos_pi_double has 72-bit accuracy; > 10 bits of cancellation delegates to Quad.
            if sum.high() == 0.0 || peak - sum.exponent() > 10 {
                return BesselQuad::eval_jy(nu, x, is_y);
            }
            return sum.round();
        }
        Self::jy_nonneg_scalar::<M>(x, nu, is_y)
    }

    /// Direct Hankel asymptotic for $J_{\nu}(x)$ or $Y_{\nu}(x)$ when Olver's
    /// bound drops below $2^{-104}$; delegates to `BesselQuad` near a zero.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn try_hankel<M: Multiplier>(x: f64, nu: f64, is_y: bool) -> Option<f64> {
        let [p, q] = BesselMath::hankel_pq_dw::<M>(nu, x)?;
        let [s_chi, c_chi] = BesselMath::hankel_phase_sin_cos::<M>(x, nu);
        let bracket = if is_y {
            f64::double_sum_norm(
                M::double_product_norm(p, s_chi),
                M::double_product_norm(q, c_chi),
            )
        } else {
            f64::double_difference_norm(
                M::double_product_norm(p, c_chi),
                M::double_product_norm(q, s_chi),
            )
        };
        if bracket.0.abs() < f64::from_bits(0x3f50_0000_0000_0000) {
            // |bracket| < 2^-10: resolve zero neighborhood in 256-bit Quad so 2^-72 phase error stays < 2^-62.
            return Some(BesselQuad::eval_jy(nu, x, is_y));
        }
        let amp = Wide::new(Tables::BESSEL_SQRT_TWO_OVER_PI.into(), 0)
            .over::<M>(Wide::new((x, 0.0), 0).sqrt::<M>());
        Some(amp.times::<M>(Wide::new(bracket, 0)).round())
    }

    /// Scalar evaluator for $0 \le \nu \le 512$ and $x > 0$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn jy_nonneg_scalar<M: Multiplier>(x: f64, nu: f64, is_y: bool) -> f64 {
        if x <= 6.0 {
            let res = if is_y {
                Self::y_temme_upward_wide::<M>(x, nu)
            } else {
                Self::j_series_wide::<M>(x, nu)
            };
            return res.map_or_else(|| BesselQuad::eval_jy(nu, x, is_y), Wide::round);
        }
        if let Some(val) = Self::try_hankel::<M>(x, nu, is_y) {
            return val;
        }
        let pair = JyNonnegPair::evaluate_cold(x, nu, ());
        pair.map_or_else(
            || BesselQuad::eval_jy(nu, x, is_y),
            |(j_val, y_val)| if is_y { y_val.round() } else { j_val.round() },
        )
    }
}

/// Out-of-line cold pair evaluator $(J_{\nu}(x), Y_{\nu}(x))$ in `Wide` for
/// $0 \le \nu \le 512$ and $x > 0$, keeping `OrdinaryGeneral` compact.
#[derive(Clone, Copy, Debug)]
struct JyNonnegPair;

impl Kernel for JyNonnegPair {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = Option<(Wide, Wide)>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu: f64, (): ()) -> Option<(Wide, Wide)> {
        if x <= 6.0 {
            let j_val = BesselOrdinary::j_series_wide::<M>(x, nu)?;
            let y_val = BesselOrdinary::y_temme_upward_wide::<M>(x, nu)?;
            return Some((j_val, y_val));
        }
        if let Some([p, q]) = BesselMath::hankel_pq_dw::<M>(nu, x) {
            let [s_chi, c_chi] = BesselMath::hankel_phase_sin_cos::<M>(x, nu);
            let j_br = f64::double_difference_norm(
                M::double_product_norm(p, c_chi),
                M::double_product_norm(q, s_chi),
            );
            let y_br = f64::double_sum_norm(
                M::double_product_norm(p, s_chi),
                M::double_product_norm(q, c_chi),
            );
            let gate = f64::from_bits(0x3f50_0000_0000_0000); // 2^-10
            if j_br.0.abs() < gate || y_br.0.abs() < gate {
                return None;
            }
            let amp = Wide::new(Tables::BESSEL_SQRT_TWO_OVER_PI.into(), 0)
                .over::<M>(Wide::new((x, 0.0), 0).sqrt::<M>());
            return Some((
                amp.times::<M>(Wide::new(j_br, 0)),
                amp.times::<M>(Wide::new(y_br, 0)),
            ));
        }
        if x >= 38.0 && x >= nu {
            return BesselOrdinary::hankel_upward_wide::<M>(x, nu);
        }
        BesselOrdinary::steed_jy_wide::<M>(x, nu)
    }
}

impl BesselOrdinary {
    /// Power series for $J_{\nu}(x)$ in `Wide` ($0 \le \nu \le 512$, $0 < x \le 6$).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn j_series_wide<M: Multiplier>(x: f64, nu: f64) -> Option<Wide> {
        let half_x = Wide::new((x, 0.0), -1);
        let neg_t = half_x.times::<M>(half_x).negated();
        let pre = if nu == 0.0 {
            Wide::new((1.0, 0.0), 0)
        } else {
            let ln_x =
                Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(x)).extended::<M>(0.0);
            let ln_half_x = f64::double_difference_norm(ln_x, Tables::LN_2.into());
            let nu_ln = M::double_product_norm((nu, 0.0), ln_half_x);
            let (s_hi, s_lo) = nu.two_sum(1.0);
            let (lg_hi, lg_lo) = Gamma::lgamma::<M, true>(s_hi, s_lo);
            let diff = f64::double_difference_norm(nu_ln, lg_hi.two_sum(lg_lo));
            Power::wide_exp::<M>(diff.0, diff.1)
        };
        let (mut sum, mut term, mut peak_exp) =
            (Wide::new((1.0, 0.0), 0), Wide::new((1.0, 0.0), 0), 0_i64);
        let wnu = Wide::new((nu, 0.0), 0);
        for k in 1_u32..=80 {
            let wk = Wide::new((f64::from(k), 0.0), 0);
            term = term
                .times::<M>(neg_t)
                .over::<M>(wk.times::<M>(wnu.plus(wk)));
            if term.high() != 0.0 {
                peak_exp = peak_exp.max(term.exponent());
            }
            sum = sum.plus(term);
            if term.high() == 0.0 || term.exponent() < peak_exp - 110 {
                break;
            }
        }
        if sum.high() == 0.0 || peak_exp - sum.exponent() > WIDE_CANCEL_LIMIT {
            return None;
        }
        Some(pre.times::<M>(sum))
    }

    /// Temme's singularity-free series for $(Y_{\alpha}, Y_{\alpha + 1})$ at
    /// $|\alpha| \le 1/2$ and $0 < x \le 6$ in `Wide`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn temme_y_pair_wide<M: Multiplier>(
        x: f64,
        alpha: f64,
        need_next: bool,
    ) -> Option<(Wide, Wide)> {
        let ln_x = Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(x)).extended::<M>(0.0);
        let ln_2_over_x = f64::double_difference_norm(Tables::LN_2.into(), ln_x);
        let (g1, g2) = BesselMath::temme_gamma12::<M>(alpha);
        let (amu, cosh_amu, sinh_over_a) =
            BesselMath::temme_cosh_sinh_ratio::<M>(alpha, ln_2_over_x);
        let [sin_pa, cos_pa] = Angle::sin_cos_pi_double::<M>((alpha, 0.0));
        let (sinc_pi, sin_half_sq_over_a) = if alpha.abs() < f64::from_bits(0x3c80_0000_0000_0000) {
            let pi_sq_quarter =
                M::double_product_norm(Tables::HALF_PI.into(), Tables::HALF_PI.into());
            ((1.0, 0.0), M::scale_double(alpha, pi_sq_quarter))
        } else {
            let pi_a = M::scale_double(alpha, Tables::PI.into());
            let [s_half, _] = Angle::sin_cos_pi_double::<M>((0.5 * alpha, 0.0));
            let sh2 = M::double_product_norm(s_half, s_half);
            (
                M::double_divide_norm(pi_a, sin_pa),
                M::double_divide_norm(sh2, (alpha, 0.0)),
            )
        };
        let inv_pi = Wide::new(Tables::INV_PI.into(), 0);
        let a_g1 = M::scale_double(alpha, g1);
        let gp = Wide::new(
            M::double_reciprocal(f64::double_difference_norm(g2, a_g1)),
            0,
        );
        let gm = Wide::new(M::double_reciprocal(f64::double_sum_norm(g2, a_g1)), 0);
        let xh_neg_a = Power::wide_exp::<M>(amu.0, amu.1);
        let mut p_term = xh_neg_a.times::<M>(gp).times::<M>(inv_pi);
        let mut q_term = Wide::new((1.0, 0.0), 0)
            .over::<M>(xh_neg_a)
            .times::<M>(gm)
            .times::<M>(inv_pi);
        let comb = f64::double_sum_norm(
            M::double_product_norm(cosh_amu, g1),
            M::double_product_norm(sinh_over_a, g2),
        );
        let term_a = Wide::new(
            M::double_product_norm(
                Tables::BESSEL_TWO_OVER_PI.into(),
                M::double_product_norm(sinc_pi, comb),
            ),
            0,
        );
        let mut f_term = term_a.plus(Wide::new(sin_half_sq_over_a, 1).times::<M>(q_term));
        let (mut coeff, mut s0, mut s1) = (Wide::new((1.0, 0.0), 0), f_term, p_term);
        let mut peak0 = if f_term.high() == 0.0 {
            -1000
        } else {
            f_term.exponent()
        };
        let mut peak1 = if p_term.high() == 0.0 {
            -1000
        } else {
            p_term.exponent()
        };
        let half_x = Wide::new((x, 0.0), -1);
        let (neg_t, wa, wcos) = (
            half_x.times::<M>(half_x).negated(),
            Wide::new((alpha, 0.0), 0),
            Wide::new(cos_pa, 0),
        );
        let wa2 = wa.times::<M>(wa);
        for idx in 1_u32..=80 {
            let wk = Wide::new((f64::from(idx), 0.0), 0);
            let k2_m_a2 = wk.times::<M>(wk).plus(wa2.negated());
            f_term = wk
                .times::<M>(f_term)
                .plus(p_term)
                .plus(wcos.times::<M>(q_term))
                .over::<M>(k2_m_a2);
            coeff = coeff.times::<M>(neg_t).over::<M>(wk);
            p_term = p_term.over::<M>(wk.plus(wa.negated()));
            q_term = q_term.over::<M>(wk.plus(wa));
            let t0 = coeff.times::<M>(f_term);
            let t1 = coeff.times::<M>(p_term.plus(wk.times::<M>(f_term).negated()));
            if t0.high() != 0.0 {
                peak0 = peak0.max(t0.exponent());
            }
            if t1.high() != 0.0 {
                peak1 = peak1.max(t1.exponent());
            }
            (s0, s1) = (s0.plus(t0), s1.plus(t1));
            if (t0.high() == 0.0 || t0.exponent() < peak0 - 110)
                && (t1.high() == 0.0 || t1.exponent() < peak1 - 110)
            {
                break;
            }
        }
        if s0.high() == 0.0 || peak0 - s0.exponent() > WIDE_CANCEL_LIMIT {
            return None;
        }
        if need_next && (s1.high() == 0.0 || peak1 - s1.exponent() > WIDE_CANCEL_LIMIT) {
            return None;
        }
        Some((
            s0.negated(),
            s1.scale(1).over::<M>(Wide::new((x, 0.0), 0)).negated(),
        ))
    }

    /// Temme's series at $|\alpha| \le 1/2$ followed by upward $Y$ recurrence
    /// to $0 \le \nu \le 512$ for $0 < x \le 6$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn y_temme_upward_wide<M: Multiplier>(x: f64, nu: f64) -> Option<Wide> {
        let n_f64 = Rounding::round(nu);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "nu is in [0, 512]"
        )]
        let steps = n_f64 as u32;
        let alpha = nu - n_f64;
        let (mut y_prev, mut y_cur) = Self::temme_y_pair_wide::<M>(x, alpha, steps > 0)?;
        if steps == 0 {
            return Some(y_prev);
        }
        let two_inv_x = Wide::new((2.0, 0.0), 0).over::<M>(Wide::new((x, 0.0), 0));
        let mut peak = y_prev.exponent().max(y_cur.exponent());
        for step in 1..steps {
            let order = Wide::new((alpha + f64::from(step), 0.0), 0);
            let y_next = order
                .times::<M>(two_inv_x)
                .times::<M>(y_cur)
                .plus(y_prev.negated());
            y_prev = y_cur;
            y_cur = y_next;
            if y_cur.high() != 0.0 && y_cur.exponent() > peak {
                peak = y_cur.exponent();
            }
        }
        if y_cur.high() == 0.0 || peak - y_cur.exponent() > WIDE_CANCEL_LIMIT {
            return None;
        }
        Some(y_cur)
    }

    /// Hankel-seeded neutral upward recurrence for $x \ge \max(38, \nu)$ and
    /// $0 \le \nu \le 512$ (every intermediate order $m \le \nu \le x$ stays
    /// in the oscillatory zone with amplification $\le x^{1/6} < 3$).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn hankel_upward_wide<M: Multiplier>(x: f64, nu: f64) -> Option<(Wide, Wide)> {
        let n_f64 = Rounding::round(nu);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "nu is in [0, 512]"
        )]
        let n = n_f64 as u32;
        let mu = nu - n_f64;
        let [p0, q0] = BesselMath::hankel_pq_dw::<M>(mu, x)?;
        let [p1, q1] = BesselMath::hankel_pq_dw::<M>(mu + 1.0, x)?;
        let [s0, c0] = BesselMath::hankel_phase_sin_cos::<M>(x, mu);
        let (s1, c1) = ((-c0.0, -c0.1), s0);
        let amp = Wide::new(Tables::BESSEL_SQRT_TWO_OVER_PI.into(), 0)
            .over::<M>(Wide::new((x, 0.0), 0).sqrt::<M>());
        let j0 = f64::double_difference_norm(
            M::double_product_norm(p0, c0),
            M::double_product_norm(q0, s0),
        );
        let j1 = f64::double_difference_norm(
            M::double_product_norm(p1, c1),
            M::double_product_norm(q1, s1),
        );
        let y0 = f64::double_sum_norm(
            M::double_product_norm(p0, s0),
            M::double_product_norm(q0, c0),
        );
        let y1 = f64::double_sum_norm(
            M::double_product_norm(p1, s1),
            M::double_product_norm(q1, c1),
        );
        let (mut j_prev, mut j_cur) = (
            amp.times::<M>(Wide::new(j0, 0)),
            amp.times::<M>(Wide::new(j1, 0)),
        );
        let (mut y_prev, mut y_cur) = (
            amp.times::<M>(Wide::new(y0, 0)),
            amp.times::<M>(Wide::new(y1, 0)),
        );
        let env_exp = amp.exponent();
        let two_inv_x = Wide::new((2.0, 0.0), 0).over::<M>(Wide::new((x, 0.0), 0));
        for j in 1..n {
            let fac = Wide::new((mu + f64::from(j), 0.0), 0).times::<M>(two_inv_x);
            (j_prev, j_cur) = (j_cur, fac.times::<M>(j_cur).plus(j_prev.negated()));
            (y_prev, y_cur) = (y_cur, fac.times::<M>(y_cur).plus(y_prev.negated()));
        }
        let (j_out, y_out) = if n == 0 {
            (j_prev, y_prev)
        } else {
            (j_cur, y_cur)
        };
        if j_out.high() == 0.0
            || y_out.high() == 0.0
            || env_exp - j_out.exponent() > 10
            || env_exp - y_out.exponent() > 10
        {
            return None;
        }
        Some((j_out, y_out))
    }

    /// Steed's CF1 + downward $J$ + complex CF2 at $|\mu| \le 1/2$ +
    /// division-free Wronskian + upward $Y$ in `Wide` for $6 < x < \max(38, \nu)$
    /// and $0 \le \nu \le 512$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn steed_jy_wide<M: Multiplier>(x: f64, nu: f64) -> Option<(Wide, Wide)> {
        let n_f64 = Rounding::round(nu);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "nu is in [0, 512]"
        )]
        let steps = n_f64 as u32;
        let mu = nu - n_f64;
        let (wx, one) = (Wide::new((x, 0.0), 0), Wide::new((1.0, 0.0), 0));
        let inv_x = one.over::<M>(wx);
        let two_inv_x = inv_x.scale(1);
        let (ratio, sign_neg) = Self::steed_cf1_wide::<M>(nu, inv_x)?;

        let j_nu_val = if sign_neg { one.negated() } else { one };
        let (mut val_cur, mut der_cur) = (j_nu_val, ratio.times::<M>(j_nu_val));
        for step in 0..steps {
            let val_prev = Wide::new((nu - f64::from(step), 0.0), 0)
                .times::<M>(inv_x)
                .times::<M>(val_cur)
                .plus(der_cur);
            let der_prev = Wide::new((nu - f64::from(step + 1), 0.0), 0)
                .times::<M>(inv_x)
                .times::<M>(val_prev)
                .plus(val_cur.negated());
            (val_cur, der_cur) = (val_prev, der_prev);
        }

        let (re_cf2, im_cf2) = Self::steed_cf2_wide::<M>(mu, wx, inv_x)?;
        let pu_mv = re_cf2.times::<M>(val_cur).plus(der_cur.negated());
        let qu = im_cf2.times::<M>(val_cur);
        let denom = qu.times::<M>(qu).plus(pu_mv.times::<M>(pu_mv));
        if denom.high() <= 0.0 {
            return None;
        }
        let scale = Wide::new(Tables::BESSEL_TWO_OVER_PI.into(), 0)
            .times::<M>(inv_x)
            .times::<M>(im_cf2)
            .over::<M>(denom)
            .sqrt::<M>();
        let (j_nu, j_base) = (j_nu_val.times::<M>(scale), val_cur.times::<M>(scale));
        let y_base = pu_mv.over::<M>(im_cf2).times::<M>(scale);
        let y_base_der = re_cf2.times::<M>(y_base).plus(im_cf2.times::<M>(j_base));

        let mut y_prev = y_base;
        let mut y_cur = Wide::new((mu, 0.0), 0)
            .times::<M>(inv_x)
            .times::<M>(y_base)
            .plus(y_base_der.negated());
        let mut y_peak = y_prev.exponent().max(y_cur.exponent());
        let y_nu = if steps == 0 {
            y_prev
        } else {
            for step in 1..steps {
                let y_next = Wide::new((mu + f64::from(step), 0.0), 0)
                    .times::<M>(two_inv_x)
                    .times::<M>(y_cur)
                    .plus(y_prev.negated());
                (y_prev, y_cur) = (y_cur, y_next);
                if y_cur.high() != 0.0 {
                    y_peak = y_peak.max(y_cur.exponent());
                }
            }
            y_cur
        };

        let env_exp = -(x.exponent() >> 1);
        if x >= nu && (j_nu.high() == 0.0 || env_exp - j_nu.exponent() > WIDE_CANCEL_LIMIT) {
            return None;
        }
        if y_nu.high() == 0.0 || y_peak - y_nu.exponent() > WIDE_CANCEL_LIMIT {
            return None;
        }
        Some((j_nu, y_nu))
    }

    /// Steed's CF1 for $J_{\nu}'/J_{\nu}$ and its sign in `Wide`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn steed_cf1_wide<M: Multiplier>(nu: f64, inv_x: Wide) -> Option<(Wide, bool)> {
        let one = Wide::new((1.0, 0.0), 0);
        let two_inv_x = inv_x.scale(1);
        let wnu = Wide::new((nu, 0.0), 0);
        let mut ratio = wnu.times::<M>(inv_x);
        if ratio.high() == 0.0 {
            ratio = Wide::new((1.0, 0.0), -500);
        }
        let mut lentz_c = ratio;
        let mut lentz_d = Wide::new((0.0, 0.0), 0);
        let mut sign_neg = false;
        for idx in 1_u32..=1500 {
            let term_b = wnu
                .plus(Wide::new((f64::from(idx), 0.0), 0))
                .times::<M>(two_inv_x);
            let d_prev = lentz_d;
            lentz_d = term_b.plus(d_prev.negated());
            if lentz_d.high() == 0.0
                || term_b.exponent().max(d_prev.exponent()) - lentz_d.exponent() > WIDE_CANCEL_LIMIT
            {
                return None;
            }
            let c_inv = one.over::<M>(lentz_c);
            lentz_c = term_b.plus(c_inv.negated());
            if lentz_c.high() == 0.0
                || term_b.exponent().max(c_inv.exponent()) - lentz_c.exponent() > WIDE_CANCEL_LIMIT
            {
                return None;
            }
            lentz_d = one.over::<M>(lentz_d);
            let delta = lentz_c.times::<M>(lentz_d);
            ratio = ratio.times::<M>(delta);
            if lentz_d.high() < 0.0 {
                sign_neg = !sign_neg;
            }
            let diff = delta.plus(one.negated());
            if diff.high() == 0.0 || diff.exponent() < -104 {
                return Some((ratio, sign_neg));
            }
        }
        None
    }

    /// Complex continued fraction CF2 at $|\mu| \le 1/2$ and $x > 6$ using
    /// `Wide::complex_reciprocal` and `Wide::complex_product`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn steed_cf2_wide<M: Multiplier>(mu: f64, wx: Wide, inv_x: Wide) -> Option<(Wide, Wide)> {
        let p0 = inv_x.scale(-1).negated();
        let one = Wide::new((1.0, 0.0), 0);
        let wmu = Wide::new((mu, 0.0), 0);
        let mu2 = wmu.times::<M>(wmu);
        let a1 = Wide::new((0.25, 0.0), 0).plus(mu2.negated());
        if a1.high() == 0.0 {
            return Some((p0, one));
        }
        let two_x = wx.scale(1);
        let mut d = Wide::complex_reciprocal::<M>(two_x, Wide::new((2.0, 0.0), 0));
        let mut del = [a1.times::<M>(d[0]), a1.times::<M>(d[1])];
        let mut h = del;
        let mut converged = false;
        for k in 2_u32..=300 {
            let km = Wide::new((f64::from(k) - 0.5, 0.0), 0);
            let ak = km.times::<M>(km).plus(mu2.negated());
            let b = [two_x, Wide::new((f64::from(2 * k), 0.0), 0)];
            d = Wide::complex_reciprocal::<M>(
                b[0].plus(ak.times::<M>(d[0])),
                b[1].plus(ak.times::<M>(d[1])),
            );
            let bd = Wide::complex_product::<M>(b, d);
            let fac = [bd[0].plus(one.negated()), bd[1]];
            del = Wide::complex_product::<M>(del, fac);
            h = [h[0].plus(del[0]), h[1].plus(del[1])];
            let h_exp = h[0].exponent().max(h[1].exponent());
            let d_exp = del[0].exponent().max(del[1].exponent());
            if (del[0].high() == 0.0 && del[1].high() == 0.0) || d_exp < h_exp - 108 {
                converged = true;
                break;
            }
        }
        if !converged {
            return None;
        }
        Some((
            p0.plus(h[1].times::<M>(inv_x).negated()),
            one.plus(h[0].times::<M>(inv_x)),
        ))
    }
}
