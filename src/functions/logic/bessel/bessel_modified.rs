//! General-order modified Bessel kernels $I_{\nu}(x)$ and $K_{\nu}(x)$ for
//! continuous real order $\nu$ and finite $x > 0$ (`bessel_modified.md`).

use super::{
    Angle, BesselMath, BesselZeroOne, Binary, Gamma, Kernel, Multiplier, NATURAL_LOGARITHM, Power,
    Quad, Reduction, Root, Rounding, Tables, Wide,
};

/// Above this order, double-word evaluation of $\phi_{K} = \nu\operatorname{arsinh}(\nu/x) - R$
/// near the Laplace frontier can lose $> 20$ bits; delegate to 256-bit `Quad`.
const LARGE_NU_QUAD: f64 = 1_048_576.0; // 2^20

/// Maximum cancellation bits accepted in 256-bit `Quad` $I_{-\alpha}$ before returning NaN.
const QUAD_CANCEL_LIMIT: i64 = 190;

/// 256-bit $2/\pi$.
const TWO_OVER_PI_QUAD: Quad = Quad::from_parts(false, -1, Tables::BESSEL_TWO_OVER_PI_QUAD);

/// General-order modified Bessel evaluators for $x > 0$.
#[derive(Clone, Copy, Debug)]
pub struct BesselModified;

impl BesselModified {
    /// $K_{\nu}(x)$ for finite $x > 0$ and $\nu \ge 0$ (after $K_{-\nu} = K_{\nu}$).
    #[expect(
        clippy::float_cmp,
        clippy::inline_always,
        reason = "Exact dispatch to certified nu = 0, 1 fast paths inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn k_nonneg<M: Multiplier>(x: f64, nu: f64) -> f64 {
        if nu == 0.0 {
            return BesselZeroOne::k0::<M>(x);
        }
        if nu == 1.0 {
            return BesselZeroOne::k1::<M>(x);
        }
        ModifiedGeneral::<false>::evaluate_cold(x, nu, ())
    }

    /// $I_{\nu}(x)$ for finite $x > 0$ and any finite real $\nu$.
    #[expect(
        clippy::float_cmp,
        clippy::inline_always,
        reason = "Exact dispatch to certified nu = -1, 0, 1 fast paths inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn i_positive<M: Multiplier>(x: f64, nu: f64) -> f64 {
        if nu == 0.0 {
            return BesselZeroOne::i0::<M>(x);
        }
        if nu == 1.0 || nu == -1.0 {
            return BesselZeroOne::i1::<M>(x);
        }
        ModifiedGeneral::<true>::evaluate_cold(x, nu, ())
    }
}

/// Out-of-line FMA-dispatched general-order modified Bessel kernel ($I$ when `IS_I`, else $K$).
#[derive(Clone, Copy, Debug)]
struct ModifiedGeneral<const IS_I: bool>;

impl<const IS_I: bool> Kernel for ModifiedGeneral<IS_I> {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu: f64, (): ()) -> f64 {
        if !IS_I {
            BesselModified::k_general::<M>(x, nu)
        } else if nu < 0.0 {
            if Rounding::fract(nu) == 0.0 {
                BesselModified::i_nonneg::<M>(x, -nu)
            } else {
                BesselModified::i_neg_nonint::<M>(x, -nu)
            }
        } else {
            BesselModified::i_nonneg::<M>(x, nu)
        }
    }
}

impl BesselModified {
    /// General-order $K_{\nu}(x)$ for finite $x > 0$ and $\nu > 0$ ($\nu \ne 1$).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn k_general<M: Multiplier>(x: f64, nu: f64) -> f64 {
        // Quick Debye overflow/underflow gate (handles arbitrary huge nu or x safely).
        let debye = BesselMath::debye_k_parts::<M>(nu, x);
        let log_r = if debye.scale_exp > 0 {
            f64::from(i32::try_from(debye.scale_exp).unwrap_or(1024)) * Tables::LN_2[0]
        } else {
            0.0
        };
        if M::mul_add(-0.5, log_r, debye.phi.0) > 740.0 {
            return f64::INFINITY;
        }
        if debye.phi.0 + 12.0 < -765.0 {
            return 0.0;
        }
        // On the Laplace frontier for huge orders, double-word phi_K can cancel > 20 bits.
        if nu >= LARGE_NU_QUAD {
            return Self::k_saddle_pair_quad(Quad::from_f64(nu), Quad::from_f64(x))
                .0
                .round();
        }
        Self::k_nonneg_wide::<M>(x, nu).round()
    }

    /// $I_{-\alpha}(x) = I_{\alpha}(x) + \frac{2}{\pi}\sin(\pi\alpha)K_{\alpha}(x)$
    /// for $\alpha > 0$ non-integer and $x > 0$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn i_neg_nonint<M: Multiplier>(x: f64, alpha: f64) -> f64 {
        // Quick Debye check: if alpha >= LARGE_NU_QUAD, use Quad if near frontier.
        let debye = BesselMath::debye_k_parts::<M>(alpha, x);
        let log_r = if debye.scale_exp > 0 {
            f64::from(i32::try_from(debye.scale_exp).unwrap_or(1024)) * Tables::LN_2[0]
        } else {
            0.0
        };
        let [sin_pa, _] = Angle::sin_cos_pi_double::<M>((alpha, 0.0));
        // If phi_k >> 0, K_alpha dominates (unless sin_pa is tiny); if phi_k << 0, I_alpha dominates.
        if M::mul_add(-0.5, log_r, debye.phi.0) > 760.0 && sin_pa.0.abs() > 1e-10 {
            return f64::INFINITY.copysign(sin_pa.0);
        }
        if M::mul_add(-0.5, log_r, -debye.phi.0) > 760.0 {
            return f64::INFINITY;
        }
        if alpha >= LARGE_NU_QUAD {
            return Self::eval_i_quad(-alpha, x);
        }
        let i_pos = Self::i_nonneg_wide::<M>(x, alpha);
        let k_pos = Self::k_nonneg_wide::<M>(x, alpha);
        let second = Wide::new(Tables::BESSEL_TWO_OVER_PI.into(), 0)
            .times::<M>(Wide::new(sin_pa, 0))
            .times::<M>(k_pos);
        let sum = i_pos.plus(second);
        let peak = i_pos.exponent().max(second.exponent());
        // sin_cos_pi_double has 72-bit accuracy; > 10 bits of cancellation delegates to Quad.
        if sin_pa.0 < 0.0 && (sum.high() == 0.0 || peak - sum.exponent() > 10) {
            return Self::eval_i_quad(-alpha, x);
        }
        sum.round()
    }

    /// $I_{\nu}(x)$ for $\nu \ge 0$ and $x > 0$ (scalar entry point).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn i_nonneg<M: Multiplier>(x: f64, nu: f64) -> f64 {
        if nu >= 1400.0 && x >= nu {
            return f64::INFINITY;
        }
        let debye = BesselMath::debye_k_parts::<M>(nu, x);
        let psi_i = -debye.phi.0;
        let log_r = if debye.scale_exp > 0 {
            f64::from(i32::try_from(debye.scale_exp).unwrap_or(1024)) * Tables::LN_2[0]
        } else {
            0.0
        };
        if M::mul_add(-0.5, log_r, psi_i) > 740.0 {
            return f64::INFINITY;
        }
        if psi_i + 12.0 < -765.0 {
            return 0.0;
        }
        if nu >= LARGE_NU_QUAD {
            return Self::eval_i_quad(nu, x);
        }
        Self::i_nonneg_wide::<M>(x, nu).round()
    }

    /// $K_{\nu}(x)$ in `Wide` for $0 \le \nu < 2^{20}$ and $x > 0$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn k_nonneg_wide<M: Multiplier>(x: f64, nu: f64) -> Wide {
        if let Some(sum) = BesselMath::hankel_ik_dw::<M>(nu, x, true) {
            let pref = M::double_product_norm(Tables::BESSEL_SQRT_PI_OVER_TWO.into(), sum);
            let exp_neg_x = Power::wide_exp::<M>(-x, 0.0);
            let inv_root_x = Wide::new((1.0, 0.0), 0).over::<M>(Wide::new((x, 0.0), 0).sqrt::<M>());
            return exp_neg_x
                .times::<M>(inv_root_x)
                .times::<M>(Wide::new(pref, 0));
        }
        if x <= 2.0 && nu <= 64.0 {
            return Self::k_temme_upward::<M>(x, nu);
        }
        Self::k_saddle_pair_wide::<M>(nu, x).0
    }

    /// $I_{\nu}(x)$ in `Wide` for $0 \le \nu < 2^{20}$ and $x > 0$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn i_nonneg_wide<M: Multiplier>(x: f64, nu: f64) -> Wide {
        if let Some(sum) = BesselMath::hankel_ik_dw::<M>(nu, x, false) {
            let pref = M::double_product_norm(Tables::BESSEL_INV_SQRT_TWO_PI.into(), sum);
            let exp_x = Power::wide_exp::<M>(x, 0.0);
            let inv_root_x = Wide::new((1.0, 0.0), 0).over::<M>(Wide::new((x, 0.0), 0).sqrt::<M>());
            return exp_x.times::<M>(inv_root_x).times::<M>(Wide::new(pref, 0));
        }
        if x <= 24.0 || (x <= nu + 12.0 && nu <= 128.0) {
            return Self::i_series_wide::<M>(x, nu);
        }
        // Wronskian with strictly positive CF1 ratio r = I_{nu+1}/I_nu and saddle (K_nu, K_{nu+1}).
        let (k0, k1) = Self::k_saddle_pair_wide::<M>(nu, x);
        let ratio = Self::i_cf1_wide::<M>(nu, x);
        let denom = Wide::new((x, 0.0), 0).times::<M>(k1.plus(ratio.times::<M>(k0)));
        Wide::new((1.0, 0.0), 0).over::<M>(denom)
    }

    /// Strictly positive power series for $I_{\nu}(x)$ in `Wide` ($\nu \ge 0, x > 0$).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn i_series_wide<M: Multiplier>(x: f64, nu: f64) -> Wide {
        let half_x = Wide::new((x, 0.0), -1);
        let t = half_x.times::<M>(half_x);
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
        let mut sum = Wide::new((1.0, 0.0), 0);
        let mut term = sum;
        let qnu = Wide::new((nu, 0.0), 0);
        for k in 1_u32..=250 {
            let wk = Wide::new((f64::from(k), 0.0), 0);
            let denom = wk.times::<M>(qnu.plus(wk));
            term = term.times::<M>(t).over::<M>(denom);
            sum = sum.plus(term);
            if term.high() == 0.0 || term.exponent() < sum.exponent() - 110 {
                break;
            }
        }
        pre.times::<M>(sum)
    }

    /// Positive-term continued fraction CF1 for $r_{\nu}(x) = I_{\nu + 1}(x)/I_{\nu}(x)$
    /// in `Wide` (zero cancellation, monotonic bracketing).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn i_cf1_wide<M: Multiplier>(nu: f64, x: f64) -> Wide {
        let two_inv_x = Wide::new((2.0, 0.0), 0).over::<M>(Wide::new((x, 0.0), 0));
        let wnu = Wide::new((nu, 0.0), 0);
        let one = Wide::new((1.0, 0.0), 0);
        let b1 = wnu.plus(one).times::<M>(two_inv_x);
        let mut d = one.over::<M>(b1);
        let mut c = Wide::new((1.0, 0.0), 500);
        let mut ratio = d;
        for k in 2_u32..=1500 {
            let bk = wnu
                .plus(Wide::new((f64::from(k), 0.0), 0))
                .times::<M>(two_inv_x);
            d = one.over::<M>(bk.plus(d));
            c = bk.plus(one.over::<M>(c));
            let delta = c.times::<M>(d);
            ratio = ratio.times::<M>(delta);
            let diff = delta.plus(one.negated());
            if diff.high() == 0.0 || diff.exponent() < -108 {
                break;
            }
        }
        ratio
    }

    /// Temme's singularity-free series for $(K_{\alpha}(x), K_{\alpha + 1}(x))$
    /// at $|\alpha| \le 1/2$ and $0 < x \le 2$, followed by strictly positive
    /// upward recurrence to $\nu \ge 0$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn k_temme_upward<M: Multiplier>(x: f64, nu: f64) -> Wide {
        let n_f64 = Rounding::round(nu);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "nu is nonnegative and <= 64 here"
        )]
        let steps = n_f64 as u32;
        let alpha = nu - n_f64;
        let ln_x = Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(x)).extended::<M>(0.0);
        let ln_2_over_x = f64::double_difference_norm(Tables::LN_2.into(), ln_x);
        let (g1, g2) = BesselMath::temme_gamma12::<M>(alpha);
        let (amu, cosh_amu, sinh_over_a) =
            BesselMath::temme_cosh_sinh_ratio::<M>(alpha, ln_2_over_x);
        let sinc_pi = if alpha.abs() < f64::from_bits(0x3c80_0000_0000_0000) {
            (1.0, 0.0)
        } else {
            let [sin_pa, _] = Angle::sin_cos_pi_double::<M>((alpha, 0.0));
            let pi_a = M::scale_double(alpha, Tables::PI.into());
            M::double_divide_norm(pi_a, sin_pa)
        };
        let f0_dw = M::double_product_norm(
            sinc_pi,
            f64::double_sum_norm(
                M::double_product_norm(cosh_amu, g1),
                M::double_product_norm(sinh_over_a, g2),
            ),
        );
        // 1/Gamma(1 + alpha) = g2 - alpha*g1, 1/Gamma(1 - alpha) = g2 + alpha*g1 (exact down to subnormal alpha).
        let a_g1 = M::scale_double(alpha, g1);
        let gp = Wide::new(
            M::double_reciprocal(f64::double_difference_norm(g2, a_g1)),
            0,
        );
        let gm = Wide::new(M::double_reciprocal(f64::double_sum_norm(g2, a_g1)), 0);
        let xh_neg_a = Power::wide_exp::<M>(amu.0, amu.1);
        let mut p_term = xh_neg_a.times::<M>(gp).scale(-1);
        let mut q_term = Wide::new((1.0, 0.0), 0)
            .over::<M>(xh_neg_a)
            .times::<M>(gm)
            .scale(-1);
        let mut f_term = Wide::new(f0_dw, 0);
        let mut coeff = Wide::new((1.0, 0.0), 0);
        let mut s0 = f_term;
        let mut s1 = p_term;
        let half_x = Wide::new((x, 0.0), -1);
        let t2 = half_x.times::<M>(half_x);
        let wa = Wide::new((alpha, 0.0), 0);
        let wa2 = wa.times::<M>(wa);
        for idx in 1_u32..=45 {
            let wk = Wide::new((f64::from(idx), 0.0), 0);
            let k2_m_a2 = wk.times::<M>(wk).plus(wa2.negated());
            f_term = wk
                .times::<M>(f_term)
                .plus(p_term)
                .plus(q_term)
                .over::<M>(k2_m_a2);
            coeff = coeff.times::<M>(t2).over::<M>(wk);
            p_term = p_term.over::<M>(wk.plus(wa.negated()));
            q_term = q_term.over::<M>(wk.plus(wa));
            let term0 = coeff.times::<M>(f_term);
            let term1 = coeff.times::<M>(p_term.plus(wk.times::<M>(f_term).negated()));
            s0 = s0.plus(term0);
            s1 = s1.plus(term1);
            if (term0.high() == 0.0 || term0.exponent() < s0.exponent() - 110)
                && (term1.high() == 0.0 || term1.exponent() < s1.exponent() - 110)
            {
                break;
            }
        }
        let mut k_prev = s0;
        let mut k_cur = s1.scale(1).over::<M>(Wide::new((x, 0.0), 0));
        if steps == 0 {
            return k_prev;
        }
        let two_inv_x = Wide::new((2.0, 0.0), 0).over::<M>(Wide::new((x, 0.0), 0));
        for step in 1..steps {
            let order = Wide::new((alpha + f64::from(step), 0.0), 0);
            let k_next = order.times::<M>(two_inv_x).times::<M>(k_cur).plus(k_prev);
            k_prev = k_cur;
            k_cur = k_next;
        }
        k_cur
    }

    /// Strictly positive saddle-point trapezoidal integral for
    /// $(K_{\nu}(x), K_{\nu + 1}(x))$ in `Wide` ($0 \le \nu < 2^{20}, x > 0$).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn k_saddle_pair_wide<M: Multiplier>(nu: f64, x: f64) -> (Wide, Wide) {
        let debye = BesselMath::debye_k_parts::<M>(nu, x);
        let r = Wide::new(debye.r_scaled, debye.scale_exp);
        let wnu = Wide::new((nu, 0.0), 0);
        let wx = Wide::new((x, 0.0), 0);
        // exp(t0) = (nu + r) / x
        let exp_t0 = wnu.plus(r).over::<M>(wx);
        // Choose dyadic step dt <= min(1/8, 0.3 / sqrt(r)) so pi^2 / dt >= 78.95 -> exp(-78.95) < 2^-113.
        let r_approx = r.pair(0).0;
        let dt_target = (0.3 / Root::sqrt(r_approx.max(1.0))).min(0.125);
        // Round dt down to a clean binary fraction so dt has exact f64 representation.
        let dt = f64::from_bits(
            (dt_target.to_bits() & 0xfff0_0000_0000_0000).max(0x3000_0000_0000_0000),
        );
        let e_dt = Power::wide_exp::<M>(dt, 0.0);
        let e_neg_dt = Wide::new((1.0, 0.0), 0).over::<M>(e_dt);
        let two = Wide::new((2.0, 0.0), 0);
        let wdt = Wide::new((dt, 0.0), 0);

        let mut sum0 = Wide::new((1.0, 0.0), 0);
        let mut sum1 = sum0;
        for dir in [false, true] {
            let step_e = if dir { e_neg_dt } else { e_dt };
            let step_inv = if dir { e_dt } else { e_neg_dt };
            let mut eu = step_e;
            let mut emu = step_inv;
            let mut u = if dir { wdt.negated() } else { wdt };
            for _ in 1_u32..=300 {
                // psi(u) = -R*(cosh(u) - 1) - nu*(sinh(u) - u) <= 0
                let cosh_m1 = eu.plus(emu).plus(two.negated()).scale(-1);
                let sinh_mu = eu.plus(emu.negated()).scale(-1).plus(u.negated());
                let psi = r
                    .times::<M>(cosh_m1)
                    .plus(wnu.times::<M>(sinh_mu))
                    .negated();
                let (psi_hi, psi_lo) = psi.pair(0);
                if psi_hi < -85.0 {
                    break;
                }
                let w = Power::wide_exp::<M>(psi_hi, psi_lo);
                sum0 = sum0.plus(w);
                sum1 = sum1.plus(w.times::<M>(eu));
                eu = eu.times::<M>(step_e);
                emu = emu.times::<M>(step_inv);
                u = if dir {
                    u.plus(wdt.negated())
                } else {
                    u.plus(wdt)
                };
            }
        }
        let pref = wdt
            .scale(-1)
            .times::<M>(Power::wide_exp::<M>(debye.phi.0, debye.phi.1));
        (
            pref.times::<M>(sum0),
            pref.times::<M>(exp_t0).times::<M>(sum1),
        )
    }

    /// Cold 256-bit `Quad` entry point for $I_{\nu}(x)$ ($x > 0$, any finite $\nu$).
    #[cold]
    #[inline(never)]
    fn eval_i_quad(nu: f64, x: f64) -> f64 {
        let qx = Quad::from_f64(x);
        if nu >= 0.0 {
            return Self::i_nonneg_quad(Quad::from_f64(nu), qx).round();
        }
        let alpha = Quad::from_f64(-nu);
        let i_pos = Self::i_nonneg_quad(alpha, qx);
        let (k_pos, _) = Self::k_saddle_pair_quad(alpha, qx);
        let (s_pa, _) = alpha.sin_cos_pi();
        let second = TWO_OVER_PI_QUAD.mul(s_pa).mul(k_pos);
        let val = i_pos.add(second);
        let peak = i_pos.exponent().max(second.exponent());
        if !val.is_zero() && peak - val.exponent() > QUAD_CANCEL_LIMIT {
            return f64::NAN;
        }
        val.round()
    }

    /// 256-bit saddle-point trapezoidal integral for $(K_{\nu}(x), K_{\nu + 1}(x))$
    /// ($\nu \ge 0, x > 0$), strictly positive with zero cancellation.
    #[cold]
    #[inline(never)]
    fn k_saddle_pair_quad(nu: Quad, x: Quad) -> (Quad, Quad) {
        let r = x.mul(x).add(nu.mul(nu)).sqrt();
        let exp_t0 = nu.add(r).mul(x.recip());
        let t0 = if nu.is_zero() {
            Quad::ZERO
        } else {
            exp_t0.ln()
        };
        let phi0 = nu.mul(t0).add(r.negated());
        let dt_cap = Quad::from_u64(20).recip();
        let dt_r = Quad::from_u64(5).mul(r.sqrt()).recip();
        let dt = if dt_cap.round() <= dt_r.round() {
            dt_cap
        } else {
            dt_r
        };
        let (mut sum0, mut sum1) = (Quad::ONE, Quad::ONE);
        let e_dt = dt.exp();
        let e_neg_dt = e_dt.recip();
        for dir in [false, true] {
            let (step_e, step_inv) = if dir {
                (e_neg_dt, e_dt)
            } else {
                (e_dt, e_neg_dt)
            };
            let (mut eu, mut emu) = (step_e, step_inv);
            let mut u = if dir { dt.negated() } else { dt };
            for _ in 1_u32..=1200 {
                let cosh_m1 = eu.add(emu).add(Quad::from_u64(2).negated()).scale(-1);
                let sinh_mu = eu.add(emu.negated()).scale(-1).add(u.negated());
                let psi = r.mul(cosh_m1).add(nu.mul(sinh_mu)).negated();
                if psi.round() < -195.0 {
                    break;
                }
                let w = psi.exp();
                sum0 = sum0.add(w);
                sum1 = sum1.add(w.mul(eu));
                eu = eu.mul(step_e);
                emu = emu.mul(step_inv);
                u = if dir { u.add(dt.negated()) } else { u.add(dt) };
            }
        }
        let pref = dt.scale(-1).mul(phi0.exp());
        (pref.mul(sum0), pref.mul(exp_t0).mul(sum1))
    }

    /// 256-bit $I_{\nu}(x)$ for $\nu \ge 0$ and $x > 0$ (positive-term power
    /// series or positive-term CF1 + Wronskian with `k_saddle_pair_quad`).
    fn i_nonneg_quad(nu: Quad, x: Quad) -> Quad {
        if x.round() <= 24.0 || (x.round() <= nu.round() + 12.0 && nu.round() <= 128.0) {
            let half_x = x.scale(-1);
            let t = half_x.mul(half_x);
            let pre = if nu.is_zero() {
                Quad::ONE
            } else {
                nu.mul(half_x.ln())
                    .add(Quad::lgamma_pos(nu.add(Quad::ONE)).negated())
                    .exp()
            };
            let (mut sum, mut term) = (Quad::ONE, Quad::ONE);
            for k in 1_u64..=300 {
                let denom = Quad::from_u64(k).mul(nu.add(Quad::from_u64(k)));
                term = term.mul(t).mul(denom.recip());
                sum = sum.add(term);
                if term.is_zero() || term.exponent() < sum.exponent() - 265 {
                    break;
                }
            }
            return pre.mul(sum);
        }
        let (k0, k1) = Self::k_saddle_pair_quad(nu, x);
        let two_inv_x = x.recip().scale(1);
        let mut d = nu.add(Quad::ONE).mul(two_inv_x).recip();
        let mut c = Quad::ONE.scale(1000);
        let mut ratio = d;
        for k in 2_u64..=1000 {
            let bk = nu.add(Quad::from_u64(k)).mul(two_inv_x);
            d = bk.add(d).recip();
            c = bk.add(c.recip());
            let delta = c.mul(d);
            ratio = ratio.mul(delta);
            let diff = delta.add(Quad::ONE.negated());
            if diff.is_zero() || diff.exponent() < -255 {
                break;
            }
        }
        x.mul(k1.add(ratio.mul(k0))).recip()
    }
}
