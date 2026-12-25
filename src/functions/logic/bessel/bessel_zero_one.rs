//! Fast certified kernels for the hot Bessel orders $\nu \in \lbrace 0, 1\rbrace$:
//! $J_{0}, J_{1}, Y_{0}, Y_{1}, I_{0}, I_{1}, K_{0}, K_{1}$ (`bessel_zero_one.md`).

use super::{
    BesselMath, BesselQuad, Binary, Multiplier, NATURAL_LOGARITHM, Power, Reduction, Tables, Wide,
};

/// Overflow threshold for $I_{0}(x)$ and $I_{1}(x)$ ($I_{1}(714) > 2^{1025}$).
const I_OVERFLOW_X: f64 = 714.0;

/// Underflow threshold for $K_{0}(x)$ and $K_{1}(x)$ ($K_{1}(746) < 2^{-1078}$).
const K_UNDERFLOW_X: f64 = 746.0;

/// Zero-cancellation gate on the fast double-word $(P, Q)$ bracket: below
/// $2^{-8}$ (within $1/256$ of a zero), delegate to 256-bit `BesselQuad` so
/// the $< 2^{-70}$ panel error stays below $2^{-62}$ relative error.
const ZERO_GATE: f64 = f64::from_bits(0x3f70_0000_0000_0000);

/// Fast kernels for Bessel orders $\nu = 0$ and $\nu = 1$ on finite $x > 0$.
#[derive(Clone, Copy, Debug)]
pub struct BesselZeroOne;

impl BesselZeroOne {
    /// $J_{0}(x)$ for finite $x > 0$.
    #[expect(
        clippy::inline_always,
        reason = "Hot nu = 0, 1 Bessel fast paths stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn j0<M: Multiplier>(x: f64) -> f64 {
        if x <= 2.0 {
            if x < f64::from_bits(0x3e40_0000_0000_0000) {
                return 1.0;
            }
            let t = M::two_product(x, x);
            let p = BesselMath::eval_poly_dw::<M, 20, 6>(t, &Tables::BESSEL_J0_SMALL);
            let res = f64::double_sum_norm((1.0, 0.0), M::double_product_norm(t, p));
            return res.0 + res.1;
        }
        Self::finish_jy::<M, false, false>(x)
    }

    /// $J_{1}(x)$ for finite $x > 0$.
    #[expect(
        clippy::inline_always,
        reason = "Hot nu = 0, 1 Bessel fast paths stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn j1<M: Multiplier>(x: f64) -> f64 {
        if x <= 2.0 {
            if x < f64::from_bits(0x3e40_0000_0000_0000) {
                return 0.5 * x;
            }
            let t = M::two_product(x, x);
            let p = BesselMath::eval_poly_dw::<M, 20, 6>(t, &Tables::BESSEL_J1_SMALL);
            let inner = f64::double_sum_norm((1.0, 0.0), M::double_product_norm(t, p));
            let res = M::double_product_norm((0.5 * x, 0.0), inner);
            return res.0 + res.1;
        }
        Self::finish_jy::<M, true, false>(x)
    }

    /// $Y_{0}(x)$ for finite $x > 0$.
    #[expect(
        clippy::inline_always,
        reason = "Hot nu = 0, 1 Bessel fast paths stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn y0<M: Multiplier>(x: f64) -> f64 {
        if x <= 2.0 {
            let ln_x =
                Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(x)).extended::<M>(0.0);
            let ln_half_x = f64::double_difference_norm(ln_x, Tables::LN_2.into());
            let (j0_dw, q0_dw) = if x < f64::from_bits(0x3e40_0000_0000_0000) {
                (
                    (1.0, 0.0),
                    (Tables::BESSEL_Y0_SMALL[0], Tables::BESSEL_Y0_SMALL[1]),
                )
            } else {
                let t = M::two_product(x, x);
                let pj = BesselMath::eval_poly_dw::<M, 20, 6>(t, &Tables::BESSEL_J0_SMALL);
                let j0_val = f64::double_sum_norm((1.0, 0.0), M::double_product_norm(t, pj));
                let q0_val = BesselMath::eval_poly_dw::<M, 21, 6>(t, &Tables::BESSEL_Y0_SMALL);
                (j0_val, q0_val)
            };
            let log_term = M::double_product_norm(
                Tables::BESSEL_TWO_OVER_PI.into(),
                M::double_product_norm(ln_half_x, j0_dw),
            );
            let res = f64::double_sum_norm(log_term, q0_dw);
            let scale = log_term.0.abs().max(q0_dw.0.abs());
            if res.0.abs() < ZERO_GATE * scale {
                return BesselQuad::eval_jy(0.0, x, true);
            }
            return res.0 + res.1;
        }
        Self::finish_jy::<M, false, true>(x)
    }

    /// $Y_{1}(x)$ for finite $x > 0$.
    #[expect(
        clippy::inline_always,
        reason = "Hot nu = 0, 1 Bessel fast paths stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn y1<M: Multiplier>(x: f64) -> f64 {
        if x <= 2.0 {
            if x < f64::from_bits(0x3cb0_0000_0000_0000) {
                let two_over_pi = Wide::new(Tables::BESSEL_TWO_OVER_PI.into(), 0);
                return two_over_pi
                    .over::<M>(Wide::new((x, 0.0), 0))
                    .negated()
                    .round();
            }
            let t = M::two_product(x, x);
            let pj = BesselMath::eval_poly_dw::<M, 20, 6>(t, &Tables::BESSEL_J1_SMALL);
            let inner_j = f64::double_sum_norm((1.0, 0.0), M::double_product_norm(t, pj));
            let j1_dw = M::double_product_norm((0.5 * x, 0.0), inner_j);
            let q1_dw = BesselMath::eval_poly_dw::<M, 21, 6>(t, &Tables::BESSEL_Y1_SMALL);
            let ln_x =
                Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(x)).extended::<M>(0.0);
            let ln_half_x = f64::double_difference_norm(ln_x, Tables::LN_2.into());
            let pole = M::double_divide_norm(Tables::BESSEL_TWO_OVER_PI.into(), (-x, 0.0));
            let log_term = M::double_product_norm(
                Tables::BESSEL_TWO_OVER_PI.into(),
                M::double_product_norm(ln_half_x, j1_dw),
            );
            let poly_term = M::double_product_norm((0.5 * x, 0.0), q1_dw);
            let res = f64::double_sum_norm(pole, f64::double_sum_norm(log_term, poly_term));
            return res.0 + res.1;
        }
        Self::finish_jy::<M, true, true>(x)
    }

    /// $I_{0}(x)$ for finite $x > 0$.
    #[expect(
        clippy::inline_always,
        reason = "Hot nu = 0, 1 Bessel fast paths stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn i0<M: Multiplier>(x: f64) -> f64 {
        if x > I_OVERFLOW_X {
            return f64::INFINITY;
        }
        if x <= 4.0 {
            if x < f64::from_bits(0x3e40_0000_0000_0000) {
                return 1.0;
            }
            let t = M::two_product(x, x);
            let p = BesselMath::eval_poly_dw::<M, 22, 6>(t, &Tables::BESSEL_I0_SMALL);
            let res = f64::double_sum_norm((1.0, 0.0), M::double_product_norm(t, p));
            return res.0 + res.1;
        }
        Self::finish_i::<M, false>(x)
    }

    /// $I_{1}(x)$ for finite $x > 0$.
    #[expect(
        clippy::inline_always,
        reason = "Hot nu = 0, 1 Bessel fast paths stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn i1<M: Multiplier>(x: f64) -> f64 {
        if x > I_OVERFLOW_X {
            return f64::INFINITY;
        }
        if x <= 4.0 {
            if x < f64::from_bits(0x3e40_0000_0000_0000) {
                return 0.5 * x;
            }
            let t = M::two_product(x, x);
            let p = BesselMath::eval_poly_dw::<M, 22, 6>(t, &Tables::BESSEL_I1_SMALL);
            let inner = f64::double_sum_norm((1.0, 0.0), M::double_product_norm(t, p));
            let res = M::double_product_norm((0.5 * x, 0.0), inner);
            return res.0 + res.1;
        }
        Self::finish_i::<M, true>(x)
    }

    /// $K_{0}(x)$ for finite $x > 0$.
    #[expect(
        clippy::inline_always,
        reason = "Hot nu = 0, 1 Bessel fast paths stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn k0<M: Multiplier>(x: f64) -> f64 {
        if x > K_UNDERFLOW_X {
            return 0.0;
        }
        if x <= 2.0 {
            let ln_x =
                Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(x)).extended::<M>(0.0);
            let ln_half_x = f64::double_difference_norm(ln_x, Tables::LN_2.into());
            let (i0_dw, p0_dw) = if x < f64::from_bits(0x3e40_0000_0000_0000) {
                (
                    (1.0, 0.0),
                    (Tables::BESSEL_K0_SMALL[0], Tables::BESSEL_K0_SMALL[1]),
                )
            } else {
                let t = M::two_product(x, x);
                let pi = BesselMath::eval_poly_dw::<M, 22, 6>(t, &Tables::BESSEL_I0_SMALL);
                let i0_val = f64::double_sum_norm((1.0, 0.0), M::double_product_norm(t, pi));
                let p0_val = BesselMath::eval_poly_dw::<M, 21, 6>(t, &Tables::BESSEL_K0_SMALL);
                (i0_val, p0_val)
            };
            let log_term = M::double_product_norm((-ln_half_x.0, -ln_half_x.1), i0_dw);
            let res = f64::double_sum_norm(log_term, p0_dw);
            return res.0 + res.1;
        }
        Self::finish_k::<M, false>(x)
    }

    /// $K_{1}(x)$ for finite $x > 0$.
    #[expect(
        clippy::inline_always,
        reason = "Hot nu = 0, 1 Bessel fast paths stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn k1<M: Multiplier>(x: f64) -> f64 {
        if x > K_UNDERFLOW_X {
            return 0.0;
        }
        if x <= 2.0 {
            if x < f64::from_bits(0x3cb0_0000_0000_0000) {
                return 1.0 / x;
            }
            let t = M::two_product(x, x);
            let pi = BesselMath::eval_poly_dw::<M, 22, 6>(t, &Tables::BESSEL_I1_SMALL);
            let inner_i = f64::double_sum_norm((1.0, 0.0), M::double_product_norm(t, pi));
            let i1_dw = M::double_product_norm((0.5 * x, 0.0), inner_i);
            let p1_dw = BesselMath::eval_poly_dw::<M, 21, 6>(t, &Tables::BESSEL_K1_SMALL);
            let ln_x =
                Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(x)).extended::<M>(0.0);
            let ln_half_x = f64::double_difference_norm(ln_x, Tables::LN_2.into());
            let (phi, plo) = M::double_reciprocal((x, 0.0));
            let pole = phi.fast_two_sum(plo);
            let log_term = M::double_product_norm(ln_half_x, i1_dw);
            let poly_term = M::double_product_norm((0.5 * x, 0.0), p1_dw);
            let res = f64::double_sum_norm(pole, f64::double_sum_norm(log_term, poly_term));
            return res.0 + res.1;
        }
        Self::finish_k::<M, true>(x)
    }

    /// Combine $(P_{\nu}, Q_{\nu})$ with $(\sin\chi, \cos\chi)$ and $\sqrt{2/(\pi x)}$.
    #[expect(
        clippy::inline_always,
        reason = "Hot nu = 0, 1 Bessel fast paths stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn finish_jy<M: Multiplier, const ONE: bool, const IS_Y: bool>(x: f64) -> f64 {
        let nu = if ONE { 1.0 } else { 0.0 };
        let [p, q] = Self::eval_pq::<M, ONE>(x);
        let [s_chi, c_chi] = BesselMath::hankel_phase_sin_cos::<M>(x, nu);
        let bracket = if IS_Y {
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
        if bracket.0.abs() < ZERO_GATE {
            return BesselQuad::eval_jy(nu, x, IS_Y);
        }
        let exp = x.exponent();
        let parity = exp & 1;
        let half = exp >> 1;
        let (rx_hi, rx_lo) = M::double_sqrt((x.scale(parity - exp), 0.0));
        let rx = rx_hi.fast_two_sum(rx_lo);
        let amp = M::double_divide_norm(Tables::BESSEL_SQRT_TWO_OVER_PI.into(), rx);
        let prod = M::double_product_norm(amp, bracket);
        Wide::new(prod, -half).round()
    }

    /// Medium/large-$x$ ($x > 4$) evaluation of $I_{0}$ or $I_{1}$.
    #[expect(
        clippy::inline_always,
        reason = "Hot nu = 0, 1 Bessel fast paths stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn finish_i<M: Multiplier, const ONE: bool>(x: f64) -> f64 {
        let scaled = if x < 64.0 {
            let panel = usize::try_from(x.exponent() - 2).unwrap_or(0);
            let (rhi, rlo) = M::double_reciprocal((x, 0.0));
            let inv_x = rhi.fast_two_sum(rlo);
            let shift = i64::try_from(panel).unwrap_or(0) + 4;
            let s = f64::double_difference_norm(
                (inv_x.0.scale(shift), inv_x.1.scale(shift)),
                (3.0, 0.0),
            );
            let row = if ONE {
                Tables::BESSEL_I1_PANELS
                    .get(panel)
                    .copied()
                    .unwrap_or(Tables::BESSEL_I1_PANELS[3])
            } else {
                Tables::BESSEL_I0_PANELS
                    .get(panel)
                    .copied()
                    .unwrap_or(Tables::BESSEL_I0_PANELS[3])
            };
            BesselMath::eval_poly_dw::<M, 27, 4>(s, &row)
        } else {
            let sum = Self::hankel_ik_64::<M, ONE, false>(x);
            M::double_product_norm(Tables::BESSEL_INV_SQRT_TWO_PI.into(), sum)
        };
        let exp_x = Power::wide_exp::<M>(x, 0.0);
        let (rhi, rlo) = M::double_sqrt((x, 0.0));
        let factor = M::double_divide_norm(scaled, rhi.fast_two_sum(rlo));
        exp_x.times::<M>(Wide::new(factor, 0)).round()
    }

    /// Medium/large-$x$ ($x > 2$) evaluation of $K_{0}$ or $K_{1}$.
    #[expect(
        clippy::inline_always,
        reason = "Hot nu = 0, 1 Bessel fast paths stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn finish_k<M: Multiplier, const ONE: bool>(x: f64) -> f64 {
        let scaled = if x < 64.0 {
            let panel = usize::try_from(x.exponent() - 1).unwrap_or(0);
            let (rhi, rlo) = M::double_reciprocal((x, 0.0));
            let inv_x = rhi.fast_two_sum(rlo);
            let shift = i64::try_from(panel).unwrap_or(0) + 3;
            let s = f64::double_difference_norm(
                (inv_x.0.scale(shift), inv_x.1.scale(shift)),
                (3.0, 0.0),
            );
            let row = if ONE {
                Tables::BESSEL_K1_PANELS
                    .get(panel)
                    .copied()
                    .unwrap_or(Tables::BESSEL_K1_PANELS[4])
            } else {
                Tables::BESSEL_K0_PANELS
                    .get(panel)
                    .copied()
                    .unwrap_or(Tables::BESSEL_K0_PANELS[4])
            };
            BesselMath::eval_poly_dw::<M, 25, 4>(s, &row)
        } else {
            let sum = Self::hankel_ik_64::<M, ONE, true>(x);
            M::double_product_norm(Tables::BESSEL_SQRT_PI_OVER_TWO.into(), sum)
        };
        let exp_neg_x = Power::wide_exp::<M>(-x, 0.0);
        let (rhi, rlo) = M::double_sqrt((x, 0.0));
        let factor = M::double_divide_norm(scaled, rhi.fast_two_sum(rlo));
        exp_neg_x.times::<M>(Wide::new(factor, 0)).round()
    }

    /// Evaluate $P_{\nu}(x)$ and $Q_{\nu}(x)$ for $\nu \in \lbrace 0, 1\rbrace$
    /// on $x > 2$: dyadic panels on $(2, 64)$ and 24-term Hankel on $[64, \infty)$.
    #[expect(
        clippy::inline_always,
        reason = "Hot nu = 0, 1 Bessel fast paths stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn eval_pq<M: Multiplier, const ONE: bool>(x: f64) -> [(f64, f64); 2] {
        if x < 64.0 {
            let panel = usize::try_from(x.exponent() - 1).unwrap_or(0);
            let (rhi, rlo) = M::double_reciprocal((x, 0.0));
            let inv_x = rhi.fast_two_sum(rlo);
            let shift = i64::try_from(panel).unwrap_or(0) + 3;
            let s = f64::double_difference_norm(
                (inv_x.0.scale(shift), inv_x.1.scale(shift)),
                (3.0, 0.0),
            );
            let (p_row, q_row) = if ONE {
                (
                    Tables::BESSEL_P1_PANELS
                        .get(panel)
                        .copied()
                        .unwrap_or(Tables::BESSEL_P1_PANELS[4]),
                    Tables::BESSEL_Q1_PANELS
                        .get(panel)
                        .copied()
                        .unwrap_or(Tables::BESSEL_Q1_PANELS[4]),
                )
            } else {
                (
                    Tables::BESSEL_P0_PANELS
                        .get(panel)
                        .copied()
                        .unwrap_or(Tables::BESSEL_P0_PANELS[4]),
                    Tables::BESSEL_Q0_PANELS
                        .get(panel)
                        .copied()
                        .unwrap_or(Tables::BESSEL_Q0_PANELS[4]),
                )
            };
            return [
                BesselMath::eval_poly_dw::<M, 27, 4>(s, &p_row),
                BesselMath::eval_poly_dw::<M, 27, 4>(s, &q_row),
            ];
        }
        if x >= f64::from_bits(0x46d0_0000_0000_0000) {
            return [(1.0, 0.0), (0.0, 0.0)];
        }
        let (rhi, rlo) = M::double_reciprocal((x, 0.0));
        let inv_8x = (rhi.scale(-3), rlo.scale(-3));
        let four_nu2 = if ONE { 4.0 } else { 0.0 };
        if x >= f64::from_bits(0x4370_0000_0000_0000) {
            let q1 = M::scale_double(four_nu2 - 1.0, inv_8x);
            return [(1.0, 0.0), q1.0.fast_two_sum(q1.1)];
        }
        let mut p_sum = (1.0, 0.0);
        let mut q_sum = (0.0, 0.0);
        let mut term = (1.0, 0.0);
        let mut m = 1_u32;
        while m <= 24 {
            let odd = f64::from(2 * m - 1);
            let num = (M::mul_add(-odd, odd, four_nu2), 0.0);
            let fac =
                M::double_product_norm(num, M::double_divide_norm(inv_8x, (f64::from(m), 0.0)));
            term = M::double_product_norm(term, fac);
            let signed = if (m >> 1) & 1 == 1 {
                (-term.0, -term.1)
            } else {
                term
            };
            if m & 1 == 1 {
                q_sum = f64::double_sum_norm(q_sum, signed);
            } else {
                p_sum = f64::double_sum_norm(p_sum, signed);
            }
            m += 1;
        }
        [p_sum, q_sum]
    }

    /// 20-term Hankel asymptotic sum for $I_{0}, I_{1}, K_{0}, K_{1}$ at $x \ge 64$
    /// (Olver remainder $< 2^{-81}$, $e^{-2x} \le e^{-128} < 2^{-184}$).
    #[expect(
        clippy::inline_always,
        reason = "Hot nu = 0, 1 Bessel fast paths stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn hankel_ik_64<M: Multiplier, const ONE: bool, const IS_K: bool>(x: f64) -> (f64, f64) {
        let four_nu2 = if ONE { 4.0 } else { 0.0 };
        let (rhi, rlo) = M::double_reciprocal((x, 0.0));
        let inv_8x = (rhi.scale(-3), rlo.scale(-3));
        let mut sum = (1.0, 0.0);
        let mut term = (1.0, 0.0);
        let mut m = 1_u32;
        while m <= 20 {
            let odd = f64::from(2 * m - 1);
            let num = (M::mul_add(-odd, odd, four_nu2), 0.0);
            let fac =
                M::double_product_norm(num, M::double_divide_norm(inv_8x, (f64::from(m), 0.0)));
            term = M::double_product_norm(term, fac);
            let signed = if !IS_K && (m & 1 == 1) {
                (-term.0, -term.1)
            } else {
                term
            };
            sum = f64::double_sum_norm(sum, signed);
            m += 1;
        }
        sum
    }
}
