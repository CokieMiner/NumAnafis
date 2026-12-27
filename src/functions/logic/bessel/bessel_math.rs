//! Shared polynomial, Hankel, Temme, and Debye helpers for the real Bessel
//! kernels (`bessel_math.md`).

use super::{
    Angle, Binary, Multiplier, NATURAL_BASE, NATURAL_LOGARITHM, Power, Reduction, Root, Rounding,
    Tables, Wide,
};

/// $2^{53}$, above which every binary64 value is an even integer.
const TWO_POW_53: f64 = f64::from_bits(0x4340_0000_0000_0000);

/// Debye saddle-point components for $K_{\nu}(x)$ and $I_{\nu}(x)$:
/// $\phi_{K} = \nu\operatorname{arsinh}(\nu/x) - R$ and $R = r 2^{e}$.
#[derive(Clone, Copy, Debug)]
pub struct DebyeParts {
    /// Debye exponent $\phi_{K}$ as a double word.
    pub phi: (f64, f64),
    /// Scaled $R = \sqrt{x^{2} + \nu^{2}} \cdot 2^{-e}$ as a double word.
    pub r_scaled: (f64, f64),
    /// Binary scaling exponent $e = \max(e_{x}, e_{\nu})$.
    pub scale_exp: i64,
}

/// Shared Bessel-specific double-word and `Wide` helpers.
#[derive(Clone, Copy, Debug)]
pub struct BesselMath;

impl BesselMath {
    /// Evaluate a certified polynomial row on double-word argument `arg`:
    /// the first `DW` coefficients are stored as `[hi, lo]` pairs in
    /// `row[0..2*DW]`, followed by single-word `f64` coefficients `row[2*DW..N]`.
    #[expect(
        clippy::indexing_slicing,
        clippy::inline_always,
        reason = "Loop indices stay strictly within 0..N; unrolled evaluator stays in FMA dispatcher"
    )]
    #[inline(always)]
    pub fn eval_poly_dw<M: Multiplier, const N: usize, const DW: usize>(
        arg: (f64, f64),
        row: &[f64; N],
    ) -> (f64, f64) {
        let mut tail = 0.0;
        let mut idx = N;
        while idx > 2 * DW {
            idx -= 1;
            tail = M::mul_add(tail, arg.0, row[idx]);
        }
        let mut acc = (tail, 0.0);
        let mut dw_idx = DW;
        while dw_idx > 0 {
            dw_idx -= 1;
            let prod = M::double_product_norm(acc, arg);
            acc = f64::double_sum_norm(prod, (row[2 * dw_idx], row[2 * dw_idx + 1]));
        }
        acc
    }

    /// $(\sin\chi, \cos\chi)$ as double words for
    /// $\chi = x - \frac{\nu\pi}{2} - \frac{\pi}{4}$, valid for all finite
    /// $x > 0$ (up to `f64::MAX`) and all finite $\nu$.
    #[expect(
        clippy::inline_always,
        reason = "Called by hot nu = 0, 1 Bessel fast paths inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn hankel_phase_sin_cos<M: Multiplier>(x: f64, nu: f64) -> [(f64, f64); 2] {
        let [sx, cx] = Angle::reduce::<M, NATURAL_BASE>(x).sine_cosine_double::<M>();
        let nu_mod4 = if nu.abs() >= TWO_POW_53 * 2.0 {
            0.0
        } else {
            M::mul_add(-4.0, Rounding::round(nu * 0.25), nu)
        };
        let shift = (-0.5 * nu_mod4).two_sum(-0.25);
        let [sp, cp] = Angle::sin_cos_pi_double::<M>(shift);
        let sin_chi = f64::double_sum_norm(
            M::double_product_norm(sx, cp),
            M::double_product_norm(cx, sp),
        );
        let cos_chi = f64::double_difference_norm(
            M::double_product_norm(cx, cp),
            M::double_product_norm(sx, sp),
        );
        [sin_chi, cos_chi]
    }

    /// Temme's even functions $\Gamma_{1}(\alpha)$ and $\Gamma_{2}(\alpha)$
    /// for $|\alpha| \le 1/2$ as normalized double words (error $< 2^{-104}$).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn temme_gamma12<M: Multiplier>(alpha: f64) -> ((f64, f64), (f64, f64)) {
        let a2 = M::two_product(alpha, alpha);
        let mut g1 = (0.0, 0.0);
        let mut g2 = (0.0, 0.0);
        for (&c1, &c2) in Tables::BESSEL_TEMME_G1
            .iter()
            .zip(&Tables::BESSEL_TEMME_G2)
            .rev()
        {
            g1 = f64::double_sum_norm(M::double_product_norm(g1, a2), c1.into());
            g2 = f64::double_sum_norm(M::double_product_norm(g2, a2), c2.into());
        }
        (g1, g2)
    }

    /// $(\cosh(\alpha\mu), \sinh(\alpha\mu)/\alpha)$ as double words for
    /// Temme's $Y_{\alpha}$ and $K_{\alpha}$ series without cancellation near
    /// $\alpha = 0$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn temme_cosh_sinh_ratio<M: Multiplier>(
        alpha: f64,
        mu: (f64, f64),
    ) -> ((f64, f64), (f64, f64), (f64, f64)) {
        let amu = M::double_product_norm((alpha, 0.0), mu);
        let (cosh_amu, sinh_over_a) = if alpha == 0.0 {
            ((1.0, 0.0), mu)
        } else if amu.0.abs() < 0.015_625 {
            let s2 = M::double_product_norm(amu, amu);
            let mut ch = (1.0, 0.0);
            let mut sh_r = (1.0, 0.0);
            let mut ct = (1.0, 0.0);
            let mut st = (1.0, 0.0);
            for idx in 1_u32..=8 {
                let d1 = f64::from((2 * idx - 1) * (2 * idx));
                let d2 = f64::from((2 * idx) * (2 * idx + 1));
                ct = M::double_divide_norm(M::double_product_norm(ct, s2), (d1, 0.0));
                st = M::double_divide_norm(M::double_product_norm(st, s2), (d2, 0.0));
                ch = f64::double_sum_norm(ch, ct);
                sh_r = f64::double_sum_norm(sh_r, st);
            }
            (ch, M::double_product_norm(sh_r, mu))
        } else {
            let ep = Power::wide_exp::<M>(amu.0, amu.1);
            let em = Wide::new((1.0, 0.0), 0).over::<M>(ep);
            let ch = ep.plus(em).scale(-1).pair(0);
            let sh = ep
                .plus(em.negated())
                .scale(-1)
                .over::<M>(Wide::new((alpha, 0.0), 0))
                .pair(0);
            (ch, sh)
        };
        (amu, cosh_amu, sinh_over_a)
    }

    /// Hankel asymptotic $(P(\nu, x), Q(\nu, x))$ as double words when Olver's
    /// bound (DLMF 10.17.13 for $|\nu| < 79.5$, or DLMF 10.17.14–15 with
    /// $\nu^{2}/(2x) \le 1$ for $|\nu| \ge 79.5$) drops below $2^{-104}$ within
    /// 80 terms without intermediate term swelling.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn hankel_pq_dw<M: Multiplier>(nu: f64, x: f64) -> Option<[(f64, f64); 2]> {
        if x < 2.0 {
            return None;
        }
        let nu_abs = nu.abs();
        let olver_general = nu_abs >= 79.5;
        let ratio = (nu_abs / x) * nu_abs;
        if olver_general && ratio > 2.0 {
            return None;
        }
        if x >= f64::from_bits(0x4810_0000_0000_0000)
            && ratio < f64::from_bits(0x38f0_0000_0000_0000)
        {
            return Some([(1.0, 0.0), (0.0, 0.0)]);
        }
        let scale_exp = (nu_abs.exponent() - 400).max(0);
        let nu_s = nu_abs.scale(-scale_exp);
        let x_s = x.scale(-2 * scale_exp);
        let four_nu2 = M::scale_double(4.0, M::two_product(nu_s, nu_s));
        let (hi, lo) = M::double_reciprocal((x_s, 0.0));
        let inv_8x = (hi.scale(-3), lo.scale(-3));
        let mut p_sum = (1.0, 0.0);
        let mut q_sum = (0.0, 0.0);
        let mut term = (1.0, 0.0);
        let mut prev_abs = f64::INFINITY;
        let threshold = nu_abs + 0.5;
        let stop_tol = if olver_general {
            f64::from_bits(0x3900_0000_0000_0000) // 2^-111: 2*chi(80)*exp(pi/2)*2^-111 < 2^-104
        } else {
            f64::from_bits(0x3970_0000_0000_0000) // 2^-104: DLMF 10.17.13 exact alternating bound
        };
        let mut m = 1_u32;
        while m <= 80 {
            let odd = f64::from(2 * m - 1).scale(-scale_exp);
            let num = f64::double_difference_norm(four_nu2, M::two_product(odd, odd));
            let factor =
                M::double_product_norm(num, M::double_divide_norm(inv_8x, (f64::from(m), 0.0)));
            term = M::double_product_norm(term, factor);
            let cur_abs = term.0.abs();
            if cur_abs > 4.0 {
                return None;
            }
            let certified = olver_general || f64::from(m) > threshold;
            if certified && cur_abs > prev_abs {
                return None;
            }
            if certified && cur_abs < stop_tol {
                return Some([p_sum, q_sum]);
            }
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
            if certified {
                prev_abs = cur_abs;
            }
            m += 1;
        }
        None
    }

    /// Hankel asymptotic sum for $K_{\nu}$ (`is_k = true`, $+a_{m}/x^{m}$) or
    /// $I_{\nu}$ (`is_k = false`, $(-1)^{m}a_{m}/x^{m}$). Returns `None` if
    /// terms swell past $4$ or do not reach $2^{-104}$ before optimal truncation.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn hankel_ik_dw<M: Multiplier>(nu: f64, x: f64, is_k: bool) -> Option<(f64, f64)> {
        if x < if is_k { 2.0 } else { 38.0 } || nu.abs() >= 79.5 {
            return None;
        }
        if x >= f64::from_bits(0x4810_0000_0000_0000) {
            return Some((1.0, 0.0));
        }
        let four_nu2 = M::scale_double(4.0, M::two_product(nu, nu));
        let (hi, lo) = M::double_reciprocal((x, 0.0));
        let inv_8x = (hi.scale(-3), lo.scale(-3));
        let mut sum = (1.0, 0.0);
        let mut term = (1.0, 0.0);
        let mut prev_abs = f64::INFINITY;
        let threshold = nu.abs() + 0.5;
        let mut m = 1_u32;
        while m <= 80 {
            let odd = f64::from(2 * m - 1);
            let num = f64::double_difference_norm(four_nu2, M::two_product(odd, odd));
            let factor =
                M::double_product_norm(num, M::double_divide_norm(inv_8x, (f64::from(m), 0.0)));
            term = M::double_product_norm(term, factor);
            let cur_abs = term.0.abs();
            if cur_abs > 4.0 {
                return None;
            }
            let past_turn = f64::from(m) > threshold;
            if past_turn && cur_abs > prev_abs {
                return None;
            }
            if past_turn && cur_abs < f64::from_bits(0x3970_0000_0000_0000) {
                return Some(sum);
            }
            let signed = if !is_k && (m & 1 == 1) {
                (-term.0, -term.1)
            } else {
                term
            };
            sum = f64::double_sum_norm(sum, signed);
            if past_turn {
                prev_abs = cur_abs;
            }
            m += 1;
        }
        None
    }

    /// Debye saddle-point exponent
    /// $\phi_{K}(\nu, x) = -\sqrt{x^{2} + \nu^{2}} + \nu\operatorname{arsinh}(\nu/x)$
    /// for $\nu \ge 0, x > 0$, plus scaled $R = \sqrt{x^{2} + \nu^{2}} \cdot 2^{-e}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn debye_k_parts<M: Multiplier>(nu: f64, x: f64) -> DebyeParts {
        if nu == 0.0 {
            let e = x.exponent();
            return DebyeParts {
                phi: (-x, 0.0),
                r_scaled: (x.scale(-e), 0.0),
                scale_exp: e,
            };
        }
        let nu_exp = nu.exponent();
        let x_exp = x.exponent();
        if nu_exp - x_exp > 60 {
            let ln_nu =
                Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(nu)).extended::<M>(0.0);
            let ln_x =
                Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(x)).extended::<M>(0.0);
            let ln_ratio = f64::double_sum_norm(
                f64::double_difference_norm(ln_nu, ln_x),
                Tables::LN_2.into(),
            );
            let phi_per_nu = f64::double_difference_norm(ln_ratio, (1.0, 0.0));
            let nu_scaled = nu.scale(-nu_exp);
            let phi_scaled = M::double_product_norm((nu_scaled, 0.0), phi_per_nu);
            return DebyeParts {
                phi: (phi_scaled.0.scale(nu_exp), phi_scaled.1.scale(nu_exp)),
                r_scaled: (nu_scaled, 0.0),
                scale_exp: nu_exp,
            };
        }
        if x_exp - nu_exp > 60 {
            let nu_sq_over_x = Wide::new((nu, 0.0), 0)
                .times::<M>(Wide::new((nu, 0.0), 0))
                .over::<M>(Wide::new((x, 0.0), 0))
                .pair(0);
            return DebyeParts {
                phi: f64::double_sum_norm((-x, 0.0), nu_sq_over_x),
                r_scaled: (x.scale(-x_exp), 0.0),
                scale_exp: x_exp,
            };
        }
        let scale_exp = nu_exp.max(x_exp);
        let ns = nu.scale(-scale_exp);
        let xs = x.scale(-scale_exp);
        let (rhi, rlo) = M::double_sqrt(f64::double_sum_norm(
            M::two_product(xs, xs),
            M::two_product(ns, ns),
        ));
        let r_scaled = rhi.fast_two_sum(rlo);
        let ratio = M::double_divide_norm((ns, 0.0), (xs, 0.0));
        let t0_base = Self::asinh_pos_dw::<M>(ratio.0);
        let denom = M::double_divide_norm(r_scaled, (xs, 0.0));
        let t0 = f64::double_sum_norm(t0_base, M::double_divide_norm((ratio.1, 0.0), denom));
        let nu_t0 = M::double_product_norm((ns, 0.0), t0);
        let phi_scaled = f64::double_difference_norm(nu_t0, r_scaled);
        DebyeParts {
            phi: (phi_scaled.0.scale(scale_exp), phi_scaled.1.scale(scale_exp)),
            r_scaled,
            scale_exp,
        }
    }

    /// Positive Debye exponent
    /// $\nu(\operatorname{arcosh}(\nu/x) - \sqrt{1 - (x/\nu)^{2}})$ for
    /// $0 < x < \nu$ (rigorous lower bound on $-\ln|J_{\nu}(x)|$ and
    /// $\ln|Y_{\nu}(x)|$).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn debye_jy_exponent_approx<M: Multiplier>(nu: f64, x: f64) -> f64 {
        let u = x / nu;
        if u >= 1.0 {
            return 0.0;
        }
        let s = Root::sqrt((1.0 - u) * (1.0 + u));
        let arcosh = if u < 1e-100 {
            let ln_u = Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(u))
                .extended::<M>(0.0)
                .0;
            Tables::LN_2[0] - ln_u
        } else {
            let arg = (1.0 + s) / u;
            Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(arg))
                .extended::<M>(0.0)
                .0
        };
        nu * (arcosh - s)
    }

    /// $\operatorname{arsinh}(y)$ as a double word for $y \ge 0$, without
    /// overflow for huge $y$ or cancellation for tiny $y$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn asinh_pos_dw<M: Multiplier>(y: f64) -> (f64, f64) {
        if y == 0.0 {
            return (0.0, 0.0);
        }
        if y < f64::from_bits(0x3e50_0000_0000_0000) {
            let y2 = M::two_product(y, y);
            let y3 = M::double_product_norm(y2, (y, 0.0));
            let c3 = M::double_divide_norm(y3, (-6.0, 0.0));
            let y5 = M::double_product_norm(y3, y2);
            let c5 = M::double_divide_norm(M::scale_double(3.0, y5), (40.0, 0.0));
            return f64::double_sum_norm((y, 0.0), f64::double_sum_norm(c3, c5));
        }
        if y >= f64::from_bits(0x4360_0000_0000_0000) {
            let ln_y =
                Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(y)).extended::<M>(0.0);
            return f64::double_sum_norm(ln_y, Tables::LN_2.into());
        }
        let y2 = M::two_product(y, y);
        let (rhi, rlo) = M::double_sqrt(f64::double_sum_norm(y2, (1.0, 0.0)));
        let sum = f64::double_sum_norm((y, 0.0), rhi.fast_two_sum(rlo));
        let ln_hi =
            Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(sum.0)).extended::<M>(0.0);
        f64::double_sum_norm(ln_hi, (sum.1 / sum.0, 0.0))
    }
}
