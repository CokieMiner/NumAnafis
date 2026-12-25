//! Shared double-word, gamma-ratio, half-turn trigonometric, and logarithm
//! helpers plus the exact origin evaluator for real associated Legendre kernels
//! (`legendre_math.md`).

use super::{
    Angle, Binary, Gamma, Kernel, Multiplier, NATURAL_LOGARITHM, Power, Reduction, Rounding, Tables,
};

/// $2^{54}$, above which every binary64 value is an exact multiple of 4.
const TWO_POW_54: f64 = f64::from_bits(0x4350_0000_0000_0000);

/// $2^{110}$, above which Stirling ratio corrections are $< 2^{-101}$ for finite exponents.
const TWO_POW_110: f64 = f64::from_bits(0x46d0_0000_0000_0000);

/// $2^{-480}$, below which $\sin(\pi r) = \pi r$ and $\cos(\pi r) = 1$ to $> 950$ bits.
const TWO_POW_NEG_480: f64 = f64::from_bits(0x21f0_0000_0000_0000);

/// $2^{-1021}$, below which halving a positive `f64` rounds subnormal bits.
const TWO_POW_NEG_1021: f64 = f64::from_bits(0x0020_0000_0000_0000);

/// $2^{200}$ for subnormal-safe tiny $\pi r$ scaling.
const TWO_POW_200: f64 = f64::from_bits(0x4c70_0000_0000_0000);

/// Exact origin formula $P_{\nu}^{\mu}(0) = 2^{\mu}\sqrt{\pi}/(\Gamma(a)\Gamma(b))$
/// for all finite $\nu, \mu$ with $a = (\nu' - \mu + 2)/2$, $b = (1 - \nu' - \mu)/2$,
/// dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
pub struct LegendreZero;

impl Kernel for LegendreZero {
    type First = (f64, f64);
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        clippy::too_many_lines,
        reason = "Mod-4 rounded integers in [-3, 2] convert to i32; exact origin formula reads as one cohesive kernel"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(nu_dw: (f64, f64), mu: f64, (): ()) -> f64 {
        if mu <= -180.0 {
            return 0.0;
        }
        // Exact mod-4 split for sin(pi*a) and sin(pi*b) across all |nu'|, |mu| <= f64::MAX.
        let r0 = if nu_dw.0.abs() >= TWO_POW_54 {
            0.0
        } else if nu_dw.0.abs() >= 2.0 {
            M::mul_add(-4.0, Rounding::round(nu_dw.0 * 0.25), nu_dw.0)
        } else {
            nu_dw.0
        };
        let nu_m4 = r0 + nu_dw.1;
        let mu_m4 = if mu.abs() >= TWO_POW_54 {
            0.0
        } else if mu.abs() >= 2.0 {
            M::mul_add(-4.0, Rounding::round(mu * 0.25), mu)
        } else {
            mu
        };
        let (ni, mi) = (Rounding::round(nu_m4), Rounding::round(mu_m4));
        let (nf, mf) = (nu_m4 - ni, mu_m4 - mi);
        let (sin_a, sh_a) = sin_pi_quarter_dw::<M>(
            ((ni as i32) - (mi as i32) + 2).rem_euclid(4),
            nf.two_sum(-mf),
        );
        let (sin_b, sh_b) = sin_pi_quarter_dw::<M>(
            (1 - (ni as i32) - (mi as i32)).rem_euclid(4),
            (-nf).two_sum(-mf),
        );
        let (a_raw, b_raw, a, b) = if nu_dw.0 > 1e300 || mu > 1e300 {
            let (hnu, hmu) = ((0.5 * nu_dw.0, 0.5 * nu_dw.1), (0.5 * mu, 0.0));
            let a = f64::double_sum_norm(f64::double_difference_norm(hnu, hmu), (1.0, 0.0));
            let b = f64::double_difference_norm((0.5, 0.0), f64::double_sum_norm(hnu, hmu));
            (a, b, a, b)
        } else {
            let a_raw =
                f64::double_sum_norm(f64::double_difference_norm(nu_dw, (mu, 0.0)), (2.0, 0.0));
            let b_raw =
                f64::double_difference_norm((1.0, 0.0), f64::double_sum_norm(nu_dw, (mu, 0.0)));
            let (ah, bh) = (
                (0.5 * a_raw.0, 0.5 * a_raw.1),
                (0.5 * b_raw.0, 0.5 * b_raw.1),
            );
            (a_raw, b_raw, ah, bh)
        };
        let a_nonpos = a_raw.0 < 0.0 || (a_raw.0 == 0.0 && a_raw.1 <= 0.0);
        let b_nonpos = b_raw.0 < 0.0 || (b_raw.0 == 0.0 && b_raw.1 <= 0.0);
        if (a_nonpos && sin_a.0 == 0.0) || (b_nonpos && sin_b.0 == 0.0) {
            return 0.0;
        }
        let mu_ln2 = M::scale_double(mu, Tables::LN_2.into());
        let half_lpi = (0.5 * Tables::LOG_PI[0], 0.5 * Tables::LOG_PI[1]);
        let (expo, sign) = if a.0 >= 16.0 && b.0 <= -15.0 {
            if sin_b.0 == 0.0 {
                return 0.0;
            }
            let (sign, abs_sb) = if sin_b.0 < 0.0 {
                (-1.0, (-sin_b.0, -sin_b.1))
            } else {
                (1.0, sin_b)
            };
            let delta = mu.two_sum(-0.5);
            if a.0 >= 1e6 && delta.0.abs() > 1000.0 {
                return if delta.0 > 0.0 {
                    f64::INFINITY.copysign(sign)
                } else {
                    0.0
                };
            }
            let ratio = LegendreMath::log_gamma_ratio::<M>(a, delta);
            let mut lsb = Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(abs_sb.0))
                .extended_sum::<M>(abs_sb.1);
            if sh_b != 0 {
                let shift = M::scale_double(f64::from(sh_b), Tables::LN_2.into());
                lsb = f64::double_sum_norm(lsb, shift);
            }
            let t1 = f64::double_sum_norm(mu_ln2, ratio);
            let t2 = f64::double_difference_norm(lsb, half_lpi);
            (f64::double_sum_norm(t1, t2), sign)
        } else {
            if a.0.abs() >= 1e9 || b.0.abs() >= 1e9 {
                let sign = (if a_nonpos { sin_a.0 } else { 1.0 }) * sin_b.0;
                return if mu < 0.0 || sign == 0.0 {
                    0.0
                } else {
                    f64::INFINITY.copysign(sign)
                };
            }
            let ((la, sa), (lb, sb)) = (
                ln_rgamma_zero::<M>(a_raw, a, a_nonpos, sin_a, sh_a),
                ln_rgamma_zero::<M>(b_raw, b, b_nonpos, sin_b, sh_b),
            );
            if sa * sb == 0.0 {
                return 0.0;
            }
            let s1 = f64::double_sum_norm(mu_ln2, half_lpi);
            let s2 = f64::double_sum_norm(la, lb);
            (f64::double_sum_norm(s1, s2), sa * sb)
        };
        if expo.0 > 715.0 {
            return f64::INFINITY.copysign(sign);
        }
        if expo.0 < -755.0 {
            return 0.0;
        }
        let w = Power::wide_exp::<M>(expo.0, expo.1);
        (if sign < 0.0 { w.negated() } else { w }).round()
    }
}

/// Shared double-word and `Wide` helpers used by `legendre.rs` and
/// `legendre_continuous.rs`.
#[derive(Clone, Copy, Debug)]
pub struct LegendreMath;

impl LegendreMath {
    /// $\ln((1 + x)/(1 - x))$ as a normalized double word for $|x| < 1$
    /// without cancellation near $x = 0$ or $x = \pm 1$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn ln_one_plus_over_minus<M: Multiplier>(x: f64) -> (f64, f64) {
        if x.abs() < 0.015_625 {
            let x2 = M::two_product(x, x);
            let mut sum = (1.0 / 17.0, 0.0);
            for k in (1_u32..=8).rev() {
                let c = M::double_reciprocal((f64::from(2 * k - 1), 0.0));
                sum = f64::double_sum_norm(c, M::double_product(sum, x2));
            }
            let (hi, lo) = M::scale_double(2.0 * x, sum);
            return hi.two_sum(lo);
        }
        let (p_hi, p_lo) = 1.0_f64.two_sum(x);
        let (m_hi, m_lo) = 1.0_f64.two_sum(-x);
        let lp = Reduction::new::<M, NATURAL_LOGARITHM>(p_hi.to_bits()).extended_sum::<M>(p_lo);
        let lm = Reduction::new::<M, NATURAL_LOGARITHM>(m_hi.to_bits()).extended_sum::<M>(m_lo);
        f64::double_difference_norm(lp, lm)
    }

    /// Cancellation-free $\ln(\Gamma(z_{2} + \delta)/\Gamma(z_{2}))$ as a normalized
    /// double word for $z_{2}, z_{2} + \delta \ge 16$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn log_gamma_ratio<M: Multiplier>(z2: (f64, f64), delta: (f64, f64)) -> (f64, f64) {
        if delta.0 == 0.0 && delta.1 == 0.0 {
            return (0.0, 0.0);
        }
        if delta.0.abs() < 0.25 * z2.0 {
            let ln_z2 =
                Reduction::new::<M, NATURAL_LOGARITHM>(z2.0.to_bits()).extended_sum::<M>(z2.1);
            let t1 = M::double_product_norm(delta, ln_z2);
            if z2.0 >= TWO_POW_110 {
                return t1;
            }
            let z1 = f64::double_sum_norm(z2, delta);
            let u_raw = M::double_divide(delta, z2, 1.0 / z2.0);
            let u_dw = u_raw.0.two_sum(u_raw.1);
            let (ln1p_u, ln1p_minus_u) = if u_dw.0.abs() < 0.015_625 {
                let mut acc = (0.0_f64, 0.0_f64);
                for k in (2_u32..=18).rev() {
                    let sign = if k & 1 == 1 { 1.0 } else { -1.0 };
                    let term = M::double_reciprocal((sign * f64::from(k), 0.0));
                    acc = f64::double_sum_norm(term, M::double_product(acc, u_dw));
                }
                let minus_u = M::double_product_norm(M::double_product_norm(u_dw, u_dw), acc);
                (f64::double_sum_norm(u_dw, minus_u), minus_u)
            } else {
                let (a_hi, a_lo) = f64::double_sum_norm((1.0, 0.0), u_dw);
                let l =
                    Reduction::new::<M, NATURAL_LOGARITHM>(a_hi.to_bits()).extended_sum::<M>(a_lo);
                (l, f64::double_difference_norm(l, u_dw))
            };
            let t2 = M::double_product_norm(z2, ln1p_minus_u);
            let dmh = f64::double_difference_norm(delta, (0.5, 0.0));
            let t3 = M::double_product_norm(dmh, ln1p_u);
            let mu1 = Gamma::correction::<M>(z1.0, z1.1);
            let mu2 = Gamma::correction::<M>(z2.0, z2.1);
            let dmu = f64::double_difference_norm(mu1, mu2);
            return f64::double_sum_norm(
                f64::double_sum_norm(t1, t2),
                f64::double_sum_norm(t3, dmu),
            );
        }
        let z1 = f64::double_sum_norm(z2, delta);
        let lg1 = Gamma::lgamma::<M, true>(z1.0, z1.1);
        let lg2 = Gamma::lgamma::<M, true>(z2.0, z2.1);
        f64::double_difference_norm(lg1, lg2)
    }

    /// $(\ln|1/\Gamma(z)|, \text{sign})$ as a double word and $\pm 1$ (or $0$
    /// at nonpositive integers) for moderate $|z| < 10^{9}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn ln_rgamma_dw<M: Multiplier>(z: (f64, f64)) -> ((f64, f64), f64) {
        if (z.0 < 0.0 || (z.0 == 0.0 && z.1 <= 0.0))
            && Rounding::fract(z.0) == 0.0
            && Rounding::fract(z.1) == 0.0
        {
            return ((0.0, 0.0), 0.0);
        }
        let (arg, sign, extra, lg_sign) = if z.0 >= 0.5 {
            (z, 1.0, (0.0, 0.0), -1.0)
        } else if z.0 > 0.0 {
            let lz =
                Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(z.0)).extended_sum::<M>(z.1);
            (f64::double_sum_norm(z, (1.0, 0.0)), 1.0, lz, -1.0)
        } else {
            let [s_dw, _] = Angle::sin_cos_pi_double::<M>(z);
            if s_dw.0 == 0.0 && s_dw.1 == 0.0 {
                return ((0.0, 0.0), 0.0);
            }
            let (sign, abs_s) = if s_dw.0 < 0.0 {
                (-1.0, (-s_dw.0, -s_dw.1))
            } else {
                (1.0, s_dw)
            };
            let ls = Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(abs_s.0))
                .extended_sum::<M>(abs_s.1);
            (
                f64::double_difference_norm((1.0, 0.0), z),
                sign,
                f64::double_difference_norm(ls, Tables::LOG_PI.into()),
                1.0,
            )
        };
        let lg_raw = Gamma::lgamma::<M, true>(arg.0, arg.1);
        let lg = lg_raw.0.two_sum(lg_raw.1);
        let signed_lg = (lg_sign * lg.0, lg_sign * lg.1);
        let val = if extra.0 == 0.0 && extra.1 == 0.0 {
            signed_lg
        } else {
            f64::double_sum_norm(signed_lg, extra)
        };
        (val, sign)
    }
}

/// $(\ln|1/\Gamma(z)|, \text{sign})$ for `LegendreZero` using the precomputed
/// shifted $\sin(\pi z)$ when $z \le 0$ and unhalved $2z$ when $0 < 2z < 2^{-1021}$.
#[expect(
    clippy::inline_always,
    reason = "Origin helper stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn ln_rgamma_zero<M: Multiplier>(
    z_raw: (f64, f64),
    z: (f64, f64),
    nonpos: bool,
    sin_z: (f64, f64),
    sh: i32,
) -> ((f64, f64), f64) {
    if nonpos {
        let (sign, abs_s) = if sin_z.0 < 0.0 {
            (-1.0, (-sin_z.0, -sin_z.1))
        } else {
            (1.0, sin_z)
        };
        let one_m_z = f64::double_difference_norm((1.0, 0.0), z);
        let lg_raw = Gamma::lgamma::<M, true>(one_m_z.0, one_m_z.1);
        let lg = lg_raw.0.two_sum(lg_raw.1);
        let mut ls = Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(abs_s.0))
            .extended_sum::<M>(abs_s.1);
        if sh != 0 {
            ls = f64::double_sum_norm(ls, M::scale_double(f64::from(sh), Tables::LN_2.into()));
        }
        (
            f64::double_sum_norm(lg, f64::double_difference_norm(ls, Tables::LOG_PI.into())),
            sign,
        )
    } else if z_raw.0 < TWO_POW_NEG_1021 {
        let lr = Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(z_raw.0))
            .extended_sum::<M>(z_raw.1);
        (f64::double_difference_norm(lr, Tables::LN_2.into()), 1.0)
    } else {
        LegendreMath::ln_rgamma_dw::<M>(z)
    }
}

/// Exact $\sin(\pi (q/2 + f))$ as `(mantissa_dw, pow2_shift)` where
/// $q \in \lbrace 0, 1, 2, 3\rbrace$ and `two_f` $= 2f \in [-1, 1]$, keeping
/// full 105-bit accuracy down to $f = 2^{-1075}$.
#[expect(
    clippy::inline_always,
    reason = "Tiny quarter-turn selector stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn sin_pi_quarter_dw<M: Multiplier>(q: i32, two_f: (f64, f64)) -> ((f64, f64), i32) {
    let (s, c, sh_s) = if two_f.0.abs() < 2.0 * TWO_POW_NEG_480 {
        if two_f.0 == 0.0 {
            ((0.0, 0.0), (1.0, 0.0), 0)
        } else {
            let half_pi = (0.5 * Tables::PI[0], 0.5 * Tables::PI[1]);
            let p = M::double_product_norm((two_f.0 * TWO_POW_200, two_f.1 * TWO_POW_200), half_pi);
            (p, (1.0, 0.0), -200)
        }
    } else {
        let [s, c] = Angle::sin_cos_pi_double::<M>((0.5 * two_f.0, 0.5 * two_f.1));
        (s, c, 0)
    };
    match q {
        0 => (s, sh_s),
        1 => (c, 0),
        2 => ((-s.0, -s.1), sh_s),
        _ => ((-c.0, -c.1), 0),
    }
}
