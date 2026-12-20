//! Continuous-degree real Hermite function $H_{\nu}(x)$ ($\nu < 0$ or
//! non-integer $\nu > 0$) and origin evaluation $H_{\nu}(0)$
//! (`hermite_continuous.md`).

use super::{
    Angle, Binary, Dekker, Gamma, HermiteCold, HermiteSaddle, Multiplier, NATURAL_LOGARITHM, Power,
    Reduction, Root, Rounding, Tables, Wide,
};

/// $2^{53}$ and $2^{54}$ for exact integer/even-integer parity checks.
const TWO_POW_53: f64 = f64::from_bits(0x4340_0000_0000_0000);
const TWO_POW_54: f64 = f64::from_bits(0x4350_0000_0000_0000);

/// $2^{-110}$: below this $|\nu|$, $c_{0} = 1$, $c_{1} = \nu\sqrt{\pi}$, and
/// $\sqrt{\pi}/\Gamma(-\nu) = -\nu\sqrt{\pi}$ to $> 109$ bits.
const TINY_NU: f64 = f64::from_bits(0x3910_0000_0000_0000);

/// Continuous-degree kernels for real $H_{\nu}(x)$.
#[derive(Clone, Copy, Debug)]
pub struct HermiteContinuous;

impl HermiteContinuous {
    /// Turning-point overflow boundary $\sqrt{2\nu + 3}$ for $\nu > 512$,
    /// scaled to avoid overflow when $\nu > 10^{300}$.
    #[inline]
    pub fn turning_limit(nu: f64) -> f64 {
        if nu > 1e300 {
            Dekker::mul_add(2.0, Root::sqrt(0.5 * nu), 1.0)
        } else {
            Root::sqrt(Dekker::mul_add(2.0, nu, 3.0))
        }
    }

    /// $H_{\nu}(\pm 0)$ for finite nonzero $\nu$: exact signed zero at odd
    /// positive integers, strict underflow for $\nu \le -285$, strict signed
    /// overflow for non-odd-integer $\nu \ge 279$, and double-word gamma
    /// evaluation on $(-285, 279)$.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::float_cmp,
        clippy::inline_always,
        reason = "Exact integer equality tests Rounding::trunc(nu) == nu; nu < 2^54 converts to u64"
    )]
    #[inline(always)]
    pub fn eval_zero<M: Multiplier>(x: f64, nu: f64) -> f64 {
        if nu > 0.0 && Rounding::trunc(nu) == nu && nu < TWO_POW_53 {
            let n = nu as u64;
            if n & 1 == 1 {
                let k = (n - 1) >> 1;
                return 0.0_f64.copysign(if k & 1 == 0 { x } else { -x });
            }
        }
        if nu <= -285.0 {
            return 0.0;
        }
        if nu >= 279.0 {
            let sign = if nu >= TWO_POW_54 {
                1.0
            } else if nu >= TWO_POW_53 {
                if ((nu * 0.5) as u64) & 1 == 0 {
                    1.0
                } else {
                    -1.0
                }
            } else {
                let half = nu * 0.5;
                let rem = M::mul_add(-2.0, Rounding::round(half * 0.5), half).abs();
                if rem < 0.5 { 1.0 } else { -1.0 }
            };
            return f64::INFINITY.copysign(sign);
        }
        origin_c0::<M>(nu).round()
    }

    /// Evaluate $H_{\nu}(x)$ for finite nonzero $x$ and finite $\nu$ that is
    /// either negative or non-integer positive.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::inline_always,
        reason = "Non-integer nu in [0.5, 512] has ceil(nu) in [1, 512]"
    )]
    #[inline(always)]
    pub fn eval<M: Multiplier>(x: f64, nu: f64) -> f64 {
        if nu < 0.0 {
            return eval_negative::<M>(x, -nu);
        }
        if nu > 512.0 {
            return eval_large_pos(x, nu);
        }
        if x > 0.0 {
            if x >= 10.0
                && (x >= 128.0 || x * x >= M::mul_add(2.0, nu, 90.0).max(nu * nu * (1.0 / 16.0)))
            {
                return olver_pos::<M>(x, (nu, 0.0)).round();
            }
            if nu < 0.5 {
                if x <= 1.0 {
                    let (val, cancel) = series_1f1_wide::<M>(x, nu);
                    if cancel <= 6 {
                        return val.round();
                    }
                }
                return HermiteCold::pos_1f1_quad(x, nu);
            }
            let m = Rounding::ceil(nu) as u32;
            let alpha = nu - f64::from(m);
            let (mut h0, mut h1) = neg_pair_wide::<M>(x, -alpha);
            let two_x = Wide::new((x, 0.0), 1);
            let mut peak_exp = h0.exponent().max(h1.exponent());
            for step in 0..m {
                let mu = alpha + f64::from(step);
                let next = two_x
                    .times(h1)
                    .plus(Wide::new((mu, 0.0), 1).times(h0).negated());
                h0 = h1;
                h1 = next;
                if h1.high() != 0.0 && h1.exponent() > peak_exp {
                    peak_exp = h1.exponent();
                }
            }
            if h1.high() == 0.0 || peak_exp - h1.exponent() > 6 {
                return HermiteCold::pos_upward_quad(x, nu, m);
            }
            return h1.round();
        }
        let y = -x;
        if nu <= 16.0 && y >= 12.65 {
            return small_neg_asymp::<M>(y, nu);
        }
        if nu > 320.0 {
            return if y >= 2.0 * Root::sqrt(nu) {
                f64::INFINITY.copysign(inv_gamma_neg_sign(nu))
            } else {
                f64::NAN
            };
        }
        if y >= 28.5 && y >= 2.0 * Root::sqrt(nu) {
            return f64::INFINITY.copysign(inv_gamma_neg_sign(nu));
        }
        let (val, cancel) = series_1f1_wide::<M>(x, nu);
        if cancel <= 6 {
            val.round()
        } else {
            HermiteCold::pos_1f1_quad(x, nu)
        }
    }
}

/// Sign of $1/\Gamma(-\nu)$ for positive non-integer $\nu$: $(-1)^{\lfloor\nu\rfloor + 1}$.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Non-integer positive nu < 2^52 converts exactly to u64 after floor"
)]
#[inline]
fn inv_gamma_neg_sign(nu: f64) -> f64 {
    if (Rounding::floor(nu) as u64) & 1 == 1 {
        1.0
    } else {
        -1.0
    }
}

/// Positive non-integer $\nu > 512$: proved monotone/exponential overflow
/// outside the turning strip, unresolved oscillatory overflow sign inside.
#[cold]
#[inline(never)]
fn eval_large_pos(x: f64, nu: f64) -> f64 {
    if x > 0.0 {
        if x >= HermiteContinuous::turning_limit(nu) {
            f64::INFINITY
        } else {
            f64::NAN
        }
    } else if -x >= 2.0 * Root::sqrt(nu) {
        f64::INFINITY.copysign(inv_gamma_neg_sign(nu))
    } else {
        f64::NAN
    }
}

/// Negative degree $H_{-p}(x)$ for $p > 0$ and finite nonzero $x$ (strictly
/// positive everywhere).
#[expect(
    clippy::inline_always,
    reason = "Negative-degree dispatcher stays inside the FMA-enabled kernel"
)]
#[inline(always)]
fn eval_negative<M: Multiplier>(x: f64, p: f64) -> f64 {
    if x > 0.0 && p >= 285.0 {
        return 0.0;
    }
    if p >= 16.0 {
        return HermiteSaddle::eval::<M>(x, p);
    }
    if x < 0.0 {
        let y = -x;
        if y >= 12.65 {
            small_neg_asymp::<M>(y, -p)
        } else {
            series_1f1_all_pos::<M>(y, p).round()
        }
    } else if x >= 12.0 {
        olver_pos::<M>(x, (-p, 0.0)).round()
    } else {
        if x <= 1.0 {
            let (val, cancel) = series_1f1_wide::<M>(x, -p);
            if cancel <= 4 {
                return val.round();
            }
        }
        HermiteSaddle::shifted_pair::<M>(x, p).1.round()
    }
}

/// Pair $(H_{-p - 1}(x), H_{-p}(x))$ in `Wide` for $p \in (0, 1)$ and $x \in (0, 46)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn neg_pair_wide<M: Multiplier>(x: f64, p: f64) -> (Wide, Wide) {
    if x >= 12.0 {
        (
            olver_pos::<M>(x, (-1.0_f64).fast_two_sum(-p)),
            olver_pos::<M>(x, (-p, 0.0)),
        )
    } else {
        HermiteSaddle::shifted_pair::<M>(x, p)
    }
}

/// Olver alternating asymptotic $H_{\nu}(x) = (2x)^{\nu} F_{2,0}(-\nu/2, (1 - \nu)/2; -1/x^{2})$
/// in `Wide` for $x > 0$ in the asymptotic domain, accepting exact double-word degree `degree`.
#[expect(
    clippy::inline_always,
    reason = "Asymptotic kernel stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn olver_pos<M: Multiplier>(x: f64, degree: (f64, f64)) -> Wide {
    let x_w = Wide::new((x, 0.0), 0);
    let neg_four_x2 = x_w.times(x_w).scale(2).negated();
    let inv_neg_4x2 = Wide::new((1.0, 0.0), 0).over(neg_four_x2);
    let neg_degree = Wide::new(degree, 0).negated();
    let mut sum = Wide::new((1.0, 0.0), 0);
    let mut term = Wide::new((1.0, 0.0), 0);
    for k in 0..400_u32 {
        let f1 = Wide::new((f64::from(2 * k), 0.0), 0).plus(neg_degree);
        let f2 = Wide::new((f64::from(2 * k + 1), 0.0), 0).plus(neg_degree);
        let num = f1.times(f2);
        let den = Wide::new((f64::from(k + 1), 0.0), 0);
        let nxt = term.times(num).over(den).times(inv_neg_4x2);
        if f64::from(2 * k) > degree.0
            && (nxt.high() == 0.0
                || nxt.exponent() > term.exponent()
                || (nxt.exponent() == term.exponent() && nxt.high().abs() > term.high().abs()))
        {
            break;
        }
        term = nxt;
        sum = sum.plus(term);
        if f64::from(2 * k) > degree.0
            && (term.high() == 0.0 || term.exponent() < sum.exponent() - 102)
        {
            break;
        }
    }
    let log_x = Reduction::new::<M, NATURAL_LOGARITHM>(x.to_bits()).extended::<M>(-0.0);
    let (lt_hi, lt_lo) = f64::double_sum(log_x, Tables::LN_2.into());
    let (prod_hi, prod_lo) = M::double_product_norm(degree, lt_hi.two_sum(lt_lo));
    Power::wide_exp::<M>(prod_hi, prod_lo).times(sum)
}

/// Connection asymptotic for $H_{\nu}(-y)$ with $\nu \in (-16, 16) \setminus \lbrace 0\rbrace$
/// and $y \ge 12.65$ ($y^{2} \ge 160$).
#[expect(
    clippy::inline_always,
    reason = "Asymptotic kernel stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn small_neg_asymp<M: Multiplier>(y: f64, nu: f64) -> f64 {
    let inv_gamma = sqrt_pi_over_gamma_neg::<M>(nu);
    if y >= 40.0 {
        return f64::INFINITY.copysign(inv_gamma.high());
    }
    let y2 = M::two_product(y, y);
    let log_y = Reduction::new::<M, NATURAL_LOGARITHM>(y.to_bits()).extended::<M>(-0.0);
    let neg_nu_m1 = (-nu).two_sum(-1.0);
    let prod = M::double_product_norm(neg_nu_m1, log_y);
    let (exp_raw_hi, exp_raw_lo) = f64::double_sum(y2, prod);
    let (exp_hi, exp_lo) = exp_raw_hi.two_sum(exp_raw_lo);
    let y2_w = Wide::new(y2, 0);
    let inv_4y2 = Wide::new((1.0, 0.0), 0).over(y2_w.scale(2));
    let mut sum = Wide::new((1.0, 0.0), 0);
    let mut term = Wide::new((1.0, 0.0), 0);
    for k in 0..300_u32 {
        let f1 = Wide::new(nu.two_sum(f64::from(2 * k + 1)), 0);
        let f2 = Wide::new(nu.two_sum(f64::from(2 * k + 2)), 0);
        let num = f1.times(f2);
        let den = Wide::new((f64::from(k + 1), 0.0), 0);
        let nxt = term.times(num).over(den).times(inv_4y2);
        if f64::from(2 * k + 1) > -nu
            && (nxt.high() == 0.0
                || nxt.exponent() > term.exponent()
                || (nxt.exponent() == term.exponent() && nxt.high().abs() > term.high().abs()))
        {
            break;
        }
        term = nxt;
        sum = sum.plus(term);
        if f64::from(2 * k + 1) > -nu
            && (term.high() == 0.0 || term.exponent() < sum.exponent() - 102)
        {
            break;
        }
    }
    let t2 = inv_gamma
        .times(Power::wide_exp::<M>(exp_hi, exp_lo))
        .times(sum);
    let cos_w = if nu.abs() < TINY_NU {
        Wide::new((1.0, 0.0), 0)
    } else {
        Wide::new(Angle::half_turns::<M>(nu).sine_cosine::<M>()[1], 0)
    };
    let t1 = cos_w.times(olver_pos::<M>(y, (nu, 0.0)));
    let total = t1.plus(t2);
    let peak = t1.exponent().max(t2.exponent());
    if nu > 0.0 && (total.high() == 0.0 || peak - total.exponent() > 6) {
        return HermiteCold::pos_1f1_quad(-y, nu);
    }
    total.round()
}

/// All-positive Kummer $M(a, b, y^{2})$ power series for $H_{-p}(-y)$
/// ($0 < p < 16$, $0 < y < 12.65$, zero cancellation).
#[expect(
    clippy::inline_always,
    reason = "Power series helper stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn series_1f1_all_pos<M: Multiplier>(y: f64, p: f64) -> Wide {
    let c0 = origin_c0::<M>(-p);
    let neg_c1 = origin_c1::<M>(-p).negated();
    let y_w = Wide::new((y, 0.0), 0);
    let z_w = y_w.times(y_w);
    let (s1, _) = wide_1f1(Wide::new((p, 0.0), -1), 0.5, z_w, 0.0);
    let (s2, _) = wide_1f1(Wide::new(1.0_f64.two_sum(p), -1), 1.5, z_w, 0.0);
    c0.times(s1).plus(neg_c1.times(y_w).times(s2))
}

/// Convergent Kummer $M(a, b, x^{2})$ power series for $H_{\nu}(x)$ in `Wide`,
/// returning `(value, cancellation_bits)`.
#[expect(
    clippy::inline_always,
    reason = "Power series helper stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn series_1f1_wide<M: Multiplier>(x: f64, nu: f64) -> (Wide, i64) {
    let c0 = origin_c0::<M>(nu);
    let c1 = origin_c1::<M>(nu);
    let x_w = Wide::new((x, 0.0), 0);
    let z_w = x_w.times(x_w);
    let min_k = if nu > 0.0 { 0.5 * nu } else { 0.0 };
    let (s1, p1_exp) = wide_1f1(Wide::new((-nu, 0.0), -1), 0.5, z_w, min_k);
    let (s2, p2_exp) = wide_1f1(Wide::new(1.0_f64.two_sum(-nu), -1), 1.5, z_w, min_k);
    let e_term = c0.times(s1);
    let o_term = c1.times(x_w).times(s2);
    let val = e_term.plus(o_term);
    let e_peak = if c0.high() == 0.0 {
        i64::MIN >> 2
    } else {
        c0.exponent() + p1_exp
    };
    let o_peak = if c1.high() == 0.0 {
        i64::MIN >> 2
    } else {
        c1.exponent() + x_w.exponent() + p2_exp
    };
    let peak = e_peak.max(o_peak);
    let cancel = if val.high() == 0.0 {
        128
    } else {
        peak - val.exponent()
    };
    (val, cancel)
}

/// Kummer $M(a, b, z)$ in `Wide`, returning `(sum, peak_exponent)`.
#[expect(
    clippy::inline_always,
    reason = "Inner series loop stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn wide_1f1(mut a_w: Wide, b: f64, z: Wide, min_k: f64) -> (Wide, i64) {
    let mut sum = Wide::new((1.0, 0.0), 0);
    let mut term = Wide::new((1.0, 0.0), 0);
    let mut peak_exp = 0_i64;
    let one_w = Wide::new((1.0, 0.0), 0);
    let stop_k = min_k.max(z.round()) + 2.0;
    for k in 0..2000_u32 {
        let den = Wide::new((b + f64::from(k), 0.0), 0).times(Wide::new((f64::from(k + 1), 0.0), 0));
        term = term.times(a_w).times(z).over(den);
        if term.high() != 0.0 {
            sum = sum.plus(term);
            if term.exponent() > peak_exp {
                peak_exp = term.exponent();
            }
        }
        a_w = a_w.plus(one_w);
        if f64::from(k) > stop_k && (term.high() == 0.0 || term.exponent() < peak_exp - 110) {
            break;
        }
    }
    (sum, peak_exp)
}

/// $H_{\nu}(0) = 2^{\nu}\sqrt{\pi}/\Gamma((1 - \nu)/2)$ in `Wide` for
/// $-285 < \nu \le 320$.
#[expect(
    clippy::inline_always,
    reason = "Origin prefactor stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn origin_c0<M: Multiplier>(nu: f64) -> Wide {
    if nu.abs() < TINY_NU {
        return Wide::new((1.0, 0.0), 0);
    }
    let scale_ln2 = M::scale_double(nu, Tables::LN_2.into());
    if nu < 0.0 {
        let (arg, arg_lo) = 0.5_f64.two_sum(-0.5 * nu);
        let lg = Gamma::lgamma::<M, true>(arg, arg_lo);
        let (e_hi, e_lo) = f64::double_difference(scale_ln2, lg);
        let (n_hi, n_lo) = e_hi.two_sum(e_lo);
        Power::wide_exp::<M>(n_hi, n_lo).times(Wide::new(Tables::SQRT_PI.into(), 0))
    } else {
        let [_, cos_w] = Angle::half_turns::<M>(nu * 0.5).sine_cosine::<M>();
        if cos_w.0 == 0.0 {
            return Wide::new((0.0, 0.0), 0);
        }
        let (arg, arg_lo) = 0.5_f64.two_sum(0.5 * nu);
        let lg = Gamma::lgamma::<M, true>(arg, arg_lo);
        let (e_hi, e_lo) = f64::double_sum(scale_ln2, lg);
        let (n_hi, n_lo) = e_hi.two_sum(e_lo);
        Power::wide_exp::<M>(n_hi, n_lo)
            .times(Wide::new(cos_w, 0))
            .times(Wide::new(Tables::TWO_OVER_ROOT_PI.into(), -1))
    }
}

/// $H_{\nu}'(0) = -2^{\nu + 1}\sqrt{\pi}/\Gamma(-\nu/2)$ in `Wide` for
/// $-285 < \nu \le 320$.
#[expect(
    clippy::inline_always,
    reason = "Origin prefactor stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn origin_c1<M: Multiplier>(nu: f64) -> Wide {
    if nu.abs() < TINY_NU {
        return Wide::new((nu, 0.0), 0).times(Wide::new(Tables::SQRT_PI.into(), 0));
    }
    let scale_ln2 = M::scale_double(nu, Tables::LN_2.into());
    if nu < 0.0 {
        let p = -nu;
        if p < 1.0 {
            let (arg, arg_lo) = 1.0_f64.fast_two_sum(0.5 * p);
            let lg = Gamma::lgamma::<M, true>(arg, arg_lo);
            let (e_hi, e_lo) = f64::double_difference(scale_ln2, lg);
            let (n_hi, n_lo) = e_hi.two_sum(e_lo);
            Power::wide_exp::<M>(n_hi, n_lo)
                .times(Wide::new((-p, 0.0), 0))
                .times(Wide::new(Tables::SQRT_PI.into(), 0))
        } else {
            let lg = Gamma::lgamma::<M, false>(0.5 * p, 0.0);
            let shifted_nu = nu.two_sum(1.0);
            let shifted_ln2 = M::double_product_norm(shifted_nu, Tables::LN_2.into());
            let (e_hi, e_lo) = f64::double_difference(shifted_ln2, lg);
            let (n_hi, n_lo) = e_hi.two_sum(e_lo);
            Power::wide_exp::<M>(n_hi, n_lo)
                .times(Wide::new(Tables::SQRT_PI.into(), 0))
                .negated()
        }
    } else {
        let [sin_w, _] = Angle::half_turns::<M>(nu * 0.5).sine_cosine::<M>();
        if sin_w.0 == 0.0 {
            return Wide::new((0.0, 0.0), 0);
        }
        let (arg, arg_lo) = 1.0_f64.two_sum(0.5 * nu);
        let lg = Gamma::lgamma::<M, true>(arg, arg_lo);
        let (e_hi, e_lo) = f64::double_sum(scale_ln2, lg);
        let (n_hi, n_lo) = e_hi.two_sum(e_lo);
        Power::wide_exp::<M>(n_hi, n_lo)
            .times(Wide::new(sin_w, 0))
            .times(Wide::new(Tables::TWO_OVER_ROOT_PI.into(), 0))
    }
}

/// $\sqrt{\pi}/\Gamma(-\nu)$ in `Wide` for $\nu \in (-16, 16) \setminus \lbrace 0\rbrace$.
#[expect(
    clippy::inline_always,
    reason = "Connection prefactor stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn sqrt_pi_over_gamma_neg<M: Multiplier>(nu: f64) -> Wide {
    if nu.abs() < TINY_NU {
        return Wide::new((-nu, 0.0), 0).times(Wide::new(Tables::SQRT_PI.into(), 0));
    }
    if nu < 0.0 {
        let p = -nu;
        if p < 1.0 {
            let (arg, arg_lo) = 1.0_f64.fast_two_sum(p);
            let lg = Gamma::lgamma::<M, true>(arg, arg_lo);
            Power::wide_exp::<M>(-lg.0, -lg.1)
                .times(Wide::new((p, 0.0), 0))
                .times(Wide::new(Tables::SQRT_PI.into(), 0))
        } else {
            let lg = Gamma::lgamma::<M, false>(p, 0.0);
            Power::wide_exp::<M>(-lg.0, -lg.1)
                .times(Wide::new(Tables::SQRT_PI.into(), 0))
        }
    } else {
        let [sin_w, _] = Angle::half_turns::<M>(nu).sine_cosine::<M>();
        let (arg, arg_lo) = 1.0_f64.two_sum(nu);
        let lg = Gamma::lgamma::<M, true>(arg, arg_lo);
        Power::wide_exp::<M>(lg.0, lg.1)
            .times(Wide::new(sin_w, 0))
            .times(Wide::new(Tables::TWO_OVER_ROOT_PI.into(), -1))
            .negated()
    }
}
