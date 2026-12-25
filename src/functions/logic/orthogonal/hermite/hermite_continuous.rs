//! Continuous-degree real Hermite function $H_{\nu}(x)$ ($\nu < 0$ or
//! non-integer $\nu > 0$) and origin evaluation $H_{\nu}(0)$
//! (`hermite_continuous.md`).

use super::{
    Angle, Binary, Gamma, Kernel, Multiplier, NATURAL_LOGARITHM, Pos1f1Quad, PosUpwardQuad, Power,
    Reduction, Root, Rounding, SaddleEval, SaddleShiftedPair, Tables, Wide,
};

/// $2^{53}$ and $2^{54}$ for exact integer/even-integer parity checks.
const TWO_POW_53: f64 = f64::from_bits(0x4340_0000_0000_0000);
const TWO_POW_54: f64 = f64::from_bits(0x4350_0000_0000_0000);

/// $2^{-110}$: below this $|\nu|$, $c_{0} = 1$, $c_{1} = \nu\sqrt{\pi}$, and
/// $\sqrt{\pi}/\Gamma(-\nu) = -\nu\sqrt{\pi}$ to $> 109$ bits.
const TINY_NU: f64 = f64::from_bits(0x3910_0000_0000_0000);

/// Continuous-degree kernels for real $H_{\nu}(x)$, dispatched out of line
/// through `Kernel::evaluate_outlined` so integer $H_{n}$ stays compact.
#[derive(Clone, Copy, Debug)]
pub struct HermiteContinuous;

impl Kernel for HermiteContinuous {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    /// Evaluate $H_{\nu}(x)$ for finite nonzero $x$ and finite $\nu$ that is
    /// either negative or non-integer positive.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::inline_always,
        clippy::too_many_lines,
        reason = "Non-integer nu in [0.5, 512] has ceil(nu) in [1, 512]; all continuous regimes dispatch linearly in one kernel"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu: f64, (): ()) -> f64 {
        if nu < 0.0 {
            let p = -nu;
            if x > 0.0 && p >= 285.0 {
                return 0.0;
            }
            if p >= 16.0 {
                return SaddleEval::evaluate_cold(x, p, ());
            }
            if x < 0.0 {
                let y = -x;
                return if y >= 12.65 {
                    SmallNegAsymp::evaluate_cold(y, -p, ())
                } else {
                    Series1f1Wide::evaluate_cold(x, -p, ()).0.round()
                };
            }
            if x >= 12.0 {
                return OlverPos::evaluate_cold(x, (-p, 0.0), ()).round();
            }
            if x <= 1.0 {
                let (val, cancel) = Series1f1Wide::evaluate_cold(x, -p, ());
                if cancel <= 4 {
                    return val.round();
                }
            }
            return SaddleShiftedPair::evaluate_cold(x, p, ()).1.round();
        }
        if nu > 512.0 {
            return if x > 0.0 {
                let turning = if nu > 1e300 {
                    M::mul_add(2.0, Root::sqrt(0.5 * nu), 1.0)
                } else {
                    Root::sqrt(M::mul_add(2.0, nu, 3.0))
                };
                if x >= turning {
                    f64::INFINITY
                } else {
                    f64::NAN
                }
            } else if -x >= 2.0 * Root::sqrt(nu) {
                f64::INFINITY.copysign(if (Rounding::floor(nu) as u64) & 1 == 1 {
                    1.0
                } else {
                    -1.0
                })
            } else {
                f64::NAN
            };
        }
        if x > 0.0 {
            if x >= 10.0
                && (x >= 128.0 || x * x >= M::mul_add(2.0, nu, 90.0).max(nu * nu * (1.0 / 16.0)))
            {
                return OlverPos::evaluate_cold(x, (nu, 0.0), ()).round();
            }
            if nu < 0.5 {
                if x <= 1.0 {
                    let (val, cancel) = Series1f1Wide::evaluate_cold(x, nu, ());
                    if cancel <= 6 {
                        return val.round();
                    }
                }
                return Pos1f1Quad::evaluate_cold(x, nu, ());
            }
            let m = Rounding::ceil(nu) as u32;
            let alpha = nu - f64::from(m);
            let p = -alpha;
            let (mut h0, mut h1) = if x >= 12.0 {
                (
                    OlverPos::evaluate_cold(x, (-1.0_f64).fast_two_sum(-p), ()),
                    OlverPos::evaluate_cold(x, (-p, 0.0), ()),
                )
            } else {
                SaddleShiftedPair::evaluate_cold(x, p, ())
            };
            let two_x = Wide::new((x, 0.0), 1);
            let mut peak_exp = h0.exponent().max(h1.exponent());
            for step in 0..m {
                let mu = alpha + f64::from(step);
                let next = two_x
                    .times::<M>(h1)
                    .plus(Wide::new((mu, 0.0), 1).times::<M>(h0).negated());
                h0 = h1;
                h1 = next;
                if h1.high() != 0.0 && h1.exponent() > peak_exp {
                    peak_exp = h1.exponent();
                }
            }
            if h1.high() == 0.0 || peak_exp - h1.exponent() > 6 {
                return PosUpwardQuad::evaluate_cold(x, nu, m);
            }
            return h1.round();
        }
        let y = -x;
        if nu <= 16.0 && y >= 12.65 {
            return SmallNegAsymp::evaluate_cold(y, nu, ());
        }
        let neg_sign = if (Rounding::floor(nu) as u64) & 1 == 1 {
            1.0
        } else {
            -1.0
        };
        if nu > 320.0 {
            return if y >= 2.0 * Root::sqrt(nu) {
                f64::INFINITY.copysign(neg_sign)
            } else {
                f64::NAN
            };
        }
        if y >= 28.5 && y >= 2.0 * Root::sqrt(nu) {
            return f64::INFINITY.copysign(neg_sign);
        }
        let (val, cancel) = Series1f1Wide::evaluate_cold(x, nu, ());
        if cancel <= 6 {
            val.round()
        } else {
            Pos1f1Quad::evaluate_cold(x, nu, ())
        }
    }
}

/// Origin evaluation $H_{\nu}(\pm 0)$ for finite nonzero $\nu$: exact signed
/// zero at odd positive integers, strict underflow for $\nu \le -285$, strict
/// signed overflow for non-odd-integer $\nu \ge 279$, and `Wide` gamma
/// evaluation on $(-285, 279)$, dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
pub struct HermiteZero;

impl Kernel for HermiteZero {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::inline_always,
        reason = "Integer nu < 2^54 converts to u64 for odd/mod-4 parity; dispatched in cold FMA entry"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu: f64, (): ()) -> f64 {
        if nu > 0.0 && Rounding::fract(nu) == 0.0 && nu < TWO_POW_53 {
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
}

/// Olver alternating asymptotic $H_{\nu}(x) = (2x)^{\nu} F_{2,0}(-\nu/2, (1 - \nu)/2; -1/x^{2})$
/// in `Wide` for $x > 0$ in the asymptotic domain, accepting exact double-word degree `degree`.
#[derive(Clone, Copy, Debug)]
struct OlverPos;

impl Kernel for OlverPos {
    type First = f64;
    type Second = (f64, f64);
    type Third = ();
    type Output = Wide;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, degree: (f64, f64), (): ()) -> Wide {
        let x_w = Wide::new((x, 0.0), 0);
        let neg_four_x2 = x_w.times::<M>(x_w).scale(2).negated();
        let inv_neg_4x2 = Wide::new((1.0, 0.0), 0).over::<M>(neg_four_x2);
        let neg_degree = Wide::new(degree, 0).negated();
        let mut sum = Wide::new((1.0, 0.0), 0);
        let mut term = Wide::new((1.0, 0.0), 0);
        for k in 0..400_u32 {
            let f1 = Wide::new((f64::from(2 * k), 0.0), 0).plus(neg_degree);
            let f2 = Wide::new((f64::from(2 * k + 1), 0.0), 0).plus(neg_degree);
            let num = f1.times::<M>(f2);
            let den = Wide::new((f64::from(k + 1), 0.0), 0);
            let nxt = term.times::<M>(num).over::<M>(den).times::<M>(inv_neg_4x2);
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
        Power::wide_exp::<M>(prod_hi, prod_lo).times::<M>(sum)
    }
}

/// Connection asymptotic for $H_{\nu}(-y)$ with $\nu \in (-16, 16) \setminus \lbrace 0\rbrace$
/// and $y \ge 12.65$ ($y^{2} \ge 160$), dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
struct SmallNegAsymp;

impl Kernel for SmallNegAsymp {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(y: f64, nu: f64, (): ()) -> f64 {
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
        let inv_4y2 = Wide::new((1.0, 0.0), 0).over::<M>(y2_w.scale(2));
        let mut sum = Wide::new((1.0, 0.0), 0);
        let mut term = Wide::new((1.0, 0.0), 0);
        for k in 0..300_u32 {
            let f1 = Wide::new(nu.two_sum(f64::from(2 * k + 1)), 0);
            let f2 = Wide::new(nu.two_sum(f64::from(2 * k + 2)), 0);
            let num = f1.times::<M>(f2);
            let den = Wide::new((f64::from(k + 1), 0.0), 0);
            let nxt = term.times::<M>(num).over::<M>(den).times::<M>(inv_4y2);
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
            .times::<M>(Power::wide_exp::<M>(exp_hi, exp_lo))
            .times::<M>(sum);
        let cos_w = if nu.abs() < TINY_NU {
            Wide::new((1.0, 0.0), 0)
        } else {
            Wide::new(Angle::half_turns::<M>(nu).sine_cosine::<M>()[1], 0)
        };
        let t1 = cos_w.times::<M>(OlverPos::evaluate_cold(y, (nu, 0.0), ()));
        let total = t1.plus(t2);
        let peak = t1.exponent().max(t2.exponent());
        if nu > 0.0 && (total.high() == 0.0 || peak - total.exponent() > 6) {
            return Pos1f1Quad::evaluate_cold(-y, nu, ());
        }
        total.round()
    }
}

/// Convergent Kummer $M(a, b, x^{2})$ power series for $H_{\nu}(x)$ in `Wide`,
/// returning `(value, cancellation_bits)`.
#[derive(Clone, Copy, Debug)]
struct Series1f1Wide;

impl Kernel for Series1f1Wide {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = (Wide, i64);

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu: f64, (): ()) -> (Wide, i64) {
        let c0 = origin_c0::<M>(nu);
        let c1 = origin_c1::<M>(nu);
        let x_w = Wide::new((x, 0.0), 0);
        let z_w = x_w.times::<M>(x_w);
        let min_k = if nu > 0.0 { 0.5 * nu } else { 0.0 };
        let one_w = Wide::new((1.0, 0.0), 0);
        let stop_k = min_k.max(z_w.round()) + 2.0;
        let mut s1 = (one_w, 0_i64);
        let mut s2 = (one_w, 0_i64);
        for (mut a_w, b, out) in [
            (Wide::new((-nu, 0.0), -1), 0.5_f64, &mut s1),
            (Wide::new(1.0_f64.two_sum(-nu), -1), 1.5_f64, &mut s2),
        ] {
            let mut sum = one_w;
            let mut term = one_w;
            let mut peak_exp = 0_i64;
            for k in 0..2000_u32 {
                let den = Wide::new((b + f64::from(k), 0.0), 0)
                    .times::<M>(Wide::new((f64::from(k + 1), 0.0), 0));
                term = term.times::<M>(a_w).times::<M>(z_w).over::<M>(den);
                if term.high() != 0.0 {
                    sum = sum.plus(term);
                    if term.exponent() > peak_exp {
                        peak_exp = term.exponent();
                    }
                }
                a_w = a_w.plus(one_w);
                if f64::from(k) > stop_k && (term.high() == 0.0 || term.exponent() < peak_exp - 110)
                {
                    break;
                }
            }
            *out = (sum, peak_exp);
        }
        let e_term = c0.times::<M>(s1.0);
        let o_term = c1.times::<M>(x_w).times::<M>(s2.0);
        let val = e_term.plus(o_term);
        let e_peak = if c0.high() == 0.0 {
            i64::MIN >> 2
        } else {
            c0.exponent() + s1.1
        };
        let o_peak = if c1.high() == 0.0 {
            i64::MIN >> 2
        } else {
            c1.exponent() + x_w.exponent() + s2.1
        };
        let peak = e_peak.max(o_peak);
        let cancel = if val.high() == 0.0 {
            128
        } else {
            peak - val.exponent()
        };
        (val, cancel)
    }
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
    let (arg, sign_lg, factor) = if nu < 0.0 {
        (
            0.5_f64.two_sum(-0.5 * nu),
            -1.0,
            Wide::new(Tables::SQRT_PI.into(), 0),
        )
    } else {
        let [_, cos_w] = Angle::half_turns::<M>(nu * 0.5).sine_cosine::<M>();
        if cos_w.0 == 0.0 {
            return Wide::new((0.0, 0.0), 0);
        }
        (
            0.5_f64.two_sum(0.5 * nu),
            1.0,
            Wide::new(cos_w, 0).times::<M>(Wide::new(Tables::TWO_OVER_ROOT_PI.into(), -1)),
        )
    };
    let lg = Gamma::lgamma::<M, true>(arg.0, arg.1);
    let (e_hi, e_lo) = f64::double_sum(
        M::scale_double(nu, Tables::LN_2.into()),
        (sign_lg * lg.0, sign_lg * lg.1),
    );
    let (n_hi, n_lo) = e_hi.two_sum(e_lo);
    Power::wide_exp::<M>(n_hi, n_lo).times::<M>(factor)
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
        return Wide::new((nu, 0.0), 0).times::<M>(Wide::new(Tables::SQRT_PI.into(), 0));
    }
    let (arg, base_ln2, sign_lg, factor) = if nu < 0.0 {
        let p = -nu;
        if p < 1.0 {
            (
                1.0_f64.fast_two_sum(0.5 * p),
                M::scale_double(nu, Tables::LN_2.into()),
                -1.0,
                Wide::new((-p, 0.0), 0).times::<M>(Wide::new(Tables::SQRT_PI.into(), 0)),
            )
        } else {
            (
                (0.5 * p, 0.0),
                M::double_product_norm(nu.two_sum(1.0), Tables::LN_2.into()),
                -1.0,
                Wide::new(Tables::SQRT_PI.into(), 0).negated(),
            )
        }
    } else {
        let [sin_w, _] = Angle::half_turns::<M>(nu * 0.5).sine_cosine::<M>();
        if sin_w.0 == 0.0 {
            return Wide::new((0.0, 0.0), 0);
        }
        (
            1.0_f64.two_sum(0.5 * nu),
            M::scale_double(nu, Tables::LN_2.into()),
            1.0,
            Wide::new(sin_w, 0).times::<M>(Wide::new(Tables::TWO_OVER_ROOT_PI.into(), 0)),
        )
    };
    let lg = Gamma::lgamma::<M, true>(arg.0, arg.1);
    let (e_hi, e_lo) = f64::double_sum(base_ln2, (sign_lg * lg.0, sign_lg * lg.1));
    let (n_hi, n_lo) = e_hi.two_sum(e_lo);
    Power::wide_exp::<M>(n_hi, n_lo).times::<M>(factor)
}

/// $\sqrt{\pi}/\Gamma(-\nu)$ in `Wide` for $\nu \in (-16, 16) \setminus \lbrace 0\rbrace$.
#[expect(
    clippy::inline_always,
    reason = "Connection prefactor stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn sqrt_pi_over_gamma_neg<M: Multiplier>(nu: f64) -> Wide {
    if nu.abs() < TINY_NU {
        return Wide::new((-nu, 0.0), 0).times::<M>(Wide::new(Tables::SQRT_PI.into(), 0));
    }
    let (arg, sign_lg, factor) = if nu < 0.0 {
        let p = -nu;
        if p < 1.0 {
            (
                1.0_f64.fast_two_sum(p),
                -1.0,
                Wide::new((p, 0.0), 0).times::<M>(Wide::new(Tables::SQRT_PI.into(), 0)),
            )
        } else {
            ((p, 0.0), -1.0, Wide::new(Tables::SQRT_PI.into(), 0))
        }
    } else {
        let [sin_w, _] = Angle::half_turns::<M>(nu).sine_cosine::<M>();
        (
            1.0_f64.two_sum(nu),
            1.0,
            Wide::new(sin_w, 0)
                .times::<M>(Wide::new(Tables::TWO_OVER_ROOT_PI.into(), -1))
                .negated(),
        )
    };
    let lg = Gamma::lgamma::<M, true>(arg.0, arg.1);
    Power::wide_exp::<M>(sign_lg * lg.0, sign_lg * lg.1).times::<M>(factor)
}
