//! Real associated Legendre (Ferrers) function $P_{\nu}^{\mu}(x)$ on $[-1, 1]$
//! with the Condon–Shortley phase (NIST DLMF 14.3.1).
//!
//! Validation, degree symmetry $P_{-\nu - 1}^{\mu}(x) = P_{\nu}^{\mu}(x)$,
//! endpoint limits at $x = \pm 1$, the exact origin formula at $x = 0$, closed
//! forms for $\nu' \in \lbrace 0, 1, 2\rbrace$, and fast integer recurrences
//! for $0 \le |m| \le n \le 512$ live here; general continuous regimes delegate
//! to `LegendreContinuous`. The proof is in `legendre.md`, and `legendre.py`
//! certifies the constants and thresholds.

use super::{
    Binary, Kernel, LegendreContinuous, LegendreMath, LegendreQuad, LegendreZero, Multiplier,
    Power, Root, Rounding, Wide,
};

/// $2^{400}$, $2^{-400}$, $2^{512}$, and $2^{-512}$ for scaled integer recurrence.
const SCALE_HIGH: f64 = f64::from_bits(0x58f0_0000_0000_0000);
const SCALE_LOW: f64 = f64::from_bits(0x26f0_0000_0000_0000);
const TWO_POW_512: f64 = f64::from_bits(0x5ff0_0000_0000_0000);
const TWO_POW_NEG_512: f64 = f64::from_bits(0x1ff0_0000_0000_0000);

/// The associated Legendre function $P_{\nu}^{\mu}(x)$ of one native format.
pub trait LegendreFunction: Sized {
    /// $P_{\nu}^{\mu}(x)$ on $[-1, 1]$ with $\nu =$ `degree`, $\mu =$ `order`.
    fn assoc_legendre(self, degree: Self, order: Self) -> Self;
}

impl LegendreFunction for f32 {
    #[inline]
    fn assoc_legendre(self, degree: Self, order: Self) -> Self {
        Binary32Legendre::evaluate(self, degree, order)
    }
}

impl LegendreFunction for f64 {
    #[inline]
    fn assoc_legendre(self, degree: Self, order: Self) -> Self {
        Binary64Legendre::evaluate(self, degree, order)
    }
}

/// Binary64 $P_{\nu}^{\mu}(x)$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Legendre;

impl Kernel for Binary64Legendre {
    type First = f64;
    type Second = f64;
    type Third = f64;
    type Output = f64;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::float_cmp,
        clippy::inline_always,
        reason = "The fast path stays inside the FMA dispatcher; exact integer checks test Rounding::fract and n, m in [-512, 512] convert to u32/i32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu: f64, mu: f64) -> f64 {
        if !nu.is_finite() || !mu.is_finite() || !(-1.0..=1.0).contains(&x) {
            return f64::NAN;
        }
        let (nu_dw, nu_is_int, nu_odd) = reduce_degree(nu);
        let mu_is_int = Rounding::fract(mu) == 0.0;
        if x == 1.0 {
            return eval_pos_one(mu, mu_is_int);
        }
        if x == -1.0 {
            return eval_neg_one(nu_dw, nu_is_int, nu_odd, mu);
        }
        if nu_is_int && mu_is_int && mu > 0.0 && (mu > nu_dw.0 || (mu == nu_dw.0 && nu_dw.1 < 0.0))
        {
            return 0.0;
        }
        if x == 0.0 {
            return LegendreZero::evaluate_cold(nu_dw, mu, ());
        }
        if x > 0.0 && mu <= -180.0 {
            return 0.0;
        }
        if nu_dw.0 == 0.0 && nu_dw.1 == 0.0 {
            return eval_deg0::<M>(x, mu, mu_is_int);
        }
        if nu_dw.0 == 1.0 && nu_dw.1 == 0.0 {
            return eval_deg1::<M>(x, mu, mu_is_int);
        }
        if nu_is_int && mu_is_int && nu_dw.0 <= 512.0 && mu.abs() <= nu_dw.0 {
            let n = nu_dw.0.abs() as u32;
            let m = mu as i32;
            if n == 2 {
                return eval_deg2::<M>(x, m);
            }
            return eval_integer::<M>(x, n, m);
        }
        LegendreContinuous::evaluate_cold(x, nu_dw, (mu, nu_is_int, mu_is_int))
    }
}

/// Binary32 $P_{\nu}^{\mu}(x)$: runs a fast single-word binary64 recurrence
/// with positive majorant for integer $3 \le n \le 512$, $|m| \le n$, and
/// delegates other inputs to the binary64 kernel with one final rounding.
#[derive(Clone, Copy, Debug)]
struct Binary32Legendre;

impl Kernel for Binary32Legendre {
    type First = f32;
    type Second = f32;
    type Third = f32;
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::inline_always,
        reason = "Narrowing rounds the certified binary64 result once; integer n, m in [-512, 512] fit in u32/i32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, nu: f32, mu: f32) -> f32 {
        let wx = f64::from(x);
        let wnu = f64::from(nu);
        let wmu = f64::from(mu);
        if wx.abs() < 1.0
            && wx != 0.0
            && wnu.is_finite()
            && wmu.is_finite()
            && Rounding::fract(wnu) == 0.0
            && Rounding::fract(wmu) == 0.0
        {
            let nu_eff = if wnu >= -0.5 { wnu } else { -1.0 - wnu };
            if !(wx > 0.0 && wmu <= -180.0)
                && (3.0..=512.0).contains(&nu_eff)
                && wmu.abs() <= nu_eff
            {
                return eval_integer32::<M>(wx, nu_eff.abs() as u32, wmu as i32);
            }
        }
        Binary64Legendre::run::<M>(wx, wnu, wmu) as f32
    }
}

/// Exact limit at $x = +1$ for all finite $\nu, \mu$.
#[cold]
#[inline(never)]
fn eval_pos_one(mu: f64, mu_is_int: bool) -> f64 {
    if mu == 0.0 {
        1.0
    } else if mu < 0.0 || mu_is_int {
        0.0
    } else if Rounding::fract(0.5 * Rounding::floor(mu)) == 0.0 {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    }
}

/// Exact limit at $x = -1$ for all finite $\nu, \mu$ (with $\nu' \ge -1/2$).
#[cold]
#[inline(never)]
fn eval_neg_one(nu_dw: (f64, f64), nu_is_int: bool, nu_odd: bool, mu: f64) -> f64 {
    if mu == 0.0 {
        if nu_is_int {
            return if nu_odd { -1.0 } else { 1.0 };
        }
        return if Rounding::fract(0.5 * Rounding::floor(nu_dw.0)) == 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if mu > 0.0 {
        if nu_is_int {
            return 0.0;
        }
        return if Rounding::fract(0.5 * Rounding::floor(nu_dw.0)) == 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if nu_dw.1 != 0.0 {
        // nu_dw.0 >= 2^53 is an even integer and nu_dw.1 is +/-1.0, so nu' = nu_dw.0 + nu_dw.1 is odd.
        if (nu_dw.1 < 0.0 && -mu >= nu_dw.0) || (nu_dw.1 > 0.0 && -mu > nu_dw.0) {
            return f64::INFINITY;
        }
        if Rounding::fract(mu) == 0.0 {
            return 0.0;
        }
        // floor(nu' + mu) = nu_dw.0 +/- 1 + floor(mu) has opposite parity to floor(mu).
        return if Rounding::fract(0.5 * Rounding::floor(mu)) == 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    let s = nu_dw.0.two_sum(mu);
    let s_nonneg = s.0 > 0.0 || (s.0 == 0.0 && s.1 >= 0.0);
    if !s_nonneg {
        return f64::INFINITY;
    }
    if Rounding::fract(s.0) == 0.0 && Rounding::fract(s.1) == 0.0 {
        return 0.0;
    }
    // s > 0 non-integer => 1/Gamma(-s) has sign (-1)^(floor(s) + 1).
    let floor_odd = if Rounding::fract(s.0) == 0.0 {
        (Rounding::fract(0.5 * s.0) != 0.0) != (Rounding::fract(0.5 * Rounding::floor(s.1)) != 0.0)
    } else {
        Rounding::fract(0.5 * Rounding::floor(s.0)) != 0.0
    };
    if floor_odd {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    }
}

/// Exact closed form $P_{0}^{\mu}(x) = ((1 + x)/(1 - x))^{\mu/2}/\Gamma(1 - \mu)$
/// for all $x \in (-1, 1)$ and all finite $\mu$.
#[expect(
    clippy::inline_always,
    reason = "Fast integer-order cases stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_deg0<M: Multiplier>(x: f64, mu: f64, mu_is_int: bool) -> f64 {
    if mu == 0.0 {
        return 1.0;
    }
    if (mu > 0.0 && mu_is_int) || mu <= -1e9 {
        return 0.0;
    }
    LegendreDeg01::evaluate_cold(x, mu, false)
}

/// Exact closed form $P_{1}^{\mu}(x) = ((1 + x)/(1 - x))^{\mu/2}(x - \mu)/\Gamma(2 - \mu)$
/// for all $x \in (-1, 1)$ and all finite $\mu$.
#[expect(
    clippy::float_cmp,
    clippy::inline_always,
    reason = "Exact integer orders 0, 1, -1 select fast closed forms"
)]
#[inline(always)]
fn eval_deg1<M: Multiplier>(x: f64, mu: f64, mu_is_int: bool) -> f64 {
    if mu == 0.0 {
        return x;
    }
    if (mu >= 2.0 && mu_is_int) || mu <= -1e9 || x == mu {
        return 0.0;
    }
    if mu == 1.0 {
        let s = M::double_sqrt(M::double_product_norm(
            1.0_f64.two_sum(-x),
            1.0_f64.two_sum(x),
        ));
        return -(s.0 + s.1);
    }
    if mu == -1.0 {
        let s = M::double_sqrt(M::double_product_norm(
            1.0_f64.two_sum(-x),
            1.0_f64.two_sum(x),
        ));
        return (s.0 + s.1).scale(-1);
    }
    LegendreDeg01::evaluate_cold(x, mu, true)
}

/// Out-of-line cold closed form for general-order $P_{0}^{\mu}(x)$ (`is_deg1 = false`)
/// and $P_{1}^{\mu}(x)$ (`is_deg1 = true`) on $x \in (-1, 1)$.
#[derive(Clone, Copy, Debug)]
struct LegendreDeg01;

impl Kernel for LegendreDeg01 {
    type First = f64;
    type Second = f64;
    type Third = bool;
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, mu: f64, is_deg1: bool) -> f64 {
        let ln_r = LegendreMath::ln_one_plus_over_minus::<M>(x);
        let term1 = M::scale_double(0.5 * mu, ln_r);
        let base = if is_deg1 { 2.0_f64 } else { 1.0_f64 };
        let (lrg, sign) = LegendreMath::ln_rgamma_dw::<M>(base.two_sum(-mu));
        if sign == 0.0 {
            return 0.0;
        }
        let expo = f64::double_sum_norm(term1, lrg);
        if is_deg1 {
            let diff = x.two_sum(-mu);
            let total_sign = if (diff.0 < 0.0) ^ (sign < 0.0) {
                -1.0
            } else {
                1.0
            };
            if expo.0 > 740.0 {
                return f64::INFINITY.copysign(total_sign);
            }
            if expo.0 < -780.0 {
                return 0.0;
            }
            let w = Power::wide_exp::<M>(expo.0, expo.1).times::<M>(Wide::new(diff, 0));
            (if sign < 0.0 { w.negated() } else { w }).round()
        } else {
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
}

/// Fast closed forms for $P_{2}^{m}(x)$ ($m \in \lbrace -2, -1, 0, 1, 2\rbrace$, $|x| < 1$).
#[expect(
    clippy::inline_always,
    reason = "Small degree closed form stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_deg2<M: Multiplier>(x: f64, m: i32) -> f64 {
    match m {
        0 => {
            let x2 = M::two_product(x, x);
            let t = M::scale_double(3.0, x2);
            let d = f64::double_difference_norm(t, (1.0, 0.0));
            (d.0 + d.1).scale(-1)
        }
        1 | -1 => {
            let s = M::double_sqrt(M::double_product_norm(
                1.0_f64.two_sum(-x),
                1.0_f64.two_sum(x),
            ));
            let sn = s.0.two_sum(s.1);
            let p = if m == 1 {
                M::double_product_norm(M::two_product(-3.0, x), sn)
            } else {
                M::scale_double(0.5 * x, sn)
            };
            p.0 + p.1
        }
        2 => {
            let omx2 = M::double_product_norm(1.0_f64.two_sum(-x), 1.0_f64.two_sum(x));
            let p = M::scale_double(3.0, omx2);
            p.0 + p.1
        }
        _ => {
            let omx2 = M::double_product_norm(1.0_f64.two_sum(-x), 1.0_f64.two_sum(x));
            0.125 * (omx2.0 + omx2.1)
        }
    }
}

/// Fast binary32 integer recurrence ($3 \le n \le 512$, $|m| \le n$, $|x| < 1$)
/// in single binary64 words with division-free positive majorant $b_{j}$,
/// falling back to `eval_integer` whenever $n b_{n} > 64 |q_{n}|$ or $b_{j} > 2^{400}$.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::inline_always,
    reason = "Single rounding to binary32; fast path stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_integer32<M: Multiplier>(x: f64, deg: u32, ord: i32) -> f32 {
    let abs_ord = ord.unsigned_abs();
    let ax = x.abs();
    if abs_ord <= 120 && (deg - abs_ord <= 12 || ax <= 0.25) {
        let mut q0 = 1.0_f64;
        let mut q1 = f64::from(2 * abs_ord + 1) * x;
        let mut b0 = 1.0_f64;
        let mut b1 = f64::from(2 * abs_ord + 1) * ax;
        let mut fac = 1.0_f64;
        let mut ok = deg > abs_ord && b1 <= SCALE_HIGH;
        for step in (abs_ord + 2)..=deg {
            if !ok {
                break;
            }
            let c1 = f64::from(2 * step - 1);
            let c2 = f64::from((step + abs_ord - 1) * (step - abs_ord - 1));
            let next = M::mul_add(c1 * x, q1, -(c2 * q0));
            let b_next = M::mul_add(c1 * ax, b1, c2 * b0);
            q0 = q1;
            q1 = next;
            b0 = b1;
            b1 = b_next;
            fac *= f64::from(step - abs_ord);
            if b1 > SCALE_HIGH || fac > SCALE_HIGH {
                ok = false;
            }
        }
        if ok && b1 * f64::from(deg) <= q1.abs() * 64.0 {
            let omx2 = (1.0 - x) * (1.0 + x);
            let mut pk = 1.0_f64;
            let mut p_pow = omx2;
            let mut half_ord = abs_ord >> 1;
            while half_ord != 0 {
                if half_ord & 1 != 0 {
                    pk *= p_pow;
                }
                half_ord >>= 1;
                if half_ord != 0 {
                    p_pow *= p_pow;
                }
            }
            if abs_ord & 1 == 1 {
                pk *= Root::sqrt(omx2);
            }
            for step in 0..abs_ord {
                pk *= f64::from(2 * step + 1);
                if pk > SCALE_HIGH {
                    return eval_integer::<M>(x, deg, ord) as f32;
                }
            }
            if ord < 0 {
                for step in (deg - abs_ord + 1)..=(deg + abs_ord) {
                    fac *= f64::from(step);
                    if fac > SCALE_HIGH {
                        return eval_integer::<M>(x, deg, ord) as f32;
                    }
                }
            } else if abs_ord & 1 == 1 {
                pk = -pk;
            }
            let val = (q1 * pk) / fac;
            if val.abs() >= f64::from_bits(0x3690_0000_0000_0000) && val.abs() <= SCALE_HIGH {
                return val as f32;
            }
        }
    }
    eval_integer::<M>(x, deg, ord) as f32
}

/// Integer $P_{n}^{m}(x)$ ($3 \le n \le 512$, $|m| \le n$, $|x| < 1$) by
/// division-free scaled double-word recurrence $q_{j} = (j - k)! P_{j}^{k}/P_{k}^{k}$,
/// delegating to 256-bit `Quad` when cancellation exceeds 28 bits.
#[expect(
    clippy::inline_always,
    reason = "Integer recurrence stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_integer<M: Multiplier>(x: f64, deg: u32, ord: i32) -> f64 {
    let abs_ord = ord.unsigned_abs();
    let (mut q1, mut exp, mut fac, mut fac_exp) =
        ((1.0_f64, 0.0_f64), 0_i64, (1.0_f64, 0.0_f64), 0_i64);
    if deg > abs_ord {
        let mut q0 = q1;
        q1 = M::two_product(f64::from(2 * abs_ord + 1), x);
        let mut peak = 1.0_f64.max(q1.0.abs());
        for step in (abs_ord + 2)..=deg {
            let d = f64::from(step - abs_ord);
            let c1 = f64::from(2 * step - 1);
            let c2 = f64::from((step + abs_ord - 1) * (step - abs_ord - 1));
            let t1 = M::double_product(M::two_product(c1, x), q1);
            let t2 = M::scale_double(c2, q0);
            let (s_hi, s_err) = t1.0.two_sum(-t2.0);
            let next = s_hi.fast_two_sum(s_err + (t1.1 - t2.1));
            q0 = q1;
            q1 = next;
            let mag = q1.0.abs();
            peak = (peak * d).max(mag);
            let (fh, fl) = M::scale_double(d, fac);
            fac = fh.fast_two_sum(fl);
            if peak > SCALE_HIGH {
                q0 = (q0.0 * TWO_POW_NEG_512, q0.1 * TWO_POW_NEG_512);
                q1 = (q1.0 * TWO_POW_NEG_512, q1.1 * TWO_POW_NEG_512);
                peak *= TWO_POW_NEG_512;
                exp += 512;
            } else if mag < SCALE_LOW
                && q0.0.abs() < SCALE_LOW
                && peak < SCALE_LOW
                && (mag > 0.0 || q0.0 != 0.0)
            {
                q0 = (q0.0 * TWO_POW_512, q0.1 * TWO_POW_512);
                q1 = (q1.0 * TWO_POW_512, q1.1 * TWO_POW_512);
                peak *= TWO_POW_512;
                exp -= 512;
            }
            if fac.0 > SCALE_HIGH {
                fac = (fac.0 * TWO_POW_NEG_512, fac.1 * TWO_POW_NEG_512);
                fac_exp += 512;
            }
        }
        if !peak.is_finite() || q1.0.abs() <= peak * f64::from_bits(0x3e30_0000_0000_0000) {
            return LegendreQuad::integer_quad(x, deg, ord);
        }
    }
    if ord >= 0 && abs_ord <= 3 {
        let num = if abs_ord == 0 {
            q1
        } else {
            let omx2 = M::double_product_norm(1.0_f64.two_sum(-x), 1.0_f64.two_sum(x));
            let pk = match abs_ord {
                1 => {
                    let s = M::double_sqrt(omx2);
                    (-s.0).two_sum(-s.1)
                }
                2 => {
                    let p = M::scale_double(3.0, omx2);
                    p.0.two_sum(p.1)
                }
                _ => {
                    let s = M::double_sqrt(omx2);
                    let p = M::scale_double(-15.0, M::double_product_norm(omx2, s.0.two_sum(s.1)));
                    p.0.two_sum(p.1)
                }
            };
            M::double_product_norm(q1, pk)
        };
        let quot = M::double_divide(num, fac, 1.0 / fac.0);
        let net_exp = exp - fac_exp;
        if net_exp == 0 && (f64::MIN_POSITIVE..SCALE_HIGH).contains(&quot.0.abs()) {
            return quot.0 + quot.1;
        }
        return Wide::new(quot.0.two_sum(quot.1), net_exp).round();
    }
    let omx2 = M::double_product_norm(1.0_f64.two_sum(-x), 1.0_f64.two_sum(x));
    let mut pk = Wide::new(omx2, 0).power::<M>(u64::from(abs_ord >> 1));
    if abs_ord & 1 == 1 {
        let root = M::double_sqrt(omx2);
        pk = pk.times::<M>(Wide::new(root.0.two_sum(root.1), 0));
    }
    for step in 0..abs_ord {
        pk = pk.times::<M>(Wide::new((f64::from(2 * step + 1), 0.0), 0));
    }
    if ord >= 0 && (abs_ord & 1) == 1 {
        pk = pk.negated();
    }
    let mut denom = Wide::new(fac, fac_exp);
    if ord < 0 {
        for step in (deg - abs_ord + 1)..=(deg + abs_ord) {
            denom = denom.times::<M>(Wide::new((f64::from(step), 0.0), 0));
        }
    }
    Wide::new(q1, exp).times::<M>(pk).over::<M>(denom).round()
}

/// Exact symmetry reduction $\nu' = \nu$ if $\nu \ge -1/2$, else
/// $\nu' = -1 - \nu$ as an exact double word, plus integer and odd-parity flags.
#[inline]
fn reduce_degree(nu: f64) -> ((f64, f64), bool, bool) {
    let is_int = Rounding::fract(nu) == 0.0;
    if nu >= -0.5 {
        (
            (nu, 0.0),
            is_int,
            is_int && Rounding::fract(0.5 * nu) != 0.0,
        )
    } else {
        let dw = (-1.0_f64).two_sum(-nu);
        (dw, is_int, is_int && Rounding::fract(0.5 * nu) == 0.0)
    }
}
