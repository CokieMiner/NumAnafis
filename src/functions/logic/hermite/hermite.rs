//! Real Hermite function $H_{\nu}(x)$ for binary32 and binary64.
//!
//! Nonnegative integer degrees $n \le 5$ evaluate exact/double-word closed
//! forms (with a `Quad` guard near the irrational roots of $H_{4}$ and
//! $H_{5}$). Integer degrees $n \in [6, 512]$ use parity
//! $H_{n}(-x) = (-1)^{n}H_{n}(x)$ and a scaled double-word three-term recurrence on
//! $y = |x|$, falling back to 256-bit `Quad` when cancellation exceeds 30
//! bits. Continuous and negative degrees delegate to `HermiteContinuous`.
//! The proof is in `hermite.md`, and `hermite.py` certifies the constants and
//! thresholds.

use super::{Binary, HermiteCold, HermiteContinuous, Kernel, Multiplier, Rounding, Wide};

/// $2^{53}$, above which every binary64 value is an even integer.
const TWO_POW_53: f64 = f64::from_bits(0x4340_0000_0000_0000);

/// $2^{511}$ and $2^{-512}$: safe non-overflow/non-underflow squares for $H_{2}$.
const TWO_POW_511: f64 = f64::from_bits(0x5fe0_0000_0000_0000);
const TWO_POW_512: f64 = f64::from_bits(0x5ff0_0000_0000_0000);
const TWO_POW_NEG_512: f64 = f64::from_bits(0x1ff0_0000_0000_0000);

/// $2^{400}$, $2^{-400}$, $2^{512}$, and $2^{-512}$ for scaled recurrence
/// renormalization.
const SCALE_HIGH: f64 = f64::from_bits(0x58f0_0000_0000_0000);
const SCALE_LOW: f64 = f64::from_bits(0x26f0_0000_0000_0000);

/// The Hermite function $H_{\nu}(x)$ of one native format.
pub trait HermiteFunction: Sized {
    /// $H_{\nu}(x)$ for $\nu =$ `degree`.
    fn hermite(self, degree: Self) -> Self;
}

impl HermiteFunction for f32 {
    #[inline]
    fn hermite(self, degree: Self) -> Self {
        Binary32Hermite::evaluate(self, degree, ())
    }
}

impl HermiteFunction for f64 {
    #[inline]
    fn hermite(self, degree: Self) -> Self {
        Binary64Hermite::evaluate(self, degree, ())
    }
}

/// Binary64 $H_{\nu}(x)$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Hermite;

impl Kernel for Binary64Hermite {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, nu: f64, (): ()) -> f64 {
        eval64::<M>(x, nu)
    }
}

/// Binary32 $H_{\nu}(x)$: runs a fast single-word binary64 recurrence with
/// positive majorant for integer degrees $n \in [6, 512]$, falling back to the
/// binary64 kernel on cancellation or continuous degrees, and rounds once.
#[derive(Clone, Copy, Debug)]
struct Binary32Hermite;

impl Kernel for Binary32Hermite {
    type First = f32;
    type Second = f32;
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::float_cmp,
        clippy::inline_always,
        reason = "Narrowing rounds the certified binary64 result once; integer n in [6, 512] fits in u32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, nu: f32, (): ()) -> f32 {
        let wide_x = f64::from(x);
        let wide_nu = f64::from(nu);
        if wide_x.is_finite()
            && wide_x != 0.0
            && (6.0..=512.0).contains(&wide_nu)
            && Rounding::trunc(wide_nu) == wide_nu
        {
            return eval_integer32::<M>(wide_x, wide_nu as u32);
        }
        eval64::<M>(wide_x, wide_nu) as f32
    }
}

/// Validate, handle special values and small integers, then dispatch.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::inline_always,
    reason = "Exact integer equality selects fast closed forms; n in [6, 512] converts to u32"
)]
#[inline(always)]
fn eval64<M: Multiplier>(x: f64, nu: f64) -> f64 {
    if !nu.is_finite() || x.is_nan() {
        return f64::NAN;
    }
    if nu == 0.0 {
        return 1.0;
    }
    if nu == 1.0 {
        return 2.0 * x;
    }
    if x.is_infinite() {
        return eval_infinite_x(x, nu);
    }
    if x == 0.0 {
        return HermiteContinuous::eval_zero::<M>(x, nu);
    }
    if nu == 2.0 {
        return eval_h2::<M>(x);
    }
    if nu == 3.0 {
        return eval_h3::<M>(x);
    }
    if nu == 4.0 {
        return eval_h4::<M>(x);
    }
    if nu == 5.0 {
        return eval_h5::<M>(x);
    }
    if nu > 0.0 && Rounding::trunc(nu) == nu {
        if nu > 512.0 {
            return eval_large_integer(x, nu);
        }
        return eval_integer::<M>(x, nu as u32);
    }
    HermiteContinuous::eval::<M>(x, nu)
}

/// Exact limit of $H_{\nu}(\pm\infty)$ for finite nonzero $\nu$.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    reason = "Exact integer check tests Rounding::trunc(nu) == nu; nu < 2^53 converts to u64"
)]
#[cold]
#[inline(never)]
fn eval_infinite_x(x: f64, nu: f64) -> f64 {
    if x > 0.0 {
        return if nu > 0.0 { f64::INFINITY } else { 0.0 };
    }
    if nu < 0.0 {
        return f64::INFINITY;
    }
    if Rounding::trunc(nu) == nu {
        if nu >= TWO_POW_53 || ((nu as u64) & 1) == 0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        }
    } else if (Rounding::floor(nu) as u64) & 1 == 1 {
        f64::INFINITY
    } else {
        f64::NEG_INFINITY
    }
}

/// $H_{2}(x) = 4x^{2} - 2$ to $\le 0.5 + 2^{-51}$ ULP for finite nonzero $x$.
#[expect(
    clippy::inline_always,
    reason = "Fast polynomial stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_h2<M: Multiplier>(x: f64) -> f64 {
    let ax = x.abs();
    if ax >= TWO_POW_511 {
        return f64::INFINITY;
    }
    if ax < TWO_POW_NEG_512 {
        return -2.0;
    }
    let y = 2.0 * ax;
    let (sq, sq_err) = M::two_product(y, y);
    let (diff, diff_err) = sq.two_sum(-2.0);
    diff + (diff_err + sq_err)
}

/// $H_{3}(x) = 4x(2x^{2} - 3)$ for finite nonzero $x$.
#[expect(
    clippy::inline_always,
    reason = "Fast polynomial stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_h3<M: Multiplier>(x: f64) -> f64 {
    let ax = x.abs();
    if ax >= f64::from_bits(0x5550_0000_0000_0000) {
        // |x| >= 2^342 => 8 |x|^3 >= 2^1029 > f64::MAX
        return f64::INFINITY.copysign(x);
    }
    if ax < TWO_POW_NEG_512 {
        return -12.0 * x;
    }
    let (x2, x2_err) = M::two_product(ax, ax);
    let (u, u_err) = (2.0 * x2).two_sum(-3.0);
    let (f_hi, f_lo) = u.fast_two_sum(M::mul_add(2.0, x2_err, u_err));
    if ax < f64::from_bits(0x52b0_0000_0000_0000) && ax >= f64::from_bits(0x2d50_0000_0000_0000) {
        // 2^-298 <= |x| < 2^300: product with 4x cannot overflow or underflow.
        let (p_hi, p_lo) = M::scale_double(4.0 * x, (f_hi, f_lo));
        p_hi + p_lo
    } else {
        Wide::new((f_hi, f_lo), 0)
            .times(Wide::new((x, 0.0), 2))
            .round()
    }
}

/// $H_{4}(x) = 4(4x^{4} - 12x^{2} + 3)$ for finite nonzero $x$.
#[expect(
    clippy::inline_always,
    reason = "Fast polynomial stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_h4<M: Multiplier>(x: f64) -> f64 {
    let ax = x.abs();
    if ax >= f64::from_bits(0x4ff0_0000_0000_0000) {
        // |x| >= 2^256 => 16 x^4 >= 2^1028 > f64::MAX
        return f64::INFINITY;
    }
    if ax < f64::from_bits(0x39b0_0000_0000_0000) {
        // |x| < 2^-100 => 48 x^2 < 2^-194
        return 12.0;
    }
    if ax < f64::from_bits(0x4c70_0000_0000_0000) && ax >= f64::from_bits(0x3370_0000_0000_0000) {
        // 2^-200 <= |x| < 2^200: intermediate powers stay well inside normal range.
        let u = M::two_product(ax, ax);
        let u2 = M::double_product(u, u);
        let (t1_hi, t1_lo) = (4.0 * u2.0, 4.0 * u2.1);
        let (t2_hi, t2_lo) = M::scale_double(-12.0, u);
        let (s1, e1) = t1_hi.two_sum(t2_hi);
        let (s2, e2) = s1.two_sum(3.0);
        let tail = e1 + e2 + (t1_lo + t2_lo);
        let (res_hi, res_lo) = s2.fast_two_sum(tail);
        let scale = t1_hi.abs().max(t2_hi.abs()).max(3.0);
        if res_hi.abs() > scale * f64::from_bits(0x3e10_0000_0000_0000) {
            return 4.0 * (res_hi + res_lo);
        }
    }
    HermiteCold::integer_quad(ax, 4, false)
}

/// $H_{5}(x) = 8x(4x^{4} - 20x^{2} + 15)$ for finite nonzero $x$.
#[expect(
    clippy::inline_always,
    reason = "Fast polynomial stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_h5<M: Multiplier>(x: f64) -> f64 {
    let ax = x.abs();
    if ax >= f64::from_bits(0x4cd0_0000_0000_0000) {
        // |x| >= 2^206 => 32 |x|^5 >= 2^1035 > f64::MAX
        return f64::INFINITY.copysign(x);
    }
    if ax < f64::from_bits(0x39b0_0000_0000_0000) {
        return 120.0 * x;
    }
    if ax < f64::from_bits(0x4c70_0000_0000_0000) && ax >= f64::from_bits(0x3370_0000_0000_0000) {
        let u = M::two_product(ax, ax);
        let u2 = M::double_product(u, u);
        let (t1_hi, t1_lo) = (4.0 * u2.0, 4.0 * u2.1);
        let (t2_hi, t2_lo) = M::scale_double(-20.0, u);
        let (s1, e1) = t1_hi.two_sum(t2_hi);
        let (s2, e2) = s1.two_sum(15.0);
        let tail = e1 + e2 + (t1_lo + t2_lo);
        let (q_hi, q_lo) = s2.fast_two_sum(tail);
        let scale = t1_hi.abs().max(t2_hi.abs()).max(15.0);
        if q_hi.abs() > scale * f64::from_bits(0x3e10_0000_0000_0000) {
            let (p_hi, p_lo) = M::scale_double(8.0 * x, (q_hi, q_lo));
            return p_hi + p_lo;
        }
    }
    HermiteCold::integer_quad(ax, 5, x < 0.0)
}

/// Integer degree $n > 512$ for finite nonzero $x$: monotone overflow outside
/// $|x| < \sqrt{2n + 3}$, unresolved oscillatory overflow sign inside.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Integer nu below 2^53 converts exactly to u64 for parity"
)]
#[cold]
#[inline(never)]
fn eval_large_integer(x: f64, nu: f64) -> f64 {
    if x.abs() >= HermiteContinuous::turning_limit(nu) {
        let neg = x < 0.0 && nu < TWO_POW_53 && ((nu as u64) & 1) == 1;
        if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }
    } else {
        f64::NAN
    }
}

/// Fast binary32 integer recurrence ($n \in [6, 512]$, finite nonzero $x$):
/// runs in single binary64 words with a positive majorant $b_{k}$, falling
/// back to `eval_integer` whenever $n b_{n} > 64 |h_{n}|$ or $b_{k} > 2^{400}$.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::inline_always,
    reason = "Single rounding to binary32; fast path stays inside the FMA-enabled dispatcher"
)]
#[cfg_attr(
    feature = "std",
    expect(
        clippy::suboptimal_flops,
        reason = "Plain binary64 products keep portable builds fast while the majorant proof holds without FMA"
    )
)]
#[inline(always)]
fn eval_integer32<M: Multiplier>(x: f64, n: u32) -> f32 {
    let y = x.abs();
    if (f64::from_bits(0x3690_0000_0000_0000)..f64::from_bits(0x4630_0000_0000_0000)).contains(&y) {
        let two_y = 2.0 * y;
        let mut h0 = 1.0_f64;
        let mut h1 = two_y;
        let mut b0 = 1.0_f64;
        let mut b1 = two_y;
        let mut ok = true;
        for k in 1..n {
            let two_k = f64::from(2 * k);
            let next = two_y * h1 - two_k * h0;
            let b_next = two_y * b1 + two_k * b0;
            h0 = h1;
            h1 = next;
            b0 = b1;
            b1 = b_next;
            if b1 > SCALE_HIGH {
                ok = false;
                break;
            }
        }
        if ok && b1 * f64::from(n) <= h1.abs() * 64.0 {
            let neg = x < 0.0 && (n & 1) == 1;
            return (if neg { -h1 } else { h1 }) as f32;
        }
    }
    eval_integer::<M>(x, n) as f32
}

/// Nonnegative integer degree $n \in [6, 512]$ for finite nonzero $x$:
/// parity reduces to $y = |x| > 0$, scaled double-word recurrence runs on the
/// fast path, and `Quad` resolves any cancellation above 30 bits.
#[expect(
    clippy::inline_always,
    reason = "Recurrence fast path stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_integer<M: Multiplier>(x: f64, n: u32) -> f64 {
    let y = x.abs();
    let neg = x < 0.0 && (n & 1) == 1;
    if y >= 1e60 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if y < f64::from_bits(0x2d50_0000_0000_0000) {
        // |x| < 2^-298: run directly in Quad so subnormal 2y never loses bits.
        return HermiteCold::integer_quad(y, n, neg);
    }
    let two_y = 2.0 * y;
    let mut h0 = (1.0_f64, 0.0_f64);
    let mut h1 = (two_y, 0.0_f64);
    let mut exp = 0_i64;
    let mut peak = two_y.max(1.0);
    for k in 1..n {
        let two_k = f64::from(2 * k);
        let (p_hi, p_lo) = M::scale_double(two_y, h1);
        let (q_hi, q_lo) = M::scale_double(two_k, h0);
        let (s_hi, s_err) = p_hi.two_sum(-q_hi);
        let (n_hi, n_lo) = s_hi.fast_two_sum(s_err + (p_lo - q_lo));
        h0 = h1;
        h1 = (n_hi, n_lo);
        let mag = n_hi.abs();
        peak = peak.max(mag);
        if mag > SCALE_HIGH {
            h0 = (h0.0 * TWO_POW_NEG_512, h0.1 * TWO_POW_NEG_512);
            h1 = (h1.0 * TWO_POW_NEG_512, h1.1 * TWO_POW_NEG_512);
            peak *= TWO_POW_NEG_512;
            exp += 512;
        } else if mag < SCALE_LOW && h0.0.abs() < SCALE_LOW && (mag > 0.0 || h0.0 != 0.0) {
            h0 = (h0.0 * TWO_POW_512, h0.1 * TWO_POW_512);
            h1 = (h1.0 * TWO_POW_512, h1.1 * TWO_POW_512);
            peak *= TWO_POW_512;
            exp -= 512;
        }
    }
    let mag = h1.0.abs();
    if !peak.is_finite() || mag <= peak * f64::from_bits(0x3e10_0000_0000_0000) {
        return HermiteCold::integer_quad(y, n, neg);
    }
    if exp == 0 && (f64::MIN_POSITIVE..SCALE_HIGH).contains(&mag) {
        let value = h1.0 + h1.1;
        return if neg { -value } else { value };
    }
    let wide = Wide::new(h1, exp);
    let signed = if neg { wide.negated() } else { wide };
    signed.round()
}
