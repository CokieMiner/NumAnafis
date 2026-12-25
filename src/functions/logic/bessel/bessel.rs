//! Real Bessel functions $J_{\nu}(x)$, $Y_{\nu}(x)$, $I_{\nu}(x)$, and
//! $K_{\nu}(x)$ of continuous real order $\nu$ and real argument $x$
//! (`bessel.md`).

use super::{Angle, BesselModified, BesselOrdinary, Kernel, Multiplier, Rounding};

/// Selector for the four Bessel functions inside the generic `Kernel`.
const J: u8 = 0;
const Y: u8 = 1;
const I: u8 = 2;
const K: u8 = 3;

/// Real Bessel functions of one native format.
pub trait BesselFunction: Sized {
    /// Bessel function of the first kind $J_{\nu}(x)$ for $\nu =$ `order`.
    fn bessel_j(self, order: Self) -> Self;

    /// Bessel function of the second kind $Y_{\nu}(x)$ for $\nu =$ `order`.
    fn bessel_y(self, order: Self) -> Self;

    /// Modified Bessel function of the first kind $I_{\nu}(x)$ for $\nu =$ `order`.
    fn bessel_i(self, order: Self) -> Self;

    /// Modified Bessel function of the second kind $K_{\nu}(x)$ for $\nu =$ `order`.
    fn bessel_k(self, order: Self) -> Self;
}

impl BesselFunction for f32 {
    #[inline]
    fn bessel_j(self, order: Self) -> Self {
        Binary32Bessel::<J>::evaluate(self, order, ())
    }

    #[inline]
    fn bessel_y(self, order: Self) -> Self {
        Binary32Bessel::<Y>::evaluate(self, order, ())
    }

    #[inline]
    fn bessel_i(self, order: Self) -> Self {
        Binary32Bessel::<I>::evaluate(self, order, ())
    }

    #[inline]
    fn bessel_k(self, order: Self) -> Self {
        Binary32Bessel::<K>::evaluate(self, order, ())
    }
}

impl BesselFunction for f64 {
    #[inline]
    fn bessel_j(self, order: Self) -> Self {
        Binary64Bessel::<J>::evaluate(self, order, ())
    }

    #[inline]
    fn bessel_y(self, order: Self) -> Self {
        Binary64Bessel::<Y>::evaluate(self, order, ())
    }

    #[inline]
    fn bessel_i(self, order: Self) -> Self {
        Binary64Bessel::<I>::evaluate(self, order, ())
    }

    #[inline]
    fn bessel_k(self, order: Self) -> Self {
        Binary64Bessel::<K>::evaluate(self, order, ())
    }
}

/// Binary64 Bessel kernel, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Bessel<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64Bessel<FUNCTION> {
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
        match FUNCTION {
            J => j_kernel::<M>(x, nu),
            Y => y_kernel::<M>(x, nu),
            I => i_kernel::<M>(x, nu),
            _ => k_kernel::<M>(x, nu),
        }
    }
}

/// Binary32 Bessel kernel: evaluates the binary64 kernel on the widened
/// operands and narrows once to binary32.
#[derive(Clone, Copy, Debug)]
struct Binary32Bessel<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32Bessel<FUNCTION> {
    type First = f32;
    type Second = f32;
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, nu: f32, (): ()) -> f32 {
        let wide_x = f64::from(x);
        let wide_nu = f64::from(nu);
        let value = match FUNCTION {
            J => j_kernel::<M>(wide_x, wide_nu),
            Y => y_kernel::<M>(wide_x, wide_nu),
            I => i_kernel::<M>(wide_x, wide_nu),
            _ => k_kernel::<M>(wide_x, wide_nu),
        };
        value as f32
    }
}

/// Top-level $J_{\nu}(x)$ kernel.
#[expect(
    clippy::inline_always,
    reason = "Dispatches nu = -1, 0, 1 fast paths inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn j_kernel<M: Multiplier>(x: f64, nu: f64) -> f64 {
    if x.is_nan() || !nu.is_finite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return j_at_zero(x, nu);
    }
    if x.is_infinite() {
        return if x > 0.0 || Rounding::fract(nu) == 0.0 {
            0.0
        } else {
            f64::NAN
        };
    }
    if x < 0.0 {
        if Rounding::fract(nu) != 0.0 {
            return f64::NAN;
        }
        let val = BesselOrdinary::j_positive::<M>(-x, nu);
        return if Rounding::fract(0.5 * nu) == 0.0 {
            val
        } else {
            -val
        };
    }
    BesselOrdinary::j_positive::<M>(x, nu)
}

/// Top-level $Y_{\nu}(x)$ kernel.
#[expect(
    clippy::inline_always,
    reason = "Dispatches nu = -1, 0, 1 fast paths inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn y_kernel<M: Multiplier>(x: f64, nu: f64) -> f64 {
    if x.is_nan() || !nu.is_finite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return y_at_zero::<M>(nu);
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return 0.0;
    }
    BesselOrdinary::y_positive::<M>(x, nu)
}

/// Top-level $I_{\nu}(x)$ kernel.
#[expect(
    clippy::inline_always,
    reason = "Dispatches nu = -1, 0, 1 fast paths inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn i_kernel<M: Multiplier>(x: f64, nu: f64) -> f64 {
    if x.is_nan() || !nu.is_finite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return i_at_zero(x, nu);
    }
    if x.is_infinite() {
        if x > 0.0 {
            return f64::INFINITY;
        }
        if Rounding::fract(nu) == 0.0 {
            return if Rounding::fract(0.5 * nu) == 0.0 {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
        }
        return f64::NAN;
    }
    if x < 0.0 {
        if Rounding::fract(nu) != 0.0 {
            return f64::NAN;
        }
        let val = BesselModified::i_positive::<M>(-x, nu);
        return if Rounding::fract(0.5 * nu) == 0.0 {
            val
        } else {
            -val
        };
    }
    BesselModified::i_positive::<M>(x, nu)
}

/// Top-level $K_{\nu}(x)$ kernel.
#[expect(
    clippy::inline_always,
    reason = "Dispatches nu = 0, 1 fast paths inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn k_kernel<M: Multiplier>(x: f64, nu: f64) -> f64 {
    if x.is_nan() || !nu.is_finite() {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::INFINITY;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return 0.0;
    }
    BesselModified::k_nonneg::<M>(x, nu.abs())
}

/// $J_{\nu}(\pm 0)$ for finite $\nu$.
fn j_at_zero(x: f64, nu: f64) -> f64 {
    if nu == 0.0 {
        return 1.0;
    }
    if Rounding::fract(nu) == 0.0 {
        if Rounding::fract(0.5 * nu) != 0.0 {
            return if nu > 0.0 { x } else { -x };
        }
        return 0.0;
    }
    if nu > 0.0 {
        0.0
    } else if Rounding::fract(0.5 * Rounding::floor(-nu)) != 0.0 {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    }
}

/// $I_{\nu}(\pm 0)$ for finite $\nu$.
fn i_at_zero(x: f64, nu: f64) -> f64 {
    if nu == 0.0 {
        return 1.0;
    }
    if Rounding::fract(nu) == 0.0 {
        return if Rounding::fract(0.5 * nu) == 0.0 {
            0.0
        } else {
            x
        };
    }
    if nu > 0.0 {
        0.0
    } else if Rounding::fract(0.5 * Rounding::floor(-nu)) != 0.0 {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    }
}

/// $Y_{\nu}(\pm 0)$ for finite $\nu$.
#[expect(
    clippy::inline_always,
    reason = "Stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn y_at_zero<M: Multiplier>(nu: f64) -> f64 {
    if nu >= 0.0 {
        return f64::NEG_INFINITY;
    }
    if Rounding::fract(nu) != 0.0 && Rounding::fract(2.0 * nu) == 0.0 {
        return 0.0;
    }
    let [_, cos_pi] = Angle::sin_cos_pi_double::<M>((nu, 0.0));
    f64::INFINITY.copysign(-cos_pi.0)
}
