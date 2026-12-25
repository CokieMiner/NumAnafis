//! Dawson's integral $D(x) = e^{-x^2}\int_{0}^{x} e^{t^2}dt$ and the
//! imaginary error function $\operatorname{erfi} x = \frac{2}{\sqrt\pi}e^{x^2}D(x)$.
//!
//! Binary64: below $1/4$, $D(x)$ and $\operatorname{erfi} x$ are odd series
//! $x\thinspace p(x^2)$ (`DAWSON_ODD`, `ERFI_ODD`) with double-word heads; from
//! $1/4$ to 32, $D$ is the polynomial of the row of `DAWSON_TABLE` (sixteen per
//! binade), and from 32 on its asymptotic series
//! $\frac{1}{2x}\sum_{n} (2n - 1)!!/(2x^2)^n$. From $1/4$ on,
//! $\operatorname{erfi} x$ is $\frac{2}{\sqrt\pi}D(x)$ as a double word times
//! the exponential of `exp.rs` at the exact double word of $x^2$
//! (`Power::reduce_sum`). Binary32 evaluates polynomials of lower degree in
//! binary64, on eight rows per binade, and rounds once. The proofs are in
//! `dawson.md`, and `dawson.py` generates the tables and certifies the
//! thresholds and the error sums.

use super::{Gaussian, Kernel, Multiplier, Power, Tables};

/// The function a kernel evaluates.
const DAWSON: u8 = 0;
const IMAGINARY: u8 = 1;

/// 26: below it the scale $2^m T$ of $e^{x^2}$ and the result of
/// $\operatorname{erfi}$ are finite.
const NORMAL: f64 = 26.0;

/// The least binary64 value from which $\operatorname{erfi}$ rounds to
/// $+\infty$ (`dawson.py`).
const OVERFLOW: f64 = f64::from_bits(0x403a_b6ca_dfb6_2b44);

/// 10: from it on binary32 $\operatorname{erfi}$ overflows, and below it
/// $x^2 < 128$.
const OVERFLOW32: f64 = 10.0;

/// The word of $1/4$ shifted by 48 and by 49: the row of `DAWSON_TABLE`
/// (`DAWSON_TABLE32`) of $x \ge 1/4$ is the word of $x$ shifted by 48 (49), less
/// this.
const BASE: usize = 0x3fd0;
const BASE32: usize = 0x1fe8;

/// Dawson's integral and the imaginary error function of one native format.
pub trait DawsonIntegral: Sized {
    /// $D(x) = e^{-x^2}\int_{0}^{x} e^{t^2}dt$: odd, $\pm 0$ at $\pm\infty$, and
    /// the zero $\pm 0$ kept.
    fn dawson(self) -> Self;

    /// $\operatorname{erfi} x = \frac{2}{\sqrt\pi}\int_{0}^{x} e^{t^2}dt$: odd,
    /// $\pm\infty$ at $\pm\infty$, and the zero $\pm 0$ kept.
    fn erfi(self) -> Self;
}

impl DawsonIntegral for f32 {
    #[inline]
    fn dawson(self) -> Self {
        Binary32Dawson::<DAWSON>::evaluate(self, (), ())
    }

    #[inline]
    fn erfi(self) -> Self {
        Binary32Dawson::<IMAGINARY>::evaluate(self, (), ())
    }
}

impl DawsonIntegral for f64 {
    #[inline]
    fn dawson(self) -> Self {
        Binary64Dawson::<DAWSON>::evaluate(self, (), ())
    }

    #[inline]
    fn erfi(self) -> Self {
        Binary64Dawson::<IMAGINARY>::evaluate(self, (), ())
    }
}

/// Binary64 $D$ or $\operatorname{erfi}$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Dawson<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64Dawson<FUNCTION> {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        let a = x.abs();
        if FUNCTION == DAWSON {
            if (Gaussian::TINY..0.25).contains(&a) {
                let (high, low) = Gaussian::odd::<M>(a, Tables::DAWSON_ODD);
                (high + low).copysign(x)
            } else if (0.25..Gaussian::LARGE).contains(&a) {
                let (high, low) = Gaussian::binade::<M>(a, Tables::DAWSON_TABLE, BASE);
                (high + low).copysign(x)
            } else if (Gaussian::LARGE..Gaussian::HUGE).contains(&a) {
                asymptotic::<M>(a).copysign(x)
            } else {
                extreme_dawson(x)
            }
        } else if (Gaussian::TINY..0.25).contains(&a) {
            let (high, low) = Gaussian::odd::<M>(a, Tables::ERFI_ODD);
            (high + low).copysign(x)
        } else if (0.25..NORMAL).contains(&a) {
            let (square, square_low) = M::two_product(a, a);
            let (high, low) =
                Gaussian::product::<M>(Power::reduce_sum::<M>(square, square_low), scaled::<M>(a));
            (high + low).copysign(x)
        } else {
            ExtremeImaginary::evaluate_cold(x, (), ())
        }
    }
}

/// Binary32 $D$ or $\operatorname{erfi}$, evaluated in binary64 and rounded
/// once, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Dawson<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32Dawson<FUNCTION> {
    type First = f32;
    type Second = ();
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, (): (), (): ()) -> f32 {
        let wide = f64::from(x);
        let a = wide.abs();
        let value = if FUNCTION == DAWSON {
            if a < 0.25 {
                Gaussian::odd32::<M>(a, Tables::DAWSON_ODD32)
            } else if a < Gaussian::LARGE {
                Gaussian::binade32::<M>(a, Tables::DAWSON_TABLE32, BASE32)
            } else if x.is_nan() {
                a
            } else {
                // Terms n = 0 to 4 of the asymptotic series; +0 at +inf.
                let r = 1.0 / (a * a);
                let series = M::mul_add(
                    r * r,
                    M::mul_add(r, 6.5625, 1.875),
                    M::mul_add(r, 0.75, 0.5),
                );
                M::mul_add(r, series, 1.0) / (a + a)
            }
        } else if a < 0.25 {
            Gaussian::odd32::<M>(a, Tables::ERFI_ODD32)
        } else if a < OVERFLOW32 {
            let [scale, _] = Tables::TWO_OVER_ROOT_PI;
            scale
                * Power::exponential32::<M>(a * a)
                * Gaussian::binade32::<M>(a, Tables::DAWSON_TABLE32, BASE32)
        } else if x.is_nan() {
            a
        } else {
            f64::INFINITY
        };
        value.copysign(wide) as f32
    }
}

/// $D$ of the other operands: NaN, $x$ below $2^{-900}$ (the zero $\pm 0$
/// kept), and $1/(2x)$ rounded once from $2^{900}$ on ($\pm 0$ at $\pm\infty$).
#[cold]
#[inline(never)]
fn extreme_dawson(x: f64) -> f64 {
    let a = x.abs();
    if x.is_nan() || a < Gaussian::TINY {
        x
    } else {
        (0.5 / a).copysign(x)
    }
}

/// $\operatorname{erfi}$ of the other operands: NaN, $(c_{0} + c_{0,l})x$
/// rounded once below $2^{-900}$ (the zero $\pm 0$ kept), from 26 to
/// `OVERFLOW` the exact sum $T(g + \operatorname{RN}(t(g + g_{l}) + g_{l}))$
/// of two products, scaled by $2^m$ and rounded once, and $\pm\infty$ beyond.
#[derive(Clone, Copy, Debug)]
struct ExtremeImaginary;

impl Kernel for ExtremeImaginary {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        let a = x.abs();
        if x.is_nan() || a == 0.0 {
            x
        } else if a < Gaussian::TINY {
            Gaussian::tiny(x, Tables::ERFI_ODD)
        } else if a < OVERFLOW {
            let (square, square_low) = M::two_product(a, a);
            Gaussian::cold::<M>(Power::reduce_sum::<M>(square, square_low), scaled::<M>(a))
                .copysign(x)
        } else {
            f64::INFINITY.copysign(x)
        }
    }
}

/// $\frac{2}{\sqrt\pi}D(a)$ for $a \in [1/4, 32)$ as a double word $g + g_{l}$:
/// the exact product of the high words, then the cross terms in one rounding
/// each.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn scaled<M: Multiplier>(a: f64) -> (f64, f64) {
    let [scale, scale_low] = Tables::TWO_OVER_ROOT_PI;
    let (high, low) = Gaussian::binade::<M>(a, Tables::DAWSON_TABLE, BASE);
    let (product, error) = M::two_product(scale, high);
    (
        product,
        M::mul_add(scale, low, M::mul_add(scale_low, high, error)),
    )
}

/// $D(a)$ for $a \in [32, 2^{900})$: $(1 + rQ(r))/(2a)$ with
/// $r = \operatorname{RN}(\operatorname{RN}(1/a)^2)$ and the terms $n = 0$ to 7
/// of the asymptotic series (coefficients $(2n - 1)!!/2^n$, exact), one
/// division corrected by its exact remainder.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn asymptotic<M: Multiplier>(a: f64) -> f64 {
    let inverse = 1.0 / a;
    let r = inverse * inverse;
    let square = r * r;
    let series = M::mul_add(
        square,
        M::mul_add(
            square,
            M::mul_add(
                square,
                1_055.742_187_5,
                M::mul_add(r, 162.421_875, 29.531_25),
            ),
            M::mul_add(r, 6.5625, 1.875),
        ),
        M::mul_add(r, 0.75, 0.5),
    );
    let quotient = 0.5 * inverse;
    let remainder = M::exact_mul_add(-quotient, a, 0.5);
    M::mul_add(M::mul_add(0.5 * r, series, remainder), inverse, quotient)
}
