//! Complex logarithms $\log_{b} z = \log_{b}|z| + i\arg z/\ln b$ for
//! $b = e, 2, 10$, and $\ln(1 + z)$.
//!
//! The real part is $\log_{b}(x^2 + y^2)/2$. Binary64 forms $x^2 + y^2$ as a
//! double word from exact squares and takes its logarithm from the reduction
//! of `log.rs` with the low-word correction of $\ln(1 + x)$. Within $2^{-20}$
//! of 1 it uses instead $\ln(1 + D) = D - D^2/2 + D^3/3$ with
//! $D = x^2 + y^2 - 1$ as a double word, formed exactly by `Scaled` when it is
//! below $2^{-36}$. The imaginary part is the angle of `Bearing` as an
//! unevaluated sum, times $1/\ln b$ as a double word, rounded once. Beyond
//! $[2^{-500}, 2^{500})$ the real part is
//! $\log_{b} a + \log_{b}(1 + (b/a)^2)/2$ for the larger magnitude $a$.
//! $\ln(1 + z)$ is $\ln((1 + x) + iy)$ where $1 + x$ is exact; otherwise its
//! real part is $\ln(1 + D)/2$ with $D = 2x + x^2 + y^2$ as a double word, and
//! its angle that of the double word $1 + x$. The binary32 functions are in
//! `complex_binary32.rs`. The proofs are in `complex.md`, and `complex.py`
//! certifies the error sums.

use crate::types::Complex;

use super::{
    BINARY_LOGARITHM, Bearing, Binary, DECIMAL_LOGARITHM, Kernel, Logarithm, Multiplier,
    NATURAL_LOGARITHM, Reduction, Scaled, Tables,
};

/// $2^{-20}$: within it of 1, $x^2 + y^2 = 1 + D$ takes the series of
/// $\ln(1 + D)$.
const NEAR: f64 = f64::from_bits(0x3eb0_0000_0000_0000);

/// $2^{-36}$: below it $D$ is formed exactly.
const CLOSE: f64 = f64::from_bits(0x3db0_0000_0000_0000);

/// $2^{-969}$: below it the low word of $D$ could be subnormal.
const TINY_DIFFERENCE: f64 = f64::from_bits(0x0360_0000_0000_0000);

/// $2^{-499}$: below it the scaled angle is formed from $|y|/x$ directly.
const TINY_ANGLE: f64 = f64::from_bits(0x20c0_0000_0000_0000);

/// $2^{500}$: from it $\ln(1 + z)$ is $\ln$ of the rounded $1 + z$.
const LARGE: f64 = f64::from_bits(0x5f30_0000_0000_0000);

/// $2^{53}$: up to it, $1 + x$ is exact for $x \le -1/2$.
const EXACT: f64 = 9_007_199_254_740_992.0;

/// The word of $2^{-500}$, and the span of words from it to $2^{500}$.
const MINIMUM: u64 = 0x20b0_0000_0000_0000;
const WINDOW: u64 = 0x3e80_0000_0000_0000;

/// $2^{499}$: the fast path of $\ln(1 + z)$ keeps $|1 + x| < 2^{500}$ below it.
const LIMIT: f64 = f64::from_bits(0x5f20_0000_0000_0000);

/// $2^{-30}$: a sum $D$ below this fraction of its terms is formed exactly.
const CANCELLATION: f64 = f64::from_bits(0x3e10_0000_0000_0000);

/// The complex logarithms of one native format.
pub trait ComplexLogarithm: Sized {
    /// $\ln z = \ln|z| + i\arg z$, $\arg z \in [-\pi, \pi]$, with
    /// $\ln\bar z = \overline{\ln z}$ and the C11 Annex G (G.6.3.2) special
    /// values.
    fn ln(self) -> Self;

    /// $\ln z/\ln 2$, with the special values of `ln` scaled.
    fn log2(self) -> Self;

    /// $\ln z/\ln 10$, with the special values of `ln` scaled.
    fn log10(self) -> Self;

    /// $\ln(1 + z)$, accurate near zero, with the cut $x < -1$ on the real
    /// axis and the special values of `ln` at $1 + z$; for $x > -1/2$ on the
    /// real axis, the real `ln_1p` (so $\pm 0$ is kept).
    fn ln_1p(self) -> Self;
}

impl ComplexLogarithm for Complex<f64> {
    #[inline]
    fn ln(self) -> Self {
        Binary64ComplexLogarithm::<NATURAL_LOGARITHM>::evaluate(self, (), ())
    }

    #[inline]
    fn log2(self) -> Self {
        Binary64ComplexLogarithm::<BINARY_LOGARITHM>::evaluate(self, (), ())
    }

    #[inline]
    fn log10(self) -> Self {
        Binary64ComplexLogarithm::<DECIMAL_LOGARITHM>::evaluate(self, (), ())
    }

    #[inline]
    fn ln_1p(self) -> Self {
        Binary64ComplexLn1p::evaluate(self, (), ())
    }
}

/// A binary64 complex logarithm of base $e$, 2, or 10, instantiated per
/// `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexLogarithm<const BASE: usize>;

impl<const BASE: usize> Kernel for Binary64ComplexLogarithm<BASE> {
    type First = Complex<f64>;
    type Second = ();
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f64>, (): (), (): ()) -> Complex<f64> {
        fast::<M, BASE>(z)
            .unwrap_or_else(|| CompleteComplexLogarithm::<BASE>::evaluate_cold(z, (), ()))
    }
}

/// Binary64 $\ln(1 + z)$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexLn1p;

impl Kernel for Binary64ComplexLn1p {
    type First = Complex<f64>;
    type Second = ();
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f64>, (): (), (): ()) -> Complex<f64> {
        let Complex { re: x, im: y } = z;
        if (-EXACT..=-0.5).contains(&x) {
            // 1 + x is exact.
            return fast::<M, NATURAL_LOGARITHM>(Complex { re: 1.0 + x, im: y })
                .unwrap_or_else(|| CompleteComplexLn1p::evaluate_cold(z, (), ()));
        }
        let across = y.abs();
        if (x > -0.5 || x < -EXACT)
            && x.abs() < LIMIT
            && across < LIMIT
            && (y == 0.0 || across.to_bits() >= MINIMUM)
        {
            let (shifted, shifted_low) = 1.0.two_sum(x);
            if y == 0.0 {
                // On the real axis: the real ln(1 + x) from -1/2 on, bit for bit,
                // and the angle 0 or pi.
                let real_part = if x > -0.5 {
                    Some(Reduction::ln_1p::<M>(x))
                } else {
                    shifted_modulus::<M>(x, y)
                };
                if let Some(re) = real_part {
                    let [pi, _] = Tables::PI;
                    let angle = if shifted < 0.0 { pi } else { 0.0 };
                    return Complex {
                        re,
                        im: angle.copysign(y),
                    };
                }
            } else if let Some(re) = shifted_modulus::<M>(x, y) {
                let (high, low) =
                    Bearing::inside::<M, true, false>(across, 0.0, shifted, shifted_low);
                return Complex {
                    re,
                    im: (high + low).copysign(y),
                };
            }
        }
        CompleteComplexLn1p::evaluate_cold(z, (), ())
    }
}

/// $\ln(1 + z)$ for every operand `Binary64ComplexLn1p` leaves.
#[derive(Clone, Copy, Debug)]
struct CompleteComplexLn1p;

impl Kernel for CompleteComplexLn1p {
    type First = Complex<f64>;
    type Second = ();
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f64>, (): (), (): ()) -> Complex<f64> {
        let Complex { re: x, im: y } = z;
        if !((x > -0.5 || x < -EXACT) && x.abs() < LARGE && y.abs() < LARGE) {
            // 1 + x is exact for -2^53 <= x <= -1/2; from 2^500 on its rounding
            // moves ln by less than 2^-499.
            return CompleteComplexLogarithm::<NATURAL_LOGARITHM>::run::<M>(
                Complex { re: 1.0 + x, im: y },
                (),
                (),
            );
        }
        let (shifted, shifted_low) = 1.0.two_sum(x);
        let re = if y == 0.0 && x > -0.5 {
            // On the real axis: the real ln(1 + x), bit for bit.
            Logarithm::ln_1p(x)
        } else {
            shifted_modulus::<M>(x, y)
                .unwrap_or_else(|| exact_series::<M, NATURAL_LOGARITHM, true>(x, y))
        };
        let (high, low) = Bearing::of_sum::<M>(y, shifted, shifted_low);
        let angle = if high < TINY_ANGLE && y != 0.0 {
            tiny_angle::<M, NATURAL_LOGARITHM>(y.abs(), shifted, shifted_low)
        } else {
            high + low
        };
        Complex {
            re,
            im: angle.copysign(y),
        }
    }
}

/// $\log_{b} z$ for every operand `fast` leaves: zero, infinite, and NaN
/// components (C11 Annex G), a magnitude outside $[2^{-500}, 2^{500})$, $D$
/// formed exactly, and tiny angles.
#[derive(Clone, Copy, Debug)]
struct CompleteComplexLogarithm<const BASE: usize>;

impl<const BASE: usize> Kernel for CompleteComplexLogarithm<BASE> {
    type First = Complex<f64>;
    type Second = ();
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f64>, (): (), (): ()) -> Complex<f64> {
        let Complex { re: x, im: y } = z;
        let (larger, smaller) = (x.abs().max(y.abs()), x.abs().min(y.abs()));
        let re = if x.is_infinite() || y.is_infinite() {
            f64::INFINITY
        } else if x.is_nan() || y.is_nan() {
            f64::NAN
        } else if x == 0.0 || y == 0.0 {
            // On an axis (or zero): the real logarithm, bit for bit.
            match BASE {
                NATURAL_LOGARITHM => Logarithm::ln(larger),
                BINARY_LOGARITHM => Logarithm::log2(larger),
                _ => Logarithm::log10(larger),
            }
        } else if larger.to_bits().wrapping_sub(MINIMUM) < WINDOW {
            modulus::<M, BASE>(larger, smaller)
                .unwrap_or_else(|| exact_series::<M, BASE, false>(larger, smaller))
        } else {
            // log_b a + log_b(1 + (b/a)^2)/2, with |log_b a| >= 150.
            let (high, tail) =
                Reduction::new::<M, BASE>(Reduction::word(larger)).evaluate::<M, BASE>(-0.0);
            let ratio = smaller / larger;
            let [inverse, _] = Tables::LOG_RECIPROCALS
                .get(BASE)
                .copied()
                .unwrap_or_default();
            let correction = 0.5 * Logarithm::ln_1p(ratio * ratio) * inverse;
            high + (tail + correction)
        };
        let (high, low) = Bearing::of::<M>(y, x);
        let angle =
            if BASE != NATURAL_LOGARITHM && high < TINY_ANGLE && y != 0.0 && x < f64::INFINITY {
                tiny_angle::<M, BASE>(y.abs(), x, 0.0)
            } else {
                scale::<M, BASE>(high, low)
            };
        Complex {
            re,
            im: angle.copysign(y),
        }
    }
}

/// $\log_{b} z$ where the larger magnitude is in $[2^{-500}, 2^{500})$ and the
/// smaller is zero or at least $2^{-500}$; `None` where $D$ is formed exactly
/// or, for $b \ne e$, the angle is below $2^{-499}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn fast<M: Multiplier, const BASE: usize>(z: Complex<f64>) -> Option<Complex<f64>> {
    // The magnitudes ordered as words, so that a NaN is the larger.
    let (along, across) = (z.re.to_bits() << 1 >> 1, z.im.to_bits() << 1 >> 1);
    let larger = f64::from_bits(along.max(across));
    let smaller = f64::from_bits(along.min(across));
    if larger.to_bits().wrapping_sub(MINIMUM) < WINDOW
        && (smaller == 0.0 || smaller.to_bits() >= MINIMUM)
    {
        let (re, (high, low)) = if smaller == 0.0 {
            // On an axis: the real logarithm, bit for bit, and the angle 0,
            // pi, or pi/2.
            let (logarithm, tail) =
                Reduction::new::<M, BASE>(larger.to_bits()).evaluate::<M, BASE>(-0.0);
            let angle = if z.im != 0.0 {
                Tables::HALF_PI
            } else if z.re.is_sign_negative() {
                Tables::PI
            } else {
                [0.0, 0.0]
            };
            (logarithm + tail, angle.into())
        } else {
            (
                modulus::<M, BASE>(larger, smaller)?,
                Bearing::inside::<M, false, false>(z.im.abs(), 0.0, z.re, 0.0),
            )
        };
        if BASE != NATURAL_LOGARITHM && high < TINY_ANGLE && high != 0.0 {
            return None;
        }
        Some(Complex {
            re,
            im: scale::<M, BASE>(high, low).copysign(z.im),
        })
    } else {
        None
    }
}

/// $\log_{b}(a^2 + b^2)/2$ for $a \in [2^{-500}, 2^{500})$ and
/// $0 < b \le a$, or `None` where $D$ must be formed exactly.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn modulus<M: Multiplier, const BASE: usize>(larger: f64, smaller: f64) -> Option<f64> {
    let (first, first_error) = M::two_product(larger, larger);
    let (second, second_error) = M::two_product(smaller, smaller);
    // Fast2Sum: first >= second.
    let sum = first + second;
    let sum_error = (first - sum) + second;
    let rest = sum_error + (first_error + second_error);
    // Exact (Sterbenz) near 1.
    let difference = sum - 1.0;
    if difference.abs() > NEAR {
        let (high, tail) = Reduction::new::<M, BASE>(sum.to_bits()).evaluate_sum::<M, BASE>(rest);
        let value = high + tail;
        Some(0.5 * value)
    } else if difference.abs() >= CLOSE
        || (sum_error == 0.0 && first_error == 0.0 && second_error == 0.0)
    {
        // D = difference + the exact low terms: Fast2Sum when the difference
        // dominates or the low terms vanish.
        let high = difference + rest;
        Some(series::<M, BASE>(high, (difference - high) + rest))
    } else {
        None
    }
}

/// $\ln((1 + x)^2 + y^2)/2 = \ln(1 + D)/2$ with $D = 2x + x^2 + y^2$ as a
/// double word from exact squares and two `TwoSum`s, or `None` when it
/// cancels below $2^{-30}$ of its terms or falls below $2^{-969}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn shifted_modulus<M: Multiplier>(x: f64, y: f64) -> Option<f64> {
    let (square, square_error) = M::two_product(x, x);
    let (other, other_error) = M::two_product(y, y);
    let double = x + x;
    let (first, first_error) = double.two_sum(other);
    let (sum, sum_error) = first.two_sum(square);
    let rest = (first_error + sum_error) + (square_error + other_error);
    if sum.abs() < CANCELLATION * (double.abs() + other + square) || sum.abs() < TINY_DIFFERENCE {
        return None;
    }
    // Fast2Sum: |sum| >= |rest|.
    let high = sum + rest;
    let low = (sum - high) + rest;
    Some(if high.abs() > NEAR {
        let (shifted, shifted_error) = 1.0.two_sum(high);
        let (logarithm, tail) = Reduction::new::<M, NATURAL_LOGARITHM>(shifted.to_bits())
            .evaluate_sum::<M, NATURAL_LOGARITHM>(shifted_error + low);
        let value = logarithm + tail;
        0.5 * value
    } else {
        series::<M, NATURAL_LOGARITHM>(high, low)
    })
}

/// $\log_{b}(1 + D)/2$ for the double word $D = h + l$, $|D| \le 2^{-20}$:
/// $(h + l - h^2(1/2 - h/3))/(2\ln b)$, the series to the cube.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn series<M: Multiplier, const BASE: usize>(high: f64, low: f64) -> f64 {
    let square = high * high;
    let correction = M::mul_add(-square, M::mul_add(high, -Tables::THIRD, 0.5), low);
    let value = if BASE == NATURAL_LOGARITHM {
        high + correction
    } else {
        let [inverse, inverse_low] = Tables::LOG_RECIPROCALS
            .get(BASE)
            .copied()
            .unwrap_or_default();
        let (product, error) = M::two_product(high, inverse);
        product + M::mul_add(inverse, correction, M::mul_add(high, inverse_low, error))
    };
    0.5 * value
}

/// The angle $H + L$ times $1/\ln b$ as a double word for $b \ne e$, rounded
/// once.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn scale<M: Multiplier, const BASE: usize>(high: f64, low: f64) -> f64 {
    if BASE == NATURAL_LOGARITHM {
        high + low
    } else {
        let [inverse, inverse_low] = Tables::LOG_RECIPROCALS
            .get(BASE)
            .copied()
            .unwrap_or_default();
        let (product, error) = M::two_product(high, inverse);
        product + M::mul_add(high, inverse_low, M::mul_add(low, inverse, error))
    }
}

/// `series` of the exact $D$ with $|D| \le 2^{-20}$: $a^2 + b^2 - 1$, or
/// $2x + x^2 + y^2$ when `SHIFTED`. As a double word, or, below $2^{-969}$,
/// where the low word could be subnormal and $D^2 < 2^{-1938}$, as $DI/2$
/// rounded once by `Scaled`.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn exact_series<M: Multiplier, const BASE: usize, const SHIFTED: bool>(
    first: f64,
    second: f64,
) -> f64 {
    let exact = Scaled::sum(if SHIFTED {
        [
            Scaled::float(first + first),
            Scaled::product(first, first),
            Scaled::product(second, second),
        ]
    } else {
        [
            Scaled::product(first, first),
            Scaled::product(second, second),
            Scaled::float(-1.0),
        ]
    });
    let (high, low) = exact.pair();
    if high.abs() >= TINY_DIFFERENCE {
        series::<M, BASE>(high, low)
    } else if BASE == NATURAL_LOGARITHM {
        exact.scale(-1).round()
    } else {
        // 2^600 D as a double word, times 1/ln b.
        let inverse = Tables::LOG_RECIPROCALS
            .get(BASE)
            .copied()
            .unwrap_or_default();
        let (product, product_low) = M::double_product(exact.scale(600).pair(), inverse.into());
        Scaled::float(product)
            .add(Scaled::float(product_low))
            .scale(-601)
            .round()
    }
}

/// $\operatorname{RN}(|y|/((x + x_{l})\ln b))$ for $0 < |y| < 2^{-499}x$ and a
/// finite double word $x + x_{l}$ (the angle of $x = +\infty$ is 0 exactly),
/// where the angle is $|y|/(x + x_{l})$ within a relative $2^{-998}$: the
/// quotient of the significands times $1/\ln b$ as a double word, scaled and
/// rounded once by `Scaled` (also to a subnormal).
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn tiny_angle<M: Multiplier, const BASE: usize>(across: f64, x: f64, x_low: f64) -> f64 {
    let inverse = Tables::LOG_RECIPROCALS
        .get(BASE)
        .copied()
        .unwrap_or_default();
    let (across_exponent, x_exponent) = (across.exponent(), x.exponent());
    let numerator = across.scale(-across_exponent);
    let denominator = x.scale(-x_exponent);
    let denominator_low = x_low.scale(-x_exponent);
    let (product, product_low) = M::scale_double(numerator, inverse.into());
    let quotient = product / denominator;
    let remainder = M::exact_mul_add(-quotient, denominator, product);
    let quotient_low =
        (M::mul_add(-quotient, denominator_low, remainder) + product_low) / denominator;
    Scaled::float(quotient)
        .add(Scaled::float(quotient_low))
        .scale(across_exponent - x_exponent)
        .round()
}
