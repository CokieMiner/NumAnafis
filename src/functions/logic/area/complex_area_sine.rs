//! Complex inverse sine, cosine, cosecant, and secant, circular and
//! hyperbolic: $\arcsin z$, $\arccos z$, $\operatorname{acosh} z$, and their
//! forms at $1/z$ directly, and $\operatorname{asinh} z = -i\arcsin(iz)$ and
//! $\operatorname{acsch} z = i\operatorname{arccsc}(iz)$ through C11 Annex G's
//! identity.
//!
//! For $z = x + iy$, with $a = |x|$ and $b = |y|$, $E = 1 - a^2 + b^2$, and
//! $H = |1 - z^2| = \sqrt{E^2 + 4a^2b^2}$, the roots $Q = (H + E)/2$ and
//! $P = (H - E)/2$ of $X^2 - EX - a^2b^2$ give $\sqrt{1 - z^2}$, and
//!
//! $$
//! \arcsin z = \operatorname{sign}(x)\operatorname{atan2}(a, \sqrt{Q}) + i\operatorname{sign}(y)\frac{\ln(1 + 2M)}{2}, \qquad
//! M = P + b^2 + b\sqrt{Q} + a\sqrt{P},
//! $$
//!
//! with $\arccos z = \operatorname{atan2}(b, \operatorname{sign}(x)\sqrt{P})$ less
//! the same imaginary part. Every term of $M$ is nonnegative, and the larger
//! root is a sum of nonnegative terms, the smaller $a^2b^2$ over it. At $1/z$,
//! $|z|^4 - a^2 + b^2$ replaces $E$ and $M/|z|^4$ replaces $M$. Binary64 takes
//! the operands in the window from `Window` (`complex_area_sine_window.rs`) and
//! here the special values, the axes, and the asymptotic forms. Binary32 takes
//! the parts in one binary64 word each from `Window::parts32`, and the binary64
//! function on the axes, at infinite and NaN components, and at $1/z$ from
//! $2^{124}$ on. The proofs are in `complex_area_sine.md`, and
//! `complex_area_sine.py` certifies the error sums.

use crate::types::Complex;

use super::{
    Arcsine, AreaSine, Bearing, Binary, Kernel, Logarithm, Multiplier, NATURAL_LOGARITHM,
    Reduction, Root, Scaled, Tables, Window,
};

/// $2^{-240}$ and $2^{240}$: the fast path takes components between them, at
/// $1/z$ below $2^{120}$.
const SMALL: f64 = f64::from_bits(0x30f0_0000_0000_0000);
const LARGE: f64 = f64::from_bits(0x4ef0_0000_0000_0000);
const RECIPROCAL_LARGE: f64 = f64::from_bits(0x4770_0000_0000_0000);

/// $2^{-180}$: at $1/z$, components below it take the asymptotic form.
const TINY: f64 = f64::from_bits(0x34b0_0000_0000_0000);

/// The word of 1, the branch point.
const ONE: u64 = 0x3ff0_0000_0000_0000;

/// $2^{900}$: the scaling of a small numerator in a quotient.
const LIFT: i64 = 900;

/// The function a complex kernel evaluates: the circular sine and cosine, the
/// hyperbolic cosine, and the same at $1/z$.
const SINE: u8 = 0;
const COSINE: u8 = 1;
const AREA_COSINE: u8 = 2;
const COSECANT: u8 = 3;
const SECANT: u8 = 4;
const AREA_SECANT: u8 = 5;

/// The complex inverse circular sine, cosine, cosecant, and secant of one
/// native format, with $f(\bar z) = \overline{f(z)}$.
pub trait ComplexArcsine: Sized {
    /// $\arcsin z = -i\ln(iz + \sqrt{1 - z^2})$, odd, with the cuts
    /// $|x| \ge 1$ of the real axis and the special values of
    /// $-i\operatorname{asinh}(iz)$ (C11 Annex G, G.6.2.2).
    fn asin(self) -> Self;

    /// $\arccos z = \pi/2 - \arcsin z$, with real part in $[0, \pi]$, the cuts
    /// of $\arcsin$, and the C11 Annex G (G.6.1.1) special values.
    fn acos(self) -> Self;

    /// $\operatorname{arccsc} z = \arcsin(1/z)$, odd, with the cut $[-1, 1]$:
    /// at an infinite component (also with a NaN) the value at $1/z = 0$,
    /// at $\pm 0 \pm i0$ the value at $1/z = \pm\infty \mp i\infty$, and NaN at
    /// other NaN components.
    fn acsc(self) -> Self;

    /// $\operatorname{arcsec} z = \arccos(1/z)$, with the cut $[-1, 1]$ and the
    /// limits of `acsc`.
    fn asec(self) -> Self;
}

/// The complex inverse hyperbolic sine, cosine, cosecant, and secant of one
/// native format, with $f(\bar z) = \overline{f(z)}$.
pub trait ComplexAreaSine: Sized {
    /// $\operatorname{asinh} z = -i\arcsin(iz)$, odd, with the cuts $|y| \ge 1$
    /// of the imaginary axis and the C11 Annex G (G.6.2.2) special values.
    fn asinh(self) -> Self;

    /// $\operatorname{acosh} z = \pm i\arccos z$, with real part at least $0$,
    /// the cut $x < 1$ of the real axis, and the C11 Annex G (G.6.2.1) special
    /// values.
    fn acosh(self) -> Self;

    /// $\operatorname{acsch} z = \operatorname{asinh}(1/z) = i\operatorname{arccsc}(iz)$,
    /// odd, with the cut $[-i, i]$ and the limits of `acsc`.
    fn acsch(self) -> Self;

    /// $\operatorname{asech} z = \operatorname{acosh}(1/z)$, with the cuts
    /// $x \le 0$ and $x > 1$ of the real axis and the limits of `acsc`.
    fn asech(self) -> Self;
}

/// Both traits for one format over its kernel. The hyperbolic sine and
/// cosecant are the circular functions at $iz = -y + ix$, rotated back; the
/// negations are exact.
macro_rules! impl_complex_arcsine {
    ($float:ty, $kernel:ident) => {
        impl ComplexArcsine for Complex<$float> {
            #[inline]
            fn asin(self) -> Self {
                $kernel::<SINE>::evaluate(self, (), ())
            }

            #[inline]
            fn acos(self) -> Self {
                $kernel::<COSINE>::evaluate(self, (), ())
            }

            #[inline]
            fn acsc(self) -> Self {
                $kernel::<COSECANT>::evaluate(self, (), ())
            }

            #[inline]
            fn asec(self) -> Self {
                $kernel::<SECANT>::evaluate(self, (), ())
            }
        }

        impl ComplexAreaSine for Complex<$float> {
            #[inline]
            fn asinh(self) -> Self {
                let rotated = $kernel::<SINE>::evaluate(
                    Self {
                        re: -self.im,
                        im: self.re,
                    },
                    (),
                    (),
                );
                Self {
                    re: rotated.im,
                    im: -rotated.re,
                }
            }

            #[inline]
            fn acosh(self) -> Self {
                $kernel::<AREA_COSINE>::evaluate(self, (), ())
            }

            #[inline]
            fn acsch(self) -> Self {
                let rotated = $kernel::<COSECANT>::evaluate(
                    Self {
                        re: -self.im,
                        im: self.re,
                    },
                    (),
                    (),
                );
                Self {
                    re: -rotated.im,
                    im: rotated.re,
                }
            }

            #[inline]
            fn asech(self) -> Self {
                $kernel::<AREA_SECANT>::evaluate(self, (), ())
            }
        }
    };
}

impl_complex_arcsine!(f32, Binary32ComplexArcsine);
impl_complex_arcsine!(f64, Binary64ComplexArcsine);

/// A binary64 complex inverse sine function, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexArcsine<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64ComplexArcsine<FUNCTION> {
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
        let (along, across) = (z.re.abs(), z.im.abs());
        let span = if FUNCTION >= COSECANT {
            RECIPROCAL_LARGE.to_bits() - SMALL.to_bits()
        } else {
            LARGE.to_bits() - SMALL.to_bits()
        };
        if along.to_bits().wrapping_sub(SMALL.to_bits()) < span
            && across.to_bits().wrapping_sub(SMALL.to_bits()) < span
        {
            let (angle, logarithm) = match FUNCTION {
                SINE => Window::parts::<M, false, true>(z.re, along, across),
                COSECANT => Window::parts::<M, true, true>(z.re, along, across),
                COSINE | AREA_COSINE => Window::parts::<M, false, false>(z.re, along, across),
                _ => Window::parts::<M, true, false>(z.re, along, across),
            };
            arrange::<FUNCTION>(z, angle, logarithm)
        } else {
            ExtremeComplexArcsine::<FUNCTION>::evaluate_cold(z, (), ())
        }
    }
}

/// A binary32 complex inverse sine function, evaluated in binary64 and
/// instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexArcsine<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32ComplexArcsine<FUNCTION> {
    type First = Complex<f32>;
    type Second = ();
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 component to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f32>, (): (), (): ()) -> Complex<f32> {
        let wide = Complex {
            re: f64::from(z.re),
            im: f64::from(z.im),
        };
        // Finite nonzero components, below 2^124 at 1/z.
        let limit = if FUNCTION >= COSECANT {
            0x7d7f_ffff
        } else {
            0x7f7f_ffff
        };
        let value = if z.re.abs().to_bits().wrapping_sub(1) < limit
            && z.im.abs().to_bits().wrapping_sub(1) < limit
        {
            let (along, across) = (wide.re.abs(), wide.im.abs());
            let (angle, logarithm) = match FUNCTION {
                SINE => Window::parts32::<M, false, true>(wide.re, along, across),
                COSECANT => Window::parts32::<M, true, true>(wide.re, along, across),
                COSINE | AREA_COSINE => Window::parts32::<M, false, false>(wide.re, along, across),
                _ => Window::parts32::<M, true, false>(wide.re, along, across),
            };
            arrange::<FUNCTION>(wide, angle, logarithm)
        } else {
            ExtremeComplexArcsine::<FUNCTION>::evaluate_cold(wide, (), ())
        };
        Complex {
            re: value.re as f32,
            im: value.im as f32,
        }
    }
}

/// The functions for every operand the fast path leaves: special values and
/// the axes here, other operands in `off_axes`. The angle is the sine's in
/// $[0, \pi/2]$ or the cosine's in $[0, \pi]$.
#[derive(Clone, Copy, Debug)]
struct ExtremeComplexArcsine<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for ExtremeComplexArcsine<FUNCTION> {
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
        let (x, along, across) = (z.re, z.re.abs(), z.im.abs());
        let reciprocal = FUNCTION >= COSECANT;
        let sine = FUNCTION == SINE || FUNCTION == COSECANT;
        let negative = x.is_sign_negative();
        let [half_pi, _] = Tables::HALF_PI;
        let [pi, _] = Tables::PI;
        let [three_quarters_pi, _] = Tables::THREE_QUARTERS_PI;
        let quarter_pi = 0.5 * half_pi;
        // The angles at the infinities: arcsin of a real infinity, an imaginary
        // one, and a diagonal one, and arccos of the same.
        let (real_limit, imaginary_limit, diagonal_limit) = if sine {
            (half_pi, 0.0, quarter_pi)
        } else if negative {
            (pi, half_pi, three_quarters_pi)
        } else {
            (0.0, half_pi, quarter_pi)
        };
        let (angle, logarithm) = if along.is_infinite() || across.is_infinite() {
            if reciprocal {
                // 1/z = 0, also with a NaN.
                (imaginary_limit, 0.0)
            } else if along.is_nan() || across.is_nan() {
                (f64::NAN, f64::INFINITY)
            } else if along.is_infinite() && across.is_infinite() {
                (diagonal_limit, f64::INFINITY)
            } else if along.is_infinite() {
                (real_limit, f64::INFINITY)
            } else {
                (imaginary_limit, f64::INFINITY)
            }
        } else if along.is_nan() || across.is_nan() {
            // arcsin(+-0 + iNaN) = +-0 + iNaN and arccos(+-0 + iNaN) = pi/2 + iNaN.
            (
                if along == 0.0 && (FUNCTION == SINE || FUNCTION == COSINE) {
                    imaginary_limit
                } else {
                    f64::NAN
                },
                f64::NAN,
            )
        } else if across == 0.0 {
            // On the real axis: the real functions, bit for bit.
            if reciprocal && along == 0.0 {
                // 1/z = +-inf -+ i inf.
                (diagonal_limit, f64::INFINITY)
            } else if (along <= 1.0) != reciprocal || along.to_bits() == ONE {
                let angle = match FUNCTION {
                    SINE => Arcsine::asin(along),
                    COSINE | AREA_COSINE => Arcsine::acos(x),
                    COSECANT => Arcsine::acsc(along),
                    _ => Arcsine::asec(x),
                };
                (angle, 0.0)
            } else {
                (
                    real_limit,
                    if reciprocal {
                        AreaSine::asech(along)
                    } else {
                        AreaSine::acosh(along)
                    },
                )
            }
        } else if along == 0.0 {
            // On the imaginary axis.
            (
                imaginary_limit,
                if reciprocal {
                    AreaSine::acsch(across)
                } else {
                    AreaSine::asinh(across)
                },
            )
        } else {
            off_axes::<M, FUNCTION>(x, along, across)
        };
        // A NaN imaginary part signs the result as +0 would.
        let signs = if across.is_nan() {
            Complex { re: x, im: 0.0 }
        } else {
            z
        };
        arrange::<FUNCTION>(signs, angle, logarithm)
    }
}

/// The angle and the logarithm for finite nonzero components outside the
/// window: the asymptotic forms where $|z|$ or $|1/z|$ is large, $1/z$ where it
/// is small, and next to the axes the real functions and one quotient.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn off_axes<M: Multiplier, const FUNCTION: u8>(x: f64, along: f64, across: f64) -> (f64, f64) {
    let reciprocal = FUNCTION >= COSECANT;
    let sine = FUNCTION == SINE || FUNCTION == COSECANT;
    let [half_pi, _] = Tables::HALF_PI;
    let larger = along.max(across);
    let factor = |value: f64| if reciprocal { value } else { 1.0 };
    if (!reciprocal && larger >= LARGE) || (reciprocal && larger < TINY) {
        asymptotic::<M, FUNCTION>(x, along, across)
    } else if reciprocal && larger >= RECIPROCAL_LARGE {
        // At 1/z with |1/z| <= 2^-120: arcsin w = w and arccos w = pi/2 - w,
        // the quotients by |z|^2 scaled so that the larger component is in
        // [1, 2).
        let exponent = larger.exponent();
        let (real, imaginary) = (along.scale(-exponent), across.scale(-exponent));
        let norm = M::sum_of_squares(real, imaginary);
        (
            if sine {
                Scaled::quotient::<M>(real, norm, -exponent)
            } else {
                half_pi
            },
            Scaled::quotient::<M>(imaginary, norm, -exponent),
        )
    } else if across < SMALL {
        // Next to the real axis, at w = z or 1/z: sqrt(b) both ways at the
        // branch point; inside |w| < 1 the real angle and
        // b/(f sqrt|1 - a^2|) with f = 1 or a; outside, pi/2 or that quotient,
        // and the real acosh.
        let quotient = if along.to_bits() == ONE {
            Root::sqrt(across)
        } else {
            let (square, square_error) = M::two_product(along, along);
            let (difference, difference_error) = 1.0.two_sum(-square);
            let low = difference_error - square_error;
            if along < 1.0 {
                root_quotient::<M>(across, (difference, low), factor(along))
            } else {
                root_quotient::<M>(across, (-difference, -low), factor(along))
            }
        };
        if (along < 1.0) == reciprocal || along.to_bits() == ONE {
            // pi/2 - phi or pi - phi with the low word of the constant:
            // Fast2Sum, phi <= 2^-60.
            let complement = |[high, low]: [f64; 2]| {
                let value = high - quotient;
                value + (((high - value) - quotient) + low)
            };
            let angle = if sine {
                complement(Tables::HALF_PI)
            } else if x < 0.0 {
                complement(Tables::PI)
            } else {
                quotient
            };
            let logarithm = if along.to_bits() == ONE {
                quotient
            } else if reciprocal {
                AreaSine::asech(along)
            } else {
                AreaSine::acosh(along)
            };
            (angle, logarithm)
        } else {
            let angle = match FUNCTION {
                SINE => Arcsine::asin(along),
                COSINE | AREA_COSINE => Arcsine::acos(x),
                COSECANT => Arcsine::acsc(along),
                _ => Arcsine::asec(x),
            };
            (angle, quotient)
        }
    } else {
        // Next to the imaginary axis: the angle a/(f sqrt(1 + b^2)) or pi/2,
        // and the real asinh.
        let (square, square_error) = M::two_product(across, across);
        let (sum, sum_error) = 1.0.two_sum(square);
        let quotient = root_quotient::<M>(along, (sum, sum_error + square_error), factor(across));
        // pi/2 -+ theta with the low word of pi/2: Fast2Sum, theta < 2^-60.
        let step = if x < 0.0 { -quotient } else { quotient };
        let [high, low] = Tables::HALF_PI;
        let value = high - step;
        (
            if sine {
                quotient
            } else {
                value + (((high - value) - step) + low)
            },
            if reciprocal {
                AreaSine::acsch(across)
            } else {
                AreaSine::asinh(across)
            },
        )
    }
}

/// The angle of $z$ and $\ln(2|z|)$ for a component from $2^{240}$, or
/// $\ln(2/|z|)$ at $1/z$ for components below $2^{-180}$, with
/// $\ln|z| = \ln a + \ln(1 + (b/a)^2)/2$ for the larger magnitude $a$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn asymptotic<M: Multiplier, const FUNCTION: u8>(x: f64, along: f64, across: f64) -> (f64, f64) {
    let larger = along.max(across);
    let (high, low) = if FUNCTION == SINE || FUNCTION == COSECANT {
        Bearing::of::<M>(along, across)
    } else {
        Bearing::of::<M>(across, x)
    };
    // q = b/a as a double word from the scaled components (the remainder is
    // exact), q^2 with its low word, and ln(1 + q^2)/2 with the low word's
    // first-order term.
    let exponent = larger.exponent();
    let (big, little) = (larger.scale(-exponent), along.min(across).scale(-exponent));
    let ratio = little / big;
    let ratio_low = M::exact_mul_add(-ratio, big, little) / big;
    let (square, square_error) = M::two_product(ratio, ratio);
    let square_low = M::mul_add(ratio + ratio, ratio_low, square_error);
    let correction = Logarithm::ln_1p(square).midpoint(square_low / (1.0 + square));
    let (value, tail, step) = if FUNCTION >= COSECANT {
        let (value, tail) =
            Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(larger).wrapping_sub(1 << 52))
                .evaluate::<M, NATURAL_LOGARITHM>(-0.0);
        (-value, -tail, -correction)
    } else {
        let (value, tail) = Reduction::new::<M, NATURAL_LOGARITHM>(larger.to_bits() + (1 << 52))
            .evaluate::<M, NATURAL_LOGARITHM>(-0.0);
        (value, tail, correction)
    };
    // Fast2Sum: |value| > 125 > |step|.
    let (sum, sum_error) = value.fast_two_sum(step);
    let logarithm = sum + (sum_error + tail);
    (high + low, logarithm)
}

/// $p/(f\sqrt{D})$ rounded once, for $p < 2^{-240}$ and the double word
/// $D = d + d_{l}$ with $|d_{l}| \le |d|$: the renormalized sum, the square
/// root as a double word from the exact residual, the exact product by $f$,
/// and the quotient of $2^{900}p$ scaled back.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn root_quotient<M: Multiplier>(numerator: f64, (high, low): (f64, f64), factor: f64) -> f64 {
    let (value, value_low) = high.fast_two_sum(low);
    let root = Root::sqrt(value);
    let root_low = (M::exact_mul_add(-root, root, value) + value_low) / (root + root);
    Scaled::quotient::<M>(
        numerator.scale(LIFT),
        M::scale_double(factor, (root, root_low)),
        -LIFT,
    )
}

/// The components from the angle and the logarithm, with the signs of the
/// function.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn arrange<const FUNCTION: u8>(z: Complex<f64>, angle: f64, logarithm: f64) -> Complex<f64> {
    // The imaginary part has the sign of y, or of -y for acos, acsc, and asech.
    let sign = if FUNCTION == COSINE || FUNCTION == COSECANT || FUNCTION == AREA_SECANT {
        -z.im
    } else {
        z.im
    };
    match FUNCTION {
        SINE | COSECANT => Complex {
            re: angle.copysign(z.re),
            im: logarithm.copysign(sign),
        },
        COSINE | SECANT => Complex {
            re: angle,
            im: logarithm.copysign(sign),
        },
        _ => Complex {
            re: logarithm,
            im: angle.copysign(sign),
        },
    }
}
