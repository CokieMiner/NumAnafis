//! Binary32 complex logarithms $\log_{b} z$ for $b = e, 2, 10$, $\ln(1 + z)$,
//! and $\log_{b} z$ for a complex base, evaluated in binary64.
//!
//! Every product of two binary32 values is exact in binary64. For $z = x + iy$
//! with $a \ge c$ the magnitudes of its components, $D = a^2 + c^2 - 1$ is
//! rounded once from the exact $a^2 - 1$ when it is below $2^{-9}$, and the
//! real part is the binary32 `ln_1p` polynomial at it; otherwise the real part
//! is the binary32 logarithm of $\operatorname{RN}(a^2 + c^2)$. The imaginary
//! part is the binary32 angle of `Bearing`, times $1/\ln b$. $\ln(1 + z)$ is
//! $\ln((1 + x) + iy)$ for $-2 \le x \le -1/2$, where $1 + x$ is an exact
//! binary32 value; otherwise its real part is the binary32 `ln_1p` of
//! $D = x^2 + 2x + y^2$, rounded twice, and its angle that of
//! $\operatorname{RN}(1 + x)$. $\log_{b} z$ divides the binary64 parts of both
//! natural logarithms (on the axes the binary32 logarithm of the nonzero
//! magnitude and the angle $0$, $\pi/2$, or $\pi$) in binary64, each product
//! rounded. Operands on the axes (for $\log_{b} z$, zero operands and $b = 1$),
//! infinite and NaN components, and a $D$ below $2^{-6}$ of $x^2 + 2x$ take the
//! binary64 kernel, narrowed. The proofs are in `complex_binary32.md`, and
//! `complex_binary32.py` certifies the error sums.

use crate::types::Complex;

use super::{
    BINARY_LOGARITHM, Bearing, ComplexBaseLogarithm, ComplexLogarithm, DECIMAL_LOGARITHM, Kernel,
    Multiplier, NATURAL_LOGARITHM, Reduction, Tables,
};

/// $2^{-9}$: below it $\ln(1 + D)$ is the binary32 `ln_1p` polynomial.
const NEAR: f64 = f64::from_bits(0x3f60_0000_0000_0000);

/// $2^6$: $x^2 + 2x$ above this multiple of $D$ takes $\ln(1 + z)$ to the
/// binary64 kernel.
const CANCELLATION: f64 = 64.0;

impl ComplexLogarithm for Complex<f32> {
    #[inline]
    fn ln(self) -> Self {
        Binary32ComplexLogarithm::<NATURAL_LOGARITHM>::evaluate(self, (), ())
    }

    #[inline]
    fn log2(self) -> Self {
        Binary32ComplexLogarithm::<BINARY_LOGARITHM>::evaluate(self, (), ())
    }

    #[inline]
    fn log10(self) -> Self {
        Binary32ComplexLogarithm::<DECIMAL_LOGARITHM>::evaluate(self, (), ())
    }

    #[inline]
    fn ln_1p(self) -> Self {
        Binary32ComplexLn1p::evaluate(self, (), ())
    }
}

impl ComplexBaseLogarithm for Complex<f32> {
    #[inline]
    fn log(self, base: Self) -> Self {
        Binary32ComplexBaseLogarithm::evaluate(self, base, ())
    }
}

/// Binary32 $\ln(1 + z)$, evaluated in binary64 and instantiated per
/// `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexLn1p;

impl Kernel for Binary32ComplexLn1p {
    type First = Complex<f32>;
    type Second = ();
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 part to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f32>, (): (), (): ()) -> Complex<f32> {
        let Complex { re: x, im: y } = z;
        if (-2.0..=-0.5).contains(&x) {
            // 1 + x is exact (Sterbenz).
            return Binary32ComplexLogarithm::<NATURAL_LOGARITHM>::run::<M>(
                Complex { re: 1.0 + x, im: y },
                (),
                (),
            );
        }
        // Finite x and finite nonzero y.
        if x.abs() < f32::INFINITY && y.abs().to_bits().wrapping_sub(1) < 0x7f7f_ffff {
            let (wide, across) = (f64::from(x), f64::from(y.abs()));
            // x^2 + 2x rounded once (x^2 is exact), then D.
            let partial = M::mul_add(wide, wide, wide + wide);
            let difference = M::mul_add(across, across, partial);
            if partial.abs() <= CANCELLATION * difference.abs() {
                return Complex {
                    re: (0.5 * Reduction::ln_1p32::<M>(difference)) as f32,
                    im: (Bearing::inside32::<M>(across, 1.0 + wide) as f32).copysign(y),
                };
            }
        }
        extreme_shifted(z)
    }
}

/// A binary32 complex logarithm of base $e$, 2, or 10, evaluated in binary64
/// and instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexLogarithm<const BASE: usize>;

impl<const BASE: usize> Kernel for Binary32ComplexLogarithm<BASE> {
    type First = Complex<f32>;
    type Second = ();
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 part to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f32>, (): (), (): ()) -> Complex<f32> {
        // Finite nonzero components.
        if z.re.abs().to_bits().wrapping_sub(1) < 0x7f7f_ffff
            && z.im.abs().to_bits().wrapping_sub(1) < 0x7f7f_ffff
        {
            let (modulus, angle) = parts::<M, BASE>(f64::from(z.re), f64::from(z.im));
            Complex {
                re: modulus as f32,
                im: (angle as f32).copysign(z.im),
            }
        } else {
            extreme::<BASE>(z)
        }
    }
}

/// Binary32 $\log_{b} z$ for a complex base, evaluated in binary64 and
/// instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexBaseLogarithm;

impl Kernel for Binary32ComplexBaseLogarithm {
    type First = Complex<f32>;
    type Second = Complex<f32>;
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 quotient to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f32>, base: Complex<f32>, (): ()) -> Complex<f32> {
        if let (Some((lambda, theta)), Some((mu, phi))) = (natural::<M>(z), natural::<M>(base)) {
            // Each product rounded: at z = b the real numerator is the norm
            // and the two products of the imaginary one are equal.
            let (mu_sq, phi_sq) = (mu * mu, phi * phi);
            let norm = mu_sq + phi_sq;
            // Zero only at b = 1.
            if norm != 0.0 {
                let (p1, p2) = (lambda * mu, theta * phi);
                let (q1, q2) = (theta * mu, lambda * phi);
                return Complex {
                    re: ((p1 + p2) / norm) as f32,
                    im: ((q1 - q2) / norm) as f32,
                };
            }
        }
        extreme_base(z, base)
    }
}

/// The binary64 logarithm of the widened operand on the axes and at infinite
/// and NaN components, narrowed.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Narrowing rounds each binary64 component to nearest binary32"
)]
#[cold]
#[inline(never)]
fn extreme<const BASE: usize>(z: Complex<f32>) -> Complex<f32> {
    let wide = Complex {
        re: f64::from(z.re),
        im: f64::from(z.im),
    };
    let value = match BASE {
        NATURAL_LOGARITHM => ComplexLogarithm::ln(wide),
        BINARY_LOGARITHM => ComplexLogarithm::log2(wide),
        _ => ComplexLogarithm::log10(wide),
    };
    Complex {
        re: value.re as f32,
        im: value.im as f32,
    }
}

/// The binary64 $\ln(1 + z)$ of the widened operand on the real axis, at
/// infinite and NaN components, and where $D$ cancels, narrowed.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Narrowing rounds each binary64 component to nearest binary32"
)]
#[cold]
#[inline(never)]
fn extreme_shifted(z: Complex<f32>) -> Complex<f32> {
    let value = ComplexLogarithm::ln_1p(Complex {
        re: f64::from(z.re),
        im: f64::from(z.im),
    });
    Complex {
        re: value.re as f32,
        im: value.im as f32,
    }
}

/// The binary64 $\log_{b} z$ of the widened operands where $z$ or $b$ is
/// zero or has an infinite or NaN component, or $b = 1$, narrowed.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Narrowing rounds each binary64 component to nearest binary32"
)]
#[cold]
#[inline(never)]
fn extreme_base(z: Complex<f32>, base: Complex<f32>) -> Complex<f32> {
    let value = ComplexBaseLogarithm::log(
        Complex {
            re: f64::from(z.re),
            im: f64::from(z.im),
        },
        Complex {
            re: f64::from(base.re),
            im: f64::from(base.im),
        },
    );
    Complex {
        re: value.re as f32,
        im: value.im as f32,
    }
}

/// $\ln z$ as the binary64 values of $\lambda$ and $\theta$ for finite
/// components, not both zero: the parts of the binary32 `ln` off the axes,
/// and on them the binary32 logarithm of the nonzero magnitude and the angle
/// $0$, $\pi/2$, or $\pi$ with the sign of $y$; `None` otherwise.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn natural<M: Multiplier>(z: Complex<f32>) -> Option<(f64, f64)> {
    let (along, across) = (z.re.abs().to_bits(), z.im.abs().to_bits());
    let (re, im) = (f64::from(z.re), f64::from(z.im));
    let (modulus, angle) =
        if along.wrapping_sub(1) < 0x7f7f_ffff && across.wrapping_sub(1) < 0x7f7f_ffff {
            parts::<M, NATURAL_LOGARITHM>(re, im)
        } else if along.max(across).wrapping_sub(1) < 0x7f7f_ffff && along.min(across) == 0 {
            let [angle, _] = if along == 0 {
                Tables::HALF_PI
            } else if re < 0.0 {
                Tables::PI
            } else {
                [0.0, 0.0]
            };
            (
                Reduction::new32::<M, NATURAL_LOGARITHM>(re.abs().max(im.abs()).to_bits())
                    .evaluate32::<M, NATURAL_LOGARITHM>(),
                angle,
            )
        } else {
            return None;
        };
    Some((modulus, angle.copysign(im)))
}

/// $\log_{b}|z|$ and $|\arg z|/\ln b$ for finite nonzero components, as the
/// binary64 values the binary32 kernels round.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn parts<M: Multiplier, const BASE: usize>(re: f64, im: f64) -> (f64, f64) {
    let [inverse, _] = Tables::LOG_RECIPROCALS
        .get(BASE)
        .copied()
        .unwrap_or_default();
    // The squares are exact, and a^2 - 1 is exact for a in [1/2, 2), which
    // |D| < 2^-9 requires.
    let (square, other) = (re * re, im * im);
    let (larger, smaller) = if square > other {
        (square, other)
    } else {
        (other, square)
    };
    let difference = (larger - 1.0) + smaller;
    let logarithm = if difference.abs() < NEAR {
        let natural = Reduction::ln_1p32::<M>(difference);
        if BASE == NATURAL_LOGARITHM {
            natural
        } else {
            natural * inverse
        }
    } else {
        Reduction::new::<M, BASE>((larger + smaller).to_bits()).evaluate32::<M, BASE>()
    };
    let angle = Bearing::inside32::<M>(im.abs(), re);
    (
        0.5 * logarithm,
        if BASE == NATURAL_LOGARITHM {
            angle
        } else {
            angle * inverse
        },
    )
}
