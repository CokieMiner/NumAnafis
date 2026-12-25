//! Complex hyperbolic tangent, cotangent, secant, and cosecant, and the
//! complex circular functions through C11 Annex G's identities
//! $\sin z = -i\sinh(iz)$, $\cos z = \cosh(iz)$, $\tan z = -i\tanh(iz)$, and
//! $\cot z = i\coth(iz)$, $\sec z = \operatorname{sech}(iz)$,
//! $\csc z = i\operatorname{csch}(iz)$.
//!
//! For $z = a + ib$ with $S = 2^{-m}\sinh a$, $C = 2^{-m}\cosh a$,
//! $s = 2^{-m}\sin b$, and $c = 2^{-m}\cos b$:
//!
//! $$
//! \tanh z = \frac{SC + isc}{S^2 + c^2}, \quad \coth z = \frac{SC - isc}{S^2 + s^2}, \quad
//! \operatorname{sech} z = \frac{Cc - iSs}{S^2 + c^2}, \quad \operatorname{csch} z = \frac{Sc - iCs}{S^2 + s^2}.
//! $$
//!
//! The denominators are sums of squares, so nothing cancels. Binary64 forms
//! each numerator and denominator as an unevaluated sum from the factors of
//! `sinh.rs` and `sine.rs` and divides them by `Multiplier::quotient`;
//! binary32 evaluates the quotients in binary64 and rounds once. The proofs
//! are in `tangent.md`.

use core::ops::Neg;

use crate::types::Complex;

use super::{
    Angle, Binary, Circular, ComplexHyperbolic, ComplexQuotient, Hyperbolic, HyperbolicPair,
    Kernel, Multiplier, NATURAL_BASE,
};

/// The function a complex tangent kernel evaluates.
const TANGENT: u8 = 0;
const COTANGENT: u8 = 1;
const SECANT: u8 = 2;
const COSECANT: u8 = 3;

/// The complex hyperbolic tangent, cotangent, secant, and cosecant of one
/// native format.
pub trait ComplexTangent: Sized {
    /// $\tanh z$, odd, with $\tanh\bar z = \overline{\tanh z}$ and the C11
    /// Annex G (G.6.2.6) special values.
    fn tanh(self) -> Self;

    /// $\coth z = 1/\tanh z$; at infinite or NaN components, the reciprocal of
    /// $\tanh z$.
    fn coth(self) -> Self;

    /// $\operatorname{sech} z = 1/\cosh z$; at infinite or NaN components, the
    /// reciprocal of $\cosh z$, except $+0 \mp i0$ with the sign of $ab$ at
    /// infinite $a$ with infinite or NaN $b$.
    fn sech(self) -> Self;

    /// $\operatorname{csch} z = 1/\sinh z$; at infinite or NaN components, the
    /// reciprocal of $\sinh z$, except $\pm 0 \mp i0$ with the signs of $a$
    /// and $b$ at infinite $a$ with infinite or NaN $b$.
    fn csch(self) -> Self;
}

/// The binary64 values of the factors, divided in binary64 and rounded once
/// to binary32; other operands narrow the binary64 result.
impl ComplexTangent for Complex<f32> {
    #[inline]
    fn tanh(self) -> Self {
        Binary32ComplexTangent::<TANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn coth(self) -> Self {
        Binary32ComplexTangent::<COTANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn sech(self) -> Self {
        Binary32ComplexTangent::<SECANT>::evaluate(self, (), ())
    }

    #[inline]
    fn csch(self) -> Self {
        Binary32ComplexTangent::<COSECANT>::evaluate(self, (), ())
    }
}

impl ComplexTangent for Complex<f64> {
    #[inline]
    fn tanh(self) -> Self {
        Binary64ComplexTangent::<TANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn coth(self) -> Self {
        Binary64ComplexTangent::<COTANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn sech(self) -> Self {
        Binary64ComplexTangent::<SECANT>::evaluate(self, (), ())
    }

    #[inline]
    fn csch(self) -> Self {
        Binary64ComplexTangent::<COSECANT>::evaluate(self, (), ())
    }
}

/// The complex circular functions, defined by C11 Annex G (G.6) through the
/// hyperbolic ones at $iz = -b + ia$ for $z = a + ib$.
pub trait ComplexCircular: Sized {
    /// $\sin z = -i\sinh(iz)$.
    fn sin(self) -> Self;

    /// $\cos z = \cosh(iz)$.
    fn cos(self) -> Self;

    /// $\sin z$ and $\cos z$ from one reduction.
    fn sin_cos(self) -> (Self, Self);

    /// $\tan z = -i\tanh(iz)$.
    fn tan(self) -> Self;

    /// $\cot z = i\coth(iz)$.
    fn cot(self) -> Self;

    /// $\sec z = \operatorname{sech}(iz)$.
    fn sec(self) -> Self;

    /// $\csc z = i\operatorname{csch}(iz)$.
    fn csc(self) -> Self;

    /// $\sin(\pi z) = -i\sinh(\pi iz)$, with exact zeros of $\sin(\pi a)$ at
    /// integers $a$.
    fn sin_pi(self) -> Self;

    /// $\cos(\pi z) = \cosh(\pi iz)$, with exact zeros of $\cos(\pi a)$ at
    /// half-integers $a$.
    fn cos_pi(self) -> Self;
}

impl<T: Copy + Neg<Output = T>> ComplexCircular for Complex<T>
where
    Self: ComplexHyperbolic + ComplexTangent,
{
    #[inline]
    fn sin(self) -> Self {
        let rotated = ComplexHyperbolic::sinh(Self {
            re: -self.im,
            im: self.re,
        });
        Self {
            re: rotated.im,
            im: -rotated.re,
        }
    }

    #[inline]
    fn cos(self) -> Self {
        ComplexHyperbolic::cosh(Self {
            re: -self.im,
            im: self.re,
        })
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        let (sine, cosine) = ComplexHyperbolic::sinh_cosh(Self {
            re: -self.im,
            im: self.re,
        });
        (
            Self {
                re: sine.im,
                im: -sine.re,
            },
            cosine,
        )
    }

    #[inline]
    fn sin_pi(self) -> Self {
        let rotated = ComplexHyperbolic::sinh_pi(Self {
            re: -self.im,
            im: self.re,
        });
        Self {
            re: rotated.im,
            im: -rotated.re,
        }
    }

    #[inline]
    fn cos_pi(self) -> Self {
        ComplexHyperbolic::cosh_pi(Self {
            re: -self.im,
            im: self.re,
        })
    }

    #[inline]
    fn tan(self) -> Self {
        let rotated = ComplexTangent::tanh(Self {
            re: -self.im,
            im: self.re,
        });
        Self {
            re: rotated.im,
            im: -rotated.re,
        }
    }

    #[inline]
    fn cot(self) -> Self {
        let rotated = ComplexTangent::coth(Self {
            re: -self.im,
            im: self.re,
        });
        Self {
            re: -rotated.im,
            im: rotated.re,
        }
    }

    #[inline]
    fn sec(self) -> Self {
        ComplexTangent::sech(Self {
            re: -self.im,
            im: self.re,
        })
    }

    #[inline]
    fn csc(self) -> Self {
        let rotated = ComplexTangent::csch(Self {
            re: -self.im,
            im: self.re,
        });
        Self {
            re: -rotated.im,
            im: rotated.re,
        }
    }
}

/// Binary64 $\tanh z$, $\coth z$, $\operatorname{sech} z$, or
/// $\operatorname{csch} z$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexTangent<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64ComplexTangent<FUNCTION> {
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
        let magnitude = z.re.to_bits() & 0x7fff_ffff_ffff_ffff;
        let angle = z.im.to_bits() & 0x7fff_ffff_ffff_ffff;
        // 2^-500 <= |a| < 32 and finite |b| >= 2^-500; for coth and csch,
        // whose denominators hold sin^2 b, also max(|a|, |b|) >= 2^-200.
        if magnitude.wrapping_sub(0x20b0_0000_0000_0000)
            < 0x4040_0000_0000_0000 - 0x20b0_0000_0000_0000
            && angle.wrapping_sub(0x20b0_0000_0000_0000) < 0x5f40_0000_0000_0000
            && (FUNCTION == TANGENT
                || FUNCTION == SECANT
                || magnitude.max(angle) >= 0x3370_0000_0000_0000)
        {
            let [(sine, sine_low), (cosine, cosine_low)] =
                Angle::reduce::<M, NATURAL_BASE>(z.im).sine_cosine::<M>();
            let (exponent, [sinh_a, cosh_a]) =
                HyperbolicPair::binary64::<M, false>(f64::from_bits(magnitude), 0.0);
            // 2^-m, with m <= 46: the scaled pairs are exact.
            let scale = f64::from_bits(((1023 - exponent) << 52).cast_unsigned());
            let sin_b = (sine * scale, sine_low * scale);
            let cos_b = (cosine * scale, cosine_low * scale);
            let [re, im] = quotients::<M, FUNCTION>([sinh_a, cosh_a, sin_b, cos_b], [true, true]);
            signed::<FUNCTION>(z.re, re, im)
        } else {
            ExtremeComplexTangent::<FUNCTION>::evaluate_cold(z, (), ())
        }
    }
}

/// Binary32 $\tanh z$, $\coth z$, $\operatorname{sech} z$, or
/// $\operatorname{csch} z$, evaluated in binary64 and instantiated per
/// `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexTangent<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32ComplexTangent<FUNCTION> {
    type First = Complex<f32>;
    type Second = ();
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
    fn run<M: Multiplier>(z: Complex<f32>, (): (), (): ()) -> Complex<f32> {
        let magnitude = z.im.to_bits() & 0x7fff_ffff;
        // 0 < |a| < 128 and finite nonzero b.
        if (z.re.to_bits() & 0x7fff_ffff).wrapping_sub(1) < 0x42ff_ffff
            && magnitude.wrapping_sub(1) < 0x7f7f_ffff
        {
            let (sin_b, cos_b) = Angle::reduce_binary32::<M, NATURAL_BASE>(f64::from(z.im))
                .sine_cosine_binary32::<M>();
            let [sinh_a, cosh_a] = HyperbolicPair::binary32::<M>(f64::from(z.re.abs()));
            let denominator = if FUNCTION == TANGENT || FUNCTION == SECANT {
                M::mul_add(sinh_a, sinh_a, cos_b * cos_b)
            } else {
                M::mul_add(sinh_a, sinh_a, sin_b * sin_b)
            };
            let (real, imaginary) = match FUNCTION {
                TANGENT => (sinh_a * cosh_a, sin_b * cos_b),
                COTANGENT => (sinh_a * cosh_a, -(sin_b * cos_b)),
                SECANT => (cosh_a * cos_b, -(sinh_a * sin_b)),
                _ => (sinh_a * cos_b, -(cosh_a * sin_b)),
            };
            let re = (real / denominator) as f32;
            let im = (imaginary / denominator) as f32;
            let sign = z.re.to_bits() & 0x8000_0000;
            if FUNCTION == SECANT {
                Complex {
                    re,
                    im: f32::from_bits(im.to_bits() ^ sign),
                }
            } else {
                Complex {
                    re: f32::from_bits(re.to_bits() ^ sign),
                    im,
                }
            }
        } else {
            extreme_binary32::<FUNCTION>(z)
        }
    }
}

/// Zero, infinite, and NaN components, $|a| \ge 32$, $|a| < 2^{-500}$,
/// $|b| < 2^{-500}$, and, for `coth` and `csch`, $\max(|a|, |b|) < 2^{-200}$.
#[derive(Clone, Copy, Debug)]
struct ExtremeComplexTangent<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for ExtremeComplexTangent<FUNCTION> {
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
        let Complex { re, im } = z;
        let sign = re.to_bits() & 0x8000_0000_0000_0000;
        // The real axis: the real functions, with the zero sign of the formulas.
        if im == 0.0 {
            let zero = if FUNCTION == TANGENT { im } else { -im };
            let (real, imag) = match FUNCTION {
                TANGENT => (Hyperbolic::tanh(re), zero),
                COTANGENT => (Hyperbolic::coth(re), zero),
                SECANT => (Hyperbolic::sech(re), f64::from_bits(zero.to_bits() ^ sign)),
                _ => (Hyperbolic::csch(re), zero),
            };
            return Complex { re: real, im: imag };
        }
        if !re.is_finite() || !im.is_finite() {
            return match FUNCTION {
                TANGENT => tangent_limits(re, im),
                COTANGENT => ComplexQuotient::reciprocal(tangent_limits(re, im)),
                // Zeros signed as the numerators, with sin b taking the sign of b.
                _ if re.is_infinite() && !im.is_finite() => {
                    signed::<FUNCTION>(re, 0.0, -0.0_f64.copysign(im))
                }
                SECANT => ComplexQuotient::reciprocal(ComplexHyperbolic::cosh(z)),
                _ => ComplexQuotient::reciprocal(ComplexHyperbolic::sinh(z)),
            };
        }
        // The imaginary axis: the real circular functions.
        if re == 0.0 {
            let zero = f64::from_bits(sign);
            let (real, imag) = match FUNCTION {
                TANGENT => (re, Circular::tan(im)),
                COTANGENT => (re, -Circular::cot(im)),
                SECANT => (Circular::sec(im), -(zero * Circular::sin(im))),
                _ => (zero * Circular::cos(im), -Circular::csc(im)),
            };
            return Complex { re: real, im: imag };
        }
        let magnitude = re.abs();
        if magnitude >= 32.0 {
            large::<M, FUNCTION>(re, im)
        } else if magnitude.max(im.abs()) < f64::from_bits(0x3370_0000_0000_0000) {
            // tanh z = z(1 - z^2/3 + ...), coth z and csch z are 1/z within a
            // relative |z|^2/3, sech z = 1 - z^2/2 + ... = 1 - iab within 2^-399.
            match FUNCTION {
                TANGENT => z,
                SECANT => Complex {
                    re: 1.0,
                    im: -(re * im),
                },
                _ => ComplexQuotient::reciprocal(z),
            }
        } else {
            tiny::<M, FUNCTION>(re, im)
        }
    }
}

/// The binary64 result for the widened operand, narrowed.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Narrowing rounds each binary64 component to nearest binary32"
)]
#[cold]
#[inline(never)]
fn extreme_binary32<const FUNCTION: u8>(z: Complex<f32>) -> Complex<f32> {
    let wide = Binary64ComplexTangent::<FUNCTION>::evaluate(
        Complex {
            re: f64::from(z.re),
            im: f64::from(z.im),
        },
        (),
        (),
    );
    Complex {
        re: wide.re as f32,
        im: wide.im as f32,
    }
}

/// The real and imaginary parts of `FUNCTION` from the factors
/// $[S, C, s, c]$ as unevaluated sums, before the sign of $a$: each numerator
/// is one product and the denominator a sum of two squares. `squares` tells
/// whether the denominator holds $S^2$ and the circular square; a negligible
/// square (a factor held as $2^{500}$ times a tiny value, or a circular factor
/// next to $\sinh a$ for $|a| \ge 32$) is omitted.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn quotients<M: Multiplier, const FUNCTION: u8>(
    [sinh_a, cosh_a, sin_b, cos_b]: [(f64, f64); 4],
    [hyperbolic, circular]: [bool; 2],
) -> [f64; 2] {
    let trigonometric = if FUNCTION == TANGENT || FUNCTION == SECANT {
        cos_b
    } else {
        sin_b
    };
    let (first, first_error) = if hyperbolic {
        M::two_product(sinh_a.0, sinh_a.0)
    } else {
        (0.0, 0.0)
    };
    let (second, second_error) = if circular {
        M::two_product(trigonometric.0, trigonometric.0)
    } else {
        (0.0, 0.0)
    };
    let (sum, sum_error) = first.two_sum(second);
    // (x + x')^2 = x^2 + (2x + x')x': the low words are corrections up to
    // 0.0007 of the value, so their squares count.
    let hyperbolic_low = if hyperbolic { sinh_a.1 } else { 0.0 };
    let circular_low = if circular { trigonometric.1 } else { 0.0 };
    let low = M::mul_add(
        sinh_a.0 + sinh_a.0 + hyperbolic_low,
        hyperbolic_low,
        M::mul_add(
            trigonometric.0 + trigonometric.0 + circular_low,
            circular_low,
            sum_error + (first_error + second_error),
        ),
    );
    let denominator = (sum, low);
    let (real, imaginary) = match FUNCTION {
        TANGENT | COTANGENT => (
            M::double_product(sinh_a, cosh_a),
            M::double_product(sin_b, cos_b),
        ),
        SECANT => (
            M::double_product(cosh_a, cos_b),
            M::double_product(sinh_a, sin_b),
        ),
        _ => (
            M::double_product(sinh_a, cos_b),
            M::double_product(cosh_a, sin_b),
        ),
    };
    let im = M::quotient(imaginary, denominator);
    [
        M::quotient(real, denominator),
        if FUNCTION == TANGENT { im } else { -im },
    ]
}

/// The component with the factor $S$ takes the sign of $a$: the real part,
/// or the imaginary part of $\operatorname{sech}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn signed<const FUNCTION: u8>(a: f64, re: f64, im: f64) -> Complex<f64> {
    let sign = a.to_bits() & 0x8000_0000_0000_0000;
    if FUNCTION == SECANT {
        Complex {
            re,
            im: f64::from_bits(im.to_bits() ^ sign),
        }
    } else {
        Complex {
            re: f64::from_bits(re.to_bits() ^ sign),
            im,
        }
    }
}

/// $|a| \ge 32$: $\cos^2 b$ and $\sin^2 b$ are below $2^{-88}$ of $\sinh^2 a$
/// and are omitted, with $\sin b$ and $\cos b$ at their own scale. $S$ and $C$
/// carry $2^{-m}$, the denominator $2^{-2m}$, and the sine its cold-path
/// exponent. Above 750 every component other than $\pm 1$ rounds to zero, as
/// at 750.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn large<M: Multiplier, const FUNCTION: u8>(re: f64, im: f64) -> Complex<f64> {
    let (exponent, [sinh_a, cosh_a]) =
        HyperbolicPair::binary64::<M, false>(re.abs().min(750.0), 0.0);
    let ([sin_b, cos_b], shift) = Angle::cold::<M, NATURAL_BASE>(im);
    let [real, imaginary] = quotients::<M, FUNCTION>([sinh_a, cosh_a, sin_b, cos_b], [true, false]);
    let (real_shift, imaginary_shift) = if FUNCTION == TANGENT || FUNCTION == COTANGENT {
        (0, shift - 2 * exponent)
    } else {
        (-exponent, shift - exponent)
    };
    signed::<FUNCTION>(re, real.scale(real_shift), imaginary.scale(imaginary_shift))
}

/// One component below $2^{-500}$ and the other at least $2^{-200}$, with
/// $|a| < 32$: the tiny factor is held as $2^{500}$ times its value, its square
/// is omitted from the denominator, and its numerator is scaled back.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn tiny<M: Multiplier, const FUNCTION: u8>(re: f64, im: f64) -> Complex<f64> {
    let magnitude = re.abs();
    let small = if magnitude < f64::from_bits(0x20b0_0000_0000_0000) {
        -500
    } else {
        0
    };
    let (exponent, [sinh_a, cosh_a]) = if small < 0 {
        (
            0,
            [
                (magnitude * f64::from_bits(0x5f30_0000_0000_0000), 0.0),
                (1.0, 0.0),
            ],
        )
    } else {
        HyperbolicPair::binary64::<M, false>(magnitude, 0.0)
    };
    let scale = f64::from_bits(((1023 - exponent) << 52).cast_unsigned());
    let ([(sine, sine_low), (cosine, cosine_low)], shift) = Angle::cold::<M, NATURAL_BASE>(im);
    let sin_b = (sine * scale, sine_low * scale);
    let cos_b = (cosine * scale, cosine_low * scale);
    let circular = shift == 0 || FUNCTION == TANGENT || FUNCTION == SECANT;
    let [real, imaginary] =
        quotients::<M, FUNCTION>([sinh_a, cosh_a, sin_b, cos_b], [small == 0, circular]);
    // The exponents of the tiny factors in each numerator.
    let (real_shift, imaginary_shift) = if FUNCTION == SECANT {
        (0, small + shift)
    } else {
        (small, shift)
    };
    signed::<FUNCTION>(re, real.scale(real_shift), imaginary.scale(imaginary_shift))
}

/// $\tanh z$ for an infinite or NaN component (C11 Annex G, G.6.2.6):
/// $\pm 1 + i0\sin 2b$ at $a = \pm\infty$ with finite $b$ and $\pm 1 \pm i0$ with
/// the sign of $b$ otherwise; $\pm 0 + i\mathrm{NaN}$ at $a = \pm 0$;
/// $\mathrm{NaN} + i\mathrm{NaN}$ elsewhere.
fn tangent_limits(re: f64, im: f64) -> Complex<f64> {
    if re.is_infinite() {
        let zero = if im.is_finite() {
            let (sine, cosine) = Circular::sin_cos(im);
            0.0_f64.copysign(sine * cosine)
        } else {
            0.0_f64.copysign(im)
        };
        Complex {
            re: 1.0_f64.copysign(re),
            im: zero,
        }
    } else if re == 0.0 {
        Complex { re, im: f64::NAN }
    } else {
        Complex {
            re: f64::NAN,
            im: f64::NAN,
        }
    }
}
