//! Complex inverse hyperbolic tangent and cotangent, and the inverse circular
//! tangent and cotangent through C11 Annex G's identity
//! $\arctan z = -i\operatorname{atanh}(iz)$ and
//! $\operatorname{arccot} z = i\operatorname{acoth}(iz)$.
//!
//! For $z = x + iy$, with $a = |x|$ and $b = |y|$,
//!
//! $$
//! \operatorname{Re}\operatorname{atanh} z = \frac{1}{4}\ln\Bigl(1 + \frac{4a}{(1 - a)^2 + b^2}\Bigr), \qquad
//! \operatorname{Im}\operatorname{atanh} z = \frac{1}{2}\operatorname{atan2}(2b, 1 - a^2 - b^2),
//! $$
//!
//! with the signs of $x$ and $y$; $\operatorname{acoth} z$ has the same real
//! part and the angle of $(a^2 + b^2 - 1, 2b)$ with the sign of $-y$. Binary64
//! forms the quotient and $1 - a^2 - b^2$ as double words from exact squares,
//! takes the logarithm from the reduction of `log.rs` or its series, and the
//! angle from `Bearing`. Binary32 forms both in binary64 from the exact
//! squares of its components, each rounded once or twice, and takes the
//! binary64 values of the binary32 `ln_1p` and angle. The proofs are in
//! `complex_area_tangent.md`, and `complex_area_tangent.py` certifies the error
//! sums.

use core::{hint::select_unpredictable, ops::Neg};

use crate::types::Complex;

use super::{
    Arctangent, AreaTangent, Bearing, Binary, Kernel, Multiplier, NATURAL_LOGARITHM, Reduction,
    Scaled, Tables,
};

/// $2^{-248}$ and $2^{248}$: the complex fast path takes components between
/// them.
const SMALL: f64 = f64::from_bits(0x3070_0000_0000_0000);
const LARGE: f64 = f64::from_bits(0x4f70_0000_0000_0000);

/// $2^{-30}$: below it $1 - a^2 - b^2$ is formed exactly.
const CANCELLATION: f64 = f64::from_bits(0x3e10_0000_0000_0000);

/// The word of 1, the pole of the real functions.
const ONE: u64 = 0x3ff0_0000_0000_0000;

/// $2^{900}$: the scaling of a numerator below $2^{-248}$ in a quotient.
const LIFT: i64 = 900;

/// The function a complex kernel evaluates.
const TANGENT: u8 = 0;
const COTANGENT: u8 = 1;

/// The complex inverse hyperbolic tangent and cotangent of one native format.
/// Both are odd, with $f(\bar z) = \overline{f(z)}$.
pub trait ComplexAreaTangent: Sized {
    /// $\operatorname{atanh} z = \ln((1 + z)/(1 - z))/2$, with the cuts
    /// $|x| \ge 1$ of the real axis and the C11 Annex G (G.6.2.3) special
    /// values; on the real axis, the real $\operatorname{atanh}$ inside
    /// $(-1, 1)$ and the real $\operatorname{acoth}$ outside.
    fn atanh(self) -> Self;

    /// $\operatorname{acoth} z = \operatorname{atanh}(1/z)$, with the cut
    /// $[-1, 1]$ of the real axis: $\pm 0 \mp i0$ at infinite components (also
    /// with a NaN), $\pm 0 \mp i\pi/2$ at $\pm 0 \pm i0$, and NaN at other NaN
    /// components.
    fn acoth(self) -> Self;
}

/// The complex inverse circular tangent and cotangent, through
/// $\arctan z = -i\operatorname{atanh}(iz)$ (C11 Annex G, G.6) and
/// $\operatorname{arccot} z = i\operatorname{acoth}(iz)$.
pub trait ComplexArctangent: Sized {
    /// $\arctan z$, with the cuts $|y| \ge 1$ of the imaginary axis.
    fn atan(self) -> Self;

    /// $\operatorname{arccot} z = \arctan(1/z)$, with the cut $[-i, i]$.
    fn acot(self) -> Self;
}

impl ComplexAreaTangent for Complex<f32> {
    #[inline]
    fn atanh(self) -> Self {
        Binary32ComplexAreaTangent::<TANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn acoth(self) -> Self {
        Binary32ComplexAreaTangent::<COTANGENT>::evaluate(self, (), ())
    }
}

impl ComplexAreaTangent for Complex<f64> {
    #[inline]
    fn atanh(self) -> Self {
        Binary64ComplexAreaTangent::<TANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn acoth(self) -> Self {
        Binary64ComplexAreaTangent::<COTANGENT>::evaluate(self, (), ())
    }
}

/// The hyperbolic functions at $iz = -y + ix$, rotated back; the negations are
/// exact.
impl<T: Copy + Neg<Output = T>> ComplexArctangent for Complex<T>
where
    Self: ComplexAreaTangent,
{
    #[inline]
    fn atan(self) -> Self {
        let rotated = ComplexAreaTangent::atanh(Self {
            re: -self.im,
            im: self.re,
        });
        Self {
            re: rotated.im,
            im: -rotated.re,
        }
    }

    #[inline]
    fn acot(self) -> Self {
        let rotated = ComplexAreaTangent::acoth(Self {
            re: -self.im,
            im: self.re,
        });
        Self {
            re: -rotated.im,
            im: rotated.re,
        }
    }
}

/// A binary64 complex inverse hyperbolic tangent or cotangent, instantiated
/// per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexAreaTangent<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64ComplexAreaTangent<FUNCTION> {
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
        let span = LARGE.to_bits() - SMALL.to_bits();
        if along.to_bits().wrapping_sub(SMALL.to_bits()) < span
            && across.to_bits().wrapping_sub(SMALL.to_bits()) < span
        {
            // 1 - a^2 - b^2 from the exact squares: 1 - n exactly, less the
            // low terms.
            let (square, square_error) = M::two_product(along, along);
            let (other, other_error) = M::two_product(across, across);
            let swap = square > other;
            let larger = select_unpredictable(swap, square, other);
            let smaller = select_unpredictable(swap, other, square);
            let sum = larger + smaller;
            let sum_error = (larger - sum) + smaller;
            // Fast2Sum, the larger magnitude first: both orders, one selected.
            let difference = 1.0 - sum;
            let difference_error = select_unpredictable(
                sum < 1.0,
                (1.0 - difference) - sum,
                (-sum - difference) + 1.0,
            );
            if difference.abs() >= CANCELLATION
                || (sum_error == 0.0 && square_error == 0.0 && other_error == 0.0)
            {
                // Fast2Sum: the difference dominates the low terms, or they
                // vanish.
                let low = difference_error - (sum_error + (square_error + other_error));
                let high = difference + low;
                let (re, im) = parts::<M, FUNCTION>(
                    along,
                    across,
                    (other, other_error),
                    high,
                    (difference - high) + low,
                );
                return Complex {
                    re: re.copysign(z.re),
                    im: im.copysign(if FUNCTION == TANGENT { z.im } else { -z.im }),
                };
            }
        }
        ExtremeComplexAreaTangent::<FUNCTION>::evaluate_cold(z, (), ())
    }
}

/// A binary32 complex inverse hyperbolic tangent or cotangent, evaluated in
/// binary64 and instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexAreaTangent<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32ComplexAreaTangent<FUNCTION> {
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
            let (along, across) = (f64::from(z.re.abs()), f64::from(z.im.abs()));
            // The squares are exact, and 1 less the larger is exact when it
            // is in [1/4, 4]: D is rounded once there.
            let (square, other) = (along * along, across * across);
            let swap = square > other;
            let larger = select_unpredictable(swap, square, other);
            let smaller = select_unpredictable(swap, other, square);
            let difference = (1.0 - larger) - smaller;
            let complement = 1.0 - along;
            let ratio = 4.0 * along / M::mul_add(complement, complement, other);
            let logarithm = Reduction::ln_1p32::<M>(ratio);
            let angle = Bearing::inside32::<M>(
                across + across,
                if FUNCTION == TANGENT {
                    difference
                } else {
                    -difference
                },
            );
            Complex {
                re: ((0.25 * logarithm) as f32).copysign(z.re),
                im: ((0.5 * angle) as f32).copysign(if FUNCTION == TANGENT { z.im } else { -z.im }),
            }
        } else {
            let value = ExtremeComplexAreaTangent::<FUNCTION>::evaluate_cold(
                Complex {
                    re: f64::from(z.re),
                    im: f64::from(z.im),
                },
                (),
                (),
            );
            Complex {
                re: value.re as f32,
                im: value.im as f32,
            }
        }
    }
}

/// The complex functions for every operand the fast path leaves: special
/// values and the axes here, other operands in `off_axes`.
#[derive(Clone, Copy, Debug)]
struct ExtremeComplexAreaTangent<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for ExtremeComplexAreaTangent<FUNCTION> {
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
        let (along, across) = (z.re.abs(), z.im.abs());
        let [half_pi, _] = Tables::HALF_PI;
        let tangent = FUNCTION == TANGENT;
        let (re, im) = if along.is_infinite() || across.is_infinite() {
            // The limits 0 + i pi/2 (NaN for a NaN b) and 0.
            (
                0.0,
                if !tangent {
                    0.0
                } else if across.is_nan() {
                    across
                } else {
                    half_pi
                },
            )
        } else if along.is_nan() || across.is_nan() {
            (
                if tangent && along == 0.0 {
                    0.0
                } else {
                    f64::NAN
                },
                f64::NAN,
            )
        } else if across == 0.0 {
            // On the real axis: the real functions, bit for bit, and the angle 0
            // or pi/2.
            if along.to_bits() == ONE {
                (f64::INFINITY, 0.0)
            } else if along < 1.0 {
                (
                    AreaTangent::atanh(along),
                    if tangent { 0.0 } else { half_pi },
                )
            } else {
                (
                    AreaTangent::acoth(along),
                    if tangent { half_pi } else { 0.0 },
                )
            }
        } else if along == 0.0 {
            // On the imaginary axis: i atan b and -i acot b.
            (
                0.0,
                if tangent {
                    Arctangent::atan(across)
                } else {
                    Arctangent::acot(across)
                },
            )
        } else {
            off_axes::<M, FUNCTION>(along, across)
        };
        Complex {
            re: re.copysign(z.re),
            im: im.copysign(if tangent { z.im } else { -z.im }),
        }
    }
}

/// The magnitudes of the real and imaginary parts for $a, b$ in
/// $[2^{-248}, 2^{248})$ and the double word $d + d_{l}$ of
/// $D = 1 - a^2 - b^2$: $\ln(1 + t)/4$ with $t = 4a/A$,
/// $A = (1 - a)^2 + b^2$, and half the angle of $(D, 2b)$, or of $(-D, 2b)$
/// for the cotangent.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn parts<M: Multiplier, const FUNCTION: u8>(
    along: f64,
    across: f64,
    (other, other_error): (f64, f64),
    difference: f64,
    difference_low: f64,
) -> (f64, f64) {
    // A as a double word from the exact squares of 1 - a = m + m_l (Fast2Sum,
    // the larger magnitude first) and b, all nonnegative.
    let complement = 1.0 - along;
    let complement_low = select_unpredictable(
        along < 1.0,
        (1.0 - complement) - along,
        (-along - complement) + 1.0,
    );
    let (square, square_error) = M::two_product(complement, complement);
    let swap = square > other;
    let larger = select_unpredictable(swap, square, other);
    let smaller = select_unpredictable(swap, other, square);
    let denominator = larger + smaller;
    let denominator_low = ((larger - denominator) + smaller)
        + M::mul_add(
            complement + complement,
            complement_low,
            square_error + other_error,
        );
    // t = 4a/A as a double word; the remainder is exact.
    let (ratio, ratio_low) = M::double_divide(
        (4.0 * along, 0.0),
        (denominator, denominator_low),
        1.0 / denominator,
    );
    let logarithm = Reduction::ln_1p_pair::<M>(ratio, ratio_low);
    let (high, low) = if FUNCTION == TANGENT {
        Bearing::inside::<M, true, false>(across + across, 0.0, difference, difference_low)
    } else {
        Bearing::inside::<M, true, false>(across + across, 0.0, -difference, -difference_low)
    };
    let angle = high + low;
    (0.25 * logarithm, 0.5 * angle)
}

/// The magnitudes of the parts for finite nonzero components outside the
/// fast path: components outside $[2^{-248}, 2^{248})$, where the functions are
/// $1/z$, $z$, or the real functions of the larger component to a relative
/// $2^{-390}$, and $1 - a^2 - b^2$ formed exactly.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn off_axes<M: Multiplier, const FUNCTION: u8>(along: f64, across: f64) -> (f64, f64) {
    let [half_pi, _] = Tables::HALF_PI;
    let tangent = FUNCTION == TANGENT;
    if along.max(across) >= LARGE {
        // atanh z = 1/z + i pi/2 and acoth z = 1/z: the quotients by |z|^2,
        // scaled so that the larger component is in [1, 2).
        let exponent = along.max(across).exponent();
        let (real, imaginary) = (along.scale(-exponent), across.scale(-exponent));
        let norm = M::sum_of_squares(real, imaginary);
        (
            Scaled::quotient::<M>(real, norm, -exponent),
            if tangent {
                half_pi
            } else {
                Scaled::quotient::<M>(imaginary, norm, -exponent)
            },
        )
    } else if along.max(across) < SMALL {
        // atanh z = z and acoth z = z + i pi/2.
        (along, if tangent { across } else { half_pi })
    } else if across < SMALL {
        // Next to the real axis: the real functions, ln(2/b)/2 from the word
        // of b/2 at the pole, and b/|1 - a^2|, pi/2, or pi/4.
        if along.to_bits() == ONE {
            let (high, tail) =
                Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(across) - (1 << 52))
                    .evaluate::<M, NATURAL_LOGARITHM>(-0.0);
            (-0.5 * (high + tail), 0.5 * half_pi)
        } else {
            let re = if along < 1.0 {
                AreaTangent::atanh(along)
            } else {
                AreaTangent::acoth(along)
            };
            if (along < 1.0) == tangent {
                // |1 - a^2| as a double word from the exact square,
                // renormalized by Fast2Sum (the low terms are below 2^-27 of
                // the difference).
                let (square, square_error) = M::two_product(along, along);
                let (difference, difference_error) = 1.0.two_sum(-square);
                let low = difference_error - square_error;
                let (high, rest) = difference.fast_two_sum(low);
                let norm = if along < 1.0 {
                    (high, rest)
                } else {
                    (-high, -rest)
                };
                (re, Scaled::quotient::<M>(across.scale(LIFT), norm, -LIFT))
            } else {
                (re, half_pi)
            }
        }
    } else if along < SMALL {
        // Next to the imaginary axis: a/(1 + b^2), and atan b or acot b.
        let (square, square_error) = M::two_product(across, across);
        let (sum, sum_error) = 1.0.two_sum(square);
        (
            Scaled::quotient::<M>(along.scale(LIFT), (sum, sum_error + square_error), -LIFT),
            if tangent {
                Arctangent::atan(across)
            } else {
                Arctangent::acot(across)
            },
        )
    } else {
        // D = 1 - a^2 - b^2 exactly, rounded to a double word.
        let exact = Scaled::sum([
            Scaled::float(1.0),
            Scaled::product(-along, along),
            Scaled::product(-across, across),
        ]);
        let (high, low) = exact.pair();
        parts::<M, FUNCTION>(along, across, M::two_product(across, across), high, low)
    }
}
