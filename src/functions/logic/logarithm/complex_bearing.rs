//! Complex `atan2`: $A(y, x) = -i\operatorname{Log}\bigl((x + iy)/\sqrt{x^2 + y^2}\bigr)$
//! with the principal logarithm and root.
//!
//! For $x = a + ib$ and $y = c + id$, $u = x + iy$ and $v = x - iy$ give
//! $u\bar v = R + iI$ with $R = a^2 + b^2 - c^2 - d^2$ and $I = 2(ac + bd)$,
//! and $|v|^2 - |u|^2 = 4D$ with $D = ad - bc$. The real part is
//! $\operatorname{Arg}(R + iI)/2$, moved by $\pi$ toward zero on the sheet
//! that the signs of $\operatorname{Re} u$, $\operatorname{Re} v$,
//! $\operatorname{Im} u$, $I$, and $J = 2(ab + cd)$ select; the imaginary part
//! is $\operatorname{sign}(D)\ln(1 + 4|D|/W)/4$ with
//! $W = \min(|u|^2, |v|^2) = a^2 + b^2 + c^2 + d^2 - 2|D|$. Binary64 forms
//! $R$, $I$, $D$, and $W$ as double words from exact products and `TwoSum`s,
//! takes the angle from `Bearing` and the logarithm from the reduction of
//! `log.rs` or its series. Where $I$, $D$, $W$, or a needed $J$ cancels below
//! $2^{-20}$ of its terms, or a component is outside $[2^{-190}, 2^{190}]$,
//! `Accumulator` forms them exactly. On the real axis the result is the real
//! `atan2`. Binary32 forms every quantity in binary64 from the exact products
//! of its components, each rounded once or a few times. The proofs are in
//! `complex_bearing.md`, and `complex_bearing.py` certifies the error sums.

use crate::types::Complex;

use super::{
    Accumulator, Arctangent, Bearing, Binary, Kernel, Multiplier, NATURAL_LOGARITHM, Reduction,
    Scaled, Tables,
};

/// $2^{-190}$ and $2^{190}$ as words: the fast path takes components zero or
/// between them.
const LEAST: u64 = 0x3410_0000_0000_0000;
const SPAN: u64 = 0x17c0_0000_0000_0000;

/// $2^{-20}$: a quantity that cancels below this fraction of its terms is
/// formed exactly.
const CANCELLATION: f64 = f64::from_bits(0x3eb0_0000_0000_0000);

/// $2^{-50}$: above this fraction of its terms, the rounded $J/2$ has the
/// sign of $J$.
const SIGN: f64 = f64::from_bits(0x3cd0_0000_0000_0000);

/// The sign bit of a binary64 word.
const SIGN_BIT: u64 = 0x8000_0000_0000_0000;

/// $2^{-450}$: a scaled part of $R + iI$ below it is dropped from the angle.
const NEGLIGIBLE: f64 = f64::from_bits(0x23d0_0000_0000_0000);

/// Beyond $2^{\pm 900}$, $\ln(1 + t)$ is $t$ or $\ln t$ to a relative
/// $2^{-899}$.
const FAR: i64 = 900;

/// The complex `atan2` of one native format.
pub trait ComplexBearing: Sized {
    /// $A(y, x) = -i\operatorname{Log}((x + iy)/\sqrt{x^2 + y^2})$, with
    /// `self` $= y$. On the real axis it is the real `atan2` with an
    /// imaginary zero; at the branch points $x + iy = 0$ and $x - iy = 0$ it
    /// is $\mathrm{NaN} \pm i\infty$; an infinite or NaN component off the
    /// real axis gives $\mathrm{NaN} + i\mathrm{NaN}$. A zero imaginary part
    /// is $+0$, or the IEEE difference of the zeros $ad$ and $bc$ when both
    /// products are zero; a zero real part is $+0$.
    fn atan2(self, x: Self) -> Self;
}

impl ComplexBearing for Complex<f32> {
    #[inline]
    fn atan2(self, x: Self) -> Self {
        Binary32ComplexBearing::evaluate(self, x, ())
    }
}

impl ComplexBearing for Complex<f64> {
    #[inline]
    fn atan2(self, x: Self) -> Self {
        Binary64ComplexBearing::evaluate(self, x, ())
    }
}

/// Binary64 complex `atan2`, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexBearing;

impl Kernel for Binary64ComplexBearing {
    type First = Complex<f64>;
    type Second = Complex<f64>;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(ordinate: Complex<f64>, abscissa: Complex<f64>, (): ()) -> Complex<f64> {
        let [a, b, c, d] = [abscissa.re, abscissa.im, ordinate.re, ordinate.im];
        let inside = [a, b, c, d].map(|value| {
            let bits = value.to_bits() & 0x7fff_ffff_ffff_ffff;
            bits.wrapping_sub(LEAST) <= SPAN || bits == 0
        });
        if !(inside == [true; 4] && (b.to_bits() | d.to_bits()) << 1 != 0) {
            return CompleteComplexBearing::evaluate_cold(ordinate, abscissa, ());
        }
        // I/2 = ac + bd and D = ad - bc: the rounded products' sums, their TwoSum
        // errors, and the products' errors.
        let (first, first_error) = M::two_product(a, c);
        let (second, second_error) = M::two_product(b, d);
        let (inner, inner_error) = first.two_sum(second);
        let (third, third_error) = M::two_product(a, d);
        let (fourth, fourth_error) = M::two_product(b, c);
        let (cross, cross_error) = third.two_sum(-fourth);
        // R and P = a^2 + b^2 + c^2 + d^2 from the two double-word sums of squares.
        let (left, left_low) = M::sum_of_squares(a, b);
        let (right, right_low) = M::sum_of_squares(c, d);
        let (real, real_error) = left.two_sum(-right);
        let (total, total_error) = left.two_sum(right);
        // The signs of Re u, Re v, and Im u, and J/2 = ab + cd rounded twice.
        let (along_u, along_v, across_u) = (a - d, a + d, b + c);
        let (head, tail) = (a * b, c * d);
        let rotation = head + tail;
        #[expect(
            clippy::needless_bitwise_bool,
            reason = "Independent compares without short-circuit branches run on the idle floating-point ports"
        )]
        let opposite = ((along_u < 0.0) & (along_v > 0.0)) | ((along_u > 0.0) & (along_v < 0.0));
        // |D| and P as double words (Fast2Sum: each sum dominates its rest, or
        // the rest vanishes), and W = P - 2|D|.
        let (difference, difference_low) =
            cross.fast_two_sum(cross_error + (third_error - fourth_error));
        let size = difference.abs();
        let size_low = f64::from_bits(difference_low.to_bits() ^ (difference.to_bits() & SIGN_BIT));
        let (norm, norm_low) = total.fast_two_sum(total_error + (left_low + right_low));
        let (least, least_error) = norm.two_sum(-(size + size));
        let inner_exact = inner_error == 0.0 && first_error == 0.0 && second_error == 0.0;
        let cross_exact = cross_error == 0.0 && third_error == 0.0 && fourth_error == 0.0;
        #[expect(
            clippy::needless_bitwise_bool,
            reason = "Independent compares without short-circuit branches run on the idle floating-point ports"
        )]
        let accepted = ((inner.abs() >= CANCELLATION * (first.abs() + second.abs())) | inner_exact)
            & ((cross.abs() >= CANCELLATION * (third.abs() + fourth.abs())) | cross_exact)
            & (least >= CANCELLATION * norm)
            & (!opposite | (inner == 0.0) | (rotation.abs() >= SIGN * (head.abs() + tail.abs())));
        if !accepted {
            return CompleteComplexBearing::evaluate_cold(ordinate, abscissa, ());
        }
        // I/2 (Fast2Sum) and R (TwoSum: R may be small against its rest).
        let (half, half_low) = inner.fast_two_sum(inner_error + (first_error + second_error));
        let (along, along_low) = real.two_sum(real_error + (left_low - right_low));
        let across = (half + half).abs();
        let across_low =
            f64::from_bits((half_low + half_low).to_bits() ^ (half.to_bits() & SIGN_BIT));
        let angle = Bearing::inside::<M, true, true>(across, across_low, along, along_low);
        let odd = Sheet::odd(along_u, along_v, across_u, half, rotation);
        // t = 4|D|/W, with W as a double word (Fast2Sum: W >= 2^-20 P).
        let (least_high, least_low) =
            least.fast_two_sum(least_error + (norm_low - (size_low + size_low)));
        let (ratio, ratio_low) = M::double_divide(
            (4.0 * size, 4.0 * size_low),
            (least_high, least_low),
            1.0 / least_high,
        );
        Complex {
            re: Sheet::orient(angle, odd, half, along),
            im: (0.25 * Reduction::ln_1p_pair::<M>(ratio, ratio_low)).copysign(cross),
        }
    }
}

/// Binary32 complex `atan2` in binary64, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexBearing;

impl Kernel for Binary32ComplexBearing {
    type First = Complex<f32>;
    type Second = Complex<f32>;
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
    fn run<M: Multiplier>(ordinate: Complex<f32>, abscissa: Complex<f32>, (): ()) -> Complex<f32> {
        let [a, b, c, d] = [abscissa.re, abscissa.im, ordinate.re, ordinate.im].map(f64::from);
        // Finite components off the real axis; the products of binary32
        // values are exact.
        let finite = [a, b, c, d]
            .map(|value| value.to_bits() & 0x7fff_ffff_ffff_ffff < 0x7ff0_0000_0000_0000);
        if finite == [true; 4] && (b.to_bits() | d.to_bits()) << 1 != 0 {
            let imaginary = M::mul_add(a, c, b * d);
            let cross = M::mul_add(a, d, -(b * c));
            let rotation = M::mul_add(a, b, c * d);
            let (along_u, across_u, along_v, across_v) = (a - d, b + c, a + d, b - c);
            let real = M::sum_of_products(along_u, along_v, across_u, across_v);
            let least = M::mul_add(along_u, along_u, across_u * across_u).min(M::mul_add(
                along_v,
                along_v,
                across_v * across_v,
            ));
            if imaginary != 0.0 && least != 0.0 {
                let angle = Bearing::inside32::<M>(2.0 * imaginary.abs(), real);
                let odd = Sheet::odd(along_u, along_v, across_u, imaginary, rotation);
                let logarithm = Reduction::ln_1p32::<M>(4.0 * cross.abs() / least);
                return Complex {
                    re: Sheet::orient((angle, 0.0), odd, imaginary, real) as f32,
                    im: (0.25 * logarithm).copysign(cross) as f32,
                };
            }
        }
        extreme_binary32(ordinate, abscissa)
    }
}

/// Every operand `fast` leaves: the real axis, infinite and NaN components,
/// the branch points, and otherwise $R$, $I$, $J$, $D$, and $W$ formed
/// exactly and scaled.
#[derive(Clone, Copy, Debug)]
struct CompleteComplexBearing;

impl Kernel for CompleteComplexBearing {
    type First = Complex<f64>;
    type Second = Complex<f64>;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(ordinate: Complex<f64>, abscissa: Complex<f64>, (): ()) -> Complex<f64> {
        let [a, b, c, d] = [abscissa.re, abscissa.im, ordinate.re, ordinate.im];
        if b == 0.0 && d == 0.0 {
            let first = 0.0_f64.copysign(a) * d;
            let second = 0.0_f64.copysign(c) * b;
            return Complex {
                re: Arctangent::atan2(c, a),
                im: first - second,
            };
        }
        if !(a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite()) {
            return Complex {
                re: f64::NAN,
                im: f64::NAN,
            };
        }
        let (along_u, across_u, along_v, across_v) = (a - d, b + c, a + d, b - c);
        if along_u == 0.0 && across_u == 0.0 {
            return Complex {
                re: f64::NAN,
                im: f64::INFINITY,
            };
        }
        if along_v == 0.0 && across_v == 0.0 {
            return Complex {
                re: f64::NAN,
                im: f64::NEG_INFINITY,
            };
        }
        // Scope each `Accumulator` block so LLVM reuses stack slots across
        // the rotation, angle, and logarithm phases.
        let rotation_sign = {
            let mut rotation = Accumulator::new();
            rotation.add(a, b, 0);
            rotation.add(c, d, 0);
            rotation
                .exponent()
                .map_or(0.0, |exponent| rotation.pair(-exponent).0)
        };
        let re = {
            let mut real = Accumulator::new();
            real.add(a, a, 0);
            real.add(b, b, 0);
            real.add(-c, c, 0);
            real.add(-d, d, 0);
            let mut imaginary = Accumulator::new();
            imaginary.add(a, c, 1);
            imaginary.add(b, d, 1);
            let direction = imaginary
                .exponent()
                .map_or(0.0, |exponent| imaginary.pair(-exponent).0);
            let odd = Sheet::odd(along_u, along_v, across_u, direction, rotation_sign);
            // R and I scaled by the power of two that puts the larger in [1, 2);
            // off the branch points they are not both zero.
            let exponent = real.exponent().max(imaginary.exponent()).unwrap_or(0);
            let (along, along_low) = real.pair(-exponent);
            let (across, across_low) = imaginary.pair(-exponent);
            if across != 0.0 && across.abs() < NEGLIGIBLE && along > 0.0 && !odd {
                // alpha = I/(2R) within a relative 2^-899, rounded once.
                Sheet::quotient::<M>(&imaginary, &real, -1).copysign(direction)
            } else {
                // A part below 2^-450 of the other moves the angle by less than
                // 2^-449 of it.
                let (kept, kept_low) = if along.abs() < NEGLIGIBLE {
                    (0.0, 0.0)
                } else {
                    (along, along_low)
                };
                let (size, size_low) = if across.abs() < NEGLIGIBLE {
                    (0.0, 0.0)
                } else if across < 0.0 {
                    (-across, -across_low)
                } else {
                    (across, across_low)
                };
                let angle = Bearing::inside::<M, true, true>(size, size_low, kept, kept_low);
                Sheet::orient(angle, odd, direction, along)
            }
        };
        Complex {
            re,
            im: exact_logarithm::<M>(a, b, c, d),
        }
    }
}

/// Binary32 operands the fast path leaves: the real axis (the binary32
/// `atan2`), $I = 0$, the branch points, and infinite or NaN components (the
/// binary64 kernel, narrowed).
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Narrowing rounds each binary64 component to nearest binary32"
)]
#[cold]
#[inline(never)]
fn extreme_binary32(y: Complex<f32>, x: Complex<f32>) -> Complex<f32> {
    if x.im == 0.0 && y.im == 0.0 {
        let first = 0.0_f32.copysign(x.re) * y.im;
        let second = 0.0_f32.copysign(y.re) * x.im;
        return Complex {
            re: Arctangent::atan2(y.re, x.re),
            im: first - second,
        };
    }
    let wide = Binary64ComplexBearing::evaluate(
        Complex {
            re: f64::from(y.re),
            im: f64::from(y.im),
        },
        Complex {
            re: f64::from(x.re),
            im: f64::from(x.im),
        },
        (),
    );
    Complex {
        re: wide.re as f32,
        im: wide.im as f32,
    }
}

/// The sheet of the real part and the parts of the binary64 evaluation that
/// the fast and cold paths share.
#[derive(Clone, Copy, Debug)]
struct Sheet;

impl Sheet {
    /// Whether the real part is $\alpha \mp \pi$ rather than
    /// $\alpha = \operatorname{Arg}(R + iI)/2$, from the signs of
    /// $\operatorname{Re} u$, $\operatorname{Re} v$, $\operatorname{Im} u$,
    /// $I$, and $J$ (only read when $\operatorname{Re} u$ and
    /// $\operatorname{Re} v$ have opposite signs): with
    /// $\sigma = \operatorname{sign}(|v|\operatorname{Re} u + |u|\operatorname{Re} v)$,
    /// when $\sigma < 0$, or $\sigma = 0$ and $u$ is below the real axis or on
    /// its positive half.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    #[expect(
        clippy::needless_bitwise_bool,
        reason = "Independent compares without short-circuit branches run on the idle floating-point ports"
    )]
    fn odd(along_u: f64, along_v: f64, across_u: f64, imaginary: f64, rotation: f64) -> bool {
        // For opposite signs, sigma < 0 when I and J are nonzero and an even
        // number of Re u, I, J is negative, and sigma = 0 when I or J is zero;
        // otherwise sigma < 0 when Re u or Re v is negative, and sigma = 0 when
        // both are zero.
        let opposite = ((along_u < 0.0) & (along_v > 0.0)) | ((along_u > 0.0) & (along_v < 0.0));
        let parted = (imaginary != 0.0) & (rotation != 0.0);
        let even = !((along_u < 0.0) ^ (imaginary < 0.0) ^ (rotation < 0.0));
        let negative =
            (opposite & parted & even) | (!opposite & ((along_u < 0.0) | (along_v < 0.0)));
        let zero = (opposite & !parted) | ((along_u == 0.0) & (along_v == 0.0));
        negative | (zero & ((across_u < 0.0) | ((across_u == 0.0) & (along_u > 0.0))))
    }

    /// The real part from the angle $H + L$ of $(R, |I|)$:
    /// $\alpha = \pm(H + L)/2$ with the sign of $I$ ($+$ for $I = 0$), or on
    /// the odd sheet $\alpha - \pi$ for $\alpha > 0$ and $\alpha + \pi$
    /// otherwise, rounded once.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn orient((high, low): (f64, f64), odd: bool, imaginary: f64, real: f64) -> f64 {
        let (half, half_low) = (0.5 * high, 0.5 * low);
        if odd {
            // pi - |alpha|, with |alpha| <= pi/2: Fast2Sum.
            let [pi, pi_low] = Tables::PI;
            let mirrored = pi - half;
            let value = mirrored + (pi_low + (((pi - mirrored) - half) - half_low));
            // alpha > 0: I > 0, or I = 0 with R < 0 (alpha = pi/2).
            if imaginary > 0.0 || (imaginary == 0.0 && real < 0.0) {
                -value
            } else {
                value
            }
        } else {
            let value = half + half_low;
            if imaginary < 0.0 { -value } else { value }
        }
    }

    /// $2^{s}|N|/|M|$ of two nonzero exact sums, rounded once, also to a
    /// subnormal value or zero; zero when $N = 0$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
    )]
    #[inline(always)]
    fn quotient<M: Multiplier>(
        numerator: &Accumulator,
        denominator: &Accumulator,
        shift: i64,
    ) -> f64 {
        let (Some(top), Some(bottom)) = (numerator.exponent(), denominator.exponent()) else {
            return 0.0;
        };
        let magnitude = |(high, low): (f64, f64)| {
            if high < 0.0 {
                (-high, -low)
            } else {
                (high, low)
            }
        };
        let divisor = magnitude(denominator.pair(-bottom));
        let (quotient, quotient_low) =
            M::double_divide(magnitude(numerator.pair(-top)), divisor, 1.0 / divisor.0);
        Scaled::float(quotient)
            .add(Scaled::float(quotient_low))
            .scale(top - bottom + shift)
            .round()
    }
}

/// The imaginary part off the branch points, for finite components off the
/// real axis: $D$ and $W = P - 2|D|$ formed exactly, and
/// $\operatorname{sign}(D)\ln(1 + t)/4$ for $t = 4|D|/W = q2^{s}$ with
/// $q \in (1/2, 2)$: $|D|/W$ rounded once below $2^{-900}$, $\ln t$ above
/// $2^{900}$, and `Reduction::ln_1p_pair` between.
#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::inline_always,
    reason = "|s| < 2^13 converts exactly; stays inside the cold FMA dispatcher"
)]
#[inline(always)]
fn exact_logarithm<M: Multiplier>(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let mut cross = Accumulator::new();
    cross.add(a, d, 0);
    cross.add(-b, c, 0);
    // W = P - 2|D|, and t = 4|D|/W = q 2^s with q in (1/2, 2).
    let (difference, _) = cross
        .exponent()
        .map_or((0.0, 0.0), |exponent| cross.pair(-exponent));
    let mut least = Accumulator::new();
    least.add(a, a, 0);
    least.add(b, b, 0);
    least.add(c, c, 0);
    least.add(d, d, 0);
    if difference < 0.0 {
        least.add(a, d, 1);
        least.add(-b, c, 1);
    } else {
        least.add(-a, d, 1);
        least.add(b, c, 1);
    }
    match (cross.exponent(), least.exponent()) {
        (Some(top), Some(bottom)) => {
            let shift = top - bottom + 2;
            let magnitude = if shift < -FAR {
                // ln(1 + t)/4 = |D|/W within a relative 2^-899.
                Sheet::quotient::<M>(&cross, &least, 0)
            } else {
                let (numerator, numerator_low) = cross.pair(-top);
                let size = if numerator < 0.0 {
                    (-numerator, -numerator_low)
                } else {
                    (numerator, numerator_low)
                };
                let divisor = least.pair(-bottom);
                let (quotient, quotient_low) = M::double_divide(size, divisor, 1.0 / divisor.0);
                if shift > FAR {
                    let (high, tail) = Reduction::new::<M, NATURAL_LOGARITHM>(quotient.to_bits())
                        .evaluate_sum::<M, NATURAL_LOGARITHM>(quotient_low);
                    let (product, error) = M::scale_double(shift as f64, Tables::LN_2.into());
                    0.25 * (product + (high + (error + tail)))
                } else {
                    0.25 * Reduction::ln_1p_pair::<M>(
                        quotient.scale(shift),
                        quotient_low.scale(shift),
                    )
                }
            };
            magnitude.copysign(difference)
        }
        // D = 0: the IEEE difference of zero products, and +0 otherwise.
        _ => {
            if (a == 0.0 || d == 0.0) && (b == 0.0 || c == 0.0) {
                let first = 0.0_f64.copysign(a) * d;
                let second = 0.0_f64.copysign(c) * b;
                first - second
            } else {
                0.0
            }
        }
    }
}
