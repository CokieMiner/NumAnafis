//! Complex cardinal sine $\operatorname{sinc} z = \sin z/z$, with
//! $\operatorname{sinc} 0 = 1$.
//!
//! For $z = a + ib$ with $|z| \le 1$ the kernel sums the series
//! $\sum_{k} c_{k}w^{k}$, $c_{k} = (-1)^k/(2k + 1)!$, in $w = z^2 = r + is$
//! ($r = a^2 - b^2$, $s = 2ab$) by Horner's rule on pairs $(x, y)$ standing for
//! $x + isy$, so that the imaginary part keeps its factor $s$; the terms of
//! degree 1 and 2 are double words. Outside the disk
//! $\operatorname{sinc} z = \bar z\sin z/|z|^2$: the unevaluated sums of
//! $\sin|a|$ and $\cos|a|$ (`sine.rs`) and of $\sinh|b|$ and $\cosh|b|$
//! (`sinh.rs`) give the four terms $|a|\sin|a|\cosh|b|$,
//! $|b|\cos|a|\sinh|b|$, $|b|\sin|a|\cosh|b|$, and $|a|\cos|a|\sinh|b|$ as
//! double words, and each component is the sum or difference of two of them
//! divided by $|z|^2$, rounded once. These components cancel on curves of the
//! plane, so their bound is mixed. Operands outside the fast windows take the
//! same formula in `Wide` double words with separate exponents. Binary32
//! evaluates both forms in binary64. The proofs are in `complex_sinc.md`, and
//! `complex_sinc.py` certifies the coefficients and the error sums.

use crate::types::Complex;

use super::{
    Angle, Binary, Circular, ComplexCircular, ComplexQuotient, HyperbolicPair, Kernel, Multiplier,
    NATURAL_BASE, Scaled, Tables, Wide,
};

/// $2^{-500}$ and $2^{500}$: the outer fast path takes $|b|$ and a nonzero
/// $|a|$ from the first, and $|a|$ below the second.
const SMALL: f64 = f64::from_bits(0x20b0_0000_0000_0000);
const LARGE: f64 = f64::from_bits(0x5f30_0000_0000_0000);

/// $|b| < 708$ keeps the scale $2^m$ of `HyperbolicPair` normal.
const HYPERBOLIC: f64 = 708.0;

/// Below $2^{-960}$, $ab$ is scaled before it is formed.
const TINY: f64 = f64::from_bits(0x03f0_0000_0000_0000);

/// The sign bit.
const SIGN: u64 = 0x8000_0000_0000_0000;

/// The complex cardinal sine of one native format.
pub trait ComplexCardinalSine: Sized {
    /// $\operatorname{sinc} z = \sin z/z$, $\operatorname{sinc} 0 = 1$: even,
    /// with $\operatorname{sinc}\bar z = \overline{\operatorname{sinc} z}$. On
    /// the real axis the real `sinc`; a zero imaginary part has the sign of
    /// $-ab$; infinite and NaN components give the complex quotient of
    /// $\sin z$ (C11 Annex G) by $z$.
    fn sinc(self) -> Self;
}

impl ComplexCardinalSine for Complex<f32> {
    #[inline]
    fn sinc(self) -> Self {
        Binary32ComplexSinc::evaluate(self, (), ())
    }
}

impl ComplexCardinalSine for Complex<f64> {
    #[inline]
    fn sinc(self) -> Self {
        Binary64ComplexSinc::evaluate(self, (), ())
    }
}

/// Binary64 complex `sinc`, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexSinc;

impl Kernel for Binary64ComplexSinc {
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
        // The disk test rounds each square and their sum, the same in every build.
        let (first, second) = (along * along, across * across);
        let norm = first + second;
        let inside = along <= 1.0 && across <= 1.0 && norm <= 1.0;
        if inside && z.im != 0.0 {
            let (re, (head, head_low), (product, product_error)) = Series::disk::<M>(z.re, z.im);
            if product.abs() < TINY && z.re != 0.0 {
                return Complex {
                    re,
                    im: TinyComplexSinc::evaluate_cold(z.re, z.im, (head, head_low)),
                };
            }
            // Im = s J with s = 2ab exactly; J < 0, so Im has the sign of -s.
            let (s, s_low) = (product + product, product_error + product_error);
            let (im, im_error) = M::two_product(s, head);
            let imaginary = im + (im_error + M::mul_add(s, head_low, s_low * head));
            Complex {
                re,
                im: imaginary.copysign(-s),
            }
        } else {
            outside::<M>(z).unwrap_or_else(|| CompleteComplexSinc::evaluate_cold(z, (), ()))
        }
    }
}

/// Binary32 complex `sinc` in binary64, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexSinc;

impl Kernel for Binary32ComplexSinc {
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
        let (a, b) = (f64::from(z.re), f64::from(z.im));
        let (along, across) = (a.abs(), b.abs());
        // The squares and products of binary32 values are exact.
        let norm = M::mul_add(along, along, across * across);
        if norm <= 1.0 && b != 0.0 {
            let square_re = M::mul_add(a, a, -(b * b));
            let square_im = 2.0 * (a * b);
            let sigma = square_im * square_im;
            let [[first, _], [second, _], [c3, _]] = Tables::SINC_LEADING;
            let [c4, c5, c6, c7, c8, ..] = Tables::SINC_SERIES;
            let (mut real, mut imaginary) = (c8, 0.0);
            for coefficient in [c7, c6, c5, c4, c3, second, first, 1.0] {
                (real, imaginary) = (
                    M::mul_add(square_re, real, M::mul_add(-sigma, imaginary, coefficient)),
                    M::mul_add(square_re, imaginary, real),
                );
            }
            return Complex {
                re: real as f32,
                im: (square_im * imaginary) as f32,
            };
        }
        if b != 0.0 && across < 128.0 && along < f64::INFINITY {
            let (sine, cosine) =
                Angle::reduce_binary32::<M, NATURAL_BASE>(along).sine_cosine_binary32::<M>();
            let [growth, spread] = HyperbolicPair::binary32::<M>(across);
            let (rising, falling) = (sine * spread, cosine * growth);
            let real = M::mul_add(along, rising, across * falling) / norm;
            let imaginary = M::mul_add(across, rising, -(along * falling)) / norm;
            let flip = (z.re.to_bits() ^ z.im.to_bits() ^ 0x8000_0000) & 0x8000_0000;
            return Complex {
                re: real as f32,
                im: f32::from_bits((imaginary as f32).to_bits() ^ flip),
            };
        }
        extreme_binary32(z)
    }
}

/// The imaginary part in the disk for $|ab| < 2^{-960}$ and $a, b \ne 0$:
/// $2abJ$ formed at $2^{1200}ab$ and rounded once, reusing `(head, head_low)`
/// from `Series::disk`.
#[derive(Clone, Copy, Debug)]
struct TinyComplexSinc;

impl Kernel for TinyComplexSinc {
    type First = f64;
    type Second = f64;
    type Third = (f64, f64);
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(a: f64, b: f64, (head, head_low): (f64, f64)) -> f64 {
        let lift = f64::from_bits(0x6570_0000_0000_0000);
        let (product, product_error) = M::two_product(a * lift, b * lift);
        let (s, s_low) = (product + product, product_error + product_error);
        let (im, im_error) = M::two_product(s, head);
        let low = im_error + M::mul_add(s, head_low, s_low * head);
        Scaled::float(im)
            .add(Scaled::float(low))
            .scale(-1200)
            .round()
    }
}

/// Every operand the fast paths leave: the real axis, infinite and NaN
/// components, and the formula of `outside` in `Wide` double words:
/// $\sin|a| = |a|$ and $\sinh|b| = |b|$ below $2^{-500}$,
/// $\sinh|b| = \cosh|b| = 2\cosh^2(|b|/2)$ from 1400, and from 2800 the
/// stand-in $2^{4000}$, below both.
#[derive(Clone, Copy, Debug)]
struct CompleteComplexSinc;

impl Kernel for CompleteComplexSinc {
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
        let Complex { re: a, im: b } = z;
        let flip = (a.to_bits() ^ b.to_bits() ^ SIGN) & SIGN;
        if b == 0.0 {
            return Complex {
                re: Circular::sinc(a),
                im: f64::from_bits(flip),
            };
        }
        if !(a.is_finite() && b.is_finite()) {
            return ComplexQuotient::quotient(ComplexCircular::sin(z), z);
        }
        let (along, across) = (a.abs(), b.abs());
        let one = Wide::new((1.0, 0.0), 0);
        let (sine, cosine) = if along < SMALL {
            (Wide::new((along, 0.0), 0), one)
        } else {
            let [sine, cosine] = Angle::reduce::<M, NATURAL_BASE>(along).sine_cosine::<M>();
            (Wide::new(sine, 0), Wide::new(cosine, 0))
        };
        let (hyperbolic_sine, hyperbolic_cosine) = if across < SMALL {
            (Wide::new((across, 0.0), 0), one)
        } else if across < 1400.0 {
            let (exponent, [growth, spread]) = HyperbolicPair::binary64::<M, false>(across, 0.0);
            (Wide::new(growth, exponent), Wide::new(spread, exponent))
        } else if across < 2800.0 {
            let (exponent, [_, spread]) = HyperbolicPair::binary64::<M, false>(0.5 * across, 0.0);
            let half = Wide::new(spread, exponent);
            let power = half.times::<M>(half).scale(1);
            (power, power)
        } else {
            let power = Wide::new((1.0, 0.0), 4000);
            (power, power)
        };
        let (first, second) = (Wide::new((along, 0.0), 0), Wide::new((across, 0.0), 0));
        let rising = sine.times::<M>(hyperbolic_cosine);
        let falling = cosine.times::<M>(hyperbolic_sine);
        let terms = [
            first.times::<M>(rising),
            second.times::<M>(falling),
            second.times::<M>(rising),
            first.times::<M>(falling).negated(),
        ];
        let norm = first.times::<M>(first).plus(second.times::<M>(second));
        let [rising_term, falling_term, cross_term, opposite_term] = terms;
        let real = rising_term.plus(falling_term);
        let imaginary = cross_term.plus(opposite_term);
        let settle = |value: Wide, magnitude: Wide| {
            if b.abs() < 2800.0 {
                value.over::<M>(norm).round()
            } else if value.high() == 0.0 {
                0.0
            } else if value.exponent() - magnitude.exponent() >= -50 {
                // At least 2^-51 of S >= 2^1960: the component overflows.
                f64::INFINITY.copysign(value.high())
            } else {
                f64::NAN
            }
        };
        Complex {
            re: settle(real, rising_term.size().plus(falling_term.size())),
            im: f64::from_bits(
                settle(imaginary, cross_term.size().plus(opposite_term.size())).to_bits() ^ flip,
            ),
        }
    }
}

/// Binary32 operands the fast paths leave: the real axis (the binary32
/// `sinc` with the zero of $-ab$), and the binary64 kernel on the widened
/// operand, narrowed.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Narrowing rounds each binary64 component to nearest binary32"
)]
#[cold]
#[inline(never)]
fn extreme_binary32(z: Complex<f32>) -> Complex<f32> {
    if z.im == 0.0 {
        return Complex {
            re: Circular::sinc(z.re),
            im: f32::from_bits((z.re.to_bits() ^ z.im.to_bits() ^ 0x8000_0000) & 0x8000_0000),
        };
    }
    let wide = Binary64ComplexSinc::evaluate(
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

/// The series of the disk $|z| \le 1$.
#[derive(Clone, Copy, Debug)]
struct Series;

impl Series {
    /// $\operatorname{Re}\operatorname{sinc} z$, the double word of
    /// $J = \operatorname{Im}\operatorname{sinc} z/s < 0$, and the exact
    /// $s/2 = ab$ as a double word, for $|z| \le 1$:
    /// $V = c_{4} + \dots + c_{10}w^{6}$ by Horner's rule on pairs, then
    /// $1 + c_{1}r + c_{2}\operatorname{Re}w^2 + c_{3}\operatorname{Re}w^3 + \operatorname{Re}(w^4V)$
    /// with the first three terms as double words, and
    /// $c_{1} + 2c_{2}r + c_{3}(3r^2 - s^2) + \operatorname{Im}(w^4V)/s$ with the
    /// first three.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn disk<M: Multiplier>(a: f64, b: f64) -> (f64, (f64, f64), (f64, f64)) {
        // r = a^2 - b^2 as an unevaluated sum, s = 2ab exactly.
        let (left, left_error) = M::two_product(a, a);
        let (right, right_error) = M::two_product(b, b);
        let (real, real_error) = left.two_sum(-right);
        let real_rest = real_error + (left_error - right_error);
        let r = real + real_rest;
        let (product, product_error) = M::two_product(a, b);
        let (s, s_low) = (product + product, product_error + product_error);
        // sigma = s^2 and Re w^2 = r^2 - s^2 as double words from the exact squares.
        let (sigma, sigma_error) = M::two_product(s, s);
        let sigma_low = M::mul_add(2.0 * s, s_low, sigma_error);
        let (real_square, real_square_error) = M::two_product(real, real);
        let (quartic, quartic_error) = real_square.two_sum(-sigma);
        let quartic_low =
            quartic_error + (M::mul_add(2.0 * real, real_rest, real_square_error) - sigma_low);
        // Im w^3/s = 3 Re w^2 + 2 s^2 as a double word.
        let (triple, triple_error) = M::two_product(3.0, quartic);
        let (rise, rise_error) = triple.two_sum(sigma + sigma);
        let rise_low =
            rise_error + M::mul_add(3.0, quartic_low, M::mul_add(2.0, sigma_low, triple_error));
        let [c4, c5, c6, c7, c8, c9, c10] = Tables::SINC_SERIES;
        let (mut along, mut across) = (c10, 0.0);
        for coefficient in [c9, c8, c7, c6, c5, c4] {
            (along, across) = (
                M::mul_add(r, along, M::mul_add(-sigma, across, coefficient)),
                M::mul_add(r, across, along),
            );
        }
        // Re w^3 = r(Re w^2 - 2 s^2), w^4 = (Re w^2)^2 - 4 r^2 s^2 + i s 4 r Re w^2.
        let cube = r * M::mul_add(-2.0, sigma, quartic);
        let fourth = M::mul_add(quartic, quartic, -(4.0 * (r * r) * sigma));
        let ascent = 4.0 * (r * quartic);
        let [[first, first_low], [second, second_low], [third, third_low]] = Tables::SINC_LEADING;
        // 1 + c1 r + c2 Re w^2 by two Fast2Sums (1 > |c1 r| and the sum > 0.8 > |c2 Re w^2|).
        let (step, step_error) = M::two_product(first, real);
        let (bend, bend_error) = M::two_product(second, quartic);
        let sum = 1.0 + step;
        let total = sum + bend;
        let tail = M::mul_add(
            third,
            cube,
            M::mul_add(fourth, along, -(sigma * (ascent * across))),
        );
        let low = ((1.0 - sum) + step)
            + (((sum - total) + bend)
                + (step_error
                    + (bend_error
                        + M::mul_add(
                            first,
                            real_rest,
                            M::mul_add(
                                first_low,
                                real,
                                M::mul_add(
                                    second,
                                    quartic_low,
                                    M::mul_add(second_low, quartic, tail),
                                ),
                            ),
                        ))));
        let re = total + low;
        // c1 + 2 c2 r + c3 Im w^3/s by two Fast2Sums (|c1| > 1/7 > |2 c2 r| + |c3 Im w^3/s|).
        let double = second + second;
        let (slope, slope_error) = M::two_product(double, real);
        let (curve, curve_error) = M::two_product(third, rise);
        let head = first + slope;
        let head_more = head + curve;
        let tail_across = M::mul_add(fourth, across, ascent * along);
        let head_low = ((first - head) + slope)
            + (((head - head_more) + curve)
                + (first_low
                    + (slope_error
                        + (curve_error
                            + M::mul_add(
                                third,
                                rise_low,
                                M::mul_add(
                                    third_low,
                                    rise,
                                    M::mul_add(
                                        double,
                                        real_rest,
                                        M::mul_add(second_low + second_low, real, tail_across),
                                    ),
                                ),
                            )))));
        (re, (head_more, head_low), (product, product_error))
    }
}

/// $\operatorname{sinc} z$ for $|z| > 1$ with $|a| < 2^{500}$, $a = 0$ or
/// $|a| \ge 2^{-500}$, and $2^{-500} \le |b| < 708$, or `None` where a
/// component would be below $2^{-1022}$ before its scaling by $2^m$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn outside<M: Multiplier>(z: Complex<f64>) -> Option<Complex<f64>> {
    let (along, across) = (z.re.abs(), z.im.abs());
    #[expect(
        clippy::needless_bitwise_bool,
        reason = "Independent compares without short-circuit branches run on the idle floating-point ports"
    )]
    let window = (along < LARGE)
        & ((along >= SMALL) | (along == 0.0))
        & (SMALL..HYPERBOLIC).contains(&across);
    if !window {
        return None;
    }
    let [sine, cosine] = Angle::reduce::<M, NATURAL_BASE>(along).sine_cosine::<M>();
    let (exponent, [hyperbolic_sine, hyperbolic_cosine]) =
        HyperbolicPair::binary64::<M, false>(across, 0.0);
    // 2^-m sin|a| cosh|b| and 2^-m cos|a| sinh|b|.
    let rising = M::double_product(sine, hyperbolic_cosine);
    let falling = M::double_product(cosine, hyperbolic_sine);
    let numerator = combine::<M, false>((along, rising), (across, falling));
    let opposite = combine::<M, true>((across, rising), (along, falling));
    let norm = M::sum_of_squares(along, across);
    let inverse = 1.0 / norm.0;
    let re = M::divide(numerator, norm, inverse);
    let im = M::divide(opposite, norm, inverse);
    if !(re.abs() >= f64::MIN_POSITIVE && (im.abs() >= f64::MIN_POSITIVE || im == 0.0)) {
        return None;
    }
    // Im = -sign(ab) (|b| sin|a| cosh|b| - |a| cos|a| sinh|b|)/|z|^2.
    let flip = (z.re.to_bits() ^ z.im.to_bits() ^ SIGN) & SIGN;
    let scale = f64::from_bits(((exponent + 1023) << 52).cast_unsigned());
    Some(Complex {
        re: re * scale,
        im: f64::from_bits((im * scale).to_bits() ^ flip),
    })
}

/// $p(q + q') \pm r(t + t')$ as a double word: the exact products of the high
/// words, one `TwoSum`, the rounded low terms, and a final `TwoSum`.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn combine<M: Multiplier, const SUBTRACT: bool>(
    (factor, pair): (f64, (f64, f64)),
    (other, (other_high, other_low)): (f64, (f64, f64)),
) -> (f64, f64) {
    let first = M::scale_double(factor, pair);
    let second = M::scale_double(
        other,
        if SUBTRACT {
            (-other_high, -other_low)
        } else {
            (other_high, other_low)
        },
    );
    let (sum, rest) = f64::double_sum(first, second);
    sum.two_sum(rest)
}
