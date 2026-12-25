//! Complex logarithm with an explicit base, $\log_{b} z = \ln z/\ln b$.
//!
//! With $\ln z = \lambda + i\theta$ and $\ln b = \mu + i\phi$,
//!
//! $$
//! \log_{b} z = \frac{\lambda\mu + \theta\phi}{\mu^2 + \phi^2} + i\thinspace\frac{\theta\mu - \lambda\phi}{\mu^2 + \phi^2}.
//! $$
//!
//! Binary64 takes both logarithms as double words (the reduction of `log.rs`
//! or its series near $|z| = 1$, and the angle of `Bearing`, renormalized),
//! forms the numerators and the denominator as double words, and divides once
//! per component. Operands outside that window take the same formula in `Wide`
//! double words, with $|z|^2 - 1$ formed exactly near 1 and tiny angles as
//! quotients. A real base $b > 0$ gives relative bounds; otherwise the
//! components cancel on curves and their bound is mixed. Binary32 is in
//! `complex_binary32.rs`. The proofs are in `complex_base.md`, and
//! `complex_base.py` certifies the error sums.

use core::hint::select_unpredictable;

use crate::types::Complex;

use super::{
    Bearing, Binary, ComplexLogarithm, ComplexQuotient, Kernel, Multiplier, NATURAL_LOGARITHM,
    Reduction, Scaled, Tables, Wide,
};

/// The word of $2^{-500}$, and the span of words from it to $2^{500}$.
const MINIMUM: u64 = 0x20b0_0000_0000_0000;
const WINDOW: u64 = 0x3e80_0000_0000_0000;

/// $2^{-20}$: within it of 1, $|z|^2 = 1 + D$ takes the series of $\ln(1 + D)$.
const NEAR: f64 = f64::from_bits(0x3eb0_0000_0000_0000);

/// $2^{-36}$: below it $D$ is formed exactly.
const CLOSE: f64 = f64::from_bits(0x3db0_0000_0000_0000);

/// $2^{-450}$: smaller parts of the logarithms take the `Wide` path.
const SMALL: f64 = f64::from_bits(0x23d0_0000_0000_0000);

/// $2^{-1000}$: smaller components take the `Wide` path.
const TINY: f64 = f64::from_bits(0x0170_0000_0000_0000);

/// The complex logarithm with an explicit base, of one native format.
pub trait ComplexBaseLogarithm: Sized {
    /// $\log_{b} z = \ln z/\ln b$ with the principal logarithms. Where $z$ or
    /// $b$ is zero or has an infinite or NaN component, or $b = 1$, the
    /// complex `/` of the values of `ln`; a numerator that vanishes in the
    /// evaluation gives a zero with the sign of $\lambda\mu + \theta\phi$ or
    /// $\theta\mu - \lambda\phi$ in IEEE arithmetic on the computed parts
    /// of the logarithms, each product rounded.
    fn log(self, base: Self) -> Self;
}

impl ComplexBaseLogarithm for Complex<f64> {
    #[inline]
    fn log(self, base: Self) -> Self {
        Binary64ComplexBaseLogarithm::evaluate(self, base, ())
    }
}

/// Binary64 $\log_{b} z$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexBaseLogarithm;

impl Kernel for Binary64ComplexBaseLogarithm {
    type First = Complex<f64>;
    type Second = Complex<f64>;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f64>, base: Complex<f64>, (): ()) -> Complex<f64> {
        let (Some([first, second]), Some([third, fourth])) = (natural::<M>(z), natural::<M>(base))
        else {
            return CompleteComplexBaseLogarithm::evaluate_cold(z, base, ());
        };
        let parts = [first.0, second.0, third.0, fourth.0];
        if !(parts.iter().all(|part| *part == 0.0 || part.abs() >= SMALL)
            && (third.0 != 0.0 || fourth.0 != 0.0))
        {
            return CompleteComplexBaseLogarithm::evaluate_cold(z, base, ());
        }
        // The numerators lambda mu + theta phi and theta mu - lambda phi, and
        // mu^2 + phi^2, as double words.
        let combine = |(left, left_low): (f64, f64), (right, right_low): (f64, f64)| {
            let (sum, error) = left.two_sum(right);
            sum.two_sum(error + (left_low + right_low))
        };
        let negated = |(high, low): (f64, f64)| (-high, -low);
        // `double_product` with the larger factor first: the products commute, so
        // z = b cancels exactly. Both orders share the exact product of the high
        // words, and one compare selects the low word.
        let product = |(high, low): (f64, f64), (other, other_low): (f64, f64)| {
            let (product, error) = M::two_product(high, other);
            let forward = M::mul_add(high, other_low, M::mul_add(low, other + other_low, error));
            let backward = M::mul_add(other, low, M::mul_add(other_low, high + low, error));
            (
                product,
                select_unpredictable(high.abs() >= other.abs(), forward, backward),
            )
        };
        let real = combine(product(first, third), product(second, fourth));
        let imaginary = combine(product(second, third), negated(product(first, fourth)));
        let norm = combine(product(third, third), product(fourth, fourth));
        let inverse = 1.0 / norm.0;
        let re = M::divide(real, norm, inverse);
        let im = M::divide(imaginary, norm, inverse);
        if !((re.abs() >= TINY || real.0 == 0.0) && (im.abs() >= TINY || imaginary.0 == 0.0)) {
            return CompleteComplexBaseLogarithm::evaluate_cold(z, base, ());
        }
        // Exact zeros take the sign of the IEEE numerator, each product rounded.
        let zero = |value: f64, numerator: f64| {
            if value == 0.0 {
                0.0_f64.copysign(numerator)
            } else {
                value
            }
        };
        let (p1, p2) = (first.0 * third.0, second.0 * fourth.0);
        let (q1, q2) = (second.0 * third.0, first.0 * fourth.0);
        Complex {
            re: zero(re, p1 + p2),
            im: zero(im, q1 - q2),
        }
    }
}

/// Every operand `fast` leaves: the special values of `ln` divided by the
/// complex `/`, and otherwise the formula in `Wide` double words.
#[derive(Clone, Copy, Debug)]
struct CompleteComplexBaseLogarithm;

impl Kernel for CompleteComplexBaseLogarithm {
    type First = Complex<f64>;
    type Second = Complex<f64>;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f64>, base: Complex<f64>, (): ()) -> Complex<f64> {
        let regular = |value: Complex<f64>| {
            value.re.is_finite() && value.im.is_finite() && (value.re != 0.0 || value.im != 0.0)
        };
        if !(regular(z) && regular(base))
            || (base.re.to_bits() == 0x3ff0_0000_0000_0000 && base.im == 0.0)
        {
            return ComplexQuotient::quotient(ComplexLogarithm::ln(z), ComplexLogarithm::ln(base));
        }
        let [first, second] = wide::<M>(z);
        let [third, fourth] = wide::<M>(base);
        let real = first.times::<M>(third).plus(second.times::<M>(fourth));
        let imaginary = second
            .times::<M>(third)
            .plus(first.times::<M>(fourth).negated());
        let norm = third.times::<M>(third).plus(fourth.times::<M>(fourth));
        let zero = |value: Wide, numerator: f64| {
            if value.high() == 0.0 {
                0.0_f64.copysign(numerator)
            } else {
                value.over::<M>(norm).round()
            }
        };
        let [lambda, theta, mu, phi] = [first.high(), second.high(), third.high(), fourth.high()];
        let (p1, p2) = (lambda * mu, theta * phi);
        let (q1, q2) = (theta * mu, lambda * phi);
        Complex {
            re: zero(real, p1 + p2),
            im: zero(imaginary, q1 - q2),
        }
    }
}

/// $\ln z$ as the double words $(\lambda_{h}, \lambda_{l})$ and
/// $(\theta_{h}, \theta_{l})$ (the unevaluated sums of the complex `ln`
/// renormalized by `TwoSum`, so the high words are its rounded components)
/// where the larger magnitude is in $[2^{-500}, 2^{500})$ and the smaller is
/// zero or at least $2^{-500}$, or `None` where $|z|^2 - 1$ must be formed
/// exactly.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn natural<M: Multiplier>(z: Complex<f64>) -> Option<[(f64, f64); 2]> {
    let (along, across) = (z.re.to_bits() << 1 >> 1, z.im.to_bits() << 1 >> 1);
    let larger = f64::from_bits(along.max(across));
    let smaller = f64::from_bits(along.min(across));
    if !(larger.to_bits().wrapping_sub(MINIMUM) < WINDOW
        && (smaller == 0.0 || smaller.to_bits() >= MINIMUM))
    {
        return None;
    }
    let (modulus, (angle, angle_low)) = if smaller == 0.0 {
        // On an axis: the real logarithm and the angle 0, pi, or pi/2.
        let pair = if z.im != 0.0 {
            Tables::HALF_PI
        } else if z.re.is_sign_negative() {
            Tables::PI
        } else {
            [0.0, 0.0]
        };
        (
            Reduction::new::<M, NATURAL_LOGARITHM>(larger.to_bits())
                .evaluate::<M, NATURAL_LOGARITHM>(-0.0),
            pair.into(),
        )
    } else {
        // ln(a^2 + b^2) from the exact squares, as for the complex `ln`.
        let (first, first_error) = M::two_product(larger, larger);
        let (second, second_error) = M::two_product(smaller, smaller);
        // Fast2Sum: first >= second.
        let sum = first + second;
        let sum_error = (first - sum) + second;
        let rest = sum_error + (first_error + second_error);
        // Exact (Sterbenz) near 1.
        let difference = sum - 1.0;
        let modulus = if difference.abs() > NEAR {
            let (high, tail) = Reduction::new::<M, NATURAL_LOGARITHM>(sum.to_bits())
                .evaluate_sum::<M, NATURAL_LOGARITHM>(rest);
            (0.5 * high, 0.5 * tail)
        } else if difference.abs() >= CLOSE
            || (sum_error == 0.0 && first_error == 0.0 && second_error == 0.0)
        {
            // D = d + d_l (Fast2Sum), and ln(1 + D) = d + (d_l - d^2(1/2 - d/3)).
            let high = difference + rest;
            let low = (difference - high) + rest;
            let correction = M::mul_add(-(high * high), M::mul_add(high, -Tables::THIRD, 0.5), low);
            (0.5 * high, 0.5 * correction)
        } else {
            return None;
        };
        (
            modulus,
            Bearing::inside::<M, false, false>(z.im.abs(), 0.0, z.re, 0.0),
        )
    };
    let sign = if z.im.is_sign_negative() { -1.0 } else { 1.0 };
    Some([
        modulus.0.two_sum(modulus.1),
        (sign * angle).two_sum(sign * angle_low),
    ])
}

/// $\ln z$ as `Wide` double words for finite nonzero $z$: $\ln(1 + D)/2$ by
/// its series near $|z| = 1$ with $D = x^2 + y^2 - 1$ formed exactly; the
/// reduction of $|z|^2$, scaled by $4^{-h}$ when the larger component is
/// outside $[2^{-500}, 2^{500})$; the angle of `Bearing`, or $|y|/x$ below
/// $2^{-499}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn wide<M: Multiplier>(z: Complex<f64>) -> [Wide; 2] {
    let Complex { re: x, im: y } = z;
    let exact = Scaled::sum([
        Scaled::product(x, x),
        Scaled::product(y, y),
        Scaled::float(-1.0),
    ]);
    let difference = exact.round();
    let modulus = if difference.abs() <= NEAR {
        // (D - D^2/2 + D^3/3)/2 in `Wide`.
        let d = exact.to_wide();
        let square = d.times::<M>(d);
        let series = d.plus(square.scale(-1).negated()).plus(
            square
                .times::<M>(d)
                .times::<M>(Wide::new((Tables::THIRD, 0.0), 0)),
        );
        series.scale(-1)
    } else if x.abs().max(y.abs()).to_bits().wrapping_sub(MINIMUM) < WINDOW {
        // The reduction of the double word of x^2 + y^2, as for the complex `ln`.
        let (norm, norm_low) = M::sum_of_squares(x, y);
        let (high, tail) = Reduction::new::<M, NATURAL_LOGARITHM>(norm.to_bits())
            .evaluate_sum::<M, NATURAL_LOGARITHM>(norm_low);
        Wide::new((0.5 * high, 0.5 * tail), 0)
    } else {
        // |z|^2 = 4^h m with m in [1, 8): ln m from the reduction of its
        // double word, plus 2h ln 2, at least 690 in magnitude.
        let half = x.abs().max(y.abs()).exponent();
        let (norm, norm_low) = M::sum_of_squares(x.scale(-half), y.scale(-half));
        let (high, tail) = Reduction::new::<M, NATURAL_LOGARITHM>(norm.to_bits())
            .evaluate_sum::<M, NATURAL_LOGARITHM>(norm_low);
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "|2h| < 2^12 converts exactly"
        )]
        let count = (2 * half) as f64;
        Wide::new((high, tail), 0)
            .plus(Wide::new(M::scale_double(count, Tables::LN_2.into()), 0))
            .scale(-1)
    };
    let (high, low) = Bearing::of::<M>(y, x);
    let angle = if high < f64::from_bits(0x20c0_0000_0000_0000) && y != 0.0 {
        // Below 2^-499 the angle is |y|/x within a relative 2^-998.
        Wide::new((y.abs(), 0.0), 0).over::<M>(Wide::new((x, 0.0), 0))
    } else {
        Wide::new((high, low), 0)
    };
    [
        modulus,
        if y.is_sign_negative() {
            angle.negated()
        } else {
            angle
        },
    ]
}
