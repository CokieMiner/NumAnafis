//! The first-quadrant kernels of `faddeeva.rs` over every finite operand, as
//! `Wide` values (double words with a separate exponent), for the cold paths
//! of `complex_error.rs`. With $z = a + ib$, $a, b \ge 0$:
//!
//! - `WideFaddeeva` ($w(z)$): the fast kernel inside its domain; from
//!   $|z| \ge 2^{20}$ on the asymptotic series to its second term,
//!   $w = \tfrac{1}{\sqrt\pi}\bigl(q(1 + \tfrac{3p^2 - q^2}{2}) + ip(1 + \tfrac{p^2 - 3q^2}{2})\bigr)$
//!   with $1/z = p - iq$; for $a \ge 26$ and $b < 2^{-900}$,
//!   $e^{-a^2} + \tfrac{1}{\sqrt\pi}R$ with the real part $R$ of the far
//!   series, linear in $b$, evaluated at $2^{200}b$ and scaled back.
//! - `WideDawson` ($D(z)$): the fast kernel inside its domain, otherwise
//!   $-\tfrac{i\sqrt\pi}{2}(w - e^{-z^2})$, with $e^{-z^2}$ left out below
//!   $b = 1/2$ (there $w$ is the asymptotic series of $D$ times $i\kappa$).
//! - `WideExponential` ($e^{-z^2} = e^{b^2 - a^2}(\cos 2ab - i\sin 2ab)$):
//!   for $|b^2 - a^2| < 2800$ as the square of $e^{(b^2 - a^2)/2}$, zero below
//!   $-2800$, and a value beyond the binary64 range with the signs of the
//!   cosine and the sine above $2800$.
//!
//! Each is a standalone `Kernel` dispatched out of line with hardware FMA when
//! available so `ExtremeComplexError` shares one compiled copy of each cold
//! tier instead of force-inlining them across all four functions. The proofs
//! are in `faddeeva_wide.md`.

use super::{
    Angle, Binary, Faddeeva, Gaussian, Kernel, Multiplier, PhaseTurns, Power, Tables, Wide,
};

/// 2800: beyond it $e^{-z^2}$ is zero or overflows every product of the
/// cold paths; below it $(b^2 - a^2)/2$ is inside the range of
/// `Power::reduce_sum`.
const LIMIT: f64 = 2800.0;

/// $2^{511}$: from it on, unless $a = b$, $|b^2 - a^2| \ge 2^{970}$.
const SQUARED: f64 = f64::from_bits(0x5fe0_0000_0000_0000);

/// The exponent of a value beyond the binary64 range.
const BEYOND: i64 = 5000;

impl Faddeeva {
    /// $2^{200}$ and its exponent: a component below $2^{-900}$ times
    /// $2^{200}$ lies in $[2^{-874}, 2^{-700})$.
    pub const LIFT: f64 = f64::from_bits(0x4c70_0000_0000_0000);
    pub const LIFT_EXPONENT: i64 = 200;
}

/// $w(a + ib)$ for finite $a, b \ge 0$ with $a = 0$ or $a \ge 2^{-900}$,
/// dispatched out of line with hardware FMA when available.
#[derive(Clone, Copy, Debug)]
pub struct WideFaddeeva;

impl Kernel for WideFaddeeva {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = [Wide; 2];

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(a: f64, b: f64, (): ()) -> [Wide; 2] {
        if a >= Faddeeva::HUGE || b >= Faddeeva::HUGE {
            asymptotic::<M>(a, b)
        } else if a >= Faddeeva::FADED && b < Faddeeva::TINY {
            let [kappa, kappa_low] = Tables::TWO_OVER_ROOT_PI;
            let half = (0.5 * kappa, 0.5 * kappa_low);
            let [real, imaginary] = Faddeeva::far::<M, false>(a, b * Faddeeva::LIFT);
            let [gaussian, _] = WideExponential::evaluate_cold(a, b, ());
            [
                Wide::new(M::double_product(half, real), -Faddeeva::LIFT_EXPONENT).plus(gaussian),
                Wide::new(M::double_product(half, imaginary), 0),
            ]
        } else {
            let ([re, im], _) = Faddeeva::quadrant_band::<M, false>(a, b, false);
            [Wide::new(re, 0), Wide::new(im, 0)]
        }
    }
}

/// $D(a + ib)$ for finite $a, b \ge 0$, each zero or at least $2^{-900}$,
/// dispatched out of line with hardware FMA when available.
#[derive(Clone, Copy, Debug)]
pub struct WideDawson;

impl Kernel for WideDawson {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = [Wide; 2];

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(a: f64, b: f64, (): ()) -> [Wide; 2] {
        if a < Faddeeva::HUGE && b < Faddeeva::HUGE && M::mul_add(b, b, -(a * a)) < 700.0 {
            let [re, im] = Faddeeva::dawson::<M, false>(a, b);
            [Wide::new(re, 0), Wide::new(im, 0)]
        } else {
            // -i (sqrt(pi)/2) (w - e^(-z^2)).
            let [real, imaginary] = WideFaddeeva::evaluate_cold(a, b, ());
            let [gaussian, gaussian_imaginary] = if b >= 0.5 {
                WideExponential::evaluate_cold(a, b, ())
            } else {
                [Wide::new((0.0, 0.0), 0); 2]
            };
            let half = Wide::new(Tables::FADDEEVA_HALF_ROOT_PI.into(), 0);
            [
                half.times::<M>(imaginary.plus(gaussian_imaginary.negated())),
                half.times::<M>(gaussian.plus(real.negated())),
            ]
        }
    }
}

/// $e^{-(a + ib)^2}$ for finite $a, b \ge 0$: $M^2(\cos 2ab, -\sin 2ab)$ with
/// $M = e^{(b^2 - a^2)/2}$ from the double word of $b^2 - a^2$, exact to its
/// rounding: $(b - a)(b + a)$ when $a/2 \le b \le 2a$, where $b - a$ is exact,
/// and the difference of the exact squares otherwise.
#[derive(Clone, Copy, Debug)]
pub struct WideExponential;

impl Kernel for WideExponential {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = [Wide; 2];

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(a: f64, b: f64, (): ()) -> [Wide; 2] {
        let (gap, gap_low) = if b - a == 0.0 {
            (0.0, 0.0)
        } else if a.max(b) >= SQUARED {
            (f64::INFINITY.copysign(b - a), 0.0)
        } else if b <= a + a && a <= b + b {
            let difference = b - a;
            let (sum, sum_error) = b.two_sum(a);
            let (product, product_error) = M::two_product(difference, sum);
            product.two_sum(M::mul_add(difference, sum_error, product_error))
        } else {
            let (diff, low) = f64::double_difference(M::two_product(b, b), M::two_product(a, a));
            diff.two_sum(low)
        };
        if gap <= -LIMIT {
            return [Wide::new((0.0, 0.0), 0); 2];
        }
        let [rot_re, rot_im] = if a == 0.0 || b == 0.0 {
            [Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0)]
        } else {
            let exponent = a.exponent() + b.exponent();
            if exponent < -960 {
                let phase = Wide::new((a, 0.0), 0).times::<M>(Wide::new((b, 0.0), 1));
                [Wide::new((1.0, 0.0), 0), phase.negated()]
            } else if exponent < 15 {
                let shift = (b.exponent() - a.exponent()) >> 1;
                let (high, low) = M::two_product(a.scale(shift + 1), b.scale(-shift));
                let [sine, cosine] = Angle::radians_sum::<M>(high, low).sine_cosine::<M>();
                [Wide::new(cosine, 0), Wide::new(sine, 0).negated()]
            } else {
                let [sine, cosine] = PhaseTurns::evaluate_cold(a, b, ());
                [Wide::new(cosine, 0), Wide::new(sine, 0).negated()]
            }
        };
        if gap < LIMIT {
            let power = Power::reduce_sum::<M>(0.5 * gap, 0.5 * gap_low);
            let half = Wide::new(
                Gaussian::product::<M>(
                    Power {
                        exponent: 0,
                        ..power
                    },
                    (1.0, 0.0),
                ),
                power.exponent,
            );
            let magnitude = half.times::<M>(half);
            [magnitude.times::<M>(rot_re), magnitude.times::<M>(rot_im)]
        } else {
            [rot_re.scale(BEYOND), rot_im.scale(BEYOND)]
        }
    }
}

/// $w(a + ib)$ for $|z| \ge 2^{20}$: $1/z = p - iq$ from the exact operands,
/// and the second term of the series from the binary64 values of $p^2$ and
/// $q^2$, at most $2^{-40}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn asymptotic<M: Multiplier>(a: f64, b: f64) -> [Wide; 2] {
    let [p, neg_q] = Wide::complex_reciprocal::<M>(Wide::new((a, 0.0), 0), Wide::new((b, 0.0), 0));
    let q = neg_q.negated();
    let (first, _) = p.pair(0);
    let (second, _) = q.pair(0);
    let (first_square, second_square) = (first * first, second * second);
    let [kappa, kappa_low] = Tables::TWO_OVER_ROOT_PI;
    let root = Wide::new((0.5 * kappa, 0.5 * kappa_low), 0);
    [
        root.times::<M>(q).times::<M>(Wide::new(
            (1.0, M::mul_add(1.5, first_square, -0.5 * second_square)),
            0,
        )),
        root.times::<M>(p).times::<M>(Wide::new(
            (1.0, M::mul_add(0.5, first_square, -1.5 * second_square)),
            0,
        )),
    ]
}
