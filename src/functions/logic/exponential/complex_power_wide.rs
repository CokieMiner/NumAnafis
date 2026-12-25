//! The cold path of the complex powers of `complex_power.rs`, in `Wide`
//! double words with exponents.
//!
//! The special values follow the complex `exp` of the exponent. Otherwise
//! $\lambda = \ln|z|$ and $\theta' = \arg z - q\pi$, with $q$ a multiple of
//! $1/4$, are formed within about $2^{-98}$; the half turns of $cq$ are exact,
//! and each component is $e^{A + e\ln 2}(h + l)$ through
//! `Power::cold_product`. Where the terms of the exponent exceed $2^{36}$, that
//! precision bounds a component only where it overflows or vanishes; elsewhere
//! `FixedPower` of `complex_power_fixed.rs` evaluates it. On an axis with a
//! real exponent the angle is the exact half turns of $cq$ and the bound is
//! relative. The proofs are in `complex_power_wide.md`, and `complex_power.py`
//! certifies the error sums.

use core::f64::consts::SQRT_2;

use crate::types::Complex;

use super::{
    Angle, Binary, ComplexExponential, ComplexLogarithm, FixedPower, Kernel, Multiplier,
    NATURAL_BASE, NATURAL_LOGARITHM, Power, Reduction, Rounding, SHIFT, Scaled, Tables, Wide,
};

/// $2^{-98}$, a bound on the error of the cold exponent against its terms,
/// and $2^{-98} \cdot 2^{36}$, the largest such bound it evaluates.
const MARGIN: f64 = f64::from_bits(0x39d0_0000_0000_0000);
const LIMIT: f64 = f64::from_bits(0x3c10_0000_0000_0000);

/// $2^{-900}$: from it on, $cq$ is reduced exactly in half turns.
const TINY: f64 = f64::from_bits(0x07b0_0000_0000_0000);

/// The zero angle.
const ZERO: Angle = Angle {
    index: 0,
    high: 0.0,
    low: 0.0,
};

/// The cold path of the complex power, in `Wide` double words with
/// exponents, dispatched out of line through `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
pub struct WidePower;

impl Kernel for WidePower {
    type First = (f64, f64);
    type Second = (f64, f64);
    type Third = ();
    type Output = Complex<f64>;

    /// Every operand the fast path of `complex_power.rs` leaves, for $y \ge +0$.
    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>((x, y): (f64, f64), (c, d): (f64, f64), (): ()) -> Complex<f64> {
        // IEEE 754 pow: x^0 = 1 and 1^y = 1, NaN included.
        if (c == 0.0 && d == 0.0 && (x.is_nan() || y.is_nan()))
            || (x.to_bits() == 0x3ff0_0000_0000_0000 && y == 0.0 && (c.is_nan() || d.is_nan()))
        {
            return Complex { re: 1.0, im: 0.0 };
        }
        if !(x.is_finite()
            && y.is_finite()
            && (x != 0.0 || y != 0.0)
            && c.is_finite()
            && d.is_finite())
        {
            // The exponential of w ln z, with 0 times an infinity taken as 0.
            let Complex {
                re: lambda,
                im: theta,
            } = ComplexLogarithm::ln(Complex { re: x, im: y });
            let product = |left: f64, right: f64| {
                if (left == 0.0 && right.is_infinite()) || (right == 0.0 && left.is_infinite()) {
                    left.signum() * right.signum() * 0.0
                } else {
                    left * right
                }
            };
            // A NaN part is the positive NaN, so the zero signs of exp are defined.
            let canonical = |value: f64| if value.is_nan() { f64::NAN } else { value };
            return ComplexExponential::exp(Complex {
                re: canonical(product(c, lambda) - product(d, theta)),
                im: canonical(product(c, theta) + product(d, lambda)),
            });
        }
        let along = x.abs();
        let (quarters, rest) = if y == 0.0 || x == 0.0 {
            // arg z = q pi with 4q = 0, 2, or 4.
            let quarters = if x == 0.0 {
                2
            } else if x < 0.0 {
                4
            } else {
                0
            };
            if d == 0.0 {
                let (logarithm, logarithm_low) =
                    Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(along.max(y)))
                        .extended::<M>(-0.0);
                return axis::<M>(c, Wide::new((logarithm, logarithm_low), 0), quarters);
            }
            (quarters, Wide::new((0.0, 0.0), 0))
        } else {
            offset::<M>(along, y, x < 0.0)
        };
        general::<M>(c, d, logarithm::<M>(x, y), quarters, rest).unwrap_or_else(|| {
            FixedPower::exponential::<M>(&[((x, 0.0), (y, 0.0), 0, &[(c, d)])], &[])
        })
    }
}

/// $z^c$ on an axis with $\ln|z| = \lambda$ and $\arg z = q\pi$, $4q$ =
/// `quarters`: $e^{c\lambda}$ times $\cos \pi cq$ and $\sin \pi cq$ of the
/// exact half turns of $|c|q$, the sine negated for negative $c$; below
/// $|c| = 2^{-900}$ the sine is $2^{200}\pi|c|q$ at exponent $-200$ and the
/// cosine 1.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn axis<M: Multiplier>(c: f64, lambda: Wide, quarters: u8) -> Complex<f64> {
    let magnitude = c.abs();
    let ([positive, cosine], shift) = if magnitude < TINY && quarters != 0 && c != 0.0 {
        // sin(pi c q) = pi c q and cos(pi c q) = 1 within 2^-1800.
        let scaled = magnitude * f64::from_bits(0x4c70_0000_0000_0000);
        let half_turn = if quarters == 4 {
            Tables::PI
        } else {
            Tables::HALF_PI
        };
        (
            [M::scale_double(scaled, half_turn.into()), (1.0, 0.0)],
            -200,
        )
    } else {
        (
            quarter_turns::<M>(magnitude, quarters).sine_cosine::<M>(),
            0,
        )
    };
    let sine = if c.is_sign_negative() {
        (-positive.0, -positive.1)
    } else {
        positive
    };
    let (a, a_low) = Wide::new((c, 0.0), 0).times::<M>(lambda).pair(0);
    let [im, re] = Power::cold_product::<M, NATURAL_BASE>(a, a_low, [sine, cosine], [shift, 0]);
    Complex {
        re: re.copysign(cosine.0),
        im: im.copysign(sine.0),
    }
}

/// $z^w$ for $\ln z = \lambda + i(q\pi + \theta')$ in `Wide`, $4q$ =
/// `quarters`: $A$ and $B' = B - \pi cq$ within $2^{-98}$ of their terms,
/// with $cq$ in exact half turns from $|cq| = 2^{-900}$ on ($B' = B$ below).
/// `None` where the terms of $B'$ exceed $2^{36}$, or those of $A$ do and it
/// is not certainly beyond the clamp of `Power::cold_product`.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn general<M: Multiplier>(
    c: f64,
    d: f64,
    lambda: Wide,
    quarters: u8,
    rest: Wide,
) -> Option<Complex<f64>> {
    let (cw, dw) = (Wide::new((c, 0.0), 0), Wide::new((d, 0.0), 0));
    let turns = 0.25 * f64::from(quarters);
    let theta = Wide::new(Tables::PI.into(), 0)
        .times::<M>(Wide::new((turns, 0.0), 0))
        .plus(rest);
    let real = cw.times::<M>(lambda).plus(dw.times::<M>(theta).negated());
    let split = c.abs() * turns >= TINY;
    let offset = if split { rest } else { theta };
    let imaginary = cw.times::<M>(offset).plus(dw.times::<M>(lambda));
    let (c_margin, d_margin) = (c.abs() * MARGIN, d.abs() * MARGIN);
    let modulus = lambda.round().abs();
    let real_margin = M::mul_add(d_margin, theta.round(), c_margin * modulus);
    let imaginary_margin = M::mul_add(d_margin, modulus, c_margin * offset.round().abs());
    let a = real.round();
    if imaginary_margin > LIMIT
        || (real_margin > LIMIT && a - real_margin <= 1460.0 && a + real_margin >= -760.0)
    {
        return None;
    }
    let unsigned = if split {
        quarter_turns::<M>(c.abs(), quarters)
    } else {
        ZERO
    };
    let half = if c.is_sign_negative() {
        Angle {
            index: (128 - unsigned.index) & 127,
            high: -unsigned.high,
            low: -unsigned.low,
        }
    } else {
        unsigned
    };
    let [sine, cosine] = if imaginary.high() != 0.0 && imaginary.exponent() < -500 {
        // Below 2^-500, cos B' = 1 within 2^-1000 and sin B' = B':
        // sin(H + B') = sin H + cos H B' and cos(H + B') = cos H - sin H B'.
        let [sine_pair, cosine_pair] = half.sine_cosine::<M>();
        let (sine, cosine) = (Wide::new(sine_pair, 0), Wide::new(cosine_pair, 0));
        [
            sine.plus(cosine.times::<M>(imaginary)),
            cosine.plus(sine.times::<M>(imaginary).negated()),
        ]
    } else {
        let (b, b_low) = imaginary.pair(0);
        let other = if b.abs() < f64::from_bits(0x4110_0000_0000_0000) {
            Angle::radians_sum::<M>(b, b_low)
        } else {
            let large = Angle::large::<NATURAL_BASE>(b);
            shifted::<M>(large, large.index, b_low, 0.0)
        };
        let [sine_pair, cosine_pair] =
            shifted::<M>(half, half.index + other.index, other.high, other.low).sine_cosine::<M>();
        [Wide::new(sine_pair, 0), Wide::new(cosine_pair, 0)]
    };
    Some(Complex {
        re: exponential::<M>(real, cosine),
        im: exponential::<M>(real, sine),
    })
}

/// $e^{A}F$ for `Wide` values $A$ and $F = 2^{e}(h + l)$, as
/// $e^{A + e\ln 2}(h + l)$ through `Power::cold_product`, so that its clamp
/// of the exponent to $[-760, 1460]$ acts on the component; a zero $F$ gives
/// $+0$, and a nonzero one the sign of $F$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn exponential<M: Multiplier>(real: Wide, factor: Wide) -> f64 {
    let exponent = factor.exponent();
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "The exponent of a `Wide` value formed here is below 2^13 in magnitude"
    )]
    let count = exponent as f64;
    let (a, a_low) = real
        .plus(Wide::new((count, 0.0), 0).times::<M>(Wide::new(Tables::LN_2.into(), 0)))
        .pair(0);
    let pair = factor.pair(-exponent);
    let [value, _] = Power::cold_product::<M, NATURAL_BASE>(a, a_low, [pair, pair], [0, 0]);
    value.copysign(pair.0)
}

/// The angle $\pi mq$ for $m \ge 2^{-900}$, $4q$ = `quarters` in
/// $\lbrace 0, \dots, 4\rbrace$, exact: the half turns of $mq$, with
/// $3m/4 = m - m/4$ as the difference of two angles.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn quarter_turns<M: Multiplier>(magnitude: f64, quarters: u8) -> Angle {
    match quarters {
        0 => ZERO,
        3 => {
            let whole = half_turn_angle::<M>(magnitude);
            let quarter = half_turn_angle::<M>(0.25 * magnitude);
            shifted::<M>(
                whole,
                whole.index + 128 - quarter.index,
                -quarter.high,
                -quarter.low,
            )
        }
        _ => half_turn_angle::<M>(magnitude * 0.25 * f64::from(quarters)),
    }
}

/// The angle $\pi x$ of $x \ge 2^{-960}$ in half turns, exact: reduced
/// modulo 2 from $2^{45}$, and zero for the even integers from $2^{53}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn half_turn_angle<M: Multiplier>(x: f64) -> Angle {
    if x >= f64::from_bits(0x4340_0000_0000_0000) {
        return ZERO;
    }
    let reduced = if x >= f64::from_bits(0x42c0_0000_0000_0000) {
        M::mul_add(-2.0, Rounding::trunc(x * 0.5), x)
    } else {
        x
    };
    Angle::half_turns::<M>(reduced)
}

/// The angle at table index `index` (modulo 128) with $y + h + h_{l}$ in
/// place of $y$, for $|y + h + h_{l}| \le \pi/64 + 2^{-13}$: one step of
/// $\pi/64$ where the sum leaves $[-\pi/128, \pi/128]$, then `TwoSum`.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn shifted<M: Multiplier>(angle: Angle, index: usize, high: f64, low: f64) -> Angle {
    let (sum, error) = angle.high.two_sum(high);
    let rest = error + (angle.low + low);
    let [spacing, spacing_low] = Tables::REDUCTION_SPACING;
    let (step, next) = if sum > 0.5 * spacing {
        (1.0, index + 1)
    } else if sum < -0.5 * spacing {
        (-1.0, index + 127)
    } else {
        (0.0, index)
    };
    // Sterbenz: sum - spacing is exact where the step is taken.
    let (reduced, reduced_low) =
        M::mul_add(-step, spacing, sum).two_sum(M::mul_add(-step, spacing_low, rest));
    Angle {
        index: next & 127,
        high: reduced,
        low: reduced_low,
    }
}

/// $\lambda = \ln|z|$ for finite nonzero $z$ in `Wide`:
/// $2\operatorname{atanh}(D/(2 + D))$ with $D = |z|^2 - 1$ exact where
/// $|z|^2 \in [0.71, 1.41]$, and otherwise
/// $(2h + k)\ln 2 + 2\operatorname{atanh}((m - 1)/(m + 1))$ for
/// $|z|^2 = 2^{2h + k}m$, $m \in [1/\sqrt 2, \sqrt 2)$; halved.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn logarithm<M: Multiplier>(x: f64, y: f64) -> Wide {
    let one = Wide::new((1.0, 0.0), 0);
    let exact = Scaled::sum([
        Scaled::product(x, x),
        Scaled::product(y, y),
        Scaled::float(-1.0),
    ]);
    let difference = exact.round();
    let modulus = if (-0.29..=0.41).contains(&difference) {
        let d = exact.to_wide();
        series::<M>(d.over::<M>(Wide::new((2.0, 0.0), 0).plus(d)), 20, false)
    } else {
        let half = x.abs().max(y.abs()).exponent();
        let (norm, norm_low) = M::sum_of_squares(x.scale(-half), y.scale(-half));
        let binade = norm.exponent();
        let step = binade + i64::from(norm.scale(-binade) >= SQRT_2);
        let m = Wide::new((norm, norm_low), -step);
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "|2h + k| < 2^12 converts exactly"
        )]
        let count = (2 * half + step) as f64;
        series::<M>(m.plus(one.negated()).over::<M>(m.plus(one)), 20, false)
            .plus(Wide::new((count, 0.0), 0).times::<M>(Wide::new(Tables::LN_2.into(), 0)))
    };
    modulus.scale(-1)
}

/// $\arg z = q\pi + \theta'$ for positive $|x|$ and $y$, as $4q$ and $\theta'$
/// in `Wide`, $|\theta'| \le \pi/8$: for the ratio $t$ of the smaller
/// magnitude $n$ by the larger $d$, $\Theta = \arctan t$ up to $0.4142$ and
/// $\pi/4 - \arctan((d - n)/(d + n))$ above, mirrored to $\pi/2 - \Theta$
/// when $y > |x|$ and to $\pi - \Theta$ when $x < 0$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn offset<M: Multiplier>(along: f64, y: f64, negative: bool) -> (u8, Wide) {
    let steep = y > along;
    let (smaller, larger) = if steep {
        (Wide::new((along, 0.0), 0), Wide::new((y, 0.0), 0))
    } else {
        (Wide::new((y, 0.0), 0), Wide::new((along, 0.0), 0))
    };
    let t = smaller.over::<M>(larger);
    let (quarter, arc) = if t.round() > 0.4142 {
        let ratio = larger
            .plus(smaller.negated())
            .over::<M>(larger.plus(smaller));
        (1, arctangent::<M>(ratio).negated())
    } else {
        (0, arctangent::<M>(t))
    };
    // The mirrors keep the sign of theta' where steep == negative.
    let base = if negative && !steep {
        4
    } else if steep {
        2
    } else {
        0
    };
    if steep == negative {
        (base + quarter, arc)
    } else {
        (base - quarter, arc.negated())
    }
}

/// $\arctan t$ for $0 \le t \le 1$ in `Wide`: $\arctan c$ for $c = i/64$
/// nearest $t$ plus the series of $\arctan s$, $s = (t - c)/(1 + ct)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn arctangent<M: Multiplier>(t: Wide) -> Wide {
    let shifted = M::mul_add(64.0, t.round(), SHIFT);
    let index = usize::try_from(shifted.to_bits() & 127)
        .unwrap_or(0)
        .min(64);
    let angle = Tables::ARCTANGENT_TABLE
        .get(index)
        .and_then(|words| words.first())
        .copied()
        .unwrap_or_default();
    let nearest = Wide::new((shifted - SHIFT, 0.0), -6);
    let s = t
        .plus(nearest.negated())
        .over::<M>(Wide::new((1.0, 0.0), 0).plus(t.times::<M>(nearest)));
    series::<M>(s, 8, true).plus(Wide::new(angle.into(), 0))
}

/// $\sum_{k < n} (\pm 1)^k s^{2k + 1}/(2k + 1)$ in `Wide` by Horner's rule in
/// $s^2$: alternating when `alternating` (the series of $\arctan s$), and
/// doubled otherwise (the series of $2\operatorname{atanh} s$).
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn series<M: Multiplier>(s: Wide, terms: i64, alternating: bool) -> Wide {
    let square = s.times::<M>(s);
    let step = if alternating {
        square.negated()
    } else {
        square
    };
    let mut sum = Wide::new((0.0, 0.0), 0);
    for k in (0..terms).rev() {
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "2k + 1 < 64 converts exactly"
        )]
        let odd = (2 * k + 1) as f64;
        sum = Wide::new((1.0, 0.0), 0)
            .over::<M>(Wide::new((odd, 0.0), 0))
            .plus(step.times::<M>(sum));
    }
    let product = s.times::<M>(sum);
    if alternating {
        product
    } else {
        product.scale(1)
    }
}
