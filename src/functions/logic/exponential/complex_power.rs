//! Complex powers $z^w = e^{w\ln z}$ with the principal logarithm.
//!
//! With $\ln z = \lambda + i\theta$ and $w = c + id$, the exponent is
//! $A + iB$ with $A = c\lambda - d\theta$ and $B = c\theta + d\lambda$, and
//! $z^w = e^{A}(\cos B + i\sin B)$. An absolute error $\eta$ in the exponent
//! moves each component by about $\eta|z^w|$, so the bound is mixed: half an
//! ULP plus a fraction of an ULP of $S = |z^w|$.
//!
//! Binary64 evaluates in the upper half plane and conjugates. The fast path
//! forms $\lambda$ (`Reduction::extended_sum` of the double word of $|z|^2$)
//! and $\theta$ (`Bearing::extended`) as double words within about $2^{-68}$,
//! the exponent as double words, and the exponential of `complex.rs` from
//! `Power::reduce_sum` and `Angle::radians_sum`; on an axis with a real
//! exponent it reduces $\pi cq$ exactly in half turns and the bound is
//! relative. Every other operand takes the `Wide` cold path of
//! `complex_power_wide.rs`, and where the terms of the exponent exceed
//! $2^{36}$ the fixed-point path of `complex_power_fixed.rs`. Binary32
//! evaluates in binary64 with single words off the axes and narrows the
//! binary64 result elsewhere. The proofs are in `complex_power.md`,
//! `complex_power_wide.md`, and `complex_power_fixed.md`; `complex_power.py`
//! and `complex_power_fixed.py` certify the error sums.

use crate::types::Complex;

use super::{
    Angle, Bearing, Binary, Kernel, Multiplier, NATURAL_LOGARITHM, Power, Reduction, Tables,
    WidePower,
};

/// The word of $2^{-500}$, and the span of words from it to $2^{500}$.
const MINIMUM: u64 = 0x20b0_0000_0000_0000;
const WINDOW: u64 = 0x3e80_0000_0000_0000;

/// $2^{-30}$: closer to 1, $|z|^2 - 1$ needs its exact low part.
const CLOSE: f64 = f64::from_bits(0x3e10_0000_0000_0000);

/// Complex powers of one native format.
pub trait ComplexPower: Sized {
    /// $z^w = e^{w\ln z}$ with the principal logarithm. $w = 0$ and $z = 1$
    /// give 1 for every other operand, NaN included; the other special values
    /// are those of the complex `exp` at $w\ln z$, formed from the special
    /// values of the complex `ln` with a product of an exact zero and an
    /// infinity taken as zero. On an axis with $d = \pm 0$ the components are
    /// $|z|^c\cos \pi cq$ and $|z|^c\sin \pi cq$ with the zeros of the real
    /// `cos_pi` and `sin_pi`; other zero components are $+0$, and
    /// $\bar z^{\bar w} = \overline{z^w}$.
    fn pow(self, exponent: Self) -> Self;
}

impl ComplexPower for Complex<f32> {
    #[inline]
    fn pow(self, exponent: Self) -> Self {
        Binary32ComplexPower::evaluate(self, exponent, ())
    }
}

impl ComplexPower for Complex<f64> {
    #[inline]
    fn pow(self, exponent: Self) -> Self {
        Binary64ComplexPower::evaluate(self, exponent, ())
    }
}

/// Binary64 $z^w$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexPower;

impl Kernel for Binary64ComplexPower {
    type First = Complex<f64>;
    type Second = Complex<f64>;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(base: Complex<f64>, power: Complex<f64>, (): ()) -> Complex<f64> {
        // z^w = conj(conj(z)^conj(w)): evaluate with y >= +0.
        let sign = base.im.to_bits() & 0x8000_0000_0000_0000;
        let (x, y) = (base.re, base.im.abs());
        let (c, d) = (power.re, f64::from_bits(power.im.to_bits() ^ sign));
        let Complex { re, im } =
            fast::<M>(x, y, c, d).unwrap_or_else(|| WidePower::complete(x, y, c, d));
        Complex {
            re,
            im: f64::from_bits(im.to_bits() ^ sign),
        }
    }
}

/// Binary32 $z^w$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexPower;

impl Kernel for Binary32ComplexPower {
    type First = Complex<f32>;
    type Second = Complex<f32>;
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(base: Complex<f32>, power: Complex<f32>, (): ()) -> Complex<f32> {
        fast32::<M>(base, power).unwrap_or_else(|| narrowed(base, power))
    }
}

/// $z^w$ for $y \ge +0$ where the larger magnitude of $x$, $y$ is in
/// $[2^{-500}, 2^{500})$, the smaller is zero or at least $2^{-500}$, and
/// $|x| \ne y$: on an axis with $d = \pm 0$ through `half_turns`; elsewhere
/// while
/// $(|c| + |d|)(|\lambda| + 1/8) < 128$, $|A| < 700$, and $|z|^2$ is
/// $2^{-30}$ away from 1 or has exact squares; `None` otherwise.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn fast<M: Multiplier>(x: f64, y: f64, c: f64, d: f64) -> Option<Complex<f64>> {
    let (along, across) = (x.to_bits() << 1 >> 1, y.to_bits());
    let larger = f64::from_bits(along.max(across));
    let smaller = f64::from_bits(along.min(across));
    // Off the diagonals, where arg z is an odd multiple of pi/4.
    if !(larger.to_bits().wrapping_sub(MINIMUM) < WINDOW
        && (smaller == 0.0 || smaller.to_bits() >= MINIMUM)
        && along != across)
    {
        return None;
    }
    let (logarithm, angle) = if smaller == 0.0 {
        // On an axis the angle is q pi with q = 0, 1/2, or 1.
        let logarithm =
            Reduction::new::<M, NATURAL_LOGARITHM>(larger.to_bits()).extended::<M>(-0.0);
        let (turns, angle) = if x == 0.0 {
            (0.5, Tables::HALF_PI)
        } else if x < 0.0 {
            (1.0, Tables::PI)
        } else {
            (0.0, [0.0, 0.0])
        };
        if d == 0.0 {
            return half_turns::<M>(logarithm, c, turns);
        }
        (logarithm, angle.into())
    } else {
        // ln(x^2 + y^2)/2 from the double word of the exact squares.
        let (first, first_error) = M::two_product(larger, larger);
        let (second, second_error) = M::two_product(smaller, smaller);
        // Fast2Sum: first >= second.
        let sum = first + second;
        let sum_error = (first - sum) + second;
        if !((sum - 1.0).abs() >= CLOSE
            || (sum_error == 0.0 && first_error == 0.0 && second_error == 0.0))
        {
            return None;
        }
        let (high, low) = Reduction::new::<M, NATURAL_LOGARITHM>(sum.to_bits())
            .extended_sum::<M>(sum_error + (first_error + second_error));
        ((0.5 * high, 0.5 * low), Bearing::extended::<M>(y, x))
    };
    if !(0.0..128.0).contains(&((c.abs() + d.abs()) * (logarithm.0.abs() + 0.125))) {
        return None;
    }
    let real = f64::double_sum(M::scale_double(c, logarithm), M::scale_double(-d, angle));
    if !(-700.0..700.0).contains(&real.0) {
        return None;
    }
    let imaginary = f64::double_sum(M::scale_double(c, angle), M::scale_double(d, logarithm));
    let pairs = Angle::radians_sum::<M>(imaginary.0, imaginary.1).sine_cosine::<M>();
    Some(Power::reduce_sum::<M>(real.0, real.1).rotate::<M>(pairs))
}

/// $z^c$ on an axis with $\ln|z| = \lambda$ and $\arg z = q\pi$:
/// $e^{c\lambda}$ times $\cos \pi cq$ and $\sin \pi cq$ from the exact
/// half-turn reduction of $|cq|$, the sine negated for negative $cq$, while
/// $|c| < 2^{64}$, $cq$ is zero or at least $2^{-960}$ and below $2^{45}$ in
/// magnitude, and $|c\lambda| < 700$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn half_turns<M: Multiplier>(
    (logarithm, logarithm_low): (f64, f64),
    c: f64,
    turns: f64,
) -> Option<Complex<f64>> {
    // c q is exact where q = 0, c = 0, or |c q| >= 2^-960, and |c| < 2^64 keeps
    // the `Dekker` split of c finite.
    let angle = c * turns;
    let magnitude = angle.abs();
    if !(c.abs() < f64::from_bits(0x43f0_0000_0000_0000)
        && (turns == 0.0
            || c == 0.0
            || magnitude.to_bits().wrapping_sub(0x03f0_0000_0000_0000) < 0x3ed0_0000_0000_0000))
    {
        return None;
    }
    let (product, error) = M::two_product(c, logarithm);
    if !(-700.0..700.0).contains(&product) {
        return None;
    }
    let [positive, cosine] = Angle::half_turns::<M>(magnitude).sine_cosine::<M>();
    let sine = if angle.is_sign_negative() {
        (-positive.0, -positive.1)
    } else {
        positive
    };
    Some(
        Power::reduce_sum::<M>(product, M::mul_add(c, logarithm_low, error))
            .rotate::<M>([sine, cosine]),
    )
}

impl Power {
    /// $2^m T(1 + t)$ times the sine and cosine pairs, scaled by $2^m$ for
    /// $|m| \le 1010$; each component takes the sign of its pair's high word,
    /// so a zero pair gives a zero of its sign.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn rotate<M: Multiplier>(self, pairs: [(f64, f64); 2]) -> Complex<f64> {
        let [(sine, _), (cosine, _)] = pairs;
        let [im, re] = self.product::<M, 2>(pairs);
        let scale = f64::from_bits(((self.exponent + 1023) << 52).cast_unsigned());
        Complex {
            re: (re * scale).copysign(cosine),
            im: (im * scale).copysign(sine),
        }
    }
}

/// Binary32 $z^w$ off the axes and diagonals with finite operands, in binary64 single
/// words: $\lambda$ from the exact squares, $\theta$ of `Bearing::inside`, the
/// exponent rounded per operation, and the binary32 exponential and rotation
/// in binary64, while $(|c| + |d|)(|\lambda| + \theta) < 512$ and
/// $-128 < A < 88$, so that $|z^w|$ stays in the binary32 range.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Narrowing rounds each binary64 product to nearest binary32"
)]
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn fast32<M: Multiplier>(base: Complex<f32>, power: Complex<f32>) -> Option<Complex<f32>> {
    // Both components finite and nonzero, off the diagonals.
    let (along, across) = (base.re.to_bits() << 1, base.im.to_bits() << 1);
    if !(along.wrapping_sub(2) < 0xff00_0000 - 2
        && across.wrapping_sub(2) < 0xff00_0000 - 2
        && along != across)
    {
        return None;
    }
    let sign = base.im.to_bits() & 0x8000_0000;
    let (x, y) = (f64::from(base.re), f64::from(base.im.abs()));
    let (c, d) = (
        f64::from(power.re),
        f64::from(f32::from_bits(power.im.to_bits() ^ sign)),
    );
    // The squares are exact, and Fast2Sum gives their sum exactly.
    let (larger, smaller) = if x.abs() >= y { (x, y) } else { (y, x) };
    let first = larger * larger;
    let second = smaller * smaller;
    let sum = first + second;
    let error = (first - sum) + second;
    let difference = sum - 1.0;
    let modulus = if difference.abs() < 0.5 {
        // Sterbenz: sum - 1 is exact.
        Reduction::ln_1p::<M>(difference + error)
    } else {
        let (high, tail) = Reduction::new::<M, NATURAL_LOGARITHM>(sum.to_bits())
            .evaluate::<M, NATURAL_LOGARITHM>(-0.0);
        high + tail
    };
    let logarithm = 0.5 * modulus;
    // Widened binary32 magnitudes lie in [2^-149, 2^128).
    let (high, low) = Bearing::inside::<M, false, false>(y, 0.0, x, 0.0);
    let angle = high + low;
    if !(0.0..512.0).contains(&((c.abs() + d.abs()) * (logarithm.abs() + angle))) {
        return None;
    }
    let real = M::mul_add(c, logarithm, -(d * angle));
    if !(-128.0..88.0).contains(&real) {
        return None;
    }
    let imaginary = M::mul_add(c, angle, d * logarithm);
    let (sine, cosine) = Angle::radians::<M>(imaginary).sine_cosine_binary32::<M>();
    let magnitude = Power::exponential32::<M>(real);
    Some(Complex {
        re: (magnitude * cosine) as f32,
        im: f32::from_bits(((magnitude * sine) as f32).to_bits() ^ sign),
    })
}

/// The binary64 power of the widened operands, narrowed: the binary64
/// kernel on an axis, and its cold path elsewhere, whose exact quarter turns
/// keep the exact zeros on the diagonals and the components where $|z^w|$
/// leaves the binary32 range.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Narrowing rounds each binary64 component to nearest binary32"
)]
#[cold]
#[inline(never)]
fn narrowed(base: Complex<f32>, power: Complex<f32>) -> Complex<f32> {
    let wide = if base.re == 0.0 || base.im == 0.0 {
        Binary64ComplexPower::evaluate(
            Complex {
                re: f64::from(base.re),
                im: f64::from(base.im),
            },
            Complex {
                re: f64::from(power.re),
                im: f64::from(power.im),
            },
            (),
        )
    } else {
        let sign = base.im.to_bits() & 0x8000_0000;
        let d = f32::from_bits(power.im.to_bits() ^ sign);
        let Complex { re, im } = WidePower::complete(
            f64::from(base.re),
            f64::from(base.im.abs()),
            f64::from(power.re),
            f64::from(d),
        );
        Complex {
            re,
            im: if sign == 0 { im } else { -im },
        }
    };
    Complex {
        re: wide.re as f32,
        im: wide.im as f32,
    }
}
