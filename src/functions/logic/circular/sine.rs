//! Sine and cosine, and the functions built on them: tangent, cotangent,
//! secant, cosecant, the unnormalized sinc, and $\sin(\pi x)$ and $\cos(\pi x)$.
//!
//! After $x = k\pi/64 + y$ (`reduction.rs`), $\sin x = S\cos y + C\sin y$ with
//! $S = \sin(k\pi/64)$ and $C = \cos(k\pi/64)$ as double words from one table
//! (cosine shifts $k$ by 32). Binary64 forms $S + Cy$ exactly and adds
//! $S(\cos y - 1) + C(\sin y - y)$ from polynomials in $y^2$; quotients divide
//! with a remainder correction. Binary32 evaluates shorter polynomials in
//! binary64 and narrows once. Proofs: `sine.md`; certificate: `sine.py`.

use super::{
    Angle, Binary, Binary32HalfTurns, Binary64HalfTurns, Kernel, Multiplier, NATURAL_BASE, Tables,
};

/// The function a circular kernel evaluates.
const SINE: u8 = 0;
const COSINE: u8 = 1;
const TANGENT: u8 = 2;
const COTANGENT: u8 = 3;
const SECANT: u8 = 4;
const COSECANT: u8 = 5;
const SINC: u8 = 6;

/// Circular functions of one native format, for arguments in radians.
pub trait Circular: Sized {
    /// $\sin x$; NaN for infinite $x$.
    fn sin(self) -> Self;

    /// $\cos x$; NaN for infinite $x$.
    fn cos(self) -> Self;

    /// $(\sin x, \cos x)$ from one reduction.
    fn sin_cos(self) -> (Self, Self);

    /// $\tan x = \sin x/\cos x$.
    fn tan(self) -> Self;

    /// $\cot x = \cos x/\sin x$; $\pm\infty$ at $\pm 0$.
    fn cot(self) -> Self;

    /// $\sec x = 1/\cos x$.
    fn sec(self) -> Self;

    /// $\csc x = 1/\sin x$; $\pm\infty$ at $\pm 0$.
    fn csc(self) -> Self;

    /// $\sin(\pi x)$: $+0$ at positive integers and $-0$ at negative ones.
    fn sin_pi(self) -> Self;

    /// $\cos(\pi x)$: $+0$ at half-integers.
    fn cos_pi(self) -> Self;

    /// $\sin x/x$, with the limits 1 at zero and $+0$ at infinities.
    fn sinc(self) -> Self;
}

/// Each function rounds the binary64 value of `sine.md` once to binary32.
impl Circular for f32 {
    #[inline]
    fn sin(self) -> Self {
        Binary32Circular::<SINE>::evaluate(self, (), ())
    }

    #[inline]
    fn cos(self) -> Self {
        Binary32Circular::<COSINE>::evaluate(self, (), ())
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        Binary32SineCosine::evaluate(self, (), ())
    }

    #[inline]
    fn tan(self) -> Self {
        Binary32Circular::<TANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn cot(self) -> Self {
        Binary32Circular::<COTANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn sec(self) -> Self {
        Binary32Circular::<SECANT>::evaluate(self, (), ())
    }

    #[inline]
    fn csc(self) -> Self {
        Binary32Circular::<COSECANT>::evaluate(self, (), ())
    }

    #[inline]
    fn sin_pi(self) -> Self {
        Binary32HalfTurns::<false>::evaluate(self, (), ())
    }

    #[inline]
    fn cos_pi(self) -> Self {
        Binary32HalfTurns::<true>::evaluate(self, (), ())
    }

    #[inline]
    fn sinc(self) -> Self {
        Binary32Circular::<SINC>::evaluate(self, (), ())
    }
}

impl Circular for f64 {
    #[inline]
    fn sin(self) -> Self {
        Binary64Circular::<SINE>::evaluate(self, (), ())
    }

    #[inline]
    fn cos(self) -> Self {
        Binary64Circular::<COSINE>::evaluate(self, (), ())
    }

    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        Binary64SineCosine::evaluate(self, (), ())
    }

    #[inline]
    fn tan(self) -> Self {
        Binary64Circular::<TANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn cot(self) -> Self {
        Binary64Circular::<COTANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn sec(self) -> Self {
        Binary64Circular::<SECANT>::evaluate(self, (), ())
    }

    #[inline]
    fn csc(self) -> Self {
        Binary64Circular::<COSECANT>::evaluate(self, (), ())
    }

    #[inline]
    fn sin_pi(self) -> Self {
        Binary64HalfTurns::<false>::evaluate(self, (), ())
    }

    #[inline]
    fn cos_pi(self) -> Self {
        Binary64HalfTurns::<true>::evaluate(self, (), ())
    }

    #[inline]
    fn sinc(self) -> Self {
        Binary64Circular::<SINC>::evaluate(self, (), ())
    }
}

/// A binary64 circular function, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Circular<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64Circular<FUNCTION> {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        // 2^-500 <= |x| < 2^18, then finite |x| >= 2^18 (sinc: below 2^512).
        let magnitude = x.to_bits() & 0x7fff_ffff_ffff_ffff;
        if magnitude.wrapping_sub(0x20b0_0000_0000_0000) < 0x2060_0000_0000_0000 {
            circular::<M, FUNCTION>(x, Angle::radians::<M>(x))
        } else if magnitude.wrapping_sub(0x4110_0000_0000_0000)
            < if FUNCTION == SINC {
                0x1ee0_0000_0000_0000
            } else {
                0x3ee0_0000_0000_0000
            }
        {
            circular::<M, FUNCTION>(x, Angle::large::<NATURAL_BASE>(x))
        } else {
            extreme_circular::<FUNCTION>(x)
        }
    }
}

/// Binary64 sine and cosine sharing one reduction.
#[derive(Clone, Copy, Debug)]
struct Binary64SineCosine;

impl Kernel for Binary64SineCosine {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = (f64, f64);

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> (f64, f64) {
        let magnitude = x.to_bits() & 0x7fff_ffff_ffff_ffff;
        let angle = if magnitude.wrapping_sub(0x20b0_0000_0000_0000) < 0x2060_0000_0000_0000 {
            Angle::radians::<M>(x)
        } else if magnitude.wrapping_sub(0x4110_0000_0000_0000) < 0x3ee0_0000_0000_0000 {
            Angle::large::<NATURAL_BASE>(x)
        } else {
            return if x.is_finite() {
                (x, 1.0)
            } else {
                (f64::NAN, f64::NAN)
            };
        };
        let [(sine, sine_low), (cosine, cosine_low)] = angle.sine_cosine::<M>();
        (sine + sine_low, cosine + cosine_low)
    }
}

/// A binary32 circular function, evaluated in binary64 and instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Circular<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32Circular<FUNCTION> {
    type First = f32;
    type Second = ();
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, (): (), (): ()) -> f32 {
        // 0 < |x| < 2^18, then finite |x| >= 2^18.
        let magnitude = x.to_bits() & 0x7fff_ffff;
        let wide = f64::from(x);
        let angle = if magnitude.wrapping_sub(1) < 0x487f_ffff {
            Angle::radians_binary32::<M>(wide)
        } else if magnitude.wrapping_sub(0x4880_0000) < 0x3700_0000 {
            Angle::large::<NATURAL_BASE>(wide)
        } else {
            return extreme_binary32::<FUNCTION>(x);
        };
        let (sine, cosine) = angle.sine_cosine_binary32::<M>();
        let value = match FUNCTION {
            SINE => sine,
            COSINE => cosine,
            TANGENT => sine / cosine,
            COTANGENT => cosine / sine,
            SECANT => 1.0 / cosine,
            COSECANT => 1.0 / sine,
            _ => sine / wide,
        };
        value as f32
    }
}

/// Binary32 sine and cosine sharing one reduction.
#[derive(Clone, Copy, Debug)]
struct Binary32SineCosine;

impl Kernel for Binary32SineCosine {
    type First = f32;
    type Second = ();
    type Third = ();
    type Output = (f32, f32);

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, (): (), (): ()) -> (f32, f32) {
        let magnitude = x.to_bits() & 0x7fff_ffff;
        let angle = if magnitude.wrapping_sub(1) < 0x487f_ffff {
            Angle::radians_binary32::<M>(f64::from(x))
        } else if magnitude.wrapping_sub(0x4880_0000) < 0x3700_0000 {
            Angle::large::<NATURAL_BASE>(f64::from(x))
        } else {
            return (extreme_binary32::<SINE>(x), extreme_binary32::<COSINE>(x));
        };
        let (sine, cosine) = angle.sine_cosine_binary32::<M>();
        (sine as f32, cosine as f32)
    }
}

/// Nonfinite operands give NaN (sinc: $+0$); the sinc of $|x| \ge 2^{512}$
/// divides by $2^{-512} x$; below $2^{-500}$ the first term of each series
/// rounds to the result.
#[cold]
#[inline(never)]
fn extreme_circular<const FUNCTION: u8>(x: f64) -> f64 {
    if !x.is_finite() {
        return if FUNCTION == SINC && x.is_infinite() {
            0.0
        } else {
            f64::NAN
        };
    }
    if FUNCTION == SINC && x.abs() >= f64::from_bits(0x5ff0_0000_0000_0000) {
        return ExtremeSinc::evaluate_cold(x, (), ());
    }
    match FUNCTION {
        SINE | TANGENT => x,
        COSINE | SECANT | SINC => 1.0,
        _ => 1.0 / x,
    }
}

/// Out-of-line $\operatorname{sinc} x = (\sin x/(2^{-512}x))2^{-512}$ for
/// finite $|x| \ge 2^{512}$ so the divisor splits without overflow.
#[derive(Clone, Copy, Debug)]
struct ExtremeSinc;

impl Kernel for ExtremeSinc {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        let angle = Angle::large::<NATURAL_BASE>(x);
        let sine = angle.component::<M>(0);
        let scale = f64::from_bits(0x1ff0_0000_0000_0000);
        M::quotient(sine, (x * scale, 0.0)) * scale
    }
}

/// Zeros and nonfinite operands.
#[cold]
#[inline(never)]
fn extreme_binary32<const FUNCTION: u8>(x: f32) -> f32 {
    if !x.is_finite() {
        return if FUNCTION == SINC && x.is_infinite() {
            0.0
        } else {
            f32::NAN
        };
    }
    match FUNCTION {
        SINE | TANGENT => x,
        COSINE | SECANT | SINC => 1.0,
        _ => 1.0 / x,
    }
}

/// The binary64 function `FUNCTION` of $x = k\pi/64 + y$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn circular<M: Multiplier, const FUNCTION: u8>(x: f64, angle: Angle) -> f64 {
    match FUNCTION {
        SINE | COSINE => {
            let (high, low) = angle.component::<M>(if FUNCTION == SINE { 0 } else { 32 });
            high + low
        }
        TANGENT | COTANGENT => {
            let idx = (angle.index + if FUNCTION == COTANGENT { 32 } else { 0 }) & 63;
            // Symmetric split around pi/4: |tan| <= 1 on {0..=16, 48..=63},
            // reciprocal on {17..=47}, preserving bit-exact odd parity.
            let recip = idx.wrapping_sub(17) < 31;
            let shifted = if recip { (idx + 32) & 63 } else { idx };
            let flip = shifted >= 48;
            let neg_out = (flip ^ recip) ^ (FUNCTION == COTANGENT);
            let row_idx = if flip { 64 - shifted } else { shifted };
            let flip_sign = u64::from(flip) << 63;
            let yh = f64::from_bits(angle.high.to_bits() ^ flip_sign);
            let yl = f64::from_bits(angle.low.to_bits() ^ flip_sign);
            let [t0h, t0l, t1h, t1l, c2, c3, c4, c5, c6, c7, c8, c9, c10] =
                Tables::TAN_TABLE.get(row_idx).copied().unwrap_or([0.0; 13]);
            let (prod, prod_err) = M::two_product(t1h, yh);
            // Fast2Sum: t0h = 0 at row 0, otherwise |t0h| > 1.99 |t1h yh|.
            let sum = t0h + prod;
            let sum_err = (t0h - sum) + prod;
            let y2 = yh * yh;
            let y4 = y2 * y2;
            let p01 = M::mul_add(c3, yh, c2);
            let p23 = M::mul_add(c5, yh, c4);
            let p45 = M::mul_add(c7, yh, c6);
            let p67 = M::mul_add(c9, yh, c8);
            let poly = M::mul_add(
                M::mul_add(M::mul_add(c10, y2, p67), y2, p45),
                y4,
                M::mul_add(p23, y2, p01),
            );
            let low_lin = (sum_err + prod_err) + (t0l + M::mul_add(t1h, yl, t1l * yh));
            let low = M::mul_add(y2, poly, low_lin);
            let value = if recip {
                let (divisor, divisor_low) = sum.fast_two_sum(low);
                let inverse = 1.0 / divisor;
                let remainder = M::mul_add(
                    -inverse,
                    divisor_low,
                    M::exact_mul_add(-inverse, divisor, 1.0),
                );
                M::mul_add(remainder, inverse, inverse)
            } else {
                sum + low
            };
            f64::from_bits(value.to_bits() ^ (u64::from(neg_out) << 63))
        }
        SECANT | COSECANT => {
            let (high, low) = angle.component::<M>(if FUNCTION == SECANT { 32 } else { 0 });
            let (divisor, divisor_low) = high.fast_two_sum(low);
            let inverse = 1.0 / divisor;
            let remainder = M::mul_add(
                -inverse,
                divisor_low,
                M::exact_mul_add(-inverse, divisor, 1.0),
            );
            M::mul_add(remainder, inverse, inverse)
        }
        _ => {
            let (high, low) = angle.component::<M>(0);
            let (numerator, numerator_low) = high.fast_two_sum(low);
            let inverse = 1.0 / x;
            let estimate = numerator * inverse;
            let remainder = M::exact_mul_add(-estimate, x, numerator) + numerator_low;
            M::mul_add(remainder, inverse, estimate)
        }
    }
}

impl Angle {
    /// $\sin((k + \text{offset})\pi/64 + y)$ as the unevaluated sum of
    /// `rotate_from` (`offset = 0` for sine, `32` for cosine).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn component<M: Multiplier>(self, offset: usize) -> (f64, f64) {
        let index = self.index + offset;
        let sine = Tables::SINE_TABLE
            .get(index & 127)
            .copied()
            .unwrap_or_default();
        let cosine = Tables::SINE_TABLE
            .get((index + 32) & 127)
            .copied()
            .unwrap_or_default();
        rotate_from::<M>(sine, cosine, self, series::<M>(self.high))
    }

    /// $\sin x$ and $\cos x$ of $x = k\pi/64 + y$ as the unevaluated sums of
    /// `rotate_from` from one pair of table loads (using
    /// $\sin((k + 64)\pi/64) = -\sin(k\pi/64)$), each within `sine.md`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn sine_cosine<M: Multiplier>(self) -> [(f64, f64); 2] {
        let series = series::<M>(self.high);
        let [sh, sl] = Tables::SINE_TABLE
            .get(self.index & 127)
            .copied()
            .unwrap_or_default();
        let cosine = Tables::SINE_TABLE
            .get((self.index + 32) & 127)
            .copied()
            .unwrap_or_default();
        [
            rotate_from::<M>([sh, sl], cosine, self, series),
            rotate_from::<M>(cosine, [-sh, -sl], self, series),
        ]
    }

    /// Binary64 $(\sin x, \cos x)$ of a binary32 angle $x = k\pi/64 + y$:
    /// $S\cos y + C\sin y$ and $C\cos y - S\sin y$ with the high table words.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn sine_cosine_binary32<M: Multiplier>(self) -> (f64, f64) {
        let y = self.high;
        let square = y * y;
        let [odd0, odd1] = Tables::SINE_ODD32;
        let [even0, even1] = Tables::SINE_EVEN32;
        let sine_y = M::mul_add(y * square, M::mul_add(odd1, square, odd0), y);
        let cosine_y = M::mul_add(square, M::mul_add(even1, square, even0), 1.0);
        let [sine, _] = Tables::SINE_TABLE
            .get(self.index & 127)
            .copied()
            .unwrap_or_default();
        let [cosine, _] = Tables::SINE_TABLE
            .get((self.index + 32) & 127)
            .copied()
            .unwrap_or_default();
        (
            M::mul_add(sine, cosine_y, cosine * sine_y),
            M::mul_add(cosine, cosine_y, -(sine * sine_y)),
        )
    }
}

/// $S\cos y + C\sin y$ as an unevaluated sum from the table double words of
/// $S$ and $C$: the exact double word of $S + C y$ on the high words, and the
/// rounded correction from the low words, $S(\cos y - 1)$, and $C(\sin y - y)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn rotate_from<M: Multiplier>(
    [sine, sine_low]: [f64; 2],
    [cosine, cosine_low]: [f64; 2],
    angle: Angle,
    series: [f64; 3],
) -> (f64, f64) {
    let [square, odd, even] = series;
    let (product, product_error) = M::two_product(cosine, angle.high);
    // Fast2Sum: |S| > |C y| unless S = 0.
    let sum = sine + product;
    let sum_error = (sine - sum) + product;
    let low = (sum_error + product_error)
        + (sine_low + M::mul_add(cosine, angle.low, cosine_low * angle.high));
    (
        sum,
        M::mul_add(square, M::mul_add(sine, even, product * odd), low),
    )
}

/// $[t, P(t), Q(t)]$ for $t = y^2$ of the high word $y$, with
/// $\sin y \approx y + y^3 P$ and $\cos y \approx 1 + y^2 Q$ (`sine.py`).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn series<M: Multiplier>(high: f64) -> [f64; 3] {
    let square = high * high;
    let [odd0, odd1, odd2] = Tables::SINE_ODD;
    let [even0, even1, even2, even3] = Tables::SINE_EVEN;
    [
        square,
        M::mul_add(M::mul_add(odd2, square, odd1), square, odd0),
        M::mul_add(
            M::mul_add(M::mul_add(even3, square, even2), square, even1),
            square,
            even0,
        ),
    ]
}
