//! The complex exponential minus one, $e^z - 1$ for $z = a + ib$:
//! $(e^a - 1)\cos b - 2\sin^2(b/2)$ and $e^a\sin b$.
//!
//! The real part cancels on the curve $e^a\cos b = 1$, which passes through
//! zero, so its bound is mixed: half an ULP of the result plus a fraction of
//! an ULP of $S = |(e^a - 1)\cos b| + 2\sin^2(b/2)$. Binary64 forms $e^a - 1$
//! (`exp.rs`), $\sin b$, and $\cos b$ (`sine.rs`) as unevaluated sums,
//! $2\sin^2(b/2)$ as the double word $\sin^2 b/(1 + \cos b)$ for $\cos b > 0$
//! and $1 - \cos b$ otherwise, and their difference with exact high words;
//! the imaginary part is that of $e^z$ (`complex.rs`). Binary32 evaluates the
//! same formulas in binary64 and rounds once to binary32. The proofs are in
//! `minus_one.md`, and `minus_one.py` certifies the error sums.

use crate::types::Complex;

use super::{
    Angle, Binary, ComplexExponential, Exponential, Kernel, MINUS_ONE_BASE, Multiplier,
    NATURAL_BASE, Power, Scaled,
};

/// The complex $e^z - 1$ of one native format.
pub trait ComplexExponentialMinusOne: Sized {
    /// $e^z - 1$, with $e^{\bar z} - 1 = \overline{e^z - 1}$, the special
    /// values of $e^z$ (G.6.3.1) less one in the real part, and the real
    /// `exp_m1` on the real axis.
    fn exp_m1(self) -> Self;
}

/// The binary64 values of $e^a$, $e^a - 1$, $\sin b$, and $\cos b$ combined
/// and rounded once to binary32; other operands narrow the binary64 result.
impl ComplexExponentialMinusOne for Complex<f32> {
    #[inline]
    fn exp_m1(self) -> Self {
        Binary32ComplexExponentialMinusOne::evaluate(self, (), ())
    }
}

impl ComplexExponentialMinusOne for Complex<f64> {
    #[inline]
    fn exp_m1(self) -> Self {
        Binary64ComplexExponentialMinusOne::evaluate(self, (), ())
    }
}

/// Binary64 $e^z - 1$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexExponentialMinusOne;

impl Kernel for Binary64ComplexExponentialMinusOne {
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
        let magnitude = z.im.to_bits() & 0x7fff_ffff_ffff_ffff;
        // |a| < 690, the range of `Power::minus_one`, and finite |b| >= 2^-500,
        // as for e^z.
        if z.re.to_bits() & 0x7fff_ffff_ffff_ffff < 0x4085_9000_0000_0000
            && magnitude.wrapping_sub(0x20b0_0000_0000_0000) < 0x5f40_0000_0000_0000
        {
            let [sine, cosine, (versine, versine_low)] =
                Angle::reduce::<M, NATURAL_BASE>(z.im).sine_cosine_versine::<M>();
            let (power, minus_one) = Power::minus_one::<M>(z.re);
            let [imaginary] = power.product::<M, 1>([sine]);
            let scale = f64::from_bits(((power.exponent + 1023) << 52).cast_unsigned());
            let (product, low) = M::double_product(minus_one, cosine);
            let (sum, sum_error) = product.two_sum(-versine);
            Complex {
                re: sum + ((sum_error + low) - versine_low),
                im: imaginary * scale,
            }
        } else {
            extreme(z)
        }
    }
}

/// Binary32 $e^z - 1$, evaluated in binary64 and instantiated per
/// `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexExponentialMinusOne;

impl Kernel for Binary32ComplexExponentialMinusOne {
    type First = Complex<f32>;
    type Second = ();
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 component to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f32>, (): (), (): ()) -> Complex<f32> {
        let magnitude = z.im.to_bits() & 0x7fff_ffff;
        // |a| < 128 and finite nonzero b.
        if z.re.to_bits() & 0x7fff_ffff < 0x4300_0000 && magnitude.wrapping_sub(1) < 0x7f7f_ffff {
            let (sine, cosine, versine) =
                Angle::reduce_binary32::<M, NATURAL_BASE>(f64::from(z.im))
                    .sine_cosine_versine_binary32::<M>();
            let power = Power::reduce_binary32::<M, MINUS_ONE_BASE>(f64::from(z.re));
            let scale = power.scale();
            let minus_one = M::mul_add(scale, power.tail, scale - 1.0);
            Complex {
                re: M::mul_add(minus_one, cosine, -versine) as f32,
                im: (M::mul_add(scale, power.tail, scale) * sine) as f32,
            }
        } else {
            extreme_binary32(z)
        }
    }
}

/// Zero, infinite, and NaN components, $|a| \ge 690$, and $|b| < 2^{-500}$.
/// On the real axis, the real `exp_m1`. For $0 < |b| < 2^{-500}$ and
/// $|a| < 708$ the real part is the real `exp_m1` from $|a| \ge 2^{-450}$
/// and $a - b^2/2$ rounded once below. Every other operand gives $e^z$ with
/// one subtracted from its real part.
#[cold]
#[inline(never)]
fn extreme(z: Complex<f64>) -> Complex<f64> {
    let Complex { re, im } = z;
    if im == 0.0 {
        return Complex {
            re: Exponential::exp_m1(re),
            im,
        };
    }
    let exponential = ComplexExponential::exp(z);
    let magnitude = re.abs();
    let real = if im.abs() < f64::from_bits(0x20b0_0000_0000_0000) && magnitude < 708.0 {
        if magnitude >= f64::from_bits(0x23d0_0000_0000_0000) {
            Exponential::exp_m1(re)
        } else {
            // RN(b^2/2 - a), negated: -0 at a = b^2/2, where the value is -b^4/12 + ...
            -Scaled::product(im, im)
                .scale(-1)
                .add(Scaled::float(-re))
                .round()
        }
    } else {
        exponential.re - 1.0
    };
    Complex {
        re: real,
        im: exponential.im,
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
fn extreme_binary32(z: Complex<f32>) -> Complex<f32> {
    let wide = Binary64ComplexExponentialMinusOne::evaluate(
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
