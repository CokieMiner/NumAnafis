//! Complex exponentials $\beta^{a + ib} = \beta^a(\cos\theta + i\sin\theta)$,
//! $\theta = b\ln\beta$, for $\beta = e, 2, 10$.
//!
//! Binary64 keeps both factors unrounded: $\beta^a = 2^m T(1 + t)$ from the
//! reduction of `exp.rs`, with $T$ a table word, and $\sin\theta$ and
//! $\cos\theta$ as the unevaluated sums $h + l$ of `sine.rs` (the angle
//! $b\ln\beta$ is reduced by `reduction.rs` without forming it). Each component
//! is the exact product $Th$ plus $T(l + t(h + l))$, rounded once and scaled by
//! $2^m$. Binary32 multiplies the binary64 values of $\beta^a$, $\sin\theta$,
//! and $\cos\theta$ from the binary32 kernels and rounds once to binary32. The
//! proofs are in `complex.md`, and `complex.py` certifies the constants of the
//! cold path.

use crate::types::Complex;

use super::{
    Angle, BINARY_BASE, Binary, DECIMAL_BASE, Exponential, Kernel, Multiplier, NATURAL_BASE, Power,
    Tables,
};

/// The complex exponential of one native format.
pub trait ComplexExponential: Sized {
    /// $e^{a + ib} = e^a(\cos b + i\sin b)$, with $e^{\bar z} = \overline{e^z}$
    /// and the C11 Annex G (G.6.3.1) special values.
    fn exp(self) -> Self;

    /// $2^z = e^{z\ln 2}$, with the special values of $e^{z\ln 2}$.
    fn exp2(self) -> Self;

    /// $10^z = e^{z\ln 10}$, with the special values of $e^{z\ln 10}$.
    fn exp10(self) -> Self;
}

/// The binary64 values of $\beta^a$, $\sin\theta$, and $\cos\theta$
/// multiplied and rounded once to binary32; other operands narrow the binary64
/// result.
impl ComplexExponential for Complex<f32> {
    #[inline]
    fn exp(self) -> Self {
        Binary32ComplexExponential::<NATURAL_BASE>::evaluate(self, (), ())
    }

    #[inline]
    fn exp2(self) -> Self {
        Binary32ComplexExponential::<BINARY_BASE>::evaluate(self, (), ())
    }

    #[inline]
    fn exp10(self) -> Self {
        Binary32ComplexExponential::<DECIMAL_BASE>::evaluate(self, (), ())
    }
}

impl ComplexExponential for Complex<f64> {
    #[inline]
    fn exp(self) -> Self {
        Binary64ComplexExponential::<NATURAL_BASE>::evaluate(self, (), ())
    }

    #[inline]
    fn exp2(self) -> Self {
        Binary64ComplexExponential::<BINARY_BASE>::evaluate(self, (), ())
    }

    #[inline]
    fn exp10(self) -> Self {
        Binary64ComplexExponential::<DECIMAL_BASE>::evaluate(self, (), ())
    }
}

/// Binary64 $\beta^z$ for the base index `BASE` of `exp.rs`, instantiated per
/// `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexExponential<const BASE: u8>;

impl<const BASE: u8> Kernel for Binary64ComplexExponential<BASE> {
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
        // |a| below 708, 1022, or 307, so 2^m is normal, and finite |b| >= 2^-500.
        let limit = match BASE {
            NATURAL_BASE => 0x4086_2000_0000_0000,
            BINARY_BASE => 0x408f_f000_0000_0000,
            _ => 0x4073_3000_0000_0000,
        };
        if z.re.to_bits() & 0x7fff_ffff_ffff_ffff < limit
            && magnitude.wrapping_sub(0x20b0_0000_0000_0000) < 0x5f40_0000_0000_0000
        {
            let angle = Angle::reduce::<M, BASE>(z.im);
            let power = Power::reduce::<M, BASE>(z.re);
            let [sine, cosine] = power.product::<M, 2>(angle.sine_cosine::<M>());
            let scale = f64::from_bits(((power.exponent + 1023) << 52).cast_unsigned());
            Complex {
                re: cosine * scale,
                im: sine * scale,
            }
        } else {
            ExtremeComplexExponential::<BASE>::evaluate_cold(z, (), ())
        }
    }
}

/// Binary32 $\beta^z$ for the base index `BASE` of `exp.rs`, evaluated in
/// binary64 and instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexExponential<const BASE: u8>;

impl<const BASE: u8> Kernel for Binary32ComplexExponential<BASE> {
    type First = Complex<f32>;
    type Second = ();
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 product to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f32>, (): (), (): ()) -> Complex<f32> {
        let magnitude = z.im.to_bits() & 0x7fff_ffff;
        // |a| < 128 (256 for base 2) and finite nonzero b.
        let limit = if BASE == BINARY_BASE {
            0x4380_0000
        } else {
            0x4300_0000
        };
        if z.re.to_bits() & 0x7fff_ffff < limit && magnitude.wrapping_sub(1) < 0x7f7f_ffff {
            let (sin_b, cos_b) =
                Angle::reduce_binary32::<M, BASE>(f64::from(z.im)).sine_cosine_binary32::<M>();
            let exponential = Power::reduce_binary32::<M, BASE>(f64::from(z.re)).value::<M>();
            Complex {
                re: (exponential * cos_b) as f32,
                im: (exponential * sin_b) as f32,
            }
        } else {
            extreme_binary32::<BASE>(z)
        }
    }
}

/// Zero, infinite, and NaN components (C11 Annex G), $|a|$ beyond the fast
/// path, and $|b| < 2^{-500}$: the evaluation of `product`, scaled in two
/// exact factors.
#[derive(Clone, Copy, Debug)]
struct ExtremeComplexExponential<const BASE: u8>;

impl<const BASE: u8> Kernel for ExtremeComplexExponential<BASE> {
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
        if im == 0.0 {
            return Complex {
                re: match BASE {
                    NATURAL_BASE => Exponential::exp(re),
                    BINARY_BASE => Exponential::exp2(re),
                    _ => Exponential::exp10(re),
                },
                im,
            };
        }
        if !im.is_finite() {
            return if !re.is_infinite() {
                Complex {
                    re: f64::NAN,
                    im: f64::NAN,
                }
            } else if re < 0.0 {
                Complex {
                    re: 0.0,
                    im: 0.0_f64.copysign(im),
                }
            } else {
                Complex { re, im: f64::NAN }
            };
        }
        if re.is_nan() {
            return Complex { re, im: re };
        }
        let (pairs, shift) = Angle::cold::<M, BASE>(im);
        let [sine, cosine] = Power::cold_product::<M, BASE>(re, 0.0, pairs, [shift, 0]);
        Complex {
            re: cosine,
            im: sine,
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
fn extreme_binary32<const BASE: u8>(z: Complex<f32>) -> Complex<f32> {
    let wide = Binary64ComplexExponential::<BASE>::evaluate(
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

impl Power {
    /// $T(1 + t)(h + l)$ for each unevaluated sum $(h, l)$, rounded once: the
    /// exact product $Th$ plus $T(l + t\operatorname{RN}(h + l))$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn product<M: Multiplier, const N: usize>(self, pairs: [(f64, f64); N]) -> [f64; N] {
        let table = f64::from_bits(self.table);
        pairs.map(|(high, low)| {
            let (leading, error) = M::two_product(table, high);
            leading + M::mul_add(table, M::mul_add(self.tail, high + low, low), error)
        })
    }

    /// $\beta^{a + a_{l}}$ times the sine and cosine pairs for a non-NaN $a$,
    /// each rounded once and multiplied by $2^{m + s}$ for its exponent $s$
    /// with one more rounding (`Binary::scale`). Below $-760$, $-1100$, or
    /// $-330$ every component rounds to zero and above $1460$, $2100$, or
    /// $632$ every nonzero one overflows; above 1024 (512 for $\beta = 10$),
    /// $\beta^a = 2^{1024}\beta^{a - C}(1 + d)$ with $a - C$ exact and
    /// $(C, d)$ a row of `EXP_OVERFLOW`. The factor $1 + d + a_{l}$ (for base
    /// $e$; $a_{l} = 0$ otherwise) joins the tail in one rounding.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
    )]
    #[inline(always)]
    pub fn cold_product<M: Multiplier, const BASE: u8>(
        a: f64,
        a_low: f64,
        pairs: [(f64, f64); 2],
        shifts: [i64; 2],
    ) -> [f64; 2] {
        let [[natural, natural_tail], [decimal, decimal_tail]] = Tables::EXP_OVERFLOW;
        let (least, most, threshold, shift, tail) = match BASE {
            NATURAL_BASE => (-760.0, 1460.0, 1024.0, natural, natural_tail),
            BINARY_BASE => (-1100.0, 2100.0, 1024.0, 1024.0, 0.0),
            _ => (-330.0, 632.0, 512.0, decimal, decimal_tail),
        };
        let clamped = a.clamp(least, most);
        let shifted = clamped > threshold;
        // A clamped operand gives zeros or overflows, whatever its low word.
        let low = if (least..=most).contains(&a) {
            a_low
        } else {
            0.0
        };
        let mut power = Self::reduce::<M, BASE>(if shifted { clamped - shift } else { clamped });
        if shifted {
            power.exponent += 1024;
        }
        let factor = if shifted { tail } else { 0.0 } + low;
        power.tail += M::mul_add(power.tail, factor, factor);
        let [sine, cosine] = power.product::<M, 2>(pairs);
        let [sine_shift, cosine_shift] = shifts;
        [
            sine.scale(power.exponent + sine_shift),
            cosine.scale(power.exponent + cosine_shift),
        ]
    }
}

impl Angle {
    /// $\sin\theta$ and $\cos\theta$ of $\theta = b\ln\beta$ for a finite
    /// nonzero $b$, and the exponent of the sine: below $2^{-500}$,
    /// $\sin\theta = \theta$ and $\cos\theta = 1$ within $2^{-1000}$, and the
    /// sine is $2^{500}\theta$ ($2^{500}b$ exactly, or its product with the
    /// double word of $\ln\beta$) with exponent $-500$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
    )]
    #[inline(always)]
    pub fn cold<M: Multiplier, const BASE: u8>(b: f64) -> ([(f64, f64); 2], i64) {
        let magnitude = b.abs();
        if magnitude < f64::from_bits(0x20b0_0000_0000_0000) {
            let scaled = b * f64::from_bits(0x5f30_0000_0000_0000);
            let [binary, decimal] = Tables::EXP_LOGARITHMS;
            let sine = if BASE == NATURAL_BASE {
                (scaled, 0.0)
            } else {
                let logarithm = if BASE == BINARY_BASE { binary } else { decimal };
                M::scale_double(scaled, logarithm.into())
            };
            ([sine, (1.0, 0.0)], -500)
        } else {
            (Self::reduce::<M, BASE>(b).sine_cosine::<M>(), 0)
        }
    }
}
