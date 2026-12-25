//! Logarithms $\ln x$, $\log_{2} x$, $\log_{10} x$, $\ln(1 + x)$, and
//! $\log_{b} x = \ln x/\ln b$.
//!
//! Each positive operand is reduced by `Reduction` (`log_reduction.rs`) into
//! $x = 2^k z$, $zv = 1 + r$ with $|r| < 2^{-7}$. Binary64 holds
//! $k \log_{b} 2 + \log_{b}(1/v)$ as one exact word plus a small one and adds
//! a degree-8 polynomial; $\ln(1 + x)$ reduces $1 + x$ and adds the error of
//! that sum, and $\log_{b} x$ divides two double-word natural logarithms.
//! Binary32 evaluates the same identities in binary64 with a degree-5
//! polynomial and rounds once to binary32. The proofs are in `log.md`, and
//! `log.py` generates the tables and certifies them with the constants, the
//! polynomials, and the error sums.

use super::{Kernel, Multiplier, Reduction};

/// The base of a logarithm kernel.
pub const NATURAL_LOGARITHM: usize = 0;
pub const BINARY_LOGARITHM: usize = 1;
pub const DECIMAL_LOGARITHM: usize = 2;

/// Logarithms of one native format.
pub trait Logarithm: Sized {
    /// $\ln x$: $-\infty$ at $\pm 0$, $+\infty$ at $+\infty$, NaN below zero.
    fn ln(self) -> Self;

    /// $\log_{2} x$, with the special values of `ln`.
    fn log2(self) -> Self;

    /// $\log_{10} x$, with the special values of `ln`.
    fn log10(self) -> Self;

    /// $\ln(1 + x)$, accurate near zero: keeps $\pm 0$, $-\infty$ at $-1$,
    /// $+\infty$ at $+\infty$, NaN below $-1$.
    fn ln_1p(self) -> Self;

    /// $\ln x/\ln b$; where either logarithm is infinite, NaN, or zero
    /// ($b = 1$), the IEEE quotient of the special values of `ln`.
    fn log(self, base: Self) -> Self;
}

/// Each function rounds the binary64 value of `log.md` once to binary32.
impl Logarithm for f32 {
    #[inline]
    fn ln(self) -> Self {
        Binary32Logarithm::<NATURAL_LOGARITHM>::evaluate(self, (), ())
    }

    #[inline]
    fn log2(self) -> Self {
        Binary32Logarithm::<BINARY_LOGARITHM>::evaluate(self, (), ())
    }

    #[inline]
    fn log10(self) -> Self {
        Binary32Logarithm::<DECIMAL_LOGARITHM>::evaluate(self, (), ())
    }

    #[inline]
    fn ln_1p(self) -> Self {
        Binary32Ln1p::evaluate(self, (), ())
    }

    #[inline]
    fn log(self, base: Self) -> Self {
        Binary32Log::evaluate(self, base, ())
    }
}

impl Logarithm for f64 {
    #[inline]
    fn ln(self) -> Self {
        Binary64Logarithm::<NATURAL_LOGARITHM>::evaluate(self, (), ())
    }

    #[inline]
    fn log2(self) -> Self {
        Binary64Logarithm::<BINARY_LOGARITHM>::evaluate(self, (), ())
    }

    #[inline]
    fn log10(self) -> Self {
        Binary64Logarithm::<DECIMAL_LOGARITHM>::evaluate(self, (), ())
    }

    #[inline]
    fn ln_1p(self) -> Self {
        Binary64Ln1p::evaluate(self, (), ())
    }

    #[inline]
    fn log(self, base: Self) -> Self {
        Binary64Log::evaluate(self, base, ())
    }
}

/// A binary64 logarithm of base $e$, 2, or 10, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Logarithm<const BASE: usize>;

impl<const BASE: usize> Kernel for Binary64Logarithm<BASE> {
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
        let word = x.to_bits();
        // Positive normal operands.
        if word.wrapping_sub(0x0010_0000_0000_0000) < 0x7fe0_0000_0000_0000 {
            let (high, tail) = Reduction::new::<M, BASE>(word).evaluate::<M, BASE>(-0.0);
            high + tail
        } else {
            ExtremeLogarithm::<BASE>::evaluate_cold(x, (), ())
        }
    }
}

/// Binary64 $\ln(1 + x)$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Ln1p;

impl Kernel for Binary64Ln1p {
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
        if x > -1.0 && x < f64::from_bits(0x7fc0_0000_0000_0000) {
            Reduction::ln_1p::<M>(x)
        } else {
            ExtremeLn1p::evaluate_cold(x, (), ())
        }
    }
}

/// Binary64 $\log_{b} x = \ln x/\ln b$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Log;

impl Kernel for Binary64Log {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, base: f64, (): ()) -> f64 {
        let word = x.to_bits();
        let base_word = base.to_bits();
        // Positive normal operands and a base other than 1.
        if word.wrapping_sub(0x0010_0000_0000_0000) < 0x7fe0_0000_0000_0000
            && base_word.wrapping_sub(0x0010_0000_0000_0000) < 0x7fe0_0000_0000_0000
            && base_word != 0x3ff0_0000_0000_0000
        {
            M::quotient(
                Reduction::new::<M, NATURAL_LOGARITHM>(word).evaluate::<M, NATURAL_LOGARITHM>(-0.0),
                Reduction::new::<M, NATURAL_LOGARITHM>(base_word)
                    .evaluate::<M, NATURAL_LOGARITHM>(-0.0),
            )
        } else {
            ExtremeLog::evaluate_cold(x, base, ())
        }
    }
}

/// A binary32 logarithm of base $e$, 2, or 10, evaluated in binary64 and
/// instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Logarithm<const BASE: usize>;

impl<const BASE: usize> Kernel for Binary32Logarithm<BASE> {
    type First = f32;
    type Second = ();
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds the binary64 value to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, (): (), (): ()) -> f32 {
        // Positive finite operands, normal in binary64.
        if x.to_bits().wrapping_sub(1) < 0x7f7f_ffff {
            Reduction::new32::<M, BASE>(f64::from(x).to_bits()).evaluate32::<M, BASE>() as f32
        } else {
            extreme32(x)
        }
    }
}

/// Binary32 $\ln(1 + x)$, evaluated in binary64 and instantiated per
/// `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Ln1p;

impl Kernel for Binary32Ln1p {
    type First = f32;
    type Second = ();
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds the binary64 value to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, (): (), (): ()) -> f32 {
        if x > -1.0 && x < f32::INFINITY {
            Reduction::ln_1p32::<M>(f64::from(x)) as f32
        } else if x.to_bits() == 0xbf80_0000 {
            f32::NEG_INFINITY
        } else if x.is_nan() {
            x + x
        } else if x > 0.0 {
            x
        } else {
            f32::NAN
        }
    }
}

/// Binary32 $\log_{b} x$: the binary64 quotient of the binary64 values of the
/// two natural logarithms, rounded once to binary32.
#[derive(Clone, Copy, Debug)]
struct Binary32Log;

impl Kernel for Binary32Log {
    type First = f32;
    type Second = f32;
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds the binary64 value to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, base: f32, (): ()) -> f32 {
        if x.to_bits().wrapping_sub(1) < 0x7f7f_ffff && base.to_bits().wrapping_sub(1) < 0x7f7f_ffff
        {
            let numerator = Reduction::new32::<M, NATURAL_LOGARITHM>(f64::from(x).to_bits())
                .evaluate32::<M, NATURAL_LOGARITHM>();
            let denominator = Reduction::new32::<M, NATURAL_LOGARITHM>(f64::from(base).to_bits())
                .evaluate32::<M, NATURAL_LOGARITHM>();
            (numerator / denominator) as f32
        } else {
            ExtremeLog::evaluate_cold(f64::from(x), f64::from(base), ()) as f32
        }
    }
}

/// $\ln(1 + x)$ for NaN, $x \le -1$, and $x \ge 2^{1021}$, where it is
/// $\ln x$ plus less than $2^{-1021}$.
#[derive(Clone, Copy, Debug)]
struct ExtremeLn1p;

impl Kernel for ExtremeLn1p {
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
        if x.is_nan() {
            x + x
        } else if x.to_bits() == 0xbff0_0000_0000_0000 {
            f64::NEG_INFINITY
        } else if x < -1.0 {
            f64::NAN
        } else {
            Binary64Logarithm::<NATURAL_LOGARITHM>::run::<M>(x, (), ())
        }
    }
}

/// $\log_{b} x$ where an operand is not positive normal or $b = 1$.
#[derive(Clone, Copy, Debug)]
struct ExtremeLog;

impl Kernel for ExtremeLog {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, base: f64, (): ()) -> f64 {
        if x > 0.0
            && x < f64::INFINITY
            && base > 0.0
            && base < f64::INFINITY
            && base.to_bits() != 0x3ff0_0000_0000_0000
        {
            M::quotient(
                Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(x))
                    .evaluate::<M, NATURAL_LOGARITHM>(-0.0),
                Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(base))
                    .evaluate::<M, NATURAL_LOGARITHM>(-0.0),
            )
        } else {
            Binary64Logarithm::<NATURAL_LOGARITHM>::run::<M>(x, (), ())
                / Binary64Logarithm::<NATURAL_LOGARITHM>::run::<M>(base, (), ())
        }
    }
}

/// NaN, zeros, negative and infinite operands, and subnormal operands.
#[derive(Clone, Copy, Debug)]
struct ExtremeLogarithm<const BASE: usize>;

impl<const BASE: usize> Kernel for ExtremeLogarithm<BASE> {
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
        if x.is_nan() {
            x + x
        } else if x == 0.0 {
            f64::NEG_INFINITY
        } else if x < 0.0 {
            f64::NAN
        } else if x == f64::INFINITY {
            x
        } else {
            let (high, tail) =
                Reduction::new::<M, BASE>(Reduction::word(x)).evaluate::<M, BASE>(-0.0);
            high + tail
        }
    }
}

/// Binary32 logarithms of NaN, zeros, negative and infinite operands.
#[cold]
#[inline(never)]
fn extreme32(x: f32) -> f32 {
    if x.is_nan() {
        x + x
    } else if x == 0.0 {
        f32::NEG_INFINITY
    } else if x < 0.0 {
        f32::NAN
    } else {
        x
    }
}
