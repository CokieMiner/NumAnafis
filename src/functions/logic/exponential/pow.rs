//! Powers $x^y = e^{y \ln x}$.
//!
//! Binary64 forms $\ln x$ as a double word from the reduction of
//! `log_reduction.rs` (`Reduction::extended`), multiplies it by $y$ into an
//! unevaluated sum $E + E_{l}$ with an exact high product, and evaluates the
//! exponential of `exp.rs` at that sum (`Power::exponential_wide`). Binary32
//! evaluates the binary64 natural logarithm via `Reduction::new32` and
//! `Reduction::evaluate`, multiplies by $y$, and evaluates
//! `Power::exponential32`. The proofs are in `pow.md`, and `pow.py` certifies
//! the polynomial of the double-word logarithm and the error sums.

use super::{Kernel, Multiplier, NATURAL_LOGARITHM, Power, Reduction, Rounding};

/// Powers of one native format.
pub trait Exponentiation: Sized {
    /// $x^y$ with the special values of IEEE 754-2019 `pow`: $x^{\pm 0} = 1$
    /// and $1^y = 1$ for every operand, NaN included; a negative finite $x$
    /// has a power only for an integer $y$, negative when $y$ is odd.
    fn pow(self, exponent: Self) -> Self;
}

/// The binary64 value of `pow.md`, rounded once to binary32.
impl Exponentiation for f32 {
    #[inline]
    fn pow(self, exponent: Self) -> Self {
        Binary32Exponentiation::evaluate(self, exponent, ())
    }
}

impl Exponentiation for f64 {
    #[inline]
    fn pow(self, exponent: Self) -> Self {
        Binary64Exponentiation::evaluate(self, exponent, ())
    }
}

/// Binary64 $x^y$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Exponentiation;

impl Kernel for Binary64Exponentiation {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, (): ()) -> f64 {
        let word = x.to_bits();
        // Positive normal x and 2^-65 <= |y| < 2^63.
        if word.wrapping_sub(0x0010_0000_0000_0000) < 0x7fe0_0000_0000_0000
            && (y.to_bits() & 0x7fff_ffff_ffff_ffff).wrapping_sub(0x3be0_0000_0000_0000)
                < 0x43e0_0000_0000_0000 - 0x3be0_0000_0000_0000
        {
            let (logarithm, logarithm_low) =
                Reduction::new::<M, NATURAL_LOGARITHM>(word).extended::<M>(-0.0);
            let (exponent, exponent_low) = M::scale_double(y, (logarithm, logarithm_low));
            Power::exponential_wide::<M>(exponent, exponent_low)
        } else {
            ExtremePow::evaluate_cold(x, y, ())
        }
    }
}

/// Binary32 $x^y$, evaluated in binary64 and instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Exponentiation;

impl Kernel for Binary32Exponentiation {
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
    fn run<M: Multiplier>(x: f32, y: f32, (): ()) -> f32 {
        // Positive finite x, normal in binary64, and finite nonzero y.
        if x.to_bits().wrapping_sub(1) < 0x7f7f_ffff
            && (y.to_bits() & 0x7fff_ffff).wrapping_sub(1) < 0x7f7f_ffff
        {
            let (log_h, log_l) = Reduction::new32::<M, NATURAL_LOGARITHM>(f64::from(x).to_bits())
                .evaluate::<M, NATURAL_LOGARITHM>(-0.0);
            let exponent = f64::from(y) * (log_h + log_l);
            // Beyond 128 the power overflows binary32 or rounds to zero.
            if exponent.to_bits() & 0x7fff_ffff_ffff_ffff < 0x4060_0000_0000_0000 {
                Power::exponential32::<M>(exponent) as f32
            } else if exponent > 0.0 {
                f32::INFINITY
            } else {
                0.0
            }
        } else {
            ExtremePow::evaluate_cold(f64::from(x), f64::from(y), ()) as f32
        }
    }
}

/// The special values of IEEE 754-2019 `pow`, negative and subnormal $x$,
/// and $|y|$ outside $[2^{-65}, 2^{63})$.
#[derive(Clone, Copy, Debug)]
struct ExtremePow;

impl Kernel for ExtremePow {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, (): ()) -> f64 {
        if y == 0.0 || x.to_bits() == 0x3ff0_0000_0000_0000 {
            return 1.0;
        }
        if x.is_nan() || y.is_nan() {
            return x + y;
        }
        let magnitude = x.abs();
        if y.is_infinite() {
            return if magnitude.to_bits() == 0x3ff0_0000_0000_0000 {
                1.0
            } else if (magnitude < 1.0) == (y < 0.0) {
                f64::INFINITY
            } else {
                0.0
            };
        }
        // An integer y is odd when y/2 is not an integer; from 2^53 every y is even.
        let integer = Rounding::fract(y) == 0.0;
        let odd = integer && Rounding::fract(0.5 * y) != 0.0;
        if magnitude == 0.0 || magnitude == f64::INFINITY {
            let power = if (magnitude == 0.0) == (y < 0.0) {
                f64::INFINITY
            } else {
                0.0
            };
            return if odd { power.copysign(x) } else { power };
        }
        if x < 0.0 {
            if !integer {
                return f64::NAN;
            }
            let power = Binary64Exponentiation::evaluate(magnitude, y, ());
            return if odd { -power } else { power };
        }
        let size = y.abs();
        if size < f64::from_bits(0x3be0_0000_0000_0000) {
            // |y ln x| < 2^-55: the power rounds to 1.
            1.0
        } else if size >= f64::from_bits(0x43e0_0000_0000_0000) {
            // |y ln x| >= 2^10: the power overflows or rounds to zero.
            if (x > 1.0) == (y > 0.0) {
                f64::INFINITY
            } else {
                0.0
            }
        } else {
            let (logarithm, logarithm_low) =
                Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(x)).extended::<M>(-0.0);
            let (exponent, exponent_low) = M::scale_double(y, (logarithm, logarithm_low));
            Power::exponential_wide::<M>(exponent, exponent_low)
        }
    }
}
