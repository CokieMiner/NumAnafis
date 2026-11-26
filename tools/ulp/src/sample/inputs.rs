//! The input modes: how operand components are drawn.

use core::array;

use super::{Case, Native, Operands, Rng};

/// Generator of moderate values of the measured format, represented in binary64.
pub type Draw = fn(&mut Rng) -> f64;

/// Generator of one sample's operand components in binary64.
pub type Hard = fn(&mut Rng, Draw) -> Operands<f64>;

/// How operand components are drawn.
#[derive(Clone, Copy, Debug)]
pub enum Inputs {
    /// Bit patterns, special values, and the function's hard cases.
    Mixed,
    /// Uniformly random encodings: every binade equally likely.
    Bits,
    /// Components drawn from `Native::SPECIAL`.
    Special,
    /// The function's hard cases (cancellation, exact results).
    Hard,
    /// Uniform in an interval.
    Range(f64, f64),
    /// `Rng::power` with an exponent uniform in `[low, high)`.
    Exponents(i32, i32),
}

impl Inputs {
    /// Operand components for one sample; real operands use the first ones.
    pub fn operands<T: Native>(self, case: &Case, rng: &mut Rng) -> Operands<T> {
        let mode = match self {
            Self::Mixed => match rng.next() % 10 {
                0 => Self::Special,
                1..=3 if case.hard.is_some() => Self::Hard,
                _ => Self::Bits,
            },
            other @ (Self::Bits
            | Self::Special
            | Self::Hard
            | Self::Range(..)
            | Self::Exponents(..)) => other,
        };
        match mode {
            Self::Special => {
                // Mix special values with ordinary ones so each special value
                // meets finite operands too.
                array::from_fn(|_| {
                    if rng.next() & 1 == 0 {
                        rng.pick(&T::SPECIAL)
                    } else {
                        T::from_word(rng.next())
                    }
                })
            }
            Self::Hard => match case.hard {
                Some(hard) => hard(rng, |source| T::from_f64(source.power_in(-40, 40)).to_f64())
                    .map(T::from_f64),
                None => array::from_fn(|_| T::from_word(rng.next())),
            },
            Self::Range(low, high) => {
                array::from_fn(|_| T::from_f64(rng.unit().mul_add(high - low, low)))
            }
            Self::Exponents(low, high) => array::from_fn(|_| T::from_f64(rng.power_in(low, high))),
            Self::Bits | Self::Mixed => array::from_fn(|_| T::from_word(rng.next())),
        }
    }
}
