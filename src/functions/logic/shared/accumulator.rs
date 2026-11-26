//! Exact signed sum of products of finite binary64 values over the entire
//! binary64 exponent range, held in two's complement on the grid $2^{-2148}$.
//!
//! The proof is in `accumulator.md`.

use core::iter::repeat;

use super::Scaled;

/// Words of an `Accumulator`. A product of two finite binary64 values is a
/// multiple of $2^{-2148}$ below $2^{2048}$, so a sum of fewer than $2^{20}$
/// such products times at most 4 stays below $2^{2070}$, and with its sign it
/// fits $4219 < 66 \cdot 64$ bits.
const WORDS: usize = 66;

/// The exponent of the least bit of an `Accumulator`.
const UNIT: i64 = -2148;

/// A signed sum of products of finite binary64 values, held exactly: an
/// integer multiple of $2^{-2148}$ in two's complement over `WORDS` words.
#[derive(Clone, Copy, Debug)]
pub struct Accumulator {
    words: [u64; WORDS],
}

impl Accumulator {
    /// Zero.
    pub const fn new() -> Self {
        Self { words: [0; WORDS] }
    }

    /// Adds $2^{k}xy$ exactly, for finite $x$ and $y$ and $0 \le k \le 2$.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Each part keeps one 64-bit word of the shifted product"
    )]
    pub fn add(&mut self, x: f64, y: f64, doubling: i64) {
        let (x_significand, x_exponent) = Scaled::decode(x);
        let (y_significand, y_exponent) = Scaled::decode(y);
        let product = u128::from(x_significand) * u128::from(y_significand);
        let exponent = x_exponent + y_exponent + doubling;
        // A product below the unit has a subnormal factor, whose decoded
        // significand carries as many trailing zeros as the deficit.
        let (aligned, offset) = if exponent < UNIT {
            (product >> (UNIT - exponent), 0)
        } else {
            (product, (exponent - UNIT).cast_unsigned())
        };
        let shift = offset & 63;
        let low = aligned << shift;
        let parts = [
            low as u64,
            (low >> 64) as u64,
            ((aligned >> 64) >> (64 - shift)) as u64,
        ];
        let negative = (x.to_bits() ^ y.to_bits()) >> 63 != 0;
        let mut carry = false;
        let skipped = usize::try_from(offset >> 6).unwrap_or(WORDS);
        for (position, (word, part)) in self
            .words
            .iter_mut()
            .skip(skipped)
            .zip(parts.into_iter().chain(repeat(0)))
            .enumerate()
        {
            if position >= 3 && !carry {
                break;
            }
            let (value, first, second) = if negative {
                let (difference, first) = word.overflowing_sub(part);
                let (value, second) = difference.overflowing_sub(u64::from(carry));
                (value, first, second)
            } else {
                let (sum, first) = word.overflowing_add(part);
                let (value, second) = sum.overflowing_add(u64::from(carry));
                (value, first, second)
            };
            *word = value;
            carry = first || second;
        }
    }

    /// The exponent $e$ with $2^e \le |S| < 2^{e + 1}$, or `None` for zero.
    pub fn exponent(&self) -> Option<i64> {
        let (_, words) = self.magnitude();
        top(&words).map(|position| position + UNIT)
    }

    /// The double word $(h, l)$ of $2^{n}S$: $h = \operatorname{RN}(2^{n}S)$,
    /// also to a subnormal value or zero, and $h + l$ within
    /// $2^{-120}|2^{n}S|$ of $2^{n}S$ when $h$ is normal; zero gives
    /// $(+0, +0)$. The caller keeps $2^{n}|S|$ below the overflow threshold.
    pub fn pair(&self, shift: i64) -> (f64, f64) {
        let (negative, words) = self.magnitude();
        let Some(position) = top(&words) else {
            return (0.0, 0.0);
        };
        // The 124 bits from `position` down, and whether any bit below them
        // is set.
        let base = (position - 123).max(0).cast_unsigned();
        let (index, offset) = (usize::try_from(base >> 6).unwrap_or(0), base & 63);
        let word = |at: usize| u128::from(words.get(at).copied().unwrap_or(0));
        let window = ((word(index) | word(index + 1) << 64) >> offset)
            | if offset == 0 {
                0
            } else {
                word(index + 2) << (128 - offset)
            };
        let sticky = words.iter().take(index).any(|value| *value != 0)
            || words
                .get(index)
                .is_some_and(|value| value & ((1 << offset) - 1) != 0);
        let grid = base.cast_signed() + UNIT + shift;
        let high = Scaled::from_parts(negative, window, grid, sticky).round();
        if high == 0.0 || high.is_infinite() {
            return (high, 0.0);
        }
        // The remainder on the same grid, the sticky fraction dropped.
        // A high word with fewer bits than the window carries trailing zeros
        // below the grid.
        let (significand, exponent) = Scaled::decode(high);
        let rounded = if exponent >= grid {
            u128::from(significand) << (exponent - grid)
        } else {
            u128::from(significand) >> (grid - exponent)
        };
        let low = Scaled::from_parts(
            negative != (rounded > window),
            window.abs_diff(rounded),
            grid,
            false,
        )
        .round();
        (high, low)
    }

    /// The sign and the words of the magnitude.
    fn magnitude(&self) -> (bool, [u64; WORDS]) {
        let negative = self.words.last().is_some_and(|word| word >> 63 != 0);
        if !negative {
            return (false, self.words);
        }
        let mut words = self.words.map(|word| !word);
        for word in &mut words {
            let (value, overflow) = word.overflowing_add(1);
            *word = value;
            if !overflow {
                break;
            }
        }
        (true, words)
    }
}

/// The position of the leading bit of a nonzero magnitude.
fn top(words: &[u64; WORDS]) -> Option<i64> {
    words.iter().rposition(|word| *word != 0).and_then(|index| {
        let word = words.get(index)?;
        i64::try_from(index * 64 + 63)
            .ok()
            .map(|bits| bits - i64::from(word.leading_zeros()))
    })
}
