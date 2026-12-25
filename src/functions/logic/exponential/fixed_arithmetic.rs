//! 20-word ($2^{-1216}$) and 88-word ($2^{-4544}$) fixed-point integer
//! arithmetic, logarithm $\ln|z|/\pi$, and angle $\arg z/\pi$ used by
//! `FixedPower` (`complex_power_fixed.rs`).
//!
//! The proof is in `fixed_arithmetic.md`.

use super::{Binary, Scaled, Tables};

const WORDS: usize = 20;
const WINDOW_WORDS: usize = 88;
const INT_WORD: usize = 16;
const WINDOW_FRAC: usize = WINDOW_WORDS - INT_WORD - 1;

/// Zero and one on the 20-word grid.
const ZERO: [u64; WORDS] = [0; WORDS];
const ONE: [u64; WORDS] = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

/// $\operatorname{lcm}(1, \dots, 37)$ and $\operatorname{lcm}(1, 3, \dots, 37)$:
/// the series sum the powers times these over each divisor, then divide once.
const LOGARITHM_MULTIPLE: u64 = 5_342_931_457_063_200;
const ARCTANGENT_MULTIPLE: u64 = 166_966_608_033_225;

/// Fixed-point 20-word and 88-word arithmetic namespace for `FixedPower`.
#[derive(Clone, Copy, Debug)]
pub struct FixedWord;

impl FixedWord {
    /// Words of a fixed-point logarithm or angle ($2^{-1216}$ grid).
    pub const WORDS: usize = WORDS;

    /// Words of an 88-word exponent window ($2^{-4544}$ grid).
    pub const WINDOW_WORDS: usize = WINDOW_WORDS;

    /// Index of the integer word in an 88-word exponent window.
    pub const INT_WORD: usize = INT_WORD;

    /// Number of fractional words after `INT_WORD` in an 88-word window.
    pub const WINDOW_FRAC: usize = WINDOW_FRAC;

    /// One on the 20-word grid.
    pub const ONE: [u64; WORDS] = ONE;

    /// Zero on the 88-word exponent window.
    pub const WINDOW_ZERO: [u64; WINDOW_WORDS] = [0; WINDOW_WORDS];
    /// $\Lambda = \ln|z|/\pi = \Lambda_{0} + \Lambda_{1}\cdot 2^{\tau}$ for finite
    /// nonzero $z$: beyond a 580-binade component gap, the quadratic tail splits at
    /// $\tau = -2(e_{a} - e_{b}) - 1$ so $d\Lambda$ preserves $(b/a)^2/(2\pi)$.
    pub fn logarithm(
        x: (f64, f64),
        y: (f64, f64),
        shift: i64,
    ) -> ([u64; WORDS], [u64; WORDS], i64) {
        let along = (x.0.abs(), if x.0 < 0.0 { -x.1 } else { x.1 });
        let vertical = y.0 > along.0 || (y.0 >= along.0 && y.1 > along.1);
        let (larger, smaller) = if vertical { (y, along) } else { (along, y) };
        let binade_max = pair_exponent(larger);
        let separated = smaller.0 != 0.0 && binade_max - pair_exponent(smaller) > 580;
        let mut square = ZERO;
        if x.1 == 0.0 && (y.1 == 0.0 || separated) && (!separated || larger.1 == 0.0) {
            let minor_val = if separated { 0.0 } else { smaller.0 };
            for value in [larger.0, minor_val] {
                if value != 0.0 {
                    let (significand, exponent) = Scaled::decode(value);
                    let prod = u128::from(significand) * u128::from(significand);
                    let words = [
                        u64::try_from(prod >> 64).unwrap_or(0),
                        u64::try_from(prod & u128::from(u64::MAX)).unwrap_or(0),
                    ];
                    square = Self::add(
                        &square,
                        &shifted(&words, 0, 1216 + 2 * (exponent - binade_max)),
                        false,
                    );
                }
            }
        } else {
            let major = place(larger, binade_max);
            let prod_major = product(&major, &major);
            square = if separated {
                prod_major
            } else {
                let minor = place(smaller, binade_max);
                Self::add(&prod_major, &product(&minor, &minor), false)
            };
        }
        let [whole, ref fraction @ ..] = square;
        let rounded = whole - 1 + u64::from(fraction.iter().any(|word| *word != 0));
        let binades = i64::from(64 - rounded.leading_zeros());
        let mut m = shifted(&square, 0, -binades);
        let mut sum = ZERO;
        for (k, row) in (1..).zip(Tables::COMPLEX_POWER_LOGARITHMS) {
            let next: [u64; WORDS] = Self::add(&m, &shifted(&m, 0, -k), false);
            if next[0] == 0 {
                m = next;
                sum = Self::add(&sum, row, false);
            }
        }
        let t = Self::add(&ONE, &m, true);
        let [turns_inv, binary, _] = Tables::REDUCTION_TURNS;
        let reduced = Self::add(&sum, &product(&series(&t, &t, false), turns_inv), false);
        let count = 2 * (binade_max + shift) + binades;
        let logarithms = scaled(binary, count.unsigned_abs());
        let doubled = Self::add(&Self::add(&ZERO, &logarithms, count < 0), &reduced, true);
        let main = shifted(&doubled, (doubled[0] >> 63).wrapping_neg(), -1);
        if !separated {
            return (main, ZERO, 0);
        }
        let e_small = pair_exponent(smaller);
        let gap = binade_max - e_small;
        let ratio_unit = product(
            &place(smaller, e_small),
            &reciprocal_newton(&place(larger, binade_max)),
        );
        (
            main,
            product(&product(&ratio_unit, &ratio_unit), turns_inv),
            -2 * gap - 1,
        )
    }

    /// $\Theta = \arg z/\pi = q/2 + (-1)^s \delta\cdot 2^{\sigma}$ for finite
    /// nonzero $z$ with $y \ge 0$: beyond a 32-binade gap, the smaller component is
    /// placed at its own binade so nonzero angles down to $2^{-2150}$ keep precision.
    pub fn angle(x: (f64, f64), y: (f64, f64)) -> (u8, [u64; WORDS], i64, bool) {
        let along = (x.0.abs(), if x.0 < 0.0 { -x.1 } else { x.1 });
        let vertical = y.0 > along.0 || (y.0 >= along.0 && y.1 > along.1);
        let (larger, smaller) = if vertical { (y, along) } else { (along, y) };
        let (quarters, subtract) = match (vertical, x.0 < 0.0) {
            (false, false) => (0, false),
            (true, false) => (1, true),
            (true, true) => (1, false),
            (false, true) => (2, true),
        };
        if smaller.0 == 0.0 {
            return (quarters, ZERO, 0, subtract);
        }
        let e_large = pair_exponent(larger);
        let e_small = pair_exponent(smaller);
        let gap = e_large - e_small;
        let mut major = place(larger, e_large);
        let mut minor = place(smaller, if gap <= 32 { e_large } else { e_small });
        let mut sum = ZERO;
        if gap <= 32 {
            for (k, row) in (1..).zip(Tables::COMPLEX_POWER_ARCTANGENTS) {
                let next: [u64; WORDS] = Self::add(&minor, &shifted(&major, 0, -k), true);
                if next[0] >> 63 == 0 {
                    major = Self::add(&major, &shifted(&minor, 0, -k), false);
                    minor = next;
                    sum = Self::add(&sum, row, false);
                }
            }
        }
        let ratio_unit = product(&minor, &reciprocal_newton(&major));
        let [turns_inv, ..] = Tables::REDUCTION_TURNS;
        let (arc, arc_shift) = if gap <= 32 {
            let square = product(&ratio_unit, &ratio_unit);
            (
                Self::add(
                    &sum,
                    &product(&series(&ratio_unit, &square, true), turns_inv),
                    false,
                ),
                0,
            )
        } else if gap <= 610 {
            let ratio = shifted(&ratio_unit, 0, -gap);
            let square = product(&ratio, &ratio);
            (product(&series(&ratio, &square, true), turns_inv), 0)
        } else {
            (product(&ratio_unit, turns_inv), -gap)
        };
        (quarters, arc, arc_shift, subtract)
    }

    /// `window` plus or minus $f \cdot v \cdot 2^{\sigma}$ on the 88-word grid
    /// $2^{-4544}$.
    pub fn accumulate(
        window: &[u64; WINDOW_WORDS],
        factor: f64,
        value: &[u64; WORDS],
        value_shift: i64,
        subtract: bool,
    ) -> [u64; WINDOW_WORDS] {
        if factor == 0.0 || value.iter().all(|&word| word == 0) {
            return *window;
        }
        let (significand, exp) = Scaled::decode(factor);
        let prod = scaled(value, significand);
        let image = shifted(
            &prod,
            (prod[0] >> 63).wrapping_neg(),
            3328 + exp + value_shift,
        );
        Self::add(window, &image, subtract ^ factor.is_sign_negative())
    }

    /// The sum or difference on an $N$-word two's-complement grid.
    pub fn add<const N: usize>(left: &[u64; N], right: &[u64; N], subtract: bool) -> [u64; N] {
        let flip = if subtract { u64::MAX } else { 0 };
        let (mut out, mut carry) = ([0; N], subtract);
        for ((word, &first), &second) in out.iter_mut().zip(left).zip(right).rev() {
            let (partial, high) = first.overflowing_add(second ^ flip);
            let (total, low) = partial.overflowing_add(u64::from(carry));
            *word = total;
            carry = high | low;
        }
        out
    }

    /// Extract the top 127 bits of a nonnegative big-endian word slice with sign,
    /// returning `((leading, rest), word_index, leading_zeros)` for nonzero slices.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        reason = "127-bit signed displacement splits into exact high and rounded low f64 words"
    )]
    pub fn top_signed_mantissa(mag: &[u64], negative: bool) -> Option<((f64, f64), i64, i64)> {
        let pos = mag.iter().position(|&word| word != 0)?;
        let w0 = mag.get(pos).copied().unwrap_or(0);
        let w1 = mag.get(pos + 1).copied().unwrap_or(0);
        let w2 = mag.get(pos + 2).copied().unwrap_or(0);
        let lz = w0.leading_zeros();
        let sr = 64 - lz;
        let hi64 = if lz == 0 { w0 } else { (w0 << lz) | (w1 >> sr) };
        let lo64 = if lz == 0 { w1 } else { (w1 << lz) | (w2 >> sr) };
        let raw = ((u128::from(hi64) << 64) | u128::from(lo64)) >> 1;
        let signed = raw.cast_signed() * if negative { -1 } else { 1 };
        let leading = signed as f64;
        let rest = (signed - leading as i128) as f64;
        Some((
            (leading, rest),
            i64::try_from(pos).unwrap_or(0),
            i64::from(lz),
        ))
    }
}

/// The true binade $e$ with $h + l \in [2^e, 2^{e + 1})$ for a positive
/// normalized `TwoSum` pair $(h, l)$.
fn pair_exponent((high, low): (f64, f64)) -> i64 {
    let binade = high.exponent();
    let power_of_two = high.to_bits().trailing_zeros() >= 52 && high >= f64::MIN_POSITIVE;
    binade - i64::from(power_of_two && low < 0.0)
}

/// $(h + l)\cdot 2^{-e}$ on the grid $2^{-1216}$ for a nonnegative normalized
/// `TwoSum` pair $(h, l)$.
fn place((high, low): (f64, f64), exponent: i64) -> [u64; WORDS] {
    if high == 0.0 {
        return ZERO;
    }
    let (significand, exp) = Scaled::decode(high);
    let head = shifted(&[significand], 0, 1216 + exp - exponent);
    if low == 0.0 {
        return head;
    }
    let (low_sig, low_exp) = Scaled::decode(low);
    let tail = shifted(&[low_sig], 0, 1216 + low_exp - exponent);
    FixedWord::add(&head, &tail, low < 0.0)
}

/// $1/u$ on the 20-word grid for $u \in [1, 3.3)$ via five Newton iterations.
fn reciprocal_newton(major: &[u64; WORDS]) -> [u64; WORDS] {
    let [whole, next, ..] = *major;
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "The integer word of u is at most 3, and its next word rounds once"
    )]
    let estimate = 1.0 / ((next as f64).scale(-64) + whole as f64);
    let (significand, exp) = Scaled::decode(estimate);
    let mut inverse = shifted(&[significand], 0, 1216 + exp);
    for _ in 0..5 {
        let error = FixedWord::add(&ONE, &product(major, &inverse), true);
        let negative = error[0] >> 63 != 0;
        let size = FixedWord::add(&ZERO, &error, negative);
        inverse = FixedWord::add(&inverse, &product(&inverse, &size), negative);
    }
    inverse
}

/// $\sum_{n} (\pm 1)^n p_{n}/k_{n}$ for $p_{0}$ = `first` and
/// $p_{n + 1} = p_{n}s$, $s$ = `step`: for $\arctan$ (`alternating`)
/// $k_{n} = 2n + 1$ to 37, and otherwise $k_{n} = n + 1$ to 37.
#[expect(
    clippy::integer_division,
    reason = "The multiple divides every divisor; long division carries remainder"
)]
fn series(first: &[u64; WORDS], step: &[u64; WORDS], alternating: bool) -> [u64; WORDS] {
    let (mult, terms) = if alternating {
        (ARCTANGENT_MULTIPLE, 19)
    } else {
        (LOGARITHM_MULTIPLE, 37)
    };
    let (mut power, mut sum) = (*first, ZERO);
    for n in 0..terms {
        let coeff = mult / if alternating { 2 * n + 1 } else { n + 1 };
        sum = FixedWord::add(&sum, &scaled(&power, coeff), alternating && n % 2 == 1);
        if n + 1 < terms {
            power = product(&power, step);
        }
    }
    let (mut quotient, mut remainder) = (ZERO, 0_u128);
    for (word, digit) in quotient.iter_mut().zip(sum) {
        let dividend = (remainder << 64) | u128::from(digit);
        *word = u64::try_from(dividend / u128::from(mult)).unwrap_or(0);
        remainder = dividend % u128::from(mult);
    }
    quotient
}

/// The product of two nonnegative values whose product is below $2^{64}$,
/// truncated at $2^{-1216}$.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Low 64-bit word of each partial sum"
)]
fn product(left: &[u64; WORDS], right: &[u64; WORDS]) -> [u64; WORDS] {
    let mut sum = [0_u64; WORDS + 2];
    let lead = right.iter().take_while(|word| **word == 0).count();
    for (index, &word) in left.iter().enumerate() {
        if word == 0 {
            continue;
        }
        let mut carry = 0_u128;
        let slots = sum.iter_mut().skip(index + lead + 1);
        for (slot, &other) in slots.zip(right.iter().skip(lead)).rev() {
            let total = u128::from(word) * u128::from(other) + u128::from(*slot) + carry;
            *slot = total as u64;
            carry = total >> 64;
        }
        for slot in sum.iter_mut().take(index + lead + 1).rev() {
            if carry == 0 {
                break;
            }
            let (total, overflow) = slot.overflowing_add(u64::try_from(carry).unwrap_or(0));
            *slot = total;
            carry = u128::from(overflow);
        }
    }
    let mut out = ZERO;
    out.copy_from_slice(sum.get(1..=WORDS).unwrap_or(&ZERO));
    out
}

/// The value times a 64-bit factor, modulo $2^{1280}$.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Low 64-bit word of each product"
)]
fn scaled(value: &[u64; WORDS], factor: u64) -> [u64; WORDS] {
    let (mut out, mut carry) = (ZERO, 0_u128);
    for (word, &digit) in out.iter_mut().zip(value).rev() {
        let total = u128::from(digit) * u128::from(factor) + carry;
        *word = total as u64;
        carry = total >> 64;
    }
    out
}

/// The two's-complement integer of `source` (`fill` above, zeros below) shifted
/// by `shift` bits into an $N$-word array.
fn shifted<const N: usize>(source: &[u64], fill: u64, shift: i64) -> [u64; N] {
    let mut out = [0; N];
    let count = i64::try_from(source.len()).unwrap_or(0);
    let word_at = |idx: i64| {
        if idx >= count {
            return fill;
        }
        usize::try_from(count - 1 - idx)
            .ok()
            .and_then(|p| source.get(p))
            .copied()
            .unwrap_or(0)
    };
    for (offset, slot) in (0_i64..).step_by(64).zip(out.iter_mut().rev()) {
        let start = offset - shift;
        let (index, bit) = (start.div_euclid(64), start.rem_euclid(64));
        let lo = word_at(index);
        *slot = if bit == 0 {
            lo
        } else {
            (lo >> bit) | (word_at(index + 1) << (64 - bit))
        };
    }
    out
}
