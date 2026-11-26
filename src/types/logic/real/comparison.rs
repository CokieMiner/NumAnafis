//! Exact comparison, hashing, and distances of represented native real values.
//!
//! Finite values use a reduced odd fraction times a power of two. This permits
//! exact rational/float comparisons with native integer words.

use core::cmp::Ordering;

use super::Real;

/// Exact component distances and explicit approximate norm projections.
pub trait RealDistance {
    /// Tests distance against a finite, nonnegative represented bound.
    fn distance_within(&self, other: &Self, bound: &Self) -> bool;

    /// Projects an exact component distance to the native float representation.
    fn distance_float(&self, other: &Self) -> f64;
}

/// Canonical finite value `(-1)^negative * numer/denom * 2^shift`.
/// Nonzero numerators and denominators are odd; zero has one canonical key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FiniteKey {
    negative: bool,
    numer: u64,
    denom: u64,
    shift: i16,
}

impl RealDistance for Real {
    /// Tests distance against a finite, nonnegative represented bound.
    /// Exact components use wide unsigned fractions, without narrowing their
    /// distance into the signed integer or rational arithmetic backend.
    fn distance_within(&self, other: &Self, bound: &Self) -> bool {
        if bound.is_zero() {
            return self == other;
        }
        if let (Self::Int(a), Self::Int(b), Self::Int(tolerance)) = (self, other, bound) {
            return a.abs_diff(*b) <= tolerance.unsigned_abs();
        }
        if let Some((numerator, denominator)) = Self::exact_distance(self, other) {
            return Self::compare_unsigned_fraction(numerator, denominator, bound)
                != Ordering::Greater;
        }
        Self::Float((self.to_f64() - other.to_f64()).abs()) <= *bound
    }

    /// Explicit approximate distance for a scalar Euclidean norm.
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "The scalar norm explicitly projects unsigned exact distances to f64"
    )]
    fn distance_float(&self, other: &Self) -> f64 {
        Self::exact_distance(self, other).map_or_else(
            || (self.to_f64() - other.to_f64()).abs(),
            |(numerator, denominator)| numerator as f64 / denominator as f64,
        )
    }
}

impl Real {
    /// Compares an unsigned exact fraction with a represented nonnegative bound.
    /// Wide distances need at most 128 numerator/denominator bits. Multiplication
    /// by the bound's 64-bit significand needs three limbs only in this comparison.
    /// The denominator is positive and the bound is finite and nonnegative.
    fn compare_unsigned_fraction(numer: u128, denom: u128, bound: &Self) -> Ordering {
        let key = FiniteKey::new(bound);
        if let (Ok(native_numer), Ok(native_denom)) = (u64::try_from(numer), u64::try_from(denom)) {
            return FiniteKey::compare_positive(
                FiniteKey {
                    negative: false,
                    numer: native_numer,
                    denom: native_denom,
                    shift: 0,
                },
                key,
            );
        }
        let left = FiniteKey::multiply_wide(numer, key.denom);
        let right = FiniteKey::multiply_wide(denom, key.numer);
        FiniteKey::compare_scaled(left, 0, right, i32::from(key.shift))
    }

    /// Unsigned rational distance between exact tiers; floats have no exact-tier parts.
    fn exact_distance(a: &Self, b: &Self) -> Option<(u128, u128)> {
        let (an, ad) = Self::exact_parts(a)?;
        let (bn, bd) = Self::exact_parts(b)?;
        let left = u128::from(an.unsigned_abs()) * u128::from(bd);
        let right = u128::from(bn.unsigned_abs()) * u128::from(ad);
        // Each product is at most 2^63(2^64-1), so their sum fits u128.
        let numerator = if an.is_negative() == bn.is_negative() {
            left.abs_diff(right)
        } else {
            left + right
        };
        Some((numerator, u128::from(ad) * u128::from(bd)))
    }

    /// Signed numerator and positive denominator of an integer or rational tier.
    const fn exact_parts(component: &Self) -> Option<(i64, u64)> {
        match component {
            Self::Int(value) => Some((*value, 1)),
            Self::Rational(value) => Some((*value.numer(), *value.denom())),
            Self::Float(_) => None,
        }
    }
}

impl FiniteKey {
    /// Decomposes a finite represented value and removes powers of two from its fraction.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "The masked exponent has 11 bits; finite exponents plus 64-bit trailing-zero counts lie in [-1137,1086] and fit i16"
    )]
    pub const fn new(component: &Real) -> Self {
        let (negative, numer, denom, shift) = match component {
            Real::Int(value) => (value.is_negative(), value.unsigned_abs(), 1, 0),
            Real::Rational(value) => (
                value.numer().is_negative(),
                value.numer().unsigned_abs(),
                *value.denom(),
                0,
            ),
            Real::Float(value) => {
                let bits = value.to_bits();
                let exponent = ((bits >> 52) & 0x7ff) as i32;
                let fraction = bits & ((1_u64 << 52) - 1);
                let (significand, shift) = if exponent == 0 {
                    (fraction, -1074)
                } else {
                    (fraction | (1_u64 << 52), exponent - 1075)
                };
                (bits >> 63 != 0, significand, 1, shift)
            }
        };
        if numer == 0 {
            return Self {
                negative: false,
                numer: 0,
                denom: 1,
                shift: 0,
            };
        }
        let nt = numer.trailing_zeros();
        let dt = denom.trailing_zeros();
        Self {
            negative,
            numer: numer >> nt,
            denom: denom >> dt,
            shift: (shift + nt.cast_signed() - dt.cast_signed()) as i16,
        }
    }

    /// Compares finite signed values using their canonical components.
    pub fn compare(self, other: Self) -> Ordering {
        if self.negative != other.negative {
            return if self.negative {
                Ordering::Less
            } else {
                Ordering::Greater
            };
        }
        let order = Self::compare_positive(self, other);
        if self.negative {
            order.reverse()
        } else {
            order
        }
    }

    /// Compares nonnegative key magnitudes by exact cross-products and binary shifts.
    fn compare_positive(a: Self, b: Self) -> Ordering {
        let left = u128::from(a.numer) * u128::from(b.denom);
        let right = u128::from(b.numer) * u128::from(a.denom);
        if left == 0 || right == 0 {
            return left.cmp(&right);
        }
        let left_bits = (128 - left.leading_zeros()).cast_signed();
        let right_bits = (128 - right.leading_zeros()).cast_signed();
        let left_shift = i32::from(a.shift);
        let right_shift = i32::from(b.shift);
        match (left_bits + left_shift).cmp(&(right_bits + right_shift)) {
            Ordering::Equal => {
                // Equal total bit lengths bound the nonnegative difference by
                // 127. Wrapping shifts therefore perform exact alignment.
                if left_shift >= right_shift {
                    left.wrapping_shl((left_shift - right_shift).cast_unsigned())
                        .cmp(&right)
                } else {
                    left.cmp(&right.wrapping_shl((right_shift - left_shift).cast_unsigned()))
                }
            }
            order @ (Ordering::Less | Ordering::Greater) => order,
        }
    }

    /// Exact 128-by-64-bit product in three little-endian words.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Each cast extracts the low 64-bit limb; shifting the high double word by 64 also yields exactly one limb"
    )]
    fn multiply_wide(value: u128, factor: u64) -> [u64; 3] {
        let low = u128::from(value as u64) * u128::from(factor);
        let high = (value >> 64) * u128::from(factor) + (low >> 64);
        [low as u64, high as u64, (high >> 64) as u64]
    }

    /// Compares nonnegative three-word integers with separate binary exponents.
    fn compare_scaled(
        left: [u64; 3],
        left_shift: i32,
        right: [u64; 3],
        right_shift: i32,
    ) -> Ordering {
        let left_bits = Self::wide_bits(left);
        let right_bits = Self::wide_bits(right);
        if left_bits == 0 || right_bits == 0 {
            return left_bits.cmp(&right_bits);
        }
        match (left_bits + left_shift).cmp(&(right_bits + right_shift)) {
            Ordering::Equal => {
                let common = left_shift.min(right_shift);
                let aligned_left = Self::shift_wide(left, (left_shift - common).cast_unsigned());
                let aligned_right = Self::shift_wide(right, (right_shift - common).cast_unsigned());
                aligned_left
                    .into_iter()
                    .rev()
                    .cmp(aligned_right.into_iter().rev())
            }
            order @ (Ordering::Less | Ordering::Greater) => order,
        }
    }

    /// Significant bit count of a three-word unsigned integer; zero has count zero.
    fn wide_bits(value: [u64; 3]) -> i32 {
        for (limit, limb) in [192, 128, 64].into_iter().zip(value.into_iter().rev()) {
            if limb != 0 {
                return limit - limb.leading_zeros().cast_signed();
            }
        }
        0
    }

    /// Equal total bit lengths prove that alignment fits the three-limb buffer.
    #[expect(
        clippy::as_conversions,
        reason = "Equal total bit lengths bound bits to 191, so bits >> 6 is at most two and fits usize on every supported target"
    )]
    fn shift_wide(value: [u64; 3], bits: u32) -> [u64; 3] {
        let words = (bits >> 6) as usize;
        let remaining = bits & 63;
        let mut result = [0; 3];
        let mut previous = 0;
        for (destination, source) in result.iter_mut().skip(words).zip(value) {
            *destination = source << remaining;
            if remaining != 0 {
                *destination |= previous >> (64 - remaining);
            }
            previous = source;
        }
        result
    }
}
