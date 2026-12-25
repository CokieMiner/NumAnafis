//! Public exact equality, partial ordering, hashing, and total sorting order.

use core::{
    cmp::Ordering,
    hash::{Hash, Hasher},
};

use super::{FiniteKey, IntMath, RationalMath, Real};

impl Real {
    /// Total order of represented real values, with NaNs ordered by their bits.
    /// Signed zeros compare equal; arithmetic comparisons keep NaNs unordered.
    #[must_use]
    pub fn total_cmp(&self, other: &Self) -> Ordering {
        self.partial_cmp(other).unwrap_or_else(|| {
            // NaNs are the only unordered values. If self is ordered,
            // the rejected comparison therefore proves other is a NaN.
            if self.is_nan() {
                if other.is_nan() {
                    self.to_f64().to_bits().cmp(&other.to_f64().to_bits())
                } else {
                    Ordering::Greater
                }
            } else {
                Ordering::Less
            }
        })
    }

    /// Total order of representations: integers, then rationals, then floats.
    /// Values within a tier follow numeric order; floats use `total_cmp`.
    ///
    /// Unlike `PartialEq`, this separates `2` from `2.0`, `0.0` from `-0.0`,
    /// and distinct NaN payloads, so it suits caches and canonical storage.
    #[must_use]
    pub fn representation_cmp(&self, other: &Self) -> Ordering {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => IntMath::cmp(a, b),
            (Self::Rational(a), Self::Rational(b)) => RationalMath::cmp(a, b),
            (Self::Float(a), Self::Float(b)) => a.total_cmp(b),
            _ => Self::tier(self).cmp(&Self::tier(other)),
        }
    }

    /// Hash consistent with [`Self::representation_cmp`].
    pub fn representation_hash<H: Hasher>(&self, state: &mut H) {
        Self::tier(self).hash(state);
        match self {
            Self::Int(value) => value.hash(state),
            Self::Rational(value) => value.hash(state),
            Self::Float(value) => value.to_bits().hash(state),
        }
    }
}

impl PartialEq for Real {
    /// Same tiers compare their stored values: reduced rationals with positive
    /// denominators are equal exactly when their parts are, and floats follow
    /// IEEE equality. Mixed tiers compare numerically.
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Rational(a), Self::Rational(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => a.partial_cmp(b) == Some(Ordering::Equal),
            (Self::Int(_) | Self::Rational(_) | Self::Float(_), _) => {
                self.partial_cmp(other) == Some(Ordering::Equal)
            }
        }
    }
}

impl PartialOrd for Real {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => return Some(IntMath::cmp(a, b)),
            (Self::Rational(a), Self::Rational(b)) => return Some(RationalMath::cmp(a, b)),
            (Self::Int(a), Self::Rational(b)) => {
                return Some(RationalMath::cmp_integer(b, a).reverse());
            }
            (Self::Rational(a), Self::Int(b)) => return Some(RationalMath::cmp_integer(a, b)),
            (Self::Float(a), Self::Float(b)) => return a.partial_cmp(b),
            _ => {}
        }
        if self.is_nan() || other.is_nan() {
            return None;
        }
        if self.is_infinite() || other.is_infinite() {
            return Some(Self::infinity_class(self).cmp(&Self::infinity_class(other)));
        }
        let a = FiniteKey::new(self);
        let b = FiniteKey::new(other);
        Some(a.compare(b))
    }
}

impl Hash for Real {
    fn hash<H: Hasher>(&self, state: &mut H) {
        if self.is_nan() {
            3_u8.hash(state);
            self.to_f64().to_bits().hash(state);
        } else if self.is_infinite() {
            Self::infinity_class(self).hash(state);
        } else {
            1_u8.hash(state);
            FiniteKey::new(self).hash(state);
        }
    }
}

impl Real {
    /// Representation tier: integer, rational, or float.
    const fn tier(value: &Self) -> u8 {
        match value {
            Self::Int(_) => 0,
            Self::Rational(_) => 1,
            Self::Float(_) => 2,
        }
    }

    /// Orders negative infinity, finite values, and positive infinity as 0, 1, 2.
    const fn infinity_class(value: &Self) -> u8 {
        if value.is_infinite() {
            if value.is_negative() { 0 } else { 2 }
        } else {
            1
        }
    }
}
