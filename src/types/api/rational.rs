//! Public exact rationals with signed numerators and positive unsigned denominators.
//!
//! Wide intermediates are reduced before narrowing. Results beyond the native
//! capacity fail explicitly. Successful results remain exact rationals.

#![expect(
    unsafe_code,
    reason = "the denominator accessor views the nonzero storage as its transparent u64"
)]

use core::{
    cmp::Ordering,
    fmt::{Display, Formatter, Result as FmtResult},
    num::NonZeroU64,
    ptr::from_ref,
};

use super::{IntType, NonZeroU64Ext, RationalConstruction, RationalMath};

/// Reduced rational with a signed numerator and strictly positive denominator.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Ratio {
    numer: IntType,
    denom: NonZeroU64,
}

/// Exact rational representation of the native backend.
pub type RationalType = Ratio;

impl Ratio {
    /// Constructs a fraction, accepting either denominator sign.
    ///
    /// # Panics
    /// Panics for denominator zero or an unrepresentable reduced numerator.
    #[must_use]
    pub fn new(numer: IntType, denom: IntType) -> Self {
        let signed = i128::from(numer);
        Self::from_signed(
            if denom.is_negative() { -signed } else { signed },
            denom.unsigned_abs(),
        )
    }

    /// Constructs a fraction with an unsigned denominator.
    ///
    /// # Panics
    /// Panics for denominator zero.
    #[must_use]
    pub fn from_parts(numer: IntType, denom: u64) -> Self {
        Self::from_signed(i128::from(numer), denom)
    }

    /// Constructs an exact integer fraction.
    #[must_use]
    pub const fn from_integer(numer: IntType) -> Self {
        Self {
            numer,
            denom: NonZeroU64::MIN,
        }
    }

    /// Signed numerator.
    #[must_use]
    pub const fn numer(&self) -> &IntType {
        &self.numer
    }

    /// Positive unsigned denominator.
    #[must_use]
    pub const fn denom(&self) -> &u64 {
        // SAFETY: NonZeroU64 is repr(transparent) over an initialized u64 with
        // identical size and alignment on every target. The pointer addresses
        // the complete live field, and the returned shared borrow cannot mutate
        // it or outlive self. No aliasing, bounds, or target precondition changes.
        unsafe { &*from_ref(&self.denom).cast::<u64>() }
    }

    /// `self + rhs`, or `None` when the reduced sum exceeds native capacity.
    #[must_use]
    pub fn checked_add(&self, rhs: &Self) -> Option<Self> {
        RationalMath::checked_add(self, rhs)
    }

    /// `self - rhs`, or `None` when the reduced difference exceeds native capacity.
    #[must_use]
    pub fn checked_sub(&self, rhs: &Self) -> Option<Self> {
        RationalMath::checked_sub(self, rhs)
    }

    /// `self * rhs`, or `None` when the reduced product exceeds native capacity.
    #[must_use]
    pub fn checked_mul(&self, rhs: &Self) -> Option<Self> {
        RationalMath::checked_mul(self, rhs)
    }

    /// `self / rhs`, or `None` for a zero divisor or a reduced quotient
    /// outside native capacity.
    #[must_use]
    pub fn checked_div(&self, rhs: &Self) -> Option<Self> {
        RationalMath::checked_div(self, rhs)
    }

    /// `-self`, or `None` for the numerator `i64::MIN`.
    #[must_use]
    pub fn checked_neg(&self) -> Option<Self> {
        RationalMath::checked_neg(self)
    }

    /// Whether the reduced fraction represents an integer.
    #[must_use]
    pub const fn is_int(&self) -> bool {
        self.denom.get() == 1
    }

    /// Truncates the quotient toward zero.
    #[expect(
        clippy::integer_division,
        reason = "This explicit projection truncates a rational toward zero"
    )]
    #[must_use]
    pub const fn to_integer(&self) -> IntType {
        let magnitude = self.numer.unsigned_abs() / self.denom.get();
        let signed = magnitude.cast_signed();
        // The quotient magnitude is bounded by |numer|. The sole 2^63
        // case is MIN/1; wrapping negation preserves its signed result.
        if self.numer < 0 {
            signed.wrapping_neg()
        } else {
            signed
        }
    }

    /// Truncates to an exact integer fraction.
    #[must_use]
    pub const fn trunc(&self) -> Self {
        Self::from_integer(self.to_integer())
    }

    /// Exact signed fractional part.
    #[must_use]
    pub const fn fract(&self) -> Self {
        let remainder = self.numer.unsigned_abs() % self.denom.get();
        if remainder == 0 {
            return Self::from_integer(0);
        }
        let signed = remainder.cast_signed();
        // gcd(n mod d,d)=gcd(n,d)=1. A nonzero remainder needs no reduction.
        // Its magnitude is below d and at most |n|. The sole 2^63 case
        // belongs to a negative MIN numerator; wrapping negation is exact.
        Self {
            numer: if self.numer < 0 {
                signed.wrapping_neg()
            } else {
                signed
            },
            denom: self.denom,
        }
    }

    /// Floor as an exact integer fraction.
    #[must_use]
    pub const fn floor(&self) -> Self {
        let q = self.to_integer();
        Self::from_integer(if self.numer < 0 && self.denom.get() != 1 {
            q - 1
        } else {
            q
        })
    }

    /// Ceiling as an exact integer fraction.
    #[must_use]
    pub const fn ceil(&self) -> Self {
        let q = self.to_integer();
        Self::from_integer(if self.numer > 0 && self.denom.get() != 1 {
            q + 1
        } else {
            q
        })
    }

    /// Nearest integer, ties away from zero, without float projection.
    #[must_use]
    pub const fn round(&self) -> Self {
        let q = self.to_integer();
        let rem = self.numer.unsigned_abs() % self.denom.get();
        let increment = rem >= self.denom.get().div_ceil(2);
        Self::from_integer(if increment {
            q + self.numer.signum()
        } else {
            q
        })
    }

    /// Lowest terms of `numer/denom`; the single panic site of the validating
    /// constructors. A reduced `i64` numerator over a `u64` denominator has
    /// magnitude at most `2^63`, so only a negated `i64::MIN` can exceed it.
    fn from_signed(numer: i128, denom: u64) -> Self {
        NonZeroU64::new(denom)
            .and_then(|positive| {
                let (reduced_numer, reduced_denom) = positive.reduce(numer);
                Some(Self {
                    numer: IntType::try_from(reduced_numer).ok()?,
                    denom: reduced_denom,
                })
            })
            .expect(
                "rational needs a nonzero denominator and a reduced value within native capacity",
            )
    }
}

impl RationalConstruction for RationalType {
    fn from_reduced(numer: IntType, denom: NonZeroU64) -> Self {
        Self { numer, denom }
    }

    fn positive_denominator(&self) -> NonZeroU64 {
        self.denom
    }
}

impl PartialOrd for RationalType {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for RationalType {
    fn cmp(&self, other: &Self) -> Ordering {
        let a = i128::from(self.numer) * i128::from(other.denom.get());
        let b = i128::from(other.numer) * i128::from(self.denom.get());
        a.cmp(&b)
    }
}
impl Display for RationalType {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        if self.denom.get() == 1 {
            write!(f, "{}", self.numer)
        } else {
            write!(f, "{}/{}", self.numer, self.denom)
        }
    }
}
