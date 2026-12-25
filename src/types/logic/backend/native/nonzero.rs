//! Native divisor arithmetic and exact roots for `NonZeroU64`.
//!
//! Every division here is by a gcd that divides its dividend, so each quotient
//! is exact and, for a nonzero dividend, nonzero.

#![expect(
    clippy::integer_division,
    reason = "every quotient is by a gcd that divides its dividend, so it is exact"
)]
#![expect(
    unsafe_code,
    reason = "an exact quotient of a nonzero value is nonzero, so the NonZero invariant needs no runtime test"
)]

use core::num::{NonZeroU64, NonZeroU128};

use crate::traits::NonZeroU64Ext;

impl NonZeroU64Ext for NonZeroU64 {
    #[inline]
    fn gcd(self, other: u64) -> Self {
        let mut left = self;
        let mut right = other;
        while let Some(divisor) = Self::new(right) {
            right = left.get() % divisor;
            left = divisor;
        }
        left
    }

    #[inline]
    fn cofactors(self, other: Self) -> (Self, Self) {
        let common = self.gcd(other.get());
        // SAFETY: `common` divides each operand `a >= 1`, so `a / common >= 1`.
        // The constructor has no other precondition.
        unsafe {
            (
                Self::new_unchecked(self.get() / common),
                Self::new_unchecked(other.get() / common),
            )
        }
    }

    #[inline]
    fn lcm(self, other: Self) -> Option<Self> {
        let (_, other_cofactor) = self.cofactors(other);
        self.checked_mul(other_cofactor)
    }

    #[inline]
    fn reduce(self, numerator: i128) -> (i128, Self) {
        if self == Self::MIN {
            return (numerator, self);
        }
        // Euclid's first step, gcd(|n|, d) = gcd(d, |n| mod d), is the only
        // 128-bit operation; the rest of the loop runs in u64.
        let residue = numerator.unsigned_abs() % NonZeroU128::from(self);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "the remainder is smaller than its u64 divisor"
        )]
        let common = self.gcd(residue as u64);
        if common == Self::MIN {
            return (numerator, self);
        }
        // `common` lies in [2, 2^64), so the signed quotient can neither divide
        // by zero nor form `i128::MIN / -1`; both panic checks fold away.
        let reduced = numerator / i128::from(common.get());
        // SAFETY: `common` divides `self >= 1`, so `self / common >= 1`.
        // The constructor has no other precondition.
        (reduced, unsafe { Self::new_unchecked(self.get() / common) })
    }

    #[inline]
    fn perfect_square(self) -> Option<Self> {
        let root = self.isqrt();
        (root.get() * root.get() == self.get()).then_some(root)
    }

    fn perfect_cube(self) -> Option<Self> {
        let mut low = Self::MIN;
        // A b-bit magnitude has cube root strictly below 2^ceil(b/3).
        let mut high = 1_u64 << (u64::BITS - self.leading_zeros()).div_ceil(3);
        while low.get() + 1 < high {
            // low < middle < high <= 2^22. The typed positive addition cannot
            // saturate and keeps the lower endpoint nonzero throughout.
            let middle = low.saturating_add((high - low.get()) >> 1);
            let word = u128::from(middle.get());
            let cube = word * word * word;
            if cube <= u128::from(self.get()) {
                low = middle;
            } else {
                high = middle.get();
            }
        }
        let word = u128::from(low.get());
        (word * word * word == u128::from(self.get())).then_some(low)
    }
}
