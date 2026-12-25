//! Checked exact arithmetic, representation identity, and native divisors.

use core::{cmp::Ordering, hash::Hasher, num::NonZeroU64};

use proptest::prelude::*;

use crate::{
    traits::NonZeroU64Ext,
    types::{Number, RationalType, Real, c, n, r},
};

/// Reference integer result when it fits the native backend.
fn native(value: i128) -> Option<Real> {
    i64::try_from(value).ok().map(Real::Int)
}

fn same(left: &Number, right: &Number) -> bool {
    left.representation_cmp(right) == Ordering::Equal
}

/// Deterministic FNV-1a digest of the written bytes.
struct Fnv(u64);

impl Hasher for Fnv {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 = (self.0 ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

fn representation_digest(value: &Number) -> u64 {
    let mut hasher = Fnv(0xcbf2_9ce4_8422_2325);
    value.representation_hash(&mut hasher);
    hasher.finish()
}

proptest! {
    #[test]
    fn integer_operations_are_exact_or_absent(a in any::<i64>(), b in any::<i64>()) {
        let (left, right) = (Real::Int(a), Real::Int(b));
        prop_assert_eq!(left.checked_add(&right), native(i128::from(a) + i128::from(b)));
        prop_assert_eq!(left.checked_sub(&right), native(i128::from(a) - i128::from(b)));
        prop_assert_eq!(left.checked_mul(&right), native(i128::from(a) * i128::from(b)));
        prop_assert_eq!(left.checked_neg(), native(-i128::from(a)));
    }

    #[test]
    fn small_exact_operations_equal_the_unchecked_operators(
        a in -1000_i64..1000, b in 1_u64..100, c_value in -1000_i64..1000, d in 1_u64..100,
    ) {
        let left = Number::from_rational(RationalType::from_parts(a, b).expect("positive denominator"));
        let right = Number::from_rational(RationalType::from_parts(c_value, d).expect("positive denominator"));
        let sum = left.checked_add(&right).expect("small rationals fit");
        let difference = left.checked_sub(&right).expect("small rationals fit");
        let product = left.checked_mul(&right).expect("small rationals fit");
        prop_assert!(same(&sum, &(&left + &right)));
        prop_assert!(same(&difference, &(&left - &right)));
        prop_assert!(same(&product, &(&left * &right)));
        if c_value != 0 {
            let quotient = left.checked_div(&right).expect("nonzero small divisor");
            prop_assert!(same(&quotient, &(&left / &right)));
        }
    }

    #[test]
    fn gaussian_operations_equal_the_unchecked_operators(
        parts in proptest::array::uniform4(-1000_i64..1000),
    ) {
        let [a, b, c_value, d] = parts;
        let left = c(a, b);
        let right = c(c_value, d);
        prop_assert!(same(&left.checked_add(&right).expect("small"), &(&left + &right)));
        prop_assert!(same(&left.checked_sub(&right).expect("small"), &(&left - &right)));
        prop_assert!(same(&left.checked_mul(&right).expect("small"), &(&left * &right)));
        if c_value != 0 || d != 0 {
            prop_assert!(same(&left.checked_div(&right).expect("nonzero"), &(&left / &right)));
        }
        prop_assert!(same(&left.checked_neg().expect("small"), &-&left));
    }

    #[test]
    fn float_operations_follow_ieee(a in any::<f64>(), b in any::<f64>()) {
        let (left, right) = (n(a), n(b));
        prop_assert!(same(&left.checked_add(&right).expect("float"), &(&left + &right)));
        prop_assert!(same(&left.checked_mul(&right).expect("float"), &(&left * &right)));
        prop_assert!(same(&left.checked_div(&right).expect("float divisor"), &(&left / &right)));
    }

    #[test]
    fn integer_powers_are_exact_or_absent(base in -20_i64..=20, exponent in 0_u32..48) {
        let expected = i128::from(base)
            .checked_pow(exponent)
            .and_then(|value| i64::try_from(value).ok())
            .map(n);
        let actual = n(base).checked_pow(&n(i64::from(exponent)));
        prop_assert_eq!(actual.is_some(), expected.is_some());
        if let (Some(power), Some(reference)) = (actual, expected) {
            prop_assert!(same(&power, &reference));
        }
    }

    #[test]
    fn divisors_match_their_definitions(a in 1_u64.., b in 0_u64..) {
        let left = NonZeroU64::new(a).expect("strategy excludes zero");
        let divisor = left.gcd(b).get();
        prop_assert_eq!(a % divisor, 0);
        prop_assert_eq!(b % divisor, 0);
        if let Some(right) = NonZeroU64::new(b) {
            // lcm(a, b) = a (b / gcd(a, b)), formed exactly in u128.
            let cofactor = b.checked_div(divisor).expect("the gcd is nonzero");
            let reference = u128::from(a) * u128::from(cofactor);
            let multiple = left.lcm(right).map(|value| u128::from(value.get()));
            prop_assert_eq!(multiple, (reference <= u128::from(u64::MAX)).then_some(reference));
        }
    }

    #[test]
    fn cofactors_divide_out_the_gcd(a in 1_u64.., b in 1_u64..) {
        let left = NonZeroU64::new(a).expect("strategy excludes zero");
        let right = NonZeroU64::new(b).expect("strategy excludes zero");
        let divisor = u128::from(left.gcd(b).get());
        let (left_cofactor, right_cofactor) = left.cofactors(right);
        prop_assert_eq!(u128::from(left_cofactor.get()) * divisor, u128::from(a));
        prop_assert_eq!(u128::from(right_cofactor.get()) * divisor, u128::from(b));
        prop_assert_eq!(left_cofactor.gcd(right_cofactor.get()), NonZeroU64::MIN);
    }

    #[test]
    fn reduced_fractions_are_equal_and_in_lowest_terms(
        d in prop_oneof![1_u64..64, 1_u64..],
        n in prop_oneof![
            any::<i128>(),
            -4096_i128..4096,
            Just(i128::MIN),
            Just(i128::MAX),
        ],
    ) {
        let denominator = NonZeroU64::new(d).expect("strategy excludes zero");
        let (numerator, reduced) = denominator.reduce(n);
        prop_assert_eq!(d % reduced, 0);
        let common = d.checked_div(reduced.get()).expect("the reduced denominator is nonzero");
        prop_assert_eq!(numerator.checked_mul(i128::from(common)), Some(n));
        let residue = u64::try_from(numerator.unsigned_abs() % u128::from(reduced.get()))
            .expect("the remainder is below its u64 divisor");
        prop_assert_eq!(reduced.gcd(residue), NonZeroU64::MIN);
    }
}

#[test]
fn capacity_failures_return_none_instead_of_panicking() {
    let large = r(i64::MAX, 3);
    assert!(large.checked_add(&r(1, 2)).is_none());
    assert!(large.checked_mul(&large).is_none());
    assert!(n(i64::MIN).checked_div(&n(-1)).is_none());
    assert!(n(i64::MIN).checked_neg().is_none());
    assert!(n(2).checked_pow(&n(63)).is_none());
    assert!(same(
        &n(-2).checked_pow(&n(63)).expect("fits"),
        &n(i64::MIN)
    ));
}

#[test]
fn exact_zero_divisors_are_absent_and_float_zeros_follow_ieee() {
    assert!(n(1).checked_div(&n(0)).is_none());
    assert!(n(1.5).checked_div(&n(0)).is_none());
    assert!(c(1, 1).checked_div(&n(0)).is_none());
    assert!(n(0).checked_pow(&n(-1)).is_none());
    let infinite = n(1).checked_div(&n(0.0)).expect("float divisor");
    assert!(infinite.is_infinite());
    assert!(same(&n(1).checked_pow(&n(0)).expect("unit"), &n(1)));
    assert!(same(
        &n(2).checked_pow(&n(-2)).expect("reciprocal"),
        &r(1, 4)
    ));
}

#[test]
fn representation_identity_separates_tiers_and_signed_zeros() {
    assert_eq!(n(2), n(2.0));
    assert!(!same(&n(2), &n(2.0)));
    assert!(!same(&n(0.0), &n(-0.0)));
    assert!(!same(&c(1, 0.0), &c(1, -0.0)));
    assert_eq!(n(2).representation_cmp(&r(5, 2)), Ordering::Less);
    assert_eq!(r(5, 2).representation_cmp(&n(0.5)), Ordering::Less);
    for value in [n(3), r(7, 3), n(-0.0), c(2, -1), Number::nan()] {
        assert!(same(&value, &value.clone()));
        assert_eq!(
            representation_digest(&value),
            representation_digest(&value.clone())
        );
    }
    assert_ne!(representation_digest(&n(2)), representation_digest(&n(2.0)));
    assert!(n(2).is_exact() && r(1, 3).is_exact() && c(1, 2).is_exact());
    assert!(!n(2.0).is_exact() && !c(1, 0.5).is_exact());
}
