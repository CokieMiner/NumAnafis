//! Owned and borrowed real and complex arithmetic contracts.

use proptest::prelude::*;

use crate::types::{Complex, RationalType, Real, c, i, n, r};

#[test]
fn borrowed_real_accumulation_preserves_tiers_and_native_wrapping() {
    let mut integer = Real::from_int(i64::MAX);
    integer += &Real::one();
    assert_eq!(integer, Real::from_int(i64::MIN));
    integer -= &Real::one();
    assert_eq!(integer, Real::from_int(i64::MAX));
    let mut rational = Real::from_rational(RationalType::new(1, 2).expect("nonzero denominator"));
    rational += &Real::from_rational(RationalType::new(1, 2).expect("nonzero denominator"));
    assert!(matches!(rational, Real::Int(1)));
    rational -= &Real::from_float(0.5);
    assert!(matches!(rational, Real::Float(value) if value.to_bits() == 0.5_f64.to_bits()));
    let mut zero = Real::from_float(-0.0);
    zero += &Real::from_float(-0.0);
    assert!(zero.to_f64().is_sign_negative());
}

#[test]
fn complex_real_scaling_and_accumulation_preserve_component_tiers() {
    let value = Complex {
        re: Real::from_rational(RationalType::from_parts(1, 3).expect("nonzero denominator")),
        im: Real::from_rational(RationalType::from_parts(-2, 5).expect("nonzero denominator")),
    };
    let scaled = &value * &Real::from_int(3);
    assert!(matches!(scaled.re, Real::Int(1)));
    assert!(
        matches!(scaled.im, Real::Rational(ratio) if ratio == RationalType::from_parts(-6, 5).expect("nonzero denominator"))
    );

    let mut sum = value;
    sum += &Complex {
        re: Real::from_rational(RationalType::from_parts(2, 3).expect("nonzero denominator")),
        im: Real::from_float(0.5),
    };
    assert!(matches!(sum.re, Real::Int(1)));
    assert!(sum.im.is_float());

    let signed_zero = Complex {
        re: Real::one(),
        im: Real::from_float(-0.0),
    };
    let signed_scaled = &signed_zero * &Real::from_int(2);
    assert!(signed_scaled.im.to_f64().is_sign_negative());
    let nonfinite = Complex {
        re: Real::from_float(f64::INFINITY),
        im: Real::from_int(3),
    };
    let finite_imaginary = &nonfinite * &Real::from_int(2);
    assert!(finite_imaginary.re.to_f64().is_infinite());
    assert!(matches!(finite_imaginary.im, Real::Int(6)));
}

proptest! {
    #[test]
    fn borrowed_assignments_match_exact_arithmetic(a in -100_i64..100,b in -100_i64..100,d in 1_i64..100) {
        let first = Real::from_rational(RationalType::new(a, d).expect("positive denominator"));
        let second = Real::from_rational(RationalType::new(b, d).expect("positive denominator"));
        let expected_sum = &first + &second;
        let mut accumulator = first.clone();
        accumulator += &second;
        prop_assert_eq!(&accumulator, &expected_sum);
        accumulator -= &second;
        prop_assert_eq!(accumulator, first);
    }
}

proptest! {
    #[test]
    fn bounded_exact_arithmetic_obeys_ring_laws(a in -100_i64..100,b in -100_i64..100,c in -100_i64..100,d in 1_i64..100) {
        let first=r(a,d);let second=r(b,d);let third=r(c,d);
        prop_assert_eq!((&first+&second)+&third,&first+(&second+&third));
        prop_assert_eq!((&first*&second)*&third,&first*(&second*&third));
        prop_assert_eq!(&first*(&second+&third),&first*&second+&first*&third);
        prop_assert_eq!((&first+&second)-&second,first);
    }
}

#[test]
fn primitive_literals_interoperate_without_extra_constructors() {
    assert_eq!(5 * i(), c(0, 5));
    assert_eq!(i() * 5, c(0, 5));
    assert_eq!(0.5 * i(), c(0, 0.5));
    assert_eq!(r(2, 3) * i(), c(0, r(2, 3)));
    assert_eq!(3 - r(1, 2), r(5, 2));
    assert_eq!(r(1, 2) - 3, r(-5, 2));
    assert_eq!(3 / &n(2), r(3, 2));
    assert_eq!(&n(2) / 3, r(2, 3));
}

#[test]
fn complex_division_recovers_overflow_and_tiny_cross_terms() {
    let (re, im) = {
        let quotient = Complex {
            re: 1e308_f64,
            im: 1e308,
        } / Complex { re: 1.0, im: 1.0 };
        (quotient.re, quotient.im)
    };
    assert!((re / 1e308 - 1.0).abs() <= 2.0 * f64::EPSILON);
    assert_eq!(im, 0.0);
    let tiny = f64::from_bits(1);
    let (overflow_real, unit_imaginary) = {
        let quotient = Complex {
            re: f64::MAX,
            im: tiny,
        } / Complex { re: tiny, im: 0.0 };
        (quotient.re, quotient.im)
    };
    assert!(overflow_real.is_infinite() && overflow_real.is_sign_positive());
    assert_eq!(unit_imaginary, 1.0);
    let (large_real, tiny_imaginary) = {
        let quotient = Complex {
            re: 1e308_f64,
            im: 0.0,
        } / Complex {
            re: 1e200,
            im: 1e-200,
        };
        (quotient.re, quotient.im)
    };
    assert!((large_real / 1e108 - 1.0).abs() <= 4.0 * f64::EPSILON);
    assert!((tiny_imaginary / -1e-292 - 1.0).abs() <= 4.0 * f64::EPSILON);
    assert_eq!(c(f64::MAX, f64::MAX) / c(f64::MAX, f64::MAX), n(1));
}

#[test]
fn owned_complex_operations_preserve_complex_values() {
    for operation in [0, 1, 2, 3, 4] {
        let input = c(3, 4);
        let output = match operation {
            0 => input + c(1, 2),
            1 => input - &c(1, 2),
            2 => input * c(1, 2),
            3 => input / &c(1, 2),
            _ => -input,
        };
        let expected = match operation {
            0 => c(4, 6),
            1 => c(2, 2),
            2 => c(-5, 10),
            3 => c(r(11, 5), r(-2, 5)),
            _ => c(-3, -4),
        };
        assert_eq!(output, expected);
    }
    assert_eq!(&c(3, 4) - c(1, 2), c(2, 2));
}

proptest! {
    #[test]
    fn arithmetic_ownership_styles_agree(a in -20_i64..20, b in -20_i64..20, ai in -20_i64..20, bi in 1_i64..20) {
        let lhs = c(r(a, 3), ai);
        let rhs = c(b, r(bi, 7));
        for (borrowed, owned, left_owned, right_owned) in [
            (&lhs + &rhs, lhs.clone() + rhs.clone(), lhs.clone() + &rhs, &lhs + rhs.clone()),
            (&lhs - &rhs, lhs.clone() - rhs.clone(), lhs.clone() - &rhs, &lhs - rhs.clone()),
            (&lhs * &rhs, lhs.clone() * rhs.clone(), lhs.clone() * &rhs, &lhs * rhs.clone()),
            (&lhs / &rhs, lhs.clone() / rhs.clone(), lhs.clone() / &rhs, &lhs / rhs),
        ] {
            prop_assert_eq!(&borrowed, &owned);
            prop_assert_eq!(&borrowed, &left_owned);
            prop_assert_eq!(&borrowed, &right_owned);
        }
    }
}

#[test]
fn mixed_complex_scalar_arithmetic_retains_tiers_and_avoids_squared_divisors() {
    let divisor = n(1_i64 << 32);
    let value = c(1_i64 << 32, 1_i64 << 33);
    for quotient in [
        &value / &divisor,
        value.clone() / divisor.clone(),
        value.clone() / &divisor,
        &value / divisor,
    ] {
        assert_eq!(quotient, c(1, 2));
        assert!(matches!(quotient.components().0, Real::Int(1)));
        assert!(matches!(quotient.components().1, Real::Int(2)));
    }
    assert_eq!(&c(r(1, 3), r(-2, 5)) * &n(3), c(1, r(-6, 5)));
    assert_eq!(&n(3) * &c(r(1, 3), r(-2, 5)), c(1, r(-6, 5)));
    assert_eq!(&n(2) - &c(3, 4), c(-1, -4));
    assert_eq!(&n(2) / &c(3, 4), c(r(6, 25), r(-8, 25)));
    let nonfinite = c(f64::INFINITY, 3) * n(2);
    assert!(nonfinite.re().is_infinite());
    assert!(matches!(nonfinite.components().1, Real::Int(6)));
}

#[test]
fn mixed_scalar_operations_preserve_cut_sides_and_exceptional_division() {
    let below_cut = c(-2, -0.0);
    for value in [
        &below_cut + &n(1),
        &n(1) + &below_cut,
        &below_cut - &n(1),
        &below_cut * &n(2),
        &below_cut / &n(2),
    ] {
        assert!(value.im().to_f64().is_sign_negative());
        assert!(value.arg().to_f64().is_sign_negative());
    }
    let reversed = &n(1) - &below_cut;
    assert_eq!(reversed.im().to_f64().to_bits(), 0.0_f64.to_bits());
    for divisor in [n(0), n(-0.0), n(f64::INFINITY), n(f64::NAN)] {
        let direct = c(1, 2) / &divisor;
        let expected = Complex {
            re: Real::one(),
            im: Real::from_int(2),
        } / Complex {
            re: Real::from_float(divisor.to_f64()),
            im: Real::zero(),
        };
        for (actual, reference) in [
            (direct.re().to_f64(), expected.re.to_f64()),
            (direct.im().to_f64(), expected.im.to_f64()),
        ] {
            assert!(
                actual.is_nan() && reference.is_nan() || actual.to_bits() == reference.to_bits()
            );
        }
    }

    // Borrowed-left / owned-right Real operators and compound assignments on Complex and Number.
    assert_eq!(&Real::from_int(7) + Real::from_int(3), Real::from_int(10));
    assert_eq!(&Real::from_int(7) - Real::from_int(3), Real::from_int(4));
    assert_eq!(&Real::from_int(7) * Real::from_int(3), Real::from_int(21));
    assert_eq!(&Real::from_int(6) / Real::from_int(3), Real::from_int(2));
    let mut c_acc = Complex::new(5, 4);
    c_acc -= &Complex::new(2, 1);
    assert_eq!(c_acc, Complex::new(3, 3));
    let mut n_acc = c(3, 2);
    n_acc += &n(4);
    n_acc -= n(1);
    assert_eq!(n_acc, c(6, 2));

    // Exact Gaussian division whose norm overflows i64 falls back to scaled float division.
    let wide_quotient = c(1_i64 << 40, 0) / c(1_i64 << 40, 1);
    assert!(wide_quotient.is_finite());
    assert!((wide_quotient.re().to_f64() - 1.0).abs() < 1e-12);

    // Float-component complex multiplication delegates to the proved Annex G native product.
    let inf_prod = Complex::new(f64::INFINITY, f64::NAN) * Complex::new(1, 1);
    assert!(inf_prod.re.is_infinite() && inf_prod.re.is_positive());
    assert!(inf_prod.im.is_infinite() && inf_prod.im.is_positive());
    let checked_inf = Complex::new(f64::INFINITY, f64::NAN)
        .checked_mul(&Complex::new(1, 1))
        .expect("float complex product succeeds");
    assert_eq!(
        checked_inf.re.to_f64().to_bits(),
        inf_prod.re.to_f64().to_bits()
    );
    assert_eq!(
        checked_inf.im.to_f64().to_bits(),
        inf_prod.im.to_f64().to_bits()
    );
}
