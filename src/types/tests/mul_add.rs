//! Fused arithmetic, exact tiers, and capacity fallback contracts.

use proptest::prelude::*;

use crate::{
    traits::Numeric,
    types::{Complex, RationalType, Real, c, n, r},
};

#[test]
fn native_extensions_and_evaluators_retain_the_product_residual() {
    let delta32 = 2.0_f32.powi(-13);
    let delta64 = 2.0_f64.powi(-27);
    assert_eq!(
        Numeric::mul_add(&(1.0 + delta32), &(1.0 - delta32), &(-1.0)),
        -delta32 * delta32
    );
    assert_eq!(
        Numeric::mul_add(&(1.0 + delta64), &(1.0 - delta64), &(-1.0)),
        -delta64 * delta64
    );
    assert_eq!(
        Numeric::mul_add(
            &Complex {
                re: 1.0 + delta32,
                im: 0.0
            },
            &Complex {
                re: 1.0 - delta32,
                im: 0.0
            },
            &Complex { re: -1.0, im: 0.0 },
        )
        .re,
        -delta32 * delta32
    );
    assert_eq!(
        Numeric::mul_add(
            &Complex {
                re: 1.0 + delta64,
                im: 0.0
            },
            &Complex {
                re: 1.0 - delta64,
                im: 0.0
            },
            &Complex { re: -1.0, im: 0.0 },
        )
        .re,
        -delta64 * delta64
    );

    let a = Real::from_float(1.0 + delta64);
    let b = Real::from_float(1.0 - delta64);
    let addend = Real::from_int(-1);
    assert_eq!(a.mul_add(&b, &addend).to_f64(), -delta64 * delta64);
    assert_eq!(Numeric::mul_add(&a, &b, &addend), a.mul_add(&b, &addend));
    assert_eq!(
        n(1.0 + delta64).mul_add(&n(1.0 - delta64), &n(-1)),
        n(-delta64 * delta64)
    );
    let complex = c(1.0 + delta64, 2).mul_add(&c(1.0 - delta64, 0), &c(-1, 3));
    assert_eq!(complex.re().to_f64(), -delta64 * delta64);
    assert_eq!(complex.im().to_f64(), (2.0_f64).mul_add(1.0 - delta64, 3.0));

    // Mixed float/int factor delegates to the scaled native ComplexFused kernel.
    let scaled_mixed = Complex::new(1e300_f64, 0.0).mul_add(
        &Complex::new(1e100_f64, 0.0),
        &Complex::new(-f64::INFINITY, 0),
    );
    let scaled_native = Numeric::mul_add(
        &Complex {
            re: 1e300_f64,
            im: 0.0,
        },
        &Complex {
            re: 1e100_f64,
            im: 0.0,
        },
        &Complex {
            re: -f64::INFINITY,
            im: 0.0,
        },
    );
    assert_eq!(scaled_mixed.re.is_nan(), scaled_native.re.is_nan());
    assert_eq!(
        scaled_mixed.im.to_f64().to_bits(),
        scaled_native.im.to_bits()
    );
}

#[test]
fn exact_mul_add_preserves_reduction_and_exact_capacity() {
    assert_eq!(r(2, 3).mul_add(&r(3, 4), &r(1, 2)), n(1));
    let wide = n(i64::MAX).mul_add(&n(2), &n(1));
    assert!(wide.is_float());
    assert_eq!(wide.to_f64(), 2.0_f64.powi(64));
    let negated = n(i64::MIN).mul_add(&n(-1), &n(0));
    assert!(negated.is_float());
    assert_eq!(negated.to_f64(), 2.0_f64.powi(63));
    assert_eq!(r(i64::MAX, 2).mul_add(&r(2, i64::MAX), &n(0)), n(1));
    let value = c(r(1, 2), r(1, 3));
    let multiplier = c(6, 3);
    assert_eq!(value.mul_add(&multiplier, &c(1, -1)), c(3, r(5, 2)));
}

#[test]
fn rational_capacity_failures_recompute_from_original_operands() {
    let large =
        Real::from_rational(RationalType::from_parts(i64::MAX, 2).expect("nonzero denominator"));
    for (a, b, addend) in [
        (large.clone(), Real::from_int(3), Real::zero()),
        (
            large.clone(),
            Real::one(),
            Real::from_rational(
                RationalType::from_parts(i64::MAX, 3).expect("nonzero denominator"),
            ),
        ),
        (
            Real::from_rational(
                RationalType::from_parts(1, u64::MAX).expect("nonzero denominator"),
            ),
            Real::from_rational(
                RationalType::from_parts(1, u64::MAX - 1).expect("nonzero denominator"),
            ),
            Real::zero(),
        ),
    ] {
        let result = a.mul_add(&b, &addend);
        assert!(result.is_float());
        assert_eq!(
            result.to_f64().to_bits(),
            Numeric::mul_add(&a.to_f64(), &b.to_f64(), &addend.to_f64()).to_bits()
        );
    }

    let value = Complex {
        re: large,
        im: Real::from_int(2),
    };
    let result = value.mul_add(
        &Complex {
            re: Real::from_int(3),
            im: Real::zero(),
        },
        &Complex {
            re: Real::zero(),
            im: Real::from_int(7),
        },
    );
    assert!(result.re.is_float());
    assert!(matches!(result.im, Real::Int(13)));
}

#[test]
fn float_tiers_project_before_exact_capacity_or_negation() {
    let real = n(i64::MIN).mul_add(&n(-1), &n(0.0));
    assert!(real.is_float());
    assert_eq!(real.to_f64(), 2.0_f64.powi(63));
    let complex = c(0, i64::MIN).mul_add(&c(0, 1), &c(0.0, 0));
    assert_eq!(complex.re().to_f64(), 2.0_f64.powi(63));

    let result = Complex {
        re: Real::from_int(2),
        im: Real::from_int(3),
    }
    .mul_add(
        &Complex {
            re: Real::from_int(4),
            im: Real::from_int(5),
        },
        &Complex {
            re: Real::from_int(6),
            im: Real::from_float(7.0),
        },
    );
    assert!(matches!(result.re, Real::Int(-1)));
    assert!(result.im.is_float());
    assert_eq!(result.im.to_f64(), 29.0);
}

#[test]
fn native_mul_add_handles_range_subnormals_and_zero_signs() {
    assert_eq!(Numeric::mul_add(&(f64::MAX), &2.0, &(-f64::MAX)), f64::MAX);
    assert_eq!(Numeric::mul_add(&(f32::MAX), &2.0, &(-f32::MAX)), f32::MAX);
    let tiny = f64::from_bits(1);
    assert_eq!(Numeric::mul_add(&tiny, &0.5, &tiny).to_bits(), 2);
    assert_eq!(
        Numeric::mul_add(&(-0.0_f64), &1.0, &(-0.0)).to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(
        Real::from_float(-0.0)
            .mul_add(&Real::one(), &Real::from_float(-0.0))
            .to_f64()
            .to_bits(),
        (-0.0_f64).to_bits()
    );
    assert!(
        Real::from_float(f64::INFINITY)
            .mul_add(&Real::zero(), &Real::one())
            .is_nan()
    );
}

proptest! {
    #[test]
    fn homogeneous_complex_mul_add_matches_the_native_kernel(
        bits in any::<[u64; 6]>(),
    ) {
        let [a, b, c, d, e, f] = bits.map(f64::from_bits);
        let value = Complex::new(a, b);
        let multiplier = Complex::new(c, d);
        let addend = Complex::new(e, f);
        let result = value.mul_add(&multiplier, &addend);
        let native = Numeric::mul_add(
            &Complex { re: a, im: b },
            &Complex { re: c, im: d },
            &Complex { re: e, im: f },
        );
        let expected = [native.re, native.im];
        for (actual, reference) in [result.re, result.im].into_iter().zip(expected) {
            prop_assert!(actual.is_float());
            if reference.is_nan() { prop_assert!(actual.is_nan()); }
            else { prop_assert_eq!(actual.to_f64().to_bits(), reference.to_bits()); }
        }
    }

    #[test]
    fn real_float_fma_matches_ieee_reference(a_bits in any::<u64>(), b_bits in any::<u64>(), c_bits in any::<u64>()) {
        let (a, b, addend) = (f64::from_bits(a_bits), f64::from_bits(b_bits), f64::from_bits(c_bits));
        let expected = a.mul_add(b, addend);
        let actual = Real::from_float(a)
            .mul_add(&Real::from_float(b), &Real::from_float(addend))
            .to_f64();
        if expected.is_nan() {
            prop_assert!(actual.is_nan());
        } else {
            prop_assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }
}
