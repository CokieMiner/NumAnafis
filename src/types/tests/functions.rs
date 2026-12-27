//! Evaluator function dispatch, branches, and native tiers.

use core::{cmp::Ordering, f64::consts::PI};

use proptest::prelude::*;

use crate::{
    traits::Numeric,
    types::{Complex, Number, RationalType, Real, c, i, n, r},
};

#[test]
fn integer_roots_and_lengths_use_exact_backend_magnitudes() {
    assert_eq!(n(i64::MIN).cbrt(), n(-(1_i64 << 21)));
    assert!(!n(i64::MIN).cbrt().is_float());
    assert_eq!(
        c(3_000_000_000_i64, 4_000_000_000_i64).abs(),
        n(5_000_000_000_i64)
    );
    assert!(!c(3_000_000_000_i64, 4_000_000_000_i64).abs().is_float());
    assert!(c(i64::MIN, i64::MIN).abs().is_finite());
}

#[test]
fn exact_domain_promotion_and_cas_integrality() {
    assert_eq!(r(-4, 9).sqrt(), c(0, r(2, 3)));
    assert!(r(-4, 9).sqrt().im().is_rational());
    assert_eq!(r(2, 3).pow(&n(-3)), r(27, 8));
    assert_eq!(r(-8, 27).cbrt(), r(-2, 3));
    assert_eq!(i().pow(&n(4)), n(1));
    assert!(i().pow(&n(4)).is_int());
    assert!(n(2).is_int());
    assert!(n(2.0).is_int());
    assert!(!r(3, 2).is_int());
    assert!(!i().is_int());
    assert!(!n(f64::INFINITY).is_int());
    assert!(n(-2.0).pow(&n(0.5)).is_complex());
    assert_eq!(n(0).exp(), n(1));
    assert!(n(0).exp().is_int());
    assert!(n(0.0).exp().is_float());
    assert_eq!(n(1).pow(&n(i64::MIN)), n(1));
    assert!(n(0).pow(&n(-1)).is_infinite());
    assert!(n(i64::MIN).ln().is_finite());
    assert!(n(i64::MIN).sqrt().is_finite());
}

#[test]
fn complex_components_are_real_and_branch_zeros_survive() {
    let complex = Complex::new(2, 3);
    assert_eq!(complex.partial_cmp(&complex), Some(Ordering::Equal));
    assert_eq!(complex.partial_cmp(&Complex::new(2, 4)), None);
    let upper = c(-1, 0.0).sqrt();
    let lower = c(-1, -0.0).sqrt();
    assert_eq!(upper.im(), n(1));
    assert_eq!(lower.im(), n(-1));
    assert!(c(-1, -0.0).ln().im().is_negative());
    assert_eq!(c(1, i()), n(0));
    assert_eq!(c(3, 4).to_float().im(), n(4.0));
}

#[test]
fn scaled_complex_division_and_stable_near_zero_kernels() {
    let large = c(1e200, 1e200);
    assert_eq!(&large / &large, n(1));
    let tiny = c(1e-200, -1e-200);
    assert_eq!(&tiny / &tiny, n(1));
    let z = c(0.0, PI).exp_m1();
    assert!((z.re().to_f64() + 2.0).abs() < 1e-14);
    assert!((n(1e-20).exp_m1().to_f64() - 1e-20).abs() < 1e-35);
    assert!((n(1e-20).ln_1p().to_f64() - 1e-20).abs() < 1e-35);
    let tiny_complex = c(1e-20, 1e-20);
    let evaluated = tiny_complex.ln_1p();
    assert!((evaluated.re().to_f64() - 1e-20).abs() < 1e-35);
    assert!((evaluated.im().to_f64() - 1e-20).abs() < 1e-35);
}

#[test]
fn truncation_and_fraction_follow_ieee_component_semantics() {
    assert_eq!(n(-0.0).trunc().to_f64().to_bits(), (-0.0_f64).to_bits());
    assert_eq!(n(-0.0).fract().to_f64().to_bits(), 0.0_f64.to_bits());
    for value in [f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(n(value).trunc().to_f64().to_bits(), value.to_bits());
        assert!(n(value).fract().is_nan());
    }
    let complex = c(-0.25, -0.75).trunc().to_complex();
    assert_eq!(complex.re.to_f64().to_bits(), (-0.0_f64).to_bits());
    assert_eq!(complex.im.to_f64().to_bits(), (-0.0_f64).to_bits());
    assert!(Number::nan().trunc().is_nan());
}

#[test]
fn numeric_special_dispatch_matches_native_real_and_complex_kernels() {
    let real = n(0.75);
    assert_eq!(real.cot().to_f64().to_bits(), 0.75_f64.cot().to_bits());
    assert_eq!(real.coth().to_f64().to_bits(), 0.75_f64.coth().to_bits());
    assert_eq!(real.sinc().to_f64().to_bits(), 0.75_f64.sinc().to_bits());
    assert_eq!(n(0).sinc(), n(1));
    assert_eq!(n(-7).signum(), n(-1));

    let complex = c(3.0, -4.0);
    let native = Complex {
        re: 3.0_f64,
        im: -4.0_f64,
    };
    let cot = complex.cot();
    let expected_cot = Numeric::cot(&native);
    assert_eq!(cot.re().to_f64().to_bits(), expected_cot.re.to_bits());
    assert_eq!(cot.im().to_f64().to_bits(), expected_cot.im.to_bits());

    let angle = c(1.0, 2.0).atan2(&c(3.0, 4.0));
    let expected_angle = Numeric::atan2(
        &Complex {
            re: 1.0_f64,
            im: 2.0_f64,
        },
        &Complex { re: 3.0, im: 4.0 },
    );
    assert_eq!(angle.re().to_f64().to_bits(), expected_angle.re.to_bits());
    assert_eq!(angle.im().to_f64().to_bits(), expected_angle.im.to_bits());

    let magnitude = c(f64::MAX, f64::MAX).abs();
    assert!(magnitude.to_f64().is_infinite());
}

#[test]
fn inverse_cofunctions_promote_real_inputs_to_the_principal_complex_domain() {
    for (output, expected) in [
        (
            r(1, 2).asec(),
            Numeric::asec(&Complex {
                re: 0.5_f64,
                im: 0.0,
            }),
        ),
        (
            r(1, 2).acsc(),
            Numeric::acsc(&Complex {
                re: 0.5_f64,
                im: 0.0,
            }),
        ),
        (
            r(1, 2).acoth(),
            Numeric::acoth(&Complex {
                re: 0.5_f64,
                im: 0.0,
            }),
        ),
        (
            n(2).asech(),
            Numeric::asech(&Complex {
                re: 2.0_f64,
                im: 0.0,
            }),
        ),
        (
            n(-2).asech(),
            Numeric::asech(&Complex {
                re: -2.0_f64,
                im: 0.0,
            }),
        ),
    ] {
        assert!(output.is_finite());
        assert_ne!(output.im().to_f64(), 0.0);
        assert_eq!(output.re().to_f64().to_bits(), expected.re.to_bits());
        assert_eq!(output.im().to_f64().to_bits(), expected.im.to_bits());
    }
    for output in [n(2).asec(), n(2).acsc(), n(2).acoth(), r(1, 2).asech()] {
        assert!(output.is_finite());
        assert_eq!(output.im(), n(0));
    }
}

#[test]
fn logarithms_promote_negative_values_and_bases_to_complex() {
    for (value, base) in [(n(-2), n(2)), (n(2), n(-2)), (n(-2), n(-2))] {
        let expected = Numeric::log(
            &Complex {
                re: value.to_f64(),
                im: 0.0,
            },
            &Complex {
                re: base.to_f64(),
                im: 0.0,
            },
        );
        let actual = value.log(&base);
        assert!(actual.is_finite());
        assert_eq!(actual.re().to_f64().to_bits(), expected.re.to_bits());
        assert_eq!(actual.im().to_f64().to_bits(), expected.im.to_bits());
    }
    assert_eq!(n(8).log(&n(2)), n(3.0));
}

#[test]
fn generic_numeric_projections_preserve_approximate_tiers_and_zero_signs() {
    fn truncate<T: Numeric>(value: &T) -> T {
        value.trunc()
    }
    assert_eq!(truncate(&r(-7, 3)), n(-2));
    assert_eq!(
        truncate(&Real::from_float(-0.0)).to_f64().to_bits(),
        (-0.0_f64).to_bits()
    );
    let value = Complex {
        re: Real::from_float(-0.0),
        im: Real::from_float(-1.75),
    };
    let truncated = truncate(&value);
    assert_eq!(truncated.re.to_f64().to_bits(), (-0.0_f64).to_bits());
    assert_eq!(truncated.im, Real::from_float(-1.0));
    for zero in [0.0, -0.0] {
        assert!(
            n(zero).sinc().is_float(),
            "approximate sinc inputs stay approximate"
        );
    }
    let signed = c(-0.0, -0.0).sinc().to_complex();
    assert!(
        signed.re.is_float() && signed.im.is_float(),
        "native components stay approximate"
    );
    assert_eq!(signed.im.to_f64().to_bits(), (-0.0_f64).to_bits());
    assert_eq!(Complex::zero().sinc(), Complex::one());
}

#[test]
fn evaluator_special_functions_satisfy_scalar_and_complex_identities() {
    let exact_checks = [
        (n(2).polygamma(&n(0)), n(2).digamma()),
        (n(2).polygamma(&n(1)), n(2).trigamma()),
        (n(2).polygamma(&n(2)), n(2).tetragamma()),
        (n(0).erf(), n(0)),
        (n(0).erfc(), n(1)),
        (n(0).zeta(), r(-1, 2)),
        (n(-2).zeta(), n(0)),
        (n(-1).zeta(), r(-1, 12)),
        (n(0).zeta_deriv(&n(0)), r(-1, 2)),
        (n(-2).zeta_deriv(&n(0)), n(0)),
        (n(2).zeta_deriv(&n(0)), n(2).zeta()),
        (n(2).hermite(&n(3)), n(40)),
        (r(1, 2).assoc_legendre(&n(2), &n(0)), r(-1, 8)),
    ];
    for (got, expected) in exact_checks {
        assert_eq!(got, expected);
    }
    assert!(n(1).zeta().is_nan());

    let z = c(1.5, 0.25);
    let w = c(0.75, -0.5);
    let psi3_two = 6.0 * (core::f64::consts::PI.powi(4) / 90.0 - 1.0);
    let pi_sq_6 = core::f64::consts::PI * core::f64::consts::PI / 6.0;
    let approx_checks = [
        ((n(5).gamma().to_f64() - 24.0).abs(), 1e-12),
        ((n(2).polygamma(&n(3)).to_f64() - psi3_two).abs(), 1e-14),
        ((n(2).beta(&n(3)).to_f64() - 1.0 / 12.0).abs(), 1e-15),
        (
            ((&z + &n(1)).gamma() - &z * z.gamma()).abs().to_f64(),
            1e-12,
        ),
        (
            (z.beta(&w) - (z.gamma() * w.gamma()) / (&z + &w).gamma())
                .abs()
                .to_f64(),
            1e-12,
        ),
        ((z.erf() + z.erfc() - n(1)).abs().to_f64(), 1e-12),
        ((n(2).zeta().to_f64() - pi_sq_6).abs(), 1e-15),
        (
            (z.zeta() - c(2.212_702_022_791_047_4, -0.783_057_352_752_751_7))
                .abs()
                .to_f64(),
            1e-13,
        ),
        (
            (n(2).zeta_deriv(&n(1)).to_f64() - f64::from_bits(0xbfee_0065_3256_ab8a)).abs(),
            1e-14,
        ),
        (
            (c(2.0, 3.0).zeta_deriv(&n(1))
                - c(
                    f64::from_bits(0x3fc1_efc4_3360_d4a4),
                    f64::from_bits(0x3f96_07f1_9e5f_588b),
                ))
            .abs()
            .to_f64(),
            1e-14,
        ),
        (
            (n(0).elliptic_k().to_f64() - core::f64::consts::FRAC_PI_2).abs(),
            1e-15,
        ),
        (
            (n(0).elliptic_e().to_f64() - core::f64::consts::FRAC_PI_2).abs(),
            1e-15,
        ),
    ];
    for (err, tol) in approx_checks {
        assert!(err < tol, "error {err} >= tolerance {tol}");
    }
    for unproved in [
        z.hermite(&n(3)),
        z.assoc_legendre(&n(2), &n(1)),
        z.bessel_j(&n(1)),
        z.bessel_y(&n(1)),
        z.bessel_i(&n(1)),
        z.bessel_k(&n(1)),
    ] {
        assert!(unproved.is_nan());
    }
}

#[test]
fn evaluator_bessel_functions_match_exact_and_native_values() {
    for (got, expected) in [
        (n(0).bessel_j(&n(0)), n(1)),
        (n(0).bessel_j(&n(3)), n(0)),
        (n(0).bessel_j(&r(1, 2)), n(0)),
        (n(0).bessel_i(&n(0)), n(1)),
        (n(0).bessel_i(&n(-2)), n(0)),
        (n(0).bessel_i(&r(3, 2)), n(0)),
    ] {
        assert_eq!(got, expected);
    }
    for (got, expected_bits) in [
        (r(1, 2).bessel_j(&n(0)), 0x3fee_07f1_d54c_3f34_u64),
        (r(1, 2).bessel_y(&n(0)), 0xbfdc_72fe_b3b7_b8a2_u64),
        (r(1, 2).bessel_i(&n(0)), 0x3ff1_0407_2392_c800_u64),
        (r(1, 2).bessel_k(&n(0)), 0x3fed_94d7_4dd7_16b0_u64),
    ] {
        assert!((got.to_f64() - f64::from_bits(expected_bits)).abs() < 1e-15);
    }
    // Native Complex<f64> matches Complex<Real> on the real axis for real-only specials.
    let cf_j = Numeric::bessel_j(
        &Complex {
            re: 1.0_f64,
            im: 0.0,
        },
        &Complex {
            re: 0.0_f64,
            im: 0.0,
        },
    );
    assert_eq!(
        cf_j.re.to_bits(),
        Numeric::bessel_j(&1.0_f64, &0.0).to_bits()
    );
    assert_eq!(cf_j.im, 0.0);
    let cf_h = Numeric::hermite(
        &Complex {
            re: 2.0_f64,
            im: 0.0,
        },
        &Complex {
            re: 3.0_f64,
            im: 0.0,
        },
    );
    assert_eq!(
        cf_h,
        Complex {
            re: 40.0_f64,
            im: 0.0
        }
    );
}

#[test]
fn discrete_parameter_storage_does_not_change_the_receiver_domain() {
    for (order, expected) in [(c(0, -0.0), n(0)), (c(1, 4), n(1)), (c(2, f64::NAN), n(2))] {
        let evaluated = n(1.25).polygamma(&order);
        assert_eq!(evaluated, n(1.25).polygamma(&expected));
        assert!(
            evaluated.is_float(),
            "real receiver stays in the real float tier"
        );
        let zeta_d = n(1.25).zeta_deriv(&order);
        assert_eq!(zeta_d, n(1.25).zeta_deriv(&expected));
        assert!(
            zeta_d.is_float(),
            "real receiver stays in the real float tier"
        );
    }
    let branch = n(0).lambert_w(&c(-1, -0.0));
    assert_eq!(branch, n(0).lambert_w(&n(-1)));
    assert!(branch.is_float() && branch.to_f64() == f64::NEG_INFINITY);
}

#[test]
fn new_real_domain_promotions_retain_complex_components() {
    for (actual, expected) in [
        (
            n(-2).log2(),
            Numeric::log2(&Complex {
                re: -2.0_f64,
                im: 0.0,
            }),
        ),
        (
            n(-2).log10(),
            Numeric::log10(&Complex {
                re: -2.0_f64,
                im: 0.0,
            }),
        ),
        (
            n(2).asin(),
            Numeric::asin(&Complex {
                re: 2.0_f64,
                im: 0.0,
            }),
        ),
        (
            n(2).acos(),
            Numeric::acos(&Complex {
                re: 2.0_f64,
                im: 0.0,
            }),
        ),
        (
            r(1, 2).acosh(),
            Numeric::acosh(&Complex {
                re: 0.5_f64,
                im: 0.0,
            }),
        ),
        (
            n(2).atanh(),
            Numeric::atanh(&Complex {
                re: 2.0_f64,
                im: 0.0,
            }),
        ),
        (
            n(1).faddeeva(),
            Numeric::faddeeva(&Complex {
                re: 1.0_f64,
                im: 0.0,
            }),
        ),
    ] {
        assert!(
            actual.is_complex(),
            "continuation must keep its nonzero imaginary part"
        );
        assert_eq!(actual.re().to_f64().to_bits(), expected.re.to_bits());
        assert_eq!(actual.im().to_f64().to_bits(), expected.im.to_bits());
    }
    assert!(Real::from_int(-2).log2().is_nan());
    assert!(Real::from_int(2).asin().is_nan());
    assert_eq!(n(8).log(&n(2)), n(3));

    // Unproved complex continuations collapse (NaN, NaN) back to a real NaN.
    for stub in [
        n(2).elliptic_k(),
        n(2).elliptic_e(),
        n(-2).bessel_y(&n(1)),
        n(-2).bessel_k(&n(1)),
        n(2).assoc_legendre(&n(1), &n(1)),
    ] {
        assert!(stub.is_nan() && stub.is_float());
    }
}

#[test]
fn lambert_evaluates_across_the_real_tiers_and_stays_nan_where_undefined() {
    // W_0(0) = 0 on every real tier, and W_{-1} diverges at zero.
    for output in [n(0).lambert_w(&n(0)), n(0.0).lambert_w(&n(0))] {
        assert_eq!(output, n(0));
    }
    assert_eq!(n(-0.0).lambert_w(&n(-1)), n(f64::NEG_INFINITY));
    assert_eq!(
        Real::from_int(0)
            .lambert_w(&Real::zero())
            .to_f64()
            .to_bits(),
        0.0_f64.to_bits()
    );
    // W_0(1) is the omega constant; the branch 1 is invalid and yields NaN.
    let omega = f64::from_bits(0x3fe2_2609_af8e_9657);
    assert!((Real::from_int(1).lambert_w(&Real::zero()).to_f64() - omega).abs() < 1e-15);
    assert!(Real::from_int(1).lambert_w(&Real::one()).is_nan());
    // Below the branch point, and on complex receivers whose continuation is
    // still unproved, the result stays NaN.
    for output in [
        n(-1).lambert_w(&n(0)),
        c(-1.0, 0.0).lambert_w(&n(0)),
        c(-1.0, -0.0).lambert_w(&n(0)),
    ] {
        assert!(output.is_nan());
    }
}

#[test]
fn hermite_keeps_exact_polynomial_values_and_evaluates_continuous_degrees() {
    assert_eq!(n(0).hermite(&n(0)), n(1));
    assert_eq!(n(0).hermite(&n(5)), n(0));
    assert_eq!(n(0).hermite(&n(4)), n(12));
    assert_eq!(n(3).hermite(&n(2)), n(34));
    assert_eq!(r(1, 2).hermite(&n(3)), n(-5));
    assert_eq!(r(1, 3).hermite(&n(2)), r(-14, 9));
    // Continuous degree projects cleanly to the binary64 kernel.
    let half = Real::from_int(0).hermite(&Real::from_rational(
        RationalType::new(1, 2).expect("nonzero denominator"),
    ));
    assert!(half.is_float());
    assert!((half.to_f64() - f64::from_bits(0x3fe6_1fae_65d5_de9c)).abs() < 1e-15);
    assert!(n(1).hermite(&n(f64::INFINITY)).is_nan());
}

#[test]
fn legendre_keeps_exact_polynomial_values_and_evaluates_general_orders() {
    assert_eq!(r(1, 2).assoc_legendre(&n(0), &n(0)), n(1));
    assert_eq!(r(1, 2).assoc_legendre(&n(1), &n(0)), r(1, 2));
    assert_eq!(r(1, 2).assoc_legendre(&n(3), &n(0)), r(-7, 16));
    assert_eq!(r(1, 2).assoc_legendre(&n(-4), &n(0)), r(-7, 16));
    assert_eq!(r(1, 2).assoc_legendre(&n(2), &n(3)), n(0));
    assert_eq!(n(1).assoc_legendre(&n(5), &n(2)), n(0));
    assert_eq!(n(-1).assoc_legendre(&n(3), &n(0)), n(-1));
    let val = r(1, 2).assoc_legendre(&n(2), &n(1));
    assert!(val.is_float());
    assert!((val.to_f64() - f64::from_bits(0xbff4_c8dc_2e42_3980)).abs() < 1e-15);
    assert!(n(2).assoc_legendre(&n(2), &n(0)).is_nan());
}

proptest! {
    #[test]
    fn exact_rational_roots_preserve_reduction(numerator in 1_i64..30000, denominator in 1_u64..30000) {
        let ratio = RationalType::from_parts(numerator, denominator).expect("positive denominator");
        let expected = Real::from_rational(ratio.clone());
        let square = Real::from_rational(
            RationalType::from_parts(ratio.numer().pow(2), ratio.denom().pow(2))
                .expect("positive denominator"),
        );
        let cube = Real::from_rational(
            RationalType::from_parts(ratio.numer().pow(3), ratio.denom().pow(3))
                .expect("positive denominator"),
        );
        prop_assert_eq!(&square.sqrt(), &expected);
        prop_assert_eq!(&cube.cbrt(), &expected);
        prop_assert_eq!((-cube).cbrt(), -&expected);
        prop_assert_eq!((-&expected).abs(), expected);
    }
}
