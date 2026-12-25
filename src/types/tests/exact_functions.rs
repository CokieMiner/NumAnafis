//! Focused regressions for exact and approximate elementary evaluation.

use crate::{Complex, Real, c, n, r};

#[test]
fn integer_logarithms_fold_only_proven_powers_and_float_tiers_stay_float() {
    for (value, base, expected) in [(8, 2, 3), (1_000, 10, 3), (81, 3, 4)] {
        let exact = n(value).log(&n(base));
        assert_eq!(exact, n(expected));
        assert!(!exact.is_float(), "exact log powers retain integer storage");
    }
    let exact_log2 = n(8).log2();
    assert_eq!(exact_log2, n(3));
    assert!(!exact_log2.is_float());
    let exact_log10 = n(1_000).log10();
    assert_eq!(exact_log10, n(3));
    assert!(!exact_log10.is_float());

    let exact_log2_limit = n(1_i64 << 62).log2();
    assert_eq!(exact_log2_limit, n(62));
    assert!(!exact_log2_limit.is_float());
    let max_log2 = n(i64::MAX).log2();
    assert!(max_log2.is_float());
    assert!(max_log2.is_finite());
    assert!(Real::from_int(i64::MIN).log2().is_nan());

    let nonpower = n(7).log(&n(2));
    assert!(nonpower.is_float(), "a nonpower log is approximate");
    assert_eq!(n(8.0).log(&n(2.0)), n(3.0));
    assert!(n(8.0).log(&n(2.0)).is_float());
    assert!(n(8.0).log2().is_float());
    assert!(n(1_000.0).log10().is_float());
}

#[test]
fn logarithm_edges_keep_domain_and_special_value_behavior() {
    assert!(n(0).log(&n(2)).is_infinite());
    assert!(n(1).log(&n(1)).is_nan());
    assert!(n(-2).log(&n(2)).is_complex());
    assert!(n(2).log(&n(-2)).is_complex());
    assert!(Real::from_int(-2).log2().is_nan());
    assert!(Real::from_int(-2).log10().is_nan());
}

#[test]
fn integer_gamma_cells_preserve_exact_capacity_and_lgamma_origins() {
    assert_eq!(n(1).lgamma(), n(0));
    assert_eq!(n(2).lgamma(), n(0));

    let gamma_21 = n(21).gamma();
    assert_eq!(gamma_21, n(2_432_902_008_176_640_000_i64));
    assert!(!gamma_21.is_float(), "representable factorial stays exact");

    let gamma_22 = n(22).gamma();
    assert!(
        gamma_22.is_float(),
        "overflowing factorial falls back to float"
    );
    assert!(gamma_22.is_finite());
}

#[test]
fn complex_real_axis_forwarding_keeps_exact_and_float_components_distinct() {
    let exact_axis = Complex {
        re: Real::from_int(8),
        im: Real::from_int(0),
    };
    let exact_base = Complex {
        re: Real::from_int(2),
        im: Real::from_int(0),
    };
    let exact_log = exact_axis.log(&exact_base);
    assert_eq!(exact_log.re, Real::from_int(3));
    assert_eq!(exact_log.im, Real::from_int(0));
    assert!(!exact_log.re.is_float());

    let float_axis = Complex {
        re: Real::from_float(8.0),
        im: Real::from_float(0.0),
    };
    let float_base = Complex {
        re: Real::from_float(2.0),
        im: Real::from_float(0.0),
    };
    let float_log = float_axis.log(&float_base);
    assert_eq!(float_log.re, Real::from_float(3.0));
    assert!(float_log.re.is_float() && float_log.im.is_float());

    let exact_sqrt = Complex {
        re: Real::from_int(4),
        im: Real::from_int(0),
    }
    .sqrt();
    assert_eq!(exact_sqrt.re, Real::from_int(2));
    assert_eq!(exact_sqrt.im, Real::from_int(0));
    assert!(!exact_sqrt.re.is_float());

    let float_sqrt = Complex {
        re: Real::from_float(4.0),
        im: Real::from_float(0.0),
    }
    .sqrt();
    assert_eq!(float_sqrt.re, Real::from_float(2.0));
    assert!(float_sqrt.re.is_float() && float_sqrt.im.is_float());
}

#[test]
fn complex_gamma_and_log_variants_keep_exact_and_float_components_distinct() {
    let exact_positive = Complex {
        re: Real::from_int(6),
        im: Real::from_int(0),
    };
    let exact_gamma = exact_positive.gamma();
    assert_eq!(exact_gamma.re, Real::from_int(120));
    assert_eq!(exact_gamma.im, Real::from_int(0));
    assert!(!exact_gamma.re.is_float());
    let log_gamma_at_one = Complex {
        re: Real::from_int(1),
        im: Real::from_int(0),
    }
    .lgamma();
    assert_eq!(log_gamma_at_one.re, Real::from_int(0));
    assert_eq!(log_gamma_at_one.im, Real::from_int(0));
    assert!(!log_gamma_at_one.re.is_float());
    let exact_log2 = Complex {
        re: Real::from_int(8),
        im: Real::from_int(0),
    }
    .log2();
    assert_eq!(exact_log2.re, Real::from_int(3));
    assert!(!exact_log2.re.is_float());
    let exact_log10 = Complex {
        re: Real::from_int(1_000),
        im: Real::from_int(0),
    }
    .log10();
    assert_eq!(exact_log10.re, Real::from_int(3));
    assert!(!exact_log10.re.is_float());

    let float_positive = Complex {
        re: Real::from_float(6.0),
        im: Real::from_float(0.0),
    };
    let float_gamma = float_positive.gamma();
    assert!(float_gamma.re.is_float() && float_gamma.im.is_float());
    let log_gamma_approximation = float_positive.lgamma();
    assert!(log_gamma_approximation.re.is_float() && log_gamma_approximation.im.is_float());
    let float_log2 = Complex {
        re: Real::from_float(8.0),
        im: Real::from_float(0.0),
    }
    .log2();
    assert!(float_log2.re.is_float() && float_log2.im.is_float());
    let float_log10 = Complex {
        re: Real::from_float(1_000.0),
        im: Real::from_float(0.0),
    }
    .log10();
    assert!(float_log10.re.is_float() && float_log10.im.is_float());

    let exact_sign = Complex {
        re: Real::from_int(0),
        im: Real::from_int(-7),
    }
    .signum();
    assert_eq!(exact_sign.re, Real::from_int(0));
    assert_eq!(exact_sign.im, Real::from_int(-1));
    let exact_rat_sign = Complex {
        re: Real::from_rational(
            crate::RationalType::from_parts(1, 3).expect("nonzero denominator"),
        ),
        im: Real::zero(),
    }
    .signum();
    assert_eq!(exact_rat_sign.re, Real::one());
    assert_eq!(exact_rat_sign.im, Real::zero());
    assert!(exact_rat_sign.re.is_exact() && exact_rat_sign.im.is_exact());
    let float_sign = Complex {
        re: Real::from_float(0.0),
        im: Real::from_float(-7.0),
    }
    .signum();
    assert!(float_sign.re.is_float() && float_sign.im.is_float());

    // Float operand with integer degree 0 stays in the float tier for hermite.
    let float_h0 = n(2.0).hermite(&n(0));
    assert_eq!(float_h0, n(1.0));
    assert!(float_h0.is_float());
}

#[test]
fn gaussian_square_roots_use_checked_exact_components_and_safe_float_fallbacks() {
    let exact = c(3, 4).sqrt();
    assert_eq!(exact, c(2, 1));
    assert!(exact.is_int_ring());
    assert!(!exact.is_float());

    assert_eq!(c(-3, 4).sqrt(), c(1, 2));
    assert_eq!(c(-3, -4).sqrt(), c(1, -2));

    let large = c(3_000_000_000_000_i64, 4_000_000_000_000_i64).sqrt();
    assert_eq!(large, c(2_000_000, 1_000_000));
    assert!(large.is_int_ring());
    assert!(!large.is_float());

    let wider = c(8_990_000_000_000_000_000_i64, 600_000_000_000_000_000_i64).sqrt();
    assert_eq!(wider, c(3_000_000_000_i64, 100_000_000_i64));
    assert!(wider.is_int_ring());
    assert!(!wider.is_float());

    let negative_axis = c(-4, 0).sqrt();
    assert_eq!(negative_axis, c(0, 2));
    assert!(negative_axis.is_int_ring());
    assert_eq!(c(-4, -0.0).sqrt(), c(0, -2));

    let minimum_axis = c(i64::MIN, 0).sqrt();
    assert!(minimum_axis.is_finite());
    let (_, minimum_imaginary) = minimum_axis.components();
    assert!(
        minimum_imaginary.is_float(),
        "native finite fallback is approximate"
    );
    let maximum_axis = c(i64::MAX, 0).sqrt();
    assert!(maximum_axis.is_finite());
    assert!(maximum_axis.is_float());

    for value in [c(i64::MIN, i64::MIN), c(i64::MAX, i64::MAX)] {
        let result = value.sqrt();
        assert!(result.is_finite());
        assert!(!result.is_exact());
    }

    let signed_float = c(-4.0, -0.0).sqrt();
    let (real, imaginary) = signed_float.components();
    assert!(real.is_float() && imaginary.is_float());
    assert_eq!(imaginary.to_f64().to_bits(), (-2.0_f64).to_bits());
}

#[test]
fn rational_complex_roots_stay_exact_when_they_fit_and_fall_back_otherwise() {
    let unit = c(r(3, 5), r(4, 5)).abs();
    assert_eq!(unit, n(1));
    assert!(!unit.is_float());

    // (1/2 + i)^2 = -3/4 + i.
    let root = c(r(-3, 4), 1).sqrt();
    assert_eq!(root, c(r(1, 2), 1));
    assert!(root.is_exact());

    // Squared components exceed the native rational capacity.
    let large = r(1_i64 << 40, 3);
    for value in [c(large.clone(), large.clone()), c(-&large, large)] {
        let modulus = value.abs();
        assert!(modulus.is_finite() && modulus.is_float());
        let principal = value.sqrt();
        assert!(principal.is_finite() && !principal.is_exact());
    }
}

#[test]
fn rational_inputs_do_not_gain_integer_only_function_cells() {
    let half = r(1, 2);
    assert!(
        half.sin().is_float(),
        "NumAnaFis evaluates finite rational sine"
    );
    assert!(half.sqrt().is_rational() || half.sqrt().is_float());
    assert!(
        !half.sqrt().is_int(),
        "rational square root is not an integer tag"
    );
}

#[test]
fn exact_powers_project_to_floats_when_capacity_is_exceeded() {
    assert_eq!(n(3).pow(&n(39)), n(4_052_555_153_018_976_267_i64));
    assert!(!n(3).pow(&n(39)).is_float());
    let wide = n(2).pow(&n(64));
    assert!(wide.is_float());
    assert_eq!(wide.to_f64().to_bits(), 1.0_f64.to_bits() + (64 << 52));
    assert!(n(3).pow(&n(50)).is_float());
    assert!(n(2).pow(&n(-70)).is_float() && n(2).pow(&n(-70)).is_positive());
    assert_eq!(r(2, 3).pow(&n(-3)), r(27, 8));
    assert!(r(1, 3).pow(&n(50)).is_float());
    assert!(
        Real::from_rational(crate::RationalType::from_parts(1, 3).expect("nonzero denominator"))
            .pow(&Real::from_int(50))
            .is_float()
    );
    assert!(n(0).pow(&n(-1)).is_infinite());
    let gaussian = c(r(1, 3), 1).pow(&n(40));
    assert!(gaussian.is_finite() && gaussian.re().is_float());
    assert_eq!(c(3, 4).pow(&n(2)), c(-7, 24));
    assert!(c(1, 1).pow(&n(200)).re().is_float());
    assert_eq!(n(2).checked_pow(&n(64)), None);
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "One table covers the scalar Numeric contracts"
)]
fn component_step_selection_and_remainder_methods_cover_all_scalar_types() {
    use crate::{Complex as ComplexType, Numeric};

    let f64_unary = [
        (Numeric::re(&-3.5_f64), -3.5),
        (Numeric::im(&-3.5_f64), 0.0),
        (Numeric::conj(&-3.5_f64), -3.5),
        (Numeric::heaviside(&-2.0_f64), 0.0),
        (Numeric::heaviside(&0.0_f64), 0.5),
        (Numeric::heaviside(&-0.0_f64), 0.5),
        (Numeric::heaviside(&2.0_f64), 1.0),
    ];
    for (got, expected) in f64_unary {
        assert_eq!(got, expected);
    }
    assert!(Numeric::heaviside(&f64::NAN).is_nan());
    assert_eq!(Numeric::heaviside(&0.0_f32), 0.5_f32);

    let f64_binary: [(f64, f64); 16] = [
        (Numeric::max(&-2.0_f64, &3.0_f64), 3.0),
        (Numeric::min(&-2.0_f64, &3.0_f64), -2.0),
        (Numeric::max(&-0.0_f64, &0.0_f64), 0.0),
        (Numeric::min(&0.0_f64, &-0.0_f64), -0.0),
        (Numeric::clamp(&5.0_f64, &0.0_f64, &2.0_f64), 2.0),
        (Numeric::clamp(&-3.0_f64, &0.0_f64, &2.0_f64), 0.0),
        (Numeric::clamp(&1.5_f64, &0.0_f64, &2.0_f64), 1.5),
        (Numeric::modulo(&7.0_f64, &3.0_f64), 1.0),
        (Numeric::modulo(&-7.0_f64, &3.0_f64), 2.0),
        (Numeric::modulo(&7.0_f64, &-3.0_f64), -2.0),
        (Numeric::modulo(&-7.0_f64, &-3.0_f64), -1.0),
        (Numeric::modulo(&6.0_f64, &3.0_f64), 0.0),
        (Numeric::rem(&7.0_f64, &3.0_f64), 1.0),
        (Numeric::rem(&-7.0_f64, &3.0_f64), -1.0),
        (Numeric::rem(&7.0_f64, &-3.0_f64), 1.0),
        (Numeric::rem(&-7.0_f64, &-3.0_f64), -1.0),
    ];
    for (got, expected) in f64_binary {
        assert_eq!(got.to_bits(), expected.to_bits());
    }
    let f64_nans = [
        Numeric::max(&f64::NAN, &1.0_f64),
        Numeric::min(&1.0_f64, &f64::NAN),
        Numeric::clamp(&f64::NAN, &0.0_f64, &1.0_f64),
        Numeric::modulo(&7.0_f64, &0.0_f64),
        Numeric::rem(&7.0_f64, &0.0_f64),
    ];
    for value in f64_nans {
        assert!(value.is_nan());
    }

    // Complex<f64> contracts.
    let z = ComplexType::new(3.0_f64, -4.0_f64);
    let complex_values = [
        (Numeric::re(&z), ComplexType::new(3.0, 0.0)),
        (Numeric::im(&z), ComplexType::new(-4.0, 0.0)),
        (Numeric::conj(&z), ComplexType::new(3.0, 4.0)),
        (
            Numeric::modulo(
                &ComplexType::new(-7.0_f64, 0.0),
                &ComplexType::new(3.0, 0.0),
            ),
            ComplexType::new(2.0, 0.0),
        ),
        (
            Numeric::heaviside(&ComplexType::new(0.0_f64, 0.0)),
            ComplexType::new(0.5, 0.0),
        ),
    ];
    for (got, expected) in complex_values {
        assert_eq!(got, expected);
    }
    let complex_nans = [
        Numeric::heaviside(&z),
        Numeric::max(&z, &ComplexType::new(1.0, 0.0)),
        Numeric::min(&z, &ComplexType::new(1.0, 0.0)),
        Numeric::clamp(&z, &ComplexType::new(0.0, 0.0), &ComplexType::new(1.0, 0.0)),
        Numeric::modulo(&z, &ComplexType::new(2.0, 0.0)),
        Numeric::rem(&z, &ComplexType::new(2.0, 0.0)),
    ];
    for value in complex_nans {
        assert!(value.re.is_nan());
    }

    // Exact Real and Number contracts.
    let number_values = [
        (n(0).heaviside(), r(1, 2)),
        (n(-5).heaviside(), n(0)),
        (r(2, 5).heaviside(), n(1)),
        (c(3, -4).re(), n(3)),
        (c(3, -4).im(), n(-4)),
        (c(3, -4).conj(), c(3, 4)),
        (r(1, 2).max(&r(2, 3)), r(2, 3)),
        (r(1, 2).min(&r(2, 3)), r(1, 2)),
        (r(3, 2).clamp(&n(0), &n(1)), n(1)),
        (n(-7).modulo(&n(3)), n(2)),
        (r(5, 2).modulo(&n(1)), r(1, 2)),
        (n(-7).rem(&n(3)), n(-1)),
        (r(-5, 2).rem(&n(1)), r(-1, 2)),
    ];
    for (got, expected) in number_values {
        assert_eq!(got, expected);
    }
    assert!(n(0).heaviside().is_exact());
    assert!(c(3, -4).re().is_real() && c(3, -4).im().is_real());
    let number_nans = [
        c(1, 2).heaviside(),
        n(7).modulo(&n(0)),
        n(7).rem(&n(0)),
        c(1, 1).max(&n(0)),
        c(1, 1).modulo(&n(2)),
    ];
    for value in number_nans {
        assert!(value.is_nan());
    }
    assert_eq!(
        Real::from_int(0).heaviside(),
        Real::from_rational(crate::RationalType::new(1, 2).expect("nonzero denominator"))
    );
}

#[test]
fn real_only_and_remainder_methods_preserve_tiers_signs_and_nan_contracts() {
    use crate::{Complex as ComplexType, Numeric};

    // Consistency edge cases: exact i64::MIN modulo, symmetric signed-zero max/min,
    // full (NaN, NaN) on complex real-axis failures, float-zero tier preservation, and ±inf modulo.
    assert_eq!(
        Real::from_int(i64::MIN).modulo(&Real::from_int(-1)),
        Real::zero()
    );
    assert!(
        !Real::from_int(i64::MIN)
            .modulo(&Real::from_int(-1))
            .is_float()
    );
    assert_eq!(
        Real::from_int(i64::MIN).modulo(&Real::from_int(3)),
        Real::from_int(1)
    );
    assert_eq!(
        Real::from_int(i64::MIN).modulo(&Real::from_int(-3)),
        Real::from_int(-2)
    );

    let neg_zero = Real::from_float(-0.0);
    assert_eq!(neg_zero.max(&Real::zero()), Real::zero());
    assert!(!neg_zero.max(&Real::zero()).is_float());
    assert_eq!(Real::zero().max(&neg_zero), Real::zero());
    assert_eq!(
        Real::zero().min(&neg_zero).to_f64().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(
        neg_zero.min(&Real::zero()).to_f64().to_bits(),
        (-0.0_f64).to_bits()
    );

    assert_eq!(
        Numeric::modulo(&-0.0_f64, &f64::INFINITY).to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        Numeric::modulo(&-0.0_f64, &f64::NEG_INFINITY).to_bits(),
        (-0.0_f64).to_bits()
    );

    let nan_mod = Numeric::modulo(
        &ComplexType::new(7.0_f64, 0.0),
        &ComplexType::new(0.0_f64, 0.0),
    );
    assert!(nan_mod.re.is_nan() && nan_mod.im.is_nan());
    let nan_step = Numeric::heaviside(&ComplexType::new(f64::NAN, 0.0));
    assert!(nan_step.re.is_nan() && nan_step.im.is_nan());

    let approx_axis_zero = Complex {
        re: Real::from_int(0),
        im: Real::from_float(-0.0),
    };
    let approx_step = approx_axis_zero.heaviside();
    assert!(approx_step.re.is_float() && approx_step.im.is_float());
    assert_eq!(approx_step.re, Real::from_float(0.5));
    assert!(c(0, -0.0).heaviside().is_float());
    assert_eq!(c(0, -0.0).heaviside(), n(0.5));
    assert!(c(-7, -0.0).modulo(&n(3)).is_float());
    assert_eq!(c(-7, -0.0).modulo(&n(3)), n(2.0));
    assert!(c(-7, -0.0).rem(&n(3)).is_float());
    assert_eq!(c(-7, -0.0).rem(&n(3)), n(-1.0));
}

#[test]
fn rational_pole_neighbours_mixed_sqrt_and_tiny_modulo_keep_accuracy() {
    use crate::{Complex as ComplexType, Numeric};

    // Tiny negative dividend rounds to divisor rather than snapping to zero.
    assert_eq!(Numeric::modulo(&-1e-17_f64, &1.0), 1.0);
    assert_eq!(Numeric::modulo(&1e-17_f64, &-1.0), -1.0);

    // Mixed-tier complex sqrt delegates to the scaled native kernel without overflow.
    let huge_mixed = Complex {
        re: Real::from_float(1e308),
        im: Real::from_int(1),
    };
    let got_sqrt = huge_mixed.sqrt();
    let expected_sqrt = Numeric::sqrt(&ComplexType {
        re: 1e308_f64,
        im: 1.0_f64,
    });
    assert_eq!(got_sqrt.re.to_f64().to_bits(), expected_sqrt.re.to_bits());
    assert_eq!(got_sqrt.im.to_f64().to_bits(), expected_sqrt.im.to_bits());

    // Rational neighbours of ±1 keep their exact distance to the singularity/branch.
    let near_below = Real::from_rational(
        crate::RationalType::from_parts((1_i64 << 62) - 1, 1_u64 << 62)
            .expect("nonzero denominator"),
    );
    let near_above = Real::from_rational(
        crate::RationalType::from_parts((1_i64 << 62) + 1, 1_u64 << 62)
            .expect("nonzero denominator"),
    );
    let expected_atanh = 0.5 * Numeric::ln(&f64::from_bits(0x43e0_0000_0000_0000));
    let expected_root = Numeric::sqrt(&f64::from_bits(0x3c20_0000_0000_0000));
    assert!((near_below.atanh().to_f64() - expected_atanh).abs() < 1e-13);
    assert!(near_above.atanh().is_nan());
    assert!((near_above.acoth().to_f64() - expected_atanh).abs() < 1e-13);
    assert!(near_below.acoth().is_nan());
    assert!((near_above.asec().to_f64() - expected_root).abs() < 1e-22);
    assert!(near_below.asec().is_nan());
    assert!((near_below.asech().to_f64() - expected_root).abs() < 1e-22);
    assert!(near_above.asech().is_nan());

    let cut_atanh = Complex {
        re: near_above.clone(),
        im: Real::zero(),
    }
    .atanh();
    assert!((cut_atanh.re.to_f64() - expected_atanh).abs() < 1e-13);
    assert!((cut_atanh.im.to_f64() - core::f64::consts::FRAC_PI_2).abs() < 1e-15);

    let cut_acoth = Complex {
        re: near_below.clone(),
        im: Real::zero(),
    }
    .acoth();
    assert!((cut_acoth.re.to_f64() - expected_atanh).abs() < 1e-13);
    assert!((cut_acoth.im.to_f64() + core::f64::consts::FRAC_PI_2).abs() < 1e-15);

    let float_acoth = Complex {
        re: near_above.clone(),
        im: Real::from_float(0.0),
    }
    .acoth();
    assert!((float_acoth.re.to_f64() - expected_atanh).abs() < 1e-13);
    assert_eq!(float_acoth.im.to_f64().to_bits(), (-0.0_f64).to_bits());

    let cut_asech = Complex {
        re: near_above,
        im: Real::zero(),
    }
    .asech();
    assert!(cut_asech.re.is_zero() && !cut_asech.re.is_float());
    assert!((cut_asech.im.to_f64() + expected_root).abs() < 1e-22);

    let float_asech = Complex {
        re: near_below,
        im: Real::from_float(0.0),
    }
    .asech();
    assert!((float_asech.re.to_f64() - expected_root).abs() < 1e-22);
    assert_eq!(float_asech.im.to_f64().to_bits(), (-0.0_f64).to_bits());
}
