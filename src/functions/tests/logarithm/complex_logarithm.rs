//! Complex logarithm kernels: Annex G special values, conjugate symmetry, the
//! real axis, the real part against the real kernels, and the binary32
//! kernels against the binary64 ones.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, LN_10, PI};

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    Arctangent, ComplexLogarithm, Hypotenuse, Logarithm,
    support::{CASES, any32, any64, binade64, near_circle32, same32, same64, ulp, within32},
};

/// $\ln z$, $\log_{2} z$, $\log_{10} z$ of a binary64 operand.
fn all64(re: f64, im: f64) -> [Complex<f64>; 3] {
    let z = Complex { re, im };
    [
        ComplexLogarithm::ln(z),
        ComplexLogarithm::log2(z),
        ComplexLogarithm::log10(z),
    ]
}

/// Equal components, or both NaN.
fn same(left: Complex<f64>, right: Complex<f64>) -> bool {
    same64(left.re, right.re) && same64(left.im, right.im)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// For every operand: $\log\bar z = \overline{\log z}$ bit for bit, and the
    /// imaginary part of $\ln z$ is $\operatorname{atan2}(y, x)$.
    #[test]
    fn logarithms_are_conjugate_symmetric_with_the_angle_of_atan2(re in any64(), im in any64()) {
        for (value, mirror) in all64(re, im).into_iter().zip(all64(re, -im)) {
            prop_assert!(same64(value.re, mirror.re) && same64(value.im, -mirror.im));
        }
        let angle = ComplexLogarithm::ln(Complex { re, im }).im;
        prop_assert!(same64(angle, Arctangent::atan2(im, re)));
        let shifted = ComplexLogarithm::ln_1p(Complex { re, im });
        let mirror = ComplexLogarithm::ln_1p(Complex { re, im: -im });
        prop_assert!(same64(shifted.re, mirror.re) && same64(shifted.im, -mirror.im));
    }

    /// On the real axis the real logarithms, bit for bit; off it, away from
    /// $|z| = 1$, the real part against $\ln$ of the rounded modulus.
    #[test]
    fn real_part_agrees_with_the_real_logarithms(re in binade64(-1000..1000), im in binade64(-1000..1000)) {
        let [natural, binary, decimal] = all64(re.abs(), 0.0);
        prop_assert!(same64(natural.re, Logarithm::ln(re.abs())) && same64(natural.im, 0.0));
        prop_assert!(same64(binary.re, Logarithm::log2(re.abs())));
        prop_assert!(same64(decimal.re, Logarithm::log10(re.abs())));
        let modulus = Hypotenuse::hypot(re, im);
        if !(0.5..2.0).contains(&modulus) {
            let reference = Logarithm::ln(modulus);
            let value = ComplexLogarithm::ln(Complex { re, im }).re;
            prop_assert!((value - reference).abs() <= 2.0 * ulp(reference));
        }
    }

    /// Where $1 + x$ is exact, `ln_1p` is `ln` of $1 + z$ bit for bit; on the
    /// real axis with $x > -1/2$ it is the real `ln_1p`.
    #[test]
    fn ln_1p_follows_ln_of_one_plus_z(re in binade64(-64..64), im in binade64(-64..64)) {
        let value = ComplexLogarithm::ln_1p(Complex { re, im });
        if (-9_007_199_254_740_992.0..=-0.5).contains(&re) {
            let shifted = ComplexLogarithm::ln(Complex { re: 1.0 + re, im });
            prop_assert!(same(value, shifted));
        }
        if re > -0.5 {
            let axis = ComplexLogarithm::ln_1p(Complex { re, im: 0.0 });
            prop_assert!(same64(axis.re, Logarithm::ln_1p(re)) && same64(axis.im, 0.0));
        }
    }

    /// Within $0.5 + 2^{-18}$ binary32 ULP of the binary64 functions, for
    /// every operand and next to the circles $|z| = 1$ and $|1 + z| = 1$, where
    /// $|z|^2 - 1$ and $|1 + z|^2 - 1$ cancel; `ln_1p` is `ln` of $1 + z$ bit for
    /// bit where $1 + x$ is exact.
    #[test]
    fn binary32_logarithms_stay_within_their_bound_of_binary64(
        (re, im) in prop_oneof![(any32(), any32()), near_circle32()],
    ) {
        let narrow = Complex { re, im };
        let wide = Complex { re: f64::from(re), im: f64::from(im) };
        let shifted = Complex { re: re - 1.0, im };
        let shifted_wide = Complex { re: f64::from(re - 1.0), im: f64::from(im) };
        let excess = f64::from_bits(0x3ed0_0000_0000_0000);
        for (value, reference) in [
            (ComplexLogarithm::ln(narrow), ComplexLogarithm::ln(wide)),
            (ComplexLogarithm::log2(narrow), ComplexLogarithm::log2(wide)),
            (ComplexLogarithm::log10(narrow), ComplexLogarithm::log10(wide)),
            (ComplexLogarithm::ln_1p(narrow), ComplexLogarithm::ln_1p(wide)),
            (ComplexLogarithm::ln_1p(shifted), ComplexLogarithm::ln_1p(shifted_wide)),
        ] {
            prop_assert!(within32(value.re, reference.re, excess), "{value:?} against {reference:?}");
            prop_assert!(within32(value.im, reference.im, excess), "{value:?} against {reference:?}");
        }
        if (-2.0..=-0.5).contains(&re) {
            let value = ComplexLogarithm::ln_1p(narrow);
            let exact = ComplexLogarithm::ln(Complex { re: 1.0 + re, im });
            prop_assert!(same32(value.re, exact.re) && same32(value.im, exact.im));
        }
    }
}

#[test]
fn special_values_follow_annex_g() {
    let infinity = f64::INFINITY;
    for (re, im, real, imaginary) in [
        (-0.0, 0.0, -infinity, PI),
        (0.0, 0.0, -infinity, 0.0),
        (0.0, -0.0, -infinity, -0.0),
        (2.0, infinity, infinity, FRAC_PI_2),
        (-infinity, 1.0, infinity, PI),
        (infinity, 1.0, infinity, 0.0),
        (-infinity, infinity, infinity, 3.0 * FRAC_PI_4),
        (infinity, -infinity, infinity, -FRAC_PI_4),
        (infinity, f64::NAN, infinity, f64::NAN),
        (f64::NAN, infinity, infinity, f64::NAN),
        (1.0, f64::NAN, f64::NAN, f64::NAN),
        (f64::NAN, 1.0, f64::NAN, f64::NAN),
        (1.0, 0.0, 0.0, 0.0),
        (1.0, -0.0, 0.0, -0.0),
    ] {
        let [natural, binary, decimal] = all64(re, im);
        assert!(
            same64(natural.re, real) && same64(natural.im, imaginary),
            "ln({re}, {im})"
        );
        for (value, scale) in [(binary, LN_2), (decimal, LN_10)] {
            assert!(
                same64(value.re, real / scale)
                    || (value.re - real / scale).abs() <= ulp(real / scale),
                "re({re}, {im})"
            );
            assert!(
                same64(value.im, imaginary / scale)
                    || (value.im - imaginary / scale).abs() <= ulp(imaginary / scale),
                "im({re}, {im})"
            );
        }
    }
}

/// Next to the unit circle, $\ln|1 + d + iy| = (2d + d^2 + y^2)/2$ to first
/// order; next to zero, $\ln(1 + z) = z - z^2/2 + \dots$, so
/// $\operatorname{Re} = x + (y^2 - x^2)/2$ and $\operatorname{Im} = y - xy$.
#[test]
fn hard_cases_next_to_the_unit_circle_and_to_zero() {
    for (re, im, real) in [
        (
            1.0 + f64::EPSILON,
            0.0,
            f64::EPSILON - f64::EPSILON * f64::EPSILON / 2.0,
        ),
        (1.0, 1e-10, 5e-21),
        (1.0, 1e-200, 0.0),
    ] {
        let value = ComplexLogarithm::ln(Complex { re, im }).re;
        assert!(
            (value - real).abs() <= ulp(real).max(f64::from_bits(1)),
            "({re:e}, {im:e})"
        );
    }
    let value = ComplexLogarithm::ln_1p(Complex {
        re: 1e-10_f64,
        im: 1e-10,
    });
    assert!((value.re - 1e-10).abs() <= 2.0 * ulp(1e-10));
    assert!((value.im - (1e-10 - 1e-20)).abs() <= 2.0 * ulp(1e-10));
    let zero = ComplexLogarithm::ln_1p(Complex {
        re: -0.0_f64,
        im: 0.0,
    });
    assert!(same64(zero.re, -0.0) && same64(zero.im, 0.0));
}
