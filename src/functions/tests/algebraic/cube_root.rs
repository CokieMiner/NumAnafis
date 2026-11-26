//! Cube roots: real and complex `cbrt` against exact references, the
//! binary32 kernels against the binary64 ones, special values, and complex
//! roots with one component far below the other.
//!
//! A root $y$ of $x$ is checked through its residual $y^3 - x$, the exact sum
//! of product words, so $y - \sqrt[3]{x} = (y^3 - x)/(3y^2)$ to first order;
//! for a complex root the residual is taken per component.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    CubeRoot,
    support::{
        CASES, accurate_sum, any32, any64, binade32, binade64, double_distance, double_quotient,
        double_root, exact_product, same32, same64, ulp, ulp32, within32,
    },
};

/// `|y - x^(1/3)|` through the residual $y^3 - x$, the exact sum of four
/// product words and $x$, over $y^2 + y x^{1/3} + x^{2/3} \approx 3y^2$.
fn cube_root_distance(value: f64, root: f64) -> f64 {
    let (square, square_error) = exact_product(root, root);
    let (high, high_error) = exact_product(root, square);
    let (low, low_error) = exact_product(root, square_error);
    let residual = accurate_sum([high, high_error, low, low_error, -value]);
    residual.abs() / (3.0 * square)
}

/// The four words of $pq$ for a value $p$ and an exact square $q$.
fn cube_words(factor: f64, (square, square_error): (f64, f64)) -> [f64; 4] {
    let (high, high_error) = exact_product(factor, square);
    let (low, low_error) = exact_product(factor, square_error);
    [high, high_error, low, low_error]
}

/// The components of $w - \sqrt[3]{z}$ for a computed root $w = a + ib$, to a
/// relative $|w - \sqrt[3]{z}|/|w|$: the exact residual
/// $w^3 - z = (a^3 - 3ab^2 - x) + i(3a^2b - b^3 - y)$ over $3w^2$.
fn complex_cube_root_error(value: Complex<f64>, root: Complex<f64>) -> [f64; 2] {
    let (a, b) = (root.re, root.im);
    let (a_square, b_square) = (exact_product(a, a), exact_product(b, b));
    let [a0, a1, a2, a3] = cube_words(a, a_square);
    let [p0, p1, p2, p3] = cube_words(a, b_square);
    let [q0, q1, q2, q3] = cube_words(b, a_square);
    let [b0, b1, b2, b3] = cube_words(b, b_square);
    let real = accurate_sum([
        a0,
        a1,
        a2,
        a3,
        -2.0 * p0,
        -p0,
        -2.0 * p1,
        -p1,
        -2.0 * p2,
        -p2,
        -2.0 * p3,
        -p3,
        -value.re,
    ]);
    let imaginary = accurate_sum([
        2.0 * q0,
        q0,
        2.0 * q1,
        q1,
        2.0 * q2,
        q2,
        2.0 * q3,
        q3,
        -b0,
        -b1,
        -b2,
        -b3,
        -value.im,
    ]);
    let (slope_re, slope_im) = (3.0 * a.mul_add(a, -b * b), 6.0 * a * b);
    let scale = slope_re.mul_add(slope_re, slope_im * slope_im);
    [
        real.mul_add(slope_re, imaginary * slope_im) / scale,
        imaginary.mul_add(slope_re, -real * slope_im) / scale,
    ]
}

/// A double word for the cube root of a positive `value`, to about
/// $2^{-100}$ relative: the rounded root corrected by its exact residual.
fn double_cube_root(value: f64) -> (f64, f64) {
    let root = value.cbrt();
    let square = exact_product(root, root);
    let [high, high_error, low, low_error] = cube_words(root, square);
    let residual = accurate_sum([high, high_error, low, low_error, -value]);
    (root, -residual / (3.0 * square.0))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Exponents in $[-960, 959]$ with every residue modulo 3; subnormals
    /// through $\sqrt[3]{x}\thinspace 2^{18}$, the root of $x 2^{54}$ (both
    /// scalings exact); and exact cubes below $2^{53}$.
    #[test]
    fn binary64_cbrt_is_odd_and_stays_within_its_bound(
        value in binade64(-960..960),
        subnormal_word in 1..1_u64 << 52,
        integer in 1..208_064_u32,
    ) {
        let root = CubeRoot::cbrt(value);
        let ulps = cube_root_distance(value, root) / ulp(root);
        prop_assert!(ulps <= 0.500_000_001, "{root}: {ulps} ulp");
        prop_assert!(same64(CubeRoot::cbrt(-value), -root));
        let subnormal = f64::from_bits(subnormal_word);
        let lifted_root = CubeRoot::cbrt(subnormal) * f64::from_bits(0x4110_0000_0000_0000);
        let scaled = subnormal * f64::from_bits(0x4350_0000_0000_0000);
        let lifted_ulps = cube_root_distance(scaled, lifted_root) / ulp(lifted_root);
        prop_assert!(lifted_ulps <= 0.500_000_001, "{subnormal:e}: {lifted_ulps} ulp");
        let cube = f64::from(integer).powi(3);
        prop_assert!(same64(CubeRoot::cbrt(cube), f64::from(integer)));
    }

    #[test]
    fn binary32_cbrt_rounds_once_in_binary64(value in any32()) {
        if value.is_finite() && value != 0.0 {
            let root = CubeRoot::cbrt(value);
            let distance = cube_root_distance(f64::from(value), f64::from(root));
            prop_assert!(distance <= 0.500_000_02 * ulp32(f64::from(root)), "{root:e}");
        }
    }

    /// On the real axis the complex root is the real one, with the zero, for
    /// every real part.
    #[test]
    fn complex_cbrt_takes_the_real_root_on_the_real_axis(value in any64()) {
        let result = CubeRoot::cbrt(Complex { re: value, im: 0.0 });
        prop_assert!(same64(result.re, CubeRoot::cbrt(value)) && result.im.to_bits() == 0);
    }

    /// Random operands, near the axes, and with one component far below the
    /// other, in both orders: conjugation bit for bit, the principal branch,
    /// and the bound; scaling by $2^{3k}$ scales the root by $2^k$.
    #[test]
    fn binary64_complex_cbrt_stays_within_its_bound(
        first in binade64(-32..32),
        other in binade64(-32..32),
        word in any::<u64>(),
        kind in 0..3_u8,
    ) {
        let second = match kind {
            0 => other,
            1 => first * f64::from_bits(0x3ce0_0000_0000_0000 | (word >> 12)),
            _ => first * f64::from_bits(0x2d40_0000_0000_0000 | (word >> 12)),
        };
        for (re, im) in [(first, second), (second, first)] {
            for third in [0_i64, 200, -200, 320, -320] {
                let up = f64::from_bits((1023 + 3 * third).cast_unsigned() << 52);
                let down = f64::from_bits((1023 - 3 * third).cast_unsigned() << 52);
                let root_down = f64::from_bits((1023 - third).cast_unsigned() << 52);
                let value = Complex { re: re * up, im: im * up };
                // Only exact scalings: a component pushed into the subnormal
                // range is a different operand.
                if (value.re * down).to_bits() == re.to_bits() && (value.im * down).to_bits() == im.to_bits() {
                    let scaled = CubeRoot::cbrt(value);
                    let conjugate = CubeRoot::cbrt(Complex { re: value.re, im: -value.im });
                    prop_assert!(same64(conjugate.re, scaled.re) && same64(conjugate.im, -scaled.im));
                    let root = Complex { re: scaled.re * root_down, im: scaled.im * root_down };
                    prop_assert!(root.re > 0.0 && root.im.is_sign_negative() == im.is_sign_negative());
                    let errors = complex_cube_root_error(Complex { re, im }, root);
                    for (error, part) in errors.into_iter().zip([root.re, root.im]) {
                        let ulps = error.abs() / ulp(part);
                        prop_assert!(ulps <= 0.500_000_001, "scaled {third}: {root:?}: {ulps} ulp");
                    }
                }
            }
        }
    }

    /// Within $0.5 + 2^{-22}$ binary32 ULP of the binary64 root, for every
    /// operand and for moderate ones; on the real axis the binary32 root is
    /// the real one with the zero.
    #[test]
    fn binary32_complex_cbrt_stays_within_its_bound_of_binary64(
        (re, im) in prop_oneof![(any32(), any32()), (binade32(-32..32), binade32(-32..32))],
    ) {
        let narrow = Complex { re, im };
        let computed = CubeRoot::cbrt(narrow);
        let reference = CubeRoot::cbrt(Complex { re: f64::from(re), im: f64::from(im) });
        let excess = f64::from_bits(0x3e90_0000_0000_0000);
        for (value, exact) in [(computed.re, reference.re), (computed.im, reference.im)] {
            prop_assert!(within32(value, exact, excess), "{value} vs {exact}");
        }
        let axis = CubeRoot::cbrt(Complex { re, im: -0.0_f32 });
        prop_assert!(same32(axis.re, CubeRoot::cbrt(re)) && axis.im.to_bits() == (-0.0_f32).to_bits());
    }

}

#[test]
fn special_values_follow_the_real_root_and_the_limits() {
    for value in [0.0_f64, -0.0, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(CubeRoot::cbrt(value).to_bits(), value.to_bits());
    }
    assert!(CubeRoot::cbrt(f64::NAN).is_nan());
    assert_eq!(CubeRoot::cbrt(-27.0_f64), -3.0);
    assert_eq!(
        CubeRoot::cbrt(f64::from_bits(1)),
        f64::from_bits(0x2990_0000_0000_0000)
    );
    for value in [0.0_f32, -0.0, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(CubeRoot::cbrt(value).to_bits(), value.to_bits());
    }
    assert!(CubeRoot::cbrt(f32::NAN).is_nan());
    assert_eq!(CubeRoot::cbrt(-27.0_f32), -3.0);

    let root = |re: f64, im: f64| CubeRoot::cbrt(Complex { re, im });
    let bits = |value: Complex<f64>| (value.re.to_bits(), value.im.to_bits());
    let pair = |re: f64, im: f64| (re.to_bits(), im.to_bits());
    // The real root on the real axis, keeping the zero.
    assert_eq!(bits(root(8.0, 0.0)), pair(2.0, 0.0));
    assert_eq!(bits(root(-8.0, 0.0)), pair(-2.0, 0.0));
    assert_eq!(bits(root(-8.0, -0.0)), pair(-2.0, -0.0));
    assert_eq!(bits(root(-0.0, 0.0)), pair(-0.0, 0.0));
    assert_eq!(bits(root(0.0, -0.0)), pair(0.0, -0.0));
    assert_eq!(
        bits(root(f64::NEG_INFINITY, 0.0)),
        pair(f64::NEG_INFINITY, 0.0)
    );
    let axis = root(f64::NAN, -0.0);
    assert!(axis.re.is_nan() && axis.im.to_bits() == (-0.0_f64).to_bits());
    // The principal root off the axis.
    assert_eq!(bits(root(-2.0, 2.0)), pair(1.0, 1.0));
    assert_eq!(bits(root(-2.0, -2.0)), pair(1.0, -1.0));
    assert_eq!(bits(root(0.0, 8.0)), pair(3.0_f64.sqrt(), 1.0));
    assert_eq!(bits(root(-0.0, -8.0)), pair(3.0_f64.sqrt(), -1.0));
    assert_eq!(
        bits(root(-8.0, f64::from_bits(1))),
        pair(1.0, 3.0_f64.sqrt())
    );
    assert_eq!(bits(root(2.0, 11.0)), pair(2.0, 1.0));
    assert_eq!(bits(root(2.0, -11.0)), pair(2.0, -1.0));
    // Infinities and NaN.
    assert_eq!(
        bits(root(f64::NAN, f64::NEG_INFINITY)),
        pair(f64::INFINITY, f64::NEG_INFINITY)
    );
    assert_eq!(
        bits(root(-3.0, f64::INFINITY)),
        pair(f64::INFINITY, f64::INFINITY)
    );
    assert_eq!(bits(root(f64::INFINITY, -1.0)), pair(f64::INFINITY, -0.0));
    assert_eq!(
        bits(root(f64::NEG_INFINITY, -1.0)),
        pair(f64::INFINITY, f64::NEG_INFINITY)
    );
    let open = root(f64::NEG_INFINITY, f64::NAN);
    assert!(open.re == f64::INFINITY && open.im.is_nan());
    for (re, im) in [(1.0, f64::NAN), (f64::NAN, 1.0), (f64::NAN, f64::NAN)] {
        let result = root(re, im);
        assert!(result.re.is_nan() && result.im.is_nan(), "({re}, {im})");
    }
    let narrow = CubeRoot::cbrt(Complex {
        re: -2.0_f32,
        im: -2.0,
    });
    assert_eq!(
        (narrow.re.to_bits(), narrow.im.to_bits()),
        (1.0_f32.to_bits(), (-1.0_f32).to_bits())
    );
    let limit = CubeRoot::cbrt(Complex {
        re: f32::NEG_INFINITY,
        im: 1.0,
    });
    assert!(limit.re == f32::INFINITY && limit.im == f32::INFINITY);
}

/// One component below $2^{-450}$ of the other, to a relative $2^{-900}$: for
/// $x > 0$, $(\rho, y/(3\rho^2))$ with $\rho$ the cube root of $x$; for $x < 0$,
/// $\rho(1/2, \sqrt3/2)$ with $\rho$ the cube root of $|x|$; for a negligible
/// $x$, $\rho(\sqrt3/2, 1/2)$ with $\rho$ the cube root of $|y|$.
#[test]
fn complex_cbrt_keeps_components_far_below_the_other() {
    let (slant, slant_low) = double_root((0.75, 0.0));
    let turned = |(root, correction): (f64, f64)| {
        let (product, error) = exact_product(root, slant);
        (
            product,
            correction.mul_add(slant, root.mul_add(slant_low, error)),
        )
    };
    for (re, im) in [
        (
            5.706_884_956_442_453e176_f64,
            -9.171_408_536_831_231e-151_f64,
        ),
        (6.764_744_317_166_15e151, 3.638_803_672_545e-232),
        (1.234_567_891_234_5e-120, -7.5e-300),
        (3.000_000_000_000_1e-300, 4.9e-310),
        // A subnormal imaginary part of the root.
        (1.5e9, 3.7e-307),
        (-2.103_723_137_306_052_2e159, 1.312_002_508_752_343e-167),
        (-7.1e-170, -2.2e-320),
        (4.2e-180, 6.3e-15),
        (-9.9e10, -3.3e250),
        (0.0, 5.123_456_789e100),
        (-0.0, -7.7e-310),
    ] {
        let result = CubeRoot::cbrt(Complex { re, im });
        assert_eq!(
            result.im.is_sign_negative(),
            im.is_sign_negative(),
            "({re}, {im})"
        );
        // The root of a subnormal modulus from that of 2^600 times it.
        let larger = re.abs().max(im.abs());
        let modulus = if larger < f64::MIN_POSITIVE {
            let (high, low) = double_cube_root(larger * f64::from_bits(0x6570_0000_0000_0000));
            let lower = f64::from_bits(0x3370_0000_0000_0000);
            (high * lower, low * lower)
        } else {
            double_cube_root(larger)
        };
        let half = (0.5 * modulus.0, 0.5 * modulus.1);
        let (real, imaginary, lift) = if im.abs() > re.abs() {
            (turned(modulus), half, 1.0)
        } else if re < 0.0 {
            (half, turned(modulus), 1.0)
        } else {
            // y/(3 rho^2) at 2^600 y, which is normal.
            let lift = f64::from_bits(0x6570_0000_0000_0000);
            let (square, square_error) = exact_product(modulus.0, modulus.0);
            let square_low = (2.0 * modulus.0).mul_add(modulus.1, square_error);
            let quotient = double_quotient((im.abs() * lift, 0.0), (square, square_low));
            (modulus, double_quotient(quotient, (3.0, 0.0)), lift)
        };
        let real_ulps = double_distance(result.re, real);
        assert!(
            real_ulps <= 0.515_625_001,
            "({re}, {im}): {} vs {real:?}: {real_ulps} ulp",
            result.re
        );
        // The computed part times 2^600 is exact, and its ulp is scaled too.
        let lifted = result.im.abs() * lift;
        let imaginary_ulps =
            accurate_sum([lifted, -imaginary.0, -imaginary.1]).abs() / (ulp(result.im) * lift);
        let bound = if result.im.abs() < f64::MIN_POSITIVE {
            0.757_812_501
        } else {
            0.515_625_001
        };
        assert!(
            imaginary_ulps <= bound,
            "({re}, {im}): {} vs {imaginary:?}: {imaginary_ulps} ulp",
            result.im
        );
    }
}
