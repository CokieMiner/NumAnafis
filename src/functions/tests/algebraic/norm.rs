//! The Euclidean norm and the complex functions built on it: `hypot` and
//! complex `signum`, `sqrt`, and `rsqrt` against exact references, the
//! binary32 kernels against the binary64 ones, special values, and parts far
//! below each other.
//!
//! A norm $r$ of $(x, y)$ is checked through its residual
//! $r^2 - x^2 - y^2$, the exact sum of six words, so
//! $|r - \sqrt{S}| = |r^2 - S|/(r + \sqrt{S})$.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    ComplexNorm, Hypotenuse,
    support::{
        CASES, accurate_sum, binade64, double_distance, double_quotient, double_root,
        exact_product, ulp, ulp32,
    },
};

/// `|r - sqrt(x^2 + y^2)|` for moderate operands and a normal `r`.
fn norm_distance(left: f64, right: f64, computed: f64) -> f64 {
    let (left_square, left_error) = exact_product(left, left);
    let (right_square, right_error) = exact_product(right, right);
    let (square, square_error) = exact_product(computed, computed);
    let residual = accurate_sum([
        square,
        square_error,
        -left_square,
        -left_error,
        -right_square,
        -right_error,
    ]);
    // r + sqrt(S) = 2r up to a relative 2^-52, far below the tolerance.
    residual.abs() / (computed + computed)
}

/// Reference $(z/|z|, \sqrt z, 1/\sqrt z)$ components as double words, for
/// components whose squares are normal.
fn norm_references(re: f64, im: f64) -> [[(f64, f64); 2]; 3] {
    let (re_square, re_error) = exact_product(re, re);
    let (im_square, im_error) = exact_product(im, im);
    let sum = accurate_sum([re_square, re_error, im_square, im_error]);
    let sum_low = accurate_sum([re_square, re_error, im_square, im_error, -sum]);
    let modulus = double_root((sum, sum_low));
    let direction = [
        double_quotient((re, 0.0), modulus),
        double_quotient((im, 0.0), modulus),
    ];
    let half_sum = accurate_sum([re.abs(), modulus.0, modulus.1]);
    let half_low = accurate_sum([re.abs(), modulus.0, modulus.1, -half_sum]);
    let large = double_root((half_sum * 0.5, half_low * 0.5));
    let small = double_quotient((im.abs(), 0.0), (large.0 * 2.0, large.1 * 2.0));
    let (large_inverse, small_inverse) = (
        double_quotient(large, modulus),
        double_quotient(small, modulus),
    );
    let place = |major: (f64, f64), minor: (f64, f64), sign: f64| {
        let signed = |(high, low): (f64, f64)| {
            if sign.is_sign_negative() {
                (-high, -low)
            } else {
                (high, low)
            }
        };
        if re.is_sign_negative() {
            [minor, signed(major)]
        } else {
            [major, signed(minor)]
        }
    };
    [
        direction,
        place(large, small, im),
        place(large_inverse, small_inverse, -im),
    ]
}

/// The second operand from a draw: `other` itself (kind 0), or the first
/// times a random significand at $2^0$ with 40 random bits (kind 1: close
/// magnitudes), at $2^{-49}$ (kind 2: next to an axis), or at $2^{-543}$
/// (kind 3: one component far below the other).
fn companion(first: f64, other: f64, word: u64, kind: u8) -> f64 {
    match kind {
        0 => other,
        1 => first * f64::from_bits(0x3ff0_0000_0000_0000 | (word >> 24)),
        2 => first * f64::from_bits(0x3ce0_0000_0000_0000 | (word >> 12)),
        _ => first * f64::from_bits(0x1e00_0000_0000_0000 | (word >> 12)),
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Moderate operands, the second anywhere or close to the first in
    /// magnitude, at five scales: the moderate path and both rescalings.
    #[test]
    fn binary64_hypot_stays_within_its_bound(
        left in binade64(-32..32),
        other in binade64(-32..32),
        word in any::<u64>(),
        kind in 0..2_u8,
    ) {
        let right = companion(left, other, word, kind);
        for scale in [0_i64, 600, -600, 960, -960] {
            let up = f64::from_bits((1023 + scale).cast_unsigned() << 52);
            let down = f64::from_bits((1023 - scale).cast_unsigned() << 52);
            let norm = Hypotenuse::hypot(left * up, right * up);
            let ulps = norm_distance(left, right, norm * down) / ulp(norm * down);
            prop_assert!(ulps <= 0.500_000_001, "scale {scale}: {ulps} ulp");
        }
    }

    /// The norm of two subnormals is $r 2^{-1074}$ with $r$ the nearest integer
    /// to $\sqrt{N}$.
    #[test]
    fn binary64_hypot_rounds_subnormal_norms_exactly(left in 0..1_u64 << 52, word in any::<u64>()) {
        let right = (word >> 12) >> (left & 31);
        let norm = Hypotenuse::hypot(f64::from_bits(left), -f64::from_bits(right));
        let square = u128::from(left) * u128::from(left) + u128::from(right) * u128::from(right);
        let root = u128::from(norm.to_bits());
        let below = (2 * root).saturating_sub(1);
        prop_assert!(below * below < 4 * square && 4 * square < (2 * root + 1) * (2 * root + 1));
    }

    #[test]
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing moderate binary64 values gives moderate binary32 values"
    )]
    fn binary32_hypot_rounds_once_in_binary64(left in binade64(-32..32), right in binade64(-32..32)) {
        let (narrow_left, narrow_right) = (left as f32, right as f32);
        let norm = Hypotenuse::hypot(narrow_left, narrow_right);
        let distance = norm_distance(f64::from(narrow_left), f64::from(narrow_right), f64::from(norm));
        prop_assert!(distance <= 0.500_000_01 * ulp32(f64::from(norm)));
    }

    /// Random operands, near the axes, and with one component below
    /// $2^{-450}$ of the other, in both orders; scaling by $2^{2k}$ scales the
    /// root by $2^k$ and the reciprocal root by $2^{-k}$.
    #[test]
    fn binary64_complex_norm_functions_stay_within_their_bounds(
        first in binade64(-32..32),
        other in binade64(-32..32),
        word in any::<u64>(),
        kind in prop_oneof![Just(0_u8), Just(2), Just(3)],
    ) {
        let second = companion(first, other, word, kind);
        for (re, im) in [(first, second), (second, first)] {
            let references = norm_references(re, im);
            for half in [0_i64, 300, -300] {
                let up = f64::from_bits((1023 + 2 * half).cast_unsigned() << 52);
                let down = f64::from_bits((1023 - 2 * half).cast_unsigned() << 52);
                let root_down = f64::from_bits((1023 - half).cast_unsigned() << 52);
                let root_up = f64::from_bits((1023 + half).cast_unsigned() << 52);
                let value = Complex { re: re * up, im: im * up };
                // Only exact scalings: a component pushed into the subnormal
                // range is a different operand.
                if (value.re * down).to_bits() == re.to_bits() && (value.im * down).to_bits() == im.to_bits() {
                    let results = [
                        (ComplexNorm::signum(value), 1.0),
                        (ComplexNorm::sqrt(value), root_down),
                        (ComplexNorm::rsqrt(value), root_up),
                    ];
                    for ((result, unscale), reference) in results.into_iter().zip(references) {
                        for (computed, exact) in [result.re, result.im].into_iter().zip(reference) {
                            let ulps = double_distance(computed * unscale, exact);
                            prop_assert!(ulps <= 0.500_000_001, "scaled {half}: {computed} vs {exact:?}: {ulps} ulp");
                        }
                    }
                }
            }
        }
    }

    /// The binary64 kernel is within $2^{-28}$ binary32 ulp of the exact value.
    #[test]
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing moderate binary64 values gives moderate binary32 values"
    )]
    fn binary32_complex_norm_functions_round_once_in_binary64(re in binade64(-32..32), im in binade64(-32..32)) {
        let narrow = Complex { re: re as f32, im: im as f32 };
        let wide = Complex { re: f64::from(narrow.re), im: f64::from(narrow.im) };
        for (computed, reference) in [
            (ComplexNorm::signum(narrow), ComplexNorm::signum(wide)),
            (ComplexNorm::sqrt(narrow), ComplexNorm::sqrt(wide)),
            (ComplexNorm::rsqrt(narrow), ComplexNorm::rsqrt(wide)),
        ] {
            for (value, exact) in [(computed.re, reference.re), (computed.im, reference.im)] {
                prop_assert!((f64::from(value) - exact).abs() <= 0.500_000_1 * ulp32(exact), "{value} vs {exact}");
            }
        }
    }
}

#[test]
fn special_values_follow_ieee_and_annex_g() {
    let hypot64 = [
        (f64::INFINITY, f64::NAN, f64::INFINITY),
        (f64::NAN, f64::NEG_INFINITY, f64::INFINITY),
        (-f64::INFINITY, 1.0, f64::INFINITY),
        (-0.0, -0.0, 0.0),
        (-3.0, 0.0, 3.0),
        (3.0, 4.0, 5.0),
        (f64::MAX, f64::MAX, f64::INFINITY),
        (f64::MAX, 1.0, f64::MAX),
    ];
    for (left, right, expected) in hypot64 {
        assert_eq!(Hypotenuse::hypot(left, right).to_bits(), expected.to_bits());
    }
    assert!(Hypotenuse::hypot(f64::NAN, 1.0).is_nan());
    let hypot32 = [
        (f32::INFINITY, f32::NAN, f32::INFINITY),
        (-0.0, -0.0, 0.0),
        (f32::MAX, f32::MAX, f32::INFINITY),
        (3.0, 4.0, 5.0),
    ];
    for (left, right, expected) in hypot32 {
        assert_eq!(Hypotenuse::hypot(left, right).to_bits(), expected.to_bits());
    }
    assert!(Hypotenuse::hypot(f32::NAN, 1.0).is_nan());

    let bits = |value: Complex<f64>| (value.re.to_bits(), value.im.to_bits());
    let sqrt_cases = [
        (-4.0, 0.0, 0.0, 2.0),
        (-4.0, -0.0, 0.0, -2.0),
        (3.0, 4.0, 2.0, 1.0),
        (0.0, -0.0, 0.0, -0.0),
        (-0.0, 0.0, 0.0, 0.0),
        (f64::NAN, f64::INFINITY, f64::INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, 1.0, 0.0, f64::INFINITY),
        (f64::INFINITY, -1.0, f64::INFINITY, -0.0),
    ];
    for (re, im, exp_re, exp_im) in sqrt_cases {
        assert_eq!(
            bits(ComplexNorm::sqrt(Complex { re, im })),
            (exp_re.to_bits(), exp_im.to_bits())
        );
    }
    let root = ComplexNorm::sqrt(Complex {
        re: 1.0,
        im: f64::NAN,
    });
    assert!(root.re.is_nan() && root.im.is_nan());
    let root_nan_re = ComplexNorm::sqrt(Complex {
        re: f64::NAN,
        im: 1.0,
    });
    assert!(root_nan_re.re.is_nan() && root_nan_re.im.is_nan());

    let recip_cases: [(f64, f64, f64, f64); 2] = [(4.0, 0.0, 0.5, -0.0), (-4.0, 0.0, 0.0, -0.5)];
    for (re, im, exp_re, exp_im) in recip_cases {
        assert_eq!(
            bits(ComplexNorm::rsqrt(Complex { re, im })),
            (exp_re.to_bits(), exp_im.to_bits())
        );
    }
    assert!(
        ComplexNorm::rsqrt(Complex {
            re: 0.0_f64,
            im: 0.0_f64,
        })
        .re
        .is_infinite()
    );

    let signum_cases: [(f64, f64, f64, f64); 3] = [
        (-0.0, 0.0, -0.0, 0.0),
        (-3.0, 4.0, -0.6, 0.8),
        (f64::INFINITY, -2.0, 1.0, -0.0),
    ];
    for (re, im, exp_re, exp_im) in signum_cases {
        assert_eq!(
            bits(ComplexNorm::signum(Complex { re, im })),
            (exp_re.to_bits(), exp_im.to_bits())
        );
    }
    assert!(
        ComplexNorm::signum(Complex {
            re: f64::NAN,
            im: 1.0
        })
        .re
        .is_nan()
    );

    let narrow = ComplexNorm::sqrt(Complex {
        re: -4.0_f32,
        im: -0.0,
    });
    assert_eq!(
        (narrow.re.to_bits(), narrow.im.to_bits()),
        (0.0_f32.to_bits(), (-2.0_f32).to_bits())
    );
}

/// $|y| < 2^{-1074}|x|$: both parts scaled by $2^{-2h}$, as outside the
/// moderate range, would flush $y$ to zero. To a relative
/// $(y/x)^2 < 2^{-2000}$, $\sqrt z = (\sqrt{|x|}, y/(2\sqrt{|x|}))$ for $x > 0$
/// (parts swapped for $x < 0$), and $1/\sqrt z = \overline{\sqrt z}/|x|$.
#[test]
fn roots_keep_imaginary_parts_far_below_the_real_part() {
    for (re, im) in [
        (
            5.706_884_956_442_453e176_f64,
            -9.171_408_536_831_231e-151_f64,
        ),
        (6.764_744_317_166_15e151, -3.638_803_672_545e-232),
        (-2.103_723_137_306_052_2e159, 1.312_002_508_752_343e-167),
    ] {
        let large = double_root((re.abs(), 0.0));
        let small = double_quotient((im.abs(), 0.0), (2.0 * large.0, 2.0 * large.1));
        let inverse = |(high, low): (f64, f64)| double_quotient((high, low), (re.abs(), 0.0));
        let (root_parts, inverse_parts) = if re > 0.0 {
            ([large, small], [inverse(large), inverse(small)])
        } else {
            ([small, large], [inverse(small), inverse(large)])
        };
        let value = Complex { re, im };
        for (result, [first, second]) in [
            (ComplexNorm::sqrt(value), root_parts),
            (ComplexNorm::rsqrt(value), inverse_parts),
        ] {
            for (computed, exact) in [result.re, result.im.abs()]
                .into_iter()
                .zip([first, second])
            {
                let ulps = double_distance(computed.abs(), exact);
                let bound = if exact.0 < f64::MIN_POSITIVE {
                    0.750_000_001
                } else {
                    0.500_000_001
                };
                assert!(
                    ulps <= bound,
                    "({re}, {im}): {computed} vs {exact:?}: {ulps} ulp"
                );
            }
        }
    }
}
