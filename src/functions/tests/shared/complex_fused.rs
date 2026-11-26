//! Complex fused multiply-adds against exact references: the binary64 bound
//! at every scale and with spread exponents, the binary32 kernel rounded once,
//! special values and zero signs, and cancelling and extreme terms.
//!
//! A fused component $ab + cd + e$ is the exact sum of the four words of two
//! error-free products and the addend, summed by `accurate_sum`.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    ComplexFused, ComplexProduct,
    support::{CASES, accurate_sum, binade64, complex_operands, exact_product, ulp},
};

/// `(x, |r - x|)` for $x = ab + cd + e$ and the computed `r`.
fn fused_distance(a: f64, b: f64, c: f64, d: f64, addend: f64, computed: f64) -> (f64, f64) {
    let (first, first_error) = exact_product(a, b);
    let (second, second_error) = exact_product(c, d);
    let exact = accurate_sum([first, second, addend, first_error, second_error]);
    let distance = accurate_sum([first, second, addend, first_error, second_error, -computed]);
    (exact, distance.abs())
}

/// Addends that keep (`random`), cancel to about $2^{-50}$, or cancel past
/// every bit of the rounded product.
#[cfg_attr(
    feature = "std",
    expect(
        clippy::suboptimal_flops,
        reason = "The separately rounded textbook product is one of the addends"
    )
)]
fn addends(left: Complex<f64>, right: Complex<f64>, random: Complex<f64>) -> [Complex<f64>; 3] {
    let (a, b, c, d) = (left.re, left.im, right.re, right.im);
    let exact = |x: f64, y: f64, z: f64, w: f64| {
        let (first, first_error) = exact_product(x, y);
        let (second, second_error) = exact_product(z, w);
        accurate_sum([first, second, first_error, second_error])
    };
    [
        random,
        Complex {
            re: b * d - a * c,
            im: -(a * d) - b * c,
        },
        Complex {
            re: -exact(a, c, -b, d),
            im: -exact(a, d, b, c),
        },
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// The factors scale and the addend takes their sum; the first pair of
    /// scales moves the operands outside the moderate range at an unchanged
    /// result. An exact zero is $+0$.
    #[test]
    fn binary64_fused_stays_within_its_bound(
        operands in complex_operands(),
        re in binade64(-32..32),
        im in binade64(-32..32),
    ) {
        for (left, right) in operands {
            for addend in addends(left, right, Complex { re, im }) {
                for (up, down) in [(0_i64, 0_i64), (700, -700), (300, 300), (-450, -450)] {
                    let left_scale = f64::from_bits((1023 + up).cast_unsigned() << 52);
                    let right_scale = f64::from_bits((1023 + down).cast_unsigned() << 52);
                    let unscale = f64::from_bits((1023 - up - down).cast_unsigned() << 52);
                    let result = ComplexFused::mul_add(
                        Complex { re: left.re * left_scale, im: left.im * left_scale },
                        Complex { re: right.re * right_scale, im: right.im * right_scale },
                        Complex { re: addend.re / unscale, im: addend.im / unscale },
                    );
                    let (a, b, c, d) = (left.re, left.im, right.re, right.im);
                    for (computed, (x, y, z, w, e)) in [
                        (result.re, (a, c, -b, d, addend.re)),
                        (result.im, (a, d, b, c, addend.im)),
                    ] {
                        let (exact, distance) = fused_distance(x, y, z, w, e, computed * unscale);
                        if exact == 0.0 {
                            prop_assert_eq!(computed.to_bits(), 0);
                        } else {
                            let ulps = distance / ulp(exact);
                            prop_assert!(ulps <= 0.500_000_002, "({up}, {down}): {ulps} ulp");
                        }
                    }
                }
            }
        }
    }

    /// Components with exponents in $[-160, 158]$; a random addend, and one
    /// that cancels the rounded real part; scaling by $2^{300}$ and
    /// $2^{-300}$ moves the operands outside the moderate range.
    #[test]
    fn binary64_fused_with_spread_exponents_stays_within_its_bound(
        components in (binade64(-160..159), binade64(-160..159), binade64(-160..159), binade64(-160..159)),
        random in binade64(-160..159),
    ) {
        let (a, b, c, d) = components;
        let (first, first_error) = exact_product(a, c);
        let (second, second_error) = exact_product(-b, d);
        for e in [random, -accurate_sum([first, second, first_error, second_error])] {
            for scale in [0_i64, 300] {
                let up = f64::from_bits((1023 + scale).cast_unsigned() << 52);
                let down = f64::from_bits((1023 - scale).cast_unsigned() << 52);
                let result = ComplexFused::mul_add(
                    Complex { re: a * up, im: b * up },
                    Complex { re: c * down, im: d * down },
                    Complex { re: e, im: e },
                );
                for (computed, (x, y, z, w)) in [(result.re, (a, c, -b, d)), (result.im, (a, d, b, c))] {
                    let (exact, distance) = fused_distance(x, y, z, w, e, computed);
                    if exact == 0.0 {
                        prop_assert_eq!(computed.to_bits(), 0);
                    } else {
                        prop_assert!(distance <= 0.500_000_002 * ulp(exact), "scale {scale}: {computed}");
                    }
                }
            }
        }
    }

    /// Binary32 products are exact in binary64, so each component is the
    /// exact value rounded once; the addends are random or cancel the product.
    #[test]
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing moderate binary64 values gives moderate binary32 values"
    )]
    fn binary32_fused_rounds_once_in_binary64(
        factors in (binade64(-32..32), binade64(-32..32), binade64(-32..32), binade64(-32..32)),
        re in binade64(-32..32),
        im in binade64(-32..32),
    ) {
        let (first, second, third, fourth) = factors;
        let left = Complex { re: first as f32, im: second as f32 };
        let right = Complex { re: third as f32, im: fourth as f32 };
        let ulp32 = |value: f64| f64::from_bits((value.to_bits() & 0x7ff0_0000_0000_0000) - (23 << 52));
        let product = ComplexProduct::product(left, right);
        for addend in [Complex { re: re as f32, im: im as f32 }, -product] {
            let result = ComplexFused::mul_add(left, right, addend);
            let (a, b) = (f64::from(left.re), f64::from(left.im));
            let (c, d) = (f64::from(right.re), f64::from(right.im));
            for (computed, (x, y, z, w, e)) in [
                (result.re, (a, c, -b, d, f64::from(addend.re))),
                (result.im, (a, d, b, c, f64::from(addend.im))),
            ] {
                let exact = accurate_sum([x * y, z * w, e]);
                let distance = accurate_sum([x * y, z * w, e, -f64::from(computed)]).abs();
                if exact == 0.0 {
                    prop_assert_eq!(computed.to_bits(), 0);
                } else {
                    prop_assert!(distance <= 0.500_000_01 * ulp32(exact));
                }
            }
        }
    }
}

/// Small integers and signed zeros: every product and sum is exact, so each
/// component is the IEEE sum of the signed terms.
#[test]
fn zero_signs_follow_the_ieee_sum_of_the_terms() {
    let values = [0.0_f64, -0.0, 1.0, -1.0];
    for bits in 0..4096_u32 {
        let [re, im, multiplier_re, multiplier_im, addend_re, addend_im] =
            [0, 2, 4, 6, 8, 10].map(|shift| {
                values
                    .get(usize::try_from((bits >> shift) & 3).unwrap_or(0))
                    .copied()
                    .unwrap_or(0.0)
            });
        let products = [
            re * multiplier_re,
            -(im * multiplier_im),
            re * multiplier_im,
            im * multiplier_re,
        ];
        let [first, second, third, fourth] = products;
        let expected = ((first + second) + addend_re, (third + fourth) + addend_im);
        let wide = ComplexFused::mul_add(
            Complex { re, im },
            Complex {
                re: multiplier_re,
                im: multiplier_im,
            },
            Complex {
                re: addend_re,
                im: addend_im,
            },
        );
        assert_eq!(
            (wide.re.to_bits(), wide.im.to_bits()),
            (expected.0.to_bits(), expected.1.to_bits()),
            "({re}, {im}) * ({multiplier_re}, {multiplier_im}) + ({addend_re}, {addend_im})"
        );
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "Small integers and signed zeros are binary32 values"
        )]
        let narrow = ComplexFused::mul_add(
            Complex {
                re: re as f32,
                im: im as f32,
            },
            Complex {
                re: multiplier_re as f32,
                im: multiplier_im as f32,
            },
            Complex {
                re: addend_re as f32,
                im: addend_im as f32,
            },
        );
        assert_eq!(
            (
                f64::from(narrow.re).to_bits(),
                f64::from(narrow.im).to_bits()
            ),
            (expected.0.to_bits(), expected.1.to_bits()),
            "binary32 ({re}, {im}) * ({multiplier_re}, {multiplier_im}) + ({addend_re}, {addend_im})"
        );
    }
}

/// With finite factors, an infinite or NaN addend component is the value of
/// its component, and the other component is unaffected by it.
#[test]
fn finite_factors_keep_a_non_finite_addend_component_apart() {
    let wide_factors = (
        Complex {
            re: 1.0,
            im: -f64::MAX,
        },
        Complex {
            re: -2.0,
            im: f64::from_bits(0x800f_ffff_ffff_ffff),
        },
    );
    let narrow_factors = (
        Complex {
            re: 2.620_226_7e8_f32,
            im: 2.953_054e-2,
        },
        Complex {
            re: 9.759_273e-10_f32,
            im: -1.671_028_2e-26,
        },
    );
    for (special, narrow_special) in [
        (f64::NAN, f32::NAN),
        (f64::INFINITY, f32::INFINITY),
        (f64::NEG_INFINITY, f32::NEG_INFINITY),
    ] {
        let wide = ComplexFused::mul_add(
            wide_factors.0,
            wide_factors.1,
            Complex {
                re: 3.0,
                im: special,
            },
        );
        let wide_plain =
            ComplexFused::mul_add(wide_factors.0, wide_factors.1, Complex { re: 3.0, im: 0.0 });
        assert_eq!(
            wide.re.to_bits(),
            wide_plain.re.to_bits(),
            "{special}: {}",
            wide.re
        );
        assert!(
            if special.is_nan() {
                wide.im.is_nan()
            } else {
                wide.im.to_bits() == special.to_bits()
            },
            "{special}: {}",
            wide.im
        );
        let narrow = ComplexFused::mul_add(
            narrow_factors.0,
            narrow_factors.1,
            Complex {
                re: narrow_special,
                im: -7.492_130_6e-3,
            },
        );
        let narrow_plain = ComplexFused::mul_add(
            narrow_factors.0,
            narrow_factors.1,
            Complex {
                re: 0.0,
                im: -7.492_130_6e-3,
            },
        );
        assert_eq!(
            narrow.im.to_bits(),
            narrow_plain.im.to_bits(),
            "{special}: {}",
            narrow.im
        );
        assert!(
            if special.is_nan() {
                narrow.re.is_nan()
            } else {
                narrow.re.to_bits() == narrow_special.to_bits()
            },
            "{special}: {}",
            narrow.re
        );
    }
}

#[test]
fn fused_cancellation_and_extreme_terms_round_exactly() {
    let power = |exponent: i64| f64::from_bits((1023 + exponent).cast_unsigned() << 52);
    let fused = |left: (f64, f64), right: (f64, f64), addend: (f64, f64)| {
        ComplexFused::mul_add(
            Complex {
                re: left.0,
                im: left.1,
            },
            Complex {
                re: right.0,
                im: right.1,
            },
            Complex {
                re: addend.0,
                im: addend.1,
            },
        )
    };
    // (1 + 2^-30)^2 - (1 + 2^-29) leaves 2^-60, which the second product
    // cancels down to its last bit.
    let near = 1.0 + power(-30);
    let residual = fused(
        (near, power(-30)),
        (near, power(-30) * (1.0 + power(-52))),
        (-(1.0 + power(-29)), 0.0),
    );
    assert_eq!(residual.re, -power(-112));
    // Products that overflow binary64 but cancel exactly.
    let huge = fused(
        (power(1000), power(1000)),
        (power(100), power(100)),
        (0.0, 0.0),
    );
    assert_eq!((huge.re, huge.im), (0.0, f64::INFINITY));
    // Equal large products leave the tiny addend exactly.
    let tiny = fused((power(500), power(500)), (1.0, 1.0), (power(-1000), 0.0));
    assert_eq!(tiny.re, power(-1000));
    // (1 + 2^-52) 2^500 * 1.5 2^500 lies halfway between two binary64 values;
    // the tiny product and the addend break the tie by the sign of their sum.
    let large = f64::from_bits(0x5f30_0000_0000_0001);
    let half = 1.5 * power(500);
    let below = f64::from_bits(0x7e78_0000_0000_0001);
    let above = f64::from_bits(0x7e78_0000_0000_0002);
    for (addend, expected) in [
        (power(-999), above),
        (power(-1001), below),
        (power(-1000), above),
    ] {
        let result = fused((large, power(-500)), (half, power(-500)), (addend, 0.0));
        assert_eq!(result.re.to_bits(), expected.to_bits(), "addend {addend}");
    }
    // Infinite operands give the product plus the addend.
    let infinite = fused((f64::INFINITY, 0.0), (1.0, 0.0), (1.0, 1.0));
    assert!(infinite.re.is_infinite(), "{infinite:?}");
    let infinite_addend = fused((1.0, 1.0), (1.0, 1.0), (f64::NEG_INFINITY, f64::NAN));
    assert!(
        infinite_addend.re == f64::NEG_INFINITY && infinite_addend.im.is_nan(),
        "{infinite_addend:?}"
    );
}
