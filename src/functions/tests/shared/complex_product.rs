//! Complex products against exact references: the binary64 bound at every
//! scale, the binary32 product rounded once, special values and zero signs,
//! and the rounding direction decided by a negligible product.
//!
//! A product component $ab + cd$ is the exact sum of the four words of two
//! error-free products, summed by `accurate_sum`, whose error is far below one
//! ulp of the measured difference.

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    Binary, ComplexProduct,
    support::{CASES, accurate_sum, binade64, complex_operands, exact_product, ulp},
};

/// Whether this build forms products with the fused instruction.
fn fused_products() -> bool {
    #[cfg(all(feature = "std", any(target_arch = "x86", target_arch = "x86_64")))]
    {
        std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(all(feature = "std", target_arch = "aarch64"))]
    {
        true
    }
    #[cfg(not(all(
        feature = "std",
        any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64")
    )))]
    {
        false
    }
}

/// Error of `computed` against $ab + cd$, in ulps of the exact value.
fn sum_of_products_error(a: f64, b: f64, c: f64, d: f64, computed: f64) -> f64 {
    let (first, first_error) = exact_product(a, b);
    let (second, second_error) = exact_product(c, d);
    let exact = accurate_sum([first, second, first_error, second_error]);
    if exact == 0.0 {
        return if computed == 0.0 { 0.0 } else { f64::INFINITY };
    }
    accurate_sum([first, second, first_error, second_error, -computed]).abs() / ulp(exact)
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// $1.5$ ULP with the fused instruction, 2 without. Scaling one operand up
    /// and the other down keeps the product but moves both operands outside
    /// the moderate range.
    #[test]
    fn binary64_product_stays_within_its_bound(operands in complex_operands()) {
        let bound = if fused_products() { 1.5 } else { 2.0 };
        for (left, right) in operands {
            for scale in [0_i64, 700, -700] {
                let up = f64::from_bits((1023 + scale).cast_unsigned() << 52);
                let down = f64::from_bits((1023 - scale).cast_unsigned() << 52);
                let product = ComplexProduct::product(
                    Complex { re: left.re * up, im: left.im * up },
                    Complex { re: right.re * down, im: right.im * down },
                );
                let (a, b, c, d) = (left.re, left.im, right.re, right.im);
                let re = sum_of_products_error(a, c, -b, d, product.re);
                let im = sum_of_products_error(a, d, b, c, product.im);
                prop_assert!(re <= bound && im <= bound, "scale {scale}: {re}, {im} ulp");
            }
        }
    }

    /// Binary32 products are exact in binary64, so each component is the
    /// exact value rounded once.
    #[test]
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing moderate binary64 values gives moderate binary32 values"
    )]
    fn binary32_product_rounds_once_in_binary64(
        components in (binade64(-32..32), binade64(-32..32), binade64(-32..32), binade64(-32..32)),
    ) {
        let (first, second, third, fourth) = components;
        let left = Complex { re: first as f32, im: second as f32 };
        let right = Complex { re: third as f32, im: fourth as f32 };
        let (a, b) = (f64::from(left.re), f64::from(left.im));
        let (c, d) = (f64::from(right.re), f64::from(right.im));
        let ulp32 = |value: f64| f64::from_bits((value.to_bits() & 0x7ff0_0000_0000_0000) - (23 << 52));
        let product = ComplexProduct::product(left, right);
        for (computed, (x, y, z, w)) in [(product.re, (a, c, -b, d)), (product.im, (a, d, b, c))] {
            let (sum, error) = Binary::two_sum(x * y, z * w);
            let distance = ((f64::from(computed) - sum) - error).abs();
            prop_assert!(distance <= 0.500_000_01 * ulp32(sum + error));
        }
    }
}

/// Signed zeros and units: every product and sum is exact, so the textbook
/// formula gives the IEEE value of each component; an infinite operand gives
/// an infinite component (C11 Annex G recovery).
#[test]
#[cfg_attr(
    feature = "std",
    expect(
        clippy::suboptimal_flops,
        reason = "The unfused textbook formula is the IEEE reference here"
    )
)]
fn special_values_and_zero_signs_follow_the_ieee_textbook() {
    let values = [0.0_f64, -0.0, 1.0, -1.0];
    for bits in 0..256_u32 {
        let [a, b, c, d] = [0, 2, 4, 6].map(|shift| {
            values
                .get(usize::try_from((bits >> shift) & 3).unwrap_or(0))
                .copied()
                .unwrap_or(0.0)
        });
        let product = ComplexProduct::product(Complex { re: a, im: b }, Complex { re: c, im: d });
        let textbook = (a * c - b * d, a * d + b * c);
        assert_eq!(
            (product.re.to_bits(), product.im.to_bits()),
            (textbook.0.to_bits(), textbook.1.to_bits()),
            "({a}, {b}) * ({c}, {d})"
        );
    }
    let product = ComplexProduct::product(
        Complex {
            re: f64::INFINITY,
            im: f64::NAN,
        },
        Complex { re: 1.0, im: 1.0 },
    );
    assert!(
        product.re.is_infinite() || product.im.is_infinite(),
        "{product:?}"
    );
}

/// $(1 + 2^{-52}) \cdot 1.5$ lies halfway between two binary64 values; the
/// tiny second product breaks the tie by its sign, and its absence ties to
/// even.
#[test]
fn negligible_products_decide_only_the_rounding_direction() {
    let large = f64::from_bits(0x5f30_0000_0000_0001); // (1 + 2^-52) 2^500
    let half = 1.5 * f64::from_bits(0x5f30_0000_0000_0000); // 1.5 2^500
    let tiny = f64::from_bits(0x20b0_0000_0000_0000); // 2^-500
    let below = f64::from_bits(0x7e78_0000_0000_0001); // (1.5 + 2^-52) 2^1000
    let above = f64::from_bits(0x7e78_0000_0000_0002); // (1.5 + 2^-51) 2^1000
    for (sign, expected) in [(1.0, below), (-1.0, above), (0.0, above)] {
        let product = ComplexProduct::product(
            Complex {
                re: large,
                im: tiny,
            },
            Complex {
                re: half,
                im: sign * tiny,
            },
        );
        assert_eq!(
            product.re.to_bits(),
            expected.to_bits(),
            "tiny product sign {sign}"
        );
    }
}
