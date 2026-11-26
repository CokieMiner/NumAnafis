//! The real beta function: symmetry, the recurrence in the first argument,
//! binary64 against exact integer values, binary32 against binary64, special
//! values, and the reflection cases against Arb.

use proptest::prelude::*;

use super::{
    BetaFunction,
    support::{
        CASES, any32, any64, double_distance, double_quotient, same32, same64, ulp, within32,
    },
};

/// $B(a, b)$ of binary64 operands.
fn beta(a: f64, b: f64) -> f64 {
    BetaFunction::beta(a, b)
}

/// $\binom{n}{k}$ for $n \le 80$, exact in 128 bits.
fn binomial(n: u32, k: u32) -> u128 {
    (0..k).fold(1_u128, |product, i| {
        (product * u128::from(n - i))
            .checked_div(u128::from(i + 1))
            .unwrap_or(0)
    })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// $B(a, b) = B(b, a)$, bit for bit.
    #[test]
    fn beta_is_symmetric(a in any64(), b in any64()) {
        prop_assert!(same64(beta(a, b), beta(b, a)), "B({a}, {b})");
    }

    /// $B(a, b) = B(a + 1, b)(a + b)/a$ within 4 ULP for $a$ and $b$ on the grid
    /// $2^{-20}$ in $(0, 64)$, where $a + 1$ and $a + b$ are exact.
    #[test]
    fn recurrence_in_the_first_argument(first in 1..(64_u32 << 20), second in 1..(64_u32 << 20)) {
        let scale = f64::from_bits(0x3eb0_0000_0000_0000);
        let (a, b) = (f64::from(first) * scale, f64::from(second) * scale);
        let value = beta(a, b);
        let shifted = beta(a + 1.0, b) * (a + b) / a;
        prop_assert!((value - shifted).abs() <= 4.0 * ulp(value), "B({a}, {b}) = {value} against {shifted}");
    }

    /// $B(m, n) = 1/((m + n - 1)\binom{m + n - 2}{m - 1})$ for integers
    /// $1 \le m, n \le 40$, within $0.5 + 2^{-4}$ ULP of the double word of the
    /// exact quotient.
    #[test]
    fn binary64_matches_integer_values(m in 1..41_u32, n in 1..41_u32) {
        let denominator = u128::from(m + n - 1) * binomial(m + n - 2, m - 1);
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "The denominator is below 2^80 and splits into exact words"
        )]
        let high = denominator as f64;
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "The rest of a value below 2^80 after its nearest double"
        )]
        let low = (denominator.cast_signed() - high as i128) as f64;
        let exact = double_quotient((1.0, 0.0), (high, low));
        let distance = double_distance(beta(f64::from(m), f64::from(n)), exact);
        prop_assert!(distance <= 0.5 + 1.0 / 16.0, "B({m}, {n}): {distance} ulp");
    }

    /// Binary32 within $0.5 + 2^{-20}$ binary32 ULP of the binary64 kernel.
    #[test]
    fn binary32_agrees_with_binary64(a in any32(), b in any32()) {
        let value = BetaFunction::beta(a, b);
        let reference = beta(f64::from(a), f64::from(b));
        prop_assert!(within32(value, reference, 1.0 / 1_048_576.0), "B({a}, {b}) = {value} against {reference}");
    }
}

/// Special values of both formats: zeros, infinities, NaN, the negative
/// integers, and the zeros of $1/\Gamma(a + b)$.
#[test]
fn special_values() {
    let inf = f64::INFINITY;
    let cases: [(f64, f64, f64); 16] = [
        (f64::NAN, 1.0, f64::NAN),
        (0.0, 2.5, inf),
        (-0.0, 2.5, -inf),
        (0.0, -0.0, f64::NAN),
        (0.0, -3.0, f64::NAN),
        (inf, 2.0, 0.0),
        (inf, 0.0, inf),
        (inf, -2.0, f64::NAN),
        (inf, -0.5, -inf),
        (inf, -1.5, inf),
        (f64::NEG_INFINITY, 2.0, f64::NAN),
        (-3.0, 2.0, 1.0 / 6.0),
        (-5.0, 5.0, -0.2),
        (-3.0, 4.0, f64::NAN),
        (-2.5, 0.5, 0.0),
        (1.0, -2.0, -0.5),
    ];
    for (a, b, expected) in cases {
        assert!(same64(beta(a, b), expected), "B({a}, {b}) = {}", beta(a, b));
        assert!(same64(beta(b, a), expected), "B({b}, {a}) = {}", beta(b, a));
    }
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "The expected values are exact in binary32"
    )]
    for (a, b, expected) in cases {
        let narrow = BetaFunction::beta(a as f32, b as f32);
        assert!(same32(narrow, expected as f32), "B({a}, {b}) = {narrow}");
    }
}

/// Negative operands, a tiny one beside a large one, and two large ones,
/// within $0.5 + 2^{-4}$ ULP of the double words of Arb.
#[test]
fn reflection_and_extreme_values() {
    let cases: [(f64, f64, u64, u64); 6] = [
        (-2.5, 1.25, 0xbfcb_f7f7_14d4_6b96, 0x3c47_5df6_0c5c_5499),
        (-0.75, -1.5, 0x401a_3877_a387_24dd, 0xbcbd_7a05_aae5_a3d4),
        (-10.3, 4.6, 0xbf48_909c_58b2_cdd3, 0x3bdd_8c89_1b39_aa1c),
        (-120.25, 3.5, 0x3e88_446f_ea8c_a17f, 0xbb22_4dad_ef60_a1ad),
        (0.001, 1000.0, 0x408f_045a_b14c_e2d2, 0x3d12_8c4a_f068_283c),
        (300.5, 250.25, 0x1d94_4666_b673_e20c, 0x9a3e_7e08_f26e_8e8b),
    ];
    for (a, b, high, low) in cases {
        let distance = double_distance(beta(a, b), (f64::from_bits(high), f64::from_bits(low)));
        assert!(distance <= 0.5 + 1.0 / 16.0, "B({a}, {b}): {distance} ulp");
    }
    let sub1 = beta(0.499_999_975_580_366_5, 3.929_676_032_106_6e-311);
    let sub2 = beta(0.068_937_353_322_024_11, -3.400_115e-318);
    let sub3 = beta(4.450_147_717_014_404e-308, -4.518_135_301_871_815e-308);
    assert!(same64(sub1, 1.0 / 3.929_676_032_106_6e-311));
    assert!(same64(sub2, 1.0 / -3.400_115e-318));
    assert!(sub3.is_finite() && sub3 > 0.0);
}
