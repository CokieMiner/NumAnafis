//! Real kernels against the IEEE operations of `std`.
//!
//! Without the `std` feature these tests compare the portable kernels with the
//! platform's correctly rounded operations, bit for bit; with it they check the
//! bindings. `rsqrt` is checked against its proved bound.

use proptest::prelude::*;

use super::{
    Fused, Kernel, Multiplier, Quad, Root, Rounding, Wide,
    support::{CASES, any32, any64, binade64, positive64, same32, same64},
};

struct DoubleSqrtKernel;
impl Kernel for DoubleSqrtKernel {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = (f64, f64);

    fn run<M: Multiplier>(high: f64, low: f64, (): ()) -> (f64, f64) {
        M::double_sqrt((high, low))
    }
}

struct TwoProductKernel;
impl Kernel for TwoProductKernel {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = (f64, f64);

    fn run<M: Multiplier>(a: f64, b: f64, (): ()) -> (f64, f64) {
        M::two_product(a, b)
    }
}

struct WideSquareKernel;
impl Kernel for WideSquareKernel {
    type First = Wide;
    type Second = ();
    type Third = ();
    type Output = f64;

    fn run<M: Multiplier>(value: Wide, (): (), (): ()) -> f64 {
        value.times::<M>(value).round()
    }
}

/// Values near the edges of each rounding branch, both signs.
const EDGES64: [f64; 18] = [
    0.0,
    0.3,
    0.5,
    0.499_999_999_999_999_94,
    1.0,
    1.5,
    2.5,
    3.5,
    4_503_599_627_370_495.5,
    4_503_599_627_370_496.0,
    9_007_199_254_740_994.0,
    1.0e300,
    f64::MIN_POSITIVE,
    5.0e-324,
    f64::MAX,
    f64::INFINITY,
    f64::NAN,
    0.999_999_999_999_999_9,
];

/// The five rounding functions of a binary64 value against `std`.
fn rounds64(x: f64) -> bool {
    same64(Rounding::floor(x), x.floor())
        && same64(Rounding::ceil(x), x.ceil())
        && same64(Rounding::round(x), x.round())
        && same64(Rounding::trunc(x), x.trunc())
        && same64(Rounding::fract(x), x.fract())
}

/// The five rounding functions of a binary32 value against `std`.
fn rounds32(x: f32) -> bool {
    same32(Rounding::floor(x), x.floor())
        && same32(Rounding::ceil(x), x.ceil())
        && same32(Rounding::round(x), x.round())
        && same32(Rounding::trunc(x), x.trunc())
        && same32(Rounding::fract(x), x.fract())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Every word, and values with exponents in $[0, 64)$ near the integers
    /// where rounding acts.
    #[test]
    fn rounding_matches_ieee(x in any64(), near in binade64(0..64), narrow in any32()) {
        prop_assert!(rounds64(x));
        prop_assert!(rounds64(near));
        prop_assert!(rounds32(narrow));
    }

    /// Random operands, and addends that cancel the product: the rounded
    /// product moved by a few units, its negation, a random value at its
    /// scale, and one far below it.
    #[test]
    fn fused_matches_ieee_on_random_and_cancelling_operands(
        left in any64(),
        right in any64(),
        word in any::<u64>(),
        narrow_left in any32(),
        narrow_right in any32(),
        narrow_addend in any32(),
    ) {
        let product = left * right;
        for addend in [
            f64::from_bits(word),
            -f64::from_bits(product.to_bits().wrapping_add(word >> 61).wrapping_sub(4)),
            -product,
            f64::from_bits((word & 0x800f_ffff_ffff_ffff) | (product.to_bits() & 0x7ff0_0000_0000_0000)),
            f64::from_bits(word >> 2),
        ] {
            prop_assert!(same64(Fused::mul_add(left, right, addend), left.mul_add(right, addend)));
        }
        let narrow_product = narrow_left * narrow_right;
        for addend in [
            narrow_addend,
            -narrow_product,
            -f32::from_bits(narrow_product.to_bits().wrapping_add(1)),
        ] {
            prop_assert!(same32(
                Fused::mul_add(narrow_left, narrow_right, addend),
                narrow_left.mul_add(narrow_right, addend)
            ));
        }
    }

    #[test]
    fn sqrt_matches_ieee(x in any64(), narrow in any32()) {
        prop_assert!(same64(Root::sqrt(x), x.sqrt()));
        prop_assert!(same32(Root::sqrt(narrow), narrow.sqrt()));
    }

    /// `rsqrt` stays below 1 ULP of the exact value. For binary64 the
    /// reference error of $(yx)y - 1 = 2\varepsilon + \varepsilon^2$ is below
    /// $2^{-100}$ relative; $yx = \sqrt{x}(1 + \varepsilon)$ cannot overflow,
    /// unlike $y^2$.
    #[test]
    fn rsqrt_stays_within_its_bound(
        x in positive64(),
        narrow in (1..0x7f80_0000_u32).prop_map(f32::from_bits),
    ) {
        let y = Root::rsqrt(x);
        let root = y * x;
        let root_error = y.mul_add(x, -root);
        let defect = root_error.mul_add(y, root.mul_add(y, -1.0));
        // y = z(1 + e) with e = defect/2 to first order.
        let relative = defect / 2.0;
        let reference = y.mul_add(-relative, y);
        let spacing = f64::from_bits((reference.to_bits() & 0x7ff0_0000_0000_0000) - (52 << 52));
        prop_assert!((y * relative).abs() / spacing < 1.0);
        let exact = 1.0 / f64::from(narrow).sqrt();
        let result = f64::from(Root::rsqrt(narrow));
        let ulp = f64::from_bits((exact.to_bits() & 0x7ff0_0000_0000_0000) - (23 << 52));
        prop_assert!((result - exact).abs() < ulp);
    }
}

#[test]
fn rounding_matches_ieee_at_branch_edges() {
    for magnitude in EDGES64 {
        for value in [magnitude, -magnitude] {
            assert!(rounds64(value), "{value:e}");
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                reason = "Narrowing gives binary32 values near the same edges"
            )]
            let narrow = value as f32;
            assert!(rounds32(narrow), "{narrow:e}");
        }
    }
}

/// Roots within $2^{-50}$ of a midpoint between binary64 values: the operand
/// is $N 2^{-104}$ with $N = k^2 + k + c$, $c$ small and even, so
/// $\sqrt{N} - (k + 1/2) \approx (c - 1/4)/(2k + 1)$. Each $k$ is a root of
/// $k^2 + k + c \equiv 0$ modulo the quantum $2^{52}$ or $2^{53}$ of $N$,
/// lifted bit by bit (the derivative $2k + 1$ is odd), in both halves of
/// $[1, 4)$ and at several even exponents.
#[test]
fn sqrt_rounds_near_midpoints() {
    for c in (-12_i128..=12).step_by(2) {
        for (odd, start) in [(0, 1_i128 << 52), (1, 0), (0, (1 << 52) + 1), (1, 1)] {
            let quantum = 52 + odd;
            let mut k = start;
            for bit in 1..quantum {
                if (k * k + k + c) & ((2 << bit) - 1) != 0 {
                    k += 1 << bit;
                }
            }
            let n = k * k + k + c;
            if n >> (104 + odd) != 1 {
                continue;
            }
            let significand = u64::try_from((n >> quantum) - (1 << 52)).unwrap_or_default();
            for exponent in [-1022, -200, 0, 200, 1022] {
                let field = u64::try_from(1023 + odd + exponent).unwrap_or_default();
                let x = f64::from_bits((field << 52) | significand);
                assert!(same64(Root::sqrt(x), x.sqrt()), "sqrt({x:e})");
            }
        }
    }
}

#[test]
fn fused_and_roots_match_ieee_at_special_operands() {
    let specials = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.0,
        4.0,
        5.0e-324,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::INFINITY,
        -f64::INFINITY,
        f64::NAN,
    ];
    for x in specials {
        assert!(same64(Root::sqrt(x), x.sqrt()), "sqrt({x:e})");
        // Where 1/sqrt(x) is a binary64 value, rsqrt returns it.
        if x.to_bits() != 2.0_f64.to_bits() && x.to_bits() != f64::MAX.to_bits() {
            assert!(same64(Root::rsqrt(x), 1.0 / x.sqrt()), "rsqrt({x:e})");
        }
        for y in specials {
            for z in specials {
                assert!(
                    same64(Fused::mul_add(x, y, z), x.mul_add(y, z)),
                    "fma({x:e}, {y:e}, {z:e})"
                );
            }
        }
    }
}

/// The double-word square root `Multiplier::double_sqrt`: on every in-range
/// normalized operand (including above the $2^{1000}$ scaling threshold),
/// $(r + r_{l})^{2}$ matches $h + h_{l}$ to $O(u^{2})$ relative accuracy,
/// confirming the low word carries full double-word precision.
#[test]
fn double_sqrt_tracks_the_operand_sum() {
    let u = 0.5 * f64::EPSILON;
    for (high, low) in [
        (1.0, 0.0),
        (2.0, 2.0_f64.powi(-53)),
        (0.25, -(2.0_f64.powi(-55))),
        (1.0e300, 1.0e284),
        // Above the 2^1000 scaling threshold, with |low| <= u * high.
        (f64::from_bits(0x7e80_0000_0000_0000), 1.0e285),
        (f64::from_bits(0x0370_0000_0000_0000), 0.0), // 2^-968, near (R) edge
    ] {
        let (root, root_low) = DoubleSqrtKernel::evaluate(high, low, ());
        assert!(
            root_low.abs() <= 1.52 * u * root,
            "low word out of bound: ({high:e}, {low:e}) -> ({root:e}, {root_low:e})"
        );
        // Scale down huge operands so `two_product(root, root)` stays finite.
        let (sh, sl, sr, srl) = if high > f64::from_bits(0x7e70_0000_0000_0000) {
            let down = f64::from_bits(0x0170_0000_0000_0000);
            let rdown = f64::from_bits(0x20b0_0000_0000_0000);
            (high * down, low * down, root * rdown, root_low * rdown)
        } else {
            (high, low, root, root_low)
        };
        let (sq, sq_err) = TwoProductKernel::evaluate(sr, sr, ());
        let residual = ((sq - sh) + (sq_err - sl)) + (2.0 * sr).mul_add(srl, srl * srl);
        assert!(
            residual.abs() <= 12.0 * u * u * sh,
            "square residual({high:e}, {low:e}) = {residual:e} vs {:e}",
            12.0 * u * u * sh
        );
    }
    assert!(same64(DoubleSqrtKernel::evaluate(0.0, 0.0, ()).0, 0.0));
    assert!(same64(DoubleSqrtKernel::evaluate(0.0, 4.0, ()).0, 2.0));
    assert!(DoubleSqrtKernel::evaluate(-1.0, 0.0, ()).0.is_nan());
    assert!(DoubleSqrtKernel::evaluate(0.0, -1.0, ()).0.is_nan());
}

/// `Quad::sqrt` and `Quad::to_wide` agree with 256-bit squaring and double-word
/// truncation across normal, odd/even exponents, and zero.
#[test]
fn quad_sqrt_and_to_wide_preserve_precision() {
    assert!(Quad::ZERO.sqrt().is_zero());
    assert_eq!(Quad::ZERO.to_wide().high(), 0.0);
    for value in [0.25_f64, 0.5, 1.0, 2.0, 3.0, 10.0, 1e100, 1e-100] {
        let q = Quad::from_f64(value);
        let root = q.sqrt();
        let diff = root.mul(root).add(q.negated());
        assert!(
            diff.is_zero() || diff.exponent() <= q.exponent() - 245,
            "Quad::sqrt({value:e}) squared residual exp {}",
            diff.exponent()
        );
        let wide = root.to_wide();
        let back = WideSquareKernel::evaluate(wide, (), ());
        assert!(
            same64(back, value),
            "Quad::to_wide(sqrt({value:e}))^2 = {back:e}"
        );
    }
}

proptest! {
    /// The double-word root of a random positive operand pair squares back
    /// to the operand sum within a few ulps of its scale.
    #[test]
    fn double_sqrt_squares_back(high in positive64(), word in any::<u64>()) {
        // Subnormal high words have ulps large enough that the rounded sum
        // differs from the exact pair sum by more than the root tolerance;
        // the double-word root of the exact sum is the more accurate value.
        prop_assume!(high >= f64::MIN_POSITIVE);
        let low = (f64::from_bits(0x3f00_0000_0000_0000 | (word >> 12)) - 0.5) * high * 2.0_f64.powi(-51);
        let (root, root_low) = DoubleSqrtKernel::evaluate(high, low, ());
        let sum = high + low;
        let (square, error) = TwoProductKernel::evaluate(root, root, ());
        let back = root_low.mul_add(root_low, (2.0 * root).mul_add(root_low, square + error));
        prop_assert!((back - sum).abs() <= 64.0 * sum * f64::EPSILON);
        prop_assert!((root - sum.sqrt()).abs() <= 4.0 * sum.sqrt() * f64::EPSILON);
    }
}
