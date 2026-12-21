//! Operand strategies and exact references for the shared kernel tests.

extern crate std;

use core::ops::Range;

use proptest::prelude::{Strategy, any, prop_oneof};

use crate::types::Complex;

use super::super::logic::Binary;

/// Cases per property: enough draws to reach the rare branches of a kernel.
pub const CASES: u32 = 200_000;

/// Every binary64 word: all classes, both signs.
pub fn any64() -> impl Strategy<Value = f64> {
    any::<u64>().prop_map(f64::from_bits)
}

/// Every binary32 word: all classes, both signs.
pub fn any32() -> impl Strategy<Value = f32> {
    any::<u32>().prop_map(f32::from_bits)
}

/// Positive finite binary64 values: normal across the whole range, or, for
/// one draw in eight, subnormal.
pub fn positive64() -> impl Strategy<Value = f64> {
    prop_oneof![
        7 => (0x0010_0000_0000_0000..0x7ff0_0000_0000_0000_u64).prop_map(f64::from_bits),
        1 => (1..0x0010_0000_0000_0000_u64).prop_map(f64::from_bits),
    ]
}

/// Binary64 values with an exponent in `exponents`, both signs, uniform in
/// the significand; exponents in $[-1074, -1023]$ produce subnormals (and
/// zeros at $-1023$ when `exponents` starts at $-1023$).
pub fn binade64(exponents: Range<i64>) -> impl Strategy<Value = f64> {
    let exact_subnormal_binades = exponents.start < -1023;
    (exponents, any::<u64>()).prop_map(move |(exponent, word)| {
        let magnitude = if exponent >= -1022 {
            ((exponent + 1023).cast_unsigned() << 52) | (word & 0x000f_ffff_ffff_ffff)
        } else if !exact_subnormal_binades {
            word & 0x000f_ffff_ffff_ffff
        } else {
            let bit = u32::try_from((exponent + 1074).clamp(0, 51)).unwrap_or(0);
            (1_u64 << bit) | (word & ((1_u64 << bit) - 1))
        };
        let value = f64::from_bits(magnitude);
        if word >> 63 == 0 { value } else { -value }
    })
}

/// Binary32 values with an exponent in `exponents`, both signs, uniform in
/// the significand; the exponent $-127$ gives zeros and subnormals.
pub fn binade32(exponents: Range<i32>) -> impl Strategy<Value = f32> {
    (exponents, any::<u32>()).prop_map(|(exponent, word)| {
        let value = f32::from_bits(((exponent + 127).cast_unsigned() << 23) | (word & 0x007f_ffff));
        if word >> 31 == 0 { value } else { -value }
    })
}

/// An integer in `integers` plus a fraction in $[0, 1)$ with a full
/// significand: real parts across the limits of an exponential.
pub fn offset64(integers: Range<i32>) -> impl Strategy<Value = f64> {
    (integers, any::<u64>()).prop_map(|(integer, word)| {
        f64::from(integer) + (f64::from_bits(0x3ff0_0000_0000_0000 | (word >> 12)) - 1.0)
    })
}

/// Binary32 operands within four ulps of the imaginary part of the unit
/// circle over $[0, 1)$, of either sign.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "narrowing rounds the binary64 root to nearest binary32"
)]
pub fn near_circle32() -> impl Strategy<Value = (f32, f32)> {
    (0.0_f32..1.0, -4_i32..5, any::<bool>()).prop_map(|(re, step, negative)| {
        let root = f64::from(re).mul_add(-f64::from(re), 1.0).sqrt() as f32;
        let im = f32::from_bits(root.to_bits().saturating_add_signed(step));
        (if negative { -re } else { re }, im)
    })
}

/// An integer in `integers` plus a fraction in $[0, 1)$, in binary32.
pub fn offset32(integers: Range<i16>) -> impl Strategy<Value = f32> {
    (integers, any::<u32>()).prop_map(|(integer, word)| {
        f32::from(integer) + (f32::from_bits(0x3f80_0000 | (word >> 9)) - 1.0)
    })
}

/// Whether `value` is within `count` ulps of `reference`.
pub fn within(value: f64, reference: f64, count: f64) -> bool {
    (value - reference).abs() <= count * ulp(reference)
}

/// Equal words, or both NaN.
pub fn same64(left: f64, right: f64) -> bool {
    left.to_bits() == right.to_bits() || (left.is_nan() && right.is_nan())
}

/// Equal words, or both NaN.
pub fn same32(left: f32, right: f32) -> bool {
    left.to_bits() == right.to_bits() || (left.is_nan() && right.is_nan())
}

/// Whether the binary32 `value` is within $0.5 + \text{excess}$ binary32 ulps of
/// the larger magnitude (or of the subnormal spacing) of the binary64
/// `reference`, allowing the reference a relative $2^{-52}$; equal values and
/// two NaN pass.
pub fn within32(value: f32, reference: f64, excess: f64) -> bool {
    let wide = f64::from(value);
    if wide.to_bits() == reference.to_bits() || (value.is_nan() && reference.is_nan()) {
        return true;
    }
    let magnitude = wide.abs().max(reference.abs());
    let exponent = (magnitude.to_bits() >> 52).saturating_sub(23);
    let spacing = f64::from_bits(exponent.max(1023 - 149) << 52);
    (wide - reference).abs()
        <= spacing.mul_add(
            0.5 + excess,
            magnitude * f64::from_bits(0x3cb0_0000_0000_0000),
        )
}

/// The sum of `terms` with an error far below one ulp of the result: repeated
/// error-free vector sums (Ogita, Rump, and Oishi, *Accurate sum and dot
/// product*, SIAM J. Sci. Comput. 26(6), 2005, algorithm `SumK`) keep the
/// exact sum invariant while the error terms shrink by a factor of about
/// $2^{-50}$ per pass.
pub fn accurate_sum<const N: usize>(mut terms: [f64; N]) -> f64 {
    let mut total = 0.0;
    for _ in 0..8 {
        let mut running = total;
        for term in &mut terms {
            let (sum, error) = Binary::two_sum(running, *term);
            *term = error;
            running = sum;
        }
        total = running;
    }
    total + terms.iter().sum::<f64>()
}

/// Unit in the last place of a binary64 magnitude: $2^{e - 52}$ in
/// $[2^e, 2^{e+1})$, down to the subnormal spacing $2^{-1074}$.
pub fn ulp(value: f64) -> f64 {
    match value.to_bits() << 1 >> 53 {
        0 => f64::from_bits(1),
        field @ 1..=52 => f64::from_bits(1 << (field - 1)),
        field => f64::from_bits((field - 52) << 52),
    }
}

/// One binary32 ulp of a binary64 magnitude: $2^{e - 23}$ in $[2^e, 2^{e+1})$,
/// down to the binary32 subnormal spacing $2^{-149}$.
pub fn ulp32(value: f64) -> f64 {
    let exponent = (value.abs().to_bits() >> 52).max(1023 - 126);
    f64::from_bits((exponent - 23) << 52)
}

/// `(p, e)` with `p + e = ab` exactly, using the platform's fused operation.
pub fn exact_product(a: f64, b: f64) -> (f64, f64) {
    let product = a * b;
    (product, a.mul_add(b, -product))
}

/// A double word for the square root of the double word `(high, low)`, to
/// about $2^{-100}$ relative: the rounded root corrected by its exact
/// remainder.
pub fn double_root((high, low): (f64, f64)) -> (f64, f64) {
    let root = high.sqrt();
    let (square, square_error) = exact_product(root, root);
    let remainder = accurate_sum([high, -square, -square_error, low]);
    (root, remainder / (root + root))
}

/// A double word for the quotient of two double words, to about $2^{-100}$
/// relative.
pub fn double_quotient(
    (numerator, numerator_low): (f64, f64),
    (divisor, divisor_low): (f64, f64),
) -> (f64, f64) {
    let estimate = numerator / divisor;
    let (product, product_error) = exact_product(estimate, divisor);
    let remainder = accurate_sum([
        numerator,
        -product,
        -product_error,
        numerator_low,
        -(estimate * divisor_low),
    ]);
    (estimate, remainder / divisor)
}

/// Whether `computed` is within half an ULP of the double word `exact` plus
/// $2^{-4}$ ULP of the magnitude `size`: the mixed bound $0.5 + 2^{-4}$ ULP(S).
pub fn mixed_within(computed: f64, (high, low): (f64, f64), size: f64) -> bool {
    accurate_sum([computed, -high, -low]).abs() <= 0.5_f64.mul_add(ulp(high), ulp(size) / 16.0)
}

/// Ulps between `computed` and the double word `exact`.
pub fn double_distance(computed: f64, (high, low): (f64, f64)) -> f64 {
    accurate_sum([computed, -high, -low]).abs() / ulp(high)
}

/// Pairs of complex operands with moderate components (exponents in
/// $[-32, 31]$): random, and with the real or the imaginary products
/// cancelling.
pub fn complex_operands() -> impl Strategy<Value = [(Complex<f64>, Complex<f64>); 3]> {
    (
        binade64(-32..32),
        binade64(-32..32),
        binade64(-32..32),
        binade64(-32..32),
    )
        .prop_map(|(a, b, c, d)| {
            let left = Complex { re: a, im: b };
            [
                (left, Complex { re: c, im: d }),
                (
                    left,
                    Complex {
                        re: b * d / a,
                        im: d,
                    },
                ),
                (
                    left,
                    Complex {
                        re: c,
                        im: -(b * c) / a,
                    },
                ),
            ]
        })
}

/// `(Q, |q - Q|)` for $Q = (xy + zw)/(c^2 + d^2)$, with
/// `numerator = [x, y, z, w]` and `denominator = [c, d]`.
pub fn quotient_distance(numerator: [f64; 4], denominator: [f64; 2], computed: f64) -> (f64, f64) {
    let [first_left, first_right, second_left, second_right] = numerator;
    let (first, first_error) = exact_product(first_left, first_right);
    let (second, second_error) = exact_product(second_left, second_right);
    let mut terms = [
        first,
        second,
        first_error,
        second_error,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ];
    let (chunks, _) = terms.as_chunks_mut::<4>();
    for (slot, factor) in chunks.iter_mut().skip(1).zip(denominator) {
        let (high, low) = exact_product(computed, factor);
        let (high_high, high_low) = exact_product(high, factor);
        let (low_high, low_low) = exact_product(low, factor);
        *slot = [-high_high, -high_low, -low_high, -low_low];
    }
    let [real, imaginary] = denominator;
    let squares = real.mul_add(real, imaginary * imaginary);
    let residual = accurate_sum(terms);
    (computed + residual / squares, residual.abs() / squares)
}
