//! Real exponential kernels: binary64 against `std`, the binary32 kernels
//! against the binary64 ones, special values, exact powers, and the limits of
//! each format.

use proptest::prelude::*;

use super::{
    Exponential,
    support::{CASES, binade32, binade64, same32, same64, within},
};

/// $e^x$, $2^x$, $10^x$, and $e^x - 1$.
fn all64(x: f64) -> [f64; 4] {
    [
        Exponential::exp(x),
        Exponential::exp2(x),
        Exponential::exp10(x),
        Exponential::exp_m1(x),
    ]
}

fn all32(x: f32) -> [f32; 4] {
    [
        Exponential::exp(x),
        Exponential::exp2(x),
        Exponential::exp10(x),
        Exponential::exp_m1(x),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Operands from the subnormal range to past both limits; `std` has no
    /// `exp10`, so its reference is `powf` with base 10. Finite references,
    /// subnormal ones included, are met within two ulps.
    #[test]
    fn binary64_exponentials_agree_with_std(
        x in prop_oneof![binade64(-1023..11), -1100.0..1100.0_f64],
    ) {
        let references = [x.exp(), x.exp2(), 10.0_f64.powf(x), x.exp_m1()];
        for (value, reference) in all64(x).into_iter().zip(references) {
            if reference.is_finite() {
                prop_assert!(within(value, reference, 2.0), "{value:e} against {reference:e}");
            } else {
                prop_assert!(same64(value, reference));
            }
        }
    }

    /// The binary64 kernels err by at most $0.5 + 2^{-6}$ binary64 ULP
    /// (`exp.md`), below $2^{-52}$ relative; the binary32 bound is at most
    /// $0.5 + 2^{-18}$ ULP. Exponents in $[-30, 7]$ give every binary32
    /// result, from subnormal to overflow.
    #[test]
    fn binary32_kernels_stay_within_their_bound_of_binary64(narrow in binade32(-30..8)) {
        let wide = all64(f64::from(narrow));
        for (value, reference) in all32(narrow).into_iter().zip(wide) {
            if value.is_infinite() {
                prop_assert!(reference > f64::from(f32::MAX));
            } else {
                let magnitude = f64::from(value).abs().max(reference.abs());
                // One binary32 ulp of the larger magnitude, or the subnormal spacing.
                let exponent = (magnitude.to_bits() >> 52).saturating_sub(23);
                let spacing = f64::from_bits(exponent.max(1023 - 149) << 52);
                let allowance = spacing * (0.5 + f64::from_bits(0x3ed0_0000_0000_0000));
                let reference_error = magnitude * f64::from_bits(0x3cb0_0000_0000_0000);
                prop_assert!(
                    (f64::from(value) - reference).abs() <= allowance + reference_error,
                    "{value} against {reference}"
                );
            }
        }
    }
}

#[test]
fn special_values_follow_the_contract() {
    assert!(all64(f64::NAN).iter().all(|value| value.is_nan()));
    assert!(all32(f32::NAN).iter().all(|value| value.is_nan()));
    assert!(
        all64(f64::INFINITY)
            .iter()
            .all(|&value| same64(value, f64::INFINITY))
    );
    assert!(
        all32(f32::INFINITY)
            .iter()
            .all(|&value| same32(value, f32::INFINITY))
    );
    let wide = all64(f64::NEG_INFINITY);
    assert!(
        wide.iter()
            .zip([0.0, 0.0, 0.0, -1.0])
            .all(|(&value, expected)| same64(value, expected))
    );
    let narrow = all32(f32::NEG_INFINITY);
    assert!(
        narrow
            .iter()
            .zip([0.0, 0.0, 0.0, -1.0])
            .all(|(&value, expected)| same32(value, expected))
    );
    for zero in [0.0, -0.0] {
        let [natural, binary, decimal, minus_one] = all64(zero);
        assert!(same64(natural, 1.0) && same64(binary, 1.0) && same64(decimal, 1.0));
        assert!(same64(minus_one, zero), "exp_m1({zero})");
    }
    for zero in [0.0_f32, -0.0] {
        let [natural, binary, decimal, minus_one] = all32(zero);
        assert!(same32(natural, 1.0) && same32(binary, 1.0) && same32(decimal, 1.0));
        assert!(same32(minus_one, zero), "exp_m1({zero})");
    }
}

#[test]
fn exact_powers_and_the_limits_of_each_format_are_exact() {
    // Within 0.5 + 2^-6 ULP of a representable value that is not a power of
    // two, only that value fits; 2^n is formed exactly.
    for exponent in -1074_i16..1024 {
        let power = if exponent >= -1022 {
            f64::from_bits(1023_u64.wrapping_add_signed(i64::from(exponent)) << 52)
        } else {
            f64::from_bits(1 << (exponent + 1074))
        };
        assert!(
            same64(Exponential::exp2(f64::from(exponent)), power),
            "2^{exponent}"
        );
    }
    for exponent in -149_i16..128 {
        let power = if exponent >= -126 {
            f32::from_bits(127_u32.wrapping_add_signed(i32::from(exponent)) << 23)
        } else {
            f32::from_bits(1 << (exponent + 149))
        };
        assert!(
            same32(Exponential::exp2(f32::from(exponent)), power),
            "2^{exponent}"
        );
    }
    let mut wide = 1.0_f64;
    for exponent in 0..=22_u8 {
        assert!(
            same64(Exponential::exp10(f64::from(exponent)), wide),
            "10^{exponent}"
        );
        wide *= 10.0;
    }
    let mut narrow = 1.0_f32;
    for exponent in 0..=10_u8 {
        assert!(
            same32(Exponential::exp10(f32::from(exponent)), narrow),
            "10^{exponent}"
        );
        narrow *= 10.0;
    }
    // Operands on either side of overflow and of half the least subnormal.
    let wide_functions: [fn(f64) -> f64; 3] =
        [Exponential::exp, Exponential::exp2, Exponential::exp10];
    for (function, (below, above)) in
        wide_functions
            .into_iter()
            .zip([(709.78, 709.79), (1023.999, 1024.0), (308.25, 308.26)])
    {
        assert!(
            function(below).is_finite() && same64(function(above), f64::INFINITY),
            "{below}"
        );
    }
    // Up to the cut-off 308.5 and beyond, where 2^m would leave the format.
    for above in [308.3, 308.6, 308.99, 309.5] {
        assert!(same64(Exponential::exp10(above), f64::INFINITY), "{above}");
    }
    let least = f64::from_bits(1);
    assert!(same64(Exponential::exp(-745.13), least) && same64(Exponential::exp(-745.14), 0.0));
    assert!(same64(Exponential::exp2(-1074.0), least) && same64(Exponential::exp2(-1075.0), 0.0));
    assert!(same64(Exponential::exp10(-323.6), least) && same64(Exponential::exp10(-323.7), 0.0));
    assert!(same64(Exponential::exp_m1(-40.0), -1.0) && same64(Exponential::exp_m1(-1e4), -1.0));
    let narrow_functions: [fn(f32) -> f32; 3] =
        [Exponential::exp, Exponential::exp2, Exponential::exp10];
    for (function, (below, above)) in
        narrow_functions
            .into_iter()
            .zip([(88.72, 88.73), (127.99, 128.0), (38.53, 38.54)])
    {
        assert!(
            function(below).is_finite() && same32(function(above), f32::INFINITY),
            "{below}"
        );
    }
    let least32 = f32::from_bits(1);
    assert!(
        same32(Exponential::exp2(-149.0_f32), least32)
            && same32(Exponential::exp2(-150.0_f32), 0.0)
    );
    assert!(same32(Exponential::exp_m1(-20.0_f32), -1.0));
}
