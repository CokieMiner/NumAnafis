//! Logarithm kernels: special values, exact results, binary64 against `std`
//! and against each other, and the binary32 kernels against the binary64
//! ones.

use proptest::prelude::*;

use super::{
    Logarithm,
    support::{CASES, any32, binade64, positive64, same32, same64, within},
};

/// $\ln x$, $\log_{2} x$, $\log_{10} x$.
fn all64(x: f64) -> [f64; 3] {
    [Logarithm::ln(x), Logarithm::log2(x), Logarithm::log10(x)]
}

fn all32(x: f32) -> [f32; 3] {
    [Logarithm::ln(x), Logarithm::log2(x), Logarithm::log10(x)]
}

/// Unit in the last place of a binary32 magnitude.
fn ulp32(value: f32) -> f32 {
    let field = value.to_bits() << 1 >> 24;
    if field <= 23 {
        f32::from_bits(1 << field.saturating_sub(1)).max(f32::from_bits(1))
    } else {
        f32::from_bits((field - 23) << 23)
    }
}

/// The binary64 value rounded, or within one binary32 ulp of it where it
/// lies next to a rounding boundary.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "narrowing rounds the binary64 reference to nearest binary32"
)]
fn rounds(narrow: f32, wide: f64) -> bool {
    let rounded = wide as f32;
    same32(narrow, rounded) || (f64::from(narrow) - wide).abs() <= f64::from(ulp32(rounded))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Every positive operand, and the values $1 + d$ and $1 - d/2$ at
    /// distances $d$ from $2^{-64}$ to 1, where the result is small.
    #[test]
    fn binary64_logarithms_agree_with_std(x in positive64(), distance in binade64(-64..0)) {
        let [ln, log2, log10] = all64(x);
        prop_assert!(within(ln, x.ln(), 2.0));
        prop_assert!(within(log2, x.log2(), 2.0));
        prop_assert!(within(log10, x.log10(), 2.0));
        for near in [1.0 + distance.abs(), 1.0 - distance.abs() / 2.0] {
            prop_assert!(within(Logarithm::ln(near), near.ln(), 2.0));
        }
    }

    /// `ln_1p` against `ln` where $1 + x$ is exact (multiples of $2^{-32}$ in
    /// $[-1/2, 1/2)$) and against $x - x^2/2$ for $|x| < 2^{-31}$, within
    /// $2^{-62}|x|$; `log` against the quotient of the logarithms.
    #[test]
    fn ln_1p_and_log_agree_with_ln(
        steps in any::<u32>(),
        tiny in binade64(-1022..-31),
        y in positive64(),
        base in positive64(),
    ) {
        let x = f64::from(steps).mul_add(f64::from_bits(0x3df0_0000_0000_0000), -0.5);
        prop_assert!(within(Logarithm::ln_1p(x), Logarithm::ln(1.0 + x), 2.0));
        prop_assert!(within(Logarithm::ln_1p(tiny), tiny - tiny * tiny / 2.0, 2.0));
        if base.to_bits() != 1.0_f64.to_bits() {
            let quotient = Logarithm::ln(y) / Logarithm::ln(base);
            prop_assert!(within(Logarithm::log(y, base), quotient, 3.0));
        }
    }

    #[test]
    fn binary32_logarithms_round_the_binary64_ones(x in any32()) {
        for (narrow, wide) in all32(x).into_iter().zip(all64(f64::from(x))) {
            prop_assert!(rounds(narrow, wide));
        }
        let shifted = x - 1.0;
        prop_assert!(rounds(Logarithm::ln_1p(shifted), Logarithm::ln_1p(f64::from(shifted))));
    }
}

#[test]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "the binary32 cases narrow exact binary64 values"
)]
fn special_values_follow_the_contract() {
    for (x, narrow) in [
        (f64::NAN, f32::NAN),
        (-1.0, -1.0),
        (-f64::MIN_POSITIVE, -f32::MIN_POSITIVE),
        (f64::NEG_INFINITY, f32::NEG_INFINITY),
    ] {
        assert!(all64(x).iter().all(|value| value.is_nan()));
        assert!(all32(narrow).iter().all(|value| value.is_nan()));
    }
    for (x, expected) in [
        (0.0, f64::NEG_INFINITY),
        (-0.0, f64::NEG_INFINITY),
        (f64::INFINITY, f64::INFINITY),
        (1.0, 0.0),
    ] {
        assert!(all64(x).iter().all(|&value| same64(value, expected)));
        assert!(
            all32(x as f32)
                .iter()
                .all(|&value| same32(value, expected as f32))
        );
    }
    for (x, expected) in [
        (0.0, 0.0),
        (-0.0, -0.0),
        (-1.0, f64::NEG_INFINITY),
        (f64::INFINITY, f64::INFINITY),
        (f64::from_bits(1), f64::from_bits(1)),
        (-f64::from_bits(1), -f64::from_bits(1)),
        (f64::NAN, f64::NAN),
        (-1.5, f64::NAN),
        (f64::NEG_INFINITY, f64::NAN),
    ] {
        assert!(same64(Logarithm::ln_1p(x), expected), "{x:e}");
        assert!(same32(Logarithm::ln_1p(x as f32), expected as f32), "{x:e}");
    }
    for (x, base, expected) in [
        (8.0, 2.0, 3.0),
        (1.0, 1.0, f64::NAN),
        (2.0, 1.0, f64::INFINITY),
        (0.5, 1.0, f64::NEG_INFINITY),
        (0.0, 2.0, f64::NEG_INFINITY),
        (-1.0, 2.0, f64::NAN),
        (2.0, 0.0, -0.0),
        (2.0, f64::INFINITY, 0.0),
        (1.0, 0.5, -0.0),
        (1.0, 2.0, 0.0),
        (f64::INFINITY, 0.5, f64::NEG_INFINITY),
    ] {
        assert!(
            same64(Logarithm::log(x, base), expected),
            "log({x}, {base})"
        );
        assert!(
            same32(Logarithm::log(x as f32, base as f32), expected as f32),
            "log({x}, {base})"
        );
    }
}

#[test]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "small integers and powers of ten below 2^24 convert exactly"
)]
fn exact_logarithms_are_exact() {
    for exponent in -1074..1024 {
        let power = if exponent >= -1022 {
            f64::from_bits(u64::try_from(exponent + 1023).unwrap_or(0) << 52)
        } else {
            f64::from_bits(1 << (exponent + 1074))
        };
        assert!(
            same64(Logarithm::log2(power), f64::from(exponent)),
            "2^{exponent}"
        );
        assert!(
            same64(Logarithm::log(power, 2.0), f64::from(exponent)),
            "2^{exponent}"
        );
    }
    for exponent in -149..128 {
        let power = if exponent >= -126 {
            f32::from_bits(u32::try_from(exponent + 127).unwrap_or(0) << 23)
        } else {
            f32::from_bits(1 << (exponent + 149))
        };
        assert!(
            same32(Logarithm::log2(power), exponent as f32),
            "2^{exponent}"
        );
    }
    let mut power = 1.0_f64;
    for exponent in 0..23 {
        assert!(
            same64(Logarithm::log10(power), f64::from(exponent)),
            "10^{exponent}"
        );
        assert!(
            same32(Logarithm::log10(power as f32), exponent as f32),
            "10^{exponent}"
        );
        power *= 10.0;
    }
}
