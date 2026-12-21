//! Real Riemann zeta function: special values, exact Bernoulli values at
//! nonpositive integers, positive even values, rounding and overflow edges,
//! and binary32 against binary64.

use proptest::prelude::*;

use super::{
    ZetaFunction,
    support::{CASES, any32, same32, same64, within, within32},
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    #[test]
    fn binary32_matches_binary64(x in any32()) {
        let actual = x.zeta();
        let wide = f64::from(x).zeta();
        if wide.is_nan() {
            prop_assert!(actual.is_nan());
        } else if wide.is_infinite() || wide == 0.0 || wide.abs() >= f64::from(f32::MAX) {
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                reason = "Checking exact sign of zero or overflow in binary32"
            )]
            let reference = wide as f32;
            prop_assert!(same32(actual, reference), "x={x}, actual={actual}, ref={reference}");
        } else {
            prop_assert!(within32(actual, wide, 1.0), "x={x}, actual={actual}, wide={wide}");
        }
    }
}

/// Known values $\zeta(x)$ for selected points (Arb): `(x, expected)`.
const KNOWN: [(f64, f64); 14] = [
    (-13.0, -1.0 / 12.0),
    (-11.0, 691.0 / 32760.0),
    (-9.0, -1.0 / 132.0),
    (-7.0, 1.0 / 240.0),
    (-5.0, -1.0 / 252.0),
    (-3.0, 1.0 / 120.0),
    (-1.0, -1.0 / 12.0),
    (-0.5, f64::from_bits(0xbfca_9c04_0cc8_8789)),
    (0.0, -0.5),
    (0.5, f64::from_bits(0xbff7_5d9c_b07e_73ff)),
    (2.0, f64::from_bits(0x3ffa_51a6_6253_07d3)),
    (3.0, f64::from_bits(0x3ff3_3ba0_04f0_0621)),
    (4.0, f64::from_bits(0x3ff1_5132_2ac7_d848)),
    (53.0, f64::from_bits(0x3ff0_0000_0000_0001)),
];

#[test]
fn special_values() {
    assert!(f64::NAN.zeta().is_nan());
    assert!(1.0_f64.zeta().is_nan());
    assert!(f64::NEG_INFINITY.zeta().is_nan());
    assert!(same64(f64::INFINITY.zeta(), 1.0));
    assert!(same64(0.0_f64.zeta(), -0.5));
    assert!(same64((-0.0_f64).zeta(), -0.5));
    assert!(same64(54.0_f64.zeta(), 1.0));
    assert!(same64(
        53.0_f64.next_up().zeta(),
        f64::from_bits(0x3ff0_0000_0000_0001)
    ));
    assert!(same64((53.0_f64 + 1e-9).zeta(), 1.0));

    assert!(f32::NAN.zeta().is_nan());
    assert!(1.0_f32.zeta().is_nan());
    assert!(f32::NEG_INFINITY.zeta().is_nan());
    assert!(same32(f32::INFINITY.zeta(), 1.0));
    assert!(same32(0.0_f32.zeta(), -0.5));
    assert!(same32((-0.0_f32).zeta(), -0.5));
    assert!(same32(25.0_f32.zeta(), 1.0));
    assert!(same32(24.0_f32.zeta(), f32::from_bits(0x3f80_0001)));
    assert!(same32(
        24.0_f32.next_up().zeta(),
        f32::from_bits(0x3f80_0001)
    ));
    assert!(same32(24.001_f32.zeta(), 1.0));
}

#[test]
fn trivial_zeros_and_signs() {
    for m in 1_u32..=150 {
        let even = -2.0 * f64::from(m);
        assert!(same64(even.zeta(), 0.0), "zeta({even}) must be +0");
    }
    for &huge_even in &[-f64::from_bits(0x4340_0000_0000_0000), -1e20, -f64::MAX] {
        assert!(same64(huge_even.zeta(), 0.0));
    }
    for m in 1_u16..=50 {
        let even = -2.0 * f32::from(m);
        assert!(same32(even.zeta(), 0.0), "f32 zeta({even}) must be +0");
    }
    assert!(same32((-16_777_216.0_f32).zeta(), 0.0));
    assert!(same32((-f32::MAX).zeta(), 0.0));

    // Pole limits: negative just below 1, positive just above 1.
    assert!(1.0_f64.next_down().zeta() < -1e15);
    assert!(1.0_f64.next_up().zeta() > 1e15);

    // Overflow signs below -270 (f64) and -70 (f32).
    assert_eq!((-270.0_f64).next_down().zeta(), f64::INFINITY);
    assert_eq!((-270.0_f64).next_up().zeta(), f64::NEG_INFINITY);
    assert_eq!((-272.0_f64).next_down().zeta(), f64::NEG_INFINITY);
    assert_eq!((-272.0_f64).next_up().zeta(), f64::INFINITY);
    assert!((-266.0_f64).next_down().zeta().is_finite());

    assert_eq!((-70.0_f32).next_down().zeta(), f32::INFINITY);
    assert_eq!((-70.0_f32).next_up().zeta(), f32::NEG_INFINITY);
    assert!((-68.0_f32).next_down().zeta().is_finite());
}

#[test]
fn known_values() {
    for (x, expected) in KNOWN {
        let actual = x.zeta();
        assert!(
            within(actual, expected, 1.0),
            "zeta({x}): actual={actual:e}, expected={expected:e}"
        );
    }
}
