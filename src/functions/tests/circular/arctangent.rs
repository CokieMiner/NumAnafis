//! Inverse tangent kernels: special values, symmetry, binary64 against `std`,
//! and the binary32 kernels against the binary64 ones.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use proptest::prelude::*;

use super::{
    Arctangent,
    support::{CASES, any32, any64, binade64, same32, same64, within},
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    #[test]
    fn binary64_arctangents_are_odd_and_agree_with_std(x in any64(), y in any64()) {
        prop_assert!(same64(Arctangent::atan(-x), -Arctangent::atan(x)));
        prop_assert!(same64(Arctangent::atan2(-y, x), -Arctangent::atan2(y, x)));
        if x.is_finite() && y.is_finite() {
            prop_assert!(within(Arctangent::atan(x), x.atan(), 2.0));
            prop_assert!(within(Arctangent::atan2(y, x), y.atan2(x), 2.0));
        }
    }

    /// Moderate operands reach every row of the table on both sides of 1;
    /// `acot` takes $\pi/2 - \arctan x$ below 1, where it does not cancel, and
    /// $\arctan(1/x)$ above.
    #[test]
    fn binary64_arctangents_agree_with_std_on_every_row(x in binade64(-7..9)) {
        prop_assert!(within(Arctangent::atan(x), x.atan(), 2.0));
        let reference = if x.abs() < 1.0 {
            FRAC_PI_2.copysign(x) - x.atan()
        } else {
            x.recip().atan()
        };
        prop_assert!(within(Arctangent::acot(x), reference, 2.0));
        prop_assert!(within(Arctangent::atan2(x, -1.5), x.atan2(-1.5), 2.0));
    }

    /// Each value is the binary64 one rounded, or within one binary32 ulp of
    /// it where that value lies next to a rounding boundary.
    #[test]
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "narrowing rounds the binary64 reference to nearest binary32"
    )]
    fn binary32_arctangents_round_the_binary64_ones(x in any32(), y in any32()) {
        for (narrow, wide) in [
            (Arctangent::atan(x), Arctangent::atan(f64::from(x))),
            (Arctangent::acot(x), Arctangent::acot(f64::from(x))),
            (Arctangent::atan2(y, x), Arctangent::atan2(f64::from(y), f64::from(x))),
        ] {
            let rounded = wide as f32;
            let step = f32::from_bits(rounded.abs().to_bits() + 1) - rounded.abs();
            prop_assert!(
                same32(narrow, rounded) || (f64::from(narrow) - wide).abs() <= f64::from(step)
            );
        }
    }
}

#[test]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "the binary32 cases narrow the binary64 ones"
)]
fn special_values_follow_annex_f() {
    for (x, atan, acot) in [
        (0.0, 0.0, FRAC_PI_2),
        (-0.0, -0.0, -FRAC_PI_2),
        (f64::INFINITY, FRAC_PI_2, 0.0),
        (f64::NEG_INFINITY, -FRAC_PI_2, -0.0),
        (f64::NAN, f64::NAN, f64::NAN),
        (1.0, FRAC_PI_4, FRAC_PI_4),
    ] {
        assert!(same64(Arctangent::atan(x), atan), "atan({x})");
        assert!(same64(Arctangent::acot(x), acot), "acot({x})");
        assert!(same32(Arctangent::atan(x as f32), atan as f32), "atan({x})");
        assert!(same32(Arctangent::acot(x as f32), acot as f32), "acot({x})");
    }
    let infinity = f64::INFINITY;
    for (y, x, expected) in [
        (0.0, 0.0, 0.0),
        (-0.0, 0.0, -0.0),
        (0.0, -0.0, PI),
        (-0.0, -0.0, -PI),
        (0.0, -1.0, PI),
        (-0.0, 2.0, -0.0),
        (1.0, 0.0, FRAC_PI_2),
        (-1.0, -0.0, -FRAC_PI_2),
        (infinity, infinity, FRAC_PI_4),
        (-infinity, infinity, -FRAC_PI_4),
        (infinity, -infinity, 3.0 * FRAC_PI_4),
        (-infinity, 5.0, -FRAC_PI_2),
        (3.0, infinity, 0.0),
        (-3.0, -infinity, -PI),
        (1.0, 1.0, FRAC_PI_4),
        (-1.0, -1.0, -3.0 * FRAC_PI_4),
        (f64::NAN, 1.0, f64::NAN),
        (1.0, f64::NAN, f64::NAN),
    ] {
        assert!(same64(Arctangent::atan2(y, x), expected), "atan2({y}, {x})");
        assert!(
            same32(Arctangent::atan2(y as f32, x as f32), expected as f32),
            "atan2({y}, {x})"
        );
    }
}
