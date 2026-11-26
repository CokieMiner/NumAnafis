//! Inverse sine kernels: special values, symmetry, binary64 against `std`,
//! and the binary32 kernels against the binary64 ones.

use core::f64::consts::{FRAC_PI_2, PI};

use proptest::prelude::*;

use super::{
    Arcsine,
    support::{CASES, any32, binade64, same32, same64, within},
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Inside $(-1, 1)$, and at $1.25/x$ outside, where the rounded reciprocal
    /// keeps the `std` reference accurate.
    #[test]
    fn binary64_arcsines_are_odd_and_agree_with_std(x in binade64(-1022..0)) {
        prop_assert!(same64(Arcsine::asin(-x), -Arcsine::asin(x)));
        prop_assert!(within(Arcsine::asin(x), x.asin(), 2.0));
        prop_assert!(within(Arcsine::acos(x), x.acos(), 2.0));
        let outside = 1.25 / x;
        prop_assert!(same64(Arcsine::acsc(-outside), -Arcsine::acsc(outside)));
        prop_assert!(within(Arcsine::acsc(outside), outside.recip().asin(), 3.0));
        prop_assert!(within(Arcsine::asec(outside), outside.recip().acos(), 3.0));
    }

    #[test]
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "narrowing rounds the binary64 reference to nearest binary32"
    )]
    fn binary32_arcsines_round_the_binary64_ones(x in any32()) {
        let wide = f64::from(x);
        for (narrow, reference) in [
            (Arcsine::asin(x), Arcsine::asin(wide)),
            (Arcsine::acos(x), Arcsine::acos(wide)),
            (Arcsine::acsc(x), Arcsine::acsc(wide)),
            (Arcsine::asec(x), Arcsine::asec(wide)),
        ] {
            prop_assert!(same32(narrow, reference as f32));
        }
    }
}

#[test]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "the binary32 cases narrow the binary64 ones"
)]
fn special_values_follow_the_contract() {
    for (x, asin, acos, acsc, asec) in [
        (1.0, FRAC_PI_2, 0.0, FRAC_PI_2, 0.0),
        (-1.0, -FRAC_PI_2, PI, -FRAC_PI_2, PI),
        (0.0, 0.0, FRAC_PI_2, f64::NAN, f64::NAN),
        (-0.0, -0.0, FRAC_PI_2, f64::NAN, f64::NAN),
        (f64::INFINITY, f64::NAN, f64::NAN, 0.0, FRAC_PI_2),
        (f64::NEG_INFINITY, f64::NAN, f64::NAN, -0.0, FRAC_PI_2),
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN),
        (
            1.5,
            f64::NAN,
            f64::NAN,
            0.729_727_656_226_966_3,
            0.841_068_670_567_930_2,
        ),
    ] {
        assert!(same64(Arcsine::asin(x), asin), "asin({x})");
        assert!(same64(Arcsine::acos(x), acos), "acos({x})");
        assert!(same64(Arcsine::acsc(x), acsc), "acsc({x})");
        assert!(same64(Arcsine::asec(x), asec), "asec({x})");
        let narrow = x as f32;
        assert!(same32(Arcsine::asin(narrow), asin as f32), "asin({x})");
        assert!(same32(Arcsine::acos(narrow), acos as f32), "acos({x})");
        assert!(same32(Arcsine::acsc(narrow), acsc as f32), "acsc({x})");
        assert!(same32(Arcsine::asec(narrow), asec as f32), "asec({x})");
    }
}
