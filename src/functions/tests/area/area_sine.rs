//! Inverse hyperbolic sine kernels: special values, symmetry, binary64
//! against `std`, and the binary32 kernels against the binary64 ones.

use core::f64::consts::LN_2;

use proptest::prelude::*;

use super::{
    AreaSine,
    support::{CASES, any32, binade64, same32, same64, within, within32},
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// `acsch` at $x$ against `asinh` at the rounded $1/x$, which is well
    /// conditioned; `acosh` above 1 and `asech` below $0.8$, where the rounded
    /// reciprocal keeps the reference accurate.
    #[test]
    fn binary64_area_sines_are_odd_and_agree_with_std(x in binade64(-1022..1023)) {
        prop_assert!(same64(AreaSine::asinh(-x), -AreaSine::asinh(x)));
        prop_assert!(same64(AreaSine::acsch(-x), -AreaSine::acsch(x)));
        prop_assert!(within(AreaSine::asinh(x), x.asinh(), 2.0));
        prop_assert!(within(AreaSine::acsch(x), x.recip().asinh(), 3.0));
        let above = 1.0 + x.abs();
        prop_assert!(within(AreaSine::acosh(above), above.acosh(), 2.0));
        let below = 0.8 / (1.0 + x.abs());
        prop_assert!(within(AreaSine::asech(below), below.recip().acosh(), 3.0));
    }

    /// The binary32 kernels within their bounds of `area_sine.md`
    /// ($2^{-19}$, $2^{-17}$, $2^{-18}$, $2^{-16}$ beyond half an ulp) of the
    /// binary64 values.
    #[test]
    fn binary32_area_sines_hold_their_bounds(x in any32()) {
        let wide = f64::from(x);
        for (narrow, reference, excess) in [
            (AreaSine::asinh(x), AreaSine::asinh(wide), 0x3ec0_0000_0000_0000),
            (AreaSine::acosh(x), AreaSine::acosh(wide), 0x3ee0_0000_0000_0000),
            (AreaSine::acsch(x), AreaSine::acsch(wide), 0x3ed0_0000_0000_0000),
            (AreaSine::asech(x), AreaSine::asech(wide), 0x3ef0_0000_0000_0000),
        ] {
            prop_assert!(within32(narrow, reference, f64::from_bits(excess)), "{x}: {narrow} against {reference}");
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
    let infinity = f64::INFINITY;
    for (x, asinh, acosh, acsch, asech) in [
        (0.0, 0.0, f64::NAN, infinity, infinity),
        (-0.0, -0.0, f64::NAN, -infinity, f64::NAN),
        (1.0, 0.881_373_587_019_543, 0.0, 0.881_373_587_019_543, 0.0),
        (infinity, infinity, infinity, 0.0, f64::NAN),
        (-infinity, -infinity, f64::NAN, -0.0, f64::NAN),
        (f64::NAN, f64::NAN, f64::NAN, f64::NAN, f64::NAN),
        (
            0.5,
            0.481_211_825_059_603_47,
            f64::NAN,
            1.443_635_475_178_810_3,
            1.316_957_896_924_816_7,
        ),
        (
            -1.0,
            -0.881_373_587_019_543,
            f64::NAN,
            -0.881_373_587_019_543,
            f64::NAN,
        ),
    ] {
        assert!(same64(AreaSine::asinh(x), asinh), "asinh({x})");
        assert!(same64(AreaSine::acosh(x), acosh), "acosh({x})");
        assert!(same64(AreaSine::acsch(x), acsch), "acsch({x})");
        assert!(same64(AreaSine::asech(x), asech), "asech({x})");
        let narrow = x as f32;
        assert!(same32(AreaSine::asinh(narrow), asinh as f32), "asinh({x})");
        assert!(same32(AreaSine::acosh(narrow), acosh as f32), "acosh({x})");
        assert!(same32(AreaSine::acsch(narrow), acsch as f32), "acsch({x})");
        assert!(same32(AreaSine::asech(narrow), asech as f32), "asech({x})");
    }
}

#[test]
fn reciprocal_functions_reach_the_ends_of_the_range() {
    let tiny = f64::from_bits(1);
    assert!(within(AreaSine::acsch(tiny), LN_2 - tiny.ln(), 1.0));
    assert!(within(AreaSine::asech(tiny), LN_2 - tiny.ln(), 1.0));
    assert!(same64(AreaSine::acsch(-f64::MAX), -1.0 / f64::MAX));
}
