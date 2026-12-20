//! Inverse hyperbolic tangent kernels: special values, symmetry, binary64
//! against `std`, and the binary32 kernels against the binary64 ones.

use proptest::prelude::*;

use super::{
    AreaTangent,
    support::{CASES, any32, binade64, same32, same64, within},
};

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// The `std` `atanh` is $\operatorname{ln_{1p}}(2x/(1 - x))/2$, which loses
    /// accuracy next to $-1$, so the references take $|x|$. `acoth` is checked
    /// at $1.25/x$, where the rounded reciprocal keeps the reference accurate,
    /// and both next to 1, where $1 - |x|$ and $|x| - 1$ are exact.
    #[test]
    fn binary64_area_tangents_are_odd_and_agree_with_std(x in binade64(-1022..0)) {
        prop_assert!(same64(AreaTangent::atanh(-x), -AreaTangent::atanh(x)));
        prop_assert!(within(AreaTangent::atanh(x), x.abs().atanh().copysign(x), 2.0));
        let outside = 1.25 / x;
        prop_assert!(same64(AreaTangent::acoth(-outside), -AreaTangent::acoth(outside)));
        prop_assert!(within(
            AreaTangent::acoth(outside),
            outside.recip().abs().atanh().copysign(outside),
            3.0
        ));
        let offset = x.abs().max(1e-12) / 64.0;
        let near = 1.0 - offset;
        prop_assert!(within(AreaTangent::atanh(near), near.atanh(), 2.0));
        let beyond = 1.0 + offset;
        let expected = ((beyond + 1.0) / (beyond - 1.0)).ln() / 2.0;
        prop_assert!(within(AreaTangent::acoth(beyond), expected, 3.0));
    }

    #[test]
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "narrowing rounds the binary64 reference to nearest binary32"
    )]
    fn binary32_area_tangents_round_the_binary64_ones(x in any32()) {
        let wide = f64::from(x);
        for (narrow, reference) in [
            (AreaTangent::atanh(x), AreaTangent::atanh(wide)),
            (AreaTangent::acoth(x), AreaTangent::acoth(wide)),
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
    let infinity = f64::INFINITY;
    for (x, atanh, acoth) in [
        (0.0, 0.0, f64::NAN),
        (-0.0, -0.0, f64::NAN),
        (1.0, infinity, infinity),
        (-1.0, -infinity, -infinity),
        (infinity, f64::NAN, 0.0),
        (-infinity, f64::NAN, -0.0),
        (f64::NAN, f64::NAN, f64::NAN),
        (0.5, 0.549_306_144_334_054_9, f64::NAN),
        (2.0, f64::NAN, 0.549_306_144_334_054_9),
    ] {
        assert!(same64(AreaTangent::atanh(x), atanh), "atanh({x})");
        assert!(same64(AreaTangent::acoth(x), acoth), "acoth({x})");
        let narrow = x as f32;
        assert!(
            same32(AreaTangent::atanh(narrow), atanh as f32),
            "atanh({x})"
        );
        assert!(
            same32(AreaTangent::acoth(narrow), acoth as f32),
            "acoth({x})"
        );
    }
    assert!(same64(AreaTangent::acoth(-f64::MAX), -1.0 / f64::MAX));
}
