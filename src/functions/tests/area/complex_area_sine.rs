//! Complex inverse sine kernels: Annex G special values and the limits of the
//! reciprocal functions, symmetry, the axes against the real kernels, the
//! textbook formulas where they are well conditioned, the regimes of the cold
//! path with known results, and the binary32 kernels against the binary64
//! ones.

use core::f64::consts::{FRAC_PI_2, FRAC_PI_4, LN_2, PI};

use proptest::prelude::*;

use crate::types::Complex;

use super::{
    Arcsine, Arctangent, AreaSine, ComplexArcsine, ComplexAreaSine, Logarithm,
    support::{CASES, any32, binade32, binade64, same64, ulp, within32},
};

/// The names of the functions in the order of `all64`.
const NAMES: [&str; 8] = [
    "asin", "acos", "asinh", "acosh", "acsc", "asec", "acsch", "asech",
];

/// $\arcsin$, $\arccos$, $\operatorname{asinh}$, $\operatorname{acosh}$,
/// $\operatorname{arccsc}$, $\operatorname{arcsec}$, $\operatorname{acsch}$,
/// and $\operatorname{asech}$ of a binary64 operand.
fn all64(re: f64, im: f64) -> [Complex<f64>; 8] {
    let z = Complex { re, im };
    [
        ComplexArcsine::asin(z),
        ComplexArcsine::acos(z),
        ComplexAreaSine::asinh(z),
        ComplexAreaSine::acosh(z),
        ComplexArcsine::acsc(z),
        ComplexArcsine::asec(z),
        ComplexAreaSine::acsch(z),
        ComplexAreaSine::asech(z),
    ]
}

/// Asserts equal components, NaN matching NaN and, with a NaN operand, a zero
/// matching a zero of either sign; `None` skips a function.
fn expect(re: f64, im: f64, expected: [Option<(f64, f64)>; 8]) {
    let loose = re.is_nan() || im.is_nan();
    let matches =
        |left: f64, right: f64| same64(left, right) || (loose && left == 0.0 && right == 0.0);
    for ((value, wanted), name) in all64(re, im).into_iter().zip(expected).zip(NAMES) {
        if let Some((real, imaginary)) = wanted {
            assert!(
                matches(value.re, real) && matches(value.im, imaginary),
                "{name}({re}, {im}): {value:?}"
            );
        }
    }
}

/// Asserts components within one ulp of the expected values; `None` skips a
/// function.
fn near(re: f64, im: f64, expected: [Option<(f64, f64)>; 8]) {
    for ((value, wanted), name) in all64(re, im).into_iter().zip(expected).zip(NAMES) {
        if let Some((real, imaginary)) = wanted {
            assert!(
                (value.re - real).abs() <= ulp(real)
                    && (value.im - imaginary).abs() <= ulp(imaginary),
                "{name}({re:e}, {im:e}): {value:?} vs ({real:e}, {imaginary:e})"
            );
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(CASES))]

    /// Conjugation for all eight functions; the sines and cosecants are odd.
    #[test]
    fn inverse_sines_are_symmetric(re in binade64(-1022..1023), im in binade64(-1022..1023)) {
        let values = all64(re, im);
        let negated = all64(-re, -im);
        let conjugated = all64(re, -im);
        for (index, ((value, opposite), conjugate)) in values.into_iter().zip(negated).zip(conjugated).enumerate() {
            prop_assert!(same64(conjugate.re, value.re) && same64(conjugate.im, -value.im));
            prop_assert!(index % 2 == 1 || (same64(opposite.re, -value.re) && same64(opposite.im, -value.im)));
        }
    }

    /// The real axis takes the real functions bit for bit, and the imaginary
    /// axis $i\operatorname{asinh} y$ and $-i\operatorname{acsch} y$.
    #[test]
    fn the_axes_take_the_real_kernels(re in binade64(-1022..1023), im in binade64(-1022..1023)) {
        let magnitude = re.abs();
        let angle = if re < 0.0 { PI } else { 0.0 };
        let (asin, acos, acosh) = if magnitude <= 1.0 {
            ((Arcsine::asin(re), 0.0), (Arcsine::acos(re), -0.0), (0.0, Arcsine::acos(re)))
        } else {
            let area = AreaSine::acosh(magnitude);
            ((FRAC_PI_2.copysign(re), area), (angle, -area), (area, angle))
        };
        let (acsc, asec, asech) = if magnitude >= 1.0 {
            ((Arcsine::acsc(re), -0.0), (Arcsine::asec(re), 0.0), (0.0, -Arcsine::asec(re)))
        } else {
            let area = AreaSine::asech(magnitude);
            ((FRAC_PI_2.copysign(re), -area), (angle, area), (area, -angle))
        };
        expect(re, 0.0, [Some(asin), Some(acos), None, Some(acosh), Some(acsc), Some(asec), None, Some(asech)]);
        let asinh = (im.abs() <= 1.0).then(|| (0.0, Arcsine::asin(im)));
        expect(
            0.0,
            im,
            [
                Some((0.0, AreaSine::asinh(im))),
                Some((FRAC_PI_2, -AreaSine::asinh(im))),
                asinh,
                None,
                Some((0.0, -AreaSine::acsch(im))),
                None,
                None,
                None,
            ],
        );
    }

    /// Away from the axes and the branch points, Hull, Fairgrieve, and Tang's
    /// $A = (|z + 1| + |z - 1|)/2$ gives $\operatorname{Im}\arcsin z = \operatorname{acosh}A$
    /// and $\operatorname{Re}\arcsin z = \arcsin(a/A)$; the angles of `asin`
    /// and `acos` add to $\pi/2$.
    #[test]
    fn parts_agree_with_the_textbook_formulas(re in 0.01..100.0_f64, im in 0.5..100.0_f64) {
        let [sine, cosine, ..] = all64(re, im);
        let big = (re + 1.0).hypot(im).midpoint((re - 1.0).hypot(im));
        let area = AreaSine::acosh(big);
        prop_assert!((sine.im - area).abs() <= 8.0 * ulp(area), "{} vs {area}", sine.im);
        prop_assert!(same64(cosine.im, -sine.im));
        let angle = Arcsine::asin(re / big);
        prop_assert!(re / big >= 0.9 || (sine.re - angle).abs() <= 8.0 * ulp(angle), "{} vs {angle}", sine.re);
        prop_assert!((sine.re + cosine.re - FRAC_PI_2).abs() <= 2.0 * ulp(FRAC_PI_2));
    }

    /// Within $0.5 + 2^{-18}$ binary32 ULP of the binary64 functions, for
    /// every operand and next to the branch points $\pm 1$, where $E$ and
    /// $|1 - z^2|$ are small.
    #[test]
    fn binary32_inverse_sines_stay_within_their_bound_of_binary64(
        (re, im) in prop_oneof![(any32(), any32()), (binade32(-1..1), binade32(-60..2))],
    ) {
        let narrow = Complex { re, im };
        let wide = all64(f64::from(re), f64::from(im));
        let values = [
            ComplexArcsine::asin(narrow),
            ComplexArcsine::acos(narrow),
            ComplexAreaSine::asinh(narrow),
            ComplexAreaSine::acosh(narrow),
            ComplexArcsine::acsc(narrow),
            ComplexArcsine::asec(narrow),
            ComplexAreaSine::acsch(narrow),
            ComplexAreaSine::asech(narrow),
        ];
        let excess = f64::from_bits(0x3ed0_0000_0000_0000);
        for (value, reference) in values.into_iter().zip(wide) {
            prop_assert!(within32(value.re, reference.re, excess), "{value:?} against {reference:?}");
            prop_assert!(within32(value.im, reference.im, excess), "{value:?} against {reference:?}");
        }
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "One table of the Annex G values and limits of eight functions"
)]
fn special_values_follow_annex_g() {
    let nan = f64::NAN;
    // asin (-i casinh(iz), G.6.2.2), acos (G.6.1.1), asinh (G.6.2.2), and
    // acosh (G.6.2.1); a NaN imaginary part signs as +0.
    let quadrant = |asin, acos, asinh, acosh| {
        [
            Some(asin),
            Some(acos),
            Some(asinh),
            Some(acosh),
            None,
            None,
            None,
            None,
        ]
    };
    expect(
        0.0,
        0.0,
        quadrant((0.0, 0.0), (FRAC_PI_2, -0.0), (0.0, 0.0), (0.0, FRAC_PI_2)),
    );
    expect(
        -0.0,
        0.0,
        quadrant(
            (-0.0, 0.0),
            (FRAC_PI_2, -0.0),
            (-0.0, 0.0),
            (0.0, FRAC_PI_2),
        ),
    );
    expect(
        0.0,
        nan,
        quadrant((0.0, nan), (FRAC_PI_2, nan), (nan, nan), (nan, nan)),
    );
    expect(
        1.0,
        nan,
        quadrant((nan, nan), (nan, nan), (nan, nan), (nan, nan)),
    );

    let (infinity, three_quarters) = (f64::INFINITY, 3.0 * FRAC_PI_4);
    // The same functions at infinite components.
    expect(
        1.0,
        infinity,
        quadrant(
            (0.0, infinity),
            (FRAC_PI_2, -infinity),
            (infinity, FRAC_PI_2),
            (infinity, FRAC_PI_2),
        ),
    );
    expect(
        infinity,
        1.0,
        quadrant(
            (FRAC_PI_2, infinity),
            (0.0, -infinity),
            (infinity, 0.0),
            (infinity, 0.0),
        ),
    );
    expect(
        -infinity,
        1.0,
        quadrant(
            (-FRAC_PI_2, infinity),
            (PI, -infinity),
            (-infinity, 0.0),
            (infinity, PI),
        ),
    );
    expect(
        infinity,
        infinity,
        quadrant(
            (FRAC_PI_4, infinity),
            (FRAC_PI_4, -infinity),
            (infinity, FRAC_PI_4),
            (infinity, FRAC_PI_4),
        ),
    );
    expect(
        -infinity,
        infinity,
        quadrant(
            (-FRAC_PI_4, infinity),
            (three_quarters, -infinity),
            (-infinity, FRAC_PI_4),
            (infinity, three_quarters),
        ),
    );
    expect(
        infinity,
        nan,
        quadrant(
            (nan, infinity),
            (nan, -infinity),
            (infinity, nan),
            (infinity, nan),
        ),
    );
    expect(
        nan,
        0.0,
        quadrant((nan, nan), (nan, nan), (nan, 0.0), (nan, nan)),
    );
    expect(
        nan,
        1.0,
        quadrant((nan, nan), (nan, nan), (nan, nan), (nan, nan)),
    );
    expect(
        nan,
        infinity,
        quadrant(
            (nan, infinity),
            (nan, -infinity),
            (infinity, nan),
            (infinity, nan),
        ),
    );
    expect(
        nan,
        nan,
        quadrant((nan, nan), (nan, nan), (nan, nan), (nan, nan)),
    );

    // The cuts take the side of the signed zero.
    let area = AreaSine::acosh(2.0);
    let first = |index: usize, value| {
        let mut expected = [None; 8];
        if let Some(slot) = expected.get_mut(index) {
            *slot = Some(value);
        }
        expected
    };
    expect(2.0, -0.0, first(0, (FRAC_PI_2, -area)));
    expect(-2.0, 0.0, first(1, (PI, -area)));
    expect(-0.0, 2.0, first(2, (-area, FRAC_PI_2)));
    expect(-2.0, -0.0, first(3, (area, -PI)));
    expect(0.5, 0.0, first(4, (FRAC_PI_2, -AreaSine::asech(0.5))));

    // At an infinite component the values at 1/z = 0, at zero those at
    // +-inf -+ i inf, and NaN at other NaN components.
    let reciprocal = |acsc, asec, acsch, asech| {
        [
            None,
            None,
            None,
            None,
            Some(acsc),
            Some(asec),
            acsch,
            Some(asech),
        ]
    };
    expect(
        infinity,
        2.0,
        reciprocal(
            (0.0, -0.0),
            (FRAC_PI_2, 0.0),
            Some((0.0, -0.0)),
            (0.0, -FRAC_PI_2),
        ),
    );
    expect(
        -2.0,
        infinity,
        reciprocal(
            (-0.0, -0.0),
            (FRAC_PI_2, 0.0),
            Some((-0.0, -0.0)),
            (0.0, -FRAC_PI_2),
        ),
    );
    expect(
        infinity,
        nan,
        reciprocal((0.0, -0.0), (FRAC_PI_2, 0.0), None, (0.0, -FRAC_PI_2)),
    );
    expect(
        0.0,
        0.0,
        reciprocal(
            (FRAC_PI_4, -infinity),
            (FRAC_PI_4, infinity),
            Some((infinity, -FRAC_PI_4)),
            (infinity, -FRAC_PI_4),
        ),
    );
    expect(
        -0.0,
        0.0,
        reciprocal(
            (-FRAC_PI_4, -infinity),
            (three_quarters, infinity),
            Some((-infinity, -FRAC_PI_4)),
            (infinity, -three_quarters),
        ),
    );
    expect(
        nan,
        1.0,
        reciprocal((nan, nan), (nan, nan), Some((nan, nan)), (nan, nan)),
    );
    expect(
        0.0,
        nan,
        reciprocal((nan, nan), (nan, nan), Some((nan, nan)), (nan, nan)),
    );
}

#[test]
fn cold_regimes_give_their_limits() {
    let tiny = f64::from_bits(0x2000_0000_0000_0000);
    let huge = f64::from_bits(0x5000_0000_0000_0000);
    let least = f64::from_bits(1);
    let logarithm = Logarithm::ln(2.0 * huge);
    let circular = |asin, acos| [Some(asin), Some(acos), None, None, None, None, None, None];
    // |z| beyond 2^240: the angle of z and ln 2|z|.
    near(
        huge,
        0.5,
        circular((FRAC_PI_2, logarithm), (0.5 / huge, -logarithm)),
    );
    let diagonal = 0.5_f64.mul_add(LN_2, logarithm);
    near(
        huge,
        huge,
        circular((FRAC_PI_4, diagonal), (FRAC_PI_4, -diagonal)),
    );
    let [sine, ..] = all64(huge, 3.0 * huge);
    assert!(same64(sine.re, Arctangent::atan2(1.0, 3.0)), "{sine:?}");
    // Next to the real axis: the real angle and b/sqrt(1 - a^2), sqrt(b) at
    // the branch point, and acosh a beyond it.
    let quotient = tiny / 0.75_f64.sqrt();
    near(
        0.5,
        tiny,
        circular(
            (Arcsine::asin(0.5), quotient),
            (Arcsine::acos(0.5), -quotient),
        ),
    );
    near(
        1.0,
        tiny,
        circular((FRAC_PI_2, tiny.sqrt()), (tiny.sqrt(), -tiny.sqrt())),
    );
    near(
        -1.0,
        least,
        circular((-FRAC_PI_2, least.sqrt()), (PI, -least.sqrt())),
    );
    let beyond = AreaSine::acosh(2.0);
    near(
        2.0,
        tiny,
        circular((FRAC_PI_2, beyond), (tiny / 3.0_f64.sqrt(), -beyond)),
    );
    // Next to the imaginary axis: a/sqrt(1 + b^2) and asinh b.
    let inside = AreaSine::asinh(0.75);
    near(
        tiny,
        0.75,
        circular((tiny / 1.25, inside), (FRAC_PI_2, -inside)),
    );
    let half = AreaSine::asinh(0.5);
    near(least, 0.5, circular((least, half), (FRAC_PI_2, -half)));

    // The reciprocal functions.
    let large = f64::from_bits(0x47f0_0000_0000_0000);
    let small = f64::from_bits(0x3050_0000_0000_0000);
    let reciprocal = |acsc, asec| [None, None, None, None, Some(acsc), Some(asec), None, None];
    // 1/z beyond |z| = 2^120.
    let inverse = 0.5 / large;
    near(
        large,
        large,
        reciprocal((inverse, -inverse), (FRAC_PI_2, inverse)),
    );
    // The asymptotic form below 2^-180: the angle of z and ln(2/|z|).
    let small_logarithm = Logarithm::ln(2.0_f64.sqrt() / small);
    near(
        small,
        small,
        reciprocal((FRAC_PI_4, -small_logarithm), (FRAC_PI_4, small_logarithm)),
    );
    // Next to the real axis: the real functions and b/(a sqrt|1 - a^2|).
    let outside = small / 12.0_f64.sqrt();
    near(
        2.0,
        small,
        reciprocal(
            (Arcsine::acsc(2.0), -outside),
            (Arcsine::asec(2.0), outside),
        ),
    );
    let (secant, angle) = (AreaSine::asech(0.5), small / 0.1875_f64.sqrt());
    near(
        0.5,
        small,
        reciprocal((FRAC_PI_2, -secant), (angle, secant)),
    );
    // Next to the imaginary axis: a/(b sqrt(1 + b^2)) and acsch b.
    let cosecant = AreaSine::acsch(2.0);
    near(
        small,
        2.0,
        reciprocal((small / 20.0_f64.sqrt(), -cosecant), (FRAC_PI_2, cosecant)),
    );
}
