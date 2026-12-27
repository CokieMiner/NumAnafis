//! The circular functions and their inverses.

use num_anafis::Numeric;
use rug::{Complex as Mpc, Float};

use super::{
    AlgebraicReference, Bound, CircularHard, CircularReference, Draw, ExponentialHard,
    ExponentialReference, Function, LogarithmHard, Reciprocal, Rng,
};

/// A complex circular function $f(z) = R(g(iz))$ for the hyperbolic
/// convention $g$ and the rotation $R$ of its components; the real case keeps
/// the circular bounds.
macro_rules! circular {
    ($name:ident, $mpfr:ident, $binary32:expr, $binary64:expr, $rotation:expr,
     |$z:ident, $precision:ident| $reference:expr) => {
        Function {
            name: stringify!($name),
            real: Some(
                real!([x] => Numeric::$name(&x), |precision| Float::with_val(precision, x.$mpfr()))
                    .bounded($binary32, $binary64)
                    .hard(CircularHard::near_quadrants),
            ),
            complex: Some(
                complex!([z] => Numeric::$name(&z), |precision| {
                    let rotated = Mpc::with_val(precision, (-z.imag().clone(), z.real().clone()));
                    let reference = |$z: &Mpc, $precision: u32| $reference;
                    Mpc::with_val(precision, ($rotation)(reference(&rotated, precision)))
                })
                .bounded(Bound::half_plus(19), Bound::half_plus(5))
                .subnormal(Bound::plus(0.75, 6.0))
                .hard(|rng, draw| {
                    let [re, im, ..] = ExponentialHard::extreme_hyperbolics(rng, draw);
                    [im, -re, 0.0, 0.0, 0.0, 0.0]
                }),
            ),
        }
    };
}

impl Function {
    #[expect(clippy::too_many_lines, reason = "one table lists the family")]
    pub fn circular() -> Vec<Self> {
        let extreme_circulars = |rng: &mut Rng, draw: Draw| {
            let [re, im, ..] = ExponentialHard::extreme_hyperbolics(rng, draw);
            [im, -re, 0.0, 0.0, 0.0, 0.0]
        };
        vec![
            Self {
                name: "sin",
                real: Some(
                    real!([x] => Numeric::sin(&x), |precision| Float::with_val(precision, x.sin_ref()))
                        .bounded(Bound::half_plus(21), Bound::half_plus(7))
                        .hard(CircularHard::near_quadrants),
                ),
                complex: Some(
                    complex!([z] => Numeric::sin(&z), |precision| Mpc::with_val(precision, z.sin_ref()))
                        .bounded(Bound::half_plus(20), Bound::half_plus(5))
                        .subnormal(Bound::plus(0.75, 6.0))
                        .hard(extreme_circulars),
                ),
            },
            Self {
                name: "cos",
                real: Some(
                    real!([x] => Numeric::cos(&x), |precision| Float::with_val(precision, x.cos_ref()))
                        .bounded(Bound::half_plus(21), Bound::half_plus(7))
                        .hard(CircularHard::near_quadrants),
                ),
                complex: Some(
                    complex!([z] => Numeric::cos(&z), |precision| CircularReference::cosine(z, precision))
                        .bounded(Bound::half_plus(20), Bound::half_plus(5))
                        .subnormal(Bound::plus(0.75, 6.0))
                        .hard(extreme_circulars),
                ),
            },
            Self {
                name: "sin_cos",
                real: Some(
                    real_pair!([x] => Numeric::sin_cos(&x), |precision| {
                        [
                            Float::with_val(precision, x.sin_ref()),
                            Float::with_val(precision, x.cos_ref()),
                        ]
                    })
                    .bounded(Bound::half_plus(21), Bound::half_plus(7))
                    .hard(CircularHard::near_quadrants),
                ),
                complex: Some(
                    complex_pair!([z] => Numeric::sin_cos(&z), |precision| {
                        [
                            Mpc::with_val(precision, z.sin_ref()),
                            CircularReference::cosine(z, precision),
                        ]
                    })
                    .bounded(Bound::half_plus(20), Bound::half_plus(5))
                    .subnormal(Bound::plus(0.75, 6.0))
                    .hard(extreme_circulars),
                ),
            },
            circular!(tan, tan_ref, Bound::half_plus(20), Bound::half_plus(6),
                      |w: Mpc| (w.imag().clone(), -w.real().clone()),
                      |z, precision| ExponentialReference::hyperbolic_tangent(z, precision)),
            circular!(cot, cot_ref, Bound::half_plus(20), Bound::half_plus(6),
                      |w: Mpc| (-w.imag().clone(), w.real().clone()),
                      |z, precision| ExponentialReference::hyperbolic_reciprocal(z, Reciprocal::Cotangent, precision)),
            circular!(sec, sec_ref, Bound::half_plus(21), Bound::half_plus(7),
                      |w: Mpc| (w.real().clone(), w.imag().clone()),
                      |z, precision| ExponentialReference::hyperbolic_reciprocal(z, Reciprocal::Secant, precision)),
            circular!(csc, csc_ref, Bound::half_plus(21), Bound::half_plus(7),
                      |w: Mpc| (-w.imag().clone(), w.real().clone()),
                      |z, precision| ExponentialReference::hyperbolic_reciprocal(z, Reciprocal::Cosecant, precision)),
            Self {
                name: "sin_pi",
                real: Some(
                    real!([x] => Numeric::sin_pi(&x), |precision| Float::with_val(precision, x.sin_pi_ref()))
                        .bounded(Bound::half_plus(21), Bound::half_plus(7))
                        .subnormal(Bound::plus(0.75, 52.0))
                        .hard(CircularHard::near_quadrants),
                ),
                complex: Some(
                    complex!([z] => Numeric::sin_pi(&z), |precision| CircularReference::half_turns(z, false, precision))
                        .bounded(Bound::half_plus(19), Bound::half_plus(4))
                        .subnormal(Bound::plus(0.75, 6.0))
                        .hard(CircularHard::extreme_half_turns),
                ),
            },
            Self {
                name: "cos_pi",
                real: Some(
                    real!([x] => Numeric::cos_pi(&x), |precision| Float::with_val(precision, x.cos_pi_ref()))
                        .bounded(Bound::half_plus(21), Bound::half_plus(7))
                        .subnormal(Bound::plus(0.75, 52.0))
                        .hard(CircularHard::near_quadrants),
                ),
                complex: Some(
                    complex!([z] => Numeric::cos_pi(&z), |precision| CircularReference::half_turns(z, true, precision))
                        .bounded(Bound::half_plus(19), Bound::half_plus(4))
                        .subnormal(Bound::plus(0.75, 6.0))
                        .hard(CircularHard::extreme_half_turns),
                ),
            },
            Self {
                name: "sinc",
                real: Some(
                    real!([x] => Numeric::sinc(&x), |precision| {
                        if x.is_zero() {
                            Float::with_val(precision, 1)
                        } else if x.is_infinite() {
                            Float::with_val(precision, 0)
                        } else {
                            Float::with_val(precision, x.sin_ref()) / x
                        }
                    })
                    .bounded(Bound::half_plus(21), Bound::half_plus(7))
                    .subnormal(Bound::plus(0.75, 8.0))
                    .hard(CircularHard::near_quadrants),
                ),
                complex: Some(
                    complex!([z] => Numeric::sinc(&z), |precision| CircularReference::cardinal_sine(z, precision))
                        .bounded(Bound::half_plus(21).mixed(19), Bound::half_plus(7).mixed(6))
                        .subnormal(Bound::plus(0.75, 8.0).mixed_at(0.5, 6))
                        .magnitude(CircularReference::cardinal_sine_magnitude)
                        .hard(CircularHard::complex_cardinal_sines),
                ),
            },
            Self {
                name: "asin",
                real: Some(
                    real!([x] => Numeric::asin(&x), |precision| Float::with_val(precision, x.asin_ref()))
                        .bounded(Bound::half_plus(29), Bound::half_plus(10))
                        .hard(CircularHard::arcsines),
                ),
                complex: Some(
                    complex!([z] => Numeric::asin(&z), |precision| Mpc::with_val(precision, z.asin_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|_, component| {
                            (component == 0)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(CircularHard::complex_arcsines),
                ),
            },
            Self {
                name: "acos",
                real: Some(
                    real!([x] => Numeric::acos(&x), |precision| Float::with_val(precision, x.acos_ref()))
                        .bounded(Bound::half_plus(29), Bound::half_plus(10))
                        .hard(CircularHard::arcsines),
                ),
                complex: Some(
                    complex!([z] => Numeric::acos(&z), |precision| Mpc::with_val(precision, z.acos_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|_, component| {
                            (component == 0)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(CircularHard::complex_arcsines),
                ),
            },
            reciprocal_inverse!(
                acsc,
                asin_ref,
                Bound::half_plus(29),
                Bound::half_plus(10),
                0,
                CircularHard::arcsines,
                CircularHard::complex_arcsines
            ),
            reciprocal_inverse!(
                asec,
                acos_ref,
                Bound::half_plus(29),
                Bound::half_plus(10),
                0,
                CircularHard::arcsines,
                CircularHard::complex_arcsines
            ),
            Self {
                name: "atan",
                real: Some(
                    real!([x] => Numeric::atan(&x), |precision| Float::with_val(precision, x.atan_ref()))
                        .bounded(Bound::half_plus(20), Bound::half_plus(9))
                        .hard(CircularHard::arctangents),
                ),
                complex: Some(
                    complex!([z] => Numeric::atan(&z), |precision| Mpc::with_val(precision, z.atan_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|_, component| {
                            (component == 0)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(LogarithmHard::complex_area_tangents),
                ),
            },
            reciprocal_inverse!(
                acot,
                atan_ref,
                Bound::half_plus(20),
                Bound::half_plus(9),
                0,
                CircularHard::arctangents,
                LogarithmHard::complex_area_tangents
            ),
            Self {
                name: "atan2",
                real: Some(
                    real!([y, x] => Numeric::atan2(&y, &x),
                          |precision| Float::with_val(precision, y.atan2_ref(x)))
                    .bounded(Bound::half_plus(20), Bound::half_plus(8))
                    .hard(CircularHard::arctangents),
                ),
                complex: Some(
                    complex!([y, x] => Numeric::atan2(&y, &x), |precision| CircularReference::bearing(y, x, precision))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|_, component| {
                            (component == 0)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(CircularHard::complex_bearings),
                ),
            },
        ]
    }
}
