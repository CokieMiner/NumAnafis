//! The gamma function, the logarithm of its magnitude, the polygamma
//! functions, and the beta function.

use num_anafis::Numeric;
use rug::{Complex as Mpc, Float};

use super::{Bound, Case, ComplexEulerian, EulerianHard, Function, RealEulerian};

/// First unsupported rounded order, $2^{63}$.
const ORDER_LIMIT: f64 = f64::from_bits(0x43e0_0000_0000_0000);

impl Function {
    #[expect(clippy::too_many_lines, reason = "one table lists the family")]
    pub fn eulerian() -> Vec<Self> {
        vec![
            Self {
                name: "gamma",
                real: Some(
                    real!([x] => Numeric::gamma(&x), |precision| Float::with_val(precision, x.gamma_ref()))
                        .bounded(Bound::half_plus(15), Bound::plus(0.5, 4.5))
                        .subnormal(Bound::plus(0.75, 5.0))
                        .hard(EulerianHard::eulerian),
                ),
                complex: Some(
                    eulerian_complex(
                        complex!([z] => Numeric::gamma(&z), |precision| ComplexEulerian::Gamma.reference(z, precision)),
                        Bound::half_plus(8).mixed(8),
                        Bound::half_plus(3).mixed(3),
                        |operands, precision| ComplexEulerian::Gamma.magnitude(operands, precision),
                    )
                    .subnormal(Bound::plus(0.75, 4.0).mixed(4))
                    .regional(|&[x, y, ..], c| {
                        (y == 0.0 && c == 0 && x > -171.0)
                            .then_some([Bound::half_plus(15), Bound::plus(0.5, 4.5)])
                    }),
                ),
            },
            Self {
                name: "lgamma",
                real: Some(
                    real!([x] => Numeric::lgamma(&x), |precision| {
                        let mut value = Float::with_val(precision, x);
                        let _sign = value.ln_abs_gamma_mut();
                        value
                    })
                    .bounded(Bound::half_plus(13), Bound::half_plus(7))
                    .hard(EulerianHard::eulerian),
                ),
                complex: Some(
                    eulerian_complex(
                        complex!([z] => Numeric::lgamma(&z), |precision| ComplexEulerian::LogGamma.reference(z, precision)),
                        Bound::half_plus(9).mixed(9),
                        Bound::half_plus(4).mixed(4),
                        |operands, precision| ComplexEulerian::LogGamma.magnitude(operands, precision),
                    )
                    .regional(|&[_, y, ..], c| {
                        (y == 0.0 && c == 0)
                            .then_some([Bound::half_plus(13), Bound::half_plus(7)])
                    }),
                ),
            },
            Self {
                name: "digamma",
                real: Some(
                    real!([x] => Numeric::digamma(&x), |precision| Float::with_val(precision, x.digamma_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|&[x, ..], _| {
                            (x.is_finite() && x < -0.25)
                                .then_some([Bound::half_plus(17), Bound::half_plus(3)])
                        })
                        .hard(EulerianHard::polygamma),
                ),
                complex: Some(eulerian_complex(
                    complex!([z] => Numeric::digamma(&z), |precision| ComplexEulerian::Digamma.reference(z, precision)),
                    Bound::half_plus(16).mixed(16),
                    Bound::half_plus(6).mixed(6),
                    |operands, precision| ComplexEulerian::Digamma.magnitude(operands, precision),
                ).regional(|operands, component| complex_polygamma_bound(operands, component, 0.0))),
            },
            Self {
                name: "trigamma",
                real: Some(
                    real!([x] => Numeric::trigamma(&x), |precision| RealEulerian::Trigamma.reference(x.to_f64(), precision))
                        .bounded(Bound::half_plus(19), Bound::plus(0.5, 5.5))
                        .hard(EulerianHard::polygamma),
                ),
                complex: Some(eulerian_complex(
                    complex!([z] => Numeric::trigamma(&z), |precision| ComplexEulerian::Trigamma.reference(z, precision)),
                    Bound::half_plus(16).mixed(16),
                    Bound::half_plus(4).mixed(4),
                    |operands, precision| ComplexEulerian::Trigamma.magnitude(operands, precision),
                ).regional(|operands, component| complex_polygamma_bound(operands, component, 1.0))),
            },
            Self {
                name: "tetragamma",
                real: Some(
                    real!([x] => Numeric::tetragamma(&x), |precision| RealEulerian::Tetragamma.reference(x.to_f64(), precision))
                        .bounded(Bound::half_plus(16), Bound::half_plus(4))
                        .regional(|&[x, ..], _| {
                            (x.is_finite() && x < -0.25)
                                .then_some([Bound::half_plus(14), Bound::half_plus(2)])
                        })
                        .hard(EulerianHard::polygamma),
                ),
                complex: Some(eulerian_complex(
                    complex!([z] => Numeric::tetragamma(&z), |precision| ComplexEulerian::Tetragamma.reference(z, precision)),
                    Bound::half_plus(14).mixed(14),
                    Bound::half_plus(3).mixed(3),
                    |operands, precision| ComplexEulerian::Tetragamma.magnitude(operands, precision),
                ).regional(|operands, component| complex_polygamma_bound(operands, component, 2.0))),
            },
            Self {
                name: "polygamma",
                real: Some(
                    real!([x, order] => Numeric::polygamma(&x, &order), |precision| {
                        RealEulerian::polygamma(x.to_f64(), order.to_f64(), precision)
                    })
                    .bounded(Bound::half_plus(13), Bound::half_plus(5))
                    .subnormal(Bound::half_plus(5))
                    .regional(|&[x, order, ..], _| real_polygamma_bound(x, order.round()))
                    .hard(EulerianHard::higher_polygamma),
                ),
                complex: Some(
                    complex!([z, order] => Numeric::polygamma(&z, &order), |precision| {
                        ComplexEulerian::polygamma(z, order, precision)
                    })
                    .bounded(Bound::half_plus(6).mixed(6), Bound::half_plus(3).mixed(3))
                    .subnormal(Bound::plus(0.75, 4.0).mixed(4))
                    .magnitude(ComplexEulerian::polygamma_magnitude)
                    .nan_on_overflow(ComplexEulerian::polygamma_nan_on_overflow)
                    .regional(|operands, component| complex_polygamma_bound(operands, component, operands[2].round()))
                    .hard(EulerianHard::complex_higher_polygamma),
                ),
            },
            Self {
                name: "beta",
                real: Some(
                    real!([x, y] => Numeric::beta(&x, &y), |precision| {
                        RealEulerian::beta(x.to_f64(), y.to_f64(), precision)
                    })
                    .bounded(Bound::half_plus(11), Bound::half_plus(3))
                    .subnormal(Bound::plus(0.75, 4.0))
                    .hard(|rng, draw| {
                        let [a, ..] = EulerianHard::eulerian(rng, draw);
                        let [b, ..] = EulerianHard::eulerian(rng, draw);
                        [a, b, 0.0, 0.0, 0.0, 0.0]
                    }),
                ),
                complex: Some(
                    complex!([z, w] => Numeric::beta(&z, &w), |precision| {
                        ComplexEulerian::beta(z, w, precision)
                    })
                    .bounded(Bound::half_plus(7).mixed(7), Bound::half_plus(3).mixed(2))
                    .subnormal(Bound::plus(0.75, 4.0).mixed(2))
                    .magnitude(ComplexEulerian::beta_magnitude)
                    .hard(|rng, draw| {
                        let [a, b, ..] = EulerianHard::complex_eulerian(rng, draw);
                        let [c, d, ..] = EulerianHard::complex_eulerian(rng, draw);
                        [a, b, c, d, 0.0, 0.0]
                    }),
                ),
            },
        ]
    }
}

/// Final-result bounds on the real axis across all supported orders.
fn real_polygamma_bound(x: f64, order: f64) -> Option<[Bound; 2]> {
    if !(0.0..ORDER_LIMIT).contains(&order) || !x.is_finite() {
        return None;
    }
    if order < 3.0 {
        return match order.to_bits() {
            _ if order == 0.0 => Some(if x >= -0.25 {
                [Bound::half_plus(18), Bound::half_plus(7)]
            } else {
                [Bound::half_plus(17), Bound::half_plus(3)]
            }),
            0x3ff0_0000_0000_0000 => Some([Bound::half_plus(19), Bound::plus(0.5, 5.5)]),
            0x4000_0000_0000_0000 => Some(if x >= -0.25 {
                [Bound::half_plus(16), Bound::half_plus(4)]
            } else {
                [Bound::half_plus(14), Bound::half_plus(2)]
            }),
            _ => None,
        };
    }
    let g = x - x.round();
    let odd = order % 2.0 != 0.0;
    if x >= -0.25 || odd || (order <= 34.0 && g >= 0.0) || g.abs().to_bits() == 0.5_f64.to_bits() {
        Some([Bound::half_plus(13), Bound::half_plus(5)])
    } else if order >= 36.0 {
        Some([Bound::half_plus(13), Bound::half_plus(8)])
    } else {
        Some([Bound::half_plus(10), Bound::half_plus(4)])
    }
}

/// Select final-result bounds on the real axis, near it, or on the half-line.
fn complex_polygamma_bound(
    operands: &[f64; 6],
    component: usize,
    order: f64,
) -> Option<[Bound; 2]> {
    let [x, y, ..] = *operands;
    if y == 0.0 {
        return if component == 0 {
            real_polygamma_bound(x, order)
        } else {
            None
        };
    }
    if (321.0..ORDER_LIMIT).contains(&order) && x.is_finite() {
        let fraction = (x - x.round()).abs();
        let axis_scale = if x >= 0.5 {
            x
        } else if fraction == 0.0 || fraction.to_bits() == 0.5_f64.to_bits() {
            0.5
        } else {
            0.0
        };
        if y.abs() <= (axis_scale / (order + 1.0)) * f64::from_bits(0x3c40_0000_0000_0000) {
            return Some([Bound::half_plus(28), Bound::half_plus(3)]);
        }
    }
    if x.to_bits() != 0.5_f64.to_bits()
        || !y.is_finite()
        || !(1.0..ORDER_LIMIT).contains(&order)
        || (component == 0) != ((order % 2.0).to_bits() == 1.0_f64.to_bits())
    {
        return None;
    }
    let wide = if order <= 2.0 {
        Bound::half_plus(4)
    } else if y.abs() >= 0.125_f64.mul_add(order, 9.0) {
        Bound::half_plus(5)
    } else {
        return None;
    };
    Some([Bound::half_plus(28), wide])
}

/// A complex entry of the gamma / polygamma family with its mixed bounds and
/// hard operands.
const fn eulerian_complex(
    case: Case,
    narrow: Bound,
    wide: Bound,
    magnitude: fn(&[Mpc; 3], u32) -> [Option<Float>; 2],
) -> Case {
    case.bounded(narrow, wide)
        .magnitude(magnitude)
        .hard(EulerianHard::complex_eulerian)
}
