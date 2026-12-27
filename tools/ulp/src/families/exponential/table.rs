//! The exponentials, the hyperbolic functions, and the power.

use core::f64::consts::{LN_2, LOG10_2};

use num_anafis::Numeric;
use rug::{Complex as Mpc, Float, ops::Pow};

use super::{Bound, ExponentialHard, ExponentialReference, Function, PowerBase, Reciprocal};

/// A complex hyperbolic quotient: the real case with its bounds and the
/// hyperbolic hard operands, and the complex case with the bounds of
/// `tangent.md` against the convention `$reference`.
macro_rules! tangent {
    ($name:ident, $mpfr:ident, $binary32:expr, $binary64:expr, $subnormal:expr,
     |$z:ident, $precision:ident| $reference:expr) => {
        Function {
            name: stringify!($name),
            real: Some({
                let case = real!([x] => Numeric::$name(&x), |precision| Float::with_val(precision, x.$mpfr()))
                    .bounded($binary32, $binary64)
                    .hard(ExponentialHard::hyperbolic_edges);
                match $subnormal {
                    Some(bound) => case.subnormal(bound),
                    None => case,
                }
            }),
            complex: Some(
                complex!([z] => Numeric::$name(&z), |precision| {
                    let reference = |$z: &Mpc, $precision: u32| $reference;
                    reference(z, precision)
                })
                .bounded(Bound::half_plus(19), Bound::half_plus(5))
                .subnormal(Bound::plus(0.75, 6.0))
                .hard(ExponentialHard::extreme_hyperbolics),
            ),
        }
    };
}

impl Function {
    #[expect(clippy::too_many_lines, reason = "one table lists the family")]
    pub fn exponential() -> Vec<Self> {
        vec![
            Self {
                name: "exp",
                real: Some(
                    real!([x] => Numeric::exp(&x), |precision| Float::with_val(precision, x.exp_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(6))
                        .subnormal(Bound::plus(0.75, 7.0))
                        .hard(|rng, _| ExponentialHard::exponential_limits(rng, LN_2)),
                ),
                complex: Some(
                    complex!([z] => Numeric::exp(&z), |precision| ExponentialReference::exponential(z, precision))
                        .bounded(Bound::half_plus(17), Bound::half_plus(5))
                        .subnormal(Bound::plus(0.75, 6.0))
                        .hard(ExponentialHard::extreme_exponentials),
                ),
            },
            Self {
                name: "exp2",
                real: Some(
                    real!([x] => Numeric::exp2(&x), |precision| Float::with_val(precision, x.exp2_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(6))
                        .subnormal(Bound::plus(0.75, 7.0))
                        .hard(|rng, _| ExponentialHard::exponential_limits(rng, 1.0)),
                ),
                complex: Some(
                    complex!([z] => Numeric::exp2(&z), |precision| {
                        let logarithm = Float::with_val(2300, Float::ln_u(2));
                        ExponentialReference::exponential(&(Mpc::with_val(2300, z) * logarithm), precision)
                    })
                    .bounded(Bound::half_plus(17), Bound::half_plus(5))
                    .subnormal(Bound::plus(0.75, 6.0))
                    .hard(|rng, draw| ExponentialHard::extreme_powers(rng, draw, &PowerBase::BINARY)),
                ),
            },
            Self {
                name: "exp10",
                real: Some(
                    real!([x] => Numeric::exp10(&x), |precision| Float::with_val(precision, x.exp10_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(6))
                        .subnormal(Bound::plus(0.75, 7.0))
                        .hard(|rng, _| ExponentialHard::exponential_limits(rng, LOG10_2)),
                ),
                complex: Some(
                    complex!([z] => Numeric::exp10(&z), |precision| {
                        let logarithm = Float::with_val(2300, Float::with_val(2300, 10).ln_ref());
                        ExponentialReference::exponential(&(Mpc::with_val(2300, z) * logarithm), precision)
                    })
                    .bounded(Bound::half_plus(17), Bound::half_plus(4))
                    .subnormal(Bound::plus(0.75, 5.0))
                    .hard(|rng, draw| ExponentialHard::extreme_powers(rng, draw, &PowerBase::DECIMAL)),
                ),
            },
            Self {
                name: "exp_m1",
                real: Some(
                    real!([x] => Numeric::exp_m1(&x), |precision| Float::with_val(precision, x.exp_m1_ref()))
                        .bounded(Bound::half_plus(20), Bound::half_plus(6))
                        .hard(|rng, _| ExponentialHard::exponential_limits(rng, LN_2)),
                ),
                complex: Some(
                    complex!([z] => Numeric::exp_m1(&z), |precision| {
                        ExponentialReference::exponential_minus_one(z, precision)
                    })
                    .bounded(Bound::half_plus(20).mixed(19), Bound::half_plus(5).mixed(4))
                    .subnormal(Bound::plus(0.75, 6.0).mixed_at(0.5, 4))
                    .magnitude(ExponentialReference::exponential_minus_one_magnitude)
                    .hard(ExponentialHard::exponentials_minus_one),
                ),
            },
            Self {
                name: "sinh",
                real: Some(
                    real!([x] => Numeric::sinh(&x), |precision| Float::with_val(precision, x.sinh_ref()))
                        .bounded(Bound::half_plus(21), Bound::half_plus(12))
                        .hard(ExponentialHard::hyperbolic_edges),
                ),
                complex: Some(
                    complex!([z] => Numeric::sinh(&z), |precision| Mpc::with_val(precision, z.sinh_ref()))
                        .bounded(Bound::half_plus(20), Bound::half_plus(5))
                        .subnormal(Bound::plus(0.75, 6.0))
                        .hard(ExponentialHard::extreme_hyperbolics),
                ),
            },
            Self {
                name: "cosh",
                real: Some(
                    real!([x] => Numeric::cosh(&x), |precision| Float::with_val(precision, x.cosh_ref()))
                        .bounded(Bound::half_plus(21), Bound::half_plus(14))
                        .hard(ExponentialHard::hyperbolic_edges),
                ),
                complex: Some(
                    complex!([z] => Numeric::cosh(&z), |precision| {
                        ExponentialReference::hyperbolic_cosine(z, precision)
                    })
                    .bounded(Bound::half_plus(20), Bound::half_plus(5))
                    .subnormal(Bound::plus(0.75, 6.0))
                    .hard(ExponentialHard::extreme_hyperbolics),
                ),
            },
            Self {
                name: "sinh_cosh",
                real: Some(
                    real_pair!([x] => Numeric::sinh_cosh(&x), |precision| {
                        [
                            Float::with_val(precision, x.sinh_ref()),
                            Float::with_val(precision, x.cosh_ref()),
                        ]
                    })
                    .bounded(Bound::half_plus(21), Bound::half_plus(12))
                    .regional(|_, c| {
                        (c == 1).then_some([Bound::half_plus(21), Bound::half_plus(14)])
                    })
                    .hard(ExponentialHard::hyperbolic_edges),
                ),
                complex: Some(
                    complex_pair!([z] => Numeric::sinh_cosh(&z), |precision| {
                        [
                            Mpc::with_val(precision, z.sinh_ref()),
                            ExponentialReference::hyperbolic_cosine(z, precision),
                        ]
                    })
                    .bounded(Bound::half_plus(20), Bound::half_plus(5))
                    .subnormal(Bound::plus(0.75, 6.0))
                    .hard(ExponentialHard::extreme_hyperbolics),
                ),
            },
            tangent!(tanh, tanh_ref, Bound::half_plus(20), Bound::half_plus(12), None,
                     |z, precision| ExponentialReference::hyperbolic_tangent(z, precision)),
            tangent!(coth, coth_ref, Bound::half_plus(20), Bound::half_plus(11), None,
                     |z, precision| ExponentialReference::hyperbolic_reciprocal(z, Reciprocal::Cotangent, precision)),
            tangent!(sech, sech_ref, Bound::half_plus(21), Bound::half_plus(14), Some(Bound::plus(0.75, 15.0)),
                     |z, precision| ExponentialReference::hyperbolic_reciprocal(z, Reciprocal::Secant, precision)),
            tangent!(csch, csch_ref, Bound::half_plus(21), Bound::half_plus(12), Some(Bound::plus(0.75, 13.0)),
                     |z, precision| ExponentialReference::hyperbolic_reciprocal(z, Reciprocal::Cosecant, precision)),
            Self {
                name: "pow",
                real: Some(
                    real!([x, y] => Numeric::pow(&x, &y), |precision| Float::with_val(precision, x.pow(y)))
                        .bounded(Bound::half_plus(17), Bound::half_plus(5))
                        .subnormal(Bound::plus(0.75, 6.0))
                        .hard(ExponentialHard::powers),
                ),
                complex: Some(
                    complex!([z, w] => Numeric::pow(&z, &w), |precision| ExponentialReference::power(z, w, precision))
                        .bounded(Bound::half_plus(28).mixed(16), Bound::half_plus(4).mixed(4))
                        .subnormal(Bound::plus(0.75, 5.0).mixed(4))
                        .magnitude(ExponentialReference::power_magnitude)
                        .hard(ExponentialHard::complex_powers),
                ),
            },
        ]
    }
}
