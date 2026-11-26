//! The logarithms and the inverse hyperbolic functions.

use num_anafis::Numeric;
use rug::{Complex as Mpc, Float};

use super::{AlgebraicReference, Bound, CircularHard, Function, LogarithmHard, LogarithmReference};

impl Function {
    #[expect(clippy::too_many_lines, reason = "one table lists the family")]
    pub fn logarithm() -> Vec<Self> {
        vec![
            Self {
                name: "ln",
                real: Some(
                    real!([x] => Numeric::ln(&x), |precision| Float::with_val(precision, x.ln_ref()))
                        .bounded(Bound::half_plus(19), Bound::half_plus(7))
                        .hard(LogarithmHard::logarithms),
                ),
                complex: Some(
                    complex!([z] => Numeric::ln(&z), |precision| Mpc::with_val(precision, z.ln_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|_, component| {
                            (component == 1)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(LogarithmHard::complex_logarithms),
                ),
            },
            Self {
                name: "log2",
                real: Some(
                    real!([x] => Numeric::log2(&x), |precision| Float::with_val(precision, x.log2_ref()))
                        .bounded(Bound::half_plus(19), Bound::half_plus(6))
                        .hard(LogarithmHard::logarithms),
                ),
                complex: Some(
                    complex!([z] => Numeric::log2(&z), |precision| {
                        Mpc::with_val(precision, z.ln_ref()) / Float::with_val(precision, 2).ln()
                    })
                    .bounded(Bound::half_plus(18), Bound::half_plus(6))
                    .regional(|_, component| {
                        (component == 1).then_some([Bound::half_plus(20), Bound::half_plus(8)])
                    })
                    .hard(LogarithmHard::complex_logarithms),
                ),
            },
            Self {
                name: "log10",
                real: Some(
                    real!([x] => Numeric::log10(&x), |precision| Float::with_val(precision, x.log10_ref()))
                        .bounded(Bound::half_plus(19), Bound::half_plus(6))
                        .hard(LogarithmHard::logarithms),
                ),
                complex: Some(
                    complex!([z] => Numeric::log10(&z), |precision| Mpc::with_val(precision, z.log10_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(6))
                        .regional(|_, component| {
                            (component == 1)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(LogarithmHard::complex_logarithms),
                ),
            },
            Self {
                name: "ln_1p",
                real: Some(
                    real!([x] => Numeric::ln_1p(&x), |precision| Float::with_val(precision, x.ln_1p_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .hard(LogarithmHard::logarithms),
                ),
                complex: Some(
                    complex!([z] => Numeric::ln_1p(&z), |precision| LogarithmReference::ln_1p(z, precision))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|_, component| {
                            (component == 1)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(LogarithmHard::complex_shifted_logarithms),
                ),
            },
            Self {
                name: "log",
                real: Some(
                    real!([x, b] => Numeric::log(&x, &b), |precision| {
                        Float::with_val(precision, x.ln_ref()) / Float::with_val(precision, b.ln_ref())
                    })
                    .bounded(Bound::half_plus(18), Bound::half_plus(6))
                    .hard(LogarithmHard::logarithms),
                ),
                complex: Some(
                    complex!([z, b] => Numeric::log(&z, &b), |precision| {
                        LogarithmReference::base_logarithm(z, b, precision)
                    })
                    .bounded(Bound::half_plus(16).mixed(15), Bound::half_plus(5).mixed(4))
                    .magnitude(LogarithmReference::base_logarithm_magnitude)
                    .regional(|&[zr, zi, br, bi, ..], _| {
                        const ONE: u64 = 1.0_f64.to_bits();
                        let finite_nonzero = |r: f64, i: f64| {
                            r.is_finite() && i.is_finite() && (r != 0.0 || i != 0.0)
                        };
                        let zero_log_part = |r: f64, i: f64| {
                            ((r > 0.0 || r.abs().to_bits() == ONE) && i == 0.0)
                                || (r == 0.0 && i.abs().to_bits() == ONE)
                        };
                        (finite_nonzero(zr, zi)
                            && finite_nonzero(br, bi)
                            && !(br.to_bits() == ONE && bi == 0.0)
                            && (zero_log_part(zr, zi) || zero_log_part(br, bi)))
                        .then_some([Bound::half_plus(16), Bound::half_plus(5)])
                    })
                    .hard(LogarithmHard::complex_base_logarithms),
                ),
            },
            Self {
                name: "asinh",
                real: Some(
                    real!([x] => Numeric::asinh(&x), |precision| Float::with_val(precision, x.asinh_ref()))
                        .bounded(Bound::half_plus(19), Bound::half_plus(8))
                        .hard(LogarithmHard::area_sines),
                ),
                complex: Some(
                    complex!([z] => Numeric::asinh(&z), |precision| Mpc::with_val(precision, z.asinh_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|_, component| {
                            (component == 1)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(CircularHard::complex_arcsines),
                ),
            },
            Self {
                name: "acosh",
                real: Some(
                    real!([x] => Numeric::acosh(&x), |precision| Float::with_val(precision, x.acosh_ref()))
                        .bounded(Bound::half_plus(17), Bound::half_plus(8))
                        .hard(LogarithmHard::area_sines),
                ),
                complex: Some(
                    complex!([z] => Numeric::acosh(&z), |precision| Mpc::with_val(precision, z.acosh_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|_, component| {
                            (component == 1)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(CircularHard::complex_arcsines),
                ),
            },
            reciprocal_inverse!(
                acsch,
                asinh_ref,
                Bound::half_plus(19),
                Bound::half_plus(8),
                1,
                LogarithmHard::area_sines,
                CircularHard::complex_arcsines
            ),
            reciprocal_inverse!(
                asech,
                acosh_ref,
                Bound::half_plus(16),
                Bound::half_plus(8),
                1,
                LogarithmHard::area_sines,
                CircularHard::complex_arcsines
            ),
            Self {
                name: "atanh",
                real: Some(
                    real!([x] => Numeric::atanh(&x), |precision| Float::with_val(precision, x.atanh_ref()))
                        .bounded(Bound::half_plus(29), Bound::half_plus(8))
                        .hard(CircularHard::arcsines),
                ),
                complex: Some(
                    complex!([z] => Numeric::atanh(&z), |precision| Mpc::with_val(precision, z.atanh_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|_, component| {
                            (component == 1)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(LogarithmHard::complex_area_tangents),
                ),
            },
            reciprocal_inverse!(
                acoth,
                atanh_ref,
                Bound::half_plus(29),
                Bound::half_plus(8),
                1,
                CircularHard::arcsines,
                LogarithmHard::complex_area_tangents
            ),
        ]
    }
}
