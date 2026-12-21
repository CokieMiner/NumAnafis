//! The Riemann zeta function and its derivatives.

use num_anafis::Numeric;

use super::{Bound, Function, ZetaHard, ZetaReference};

impl Function {
    pub fn zeta() -> Vec<Self> {
        vec![
            Self {
                name: "zeta",
                real: Some(
                    real!([x] => Numeric::zeta(&x), |precision| ZetaReference::real(x.to_f64(), precision))
                        .bounded(Bound::half_plus(10), Bound::plus(0.5, 3.19))
                        .hard(ZetaHard::zeta),
                ),
                complex: Some(
                    complex!([z] => Numeric::zeta(&z), |precision| ZetaReference::complex(z, precision))
                        .bounded(Bound::half_plus(9).mixed(9), Bound::half_plus(3).mixed(3))
                        .regional(|&[_, y, ..], _| {
                            (y == 0.0).then_some([Bound::half_plus(10), Bound::plus(0.5, 3.19)])
                        })
                        .magnitude(ZetaReference::magnitude)
                        .hard(ZetaHard::complex_zeta),
                ),
            },
            Self {
                name: "zeta_deriv",
                real: Some(
                    real!([x, order] => Numeric::zeta_deriv(&x, &order), |precision| {
                        ZetaReference::real_deriv(x.to_f64(), order.to_f64(), precision)
                    })
                    .bounded(Bound::half_plus(9), Bound::half_plus(3))
                    .nan_on_gate(ZetaReference::real_deriv_allows_nan)
                    .hard(ZetaHard::zeta_deriv),
                ),
                complex: Some(
                    complex!([z, order] => Numeric::zeta_deriv(&z, &order), |precision| {
                        ZetaReference::complex_deriv(z, order, precision)
                    })
                    .bounded(
                        Bound::half_plus(6).mixed_plus(6),
                        Bound::half_plus(2).mixed_plus(3),
                    )
                    .regional(|&[_, y, ..], _| {
                        (y == 0.0).then_some([Bound::half_plus(9), Bound::half_plus(3)])
                    })
                    .magnitude(ZetaReference::deriv_magnitude)
                    .nan_on_gate(ZetaReference::complex_deriv_allows_nan)
                    .hard(ZetaHard::complex_zeta_deriv),
                ),
            },
        ]
    }
}
