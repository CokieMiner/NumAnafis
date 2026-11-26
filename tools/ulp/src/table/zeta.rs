//! The Riemann zeta function and its derivatives.

use num_anafis::Numeric;

use super::{Bound, Function, ZetaHard, ZetaReference};

impl Function {
    pub fn zeta() -> Vec<Self> {
        vec![Self {
            name: "zeta",
            real: Some(
                real!([x] => Numeric::zeta(&x), |precision| ZetaReference::real(x.to_f64(), precision))
                    .bounded(Bound::half_plus(10), Bound::half_plus(3))
                    .hard(ZetaHard::zeta),
            ),
            complex: Some(
                complex!([z] => Numeric::zeta(&z), |precision| ZetaReference::complex(z, precision))
                    .bounded(Bound::half_plus(9).mixed(9), Bound::half_plus(3).mixed(3))
                    .regional(|&[_, y, ..], _| {
                        (y == 0.0).then_some([Bound::half_plus(10), Bound::half_plus(3)])
                    })
                    .magnitude(ZetaReference::magnitude)
                    .hard(ZetaHard::complex_zeta),
            ),
        }]
    }
}
