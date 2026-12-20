//! The real Hermite function $H_{\nu}(x)$.

use num_anafis::Numeric;

use super::{Bound, Function, HermiteHard, HermiteReference};

impl Function {
    pub fn hermite() -> Vec<Self> {
        vec![Self {
            name: "hermite",
            real: Some(
                real!([x, nu] => Numeric::hermite(&x, &nu), |precision| {
                    HermiteReference::real(x.to_f64(), nu.to_f64(), precision)
                })
                .bounded(Bound::half_plus(18), Bound::half_plus(7))
                .nan_on_overflow(HermiteReference::allows_overflow_nan)
                .hard(HermiteHard::hermite),
            ),
            complex: None,
        }]
    }
}
