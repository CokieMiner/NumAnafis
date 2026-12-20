//! The real Lambert $W$ function ($W_{0}$ and $W_{-1}$).

use num_anafis::Numeric;

use super::{Bound, Function, LambertHard, LambertReference};

impl Function {
    pub fn lambert() -> Vec<Self> {
        vec![Self {
            name: "lambert_w",
            real: Some(
                real!([x, branch] => Numeric::lambert_w(&x, &branch), |precision| {
                    LambertReference::real(x.to_f64(), branch.to_f64(), precision)
                })
                .bounded(Bound::half_plus(18), Bound::half_plus(7))
                .hard(LambertHard::lambert),
            ),
            complex: None,
        }]
    }
}
