//! Complete elliptic integrals $K(m)$ and $E(m)$.

use num_anafis::Numeric;

use super::{Bound, EllipticHard, EllipticReference, Function};

impl Function {
    pub fn elliptic() -> Vec<Self> {
        vec![
            Self {
                name: "elliptic_k",
                real: Some(
                    real!([m] => Numeric::elliptic_k(&m), |precision| {
                        EllipticReference::real_k(m.to_f64(), precision)
                    })
                    .bounded(Bound::half_plus(18), Bound::half_plus(7))
                    .hard(EllipticHard::elliptic),
                ),
                complex: None,
            },
            Self {
                name: "elliptic_e",
                real: Some(
                    real!([m] => Numeric::elliptic_e(&m), |precision| {
                        EllipticReference::real_e(m.to_f64(), precision)
                    })
                    .bounded(Bound::half_plus(18), Bound::half_plus(7))
                    .hard(EllipticHard::elliptic),
                ),
                complex: None,
            },
        ]
    }
}
