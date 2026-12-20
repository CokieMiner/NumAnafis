//! Arb reference for the real Lambert $W$ function (`lambert.md`).

use rug::{Float, float::Special};

use super::Ball;

/// $-\operatorname{RN_{64}}(1/e)$: strictly below $-1/e$, so out of domain.
const MIN_BELOW: f64 = f64::from_bits(0xbfd7_8b56_362c_ef38);

/// Reference values for real $W_{0}$ and $W_{-1}$.
#[derive(Clone, Copy, Debug)]
pub struct LambertReference;

impl LambertReference {
    /// Real $W_{k}(x)$ via Arb (`arb_lambertw`), with $k = \operatorname{round}(b)$,
    /// ties away from zero.
    pub fn real(x: f64, branch: f64, precision: u32) -> Float {
        let flags = if branch > -0.5 && branch < 0.5 {
            0
        } else if branch > -1.5 && branch <= -0.5 {
            1
        } else {
            return Float::with_val(precision, Special::Nan);
        };
        if x <= MIN_BELOW || x.is_nan() {
            return Float::with_val(precision, Special::Nan);
        }
        if flags == 0 {
            if x.is_infinite() {
                return Float::with_val(precision, Special::Infinity);
            }
            if x == 0.0 {
                return Float::with_val(precision, x);
            }
        } else {
            if x > 0.0 {
                return Float::with_val(precision, Special::Nan);
            }
            if x == 0.0 {
                return Float::with_val(precision, Special::NegInfinity);
            }
        }
        Ball::converge(precision, precision, |working| {
            Ball::of(x).lambertw(flags, working)
        })
    }
}
