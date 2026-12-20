//! Arb references for the complete elliptic integrals $K(m)$ and $E(m)$
//! (`elliptic.md`).

use rug::{Float, float::Special};

use super::{Ball, Disc};

/// Reference values for real complete elliptic integrals.
#[derive(Clone, Copy, Debug)]
pub struct EllipticReference;

impl EllipticReference {
    /// Real $K(m)$ via Arb (`acb_elliptic_k`).
    pub fn real_k(m: f64, precision: u32) -> Float {
        if m.is_nan() || m > 1.0 {
            return Float::with_val(precision, Special::Nan);
        }
        if m.to_bits() == 1.0_f64.to_bits() {
            return Float::with_val(precision, Special::Infinity);
        }
        if m == f64::NEG_INFINITY {
            return Float::with_val(precision, 0.0);
        }
        Ball::converge(precision, precision, |working| {
            Disc::of(m, 0.0).elliptic_k(working).real()
        })
    }

    /// Real $E(m)$ via Arb (`acb_elliptic_e`).
    pub fn real_e(m: f64, precision: u32) -> Float {
        if m.is_nan() || m > 1.0 {
            return Float::with_val(precision, Special::Nan);
        }
        if m.to_bits() == 1.0_f64.to_bits() {
            return Float::with_val(precision, 1.0);
        }
        if m == f64::NEG_INFINITY {
            return Float::with_val(precision, Special::Infinity);
        }
        Ball::converge(precision, precision, |working| {
            Disc::of(m, 0.0).elliptic_e(working).real()
        })
    }
}
