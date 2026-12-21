//! Complete elliptic integrals $K(m)$ and $E(m)$: table entries, Arb
//! references (`elliptic.md`), and hard operands.

use num_anafis::Numeric;
use rug::{Float, float::Special};

use super::{Ball, Bound, Disc, Draw, Function, Operands, Rng};

/// Regime boundaries of `elliptic.rs`.
const EDGES: [f64; 9] = [
    f64::from_bits(0xc450_0000_0000_0000), // -2^70
    -16.0,
    -1.0,
    -0.5,
    0.0,
    0.5,
    0.75,
    0.9375,
    1.0,
];

impl Function {
    /// Complete elliptic integrals $K(m)$ and $E(m)$.
    pub fn elliptic() -> Vec<Self> {
        vec![
            Self {
                name: "elliptic_k",
                real: Some(
                    real!([m] => Numeric::elliptic_k(&m), |precision| real_k(m.to_f64(), precision))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .hard(hard_elliptic),
                ),
                complex: None,
            },
            Self {
                name: "elliptic_e",
                real: Some(
                    real!([m] => Numeric::elliptic_e(&m), |precision| real_e(m.to_f64(), precision))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .hard(hard_elliptic),
                ),
                complex: None,
            },
        ]
    }
}

/// Real $K(m)$ via Arb (`acb_elliptic_k`).
fn real_k(m: f64, precision: u32) -> Float {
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
fn real_e(m: f64, precision: u32) -> Float {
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

/// Hard operands of real $K(m)$ and $E(m)$: near $m = 1$, near every region
/// edge, across the negative reciprocal-modulus and huge-negative domains, and
/// near $m = 0$.
fn hard_elliptic(rng: &mut Rng, draw: Draw) -> Operands<f64> {
    let reach: i64 = if rng.next() & 1 == 0 { 8 } else { 8 << 29 };
    let value = match rng.next() % 8 {
        0 => rng.neighbour(1.0, reach).min(1.0),
        1 => {
            let edge = rng.pick(&EDGES);
            rng.neighbour(edge, reach)
        }
        2 => 1.0 - rng.power_in(-53, -4).abs(),
        3 => 1.5_f64.mul_add(rng.unit(), -0.5),
        4 => (-15.5_f64).mul_add(rng.unit(), -0.5),
        5 => -rng.power_in(4, 70).abs(),
        6 => -rng.power_in(70, 1023).abs(),
        _ => draw(rng),
    };
    [value, 0.0, 0.0, 0.0, 0.0, 0.0]
}
