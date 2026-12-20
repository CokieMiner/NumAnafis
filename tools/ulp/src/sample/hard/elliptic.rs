//! Hard operands of the complete elliptic integrals $K(m)$ and $E(m)$.

use super::{Draw, Operands, Rng};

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

/// Hard operand generators of the elliptic family.
#[derive(Clone, Copy, Debug)]
pub struct EllipticHard;

impl EllipticHard {
    /// Hard operands of real $K(m)$ and $E(m)$: near $m = 1$, near every
    /// region edge, across the negative reciprocal-modulus and huge-negative
    /// domains, and near $m = 0$.
    pub fn elliptic(rng: &mut Rng, draw: Draw) -> Operands<f64> {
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
}
