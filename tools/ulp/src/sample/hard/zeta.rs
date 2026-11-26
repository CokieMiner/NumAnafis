//! Hard operands of the Riemann zeta function and its derivatives.

use super::{Draw, Operands, Rng};

/// Thresholds and regime edges of `zeta.rs`.
const ZETA_EDGES: [f64; 18] = [
    -270.0, -268.0, -266.0, -70.0, -68.0, -64.0, -14.7, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 4.0, 24.0,
    25.0, 53.0, 54.0,
];

/// First five nontrivial Riemann zero ordinates $\gamma_{1}, \dots, \gamma_{5}$.
const RIEMANN_ZEROS: [f64; 5] = [
    14.134_725_141_734_695,
    21.022_039_638_771_556,
    25.010_857_580_145_69,
    30.424_876_125_859_512,
    32.935_061_587_739_19,
];

/// Hard operand generators of the zeta family.
#[derive(Clone, Copy, Debug)]
pub struct ZetaHard;

impl ZetaHard {
    /// Hard operands of real $\zeta(x)$.
    pub fn zeta(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let reach: i64 = if rng.next() & 1 == 0 { 8 } else { 8 << 29 };
        let value = match rng.next() % 8 {
            0 => rng.neighbour(1.0, reach),
            1 => {
                let even = -2.0 * f64::from(rng.between(1, 145));
                rng.neighbour(even, reach)
            }
            2 => {
                let edge = rng.pick(&ZETA_EDGES);
                rng.neighbour(edge, reach)
            }
            3 => 3.0_f64.mul_add(rng.unit(), -1.0),
            4 => 53.0_f64.mul_add(rng.unit(), 2.0),
            5 => (-64.0_f64).mul_add(rng.unit(), -1.0),
            6 => 215.0_f64.mul_add(rng.unit(), -275.0),
            _ => draw(rng),
        };
        [value, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    /// Hard operands of complex $\zeta(z)$: near $z = 1$, near the first
    /// nontrivial zeros $\frac{1}{2} + i\gamma_{k}$, near $z = 0$ and trivial
    /// zeros, across regime boundaries ($x = -64, -0.5, 7, 16, 55$,
    /// $y = 4, 16, 64, 256$), Riemann-Siegel ($256 < y \le 10^5$), and tiny $y$.
    pub fn complex_zeta(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let sign = if rng.next() & 1 == 0 { 1.0_f64 } else { -1.0 };
        let reach: i64 = if rng.next() & 1 == 0 { 8 } else { 8 << 29 };
        let (re, im) = match rng.next() % 10 {
            0 => (
                rng.neighbour(1.0, reach),
                sign * rng.power_in(-1000, -1).abs(),
            ),
            1 => {
                let zero = rng.pick(&RIEMANN_ZEROS);
                (rng.neighbour(0.5, reach), sign * rng.neighbour(zero, reach))
            }
            2 => (
                rng.neighbour(0.0, reach),
                sign * rng.power_in(-500, 4).abs(),
            ),
            3 => {
                let even = -2.0 * f64::from(rng.between(1, 60));
                (
                    rng.neighbour(even, reach),
                    sign * rng.power_in(-500, 4).abs(),
                )
            }
            4 => (
                16.5_f64.mul_add(rng.unit(), -0.5),
                sign * (256.0 * rng.unit()),
            ),
            5 => (
                63.5_f64.mul_add(rng.unit(), -64.0),
                sign * (256.0 * rng.unit()),
            ),
            6 => (
                60.0_f64.mul_add(rng.unit(), 16.0),
                sign * rng.power_in(-10, 40).abs(),
            ),
            7 => (
                12.0_f64.mul_add(rng.unit(), -5.5),
                sign * (256.0 + rng.power_in(8, 17).abs()),
            ),
            8 => (
                113.0_f64.mul_add(rng.unit(), -120.0),
                sign * rng.power_in(-10, 30).abs(),
            ),
            _ => (draw(rng), draw(rng)),
        };
        [re, im, 0.0, 0.0, 0.0, 0.0]
    }
}
