//! Hard operands of the real Hermite function $H_{\nu}(x)$.

use core::f64::consts::FRAC_1_SQRT_2;

use super::{Draw, Operands, Rng};

/// Irrational roots of $H_{2}$, $H_{3}$, $H_{4}$, and $H_{5}$.
const SMALL_ROOTS: [f64; 6] = [
    FRAC_1_SQRT_2,           // 1 / sqrt(2) (H_2)
    1.224_744_871_391_589,   // sqrt(3/2) (H_3)
    0.524_647_623_275_290_3, // sqrt((3 - sqrt(6))/2) (H_4)
    1.650_680_123_885_784_6, // sqrt((3 + sqrt(6))/2) (H_4)
    0.958_572_464_613_818_5, // sqrt((5 - sqrt(10))/2) (H_5)
    2.020_182_870_456_085_6, // sqrt((5 + sqrt(10))/2) (H_5)
];

/// Regime boundaries of `hermite.rs`, `hermite_continuous.rs`, and `hermite_saddle.rs`.
const X_EDGES: [f64; 10] = [
    -40.0, -28.5, -12.65, -5.0, 0.0, 5.0, 10.0, 12.0, 46.0, 128.0,
];

/// Hard operand generators of the Hermite family.
#[derive(Clone, Copy, Debug)]
pub struct HermiteHard;

impl HermiteHard {
    /// Hard operands covering small-integer roots, integer degrees up to 512,
    /// origin thresholds, negative-degree saddle/shifted/asymptotic edges,
    /// positive non-integer near-integers, tiny degrees, and oscillatory
    /// overflow strips.
    pub fn hermite(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let reach: i64 = if rng.next() & 1 == 0 { 8 } else { 8 << 29 };
        let (x, nu) = match rng.next() % 14 {
            0..=2 => sample_integer_and_origin(rng, reach),
            3..=6 => sample_negative_and_tiny(rng, reach),
            7..=10 => sample_positive_continuous(rng, reach),
            11 => {
                let nu = 512.0 + rng.power_in(0, 10).abs();
                let lim = 2.0_f64.mul_add(nu, 3.0).sqrt();
                let x = match rng.next() % 4 {
                    0 => rng.neighbour(lim, reach),
                    1 => -rng.neighbour(2.0 * nu.sqrt(), reach),
                    2 => lim * 2.0_f64.mul_add(rng.unit(), -1.0),
                    _ => lim * 2.0 * (if rng.next() & 1 == 0 { 1.0 } else { -1.0 }),
                };
                (x, nu)
            }
            12 => {
                let edge = rng.pick(&X_EDGES);
                (rng.neighbour(edge, reach), 60.0_f64.mul_add(rng.unit(), -30.0))
            }
            _ => (draw(rng), draw(rng)),
        };
        [x, nu, 0.0, 0.0, 0.0, 0.0]
    }
}

fn sample_integer_and_origin(rng: &mut Rng, reach: i64) -> (f64, f64) {
    match rng.next() % 3 {
        // Small integer degrees 0..=5 near irrational roots.
        0 => {
            let idx = usize::try_from(rng.next() % 6).unwrap_or(0);
            let deg = match idx {
                0 => 2.0,
                1 => 3.0,
                2 | 3 => 4.0,
                _ => 5.0,
            };
            let root = SMALL_ROOTS.get(idx).copied().unwrap_or(1.0);
            let signed = if rng.next() & 1 == 0 { root } else { -root };
            (rng.neighbour(signed, reach), deg)
        }
        // Integer degrees in [6, 512] across oscillatory, turning, and tiny x.
        1 => {
            let n = f64::from(6 + u32::try_from(rng.next() % 507).unwrap_or(0));
            let x = match rng.next() % 4 {
                0 => (2.0 * n).sqrt() * 2.0_f64.mul_add(rng.unit(), -1.0),
                1 => rng.power_in(-1074, -200),
                2 => rng.power_in(-10, 6),
                _ => rng.neighbour(2.0_f64.mul_add(n, 1.0).sqrt(), reach),
            };
            (x, n)
        }
        // Origin x = +/-0.0 across underflow, odd integers, near-odd, overflow.
        _ => {
            let x = if rng.next() & 1 == 0 { 0.0 } else { -0.0 };
            let nu = match rng.next() % 5 {
                0 => f64::from(2 * i32::try_from(rng.next() % 200).unwrap_or(0) + 1),
                1 => {
                    let odd = f64::from(2 * i32::try_from(rng.next() % 150).unwrap_or(0) + 1);
                    rng.neighbour(odd, reach)
                }
                2 => rng.neighbour(-285.0, reach),
                3 => rng.neighbour(279.0, reach),
                _ => 570.0_f64.mul_add(rng.unit(), -290.0),
            };
            (x, nu)
        }
    }
}

fn sample_negative_and_tiny(rng: &mut Rng, reach: i64) -> (f64, f64) {
    match rng.next() % 4 {
        // Negative degree p in (0, 16) across x = -12.65, 5, 12 regime edges.
        0 => {
            let p = if rng.next() & 1 == 0 {
                16.0 * rng.unit()
            } else {
                rng.neighbour(16.0, reach).abs().min(16.0)
            };
            let x = match rng.next() % 5 {
                0 => rng.neighbour(-12.65, reach),
                1 => rng.neighbour(5.0, reach),
                2 => rng.neighbour(12.0, reach),
                3 => 30.0_f64.mul_add(rng.unit(), -15.0),
                _ => 30.0_f64.mul_add(-rng.unit(), -12.0),
            };
            (x, -p.max(f64::MIN_POSITIVE))
        }
        // Negative degree p >= 16 saddle-point across moderate and frontier x < 0.
        1 => {
            let p = 16.0 + rng.power_in(0, 23).abs();
            let y_crit = (0.5 * p * p.ln()).sqrt();
            let x = match rng.next() % 4 {
                0 => -y_crit * (0.5 + rng.unit()),
                1 => -y_crit + 40.0 * (rng.unit() - 0.5) / y_crit.max(1.0),
                2 => rng.power_in(-10, 6).abs(),
                _ => 40.0 * (rng.unit() - 0.5),
            };
            (x, -p)
        }
        // Large negative degree p >= 2^24 on the FixedPower finite frontier.
        2 => {
            let p = rng.power_in(24, 26).abs();
            let y_crit = (0.5 * p * p.ln()).sqrt();
            let x = match rng.next() % 3 {
                0 => -y_crit,
                1 => -y_crit * 0.0002_f64.mul_add(rng.unit(), 0.9999),
                _ => rng.neighbour(-y_crit, reach),
            };
            (x, -p)
        }
        // Tiny |nu| down to subnormals on both signs of x.
        _ => {
            let nu = rng.power_in(-1074, -30);
            let x = match rng.next() % 4 {
                0 => -rng.unit() * 38.0,
                1 => rng.unit() * 30.0,
                2 => rng.neighbour(-11.9, reach),
                _ => rng.power_in(-10, 6),
            };
            (x, nu)
        }
    }
}

fn sample_positive_continuous(rng: &mut Rng, reach: i64) -> (f64, f64) {
    match rng.next() % 4 {
        // Positive non-integer nu in (0, 0.5) across x = 5, 10, -12.65.
        0 => {
            let nu = 0.5 * rng.unit();
            let x = match rng.next() % 4 {
                0 => 10.0 * rng.unit(),
                1 => rng.neighbour(5.0, reach),
                2 => -15.0 * rng.unit(),
                _ => rng.neighbour(10.0, reach),
            };
            (x, nu)
        }
        // Positive non-integer nu in [0.5, 512] on x > 0 (upward + Olver edge).
        1 => {
            let nu = 511.5_f64.mul_add(rng.unit(), 0.5);
            let asym = 2.0_f64.mul_add(nu, 90.0).max(nu * nu / 16.0).sqrt();
            let x = match rng.next() % 4 {
                0 => rng.neighbour(asym, reach).abs(),
                1 => (2.0 * nu).sqrt() * rng.unit(),
                2 => asym * (1.0 + rng.unit()),
                _ => rng.power_in(-10, 6).abs(),
            };
            (x, nu)
        }
        // Positive non-integer nu in (0, 320] on x < 0 (1F1 Wide/Quad + connection).
        2 => {
            let nu = if rng.next() & 1 == 0 {
                16.0 * rng.unit()
            } else {
                320.0 * rng.unit()
            };
            let x = match rng.next() % 4 {
                0 => -28.0 * rng.unit(),
                1 => rng.neighbour(-12.65, reach),
                2 => -2.0 * nu.sqrt() * rng.unit(),
                _ => -rng.power_in(-10, 5).abs(),
            };
            (x, nu)
        }
        // Near-integer positive nu = n +/- ulp on both signs of x.
        _ => {
            let n = f64::from(1 + u32::try_from(rng.next() % 280).unwrap_or(0));
            let nu = rng.neighbour(n, reach).abs();
            let x = 2.0 * (2.0 * n).sqrt() * (rng.unit() - 0.5);
            (x, nu)
        }
    }
}
