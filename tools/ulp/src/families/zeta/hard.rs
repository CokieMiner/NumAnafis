//! Hard operands of the Riemann zeta function and its derivatives.

use core::f64::consts::{FRAC_PI_2, PI, TAU};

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

    /// Hard operands `(x, order)` of real $\zeta^{(n)}(x)$ across pole,
    /// Stieltjes, EM, Dirichlet, peak, and negative-half-line regimes.
    pub fn zeta_deriv(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        const ORDERS: [f64; 18] = [
            0.0, 1.0, 2.0, 3.0, 10.0, 20.0, 26.0, 27.0, 35.0, 36.0, 64.0, 100.0, 300.0, 600.0,
            601.0, 1500.0, 50_000.0, 500_000.0,
        ];
        if rng.next().is_multiple_of(64) {
            // Directed gate regressions: the intermediate-window cap point
            // (69, 601) (finite in the kernel) and the measured exact real
            // zeros of the first three derivatives (NaN by the `Quad`
            // domain/separation gate in the kernel).
            return match rng.next() % 4 {
                0 => [rng.neighbour(69.0, 8), 601.0, 0.0, 0.0, 0.0, 0.0],
                1 => [-2.717_262_829_204_574, 1.0, 0.0, 0.0, 0.0, 0.0],
                2 => [-3.595_770_861_650_855, 2.0, 0.0, 0.0, 0.0, 0.0],
                _ => [-8.550_034_529_603_774, 10.0, 0.0, 0.0, 0.0, 0.0],
            };
        }
        let reach: i64 = if rng.next() & 1 == 0 { 8 } else { 8 << 29 };
        let order = match rng.next() % 6 {
            0 => rng.pick(&ORDERS),
            1 => f64::from(rng.between(1, 36)),
            2 => f64::from(rng.between(36, 601)),
            3 => {
                let base = f64::from(rng.between(0, 40));
                (rng.unit() - 0.5).mul_add(0.99, base)
            }
            4 => f64::from(rng.between(601, 50_000)),
            _ => rng.power_in(16, 62).abs().round(),
        };
        let x = match rng.next() % 8 {
            0 => rng.neighbour(1.0, reach),
            1 => 4.0_f64.mul_add(rng.unit(), -1.0),
            2 => 61.0_f64.mul_add(rng.unit(), 3.0),
            3 => (-63.0_f64).mul_add(rng.unit(), -1.0),
            4 => (-206.0_f64).mul_add(rng.unit(), -64.0),
            5 => {
                // Active positive peak / window around 0.3679 * order.
                let center = 0.3679 * order.max(10.0);
                center * 0.1_f64.mul_add(rng.unit() - 0.5, 1.0)
            }
            6 => {
                let edge = rng.pick(&ZETA_EDGES);
                rng.neighbour(edge, reach)
            }
            _ => draw(rng),
        };
        [x, order, 0.0, 0.0, 0.0, 0.0]
    }

    /// Directed complex cases drawn with probability $9/36$: large peak
    /// operands, tiny-angle pole-only NaN, pole-radius boundary, strip
    /// edges, and the gate regressions (finite window point, tiny-height
    /// near-zero, pole-only Stieltjes orders, gated strip point).
    fn directed_case(rng: &mut Rng, draw: Draw, sign: f64, reach: i64) -> Option<Operands<f64>> {
        match rng.next() % 36 {
            0 => Some([100_000.0, sign, 500_000.0, 0.0, 0.0, 0.0]),
            1 => Some([18_100.0, sign * 0.001, 50_000.0, 0.0, 0.0, 0.0]),
            2 => {
                // Tiny-angle pole: the pole-only paths (fast 27 <= n <= 35,
                // cold n >= 36) return NaN for the subdominant component.
                let order = f64::from(if rng.next() & 1 == 0 {
                    rng.between(27, 36)
                } else {
                    rng.between(36, 601)
                });
                let re = if rng.next() & 1 == 0 {
                    1.0
                } else {
                    rng.neighbour(1.0, 8)
                };
                Some([
                    re,
                    sign * rng.power_in(-50, -3).abs(),
                    order,
                    draw(rng),
                    0.0,
                    0.0,
                ])
            }
            3 => {
                // Pole-radius boundary r = R_pole(n) for n >= 50 (neighbour
                // to the radius, at random and axis angles).
                let order_i = if rng.next().trailing_zeros() >= 2 {
                    rng.between(601, 5000)
                } else {
                    rng.between(50, 601)
                };
                let nf = f64::from(order_i);
                let radius = rng.neighbour(0.199 * nf / nf.ln(), reach);
                let angle = if rng.next().is_multiple_of(4) {
                    rng.pick(&[0.0, FRAC_PI_2, PI, 3.0 * FRAC_PI_2])
                } else {
                    TAU * rng.unit()
                };
                Some([
                    radius.mul_add(angle.cos(), 1.0),
                    sign * radius * angle.sin(),
                    nf,
                    draw(rng),
                    0.0,
                    0.0,
                ])
            }
            4 => {
                // Strip edges: y near 2^28 at x near ±(23.5 + 0.7n), one unit
                // past the edge so the reflected direct-series branch (whose
                // threshold is exactly the edge) is taken on the left instead
                // of a Cauchy sum at t = 2^28.
                let order = rng.pick(&[1.0, 10.0, 100.0]);
                let edge = 0.7_f64.mul_add(order, 24.5);
                let x = if rng.next() & 1 == 0 {
                    rng.neighbour(edge, reach)
                } else {
                    rng.neighbour(-edge, reach)
                };
                Some([
                    x,
                    sign * rng.neighbour(268_435_456.0, reach),
                    order,
                    draw(rng),
                    0.0,
                    0.0,
                ])
            }
            5 => Some([69.0, sign * 0.5, 601.0, 0.0, 0.0, 0.0]),
            6 => {
                // Tiny height over the exact real zero of zeta': the
                // linearization guard and the Cauchy node-remainder gate
                // both reject, so the kernel returns (NaN, NaN).
                Some([-2.717_262_829_204_574, sign * 1.0e-10, 1.0, 0.0, 0.0, 0.0])
            }
            7 => {
                // Pole-only orders 29 inside the Stieltjes disk.
                let re = if rng.next() & 1 == 0 { 1.5 } else { 1.0 };
                Some([re, sign * 0.5, 29.0, 0.0, 0.0, 0.0])
            }
            8 => Some([0.5, sign * 14.13, 35.0, 0.0, 0.0, 0.0]),
            _ => None,
        }
    }

    /// Hard operands `(z, order)` of complex $\zeta^{(n)}(z)$ across pole
    /// (tiny-angle pole-only NaN, pole-radius boundary), Stieltjes,
    /// Dirichlet, critical-strip Cauchy, shifted RS, LHP jet, strip edges
    /// ($y \approx 2^{28}$, $x \approx \pm(23.5 + 0.7n)$, $y \approx 4096$),
    /// far-left $x < -61$, orders $601$ and $[601, 50000)$, and peak.
    pub fn complex_zeta_deriv(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        const ORDERS: [f64; 18] = [
            0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 26.0, 27.0, 35.0, 36.0, 64.0, 100.0, 200.0, 600.0,
            601.0, 1500.0, 50_000.0, 500_000.0,
        ];
        let sign = if rng.next() & 1 == 0 { 1.0_f64 } else { -1.0 };
        let reach: i64 = if rng.next() & 1 == 0 { 8 } else { 8 << 29 };
        if let Some(case) = Self::directed_case(rng, draw, sign, reach) {
            return case;
        }
        let order = match rng.next() % 6 {
            0 => rng.pick(&ORDERS),
            1 => f64::from(rng.between(1, 36)),
            2 => f64::from(rng.between(36, 201)),
            3 => {
                let base = f64::from(rng.between(0, 35));
                (rng.unit() - 0.5).mul_add(0.99, base)
            }
            4 => f64::from(rng.between(601, 50_000)),
            _ => rng.power_in(16, 62).abs().round(),
        };
        let (re, im) = match rng.next() % 12 {
            0 => (
                rng.neighbour(1.0, reach),
                sign * rng.power_in(-60, -1).abs(),
            ),
            1 => {
                let zero = rng.pick(&RIEMANN_ZEROS);
                (rng.neighbour(0.5, reach), sign * rng.neighbour(zero, reach))
            }
            2 => (4.0_f64.mul_add(rng.unit(), -1.0), sign * (2.0 * rng.unit())),
            3 => (
                24.0_f64.mul_add(rng.unit(), -0.5),
                sign * (256.0 * rng.unit()),
            ),
            4 => (
                12.0_f64.mul_add(rng.unit(), -5.5),
                sign * (256.0 + rng.power_in(8, 16).abs()),
            ),
            5 => (
                (-60.0_f64).mul_add(rng.unit(), -1.0),
                sign * (256.0 * rng.unit()),
            ),
            6 => (
                60.0_f64.mul_add(rng.unit(), 25.0),
                sign * rng.power_in(-10, 40).abs(),
            ),
            7 => (
                (-50.0_f64).mul_add(rng.unit(), -10.0),
                sign * rng.power_in(-100, -45).abs(),
            ),
            8 => (
                // Far left half-plane x < -61 (height capped so the reflected
                // Cauchy route stays at t <= 2^17, not minutes per sample).
                (-206.0_f64).mul_add(rng.unit(), -61.0),
                sign * rng.power_in(-10, 17).abs(),
            ),
            9 => (
                // Jet / Cauchy exchange height y near 4096.
                16.5_f64.mul_add(rng.unit(), -0.5),
                sign * rng.neighbour(4096.0, reach),
            ),
            10 => {
                let center = 0.3679 * order.max(10.0);
                (
                    center * 0.1_f64.mul_add(rng.unit() - 0.5, 1.0),
                    sign * rng.power_in(-10, 30).abs(),
                )
            }
            _ => (draw(rng), draw(rng)),
        };
        [re, im, order, draw(rng), 0.0, 0.0]
    }
}
