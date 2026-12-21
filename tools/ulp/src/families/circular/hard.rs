//! Hard operands of the circular functions and their inverses.

use core::f64::consts::{FRAC_PI_2, PI};

use super::{Draw, LogarithmHard, Operands, Rng};

/// Hard operand generators of the circular family.
#[derive(Clone, Copy, Debug)]
pub struct CircularHard;

impl CircularHard {
    /// Values next to multiples of $\pi/2$, where sine or cosine vanishes.
    pub fn near_quadrants(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        const CLOSEST: [(f64, i32); 11] = [
            (6_381_956_970_095_103.0, 797),
            (3_205_513_981_387_887.0, -46),
            (7_763_785_107_565_477.0, -29),
            (5_916_243_447_979_695.0, 79),
            (8_444_920_710_073_313.0, 939),
            (2_925_482_757_170_843.0, 526),
            (16_367_173.0, 72),
            (10_741_887.0, 11),
            (16_573_937.0, -16),
            (10_057_457.0, 62),
            (5_808_979.0, 18),
        ];
        let value = match rng.next() % 4 {
            0 => {
                let (significand, exponent) = rng.pick(&CLOSEST);
                significand * 2.0_f64.powi(exponent)
            }
            1 => {
                let multiple = f64::from(rng.between(1, 1 << 30));
                let scale = 2.0_f64.powi(rng.between(-20, 4));
                multiple * FRAC_PI_2 * scale
            }
            2 => (f64::from(rng.between(-4096, 4096)) + 0.5) * (PI / 64.0),
            _ => draw(rng),
        };
        let signed = if rng.next() & 1 == 0 { value } else { -value };
        [signed, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    /// Complex $\sin(\pi z)$ and $\cos(\pi z)$, with random signs.
    pub fn extreme_half_turns(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let re = match rng.next() % 5 {
            0 => f64::from(rng.between(-1000, 1000)) * 0.5,
            1 => {
                let half = f64::from(rng.between(1, 1000)) * 0.5;
                rng.neighbour(half, 3)
            }
            2 => rng.power_in(45, 60),
            3 => rng.power_in(-1074, -950),
            _ => draw(rng),
        };
        let im = match rng.next() % 5 {
            0 => rng.power_in(-1074, -490),
            1 => rng.neighbour(225.0, 8),
            2 => rng.unit().mul_add(260.0, 205.0),
            3 => 0.0,
            _ => draw(rng),
        };
        let (a, b) = rng.signed_pair((re, im));
        [a, b, 0.0, 0.0, 0.0, 0.0]
    }

    /// Complex `sinc` operands $a + ib$, randomly signed.
    pub fn complex_cardinal_sines(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let pair = match rng.next() % 10 {
            0 => {
                let (sine, cosine) = (rng.unit() * FRAC_PI_2).sin_cos();
                (rng.neighbour(cosine, 4), rng.neighbour(sine, 4))
            }
            1 => {
                let multiple = f64::from(rng.between(1, 64)) * FRAC_PI_2;
                (rng.neighbour(multiple, 4), rng.power_in(-1074, 10))
            }
            2 => {
                let half = (f64::from(rng.between(1, 40)) + 0.5) * PI;
                (rng.neighbour(half - 1.0 / half, 64), rng.power_in(-1074, 4))
            }
            3 => (
                draw(rng),
                f64::from(rng.between(700, 3000)) + draw(rng).abs().fract(),
            ),
            4 => {
                let quadrant = f64::from(rng.between(0, 20)) * FRAC_PI_2;
                (rng.neighbour(quadrant, 2), rng.neighbour(708.0, 64))
            }
            5 => {
                let (first, second) = (draw(rng), rng.power_in(-1074, -400));
                if rng.next() & 1 == 0 {
                    (first, second)
                } else {
                    (second, first)
                }
            }
            6 => (0.0, draw(rng)),
            7 => (rng.power_in(-1074, 1024), rng.power_in(-1074, 12)),
            _ => (draw(rng), draw(rng)),
        };
        let (a, b) = rng.signed_pair(pair);
        [a, b, 0.0, 0.0, 0.0, 0.0]
    }

    /// Two real operands (the second is the $x$ of `atan2`), each with a random sign.
    pub fn arctangents(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let mut one = || {
            let edge = f64::from(2 * rng.between(0, 64) + 1) / 128.0;
            let magnitude = match rng.next() % 6 {
                0 => rng.neighbour(edge, 4),
                1 => rng.neighbour(1.0 / edge, 4),
                2 => 1.0 + rng.power_in(-60, -1),
                3 => rng.power_in(-1074, -20).abs(),
                4 => rng.power_in(20, 1024).abs(),
                _ => draw(rng).abs(),
            };
            if rng.next() & 1 == 0 {
                magnitude
            } else {
                -magnitude
            }
        };
        [one(), one(), 0.0, 0.0, 0.0, 0.0]
    }

    /// Arcsine and inverse hyperbolic tangent operands with random signs.
    pub fn arcsines(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let small = rng.power_in(-60, -1).abs();
        let edge = if rng.next() & 1 == 0 {
            f64::from(rng.between(16, 256)) / 512.0
        } else {
            1.0 - f64::from(rng.between(32, 513)) / 1024.0
        };
        let nudged = rng.neighbour(edge, 4);
        let magnitude = match rng.next() % 8 {
            0 | 1 => nudged,
            2 => 1.0 / nudged,
            3 => 1.0 - small,
            4 => 2.0 + if rng.next() & 1 == 0 { small } else { -small },
            5 => 1.0 / (1.0 - small),
            6 => rng.power_in(-1074, 1024).abs(),
            _ => draw(rng).abs(),
        };
        let signed = if rng.next() & 1 == 0 {
            magnitude
        } else {
            -magnitude
        };
        [signed, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    /// Operands of the complex inverse sines (and `asinh`/`acosh`/`acsch`/`asech`).
    pub fn complex_arcsines(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        const EDGES: [i32; 5] = [240, -240, 120, -120, -60];
        let [log_re, log_im, ..] = LogarithmHard::complex_logarithms(rng, draw);
        let (first, second) = match rng.next() % 8 {
            0 | 1 => (log_re, log_im),
            2 => {
                let edge = rng.pick(&EDGES);
                (rng.power_in(edge - 2, edge + 2), rng.power_in(-300, 300))
            }
            3 => {
                let distance = if rng.next().is_multiple_of(4) {
                    0.0
                } else {
                    rng.power_in(-60, -1)
                };
                (1.0 + distance, rng.power_in(-1074, 8))
            }
            4 => {
                let other = rng.power_in(-40, 40).abs();
                let root = other.mul_add(other, 1.0).sqrt();
                (rng.neighbour(root, 4), other)
            }
            5 => {
                let square = rng.unit().mul_add(0.999, 0.0005);
                let root =
                    (8.0_f64.mul_add(square, 1.0).sqrt() - 2.0_f64.mul_add(square, 1.0)) / 2.0;
                (square.sqrt(), rng.neighbour(root.sqrt(), 4))
            }
            6 => (draw(rng), rng.power_in(-1074, -100)),
            _ => (rng.power_in(-1074, 1023), rng.power_in(-1074, 1023)),
        };
        let (re, im) = rng.arranged(first, second);
        [re, im, 0.0, 0.0, 0.0, 0.0]
    }

    /// Two complex operands $y = c + id$ and $x = a + ib$ of `atan2`.
    pub fn complex_bearings(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let (a, b) = (draw(rng), draw(rng));
        let turn = if rng.next() & 1 == 0 { 1.0 } else { -1.0 };
        let (c, d) = match rng.next() % 12 {
            0 | 1 => (rng.neighbour(-b * turn, 4), rng.neighbour(a * turn, 4)),
            2 => (-b * turn, a * turn * (1.0 + rng.power_in(-60, -1))),
            3 => {
                let c = draw(rng);
                (c, rng.neighbour(-(a * c) / b, 4))
            }
            4 => {
                let c = draw(rng);
                (c, rng.neighbour(b * c / a, 4))
            }
            5 => {
                let c = draw(rng);
                (c, rng.neighbour(-(a * b) / c, 4))
            }
            6 => (draw(rng), rng.neighbour(a * turn, 4)),
            7 => (draw(rng), a.abs() * rng.power_in(-1074, -60)),
            8 => (draw(rng), 0.0),
            9 => (rng.power_in(-1074, 1024), rng.power_in(-1074, 1024)),
            _ => (draw(rng), draw(rng)),
        };
        let across = match rng.next() % 6 {
            0 => 0.0,
            1 => a.abs() * rng.power_in(-1074, -60),
            _ => b,
        };
        let scale = rng.two_arg_scale();
        [c * scale, d * scale, a * scale, across * scale, 0.0, 0.0]
    }
}
