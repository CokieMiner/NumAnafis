//! Hard operands of the logarithms and the inverse hyperbolic functions.

use core::f64::consts::FRAC_PI_2;

use super::{Draw, Operands, Rng};

/// Hard operand generators of the logarithm and area-hyperbolic family.
#[derive(Clone, Copy, Debug)]
pub struct LogarithmHard;

impl LogarithmHard {
    /// Two real operands (the second is the base of `log`).
    pub fn logarithms(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let mut one = || {
            let small = rng.power_in(-60, -1);
            let scale = 2.0_f64.powi(rng.between(-60, 60));
            match rng.next() % 8 {
                0 | 1 => 1.0 + small,
                2 => small,
                3 => small.abs() - 1.0,
                4 => {
                    let edge = 0x3fe6_9000_0000_0000 + (rng.next() % 128) * (1 << 45);
                    rng.neighbour(f64::from_bits(edge), 4) * scale
                }
                5 if rng.next() & 1 == 0 => scale,
                5 => 10.0_f64.powi(rng.between(-20, 23)),
                6 => f64::from_bits(rng.next() >> 12),
                _ => draw(rng).abs(),
            }
        };
        [one(), one(), 0.0, 0.0, 0.0, 0.0]
    }

    /// Operands of $\ln(1 + z)$.
    pub fn complex_shifted_logarithms(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let [first, second, ..] = Self::complex_logarithms(rng, draw);
        let (re, im) = match rng.next() % 4 {
            0 | 1 => (first - 1.0, second),
            2 => {
                let exponent = rng.between(-1074, -20);
                let other = (exponent + rng.between(-60, 60)).clamp(-1074, -1);
                (rng.power(exponent), rng.power(other))
            }
            _ => {
                let edge = if rng.next() & 1 == 0 {
                    -0.5
                } else {
                    -9_007_199_254_740_992.0
                };
                (rng.neighbour(edge, 4), second)
            }
        };
        [re, im, 0.0, 0.0, 0.0, 0.0]
    }

    /// Operand pairs $(z, b)$ of complex `log`.
    pub fn complex_base_logarithms(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let z = if rng.next() & 1 == 0 {
            let [re, im, ..] = Self::complex_logarithms(rng, draw);
            (re, im)
        } else {
            (draw(rng), draw(rng))
        };
        let b = match rng.next() % 5 {
            0 => {
                let [re, im, ..] = Self::complex_logarithms(rng, draw);
                (re, im)
            }
            1 => (draw(rng).abs(), 0.0),
            2 => {
                let exponent = rng.between(-60, -1);
                let other = exponent - rng.between(0, 30);
                (1.0 + rng.power(exponent), rng.power(other))
            }
            3 => {
                let (lambda, theta) = (z.0.hypot(z.1).ln(), z.1.atan2(z.0));
                let k = draw(rng);
                let modulus = (-k * theta).exp();
                let (sine, cosine) = (k * lambda).sin_cos();
                (modulus * cosine, modulus * sine)
            }
            _ => (draw(rng), draw(rng)),
        };
        [z.0, z.1, b.0, b.1, 0.0, 0.0]
    }

    /// Operands of the complex inverse tangents (`atan`, `acot`, `atanh`, `acoth`).
    pub fn complex_area_tangents(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let [log_re, log_im, ..] = Self::complex_logarithms(rng, draw);
        let (first, second) = match rng.next() % 6 {
            0..=2 => (log_re, log_im),
            3 => {
                let edge = if rng.next() & 1 == 0 { 248 } else { -248 };
                (rng.power_in(edge - 2, edge + 2), rng.power_in(-260, 260))
            }
            4 => {
                let (sine, cosine) = (rng.unit() * FRAC_PI_2).sin_cos();
                let offset = f64::from(rng.between(-2, 3)) * (1.0 + rng.unit());
                let scale = offset.mul_add(f64::from_bits(0x3e00_0000_0000_0000), 1.0);
                (cosine * scale, sine * scale)
            }
            _ => {
                let distance = rng.power_in(-70, -1);
                let ratio = rng.power_in(-600, 8).abs();
                (1.0 - distance, distance.abs() * ratio)
            }
        };
        let (re, im) = rng.arranged(first, second);
        [re, im, 0.0, 0.0, 0.0, 0.0]
    }

    /// Complex logarithm operands, randomly swapped and signed.
    pub fn complex_logarithms(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let (first, second) = match rng.next() % 6 {
            0 | 1 => {
                let (sine, cosine) = (rng.unit() * FRAC_PI_2).sin_cos();
                (rng.neighbour(cosine, 4), rng.neighbour(sine, 4))
            }
            2 => (rng.neighbour(1.0, 4), rng.power_in(-600, -1)),
            3 => {
                let larger = draw(rng);
                (larger, larger.abs() * rng.power_in(-1100, -480).abs())
            }
            4 => {
                let exponent = rng.between(-1074, 1024);
                let other = (exponent + rng.between(-40, 40)).clamp(-1074, 1023);
                (rng.power(exponent), rng.power(other))
            }
            _ => (draw(rng), draw(rng)),
        };
        let (re, im) = rng.arranged(second, first);
        [re, im, 0.0, 0.0, 0.0, 0.0]
    }

    /// Inverse hyperbolic sine operands with random signs.
    pub fn area_sines(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let small = rng.power_in(-60, -1).abs();
        let edge = f64::from(rng.between(16, 33)) * f64::from(rng.between(0, 8)).exp2() / 256.0;
        let preimage = (2.0 * edge).mul_add(edge, 1.0);
        let target = match rng.next() % 4 {
            0 => edge,
            1 => 1.0 / edge,
            2 => preimage,
            _ => 1.0 / preimage,
        };
        let nudged = rng.neighbour(target, 4);
        let magnitude = match rng.next() % 8 {
            0..=3 => nudged,
            4 => 1.0 + if rng.next() & 1 == 0 { small } else { -small },
            5 => 16.0 + if rng.next() & 1 == 0 { small } else { -small },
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
}
