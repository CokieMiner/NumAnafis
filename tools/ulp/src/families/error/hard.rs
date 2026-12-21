//! Hard operands of the error functions, Dawson's integral, and the Faddeeva
//! function.

use core::f64::consts::{FRAC_PI_2, PI};

use super::{Draw, Operands, Rng};

/// Thresholds and regime edges of `erf.rs` and `dawson.rs`.
const ERROR_EDGES: [u64; 17] = [
    0x4017_afb4_8dc9_6627, // erf SATURATION
    0x4017_744f_8f74_e94b, // erfc DOUBLED
    0x403b_39dc_41e4_8bfd, // erfc UNDERFLOW
    0x403a_a0f4_d2e0_63cf, // erfcx OVERFLOW
    0x403a_b6ca_dfb6_2b44, // erfi OVERFLOW
    0x400f_5a88_a000_0000, // erf SATURATION32
    0x400e_a8f9_6000_0000, // erfc DOUBLED32
    0x4024_1bbf_8000_0000, // erfc UNDERFLOW32
    0x4022_c3cb_e000_0000, // erfcx OVERFLOW32 (~9.3824)
    0x4023_22db_0000_0000, // erfi OVERFLOW32 (~9.5681)
    0x3fd0_0000_0000_0000, // 1/4
    0x3fe0_0000_0000_0000, // 1/2
    0x3fed_92a8_9169_9c12, // peak of D (~0.924139)
    0x4039_0000_0000_0000, // 25
    0x403a_0000_0000_0000, // 26
    0x4040_0000_0000_0000, // 32
    0x7830_0000_0000_0000, // 2^900
];

/// Hard operand generators of the error family.
#[derive(Clone, Copy, Debug)]
pub struct ErrorHard;

impl ErrorHard {
    /// Operands of the real error functions and Dawson's integral.
    pub fn error_functions(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let reach: i64 = if rng.next() & 1 == 0 { 4 } else { 4 << 29 };
        let value = match rng.next() % 9 {
            0 => {
                let edge = f64::from_bits(rng.pick(&ERROR_EDGES));
                rng.neighbour(edge, reach)
            }
            1 => {
                let row = f64::from(rng.between(4, 96)) / 16.0;
                rng.neighbour(row, reach)
            }
            2 => {
                let scale = 2.0_f64.powi(rng.between(-2, 5));
                let row = f64::from(rng.between(0, 16));
                rng.neighbour(scale * (1.0 + row / 16.0), reach)
            }
            3 => rng.power_in(-1074, -880).abs(),
            4 => rng.power_in(898, 1024).abs(),
            5 => rng.unit() * 34.0,
            6 => rng.unit().mul_add(0.5, 0.25),
            7 => rng.power_in(5, 900).abs(),
            _ => draw(rng),
        };
        let signed = if rng.next() & 1 == 0 { value } else { -value };
        [signed, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    /// Operands of the complex error functions.
    pub fn complex_error_functions(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        const RADII: [f64; 4] = [8.0, 12.0, 16.0, 32.0];
        const EDGES: [u64; 3] = [
            0x07b0_0000_0000_0000, // 2^-900 (TINY)
            0x4130_0000_0000_0000, // 2^20 (HUGE)
            0x40f0_0000_0000_0000, // 2^16 (TURN)
        ];
        let reach: i64 = if rng.next() & 1 == 0 { 4 } else { 4 << 29 };
        let swap = |source: &mut Rng, (u, v): (f64, f64)| {
            if source.next() & 1 == 0 {
                (u, v)
            } else {
                (v, u)
            }
        };
        let pair = match rng.next() % 12 {
            0 => {
                let seam = f64::from(rng.between(1, 32)) * 0.25;
                let ordered = (rng.neighbour(seam, reach), rng.unit() * 8.5);
                swap(rng, ordered)
            }
            1 => {
                let radius = rng.pick(&RADII);
                let (sine, cosine) = (rng.unit() * FRAC_PI_2).sin_cos();
                (
                    rng.neighbour(radius * cosine, reach),
                    rng.neighbour(radius * sine, reach),
                )
            }
            2 => (rng.neighbour(0.924_138_873_004_591_8, 64), rng.unit() * 0.5),
            3 => {
                let tiny = if rng.next().is_multiple_of(4) {
                    0.0
                } else {
                    rng.power_in(-1074, -880).abs()
                };
                let other = match rng.next() % 4 {
                    0 => rng.unit() * 8.0,
                    1 => rng.unit().mul_add(20.0, 8.0),
                    2 => rng.neighbour(26.0, reach),
                    _ => rng.power_in(5, 1024).abs(),
                };
                swap(rng, (tiny, other))
            }
            4 => (
                rng.unit().mul_add(20.0, 8.0),
                rng.neighbour(f64::from_bits(0x3f00_0000_0000_0000), reach),
            ),
            5 => {
                let base = rng.power_in(-10, 1024).abs();
                let other = if rng.next() & 1 == 0 {
                    base
                } else {
                    rng.neighbour(base, reach)
                };
                (base, other)
            }
            6 => {
                let target = match rng.next() % 4 {
                    0 => rng.unit().mul_add(40.0, 680.0),
                    1 => rng.unit().mul_add(40.0, 730.0),
                    2 => rng.unit().mul_add(100.0, 2750.0),
                    _ => rng.unit() * 700.0,
                };
                let first = rng.power_in(-4, 24).abs();
                let second = first.mul_add(first, target).sqrt();
                let ordered = (first, rng.neighbour(second, reach));
                swap(rng, ordered)
            }
            7 => {
                let edge = f64::from_bits(rng.pick(&EDGES));
                let ordered = (rng.neighbour(edge, reach), draw(rng).abs());
                swap(rng, ordered)
            }
            8 => {
                let n = f64::from(rng.between(1, 30));
                let x = ((n - 0.25) * PI).sqrt();
                let y = (2.0 * PI.sqrt() * x).ln() / (2.0 * x);
                (rng.neighbour(x, 64), rng.neighbour(y, 64))
            }
            9 => {
                let ordered = (
                    rng.power_in(500, 1024).abs(),
                    rng.power_in(-1074, -500).abs(),
                );
                swap(rng, ordered)
            }
            10 => (rng.unit() * 12.0, rng.unit() * 12.0),
            _ => (draw(rng).abs(), draw(rng).abs()),
        };
        let (a, b) = rng.signed_pair(pair);
        [a, b, 0.0, 0.0, 0.0, 0.0]
    }
}
