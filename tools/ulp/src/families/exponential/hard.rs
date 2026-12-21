//! Hard operands of the exponentials, the hyperbolic functions, and `pow`.

use core::f64::consts::{FRAC_PI_2, LN_2, LN_10, PI, TAU};

use super::{CircularHard, Draw, LogarithmHard, Operands, Rng};

/// A base $\beta$ of `extreme_powers`: $\ln\beta$, the range of real parts
/// with finite nonzero components, and the binary64 and binary32 values whose
/// angle $b\ln\beta$ comes closest to multiples of $\pi/2$.
pub struct PowerBase {
    logarithm: f64,
    range: (i32, i32),
    closest: [(f64, i32); 8],
}

impl PowerBase {
    pub const BINARY: Self = Self {
        logarithm: LN_2,
        range: (-1100, 2100),
        closest: [
            (5_535_320_278_647_346.0, 560),
            (4_504_977_940_195_562.0, -44),
            (5_774_033_209_834_510.0, 330),
            (8_294_935_670_607_442.0, 801),
            (11_483_634.0, 35),
            (12_884_956.0, -9),
            (12_671_306.0, 53),
            (10_565_237.0, 4),
        ],
    };

    pub const DECIMAL: Self = Self {
        logarithm: LN_10,
        range: (-330, 632),
        closest: [
            (8_651_011_538_038_523.0, 798),
            (6_253_974_330_303_324.0, 695),
            (8_970_903_562_786_246.0, 924),
            (8_297_218_519_212_333.0, 960),
            (8_505_675.0, -14),
            (10_147_376.0, 89),
            (8_505_675.0, -12),
            (14_306_523.0, -22),
        ],
    };
}

/// Hard operand generators of the exponential, hyperbolic, and power family.
#[derive(Clone, Copy, Debug)]
pub struct ExponentialHard;

impl ExponentialHard {
    /// Real $b^x$ next to the limits of both formats: $x = t\log_{b} 2$.
    pub fn exponential_limits(rng: &mut Rng, scale: f64) -> Operands<f64> {
        let (low, high) = match rng.next() % 4 {
            0 => (-1080.0, -960.0),
            1 => (990.0, 1026.0),
            2 => (-152.0, -120.0),
            _ => (124.0, 129.0),
        };
        [
            rng.unit().mul_add(high - low, low) * scale,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ]
    }

    /// Complex $e^z - 1$: near $e^a\cos b = 1$, tiny $b$, fast-path limit $\pm 708$,
    /// moderate, and `extreme_exponentials`.
    pub fn exponentials_minus_one(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let (re, im) = match rng.next() % 6 {
            0 => {
                let b = rng.power_in(-60, -2);
                let square = b * b;
                let a = square.mul_add(square.mul_add(1.0 / 45.0, 1.0 / 12.0), 0.5) * square;
                (rng.neighbour(a, 4), b)
            }
            1 => {
                let angle = rng.unit() * FRAC_PI_2;
                let b = if rng.next() & 1 == 0 { angle } else { -angle };
                let turns = f64::from(rng.between(0, 1 << 20)) * 2.0 * PI;
                (rng.neighbour(-b.cos().ln(), 4), b + turns.copysign(b))
            }
            2 => {
                let b = rng.power_in(-1074, -500);
                let a = match rng.next() % 4 {
                    0 => {
                        if rng.next() & 1 == 0 {
                            0.0
                        } else {
                            -0.0
                        }
                    }
                    1 => b * b * 0.5,
                    2 => rng.neighbour(b * b * 0.5, 4),
                    _ => rng.power_in(-1074, -440),
                };
                (a, b)
            }
            3 => {
                let limit = if rng.next() & 1 == 0 { 708.0 } else { -708.0 };
                (rng.neighbour(limit, 4), draw(rng))
            }
            4 => (draw(rng), draw(rng)),
            _ => return Self::extreme_exponentials(rng, draw),
        };
        [re, im, 0.0, 0.0, 0.0, 0.0]
    }

    /// The regimes of the complex hyperbolic kernels.
    pub fn extreme_hyperbolics(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let [_, exponential, ..] = Self::extreme_exponentials(rng, draw);
        let im = if rng.next().is_multiple_of(4) {
            rng.power_in(-500, -199)
        } else {
            exponential
        };
        let re = match rng.next() % 7 {
            0 => 0.0,
            1 => rng.power_in(-1074, -500) * (1.0 + rng.unit()),
            2 => rng.power_in(-500, -199),
            3 => rng.unit().mul_add(2.0, 31.0),
            4 => f64::from(rng.between(700, 1460)) + rng.unit(),
            5 => {
                let [edge, ..] = Self::hyperbolic_edges(rng, draw);
                edge
            }
            _ => draw(rng),
        };
        let signed_re = if rng.next() & 1 == 0 { re } else { -re };
        [signed_re, im, 0.0, 0.0, 0.0, 0.0]
    }

    /// The regimes of the complex exponential across the full range where a
    /// component can stay finite and nonzero.
    pub fn extreme_exponentials(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let re = f64::from(rng.between(-760, 1460)) + rng.unit();
        let im = match rng.next() % 4 {
            0 => f64::from_bits(rng.next() & 0x800f_ffff_ffff_ffff),
            1 => rng.power_in(-1022, -500),
            2 => {
                let [angle, ..] = CircularHard::near_quadrants(rng, draw);
                angle
            }
            _ => draw(rng),
        };
        [re, im, 0.0, 0.0, 0.0, 0.0]
    }

    /// The regimes of the real hyperbolic kernels, with random signs.
    pub fn hyperbolic_edges(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let nudge = (rng.unit() - 0.5).mul_add(1e-12, 1.0);
        let value = match rng.next() % 8 {
            0 => (f64::from(rng.between(0, 64)) + 0.5) * (LN_2 / 128.0) * nudge,
            1 => (f64::from(rng.between(0, 16)) + 0.5) * (LN_2 / 32.0) * nudge,
            2 => rng.power_in(-1074, -20) * (1.0 + rng.unit()),
            3 => f64::from(rng.between(18, 23)) + rng.unit(),
            4 => f64::from(rng.between(700, 712)) + rng.unit(),
            5 => f64::from(rng.between(704, 750)) + rng.unit(),
            6 => f64::from(rng.between(85, 128)) + rng.unit(),
            _ => draw(rng),
        };
        let signed = if rng.next() & 1 == 0 { value } else { -value };
        [signed, 0.0, 0.0, 0.0, 0.0, 0.0]
    }

    /// The regimes of complex $2^z$ or $10^z$.
    pub fn extreme_powers(rng: &mut Rng, draw: Draw, base: &PowerBase) -> Operands<f64> {
        let (low, high) = base.range;
        let re = f64::from(rng.between(low, high)) + rng.unit();
        let im = match rng.next() % 5 {
            0 => f64::from_bits(rng.next() & 0x800f_ffff_ffff_ffff),
            1 => rng.power_in(-1022, -500),
            2 => {
                let (significand, exponent) = rng.pick(&base.closest);
                significand * 2.0_f64.powi(exponent)
            }
            3 => {
                let multiple = f64::from(rng.between(1, 1 << 30));
                let scale = 2.0_f64.powi(rng.between(-20, 4));
                multiple * FRAC_PI_2 * scale / base.logarithm
            }
            _ => draw(rng),
        };
        [re, im, 0.0, 0.0, 0.0, 0.0]
    }

    /// Real `pow` pairs $(x, y)$.
    pub fn powers(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let magnitude = rng.unit().mul_add(19.55, -10.0).exp2();
        let target = if rng.next() & 1 == 0 {
            magnitude
        } else {
            -magnitude
        };
        let spread = |base: f64| {
            let logarithm = base.ln();
            if logarithm == 0.0 {
                target
            } else {
                target / logarithm
            }
        };
        let (x, y) = match rng.next() % 8 {
            0 | 1 => {
                let [drawn, ..] = LogarithmHard::logarithms(rng, draw);
                let base = drawn.abs();
                (base, spread(base))
            }
            2 => {
                let base = 1.0 + rng.power_in(-52, -8);
                (base, spread(base))
            }
            3 => {
                let base = f64::from_bits(rng.next() >> 12);
                (base, spread(base))
            }
            4 => {
                let integer = match rng.next() % 3 {
                    0 => f64::from(rng.between(-64, 65)),
                    1 => f64::from_bits(0x4330_0000_0000_0000 + rng.next() % 8).copysign(target),
                    _ => {
                        f64::from_bits(0x4340_0000_0000_0000 - 1 - rng.next() % 8).copysign(target)
                    }
                };
                (-draw(rng).abs(), integer)
            }
            5 => (
                f64::from(rng.between(1, 33)),
                f64::from(rng.between(-80, 81)) / 2.0,
            ),
            6 => {
                let edge = if rng.next() & 1 == 0 {
                    0x3be0_0000_0000_0000_u64
                } else {
                    0x43e0_0000_0000_0000
                };
                let y = rng.neighbour(f64::from_bits(edge), 4);
                (draw(rng).abs(), y.copysign(target))
            }
            _ => (draw(rng).abs(), draw(rng)),
        };
        [x, y, 0.0, 0.0, 0.0, 0.0]
    }

    /// Operand pairs $(z, w)$ of complex `pow`.
    pub fn complex_powers(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let signed = |source: &mut Rng, value: f64| {
            if source.next() & 1 == 0 {
                value
            } else {
                -value
            }
        };
        let z = match rng.next() % 6 {
            0 => {
                let [re, im, ..] = LogarithmHard::complex_logarithms(rng, draw);
                (re, im)
            }
            1 => {
                let magnitude = draw(rng).abs();
                let value = signed(rng, magnitude);
                let other = signed(rng, 0.0);
                if rng.next() & 1 == 0 {
                    (value, other)
                } else {
                    (other, value)
                }
            }
            2 => {
                let a = draw(rng).abs();
                let b = if rng.next() & 1 == 0 {
                    a
                } else {
                    rng.neighbour(a, 4)
                };
                rng.signed_pair((a, b))
            }
            3 => {
                let a = draw(rng);
                let size = a.abs() * rng.power_in(-1000, -20);
                let b = signed(rng, size);
                if rng.next() & 1 == 0 { (a, b) } else { (b, a) }
            }
            4 => {
                let (sine, cosine) = (rng.unit() * TAU).sin_cos();
                (cosine, sine)
            }
            _ => (draw(rng), draw(rng)),
        };
        let w = match rng.next() % 7 {
            0 => (f64::from(rng.between(-60, 60)), signed(rng, 0.0)),
            1 => (f64::from(rng.between(-400, 400)) / 4.0, signed(rng, 0.0)),
            2 => (draw(rng), signed(rng, 0.0)),
            3 => {
                let size = rng.power_in(4, 1023) * (1.0 + rng.unit());
                let large = signed(rng, size);
                let other = match rng.next() % 3 {
                    0 => signed(rng, 0.0),
                    1 => draw(rng) * rng.power_in(-59, 1),
                    _ => rng.power_in(4, 1023),
                };
                if rng.next() & 1 == 0 {
                    (large, other)
                } else {
                    (other, large)
                }
            }
            4 => {
                let size = rng.power_in(-1074, -200);
                (signed(rng, size), draw(rng))
            }
            5 => balanced_exponent(rng, z),
            _ => (draw(rng), draw(rng)),
        };
        [z.0, z.1, w.0, w.1, 0.0, 0.0]
    }
}

/// An exponent with large parts against a small $\ln|z|$ or $\arg z$.
fn balanced_exponent(rng: &mut Rng, (x, y): (f64, f64)) -> (f64, f64) {
    let (lambda, theta) = (x.hypot(y).ln(), y.atan2(x));
    let moderate = |source: &mut Rng| {
        let scale = source.power_in(-8, 4);
        source.unit().mul_add(64.0, -32.0) * scale
    };
    let c = moderate(rng) / lambda;
    let d = if theta == 0.0 {
        rng.power_in(30, 1023)
    } else {
        moderate(rng) / theta
    };
    let zero = if rng.next() & 1 == 0 { 0.0 } else { -0.0 };
    match rng.next() % 3 {
        0 => (c, d),
        1 => (zero, d),
        _ => (c, zero),
    }
}
