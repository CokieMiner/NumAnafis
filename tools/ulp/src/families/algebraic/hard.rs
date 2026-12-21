//! Hard operands of the algebraic family: complex arithmetic, FMA, roots, and
//! complex `hypot`.

use core::f64::consts::PI;

use super::{Draw, Operands, Rng};

/// Hard operand generators of the algebraic family.
#[derive(Clone, Copy, Debug)]
pub struct AlgebraicHard;

impl AlgebraicHard {
    /// $zw$ with $z = x + iy$ and $w = u + iv$, where $xu \approx yv$ or
    /// $xv \approx -yu$: one component cancels.
    pub fn cancelling_product(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let (x, y, u) = (draw(rng), draw(rng), draw(rng));
        let v = if rng.next() & 1 == 0 {
            x * u / y
        } else {
            -(y * u) / x
        };
        [x, y, u, v, 0.0, 0.0]
    }

    /// $z/w$ with a numerator component $xu + yv$ or $yu - xv$ that nearly vanishes.
    pub fn cancelling_quotient(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let (x, y, u) = (draw(rng), draw(rng), draw(rng));
        let v = if rng.next() & 1 == 0 {
            -(x * u) / y
        } else {
            y * u / x
        };
        [x, y, u, v, 0.0, 0.0]
    }

    /// $zw + v$ with $v$ the negated rounded textbook product.
    #[expect(
        clippy::suboptimal_flops,
        reason = "the addend is the rounded textbook product, which the kernel must cancel"
    )]
    pub fn cancelling_complex_fma(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let (a, b, c, d) = (draw(rng), draw(rng), draw(rng), draw(rng));
        [a, b, c, d, -(a * c - b * d), -(a * d + b * c)]
    }

    /// Complex cube root operands $x + iy$.
    pub fn complex_cube_roots(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let swapped = rng.next() & 1 == 0;
        let (re, im) = match rng.next() % 8 {
            0 => {
                let angle = f64::from(rng.between(1, 22)) * (3.0 * PI / 64.0);
                let (sine, cosine) = angle.sin_cos();
                let modulus = draw(rng).abs();
                (
                    rng.neighbour(modulus * cosine, 4),
                    rng.neighbour(modulus * sine, 4),
                )
            }
            1 => {
                let larger = draw(rng);
                let smaller = larger.abs() * rng.power_in(-454, -445);
                if swapped {
                    (smaller, larger)
                } else {
                    (larger, smaller)
                }
            }
            2 => {
                let mut component = || {
                    if rng.next().is_multiple_of(8) {
                        f64::from_bits(rng.next() >> 12)
                    } else {
                        rng.power_in(-1022, 1024)
                    }
                };
                let first = component();
                (first, component())
            }
            3 => {
                let edge = if swapped { 450 } else { -450 };
                (
                    rng.power_in(edge - 3, edge + 3),
                    rng.power_in(edge - 3, edge + 3),
                )
            }
            4 => {
                let third = rng.between(0, 341);
                let offset = rng.between(-40, 20);
                (
                    rng.power(3 * third).abs(),
                    rng.power(2 * third - 1021 + offset),
                )
            }
            5 => {
                let larger = draw(rng).abs();
                (-larger, larger * rng.power_in(-1100, -30))
            }
            _ => (draw(rng), draw(rng)),
        };
        [re, im, 0.0, 0.0, 0.0, 0.0]
    }

    /// Complex operands whose square root or reciprocal square root has its small
    /// part next to the least normal binary64 value.
    pub fn root_limits(rng: &mut Rng, _draw: Draw) -> Operands<f64> {
        let half = rng.between(0, 512);
        let offset = rng.between(-20, 80);
        let small = if rng.next() & 1 == 0 {
            3 * half - 1022 + offset
        } else {
            half - 1021 + offset
        };
        let x = rng.power(2 * half);
        [x, rng.power(small.clamp(-1022, 1023)), 0.0, 0.0, 0.0, 0.0]
    }

    /// Two complex operands $z = a + ib$ and $w = c + id$ of `hypot`.
    pub fn complex_hypotenuse(rng: &mut Rng, draw: Draw) -> Operands<f64> {
        let (a, b) = (draw(rng), draw(rng));
        let turn = if rng.next() & 1 == 0 { 1.0 } else { -1.0 };
        let (c, d) = match rng.next() % 8 {
            0 | 1 => (rng.neighbour(-b * turn, 4), rng.neighbour(a * turn, 4)),
            2 => (-b * turn * (1.0 + rng.power_in(-60, -1)), a * turn),
            3 => {
                let c = draw(rng);
                (c, rng.neighbour(-(a * b) / c, 4))
            }
            4 => {
                let c = draw(rng);
                let square = b.mul_add(-b, a.mul_add(a, c * c));
                (c, rng.neighbour(square.abs().sqrt(), 4))
            }
            5 => (rng.power_in(-1074, 1024), rng.power_in(-1074, 1024)),
            6 => {
                let other = draw(rng);
                if rng.next() & 1 == 0 {
                    (other, 0.0)
                } else {
                    (0.0, other)
                }
            }
            _ => (draw(rng), draw(rng)),
        };
        let scale = rng.two_arg_scale();
        [a * scale, b * scale, c * scale, d * scale, 0.0, 0.0]
    }
}
