//! The logarithms and the inverse hyperbolic functions: table entries,
//! references, mixed-bound magnitudes, and hard operands.

use core::f64::consts::FRAC_PI_2;

use num_anafis::Numeric;
use rug::{Complex as Mpc, Float};

use super::{AlgebraicReference, Bound, CircularHard, Draw, Function, Operands, Rng};

impl Function {
    /// Logarithms and inverse hyperbolic functions.
    #[expect(clippy::too_many_lines, reason = "one table lists the family")]
    pub fn logarithm() -> Vec<Self> {
        vec![
            Self {
                name: "ln",
                real: Some(
                    real!([x] => Numeric::ln(&x), |precision| Float::with_val(precision, x.ln_ref()))
                        .bounded(Bound::half_plus(19), Bound::half_plus(7))
                        .hard(LogarithmHard::logarithms),
                ),
                complex: Some(
                    complex!([z] => Numeric::ln(&z), |precision| Mpc::with_val(precision, z.ln_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|_, component| {
                            (component == 1)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(LogarithmHard::complex_logarithms),
                ),
            },
            Self {
                name: "log2",
                real: Some(
                    real!([x] => Numeric::log2(&x), |precision| Float::with_val(precision, x.log2_ref()))
                        .bounded(Bound::half_plus(19), Bound::half_plus(6))
                        .hard(LogarithmHard::logarithms),
                ),
                complex: Some(
                    complex!([z] => Numeric::log2(&z), |precision| {
                        Mpc::with_val(precision, z.ln_ref()) / Float::with_val(precision, 2).ln()
                    })
                    .bounded(Bound::half_plus(18), Bound::half_plus(6))
                    .regional(|_, component| {
                        (component == 1).then_some([Bound::half_plus(20), Bound::half_plus(8)])
                    })
                    .hard(LogarithmHard::complex_logarithms),
                ),
            },
            Self {
                name: "log10",
                real: Some(
                    real!([x] => Numeric::log10(&x), |precision| Float::with_val(precision, x.log10_ref()))
                        .bounded(Bound::half_plus(19), Bound::half_plus(6))
                        .hard(LogarithmHard::logarithms),
                ),
                complex: Some(
                    complex!([z] => Numeric::log10(&z), |precision| Mpc::with_val(precision, z.log10_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(6))
                        .regional(|_, component| {
                            (component == 1)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(LogarithmHard::complex_logarithms),
                ),
            },
            Self {
                name: "ln_1p",
                real: Some(
                    real!([x] => Numeric::ln_1p(&x), |precision| Float::with_val(precision, x.ln_1p_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .hard(LogarithmHard::logarithms),
                ),
                complex: Some(
                    complex!([z] => Numeric::ln_1p(&z), |precision| ref_ln_1p(z, precision))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|_, component| {
                            (component == 1)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(LogarithmHard::complex_shifted_logarithms),
                ),
            },
            Self {
                name: "log",
                real: Some(
                    real!([x, b] => Numeric::log(&x, &b), |precision| {
                        Float::with_val(precision, x.ln_ref()) / Float::with_val(precision, b.ln_ref())
                    })
                    .bounded(Bound::half_plus(18), Bound::half_plus(6))
                    .hard(LogarithmHard::logarithms),
                ),
                complex: Some(
                    complex!([z, b] => Numeric::log(&z, &b), |precision| {
                        ref_base_logarithm(z, b, precision)
                    })
                    .bounded(Bound::half_plus(16).mixed(15), Bound::half_plus(5).mixed(4))
                    .magnitude(ref_base_logarithm_magnitude)
                    .regional(|&[zr, zi, br, bi, ..], _| {
                        const ONE: u64 = 1.0_f64.to_bits();
                        let finite_nonzero = |r: f64, i: f64| {
                            r.is_finite() && i.is_finite() && (r != 0.0 || i != 0.0)
                        };
                        let zero_log_part = |r: f64, i: f64| {
                            ((r > 0.0 || r.abs().to_bits() == ONE) && i == 0.0)
                                || (r == 0.0 && i.abs().to_bits() == ONE)
                        };
                        (finite_nonzero(zr, zi)
                            && finite_nonzero(br, bi)
                            && !(br.to_bits() == ONE && bi == 0.0)
                            && (zero_log_part(zr, zi) || zero_log_part(br, bi)))
                        .then_some([Bound::half_plus(16), Bound::half_plus(5)])
                    })
                    .hard(LogarithmHard::complex_base_logarithms),
                ),
            },
            Self {
                name: "asinh",
                real: Some(
                    real!([x] => Numeric::asinh(&x), |precision| Float::with_val(precision, x.asinh_ref()))
                        .bounded(Bound::half_plus(19), Bound::half_plus(8))
                        .hard(LogarithmHard::area_sines),
                ),
                complex: Some(
                    complex!([z] => Numeric::asinh(&z), |precision| Mpc::with_val(precision, z.asinh_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|_, component| {
                            (component == 1)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(CircularHard::complex_arcsines),
                ),
            },
            Self {
                name: "acosh",
                real: Some(
                    real!([x] => Numeric::acosh(&x), |precision| Float::with_val(precision, x.acosh_ref()))
                        .bounded(Bound::half_plus(17), Bound::half_plus(8))
                        .hard(LogarithmHard::area_sines),
                ),
                complex: Some(
                    complex!([z] => Numeric::acosh(&z), |precision| Mpc::with_val(precision, z.acosh_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|_, component| {
                            (component == 1)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(CircularHard::complex_arcsines),
                ),
            },
            reciprocal_inverse!(
                acsch,
                asinh_ref,
                Bound::half_plus(19),
                Bound::half_plus(8),
                1,
                LogarithmHard::area_sines,
                CircularHard::complex_arcsines
            ),
            reciprocal_inverse!(
                asech,
                acosh_ref,
                Bound::half_plus(16),
                Bound::half_plus(8),
                1,
                LogarithmHard::area_sines,
                CircularHard::complex_arcsines
            ),
            Self {
                name: "atanh",
                real: Some(
                    real!([x] => Numeric::atanh(&x), |precision| Float::with_val(precision, x.atanh_ref()))
                        .bounded(Bound::half_plus(29), Bound::half_plus(8))
                        .hard(CircularHard::arcsines),
                ),
                complex: Some(
                    complex!([z] => Numeric::atanh(&z), |precision| Mpc::with_val(precision, z.atanh_ref()))
                        .bounded(Bound::half_plus(18), Bound::half_plus(7))
                        .regional(|_, component| {
                            (component == 1)
                                .then_some([Bound::half_plus(20), Bound::half_plus(8)])
                        })
                        .hard(LogarithmHard::complex_area_tangents),
                ),
            },
            reciprocal_inverse!(
                acoth,
                atanh_ref,
                Bound::half_plus(29),
                Bound::half_plus(8),
                1,
                CircularHard::arcsines,
                LogarithmHard::complex_area_tangents
            ),
        ]
    }
}

/// $\ln(1 + z)$: exact sums at 2200 bits (spanning every binary64 operand),
/// using $\ln|1 + z| = \tfrac{1}{2}\ln(1 + 2x + x^2 + y^2)$ and $\arg(1 + z)$;
/// non-finite operands take $\ln(1 + z)$ directly.
fn ref_ln_1p(z: &Mpc, precision: u32) -> Mpc {
    let (x, y) = (
        Float::with_val(2200, z.real()),
        Float::with_val(2200, z.imag()),
    );
    if x.is_finite() && y.is_finite() {
        let shifted = Float::with_val(2200, &x + 1_u32);
        let difference = Float::with_val(2200, &x * &x)
            + Float::with_val(2200, &y * &y)
            + Float::with_val(2200, &x * 2_u32);
        let re = if y.is_zero() && x > -0.5 {
            Float::with_val(precision, x.ln_1p_ref())
        } else {
            Float::with_val(precision, difference.ln_1p_ref()) / 2_u32
        };
        let im = Float::with_val(precision, y.atan2_ref(&shifted));
        Mpc::with_val(precision, (re, im))
    } else {
        let shifted = Mpc::with_val(2200, z) + 1_u32;
        Mpc::with_val(precision, shifted.ln_ref())
    }
}

/// $\ln z / \ln b$ (complex `log`).
fn ref_base_logarithm(z: &Mpc, base: &Mpc, precision: u32) -> Mpc {
    let regular = |w: &Mpc| {
        w.real().is_finite()
            && w.imag().is_finite()
            && !(w.real().is_zero() && w.imag().is_zero())
    };
    let unit = base.real() == &1 && base.imag().is_zero();
    if !(regular(z) && regular(base)) || unit {
        let (first, second) = (
            Mpc::with_val(precision, z.ln_ref()),
            Mpc::with_val(precision, base.ln_ref()),
        );
        return Mpc::with_val(
            precision,
            AlgebraicReference::annex_quotient(
                AlgebraicReference::parts(&first),
                AlgebraicReference::parts(&second),
            ),
        );
    }
    let cancels = |wide: u32| {
        let (lambda, theta) = Mpc::with_val(wide, z.ln_ref()).into_real_imag();
        let (mu, phi) = Mpc::with_val(wide, base.ln_ref()).into_real_imag();
        let product = |x: &Float, y: &Float| Float::with_val(wide, x * y);
        [
            (product(&lambda, &mu), product(&theta, &phi)),
            (product(&theta, &mu), -product(&lambda, &phi)),
        ]
        .iter()
        .any(|(first, second)| {
            let sum = Float::with_val(wide, first + second);
            let size =
                Float::with_val(wide, first.abs_ref()) + Float::with_val(wide, second.abs_ref());
            sum.abs() < size >> (wide - precision)
        })
    };
    let wide = if cancels(precision + 64) {
        precision + 4400
    } else {
        precision + 64
    };
    let numerator = Mpc::with_val(wide, z.ln_ref());
    let denominator = Mpc::with_val(wide, base.ln_ref());
    let (re, im) = Mpc::with_val(precision, &numerator / &denominator).into_real_imag();
    let ((lambda, theta), (mu, phi)) = (
        AlgebraicReference::parts(&numerator),
        AlgebraicReference::parts(&denominator),
    );
    let signed = |value: Float, sign: f64| {
        if value.is_zero() {
            Float::with_val(precision, 0.0_f64.copysign(sign))
        } else {
            value
        }
    };
    let products = [lambda * mu, theta * phi, theta * mu, lambda * phi];
    Mpc::with_val(
        precision,
        (
            signed(re, products[0] + products[1]),
            signed(im, products[2] - products[3]),
        ),
    )
}

/// Mixed-bound magnitudes for complex `log`.
fn ref_base_logarithm_magnitude(operands: &[Mpc; 3], precision: u32) -> [Option<Float>; 2] {
    let [z, b, ..] = operands;
    let regular = |w: &Mpc| {
        w.real().is_finite()
            && w.imag().is_finite()
            && !(w.real().is_zero() && w.imag().is_zero())
    };
    if !(regular(z) && regular(b)) || (b.real() == &1 && b.imag().is_zero()) {
        return [None, None];
    }
    let wide = precision + 64;
    let (lambda, theta) = Mpc::with_val(wide, z.ln_ref()).into_real_imag();
    let (mu, phi) = Mpc::with_val(wide, b.ln_ref()).into_real_imag();
    let term = |x: &Float, y: &Float| Float::with_val(wide, x * y).abs();
    let norm = Float::with_val(wide, &mu * &mu) + Float::with_val(wide, &phi * &phi);
    let real = (term(&lambda, &mu) + term(&theta, &phi)) / &norm;
    let imaginary = (term(&theta, &mu) + term(&lambda, &phi)) / &norm;
    [
        Some(Float::with_val(precision, real)),
        Some(Float::with_val(precision, imaginary)),
    ]
}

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
