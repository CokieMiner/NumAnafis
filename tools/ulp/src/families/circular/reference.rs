//! Complex circular references and magnitudes: `sin_pi`/`cos_pi`, `cos`,
//! `sinc`, and `atan2`.

use rug::{Complex as Mpc, Float, float::Constant};

use super::AlgebraicReference;

/// Complex circular reference evaluations and mixed-bound magnitudes.
#[derive(Clone, Copy, Debug)]
pub struct CircularReference;

impl CircularReference {
    /// $\sin(\pi z)$, or $\cos(\pi z)$ for `is_cosine`: for finite $a$ and non-NaN
    /// $b$, the products of MPFR's $\sin(\pi a)$ and $\cos(\pi a)$, exact zeros
    /// included, with $\cosh(\pi b)$ and $\sinh(\pi b)$ at 64 more bits, a zero
    /// factor giving a zero signed as the product also against an infinite one;
    /// otherwise the sine or `cosine` at $\pi z$.
    pub fn half_turns(z: &Mpc, is_cosine: bool, precision: u32) -> Mpc {
        let (a, b) = (z.real(), z.imag());
        if a.is_finite() && !b.is_nan() {
            let wide = precision + 64;
            let sine = Float::with_val(wide, a.sin_pi_ref());
            let cosine_a = Float::with_val(wide, a.cos_pi_ref());
            let angle = Float::with_val(wide, b * Float::with_val(wide, Constant::Pi));
            let hyperbolic_sine = Float::with_val(wide, angle.sinh_ref());
            let hyperbolic_cosine = Float::with_val(wide, angle.cosh_ref());
            let times = |x: &Float, y: &Float| {
                if x.is_zero() {
                    let negative = x.is_sign_negative() != y.is_sign_negative();
                    Float::with_val(wide, if negative { -0.0 } else { 0.0 })
                } else {
                    Float::with_val(wide, x * y)
                }
            };
            let components = if is_cosine {
                (
                    times(&cosine_a, &hyperbolic_cosine),
                    -times(&sine, &hyperbolic_sine),
                )
            } else {
                (
                    times(&sine, &hyperbolic_cosine),
                    times(&cosine_a, &hyperbolic_sine),
                )
            };
            Mpc::with_val(precision, components)
        } else {
            let turned = Mpc::with_val(
                precision + 64,
                z * Float::with_val(precision + 64, Constant::Pi),
            );
            if is_cosine {
                Self::cosine(&turned, precision)
            } else {
                Mpc::with_val(precision, turned.sin_ref())
            }
        }
    }

    /// $\cos z = \cosh(iz)$: MPC, except $+\infty + i\mathrm{NaN}$ when both
    /// components are infinite.
    pub fn cosine(z: &Mpc, precision: u32) -> Mpc {
        // Tested on the MPFR values: a scaled operand can be finite there.
        if z.real().is_infinite() && z.imag().is_infinite() {
            Mpc::with_val(precision, (f64::INFINITY, f64::NAN))
        } else {
            Mpc::with_val(precision, z.cos_ref())
        }
    }

    /// $\sin z/z$ (complex `sinc`): the real `sinc` on the real axis with a zero
    /// imaginary part of the sign of $-ab$; the Annex G quotient of MPC's $\sin z$
    /// by $z$ at infinite or NaN components; otherwise MPC's $\sin z$ at 64 more
    /// bits over the exact $z$.
    pub fn cardinal_sine(operand: &Mpc, precision: u32) -> Mpc {
        let (a, b) = AlgebraicReference::parts(operand);
        if b == 0.0 {
            let x = operand.real();
            let real = if x.is_zero() {
                Float::with_val(precision, 1)
            } else if x.is_infinite() {
                Float::with_val(precision, 0)
            } else {
                Float::with_val(precision, x.sin_ref()) / x
            };
            let zero = f64::from_bits((a.to_bits() ^ b.to_bits() ^ (1 << 63)) & (1 << 63));
            return Mpc::with_val(precision, (real, zero));
        }
        if !(operand.real().is_finite() && operand.imag().is_finite()) {
            let sine = Mpc::with_val(precision, operand.sin_ref());
            return Mpc::with_val(
                precision,
                AlgebraicReference::annex_quotient(AlgebraicReference::parts(&sine), (a, b)),
            );
        }
        let zero = f64::from_bits((a.to_bits() ^ b.to_bits() ^ (1 << 63)) & (1 << 63));
        // The imaginary part cancels to |z|^2/3 of its terms near zero.
        let exponent = operand
            .real()
            .get_exp()
            .max(operand.imag().get_exp())
            .unwrap_or(0);
        let wide = precision + 64 + 2 * u32::try_from(-exponent).unwrap_or(0);
        if b.abs() < 700.0 {
            let sine = Mpc::with_val(wide, operand.sin_ref());
            let quotient = Mpc::with_val(precision, &sine / operand);
            return if a == 0.0 {
                Mpc::with_val(precision, (quotient.real(), zero))
            } else {
                quotient
            };
        }
        // sinh|b| = cosh|b| = e^|b|/2 within e^-1400: each component is a bracket
        // times e^(|b| - ln 2)/|z|^2, formed through logarithms beyond MPFR's
        // exponent range.
        let (x, y) = (
            operand.real(),
            Float::with_val(wide, operand.imag().abs_ref()),
        );
        let norm = Float::with_val(wide, x * x) + Float::with_val(wide, &y * &y);
        let (rising, falling) = (
            Float::with_val(wide, x.sin_ref()),
            Float::with_val(wide, x.cos_ref()),
        );
        let real = Float::with_val(
            wide,
            Float::with_val(wide, x * &rising) + Float::with_val(wide, &y * &falling),
        );
        let opposite = Float::with_val(
            wide,
            Float::with_val(wide, &y * &rising) - Float::with_val(wide, x * &falling),
        );
        let scale = Float::with_val(
            wide,
            y - Float::with_val(wide, 2_u32).ln() - Float::with_val(wide, norm.ln_ref()),
        );
        let part = |bracket: &Float| {
            if bracket.is_zero() {
                Float::with_val(wide, 0)
            } else {
                let size =
                    Float::with_val(wide, Float::with_val(wide, bracket.abs_ref()).ln() + &scale)
                        .exp();
                if bracket.is_sign_negative() {
                    -size
                } else {
                    size
                }
            }
        };
        // Im = -sign(b) (|b| sin a - a cos a) e^|b|/(2|z|^2).
        let imaginary = if opposite.is_zero() {
            Float::with_val(wide, zero)
        } else {
            let value = part(&opposite);
            if b < 0.0 { value } else { -value }
        };
        Mpc::with_val(precision, (part(&real), imaginary))
    }

    /// Mixed-bound magnitudes for complex `sinc` outside the unit disk: the terms
    /// of $\bar z\sin z/|z|^2$, `None` inside the disk or on the real axis.
    pub fn cardinal_sine_magnitude(operands: &[Mpc; 3], precision: u32) -> [Option<Float>; 2] {
        let [z, ..] = operands;
        let (a, b) = (z.real(), z.imag());
        if !(a.is_finite() && b.is_finite()) || b.is_zero() {
            return [None, None];
        }
        // The kernels' disk: RN(a^2) + RN(b^2) <= 1 in binary64.
        let (along, across) = (a.to_f64(), b.to_f64());
        let (first, second) = (along * along, across * across);
        if first + second <= 1.0 {
            return [None, None];
        }
        let wide = precision + 64;
        let squares = Float::with_val(wide, a * a) + Float::with_val(wide, b * b);
        let (sine, cosine_a) = (
            Float::with_val(wide, a.sin_ref()),
            Float::with_val(wide, a.cos_ref()),
        );
        let (growth, spread) = (
            Float::with_val(wide, b.sinh_ref()),
            Float::with_val(wide, b.cosh_ref()),
        );
        let term = |x: &Float, y: &Float, w: &Float| {
            Float::with_val(wide, Float::with_val(wide, x * y) * w).abs()
        };
        let real = (term(a, &sine, &spread) + term(b, &cosine_a, &growth)) / &squares;
        let imaginary = (term(a, &cosine_a, &growth) + term(b, &sine, &spread)) / &squares;
        [
            Some(Float::with_val(precision, real)),
            Some(Float::with_val(precision, imaginary)),
        ]
    }

    /// $-i\operatorname{Log}((x + iy)/\sqrt{x^2 + y^2})$ (complex `atan2`).
    pub fn bearing(ordinate: &Mpc, abscissa: &Mpc, precision: u32) -> Mpc {
        let ((c, d), (a, b)) = (
            AlgebraicReference::parts(ordinate),
            AlgebraicReference::parts(abscissa),
        );
        if b == 0.0 && d == 0.0 {
            let angle = Float::with_val(precision, ordinate.real().atan2_ref(abscissa.real()));
            let zero = 0.0_f64.copysign(a).mul_add(d, -(0.0_f64.copysign(c) * b));
            return Mpc::with_val(precision, (angle, zero));
        }
        if !(ordinate.real().is_finite()
            && ordinate.imag().is_finite()
            && abscissa.real().is_finite()
            && abscissa.imag().is_finite())
        {
            return Mpc::with_val(precision, (f64::NAN, f64::NAN));
        }
        // Products of binary64 values lie on the grid 2^-2148 below 2^2048.
        let exact = 4400;
        let turned = Mpc::with_val(exact, (-ordinate.imag(), ordinate.real()));
        let sum = Mpc::with_val(exact, abscissa + &turned);
        let difference = Mpc::with_val(exact, abscissa - &turned);
        let zero = |z: &Mpc| z.real().is_zero() && z.imag().is_zero();
        if zero(&sum) || zero(&difference) {
            let infinity = if zero(&sum) {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
            return Mpc::with_val(precision, (f64::NAN, infinity));
        }
        let wide = precision + 64;
        let norm = |z: &Mpc| Float::with_val(exact, z.norm_ref());
        let (first, second) = (norm(&sum), norm(&difference));
        let gap = Float::with_val(exact, &second - &first);
        let imaginary = if gap.is_zero() {
            let zeros = (a == 0.0 || d == 0.0) && (b == 0.0 || c == 0.0);
            Float::with_val(
                wide,
                if zeros {
                    0.0_f64.copysign(a).mul_add(d, -(0.0_f64.copysign(c) * b))
                } else {
                    0.0
                },
            )
        } else {
            let least = if gap.is_sign_negative() {
                &second
            } else {
                &first
            };
            let ratio = Float::with_val(wide, Float::with_val(exact, gap.abs_ref()) / least);
            let quarter = Float::with_val(wide, ratio.ln_1p_ref()) / 4_u32;
            if gap.is_sign_negative() {
                -quarter
            } else {
                quarter
            }
        };
        let conjugate = Mpc::with_val(exact, difference.conj_ref());
        let (along, mut across) = Mpc::with_val(exact, &sum * &conjugate).into_real_imag();
        if across.is_zero() {
            across = Float::with_val(exact, 0);
        }
        let half = Float::with_val(wide, across.atan2_ref(&along)) / 2_u32;
        let pi = Float::with_val(wide, Constant::Pi);
        let other = if half > 0 {
            Float::with_val(wide, &half - &pi)
        } else {
            Float::with_val(wide, &half + &pi)
        };
        let mut square = Mpc::with_val(exact, &sum * &difference);
        if square.imag().is_zero() {
            square = Mpc::with_val(exact, (square.real(), 0));
        }
        let root = Mpc::with_val(wide + 64, square.sqrt_ref());
        let direct = Float::with_val(wide, Mpc::with_val(wide + 64, &sum / &root).arg_ref());
        let distance = |value: &Float| {
            let apart = Float::with_val(wide, value - &direct).abs();
            let turn = Float::with_val(wide, Constant::Pi) * 2_u32;
            let wrapped = Float::with_val(wide, &turn - &apart);
            if apart < wrapped { apart } else { wrapped }
        };
        let nearer = if distance(&other) < distance(&half) {
            other
        } else {
            half
        };
        let real = if nearer.is_zero() {
            Float::with_val(wide, 0)
        } else {
            nearer
        };
        Mpc::with_val(precision, (real, imaginary))
    }
}
