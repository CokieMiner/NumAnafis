//! Complex power, exponential, and hyperbolic references and magnitudes.
//!
//! The exponential of $-\infty + iy$ with infinite or NaN $y$, whose zero signs
//! Annex G leaves unspecified (G.6.3.1), is $+0 \pm i0$ with the sign of $y$,
//! keeping $e^{\bar z} = \overline{e^z}$. The hyperbolic references fix the
//! signs that Annex G leaves open as the kernels do, each function stating its
//! rule.

use rug::{Complex as Mpc, Float, float::Constant, ops::Pow};

use super::AlgebraicReference;

/// A reciprocal hyperbolic function.
#[derive(Clone, Copy, Debug)]
pub enum Reciprocal {
    /// $\coth z = 1/\tanh z$.
    Cotangent,
    /// $\operatorname{sech} z = 1/\cosh z$.
    Secant,
    /// $\operatorname{csch} z = 1/\sinh z$.
    Cosecant,
}

/// Complex exponential, hyperbolic, and power reference evaluations.
#[derive(Clone, Copy, Debug)]
pub struct ExponentialReference;

impl ExponentialReference {
    /// $z^w$ (complex `pow`), evaluated for $y \ge +0$ and conjugated with $w$
    /// otherwise.
    pub fn power(base: &Mpc, exponent: &Mpc, precision: u32) -> Mpc {
        let negative = base.imag().is_sign_negative();
        let flip = |x: &Float| {
            let value = Float::with_val(x.prec().max(64), x);
            if negative { -value } else { value }
        };
        let z = Mpc::with_val(base.prec().0.max(64), (base.real(), flip(base.imag())));
        let w = Mpc::with_val(
            exponent.prec().0.max(64),
            (exponent.real(), flip(exponent.imag())),
        );
        let value = upper_power(&z, &w, precision);
        if negative {
            Mpc::with_val(precision, value.conj_ref())
        } else {
            value
        }
    }

    /// $|z^w|$ for both components of complex `pow`, except on an axis with a real
    /// exponent, where the bound is relative.
    pub fn power_magnitude(operands: &[Mpc; 3], precision: u32) -> [Option<Float>; 2] {
        let [z, w, ..] = operands;
        if !(z.real().is_finite()
            && z.imag().is_finite()
            && w.real().is_finite()
            && w.imag().is_finite())
            || (z.real().is_zero() && z.imag().is_zero())
        {
            return [None, None];
        }
        if (z.real().is_zero() || z.imag().is_zero()) && w.imag().is_zero() {
            return [None, None];
        }
        let wide = precision + 64;
        let modulus = Float::with_val(wide, Mpc::with_val(wide, z.pow(w)).abs_ref());
        let size = Float::with_val(precision, modulus);
        [Some(size.clone()), Some(size)]
    }

    /// $e^z - 1$: for finite $z$, $(e^a - 1)\cos b - 2\sin^2(b/2)$ and $e^a\sin b$
    /// at 64 more bits (the zero $b$ itself for $b = \pm 0$, where MPFR's $e^a$
    /// may overflow); otherwise `exponential` with one subtracted from its real
    /// part.
    pub fn exponential_minus_one(z: &Mpc, precision: u32) -> Mpc {
        if z.real().is_finite() && z.imag().is_finite() {
            let wide = precision + 64;
            let (a, b) = (z.real(), z.imag());
            let half_sine = Float::with_val(wide, Float::with_val(wide, b / 2_u32).sin_ref());
            let versine = Float::with_val(wide, half_sine.square_ref()) * 2_u32;
            let cosine = Float::with_val(wide, b.cos_ref());
            let minus_one = Float::with_val(wide, a.exp_m1_ref());
            let imaginary = if b.is_zero() {
                Float::with_val(wide, b)
            } else {
                Float::with_val(wide, a.exp_ref()) * Float::with_val(wide, b.sin_ref())
            };
            Mpc::with_val(
                precision,
                (
                    Float::with_val(wide, Float::with_val(wide, &minus_one * &cosine) - &versine),
                    imaginary,
                ),
            )
        } else {
            let (re, im) = Self::exponential(z, precision).into_real_imag();
            Mpc::with_val(precision, (re - 1_u32, im))
        }
    }

    /// $S = |(e^a - 1)\cos b| + 2\sin^2(b/2)$ for the real part of complex `exp_m1`.
    pub fn exponential_minus_one_magnitude(
        operands: &[Mpc; 3],
        precision: u32,
    ) -> [Option<Float>; 2] {
        let [z, ..] = operands;
        let (a, b) = (z.real(), z.imag());
        if !(a.is_finite() && b.is_finite()) {
            return [None, None];
        }
        let wide = precision + 64;
        let half_sine = Float::with_val(wide, Float::with_val(wide, b / 2_u32).sin_ref());
        let mut first = Float::with_val(wide, a.exp_m1_ref()) * Float::with_val(wide, b.cos_ref());
        first.abs_mut();
        [
            Some(Float::with_val(
                precision,
                first + Float::with_val(wide, half_sine.square_ref()) * 2_u32,
            )),
            None,
        ]
    }

    /// $e^z$: MPC, except $+0\operatorname{cis} y$ for $z = -\infty + iy$.
    pub fn exponential(z: &Mpc, precision: u32) -> Mpc {
        let (re, im) = AlgebraicReference::parts(z);
        if z.real().is_finite() && z.imag().is_finite() && !z.imag().is_zero() {
            let wide = precision + 16;
            let modulus = Float::with_val(wide, z.real().exp_ref());
            let cosine = Float::with_val(wide, z.imag().cos_ref());
            let sine = Float::with_val(wide, z.imag().sin_ref());
            Mpc::with_val(
                precision,
                (
                    Float::with_val(wide, &modulus * &cosine),
                    Float::with_val(wide, &modulus * &sine),
                ),
            )
        } else if z.real().is_infinite() && re < 0.0 {
            if z.imag().is_finite() {
                let sign = |x: Float| 0.0_f64.copysign(x.to_f64());
                Mpc::with_val(
                    precision,
                    (
                        sign(Float::with_val(precision, z.imag().cos_ref())),
                        sign(Float::with_val(precision, z.imag().sin_ref())),
                    ),
                )
            } else {
                Mpc::with_val(precision, (0.0, 0.0_f64.copysign(im)))
            }
        } else {
            Mpc::with_val(precision, z.exp_ref())
        }
    }

    /// $\coth z$, $\operatorname{sech} z$, or $\operatorname{csch} z$.
    pub fn hyperbolic_reciprocal(z: &Mpc, function: Reciprocal, precision: u32) -> Mpc {
        let (re, im) = AlgebraicReference::parts(z);
        if im == 0.0 {
            let x = z.real();
            let value = match function {
                Reciprocal::Cotangent => Float::with_val(precision, x.coth_ref()),
                Reciprocal::Secant => Float::with_val(precision, x.sech_ref()),
                Reciprocal::Cosecant => Float::with_val(precision, x.csch_ref()),
            };
            let zero = if matches!(function, Reciprocal::Secant) && re.is_sign_negative() {
                im
            } else {
                -im
            };
            return Mpc::with_val(precision, (value, Float::with_val(precision, zero)));
        }
        if !matches!(function, Reciprocal::Cotangent) && re.is_infinite() && !im.is_finite() {
            let sine = 1.0_f64.copysign(im);
            let zeros = if matches!(function, Reciprocal::Secant) {
                (0.0, 0.0_f64.copysign(-re.signum() * sine))
            } else {
                (0.0_f64.copysign(re), 0.0_f64.copysign(-sine))
            };
            return Mpc::with_val(precision, zeros);
        }
        let base = match function {
            Reciprocal::Cotangent => Self::hyperbolic_tangent(z, precision),
            Reciprocal::Secant => Self::hyperbolic_cosine(z, precision),
            Reciprocal::Cosecant => Mpc::with_val(precision, z.sinh_ref()),
        };
        AlgebraicReference::reciprocal(&base, precision)
    }

    /// $\tanh z$ with the conventions of `tangent.md`.
    pub fn hyperbolic_tangent(z: &Mpc, precision: u32) -> Mpc {
        let (re, im) = AlgebraicReference::parts(z);
        if im == 0.0 {
            return Mpc::with_val(
                precision,
                (Float::with_val(precision, z.real().tanh_ref()), z.imag()),
            );
        }
        if re.is_infinite() || (re.abs() >= 400.0 && im.is_finite()) {
            let zero = if im.is_finite() {
                let double = Float::with_val(precision, z.imag() * 2_u32);
                if Float::with_val(precision, double.sin_ref()).is_sign_negative() {
                    -0.0
                } else {
                    0.0
                }
            } else {
                0.0_f64.copysign(im)
            };
            return Mpc::with_val(precision, (1.0_f64.copysign(re), zero));
        }
        if !(z.real().is_finite() && z.imag().is_finite()) {
            return Mpc::with_val(
                precision,
                if re == 0.0 {
                    (re, f64::NAN)
                } else {
                    (f64::NAN, f64::NAN)
                },
            );
        }
        Mpc::with_val(precision, z.tanh_ref())
    }

    /// $\cosh z$: MPC, except $+\infty + i\mathrm{NaN}$ for $z = \pm\infty \pm i\infty$.
    pub fn hyperbolic_cosine(z: &Mpc, precision: u32) -> Mpc {
        let (re, im) = AlgebraicReference::parts(z);
        if re.is_infinite() && im.is_infinite() {
            Mpc::with_val(precision, (f64::INFINITY, f64::NAN))
        } else {
            Mpc::with_val(precision, z.cosh_ref())
        }
    }
}

/// $z^w$ for $y \ge +0$ (`power`): the IEEE ones, the special values by
/// composition, and `axis_power` or `general_power`.
fn upper_power(base: &Mpc, exponent: &Mpc, precision: u32) -> Mpc {
    let ((x, y), (c, d)) = (
        AlgebraicReference::parts(base),
        AlgebraicReference::parts(exponent),
    );
    if (c == 0.0 && d == 0.0 && (x.is_nan() || y.is_nan()))
        || (x.to_bits() == 0x3ff0_0000_0000_0000 && y == 0.0 && (c.is_nan() || d.is_nan()))
    {
        return Mpc::with_val(precision, (1.0, 0.0));
    }
    if !(base.real().is_finite()
        && base.imag().is_finite()
        && exponent.real().is_finite()
        && exponent.imag().is_finite()
        && (x != 0.0 || y != 0.0))
    {
        let (lambda, theta) = AlgebraicReference::parts(&Mpc::with_val(precision, base.ln_ref()));
        let product = |left: f64, right: f64| {
            if (left == 0.0 && right.is_infinite()) || (right == 0.0 && left.is_infinite()) {
                left.signum() * right.signum() * 0.0
            } else {
                left * right
            }
        };
        let scaled = Mpc::with_val(
            precision,
            (
                product(c, lambda) - product(d, theta),
                product(c, theta) + product(d, lambda),
            ),
        );
        return ExponentialReference::exponential(&scaled, precision);
    }
    if (x == 0.0 || y == 0.0) && d == 0.0 {
        axis_power((x, y), exponent.real(), precision)
    } else {
        general_power(base, exponent, precision)
    }
}

/// $|z|^c(\cos \pi|c|q \pm i\sin \pi|c|q)$ on an axis with $\arg z = q\pi$.
fn axis_power((x, y): (f64, f64), exponent: &Float, precision: u32) -> Mpc {
    let wide = precision + 128;
    let turns = if x == 0.0 {
        0.5
    } else if x < 0.0 {
        1.0
    } else {
        0.0
    };
    let magnitude = Float::with_val(wide, x.abs().max(y));
    let modulus = Float::with_val(wide, (&magnitude).pow(exponent));
    let angle = Float::with_val(wide, Float::with_val(wide, exponent.abs_ref()) * turns);
    let cosine = Float::with_val(wide, angle.cos_pi_ref());
    let positive = Float::with_val(wide, angle.sin_pi_ref());
    let sine = if exponent.is_sign_negative() {
        -positive
    } else {
        positive
    };
    let times = |factor: &Float| {
        if factor.is_zero() {
            Float::with_val(precision, factor)
        } else {
            Float::with_val(precision, &modulus * factor)
        }
    };
    Mpc::with_val(precision, (times(&cosine), times(&sine)))
}

/// $z^w$ off the half-turn path at 128 more bits than the precision and the
/// exponent of $w$.
fn general_power(base: &Mpc, exponent: &Mpc, precision: u32) -> Mpc {
    let ((x, y), (c, d)) = (
        AlgebraicReference::parts(base),
        AlgebraicReference::parts(exponent),
    );
    let scale = exponent
        .real()
        .get_exp()
        .max(exponent.imag().get_exp())
        .unwrap_or(0)
        .max(0);
    let wide = precision + 128 + scale.unsigned_abs();
    let steep = y > x.abs();
    let (smaller, larger) = if steep { (x.abs(), y) } else { (y, x.abs()) };
    let ratio = Float::with_val(wide, Float::with_val(wide, smaller) / larger);
    let (quarter, arc) = if ratio > 0.4142 {
        let difference = Float::with_val(wide, Float::with_val(wide, larger) - smaller);
        let sum = Float::with_val(wide, Float::with_val(wide, larger) + smaller);
        (
            0.25,
            -Float::with_val(wide, Float::with_val(wide, difference / sum).atan_ref()),
        )
    } else {
        (0.0, Float::with_val(wide, ratio.atan_ref()))
    };
    let negative = x < 0.0;
    let turned = if negative && !steep {
        1.0
    } else if steep {
        0.5
    } else {
        0.0
    };
    let (turns, offset) = if steep == negative {
        (turned + quarter, arc)
    } else {
        (turned - quarter, -arc)
    };
    let lambda = Float::with_val(wide, Mpc::with_val(wide, base.ln_ref()).real());
    let pi = Float::with_val(wide, Constant::Pi);
    let theta = Float::with_val(wide, &pi * turns) + &offset;
    let (real_part, imaginary_part) = (
        Float::with_val(wide, exponent.real()),
        Float::with_val(wide, exponent.imag()),
    );
    let exponent_real = Float::with_val(wide, &real_part * &lambda)
        - Float::with_val(wide, &imaginary_part * &theta);
    if c == 0.0 && d == 0.0 {
        return Mpc::with_val(precision, (1.0, 0.0));
    }
    let half = Float::with_val(wide, Float::with_val(wide, &real_part * turns) % 2);
    let rest = Float::with_val(wide, &real_part * &offset)
        + Float::with_val(wide, &imaginary_part * &lambda);
    let (cosine_half, sine_half) = (
        Float::with_val(wide, half.cos_pi_ref()),
        Float::with_val(wide, half.sin_pi_ref()),
    );
    let (cosine_rest, sine_rest) = (
        Float::with_val(wide, rest.cos_ref()),
        Float::with_val(wide, rest.sin_ref()),
    );
    let cosine = Float::with_val(wide, &cosine_half * &cosine_rest)
        - Float::with_val(wide, &sine_half * &sine_rest);
    let sine = Float::with_val(wide, &sine_half * &cosine_rest)
        + Float::with_val(wide, &cosine_half * &sine_rest);
    let modulus = Float::with_val(wide, exponent_real.exp_ref());
    let times = |factor: &Float| {
        if factor.is_zero() {
            Float::with_val(precision, 0.0)
        } else {
            Float::with_val(precision, &modulus * factor)
        }
    };
    Mpc::with_val(precision, (times(&cosine), times(&sine)))
}
