//! Arb references and mixed-bound magnitudes for the gamma, log-gamma,
//! polygamma, and beta functions (`beta.md`, `complex_gamma.md`,
//! `complex_polygamma.md`, `complex_beta.md`).

use core::f64::consts::PI;

use rug::{Complex as Mpc, Float, float::Constant};

use super::{Ball, Disc};

/// A complex function of the gamma / polygamma family evaluated through Arb.
#[derive(Clone, Copy, Debug)]
pub enum ComplexEulerian {
    /// $\Gamma(z)$.
    Gamma,
    /// The principal $\ln\Gamma(z)$.
    LogGamma,
    /// $\psi(z)$.
    Digamma,
    /// $\psi'(z)$.
    Trigamma,
    /// $\psi''(z)$.
    Tetragamma,
}

impl ComplexEulerian {
    /// $\Gamma$, $\ln\Gamma$, or $\psi^{(m)}$ at `z` with the conventions of
    /// `complex_gamma.md` and `complex_polygamma.md`: the real kernels on the
    /// axis, the stated limits at infinite components, Arb elsewhere,
    /// evaluated at $|y|$ and conjugated.
    pub fn reference(self, z: &Mpc, precision: u32) -> Mpc {
        let (re, im) = (z.real().to_f64(), z.imag().to_f64());
        if re.is_nan() || im.is_nan() {
            return Mpc::with_val(precision, (f64::NAN, f64::NAN));
        }
        let flip = |value: f64| if im.is_sign_negative() { -value } else { value };
        let y = im.abs();
        if y == 0.0 {
            return self.axis(re, im, precision);
        }
        if re.is_infinite() || y.is_infinite() {
            let (first, second) = match self {
                Self::Gamma if re == f64::INFINITY => (f64::NAN, f64::NAN),
                Self::Gamma => (0.0, 0.0),
                Self::LogGamma => (
                    if re == f64::INFINITY {
                        re
                    } else {
                        f64::NEG_INFINITY
                    },
                    if re == f64::NEG_INFINITY && y.is_finite() {
                        re
                    } else {
                        f64::INFINITY
                    },
                ),
                _ if re == f64::NEG_INFINITY => (f64::NAN, f64::NAN),
                Self::Digamma => {
                    let (first, second) = Mpc::with_val(precision, (re, y)).ln().into_real_imag();
                    return Mpc::with_val(
                        precision,
                        (
                            first,
                            if im.is_sign_negative() {
                                -second
                            } else {
                                second
                            },
                        ),
                    );
                }
                Self::Trigamma => (0.0_f64.copysign(re), -0.0),
                Self::Tetragamma => (
                    if re.is_infinite() { -0.0 } else { 0.0 },
                    0.0_f64.copysign(re),
                ),
            };
            return Mpc::with_val(precision, (first, flip(second)));
        }
        let operand = Disc::of(re, y);
        let (first, second) =
            Disc::converge(precision, |working| self.arb(re, y, &operand, working));
        Mpc::with_val(
            precision,
            (
                first,
                if im.is_sign_negative() {
                    -second
                } else {
                    second
                },
            ),
        )
    }

    /// The mixed magnitudes of the complex gamma family off the real axis:
    /// $|\Gamma(z)|$; $|\ln\Gamma(z)| + |z|(1 + |\ln|z||) + 1$; and for
    /// $\psi^{(m)}$ the magnitudes of the terms of the recurrence and the
    /// reflection (`complex_polygamma.md`).
    pub fn magnitude(self, operands: &[Mpc; 3], precision: u32) -> [Option<Float>; 2] {
        let [z, ..] = operands;
        let (re, im) = (z.real().to_f64(), z.imag().to_f64());
        if !(re.is_finite() && im.is_finite()) || im == 0.0 {
            return [None, None];
        }
        let y = im.abs();
        let point = Disc::of(re, y);
        let value = Ball::converge(precision, 64, |working| match self {
            Self::Gamma => self.arb(re, y, &point, working).abs(working),
            Self::LogGamma => {
                let size = self.arb(re, y, &point, working).abs(working);
                let modulus = point.abs(working);
                let logarithm = Float::with_val(64, re.hypot(y)).ln().abs().to_f64();
                size.add(&modulus.mul(&Ball::of(1.0 + logarithm), working), working)
                    .add(&Ball::of(1.0), working)
            }
            Self::Digamma => polygamma_magnitude(0, re, y, working),
            Self::Trigamma => polygamma_magnitude(1, re, y, working),
            Self::Tetragamma => polygamma_magnitude(2, re, y, working),
        });
        let half_line = re.to_bits() == 0.5_f64.to_bits();
        [
            (!(half_line && matches!(self, Self::Trigamma))).then(|| value.clone()),
            (!(half_line && matches!(self, Self::Tetragamma))).then_some(value),
        ]
    }

    /// Complex $B(a, b) = \Gamma(a)\Gamma(b)/\Gamma(a + b)$ with the conventions
    /// of `beta.md` on the real axes and `complex_beta.md` off them: Arb's
    /// $\Gamma(a)\Gamma(b)\operatorname{rgamma}(a + b)$.
    pub fn beta(a: &Mpc, b: &Mpc, precision: u32) -> Mpc {
        let (a_re, a_im) = (a.real().to_f64(), a.imag().to_f64());
        let (b_re, b_im) = (b.real().to_f64(), b.imag().to_f64());
        let nan = Mpc::with_val(precision, (f64::NAN, f64::NAN));
        let values = [a_re, a_im, b_re, b_im];
        if values.iter().any(|value| value.is_nan()) {
            return nan;
        }
        if a_im == 0.0 && b_im == 0.0 {
            return Mpc::with_val(
                precision,
                (RealEulerian::beta(a_re, b_re, precision), a_im + b_im),
            );
        }
        if values.iter().any(|value| value.is_infinite()) {
            return nan;
        }
        let real_pole = |re: f64, im: f64| im == 0.0 && re <= 0.0 && re.fract() == 0.0;
        if real_pole(a_re, a_im) || real_pole(b_re, b_im) {
            return nan;
        }
        let (first, second) = (Disc::of(a_re, a_im), Disc::of(b_re, b_im));
        let parts = Disc::converge(precision, |working| {
            first
                .gamma(working)
                .mul(&second.gamma(working), working)
                .mul(&first.add(&second, working).rgamma(working), working)
        });
        Mpc::with_val(precision, parts)
    }

    /// $S = |B(a, b)|$ off the real axes.
    pub fn beta_magnitude(operands: &[Mpc; 3], precision: u32) -> [Option<Float>; 2] {
        let [a, b, _] = operands;
        if a.imag().is_zero() && b.imag().is_zero() {
            return [None, None];
        }
        let value = Self::beta(a, b, precision);
        let size = Float::with_val(precision, value.abs_ref());
        [Some(size.clone()), Some(size)]
    }

    /// The real axis: the real references, with $\pi\lfloor x\rfloor$ as the
    /// imaginary part of $\ln\Gamma$ for $x < 0$, the imaginary zero of the
    /// sign of `im`, and NaN at the poles of $\Gamma$.
    fn axis(self, re: f64, im: f64, precision: u32) -> Mpc {
        let real = match self {
            Self::Gamma => Float::with_val(precision, Float::with_val(precision, re).gamma_ref()),
            Self::LogGamma => {
                let mut value = Float::with_val(precision, re);
                let _sign = value.ln_abs_gamma_mut();
                value
            }
            Self::Digamma => {
                Float::with_val(precision, Float::with_val(precision, re).digamma_ref())
            }
            Self::Trigamma => RealEulerian::Trigamma.reference(re, precision),
            Self::Tetragamma => RealEulerian::Tetragamma.reference(re, precision),
        };
        let pole = re <= 0.0 && re.fract() == 0.0;
        if real.is_nan() || (pole && matches!(self, Self::Gamma) && re != 0.0) {
            return Mpc::with_val(precision, (f64::NAN, f64::NAN));
        }
        let angle = if matches!(self, Self::LogGamma) && re < 0.0 {
            Float::with_val(precision, Constant::Pi) * re.floor()
        } else {
            Float::with_val(precision, 0.0)
        };
        let imaginary = if im.is_sign_negative() { -angle } else { angle };
        Mpc::with_val(precision, (real, imaginary))
    }

    /// The Arb ball of $\Gamma$, $\ln\Gamma$, or $\psi^{(m)}$ at `working` bits.
    /// Orders $1$ and $2$ reflect $\operatorname{Re} z < 1/2$ to $1 - z$ so
    /// FLINT's Hurwitz zeta never runs an unbounded negative recurrence.
    fn arb(self, re: f64, y: f64, operand: &Disc, working: i64) -> Disc {
        match self {
            Self::Gamma => operand.gamma(working),
            Self::LogGamma => operand.lgamma(working),
            Self::Digamma => operand.polygamma(0, working),
            Self::Trigamma | Self::Tetragamma => {
                let order = if matches!(self, Self::Trigamma) { 1 } else { 2 };
                if re >= 0.5 {
                    let value = operand.polygamma(order, working);
                    if re.to_bits() != 0.5_f64.to_bits() {
                        return value;
                    }
                    // On the half-line the small component is half the exact
                    // reflection term. Use exp(-2πy) to avoid losing it in Arb.
                    let pi = Ball::pi(working);
                    let q = pi.mul(&Ball::of(-y), working).scale(1).exp(working);
                    let sum = q.add_u64(1, working);
                    let inv = sum.inv(working);
                    let base = pi
                        .sqr(working)
                        .mul(&q, working)
                        .mul(&inv.sqr(working), working);
                    return if order == 1 {
                        Disc::from_balls(&base.scale(1), &value.imag())
                    } else {
                        let small = base
                            .mul(&pi, working)
                            .mul(&inv, working)
                            .mul(&q.neg().add_u64(1, working), working)
                            .scale(2);
                        Disc::from_balls(&value.real(), &small)
                    };
                }
                let reflected = Disc::of(1.0, 0.0)
                    .add(&operand.neg(), working)
                    .polygamma(order, working);
                let head = if order == 1 {
                    reflected.neg()
                } else {
                    reflected
                };
                if y >= 1000.0 {
                    return head;
                }
                let reduced = Disc::of(re.fract(), y);
                let pi = Ball::pi(working);
                let pi_sq = pi.sqr(working);
                let inv_sin_sq = reduced.sin_pi(working).pow_i64(-2, working);
                if order == 1 {
                    head.add(&inv_sin_sq.mul_ball(&pi_sq, working), working)
                } else {
                    let two_pi_cubed = pi_sq.mul(&pi, working).scale(1);
                    let term = inv_sin_sq
                        .mul(&reduced.cot_pi(working), working)
                        .mul_ball(&two_pi_cubed, working);
                    head.add(&term.neg(), working)
                }
            }
        }
    }
}

/// A real polygamma or beta function evaluated through Arb.
#[derive(Clone, Copy, Debug)]
pub enum RealEulerian {
    /// $\psi'(x)$.
    Trigamma,
    /// $\psi''(x)$.
    Tetragamma,
}

impl RealEulerian {
    /// The value at binary64 operand `x`, rounded to `precision` bits.
    pub fn reference(self, x: f64, precision: u32) -> Float {
        if x.is_nan() {
            return Float::with_val(precision, f64::NAN);
        }
        if x == 0.0 {
            let value = match self {
                Self::Trigamma => f64::INFINITY,
                Self::Tetragamma => -1.0 / x,
            };
            return Float::with_val(precision, value);
        }
        if x.is_infinite() {
            let limit = match self {
                Self::Trigamma if x > 0.0 => 0.0,
                Self::Tetragamma if x > 0.0 => -0.0,
                Self::Trigamma | Self::Tetragamma => f64::NAN,
            };
            return Float::with_val(precision, limit);
        }
        if x < 0.0 && x.fract() == 0.0 {
            let value = match self {
                Self::Trigamma => f64::INFINITY,
                Self::Tetragamma => f64::NAN,
            };
            return Float::with_val(precision, value);
        }
        let complex = match self {
            Self::Trigamma => ComplexEulerian::Trigamma,
            Self::Tetragamma => ComplexEulerian::Tetragamma,
        };
        let point = Disc::of(x, 0.0);
        Ball::converge(precision, precision, |working| {
            complex.arb(x, 0.0, &point, working).real()
        })
    }

    /// Real $B(a, b)$ with the conventions of `beta.md`.
    pub fn beta(a: f64, b: f64, precision: u32) -> Float {
        let value = |v: f64| Float::with_val(precision, v);
        if a.is_nan() || b.is_nan() {
            return value(f64::NAN);
        }
        let (p, q) = if a <= b { (a, b) } else { (b, a) };
        let integer = |x: f64| x.fract() == 0.0;
        if p == f64::NEG_INFINITY || q == f64::INFINITY {
            return value(if p.is_infinite() {
                f64::NAN
            } else if p > 0.0 {
                0.0
            } else if p == 0.0 {
                f64::INFINITY.copysign(p)
            } else if integer(p) {
                f64::NAN
            } else if ((-p).floor() / 2.0).fract() == 0.0 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            });
        }
        if p == 0.0 || q == 0.0 {
            let (zero, other) = if p == 0.0 { (p, q) } else { (q, p) };
            return value(if other <= 0.0 && integer(other) {
                f64::NAN
            } else {
                f64::INFINITY.copysign(zero)
            });
        }
        if p < 0.0 && integer(p) {
            if q > 0.0 && integer(q) && q <= -p {
                let (neg_p, pos_q, one) = (Ball::of(-p), Ball::of(q), Ball::of(1.0));
                let magnitude = Ball::converge(precision, precision, |working| {
                    let rest = neg_p.add(&pos_q.neg(), working).add(&one, working);
                    let total = neg_p.add(&one, working);
                    pos_q
                        .lgamma(working)
                        .add(&rest.lgamma(working), working)
                        .add(&total.lgamma(working).neg(), working)
                        .exp(working)
                });
                return if (q / 2.0).fract() == 0.0 {
                    magnitude
                } else {
                    -magnitude
                };
            }
            return value(f64::NAN);
        }
        if q < 0.0 && integer(q) {
            return value(f64::NAN);
        }
        let (first, second) = (Disc::of(a, 0.0), Disc::of(b, 0.0));
        Ball::converge(precision, precision, |working| {
            first
                .gamma(working)
                .mul(&second.gamma(working), working)
                .mul(&first.add(&second, working).rgamma(working), working)
                .real()
        })
    }
}

/// The magnitude $S_{m}$ of `complex_polygamma.md` at $x + iy$, $y > 0$: for
/// $x \ge 1/2$, $|\psi^{(m)}(w)| + m!\sum_{k < n}|z + k|^{-m - 1}$ with
/// $w = z + n$, $n = \max(0, \lceil 10 - x\rceil)$; for $x < 1/2$,
/// $S_{m}(1 - x + iy) + |T_{m}(z)|$.
fn polygamma_magnitude(order: u8, x: f64, y: f64, working: i64) -> Ball {
    let factorial = if order == 2 { 2.0 } else { 1.0 };
    if x < 0.5 {
        let rest = polygamma_magnitude(order, 1.0 - x, y, working);
        let point = Disc::of(x, y);
        let scale = Disc::of(
            match order {
                0 => PI,
                1 => PI * PI,
                _ => 2.0 * PI * PI * PI,
            },
            0.0,
        );
        let term = if order == 0 {
            point.cot_pi(working).mul(&scale, working)
        } else {
            let base = point.sin_pi(working).pow_i64(-2, working);
            let combined = if order > 1 {
                base.mul(&point.cot_pi(working), working)
            } else {
                base
            };
            combined.mul(&scale, working)
        };
        return rest.add(&term.abs(working), working);
    }
    let count = (10.0 - x).ceil().max(0.0);
    let mut total = Ball::new();
    for k in (0..10).map(f64::from).take_while(|k| *k < count) {
        let power = Disc::of(x + k, y).abs(working).inv(working);
        let mut term = Ball::of(factorial);
        for _ in 0..=order {
            term = term.mul(&power, working);
        }
        total = total.add(&term, working);
    }
    let shifted = Disc::of(x + count, y)
        .polygamma(order, working)
        .abs(working);
    total.add(&shifted, working)
}
