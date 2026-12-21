//! Arb references and mixed-bound magnitudes for the error functions, Dawson's
//! integral, and the Faddeeva function (`complex_error.md`).

use rug::{Complex as Mpc, Float};

use super::{Ball, Disc};

/// A complex error-family function evaluated through Arb.
#[derive(Clone, Copy, Debug)]
pub enum ComplexError {
    /// $\operatorname{erf} z$.
    Error,
    /// $\operatorname{erfc} z$.
    Complement,
    /// $e^{z^2}\operatorname{erfc} z$.
    ScaledComplement,
    /// $\operatorname{erfi} z$.
    Imaginary,
    /// $\tfrac{\sqrt\pi}{2}e^{-z^2}\operatorname{erfi} z$.
    Dawson,
    /// $w(z) = e^{-z^2}\operatorname{erfc}(-iz)$.
    Faddeeva,
}

impl ComplexError {
    /// The value at `z`, rounded to `precision` bits per component, with the
    /// special-value conventions of `complex_error.md`.
    pub fn reference(self, z: &Mpc, precision: u32) -> Mpc {
        let (re, im) = (z.real().to_f64(), z.imag().to_f64());
        match self {
            Self::Error => BaseError::Error.reference(re, im, precision),
            Self::Complement => BaseError::Complement.reference(re, im, precision),
            Self::Dawson => BaseError::Dawson.reference(re, im, precision),
            Self::Faddeeva => BaseError::Faddeeva.reference(re, im, precision),
            Self::ScaledComplement => BaseError::Faddeeva.reference(-im, re, precision),
            Self::Imaginary => {
                let (first, second) = BaseError::Error
                    .reference(-im, re, precision)
                    .into_real_imag();
                Mpc::with_val(precision, (second, -first))
            }
        }
    }

    /// The magnitudes $S$ of the components with a mixed bound
    /// (`complex_error.md`), `None` for the relative components.
    pub fn magnitude(self, operands: &[Mpc; 3], precision: u32) -> [Option<Float>; 2] {
        let [z, ..] = operands;
        let (re, im) = (z.real().to_f64(), z.imag().to_f64());
        match self {
            Self::Error => BaseError::Error.magnitude(re, im, precision),
            Self::Complement => BaseError::Complement.magnitude(re, im, precision),
            Self::Dawson => BaseError::Dawson.magnitude(re, im, precision),
            Self::Faddeeva => BaseError::Faddeeva.magnitude(re, im, precision),
            Self::ScaledComplement => BaseError::Faddeeva.magnitude(-im, re, precision),
            Self::Imaginary => {
                let [first, second] = BaseError::Error.magnitude(-im, re, precision);
                [second, first]
            }
        }
    }
}

/// The four base functions (`ScaledComplement` and `Imaginary` reduce to these
/// by rotating $z \mapsto iz$).
#[derive(Clone, Copy, Debug)]
enum BaseError {
    Error,
    Complement,
    Dawson,
    Faddeeva,
}

impl BaseError {
    fn reference(self, re: f64, im: f64, precision: u32) -> Mpc {
        if re.is_nan() || im.is_nan() {
            return Mpc::with_val(precision, (f64::NAN, f64::NAN));
        }
        if let Some(special) = self.special(re, im, precision) {
            return special;
        }
        let operand = Disc::of(re, im);
        let (real, imaginary) = Disc::converge(precision, |working| match self {
            Self::Error => operand.erf(working),
            Self::Complement => operand.erfc(working),
            Self::Dawson => operand
                .erfi(working)
                .mul(&operand.sqr(working).neg().exp(working), working)
                .mul_ball(&Ball::sqrt_pi(working).scale(-1), working),
            Self::Faddeeva => operand
                .div_i()
                .erfc(working)
                .mul(&operand.sqr(working).neg().exp(working), working),
        });
        let first = if matches!(self, Self::Dawson) && re == 0.0 {
            Float::with_val(precision, re)
        } else {
            real
        };
        Mpc::with_val(precision, (first, imaginary))
    }

    /// The special values on the axes and at infinite components
    /// (`complex_error.md`).
    fn special(self, x: f64, y: f64, precision: u32) -> Option<Mpc> {
        let zero = |sign: f64| 0.0_f64.copysign(sign);
        match self {
            Self::Faddeeva if x == 0.0 => Some(Mpc::with_val(
                precision,
                (RealError::ScaledComplement.reference(y, precision), x),
            )),
            Self::Dawson if y == 0.0 => Some(Mpc::with_val(
                precision,
                (RealError::Dawson.reference(x, precision), y),
            )),
            Self::Dawson if x == 0.0 && y.is_infinite() => Some(Mpc::with_val(precision, (x, y))),
            Self::Error if y == 0.0 => Some(Mpc::with_val(
                precision,
                (
                    Float::with_val(precision, Float::with_val(precision, x).erf_ref()),
                    y,
                ),
            )),
            Self::Error if x == 0.0 => Some(Mpc::with_val(
                precision,
                (x, RealError::Imaginary.reference(y, precision)),
            )),
            Self::Complement if y == 0.0 => Some(Mpc::with_val(
                precision,
                (
                    Float::with_val(precision, Float::with_val(precision, x).erfc_ref()),
                    -y,
                ),
            )),
            Self::Complement if x == 0.0 => Some(Mpc::with_val(
                precision,
                (1.0, -RealError::Imaginary.reference(y, precision)),
            )),
            _ if x.is_infinite() || y.is_infinite() => {
                let parts = match self {
                    Self::Faddeeva if y >= 0.0 => (0.0, zero(x)),
                    Self::Faddeeva if y.is_finite() => (-0.0, zero(x)),
                    Self::Dawson if y.is_finite() => (zero(x), zero(-y)),
                    Self::Error if y.is_finite() => (1.0_f64.copysign(x), zero(y)),
                    Self::Complement if y.is_finite() => {
                        (if x > 0.0 { 0.0 } else { 2.0 }, zero(-y))
                    }
                    Self::Error | Self::Complement | Self::Dawson | Self::Faddeeva => {
                        (f64::NAN, f64::NAN)
                    }
                };
                Some(Mpc::with_val(precision, parts))
            }
            Self::Error | Self::Complement | Self::Dawson | Self::Faddeeva => None,
        }
    }

    fn magnitude(self, re: f64, im: f64, precision: u32) -> [Option<Float>; 2] {
        if !(re.is_finite() && im.is_finite()) {
            return [None, None];
        }
        let (a, b) = (re.abs(), im.abs());
        match self {
            Self::Faddeeva if re == 0.0 || im >= 0.0 => return [None, None],
            Self::Dawson if im == 0.0 => return [None, None],
            Self::Dawson if b <= 0.5 => {
                return if (0.25..=1.25).contains(&a) {
                    [None, Some(Float::with_val(precision, b))]
                } else {
                    [None, None]
                };
            }
            Self::Error | Self::Complement if re == 0.0 || im == 0.0 => return [None, None],
            Self::Error | Self::Complement | Self::Dawson | Self::Faddeeva => {}
        }
        let check_first = !(matches!(self, Self::Dawson) && re == 0.0);
        Ball::converge_pair(precision, 64, check_first, |working| {
            self.mixed_pair(re, a, b, working)
        })
    }

    /// The pair $(S_{\mathrm{re}}, S_{\mathrm{im}})$ at `working` bits for a
    /// finite off-axis operand in a mixed-bound region (`complex_error.md`).
    fn mixed_pair(self, x: f64, a: f64, b: f64, working: i64) -> (Ball, Ball) {
        let (along, across) = (Ball::of(a), Ball::of(b));
        let z = Disc::of(a, b);
        let exponential = z.sqr(working).neg().exp(working);
        let (exp_re, exp_im) = exponential.parts_abs();
        let modulus = exponential.abs(working);
        match self {
            Self::Faddeeva => {
                let (w_re, w_im) = z
                    .div_i()
                    .erfc(working)
                    .mul(&exponential, working)
                    .parts_abs();
                let allow = allowance(&along, &across, &modulus, &Ball::of(2.0), working);
                (
                    exp_re.scale(1).add(&w_re, working).add(&allow, working),
                    exp_im.scale(1).add(&w_im, working).add(&allow, working),
                )
            }
            Self::Dawson => {
                let half_root = Ball::sqrt_pi(working).scale(-1);
                let (w_re, w_im) = z
                    .div_i()
                    .erfc(working)
                    .mul(&exponential, working)
                    .parts_abs();
                let allow = allowance(&along, &across, &modulus, &Ball::of(1.0), working);
                (
                    half_root.mul(&w_im.add(&exp_im, working).add(&allow, working), working),
                    half_root.mul(&w_re.add(&exp_re, working).add(&allow, working), working),
                )
            }
            Self::Error if a < 0.5 => {
                let root_pi = Ball::sqrt_pi(working);
                let kappa = root_pi.inv(working).scale(1);
                let mirror = Disc::of(b, a);
                let (alpha, beta) = mirror
                    .erfi(working)
                    .mul(&mirror.sqr(working).neg().exp(working), working)
                    .mul_ball(&root_pi.scale(-1), working)
                    .parts_abs();
                let sum = alpha.add(&beta, working);
                let allow = allowance(&along, &across, &modulus, &sum, working);
                let real = beta
                    .mul(&exp_re, working)
                    .add(&alpha.mul(&exp_im, working), working)
                    .add(&allow, working);
                let imaginary = alpha
                    .mul(&exp_re, working)
                    .add(&beta.mul(&exp_im, working), working)
                    .add(&allow, working);
                (kappa.mul(&real, working), kappa.mul(&imaginary, working))
            }
            Self::Error | Self::Complement => {
                let mirror = Disc::of(b, a);
                let (w_re, w_im) = mirror
                    .div_i()
                    .erfc(working)
                    .mul(&mirror.sqr(working).neg().exp(working), working)
                    .parts_abs();
                let sum = w_re.add(&w_im, working);
                let allow = allowance(&along, &across, &modulus, &sum, working);
                let base_real = exp_re
                    .mul(&w_re, working)
                    .add(&exp_im.mul(&w_im, working), working)
                    .add(&allow, working);
                let extra: u64 = match self {
                    Self::Error => 1,
                    Self::Complement if x < 0.0 => 2,
                    Self::Complement | Self::Dawson | Self::Faddeeva => 0,
                };
                let real = if extra == 0 {
                    base_real
                } else {
                    base_real.add_u64(extra, working)
                };
                let imaginary = exp_im
                    .mul(&w_re, working)
                    .add(&exp_re.mul(&w_im, working), working)
                    .add(&allow, working);
                (real, imaginary)
            }
        }
    }
}

/// $2^{-25}\min(1, 2ab)|E|\cdot c$ for the allowance $A(c)$ of `complex_error.md`.
fn allowance(a: &Ball, b: &Ball, modulus: &Ball, scale: &Ball, working: i64) -> Ball {
    let phase = a.mul(b, working).scale(1);
    Ball::of(1.0)
        .min(&phase, working)
        .mul(modulus, working)
        .mul(scale, working)
        .scale(-25)
}

/// A real error-family function evaluated through Arb.
#[derive(Clone, Copy, Debug)]
pub enum RealError {
    /// $e^{x^2}\operatorname{erfc} x$.
    ScaledComplement,
    /// $\operatorname{erfi} x$.
    Imaginary,
    /// $D(x) = \tfrac{\sqrt\pi}{2}e^{-x^2}\operatorname{erfi} x$.
    Dawson,
}

impl RealError {
    /// The value at binary64 operand `x`, rounded to `precision` bits.
    pub fn reference(self, x: f64, precision: u32) -> Float {
        if x.is_nan() {
            return Float::with_val(precision, f64::NAN);
        }
        if x == 0.0 {
            let value = match self {
                Self::ScaledComplement => 1.0,
                Self::Imaginary | Self::Dawson => x,
            };
            return Float::with_val(precision, value);
        }
        if x.is_infinite() {
            let limit = match self {
                Self::ScaledComplement if x > 0.0 => 0.0,
                Self::ScaledComplement => f64::INFINITY,
                Self::Imaginary => x,
                Self::Dawson => 0.0_f64.copysign(x),
            };
            return Float::with_val(precision, limit);
        }
        let operand = Ball::of(x);
        Ball::converge(precision, precision, |working| match self {
            Self::ScaledComplement => operand
                .erfc(working)
                .mul(&operand.sqr(working).exp(working), working),
            Self::Imaginary => operand.erfi(working),
            Self::Dawson => operand
                .erfi(working)
                .mul(&operand.sqr(working).neg().exp(working), working)
                .mul(&Ball::sqrt_pi(working).scale(-1), working),
        })
    }
}
