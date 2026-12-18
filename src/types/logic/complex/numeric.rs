//! `Numeric` for exact complex values `Complex<Real>`.
//!
//! On the real axis (an exact zero imaginary part) each function evaluates the
//! `Real` function and keeps that value unless it is NaN for a non-NaN
//! argument. Otherwise the function applies its exact complex identities and
//! then evaluates the native kernel on the binary64 projection.
//!
//! A function real on the real axis and odd maps the imaginary axis into
//! itself, so an exact zero real part stays exact; an even one maps it into
//! the real axis, so the imaginary part stays exact zero.

use crate::{
    functions::{ComplexPolygammaFunction, ComplexZetaDerivFunction},
    traits::Numeric,
};

use super::{
    Complex, ComplexArithmetic, ComplexStorage, FloatMath, FloatType, IntMath, Number, Real,
    RealProjection,
};

/// Native evaluation of functions without exact cells: `odd`, `even`, or `general`.
macro_rules! analytic {
    ($parity:ident: $($name:ident),* $(,)?) => { $(
        fn $name(&self) -> Self {
            real_axis(self, Numeric::$name).unwrap_or_else(|| {
                native(self, Numeric::$name(&self.float_components()), Parity::$parity)
            })
        }
    )* };
}

/// Native evaluation with a continuous second argument.
macro_rules! analytic_binary {
    ($($name:ident),* $(,)?) => { $(
        fn $name(&self, other: &Self) -> Self {
            matches!(other.im, Real::Int(0))
                .then(|| real_axis(self, |value| Numeric::$name(value, &other.re)))
                .flatten()
                .unwrap_or_else(|| {
                    let result = Numeric::$name(&self.float_components(), &other.float_components());
                    native(self, result, Parity::General)
                })
        }
    )* };
}

/// Native evaluation with an integer index rounded exactly from `Re(index)`.
macro_rules! analytic_discrete {
    ($($name:ident),* $(,)?) => { $(
        fn $name(&self, index: &Self) -> Self {
            let Some(integer) = index.re.rounded_integer() else {
                return Self { re: Real::nan(), im: Real::nan() };
            };
            real_axis(self, |value| Numeric::$name(value, &Real::Int(integer))).unwrap_or_else(|| {
                let order = Complex { re: FloatMath::from_int(&integer), im: 0.0 };
                native(self, Numeric::$name(&self.float_components(), &order), Parity::General)
            })
        }
    )* };
}

/// Real-axis-only unary operations returning `(NaN, NaN)` off the real axis or on NaN,
/// preserving exact vs float tier on zero imaginary components.
macro_rules! real_only_unary {
    ($($name:ident),* $(,)?) => { $(
        fn $name(&self) -> Self {
            if !self.im.is_zero() {
                return Self { re: Real::nan(), im: Real::nan() };
            }
            let (result, im) = if matches!(self.im, Real::Int(0)) {
                (Numeric::$name(&self.re), Real::zero())
            } else {
                (
                    Real::from_float(Numeric::$name(&self.re.float_value())),
                    Real::from_float(0.0),
                )
            };
            if result.is_nan() {
                Self { re: Real::nan(), im: Real::nan() }
            } else {
                Self { re: result, im }
            }
        }
    )* };
}

/// Real-axis-only binary operations returning `(NaN, NaN)` off the real axis or on NaN,
/// preserving exact vs float tier on zero imaginary components.
macro_rules! real_only_binary {
    (promote: $($name:ident),* $(,)?) => { $(
        fn $name(&self, other: &Self) -> Self {
            if !self.im.is_zero() || !other.im.is_zero() {
                return Self { re: Real::nan(), im: Real::nan() };
            }
            let (result, im) = if matches!((&self.im, &other.im), (Real::Int(0), Real::Int(0))) {
                (Numeric::$name(&self.re, &other.re), Real::zero())
            } else {
                (
                    Real::from_float(Numeric::$name(&self.re.float_value(), &other.re.float_value())),
                    Real::from_float(0.0),
                )
            };
            if result.is_nan() {
                Self { re: Real::nan(), im: Real::nan() }
            } else {
                Self { re: result, im }
            }
        }
    )* };
    (select: $($name:ident),* $(,)?) => { $(
        fn $name(&self, other: &Self) -> Self {
            if !self.im.is_zero() || !other.im.is_zero() {
                return Self { re: Real::nan(), im: Real::nan() };
            }
            let result = Numeric::$name(&self.re, &other.re);
            if result.is_nan() {
                Self { re: Real::nan(), im: Real::nan() }
            } else {
                let im = if matches!((&self.im, &other.im), (Real::Int(0), Real::Int(0))) {
                    Real::zero()
                } else {
                    Real::from_float(0.0)
                };
                Self { re: result, im }
            }
        }
    )* };
}

impl Numeric for Complex {
    fn from_number(value: &Number) -> Option<Self> {
        Some(value.to_complex())
    }

    fn mul_add(&self, multiplier: &Self, addend: &Self) -> Self {
        ComplexArithmetic::mul_add_parts(
            (&self.re, &self.im),
            (&multiplier.re, &multiplier.im),
            (&addend.re, &addend.im),
        )
    }

    fn recip(&self) -> Self {
        real_axis(self, Numeric::recip)
            .or_else(|| Self::one().checked_div(self))
            .unwrap_or_else(|| {
                native(
                    self,
                    Numeric::recip(&self.float_components()),
                    Parity::General,
                )
            })
    }

    fn sqrt(&self) -> Self {
        if let (Real::Float(_), Real::Float(_)) = (&self.re, &self.im) {
            return native(
                self,
                Numeric::sqrt(&self.float_components()),
                Parity::General,
            );
        }
        if let (Real::Int(real), Real::Int(imaginary)) = (&self.re, &self.im)
            && *imaginary != 0
            && let Some((real_root, imaginary_root)) =
                IntMath::perfect_complex_sqrt(real, imaginary)
        {
            return Self {
                re: Real::from_int(real_root),
                im: Real::from_int(imaginary_root),
            };
        }
        if self.im.is_zero() {
            let root = self.re.abs().sqrt();
            return if self.re.is_negative() {
                let signed = if FloatMath::is_sign_negative(&self.im.float_value()) {
                    -root
                } else {
                    root
                };
                Self {
                    re: Real::zero(),
                    im: signed,
                }
            } else {
                Self {
                    re: root,
                    im: self.im.clone(),
                }
            };
        }
        half_angle_sqrt(self).unwrap_or_else(|| {
            native(
                self,
                Numeric::sqrt(&self.float_components()),
                Parity::General,
            )
        })
    }

    fn rsqrt(&self) -> Self {
        let root = self.sqrt();
        if root.re.is_exact()
            && root.im.is_exact()
            && let Some(reciprocal) = Self::one().checked_div(&root)
        {
            return reciprocal;
        }
        native(
            self,
            Numeric::rsqrt(&self.float_components()),
            Parity::General,
        )
    }

    /// Real arguments keep the real root, including negative ones.
    fn cbrt(&self) -> Self {
        if self.im.is_zero() {
            return Self {
                re: self.re.cbrt(),
                im: self.im.clone(),
            };
        }
        native(
            self,
            Numeric::cbrt(&self.float_components()),
            Parity::General,
        )
    }

    /// Exact integer powers stay exact; on the imaginary axis an odd power is
    /// imaginary and an even power is real.
    fn pow(&self, exponent: &Self) -> Self {
        let integral = match (&exponent.re, &exponent.im) {
            (Real::Int(value), Real::Int(0)) => Some(*value),
            (Real::Int(_) | Real::Rational(_) | Real::Float(_), _) => None,
        };
        if let Some(integer) = integral {
            if self.re.is_exact()
                && self.im.is_exact()
                && let Some(power) = ComplexArithmetic::exact_power(self, integer)
            {
                return power;
            }
            if let Some(power) = real_axis(self, |base| base.pow(&exponent.re)) {
                return power;
            }
        }
        let result = Numeric::pow(&self.float_components(), &exponent.float_components());
        let parity = match integral {
            Some(value) if value & 1 != 0 => Parity::Odd,
            Some(_) => Parity::Even,
            None => Parity::General,
        };
        native(self, result, parity)
    }

    fn abs(&self) -> Self {
        Self {
            re: self.modulus(),
            im: Real::zero(),
        }
    }

    /// Direction `z/|z|`; integer axes have an exact unit direction.
    fn signum(&self) -> Self {
        if self.re.is_zero() && self.im.is_zero() {
            return self.clone();
        }
        if let (Real::Int(real), Real::Int(imaginary)) = (&self.re, &self.im)
            && (*real == 0 || *imaginary == 0)
        {
            return Self {
                re: self.re.signum(),
                im: self.im.signum(),
            };
        }
        let result = Numeric::signum(&self.float_components());
        Self::from_native_components(
            result,
            [
                matches!(self.re, Real::Int(0)),
                matches!(self.im, Real::Int(0)),
            ],
        )
    }

    fn floor(&self) -> Self {
        Self {
            re: self.re.floor(),
            im: self.im.floor(),
        }
    }

    fn ceil(&self) -> Self {
        Self {
            re: self.re.ceil(),
            im: self.im.ceil(),
        }
    }

    fn round(&self) -> Self {
        Self {
            re: self.re.round(),
            im: self.im.round(),
        }
    }

    fn trunc(&self) -> Self {
        Self {
            re: self.re.trunc(),
            im: self.im.trunc(),
        }
    }

    fn fract(&self) -> Self {
        Self {
            re: self.re.fract(),
            im: self.im.fract(),
        }
    }

    fn re(&self) -> Self {
        Self {
            re: self.re.clone(),
            im: Real::zero(),
        }
    }

    fn im(&self) -> Self {
        Self {
            re: self.im.clone(),
            im: Real::zero(),
        }
    }

    fn conj(&self) -> Self {
        Self {
            re: self.re.clone(),
            im: -&self.im,
        }
    }

    real_only_unary!(heaviside);
    real_only_binary!(select: max, min);
    real_only_binary!(promote: modulo, rem);

    fn clamp(&self, min: &Self, max: &Self) -> Self {
        Numeric::min(&Numeric::max(self, min), max)
    }

    analytic!(General: exp, exp2, exp10, exp_m1, ln, log2, log10);

    /// A rational neighbour of -1 keeps its exact distance to the pole.
    fn ln_1p(&self) -> Self {
        if matches!(self.re, Real::Rational(_)) && Real::Float(self.re.float_value()).is_neg_one() {
            return (self + &Self::one()).ln();
        }
        real_axis(self, Numeric::ln_1p).unwrap_or_else(|| {
            native(
                self,
                Numeric::ln_1p(&self.float_components()),
                Parity::General,
            )
        })
    }

    analytic_binary!(
        hypot, log, atan2, beta, bessel_j, bessel_y, bessel_i, bessel_k, hermite
    );

    analytic!(Odd: sin, tan, cot, csc, sin_pi, atan, acot, acsc, sinh, tanh, coth, csch);
    analytic!(Odd: asinh, atanh, acoth, acsch, erf, erfi, dawson);
    analytic!(Even: cos, sec, cos_pi, sinc, cosh, sech);

    fn sin_cos(&self) -> (Self, Self) {
        if matches!(self.im, Real::Int(0)) {
            let (sine, cosine) = self.re.sin_cos();
            return (
                Self {
                    re: sine,
                    im: Real::zero(),
                },
                Self {
                    re: cosine,
                    im: Real::zero(),
                },
            );
        }
        let (sine, cosine) = Numeric::sin_cos(&self.float_components());
        (
            native(self, sine, Parity::Odd),
            native(self, cosine, Parity::Even),
        )
    }

    fn sinh_cosh(&self) -> (Self, Self) {
        if matches!(self.im, Real::Int(0)) {
            let (sine, cosine) = self.re.sinh_cosh();
            return (
                Self {
                    re: sine,
                    im: Real::zero(),
                },
                Self {
                    re: cosine,
                    im: Real::zero(),
                },
            );
        }
        let (sine, cosine) = Numeric::sinh_cosh(&self.float_components());
        (
            native(self, sine, Parity::Odd),
            native(self, cosine, Parity::Even),
        )
    }

    fn asin(&self) -> Self {
        real_axis(self, Numeric::asin)
            .or_else(|| branch_neighbour::<false>(self))
            .unwrap_or_else(|| native(self, Numeric::asin(&self.float_components()), Parity::Odd))
    }

    fn acos(&self) -> Self {
        real_axis(self, Numeric::acos)
            .or_else(|| branch_neighbour::<true>(self))
            .unwrap_or_else(|| {
                native(
                    self,
                    Numeric::acos(&self.float_components()),
                    Parity::General,
                )
            })
    }

    analytic!(General: asec, asech, erfc, erfcx, faddeeva);
    analytic!(General: gamma, lgamma, digamma, trigamma, tetragamma, zeta);
    analytic!(General: elliptic_k, elliptic_e);

    /// On `[-1, 1]` of the real axis `acosh(x) = i acos(x)`, and below `-1`
    /// `acosh(x) = acosh(-x) + i pi`; both keep the exact real argument.
    fn acosh(&self) -> Self {
        if let Some(value) = real_axis(self, Numeric::acosh) {
            return value;
        }
        if matches!(self.im, Real::Int(0)) && !self.re.is_nan() {
            return if self.re < Real::neg_one() {
                Self {
                    re: (-&self.re).acosh(),
                    im: Real::from_float(FloatMath::pi()),
                }
            } else {
                Self {
                    re: Real::zero(),
                    im: self.re.acos(),
                }
            };
        }
        native(
            self,
            Numeric::acosh(&self.float_components()),
            Parity::General,
        )
    }

    fn polygamma(&self, order: &Self) -> Self {
        let Some(integer) = order.re.rounded_integer() else {
            return Self {
                re: Real::nan(),
                im: Real::nan(),
            };
        };
        real_axis(self, |value| Numeric::polygamma(value, &Real::Int(integer))).unwrap_or_else(
            || {
                native(
                    self,
                    ComplexPolygammaFunction::polygamma_order(self.float_components(), integer),
                    Parity::General,
                )
            },
        )
    }

    fn zeta_deriv(&self, order: &Self) -> Self {
        let Some(integer) = order.re.rounded_integer() else {
            return Self {
                re: Real::nan(),
                im: Real::nan(),
            };
        };
        real_axis(self, |value| {
            Numeric::zeta_deriv(value, &Real::Int(integer))
        })
        .unwrap_or_else(|| {
            native(
                self,
                ComplexZetaDerivFunction::zeta_deriv_order(self.float_components(), integer),
                Parity::General,
            )
        })
    }

    analytic_discrete!(lambert_w);

    fn assoc_legendre(&self, degree: &Self, order: &Self) -> Self {
        if matches!((&degree.im, &order.im), (Real::Int(0), Real::Int(0)))
            && let Some(value) =
                real_axis(self, |value| value.assoc_legendre(&degree.re, &order.re))
        {
            return value;
        }
        let result = Numeric::assoc_legendre(
            &self.float_components(),
            &degree.float_components(),
            &order.float_components(),
        );
        native(self, result, Parity::General)
    }
}

/// Exact zero components implied on the imaginary axis by a function's parity.
#[derive(Clone, Copy)]
enum Parity {
    Odd,
    Even,
    General,
}

/// The `Real` value of `function` on the real axis, unless it is NaN for a
/// non-NaN argument.
fn real_axis(value: &Complex, function: impl FnOnce(&Real) -> Real) -> Option<Complex> {
    if !matches!(value.im, Real::Int(0)) {
        return None;
    }
    let result = function(&value.re);
    (!result.is_nan() || value.re.is_nan()).then(|| Complex {
        re: result,
        im: Real::zero(),
    })
}

/// Store a native result, keeping the exact zero that `parity` implies on the imaginary axis.
fn native(value: &Complex, result: Complex<FloatType>, parity: Parity) -> Complex {
    let imaginary_axis = matches!(value.re, Real::Int(0));
    Complex::from_native_components(
        result,
        [
            imaginary_axis && matches!(parity, Parity::Odd),
            imaginary_axis && matches!(parity, Parity::Even),
        ],
    )
}

/// Principal root of `a + bi` with `b != 0` from the half-angle identities
/// $t = \sqrt{(|z| + |a|)/2}$: $\sqrt{z} = t + ib/(2t)$ for $a \ge 0$ and
/// $\sqrt{z} = |b|/(2t) + i \operatorname{sgn}(b) t$ for $a < 0$.
/// Returns `None` when an exact step exceeds the backend capacity.
fn half_angle_sqrt(value: &Complex) -> Option<Complex> {
    let radius = value.modulus();
    let two = Real::from_int(2);
    if value.re.is_negative() {
        let magnitude = radius.checked_sub(&value.re)?.checked_div(&two)?.sqrt();
        let imaginary = if value.im.is_negative() {
            magnitude.checked_neg()?
        } else {
            magnitude
        };
        let real = value.im.checked_div(&two.checked_mul(&imaginary)?)?;
        Some(Complex {
            re: real,
            im: imaginary,
        })
    } else {
        let real = radius.checked_add(&value.re)?.checked_div(&two)?.sqrt();
        let imaginary = value.im.checked_div(&two.checked_mul(&real)?)?;
        Some(Complex {
            re: real,
            im: imaginary,
        })
    }
}

/// `asin` (or `acos` when `COSINE`) at a rational real part whose binary64
/// projection is `±1` and a zero imaginary part: the exact distance to the
/// branch point sets the result, which the projection would lose.
fn branch_neighbour<const COSINE: bool>(value: &Complex) -> Option<Complex> {
    let native_real = value.re.float_value();
    if !matches!(value.re, Real::Rational(_))
        || !Real::Float(native_real).abs().is_one()
        || !value.im.is_zero()
    {
        return None;
    }
    let native_imaginary = value.im.float_value();
    let outside = value.re > Real::one() || value.re < Real::neg_one();
    let root = value.re.unit_root();
    let below = FloatMath::is_sign_negative(&native_real);
    let quarter_turn = FloatMath::div(&FloatMath::pi(), &FloatMath::from_int(&2));
    let angle = match (outside, COSINE) {
        (true, true) if below => FloatMath::pi(),
        (true, true) => FloatMath::from_int(&0),
        (true, false) if below => FloatMath::neg(&quarter_turn),
        (true, false) => quarter_turn,
        (false, true) => Numeric::atan2(&root, &native_real),
        (false, false) => Numeric::atan2(&native_real, &root),
    };
    // The height has the sign of the imaginary zero, and acos negates it.
    let height = if outside {
        Numeric::asinh(&root)
    } else {
        Numeric::abs(&native_imaginary)
    };
    let negative = FloatMath::is_sign_negative(&native_imaginary) != COSINE;
    Some(Complex::from_native_components(
        Complex {
            re: angle,
            im: if negative {
                FloatMath::neg(&height)
            } else {
                height
            },
        },
        [false, !value.im.is_float()],
    ))
}
