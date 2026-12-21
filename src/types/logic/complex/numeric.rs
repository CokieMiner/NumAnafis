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
        if self.re.is_float() || self.im.is_float() {
            return native(
                self,
                Numeric::sqrt(&self.float_components()),
                Parity::General,
            );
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
        if self.re.is_rational() && Real::Float(self.re.float_value()).is_neg_one() {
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

    analytic!(Odd: sin, tan, cot, csc, sin_pi, atan, acot, sinh, tanh, coth, csch);
    analytic!(Odd: asinh, acsch, erf, erfi, dawson);
    analytic!(Even: cos, sec, cos_pi, sinc, cosh, sech);

    fn atanh(&self) -> Self {
        real_axis(self, Numeric::atanh)
            .or_else(|| hyperbolic_pole_neighbour::<false>(self))
            .unwrap_or_else(|| {
                native(self, Numeric::atanh(&self.float_components()), Parity::Odd)
            })
    }

    fn acoth(&self) -> Self {
        real_axis(self, Numeric::acoth)
            .or_else(|| hyperbolic_pole_neighbour::<true>(self))
            .unwrap_or_else(|| {
                native(self, Numeric::acoth(&self.float_components()), Parity::Odd)
            })
    }

    fn acsc(&self) -> Self {
        real_axis(self, Numeric::acsc)
            .or_else(|| branch_neighbour(self, BranchKind::Acsc))
            .unwrap_or_else(|| native(self, Numeric::acsc(&self.float_components()), Parity::Odd))
    }

    fn asec(&self) -> Self {
        real_axis(self, Numeric::asec)
            .or_else(|| branch_neighbour(self, BranchKind::Asec))
            .unwrap_or_else(|| {
                native(
                    self,
                    Numeric::asec(&self.float_components()),
                    Parity::General,
                )
            })
    }

    fn asech(&self) -> Self {
        real_axis(self, Numeric::asech)
            .or_else(|| branch_neighbour(self, BranchKind::Asech))
            .unwrap_or_else(|| {
                native(
                    self,
                    Numeric::asech(&self.float_components()),
                    Parity::General,
                )
            })
    }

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
            .or_else(|| branch_neighbour(self, BranchKind::Asin))
            .unwrap_or_else(|| native(self, Numeric::asin(&self.float_components()), Parity::Odd))
    }

    fn acos(&self) -> Self {
        real_axis(self, Numeric::acos)
            .or_else(|| branch_neighbour(self, BranchKind::Acos))
            .unwrap_or_else(|| {
                native(
                    self,
                    Numeric::acos(&self.float_components()),
                    Parity::General,
                )
            })
    }

    analytic!(General: erfc, erfcx, faddeeva);
    analytic!(General: gamma, lgamma, digamma, trigamma, tetragamma, zeta);
    analytic!(General: elliptic_k, elliptic_e);

    /// On `[-1, 1]` of the real axis `acosh(x) = i acos(x)`, and below `-1`
    /// `acosh(x) = acosh(-x) + i pi`; both keep the exact real argument.
    fn acosh(&self) -> Self {
        if let Some(value) = real_axis(self, Numeric::acosh)
            .or_else(|| branch_neighbour(self, BranchKind::Acosh))
        {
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

    fn lambert_w(&self, branch: &Self) -> Self {
        let Some(integer) = branch.re.rounded_integer() else {
            return Self {
                re: Real::nan(),
                im: Real::nan(),
            };
        };
        real_axis(self, |value| Numeric::lambert_w(value, &Real::Int(integer))).unwrap_or_else(
            || {
                let order = Complex {
                    re: FloatMath::from_int(&integer),
                    im: 0.0,
                };
                native(
                    self,
                    Numeric::lambert_w(&self.float_components(), &order),
                    Parity::General,
                )
            },
        )
    }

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
    if !radius.is_exact() {
        return None;
    }
    let two = Real::from_int(2);
    let (real, imaginary) = if value.re.is_negative() {
        let magnitude = radius.checked_sub(&value.re)?.checked_div(&two)?.sqrt();
        let imaginary = if value.im.is_negative() {
            magnitude.checked_neg()?
        } else {
            magnitude
        };
        let real = value.im.checked_div(&two.checked_mul(&imaginary)?)?;
        (real, imaginary)
    } else {
        let real = radius.checked_add(&value.re)?.checked_div(&two)?.sqrt();
        let imaginary = value.im.checked_div(&two.checked_mul(&real)?)?;
        (real, imaginary)
    };
    (real.is_exact() && imaginary.is_exact()).then_some(Complex {
        re: real,
        im: imaginary,
    })
}

/// Inverse circular/hyperbolic function with branch points at `±1`.
#[derive(Clone, Copy)]
enum BranchKind {
    Asin,
    Acos,
    Acsc,
    Asec,
    Acosh,
    Asech,
}

/// `atanh` (or `acoth` when `COTANGENT`) at a rational real part projecting to
/// `±1` and `|im| <= 1`: evaluates the exact algebraic identity
/// `0.5 * (ln num - ln den)` using the exact shifts `1 ± re`.
fn hyperbolic_pole_neighbour<const COTANGENT: bool>(value: &Complex) -> Option<Complex> {
    let native_real = value.re.float_value();
    if !value.re.is_rational() || !Real::Float(native_real).abs().is_one() {
        return None;
    }
    let im = value.im.float_value();
    if !im.is_finite() || Numeric::abs(&im) > FloatMath::from_int(&1) {
        return None;
    }
    let one = Real::one();
    let (num, den) = if COTANGENT {
        (
            Complex {
                re: (&value.re + &one).float_value(),
                im,
            },
            Complex {
                re: (&value.re - &one).float_value(),
                im,
            },
        )
    } else {
        (
            Complex {
                re: (&one + &value.re).float_value(),
                im,
            },
            Complex {
                re: (&one - &value.re).float_value(),
                im: FloatMath::neg(&im),
            },
        )
    };
    let ln_num = Numeric::ln(&num);
    let ln_den = Numeric::ln(&den);
    let half = FloatMath::div(&FloatMath::from_int(&1), &FloatMath::from_int(&2));
    let re = FloatMath::mul(&half, &FloatMath::sub(&ln_num.re, &ln_den.re));
    let im_mag = Numeric::abs(&FloatMath::mul(
        &half,
        &FloatMath::sub(&ln_num.im, &ln_den.im),
    ));
    let im_negative = FloatMath::is_sign_negative(&im) != COTANGENT;
    let im_out = if im_negative {
        FloatMath::neg(&im_mag)
    } else {
        im_mag
    };
    Some(Complex::from_native_components(
        Complex { re, im: im_out },
        [false, !value.im.is_float()],
    ))
}

/// Inverse circular and hyperbolic branch-point neighbours at a rational real
/// part projecting to `±1` and a zero imaginary part: evaluates the exact
/// identity through `unit_root`, matching the signed-zero conventions of the
/// native kernels.
fn branch_neighbour(value: &Complex, kind: BranchKind) -> Option<Complex> {
    let native_real = value.re.float_value();
    if !value.re.is_rational()
        || !Real::Float(native_real).abs().is_one()
        || !value.im.is_zero()
    {
        return None;
    }
    let reciprocal = matches!(
        kind,
        BranchKind::Acsc | BranchKind::Asec | BranchKind::Asech
    );
    let sine = matches!(kind, BranchKind::Asin | BranchKind::Acsc);
    let area = matches!(kind, BranchKind::Acosh | BranchKind::Asech);
    let negate_im = matches!(
        kind,
        BranchKind::Acos | BranchKind::Acsc | BranchKind::Asech
    );
    let native_imaginary = value.im.float_value();
    let on_cut = (value.re > Real::one() || value.re < Real::neg_one()) != reciprocal;
    let root = value.re.unit_root();
    let below = FloatMath::is_sign_negative(&native_real);
    let quarter_turn = FloatMath::div(&FloatMath::pi(), &FloatMath::from_int(&2));
    let angle = match (on_cut, sine) {
        (true, false) if below => FloatMath::pi(),
        (true, false) => FloatMath::from_int(&0),
        (true, true) if below => FloatMath::neg(&quarter_turn),
        (true, true) => quarter_turn,
        (false, false) => Numeric::atan2(&root, &native_real),
        (false, true) => Numeric::atan2(&native_real, &root),
    };
    let logarithm = if on_cut {
        Numeric::asinh(&root)
    } else {
        FloatMath::from_int(&0)
    };
    let negative = FloatMath::is_sign_negative(&native_imaginary) != negate_im;
    let (re, im_mag) = if area {
        (logarithm, angle)
    } else {
        (angle, logarithm)
    };
    let im = if negative {
        FloatMath::neg(&im_mag)
    } else {
        im_mag
    };
    let exact_zero = !value.im.is_float();
    Some(Complex::from_native_components(
        Complex { re, im },
        [area && exact_zero, exact_zero],
    ))
}
