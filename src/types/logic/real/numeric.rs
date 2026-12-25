//! `Numeric` for `Real`: exact identities first, then the binary64 kernel.
//!
//! Each function returns an exact integer or rational when an implemented
//! identity gives one; otherwise it evaluates the native kernel on the
//! binary64 projection. Rational neighbours of a singular point keep the exact
//! distance to it, which the projection would lose.

use core::{cmp::Ordering, num::NonZeroU64};

use crate::{
    functions::{LambertFunction, PolygammaFunction, ZetaDerivFunction},
    traits::Numeric,
};

use super::{
    IntMath, IntType, Number, RationalConstruction, RationalMath, RationalType, Real,
    RealArithmetic, RealProjection,
};

/// Native evaluation of functions without exact cells.
macro_rules! native {
    ($($name:ident),* $(,)?) => { $(
        fn $name(&self) -> Self {
            Self::Float(Numeric::$name(&self.float_value()))
        }
    )* };
}

/// Native evaluation with one exact value at an exact argument.
macro_rules! exact_at {
    ($($name:ident: $argument:pat => $identity:expr),* $(,)?) => { $(
        fn $name(&self) -> Self {
            if let Self::Int($argument) = self {
                return $identity;
            }
            Self::Float(Numeric::$name(&self.float_value()))
        }
    )* };
}

/// Native evaluation with a continuous second argument.
macro_rules! native_binary {
    ($($name:ident),* $(,)?) => { $(
        fn $name(&self, other: &Self) -> Self {
            Self::Float(Numeric::$name(&self.float_value(), &other.float_value()))
        }
    )* };
}

impl Numeric for Real {
    fn from_number(value: &Number) -> Option<Self> {
        value.is_real().then(|| value.components().0.clone())
    }

    fn mul_add(&self, multiplier: &Self, addend: &Self) -> Self {
        RealArithmetic::mul_add(self, multiplier, addend)
    }

    fn recip(&self) -> Self {
        Self::one()
            .checked_div(self)
            .unwrap_or_else(|| Self::Float(Numeric::recip(&self.float_value())))
    }

    fn sqrt(&self) -> Self {
        Self::exact_root(self).unwrap_or_else(|| Self::Float(Numeric::sqrt(&self.float_value())))
    }

    fn rsqrt(&self) -> Self {
        Self::exact_root(self)
            .and_then(|root| Self::one().checked_div(&root))
            .unwrap_or_else(|| Self::Float(Numeric::rsqrt(&self.float_value())))
    }

    fn cbrt(&self) -> Self {
        let root = match self {
            Self::Int(integer) => IntMath::perfect_cube(integer).map(Self::Int),
            Self::Rational(rational) => {
                RationalMath::perfect_cube(rational).map(Self::from_rational)
            }
            Self::Float(_) => None,
        };
        root.unwrap_or_else(|| Self::Float(Numeric::cbrt(&self.float_value())))
    }

    /// Exact integer and rational norms stay exact when their root is.
    fn hypot(&self, other: &Self) -> Self {
        if other.is_zero() && !other.is_float() {
            return self.abs();
        }
        if self.is_zero() && !self.is_float() {
            return other.abs();
        }
        let exact = match (self, other) {
            (Self::Int(left), Self::Int(right)) => {
                IntMath::perfect_hypot(left, right).map(Self::from_int)
            }
            (Self::Float(_), _) | (_, Self::Float(_)) => None,
            (Self::Int(_) | Self::Rational(_), Self::Int(_) | Self::Rational(_)) => self
                .checked_mul(self)
                .zip(other.checked_mul(other))
                .and_then(|(left, right)| left.checked_add(&right))
                .and_then(|norm| Self::exact_root(&norm)),
        };
        exact.unwrap_or_else(|| {
            Self::Float(Numeric::hypot(&self.float_value(), &other.float_value()))
        })
    }

    fn pow(&self, exponent: &Self) -> Self {
        if let Self::Int(integer) = exponent
            && self.is_exact()
            && let Some(power) = RealArithmetic::exact_power(self, *integer)
        {
            return power;
        }
        Self::Float(Numeric::pow(&self.float_value(), &exponent.float_value()))
    }

    fn abs(&self) -> Self {
        match self {
            Self::Int(integer) => integer
                .checked_abs()
                .map_or_else(|| Self::Float(Numeric::abs(&self.float_value())), Self::Int),
            Self::Rational(rational) if self.is_negative() => {
                rational.numer().checked_abs().map_or_else(
                    || Self::Float(Numeric::abs(&self.float_value())),
                    // Absolute value preserves gcd(|numer|, denom) = 1.
                    |numer| {
                        Self::from_rational(RationalType::from_reduced(
                            numer,
                            rational.positive_denominator(),
                        ))
                    },
                )
            }
            Self::Rational(_) => self.clone(),
            Self::Float(native) => Self::Float(Numeric::abs(native)),
        }
    }

    fn signum(&self) -> Self {
        match self {
            Self::Float(native) => Self::Float(Numeric::signum(native)),
            Self::Int(_) | Self::Rational(_) if self.is_zero() => Self::zero(),
            Self::Int(_) | Self::Rational(_) if self.is_negative() => Self::neg_one(),
            Self::Int(_) | Self::Rational(_) => Self::one(),
        }
    }

    fn floor(&self) -> Self {
        match self {
            Self::Int(_) => self.clone(),
            Self::Rational(rational) => Self::Int(rational.floor().to_integer()),
            Self::Float(native) => Self::Float(Numeric::floor(native)),
        }
    }

    fn ceil(&self) -> Self {
        match self {
            Self::Int(_) => self.clone(),
            Self::Rational(rational) => Self::Int(rational.ceil().to_integer()),
            Self::Float(native) => Self::Float(Numeric::ceil(native)),
        }
    }

    fn round(&self) -> Self {
        match self {
            Self::Int(_) => self.clone(),
            Self::Rational(rational) => Self::Int(rational.round().to_integer()),
            Self::Float(native) => Self::Float(Numeric::round(native)),
        }
    }

    fn trunc(&self) -> Self {
        match self {
            Self::Int(_) => self.clone(),
            Self::Rational(rational) => Self::Int(rational.trunc().to_integer()),
            Self::Float(native) => Self::Float(Numeric::trunc(native)),
        }
    }

    fn fract(&self) -> Self {
        match self {
            Self::Int(_) => Self::zero(),
            Self::Rational(rational) => Self::from_rational(rational.fract()),
            Self::Float(native) => Self::Float(Numeric::fract(native)),
        }
    }

    fn re(&self) -> Self {
        self.clone()
    }

    fn im(&self) -> Self {
        Self::zero()
    }

    fn conj(&self) -> Self {
        self.clone()
    }

    fn heaviside(&self) -> Self {
        match self {
            Self::Float(native) => Self::Float(Numeric::heaviside(native)),
            Self::Int(_) | Self::Rational(_) if self.is_zero() => Self::from_rational(
                RationalType::from_reduced(1, NonZeroU64::MIN.saturating_add(1)),
            ),
            Self::Int(_) | Self::Rational(_) if self.is_negative() => Self::zero(),
            Self::Int(_) | Self::Rational(_) => Self::one(),
        }
    }

    fn max(&self, other: &Self) -> Self {
        if let (Self::Float(left), Self::Float(right)) = (self, other) {
            return Self::Float(Numeric::max(left, right));
        }
        match self.partial_cmp(other) {
            Some(Ordering::Less) => other.clone(),
            Some(Ordering::Greater) => self.clone(),
            Some(Ordering::Equal) => {
                if matches!(self, Self::Float(float) if float.is_sign_negative()) {
                    other.clone()
                } else {
                    self.clone()
                }
            }
            None => Self::nan(),
        }
    }

    fn min(&self, other: &Self) -> Self {
        if let (Self::Float(left), Self::Float(right)) = (self, other) {
            return Self::Float(Numeric::min(left, right));
        }
        match self.partial_cmp(other) {
            Some(Ordering::Greater) => other.clone(),
            Some(Ordering::Less) => self.clone(),
            Some(Ordering::Equal) => {
                if matches!(other, Self::Float(float) if float.is_sign_negative()) {
                    other.clone()
                } else {
                    self.clone()
                }
            }
            None => Self::nan(),
        }
    }

    fn clamp(&self, min: &Self, max: &Self) -> Self {
        Numeric::min(&Numeric::max(self, min), max)
    }

    fn modulo(&self, other: &Self) -> Self {
        if other.is_zero() && !other.is_float() {
            return Self::nan();
        }
        if let (Self::Int(left), Self::Int(right)) = (self, other) {
            // Local proof of the divisor: the guard above is opaque to LLVM.
            if *right == 0 {
                return Self::nan();
            }
            if *right == -1 {
                return Self::zero();
            }
            let remainder = left.wrapping_rem(*right);
            return Self::Int(if remainder == 0 || (remainder < 0) == (*right < 0) {
                remainder
            } else {
                remainder + *right
            });
        }
        if self.is_exact()
            && other.is_exact()
            && let Some(quotient) = self.checked_div(other)
            && let Some(product) = other.checked_mul(&quotient.floor())
            && let Some(remainder) = self.checked_sub(&product)
        {
            return remainder;
        }
        Self::Float(Numeric::modulo(&self.float_value(), &other.float_value()))
    }

    fn rem(&self, other: &Self) -> Self {
        if other.is_zero() && !other.is_float() {
            return Self::nan();
        }
        if let (Self::Int(left), Self::Int(right)) = (self, other) {
            return left.checked_rem(*right).map_or_else(Self::zero, Self::Int);
        }
        if self.is_exact()
            && other.is_exact()
            && let Some(quotient) = self.checked_div(other)
            && let Some(product) = other.checked_mul(&quotient.trunc())
            && let Some(remainder) = self.checked_sub(&product)
        {
            return remainder;
        }
        Self::Float(Numeric::rem(&self.float_value(), &other.float_value()))
    }

    exact_at!(
        exp: 0 => Self::one(),
        exp_m1: 0 => Self::zero(),
        ln: 1 => Self::zero(),
        sin: 0 => Self::zero(),
        cos: 0 => Self::one(),
        tan: 0 => Self::zero(),
        sec: 0 => Self::one(),
        sinc: 0 => Self::one(),
        atan: 0 => Self::zero(),
        sinh: 0 => Self::zero(),
        cosh: 0 => Self::one(),
        tanh: 0 => Self::zero(),
        sech: 0 => Self::one(),
        asinh: 0 => Self::zero(),
        erf: 0 => Self::zero(),
        erfc: 0 => Self::one(),
        erfcx: 0 => Self::one(),
        erfi: 0 => Self::zero(),
        dawson: 0 => Self::zero(),
        faddeeva: 0 => Self::one(),
    );

    native!(
        cot, csc, acot, coth, csch, acsch, digamma, trigamma, tetragamma, elliptic_k, elliptic_e
    );

    fn exp2(&self) -> Self {
        if let Self::Int(exponent) = self
            && let Some(power) = RealArithmetic::exact_power(&Self::Int(2), *exponent)
        {
            return power;
        }
        Self::Float(Numeric::exp2(&self.float_value()))
    }

    fn exp10(&self) -> Self {
        if let Self::Int(exponent) = self
            && let Some(power) = RealArithmetic::exact_power(&Self::Int(10), *exponent)
        {
            return power;
        }
        Self::Float(Numeric::exp10(&self.float_value()))
    }

    /// Exact for positive integer powers of two.
    fn log2(&self) -> Self {
        if let Self::Int(integer) = self
            && *integer > 0
            && integer.count_ones() == 1
        {
            return Self::Int(i64::from(integer.trailing_zeros()));
        }
        Self::Float(Numeric::log2(&self.float_value()))
    }

    /// Exact for positive integer powers of ten.
    fn log10(&self) -> Self {
        if let Self::Int(integer) = self
            && let Some(exponent) = Self::integer_log(*integer, 10)
        {
            return Self::Int(exponent);
        }
        Self::Float(Numeric::log10(&self.float_value()))
    }

    fn ln_1p(&self) -> Self {
        let native = self.float_value();
        if !self.is_float() {
            if self.is_zero() {
                return Self::zero();
            }
            if Self::Float(native).is_neg_one() && !self.is_neg_one() {
                // The exact shift distinguishes rational neighbours from the pole.
                return (self + &Self::one()).ln();
            }
        }
        Self::Float(Numeric::ln_1p(&native))
    }

    /// Exact when a positive integer is an integer power of an integer base.
    fn log(&self, base: &Self) -> Self {
        if let (Self::Int(value), Self::Int(radix)) = (self, base)
            && let Some(exponent) = Self::integer_log(*value, *radix)
        {
            return Self::Int(exponent);
        }
        Self::Float(Numeric::log(&self.float_value(), &base.float_value()))
    }

    fn sin_cos(&self) -> (Self, Self) {
        if matches!(self, Self::Int(0)) {
            return (Self::zero(), Self::one());
        }
        let (sine, cosine) = Numeric::sin_cos(&self.float_value());
        (Self::Float(sine), Self::Float(cosine))
    }

    /// Exact at the rational cells of Niven's theorem: integers, halves, and sixths.
    fn sin_pi(&self) -> Self {
        let exact = match Self::half_turn_cell(self) {
            Some((0 | 1, 1)) => Some(Self::zero()),
            Some((1, 2)) => Some(Self::one()),
            Some((3, 2)) => Some(Self::neg_one()),
            Some((1 | 5, 6)) => Some(Self::from_rational(RationalType::from_reduced(
                1,
                NonZeroU64::MIN.saturating_add(1),
            ))),
            Some((7 | 11, 6)) => Some(Self::from_rational(RationalType::from_reduced(
                -1,
                NonZeroU64::MIN.saturating_add(1),
            ))),
            Some(_) | None => None,
        };
        exact.unwrap_or_else(|| Self::Float(Numeric::sin_pi(&self.float_value())))
    }

    /// Exact at the rational cells of Niven's theorem: integers, halves, and thirds.
    fn cos_pi(&self) -> Self {
        let exact = match Self::half_turn_cell(self) {
            Some((0, 1)) => Some(Self::one()),
            Some((1, 1)) => Some(Self::neg_one()),
            Some((1 | 3, 2)) => Some(Self::zero()),
            Some((1 | 5, 3)) => Some(Self::from_rational(RationalType::from_reduced(
                1,
                NonZeroU64::MIN.saturating_add(1),
            ))),
            Some((2 | 4, 3)) => Some(Self::from_rational(RationalType::from_reduced(
                -1,
                NonZeroU64::MIN.saturating_add(1),
            ))),
            Some(_) | None => None,
        };
        exact.unwrap_or_else(|| Self::Float(Numeric::cos_pi(&self.float_value())))
    }

    fn asin(&self) -> Self {
        if matches!(self, Self::Int(0)) {
            return Self::zero();
        }
        let native = self.float_value();
        if self.is_rational() && Self::Float(native).abs().is_one() {
            if self > &Self::one() || self < &Self::neg_one() {
                return Self::nan();
            }
            return Self::Float(Numeric::atan2(&native, &self.unit_root()));
        }
        Self::Float(Numeric::asin(&native))
    }

    fn acos(&self) -> Self {
        let native = self.float_value();
        if self.is_rational() && Self::Float(native).abs().is_one() {
            if self > &Self::one() || self < &Self::neg_one() {
                return Self::nan();
            }
            return Self::Float(Numeric::atan2(&self.unit_root(), &native));
        }
        if matches!(self, Self::Int(1)) {
            return Self::zero();
        }
        Self::Float(Numeric::acos(&native))
    }

    fn atan2(&self, x: &Self) -> Self {
        Self::Float(Numeric::atan2(&self.float_value(), &x.float_value()))
    }

    fn sinh_cosh(&self) -> (Self, Self) {
        if matches!(self, Self::Int(0)) {
            return (Self::zero(), Self::one());
        }
        let (sine, cosine) = Numeric::sinh_cosh(&self.float_value());
        (Self::Float(sine), Self::Float(cosine))
    }

    fn acosh(&self) -> Self {
        let native = self.float_value();
        if self.is_rational() && Self::Float(native).is_one() {
            if self < &Self::one() {
                return Self::nan();
            }
            return Self::Float(Numeric::asinh(&self.unit_root()));
        }
        if matches!(self, Self::Int(1)) {
            return Self::zero();
        }
        Self::Float(Numeric::acosh(&native))
    }

    fn asec(&self) -> Self {
        if matches!(self, Self::Int(1)) {
            return Self::zero();
        }
        let native = self.float_value();
        if self.is_rational() && Self::Float(native).abs().is_one() {
            if self > &Self::neg_one() && self < &Self::one() {
                return Self::nan();
            }
            return Self::Float(Numeric::atan2(&self.unit_root(), &native));
        }
        Self::Float(Numeric::asec(&native))
    }

    fn acsc(&self) -> Self {
        let native = self.float_value();
        if self.is_rational() && Self::Float(native).abs().is_one() {
            if self > &Self::neg_one() && self < &Self::one() {
                return Self::nan();
            }
            return Self::Float(Numeric::atan2(&native, &self.unit_root()));
        }
        Self::Float(Numeric::acsc(&native))
    }

    fn atanh(&self) -> Self {
        if matches!(self, Self::Int(0)) {
            return Self::zero();
        }
        let native = self.float_value();
        if self.is_rational() && Self::Float(native).abs().is_one() {
            if self > &Self::one() || self < &Self::neg_one() {
                return Self::nan();
            }
            let num = (&Self::one() + self).float_value();
            let den = (&Self::one() - self).float_value();
            return Self::Float(0.5 * Numeric::ln(&(num / den)));
        }
        Self::Float(Numeric::atanh(&native))
    }

    fn acoth(&self) -> Self {
        let native = self.float_value();
        if self.is_rational() && Self::Float(native).abs().is_one() {
            if self > &Self::neg_one() && self < &Self::one() {
                return Self::nan();
            }
            let num = (self + &Self::one()).float_value();
            let den = (self - &Self::one()).float_value();
            return Self::Float(0.5 * Numeric::ln(&(num / den)));
        }
        Self::Float(Numeric::acoth(&native))
    }

    fn asech(&self) -> Self {
        if matches!(self, Self::Int(1)) {
            return Self::zero();
        }
        let native = self.float_value();
        if self.is_rational() && Self::Float(native).is_one() {
            if self > &Self::one() {
                return Self::nan();
            }
            return Self::Float(Numeric::asinh(&self.unit_root()));
        }
        Self::Float(Numeric::asech(&native))
    }

    /// Exact factorials for the integer arguments 1 through 21 (20! < 2^63).
    fn gamma(&self) -> Self {
        if let Self::Int(integer) = self
            && (1..=21).contains(integer)
        {
            return Self::Int((1..*integer).product());
        }
        Self::Float(Numeric::gamma(&self.float_value()))
    }

    fn lgamma(&self) -> Self {
        if let Self::Int(1 | 2) = self {
            return Self::zero();
        }
        Self::Float(Numeric::lgamma(&self.float_value()))
    }

    /// Exact at $0$, pole $1$, all negative even integers, and small negative
    /// odd Bernoulli rationals ($-1$ through $-13$).
    fn zeta(&self) -> Self {
        if let Self::Int(integer) = self {
            let exact = match *integer {
                0 => Some(Self::from_rational(RationalType::from_reduced(
                    -1,
                    NonZeroU64::MIN.saturating_add(1),
                ))),
                1 => Some(Self::nan()),
                n if n < 0 && n % 2 == 0 => Some(Self::zero()),
                -1 | -13 => Some(Self::from_rational(RationalType::from_reduced(
                    -1,
                    NonZeroU64::MIN.saturating_add(11),
                ))),
                -3 => Some(Self::from_rational(RationalType::from_reduced(
                    1,
                    NonZeroU64::MIN.saturating_add(119),
                ))),
                -5 => Some(Self::from_rational(RationalType::from_reduced(
                    -1,
                    NonZeroU64::MIN.saturating_add(251),
                ))),
                -7 => Some(Self::from_rational(RationalType::from_reduced(
                    1,
                    NonZeroU64::MIN.saturating_add(239),
                ))),
                -9 => Some(Self::from_rational(RationalType::from_reduced(
                    -1,
                    NonZeroU64::MIN.saturating_add(131),
                ))),
                -11 => Some(Self::from_rational(RationalType::from_reduced(
                    691,
                    NonZeroU64::MIN.saturating_add(32_759),
                ))),
                _ => None,
            };
            if let Some(value) = exact {
                return value;
            }
        }
        Self::Float(Numeric::zeta(&self.float_value()))
    }

    native_binary!(beta, bessel_y, bessel_k);

    /// Exact $J_{\nu}(0)$ for exact zero argument: $J_{0}(0) = 1$, and
    /// $J_{\nu}(0) = 0$ for nonzero exact integers and exact positive orders.
    fn bessel_j(&self, order: &Self) -> Self {
        if matches!(self, Self::Int(0)) && order.is_exact() {
            if order.is_zero() {
                return Self::one();
            }
            if matches!(order, Self::Int(_)) || order > &Self::zero() {
                return Self::zero();
            }
        }
        Self::Float(Numeric::bessel_j(&self.float_value(), &order.float_value()))
    }

    /// Exact $I_{\nu}(0)$ for exact zero argument: $I_{0}(0) = 1$, and
    /// $I_{\nu}(0) = 0$ for nonzero exact integers and exact positive orders.
    fn bessel_i(&self, order: &Self) -> Self {
        if matches!(self, Self::Int(0)) && order.is_exact() {
            if order.is_zero() {
                return Self::one();
            }
            if matches!(order, Self::Int(_)) || order > &Self::zero() {
                return Self::zero();
            }
        }
        Self::Float(Numeric::bessel_i(&self.float_value(), &order.float_value()))
    }

    /// Exact Hermite polynomials for exact operands and nonnegative integer
    /// degrees while every recurrence step fits; odd integer degrees vanish
    /// identically at exact zero.
    fn hermite(&self, degree: &Self) -> Self {
        if let Self::Int(n) = *degree
            && n >= 0
            && self.is_exact()
        {
            if n == 0 {
                return Self::one();
            }
            if matches!(self, Self::Int(0)) && n % 2 == 1 {
                return Self::zero();
            }
            if n <= 32 {
                let two = Self::from_int(2);
                if let Some(two_x) = two.checked_mul(self) {
                    let mut h0 = Self::one();
                    let mut h1 = two_x.clone();
                    let mut exact = Some(h1.clone());
                    for k in 1..n {
                        let next = two_x
                            .checked_mul(&h1)
                            .zip(Self::from_int(2 * k).checked_mul(&h0))
                            .and_then(|(left, right)| left.checked_sub(&right));
                        let Some(val) = next else {
                            exact = None;
                            break;
                        };
                        h0 = h1;
                        h1 = val;
                        exact = Some(h1.clone());
                    }
                    if let Some(val) = exact {
                        return val;
                    }
                }
            }
        }
        Self::Float(Numeric::hermite(&self.float_value(), &degree.float_value()))
    }

    fn polygamma(&self, order: &Self) -> Self {
        order.rounded_integer().map_or_else(Self::nan, |integer| {
            Self::Float(PolygammaFunction::polygamma_order(
                self.float_value(),
                integer,
            ))
        })
    }

    fn zeta_deriv(&self, order: &Self) -> Self {
        order.rounded_integer().map_or_else(Self::nan, |integer| {
            if integer == 0 {
                return self.zeta();
            }
            Self::Float(ZetaDerivFunction::zeta_deriv_order(
                self.float_value(),
                integer,
            ))
        })
    }

    fn lambert_w(&self, branch: &Self) -> Self {
        branch.rounded_integer().map_or_else(Self::nan, |integer| {
            if integer == 0 && matches!(self, Self::Int(0)) {
                return Self::zero();
            }
            Self::Float(LambertFunction::lambert_w_branch(
                self.float_value(),
                integer,
            ))
        })
    }

    fn assoc_legendre(&self, degree: &Self, order: &Self) -> Self {
        if let (Self::Int(n), Self::Int(m)) = (degree, order)
            && self.is_exact()
            && *self >= Self::from_int(-1)
            && *self <= Self::one()
            && let Some(n_eff) = if *n >= 0 {
                Some(*n)
            } else {
                (-1_i64).checked_sub(*n)
            }
        {
            if *m > n_eff {
                return Self::zero();
            }
            if *m == 0 {
                if n_eff == 0 {
                    return Self::one();
                }
                if n_eff == 1 {
                    return self.clone();
                }
                if n_eff <= 24 {
                    let mut p0 = Self::one();
                    let mut p1 = self.clone();
                    let mut exact = Some(p1.clone());
                    for k in 1..n_eff {
                        let next = Self::from_int(2 * k + 1)
                            .checked_mul(self)
                            .and_then(|v| v.checked_mul(&p1))
                            .zip(Self::from_int(k).checked_mul(&p0))
                            .and_then(|(l, r)| l.checked_sub(&r))
                            .and_then(|num| num.checked_div(&Self::from_int(k + 1)));
                        let Some(val) = next else {
                            exact = None;
                            break;
                        };
                        p0 = p1;
                        p1 = val;
                        exact = Some(p1.clone());
                    }
                    if let Some(val) = exact {
                        return val;
                    }
                }
            } else if *self == Self::one() || (*self == Self::from_int(-1) && *m >= -n_eff) {
                return Self::zero();
            }
        }
        Self::Float(Numeric::assoc_legendre(
            &self.float_value(),
            &degree.float_value(),
            &order.float_value(),
        ))
    }
}

impl Real {
    /// The exact square root of a perfect integer or rational square.
    fn exact_root(value: &Self) -> Option<Self> {
        match value {
            Self::Int(integer) => IntMath::perfect_square(integer).map(Self::Int),
            Self::Rational(rational) => {
                RationalMath::perfect_square(rational).map(Self::from_rational)
            }
            Self::Float(_) => None,
        }
    }

    /// The exponent `k` with `value = base^k`, for a positive integer power of `base > 1`.
    const fn integer_log(mut value: IntType, base: IntType) -> Option<IntType> {
        if value <= 0 || base <= 1 {
            return None;
        }
        let mut exponent = 0;
        while value > 1 {
            if value % base != 0 {
                return None;
            }
            value /= base;
            exponent += 1;
        }
        Some(exponent)
    }

    /// For an exact value `p/q` with `q` in {1, 2, 3, 6}, the residue `p mod 2q`
    /// and `q`, so that `pi * value` is congruent to `pi * residue / q` modulo `2 pi`.
    fn half_turn_cell(value: &Self) -> Option<(IntType, IntType)> {
        let (numer, denom) = match value {
            Self::Int(integer) => (*integer, 1),
            Self::Rational(rational) => (
                *rational.numer(),
                rational.positive_denominator().get().cast_signed(),
            ),
            Self::Float(_) => return None,
        };
        matches!(denom, 1 | 2 | 3 | 6).then(|| (numer.rem_euclid(2 * denom), denom))
    }
}
