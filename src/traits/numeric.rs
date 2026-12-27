//! Mathematical-function contract shared by every numeric value type.
//!
//! `f32`, `f64`, `Complex<f32>`, `Complex<f64>`, `Real`, `Complex`, and
//! `Number` implement [`Numeric`], so generic code (for example an expression
//! evaluator) accepts any of them. Angles are in radians.

use core::{
    fmt::Debug,
    ops::{Add, Div, Mul, Neg, Sub},
};

use crate::types::Number;

/// Arithmetic, elementary, and special-function contract for numeric values.
///
/// All additional arguments have the implementing type.
///
/// **Domains.** Real types (`f32`, `f64`, `Real`) return NaN where the
/// mathematical result is not real. Complex types (`Complex<f32>`,
/// `Complex<f64>`, `Complex`) use principal branches (except [`Self::cbrt`],
/// which keeps the real cube root on the negative real axis); on a branch cut
/// the sign of the zero component selects the side, following
/// [NIST DLMF 4.2](https://dlmf.nist.gov/4.2) for the logarithm and the
/// functions defined from it. `Number` stays real where the result is real and
/// becomes complex otherwise. Currently `elliptic_k`, `elliptic_e`,
/// `lambert_w`, `hermite`, `assoc_legendre`, `bessel_j`, `bessel_y`,
/// `bessel_i`, and `bessel_k` have proved real kernels only (evaluating on the
/// real axis and returning NaN off-axis in `Complex<f32>`, `Complex<f64>`,
/// `Complex`, and `Number`).
///
/// **Discrete arguments.** Polygamma and zeta-derivative orders and the Lambert
/// branch use $\operatorname{round}(\operatorname{Re} z)$, the nearest integer
/// with halfway ties away from zero. Exact rationals round without a float
/// projection and imaginary components are ignored. A nonfinite real component
/// or a rounded value outside `i64` returns NaN.
///
/// **Continuous arguments.** Bessel orders, Hermite degrees, and associated
/// Legendre degrees and orders keep fractional and imaginary components.
///
/// **Exactness.** `Real`, `Complex`, and `Number` keep exact integer and
/// rational results where an implemented identity gives them (integer powers,
/// perfect roots, integer factorials) and otherwise evaluate the native
/// binary64 kernel on the projected value. Native real types follow IEEE 754
/// rules for NaN, infinities, signed zeros, overflow, and subnormals; native
/// complex types follow C11 Annex G where applicable and explicit special-value
/// rules documented in `docs/BOUNDS.md`.
pub trait Numeric:
    Sized
    + Clone
    + Debug
    + PartialEq
    + Add<Output = Self>
    + for<'num> Add<&'num Self, Output = Self>
    + Sub<Output = Self>
    + for<'num> Sub<&'num Self, Output = Self>
    + Mul<Output = Self>
    + for<'num> Mul<&'num Self, Output = Self>
    + Div<Output = Self>
    + for<'num> Div<&'num Self, Output = Self>
    + Neg<Output = Self>
{
    /// The literal `value` in this type, or `None` when the type cannot
    /// represent it (a nonreal value in a real type). Native formats round the
    /// exact value once.
    #[must_use]
    fn from_number(value: &Number) -> Option<Self>;

    /// Product plus addend, $ab + c$ for $a =$ `self`, $b =$ `multiplier`, and
    /// $c =$ `addend`. Native real formats round once to nearest, ties to even.
    /// Native complex formats return each component of
    /// $(a_{\text{re}}b_{\text{re}} - a_{\text{im}}b_{\text{im}} + c_{\text{re}}) + (a_{\text{re}}b_{\text{im}} + a_{\text{im}}b_{\text{re}} + c_{\text{im}})i$
    /// within $0.5 + 2^{-33}$ ULP (`Complex<f64>`) or $0.5 + 2^{-28}$ ULP
    /// (`Complex<f32>`) of its exact value. Exact types stay exact while
    /// intermediates fit.
    #[must_use]
    fn mul_add(&self, multiplier: &Self, addend: &Self) -> Self;

    /// Reciprocal $1/z$.
    #[must_use]
    fn recip(&self) -> Self;

    /// Square root $\sqrt{z}$; real domain $x \ge 0$, principal branch over the
    /// complex plane.
    #[must_use]
    fn sqrt(&self) -> Self;

    /// Reciprocal square root $1/\sqrt{z}$, with the branch of [`Self::sqrt`].
    #[must_use]
    fn rsqrt(&self) -> Self;

    /// Cube root $z^{1/3}$; real inputs and complex inputs on the real axis
    /// ($\operatorname{Im} z = \pm 0$), including negative ones, return the
    /// real cube root (preserving signed imaginary zero), and complex inputs
    /// off the real axis return the principal root with argument in
    /// $(-\pi/3, \pi/3)$.
    #[must_use]
    fn cbrt(&self) -> Self;

    /// $\sqrt{z^2 + w^2}$ for $z =$ `self` and $w =$ `other` without
    /// intermediate overflow or underflow, using the principal square root on
    /// complex arguments.
    #[must_use]
    fn hypot(&self, other: &Self) -> Self;

    /// Power $z^w$ for $z =$ `self` and $w =$ `exponent`, principal branch
    /// $\exp(w\ln z)$. A real negative finite base requires an integer exponent
    /// in real types. Exact bases with integer exponents stay exact while every
    /// step fits.
    #[must_use]
    fn pow(&self, exponent: &Self) -> Self;

    /// Real (scalar, grade-0) component $\operatorname{Re} z$.
    #[must_use]
    fn re(&self) -> Self;

    /// Imaginary component $\operatorname{Im} z$, or zero for real types.
    #[must_use]
    fn im(&self) -> Self;

    /// Complex conjugate $\bar z$, leaving real values unchanged.
    #[must_use]
    fn conj(&self) -> Self;

    /// Absolute value $|x|$; complex types return the modulus $|z|$ as a
    /// real-valued complex.
    #[must_use]
    fn abs(&self) -> Self;

    /// Sign: $-1$, $1$, or a signed zero for real values; the direction $z/|z|$
    /// for nonzero complex values. Zero keeps its component signs; NaN propagates.
    #[must_use]
    fn signum(&self) -> Self;

    /// Heaviside step function with half-maximum convention: $0$ for $x < 0$,
    /// $1/2$ for $x = 0$, and $1$ for $x > 0$. Nonreal or NaN inputs return NaN.
    #[must_use]
    fn heaviside(&self) -> Self;

    /// Greater real scalar (propagating NaN and preferring $+0$ over $-0$);
    /// nonreal or NaN operands return NaN.
    #[must_use]
    fn max(&self, other: &Self) -> Self;

    /// Lesser real scalar (propagating NaN and preferring $-0$ over $+0$);
    /// nonreal or NaN operands return NaN.
    #[must_use]
    fn min(&self, other: &Self) -> Self;

    /// Clamp `self` to `[min, max]` as `self.max(min).min(max)`.
    /// Nonreal or NaN operands return NaN.
    #[must_use]
    fn clamp(&self, min: &Self, max: &Self) -> Self;

    /// Floored (periodic) modulo $x - y\lfloor x/y\rfloor$ for real scalars
    /// $x =$ `self` and $y =$ `other`. For infinite $y$ and finite $x$: returns
    /// $\pm 0$ (signed as $y$) at $x = 0$, $x$ when signs match, and $y$
    /// otherwise. Infinite $x$, zero divisor, nonreal, or NaN operands return
    /// NaN.
    #[must_use]
    fn modulo(&self, other: &Self) -> Self;

    /// Truncated remainder $x - y\operatorname{trunc}(x/y)$ (IEEE `fmod`) for
    /// real scalars $x =$ `self` and $y =$ `other`. Zero divisor, nonreal, or
    /// NaN operands return NaN.
    #[must_use]
    fn rem(&self, other: &Self) -> Self;

    /// Greatest integer $\lfloor x\rfloor$ not above the value; componentwise
    /// on complex values.
    #[must_use]
    fn floor(&self) -> Self;

    /// Least integer $\lceil x\rceil$ not below the value; componentwise on
    /// complex values.
    #[must_use]
    fn ceil(&self) -> Self;

    /// Nearest integer with halfway cases away from zero; componentwise on
    /// complex values.
    #[must_use]
    fn round(&self) -> Self;

    /// Integer part $\operatorname{trunc}(x)$ toward zero; componentwise on
    /// complex values.
    #[must_use]
    fn trunc(&self) -> Self;

    /// Fractional part $x - \operatorname{trunc}(x)$; componentwise on complex
    /// values.
    #[must_use]
    fn fract(&self) -> Self;

    /// Natural exponential $e^z$.
    #[must_use]
    fn exp(&self) -> Self;

    /// Base-two exponential $2^z$.
    #[must_use]
    fn exp2(&self) -> Self;

    /// Base-ten exponential $10^z$.
    #[must_use]
    fn exp10(&self) -> Self;

    /// $e^z - 1$, accurate near zero.
    #[must_use]
    fn exp_m1(&self) -> Self;

    /// Natural logarithm $\ln z$; real domain $x \ge 0$ ($\ln(\pm 0) = -\infty$),
    /// principal branch over the complex plane with the cut on $(-\infty, 0]$.
    #[must_use]
    fn ln(&self) -> Self;

    /// Base-two logarithm $\log_{2} z$, with the domain and branch of [`Self::ln`].
    #[must_use]
    fn log2(&self) -> Self;

    /// Base-ten logarithm $\log_{10} z$, with the domain and branch of [`Self::ln`].
    #[must_use]
    fn log10(&self) -> Self;

    /// $\ln(1 + z)$, accurate near zero; real domain $x \ge -1$
    /// ($\ln(1 + (-1)) = -\infty$), complex cut on $(-\infty, -1]$.
    #[must_use]
    fn ln_1p(&self) -> Self;

    /// Logarithm $\ln z / \ln b$ for $z =$ `self` and $b =$ `base`.
    #[must_use]
    fn log(&self, base: &Self) -> Self;

    /// Sine $\sin z$ ([NIST DLMF 4.14.1](https://dlmf.nist.gov/4.14.E1)).
    #[must_use]
    fn sin(&self) -> Self;

    /// Cosine $\cos z$.
    #[must_use]
    fn cos(&self) -> Self;

    /// $(\sin z, \cos z)$, sharing argument reduction where the implementation
    /// can. Each result keeps the contract of its single function.
    #[inline]
    #[must_use]
    fn sin_cos(&self) -> (Self, Self) {
        (self.sin(), self.cos())
    }

    /// Tangent $\sin z / \cos z$; complex values approach $\pm i$ as
    /// $|\operatorname{Im} z|$ grows.
    #[must_use]
    fn tan(&self) -> Self;

    /// Cotangent $\cos z / \sin z$.
    #[must_use]
    fn cot(&self) -> Self;

    /// Secant $1/\cos z$.
    #[must_use]
    fn sec(&self) -> Self;

    /// Cosecant $1/\sin z$.
    #[must_use]
    fn csc(&self) -> Self;

    /// $\sin(\pi z)$, with exact reduction of the argument; zero at integers.
    #[must_use]
    fn sin_pi(&self) -> Self;

    /// $\cos(\pi z)$, with exact reduction of the argument; zero at half-integers.
    #[must_use]
    fn cos_pi(&self) -> Self;

    /// Unnormalized cardinal sine $\sin(z)/z$, with $\operatorname{sinc}(0) = 1$.
    #[must_use]
    fn sinc(&self) -> Self;

    /// Inverse sine $\arcsin z$; real domain $[-1, 1]$ with range $[-\pi/2, \pi/2]$,
    /// complex cuts on $(-\infty, -1)$ and $(1, \infty)$.
    #[must_use]
    fn asin(&self) -> Self;

    /// Inverse cosine $\arccos z$; real domain $[-1, 1]$ with range $[0, \pi]$,
    /// complex strip $0 \le \operatorname{Re} w \le \pi$ with the cuts of [`Self::asin`].
    #[must_use]
    fn acos(&self) -> Self;

    /// Inverse tangent $\arctan z$; real range $(-\pi/2, \pi/2)$, complex cuts
    /// on $(-i\infty, -i)$ and $(i, i\infty)$.
    #[must_use]
    fn atan(&self) -> Self;

    /// Quadrant-aware angle of $(x, y)$ for $y =$ `self`, in $[-\pi, \pi]$ for
    /// real values; complex values take $-i\ln((x + iy)/\sqrt{x^2 + y^2})$ with
    /// the principal logarithm and root ($\arctan y$ at $x = 1$).
    #[must_use]
    fn atan2(&self, x: &Self) -> Self;

    /// Principal inverse cotangent $\arctan(1/z)$.
    #[must_use]
    fn acot(&self) -> Self;

    /// Principal inverse secant $\arccos(1/z)$.
    #[must_use]
    fn asec(&self) -> Self;

    /// Principal inverse cosecant $\arcsin(1/z)$.
    #[must_use]
    fn acsc(&self) -> Self;

    /// Hyperbolic sine $\sinh z$.
    #[must_use]
    fn sinh(&self) -> Self;

    /// Hyperbolic cosine $\cosh z$.
    #[must_use]
    fn cosh(&self) -> Self;

    /// $(\sinh z, \cosh z)$, sharing the exponential where the implementation
    /// can. Each result keeps the contract of its single function.
    #[inline]
    #[must_use]
    fn sinh_cosh(&self) -> (Self, Self) {
        (self.sinh(), self.cosh())
    }

    /// Hyperbolic tangent $\tanh z$.
    #[must_use]
    fn tanh(&self) -> Self;

    /// Hyperbolic cotangent $\cosh z / \sinh z$.
    #[must_use]
    fn coth(&self) -> Self;

    /// Hyperbolic secant $1/\cosh z$.
    #[must_use]
    fn sech(&self) -> Self;

    /// Hyperbolic cosecant $1/\sinh z$.
    #[must_use]
    fn csch(&self) -> Self;

    /// Area hyperbolic sine $\operatorname{arsinh} z$; complex cuts on
    /// $(-i\infty, -i)$ and $(i, i\infty)$.
    #[must_use]
    fn asinh(&self) -> Self;

    /// Area hyperbolic cosine $\operatorname{arcosh} z$; real domain $[1, \infty)$,
    /// complex branch $\operatorname{Re} w \ge 0$ with cut $(-\infty, 1)$.
    #[must_use]
    fn acosh(&self) -> Self;

    /// Area hyperbolic tangent $\operatorname{artanh} z$
    /// ([NIST DLMF 4.37.24](https://dlmf.nist.gov/4.37.E24)); real domain
    /// $[-1, 1]$ with $\operatorname{artanh}(\pm 1) = \pm\infty$, complex cuts
    /// on $(-\infty, -1]$ and $[1, \infty)$.
    #[must_use]
    fn atanh(&self) -> Self;

    /// Principal area hyperbolic cotangent $\operatorname{artanh}(1/z)$.
    #[must_use]
    fn acoth(&self) -> Self;

    /// Principal area hyperbolic secant $\operatorname{arcosh}(1/z)$.
    #[must_use]
    fn asech(&self) -> Self;

    /// Principal area hyperbolic cosecant $\operatorname{arsinh}(1/z)$.
    #[must_use]
    fn acsch(&self) -> Self;

    /// Error function $\operatorname{erf} z$
    /// ([NIST DLMF 7.2.1](https://dlmf.nist.gov/7.2.E1)).
    #[must_use]
    fn erf(&self) -> Self;

    /// Complementary error function $\operatorname{erfc} z = 1 - \operatorname{erf} z$.
    #[must_use]
    fn erfc(&self) -> Self;

    /// Scaled complementary error function $\operatorname{erfcx} z = e^{z^2}\operatorname{erfc} z = w(iz)$
    /// ([NIST DLMF 7.2.3](https://dlmf.nist.gov/7.2.E3)).
    #[must_use]
    fn erfcx(&self) -> Self;

    /// Imaginary error function $\operatorname{erfi} z = -i\operatorname{erf}(iz)$
    /// ([NIST DLMF 7.2.1](https://dlmf.nist.gov/7.2.E1)).
    #[must_use]
    fn erfi(&self) -> Self;

    /// Dawson's integral $D(z) = e^{-z^2}\int_{0}^{z} e^{t^2}\thinspace dt$
    /// ([NIST DLMF 7.2.5](https://dlmf.nist.gov/7.2.E5)).
    #[must_use]
    fn dawson(&self) -> Self;

    /// Faddeeva function $w(z) = e^{-z^2}\operatorname{erfc}(-iz)$
    /// ([NIST DLMF 7.2.3](https://dlmf.nist.gov/7.2.E3)); real only at $0$ on
    /// the real axis, returning NaN elsewhere in real types.
    #[must_use]
    fn faddeeva(&self) -> Self;

    /// Gamma function $\Gamma(z)$, with poles at the nonpositive integers
    /// ([NIST DLMF 5.2.1](https://dlmf.nist.gov/5.2.E1)): $\pm\infty$ at
    /// $\pm 0$ and NaN at negative integers.
    #[must_use]
    fn gamma(&self) -> Self;

    /// Real $\ln|\Gamma(x)|$, or the principal complex $\ln\Gamma(z)$.
    #[must_use]
    fn lgamma(&self) -> Self;

    /// Digamma $\psi(z) = \Gamma'(z)/\Gamma(z)$.
    #[must_use]
    fn digamma(&self) -> Self;

    /// Trigamma $\psi'(z)$, the first derivative of [`Self::digamma`].
    #[must_use]
    fn trigamma(&self) -> Self;

    /// Tetragamma $\psi''(z)$, the second derivative of [`Self::digamma`].
    #[must_use]
    fn tetragamma(&self) -> Self;

    /// Polygamma $\psi^{(n)}(z)$ of nonnegative integer order $n$, the $n$-th
    /// derivative of [`Self::digamma`].
    #[must_use]
    fn polygamma(&self, order: &Self) -> Self;

    /// Beta function $B(a, b) = \Gamma(a)\Gamma(b)/\Gamma(a + b)$ for
    /// $a =$ `self` and $b =$ `other`.
    #[must_use]
    fn beta(&self, other: &Self) -> Self;

    /// Riemann zeta function $\zeta(z)$, with pole at $z = 1$ (returning NaN).
    #[must_use]
    fn zeta(&self) -> Self;

    /// Derivative $\zeta^{(n)}(z)$ of nonnegative integer order $n$.
    #[must_use]
    fn zeta_deriv(&self, order: &Self) -> Self;

    /// Complete elliptic integral of the first kind $K(m)$ with parameter
    /// $m =$ `self` $= k^2$ ([NIST DLMF 19.2.8](https://dlmf.nist.gov/19.2.E8)).
    /// Complex kernels are unproved; `Complex<f32>`, `Complex<f64>`, and
    /// off-axis `Complex` / `Number` currently return NaN.
    #[must_use]
    fn elliptic_k(&self) -> Self;

    /// Complete elliptic integral of the second kind $E(m)$ with parameter
    /// $m =$ `self` $= k^2$ ([NIST DLMF 19.2.8](https://dlmf.nist.gov/19.2.E8)).
    /// Complex kernels are unproved; `Complex<f32>`, `Complex<f64>`, and
    /// off-axis `Complex` / `Number` currently return NaN.
    #[must_use]
    fn elliptic_e(&self) -> Self;

    /// Lambert branch $W_{k}(z)$, the solution of $we^w = z$ on branch $k$
    /// ([Corless et al. 1996](https://doi.org/10.1007/BF02124750)); real types
    /// support $k = 0$ on $[-1/e, \infty)$ and $k = -1$ on $[-1/e, 0)$. Complex
    /// kernels are unproved; `Complex<f32>`, `Complex<f64>`, and off-axis
    /// `Complex` / `Number` currently return NaN.
    #[must_use]
    fn lambert_w(&self, branch: &Self) -> Self;

    /// Bessel function of the first kind $J_{\nu}(z)$ for $\nu =$ `order`
    /// ([NIST DLMF 10.2.2](https://dlmf.nist.gov/10.2.E2)). Complex kernels are
    /// unproved; `Complex<f32>`, `Complex<f64>`, and off-axis `Complex` /
    /// `Number` currently return NaN.
    #[must_use]
    fn bessel_j(&self, order: &Self) -> Self;

    /// Bessel function of the second kind $Y_{\nu}(z)$ for $\nu =$ `order`.
    /// Complex kernels are unproved; `Complex<f32>`, `Complex<f64>`, and
    /// off-axis `Complex` / `Number` currently return NaN.
    #[must_use]
    fn bessel_y(&self, order: &Self) -> Self;

    /// Modified Bessel function of the first kind $I_{\nu}(z)$ for $\nu =$
    /// `order`. Complex kernels are unproved; `Complex<f32>`, `Complex<f64>`,
    /// and off-axis `Complex` / `Number` currently return NaN.
    #[must_use]
    fn bessel_i(&self, order: &Self) -> Self;

    /// Modified Bessel function of the second kind $K_{\nu}(z)$ for $\nu =$
    /// `order`. Complex kernels are unproved; `Complex<f32>`, `Complex<f64>`,
    /// and off-axis `Complex` / `Number` currently return NaN.
    #[must_use]
    fn bessel_k(&self, order: &Self) -> Self;

    /// Hermite function $H_{\nu}(z)$ for $\nu =$ `degree`; nonnegative integer
    /// degrees give the physicists' Hermite polynomials. Complex kernels are
    /// unproved; `Complex<f32>`, `Complex<f64>`, and off-axis `Complex` /
    /// `Number` currently return NaN.
    #[must_use]
    fn hermite(&self, degree: &Self) -> Self;

    /// Associated Legendre function $P_{\nu}^{\mu}(z)$ for $\nu =$ `degree` and
    /// $\mu =$ `order` with the Condon-Shortley phase
    /// ([NIST DLMF 14.3.1](https://dlmf.nist.gov/14.3.E1)); real types use the
    /// Ferrers branch on $[-1, 1]$. Complex kernels are unproved; `Complex<f32>`,
    /// `Complex<f64>`, and off-axis `Complex` / `Number` currently return NaN.
    #[must_use]
    fn assoc_legendre(&self, degree: &Self, order: &Self) -> Self;
}
