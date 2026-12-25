//! Euclidean norm $\sqrt{x^2 + y^2}$ and the complex functions built on it:
//! the direction $z/|z|$, the principal square root, and its reciprocal.
//!
//! The binary64 norm sums the exact squares as a double word, takes one square
//! root, and corrects it with the exact remainder. The complex square root
//! forms $T = \sqrt{(|x| + |z|)/2}$ the same way and divides $|y|$ by $2T$
//! with a remainder correction; the reciprocal root is
//! $\overline{\sqrt z}/|z|$, and the direction divides by the double-word
//! norm. Operands zero or in $[2^{-450}, 2^{450}]$ take this path
//! ($[2^{-387}, 2^{387}]$ for the reciprocal root, whose small part stays
//! above $2^{-970}$). Other finite operands are scaled, a component below
//! $2^{-450}$ of the other being handled by itself. Binary32 evaluates the
//! textbook formulas in binary64. The proofs are in `norm.md`.

use core::f64::consts::FRAC_1_SQRT_2;

use crate::types::Complex;

use super::{Binary, ComplexQuotient, Kernel, Multiplier, Root};

/// Euclidean norm of two values of one native format.
pub trait Hypotenuse: Sized {
    /// $\sqrt{x^2 + y^2}$; $+\infty$ when either operand is infinite, even
    /// with a NaN, and NaN for another NaN operand.
    fn hypot(self, other: Self) -> Self;
}

/// Complex functions of the norm in one native format.
pub trait ComplexNorm: Sized {
    /// $z/|z|$; a zero is returned unchanged, and a NaN component gives NaN.
    fn signum(self) -> Self;

    /// Principal square root ($\operatorname{Re} \ge 0$), with
    /// $\sqrt{\bar z} = \overline{\sqrt z}$ and the C11 Annex G (G.6.4.2)
    /// special values.
    fn sqrt(self) -> Self;

    /// $1/\sqrt z = \overline{\sqrt z}/|z|$; zeros, infinities, and NaN give
    /// the reciprocal of `sqrt`'s special value.
    fn rsqrt(self) -> Self;
}

/// The squares are exact in binary64; the sum and the square root round once
/// each before narrowing.
impl Hypotenuse for f32 {
    #[cfg_attr(
        feature = "std",
        expect(
            clippy::suboptimal_flops,
            reason = "The squares are exact; the sum is rounded once"
        )
    )]
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds the binary64 norm to nearest binary32"
    )]
    #[inline]
    fn hypot(self, other: Self) -> Self {
        if self.is_infinite() || other.is_infinite() {
            return Self::INFINITY;
        }
        let (left, right) = (f64::from(self), f64::from(other));
        Root::sqrt(left * left + right * right) as Self
    }
}

impl Hypotenuse for f64 {
    #[inline]
    fn hypot(self, other: Self) -> Self {
        Binary64Hypot::evaluate(self, other, ())
    }
}

/// Binary32 components are widened: the binary64 squares are exact, and the
/// textbook formulas round a few times in binary64 before narrowing. Zero and
/// nonfinite operands take the binary64 kernel.
#[cfg_attr(
    feature = "std",
    expect(
        clippy::suboptimal_flops,
        reason = "Widened binary32 squares are exact; the sum is rounded once"
    )
)]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Narrowing rounds each binary64 component to nearest binary32"
)]
impl ComplexNorm for Complex<f32> {
    #[inline]
    fn signum(self) -> Self {
        let (re, im) = (f64::from(self.re), f64::from(self.im));
        let norm = Root::sqrt(re * re + im * im);
        let wide = if norm != 0.0 && norm.is_finite() {
            Complex {
                re: re / norm,
                im: im / norm,
            }
        } else {
            ComplexNorm::signum(Complex { re, im })
        };
        Self {
            re: wide.re as f32,
            im: wide.im as f32,
        }
    }

    #[inline]
    fn sqrt(self) -> Self {
        let (re, im) = (f64::from(self.re), f64::from(self.im));
        let norm = Root::sqrt(re * re + im * im);
        let wide = if norm != 0.0 && norm.is_finite() {
            let sum = re.abs() + norm;
            let root = Root::sqrt(sum * 0.5);
            SquareRoot::orient(re, im, root, im.abs() / (root + root))
        } else {
            ComplexNorm::sqrt(Complex { re, im })
        };
        Self {
            re: wide.re as f32,
            im: wide.im as f32,
        }
    }

    #[inline]
    fn rsqrt(self) -> Self {
        let (re, im) = (f64::from(self.re), f64::from(self.im));
        let norm = Root::sqrt(re * re + im * im);
        let wide = if norm != 0.0 && norm.is_finite() {
            let sum = re.abs() + norm;
            let root = Root::sqrt(sum * 0.5);
            SquareRoot::orient(re, -im, root / norm, im.abs() / ((root + root) * norm))
        } else {
            ComplexNorm::rsqrt(Complex { re, im })
        };
        Self {
            re: wide.re as f32,
            im: wide.im as f32,
        }
    }
}

impl ComplexNorm for Complex<f64> {
    #[inline]
    fn signum(self) -> Self {
        Binary64Direction::evaluate(self, (), ())
    }

    #[inline]
    fn sqrt(self) -> Self {
        Binary64Root::<false>::evaluate(self, (), ())
    }

    #[inline]
    fn rsqrt(self) -> Self {
        Binary64Root::<true>::evaluate(self, (), ())
    }
}

/// Binary64 norm, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Hypot;

impl Kernel for Binary64Hypot {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(left: f64, right: f64, (): ()) -> f64 {
        if moderate::<450>(left, right) {
            let (root, remainder) = norm::<M>(left, right);
            root + remainder / (root + root)
        } else {
            ExtremeHypot::evaluate_cold(left, right, ())
        }
    }
}

/// Binary64 direction, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Direction;

impl Kernel for Binary64Direction {
    type First = Complex<f64>;
    type Second = ();
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(value: Complex<f64>, (): (), (): ()) -> Complex<f64> {
        if moderate::<450>(value.re, value.im) {
            direction::<M>(value.re, value.im)
        } else {
            ExtremeDirection::evaluate_cold(value, (), ())
        }
    }
}

/// Binary64 square root or its reciprocal, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Root<const RECIPROCAL: bool>;

impl<const RECIPROCAL: bool> Kernel for Binary64Root<RECIPROCAL> {
    type First = Complex<f64>;
    type Second = ();
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(value: Complex<f64>, (): (), (): ()) -> Complex<f64> {
        // The reciprocal's small part is at least 2^-969.25 on its window.
        let window = if RECIPROCAL {
            moderate::<387>(value.re, value.im)
        } else {
            moderate::<450>(value.re, value.im)
        };
        if window {
            let (real, imaginary) = (value.re.abs(), value.im.abs());
            let parts =
                SquareRoot::parts::<M, false>((real, 0.0), (imaginary, 0.0), (imaginary, 0.0));
            let (large, small, sign) = finish::<M, RECIPROCAL>(value.im, parts);
            SquareRoot::orient(value.re, sign, large, small)
        } else {
            ExtremeRoot::<RECIPROCAL>::evaluate_cold(value, (), ())
        }
    }
}

/// Operands outside the moderate range: IEEE special values, an integer
/// square root for two subnormals, and otherwise the moderate kernel on
/// operands scaled by the larger one's exponent.
#[derive(Clone, Copy, Debug)]
struct ExtremeHypot;

impl Kernel for ExtremeHypot {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(left: f64, right: f64, (): ()) -> f64 {
        if left.is_infinite() || right.is_infinite() {
            return f64::INFINITY;
        }
        if left.is_nan() || right.is_nan() {
            return f64::NAN;
        }
        let (first, second) = (left.abs(), right.abs());
        let (larger, smaller) = if first >= second {
            (first, second)
        } else {
            (second, first)
        };
        if larger == 0.0 {
            return 0.0;
        }
        if larger < f64::MIN_POSITIVE {
            // Both are integers times 2^-1074; round the integer root to nearest.
            let (large, small) = (u128::from(larger.to_bits()), u128::from(smaller.to_bits()));
            let square = large * large + small * small;
            let root = square.isqrt();
            let rounded = root + u128::from(square - root * root > root);
            return u64::try_from(rounded).map_or(f64::NAN, f64::from_bits);
        }
        let exponent = larger.exponent();
        let scaled = smaller.scale(-exponent);
        // A smaller operand below 2^-450 of the larger changes the norm by less
        // than 2^-900 of it.
        if scaled < f64::from_bits(0x23d0_0000_0000_0000) {
            return larger;
        }
        let (root, remainder) = norm::<M>(larger.scale(-exponent), scaled);
        (root + remainder / (root + root)).scale(exponent)
    }
}

/// Directions outside the moderate range: NaN for a NaN component, zeros
/// unchanged, unit or diagonal directions for infinities, and otherwise the
/// moderate kernel on components scaled by the larger one's exponent. A
/// component below $2^{-450}$ of the other is divided by the other alone.
#[derive(Clone, Copy, Debug)]
struct ExtremeDirection;

impl Kernel for ExtremeDirection {
    type First = Complex<f64>;
    type Second = ();
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(value: Complex<f64>, (): (), (): ()) -> Complex<f64> {
        let Complex { re, im } = value;
        if re.is_nan() || im.is_nan() {
            return Complex {
                re: f64::NAN,
                im: f64::NAN,
            };
        }
        if re == 0.0 && im == 0.0 {
            return value;
        }
        if re.is_infinite() || im.is_infinite() {
            let unit = |component: f64, other: f64| {
                let magnitude = match (component.is_infinite(), other.is_infinite()) {
                    (true, true) => FRAC_1_SQRT_2,
                    (true, false) => 1.0,
                    (false, _) => 0.0,
                };
                magnitude.copysign(component)
            };
            return Complex {
                re: unit(re, im),
                im: unit(im, re),
            };
        }
        let exponent = re.abs().max(im.abs()).exponent();
        let (real, imaginary) = (re.scale(-exponent), im.scale(-exponent));
        let negligible = f64::from_bits(0x23d0_0000_0000_0000);
        if real.abs() < negligible {
            Complex {
                re: re / im.abs(),
                im: 1.0_f64.copysign(im),
            }
        } else if imaginary.abs() < negligible {
            Complex {
                re: 1.0_f64.copysign(re),
                im: im / re.abs(),
            }
        } else {
            direction::<M>(real, imaginary)
        }
    }
}

/// Roots outside the moderate range: special values (and their reciprocals),
/// and otherwise the moderate kernel on components scaled by an even power of
/// two so the larger lies in $[1, 4)$. A component below $2^{-450}$ of the
/// other is dropped from the norm; a dropped $y$ still divides $2T$ after
/// scaling to $[1, 2)$ on its own.
#[derive(Clone, Copy, Debug)]
struct ExtremeRoot<const RECIPROCAL: bool>;

impl<const RECIPROCAL: bool> Kernel for ExtremeRoot<RECIPROCAL> {
    type First = Complex<f64>;
    type Second = ();
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(value: Complex<f64>, (): (), (): ()) -> Complex<f64> {
        let Complex { re, im } = value;
        if !(re.is_finite() && im.is_finite()) || (re == 0.0 && im == 0.0) {
            let root = special_root(re, im);
            return if RECIPROCAL {
                ComplexQuotient::reciprocal(root)
            } else {
                root
            };
        }
        let half = re.abs().max(im.abs()).exponent().div_euclid(2);
        let (real, imaginary) = (re.abs().scale(-2 * half), im.abs().scale(-2 * half));
        let negligible = f64::from_bits(0x23d0_0000_0000_0000);
        // sqrt scales by 2^half and 1/sqrt by 2^-half; a separately scaled y adds
        // its own exponent to the small part.
        let large_exponent = if RECIPROCAL { -half } else { half };
        // Test y itself: its scaled value can underflow to zero.
        let (parts, small_exponent) = if imaginary < negligible && im != 0.0 {
            let exponent = im.abs().exponent();
            (
                SquareRoot::parts::<M, false>(
                    (real, 0.0),
                    (0.0, 0.0),
                    (im.abs().scale(-exponent), 0.0),
                ),
                large_exponent + exponent - 2 * half,
            )
        } else {
            let kept = if real < negligible { 0.0 } else { real };
            (
                SquareRoot::parts::<M, false>((kept, 0.0), (imaginary, 0.0), (imaginary, 0.0)),
                large_exponent,
            )
        };
        let (large, small, sign) = finish::<M, RECIPROCAL>(im, parts);
        SquareRoot::orient(
            re,
            sign,
            large.scale(large_exponent),
            small.scale(small_exponent),
        )
    }
}

/// Whether two binary64 values are zero or in $[2^{-E}, 2^{E}]$, not both
/// zero, for `EXPONENT` $= E < 1023$. A zero word wraps to the largest word
/// in the lower test.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn moderate<const EXPONENT: u64>(first: f64, second: f64) -> bool {
    let [left, right] = [first, second].map(|value| value.to_bits() & 0x7fff_ffff_ffff_ffff);
    let largest = left.max(right);
    let smallest = left.wrapping_sub(1).min(right.wrapping_sub(1));
    largest <= (1023 + EXPONENT) << 52 && largest != 0 && smallest >= ((1023 - EXPONENT) << 52) - 1
}

/// $z/|z|$ for moderate components: each divided by the double-word norm.
/// The exact quotient carries the component's sign, zeros included.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn direction<M: Multiplier>(re: f64, im: f64) -> Complex<f64> {
    let (root, remainder) = norm::<M>(re, im);
    let inverse = 1.0 / root;
    let modulus = (root, remainder * (inverse * 0.5));
    Complex {
        re: M::divide((re, 0.0), modulus, inverse).copysign(re),
        im: M::divide((im, 0.0), modulus, inverse).copysign(im),
    }
}

/// The rounded large and small parts of the square root, or of its
/// reciprocal $\overline{\sqrt z}/|z|$, from `SquareRoot::parts`, and the sign
/// the imaginary part takes.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn finish<M: Multiplier, const RECIPROCAL: bool>(
    im: f64,
    ([large, small, modulus], inverse): ([(f64, f64); 3], f64),
) -> (f64, f64, f64) {
    if RECIPROCAL {
        (
            M::divide(large, modulus, inverse),
            M::divide(small, modulus, inverse),
            -im,
        )
    } else {
        (large.0 + large.1, small.0 + small.1, im)
    }
}

/// The parts of a principal square root, shared by the complex square root,
/// its reciprocal, and the complex `hypot`.
#[derive(Clone, Copy, Debug)]
pub struct SquareRoot;

impl SquareRoot {
    /// For moderate $|x|, |y|$ and a numerator $n$, given as double words whose
    /// low words are zero unless `LOW`: the double words of
    /// $T = \sqrt{(|x| + |z|)/2}$, of $n/(2T)$, and of $|z|$, and the rounded
    /// reciprocal of the high word of $|z|$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn parts<M: Multiplier, const LOW: bool>(
        (real, real_low): (f64, f64),
        (imaginary, imaginary_low): (f64, f64),
        (numerator, numerator_low): (f64, f64),
    ) -> ([(f64, f64); 3], f64) {
        let (modulus, mut modulus_remainder) = norm::<M>(real, imaginary);
        if LOW {
            // The cross terms 2(x_h x_l + y_h y_l) of the squares join the
            // remainder.
            let cross = M::mul_add(real, real_low, imaginary * imaginary_low);
            modulus_remainder += cross + cross;
        }
        let modulus_inverse = 1.0 / modulus;
        let modulus_low = modulus_remainder * (modulus_inverse * 0.5);
        let (sum, sum_error) = real.two_sum(modulus);
        let low = if LOW {
            sum_error + (modulus_low + real_low)
        } else {
            sum_error + modulus_low
        };
        let (half, half_low) = (sum * 0.5, low * 0.5);
        let root = Root::sqrt(half);
        let remainder = M::exact_mul_add(-root, root, half) + half_low;
        // 0.5 / root is bit-identical to 1.0 / (root + root) for normal `root`
        // and keeps a distinct numerator from `1.0 / modulus` so LLVM does not
        // SLP-merge the two divisions and serialize `1.0 / modulus` behind `root`.
        let inverse = 0.5 / root;
        let root_low = remainder * inverse;
        // n / (2T) by the remainder-corrected division, kept as a double word.
        let double_root = root + root;
        let estimate = numerator * inverse;
        let difference = M::exact_mul_add(-estimate, double_root, numerator);
        let quotient_remainder = M::mul_add(
            -estimate,
            root_low + root_low,
            if LOW {
                difference + numerator_low
            } else {
                difference
            },
        );
        (
            [
                (root, root_low),
                (estimate, quotient_remainder * inverse),
                (modulus, modulus_low),
            ],
            modulus_inverse,
        )
    }

    /// The parts of a square root (or the magnitudes of the reciprocal's
    /// parts) placed by the sign of $x$: the larger part is real for
    /// $x \ge 0$ and imaginary otherwise, where it takes the sign of `sign`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub const fn orient(re: f64, sign: f64, large: f64, small: f64) -> Complex<f64> {
        // All ones for a negative sign bit: the parts swap by exclusive or,
        // without a branch.
        let mask = 0_u64.wrapping_sub(re.to_bits() >> 63);
        let swap = (large.to_bits() ^ small.to_bits()) & mask;
        Complex {
            re: f64::from_bits(large.to_bits() ^ swap),
            im: f64::from_bits(small.to_bits() ^ swap).copysign(sign),
        }
    }
}

/// For moderate operands, the root $r$ of the high word of the exact sum of
/// squares and the remainder $\rho$, so that $\sqrt{x^2 + y^2}$ is the
/// double word $(r, \rho/(2r))$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn norm<M: Multiplier>(left: f64, right: f64) -> (f64, f64) {
    let (sum, low) = M::sum_of_squares(left, right);
    let root = Root::sqrt(sum);
    (root, M::exact_mul_add(-root, root, sum) + low)
}

/// C11 Annex G (G.6.4.2) values of the square root at zeros, infinities, and
/// NaN.
#[cold]
fn special_root(re: f64, im: f64) -> Complex<f64> {
    let (real, imaginary) = if im.is_infinite() {
        (f64::INFINITY, im)
    } else if re.is_nan() {
        (f64::NAN, f64::NAN)
    } else if re.is_infinite() {
        match (re > 0.0, im.is_nan()) {
            (true, true) => (f64::INFINITY, f64::NAN),
            (false, true) => (f64::NAN, f64::INFINITY),
            (true, false) => (f64::INFINITY, 0.0_f64.copysign(im)),
            (false, false) => (0.0, f64::INFINITY.copysign(im)),
        }
    } else if im.is_nan() {
        (f64::NAN, f64::NAN)
    } else {
        (0.0, im)
    };
    Complex {
        re: real,
        im: imaginary,
    }
}
