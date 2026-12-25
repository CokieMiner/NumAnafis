//! Complex quotients
//! $(a+bi)/(c+di) = ((ac + bd) + (bc - ad)i)/(c^2 + d^2)$ with componentwise
//! error bounds.
//!
//! Binary64 forms both numerators and the denominator as exact double words
//! (error-free products and sums), divides once by the denominator's high
//! word, and corrects the quotient with its remainder. Operands outside
//! $[2^{-200}, 2^{200}]$ scale each sum of products by a power of two;
//! infinite, NaN, and zero-denominator operands follow C11 Annex G. Binary32
//! evaluates the quotient in binary64, where the products are exact. The
//! reciprocal is the quotient with the exact numerators $c$ and $-d$. The
//! proofs are in `quotient.md`.

use core::hint::select_unpredictable;

use crate::types::Complex;

use super::{Binary, Kernel, Multiplier};

/// Componentwise-accurate complex quotient and reciprocal.
pub trait ComplexQuotient {
    /// `self / other`.
    fn quotient(self, other: Self) -> Self;

    /// `1 / self`, as $\bar z / |z|^2$: each component carries the sign of
    /// the conjugate's component, zeros included.
    fn reciprocal(self) -> Self;
}

impl ComplexQuotient for Complex<f64> {
    #[inline]
    fn quotient(self, other: Self) -> Self {
        Binary64Quotient::evaluate(self, other, ())
    }

    #[inline]
    fn reciprocal(self) -> Self {
        let Self { re, im } = Binary64Reciprocal::evaluate(self, (), ());
        Self {
            re: re.copysign(self.re),
            im: im.copysign(-self.im),
        }
    }
}

/// Binary32 operands give exact binary64 products; each binary64 sum and the
/// division round once, and narrowing rounds the result.
impl ComplexQuotient for Complex<f32> {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 component to nearest binary32"
    )]
    #[cfg_attr(
        feature = "std",
        expect(
            clippy::suboptimal_flops,
            reason = "The products are exact; each sum is rounded once"
        )
    )]
    #[inline]
    fn quotient(self, other: Self) -> Self {
        let (a, b) = (f64::from(self.re), f64::from(self.im));
        let (c, d) = (f64::from(other.re), f64::from(other.im));
        let denominator = c * c + d * d;
        let textbook = ((a * c + b * d) / denominator, (b * c - a * d) / denominator);
        let (re, im) = if textbook.0.is_nan() && textbook.1.is_nan() {
            infinite_quotient(a, b, c, d)
        } else {
            textbook
        };
        Self {
            re: re as f32,
            im: im as f32,
        }
    }

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 component to nearest binary32"
    )]
    #[cfg_attr(
        feature = "std",
        expect(
            clippy::suboptimal_flops,
            reason = "The squares are exact; the sum is rounded once"
        )
    )]
    #[inline]
    fn reciprocal(self) -> Self {
        let (c, d) = (f64::from(self.re), f64::from(self.im));
        let denominator = c * c + d * d;
        let (re, im) = if denominator != 0.0 && denominator.is_finite() {
            let inverse = 1.0 / denominator;
            (c * inverse, -d * inverse)
        } else {
            infinite_quotient(1.0, 0.0, c, d)
        };
        Self {
            re: (re as f32).copysign(self.re),
            im: (im as f32).copysign(-self.im),
        }
    }
}

/// Binary64 quotient, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Quotient;

impl Kernel for Binary64Quotient {
    type First = Complex<f64>;
    type Second = Complex<f64>;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(left: Complex<f64>, right: Complex<f64>, (): ()) -> Complex<f64> {
        let Complex { re: a, im: b } = left;
        let Complex { re: c, im: d } = right;
        // Zero, or a magnitude in [2^-200, 2^200], with a nonzero denominator.
        let ab = a.to_bits() & 0x7fff_ffff_ffff_ffff;
        let bb = b.to_bits() & 0x7fff_ffff_ffff_ffff;
        let cb = c.to_bits() & 0x7fff_ffff_ffff_ffff;
        let db = d.to_bits() & 0x7fff_ffff_ffff_ffff;
        let largest = ab.max(bb).max(cb.max(db));
        let smallest = ab
            .wrapping_sub(1)
            .min(bb.wrapping_sub(1))
            .min(cb.wrapping_sub(1).min(db.wrapping_sub(1)));
        if largest <= 0x4c70_0000_0000_0000 && smallest >= 0x336f_ffff_ffff_ffff && (cb | db) != 0 {
            let denominator = M::sum_of_squares(c, d);
            let inverse = 1.0 / denominator.0;
            let (re_numerator, re_textbook) = double_word_sum::<M>(a, c, b, d);
            let (im_numerator, im_textbook) = double_word_sum::<M>(b, c, -a, d);
            let re = M::divide(re_numerator, denominator, inverse);
            let im = M::divide(im_numerator, denominator, inverse);
            // A zero component has an exact zero numerator, whose IEEE sign is
            // that of the rounded products' sum.
            Complex {
                re: select_unpredictable(re == 0.0, 0.0_f64.copysign(re_textbook), re),
                im: select_unpredictable(im == 0.0, 0.0_f64.copysign(im_textbook), im),
            }
        } else {
            ExtremeQuotient::evaluate_cold(Complex { re: a, im: b }, Complex { re: c, im: d }, ())
        }
    }
}

/// Binary64 reciprocal, instantiated per `Multiplier`: the quotient with the
/// exact numerators $c$ and $-d$.
#[derive(Clone, Copy, Debug)]
struct Binary64Reciprocal;

impl Kernel for Binary64Reciprocal {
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
        let Complex { re, im } = value;
        // Each component zero or in [2^-200, 2^200], not both zero.
        let real = re.to_bits() & 0x7fff_ffff_ffff_ffff;
        let imaginary = im.to_bits() & 0x7fff_ffff_ffff_ffff;
        let largest = real.max(imaginary);
        let smallest = real.wrapping_sub(1).min(imaginary.wrapping_sub(1));
        if largest <= 0x4c70_0000_0000_0000 && largest != 0 && smallest >= 0x336f_ffff_ffff_ffff {
            let denominator = M::sum_of_squares(re, im);
            let inverse = 1.0 / denominator.0;
            Complex {
                re: M::divide((re, 0.0), denominator, inverse),
                im: M::divide((-im, 0.0), denominator, inverse),
            }
        } else {
            ExtremeQuotient::evaluate_cold(Complex { re: 1.0, im: 0.0 }, value, ())
        }
    }
}

/// Operands outside the moderate range: scaled double words for finite
/// operands over a nonzero denominator, Annex G otherwise.
#[derive(Clone, Copy, Debug)]
struct ExtremeQuotient;

impl Kernel for ExtremeQuotient {
    type First = Complex<f64>;
    type Second = Complex<f64>;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(left: Complex<f64>, right: Complex<f64>, (): ()) -> Complex<f64> {
        let Complex { re: a, im: b } = left;
        let Complex { re: c, im: d } = right;
        let finite = a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite();
        if !finite || (c == 0.0 && d == 0.0) {
            let (re, im) = infinite_quotient(a, b, c, d);
            return Complex { re, im };
        }
        let (denominator_high, denominator_low, denominator_exponent) =
            scaled_double_word::<M>(c, c, d, d);
        let denominator = (denominator_high, denominator_low);
        let inverse = 1.0 / denominator_high;
        let component = |(high, low, exponent): (f64, f64, i64)| {
            if high == 0.0 {
                high
            } else {
                M::divide((high, low), denominator, inverse).scale(exponent - denominator_exponent)
            }
        };
        Complex {
            re: component(scaled_double_word::<M>(a, c, b, d)),
            im: component(scaled_double_word::<M>(b, c, -a, d)),
        }
    }
}

/// $ab + cd = (h + l) 2^E$ for finite operands of any magnitude, with
/// $|h| < 8$. A product below $2^{-598}$ of the other is dropped; otherwise
/// both are scaled so the larger lies in $[1, 4)$ and summed exactly into a
/// double word. Exact zeros return the signed zero of $ab + cd$.
#[cfg_attr(
    feature = "std",
    expect(
        clippy::suboptimal_flops,
        reason = "With both products zero the sum of signed zeros is exact"
    )
)]
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn scaled_double_word<M: Multiplier>(a: f64, b: f64, c: f64, d: f64) -> (f64, f64, i64) {
    let first_zero = a == 0.0 || b == 0.0;
    let second_zero = c == 0.0 || d == 0.0;
    if first_zero && second_zero {
        return (a * b + c * d, 0.0, 0);
    }
    let exponents = [a, b, c, d].map(|value| if value == 0.0 { 0 } else { value.exponent() });
    let [a_exponent, b_exponent, c_exponent, d_exponent] = exponents;
    let first = if first_zero {
        i64::MIN
    } else {
        a_exponent + b_exponent
    };
    let second = if second_zero {
        i64::MIN
    } else {
        c_exponent + d_exponent
    };
    let top = first.max(second);
    if first.min(second) < top - 600 {
        let (high, low) = if first > second {
            M::two_product(a.scale(-a_exponent), b.scale(-b_exponent))
        } else {
            M::two_product(c.scale(-c_exponent), d.scale(-d_exponent))
        };
        return (high, low, top);
    }
    let ((high, low), _) = double_word_sum::<M>(
        a.scale(-a_exponent),
        b.scale(first - top - b_exponent),
        c.scale(-c_exponent),
        d.scale(second - top - d_exponent),
    );
    (high, low, top)
}

/// $ab + cd$ as a double word `(h, l)`: the four words of the exact products
/// are summed with error-free sums, and only the low words round. Also the
/// sum of the rounded products, $\operatorname{RN}(\operatorname{RN}(ab) + \operatorname{RN}(cd))$,
/// which is the IEEE value of an exact zero.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn double_word_sum<M: Multiplier>(a: f64, b: f64, c: f64, d: f64) -> ((f64, f64), f64) {
    let (first, first_error) = M::two_product(a, b);
    let (second, second_error) = M::two_product(c, d);
    let (sum, sum_error) = first.two_sum(second);
    let (errors, errors_error) = first_error.two_sum(second_error);
    let (high, high_error) = sum.two_sum(errors);
    ((high, high_error + (sum_error + errors_error)), sum)
}

/// The textbook quotient with C11 Annex G (G.5.1) recovery of infinities and
/// zeros: a nonzero finite or infinite value over zero is infinite, infinite
/// over finite is infinite, and finite over infinite is zero.
#[cold]
#[inline(never)]
#[cfg_attr(
    feature = "std",
    expect(
        clippy::suboptimal_flops,
        reason = "Annex G specifies the separately rounded textbook formula"
    )
)]
fn infinite_quotient(a: f64, b: f64, c: f64, d: f64) -> (f64, f64) {
    let denominator = c * c + d * d;
    let textbook = ((a * c + b * d) / denominator, (b * c - a * d) / denominator);
    if !(textbook.0.is_nan() && textbook.1.is_nan()) {
        return textbook;
    }
    let unit = |value: f64| f64::copysign(if value.is_infinite() { 1.0 } else { 0.0 }, value);
    if denominator == 0.0 && !(a.is_nan() && b.is_nan()) {
        let infinity = f64::copysign(f64::INFINITY, c);
        (infinity * a, infinity * b)
    } else if (a.is_infinite() || b.is_infinite()) && c.is_finite() && d.is_finite() {
        let (re, im) = (unit(a), unit(b));
        (
            f64::INFINITY * (re * c + im * d),
            f64::INFINITY * (im * c - re * d),
        )
    } else if (c.is_infinite() || d.is_infinite()) && a.is_finite() && b.is_finite() {
        let (re, im) = (unit(c), unit(d));
        (0.0 * (a * re + b * im), 0.0 * (b * re - a * im))
    } else {
        textbook
    }
}
