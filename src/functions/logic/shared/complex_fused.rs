//! Complex fused multiply-add $(a+bi)(c+di) + (e+fi)$ with componentwise
//! error bounds: $x = ac - bd + e$, $y = ad + bc + f$.
//!
//! Binary64 runs a branchless Level-1 fast path in lockstep over both
//! components and accepts the result when both outputs lie in
//! $[2^{-900}, 2^{1000}]$ and exceed $2^{-16}$ of their larger product. Any
//! overflow, NaN, infinite operand, subnormal output, exact zero, or deeper
//! cancellation (Level-2 above $2^{-66}$ of the larger product) falls through
//! to a cold helper backed by exact integer summation (`Scaled`). Binary32
//! widens to binary64 and evaluates both components in lockstep, outlining
//! exact zeros and nonfinite cases. The proofs are in `complex_fused.md`.

use crate::types::Complex;

use super::{Binary, ComplexProduct, Kernel, Multiplier, Scaled};

/// $2^{1000}$: upper bound on $|re| + |im|$ for the fast path (keeps
/// $|re| \cdot 2^{16}$ and $|im| \cdot 2^{16}$ finite and propagates NaN).
const HI_OUT: f64 = f64::from_bits(0x7e70_0000_0000_0000);

/// $2^{-884} = 2^{-900} \cdot 2^{16}$: product-magnitude floor so the single
/// test $|r| \cdot 2^{16} > \max(P, 2^{-884})$ simultaneously proves
/// $|r| > 2^{-16} P$ and $|r| > 2^{-900}$.
const FLOOR_SCALED: f64 = f64::from_bits(0x08b0_0000_0000_0000);

/// Componentwise-accurate complex fused multiply-add.
pub trait ComplexFused {
    /// `self * multiplier + addend`.
    fn mul_add(self, multiplier: Self, addend: Self) -> Self;
}

impl ComplexFused for Complex<f64> {
    #[inline]
    fn mul_add(self, multiplier: Self, addend: Self) -> Self {
        Binary64Fused::evaluate(self, multiplier, addend)
    }
}

/// The binary32 products are exact in binary64; two error-free sums leave one
/// binary64 rounding before narrowing. Both components run in lockstep with
/// non-short-circuiting checks so LLVM SLP-vectorizes the `TwoSum` stages;
/// exact zeros and nonfinite outcomes are outlined.
impl ComplexFused for Complex<f32> {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 component to nearest binary32"
    )]
    #[inline]
    fn mul_add(self, multiplier: Self, addend: Self) -> Self {
        let (a, b) = (f64::from(self.re), f64::from(self.im));
        let (c, d) = (f64::from(multiplier.re), f64::from(multiplier.im));
        let (add_re, add_im) = (f64::from(addend.re), f64::from(addend.im));
        let (first_re, first_im) = (a * c, a * d);
        let (second_re, second_im) = (-b * d, b * c);
        let (sum_re, sum_re_err) = first_re.two_sum(second_re);
        let (sum_im, sum_im_err) = first_im.two_sum(second_im);
        let (high_re, high_re_err) = sum_re.two_sum(add_re);
        let (high_im, high_im_err) = sum_im.two_sum(add_im);
        let re = high_re + (high_re_err + sum_re_err);
        let im = high_im + (high_im_err + sum_im_err);
        if (re.abs() + im.abs()).is_finite() && re != 0.0 && im != 0.0 {
            Self {
                re: re as f32,
                im: im as f32,
            }
        } else {
            fallback_binary32(self, multiplier, addend, re, im)
        }
    }
}

/// Exact zeros and nonfinite components for binary32 complex `mul_add`.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Narrowing rounds each finite binary64 component to nearest binary32"
)]
#[cfg_attr(
    feature = "std",
    expect(
        clippy::suboptimal_flops,
        reason = "Exact zero sum requires IEEE signed-zero addition of the exact products"
    )
)]
#[cold]
#[inline(never)]
fn fallback_binary32(
    value: Complex<f32>,
    multiplier: Complex<f32>,
    addend: Complex<f32>,
    re: f64,
    im: f64,
) -> Complex<f32> {
    let (a, b) = (f64::from(value.re), f64::from(value.im));
    let (c, d) = (f64::from(multiplier.re), f64::from(multiplier.im));
    let signed_re = if re == 0.0 {
        (a * c + (-b) * d) + f64::from(addend.re)
    } else {
        re
    };
    let signed_im = if im == 0.0 {
        (a * d + b * c) + f64::from(addend.im)
    } else {
        im
    };
    if signed_re.is_finite() && signed_im.is_finite() {
        Complex {
            re: signed_re as f32,
            im: signed_im as f32,
        }
    } else if [value.re, value.im, multiplier.re, multiplier.im]
        .iter()
        .all(|component| component.is_finite())
    {
        // A component is nonfinite only through its own addend, which is its
        // exact value; the other component keeps its bound.
        Complex {
            re: if signed_re.is_finite() {
                signed_re as f32
            } else {
                addend.re
            },
            im: if signed_im.is_finite() {
                signed_im as f32
            } else {
                addend.im
            },
        }
    } else {
        ComplexProduct::product(value, multiplier) + addend
    }
}

/// Binary64 fused multiply-add, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Fused;

impl Kernel for Binary64Fused {
    type First = Complex<f64>;
    type Second = Complex<f64>;
    type Third = Complex<f64>;
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        value: Complex<f64>,
        multiplier: Complex<f64>,
        addend: Complex<f64>,
    ) -> Complex<f64> {
        let Complex { re: a, im: b } = value;
        let Complex { re: c, im: d } = multiplier;
        let Complex {
            re: add_re,
            im: add_im,
        } = addend;
        let level1 = |x1: f64, y1: f64, x2: f64, y2: f64, add: f64| {
            let (p1, p1_err) = M::two_product(x1, y1);
            let (p2, p2_err) = M::two_product(x2, y2);
            let (sum, sum_err) = p1.two_sum(p2);
            let (high, high_err) = sum.two_sum(add);
            let component = high + ((high_err + sum_err) + (p1_err + p2_err));
            let (ap1, ap2) = (p1.abs(), p2.abs());
            let max_p = if ap1 > ap2 { ap1 } else { ap2 };
            let floor = if max_p > FLOOR_SCALED {
                max_p
            } else {
                FLOOR_SCALED
            };
            (component, floor)
        };
        let (re, floor_re) = level1(a, c, -b, d, add_re);
        let (im, floor_im) = level1(a, d, b, c, add_im);
        let scale = f64::from_bits(0x40f0_0000_0000_0000);
        let (abs_re, abs_im) = (re.abs(), im.abs());
        if (abs_re + abs_im) <= HI_OUT && abs_re * scale > floor_re && abs_im * scale > floor_im {
            Complex { re, im }
        } else {
            FallbackBinary64::evaluate_cold(value, multiplier, addend)
        }
    }
}

/// Cold handler for binary64 `mul_add`: exact zeros, Level-2 cancellation
/// refinement (down to $2^{-66}$ of the larger product), exact `Scaled::sum`
/// rounding, and nonfinite recovery.
#[derive(Clone, Copy, Debug)]
struct FallbackBinary64;

impl Kernel for FallbackBinary64 {
    type First = Complex<f64>;
    type Second = Complex<f64>;
    type Third = Complex<f64>;
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        value: Complex<f64>,
        multiplier: Complex<f64>,
        addend: Complex<f64>,
    ) -> Complex<f64> {
        let Complex { re: a, im: b } = value;
        let Complex { re: c, im: d } = multiplier;
        if ![a, b, c, d].iter().all(|component| component.is_finite()) {
            return ComplexProduct::product(value, multiplier) + addend;
        }
        let [first, second, third, fourth, fifth, sixth] = [a, b, c, d, addend.re, addend.im]
            .map(|component| component.to_bits() & 0x7fff_ffff_ffff_ffff);
        let largest = first
            .max(second)
            .max(third.max(fourth))
            .max(fifth.max(sixth));
        let smallest = first
            .wrapping_sub(1)
            .min(second.wrapping_sub(1))
            .min(third.wrapping_sub(1).min(fourth.wrapping_sub(1)))
            .min(fifth.wrapping_sub(1).min(sixth.wrapping_sub(1)));
        let moderate = largest <= 0x58f0_0000_0000_0000 && smallest >= 0x26ef_ffff_ffff_ffff;
        Complex {
            re: if !addend.re.is_finite() {
                addend.re
            } else if moderate {
                refine_or_exact::<M>(a, c, -b, d, addend.re)
            } else {
                exact_component(a, c, -b, d, addend.re)
            },
            im: if !addend.im.is_finite() {
                addend.im
            } else if moderate {
                refine_or_exact::<M>(a, d, b, c, addend.im)
            } else {
                exact_component(a, d, b, c, addend.im)
            },
        }
    }
}

/// Level-1, Level-2, and exact `Scaled` fallback for one moderate component
/// $ab + cd + e$ (including exact zero factors or addends).
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn refine_or_exact<M: Multiplier>(a: f64, b: f64, c: f64, d: f64, addend: f64) -> f64 {
    let (first, first_error) = M::two_product(a, b);
    let (second, second_error) = M::two_product(c, d);
    let (sum, sum_error) = first.two_sum(second);
    let (high, high_error) = sum.two_sum(addend);
    let result = high + ((high_error + sum_error) + (first_error + second_error));
    let (first_magnitude, second_magnitude) = (first.abs(), second.abs());
    let kept = |val: f64, scale: f64| {
        let scaled = val.abs() * scale;
        scaled > first_magnitude && scaled > second_magnitude
    };
    if kept(result, f64::from_bits(0x40f0_0000_0000_0000)) {
        return result;
    }
    if first == 0.0 && second == 0.0 {
        return high;
    }
    let (errors, errors_error) = first_error.two_sum(second_error);
    let (middle, middle_error) = sum_error.two_sum(errors);
    let (top, top_error) = high.two_sum(middle);
    let refined = top + ((top_error + high_error) + (middle_error + errors_error));
    if kept(refined, f64::from_bits(0x4410_0000_0000_0000)) {
        refined
    } else if (top.to_bits()
        | top_error.to_bits()
        | high_error.to_bits()
        | middle_error.to_bits()
        | errors_error.to_bits())
        << 1
        == 0
    {
        0.0
    } else {
        exact_component(a, b, c, d, addend)
    }
}

/// $\operatorname{RN}(ab + cd + e)$ for finite operands, summed exactly in
/// integers. With both products zero the IEEE sum of the signed terms is exact.
#[cfg_attr(
    feature = "std",
    expect(
        clippy::suboptimal_flops,
        reason = "With both products zero the sum of signed zeros is exact"
    )
)]
fn exact_component(a: f64, b: f64, c: f64, d: f64, addend: f64) -> f64 {
    if (a == 0.0 || b == 0.0) && (c == 0.0 || d == 0.0) {
        return (a * b + c * d) + addend;
    }
    Scaled::sum([
        Scaled::product(a, b),
        Scaled::product(c, d),
        Scaled::float(addend),
    ])
    .round()
}
