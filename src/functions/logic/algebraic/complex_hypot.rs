//! Complex `hypot`: $\sqrt{z^2 + w^2}$ with the principal root.
//!
//! For $z = a + ib$ and $w = c + id$, $z^2 + w^2 = X + iY$ with
//! $X = a^2 + c^2 - (b^2 + d^2)$ and $Y = 2(ab + cd)$. Binary64 forms both as
//! double words from exact products and `TwoSum`s, and takes the root of the
//! double words with `SquareRoot::parts`. Where a part cancels below $2^{-12}$
//! of its terms (and $X$ is not small against $Y$), where a component is
//! outside $[2^{-190}, 2^{190}]$, or at the branch points $w = \pm iz$,
//! `Accumulator` forms $X$ and $Y$ exactly, and the root runs on them scaled
//! by a power of four. On the real axis the result is the real `hypot`.
//! Binary32 widens the components: $Y = 2(ab + cd)$ rounds once, and
//! $X = \operatorname{Re}(uv)$ with $u = z + iw$ and $v = z - iw$ is within a
//! few ulps of $|u||v| = |Q|$; the root is the textbook formula in binary64,
//! narrowed once. The proofs are in `complex_hypot.md`.

use core::hint::select_unpredictable;

use crate::types::Complex;

use super::{
    Accumulator, Binary, ComplexNorm, Dekker, Hypotenuse, Kernel, Multiplier, Root, SquareRoot,
};

/// $2^{-190}$ and $2^{190}$ as words: the fast path takes components zero or
/// between them.
const LEAST: u64 = 0x3410_0000_0000_0000;
const SPAN: u64 = 0x17c0_0000_0000_0000;

/// $2^{-12}$: a part of $z^2 + w^2$ that cancels below this fraction of its
/// terms is formed exactly.
const CANCELLATION: f64 = f64::from_bits(0x3f30_0000_0000_0000);

/// $2^{-450}$: a scaled part below it is dropped from the norm.
const NEGLIGIBLE: f64 = f64::from_bits(0x23d0_0000_0000_0000);

/// The complex `hypot` of one native format.
pub trait ComplexHypotenuse: Sized {
    /// $\sqrt{z^2 + w^2}$ with the principal root ($\operatorname{Re} \ge 0$).
    /// On the real axis it is the real `hypot`, with a zero imaginary part
    /// signed as the IEEE sum of the zeros $ab$ and $cd$; infinite and NaN
    /// components give the principal root of $z \cdot z + w \cdot w$ with the
    /// operators' special values.
    fn hypot(self, other: Self) -> Self;
}

impl ComplexHypotenuse for Complex<f64> {
    #[inline]
    fn hypot(self, other: Self) -> Self {
        Binary64ComplexHypot::evaluate(self, other, ())
    }
}

impl ComplexHypotenuse for Complex<f32> {
    #[inline]
    fn hypot(self, other: Self) -> Self {
        Binary32ComplexHypot::evaluate(self, other, ())
    }
}

/// Binary64 complex `hypot`, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexHypot;

impl Kernel for Binary64ComplexHypot {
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
        fast::<M>(left, right).unwrap_or_else(|| complete(left, right))
    }
}

/// The root for components zero or in $[2^{-190}, 2^{190}]$, off the real
/// axis, or `None` where $X$ or $Y$ must be formed exactly.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn fast<M: Multiplier>(left: Complex<f64>, right: Complex<f64>) -> Option<Complex<f64>> {
    let [a, b, c, d] = [left.re, left.im, right.re, right.im];
    let ab = a.to_bits() & 0x7fff_ffff_ffff_ffff;
    let bb = b.to_bits() & 0x7fff_ffff_ffff_ffff;
    let cb = c.to_bits() & 0x7fff_ffff_ffff_ffff;
    let db = d.to_bits() & 0x7fff_ffff_ffff_ffff;
    let largest = ab.max(bb).max(cb.max(db));
    let smallest = ab
        .wrapping_sub(1)
        .min(bb.wrapping_sub(1))
        .min(cb.wrapping_sub(1).min(db.wrapping_sub(1)));
    if largest > LEAST + SPAN || smallest < LEAST - 1 || (bb | db) == 0 {
        return None;
    }
    // Y/2 = ab + cd: the rounded products' sum, its TwoSum error, and the
    // products' errors.
    let (first, first_error) = M::two_product(a, b);
    let (second, second_error) = M::two_product(c, d);
    let (imaginary, imaginary_error) = first.two_sum(second);
    let imaginary_rest = imaginary_error + (first_error + second_error);
    // X = (a^2 + c^2) - (b^2 + d^2) from the two double-word sums of squares.
    let (positive, positive_low) = M::sum_of_squares(a, c);
    let (negative, negative_low) = M::sum_of_squares(b, d);
    let (real, real_error) = positive.two_sum(-negative);
    let real_rest = real_error + (positive_low - negative_low);
    let terms = CANCELLATION * (positive + negative);
    let accepted = (imaginary.abs() >= CANCELLATION * (first.abs() + second.abs()))
        & ((real.abs() >= terms) | (imaginary.abs() >= terms));
    if !accepted
        && !(imaginary_error == 0.0
            && first_error == 0.0
            && second_error == 0.0
            && (real.abs() >= terms || imaginary.abs() >= terms))
    {
        return None;
    }
    // Fast2Sum for Y (|imaginary| dominates its rest, or the rest is zero, so
    // `half_low` is already within 0.5 ulp <= u of `half` for `SquareRoot::parts`),
    // TwoSum for X, which may be small against Y.
    let (half, half_low) = imaginary.fast_two_sum(imaginary_rest);
    let (real_high, real_low) = real.two_sum(real_rest);
    let (doubled, doubled_low) = (half + half, half_low + half_low);
    let modulus = (
        doubled.abs(),
        select_unpredictable(doubled < 0.0, -doubled_low, doubled_low),
    );
    let along = (
        real_high.abs(),
        select_unpredictable(real_high < 0.0, -real_low, real_low),
    );
    let ([large, small, _], _) = SquareRoot::parts::<M, true>(along, modulus, modulus);
    Some(SquareRoot::orient(
        real_high,
        imaginary,
        large.0 + large.1,
        small.0 + small.1,
    ))
}

/// Every operand `fast` leaves, with `Dekker`: the real axis, infinite and NaN
/// components, and otherwise $X$ and $Y$ formed exactly and scaled by
/// $4^{-h}$ so that the larger lies in $[1, 4)$.
#[cold]
#[inline(never)]
fn complete(left: Complex<f64>, right: Complex<f64>) -> Complex<f64> {
    let [a, b, c, d] = [left.re, left.im, right.re, right.im];
    if b == 0.0 && d == 0.0 {
        return Complex {
            re: Hypotenuse::hypot(a, c),
            im: Dekker::mul_add(0.0_f64.copysign(c), d, 0.0_f64.copysign(a) * b),
        };
    }
    if !(a.is_finite() && b.is_finite() && c.is_finite() && d.is_finite()) {
        return ComplexNorm::sqrt(left * left + right * right);
    }
    let mut real = Accumulator::new();
    real.add(a, a, 0);
    real.add(-b, b, 0);
    real.add(c, c, 0);
    real.add(-d, d, 0);
    let mut imaginary = Accumulator::new();
    imaginary.add(a, b, 1);
    imaginary.add(c, d, 1);
    // The IEEE sum RN(ab) + RN(cd) of an exact zero Y: +0 unless both
    // products are -0 (and +0 when they overflow to opposite infinities).
    let (first, second) = (a * b, c * d);
    let zero = if first == 0.0 { first + second } else { 0.0 };
    let Some(exponent) = real.exponent().max(imaginary.exponent()) else {
        return Complex { re: 0.0, im: zero };
    };
    let half = exponent.div_euclid(2);
    let (along, along_low) = real.pair(-2 * half);
    let kept = if along.abs() < NEGLIGIBLE {
        (0.0, 0.0)
    } else if along < 0.0 {
        (-along, -along_low)
    } else {
        (along, along_low)
    };
    // A part below 2^-450 of the larger moves |Q| and T by less than 2^-899
    // of them and is dropped from the norm; Y still divides 2T, scaled to
    // [1, 2) by its own exponent, which also gives its sign.
    let magnitude = |high: f64, low: f64| {
        if high < 0.0 {
            (-high, -low)
        } else {
            (high, low)
        }
    };
    let (norm, numerator, sign, shift) =
        imaginary
            .exponent()
            .map_or(((0.0, 0.0), (0.0, 0.0), zero, half), |own| {
                let (across, across_low) = imaginary.pair(-2 * half);
                let (scaled, scaled_low) = imaginary.pair(-own);
                if across.abs() < NEGLIGIBLE {
                    (
                        (0.0, 0.0),
                        magnitude(scaled, scaled_low),
                        scaled,
                        own - half,
                    )
                } else {
                    let modulus = magnitude(across, across_low);
                    (modulus, modulus, across, half)
                }
            });
    let ([large, small, _], _) = SquareRoot::parts::<Dekker, true>(kept, norm, numerator);
    SquareRoot::orient(
        along,
        sign,
        (large.0 + large.1).scale(half),
        (small.0 + small.1).scale(shift),
    )
}

/// Binary32 complex `hypot` in binary64, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexHypot;

impl Kernel for Binary32ComplexHypot {
    type First = Complex<f32>;
    type Second = Complex<f32>;
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 part to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(left: Complex<f32>, right: Complex<f32>, (): ()) -> Complex<f32> {
        let ab = left.re.to_bits() & 0x7fff_ffff;
        let bb = left.im.to_bits() & 0x7fff_ffff;
        let cb = right.re.to_bits() & 0x7fff_ffff;
        let db = right.im.to_bits() & 0x7fff_ffff;
        // Finite components off the real axis; the products of binary32
        // values are exact.
        if ab.max(bb).max(cb.max(db)) < 0x7f80_0000 && (bb | db) != 0 {
            let (a, b, c, d) = (
                f64::from(left.re),
                f64::from(left.im),
                f64::from(right.re),
                f64::from(right.im),
            );
            let imaginary = 2.0 * M::mul_add(a, b, c * d);
            let real = M::sum_of_products(a - d, a + d, -(b + c), b - c);
            let norm = Root::sqrt(M::mul_add(real, real, imaginary * imaginary));
            if norm != 0.0 {
                let sum = real.abs() + norm;
                let root = Root::sqrt(sum * 0.5);
                let small = imaginary.abs() / (root + root);
                let parts = SquareRoot::orient(real, imaginary, root, small);
                return Complex {
                    re: parts.re as f32,
                    im: parts.im as f32,
                };
            }
        }
        extreme_binary32(left, right)
    }
}

/// Binary32 operands the fast path leaves: the real axis (the binary32
/// `hypot`), the branch points, and infinite or NaN components (the binary64
/// kernel, narrowed).
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Narrowing rounds each binary64 component to nearest binary32"
)]
#[cold]
#[inline(never)]
fn extreme_binary32(left: Complex<f32>, right: Complex<f32>) -> Complex<f32> {
    if left.im == 0.0 && right.im == 0.0 {
        return Complex {
            re: Hypotenuse::hypot(left.re, right.re),
            im: Dekker::mul_add(
                0.0_f32.copysign(right.re),
                right.im,
                0.0_f32.copysign(left.re) * left.im,
            ),
        };
    }
    let wide = Binary64ComplexHypot::evaluate(
        Complex {
            re: f64::from(left.re),
            im: f64::from(left.im),
        },
        Complex {
            re: f64::from(right.re),
            im: f64::from(right.im),
        },
        (),
    );
    Complex {
        re: wide.re as f32,
        im: wide.im as f32,
    }
}
