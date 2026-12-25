//! Hyperbolic functions: $\sinh$, $\cosh$, $\tanh$, $\coth$,
//! $\operatorname{sech}$, and $\operatorname{csch}$.
//!
//! For $a = |x|$ the reduction of `exp.rs` writes $a = k\ln 2/128 + r$ with
//! $k = 128m + j$ and $-k = 128m' + j'$. With $T$ and $T'$ the entries
//! $2^{j/128}$ and $2^{j'/128}$ of its table, one reduction gives both
//! $e^a/2 = 2^m A e^r$ and $e^{-a}/2 = 2^m B e^{-r}$ for $A = T/2$ and
//! $B = 2^{m' - m - 1}T'$. Binary64 keeps $r$ as the exact $a - kL_{1}$ plus a
//! rounded low word and forms $2^{-m}\sinh a = (A - B) + (A + B)r + \ldots$ and
//! $2^{-m}\cosh a = (A + B) + (A - B)r + \ldots$, each as the fused high word
//! with its residual plus a rounded correction; quotients start from the
//! inverse of the divisor's high word, corrected by its low word, and finish
//! with a remainder correction. Binary32 evaluates the same identities in
//! binary64 with the entries $2^{j/32}$ and rounds once to binary32. The proofs
//! are in `sinh.md`, and `sinh.py` certifies the weights, the error
//! sums, and the overflow margins.

use super::{Binary, Kernel, Multiplier, SHIFT, Tables};

/// The function a hyperbolic kernel evaluates.
const SINE: u8 = 0;
const COSINE: u8 = 1;
const TANGENT: u8 = 2;
const COTANGENT: u8 = 3;
const SECANT: u8 = 4;
const COSECANT: u8 = 5;

/// Hyperbolic functions of one native format.
pub trait Hyperbolic: Sized {
    /// $\sinh x$.
    fn sinh(self) -> Self;

    /// $\cosh x$.
    fn cosh(self) -> Self;

    /// $\sinh x$ and $\cosh x$ from one reduction.
    fn sinh_cosh(self) -> (Self, Self);

    /// $\tanh x$.
    fn tanh(self) -> Self;

    /// $\coth x = \cosh x/\sinh x$; $\pm\infty$ at $\pm 0$.
    fn coth(self) -> Self;

    /// $\operatorname{sech} x = 1/\cosh x$.
    fn sech(self) -> Self;

    /// $\operatorname{csch} x = 1/\sinh x$; $\pm\infty$ at $\pm 0$.
    fn csch(self) -> Self;
}

/// Each function rounds the binary64 value of `sinh.md` once to
/// binary32.
impl Hyperbolic for f32 {
    #[inline]
    fn sinh(self) -> Self {
        Binary32Hyperbolic::<SINE>::evaluate(self, (), ())
    }

    #[inline]
    fn cosh(self) -> Self {
        Binary32Hyperbolic::<COSINE>::evaluate(self, (), ())
    }

    #[inline]
    fn sinh_cosh(self) -> (Self, Self) {
        Binary32HyperbolicPair::evaluate(self, (), ())
    }

    #[inline]
    fn tanh(self) -> Self {
        Binary32Hyperbolic::<TANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn coth(self) -> Self {
        Binary32Hyperbolic::<COTANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn sech(self) -> Self {
        Binary32Hyperbolic::<SECANT>::evaluate(self, (), ())
    }

    #[inline]
    fn csch(self) -> Self {
        Binary32Hyperbolic::<COSECANT>::evaluate(self, (), ())
    }
}

impl Hyperbolic for f64 {
    #[inline]
    fn sinh(self) -> Self {
        Binary64Hyperbolic::<SINE>::evaluate(self, (), ())
    }

    #[inline]
    fn cosh(self) -> Self {
        Binary64Hyperbolic::<COSINE>::evaluate(self, (), ())
    }

    #[inline]
    fn sinh_cosh(self) -> (Self, Self) {
        Binary64HyperbolicPair::evaluate(self, (), ())
    }

    #[inline]
    fn tanh(self) -> Self {
        Binary64Hyperbolic::<TANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn coth(self) -> Self {
        Binary64Hyperbolic::<COTANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn sech(self) -> Self {
        Binary64Hyperbolic::<SECANT>::evaluate(self, (), ())
    }

    #[inline]
    fn csch(self) -> Self {
        Binary64Hyperbolic::<COSECANT>::evaluate(self, (), ())
    }
}

/// A binary64 hyperbolic function, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Hyperbolic<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64Hyperbolic<FUNCTION> {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        // |a| below 708 (tanh, coth: 22); coth and csch from 2^-500, tanh too.
        let bits = x.to_bits();
        let magnitude = bits & 0x7fff_ffff_ffff_ffff;
        let (low, high) = match FUNCTION {
            TANGENT | COTANGENT => (0x20b0_0000_0000_0000, 0x4036_0000_0000_0000),
            COSECANT => (0x20b0_0000_0000_0000, 0x4086_2000_0000_0000),
            _ => (0, 0x4086_2000_0000_0000),
        };
        if magnitude.wrapping_sub(low) >= high - low {
            return ExtremeHyperbolic::<FUNCTION>::evaluate_cold(x, (), ());
        }
        let (exponent, [sine, cosine]) =
            HyperbolicPair::binary64::<M, false>(f64::from_bits(magnitude), 0.0);
        // 2^m and 2^-m, normal for m <= 1021; the products by 2^m are exact.
        let scale_bits = ((exponent + 1023) << 52).cast_unsigned();
        let scale = f64::from_bits(scale_bits);
        let inverse = f64::from_bits(((1023 - exponent) << 52).cast_unsigned());
        match FUNCTION {
            SINE => {
                let signed = f64::from_bits(scale_bits | (bits ^ magnitude));
                return M::mul_add(sine.1, signed, sine.0 * signed);
            }
            COSINE => return M::mul_add(cosine.1, scale, cosine.0 * scale),
            _ => {}
        }
        // The inverse of the divisor's high word, corrected by its low word;
        // the numerator renormalized by Fast2Sum.
        let (numerator, divisor) = match FUNCTION {
            TANGENT => (sine, cosine),
            COTANGENT => (cosine, sine),
            SECANT => ((1.0, 0.0), cosine),
            _ => ((1.0, 0.0), sine),
        };
        let first = 1.0 / divisor.0;
        let refined = first * M::mul_add(-divisor.1, first, 1.0);
        let leading = numerator.0 + numerator.1;
        let value = M::divide(
            (leading, (numerator.0 - leading) + numerator.1),
            divisor,
            refined,
        );
        match FUNCTION {
            SECANT => value * inverse,
            COSECANT => (value * inverse).copysign(x),
            _ => value.copysign(x),
        }
    }
}

/// Binary64 $\sinh x$ and $\cosh x$ sharing one reduction.
#[derive(Clone, Copy, Debug)]
struct Binary64HyperbolicPair;

impl Kernel for Binary64HyperbolicPair {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = (f64, f64);

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> (f64, f64) {
        let bits = x.to_bits();
        let magnitude = bits & 0x7fff_ffff_ffff_ffff;
        if magnitude >= 0x4086_2000_0000_0000 {
            return (
                ExtremeHyperbolic::<SINE>::evaluate_cold(x, (), ()),
                ExtremeHyperbolic::<COSINE>::evaluate_cold(x, (), ()),
            );
        }
        let (exponent, [sine, cosine]) =
            HyperbolicPair::binary64::<M, false>(f64::from_bits(magnitude), 0.0);
        let scale_bits = ((exponent + 1023) << 52).cast_unsigned();
        let scale = f64::from_bits(scale_bits);
        let signed = f64::from_bits(scale_bits | (bits ^ magnitude));
        (
            M::mul_add(sine.1, signed, sine.0 * signed),
            M::mul_add(cosine.1, scale, cosine.0 * scale),
        )
    }
}

/// A binary32 hyperbolic function, evaluated in binary64 and instantiated per
/// `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Hyperbolic<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32Hyperbolic<FUNCTION> {
    type First = f32;
    type Second = ();
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds the binary64 value to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, (): (), (): ()) -> f32 {
        // |x| < 128: every binary64 value is normal. Zeros divide exactly.
        if x.to_bits() & 0x7fff_ffff < 0x4300_0000 {
            let [sine, cosine] = HyperbolicPair::binary32::<M>(f64::from(x.abs()));
            let value = match FUNCTION {
                SINE => sine,
                COSINE => return cosine as f32,
                TANGENT => sine / cosine,
                COTANGENT => cosine / sine,
                SECANT => return (1.0 / cosine) as f32,
                _ => 1.0 / sine,
            };
            (value as f32).copysign(x)
        } else if x.is_nan() {
            x + x
        } else {
            match FUNCTION {
                SINE => f32::INFINITY.copysign(x),
                COSINE => f32::INFINITY,
                TANGENT | COTANGENT => 1.0_f32.copysign(x),
                SECANT => 0.0,
                _ => 0.0_f32.copysign(x),
            }
        }
    }
}

/// Binary32 $\sinh x$ and $\cosh x$ sharing one reduction.
#[derive(Clone, Copy, Debug)]
struct Binary32HyperbolicPair;

impl Kernel for Binary32HyperbolicPair {
    type First = f32;
    type Second = ();
    type Third = ();
    type Output = (f32, f32);

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 value to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, (): (), (): ()) -> (f32, f32) {
        if x.to_bits() & 0x7fff_ffff < 0x4300_0000 {
            let [sine, cosine] = HyperbolicPair::binary32::<M>(f64::from(x.abs()));
            ((sine as f32).copysign(x), cosine as f32)
        } else if x.is_nan() {
            (x + x, x + x)
        } else {
            (f32::INFINITY.copysign(x), f32::INFINITY)
        }
    }
}

/// NaN, infinities, $|x| \ge 708$ ($22$ for `tanh` and `coth`), and
/// $|x| < 2^{-500}$ for `tanh`, `coth`, and `csch`.
#[derive(Clone, Copy, Debug)]
struct ExtremeHyperbolic<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for ExtremeHyperbolic<FUNCTION> {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        let magnitude = x.abs();
        if x.is_nan() {
            return x + x;
        }
        match FUNCTION {
            // Beyond 22, 1 - tanh a < 2^-62 and coth a - 1 < 2^-62.
            TANGENT | COTANGENT if magnitude >= 22.0 => 1.0_f64.copysign(x),
            // tanh x = x(1 - x^2/3 + ...), coth x = (1/x)(1 + x^2/3 - ...), and
            // csch x = (1/x)(1 - x^2/6 + ...) with x^2 < 2^-1000.
            TANGENT => x,
            COTANGENT => 1.0 / x,
            COSECANT if magnitude < 1.0 => 1.0 / x,
            _ => {
                // Above 711 sinh and cosh overflow; above 750 sech and csch round
                // to zero. The value is rounded once and scaled in two exact
                // factors.
                let (exponent, [sine, cosine]) =
                    HyperbolicPair::binary64::<M, false>(magnitude.min(750.0), 0.0);
                match FUNCTION {
                    SINE => ((sine.0 + sine.1).scale(exponent)).copysign(x),
                    COSINE => (cosine.0 + cosine.1).scale(exponent),
                    SECANT => M::quotient((1.0, 0.0), cosine).scale(-exponent),
                    _ => M::quotient((1.0, 0.0), sine).scale(-exponent).copysign(x),
                }
            }
        }
    }
}

/// The real hyperbolic sine and cosine as the factors of the complex
/// kernels.
#[derive(Clone, Copy, Debug)]
pub struct HyperbolicPair;

impl HyperbolicPair {
    /// $2^{-m}\sinh(a + a_{l})$ and $2^{-m}\cosh(a + a_{l})$ ($a_{l}$ added
    /// when `LOW` is set, $|a_{l}| \le 2^{-52}a$) for $0 \le a < 1400$ as
    /// unevaluated sums, and $m$: the high words
    /// $\operatorname{RN}((A - B) + (A + B)h)$ and
    /// $\operatorname{RN}((A + B) + (A - B)h)$ from `two_mul_add`, and a rounded
    /// correction from their residuals, the low words, the table remainders, and
    /// the odd and even series of $e^r$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn binary64<M: Multiplier, const LOW: bool>(a: f64, a_low: f64) -> (i64, [(f64, f64); 2]) {
        let [grid, first, second, third] = Tables::EXP_NATURAL;
        let shifted = M::mul_add(a, grid, SHIFT);
        let nearest = shifted - SHIFT;
        let index = shifted
            .to_bits()
            .wrapping_sub(SHIFT.to_bits())
            .cast_signed();
        // k L1 and k L2 are exact: k < 2^18 and the parts have 35 bits.
        let high = M::mul_add(-nearest, first, a);
        let low_base = M::mul_add(-nearest, third, -(nearest * second));
        let reduced_base = M::mul_add(-nearest, second, high);
        let (low, reduced) = if LOW {
            (low_base + a_low, reduced_base + a_low)
        } else {
            (low_base, reduced_base)
        };
        let exponent = index >> 7;
        let opposite = index.wrapping_neg();
        let [up_word, up_tail] = Tables::EXP_TABLE
            .get(usize::try_from(index & 127).unwrap_or(0))
            .copied()
            .unwrap_or_default();
        let [down_word, down_remainder] = Tables::EXP_TABLE
            .get(usize::try_from(opposite & 127).unwrap_or(0))
            .copied()
            .unwrap_or_default();
        // A = T/2 and B = 2^(m' - m - 1) T'; below 2^-1021 B is replaced by
        // 2^-1022 T', and both are below 2^-1020 A.
        let up = f64::from_bits(up_word - (1 << 52));
        let shift = ((opposite >> 7) - exponent - 1).max(-1022);
        let down = f64::from_bits(down_word.wrapping_add((shift << 52).cast_unsigned()));
        let up_remainder = f64::from_bits(up_tail);
        let down_tail = down * f64::from_bits(down_remainder);
        let outer = M::mul_add(up, up_remainder, down_tail);
        let inner = M::mul_add(up, up_remainder, -down_tail);
        // Fast2Sum twice: A >= B.
        let difference = up - down;
        let difference_error = (up - difference) - down;
        let sum = up + down;
        let sum_error = down - (sum - up);
        let (sum_low, difference_low) = (sum_error + outer, difference_error + inner);
        let square = reduced * reduced;
        let [c0, c1, c2, c3, c4] = Tables::EXP_MINUS_ONE;
        let odd = M::mul_add(square, c3, c1);
        let even = M::mul_add(square, M::mul_add(square, c4, c2), c0);
        // |(A + B) h| <= |A - B| unless A = B = 1/2, and |(A - B) h| < A + B.
        let (sine, sine_error) = M::two_mul_add(sum, high, difference);
        let sine_low = M::mul_add(
            square,
            M::mul_add(sum * reduced, odd, (difference + inner) * even),
            M::mul_add(sum_low, high, difference_low),
        ) + M::mul_add(sum, low, sine_error);
        let (cosine, cosine_error) = M::two_mul_add(difference, high, sum);
        let cosine_low = M::mul_add(
            square,
            M::mul_add(difference * reduced, odd, (sum + outer) * even),
            M::mul_add(difference_low, high, sum_low),
        ) + M::mul_add(difference, low, cosine_error);
        (exponent, [(sine, sine_low), (cosine, cosine_low)])
    }

    /// $\sinh a$ and $\cosh a$ for a widened binary32 operand $0 \le a < 128$:
    /// $(A - B)(1 + V) + (A + B)O$ and $(A + B)(1 + V) + (A - B)O$ with
    /// $A = 2^{m-1}T$, $B = 2^{m'-1}T'$ for the entries $2^{j/32}$ and
    /// $2^{j'/32}$, and $O$, $V$ the odd and even parts of the binary32 series of
    /// $e^r$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn binary32<M: Multiplier>(wide: f64) -> [f64; 2] {
        let [natural, step, ..] = Tables::EXP_NARROW;
        let shifted = M::mul_add(wide, natural, SHIFT);
        let index = shifted
            .to_bits()
            .wrapping_sub(SHIFT.to_bits())
            .cast_signed();
        let r = M::mul_add(-(shifted - SHIFT), step, wide);
        let opposite = index.wrapping_neg();
        let [up_word, _] = Tables::EXP_TABLE
            .get(usize::try_from((index & 31) << 2).unwrap_or(0))
            .copied()
            .unwrap_or_default();
        let [down_word, _] = Tables::EXP_TABLE
            .get(usize::try_from((opposite & 31) << 2).unwrap_or(0))
            .copied()
            .unwrap_or_default();
        let up = f64::from_bits(up_word.wrapping_add((((index >> 5) - 1) << 52).cast_unsigned()));
        let down =
            f64::from_bits(down_word.wrapping_add((((opposite >> 5) - 1) << 52).cast_unsigned()));
        let difference = up - down;
        let sum = up + down;
        let square = r * r;
        let [.., [c0, c1, c2, c3]] = Tables::EXP_POLYNOMIALS32;
        let odd = M::mul_add(r * square, M::mul_add(square, c3, c1), r);
        let even = square * M::mul_add(square, c2, c0);
        [
            M::mul_add(sum, odd, M::mul_add(difference, even, difference)),
            M::mul_add(difference, odd, M::mul_add(sum, even, sum)),
        ]
    }
}
