//! Inverse tangent $\arctan x$, inverse cotangent $\operatorname{arccot} x$,
//! and the angle $\operatorname{atan2}(y, x)$.
//!
//! Each function is an angle of $t \in [0, 1]$ in one of four quadrants,
//! $\arctan t$, $\pi/2 - \arctan t$, $\pi - \arctan t$, or $\pi/2 + \arctan t$,
//! with a sign: $t = |x|$ or $1/|x|$, or the smaller of $|x|, |y|$ over the
//! larger. With $c = i/64$ the multiple of $1/64$ nearest $t$ and $h = t - c$
//! (exact), $|h| \le 1/128$ and $\arctan t = \arctan c + \sum_{k} a_{k} h^k$, the
//! Taylor series at $c$; a table holds the base of each quadrant at $c$ and
//! $a_{1} = 1/(1 + c^2)$ as double words, and $a_{2}, \dots, a_{9}$. The quadrant
//! selects the base and the sign of the steps without a branch. Binary64 forms
//! $a_{1} h$ exactly and evaluates the rest as a degree-9 polynomial, with no
//! division unless $t$ is a quotient; then $t$ is a double word. Binary32
//! evaluates the series to degree 6 in binary64 and rounds once to binary32.
//! The proofs are in `arctangent.md`, and `arctangent.py` certifies the tables
//! and the error sums.

use core::hint::select_unpredictable;

use super::{Binary, Kernel, Multiplier, SHIFT, Tables};

/// Inverse tangent functions of one native format.
pub trait Arctangent: Sized {
    /// $\arctan x \in [-\pi/2, \pi/2]$: odd, $\pm\pi/2$ at $\pm\infty$.
    fn atan(self) -> Self;

    /// $\arctan(1/x)$: odd, $\pm\pi/2$ at $\pm 0$, $\pm 0$ at $\pm\infty$.
    fn acot(self) -> Self;

    /// The angle of the point $(x, y)$ in $[-\pi, \pi]$, with the signed
    /// zeros and infinities of C11 Annex F (F.10.1.4).
    fn atan2(self, x: Self) -> Self;
}

/// Each function rounds the binary64 value of `arctangent.md` once to binary32.
impl Arctangent for f32 {
    #[inline]
    fn atan(self) -> Self {
        Binary32Arctangent::<false>::evaluate(self, (), ())
    }

    #[inline]
    fn acot(self) -> Self {
        Binary32Arctangent::<true>::evaluate(self, (), ())
    }

    #[inline]
    fn atan2(self, x: Self) -> Self {
        Binary32Atan2::evaluate(self, x, ())
    }
}

impl Arctangent for f64 {
    #[inline]
    fn atan(self) -> Self {
        Binary64Arctangent::<false>::evaluate(self, (), ())
    }

    #[inline]
    fn acot(self) -> Self {
        Binary64Arctangent::<true>::evaluate(self, (), ())
    }

    #[inline]
    fn atan2(self, x: Self) -> Self {
        Binary64Atan2::evaluate(self, x, ())
    }
}

/// Binary64 $\arctan x$, or $\arctan(1/x)$ when `RECIPROCAL`, instantiated
/// per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Arctangent<const RECIPROCAL: bool>;

impl<const RECIPROCAL: bool> Kernel for Binary64Arctangent<RECIPROCAL> {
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
        let magnitude = x.abs();
        if magnitude.to_bits() < 0x5f30_0000_0000_0000 {
            // t = |x|, or t = 1/|x| as a double word (the remainder 1 - t|x|
            // is exact), without a branch: v = 1/max(|x|, 1) makes the low
            // word +0 for |x| <= 1, and t is selected by the value while the
            // quadrant comes from the word, so neither selection becomes a
            // jump; arccot mirrors the angle.
            let large = magnitude.to_bits() > 0x3ff0_0000_0000_0000;
            let clamped = select_unpredictable(magnitude > 1.0, magnitude, 1.0);
            let reciprocal = 1.0 / clamped;
            let t_low = M::exact_mul_add(-reciprocal, clamped, 1.0) * reciprocal;
            let t = select_unpredictable(magnitude > 1.0, reciprocal, magnitude);
            let (high, low) = Slope::of::<M>(t, t_low, large != RECIPROCAL, 1.0);
            (high + low).copysign(x)
        } else {
            extreme::<RECIPROCAL>(x)
        }
    }
}

/// Binary64 $\operatorname{atan2}(y, x)$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Atan2;

impl Kernel for Binary64Atan2 {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(y: f64, x: f64, (): ()) -> f64 {
        let (high, low) = Bearing::of::<M>(y, x);
        (high + low).copysign(y)
    }
}

/// Binary32 $\arctan x$, or $\arctan(1/x)$ when `RECIPROCAL`, evaluated in
/// binary64 and instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Arctangent<const RECIPROCAL: bool>;

impl<const RECIPROCAL: bool> Kernel for Binary32Arctangent<RECIPROCAL> {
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
        if x.abs().to_bits() < 0x7f80_0000 {
            // t = |x| or 1/|x| without a branch, as in binary64.
            let magnitude = f64::from(x.abs());
            let large = magnitude.to_bits() > 0x3ff0_0000_0000_0000;
            let clamped = select_unpredictable(magnitude > 1.0, magnitude, 1.0);
            let t = select_unpredictable(magnitude > 1.0, 1.0 / clamped, magnitude);
            (Slope::of32::<M>(t, large != RECIPROCAL, 1.0) as f32).copysign(x)
        } else {
            extreme::<RECIPROCAL>(f64::from(x)) as f32
        }
    }
}

/// Binary32 $\operatorname{atan2}(y, x)$, evaluated in binary64 and
/// instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Atan2;

impl Kernel for Binary32Atan2 {
    type First = f32;
    type Second = f32;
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
    fn run<M: Multiplier>(y: f32, x: f32, (): ()) -> f32 {
        // Both finite and nonzero; the quotient of binary32 magnitudes is at
        // least 2^-277.
        if y.abs().to_bits().wrapping_sub(1) < 0x7f7f_ffff
            && x.abs().to_bits().wrapping_sub(1) < 0x7f7f_ffff
        {
            (Bearing::inside32::<M>(f64::from(y.abs()), f64::from(x)) as f32).copysign(y)
        } else {
            let [high, low] = ExtremeAtan2::evaluate_cold(f64::from(y.abs()), f64::from(x), ());
            ((high + low) as f32).copysign(y)
        }
    }
}

/// NaN and $|x| \ge 2^{500}$, where $\arctan(1/x)$ is $1/x$ and
/// $\arctan x$ is $\pm\pi/2$ to a relative $2^{-500}$.
#[cold]
#[inline(never)]
fn extreme<const RECIPROCAL: bool>(x: f64) -> f64 {
    if x.is_nan() {
        x + x
    } else if RECIPROCAL {
        1.0 / x
    } else {
        Tables::HALF_PI[0].copysign(x)
    }
}

/// The angle of $(x, y)$, $y \ge 0$, as an unevaluated sum, for NaN, zero, or
/// infinite operands, or a magnitude outside $[2^{-500}, 2^{500})$.
#[derive(Clone, Copy, Debug)]
struct ExtremeAtan2;

impl Kernel for ExtremeAtan2 {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = [f64; 2];

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(y: f64, x: f64, (): ()) -> [f64; 2] {
        if x.is_nan() || y.is_nan() {
            [x + y, 0.0]
        } else if y == 0.0 {
            if x.is_sign_negative() {
                Tables::PI
            } else {
                [y, 0.0]
            }
        } else if x == 0.0 {
            Tables::HALF_PI
        } else if y.is_infinite() {
            if !x.is_infinite() {
                Tables::HALF_PI
            } else if x > 0.0 {
                Tables::PI.map(|word| 0.25 * word)
            } else {
                Tables::THREE_QUARTERS_PI
            }
        } else if x.is_infinite() {
            if x > 0.0 { [0.0, 0.0] } else { Tables::PI }
        } else {
            // Finite and nonzero: scale so that the larger magnitude is in
            // [1, 2), exactly unless the smaller one falls below 2^-500 of it.
            let exponent = y.max(x.abs()).exponent();
            if y.min(x.abs()).exponent() - exponent > -500 {
                Bearing::inside::<M, false, false>(y.scale(-exponent), 0.0, x.scale(-exponent), 0.0)
                    .into()
            } else if y >= x.abs() {
                Tables::HALF_PI
            } else if x > 0.0 {
                // The angle is y/x to a relative 2^-1000.
                [y / x, 0.0]
            } else {
                Tables::PI
            }
        }
    }
}

/// The angle $\operatorname{atan2}(|y|, x) \in [0, \pi]$ of the point
/// $(x, |y|)$; $\operatorname{atan2}(y, x)$ has the sign of $y$.
#[derive(Clone, Copy, Debug)]
pub struct Bearing;

impl Bearing {
    /// The angle as an unevaluated sum $(H, L)$ for every pair of operands:
    /// $\operatorname{RN}(H + L)$ is the magnitude of `atan2` (`arctangent.md`),
    /// and $H + L$ is the value before that rounding.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn of<M: Multiplier>(y: f64, x: f64) -> (f64, f64) {
        let (across, along) = (y.abs(), x.abs());
        // Both magnitudes in [2^-500, 2^500).
        if across.to_bits().wrapping_sub(0x20b0_0000_0000_0000) < 0x3e80_0000_0000_0000
            && along.to_bits().wrapping_sub(0x20b0_0000_0000_0000) < 0x3e80_0000_0000_0000
        {
            Self::inside::<M, false, false>(across, 0.0, x, 0.0)
        } else {
            ExtremeAtan2::evaluate_cold(across, x, ()).into()
        }
    }

    /// The angle of $(x + x_{l}, |y|)$ for a double word $x + x_{l}$ as `of`
    /// gives it for $x$, with $x_{l}$ in the quotient's remainder when both
    /// magnitudes are in $[2^{-500}, 2^{500})$; otherwise that of $x$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn of_sum<M: Multiplier>(y: f64, x: f64, x_low: f64) -> (f64, f64) {
        let (across, along) = (y.abs(), x.abs());
        if across.to_bits().wrapping_sub(0x20b0_0000_0000_0000) < 0x3e80_0000_0000_0000
            && along.to_bits().wrapping_sub(0x20b0_0000_0000_0000) < 0x3e80_0000_0000_0000
        {
            Self::inside::<M, true, false>(across, 0.0, x, x_low)
        } else {
            ExtremeAtan2::evaluate_cold(across, x, ()).into()
        }
    }

    /// The angle of $(x + x_{l}, |y| + y_{l})$ for $|y|$ and $|x|$ in
    /// $[2^{-500}, 2^{500})$, as `of` and `of_sum` give it there: $x_{l}$ enters
    /// when `LOW`, and $y_{l}$, a low word of $|y|$, when `LOW` and `ACROSS`;
    /// a word that does not enter is not read.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn inside<M: Multiplier, const LOW: bool, const ACROSS: bool>(
        across: f64,
        across_low: f64,
        x: f64,
        x_low: f64,
    ) -> (f64, f64) {
        let along = x.abs();
        let steep = across > along;
        let numerator = select_unpredictable(steep, along, across);
        let denominator = select_unpredictable(steep, across, along);
        // t = numerator/denominator as a double word; the remainder is
        // rounded once.
        let inverse = 1.0 / denominator;
        let t = numerator * inverse;
        let remainder = M::exact_mul_add(-t, denominator, numerator);
        let t_low = if LOW {
            // A low word of the numerator joins the remainder, and one of the
            // denominator takes t times itself from it. Without the low word
            // of `across`, that is the remainder plus `low` or `-t` times it;
            // with it, the two low words are swapped, the second as the
            // exclusive or of the first with both, so one compare selects.
            let low = f64::from_bits(x_low.to_bits() ^ (x.to_bits() & 0x8000_0000_0000_0000));
            if ACROSS {
                let numerator_low = select_unpredictable(steep, low, across_low);
                let denominator_low =
                    f64::from_bits(numerator_low.to_bits() ^ low.to_bits() ^ across_low.to_bits());
                M::mul_add(-t, denominator_low, remainder + numerator_low) * inverse
            } else {
                M::mul_add(select_unpredictable(steep, 1.0, -t), low, remainder) * inverse
            }
        } else {
            remainder * inverse
        };
        // The quadrant takes the order from a compare of the words (the same
        // order for nonnegative values): an integer use of `steep` would make
        // its floating-point selections branches.
        Slope::of::<M>(t, t_low, across.to_bits() > along.to_bits(), x)
    }

    /// The angle of $(x, |y|)$ for $|y|$ and $|x|$ in $[2^{-500}, 2^{500})$
    /// through `Slope::extended`, as a double word $(H, L)$ with
    /// $|L| \le u|H|$, within an absolute $2^{-71}$ of the angle
    /// (`arctangent.md`, **Extended angle**).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn extended<M: Multiplier>(across: f64, x: f64) -> (f64, f64) {
        let along = x.abs();
        let steep = across > along;
        let numerator = select_unpredictable(steep, along, across);
        let denominator = select_unpredictable(steep, across, along);
        let inverse = 1.0 / denominator;
        let t = numerator * inverse;
        let t_low = M::exact_mul_add(-t, denominator, numerator) * inverse;
        let (high, low) = Slope::extended::<M>(t, t_low, steep, x);
        // Fast2Sum: |low| < 2^-21 < |high| unless the angle is below 1/128.
        high.fast_two_sum(low)
    }

    /// The binary64 value of the binary32 angle of $(x, |y|)$ for positive
    /// finite $|y|$ and finite $x$, with $x = \pm 0$ (the angle $\pi/2$) or a
    /// normal quotient of the smaller magnitude by the larger.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn inside32<M: Multiplier>(across: f64, x: f64) -> f64 {
        let along = x.abs();
        let steep = across > along;
        Slope::of32::<M>(
            select_unpredictable(steep, along, across) / select_unpredictable(steep, across, along),
            steep,
            x,
        )
    }
}

/// The angle $\arctan t$, or $\pi/2 - \arctan t$ when `upper`, of the
/// slope $t + t_{l} \in [0, 1]$ as an unevaluated sum, and $\pi$ minus that
/// angle when the abscissa $x$ has a negative sign (the point $(x, \cdot)$;
/// $\arctan$ takes $x = 1$). The four quadrants share one evaluation: the
/// table row holds the base of each, read at the index
/// $q = \mathrm{upper} + 2\thinspace\mathrm{sign}(x)$, and the steps change sign when
/// exactly one of `upper` and the sign of $x$ holds, so no case costs a
/// branch. At $x = -0$ the slope $t$ and the steps are zero and the base is
/// $\pi/2 + \arctan 0$, the angle of $x = +0$.
#[derive(Clone, Copy, Debug)]
struct Slope;

impl Slope {
    /// Table index, exact step $h = t - i/64$, quadrant base, linear slope,
    /// degree-2..9 Taylor coefficients, and sign-flip mask for `(t, upper, x)`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn lookup<M: Multiplier>(
        t: f64,
        upper: bool,
        x: f64,
    ) -> (usize, f64, [f64; 2], [f64; 2], [f64; 8], u64) {
        let shifted = M::mul_add(t, 64.0, SHIFT);
        let index = usize::try_from(shifted.to_bits().wrapping_sub(SHIFT.to_bits()))
            .unwrap_or(0)
            .min(64);
        // c = i/64 and h = t - c, exact (Sterbenz for i >= 1).
        let h = M::mul_add(shifted - SHIFT, -1.0 / 64.0, t);
        let row = Tables::ARCTANGENT_TABLE.get(index);
        let quadrant = usize::from(upper) + 2 * usize::from(x.is_sign_negative());
        let base = row
            .and_then(|words| words.get(quadrant))
            .copied()
            .unwrap_or_default();
        let slope = row
            .and_then(|words| words.last())
            .copied()
            .unwrap_or_default();
        let coefficients = Tables::ARCTANGENT_COEFFICIENTS
            .get(index)
            .copied()
            .unwrap_or_default();
        let flip = (u64::from(upper) << 63) ^ (x.to_bits() & 0x8000_0000_0000_0000);
        (index, h, base, slope, coefficients, flip)
    }

    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn of<M: Multiplier>(t: f64, t_low: f64, upper: bool, x: f64) -> (f64, f64) {
        let (_, h, [base, base_low], [slope, slope_low], [a2, a3, a4, a5, a6, a7, a8, a9], flip) =
            Self::lookup::<M>(t, upper, x);
        let (product, product_error) = M::two_product(slope, h);
        let square = h * h;
        let fourth = square * square;
        let series = M::mul_add(
            fourth,
            M::mul_add(
                fourth,
                a9,
                M::mul_add(square, M::mul_add(h, a8, a7), M::mul_add(h, a6, a5)),
            ),
            M::mul_add(square, M::mul_add(h, a4, a3), M::mul_add(h, a2, slope_low)),
        );
        // t_l times the slope at t, a_1 + 2 a_2 h to first order.
        let error = M::mul_add(M::mul_add(a2 + a2, h, slope), t_low, product_error);
        let tail = M::mul_add(h, series, error);
        let step = f64::from_bits(product.to_bits() ^ flip);
        let rest = f64::from_bits(tail.to_bits() ^ flip);
        // Fast2Sum: every base other than arctan c is at least pi/4 > |a_1 h|,
        // and arctan c >= 1/128 >= |a_1 h| or arctan c = 0.
        let (high, high_error) = base.fast_two_sum(step);
        (high, base_low + (high_error + rest))
    }

    /// `of` with $a_{1}h + a_{2}h^2$ in exact parts: $a_{2}$ is a double word
    /// (`ARCTANGENT_QUADRATIC_LOW`), $h^2$ and $a_{2,h}h^2$ are exact
    /// products, and the series from $a_{3}$ rounds once at the magnitude of
    /// $h^3/3$; $t_{l}$ enters through the slope at $t$ to second order.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn extended<M: Multiplier>(t: f64, t_low: f64, upper: bool, x: f64) -> (f64, f64) {
        let (
            index,
            h,
            [base, base_low],
            [slope, slope_low],
            [a2, a3, a4, a5, a6, a7, a8, a9],
            flip,
        ) = Self::lookup::<M>(t, upper, x);
        let a2_low = Tables::ARCTANGENT_QUADRATIC_LOW
            .get(index)
            .copied()
            .unwrap_or(0.0);
        let (product, product_error) = M::two_product(slope, h);
        let (square, square_error) = M::two_product(h, h);
        let (curvature, curvature_error) = M::two_product(a2, square);
        let fourth = square * square;
        // a_3 + a_4 h + ... + a_9 h^6.
        let series = M::mul_add(
            fourth,
            M::mul_add(square, a9, M::mul_add(h, a8, a7)),
            M::mul_add(square, M::mul_add(h, a6, a5), M::mul_add(h, a4, a3)),
        );
        // t_l times the slope at t, a_1 + 2 a_2 h + 3 a_3 h^2 to second order.
        let error = M::mul_add(
            M::mul_add(M::mul_add(3.0 * a3, h, a2 + a2), h, slope),
            t_low,
            product_error,
        );
        // The low parts of a_1 h and a_2 h^2, below u 2^-6.
        let small = M::mul_add(
            slope_low,
            h,
            M::mul_add(
                a2,
                square_error,
                M::mul_add(a2_low, square, curvature_error),
            ),
        );
        let tail = M::mul_add(h * square, series, small + error);
        let linear = f64::from_bits(product.to_bits() ^ flip);
        let quadratic = f64::from_bits(curvature.to_bits() ^ flip);
        let rest = f64::from_bits(tail.to_bits() ^ flip);
        // Fast2Sum twice: |base| >= arctan(1/64) > |a_1 h|, or base = 0 with
        // a_2 = 0; then |first| > 1/128 > |a_2 h^2|.
        let (first, first_error) = base.fast_two_sum(linear);
        let (second, second_error) = first.fast_two_sum(quadratic);
        (second, base_low + ((first_error + second_error) + rest))
    }

    /// The binary64 value of the binary32 angle: the series to degree 6.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn of32<M: Multiplier>(t: f64, upper: bool, x: f64) -> f64 {
        let (_, h, [base, _], [slope, _], [a2, a3, a4, a5, a6, ..], flip) =
            Self::lookup::<M>(t, upper, x);
        let square = h * h;
        let series = M::mul_add(
            square,
            M::mul_add(square, M::mul_add(h, a6, a5), M::mul_add(h, a4, a3)),
            M::mul_add(h, a2, slope),
        );
        M::mul_add(f64::from_bits(h.to_bits() ^ flip), series, base)
    }
}
