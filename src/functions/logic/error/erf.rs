//! The error function $\operatorname{erf} x$, its complement
//! $\operatorname{erfc} x = 1 - \operatorname{erf} x$, and the scaled
//! complement $\operatorname{erfcx} x = e^{x^2}\operatorname{erfc} x$.
//!
//! Binary64: below $1/4$, $\operatorname{erf} x = x(c_{0} + c_{1}s + s^2q(s))$,
//! $s = x^2$, with $c_{0} + c_{1}s$ and the product by $x$ as double words;
//! from $1/4$ to the saturation of $\operatorname{erf}$, the polynomial of
//! the row of `ERF_TABLE` for the interval of width $1/16$ that holds $|x|$,
//! its first two terms as a double word. Below $1/2$, and for negative
//! operands, $\operatorname{erfc} x = 1 - \operatorname{erf} x$ from those
//! double words. From $1/2$ to 32 the scaled complement
//! $F(x) = \operatorname{erfcx} x$ is the polynomial of the row of
//! `ERFC_TABLE` (sixteen per binade), and from 32 on its asymptotic series.
//! For $x \ge 1/2$, $\operatorname{erfc} x = e^{-x^2}F(x)$ with $x^2$ an exact
//! double word and the exponential of `exp.rs` at it (`Power::reduce_sum`).
//! For $|x| < 1/2$, $F$ is the polynomial of the row of `ERFCX_TABLE`
//! centered at the nearest multiple of $1/16$, and from $-1/2$ to the left
//! $2e^{x^2} - F(-x)$. Binary32 evaluates polynomials of lower degree in
//! binary64, on the same intervals for $\operatorname{erf}$, on eight per
//! binade for $F$, and centered at multiples of $1/8$ below $1/2$, and rounds
//! once. The proofs are in `erf.md`, and `erf.py` generates the tables and
//! certifies the thresholds and the error sums.

use super::{Gaussian, Kernel, Multiplier, Power, SHIFT, Tables, Wide};

/// The function an error kernel evaluates.
const ERROR: u8 = 0;
const COMPLEMENT: u8 = 1;
const SCALED: u8 = 2;

/// The sign bit of a binary64 word.
const SIGN: u64 = 0x8000_0000_0000_0000;

/// The least binary64 values from which $\operatorname{erf}|x|$ rounds to 1,
/// $\operatorname{erfc} x$ of a negative $x$ rounds to 2, and
/// $\operatorname{erfc} x$ rounds to $+0$ (`erf.py`).
const SATURATION: f64 = f64::from_bits(0x4017_afb4_8dc9_6627);
const DOUBLED: f64 = f64::from_bits(0x4017_744f_8f74_e94b);
const UNDERFLOW: f64 = f64::from_bits(0x403b_39dc_41e4_8bfd);

/// The least binary64 value $a$ from which $\operatorname{erfcx}(-a)$ rounds
/// to $+\infty$ (`erf.py`).
const OVERFLOW: f64 = f64::from_bits(0x403a_a0f4_d2e0_63cf);

/// 25: below it the scale $2^m T$ of $e^{\mp x^2}$, its product by $F(x)$, and
/// the error of that product are normal.
const NORMAL: f64 = 25.0;

/// The same thresholds of binary32, as binary64 values (`erf.py`).
const SATURATION32: f64 = f64::from_bits(0x400f_5a88_a000_0000);
const DOUBLED32: f64 = f64::from_bits(0x400e_a8f9_6000_0000);
const UNDERFLOW32: f64 = f64::from_bits(0x4024_1bbf_8000_0000);

/// $1.5 \cdot 2^{48}$ and $1.5 \cdot 2^{49}$, whose ulps are $1/16$ and $1/8$:
/// adding one to $x$, $|x| < 1/2$, rounds $x$ to the nearest multiple $k/16$
/// ($k/8$), and $k$ is the difference of the words.
const SIXTEENTHS: f64 = f64::from_bits(0x42f8_0000_0000_0000);
const EIGHTHS: f64 = f64::from_bits(0x4308_0000_0000_0000);

/// The word of $1/2$ shifted by 48 and by 49: the row of `ERFC_TABLE`
/// (`ERFC_TABLE32`) of $x \ge 1/2$ is the word of $x$ shifted by 48 (49), less
/// this.
const BASE: usize = 0x3fe0;
const BASE32: usize = 0x1ff0;

/// The error function and its complement of one native format.
pub trait ErrorFunction: Sized {
    /// $\operatorname{erf} x = \frac{2}{\sqrt\pi}\int_{0}^{x} e^{-t^2}dt$: odd,
    /// $\pm 1$ at $\pm\infty$, and the zero $\pm 0$ kept.
    fn erf(self) -> Self;

    /// $\operatorname{erfc} x = 1 - \operatorname{erf} x$: $+0$ at $+\infty$
    /// and 2 at $-\infty$.
    fn erfc(self) -> Self;

    /// $\operatorname{erfcx} x = e^{x^2}\operatorname{erfc} x$: $+0$ at
    /// $+\infty$ and $+\infty$ at $-\infty$.
    fn erfcx(self) -> Self;
}

impl ErrorFunction for f32 {
    #[inline]
    fn erf(self) -> Self {
        Binary32Error::<ERROR>::evaluate(self, (), ())
    }

    #[inline]
    fn erfc(self) -> Self {
        Binary32Error::<COMPLEMENT>::evaluate(self, (), ())
    }

    #[inline]
    fn erfcx(self) -> Self {
        Binary32Error::<SCALED>::evaluate(self, (), ())
    }
}

impl ErrorFunction for f64 {
    #[inline]
    fn erf(self) -> Self {
        Binary64Error::<ERROR>::evaluate(self, (), ())
    }

    #[inline]
    fn erfc(self) -> Self {
        Binary64Error::<COMPLEMENT>::evaluate(self, (), ())
    }

    #[inline]
    fn erfcx(self) -> Self {
        Binary64Error::<SCALED>::evaluate(self, (), ())
    }
}

/// Binary64 $\operatorname{erf}$, $\operatorname{erfc}$, or
/// $\operatorname{erfcx}$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Error<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64Error<FUNCTION> {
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
        let a = x.abs();
        if FUNCTION == ERROR {
            if (Gaussian::TINY..0.25).contains(&a) {
                let (high, low) = Gaussian::odd::<M>(a, Tables::ERF_ODD);
                (high + low).copysign(x)
            } else if (0.25..SATURATION).contains(&a) {
                let (high, low) = table::<M>(a);
                (high + low).copysign(x)
            } else {
                extreme_error(x)
            }
        } else if FUNCTION == COMPLEMENT {
            #[expect(
                clippy::needless_bitwise_bool,
                reason = "Independent compares without short-circuit branches run on the idle floating-point ports"
            )]
            let near = (a >= Gaussian::TINY) & (x < 0.5) & (x > -DOUBLED);
            if (0.5..NORMAL).contains(&x) {
                let (square, square_low) = M::two_product(x, x);
                let (high, low) = Gaussian::product::<M>(
                    Power::reduce_sum::<M>(-square, -square_low),
                    Gaussian::binade::<M>(x, Tables::ERFC_TABLE, BASE),
                );
                high + low
            } else if near {
                let (sum, correction) = complemented::<M>(x, a);
                sum + correction
            } else {
                ExtremeComplement::evaluate_cold(x, (), ())
            }
        } else if (0.5..Gaussian::LARGE).contains(&x) {
            let (high, low) = Gaussian::binade::<M>(x, Tables::ERFC_TABLE, BASE);
            high + low
        } else if (Gaussian::LARGE..Gaussian::HUGE).contains(&x) {
            asymptotic::<M>(x)
        } else if (Gaussian::TINY..0.5).contains(&a) {
            // The row of the nearest k/16, k in [-8, 8]; x - k/16 is exact.
            let shifted = x + SIXTEENTHS;
            let row = usize::try_from(
                shifted
                    .to_bits()
                    .wrapping_sub(SIXTEENTHS.to_bits())
                    .wrapping_add(8),
            )
            .unwrap_or(0);
            let (high, low) = Gaussian::row::<M>(
                x - (shifted - SIXTEENTHS),
                Tables::ERFCX_TABLE.get(row).copied().unwrap_or_default(),
            );
            high + low
        } else if (0.5..NORMAL).contains(&a) {
            // 2e^(x^2) - F(-x): Fast2Sum, 2s >= 2 > h.
            let (square, square_low) = M::two_product(x, x);
            let power = Power::reduce_sum::<M>(square, square_low);
            let double = f64::from_bits(
                power
                    .table
                    .wrapping_add(((power.exponent + 1) << 52).cast_unsigned()),
            );
            let (high, low) = Gaussian::binade::<M>(a, Tables::ERFC_TABLE, BASE);
            let lead = double - high;
            lead + (((double - lead) - high) + M::mul_add(double, power.tail, -low))
        } else {
            ExtremeScaled::evaluate_cold(x, (), ())
        }
    }
}

/// Binary32 $\operatorname{erf}$, $\operatorname{erfc}$, or
/// $\operatorname{erfcx}$, evaluated in binary64 and rounded once,
/// instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Error<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32Error<FUNCTION> {
    type First = f32;
    type Second = ();
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, (): (), (): ()) -> f32 {
        let wide = f64::from(x);
        let a = wide.abs();
        let value = if FUNCTION == ERROR {
            if a < 0.25 {
                Gaussian::odd32::<M>(a, Tables::ERF_ODD32).copysign(wide)
            } else if a < SATURATION32 {
                table32::<M>(a).copysign(wide)
            } else if x.is_nan() {
                wide
            } else {
                1.0_f64.copysign(wide)
            }
        } else if FUNCTION == COMPLEMENT {
            if (0.5..UNDERFLOW32).contains(&wide) {
                // e^(-x^2) with x^2 exact, times F(x).
                Power::exponential32::<M>(-(wide * wide))
                    * Gaussian::binade32::<M>(wide, Tables::ERFC_TABLE32, BASE32)
            } else if a < 0.25 {
                1.0 - Gaussian::odd32::<M>(a, Tables::ERF_ODD32).copysign(wide)
            } else if wide > -DOUBLED32 && wide < 0.5 {
                1.0 - table32::<M>(a).copysign(wide)
            } else if x.is_nan() {
                wide
            } else if wide < 0.0 {
                2.0
            } else {
                0.0
            }
        } else if (0.5..Gaussian::LARGE).contains(&wide) {
            Gaussian::binade32::<M>(wide, Tables::ERFC_TABLE32, BASE32)
        } else if wide >= Gaussian::LARGE {
            // Terms n = 0 to 4 of the asymptotic series; +0 at +inf.
            let r = 1.0 / (wide * wide);
            let series = M::mul_add(
                r * r,
                M::mul_add(r, 6.5625, -1.875),
                M::mul_add(r, 0.75, -0.5),
            );
            let [scale, _] = Tables::TWO_OVER_ROOT_PI;
            0.5 * scale * M::mul_add(r, series, 1.0) / wide
        } else if a < 0.5 {
            // The row of the nearest k/8, k in [-4, 4]; x - k/8 is exact.
            let shifted = wide + EIGHTHS;
            let row = usize::try_from(
                shifted
                    .to_bits()
                    .wrapping_sub(EIGHTHS.to_bits())
                    .wrapping_add(4),
            )
            .unwrap_or(0);
            Gaussian::row32::<M>(
                wide - (shifted - EIGHTHS),
                Tables::ERFCX_TABLE32.get(row).copied().unwrap_or_default(),
            )
        } else if wide > -10.0 {
            // 2e^(x^2) - F(-x); beyond 128 the binary32 result overflows.
            M::mul_add(
                2.0,
                Power::exponential32::<M>(wide * wide),
                -Gaussian::binade32::<M>(a, Tables::ERFC_TABLE32, BASE32),
            )
        } else if x.is_nan() {
            wide
        } else {
            f64::INFINITY
        };
        value as f32
    }
}

/// $\operatorname{erf}$ of the other operands: NaN, the zero $\pm 0$,
/// $(c_{0} + c_{0,l})x$ rounded once below $2^{-900}$, and $\pm 1$ from the
/// saturation on.
#[cold]
#[inline(never)]
fn extreme_error(x: f64) -> f64 {
    let a = x.abs();
    if x.is_nan() || a == 0.0 {
        x
    } else if a < Gaussian::TINY {
        Gaussian::tiny(x, Tables::ERF_ODD)
    } else {
        1.0_f64.copysign(x)
    }
}

/// $\operatorname{erfc}$ of the other operands: NaN, 1 below $2^{-900}$, 2
/// from `DOUBLED` to the left, $+0$ from `UNDERFLOW` on, and in between
/// $2^m T(h + \operatorname{RN}(t(h + l) + l))$ as an exact sum of two
/// products, scaled and rounded once.
#[derive(Clone, Copy, Debug)]
struct ExtremeComplement;

impl Kernel for ExtremeComplement {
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
        if x.is_nan() {
            x
        } else if x.abs() < Gaussian::TINY {
            1.0
        } else if x < 0.0 {
            2.0
        } else if x >= UNDERFLOW {
            0.0
        } else {
            let (square, square_low) = M::two_product(x, x);
            Gaussian::cold::<M>(
                Power::reduce_sum::<M>(-square, -square_low),
                Gaussian::binade::<M>(x, Tables::ERFC_TABLE, BASE),
            )
        }
    }
}

/// $\operatorname{erfcx}$ of the other operands: NaN, 1 below $2^{-900}$,
/// $(2/\sqrt\pi)/(2x)$ rounded once in `Wide` from $2^{900}$ on ($+0$ at
/// $+\infty$), $2e^{x^2}$ by the two-factor scale of `exp.rs` from $-25$ to
/// `OVERFLOW`, and $+\infty$ beyond.
#[derive(Clone, Copy, Debug)]
struct ExtremeScaled;

impl Kernel for ExtremeScaled {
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
        let a = x.abs();
        if x.is_nan() {
            x
        } else if a < Gaussian::TINY {
            1.0
        } else if x == f64::INFINITY {
            0.0
        } else if x >= Gaussian::HUGE {
            let [scale, scale_low] = Tables::TWO_OVER_ROOT_PI;
            Wide::new((0.5 * scale, 0.5 * scale_low), 0)
                .over::<M>(Wide::new((x, 0.0), 0))
                .round()
        } else if x > -OVERFLOW {
            // F(-x) < 2^-5 is below 2^-900 of 2e^(x^2).
            let (square, square_low) = M::two_product(x, x);
            let power = Power::reduce_sum::<M>(square, square_low);
            Power {
                exponent: power.exponent + 1,
                ..power
            }
            .limit::<M>()
        } else {
            f64::INFINITY
        }
    }
}

/// $1 - \operatorname{erf} x = S + C$ for $2^{-900} \le |x| < S$ (`erf.md`):
/// $S = \operatorname{RN}(1 - \sigma h)$ by `Fast2Sum` ($|h| < 2$) and $C$ its
/// error less $\sigma l$, with $\operatorname{erf}|x| = h + l$ and $\sigma$
/// the sign of $x$, applied by flipping sign bits.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn complemented<M: Multiplier>(x: f64, a: f64) -> (f64, f64) {
    let (high, low) = if a < 0.25 {
        Gaussian::odd::<M>(a, Tables::ERF_ODD)
    } else {
        table::<M>(a)
    };
    let sign = x.to_bits() & SIGN;
    let signed = f64::from_bits(high.to_bits() ^ sign);
    let sum = 1.0 - signed;
    (
        sum,
        ((1.0 - sum) - signed) - f64::from_bits(low.to_bits() ^ sign),
    )
}

/// $\operatorname{erf} a$ for $a \in [1/4, 6)$ as $h + l$: the row $k$ of
/// `ERF_TABLE` nearest $16a - 9/2$, $v = 16a - 9/2 - k \in [-1/2, 1/2]$ exact,
/// and $a_{0} + a_{1}v$ as a double word (`Fast2Sum`) plus
/// $a_{0,l} + a_{1,l}v + v^2p(v)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn table<M: Multiplier>(a: f64) -> (f64, f64) {
    // 16a - 9/2 is exact, and so is its distance to the nearest integer.
    let position = M::mul_add(a, 16.0, -4.5);
    let shifted = position + SHIFT;
    let v = position - (shifted - SHIFT);
    let row = usize::try_from(shifted.to_bits().wrapping_sub(SHIFT.to_bits())).unwrap_or(0);
    let [a0, a0_low, a1, a1_low, a2, a3, a4, a5, a6, a7, a8, a9] =
        Tables::ERF_TABLE.get(row).copied().unwrap_or_default();
    let square = v * v;
    let series = M::mul_add(
        square * square,
        M::mul_add(square, M::mul_add(v, a9, a8), M::mul_add(v, a7, a6)),
        M::mul_add(square, M::mul_add(v, a5, a4), M::mul_add(v, a3, a2)),
    );
    let (product, product_error) = M::two_product(a1, v);
    // Fast2Sum: |a1 v| < a0.
    let head = a0 + product;
    let rest = ((a0 - head) + product) + (product_error + a0_low);
    (
        head,
        M::mul_add(square, series, M::mul_add(a1_low, v, rest)),
    )
}

/// The binary64 value of $\operatorname{erf} a$, $a \in [1/4, 4)$, from the
/// row of `ERF_TABLE32` (the rows of `ERF_TABLE`).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn table32<M: Multiplier>(a: f64) -> f64 {
    let position = M::mul_add(a, 16.0, -4.5);
    let shifted = position + SHIFT;
    let v = position - (shifted - SHIFT);
    let row = usize::try_from(shifted.to_bits().wrapping_sub(SHIFT.to_bits())).unwrap_or(0);
    let [a0, a1, a2, a3, a4, a5, a6] = Tables::ERF_TABLE32.get(row).copied().unwrap_or_default();
    let square = v * v;
    M::mul_add(
        square * square,
        M::mul_add(square, a6, M::mul_add(v, a5, a4)),
        M::mul_add(square, M::mul_add(v, a3, a2), M::mul_add(v, a1, a0)),
    )
}

/// $F(x)$ for $x \in [32, 2^{900})$: $(1 + rQ(r))/(x\sqrt\pi)$ with
/// $r = \operatorname{RN}(\operatorname{RN}(1/x)^2)$ and the terms $n = 0$ to 7
/// of the asymptotic series (coefficients $(-1)^n(2n - 1)!!/2^n$, exact), one
/// division corrected by its exact remainder.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn asymptotic<M: Multiplier>(x: f64) -> f64 {
    let [scale, scale_low] = Tables::TWO_OVER_ROOT_PI;
    let inverse = 1.0 / x;
    let r = inverse * inverse;
    let square = r * r;
    let series = M::mul_add(
        square,
        M::mul_add(
            square,
            M::mul_add(
                square,
                -1_055.742_187_5,
                M::mul_add(r, 162.421_875, -29.531_25),
            ),
            M::mul_add(r, 6.5625, -1.875),
        ),
        M::mul_add(r, 0.75, -0.5),
    );
    // (scale + scale_low)/2 (1 + r Q) over x: reuse 1/x for the quotient and
    // its exact remainder correction.
    let numerator = 0.5 * scale;
    let numerator_low = M::mul_add(numerator, r * series, 0.5 * scale_low);
    let quotient = numerator * inverse;
    let remainder = M::exact_mul_add(-quotient, x, numerator);
    M::mul_add(remainder + numerator_low, inverse, quotient)
}
