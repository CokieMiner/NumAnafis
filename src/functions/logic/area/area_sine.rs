//! Inverse hyperbolic sine $\operatorname{asinh} x$, cosine
//! $\operatorname{acosh} x$, cosecant $\operatorname{asinh}(1/x)$, and secant
//! $\operatorname{acosh}(1/x)$.
//!
//! Below 16 every function is $\pm\operatorname{asinh} y$ or
//! $2\operatorname{asinh} y$ for some $y \in [0, 16)$: below $1/32$,
//! $\operatorname{asinh} y = y + y^3 p(y^2)$ with a degree-5 polynomial; above,
//! the Taylor series of degree 11 at the center $c$ of a row of `AREA_SINE_TABLE`, 16
//! rows per binade selected by the bits of $y$. The cosines take the half
//! argument $\operatorname{acosh} x = 2\operatorname{asinh}\sqrt{(x - 1)/2}$,
//! the square root a double word. From 16 on,
//! $\operatorname{asinh} x = \ln 2x + g(1/x^2)$ and
//! $\operatorname{acosh} x = \ln 2x + g(-1/x^2)$ with
//! $g(t) = \ln((1 + \sqrt{1 + t})/2)$, the logarithm from the reduction of
//! `log.rs` and $g(\pm t)/t$ a degree-4 polynomial in $t$; the reciprocal
//! functions of $|x| \le 1/16$ are $-\ln(|x|/2) + g(\pm x^2)$. Binary32 uses
//! the odd series below $1/32$, degree-7 `AREA_SINE_TABLE` on $[1/32, 16)$,
//! and logarithms elsewhere. The proofs are in `area_sine.md`, and
//! `area_sine.py` certifies the tables and the error sums.

use core::hint::select_unpredictable;

use super::{Kernel, Multiplier, NATURAL_LOGARITHM, Reduction, Root, Tables};

/// The bits of $1/32$ above bit 48: the row of $y \in [1/32, 16)$ is the word
/// of $y$ shifted by 48, less this.
const BASE: usize = 0x3fa0;

/// The last row of `AREA_SINE_TABLE`.
const LAST: usize = 143;

/// The table covers $[1/32, 16)$; the logarithm applies from 16 on.
const UPPER_LIMIT: f64 = 16.0;

/// $2^{32}$: beyond it $g(1/x^2) < 2^{-66}$, and $1/x$ is clamped here so that
/// $1/x^2$ stays normal.
const LARGE: f64 = 4_294_967_296.0;

/// $2^{500}$: beyond it $\operatorname{asinh}(1/x)$ is $1/x$ within a relative
/// $2^{-1000}$.
const HUGE: f64 = f64::from_bits(0x5f30_0000_0000_0000);

/// $2^{-1021}$, the least $|x|$ with $|x|/2$ normal.
const TINY: f64 = f64::from_bits(0x0020_0000_0000_0000);

/// The function an inverse hyperbolic sine kernel evaluates.
const SINE: u8 = 0;
const COSINE: u8 = 1;
const COSECANT: u8 = 2;
const SECANT: u8 = 3;

/// Inverse hyperbolic sine functions of one native format.
pub trait AreaSine: Sized {
    /// $\operatorname{asinh} x$, odd, with $\operatorname{asinh}(\pm\infty) = \pm\infty$.
    fn asinh(self) -> Self;

    /// $\operatorname{acosh} x \ge 0$ on $[1, \infty]$; NaN elsewhere.
    fn acosh(self) -> Self;

    /// $\operatorname{asinh}(1/x)$, odd: $\pm\infty$ at $\pm 0$ and $\pm 0$ at
    /// $\pm\infty$.
    fn acsch(self) -> Self;

    /// $\operatorname{acosh}(1/x)$ on $(0, 1]$, $+\infty$ at $+0$; NaN
    /// elsewhere, as $\operatorname{acosh}(-\infty)$ at $-0$.
    fn asech(self) -> Self;
}

/// Each function rounds the binary64 value of the widened operand once to
/// binary32.
impl AreaSine for f32 {
    #[inline]
    fn asinh(self) -> Self {
        Binary32AreaSine::<SINE>::evaluate(self, (), ())
    }

    #[inline]
    fn acosh(self) -> Self {
        Binary32AreaSine::<COSINE>::evaluate(self, (), ())
    }

    #[inline]
    fn acsch(self) -> Self {
        Binary32AreaSine::<COSECANT>::evaluate(self, (), ())
    }

    #[inline]
    fn asech(self) -> Self {
        Binary32AreaSine::<SECANT>::evaluate(self, (), ())
    }
}

impl AreaSine for f64 {
    #[inline]
    fn asinh(self) -> Self {
        Binary64AreaSine::<SINE>::evaluate(self, (), ())
    }

    #[inline]
    fn acosh(self) -> Self {
        Binary64AreaSine::<COSINE>::evaluate(self, (), ())
    }

    #[inline]
    fn acsch(self) -> Self {
        Binary64AreaSine::<COSECANT>::evaluate(self, (), ())
    }

    #[inline]
    fn asech(self) -> Self {
        Binary64AreaSine::<SECANT>::evaluate(self, (), ())
    }
}

/// A binary64 inverse hyperbolic sine function, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64AreaSine<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64AreaSine<FUNCTION> {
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
        match FUNCTION {
            SINE => {
                if magnitude < UPPER_LIMIT {
                    let (high, low) = Area::of::<M, false, false>(magnitude, 0.0);
                    (high + low).copysign(x)
                } else if magnitude < f64::INFINITY {
                    // ln 2|x| + g(1/x^2): the word of 2|x| as an integer.
                    Area::logarithm::<M, SINE, false>(
                        magnitude.to_bits() + (1 << 52),
                        1.0 / select_unpredictable(magnitude < LARGE, magnitude, LARGE),
                    )
                    .copysign(x)
                } else {
                    ExtremeAreaSine::<FUNCTION>::evaluate_cold(x, (), ())
                }
            }
            COSINE => {
                if x > 1.0 && x < UPPER_LIMIT {
                    // The half argument: (x - 1)/2 is exact, its square root a
                    // double word from the exact residual and one division.
                    let w = M::mul_add(0.5, x, -0.5);
                    let root = Root::sqrt(w);
                    let root_low = M::exact_mul_add(-root, root, w) * (0.5 / root);
                    let (high, low) = Area::of::<M, true, false>(root, root_low);
                    2.0 * (high + low)
                } else if (UPPER_LIMIT..f64::INFINITY).contains(&x) {
                    Area::logarithm::<M, COSINE, false>(
                        x.to_bits() + (1 << 52),
                        1.0 / select_unpredictable(x < LARGE, x, LARGE),
                    )
                } else {
                    ExtremeAreaSine::<FUNCTION>::evaluate_cold(x, (), ())
                }
            }
            COSECANT => {
                if magnitude > 0.0625 {
                    if magnitude < HUGE {
                        // 1/|x| as a double word.
                        let inverse = 1.0 / magnitude;
                        let inverse_low = M::exact_mul_add(-inverse, magnitude, 1.0) * inverse;
                        let (high, low) = Area::of::<M, true, false>(inverse, inverse_low);
                        (high + low).copysign(x)
                    } else {
                        ExtremeAreaSine::<FUNCTION>::evaluate_cold(x, (), ())
                    }
                } else if magnitude >= TINY {
                    // -ln(|x|/2) + g(x^2): the word of |x|/2.
                    Area::logarithm::<M, COSECANT, false>(
                        magnitude.to_bits() - (1 << 52),
                        select_unpredictable(magnitude > 1.0 / LARGE, magnitude, 1.0 / LARGE),
                    )
                    .copysign(x)
                } else {
                    ExtremeAreaSine::<FUNCTION>::evaluate_cold(x, (), ())
                }
            }
            _ => {
                if x > 0.0625 && x < 1.0 {
                    // The half argument: sqrt((1 - x)/(2x)) = (1 - x)/sqrt(2x(1 - x)),
                    // formed with one square root and one division (reusing 1/s
                    // for both the square-root low word and the quotient).
                    let double = x + x;
                    let complement = 1.0 - x;
                    let complement_low = (1.0 - complement) - x;
                    let (radicand, radicand_error) = M::two_product(double, complement);
                    let radicand_low = M::mul_add(double, complement_low, radicand_error);
                    let root = Root::sqrt(radicand);
                    let inverse = 1.0 / root;
                    let root_low =
                        (M::exact_mul_add(-root, root, radicand) + radicand_low) * (0.5 * inverse);
                    let (y, y_low) =
                        M::double_divide((complement, complement_low), (root, root_low), inverse);
                    let (high, low) = Area::of::<M, true, false>(y, y_low);
                    2.0 * (high + low)
                } else if (TINY..=0.0625).contains(&x) {
                    Area::logarithm::<M, SECANT, false>(
                        x.to_bits() - (1 << 52),
                        select_unpredictable(x > 1.0 / LARGE, x, 1.0 / LARGE),
                    )
                } else {
                    ExtremeAreaSine::<FUNCTION>::evaluate_cold(x, (), ())
                }
            }
        }
    }
}

/// A binary32 inverse hyperbolic sine function, evaluated in binary64 and
/// rounded once to binary32.
#[derive(Clone, Copy, Debug)]
struct Binary32AreaSine<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32AreaSine<FUNCTION> {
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
        let wide = f64::from(x);
        let magnitude = wide.abs();
        let value = match FUNCTION {
            SINE => {
                if magnitude < UPPER_LIMIT {
                    let (high, low) = Area::of::<M, false, true>(magnitude, 0.0);
                    high + low
                } else if magnitude < f64::INFINITY {
                    Area::logarithm::<M, SINE, true>(
                        magnitude.to_bits() + (1 << 52),
                        1.0 / select_unpredictable(magnitude < LARGE, magnitude, LARGE),
                    )
                } else {
                    ExtremeAreaSine::<SINE>::evaluate_cold(wide, (), ())
                }
            }
            COSECANT => {
                if magnitude > 0.0625 && magnitude < f64::INFINITY {
                    let (high, low) = Area::of::<M, false, true>(1.0 / magnitude, 0.0);
                    high + low
                } else if magnitude > 0.0 && magnitude <= 0.0625 {
                    Area::logarithm::<M, COSECANT, true>(
                        magnitude.to_bits() - (1 << 52),
                        select_unpredictable(magnitude > 1.0 / LARGE, magnitude, 1.0 / LARGE),
                    )
                } else {
                    ExtremeAreaSine::<COSECANT>::evaluate_cold(wide, (), ())
                }
            }
            COSINE => {
                if (1.0..f64::INFINITY).contains(&wide) {
                    let w = M::mul_add(magnitude, magnitude, -1.0);
                    let v = Root::sqrt(w) + magnitude;
                    Reduction::new32::<M, NATURAL_LOGARITHM>(v.to_bits())
                        .evaluate32::<M, NATURAL_LOGARITHM>()
                } else {
                    ExtremeAreaSine::<COSINE>::evaluate_cold(wide, (), ())
                }
            }
            _ => {
                if wide > 0.0 && wide <= 1.0 {
                    let inverse = 1.0 / magnitude;
                    let w = M::mul_add(-magnitude, magnitude, 1.0);
                    let v = M::mul_add(inverse, Root::sqrt(w), inverse);
                    Reduction::new32::<M, NATURAL_LOGARITHM>(v.to_bits())
                        .evaluate32::<M, NATURAL_LOGARITHM>()
                } else {
                    ExtremeAreaSine::<SECANT>::evaluate_cold(wide, (), ())
                }
            }
        };
        if FUNCTION == SINE || FUNCTION == COSECANT {
            (value as f32).copysign(x)
        } else {
            value as f32
        }
    }
}

/// NaN and infinite operands, $x \le 1$ for $\operatorname{acosh}$, and, for
/// the reciprocal functions, zeros, $|x| < 2^{-1021}$, $|x| \ge 2^{500}$, and
/// operands outside the domain.
#[derive(Clone, Copy, Debug)]
struct ExtremeAreaSine<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for ExtremeAreaSine<FUNCTION> {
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
        match FUNCTION {
            _ if x.is_nan() => x + x,
            SINE => x,
            COSINE | SECANT if x.to_bits() == 0x3ff0_0000_0000_0000 => 0.0,
            COSINE if x == f64::INFINITY => x,
            // 1/x is the infinity of a zero, a zero for an infinity, and within a
            // relative 2^-1000 of asinh(1/x) from 2^500 on.
            COSECANT if magnitude == 0.0 || magnitude >= HUGE => 1.0 / x,
            COSECANT => Area::logarithm::<M, COSECANT, false>(
                Reduction::word(magnitude).wrapping_sub(1 << 52),
                1.0 / LARGE,
            )
            .copysign(x),
            SECANT if x.to_bits() == 0 => f64::INFINITY,
            SECANT if x > 0.0 && x < TINY => Area::logarithm::<M, SECANT, false>(
                Reduction::word(x).wrapping_sub(1 << 52),
                1.0 / LARGE,
            ),
            _ => f64::NAN,
        }
    }
}

/// $\operatorname{asinh} y$ for $y \in [0, 16)$ and the logarithmic form.
#[derive(Clone, Copy, Debug)]
struct Area;

impl Area {
    /// An unevaluated sum for $\operatorname{asinh}(y + y_{l})$ ($y_{l}$ only
    /// when `LOW`), $0 \le y < 16$. When `NARROW`, evaluates the shorter
    /// binary32 odd series (degree 3) or single-word table (degree 7) without
    /// `two_product` or low words.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn of<M: Multiplier, const LOW: bool, const NARROW: bool>(y: f64, y_low: f64) -> (f64, f64) {
        if y < 0.03125 {
            let square = y * y;
            let [c0, c1, c2, c3, c4, c5] = Tables::AREA_SINE_SERIES;
            let fourth = square * square;
            let series = if NARROW {
                M::mul_add(
                    fourth,
                    M::mul_add(square, c3, c2),
                    M::mul_add(square, c1, c0),
                )
            } else {
                M::mul_add(
                    fourth * fourth,
                    M::mul_add(square, c5, c4),
                    M::mul_add(
                        fourth,
                        M::mul_add(square, c3, c2),
                        M::mul_add(square, c1, c0),
                    ),
                )
            };
            // y_l times the slope at y, 1 - y^2/2 to first order.
            let low = if LOW {
                M::mul_add(y * square, series, M::mul_add(-0.5 * square, y_low, y_low))
            } else {
                (y * square) * series
            };
            (y, low)
        } else {
            // The row from the bits of y, and h = y - c, exact (Sterbenz).
            let bits = y.to_bits();
            let row = usize::try_from(bits >> 48)
                .unwrap_or(BASE)
                .wrapping_sub(BASE)
                .min(LAST);
            let h = y - f64::from_bits(((bits >> 47) | 1) << 47);
            let [anchor, anchor_low, slope, slope_low] = Tables::AREA_SINE_TABLE
                .get(row)
                .copied()
                .unwrap_or_default();
            let [b2, b3, b4, b5, b6, b7, b8, b9, b10, b11] = Tables::AREA_SINE_COEFFICIENTS
                .get(row)
                .copied()
                .unwrap_or_default();
            let square = h * h;
            let fourth = square * square;
            if NARROW {
                let series = M::mul_add(
                    fourth,
                    M::mul_add(square, b7, M::mul_add(h, b6, b5)),
                    M::mul_add(square, M::mul_add(h, b4, b3), M::mul_add(h, b2, slope)),
                );
                return (anchor, h * series);
            }
            let (product, product_error) = M::two_product(slope, h);
            let series = M::mul_add(
                fourth,
                M::mul_add(
                    fourth,
                    M::mul_add(square, b11, M::mul_add(h, b10, b9)),
                    M::mul_add(square, M::mul_add(h, b8, b7), M::mul_add(h, b6, b5)),
                ),
                M::mul_add(square, M::mul_add(h, b4, b3), M::mul_add(h, b2, slope_low)),
            );
            // y_l times the slope at y, b_1 + 2 b_2 h to first order.
            let error = if LOW {
                M::mul_add(M::mul_add(b2 + b2, h, slope), y_low, product_error)
            } else {
                product_error
            };
            // Fast2Sum: asinh c > |b_1 h|.
            let high = anchor + product;
            (
                high,
                M::mul_add(
                    h,
                    series,
                    error + (anchor_low + ((anchor - high) + product)),
                ),
            )
        }
    }

    /// $\ln w + g(\pm y^2)$ for `SINE` and `COSINE`, and
    /// $-\ln w + g(\pm y^2)$ for the reciprocal functions, rounded once, for
    /// the word of $w = 2|x|$ or $|x|/2$ and $y^2 \le 2^{-8}$ normal. When
    /// `NARROW`, uses `Reduction::new32` and `evaluate32`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn logarithm<M: Multiplier, const FUNCTION: u8, const NARROW: bool>(word: u64, y: f64) -> f64 {
        let [c0, c1, c2, c3, c4] = Tables::AREA_SINE_CORRECTIONS
            .get(usize::from(FUNCTION == COSINE || FUNCTION == SECANT))
            .copied()
            .unwrap_or_default();
        let t = y * y;
        let square = t * t;
        let correction = t * M::mul_add(
            square,
            M::mul_add(square, c4, M::mul_add(t, c3, c2)),
            M::mul_add(t, c1, c0),
        );
        if NARROW {
            let logarithm =
                Reduction::new32::<M, NATURAL_LOGARITHM>(word).evaluate32::<M, NATURAL_LOGARITHM>();
            if FUNCTION == SINE {
                logarithm + correction
            } else {
                correction - logarithm
            }
        } else {
            let (high, tail) =
                Reduction::new::<M, NATURAL_LOGARITHM>(word).evaluate::<M, NATURAL_LOGARITHM>(-0.0);
            if FUNCTION == SINE || FUNCTION == COSINE {
                high + (tail + correction)
            } else {
                -(high + (tail - correction))
            }
        }
    }
}
