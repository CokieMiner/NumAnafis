//! The complex error functions: $w(z)$, $\operatorname{erfcx} z = w(iz)$,
//! Dawson's integral $D(z)$, $\operatorname{erf} z$,
//! $\operatorname{erfc} z = 1 - \operatorname{erf} z$, and
//! $\operatorname{erfi} z = -i\operatorname{erf}(iz)$, from the first-quadrant
//! kernels of `faddeeva.rs` at $(a, b) = (|x|, |y|)$ or $(b, a)$:
//!
//! - $w$: $w(-\bar z) = \overline{w(z)}$ for $y \ge 0$, and $2e^{-z^2} - w(-z)$
//!   below ($e^{-z^2} + i\kappa\overline{D(a + ib)}$ on $b \le 1/2$, $1/2 < a < 8$);
//! - $D$: odd, $D(\bar z) = \overline{D(z)}$;
//! - $\operatorname{erf}$, $\operatorname{erfc}$: $\tfrac{2i}{\sqrt\pi}e^{-z^2}\overline{D(b + ia)}$
//!   on the near-imaginary strip and $1 - e^{-z^2}\overline{w(b + ia)}$ elsewhere.
//!
//! Fast paths cover $[2^{-900}, 2^{20})$ with $|y^2 - x^2| < 700$ plus direct
//! saturation from $|y^2 - x^2| \ge 750$; `ExtremeComplexError` handles axes,
//! nonfinites, and `Wide` evaluations (`faddeeva_wide.rs`). Binary32 runs the
//! single-word binary64 path (`faddeeva_narrow.rs`) and narrows once. Proofs:
//! `complex_error.md`.

use crate::types::Complex;

use super::{
    Binary, DawsonIntegral, ErrorFunction, Faddeeva, Kernel, Multiplier, Tables, Wide, WideDawson,
    WideExponential, WideFaddeeva,
};

/// The function a kernel evaluates.
const FADDEEVA: u8 = 0;
const SCALED: u8 = 1;
const DAWSON: u8 = 2;
const ERROR: u8 = 3;
const COMPLEMENT: u8 = 4;
const IMAGINARY: u8 = 5;

/// 700: below it $e^{|y^2 - x^2|}$ and its scale $2^m$ lie in
/// $[2^{-1011}, 2^{1011}]$ (normal, with $2\cdot 2^m$ normal as well).
const EXPONENT: f64 = 700.0;

/// 750: for $y^2 - x^2 \le -750$, $2e^{-z^2} < 2^{-1081}$, below $2^{-170}$ of
/// either component of $w(-z)$ in the fast domain.
const DECAYED: f64 = 750.0;

/// $2^{-1021}$: from it on, $(h + l)2^m$ is normal and scaling by $2^m$ is exact.
const NORMAL_GUARD: f64 = f64::from_bits(0x0020_0000_0000_0000);

/// The word bounds of the fast component window $[2^{-900}, 2^{20})$.
const MIN_BITS: u64 = Faddeeva::TINY.to_bits();
const SPAN_BITS: u64 = Faddeeva::HUGE.to_bits() - MIN_BITS;

/// The sign bit.
const SIGN: u64 = 0x8000_0000_0000_0000;

/// The complex error functions of one native format.
pub trait ComplexErrorFunction: Sized {
    /// $\operatorname{erf} z = \frac{2}{\sqrt\pi}\int_{0}^{z} e^{-s^2}ds$: odd, with
    /// $\operatorname{erf}\bar z = \overline{\operatorname{erf} z}$, and the real
    /// `erf` on the real axis.
    fn erf(self) -> Self;

    /// $\operatorname{erfc} z = 1 - \operatorname{erf} z$, with
    /// $\operatorname{erfc}\bar z = \overline{\operatorname{erfc} z}$.
    fn erfc(self) -> Self;

    /// $\operatorname{erfcx} z = e^{z^2}\operatorname{erfc} z = w(iz)$.
    fn erfcx(self) -> Self;

    /// $\operatorname{erfi} z = -i\operatorname{erf}(iz)$.
    fn erfi(self) -> Self;

    /// $D(z) = \frac{\sqrt\pi}{2}e^{-z^2}\operatorname{erfi} z$: odd, with
    /// $D(\bar z) = \overline{D(z)}$.
    fn dawson(self) -> Self;

    /// $w(z) = e^{-z^2}\operatorname{erfc}(-iz)$, with
    /// $w(-\bar z) = \overline{w(z)}$.
    fn faddeeva(self) -> Self;
}

impl ComplexErrorFunction for Complex<f32> {
    #[inline]
    fn erf(self) -> Self {
        Binary32ComplexError::<ERROR>::evaluate(self, (), ())
    }

    #[inline]
    fn erfc(self) -> Self {
        Binary32ComplexError::<COMPLEMENT>::evaluate(self, (), ())
    }

    #[inline]
    fn erfcx(self) -> Self {
        Binary32ComplexError::<SCALED>::evaluate(self, (), ())
    }

    #[inline]
    fn erfi(self) -> Self {
        Binary32ComplexError::<IMAGINARY>::evaluate(self, (), ())
    }

    #[inline]
    fn dawson(self) -> Self {
        Binary32ComplexError::<DAWSON>::evaluate(self, (), ())
    }

    #[inline]
    fn faddeeva(self) -> Self {
        Binary32ComplexError::<FADDEEVA>::evaluate(self, (), ())
    }
}

impl ComplexErrorFunction for Complex<f64> {
    #[inline]
    fn erf(self) -> Self {
        Binary64ComplexError::<ERROR>::evaluate(self, (), ())
    }

    #[inline]
    fn erfc(self) -> Self {
        Binary64ComplexError::<COMPLEMENT>::evaluate(self, (), ())
    }

    #[inline]
    fn erfcx(self) -> Self {
        Binary64ComplexError::<SCALED>::evaluate(self, (), ())
    }

    #[inline]
    fn erfi(self) -> Self {
        Binary64ComplexError::<IMAGINARY>::evaluate(self, (), ())
    }

    #[inline]
    fn dawson(self) -> Self {
        Binary64ComplexError::<DAWSON>::evaluate(self, (), ())
    }

    #[inline]
    fn faddeeva(self) -> Self {
        Binary64ComplexError::<FADDEEVA>::evaluate(self, (), ())
    }
}

/// Binary32 complex error functions: the binary64 kernel with the single-word
/// series of `faddeeva_narrow.rs` at the widened operand, each component
/// rounded once more.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexError<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32ComplexError<FUNCTION> {
    type First = Complex<f32>;
    type Second = ();
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f32>, (): (), (): ()) -> Complex<f32> {
        let wide = evaluate::<M, FUNCTION, true>(f64::from(z.re), f64::from(z.im));
        Complex {
            re: wide.re as f32,
            im: wide.im as f32,
        }
    }
}

/// Binary64 complex error functions, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexError<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64ComplexError<FUNCTION> {
    type First = Complex<f64>;
    type Second = ();
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f64>, (): (), (): ()) -> Complex<f64> {
        evaluate::<M, FUNCTION, false>(z.re, z.im)
    }
}

/// The function `FUNCTION` at $x + iy$, with the single-word series when
/// `NARROW` is set.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn evaluate<M: Multiplier, const FUNCTION: u8, const NARROW: bool>(x: f64, y: f64) -> Complex<f64> {
    match FUNCTION {
        FADDEEVA => faddeeva::<M, NARROW>(x, y),
        SCALED => faddeeva::<M, NARROW>(-y, x),
        DAWSON => dawson::<M, NARROW>(x, y),
        ERROR => error_or_complement::<M, false, NARROW>(x, y),
        COMPLEMENT => error_or_complement::<M, true, NARROW>(x, y),
        _ => {
            let value = error_or_complement::<M, false, NARROW>(-y, x);
            Complex {
                re: value.im,
                im: -value.re,
            }
        }
    }
}

/// $w(x + iy)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn faddeeva<M: Multiplier, const NARROW: bool>(x: f64, y: f64) -> Complex<f64> {
    let (a, b) = (x.abs(), y.abs());
    let x_sign = x.to_bits() & SIGN;
    let flip = |value: f64| f64::from_bits(value.to_bits() ^ x_sign);
    let upper = y >= 0.0;
    let gap = M::mul_add(b, b, -(a * a));
    #[expect(
        clippy::needless_bitwise_bool,
        reason = "Branchless validation prevents jump-threading `quadrant_band` twice"
    )]
    let (moderate_a, moderate_b, inside) = {
        let ok_a = a.to_bits().wrapping_sub(MIN_BITS) < SPAN_BITS;
        let ok_b = b.to_bits().wrapping_sub(MIN_BITS) < SPAN_BITS;
        let upper_ok =
            ok_a & (b < Faddeeva::HUGE) & ((a < Faddeeva::FADED) | (b >= Faddeeva::TINY));
        let lower_ok = ok_a & ok_b & (gap < EXPONENT) & ((gap > -EXPONENT) | (gap <= -DECAYED));
        (ok_a, ok_b, (upper & upper_ok) | (!upper & lower_ok))
    };
    if !inside {
        if !upper && moderate_a && moderate_b && gap >= DECAYED {
            let [(sine, _), (cosine, _)] = Faddeeva::phase_trig::<M>(a, b);
            if cosine.abs() > 1e-4 && sine.abs() > 1e-4 {
                return Complex {
                    re: f64::INFINITY.copysign(cosine),
                    im: f64::INFINITY.copysign(flip(sine)),
                };
            }
        }
        return ExtremeComplexError::evaluate_cold(x, y, FADDEEVA);
    }
    let ([(real, real_low), (imaginary, imaginary_low)], done) =
        Faddeeva::quadrant_band::<M, NARROW>(a, b, !upper);
    if upper || done {
        Complex {
            re: real + real_low,
            im: flip(imaginary + imaginary_low),
        }
    } else if gap <= -DECAYED {
        // 2e^(-z^2) < 2^-1081 is negligible beside w(-z).
        Complex {
            re: -(real + real_low),
            im: flip(imaginary + imaginary_low),
        }
    } else {
        // 2e^(-z^2) - w(-z), w(-z) = w(a + ib) or its conjugate.
        let ([(g_re, g_re_low), (g_im, g_im_low)], exponent) =
            Faddeeva::gaussian_with::<M>(a, b, None);
        let scale = f64::from_bits(((exponent + 1024) << 52).cast_unsigned());
        let (re_sum, re_err) =
            f64::double_sum((g_re * scale, g_re_low * scale), (-real, -real_low));
        let (im_sum, im_err) = f64::double_sum(
            (flip(-g_im * scale), flip(-g_im_low * scale)),
            (flip(imaginary), flip(imaginary_low)),
        );
        Complex {
            re: re_sum + re_err,
            im: im_sum + im_err,
        }
    }
}

/// $D(x + iy)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn dawson<M: Multiplier, const NARROW: bool>(x: f64, y: f64) -> Complex<f64> {
    let (a, b) = (x.abs(), y.abs());
    let (x_sign, y_sign) = (x.to_bits() & SIGN, y.to_bits() & SIGN);
    let gap = M::mul_add(b, b, -(a * a));
    let moderate = (a.to_bits().wrapping_sub(MIN_BITS) < SPAN_BITS)
        && (b.to_bits().wrapping_sub(MIN_BITS) < SPAN_BITS);
    if moderate && gap < EXPONENT {
        let [(real, real_low), (imaginary, imaginary_low)] = Faddeeva::dawson::<M, NARROW>(a, b);
        Complex {
            re: f64::from_bits((real + real_low).to_bits() ^ x_sign),
            im: f64::from_bits((imaginary + imaginary_low).to_bits() ^ y_sign),
        }
    } else {
        if moderate && gap >= DECAYED {
            let [(sine, _), (cosine, _)] = Faddeeva::phase_trig::<M>(a, b);
            if cosine.abs() > 1e-4 && sine.abs() > 1e-4 {
                return Complex {
                    re: f64::INFINITY.copysign(f64::from_bits(sine.to_bits() ^ x_sign)),
                    im: f64::INFINITY.copysign(f64::from_bits(cosine.to_bits() ^ y_sign)),
                };
            }
        }
        ExtremeComplexError::evaluate_cold(x, y, DAWSON)
    }
}

/// $\operatorname{erf}(x + iy)$ (`COMPLEMENT_FN = false`) or
/// $\operatorname{erfc}(x + iy)$ (`COMPLEMENT_FN = true`).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn error_or_complement<M: Multiplier, const COMPLEMENT_FN: bool, const NARROW: bool>(
    x: f64,
    y: f64,
) -> Complex<f64> {
    let (a, b) = (x.abs(), y.abs());
    let (x_sign, y_sign) = (x.to_bits() & SIGN, y.to_bits() & SIGN);
    let flip_x = |value: f64| f64::from_bits(value.to_bits() ^ x_sign);
    let gap = M::mul_add(b, b, -(a * a));
    let moderate = (a.to_bits().wrapping_sub(MIN_BITS) < SPAN_BITS)
        && (b.to_bits().wrapping_sub(MIN_BITS) < SPAN_BITS);
    if !(moderate && gap.abs() < EXPONENT) {
        if moderate
            && gap.abs() >= DECAYED
            && let Some(saturated) = error_saturated::<M, COMPLEMENT_FN>(x, y, a, b, gap)
        {
            return saturated;
        }
        return ExtremeComplexError::evaluate_cold(
            x,
            y,
            if COMPLEMENT_FN { COMPLEMENT } else { ERROR },
        );
    }
    #[expect(
        clippy::needless_bitwise_bool,
        reason = "Branchless flag prevents jump-threading `error_pair` and `gaussian_with` twice"
    )]
    let use_dawson = (a <= 0.5) & ((b > 0.5) | ((!COMPLEMENT_FN) & (a < 0.5)));
    let [first, second] = Faddeeva::error_pair::<M, NARROW>(a, b, use_dawson);
    let ([g_re, g_im], exponent) =
        Faddeeva::gaussian_with::<M>(a, b, use_dawson.then(|| Tables::TWO_OVER_ROOT_PI.into()));
    let scale = f64::from_bits(((exponent + 1023) << 52).cast_unsigned());
    let (real_factor, imag_factor) = if use_dawson {
        (second, first)
    } else {
        (first, (-second.0, -second.1))
    };
    let (re_val, re_low) = f64::double_sum(
        M::double_product(real_factor, g_re),
        M::double_product((-imag_factor.0, -imag_factor.1), g_im),
    );
    let (im_val, im_low) = f64::double_sum(
        M::double_product(imag_factor, g_re),
        M::double_product(real_factor, g_im),
    );
    let im_sum = scale_round((im_val, im_low), scale, exponent);
    let im_signed = if use_dawson ^ COMPLEMENT_FN {
        im_sum
    } else {
        -im_sum
    };
    let im = f64::from_bits(im_signed.to_bits() ^ y_sign);
    let re = if COMPLEMENT_FN {
        if use_dawson {
            let (sum, sum_low) = f64::double_sum(
                (1.0, 0.0),
                (flip_x(-re_val * scale), flip_x(-re_low * scale)),
            );
            sum + sum_low
        } else if x < 0.0 {
            let (sum, sum_low) = f64::double_sum((2.0, 0.0), (-re_val * scale, -re_low * scale));
            sum + sum_low
        } else {
            scale_round((re_val, re_low), scale, exponent)
        }
    } else if use_dawson {
        flip_x(scale_round((re_val, re_low), scale, exponent))
    } else {
        let (sum, sum_low) = f64::double_sum((1.0, 0.0), (-re_val * scale, -re_low * scale));
        flip_x(sum + sum_low)
    };
    Complex { re, im }
}

/// Fast saturation / underflow for `erf` and `erfc` when $|b^2 - a^2| \ge 750$
/// and both components lie in $[2^{-900}, 2^{20})$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn error_saturated<M: Multiplier, const COMPLEMENT_FN: bool>(
    x: f64,
    y: f64,
    a: f64,
    b: f64,
    gap: f64,
) -> Option<Complex<f64>> {
    let [(sine, _), (cosine, _)] = Faddeeva::phase_trig::<M>(a, b);
    let unit_re = M::mul_add(a, cosine, -(b * sine));
    let unit_im = M::mul_add(b, cosine, a * sine);
    let margin = 0.02 * a.max(b);
    if unit_re.abs() <= margin || unit_im.abs() <= margin {
        return None;
    }
    let (x_sign, y_sign) = (x.to_bits() & SIGN, y.to_bits() & SIGN);
    let result = if gap >= DECAYED {
        if COMPLEMENT_FN {
            Complex {
                re: f64::INFINITY.copysign(if x < 0.0 { -unit_re } else { unit_re }),
                im: f64::INFINITY.copysign(f64::from_bits((-unit_im).to_bits() ^ y_sign)),
            }
        } else {
            Complex {
                re: f64::INFINITY.copysign(f64::from_bits((-unit_re).to_bits() ^ x_sign)),
                im: f64::INFINITY.copysign(f64::from_bits(unit_im.to_bits() ^ y_sign)),
            }
        }
    } else if COMPLEMENT_FN {
        Complex {
            re: if x < 0.0 {
                2.0
            } else {
                0.0_f64.copysign(unit_re)
            },
            im: f64::from_bits(0.0_f64.copysign(-unit_im).to_bits() ^ y_sign),
        }
    } else {
        Complex {
            re: 1.0_f64.copysign(x),
            im: f64::from_bits(0.0_f64.copysign(unit_im).to_bits() ^ y_sign),
        }
    };
    Some(result)
}

/// $(h + l)2^m$ rounded once: exact multiplication by `scale = 2^m` when the
/// product stays normal, and `Wide::round` below $2^{-1021}$ so subnormal
/// results never double-round.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn scale_round(pair: (f64, f64), scale: f64, exponent: i64) -> f64 {
    let value = (pair.0 + pair.1) * scale;
    if value.abs() < NORMAL_GUARD {
        return scale_subnormal(pair, exponent);
    }
    value
}

/// Cold single-rounding fallback for subnormal or underflowed scaled sums.
#[cold]
#[inline(never)]
fn scale_subnormal(pair: (f64, f64), exponent: i64) -> f64 {
    let rounded = Wide::new(pair, exponent).round();
    if rounded == 0.0 {
        0.0_f64.copysign(pair.0 + pair.1)
    } else {
        rounded
    }
}

/// The operands outside the fast paths of $w$, $D$, $\operatorname{erf}$,
/// and $\operatorname{erfc}$: NaN, axes, infinities, and remaining finite
/// operands in `Wide`.
#[derive(Clone, Copy, Debug)]
struct ExtremeComplexError;

impl Kernel for ExtremeComplexError {
    type First = f64;
    type Second = f64;
    type Third = u8;
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, function: u8) -> Complex<f64> {
        let zero = |sign: f64| 0.0_f64.copysign(sign);
        let special = match function {
            _ if x.is_nan() || y.is_nan() => Some((f64::NAN, f64::NAN)),
            FADDEEVA if x == 0.0 => Some((ErrorFunction::erfcx(y), x)),
            DAWSON if y == 0.0 => Some((DawsonIntegral::dawson(x), y)),
            DAWSON if x == 0.0 && y.is_infinite() => Some((x, y)),
            ERROR if y == 0.0 => Some((ErrorFunction::erf(x), y)),
            ERROR if x == 0.0 => Some((x, DawsonIntegral::erfi(y))),
            COMPLEMENT if y == 0.0 => Some((ErrorFunction::erfc(x), -y)),
            COMPLEMENT if x == 0.0 => Some((1.0, -DawsonIntegral::erfi(y))),
            FADDEEVA if (x.is_infinite() || y.is_infinite()) && y >= 0.0 => Some((0.0, zero(x))),
            FADDEEVA if x.is_infinite() && y.is_finite() => Some((-0.0, zero(x))),
            DAWSON if x.is_infinite() && y.is_finite() => Some((zero(x), zero(-y))),
            ERROR if x.is_infinite() && y.is_finite() => Some((1.0_f64.copysign(x), zero(y))),
            COMPLEMENT if x.is_infinite() && y.is_finite() => {
                Some((if x > 0.0 { 0.0 } else { 2.0 }, zero(-y)))
            }
            _ if x.is_infinite() || y.is_infinite() => Some((f64::NAN, f64::NAN)),
            _ => None,
        };
        if let Some((re, im)) = special {
            return Complex { re, im };
        }
        let lift = |component: f64, other: f64| {
            if component < Faddeeva::TINY && other < Faddeeva::HUGE {
                (component * Faddeeva::LIFT, Faddeeva::LIFT_EXPONENT)
            } else {
                (component, 0)
            }
        };
        let (a, a_lift) = lift(x.abs(), y.abs());
        let (b, b_lift) = if function == FADDEEVA {
            (y.abs(), 0)
        } else {
            lift(y.abs(), x.abs())
        };
        let flip =
            |value: f64, source: f64| f64::from_bits(value.to_bits() ^ (source.to_bits() & SIGN));
        match function {
            FADDEEVA => {
                let [w_re, w_im] = WideFaddeeva::evaluate_cold(a, b, ());
                let [real, imaginary] = if y >= 0.0 {
                    [w_re, w_im]
                } else {
                    let [g_re, g_im] = WideExponential::evaluate_cold(a, b, ());
                    [
                        g_re.plus(g_re).plus(w_re.negated()),
                        w_im.plus(g_im.plus(g_im).negated()),
                    ]
                };
                Complex {
                    re: real.round(),
                    im: flip(imaginary.scale(-a_lift).round(), x),
                }
            }
            DAWSON => {
                let [real, imaginary] = WideDawson::evaluate_cold(a, b, ());
                let re = if x == 0.0 {
                    x
                } else {
                    flip(real.scale(-a_lift).round(), x)
                };
                Complex {
                    re,
                    im: flip(imaginary.scale(-b_lift).round(), y),
                }
            }
            _ => wide_error::<M>(x, y, function, (a, a_lift), (b, b_lift)),
        }
    }
}

/// $\operatorname{erf}$ and $\operatorname{erfc}$ in `Wide` at the lifted
/// components $(a, k_{a})$ and $(b, k_{b})$ of $x + iy$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn wide_error<M: Multiplier>(
    x: f64,
    y: f64,
    function: u8,
    (a, a_lift): (f64, i64),
    (b, b_lift): (f64, i64),
) -> Complex<f64> {
    let one = Wide::new((1.0, 0.0), 0);
    let kappa = Wide::new(Tables::TWO_OVER_ROOT_PI.into(), 0);
    let flip =
        |value: f64, source: f64| f64::from_bits(value.to_bits() ^ (source.to_bits() & SIGN));
    let shifted = |value: Wide, shift: i64| value.scale(-shift).round();
    let [g_re, g_im] = WideExponential::evaluate_cold(a, b, ());
    if a < 0.5 && (function == ERROR || a_lift != 0) {
        let [alpha, beta] = WideDawson::evaluate_cold(b, a, ());
        let [prod_re, prod_im] = Wide::complex_product::<M>([beta, alpha], [g_re, g_im]);
        let (real, imaginary) = (kappa.times::<M>(prod_re), kappa.times::<M>(prod_im));
        if function == ERROR {
            return Complex {
                re: flip(shifted(real, a_lift), x),
                im: flip(shifted(imaginary, b_lift), y),
            };
        }
        let signed = if x < 0.0 { real.negated() } else { real };
        let re = one.plus(signed.scale(-a_lift).negated()).round();
        return Complex {
            re,
            im: flip(-shifted(imaginary, b_lift), y),
        };
    }
    let [part, part_im] = WideFaddeeva::evaluate_cold(b, a, ());
    let [product, other] = Wide::complex_product::<M>([part, part_im.negated()], [g_re, g_im]);
    let real = if function == ERROR {
        one.plus(product.negated())
    } else if x < 0.0 {
        one.plus(one).plus(product.negated())
    } else {
        product
    };
    let imaginary = if function == ERROR {
        other.negated()
    } else {
        other
    };
    let re = if function == ERROR {
        flip(real.round(), x)
    } else {
        real.round()
    };
    Complex {
        re,
        im: flip(shifted(imaginary, b_lift), y),
    }
}
