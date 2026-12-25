//! The complex gamma function and the principal branch of its logarithm.
//!
//! The kernels evaluate in the upper half plane, $y \ge +0$, and conjugate:
//! $\ln\Gamma(\bar z) = \overline{\ln\Gamma(z)}$ off the cut $(-\infty, 0]$,
//! whose sides $x \pm i0$ take $\ln|\Gamma(x)| \pm i\pi\lfloor x\rfloor$. For
//! $x \ge 1/2$, the recurrence and Stirling's series of
//! `complex_gamma_series.rs` give $\ln\Gamma(z)$; for $x < 1/2$ the reflection,
//! with $r$ the integer nearest $x$ and $g = x - r$,
//! $\ln\Gamma(z) = \ln\pi - \overline{\ln\Gamma(1 - \bar z)} - \ln\sin(\pi(g + iy)) + i\pi r$,
//! exact on its branch for $y > 0$ (DLMF 5.5.3). $\Gamma(z)$ is the exponential
//! of the same sum modulo $2\pi i$ with sign $(-1)^{r}$. Binary32 evaluates
//! single-word binary64 paths (`complex_narrow.rs`) in the moderate domain and
//! narrows the binary64 result elsewhere. The proofs are in `complex_gamma.md`.

use crate::types::Complex;

use super::{
    Angle, Beta, Binary, ComplexGamma, ComplexLogarithm, ComplexQuotient, DIGAMMA, FixedPower,
    GAMMA, Gamma, GammaFunction, Kernel, LOGARITHM, Multiplier, NATURAL_BASE, NATURAL_LOGARITHM,
    Polygamma, PolygammaFunction, Power, Reduction, Rounding, SHIFT, Scaled, Tables,
};

/// The sign bit.
const SIGN: u64 = 0x8000_0000_0000_0000;

/// The word of $2^{-400}$ and the span of words from it to $2^{400}$.
const MINIMUM: u64 = 0x26f0_0000_0000_0000;
const WINDOW: u64 = 0x3200_0000_0000_0000;

/// $2^{-400}$, $2^{-300}$, $2^{400}$, $2^{51}$, and $64$.
const TINY: f64 = f64::from_bits(0x26f0_0000_0000_0000);
const SMALL: f64 = f64::from_bits(0x2d30_0000_0000_0000);
const LARGE: f64 = f64::from_bits(0x58f0_0000_0000_0000);
const HALVES: f64 = f64::from_bits(0x4320_0000_0000_0000);
const LIMIT: f64 = 64.0;

/// From 320, even $2^{-1074}\Gamma(x)\psi(x)$ overflows.
const SLIGHT_LIMIT: f64 = 320.0;

/// The complex gamma function and its logarithm of one native format.
pub trait ComplexGammaFunction: Sized {
    /// $\Gamma(z)$, with $\Gamma(\bar z) = \overline{\Gamma(z)}$: the real
    /// `gamma` with an imaginary zero of the sign of $y$ on the real axis
    /// (NaN at the poles), $+0$ at $|y| = \infty$ or $x = -\infty$ off the
    /// axis, NaN at $x = +\infty$ off the axis.
    fn gamma(self) -> Self;

    /// The principal $\ln\Gamma(z)$, analytic off $(-\infty, 0]$ and real on
    /// the positive axis: $\ln|\Gamma(x)| \pm i\pi\lfloor x\rfloor$ on the
    /// sides $x \pm i0$ of the cut; infinite operands give the infinite limits
    /// along their directions.
    fn lgamma(self) -> Self;
}

impl ComplexGammaFunction for Complex<f32> {
    #[inline]
    fn gamma(self) -> Self {
        Binary32ComplexGamma::<GAMMA>::evaluate(self, (), ())
    }

    #[inline]
    fn lgamma(self) -> Self {
        Binary32ComplexGamma::<LOGARITHM>::evaluate(self, (), ())
    }
}

impl ComplexGammaFunction for Complex<f64> {
    #[inline]
    fn gamma(self) -> Self {
        Binary64ComplexGamma::<GAMMA>::evaluate(self, (), ())
    }

    #[inline]
    fn lgamma(self) -> Self {
        Binary64ComplexGamma::<LOGARITHM>::evaluate(self, (), ())
    }
}

/// Binary32 $\Gamma$ or $\ln\Gamma$: single-word binary64 fast path where
/// applicable, narrowed binary64 elsewhere.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexGamma<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32ComplexGamma<FUNCTION> {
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
        if let Some(value) = ComplexGamma::fast_gamma32::<M, FUNCTION>(z) {
            return value;
        }
        let z64 = Complex {
            re: f64::from(z.re),
            im: f64::from(z.im),
        };
        let wide = Binary64ComplexGamma::<FUNCTION>::evaluate(z64, (), ());
        Complex {
            re: wide.re as f32,
            im: wide.im as f32,
        }
    }
}

/// Binary64 $\Gamma$ or $\ln\Gamma$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexGamma<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64ComplexGamma<FUNCTION> {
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
        let sign = z.im.to_bits() & SIGN;
        let (x, y) = (z.re, z.im.abs());
        let Complex { re, im } = fast::<M, FUNCTION>(x, y)
            .unwrap_or_else(|| CompleteComplexGamma::<FUNCTION>::evaluate_cold(x, y, ()));
        Complex {
            re,
            im: f64::from_bits(im.to_bits() ^ sign),
        }
    }
}

/// Cold binary64 complex $\Gamma$ or $\ln\Gamma$ for $y \ge +0$, dispatched
/// out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
struct CompleteComplexGamma<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for CompleteComplexGamma<FUNCTION> {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, (): ()) -> Complex<f64> {
        if x.is_nan() || y.is_nan() {
            return Complex {
                re: f64::NAN,
                im: f64::NAN,
            };
        }
        if y == 0.0 {
            return axis::<M, FUNCTION>(x);
        }
        if x.is_infinite() || y.is_infinite() {
            return infinite::<FUNCTION>(x, y);
        }
        let magnitude = x.abs();
        if magnitude < SMALL && y < SMALL {
            let z = Complex { re: x, im: y };
            return if FUNCTION == GAMMA {
                let Complex { re, im } = ComplexQuotient::reciprocal(z);
                Complex {
                    re: re + PolygammaFunction::digamma(1.0),
                    im,
                }
            } else {
                let Complex { re, im } = ComplexLogarithm::ln(z);
                Complex { re: -re, im: -im }
            };
        }
        if y < TINY {
            return slight::<M, FUNCTION>(x, y);
        }
        let along = if magnitude < TINY { 0.0 } else { x };
        if FUNCTION == LOGARITHM {
            if along > -HALVES && along < LARGE && y < LARGE {
                let ([real, imaginary], _) =
                    ComplexGamma::exponent::<M, LOGARITHM, true, false>((along, 0.0), (y, 0.0))
                        .unwrap_or_default();
                Complex {
                    re: real.0 + real.1,
                    im: imaginary.0 + imaginary.1,
                }
            } else {
                huge::<M>(along, y)
            }
        } else if along > -LIMIT && along < LIMIT && y < LIMIT {
            let ([real, imaginary], parity) =
                ComplexGamma::exponent::<M, GAMMA, true, false>((along, 0.0), (y, 0.0))
                    .unwrap_or_default();
            let (a, a_low) = real.0.two_sum(real.1);
            let (b, b_low) = imaginary.0.two_sum(imaginary.1);
            let pairs = Angle::radians_sum::<M>(b, b_low).sine_cosine::<M>();
            let [sine, cosine] = Power::cold_product::<M, NATURAL_BASE>(a, a_low, pairs, [0, 0]);
            let [(sine_high, _), (cosine_high, _)] = pairs;
            Complex {
                re: f64::from_bits(
                    if cosine_high == 0.0 { 0.0 } else { cosine }.to_bits() ^ parity,
                ),
                im: f64::from_bits(if sine_high == 0.0 { 0.0 } else { sine }.to_bits() ^ parity),
            }
        } else if y * (PolygammaFunction::digamma(along).abs() + 1.0)
            < f64::from_bits(0x3c30_0000_0000_0000)
        {
            slight::<M, GAMMA>(along, y)
        } else {
            FixedComplexGamma::evaluate_cold(along, y, ())
        }
    }
}

/// $\Gamma$ for $y \ge 2^{-400}$ beyond magnitude 64, outlined as a cold
/// `Kernel` to keep its 3 KB `FixedPower` buffer off `CompleteComplexGamma`.
#[derive(Clone, Copy, Debug)]
struct FixedComplexGamma;

impl Kernel for FixedComplexGamma {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, (): ()) -> Complex<f64> {
        let [constant, constant_low] = Tables::LOG_ROOT_TWO_PI;
        if x >= -y || y >= 12.0 {
            let [(mu, mu_low), (nu, nu_low)] = ComplexGamma::correction::<M>(x, 0.0, y);
            return FixedPower::exponential::<M>(
                &[((x, 0.0), (y, 0.0), 0, &[(x, y), (-0.5, 0.0)])],
                &[
                    (-x, -y, 0),
                    (constant, 0.0, 0),
                    (constant_low, 0.0, 0),
                    (mu, nu, 0),
                    (mu_low, nu_low, 0),
                ],
            );
        }
        let shifted = Rounding::round(x);
        let ([(sine, sine_low), (angle, angle_low)], sine_parity) =
            ComplexGamma::sine::<M, false>((x - shifted, 0.0), (y, 0.0));
        let parity = Beta::parity(shifted) ^ sine_parity;
        let [(mu, mu_low), (nu, nu_low)] = ComplexGamma::correction::<M>(-x, 0.0, y);
        let [log_pi, log_pi_low] = Tables::LOG_PI;
        let Complex { re, im } = FixedPower::exponential::<M>(
            &[((-x, 0.0), (y, 0.0), 0, &[(x, -y), (-0.5, 0.0)])],
            &[
                (-x, y, 0),
                (-constant, 0.0, 0),
                (-constant_low, 0.0, 0),
                (-mu, -nu, 0),
                (-mu_low, -nu_low, 0),
                (log_pi, 0.0, 0),
                (log_pi_low, 0.0, 0),
                (-sine, angle, 0),
                (-sine_low, angle_low, 0),
            ],
        );
        Complex {
            re: f64::from_bits(re.to_bits() ^ parity),
            im: f64::from_bits((-im).to_bits() ^ parity),
        }
    }
}

/// The fast path for $y \ge +0$; `None` outside it, where a component of the
/// product of the recurrence leaves $[2^{-500}, 2^{500})$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn fast<M: Multiplier, const FUNCTION: u8>(x: f64, y: f64) -> Option<Complex<f64>> {
    let magnitude = x.abs();
    let (lower, upper) = if FUNCTION == GAMMA {
        (-LIMIT, LIMIT)
    } else {
        (-HALVES, LARGE)
    };
    if !(y.to_bits().wrapping_sub(MINIMUM) < WINDOW
        && y < upper
        && x > lower
        && x < upper
        && (x == 0.0 || magnitude >= TINY))
    {
        return None;
    }
    let ([real, imaginary], parity) =
        ComplexGamma::exponent::<M, FUNCTION, false, false>((x, 0.0), (y, 0.0))?;
    if FUNCTION == LOGARITHM {
        return Some(Complex {
            re: real.0 + real.1,
            im: imaginary.0 + imaginary.1,
        });
    }
    let (a, a_low) = real.0.two_sum(real.1);
    let (b, b_low) = imaginary.0.two_sum(imaginary.1);
    // |a| < 567 < 700 and |b| < 2^11 for magnitudes below 64 (`complex_gamma.md`).
    let pairs = Angle::radians_sum::<M>(b, b_low).sine_cosine::<M>();
    let Complex { re, im } = Power::reduce_sum::<M>(a, a_low).rotate::<M>(pairs);
    Some(Complex {
        re: f64::from_bits(re.to_bits() ^ parity),
        im: f64::from_bits(im.to_bits() ^ parity),
    })
}

impl ComplexGamma {
    /// $\ln\Gamma(x + x_{l} + i(y + y_{l}))$ for $y \ge 2^{-400}$ in the domain
    /// of the fast path, as double words and a sign: for $\Gamma$ the
    /// imaginary part is reduced modulo $2\pi$ and $(-1)^{r}$ comes as the
    /// sign bit. With `SEPARATE` the recurrence sums factor logarithms; with
    /// `LOW` low words enter both components.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn exponent<M: Multiplier, const FUNCTION: u8, const SEPARATE: bool, const LOW: bool>(
        (x, x_low): (f64, f64),
        (y, y_low): (f64, f64),
    ) -> Option<([(f64, f64); 2], u64)> {
        let [pi, pi_low] = Tables::PI;
        let reflect = x < 0.5;
        let (along, along_low) = if reflect {
            let (u, u_error) = 1.0_f64.two_sum(-x);
            (u, if LOW { u_error - x_low } else { u_error })
        } else {
            (x, x_low)
        };
        let ([real, imaginary], turns) = if SEPARATE {
            Self::separate::<M, LOW>((along, along_low), (y, y_low))
        } else {
            Self::right::<M, LOW>((along, along_low), (y, y_low))?
        };
        if !reflect {
            if FUNCTION == GAMMA {
                return Some(([real, imaginary], 0));
            }
            let count = -2.0 * turns;
            let (prod, prod_err) = M::two_product(pi, count);
            let (sum, err) = imaginary.0.two_sum(prod);
            let im_low = err + (imaginary.1 + M::mul_add(pi_low, count, prod_err));
            return Some(([real, (sum, im_low)], 0));
        }
        let shifted = x + SHIFT;
        let nearest = shifted - SHIFT;
        let fraction = if LOW {
            (x - nearest).two_sum(x_low)
        } else {
            (x - nearest, 0.0)
        };
        let ([sine_real, sine_imaginary], sine_parity) = Self::sine::<M, LOW>(fraction, (y, y_low));
        let [log_pi, log_pi_low] = Tables::LOG_PI;
        let (first, first_error) = log_pi.two_sum(-real.0);
        let (re, re_error) = first.two_sum(-sine_real.0);
        let re_low = re_error + (first_error + ((log_pi_low - real.1) - sine_real.1));
        let (im, im_error) = imaginary.0.two_sum(-sine_imaginary.0);
        let im_low = im_error + (imaginary.1 - sine_imaginary.1);
        if FUNCTION == GAMMA {
            let parity = ((shifted.to_bits() & 1) << 63) ^ sine_parity;
            return Some(([(re, re_low), (im, im_low)], parity));
        }
        let whole = if sine_parity != 0 {
            nearest - 1.0
        } else {
            nearest
        };
        let count = M::mul_add(-2.0, turns, whole);
        let (prod, prod_err) = M::two_product(pi, count);
        let (sum, err) = im.two_sum(prod);
        let out_im_low = err + (im_low + M::mul_add(pi_low, count, prod_err));
        Some(([(re, re_low), (sum, out_im_low)], 0))
    }

    /// $2^s((w + h)\ln w - w + \ln\sqrt{2\pi})$ for $w = a + iy$,
    /// $y \ge 2^{-400}$, and $h = \pm 1/2$, as double words and $s$:
    /// $s = -64$ from $\max(|a|, y) \ge 2^{960}$ on and $0$ below.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn asymptotic<M: Multiplier>(a: f64, y: f64, h: f64) -> ([(f64, f64); 2], i64) {
        let [(radius, radius_low), (angle, angle_low)] =
            Self::asymptotic_logarithm::<M, false>((a, 0.0), (y, 0.0));
        let shrink = if a.abs().max(y) >= f64::from_bits(0x7bf0_0000_0000_0000) {
            -64
        } else {
            0
        };
        let (along, across) = (a.scale(shrink), y.scale(shrink));
        let (half, half_error) = along.two_sum(h.scale(shrink));
        let (first, first_error) = M::two_product(half, radius);
        let (second, second_error) = M::two_product(across, angle);
        let (re, re_error) = first.two_sum(-second);
        let (third, third_error) = M::two_product(half, angle);
        let (fourth, fourth_error) = M::two_product(across, radius);
        let (im, im_error) = third.two_sum(fourth);
        let [constant, constant_low] = Tables::LOG_ROOT_TWO_PI;
        let (shift, shift_error) = constant.scale(shrink).two_sum(-along);
        let (real, real_error) = re.two_sum(shift);
        let (imaginary, imaginary_error) = im.two_sum(-across);
        let re_tail = M::mul_add(
            half,
            radius_low,
            M::mul_add(half_error, radius, -across * angle_low),
        ) + (shift_error + constant_low.scale(shrink));
        let im_tail = M::mul_add(
            half,
            angle_low,
            M::mul_add(half_error, angle, across * radius_low),
        );
        (
            [
                (
                    real,
                    real_error + (re_error + ((first_error - second_error) + re_tail)),
                ),
                (
                    imaginary,
                    imaginary_error + (im_error + ((third_error + fourth_error) + im_tail)),
                ),
            ],
            shrink,
        )
    }
}

/// The real axis, $y = +0$: the real kernels, with $\pi\lfloor x\rfloor$ as
/// the imaginary part of $\ln\Gamma$ for $x < 0$ ($-\infty$ at $x = -\infty$)
/// and NaN for $\Gamma$ at the poles.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn axis<M: Multiplier, const FUNCTION: u8>(x: f64) -> Complex<f64> {
    if FUNCTION == GAMMA {
        let re = GammaFunction::gamma(x);
        return Complex {
            re,
            im: if re.is_nan() { re } else { 0.0 },
        };
    }
    let im = if x == f64::NEG_INFINITY {
        x
    } else if x < 0.0 {
        let whole = Rounding::floor(x).scale(-64);
        let (product, low) = M::scale_double(whole, Tables::PI.into());
        (product + low).scale(64)
    } else {
        0.0
    };
    Complex {
        re: GammaFunction::lgamma(x),
        im,
    }
}

/// Infinite components off the real axis, $y > 0$.
#[cold]
const fn infinite<const FUNCTION: u8>(x: f64, y: f64) -> Complex<f64> {
    if FUNCTION == GAMMA {
        let val = if x == f64::INFINITY { f64::NAN } else { 0.0 };
        return Complex { re: val, im: val };
    }
    let re = if x == f64::INFINITY {
        x
    } else {
        f64::NEG_INFINITY
    };
    let im = if x == f64::NEG_INFINITY && y.is_finite() {
        x
    } else {
        f64::INFINITY
    };
    Complex { re, im }
}

/// $0 < y < 2^{-400}$ and $|x| \ge 2^{-300}$: $\ln\Gamma(x + iy) = \ln\Gamma(x) + iy\psi(x) + O(y^2\psi'(x))$
/// off the poles, and Laurent expansions at the poles $-n$.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn slight<M: Multiplier, const FUNCTION: u8>(x: f64, y: f64) -> Complex<f64> {
    let [pi, pi_low] = Tables::PI;
    if x < 0.0 && Rounding::fract(x) == 0.0 {
        let (next, next_low) = 1.0_f64.two_sum(-x);
        let (factorial, factorial_low) = if next < f64::from_bits(0x7830_0000_0000_0000) {
            Gamma::lgamma::<M, true>(next, next_low)
        } else {
            (GammaFunction::lgamma(next), 0.0)
        };
        let (logarithm, logarithm_low) =
            Reduction::new::<M, NATURAL_LOGARITHM>(Reduction::word(y)).extended::<M>(-0.0);
        let (sum, error) = factorial.two_sum(logarithm);
        let (total, total_low) = if sum.is_finite() {
            (-sum, -(error + (factorial_low + logarithm_low)))
        } else {
            (-sum, 0.0)
        };
        let flip = Beta::parity(x);
        if FUNCTION == GAMMA {
            let (exp_high, exp_low) = total.two_sum(total_low);
            let magnitude = Power::exponential_wide::<M>(exp_high, exp_low);
            let real = PolygammaFunction::digamma(next) / GammaFunction::gamma(next);
            return Complex {
                re: f64::from_bits(real.to_bits() ^ flip),
                im: f64::from_bits((-magnitude).to_bits() ^ flip),
            };
        }
        let half = (-x).scale(-64).two_sum(0.5_f64.scale(-64));
        let (product, low) = M::double_product((pi, pi_low), half);
        return Complex {
            re: total + total_low,
            im: -(product + low).scale(64),
        };
    }
    if FUNCTION == GAMMA {
        let value = GammaFunction::gamma(x);
        let im = if value.is_finite() {
            let slope = y.scale(128) * PolygammaFunction::digamma(x);
            Scaled::product(slope, value).scale(-128).round()
        } else {
            slight_overflow::<M>(x, y)
        };
        return Complex { re: value, im };
    }
    let whole = if x < 0.0 { Rounding::floor(x) } else { 0.0 };
    let (product, error) = M::two_product(pi, whole);
    Complex {
        re: GammaFunction::lgamma(x),
        im: product
            + M::mul_add(
                pi_low,
                whole,
                M::mul_add(y, PolygammaFunction::digamma(x), error),
            ),
    }
}

/// $y\Gamma(x)\psi(x)$ when the real part overflows. Fold the binade of $y$
/// into the exponent and multiply by the double-word slope before rounding.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn slight_overflow<M: Multiplier>(x: f64, y: f64) -> f64 {
    if x >= SLIGHT_LIMIT {
        return f64::INFINITY;
    }
    let binade = y.exponent();
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "The binade of a positive finite binary64 is in [-1074, 1023]"
    )]
    let count = binade as f64;
    let shift = M::scale_double(count, Tables::LN_2.into());
    let logarithm = Gamma::lgamma::<M, false>(x, 0.0);
    let (sum, sum_low) = f64::double_sum(logarithm, shift);
    let (high, low) = sum.two_sum(sum_low);
    if high >= 710.0 {
        return f64::INFINITY;
    }
    let (psi, psi_low) = Polygamma::asymptotic::<M, DIGAMMA, false>(x, 0.0);
    let slope = M::scale_double(y.scale(-binade), psi.two_sum(psi_low));
    let power = Power::reduce_sum::<M>(high, low);
    let [mantissa] = power.product::<M, 1>([slope]);
    mantissa.scale(power.exponent)
}

/// $\ln\Gamma$ for $y \ge 2^{-400}$ with $x \ge 2^{400}$, $y \ge 2^{400}$, or
/// $x \le -2^{51}$.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn huge<M: Multiplier>(x: f64, y: f64) -> Complex<f64> {
    if x >= -y || y >= 2.0 {
        let ([real, imaginary], shrink) = ComplexGamma::asymptotic::<M>(x, y, -0.5);
        return Complex {
            re: (real.0 + real.1).scale(-shrink),
            im: (imaginary.0 + imaginary.1).scale(-shrink),
        };
    }
    let nearest = Rounding::round(x);
    let ([real, imaginary], shrink) = ComplexGamma::asymptotic::<M>(-x, y, 0.5);
    let unit = 1.0_f64.scale(shrink);
    let ([sine_real, sine_imaginary], sine_parity) =
        ComplexGamma::sine::<M, false>((x - nearest, 0.0), (y, 0.0));
    let [log_pi, log_pi_low] = Tables::LOG_PI;
    let count = M::mul_add(nearest, unit, if sine_parity != 0 { -unit } else { 0.0 });
    let (first, first_error) = (log_pi * unit).two_sum(-real.0);
    let (re, re_error) = first.two_sum(-sine_real.0 * unit);
    let (im, im_error) = imaginary.0.two_sum(-sine_imaginary.0 * unit);
    let (product, product_low) = M::scale_double(count, Tables::PI.into());
    let (sum, sum_error) = im.two_sum(product);
    let re_tail = M::mul_add(-sine_real.1, unit, M::mul_add(log_pi_low, unit, -real.1));
    let im_tail = (im_error + M::mul_add(-sine_imaginary.1, unit, imaginary.1)) + product_low;
    Complex {
        re: (re + (re_error + (first_error + re_tail))).scale(-shrink),
        im: (sum + (sum_error + im_tail)).scale(-shrink),
    }
}
