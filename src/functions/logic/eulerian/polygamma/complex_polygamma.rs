//! The complex polygamma functions $\psi^{(m)}(z)$ for $m = 0, 1, 2$:
//! digamma, trigamma, and tetragamma.
//!
//! The kernels evaluate in the upper half plane and conjugate,
//! $\psi^{(m)}(\bar z) = \overline{\psi^{(m)}(z)}$. For $x \ge 1/2$ the
//! recurrence and the asymptotic series of `complex_polygamma_series.rs`;
//! for $x < 1/2$ the reflection (DLMF 5.15.6)
//! $\psi^{(m)}(z) = (-1)^{m}\overline{\psi^{(m)}(1 - x + iy)} + T_{m}(g + iy)$,
//! $g = x - r$ for the integer $r$ nearest $x$, with
//! $T_{0} = -\pi\cot$, $T_{1} = \pi^2/\sin^2$, $T_{2} = -2\pi^3\cot/\sin^2$ at
//! $\pi(g + iy)$. Near a pole $r \le 0$ ($|g|, y < 2^{-60}$) the Laurent
//! expansion evaluates at the unit-scaled offset $2^{-e}\zeta$ and rounds
//! once via `Wide`. Binary32 evaluates single-word binary64 paths
//! (`complex_narrow.rs`) in the moderate domain and narrows the binary64
//! value elsewhere. The proofs are in `complex_polygamma.md`.

use crate::types::Complex;

use super::{
    Binary, Binary32ComplexHigherPolygamma, Binary64ComplexHigherPolygamma, ComplexGamma,
    ComplexHigherPolygamma, ComplexLogarithm, DIGAMMA, Dekker, Kernel, Multiplier,
    PolygammaFunction, Rounding, SHIFT, TETRAGAMMA, TRIGAMMA, Tables, Wide,
};

/// The sign bit.
const SIGN: u64 = 0x8000_0000_0000_0000;

/// The word of $2^{-400}$ and the span of words from it to $2^{400}$.
const MINIMUM: u64 = 0x26f0_0000_0000_0000;
const WINDOW: u64 = 0x3200_0000_0000_0000;

/// $2^{-400}$, $2^{-60}$, $2^{400}$, and $2^{-399}$.
const TINY: f64 = f64::from_bits(0x26f0_0000_0000_0000);
const POLE: f64 = f64::from_bits(0x3c30_0000_0000_0000);
const LARGE: f64 = f64::from_bits(0x58f0_0000_0000_0000);
const PROBE: f64 = f64::from_bits(0x2700_0000_0000_0000);

/// $2^{51}$: below it in magnitude `SHIFT` rounds to an integer.
const HALVES: f64 = f64::from_bits(0x4320_0000_0000_0000);

/// The complex polygamma functions of one native format.
pub trait ComplexPolygammaFunction: Sized {
    /// $\psi(z)$, with $\psi(\bar z) = \overline{\psi(z)}$: the real `digamma`
    /// with an imaginary zero of the sign of $y$ on the real axis.
    fn digamma(self) -> Self;

    /// $\psi'(z)$, conjugate-symmetric, the real `trigamma` on the axis.
    fn trigamma(self) -> Self;

    /// $\psi''(z)$, conjugate-symmetric, the real `tetragamma` on the axis.
    fn tetragamma(self) -> Self;

    /// $\psi^{(n)}(z)$ for the integer $n$ nearest the real part of `order`,
    /// halfway cases away from zero: NaN for a negative, NaN, or out-of-`i64` order.
    fn polygamma(self, order: Self) -> Self;

    /// $\psi^{(n)}(z)$ for an exact signed integer `order` ($n < 0$ returns NaN).
    fn polygamma_order(self, order: i64) -> Self;
}

macro_rules! impl_complex_polygamma {
    ($float:ty, $kernel:ident, $higher:ident, $limit:expr) => {
        impl ComplexPolygammaFunction for Complex<$float> {
            #[inline]
            fn digamma(self) -> Self {
                $kernel::<DIGAMMA>::evaluate(self, (), ())
            }

            #[inline]
            fn trigamma(self) -> Self {
                $kernel::<TRIGAMMA>::evaluate(self, (), ())
            }

            #[inline]
            fn tetragamma(self) -> Self {
                $kernel::<TETRAGAMMA>::evaluate(self, (), ())
            }

            fn polygamma(self, order: Self) -> Self {
                let rounded = Rounding::round(order.re);
                if !(0.0..$limit).contains(&rounded) {
                    return Self {
                        re: <$float>::NAN,
                        im: <$float>::NAN,
                    };
                }
                #[expect(
                    clippy::as_conversions,
                    clippy::cast_possible_truncation,
                    reason = "Rounded order is an integer verified in [0, 2^63)"
                )]
                self.polygamma_order(rounded as i64)
            }

            fn polygamma_order(self, order: i64) -> Self {
                match order {
                    0 => self.digamma(),
                    1 => self.trigamma(),
                    2 => self.tetragamma(),
                    3.. => $higher::evaluate(self, order.cast_unsigned(), ()),
                    _ => Self {
                        re: <$float>::NAN,
                        im: <$float>::NAN,
                    },
                }
            }
        }
    };
}

impl_complex_polygamma!(
    f32,
    Binary32ComplexPolygamma,
    Binary32ComplexHigherPolygamma,
    f32::from_bits(0x5f00_0000)
);
impl_complex_polygamma!(
    f64,
    Binary64ComplexPolygamma,
    Binary64ComplexHigherPolygamma,
    f64::from_bits(0x43e0_0000_0000_0000)
);

/// Binary32 $\psi^{(m)}$: single-word binary64 fast path where applicable,
/// narrowed binary64 elsewhere.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexPolygamma<const ORDER: u8>;

impl<const ORDER: u8> Kernel for Binary32ComplexPolygamma<ORDER> {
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
        if (ORDER == DIGAMMA || z.re.to_bits() != 0.5_f32.to_bits())
            && let Some(result) = ComplexGamma::fast_polygamma32::<M, ORDER>(z)
        {
            return result;
        }
        let wide = Binary64ComplexPolygamma::<ORDER>::run::<M>(
            Complex {
                re: f64::from(z.re),
                im: f64::from(z.im),
            },
            (),
            (),
        );
        Complex {
            re: wide.re as f32,
            im: wide.im as f32,
        }
    }
}

/// Binary64 $\psi^{(m)}$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexPolygamma<const ORDER: u8>;

impl<const ORDER: u8> Kernel for Binary64ComplexPolygamma<ORDER> {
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
        let fraction = x - ((x + SHIFT) - SHIFT);
        let Complex { mut re, mut im } = if y.to_bits().wrapping_sub(MINIMUM) < WINDOW
            && x > -HALVES
            && x < LARGE
            && (x == 0.0 || x.abs() >= TINY)
            && (x >= 0.5 || y >= POLE || fraction.abs() >= POLE)
        {
            value::<M, ORDER>(x, y)
        } else {
            complete::<ORDER>(x, y)
        };
        if ORDER != DIGAMMA && x.to_bits() == 0.5_f64.to_bits() && y > 0.0 && y.is_finite() {
            let component = half_line_component::<ORDER>(y);
            if ORDER == TRIGAMMA {
                re = component;
            } else {
                im = component;
            }
        }
        Complex {
            re,
            im: f64::from_bits(im.to_bits() ^ sign),
        }
    }
}

/// $\psi^{(m)}(x + iy)$ in the domain of the fast path: the series for
/// $x \ge 1/2$, the reflection below.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn value<M: Multiplier, const ORDER: u8>(x: f64, y: f64) -> Complex<f64> {
    let [(re, re_low), (im, im_low)] = if x >= 0.5 {
        ComplexGamma::polygamma::<M, ORDER>(x, 0.0, y)
    } else {
        let nearest = (x + SHIFT) - SHIFT;
        let (u, u_low) = 1.0_f64.two_sum(-x);
        let [(r_re, r_re_low), (r_im, r_im_low)] = ComplexGamma::polygamma::<M, ORDER>(u, u_low, y);
        let [(t_re, t_re_low), (t_im, t_im_low)] =
            ComplexGamma::reflection_term::<M, ORDER>(x - nearest, y);
        let (ref_re, ref_re_low, ref_im, ref_im_low) = if ORDER == TRIGAMMA {
            (-r_re, -r_re_low, r_im, r_im_low)
        } else {
            (r_re, r_re_low, -r_im, -r_im_low)
        };
        let (s_re, e_re) = ref_re.two_sum(t_re);
        let (s_im, e_im) = ref_im.two_sum(t_im);
        [
            (s_re, e_re + (ref_re_low + t_re_low)),
            (s_im, e_im + (ref_im_low + t_im_low)),
        ]
    };
    Complex {
        re: re + re_low,
        im: im + im_low,
    }
}

/// Every operand the fast path leaves, for $y \ge +0$, with `Dekker`.
#[cold]
#[inline(never)]
fn complete<const ORDER: u8>(x: f64, y: f64) -> Complex<f64> {
    if x.is_nan() || y.is_nan() {
        return Complex {
            re: f64::NAN,
            im: f64::NAN,
        };
    }
    if y == 0.0 {
        let re = match ORDER {
            DIGAMMA => PolygammaFunction::digamma(x),
            TRIGAMMA => PolygammaFunction::trigamma(x),
            _ => PolygammaFunction::tetragamma(x),
        };
        return Complex {
            re,
            im: if re.is_nan() { re } else { 0.0 },
        };
    }
    if x == f64::NEG_INFINITY {
        return Complex {
            re: f64::NAN,
            im: f64::NAN,
        };
    }
    let z = Complex { re: x, im: y };
    if x.is_infinite() || y.is_infinite() {
        return match ORDER {
            DIGAMMA => ComplexLogarithm::ln(z),
            TRIGAMMA => Complex {
                re: 0.0_f64.copysign(x),
                im: -0.0,
            },
            _ => Complex {
                re: if x.is_infinite() { -0.0 } else { 0.0 },
                im: 0.0_f64.copysign(x),
            },
        };
    }
    let nearest = Rounding::round(x);
    let fraction = x - nearest;
    if x < 0.5 && fraction.abs() < POLE && y < POLE {
        return pole::<ORDER>(nearest, fraction, y);
    }
    let magnitude = x.abs();
    if y < TINY {
        return slight::<ORDER>(x, y);
    }
    let along = if magnitude < TINY { 0.0 } else { x };
    if along > -HALVES && along < LARGE && y < LARGE {
        value::<Dekker, ORDER>(along, y)
    } else {
        huge::<ORDER>(along, y)
    }
}

/// $\zeta = g + iy$ beside the pole $r = -n$, $|g|$ and $y$ below $2^{-60}$,
/// $y > 0$: the Laurent terms at $2^{-e}\zeta$ with $e$ the binade of $\zeta$,
/// rounded once via `Wide`.
#[cold]
fn pole<const ORDER: u8>(nearest: f64, x: f64, y: f64) -> Complex<f64> {
    let binade = x.abs().max(y).exponent();
    let [(real, real_low), (imaginary, imaginary_low)] =
        ComplexGamma::power::<Dekker, ORDER>(x.scale(-binade), 0.0, y.scale(-binade));
    let factor = match ORDER {
        DIGAMMA => -1.0,
        TRIGAMMA => 1.0,
        _ => -2.0,
    };
    let shift = -(i64::from(ORDER) + 1) * binade;
    let next = 1.0 - nearest;
    let (constant, slope) = match ORDER {
        DIGAMMA => (PolygammaFunction::digamma(next), 0.0),
        TRIGAMMA => {
            let d2 = PolygammaFunction::tetragamma(next);
            (
                Dekker::mul_add(
                    d2,
                    x,
                    Dekker::mul_add(
                        2.0,
                        PolygammaFunction::trigamma(1.0),
                        -PolygammaFunction::trigamma(next),
                    ),
                ),
                d2 * y,
            )
        }
        _ => (PolygammaFunction::tetragamma(next), 0.0),
    };
    let [re, im] = [
        (real, real_low, constant),
        (imaginary, imaginary_low, slope),
    ]
    .map(|(high, low, addend)| {
        Wide::new((factor * high, factor * low), shift)
            .plus(Wide::new((addend, 0.0), 0))
            .round()
    });
    Complex { re, im }
}

/// $0 < y < 2^{-400}$ at a distance of at least $2^{-60}$ from the poles: the
/// value at $y_{0} = 2^{-399}$ with the imaginary part times $y/y_{0}$.
#[cold]
fn slight<const ORDER: u8>(x: f64, y: f64) -> Complex<f64> {
    let probe = if x > -HALVES && x < LARGE {
        value::<Dekker, ORDER>(x, PROBE)
    } else {
        huge::<ORDER>(x, PROBE)
    };
    Complex {
        re: probe.re,
        im: if probe.im == 0.0 {
            probe.im
        } else {
            let binade = probe.im.exponent();
            (probe.im.scale(-binade) * y.scale(600)).scale(binade - 201)
        },
    }
}

/// $y \ge 2^{-400}$ with $x \ge 2^{400}$, $y \ge 2^{400}$, or $x \le -2^{51}$:
/// the leading terms evaluated at the unit-scaled reciprocal $2^{e}/w$ and
/// rounded once via `Wide` so subnormal outputs never double-round.
#[cold]
fn huge<const ORDER: u8>(x: f64, y: f64) -> Complex<f64> {
    let direct = x >= -y;
    let (along, sign) = if direct { (x, -1.0) } else { (-x, 1.0) };
    let binade = along.abs().max(y).exponent();
    let unit = ComplexGamma::power::<Dekker, DIGAMMA>(along.scale(-binade), 0.0, y.scale(-binade));
    let unit_sq = Dekker::double_complex_square(unit);
    let [u_re, u_im] = unit;
    let [sq_re, sq_im] = unit_sq;
    let [lead_re, lead_im] = match ORDER {
        DIGAMMA => {
            let [l_re, l_im] = ComplexGamma::asymptotic_logarithm::<false>((along, 0.0), (y, 0.0));
            [
                Wide::new(l_re, 0).plus(Wide::new(
                    (0.5 * sign * u_re.0, 0.5 * sign * u_re.1),
                    -binade,
                )),
                Wide::new(l_im, 0).plus(Wide::new(
                    (0.5 * sign * u_im.0, 0.5 * sign * u_im.1),
                    -binade,
                )),
            ]
        }
        TRIGAMMA => [
            Wide::new(u_re, -binade).plus(Wide::new(
                (-0.5 * sign * sq_re.0, -0.5 * sign * sq_re.1),
                -2 * binade,
            )),
            Wide::new(u_im, -binade).plus(Wide::new(
                (-0.5 * sign * sq_im.0, -0.5 * sign * sq_im.1),
                -2 * binade,
            )),
        ],
        _ => {
            let [cu_re, cu_im] = Dekker::double_complex_product(unit_sq, unit);
            [
                Wide::new((-sq_re.0, -sq_re.1), -2 * binade)
                    .plus(Wide::new((sign * cu_re.0, sign * cu_re.1), -3 * binade)),
                Wide::new((-sq_im.0, -sq_im.1), -2 * binade)
                    .plus(Wide::new((sign * cu_im.0, sign * cu_im.1), -3 * binade)),
            ]
        }
    };
    let [out_re, out_im] = if direct {
        [lead_re, lead_im]
    } else {
        let nearest = Rounding::round(x);
        let [t_re, t_im] = ComplexGamma::reflection_term::<Dekker, ORDER>(x - nearest, y);
        let (ref_re, ref_im) = if ORDER == TRIGAMMA {
            (lead_re.negated(), lead_im)
        } else {
            (lead_re, lead_im.negated())
        };
        [
            ref_re.plus(Wide::new(t_re, 0)),
            ref_im.plus(Wide::new(t_im, 0)),
        ]
    };
    Complex {
        re: out_re.round(),
        im: out_im.round(),
    }
}

/// The real trigamma or imaginary tetragamma coordinate on $1/2 + iy$,
/// from half the reflection term and its small-$y$ expansion.
#[cold]
fn half_line_component<const ORDER: u8>(y: f64) -> f64 {
    if y >= 9.0 {
        return ComplexHigherPolygamma::half_line_fourier(y, u64::from(ORDER));
    }
    if y >= TINY {
        let [re, im] = ComplexGamma::reflection_term::<Dekker, ORDER>(0.5, y);
        let (high, low) = if ORDER == TRIGAMMA { re } else { im };
        return f64::midpoint(high, low);
    }
    let pi = Wide::new(Tables::PI.into(), 0);
    let square = pi.times(pi);
    if ORDER == TRIGAMMA {
        square.scale(-1).round()
    } else {
        square.times(square).times(Wide::new((y, 0.0), 0)).round()
    }
}
