//! The complex beta function $B(a, b) = \Gamma(a)\Gamma(b)/\Gamma(a + b)$.
//!
//! $B = \pm e^{E}$ for $E = \ln\Gamma(a) + \ln\Gamma(b) - \ln\Gamma(s)$, each
//! logarithm modulo $2\pi i$ with its sign $(-1)^{r}$ from the reflection of
//! `complex_gamma.rs`, and $s = a + b$ formed by `TwoSum` per component. On the
//! fast path every component lies in $(-64, 64)$ away from the axes and $E$ is
//! a sum of double words from `ComplexGamma::exponent`. Outside the fast path,
//! `complete` handles NaNs, the real axis, infinities, real poles, unit
//! operands, and exact nonpositive-integer sums, canonicalizes $(a, b)$ under
//! symmetry and conjugation, and delegates to `ComplexGamma::cold_beta`
//! (`complex_beta_series.rs`). Binary32 evaluates a single-word binary64 fast
//! path (`complex_narrow.rs`) in the moderate domain and narrows the binary64
//! value elsewhere. The proofs are in `complex_beta.md`.

use crate::types::Complex;

use super::{
    Angle, BetaFunction, Binary, ComplexGamma, ComplexQuotient, GAMMA, Kernel, Multiplier, Power,
    Rounding,
};

/// The sign bit, $2^{-400}$, $64$, and the real-part bound of $E$ on the fast exponential.
const SIGN: u64 = 0x8000_0000_0000_0000;
const TINY: f64 = f64::from_bits(0x26f0_0000_0000_0000);
const LIMIT: f64 = 64.0;
const EXPONENT: f64 = 700.0;

/// The complex beta function of one native format.
pub trait ComplexBetaFunction: Sized {
    /// $B(a, b) = \Gamma(a)\Gamma(b)/\Gamma(a + b)$, symmetric, with
    /// $B(\bar a, \bar b) = \overline{B(a, b)}$: the real `beta` on the real
    /// axes, with an imaginary zero of the sign of the sum of the imaginary
    /// zeros; NaN at the poles off the real axes and for infinite or NaN
    /// components.
    fn beta(self, other: Self) -> Self;
}

impl ComplexBetaFunction for Complex<f32> {
    #[inline]
    fn beta(self, other: Self) -> Self {
        Binary32ComplexBeta::evaluate(self, other, ())
    }
}

impl ComplexBetaFunction for Complex<f64> {
    #[inline]
    fn beta(self, other: Self) -> Self {
        Binary64ComplexBeta::evaluate(self, other, ())
    }
}

/// Binary32 $B(a, b)$: single-word binary64 fast path where applicable,
/// narrowed binary64 elsewhere.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexBeta;

impl Kernel for Binary32ComplexBeta {
    type First = Complex<f32>;
    type Second = Complex<f32>;
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(a: Complex<f32>, b: Complex<f32>, (): ()) -> Complex<f32> {
        if let Some(value) = ComplexGamma::fast_beta32::<M>(a, b) {
            return value;
        }
        let wide = Binary64ComplexBeta::evaluate(
            Complex {
                re: f64::from(a.re),
                im: f64::from(a.im),
            },
            Complex {
                re: f64::from(b.re),
                im: f64::from(b.im),
            },
            (),
        );
        Complex {
            re: wide.re as f32,
            im: wide.im as f32,
        }
    }
}

/// Binary64 $B(a, b)$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexBeta;

impl Kernel for Binary64ComplexBeta {
    type First = Complex<f64>;
    type Second = Complex<f64>;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(a: Complex<f64>, b: Complex<f64>, (): ()) -> Complex<f64> {
        let in_re = |val: f64| val == 0.0 || (TINY..LIMIT).contains(&val.abs());
        if in_re(a.re)
            && in_re(b.re)
            && (TINY..LIMIT).contains(&a.im.abs())
            && (TINY..LIMIT).contains(&b.im.abs())
        {
            let sum_re = a.re.two_sum(b.re);
            let sum_im = a.im.two_sum(b.im);
            if (sum_re.0 == 0.0 || sum_re.0.abs() >= TINY) && sum_im.0.abs() >= TINY {
                let mut vals = [[(0.0, 0.0); 2]; 3];
                let mut parity = 0_u64;
                let mut ok = true;
                for (slot, ((x, x_low), (y, y_low))) in vals.iter_mut().zip([
                    ((a.re, 0.0), (a.im, 0.0)),
                    ((b.re, 0.0), (b.im, 0.0)),
                    (sum_re, sum_im),
                ]) {
                    let sign = if y < 0.0 { -1.0 } else { 1.0 };
                    let Some(([real, (im, im_low)], p)) =
                        ComplexGamma::exponent::<M, GAMMA, false, true>(
                            (x, x_low),
                            (y.abs(), sign * y_low),
                        )
                    else {
                        ok = false;
                        break;
                    };
                    *slot = [real, (sign * im, sign * im_low)];
                    parity ^= p;
                }
                if ok {
                    let [[r1, i1], [r2, i2], [r3, i3]] = vals;
                    let (ab_re, err_ab_re) = r1.0.two_sum(r2.0);
                    let (ab_im, err_ab_im) = i1.0.two_sum(i2.0);
                    let (re, err_re) = ab_re.two_sum(-r3.0);
                    let (im, err_im) = ab_im.two_sum(-i3.0);
                    let (high, low) = re.two_sum(err_re + ((err_ab_re + (r1.1 + r2.1)) - r3.1));
                    if high.abs() < EXPONENT {
                        let (angle, angle_low) =
                            im.two_sum(err_im + ((err_ab_im + (i1.1 + i2.1)) - i3.1));
                        let pairs = Angle::radians_sum::<M>(angle, angle_low).sine_cosine::<M>();
                        let Complex { re: rx, im: ry } =
                            Power::reduce_sum::<M>(high, low).rotate::<M>(pairs);
                        return Complex {
                            re: f64::from_bits(rx.to_bits() ^ parity),
                            im: f64::from_bits(ry.to_bits() ^ parity),
                        };
                    }
                }
            }
        }
        CompleteComplexBeta::evaluate_cold(a, b, ())
    }
}

/// Cold binary64 complex $B(a, b)$, dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
struct CompleteComplexBeta;

impl Kernel for CompleteComplexBeta {
    type First = Complex<f64>;
    type Second = Complex<f64>;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(a: Complex<f64>, b: Complex<f64>, (): ()) -> Complex<f64> {
        let nan = Complex {
            re: f64::NAN,
            im: f64::NAN,
        };
        if [a.re, a.im, b.re, b.im].iter().any(|value| value.is_nan()) {
            return nan;
        }
        if a.im == 0.0 && b.im == 0.0 {
            return Complex {
                re: BetaFunction::beta(a.re, b.re),
                im: a.im + b.im,
            };
        }
        if [a.re, a.im, b.re, b.im]
            .iter()
            .any(|value| value.is_infinite())
        {
            return nan;
        }
        let real_pole =
            |z: Complex<f64>| z.im == 0.0 && z.re <= 0.0 && Rounding::fract(z.re) == 0.0;
        if real_pole(a) || real_pole(b) {
            return nan;
        }
        if b.im == 0.0 && b.re.to_bits() == 1.0_f64.to_bits() {
            return ComplexQuotient::reciprocal(a);
        }
        if a.im == 0.0 && a.re.to_bits() == 1.0_f64.to_bits() {
            return ComplexQuotient::reciprocal(b);
        }
        let norm = |z: Complex<f64>| Complex {
            re: z.re,
            im: if z.im == 0.0 { 0.0 } else { z.im },
        };
        let (na, nb) = (norm(a), norm(b));
        if (na.im == 0.0 && nb.im == 0.0) || (na.im.to_bits() ^ nb.im.to_bits()) == SIGN {
            let sum_re = na.re.two_sum(nb.re);
            if sum_re.0.is_finite() && sum_re.1.is_finite() {
                if (sum_re.0 < 0.0 || (sum_re.0 == 0.0 && sum_re.1 <= 0.0))
                    && Rounding::fract(sum_re.0) == 0.0
                    && Rounding::fract(sum_re.1) == 0.0
                {
                    return Complex { re: 0.0, im: 0.0 };
                }
            } else if M::mul_add(0.5, na.re, 0.5 * nb.re) < 0.0 {
                return Complex { re: 0.0, im: 0.0 };
            }
        }
        let key = |z: Complex<f64>| (z.re.abs().max(z.im.abs()), z.re.abs(), z.im.abs(), z.re);
        let (mut p, mut q) = if key(na) > key(nb) || (key(na) == key(nb) && na.im >= nb.im) {
            (na, nb)
        } else {
            (nb, na)
        };
        let conjugate_pair = (p.re + 0.0).to_bits() == (q.re + 0.0).to_bits()
            && (p.im.to_bits() ^ q.im.to_bits()) == SIGN;
        let flip = !conjugate_pair && (p.im < 0.0 || (p.im == 0.0 && q.im < 0.0));
        if flip {
            if p.im != 0.0 {
                p.im = -p.im;
            }
            if q.im != 0.0 {
                q.im = -q.im;
            }
        }
        let out = ComplexGamma::cold_beta(p, q).unwrap_or(nan);
        if out.re.is_nan() {
            nan
        } else if conjugate_pair {
            Complex {
                re: out.re,
                im: 0.0,
            }
        } else if flip {
            Complex {
                re: out.re,
                im: -out.im,
            }
        } else {
            out
        }
    }
}
