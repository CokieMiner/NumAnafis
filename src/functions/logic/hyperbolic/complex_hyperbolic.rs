//! Complex hyperbolic sine and cosine,
//! $\sinh(a + ib) = \sinh a\cos b + i\cosh a\sin b$ and
//! $\cosh(a + ib) = \cosh a\cos b + i\sinh a\sin b$, and their values at
//! $\pi z$.
//!
//! Binary64 multiplies the unevaluated sums of $\sinh|a|$ and $\cosh|a|$ from
//! `sinh.rs` by those of $\sin b$ and $\cos b$ from `sine.rs` with
//! `Multiplier::double_product`, rounds each product once, and scales it by
//! $2^m$; $|a| \ge 708$ takes `Power::cold_product`. Binary32 multiplies the
//! binary64 values from the binary32 kernels and rounds once to binary32. The
//! proofs are in `complex_hyperbolic.md`, and `complex_hyperbolic.py` certifies
//! the error sums.

use crate::types::Complex;

use super::{
    Angle, Binary, Circular, Hyperbolic, HyperbolicPair, Kernel, Multiplier, NATURAL_BASE, Power,
    Tables,
};

/// The complex hyperbolic sine and cosine of one native format.
pub trait ComplexHyperbolic: Sized {
    /// $\sinh(a + ib) = \sinh a\cos b + i\cosh a\sin b$, odd, with
    /// $\sinh\bar z = \overline{\sinh z}$ and the C11 Annex G (G.6.2.5) special
    /// values.
    fn sinh(self) -> Self;

    /// $\cosh(a + ib) = \cosh a\cos b + i\sinh a\sin b$, even, with
    /// $\cosh\bar z = \overline{\cosh z}$ and the C11 Annex G (G.6.2.4) special
    /// values.
    fn cosh(self) -> Self;

    /// $\sinh z$ and $\cosh z$ from one reduction.
    fn sinh_cosh(self) -> (Self, Self);

    /// $\sinh(\pi z)$, with $\pi b$ reduced exactly in half turns, so that
    /// $\sin(\pi b)$ vanishes at integers and $\cos(\pi b)$ at half-integers,
    /// and the special values of $\sinh$ at $\pi z$.
    fn sinh_pi(self) -> Self;

    /// $\cosh(\pi z)$, as `sinh_pi`.
    fn cosh_pi(self) -> Self;
}

/// The binary64 values of $\sinh a$, $\cosh a$, $\sin b$, and $\cos b$ (of
/// $\pi a$ and $\pi b$ for `sinh_pi` and `cosh_pi`) multiplied and rounded once
/// to binary32; other operands narrow the binary64 result.
impl ComplexHyperbolic for Complex<f32> {
    #[inline]
    fn sinh(self) -> Self {
        Binary32ComplexHyperbolic::<false, false>::evaluate(self, (), ())
    }

    #[inline]
    fn cosh(self) -> Self {
        Binary32ComplexHyperbolic::<true, false>::evaluate(self, (), ())
    }

    #[inline]
    fn sinh_cosh(self) -> (Self, Self) {
        Binary32ComplexHyperbolicPair::evaluate(self, (), ())
    }

    #[inline]
    fn sinh_pi(self) -> Self {
        Binary32ComplexHyperbolic::<false, true>::evaluate(self, (), ())
    }

    #[inline]
    fn cosh_pi(self) -> Self {
        Binary32ComplexHyperbolic::<true, true>::evaluate(self, (), ())
    }
}

impl ComplexHyperbolic for Complex<f64> {
    #[inline]
    fn sinh(self) -> Self {
        Binary64ComplexHyperbolic::<false, false>::evaluate(self, (), ())
    }

    #[inline]
    fn cosh(self) -> Self {
        Binary64ComplexHyperbolic::<true, false>::evaluate(self, (), ())
    }

    #[inline]
    fn sinh_cosh(self) -> (Self, Self) {
        Binary64ComplexHyperbolicPair::evaluate(self, (), ())
    }

    #[inline]
    fn sinh_pi(self) -> Self {
        Binary64ComplexHyperbolic::<false, true>::evaluate(self, (), ())
    }

    #[inline]
    fn cosh_pi(self) -> Self {
        Binary64ComplexHyperbolic::<true, true>::evaluate(self, (), ())
    }
}

/// Binary64 $\sinh z$ or $\cosh z$, or with `HALF` $\sinh(\pi z)$ or
/// $\cosh(\pi z)$ with the angle in half turns, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexHyperbolic<const COSINE: bool, const HALF: bool>;

impl<const COSINE: bool, const HALF: bool> Kernel for Binary64ComplexHyperbolic<COSINE, HALF> {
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
        let magnitude = z.re.to_bits() & 0x7fff_ffff_ffff_ffff;
        let angle = z.im.to_bits() & 0x7fff_ffff_ffff_ffff;
        let inside = if HALF {
            // 2^-500 <= |a| < 225, so pi|a| < 708, and b = 0 or 2^-500 <= |b| < 2^45.
            magnitude.wrapping_sub(0x20b0_0000_0000_0000)
                < 0x406c_2000_0000_0000 - 0x20b0_0000_0000_0000
                && (angle.wrapping_sub(0x20b0_0000_0000_0000)
                    < 0x42c0_0000_0000_0000 - 0x20b0_0000_0000_0000
                    || angle == 0)
        } else {
            // 2^-500 <= |a| < 708, so 2^m is normal, and finite |b| >= 2^-500.
            magnitude.wrapping_sub(0x20b0_0000_0000_0000)
                < 0x4086_2000_0000_0000 - 0x20b0_0000_0000_0000
                && angle.wrapping_sub(0x20b0_0000_0000_0000) < 0x5f40_0000_0000_0000
        };
        if inside {
            let reduced = if HALF {
                Angle::half_turns::<M>(f64::from_bits(angle))
            } else {
                Angle::reduce::<M, NATURAL_BASE>(f64::from_bits(angle))
            };
            let [sin_b, cos_b] = reduced.sine_cosine::<M>();
            let (exponent, [sinh_a, cosh_a]) = if HALF {
                // pi|a| as a double word.
                let (product, low) = M::scale_double(f64::from_bits(magnitude), Tables::PI.into());
                HyperbolicPair::binary64::<M, true>(product, low)
            } else {
                HyperbolicPair::binary64::<M, false>(f64::from_bits(magnitude), 0.0)
            };
            let scale = f64::from_bits(((exponent + 1023) << 52).cast_unsigned());
            let (first, second) = if COSINE {
                (cosh_a, sinh_a)
            } else {
                (sinh_a, cosh_a)
            };
            let (re_high, re_low) = M::double_product(first, cos_b);
            let (im_high, im_low) = M::double_product(second, sin_b);
            signed::<COSINE>(z, (re_high + re_low) * scale, (im_high + im_low) * scale)
        } else {
            ExtremeComplexHyperbolic::<COSINE, HALF>::evaluate_cold(z, (), ())
        }
    }
}

/// Binary64 $\sinh z$ and $\cosh z$ sharing one reduction.
#[derive(Clone, Copy, Debug)]
struct Binary64ComplexHyperbolicPair;

impl Kernel for Binary64ComplexHyperbolicPair {
    type First = Complex<f64>;
    type Second = ();
    type Third = ();
    type Output = (Complex<f64>, Complex<f64>);

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f64>, (): (), (): ()) -> (Complex<f64>, Complex<f64>) {
        let magnitude = z.re.to_bits() & 0x7fff_ffff_ffff_ffff;
        let angle = z.im.to_bits() & 0x7fff_ffff_ffff_ffff;
        if magnitude.wrapping_sub(0x20b0_0000_0000_0000)
            < 0x4086_2000_0000_0000 - 0x20b0_0000_0000_0000
            && angle.wrapping_sub(0x20b0_0000_0000_0000) < 0x5f40_0000_0000_0000
        {
            let [sin_b, cos_b] =
                Angle::reduce::<M, NATURAL_BASE>(f64::from_bits(angle)).sine_cosine::<M>();
            let (exponent, [sinh_a, cosh_a]) =
                HyperbolicPair::binary64::<M, false>(f64::from_bits(magnitude), 0.0);
            let scale = f64::from_bits(((exponent + 1023) << 52).cast_unsigned());
            let (sh_re_h, sh_re_l) = M::double_product(sinh_a, cos_b);
            let (sh_im_h, sh_im_l) = M::double_product(cosh_a, sin_b);
            let (ch_re_h, ch_re_l) = M::double_product(cosh_a, cos_b);
            let (ch_im_h, ch_im_l) = M::double_product(sinh_a, sin_b);
            (
                signed::<false>(z, (sh_re_h + sh_re_l) * scale, (sh_im_h + sh_im_l) * scale),
                signed::<true>(z, (ch_re_h + ch_re_l) * scale, (ch_im_h + ch_im_l) * scale),
            )
        } else {
            (
                ExtremeComplexHyperbolic::<false, false>::evaluate_cold(z, (), ()),
                ExtremeComplexHyperbolic::<true, false>::evaluate_cold(z, (), ()),
            )
        }
    }
}

/// Binary32 $\sinh z$ or $\cosh z$, or with `HALF` $\sinh(\pi z)$ or
/// $\cosh(\pi z)$, evaluated in binary64 and instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexHyperbolic<const COSINE: bool, const HALF: bool>;

impl<const COSINE: bool, const HALF: bool> Kernel for Binary32ComplexHyperbolic<COSINE, HALF> {
    type First = Complex<f32>;
    type Second = ();
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 product to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f32>, (): (), (): ()) -> Complex<f32> {
        let magnitude = z.re.to_bits() & 0x7fff_ffff;
        let angle = z.im.to_bits() & 0x7fff_ffff;
        let inside = if HALF {
            // 0 < |a| < 40, so pi|a| < 128, and |b| < 2^45.
            magnitude.wrapping_sub(1) < 0x4220_0000 - 1 && angle < 0x5600_0000
        } else {
            // 0 < |a| < 128 and finite nonzero b.
            magnitude.wrapping_sub(1) < 0x42ff_ffff && angle.wrapping_sub(1) < 0x7f7f_ffff
        };
        if inside {
            let wide = f64::from(f32::from_bits(angle));
            let reduced = if HALF {
                Angle::half_turns::<M>(wide)
            } else {
                Angle::reduce_binary32::<M, NATURAL_BASE>(wide)
            };
            let (sin_b, cos_b) = reduced.sine_cosine_binary32::<M>();
            let argument = f64::from(f32::from_bits(magnitude));
            let [pi, _] = Tables::PI;
            let [sinh_a, cosh_a] =
                HyperbolicPair::binary32::<M>(if HALF { argument * pi } else { argument });
            let (first, second) = if COSINE {
                (cosh_a, sinh_a)
            } else {
                (sinh_a, cosh_a)
            };
            let re = (first * cos_b) as f32;
            let im = (second * sin_b) as f32;
            // The factor sinh a takes the sign of a and sin b that of b.
            let sign = z.re.to_bits() & 0x8000_0000;
            let angle_sign = z.im.to_bits() & 0x8000_0000;
            if COSINE {
                Complex {
                    re,
                    im: f32::from_bits(im.to_bits() ^ sign ^ angle_sign),
                }
            } else {
                Complex {
                    re: f32::from_bits(re.to_bits() ^ sign),
                    im: f32::from_bits(im.to_bits() ^ angle_sign),
                }
            }
        } else {
            extreme_binary32::<COSINE, HALF>(z)
        }
    }
}

/// Binary32 $\sinh z$ and $\cosh z$ sharing one reduction.
#[derive(Clone, Copy, Debug)]
struct Binary32ComplexHyperbolicPair;

impl Kernel for Binary32ComplexHyperbolicPair {
    type First = Complex<f32>;
    type Second = ();
    type Third = ();
    type Output = (Complex<f32>, Complex<f32>);

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds each binary64 product to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f32>, (): (), (): ()) -> (Complex<f32>, Complex<f32>) {
        let magnitude = z.re.to_bits() & 0x7fff_ffff;
        let angle = z.im.to_bits() & 0x7fff_ffff;
        if magnitude.wrapping_sub(1) < 0x42ff_ffff && angle.wrapping_sub(1) < 0x7f7f_ffff {
            let (sin_b, cos_b) =
                Angle::reduce_binary32::<M, NATURAL_BASE>(f64::from(f32::from_bits(angle)))
                    .sine_cosine_binary32::<M>();
            let [sinh_a, cosh_a] =
                HyperbolicPair::binary32::<M>(f64::from(f32::from_bits(magnitude)));
            let sign = z.re.to_bits() & 0x8000_0000;
            let angle_sign = z.im.to_bits() & 0x8000_0000;
            (
                Complex {
                    re: f32::from_bits(((sinh_a * cos_b) as f32).to_bits() ^ sign),
                    im: f32::from_bits(((cosh_a * sin_b) as f32).to_bits() ^ angle_sign),
                },
                Complex {
                    re: (cosh_a * cos_b) as f32,
                    im: f32::from_bits(((sinh_a * sin_b) as f32).to_bits() ^ sign ^ angle_sign),
                },
            )
        } else {
            (
                extreme_binary32::<false, false>(z),
                extreme_binary32::<true, false>(z),
            )
        }
    }
}

/// Zero, infinite, and NaN components (C11 Annex G), $|a| < 2^{-500}$,
/// $|a| \ge 708$ (`HALF`: $225$), and the angles outside the fast path.
/// `HALF` evaluates at $\pi a$, a double word, and $\pi b$ in half turns.
#[derive(Clone, Copy, Debug)]
struct ExtremeComplexHyperbolic<const COSINE: bool, const HALF: bool>;

impl<const COSINE: bool, const HALF: bool> Kernel for ExtremeComplexHyperbolic<COSINE, HALF> {
    type First = Complex<f64>;
    type Second = ();
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f64>, (): (), (): ()) -> Complex<f64> {
        let Complex { re, im } = z;
        let sign = re.to_bits() & 0x8000_0000_0000_0000;
        if im == 0.0 && (!HALF || !re.is_finite()) {
            // The imaginary part is cosh a sin b or sinh a sin b, a signed zero.
            return if COSINE {
                Complex {
                    re: Hyperbolic::cosh(re),
                    im: f64::from_bits(im.to_bits() ^ sign),
                }
            } else {
                Complex {
                    re: Hyperbolic::sinh(re),
                    im,
                }
            };
        }
        if !im.is_finite() || re.is_nan() {
            return if re == 0.0 {
                // sinh: a zero real part; cosh: a zero imaginary part.
                if COSINE {
                    Complex {
                        re: f64::NAN,
                        im: f64::from_bits((im.to_bits() & 0x8000_0000_0000_0000) ^ sign),
                    }
                } else {
                    Complex { re, im: f64::NAN }
                }
            } else if re.is_infinite() && !im.is_finite() {
                Complex {
                    re: if COSINE { f64::INFINITY } else { re },
                    im: f64::NAN,
                }
            } else {
                Complex {
                    re: f64::NAN,
                    im: f64::NAN,
                }
            };
        }
        if re == 0.0 {
            let (sin_b, cos_b) = if HALF {
                (Circular::sin_pi(im), Circular::cos_pi(im))
            } else {
                Circular::sin_cos(im)
            };
            return if COSINE {
                Complex {
                    re: cos_b,
                    im: re * sin_b,
                }
            } else {
                Complex {
                    re: re * cos_b,
                    im: sin_b,
                }
            };
        }
        let magnitude = re.abs();
        let ([sin_b, cos_b], shift) = if HALF {
            Angle::cold_turns::<M>(im.abs())
        } else {
            Angle::cold::<M, NATURAL_BASE>(im.abs())
        };
        // The argument |a|, or pi|a| as a double word, times 2^500 below 2^-500.
        let tiny = magnitude < f64::from_bits(0x20b0_0000_0000_0000);
        let lifted = magnitude.scale(if tiny { 500 } else { 0 });
        let (argument, argument_low) = if HALF {
            M::scale_double(lifted, Tables::PI.into())
        } else {
            (lifted, 0.0)
        };
        let [imaginary, real] = if magnitude >= if HALF { 225.0 } else { 708.0 } {
            // sinh a and cosh a are e^a/2 within a relative 2^-2000.
            Power::cold_product::<M, NATURAL_BASE>(
                argument,
                argument_low,
                [sin_b, cos_b],
                [shift - 1, -1],
            )
        } else {
            // Below 2^-500, sinh a = a and cosh a = 1 within 2^-1000, and the
            // factor sinh a is the lifted argument with exponent -500.
            let (exponent, [sinh_a, cosh_a], lowered) = if tiny {
                (0, [(argument, argument_low), (1.0, 0.0)], -500)
            } else {
                let (exponent, factors) =
                    HyperbolicPair::binary64::<M, true>(argument, argument_low);
                (exponent, factors, 0)
            };
            let (first, second, im_shift, re_shift) = if COSINE {
                (sinh_a, cosh_a, exponent + lowered + shift, exponent)
            } else {
                (cosh_a, sinh_a, exponent + shift, exponent + lowered)
            };
            let (im_high, im_low) = M::double_product(first, sin_b);
            let (re_high, re_low) = M::double_product(second, cos_b);
            [
                (im_high + im_low).scale(im_shift),
                (re_high + re_low).scale(re_shift),
            ]
        };
        signed::<COSINE>(z, real, imaginary)
    }
}

/// The binary64 result for the widened operand, narrowed.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Narrowing rounds each binary64 component to nearest binary32"
)]
#[cold]
#[inline(never)]
fn extreme_binary32<const COSINE: bool, const HALF: bool>(z: Complex<f32>) -> Complex<f32> {
    let wide = Binary64ComplexHyperbolic::<COSINE, HALF>::evaluate(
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

/// $\sinh z$ or $\cosh z$ from the components for $|a|$ and $|b|$: the factor
/// $\sinh a$ takes the sign of $a$ and the factor $\sin b$ that of $b$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn signed<const COSINE: bool>(z: Complex<f64>, re: f64, im: f64) -> Complex<f64> {
    let sign = z.re.to_bits() & 0x8000_0000_0000_0000;
    let angle_sign = z.im.to_bits() & 0x8000_0000_0000_0000;
    if COSINE {
        Complex {
            re,
            im: f64::from_bits(im.to_bits() ^ sign ^ angle_sign),
        }
    } else {
        Complex {
            re: f64::from_bits(re.to_bits() ^ sign),
            im: f64::from_bits(im.to_bits() ^ angle_sign),
        }
    }
}
