//! The Riemann zeta function $\zeta(x)$ of real operands.
//!
//! Binary64 splits the real line into five regions:
//! - $[-1, 1/4)$: $\zeta(x)$ is negative and pole-free, evaluated directly
//!   from 41 uniform degree-8 Chebyshev rows (`ZETA_DIRECT`, width $1/32$,
//!   centers at multiples of $1/32$ so $0$ is an exact center) with no
//!   division.
//! - $[1/4, 2)$: $G(x) = (x - 1)\zeta(x)$ is entire and positive, evaluated
//!   from 29 uniform degree-6 Chebyshev rows (`ZETA_POLE`, width $1/16$,
//!   center $1$ exact) and divided by the exact double word $x - 1$.
//! - $[2, 54)$: $H(x) = \zeta(x) - 1$ from 150 binade rows (`ZETA_TAIL`,
//!   32 per binade, degree 9), summed with $1$ by `Fast2Sum`. From $54$ on,
//!   $\zeta(x) - 1 < 2^{-53}$, so $1$ is the nearest binary64 value.
//! - $(-64, -1)$: $\zeta(x) = (x - e_{j})Q_{j}(x)$ where $e_{j}$ is the unique
//!   negative even integer in each 2-unit block and $Q_{j}$ is entire and
//!   nonzero, evaluated from 253 uniform degree-12 Chebyshev rows (`ZETA_NEG`,
//!   width $1/4$, $a_{0}, a_{1}, a_{2}$ double words) with no transcendental
//!   calls and exact Sterbenz $x - e_{j}$.
//! - $(-\infty, -64]$ (cold `complete`): negative even integers return $+0$;
//!   non-even operands below $-270$ overflow to $\pm\infty$ with the exact sign
//!   of $\sin(\pi x/2)$; on $(-270, -64)$, Stirling's series (`Gamma::stirling`)
//!   with $\ln|\sin(\pi x/2)|$ and `Power::exponential_wide` avoids
//!   intermediate overflow.
//!
//! Binary32 evaluates the same formulas in binary64 single words with truncated
//! rows (degrees 6, 4, 6, 9) and rounds once. The proof is in `zeta.md`, and
//! `zeta.py` generates the tables and certifies all thresholds and error sums.

use super::{
    Angle, Binary, Gamma, Kernel, Multiplier, NATURAL_LOGARITHM, Power, Reduction, SHIFT, Tables,
};

/// The sign bit of a binary64 word.
const SIGN: u64 = 0x8000_0000_0000_0000;

/// Low-bit offset of $c_{0} = -1$ in `ZETA_DIRECT` ($2^{51} - 32$).
const DIRECT_BASE: u64 = 0x0007_ffff_ffff_ffe0;

/// Low-bit offset of $c_{0} = 1/4$ in `ZETA_POLE` ($2^{51} + 4$).
const POLE_BASE: u64 = 0x0008_0000_0000_0004;

/// Row offset of $2$ (`>> 47`) in `ZETA_TAIL` (32 rows per binade).
const TAIL_BASE: usize = 0x8000;

/// Low-bit offset of $c_{0} = -1$ in `ZETA_NEG` ($2^{51} - 4$).
const NEG_BASE: u64 = 0x0007_ffff_ffff_fffc;

/// $2^{52}$: subtracting it rounds a negative operand above $-2^{52}$ to an
/// integer whose parity is the low bit of the word.
const INTEGERS: f64 = f64::from_bits(0x4330_0000_0000_0000);

/// $2^{53}$: every binary64 value $\le -2^{53}$ is an even integer.
const EVEN_INTEGERS: f64 = f64::from_bits(0x4340_0000_0000_0000);

/// $2^{24}$: every binary32 value $\le -2^{24}$ is an even integer.
const EVEN_INTEGERS32: f64 = 16_777_216.0;

/// The Riemann zeta function of one native format. Derivatives are the
/// separate `ZetaDerivFunction` trait in `zeta_deriv`.
pub trait ZetaFunction: Sized {
    /// $\zeta(x)$: NaN at $1$ and $-\infty$, $+1$ at $+\infty$, $-1/2$ at
    /// $\pm 0$, and $+0$ at the negative even integers.
    fn zeta(self) -> Self;
}

impl ZetaFunction for f32 {
    #[inline]
    fn zeta(self) -> Self {
        Binary32Zeta::evaluate(self, (), ())
    }
}

impl ZetaFunction for f64 {
    #[inline]
    fn zeta(self) -> Self {
        Binary64Zeta::evaluate(self, (), ())
    }
}

/// Binary64 $\zeta(x)$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Zeta;

impl Kernel for Binary64Zeta {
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
        if x >= -1.0 {
            if x < 0.25 {
                Zeta::direct::<M>(x)
            } else if x < 2.0 {
                Zeta::pole::<M>(x)
            } else if x < 54.0 {
                Zeta::tail::<M>(x)
            } else {
                1.0
            }
        } else if x > -64.0 {
            Zeta::neg::<M>(x)
        } else {
            CompleteZeta::<false>::evaluate_cold(x, (), ())
        }
    }
}

/// Binary32 $\zeta(x)$, evaluated in binary64 and instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Zeta;

impl Kernel for Binary32Zeta {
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
        let value = if wide >= -1.0 {
            if wide < 0.25 {
                Zeta::direct32::<M>(wide)
            } else if wide < 2.0 {
                Zeta::pole32::<M>(wide)
            } else if wide < 25.0 {
                Zeta::tail32::<M>(wide)
            } else {
                1.0
            }
        } else if wide > -64.0 {
            Zeta::neg32::<M>(wide)
        } else {
            CompleteZeta::<true>::evaluate_cold(wide, (), ())
        };
        value as f32
    }
}

/// Cold path: NaN, $-\infty$, and $x \le -64$; `NARROW` selects binary32
/// thresholds and single-word Stirling.
#[derive(Clone, Copy, Debug)]
struct CompleteZeta<const NARROW: bool>;

impl<const NARROW: bool> Kernel for CompleteZeta<NARROW> {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        if !x.is_finite() {
            return f64::NAN;
        }
        if x <= if NARROW {
            -EVEN_INTEGERS32
        } else {
            -EVEN_INTEGERS
        } {
            return 0.0;
        }
        let half = 0.5 * x;
        let shifted = half - INTEGERS;
        let fraction = half - (shifted + INTEGERS);
        if fraction == 0.0 {
            return 0.0;
        }
        let sign = (fraction.to_bits() ^ (shifted.to_bits() << 63)) & SIGN;
        if x <= if NARROW { -70.0 } else { -270.0 } {
            return f64::from_bits(f64::INFINITY.to_bits() | sign);
        }
        let [(sine_high, sine_low), _] = Angle::half_turns::<M>(fraction.abs()).sine_cosine::<M>();
        let [log_two_pi, _] = Tables::LOG_TWO_PI;
        let [log_pi, log_pi_low] = Tables::LOG_PI;
        let magnitude = if NARROW {
            let ln_f = M::mul_add(x, log_two_pi, Gamma::stirling32::<M>(1.0 - x)) - log_pi;
            Power::exponential32::<M>(ln_f) * (sine_high + sine_low)
        } else {
            let (abs_sine, abs_sine_low) = sine_high.fast_two_sum(sine_low);
            let (ln_sin, ln_sin_low) = Reduction::new::<M, NATURAL_LOGARITHM>(abs_sine.to_bits())
                .extended_sum::<M>(abs_sine_low);
            let (y, y_low) = 1.0_f64.two_sum(-x);
            let (gamma, gamma_low) = Gamma::stirling::<M, true>(y, y_low);
            let (scaled, scaled_low) = M::scale_double(x, Tables::LOG_TWO_PI.into());
            let (s1, e1) = gamma.two_sum(scaled);
            let (s2, e2) = s1.two_sum(-log_pi);
            let (s3, e3) = s2.two_sum(ln_sin);
            let tail = ((e1 + e2) + e3) + (((gamma_low + scaled_low) - log_pi_low) + ln_sin_low);
            let (exp_high, exp_low) = s3.two_sum(tail);
            Power::exponential_wide::<M>(exp_high, exp_low)
        };
        f64::from_bits(magnitude.to_bits() | sign)
    }
}

/// Steps of the real Riemann zeta kernels.
#[derive(Clone, Copy, Debug)]
struct Zeta;

impl Zeta {
    /// Direct $\zeta(x)$ on $[-1, 1/4)$ without division (degree 8).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn direct<M: Multiplier>(x: f64) -> f64 {
        let shifted = M::mul_add(32.0, x, SHIFT);
        let t = M::mul_add(-0.03125, shifted - SHIFT, x);
        let index =
            usize::try_from((shifted.to_bits() & 0x000f_ffff_ffff_ffff).wrapping_sub(DIRECT_BASE))
                .unwrap_or(0);
        let [w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10] =
            Tables::ZETA_DIRECT.get(index).copied().unwrap_or_default();
        let square = t * t;
        let fourth = square * square;
        let series = M::mul_add(
            fourth,
            M::mul_add(square, w10, M::mul_add(t, w9, w8)),
            M::mul_add(square, M::mul_add(t, w7, w6), M::mul_add(t, w5, w4)),
        );
        let (product, product_error) = M::two_product(w2, t);
        // Fast2Sum: |a1 t| < |a0| on every row of ZETA_DIRECT.
        let (head, head_err) = w0.fast_two_sum(product);
        let low = M::mul_add(
            square,
            series,
            M::mul_add(w3, t, head_err + (product_error + w1)),
        );
        head + low
    }

    /// $\zeta(x) = G(x)/(x - 1)$ on $[1/4, 2)$, NaN at $x = 1$ (degree 6).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn pole<M: Multiplier>(x: f64) -> f64 {
        let d = x - 1.0;
        if d == 0.0 {
            return f64::NAN;
        }
        // Exact on [1/4, 2): Fast2Sum on [1/4, 1) (|-1| >= |x|), Sterbenz on [1, 2).
        let d_low = (-1.0 - d) + x;
        let inverse = 1.0 / d;
        let shifted = M::mul_add(16.0, x, SHIFT);
        let t = M::mul_add(-0.0625, shifted - SHIFT, x);
        let index =
            usize::try_from((shifted.to_bits() & 0x000f_ffff_ffff_ffff).wrapping_sub(POLE_BASE))
                .unwrap_or(0);
        let [w0, w1, w2, w3, w4, w5, w6, w7, w8] =
            Tables::ZETA_POLE.get(index).copied().unwrap_or_default();
        let square = t * t;
        let fourth = square * square;
        let series = M::mul_add(
            fourth,
            w8,
            M::mul_add(square, M::mul_add(t, w7, w6), M::mul_add(t, w5, w4)),
        );
        let (product, product_error) = M::two_product(w2, t);
        // Fast2Sum: |a1 t| < a0 on every row of ZETA_POLE.
        let (head, head_err) = w0.fast_two_sum(product);
        let low = M::mul_add(
            square,
            series,
            M::mul_add(w3, t, head_err + (product_error + w1)),
        );
        // Renormalize (head, low) in parallel with 1/d before the quotient step.
        M::divide(head.fast_two_sum(low), (d, d_low), inverse)
    }

    /// $\zeta(x) = 1 + H(x)$ on $[2, 54)$ (degree 9).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn tail<M: Multiplier>(x: f64) -> f64 {
        let bits = x.to_bits();
        let index = usize::try_from(bits >> 47)
            .unwrap_or(0)
            .wrapping_sub(TAIL_BASE);
        let t = x - f64::from_bits((bits & 0xffff_8000_0000_0000) | 0x0000_4000_0000_0000);
        let [w0, w1, w2, w3, w4, w5, w6, w7, w8, w9, w10, w11] =
            Tables::ZETA_TAIL.get(index).copied().unwrap_or_default();
        let square = t * t;
        let fourth = square * square;
        let series = M::mul_add(
            fourth,
            M::mul_add(square, M::mul_add(t, w11, w10), M::mul_add(t, w9, w8)),
            M::mul_add(square, M::mul_add(t, w7, w6), M::mul_add(t, w5, w4)),
        );
        let (product, product_error) = M::two_product(w2, t);
        // Fast2Sum: |a1 t| < a0 on every row of ZETA_TAIL.
        let (head, head_err) = w0.fast_two_sum(product);
        let low = M::mul_add(
            square,
            series,
            M::mul_add(w3, t, head_err + (product_error + w1)),
        );
        // Fast2Sum: 1 > H(x) on [2, 54).
        let (sum, sum_err) = 1.0_f64.fast_two_sum(head);
        sum + (sum_err + low)
    }

    /// $\zeta(x) = (x - e_{j})Q_{j}(x)$ on $(-64, -1)$ without transcendental
    /// calls (degree 12, $a_{0}, a_{1}, a_{2}$ double words).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn neg<M: Multiplier>(x: f64) -> f64 {
        let shifted = M::mul_add(4.0, x, SHIFT);
        let t = M::mul_add(-0.25, shifted - SHIFT, x);
        let index =
            usize::try_from(NEG_BASE.wrapping_sub(shifted.to_bits() & 0x000f_ffff_ffff_ffff))
                .unwrap_or(0);
        let even2k = -2.0 * f64::from(u8::try_from((index >> 3) + 1).unwrap_or(1));
        let d = x - even2k;
        let [
            w0,
            w1,
            w2,
            w3,
            w4,
            w5,
            w6,
            w7,
            w8,
            w9,
            w10,
            w11,
            w12,
            w13,
            w14,
            w15,
        ] = Tables::ZETA_NEG.get(index).copied().unwrap_or_default();
        let (square, square_error) = M::two_product(t, t);
        let cube = square * t;
        let fourth = square * square;
        let eighth = fourth * fourth;
        let series = M::mul_add(
            eighth,
            M::mul_add(t, w15, w14),
            M::mul_add(
                fourth,
                M::mul_add(square, M::mul_add(t, w13, w12), M::mul_add(t, w11, w10)),
                M::mul_add(square, M::mul_add(t, w9, w8), M::mul_add(t, w7, w6)),
            ),
        );
        let (p1, p1_err) = M::two_product(w2, t);
        let (head1, fast1) = w0.fast_two_sum(p1);
        let (p2, p2_err) = M::two_product(w4, square);
        let (head, fast2) = head1.fast_two_sum(p2);
        let quad_tail = M::mul_add(w4, square_error, M::mul_add(w5, square, p2_err));
        let lin_tail = M::mul_add(w3, t, p1_err + w1);
        let low = M::mul_add(cube, series, (fast1 + fast2) + (lin_tail + quad_tail));
        let (res, res_low) = M::scale_double(d, head.fast_two_sum(low));
        (res + res_low) + 0.0
    }

    /// Binary32 direct $\zeta(x)$ on $[-1, 1/4)$ without division (degree 6).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn direct32<M: Multiplier>(x: f64) -> f64 {
        let shifted = M::mul_add(32.0, x, SHIFT);
        let t = M::mul_add(-0.03125, shifted - SHIFT, x);
        let index =
            usize::try_from((shifted.to_bits() & 0x000f_ffff_ffff_ffff).wrapping_sub(DIRECT_BASE))
                .unwrap_or(0);
        let [w0, _, w2, _, w4, w5, w6, w7, w8, ..] =
            Tables::ZETA_DIRECT.get(index).copied().unwrap_or_default();
        let square = t * t;
        M::mul_add(
            square * square,
            M::mul_add(square, w8, M::mul_add(t, w7, w6)),
            M::mul_add(square, M::mul_add(t, w5, w4), M::mul_add(t, w2, w0)),
        )
    }

    /// Binary32 $\zeta(x) = G(x)/(x - 1)$ on $[1/4, 2)$ in single words (degree 4).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn pole32<M: Multiplier>(x: f64) -> f64 {
        let d = x - 1.0;
        if d == 0.0 {
            return f64::NAN;
        }
        let shifted = M::mul_add(16.0, x, SHIFT);
        let t = M::mul_add(-0.0625, shifted - SHIFT, x);
        let index =
            usize::try_from((shifted.to_bits() & 0x000f_ffff_ffff_ffff).wrapping_sub(POLE_BASE))
                .unwrap_or(0);
        let [w0, _, w2, _, w4, w5, w6, ..] =
            Tables::ZETA_POLE.get(index).copied().unwrap_or_default();
        let square = t * t;
        let g = M::mul_add(
            square * square,
            w6,
            M::mul_add(square, M::mul_add(t, w5, w4), M::mul_add(t, w2, w0)),
        );
        g / d
    }

    /// Binary32 $\zeta(x) = 1 + H(x)$ on $[2, 25)$ in single words (degree 6).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn tail32<M: Multiplier>(x: f64) -> f64 {
        let bits = x.to_bits();
        let index = usize::try_from(bits >> 47)
            .unwrap_or(0)
            .wrapping_sub(TAIL_BASE);
        let t = x - f64::from_bits((bits & 0xffff_8000_0000_0000) | 0x0000_4000_0000_0000);
        let [w0, _, w2, _, w4, w5, w6, w7, w8, ..] =
            Tables::ZETA_TAIL.get(index).copied().unwrap_or_default();
        let square = t * t;
        let h = M::mul_add(
            square * square,
            M::mul_add(square, w8, M::mul_add(t, w7, w6)),
            M::mul_add(square, M::mul_add(t, w5, w4), M::mul_add(t, w2, w0)),
        );
        1.0 + h
    }

    /// Binary32 $\zeta(x) = (x - e_{j})Q_{j}(x)$ on $(-64, -1)$ (degree 9).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn neg32<M: Multiplier>(x: f64) -> f64 {
        let shifted = M::mul_add(4.0, x, SHIFT);
        let t = M::mul_add(-0.25, shifted - SHIFT, x);
        let index =
            usize::try_from(NEG_BASE.wrapping_sub(shifted.to_bits() & 0x000f_ffff_ffff_ffff))
                .unwrap_or(0);
        let even2k = -2.0 * f64::from(u8::try_from((index >> 3) + 1).unwrap_or(1));
        let d = x - even2k;
        let [w0, _, w2, _, w4, _, w6, w7, w8, w9, w10, w11, w12, ..] =
            Tables::ZETA_NEG.get(index).copied().unwrap_or_default();
        let square = t * t;
        let fourth = square * square;
        let q = M::mul_add(
            fourth,
            M::mul_add(
                fourth,
                M::mul_add(t, w12, w11),
                M::mul_add(square, M::mul_add(t, w10, w9), M::mul_add(t, w8, w7)),
            ),
            M::mul_add(square, M::mul_add(t, w6, w4), M::mul_add(t, w2, w0)),
        );
        M::mul_add(d, q, 0.0)
    }
}
