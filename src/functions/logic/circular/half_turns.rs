//! Half-turn circular functions $\sin(\pi x)$ and $\cos(\pi x)$, and
//! double-word half-turn reconstruction `Angle::sine_cosine_double`.
//!
//! The proofs are in `half_turns.md` (certified by `sine.py`).

use super::{Angle, Binary, Kernel, Multiplier, Rounding, Tables};

/// Binary64 $\sin(\pi x)$ or $\cos(\pi x)$, evaluated at $|x|$; the sine takes
/// the sign of $x$ back.
#[derive(Clone, Copy, Debug)]
pub struct Binary64HalfTurns<const COSINE: bool>;

impl<const COSINE: bool> Kernel for Binary64HalfTurns<COSINE> {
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
        // 2^-960 <= |x| < 2^45.
        let magnitude = x.to_bits() & 0x7fff_ffff_ffff_ffff;
        if magnitude.wrapping_sub(0x03f0_0000_0000_0000) < 0x3ed0_0000_0000_0000 {
            half_turns::<M, COSINE>(x, f64::from_bits(magnitude))
        } else {
            ExtremeHalfTurns::<COSINE>::evaluate_cold(x, (), ())
        }
    }
}

/// Binary32 $\sin(\pi x)$ or $\cos(\pi x)$, evaluated at $|x|$ in binary64.
#[derive(Clone, Copy, Debug)]
pub struct Binary32HalfTurns<const COSINE: bool>;

impl<const COSINE: bool> Kernel for Binary32HalfTurns<COSINE> {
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
        let magnitude = x.to_bits() & 0x7fff_ffff;
        // Every binary32 value of magnitude 2^24 or more is an even integer.
        if magnitude < 0x4b80_0000 {
            let (sine, cosine) =
                Angle::half_turns_binary32(f64::from(x.abs())).sine_cosine_binary32::<M>();
            if COSINE {
                cosine as f32
            } else {
                f32::from_bits((sine as f32).to_bits() ^ (x.to_bits() & 0x8000_0000))
            }
        } else if x.is_finite() {
            if COSINE { 1.0 } else { 0.0_f32.copysign(x) }
        } else {
            f32::NAN
        }
    }
}

/// Half turns outside $[2^{-960}, 2^{45})$: $\pi x$ formed in a double word
/// at $2^{200} x$ for tiny $x$; a magnitude in $[2^{45}, 2^{53})$ reduced
/// exactly modulo 2; larger values are even integers.
#[derive(Clone, Copy, Debug)]
struct ExtremeHalfTurns<const COSINE: bool>;

impl<const COSINE: bool> Kernel for ExtremeHalfTurns<COSINE> {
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
        if !x.is_finite() {
            return f64::NAN;
        }
        if magnitude >= f64::from_bits(0x4340_0000_0000_0000) {
            return if COSINE { 1.0 } else { 0.0_f64.copysign(x) };
        }
        if magnitude >= f64::from_bits(0x42c0_0000_0000_0000) {
            let remainder = M::mul_add(-2.0, Rounding::trunc(magnitude * 0.5), magnitude);
            return half_turns::<M, COSINE>(x, remainder);
        }
        if COSINE {
            return 1.0;
        }
        if x == 0.0 {
            return x;
        }
        let scaled = x * f64::from_bits(0x4c70_0000_0000_0000);
        let (product, low) = M::scale_double(scaled, Tables::PI.into());
        (product + low) * f64::from_bits(0x3370_0000_0000_0000)
    }
}

impl Angle {
    /// $(\sin(\pi z), \cos(\pi z))$ as normalized double words for any finite
    /// normalized double word $z = z_{h} + z_{l}$ (safe up to $|z| < 2^{1024}$
    /// and down to binary64 subnormals; `half_turns.md`).
    #[inline(always)]
    pub fn sin_cos_pi_double<M: Multiplier>((hi, lo): (f64, f64)) -> [(f64, f64); 2] {
        const TWO_POW_53: f64 = f64::from_bits(0x4340_0000_0000_0000);
        const TWO_POW_NEG_480: f64 = f64::from_bits(0x21f0_0000_0000_0000);
        const TWO_POW_200: f64 = f64::from_bits(0x4c70_0000_0000_0000);
        const TWO_POW_NEG_200: f64 = f64::from_bits(0x3370_0000_0000_0000);
        let r_hi = if hi.abs() >= TWO_POW_53 {
            0.0
        } else if hi.abs() >= 1.0 {
            M::mul_add(-2.0, Rounding::round(hi * 0.5), hi)
        } else {
            hi
        };
        let r_lo = if lo.abs() >= TWO_POW_53 {
            0.0
        } else if lo.abs() >= 1.0 {
            M::mul_add(-2.0, Rounding::round(lo * 0.5), lo)
        } else {
            lo
        };
        let (red_hi, red_lo) = r_hi.two_sum(r_lo);
        if red_hi.abs() < TWO_POW_NEG_480 {
            if red_hi == 0.0 {
                return [(0.0, 0.0), (1.0, 0.0)];
            }
            let p = M::double_product_norm(
                (red_hi * TWO_POW_200, red_lo * TWO_POW_200),
                Tables::PI.into(),
            );
            return [(p.0 * TWO_POW_NEG_200, p.1 * TWO_POW_NEG_200), (1.0, 0.0)];
        }
        let [s0, c0] = Self::half_turns::<M>(red_hi).sine_cosine_double::<M>();
        if red_lo == 0.0 {
            return [s0, c0];
        }
        let d = M::scale_double(red_lo, Tables::PI.into());
        let s = f64::double_sum_norm(s0, M::double_product(c0, d));
        let c = f64::double_difference_norm(c0, M::double_product(s0, d));
        [s, c]
    }

    /// Normalized double-word $(\sin x, \cos x)$ of $x = k\pi/64 + y$ for
    /// `Angle::half_turns` ($|y^\ast| \le \pi/128$,
    /// $|y_{h} + y_{l} - y^\ast| \le 2^{-104.8}|y^\ast|$,
    /// $|y_{l}| \le 1.54u|y^\ast|$, and either $y^\ast = 0$ or
    /// $|y^\ast| \ge 2^{-480}$): relative error $\le 2^{-72}$ per component
    /// for both multipliers (`half_turns.md`, `sine.py`).
    #[inline(always)]
    pub fn sine_cosine_double<M: Multiplier>(self) -> [(f64, f64); 2] {
        // Double word of -1/6 (within 2^-107), plus degree-4 single-word tails
        // for cos(r) - 1 and sin(r)/r - 1 on |r| <= pi/128.
        const NEG_SIXTH: (f64, f64) = (
            f64::from_bits(0xbfc5_5555_5555_5555),
            f64::from_bits(0xbc65_5555_5555_5555),
        );
        let r = self.high.fast_two_sum(self.low);
        let r2 = M::double_product_norm(r, r);
        let r4 = r2.0 * r2.0;
        let c_tail = r4
            * M::mul_add(
                r2.0,
                M::mul_add(r2.0, 1.0 / 40_320.0, -1.0 / 720.0),
                1.0 / 24.0,
            );
        let cos_m1 = (-0.5 * r2.0).fast_two_sum(M::mul_add(-0.5, r2.1, c_tail));
        let s_tail = r4
            * M::mul_add(
                r2.0,
                M::mul_add(r2.0, 1.0 / 362_880.0, -1.0 / 5_040.0),
                1.0 / 120.0,
            );
        let r2_m6 = M::double_product_norm(r2, NEG_SIXTH);
        let (fac_h, fac_e) = 1.0_f64.fast_two_sum(r2_m6.0);
        let sin_fac = fac_h.fast_two_sum(fac_e + (r2_m6.1 + s_tail));
        let sin_r = M::double_product_norm(r, sin_fac);
        let s_tab: (f64, f64) = Tables::SINE_TABLE
            .get(self.index & 127)
            .copied()
            .unwrap_or_default()
            .into();
        let c_tab: (f64, f64) = Tables::SINE_TABLE
            .get((self.index + 32) & 127)
            .copied()
            .unwrap_or_default()
            .into();
        let s_cm1 = M::double_product_norm(s_tab, cos_m1);
        let c_sin = M::double_product_norm(c_tab, sin_r);
        let (sum_s, err_s) = s_tab.0.two_sum(c_sin.0);
        let (sh, se) = sum_s.two_sum(s_cm1.0);
        let sin_dw = sh.fast_two_sum(se + ((err_s + (s_tab.1 + c_sin.1)) + s_cm1.1));
        let c_cm1 = M::double_product_norm(c_tab, cos_m1);
        let s_sin = M::double_product_norm(s_tab, sin_r);
        let (sum_c, err_c) = c_tab.0.two_sum(-s_sin.0);
        let (ch, ce) = sum_c.two_sum(c_cm1.0);
        let cos_dw = ch.fast_two_sum(ce + ((err_c + (c_tab.1 - s_sin.1)) + c_cm1.1));
        [sin_dw, cos_dw]
    }

    /// $\sin x$, $\cos x$, and $1 - \cos x = 2\sin^2(x/2)$ of $x = k\pi/64 + y$
    /// as unevaluated sums from one pair of table loads, without division.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn sine_cosine_versine<M: Multiplier>(self) -> [(f64, f64); 3] {
        let (y, yl) = (self.high, self.low);
        let (square, square_err) = M::two_product(y, y);
        let [odd0, odd1, odd2] = Tables::SINE_ODD;
        let [even0, even1, even2, even3] = Tables::SINE_EVEN;
        let odd = M::mul_add(M::mul_add(odd2, square, odd1), square, odd0);
        let even_tail = M::mul_add(M::mul_add(even3, square, even2), square, even1);
        let even = M::mul_add(even_tail, square, even0);
        let [sh, sl] = Tables::SINE_TABLE
            .get(self.index & 127)
            .copied()
            .unwrap_or_default();
        let [ch, cl] = Tables::SINE_TABLE
            .get((self.index + 32) & 127)
            .copied()
            .unwrap_or_default();
        let (cy, cy_err) = M::two_product(ch, y);
        let sin_sum = sh + cy;
        let sin_sum_err = (sh - sin_sum) + cy;
        let sin_lin = (sin_sum_err + cy_err) + (sl + M::mul_add(ch, yl, cl * y));
        let sine = (
            sin_sum,
            M::mul_add(square, M::mul_add(sh, even, cy * odd), sin_lin),
        );
        // Cosine and versine share S * y.
        let (sy, sy_err) = M::two_product(sh, y);
        let cos_sum = ch - sy;
        let cos_sum_err = (ch - cos_sum) - sy;
        let cos_lin = (cos_sum_err - sy_err) + (cl - M::mul_add(sh, yl, sl * y));
        let cosine = (
            cos_sum,
            M::mul_add(square, M::mul_add(ch, even, -sy * odd), cos_lin),
        );
        // 1 - cos(b) = (1 - C) + S sin(y) + C (1 - cos(y)).
        let (one_c, one_c_err) = 1.0_f64.two_sum(-ch);
        let half_sq = 0.5 * square;
        let (quad, quad_err) = M::two_product(ch, half_sq);
        let (s1, e1) = one_c.two_sum(sy);
        let (v_hi, e2) = s1.two_sum(quad);
        let v_lin = ((e2 + e1) + M::mul_add(cl, half_sq, one_c_err - cl))
            + ((sy_err + quad_err)
                + M::mul_add(
                    ch,
                    M::mul_add(0.5, square_err, y * yl),
                    M::mul_add(sh, yl, sl * y),
                ));
        let v_lo = M::mul_add(
            square,
            M::mul_add(sy, odd, -(ch * square) * even_tail),
            v_lin,
        );
        [sine, cosine, (v_hi, v_lo)]
    }

    /// Binary64 $(\sin x, \cos x, 1 - \cos x)$ of a binary32 angle
    /// $x = k\pi/64 + y$, without division.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn sine_cosine_versine_binary32<M: Multiplier>(self) -> (f64, f64, f64) {
        let y = self.high;
        let square = y * y;
        let [odd0, odd1] = Tables::SINE_ODD32;
        let [_, even1, even2, _] = Tables::SINE_EVEN;
        let sine_y = M::mul_add(y * square, M::mul_add(odd1, square, odd0), y);
        let versine_y = square * M::mul_add(-square, M::mul_add(even2, square, even1), 0.5);
        let cosine_y = 1.0 - versine_y;
        let [sine, _] = Tables::SINE_TABLE
            .get(self.index & 127)
            .copied()
            .unwrap_or_default();
        let [cosine, cosine_low] = Tables::SINE_TABLE
            .get((self.index + 32) & 127)
            .copied()
            .unwrap_or_default();
        (
            M::mul_add(sine, cosine_y, cosine * sine_y),
            M::mul_add(cosine, cosine_y, -(sine * sine_y)),
            M::mul_add(
                cosine,
                versine_y,
                M::mul_add(sine, sine_y, (1.0 - cosine) - cosine_low),
            ),
        )
    }
}

/// Binary64 $\sin(\pi x)$ or $\cos(\pi x)$ from the magnitude $a = |x|$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn half_turns<M: Multiplier, const COSINE: bool>(x: f64, magnitude: f64) -> f64 {
    let angle = Angle::half_turns::<M>(magnitude);
    let (high, low) = angle.component::<M>(if COSINE { 32 } else { 0 });
    let value = high + low;
    if COSINE {
        value
    } else {
        f64::from_bits(value.to_bits() ^ (x.to_bits() & 0x8000_0000_0000_0000))
    }
}
