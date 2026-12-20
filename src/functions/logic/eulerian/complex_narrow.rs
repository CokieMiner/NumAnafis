//! Single-word binary64 fast paths of the `Complex<f32>` Eulerian functions:
//! $\Gamma(z)$, $\ln\Gamma(z)$, $\psi^{(m)}(z)$ ($m = 0, 1, 2$), and $B(a, b)$.
//!
//! Operands are widened to binary64, where sums, complements, and squares in
//! the moderate window are exact or carry 29 guard bits over binary32, and
//! evaluated with the single-word reductions of `log_reduction.rs`, `exp.rs`,
//! `sine.rs`, `arctangent.rs`, and `sinh.rs`. Operands on the axes, near
//! the poles or right on the binary32 overflow cliff, or outside the window
//! return `None` and narrow the binary64 kernels once. The proofs are in
//! `complex_narrow.md`, and `complex_narrow.py` certifies the error sums.

use crate::types::Complex;

use super::{
    Angle, Bearing, ComplexGamma, DIGAMMA, GAMMA, HyperbolicPair, Multiplier, NATURAL_LOGARITHM,
    Power, Reduction, SHIFT, TRIGAMMA, Tables,
};

/// $2^{-20}$, $2^{-14}$, $64$, $2^{20}$, and $2^{-200}$: the fast-path windows.
const TINY32: f64 = f64::from_bits(0x3eb0_0000_0000_0000);
const BETA_MIN32: f64 = f64::from_bits(0x3f10_0000_0000_0000);
const LIMIT32: f64 = 64.0;
const LARGE32: f64 = 1_048_576.0;
const GUARD: f64 = f64::from_bits(0x3370_0000_0000_0000);

/// Binary32 overflow threshold $(2 - 2^{-24})\cdot 2^{127}$ and a wide safety
/// band around it (`~2^-25` relative).
const F32_OVERFLOW: f64 = f64::from_bits(0x47ef_ffff_f000_0000);
const F32_CLIFF: f64 = 1.0e31;

impl ComplexGamma {
    /// Single-word binary64 fast path for `Complex<f32>` $\Gamma$ and $\ln\Gamma$.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    pub fn fast_gamma32<M: Multiplier, const FUNCTION: u8>(
        z: Complex<f32>,
    ) -> Option<Complex<f32>> {
        let sign = z.im.to_bits() & 0x8000_0000;
        let (x, y) = (f64::from(z.re), f64::from(z.im.abs()));
        let upper = if FUNCTION == GAMMA { LIMIT32 } else { LARGE32 };
        if !((TINY32..upper).contains(&y)
            && (-upper..upper).contains(&x)
            && (x == 0.0 || x.abs() >= TINY32))
        {
            return None;
        }
        let (re, im, parity) = exponent32::<M, FUNCTION>(x, y)?;
        if FUNCTION == GAMMA {
            return exp_cis32::<M>(re, im, parity, parity ^ sign);
        }
        Some(Complex {
            re: re as f32,
            im: f32::from_bits((im as f32).to_bits() ^ sign),
        })
    }

    /// Single-word binary64 fast path for `Complex<f32>` $\psi^{(m)}$ ($m = 0, 1, 2$).
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    pub fn fast_polygamma32<M: Multiplier, const ORDER: u8>(
        z: Complex<f32>,
    ) -> Option<Complex<f32>> {
        let sign = z.im.to_bits() & 0x8000_0000;
        let (x, y) = (f64::from(z.re), f64::from(z.im.abs()));
        if !((TINY32..LARGE32).contains(&y)
            && (-LARGE32..LARGE32).contains(&x)
            && (x == 0.0 || x.abs() >= TINY32))
        {
            return None;
        }
        let (re, im) = if x >= 0.5 {
            polygamma_right32::<M, ORDER>(x, y)
        } else {
            let nearest = (x + SHIFT) - SHIFT;
            let (r_re, r_im) = polygamma_right32::<M, ORDER>(1.0 - x, y);
            let (t_re, t_im) = polygamma_reflection32::<M, ORDER>(x - nearest, y);
            if ORDER == TRIGAMMA {
                (-r_re + t_re, r_im + t_im)
            } else {
                (r_re + t_re, -r_im + t_im)
            }
        };
        if re.abs() >= 3.0e38 || im.abs() >= 3.0e38 {
            return None;
        }
        Some(Complex {
            re: re as f32,
            im: f32::from_bits((im as f32).to_bits() ^ sign),
        })
    }

    /// Single-word binary64 fast path for `Complex<f32>` $B(a, b)$ when all
    /// imaginary magnitudes lie in $[2^{-14}, 64)$ and real parts are 0 or in
    /// $\pm[2^{-14}, 64)$, where $s = a + b$ is exact in binary64.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn fast_beta32<M: Multiplier>(a: Complex<f32>, b: Complex<f32>) -> Option<Complex<f32>> {
        let (ax, ay) = (f64::from(a.re), f64::from(a.im));
        let (bx, by) = (f64::from(b.re), f64::from(b.im));
        let (sx, sy) = (ax + bx, ay + by);
        let in_re = |val: f64| val == 0.0 || (BETA_MIN32..2.0 * LIMIT32).contains(&val.abs());
        if !((BETA_MIN32..LIMIT32).contains(&ay.abs())
            && (BETA_MIN32..LIMIT32).contains(&by.abs())
            && sy.abs() >= BETA_MIN32
            && ax.abs() < LIMIT32
            && bx.abs() < LIMIT32
            && in_re(ax)
            && in_re(bx)
            && in_re(sx))
        {
            return None;
        }
        let (re_a, im_a, par_a) = exponent32::<M, GAMMA>(ax, ay.abs())?;
        let (re_b, im_b, par_b) = exponent32::<M, GAMMA>(bx, by.abs())?;
        let (re_s, im_s, par_s) = exponent32::<M, GAMMA>(sx, sy.abs())?;
        let re = (re_a + re_b) - re_s;
        let signed_a = if ay < 0.0 { -im_a } else { im_a };
        let signed_b = if by < 0.0 { -im_b } else { im_b };
        let signed_s = if sy < 0.0 { -im_s } else { im_s };
        let im = (signed_a + signed_b) - signed_s;
        let parity = par_a ^ par_b ^ par_s;
        exp_cis32::<M>(re, im, parity, parity)
    }
}

/// $\pm e^{\text{re} + i\thinspace\text{im}}$ narrowed to `Complex<f32>` for
/// $|\text{im}| < 2^{18}$, including signed underflow below $-106$ and signed
/// overflow from $126$ when both trig factors stay away from zero.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::inline_always,
    reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
)]
#[inline(always)]
fn exp_cis32<M: Multiplier>(re: f64, im: f64, re_flip: u32, im_flip: u32) -> Option<Complex<f32>> {
    let (sine, cosine) = Angle::radians_binary32::<M>(im).sine_cosine_binary32::<M>();
    if (-106.0..126.0).contains(&re) {
        let radius = Power::exponential32::<M>(re);
        let (raw_re, raw_im) = (radius * cosine, radius * sine);
        if (raw_re.abs() - F32_OVERFLOW).abs() <= F32_CLIFF
            || (raw_im.abs() - F32_OVERFLOW).abs() <= F32_CLIFF
        {
            return None;
        }
        return Some(Complex {
            re: f32::from_bits((raw_re as f32).to_bits() ^ re_flip),
            im: f32::from_bits((raw_im as f32).to_bits() ^ im_flip),
        });
    }
    if cosine.abs() <= 1.0e-6 || sine.abs() <= 1.0e-6 {
        return None;
    }
    let scale = if re <= -106.0 { 0.0_f32 } else { f32::INFINITY };
    Some(Complex {
        re: f32::from_bits(scale.copysign(cosine as f32).to_bits() ^ re_flip),
        im: f32::from_bits(scale.copysign(sine as f32).to_bits() ^ im_flip),
    })
}

/// Single-word $\ln\Gamma(x + iy)$ for $y \ge 2^{-20}$: for `GAMMA` the
/// multiples of $2\pi i$ are omitted and $(-1)^r$ is returned as the sign bit.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn exponent32<M: Multiplier, const FUNCTION: u8>(x: f64, y: f64) -> Option<(f64, f64, u32)> {
    let [pi, pi_low] = Tables::PI;
    let full_pi = pi + pi_low;
    if x >= 0.5 {
        let (re, im, turns) = right32::<M>(x, y)?;
        let angle = if FUNCTION == GAMMA {
            im
        } else {
            M::mul_add(-2.0 * turns, full_pi, im)
        };
        return Some((re, angle, 0));
    }
    let shifted = x + SHIFT;
    let nearest = shifted - SHIFT;
    let (r_re, r_im, turns) = right32::<M>(1.0 - x, y)?;
    let (sin_re, sin_im) = log_sine32::<M>(x - nearest, y);
    let [p0, p1] = Tables::LOG_PI;
    let log_pi = p0 + p1;
    let re = (log_pi - r_re) - sin_re;
    let base_im = r_im - sin_im;
    if FUNCTION == GAMMA {
        let parity = if shifted.to_bits() & 1 != 0 {
            0x8000_0000
        } else {
            0
        };
        Some((re, base_im, parity))
    } else {
        Some((
            re,
            M::mul_add(M::mul_add(-2.0, turns, nearest), full_pi, base_im),
            0,
        ))
    }
}

/// Single-word $\ln\Gamma(x + iy)$ for $x \ge 1/2$, returning `(re, im, turns)`.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn right32<M: Multiplier>(x: f64, y: f64) -> Option<(f64, f64, f64)> {
    if x >= 8.0 || y >= 10.0 {
        let (re, im) = stirling32::<M>(x, y);
        return Some((re, im, 0.0));
    }
    let (mut p_re, mut p_im) = (x, y);
    let mut turns: u32 = 0;
    let mut offset = 1.0;
    let shifted = loop {
        let a = x + offset;
        if a >= 8.0 {
            break a;
        }
        let next_re = M::mul_add(p_re, a, -p_im * y);
        let next_im = M::mul_add(p_re, y, p_im * a);
        turns += u32::from(!p_im.is_sign_negative()) & u32::from(next_im < 0.0);
        p_re = next_re;
        p_im = next_im;
        offset += 1.0;
    };
    if p_re.abs() < GUARD || p_im.abs() < GUARD {
        return None;
    }
    let (s_re, s_im) = stirling32::<M>(shifted, y);
    let mod_sq = M::mul_add(p_re, p_re, p_im * p_im);
    let prod_re = 0.5
        * Reduction::new::<M, NATURAL_LOGARITHM>(mod_sq.to_bits())
            .evaluate32::<M, NATURAL_LOGARITHM>();
    let prod_im = Bearing::inside32::<M>(p_im.abs(), p_re).copysign(p_im);
    Some((s_re - prod_re, s_im - prod_im, f64::from(turns)))
}

/// Single-word Stirling $\ln\Gamma(a + iy)$ for $a \ge 8$, or $a \ge 1/2$ and
/// $y \ge 10$, with $\mu$ to $c_{6}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn stirling32<M: Multiplier>(a: f64, y: f64) -> (f64, f64) {
    let mod_sq = M::mul_add(a, a, y * y);
    let radius = 0.5
        * Reduction::new::<M, NATURAL_LOGARITHM>(mod_sq.to_bits())
            .evaluate32::<M, NATURAL_LOGARITHM>();
    let angle = Bearing::inside32::<M>(y, a);
    let inv_mod = 1.0 / mod_sq;
    let (rec_re, rec_im) = (a * inv_mod, -y * inv_mod);
    let step = M::complex_square([rec_re, rec_im]);
    let second = M::complex_square(step);
    let fourth = M::complex_square(second);
    let [c0, c0_low, c1, c2, c3, c4, c5, c6, ..] = Tables::GAMMA_STIRLING;
    let low_block = ComplexGamma::real_block4::<M>(step, second, [c0 + c0_low, c1, c2, c3]);
    let high_block = ComplexGamma::real_block4::<M>(step, second, [c4, c5, c6, 0.0]);
    let poly = M::complex_mul_add(fourth, high_block, low_block);
    let [mu_re, mu_im] = M::complex_product([rec_re, rec_im], poly);
    let [k0, k1] = Tables::LOG_ROOT_TWO_PI;
    let constant = k0 + k1;
    let half = a - 0.5;
    (
        M::mul_add(half, radius, -y * angle) + ((constant - a) + mu_re),
        M::mul_add(half, angle, y * radius) + (mu_im - y),
    )
}

/// Single-word $\ln\sin(\pi(g + iy))$ for $|g| \le 1/2$ and $y \ge 2^{-20}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn log_sine32<M: Multiplier>(g: f64, y: f64) -> (f64, f64) {
    let [pi, pi_low] = Tables::PI;
    let full_pi = pi + pi_low;
    if y >= 10.0 {
        let [ln2, ln2_low] = Tables::LN_2;
        return (
            M::mul_add(full_pi, y, -(ln2 + ln2_low)),
            full_pi * (0.5 - g),
        );
    }
    let (sg, cg) = Angle::half_turns::<M>(g).sine_cosine_binary32::<M>();
    let [sh, ch] = HyperbolicPair::binary32::<M>(full_pi * y);
    let mod_sq = M::mul_add(sg, sg, sh * sh);
    let re = 0.5
        * Reduction::new::<M, NATURAL_LOGARITHM>(mod_sq.to_bits())
            .evaluate32::<M, NATURAL_LOGARITHM>();
    let num = cg * sh;
    let den = sg * ch;
    let im = if den == 0.0 {
        let [half_pi, half_pi_low] = Tables::HALF_PI;
        half_pi + half_pi_low
    } else if num == 0.0 {
        if den > 0.0 { 0.0 } else { full_pi }
    } else {
        Bearing::inside32::<M>(num, den)
    };
    (re, im)
}

/// Single-word $\psi^{(m)}(x + iy)$ for $x \ge 1/2$ and $y \ge 2^{-20}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn polygamma_right32<M: Multiplier, const ORDER: u8>(x: f64, y: f64) -> (f64, f64) {
    let (mut sum_re, mut sum_im) = (0.0, 0.0);
    let mut along = x;
    if along < 8.0 && y < 10.0 {
        for _ in 0..8_u8 {
            if along >= 8.0 {
                break;
            }
            let inv_mod = 1.0 / M::mul_add(along, along, y * y);
            if ORDER == DIGAMMA {
                sum_re = M::mul_add(along, inv_mod, sum_re);
                sum_im = M::mul_add(-y, inv_mod, sum_im);
            } else if ORDER == TRIGAMMA {
                let inv2 = inv_mod * inv_mod;
                sum_re = M::mul_add(M::mul_add(along, along, -y * y), inv2, sum_re);
                sum_im = M::mul_add(-2.0 * along * y, inv2, sum_im);
            } else {
                let inv3 = inv_mod * inv_mod * inv_mod;
                let (a2, y2) = (along * along, y * y);
                sum_re = M::mul_add(along * M::mul_add(-3.0, y2, a2), inv3, sum_re);
                sum_im = M::mul_add(-y * M::mul_add(3.0, a2, -y2), inv3, sum_im);
            }
            along += 1.0;
        }
    }
    let mod_sq = M::mul_add(along, along, y * y);
    let inv_mod = 1.0 / mod_sq;
    let (rec_re, rec_im) = (along * inv_mod, -y * inv_mod);
    let step = M::complex_square([rec_re, rec_im]);
    let second = M::complex_square(step);
    let fourth = M::complex_square(second);
    let [c1, c2, c3, c4, c5, c6, c7, c8, ..] = Tables::POLYGAMMA_SERIES
        .get(usize::from(ORDER))
        .copied()
        .unwrap_or_default();
    let b0 = ComplexGamma::real_block4::<M>(step, second, [c1, c2, c3, c4]);
    let b1 = ComplexGamma::real_block4::<M>(step, second, [c5, c6, c7, c8]);
    let poly = M::complex_mul_add(fourth, b1, b0);
    let [tail_re, tail_im] = M::complex_product(step, poly);
    if ORDER == DIGAMMA {
        let log_re = 0.5
            * Reduction::new::<M, NATURAL_LOGARITHM>(mod_sq.to_bits())
                .evaluate32::<M, NATURAL_LOGARITHM>();
        let log_im = Bearing::inside32::<M>(y, along);
        (
            M::mul_add(-0.5, rec_re, log_re) + (tail_re - sum_re),
            M::mul_add(-0.5, rec_im, log_im) + (tail_im - sum_im),
        )
    } else if ORDER == TRIGAMMA {
        let head = [
            M::mul_add(0.5, rec_re, 1.0) + tail_re,
            M::mul_add(0.5, rec_im, tail_im),
        ];
        M::complex_mul_add([rec_re, rec_im], head, [sum_re, sum_im]).into()
    } else {
        let head = [(1.0 + rec_re) + tail_re, rec_im + tail_im];
        let [prod_re, prod_im] = M::complex_product(step, head);
        (
            M::mul_add(-2.0, sum_re, -prod_re),
            M::mul_add(-2.0, sum_im, -prod_im),
        )
    }
}

/// Single-word reflection term $T_{m}(g + iy)$ for $|g| \le 1/2$ and $y \ge 2^{-20}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn polygamma_reflection32<M: Multiplier, const ORDER: u8>(g: f64, y: f64) -> (f64, f64) {
    let [p0, p1] = Tables::POLYGAMMA_PI
        .get(usize::from(ORDER))
        .copied()
        .unwrap_or_default();
    let power = p0 + p1;
    let factor = match ORDER {
        DIGAMMA => -power,
        TRIGAMMA => power,
        _ => -2.0 * power,
    };
    if y >= 24.0 {
        return if ORDER == DIGAMMA {
            (0.0, -factor)
        } else {
            (0.0, 0.0)
        };
    }
    let [pi, pi_low] = Tables::PI;
    let full_pi = pi + pi_low;
    if y >= 10.0 {
        if ORDER == DIGAMMA {
            return (0.0, -factor);
        }
        let radius = Power::exponential32::<M>(-2.0 * full_pi * y);
        let (sine, cosine) = Angle::half_turns::<M>(2.0 * g).sine_cosine_binary32::<M>();
        let (q_re, q_im) = (radius * cosine, radius * sine);
        return if ORDER == TRIGAMMA {
            (-4.0 * factor * q_re, -4.0 * factor * q_im)
        } else {
            (-4.0 * factor * q_im, 4.0 * factor * q_re)
        };
    }
    let (sg, cg) = Angle::half_turns::<M>(g).sine_cosine_binary32::<M>();
    let [sh, ch] = HyperbolicPair::binary32::<M>(full_pi * y);
    let inv_mod = 1.0 / M::mul_add(sg, sg, sh * sh);
    let cot = [sg * cg * inv_mod, -sh * ch * inv_mod];
    if ORDER == DIGAMMA {
        return (factor * cot[0], factor * cot[1]);
    }
    let conj = [sg * ch * inv_mod, -cg * sh * inv_mod];
    let inv_sq = M::complex_square(conj);
    if ORDER == TRIGAMMA {
        (factor * inv_sq[0], factor * inv_sq[1])
    } else {
        let [prod_re, prod_im] = M::complex_product(cot, inv_sq);
        (factor * prod_re, factor * prod_im)
    }
}
