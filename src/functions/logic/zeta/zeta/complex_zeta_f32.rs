//! Single-word binary64 moderate-domain evaluator for `Complex<f32>` $\zeta(z)$.
//!
//! Covers $-64 < x < 55$, $0 < y < 64$ using precomputed `ZETA_CORE_HI`,
//! `ZETA_STRIP_HI`, `ZETA_LHP_HI`, prime-factored Dirichlet ($N \le 7$),
//! single-word Euler-Maclaurin ($N \le 18$), and off-cone reflection, all with
//! `Angle::sine_cosine_binary32` and `Power::exponential32`.
//!
//! The proof is in `complex_zeta_f32.md` and every table and tier bound is
//! certified in `complex_zeta.py`.

use crate::types::Complex;

use super::{Angle, ComplexGamma, ComplexZetaSeries, Multiplier, Power, SHIFT, Tables};

/// Single-word binary64 evaluator of complex $\zeta(z)$ for binary32 operands.
#[derive(Clone, Copy, Debug)]
pub struct ComplexZetaF32;

impl ComplexZetaF32 {
    /// Evaluate $\zeta(x + iy)$ on $-64 < x < 55$, $0 < y < 64$ to binary32
    /// accuracy (`<= 0.5 + 2^-9 ULP(S)`).
    #[expect(
        clippy::inline_always,
        reason = "Fast path stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn eval<M: Multiplier>(x: f64, y: f64) -> Option<Complex<f64>> {
        if x > -1.5 {
            return Some(eval_rhp32::<M>(x, y));
        }
        let abs_bits = (-x).to_bits();
        let abs_c = f64::from_bits((abs_bits & 0xfffc_0000_0000_0000) | 0x0002_0000_0000_0000);
        if y <= 0.35 * abs_c {
            let index = usize::try_from(abs_bits >> 50)
                .unwrap_or(0)
                .wrapping_sub(ComplexZetaSeries::LHP_BASE);
            let deg = if y <= 0.05 * abs_c {
                10
            } else if y <= 0.15 * abs_c {
                13
            } else if y <= 0.25 * abs_c {
                17
            } else {
                22
            };
            let hi = Tables::ZETA_LHP_HI.get(index).map_or(&[][..], |r| r);
            let (lnf_re, b) = goertzel_sw::<M>(hi, deg, x + abs_c, y);
            let (re, im) = exp_times_sine32::<M>(x, y, lnf_re, y * b);
            return Some(Complex { re, im });
        }
        let w_re = 1.0 - x;
        let z = eval_rhp32::<M>(w_re, y);
        let ([(lg_re, lg_re_low), (lg_im, lg_im_low)], _) =
            ComplexGamma::right::<M, false>((w_re, 0.0), (y, 0.0))?;
        let [log_two_pi, _] = Tables::LOG_TWO_PI;
        let [log_pi, _] = Tables::LOG_PI;
        let env_re = M::mul_add(x, log_two_pi, lg_re + lg_re_low) - log_pi;
        let env_im = M::mul_add(y, log_two_pi, -(lg_im + lg_im_low));
        let chi = exp_times_sine32::<M>(x, y, env_re, env_im);
        let [re, im] = M::complex_product(chi.into(), [z.re, -z.im]);
        Some(Complex { re, im })
    }
}

/// Binary32 single-word RHP evaluator on $-1.5 < x < 65$, $0 < y < 64$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_rhp32<M: Multiplier>(x: f64, y: f64) -> Complex<f64> {
    if x >= 16.5 {
        let limit = if x >= 35.0 {
            3
        } else if x >= 25.0 {
            5
        } else {
            7
        };
        let mut pow = [(0.0_f64, 0.0_f64); 8];
        pow[1] = (1.0, 0.0);
        let (mut re, mut im) = (1.0_f64, 0.0_f64);
        for k in 2..=limit {
            let (tr, ti) = next_dirichlet32::<M>(k, x, y, &pow);
            if let Some(slot) = pow.get_mut(k) {
                *slot = (tr, ti);
            }
            re += tr;
            im += ti;
        }
        Complex { re, im }
    } else if y <= 4.0 {
        let shifted = x + SHIFT;
        let u = x - (shifted - SHIFT);
        let index = usize::try_from(
            (shifted.to_bits() & 0x000f_ffff_ffff_ffff).wrapping_sub(ComplexZetaSeries::CORE_BASE),
        )
        .unwrap_or(0);
        let r2 = M::mul_add(u, u, y * y);
        let deg = if r2 <= 0.003_906_25 {
            5
        } else if r2 <= 0.0625 {
            8
        } else if r2 <= 0.25 {
            10
        } else if r2 <= 1.2544 {
            14
        } else if r2 <= 4.2849 {
            18
        } else {
            26
        };
        let hi = Tables::ZETA_CORE_HI.get(index).map_or(&[][..], |r| r);
        let (re_g, im_g) = goertzel_sw::<M>(hi, deg, u, y);
        let gap = x - 1.0;
        let y2 = y * y;
        let inv_d = 1.0 / M::mul_add(gap, gap, y2);
        Complex {
            re: M::mul_add(re_g, gap, y2 * im_g) * inv_d,
            im: y * (M::mul_add(im_g, gap, -re_g) * inv_d),
        }
    } else if x <= 1.5 {
        let shifted = M::mul_add(0.5, y - 5.0, SHIFT);
        let y0 = M::mul_add(2.0, shifted - SHIFT, 5.0);
        let dy = y - y0;
        let index = usize::try_from(
            (shifted.to_bits() & 0x000f_ffff_ffff_ffff).wrapping_sub(ComplexZetaSeries::STRIP_BASE),
        )
        .unwrap_or(0);
        let r2 = M::mul_add(x, x, dy * dy);
        let z0 = usize::from(index == 0);
        let d32 = if r2 <= 0.25 {
            10 + (index >> 2)
        } else if r2 <= 0.64 {
            12 + (index >> 2) + z0
        } else if r2 <= 1.21 {
            14 + (index >> 2) + 2 * z0
        } else if index == 0 {
            24
        } else {
            17 + usize::midpoint(index, 2).min(10)
        };
        let hi = Tables::ZETA_STRIP_HI.get(index).map_or(&[][..], |r| r);
        let [w2_re, w2_im] = M::complex_square([x, dy]);
        let (er, ei, or, oi) = ComplexZetaSeries::strip_sw::<M>(hi, 0, d32, w2_re, w2_im);
        let [re, im] = M::complex_mul_add([x, dy], [or, oi], [er, ei]);
        Complex { re, im }
    } else {
        euler_maclaurin32::<M>(x, y)
    }
}

/// Single-word binary64 Euler-Maclaurin for `Complex<f32>` on $(1.5, 16.5) \times (4, 64)$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn euler_maclaurin32<M: Multiplier>(x: f64, y: f64) -> Complex<f64> {
    let (n, m_terms) = if y <= 8.0 {
        (6_usize, 15_usize)
    } else if y <= 16.0 {
        (9_usize, 11_usize)
    } else if y <= 32.0 {
        (12_usize, 16_usize)
    } else {
        (18_usize, 23_usize)
    };
    let mut pow = [(0.0_f64, 0.0_f64); 19];
    pow[1] = (1.0, 0.0);
    let (mut sum_re, mut sum_im) = (1.0_f64, 0.0_f64);
    let (mut np_re, mut np_im) = (0.0_f64, 0.0_f64);
    for k in 2..=n {
        let (tr, ti) = next_dirichlet32::<M>(k, x, y, &pow);
        if k < n {
            if let Some(slot) = pow.get_mut(k) {
                *slot = (tr, ti);
            }
            sum_re += tr;
            sum_im += ti;
        } else {
            (np_re, np_im) = (tr, ti);
        }
    }
    sum_re = M::mul_add(0.5, np_re, sum_re);
    sum_im = M::mul_add(0.5, np_im, sum_im);
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "n <= 18 converts exactly to f64"
    )]
    let nf = n as f64;
    let inv_n = 1.0 / nf;
    let inv_n2 = inv_n * inv_n;
    let c1_n = Tables::ZETA_EM_C1[0] * inv_n;
    let [mut tr, mut ti] = M::complex_product([c1_n * x, c1_n * y], [np_re, np_im]);
    let (mut em_re, mut em_im) = (tr, ti);
    let y2 = y * y;
    for (idx, &[rho, _]) in Tables::ZETA_EM_RATIOS.iter().take(m_terms - 1).enumerate() {
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "2*idx + 1 <= 45 converts exactly to f64"
        )]
        let x0 = x + (2 * idx + 1) as f64;
        let x1 = x0 + 1.0;
        let scale = rho * inv_n2;
        [tr, ti] = M::complex_product(
            [tr, ti],
            [M::mul_add(x0, x1, -y2) * scale, y * (x0 + x1) * scale],
        );
        em_re += tr;
        em_im += ti;
    }
    let gap = x - 1.0;
    let inv_d = nf / M::mul_add(gap, gap, y2);
    let qr = M::mul_add(np_re, gap, np_im * y) * inv_d;
    let qi = M::mul_add(np_im, gap, -(np_re * y)) * inv_d;
    Complex {
        re: sum_re + em_re + qr,
        im: sum_im + em_im + qi,
    }
}

/// Prime-factored single-word $k^{-x - iy}$ for binary32 Dirichlet and Euler-Maclaurin.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn next_dirichlet32<M: Multiplier>(k: usize, x: f64, y: f64, pow: &[(f64, f64)]) -> (f64, f64) {
    let prime_idx = usize::from(Tables::ZETA_SPF.get(k).copied().unwrap_or(255));
    let factor = usize::from(Tables::ZETA_PRIMES.get(prime_idx).copied().unwrap_or(1));
    if factor < k {
        let left = pow.get(factor).copied().unwrap_or_default();
        #[expect(
            clippy::integer_division,
            reason = "factor divides k exactly by construction of ZETA_SPF"
        )]
        let right = pow.get(k / factor).copied().unwrap_or_default();
        return M::complex_product(left.into(), right.into()).into();
    }
    let [log_hi, _, turns_hi, _] = Tables::ZETA_PRIME_LOGS
        .get(prime_idx)
        .copied()
        .unwrap_or_default();
    let mag = Power::exponential32::<M>(-x * log_hi);
    let (sin_v, cos_v) = Angle::half_turns::<M>(-y * turns_hi).sine_cosine_binary32::<M>();
    (mag * cos_v, mag * sin_v)
}

/// Two-way even/odd single-word Goertzel on $w^{2}$ for binary32.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn goertzel_sw<M: Multiplier>(hi: &[f64], deg: usize, u: f64, y: f64) -> (f64, f64) {
    let (u2_sq, y2_sq) = (u * u, y * y);
    let (u2, q) = (u2_sq - y2_sq, u2_sq + y2_sq);
    let (p2, q2) = (2.0 * u2, q * q);
    let (mut e1, mut e2, mut o1, mut o2) = if deg & 1 == 0 {
        (
            hi.get(deg).copied().unwrap_or(0.0),
            0.0_f64,
            0.0_f64,
            0.0_f64,
        )
    } else {
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64)
    };
    let end = (deg + 1) & !1;
    if let Some(slice) = hi.get(2..end) {
        for &[even, odd] in slice.as_chunks::<2>().0.iter().rev() {
            let ne = M::mul_add(p2, e1, M::mul_add(-q2, e2, even));
            let no = M::mul_add(p2, o1, M::mul_add(-q2, o2, odd));
            (e2, e1, o2, o1) = (e1, ne, o1, no);
        }
    }
    let a0 = hi.first().copied().unwrap_or(0.0);
    let a1 = hi.get(1).copied().unwrap_or(0.0);
    let r_e = M::mul_add(u2, e1, M::mul_add(-q2, e2, a0));
    let r_o = M::mul_add(u2, o1, M::mul_add(-q2, o2, a1));
    (
        M::mul_add(u, M::mul_add(-2.0 * y2_sq, o1, r_o), r_e),
        M::mul_add(2.0 * u, M::mul_add(u, o1, e1), r_o),
    )
}

/// Single-word $e^{\ln_{\text{re}} + i\thinspace\ln_{\text{im}}}\sin(\pi(x + iy)/2)$ for binary32.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn exp_times_sine32<M: Multiplier>(x: f64, y: f64, ln_re: f64, ln_im: f64) -> (f64, f64) {
    let ([(s_re, s_re_low), (sin_im, sin_im_low)], parity, quarter) =
        ComplexZetaSeries::half_sine::<M>(x, y);
    let mag = Power::exponential_sum::<M>(ln_re + (s_re + s_re_low), 0.0);
    let (s_val, c_val) =
        Angle::radians::<M>(ln_im + (sin_im + sin_im_low)).sine_cosine_binary32::<M>();
    let (rot_re, rot_im) = if quarter {
        (-s_val, c_val)
    } else {
        (c_val, s_val)
    };
    (
        f64::from_bits((mag * rot_re).to_bits() ^ parity),
        f64::from_bits((mag * rot_im).to_bits() ^ parity),
    )
}
