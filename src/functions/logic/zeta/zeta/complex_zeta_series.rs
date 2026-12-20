//! Precomputed Taylor-Goertzel and strip Horner paths for binary64 complex $\zeta(z)$.
//!
//! - `core_dw` (`ZETA_CORE_HI` / `ZETA_CORE_LO`): evaluates
//!   $G(z) = (z - 1)\zeta(z)$ on $(-1.5, 16.5) \times (0, 4]$ around 18 integer
//!   centers via 1-way hybrid single/double-word Goertzel, then divides by
//!   $z - 1$ with $y$ factored outside to preserve subnormal imaginary parts.
//! - `strip_dw` (`ZETA_STRIP_HI` / `ZETA_STRIP_LO`): evaluates $\zeta(z)$
//!   directly on $(-1.5, 1.5] \times (4, 64)$ around 30 centers
//!   $z_{j} = i(5 + 2j)$ via $r^{2}$-adaptive 2-way single-word / 1-way
//!   double-word complex Horner with zero pole division.
//! - `lhp_dw` (`ZETA_LHP_HI` / `ZETA_LHP_LO`): evaluates $\ln F(z)$ on
//!   $(-64, -1.5]$ with $y \le 0.35|c|$ around 22 binade centers via 1-way
//!   hybrid Goertzel and multiplies by $\sin(\pi z / 2)$ via `ComplexGamma::sine`.
//!
//! The proof is in `complex_zeta_series.md` and every table and tier bound is
//! certified in `complex_zeta.py`.

use crate::types::Complex;

use super::{
    Angle, Beta, Binary, ComplexGamma, ComplexQuotient, Multiplier, Power, Rounding, SHIFT, Tables,
    Wide,
};

/// $2^{-400}$: subnormal and tiny-pole guard threshold.
const TINY_Y: f64 = f64::from_bits(0x26f0_0000_0000_0000);

/// Precomputed Taylor-Goertzel and strip Horner evaluators for complex $\zeta(z)$.
#[derive(Clone, Copy, Debug)]
pub struct ComplexZetaSeries;

impl ComplexZetaSeries {
    /// Low-bit offset of $c_{0} = -1$ in `ZETA_CORE_HI` ($2^{51} - 1$).
    pub const CORE_BASE: u64 = 0x0007_ffff_ffff_ffff;

    /// Low-bit offset of $y_{0} = 5$ in `ZETA_STRIP_HI` ($2^{51}$).
    pub const STRIP_BASE: u64 = 0x0008_0000_0000_0000;

    /// Row offset of $|x| = 1.5$ (`>> 50`) in `ZETA_LHP_HI` (4 rows per binade).
    pub const LHP_BASE: usize = 0xffe;

    /// Double-word $\zeta(x + iy)$ on $x \in (-1.5, 16.5)$, $0 < y \le 4$ via
    /// 1-way real-coefficient hybrid Goertzel on $G(z) = (z - 1)\zeta(z)$.
    #[expect(
        clippy::inline_always,
        reason = "Fast path stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn core_dw<M: Multiplier>(x: f64, y: f64) -> [(f64, f64); 2] {
        let a = x.two_sum(-1.0);
        if a.0.abs() + y < TINY_Y {
            // Near z = 1: c = 1 (row 2), a_0 = 1 exact, so (G(z) - 1)/(z - 1) = a_1 + a_2*w + O(2^-800).
            let pole = ComplexQuotient::reciprocal(Complex { re: a.0, im: y });
            let a1 = Tables::ZETA_CORE_HI[2][1] + Tables::ZETA_CORE_LO[2][1];
            let a2 = Tables::ZETA_CORE_HI[2][2];
            return [(pole.re + a1, 0.0), (M::mul_add(y, a2, pole.im), 0.0)];
        }
        let shifted = x + SHIFT;
        let u = x - (shifted - SHIFT);
        let index = usize::try_from(
            (shifted.to_bits() & 0x000f_ffff_ffff_ffff).wrapping_sub(Self::CORE_BASE),
        )
        .unwrap_or(0);
        let r2 = M::mul_add(u, u, y * y);
        let (deg, k_dw) = if r2 <= 0.003_906_25 {
            (9_usize, 3_usize)
        } else if r2 <= 0.0625 {
            (12_usize, 4_usize)
        } else if r2 <= 0.25 {
            (15_usize, 5_usize)
        } else if r2 <= 1.2544 {
            (21_usize, 8_usize)
        } else if r2 <= 4.2849 {
            (27_usize, 11_usize)
        } else {
            (37_usize, 18_usize)
        };
        let hi = Tables::ZETA_CORE_HI.get(index).map_or(&[][..], |r| r);
        let lo = Tables::ZETA_CORE_LO.get(index).map_or(&[][..], |r| r);
        let [r_dw, b_dw] = goertzel_dw::<M>(hi, lo, deg, k_dw, u, y);

        // (R + i y B) / (a + i y) = [(R*a + y^2*B) + i y (B*a - R)] / (a^2 + y^2).
        let (inv_denom, y2_dw) = Self::inv_norm_dw::<M>(a, y);
        let ra = dw_mul_raw::<M>(r_dw, a);
        let y2b = dw_mul_raw::<M>(y2_dw, b_dw);
        let (nrh, nre) = ra.0.two_sum(y2b.0);
        let num_re = (nrh, nre + (ra.1 + y2b.1));
        let re = dw_mul_raw::<M>(num_re, inv_denom);

        let ba = dw_mul_raw::<M>(b_dw, a);
        let (nih, nie) = ba.0.two_sum(-r_dw.0);
        let num_im_y = (nih, nie + (ba.1 - r_dw.1));
        let im = if y >= TINY_Y {
            dw_mul_raw::<M>(num_im_y, M::scale_double(y, inv_denom))
        } else {
            let im_over_y = M::double_product_norm(num_im_y.0.two_sum(num_im_y.1), inv_denom);
            (
                Wide::new(im_over_y, 0)
                    .times(Wide::new((y, 0.0), 0))
                    .round(),
                0.0,
            )
        };
        [re, im]
    }

    /// Direct double-word $\zeta(x + iy)$ on $x \in (-1.5, 1.5]$, $4 < y < 64$
    /// via $r^{2}$-adaptive hybrid complex Horner on `ZETA_STRIP_*` (no pole division).
    #[expect(
        clippy::inline_always,
        reason = "Fast path stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn strip_dw<M: Multiplier>(x: f64, y: f64) -> [(f64, f64); 2] {
        let shifted = M::mul_add(0.5, y - 5.0, SHIFT);
        let y0 = M::mul_add(2.0, shifted - SHIFT, 5.0);
        let dy = y - y0;
        let index = usize::try_from(
            (shifted.to_bits() & 0x000f_ffff_ffff_ffff).wrapping_sub(Self::STRIP_BASE),
        )
        .unwrap_or(0);
        let r2 = M::mul_add(x, x, dy * dy);
        let z0 = usize::from(index == 0);
        let (d64, k_dw) = if r2 <= 0.25 {
            (16 + (index >> 2) + 2 * z0, 6 + (index >> 3))
        } else if r2 <= 0.64 {
            (19 + (index >> 2) + 3 * z0, 7 + ((index + 2) >> 2))
        } else if r2 <= 1.21 {
            (22 + (index >> 2) + 5 * z0, 8 + ((index + 2) >> 2))
        } else {
            let step = usize::midpoint(index, 2).min(10);
            let deg = match index {
                0 => 41,
                1 => 30,
                _ => 26 + step,
            };
            (deg, if index == 0 { 12 } else { 10 + step })
        };
        let hi = Tables::ZETA_STRIP_HI.get(index).map_or(&[][..], |r| r);
        let lo = Tables::ZETA_STRIP_LO.get(index).map_or(&[][..], |r| r);

        let [w2_re, w2_im] = M::complex_square([x, dy]);
        let m_dw = (k_dw + 1) >> 1;
        let (er, ei, or, oi) = Self::strip_sw::<M>(hi, m_dw, d64, w2_re, w2_im);
        let [sr, si] = M::complex_mul_add([x, dy], [or, oi], [er, ei]);

        let (mut ar, mut ai) = ((sr, 0.0_f64), (si, 0.0_f64));
        if let (Some(hi_s), Some(lo_s)) = (hi.get(..(4 * m_dw)), lo.get(..(4 * m_dw))) {
            for (&[re_hi, im_hi], &[re_lo, im_lo]) in hi_s
                .as_chunks::<2>()
                .0
                .iter()
                .zip(lo_s.as_chunks::<2>().0.iter())
                .rev()
            {
                let (p1, e1) = M::two_product(ar.0, x);
                let (p2, e2) = M::two_product(ai.0, dy);
                let (rh, re) = p1.two_sum(-p2);
                let rl = (re + (e1 - e2)) + M::mul_add(ar.1, x, -(ai.1 * dy));
                let (q1, f1) = M::two_product(ar.0, dy);
                let (q2, f2) = M::two_product(ai.0, x);
                let (ih, ie) = q1.two_sum(q2);
                let il = (ie + (f1 + f2)) + M::mul_add(ar.1, dy, ai.1 * x);
                let (next_re, err_re) = rh.two_sum(re_hi);
                let (next_im, err_im) = ih.two_sum(im_hi);
                ar = (next_re, err_re + (rl + re_lo));
                ai = (next_im, err_im + (il + im_lo));
            }
        }
        [ar, ai]
    }

    /// Double-word $\zeta(x + iy) = F(z)\sin(\pi z / 2)$ on $x \in (-64, -1.5]$,
    /// $y \ge 2^{-399}$ whenever $y \le 0.35|c|$; returns `None` outside the cone.
    #[expect(
        clippy::inline_always,
        reason = "Fast path stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn lhp_dw<M: Multiplier>(x: f64, y: f64) -> Option<[(f64, f64); 2]> {
        let abs_bits = (-x).to_bits();
        let abs_c = f64::from_bits((abs_bits & 0xfffc_0000_0000_0000) | 0x0002_0000_0000_0000);
        if y > 0.35 * abs_c {
            return None;
        }
        let index = usize::try_from(abs_bits >> 50)
            .unwrap_or(0)
            .wrapping_sub(Self::LHP_BASE);
        let u = x + abs_c;
        let (deg, k_dw) = if y <= 0.05 * abs_c {
            (18_usize, 5_usize)
        } else if y <= 0.15 * abs_c {
            (23_usize, 6_usize)
        } else if y <= 0.25 * abs_c {
            (30_usize, 8_usize)
        } else {
            (38_usize, 10_usize)
        };
        let hi = Tables::ZETA_LHP_HI.get(index).map_or(&[][..], |r| r);
        let lo = Tables::ZETA_LHP_LO.get(index).map_or(&[][..], |r| r);
        let [lnf_re, b_dw] = goertzel_dw::<M>(hi, lo, deg, k_dw, u, y);
        let lnf_im = M::scale_double(y, b_dw);
        Some(Self::exp_times_sine_dw::<M>(x, y, lnf_re, lnf_im))
    }

    /// Double-word $e^{\ln_{\text{re}} + i\thinspace\ln_{\text{im}}}\sin(\pi(x + iy)/2)$ with
    /// exact quarter-turn rotation at negative even integers and parity sign.
    #[expect(
        clippy::inline_always,
        reason = "Fast path stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn exp_times_sine_dw<M: Multiplier>(
        x: f64,
        y: f64,
        ln_re: (f64, f64),
        ln_im: (f64, f64),
    ) -> [(f64, f64); 2] {
        let ([s_re, sin_im], parity, quarter) = Self::half_sine::<M>(x, y);
        let (rh, re_err) = f64::double_sum(ln_re, s_re);
        let (tot_re, tot_re_low) = rh.two_sum(re_err);
        let (ih, ie_err) = f64::double_sum(ln_im, sin_im);
        let (tot_im, tot_im_low) = ih.two_sum(ie_err);
        let mag = Power::reduce_sum::<M>(tot_re, tot_re_low).pair();
        let [(sh, sl), (ch, cl)] = Angle::radians::<M>(tot_im).sine_cosine::<M>();
        let cos_dw = ch.two_sum(M::mul_add(-sh, tot_im_low, cl));
        let sin_dw = sh.two_sum(M::mul_add(ch, tot_im_low, sl));
        let (rot_re, rot_im) = if quarter {
            ((-sin_dw.0, -sin_dw.1), cos_dw)
        } else {
            (cos_dw, sin_dw)
        };
        let res_re = M::double_product_norm(mag, rot_re);
        let res_im = M::double_product_norm(mag, rot_im);
        [
            (
                f64::from_bits(res_re.0.to_bits() ^ parity),
                f64::from_bits(res_re.1.to_bits() ^ parity),
            ),
            (
                f64::from_bits(res_im.0.to_bits() ^ parity),
                f64::from_bits(res_im.1.to_bits() ^ parity),
            ),
        ]
    }

    /// Log-sine reduction $\ln\sin(\pi(x + iy)/2)$ modulo exact quarter turns,
    /// returning `([re, im], parity_sign_bit, quarter_turn)`.
    #[expect(
        clippy::inline_always,
        reason = "Fast path stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn half_sine<M: Multiplier>(x: f64, y: f64) -> ([(f64, f64); 2], u64, bool) {
        let half_x = 0.5 * x;
        let k = Rounding::round(half_x);
        let g = half_x - k;
        let ([s_re, s_im], s_parity) = ComplexGamma::sine::<M, false>((g, 0.0), (0.5 * y, 0.0));
        let parity = Beta::parity(k) ^ s_parity;
        let quarter = g == 0.0;
        let sin_im = if quarter || g.abs().to_bits() == 0.5_f64.to_bits() {
            (0.0, 0.0)
        } else {
            s_im
        };
        ([s_re, sin_im], parity, quarter)
    }

    /// Double-word `(1 / (a^2 + y^2), y^2)` for $|a| + y \ge 2^{-400}$.
    #[expect(
        clippy::inline_always,
        reason = "Fast path stays inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn inv_norm_dw<M: Multiplier>(a: (f64, f64), y: f64) -> ((f64, f64), (f64, f64)) {
        let a2 = dw_mul_raw::<M>(a, a);
        let y2 = M::two_product(y, y);
        let (dh, dl) = f64::double_sum(a2, y2);
        let (inv_h, inv_l) = M::double_reciprocal(dh.fast_two_sum(dl));
        (inv_h.fast_two_sum(inv_l), y2)
    }

    /// Two-way even/odd single-word complex Horner on $w^{2}$ for degrees `2*m_lo..=deg`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn strip_sw<M: Multiplier>(
        hi: &[f64],
        m_lo: usize,
        deg: usize,
        w2_re: f64,
        w2_im: f64,
    ) -> (f64, f64, f64, f64) {
        let (mut er, mut ei, mut or, mut oi) = if deg & 1 == 0 && (deg >> 1) >= m_lo {
            (
                hi.get(2 * deg).copied().unwrap_or(0.0),
                hi.get(2 * deg + 1).copied().unwrap_or(0.0),
                0.0_f64,
                0.0_f64,
            )
        } else {
            (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64)
        };
        let m_end = (deg + 1) >> 1;
        if let Some(slice) = hi.get((4 * m_lo)..(4 * m_end)) {
            for &[c0, c1, c2, c3] in slice.as_chunks::<4>().0.iter().rev() {
                [er, ei] = M::complex_mul_add([er, ei], [w2_re, w2_im], [c0, c1]);
                [or, oi] = M::complex_mul_add([or, oi], [w2_re, w2_im], [c2, c3]);
            }
        }
        (er, ei, or, oi)
    }
}

/// One-way hybrid Goertzel on $w = u + iy$ for $\sum_{k=0}^{D} a_{k} w^{k} = R + iyB$:
/// single-word down to `k_dw`, then unnormalized double-word with exact `p = 2u`.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn goertzel_dw<M: Multiplier>(
    hi: &[f64],
    lo: &[f64],
    deg: usize,
    k_dw: usize,
    u: f64,
    y: f64,
) -> [(f64, f64); 2] {
    let (qh, ql) = M::sum_of_squares(u, y);
    let q = qh.fast_two_sum(ql);
    let p = 2.0 * u;

    let (mut s1, mut s2) = (0.0_f64, 0.0_f64);
    if let Some(sw) = hi.get(k_dw..=deg) {
        for &coeff in sw.iter().rev() {
            let next = M::mul_add(p, s1, M::mul_add(-q.0, s2, coeff));
            (s2, s1) = (s1, next);
        }
    }

    let (mut b1, mut b2) = ((s1, 0.0_f64), (s2, 0.0_f64));
    let lo_end = k_dw.min(lo.len());
    if let Some(hi_only) = hi.get(lo_end..k_dw) {
        for &a_hi in hi_only.iter().rev() {
            let next = goertzel_step::<M>(a_hi, 0.0, p, q, b1, b2);
            (b2, b1) = (b1, next);
        }
    }
    if let (Some(hi_s), Some(lo_s)) = (hi.get(1..lo_end), lo.get(1..lo_end)) {
        for (&a_hi, &a_lo) in hi_s.iter().zip(lo_s).rev() {
            let next = goertzel_step::<M>(a_hi, a_lo, p, q, b1, b2);
            (b2, b1) = (b1, next);
        }
    }
    let a0_hi = hi.first().copied().unwrap_or(0.0);
    let a0_lo = lo.first().copied().unwrap_or(0.0);
    let r_raw = goertzel_step::<M>(a0_hi, a0_lo, u, q, b1, b2);
    [r_raw.0.two_sum(r_raw.1), b1.0.two_sum(b1.1)]
}

/// Single double-word 1-way Goertzel step `a_k + c*b1 - q*b2` (exact single-word `c`),
/// kept out of closures so LLVM inlines hardware FMA instructions unconditionally.
#[expect(
    clippy::inline_always,
    reason = "Must inline into FMA-enabled dispatcher to avoid outlined libm fma calls"
)]
#[inline(always)]
fn goertzel_step<M: Multiplier>(
    a_hi: f64,
    a_lo: f64,
    c: f64,
    q: (f64, f64),
    b1: (f64, f64),
    b2: (f64, f64),
) -> (f64, f64) {
    let (qb_h, qb_e) = M::two_product(q.0, b2.0);
    let qb_l = M::mul_add(q.0, b2.1, M::mul_add(q.1, b2.0, qb_e));
    let (ah, ae) = a_hi.two_sum(-qb_h);
    let (cb_h, cb_l) = M::scale_double(c, b1);
    let (sh, se) = ah.two_sum(cb_h);
    (sh, (ae + se) + ((a_lo - qb_l) + cb_l))
}

/// Unnormalized double-word product `(a.0 * b.0, err + a.0*b.1 + a.1*b.0)`.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn dw_mul_raw<M: Multiplier>((a, al): (f64, f64), (b, bl): (f64, f64)) -> (f64, f64) {
    let (p, err) = M::two_product(a, b);
    (p, M::mul_add(a, bl, M::mul_add(al, b, err)))
}
