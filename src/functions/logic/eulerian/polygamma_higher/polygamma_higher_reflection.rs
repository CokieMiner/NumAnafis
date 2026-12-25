//! Negative-argument reflection for real higher-order polygamma ($3 \le n \le 155$),
//! separating the fast tabulated path ($3 \le n \le 35$, `POLYGAMMA_HIGHER_COTANGENT`)
//! from the `Wide` cold recurrence ($3 \le n \le 155$) and delegating even-order
//! root cancellation to `Polygamma::root_reflection`.
//!
//! The proofs are in `polygamma_higher_reflection.md`.

use super::{Angle, Beta, Binary, HigherPolygamma, Kernel, Multiplier, Polygamma, Tables, Wide};

/// Fast-path order limit (`polygamma_higher.py`).
const FAST_ORDER: u64 = 35;

/// Cold higher-order reflection $\psi^{(n)}(x) = -|\psi^{(n)}(1 - x)| + T_{n}(g)$
/// for $3 \le n \le 155$ and $-2^{52} < x < -1/4$, dispatched out of line via
/// `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
pub struct ReflectionCompleteHigher;

impl Kernel for ReflectionCompleteHigher {
    type First = f64;
    type Second = f64;
    type Third = u64;
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, g: f64, order: u64) -> f64 {
        let (y, y_low) = 1.0_f64.two_sum(-x);
        let ref_neg = HigherPolygamma::positive_wide::<M>(y, y_low, order).negated();
        let trig_mag = cotangent_wide::<M>(g.abs(), order);
        let trig = if order & 1 == 0 && g > 0.0 {
            trig_mag.negated()
        } else {
            trig_mag
        };
        let total = trig.plus(ref_neg);
        if g < 0.0
            && g > -0.5
            && order & 1 == 0
            && order <= FAST_ORDER
            && total.exponent() + 4 <= trig.exponent().max(ref_neg.exponent())
        {
            return Polygamma::root_reflection(x, g, order);
        }
        total.round()
    }
}

impl HigherPolygamma {
    /// $\psi^{(n)}(x) = (-1)^n\psi^{(n)}(1 - x) + T_{n}(g)$ for $3 \le n \le 35$,
    /// $-2^{51} < x < -1/4$, $|g| \ge 2^{-24}$, and $1 - x < 64$.
    #[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
    #[inline(always)]
    pub fn reflection_fast<M: Multiplier>(x: f64, g: f64, order: u64) -> f64 {
        let (y, y_low) = 1.0_f64.two_sum(-x);
        let (pos_h, pos_l) = Self::positive_fast::<M>(y, y_low, y, order);
        let g_abs = g.abs();
        if order & 1 == 0 && g_abs.to_bits() == 0x3fe0_0000_0000_0000 {
            return -(pos_h.abs() + if pos_h < 0.0 { -pos_l } else { pos_l });
        }
        let (ref_h, ref_l) = (-pos_h.abs(), if pos_h < 0.0 { pos_l } else { -pos_l });
        let [sin_pair, cos_pair] = Angle::half_turns::<M>(g_abs).sine_cosine_double::<M>();
        let trig_mag = cotangent_fast::<M>(g_abs, sin_pair, cos_pair, order);
        let (trig_h, trig_l) = if order & 1 == 0 && g > 0.0 {
            (-trig_mag.0, -trig_mag.1)
        } else {
            trig_mag
        };
        let (sum, err) = trig_h.two_sum(ref_h);
        if order & 1 == 0 && sum.abs() <= 0.75 * trig_h.abs().max(ref_h.abs()) {
            return ReflectionCompleteHigher::evaluate_cold(x, g, order);
        }
        sum + (err + (trig_l + ref_l))
    }

    /// Single-word $|T_{n}(|g|)|$ for `f32` ($3 \le n \le 35$, $|g| \in [2^{-14}, 1/2]$).
    #[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
    #[inline(always)]
    pub fn cotangent_fast32<M: Multiplier>(g_abs: f64, order: u64) -> f64 {
        let d = usize::try_from(order - 3).unwrap_or(0);
        let q_idx = d >> 1;
        let offset = 3 * d + q_idx * ((q_idx + (d & 1)).wrapping_sub(1));
        let count = usize::try_from(((order + 1) >> 1) + 1).unwrap_or(0);
        let slice = Tables::POLYGAMMA_HIGHER_COTANGENT
            .get(offset..offset + count)
            .unwrap_or(&[]);
        let (sin_val, cos_val) = Angle::half_turns::<M>(g_abs).sine_cosine_binary32::<M>();
        let (fh, fl) = Self::factorial_exact(order);
        let fac = fh + fl;
        let reverse = g_abs > 0.25;
        let inv_sc = 1.0 / (sin_val * cos_val);
        let cot = if reverse {
            cos_val / sin_val
        } else {
            (cos_val * cos_val) * inv_sc
        };
        let base = if reverse {
            cot
        } else {
            (sin_val * sin_val) * inv_sc
        };
        let w = base * base;
        let w2 = w * w;
        let (mut hi, mut lo) = (0.0_f64, 0.0_f64);
        let mut poly = if reverse {
            let (rem, pairs) = slice.as_rchunks::<2>();
            for &[[b0, b1], [a0, a1]] in pairs.iter().rev() {
                hi = M::mul_add(hi, w2, a0 + a1);
                lo = M::mul_add(lo, w2, b0 + b1);
            }
            let p = M::mul_add(hi, w, lo);
            if let &[[r0, r1]] = rem {
                M::mul_add(p, w, r0 + r1)
            } else {
                p
            }
        } else {
            let (pairs, rem) = slice.as_chunks::<2>();
            for &[[a0, a1], [b0, b1]] in pairs {
                hi = M::mul_add(hi, w2, a0 + a1);
                lo = M::mul_add(lo, w2, b0 + b1);
            }
            let p = M::mul_add(hi, w, lo);
            if let &[[r0, r1]] = rem {
                M::mul_add(p, w, r0 + r1)
            } else {
                p
            }
        };
        if reverse {
            if order & 1 == 0 {
                poly *= cot;
            }
            let [tp_hi, tp_lo] = Tables::POLYGAMMA_HIGHER_POWERS
                .get(d)
                .copied()
                .unwrap_or_default();
            let two_neg_s = f64::from_bits((1022 - order) << 52);
            fac * (((tp_hi + tp_lo) * two_neg_s) * poly)
        } else {
            let pi_cot = (Tables::PI[0] + Tables::PI[1]) * cot;
            fac * (Self::pow6_single::<M>(pi_cot, Self::pow_bits(order + 1)) * poly)
        }
    }
}

/// $|T_{n}(|g|)|$ in double words for $3 \le n \le 35$ and $|g| \in [2^{-24}, 1/2]$,
/// using 2-way parallel Horner and one hardware division across both subdomains.
#[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
#[inline(always)]
fn cotangent_fast<M: Multiplier>(
    g_abs: f64,
    sin_pair: (f64, f64),
    cos_pair: (f64, f64),
    order: u64,
) -> (f64, f64) {
    let d = usize::try_from(order - 3).unwrap_or(0);
    let q_idx = d >> 1;
    let offset = 3 * d + q_idx * ((q_idx + (d & 1)).wrapping_sub(1));
    let count = usize::try_from(((order + 1) >> 1) + 1).unwrap_or(0);
    let slice = Tables::POLYGAMMA_HIGHER_COTANGENT
        .get(offset..offset + count)
        .unwrap_or(&[]);
    let fac = HigherPolygamma::factorial_exact(order);
    if g_abs <= 0.25 {
        let sc_prod = M::double_product_norm(sin_pair, cos_pair);
        let inv_est = 1.0 / sc_prod.0;
        let rem = M::exact_mul_add(-inv_est, sc_prod.0, 1.0);
        let inv_sc = (inv_est, M::mul_add(-inv_est, sc_prod.1, rem) * inv_est);
        let sin_sq = M::double_product_norm(sin_pair, sin_pair);
        let cos_sq = M::double_product_norm(cos_pair, cos_pair);
        let tan = M::double_product_norm(sin_sq, inv_sc);
        let cot = M::double_product_norm(cos_sq, inv_sc);
        let w = M::double_product_norm(tan, tan);
        let poly = cotangent_poly::<M>(slice, w, false);
        let pi_cot = M::double_product_norm(Tables::PI.into(), cot);
        let base_pow =
            HigherPolygamma::pow6_norm::<M>(pi_cot, HigherPolygamma::pow_bits(order + 1));
        M::double_product_norm(fac, M::double_product_norm(base_pow, poly))
    } else {
        let inv_sin_est = 1.0 / sin_pair.0;
        let rem = M::exact_mul_add(-inv_sin_est, sin_pair.0, 1.0);
        let inv_sin = (
            inv_sin_est,
            M::mul_add(-inv_sin_est, sin_pair.1, rem) * inv_sin_est,
        );
        let cot = M::double_product_norm(cos_pair, inv_sin);
        let w = M::double_product_norm(cot, cot);
        let mut poly = cotangent_poly::<M>(slice, w, true);
        if order & 1 == 0 {
            poly = M::double_product_norm(poly, cot);
        }
        let [tp_hi, tp_lo] = Tables::POLYGAMMA_HIGHER_POWERS
            .get(d)
            .copied()
            .unwrap_or_default();
        let two_neg_s = f64::from_bits((1022 - order) << 52);
        let pi_pow = (tp_hi * two_neg_s, tp_lo * two_neg_s);
        M::double_product_norm(fac, M::double_product_norm(pi_pow, poly))
    }
}

/// 2-way parallel double-word Horner evaluation of a `POLYGAMMA_HIGHER_COTANGENT`
/// slice in ascending (`reverse == false`, $\tan^2$) or descending
/// (`reverse == true`, $\cot^2$) order.
#[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
#[inline(always)]
fn cotangent_poly<M: Multiplier>(slice: &[[f64; 2]], w: (f64, f64), reverse: bool) -> (f64, f64) {
    let w2 = M::double_product_norm(w, w);
    let (mut hi, mut lo) = ((0.0_f64, 0.0_f64), (0.0_f64, 0.0_f64));
    let rem = if reverse {
        let (rem, pairs) = slice.as_rchunks::<2>();
        for &[[b0, b1], [a0, a1]] in pairs.iter().rev() {
            let pa = M::double_product_norm(hi, w2);
            let (sa, ea) = pa.0.two_sum(a0);
            hi = sa.fast_two_sum(ea + (pa.1 + a1));
            let pb = M::double_product_norm(lo, w2);
            let (sb, eb) = pb.0.two_sum(b0);
            lo = sb.fast_two_sum(eb + (pb.1 + b1));
        }
        rem
    } else {
        let (pairs, rem) = slice.as_chunks::<2>();
        for &[[a0, a1], [b0, b1]] in pairs {
            let pa = M::double_product_norm(hi, w2);
            let (sa, ea) = pa.0.two_sum(a0);
            hi = sa.fast_two_sum(ea + (pa.1 + a1));
            let pb = M::double_product_norm(lo, w2);
            let (sb, eb) = pb.0.two_sum(b0);
            lo = sb.fast_two_sum(eb + (pb.1 + b1));
        }
        rem
    };
    let hw = M::double_product_norm(hi, w);
    let (sh, eh) = hw.0.two_sum(lo.0);
    let mut poly = sh.fast_two_sum(eh + (hw.1 + lo.1));
    if let &[[r0, r1]] = rem {
        let pr = M::double_product_norm(poly, w);
        let (sr, er) = pr.0.two_sum(r0);
        poly = sr.fast_two_sum(er + (pr.1 + r1));
    }
    poly
}

/// $|T_{n}(|g|)|$ in `Wide` for $3 \le n \le 155$ and $0 < |g| \le 1/2$, using
/// 106-bit `Beta::sin_cos_pi_wide` so $(\sin\pi|g|)^{-(n + 1)}$ retains
/// $> 95$ bits.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn cotangent_wide<M: Multiplier>(g_abs: f64, order: u64) -> Wide {
    let [sin_wide, cos_wide] = Beta::sin_cos_pi_wide::<M>(g_abs, 0.0);
    let mut coeffs = [(0.0_f64, 0.0_f64); 79];
    let count = usize::try_from(((order + 1) >> 1) + 1).unwrap_or(0);
    if order <= FAST_ORDER {
        let d = usize::try_from(order - 3).unwrap_or(0);
        let q_idx = d >> 1;
        let offset = 3 * d + q_idx * ((q_idx + (d & 1)).wrapping_sub(1));
        if let Some(src) = Tables::POLYGAMMA_HIGHER_COTANGENT.get(offset..offset + count) {
            for (slot, &pair) in coeffs.iter_mut().zip(src) {
                *slot = pair.into();
            }
        }
    } else {
        build_cotangent_coeffs::<M>(&mut coeffs, order);
    }
    let pi_wide = Wide::new(Tables::PI.into(), 0);
    if g_abs <= 0.25 {
        let tan_pair = sin_wide.over::<M>(cos_wide).pair(0);
        let tan_sq = M::double_product_norm(tan_pair, tan_pair);
        let mut poly = (0.0_f64, 0.0_f64);
        for &coeff in coeffs.iter().take(count) {
            let prod = M::double_product_norm(poly, tan_sq);
            let (s_h, s_e) = prod.0.two_sum(coeff.0);
            poly = s_h.fast_two_sum(s_e + (prod.1 + coeff.1));
        }
        let pi_cot = pi_wide.times::<M>(cos_wide).over::<M>(sin_wide);
        HigherPolygamma::factorial_wide::<M>(order)
            .times::<M>(pi_cot.power::<M>(order + 1))
            .times::<M>(Wide::new(poly, 0))
    } else {
        let ratio_wide = cos_wide.over::<M>(sin_wide);
        let ratio_pair = ratio_wide.pair(0);
        let ratio_sq = M::double_product_norm(ratio_pair, ratio_pair);
        let mut poly = (0.0_f64, 0.0_f64);
        for &coeff in coeffs.iter().take(count).rev() {
            let prod = M::double_product_norm(poly, ratio_sq);
            let (s_h, s_e) = prod.0.two_sum(coeff.0);
            poly = s_h.fast_two_sum(s_e + (prod.1 + coeff.1));
        }
        let mut out = HigherPolygamma::factorial_wide::<M>(order)
            .times::<M>(pi_wide.power::<M>(order + 1))
            .times::<M>(Wide::new(poly, 0));
        if order & 1 == 0 {
            out = out.times::<M>(ratio_wide);
        }
        out
    }
}

/// In-place nonnegative double-word recurrence for $a_{n, 0..m}$ up to $n = 155$.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn build_cotangent_coeffs<M: Multiplier>(coeffs: &mut [(f64, f64); 79], target: u64) {
    coeffs[0] = (1.0, 0.0);
    coeffs[1] = (1.0, 0.0);
    for n in 1..target {
        let step_f = f64::from(u32::try_from(n + 1).unwrap_or(1));
        let inv_step = M::double_reciprocal((step_f, 0.0));
        let m = usize::try_from((n + 1) >> 1).unwrap_or(0);
        if n & 1 != 0 {
            for k in 0..=m {
                let kf = f64::from(u32::try_from(k).unwrap_or(0));
                let hi_c = coeffs.get(k + 1).copied().unwrap_or((0.0, 0.0));
                let lo_c = coeffs.get(k).copied().unwrap_or((0.0, 0.0));
                let t1 = M::scale_double(M::mul_add(2.0, kf, 2.0), hi_c);
                let t2 = M::scale_double(2.0 * kf, lo_c);
                let (s_h, s_e) = t1.0.two_sum(t2.0);
                if let Some(slot) = coeffs.get_mut(k) {
                    *slot = M::double_product_norm((s_h, s_e + (t1.1 + t2.1)), inv_step);
                }
            }
            if let Some(slot) = coeffs.get_mut(m + 1) {
                *slot = (0.0, 0.0);
            }
        } else {
            for k in (0..=m + 1).rev() {
                let kf = f64::from(u32::try_from(k).unwrap_or(0));
                let hi_c = if k <= m {
                    coeffs.get(k).copied().unwrap_or((0.0, 0.0))
                } else {
                    (0.0, 0.0)
                };
                let lo_c = if k >= 1 {
                    coeffs.get(k - 1).copied().unwrap_or((0.0, 0.0))
                } else {
                    (0.0, 0.0)
                };
                let t1 = M::scale_double(M::mul_add(2.0, kf, 1.0), hi_c);
                let t2 = M::scale_double(M::mul_add(2.0, kf, -1.0), lo_c);
                let (s_h, s_e) = t1.0.two_sum(t2.0);
                if let Some(slot) = coeffs.get_mut(k) {
                    *slot = M::double_product_norm((s_h, s_e + (t1.1 + t2.1)), inv_step);
                }
            }
        }
    }
}
