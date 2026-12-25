//! The polygamma functions $\psi^{(n)}(x)$ of real operands for integer orders
//! $n \ge 3$: $\psi^{(n)}(x) = (-1)^{n + 1}n!\thinspace\zeta(n + 1, x)$ for
//! $x > 0$ and DLMF 5.15.6 below.
//!
//! For $3 \le n \le 35$, `POLYGAMMA_HIGHER_FACTORIALS` holds $n!$ as an exact
//! unscaled double word and `POLYGAMMA_HIGHER_EM` holds the Euler–Maclaurin
//! cutoffs, early Hurwitz truncation ratios, single-word shift ratios, and
//! polynomial coefficients. On $[1/2, 64)$ the fast path batch-inverts up to 13
//! double-word head shifts and 21 single-word tail shifts with one hardware
//! division, truncating early when the Hurwitz tail falls below $2^{-64}$ and
//! evaluating `POLYGAMMA_HIGHER_EM` otherwise; $[-1/4, 1/2)$ shifts once with
//! `scale_ref = |x|`; and $x < -1/4$ evaluates `POLYGAMMA_HIGHER_COTANGENT` by
//! 2-way parallel Horner across $3 \le n \le 35$, delegating to
//! `Polygamma::root_reflection` when even-order reflection terms cancel near a
//! negative zero. `f32` runs a 4-wide single-word binary64 fast path and narrows
//! once. The proof is in `polygamma_higher.md`, certified by
//! `polygamma_higher.py`.

use super::{Binary, CompleteHigherPolygamma, Kernel, Multiplier, SHIFT, Tables};

/// Fast-path order and domain bounds (`polygamma_higher.py`).
const FAST_ORDER: u64 = 35;
const FAST_LIMIT: f64 = 64.0;
const NEGATIVE: f64 = -0.25;
const NEAR: f64 = f64::from_bits(0x3e70_0000_0000_0000);
const NEAR32: f64 = f64::from_bits(0x3f10_0000_0000_0000);
const HALVES: f64 = f64::from_bits(0xc320_0000_0000_0000);

/// Binary32 $\psi^{(n)}(x)$ for $n \ge 3$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
pub struct Binary32HigherPolygamma;

impl Kernel for Binary32HigherPolygamma {
    type First = f32;
    type Second = u64;
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "The binary64 kernel reuses the selected multiplier and narrows to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, order: u64, (): ()) -> f32 {
        let wide = f64::from(x);
        if order <= FAST_ORDER
            && let Some(val) = fast_real32::<M>(wide, order)
        {
            return val;
        }
        Binary64HigherPolygamma::evaluate(wide, order, ()) as f32
    }
}

/// Binary64 $\psi^{(n)}(x)$ for $n \ge 3$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
pub struct Binary64HigherPolygamma;

impl Kernel for Binary64HigherPolygamma {
    type First = f64;
    type Second = u64;
    type Third = ();
    type Output = f64;

    #[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, order: u64, (): ()) -> f64 {
        if order <= FAST_ORDER {
            if (0.5..FAST_LIMIT).contains(&x) {
                let (high, low) = HigherPolygamma::positive_fast::<M>(x, 0.0, x, order);
                return high + low;
            }
            if (NEGATIVE..0.5).contains(&x) && x.abs() >= NEAR {
                return shifted_fast::<M>(x, order);
            }
            if x > HALVES && x < NEGATIVE {
                let fraction = x - ((x + SHIFT) - SHIFT);
                let reflected = 1.0 - x;
                if fraction.abs() >= NEAR && reflected < FAST_LIMIT {
                    return HigherPolygamma::reflection_fast::<M>(x, fraction, order);
                }
            }
        }
        CompleteHigherPolygamma::evaluate_cold(x, order, ())
    }
}

/// Shared fast and cold building blocks of the higher-order polygamma kernels.
#[derive(Clone, Copy, Debug)]
pub struct HigherPolygamma;

impl HigherPolygamma {
    /// $\psi^{(n)}(x + x_{l})$ for $3 \le n \le 35$ and $1/2 \le x < 65$ as a
    /// signed normalized double word, with hybrid double/single-word Montgomery
    /// batch inversion, 4-wide tail powers, and early Hurwitz tail truncation.
    #[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
    #[inline(always)]
    pub fn positive_fast<M: Multiplier>(
        x: f64,
        x_low: f64,
        scale_ref: f64,
        order: u64,
    ) -> (f64, f64) {
        let index = usize::try_from(order.wrapping_sub(3)).unwrap_or(0);
        let [target, _, trunc64, _, single64, coefficients @ ..] = Tables::POLYGAMMA_HIGHER_EM
            .get(index)
            .copied()
            .unwrap_or([0.0; 23]);
        let trunc_lim = scale_ref * trunc64;
        if x >= trunc_lim {
            return (0.0, 0.0);
        }
        let single_lim = scale_ref * single64;
        let stop = target.min(trunc_lim);
        let n_float = f64::from(u32::try_from(order).unwrap_or(0));
        let fac = Self::factorial_exact(order - 1);
        let total = if x >= target {
            if x >= single_lim {
                let inv_a = 1.0 / (x + x_low);
                let tail = Self::pow6_single::<M>(inv_a, Self::pow_bits(order))
                    * em11_single::<M>(inv_a, n_float, &coefficients);
                (tail, 0.0)
            } else {
                let inv = 1.0 / x;
                let inv_low = M::mul_add(-inv, x_low, M::exact_mul_add(-inv, x, 1.0)) * inv;
                let bracket = em15_fast::<M>((inv, inv_low), n_float, &coefficients);
                let factor = Self::pow6_norm::<M>((inv, inv_low), Self::pow_bits(order));
                M::double_product_norm(factor, bracket)
            }
        } else {
            batch_real_shifts::<M>(
                (x, x_low),
                (target, stop, single_lim),
                order,
                n_float,
                &coefficients,
            )
        };
        let prod = M::double_product_norm(total, fac);
        if order & 1 != 0 {
            prod
        } else {
            (-prod.0, -prod.1)
        }
    }

    /// Exact unscaled double word $(F_{h}, F_{l})$ of $k!$ for $2 \le k \le 35$.
    #[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
    #[inline(always)]
    pub fn factorial_exact(k: u64) -> (f64, f64) {
        let index = usize::try_from(k.wrapping_sub(2)).unwrap_or(0);
        Tables::POLYGAMMA_HIGHER_FACTORIALS
            .get(index)
            .copied()
            .unwrap_or_default()
            .into()
    }

    /// Exact binary64 0/1 masks of bits $0..6$ of `power` ($3 \le \text{power} \le 36$).
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Exponents on the fast path lie in 3..=36"
    )]
    #[inline(always)]
    pub fn pow_bits(power: u64) -> [f64; 6] {
        let p = power as u32;
        [
            f64::from(p & 1),
            f64::from((p >> 1) & 1),
            f64::from((p >> 2) & 1),
            f64::from((p >> 3) & 1),
            f64::from((p >> 4) & 1),
            f64::from((p >> 5) & 1),
        ]
    }

    /// Branchless single-word $b^{p}$ for $3 \le p \le 36$ via 6-bit tree reduction.
    #[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
    #[inline(always)]
    pub fn pow6_single<M: Multiplier>(b: f64, [b0, b1, b2, b3, b4, b5]: [f64; 6]) -> f64 {
        let s1 = b * b;
        let s2 = s1 * s1;
        let s3 = s2 * s2;
        let s4 = s3 * s3;
        let s5 = s4 * s4;
        let f0 = M::mul_add(b0, b, 1.0 - b0);
        let f1 = M::mul_add(b1, s1, 1.0 - b1);
        let f2 = M::mul_add(b2, s2, 1.0 - b2);
        let f3 = M::mul_add(b3, s3, 1.0 - b3);
        let f4 = M::mul_add(b4, s4, 1.0 - b4);
        let f5 = M::mul_add(b5, s5, 1.0 - b5);
        (f0 * f1) * ((f2 * f3) * (f4 * f5))
    }

    /// Branchless double-word $(b_{h} + b_{l})^{p}$ for $3 \le p \le 36$ via 6-bit
    /// tree reduction.
    #[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
    #[inline(always)]
    pub fn pow6_norm<M: Multiplier>(
        b: (f64, f64),
        [b0, b1, b2, b3, b4, b5]: [f64; 6],
    ) -> (f64, f64) {
        let s1 = M::double_product_norm(b, b);
        let s2 = M::double_product_norm(s1, s1);
        let s3 = M::double_product_norm(s2, s2);
        let s4 = M::double_product_norm(s3, s3);
        let s5 = M::double_product_norm(s4, s4);
        let f0 = (M::mul_add(b0, b.0, 1.0 - b0), b0 * b.1);
        let f1 = (M::mul_add(b1, s1.0, 1.0 - b1), b1 * s1.1);
        let f2 = (M::mul_add(b2, s2.0, 1.0 - b2), b2 * s2.1);
        let f3 = (M::mul_add(b3, s3.0, 1.0 - b3), b3 * s3.1);
        let f4 = (M::mul_add(b4, s4.0, 1.0 - b4), b4 * s4.1);
        let f5 = (M::mul_add(b5, s5.0, 1.0 - b5), b5 * s5.1);
        let p01 = M::double_product_norm(f0, f1);
        let p23 = M::double_product_norm(f2, f3);
        let p45 = M::double_product_norm(f4, f5);
        M::double_product_norm(p01, M::double_product_norm(p23, p45))
    }
}

/// Single-word binary64 fast path across $(-63, 64)$ for `f32` ($3 \le n \le 35$).
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::inline_always,
    reason = "Single-word binary64 evaluation narrows once to binary32"
)]
#[inline(always)]
fn fast_real32<M: Multiplier>(x: f64, order: u64) -> Option<f32> {
    let val = if (0.5..FAST_LIMIT).contains(&x) {
        positive_fast32::<M>(x, x, order)
    } else if (NEGATIVE..0.5).contains(&x) && x.abs() >= NEAR32 {
        let ax = x.abs();
        let reg = positive_fast32::<M>(1.0 + x, ax, order);
        let (fh, fl) = HigherPolygamma::factorial_exact(order);
        let mut pole =
            HigherPolygamma::pow6_single::<M>(1.0 / ax, HigherPolygamma::pow_bits(order + 1))
                * (fh + fl);
        if x > 0.0 && order & 1 == 0 {
            pole = -pole;
        }
        pole + reg
    } else if (-63.0..NEGATIVE).contains(&x) {
        let g = x - ((x + SHIFT) - SHIFT);
        if g.abs() < NEAR32 {
            return None;
        }
        let y = 1.0 - x;
        let ref_neg = -positive_fast32::<M>(y, y, order).abs();
        let g_abs = g.abs();
        if order & 1 == 0 && g_abs.to_bits() == 0x3fe0_0000_0000_0000 {
            ref_neg
        } else {
            let trig_mag = HigherPolygamma::cotangent_fast32::<M>(g_abs, order);
            let trig = if order & 1 == 0 && g > 0.0 {
                -trig_mag
            } else {
                trig_mag
            };
            let diff = trig + ref_neg;
            if order & 1 == 0 && diff.abs() <= 0.25 * trig.abs().max(ref_neg.abs()) {
                return None;
            }
            diff
        }
    } else {
        return None;
    };
    (val.abs() < 3.0e38).then_some(val as f32)
}

/// Single-word $\psi^{(n)}(x)$ for $3 \le n \le 35$ and $1/2 \le x < 64$ using
/// 4-wide Montgomery batch inversion, early Hurwitz truncation, and 2-way Estrin.
#[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
#[inline(always)]
fn positive_fast32<M: Multiplier>(x: f64, scale_ref: f64, order: u64) -> f64 {
    let index = usize::try_from(order.wrapping_sub(3)).unwrap_or(0);
    let [_, target, _, trunc32, _, coefficients @ ..] = Tables::POLYGAMMA_HIGHER_EM
        .get(index)
        .copied()
        .unwrap_or([0.0; 23]);
    let trunc_lim = scale_ref * trunc32;
    if x >= trunc_lim {
        return 0.0;
    }
    let stop = target.min(trunc_lim);
    let n_float = f64::from(u32::try_from(order).unwrap_or(0));
    let (sum, tail) = if x >= target {
        let inv_a = 1.0 / x;
        let tail = HigherPolygamma::pow6_single::<M>(inv_a, HigherPolygamma::pow_bits(order))
            * em11_single::<M>(inv_a, n_float, &coefficients);
        (0.0, tail)
    } else {
        let mut prefs = [1.0_f64; 25];
        let mut run_prod = 1.0_f64;
        let mut count = 0_usize;
        let mut offset = 0.0_f64;
        let mut need_end = false;
        for slot in prefs.iter_mut().skip(1) {
            let cur = x + offset;
            let done = cur >= stop;
            if done && cur < target {
                break;
            }
            run_prod *= cur;
            *slot = run_prod;
            count += 1;
            if done {
                need_end = true;
                break;
            }
            offset += 1.0;
        }
        extract_single_shifts::<M>(
            (x, 0.0, 0.0),
            &prefs,
            count - usize::from(need_end),
            need_end.then_some(offset),
            1.0 / run_prod,
            order,
            &coefficients,
        )
    };
    let total = M::mul_add(n_float, sum, tail);
    let (fac_h, fac_l) = HigherPolygamma::factorial_exact(order - 1);
    let mag = total * (fac_h + fac_l);
    if order & 1 != 0 { mag } else { -mag }
}

/// $\psi^{(n)}(x) = \psi^{(n)}(1 + x) + (-1)^{n + 1}n!/x^{n + 1}$ for
/// $-1/4 \le x < 1/2$, $|x| \ge 2^{-24}$, $3 \le n \le 35$.
#[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
#[inline(always)]
fn shifted_fast<M: Multiplier>(x: f64, order: u64) -> f64 {
    let ax = x.abs();
    let s_arg = 1.0 + x;
    let (reg_h, reg_l) = HigherPolygamma::positive_fast::<M>(s_arg, (1.0 - s_arg) + x, ax, order);
    let inv = 1.0 / ax;
    let inv_low = M::exact_mul_add(-inv, ax, 1.0) * inv;
    let pow = HigherPolygamma::pow6_norm::<M>((inv, inv_low), HigherPolygamma::pow_bits(order + 1));
    let (mut pole_h, mut pole_l) =
        M::double_product_norm(pow, HigherPolygamma::factorial_exact(order));
    if x > 0.0 && order & 1 == 0 {
        pole_h = -pole_h;
        pole_l = -pole_l;
    }
    let sum = pole_h + reg_h;
    sum + (((pole_h - sum) + reg_h) + (pole_l + reg_l))
}

/// Hybrid double/single-word Montgomery batch inversion and endpoint evaluation
/// for `positive_fast` ($x < R_{n}$).
#[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
#[inline(always)]
fn batch_real_shifts<M: Multiplier>(
    (x, x_low): (f64, f64),
    (target, stop, single_lim): (f64, f64, f64),
    order: u64,
    n_float: f64,
    coefficients: &[f64; 18],
) -> (f64, f64) {
    let head_stop = stop.min(single_lim);
    let mut dw_prefs = [(1.0_f64, 0.0_f64); 15];
    let mut dw_prod = (1.0_f64, 0.0_f64);
    let mut dw_count = 0_usize;
    let mut offset = 0.0_f64;
    let mut double_end = false;
    for slot in dw_prefs.iter_mut().skip(1) {
        let (cur, cur_err) = x.two_sum(offset);
        let at_head_end = cur >= head_stop;
        if at_head_end && !(cur >= target && cur < single_lim) {
            break;
        }
        dw_prod = M::double_product_norm(dw_prod, cur.fast_two_sum(cur_err + x_low));
        *slot = dw_prod;
        dw_count += 1;
        if at_head_end {
            double_end = true;
            break;
        }
        offset += 1.0;
    }

    let sw_base_offset = offset;
    let mut sw_prefs = [1.0_f64; 25];
    let mut sw_prod = 1.0_f64;
    let mut sw_count = 0_usize;
    let mut single_end = false;
    if !double_end {
        for slot in sw_prefs.iter_mut().skip(1) {
            let cur = (x + offset) + x_low;
            let done = cur >= stop;
            if done && cur < target {
                break;
            }
            sw_prod *= cur;
            *slot = sw_prod;
            sw_count += 1;
            if done {
                single_end = true;
                break;
            }
            offset += 1.0;
        }
    }

    let all_inv = 1.0 / (dw_prod.0 * sw_prod);
    let p_bits = HigherPolygamma::pow_bits(order + 1);
    let (sw_sum, sw_tail) = if sw_count > 0 {
        extract_single_shifts::<M>(
            (x, x_low, sw_base_offset),
            &sw_prefs,
            sw_count - usize::from(single_end),
            single_end.then_some(offset),
            all_inv * dw_prod.0,
            order,
            coefficients,
        )
    } else {
        (0.0, 0.0)
    };

    let (mut sum_h, mut sum_l) = (0.0_f64, sw_sum);
    let mut tail = (sw_tail, 0.0_f64);
    if dw_count > 0 {
        let inv_est = all_inv * sw_prod;
        let rem = M::exact_mul_add(-inv_est, dw_prod.0, 1.0);
        let mut inv_dw = (inv_est, M::mul_add(-inv_est, dw_prod.1, rem) * inv_est);
        let dw_shifts = dw_count - usize::from(double_end);
        if double_end {
            let prev = dw_prefs.get(dw_shifts).copied().unwrap_or((1.0, 0.0));
            let inv_end = M::double_product_norm(inv_dw, prev);
            let (end_c, end_e) = x.two_sum(sw_base_offset);
            inv_dw = M::double_product_norm(inv_dw, end_c.fast_two_sum(end_e + x_low));
            let bracket = em15_fast::<M>(inv_end, n_float, coefficients);
            let factor = HigherPolygamma::pow6_norm::<M>(inv_end, HigherPolygamma::pow_bits(order));
            tail = M::double_product_norm(factor, bracket);
        }
        let mut cursor = sw_base_offset - 1.0;
        if let Some(prefs_s) = dw_prefs.get(..dw_shifts) {
            for &prev in prefs_s.iter().rev() {
                let inv_k = M::double_product_norm(inv_dw, prev);
                let (c, e) = x.two_sum(cursor);
                inv_dw = M::double_product_norm(inv_dw, c.fast_two_sum(e + x_low));
                cursor -= 1.0;
                let term = HigherPolygamma::pow6_norm::<M>(inv_k, p_bits);
                let (next_h, err_h) = sum_h.two_sum(term.0);
                sum_h = next_h;
                sum_l += err_h + term.1;
            }
        }
    }

    let scaled_sum = M::scale_double(n_float, sum_h.two_sum(sum_l));
    let (tot_h, tot_err) = scaled_sum.0.two_sum(tail.0);
    tot_h.fast_two_sum(tot_err + (scaled_sum.1 + tail.1))
}

/// Reverse extraction and 4-wide power accumulation of single-word shifts,
/// with Euler–Maclaurin evaluation when `end_offset` is `Some`.
#[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
#[inline(always)]
fn extract_single_shifts<M: Multiplier>(
    (x, x_low, first_shift): (f64, f64, f64),
    sw_prefs: &[f64; 25],
    sw_shifts: usize,
    end_offset: Option<f64>,
    mut inv_sw: f64,
    order: u64,
    coefficients: &[f64; 18],
) -> (f64, f64) {
    let n_float = f64::from(u32::try_from(order).unwrap_or(0));
    let sw_tail = end_offset.map_or(0.0, |end_off| {
        let prev = sw_prefs.get(sw_shifts).copied().unwrap_or(1.0);
        let inv_end = inv_sw * prev;
        inv_sw *= (x + end_off) + x_low;
        HigherPolygamma::pow6_single::<M>(inv_end, HigherPolygamma::pow_bits(order))
            * em11_single::<M>(inv_end, n_float, coefficients)
    });
    let mut sw_invs = [0.0_f64; 24];
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "sw_shifts <= 24 converts to exact f64"
    )]
    let mut cursor = first_shift + (sw_shifts as f64) - 1.0;
    if let (Some(prefs_s), Some(invs_s)) = (sw_prefs.get(..sw_shifts), sw_invs.get_mut(..sw_shifts))
    {
        for (&prev, slot) in prefs_s.iter().zip(invs_s.iter_mut()).rev() {
            *slot = inv_sw * prev;
            inv_sw *= (x + cursor) + x_low;
            cursor -= 1.0;
        }
    }
    let p_bits = HigherPolygamma::pow_bits(order + 1);
    let mut sw_sum = 0.0_f64;
    for &[b0, b1, b2, b3] in sw_invs.as_chunks::<4>().0.iter().take((sw_shifts + 3) >> 2) {
        sw_sum += (HigherPolygamma::pow6_single::<M>(b0, p_bits)
            + HigherPolygamma::pow6_single::<M>(b1, p_bits))
            + (HigherPolygamma::pow6_single::<M>(b2, p_bits)
                + HigherPolygamma::pow6_single::<M>(b3, p_bits));
    }
    (sw_sum, sw_tail)
}

/// 11-term single-word Euler–Maclaurin $E_{11}(n, a)$ evaluated by 2-way Estrin.
#[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
#[inline(always)]
fn em11_single<M: Multiplier>(inv_a: f64, n_float: f64, coeffs: &[f64; 18]) -> f64 {
    let [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, ..] = *coeffs;
    let t = inv_a * inv_a;
    let t2 = t * t;
    let mut odd = c11;
    let mut even = c10;
    for (co, ce) in [(c9, c8), (c7, c6), (c5, c4), (c3, c2)] {
        odd = M::mul_add(t2, odd, co);
        even = M::mul_add(t2, even, ce);
    }
    odd = M::mul_add(t2, odd, c1);
    let correction = M::mul_add(t, even, odd);
    M::mul_add(t, correction, M::mul_add(0.5 * n_float, inv_a, 1.0))
}

/// $E_{15}(n, a)$ for $3 \le n \le 35$ above the tabulated cutoff
/// (3 double-word terms + 12 single-word 2-way Estrin terms).
#[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
#[inline(always)]
fn em15_fast<M: Multiplier>(inv_a: (f64, f64), n_float: f64, coeffs: &[f64; 18]) -> (f64, f64) {
    let [c1, c2, c3, tail @ .., l1, l2, l3] = *coeffs;
    let [c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14, c15] = tail;
    let t = M::double_product_norm(inv_a, inv_a);
    let t0 = t.0;
    let t2 = t0 * t0;
    let mut hi = c15;
    let mut lo = c14;
    for (ca, cb) in [(c13, c12), (c11, c10), (c9, c8), (c7, c6), (c5, c4)] {
        hi = M::mul_add(t2, hi, ca);
        lo = M::mul_add(t2, lo, cb);
    }
    let tail_value = M::mul_add(t0, hi, lo);
    let mut correction = c3.fast_two_sum(M::mul_add(t0, tail_value, l3));
    for (high, low) in [(c2, l2), (c1, l1)] {
        let (prod, prod_low) = M::double_product_norm(t, correction);
        let (sum, err) = high.two_sum(prod);
        correction = sum.fast_two_sum(err + (prod_low + low));
    }
    let (prod, prod_low) = M::double_product_norm(t, correction);
    let half_na = M::scale_double(0.5 * n_float, inv_a);
    let (base, base_err) = 1.0_f64.two_sum(half_na.0);
    let (sum, err) = base.two_sum(prod);
    sum.fast_two_sum((err + prod_low) + (base_err + half_na.1))
}
