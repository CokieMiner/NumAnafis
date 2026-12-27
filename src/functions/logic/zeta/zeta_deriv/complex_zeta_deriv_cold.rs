//! Cold dispatch, pole/Stieltjes `Wide` kernels, high-$n$ complex Dirichlet
//! tails, and shared complex building blocks for $\zeta^{(n)}(x + iy)$
//! ($y > 0$, $1 \le n \le 2^{63} - 1$).
//!
//! Ordered top-down by execution:
//! 1. `CompleteComplexZetaDeriv`: routes to pole disk, `Wide` Stieltjes,
//!    high-$n$ peak, Dirichlet window, tiny-$y$ linearization, shifted
//!    Riemann–Siegel, RHP/LHP jets, or Saddle-Radius Cauchy.
//! 2. Evaluation kernels: `PoleOnlyCold`, `stieltjes_wide`,
//!    `PositivePeakComplex`, `PositiveDirichletComplex`,
//!    `tiny_y_linearization_guard`.
//! 3. Shared complex building blocks on `ComplexZetaDeriv`:
//!    `pole_term_wide`, `unit_phase_wide`, `complex_ln_dw_wide`,
//!    `unit_half_turn_wide`, `wide_hypot`.
//!
//! The proof is in `complex_zeta_deriv_cold.md`.

use crate::types::Complex;

use super::{
    Bearing, Binary, CauchyCold, ComplexZetaCold, ComplexZetaDeriv, FixedPower, Gamma, Kernel,
    LhpJet, Multiplier, NegCold, Power, QUAD_MAX_ORDER, RS_T_MAX, RhpJet, Root, Rounding, RsEval,
    Tables, Wide, ZetaDeriv,
};

/// Complex `(NaN, NaN)` sentinel.
const NAN_COMPLEX: Complex<f64> = Complex {
    re: f64::NAN,
    im: f64::NAN,
};

/// Sign bit of a binary64 word.
const SIGN: u64 = 0x8000_0000_0000_0000;

/// $2^{-45}$: below this height on $x < -1$, use the leading real-axis Taylor terms.
const TINY_Y_AXIS: f64 = f64::from_bits(0x3d20_0000_0000_0000);

/// $2^{16}$: above this height, complex Dirichlet phase reduction uses `FixedPower`.
const FIXED_PHASE_Y: f64 = 65_536.0;

/// $2^{-34}$: phases for $k \le 4\cdot 10^{6}$ ($\ln k < 16$) are in the small-angle regime.
const TINY_DIRICHLET_Y: f64 = f64::from_bits(0x3dd0_0000_0000_0000);

/// Cold evaluation of finite complex $\zeta^{(n)}(x + iy)$ ($y > 0$, $n \ge 1$).
#[derive(Clone, Copy, Debug)]
pub struct CompleteComplexZetaDeriv;

impl Kernel for CompleteComplexZetaDeriv {
    type First = f64;
    type Second = f64;
    type Third = u64;
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, order: u64) -> Complex<f64> {
        let dx = x.two_sum(-1.0);
        let radius = ZetaDeriv::hypot_f64::<M>(dx.0.abs(), y);

        // 1. Pole-dominance disk |z - 1| <= R_pole(n) for n >= 20.
        if order >= 20 && radius <= ZetaDeriv::pole_radius::<M>(order) {
            return PoleOnlyCold::evaluate_cold(dx, y, order);
        }

        // 2. Remaining Stieltjes disk |z - 1| <= 2 (1 <= n <= 26, small |z - 1|).
        if radius <= 2.0 {
            return stieltjes_wide::<M>(dx, y, order);
        }

        // 3. High-n (n >= 50_000) positive-tail peak regimes (all finite y < 2^1024).
        if x > 1.0 && order >= 50_000 {
            return PositivePeakComplex::evaluate_cold(x, y, order);
        }

        // 4. Intermediate high-n Dirichlet window (601 <= n < 50_000, x > 1).
        if order > QUAD_MAX_ORDER {
            if x > 1.0 && order < 50_000 {
                let nf = f64::from(u32::try_from(order).unwrap_or(0));
                if (order >= 1500 && nf <= 8.0 * x) || (x >= 68.0 && nf <= 8.8 * x) {
                    return PositiveDirichletComplex::evaluate_cold(x, y, order)
                        .unwrap_or(NAN_COMPLEX);
                }
            }
            return NAN_COMPLEX;
        }

        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        let strip_edge = M::mul_add(0.7, nf, 23.5);

        // 5. Direct RHP Dirichlet window (x >= 180 or x >= 23.5 + 0.7n, all finite y < 2^1024).
        if (x >= 180.0 || (x > 1.0 && x >= strip_edge))
            && let Some(val) = PositiveDirichletComplex::evaluate_cold(x, y, order)
        {
            return val;
        }

        // 6. Tiny-y real-axis Taylor linearization on x < -1, 0 < y <= 2^-45.
        if x < -1.0 && y <= TINY_Y_AXIS && order < QUAD_MAX_ORDER {
            let re0 = NegCold::evaluate_cold(x, order, 1.0);
            let im0 = NegCold::evaluate_cold(x, order + 1, y);
            if tiny_y_linearization_guard::<M>(x, y, order, re0, im0) {
                return Complex { re: re0, im: im0 };
            }
        }

        // 7. Unsupported high-|y| strip (y > 2^28 and -(23.5 + 0.7n) < x < 23.5 + 0.7n).
        if y > RS_T_MAX && x > -strip_edge {
            return NAN_COMPLEX;
        }

        // 7b. High-|y| or high-order RHP Dirichlet extension (14 <= x < 23.5 + 0.7n,
        //     y <= 2^28, y > 256 or n > 35, n/x <= 8.8).
        if x >= 14.0
            && (y > 256.0 || order > 35)
            && nf <= 8.8 * x
            && let Some(val) = PositiveDirichletComplex::evaluate_cold(x, y, order)
        {
            return val;
        }

        // 8. High-|y| critical strip (256 < y <= 2^28, -13 < x < 14): Shifted Differentiated RS.
        if y > 256.0
            && y <= RS_T_MAX
            && x > -13.0
            && x < 14.0
            && let Some(val) = RsEval::evaluate_cold(x, y, order)
        {
            return val;
        }

        // 9. Direct RHP/strip Euler–Maclaurin jet on x >= -0.5, y <= 256, n <= 35.
        if x >= -0.5
            && y <= 256.0
            && order <= 35
            && let Some(val) = RhpJet::evaluate_cold(x, y, order)
        {
            return val;
        }

        // 10. LHP merged functional-equation jet (Dirichlet or 5-tier EM).
        if (x <= -strip_edge || (x < -0.5 && y <= 256.0))
            && let Some(val) = LhpJet::evaluate_cold(x, y, order)
        {
            return val;
        }
        if x <= -270.0 || y > RS_T_MAX {
            return NAN_COMPLEX;
        }

        // 11. Saddle-Radius Cauchy integration on critical strip and transition (y <= 2^28).
        CauchyCold::evaluate_cold(x, y, order)
    }
}

/// Pole-only evaluation $(-1)^{n} n! / (z - 1)^{n + 1}$ on $|z - 1| \le R_{\text{pole}}(n)$,
/// dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
struct PoleOnlyCold;

impl Kernel for PoleOnlyCold {
    type First = (f64, f64);
    type Second = f64;
    type Third = u64;
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(dx: (f64, f64), y: f64, order: u64) -> Complex<f64> {
        let odd = order & 1 != 0;
        let gap = (91 - i64::from(64 - order.leading_zeros())).clamp(8, 50);

        if order <= QUAD_MAX_ORDER {
            let fac = ZetaDeriv::factorial_wide::<M>(order);
            let [re, im] = ComplexZetaDeriv::pole_term_wide::<M>(dx, y, order, fac);
            let norm_exp = re.size().exponent().max(im.size().exponent());
            let round_component = |comp: Wide| -> f64 {
                if comp.high() == 0.0 || (norm_exp > 1023 && comp.exponent() < norm_exp - gap) {
                    f64::NAN
                } else {
                    comp.round()
                }
            };
            return Complex {
                re: round_component(re),
                im: round_component(im),
            };
        }

        // Super-overflow pole disk (order > 600, log2|pole| > 2135): certify phase via FixedPower.
        let shift = dx.0.abs().max(y).exponent();
        let sdx = (dx.0.scale(-shift), dx.1.scale(-shift));
        let sy = (y.scale(-shift), 0.0);
        let (nh, nl) = Wide::split_u64(order + 1);
        let r2 = M::mul_add(sdx.0, sdx.0, sy.0 * sy.0);
        let gt_one = shift > 0 || (shift == 0 && r2 >= 1.0);
        let [mut re, mut im] = if gt_one {
            let [pr, pi] = FixedPower::exponential_wide::<M>(
                &[(sdx, sy, shift, &[(nh, 0.0), (nl, 0.0)])],
                &[],
            );
            [pr, pi.negated()]
        } else {
            FixedPower::exponential_wide::<M>(&[(sdx, sy, shift, &[(-nh, 0.0), (-nl, 0.0)])], &[])
        };
        if odd {
            re = re.negated();
            im = im.negated();
        }
        let norm_exp = re.size().exponent().max(im.size().exponent());
        // Detect `FixedPower` near-quarter saturation ($\pm 2^{2048}$ beside a rescaled minor).
        let saturated_major = |comp: Wide| {
            let low_bits = comp.pair(-2048).1.to_bits();
            comp.exponent() == 2048
                && comp.high().abs().to_bits() == 1.0_f64.to_bits()
                && (low_bits == 0 || low_bits == SIGN)
        };
        let quarter_saturated = (saturated_major(re) && im.exponent() >= 2047)
            || (saturated_major(im) && re.exponent() >= 2047);
        let classify = |comp: Wide, saturated_minor: bool| -> f64 {
            if saturated_minor || comp.high() == 0.0 || comp.exponent() < norm_exp - gap {
                f64::NAN
            } else if comp.high() < 0.0 {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        };
        Complex {
            re: classify(re, quarter_saturated && !saturated_major(re)),
            im: classify(im, quarter_saturated && !saturated_major(im)),
        }
    }
}

/// Binade-scaled `Wide` Pole + Stieltjes on $|z - 1| \le 2$ ($1 \le n \le 26$).
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn stieltjes_wide<M: Multiplier>(dx: (f64, f64), y: f64, order: u64) -> Complex<f64> {
    debug_assert!(
        (1..=26).contains(&order),
        "Caller guarantees 1 <= n <= 26 for the Stieltjes sum"
    );
    let n_ord = usize::try_from(order).unwrap_or(0);
    let [pole_re, pole_im] =
        ComplexZetaDeriv::pole_term_wide::<M>(dx, y, order, Wide::new((1.0, 0.0), 0));

    let lead: (f64, f64) = Tables::ZETA_DERIV_STIELTJES
        .get(n_ord)
        .copied()
        .unwrap_or([0.0, 0.0])
        .into();
    let mut sum_re = Wide::new(lead, 0);
    let mut sum_im = Wide::new((0.0, 0.0), 0);
    let w_full = [Wide::new(dx, 0), Wide::new((y, 0.0), 0)];
    let mut w_pow = [Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
    let mut binom = 1.0_f64;
    let limit = 52_usize.saturating_sub(n_ord);
    for j_idx in 1..limit {
        w_pow = Wide::complex_product::<M>(w_pow, w_full);
        binom = (binom * f64::from(u32::try_from(n_ord + j_idx).unwrap_or(0)))
            / f64::from(u32::try_from(j_idx).unwrap_or(1));
        let coeff: (f64, f64) = Tables::ZETA_DERIV_STIELTJES
            .get(n_ord + j_idx)
            .copied()
            .unwrap_or([0.0, 0.0])
            .into();
        let weight = Wide::new(M::scale_double(binom, coeff), 0);
        let t_re = weight.times::<M>(w_pow[0]);
        let t_im = weight.times::<M>(w_pow[1]);
        sum_re = sum_re.plus(t_re);
        sum_im = sum_im.plus(t_im);
        let re_exp = pole_re.size().exponent().max(sum_re.size().exponent());
        let im_exp = pole_im.size().exponent().max(sum_im.size().exponent());
        if j_idx >= 6
            && (t_re.high() == 0.0 || t_re.size().exponent() < re_exp - 90)
            && (t_im.high() == 0.0 || t_im.size().exponent() < im_exp - 90)
        {
            break;
        }
    }
    let fac = ZetaDeriv::factorial_wide::<M>(order);
    Complex {
        re: fac.times::<M>(pole_re.plus(sum_re)).round(),
        im: fac.times::<M>(pole_im.plus(sum_im)).round(),
    }
}

/// High-$n$ ($n \ge 50000$) complex peak Dirichlet evaluator for all finite $y < 2^{1024}$,
/// outlined as a cold `Kernel` to keep `FixedPower` out of `CompleteComplexZetaDeriv`.
#[derive(Clone, Copy, Debug)]
struct PositivePeakComplex;

impl Kernel for PositivePeakComplex {
    type First = f64;
    type Second = f64;
    type Third = u64;
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, order: u64) -> Complex<f64> {
        let odd = order & 1 != 0;
        let zero_out = Complex {
            re: f64::from_bits(if odd { SIGN } else { 0 }),
            im: 0.0,
        };
        let (e15_hi, e15_lo) = ZetaDeriv::peak_exponent_dw(2, order, x);
        let (nh, nl) = Wide::split_u64(order);
        if x > M::mul_add(0.3679, nh + nl, 300.0) {
            return zero_out;
        }

        let tiny = y <= TINY_DIRICHLET_Y;
        let single = order >= 500_000;
        let scaled_limit = if single && tiny { 1500.0 } else { 760.0 };
        if e15_hi > scaled_limit {
            return if nh + nl <= 8.8 * x {
                PositiveDirichletComplex::evaluate_cold(x, y, order).unwrap_or(NAN_COMPLEX)
            } else {
                NAN_COMPLEX
            };
        }

        if single {
            let [mut ph_re, mut ph_im] = if tiny {
                ComplexZetaDeriv::unit_phase_wide::<M>(
                    15,
                    Tables::ZETA_DERIV_LOGS[15].into(),
                    (y, 0.0),
                )
            } else {
                FixedPower::exponential_wide::<M>(
                    &[((15.0, 0.0), (0.0, 0.0), 0, &[(0.0, -y)])],
                    &[],
                )
            };
            if odd {
                ph_re = ph_re.negated();
                ph_im = ph_im.negated();
            }
            if e15_hi < -748.0 {
                return Complex {
                    re: 0.0_f64.copysign(ph_re.high()),
                    im: 0.0_f64.copysign(ph_im.high()),
                };
            }
            let mag = ZetaDeriv::exp_wide::<M>(e15_hi, e15_lo);
            return Complex {
                re: mag.times::<M>(ph_re).round(),
                im: mag.times::<M>(ph_im).round(),
            };
        }

        let mut sum_re = Wide::new((0.0, 0.0), 0);
        let mut sum_im = Wide::new((0.0, 0.0), 0);
        for idx in 0..6 {
            let (eh, el) = ZetaDeriv::peak_exponent_dw(idx, order, x);
            let mag = ZetaDeriv::exp_wide::<M>(eh, el);
            let k_val = 13 + idx;
            #[expect(clippy::indexing_slicing, reason = "k_val is in 13..=18")]
            let log_k = Tables::ZETA_DERIV_LOGS[k_val].into();
            let [ph_re, ph_im] = ComplexZetaDeriv::unit_phase_wide::<M>(k_val, log_k, (y, 0.0));
            sum_re = sum_re.plus(mag.times::<M>(ph_re));
            sum_im = sum_im.plus(mag.times::<M>(ph_im));
        }
        if odd {
            sum_re = sum_re.negated();
            sum_im = sum_im.negated();
        }
        Complex {
            re: sum_re.round(),
            im: sum_im.round(),
        }
    }
}

/// Active complex Dirichlet window in `Wide` near the maximum at $e^{n/x}$,
/// dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
struct PositiveDirichletComplex;

impl Kernel for PositiveDirichletComplex {
    type First = f64;
    type Second = f64;
    type Third = u64;
    type Output = Option<Complex<f64>>;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, y: f64, order: u64) -> Option<Complex<f64>> {
        let (odd, shifted) = (order & 1 != 0, order >= 50_000);
        let zero_out = Some(Complex {
            re: f64::from_bits(if odd { SIGN } else { 0 }),
            im: 0.0,
        });
        let n_split = Wide::split_u64(order);
        let nf = n_split.0 + n_split.1;
        if x > M::mul_add(0.3679, nf, 1100.0) {
            return zero_out;
        }
        debug_assert!(nf <= 8.8 * x, "Caller guarantees n/x <= 8.8");
        let t_star = Power::exponential_wide::<M>(nf / x, 0.0);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "n/x <= 8.8 so t_star < 6700 fits cleanly in usize"
        )]
        let mut k_star = (Rounding::round(t_star) as usize).max(2);

        let (mut peak_exp, mut log_star) = ZetaDeriv::dirichlet_term_exp::<M>(k_star, n_split, x);
        if shifted {
            for candidate in [(k_star - 1).max(2), k_star + 1] {
                let (exp, log_k) = ZetaDeriv::dirichlet_term_exp::<M>(candidate, n_split, x);
                if exp > peak_exp {
                    (k_star, peak_exp, log_star) = (candidate, exp, log_k);
                }
            }
        }
        let peak = peak_exp.0 + peak_exp.1;
        if peak < -760.0 {
            return zero_out;
        }
        let (one, zero) = (Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0));
        let (offset, cutoff, end, mag0, mut env) = if shifted {
            (peak_exp, -96.0, 12_000, one, zero)
        } else {
            let m0 = ZetaDeriv::exp_wide::<M>(peak_exp.0, peak_exp.1);
            ((0.0, 0.0), peak - 68.0, 4_000_000, m0, m0.size())
        };
        let (end_h, end_l) = f64::double_difference(
            ZetaDeriv::dirichlet_term_exp::<M>(end, n_split, x).0,
            offset,
        );
        if end > k_star && end_h + end_l >= cutoff {
            return None;
        }
        let [lead_re, lead_im] = ComplexZetaDeriv::unit_phase_wide::<M>(k_star, log_star, (y, 0.0));
        let (mut sum_re, mut sum_im) = (mag0.times::<M>(lead_re), mag0.times::<M>(lead_im));

        for up in [true, false] {
            let steps = if up { end - k_star } else { k_star - 2 };
            for step in 1..=steps {
                let k = if up { k_star + step } else { k_star - step };
                let (exp, log_k) = ZetaDeriv::dirichlet_term_exp::<M>(k, n_split, x);
                let (eh, el) = f64::double_difference(exp, offset);
                if eh + el < cutoff {
                    break;
                }
                let mag = ZetaDeriv::exp_wide::<M>(eh, el);
                if !shifted {
                    env = env.plus(mag);
                }
                let [cos_w, sin_w] = ComplexZetaDeriv::unit_phase_wide::<M>(k, log_k, (y, 0.0));
                sum_re = sum_re.plus(mag.times::<M>(cos_w));
                sum_im = sum_im.plus(mag.times::<M>(sin_w));
            }
        }
        if !shifted
            && peak <= 760.0
            && env.exponent() > sum_re.size().exponent().max(sum_im.size().exponent()) + 24
        {
            return None;
        }
        let comps = if odd {
            [sum_re.negated(), sum_im.negated()]
        } else {
            [sum_re, sum_im]
        };
        let err = M::mul_add(nf, 1.0_f64.scale(-78), 1.0_f64.scale(-49));
        let scale = if shifted {
            ZetaDeriv::exp_wide::<M>(offset.0, offset.1)
        } else {
            one
        };
        let [re, im] = comps.map(|c| {
            if shifted {
                if y > TINY_DIRICHLET_Y && c.size().round() <= err {
                    f64::NAN
                } else {
                    scale.times::<M>(c).round()
                }
            } else if peak > 760.0
                && y > TINY_DIRICHLET_Y
                && (c.high() == 0.0 || c.exponent() < mag0.exponent() - 50)
            {
                f64::NAN
            } else {
                c.round()
            }
        });
        Some(Complex { re, im })
    }
}

/// Certified tiny-$y$ Taylor remainder guard on $x < -1$, $0 < y \le 2^{-45}$,
/// $1 \le n < 600$ (`complex_zeta_deriv_cold.md`), bounding
/// $|R| \le \frac{y^{2}}{2}\sup_{t \in [0, y]}|\zeta^{(n + 2)}(x + it)|$
/// over the entire vertical segment $t \in [0, y]$.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn tiny_y_linearization_guard<M: Multiplier>(
    x: f64,
    y: f64,
    order: u64,
    re0: f64,
    im0: f64,
) -> bool {
    if re0.is_nan() || im0.is_nan() {
        return false;
    }
    if x <= -512.0 {
        return !re0.is_finite() && !im0.is_finite() && y.exponent() <= -1000;
    }
    let target_log2 = match (re0.is_finite(), im0.is_finite()) {
        (true, true) => {
            let m0 = re0.abs().max(im0.abs());
            if m0 == 0.0 {
                return false;
            }
            ComplexZetaDeriv::log2_f64_pos::<M>(m0)
        }
        (false, false) => 1024.0,
        (true, false) if re0 != 0.0 => ComplexZetaDeriv::log2_f64_pos::<M>(re0.abs()),
        (false, true) if im0 != 0.0 => ComplexZetaDeriv::log2_f64_pos::<M>(im0.abs()),
        _ => return false,
    };

    let arg_w = 1.0 - x;
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "shifts is in 0..=14 for arg_w > 2"
    )]
    let shifts = if arg_w < 16.0 {
        Rounding::ceil(16.0 - arg_w).max(0.0) as usize
    } else {
        0
    };
    let shifted = arg_w + f64::from(u32::try_from(shifts).unwrap_or(0));
    let (ln_shifted_hi, ln_shifted_lo) = ComplexZetaCold::ln_dw::<M>((shifted, 0.0));
    let inv_shifted = 1.0 / shifted;
    let mut psi = M::mul_add(-0.5, inv_shifted, ln_shifted_hi + ln_shifted_lo)
        - (inv_shifted * inv_shifted) / 12.0;
    for j_idx in 0..shifts {
        psi -= 1.0 / (arg_w + f64::from(u32::try_from(j_idx).unwrap_or(0)));
    }
    // Pad |l1| and psi by 1e-4 to absorb the < 1e-6 digamma tail at shifted >= 16 and y <= 2^-45.
    let l1_ub = ZetaDeriv::hypot_f64::<M>(Tables::LOG_TWO_PI[0] - psi, Tables::HALF_PI[0]) + 1.0e-4;
    let psi_ub = psi + 1.0e-4;
    let np2 = f64::from(u32::try_from(order + 2).unwrap_or(3));
    // The caller requires x < -1, so arg_w > 2 and the upper bound exceeds 0.05:
    // max/min rather than clamp, which panics on a crossed interval.
    let rho = (np2 / l1_ub.max(1.0)).max(0.05).min(arg_w - 1.25);
    let tail_arg = arg_w - rho;

    let (lg_np3_hi, lg_np3_lo) = Gamma::lgamma::<M, true>(np2 + 1.0, 0.0);
    let (lg_tail_hi, lg_tail_lo) = Gamma::lgamma::<M, true>(tail_arg, 0.0);
    let (ln_rho_hi, ln_rho_lo) = ComplexZetaCold::ln_dw::<M>((rho, 0.0));
    let (ln_zeta_hi, ln_zeta_lo) = ComplexZetaCold::ln_dw::<M>((tail_arg / (tail_arg - 1.0), 0.0));
    let base = M::mul_add(-np2, ln_rho_hi + ln_rho_lo, lg_np3_hi + lg_np3_lo);
    let with_x = M::mul_add(x, Tables::LOG_TWO_PI[0], base) - Tables::LOG_PI[0];
    let ln_bound = M::mul_add(l1_ub + psi_ub, rho, with_x)
        + (lg_tail_hi + lg_tail_lo)
        + (ln_zeta_hi + ln_zeta_lo);
    let log2_y = ComplexZetaDeriv::log2_f64_pos::<M>(y);
    // -1 for 1/2 in y^2/2; +1 bit absorbs exp(pi*y/2) and f64 evaluation rounding.
    let rem_log2 = M::mul_add(ln_bound, Tables::ZETA_DERIV_INV_LN_2, 2.0 * log2_y);
    rem_log2.is_finite() && rem_log2 <= target_log2 - 70.0
}

impl ComplexZetaDeriv {
    /// Binade-scaled pole term $(-1)^{n}\cdot\text{scale}/(z - 1)^{n + 1}$ in `[Wide; 2]`.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the caller's FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn pole_term_wide<M: Multiplier>(
        dx: (f64, f64),
        y: f64,
        order: u64,
        scale: Wide,
    ) -> [Wide; 2] {
        let shift = dx.0.abs().max(y.abs()).exponent();
        let sdx = (dx.0.scale(-shift), dx.1.scale(-shift));
        let sy = (y.scale(-shift), 0.0);
        let w_pow = Wide::complex_power::<M>([Wide::new(sdx, 0), Wide::new(sy, 0)], order + 1);
        let [inv_re, inv_im] = Wide::complex_reciprocal::<M>(w_pow[0], w_pow[1]);
        let scale_exp = -shift * i64::try_from(order + 1).unwrap_or(0);
        let [re, im] = [
            scale.times::<M>(inv_re).scale(scale_exp),
            scale.times::<M>(inv_im).scale(scale_exp),
        ];
        if order & 1 != 0 {
            [re.negated(), im.negated()]
        } else {
            [re, im]
        }
    }

    /// Unit phase $e^{-i (y_{h} + y_{l}) \ln k}$ in `[Wide; 2]` for integer $k \ge 2$
    /// and arbitrary non-negative double-word $y = y_{h} + y_{l}$.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the caller's FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn unit_phase_wide<M: Multiplier>(
        idx: usize,
        log_k: (f64, f64),
        (y_hi, y_lo): (f64, f64),
    ) -> [Wide; 2] {
        if y_hi >= FIXED_PHASE_Y {
            return FixedUnitPhase::evaluate_cold(idx, (y_hi, y_lo), ());
        }
        let (ph_hi, ph_lo) = M::double_product_norm((y_hi, y_lo), log_k);
        if ph_hi.abs() < f64::from_bits(0x3e10_0000_0000_0000) {
            let phase = Wide::new((-y_hi, -y_lo), 0).times::<M>(Wide::new(log_k, 0));
            let one = Wide::new((1.0, 0.0), 0);
            let phase2 = phase.times::<M>(phase);
            return [
                one.plus(phase2.scale(-1).negated()),
                phase.plus(
                    phase
                        .times::<M>(phase2)
                        .over::<M>(Wide::new((6.0, 0.0), 0))
                        .negated(),
                ),
            ];
        }
        let turns = M::double_product_norm((ph_hi, ph_lo), Tables::INV_PI.into());
        let (cos_w, sin_w) = Self::unit_half_turn_wide::<M>(turns);
        [cos_w, sin_w.negated()]
    }

    /// 102-bit double-word $(\ln|u|, \arg u)$ for nonzero complex $u = (u_{h} + u_{l}) + i(y_{h} + y_{l})$.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the caller's FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn complex_ln_dw_wide<M: Multiplier>(
        (u_hi, u_lo): (f64, f64),
        (y_hi, y_lo): (f64, f64),
    ) -> ((f64, f64), (f64, f64)) {
        let shift = u_hi.abs().max(y_hi.abs()).exponent();
        let sx = (u_hi.scale(-shift), u_lo.scale(-shift));
        let sy = (y_hi.scale(-shift), y_lo.scale(-shift));
        let norm2 = f64::double_sum(
            M::double_product_norm(sx, sx),
            M::double_product_norm(sy, sy),
        );
        let ln_norm2 = ComplexZetaCold::ln_dw::<M>(norm2.0.two_sum(norm2.1));
        let shift_ln2 = M::scale_double(
            f64::from(i32::try_from(shift).unwrap_or(0)),
            Tables::LN_2.into(),
        );
        let ln_abs = f64::double_sum((0.5 * ln_norm2.0, 0.5 * ln_norm2.1), shift_ln2);
        let neg_sy = sy.0 < 0.0 || (sy.0 == 0.0 && sy.1 < 0.0);
        let abs_sy = if neg_sy { (-sy.0, -sy.1) } else { sy };
        let theta0 = Bearing::extended::<M>(abs_sy.0, sx.0);
        let turns = M::double_product_norm(theta0, Tables::INV_PI.into());
        let (cos0, sin0) = ZetaDeriv::sin_cos_half_turn_dw::<M>(turns);
        let rot_re = f64::double_sum(
            M::double_product_norm(sx, cos0),
            M::double_product_norm(abs_sy, sin0),
        );
        let rot_im = f64::double_sum(
            M::double_product_norm(abs_sy, cos0),
            M::double_product_norm((-sx.0, -sx.1), sin0),
        );
        let ang_abs = f64::double_sum(theta0, ((rot_im.0 + rot_im.1) / (rot_re.0 + rot_re.1), 0.0));
        let ang_norm = ang_abs.0.two_sum(ang_abs.1);
        let ang = if neg_sy {
            (-ang_norm.0, -ang_norm.1)
        } else {
            ang_norm
        };
        (ln_abs.0.two_sum(ln_abs.1), ang)
    }

    /// 105-bit $(\cos(\pi t), \sin(\pi t))$ in `Wide` via exact double-word
    /// reduction modulo $1/64$ using `Tables::SINE_TABLE`.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the caller's FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn unit_half_turn_wide<M: Multiplier>((t_hi, t_lo): (f64, f64)) -> (Wide, Wide) {
        let whole = Rounding::round(t_hi);
        let (rem_h, rem_l) = (t_hi - whole).two_sum(t_lo);
        let scaled_h = rem_h * 64.0;
        let scaled_l = rem_l * 64.0;
        let k_f = Rounding::round(scaled_h);
        let (fh, fl) = (scaled_h - k_f).two_sum(scaled_l);
        let y_w = Wide::new((fh, fl), 0).times::<M>(Wide::new(Tables::REDUCTION_SPACING.into(), 0));
        let neg_y2 = y_w.times::<M>(y_w).negated();
        let mut cos_y = Wide::new((1.0, 0.0), 0);
        let mut sin_y = y_w;
        let mut c_term = cos_y;
        let mut s_term = y_w;
        for step in 1_u32..=6 {
            let c_den = f64::from((2 * step - 1) * (2 * step));
            let s_den = f64::from((2 * step) * (2 * step + 1));
            c_term = c_term
                .times::<M>(neg_y2)
                .over::<M>(Wide::new((c_den, 0.0), 0));
            s_term = s_term
                .times::<M>(neg_y2)
                .over::<M>(Wide::new((s_den, 0.0), 0));
            cos_y = cos_y.plus(c_term);
            sin_y = sin_y.plus(s_term);
        }
        let half = 0.5 * whole;
        let odd_offset = if (half - Rounding::trunc(half)).abs() > 0.25 {
            64_i64
        } else {
            0_i64
        };
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "|k_f| <= 32 fits cleanly in i64"
        )]
        let idx = usize::try_from(((k_f as i64) + odd_offset).rem_euclid(128)).unwrap_or(0);
        let s_tab = Wide::new(
            Tables::SINE_TABLE
                .get(idx)
                .copied()
                .unwrap_or([0.0; 2])
                .into(),
            0,
        );
        let c_tab = Wide::new(
            Tables::SINE_TABLE
                .get((idx + 32) & 127)
                .copied()
                .unwrap_or([0.0; 2])
                .into(),
            0,
        );
        (
            c_tab
                .times::<M>(cos_y)
                .plus(s_tab.times::<M>(sin_y).negated()),
            s_tab.times::<M>(cos_y).plus(c_tab.times::<M>(sin_y)),
        )
    }

    /// Upper-bounded Euclidean norm $\sqrt{a^{2} + b^{2}}$ of a `[Wide; 2]` complex value.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the caller's FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn wide_hypot<M: Multiplier>(re: Wide, im: Wide) -> Wide {
        let ra = re.size();
        let ia = im.size();
        if ra.high() == 0.0 {
            return ia;
        }
        if ia.high() == 0.0 {
            return ra;
        }
        let exp = ra.exponent().max(ia.exponent());
        let rf = ra.scale(-exp).round();
        let imf = ia.scale(-exp).round();
        let norm = Root::sqrt(M::mul_add(rf, rf, imf * imf)) * 1.000_01;
        Wide::new((norm, 0.0), exp)
    }
}

/// Outlined `FixedPower` unit phase $e^{-i(y_{h} + y_{l})\ln k}$ for $y_{h} \ge 2^{16}$,
/// keeping the 3 KB `FixedPower` buffer off every caller of `unit_phase_wide`.
#[derive(Clone, Copy, Debug)]
struct FixedUnitPhase;

impl Kernel for FixedUnitPhase {
    type First = usize;
    type Second = (f64, f64);
    type Third = ();
    type Output = [Wide; 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(idx: usize, (y_hi, y_lo): (f64, f64), (): ()) -> [Wide; 2] {
        let kf = f64::from(u32::try_from(idx).unwrap_or(2));
        let mut power = FixedPower::new();
        power.base((kf, 0.0), (0.0, 0.0), 0, &[(0.0, -y_hi), (0.0, -y_lo)]);
        ComplexZetaDeriv::finish_fixed_wide::<M>(&power)
    }
}
