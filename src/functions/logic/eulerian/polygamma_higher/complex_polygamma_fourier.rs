//! Fourier reflection for large complex polygamma orders, including scaled
//! harmonic windows and the directly evaluated coordinate of $1/2 + iy$.
//! The proof is in `complex_polygamma_fourier.md`.

use core::{f64::consts::TAU, marker::PhantomData};

use crate::types::Complex;

use super::{
    Binary, ComplexHigherPolygamma, ComplexWedgeOverflow, FixedPower, Gamma, HurwitzTerm,
    HurwitzTerms, Kernel, Multiplier, RhpHigh, Rounding, Tables, WEDGE_MARGIN, Wide,
};

const FOURIER_MARGIN: f64 = f64::from_bits(0x3ce0_0000_0000_0000); // 2^-49

/// The real (odd order) or imaginary (even order) coordinate on $1/2 + iy$
/// from reflection, for $y \ge n/8 + 9$, or $y \ge 9$ for $n = 1, 2$,
/// dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
pub struct HalfLineFourier;

impl Kernel for HalfLineFourier {
    type First = f64;
    type Second = u64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(y: f64, order: u64, (): ()) -> f64 {
        let [(re, _), (im, _)] = QTermFixed::evaluate_cold((0.5, y), (order, false), None);
        let component = if order & 1 != 0 { re } else { im };
        let sign = if matches!(order & 3, 0 | 3) {
            -1.0
        } else {
            1.0
        };
        component.scale(-1).round().copysign(sign)
    }
}

/// Test the original pole sum or the dominant Fourier window, then test the
/// combined reflection for any unresolved coordinate whose regular term is
/// inside the wedge, dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
pub struct LowerFourierLhp;

impl Kernel for LowerFourierLhp {
    type First = (f64, f64);
    type Second = f64;
    type Third = u64;
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>((x, g): (f64, f64), y: f64, order: u64) -> Complex<f64> {
        let w = 1.0_f64.two_sum(-x);
        let mut value = if w.0 >= (7.0 / 16.0) * y {
            let signs = FourierWindowOverflow::evaluate_cold((g, y), order, w.0 >= 0.75 * y);
            ComplexHigherPolygamma::dominant_reflection(x, y, order, signs)
        } else if x >= -0.5 {
            ComplexWedgeOverflow::evaluate_cold(x, y, (order, false))
        } else {
            let signs = ComplexHigherPolygamma::lower_wedge_overflow(x, g, y, order);
            ComplexHigherPolygamma::dominant_reflection(x, y, order, signs)
        };
        if value.re.is_nan() || value.im.is_nan() {
            let (hi, lo) = Wide::split_u64(order + 1);
            let rad = M::mul_add(11.0 / 32.0, hi + lo, 9.0);
            if !ComplexHigherPolygamma::hypot_ge::<M>(w.0, y, rad) {
                let reflected = FourierWedge::evaluate_cold((w, g), y, (order, true));
                if value.re.is_nan() {
                    value.re = reflected.re;
                }
                if value.im.is_nan() {
                    value.im = reflected.im;
                }
            }
        }
        value
    }
}

/// Fourier $q$-series reflection for $x < 1/2$, $n \ge 321$, and
/// $y \ge \frac{1}{8}n + 9$, dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
pub struct FourierLhpHigh;

impl Kernel for FourierLhpHigh {
    type First = (f64, f64);
    type Second = f64;
    type Third = u64;
    type Output = Option<Complex<f64>>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>((x, g): (f64, f64), y: f64, order: u64) -> Option<Complex<f64>> {
        let odd = order & 1 != 0;
        let (u, ul) = 1.0_f64.two_sum(-x);
        let Some(raw) = RhpHigh::evaluate_cold((u, ul), y, (order, 0)) else {
            return Some(FourierWedge::evaluate_cold(((u, ul), g), y, (order, false)));
        };
        let regular = if raw[0].exponent() >= 1988 || raw[1].exponent() >= 1988 {
            let (shift, _) = ComplexHigherPolygamma::sum_shift::<M, false>(order, u, y);
            restore_scales(
                raw,
                RhpHigh::evaluate_cold((u, ul), y, (order, shift))?,
                -shift,
            )
        } else {
            [(raw[0], 0), (raw[1], 0)]
        };
        let reflected = if odd {
            [(regular[0].0.negated(), regular[0].1), regular[1]]
        } else {
            [regular[0], (regular[1].0.negated(), regular[1].1)]
        };
        // A saturated harmonic already decides the sign against a finite regular term.
        let compare_overflows = (reflected[0].0.high() != 0.0
            && i128::from(reflected[0].0.exponent()) + reflected[0].1 > 1024)
            || (reflected[1].0.high() != 0.0
                && i128::from(reflected[1].0.exponent()) + reflected[1].1 > 1024);
        let trig = QTermFixed::evaluate_cold((g, y), (order, compare_overflows), None);
        Some(Complex {
            re: add_shifted_round(reflected[0], trig[0]),
            im: add_shifted_round(reflected[1], trig[1]),
        })
    }
}

/// Bridged Fourier $q$-window reflection for $x < 1/2$, $321 \le n < 16384$,
/// and $\frac{1}{2}\sqrt{n + 1} < y < \frac{1}{8}n + 9$, dispatched out of line
/// via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
pub struct BridgedFourierLhp;

impl Kernel for BridgedFourierLhp {
    type First = (f64, f64);
    type Second = f64;
    type Third = u64;
    type Output = Option<Complex<f64>>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>((x, g): (f64, f64), y: f64, order: u64) -> Option<Complex<f64>> {
        let (u, ul) = 1.0_f64.two_sum(-x);
        let (shift_r, unshift_r) = ComplexHigherPolygamma::sum_shift::<M, false>(order, u, y);
        let r_sc = RhpHigh::evaluate_cold((u, ul), y, (order, shift_r))?;
        let [raw_re, raw_im] = if order & 1 != 0 {
            [r_sc[0].negated(), r_sc[1]]
        } else {
            [r_sc[0], r_sc[1].negated()]
        };
        let trig_w = ComplexHigherPolygamma::q_window_wide::<M>(g, y, order);
        Some(Complex {
            re: raw_re.scale(unshift_r).plus(trig_w[0]).round(),
            im: raw_im.scale(unshift_r).plus(trig_w[1]).round(),
        })
    }
}

/// Certify the Fourier coordinates in units of the peak harmonic for
/// $\sqrt{n+1}/2\le y<n/8+9$, $n\ge16384$, dispatched out of line via
/// `Kernel::evaluate_cold`. Zero coordinates on integer and half-integer lines
/// are exact; other uncertified coordinates are NaN.
#[derive(Clone, Copy, Debug)]
pub struct FourierWindowOverflow;

impl Kernel for FourierWindowOverflow {
    type First = (f64, f64);
    type Second = u64;
    type Third = bool;
    type Output = [f64; 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>((g, y): (f64, f64), order: u64, split_quarters: bool) -> [f64; 2] {
        let (hi, lo) = Wide::split_u64(order);
        let approx = hi + lo;
        if y * y < 0.25 * (approx + 1.0) {
            return [f64::NAN; 2];
        }
        let [(real, real_peak), (imag, imag_peak)] = fourier_windows(g, y, order, split_quarters);
        let half = g.abs().to_bits() == 0.5_f64.to_bits();
        let quarter = split_quarters && g.abs().to_bits() == 0.25_f64.to_bits();
        let mut signs =
            reflection_window_signs([real, imag], g == 0.0 || half, order, FOURIER_MARGIN);
        if half || quarter {
            let step = if half { 1 } else { 2 };
            let turns = if half {
                2
            } else if g < 0.0 {
                -1
            } else {
                1
            };
            let order_phase = i64::from(u8::try_from(order & 3).unwrap_or(0)) + 1;
            for (slot, peak) in signs.iter_mut().zip([real_peak, imag_peak]) {
                if slot.is_nan() {
                    let phase = i64::from(peak) * turns + order_phase;
                    *slot =
                        FourierPairSign::evaluate_cold((peak, step), (phase & 2 != 0, y), (hi, lo));
                }
            }
        }
        signs
    }
}

/// Signed overflows from the nearest poles at $x<1/2$, $y^2\le(n+1)/4$,
/// dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
pub struct PoleWindowOverflow;

impl Kernel for PoleWindowOverflow {
    type First = (f64, f64);
    type Second = f64;
    type Third = u64;
    type Output = Option<[f64; 2]>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>((x, g): (f64, f64), y: f64, order: u64) -> Option<[f64; 2]> {
        let (hi, lo) = Wide::split_u64(order + 1);
        let s_approx = hi + lo;
        if y * y > 0.25 * s_approx {
            return None;
        }
        let half_line = g.abs().to_bits() == 0.5_f64.to_bits();
        if half_line && y < 1.0 && s_approx * y <= 0.25 {
            return Some(if order & 1 != 0 {
                [f64::INFINITY, 0.0]
            } else {
                [0.0, f64::INFINITY]
            });
        }
        let terms = HurwitzTerms::new((g, 0.0), y, (hi, lo), true);
        let axis = g == 0.0 || half_line;
        let first = x - g;
        let mut sum = [Wide::new((0.0, 0.0), 0); 2];
        for k in -5..=5 {
            if f64::from(k) < first {
                continue;
            }
            let [re, im] = HurwitzTerm::evaluate_cold(&terms, k, ());
            sum = [sum[0].plus(re), sum[1].plus(im)];
        }
        if order & 1 == 0 {
            sum = [sum[0].negated(), sum[1].negated()];
        }
        Some(reflection_window_signs(
            sum,
            axis,
            order,
            2.0 * WEDGE_MARGIN,
        ))
    }
}

/// Compare the reflection and regular contributions in units of
/// $\Gamma(s)|w|^{-s}$, dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
struct FourierWedge;

impl Kernel for FourierWedge {
    type First = ((f64, f64), f64);
    type Second = f64;
    type Third = (u64, bool);
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (w, g): ((f64, f64), f64),
        y: f64,
        (order, lower): (u64, bool),
    ) -> Complex<f64> {
        let (hi, lo) = Wide::split_u64(order + 1);
        let zero = Wide::new((0.0, 0.0), 0);
        let correction = if y >= (73.0 / 256.0) * (hi + lo) {
            [(zero, zero); 2]
        } else {
            let mut normalization = FixedPower::new();
            let shape = hi.two_sum(lo);
            let (mu, mu_low) = Gamma::correction::<M>(shape.0, shape.1);
            let [c0, c1] = Tables::LOG_ROOT_TWO_PI;
            normalization.base(shape, (0.0, 0.0), 0, &[(-hi, 0.0), (0.5 - lo, 0.0)]);
            let halves = [(0.5 * hi, 0.0), (0.5 * lo, 0.0)];
            normalization.base(w, (y, 0.0), 0, &halves);
            normalization.base(w, (-y, 0.0), 0, &halves);
            for term in [hi, lo, -c0, -c1, -mu, -mu_low] {
                normalization.term(term, 0.0, 0);
            }
            if lower {
                fourier_prefactor(&mut normalization, (hi, lo));
                normalized_fourier_window::<M>(g, y, order, &normalization)
            } else {
                let [(re, _), (im, _)] =
                    QTermFixed::evaluate_cold((g, y), (order, false), Some(&normalization));
                [(re, re.size()), (im, im.size())]
            }
        };
        ComplexHigherPolygamma::reflected_wedge_overflow(w, y, order, correction)
    }
}

/// Leading Fourier term in `[(Wide, i128); 2]` (mantissa plus exact `i128`
/// binary exponent shift) for $n \ge 3$ and $y \ge \frac{1}{8}n + 9$, or for
/// $n = 1, 2$ and $y \ge 9$, with the second harmonic on quarter lines.
#[derive(Clone, Copy, Debug)]
struct QTermFixed<'buf>(PhantomData<&'buf ()>);

impl<'buf> Kernel for QTermFixed<'buf> {
    type First = (f64, f64);
    type Second = (u64, bool);
    type Third = Option<&'buf FixedPower>;
    type Output = [(Wide, i128); 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (g, y): (f64, f64),
        (order, compare_overflows): (u64, bool),
        normalization: Option<&'buf FixedPower>,
    ) -> [(Wide, i128); 2] {
        let s = order + 1;
        let (s_hi, s_lo) = Wide::split_u64(s);
        let s_approx = s_hi + s_lo;
        if normalization.is_none()
            && (y >= f64::from_bits(0x4400_0000_0000_0000)
                || M::mul_add(TAU, y, -1.837_877_1 * s_approx) > 1200.0)
        {
            return [(Wide::new((0.0, 0.0), 0), 0), (Wide::new((0.0, 0.0), 0), 0)];
        }
        let mut q_val =
            q_harmonic::<M>(g, y, (s_hi, s_lo), normalization, compare_overflows, 1.0, 0);
        if g.abs().to_bits() == 0x3fd0_0000_0000_0000 {
            q_val[0] = q_harmonic::<M>(
                g,
                y,
                (s_hi, s_lo),
                normalization,
                compare_overflows,
                2.0,
                i128::from(order),
            )[0];
        }
        let [(val_r, exp_r), (val_i, exp_i)] = q_val;
        match s & 3 {
            0 => [(val_r, exp_r), (val_i, exp_i)],
            1 => [(val_i.negated(), exp_i), (val_r, exp_r)],
            2 => [(val_r.negated(), exp_r), (val_i.negated(), exp_i)],
            _ => [(val_i, exp_i), (val_r.negated(), exp_r)],
        }
    }
}

/// Compare opposite adjacent harmonics before exponentiating their ratio,
/// outlined so its `FixedPower` buffer stays off `FourierWindowOverflow`.
#[derive(Clone, Copy, Debug)]
struct FourierPairSign;

impl Kernel for FourierPairSign {
    type First = (u32, u32);
    type Second = (bool, f64);
    type Third = (f64, f64);
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (peak, step): (u32, u32),
        (peak_negative, y): (bool, f64),
        (hi, lo): (f64, f64),
    ) -> f64 {
        let base = f64::from(peak);
        let mut exponents = [f64::NEG_INFINITY; 2];
        for (slot, target_idx) in exponents
            .iter_mut()
            .zip([Some(peak + step), (peak > step).then(|| peak - step)])
        {
            if let Some(idx) = target_idx {
                let target = f64::from(idx);
                let decay = M::two_product(4.0 * y, target - base);
                let mut fixed = FixedPower::new();
                fixed.base((base, 0.0), (0.0, 0.0), 0, &[(-hi, 0.0), (-lo, 0.0)]);
                fixed.base((target, 0.0), (0.0, 0.0), 0, &[(hi, 0.0), (lo, 0.0)]);
                fixed.base((0.0, 0.0), (1.0, 0.0), 0, &[(0.0, decay.0), (0.0, decay.1)]);
                *slot = fixed.real_exponent::<M>();
            }
        }
        let [right, left] = exponents;
        let (ratio, first, last) = if left > right {
            (left, peak.saturating_sub(2 * step), peak + step)
        } else {
            (right, peak.saturating_sub(step), peak + 2 * step)
        };
        let first_val = if first == 0 {
            0.0
        } else {
            FourierHarmonic::evaluate_cold((peak, first), (0.0, y), (hi, lo))[0].round()
        };
        let last_val = if last == 0 {
            0.0
        } else {
            FourierHarmonic::evaluate_cold((peak, last), (0.0, y), (hi, lo))[0].round()
        };
        let margin = M::mul_add(8.0, first_val + last_val, 1.0_f64.scale(-100));
        if ratio.abs().min(1.0) > margin {
            if peak_negative == (ratio > 0.0) {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            }
        } else {
            f64::NAN
        }
    }
}

/// Outlined Fourier harmonic evaluator returning `[Wide; 2]`, keeping
/// `FixedPower` out of `FourierWindowOverflow`, `FourierWedge`, and
/// `FourierPairSign`.
#[derive(Clone, Copy, Debug)]
struct FourierHarmonic;

impl Kernel for FourierHarmonic {
    type First = (u32, u32);
    type Second = (f64, f64);
    type Third = (f64, f64);
    type Output = [Wide; 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (anchor, index): (u32, u32),
        (g, y): (f64, f64),
        (hi, lo): (f64, f64),
    ) -> [Wide; 2] {
        let base = f64::from(anchor);
        let target = f64::from(index);
        let decay = M::two_product(4.0 * y, target - base);
        let phase = M::two_product(4.0 * g, target);
        let mut fixed = FixedPower::new();
        fixed.base((base, 0.0), (0.0, 0.0), 0, &[(-hi, 0.0), (-lo, 0.0)]);
        fixed.base((target, 0.0), (0.0, 0.0), 0, &[(hi, 0.0), (lo, 0.0)]);
        fixed.base(
            (0.0, 0.0),
            (1.0, 0.0),
            0,
            &[(phase.0, decay.0), (phase.1, decay.1)],
        );
        fixed.finish_wide::<M>()
    }
}

/// Outlined magnitude of the anchor harmonic `index` under `normalization`,
/// keeping its working `FixedPower` copy off `FourierWedge`.
#[derive(Clone, Copy, Debug)]
struct FourierAnchorMag<'buf>(PhantomData<&'buf ()>);

impl<'buf> Kernel for FourierAnchorMag<'buf> {
    type First = &'buf FixedPower;
    type Second = (u32, f64);
    type Third = (f64, f64);
    type Output = Wide;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        normalization: &'buf FixedPower,
        (index, y): (u32, f64),
        (hi, lo): (f64, f64),
    ) -> Wide {
        let mut fixed = *normalization;
        let k = f64::from(index);
        let (decay, decay_low) = M::two_product(4.0 * y, k);
        fixed.base((k, 0.0), (0.0, 0.0), 0, &[(hi, 0.0), (lo, 0.0)]);
        fixed.base((0.0, 0.0), (1.0, 0.0), 0, &[(0.0, decay), (0.0, decay_low)]);
        fixed.finish_wide::<M>()[0]
    }
}

impl ComplexHigherPolygamma {
    /// Complete overflow signs, supplying any pole-free coordinate from the
    /// regular kernel on integer and half-integer lines.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn dominant_reflection(
        x: f64,
        y: f64,
        order: u64,
        [mut re, mut im]: [f64; 2],
    ) -> Complex<f64> {
        if re == 0.0 || im == 0.0 {
            let w = 1.0_f64.two_sum(-x);
            let regular = if let Some([re_w, im_w]) = RhpHigh::evaluate_cold(w, y, (order, 0)) {
                Complex {
                    re: re_w.round(),
                    im: im_w.round(),
                }
            } else if w.1 == 0.0 {
                ComplexWedgeOverflow::evaluate_cold(w.0, y, (order, false))
            } else {
                let zero = Wide::new((0.0, 0.0), 0);
                Self::reflected_wedge_overflow(w, y, order, [(zero, zero); 2])
            };
            if re == 0.0 {
                re = regular.re;
            } else {
                im = regular.im;
            }
        }
        Complex { re, im }
    }
}

/// Evaluate one harmonic term of `QTermFixed` without outlining a closure.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside QTermFixed's cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn q_harmonic<M: Multiplier>(
    g: f64,
    y: f64,
    s_pair: (f64, f64),
    normalization: Option<&FixedPower>,
    compare_overflows: bool,
    index: f64,
    weight_shift: i128,
) -> [(Wide, i128); 2] {
    let mut fixed = normalization.copied().unwrap_or_else(FixedPower::new);
    fourier_prefactor(&mut fixed, s_pair);
    fixed.base(
        (0.0, 0.0),
        (1.0, 0.0),
        0,
        &[(4.0 * index * g, 4.0 * index * y)],
    );
    if weight_shift != 0 {
        fixed.base(
            (1.0, 0.0),
            (0.0, 0.0),
            1,
            &ComplexHigherPolygamma::shift_factors(weight_shift),
        );
    }
    let raw = fixed.finish_wide::<M>();
    if compare_overflows && (raw[0].exponent() >= 1988 || raw[1].exponent() >= 1988) {
        let recenter = ComplexHigherPolygamma::log_shift::<M>(fixed.real_exponent_wide::<M>());
        fixed.base(
            (1.0, 0.0),
            (0.0, 0.0),
            1,
            &ComplexHigherPolygamma::shift_factors(recenter),
        );
        restore_scales(raw, fixed.finish_wide::<M>(), -recenter)
    } else {
        [(raw[0], 0), (raw[1], 0)]
    }
}

/// Fourier coordinates and their error scales in units of the leading Hurwitz term.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside FourierWedge's cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn normalized_fourier_window<M: Multiplier>(
    g: f64,
    y: f64,
    order: u64,
    normalization: &FixedPower,
) -> [(Wide, Wide); 2] {
    let axis = g == 0.0 || g.abs().to_bits() == 0.5_f64.to_bits();
    let order_pair = Wide::split_u64(order);
    let [real, imaginary] = fourier_windows(g, y, order, true);
    let scale = FourierAnchorMag::evaluate_cold(normalization, (real.1, y), order_pair);
    let other_scale = if imaginary.1 == real.1 {
        scale
    } else {
        FourierAnchorMag::evaluate_cold(normalization, (imaginary.1, y), order_pair)
    };
    let out_re = if axis && order & 1 == 0 {
        (real.0, real.0)
    } else {
        (real.0.times::<M>(scale), scale)
    };
    let out_im = if axis && order & 1 != 0 {
        (imaginary.0, imaginary.0)
    } else {
        (imaginary.0.times::<M>(other_scale), other_scale)
    };
    [out_re, out_im]
}

/// Include $s\log(2\pi)$ with the correction to the stored double word of $2\pi$.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn fourier_prefactor(fixed: &mut FixedPower, (hi, lo): (f64, f64)) {
    let [pi_hi, pi_lo] = Tables::PI;
    fixed.base(
        (2.0 * pi_hi, 2.0 * pi_lo),
        (0.0, 0.0),
        0,
        &[(hi, 0.0), (lo, 0.0)],
    );
    fixed.term(
        (hi + lo) * Tables::POLYGAMMA_HIGHER_LOG_TAU_CORRECTION,
        0.0,
        0,
    );
}

/// Keep coordinates that were already in range, since the shift can
/// push a much smaller coordinate below the fixed exponential's range,
/// retaining the exact `i128` unshift for saturated coordinates.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
const fn restore_scales(
    [re, im]: [Wide; 2],
    [shifted_re, shifted_im]: [Wide; 2],
    unshift: i128,
) -> [(Wide, i128); 2] {
    [
        if re.exponent() >= 1988 {
            (shifted_re, unshift)
        } else {
            (re, 0)
        },
        if im.exponent() >= 1988 {
            (shifted_im, unshift)
        } else {
            (im, 0)
        },
    ]
}

/// Add two `(Wide, i128)` values with arbitrarily large `i128` binary exponent
/// shifts and round once to `f64`, never truncating exponents to `i64`.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn add_shifted_round(
    (first, first_shift): (Wide, i128),
    (second, second_shift): (Wide, i128),
) -> f64 {
    let (val, shift) = if first.high() == 0.0 {
        (second, second_shift)
    } else if second.high() == 0.0 {
        (first, first_shift)
    } else {
        let first_exp = i128::from(first.exponent()) + first_shift;
        let second_exp = i128::from(second.exponent()) + second_shift;
        if first_exp - second_exp > 900 {
            (first, first_shift)
        } else if second_exp - first_exp > 900 {
            (second, second_shift)
        } else {
            let base = first_exp.min(second_exp);
            let first_off = i64::try_from(first_exp - base).unwrap_or(0);
            let second_off = i64::try_from(second_exp - base).unwrap_or(0);
            let sum = first
                .scale(first_off - first.exponent())
                .plus(second.scale(second_off - second.exponent()));
            (sum, base)
        }
    };
    if val.high() == 0.0 {
        return 0.0;
    }
    let total = i128::from(val.exponent()) + shift;
    if total > 1024 {
        f64::INFINITY.copysign(val.high())
    } else if total < -1100 {
        0.0_f64.copysign(val.high())
    } else {
        let target = i64::try_from(total).unwrap_or(0);
        val.scale(target - val.exponent()).round()
    }
}

/// A separate anchor per coordinate is needed on quarter lines or when the
/// peak harmonic vanishes identically in one coordinate.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn fourier_windows(g: f64, y: f64, order: u64, split_quarters: bool) -> [(Wide, u32); 2] {
    let (hi, lo) = Wide::split_u64(order);
    let r = (hi + lo) / (TAU * y);
    let [mut re, mut im] = if split_quarters && g.abs().to_bits() == 0.25_f64.to_bits() {
        let ([re, _], even) = fourier_window_sum(g, y, (hi, lo), r, 2, 2);
        let ([_, im], odd) = fourier_window_sum(g, y, (hi, lo), r, 1, 2);
        [(re, even), (im, odd)]
    } else {
        let ([re, im], peak) = fourier_window_sum(g, y, (hi, lo), r, 1, 1);
        [(re, peak), (im, peak)]
    };
    let axis = g == 0.0 || g.abs().to_bits() == 0.5_f64.to_bits();
    if split_quarters && !axis && re.1 == im.1 {
        let peak = re.1;
        let center = FourierHarmonic::evaluate_cold((peak, peak), (g, y), (hi, lo));
        if center[0].high() == 0.0 || center[1].high() == 0.0 {
            let alt = if peak > 1
                && FourierHarmonic::evaluate_cold((peak + 1, peak - 1), (0.0, y), (hi, lo))[0]
                    .round()
                    >= 1.0
            {
                peak - 1
            } else {
                peak + 1
            };
            let mut sum = [Wide::new((0.0, 0.0), 0); 2];
            for k in peak.saturating_sub(7).max(1)..=peak + 7 {
                if k == peak {
                    continue;
                }
                let term = FourierHarmonic::evaluate_cold((alt, k), (g, y), (hi, lo));
                sum = [sum[0].plus(term[0]), sum[1].plus(term[1])];
            }
            if center[0].high() == 0.0 {
                re = (sum[0], alt);
            }
            if center[1].high() == 0.0 {
                im = (sum[1], alt);
            }
        }
    }
    match order & 3 {
        0 => [(im.0.negated(), im.1), re],
        1 => [(re.0.negated(), re.1), (im.0.negated(), im.1)],
        2 => [im, (re.0.negated(), re.1)],
        _ => [re, im],
    }
}

/// Normalize one harmonic lattice at its peak, keeping six neighbors on either side.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::inline_always,
    reason = "At y >= sqrt(n + 1)/2 the rounded harmonic index lies in [1, 2^30]"
)]
#[inline(always)]
fn fourier_window_sum(
    g: f64,
    y: f64,
    order: (f64, f64),
    r: f64,
    first: u32,
    step: u32,
) -> ([Wide; 2], u32) {
    let index = Rounding::round((r - f64::from(first)) / f64::from(step)).max(0.0) as u32;
    let guess = first + index * step;
    let peak = if guess > first
        && FourierHarmonic::evaluate_cold((guess, guess - step), (0.0, y), order)[0].round() >= 1.0
    {
        guess - step
    } else if FourierHarmonic::evaluate_cold((guess, guess + step), (0.0, y), order)[0].round()
        >= 1.0
    {
        guess + step
    } else {
        guess
    };
    let mut sum = FourierHarmonic::evaluate_cold((peak, peak), (g, y), order);
    for offset in 1..=6 {
        let distance = offset * step;
        let right = FourierHarmonic::evaluate_cold((peak, peak + distance), (g, y), order);
        let left = if peak > distance {
            FourierHarmonic::evaluate_cold((peak, peak - distance), (g, y), order)
        } else {
            [Wide::new((0.0, 0.0), 0); 2]
        };
        sum[0] = sum[0].plus(right[0]).plus(left[0]);
        sum[1] = sum[1].plus(right[1]).plus(left[1]);
    }
    (sum, peak)
}

/// Independently test the coordinates, retaining the exact reflection zeros.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn reflection_window_signs([re, im]: [Wide; 2], axis: bool, order: u64, margin: f64) -> [f64; 2] {
    let odd = order & 1 != 0;
    let out_re = if axis && !odd {
        0.0
    } else if re.size().round() > margin {
        f64::INFINITY.copysign(re.high())
    } else {
        f64::NAN
    };
    let out_im = if axis && odd {
        0.0
    } else if im.size().round() > margin {
        f64::INFINITY.copysign(im.high())
    } else {
        f64::NAN
    };
    [out_re, out_im]
}
