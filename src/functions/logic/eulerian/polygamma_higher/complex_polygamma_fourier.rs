//! Fourier reflection for large complex polygamma orders, including scaled
//! harmonic windows and the directly evaluated coordinate of $1/2 + iy$.
//! The proof is in `complex_polygamma_fourier.md`.

use core::f64::consts::TAU;

use crate::types::Complex;

use super::{
    Binary, ComplexHigherPolygamma, Dekker, FixedPower, Gamma, HigherPolygamma, Multiplier,
    Rounding, Tables, WEDGE_MARGIN, Wide,
};

const FOURIER_MARGIN: f64 = f64::from_bits(0x3ce0_0000_0000_0000); // 2^-49

impl ComplexHigherPolygamma {
    /// The real (odd order) or imaginary (even order) coordinate on $1/2 + iy$
    /// from reflection, for $y \ge n/8 + 9$, or $y \ge 9$ for $n = 1, 2$.
    #[cold]
    pub fn half_line_fourier(y: f64, order: u64) -> f64 {
        let [(re, _), (im, _)] = Self::q_term_fixed(0.5, y, order, None, false);
        let component = if order & 1 != 0 { re } else { im };
        let sign = if matches!(order & 3, 0 | 3) {
            -1.0
        } else {
            1.0
        };
        component.scale(-1).round().copysign(sign)
    }

    /// Test the original pole sum or the dominant Fourier window, then test the combined
    /// reflection for any unresolved coordinate whose regular term is inside the wedge.
    pub fn lower_fourier_lhp(x: f64, g: f64, y: f64, order: u64) -> Complex<f64> {
        let w = 1.0_f64.two_sum(-x);
        let mut value = if w.0 >= (7.0 / 16.0) * y {
            let signs = Self::fourier_window_overflow(g, y, order, w.0 >= 0.75 * y);
            Self::dominant_reflection(x, y, order, signs)
        } else if x >= -0.5 {
            Self::complex_wedge_overflow(x, y, order, false)
        } else {
            let signs = Self::lower_wedge_overflow(x, g, y, order);
            Self::dominant_reflection(x, y, order, signs)
        };
        if value.re.is_nan() || value.im.is_nan() {
            let (hi, lo) = HigherPolygamma::split_u64(order + 1);
            let rad = Dekker::mul_add(11.0 / 32.0, hi + lo, 9.0);
            if !Self::hypot_ge(w.0, y, rad) {
                let reflected = Self::fourier_wedge(w, g, y, order, true);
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

    /// Fourier $q$-series reflection for $x < 1/2$, $n \ge 321$, and
    /// $y \ge \frac{1}{8}n + 9$.
    #[cold]
    pub fn fourier_lhp_high(x: f64, g: f64, y: f64, order: u64) -> Option<Complex<f64>> {
        let odd = order & 1 != 0;
        let (u, ul) = 1.0_f64.two_sum(-x);
        let reflect = |[(re, re_e), (im, im_e)]: [(Wide, i128); 2]| {
            if odd {
                [(re.negated(), re_e), (im, im_e)]
            } else {
                [(re, re_e), (im.negated(), im_e)]
            }
        };
        let Some(raw) = Self::rhp_high(u, ul, y, order, 0) else {
            return Some(Self::fourier_wedge((u, ul), g, y, order, false));
        };
        let regular = if raw.into_iter().any(saturated_for_sum) {
            let (shift, _) = Self::sum_shift::<false>(order, u, y);
            restore_scales(raw, Self::rhp_high(u, ul, y, order, shift)?, -shift)
        } else {
            raw.map(|part| (part, 0))
        };
        let reflected = reflect(regular);
        // A saturated harmonic already decides the sign against a finite regular term.
        let compare_overflows = reflected
            .iter()
            .any(|&(part, extra)| part.high() != 0.0 && i128::from(part.exponent()) + extra > 1024);
        let trig = Self::q_term_fixed(g, y, order, None, compare_overflows);
        Some(Complex {
            re: add_shifted_round(reflected[0], trig[0]),
            im: add_shifted_round(reflected[1], trig[1]),
        })
    }

    /// Bridged Fourier $q$-window reflection for $x < 1/2$, $321 \le n < 16384$,
    /// and $\frac{1}{2}\sqrt{n + 1} < y < \frac{1}{8}n + 9$.
    #[cold]
    pub fn bridged_fourier_lhp(x: f64, g: f64, y: f64, order: u64) -> Option<Complex<f64>> {
        let (u, ul) = 1.0_f64.two_sum(-x);
        let (shift_r, unshift_r) = Self::sum_shift::<false>(order, u, y);
        let r_sc = Self::rhp_high(u, ul, y, order, shift_r)?;
        let [raw_re, raw_im] = if order & 1 != 0 {
            [r_sc[0].negated(), r_sc[1]]
        } else {
            [r_sc[0], r_sc[1].negated()]
        };
        let trig_w = Self::q_window_wide(g, y, order);
        Some(Complex {
            re: raw_re.scale(unshift_r).plus(trig_w[0]).round(),
            im: raw_im.scale(unshift_r).plus(trig_w[1]).round(),
        })
    }

    /// Complete overflow signs, supplying any pole-free coordinate from the
    /// regular kernel on integer and half-integer lines.
    pub fn dominant_reflection(
        x: f64,
        y: f64,
        order: u64,
        [mut re, mut im]: [f64; 2],
    ) -> Complex<f64> {
        if re == 0.0 || im == 0.0 {
            let w = 1.0_f64.two_sum(-x);
            let regular = Self::rhp_high(w.0, w.1, y, order, 0).map_or_else(
                || {
                    if w.1 == 0.0 {
                        Self::complex_wedge_overflow(w.0, y, order, false)
                    } else {
                        let zero = Wide::new((0.0, 0.0), 0);
                        Self::reflected_wedge_overflow(w, y, order, [(zero, zero); 2])
                    }
                },
                |[a, b]| Complex {
                    re: a.round(),
                    im: b.round(),
                },
            );
            if re == 0.0 {
                re = regular.re;
            } else {
                im = regular.im;
            }
        }
        Complex { re, im }
    }

    /// Certify the Fourier coordinates in units of the peak harmonic for
    /// $\sqrt{n+1}/2\le y<n/8+9$, $n\ge16384$. Zero coordinates on integer and
    /// half-integer lines are exact; other uncertified coordinates are NaN.
    #[cold]
    pub fn fourier_window_overflow(g: f64, y: f64, order: u64, split_quarters: bool) -> [f64; 2] {
        let (hi, lo) = HigherPolygamma::split_u64(order);
        let approx = hi + lo;
        if y * y < 0.25 * (approx + 1.0) {
            return [f64::NAN; 2];
        }
        let [(real, real_peak), (imag, imag_peak)] = fourier_windows(g, y, order, split_quarters);
        let half = g.abs().to_bits() == 0.5_f64.to_bits();
        let quarter = split_quarters && g.abs().to_bits() == 0.25_f64.to_bits();
        let [re, im] =
            reflection_window_signs([real, imag], g == 0.0 || half, order, FOURIER_MARGIN);
        [(re, real_peak), (im, imag_peak)].map(|(sign, peak)| {
            if sign.is_nan() && (half || quarter) {
                let step = if half { 1 } else { 2 };
                let turns = if half {
                    2
                } else if g < 0.0 {
                    -1
                } else {
                    1
                };
                let phase =
                    i64::from(peak) * turns + i64::from(u8::try_from(order & 3).unwrap_or(0)) + 1;
                fourier_pair_sign(peak, step, phase & 2 != 0, y, (hi, lo))
            } else {
                sign
            }
        })
    }

    /// Signed overflows from the nearest poles at $x<1/2$, $y^2\le(n+1)/4$.
    /// On an integer or half-integer line use bilateral symmetry for the
    /// exact reflection zero and include the regular tail when testing the sign.
    #[cold]
    pub fn pole_window_overflow(x: f64, g: f64, y: f64, order: u64) -> Option<[f64; 2]> {
        let (hi, lo) = HigherPolygamma::split_u64(order + 1);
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
        let half = [(0.5 * hi, 0.0), (0.5 * lo, 0.0)];
        let inverse = [(-hi, 0.0), (-lo, 0.0)];
        let mut normalization = FixedPower::new();
        normalization.base((g, 0.0), (y, 0.0), 0, &half);
        normalization.base((g, 0.0), (-y, 0.0), 0, &half);
        let axis = g == 0.0 || half_line;
        let first = x - g;
        let mut sum = [Wide::new((0.0, 0.0), 0); 2];
        for k in -5..=5 {
            let offset = f64::from(k);
            if offset < first {
                continue;
            }
            let mut pole = normalization;
            pole.base(g.two_sum(offset), (y, 0.0), 0, &inverse);
            let [re, im] = pole.finish_wide();
            sum = [sum[0].plus(re), sum[1].plus(im)];
        }
        if order & 1 == 0 {
            sum = sum.map(Wide::negated);
        }
        Some(reflection_window_signs(
            sum,
            axis,
            order,
            2.0 * WEDGE_MARGIN,
        ))
    }

    /// Compare the reflection and regular contributions in units of $\Gamma(s)|w|^{-s}$.
    fn fourier_wedge(w: (f64, f64), g: f64, y: f64, order: u64, lower: bool) -> Complex<f64> {
        let (hi, lo) = HigherPolygamma::split_u64(order + 1);
        let zero = Wide::new((0.0, 0.0), 0);
        let correction = if y >= (73.0 / 256.0) * (hi + lo) {
            [(zero, zero); 2]
        } else {
            let mut normalization = FixedPower::new();
            let shape = hi.two_sum(lo);
            let (mu, mu_low) = Gamma::correction::<Dekker>(shape.0, shape.1);
            let [c0, c1] = Tables::LOG_ROOT_TWO_PI;
            normalization.base(shape, (0.0, 0.0), 0, &[(-hi, 0.0), (0.5 - lo, 0.0)]);
            let halves = [(0.5 * hi, 0.0), (0.5 * lo, 0.0)];
            normalization.base(w, (y, 0.0), 0, &halves);
            normalization.base(w, (-y, 0.0), 0, &halves);
            for term in [hi, lo, -c0, -c1, -mu, -mu_low] {
                normalization.term(term, 0.0, 0);
            }
            if lower {
                Self::fourier_prefactor(&mut normalization, (hi, lo));
                Self::normalized_fourier_window(g, y, order, &normalization)
            } else {
                Self::q_term_fixed(g, y, order, Some(&normalization), false)
                    .map(|(value, _)| (value, value.size()))
            }
        };
        Self::reflected_wedge_overflow(w, y, order, correction)
    }

    /// Leading Fourier term in `[(Wide, i128); 2]` (mantissa plus exact `i128`
    /// binary exponent shift) for $n \ge 3$ and $y \ge \frac{1}{8}n + 9$, or for
    /// $n = 1, 2$ and $y \ge 9$, with the second harmonic on quarter lines.
    #[cold]
    fn q_term_fixed(
        g: f64,
        y: f64,
        order: u64,
        normalization: Option<&FixedPower>,
        compare_overflows: bool,
    ) -> [(Wide, i128); 2] {
        let s = order + 1;
        let (s_hi, s_lo) = HigherPolygamma::split_u64(s);
        let s_approx = s_hi + s_lo;
        if normalization.is_none()
            && (y >= f64::from_bits(0x4400_0000_0000_0000)
                || Dekker::mul_add(TAU, y, -1.837_877_1 * s_approx) > 1200.0)
        {
            return [(Wide::new((0.0, 0.0), 0), 0), (Wide::new((0.0, 0.0), 0), 0)];
        }
        let harmonic = |index: f64, weight_shift: i128| {
            let mut fixed = normalization.map_or_else(FixedPower::new, |power| *power);
            Self::fourier_prefactor(&mut fixed, (s_hi, s_lo));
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
                    &Self::shift_factors(weight_shift),
                );
            }
            let raw = fixed.finish_wide();
            if compare_overflows && raw.into_iter().any(saturated_for_sum) {
                let recenter = Self::log_shift(fixed.real_exponent_wide());
                fixed.base((1.0, 0.0), (0.0, 0.0), 1, &Self::shift_factors(recenter));
                restore_scales(raw, fixed.finish_wide(), -recenter)
            } else {
                raw.map(|part| (part, 0))
            }
        };
        let mut q_val = harmonic(1.0, 0);
        if g.abs().to_bits() == 0x3fd0_0000_0000_0000 {
            q_val[0] = harmonic(2.0, i128::from(order))[0];
        }
        let neg = |(val, exp): (Wide, i128)| (val.negated(), exp);
        match s & 3 {
            0 => q_val,
            1 => [neg(q_val[1]), q_val[0]],
            2 => [neg(q_val[0]), neg(q_val[1])],
            _ => [q_val[1], neg(q_val[0])],
        }
    }

    /// Fourier coordinates and their error scales in units of the leading Hurwitz term.
    #[cold]
    fn normalized_fourier_window(
        g: f64,
        y: f64,
        order: u64,
        normalization: &FixedPower,
    ) -> [(Wide, Wide); 2] {
        let axis = g == 0.0 || g.abs().to_bits() == 0.5_f64.to_bits();
        let (hi, lo) = HigherPolygamma::split_u64(order);
        let [real, imaginary] = fourier_windows(g, y, order, true);
        let anchor_magnitude = |index| {
            let mut fixed = *normalization;
            let k = f64::from(index);
            let (decay, decay_low) = Dekker::two_product(4.0 * y, k);
            fixed.base((k, 0.0), (0.0, 0.0), 0, &[(hi, 0.0), (lo, 0.0)]);
            fixed.base((0.0, 0.0), (1.0, 0.0), 0, &[(0.0, decay), (0.0, decay_low)]);
            fixed.finish_wide()[0]
        };
        let scale = anchor_magnitude(real.1);
        let [real_zero, imaginary_zero] = [axis && order & 1 == 0, axis && order & 1 != 0];
        let other_scale = if imaginary.1 == real.1 {
            scale
        } else {
            anchor_magnitude(imaginary.1)
        };
        [
            (real.0, scale, real_zero),
            (imaginary.0, other_scale, imaginary_zero),
        ]
        .map(|(part, magnitude, zero)| {
            if zero {
                (part, part)
            } else {
                (part.times(magnitude), magnitude)
            }
        })
    }

    /// Include $s\log(2\pi)$ with the correction to the stored double word of $2\pi$.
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
}

/// Keep coordinates that were already in range, since the shift can
/// push a much smaller coordinate below the fixed exponential's range,
/// retaining the exact `i128` unshift for saturated coordinates.
fn restore_scales(
    [re, im]: [Wide; 2],
    [shifted_re, shifted_im]: [Wide; 2],
    unshift: i128,
) -> [(Wide, i128); 2] {
    [(re, shifted_re), (im, shifted_im)].map(|(raw, shifted)| {
        if saturated_for_sum(raw) {
            (shifted, unshift)
        } else {
            (raw, 0)
        }
    })
}

/// A positive saturation has exponent 2048 before at most 60 bits of
/// attenuation by a non-axis sine or cosine. Smaller phases are folded
/// into the exponent before the saturation check in `FixedPower`.
const fn saturated_for_sum(part: Wide) -> bool {
    part.exponent() >= 1988
}

/// Add two `(Wide, i128)` values with arbitrarily large `i128` binary exponent
/// shifts and round once to `f64`, never truncating exponents to `i64`.
fn add_shifted_round(
    (first, first_shift): (Wide, i128),
    (second, second_shift): (Wide, i128),
) -> f64 {
    let round_one = |val: Wide, shift: i128| {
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
    };
    if first.high() == 0.0 {
        return round_one(second, second_shift);
    }
    if second.high() == 0.0 {
        return round_one(first, first_shift);
    }
    let first_exp = i128::from(first.exponent()) + first_shift;
    let second_exp = i128::from(second.exponent()) + second_shift;
    if first_exp - second_exp > 900 {
        return round_one(first, first_shift);
    }
    if second_exp - first_exp > 900 {
        return round_one(second, second_shift);
    }
    let base = first_exp.min(second_exp);
    let first_off = i64::try_from(first_exp - base).unwrap_or(0);
    let second_off = i64::try_from(second_exp - base).unwrap_or(0);
    let sum = first
        .scale(first_off - first.exponent())
        .plus(second.scale(second_off - second.exponent()));
    round_one(sum, base)
}

/// A separate anchor per coordinate is needed on quarter lines or when the
/// peak harmonic vanishes identically in one coordinate.
fn fourier_windows(g: f64, y: f64, order: u64, split_quarters: bool) -> [(Wide, u32); 2] {
    let (hi, lo) = HigherPolygamma::split_u64(order);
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
        let center = fourier_harmonic(peak, peak, g, y, (hi, lo)).finish_wide();
        if center[0].high() == 0.0 || center[1].high() == 0.0 {
            let alt = if peak > 1
                && fourier_harmonic(peak + 1, peak - 1, 0.0, y, (hi, lo)).finish_wide()[0].round()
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
                let term = fourier_harmonic(alt, k, g, y, (hi, lo)).finish_wide();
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
    let negated = |(value, peak): (Wide, u32)| (value.negated(), peak);
    match order & 3 {
        0 => [negated(im), re],
        1 => [negated(re), negated(im)],
        2 => [im, negated(re)],
        _ => [re, im],
    }
}

/// Normalize one harmonic lattice at its peak, keeping six neighbors on either side.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "At y >= sqrt(n + 1)/2 the rounded harmonic index lies in [1, 2^30]"
)]
fn fourier_window_sum(
    g: f64,
    y: f64,
    order: (f64, f64),
    r: f64,
    first: u32,
    step: u32,
) -> ([Wide; 2], u32) {
    let harmonic =
        |anchor, index, fraction| fourier_harmonic(anchor, index, fraction, y, order).finish_wide();
    let index = Rounding::round((r - f64::from(first)) / f64::from(step)).max(0.0) as u32;
    let guess = first + index * step;
    let peak = if guess > first && harmonic(guess, guess - step, 0.0)[0].round() >= 1.0 {
        guess - step
    } else if harmonic(guess, guess + step, 0.0)[0].round() >= 1.0 {
        guess + step
    } else {
        guess
    };
    let mut sum = harmonic(peak, peak, g);
    for offset in 1..=6 {
        let distance = offset * step;
        let right = harmonic(peak, peak + distance, g);
        let left = if peak > distance {
            harmonic(peak, peak - distance, g)
        } else {
            [Wide::new((0.0, 0.0), 0); 2]
        };
        for (part, (a, b)) in sum.iter_mut().zip(right.into_iter().zip(left)) {
            *part = part.plus(a).plus(b);
        }
    }
    (sum, peak)
}

/// Compare opposite adjacent harmonics before exponentiating their ratio.
fn fourier_pair_sign(peak: u32, step: u32, peak_negative: bool, y: f64, order: (f64, f64)) -> f64 {
    let harmonic = |k| fourier_harmonic(peak, k, 0.0, y, order);
    let right = harmonic(peak + step).real_exponent();
    let left = if peak > step {
        harmonic(peak - step).real_exponent()
    } else {
        f64::NEG_INFINITY
    };
    let (ratio, first, last) = if left > right {
        (left, peak.saturating_sub(2 * step), peak + step)
    } else {
        (right, peak.saturating_sub(step), peak + 2 * step)
    };
    let omitted = |k| {
        if k == 0 {
            0.0
        } else {
            harmonic(k).finish_wide()[0].round()
        }
    };
    let margin = Dekker::mul_add(8.0, omitted(first) + omitted(last), 1.0_f64.scale(-100));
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

/// Fixed logarithm of a Fourier ratio and its phase, normalized at `anchor`.
fn fourier_harmonic(anchor: u32, index: u32, g: f64, y: f64, (hi, lo): (f64, f64)) -> FixedPower {
    let base = f64::from(anchor);
    let target = f64::from(index);
    let decay = Dekker::two_product(4.0 * y, target - base);
    let phase = Dekker::two_product(4.0 * g, target);
    let mut fixed = FixedPower::new();
    fixed.base((base, 0.0), (0.0, 0.0), 0, &[(-hi, 0.0), (-lo, 0.0)]);
    fixed.base((target, 0.0), (0.0, 0.0), 0, &[(hi, 0.0), (lo, 0.0)]);
    fixed.base(
        (0.0, 0.0),
        (1.0, 0.0),
        0,
        &[(phase.0, decay.0), (phase.1, decay.1)],
    );
    fixed
}

/// Independently test the coordinates, retaining the exact reflection zeros.
fn reflection_window_signs([re, im]: [Wide; 2], axis: bool, order: u64, margin: f64) -> [f64; 2] {
    let odd = order & 1 != 0;
    [(re, axis && !odd), (im, axis && odd)].map(|(part, zero)| {
        if zero {
            0.0
        } else if part.size().round() > margin {
            f64::INFINITY.copysign(part.high())
        } else {
            f64::NAN
        }
    })
}
