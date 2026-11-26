//! Signed overflow for the high-order Hurwitz sum where its terms decay
//! geometrically. Steep-angle tests live in `complex_polygamma_steep.rs`.
//! The component tests are proved in `complex_polygamma_overflow.md`.

use crate::types::Complex;

use super::{
    Binary, ComplexHigherPolygamma, Dekker, FixedPower, HigherPolygamma, Multiplier, Root, Wide,
};

/// Absolute error allowance in units of the leading term's magnitude.
pub const WEDGE_MARGIN: f64 = f64::from_bits(0x3d40_0000_0000_0000); // 2^-43
const LONG_SUM_MARGIN: f64 = f64::from_bits(0x3d60_0000_0000_0000); // 2^-41
const ORIENTED_MARGIN: f64 = f64::from_bits(0x3a70_0000_0000_0000); // 2^-88
const DIRECT_WIDTH: f64 = 3072.0;
const EXTENDED_SHIFTS: i32 = 32_760;
const FINE_WIDTH: f64 = 32768.0;
const FINE_SHIFTS: i32 = 393_216;
/// Smallest height ratio used by the Euler–Maclaurin overflow sign test.
const EM_HEIGHT: f64 = 0.1875;

impl ComplexHigherPolygamma {
    /// Certify each signed overflow for $n \ge 16384$ and
    /// $\frac{1}{2}\sqrt{n + 1} < |z| < 9 + \frac{11}{32}(n + 1)$.
    /// Also used on $-1/2\le x<1/2$ below the upper Fourier cutoff.
    #[cold]
    pub fn complex_wedge_overflow(
        x: f64,
        y: f64,
        order: u64,
        half_line_fourier: bool,
    ) -> Complex<f64> {
        let sign = if order & 1 != 0 { 1.0 } else { -1.0 };
        let [re, im] = if order & 1 != 0 && x.to_bits() == y.to_bits() {
            // The leading term is on an axis. Determine the other sign using
            // the first nonzero term as the scale of that component.
            let quarter = ((order + 1) >> 1) & 3;
            let real_axis = quarter & 1 == 0;
            let [re, im] = overflow_components(
                x.two_sum(1.0),
                y,
                order,
                if real_axis { 2 } else { 1 },
                None,
                0.0,
            );
            let major = if matches!(quarter, 1 | 2) {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
            if real_axis { [major, im] } else { [re, major] }
        } else {
            let mask = if half_line_fourier {
                1 << (order & 1)
            } else {
                0b11
            };
            overflow_components((x, 0.0), y, order, mask, None, 0.0)
        };
        let mut result = Complex {
            re: sign * re,
            im: sign * im,
        };
        if !half_line_fourier && x.to_bits() == 0.5_f64.to_bits() {
            let odd = order & 1 != 0;
            let part = if odd { &mut result.re } else { &mut result.im };
            if part.is_nan() {
                let [real, imaginary] = Self::fourier_window_overflow(0.5, y, order, false);
                *part = if odd { real } else { imaginary };
            }
        }
        result
    }

    /// Reflection in the wedge with the Fourier term in units of the leading Hurwitz term.
    #[cold]
    pub fn reflected_wedge_overflow(
        x: (f64, f64),
        y: f64,
        order: u64,
        [(real, real_scale), imaginary]: [(Wide, Wide); 2],
    ) -> Complex<f64> {
        let [re, im] = overflow_components(
            x,
            y,
            order,
            0b11,
            Some([(real.negated(), real_scale), imaginary]),
            0.0,
        );
        Complex { re: -re, im }
    }

    /// Sum the Hurwitz terms in both directions from the nearest pole.
    #[cold]
    pub fn lower_wedge_overflow(x: f64, g: f64, y: f64, order: u64) -> [f64; 2] {
        let odd = order & 1 != 0;
        let axis = g == 0.0 || g.abs().to_bits() == 0.5_f64.to_bits();
        let mask = if axis { 1 << u32::from(!odd) } else { 0b11 };
        let [re, im] = overflow_components((g, 0.0), y, order, mask, None, g - x);
        if odd {
            [re, if axis { 0.0 } else { im }]
        } else {
            [if axis { 0.0 } else { -re }, -im]
        }
    }

    /// Shifted Hurwitz terms in units of the leading magnitude. Keep the
    /// leading phase in the ratio unless the sum uses its final orientation.
    #[cold]
    pub fn hurwitz_terms(
        x: (f64, f64),
        y: f64,
        power: (f64, f64),
        oriented: bool,
    ) -> impl Fn(i32) -> [Wide; 2] {
        let factors = [(-power.0, 0.0), (-power.1, 0.0)];
        let mut anchor = FixedPower::new();
        if oriented {
            let halves = [(0.5 * power.0, 0.0), (0.5 * power.1, 0.0)];
            anchor.base(x, (y, 0.0), 0, &halves);
            anchor.base(x, (-y, 0.0), 0, &halves);
        } else {
            anchor.base(x, (y, 0.0), 0, &[(power.0, 0.0), (power.1, 0.0)]);
        }
        move |k| {
            let mut term = anchor;
            let (high, low) = x.0.two_sum(f64::from(k));
            term.base((high, low + x.1), (y, 0.0), 0, &factors);
            term.finish_wide()
        }
    }
}

/// Test overflow in units of $n!|z|^{-s}$, returning NaN for uncertified components.
fn overflow_components(
    x: (f64, f64),
    y: f64,
    order: u64,
    mut mask: u8,
    correction: Option<[(Wide, Wide); 2]>,
    left: f64,
) -> [f64; 2] {
    let power = HigherPolygamma::split_u64(order + 1);
    let s = power.0 + power.1;
    let (mut shifts, sum_margin) = match x.0 {
        real if real >= y => (48, WEDGE_MARGIN),
        real if real >= y * 0.0625 => (256, WEDGE_MARGIN),
        real if s <= 32_768.0 || real >= y / 256.0 || y * y <= 4096.0 * s => (2048, WEDGE_MARGIN),
        real if y < EM_HEIGHT * s && (real >= y / 1024.0 || y * y <= 65_536.0 * s) => {
            (8192, LONG_SUM_MARGIN)
        }
        _ => (0, WEDGE_MARGIN),
    };
    let mut overflow = [f64::NAN; 2];
    let mut margins = [if left > 0.0 {
        2.0 * sum_margin
    } else {
        sum_margin
    }; 2];
    if let Some(parts) = correction {
        // The sum of the absolute Hurwitz term magnitudes is below 2^32.
        for (bit, (((part, scale), out), margin)) in [1, 2]
            .into_iter()
            .zip(parts.into_iter().zip(&mut overflow).zip(&mut margins))
        {
            let error = scale.scale(-40);
            let guard = Wide::new((-8_589_934_592.0, 0.0), 0);
            if part.size().plus(error.negated()).plus(guard).high() > 0.0 {
                *out = f64::INFINITY.copysign(part.high());
                mask &= !bit;
            } else {
                *margin += error.round();
            }
        }
    }
    if mask == 0 {
        return overflow;
    }
    let phase = wedge_phase(x, y, power);
    let correction_error = correction.map_or([0.0; 2], |parts| {
        parts.map(|(_, scale)| scale.scale(-39).round())
    });
    let mut certify = |parts: [Wide; 2], tail: f64, errors: Option<[f64; 2]>| {
        for (bit, ((part, out), margin)) in [1, 2].into_iter().zip(
            parts
                .into_iter()
                .zip(&mut overflow)
                .zip(errors.unwrap_or(margins)),
        ) {
            if mask & bit != 0 && part.round().abs() > tail + margin {
                *out = f64::INFINITY.copysign(part.high());
                mask &= !bit;
            }
        }
        mask == 0
    };
    let [qr, qi] = correction.map_or_else(
        || [Wide::new((0.0, 0.0), 0); 2],
        |parts| parts.map(|(value, _)| value),
    );
    let rotate_and_correct = |ratios| {
        let [re, im] = Wide::complex_product(phase, ratios);
        [re.plus(qr), im.plus(qi)]
    };
    if shifts == 0 {
        let width = y / Root::sqrt(s);
        if left == 0.0
            && ComplexHigherPolygamma::steep_overflow(
                (x, y),
                (order, power, width),
                phase,
                ([qr, qi], correction_error),
                &mut certify,
            )
        {
            return overflow;
        }
        shifts = if width <= DIRECT_WIDTH {
            EXTENDED_SHIFTS
        } else if width <= FINE_WIDTH && left == 0.0 {
            FINE_SHIFTS
        } else {
            return overflow;
        };
    }
    direct_overflow(
        x,
        y,
        order + 1,
        left,
        (shifts, sum_margin),
        correction,
        |sum, tail, errors| {
            let parts = if errors.is_some() {
                sum
            } else {
                rotate_and_correct(sum)
            };
            certify(parts, tail, errors)
        },
    );
    overflow
}

/// Retry uncertain signs with integer powers or term-wise phase reduction.
fn direct_overflow(
    x: (f64, f64),
    y: f64,
    exponent: u64,
    left: f64,
    (shifts, min_tail): (i32, f64),
    correction: Option<[(Wide, Wide); 2]>,
    mut certify: impl FnMut([Wide; 2], f64, Option<[f64; 2]>) -> bool,
) {
    let power = HigherPolygamma::split_u64(exponent);
    let s = power.0 + power.1;
    let geometry = (x.0, y, s, left);
    let fine_only = shifts == FINE_SHIFTS;
    if !fine_only {
        let ratio = ComplexHigherPolygamma::hurwitz_terms(x, y, power, false);
        let unit = [Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
        let extra_margin = if shifts == EXTENDED_SHIFTS {
            16.0 * LONG_SUM_MARGIN
        } else {
            0.0
        };
        if sum_overflow::<false>(geometry, (shifts, min_tail), unit, ratio, |sum, tail, _| {
            certify(sum, tail + extra_margin, None)
        }) {
            return;
        }
    }
    let retry_shifts = if shifts == 48 { 64 } else { shifts };
    if exponent <= 1_u64 << 40
        && correction.is_none_or(|parts| {
            parts.into_iter().all(|(value, error_scale)| {
                value.size().plus(error_scale.scale(-40)).round()
                    < f64::from_bits(0x39b0_0000_0000_0000) // 2^-100
            })
        })
    {
        let (real, imag) = (Wide::new(x, 0), Wide::new((y, 0.0), 0));
        let reciprocal_power = |k| {
            let shifted = real.plus(Wide::new((f64::from(k), 0.0), 0));
            let inverse = Wide::complex_reciprocal(shifted, imag);
            Wide::complex_power(inverse, exponent)
        };
        let leading = reciprocal_power(0);
        let scale = -leading
            .into_iter()
            .filter(|v| v.high() != 0.0)
            .map(Wide::exponent)
            .max()
            .unwrap_or(0);
        let margin = s.scale(if fine_only { -81 } else { -84 });
        if sum_overflow::<false>(
            geometry,
            (retry_shifts, margin.scale(-2)),
            leading.map(|v| v.scale(scale)),
            |k| reciprocal_power(k).map(|v| v.scale(scale)),
            |sum, tail, _| certify(sum, tail, Some([margin; 2])),
        ) {
            return;
        }
    }
    if !fine_only && correction.is_none() {
        let oriented = ComplexHigherPolygamma::hurwitz_terms(x, y, power, true);
        let _ = sum_overflow::<true>(
            geometry,
            (retry_shifts, ORIENTED_MARGIN),
            oriented(0),
            oriented,
            |sum, tail, sizes| {
                certify(
                    sum,
                    tail,
                    Some(sizes.map(|v| v.scale(-49) + ORIENTED_MARGIN)),
                )
            },
        );
    }
}

/// Walk the terms and bound each uncomputed tail by the first term and an integral.
fn sum_overflow<const TRACK_MAGNITUDES: bool>(
    (x, y, s, left): (f64, f64, f64, f64),
    (shifts, min_tail): (i32, f64),
    mut total: [Wide; 2],
    ratio: impl Fn(i32) -> [Wide; 2],
    mut certify: impl FnMut([Wide; 2], f64, [f64; 2]) -> bool,
) -> bool {
    let mut sizes = if TRACK_MAGNITUDES {
        total.map(|part| part.size().round())
    } else {
        [0.0; 2]
    };
    let accumulate = |sum: &mut [Wide; 2], parts: [Wide; 2], magnitudes: &mut [f64; 2]| {
        for ((value, part), size) in sum.iter_mut().zip(parts).zip(magnitudes) {
            *value = value.plus(part);
            if TRACK_MAGNITUDES {
                *size += part.size().round();
            }
        }
    };
    for k in 1..=shifts {
        let [re, im] = ratio(k);
        let factor = |real| match shifts {
            48 | 64 => 4.0,
            256 => 16.0,
            _ => 4.0 * Dekker::mul_add(y / s, y / real, 1.0 + real / s),
        };
        let distance = f64::from(k);
        let mut tail = factor(x + distance) * re.size().round().max(im.size().round());
        let opposite = (distance <= left).then(|| ratio(-k));
        if let Some([a, b]) = opposite {
            tail = Dekker::mul_add(
                factor(distance - x),
                a.size().round().max(b.size().round()),
                tail,
            );
        }
        if certify(total, tail, sizes) {
            return true;
        }
        if tail <= min_tail {
            break;
        }
        accumulate(&mut total, [re, im], &mut sizes);
        if let Some([a, b]) = opposite {
            accumulate(&mut total, [a, b], &mut sizes);
        }
    }
    false
}

/// Subtract conjugate logarithms before exponentiation to keep only the phase.
fn wedge_phase(x: (f64, f64), y: f64, power: (f64, f64)) -> [Wide; 2] {
    let (half_high, half_low) = (0.5 * power.0, 0.5 * power.1);
    let mut fixed = FixedPower::new();
    fixed.base(x, (y, 0.0), 0, &[(-half_high, 0.0), (-half_low, 0.0)]);
    fixed.base(x, (-y, 0.0), 0, &[(half_high, 0.0), (half_low, 0.0)]);
    let (quadrant, angle) = fixed.phase_quadrant();
    if angle.size().round() < 1.0_f64.scale(-58) {
        // Keep the full fixed-point displacement when the angle is almost on an axis.
        return fixed.finish_wide();
    }
    let [cosine_m1, sine] =
        ComplexHigherPolygamma::steep_expm1([Wide::new((0.0, 0.0), 0), angle], 4);
    let cosine = cosine_m1.plus(Wide::new((1.0, 0.0), 0));
    match quadrant {
        0 => [cosine, sine],
        1 => [sine.negated(), cosine],
        2 => [cosine.negated(), sine.negated()],
        _ => [sine, cosine.negated()],
    }
}
