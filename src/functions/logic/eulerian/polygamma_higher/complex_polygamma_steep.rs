//! Steep-angle overflow sign tests for high-order complex polygamma
//! ($n \ge 16384$, $-1/2 \le x < y/1024$, $y^{2} > 65536s$): Euler–Maclaurin,
//! first-order geometric test, sixteenth-order difference expansion, and
//! demodulated Gauss–Legendre quadrature.
//!
//! The proofs are in `complex_polygamma_steep.md`, certified by
//! `complex_polygamma_higher.py`.

use core::f64::consts::TAU;

use super::{
    Binary, ComplexHigherPolygamma, Dekker, FixedPower, HigherPolygamma, Multiplier, Root,
    Rounding, Tables, WEDGE_MARGIN, Wide,
};

const TIGHT_EM_MARGIN: f64 = f64::from_bits(0x3b50_0000_0000_0000); // 2^-74
const DIRECT_WIDTH: f64 = 3072.0;
/// Smallest height ratio used by the Euler–Maclaurin overflow sign test.
const EM_HEIGHT: f64 = 0.1875;
/// Exact dyadic upper bound $2^{-70}$ on the degree-23 Gauss–Legendre remainder
/// per unit width, $32e^{14}(1/16)^{24}/(1 - 1/16) < 2^{-70}$
/// (`complex_polygamma_steep.md`).
const GAUSS_REMAINDER: f64 = f64::from_bits(0x3b90_0000_0000_0000); // 2^-70

impl ComplexHigherPolygamma {
    /// Steep-wedge cascade (`shifts == 0`, `left == 0`): EM, geometric,
    /// differences, and resonant Hurwitz.
    #[cold]
    pub fn steep_overflow(
        (x, y): ((f64, f64), f64),
        (order, power, width): (u64, (f64, f64), f64),
        phase: [Wide; 2],
        ([qr, qi], correction_error): ([Wide; 2], [f64; 2]),
        certify: &mut impl FnMut([Wide; 2], f64, Option<[f64; 2]>) -> bool,
    ) -> bool {
        let s = power.0 + power.1;
        if y >= EM_HEIGHT * s {
            let ([re, im], tail) = steep_em::<32>(x, y, order, power, phase);
            if certify([re.plus(qr), im.plus(qi)], tail, None) {
                return true;
            }
            let ([real, imag], remainder) = steep_em::<160>(x, y, order, power, phase);
            let errors = correction_error.map(|error| TIGHT_EM_MARGIN + error);
            return certify([real.plus(qr), imag.plus(qi)], remainder, Some(errors));
        }
        let s_wide = Wide::new(power, 0);
        let inv_z = Wide::complex_reciprocal(Wide::new(x, 0), Wide::new((y, 0.0), 0));
        let decay = s_wide.times(inv_z[0]);
        let angle = s_wide.times(inv_z[1]).negated();
        let ([re, im], scale, tail) = steep_geometric(decay, angle, width, phase);
        let errors =
            correction_error.map(|error| Dekker::mul_add(error, scale.round(), WEDGE_MARGIN));
        if certify(
            [re.plus(qr.times(scale)), im.plus(qi.times(scale))],
            tail,
            Some(errors),
        ) {
            return true;
        }
        let harmonic = Wide::new((Rounding::round(angle.round() / TAU), 0.0), 0);
        let [t0, t1, t2] = Tables::TWO_PI_TRIPLE;
        let turn = Wide::new((t0, t1), 0)
            .times(harmonic)
            .plus(Wide::new((t2, 0.0), 0).times(harmonic));
        let slope = [decay.negated(), angle.plus(turn.negated())];
        if let Some(([d_re, d_im], d_tail)) =
            steep_differences(s_wide, inv_z, slope, angle, width, phase)
            && certify(
                [d_re.plus(qr), d_im.plus(qi)],
                d_tail,
                Some(correction_error),
            )
        {
            return true;
        }
        if width > DIRECT_WIDTH
            && let Some((sum, error)) = resonant_hurwitz(
                (x, y),
                width,
                s_wide,
                inv_z,
                slope,
                (angle, harmonic),
                [t0, t1, t2],
            )
        {
            let [rot_re, rot_im] = Wide::complex_product(phase, sum);
            return certify(
                [rot_re.plus(qr), rot_im.plus(qi)],
                error,
                Some(correction_error),
            );
        }
        false
    }

    /// Evaluate $e^z - 1$ after scaling $|z|$ below $1/4$ by `halvings` doublings.
    #[cold]
    pub fn steep_expm1(exponent: [Wide; 2], halvings: i64) -> [Wide; 2] {
        let shift = exponent.map(|coord| coord.scale(-halvings));
        let (mut term, mut expm1) = (shift, shift);
        for k in 2_u8..=20 {
            let denom = Wide::new((f64::from(k), 0.0), 0);
            term = Wide::complex_product(term, shift).map(|coord| coord.over(denom));
            expm1 = [expm1[0].plus(term[0]), expm1[1].plus(term[1])];
        }
        let two = Wide::new((2.0, 0.0), 0);
        for _ in 0..halvings {
            expm1 = Wide::complex_product(expm1, [expm1[0].plus(two), expm1[1]]);
        }
        expm1
    }
}

/// Normalized Euler–Maclaurin approximation with its omitted-tail bound.
fn steep_em<const TERMS: u16>(
    x: (f64, f64),
    y: f64,
    order: u64,
    power: (f64, f64),
    phase: [Wide; 2],
) -> ([Wide; 2], f64) {
    let em = ComplexHigherPolygamma::complex_em::<TERMS>(x.0, x.1, y, order)
        .map(|pair| Wide::new(pair, 0));
    let divisor = Wide::new((power.0, power.1 - 1.0), 0);
    let zr = Wide::new(x, 0).over(divisor);
    let zi = Wide::new((y, 0.0), 0).over(divisor);
    let unit = Wide::complex_product([zr, zi], em);
    let tau_lower = TAU * f64::from_bits(1.0_f64.to_bits() - 256);
    let exponent = 2 * TERMS + 2;
    let ratio = (power.0 + (power.1 + f64::from(exponent))) / (tau_lower * y);
    let tail = Wide::new((ratio, 0.0), 0)
        .power(u64::from(exponent))
        .scale(3)
        .round();
    (Wide::complex_product(phase, unit), tail)
}

/// Geometric approximation with ratio $q=e^{-s/z}$. The approximation and
/// its error are in units scaled by $|1-q|^2$.
fn steep_geometric(
    decay: Wide,
    angle: Wide,
    width: f64,
    phase: [Wide; 2],
) -> ([Wide; 2], Wide, f64) {
    let (decay_hi, decay_lo) = decay.negated().pair(0);
    let (angle_hi, angle_lo) = angle.pair(0);
    let [qr, qi] =
        FixedPower::exponential_wide(&[], &[(decay_hi, angle_hi, 0), (decay_lo, angle_lo, 0)]);
    let real = Wide::new((1.0, 0.0), 0).plus(qr.negated());
    (
        Wide::complex_product(phase, [real, qi]),
        real.times(real).plus(qi.times(qi)),
        7.0 / width,
    )
}

/// Sixteenth-order difference expansion of $\sum_{k\ge0}(z/(z+k))^s$ when
/// $|1-q|L\ge20$, covering detuned steep angles beyond `resonant_hurwitz`.
fn steep_differences(
    s_wide: Wide,
    inv_z: [Wide; 2],
    [neg_decay, delta]: [Wide; 2],
    angle: Wide,
    width: f64,
    phase: [Wide; 2],
) -> Option<([Wide; 2], f64)> {
    let zero = Wide::new((0.0, 0.0), 0);
    let one = Wide::new((1.0, 0.0), 0);
    let bounded_decay = neg_decay.size().round() <= 1.0;
    let [diff, step_q] = if bounded_decay {
        let expm1 = ComplexHigherPolygamma::steep_expm1([neg_decay, delta], 4);
        [
            [expm1[0].negated(), expm1[1].negated()],
            [expm1[0].plus(one), expm1[1]],
        ]
    } else {
        let (decay_hi, decay_lo) = neg_decay.pair(0);
        let (delta_hi, delta_lo) = delta.pair(0);
        let step_q =
            FixedPower::exponential_wide(&[], &[(decay_hi, delta_hi, 0), (decay_lo, delta_lo, 0)]);
        [[one.plus(step_q[0].negated()), step_q[1].negated()], step_q]
    };
    let diff_sq = diff[0].times(diff[0]).plus(diff[1].times(diff[1])).round();
    let rate = 1.0 / width;
    if diff_sq < 400.0 * rate * rate {
        return None;
    }
    let coeffs = steep_coefficients::<19>(s_wide, inv_z, [zero; 2]);
    let mut surj = [0_u64; 16];
    surj[0] = 1;
    let mut poly = [[zero; 2]; 15];
    for (degree, coeff) in coeffs.iter().enumerate().skip(1) {
        let mut prev = surj[0];
        surj[0] = 0;
        for (idx, (slot, target)) in surj.iter_mut().skip(1).zip(&mut poly).enumerate() {
            let cur = *slot;
            let count = u64::try_from(idx + 1).unwrap_or(0) * (cur + prev);
            *slot = count;
            prev = cur;
            if degree >= 2 && count != 0 {
                let weight = Wide::new(HigherPolygamma::split_u64(count), 0);
                *target = [
                    target[0].plus(coeff[0].times(weight)),
                    target[1].plus(coeff[1].times(weight)),
                ];
            }
        }
    }
    let inv_diff = Wide::complex_reciprocal(diff[0], diff[1]);
    let quotient = Wide::complex_product(step_q, inv_diff);
    let mut inner = [zero; 2];
    for term in poly.iter().rev() {
        inner = Wide::complex_product([inner[0].plus(term[0]), inner[1].plus(term[1])], quotient);
    }
    let approx = Wide::complex_product([inner[0].plus(one), inner[1]], inv_diff);
    let inv_diff_f = 1.0 / Root::sqrt(diff_sq);
    let ratio = rate * inv_diff_f;
    let ratio2 = ratio * ratio;
    let ratio4 = ratio2 * ratio2;
    let ratio15 = ratio4 * ratio4 * ratio4 * ratio2 * ratio;
    let bound = if width > DIRECT_WIDTH {
        1.0_f64.scale(31)
    } else {
        1.0_f64.scale(44)
    };
    let arithmetic = if bounded_decay {
        // Retain an absolute phase-reduction bound until dividing by 1 - q.
        let exponent_error = (1.0 + angle.size().round()).scale(-99);
        let q_error = Dekker::mul_add(2.0, exponent_error, 1.0_f64.scale(-91));
        Dekker::mul_add(4.0 * inv_diff_f, q_error, 1.0_f64.scale(-76))
    } else {
        1.0_f64.scale(-40)
    };
    let tail = Dekker::mul_add(bound, ratio15, arithmetic) * inv_diff_f;
    Some((Wide::complex_product(phase, approx), tail))
}

/// Sum the near-resonant ratios by removing one harmonic and integrating the
/// resulting slowly varying function, with three endpoint corrections.
fn resonant_hurwitz(
    (real, imaginary): ((f64, f64), f64),
    width: f64,
    s: Wide,
    inv_z: [Wide; 2],
    [neg_decay, detuning]: [Wide; 2],
    (angle, harmonic): (Wide, Wide),
    [t0, t1, t2]: [f64; 3],
) -> Option<([Wide; 2], f64)> {
    if detuning.size().round() >= 1.0 / 32.0 {
        return None;
    }
    // Cancel s against 2πmy before dividing by y; my is an exact pair.
    let height = Wide::new((imaginary, 0.0), 0);
    let multiple = harmonic.times(height);
    let numerator = s
        .plus(multiple.times(Wide::new((-t0, -t1), 0)))
        .plus(multiple.times(Wide::new((-t2, 0.0), 0)));
    let offset = Wide::new(real, 0).over(height).times(neg_decay);
    let slope = [neg_decay, numerator.over(height).plus(offset)];
    let variation = (real.0 / width).max(slope[1].size().round() * width);
    if variation > 64.0 {
        return None;
    }
    let zero = Wide::new((0.0, 0.0), 0);
    let one = Wide::new((1.0, 0.0), 0);
    let (panels, panel_shift) = if variation <= 16.0 {
        (512, -6)
    } else {
        (1024, -7)
    };
    let step = Wide::new((width, 0.0), panel_shift);
    let mut sum = [zero; 2];
    for panel in 0..panels {
        let center = Wide::new((f64::from(2 * panel + 1), 0.0), 0);
        for &[rh, rl, wh, wl] in Tables::POLYGAMMA_HIGHER_GAUSS12 {
            let root = Wide::new((rh, rl), 0);
            let weight = Wide::new((wh, wl), 0);
            for node in [root.negated(), root] {
                let t = center.plus(node).times(step);
                // Form the logarithm after removing its large linear phase.
                let w = inv_z.map(|coord| coord.times(t).negated());
                let mut power = Wide::complex_product(w, w);
                let mut log = [zero; 2];
                for j in 2_u8..=32 {
                    let divisor = Wide::new((f64::from(j), 0.0), 0);
                    log = [
                        log[0].plus(power[0].over(divisor)),
                        log[1].plus(power[1].over(divisor)),
                    ];
                    power = Wide::complex_product(power, w);
                }
                let exponent = [
                    log[0].times(s).plus(slope[0].times(t)),
                    log[1].times(s).plus(slope[1].times(t)),
                ];
                let [re, im] = ComplexHigherPolygamma::steep_expm1(exponent, 13);
                sum = [
                    sum[0].plus(re.plus(one).times(weight)),
                    sum[1].plus(im.times(weight)),
                ];
            }
        }
    }
    sum = [sum[0].times(step).plus(one.scale(-1)), sum[1].times(step)];
    let [_, linear, _, cubic, _, quintic] = steep_coefficients::<6>(s, inv_z, slope);
    for (coefficient, divisor) in [(linear, -12.0), (cubic, 120.0), (quintic, -252.0)] {
        let denom = Wide::new((divisor, 0.0), 0);
        for (value, coeff) in sum.iter_mut().zip(coefficient) {
            *value = value.plus(coeff.over(denom));
        }
    }
    let r = 2048.0 / width;
    let r2 = r * r;
    let slope_error = (1.0 + angle.size().round()).scale(-101);
    let quadrature = width * Dekker::mul_add(width, slope_error, 1.0_f64.scale(-69));
    let [re, im] = sum.map(Wide::round);
    let rotation = Root::sqrt(Dekker::mul_add(re, re, im * im)).scale(-89);
    let error = Dekker::mul_add(
        width,
        GAUSS_REMAINDER,
        (r2 * r2 * r2 * r).scale(-32) + quadrature + rotation + 1.0_f64.scale(-119),
    );
    Some((sum, error))
}

/// Taylor coefficients of the Hurwitz ratio with the supplied linear log term.
fn steep_coefficients<const N: usize>(
    s: Wide,
    inv_z: [Wide; 2],
    slope: [Wide; 2],
) -> [[Wide; 2]; N] {
    let zero = Wide::new((0.0, 0.0), 0);
    let mut log_derivative = [[zero; 2]; N];
    let neg_inv = inv_z.map(Wide::negated);
    let mut neg_power = neg_inv;
    for (idx, term) in log_derivative.iter_mut().enumerate() {
        *term = if idx == 0 {
            slope
        } else {
            neg_power.map(|part| part.times(s))
        };
        neg_power = Wide::complex_product(neg_power, neg_inv);
    }
    let mut coeffs = [[zero; 2]; N];
    if let Some(constant) = coeffs.first_mut() {
        *constant = [Wide::new((1.0, 0.0), 0), zero];
    }
    for degree in 1..N {
        let mut sum = [zero; 2];
        for (term, prev) in log_derivative
            .iter()
            .zip(coeffs.get(..degree).unwrap_or(&[]).iter().rev())
        {
            let prod = Wide::complex_product(*term, *prev);
            sum = [sum[0].plus(prod[0]), sum[1].plus(prod[1])];
        }
        let denom = Wide::new((f64::from(u8::try_from(degree).unwrap_or(1)), 0.0), 0);
        if let Some(target) = coeffs.get_mut(degree) {
            *target = sum.map(|part| part.over(denom));
        }
    }
    coeffs
}
