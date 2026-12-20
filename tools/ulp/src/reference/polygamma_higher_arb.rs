//! Arb evaluation kernels and mixed magnitudes for general-order polygamma
//! ($n \ge 3$, `polygamma_higher.md`, `complex_polygamma_higher.md`,
//! `complex_polygamma_overflow.md`).

use core::{array::from_fn, f64::consts::TAU};

use super::{Ball, Disc};

const INTEGERS: f64 = f64::from_bits(0xc330_0000_0000_0000);
const BRIDGED_ORDER: u64 = 16_384;
const FLINT_ORDER_LIMIT: u64 = 1024;

/// Arb building blocks shared by the real and complex higher-order polygamma
/// references.
pub struct HigherPolygammaArb;

impl HigherPolygammaArb {
    /// Right-half-plane $\psi^{(n)}(\text{re} + iy)$ ($\text{re} \ge 1/2$, $n \ge 3$).
    pub fn rhp(
        order: u64,
        re: &Ball,
        y: &Ball,
        approx_re: f64,
        approx_y: f64,
        working: i64,
    ) -> Disc {
        let s = order + 1;
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "Float radius check"
        )]
        let s_f = s as f64;
        let rad = (11.0 / 32.0_f64).mul_add(s_f, 9.0);
        let z = Disc::from_balls(re, y);
        if order < FLINT_ORDER_LIMIT
            || ((BRIDGED_ORDER..65_536).contains(&order)
                && !Self::hypot_ge(approx_re, approx_y, rad))
        {
            return z.polygamma_u64(order, working);
        }
        let odd = order & 1 != 0;
        if odd
            && approx_y > 0.0
            && approx_re.to_bits() == approx_y.to_bits()
            && re.add(&y.neg(), 2200).below_shift(-2150)
        {
            let shifted = re.add_u64(1, working);
            let tail = Self::rhp(order, &shifted, y, approx_re + 1.0, approx_y, working);
            return Self::pole(order, approx_re, approx_y, working).add(&tail, working);
        }
        if Self::hypot_ge(approx_re, approx_y, rad)
            || (order >= 32_768 && approx_y >= (3.0 / 16.0) * s_f)
        {
            let em = em_unit_arb(order, &z, working);
            return log_factorial_scale(order, &z, order, &em, odd, working);
        }
        let ln_z = z.ln(working);
        let s_ball = Ball::of_u64(s);
        if order >= 32_768
            && approx_re < approx_y / 1024.0
            && approx_y < (3.0 / 16.0) * s_f
            && approx_y * approx_y > 65_536.0 * s_f
            && let Some(unit) = steep_delta8_arb(s, &z, approx_y, working)
        {
            return log_factorial_scale(s, &z, s, &unit, odd, working);
        }
        if order >= BRIDGED_ORDER {
            let unit = bridged_unit(order, re, y, &ln_z, &s_ball, (approx_re, approx_y), working);
            return log_factorial_scale(s, &z, s, &unit, odd, working);
        }
        let mut unit = Disc::of(1.0, 0.0);
        let mut k = 1_u64;
        loop {
            #[expect(
                clippy::as_conversions,
                clippy::cast_precision_loss,
                reason = "Shift counter k <= 5641"
            )]
            let cur_re = approx_re + (k as f64);
            let zk = Disc::from_balls(&re.add_u64(k, working), y);
            let ratio_pow = zk
                .ln(working)
                .neg()
                .add(&ln_z, working)
                .mul_ball(&s_ball, working)
                .exp(working);
            if Self::hypot_ge(cur_re, approx_y, rad) {
                let em = em_unit_arb(order, &zk, working);
                let w_over_n = zk.mul_ball(&Ball::of_u64(order).inv(working), working);
                let tail = ratio_pow.mul(&w_over_n, working).mul(&em, working);
                unit = unit.add(&tail, working);
                break;
            }
            let tiny = ratio_pow.abs(working).below_shift(-(working + 24));
            unit = unit.add(&ratio_pow, working);
            if tiny {
                break;
            }
            k += 1;
        }
        log_factorial_scale(s, &z, s, &unit, odd, working)
    }

    /// $(-1)^{n + 1}n!(a + iy)^{-(n + 1)}$ via $\ln\Gamma(n + 1)$ and `Disc::exp`.
    pub fn pole(order: u64, a: f64, y: f64, working: i64) -> Disc {
        let s = order + 1;
        let z = Disc::of(a, y);
        if order & 1 != 0 && y > 0.0 && a.abs().to_bits() == y.to_bits() {
            let abs_z = Disc::from_balls(&z.abs(working), &Ball::of(0.0));
            let magnitude =
                log_factorial_scale(s, &abs_z, s, &Disc::of(1.0, 0.0), true, working).real();
            let quarter = (s >> 1) * if a < 0.0 { 3 } else { 1 };
            let zero = Ball::of(0.0);
            return match quarter & 3 {
                0 => Disc::from_balls(&magnitude, &zero),
                1 => Disc::from_balls(&zero, &magnitude.neg()),
                2 => Disc::from_balls(&magnitude.neg(), &zero),
                _ => Disc::from_balls(&zero, &magnitude),
            };
        }
        log_factorial_scale(s, &z, s, &Disc::of(1.0, 0.0), order & 1 != 0, working)
    }

    /// Height of the upper Fourier region.
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "Float threshold n / 8 + 9"
    )]
    pub const fn fourier_height(order: u64) -> f64 {
        0.125_f64.mul_add(order as f64, 9.0)
    }

    /// The independently resolved component on $1/2 + iy$.
    pub fn half_line_fourier(order: u64, y: f64, working: i64) -> Ball {
        let trig = Self::q_series(order, 0.5, y, working);
        (if order & 1 != 0 {
            trig.real()
        } else {
            trig.imag()
        })
        .scale(-1)
    }

    /// Fourier $q$-series in the upper region, or a window around its largest
    /// harmonic for $n\ge16384$ and $y\ge\tfrac{1}{2}\sqrt{n+1}$.
    pub fn q_series(order: u64, g: f64, y: f64, working: i64) -> Disc {
        let s = order + 1;
        let two_pi = Ball::pi(working).scale(1);
        let ln_tp = Disc::from_balls(&two_pi, &Ball::of(0.0)).ln(working).real();
        let s_ln_tp = ln_tp.mul(&Ball::of_u64(s), working);
        let mut sum = Disc::of(0.0, 0.0);
        let lower_window = y < Self::fourier_height(order);
        let (first, last) = if lower_window {
            #[expect(
                clippy::as_conversions,
                clippy::cast_precision_loss,
                clippy::cast_sign_loss,
                clippy::cast_possible_truncation,
                reason = "The finite harmonic index is in [1, 2^30]"
            )]
            let center = ((order as f64) / (TAU * y)).round().max(1.0) as u64;
            (center.saturating_sub(10).max(1), center + 11)
        } else {
            (1, 16)
        };
        let axis = g == 0.0 || g.abs().to_bits() == 0.5_f64.to_bits();
        let quarter = g.abs().to_bits() == 0.25_f64.to_bits();
        let mut tail = [Ball::of(0.0), Ball::of(0.0)];
        for k in first..=last {
            let kf = Ball::of_u64(k);
            let decay = two_pi
                .mul(&Ball::of(-y), working)
                .mul(&kf, working)
                .add(&s_ln_tp, working);
            let k_ln = if k == 1 {
                Ball::of(0.0)
            } else {
                Disc::from_balls(&kf, &Ball::of(0.0))
                    .ln(working)
                    .real()
                    .mul(&Ball::of_u64(order), working)
            };
            let radius = decay.add(&k_ln, working).exp(working);
            if lower_window {
                if quarter {
                    if (k <= first + 1 && k >= 3) || k >= last - 1 {
                        let [even, odd] = &mut tail;
                        let bound = if k & 1 == 0 { even } else { odd };
                        *bound = bound.add(&radius, working);
                    }
                } else if (k == first && first > 1) || k == last {
                    tail[0] = tail[0].add(&radius, working);
                }
            }
            let turns = Ball::of(g).mul(&kf, working).scale(1);
            let sine = Disc::from_balls(&turns, &Ball::of(0.0))
                .sin_pi(working)
                .real();
            let cosine = Disc::from_balls(&turns.add(&Ball::of(0.5), working), &Ball::of(0.0))
                .sin_pi(working)
                .real();
            let term = Disc::from_balls(&radius.mul(&cosine, working), &radius.mul(&sine, working));
            let tiny = !lower_window && k > 1 && term.abs(working).below_shift(-(working + 24));
            sum = sum.add(&term, working);
            if tiny {
                break;
            }
        }
        if lower_window {
            let [mut real, mut imaginary] = [sum.real(), sum.imag()];
            let [even, odd] = tail;
            real.add_error(&even);
            if !axis {
                imaginary.add_error(if quarter { &odd } else { &even });
            }
            sum = Disc::from_balls(&real, &imaginary);
        }
        match s & 3 {
            0 => sum,
            1 => Disc::from_balls(&sum.imag().neg(), &sum.real()),
            2 => sum.neg(),
            _ => Disc::from_balls(&sum.imag(), &sum.real().neg()),
        }
    }

    /// Mixed magnitude $S_{n}(x + iy)$ ($y > 0$, $n \ge 3$) in `Ball`.
    pub fn complex_mag(order: u64, x: f64, y: f64, working: i64) -> Ball {
        if x >= 0.5 {
            return rhp_higher_mag(order, &Ball::of(x), x, y, working);
        }
        let q_thresh = Self::fourier_height(order);
        let g = if x <= INTEGERS { 0.0 } else { x - x.round() };
        let u = Ball::of(1.0).add(&Ball::of(-x), working);
        let refl = rhp_higher_mag(order, &u, 1.0 - x, y, working);
        if y >= q_thresh {
            let trig = Self::q_series(order, g, y, working).abs(working);
            return refl.add(&trig, working);
        }
        let pole = Self::pole(order, g, y, working).abs(working);
        let gp = Ball::of(1.0).add(&Ball::of(g), working);
        let gm = Ball::of(1.0).add(&Ball::of(-g), working);
        let pos = rhp_higher_mag(order, &gp, 1.0 + g, y, working);
        let neg = rhp_higher_mag(order, &gm, 1.0 - g, y, working);
        refl.add(&pole, working)
            .add(&pos, working)
            .add(&neg, working)
    }

    /// Overflow-safe test $\sqrt{a^2 + y^2} \ge r$ for $a, y \ge 0$ and $r > 0$.
    pub fn hypot_ge(a: f64, y: f64, rad: f64) -> bool {
        if a >= rad || y >= rad {
            return true;
        }
        let inv = 1.0 / rad;
        let (ar, yr) = (a * inv, y * inv);
        ar.mul_add(ar, yr * yr) >= 1.0
    }
}

/// Eighth-order steep-angle difference expansion in `Disc` with certified
/// remainder ball (`complex_polygamma_overflow.md`).
fn steep_delta8_arb(s: u64, z: &Disc, approx_y: f64, working: i64) -> Option<Disc> {
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "Upper bound on sqrt(s) / y with slack for rounding"
    )]
    let s_f = s as f64;
    let rate_upper = (s_f * (1.0 + 1e-12)).sqrt() / approx_y;
    let s_ball = Ball::of_u64(s);
    let inv_z = z.inv(working);
    let step_q = inv_z.mul_ball(&s_ball.neg(), working).exp(working);
    let diff = Disc::of(1.0, 0.0).add(&step_q.neg(), working);
    let diff_abs = diff.abs(working);
    let inv_diff_abs = diff_abs.inv(working);
    let ratio = Ball::of(rate_upper).mul(&inv_diff_abs, working);
    if !ratio.mul(&Ball::of(20.0), working).below_shift(0) {
        return None;
    }
    let mut derivs = from_fn::<_, 8, _>(|_| Disc::of(0.0, 0.0));
    let mut z_pow = inv_z.sqr(working);
    for (idx, slot) in derivs.iter_mut().enumerate() {
        let scaled = z_pow.mul_ball(&s_ball, working);
        *slot = if idx & 1 == 1 { scaled.neg() } else { scaled };
        z_pow = z_pow.mul(&inv_z, working);
    }
    let mut coeffs = from_fn::<_, 10, _>(|_| Disc::of(0.0, 0.0));
    coeffs[0] = Disc::of(1.0, 0.0);
    for degree in 2_usize..=9 {
        let mut acc = Disc::of(0.0, 0.0);
        for (slot, prev) in derivs
            .iter()
            .zip(coeffs.get(..=degree - 2).unwrap_or(&[]).iter().rev())
        {
            acc = acc.add(&slot.mul(prev, working), working);
        }
        let inv_deg = Ball::of_u64(u64::try_from(degree).unwrap_or(1)).inv(working);
        if let Some(target) = coeffs.get_mut(degree) {
            *target = acc.mul_ball(&inv_deg, working);
        }
    }
    let mut surj = [0_u64; 8];
    surj[0] = 1;
    let mut poly = from_fn::<_, 7, _>(|_| Disc::of(0.0, 0.0));
    for (degree, coeff) in coeffs.iter().enumerate().skip(1) {
        let mut prev = surj[0];
        surj[0] = 0;
        for (idx, (slot, target)) in surj.iter_mut().skip(1).zip(&mut poly).enumerate() {
            let cur = *slot;
            let count = u64::try_from(idx + 1).unwrap_or(0) * (cur + prev);
            *slot = count;
            prev = cur;
            if degree >= 2 && count != 0 {
                *target = target.add(&coeff.mul_ball(&Ball::of_u64(count), working), working);
            }
        }
    }
    let inv_diff = diff.inv(working);
    let quotient = step_q.mul(&inv_diff, working);
    let mut inner = Disc::of(0.0, 0.0);
    for term in poly.iter().rev() {
        inner = inner.add(term, working).mul(&quotient, working);
    }
    let approx = inner
        .add(&Disc::of(1.0, 0.0), working)
        .mul(&inv_diff, working);
    let bound = if approx_y >= 2048.0 * s_f.sqrt() {
        2200.0
    } else {
        18_000.0
    };
    let ratio2 = ratio.sqr(working);
    let ratio4 = ratio2.sqr(working);
    let rem = ratio4
        .mul(&ratio2, working)
        .mul(&ratio, working)
        .mul(&inv_diff_abs, working)
        .mul(&Ball::of(bound), working);
    let [mut real, mut imag] = [approx.real(), approx.imag()];
    real.add_error(&rem);
    imag.add_error(&rem);
    Some(Disc::from_balls(&real, &imag))
}

/// $(-1)^{n + 1}\Gamma(m)z^{-p}U$ evaluated via $\ln\Gamma$ and `Disc::exp`.
fn log_factorial_scale(
    m: u64,
    z: &Disc,
    power: u64,
    unit: &Disc,
    order_odd: bool,
    working: i64,
) -> Disc {
    let lg = Ball::of_u64(m).lgamma(working);
    let p_ball = Ball::of_u64(power);
    let scale = Disc::from_balls(&lg, &Ball::of(0.0))
        .add(&z.ln(working).mul_ball(&p_ball.neg(), working), working)
        .exp(working);
    let val = scale.mul(unit, working);
    if order_odd { val } else { val.neg() }
}

/// Bridged unit factor for $n \ge 2^{14}$ off the Euler–Maclaurin region: the
/// first terms of $\sum_{k \ge 1}(z/(z + k))^{s}$ until the term or the
/// remainder falls below $2^{-\text{working} - 48}$ (`polygamma_higher.md`).
fn bridged_unit(
    order: u64,
    re: &Ball,
    y: &Ball,
    ln_z: &Disc,
    s_ball: &Ball,
    (approx_re, approx_y): (f64, f64),
    working: i64,
) -> Disc {
    let s = order + 1;
    let terms = if approx_re >= approx_y {
        128
    } else if approx_re >= approx_y / 16.0 {
        2048
    } else {
        32_768
    };
    let mut unit = Disc::of(1.0, 0.0);
    for k in 1..=terms {
        let shifted = re.add_u64(k, working);
        let zk = Disc::from_balls(&shifted, y);
        let term = zk
            .ln(working)
            .neg()
            .add(ln_z, working)
            .mul_ball(s_ball, working)
            .exp(working);
        let magnitude = term.abs(working);
        unit = unit.add(&term, working);
        if k == terms || magnitude.below_shift(-(working + 48)) {
            let length = zk.abs(working);
            let denominator = shifted.mul(&Ball::of_u64(s - 2), working);
            let tail = magnitude.mul(
                &length.sqr(working).mul(&denominator.inv(working), working),
                working,
            );
            let [mut real, mut imaginary] = [unit.real(), unit.imag()];
            real.add_error(&tail);
            imaginary.add_error(&tail);
            unit = Disc::from_balls(&real, &imaginary);
            break;
        }
    }
    unit
}

/// Euler–Maclaurin factor $E_{J}(n, z)$ in `Disc` for $n \ge 1024$ and $|z| \ge R_{n}$.
fn em_unit_arb(order: u64, z: &Disc, working: i64) -> Disc {
    let inv_z = z.inv(working);
    let inv_two_pi = Ball::pi(working).scale(1).inv(working);
    let q_sq = inv_z.mul_ball(&inv_two_pi, working).sqr(working);
    let half_n = Ball::of_u64(order).scale(-1);
    let mut acc = Disc::of(1.0, 0.0).add(&inv_z.mul_ball(&half_n, working), working);
    let mut prod = Disc::of(1.0, 0.0);
    for j in 1..=220_u64 {
        let f0 = Ball::of_u64(order).add_u64(2 * j - 2, working);
        let f1 = Ball::of_u64(order).add_u64(2 * j - 1, working);
        prod = prod.mul(&q_sq.mul_ball(&f0.mul(&f1, working), working), working);
        let zeta = Ball::zeta_u64(2 * j, working).scale(1);
        let beta = if j & 1 != 0 { zeta } else { zeta.neg() };
        let term = prod.mul_ball(&beta, working);
        let tiny = term.abs(working).below_shift(-(working + 24));
        acc = acc.add(&term, working);
        if tiny {
            break;
        }
    }
    acc
}

/// Right-half-plane $S_{n}(\text{re} + iy)$ ($\text{re} \ge 1/2$, $y > 0$).
fn rhp_higher_mag(order: u64, re: &Ball, approx_re: f64, y: f64, working: i64) -> Ball {
    let s = order + 1;
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "Float bounds check"
    )]
    let s_f = s as f64;
    let rad = (11.0 / 32.0_f64).mul_add(s_f, 9.0);
    let y_ball = Ball::of(y);
    if HigherPolygammaArb::hypot_ge(approx_re, y, rad) {
        return HigherPolygammaArb::rhp(order, re, &y_ball, approx_re, y, working).abs(working);
    }
    let coord = approx_re.max(y).max(f64::MIN_POSITIVE);
    if s_f * (s_f.log2() - 1.5 - coord.log2()) > 4200.0 {
        return Ball::of(1.0).scale(5000);
    }
    let mut total = Ball::of(0.0);
    let mut k = 0_u64;
    loop {
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "Shift counter k <= 5641"
        )]
        let cur_re = approx_re + (k as f64);
        let cur_ball = re.add_u64(k, working);
        if HigherPolygammaArb::hypot_ge(cur_re, y, rad) {
            let shifted =
                HigherPolygammaArb::rhp(order, &cur_ball, &y_ball, cur_re, y, working).abs(working);
            return total.add(&shifted, working);
        }
        let term = HigherPolygammaArb::pole(order, cur_re, y, working).abs(working);
        total = total.add(&term, working);
        k += 1;
    }
}
