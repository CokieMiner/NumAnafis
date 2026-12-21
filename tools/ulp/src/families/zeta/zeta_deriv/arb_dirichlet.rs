//! Arb Dirichlet-window and shifted-peak evaluators for real and complex $\zeta^{(n)}(z)$.

use core::f64::consts::LN_2;

use rug::{Complex as Mpc, Float};

use super::{Ball, Disc, ZetaDerivArb, ZetaDerivRef};

/// Safety ceiling on upward Dirichlet-window terms past the peak.
const WINDOW_UP_CEILING: u64 = 4_000_000;

/// Precomputed active Dirichlet window bounds around $k_{\ast} = \operatorname{round}(e^{n/x})$.
struct WindowBounds {
    peak_est: f64,
    up_end: u64,
    down_omitted: Option<u64>,
    up_factor: Option<f64>,
}

impl ZetaDerivArb {
    /// $n\ln\ln k - x\ln k$ in Arb at working precision.
    pub fn dirichlet_exponent(log_k: &Ball, n: &Ball, x: &Ball, working: i64) -> Ball {
        n.mul(&log_k.ln(working), working)
            .add(&x.mul(log_k, working).neg(), working)
    }

    /// Reference on the scale of the largest Dirichlet term ($n \ge 50000$, $n/x \le 8.8$).
    pub fn shifted_dirichlet(
        x: f64,
        im: f64,
        order: u64,
        nf: f64,
        precision: u32,
    ) -> (Mpc, [bool; 2]) {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "n/x <= 8.8 so the rounded index is below 6700"
        )]
        let center = ((nf / x).exp().round() as u64).max(2);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "log2 of finite |im| is at most 1024"
        )]
        let extra = im.abs().log2().max(0.0).ceil() as i64;
        let start = i64::from(precision) + 192 + extra;
        let (n, real, height) = (Ball::of_u64(order), Ball::of(x), Ball::of(-im));
        let tiny = im.abs() <= ZetaDerivRef::TINY_DIRICHLET_Y;
        let peak = |working| {
            let mut max_neg =
                Self::dirichlet_exponent(&Ball::of_u64(center).ln(working), &n, &real, working)
                    .neg();
            for k in [(center - 1).max(2), center + 1] {
                let exp =
                    Self::dirichlet_exponent(&Ball::of_u64(k).ln(working), &n, &real, working);
                max_neg = max_neg.min(&exp.neg(), working);
            }
            max_neg.neg()
        };
        let (re, imag) = Disc::converge_with(precision, 112, start, 4, |working| {
            let offset = peak(working).neg();
            let term = |k| {
                let log = Ball::of_u64(k).ln(working);
                let exp = Self::dirichlet_exponent(&log, &n, &real, working).add(&offset, working);
                let weight = exp.exp(working);
                let phase =
                    Disc::from_balls(&Ball::of(0.0), &height.mul(&log, working)).exp(working);
                (weight, phase)
            };
            let (center_weight, center_phase) = term(center);
            let mut sum = center_phase.mul_ball(&center_weight, working);
            for up in [true, false] {
                let steps = if up { 100_000 - center } else { center - 2 };
                for step in 1..=steps {
                    let k = if up { center + step } else { center - step };
                    let (weight, phase) = term(k);
                    if step > 1 && weight.below_shift(-180) {
                        break;
                    }
                    sum = sum.add(&phase.mul_ball(&weight, working), working);
                }
            }
            let tail = Ball::of(2.0_f64.powi(-165));
            let (mut re_ball, mut im_ball) = (sum.real(), sum.imag());
            re_ball.add_error(&tail);
            if tiny {
                im_ball.add_error(&tail.mul(&Ball::of(16.0 * im.abs()), working));
            } else {
                im_ball.add_error(&tail);
            }
            let enclosed = Disc::from_balls(&re_ball, &im_ball);
            if order & 1 != 0 {
                enclosed.neg()
            } else {
                enclosed
            }
        });
        let mut scale = Ball::converge(precision, precision, peak);
        if scale > 4096.0 {
            scale = Float::with_val(precision, 4096);
        }
        scale.exp_mut();
        let tolerance = 2.0 * nf.mul_add(2.0_f64.powi(-78), 2.0_f64.powi(-49));
        let unresolved = [&re, &imag]
            .map(|part| !tiny && Float::with_val(precision, part.abs_ref()) <= tolerance);
        (
            Mpc::with_val(precision, (re * &scale, imag * scale)),
            unresolved,
        )
    }

    /// Real active Dirichlet window around $k_{\ast} = \operatorname{round}(e^{n/x})$ in Arb.
    pub fn real_dirichlet_window(x: f64, order: u64, precision: u32) -> Float {
        let odd = order & 1 != 0;
        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        if x > 0.3679_f64.mul_add(nf, 1100.0) {
            return Float::with_val(precision, if odd { -0.0 } else { 0.0 });
        }
        let Some(bounds) = dirichlet_window_bounds(x, nf, precision) else {
            return Float::with_val(precision, Float::i_exp(if odd { -1 } else { 1 }, 4096));
        };
        Ball::converge(precision, precision, |working| {
            let (n_b, x_b) = (Ball::of_u64(order), Ball::of(x));
            let term = |k: u64| -> Ball {
                Self::dirichlet_exponent(&Ball::of_u64(k).ln(working), &n_b, &x_b, working)
                    .exp(working)
            };
            let start_k = bounds.down_omitted.map_or(2, |d| d + 1);
            let mut acc = term(start_k);
            for k in (start_k + 1)..bounds.up_end {
                acc = acc.add(&term(k), working);
            }
            if let Some(factor) = bounds.up_factor {
                acc.add_error(&term(bounds.up_end).mul(&Ball::of(factor), working));
            }
            if let Some(first_omitted) = bounds.down_omitted {
                let factor = 4.0 * f64::from(u32::try_from(first_omitted).unwrap_or(0));
                acc.add_error(&term(first_omitted).mul(&Ball::of(factor), working));
            }
            if odd { acc.neg() } else { acc }
        })
    }

    /// Complex active Dirichlet window around $k_{\ast}$ in Arb (all finite $y < 2^{1024}$).
    pub fn complex_dirichlet_window(
        x: f64,
        y: f64,
        im_orig: f64,
        order: u64,
        precision: u32,
    ) -> (Mpc, [bool; 2]) {
        let odd = order & 1 != 0;
        let nf = f64::from(u32::try_from(order).unwrap_or(0));
        if x > 0.3679_f64.mul_add(nf, 1100.0) {
            return (
                Mpc::with_val(
                    precision,
                    (if odd { -0.0 } else { 0.0 }, 0.0_f64.copysign(im_orig)),
                ),
                [false, false],
            );
        }
        let accuracy = if y > ZetaDerivRef::RS_T_MAX {
            if precision <= 128 { 56 } else { 80 }
        } else {
            precision
        };
        let Some(bounds) = dirichlet_window_bounds(x, nf, accuracy) else {
            return (Mpc::with_val(precision, (f64::NAN, f64::NAN)), [true, true]);
        };
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "log2 of finite y lies in [-1074, 1024]"
        )]
        let start = i64::from(precision) + 128 + y.log2().max(0.0).ceil() as i64;
        let (first, second) = Disc::converge_with(precision, accuracy, start, 6, |working| {
            let (n_b, x_b, z_neg) = (Ball::of_u64(order), Ball::of(x), Disc::of(-x, -y));
            let term = |k: u64| -> Disc {
                let ln_k = Ball::of_u64(k).ln(working);
                let n_part = Disc::from_balls(&n_b.mul(&ln_k.ln(working), working), &Ball::of(0.0));
                n_part
                    .add(&z_neg.mul_ball(&ln_k, working), working)
                    .exp(working)
            };
            let real_term = |k: u64| -> Ball {
                Self::dirichlet_exponent(&Ball::of_u64(k).ln(working), &n_b, &x_b, working)
                    .exp(working)
            };
            let start_k = bounds.down_omitted.map_or(2, |d| d + 1);
            let mut acc = term(start_k);
            for k in (start_k + 1)..bounds.up_end {
                acc = acc.add(&term(k), working);
            }
            let (mut acc_re, mut acc_im) = (acc.real(), acc.imag());
            if let Some(factor) = bounds.up_factor {
                let tail = real_term(bounds.up_end).mul(&Ball::of(factor), working);
                acc_re.add_error(&tail);
                acc_im.add_error(&tail);
            }
            if let Some(first_omitted) = bounds.down_omitted {
                let factor = 4.0 * f64::from(u32::try_from(first_omitted).unwrap_or(0));
                let tail = real_term(first_omitted).mul(&Ball::of(factor), working);
                acc_re.add_error(&tail);
                acc_im.add_error(&tail);
            }
            let enclosed = Disc::from_balls(&acc_re, &acc_im);
            if odd { enclosed.neg() } else { enclosed }
        });
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "peak exponent on routed domains is below 2^31 bits"
        )]
        let peak_exp = (bounds.peak_est / LN_2).ceil() as i64 + 1;
        let unresolved = if bounds.peak_est > 760.0 && y > ZetaDerivRef::TINY_DIRICHLET_Y {
            [&first, &second]
                .map(|comp| comp.get_exp().is_none_or(|e| i64::from(e) < peak_exp - 50))
        } else {
            [false, false]
        };
        (
            Mpc::with_val(
                precision,
                (
                    first,
                    if im_orig.is_sign_negative() {
                        -second
                    } else {
                        second
                    },
                ),
            ),
            unresolved,
        )
    }
}

/// Shared active index range and tail-error factors for real and complex windows.
fn dirichlet_window_bounds(x: f64, nf: f64, accuracy: u32) -> Option<WindowBounds> {
    let ratio = nf / x;
    if ratio > 12.0 {
        return None;
    }
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "n/x <= 12 so exp(n/x) < 163000 fits cleanly in u64"
    )]
    let k_star = (ratio.exp().round() as u64).max(2);
    let drop = f64::from(accuracy).mul_add(LN_2, 48.0).max(120.0);
    let est = |k: u64| -> f64 {
        let lk = f64::from(u32::try_from(k).unwrap_or(2)).ln();
        nf.mul_add(lk.ln(), -x * lk)
    };
    let peak_est = est(k_star)
        .max(est(k_star.saturating_sub(1).max(2)))
        .max(est(k_star + 1));
    let mut up_end = k_star + 1;
    while up_end <= k_star + WINDOW_UP_CEILING && est(up_end) >= peak_est - drop {
        up_end += 1;
    }
    let up_f = f64::from(u32::try_from(up_end).unwrap_or(2));
    let slope = x - nf / up_f.ln();
    let up_factor = (slope > 1.0).then_some(4.0 * (1.0 + up_f / (slope - 1.0)));
    let mut down = k_star;
    let mut down_omitted = None;
    while down > 2 {
        down -= 1;
        if est(down) < peak_est - drop {
            down_omitted = Some(down);
            break;
        }
    }
    Some(WindowBounds {
        peak_est,
        up_end,
        down_omitted,
        up_factor,
    })
}
