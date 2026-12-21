//! Arb references and mixed-bound magnitudes for real and complex $\zeta(z)$
//! (`zeta.md`, `complex_zeta.md`, `complex_zeta_rs.md`).

use core::f64::consts::PI;

use rug::{Complex as Mpc, Float, float::Special};

use super::{Ball, Disc};

/// Maximum imaginary height inside the critical strip $-6 < x < 7$: $2^{28}$.
const RS_T_MAX: f64 = 268_435_456.0;

/// Reference values and mixed-bound magnitudes for the zeta family.
#[derive(Clone, Copy, Debug)]
pub struct ZetaReference;

impl ZetaReference {
    /// Real $\zeta(x)$ via Arb (`arb_zeta`), with analytic handling of special
    /// values, trivial zeros, and large-negative overflow.
    pub fn real(x: f64, precision: u32) -> Float {
        if x.is_nan() || x.to_bits() == 1.0_f64.to_bits() || x == f64::NEG_INFINITY {
            return Float::with_val(precision, Special::Nan);
        }
        if x == f64::INFINITY || x >= 300.0 {
            return Float::with_val(precision, 1.0);
        }
        if x <= -280.0 {
            if x <= -f64::from_bits(0x4340_0000_0000_0000) {
                return Float::with_val(precision, 0.0);
            }
            let half = 0.5 * x;
            let rounded = half.round();
            let fraction = half - rounded;
            if fraction == 0.0 {
                return Float::with_val(precision, 0.0);
            }
            let odd = (rounded.abs() % 2.0) > 0.5;
            let negative = (fraction < 0.0) ^ odd;
            return Float::with_val(precision, Float::i_exp(if negative { -1 } else { 1 }, 4096));
        }
        Ball::converge(precision, precision, |working| Ball::of(x).zeta(working))
    }

    /// Complex $\zeta(z)$ via Arb (`acb_zeta`) in the upper half plane,
    /// conjugated for $y < 0$, with documented special values and analytic
    /// high-$|y|$ Dirichlet / functional-equation evaluation.
    pub fn complex(z: &Mpc, precision: u32) -> Mpc {
        let (re, im) = (z.real().to_f64(), z.imag().to_f64());
        if re.is_nan() || im.is_nan() {
            return Mpc::with_val(precision, (f64::NAN, f64::NAN));
        }
        let y = im.abs();
        if y == 0.0 {
            let real_val = Self::real(re, precision);
            if real_val.is_nan() {
                return Mpc::with_val(precision, (f64::NAN, f64::NAN));
            }
            return Mpc::with_val(precision, (real_val, im));
        }
        if re == f64::INFINITY {
            return Mpc::with_val(precision, (1.0, 0.0_f64.copysign(im)));
        }
        if !re.is_finite() || !y.is_finite() {
            return Mpc::with_val(precision, (f64::NAN, f64::NAN));
        }
        if re > -6.0 && re < 7.0 && y > RS_T_MAX {
            return Mpc::with_val(precision, (f64::NAN, f64::NAN));
        }
        if re >= 1076.0 {
            return Mpc::with_val(precision, (1.0, 0.0_f64.copysign(im)));
        }
        // Choose required accuracy and initial working bits so astronomical y
        // or x converge on the first iteration without stalling in Dirichlet.
        let use_dirichlet = (re >= 55.0) || (re >= 7.0 && y > RS_T_MAX);
        let use_lhp_asym = (re <= -114.0) || (re <= -6.0 && y > RS_T_MAX);
        let slow_dirichlet =
            y > RS_T_MAX && ((7.0..16.0).contains(&re) || (re > -15.0 && re <= -6.0));
        let accuracy = if slow_dirichlet {
            if precision <= 128 { 44 } else { 64 }
        } else if use_dirichlet || use_lhp_asym {
            if precision <= 128 { 56 } else { 80 }
        } else {
            precision
        };
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "log2 of finite f64 magnitude lies in [-1074, 1024]"
        )]
        let extra = re.abs().max(y).log2().max(0.0).ceil() as i64;
        let start_working = i64::from(accuracy) + 96 + extra;
        let max_doublings = if slow_dirichlet || (use_dirichlet && re < 55.0) {
            2
        } else {
            10
        };
        let (first, second) = Disc::converge_with(
            precision,
            accuracy,
            start_working,
            max_doublings,
            |working| arb_complex_zeta(re, y, accuracy, working),
        );
        Mpc::with_val(
            precision,
            (
                first,
                if im.is_sign_negative() {
                    -second
                } else {
                    second
                },
            ),
        )
    }

    /// Componentwise mixed-bound magnitude $S(z)$ off the real axis:
    /// `None` on the real axis (pure final-result ULP); for $x \ge 55$,
    /// pure for $\operatorname{Re}$ and $2^{-x}$ for $\operatorname{Im}$;
    /// otherwise $|\zeta(z)|$ plus the Dirichlet / Riemann-Siegel term sum.
    pub fn magnitude(operands: &[Mpc; 3], precision: u32) -> [Option<Float>; 2] {
        let [z, ..] = operands;
        let (x, y) = (z.real().to_f64(), z.imag().to_f64().abs());
        if !x.is_finite() || !y.is_finite() || y == 0.0 {
            return [None, None];
        }
        if x > -6.0 && x < 7.0 && y > RS_T_MAX {
            return [None, None];
        }
        if x >= 55.0 {
            if x >= 1076.0 {
                return [
                    None,
                    Some(Float::with_val(precision, Float::i_exp(1, -1076))),
                ];
            }
            let scale = Ball::converge(precision, 64, |working| {
                Ball::of(-x)
                    .mul(&Ball::of(2.0).ln(working), working)
                    .exp(working)
            });
            return [None, Some(scale)];
        }
        let scale = Ball::converge(precision, 64, |working| arb_mixed_scale(x, y, working));
        [Some(scale.clone()), Some(scale)]
    }
}

/// Evaluate $\zeta(x + iy)$ in Arb, using prime-factored Dirichlet series for
/// $x \ge 55$ or ($x \ge 7, y > 2^{28}$) and functional equation for
/// $x \le -114$ or ($x \le -6, y > 2^{28}$).
fn arb_complex_zeta(x: f64, y: f64, accuracy: u32, working: i64) -> Disc {
    if x >= 55.0 || (x >= 7.0 && y > RS_T_MAX) {
        return arb_dirichlet(x, y, accuracy, working);
    }
    if x <= -114.0 || (x <= -6.0 && y > RS_T_MAX) {
        let chi = arb_ln_chi(x, y, working).exp(working);
        if x <= -114.0 {
            return chi;
        }
        let z_ref = arb_dirichlet(1.0 - x, y, accuracy, working).conj();
        return chi.mul(&z_ref, working);
    }
    Disc::of(x, y).zeta(working)
}

/// Prime-factored Dirichlet series $\sum_{k=1}^{L} k^{-x - iy}$ in Arb for
/// $x \ge 7$ with dynamic truncation achieving at least `accuracy` bits
/// relative to $2^{-x}$ (for $x \ge 55$) or $1$ (for $x < 55$).
fn arb_dirichlet(x: f64, y: f64, accuracy: u32, working: i64) -> Disc {
    let target_bits = f64::from(accuracy) + 24.0;
    let raw_limit = if x >= 55.0 {
        // Need (L/2)^(-x) < 2^(-target_bits) => L >= 2 * 2^(target_bits / x).
        (2.0 * (target_bits / x).exp2()).ceil()
    } else {
        // Need L^(1 - x) / (x - 1) < 2^(-target_bits).
        ((target_bits - (x - 1.0).log2().max(0.0)) / (x - 1.0))
            .exp2()
            .ceil()
    };
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "raw_limit is clamped to [2, 16384]"
    )]
    let limit = (raw_limit.clamp(2.0, 16_384.0)) as usize;
    let neg_z = Disc::of(-x, -y);
    let mut spf = vec![0_usize; limit + 1];
    for p in 2..=limit {
        if spf.get(p).copied().unwrap_or(1) == 0 {
            let mut m = p;
            while m <= limit {
                if let Some(slot) = spf.get_mut(m)
                    && *slot == 0
                {
                    *slot = p;
                }
                m += p;
            }
        }
    }
    let mut powers: Vec<Option<Disc>> = Vec::with_capacity(limit + 1);
    powers.push(None);
    powers.push(Some(Disc::of(1.0, 0.0)));
    let mut sum = Disc::of(1.0, 0.0);
    for k in 2..=limit {
        let factor = spf.get(k).copied().unwrap_or(k);
        let term = if factor == k {
            #[expect(clippy::as_conversions, reason = "k <= 16384 widens cleanly to u64")]
            let ln_k = Disc::from_balls(&Ball::of_u64(k as u64).ln(working), &Ball::of(0.0));
            neg_z.mul(&ln_k, working).exp(working)
        } else {
            #[expect(
                clippy::integer_division,
                reason = "factor divides k by sieve construction"
            )]
            let quotient = k / factor;
            let left = powers.get(factor).and_then(Option::as_ref);
            let right = powers.get(quotient).and_then(Option::as_ref);
            match (left, right) {
                (Some(lhs), Some(rhs)) => lhs.mul(rhs, working),
                _ => Disc::of(0.0, 0.0),
            }
        };
        sum = sum.add(&term, working);
        powers.push(Some(term));
    }
    // Analytic tail bound (limit + 1)^(-x) + (limit + 1)^(1 - x)/(x - 1).
    #[expect(
        clippy::as_conversions,
        reason = "limit + 1 <= 16385 widens cleanly to u64"
    )]
    let k1 = Ball::of_u64((limit + 1) as u64);
    let ln_k1 = k1.ln(working);
    let lead = Ball::of(-x).mul(&ln_k1, working).exp(working);
    let tail = lead.add(
        &Ball::of(1.0 - x)
            .mul(&ln_k1, working)
            .exp(working)
            .mul(&Ball::of(x - 1.0).inv(working), working),
        working,
    );
    let mut re = sum.real();
    let mut im = sum.imag();
    re.add_error(&tail);
    im.add_error(&tail);
    Disc::from_balls(&re, &im)
}

/// $\ln\chi(x + iy) = \ln\Gamma(1 - z) + z\ln(2\pi) - \ln\pi + \ln\sin(\pi z/2)$
/// in Arb, avoiding overflow of $\sin(\pi z/2)$ for $y \ge 64$.
fn arb_ln_chi(x: f64, y: f64, working: i64) -> Disc {
    let pi = Ball::pi(working);
    let two_pi = pi.scale(1);
    let ln_two_pi = Disc::from_balls(&two_pi.ln(working), &Ball::of(0.0));
    let ln_pi = Disc::from_balls(&pi.ln(working), &Ball::of(0.0));
    let z = Disc::of(x, y);
    let w = Disc::of(1.0, 0.0).add(&z.neg(), working);
    let lg = w.lgamma(working);
    let ln_sin = if y >= 64.0 {
        let ln2 = Ball::of(2.0).ln(working);
        let half_pi = pi.scale(-1);
        let re = half_pi.mul(&Ball::of(y), working).add(&ln2.neg(), working);
        let im = half_pi.mul(&Ball::of(1.0).add(&Ball::of(-x), working), working);
        let mut res = Disc::from_balls(&re, &im);
        if y < 2000.0 {
            let decay = Disc::from_balls(
                &pi.mul(&Ball::of(-y), working),
                &pi.mul(&Ball::of(x), working),
            )
            .exp(working);
            let corr = Disc::of(1.0, 0.0).add(&decay.neg(), working).ln(working);
            res = res.add(&corr, working);
        }
        res
    } else {
        Disc::from_balls(&Ball::of(x).scale(-1), &Ball::of(y).scale(-1))
            .sin_pi(working)
            .ln(working)
    };
    lg.add(&z.mul(&ln_two_pi, working), working)
        .add(&ln_pi.neg(), working)
        .add(&ln_sin, working)
}

/// Mixed-bound magnitude $S(z)$ in Arb (`complex_zeta.md`).
fn arb_mixed_scale(x: f64, y: f64, working: i64) -> Ball {
    if x < -0.5 {
        let chi_abs = arb_ln_chi(x, y, working).real().exp(working);
        let rhp_scale = arb_mixed_scale(1.0 - x, y, working);
        return chi_abs.mul(&rhp_scale, working);
    }
    if x >= 7.0 {
        // Conservative lower bound on |zeta(x + iy)| + sum_{k=1}^N k^{-x}:
        // |zeta| >= 1 - (zeta(7) - 1) > 0.99 and term sum >= 1.0.
        return Ball::of(1.99);
    }
    let val_abs = Disc::of(x, y).zeta(working).abs(working);
    let n_eff: f64 = if y > 256.0 {
        (y / (2.0 * PI)).sqrt().floor().max(1.0)
    } else if y <= 4.0 {
        15.0
    } else if y <= 16.0 {
        20.0
    } else if y <= 64.0 {
        34.0
    } else {
        84.0
    };
    let term_sum = dirichlet_sum_bound(x, n_eff, working);
    let mut total = val_abs.add(&term_sum, working);
    if y > 256.0 {
        let chi_abs = arb_ln_chi(x, y, working).real().exp(working);
        let dual_sum = dirichlet_sum_bound(1.0 - x, n_eff, working);
        total = total.add(&chi_abs.mul(&dual_sum, working), working);
    }
    total
}

/// Tight estimate of $\sum_{k=1}^{N} k^{-\alpha}$ in Arb.
fn dirichlet_sum_bound(alpha: f64, n_eff: f64, working: i64) -> Ball {
    if alpha >= 2.0 {
        return Ball::of(1.0);
    }
    if (alpha - 1.0).abs() < 0.0625 {
        let ln_n = Ball::of(n_eff).ln(working);
        let boost = Ball::of((1.0 - alpha).max(0.0))
            .mul(&ln_n, working)
            .exp(working);
        return Ball::of(1.0).add(&boost.mul(&ln_n, working), working);
    }
    let power = Ball::of(1.0 - alpha)
        .mul(&Ball::of(n_eff).ln(working), working)
        .exp(working);
    let diff = if alpha < 1.0 {
        power.add(&Ball::of(-1.0), working)
    } else {
        Ball::of(1.0).add(&power.neg(), working)
    };
    Ball::of(1.0).add(
        &diff.mul(&Ball::of((1.0 - alpha).abs()).inv(working), working),
        working,
    )
}
