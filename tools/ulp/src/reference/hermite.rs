//! Arb reference for the real Hermite function $H_{\nu}(x)$ (`hermite.md`).

use core::f64::consts::LN_2;

use rug::{Float, float::Special};

use super::{Ball, Operands};

/// $2^{53}$ and $2^{54}$ for exact integer/even parity checks.
const TWO_POW_53: f64 = f64::from_bits(0x4340_0000_0000_0000);
const TWO_POW_54: f64 = f64::from_bits(0x4350_0000_0000_0000);

/// Reference values and unresolved-overflow predicate for real $H_{\nu}(x)$.
#[derive(Clone, Copy, Debug)]
pub struct HermiteReference;

impl HermiteReference {
    /// Real $H_{\nu}(x)$ via Arb (`arb_hypgeom_hermite_h`), with exact special
    /// values and asymptotic overflow shortcuts where Arb's evaluation of
    /// gigantic parameters would stall.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::float_cmp,
        reason = "Exact integer parity tests trunc(nu) == nu; nu < 2^54 converts to u64"
    )]
    pub fn real(x: f64, nu: f64, precision: u32) -> Float {
        if !nu.is_finite() || x.is_nan() {
            return Float::with_val(precision, Special::Nan);
        }
        if nu == 0.0 {
            return Float::with_val(precision, 1.0);
        }
        if nu == 1.0 {
            let mut val = Float::with_val(precision, x);
            val *= 2;
            return val;
        }
        if x.is_infinite() {
            return infinite_x(x, nu, precision);
        }
        if x == 0.0 {
            return zero_x(x, nu, precision);
        }
        if nu < 0.0 {
            let p = -nu;
            if x > 0.0 {
                if p >= 285.0 || (p >= 1.0 && x > 1.0 && p * (x.ln() + LN_2) > 800.0) {
                    return Float::with_val(precision, Special::Zero);
                }
            } else if (p >= 16.0 || (-x) > 40.0)
                && let Some(limit) = huge_neg_nu_limit(-x, p, precision)
            {
                return limit;
            }
        } else if nu > 512.0 {
            let limit_pos = if nu > 1e300 {
                2.0_f64.mul_add((0.5 * nu).sqrt(), 1.0)
            } else {
                2.0_f64.mul_add(nu, 3.0).sqrt()
            };
            let is_int = nu.trunc() == nu;
            if x >= limit_pos {
                return Float::with_val(precision, Special::Infinity);
            }
            if is_int && x <= -limit_pos {
                let neg = nu < TWO_POW_53 && ((nu as u64) & 1) == 1;
                return Float::with_val(
                    precision,
                    if neg {
                        Special::NegInfinity
                    } else {
                        Special::Infinity
                    },
                );
            }
            if !is_int && x <= -2.0 * nu.sqrt() {
                let pos = ((nu.floor() as u64) & 1) == 1;
                return Float::with_val(
                    precision,
                    if pos {
                        Special::Infinity
                    } else {
                        Special::NegInfinity
                    },
                );
            }
            if nu > 2000.0 {
                // Oscillatory envelope exceeds 10^3000; sign is unresolved.
                return Float::with_val(precision, Special::Infinity);
            }
        } else if nu > 0.0 && nu.trunc() != nu && x < -40.0 && (-x) >= 2.0 * nu.sqrt() {
            let pos = ((nu.floor() as u64) & 1) == 1;
            return Float::with_val(
                precision,
                if pos {
                    Special::Infinity
                } else {
                    Special::NegInfinity
                },
            );
        } else if nu > 0.0 && nu.trunc() == nu && x.abs() >= 1e60 && nu >= 6.0 {
            let neg = x < 0.0 && ((nu as u64) & 1) == 1;
            return Float::with_val(
                precision,
                if neg {
                    Special::NegInfinity
                } else {
                    Special::Infinity
                },
            );
        }
        Ball::converge(precision, precision, |working| {
            Ball::of(x).hermite_h(&Ball::of(nu), working)
        })
    }

    /// Region where an overflowing $H_{\nu}(x)$ lies in the unresolved
    /// oscillatory overflow strip (`hermite.md`).
    #[expect(
        clippy::float_cmp,
        reason = "Exact integer check tests nu.trunc() == nu"
    )]
    pub fn allows_overflow_nan(&[x, nu, ..]: &Operands<f64>, _component: usize) -> bool {
        if !nu.is_finite() || !x.is_finite() || x == 0.0 {
            return false;
        }
        if nu > 512.0 {
            let limit_pos = if nu > 1e300 {
                2.0_f64.mul_add((0.5 * nu).sqrt(), 1.0)
            } else {
                2.0_f64.mul_add(nu, 3.0).sqrt()
            };
            let is_int = nu.trunc() == nu;
            if x > 0.0 {
                return x < limit_pos;
            }
            return if is_int {
                -x < limit_pos
            } else {
                -x < 2.0 * nu.sqrt()
            };
        }
        nu > 280.0 && nu.trunc() != nu && x < 0.0 && -x < 2.0 * nu.sqrt()
    }
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    reason = "Exact integer check tests nu.trunc() == nu; nu < 2^53 converts to u64"
)]
fn infinite_x(x: f64, nu: f64, precision: u32) -> Float {
    if x > 0.0 {
        return Float::with_val(
            precision,
            if nu > 0.0 {
                Special::Infinity
            } else {
                Special::Zero
            },
        );
    }
    if nu < 0.0 {
        return Float::with_val(precision, Special::Infinity);
    }
    let pos = if nu.trunc() == nu {
        nu >= TWO_POW_53 || ((nu as u64) & 1) == 0
    } else {
        ((nu.floor() as u64) & 1) == 1
    };
    Float::with_val(
        precision,
        if pos {
            Special::Infinity
        } else {
            Special::NegInfinity
        },
    )
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    reason = "Exact integer check tests nu.trunc() == nu; nu < 2^54 converts to u64"
)]
fn zero_x(x: f64, nu: f64, precision: u32) -> Float {
    if nu > 0.0 && nu.trunc() == nu && nu < TWO_POW_53 {
        let n = nu as u64;
        if n & 1 == 1 {
            let k = (n - 1) >> 1;
            let signed = 0.0_f64.copysign(if k & 1 == 0 { x } else { -x });
            return Float::with_val(precision, signed);
        }
    }
    if nu <= -285.0 {
        return Float::with_val(precision, Special::Zero);
    }
    if nu >= 279.0 {
        let pos = if nu >= TWO_POW_54 {
            true
        } else if nu >= TWO_POW_53 {
            (((nu * 0.5) as u64) & 1) == 0
        } else {
            let half = nu * 0.5;
            let rem = 2.0_f64.mul_add(-(half * 0.5).round(), half).abs();
            rem < 0.5
        };
        return Float::with_val(
            precision,
            if pos {
                Special::Infinity
            } else {
                Special::NegInfinity
            },
        );
    }
    Ball::converge(precision, precision, |working| {
        Ball::of(0.0).hermite_h(&Ball::of(nu), working)
    })
}

/// Exact overflow/underflow decision for negative degree $-p$ and $x = -y < 0$
/// using the exact saddle-point bound when $p \ge 16$ or $y > 40$.
fn huge_neg_nu_limit(y: f64, p: f64, precision: u32) -> Option<Float> {
    if p < 16.0 {
        // For 0 < p < 16 and y > 40, the exp(y^2) connection term exceeds e^793
        // for every finite f64 p >= 2^-1074.
        return Some(Float::with_val(precision, Special::Infinity));
    }
    let wf = |v: f64| Float::with_val(512, v);
    let y_f = wf(y);
    let p_f = wf(p);
    let disc = Float::with_val(512, &y_f * &y_f) + Float::with_val(512, &p_f * 2);
    let t0 = (y_f + disc.sqrt()) / 2;
    let phi = Float::with_val(512, &t0 * &t0)
        + Float::with_val(512, &p_f * Float::with_val(512, &t0 / &p_f).ln());
    if phi > 800.0 {
        Some(Float::with_val(precision, Special::Infinity))
    } else if phi < -850.0 {
        Some(Float::with_val(precision, Special::Zero))
    } else {
        None
    }
}
