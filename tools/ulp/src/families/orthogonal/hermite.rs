//! The real Hermite function $H_{\nu}(x)$: table entry, Arb reference
//! (`hermite.md`), and hard operands.

use core::f64::consts::{FRAC_1_SQRT_2, LN_2};

use num_anafis::Numeric;
use rug::{Float, float::Special};

use super::{Ball, Bound, Draw, Function, Operands, Rng};

/// $2^{53}$ and $2^{54}$ for exact integer/even parity checks.
const TWO_POW_53: f64 = f64::from_bits(0x4340_0000_0000_0000);
const TWO_POW_54: f64 = f64::from_bits(0x4350_0000_0000_0000);

/// Irrational roots `(root, degree)` of $H_{2}$, $H_{3}$, $H_{4}$, and $H_{5}$.
const SMALL_ROOTS: [(f64, f64); 6] = [
    (FRAC_1_SQRT_2, 2.0),
    (1.224_744_871_391_589, 3.0),
    (0.524_647_623_275_290_3, 4.0),
    (1.650_680_123_885_784_6, 4.0),
    (0.958_572_464_613_818_5, 5.0),
    (2.020_182_870_456_085_6, 5.0),
];

/// Regime boundaries of `hermite.rs`, `hermite_continuous.rs`, and `hermite_saddle.rs`.
const X_EDGES: [f64; 10] = [
    -40.0, -28.5, -12.65, -5.0, 0.0, 5.0, 10.0, 12.0, 46.0, 128.0,
];

impl Function {
    /// The real Hermite function $H_{\nu}(x)$.
    pub fn hermite() -> Vec<Self> {
        vec![Self {
            name: "hermite",
            real: Some(
                real!([x, nu] => Numeric::hermite(&x, &nu), |precision| {
                    real_hermite(x.to_f64(), nu.to_f64(), precision)
                })
                .bounded(Bound::half_plus(18), Bound::half_plus(7))
                .nan_on_overflow(allows_overflow_nan)
                .hard(hard_hermite),
            ),
            complex: None,
        }]
    }
}

/// Real $H_{\nu}(x)$ via Arb (`arb_hypgeom_hermite_h`), with exact special
/// values and asymptotic overflow shortcuts where Arb's evaluation of gigantic
/// parameters would stall.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    reason = "Exact integer parity tests trunc(nu) == nu; nu < 2^54 converts to u64"
)]
fn real_hermite(x: f64, nu: f64, precision: u32) -> Float {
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
            // Inside the unresolved oscillatory overflow strip (envelope > 10^3000):
            // contract requires NaN, not an arbitrary infinity sign.
            return Float::with_val(precision, Special::Nan);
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

/// Region where an overflowing $H_{\nu}(x)$ lies in the unresolved oscillatory
/// overflow strip (`hermite.md`).
#[expect(
    clippy::float_cmp,
    reason = "Exact integer check tests nu.trunc() == nu"
)]
fn allows_overflow_nan(&[x, nu, ..]: &Operands<f64>, _component: usize) -> bool {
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

/// Hard operands covering small-integer roots, integer degrees up to 512,
/// origin thresholds, negative-degree saddle/shifted/asymptotic edges,
/// positive non-integer near-integers, tiny degrees, and oscillatory strips.
fn hard_hermite(rng: &mut Rng, draw: Draw) -> Operands<f64> {
    let reach: i64 = if rng.next() & 1 == 0 { 8 } else { 8 << 29 };
    let sign = if rng.next() & 1 == 0 { 1.0 } else { -1.0 };
    let (x, nu) = match rng.next() % 14 {
        0 => {
            let (root, deg) = rng.pick(&SMALL_ROOTS);
            (rng.neighbour(root * sign, reach), deg)
        }
        1 => {
            let n = f64::from(6 + u32::try_from(rng.next() % 507).unwrap_or(0));
            let x = match rng.next() % 4 {
                0 => (2.0 * n).sqrt() * 2.0_f64.mul_add(rng.unit(), -1.0),
                1 => rng.power_in(-1074, -200),
                2 => rng.power_in(-10, 6),
                _ => rng.neighbour(2.0_f64.mul_add(n, 1.0).sqrt(), reach),
            };
            (x, n)
        }
        2 => {
            let nu = match rng.next() % 5 {
                0 => f64::from(2 * i32::try_from(rng.next() % 200).unwrap_or(0) + 1),
                1 => {
                    let odd = f64::from(2 * i32::try_from(rng.next() % 150).unwrap_or(0) + 1);
                    rng.neighbour(odd, reach)
                }
                2 => rng.neighbour(-285.0, reach),
                3 => rng.neighbour(279.0, reach),
                _ => 570.0_f64.mul_add(rng.unit(), -290.0),
            };
            (0.0_f64.copysign(sign), nu)
        }
        3..=6 => hard_negative_or_tiny(rng, reach),
        7..=10 => hard_positive_continuous(rng, reach),
        11 => {
            let nu = 512.0 + rng.power_in(0, 10).abs();
            let lim = 2.0_f64.mul_add(nu, 3.0).sqrt();
            let x = match rng.next() % 4 {
                0 => rng.neighbour(lim, reach),
                1 => -rng.neighbour(2.0 * nu.sqrt(), reach),
                2 => lim * 2.0_f64.mul_add(rng.unit(), -1.0),
                _ => lim * 2.0 * sign,
            };
            (x, nu)
        }
        12 => {
            let edge = rng.pick(&X_EDGES);
            (
                rng.neighbour(edge, reach),
                60.0_f64.mul_add(rng.unit(), -30.0),
            )
        }
        _ => (draw(rng), draw(rng)),
    };
    [x, nu, 0.0, 0.0, 0.0, 0.0]
}

fn hard_negative_or_tiny(rng: &mut Rng, reach: i64) -> (f64, f64) {
    match rng.next() % 4 {
        0 => {
            let p = if rng.next() & 1 == 0 {
                16.0 * rng.unit()
            } else {
                rng.neighbour(16.0, reach).abs().min(16.0)
            };
            let x = match rng.next() % 5 {
                0 => rng.neighbour(-12.65, reach),
                1 => rng.neighbour(5.0, reach),
                2 => rng.neighbour(12.0, reach),
                3 => 30.0_f64.mul_add(rng.unit(), -15.0),
                _ => 30.0_f64.mul_add(-rng.unit(), -12.0),
            };
            (x, -p.max(f64::MIN_POSITIVE))
        }
        1 => {
            let p = 16.0 + rng.power_in(0, 23).abs();
            let y_crit = (0.5 * p * p.ln()).sqrt();
            let x = match rng.next() % 4 {
                0 => -y_crit * (0.5 + rng.unit()),
                1 => -y_crit + 40.0 * (rng.unit() - 0.5) / y_crit.max(1.0),
                2 => rng.power_in(-10, 6).abs(),
                _ => 40.0 * (rng.unit() - 0.5),
            };
            (x, -p)
        }
        2 => {
            let p = rng.power_in(24, 26).abs();
            let y_crit = (0.5 * p * p.ln()).sqrt();
            let x = match rng.next() % 3 {
                0 => -y_crit,
                1 => -y_crit * 0.0002_f64.mul_add(rng.unit(), 0.9999),
                _ => rng.neighbour(-y_crit, reach),
            };
            (x, -p)
        }
        _ => {
            let nu = rng.power_in(-1074, -30);
            let x = match rng.next() % 4 {
                0 => -rng.unit() * 38.0,
                1 => rng.unit() * 30.0,
                2 => rng.neighbour(-11.9, reach),
                _ => rng.power_in(-10, 6),
            };
            (x, nu)
        }
    }
}

fn hard_positive_continuous(rng: &mut Rng, reach: i64) -> (f64, f64) {
    match rng.next() % 4 {
        0 => {
            let x = match rng.next() % 4 {
                0 => 10.0 * rng.unit(),
                1 => rng.neighbour(5.0, reach),
                2 => -15.0 * rng.unit(),
                _ => rng.neighbour(10.0, reach),
            };
            (x, 0.5 * rng.unit())
        }
        1 => {
            let nu = 511.5_f64.mul_add(rng.unit(), 0.5);
            let asym = 2.0_f64.mul_add(nu, 90.0).max(nu * nu / 16.0).sqrt();
            let x = match rng.next() % 4 {
                0 => rng.neighbour(asym, reach).abs(),
                1 => (2.0 * nu).sqrt() * rng.unit(),
                2 => asym * (1.0 + rng.unit()),
                _ => rng.power_in(-10, 6).abs(),
            };
            (x, nu)
        }
        2 => {
            let nu = (if rng.next() & 1 == 0 { 16.0 } else { 320.0 }) * rng.unit();
            let x = match rng.next() % 4 {
                0 => -28.0 * rng.unit(),
                1 => rng.neighbour(-12.65, reach),
                2 => -2.0 * nu.sqrt() * rng.unit(),
                _ => -rng.power_in(-10, 5).abs(),
            };
            (x, nu)
        }
        _ => {
            let n = f64::from(1 + u32::try_from(rng.next() % 280).unwrap_or(0));
            (
                2.0 * (2.0 * n).sqrt() * (rng.unit() - 0.5),
                rng.neighbour(n, reach).abs(),
            )
        }
    }
}
