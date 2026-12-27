//! Real Bessel functions $J_{\nu}(x)$, $Y_{\nu}(x)$, $I_{\nu}(x)$, and
//! $K_{\nu}(x)$: table entries, Arb references (`bessel.md`), and hard
//! operands across all regimes.

use core::f64::consts::{LN_2, PI};

use num_anafis::Numeric;
use rug::{Float, float::Special};

use super::{Ball, Bound, Draw, Function, Operands, Rng};

/// $2^{53}$, above which every binary64 value is an even integer.
const TWO_POW_53: f64 = f64::from_bits(0x4340_0000_0000_0000);

/// First several zeros of $J_{0}, J_{1}, Y_{0}, Y_{1}$ for root-neighborhood stress tests.
const BESSEL_ZEROS: [(f64, f64); 12] = [
    (2.404_825_557_695_773, 0.0),
    (5.520_078_110_286_311, 0.0),
    (8.653_727_912_911_013, 0.0),
    (3.831_705_970_207_512_5, 1.0),
    (7.015_586_669_815_619, 1.0),
    (10.173_468_135_062_722, 1.0),
    (0.893_576_966_279_167_5, 0.0),
    (3.957_678_419_314_858, 0.0),
    (7.086_051_060_301_773, 0.0),
    (2.197_141_326_031_017, 1.0),
    (5.429_681_040_794_135, 1.0),
    (8.596_005_868_331_169, 1.0),
];

/// Regime boundaries of the Bessel kernels.
const X_EDGES: [f64; 14] = [
    1e-12, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 16.0, 24.0, 32.0, 38.0, 64.0, 92.0, 710.0,
];

/// Representative orders spanning hot, half-integer, near-integer, negative, and large.
const NU_SAMPLES: [f64; 22] = [
    -512.0,
    -50.5,
    -10.0,
    -3.5,
    -1.0,
    -0.5,
    -0.25,
    -1e-12,
    0.0,
    1e-12,
    0.25,
    0.5,
    1.0,
    1.000_000_000_001,
    2.0,
    3.5,
    10.0,
    20.5,
    50.0,
    128.0,
    256.25,
    512.0,
];

impl Function {
    /// The four real Bessel functions $J_{\nu}, Y_{\nu}, I_{\nu}, K_{\nu}$.
    pub fn bessel() -> Vec<Self> {
        vec![
            Self {
                name: "bessel_j",
                real: Some(
                    real!([x, nu] => Numeric::bessel_j(&x, &nu), |precision| {
                        real_bessel_j(x.to_f64(), nu.to_f64(), precision)
                    })
                    .bounded(Bound::half_plus(18), Bound::half_plus(7))
                    .nan_on_gate(jy_outside_gate)
                    .hard(hard_jy),
                ),
                complex: None,
            },
            Self {
                name: "bessel_y",
                real: Some(
                    real!([x, nu] => Numeric::bessel_y(&x, &nu), |precision| {
                        real_bessel_y(x.to_f64(), nu.to_f64(), precision)
                    })
                    .bounded(Bound::half_plus(18), Bound::half_plus(7))
                    .nan_on_gate(jy_outside_gate)
                    .hard(hard_jy),
                ),
                complex: None,
            },
            Self {
                name: "bessel_i",
                real: Some(
                    real!([x, nu] => Numeric::bessel_i(&x, &nu), |precision| {
                        real_bessel_i(x.to_f64(), nu.to_f64(), precision)
                    })
                    .bounded(Bound::half_plus(18), Bound::half_plus(7))
                    .hard(hard_ik),
                ),
                complex: None,
            },
            Self {
                name: "bessel_k",
                real: Some(
                    real!([x, nu] => Numeric::bessel_k(&x, &nu), |precision| {
                        real_bessel_k(x.to_f64(), nu.to_f64(), precision)
                    })
                    .bounded(Bound::half_plus(18), Bound::half_plus(7))
                    .hard(hard_ik),
                ),
                complex: None,
            },
        ]
    }
}

#[expect(
    clippy::float_cmp,
    reason = "Exact integer and half-integer predicates test trunc on finite f64"
)]
fn is_int(v: f64) -> bool {
    v.is_finite() && v.trunc() == v
}

#[expect(
    clippy::float_cmp,
    reason = "Exact odd-integer parity check on finite f64"
)]
fn is_odd_int(v: f64) -> bool {
    v.abs() < TWO_POW_53 && (0.5 * v).trunc() != 0.5 * v
}

fn is_half_int(v: f64) -> bool {
    v.abs() < 0.5 * TWO_POW_53 && is_int(2.0 * v) && is_odd_int(2.0 * v)
}

/// Outside the proved $J_{\nu}, Y_{\nu}$ high-order gate ($|\nu| > 512$ away
/// from direct Hankel and strict Debye underflow/overflow).
fn jy_outside_gate(operands: &Operands<f64>, _component: usize, _precision: usize) -> bool {
    let [x, nu, ..] = *operands;
    nu.is_finite() && nu.abs() > 512.0 && x.is_finite() && x != 0.0
}

fn gamma_sign(nu: f64) -> Special {
    let k = (-nu).floor();
    if is_odd_int(k) {
        Special::NegInfinity
    } else {
        Special::Infinity
    }
}

fn real_bessel_j(x: f64, nu: f64, precision: u32) -> Float {
    if x.is_nan() || !nu.is_finite() {
        return Float::with_val(precision, Special::Nan);
    }
    if x == 0.0 {
        if nu == 0.0 {
            return Float::with_val(precision, 1.0);
        }
        if is_int(nu) {
            let zero = if is_odd_int(nu) {
                if nu > 0.0 { x } else { -x }
            } else {
                0.0
            };
            return Float::with_val(precision, zero);
        }
        return if nu > 0.0 {
            Float::with_val(precision, 0.0)
        } else {
            Float::with_val(precision, gamma_sign(nu))
        };
    }
    if x.is_infinite() {
        return if x > 0.0 || is_int(nu) {
            Float::with_val(precision, 0.0)
        } else {
            Float::with_val(precision, Special::Nan)
        };
    }
    if x < 0.0 {
        if !is_int(nu) {
            return Float::with_val(precision, Special::Nan);
        }
        let val = real_bessel_j(-x, nu, precision);
        return if is_odd_int(nu) { -val } else { val };
    }
    if nu > 512.0 && x < nu {
        let u = x / nu;
        let s = ((1.0 - u) * (1.0 + u)).sqrt();
        let exp = nu * (((1.0 + s) / u).ln() - s);
        if exp > 760.0 {
            return Float::with_val(precision, Float::i_exp(1, -4096));
        }
    }
    if nu.abs() > 512.0 {
        return if (nu.abs() / x) * nu.abs() <= 2.0 {
            arb_hankel_jy(x, nu, false, precision)
        } else {
            Float::with_val(precision, Special::Nan)
        };
    }
    Ball::converge(precision, precision, |working| {
        Ball::of(x).bessel_j(&Ball::of(nu), working)
    })
}

fn real_bessel_y(x: f64, nu: f64, precision: u32) -> Float {
    if x.is_nan() || !nu.is_finite() || x < 0.0 {
        return Float::with_val(precision, Special::Nan);
    }
    if x == 0.0 {
        if nu >= 0.0 {
            return Float::with_val(precision, Special::NegInfinity);
        }
        if is_half_int(nu) {
            return Float::with_val(precision, 0.0);
        }
        let rem = (-2.0_f64).mul_add((nu * 0.5).round(), nu);
        let neg_cos = -(rem * PI).cos();
        return Float::with_val(
            precision,
            if neg_cos < 0.0 {
                Special::NegInfinity
            } else {
                Special::Infinity
            },
        );
    }
    if x.is_infinite() {
        return Float::with_val(precision, 0.0);
    }
    if nu > 512.0 && x < nu {
        let u = x / nu;
        let s = ((1.0 - u) * (1.0 + u)).sqrt();
        let exp = nu * (((1.0 + s) / u).ln() - s);
        if exp > 760.0 {
            return Float::with_val(precision, Special::NegInfinity);
        }
    }
    if nu.abs() > 512.0 {
        return if (nu.abs() / x) * nu.abs() <= 2.0 {
            arb_hankel_jy(x, nu, true, precision)
        } else {
            Float::with_val(precision, Special::Nan)
        };
    }
    Ball::converge(precision, precision, |working| {
        Ball::of(x).bessel_y(&Ball::of(nu), working)
    })
}

/// Rigorous ball-arithmetic Hankel reference for $J_{\nu}(x)$ or $Y_{\nu}(x)$
/// on $|\nu| > 512$ with $\nu^{2}/(2x) \le 1$, where Olver's bound
/// (DLMF 10.17.14–15) certifies $|R_{m}| < 2^{8}|t_{m}|$ for $m \le 200$.
fn arb_hankel_jy(x: f64, nu: f64, is_y: bool, precision: u32) -> Float {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "log2 of finite x >= 2 fits in [1, 1024]"
    )]
    let x_bits = x.log2().max(0.0).ceil() as i64;
    let nu_mod4 = if nu.abs() >= 4.0 * TWO_POW_53 {
        0.0
    } else {
        (-4.0_f64).mul_add((nu * 0.25).round(), nu)
    };
    Ball::converge(precision, precision, |base_work| {
        let work = base_work + x_bits + 64;
        let bx = Ball::of(x);
        let bnu = Ball::of(nu);
        let four_nu2 = bnu.sqr(work).scale(2);
        let inv_8x = bx.scale(3).inv(work);
        let mut p_sum = Ball::of(1.0);
        let mut q_sum = Ball::of(0.0);
        let mut term = Ball::of(1.0);
        for m in 1_u64..=200 {
            let odd = Ball::of_u64(2 * m - 1);
            let num = four_nu2.sub(&odd.sqr(work), work);
            let fac = num.mul(&inv_8x, work).div(&Ball::of_u64(m), work);
            term = term.mul(&fac, work);
            if term.below_shift(-(base_work + 32)) {
                break;
            }
            let signed = if (m >> 1) & 1 == 1 {
                term.neg()
            } else {
                term.scale(0)
            };
            if m & 1 == 1 {
                q_sum = q_sum.add(&signed, work);
            } else {
                p_sum = p_sum.add(&signed, work);
            }
        }
        let err = term.abs().scale(8);
        p_sum.add_error(&err);
        q_sum.add_error(&err);
        let pi = Ball::pi(work);
        let shift = pi.mul(
            &Ball::of(nu_mod4).scale(-1).add(&Ball::of(0.25), work),
            work,
        );
        let chi = bx.sub(&shift, work);
        let (s_chi, c_chi) = chi.sin_cos(work);
        let amp = Ball::of(2.0).div(&pi.mul(&bx, work), work).sqrt(work);
        let bracket = if is_y {
            p_sum.mul(&s_chi, work).add(&q_sum.mul(&c_chi, work), work)
        } else {
            p_sum.mul(&c_chi, work).sub(&q_sum.mul(&s_chi, work), work)
        };
        amp.mul(&bracket, work)
    })
}

/// Safe approximation of $\phi_{K} = \alpha\operatorname{arsinh}(\alpha/x) - \sqrt{x^{2} + \alpha^{2}}$
/// for overflow/underflow shortcuts without intermediate overflow when $\alpha / x > 10^{100}$.
fn debye_phi_k(alpha: f64, x: f64) -> f64 {
    if alpha == 0.0 {
        return -x;
    }
    let ratio = alpha / x;
    if !ratio.is_finite() || ratio > 1e100 {
        return alpha * (alpha.ln() - x.ln() + LN_2 - 1.0);
    }
    if ratio < 1e-100 {
        return -x;
    }
    let scale = alpha.max(x);
    let r_over_scale = (alpha / scale).hypot(x / scale);
    let r_over_alpha = r_over_scale * (scale / alpha);
    alpha * (ratio.asinh() - r_over_alpha)
}

fn real_bessel_i(x: f64, nu: f64, precision: u32) -> Float {
    if x.is_nan() || !nu.is_finite() {
        return Float::with_val(precision, Special::Nan);
    }
    if x == 0.0 {
        if nu == 0.0 {
            return Float::with_val(precision, 1.0);
        }
        if is_int(nu) {
            let zero = if is_odd_int(nu) { x } else { 0.0 };
            return Float::with_val(precision, zero);
        }
        return if nu > 0.0 {
            Float::with_val(precision, 0.0)
        } else {
            Float::with_val(precision, gamma_sign(nu))
        };
    }
    if x.is_infinite() {
        if x > 0.0 {
            return Float::with_val(precision, Special::Infinity);
        }
        if is_int(nu) {
            return Float::with_val(
                precision,
                if is_odd_int(nu) {
                    Special::NegInfinity
                } else {
                    Special::Infinity
                },
            );
        }
        return Float::with_val(precision, Special::Nan);
    }
    if x < 0.0 {
        if !is_int(nu) {
            return Float::with_val(precision, Special::Nan);
        }
        let val = real_bessel_i(-x, nu, precision);
        return if is_odd_int(nu) { -val } else { val };
    }
    let alpha = nu.abs();
    let phi_k = debye_phi_k(alpha, x);
    let log_r = alpha.max(x).max(1.0).ln();
    if nu >= 0.0 || is_int(nu) {
        if (-0.5_f64).mul_add(log_r, -phi_k) > 760.0 || (alpha >= 1400.0 && x >= alpha) {
            return Float::with_val(precision, Special::Infinity);
        }
        if -phi_k + 16.0 < -780.0 {
            return Float::with_val(precision, Float::i_exp(1, -4096));
        }
    } else {
        let sin_pa = ((-2.0_f64).mul_add((alpha * 0.5).round(), alpha) * PI).sin();
        if (-0.5_f64).mul_add(log_r, phi_k) > 780.0 && sin_pa.abs() > 1e-8 {
            return Float::with_val(
                precision,
                if sin_pa < 0.0 {
                    Special::NegInfinity
                } else {
                    Special::Infinity
                },
            );
        }
        if (-0.5_f64).mul_add(log_r, -phi_k) > 780.0 {
            return Float::with_val(precision, Special::Infinity);
        }
    }
    Ball::converge(precision, precision, |working| {
        Ball::of(x).bessel_i(&Ball::of(nu), working)
    })
}

fn real_bessel_k(x: f64, nu: f64, precision: u32) -> Float {
    if x.is_nan() || !nu.is_finite() || x < 0.0 {
        return Float::with_val(precision, Special::Nan);
    }
    if x == 0.0 {
        return Float::with_val(precision, Special::Infinity);
    }
    if x.is_infinite() {
        return Float::with_val(precision, 0.0);
    }
    let alpha = nu.abs();
    let phi_k = debye_phi_k(alpha, x);
    let log_r = alpha.max(x).max(1.0).ln();
    if (-0.5_f64).mul_add(log_r, phi_k) > 760.0 {
        return Float::with_val(precision, Special::Infinity);
    }
    if phi_k + 16.0 < -780.0 {
        return Float::with_val(precision, Float::i_exp(1, -4096));
    }
    Ball::converge(precision, precision, |working| {
        Ball::of(x).bessel_k(&Ball::of(alpha), working)
    })
}

/// Hard operand draw for $J_{\nu}(x)$ and $Y_{\nu}(x)$: zeros, panel boundaries,
/// near-integers, turning points, negative orders, and huge $x$.
fn hard_jy(rng: &mut Rng, _draw: Draw) -> Operands<f64> {
    let reach = 16_i64;
    let (x, nu) = match rng.next() % 10 {
        0 => {
            let idx = usize::try_from(rng.next() % u64::try_from(BESSEL_ZEROS.len()).unwrap_or(1))
                .unwrap_or(0);
            let (z, order) = BESSEL_ZEROS
                .get(idx)
                .copied()
                .unwrap_or((2.404_825_557_695_773, 0.0));
            (rng.neighbour(z, reach).abs(), order)
        }
        1 => {
            let xi = usize::try_from(rng.next() % u64::try_from(X_EDGES.len()).unwrap_or(1))
                .unwrap_or(0);
            let ni = usize::try_from(rng.next() % u64::try_from(NU_SAMPLES.len()).unwrap_or(1))
                .unwrap_or(0);
            let x = X_EDGES.get(xi).copied().unwrap_or(2.0);
            let nu = NU_SAMPLES.get(ni).copied().unwrap_or(0.0);
            (rng.neighbour(x, reach).abs().max(f64::MIN_POSITIVE), nu)
        }
        2 => (
            rng.power_in(-20, 20).abs(),
            if rng.next() & 1 == 0 { 0.0 } else { 1.0 },
        ),
        3 => (6.0 * rng.unit(), 64.0 * (rng.unit() - 0.5)),
        4 => (
            58.0_f64.mul_add(rng.unit(), 6.0),
            128.0 * (rng.unit() - 0.5),
        ),
        5 => {
            let n = f64::from(u32::try_from(rng.next() % 64).unwrap_or(0));
            let delta = rng.power_in(-45, -6);
            (rng.power_in(-4, 7).abs(), n + delta)
        }
        6 => {
            let nu = 511.5_f64.mul_add(rng.unit(), 0.5);
            let x = nu * 1.5_f64.mul_add(rng.unit(), 0.5);
            (x, if rng.next() & 1 == 0 { nu } else { -nu })
        }
        7 => (rng.power_in(6, 950).abs(), 1024.0 * (rng.unit() - 0.5)),
        8 => {
            let n = f64::from(u32::try_from(rng.next() % 64).unwrap_or(0));
            (
                -rng.power_in(-4, 7).abs(),
                if rng.next() & 1 == 0 { n } else { -n },
            )
        }
        _ => {
            let k = f64::from(u32::try_from(rng.next() % 32).unwrap_or(0)) + 0.5;
            (
                rng.power_in(-6, 10).abs(),
                if rng.next() & 1 == 0 { k } else { -k },
            )
        }
    };
    [x, nu, 0.0, 0.0, 0.0, 0.0]
}

/// Hard operand draw for $I_{\nu}(x)$ and $K_{\nu}(x)$: small $x$, subnormal $K$,
/// near-integer orders, turning points, negative non-integer $I$ zeros, large $\nu$.
fn hard_ik(rng: &mut Rng, _draw: Draw) -> Operands<f64> {
    let reach = 16_i64;
    let (x, nu) = match rng.next() % 9 {
        0 => {
            let xi = usize::try_from(rng.next() % u64::try_from(X_EDGES.len()).unwrap_or(1))
                .unwrap_or(0);
            let ni = usize::try_from(rng.next() % u64::try_from(NU_SAMPLES.len()).unwrap_or(1))
                .unwrap_or(0);
            let x = X_EDGES.get(xi).copied().unwrap_or(2.0);
            let nu = NU_SAMPLES.get(ni).copied().unwrap_or(0.0);
            (rng.neighbour(x, reach).abs().max(f64::MIN_POSITIVE), nu)
        }
        1 => (
            rng.power_in(-20, 10).abs().min(745.0),
            if rng.next() & 1 == 0 { 0.0 } else { 1.0 },
        ),
        2 => {
            // Subnormal K_0/K_1/K_nu and near-overflow I_0/I_1
            let x = 40.0_f64.mul_add(rng.unit(), 705.0);
            let nu = 20.0 * (rng.unit() - 0.5);
            (x, nu)
        }
        3 => (24.0 * rng.unit(), 64.0 * (rng.unit() - 0.5)),
        4 => {
            let n = f64::from(u32::try_from(rng.next() % 64).unwrap_or(0));
            let delta = rng.power_in(-45, -6);
            (rng.power_in(-6, 6).abs(), n + delta)
        }
        5 => {
            let nu = 500.0 * rng.unit();
            (nu.mul_add(1.5_f64.mul_add(rng.unit(), 0.2), 0.1), nu)
        }
        6 => {
            // Laplace frontier x / nu approx 0.6627 for large orders
            let nu = rng.power_in(6, 15).abs();
            let ratio = 0.05_f64.mul_add(rng.unit() - 0.5, 0.662_743_4);
            (nu * ratio, nu)
        }
        7 => (
            rng.power_in(-4, 6).abs(),
            (-20.0_f64).mul_add(rng.unit(), -0.01),
        ),
        _ => {
            let n = f64::from(u32::try_from(rng.next() % 64).unwrap_or(0));
            (
                -rng.power_in(-4, 6).abs(),
                if rng.next() & 1 == 0 { n } else { -n },
            )
        }
    };
    [x, nu, 0.0, 0.0, 0.0, 0.0]
}
