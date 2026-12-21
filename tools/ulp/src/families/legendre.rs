//! The real associated Legendre function $P_{\nu}^{\mu}(x)$ on $[-1, 1]$ with
//! the Condon–Shortley phase: table entry, Arb reference (`legendre.md`), and
//! hard operands.

use num_anafis::Numeric;
use rug::{
    Float,
    float::{Constant, Special},
};

use super::{Ball, Bound, Draw, Function, Operands, Rng};

const MAX_HOBSON_NU: f64 = f64::from_bits(0x4230_0000_0000_0000);
const TWO_POW_53: f64 = f64::from_bits(0x4340_0000_0000_0000);
const EXACT_BITS: u32 = 2200;

/// Irrational roots `(root, degree)` of $P_{2}^{0}$, $P_{3}^{0}$, $P_{4}^{0}$,
/// and $P_{5}^{0}$.
const SMALL_ROOTS: [(f64, f64); 6] = [
    (0.577_350_269_189_625_7, 2.0),
    (0.774_596_669_241_483_4, 3.0),
    (0.339_981_043_584_856_3, 4.0),
    (0.861_136_311_594_052_6, 4.0),
    (0.538_469_310_105_683_1, 5.0),
    (0.906_179_845_938_664, 5.0),
];

impl Function {
    /// The real associated Legendre function $P_{\nu}^{\mu}(x)$.
    pub fn legendre() -> Vec<Self> {
        vec![Self {
            name: "assoc_legendre",
            real: Some(
                real!([x, nu, mu] => Numeric::assoc_legendre(&x, &nu, &mu), |precision| {
                    real_legendre(x.to_f64(), nu.to_f64(), mu.to_f64(), precision)
                })
                .bounded(Bound::half_plus(18), Bound::half_plus(7))
                .nan_on_gate(|&[x, nu, mu, ..], _, _| {
                    let nu_p = if nu < -0.5 { -1.0 - nu } else { nu };
                    x.is_finite()
                        && nu.is_finite()
                        && mu.is_finite()
                        && x.abs() < 1.0
                        && x != 0.0
                        && !(x > 0.0 && mu <= -180.0)
                        && nu_p != 0.0
                        && nu_p.to_bits() != 1.0_f64.to_bits()
                        && !in_gate(x, nu_p, mu, ((1.0 - x) * (1.0 + x)).sqrt())
                })
                .hard(hard_legendre),
            ),
            complex: None,
        }]
    }
}

/// Real $P_{\nu}^{\mu}(x)$ via Arb (`arb_hypgeom_legendre_p`), with exact
/// endpoints $x = \pm 1$, exact origin $x = 0$, certified Arb-ball Hobson on
/// large degrees, and Arb-ball upward recurrence where FLINT's direct
/// hypergeometric series hits its term cap on $x > 0$.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    reason = "Exact integer and endpoint checks match the kernel contract"
)]
fn real_legendre(x: f64, nu: f64, mu: f64, precision: u32) -> Float {
    if !x.is_finite() || !nu.is_finite() || !mu.is_finite() || x.abs() > 1.0 {
        return Float::with_val(precision, Special::Nan);
    }
    let (nu_int, mu_int) = (nu.trunc() == nu, mu.trunc() == mu);
    let nu_p = if nu < -0.5 { -1.0 - nu } else { nu };
    if nu_int && mu_int && mu > 0.0 && (mu > nu_p || (nu <= -TWO_POW_53 && mu == -nu)) {
        return Float::with_val(precision, Special::Zero);
    }
    if x == 1.0 {
        return if mu == 0.0 {
            Float::with_val(precision, 1.0)
        } else if mu < 0.0 || mu_int {
            Float::with_val(precision, Special::Zero)
        } else if (mu.floor() as u64) & 1 == 1 {
            Float::with_val(precision, Special::NegInfinity)
        } else {
            Float::with_val(precision, Special::Infinity)
        };
    }
    if x == -1.0 {
        return endpoint_minus_one(nu, nu_p, nu_int, mu, precision);
    }
    if x > 0.0 && mu <= -180.0 {
        return Float::with_val(precision, Special::Zero);
    }
    if x == 0.0 {
        return eval_zero(nu, mu, precision);
    }
    if (nu_p == 0.0 || nu_p == 1.0) && mu.abs() >= 1e9 {
        if mu <= -1e9 {
            return Float::with_val(precision, Special::Zero);
        }
        let odd = ((mu.floor() / 2.0).fract()) != 0.0;
        return Float::with_val(
            precision,
            if odd {
                Special::NegInfinity
            } else {
                Special::Infinity
            },
        );
    }
    let sin_t = ((1.0 - x) * (1.0 + x)).sqrt();
    if nu_p != 0.0 && nu_p != 1.0 && !in_gate(x, nu_p, mu, sin_t) && (nu_p > 1024.0 || mu.abs() > 1024.0) {
        return Float::with_val(precision, Special::Nan);
    }
    Ball::converge(precision, precision, |working| {
        let nu_b = if nu < -0.5 {
            Ball::of(-1.0).sub(&Ball::of(nu), working)
        } else {
            Ball::of(nu)
        };
        let mu_b = Ball::of(mu);
        if nu_p >= 40.0
            && mu.abs() <= 64.0
            && nu_p + mu + 1.0 > 0.25
            && nu_p * sin_t >= 160.0_f64.max(0.5 * mu * mu)
        {
            let h = hobson_ball(x, &nu_b, &mu_b, nu_p, mu, working);
            if h.is_accurate(precision) {
                return h;
            }
        }
        let direct = Ball::of(x).legendre_p(&nu_b, &mu_b, working);
        if direct.is_accurate(precision) || nu_p > 512.0 || mu.abs() > 512.0 {
            return direct;
        }
        if x > 0.0 {
            return pos_ball(x, &nu_b, &mu_b, nu_p, mu, working);
        }
        if !mu_int {
            let (p_pos, p_neg) = (
                pos_ball(-x, &nu_b, &mu_b, nu_p, mu, working),
                pos_ball(-x, &nu_b, &mu_b.neg(), nu_p, -mu, working),
            );
            let rg1 = nu_b.add(&mu_b, working).neg().rgamma(working);
            let rg2 = nu_b
                .sub(&mu_b, working)
                .add_u64(1, working)
                .rgamma(working);
            let t1 = Ball::pi(working)
                .mul(&rg1, working)
                .mul(&rg2, working)
                .mul(&p_neg, working);
            let t2 = nu_b.sin_pi(working).mul(&p_pos, working);
            return t1
                .add(&t2, working)
                .neg()
                .div(&mu_b.sin_pi(working), working);
        }
        direct
    })
}

fn in_gate(x: f64, nu_p: f64, mu: f64, sin_t: f64) -> bool {
    (nu_p <= 512.0 && mu.abs() <= 512.0)
        || (nu_p <= MAX_HOBSON_NU
            && mu.abs() <= 64.0
            && ((nu_p + mu + 1.0 > 0.25 && nu_p * sin_t >= 45.0_f64.max(0.25 * mu * mu))
                || nu_p * ((1.0 - x.abs()) * 0.5).sqrt() <= 32.0))
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Exact parity and floor checks match DLMF 14.8.1-2 and 14.9.8/14.9.10"
)]
fn endpoint_minus_one(nu: f64, nu_p: f64, nu_int: bool, mu: f64, precision: u32) -> Float {
    if mu >= 0.0 {
        if nu_int {
            if mu > 0.0 {
                return Float::with_val(precision, Special::Zero);
            }
            let odd = if nu < -0.5 {
                (-nu) >= TWO_POW_53 || (((-nu) as u64) & 1) == 0
            } else {
                nu < TWO_POW_53 && ((nu as u64) & 1) == 1
            };
            return Float::with_val(precision, if odd { -1.0 } else { 1.0 });
        }
        let even_floor = Float::with_val(
            EXACT_BITS,
            Float::with_val(EXACT_BITS, nu_p.floor()) / 2,
        )
        .is_integer();
        return Float::with_val(
            precision,
            if even_floor {
                Special::NegInfinity
            } else {
                Special::Infinity
            },
        );
    }
    let sum = if nu < -0.5 {
        Float::with_val(EXACT_BITS, -1.0) - Float::with_val(EXACT_BITS, nu)
            + Float::with_val(EXACT_BITS, mu)
    } else {
        Float::with_val(EXACT_BITS, nu) + Float::with_val(EXACT_BITS, mu)
    };
    if sum >= 0.0 && sum.is_integer() {
        return Float::with_val(precision, Special::Zero);
    }
    let pos = sum < 0.0
        || !Float::with_val(EXACT_BITS, Float::with_val(EXACT_BITS, sum.floor_ref()) / 2)
            .is_integer();
    Float::with_val(
        precision,
        if pos {
            Special::Infinity
        } else {
            Special::NegInfinity
        },
    )
}

fn sin_pi_exact(x: &Float) -> Float {
    let q = Float::with_val(EXACT_BITS, x / 2_i32).round();
    let r = Float::with_val(EXACT_BITS, x - q * 2_i32);
    let s_arg = if r > 0.5 {
        Float::with_val(EXACT_BITS, 1_i32 - &r)
    } else if r < -0.5 {
        Float::with_val(EXACT_BITS, -1_i32 - &r)
    } else {
        r
    };
    (s_arg * Float::with_val(EXACT_BITS, Constant::Pi)).sin()
}

fn eval_zero_stirling(a_f: &Float, b_f: &Float, mu_f: &Float, precision: u32) -> Float {
    let delta_f = Float::with_val(EXACT_BITS, mu_f - 0.5);
    let sin_b = sin_pi_exact(b_f);
    let neg = sin_b < 0.0;
    if delta_f > 1000.0 {
        return Float::with_val(precision, if neg { Special::NegInfinity } else { Special::Infinity });
    }
    if delta_f < -1000.0 {
        return Float::with_val(precision, Special::Zero);
    }
    let u = Float::with_val(EXACT_BITS, &delta_f / a_f);
    let ln1p_u = Float::with_val(EXACT_BITS, u.ln_1p_ref());
    let st_corr = |z: &Float| {
        let inv = Float::with_val(EXACT_BITS, z.recip_ref());
        let inv2 = Float::with_val(EXACT_BITS, &inv * &inv);
        let mut acc = Float::with_val(EXACT_BITS, -691.0) / 360_360.0;
        for (num, den) in [(1.0, 1188.0), (-1.0, 1680.0), (1.0, 1260.0), (-1.0, 360.0), (1.0, 12.0)] {
            acc = acc * &inv2 + Float::with_val(EXACT_BITS, num) / den;
        }
        acc * inv
    };
    let z1 = Float::with_val(EXACT_BITS, a_f + &delta_f);
    let ratio = Float::with_val(EXACT_BITS, &delta_f * Float::with_val(EXACT_BITS, a_f.ln_ref()))
        + Float::with_val(EXACT_BITS, a_f * Float::with_val(EXACT_BITS, &ln1p_u - &u))
        + Float::with_val(EXACT_BITS, &delta_f - 0.5) * ln1p_u
        + st_corr(&z1)
        - st_corr(a_f);
    let half_ln_pi = Float::with_val(EXACT_BITS, Constant::Pi).ln() / 2.0;
    let expo: Float = mu_f * Float::with_val(EXACT_BITS, Constant::Log2)
        + ratio
        + Float::with_val(EXACT_BITS, sin_b.abs_ref()).ln()
        - half_ln_pi;
    if expo > 800.0 {
        return Float::with_val(precision, if neg { Special::NegInfinity } else { Special::Infinity });
    }
    if expo < -800.0 {
        return Float::with_val(precision, Special::Zero);
    }
    let res = expo.exp();
    Float::with_val(precision, if neg { -res } else { res })
}

fn eval_zero(nu: f64, mu: f64, precision: u32) -> Float {
    if mu <= -180.0 {
        return Float::with_val(precision, Special::Zero);
    }
    let nu_f = if nu < -0.5 {
        Float::with_val(EXACT_BITS, -1.0) - Float::with_val(EXACT_BITS, nu)
    } else {
        Float::with_val(EXACT_BITS, nu)
    };
    let mu_f = Float::with_val(EXACT_BITS, mu);
    let mut a_f = Float::with_val(EXACT_BITS, &nu_f - &mu_f);
    a_f += 2_i32;
    a_f /= 2_i32;
    let mut b_f = Float::with_val(EXACT_BITS, 1_i32 - &nu_f);
    b_f -= &mu_f;
    b_f /= 2_i32;
    if (a_f <= 0.0 && a_f.is_integer()) || (b_f <= 0.0 && b_f.is_integer()) {
        return Float::with_val(precision, Special::Zero);
    }
    if a_f >= 16.0 && b_f <= -15.0 && a_f > 1e12 {
        return eval_zero_stirling(&a_f, &b_f, &mu_f, precision);
    }
    if !(a_f >= 16.0 && b_f <= -15.0)
        && (Float::with_val(64, a_f.abs_ref()) > 1e6 || Float::with_val(64, b_f.abs_ref()) > 1e6)
    {
        let neg = (a_f < 0.0 && sin_pi_exact(&a_f) < 0.0) ^ (sin_pi_exact(&b_f) < 0.0);
        return Float::with_val(precision, if neg { Special::NegInfinity } else { Special::Infinity });
    }
    Ball::converge(precision, precision, |working| {
        let nu_b = if nu < -0.5 {
            Ball::of(-1.0).sub(&Ball::of(nu), working)
        } else {
            Ball::of(nu)
        };
        let mu_b = Ball::of(mu);
        let a = nu_b.sub(&mu_b, working).add_u64(2, working).scale(-1);
        let b = Ball::of(1.0).sub(&nu_b, working).sub(&mu_b, working).scale(-1);
        let two_mu = Ball::of(2.0).pow(&mu_b, working);
        if a_f >= 16.0 && b_f <= -15.0 {
            let ratio = Ball::of(1.0)
                .sub(&b, working)
                .lgamma(working)
                .sub(&a.lgamma(working), working)
                .exp(working);
            two_mu
                .mul(&Ball::sqrt_pi(working).inv(working), working)
                .mul(&b.sin_pi(working), working)
                .mul(&ratio, working)
        } else {
            two_mu
                .mul(&Ball::sqrt_pi(working), working)
                .mul(&a.rgamma(working), working)
                .mul(&b.rgamma(working), working)
        }
    })
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "Loop upper bound is clamped to [20, 400]"
)]
fn hobson_ball(x: f64, nu_b: &Ball, mu_b: &Ball, nu_p: f64, mu: f64, working: i64) -> Ball {
    let x_b = Ball::of(x);
    let theta = x_b.acos(working);
    let st = Ball::of(1.0)
        .sub(&x_b, working)
        .mul(&Ball::of(1.0).add(&x_b, working), working)
        .sqrt(working);
    let pi = Ball::pi(working);
    let phi0 = nu_b.add(&Ball::of(0.5), working).mul(&theta, working).add(
        &mu_b.sub(&Ball::of(0.5), working).mul(&pi.scale(-1), working),
        working,
    );
    let (mut sp, mut cp) = phi0.sin_cos(working);
    let (mu2, inv_2st) = (mu_b.sqr(working), st.scale(1).inv(working));
    let (mut sum, mut coeff, mut rem) = (Ball::of(0.0), Ball::of(1.0), Ball::of(0.0));
    let max_k = (2.0 * nu_p * ((1.0 - x) * (1.0 + x)).sqrt()).clamp(20.0, 400.0) as u64;
    let mu_lim = mu.abs() as u64 + 4;
    for k in 0..max_k {
        sum = sum.add(&coeff.mul(&cp, working), working);
        let num = Ball::of_u64(k)
            .add(&Ball::of(0.5), working)
            .sqr(working)
            .sub(&mu2, working);
        let den = Ball::of_u64(k + 1).mul(&nu_b.add(&Ball::of(1.5), working).add_u64(k, working), working);
        let next_c = coeff
            .mul(&num, working)
            .div(&den, working)
            .mul(&inv_2st, working);
        if (k > mu_lim
            && (next_c.log2_abs_upper() > coeff.log2_abs_upper() || next_c.below_shift(-working)))
            || k + 1 == max_k
        {
            rem = coeff.abs().scale(4).div(&st, working);
            break;
        }
        coeff = next_c;
        let ncp = cp.mul(&st, working).add(&sp.mul(&x_b, working), working);
        sp = sp.mul(&st, working).sub(&cp.mul(&x_b, working), working);
        cp = ncp;
    }
    sum.add_error(&rem);
    let pre = nu_b
        .add(mu_b, working)
        .add_u64(1, working)
        .lgamma(working)
        .sub(&nu_b.add(&Ball::of(1.5), working).lgamma(working), working)
        .exp(working)
        .mul(
            &Ball::of(2.0).div(&pi.mul(&st, working), working).sqrt(working),
            working,
        );
    pre.mul(&sum, working)
}

#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    reason = "Shifts in [0, 512] convert exactly to u64; exact trunc detects integer mu"
)]
fn pos_ball(x: f64, nu_b: &Ball, mu_b: &Ball, nu_p: f64, mu: f64, working: i64) -> Ball {
    let neg_mu = |m_b: &Ball| {
        let x_b = Ball::of(x);
        if nu_p <= 2.0 {
            return x_b.legendre_p(nu_b, m_b, working);
        }
        let n_steps = nu_p.round() as u64;
        let alpha = nu_b.sub(&Ball::of_u64(n_steps), working);
        let mut p0 = x_b.legendre_p(&alpha, m_b, working);
        let mut p1 = x_b.legendre_p(&alpha.add_u64(1, working), m_b, working);
        for k in 1..n_steps {
            let ak = alpha.add_u64(k, working);
            let num = ak
                .scale(1)
                .add_u64(1, working)
                .mul(&x_b, working)
                .mul(&p1, working)
                .sub(&ak.add(m_b, working).mul(&p0, working), working);
            let den = ak.sub(m_b, working).add_u64(1, working);
            p0 = p1;
            p1 = num.div(&den, working);
        }
        p1
    };
    if mu <= 0.0 {
        return neg_mu(mu_b);
    }
    if mu.trunc() == mu {
        let m = mu as u64;
        let mut val = neg_mu(&mu_b.neg());
        let base = nu_b.sub(&Ball::of_u64(m), working).add_u64(1, working);
        for j in 0..(2 * m) {
            val = val.mul(&base.add_u64(j, working), working);
        }
        return if m & 1 == 1 { val.neg() } else { val };
    }
    let m_steps = mu.ceil() as u64;
    let beta = mu_b.sub(&Ball::of_u64(m_steps), working);
    let mut p_prev = neg_mu(&beta.sub(&Ball::of(1.0), working));
    let mut p_curr = neg_mu(&beta);
    let x_b = Ball::of(x);
    let st = Ball::of(1.0)
        .sub(&x_b, working)
        .mul(&Ball::of(1.0).add(&x_b, working), working)
        .sqrt(working);
    let cot_fac = x_b.scale(1).div(&st, working);
    for j in 0..m_steps {
        let mj = beta.add_u64(j, working);
        let c1 = mj.mul(&cot_fac, working).mul(&p_curr, working).neg();
        let c2 = nu_b
            .add(&mj, working)
            .mul(&nu_b.sub(&mj, working).add_u64(1, working), working)
            .mul(&p_prev, working)
            .neg();
        p_prev = p_curr;
        p_curr = c1.add(&c2, working);
    }
    p_curr
}

/// Hard operands covering endpoints $x = \pm 1$, origin $x = 0$, closed forms,
/// integer recurrences and roots, continuous $x > 0$ and $x < 0$ (integer,
/// near-integer, tiny, and general $\mu$), Hobson, and large-$\nu$
/// near-endpoint strips.
fn hard_legendre(rng: &mut Rng, draw: Draw) -> Operands<f64> {
    let reach: i64 = if rng.next() & 1 == 0 { 8 } else { 8 << 29 };
    let sign = if rng.next() & 1 == 0 { 1.0 } else { -1.0 };
    let (x, nu, mu) = match rng.next() % 10 {
        0 => {
            let x = match rng.next() % 3 {
                0 => 1.0,
                1 => -1.0,
                _ => 0.0_f64.copysign(sign),
            };
            let nu = if rng.next() & 1 == 0 {
                f64::from(i32::try_from(rng.next() % 400).unwrap_or(0) - 200)
            } else {
                400.0_f64.mul_add(rng.unit(), -200.0)
            };
            let mu = if rng.next() & 1 == 0 {
                f64::from(i32::try_from(rng.next() % 120).unwrap_or(0) - 60)
            } else {
                250.0_f64.mul_add(rng.unit(), -185.0)
            };
            (x, nu, mu)
        }
        1 if rng.next() & 1 == 0 => {
            let (root, deg) = rng.pick(&SMALL_ROOTS);
            (rng.neighbour(root * sign, reach), if rng.next() & 1 == 0 { deg } else { -1.0 - deg }, 0.0)
        }
        1 => {
            let x = 2.0_f64.mul_add(rng.unit(), -1.0);
            let nu = f64::from(i32::try_from(rng.next() % 4).unwrap_or(0) - 2);
            let mu = if rng.next() & 1 == 0 { rng.neighbour(x, reach) } else { 300.0_f64.mul_add(rng.unit(), -185.0) };
            (x, nu, mu)
        }
        2 => {
            let n = 2 + u32::try_from(rng.next() % 511).unwrap_or(0);
            let m = if rng.next().trailing_zeros() >= 2 {
                -i32::try_from(n.min(30) + 1 + u32::try_from(rng.next() % 20).unwrap_or(0)).unwrap_or(1)
            } else {
                let lim = u64::from(n.min(200));
                i32::try_from(rng.next() % (2 * lim + 5)).unwrap_or(0) - i32::try_from(lim + 2).unwrap_or(0)
            };
            let x = sign * (1.0 - rng.power_in(-35, -1).abs()).clamp(-1.0, 1.0);
            (x, if rng.next() & 1 == 0 { f64::from(n) } else { -1.0 - f64::from(n) }, f64::from(m))
        }
        3..=4 => {
            let x = if rng.next() & 1 == 0 { rng.unit().max(f64::MIN_POSITIVE) } else { 1.0 - rng.power_in(-40, -3).abs() };
            let nu_p = 512.0 * rng.unit();
            let nu = if rng.next().trailing_zeros() >= 2 { -1.0 - nu_p } else { nu_p };
            let mu = match rng.next() % 4 {
                0 => -185.0 * rng.unit(),
                1 => f64::from(i32::try_from(rng.next() % 120).unwrap_or(0) - 60),
                2 => {
                    let base = f64::from(i32::try_from(rng.next() % 80).unwrap_or(0) - 40);
                    rng.neighbour(base, reach)
                }
                _ => 400.0_f64.mul_add(rng.unit(), -200.0),
            };
            (x, nu, mu)
        }
        5..=6 => {
            let x = if rng.next() & 1 == 0 { -rng.unit().max(f64::MIN_POSITIVE) } else { -(1.0 - rng.power_in(-35, -3).abs()) };
            let nu_p = 512.0 * rng.unit();
            let nu = if rng.next().trailing_zeros() >= 2 { -1.0 - nu_p } else { nu_p };
            let mu = match rng.next() % 5 {
                0 => f64::from(u32::try_from(rng.next() % 60).unwrap_or(0)),
                1 => -f64::from(1 + u32::try_from(rng.next() % 60).unwrap_or(0)),
                2 => rng.power_in(-150, -110),
                3 => f64::from(i32::try_from(rng.next() % 40).unwrap_or(0) - 20) + rng.power_in(-45, -5),
                _ => 240.0_f64.mul_add(rng.unit(), -120.0),
            };
            (x, nu, mu)
        }
        7..=8 => {
            let nu_p = if rng.next() & 1 == 0 { 500.0_f64.mul_add(rng.unit(), 24.0) } else { rng.power_in(9, 35).abs() };
            let mu = if rng.next() & 1 == 0 { 0.0 } else { 128.0_f64.mul_add(rng.unit(), -64.0) };
            let x = if rng.next() & 1 == 0 {
                sign * 0.95 * rng.unit()
            } else {
                let ratio = 31.0 * rng.unit() / nu_p;
                sign * (-2.0 * ratio).mul_add(ratio, 1.0).clamp(-1.0, 1.0)
            };
            (x, if rng.next().trailing_zeros() >= 2 { -1.0 - nu_p } else { nu_p }, mu)
        }
        _ => {
            let raw = draw(rng);
            (if raw.abs() <= 1.0 { raw } else { 1.0 / raw }, draw(rng), draw(rng))
        }
    };
    [x, nu, mu, 0.0, 0.0, 0.0]
}
