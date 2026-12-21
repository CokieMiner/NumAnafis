//! 256-bit `Quad` inverse-cosine and Eulerian primitives for `LegendreCold`
//! (`legendre_quad.md`).

use super::{Arcsine, Quad, Tables};

const EULER_Q: Quad = Quad::from_parts(false, -1, Tables::LEGENDRE_EULER_GAMMA_QUAD);
const LOG_ROOT_TWO_PI_Q: Quad =
    Quad::from_parts(false, -1, Tables::LEGENDRE_LOG_ROOT_TWO_PI_QUAD);

/// 256-bit `Quad` $\arccos$ and Eulerian primitives used by `LegendreCold`.
#[derive(Clone, Copy, Debug)]
pub struct LegendreQuad;

impl LegendreQuad {
    /// Certified 256-bit Euler–Mascheroni constant $\gamma$.
    pub const EULER: Quad = EULER_Q;

    /// 256-bit `Quad` $\arccos(x)$ on $|x| < 1$ via three Newton steps from
    /// `Arcsine::acos(x)`.
    pub fn acos(x: f64, x_q: Quad, st: Quad) -> Quad {
        let mut th = Quad::from_f64(Arcsine::acos(x));
        let inv_st = st.recip();
        for _ in 0..3 {
            let (_, c) = th.sin_cos_rad();
            th = th.add(c.add(x_q.negated()).mul(inv_st));
        }
        th
    }

    /// 256-bit `Quad` $1/\Gamma(z)$ for any finite $z$ ($|z| \le 2000$).
    pub fn rgamma(z: Quad) -> Quad {
        if z.round() >= 0.5 {
            return Self::lgamma_pos(z).negated().exp();
        }
        let (sin_z, _) = z.sin_cos_pi();
        if sin_z.is_zero() {
            return Quad::ZERO;
        }
        let g_ref = Self::lgamma_pos(Quad::ONE.add(z.negated())).exp();
        sin_z.mul(Quad::PI.recip()).mul(g_ref)
    }

    /// 256-bit `Quad` $\ln\Gamma(z)$ for $z > 0$ via recurrence to $z \ge 128$
    /// and 25-term Stirling series (`legendre.py`).
    pub fn lgamma_pos(mut z: Quad) -> Quad {
        let mut prod = Quad::ONE;
        while z.exponent() < 7 {
            prod = prod.mul(z);
            z = z.add(Quad::ONE);
        }
        let b_fac = bernoulli_over_fac();
        let inv_z = z.recip();
        let inv_z2 = inv_z.mul(inv_z);
        let (mut pow, mut fac, mut tail) = (inv_z, Quad::ONE, Quad::ZERO);
        for (j, &bf) in b_fac.iter().enumerate().skip(1) {
            let j_u = u64::try_from(j).unwrap_or(1);
            if j_u > 1 {
                fac = fac.mul(Quad::from_u64((2 * j_u - 3) * (2 * j_u - 2)));
            }
            let mag = bf.mul(fac).mul(pow);
            tail = tail.add(if j & 1 == 0 { mag.negated() } else { mag });
            pow = pow.mul(inv_z2);
        }
        let half = Quad::ONE.scale(-1);
        let stirling = z
            .add(half.negated())
            .mul(z.ln())
            .add(z.negated())
            .add(LOG_ROOT_TWO_PI_Q)
            .add(tail);
        stirling.add(prod.ln().negated())
    }

    /// 256-bit `Quad` $\psi(z)$ for $z > 0$ via recurrence to $z \ge 128$ and
    /// 25-term Stirling series (`legendre.py`).
    pub fn digamma_pos(mut z: Quad) -> Quad {
        let mut shift = Quad::ZERO;
        while z.exponent() < 7 {
            shift = shift.add(z.recip());
            z = z.add(Quad::ONE);
        }
        let b_fac = bernoulli_over_fac();
        let inv_z = z.recip();
        let inv_z2 = inv_z.mul(inv_z);
        let (mut pow, mut fac, mut tail) = (inv_z2, Quad::ONE, Quad::ZERO);
        for (j, &bf) in b_fac.iter().enumerate().skip(1) {
            let j_u = u64::try_from(j).unwrap_or(1);
            if j_u > 1 {
                fac = fac.mul(Quad::from_u64((2 * j_u - 2) * (2 * j_u - 1)));
            }
            let mag = bf.mul(fac).mul(pow);
            tail = tail.add(if j & 1 == 1 { mag.negated() } else { mag });
            pow = pow.mul(inv_z2);
        }
        z.ln()
            .add(inv_z.scale(-1).negated())
            .add(tail)
            .add(shift.negated())
    }
}

/// Tangent-number Bernoulli table $|B_{2j}|/(2j)!$ for $j = 1, \dots, 25$.
fn bernoulli_over_fac() -> [Quad; 26] {
    let mut tan_c = [Quad::ZERO; 26];
    tan_c[1] = Quad::ONE;
    for j in 2..=25_usize {
        let mut s = Quad::ZERO;
        for k in 1..j {
            let tk = tan_c.get(k).copied().unwrap_or(Quad::ZERO);
            let tjk = tan_c.get(j - k).copied().unwrap_or(Quad::ZERO);
            s = s.add(tk.mul(tjk));
        }
        if let Some(slot) = tan_c.get_mut(j) {
            *slot = s.mul(Quad::from_u64(u64::try_from(2 * j - 1).unwrap_or(1)).recip());
        }
    }
    let mut out = [Quad::ZERO; 26];
    for j in 1..=25_usize {
        let tj = tan_c.get(j).copied().unwrap_or(Quad::ZERO);
        let j_u = u64::try_from(j).unwrap_or(1);
        if let Some(slot) = out.get_mut(j) {
            *slot = tj
                .scale(-2 * i64::try_from(j).unwrap_or(0))
                .mul(Quad::from_u64((1_u64 << (2 * j_u)) - 1).recip());
        }
    }
    out
}
