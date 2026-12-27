//! 256-bit `Quad` cold paths for the real ordinary Bessel functions
//! $J_{\nu}(x)$ and $Y_{\nu}(x)$ (`bessel_quad.md`).
//!
//! Compiled once outside the FMA dispatcher and invoked only when the fast
//! double-word / `Wide` paths encounter deep zero or near-integer cancellation.

use super::{Binary, Quad, Rounding, Tables};

/// Maximum bits of cancellation accepted in a 256-bit `Quad` sum/recurrence
/// (leaving $> 60$ accurate bits before one final rounding to binary64).
const QUAD_CANCEL_LIMIT: i64 = 190;

/// 256-bit `Quad` cold evaluators for real ordinary Bessel functions.
#[derive(Clone, Copy, Debug)]
pub struct BesselQuad;

impl BesselQuad {
    /// 256-bit $\sqrt{2/\pi}$.
    const SQRT_TWO_OVER_PI: Quad =
        Quad::from_parts(false, -1, Tables::BESSEL_SQRT_TWO_OVER_PI_QUAD);

    /// 256-bit $2/\pi$.
    const TWO_OVER_PI: Quad = Quad::from_parts(false, -1, Tables::BESSEL_TWO_OVER_PI_QUAD);

    /// Cold 256-bit entry point for $J_{\nu}(x)$ or $Y_{\nu}(x)$ ($x > 0$, any $\nu$
    /// in the supported domain), including negative non-integer $\nu$ rotation.
    #[cold]
    #[inline(never)]
    pub fn eval_jy(nu: f64, x: f64, is_y: bool) -> f64 {
        let alpha = nu.abs();
        let Some((j_pos, y_pos)) = Self::jy_nonneg_quad(alpha, x) else {
            return f64::NAN;
        };
        let even_large = alpha >= f64::from_bits(0x4340_0000_0000_0000);
        let val = if nu >= 0.0 || even_large {
            if is_y { y_pos } else { j_pos }
        } else {
            let turns = 2.0 * Rounding::round(0.5 * alpha);
            let (s_pa, c_pa) = Quad::from_f64(alpha - turns).sin_cos_pi();
            if is_y {
                s_pa.mul(j_pos).add(c_pa.mul(y_pos))
            } else {
                c_pa.mul(j_pos).add(s_pa.mul(y_pos).negated())
            }
        };
        let env_exp = if nu < 0.0 && !even_large {
            j_pos.exponent().max(y_pos.exponent())
        } else if x >= alpha {
            -(x.exponent() >> 1)
        } else {
            val.exponent()
        };
        if !val.is_zero() && env_exp - val.exponent() > QUAD_CANCEL_LIMIT {
            return f64::NAN;
        }
        val.round()
    }

    /// 256-bit $(J_{\nu}(x), Y_{\nu}(x))$ for $\nu \ge 0$ and $x > 0$.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "nu is nonnegative and <= 512 on the cold Quad path"
    )]
    fn jy_nonneg_quad(nu: f64, x: f64) -> Option<(Quad, Quad)> {
        let (qnu, qx) = (Quad::from_f64(nu), Quad::from_f64(x));
        if x <= 6.0 {
            let j_val = Self::j_series(qnu, qx)?;
            let n = Rounding::round(nu) as u64;
            let mu = qnu.add(Quad::from_u64(n).negated());
            let (mut y_prev, mut y_cur) = Self::temme_y_pair(mu, qx)?;
            if n == 0 {
                return Some((j_val, y_prev));
            }
            let two_inv_x = qx.recip().scale(1);
            let mut m = mu.add(Quad::ONE);
            for _ in 0..(n - 1) {
                let y_next = m.mul(two_inv_x).mul(y_cur).add(y_prev.negated());
                (y_prev, y_cur) = (y_cur, y_next);
                m = m.add(Quad::ONE);
            }
            return Some((j_val, y_cur));
        }
        if x >= 92.0
            && let Some((p, q)) = Self::hankel_pq_quad(qnu, qx)
        {
            let (s_chi, c_chi) = Self::sin_cos_hankel_phase(x, nu);
            let amp = Self::SQRT_TWO_OVER_PI.mul(qx.sqrt().recip());
            return Some((
                amp.mul(p.mul(c_chi).add(q.mul(s_chi).negated())),
                amp.mul(p.mul(s_chi).add(q.mul(c_chi))),
            ));
        }
        if nu > 512.0 {
            return None;
        }
        if x >= 92.0 && x >= nu {
            let n = Rounding::round(nu) as u32;
            let mu_f64 = nu - f64::from(n);
            let mu = Quad::from_f64(mu_f64);
            let mu1 = mu.add(Quad::ONE);
            if let (Some((p0, q0)), Some((p1, q1))) =
                (Self::hankel_pq_quad(mu, qx), Self::hankel_pq_quad(mu1, qx))
            {
                let (s0, c0) = Self::sin_cos_hankel_phase(x, mu_f64);
                let (s1, c1) = (c0.negated(), s0);
                let amp = Self::SQRT_TWO_OVER_PI.mul(qx.sqrt().recip());
                let mut j_prev = amp.mul(p0.mul(c0).add(q0.mul(s0).negated()));
                let mut j_cur = amp.mul(p1.mul(c1).add(q1.mul(s1).negated()));
                let mut y_prev = amp.mul(p0.mul(s0).add(q0.mul(c0)));
                let mut y_cur = amp.mul(p1.mul(s1).add(q1.mul(c1)));
                if n == 0 {
                    return Some((j_prev, y_prev));
                }
                let two_inv_x = qx.recip().scale(1);
                let mut m = mu1;
                for _ in 0..(n - 1) {
                    let fac = m.mul(two_inv_x);
                    (j_prev, j_cur) = (j_cur, fac.mul(j_cur).add(j_prev.negated()));
                    (y_prev, y_cur) = (y_cur, fac.mul(y_cur).add(y_prev.negated()));
                    m = m.add(Quad::ONE);
                }
                return Some((j_cur, y_cur));
            }
        }
        Self::steed_jy(qnu, qx)
    }

    /// 256-bit power series for $J_{\nu}(x)$ ($\nu \ge 0$, $x > 0$) with cancellation gate.
    fn j_series(nu: Quad, x: Quad) -> Option<Quad> {
        let half_x = x.scale(-1);
        let neg_t = half_x.mul(half_x).negated();
        let pre = if nu.is_zero() {
            Quad::ONE
        } else {
            nu.mul(half_x.ln())
                .add(Quad::lgamma_pos(nu.add(Quad::ONE)).negated())
                .exp()
        };
        let (mut sum, mut term, mut peak_exp) = (Quad::ONE, Quad::ONE, 0_i64);
        for k in 1_u64..=400 {
            let denom = Quad::from_u64(k).mul(nu.add(Quad::from_u64(k)));
            term = term.mul(neg_t).mul(denom.recip());
            if !term.is_zero() {
                peak_exp = peak_exp.max(term.exponent());
            }
            sum = sum.add(term);
            if term.is_zero() || term.exponent() < peak_exp - 265 {
                break;
            }
        }
        if sum.is_zero() || peak_exp - sum.exponent() > QUAD_CANCEL_LIMIT {
            return None;
        }
        Some(pre.mul(sum))
    }

    /// 256-bit Temme singularity-free series for $(Y_{\alpha}(x), Y_{\alpha + 1}(x))$
    /// with $|\alpha| \le 1/2$ and $0 < x \le 12$.
    #[inline(never)]
    fn temme_y_pair(alpha: Quad, x: Quad) -> Option<(Quad, Quad)> {
        let half_x = x.scale(-1);
        let mu = half_x.recip().ln();
        let (g1, g2) = Self::temme_g1_g2(alpha);
        let (amu, cosh_amu, sinh_over_a) = Self::temme_cosh_sinh_quad(alpha, mu);
        let (sin_pa, cos_pa) = alpha.sin_cos_pi();
        let (sinc_pi, sin_half_sq_over_a) = if alpha.is_zero() {
            (Quad::ONE, Quad::ZERO)
        } else {
            let (s_half, _) = alpha.scale(-1).sin_cos_pi();
            (
                Quad::PI.mul(alpha).mul(sin_pa.recip()),
                s_half.mul(s_half).mul(alpha.recip()),
            )
        };
        let inv_pi = Quad::PI.recip();
        let (p0, q0) = if alpha.is_zero() {
            (inv_pi, inv_pi)
        } else {
            let xh_neg_a = amu.exp();
            let gp = Quad::lgamma_pos(Quad::ONE.add(alpha)).exp();
            let gm = Quad::lgamma_pos(Quad::ONE.add(alpha.negated())).exp();
            (
                xh_neg_a.mul(gp).mul(inv_pi),
                xh_neg_a.recip().mul(gm).mul(inv_pi),
            )
        };
        let mut f_term = Self::TWO_OVER_PI
            .mul(sinc_pi)
            .mul(cosh_amu.mul(g1).add(sinh_over_a.mul(g2)))
            .add(sin_half_sq_over_a.scale(1).mul(q0));
        let (mut p_term, mut q_term, mut coeff) = (p0, q0, Quad::ONE);
        let (mut s0, mut s1) = (f_term, p_term);
        let mut peak0 = if f_term.is_zero() {
            -1000
        } else {
            f_term.exponent()
        };
        let mut peak1 = if p_term.is_zero() {
            -1000
        } else {
            p_term.exponent()
        };
        let (neg_t, a2) = (half_x.mul(half_x).negated(), alpha.mul(alpha));
        for idx in 1_u64..=180 {
            let qk = Quad::from_u64(idx);
            let k2_m_a2 = qk.mul(qk).add(a2.negated());
            f_term = qk
                .mul(f_term)
                .add(p_term)
                .add(cos_pa.mul(q_term))
                .mul(k2_m_a2.recip());
            coeff = coeff.mul(neg_t).mul(qk.recip());
            p_term = p_term.mul(qk.add(alpha.negated()).recip());
            q_term = q_term.mul(qk.add(alpha).recip());
            let t0 = coeff.mul(f_term);
            let t1 = coeff.mul(p_term.add(qk.mul(f_term).negated()));
            if !t0.is_zero() {
                peak0 = peak0.max(t0.exponent());
            }
            if !t1.is_zero() {
                peak1 = peak1.max(t1.exponent());
            }
            s0 = s0.add(t0);
            s1 = s1.add(t1);
            if (t0.is_zero() || t0.exponent() < peak0 - 265)
                && (t1.is_zero() || t1.exponent() < peak1 - 265)
            {
                break;
            }
        }
        if s0.is_zero() || peak0 - s0.exponent() > QUAD_CANCEL_LIMIT {
            return None;
        }
        if s1.is_zero() || peak1 - s1.exponent() > QUAD_CANCEL_LIMIT {
            return None;
        }
        Some((s0.negated(), s1.scale(1).mul(x.recip()).negated()))
    }

    /// 256-bit Steed CF1 + downward $J$ + CF2 at $\mu \in [-1/2, 1/2]$ +
    /// division-free Wronskian + upward $Y$ for $\nu \ge 0$ and $x > 2$.
    #[inline(never)]
    fn steed_jy(nu: Quad, x: Quad) -> Option<(Quad, Quad)> {
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "nu is nonnegative and <= 512 in Steed's regime"
        )]
        let steps = Rounding::round(nu.round()) as u64;
        let mu = nu.add(Quad::from_u64(steps).negated());
        let inv_x = x.recip();
        let two_inv_x = inv_x.scale(1);

        // 1. CF1: ratio = J'_nu / J_nu via modified Lentz.
        let tiny = Quad::ONE.scale(-1000);
        let mut ratio = nu.mul(inv_x);
        if ratio.is_zero() {
            ratio = tiny;
        }
        let (mut lentz_c, mut lentz_d, mut sign_neg) = (ratio, Quad::ZERO, false);
        for idx in 1_u64..=2000 {
            let term_b = nu.add(Quad::from_u64(idx)).mul(two_inv_x);
            lentz_d = term_b.add(lentz_d.negated());
            if lentz_d.is_zero() {
                lentz_d = tiny;
            }
            lentz_c = term_b.add(lentz_c.recip().negated());
            if lentz_c.is_zero() {
                lentz_c = tiny;
            }
            lentz_d = lentz_d.recip();
            let delta = lentz_c.mul(lentz_d);
            ratio = ratio.mul(delta);
            if lentz_d.round().is_sign_negative() {
                sign_neg = !sign_neg;
            }
            let diff = delta.add(Quad::ONE.negated());
            if diff.is_zero() || diff.exponent() < -250 {
                break;
            }
        }

        // 2. Downward recurrence from nu to mu.
        let j_nu_val = if sign_neg {
            Quad::ONE.negated()
        } else {
            Quad::ONE
        };
        let (mut val_cur, mut der_cur, mut order) = (j_nu_val, ratio.mul(j_nu_val), nu);
        for _ in 0..steps {
            let val_prev = order.mul(inv_x).mul(val_cur).add(der_cur);
            order = order.add(Quad::ONE.negated());
            let der_prev = order.mul(inv_x).mul(val_prev).add(val_cur.negated());
            (val_cur, der_cur) = (val_prev, der_prev);
        }

        // 3. CF2 at mu in [-1/2, 1/2] + division-free Wronskian.
        let (re_cf2, im_cf2) = Self::steed_cf2(mu, x);
        let pu_mv = re_cf2.mul(val_cur).add(der_cur.negated());
        let qu = im_cf2.mul(val_cur);
        let denom = qu.mul(qu).add(pu_mv.mul(pu_mv));
        if denom.is_zero() {
            return None;
        }
        let scale = Self::TWO_OVER_PI
            .mul(inv_x)
            .mul(im_cf2)
            .mul(denom.recip())
            .sqrt();
        let (j_nu, j_base) = (j_nu_val.mul(scale), val_cur.mul(scale));
        let y_base = pu_mv.mul(im_cf2.recip()).mul(scale);
        let y_base_der = re_cf2.mul(y_base).add(im_cf2.mul(j_base));

        // 4. Upward Y recurrence from mu to nu.
        let mut y_prev = y_base;
        let mut y_cur = mu.mul(inv_x).mul(y_base).add(y_base_der.negated());
        if steps == 0 {
            return Some((j_nu, y_prev));
        }
        let mut rec_ord = mu.add(Quad::ONE);
        for _ in 0..(steps - 1) {
            let y_next = rec_ord.mul(two_inv_x).mul(y_cur).add(y_prev.negated());
            (y_prev, y_cur) = (y_cur, y_next);
            rec_ord = rec_ord.add(Quad::ONE);
        }
        Some((j_nu, y_cur))
    }

    /// 256-bit Hankel $(P(\nu, x), Q(\nu, x))$ when Olver truncation drops below $2^{-252}$.
    fn hankel_pq_quad(nu: Quad, x: Quad) -> Option<(Quad, Quad)> {
        let nu_abs = nu.round().abs();
        let olver_general = nu_abs >= 79.5;
        if olver_general && (nu_abs / x.round()) * nu_abs > 2.0 {
            return None;
        }
        let (four_nu2, inv_8x) = (nu.mul(nu).scale(2), x.scale(3).recip());
        let (mut p_sum, mut q_sum, mut term) = (Quad::ONE, Quad::ZERO, Quad::ONE);
        let mut prev_exp = i64::MAX;
        let threshold = nu_abs + 0.5;
        let stop_exp = if olver_general { -260 } else { -252 };
        for m in 1_u32..=240 {
            let odd = Quad::from_u64(u64::from(2 * m - 1));
            let num = four_nu2.add(odd.mul(odd).negated());
            term = term
                .mul(num)
                .mul(inv_8x)
                .mul(Quad::from_u64(u64::from(m)).recip());
            let cur_exp = if term.is_zero() {
                -10_000
            } else {
                term.exponent()
            };
            if !term.is_zero() && cur_exp > 2 {
                return None;
            }
            let certified = olver_general || f64::from(m) > threshold;
            if certified && cur_exp > prev_exp {
                return None;
            }
            if certified && cur_exp < stop_exp {
                return Some((p_sum, q_sum));
            }
            let signed = if (m >> 1) & 1 == 1 {
                term.negated()
            } else {
                term
            };
            if m & 1 == 1 {
                q_sum = q_sum.add(signed);
            } else {
                p_sum = p_sum.add(signed);
            }
            if certified {
                prev_exp = cur_exp;
            }
        }
        None
    }

    /// 256-bit complex continued fraction CF2 at $|\mu| \le 1/2$ and $x > 2$.
    fn steed_cf2(mu: Quad, x: Quad) -> (Quad, Quad) {
        let inv_x = x.recip();
        let (p0, q0) = (inv_x.scale(-1).negated(), Quad::ONE);
        let a1 = Quad::ONE.scale(-2).add(mu.mul(mu).negated());
        if a1.is_zero() {
            return (p0, q0);
        }
        let two_x = x.scale(1);
        let two = Quad::from_u64(2);
        let inv_n0 = two_x.mul(two_x).add(two.mul(two)).recip();
        let (mut dr, mut di) = (two_x.mul(inv_n0), two.mul(inv_n0).negated());
        let (mut del_r, mut del_i) = (a1.mul(dr), a1.mul(di));
        let (mut hr, mut hi) = (del_r, del_i);
        for k in 2_u64..=1000 {
            let km = Quad::from_u64(k).add(Quad::ONE.scale(-1).negated());
            let ak = km.mul(km).add(mu.mul(mu).negated());
            let (br, bi) = (two_x, Quad::from_u64(2 * k));
            let (qr, qi) = (br.add(ak.mul(dr)), bi.add(ak.mul(di)));
            let inv_n = qr.mul(qr).add(qi.mul(qi)).recip();
            (dr, di) = (qr.mul(inv_n), qi.mul(inv_n).negated());
            let fr = br
                .mul(dr)
                .add(bi.mul(di).negated())
                .add(Quad::ONE.negated());
            let fi = br.mul(di).add(bi.mul(dr));
            (del_r, del_i) = (
                del_r.mul(fr).add(del_i.mul(fi).negated()),
                del_r.mul(fi).add(del_i.mul(fr)),
            );
            (hr, hi) = (hr.add(del_r), hi.add(del_i));
            let h_exp = hr.exponent().max(hi.exponent());
            let d_exp = del_r.exponent().max(del_i.exponent());
            if (del_r.is_zero() && del_i.is_zero()) || d_exp < h_exp - 255 {
                break;
            }
        }
        (p0.add(hi.mul(inv_x).negated()), q0.add(hr.mul(inv_x)))
    }

    /// 256-bit Temme $(\Gamma_{1}(\alpha), \Gamma_{2}(\alpha))$ for $|\alpha| \le 1/2$.
    fn temme_g1_g2(a: Quad) -> (Quad, Quad) {
        if a.is_zero() || a.exponent() < -24 {
            let a2 = a.mul(a);
            let (mut g1, mut g2) = (Quad::ZERO, Quad::ZERO);
            for (&(n1, e1, w1), &(n2, e2, w2)) in Tables::BESSEL_TEMME_G1_QUAD
                .iter()
                .zip(&Tables::BESSEL_TEMME_G2_QUAD)
                .rev()
            {
                g1 = g1.mul(a2).add(Quad::from_parts(n1, e1, w1));
                g2 = g2.mul(a2).add(Quad::from_parts(n2, e2, w2));
            }
            return (g1, g2);
        }
        let rg_m = Quad::rgamma(Quad::ONE.add(a.negated()));
        let rg_p = Quad::rgamma(Quad::ONE.add(a));
        (
            rg_m.add(rg_p.negated()).mul(a.scale(1).recip()),
            rg_m.add(rg_p).scale(-1),
        )
    }

    /// 256-bit $(\cosh(\alpha\mu), \sinh(\alpha\mu)/\alpha)$ for Temme's $Y$ series.
    fn temme_cosh_sinh_quad(alpha: Quad, mu: Quad) -> (Quad, Quad, Quad) {
        let amu = alpha.mul(mu);
        let (cosh_amu, sinh_over_a) = if alpha.is_zero() {
            (Quad::ONE, mu)
        } else if amu.exponent() < -20 {
            let s2 = amu.mul(amu);
            let (mut ch, mut sh_r, mut c_term, mut s_term) =
                (Quad::ONE, Quad::ONE, Quad::ONE, Quad::ONE);
            for idx in 1_u64..=12 {
                c_term = c_term
                    .mul(s2)
                    .mul(Quad::from_u64((2 * idx - 1) * (2 * idx)).recip());
                s_term = s_term
                    .mul(s2)
                    .mul(Quad::from_u64((2 * idx) * (2 * idx + 1)).recip());
                ch = ch.add(c_term);
                sh_r = sh_r.add(s_term);
            }
            (ch, sh_r.mul(mu))
        } else {
            let ep = amu.exp();
            let em = ep.recip();
            (
                ep.add(em).scale(-1),
                ep.add(em.negated()).scale(-1).mul(alpha.recip()),
            )
        };
        (amu, cosh_amu, sinh_over_a)
    }

    /// 256-bit $(\sin\chi, \cos\chi)$ for $\chi = x - \frac{\nu\pi}{2} - \frac{\pi}{4}$.
    fn sin_cos_hankel_phase(x: f64, nu: f64) -> (Quad, Quad) {
        let x_over_pi = Self::reduce_x_over_pi_mod2(x);
        let nu_mod4 = if nu.abs() >= f64::from_bits(0x4350_0000_0000_0000) {
            0.0
        } else {
            let turns = 4.0 * Rounding::round(nu * 0.25);
            nu - turns
        };
        let shift = Quad::from_f64(nu_mod4)
            .scale(-1)
            .add(Quad::ONE.scale(-2))
            .negated();
        x_over_pi.add(shift).sin_cos_pi()
    }

    /// 256-bit $(x / \pi) \bmod 2$ in $[-1, 1]$ via `Tables::REDUCTION_TURNS[0]`
    /// (Payne–Hanek over all finite binary64 $x > 0$).
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "64-bit word slicing from 128-bit products and exact binary64 exponent decoding"
    )]
    fn reduce_x_over_pi_mod2(x: f64) -> Quad {
        if x < 16_384.0 {
            let turns = Quad::from_f64(x).mul(Quad::PI.recip());
            let k2 = Rounding::round(turns.round() * 0.5) as i64;
            return turns.add(Quad::from_i64(2 * k2).negated());
        }
        let bits = x.to_bits();
        let sig = u128::from((bits & 0x000f_ffff_ffff_ffff) | 0x0010_0000_0000_0000);
        let exp = ((bits >> 52) & 0x7ff).cast_signed() - 1023;
        let bit_pos_i64 = (exp - 54).max(0);
        let bit_pos = usize::try_from(bit_pos_i64).unwrap_or(0);
        let (word_idx, bit_shift) = (bit_pos >> 6, bit_pos & 63);
        let row = &Tables::REDUCTION_TURNS[0];
        let mut win = [0_u64; 6];
        for (k, slot) in win.iter_mut().enumerate() {
            let w0 = u128::from(row.get(word_idx + k).copied().unwrap_or(0));
            let w1 = u128::from(row.get(word_idx + k + 1).copied().unwrap_or(0));
            *slot = if bit_shift == 0 {
                w0 as u64
            } else {
                (((w0 << 64) | w1) << bit_shift >> 64) as u64
            };
        }
        let (mut prod, mut carry) = ([0_u64; 7], 0_u128);
        for (idx, &w) in win.iter().enumerate().rev() {
            let total = sig * u128::from(w) + carry;
            if let Some(slot) = prod.get_mut(idx + 1) {
                *slot = total as u64;
            }
            carry = total >> 64;
        }
        prod[0] = carry as u64;
        let drop_bits = usize::try_from((exp - 52) + 64 - bit_pos_i64 + 63).unwrap_or(0);
        let (sw, sb) = (drop_bits >> 6, drop_bits & 63);
        let mut frac = [0_u64; 5];
        for (k, slot) in frac.iter_mut().enumerate() {
            let p0 = u128::from(prod.get(sw + k).copied().unwrap_or(0));
            let p1 = u128::from(prod.get(sw + k + 1).copied().unwrap_or(0));
            *slot = if sb == 0 {
                p0 as u64
            } else {
                (((p0 << 64) | p1) << sb >> 64) as u64
            };
        }
        let neg = (frac[0] >> 63) != 0;
        if neg {
            let mut borrow = true;
            for w in frac.iter_mut().rev() {
                let (s, c) = (!*w).overflowing_add(u64::from(borrow));
                (*w, borrow) = (s, c);
            }
        }
        let mut q = Quad::ZERO;
        for (k, &w) in frac.iter().enumerate() {
            if w != 0 {
                q = q.add(Quad::from_u64(w).scale(-(63 + 64 * i64::try_from(k).unwrap_or(0))));
            }
        }
        if neg { q.negated() } else { q }
    }
}
