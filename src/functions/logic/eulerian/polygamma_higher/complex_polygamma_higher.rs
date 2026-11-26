//! The complex polygamma functions $\psi^{(n)}(z)$ for integer orders
//! $n \ge 3$.
//!
//! Evaluates in the upper half-plane $y = |\operatorname{Im} z| \ge +0$ and
//! restores the sign of $\operatorname{Im} z$ by XOR so
//! $\psi^{(n)}(\bar z) = \overline{\psi^{(n)}(z)}$ holds bit for bit. For
//! $3 \le n \le 35$ in $(-64, 64) \times [2^{-60}, 64)$ away from the poles,
//! $x \ge 1/2$ batch-inverts the real squared moduli $|z + k|^2$ up to
//! a precomputed cutoff with one division (dominant shifts in
//! complex double words, suppressed tail shifts in single words) and evaluates
//! a 15-term Euler–Maclaurin polynomial, $(-1/2, 1/2)$ shifts
//! once, and $x \le -1/2$ reflects via the 3-term Fourier $q$-series
//! ($y \ge 2.5 + 0.08 n$) or the right-half-plane Hurwitz split
//! ($y < 2.5 + 0.08 n$). `Complex<f32>` runs the single-word binary64 fast path
//! in `complex_polygamma_higher_wide.rs` and narrows elsewhere. The proof is in
//! `complex_polygamma_higher.md`, certified by `complex_polygamma_higher.py`.

use crate::types::Complex;

use super::{
    Angle, Binary, Binary64HigherPolygamma, HigherPolygamma, Kernel, Multiplier, Power, SHIFT,
    Tables,
};

/// Sign bit and fast-path domain constants (`complex_polygamma_higher.py`).
const SIGN: u64 = 0x8000_0000_0000_0000;
const FAST_ORDER: u64 = 35;
const FAST_LIMIT: f64 = 64.0;
const MIN_FAST_Y: f64 = f64::from_bits(0x3c30_0000_0000_0000);
const NEAR: f64 = f64::from_bits(0x3e70_0000_0000_0000);

/// Complex double word `[(re_hi, re_lo), (im_hi, im_lo)]`.
type CDouble = [(f64, f64); 2];

/// Shared fast, cold, Fourier, and overflow building blocks for complex
/// higher-order polygamma.
#[derive(Clone, Copy, Debug)]
pub struct ComplexHigherPolygamma;

/// Binary32 $\psi^{(n)}(z)$ for $n \ge 3$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
pub struct Binary32ComplexHigherPolygamma;

impl Kernel for Binary32ComplexHigherPolygamma {
    type First = Complex<f32>;
    type Second = u64;
    type Third = ();
    type Output = Complex<f32>;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f32>, order: u64, (): ()) -> Complex<f32> {
        if order <= FAST_ORDER
            && let Some(val) = ComplexHigherPolygamma::fast_complex32::<M>(z, order)
        {
            return val;
        }
        let wide = Binary64ComplexHigherPolygamma::run::<M>(
            Complex {
                re: f64::from(z.re),
                im: f64::from(z.im),
            },
            order,
            (),
        );
        Complex {
            re: wide.re as f32,
            im: wide.im as f32,
        }
    }
}

/// Binary64 $\psi^{(n)}(z)$ for $n \ge 3$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
pub struct Binary64ComplexHigherPolygamma;

impl Kernel for Binary64ComplexHigherPolygamma {
    type First = Complex<f64>;
    type Second = u64;
    type Third = ();
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(z: Complex<f64>, order: u64, (): ()) -> Complex<f64> {
        let sign = z.im.to_bits() & SIGN;
        let (x, y) = (z.re, z.im.abs());
        let Complex { re, im } = if order <= FAST_ORDER
            && (MIN_FAST_Y..FAST_LIMIT).contains(&y)
            && (-FAST_LIMIT..FAST_LIMIT).contains(&x)
            && (x == 0.0 || x.abs() >= MIN_FAST_Y)
        {
            fast_value::<M>(x, y, order).unwrap_or_else(|| complete(x, y, order))
        } else {
            complete(x, y, order)
        };
        Complex {
            re,
            im: f64::from_bits(im.to_bits() ^ sign),
        }
    }
}

/// Fast binary64 evaluation in $(-64, 64) \times [2^{-60}, 64)$ for
/// $3 \le n \le 35$; `None` inside the $2^{-24}$ pole neighborhoods.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn fast_value<M: Multiplier>(x: f64, y: f64, order: u64) -> Option<Complex<f64>> {
    if x >= 0.5 {
        if x.to_bits() == 0.5_f64.to_bits()
            && y >= M::mul_add(
                0.125,
                f64::from(u8::try_from(order).unwrap_or_default()),
                9.0,
            )
        {
            return None;
        }
        let [re, im] = positive_fast::<M, false>(x, 0.0, y, order);
        return Some(Complex {
            re: re.0 + re.1,
            im: im.0 + im.1,
        });
    }
    let nearest = (x + SHIFT) - SHIFT;
    let g = x - nearest;
    if y < NEAR && g.abs() < NEAR {
        return None;
    }
    if x > -0.5 {
        Some(shifted_fast::<M>(x, y, order))
    } else {
        Some(reflection_fast::<M>(x, g, y, order))
    }
}

/// Cold boundary, axis, infinity, and high-order dispatch ($y \ge +0$).
#[cold]
#[inline(never)]
fn complete(x: f64, y: f64, order: u64) -> Complex<f64> {
    if x.is_nan() || y.is_nan() {
        return Complex {
            re: f64::NAN,
            im: f64::NAN,
        };
    }
    if y == 0.0 {
        let re = Binary64HigherPolygamma::evaluate(x, order, ());
        return Complex {
            re,
            im: if re.is_nan() { re } else { 0.0 },
        };
    }
    if x == f64::NEG_INFINITY {
        return Complex {
            re: f64::NAN,
            im: f64::NAN,
        };
    }
    if x == f64::INFINITY {
        let odd = order & 1 != 0;
        return Complex {
            re: if odd { 0.0 } else { -0.0 },
            im: if odd { -0.0 } else { 0.0 },
        };
    }
    if y == f64::INFINITY {
        let side = x - 0.5;
        let (re, im) = match order & 3 {
            0 => (-0.0, -0.0_f64.copysign(side)),
            1 => (0.0_f64.copysign(side), -0.0),
            2 => (0.0, 0.0_f64.copysign(side)),
            _ => (-0.0_f64.copysign(side), 0.0),
        };
        return Complex { re, im };
    }
    ComplexHigherPolygamma::complex_complete(x, y, order)
}

/// 1-step shift $\psi^{(n)}(x + iy) = \psi^{(n)}(1 + x + iy) + (-1)^{n + 1}n!(x + iy)^{-(n + 1)}$
/// for $-1/2 < x < 1/2$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn shifted_fast<M: Multiplier>(x: f64, y: f64, order: u64) -> Complex<f64> {
    let (sx, sxl) = 1.0_f64.two_sum(x);
    let [reg_re, reg_im] = positive_fast::<M, true>(sx, sxl, y, order);
    let [pole_re, pole_im] = pole_fast::<M>(x, y, order);
    let (sr, er) = pole_re.0.two_sum(reg_re.0);
    let (si, ei) = pole_im.0.two_sum(reg_im.0);
    Complex {
        re: sr + (er + (pole_re.1 + reg_re.1)),
        im: si + (ei + (pole_im.1 + reg_im.1)),
    }
}

/// Reflection $\psi^{(n)}(x + iy) = (-1)^n\overline{\psi^{(n)}(1 - x + iy)} + T_{n}(g + iy)$
/// for $-64 < x \le -1/2$ and $2^{-60} \le y < 64$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn reflection_fast<M: Multiplier>(x: f64, g: f64, y: f64, order: u64) -> Complex<f64> {
    let (u, u_low) = 1.0_f64.two_sum(-x);
    let [r_re, r_im] = positive_fast::<M, true>(u, u_low, y, order);
    let [ref_re, ref_im] = if order & 1 != 0 {
        [(-r_re.0, -r_re.1), r_im]
    } else {
        [r_re, (-r_im.0, -r_im.1)]
    };
    let n_float = f64::from(u32::try_from(order).unwrap_or(0));
    let [trig_re, trig_im] = if y >= M::mul_add(0.08, n_float, 2.5) {
        q_term_fast::<M>(g, y, order)
    } else {
        split_term_fast::<M>(g, y, order)
    };
    let (sr, er) = ref_re.0.two_sum(trig_re.0);
    let (si, ei) = ref_im.0.two_sum(trig_im.0);
    Complex {
        re: sr + (er + (ref_re.1 + trig_re.1)),
        im: si + (ei + (ref_im.1 + trig_im.1)),
    }
}

/// $\psi^{(n)}(x + x_{l} + iy)$ for $3 \le n \le 35$, $1/2 \le x < 65$, and
/// $2^{-60} \le y < 64$ as normalized complex double words, batch-inverting
/// $|z + k|^2$ with one division and running suppressed tail shifts in single
/// words.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn positive_fast<M: Multiplier, const SUM: bool>(
    x: f64,
    x_low: f64,
    y: f64,
    order: u64,
) -> [(f64, f64); 2] {
    let n_float = f64::from(u32::try_from(order).unwrap_or(0));
    let index = usize::try_from(order.wrapping_sub(3)).unwrap_or(0);
    let [rad, _, _, _, _, coefficients @ ..] =
        Tables::POLYGAMMA_HIGHER_EM.get(index).unwrap_or(&[0.0; 23]);
    let rad_sq = rad * rad;
    let (imag_sq, imag_err) = M::two_product(y, y);
    let ([sum_re, sum_im], inv_a) = if M::mul_add(x, x, imag_sq) >= rad_sq {
        let (real_sq, real_err) = M::two_product(x, x);
        let (mod_hi, mod_e) = real_sq.two_sum(imag_sq);
        let mod_lo = if SUM {
            mod_e + M::mul_add(2.0 * x, x_low, real_err + imag_err)
        } else {
            mod_e + (real_err + imag_err)
        };
        let inv_est = 1.0 / mod_hi;
        let inv_mod = (
            inv_est,
            M::mul_add(-inv_est, mod_lo, M::exact_mul_add(-inv_est, mod_hi, 1.0)) * inv_est,
        );
        let re_inv = if SUM {
            M::double_product_norm((x, x_low), inv_mod)
        } else {
            let rp = M::scale_double(x, inv_mod);
            rp.0.fast_two_sum(rp.1)
        };
        let im_raw = M::scale_double(-y, inv_mod);
        (
            [(0.0, 0.0), (0.0, 0.0)],
            [re_inv, im_raw.0.fast_two_sum(im_raw.1)],
        )
    } else {
        batch_rhp_shifts::<M, SUM>(x, x_low, y, (imag_sq, imag_err), rad_sq, order + 1)
    };
    let bracket = complex_em15::<M>(inv_a, n_float, coefficients);
    let inv_pow = complex_pow_norm::<M>(inv_a, order);
    let [tail_re, tail_im] = M::double_complex_product(inv_pow, bracket);
    let sc_re = M::scale_double(n_float, sum_re);
    let sc_im = M::scale_double(n_float, sum_im);
    let (comb_re_hi, comb_re_err) = sc_re.0.two_sum(tail_re.0);
    let (comb_im_hi, comb_im_err) = sc_im.0.two_sum(tail_im.0);
    let tot_re = comb_re_hi.fast_two_sum(comb_re_err + (sc_re.1 + tail_re.1));
    let tot_im = comb_im_hi.fast_two_sum(comb_im_err + (sc_im.1 + tail_im.1));
    let fac = HigherPolygamma::factorial_exact(order - 1);
    let out = [
        M::double_product_norm(tot_re, fac),
        M::double_product_norm(tot_im, fac),
    ];
    if order & 1 != 0 {
        out
    } else {
        [(-out[0].0, -out[0].1), (-out[1].0, -out[1].1)]
    }
}

/// Batch-inverted Hurwitz shift sum $\sum_{k = 0}^{M - 1}(z + k)^{-s}$ and
/// endpoint reciprocal $(z + M)^{-1}$ ($1 \le M \le 31$) using one division.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn batch_rhp_shifts<M: Multiplier, const SUM: bool>(
    x: f64,
    x_low: f64,
    y: f64,
    imag_pair: (f64, f64),
    rad_sq: f64,
    power: u64,
) -> (CDouble, CDouble) {
    let mut xs = [(0.0_f64, 0.0_f64); 33];
    let mut mods = [(0.0_f64, 0.0_f64); 33];
    let mut prefs = [(1.0_f64, 0.0_f64); 34];
    let mut count = 0_usize;
    let mut run_prod = (1.0_f64, 0.0_f64);
    let mut offset = 0.0_f64;
    for ((x_slot, mod_slot), pref_slot) in xs
        .iter_mut()
        .zip(mods.iter_mut())
        .zip(prefs.iter_mut().skip(1))
    {
        let (cur, cur_err) = x.two_sum(offset);
        let cur_low = if SUM { cur_err + x_low } else { cur_err };
        let (real_sq, real_err) = M::two_product(cur, cur);
        let (mod_hi, mod_e) = real_sq.two_sum(imag_pair.0);
        let mod_lo = mod_e + M::mul_add(2.0 * cur, cur_low, real_err + imag_pair.1);
        let norm_mod = mod_hi.fast_two_sum(mod_lo);
        *x_slot = (cur, cur_low);
        *mod_slot = norm_mod;
        run_prod = M::double_product_norm(run_prod, norm_mod);
        *pref_slot = run_prod;
        count += 1;
        if mod_hi >= rad_sq {
            break;
        }
        offset += 1.0;
    }
    let inv_est = 1.0 / run_prod.0;
    let mut inv_run = (
        inv_est,
        M::mul_add(
            -inv_est,
            run_prod.1,
            M::exact_mul_add(-inv_est, run_prod.0, 1.0),
        ) * inv_est,
    );
    let end = count - 1;
    let end_x = xs.get(end).copied().unwrap_or((1.0, 0.0));
    let end_mod = mods.get(end).copied().unwrap_or((1.0, 0.0));
    let prev_end = prefs.get(end).copied().unwrap_or((1.0, 0.0));
    let inv_end_mod = M::double_product_norm(inv_run, prev_end);
    inv_run = M::double_product_norm(inv_run, end_mod);
    let first_mod = mods[0].0;
    let single_cutoff = if power >= 7 {
        16.0 * first_mod
    } else {
        64.0 * first_mod
    };
    let (mut re_hi, mut re_lo) = (0.0_f64, 0.0_f64);
    let (mut im_hi, mut im_lo) = (0.0_f64, 0.0_f64);
    let (mut tail_s_re, mut tail_s_im) = (0.0_f64, 0.0_f64);
    if let (Some(xs_s), Some(mods_s), Some(prefs_s)) =
        (xs.get(..end), mods.get(..end), prefs.get(..end))
    {
        for ((&cur_x, &cur_mod), &prev) in xs_s.iter().zip(mods_s).zip(prefs_s).rev() {
            let inv_mod = M::double_product_norm(inv_run, prev);
            inv_run = M::double_product_norm(inv_run, cur_mod);
            if cur_mod.0 >= single_cutoff {
                let im_m = inv_mod.0 + inv_mod.1;
                let term_s = ComplexHigherPolygamma::cpow_single::<M>(
                    [(cur_x.0 + cur_x.1) * im_m, -y * im_m],
                    power,
                );
                tail_s_re += term_s[0];
                tail_s_im += term_s[1];
            } else {
                let re_inv = M::double_product_norm(cur_x, inv_mod);
                let im_raw = M::scale_double(-y, inv_mod);
                let [term_re, term_im] =
                    complex_pow_norm::<M>([re_inv, im_raw.0.fast_two_sum(im_raw.1)], power);
                let (nr, er) = re_hi.two_sum(term_re.0);
                let (ni, ei) = im_hi.two_sum(term_im.0);
                re_hi = nr;
                re_lo += er + term_re.1;
                im_hi = ni;
                im_lo += ei + term_im.1;
            }
        }
    }
    let end_re = M::double_product_norm(end_x, inv_end_mod);
    let end_im = M::scale_double(-y, inv_end_mod);
    (
        [
            re_hi.two_sum(re_lo + tail_s_re),
            im_hi.two_sum(im_lo + tail_s_im),
        ],
        [end_re, end_im.0.fast_two_sum(end_im.1)],
    )
}

/// 3-term Fourier $q$-series $(2\pi)^{n + 1}i^{n + 1}(q + 2^{n}q^2 + 3^{n}q^3)$
/// for $y \ge 2.5 + 0.08 n$ and $3 \le n \le 35$ (tail $< 2^{-68.5}$).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn q_term_fast<M: Multiplier>(g: f64, y: f64, order: u64) -> [(f64, f64); 2] {
    let [pi_h, pi_l] = Tables::PI;
    let (exp_h, exp_err) = M::two_product(-2.0 * pi_h, y);
    let reduced = Power::reduce_sum::<M>(exp_h, M::mul_add(-2.0 * pi_l, y, exp_err));
    let [sine, cosine] = Angle::half_turns::<M>(2.0 * g).sine_cosine::<M>();
    let base = f64::from_bits(reduced.table);
    let exp_pair = (base, base * reduced.tail);
    let q_re = M::double_product_norm(exp_pair, cosine);
    let q_im = M::double_product_norm(exp_pair, sine);
    // |2^n q| <= 2^-13 on y >= 2.5 + 0.08 n, so 1 + q * (2^n + 3^n q) evaluates in single words.
    let q_s = [
        q_re.0.scale(reduced.exponent),
        q_im.0.scale(reduced.exponent),
    ];
    let two_n = (1.0_f64).scale(i64::try_from(order).unwrap_or(0));
    let three_n = HigherPolygamma::pow6_single::<M>(3.0, HigherPolygamma::pow_bits(order));
    let inner = [M::mul_add(three_n, q_s[0], two_n), three_n * q_s[1]];
    let corr = M::complex_product(q_s, inner);
    let mult = M::double_complex_product([q_re, q_im], [1.0_f64.two_sum(corr[0]), (corr[1], 0.0)]);
    let rot = match (order + 1) & 3 {
        0 => mult,
        1 => [(-mult[1].0, -mult[1].1), mult[0]],
        2 => [(-mult[0].0, -mult[0].1), (-mult[1].0, -mult[1].1)],
        _ => [mult[1], (-mult[0].0, -mult[0].1)],
    };
    let tp_pow: (f64, f64) = Tables::POLYGAMMA_HIGHER_POWERS
        .get(usize::try_from(order.wrapping_sub(3)).unwrap_or(0))
        .copied()
        .unwrap_or_default()
        .into();
    let pr = M::double_product_norm(tp_pow, rot[0]);
    let pi = M::double_product_norm(tp_pow, rot[1]);
    [
        (pr.0.scale(reduced.exponent), pr.1.scale(reduced.exponent)),
        (pi.0.scale(reduced.exponent), pi.1.scale(reduced.exponent)),
    ]
}

/// RHP split $T_{n}(g + iy) = (-1)^{n + 1}n!(g + iy)^{-(n + 1)} + \psi^{(n)}(1 + g + iy) + (-1)^{n + 1}\overline{\psi^{(n)}(1 - g + iy)}$
/// for $2^{-60} \le y < 2.5 + 0.08 n$, with 1-call shortcuts at $g = 0$ and $|g| = 1/2$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn split_term_fast<M: Multiplier>(g: f64, y: f64, order: u64) -> [(f64, f64); 2] {
    let odd = order & 1 != 0;
    let half = g.abs().to_bits() == 0x3fe0_0000_0000_0000;
    if g == 0.0 || half {
        let base = if half { 0.5 } else { 0.0 };
        let pos = positive_fast::<M, false>(1.0 + base, 0.0, y, order);
        let pole = pole_fast::<M>(base, y, order);
        let (p_val, r_val) = if odd {
            (pole[0], pos[0])
        } else {
            (pole[1], pos[1])
        };
        let pole_s = if half {
            (2.0 * p_val.0, 2.0 * p_val.1)
        } else {
            p_val
        };
        let pos_s = (2.0 * r_val.0, 2.0 * r_val.1);
        let (sh, se) = pole_s.0.two_sum(pos_s.0);
        let comp = sh.two_sum(se + (pole_s.1 + pos_s.1));
        return if odd {
            [comp, (0.0, 0.0)]
        } else {
            [(0.0, 0.0), comp]
        };
    }
    let (plus_g, plus_low) = 1.0_f64.two_sum(g);
    let (minus_g, minus_low) = 1.0_f64.two_sum(-g);
    let [pos_re, pos_im] = positive_fast::<M, true>(plus_g, plus_low, y, order);
    let [neg_re, neg_im] = positive_fast::<M, true>(minus_g, minus_low, y, order);
    let [conj_re, conj_im] = if odd {
        [neg_re, (-neg_im.0, -neg_im.1)]
    } else {
        [(-neg_re.0, -neg_re.1), neg_im]
    };
    let [pole_re, pole_im] = pole_fast::<M>(g, y, order);
    let (first_re, err1_re) = pole_re.0.two_sum(pos_re.0);
    let (total_re, err2_re) = first_re.two_sum(conj_re.0);
    let (first_im, err1_im) = pole_im.0.two_sum(pos_im.0);
    let (total_im, err2_im) = first_im.two_sum(conj_im.0);
    [
        total_re.two_sum(err1_re + err2_re + (pole_re.1 + pos_re.1 + conj_re.1)),
        total_im.two_sum(err1_im + err2_im + (pole_im.1 + pos_im.1 + conj_im.1)),
    ]
}

/// $(-1)^{n + 1}n!(g + iy)^{-(n + 1)}$ in double words for $3 \le n \le 35$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn pole_fast<M: Multiplier>(g: f64, y: f64, order: u64) -> [(f64, f64); 2] {
    let (real_sq, real_err) = M::two_product(g, g);
    let (imag_sq, imag_err) = M::two_product(y, y);
    let (mod_hi, mod_e) = real_sq.two_sum(imag_sq);
    let mod_lo = mod_e + (real_err + imag_err);
    let inv_est = 1.0 / mod_hi;
    let inv_mod = (
        inv_est,
        M::mul_add(-inv_est, mod_lo, M::exact_mul_add(-inv_est, mod_hi, 1.0)) * inv_est,
    );
    let re_raw = M::scale_double(g, inv_mod);
    let im_raw = M::scale_double(-y, inv_mod);
    let inv = [
        re_raw.0.fast_two_sum(re_raw.1),
        im_raw.0.fast_two_sum(im_raw.1),
    ];
    let [pr, pi] = complex_pow_norm::<M>(inv, order + 1);
    let fac = HigherPolygamma::factorial_exact(order);
    let scaled = [
        M::double_product_norm(pr, fac),
        M::double_product_norm(pi, fac),
    ];
    if order & 1 != 0 {
        scaled
    } else {
        [(-scaled[0].0, -scaled[0].1), (-scaled[1].0, -scaled[1].1)]
    }
}

/// Complex $E_{15}(n, w)$ above the tabulated cutoff, $3 \le n \le 35$
/// (3 double-word terms + 12 single-word terms, zero divisions).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn complex_em15<M: Multiplier>(
    inv_w: [(f64, f64); 2],
    n_float: f64,
    &[c1, c2, c3, tail @ .., l1, l2, l3]: &[f64; 18],
) -> [(f64, f64); 2] {
    let t = M::double_complex_square(inv_w);
    let t_high = [t[0].0, t[1].0];
    let mut tail_value = [0.0, 0.0];
    for &c in tail.iter().rev() {
        tail_value = M::complex_mul_add(t_high, tail_value, [c, 0.0]);
    }
    let [tail_re, tail_im] = M::complex_mul_add(t_high, tail_value, [l3, 0.0]);
    let mut correction = [c3.fast_two_sum(tail_re), (tail_im, 0.0)];
    for (high, low) in [(c2, l2), (c1, l1)] {
        let [re, im] = M::double_complex_product(t, correction);
        let (sum, err) = high.two_sum(re.0);
        correction = [sum.fast_two_sum(err + (re.1 + low)), im];
    }
    let [re, im] = M::double_complex_product(t, correction);
    let half_re = M::scale_double(0.5 * n_float, inv_w[0]);
    let half_im = M::scale_double(0.5 * n_float, inv_w[1]);
    let (base, base_err) = 1.0_f64.two_sum(half_re.0);
    let (sum_re, err_re) = base.two_sum(re.0);
    let (sum_im, err_im) = half_im.0.two_sum(im.0);
    [
        sum_re.fast_two_sum((err_re + re.1) + (base_err + half_re.1)),
        sum_im.two_sum(err_im + (half_im.1 + im.1)),
    ]
}

/// `base^power` in normalized complex double words for `power >= 1`.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn complex_pow_norm<M: Multiplier>(mut base: [(f64, f64); 2], mut power: u64) -> [(f64, f64); 2] {
    while power & 1 == 0 {
        base = M::double_complex_square(base);
        power >>= 1;
    }
    let mut acc = base;
    power >>= 1;
    while power != 0 {
        base = M::double_complex_square(base);
        if power & 1 != 0 {
            acc = M::double_complex_product(acc, base);
        }
        power >>= 1;
    }
    acc
}
