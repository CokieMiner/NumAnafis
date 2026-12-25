//! Single-word binary64 fast path for `Complex<f32>` ($3 \le n \le 35$) and
//! `ComplexWide` (`[Wide; 2]`) evaluation / unit-scaled Euler–Maclaurin
//! building blocks for complex higher-order polygamma.
//!
//! Covers `ComplexHigherPolygamma::fast_complex32` on $(-64, 64) \times [2^{-20}, 64)$
//! (with real-norm Montgomery batch inversion and 2-term Fourier $q$-series on
//! $y \ge 2 + 0.08 n$), full-range `[Wide; 2]` evaluation across
//! $3 \le n \le 320$, bridged `[Wide; 2]` Hurwitz sums for $321 \le n < 16384$,
//! and the unit-scaled complex Euler–Maclaurin factor `complex_em`
//! across $3 \le n \le 2^{63} - 1$. The proof is in
//! `complex_polygamma_higher_wide.md`, certified by `complex_polygamma_higher.py`.

use crate::types::Complex;

use super::{
    Angle, Binary, ComplexHigherPolygamma, HigherPolygamma, Kernel, Multiplier, Power, Rounding,
    SHIFT, Tables, Wide,
};

/// Binary32 fast-path domain bounds (`complex_polygamma_higher.py`).
const FAST_LIMIT: f64 = 64.0;
const TINY32: f64 = f64::from_bits(0x3eb0_0000_0000_0000);
const NEAR32: f64 = f64::from_bits(0x3f10_0000_0000_0000);

/// Cold `[Wide; 2]` dispatcher for $\psi^{(n)}(x + iy)$ across the entire
/// upper half-plane $y > 0$ for $3 \le n \le 320$.
#[derive(Clone, Copy, Debug)]
pub struct ComplexWideComplete;

impl Kernel for ComplexWideComplete {
    type First = (f64, f64);
    type Second = f64;
    type Third = u64;
    type Output = Complex<f64>;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>((x, g): (f64, f64), y: f64, order: u64) -> Complex<f64> {
        if x >= 0.5 {
            let val = RhpWide::evaluate_cold((x, 0.0), y, order);
            return Complex {
                re: val[0].round(),
                im: val[1].round(),
            };
        }
        let odd = order & 1 != 0;
        let n_float = f64::from(u32::try_from(order).unwrap_or(0));
        if y >= M::mul_add(0.125, n_float, 9.0) || (order > 64 && y * y > 0.25 * (n_float + 1.0)) {
            let (u, ul) = 1.0_f64.two_sum(-x);
            let r_val = RhpWide::evaluate_cold((u, ul), y, order);
            let ref_val = if odd {
                [r_val[0].negated(), r_val[1]]
            } else {
                [r_val[0], r_val[1].negated()]
            };
            let trig = ComplexHigherPolygamma::q_window_wide::<M>(g, y, order);
            return Complex {
                re: ref_val[0].plus(trig[0]).round(),
                im: ref_val[1].plus(trig[1]).round(),
            };
        }
        if g == 0.0 {
            let base_one = RhpWide::evaluate_cold((1.0, 0.0), y, order);
            let refl_m = if x == 0.0 {
                base_one
            } else {
                let (u, ul) = 1.0_f64.two_sum(-x);
                RhpWide::evaluate_cold((u, ul), y, order)
            };
            let y_inv = Wide::new((1.0, 0.0), 0).over::<M>(Wide::new((y, 0.0), 0));
            let pole_mag =
                HigherPolygamma::factorial_wide::<M>(order).times::<M>(y_inv.power::<M>(order + 1));
            let half_parity = if odd { (order + 1) >> 1 } else { order >> 1 };
            let pole = if half_parity & 1 == 0 {
                pole_mag
            } else {
                pole_mag.negated()
            };
            let (b_part, r_part) = if odd {
                (base_one[0], refl_m[0])
            } else {
                (base_one[1], refl_m[1])
            };
            let reg = if x == 0.0 {
                b_part
            } else {
                b_part.plus(b_part).plus(r_part.negated())
            };
            let pole_out = pole.plus(reg).round();
            return if odd {
                Complex {
                    re: pole_out,
                    im: refl_m[1].round(),
                }
            } else {
                Complex {
                    re: refl_m[0].round(),
                    im: pole_out,
                }
            };
        }
        let fac_n = HigherPolygamma::factorial_wide::<M>(order);
        if x > -0.5 {
            let (sx, sxl) = 1.0_f64.two_sum(x);
            let reg = RhpWide::evaluate_cold((sx, sxl), y, order);
            let pow = Wide::complex_power::<M>(
                Wide::complex_reciprocal::<M>(Wide::new((x, 0.0), 0), Wide::new((y, 0.0), 0)),
                order + 1,
            );
            let mag = [fac_n.times::<M>(pow[0]), fac_n.times::<M>(pow[1])];
            let pole = if odd {
                mag
            } else {
                [mag[0].negated(), mag[1].negated()]
            };
            return Complex {
                re: pole[0].plus(reg[0]).round(),
                im: pole[1].plus(reg[1]).round(),
            };
        }
        let (u, ul) = 1.0_f64.two_sum(-x);
        let r_val = RhpWide::evaluate_cold((u, ul), y, order);
        let ref_val = if odd {
            [r_val[0].negated(), r_val[1]]
        } else {
            [r_val[0], r_val[1].negated()]
        };
        let trig = split_term_wide::<M>(g, y, order, fac_n);
        Complex {
            re: ref_val[0].plus(trig[0]).round(),
            im: ref_val[1].plus(trig[1]).round(),
        }
    }
}

/// Out-of-line cold dispatcher for unit-scaled Euler–Maclaurin
/// $E_{m}(n, a + a_{l} + iy)$ ($m = 32$ ordinary, $m = 160$ steep overflow).
#[derive(Clone, Copy, Debug)]
pub struct ComplexEm<const TERMS: u16>;

impl<const TERMS: u16> Kernel for ComplexEm<TERMS> {
    type First = (f64, f64);
    type Second = f64;
    type Third = u64;
    type Output = [(f64, f64); 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>((a, a_low): (f64, f64), y: f64, order: u64) -> [(f64, f64); 2] {
        let binade = a.abs().max(y).exponent();
        let (au, aul, yu) = (a.scale(-binade), a_low.scale(-binade), y.scale(-binade));
        let (real_sq, real_err) = M::two_product(au, au);
        let (imag_sq, imag_err) = M::two_product(yu, yu);
        let (mh, me) = real_sq.two_sum(imag_sq);
        let ml = me + M::mul_add(2.0 * au, aul, real_err + imag_err);
        let inv_m = M::double_reciprocal((mh, ml));
        let im_raw = M::scale_double(-yu, inv_m);
        let inv_z = [
            M::double_product_norm((au, aul), inv_m),
            im_raw.0.fast_two_sum(im_raw.1),
        ];
        let q_u = [
            M::double_product_norm(inv_z[0], Tables::INV_TWO_PI.into()),
            M::double_product_norm(inv_z[1], Tables::INV_TWO_PI.into()),
        ];
        let q_sq = M::double_complex_square(q_u);
        let n_sc = HigherPolygamma::scaled_u128_pair(u128::from(order), -binade);
        let half_n = (0.5 * n_sc.0, 0.5 * n_sc.1);
        let h_re = M::double_product_norm(half_n, inv_z[0]);
        let h_im = M::double_product_norm(half_n, inv_z[1]);
        let (mut re_hi, re_err) = 1.0_f64.two_sum(h_re.0);
        let mut re_lo = re_err + h_re.1;
        let (mut im_hi, mut im_lo) = h_im;
        let mut prod = [(1.0_f64, 0.0_f64), (0.0_f64, 0.0_f64)];
        let zeta = Tables::POLYGAMMA_HIGHER_ZETA
            .iter()
            .copied()
            .chain([[2.0_f64, 0.0], [-2.0_f64, 0.0]].into_iter().cycle());
        for (j, z_pair) in (0..TERMS).zip(zeta) {
            let base_idx = u128::from(order) + u128::from(2 * j);
            let f0 = HigherPolygamma::scaled_u128_pair(base_idx, -binade);
            let f1 = HigherPolygamma::scaled_u128_pair(base_idx + 1, -binade);
            let f_prod = M::double_product_norm(f0, f1);
            let step = [
                M::double_product_norm(f_prod, q_sq[0]),
                M::double_product_norm(f_prod, q_sq[1]),
            ];
            prod = M::double_complex_product(prod, step);
            if prod[0].0.abs().max(prod[1].0.abs()) < f64::from_bits(0x3970_0000_0000_0000) {
                break;
            }
            let beta = z_pair.into();
            let term_re = M::double_product_norm(prod[0], beta);
            let term_im = M::double_product_norm(prod[1], beta);
            let (nr, er) = re_hi.two_sum(term_re.0);
            let (ni, ei) = im_hi.two_sum(term_im.0);
            re_hi = nr;
            re_lo += er + term_re.1;
            im_hi = ni;
            im_lo += ei + term_im.1;
        }
        [re_hi.fast_two_sum(re_lo), im_hi.two_sum(im_lo)]
    }
}

/// Out-of-line cold dispatcher for the bridged unit sum
/// $1 + \sum_{k = 1}^{M - 1}(z/(z + k))^s + (z/(z + M))^s\frac{z + M}{n}E_{32}(n, z + M)$
/// in `[Wide; 2]` for $321 \le n < 16384$ and $|z| < R_{n}$ ($M \le 5641$).
#[derive(Clone, Copy, Debug)]
pub struct BridgedComplexUnit;

impl Kernel for BridgedComplexUnit {
    type First = (f64, f64);
    type Second = (f64, f64);
    type Third = u64;
    type Output = [Wide; 2];

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>((x, x_low): (f64, f64), (y, rad): (f64, f64), order: u64) -> [Wide; 2] {
        let power = order + 1;
        let base = [Wide::new((x, x_low), 0), Wide::new((y, 0.0), 0)];
        let mut sum = [Wide::new((1.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
        let mut offset = 1.0_f64;
        let mut truncated = false;
        let (end_x, end_low) = loop {
            let (cur, cur_e) = x.two_sum(offset);
            let cur_low = cur_e + x_low;
            if ComplexHigherPolygamma::hypot_ge::<M>(cur, y, rad) {
                break (cur, cur_low);
            }
            let ratio = Wide::complex_product::<M>(
                base,
                Wide::complex_reciprocal::<M>(Wide::new((cur, cur_low), 0), base[1]),
            );
            let term = Wide::complex_power::<M>(ratio, power);
            let top = term[0].exponent().max(term[1].exponent());
            if (term[0].high() == 0.0 && term[1].high() == 0.0) || top < -85 {
                truncated = true;
                break (cur, cur_low);
            }
            sum = [sum[0].plus(term[0]), sum[1].plus(term[1])];
            offset += 1.0;
        };
        if truncated {
            return sum;
        }
        let w_inv = Wide::complex_reciprocal::<M>(Wide::new((end_x, end_low), 0), base[1]);
        let ratio_m = Wide::complex_power::<M>(Wide::complex_product::<M>(base, w_inv), power);
        let [er, ei] = ComplexEm::<32>::evaluate_cold((end_x, end_low), y, order);
        let inv_n = Wide::new((1.0, 0.0), 0).over::<M>(Wide::new(Wide::split_u64(order), 0));
        let w_over_n = [
            Wide::new((end_x, end_low), 0).times::<M>(inv_n),
            base[1].times::<M>(inv_n),
        ];
        let tail = Wide::complex_product::<M>(
            ratio_m,
            Wide::complex_product::<M>(w_over_n, [Wide::new(er, 0), Wide::new(ei, 0)]),
        );
        [sum[0].plus(tail[0]), sum[1].plus(tail[1])]
    }
}

impl ComplexHigherPolygamma {
    /// Single-word binary64 fast path for `Complex<f32>` ($3 \le n \le 35$).
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    pub fn fast_complex32<M: Multiplier>(z: Complex<f32>, order: u64) -> Option<Complex<f32>> {
        let sign = z.im.to_bits() & 0x8000_0000;
        let (x, y) = (f64::from(z.re), f64::from(z.im.abs()));
        if !((TINY32..FAST_LIMIT).contains(&y)
            && (-FAST_LIMIT..FAST_LIMIT).contains(&x)
            && (x == 0.0 || x.abs() >= TINY32))
            || (x.to_bits() == 0.5_f64.to_bits()
                && y >= M::mul_add(
                    0.125,
                    f64::from(u8::try_from(order).unwrap_or_default()),
                    9.0,
                ))
        {
            return None;
        }
        let odd = order & 1 != 0;
        let (fh, fl) = HigherPolygamma::factorial_exact(order);
        let fac = fh + fl;
        let [re, im] = if x >= 0.5 {
            positive_fast32::<M>(x, y, order)
        } else {
            let nearest = (x + SHIFT) - SHIFT;
            let g = x - nearest;
            if y < NEAR32 && g.abs() < NEAR32 {
                return None;
            }
            if x > -0.5 {
                let reg = positive_fast32::<M>(1.0 + x, y, order);
                let pole = Self::pole_term_fast32::<M>(x, y, order, odd, fac);
                [pole[0] + reg[0], pole[1] + reg[1]]
            } else {
                let r_val = positive_fast32::<M>(1.0 - x, y, order);
                let ref_val = if odd {
                    [-r_val[0], r_val[1]]
                } else {
                    [r_val[0], -r_val[1]]
                };
                let n_float = f64::from(u32::try_from(order).unwrap_or(0));
                let trig = if y >= M::mul_add(0.08, n_float, 2.0) {
                    q_term_fast32::<M>(g, y, order)
                } else if g == 0.0 {
                    let p1 = positive_fast32::<M>(1.0, y, order);
                    let pole = Self::pole_term_fast32::<M>(0.0, y, order, odd, fac);
                    if odd {
                        [M::mul_add(2.0, p1[0], pole[0]), 0.0]
                    } else {
                        [0.0, M::mul_add(2.0, p1[1], pole[1])]
                    }
                } else if g.abs().to_bits() == 0x3fe0_0000_0000_0000 {
                    let p32 = positive_fast32::<M>(1.5, y, order);
                    let pole = Self::pole_term_fast32::<M>(0.5, y, order, odd, fac);
                    if odd {
                        [2.0 * (pole[0] + p32[0]), 0.0]
                    } else {
                        [0.0, 2.0 * (pole[1] + p32[1])]
                    }
                } else {
                    let pos = positive_fast32::<M>(1.0 + g, y, order);
                    let neg = positive_fast32::<M>(1.0 - g, y, order);
                    let conj = if odd {
                        [neg[0], -neg[1]]
                    } else {
                        [-neg[0], neg[1]]
                    };
                    let pole = Self::pole_term_fast32::<M>(g, y, order, odd, fac);
                    [pole[0] + pos[0] + conj[0], pole[1] + pos[1] + conj[1]]
                };
                [ref_val[0] + trig[0], ref_val[1] + trig[1]]
            }
        };
        if re.abs() >= 3.0e38 || im.abs() >= 3.0e38 {
            return None;
        }
        Some(Complex {
            re: re as f32,
            im: f32::from_bits((im as f32).to_bits() ^ sign),
        })
    }

    /// Single-word pole term $(-1)^{n + 1} n! / (a + iy)^{n + 1}$ for `fast_complex32`.
    #[expect(
        clippy::inline_always,
        reason = "Stays inside the FMA-enabled dispatcher instead of outlining a closure"
    )]
    #[inline(always)]
    fn pole_term_fast32<M: Multiplier>(
        a: f64,
        y: f64,
        order: u64,
        odd: bool,
        fac: f64,
    ) -> [f64; 2] {
        let inv_m = 1.0 / M::mul_add(a, a, y * y);
        let pow = M::complex_power([a * inv_m, -y * inv_m], order + 1);
        let sc = [pow[0] * fac, pow[1] * fac];
        if odd { sc } else { [-sc[0], -sc[1]] }
    }

    /// Fourier $q$-series window $(2\pi)^{n + 1}i^{n + 1}\sum_{k = k_{\min}}^{k_{\max}} k^{n}q^{k}$
    /// in `[Wide; 2]` for $3 \le n < 16384$ and $y > \frac{1}{2}\sqrt{n + 1}$.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn q_window_wide<M: Multiplier>(g: f64, y: f64, order: u64) -> [Wide; 2] {
        let n_float = f64::from(u32::try_from(order).unwrap_or(0));
        if M::mul_add(-0.3, n_float, y) > 180.0 {
            return [Wide::new((0.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
        }
        let [t0, t1, t2] = Tables::TWO_PI_TRIPLE;
        let [l0, l1, l2] = Tables::POLYGAMMA_HIGHER_LN2;
        let (p0, e0) = M::two_product(-t0, y);
        let (p1, e1) = M::two_product(-t1, y);
        let m = Rounding::round(p0 * (1.0 / (l0 + l1)));
        let (q1, f1) = M::two_product(m, l1);
        let d0 = M::mul_add(-m, l0, p0);
        let (a_hi, a_err) = e0.two_sum(-q1);
        let (b_hi, b_err) = d0.two_sum(a_hi);
        let (r_hi, r_err) = b_hi.two_sum(p1);
        let r_lo = r_err + b_err + a_err + (e1 - f1 + M::mul_add(-t2, y, -m * l2));
        let reduced = Power::reduce_sum::<M>(r_hi, r_lo);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            reason = "Exact integer m lies in (-50000, 0]"
        )]
        let m_int = m as i64;
        let base = f64::from_bits(reduced.table);
        let exp_w = Wide::new((base, base * reduced.tail), reduced.exponent + m_int);
        let [sine, cosine] = Angle::half_turns::<M>(2.0 * g).sine_cosine::<M>();
        let q = [
            exp_w.times::<M>(Wide::new(cosine, 0)),
            exp_w.times::<M>(Wide::new(sine, 0)),
        ];
        let (k_min, k_max) = if y >= M::mul_add(0.111, n_float, 9.0) {
            (1_u64, 2_u64)
        } else {
            #[expect(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "Peak harmonic index lies in [1, 41]"
            )]
            let k0 = Rounding::round(n_float / (t0 * y)).max(1.0) as u64;
            (k0.saturating_sub(6).max(1), k0 + 7)
        };
        let mut q_pow = if k_min == 1 {
            q
        } else {
            Wide::complex_power::<M>(q, k_min)
        };
        let mut sum = [Wide::new((0.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
        for k in k_min..=k_max {
            let k_f = f64::from(u32::try_from(k).unwrap_or(1));
            let weight = if k == 1 {
                Wide::new((1.0, 0.0), 0)
            } else {
                Wide::new((k_f, 0.0), 0).power::<M>(order)
            };
            sum = [
                sum[0].plus(weight.times::<M>(q_pow[0])),
                sum[1].plus(weight.times::<M>(q_pow[1])),
            ];
            if k < k_max {
                q_pow = Wide::complex_product::<M>(q_pow, q);
            }
        }
        let rot = match (order + 1) & 3 {
            0 => sum,
            1 => [sum[1].negated(), sum[0]],
            2 => [sum[0].negated(), sum[1].negated()],
            _ => [sum[1], sum[0].negated()],
        };
        let tp = Wide::new((t0, t1), 0).power::<M>(order + 1);
        [tp.times::<M>(rot[0]), tp.times::<M>(rot[1])]
    }

    /// Overflow-safe test $\sqrt{a^2 + y^2} \ge r$ for $a, y \ge 0$ and $r > 0$.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn hypot_ge<M: Multiplier>(a: f64, y: f64, rad: f64) -> bool {
        if a >= rad || y >= rad {
            return true;
        }
        let inv = 1.0 / rad;
        let (ar, yr) = (a * inv, y * inv);
        M::mul_add(ar, ar, yr * yr) >= 1.0
    }
}

/// Single-word RHP evaluation for `Complex<f32>` ($3 \le n \le 35$, $x \ge 1/2$)
/// using real-norm Montgomery batch inversion up to the tabulated cutoff ($J = 10$).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn positive_fast32<M: Multiplier>(x: f64, y: f64, order: u64) -> [f64; 2] {
    let power = order + 1;
    let n_float = f64::from(u32::try_from(order).unwrap_or(0));
    let index = usize::try_from(order.wrapping_sub(3)).unwrap_or(0);
    let &[_, rad, _, _, _, coefficients @ ..] =
        Tables::POLYGAMMA_HIGHER_EM.get(index).unwrap_or(&[0.0; 23]);
    let rad_sq = rad * rad;
    let y_sq = y * y;
    let mut sum = [0.0_f64, 0.0_f64];
    let inv_a = if M::mul_add(x, x, y_sq) >= rad_sq {
        let inv_m = 1.0 / M::mul_add(x, x, y_sq);
        [x * inv_m, -y * inv_m]
    } else {
        let mut xs = [0.0_f64; 24];
        let mut mods = [0.0_f64; 24];
        let mut prefs = [1.0_f64; 25];
        let mut count = 0_usize;
        let mut run_prod = 1.0_f64;
        let mut cur = x;
        for ((x_slot, mod_slot), pref_slot) in xs
            .iter_mut()
            .zip(mods.iter_mut())
            .zip(prefs.iter_mut().skip(1))
        {
            let mod_sq = M::mul_add(cur, cur, y_sq);
            *x_slot = cur;
            *mod_slot = mod_sq;
            run_prod *= mod_sq;
            *pref_slot = run_prod;
            count += 1;
            if mod_sq >= rad_sq {
                break;
            }
            cur += 1.0;
        }
        let mut inv_run = 1.0 / run_prod;
        let end = count - 1;
        let end_x = xs.get(end).copied().unwrap_or(1.0);
        let inv_end = inv_run * prefs.get(end).copied().unwrap_or(1.0);
        inv_run *= mods.get(end).copied().unwrap_or(1.0);
        if let (Some(xs_s), Some(mods_s), Some(prefs_s)) =
            (xs.get(..end), mods.get(..end), prefs.get(..end))
        {
            for ((&cur_x, &cur_mod), &prev) in xs_s.iter().zip(mods_s).zip(prefs_s).rev() {
                let inv_m = inv_run * prev;
                inv_run *= cur_mod;
                let term = M::complex_power([cur_x * inv_m, -y * inv_m], power);
                sum[0] += term[0];
                sum[1] += term[1];
            }
        }
        [end_x * inv_end, -y * inv_end]
    };
    let [a, b] = M::complex_square(inv_a);
    let mut correction = [0.0, 0.0];
    for &c in coefficients.iter().take(10).rev() {
        correction = M::complex_mul_add([a, b], correction, [c, 0.0]);
    }
    let base = [
        M::mul_add(0.5 * n_float, inv_a[0], 1.0),
        0.5 * n_float * inv_a[1],
    ];
    let bracket = M::complex_mul_add([a, b], correction, base);
    let tail = M::complex_product(M::complex_power(inv_a, order), bracket);
    let tot = [
        M::mul_add(n_float, sum[0], tail[0]),
        M::mul_add(n_float, sum[1], tail[1]),
    ];
    let (fh, fl) = HigherPolygamma::factorial_exact(order - 1);
    let fac = fh + fl;
    let sc = [tot[0] * fac, tot[1] * fac];
    if order & 1 != 0 { sc } else { [-sc[0], -sc[1]] }
}

/// Single-word 2-term $q$-series $(2\pi)^{n + 1}i^{n + 1}q(1 + 2^{n}q)$ for
/// `Complex<f32>` ($y \ge 2 + 0.08 n$, truncation $< 2^{-31.5}$).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn q_term_fast32<M: Multiplier>(g: f64, y: f64, order: u64) -> [f64; 2] {
    let full_pi = Tables::PI[0] + Tables::PI[1];
    let radius = Power::exponential32::<M>(-2.0 * full_pi * y);
    let (sine, cosine) = Angle::half_turns::<M>(2.0 * g).sine_cosine_binary32::<M>();
    let q = [radius * cosine, radius * sine];
    let two_n = (1.0_f64).scale(i64::try_from(order).unwrap_or(0));
    let mult = M::complex_product(q, [M::mul_add(two_n, q[0], 1.0), two_n * q[1]]);
    let rot = match (order + 1) & 3 {
        0 => mult,
        1 => [-mult[1], mult[0]],
        2 => [-mult[0], -mult[1]],
        _ => [mult[1], -mult[0]],
    };
    let [tp_hi, tp_lo] = Tables::POLYGAMMA_HIGHER_POWERS
        .get(usize::try_from(order.wrapping_sub(3)).unwrap_or(0))
        .copied()
        .unwrap_or_default();
    let scale = tp_hi + tp_lo;
    [scale * rot[0], scale * rot[1]]
}

/// 3-piece RHP split of $T_{n}(g + iy)$ in `[Wide; 2]` for $3 \le n \le 320$.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn split_term_wide<M: Multiplier>(g: f64, y: f64, order: u64, fac_n: Wide) -> [Wide; 2] {
    let odd = order & 1 != 0;
    let (plus_g, plus_low) = 1.0_f64.two_sum(g);
    let (minus_g, minus_low) = 1.0_f64.two_sum(-g);
    let pos = RhpWide::evaluate_cold((plus_g, plus_low), y, order);
    let neg = RhpWide::evaluate_cold((minus_g, minus_low), y, order);
    let conj = if odd {
        [neg[0], neg[1].negated()]
    } else {
        [neg[0].negated(), neg[1]]
    };
    let pow = Wide::complex_power::<M>(
        Wide::complex_reciprocal::<M>(Wide::new((g, 0.0), 0), Wide::new((y, 0.0), 0)),
        order + 1,
    );
    let mag = [fac_n.times::<M>(pow[0]), fac_n.times::<M>(pow[1])];
    let pole = if odd {
        mag
    } else {
        [mag[0].negated(), mag[1].negated()]
    };
    let sum = [
        pole[0].plus(pos[0]).plus(conj[0]),
        pole[1].plus(pos[1]).plus(conj[1]),
    ];
    if g.abs().to_bits() == 0x3fe0_0000_0000_0000 {
        if odd {
            [sum[0], Wide::new((0.0, 0.0), 0)]
        } else {
            [Wide::new((0.0, 0.0), 0), sum[1]]
        }
    } else {
        sum
    }
}

/// $\psi^{(n)}(x + x_{l} + iy)$ in `[Wide; 2]` for $3 \le n \le 320$ and $x \ge 1/2$,
/// dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
struct RhpWide;

impl Kernel for RhpWide {
    type First = (f64, f64);
    type Second = f64;
    type Third = u64;
    type Output = [Wide; 2];

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>((x, x_low): (f64, f64), y: f64, order: u64) -> [Wide; 2] {
        let s = order + 1;
        let n_float = f64::from(u32::try_from(order).unwrap_or(0));
        let rad = M::mul_add(11.0 / 32.0, n_float + 1.0, 9.0);
        let y_wide = Wide::new((y, 0.0), 0);
        let mut sum = [Wide::new((0.0, 0.0), 0), Wide::new((0.0, 0.0), 0)];
        let mut offset = 0.0_f64;
        let (a, a_low) = loop {
            let (cur, cur_e) = x.two_sum(offset);
            let cur_low = cur_e + x_low;
            if ComplexHigherPolygamma::hypot_ge::<M>(cur, y, rad) {
                break (cur, cur_low);
            }
            let inv = Wide::complex_reciprocal::<M>(Wide::new((cur, cur_low), 0), y_wide);
            let term = Wide::complex_power::<M>(inv, s);
            sum = [sum[0].plus(term[0]), sum[1].plus(term[1])];
            offset += 1.0;
        };
        let inv_a = Wide::complex_reciprocal::<M>(Wide::new((a, a_low), 0), y_wide);
        let [er, ei] = ComplexEm::<32>::evaluate_cold((a, a_low), y, order);
        let tail = Wide::complex_product::<M>(
            Wide::complex_power::<M>(inv_a, order),
            [Wide::new(er, 0), Wide::new(ei, 0)],
        );
        let n_wide = Wide::new((n_float, 0.0), 0);
        let total = [
            n_wide.times::<M>(sum[0]).plus(tail[0]),
            n_wide.times::<M>(sum[1]).plus(tail[1]),
        ];
        let fac = HigherPolygamma::factorial_wide::<M>(order - 1);
        let mag = [fac.times::<M>(total[0]), fac.times::<M>(total[1])];
        if order & 1 != 0 {
            mag
        } else {
            [mag[0].negated(), mag[1].negated()]
        }
    }
}
