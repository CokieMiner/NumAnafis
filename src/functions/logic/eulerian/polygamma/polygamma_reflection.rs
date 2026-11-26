//! The polygamma functions of negative operands by reflection (DLMF 5.15.6)
//! and on the cold boundaries of `polygamma.rs`:
//! $\psi^{(m)}(x) = (-1)^{m}\psi^{(m)}(1 - x) - \pi^{m + 1}\cot^{(m)}(\pi x)$, that is
//! $\psi(x) = \psi(1 - x) - \pi\cos/\sin$, $\psi'(x) = \pi^2/\sin^2 - \psi'(1 - x)$,
//! and $\psi''(x) = \psi''(1 - x) - 2\pi^3\cos/\sin^3$ at $\pi g$, where
//! $g = x - \operatorname{round}(x)$ is exact and the reflected term depends
//! only on $g$.
//!
//! Binary64 forms $1 - x$ as a double word (`TwoSum`) and
//! $\psi^{(m)}(1 - x)$ by the rows below 16 and the asymptotic series from 16
//! (`polygamma.rs`), $\sin\pi g$ and $\cos\pi g$ as the unevaluated sums of
//! `sine.rs` (`Angle::half_turns`), and the reflected term as the quotient of
//! two double words, corrected by its remainder. Binary32 evaluates the same
//! formulas in binary64 with single words. When the reflected terms of an even
//! order ($m = 0, 2$, or $4 \le n \le 34$ from `polygamma_higher.rs`) cancel by
//! near a negative zero, `Polygamma::root_reflection`
//! re-evaluates the reflection with a 256-bit significand and rounds once.
//! The proofs are in `polygamma_reflection.md`.

use super::{
    Angle, Binary, DIGAMMA, Dekker, Multiplier, NATURAL_LOGARITHM, Polygamma, Quad, Reduction,
    SHIFT, TRIGAMMA, Tables,
};

/// $-2^{51}$: from it down every value is an integer or a half-integer.
const HALVES: f64 = f64::from_bits(0xc320_0000_0000_0000);

/// $2^{512}$, $2^{-512}$, $2^{-341}$, and $2^{50}$: the scales of the cold
/// paths.
const UP: f64 = f64::from_bits(0x5ff0_0000_0000_0000);
const DOWN: f64 = f64::from_bits(0x1ff0_0000_0000_0000);
const CUBE: f64 = f64::from_bits(0x2aa0_0000_0000_0000);
const GRID: f64 = f64::from_bits(0x4310_0000_0000_0000);

/// $2^{52}$: adding it to a value in $[0, 2^{52})$ rounds that value to an
/// integer.
const INTEGER: f64 = f64::from_bits(0x4330_0000_0000_0000);

/// $2^{538}$: from it $|\psi''(x)| < 2^{-1075}$ rounds to $-0$.
const VANISHING: f64 = f64::from_bits(0x6190_0000_0000_0000);

impl Polygamma {
    /// Binary64 $\psi^{(m)}(x)$ for $x < -1/4$, $x$ not an integer, from
    /// $g = x - \operatorname{round}(x) \ne 0$.
    #[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
    #[inline(always)]
    pub fn reflection<M: Multiplier, const ORDER: u8>(x: f64, fraction: f64) -> f64 {
        let (y, y_low) = 1.0_f64.two_sum(-x);
        let (value, value_low) = if y < 16.0 {
            Self::value::<M, ORDER, true>(y, y_low)
        } else {
            Self::asymptotic::<M, ORDER, true>(y, y_low)
        };
        let [(sine_high, sine_tail), (cosine, cosine_low)] =
            Angle::half_turns::<M>(fraction).sine_cosine::<M>();
        // The sums of `sine_cosine` have |l| <= 0.000703|h|: the sine divides,
        // so it is renormalized by Fast2Sum; the cosine only multiplies.
        let sine = sine_high + sine_tail;
        let sine_low = (sine_high - sine) + sine_tail;
        let [power, power_low] = Tables::POLYGAMMA_PI
            .get(usize::from(ORDER))
            .copied()
            .unwrap_or_default();
        // The reflected term N/D: pi cos/sin, pi^2/sin^2, 2 pi^3 cos/sin^3.
        let ((numerator, numerator_low), (denominator, denominator_low)) = if ORDER == TRIGAMMA {
            let (square, square_error) = M::two_product(sine, sine);
            (
                (power, power_low),
                (square, M::mul_add(sine + sine, sine_low, square_error)),
            )
        } else {
            let (product, product_error) = M::two_product(power, cosine);
            let product_low = M::mul_add(
                power,
                cosine_low,
                M::mul_add(power_low, cosine, product_error),
            );
            if ORDER == DIGAMMA {
                ((product, product_low), (sine, sine_low))
            } else {
                let (square, square_error) = M::two_product(sine, sine);
                let square_low = M::mul_add(sine + sine, sine_low, square_error);
                let (cube, cube_error) = M::two_product(square, sine);
                (
                    (2.0 * product, 2.0 * product_low),
                    (
                        cube,
                        M::mul_add(square, sine_low, M::mul_add(square_low, sine, cube_error)),
                    ),
                )
            }
        };
        let inverse = 1.0 / denominator;
        let estimate = numerator * inverse;
        let remainder = M::exact_mul_add(-estimate, denominator, numerator)
            + M::mul_add(-estimate, denominator_low, numerator_low);
        let estimate_low = remainder * inverse;
        if ORDER == TRIGAMMA {
            let (sum, sum_error) = estimate.two_sum(-value);
            sum + (sum_error + (estimate_low - value_low))
        } else {
            let (sum, sum_error) = value.two_sum(-estimate);
            if sum.abs() <= 0.5 * value.abs().max(estimate.abs()) {
                return if ORDER == DIGAMMA {
                    digamma_cancelled::<M>(x, fraction, (y, y_low), (value, value_low))
                } else {
                    Self::root_reflection(x, fraction, u64::from(ORDER))
                };
            }
            sum + (sum_error + (value_low - estimate_low))
        }
    }

    /// The binary64 value of the binary32 $\psi^{(m)}(x)$ for
    /// $-2^{23} < x < -1/4$, with $1 - x$ exact and the half-turn sine and
    /// cosine of `sine.rs` in single words; $+\infty$ (trigamma) or NaN at the
    /// integers.
    #[expect(clippy::inline_always, reason = "Inlined into the FMA dispatcher")]
    #[inline(always)]
    pub fn reflection32<M: Multiplier, const ORDER: u8>(wide: f64) -> f64 {
        let fraction = wide - ((wide + SHIFT) - SHIFT);
        if fraction == 0.0 {
            return if ORDER == TRIGAMMA {
                f64::INFINITY
            } else {
                f64::NAN
            };
        }
        let y = 1.0 - wide;
        let value = if y < 16.0 {
            Self::value32::<M, ORDER>(y)
        } else {
            Self::asymptotic32::<M, ORDER>(y)
        };
        let (sine, cosine) = Angle::half_turns::<M>(fraction).sine_cosine_binary32::<M>();
        let [power, _] = Tables::POLYGAMMA_PI
            .get(usize::from(ORDER))
            .copied()
            .unwrap_or_default();
        if ORDER == TRIGAMMA {
            power / (sine * sine) - value
        } else {
            let quote = if ORDER == DIGAMMA {
                power * cosine / sine
            } else {
                2.0 * power * cosine / (sine * sine * sine)
            };
            let diff = value - quote;
            if diff.abs() <= 0.5 * value.abs().max(quote.abs()) {
                Self::reflection::<M, ORDER>(wide, fraction)
            } else {
                diff
            }
        }
    }

    /// NaN, zeros, infinities, $|x|$ below the shifted path, $x$ beyond the
    /// asymptotic path, and $x \le -2^{51}$, with `Dekker`.
    #[cold]
    #[inline(never)]
    pub fn complete<const ORDER: u8>(x: f64) -> f64 {
        if x.is_nan() {
            x + x
        } else if x == 0.0 {
            if ORDER == TRIGAMMA {
                f64::INFINITY
            } else {
                -1.0 / x
            }
        } else if x == f64::INFINITY {
            match ORDER {
                DIGAMMA => f64::INFINITY,
                TRIGAMMA => 0.0,
                _ => -0.0,
            }
        } else if x <= HALVES {
            // An integer (a pole, or -infinity) or a half-integer, where
            // cot(pi x) = 0 and sin^2(pi x) = 1.
            if x.to_bits() & 1 == 0 || x <= 2.0 * HALVES {
                if ORDER == TRIGAMMA && x.is_finite() {
                    f64::INFINITY
                } else {
                    f64::NAN
                }
            } else {
                Self::reflection::<Dekker, ORDER>(x, 0.5)
            }
        } else if x > 0.5 {
            // Beyond the asymptotic path: the terms after the first are below
            // 2^-968 of it (`polygamma.md`).
            match ORDER {
                DIGAMMA => {
                    let (high, low) = Reduction::new::<Dekker, NATURAL_LOGARITHM>(x.to_bits())
                        .extended::<Dekker>(-0.0);
                    high + low
                }
                TRIGAMMA => 1.0 / x,
                _ => {
                    if x >= VANISHING {
                        -0.0
                    } else {
                        let z = x * DOWN;
                        let (square, square_error) = Dekker::two_product(z, z);
                        let inverse = 1.0 / square;
                        let low = Dekker::mul_add(
                            -inverse,
                            square_error,
                            Dekker::exact_mul_add(-inverse, square, 1.0),
                        ) * inverse;
                        if inverse >= 4.0 {
                            -((inverse + low) * DOWN * DOWN)
                        } else {
                            let (top, bottom) = (inverse * GRID, low * GRID);
                            let integer = (top + INTEGER) - INTEGER;
                            let rest = (top - integer) + bottom;
                            -((integer + ((rest + SHIFT) - SHIFT)) * f64::from_bits(1))
                        }
                    }
                }
            }
        } else {
            // 0 < |x| below the shifted path: the pole term rounded once.
            match ORDER {
                DIGAMMA => -1.0 / x,
                TRIGAMMA => {
                    if x.abs() < DOWN {
                        f64::INFINITY
                    } else {
                        let z = x * UP;
                        let (square, square_error) = Dekker::two_product(z, z);
                        let inverse = 1.0 / square;
                        let low = Dekker::mul_add(
                            -inverse,
                            square_error,
                            Dekker::exact_mul_add(-inverse, square, 1.0),
                        ) * inverse;
                        (inverse + low) * UP * UP
                    }
                }
                _ => {
                    if x.abs() < CUBE {
                        -f64::INFINITY.copysign(x)
                    } else {
                        let z = x * CUBE.recip();
                        let (square, square_error) = Dekker::two_product(z, z);
                        let (cube, cube_error) = Dekker::two_product(square, z);
                        let inverse = 1.0 / cube;
                        let low = Dekker::mul_add(
                            -inverse,
                            Dekker::mul_add(square_error, x / CUBE, cube_error),
                            Dekker::exact_mul_add(-inverse, cube, 1.0),
                        ) * inverse;
                        -((inverse + low) * UP * UP)
                    }
                }
            }
        }
    }

    /// The binary64 value of the binary32 result at NaN, zeros, infinities,
    /// and $x \le -2^{23}$, where every value is an integer.
    #[cold]
    #[inline(never)]
    pub fn complete32<const ORDER: u8>(wide: f64) -> f64 {
        if wide.is_nan() {
            wide + wide
        } else if wide == 0.0 {
            if ORDER == TRIGAMMA {
                f64::INFINITY
            } else {
                -1.0 / wide
            }
        } else if wide > 0.0 {
            match ORDER {
                DIGAMMA => f64::INFINITY,
                TRIGAMMA => 0.0,
                _ => -0.0,
            }
        } else if ORDER == TRIGAMMA && wide.is_finite() {
            f64::INFINITY
        } else {
            f64::NAN
        }
    }

    /// Cold 256-bit reflection $\psi^{(n)}(x) = \psi^{(n)}(1 - x) - \pi^{n + 1}\cot^{(n)}(\pi g)$
    /// for $n = 0$ and even $2 \le n \le 34$ near negative roots ($x < -1/4$,
    /// $0 < |g| < 1/2$), with integer limbs for the cancelling terms.
    #[cold]
    #[inline(never)]
    pub fn root_reflection(x: f64, g: f64, order: u64) -> f64 {
        let [inv_pi_row, ln2_pi_row, _] = Tables::REDUCTION_TURNS;
        let pi = Quad::from_turn_row(inv_pi_row).recip();
        let ln2 = Quad::from_turn_row(ln2_pi_row).mul(pi);
        let pos_term = positive_quad(Quad::ONE.add(Quad::from_f64(-x)), order, pi, ln2);
        let trig_term = cotangent_quad(g, order, pi);
        pos_term.add(trig_term).round()
    }
}

/// Tier-2 digamma reflection for moderate cancellation
/// ($|V - Q| \le \tfrac{1}{2}\max(|V|, |Q|)$): recomputes $\pi\cot\pi g$ via
/// `Angle::sine_cosine_double` ($\le 2^{-72}$) and, for $y = 1 - x \ge 2$,
/// $\psi(y)$ via double-word recurrence + extended log ($\le 2^{-64.5}$),
/// delegating deeper cancellation to 256-bit `Polygamma::root_reflection`.
#[expect(
    clippy::inline_always,
    reason = "Kernel helper stays inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn digamma_cancelled<M: Multiplier>(
    x: f64,
    fraction: f64,
    (y, y_low): (f64, f64),
    value: (f64, f64),
) -> f64 {
    let [sine, cosine] = Angle::half_turns::<M>(fraction).sine_cosine_double::<M>();
    let num = M::double_product(Tables::POLYGAMMA_PI[0].into(), cosine);
    let (quote, quote_low) = M::double_divide(num, sine, 1.0 / sine.0);
    let (val, val_low, gate) = if y < 2.0 {
        (value.0, value.1, 0.125)
    } else {
        // Shift cur = y + y_low to >= 16 and evaluate ln(cur) - 1/(2 cur) + sum a_k cur^{-2k}.
        let (mut cur, mut cur_low) = (y, y_low);
        let (mut shift, mut shift_low) = (0.0, 0.0);
        loop {
            if cur >= 16.0 {
                break;
            }
            let (inv, inv_low) = M::double_reciprocal((cur, cur_low));
            let (next_shift, err) = shift.two_sum(inv);
            shift = next_shift;
            shift_low += err + inv_low;
            let (next_cur, next_err) = cur.two_sum(1.0);
            cur = next_cur;
            cur_low += next_err;
        }
        let (log_h, log_l) =
            Reduction::new::<M, NATURAL_LOGARITHM>(cur.to_bits()).extended_sum::<M>(cur_low);
        let inv_a = M::double_reciprocal((cur, cur_low));
        let inv_a2 = M::double_product_norm(inv_a, inv_a);
        let [c0_hi, c0_lo, ..] = Tables::GAMMA_STIRLING;
        // a_1 = -B_2/2 = -1/12 = -GAMMA_STIRLING[0..2].
        let (t1, t1_low) = M::double_product((-c0_hi, -c0_lo), inv_a2);
        let [_, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, _] =
            Tables::POLYGAMMA_SERIES[0];
        let sq = inv_a2.0;
        let sq2 = sq * sq;
        let sq4 = sq2 * sq2;
        let p0 = M::mul_add(sq2, M::mul_add(sq, a5, a4), M::mul_add(sq, a3, a2));
        let p1 = M::mul_add(sq2, M::mul_add(sq, a9, a8), M::mul_add(sq, a7, a6));
        let p2 = M::mul_add(sq2, M::mul_add(sq, a13, a12), M::mul_add(sq, a11, a10));
        let tail = sq2 * M::mul_add(sq4, M::mul_add(sq4, p2, p1), p0);
        let (base, base_e) = log_h.two_sum(-shift);
        let (head, head_e) = base.two_sum(-0.5 * inv_a.0);
        let (vh, ve) = head.two_sum(t1);
        let vl = ve
            + (head_e + (base_e + M::mul_add(-0.5, inv_a.1, log_l - shift_low) + (t1_low + tail)));
        let (v_norm, v_norm_low) = vh.fast_two_sum(vl);
        (v_norm, v_norm_low, 0.007_812_5)
    };
    let (diff, diff_err) = val.two_sum(-quote);
    if diff.abs() <= gate * val.abs().max(quote.abs()) {
        return Polygamma::root_reflection(x, fraction, 0);
    }
    diff + (diff_err + (val_low - quote_low))
}

/// $\psi^{(n)}(y)$ in 256-bit `Quad` for $y > 1$, $n = 0$ or even $2 \le n \le 34$,
/// shifting up to $a \ge 128$ ($n \le 2$) or $a \ge 256$ ($n \ge 4$) and summing
/// 25 Bernoulli Euler–Maclaurin terms.
#[cold]
fn positive_quad(mut a: Quad, order: u64, pi: Quad, ln2: Quad) -> Quad {
    let target_exp = if order <= 2 { 7 } else { 8 };
    let mut shift_sum = Quad::ZERO;
    while a.exponent() < target_exp {
        let inv = a.recip();
        shift_sum = shift_sum.add(if order == 0 { inv } else { inv.pow(order + 1) });
        a = a.add(Quad::ONE);
    }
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
    let inv_a = a.recip();
    let inv_a2 = inv_a.mul(inv_a);
    let (mut pow_a2, mut poch, mut em_tail) = (Quad::ONE, Quad::ONE, Quad::ZERO);
    for (j_idx, &tj) in tan_c.iter().enumerate().skip(1) {
        let j = u64::try_from(j_idx).unwrap_or(1);
        let b_over_fac = tj
            .scale(-2 * i64::try_from(j).unwrap_or(0))
            .mul(Quad::from_u64((1_u64 << (2 * j)) - 1).recip());
        pow_a2 = pow_a2.mul(inv_a2);
        if order > 0 || j > 1 {
            poch = poch.mul(Quad::from_u64((order + 2 * j - 2) * (order + 2 * j - 1)));
        }
        let mag = b_over_fac.mul(poch).mul(pow_a2);
        let signed = if (order == 0) ^ (j & 1 == 0) {
            mag.negated()
        } else {
            mag
        };
        em_tail = em_tail.add(signed);
    }
    if order == 0 {
        let mut m = a.unit_fraction();
        let mut log_turns = Quad::ZERO;
        for (k, row) in (1_i64..=32).zip(Tables::COMPLEX_POWER_LOGARITHMS) {
            let cand = m.add(m.scale(-k));
            if cand.exponent() < 0 {
                m = cand;
                log_turns = log_turns.add(Quad::from_turn_row(row));
            }
        }
        let rem = Quad::ONE.add(m.negated());
        let (mut rem_pow, mut rem_log) = (rem, Quad::ZERO);
        for k in 1..=8_u64 {
            rem_log = rem_log.add(rem_pow.mul(Quad::from_u64(k).recip()));
            rem_pow = rem_pow.mul(rem);
        }
        let ln_a = Quad::from_u64((a.exponent() + 1).cast_unsigned())
            .mul(ln2)
            .add(pi.mul(log_turns).negated())
            .add(rem_log.negated());
        ln_a.add(inv_a.scale(-1).negated())
            .add(em_tail)
            .add(shift_sum.negated())
    } else {
        let n_quad = Quad::from_u64(order);
        let bracket = Quad::ONE.add(n_quad.mul(inv_a).scale(-1)).add(em_tail);
        let mut fac = Quad::ONE;
        for k in 2..order {
            fac = fac.mul(Quad::from_u64(k));
        }
        fac.mul(n_quad.mul(shift_sum).add(inv_a.pow(order).mul(bracket)))
            .negated()
    }
}

/// $-\pi^{n + 1}\cot^{(n)}(\pi g)$ in 256-bit `Quad` for $0 < |g| \le 1/2$ and
/// even $0 \le n \le 34$, via $(-1)^n\cot^{(n)}(u) = \sum_{k = 0}^{n + 1} p_{k}\cot^{k} u$.
#[cold]
fn cotangent_quad(g: f64, order: u64, pi: Quad) -> Quad {
    let g_abs = g.abs();
    let swap = g_abs > 0.25;
    let reduced = if swap { 0.5 - g_abs } else { g_abs };
    if reduced == 0.0 {
        return Quad::ZERO;
    }
    let u = Quad::from_f64(reduced).mul(pi);
    let neg_u2 = u.mul(u).negated();
    let (mut sin_acc, mut sin_term) = (u, u);
    let (mut cos_acc, mut cos_term) = (Quad::ONE, Quad::ONE);
    for k in 1..=27_u64 {
        let two_k = 2 * k;
        sin_term = sin_term
            .mul(neg_u2)
            .mul(Quad::from_u64(two_k * (two_k + 1)).recip());
        sin_acc = sin_acc.add(sin_term);
        cos_term = cos_term
            .mul(neg_u2)
            .mul(Quad::from_u64((two_k - 1) * two_k).recip());
        cos_acc = cos_acc.add(cos_term);
    }
    let (sin_val, cos_val) = if swap {
        (cos_acc, sin_acc)
    } else {
        (sin_acc, cos_acc)
    };
    let mut p = [Quad::ZERO; 36];
    p[1] = Quad::ONE;
    for step in 0..usize::try_from(order).unwrap_or(0) {
        let mut next = [Quad::ZERO; 36];
        for k in 1..=(step + 1) {
            let pk = p.get(k).copied().unwrap_or(Quad::ZERO);
            if !pk.is_zero() {
                let term = pk.mul(Quad::from_u64(u64::try_from(k).unwrap_or(0)));
                if let Some(lo) = next.get_mut(k - 1) {
                    *lo = lo.add(term);
                }
                if let Some(hi) = next.get_mut(k + 1) {
                    *hi = hi.add(term);
                }
            }
        }
        p = next;
    }
    let cot = cos_val.mul(sin_val.recip());
    let limit = usize::try_from(order + 1).unwrap_or(1);
    let mut poly = Quad::ZERO;
    for &coeff in p.iter().take(limit + 1).rev() {
        poly = poly.mul(cot).add(coeff);
    }
    let mag = pi.pow(order + 1).mul(poly);
    if g > 0.0 { mag.negated() } else { mag }
}
