//! Cold paths and shared building blocks for real and complex higher-order
//! polygamma evaluation ($3 \le n \le 2^{63} - 1$).
//!
//! Covers special values and boundaries (`CompleteHigherPolygamma`), `Wide`
//! evaluation for $3 \le n \le 155$ (with 14-term double-word circular series
//! on $x < -1/4$ and 256-bit `Polygamma::root_reflection` near even-order
//! negative zeros), 32-term unit-scaled Euler–Maclaurin and direct Hurwitz sums
//! coupled to `FixedPower::exponential_wide` (`PositiveFixedHigher`) for
//! $n \ge 156$, and the `Wide` / exact integer-splitting helpers shared across
//! `polygamma_higher/`. The proof is in `polygamma_higher_cold.md`.

use super::{
    Binary, FixedPower, Gamma, HigherPolygamma, Kernel, Multiplier, ReflectionCompleteHigher,
    Rounding, Tables, Wide,
};

/// Fast factorial table limit and overflow order thresholds (`polygamma_higher.md`).
const FAST_ORDER: u64 = 35;
const NEGATIVE: f64 = -0.25;
const INTEGERS: f64 = f64::from_bits(0xc330_0000_0000_0000);
const REFLECTION_ODD: u64 = 151;
const REFLECTION_EVEN: u64 = 156;
const SHIFTED_OVERFLOW: u64 = 152;
const POSITIVE_OVERFLOW: u64 = 15_000;

/// Cold boundary and high-order evaluation for real $\psi^{(n)}(x)$ ($n \ge 3$),
/// dispatched out of line via `Kernel::evaluate_cold`.
#[derive(Clone, Copy, Debug)]
pub struct CompleteHigherPolygamma;

impl Kernel for CompleteHigherPolygamma {
    type First = f64;
    type Second = u64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, order: u64, (): ()) -> f64 {
        let odd = order & 1 != 0;
        if x.is_nan() {
            return x + x;
        }
        if x == 0.0 {
            return if odd { f64::INFINITY } else { -1.0 / x };
        }
        if x == f64::INFINITY {
            return if odd { 0.0 } else { -0.0 };
        }
        if x == f64::NEG_INFINITY {
            return f64::NAN;
        }
        if x < NEGATIVE {
            if x <= INTEGERS {
                return if odd { f64::INFINITY } else { f64::NAN };
            }
            let g = x - Rounding::round(x);
            if g == 0.0 {
                return if odd { f64::INFINITY } else { f64::NAN };
            }
            if !odd && g.abs().to_bits() == 0x3fe0_0000_0000_0000 {
                let (y, y_low) = 1.0_f64.two_sum(-x);
                return HigherPolygamma::positive_complete::<M>(y, y_low, order);
            }
            if (odd && order >= REFLECTION_ODD) || (!odd && order >= REFLECTION_EVEN) {
                return if odd {
                    f64::INFINITY
                } else {
                    -f64::INFINITY.copysign(g)
                };
            }
            return ReflectionCompleteHigher::evaluate_cold(x, g, order);
        }
        if x < 0.5 {
            let positive_pole = x < 0.0 || odd;
            if order >= SHIFTED_OVERFLOW {
                return if positive_pole {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
            }
            let s_arg = 1.0 + x;
            let reg_mag = HigherPolygamma::positive_wide::<M>(s_arg, (1.0 - s_arg) + x, order);
            let reg_signed = if odd { reg_mag } else { reg_mag.negated() };
            let inv_x = Wide::new((1.0, 0.0), 0).over::<M>(Wide::new((x.abs(), 0.0), 0));
            let pole_mag =
                HigherPolygamma::factorial_wide::<M>(order).times::<M>(inv_x.power::<M>(order + 1));
            let pole_signed = if positive_pole {
                pole_mag
            } else {
                pole_mag.negated()
            };
            return pole_signed.plus(reg_signed).round();
        }
        HigherPolygamma::positive_complete::<M>(x, 0.0, order)
    }
}

impl HigherPolygamma {
    /// Positive $\psi^{(n)}(x + x_{l})$ for $x \ge 1/2$ across all $3 \le n \le 2^{63} - 1$.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn positive_complete<M: Multiplier>(x: f64, x_low: f64, order: u64) -> f64 {
        let odd = order & 1 != 0;
        if order < REFLECTION_EVEN {
            let mag = Self::positive_wide::<M>(x, x_low, order);
            return if odd { mag } else { mag.negated() }.round();
        }
        let s = order + 1;
        let s_pair = Wide::split_u64(s);
        let s_approx = s_pair.0 + s_pair.1;
        let threshold = M::mul_add(11.0 / 32.0, s_approx, 9.0);
        if x < threshold && order >= POSITIVE_OVERFLOW {
            return if odd {
                f64::INFINITY
            } else {
                f64::NEG_INFINITY
            };
        }
        if order >= 1100 && x >= 2.0 * s_approx {
            return if odd { 0.0 } else { -0.0 };
        }
        let mag = PositiveFixedHigher::evaluate_cold(
            (x, x_low),
            (order, s_approx, threshold),
            Wide::new((1.0, 0.0), 0),
        );
        if odd { mag } else { -mag }
    }

    /// $y\thinspace|\psi^{(n)}(x)|$ for $n\ge322$, $x\ge1/2$, and binary64 $y>0$,
    /// applying the scale before rounding or overflowing.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn scaled_positive_complete<M: Multiplier>(x: f64, x_low: f64, order: u64, y: f64) -> f64 {
        let (high, low) = Wide::split_u64(order + 1);
        let s_approx = high + low;
        let threshold = M::mul_add(11.0 / 32.0, s_approx, 9.0);
        if x < threshold && order >= 32_769 {
            return f64::INFINITY;
        }
        PositiveFixedHigher::evaluate_cold(
            (x, x_low),
            (order, s_approx, threshold),
            Wide::new((y, 0.0), 0),
        )
    }

    /// $|\psi^{(n)}(x + x_{l})|$ in `Wide` for $3 \le n \le 155$ and $x \ge 1/2$.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn positive_wide<M: Multiplier>(x: f64, x_low: f64, order: u64) -> Wide {
        let s = order + 1;
        let n_float = f64::from(u32::try_from(order).unwrap_or(0));
        let threshold = M::mul_add(11.0 / 32.0, n_float + 1.0, 9.0);
        let mut sum = Wide::new((0.0, 0.0), 0);
        let mut offset = 0.0_f64;
        let (a, a_low) = loop {
            let (cur, cur_err) = x.two_sum(offset);
            let cur_low = cur_err + x_low;
            if cur >= threshold {
                break (cur, cur_low);
            }
            let inv = Wide::new((1.0, 0.0), 0).over::<M>(Wide::new((cur, cur_low), 0));
            sum = sum.plus(inv.power::<M>(s));
            offset += 1.0;
        };
        let inv_a = Wide::new((1.0, 0.0), 0).over::<M>(Wide::new((a, a_low), 0));
        let tail = inv_a
            .power::<M>(order)
            .times::<M>(Wide::new(em32_pair::<M>(a, a_low, order), 0));
        let scaled_sum = Wide::new((n_float, 0.0), 0).times::<M>(sum);
        Self::factorial_wide::<M>(order - 1).times::<M>(scaled_sum.plus(tail))
    }

    /// $k!$ in `Wide` for $2 \le k \le 320$.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn factorial_wide<M: Multiplier>(k: u64) -> Wide {
        if k <= FAST_ORDER {
            return Wide::new(Self::factorial_exact(k), 0);
        }
        let mut acc = Wide::new(Self::factorial_exact(FAST_ORDER), 0);
        for m in (FAST_ORDER + 1)..=k {
            acc = acc.times::<M>(Wide::new(
                (f64::from(u32::try_from(m).unwrap_or(0)), 0.0),
                0,
            ));
        }
        acc
    }

    /// Normalized double word of `value * 2^shift` for `value < 2^65`.
    #[expect(
        clippy::inline_always,
        reason = "Compiled inside the cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn scaled_u128_pair(value: u128, shift: i64) -> (f64, f64) {
        let top_u32 = u32::try_from(value >> 64).unwrap_or(0);
        let mid_u32 = u32::try_from((value >> 32) & 0xffff_ffff).unwrap_or(0);
        let low_u32 = u32::try_from(value & 0xffff_ffff).unwrap_or(0);
        let top = f64::from(top_u32).scale(64 + shift);
        let mid = f64::from(mid_u32).scale(32 + shift);
        let low = f64::from(low_u32).scale(shift);
        let (s1, e1) = top.two_sum(mid);
        let (s2, e2) = s1.two_sum(low);
        s2.fast_two_sum(e1 + e2)
    }
}

/// Positive magnitude for $n \ge 156$, combining direct Hurwitz shifts or
/// bridged 32-term Euler–Maclaurin with `FixedPower::exponential_wide`,
/// outlined so `FixedPower` buffers stay off `CompleteHigherPolygamma`.
#[derive(Clone, Copy, Debug)]
struct PositiveFixedHigher;

impl Kernel for PositiveFixedHigher {
    type First = (f64, f64);
    type Second = (u64, f64, f64);
    type Third = Wide;
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Compiled inside its own cold FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(
        (x, x_low): (f64, f64),
        (order, s_approx, threshold): (u64, f64, f64),
        scale: Wide,
    ) -> f64 {
        let s = order + 1;
        let (power, unit) = if x < threshold {
            let z = Wide::new((x, x_low), 0);
            let mut sum = Wide::new((1.0, 0.0), 0);
            if x <= 0.35 * s_approx {
                for k in 1..47_u8 {
                    let (den_h, den_e) = x.two_sum(f64::from(k));
                    let term = z
                        .over::<M>(Wide::new((den_h, den_e + x_low), 0))
                        .power::<M>(s);
                    if term.exponent() < -70 {
                        break;
                    }
                    sum = sum.plus(term);
                }
            } else {
                let mut offset = 1.0_f64;
                let (a, a_low) = loop {
                    let (cur, cur_e) = x.two_sum(offset);
                    let cur_low = cur_e + x_low;
                    if cur >= threshold {
                        break (cur, cur_low);
                    }
                    sum = sum.plus(z.over::<M>(Wide::new((cur, cur_low), 0)).power::<M>(s));
                    offset += 1.0;
                };
                let a_wide = Wide::new((a, a_low), 0);
                let n_pair = Wide::split_u64(order);
                let tail = z
                    .over::<M>(a_wide)
                    .power::<M>(s)
                    .times::<M>(a_wide.over::<M>(Wide::new(n_pair, 0)))
                    .times::<M>(Wide::new(em32_pair::<M>(a, a_low, order), 0));
                sum = sum.plus(tail);
            }
            (s, sum)
        } else {
            (order, Wide::new(em32_pair::<M>(x, x_low, order), 0))
        };
        let (m_hi, m_lo) = Wide::split_u64(power);
        let (m_sum, m_err) = m_hi.two_sum(m_lo);
        let (mu, mu_low) = Gamma::correction::<M>(m_sum, m_err);
        let [c0, c1] = Tables::LOG_ROOT_TWO_PI;
        let scaled = unit.times::<M>(scale);
        let u_shift = scaled.exponent();
        let u_pair = scaled.pair(-u_shift);
        let z_exp = x.exponent();
        let z_unit = (x.scale(-z_exp), x_low.scale(-z_exp));
        let [real, _] = FixedPower::exponential_wide::<M>(
            &[
                (
                    (m_sum, m_err),
                    (0.0, 0.0),
                    0,
                    &[(m_hi, 0.0), (m_lo - 0.5, 0.0)],
                ),
                (z_unit, (0.0, 0.0), z_exp, &[(-m_hi, 0.0), (-m_lo, 0.0)]),
                (u_pair, (0.0, 0.0), u_shift, &[(1.0, 0.0)]),
            ],
            &[
                (-m_hi, 0.0, 0),
                (-m_lo, 0.0, 0),
                (c0, 0.0, 0),
                (c1, 0.0, 0),
                (mu, 0.0, 0),
                (mu_low, 0.0, 0),
            ],
        );
        real.round()
    }
}

/// $E_{32}(n, z)$ in normalized double words for any $3 \le n \le 2^{63} - 1$
/// and $z = x + x_{l} \ge \frac{11}{32}(n + 1) + 9$, scaled at $2^{-e_{z}}$.
#[expect(
    clippy::inline_always,
    reason = "Compiled inside the cold FMA-enabled dispatcher"
)]
#[inline(always)]
fn em32_pair<M: Multiplier>(x: f64, x_low: f64, order: u64) -> (f64, f64) {
    let binade = x.exponent();
    let z_unit = (x.scale(-binade), x_low.scale(-binade));
    let inv_z = M::double_reciprocal(z_unit);
    let q_unit = M::double_product_norm(inv_z, Tables::INV_TWO_PI.into());
    let n_scaled = HigherPolygamma::scaled_u128_pair(u128::from(order), -binade);
    let half_nz = M::double_product_norm((0.5 * n_scaled.0, 0.5 * n_scaled.1), inv_z);
    let (mut acc_h, acc_e) = 1.0_f64.two_sum(half_nz.0);
    let mut acc_l = acc_e + half_nz.1;
    let mut prod = (1.0_f64, 0.0_f64);
    for (j, &z_pair) in (0_u8..).zip(Tables::POLYGAMMA_HIGHER_ZETA) {
        let base_idx = u128::from(order) + u128::from(2 * j);
        let f0 =
            M::double_product_norm(HigherPolygamma::scaled_u128_pair(base_idx, -binade), q_unit);
        let f1 = M::double_product_norm(
            HigherPolygamma::scaled_u128_pair(base_idx + 1, -binade),
            q_unit,
        );
        prod = M::double_product_norm(prod, M::double_product_norm(f0, f1));
        if prod.0.abs() < f64::from_bits(0x3970_0000_0000_0000) {
            break;
        }
        let term = M::double_product_norm(prod, z_pair.into());
        let (next_h, err_h) = acc_h.two_sum(term.0);
        acc_h = next_h;
        acc_l += err_h + term.1;
    }
    acc_h.fast_two_sum(acc_l)
}
