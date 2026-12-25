//! The complex power where the terms of the exponent exceed the cold path of
//! `complex_power_wide.rs`, from $\ln z/\pi$ in fixed point.
//!
//! Low-level 20-word ($2^{-1216}$) and 88-word ($2^{-4544}$) fixed-point
//! arithmetic, $\ln|z|/\pi$, and $\arg z/\pi$ live in `fixed_arithmetic.rs`
//! (`FixedWord`). `FixedPower` accumulates $A/\pi$ and $B/\pi$ into 88-word
//! windows and exponentiates them: away from multiples of $\pi/2$, $B$ reduces
//! modulo $2\pi$ to `Angle`; within $2^{-58}\pi$ of a multiple of $\pi/2$,
//! $\sin(\pi\Delta) = \pi\Delta$ is extracted as a `Wide` value and its
//! exponent folded into $A/\pi$ via $\ln 2/\pi$ before `Power::cold_product`.
//! The proof is in `complex_power_fixed.md`, and `complex_power_fixed.py`
//! generates the tables and certifies the error sums.

use crate::types::Complex;

use super::{Angle, Binary, FixedWord, Multiplier, NATURAL_BASE, Power, Tables, Wide};

/// A double-word base $2^s((x + x_{l}) + i(y + y_{l}))$ with its exponent factors.
type Base<'factors> = ((f64, f64), (f64, f64), i64, &'factors [(f64, f64)]);

/// Shifted real window and normalized sine pair for the minor near-quarter component.
type QuarterMinor = Option<([u64; FixedWord::WINDOW_WORDS], (f64, f64))>;

/// The windows of $A/\pi$ and $B/\pi$ for the complex exponential in fixed point.
#[derive(Clone, Copy, Debug)]
pub struct FixedPower {
    real: [u64; FixedWord::WINDOW_WORDS],
    imaginary: [u64; FixedWord::WINDOW_WORDS],
}

impl FixedPower {
    /// $\exp(\sum_{j}\sum_{k} w_{jk}\ln z_{j} + \sum_{l} 2^{\sigma_{l}}v_{l})$
    /// for finite nonzero double-word bases
    /// $z_{j} = 2^{s_{j}}((x_{j} + x_{j, l}) + i(y_{j} + y_{j, l}))$ and finite
    /// $w_{jk} = c_{jk} + id_{jk}$ and $v_{l} = a_{l} + ib_{l}$.
    /// Both accumulation APIs use the budgets in `complex_power_fixed.md`.
    /// A zero factor $\cos B$ or $\sin B$ gives $+0$. Within
    /// $0.5$ ULP $+ 2^{-4}$ ULP(S) ($0.75$ ULP $+ 2^{-4}$ ULP(S) for a subnormal
    /// component).
    #[expect(
        clippy::inline_always,
        reason = "FP tail stays inside the caller's FMA-enabled cold dispatcher"
    )]
    #[inline(always)]
    pub fn exponential<M: Multiplier>(
        bases: &[Base<'_>],
        terms: &[(f64, f64, i64)],
    ) -> Complex<f64> {
        Self::from_parts(bases, terms).finish::<M>()
    }

    /// Unrounded `[Wide; 2]` counterpart of `exponential` for $|A| < 1000$,
    /// saturating the `Wide` exponent to $\pm 2048$ beyond $|A| \ge 1000$.
    #[expect(
        clippy::inline_always,
        reason = "FP tail stays inside the caller's FMA-enabled cold dispatcher"
    )]
    #[inline(always)]
    pub fn exponential_wide<M: Multiplier>(
        bases: &[Base<'_>],
        terms: &[(f64, f64, i64)],
    ) -> [Wide; 2] {
        Self::from_parts(bases, terms).finish_wide::<M>()
    }

    /// Accumulate all bases and additive terms into a fresh fixed-point window.
    #[cold]
    #[inline(never)]
    fn from_parts(bases: &[Base<'_>], terms: &[(f64, f64, i64)]) -> Self {
        let mut power = Self::new();
        for &(x, y, shift, factors) in bases {
            power.base(x, y, shift, factors);
        }
        for &(a, b, shift) in terms {
            power.term(a, b, shift);
        }
        power
    }

    /// Start an empty exponent sum.
    pub const fn new() -> Self {
        Self {
            real: FixedWord::WINDOW_ZERO,
            imaginary: FixedWord::WINDOW_ZERO,
        }
    }

    /// Add the logarithm of a base times each of its factors.
    pub fn base(&mut self, x: (f64, f64), y: (f64, f64), shift: i64, factors: &[(f64, f64)]) {
        let neg_y = y.0.is_sign_negative();
        let y_abs = (y.0.abs(), if y.0 < 0.0 { -y.1 } else { y.1 });
        let (lambda, lambda_tail, tail_shift) = FixedWord::logarithm(x, y_abs, shift);
        let (quarters, arc, arc_shift, arc_sub) = FixedWord::angle(x, y_abs);
        let arc_neg = arc_sub ^ neg_y;
        for &(c, d) in factors {
            self.real = FixedWord::accumulate(&self.real, c, &lambda, 0, false);
            self.real = FixedWord::accumulate(&self.real, c, &lambda_tail, tail_shift, false);
            if quarters != 0 {
                let quarter_shift = i64::from(quarters) - 2;
                self.real =
                    FixedWord::accumulate(&self.real, d, &FixedWord::ONE, quarter_shift, !neg_y);
                self.imaginary = FixedWord::accumulate(
                    &self.imaginary,
                    c,
                    &FixedWord::ONE,
                    quarter_shift,
                    neg_y,
                );
            }
            self.real = FixedWord::accumulate(&self.real, d, &arc, arc_shift, !arc_neg);
            self.imaginary = FixedWord::accumulate(&self.imaginary, c, &arc, arc_shift, arc_neg);
            self.imaginary = FixedWord::accumulate(&self.imaginary, d, &lambda, 0, false);
            self.imaginary =
                FixedWord::accumulate(&self.imaginary, d, &lambda_tail, tail_shift, false);
        }
    }

    /// Add $2^{\sigma}(a+ib)$ to the exponent.
    pub fn term(&mut self, a: f64, b: f64, shift: i64) {
        let [inverse, ..] = Tables::REDUCTION_TURNS;
        self.real = FixedWord::accumulate(&self.real, a, inverse, shift, false);
        self.imaginary = FixedWord::accumulate(&self.imaginary, b, inverse, shift, false);
    }

    /// Add $\pi C(a + ib)$ to the exponent (`None` uses $C = 1$, i.e. $\pi(a + ib)$).
    pub fn pi_scaled(&mut self, a: f64, b: f64, constant: Option<&[u64; FixedWord::WORDS]>) {
        let scale = constant.unwrap_or(&FixedWord::ONE);
        self.real = FixedWord::accumulate(&self.real, a, scale, 0, false);
        self.imaginary = FixedWord::accumulate(&self.imaginary, b, scale, 0, false);
    }

    /// Exponentiate the accumulated sum, folding $\pi\Delta$ into $A/\pi$ when
    /// $B/\pi = q/2 + \Delta$ lies within $2^{-58}$ of a half-integer.
    #[expect(
        clippy::inline_always,
        reason = "FP tail stays inside the caller's FMA-enabled cold dispatcher"
    )]
    #[inline(always)]
    pub fn finish<M: Multiplier>(&self) -> Complex<f64> {
        let (growth, growth_low) = exponent::<M>(&self.real);
        if let Some((q, major_neg, minor_part)) = quarter_parts::<M>(&self.real, &self.imaginary) {
            let major_sign = if major_neg { (-1.0, 0.0) } else { (1.0, 0.0) };
            let [_, major] = Power::cold_product::<M, NATURAL_BASE>(
                growth,
                growth_low,
                [(0.0, 0.0), major_sign],
                [0, 0],
            );
            let minor = if let Some((shifted_real, unit_sin)) = minor_part {
                let (mg, mg_low) = exponent::<M>(&shifted_real);
                Power::cold_product::<M, NATURAL_BASE>(mg, mg_low, [unit_sin, (0.0, 0.0)], [0, 0])
                    [0]
            } else {
                0.0
            };
            return if q & 1 == 0 {
                Complex {
                    re: major,
                    im: minor,
                }
            } else {
                Complex {
                    re: minor,
                    im: major,
                }
            };
        }
        let [sine, cosine] = turns::<M>(&self.imaginary).sine_cosine::<M>();
        let [im, re] =
            Power::cold_product::<M, NATURAL_BASE>(growth, growth_low, [sine, cosine], [0, 0]);
        Complex {
            re: if cosine.0 == 0.0 { 0.0 } else { re },
            im: if sine.0 == 0.0 { 0.0 } else { im },
        }
    }

    /// Exponentiate the accumulated sum with the range of `exponential_wide`.
    #[expect(
        clippy::inline_always,
        reason = "FP tail stays inside the caller's FMA-enabled cold dispatcher"
    )]
    #[inline(always)]
    pub fn finish_wide<M: Multiplier>(&self) -> [Wide; 2] {
        let exp_w = exp_from_window::<M>(&self.real);
        if let Some((q, major_neg, minor_part)) = quarter_parts::<M>(&self.real, &self.imaginary) {
            let major = if major_neg { exp_w.negated() } else { exp_w };
            let minor = if let Some((shifted_real, unit_sin)) = minor_part {
                exp_from_window::<M>(&shifted_real).times::<M>(Wide::new(unit_sin, 0))
            } else {
                Wide::new((0.0, 0.0), 0)
            };
            return if q & 1 == 0 {
                [major, minor]
            } else {
                [minor, major]
            };
        }
        let [sine, cosine] = turns::<M>(&self.imaginary).sine_cosine::<M>();
        [
            exp_w.times::<M>(Wide::new(cosine, 0)),
            exp_w.times::<M>(Wide::new(sine, 0)),
        ]
    }

    /// The rounded real exponent before exponentiation. Large magnitudes
    /// saturate; near zero this keeps the small difference of logarithms.
    #[expect(
        clippy::inline_always,
        reason = "FP tail stays inside the caller's FMA-enabled cold dispatcher"
    )]
    #[inline(always)]
    pub fn real_exponent<M: Multiplier>(&self) -> f64 {
        exponent::<M>(&self.real).0
    }

    /// Unclamped real exponent $A$ as a `Wide` (106-bit accuracy across the
    /// full 1088-bit integer window of $A/\pi$).
    #[expect(
        clippy::inline_always,
        reason = "FP tail stays inside the caller's FMA-enabled cold dispatcher"
    )]
    #[inline(always)]
    pub fn real_exponent_wide<M: Multiplier>(&self) -> Wide {
        let high = self.real.get(..FixedWord::INT_WORD).unwrap_or(&[]);
        let whole = self.real.get(FixedWord::INT_WORD).copied().unwrap_or(0);
        let sign = (whole.cast_signed() >> 63).cast_unsigned();
        if high.iter().all(|word| *word == sign) && whole.cast_signed().unsigned_abs() < 1 << 20 {
            return Wide::new(exponent::<M>(&self.real), 0);
        }
        let negative = self.real[0] >> 63 != 0;
        let mag = if negative {
            FixedWord::add(&FixedWord::WINDOW_ZERO, &self.real, true)
        } else {
            self.real
        };
        FixedWord::top_signed_mantissa(&mag, negative).map_or_else(
            || Wide::new((0.0, 0.0), 0),
            |(mantissa, pos, lz)| {
                let exp = 64 * (i64::try_from(FixedWord::INT_WORD).unwrap_or(0) - pos) - lz - 63;
                Wide::new(mantissa, exp).times::<M>(Wide::new(Tables::PI.into(), 0))
            },
        )
    }

    /// Reduce the phase to a quarter turn and a residual of magnitude at most $33\pi/128$.
    /// The error in radians is below $2^{-100}$ before circular evaluation.
    #[expect(
        clippy::inline_always,
        reason = "FP tail stays inside the caller's FMA-enabled cold dispatcher"
    )]
    #[inline(always)]
    pub fn phase_quadrant<M: Multiplier>(&self) -> (i32, Wide) {
        let Angle { index, high, low } = turns::<M>(&self.imaginary);
        let grid_index = i32::try_from(index).unwrap_or(0);
        let quarter = (grid_index + 16) >> 5;
        let steps = Wide::new((f64::from(grid_index - 32 * quarter), 0.0), -6);
        let residual = steps.times::<M>(Wide::new(Tables::PI.into(), 0));
        (quarter & 3, residual.plus(Wide::new((high, low), 0)))
    }
}

/// Near-quarter angle decomposition $B/\pi = q/2 + \Delta$ for
/// $|\Delta| < 2^{-58}$, returning `(q, major_neg, minor_part)`.
#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::inline_always,
    reason = "|e_sin| < 2^13 converts exactly to f64; stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn quarter_parts<M: Multiplier>(
    real: &[u64; FixedWord::WINDOW_WORDS],
    imaginary: &[u64; FixedWord::WINDOW_WORDS],
) -> Option<(u64, bool, QuarterMinor)> {
    let whole = imaginary.get(FixedWord::INT_WORD).copied().unwrap_or(0);
    let f0 = imaginary.get(FixedWord::INT_WORD + 1).copied().unwrap_or(0);
    let rem_high = f0 << 1;
    if rem_high >> 7 != 0 && (!rem_high) >> 7 != 0 {
        return None;
    }
    let negative = (f0 >> 62) & 1 != 0;
    let q = (((whole & 1) << 1) | (f0 >> 63)).wrapping_add(u64::from(negative)) & 3;
    let mut mag = [0_u64; FixedWord::WINDOW_FRAC];
    for (slot, &word) in mag
        .iter_mut()
        .zip(imaginary.iter().skip(FixedWord::INT_WORD + 1))
    {
        *slot = word;
    }
    mag[0] &= (1_u64 << 62) - 1;
    if negative {
        mag = FixedWord::add(&[0; FixedWord::WINDOW_FRAC], &mag, true);
        mag[0] &= (1_u64 << 62) - 1;
    }
    let major_neg = matches!(q, 2 | 3);
    let minor_neg = matches!(q, 1 | 2);
    let minor_part = FixedWord::top_signed_mantissa(&mag, negative).map(|(mantissa, pos, lz)| {
        let delta_exp = -64 * pos - lz - 127;
        let sin_w = Wide::new(mantissa, delta_exp).times::<M>(Wide::new(Tables::PI.into(), 0));
        let s_sin = if minor_neg { sin_w.negated() } else { sin_w };
        let e_sin = s_sin.exponent();
        let [_, binary, _] = Tables::REDUCTION_TURNS;
        let shifted_real = FixedWord::accumulate(real, e_sin as f64, binary, 0, false);
        (shifted_real, s_sin.pair(-e_sin))
    });
    Some((q, major_neg, minor_part))
}

/// $e^{A}$ as `Wide` for $|A| < 1000$, saturating to $2^{\pm 2048}$ beyond.
#[expect(
    clippy::inline_always,
    reason = "FP tail stays inside the caller's FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn exp_from_window<M: Multiplier>(window: &[u64; FixedWord::WINDOW_WORDS]) -> Wide {
    let (growth, growth_low) = exponent::<M>(window);
    if growth.abs() >= 1000.0 {
        return Wide::new((1.0, 0.0), if growth > 0.0 { 2048 } else { -2048 });
    }
    let reduced = Power::reduce_sum::<M>(growth, growth_low);
    let base = f64::from_bits(reduced.table);
    Wide::new((base, base * reduced.tail), reduced.exponent)
}

/// The double word of $A$ from the window of $A/\pi$: beyond $2^{20}$,
/// $\pm 2^{24}$, which `Power::cold_product` clamps to an overflow or a zero.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::inline_always,
    reason = "Rounded values below 2^84 convert exactly; stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn exponent<M: Multiplier>(window: &[u64; FixedWord::WINDOW_WORDS]) -> (f64, f64) {
    let high = window.get(..FixedWord::INT_WORD).unwrap_or(&[]);
    let whole = window.get(FixedWord::INT_WORD).copied().unwrap_or(0);
    let first = window.get(FixedWord::INT_WORD + 1).copied().unwrap_or(0);
    let second = window.get(FixedWord::INT_WORD + 2).copied().unwrap_or(0);
    let integer = whole.cast_signed();
    let sign = (integer >> 63).cast_unsigned();
    if high.iter().any(|word| *word != sign) || integer.unsigned_abs() >= 1 << 20 {
        let top = high.first().copied().unwrap_or(0);
        let huge = f64::from_bits(0x4170_0000_0000_0000);
        return (if top >> 63 == 0 { huge } else { -huge }, 0.0);
    }
    let value = (i128::from(integer) << 64) | i128::from(first);
    let leading = value as f64;
    let rest = (value - leading as i128) as f64 + (second as f64).scale(-64);
    Wide::new((leading, rest), -64)
        .times::<M>(Wide::new(Tables::PI.into(), 0))
        .pair(0)
}

/// The angle $B$ from the window of $B/\pi$: $64B/\pi$ modulo 128 from bit 0
/// of the integer word and the fraction, its nearest integer $k$, and
/// $y = f\pi/64$ for the fraction $f \in [-1/2, 1/2)$ less it, at $2^{-127}$.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::inline_always,
    reason = "Rounded values below 2^126 convert exactly; stays inside the FMA-enabled cold dispatcher"
)]
#[inline(always)]
fn turns<M: Multiplier>(window: &[u64; FixedWord::WINDOW_WORDS]) -> Angle {
    let whole = window.get(FixedWord::INT_WORD).copied().unwrap_or(0);
    let first = window.get(FixedWord::INT_WORD + 1).copied().unwrap_or(0);
    let second = window.get(FixedWord::INT_WORD + 2).copied().unwrap_or(0);
    let third = window.get(FixedWord::INT_WORD + 3).copied().unwrap_or(0);
    let integer = ((whole & 1) << 6) | (first >> 58);
    let fraction = (u128::from(first) << 70) | (u128::from(second) << 6) | u128::from(third >> 58);
    let half = fraction.cast_signed() >> 1;
    let leading = half as f64;
    let trailing = (half - leading as i128) as f64;
    let scale = f64::from_bits(0x3800_0000_0000_0000);
    let (high, low) = (leading * scale, trailing * scale);
    let [spacing, spacing_low] = Tables::REDUCTION_SPACING;
    let (prod, error) = M::two_product(high, spacing);
    let rest = error + M::mul_add(low, spacing, high * spacing_low);
    let head = prod + rest;
    Angle {
        index: usize::try_from((integer + u64::from(fraction >> 127 != 0)) & 127).unwrap_or(0),
        high: head,
        low: (prod - head) + rest,
    }
}
