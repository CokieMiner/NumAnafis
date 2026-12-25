//! Inverse sine $\arcsin x$, inverse cosine $\arccos x$, inverse secant
//! $\arccos(1/x)$, and inverse cosecant $\arcsin(1/x)$.
//!
//! Every finite in-domain operand reduces to $\arcsin z$ on $[0, 31/32)$ via
//! two compact Chebyshev tables—65 uniform degree-7 rows on $[0, 1/2]$
//! (`ARCSINE_LOW`, 5.2 KB) and 128 degree-8 rows on $[1/2, 31/32)$
//! (`ARCSINE_HIGH`, 11.3 KB, 32 per binade of $1 - z$)—or to the half-angle
//! identity $\arccos w = 2\arcsin\sqrt{(1 - w)/2}$ above $31/32$ (and on
//! $1 < |x| < 529/512$ for `acsc`/`asec`), which feeds into `ARCSINE_LOW`.
//! Binary64 uses one `two_product` and one `Fast2Sum` (binary32 uses zero
//! `two_product`s); `acos` and `asec` compute $\pi/2 - \operatorname{sign}(x) a_{0,h}$ in
//! parallel with the Estrin series so no cosine table columns are
//! stored. The proofs are in `arcsine.md`, and `arcsine.py` certifies every
//! table word and bound.

use core::hint::select_unpredictable;

use super::{Kernel, Multiplier, Root, SHIFT, Tables};

/// The bits of $2^{-5}$ above bit 47: the row of $z \in [1/2, 31/32)$ in
/// `ARCSINE_HIGH` is `(1 - z).to_bits().wrapping_sub(1) >> 47` minus this.
const UPPER_BASE: usize = 0x7f40;

/// $31/32$: the half angle applies from here.
const UPPER_LIMIT: f64 = 0.968_75;

/// $529/512$: below it `acsc` and `asec` take the half angle; from it
/// $1/|x| \le 512/529 < 31/32$.
const NEAR_LIMIT: f64 = 1.033_203_125;

/// The function an arcsine kernel evaluates.
const SINE: u8 = 0;
const COSINE: u8 = 1;
const COSECANT: u8 = 2;
const SECANT: u8 = 3;

/// Inverse sine functions of one native format.
pub trait Arcsine: Sized {
    /// $\arcsin x \in [-\pi/2, \pi/2]$ on $[-1, 1]$; NaN elsewhere.
    fn asin(self) -> Self;

    /// $\arccos x \in [0, \pi]$ on $[-1, 1]$; NaN elsewhere.
    fn acos(self) -> Self;

    /// $\arcsin(1/x)$ for $|x| \ge 1$; NaN inside $(-1, 1)$.
    fn acsc(self) -> Self;

    /// $\arccos(1/x)$ for $|x| \ge 1$; NaN inside $(-1, 1)$.
    fn asec(self) -> Self;
}

/// Each function evaluates the single-word binary64 table path on the widened
/// operand and rounds once to binary32.
impl Arcsine for f32 {
    #[inline]
    fn asin(self) -> Self {
        Binary32Arcsine::<SINE>::evaluate(self, (), ())
    }

    #[inline]
    fn acos(self) -> Self {
        Binary32Arcsine::<COSINE>::evaluate(self, (), ())
    }

    #[inline]
    fn acsc(self) -> Self {
        Binary32Arcsine::<COSECANT>::evaluate(self, (), ())
    }

    #[inline]
    fn asec(self) -> Self {
        Binary32Arcsine::<SECANT>::evaluate(self, (), ())
    }
}

impl Arcsine for f64 {
    #[inline]
    fn asin(self) -> Self {
        Binary64Arcsine::<SINE>::evaluate(self, (), ())
    }

    #[inline]
    fn acos(self) -> Self {
        Binary64Arcsine::<COSINE>::evaluate(self, (), ())
    }

    #[inline]
    fn acsc(self) -> Self {
        Binary64Arcsine::<COSECANT>::evaluate(self, (), ())
    }

    #[inline]
    fn asec(self) -> Self {
        Binary64Arcsine::<SECANT>::evaluate(self, (), ())
    }
}

/// A binary64 inverse sine function, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Arcsine<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64Arcsine<FUNCTION> {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        evaluate::<M, FUNCTION, false>(x)
    }
}

/// A binary32 inverse sine function: single-word table evaluation on the
/// widened operand, rounded once to binary32.
#[derive(Clone, Copy, Debug)]
struct Binary32Arcsine<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32Arcsine<FUNCTION> {
    type First = f32;
    type Second = ();
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "Fast path stays inside the FMA dispatcher and narrows once to binary32"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, (): (), (): ()) -> f32 {
        evaluate::<M, FUNCTION, true>(f64::from(x)) as f32
    }
}

/// NaN, $|x| \ge 1$ for $\arcsin$ and $\arccos$, and $|x| \le 1$ or
/// $|x| \ge 2^{500}$ for $\operatorname{arccsc}$ and $\operatorname{arcsec}$.
#[cold]
#[inline(never)]
fn extreme<const FUNCTION: u8>(x: f64) -> f64 {
    let [half_pi, _] = Tables::HALF_PI;
    let [pi, _] = Tables::PI;
    let unit = x.abs().to_bits() == 0x3ff0_0000_0000_0000;
    match FUNCTION {
        _ if x.is_nan() => x + x,
        SINE | COSECANT if unit => half_pi.copysign(x),
        COSINE | SECANT if unit => {
            if x > 0.0 {
                0.0
            } else {
                pi
            }
        }
        SINE | COSINE => f64::NAN,
        _ if x.abs() < 1.0 => f64::NAN,
        // |x| >= 2^500: arcsin(1/x) = 1/x and arccos(1/x) = pi/2 - 1/x within
        // a relative 2^-1000.
        COSECANT => 1.0 / x,
        _ => half_pi,
    }
}

/// Unified binary64/binary32 inverse-sine evaluation dispatching cleanly
/// between $[0, 1/2)$, $[1/2, 31/32)$, and the half-angle branch.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn evaluate<M: Multiplier, const FUNCTION: u8, const NARROW: bool>(x: f64) -> f64 {
    let magnitude = x.abs();
    if FUNCTION == SINE || FUNCTION == COSINE {
        if magnitude < 0.5 {
            if NARROW {
                eval_narrow::<M, FUNCTION, false, false, false>(magnitude, 0.0, x)
            } else {
                eval_wide::<M, FUNCTION, false, false, false>(magnitude, 0.0, x)
            }
        } else if magnitude < UPPER_LIMIT {
            if NARROW {
                eval_narrow::<M, FUNCTION, true, false, false>(magnitude, 0.0, x)
            } else {
                eval_wide::<M, FUNCTION, true, false, false>(magnitude, 0.0, x)
            }
        } else if magnitude < 1.0 {
            let half = M::mul_add(-0.5, magnitude, 0.5);
            let root = Root::sqrt(half);
            let root_low = M::exact_mul_add(-root, root, half) * (0.5 / root);
            if NARROW {
                eval_narrow::<M, FUNCTION, false, true, true>(root, root_low, x)
            } else {
                eval_wide::<M, FUNCTION, false, true, true>(root, root_low, x)
            }
        } else {
            extreme::<FUNCTION>(x)
        }
    } else if magnitude > 1.0 && (NARROW || magnitude.to_bits() < 0x5f30_0000_0000_0000) {
        if NARROW && !magnitude.is_finite() {
            return extreme::<FUNCTION>(x);
        }
        if magnitude >= 2.0 {
            let inverse = 1.0 / magnitude;
            let inverse_low = M::exact_mul_add(-inverse, magnitude, 1.0) * inverse;
            if NARROW {
                eval_narrow::<M, FUNCTION, false, true, false>(inverse, inverse_low, x)
            } else {
                eval_wide::<M, FUNCTION, false, true, false>(inverse, inverse_low, x)
            }
        } else if magnitude >= NEAR_LIMIT {
            let inverse = 1.0 / magnitude;
            let inverse_low = M::exact_mul_add(-inverse, magnitude, 1.0) * inverse;
            if NARROW {
                eval_narrow::<M, FUNCTION, true, true, false>(inverse, inverse_low, x)
            } else {
                eval_wide::<M, FUNCTION, true, true, false>(inverse, inverse_low, x)
            }
        } else {
            let num = magnitude - 1.0;
            let denom = magnitude + magnitude;
            let inv = 1.0 / denom;
            let u = num * inv;
            let u_low = M::exact_mul_add(-u, denom, num) * inv;
            let root = Root::sqrt(u);
            let root_low = (M::exact_mul_add(-root, root, u) + u_low) * (0.5 / root);
            if NARROW {
                eval_narrow::<M, FUNCTION, false, true, true>(root, root_low, x)
            } else {
                eval_wide::<M, FUNCTION, false, true, true>(root, root_low, x)
            }
        }
    } else {
        extreme::<FUNCTION>(x)
    }
}

/// Look up `(h, [a0_h, a0_l, b1_h, b1_l, b2, ..., b8])` in `ARCSINE_LOW`
/// (`HIGH = false`, `b8 = 0`) or `ARCSINE_HIGH` (`HIGH = true`).
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn fetch_row<M: Multiplier, const HIGH: bool>(z: f64) -> (f64, [f64; 11]) {
    if HIGH {
        let complement = 1.0 - z;
        let complement_bits = complement.to_bits().wrapping_sub(1);
        let row = usize::try_from(complement_bits >> 47)
            .unwrap_or(UPPER_BASE)
            .wrapping_sub(UPPER_BASE)
            & 127;
        let step = f64::from_bits(((complement_bits >> 46) | 1) << 46) - complement;
        (
            step,
            Tables::ARCSINE_HIGH.get(row).copied().unwrap_or_default(),
        )
    } else {
        let shifted = M::mul_add(z, 128.0, SHIFT);
        let row = usize::try_from(shifted.to_bits().wrapping_sub(SHIFT.to_bits()))
            .unwrap_or(0)
            .min(64);
        let step = M::mul_add(shifted - SHIFT, -0.007_812_5, z);
        let [a0_h, a0_l, b1_h, b1_l, b2, b3, b4, b5, b6, b7] =
            Tables::ARCSINE_LOW.get(row).copied().unwrap_or_default();
        (step, [a0_h, a0_l, b1_h, b1_l, b2, b3, b4, b5, b6, b7, 0.0])
    }
}

/// Single-word binary64 table evaluation for binary32 (zero `two_product`s),
/// with a 5-term odd Taylor polynomial below $1/32$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_narrow<
    M: Multiplier,
    const FUNCTION: u8,
    const HIGH: bool,
    const LOW: bool,
    const HALF_ANGLE: bool,
>(
    z: f64,
    z_low: f64,
    x: f64,
) -> f64 {
    let is_cosine = FUNCTION == COSINE || FUNCTION == SECANT;
    if !HIGH && z < 0.031_25 {
        let u = z * z;
        let poly = (z * u)
            * M::mul_add(
                u,
                M::mul_add(
                    u,
                    M::mul_add(u, M::mul_add(u, 63.0 / 2816.0, 35.0 / 1152.0), 5.0 / 112.0),
                    3.0 / 40.0,
                ),
                1.0 / 6.0,
            );
        let tail = if LOW {
            M::mul_add(M::mul_add(0.5, u, 1.0), z_low, poly)
        } else {
            poly
        };
        if HALF_ANGLE {
            return complete_half::<FUNCTION>(z, tail, x);
        }
        if is_cosine {
            let sign = 1.0_f64.copysign(x);
            let [half_pi, half_pi_low] = Tables::HALF_PI;
            let sz = z * sign;
            let diff = half_pi - sz;
            return diff + (half_pi_low + M::mul_add(-tail, sign, (half_pi - diff) - sz));
        }
        return (z + tail).copysign(x);
    }

    let (h, [a0_h, a0_l, b1_h, _, b2, b3, b4, b5, b6, b7, b8]) = fetch_row::<M, HIGH>(z);
    let h2 = h * h;
    let h4 = h2 * h2;
    let hi_rest = if HIGH {
        M::mul_add(h2, b8, M::mul_add(h, b7, b6))
    } else {
        M::mul_add(h, b7, b6)
    };
    let rest = M::mul_add(
        h4,
        hi_rest,
        M::mul_add(h2, M::mul_add(h, b5, b4), M::mul_add(h, b3, b2)),
    );
    if HALF_ANGLE {
        let base = if LOW {
            M::mul_add(b1_h, z_low, a0_l)
        } else {
            a0_l
        };
        return complete_half::<FUNCTION>(a0_h, M::mul_add(h, b1_h, M::mul_add(h2, rest, base)), x);
    }
    if is_cosine {
        let sign = 1.0_f64.copysign(x);
        let [half_pi, half_pi_low] = Tables::HALF_PI;
        let s_a0 = a0_h * sign;
        let anchor = half_pi - s_a0;
        let anchor_low = half_pi_low + M::mul_add(-a0_l, sign, (half_pi - anchor) - s_a0);
        let base = if LOW { b1_h * z_low } else { 0.0 };
        let tail = M::mul_add(h, b1_h, M::mul_add(h2, rest, base));
        anchor + M::mul_add(-tail, sign, anchor_low)
    } else {
        let base = if LOW {
            M::mul_add(b1_h, z_low, a0_l)
        } else {
            a0_l
        };
        (a0_h + M::mul_add(h, b1_h, M::mul_add(h2, rest, base))).copysign(x)
    }
}

/// Double-word binary64 table evaluation (one `two_product`, one `Fast2Sum`),
/// with parallel $\pi/2 - \operatorname{sign}(x) a_{0,h}$ anchor for cosine.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn eval_wide<
    M: Multiplier,
    const FUNCTION: u8,
    const HIGH: bool,
    const LOW: bool,
    const HALF_ANGLE: bool,
>(
    z: f64,
    z_low: f64,
    x: f64,
) -> f64 {
    let (h, [a0_h, a0_l, b1_h, b1_l, b2, b3, b4, b5, b6, b7, b8]) = fetch_row::<M, HIGH>(z);
    let h2 = h * h;
    let h4 = h2 * h2;
    let (prod, prod_err) = M::two_product(b1_h, h);
    let hi_series = if HIGH {
        M::mul_add(h2, M::mul_add(h, b8, b7), M::mul_add(h, b6, b5))
    } else {
        M::mul_add(h2, b7, M::mul_add(h, b6, b5))
    };
    let lo_series = M::mul_add(h2, M::mul_add(h, b4, b3), M::mul_add(h, b2, b1_l));
    let series = M::mul_add(h4, hi_series, lo_series);
    let extra = if LOW {
        M::mul_add(
            M::mul_add(h, M::mul_add(3.0 * b3, h, b2 + b2), b1_h),
            z_low,
            prod_err,
        )
    } else {
        prod_err
    };
    if HALF_ANGLE {
        let high = a0_h + prod;
        let err = extra + (a0_l + ((a0_h - high) + prod));
        return complete_half::<FUNCTION>(high, M::mul_add(h, series, err), x);
    }
    if FUNCTION == COSINE || FUNCTION == SECANT {
        let sign = 1.0_f64.copysign(x);
        let [half_pi, half_pi_low] = Tables::HALF_PI;
        let s_a0 = a0_h * sign;
        let anchor = half_pi - s_a0;
        let anchor_low = half_pi_low + M::mul_add(-a0_l, sign, (half_pi - anchor) - s_a0);
        let s_prod = prod * sign;
        let high = anchor - s_prod;
        let tail = M::mul_add(h, series, extra);
        high + M::mul_add(-tail, sign, ((anchor - high) - s_prod) + anchor_low)
    } else {
        let high = a0_h + prod;
        let err = extra + (a0_l + ((a0_h - high) + prod));
        (high + M::mul_add(h, series, err)).copysign(x)
    }
}

/// From $\arcsin y \approx \text{high} + \text{low}$ on the half-angle branch:
/// $\operatorname{sign}(x)(\pi/2 - 2(\text{high} + \text{low}))$ for
/// $\arcsin$/$\operatorname{arccsc}$, or $|\text{base} - 2(\text{high} + \text{low})|$ with
/// $\text{base} \in \lbrace 0, \pi\rbrace$ selected branchlessly by
/// the sign of `x` for $\arccos$/$\operatorname{arcsec}$.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn complete_half<const FUNCTION: u8>(high: f64, low: f64, x: f64) -> f64 {
    let is_cosine = FUNCTION == COSINE || FUNCTION == SECANT;
    let [base, base_low] = if is_cosine {
        let [pi_high, pi_low] = Tables::PI;
        let negative = (x.to_bits() >> 63) != 0;
        [
            select_unpredictable(negative, pi_high, 0.0),
            select_unpredictable(negative, pi_low, 0.0),
        ]
    } else {
        Tables::HALF_PI
    };
    let step = -(high + high);
    let sum = base + step;
    let value = sum + (base_low + (((base - sum) + step) - (low + low)));
    if is_cosine {
        value.abs()
    } else {
        value.copysign(x)
    }
}
