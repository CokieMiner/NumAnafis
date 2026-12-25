//! Inverse hyperbolic tangent $\operatorname{atanh} x$ and cotangent
//! $\operatorname{atanh}(1/x)$.
//!
//! Both are $\pm\operatorname{atanh} z$ for some $z \in [0, 31/32)$, or half a
//! logarithm beyond. Below $1/32$, $\operatorname{atanh} z = z + z^3 p(z^2)$
//! with a degree-4 polynomial; above, the Taylor series of degree 9 at the
//! center $c$ of a row of `AREA_TANGENT_TABLE`: 16 rows per binade of $z$ below
//! $1/2$ and 32 per binade of $1 - z$ above, selected by the bits of $z$ or
//! $1 - z$ as in `arcsine.rs`. From $31/32$ on,
//! $\operatorname{atanh} x = \ln(2/(1 - x) - 1)/2$ and
//! $\operatorname{atanh}(1/x) = \ln(2/(x - 1) + 1)/2$, the quotient a double
//! word from one division and its logarithm from the reduction of `log.rs`
//! with the low-word correction of $\ln(1 + x)$. The proofs are in
//! `area_tangent.md`, and `area_tangent.py` certifies the tables and the error
//! sums.

use core::hint::select_unpredictable;

use super::{Kernel, Multiplier, NATURAL_LOGARITHM, Reduction, Tables};

/// The bits of $1/32$ above bit 48: the row of $z \in [1/32, 1/2)$ is the
/// word of $z$ shifted by 48, less this.
const LOWER_BASE: usize = 0x3fa0;

/// The bits of $2^{-5}$ above bit 47, less the 64 rows below $1/2$: the row of
/// $z \in [1/2, 31/32)$ is the word of $1 - z$, less one, shifted by 47, less
/// this.
const UPPER_BASE: usize = 0x7f40 - 64;

/// The last row of `AREA_TANGENT_TABLE`.
const LAST: usize = 191;

/// $31/32$: the logarithm applies from here.
const UPPER_LIMIT: f64 = 0.968_75;

/// $529/512$: below it `acoth` takes the logarithm directly without dividing;
/// from it $1/|x| \le 512/529 < 31/32$.
const NEAR_LIMIT: f64 = 1.033_203_125;

/// $2^{500}$: beyond it $\operatorname{atanh}(1/x)$ is $1/x$ within a relative
/// $2^{-1000}$.
const HUGE: f64 = f64::from_bits(0x5f30_0000_0000_0000);

/// The function an inverse hyperbolic tangent kernel evaluates.
const TANGENT: u8 = 0;
const COTANGENT: u8 = 1;

/// Inverse hyperbolic tangent functions of one native format.
pub trait AreaTangent: Sized {
    /// $\operatorname{atanh} x$, odd, $\pm\infty$ at $\pm 1$; NaN outside
    /// $[-1, 1]$.
    fn atanh(self) -> Self;

    /// $\operatorname{atanh}(1/x)$, odd, $\pm\infty$ at $\pm 1$ and $\pm 0$ at
    /// $\pm\infty$; NaN inside $(-1, 1)$.
    fn acoth(self) -> Self;
}

/// Each function rounds the binary64 value of the widened operand once to
/// binary32.
impl AreaTangent for f32 {
    #[inline]
    fn atanh(self) -> Self {
        Binary32AreaTangent::<TANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn acoth(self) -> Self {
        Binary32AreaTangent::<COTANGENT>::evaluate(self, (), ())
    }
}

impl AreaTangent for f64 {
    #[inline]
    fn atanh(self) -> Self {
        Binary64AreaTangent::<TANGENT>::evaluate(self, (), ())
    }

    #[inline]
    fn acoth(self) -> Self {
        Binary64AreaTangent::<COTANGENT>::evaluate(self, (), ())
    }
}

/// A binary64 inverse hyperbolic tangent function, instantiated per
/// `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64AreaTangent<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary64AreaTangent<FUNCTION> {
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
        let magnitude = x.abs();
        if FUNCTION == TANGENT {
            if magnitude < UPPER_LIMIT {
                let (high, low) = Tangent::of::<M, false, false>(magnitude, 0.0);
                (high + low).copysign(x)
            } else if magnitude < 1.0 {
                // ln(2/m - 1)/2 with m = 1 - |x| exact (Sterbenz).
                Tangent::logarithm::<M>(1.0 - magnitude, -1.0).copysign(x)
            } else {
                extreme::<FUNCTION>(x)
            }
        } else if magnitude > 1.0 && magnitude < HUGE {
            if magnitude >= NEAR_LIMIT {
                let inverse = 1.0 / magnitude;
                // 1/|x| as a double word.
                let inverse_low = M::exact_mul_add(-inverse, magnitude, 1.0) * inverse;
                let (high, low) = Tangent::of::<M, true, false>(inverse, inverse_low);
                (high + low).copysign(x)
            } else {
                // ln(2/d + 1)/2 with d = |x| - 1 exact (Sterbenz).
                Tangent::logarithm::<M>(magnitude - 1.0, 1.0).copysign(x)
            }
        } else {
            extreme::<FUNCTION>(x)
        }
    }
}

/// A binary32 inverse hyperbolic tangent function: the binary64 kernel on the
/// widened operand, rounded once to binary32.
#[derive(Clone, Copy, Debug)]
struct Binary32AreaTangent<const FUNCTION: u8>;

impl<const FUNCTION: u8> Kernel for Binary32AreaTangent<FUNCTION> {
    type First = f32;
    type Second = ();
    type Third = ();
    type Output = f32;

    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Narrowing rounds the binary64 value to nearest binary32"
    )]
    #[expect(
        clippy::inline_always,
        reason = "The fast path is compiled inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f32, (): (), (): ()) -> f32 {
        let wide = f64::from(x);
        let magnitude = wide.abs();
        let value = if FUNCTION == TANGENT {
            if magnitude < UPPER_LIMIT {
                let (high, low) = Tangent::of::<M, false, true>(magnitude, 0.0);
                (high + low).copysign(wide)
            } else if magnitude < 1.0 {
                Tangent::logarithm::<M>(1.0 - magnitude, -1.0).copysign(wide)
            } else {
                extreme::<FUNCTION>(wide)
            }
        } else if magnitude > 1.0 && magnitude < f64::INFINITY {
            if magnitude >= NEAR_LIMIT {
                let inverse = 1.0 / magnitude;
                let inverse_low = M::exact_mul_add(-inverse, magnitude, 1.0) * inverse;
                let (high, low) = Tangent::of::<M, true, true>(inverse, inverse_low);
                (high + low).copysign(wide)
            } else {
                Tangent::logarithm::<M>(magnitude - 1.0, 1.0).copysign(wide)
            }
        } else {
            extreme::<FUNCTION>(wide)
        };
        value as f32
    }
}

/// NaN, $|x| \ge 1$ for $\operatorname{atanh}$, and $|x| \le 1$ or
/// $|x| \ge 2^{500}$ for $\operatorname{acoth}$.
#[cold]
#[inline(never)]
fn extreme<const FUNCTION: u8>(x: f64) -> f64 {
    let magnitude = x.abs();
    if x.is_nan() {
        x + x
    } else if magnitude.to_bits() == 0x3ff0_0000_0000_0000 {
        f64::INFINITY.copysign(x)
    } else if FUNCTION == COTANGENT && magnitude >= HUGE {
        // 1/x is a zero for an infinity, and within a relative 2^-1000 of
        // atanh(1/x) from 2^500 on.
        1.0 / x
    } else {
        f64::NAN
    }
}

/// $\operatorname{atanh} z$ for $z \in [0, 31/32)$ and the logarithmic form.
#[derive(Clone, Copy, Debug)]
struct Tangent;

impl Tangent {
    /// An unevaluated sum for $\operatorname{atanh}(z + z_{l})$ ($z_{l}$ only
    /// when `LOW`), $0 \le z < 31/32$. When `NARROW`, omits `two_product`,
    /// `Fast2Sum`, `slope_low`, and $b_{9}$ for `Binary32AreaTangent` (pre-add
    /// error $< 0.19u$, `area_tangent.py`).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn of<M: Multiplier, const LOW: bool, const NARROW: bool>(z: f64, z_low: f64) -> (f64, f64) {
        if z < 0.031_25 {
            let square = z * z;
            let [c0, c1, c2, c3, c4] = Tables::AREA_TANGENT_SERIES;
            let fourth = square * square;
            let series = M::mul_add(
                fourth * fourth,
                c4,
                M::mul_add(
                    fourth,
                    M::mul_add(square, c3, c2),
                    M::mul_add(square, c1, c0),
                ),
            );
            // z_l times the slope at z, 1 + z^2 to first order.
            let low = if LOW {
                M::mul_add(z * square, series, M::mul_add(square, z_low, z_low))
            } else {
                (z * square) * series
            };
            (z, low)
        } else {
            // The row and its center c, selected without a branch, and
            // h = z - c, exact (Sterbenz), as in `arcsine.rs`.
            let bits = z.to_bits();
            let complement = 1.0 - z;
            let complement_bits = complement.to_bits().wrapping_sub(1);
            let index = select_unpredictable(
                bits < 0x3fe0_0000_0000_0000,
                usize::try_from(bits >> 48)
                    .unwrap_or(LOWER_BASE)
                    .wrapping_sub(LOWER_BASE),
                usize::try_from(complement_bits >> 47)
                    .unwrap_or(UPPER_BASE)
                    .wrapping_sub(UPPER_BASE),
            );
            let c_low = f64::from_bits(((bits >> 47) | 1) << 47);
            let c_high = f64::from_bits(((complement_bits >> 46) | 1) << 46);
            let h = select_unpredictable(z < 0.5, z - c_low, c_high - complement);
            let row = index.min(LAST);
            let [anchor, anchor_low, slope, slope_low] = Tables::AREA_TANGENT_TABLE
                .get(row)
                .copied()
                .unwrap_or_default();
            let [b2, b3, b4, b5, b6, b7, b8, b9] = Tables::AREA_TANGENT_COEFFICIENTS
                .get(row)
                .copied()
                .unwrap_or_default();
            let square = h * h;
            let fourth = square * square;
            if NARROW {
                let series = M::mul_add(
                    fourth,
                    M::mul_add(square, M::mul_add(h, b8, b7), M::mul_add(h, b6, b5)),
                    M::mul_add(square, M::mul_add(h, b4, b3), M::mul_add(h, b2, slope)),
                );
                let base_err = if LOW {
                    M::mul_add(slope, z_low, anchor_low)
                } else {
                    anchor_low
                };
                return (anchor, M::mul_add(h, series, base_err));
            }
            let (product, product_error) = M::two_product(slope, h);
            let series = M::mul_add(
                fourth,
                M::mul_add(
                    fourth,
                    b9,
                    M::mul_add(square, M::mul_add(h, b8, b7), M::mul_add(h, b6, b5)),
                ),
                M::mul_add(square, M::mul_add(h, b4, b3), M::mul_add(h, b2, slope_low)),
            );
            // z_l times the slope at z, b_1 + 2 b_2 h to first order.
            let error = if LOW {
                M::mul_add(M::mul_add(b2 + b2, h, slope), z_low, product_error)
            } else {
                product_error
            };
            // Fast2Sum: atanh c > |b_1 h|.
            let high = anchor + product;
            (
                high,
                M::mul_add(
                    h,
                    series,
                    error + (anchor_low + ((anchor - high) + product)),
                ),
            )
        }
    }

    /// $\ln(2/d + \sigma)/2$ for $\sigma = \pm 1$ and $2^{-53} \le d \le 1/31$,
    /// rounded once: $2/d$ as a double word from the exact remainder, the sum
    /// with $\sigma$ by `Fast2Sum`, and the logarithm of the double word.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn logarithm<M: Multiplier>(d: f64, sign: f64) -> f64 {
        let quotient = 2.0 / d;
        // The remainder times 1/d, which is q/2 within a relative u.
        let quotient_low = M::exact_mul_add(-quotient, d, 2.0) * (0.5 * quotient);
        let sum = quotient + sign;
        let low = ((quotient - sum) + sign) + quotient_low;
        let (high, tail) = Reduction::new::<M, NATURAL_LOGARITHM>(sum.to_bits())
            .evaluate_sum::<M, NATURAL_LOGARITHM>(low);
        let value = high + tail;
        0.5 * value
    }
}
