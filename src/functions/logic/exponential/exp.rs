//! Exponentials $e^x$, $2^x$, $10^x$, and $e^x - 1$.
//!
//! For base $b$ the argument is written $x = (k/128) \ln 2/\ln b + r$ with
//! $|r|$ at most about $\ln 2/(256 \ln b)$, so $b^x = 2^m T b^r$ with
//! $m = \lfloor k/128\rfloor$ and $T = 2^{j/128}$, $j = k \bmod 128$, read from
//! one table as a binary64 value and its relative remainder. Binary64 $e^x$,
//! $2^x$, and $10^x$ form $b^r - 1$ from a short polynomial and return
//! $s + s t$ in one fused operation, with $s = 2^m T$. Binary64 $e^x - 1$
//! keeps $r$, $s - 1$, and $s r$ as exact double words, since the result can
//! be much smaller than $s$. Binary32 evaluates the same identities in
//! binary64 with the entries $2^{j/32}$ and rounds once to binary32. The
//! proofs are in `exp.md`, and `exp.py` certifies the table, the constants,
//! and the polynomials.

use super::{BINARY_BASE, Binary, Kernel, Multiplier, NATURAL_BASE, Rounding, SHIFT, Tables, Wide};

/// $1.5 \cdot 2^{45}$ and $1.5 \cdot 2^{47}$: rounding to multiples of $2^{-7}$
/// and $2^{-5}$.
const SHIFT128: f64 = f64::from_bits(0x42c8_0000_0000_0000);
const SHIFT32: f64 = f64::from_bits(0x42e8_0000_0000_0000);

/// Exponential bases local to `exp.rs` (`NATURAL_BASE` and `BINARY_BASE` live in `shared`).
pub const DECIMAL_BASE: u8 = 2;
pub const MINUS_ONE_BASE: u8 = 3;

/// Exponential functions of one native format.
pub trait Exponential: Sized {
    /// $e^x$; $+\infty$ at $+\infty$ and $+0$ at $-\infty$.
    fn exp(self) -> Self;

    /// $2^x$.
    fn exp2(self) -> Self;

    /// $10^x$.
    fn exp10(self) -> Self;

    /// $e^x - 1$, accurate near zero; $-1$ at $-\infty$.
    fn exp_m1(self) -> Self;
}

/// Each function rounds the binary64 value of `exp.md` once to binary32.
impl Exponential for f32 {
    #[inline]
    fn exp(self) -> Self {
        Binary32Exponential::<NATURAL_BASE>::evaluate(self, (), ())
    }

    #[inline]
    fn exp2(self) -> Self {
        Binary32Exponential::<BINARY_BASE>::evaluate(self, (), ())
    }

    #[inline]
    fn exp10(self) -> Self {
        Binary32Exponential::<DECIMAL_BASE>::evaluate(self, (), ())
    }

    #[inline]
    fn exp_m1(self) -> Self {
        Binary32Exponential::<MINUS_ONE_BASE>::evaluate(self, (), ())
    }
}

impl Exponential for f64 {
    #[inline]
    fn exp(self) -> Self {
        Binary64Exponential::<NATURAL_BASE>::evaluate(self, (), ())
    }

    #[inline]
    fn exp2(self) -> Self {
        Binary64Exponential::<BINARY_BASE>::evaluate(self, (), ())
    }

    #[inline]
    fn exp10(self) -> Self {
        Binary64Exponential::<DECIMAL_BASE>::evaluate(self, (), ())
    }

    #[inline]
    fn exp_m1(self) -> Self {
        Binary64ExpM1::evaluate(self, (), ())
    }
}

/// A binary64 exponential of base $e$, 2, or 10, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64Exponential<const BASE: u8>;

impl<const BASE: u8> Kernel for Binary64Exponential<BASE> {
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
        // |x| below 700, 1010, or 304: |m| <= 1010.
        let limit = match BASE {
            NATURAL_BASE => 0x4085_e000_0000_0000,
            BINARY_BASE => 0x408f_9000_0000_0000,
            _ => 0x4073_0000_0000_0000,
        };
        if x.to_bits() & 0x7fff_ffff_ffff_ffff < limit {
            Power::reduce::<M, BASE>(x).value::<M>()
        } else {
            ExtremeExponential::<BASE>::evaluate_cold(x, (), ())
        }
    }
}

/// Binary64 $e^x - 1$, instantiated per `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary64ExpM1;

impl Kernel for Binary64ExpM1 {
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
        // 0 < |x| < 690: |m| <= 996, and the scale times the splitting
        // constant is finite.
        if (x.to_bits() & 0x7fff_ffff_ffff_ffff).wrapping_sub(1) < 0x4085_8fff_ffff_ffff {
            let (_, (high, low)) = Power::minus_one::<M>(x);
            high + low
        } else {
            extreme_minus_one(x)
        }
    }
}

/// A binary32 exponential, evaluated in binary64 and instantiated per
/// `Multiplier`.
#[derive(Clone, Copy, Debug)]
struct Binary32Exponential<const BASE: u8>;

impl<const BASE: u8> Kernel for Binary32Exponential<BASE> {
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
        // |x| below 256 (base 2) or 128: binary64 results and scales are
        // normal. Zeros of e^x - 1 keep their sign through the cold branch.
        let limit = if BASE == BINARY_BASE {
            0x4380_0000
        } else {
            0x4300_0000
        };
        let start = u32::from(BASE == MINUS_ONE_BASE);
        if (x.to_bits() & 0x7fff_ffff).wrapping_sub(start) < limit - start {
            let power = Power::reduce_binary32::<M, BASE>(f64::from(x));
            let scale = power.scale();
            let addend = if BASE == MINUS_ONE_BASE {
                scale - 1.0
            } else {
                scale
            };
            M::mul_add(scale, power.tail, addend) as f32
        } else if x.is_nan() || x == 0.0 {
            x + x
        } else if x > 0.0 {
            f32::INFINITY
        } else if BASE == MINUS_ONE_BASE {
            -1.0
        } else {
            0.0
        }
    }
}

/// $e^x - 1$ for zeros, NaN, and $|x| \ge 690$: $-1$ below, $e^x$ above.
#[cold]
#[inline(never)]
fn extreme_minus_one(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 {
        x + x
    } else if x < 0.0 {
        -1.0
    } else {
        ExtremeExponential::<NATURAL_BASE>::evaluate_cold(x, (), ())
    }
}

/// NaN, overflow, and underflow; a result beyond $2^{\pm 1010}$ is scaled
/// in two steps so that the first result is normal.
#[derive(Clone, Copy, Debug)]
struct ExtremeExponential<const BASE: u8>;

impl<const BASE: u8> Kernel for ExtremeExponential<BASE> {
    type First = f64;
    type Second = ();
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(x: f64, (): (), (): ()) -> f64 {
        // Beyond these, the result rounds to +inf or +0.
        let (low, high) = match BASE {
            NATURAL_BASE => (-746.0, 710.0),
            BINARY_BASE => (-1076.0, 1024.0),
            _ => (-324.0, 308.5),
        };
        if x.is_nan() {
            return x + x;
        }
        if x >= high {
            return f64::INFINITY;
        }
        if x <= low {
            return 0.0;
        }
        Power::reduce::<M, BASE>(x).limit::<M>()
    }
}

/// $e^{y + y_{l}}$ for $|y| \ge 700$: $+\infty$ from 710, $+0$ up to $-746$,
/// and between them the two-factor scale of `Power::limit`.
#[derive(Clone, Copy, Debug)]
struct ExtremeSum;

impl Kernel for ExtremeSum {
    type First = f64;
    type Second = f64;
    type Third = ();
    type Output = f64;

    #[expect(
        clippy::inline_always,
        reason = "Dispatched directly inside the FMA-enabled cold entry point"
    )]
    #[inline(always)]
    fn run<M: Multiplier>(high: f64, low: f64, (): ()) -> f64 {
        if high >= 710.0 {
            f64::INFINITY
        } else if high <= -746.0 {
            0.0
        } else {
            Power::reduce_sum::<M>(high, low).limit::<M>()
        }
    }
}

/// $b^x \approx 2^m T (1 + t)$, with $T$ the nearest binary64 value of
/// $2^{j/128}$ (binary32: $2^{j/32}$) read from `EXP_TABLE`.
#[derive(Clone, Copy, Debug)]
pub struct Power {
    /// $m$.
    pub exponent: i64,
    /// The word of $T$.
    pub table: u64,
    /// $t$.
    pub tail: f64,
}

impl Power {
    /// $e^{y + y_{l}}$ over the full binary64 exponent range: the single fused
    /// step of `exponential_sum` while $|y| < 700$, and `extreme_sum` beyond.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn exponential_wide<M: Multiplier>(high: f64, low: f64) -> f64 {
        if high.to_bits() & 0x7fff_ffff_ffff_ffff < 0x4085_e000_0000_0000 {
            Self::exponential_sum::<M>(high, low)
        } else {
            ExtremeSum::evaluate_cold(high, low, ())
        }
    }

    /// $2^m T$ for a normal power ($-1022 \le m \le 1023$).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub const fn scale(self) -> f64 {
        f64::from_bits(
            self.table
                .wrapping_add((self.exponent << 52).cast_unsigned()),
        )
    }

    /// $2^m T(1 + t)$ rounded once from a normal power.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn value<M: Multiplier>(self) -> f64 {
        let scale = self.scale();
        M::mul_add(scale, self.tail, scale)
    }

    /// $2^m T(1 + t)$ as a normalized double word from a normal power.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn pair(self) -> (f64, f64) {
        let scale = self.scale();
        scale.fast_two_sum(scale * self.tail)
    }

    /// $e^{h + l}$ as `Wide` (relative error $< 2^{-95}$) for $|h| \le 10^{5}$,
    /// saturating the exponent to $\pm 10^{5}$ beyond.
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::inline_always,
        reason = "|k| <= 150000 fits exactly in i64 and f64"
    )]
    #[inline(always)]
    pub fn wide_exp<M: Multiplier>(high: f64, low: f64) -> Wide {
        if high.abs() >= 1e5 {
            return Wide::new((1.0, 0.0), if high > 0.0 { 100_000 } else { -100_000 });
        }
        let k = Rounding::round(high * (Tables::EXP_NARROW[0] * 0.03125)) as i64;
        let kf = k as f64;
        let [ln2_hi, ln2_lo] = Tables::LN_2;
        let (kl_hi, kl_lo) = M::two_product(kf, ln2_hi);
        let (d1, e1) = high.two_sum(-kl_hi);
        let (r_hi, r_lo) = d1.two_sum(e1 + (low - M::mul_add(kf, ln2_lo, kl_lo)));
        let w = Wide::new((r_hi * 0.0625, r_lo * 0.0625), 0);
        let (mut acc, mut fact) = (Wide::new((1.0, 0.0), 0), Wide::new((1.0, 0.0), 0));
        for j in (1..=14_u32).rev() {
            fact = fact.times::<M>(Wide::new((f64::from(j), 0.0), 0));
            acc = acc.times::<M>(w).plus(fact);
        }
        let mut v = acc.over::<M>(fact);
        for _ in 0..4 {
            v = v.times::<M>(v);
        }
        v.scale(k)
    }

    /// $e^{y + y_{l}}$ for $|y| < 708$ and $|y_{l}| \le 2^{-42}$, where $2^m T$
    /// is normal: `reduce_sum` followed by one fused scale step.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn exponential_sum<M: Multiplier>(high: f64, low: f64) -> f64 {
        Self::reduce_sum::<M>(high, low).value::<M>()
    }

    /// The binary64 value of $e^y$ from the binary32 reduction (`|y| < 128`).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn exponential32<M: Multiplier>(wide: f64) -> f64 {
        Self::reduce_binary32::<M, NATURAL_BASE>(wide).value::<M>()
    }

    /// The binary64 reduction of `exp.md` for base `BASE`, valid while
    /// $|k| < 2^{18}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn reduce<M: Multiplier, const BASE: u8>(x: f64) -> Self {
        if BASE == BINARY_BASE {
            // x - k/128 is exact.
            let shifted = x + SHIFT128;
            Self::assemble::<M, BASE>(
                shifted
                    .to_bits()
                    .wrapping_sub(SHIFT128.to_bits())
                    .cast_signed(),
                x - (shifted - SHIFT128),
            )
        } else {
            let [grid, first, second] = if BASE == NATURAL_BASE {
                let [grid, first, ..] = Tables::EXP_NATURAL;
                [grid, first, Tables::EXP_NATURAL_SECOND]
            } else {
                Tables::EXP_DECIMAL
            };
            let shifted = M::mul_add(x, grid, SHIFT);
            let nearest = shifted - SHIFT;
            Self::assemble::<M, BASE>(
                shifted
                    .to_bits()
                    .wrapping_sub(SHIFT.to_bits())
                    .cast_signed(),
                M::mul_add(-nearest, second, M::mul_add(-nearest, first, x)),
            )
        }
    }

    /// `reduce` for base $e$ at the unevaluated sum $x + x_{l}$ with
    /// $|x_{l}| \le 2^{-42}$: the low word joins $-kL_{2}$, and their sum joins
    /// the exact $x - kL_{1}$ in one rounding (`pow.md`).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn reduce_sum<M: Multiplier>(x: f64, low: f64) -> Self {
        let [grid, first, ..] = Tables::EXP_NATURAL;
        let shifted = M::mul_add(x, grid, SHIFT);
        let nearest = shifted - SHIFT;
        Self::assemble::<M, NATURAL_BASE>(
            shifted
                .to_bits()
                .wrapping_sub(SHIFT.to_bits())
                .cast_signed(),
            M::mul_add(-nearest, first, x) + M::mul_add(-nearest, Tables::EXP_NATURAL_SECOND, low),
        )
    }

    /// $2^m T(1 + t)$ for the integer $k$ and the reduced operand $r$: the
    /// table entry $k \bmod 128$ and the polynomial of base `BASE`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn assemble<M: Multiplier, const BASE: u8>(index: i64, r: f64) -> Self {
        let [table, relative] = Tables::EXP_TABLE
            .get(usize::try_from(index & 127).unwrap_or(0))
            .copied()
            .unwrap_or_default();
        let remainder = f64::from_bits(relative);
        let square = r * r;
        let [c0, c1, c2, c3] = Tables::EXP_POLYNOMIALS
            .get(usize::from(BASE))
            .copied()
            .unwrap_or_default();
        let series = M::mul_add(square, M::mul_add(r, c3, c2), M::mul_add(r, c1, c0));
        let tail = if BASE == NATURAL_BASE {
            r + M::mul_add(square, series, M::mul_add(remainder, r, remainder))
        } else {
            let [natural, decimal] = Tables::EXP_LOGARITHMS;
            let [logarithm, logarithm_low] = if BASE == BINARY_BASE {
                natural
            } else {
                decimal
            };
            M::mul_add(
                r,
                logarithm,
                M::mul_add(square, series, M::mul_add(r, logarithm_low, remainder)),
            )
        };
        Self {
            exponent: index >> 7,
            table,
            tail,
        }
    }

    /// The binary32 reduction of `exp.md` of a widened operand with
    /// $|x| < 128$ ($256$ for base 2): $T = 2^{j/32}$ and $t$ from the short
    /// polynomials.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn reduce_binary32<M: Multiplier, const BASE: u8>(wide: f64) -> Self {
        let [natural, step, decimal, decimal_step] = Tables::EXP_NARROW;
        let (index, r) = match BASE {
            BINARY_BASE => {
                let shifted = wide + SHIFT32;
                (
                    shifted
                        .to_bits()
                        .wrapping_sub(SHIFT32.to_bits())
                        .cast_signed(),
                    wide - (shifted - SHIFT32),
                )
            }
            DECIMAL_BASE => {
                let shifted = M::mul_add(wide, decimal, SHIFT);
                (
                    shifted
                        .to_bits()
                        .wrapping_sub(SHIFT.to_bits())
                        .cast_signed(),
                    M::mul_add(-(shifted - SHIFT), decimal_step, wide),
                )
            }
            _ => {
                let shifted = M::mul_add(wide, natural, SHIFT);
                (
                    shifted
                        .to_bits()
                        .wrapping_sub(SHIFT.to_bits())
                        .cast_signed(),
                    M::mul_add(-(shifted - SHIFT), step, wide),
                )
            }
        };
        let [table, _] = Tables::EXP_TABLE
            .get(usize::try_from((index & 31) << 2).unwrap_or(0))
            .copied()
            .unwrap_or_default();
        let square = r * r;
        let [c0, c1, c2, c3] = Tables::EXP_POLYNOMIALS32
            .get(usize::from(BASE))
            .copied()
            .unwrap_or_default();
        let [[binary, _], [decimal_logarithm, _]] = Tables::EXP_LOGARITHMS;
        let (linear, series) = match BASE {
            BINARY_BASE => (r * binary, M::mul_add(M::mul_add(r, c2, c1), r, c0)),
            DECIMAL_BASE => (
                r * decimal_logarithm,
                M::mul_add(M::mul_add(r, c2, c1), r, c0),
            ),
            NATURAL_BASE => (r, M::mul_add(M::mul_add(r, c2, c1), r, c0)),
            _ => (
                r,
                M::mul_add(square, M::mul_add(r, c3, c2), M::mul_add(r, c1, c0)),
            ),
        };
        Self {
            exponent: index >> 5,
            table,
            tail: M::mul_add(square, series, linear),
        }
    }

    /// $e^x - 1 = (s - 1) + s r + s(\ldots)$ with $s = 2^{\lfloor k/128\rfloor} T$
    /// for $|x| < 690$, as the unevaluated sum of `exp.md` (high word, low
    /// part): $r$, $s - 1$, $s$ times the high word of $r$, and their leading
    /// sum as exact double words. The same reduction gives $e^x = s(1 + t)$
    /// with $t = h + \operatorname{RN}(h^2 g + v(1 + h))$, returned first.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn minus_one<M: Multiplier>(x: f64) -> (Self, (f64, f64)) {
        let [grid, first, second, third] = Tables::EXP_NATURAL;
        let shifted = M::mul_add(x, grid, SHIFT);
        let nearest = shifted - SHIFT;
        let index = shifted
            .to_bits()
            .wrapping_sub(SHIFT.to_bits())
            .cast_signed();
        // Both products are exact: |k| < 2^18 and the parts have 35 bits.
        let remainder = M::mul_add(-nearest, first, x);
        let (high, rest) = remainder.two_sum(-(nearest * second));
        let low = M::mul_add(-nearest, third, rest);
        let [table, relative] = Tables::EXP_TABLE
            .get(usize::try_from(index & 127).unwrap_or(0))
            .copied()
            .unwrap_or_default();
        let tail = f64::from_bits(relative);
        let scale = f64::from_bits(table.wrapping_add(((index >> 7) << 52).cast_unsigned()));
        let square = high * high;
        let [c0, c1, c2, c3, c4] = Tables::EXP_MINUS_ONE;
        let series = M::mul_add(
            square,
            M::mul_add(square, c4, M::mul_add(high, c3, c2)),
            M::mul_add(high, c1, c0),
        );
        let (offset, offset_error) = scale.two_sum(-1.0);
        let (product, product_error) = M::two_product(scale, high);
        // Fast2Sum: |s - 1| > |s r_h| for k != 0, and s - 1 = 0 for k = 0.
        let sum = offset + product;
        let sum_error = (offset - sum) + product;
        // (tail + low)(1 + r_h) carries the table remainder and the low word of r.
        let correction = tail + low;
        let inner = M::mul_add(square, series, M::mul_add(correction, high, correction));
        let small = M::mul_add(scale, inner, (offset_error + product_error) + sum_error);
        (
            Self {
                exponent: index >> 7,
                table,
                tail: high + inner,
            },
            (sum, small),
        )
    }

    /// $2^m T(1 + t)$ near the limits of the format: the scale is split in
    /// two exact factors so that the first product is normal, and the second
    /// factor overflows or rounds into the subnormal range (`exp.md`).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
    )]
    #[inline(always)]
    pub fn limit<M: Multiplier>(self) -> f64 {
        let (first, second) = if self.exponent > 0 {
            (self.exponent - 1, 2.0)
        } else {
            (self.exponent + 1022, f64::from_bits(0x0010_0000_0000_0000))
        };
        let scale = f64::from_bits(self.table.wrapping_add((first << 52).cast_unsigned()));
        M::mul_add(scale, self.tail, scale) * second
    }
}
