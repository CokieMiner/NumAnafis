//! Table reduction $x = 2^k z$, $zv = 1 + r$, and polynomial evaluation of
//! $\log_{b} x$ and $\ln(1 + x)$ in single-word, unevaluated-sum, and
//! double-word forms.
//!
//! The proofs are in `log_reduction.md`, and `log.py` generates and certifies
//! the tables, constants, and polynomials.

use super::{BINARY_LOGARITHM, Binary, Multiplier, NATURAL_LOGARITHM, Tables};

/// The word of $z_{0} = 0.705078125$: subinterval $i$ holds the words of $z$
/// from `OFFSET` $+ i \cdot 2^{45}$, and its bit $2^{44}$ centers subinterval 75
/// on 1.
const OFFSET: u64 = 0x3fe6_9000_0000_0000;

/// $2^{52}$, which makes a subnormal binary64 operand normal.
const SUBNORMAL_SCALE: f64 = f64::from_bits(0x4330_0000_0000_0000);

/// $x = 2^k z$ and $zv = 1 + r$, with the tabulated $\log_{b}(1/v)$ of base
/// `BASE`.
#[derive(Clone, Copy, Debug)]
pub struct Reduction {
    /// $k$.
    exponent: i64,
    /// $v$.
    inverse: f64,
    /// $r$, exact.
    r: f64,
    /// $\log_{b}(1/v)$ as a multiple of $2^{-42}$ and the rest.
    logarithm: [f64; 2],
}

impl Reduction {
    /// $\ln(1 + x)$ for $-1 < x < 2^{1021}$, rounded once: below $2^{-9}$ the
    /// polynomial at $x$ itself, which keeps signed zeros; otherwise
    /// $1 + x = s + t$ exactly and $\ln(1 + x) = \ln s + \ln(1 + \ell/(1 + r))$
    /// with $\ell = t 2^{-k} v$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn ln_1p<M: Multiplier>(x: f64) -> f64 {
        if x.to_bits() & 0x7fff_ffff_ffff_ffff < 0x3f60_0000_0000_0000 {
            let square = x * x;
            let [quadratic, ..] = Tables::LOG_POLYNOMIALS
                .get(NATURAL_LOGARITHM)
                .copied()
                .unwrap_or_default();
            let series = M::mul_add(
                x,
                Self::series::<M, NATURAL_LOGARITHM>(x, square),
                quadratic,
            );
            M::mul_add(square, series, x)
        } else {
            let (sum, error) = 1.0.two_sum(x);
            let (high, tail) = Self::new::<M, NATURAL_LOGARITHM>(sum.to_bits())
                .evaluate_sum::<M, NATURAL_LOGARITHM>(error);
            high + tail
        }
    }

    /// $\ln(1 + t + t_{l})$ for nonnegative $t + t_{l}$: above $2^{-20}$ the
    /// exact `Fast2Sum` of $1$ and $t$ feeds `evaluate_sum`, and up to
    /// $2^{-20}$ the cubic series $t + t_{l} - t^{2}/2 + t^{3}/3$ suffices.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn ln_1p_pair<M: Multiplier>(ratio: f64, ratio_low: f64) -> f64 {
        if ratio > f64::from_bits(0x3eb0_0000_0000_0000) {
            let (major, minor) = if ratio > 1.0 {
                (ratio, 1.0)
            } else {
                (1.0, ratio)
            };
            let (sum, error) = major.fast_two_sum(minor);
            let (high, tail) = Self::new::<M, NATURAL_LOGARITHM>(sum.to_bits())
                .evaluate_sum::<M, NATURAL_LOGARITHM>(error + ratio_low);
            high + tail
        } else {
            ratio
                + M::mul_add(
                    -(ratio * ratio),
                    M::mul_add(ratio, -Tables::THIRD, 0.5),
                    ratio_low,
                )
        }
    }

    /// The binary64 value of the binary32 $\ln(1 + x)$ for $-1 < x < \infty$:
    /// below $2^{-9}$ the polynomial at $x$, which keeps signed zeros;
    /// otherwise the reduction of $\operatorname{RN}(1 + x)$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn ln_1p32<M: Multiplier>(x: f64) -> f64 {
        if x.to_bits() & 0x7fff_ffff_ffff_ffff < 0x3f60_0000_0000_0000 {
            let [c0, c1, c2, c3] = Tables::LOG_POLYNOMIALS32
                .first()
                .copied()
                .unwrap_or_default();
            let square = x * x;
            let series = M::mul_add(square, M::mul_add(x, c3, c2), M::mul_add(x, c1, c0));
            M::mul_add(square, series, x)
        } else {
            Self::new32::<M, NATURAL_LOGARITHM>((1.0 + x).to_bits())
                .evaluate32::<M, NATURAL_LOGARITHM>()
        }
    }

    /// The reduction of the word of a positive normal operand, or of a
    /// subnormal one scaled by $2^{52}$ with $52 \cdot 2^{52}$ subtracted from
    /// the word (wrapping).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn new<M: Multiplier, const BASE: usize>(word: u64) -> Self {
        let offset = word.wrapping_sub(OFFSET);
        let index = usize::try_from((offset >> 45) & 127).unwrap_or(0);
        let z = f64::from_bits(word.wrapping_sub(offset & 0xfff0_0000_0000_0000));
        let [inverse, natural, natural_low] =
            Tables::LOG_TABLE.get(index).copied().unwrap_or_default();
        let [binary, binary_low, decimal, decimal_low] =
            Tables::LOG_BASES.get(index).copied().unwrap_or_default();
        let logarithm = match BASE {
            NATURAL_LOGARITHM => [natural, natural_low],
            BINARY_LOGARITHM => [binary, binary_low],
            _ => [decimal, decimal_low],
        };
        Self {
            exponent: offset.cast_signed() >> 52,
            inverse,
            r: M::exact_mul_add(z, inverse, -1.0),
            logarithm,
        }
    }

    /// Reduction for `evaluate32` callers: uses `M::mul_add(z, inverse, -1.0)`
    /// instead of `exact_mul_add`, avoiding a 17-op Dekker `two_product` in
    /// portable builds. Exact for every widened binary32 operand ($\le 24$
    /// significand bits times a 9-bit table inverse fits in 53 bits) and on
    /// subinterval 75 ($v = 1$); general binary64 inputs incur at most
    /// $(1 + \rho)u$ in $r$ under `Dekker`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn new32<M: Multiplier, const BASE: usize>(word: u64) -> Self {
        let offset = word.wrapping_sub(OFFSET);
        let index = usize::try_from((offset >> 45) & 127).unwrap_or(0);
        let z = f64::from_bits(word.wrapping_sub(offset & 0xfff0_0000_0000_0000));
        let [inverse, natural, natural_low] =
            Tables::LOG_TABLE.get(index).copied().unwrap_or_default();
        let [binary, binary_low, decimal, decimal_low] =
            Tables::LOG_BASES.get(index).copied().unwrap_or_default();
        let logarithm = match BASE {
            NATURAL_LOGARITHM => [natural, natural_low],
            BINARY_LOGARITHM => [binary, binary_low],
            _ => [decimal, decimal_low],
        };
        Self {
            exponent: offset.cast_signed() >> 52,
            inverse,
            r: M::mul_add(z, inverse, -1.0),
            logarithm,
        }
    }

    /// $\log_{b}(s + t)$ as the unevaluated sum $(H, T)$, for the reduction of
    /// $s$ and a low word $t$: `evaluate` with the addend $\ell(1 - r + r^2)$,
    /// $\ell = \operatorname{RN}(t 2^{-k} v)$ (times $I_{h}$ for $b \ne e$), the
    /// leading terms of $\log_{b}(1 + \ell/(1 + r))$ (`log.md`, `ln_1p`).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn evaluate_sum<M: Multiplier, const BASE: usize>(self, low: f64) -> (f64, f64) {
        let r = self.r;
        let scale = f64::from_bits((0x3ff - self.exponent).cast_unsigned() << 52);
        let natural = low * scale * self.inverse;
        let ell = if BASE == NATURAL_LOGARITHM {
            natural
        } else {
            let [reciprocal, _] = Tables::LOG_RECIPROCALS
                .get(BASE)
                .copied()
                .unwrap_or_default();
            natural * reciprocal
        };
        self.evaluate::<M, BASE>(M::mul_add(ell, M::mul_add(r, r, -r), ell))
    }

    /// $\log_{b} x$ plus `addend` as the unevaluated sum $(H, T)$ with
    /// $|T| \le |H|$; `addend`, at most $2^{-52}$ in magnitude, joins the low
    /// word before the polynomial. The addend $-0$, the identity of IEEE
    /// addition, gives $\log_{b} x$.
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "|k| <= 1074 converts exactly"
    )]
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn evaluate<M: Multiplier, const BASE: usize>(self, addend: f64) -> (f64, f64) {
        let exponent = self.exponent as f64;
        let [scale, scale_low] = Tables::LOG_SCALES.get(BASE).copied().unwrap_or_default();
        let [reciprocal, reciprocal_low] = Tables::LOG_RECIPROCALS
            .get(BASE)
            .copied()
            .unwrap_or_default();
        let [table, table_low] = self.logarithm;
        let r = self.r;
        // A multiple of 2^-42 below 2^11: exact.
        let word = M::mul_add(exponent, scale, table);
        let (linear, linear_error) = if BASE == NATURAL_LOGARITHM {
            (r, 0.0)
        } else {
            M::two_product(r, reciprocal)
        };
        // Fast2Sum: |word| >= |linear| unless word = 0.
        let (high, sum_error) = word.fast_two_sum(linear);
        let constant = if BASE == BINARY_LOGARITHM {
            table_low
        } else {
            M::mul_add(exponent, scale_low, table_low)
        };
        let low = if BASE == NATURAL_LOGARITHM {
            sum_error + constant
        } else {
            sum_error + (constant + M::mul_add(r, reciprocal_low, linear_error))
        } + addend;
        let square = r * r;
        let [quadratic, ..] = Tables::LOG_POLYNOMIALS
            .get(BASE)
            .copied()
            .unwrap_or_default();
        (
            high,
            M::mul_add(
                r * square,
                Self::series::<M, BASE>(r, square),
                M::mul_add(quadratic, square, low),
            ),
        )
    }

    /// The Estrin value at $r$ of $(q_{b}(r) - q_{b}(0))/r$ for the binary64
    /// polynomial $q_{b}$, given $\operatorname{RN}(r^2)$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn series<M: Multiplier, const BASE: usize>(r: f64, square: f64) -> f64 {
        let [_, c1, c2, c3, c4, c5, c6] = Tables::LOG_POLYNOMIALS
            .get(BASE)
            .copied()
            .unwrap_or_default();
        M::mul_add(
            square * square,
            M::mul_add(r, c6, c5),
            M::mul_add(square, M::mul_add(r, c4, c3), M::mul_add(r, c2, c1)),
        )
    }

    /// $\ln(s + t)$ as `extended` gives $\ln s$, for the reduction of $s$ and a
    /// low word $t$ with $|t| \le 2^{-51}s$: the addend
    /// $\ell(1 - r + r^2 - r^3)$, $\ell = \operatorname{RN}(t 2^{-k} v)$, the
    /// leading terms of $\ln(1 + \ell/(1 + r))$ (`pow.md`).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn extended_sum<M: Multiplier>(self, low: f64) -> (f64, f64) {
        let r = self.r;
        let scale = f64::from_bits((0x3ff - self.exponent).cast_unsigned() << 52);
        let ell = low * scale * self.inverse;
        self.extended::<M>(ell * M::mul_add(r, M::mul_add(r, 1.0 - r, -1.0), 1.0))
    }

    /// $\ln x$ plus `addend` as a double word $(H, T)$ with
    /// $H = \operatorname{RN}(H + T)$, for a reduction of base $e$:
    /// $kK_{h} + \lambda_{h} + r - r^2/2$ is formed without error, the
    /// polynomial starts at $r^3$, and `addend`, at most $2^{-50}$ in
    /// magnitude, joins the small terms (`pow.md`). The addend $-0$ gives
    /// $\ln x$.
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "|k| <= 1074 converts exactly"
    )]
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn extended<M: Multiplier>(self, addend: f64) -> (f64, f64) {
        let exponent = self.exponent as f64;
        let [scale, scale_low] = Tables::LOG_SCALES.first().copied().unwrap_or_default();
        let [table, table_low] = self.logarithm;
        let r = self.r;
        // A multiple of 2^-42 below 2^11: exact.
        let word = M::mul_add(exponent, scale, table);
        // Fast2Sum: |word| >= |r| unless word = 0.
        let (first, first_error) = word.fast_two_sum(r);
        let (square, square_error) = M::two_product(r, r);
        let half_square = 0.5 * square;
        // Fast2Sum: |first| >= r^2/2.
        let (second, second_error) = first.fast_two_sum(-half_square);
        let [c0, c1, c2, c3, c4, c5, c6] = Tables::LOG_EXTENDED;
        // (P(r) - P(0))/r: the terms of the tail from r^4 on.
        let rest = M::mul_add(
            square,
            M::mul_add(square, M::mul_add(r, c6, c5), M::mul_add(r, c4, c3)),
            M::mul_add(r, c2, c1),
        );
        let cube = r * half_square;
        let small = M::mul_add(
            cube,
            r * rest,
            M::mul_add(exponent, scale_low, table_low) + addend,
        );
        let errors = M::mul_add(-0.5, square_error, first_error + second_error);
        // One rounding at the magnitude of r^3/3.
        let tail = M::mul_add(cube, c0, errors + small);
        // Fast2Sum: |second| >= |tail|.
        second.fast_two_sum(tail)
    }

    /// The binary64 value of the binary32 logarithm of base `BASE`.
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "|k| <= 1074 converts exactly"
    )]
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn evaluate32<M: Multiplier, const BASE: usize>(self) -> f64 {
        let r = self.r;
        let [c0, c1, c2, c3] = Tables::LOG_POLYNOMIALS32
            .get(BASE)
            .copied()
            .unwrap_or_default();
        let [reciprocal, _] = Tables::LOG_RECIPROCALS
            .get(BASE)
            .copied()
            .unwrap_or_default();
        let [table, table_low] = self.logarithm;
        let square = r * r;
        let series = M::mul_add(square, M::mul_add(r, c3, c2), M::mul_add(r, c1, c0));
        let linear = if BASE == NATURAL_LOGARITHM {
            r + table_low
        } else {
            M::mul_add(r, reciprocal, table_low)
        };
        M::mul_add(
            self.exponent as f64,
            Tables::LOG_SCALES32.get(BASE).copied().unwrap_or_default(),
            table,
        ) + M::mul_add(square, series, linear)
    }

    /// The word passed to `new` for a positive finite operand: subnormal
    /// operands are scaled by $2^{52}$ and $52 \cdot 2^{52}$ is subtracted.
    pub fn word(x: f64) -> u64 {
        if x < f64::MIN_POSITIVE {
            (x * SUBNORMAL_SCALE)
                .to_bits()
                .wrapping_sub(0x0340_0000_0000_0000)
        } else {
            x.to_bits()
        }
    }
}
