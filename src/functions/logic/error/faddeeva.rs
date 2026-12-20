//! The Faddeeva function $w(z) = e^{-z^2}\operatorname{erfc}(-iz)$, Dawson's
//! integral $D(z) = e^{-z^2}\int_{0}^{z} e^{s^2}ds$, and $e^{-z^2}$ for
//! $z = x + iy$ in the closed first quadrant, as unevaluated sums per
//! component. There both components of $w$ are positive, the imaginary part
//! vanishing on the imaginary axis like $x$, and $D$ is real on the real axis,
//! so the kernel keeps each component relative to itself.
//!
//! - $x \le 1/2$, $y < 8$: $w(z) = F(y - ix)$, $F(s) = e^{s^2}\operatorname{erfc} s$,
//!   from the Taylor polynomial of $F$ at the nearest $j/2$ (`FADDEEVA_ROWS`):
//!   real coefficients in $t = (y - j/2) - ix$ keep the factor $x$ of the
//!   imaginary part.
//! - $y \le 1/2$, $x < 8$: $D$ from its Taylor polynomial at the nearest $j/2$
//!   (`FADDEEVA_DAWSON`, $t = (x - j/2) + iy$, the factor $y$ of the imaginary
//!   part kept), and $w = e^{-z^2} + \tfrac{2i}{\sqrt\pi}D$.
//! - $x, y > 1/2$, $|z| < 8$: the Taylor polynomial of $w$ at the center of
//!   the unit cell (`FADDEEVA_CELLS`).
//! - $|z| \ge 8$: the asymptotic series (`Faddeeva::far`); near the real axis
//!   $e^{-z^2}$ joins the real part.
//!
//! The local Taylor and asymptotic series evaluators live in
//! `faddeeva_series.rs` (proved in `faddeeva_series.md`), and the `Wide`
//! extensions in `faddeeva_wide.rs` (`faddeeva_wide.md`). The phase $2xy$ of
//! $e^{-z^2}$ is reduced from its double word below $2^{16}$, and from the
//! exact product of the two significands above (Payne–Hanek). The proofs are
//! in `faddeeva.md`, and `faddeeva.py` generates the tables and certifies the
//! error sums.

use super::{Angle, Binary, Dekker, Gaussian, Multiplier, Power, Tables};

/// $2^{-15}$: below it the far series adds $e^{-z^2}$ to the real part of
/// $w$, and above it that term is below $2^{-70}$ of the real part, with
/// $(2xy)^2 < 2^{-18}$ below 26.
const GAUSSIAN: f64 = f64::from_bits(0x3f00_0000_0000_0000);

/// The first-quadrant kernels of the complex error functions.
#[derive(Clone, Copy, Debug)]
pub struct Faddeeva;

impl Faddeeva {
    /// $2^{-900}$: the least nonzero component of the fast kernels.
    pub const TINY: f64 = f64::from_bits(0x07b0_0000_0000_0000);

    /// $2^{20}$: the components of the fast kernels lie below it.
    pub const HUGE: f64 = f64::from_bits(0x4130_0000_0000_0000);

    /// 26: below it $e^{-x^2}$ is normal; above it, with $y \ge 2^{-900}$, it is
    /// below $2^{-64}$ of the real part of the far series.
    pub const FADED: f64 = 26.0;

    /// $2^{16}$: below it `Angle::radians_sum` reduces the phase $2xy$, from it
    /// on `turns`.
    pub const TURN: f64 = f64::from_bits(0x40f0_0000_0000_0000);

    /// $w(x + iy)$ for $x = 0$ or $2^{-900} \le x < 2^{20}$, and
    /// $0 \le y < 2^{20}$, with $y \ge 2^{-900}$ when $x \ge 26$ (with the
    /// single-word series of `faddeeva_narrow.rs` when `NARROW` is set); when
    /// `lower_band` is set on the horizontal band $y \le 1/2$, $1/2 < x < 8$,
    /// returns $e^{-z^2} + i\kappa\overline{D(x + iy)}$ directly (`true` in the
    /// second result) so lower half-plane $w$ avoids computing $e^{-z^2}$ twice.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn quadrant_band<M: Multiplier, const NARROW: bool>(
        x: f64,
        y: f64,
        lower_band: bool,
    ) -> ([(f64, f64); 2], bool) {
        let vertical = x <= 0.5 && y < 8.0;
        let horizontal = !vertical && y <= 0.5 && x < 8.0;
        if vertical || horizontal {
            let (along, across, heads, tails) = if vertical {
                (
                    y,
                    -x,
                    Tables::FADDEEVA_ROWS_HEAD,
                    Tables::FADDEEVA_ROWS_TAIL,
                )
            } else {
                (
                    x,
                    y,
                    Tables::FADDEEVA_DAWSON_HEAD,
                    Tables::FADDEEVA_DAWSON_TAIL,
                )
            };
            let [real, imaginary] = Self::row::<M, NARROW>(along, across, heads, tails);
            if vertical {
                return ([real, imaginary], false);
            }
            let [kappa, kappa_low] = Tables::TWO_OVER_ROOT_PI;
            let scaled_real = M::double_product((kappa, kappa_low), real);
            let scaled_imag = M::double_product((kappa, kappa_low), imaginary);
            let [gaussian, gaussian_imag] = Self::gaussian_normal::<M>(x, y);
            if lower_band {
                return (
                    [
                        f64::double_sum(gaussian, scaled_imag),
                        f64::double_difference(scaled_real, gaussian_imag),
                    ],
                    true,
                );
            }
            return (
                [
                    f64::double_difference(gaussian, scaled_imag),
                    f64::double_sum(scaled_real, gaussian_imag),
                ],
                false,
            );
        }
        let value = if M::mul_add(x, x, y * y) < 64.0 {
            Self::cell::<M, NARROW>(x, y)
        } else {
            let [kappa, kappa_low] = Tables::TWO_OVER_ROOT_PI;
            let [real, imaginary] = Self::far::<M, NARROW>(x, y);
            let half = (0.5 * kappa, 0.5 * kappa_low);
            let scaled = M::double_product(half, real);
            let real_part = if y < GAUSSIAN && x < Self::FADED {
                let phase = 2.0 * x * y;
                let square = phase * phase;
                let (diff, diff_low) = Self::difference_of_squares::<M>(y, x);
                let gaussian = Gaussian::product::<M>(
                    Power::reduce_sum::<M>(diff, diff_low),
                    (1.0, square * M::mul_add(square, 1.0 / 24.0, -0.5)),
                );
                f64::double_sum(scaled, gaussian)
            } else {
                scaled
            };
            [real_part, M::double_product(half, imaginary)]
        };
        (value, false)
    }

    /// Unified mirrored first-quadrant kernel for $\operatorname{erf}$ and
    /// $\operatorname{erfc}$: returns $D(b + ia)$ when `use_dawson` is set
    /// ($a \le 1/2$, no $e^{-z^2}$ term), and $w(b + ia)$ otherwise (where the
    /// caller guarantees $a > 1/2$ or $b \le 1/2$, so neither P2 nor the
    /// near-real far Gaussian term is reachable).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn error_pair<M: Multiplier, const NARROW: bool>(
        a: f64,
        b: f64,
        use_dawson: bool,
    ) -> [(f64, f64); 2] {
        #[expect(
            clippy::needless_bitwise_bool,
            reason = "Branchless dispatch prevents jump-threading `row` and `far` twice"
        )]
        let (d_row, f_row, use_cell) = (
            use_dawson & (b < 8.0),
            (!use_dawson) & (b <= 0.5) & (a < 8.0),
            (!use_dawson) & (M::mul_add(a, a, b * b) < 64.0),
        );
        if d_row | f_row {
            let (along, across, heads, tails) = if d_row {
                (
                    b,
                    a,
                    Tables::FADDEEVA_DAWSON_HEAD,
                    Tables::FADDEEVA_DAWSON_TAIL,
                )
            } else {
                (
                    a,
                    -b,
                    Tables::FADDEEVA_ROWS_HEAD,
                    Tables::FADDEEVA_ROWS_TAIL,
                )
            };
            Self::row::<M, NARROW>(along, across, heads, tails)
        } else if use_cell {
            Self::cell::<M, NARROW>(b, a)
        } else {
            let [(real, real_low), (imaginary, imaginary_low)] = Self::far::<M, NARROW>(b, a);
            if use_dawson {
                [
                    (0.5 * imaginary, 0.5 * imaginary_low),
                    (-0.5 * real, -0.5 * real_low),
                ]
            } else {
                let [kappa, kappa_low] = Tables::TWO_OVER_ROOT_PI;
                let half = (0.5 * kappa, 0.5 * kappa_low);
                [
                    M::double_product(half, (real, real_low)),
                    M::double_product(half, (imaginary, imaginary_low)),
                ]
            }
        }
    }

    /// $D(x + iy)$ for $x = 0$ or $2^{-900} \le x < 2^{20}$, and
    /// $2^{-900} \le y < 2^{20}$, with $y^2 - x^2 < 700$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn dawson<M: Multiplier, const NARROW: bool>(x: f64, y: f64) -> [(f64, f64); 2] {
        let [half, half_low] = Tables::FADDEEVA_HALF_ROOT_PI;
        let horizontal = y <= 0.5 && x < 8.0;
        let norm_sq = M::mul_add(x, x, y * y);
        if horizontal || norm_sq < 64.0 {
            let [real, imaginary] = if horizontal || x <= 0.5 {
                let (along, across, heads, tails) = if horizontal {
                    (
                        x,
                        y,
                        Tables::FADDEEVA_DAWSON_HEAD,
                        Tables::FADDEEVA_DAWSON_TAIL,
                    )
                } else {
                    (
                        y,
                        -x,
                        Tables::FADDEEVA_ROWS_HEAD,
                        Tables::FADDEEVA_ROWS_TAIL,
                    )
                };
                let value = Self::row::<M, NARROW>(along, across, heads, tails);
                if horizontal {
                    return value;
                }
                value
            } else {
                Self::cell::<M, NARROW>(x, y)
            };
            let [gaussian, gaussian_imag] = Self::gaussian_normal::<M>(x, y);
            [
                M::double_product(
                    (half, half_low),
                    f64::double_difference(imaginary, gaussian_imag),
                ),
                M::double_product((half, half_low), f64::double_difference(gaussian, real)),
            ]
        } else {
            let [(real, real_low), (imaginary, imaginary_low)] = Self::far::<M, NARROW>(x, y);
            let series = [
                (0.5 * imaginary, 0.5 * imaginary_low),
                (-0.5 * real, -0.5 * real_low),
            ];
            if y >= 0.5 && M::mul_add(y, y, -(x * x)) > -100.0 {
                let ([(gaussian, gaussian_low), (g_im, g_im_low)], exponent) =
                    Self::gaussian_with::<M>(x, y, Some((half, half_low)));
                let scale = f64::from_bits(((exponent + 1023) << 52).cast_unsigned());
                [
                    f64::double_sum(series[0], (-g_im * scale, -g_im_low * scale)),
                    f64::double_sum(series[1], (gaussian * scale, gaussian_low * scale)),
                ]
            } else {
                series
            }
        }
    }

    /// $e^{-z^2}$ for $|z|^2 < 65$, scaled: $2^m$ is normal there.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn gaussian_normal<M: Multiplier>(x: f64, y: f64) -> [(f64, f64); 2] {
        let ([(real, real_low), (imag, imag_low)], exponent) = Self::gaussian_with::<M>(x, y, None);
        let scale = f64::from_bits(((exponent + 1023) << 52).cast_unsigned());
        [
            (real * scale, real_low * scale),
            (imag * scale, imag_low * scale),
        ]
    }

    /// $e^{-z^2}$ (or $s\thinspace e^{-z^2}$ when `factor` is `Some(s)`) as
    /// $2^m(c + is')$ for $0 \le x, y < 2^{20}$ with $|y^2 - x^2| < 1400$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn gaussian_with<M: Multiplier>(
        x: f64,
        y: f64,
        factor: Option<(f64, f64)>,
    ) -> ([(f64, f64); 2], i64) {
        let (diff, diff_low) = Self::difference_of_squares::<M>(y, x);
        let power = Power::reduce_sum::<M>(diff, diff_low);
        let [sine, cosine] = Self::phase_trig::<M>(x, y);
        let table = f64::from_bits(power.table);
        let (tail_product, tail_error) = M::two_product(table, power.tail);
        let (raw_mag, raw_err) = table.fast_two_sum(tail_product);
        let raw_low = raw_err + tail_error;
        let magnitude = factor.map_or((raw_mag, raw_low), |scale| {
            let (high, low) = M::double_product(scale, (raw_mag, raw_low));
            high.fast_two_sum(low)
        });
        let real = M::double_product(magnitude, cosine.0.fast_two_sum(cosine.1));
        let (imag, imag_low) = M::double_product(magnitude, sine.0.fast_two_sum(sine.1));
        ([real, (-imag, -imag_low)], power.exponent)
    }

    /// Renormalized double word of $a^2 - b^2$ from exact squares.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn difference_of_squares<M: Multiplier>(first: f64, second: f64) -> (f64, f64) {
        let (diff, low) =
            f64::double_difference(M::two_product(first, first), M::two_product(second, second));
        diff.two_sum(low)
    }

    /// $\sin 2xy$ and $\cos 2xy$ for $0 \le x, y < 2^{20}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn phase_trig<M: Multiplier>(x: f64, y: f64) -> [(f64, f64); 2] {
        let (phase, phase_low) = M::two_product(x + x, y);
        if phase < Self::TURN {
            Angle::radians_sum::<M>(phase, phase_low).sine_cosine::<M>()
        } else {
            Self::turns(x, y)
        }
    }

    /// $\sin 2ab$ and $\cos 2ab$ for finite $a, b > 0$ with $2ab \ge 2^{16}$,
    /// with `Dekker` (Payne–Hanek over `FADDEEVA_TURNS`).
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "Words are cut from wider products"
    )]
    #[cold]
    #[inline(never)]
    pub fn turns(a: f64, b: f64) -> [(f64, f64); 2] {
        let decode = |x: f64| {
            let bits = x.to_bits();
            let field = (bits >> 52) & 0x7ff;
            (
                (bits & 0x000f_ffff_ffff_ffff) | (u64::from(field != 0) << 52),
                field.max(1),
            )
        };
        let (first, first_field) = decode(a);
        let (second, second_field) = decode(b);
        let position =
            usize::try_from((first_field + second_field).saturating_sub(2022)).unwrap_or(0);
        let (word, shift) = (position >> 6, position & 63);
        let digit = |offset: usize| {
            u128::from(
                Tables::FADDEEVA_TURNS
                    .get(word + offset)
                    .copied()
                    .unwrap_or(0),
            )
        };
        let window =
            |offset: usize| ((((digit(offset) << 64) | digit(offset + 1)) << shift) >> 64) as u64;
        let times = |words: [u64; 4], factor: u64| {
            let mut carry = 0_u128;
            words.map(|limb| {
                let product = u128::from(limb) * u128::from(factor) + carry;
                carry = product >> 64;
                product as u64
            })
        };
        let [_, low, middle, high] = times(
            times([window(3), window(2), window(1), window(0)], second),
            first,
        );
        Angle::fraction([low | (1 << 57), middle, high], 0).sine_cosine::<Dekker>()
    }
}
