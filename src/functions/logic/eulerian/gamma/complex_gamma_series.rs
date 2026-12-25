//! The steps of the complex log-gamma kernels: the principal
//! $\ln\Gamma(w)$ in the right half plane by Stirling's series, the
//! recurrence $\ln\Gamma(z) = \ln\Gamma(z + n) - \ln\prod_{k < n}(z + k)$ that
//! brings $\operatorname{Re} z$ to 8, and the factor
//! $\ln\sin(\pi(g + iy))$ of the reflection.
//!
//! Every value is a pair of double words, the real and imaginary parts. For
//! $\operatorname{Re} w \ge 8$, or $\operatorname{Re} w \ge 1/2$ and
//! $\operatorname{Im} w \ge 10$,
//! $\ln\Gamma(w) = (w - 1/2)\ln w - w + \ln\sqrt{2\pi} + \sum_{k = 0}^{11} c_{k}w^{-2k - 1}$
//! with $c_{k} = B_{2k + 2}/((2k + 2)(2k + 1))$ (DLMF 5.11.1); the remainder is
//! below $2^{-59.5}$ (DLMF 5.11.ii). With `LOW` set, low words of
//! both components enter directly (for $s = a + b$ in `complex_beta.rs`). The
//! proofs are in `complex_gamma_series.md`.

use super::{
    Angle, Bearing, Binary, HyperbolicPair, Multiplier, NATURAL_LOGARITHM, Reduction, Tables,
};

/// 8 and 10: from $\operatorname{Re} w \ge 8$ or $\operatorname{Im} w \ge 10$
/// ($\operatorname{Re} w \ge 1/2$), Stirling's series holds directly.
const STIRLING: f64 = 8.0;
const STIRLING_ACROSS: f64 = 10.0;

/// 12: from it $\ln\sin(\pi(g + iy)) = \pi y - \ln 2 + i\pi(1/2 - g)$ within
/// $2^{-108.7}$.
const SINE_ACROSS: f64 = 12.0;

/// $2^{400}$: from it the correction $\mu(w)$ is below $2^{-403}$.
const LARGE: f64 = f64::from_bits(0x58f0_0000_0000_0000);

/// The words of $2^{-500}$ and of the span from it to $2^{500}$: the domain
/// of `Bearing::extended`.
const MINIMUM: u64 = 0x20b0_0000_0000_0000;
const WINDOW: u64 = 0x3e80_0000_0000_0000;

/// The steps of the complex gamma kernels.
#[derive(Clone, Copy, Debug)]
pub struct ComplexGamma;

impl ComplexGamma {
    /// The principal $\ln\Gamma(x + x_{l} + i(y + y_{l}))$ for $x \ge 1/2$,
    /// $|x_{l}| \le 2^{-52}x$, $2^{-400} \le y < 2^{400}$, and
    /// $|y_{l}| \le 2^{-52}y$ (`LOW` enables $y_{l}$), as the pair of
    /// unevaluated sums and the count $k$ of turns: the imaginary part is the
    /// second sum less $2\pi k$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn right<M: Multiplier, const LOW: bool>(
        (x, x_low): (f64, f64),
        (y, y_low): (f64, f64),
    ) -> Option<([(f64, f64); 2], f64)> {
        let (shifted, product, turns) = if x >= STIRLING || y >= STIRLING_ACROSS {
            ((x, x_low), None, 0.0)
        } else {
            // P = z (z + 1) ... (z + n - 1) with Re(z + n) >= 8.
            let (mut real, mut real_low) = (x, x_low);
            let (mut imaginary, mut imaginary_low) = (y, if LOW { y_low } else { 0.0 });
            let mut turns: u32 = 0;
            let mut offset = 1.0;
            let shifted = loop {
                let (a, a_error) = x.two_sum(offset);
                let a_low = a_error + x_low;
                if a >= STIRLING {
                    break (a, a_low);
                }
                let (first, first_error) = M::two_product(real, a);
                let (second, second_error) = M::two_product(imaginary, y);
                let (re, re_error) = first.two_sum(-second);
                let cross_re = if LOW {
                    M::mul_add(
                        real,
                        a_low,
                        M::mul_add(
                            real_low,
                            a,
                            -M::mul_add(imaginary, y_low, imaginary_low * y),
                        ),
                    )
                } else {
                    M::mul_add(real, a_low, M::mul_add(real_low, a, -imaginary_low * y))
                };
                let re_low = re_error + ((first_error - second_error) + cross_re);
                let (third, third_error) = M::two_product(real, y);
                let (fourth, fourth_error) = M::two_product(imaginary, a);
                let (im, im_error) = third.two_sum(fourth);
                let cross_im = if LOW {
                    M::mul_add(
                        imaginary,
                        a_low,
                        M::mul_add(imaginary_low, a, M::mul_add(real, y_low, real_low * y)),
                    )
                } else {
                    M::mul_add(imaginary, a_low, M::mul_add(imaginary_low, a, real_low * y))
                };
                let im_low = im_error + ((third_error + fourth_error) + cross_im);
                let next = im + im_low;
                turns += u32::from(!imaginary.is_sign_negative()) & u32::from(next < 0.0);
                real = re + re_low;
                real_low = (re - real) + re_low;
                imaginary = next;
                imaginary_low = (im - next) + im_low;
                offset += 1.0;
            };
            (
                shifted,
                Some(((real, real_low), (imaginary, imaginary_low))),
                f64::from(turns),
            )
        };
        let [series_real, series_imaginary] = Self::stirling::<M, LOW>(shifted, (y, y_low));
        let Some((prod_re, prod_im)) = product else {
            return Some(([series_real, series_imaginary], 0.0));
        };
        let [product_real, product_imaginary] = Self::logarithm::<M>(prod_re, prod_im)?;
        let (re, re_error) = series_real.0.two_sum(-product_real.0);
        let (im, im_error) = series_imaginary.0.two_sum(-product_imaginary.0);
        Some((
            [
                (re, re_error + (series_real.1 - product_real.1)),
                (im, im_error + (series_imaginary.1 - product_imaginary.1)),
            ],
            turns,
        ))
    }

    /// `right` with the logarithm of the recurrence as the sum of the
    /// logarithms of its factors, whose components lie in
    /// $[2^{-400}, 2^{400})$; the count of turns is zero.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn separate<M: Multiplier, const LOW: bool>(
        (x, x_low): (f64, f64),
        (y, y_low): (f64, f64),
    ) -> ([(f64, f64); 2], f64) {
        if x >= STIRLING || y >= STIRLING_ACROSS {
            return (Self::stirling::<M, LOW>((x, x_low), (y, y_low)), 0.0);
        }
        let (mut real, mut real_low, mut imaginary, mut imaginary_low) = (0.0, 0.0, 0.0, 0.0);
        let mut offset = 0.0;
        let (shifted, shifted_low) = loop {
            let (a, a_error) = x.two_sum(offset);
            let a_low = a_error + x_low;
            if a >= STIRLING {
                break (a, a_low);
            }
            let [(re, re_low), (im, im_low)] =
                Self::logarithm::<M>((a, a_low), (y, if LOW { y_low } else { 0.0 }))
                    .unwrap_or_default();
            let (along, along_error) = real.two_sum(re);
            real = along;
            real_low += along_error + re_low;
            let (across, across_error) = imaginary.two_sum(im);
            imaginary = across;
            imaginary_low += across_error + im_low;
            offset += 1.0;
        };
        let [series_real, series_imaginary] =
            Self::stirling::<M, LOW>((shifted, shifted_low), (y, y_low));
        let (re, re_error) = series_real.0.two_sum(-real);
        let (im, im_error) = series_imaginary.0.two_sum(-imaginary);
        (
            [
                (re, re_error + (series_real.1 - real_low)),
                (im, im_error + (series_imaginary.1 - imaginary_low)),
            ],
            0.0,
        )
    }

    /// $\ln\Gamma(w)$ by Stirling's series for $w = a + a_{l} + i(y + y_{l})$
    /// with $a \ge 8$, or $a \ge 1/2$ and $y \ge 10$, $a, y < 2^{400}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn stirling<M: Multiplier, const LOW: bool>(
        (a, a_low): (f64, f64),
        (y, y_low): (f64, f64),
    ) -> [(f64, f64); 2] {
        let (modulus, modulus_low) = Self::modulus::<M, LOW>((a, a_low), (y, y_low));
        let inverse = 1.0 / modulus;
        let (logarithm, logarithm_low) = Reduction::new::<M, NATURAL_LOGARITHM>(modulus.to_bits())
            .extended_sum::<M>(modulus_low);
        let (radius, radius_low) = (0.5 * logarithm, 0.5 * logarithm_low);
        let (angle, angle_error) = Bearing::extended::<M>(y, a);
        let angle_low = if LOW {
            M::mul_add(M::mul_add(a, y_low, -y * a_low), inverse, angle_error)
        } else {
            M::mul_add(-y * a_low, inverse, angle_error)
        };
        let half = a - 0.5;
        let half_low = ((a - half) - 0.5) + a_low;
        let (first, first_error) = M::two_product(half, radius);
        let (second, second_error) = M::two_product(y, angle);
        let (re, re_error) = first.two_sum(-second);
        let cross_im = if LOW {
            M::mul_add(-y, angle_low, -y_low * angle)
        } else {
            -y * angle_low
        };
        let re_low = re_error
            + ((first_error - second_error)
                + M::mul_add(half, radius_low, M::mul_add(half_low, radius, cross_im)));
        let (third, third_error) = M::two_product(half, angle);
        let (fourth, fourth_error) = M::two_product(y, radius);
        let (im, im_error) = third.two_sum(fourth);
        let cross_rad = if LOW {
            M::mul_add(y, radius_low, y_low * radius)
        } else {
            y * radius_low
        };
        let im_low = im_error
            + ((third_error + fourth_error)
                + M::mul_add(half, angle_low, M::mul_add(half_low, angle, cross_rad)));
        let [(head, head_low), (head_i, head_i_low)] =
            Self::correction_with::<M>((a, a_low), y, (modulus, modulus_low), inverse);
        let [constant, constant_low] = Tables::LOG_ROOT_TWO_PI;
        let (shift, shift_error) = constant.two_sum(-a);
        let (real, real_error) = re.two_sum(shift);
        let (real_sum, real_sum_error) = real.two_sum(head);
        let (imaginary, imaginary_error) = im.two_sum(-y);
        let (imaginary_sum, imaginary_sum_error) = imaginary.two_sum(head_i);
        let tail_y = if LOW { head_i_low - y_low } else { head_i_low };
        [
            (
                real_sum,
                real_sum_error
                    + (real_error + ((re_low + (shift_error + (constant_low - a_low))) + head_low)),
            ),
            (
                imaginary_sum,
                imaginary_sum_error + (imaginary_error + (im_low + tail_y)),
            ),
        ]
    }

    /// $\mu(w) = \sum_{k = 0}^{11} c_{k}w^{-2k - 1}$ sharing a precomputed
    /// $|w|^2 = (\text{modulus}, \text{modulus low})$ and `inverse = 1 / modulus`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn correction_with<M: Multiplier>(
        (a, a_low): (f64, f64),
        y: f64,
        (modulus, modulus_low): (f64, f64),
        inverse: f64,
    ) -> [(f64, f64); 2] {
        let inverse_low = M::mul_add(
            -inverse,
            modulus_low,
            M::exact_mul_add(-inverse, modulus, 1.0),
        ) * inverse;
        let inv_pair = (inverse, inverse_low);
        let (reciprocal, reciprocal_low) = M::double_product((a, a_low), inv_pair);
        let (opposite, opposite_low) = M::scale_double(-y, inv_pair);
        let [c0_hi, c0_lo, c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11] = Tables::GAMMA_STIRLING;
        let step = M::complex_square([reciprocal, opposite]);
        let second = M::complex_square(step);
        let fourth = M::complex_square(second);
        let eighth = M::complex_square(fourth);
        let b0 = Self::real_block4::<M>(step, second, [c1, c2, c3, c4]);
        let b1 = Self::real_block4::<M>(step, second, [c5, c6, c7, c8]);
        let b2 = Self::real_block4::<M>(step, second, [c9, c10, c11, 0.0]);
        let low_eight = M::complex_mul_add(fourth, b1, b0);
        let series = M::complex_mul_add(eighth, b2, low_eight);
        let cube = M::complex_product([reciprocal, opposite], step);
        let [rest_re, rest_im] = M::complex_product(cube, series);
        let c0 = (c0_hi, c0_lo);
        let (head, head_low) = M::double_product(c0, (reciprocal, reciprocal_low));
        let (head_i, head_i_low) = M::double_product(c0, (opposite, opposite_low));
        [(head, rest_re + head_low), (head_i, rest_im + head_i_low)]
    }

    /// $\mu(w) = \sum_{k = 0}^{11} c_{k}w^{-2k - 1}$ for $w = a + a_{l} + iy$
    /// with $|w| \ge 8$ as double words; $0$ where a component reaches $2^{400}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn correction<M: Multiplier>(a: f64, a_low: f64, y: f64) -> [(f64, f64); 2] {
        if a.abs().max(y) >= LARGE {
            return [(0.0, 0.0), (0.0, 0.0)];
        }
        let modulus = Self::modulus::<M, false>((a, a_low), (y, 0.0));
        Self::correction_with::<M>((a, a_low), y, modulus, 1.0 / modulus.0)
    }

    /// The principal $\ln(p + ip')$ of a double-word complex number; `None`
    /// where a component leaves $[2^{-500}, 2^{500})$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn logarithm<M: Multiplier>(
        (real, real_low): (f64, f64),
        (imaginary, imaginary_low): (f64, f64),
    ) -> Option<[(f64, f64); 2]> {
        let (along, across) = (real.abs(), imaginary.abs());
        if along.to_bits().wrapping_sub(MINIMUM) >= WINDOW
            || across.to_bits().wrapping_sub(MINIMUM) >= WINDOW
        {
            return None;
        }
        let (modulus, modulus_low) =
            Self::modulus::<M, true>((real, real_low), (imaginary, imaginary_low));
        let (logarithm, logarithm_low) = Reduction::new::<M, NATURAL_LOGARITHM>(modulus.to_bits())
            .extended_sum::<M>(modulus_low);
        let (angle, angle_low) = Bearing::extended::<M>(across, real);
        let correction = M::mul_add(real, imaginary_low, -imaginary * real_low) / modulus;
        let sign = imaginary.to_bits() & 0x8000_0000_0000_0000;
        Some([
            (0.5 * logarithm, 0.5 * logarithm_low),
            (
                f64::from_bits(angle.to_bits() ^ sign),
                f64::from_bits(angle_low.to_bits() ^ sign) + correction,
            ),
        ])
    }

    /// $\ln(\pm\sin(\pi(g + g_{l} + i(y + y_{l}))))$ and the sign bit of $\pm 1$
    /// (`SIGN` when $y < 12$ and $\sin\pi(g + g_{l}) < 0$, so the argument stays
    /// in $(-\pi/2, \pi/2]$ without adding $\pi$), for $|g| \le 1/2$ and
    /// $2^{-400} \le y < 2^{400}$, with $g = 0$ or $|g + g_{l}| \ge 2^{-400}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn sine<M: Multiplier, const LOW: bool>(
        (g, g_low): (f64, f64),
        (y, y_low): (f64, f64),
    ) -> ([(f64, f64); 2], u64) {
        let [pi, pi_low] = Tables::PI;
        let (scaled, scaled_error) = M::two_product(pi, y);
        let scaled_low = if LOW {
            M::mul_add(pi, y_low, M::mul_add(pi_low, y, scaled_error))
        } else {
            M::mul_add(pi_low, y, scaled_error)
        };
        if y >= SINE_ACROSS {
            let [logarithm, logarithm_low] = Tables::LN_2;
            let (re, re_error) = scaled.two_sum(-logarithm);
            let (half, half_error) = 0.5_f64.two_sum(-g);
            let half_low = if LOW { half_error - g_low } else { half_error };
            let (im, im_error) = M::two_product(pi, half);
            return (
                [
                    (re, re_error + (scaled_low - logarithm_low)),
                    (
                        im,
                        M::mul_add(pi, half_low, M::mul_add(pi_low, half, im_error)),
                    ),
                ],
                0,
            );
        }
        let [circular, cosine_sum, odd, cosh, (modulus, modulus_low)] =
            Self::trigonometric::<M, LOW>((g, g_low), (scaled, scaled_low));
        let (logarithm, logarithm_low) = Reduction::new::<M, NATURAL_LOGARITHM>(modulus.to_bits())
            .extended_sum::<M>(modulus_low);
        let (raw_num, raw_num_low) = M::double_product(cosine_sum, odd);
        let (raw_den, raw_den_low) = M::double_product(circular, cosh);
        let flip = raw_den < 0.0;
        let (numerator, numerator_low, denominator, denominator_low, parity) = if flip {
            (
                -raw_num,
                -raw_num_low,
                -raw_den,
                -raw_den_low,
                0x8000_0000_0000_0000,
            )
        } else {
            (raw_num, raw_num_low, raw_den, raw_den_low, 0)
        };
        let angle = if denominator == 0.0 {
            Tables::HALF_PI.into()
        } else if numerator == 0.0 {
            (0.0, 0.0)
        } else {
            let (abs_angle, abs_low) = Bearing::extended::<M>(numerator.abs(), denominator);
            let signed = if numerator < 0.0 {
                (-abs_angle, -abs_low)
            } else {
                (abs_angle, abs_low)
            };
            (
                signed.0,
                signed.1
                    + M::mul_add(denominator, numerator_low, -numerator * denominator_low)
                        / modulus,
            )
        };
        ([(0.5 * logarithm, 0.5 * logarithm_low), angle], parity)
    }

    /// $\sin\pi(g + g_{l})$, $\cos\pi(g + g_{l})$, $\sinh\pi(y + y_{l})$,
    /// $\cosh\pi(y + y_{l})$, and $|\sin(\pi(g + iy))|^2 = \sin^2 + \sinh^2$
    /// as double words (`Fast2Sum`), for $|g| \le 1/2$, $|g_{l}| \le 2^{-44}$,
    /// and $\pi(y + y_{l}) < 38$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn trigonometric<M: Multiplier, const LOW: bool>(
        (g, g_low): (f64, f64),
        (scaled, scaled_low): (f64, f64),
    ) -> [(f64, f64); 5] {
        let [(sine, sine_tail), (cosine, cosine_tail)] =
            Angle::half_turns::<M>(g).sine_cosine_double::<M>();
        let (circular, circular_low, cosine_sum, cosine_low) = if LOW && g_low != 0.0 {
            let [pi, _] = Tables::PI;
            let delta = pi * g_low;
            let (s_h, s_l) = sine.two_sum(M::mul_add(delta, cosine + cosine_tail, sine_tail));
            let (c_h, c_l) = cosine.two_sum(M::mul_add(-delta, sine + sine_tail, cosine_tail));
            (s_h, s_l, c_h, c_l)
        } else {
            (sine, sine_tail, cosine, cosine_tail)
        };
        let (exponent, [(hyperbolic, hyperbolic_tail), (even, even_tail)]) =
            HyperbolicPair::binary64::<M, true>(scaled, scaled_low);
        let scale = f64::from_bits(((exponent + 1023) << 52).cast_unsigned());
        let (odd_raw, odd_err) = hyperbolic.fast_two_sum(hyperbolic_tail);
        let (cosh_raw, cosh_err) = even.fast_two_sum(even_tail);
        let (odd, odd_low) = (odd_raw * scale, odd_err * scale);
        let (cosh, cosh_low) = (cosh_raw * scale, cosh_err * scale);
        let modulus = Self::modulus::<M, true>((circular, circular_low), (odd, odd_low));
        [
            (circular, circular_low),
            (cosine_sum, cosine_low),
            (odd, odd_low),
            (cosh, cosh_low),
            modulus,
        ]
    }

    /// $\ln w$ for finite nonzero $w = a + iy$, $y \ge 0$, with normalized
    /// double-word components (`LOW`) and scaling by the largest binade.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn asymptotic_logarithm<M: Multiplier, const LOW: bool>(
        (a, a_low): (f64, f64),
        (y, y_low): (f64, f64),
    ) -> [(f64, f64); 2] {
        let binade = a.abs().max(y).exponent();
        let (along, across) = (a.scale(-binade), y.scale(-binade));
        let (along_low, across_low) = if LOW {
            (a_low.scale(-binade), y_low.scale(-binade))
        } else {
            (0.0, 0.0)
        };
        let (modulus, modulus_low) =
            Self::modulus::<M, LOW>((along, along_low), (across, across_low));
        let (logarithm, logarithm_low) = Reduction::new::<M, NATURAL_LOGARITHM>(modulus.to_bits())
            .extended_sum::<M>(modulus_low);
        let [two, two_low] = Tables::LN_2;
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "|e| <= 1075 converts exactly"
        )]
        let count = binade as f64;
        let (scaled, scaled_error) = M::two_product(two, count);
        let (radius, radius_error) = scaled.two_sum(0.5 * logarithm);
        let radius_low =
            radius_error + M::mul_add(two_low, count, M::mul_add(0.5, logarithm_low, scaled_error));
        let negligible = f64::from_bits(0x20b0_0000_0000_0000);
        let (angle, angle_low) = if along.abs() < negligible {
            Tables::HALF_PI.into()
        } else if across < negligible {
            if along < 0.0 {
                Tables::PI.into()
            } else {
                (across / along, 0.0)
            }
        } else {
            Bearing::extended::<M>(across, along)
        };
        let correction = if LOW {
            M::mul_add(-across, along_low, along * across_low) / modulus
        } else {
            0.0
        };
        [(radius, radius_low), (angle, angle_low + correction)]
    }

    /// $|(x + x_{l}) + i(y + y_{l})|^2$ as a normalized double word (`LOW`
    /// enables $y_{l}$).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn modulus<M: Multiplier, const LOW: bool>(
        (x, x_low): (f64, f64),
        (y, y_low): (f64, f64),
    ) -> (f64, f64) {
        let (first, first_error) = M::two_product(x, x);
        let (second, second_error) = M::two_product(y, y);
        let (larger, smaller) = if first >= second {
            (first, second)
        } else {
            (second, first)
        };
        let sum = larger + smaller;
        let cross = if LOW {
            M::mul_add(x, x_low, y * y_low)
        } else {
            x * x_low
        };
        let rest = ((larger - sum) + smaller) + M::mul_add(2.0, cross, first_error + second_error);
        sum.fast_two_sum(rest)
    }

    /// Four-term Estrin block $c_{0} + c_{1}s + s^2(c_{2} + c_{3}s)$ for real
    /// coefficients and single-word complex $s$ and $s^2$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn real_block4<M: Multiplier>(
        step: [f64; 2],
        second: [f64; 2],
        [c0, c1, c2, c3]: [f64; 4],
    ) -> [f64; 2] {
        let low = [M::mul_add(step[0], c1, c0), step[1] * c1];
        let high = [M::mul_add(step[0], c3, c2), step[1] * c3];
        M::complex_mul_add(second, high, low)
    }
}
