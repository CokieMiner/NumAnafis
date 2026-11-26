//! The steps of the complex polygamma kernels for $m = 0, 1, 2$: the
//! recurrence $\psi^{(m)}(z) = \psi^{(m)}(z + n) + (-1)^{m + 1}m!\sum_{k < n}(z + k)^{-m - 1}$
//! that brings $\operatorname{Re} z$ to 9 (skipped when $\operatorname{Im} z \ge 14$),
//! the asymptotic series at $w = z + n$ (DLMF 5.11.2, 5.15.8, 5.15.9), and the reflection
//! terms $T_{m}$ at $\pi(g + iy)$.
//!
//! Every value is a pair of double words. Stieltjes's bound on Binet's
//! integral (DLMF 5.9.15, 5.11.ii) bounds the rest of the series after 14
//! terms by $|a_{15}^{(m)}||w|^{-30 - m}\sec^{32 + m}(\frac{1}{2}\arg w)$: below
//! a relative $2^{-60.9}$ for $\operatorname{Re} w \ge 9$ or
//! $\operatorname{Re} w \ge 1/2$ with $\operatorname{Im} w \ge 14$. The proofs
//! are in `complex_polygamma_series.md`.

use super::{
    Angle, Bearing, Binary, ComplexGamma, DIGAMMA, Multiplier, NATURAL_LOGARITHM, Power, Reduction,
    TETRAGAMMA, TRIGAMMA, Tables,
};

/// 9 and 14: from either $\operatorname{Re} w \ge 9$ or $\operatorname{Im} w \ge 14$
/// the asymptotic series holds directly without the recurrence.
const RECURRENCE: f64 = 9.0;
const SERIES_ACROSS: f64 = 14.0;

/// 12 and 120: from the first $\cot\pi(g + iy) = -i$ and
/// $1/\sin^2\pi(g + iy) = -4q$, $q = e^{2\pi i(g + iy)}$, within a relative
/// $2^{-107}$; from the second the terms with $q$ are below $2^{-1080}$.
const ACROSS: f64 = 12.0;
const VANISHING: f64 = 120.0;

impl ComplexGamma {
    /// $\psi^{(m)}(x + x_{l} + iy)$ for $x \ge 1/2$, $|x_{l}| \le 2^{-52}x$, and
    /// $2^{-400} \le y < 2^{400}$, $x < 2^{400}$, as double words.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn polygamma<M: Multiplier, const ORDER: u8>(
        x: f64,
        x_low: f64,
        y: f64,
    ) -> [(f64, f64); 2] {
        if x >= RECURRENCE || y >= SERIES_ACROSS {
            return Self::asymptotic_series::<M, ORDER>(x, x_low, y);
        }
        let (mut sum_re, mut sum_re_low) = (0.0, 0.0);
        let (mut sum_im, mut sum_im_low) = (0.0, 0.0);
        let mut offset = 0.0;
        let (a, a_low) = loop {
            let (a, a_error) = x.two_sum(offset);
            let a_low = a_error + x_low;
            if a >= RECURRENCE {
                break (a, a_low);
            }
            let [(p_re, p_re_low), (p_im, p_im_low)] = if ORDER == TETRAGAMMA {
                Self::recurrence_cube::<M>(a, a_low, y)
            } else {
                Self::power::<M, ORDER>(a, a_low, y)
            };
            let (next_re, err_re) = sum_re.two_sum(p_re);
            let (next_im, err_im) = sum_im.two_sum(p_im);
            sum_re = next_re;
            sum_re_low += err_re + p_re_low;
            sum_im = next_im;
            sum_im_low += err_im + p_im_low;
            offset += 1.0;
        };
        let factor = match ORDER {
            DIGAMMA => -1.0,
            TRIGAMMA => 1.0,
            _ => -2.0,
        };
        let [s_re, s_im] = Self::asymptotic_series::<M, ORDER>(a, a_low, y);
        let (re, re_err) = s_re.0.two_sum(factor * sum_re);
        let (im, im_err) = s_im.0.two_sum(factor * sum_im);
        [
            (re, re_err + M::mul_add(factor, sum_re_low, s_re.1)),
            (im, im_err + M::mul_add(factor, sum_im_low, s_im.1)),
        ]
    }

    /// The asymptotic series at $w = a + a_{l} + iy$: the leading terms in
    /// double words, the series $sP_{m}(s)$ in single words by Estrin blocks
    /// (`real_block4`).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn asymptotic_series<M: Multiplier, const ORDER: u8>(
        a: f64,
        a_low: f64,
        y: f64,
    ) -> [(f64, f64); 2] {
        let (modulus, modulus_low) = Self::modulus::<M, false>((a, a_low), (y, 0.0));
        let inverse = 1.0 / modulus;
        let inverse_low = M::mul_add(
            -inverse,
            modulus_low,
            M::exact_mul_add(-inverse, modulus, 1.0),
        ) * inverse;
        let inv_pair = (inverse, inverse_low);
        let reciprocal = [
            M::double_product((a, a_low), inv_pair),
            M::scale_double(-y, inv_pair),
        ];
        let [(r, _), (i, _)] = reciprocal;
        let step = M::complex_square([r, i]);
        let second = M::complex_square(step);
        let fourth = M::complex_square(second);
        let eighth = M::complex_square(fourth);
        let [c1, c2, c3, c4, c5, c6, c7, c8, c9, c10, c11, c12, c13, c14] =
            Tables::POLYGAMMA_SERIES
                .get(usize::from(ORDER))
                .copied()
                .unwrap_or_default();
        let b0 = Self::real_block4::<M>(step, second, [c1, c2, c3, c4]);
        let b1 = Self::real_block4::<M>(step, second, [c5, c6, c7, c8]);
        let b2 = Self::real_block4::<M>(step, second, [c9, c10, c11, c12]);
        let b3 = [M::mul_add(step[0], c14, c13), step[1] * c14];
        let low_eight = M::complex_mul_add(fourth, b1, b0);
        let high_six = M::complex_mul_add(fourth, b3, b2);
        let series = M::complex_mul_add(eighth, high_six, low_eight);
        let [tail_re, tail_im] = M::complex_product(step, series);
        if ORDER == DIGAMMA {
            let (logarithm, logarithm_low) =
                Reduction::new::<M, NATURAL_LOGARITHM>(modulus.to_bits())
                    .extended_sum::<M>(modulus_low);
            let (angle, angle_low) = Bearing::extended::<M>(y, a);
            let log_im_low = M::mul_add(-y * a_low, inverse, angle_low);
            let (re, e_re) = (0.5 * logarithm).two_sum(-0.5 * r);
            let (im, e_im) = angle.two_sum(-0.5 * i);
            return [
                (
                    re,
                    e_re + M::mul_add(-0.5, reciprocal[0].1, 0.5 * logarithm_low) + tail_re,
                ),
                (
                    im,
                    e_im + M::mul_add(-0.5, reciprocal[1].1, log_im_low) + tail_im,
                ),
            ];
        }
        let squared = M::double_complex_square(reciprocal);
        if ORDER == TRIGAMMA {
            let (re, e_re) = r.two_sum(0.5 * squared[0].0);
            let (im, e_im) = i.two_sum(0.5 * squared[1].0);
            let [rest_re, rest_im] = M::complex_product([r, i], [tail_re, tail_im]);
            return [
                (
                    re,
                    e_re + M::mul_add(0.5, squared[0].1, reciprocal[0].1) + rest_re,
                ),
                (
                    im,
                    e_im + M::mul_add(0.5, squared[1].1, reciprocal[1].1) + rest_im,
                ),
            ];
        }
        let cubed = M::double_complex_product(squared, reciprocal);
        let (re, e_re) = squared[0].0.two_sum(cubed[0].0);
        let (im, e_im) = squared[1].0.two_sum(cubed[1].0);
        let [rest_re, rest_im] =
            M::complex_product([squared[0].0, squared[1].0], [tail_re, tail_im]);
        [
            (-re, -(e_re + (squared[0].1 + cubed[0].1) + rest_re)),
            (-im, -(e_im + (squared[1].1 + cubed[1].1) + rest_im)),
        ]
    }

    /// The term of the reflection $\psi^{(m)}(z) = (-1)^{m}\psi^{(m)}(1 - z) + T_{m}$
    /// for $|g| \le 1/2$ and $2^{-400} \le y$, as double words.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn reflection_term<M: Multiplier, const ORDER: u8>(g: f64, y: f64) -> [(f64, f64); 2] {
        let [power, power_low] = Tables::POLYGAMMA_PI
            .get(usize::from(ORDER))
            .copied()
            .unwrap_or_default();
        let factor = match ORDER {
            DIGAMMA => (-power, -power_low),
            TRIGAMMA => (power, power_low),
            _ => (-2.0 * power, -2.0 * power_low),
        };
        if y >= VANISHING {
            return if ORDER == DIGAMMA {
                [(0.0, 0.0), (-factor.0, -factor.1)]
            } else {
                [(0.0, 0.0), (0.0, 0.0)]
            };
        }
        let [pi, pi_low] = Tables::PI;
        if y >= ACROSS {
            if ORDER == DIGAMMA {
                return [(0.0, 0.0), (-factor.0, -factor.1)];
            }
            let (exponent, exponent_error) = M::two_product(-2.0 * pi, y);
            let [sine, cosine] = Angle::half_turns::<M>(2.0 * g).sine_cosine_double::<M>();
            let reduced =
                Power::reduce_sum::<M>(exponent, M::mul_add(-2.0 * pi_low, y, exponent_error));
            let e1 = reduced.exponent >> 1;
            let e2 = reduced.exponent - e1;
            let s1 = f64::from_bits(((e1 + 1023) << 52).cast_unsigned());
            let s2 = f64::from_bits(((e2 + 1023) << 52).cast_unsigned());
            let base = f64::from_bits(reduced.table) * s1;
            let exp_pair = (base, base * reduced.tail);
            let q_re = M::double_product(exp_pair, cosine);
            let q_im = M::double_product(exp_pair, sine);
            let (val_re, val_im) = if ORDER == TRIGAMMA {
                (
                    (-4.0 * q_re.0, -4.0 * q_re.1),
                    (-4.0 * q_im.0, -4.0 * q_im.1),
                )
            } else {
                ((-4.0 * q_im.0, -4.0 * q_im.1), (4.0 * q_re.0, 4.0 * q_re.1))
            };
            let prod_re = M::double_product(factor, val_re);
            let prod_im = M::double_product(factor, val_im);
            let (re_h, re_l) = prod_re.0.fast_two_sum(prod_re.1);
            let (im_h, im_l) = prod_im.0.fast_two_sum(prod_im.1);
            return [(re_h * s2, re_l * s2), (im_h * s2, im_l * s2)];
        }
        let (scaled, scaled_low) = M::scale_double(y, Tables::PI.into());
        let [sine, cosine, odd, even, (modulus, modulus_low)] =
            Self::trigonometric::<M, false>((g, 0.0), (scaled, scaled_low));
        let inv_pair = M::double_reciprocal((modulus, modulus_low));
        let along = M::double_product(sine, cosine);
        let across = M::double_product(odd, even);
        let cotangent = [
            M::double_product(along, inv_pair),
            M::double_product((-across.0, -across.1), inv_pair),
        ];
        if ORDER == DIGAMMA {
            return [
                M::double_product(factor, cotangent[0]),
                M::double_product(factor, cotangent[1]),
            ];
        }
        let conjugate = [
            M::double_product(M::double_product(sine, even), inv_pair),
            M::double_product(M::double_product((-cosine.0, -cosine.1), odd), inv_pair),
        ];
        let inverse_square = M::double_complex_square(conjugate);
        let value = if ORDER == TRIGAMMA {
            inverse_square
        } else {
            M::double_complex_product(cotangent, inverse_square)
        };
        [
            M::double_product(factor, value[0]),
            M::double_product(factor, value[1]),
        ]
    }

    /// $1/(a + a_{l} + iy)^{m + 1}$ as double words for a nonzero operand with
    /// $a^2 + y^2$ in $[2^{-1000}, 2^{1000}]$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn power<M: Multiplier, const ORDER: u8>(a: f64, a_low: f64, y: f64) -> [(f64, f64); 2] {
        let (modulus, modulus_low) = Self::modulus::<M, false>((a, a_low), (y, 0.0));
        let inverse = 1.0 / modulus;
        let inverse_low = M::mul_add(
            -inverse,
            modulus_low,
            M::exact_mul_add(-inverse, modulus, 1.0),
        ) * inverse;
        let inv_pair = (inverse, inverse_low);
        if ORDER == DIGAMMA {
            return [
                M::double_product((a, a_low), inv_pair),
                M::scale_double(-y, inv_pair),
            ];
        }
        let (square, square_error) = M::two_product(a, a);
        let (across, across_error) = M::two_product(y, y);
        let (diff, diff_error) = square.two_sum(-across);
        let diff_rest = diff_error + M::mul_add(2.0 * a, a_low, square_error - across_error);
        let (diff_high, diff_low) = diff.fast_two_sum(diff_rest);
        let (twice, twice_error) = M::two_product(-2.0 * y, a);
        let twice_low = M::mul_add(-2.0 * y, a_low, twice_error);
        let (inv_sq, inv_sq_error) = M::two_product(inverse, inverse);
        let inv_sq_pair = (inv_sq, M::mul_add(2.0 * inverse, inverse_low, inv_sq_error));
        let squared = [
            M::double_product((diff_high, diff_low), inv_sq_pair),
            M::double_product((twice, twice_low), inv_sq_pair),
        ];
        if ORDER == TRIGAMMA {
            return squared;
        }
        let reciprocal = [
            M::double_product((a, a_low), inv_pair),
            M::scale_double(-y, inv_pair),
        ];
        M::double_complex_product(squared, reciprocal)
    }

    /// The reciprocal cube in the recurrence window, sharing the denominator
    /// and the squared components between its two cubic numerators.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn recurrence_cube<M: Multiplier>(a: f64, a_low: f64, y: f64) -> [(f64, f64); 2] {
        let (along, along_error) = M::two_product(a, a);
        let (across, across_error) = M::two_product(y, y);
        let (norm, norm_error) = along.two_sum(across);
        let along_low = M::mul_add(2.0 * a, a_low, along_error);
        let norm_low = norm_error + (along_low + across_error);
        let inverse = 1.0 / norm;
        let inverse_low =
            M::mul_add(-inverse, norm_low, M::exact_mul_add(-inverse, norm, 1.0)) * inverse;
        let (inverse_square, inverse_square_error) = M::two_product(inverse, inverse);
        let (cube, cube_error) = M::two_product(inverse_square, inverse);
        let cube_low = M::mul_add(
            3.0 * inverse_square,
            inverse_low,
            M::mul_add(inverse, inverse_square_error, cube_error),
        );
        let (triple, triple_error) = M::two_product(3.0, norm);
        let triple_low = M::mul_add(3.0, norm_low, triple_error);
        let (real, real_error) = (4.0 * along).two_sum(-triple);
        let (imag, imag_error) = (4.0 * across).two_sum(-triple);
        let real_low = real_error + M::mul_add(4.0, along_low, -triple_low);
        let imag_low = imag_error + M::mul_add(4.0, across_error, -triple_low);
        let cube_pair = (cube, cube_low);
        [
            M::double_product((real, real_low), M::double_product((a, a_low), cube_pair)),
            M::double_product((imag, imag_low), M::scale_double(y, cube_pair)),
        ]
    }
}
