//! The fast path of the complex inverse sines (`complex_area_sine.rs`) for
//! $a = |x|$ and $b = |y|$ in $[2^{-240}, 2^{240})$, below $2^{120}$ at $1/z$.
//!
//! The roots $\sqrt{Q}$ and $\sqrt{P}$ of $\sqrt{1 - z^2}$ and
//! $M = P + b^2 + b\sqrt{Q} + a\sqrt{P}$ are double words from exact squares, the
//! logarithm $\ln(1 + 2M)/2$ comes from the reduction of `log.rs` or its
//! series, and the angle from `Bearing`. For binary32 components every
//! square and product is exact in binary64, and the same quantities are one
//! word each, from the binary32 `ln_1p` and angle. The proofs are in
//! `complex_area_sine_window.md`, and `complex_area_sine_window.py` certifies
//! the error sums.

use core::hint::select_unpredictable;

use super::{Bearing, Binary, Multiplier, Reduction, Root};

/// The parts of the complex inverse sines in the window of the fast path.
#[derive(Clone, Copy, Debug)]
pub struct Window;

impl Window {
    /// The angle and the logarithm for $a, b$ in the window:
    /// $\operatorname{atan2}(a, \sqrt{Q})$ with `SINE`, otherwise the angle of
    /// $(\operatorname{sign}(x)\sqrt{P}, b)$, and $\ln(1 + 2M)/2$, all at $1/z$
    /// with `RECIPROCAL`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn parts<M: Multiplier, const RECIPROCAL: bool, const SINE: bool>(
        x: f64,
        along: f64,
        across: f64,
    ) -> (f64, f64) {
        let [real, real_low, imaginary, imaginary_low, scale, scale_low] =
            roots::<M, RECIPROCAL>(along, across);
        // M = sqrt(P)(sqrt(P) + a) + b(b + sqrt(Q)), every term nonnegative:
        // Fast2Sum on the larger of each pair.
        let left_swap = along > imaginary;
        let left_major = select_unpredictable(left_swap, along, imaginary);
        let left_minor = select_unpredictable(left_swap, imaginary, along);
        let (left_sum, left_sum_error) = left_major.fast_two_sum(left_minor);
        let left_sum_low = left_sum_error + imaginary_low;
        let (left, left_error) = M::two_product(imaginary, left_sum);
        let left_low = M::mul_add(
            imaginary,
            left_sum_low,
            M::mul_add(imaginary_low, left_sum, left_error),
        );
        let right_swap = across > real;
        let right_major = select_unpredictable(right_swap, across, real);
        let right_minor = select_unpredictable(right_swap, real, across);
        let (right_sum, right_sum_error) = right_major.fast_two_sum(right_minor);
        let right_sum_low = right_sum_error + real_low;
        let (right, right_low) = M::scale_double(across, (right_sum, right_sum_low));
        let pair_swap = left > right;
        let major = select_unpredictable(pair_swap, left, right);
        let minor = select_unpredictable(pair_swap, right, left);
        let (sum, sum_error) = major.fast_two_sum(minor);
        let sum_low = sum_error + (left_low + right_low);
        // t = 2M, or 2M/|z|^4 with the exact remainder.
        let (ratio, ratio_low) = if RECIPROCAL {
            M::double_divide(
                (sum + sum, sum_low + sum_low),
                (scale, scale_low),
                1.0 / scale,
            )
        } else {
            (sum + sum, sum_low + sum_low)
        };
        let logarithm = Reduction::ln_1p_pair::<M>(ratio, ratio_low);
        // The angle, with the root renormalized by Fast2Sum; a negative first
        // argument (x is not zero here) takes pi minus the angle, by the sign
        // bit of x.
        let (high, low) = if SINE {
            let (root, root_low) = real.fast_two_sum(real_low);
            Bearing::inside::<M, true, false>(along, 0.0, root, root_low)
        } else {
            let (root, root_low) = imaginary.fast_two_sum(imaginary_low);
            let sign = x.to_bits() & 0x8000_0000_0000_0000;
            Bearing::inside::<M, true, false>(
                across,
                0.0,
                f64::from_bits(root.to_bits() ^ sign),
                f64::from_bits(root_low.to_bits() ^ sign),
            )
        };
        (high + low, 0.5 * logarithm)
    }

    /// The binary64 values of the binary32 angle and logarithm for binary32
    /// magnitudes $a, b$, nonzero and, at $1/z$, below $2^{124}$: one word each,
    /// from the exact squares and products of the components.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn parts32<M: Multiplier, const RECIPROCAL: bool, const SINE: bool>(
        x: f64,
        along: f64,
        across: f64,
    ) -> (f64, f64) {
        let (square, other, product) = (along * along, across * across, along * across);
        // E = 1 - a^2 + b^2, or at 1/z E = a^2(a^2 - 1) + b^2(2a^2 + b^2 + 1)
        // = |z|^4 - a^2 + b^2, with an error small against H.
        let (difference, inverse_scale) = if RECIPROCAL {
            let norm = square + other;
            let first = square * (square - 1.0);
            let second = other * (M::mul_add(2.0, square, 1.0) + other);
            (first + second, 1.0 / (norm * norm))
        } else {
            ((1.0 - square) + other, 1.0)
        };
        let modulus = Root::sqrt(M::mul_add(
            difference,
            difference,
            4.0 * (product * product),
        ));
        // The larger root (H + |E|)/2 and its square root; ab over that root
        // is the root of the smaller.
        let total = modulus + difference.abs();
        let first = Root::sqrt(0.5 * total);
        let second = product / first;
        let negative = difference < 0.0;
        let real = select_unpredictable(negative, second, first);
        let imaginary = select_unpredictable(negative, first, second);
        // 2M = 2(sqrt(P)(sqrt(P) + a) + b(b + sqrt(Q))), or 2M/|z|^4.
        let sum = M::mul_add(across, across + real, imaginary * (imaginary + along));
        let ratio = if RECIPROCAL {
            (sum + sum) * inverse_scale
        } else {
            sum + sum
        };
        let angle = if SINE {
            Bearing::inside32::<M>(along, real)
        } else {
            Bearing::inside32::<M>(
                across,
                f64::from_bits(imaginary.to_bits() ^ (x.to_bits() & 0x8000_0000_0000_0000)),
            )
        };
        (angle, 0.5 * Reduction::ln_1p32::<M>(ratio))
    }
}

/// $\sqrt{Q}$ and $\sqrt{P}$ as double words, with the double word $k + k_{l}$
/// of 1 or, at $1/z$, of $|z|^4$: `[sqrt(Q), low, sqrt(P), low, k, k_l]`.
#[expect(
    clippy::inline_always,
    reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
)]
#[inline(always)]
fn roots<M: Multiplier, const RECIPROCAL: bool>(along: f64, across: f64) -> [f64; 6] {
    let (square, square_error) = M::two_product(along, along);
    let (other, other_error) = M::two_product(across, across);
    let (product, product_error) = M::two_product(along, across);
    let (cross, cross_error) = M::two_product(product, product);
    let cross_low = M::mul_add(8.0 * product, product_error, 4.0 * cross_error);
    let quadruple = 4.0 * cross;
    // The double word k + k_l of 1, or of |z|^4 at 1/z.
    let (scale, scale_low) = if RECIPROCAL {
        let (norm, norm_error) = square.two_sum(other);
        let norm_low = norm_error + (square_error + other_error);
        let (fourth, fourth_error) = M::two_product(norm, norm);
        (fourth, M::mul_add(norm + norm, norm_low, fourth_error))
    } else {
        (1.0, -0.0)
    };
    // E = k - a^2 + b^2: two exact sums of the high words, the low terms, and
    // a renormalizing TwoSum.
    let (difference, difference_error) = scale.two_sum(-square);
    let (partial, partial_error) = difference.two_sum(other);
    let rest = (difference_error + partial_error) + ((scale_low + other_error) - square_error);
    let (shift, shift_low) = partial.two_sum(rest);
    // H^2 = E^2 + 4a^2b^2 from the exact squares, the larger first.
    let (shift_square, shift_square_error) = M::two_product(shift, shift);
    let swap = shift_square > quadruple;
    let larger = select_unpredictable(swap, shift_square, quadruple);
    let smaller = select_unpredictable(swap, quadruple, shift_square);
    let gauge = larger + smaller;
    let gauge_low = ((larger - gauge) + smaller)
        + M::mul_add(shift + shift, shift_low, shift_square_error + cross_low);
    let modulus = Root::sqrt(gauge);
    let modulus_low = (M::exact_mul_add(-modulus, modulus, gauge) + gauge_low) * (0.5 / modulus);
    // The larger root (H + |E|)/2: Fast2Sum, H >= |E|.
    let magnitude = shift.abs();
    let magnitude_low = select_unpredictable(shift < 0.0, -shift_low, shift_low);
    let total = modulus + magnitude;
    let total_low = ((modulus - total) + magnitude) + (modulus_low + magnitude_low);
    let (half, half_low) = (0.5 * total, 0.5 * total_low);
    // Its square root, and ab over that for the smaller root.
    let first = Root::sqrt(half);
    let inverse = 1.0 / first;
    let first_low = (M::exact_mul_add(-first, first, half) + half_low) * (0.5 * inverse);
    let (second, second_low) =
        M::double_divide((product, product_error), (first, first_low), inverse);
    // sqrt(Q) = Re sqrt(1 - z^2) and sqrt(P) = |Im sqrt(1 - z^2)|.
    if shift < 0.0 {
        [second, second_low, first, first_low, scale, scale_low]
    } else {
        [first, first_low, second, second_low, scale, scale_low]
    }
}
