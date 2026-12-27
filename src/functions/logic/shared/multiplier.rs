//! Products of native values with the fused instruction or by Veltkamp–Dekker
//! splitting. Kernels are generic over the `Multiplier` and are dispatched to
//! `Fma` where the CPU executes fused multiply-adds (see `dispatch.rs`).
//!
//! The proofs are in `multiplier.md`.

#[cfg(all(hw_fma, not(any(feature = "std", test))))]
use super::Fused;
use super::{Binary, Root};

/// $2^{1000}$: above it `double_sqrt` scales the operand down by
/// $2^{-1000}$ so the root's square stays finite and inside Dekker's
/// splitter range.
const SQRT_BIG: f64 = f64::from_bits(0x7e70_0000_0000_0000);

/// $2^{-1000}$ and $2^{500}$: the exact scaling `double_sqrt` applies to
/// huge operands and to its result.
const SQRT_DOWN: f64 = f64::from_bits(0x0170_0000_0000_0000);
const SQRT_BACK: f64 = f64::from_bits(0x5f30_0000_0000_0000);

/// How a kernel forms exact products.
pub trait Multiplier {
    /// Whether `mul_add` executes as a single hardware fused rounding (`Fma`)
    /// rather than separate multiply and add (`Dekker`).
    const FUSED: bool;

    /// `(p, e)` with $p = \operatorname{RN}(ab)$ and $p + e = ab$ exact.
    fn two_product(a: f64, b: f64) -> (f64, f64);

    /// $ab + c$ with one rounding (`Fma`) or two (`Dekker`).
    fn mul_add(a: f64, b: f64, c: f64) -> f64;

    /// $\operatorname{RN}(ab + c)$, exact when $ab + c$ is a value of the
    /// format, provided $\operatorname{RN}(ab) + c$ is exact (as when
    /// $\operatorname{RN}(ab)$ and $-c$ lie within a factor 2): the fused
    /// operation, or the exact product $p + e$ summed as $(p + c) + e$.
    fn exact_mul_add(a: f64, b: f64, c: f64) -> f64;

    /// `(s, t)` with $s + t$ within $u^2(|s| + |ab|)$ of $ab + c$ and
    /// $|t| \le u(1 + u)(|s| + |ab|)$, when $|ab| \le |c|$ or $c = 0$, and
    /// $c - \operatorname{RN}(ab + c)$ is a value of the format: the fused
    /// operation and its fused residual $\operatorname{RN}(ab + (c - s))$, or
    /// the exact product $p + e$, $\text{Fast2Sum}(c, p) = (s, g)$, and
    /// $t = \operatorname{RN}(g + e)$.
    fn two_mul_add(a: f64, b: f64, c: f64) -> (f64, f64);

    /// $ab + cd$: Kahan's algorithm with a fused residual (absolute error at
    /// most 1.5 ulp), or the Cornea–Harrison–Tang method on split products
    /// (relative error at most $2u$). An exact zero has the IEEE sign of
    /// $\operatorname{RN}(ab) + \operatorname{RN}(cd)$.
    fn sum_of_products(a: f64, b: f64, c: f64, d: f64) -> f64;

    /// $a^2 + b^2$ as a double word `(high, low)`: one error-free sum of the
    /// squares' high words, then the rounded sum of the low words. Both
    /// squares are nonnegative, so nothing cancels: the relative error is at
    /// most $3.2u^2$ (`quotient.md`, denominator).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn sum_of_squares(a: f64, b: f64) -> (f64, f64) {
        let (a_square, a_error) = Self::two_product(a, a);
        let (b_square, b_error) = Self::two_product(b, b);
        let (high, high_error) = a_square.two_sum(b_square);
        (high, high_error + (a_error + b_error))
    }

    /// $(x + x_{l})(y + y_{l})$ as the unevaluated sum of the exact product
    /// $xy = p + e$ and
    /// $\operatorname{RN}(xy_{l} + \operatorname{RN}(x_{l}\operatorname{RN}(y + y_{l}) + e))$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn double_product((high, low): (f64, f64), (other, other_low): (f64, f64)) -> (f64, f64) {
        let (product, error) = Self::two_product(high, other);
        (
            product,
            Self::mul_add(
                high,
                other_low,
                Self::mul_add(low, other + other_low, error),
            ),
        )
    }

    /// $(x + x_{l})(y + y_{l})$ normalized by `Fast2Sum`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn double_product_norm(left: (f64, f64), right: (f64, f64)) -> (f64, f64) {
        let (high, low) = Self::double_product(left, right);
        high.fast_two_sum(low)
    }

    /// $c(x + x_{l})$ for an exact scalar $c$ and an unevaluated sum: the exact
    /// product $cx = p + e$ beside $\operatorname{RN}(cx_{l} + e)$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn scale_double(factor: f64, (high, low): (f64, f64)) -> (f64, f64) {
        let (product, error) = Self::two_product(factor, high);
        (product, Self::mul_add(factor, low, error))
    }

    /// $1/(d + d_{l})$ as an unevaluated sum: $q = \operatorname{RN}(1/d)$ and
    /// one refined residual step.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn double_reciprocal((divisor, divisor_low): (f64, f64)) -> (f64, f64) {
        let inverse = 1.0 / divisor;
        let residual = Self::mul_add(
            -inverse,
            divisor_low,
            Self::exact_mul_add(-inverse, divisor, 1.0),
        );
        (inverse, residual * inverse)
    }

    /// $\sqrt{h + h_{l}}$ as an unevaluated sum, to about $2^{-105}$
    /// relative: the correctly rounded root of the high word beside the
    /// exact remainder over the doubled root, all remainder terms summed
    /// exactly. The pair is deliberately NOT normalized by `Fast2Sum`:
    /// the high word depends only on the root instruction, keeping the
    /// remainder chain off the critical path of sequential consumers
    /// (an AGM loop); normalize with `fast_two_sum` at the call site when
    /// a normalized pair is needed. The high word must be positive; a zero
    /// high word falls back to the correctly rounded root of the low word
    /// alone, and a negative operand gives NaN. High words above
    /// $2^{1000}$ are scaled down by $2^{-1000}$ first (the root's square
    /// and Dekker's splitter would overflow) and the result is scaled back
    /// exactly.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn double_sqrt((high, low): (f64, f64)) -> (f64, f64) {
        if high <= 0.0 {
            return (Root::sqrt(high + low), 0.0);
        }
        let (word, word_low, back) = if high > SQRT_BIG {
            (high * SQRT_DOWN, low * SQRT_DOWN, SQRT_BACK)
        } else {
            (high, low, 1.0)
        };
        let root = Root::sqrt(word);
        let remainder = Self::exact_mul_add(-root, root, word) + word_low;
        (root * back, remainder / (root + root) * back)
    }

    /// $(n + n_{l})/(d + d_{l})$ as a normalized double word for normal finite
    /// $d \ne 0$: `double_divide` followed by `two_sum`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn double_divide_norm(numerator: (f64, f64), denominator: (f64, f64)) -> (f64, f64) {
        let (high, low) = Self::double_divide(numerator, denominator, 1.0 / denominator.0);
        high.two_sum(low)
    }

    /// $(n + n_{l})/(d + d_{l})$ as an unevaluated sum, reusing `inverse`
    /// ($\approx 1/d$).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn double_divide(
        (numerator, numerator_low): (f64, f64),
        (denominator, denominator_low): (f64, f64),
        inverse: f64,
    ) -> (f64, f64) {
        let quotient = numerator * inverse;
        let remainder = Self::exact_mul_add(-quotient, denominator, numerator);
        (
            quotient,
            Self::mul_add(-quotient, denominator_low, remainder + numerator_low) * inverse,
        )
    }

    /// The quotient of two binary64 unevaluated sums `(high, low)` with
    /// $|\text{low}| \le |\text{high}|$: each sum is renormalized by `Fast2Sum`
    /// into a double word and the two are divided by `divide`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn quotient(numerator: (f64, f64), denominator: (f64, f64)) -> f64 {
        let (high, low) = numerator.0.fast_two_sum(numerator.1);
        let (divisor, divisor_low) = denominator.0.fast_two_sum(denominator.1);
        Self::divide((high, low), (divisor, divisor_low), 1.0 / divisor)
    }

    /// The quotient of two double words `(high, low)`: the estimate through
    /// `inverse`, close to the reciprocal of the denominator's high word,
    /// corrected by the remainder of the high words (one rounding, as
    /// `exact_mul_add`) plus the low words. The error analysis is the division
    /// step of `quotient.md`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn divide(
        (numerator, numerator_low): (f64, f64),
        (denominator, denominator_low): (f64, f64),
        inverse: f64,
    ) -> f64 {
        let estimate = numerator * inverse;
        let remainder = Self::mul_add(
            -estimate,
            denominator_low,
            Self::exact_mul_add(-estimate, denominator, numerator) + numerator_low,
        );
        Self::mul_add(remainder, inverse, estimate)
    }

    /// $(a + ib)^2 = (a^2 - b^2) + 2abi$ in single words.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn complex_square([real, imaginary]: [f64; 2]) -> [f64; 2] {
        [
            Self::mul_add(real, real, -(imaginary * imaginary)),
            (real + real) * imaginary,
        ]
    }

    /// $(a + ib)(c + id) = (ac - bd) + (ad + bc)i$ in single words.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn complex_product([a, b]: [f64; 2], [c, d]: [f64; 2]) -> [f64; 2] {
        [Self::mul_add(a, c, -(b * d)), Self::mul_add(a, d, b * c)]
    }

    /// $(a + ib)(c + id) + (e + if)$ in single words.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn complex_mul_add(
        [left_re, left_im]: [f64; 2],
        [right_re, right_im]: [f64; 2],
        [add_re, add_im]: [f64; 2],
    ) -> [f64; 2] {
        [
            Self::mul_add(left_re, right_re, Self::mul_add(-left_im, right_im, add_re)),
            Self::mul_add(left_re, right_im, Self::mul_add(left_im, right_re, add_im)),
        ]
    }

    /// Double-word complex square $(a + ib)^2$, each coordinate renormalized by
    /// `TwoSum`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn double_complex_square(
        [(real, real_low), (imag, imag_low)]: [(f64, f64); 2],
    ) -> [(f64, f64); 2] {
        let (first, first_error) = Self::two_product(real, real);
        let (second, second_error) = Self::two_product(imag, imag);
        let (re, re_error) = first.two_sum(-second);
        let re_rest = Self::mul_add(
            2.0,
            Self::sum_of_products(real, real_low, -imag, imag_low),
            first_error - second_error,
        );
        let twice = 2.0 * real;
        let (im, im_error) = Self::two_product(twice, imag);
        let im_cross = Self::mul_add(twice, imag_low, 2.0 * real_low * imag);
        [
            re.two_sum(re_error + re_rest),
            im.two_sum(im_error + im_cross),
        ]
    }

    /// Double-word complex product $(a + ib)(c + id)$, each coordinate
    /// renormalized by `TwoSum`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn double_complex_product(
        [(left, left_low), (left_i, left_i_low)]: [(f64, f64); 2],
        [(right, right_low), (right_i, right_i_low)]: [(f64, f64); 2],
    ) -> [(f64, f64); 2] {
        let (first, first_error) = Self::two_product(left, right);
        let (second, second_error) = Self::two_product(left_i, right_i);
        let (re, re_error) = first.two_sum(-second);
        let re_rest = (first_error - second_error)
            + (Self::mul_add(left, right_low, left_low * right)
                - Self::mul_add(left_i, right_i_low, left_i_low * right_i));
        let (third, third_error) = Self::two_product(left, right_i);
        let (fourth, fourth_error) = Self::two_product(left_i, right);
        let (im, im_error) = third.two_sum(fourth);
        let im_rest = (third_error + fourth_error)
            + (Self::mul_add(left, right_i_low, left_low * right_i)
                + Self::mul_add(left_i, right_low, left_i_low * right));
        [
            re.two_sum(re_error + re_rest),
            im.two_sum(im_error + im_rest),
        ]
    }

    /// $(a + ib)^{p}$ in single words for an integer $p \ge 0$ by binary
    /// exponentiation.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn complex_power(mut base: [f64; 2], mut power: u64) -> [f64; 2] {
        if power == 0 {
            return [1.0, 0.0];
        }
        while power & 1 == 0 {
            base = Self::complex_square(base);
            power >>= 1;
        }
        let mut acc = base;
        power >>= 1;
        while power != 0 {
            base = Self::complex_square(base);
            if power & 1 != 0 {
                acc = Self::complex_product(acc, base);
            }
            power >>= 1;
        }
        acc
    }

    /// $(a + ib)^{p}$ in double words for an integer $p \ge 0$ by binary
    /// exponentiation.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn double_complex_power(mut base: [(f64, f64); 2], mut power: u64) -> [(f64, f64); 2] {
        if power == 0 {
            return [(1.0, 0.0), (0.0, 0.0)];
        }
        while power & 1 == 0 {
            base = Self::double_complex_square(base);
            power >>= 1;
        }
        let mut acc = base;
        power >>= 1;
        while power != 0 {
            base = Self::double_complex_square(base);
            if power & 1 != 0 {
                acc = Self::double_complex_product(acc, base);
            }
            power >>= 1;
        }
        acc
    }

    /// $(a_{h} + a_{l})^{p}$ in normalized double words for an integer $p \ge 0$
    /// by binary exponentiation.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn double_power(mut base: (f64, f64), mut power: u64) -> (f64, f64) {
        let mut acc = (1.0_f64, 0.0_f64);
        while power != 0 {
            if power & 1 != 0 {
                acc = Self::double_product_norm(acc, base);
            }
            power >>= 1;
            if power != 0 {
                base = Self::double_product_norm(base, base);
            }
        }
        acc
    }

    /// $1 / (a + ib)$ in normalized double words.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn double_complex_reciprocal(re: (f64, f64), im: (f64, f64)) -> [(f64, f64); 2] {
        let inv = Self::double_reciprocal(f64::double_sum_norm(
            Self::double_product_norm(re, re),
            Self::double_product_norm(im, im),
        ));
        [
            Self::double_product_norm(re, inv),
            Self::double_product_norm((-im.0, -im.1), inv),
        ]
    }
}

/// Products by the target's fused multiply-add instruction.
#[cfg(any(hw_fma_runtime, all(hw_fma, any(feature = "std", not(test)))))]
#[derive(Clone, Copy, Debug)]
pub struct Fma;

#[cfg(any(hw_fma_runtime, all(hw_fma, any(feature = "std", not(test)))))]
impl Multiplier for Fma {
    const FUSED: bool = true;

    #[expect(
        clippy::inline_always,
        reason = "Inlining into the FMA-enabled caller turns `mul_add` into the instruction"
    )]
    #[inline(always)]
    fn two_product(a: f64, b: f64) -> (f64, f64) {
        let product = a * b;
        (product, Self::mul_add(a, b, -product))
    }

    #[expect(
        clippy::inline_always,
        reason = "Inlining into the FMA-enabled caller turns `mul_add` into the instruction"
    )]
    #[inline(always)]
    fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        #[cfg(feature = "std")]
        {
            a.mul_add(b, c)
        }
        #[cfg(not(feature = "std"))]
        {
            Fused::mul_add(a, b, c)
        }
    }

    #[expect(
        clippy::inline_always,
        reason = "Inlining into the FMA-enabled caller turns `mul_add` into the instruction"
    )]
    #[inline(always)]
    fn exact_mul_add(a: f64, b: f64, c: f64) -> f64 {
        Self::mul_add(a, b, c)
    }

    #[expect(
        clippy::inline_always,
        reason = "Inlining into the FMA-enabled caller turns `mul_add` into the instruction"
    )]
    #[inline(always)]
    fn two_mul_add(a: f64, b: f64, c: f64) -> (f64, f64) {
        let sum = Self::mul_add(a, b, c);
        (sum, Self::mul_add(a, b, c - sum))
    }

    #[expect(
        clippy::inline_always,
        reason = "Inlining into the FMA-enabled caller turns `mul_add` into the instruction"
    )]
    #[inline(always)]
    fn sum_of_products(a: f64, b: f64, c: f64, d: f64) -> f64 {
        let rounded = c * d;
        // The exact residual w - cd is subtracted: an exact zero residual is +0,
        // and subtracting it keeps the sign of a zero result.
        let residual = Self::mul_add(-c, d, rounded);
        Self::mul_add(a, b, rounded) - residual
    }
}

/// Products by Veltkamp's splitting and Dekker's exact product.
#[cfg(not(all(hw_fma, any(feature = "std", not(test)))))]
#[derive(Clone, Copy, Debug)]
pub struct Dekker;

#[cfg(not(all(hw_fma, any(feature = "std", not(test)))))]
#[cfg_attr(
    feature = "std",
    expect(
        clippy::suboptimal_flops,
        reason = "Dekker arithmetic intentionally executes without hardware FMA"
    )
)]
impl Multiplier for Dekker {
    const FUSED: bool = false;

    #[inline]
    fn two_product(a: f64, b: f64) -> (f64, f64) {
        /// Veltkamp's binary64 splitting constant $2^{27} + 1$.
        const SPLITTER: f64 = f64::from_bits(0x41a0_0000_0200_0000);
        let product = a * b;
        let a_spread = SPLITTER * a;
        let a_high = a_spread - (a_spread - a);
        let a_low = a - a_high;
        let b_spread = SPLITTER * b;
        let b_high = b_spread - (b_spread - b);
        let b_low = b - b_high;
        let error = ((a_high * b_high - product) + a_high * b_low + a_low * b_high) + a_low * b_low;
        (product, error)
    }

    #[inline]
    fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        a * b + c
    }

    #[inline]
    fn exact_mul_add(a: f64, b: f64, c: f64) -> f64 {
        let (product, error) = Self::two_product(a, b);
        (product + c) + error
    }

    #[inline]
    fn two_mul_add(a: f64, b: f64, c: f64) -> (f64, f64) {
        let (product, error) = Self::two_product(a, b);
        let sum = c + product;
        (sum, (product - (sum - c)) + error)
    }

    #[inline]
    fn sum_of_products(a: f64, b: f64, c: f64, d: f64) -> f64 {
        let (first, first_error) = Self::two_product(a, b);
        let (second, second_error) = Self::two_product(c, d);
        let sum = (first + second) + (first_error + second_error);
        // Only an exact zero gives zero (relative error 2u); the rounded
        // products' sum carries its IEEE sign.
        if sum == 0.0 { first + second } else { sum }
    }
}
