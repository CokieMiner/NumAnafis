//! The steps shared by the kernels of the error functions and Dawson's
//! integral: a double-word odd series below $1/4$, the polynomial of a row of
//! a table, found by binade with sixteen rows per binade (eight for binary32)
//! or by the caller, and the product
//! of an exponential $2^m T(1 + t)$ by a double word. The proofs are in
//! `gaussian.md`.

use super::{Multiplier, Power, Scaled};

/// The steps shared by the error function kernels.
#[derive(Clone, Copy, Debug)]
pub struct Gaussian;

impl Gaussian {
    /// $2^{-900}$: below it an odd series is $c_{0}x$ within a relative
    /// $2^{-1799}$, and from it on the product by $x$ in `odd` is exact.
    pub const TINY: f64 = f64::from_bits(0x07b0_0000_0000_0000);

    /// 32: the end of the row tables, where the asymptotic series take over.
    pub const LARGE: f64 = 32.0;

    /// $2^{900}$: from it on the asymptotic series is its first term within a
    /// relative $2^{-1800}$, and below it both $a$ and $1/a$ stay inside
    /// `Dekker`'s range hypothesis.
    pub const HUGE: f64 = f64::from_bits(0x7830_0000_0000_0000);

    /// $a\thinspace p(a^2)$ for $a \in [2^{-900}, 1/4)$ as $h + l$, with the
    /// words $c_{0}, c_{0,l}, c_{1}, c_{1,l}, c_{2}, \dots, c_{7}$ of $p$: with
    /// $s + s_{l} = a^2$ exact, $c_{0} + c_{1}s$ as a double word (`Fast2Sum`,
    /// $|c_{1}s| < c_{0}$) plus $c_{0,l} + c_{1}s_{l} + c_{1,l}s + s^2q(s)$,
    /// times $a$ with the exact product of the high word.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn odd<M: Multiplier>(
        a: f64,
        [c0, c0_low, c1, c1_low, c2, c3, c4, c5, c6, c7]: [f64; 10],
    ) -> (f64, f64) {
        let (s, s_low) = M::two_product(a, a);
        let square = s * s;
        let series = M::mul_add(
            square,
            M::mul_add(square, M::mul_add(s, c7, c6), M::mul_add(s, c5, c4)),
            M::mul_add(s, c3, c2),
        );
        let (product, product_error) = M::two_product(c1, s);
        let head = c0 + product;
        let rest = ((c0 - head) + product) + (product_error + c0_low);
        let low = M::mul_add(
            square,
            series,
            M::mul_add(c1_low, s, M::mul_add(c1, s_low, rest)),
        );
        let (high, error) = M::two_product(a, head);
        (high, M::mul_add(a, low, error))
    }

    /// The row polynomial $p(t)$ as $h + l$ for $x \ge 0$ in a table with
    /// sixteen rows per binade from the binade whose word, shifted by 48, is
    /// `base`: `row` at $t = x - c$, exact for the middle $c$ of the row (the
    /// row bits with the next one set).
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn binade<M: Multiplier>(x: f64, rows: &[[f64; 13]], base: usize) -> (f64, f64) {
        let bits = x.to_bits();
        let row = usize::try_from(bits >> 48)
            .unwrap_or(base)
            .wrapping_sub(base);
        Self::row::<M>(
            x - f64::from_bits(((bits >> 47) | 1) << 47),
            rows.get(row).copied().unwrap_or_default(),
        )
    }

    /// The polynomial $p(t)$ of degree 10 of a row as $h + l$: $b_{0} + b_{1}t$
    /// as a double word (`Fast2Sum`, $|b_{1}t| < b_{0}$) plus
    /// $b_{0,l} + b_{1,l}t + t^2q(t)$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn row<M: Multiplier>(
        t: f64,
        [b0, b0_low, b1, b1_low, b2, b3, b4, b5, b6, b7, b8, b9, b10]: [f64; 13],
    ) -> (f64, f64) {
        let square = t * t;
        let fourth = square * square;
        let series = M::mul_add(
            fourth,
            M::mul_add(
                fourth,
                b10,
                M::mul_add(square, M::mul_add(t, b9, b8), M::mul_add(t, b7, b6)),
            ),
            M::mul_add(square, M::mul_add(t, b5, b4), M::mul_add(t, b3, b2)),
        );
        let (product, product_error) = M::two_product(b1, t);
        let head = b0 + product;
        let rest = ((b0 - head) + product) + (product_error + b0_low);
        (
            head,
            M::mul_add(square, series, M::mul_add(b1_low, t, rest)),
        )
    }

    /// $2^m T(1 + t)(h + l)$ as the unevaluated sum of the product $P$ of the
    /// scale $s = 2^m T$ and $h$ and of $\operatorname{RN}(s\operatorname{RN}(t(h + l) + l) + P_{e})$,
    /// $P_{e}$ the error of $P$, where $s$, $P$, and $P_{e}$ are normal.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn product<M: Multiplier>(power: Power, (high, low): (f64, f64)) -> (f64, f64) {
        let scale = f64::from_bits(
            power
                .table
                .wrapping_add((power.exponent << 52).cast_unsigned()),
        );
        let (leading, error) = M::two_product(scale, high);
        (
            leading,
            M::mul_add(scale, M::mul_add(power.tail, high + low, low), error),
        )
    }

    /// `product` near the limits of the format: the exact sum
    /// $Th + T\operatorname{RN}(t(h + l) + l)$ of two products, scaled by $2^m$
    /// and rounded once, also to a subnormal value, zero, or infinity.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helper stays inside the FMA-enabled cold dispatcher"
    )]
    #[inline(always)]
    pub fn cold<M: Multiplier>(power: Power, (high, low): (f64, f64)) -> f64 {
        let table = f64::from_bits(power.table);
        Scaled::sum([
            Scaled::product(table, high),
            Scaled::product(table, M::mul_add(power.tail, high + low, low)),
            Scaled::float(0.0),
        ])
        .scale(power.exponent)
        .round()
    }

    /// $(c_{0} + c_{0,l})x$ rounded once, for the first two words of an odd
    /// series and $|x| < 2^{-900}$, where the series is that term within a
    /// relative $2^{-1799}$.
    pub fn tiny(x: f64, [c0, c0_low, ..]: [f64; 10]) -> f64 {
        Scaled::sum([
            Scaled::product(x, c0),
            Scaled::product(x, c0_low),
            Scaled::float(0.0),
        ])
        .round()
    }

    /// The binary64 value $a\thinspace p(a^2)$ of a single-word polynomial of
    /// degree 5, $a < 1/4$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn odd32<M: Multiplier>(a: f64, [c0, c1, c2, c3, c4, c5]: [f64; 6]) -> f64 {
        let s = a * a;
        let square = s * s;
        a * M::mul_add(
            square,
            M::mul_add(square, M::mul_add(s, c5, c4), M::mul_add(s, c3, c2)),
            M::mul_add(s, c1, c0),
        )
    }

    /// The binary64 value of the single-word row polynomial of degree 8 for
    /// $x \ge 0$ in a table with eight rows per binade from the binade whose
    /// word, shifted by 49, is `base`: `row32` at $t = x - c$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn binade32<M: Multiplier>(x: f64, rows: &[[f64; 9]], base: usize) -> f64 {
        let bits = x.to_bits();
        let row = usize::try_from(bits >> 49)
            .unwrap_or(base)
            .wrapping_sub(base);
        Self::row32::<M>(
            x - f64::from_bits(((bits >> 48) | 1) << 48),
            rows.get(row).copied().unwrap_or_default(),
        )
    }

    /// The binary64 value of a single-word row polynomial $p(t)$ of degree 8.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn row32<M: Multiplier>(t: f64, [b0, b1, b2, b3, b4, b5, b6, b7, b8]: [f64; 9]) -> f64 {
        let square = t * t;
        let fourth = square * square;
        M::mul_add(
            fourth,
            M::mul_add(
                fourth,
                b8,
                M::mul_add(square, M::mul_add(t, b7, b6), M::mul_add(t, b5, b4)),
            ),
            M::mul_add(square, M::mul_add(t, b3, b2), M::mul_add(t, b1, b0)),
        )
    }
}
