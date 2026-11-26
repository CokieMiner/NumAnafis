//! Single-word series of the first-quadrant Faddeeva kernels for the binary32
//! complex error functions: the partition, the tables, and the compositions
//! of `faddeeva.rs`, with each series truncated and summed in binary64 single
//! words (the high words of the tables):
//!
//! - `Faddeeva::row_single`: the rows of $F$ or $D$ to degree 21, the real
//!   coefficients in four-term blocks of $t$, $t^2$, $t^3$ joined by $t^4$,
//!   $t^8$, and $t^{16}$;
//! - `Faddeeva::cell_single`: the cells to degree 20 by Estrin's scheme;
//! - `Faddeeva::far_single`: the asymptotic series to $N = 16$ terms below
//!   $|z| = 16$ and $N = 10$ from it.
//!
//! The proofs are in `faddeeva_narrow.md`, and `faddeeva_narrow.py`
//! certifies the error sums.

use super::{Faddeeva, Multiplier, Tables};

impl Faddeeva {
    /// $\sum_{k = 0}^{21} a_{k}t^k$ for the real coefficients of a row
    /// (`head` high words $a_{0}, \dots, a_{6}$, `tail` $a_{7}, \dots$): the
    /// blocks $a_{4i} + a_{4i + 1}t + a_{4i + 2}t^2 + a_{4i + 3}t^3$, $i < 5$, and
    /// $a_{20} + a_{21}t$, joined by $t^4$, then $t^8$, then $t^{16}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn row_single<M: Multiplier>(
        t: [f64; 2],
        [
            [a0, _],
            [a1, _],
            [a2, _],
            [a3, _],
            [a4, _],
            [a5, _],
            [a6, _],
        ]: [[f64; 2]; 7],
        tail: [f64; 25],
    ) -> [(f64, f64); 2] {
        #[rustfmt::skip]
        let [a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, ..] = tail;
        let t2 = M::complex_square(t);
        let t3 = M::complex_product(t, t2);
        let t4 = M::complex_square(t2);
        let t8 = M::complex_square(t4);
        let t16 = M::complex_square(t8);
        let last = [M::mul_add(a21, t[0], a20), a21 * t[1]];
        let first = M::complex_mul_add(
            t4,
            Self::real_block4::<M>([a4, a5, a6, a7], t, t2, t3),
            Self::real_block4::<M>([a0, a1, a2, a3], t, t2, t3),
        );
        let second = M::complex_mul_add(
            t4,
            Self::real_block4::<M>([a12, a13, a14, a15], t, t2, t3),
            Self::real_block4::<M>([a8, a9, a10, a11], t, t2, t3),
        );
        let third = M::complex_mul_add(
            t4,
            last,
            Self::real_block4::<M>([a16, a17, a18, a19], t, t2, t3),
        );
        let [real, imaginary] =
            M::complex_mul_add(t16, third, M::complex_mul_add(t8, second, first));
        [(real, 0.0), (imaginary, 0.0)]
    }

    /// $\sum_{k = 0}^{20} a_{k}t^k$ for the complex coefficients of a cell
    /// (the high words of the head, then the tail) by Estrin's scheme: pairs in
    /// $t$, then $t^2$, $t^4$, $t^8$, and $t^{16}$, $a_{20}$ joining at $t^4$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn cell_single<M: Multiplier>(
        t: [f64; 2],
        head: &[[f64; 4]; 7],
        tail: &[[f64; 2]; 25],
    ) -> [(f64, f64); 2] {
        let [
            [r0, _, i0, _],
            [r1, _, i1, _],
            [r2, _, i2, _],
            [r3, _, i3, _],
            [r4, _, i4, _],
            [r5, _, i5, _],
            [r6, _, i6, _],
        ] = *head;
        let (a0, a1, a2, a3, a4, a5, a6) = (
            [r0, i0],
            [r1, i1],
            [r2, i2],
            [r3, i3],
            [r4, i4],
            [r5, i5],
            [r6, i6],
        );
        #[rustfmt::skip]
        let [
            a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, ..,
        ] = *tail;
        let t2 = M::complex_square(t);
        let t4 = M::complex_square(t2);
        let t8 = M::complex_square(t4);
        let t16 = M::complex_square(t8);
        let first = M::complex_mul_add(
            t4,
            Self::cell_block::<M>(t, t2, [a4, a5, a6, a7]),
            Self::cell_block::<M>(t, t2, [a0, a1, a2, a3]),
        );
        let second = M::complex_mul_add(
            t4,
            Self::cell_block::<M>(t, t2, [a12, a13, a14, a15]),
            Self::cell_block::<M>(t, t2, [a8, a9, a10, a11]),
        );
        let third = M::complex_mul_add(t4, a20, Self::cell_block::<M>(t, t2, [a16, a17, a18, a19]));
        let [real, imaginary] =
            M::complex_mul_add(t16, third, M::complex_mul_add(t8, second, first));
        [(real, 0.0), (imaginary, 0.0)]
    }

    /// $i\zeta S$ for $|z| \ge 8$ in single words, $\zeta = p - iq = 1/z$ from
    /// $\operatorname{RN}(1/\operatorname{RN}(x^2 + y^2))$, $v = \zeta^2$, and
    /// $S = 1 + v/2 + v^2\sum_{n = 2}^{N - 1} c_{n}v^{n - 2}$ with $N = 10$ from
    /// $|z|^2 = 256$ (two four-term blocks joined by $v^4$) and $N = 16$ below
    /// (with $c_{10}, \dots, c_{13}$ and $c_{14} + c_{15}v$ joined by $v^4$, then
    /// $v^8$):
    /// $R = q\bigl(\tfrac{3p^2 - q^2}{2} + X_{r}\bigr) + (q - pX_{i})$ and
    /// $J = p\bigl(\tfrac{p^2 - 3q^2}{2} + X_{r}\bigr) + (p + qX_{i})$,
    /// $X = v^2S''$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn far_single<M: Multiplier>(x: f64, y: f64) -> [(f64, f64); 2] {
        let norm = M::mul_add(x, x, y * y);
        let inverse = 1.0 / norm;
        let p = x * inverse;
        let q = y * inverse;
        let (first, second) = (p * p, q * q);
        let inverse_square = [first - second, -2.0 * (p * q)];
        let square = M::complex_square(inverse_square);
        let cube = M::complex_product(inverse_square, square);
        let fourth = M::complex_square(square);
        let [
            c2,
            c3,
            c4,
            c5,
            c6,
            c7,
            c8,
            c9,
            c10,
            c11,
            c12,
            c13,
            c14,
            c15,
            ..,
        ] = Tables::FADDEEVA_ASYMPTOTIC;
        let low = M::complex_mul_add(
            fourth,
            Self::real_block4::<M>([c6, c7, c8, c9], inverse_square, square, cube),
            Self::real_block4::<M>([c2, c3, c4, c5], inverse_square, square, cube),
        );
        let series = if norm >= 256.0 {
            low
        } else {
            let pair = [
                M::mul_add(c15, inverse_square[0], c14),
                c15 * inverse_square[1],
            ];
            let high = M::complex_mul_add(
                fourth,
                pair,
                Self::real_block4::<M>([c10, c11, c12, c13], inverse_square, square, cube),
            );
            M::complex_mul_add(M::complex_square(fourth), high, low)
        };
        let [extra, extra_imag] = M::complex_product(square, series);
        [
            (
                M::mul_add(
                    q,
                    M::mul_add(1.5, first, M::mul_add(-0.5, second, extra)),
                    M::mul_add(-p, extra_imag, q),
                ),
                0.0,
            ),
            (
                M::mul_add(
                    p,
                    M::mul_add(0.5, first, M::mul_add(-1.5, second, extra)),
                    M::mul_add(q, extra_imag, p),
                ),
                0.0,
            ),
        ]
    }
}
