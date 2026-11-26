//! Local Taylor and asymptotic series evaluators for the first-quadrant
//! Faddeeva kernels (`faddeeva.rs`):
//!
//! - `Faddeeva::row`: real-coefficient Taylor polynomial of degree at most 31
//!   for $F(j/2 + t)$ (`FADDEEVA_ROWS`) or $D(j/2 + t)$ (`FADDEEVA_DAWSON`),
//!   using adaptive real double-word Goertzel evaluation on the head
//!   ($H \in \lbrace 4, 5, 7, 9\rbrace$ according to $|t|^2 \le 2^{-8}, 2^{-6}, 2^{-4}$,
//!   or above) and single-word four-term real blocks on the truncated tail
//!   (degrees 15, 18, 22, or 31).
//! - `Faddeeva::cell`: complex-coefficient Taylor polynomial for $w$ on the
//!   unit cells (`FADDEEVA_CELLS`), of degree 31, 25, or 22 by cell (`NEAR`,
//!   `MIDDLE`), using Estrin's scheme on the tail and double-word complex
//!   Horner on the first 7, 6, or 5 coefficients (the last two beside the
//!   tail).
//! - `Faddeeva::far`: asymptotic series $i\zeta\sum_{n < N} c_{n}\zeta^{2n}$
//!   with $\zeta = 1/z = p - iq$ from a single reciprocal $1/|z|^2$ and
//!   adaptive truncation ($N = 10$ from $|z| = 32$, $14$ from $16$, $18$ from
//!   $12$, $32$ below).
//!
//! The proofs are in `faddeeva_series.md`, and `faddeeva.py` generates the
//! tables and certifies every error sum.

use super::{Binary, Faddeeva, Multiplier, SHIFT, Tables};

/// The first cell of each column $n$ of `FADDEEVA_CELLS`.
const COLUMNS: [usize; 8] = [0, 8, 16, 24, 31, 38, 44, 49];

/// The cells, as bits of their index in `FADDEEVA_CELLS`, whose polynomial
/// has degree 31 and 7 double words (`NEAR`: the cells at $1 + i$, $1 + 2i$,
/// $2 + i$, $3 + i$, $4 + i$) or degree 25 and 6 double words (`MIDDLE`); the
/// others take degree 22 and 5 double words (`faddeeva.py`).
const NEAR: u64 = 0x0101_0103;
const MIDDLE: u64 = 0x40_8202_060c;

impl Faddeeva {
    /// The row polynomial at $t = (u - j/2) + iv$ for the nearest $j/2$ to
    /// $u \in [0, 8.25)$; in single words to degree 21 when `NARROW` is set.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn row<M: Multiplier, const NARROW: bool>(
        along: f64,
        across: f64,
        heads: &[[[f64; 2]; 7]; 17],
        tails: &[[f64; 25]; 17],
    ) -> [(f64, f64); 2] {
        let shifted = M::mul_add(along, 2.0, SHIFT);
        let nearest = shifted - SHIFT;
        let row = usize::try_from(shifted.to_bits().wrapping_sub(SHIFT.to_bits())).unwrap_or(0);
        let head = heads.get(row).unwrap_or(&heads[0]);
        let tail = tails.get(row).unwrap_or(&tails[0]);
        let real = M::mul_add(nearest, -0.5, along);
        if NARROW {
            Self::row_single::<M>([real, across], *head, *tail)
        } else {
            Self::real_taylor::<M>((real, across), head, tail)
        }
    }

    /// The cell polynomial of $w$ for $x, y \ge 1/2$ and $|z| < 8$; in single
    /// words to degree 20 when `NARROW` is set.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn cell<M: Multiplier, const NARROW: bool>(x: f64, y: f64) -> [(f64, f64); 2] {
        let column = x + SHIFT;
        let line = y + SHIFT;
        let column_index =
            usize::try_from(column.to_bits().wrapping_sub(SHIFT.to_bits() + 1)).unwrap_or(0);
        let line_index =
            usize::try_from(line.to_bits().wrapping_sub(SHIFT.to_bits() + 1)).unwrap_or(0);
        let cell = COLUMNS.get(column_index).copied().unwrap_or(0) + line_index;
        let head = Tables::FADDEEVA_CELLS_HEAD
            .get(cell)
            .unwrap_or(&Tables::FADDEEVA_CELLS_HEAD[0]);
        let tail = Tables::FADDEEVA_CELLS_TAIL
            .get(cell)
            .unwrap_or(&Tables::FADDEEVA_CELLS_TAIL[0]);
        let t = [x - (column - SHIFT), y - (line - SHIFT)];
        if NARROW {
            Self::cell_single::<M>(t, head, tail)
        } else {
            Self::cell_taylor::<M>(
                t,
                head,
                tail,
                1_u64.wrapping_shl(u32::try_from(cell).unwrap_or(0)),
            )
        }
    }

    /// $i\zeta S$ for $|z| \ge 8$ as the double words $R + iJ$; in single words
    /// (to $N = 16$ or 10 terms) when `NARROW` is set.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn far<M: Multiplier, const NARROW: bool>(x: f64, y: f64) -> [(f64, f64); 2] {
        if NARROW {
            return Self::far_single::<M>(x, y);
        }
        let (norm, norm_low) = M::sum_of_squares(x, y);
        let inverse = 1.0 / norm;
        let p = x * inverse;
        let (p_prod, p_err) = M::two_product(p, norm);
        let p_low = M::mul_add(-p, norm_low, (x - p_prod) - p_err) * inverse;
        let q = y * inverse;
        let (q_prod, q_err) = M::two_product(q, norm);
        let q_low = M::mul_add(-q, norm_low, (y - q_prod) - q_err) * inverse;
        let (first, first_error) = M::two_product(p, p);
        let (second, second_error) = M::two_product(q, q);
        let inverse_square = [
            (first - second)
                + M::mul_add(
                    2.0,
                    M::mul_add(p, p_low, -(q * q_low)),
                    first_error - second_error,
                ),
            -2.0 * M::mul_add(p, q, M::mul_add(p, q_low, p_low * q)),
        ];
        let square = M::complex_square(inverse_square);
        let [series, series_imag] = Self::far_series::<M>(norm, inverse_square, square);
        let [extra, extra_imag] = M::complex_product(square, [series, series_imag]);
        let first_low = M::mul_add(2.0 * p, p_low, first_error);
        let second_low = M::mul_add(2.0 * q, q_low, second_error);
        let (three_half_first, three_half_first_err) = first.fast_two_sum(0.5 * first);
        let (three_half_second, three_half_second_err) = second.fast_two_sum(0.5 * second);
        [
            Self::far_component::<M>(
                (q, q_low),
                (-p, extra_imag),
                (three_half_first, three_half_first_err, 1.5, first_low),
                (-0.5 * second, -0.5, second_low),
                extra,
            ),
            Self::far_component::<M>(
                (p, p_low),
                (q, extra_imag),
                (-three_half_second, -three_half_second_err, -1.5, second_low),
                (0.5 * first, 0.5, first_low),
                extra,
            ),
        ]
    }

    /// $\sum_{k = 0}^{31} a_{k}t^k$ for real coefficients (`head` as double words
    /// $a_{0}, \dots, a_{6}$, `tail` as single words $a_{7}, \dots, a_{31}$):
    /// adaptive real double-word Goertzel head ($H = 4, 5, 7, 9$) + single-word
    /// four-term real blocks truncated at $|t|^2 \le 2^{-8}, 2^{-6}, 2^{-4}$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn real_taylor<M: Multiplier>(
        (real, imaginary): (f64, f64),
        head: &[[f64; 2]; 7],
        tail: &[f64; 25],
    ) -> [(f64, f64); 2] {
        let twice = real + real;
        let (real_sq, real_sq_err) = M::two_product(real, real);
        let (imag_sq, imag_sq_err) = M::two_product(imaginary, imaginary);
        let (norm_sq, norm_sq_err) = real_sq.two_sum(imag_sq);
        let s = (-norm_sq, -(norm_sq_err + (real_sq_err + imag_sq_err)));
        let [a0, a1, a2, a3, a4, a5, a6]: [(f64, f64); 7] = [
            head[0].into(),
            head[1].into(),
            head[2].into(),
            head[3].into(),
            head[4].into(),
            head[5].into(),
            head[6].into(),
        ];
        let t1 = [real, imaginary];
        let t2 = [real_sq - imag_sq, twice * imaginary];
        let t3 = M::complex_product(t1, t2);
        let t4 = M::complex_square(t2);
        let (nxt, cur, [tail_re, tail_im]) = if norm_sq <= 0.015_625 {
            if norm_sq <= 0.003_906_25 {
                // |t| <= 1/16: H = 4 (a_0..a_3 DW) + t^4 * (a_4..a_15, 3 blocks).
                let b2 = f64::double_sum(a2, M::scale_double(twice, a3));
                let b1 = Self::goertzel_step::<M>(twice, s, a1, a3, b2);
                let k0 = Self::real_block4::<M>([a4.0, a5.0, a6.0, tail[0]], t1, t2, t3);
                let k1 = Self::real_block4::<M>([tail[1], tail[2], tail[3], tail[4]], t1, t2, t3);
                let k2 = Self::real_block4::<M>([tail[5], tail[6], tail[7], tail[8]], t1, t2, t3);
                let rem = M::complex_mul_add(t4, M::complex_mul_add(t4, k2, k1), k0);
                (b2, b1, M::complex_product(t4, rem))
            } else {
                // 1/16 < |t| <= 1/8: H = 5 (a_0..a_4 DW) + t^5 * (a_5..a_18).
                let b3 = f64::double_sum(a3, M::scale_double(twice, a4));
                let b2 = Self::goertzel_step::<M>(twice, s, a2, a4, b3);
                let b1 = Self::goertzel_step::<M>(twice, s, a1, b3, b2);
                let k0 = Self::real_block4::<M>([a5.0, a6.0, tail[0], tail[1]], t1, t2, t3);
                let k1 = Self::real_block4::<M>([tail[2], tail[3], tail[4], tail[5]], t1, t2, t3);
                let k2 = Self::real_block4::<M>([tail[6], tail[7], tail[8], tail[9]], t1, t2, t3);
                let k3 = [M::mul_add(tail[11], t1[0], tail[10]), tail[11] * t1[1]];
                let c0 = M::complex_mul_add(t4, k1, k0);
                let c1 = M::complex_mul_add(t4, k3, k2);
                let rem = M::complex_mul_add(M::complex_square(t4), c1, c0);
                (b2, b1, M::complex_product(M::complex_product(t1, t4), rem))
            }
        } else if norm_sq <= 0.0625 {
            // 1/8 < |t| <= 1/4: H = 7 (a_0..a_6 DW) + t^7 * (a_7..a_22, 4 blocks).
            let b5 = f64::double_sum(a5, M::scale_double(twice, a6));
            let b4 = Self::goertzel_step::<M>(twice, s, a4, a6, b5);
            let b3 = Self::goertzel_step::<M>(twice, s, a3, b5, b4);
            let b2 = Self::goertzel_step::<M>(twice, s, a2, b4, b3);
            let b1 = Self::goertzel_step::<M>(twice, s, a1, b3, b2);
            let k0 = Self::real_block4::<M>([tail[0], tail[1], tail[2], tail[3]], t1, t2, t3);
            let k1 = Self::real_block4::<M>([tail[4], tail[5], tail[6], tail[7]], t1, t2, t3);
            let k2 = Self::real_block4::<M>([tail[8], tail[9], tail[10], tail[11]], t1, t2, t3);
            let k3 = Self::real_block4::<M>([tail[12], tail[13], tail[14], tail[15]], t1, t2, t3);
            let rem = M::complex_mul_add(
                M::complex_square(t4),
                M::complex_mul_add(t4, k3, k2),
                M::complex_mul_add(t4, k1, k0),
            );
            (b2, b1, M::complex_product(M::complex_product(t3, t4), rem))
        } else {
            // |t| > 1/4: H = 9 (a_0..a_8 DW) + t^9 * (a_9..a_31, 5.75 blocks).
            let (prod, prod_err) = M::two_product(twice, tail[1]);
            let (sum, sum_err) = tail[0].two_sum(prod);
            let b7 = (sum, sum_err + prod_err);
            let b6 = Self::goertzel_step::<M>(twice, s, a6, (tail[1], 0.0), b7);
            let b5 = Self::goertzel_step::<M>(twice, s, a5, b7, b6);
            let b4 = Self::goertzel_step::<M>(twice, s, a4, b6, b5);
            let b3 = Self::goertzel_step::<M>(twice, s, a3, b5, b4);
            let b2 = Self::goertzel_step::<M>(twice, s, a2, b4, b3);
            let b1 = Self::goertzel_step::<M>(twice, s, a1, b3, b2);
            let t8 = M::complex_square(t4);
            let k0 = Self::real_block4::<M>([tail[2], tail[3], tail[4], tail[5]], t1, t2, t3);
            let k1 = Self::real_block4::<M>([tail[6], tail[7], tail[8], tail[9]], t1, t2, t3);
            let k2 = Self::real_block4::<M>([tail[10], tail[11], tail[12], tail[13]], t1, t2, t3);
            let k3 = Self::real_block4::<M>([tail[14], tail[15], tail[16], tail[17]], t1, t2, t3);
            let k4 = Self::real_block4::<M>([tail[18], tail[19], tail[20], tail[21]], t1, t2, t3);
            let k5 = [
                M::mul_add(tail[24], t2[0], M::mul_add(tail[23], t1[0], tail[22])),
                M::mul_add(tail[24], t2[1], tail[23] * t1[1]),
            ];
            let rem = M::complex_mul_add(
                M::complex_square(t8),
                M::complex_mul_add(t4, k5, k4),
                M::complex_mul_add(
                    t8,
                    M::complex_mul_add(t4, k3, k2),
                    M::complex_mul_add(t4, k1, k0),
                ),
            );
            (b2, b1, M::complex_product(M::complex_product(t1, t8), rem))
        };
        let head_re = Self::goertzel_step::<M>(real, s, a0, nxt, cur);
        let head_im = M::scale_double(imaginary, cur);
        [
            f64::double_sum(head_re, (tail_re, 0.0)),
            f64::double_sum(head_im, (tail_im, 0.0)),
        ]
    }

    /// One reassociated Goertzel step `(coeff + s * next) + factor * current`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn goertzel_step<M: Multiplier>(
        factor: f64,
        s: (f64, f64),
        coeff: (f64, f64),
        next: (f64, f64),
        current: (f64, f64),
    ) -> (f64, f64) {
        let (base, base_low) = f64::double_sum(coeff, M::double_product(s, next));
        let (prod, prod_err) = M::two_product(factor, current.0);
        let (sum, sum_err) = base.two_sum(prod);
        (
            sum,
            M::mul_add(factor, current.1, (prod_err + sum_err) + base_low),
        )
    }

    /// $\sum_{k = 0}^{n} a_{k}t^k$ for the complex coefficients of a cell, by
    /// `class` (its bit against `NEAR` and `MIDDLE`), the first $h$ coefficients
    /// as double words and the tail $V = a_{h} + a_{h + 1}t + t^2Y$ in single words,
    /// $Y$ by Estrin's scheme over $a_{h + 2}, \dots, a_{n}$:
    ///
    /// - `NEAR` ($h = 7$, $n = 31$): $a_{6}, \dots, a_{0}$ by Horner's rule on
    ///   double words from $V$;
    /// - `MIDDLE` ($h = 6$, $n = 25$) and the others ($h = 5$, $n = 22$): the head
    ///   $a_{0} + \dots + a_{h - 1}t^{h - 1}$ by Horner's rule on double words
    ///   from $a_{h - 1}$, beside the tail, and $\operatorname{RN}(t^hV)$ added by
    ///   `TwoSum`, $t^h$ from the powers $t^2$ and $t^4$.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn cell_taylor<M: Multiplier>(
        t: [f64; 2],
        head: &[[f64; 4]; 7],
        tail: &[[f64; 2]; 25],
        class: u64,
    ) -> [(f64, f64); 2] {
        let t2 = M::complex_square(t);
        let t4 = M::complex_square(t2);
        let t8 = M::complex_square(t4);
        let [
            _,
            _,
            _,
            _,
            [r4h, r4l, i4h, i4l],
            [r5h, r5l, i5h, i5l],
            [r6h, _, i6h, _],
        ] = *head;
        let (a5, a6) = ([r5h, i5h], [r6h, i6h]);
        #[rustfmt::skip]
        let [
            a7, a8, a9, a10, a11, a12, a13, a14, a15, a16, a17, a18, a19, a20, a21, a22, a23, a24,
            a25, a26, a27, a28, a29, a30, a31,
        ] = *tail;
        if NEAR & class != 0 {
            let t16 = M::complex_square(t8);
            let o0 = M::complex_mul_add(
                t4,
                Self::cell_block::<M>(t, t2, [a13, a14, a15, a16]),
                Self::cell_block::<M>(t, t2, [a9, a10, a11, a12]),
            );
            let o1 = M::complex_mul_add(
                t4,
                Self::cell_block::<M>(t, t2, [a21, a22, a23, a24]),
                Self::cell_block::<M>(t, t2, [a17, a18, a19, a20]),
            );
            let last = M::complex_mul_add(t2, a31, M::complex_mul_add(t, a30, a29));
            let o2 =
                M::complex_mul_add(t4, last, Self::cell_block::<M>(t, t2, [a25, a26, a27, a28]));
            let rest = M::complex_mul_add(t16, o2, M::complex_mul_add(t8, o1, o0));
            let [start, start_imag] = M::complex_mul_add(t2, rest, M::complex_mul_add(t, a8, a7));
            return Self::cell_head::<M, 7>(t, [(start, 0.0), (start_imag, 0.0)], head);
        }
        let ([real, imaginary], [extra, extra_imag]) = if MIDDLE & class != 0 {
            let t16 = M::complex_square(t8);
            let o0 = M::complex_mul_add(
                t4,
                Self::cell_block::<M>(t, t2, [a12, a13, a14, a15]),
                Self::cell_block::<M>(t, t2, [a8, a9, a10, a11]),
            );
            let o1 = M::complex_mul_add(
                t4,
                Self::cell_block::<M>(t, t2, [a20, a21, a22, a23]),
                Self::cell_block::<M>(t, t2, [a16, a17, a18, a19]),
            );
            let last = M::complex_mul_add(t, a25, a24);
            let rest = M::complex_mul_add(t16, last, M::complex_mul_add(t8, o1, o0));
            let value = M::complex_mul_add(t2, rest, M::complex_mul_add(t, a7, a6));
            (
                Self::cell_head::<M, 5>(t, [(r5h, r5l), (i5h, i5l)], head),
                M::complex_product(M::complex_product(t2, t4), value),
            )
        } else {
            let o0 = M::complex_mul_add(
                t4,
                Self::cell_block::<M>(t, t2, [a11, a12, a13, a14]),
                Self::cell_block::<M>(t, t2, [a7, a8, a9, a10]),
            );
            let o1 = M::complex_mul_add(
                t4,
                Self::cell_block::<M>(t, t2, [a19, a20, a21, a22]),
                Self::cell_block::<M>(t, t2, [a15, a16, a17, a18]),
            );
            let rest = M::complex_mul_add(t8, o1, o0);
            let value = M::complex_mul_add(t2, rest, M::complex_mul_add(t, a6, a5));
            (
                Self::cell_head::<M, 4>(t, [(r4h, r4l), (i4h, i4l)], head),
                M::complex_product(M::complex_product(t, t4), value),
            )
        };
        [
            f64::double_sum(real, (extra, 0.0)),
            f64::double_sum(imaginary, (extra_imag, 0.0)),
        ]
    }

    /// $a_{0} + t(a_{1} + \dots + t(a_{c - 1} + tS))$ for the start $S$ (a single
    /// word or a double word) and the first $c$ = `COUNT` coefficients of a cell,
    /// by Horner's rule on double words: the four products of $t$ with the high words are exact
    /// (`two_product`), their difference or sum and its sum with the high word of
    /// the coefficient are exact (`TwoSum`), and the errors of these operations,
    /// the low word of the coefficient, and the products of $t$ with the low
    /// words are summed in four rounded operations.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn cell_head<M: Multiplier, const COUNT: usize>(
        [real, imaginary]: [f64; 2],
        start: [(f64, f64); 2],
        head: &[[f64; 4]; 7],
    ) -> [(f64, f64); 2] {
        let mut value = start;
        for &[re_high, re_low, im_high, im_low] in
            head.get(..COUNT).unwrap_or_default().iter().rev()
        {
            let [(part, part_low), (other, other_low)] = value;
            let (p1, e1) = M::two_product(real, part);
            let (p2, e2) = M::two_product(imaginary, other);
            let (p3, e3) = M::two_product(real, other);
            let (p4, e4) = M::two_product(imaginary, part);
            let (diff, diff_err) = p1.two_sum(-p2);
            let (sum, sum_err) = re_high.two_sum(diff);
            let (cross, cross_err) = p3.two_sum(p4);
            let (total, total_err) = im_high.two_sum(cross);
            value = [
                (
                    sum,
                    M::mul_add(
                        real,
                        part_low,
                        M::mul_add(
                            -imaginary,
                            other_low,
                            ((e1 - e2) + (diff_err + sum_err)) + re_low,
                        ),
                    ),
                ),
                (
                    total,
                    M::mul_add(
                        real,
                        other_low,
                        M::mul_add(
                            imaginary,
                            part_low,
                            ((e3 + e4) + (cross_err + total_err)) + im_low,
                        ),
                    ),
                ),
            ];
        }
        value
    }

    /// $(a_{0} + a_{1}t) + (a_{2} + a_{3}t)t^2$ in single words, the order of
    /// Estrin's scheme.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn cell_block<M: Multiplier>(
        t: [f64; 2],
        t2: [f64; 2],
        [first, second, third, fourth]: [[f64; 2]; 4],
    ) -> [f64; 2] {
        M::complex_mul_add(
            t2,
            M::complex_mul_add(t, fourth, third),
            M::complex_mul_add(t, second, first),
        )
    }

    /// $\sum_{n = 2}^{N - 1} c_{n}v^{n - 2}$ in four-term real blocks: $N = 10$
    /// from $|z| = 32$, $N = 14$ from $16$, $N = 18$ from $12$, and $N = 32$ below.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn far_series<M: Multiplier>(norm: f64, v1: [f64; 2], v2: [f64; 2]) -> [f64; 2] {
        let v3 = M::complex_product(v1, v2);
        let v4 = M::complex_square(v2);
        let w = &Tables::FADDEEVA_ASYMPTOTIC;
        let b0 = Self::real_block4::<M>([w[0], w[1], w[2], w[3]], v1, v2, v3);
        let b1 = Self::real_block4::<M>([w[4], w[5], w[6], w[7]], v1, v2, v3);
        let c0 = M::complex_mul_add(v4, b1, b0);
        if norm >= 1024.0 {
            c0
        } else if norm >= 256.0 {
            let b2 = Self::real_block4::<M>([w[8], w[9], w[10], w[11]], v1, v2, v3);
            M::complex_mul_add(v4, M::complex_mul_add(v4, b2, b1), b0)
        } else {
            let v8 = M::complex_square(v4);
            let b2 = Self::real_block4::<M>([w[8], w[9], w[10], w[11]], v1, v2, v3);
            let b3 = Self::real_block4::<M>([w[12], w[13], w[14], w[15]], v1, v2, v3);
            let c1 = M::complex_mul_add(v4, b3, b2);
            let d0 = M::complex_mul_add(v8, c1, c0);
            if norm >= 144.0 {
                d0
            } else {
                let v16 = M::complex_square(v8);
                let b4 = Self::real_block4::<M>([w[16], w[17], w[18], w[19]], v1, v2, v3);
                let b5 = Self::real_block4::<M>([w[20], w[21], w[22], w[23]], v1, v2, v3);
                let b6 = Self::real_block4::<M>([w[24], w[25], w[26], w[27]], v1, v2, v3);
                let c2 = M::complex_mul_add(v4, b5, b4);
                let b7 = [M::mul_add(w[29], v1[0], w[28]), w[29] * v1[1]];
                let c3 = M::complex_mul_add(v4, b7, b6);
                M::complex_mul_add(v16, M::complex_mul_add(v8, c3, c2), d0)
            }
        }
    }

    /// One component of `far`: absorbs the leading $O(|z|^{-2})$ term into `base`.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    fn far_component<M: Multiplier>(
        (base, base_low): (f64, f64),
        (cross_factor, extra_imag): (f64, f64),
        (major, major_err, major_scale, major_low): (f64, f64, f64, f64),
        (minor, minor_scale, minor_low): (f64, f64, f64),
        extra: f64,
    ) -> (f64, f64) {
        let (lead, lead_err) = major.two_sum(minor);
        let tail = M::mul_add(
            major_scale,
            major_low,
            M::mul_add(minor_scale, minor_low, (major_err + lead_err) + extra),
        );
        let (scaled, scaled_err) = M::two_product(base, lead);
        let (high, sum_err) = base.fast_two_sum(scaled);
        let low = M::mul_add(
            base,
            tail,
            M::mul_add(
                cross_factor,
                extra_imag,
                (M::mul_add(base_low, lead, base_low) + scaled_err) + sum_err,
            ),
        );
        (high, low)
    }

    /// $a_{0} + a_{1} t + a_{2} t^2 + a_{3} t^3$ for four real coefficients.
    #[expect(
        clippy::inline_always,
        reason = "Kernel helpers stay inside the FMA-enabled dispatcher"
    )]
    #[inline(always)]
    pub fn real_block4<M: Multiplier>(
        [a0, a1, a2, a3]: [f64; 4],
        [t1r, t1i]: [f64; 2],
        [t2r, t2i]: [f64; 2],
        [t3r, t3i]: [f64; 2],
    ) -> [f64; 2] {
        [
            M::mul_add(a3, t3r, M::mul_add(a2, t2r, M::mul_add(a1, t1r, a0))),
            M::mul_add(a3, t3i, M::mul_add(a2, t2i, a1 * t1i)),
        ]
    }
}
