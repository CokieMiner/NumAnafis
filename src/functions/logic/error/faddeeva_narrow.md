# Single-word series of the Faddeeva kernel

Hypotheses: `multiplier.md` notation ($u = 2^{-53}$), for both multipliers.
For $z = x + iy$ in the closed first quadrant and the regions of
`faddeeva.md`, `faddeeva_narrow.rs` evaluates in binary64 single words the
series that `faddeeva_series.md` evaluates with double-word heads, from the
same tables (the high words of their double words), truncated; the binary32
complex error compositions (`faddeeva.md`, `complex_error.md`) select these
single-word evaluators. `faddeeva_narrow.py` certifies
every error sum below with the ball model of `faddeeva.py`. The relative
errors before the last rounding (`Fma` / `Dekker`):

| Evaluator | Region | Re | Im |
|---|---|---|---|
| `row_single` ($F$) | $x \le 1/2$, $y < 8$ | $2^{-42.78}$ / $2^{-42.78}$ | $2^{-37.41}$ / $2^{-37.41}$ |
| `row_single` ($D$, relative) | $y \le 1/2$, $x < 8$, $x \notin [1/4, 5/4]$ (Re on all $x < 8$) | $2^{-38.76}$ / $2^{-38.76}$ | $2^{-38.76}$ / $2^{-38.76}$ |
| `row_single` ($D$, near $D' = 0$) | $y \le 1/2$, $x \in [1/4, 5/4]$ | relative above | $2^{-40.13}y$ / $2^{-40.13}y$ |
| `cell_single` ($w$) | $x, y > 1/2$, $\vert z\vert < 8$ | $2^{-40.18}$ / $2^{-40.18}$ | $2^{-38.64}$ / $2^{-38.64}$ |
| `far_single` ($i\zeta S/\sqrt\pi$, with remainder) | $\vert z\vert \ge 8$ | $2^{-42.57}$ / $2^{-42.57}$ | $2^{-42.57}$ / $2^{-42.57}$ |
| P2, $w = e^{-z^2} + i\kappa D$ | $1/2 < x < 8$, $y \le 1/2$ | $2^{-38.53}$ / $2^{-38.53}$ | $2^{-43.24}$ / $2^{-43.24}$ |

## Rows

With $t = \xi + i\eta$ as in `faddeeva_series.md` ($|\xi| \le 1/4$,
$|\eta| \le 1/2$, both exact), the polynomial has degree 21: the high words of
$a_{0}, \dots, a_{6}$ and the tail words $a_{7}, \dots, a_{21}$. The powers
$t^2$, $t^3 = t \cdot t^2$, $t^4$, $t^8$, $t^{16}$ are rounded complex
squares and products; the blocks
$B_{i} = a_{4i} + a_{4i + 1}t + a_{4i + 2}t^2 + a_{4i + 3}t^3$, $i < 5$, are
evaluated by `real_block4` (the real part by three fused operations, the
imaginary part from $a_{4i + 1}\operatorname{Im} t$), with
$P = a_{20} + a_{21}t$, and the value is

$$
\bigl(B_{0} + t^4B_{1}\bigr) + t^8\bigl(B_{2} + t^4B_{3}\bigr) + t^{16}\bigl(B_{4} + t^4P\bigr).
$$

Every imaginary part of a power of $t$ is $\eta$ times a polynomial, so the
imaginary part of the value keeps the factor $\eta$, and for the odd row of $D$
at 0 (even coefficients zero) the real part keeps the factor $\xi$. The
certificate evaluates every operation over the boxes of
`faddeeva_series.md` ($16 \times 16$ per row) with these factors, bounds the
deviation of the stored polynomial of degree 21 from the function by its
expansion to 60 terms and Cauchy's estimate, and takes both relative to the
exact ranges in centered form.

## Cells

The polynomial has degree 20 with complex coefficients (the high words of
$a_{0}, \dots, a_{6}$, then $a_{7}, \dots, a_{20}$), by Estrin's scheme: pairs
in $t$, joined by $t^2$, by $t^4$ (with $a_{20}$ joining there), by $t^8$, and
by $t^{16}$. The certificate bounds it over $16 \times 16$ boxes per cell
with the deviation of the stored polynomial, relative to the least value of
each component.

## Far series

$N_{z} = \operatorname{RN}(x^2 + \operatorname{RN}(y^2))$ is within $2u$ of
$|z|^2$, $r = \operatorname{RN}(1/N_{z})$, and $p = \operatorname{RN}(xr)$,
$q = \operatorname{RN}(yr)$ are within $(1 + u)^2/(1 - 2u - u^2) - 1 < 4.01u$ of
$x/|z|^2$ and $y/|z|^2$. With $v = \zeta^2 = (p - iq)^2$ formed as
$(\operatorname{RN}(p^2) - \operatorname{RN}(q^2), -2\operatorname{RN}(pq))$,

$$
S'' = \sum_{n = 2}^{N - 1} c_{n}v^{n - 2},\qquad X = v^2S'',
$$

with $N = 10$ from $N_{z} \ge 256$ (blocks $c_{2}, \dots, c_{5}$ and
$c_{6}, \dots, c_{9}$ joined by $v^4$) and $N = 16$ below (also
$c_{10}, \dots, c_{13}$ and $c_{14} + c_{15}v$ joined by $v^4$, then $v^8$),
and

$$
R = q\Bigl(\frac{3p^2 - q^2}{2} + X_{r}\Bigr) + (q - pX_{i}),\qquad
J = p\Bigl(\frac{p^2 - 3q^2}{2} + X_{r}\Bigr) + (p + qX_{i}),
$$

the expansion of $i\zeta(1 + v/2 + X)$ of `faddeeva_series.md`.
$\operatorname{Im} X$ carries the factor $pq$, so $R/q$ and $J/p$ stay near
1. The certificate bounds both over boxes of $(p, q)$ with $|p + iq| \le 1/8$
($N = 16$) and $\le 1/16$ ($N = 10$), with $p$ and $q$ carrying their
$4.01u$, and adds the `double_product` with the double word of $1/\sqrt\pi$
($2u + 3u^2$).

**Remainder.** The three items of `faddeeva_series.md` with
$(R, N) \in \lbrace(8, 16), (16, 10)\rbrace$ bound $|w - A_{N}|$ by $2^{-42.59}$
of the components (and the remainder of $D$, item 2 to $y \le 1/2$, by
$2^{-42}$). The ranges are chosen by the computed $N_{z}$, within $2u$ of
$|z|^2$: on the operands with $|z|$ below $R$ by a relative $u$ the
remainder bounds grow by a factor below $(1 + u)^{2N} < 1 + 2^{-47}$,
inside the rounding of the certificate.

## Compositions

The binary32 compositions of `faddeeva.md` use these single-word evaluators;
$e^{-z^2}$ is the binary64 one
(`gaussian_with`, relative $2^{-59.28}$, absolute $2^{-90.99}$). On P2 the
narrow rows of $D$ give $w$ within the errors of the table (`band` of
`faddeeva.py`, the mediant inequality where both terms keep one sign), and
the mirrored Dawson strip of $\operatorname{erf}$ and $\operatorname{erfc}$
within $2^{-38.53}$ of $S$. `complex_error.md` turns these errors into the
binary32 bounds.
