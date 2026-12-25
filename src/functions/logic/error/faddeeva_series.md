# Taylor and asymptotic series of the Faddeeva kernel

Hypotheses: `multiplier.md` notation ($u = 2^{-53}$), for both multipliers.
For $z = x + iy$ in the closed first quadrant, `faddeeva_series.rs` provides
the three local and asymptotic series evaluators called by `faddeeva.rs`:
`Faddeeva::row` (real-coefficient Taylor polynomials of $F$ and $D$),
`Faddeeva::cell` (complex-coefficient Taylor polynomials of $w$), and
`Faddeeva::far` (the asymptotic series $i\zeta S$). `faddeeva.py` generates
the tables, checks `COLUMNS`, and certifies every error sum below. The
relative errors before the last rounding (`Fma` / `Dekker`):

| Evaluator | Region | Re | Im |
|---|---|---|---|
| `row` ($F$) | $x \le 1/2$, $y < 8$ | $2^{-60.23}$ / $2^{-60.14}$ | $2^{-58.91}$ / $2^{-58.86}$ |
| `row` ($D$, relative) | $y \le 1/2$, $x < 8$, $x \notin [1/4, 5/4]$ (Re on all $x < 8$) | $2^{-59.23}$ / $2^{-59.12}$ | $2^{-59.23}$ / $2^{-59.12}$ |
| `row` ($D$, near $D' = 0$) | $y \le 1/2$, $x \in [1/4, 5/4]$ | relative above | $2^{-60.29}y$ / $2^{-60.29}y$ |
| `cell` ($w$) | $x, y > 1/2$, $\vert z\vert < 8$ | $2^{-59.26}$ / $2^{-59.15}$ | $2^{-58.49}$ / $2^{-58.35}$ |
| `far` ($i\zeta S/\sqrt\pi$, with remainder) | $\vert z\vert \ge 8$ | $2^{-58.51}$ / $2^{-58.35}$ | $2^{-58.51}$ / $2^{-58.35}$ |

## Taylor tables

Every table row is the Taylor polynomial of degree 31 at its center, with
$a_{0}, \dots, a_{6}$ as double words (the nearest binary64 value and the
nearest binary64 value of the rest) and $a_{7}, \dots, a_{31}$ rounded to
nearest:

- `FADDEEVA_ROWS` ($j = 0, \dots, 16$): $F(j/2 + t)$,
  $F(s) = e^{s^2}\operatorname{erfc} s$, satisfying
  $(k + 1)a_{k + 1} = 2ca_{k} + 2a_{k - 1}$ with $F' = 2sF - \kappa$,
  $\kappa = 2/\sqrt\pi$.
- `FADDEEVA_DAWSON` ($j = 0, \dots, 16$): $D(j/2 + t)$, satisfying
  $(k + 1)a_{k + 1} = -2ca_{k} - 2a_{k - 1}$ with $D' = 1 - 2sD$.
- `FADDEEVA_CELLS`: $w(n + 1 + i(m + 1) + t)$ at the centers of the unit
  cells $[n + 1/2, n + 3/2] \times [m + 1/2, m + 3/2]$ whose lower-left
  corner lies inside $|s| < 8$, column by column (`COLUMNS` gives the first
  cell of each column), satisfying
  $(k + 1)a_{k + 1} = -2ca_{k} - 2a_{k - 1}$ with $w' = -2sw + i\kappa$.
  No sum of two odd squares is $256$ (it is $2 \pmod 8$), so a corner on or
  beyond the circle has $|s|^2 \ge 258/4$, which no computed
  $\operatorname{RN}(x^2 + \operatorname{RN}(y^2)) < 64$ reaches.

`faddeeva.py` computes 60 coefficients in ball arithmetic and bounds the
rest by Cauchy's estimate on the disk of radius 2 about the center, where

- $|F(s)| \le 1$ for $\operatorname{Re} s \ge 0$ and
  $|F(s)| \le 2e^{\operatorname{Re}(s^2)} + 1 \le 2e^{(2 - c)^2} + 1$
  otherwise ($F(s) = w(is)$, $|w| \le 1$ in the closed upper half plane, and
  $w(\zeta) = 2e^{-\zeta^2} - w(-\zeta)$);
- $|D(s)| \le |s|e^{(\operatorname{Im} s)^2} \le (c + 2)e^4$ (`dawson.md`);
- $|w(s)| \le 1$ for $m \ge 1$ and $|w(s)| \le 2e + 1$ for $m = 0$.

For real centers the coefficients are real, so with $t = \xi + i\eta$,

$$
|\operatorname{Im}(p - f)| = \Bigl\vert\sum_{k} d_{k}\operatorname{Im} t^k\Bigr\vert,
\qquad \frac{|\operatorname{Im} t^k|}{|\eta|} \le k|t|^{k - 1},
$$

and the imaginary part of every row value is $\eta$ times a bounded function:
the bound is relative to $|\operatorname{Im} f|/|\eta|$, keeping relative
accuracy up to the axis. The row of $D$ at $c = 0$ is odd, its even
coefficients are exact zeros, and its real part keeps the factor $\xi$ in the
same way.

## Real rows

Given $t = \xi + i\eta$ with $|\xi| \le 1/4$ and $|\eta| \le 1/2$, `real_taylor`
forms $r = 2\xi$ (exact), the exact squares $\xi^2$ and $\eta^2$, and the
double word $s = -(\xi^2 + \eta^2)$ ($t^2 = rt + s$). According to the computed
high word of $|t|^2$, it selects an adaptive head length $H$ and truncation
count $M$:

| Threshold on $\vert t\vert^2$ | Head $H$ | Truncation $M$ | Tail blocks |
|---|---|---|---|
| $\le 2^{-8}$ ($\vert t\vert \le 1/16$) | 4 ($a_{0}, \dots, a_{3}$) | 16 ($a_{4}, \dots, a_{15}$) | 3 blocks in $t^4$ |
| $\le 2^{-6}$ ($\vert t\vert \le 1/8$) | 5 ($a_{0}, \dots, a_{4}$) | 19 ($a_{5}, \dots, a_{18}$) | 3.5 blocks in $t^4, t^8$ |
| $\le 2^{-4}$ ($\vert t\vert \le 1/4$) | 7 ($a_{0}, \dots, a_{6}$) | 23 ($a_{7}, \dots, a_{22}$) | 4 blocks in $t^4, t^8$ |
| $> 2^{-4}$ ($\vert t\vert > 1/4$) | 9 ($a_{0}, \dots, a_{8}$) | 32 ($a_{9}, \dots, a_{31}$) | 5.75 blocks in $t^4, t^8, t^{16}$ |

The head $\sum_{k = 0}^{H - 1} a_{k}t^k$ uses real double-word Goertzel
evaluation, associating $(a_{k} + sb_{k + 2}) + rb_{k + 1}$ via
`double_product` and `TwoSum`, finishing at
$a_{0} + sb_{2} + \xi b_{1}$ for the real part and $\eta b_{1}$ (`two_product`
plus one `mul_add`) for the imaginary part; this keeps the factor $\eta$ (and
$\xi$ for the odd row of $D$ at $0$). The tail $t^H\sum_{k = H}^{M - 1} a_{k}t^{k - H}$
is evaluated in single words by four-term real blocks
$a_{m} + a_{m + 1}t + a_{m + 2}t^2 + a_{m + 3}t^3$ combined in powers of
$t^4$ (using the high words of $a_{4}, a_{5}, a_{6}$ when $H < 7$), then
added to the head by `TwoSum`.

The certificate partitions each row domain into $16 \times 16$ boxes (and
subdivides boxes that straddle a radius threshold $2^{-8}, 2^{-6}, 2^{-4}$
into $4 \times 4$ subboxes, allowing a $\pm 8u$ rounding slack on the
computed $|t|^2$), evaluating every branch that intersects a box in interval
arithmetic with tracked factors $|\xi|^i|\eta|^j$ and the exact coefficient list
truncated at $(H, M)$ for that branch. Exact values over each box are
enclosed in centered form: value at the center plus maximum derivative times
the radius, and for a component divided by $\eta$ (or $\xi$),
$G(\eta) = \tfrac{1}{\eta}\int_{0}^{\eta}\operatorname{Re} f'(\xi + is)\thinspace ds$ has
$|G_{\eta}| \le \tfrac{1}{2}\max|f''|$ and $|G_{\xi}| \le \max|f''|$.

## Complex cells

Each cell evaluates its class (`NEAR`, `MIDDLE`, the others; `faddeeva.py`
checks the masks): the first $h$ coefficients as double words, the high
words from $a_{h}$ to $a_{6}$, and the tail words to $a_{n}$:

| Class | Cells | $h$ | $n$ | Head |
|---|---|---|---|---|
| `NEAR` | $1 + i$, $1 + 2i$, $2 + i$, $3 + i$, $4 + i$ | 7 | 31 | from $V$ |
| `MIDDLE` | $1 + 3i$, $1 + 4i$, $2 + 2i$, $2 + 3i$, $3 + 2i$, $4 + 2i$, $5 + i$, $6 + i$ | 6 | 25 | beside $V$ |
| others | the remaining 39 | 5 | 22 | beside $V$ |

The tail $V = (a_{h} + a_{h + 1}t) + t^2Y$ with
$Y = \sum_{k = h + 2}^{n} a_{k}t^{k - h - 2}$ by Estrin's scheme (pairs in
$t$, then powers $t^2$, $t^4$, $t^8$, $t^{16}$ by `complex_square`) is in
single words. A step of Horner's rule on double words multiplies the
current double word by $t$: the four products of $t$ with the high words
are exact (`two_product`), their difference or sum and its sum with the
high word of the coefficient are exact (`TwoSum`), and the errors of these
five operations, the coefficient's low word, and the products of $t$ with
the low words are summed in four rounded operations.

- From $V$ (`NEAR`): the steps run over $a_{6}, \dots, a_{0}$ starting from
  $V$. The head is linear in $V$, so the certificate propagates the error of
  $V$ through one exact complex product by $t^7$ and adds the head's own
  roundings.
- Beside $V$: the steps run over $a_{h - 2}, \dots, a_{0}$ starting from the
  double word $a_{h - 1}$, independently of $V$; then
  $\operatorname{RN}(t^hV)$, with $t^5 = \operatorname{RN}(t \cdot t^4)$ or
  $t^6 = \operatorname{RN}(t^2 \cdot t^4)$ in single words, joins each
  component by `TwoSum` with one rounding of the low words.

The certificate bounds every class over $16 \times 16$ boxes per cell, with
the approximation error of the truncated polynomial (the stored double words
below $a_{h}$, the high words to $a_{6}$, the tail to $a_{n}$).

## Far asymptotic series

For $|z| \ge 8$, `far` computes the double word $N + N_{l} = |z|^2$ by
`sum_of_squares` (relative error at most $3.2u^2$, $|N_{l}| \le 2.01uN$,
`multiplier.md`) and one reciprocal $r = \operatorname{RN}(1/N)$. With
$p = \operatorname{RN}(xr)$, we have $pN = x(1 + e_{p})$ with
$|e_{p}| \le 2.01u$, so $x - \operatorname{RN}(pN)$ is exact by Sterbenz's
lemma; `exact_mul_add(-p, N, x)` yields the remainder $x - pN$ in one rounding
(a single fused operation under `Fma`, or `two_product` followed by
$(x - p_{\mathrm{hi}}) - p_{\mathrm{err}}$ under `Dekker`), and

$$
p_{l} = \operatorname{RN}\bigl(\operatorname{RN}(-p N_{l} + \operatorname{RN}(x - pN)) \cdot r\bigr)
$$

(likewise $q, q_{l}$ for $y$) satisfies $|p_{l}| \le 4.04u|p|$ and
$|(p + p_{l}) - x/|z|^2| \le 28u^2|p|$ for both multipliers. Hence
$p^2$ and $q^2$ have low words below $9.10u$ of the squares (within $90u^2$),
and $v = \zeta^2 = (p - iq)^2$ has $\operatorname{Re} v$ within
$u|\operatorname{Re} v| + 120u^2|v|$ and $\operatorname{Im} v$ a multiple of
$pq$ within a relative $u(1 + 100u)$.

`far_series` evaluates $S'' = \sum_{n = 2}^{N - 1} c_{n}v^{n - 2}$
($c_{n} = (2n - 1)!!/2^n$, `FADDEEVA_ASYMPTOTIC`, exact for $n \le 15$ and
rounded to nearest beyond, shifting $X = v^2 S''$ by less than $2^{-100}$)
in four-term real blocks with four adaptive ranges:

- $N = 10$ for $|z|^2 \ge 1024$ ($|z| \ge 32$);
- $N = 14$ for $|z|^2 \ge 256$ ($|z| \ge 16$);
- $N = 18$ for $|z|^2 \ge 144$ ($|z| \ge 12$);
- $N = 32$ below $|z| = 12$.

With $S = 1 + v/2 + X$ and $R + iJ = i\zeta S$,

$$
R = q + q_{l} + q\Bigl(\frac{3p^2 - q^2}{2} + X_{r}\Bigr) - pX_{i},\qquad
J = p + p_{l} + p\Bigl(\frac{p^2 - 3q^2}{2} + X_{r}\Bigr) + qX_{i}.
$$

In each component (`far_component`), $\tfrac{3}{2}p^2$ (or $\tfrac{3}{2}q^2$)
is formed by exact `Fast2Sum` from the square and half of it, combined with
the minor term by `TwoSum` to form the leading $O(|z|^{-2})$ correction
$\lambda$ ($|\lambda| \le 3/128 < 1$), multiplied by $q$ (or $p$) via exact
`two_product`, and absorbed into the high word by exact `Fast2Sum`, leaving
only $O(|z|^{-4})$ and the residuals in the low word. $\operatorname{Re} X$
and $\operatorname{Im} X$ carry the factors $1$ and $pq$, so $R/q$ and $J/p$
stay within $3/128 + O(|v|^2)$ of $1$. The certificate bounds both components
(including the rounding of `double_product` with $1/\sqrt\pi$) on boxes of
$(p, q)$ over all four ranges: at most $2^{-58.53}$ (`Fma`) and $2^{-58.37}$
(`Dekker`).

**Remainder.** With $A_{N}(z) = \tfrac{i}{\sqrt\pi}\sum_{n < N} c_{n}z^{-2n - 1}$,
$c_{N} = (2N - 1)!!/2^{N}$, on each range
$(R, N) \in \lbrace(8, 32), (12, 18), (16, 14), (32, 10)\rbrace$:

1. $x, y \ge 1/8$: $w(z) = \tfrac{i}{\pi}\int e^{-t^2}(z - t)^{-1}dt$ and
   the expansion of $(z - t)^{-1}$ give
   $|w - A_{N}| \le c_{N}/(\sqrt\pi y|z|^{2N})$, against
   $q/\sqrt\pi = y/(\sqrt\pi|z|^2)$ and $p/\sqrt\pi$ at most
   $64c_{N}R^{2 - 2N}$.
2. $y < 1/8$: $w - A_{N} = e^{-z^2} + i\kappa\rho$ with $\rho = D - D_{N}$,
   $D_{N} = \tfrac{1}{2z}\sum_{n < N} c_{n}z^{-2n}$, $i\kappa D_{N} = A_{N}$.
   Since $1 - 2zD_{N} - D_{N}' = c_{N}z^{-2N}$, $\rho' = -2z\rho + c_{N}z^{-2N}$.
   On the real axis
   $\rho(x) = e^{-x^2}\bigl(\rho(x_{0})e^{x_{0}^2} + c_{N}\int_{x_{0}}^{x} t^{-2N}e^{t^2}dt\bigr)$
   with $x_{0} = \max(6, R/2)$, and the integrand's logarithmic derivative
   $2t - 2N/t$ is at least $L = 2x_{0} - 2N/x_{0} > 1$ on $[x_{0}, x]$, so
   $|\rho(x)| \le e^{x_{0}^2 - x^2}|\rho(x_{0})| + L^{-1}c_{N}x^{-2N}$; along
   the vertical segment $|\rho(x + is)| \le e^{s^2}(|\rho(x)| + c_{N}sx^{-2N})$,
   and $|\operatorname{Im}\rho| \le y\max|\rho'|$. The term $e^{-z^2}$ is
   added below $y = 2^{-15}$ and $x = 26$; elsewhere it is below $2^{-64}$ of
   the real part ($y \ge 2^{-900}$ from $x = 26$ on).
3. $x < 1/8$: $w - A_{N} = \rho_{F}(y - ix)$, $\rho_{F} = F - F_{N}$, with
   $|\rho_{F}(y)| \le c_{N}/(\sqrt\pi y^{2N + 1})$ (the Taylor remainder of
   $e^{-u^2}$ in $F(y) = \tfrac{2}{\sqrt\pi}\int_{0}^{\infty}e^{-u^2 - 2yu}du$),
   $\rho_{F}' = 2s\rho_{F} - \kappa(-1)^N c_{N}s^{-2N}$, and the same segment
   bounds.

Relative to the components the remainder is below $2^{-64.39}$ across all
four ranges, bringing the total `far` relative error to $2^{-58.51}$ (`Fma`)
and $2^{-58.35}$ (`Dekker`); for $D$, item 2 extends to $y \le 1/2$ with
$e^{1/4}$ in place of $e^{1/64}$, within $2^{-63}$.
