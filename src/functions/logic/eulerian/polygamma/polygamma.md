# Polygamma functions of orders 0, 1, and 2

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers; subnormal bounds are in ulps of the
subnormal grid. This file proves the kernels of `polygamma.rs`, which evaluate
`digamma` ($\psi = \Gamma'/\Gamma$), `trigamma` ($\psi'$), `tetragamma`
($\psi''$), and `polygamma` of integer orders $0, 1, 2$ for $x \ge -1/4$, and
dispatch $x < -1/4$ and the cold boundaries to `polygamma_reflection.rs`
(`polygamma_reflection.md`). `polygamma.py` generates the tables and certifies
the approximation errors, the thresholds, and the error sums of both proofs.

| Function, $x \ge -1/4$ | binary64 | binary32 |
|---|---|---|
| `digamma` | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-18}$ ULP |
| `trigamma` | $\le 0.5 + 2^{-5.5}$ ULP | $\le 0.5 + 2^{-19}$ ULP |
| `tetragamma` | $\le 0.5 + 2^{-4}$ ULP | $\le 0.5 + 2^{-16}$ ULP |

With `polygamma_reflection.md`, over the whole real line (pure final-result ULP
everywhere, including root neighborhoods evaluated in 256-bit `Quad` precision):

| Function | binary64 | binary32 |
|---|---|---|
| `digamma` | $\le 0.5 + 2^{-7}$ ULP ($x \ge -1/4$), $\le 0.5 + 2^{-3}$ ULP ($x < -1/4$) | $\le 0.5 + 2^{-18}$ ULP ($x \ge -1/4$), $\le 0.5 + 2^{-17}$ ULP ($x < -1/4$) |
| `trigamma` | $\le 0.5 + 2^{-5.5}$ ULP | $\le 0.5 + 2^{-19}$ ULP |
| `tetragamma` | $\le 0.5 + 2^{-4}$ ULP ($x \ge -1/4$), $\le 0.5 + 2^{-2}$ ULP ($x < -1/4$) | $\le 0.5 + 2^{-16}$ ULP ($x \ge -1/4$), $\le 0.5 + 2^{-14}$ ULP ($x < -1/4$) |

`polygamma(order)` rounds `order` to the nearest integer (halfway cases away
from zero via `Rounding::round`), rejects negative, nonfinite, and out-of-`i64`
values with NaN, and dispatches $0$, $1$, and $2$ to `digamma`, `trigamma`, and
`tetragamma` and orders $n \ge 3$ to `polygamma_higher.rs`
(`polygamma_higher.md`).

The kernels use the positive-zero factorization
$F_{0}(x) = \psi(x)/(x - x_{0})$ (with $x_{0} \in (1, 2)$ the unique positive
zero of $\psi$, analytic and strictly positive on $(0, \infty)$ with
$F_{0}(x_{0}) = \psi'(x_{0})$), $F_{1}(x) = \psi'(x) > 0$,
$F_{2}(x) = \psi''(x) < 0$, the recurrence on $[-1/4, 1/2)$ (DLMF 5.15.5):

$$
\psi^{(m)}(x) = \psi^{(m)}(1 + x) + (-1)^{m + 1}\frac{m!}{x^{m + 1}},
$$

and the asymptotic expansions in $r = 1/x$, $s = r^2$ (DLMF 5.11.2, 5.15.8, 5.15.9):

$$
\psi(x) \sim \ln x - \frac{r}{2} - \sum_{k \ge 1}\frac{B_{2k}}{2k}s^k,
\qquad
\psi'(x) \sim r\Bigl(1 + \frac{r}{2} + \sum_{k \ge 1} B_{2k}s^k\Bigr),
\qquad
\psi''(x) \sim -r^2\Bigl(1 + r + \sum_{k \ge 1}(2k + 1)B_{2k}s^k\Bigr),
$$

whose remainder after any term for $x > 0$ has the sign of the first omitted
term and at most its magnitude.

## Special values and thresholds

- NaN gives NaN. At $\pm 0$, $\psi(\pm 0) = \mp\infty$, $\psi'(\pm 0) = +\infty$,
  and $\psi''(\pm 0) = \mp\infty$ (`-1.0 / x` for $m = 0, 2$). At $+\infty$,
  $\psi(+\infty) = +\infty$, $\psi'(+\infty) = +0$, and $\psi''(+\infty) = -0$.
- Tiny bounds $\tau_{m}$ (`TINY` $= 2^{-995}$, `TINY_SQUARE` $= 2^{-484}$, and `TINY_CUBE`
  $= 2^{-323}$): above them on $[-1/4, 1/2)$, $1/x$, $1/x^2$, and $1/x^3$ and
  their `two_product` remainders are normal and free of overflow; below them
  (`CompletePolygamma` in `polygamma_reflection.md`), $|\psi^{(m)}(1 + x)|$ is below
  $2^{-960}$ of $m!/|x|^{m + 1}$.
- Large bounds $L_{m}$ (`LARGE` $= 2^{969}$ for $m = 0, 1$ and `LARGE_SQUARE` $= 2^{484}$
  for $m = 2$): below them on $[16, \infty)$, $1/x$ and $1/x^2$ and their
  `two_product` errors stay above subnormal underflow; from them on
  (`polygamma_reflection.md`), the terms after the leading term ($\ln x$, $1/x$,
  $-1/x^2$) are below $2^{-968}$ ($m = 0, 1$) or $2^{-483}$ ($m = 2$) of the
  leading term.

## Partition

Binary64, with $(H, T)$ an unevaluated sum:

| Operands | $m = 0$ (`digamma`) | $m = 1$ (`trigamma`) | $m = 2$ (`tetragamma`) |
|---|---|---|---|
| $1/2 \le x < 16$ | $(x - x_{0})F_{0}(x)$ | $F_{1}(x)$ | $F_{2}(x)$ |
| $\tau_{m} \le \vert x\vert$, $-1/4 \le x < 1/2$ | $\psi(1 + x) - 1/x$ | $\psi'(1 + x) + 1/x^2$ | $\psi''(1 + x) - 2/x^3$ |
| $16 \le x < L_{m}$ | asymptotic + `extended` $\ln x$ | asymptotic | asymptotic |
| $0 < \vert x\vert < \tau_{m}$ or $x \ge L_{m}$ | `polygamma_reflection.md` | `polygamma_reflection.md` | `polygamma_reflection.md` |
| $x < -1/4$ | `polygamma_reflection.md` | `polygamma_reflection.md` | `polygamma_reflection.md` |

Binary32 widens $x$ exactly into binary64, evaluates the single-word row
polynomial to degree 9 on $[1/2, 16)$, $(-1)^{m + 1}m!/x^{m + 1} + \psi_{32}^{(m)}(1 + x)$
on $[-1/4, 1/2) \setminus \lbrace 0\rbrace$, and the asymptotic series to $s^4$
on $[16, \infty)$, and rounds once to binary32.

## Approximations

`polygamma.py` certifies each table row against the 30-term Taylor expansion of
$F_{m}$ at the row midpoint $c$ (obtained by differentiating the series of
$\ln\Gamma(c + t)$ and, for $m = 0$, dividing out $c + t - x_{0}$), with Cauchy's
estimate on a circle covered by 256 complex balls (radius $c/2$, $3c/8$,
$5c/8$, or $c/4$, keeping at least $c/16$ away from $x_{0}$ for $m = 0$, and
$c/2$ for $m = 1, 2$):

- `POLYGAMMA_DIGAMMA`, `POLYGAMMA_TRIGAMMA`, `POLYGAMMA_TETRAGAMMA`: 80 rows for
  $[2^e(1 + i/16), 2^e(1 + (i + 1)/16))$, row $16(e + 1) + i$ for
  $e = -1, \dots, 3$, degree 11 at the Chebyshev nodes of $[-h, h]$,
  $h = 2^{e - 5}$, $a_{0}$ and $a_{1}$ double words. On $[-h, h]$ widened by
  $2^{-40}h$:
  - $F_{0}$: $|p - F_{0}| \le 2^{-64.11}F_{0}$ (binary32 degree 9: $2^{-50.96}F_{0}$);
  - $F_{1}$: $|p - F_{1}| \le 2^{-62.49}F_{1}$ (binary32 degree 9: $2^{-47.18}F_{1}$);
  - $F_{2}$: $|p - F_{2}| \le 2^{-60.70}|F_{2}|$ (binary32 degree 9: $2^{-44.29}|F_{2}|$).
- `POLYGAMMA_ZERO`: $x_{0}$ as three words $(z_{0}, z_{1}, z_{2})$ from
  bisection on $(1, 2)$, $|x_{0} - (z_{0} + z_{1} + z_{2})| < 2^{-158}$ and
  $|z_{2}| \le u|z_{1}|$, $|z_{1}| < 2^{-53}$. The binary64 grid on $[1, 2]$
  stays at least $2^{-53.22}$ from $x_{0}$, the $2^{-54}$ grid of $1 \pm x$ at
  least $2^{-55.84}$, and the binary32 grid at least $2^{-26.26}$.
- `POLYGAMMA_SERIES`: $a_{1}, \dots, a_{14}$ for $m = 0, 1, 2$, each within
  $\tfrac{1}{2}\operatorname{ulp}$ of $-B_{2k}/(2k)$, $B_{2k}$, and
  $(2k + 1)B_{2k}$ (the first 9 terms serve real binary64, 4 serve real
  binary32, and all 14 are shared with complex polygamma in
  `complex_polygamma_series.md`). At $x \ge 16$, the remainder after $k = 9$ is
  at most $|a_{10}| \cdot 16^{-20}$ ($2^{-86.9}$, $2^{-82.6}$, and $2^{-78.2}$),
  and after $k = 4$ in binary32 at most $|a_{5}| \cdot 16^{-10}$ ($2^{-46.7}$,
  $2^{-43.4}$, and $2^{-40.0}$).

## Exact steps

- **Rows (`Polygamma::row`).** Each $s \in [1/2, 16)$ lies in a unique binade
  $e \in \lbrace -1, \dots, 3\rbrace$ and subinterval $i \in \lbrace 0, \dots, 15\rbrace$
  of midpoint $c = 2^{e}(1 + (2i + 1)/32)$; the offset $t = s - c$ is exact
  with $|t| \le h = 2^{e - 5}$, and $|a_{1}h| < a_{0}/4$ on every row. The
  leading sum $\operatorname{RN}(a_{0} + \operatorname{RN}(a_{1}t))$ is exact by
  `Fast2Sum` on the `TwoProduct` high word, while the product error, $a_{0, l}$,
  $a_{1, l}t$, the first-order correction $(a_{1} + 2a_{2}t)s_{l}$ (when $s + s_{l}$
  is a double word), and $t^2$ times the Estrin value of $a_{2}, \dots, a_{11}$
  form the low word.
- **Root factor and normalization (`Polygamma::value`).** For $m = 0$,
  $(d, d_{e}) = \operatorname{TwoSum}(s, -z_{0})$ is exact on $[0.75, 2.9]$ by
  Sterbenz's lemma ($d_{e} = 0$). For a single-word argument $s$, either $d = 0$
  or $|d| \ge 2^{-52} > |z_{1}|$, so $d - z_{1}$ is an exact `Fast2Sum`. For a
  double-word argument $s + s_{l} = 1 \pm x$, `TwoSum` folds $s_{l} - z_{1}$
  into the high word $h$ of $s + s_{l} - x_{0}$ before multiplying by the
  interpolated $F_{0}$, keeping $|h_{l}| \le 2^{-49}|h|$ even at the grid point
  nearest $x_{0}$ ($|h| \ge 2^{-55.84}$), and `Fast2Sum` normalizes the output
  pair $(v, v_{l})$ (since $|v_{l}| < 2^{-5}|v|$ for all $m = 0, 1, 2$) so its
  low word satisfies $|v_{l}| \le u|v|$ in both the shifted and reflection paths.
- **Shifted (`Polygamma::shifted`).** On $[-1/4, 1/2)$, $s = \operatorname{RN}(1 + x)$
  and $s_{l} = (1 - s) + x$ are exact by `Fast2Sum`, with $s \in [3/4, 3/2)$ and
  $|s_{l}| \le 2^{e - 53}$. The pole term $P = (-1)^{m + 1}m!/x^{m + 1}$ is
  formed from `TwoProduct` powers of $x$ and corrected by its exact
  multiplication-addition remainder (within $2.01u^2$, $5.5u^2$, and $9.5u^2$
  for `Fma`, twice for `Dekker`). Across $[-1/4, 1/2)$,
  $|P| > 1.5|\psi^{(m)}(1 + x)|$ (`polygamma.py`), so $P + \psi^{(m)}(1 + x)$
  is an exact `Fast2Sum`. On $[-1/4, 0)$ and $(0, 1/2]$ each $\psi^{(m)}$ is
  strictly monotone and sign-definite, so on every certified subinterval $[a, b]$
  its least magnitude occurs at $a$ or $b$.
- **Asymptotic (`Polygamma::asymptotic`).** $r = \operatorname{RN}(1/x)$ with
  $r_{l} = (-rx + 1 - rx_{l})r$ is within $9.1u^2/x$ (`Fma`) or $18.2u^2/x$
  (`Dekker`) of $1/(x + x_{l})$. For $m = 0$, $\ln(x + x_{l}) \ge 4\ln 2 > 2.77$
  exceeds $r/2 \le 1/32$, so $\ln(x + x_{l}) - r/2$ is an exact `Fast2Sum`;
  for $m = 1, 2$, $1 + r/2$ and $1 + r$ are exact `Fast2Sum`s multiplied by
  $(r, r_{l})$ and $-(s, s_{l})$.

## Error sums and bounds

`polygamma.py` propagates every rounding and double-word error across all 80
rows, 64 shifted subintervals plus $|x| \le 1/64$, and $[16, \infty)$:

**Binary64 relative error $\delta$ before the last rounding ($x \ge -1/4$):**

| Path | $m = 0$ `Fma` / `Dekker` | $m = 1$ `Fma` / `Dekker` | $m = 2$ `Fma` / `Dekker` |
|---|---|---|---|
| $[1/2, 16)$ | $2^{-60.52}$ / $2^{-60.26}$ | $2^{-59.05}$ / $2^{-58.82}$ | $2^{-57.60}$ / $2^{-57.40}$ |
| $[-1/4, 1/2)$ | $2^{-61.84}$ / $2^{-61.64}$ | $2^{-60.35}$ / $2^{-60.20}$ | $2^{-60.00}$ / $2^{-59.85}$ |
| $[16, L_{m})$ | $2^{-62.26}$ / $2^{-62.15}$ | $2^{-59.72}$ / $2^{-59.53}$ | $2^{-57.99}$ / $2^{-57.82}$ |

By `quotient.md`, a binary64 result on $x \ge -1/4$ is within $0.5 + 2^{53}\delta$
ULP: $0.5 + 2^{-7.26} < 0.5 + 2^{-7}$ (`digamma`), $0.5 + 2^{-5.82} < 0.5 + 2^{-5.5}$
(`trigamma`), and $0.5 + 2^{-4.40} < 0.5 + 2^{-4}$ (`tetragamma`). In binary32,
the binary64 value on $x \ge -1/4$ is within $2^{-42.93}$, $2^{-43.69}$, and
$2^{-40.26}$, giving $0.5 + 2^{-18.93} < 0.5 + 2^{-18}$,
$0.5 + 2^{-19.69} < 0.5 + 2^{-19}$, and $0.5 + 2^{-16.26} < 0.5 + 2^{-16}$ ULP
(`product.md`, subnormals included).
