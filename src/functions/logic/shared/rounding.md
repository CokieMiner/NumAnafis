# Rounding to integral values

| Function | binary64 | binary32 |
|---|---|---|
| `floor`, `ceil`, `round`, `trunc`, `fract` | 0 ULP (exact) | 0 ULP (exact) |

Formats: binary32 ($p = 24$, bias 127) and binary64 ($p = 53$, bias 1023).
Every operation returns an exact result: the error is 0 ULP.

With `std`, `floor`, `ceil`, `round`, and `trunc` are the IEEE 754-2019 §5.9
roundToIntegral operations (toward $-\infty$, toward $+\infty$, ties away
from zero, toward zero), which are exact by definition. `fract` is
`x - trunc(x)` in both builds. The rest of this note proves the portable
kernels used without `std`.

## `trunc`

Let $x$ have biased exponent field $E$ and unbiased exponent
$e = E - \text{bias}$. A finite normal $x$ is
$\pm 1.f_1 \dots f_{p-1} \cdot 2^e$.

- $e \ge p - 1$: $\operatorname{ulp}(x) = 2^{e-p+1} \ge 1$, so $x$ is an
  integer. The same branch returns infinities and NaNs ($E$ all ones,
  $e = \text{bias} + 1 > p - 1$) unchanged.
- $e < 0$: $|x| < 1$, so $\operatorname{trunc}(x) = \pm 0$ with the sign
  of $x$. Clearing every bit except the sign gives that zero. Subnormals and
  zeros have $E = 0$, $e = -\text{bias} < 0$, and take this branch.
- $0 \le e < p - 1$: fraction bit $f_k$ has weight $2^{e-k}$. The bits
  with $k > e$ are the fractional part, the lowest $p - 1 - e$ bits of the
  word. Clearing them rounds the magnitude toward zero and keeps the sign. The
  result is not zero because the implicit bit has weight $2^e \ge 1$.

## `floor` and `ceil`

Let $t = \operatorname{trunc}(x)$. For finite $x$ with $|x| < 2^{p-1}$,
$t$ and $t \pm 1$ are integers of magnitude at most $2^{p-1}$, hence
representable, so $t - 1$ and $t + 1$ are exact.

- `floor`: $t > x$ exactly when $x < 0$ has a nonzero fraction; then
  $\lfloor x \rfloor = t - 1$. Otherwise $\lfloor x \rfloor = t$. For
  $x \in (-1, 0)$, $t = -0 > x$ gives $-1$.
- `ceil`: $t < x$ exactly when $x > 0$ has a nonzero fraction; then
  $\lceil x \rceil = t + 1$. For $x \in (-1, 0)$, $t = -0 \not< x$, so
  the result is $-0$, the IEEE result.

For $|x| \ge 2^{p-1}$, infinities, and zeros, $t = x$ and neither
comparison holds. NaN fails both comparisons and returns $t = \text{NaN}$.

## `round`

Let $t = \operatorname{trunc}(x)$ and $r = x - t$. The exact difference is
the value of the fraction bits that `trunc` cleared: a multiple of
$\operatorname{ulp}(x)$ with at most $p - 1$ significant bits, so it is
representable and the subtraction is exact. Also $|r| < 1$, and $r$ has the
sign of $x$ or is zero. Ties away from zero means
$\operatorname{round}(x) = t + \operatorname{sign}(x)$ when $|r| \ge 1/2$
and $t$ otherwise. The comparisons $r \ge 1/2$ and $r \le -1/2$ select
exactly these cases, and $t \pm 1$ is exact as in `floor`. Signed zeros:
$x \in (-1/2, 0)$ returns $t = -0$. Infinities give $r = \text{NaN}$,
both comparisons fail, and $t = x$ is returned; NaN returns NaN.

## `fract`

$x - \operatorname{trunc}(x)$ is exact by the argument for $r$ above. For
infinite $x$ it is $\infty - \infty = \text{NaN}$, as in `std`.
