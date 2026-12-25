# Binary formats: error-free sums and scaling

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `SHIFT` rounding | $\vert x\vert < 2^{51}$ (binary64) | $\operatorname{RN}(\operatorname{RN}(x + 1.5\cdot 2^{52}) - 1.5\cdot 2^{52})$ is exact nearest integer (ties to even) |
| `two_sum` | Finite $x, y$, no overflow | $s = \operatorname{RN}(x + y)$, $s + e = x + y$ exact, $\vert e\vert \le \tfrac12\operatorname{ulp}(s) \le u\vert s\vert$ |
| `fast_two_sum` | Finite $x, y$, no overflow, $\vert y\vert \le \vert x\vert$ or $x = 0$ | $s = \operatorname{RN}(x + y)$, $s + e = x + y$ exact |
| `double_sum`, `double_difference` | Unevaluated sums $x + x_{l}, y + y_{l}$, no overflow | Exact `two_sum` on high words plus two roundings at low-word magnitude |
| `double_sum_norm`, `double_difference_norm` | Unevaluated sums $x + x_{l}, y + y_{l}$, no overflow | `double_sum` / `double_difference` normalized by an exact `two_sum` |
| `exponent` | Finite nonzero $x$ | Exact $\lfloor\log_2\vert x\vert\rfloor$ (normal and subnormal) |
| `scale` | Finite $x$, integer $n$ | Correctly rounded $\operatorname{RN}(x 2^n)$ (exact when normal) |

Formats: binary32 ($p = 24$, $e_{\min} = -126$, $e_{\max} = 127$) and
binary64 ($p = 53$, $e_{\min} = -1022$, $e_{\max} = 1023$). Rounding is to
nearest, ties to even. The rounding constant `SHIFT` $= 1.5 \cdot 2^{52}$
maps any $|x| < 2^{51}$ into $[2^{52}, 2^{53})$, where unit spacing rounds
$x$ to the nearest integer (ties to even), and subtracting `SHIFT` recovers
that integer exactly.

## `two_sum`

$$
s = \operatorname{RN}(x + y),\qquad
y' = \operatorname{RN}(s - x),\qquad
e = \operatorname{RN}\bigl(\operatorname{RN}(x - \operatorname{RN}(s - y')) + \operatorname{RN}(y - y')\bigr).
$$

For finite $x, y$ in radix 2 with no overflow, $s + e = x + y$ exactly, for
any ordering of the magnitudes (Knuth, *The Art of Computer Programming*,
vol. 2, §4.2.2, Theorem B; Møller, BIT 5, 1965). Underflow does not affect
it: a sum of two floating-point numbers that falls in the subnormal range is
exact. Moreover $|e| \le \tfrac12 \operatorname{ulp}(s) \le u|s|$.

## `fast_two_sum`, `double_sum`, `double_difference`

- `fast_two_sum(x, y)`: $s = \operatorname{RN}(x + y)$ and
  $e = \operatorname{RN}((x - s) + y)$. When $|y| \le |x|$ or $x = 0$ (more
  generally when the exponent of $x$ is at least that of $y$), $x - s$ is exact
  and $s + e = x + y$ exactly (Dekker, Numer. Math. 18, 1971).
- `double_sum` and `double_difference`: for unevaluated sums $x + x_l$ and
  $y + y_l$, $(s, e) = \operatorname{TwoSum}(x, \pm y)$ is exact and
  $t = \operatorname{RN}(e + \operatorname{RN}(x_l \pm y_l))$ adds two roundings
  at the magnitude of the low words. `double_sum_norm` and
  `double_difference_norm` finish with an exact `two_sum(s, t)` so the output
  is normalized ($\vert t'\vert \le \tfrac{1}{2}\operatorname{ulp}(s')$).

## `exponent`

For a finite nonzero $x$ with biased exponent field $E$ and fraction field
$F$: if $E > 0$, $|x| \in [2^{E - b}, 2^{E - b + 1})$ with bias $b$; if
$E = 0$, $|x| = F \cdot 2^{e_{\min} - p + 1}$ and
$\lfloor \log_2 |x| \rfloor = \lfloor \log_2 F \rfloor + e_{\min} - p + 1$,
where $\lfloor \log_2 F \rfloor$ is the word width minus one minus the leading
zeros of the magnitude word (which equals $F$), with
$e_{\min} - p + 1 = -(b + p - 2)$. Zero is outside this formula: it returns
$-(b + p)$, i.e. $-1076$ in binary64 and $-151$ in binary32.

## `scale`

`scale(x, n)` returns $\operatorname{RN}(x 2^n)$.

- $e_{\min} \le n \le e_{\max}$: $2^n$ is a normal number and one
  multiplication rounds once.
- $n > e_{\max}$: $x 2^{e_{\max}}$ is exact unless it overflows. If it
  overflows, $|x 2^n| \ge 2^{e_{\max} + 1}$ and the infinity is the rounded
  result. The remaining factor is applied the same way; when more than
  $2 e_{\max}$ remains, the clamped exponent still overflows every nonzero
  $x$ ($|x| \ge 2^{e_{\min} - p + 1}$), and zero stays zero.
- $n < e_{\min}$: multiply by $2^{e_{\min} + p}$ and add $-(e_{\min} + p)$ to
  the remaining exponent, which is then below $-p$. If this product is normal
  it is exact and the last multiplication rounds once. If it is subnormal, it
  was rounded, but then $|x 2^{e_{\min} + p}| < 2^{e_{\min}}$ and the exact
  result is below $2^{e_{\min}} 2^{-p} = \tfrac12 2^{e_{\min} - p + 1}$, half the
  least subnormal: the correct result is a signed zero. The computed value is at
  most $2^{e_{\min}} 2^{-p-1}$ after the last multiplication, which also rounds
  to that zero. A second application and the final clamp follow by the same
  argument.

So `scale` is correctly rounded, including overflow to infinity and
underflow to zero, and is exact whenever the result is normal.
