# Extended-exponent double words (`Wide`)

A `Wide` value is $v = (h + l)2^{e}$ with $\vert h\vert \in [1, 2)$ and
$\vert l\vert \le u\vert h\vert$ (or $h = l = 0$), and an `i64` binary
exponent $e$ ($u = 2^{-53}$). Operations are generic over `M: Multiplier`
(`Fma` or `Dekker`), whose products stay exact under hypothesis (R) of
`multiplier.md`; every error bound below covers both multipliers.

| Operation | Hypotheses | Guarantee |
|---|---|---|
| `new((h, l), e)` | unevaluated sum $(h, l)$ | exact renormalization by `TwoSum` (subnormal $l$ error $< 2^{-1074}\vert h\vert$) |
| `times(a, b)` | any two `Wide` values | relative error $\le 3u^2$ (commutative) |
| `plus(a, b)` | any two `Wide` values | error $\le 2u^2(\vert a\vert + \vert b\vert)$ (gap $> 900$ adds $\le 2^{-899}$) |
| `over(a, b)` | nonzero `b` | relative error $\le 20u^2$ |
| `sqrt(v)` | nonnegative `v` | relative error $\le 5.2u^2$ |
| `power(v, p)` | integer $p \ge 0$ | relative error $\le (1 + 3u^2)^{p - 1} - 1$ ($p \ge 1$; exact $1$ for $p = 0$) |
| `complex_product`, `complex_square` | `[Wide; 2]` pairs | error $\le 5.01u^2\vert a\vert\vert b\vert$ per component ($\le 8u^2\vert a\vert\vert b\vert$ modulus) |
| `complex_reciprocal` | nonzero `[Wide; 2]` | error $\le 25u^2/\vert z\vert$ per component |
| `scale`, `negated`, `size` | any `Wide` | exact |
| `split_u64(v)` | any `u64` | exact split $(h, l)$ with $h + l = v$ |
| `round` | any `Wide` | single rounding via `Scaled` (normal, subnormal, zero, overflow) |

## Real operations

- `new` adds an unevaluated pair by `TwoSum` (exact) and scales both words by
  the exponent of the sum. The scaling is exact, except that a low word may
  underflow when scaled down, with an absolute error below $2^{-1074}\vert h\vert$.
- `times` orders the larger high word first for commutativity and calls
  `M::double_product` (`multiplier.md`), forming the exact product of the
  high words and $\operatorname{RN}(h_{1}l_{2} + \operatorname{RN}(l_{1}(h_{2} + l_{2}) + e))$
  within $3u^2$ relative.
- `plus` aligns the operand with the smaller exponent to the larger, adds the
  high words by `TwoSum`, and rounds the low words and error twice: within
  $2u^2$ of the sum of the magnitudes. An operand below $2^{-900}$ of the other
  (exponent gap beyond 900) is dropped, a relative $2^{-899}$ of the larger.
- `over` divides by a nonzero value via `M::double_divide`:
  $q = \operatorname{RN}(h_{1}\operatorname{RN}(1/h_{2})) \in (1/2, 2)$,
  exact remainder $h_{1} - qh_{2}$ (`exact_mul_add`), and low-word correction
  within $20u^2$ relative (`complex_bearing.md`).
- `power` raises $v$ to $p \ge 1$ in at most $2\lfloor\log_{2} p\rfloor$
  `times` steps. Unrolling the squarings gives $p - 1$ products, bounding the
  relative error by $(1 + 3u^2)^{p - 1} - 1$.

## Complex operations

- `complex_square`, `complex_product`, `complex_reciprocal`, and `complex_power`
  compose `times`, `plus`, `scale`, and `over` on `[Wide; 2]` pairs.
- Each `complex_product` has absolute error below $5.01u^2|a||b|$ per component
  (below $8u^2|a||b|$ in modulus), and `complex_square` uses exact doubling
  `scale(1)` on $ab$.
- `complex_reciprocal` forms $a^2 + b^2$ with nonnegative terms (within $5u^2$)
  and divides each coordinate via `M::double_divide` (within $25u^2$).
- `complex_power` squares with `complex_square` and accumulates in at most
  $2\lfloor\log_{2} p\rfloor$ complex steps, propagating errors across the
  unrolled $p - 1$ factors.

## Conversion and rounding

- `scale` adds $n$ to $e$ when $h \ne 0$ and leaves zero unchanged: exact.
- `split_u64` splits any 64-bit unsigned integer into its upper and lower
  32-bit halves as exact binary64 floats with $h + l = v$ and no rounding.
- `pair` returns $(2^{e + n}h, 2^{e + n}l)$ for a shift $n$, each word scaled
  once (`Binary::scale`): exact while both stay normal; a low word below the
  normal range rounds with an absolute error below $2^{-1074}$.
- `round` rounds $(h + l)2^{e}$ once through `Scaled` (`scaled.md`: `float`,
  `add` with $|l| < 2^{-17}|h|$, `scale`, `round`), with overflow to infinity
  and underflow to a subnormal value or a signed zero. Exponents above 1024
  give $|v| \ge 2^{1024}$ (infinity); exponents below $-1100$ give
  $|v| < 2^{-1099}$ (signed zero); both saturate before entering `Scaled`.
