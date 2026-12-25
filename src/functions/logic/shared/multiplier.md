# Multipliers: exact products and sums of two products

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `FUSED` | — | `true` for `Fma`, `false` for `Dekker` |
| `two_product` | Range (R); under `Dekker`, $\vert a\vert C, \vert b\vert C$ finite | $p = \operatorname{RN}(ab)$ and $p + e = ab$ exact |
| `mul_add` | Range (R) | $\operatorname{RN}(ab + c)$ (`Fma`); $\operatorname{RN}(\operatorname{RN}(ab) + c)$ (`Dekker`) |
| `exact_mul_add` | Range (R); $\operatorname{RN}(ab) + c$ representable | $\operatorname{RN}(ab + c)$ (exact when $ab + c$ is representable) |
| `two_mul_add` | Range (R); $\vert ab\vert \le \vert c\vert$ or $c = 0$; $c - \operatorname{RN}(ab + c)$ representable | $\vert s + t - (ab + c)\vert \le u^2(\vert s\vert + \vert ab\vert)$, $\vert t\vert \le u(1 + u)(\vert s\vert + \vert ab\vert)$ |
| `sum_of_products` | Range (R) | $\vert r - (ab + cd)\vert \le 2u\vert ab + cd\vert$ ($\le \tfrac32\operatorname{ulp}$ under `Fma`); IEEE signed zero |
| `double_product`, `double_product_norm` | Range (R); normalized double words | Relative error $\le 4u^2$ (`Fma`), $\le 6u^2$ (`Dekker`) for `double_product_norm` |
| `double_reciprocal` | Range (R); $\vert d_{l}\vert \le u\vert d\vert$ | $\vert q + q_{l} - 1/(d + d_{l})\vert \le 9.1u^2/\vert d\vert$ (`Fma`), $18.2u^2/\vert d\vert$ (`Dekker`) |
| `double_sqrt` | Range (R) ($h \ge 2^{-969}$); $\vert h_{l}\vert \le u h$ | Unnormalized pair within $5.2u^2$ relative of $\sqrt{h + h_{l}}$ (`Fma` and `Dekker`) |
| `double_divide`, `double_divide_norm` | Range (R); normalized inputs, `inv` $= \operatorname{RN}(1/d)$ | Relative error $\le 20u^2$ (`double_divide_norm` normalized by `two_sum`) |
| `scale_double` | Range (R) | $p + e = cx$ exact; low-word error $\le u(\vert cx_{l}\vert + \vert e\vert)$ (`+ u\vert cx_{l}\vert` under `Dekker`) |
| `double_power` | Range (R); normalized double word, $p \ge 0$ | Binary exponentiation via `double_product_norm` ($O(p u^2)$ relative) |
| `double_complex_square`, `double_complex_product`, `double_complex_reciprocal` | Range (R); normalized double-word components | Component error $O(u^2)$ of product / reciprocal modulus |
| `complex_square`, `complex_product`, `complex_power`, `complex_mul_add` | Range (R) | Single-word `[re, im]` operations via `mul_add` |

Formats as in `binary.md`; $u = 2^{-p}$. For $x \in [2^e, 2^{e+1})$,
$\operatorname{ulp}(x) = 2^{e - p + 1}$. A kernel is instantiated with `Fma` where the CPU executes fused multiply-adds
(`std` and non-test `no_std` on x86/x86-64 `+fma`, `AArch64`, RISC-V `+d`,
LoongArch `+d`, ARM `+vfp4 +fp64`, PowerPC64, and s390x hard-float, plus
baseline x86/x86-64 `std` via `is_x86_feature_detected!("fma")`) and with
`Dekker` elsewhere (`dispatch.rs`); its proof states the bound of each. On
targets with compile-time FMA, `Dekker` is not compiled.

Range hypothesis **(R)**, established by every caller: no operation overflows,
and every nonzero intermediate value is a normal number. Under (R) floating-point
operations obey the unbounded-exponent model
$\operatorname{RN}(x \circ y) = (x \circ y)(1 + \delta)$, $|\delta| \le u$.

## `two_product`

`(p, e)` with $p = \operatorname{RN}(ab)$ and $p + e = ab$.

- `Fma`: $e = \operatorname{RN}(ab - p)$. The exact difference $ab - p$ is
  representable when $e_a + e_b \ge e_{\min} + p - 1$ (Boldo and Daumas;
  Muller et al., *Handbook of Floating-Point Arithmetic*, 2nd ed., 2018,
  §4.4.1), which (R) implies for nonzero products; so the fused operation
  returns it exactly.
- `Dekker`: Veltkamp's splitting with $C = 2^{\lceil p/2 \rceil} + 1$ and
  Dekker's product (Dekker, *A floating-point technique for extending the
  available precision*, Numer. Math. 18, 1971). In radix 2 the result is exact
  for every precision, including odd $p$, provided no operation overflows and
  no partial product underflows (Boldo, *Pitfalls of a full floating-point
  proof: example on the formal proof of the Veltkamp/Dekker algorithms*,
  IJCAR 2006). Splitting $x$ computes $Cx$, so the callers' ranges also keep
  $|x| C$ finite.

## `mul_add`

`Fma`: $\operatorname{RN}(ab + c)$. `Dekker`:
$\operatorname{RN}(\operatorname{RN}(ab) + c)$. Proofs that use it bound both.

## `exact_mul_add`

Hypothesis: $\operatorname{RN}(ab) + c$ is a value of the format (for example
by Sterbenz's lemma, when $\operatorname{RN}(ab)$ and $-c$ lie within a factor
2 of each other). The result is $\operatorname{RN}(ab + c)$, which is $ab + c$
when $ab + c$ is a value of the format.

- `Fma`: the fused operation rounds $ab + c$ once.
- `Dekker`: with the exact product $ab = p + e$ (`two_product`),
  $s = \operatorname{RN}(p + c) = p + c$ by the hypothesis, and
  $\operatorname{RN}(s + e) = \operatorname{RN}(ab + c)$.

## `two_mul_add`

Hypotheses: $|ab| \le |c|$ or $c = 0$, and $c - \operatorname{RN}(ab + c)$ is
a value of the format (for example by Sterbenz's lemma, when
$|ab| \le |c|/2$). The result $(s, t)$ satisfies

$$
|s + t - (ab + c)| \le u^2(|s| + |ab|), \qquad |t| \le u(1 + u)(|s| + |ab|).
$$

- `Fma`: $s = \operatorname{RN}(ab + c)$, so $x = ab + c - s$ has
  $|x| \le u|s|$; $c - s$ is exact by the second hypothesis, and
  $t = \operatorname{RN}(ab + (c - s)) = \operatorname{RN}(x)$, within $u|x| \le u^2|s|$
  of $x$.
- `Dekker`: with the exact product $ab = p + e$ (`two_product`),
  $|p| \le |c|$ or $c = 0$ by the first hypothesis, so $\text{Fast2Sum}(c, p)$ gives
  $s + g = c + p$ exactly with $|g| \le u|s|$; $|e| \le u|ab|$, and
  $t = \operatorname{RN}(g + e)$ is within $u(|g| + |e|)$ of $g + e$.

## `sum_of_products`

$r \approx x = ab + cd$.

- `Fma`, Kahan's algorithm: $w = \operatorname{RN}(cd)$,
  $e = \operatorname{RN}(w - cd) = w - cd$ (exact as for `two_product`),
  $f = \operatorname{RN}(ab + w)$, $r = \operatorname{RN}(f - e)$. Under (R),
  $|r - x| \le \tfrac32 \operatorname{ulp}(x)$ and $|r - x| \le 2u|x|$
  (Jeannerod, Louvet, and Muller, *Further analysis of Kahan's algorithm for the
  accurate computation of $2 \times 2$ determinants*, Math. Comp. 82, 2013: the
  absolute bound is $(\beta + 1)/2$ ulps in radix $\beta$, attained for
  $\beta = 2$; the relative bound $2u$ is asymptotically optimal).
- `Dekker`, the Cornea–Harrison–Tang method on exact products:
  $r = \operatorname{RN}(\operatorname{RN}(p_1 + p_2) + \operatorname{RN}(e_1 + e_2))$
  with $(p_i, e_i)$ the two exact products. Under (R), $|r - x| \le 2u|x|$
  for radix 2 with ties to even (Jeannerod, *A radix-independent error analysis
  of the Cornea–Harrison–Tang method*, ACM TOMS 42(3), 2016). Since
  $|x| < 2^{p} \operatorname{ulp}(x)$, this is $|r - x| < 2 \operatorname{ulp}(x)$.

**Exact zeros.** Both relative bounds are below $|x|$, so $r = 0$ exactly when
$x = 0$, and then $r$ has the sign of
$\operatorname{RN}(\operatorname{RN}(ab) + \operatorname{RN}(cd))$, the IEEE
value of the textbook sum.

- `Fma`. With nonzero products, $ab = -cd$ gives
  $f = \operatorname{RN}(w - cd) = e$ and $r = f - e = +0$, the IEEE sum of
  two opposite values. With both products zero, $w = cd$, $e = +0$ (a sum of
  opposite zeros), and $r = f - (+0) = f$, the fused sum of the signed zeros
  $ab$ and $cd$.
- `Dekker`. A zero $r$ is replaced by $\operatorname{RN}(p_1 + p_2)$, which is
  that signed zero.

## `double_product`, `double_reciprocal`, and `double_divide`

- `double_product`: for unevaluated sums $x + x_{l}$ and $y + y_{l}$ with
  $|x_{l}| \le \lambda_{x}|x|$ and $|y_{l}| \le \lambda_{y}|y|$, the result is
  the exact product $xy = p + e$ beside
  $c = \operatorname{RN}(xy_{l} + \operatorname{RN}(x_{l}\operatorname{RN}(y + y_{l}) + e))$
  (`Dekker` rounds both products first). Against
  $(x + x_{l})(y + y_{l}) = p + e + xy_{l} + x_{l}(y + y_{l})$, the roundings
  add at most $u|x_{l}||y + y_{l}|$, $u|x_{l}(y + y_{l}) + e|$, and $u|c|$
  (with `Dekker`, also $u|xy_{l}| + u|x_{l}(y + y_{l})|$), each a multiple of
  $u\max(\lambda_{x}, \lambda_{y}, u)|xy|$. `double_product_norm` applies
  `Fast2Sum` to $(p, c)$ to return a normalized double word (relative error
  within $4u^{2}$ under `Fma` and $6u^{2}$ under `Dekker` for normalized
  inputs).
- `double_reciprocal((d, d_l))`: forms $q = \operatorname{RN}(1/d)$, the exact
  residual $r = 1 - qd$ (`exact_mul_add`), and
  $q_{l} = \operatorname{RN}(\operatorname{RN}(-qd_{l} + r)\cdot q)$, giving
  $1/(d + d_{l})$ within $9.1u^{2}/|d|$ (`Fma`) or $18.2u^{2}/|d|$ (`Dekker`)
  for $|d_{l}| \le u|d|$.
- `double_divide((n, n_l), (d, d_l), inv)`: with `inv` $= \operatorname{RN}(1/d)$,
  forms $q = \operatorname{RN}(n\cdot\text{inv})$, the exact remainder
  $r = n - qd$ (`exact_mul_add`), and
  $q_{l} = \operatorname{RN}(\operatorname{RN}(-qd_{l} + \operatorname{RN}(r + n_{l}))\cdot\text{inv})$,
  returning $(n + n_{l})/(d + d_{l})$ as an unevaluated sum (within $20u^{2}$
  relative for normalized inputs). `double_divide_norm` computes
  `inv` $= \operatorname{RN}(1/d)$ and normalizes with an exact `two_sum`.
- `double_sqrt((h, h_l))`: for $h \ge 2^{-969}$ with $|h_{l}| \le u h$, scales
  by $2^{-1000}$ when $h > 2^{1000}$ (exact, keeping
  $r = \operatorname{RN}(\sqrt{w}) \le 2^{500}$ inside `Dekker`'s splitter
  range $r C < 2^{528}$ and $r^{2} \le 2^{1000}$ under (R), then scaling both
  output words back by $2^{500}$; for $h \ge 2^{-969}$, $r^{2}$ satisfies (R)
  for `two_product`). With $r = \operatorname{RN}(\sqrt{w})$ (`root.md`,
  $|r - \sqrt{w}| \le u\sqrt{w}$), $|\operatorname{RN}(r^{2}) - w| \le 4uw$,
  so $w - \operatorname{RN}(r^{2})$ is exact by Sterbenz's lemma and
  `exact_mul_add(-r, r, w)` computes $\operatorname{RN}(w - r^{2})$ directly
  (one fused instruction under `Fma`, or exact `two_product` subtraction under
  `Dekker`). Letting $d = w - r^{2}$ ($|d| \le (2 + u)uw$) and
  $\Delta = d + w_{l}$ ($|\Delta| \le (3 + u)uw$), the computed remainder
  $R = \operatorname{RN}(\operatorname{RN}(d) + w_{l})$ satisfies
  $|R - \Delta| \le u|d| + u((1 + u)|d| + |w_{l}|) \le (5 + 4u + u^{2})u^{2}w$,
  contributing $|R - \Delta|/(2r) \le 2.51u^{2}\sqrt{w}$. Dividing $R$ by exact
  $2r$ adds at most $u|R|/(2r) \le 1.51u^{2}\sqrt{w}$, and truncating
  $\sqrt{r^{2} + \Delta} = r + \Delta/(2r) + O(\Delta^{2}/r^{3})$ omits at most
  $\Delta^{2}/(8r^{3}(1 - |\Delta|/r^{2})^{3/2}) \le 1.14u^{2}\sqrt{w}$.
  Summing the three terms ($2.51 + 1.51 + 1.14 = 5.16 < 5.2$) gives
  $|r + q - \sqrt{w + w_{l}}| \le 5.2u^{2}\sqrt{w + w_{l}}$ for both `Fma` and
  `Dekker` (with $|q| \le 1.51u r$). Nonpositive $h$ returns
  $(\operatorname{RN}(\sqrt{h + h_{l}}), 0)$.

## `scale_double` and complex arithmetic helpers

- `scale_double(c, (x, x_l))`: the specialization of `double_product` to
  $c_{l} = 0$, returning $cx = p + e$ beside $\operatorname{RN}(cx_{l} + e)$,
  within $u(|cx_{l}| + |e|)$ (`Dekker` adds $u|cx_{l}|$).
- `double_power((h, l), p)`: binary exponentiation via `double_product_norm`
  for $p \ge 0$, accumulating at most $2\lfloor\log_2 p\rfloor$ double-word
  products ($p \ge 1$, or $(1, 0)$ for $p = 0$).
- `double_complex_square`, `double_complex_product`, and
  `double_complex_reciprocal`: double-word complex squaring
  $(a + ib)^{2} = (a^{2} - b^{2}) + 2abi$, multiplication
  $(a + ib)(c + id) = (ac - bd) + i(ad + bc)$, and reciprocal
  $(a - ib)/(a^{2} + b^{2})$ built from `double_product_norm`,
  `double_reciprocal`, and `TwoSum`, keeping component errors within $O(u^{2})$
  of the result modulus.
- `complex_square`, `complex_product`, `complex_power`, and `complex_mul_add`:
  single-word complex operations in `[re, im]` pairs built from `mul_add`, used
  on polynomial tails and binary32 fast paths where each kernel's certificate
  tracks the per-component rounding errors.

