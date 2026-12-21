# Complex fused multiply-add

$(a + bi)(c + di) + (e + fi) = x + yi$ with $x = ac - bd + e$ and
$y = ad + bc + f$. Each component is written $x = ab + cd + e$ below, for
the general sum. Errors are per component, in ulps of the exact component
(`multiplier.md` notation, $u = 2^{-53}$).

| Format | Bound per component |
|---|---|
| binary64 (both multipliers) | $\le 0.5 + 2^{-33}$ ULP (first level); $0.5 + 2^{-35.6}$ (second level); correctly rounded (exact path) |
| binary32 | $\le 0.5 + 2^{-28}$ ULP |

An exact zero component takes the sign of the IEEE sum of its terms: $-0$
only when $ab$, $cd$, and $e$ are all $-0$. Overflow gives the signed
infinity of the rounded value.

## Binary64 fast path

The inline Level-1 fast path evaluates both components directly without an
input range check and accepts $(r_{\text{re}}, r_{\text{im}})$ only when
$|r_{\text{re}}| + |r_{\text{im}}| \le 2^{1000}$,
$\min(|r_{\text{re}}|, |r_{\text{im}}|) \ge 2^{-900}$, and
$|r| \cdot 2^{16} > P$ on both components.

Any NaN or infinite operand, or any overflow in a product, sum, or Veltkamp
split (`Dekker`), produces a NaN error word (`Inf - Inf` in `two_product` or
`TwoSum`), which fails $|r_{\text{re}}| + |r_{\text{im}}| \le 2^{1000}$.

Every product error word underflows by at most $2^{-1073}$ (at most $2^{-1075}$
under `Fma`, and at most $4 \cdot 2^{-1075}$ across `Dekker`'s four partial
products); `TwoSum` is exact on subnormals (Boldo and Melquiond 2008), and the
three low-word additions add at most $3 \cdot 2^{-1075}$. Relative to
$|x| \ge 2^{-901}$, total underflow is at most $2^{-170}|x| < 2^{-117}u|x|$.
Rejected inputs enter the cold fallback, which checks
$\lbrace 0 \rbrace \cup [2^{-400}, 2^{400}]$ before Level-2 or `Scaled`.

The kernel computes the following, where TwoSum is exact and bounded by
`binary.md`:

1. $(p_1, e_1)$ and $(p_2, e_2)$, the exact products, with
   $|e_i| \le u|p_i|$. Let $P = \max(|p_1|, |p_2|)$.
2. $(s, t) = \text{TwoSum}(p_1, p_2)$, with $|t| \le u|s|$ and $|s| \le 2P$.
3. $(h, z) = \text{TwoSum}(s, e)$, with $|z| \le u|h|$.

Then exactly $x = h + L$ with $L = z + t + e_1 + e_2$. The kernel forms
$\lambda = \operatorname{RN}(\operatorname{RN}(z + t) + \operatorname{RN}(e_1 + e_2))$
and $r = \operatorname{RN}(h + \lambda)$.

**Error before the last rounding.** Let
$\Sigma = |z| + |t| + |e_1| + |e_2| \le u|h| + 4uP$. Three roundings give
$|\lambda - L| \le u\Sigma + u(1 + u)\Sigma = (2u + u^2)\Sigma$. From
$|h| \le |x| + \Sigma$ it follows that $|h| \le (|x| + 4uP)/(1 - u)$, and so
$\Sigma \le (u|x| + 4uP)/(1 - u)$. With $v = h + \lambda = x + (\lambda - L)$:

$$
|v - x| \le 2.01 u^2 |x| + 8.01 u^2 P .
$$

**Acceptance test.** The kernel keeps $r$ when $|r| > 2^{-16} P$. From
$|r - x| \le u|v| + |v - x| \le (u + 2.02u^2)|x| + 8.02u^2 P$:

$$
P (2^{-16} - 8.02u^2) < (1 + 1.01u)|x| ,
$$

so $P < 2^{16}(1 + 2^{-52})|x|$, and

$$
|v - x| \le (2.02 + 8.01 \cdot 2^{16}(1 + 2^{-52})) u^2 |x| < 2^{19.01} u^2 |x| < 2^{-33.99} \operatorname{ulp}(x),
$$

since $|x| < 2^{53} \operatorname{ulp}(x)$. The result is $r = \operatorname{RN}(v)$.

- If $v$ stays in the binade of $x$,
  $|r - x| \le \tfrac12 \operatorname{ulp}(x) + |v - x|$.
- If $v$ crosses the power of two above $x$, $r$ is that power and
  $|r - x| \le |v - x|$.
- If $v$ crosses the power of two below $x$, the spacing there is half
  as large.

Every accepted result is within $0.5 + 2^{-33}$ ULP.

An exact zero $x$ with $P > 0$ gives $|r| \le 8.02u^2 P < 2^{-16} P$, so it
is never accepted.

**Both products zero** ($P = 0$). Then $e_1 = e_2 = 0$, $t = 0$, and
$s + e$ is exact, so $x = h$, the IEEE sum $(p_1 + p_2) + e$ of the
signed terms. An accepted nonzero $r = \operatorname{RN}(h \pm 0) = h$. A
zero $r$ fails the strict test, and the kernel returns $h$.

## Binary64 second level

A first-level result with $|r| \le 2^{-16} P$ and $P > 0$ is refined by
three more error-free sums:

- $(g, k) = \text{TwoSum}(e_1, e_2)$;
- $(m, n) = \text{TwoSum}(t, g)$;
- $(o, q) = \text{TwoSum}(h, m)$.

Exactly $x = o + \Lambda$ with $\Lambda = q + z + n + k$. The kernel forms
$\lambda' = \operatorname{RN}(\operatorname{RN}(q + z) + \operatorname{RN}(n + k))$
and $r' = \operatorname{RN}(o + \lambda')$.

**Bounds.** Since $2uP$ is a floating-point number,
$|g| \le 2uP$ and $|k| \le 2u^2P$. With $|t| \le 2uP$, we get
$|m| \le 4uP$ and $|n| \le 4u^2P$. Also $|z| \le u|h|$ and
$|q| \le u|o|$, and $h = o + q - m$ gives $|h| \le (1 + u)|o| + 4uP$. So

$$
\Sigma' = |q| + |z| + |n| + |k| \le (2u + u^2)|o| + 10u^2 P .
$$

From $|o| \le |x| + \Sigma'$, it follows that
$|o| \le (|x| + 10u^2P)/(1 - 2.01u)$ and
$\Sigma' \le 2.02u|x| + 10.03u^2P$. The three roundings give
$|\lambda' - \Lambda| \le (2u + u^2)\Sigma'$. With
$v' = o + \lambda' = x + (\lambda' - \Lambda)$:

$$
|v' - x| \le 4.07u^2|x| + 20.2u^3P .
$$

**Acceptance test.** The kernel keeps $r'$ when $|r'| > 2^{-66} P$. As
above, $|r' - x| \le (u + 4.1u^2)|x| + 20.3u^3P$, so
$P < 2^{66}(1 + 2^{-50})|x|$ and

$$
|v' - x| \le (4.07u^2 + 20.3 \cdot 2^{66} u^3)|x| < 2^{-88.6}|x| < 2^{-35.6} \operatorname{ulp}(x).
$$

The final rounding gives at most $0.5 + 2^{-35.6}$ ULP, by the same binade
argument. An exact zero gives $|r'| \le 20.3u^3P < 2^{-66}P$, so it is never
kept this way.

**Exact zeros.** If the five words $o, q, z, n, k$ are all zero, then
$x = 0$ exactly and the kernel returns $+0$. Some term is nonzero
($P > 0$), so this is the IEEE sign. Exact cancellations of the products
take this branch: for example $ac = bd$ with $e = 0$ gives $s = 0$,
$e_1 = -e_2$, and every word zero.

**Remaining results** ($|r'| \le 2^{-66} P$ and not all words zero) fall through
directly to the exact path.

## Binary64 exact path

The exact path covers finite operands outside the moderate range, or
components that both levels rejected (more than about 66 bits of $P$
cancel).

- **Both products exactly zero** (a zero factor in each). The IEEE sum
  $(ab + cd) + e$ of the signed zero products and $e$ is exact and carries
  the IEEE zero sign.
- **Otherwise.** `Scaled::sum` of `product(a, b)`, `product(c, d)`, and
  `float(e)`, then `round`, returns $\operatorname{RN}(x)$ (`scaled.md`). An
  exact zero is $+0$: some term is nonzero, so the IEEE sign is $+$. This
  includes the subnormal range and overflow, with no scaling.

## Special values

Each factor component enters both product components, so an infinite or NaN
factor component leaves no product component with a finite value. The kernel
then returns the complex product (`product.md`, with C11 Annex G recovery)
plus the addend, componentwise in IEEE arithmetic.

With finite factors the exact mathematical products $ac$, $bd$, $ad$, and $bc$
are finite real numbers (as in IEEE 754-2019 `fusedMultiplyAdd`). A component
whose addend is infinite or NaN has that addend as its exact value, and the
kernel returns it. The other component has finite operands; the window test
fails, so it takes the exact path and keeps its bound.

## Binary32

The operands are widened to binary64. The products $ab$ and $cd$ are exact
(at most 48 bits, exponents in $[-298, 256]$). With
$(s, t) = \text{TwoSum}(ab, cd)$ and $(h, z) = \text{TwoSum}(s, e)$,
exactly $x = h + z + t$, and the kernel returns
$\rho = \operatorname{RN}(h + \operatorname{RN}(z + t))$. No overflow occurs
($|x| < 2^{258}$), and nonzero intermediates are multiples of $2^{-298}$,
so they are normal.

- **$z = 0$:** $\rho = \operatorname{RN}(h + t) = \operatorname{RN_{53}}(x)$.
- **$z \ne 0$:** $s + e$ is inexact, so $|h| \ge \max(|s|, |e|)(1 - u)/2$
  (a floating-point sum that is not exact has magnitude at least half the
  larger operand). Then $|t| \le u|s| \le 2.01u|h|$ and $|z| \le u|h|$, so
  $|z + t| \le 3.01u|h|$. The rounding of $z + t$ errs by at most
  $3.01u^2|h|$, and $|x| \ge (1 - 3.01u)|h|$. So
  $v = h + \operatorname{RN}(z + t)$ satisfies $|v - x| \le 3.02u^2|x|$, and
  $\rho = \operatorname{RN}(v)$.

In both cases $|\rho - x| \le (u + 3.03u^2)|x|$. Narrowing to binary32 as in
`product.md`, with this relative error in place of $u$, gives at most
$0.5 + 2^{-29}(1 + 2^{-51}) < 0.5 + 2^{-28}$ binary32 ULP, including binary32
subnormal results.

**Exact zeros.** $\rho = 0$ exactly when $x = 0$:

- if $x \ne 0$, the bounds above keep $\rho \ne 0$;
- if $x = 0$, then $z = 0$ (otherwise $|x| \ge (1 - 3.01u)|h| > 0$) and
  $\rho = \operatorname{RN}(h + t) = 0$.

The kernel then returns $(ab + cd) + e$. Here $ab + cd = -e$ is
representable, so both sums are exact, with the IEEE zero sign.

**Special values.** A component of $\rho$ depends on $a, b, c, d$ and its
own addend component. It is not finite exactly when one of these is not
finite: a NaN propagates, an infinite operand gives a NaN or infinite product
or sum, TwoSum of an infinite sum produces a NaN error, and finite operands
give $|x| < 2^{258}$. With finite factors, a component that is not finite owes
it to its addend, which is its value and is returned; the other component
keeps the bound. Otherwise, as for binary64, the kernel returns the binary32
complex product plus the addend.
