# Complex product

$(a + bi)(c + di) = x + yi$ with $x = ac - bd$ and $y = ad + bc$. Errors
are per component, in ulps of the exact component (`multiplier.md` notation).

| Format | Bound per component |
|---|---|
| binary64, `Fma` (x86-64 with FMA, AArch64) | $\le 1.5$ ULP |
| binary64, `Dekker` (other CPUs, `no_std`) | $< 2$ ULP |
| binary32 | $\le 0.5 + 2^{-29}$ ULP |

The binary64 slow path stays within 1.5 ULP in every build; a result in the
binary64 subnormal range is within 1.25 ULP of the subnormal grid. Overflow
returns the signed infinity of the rounded scaled result.

## Binary64 fast path

Every component is zero or has magnitude in $[2^{-400}, 2^{400}]$, tested by
floating-point comparisons of the magnitudes, which a NaN fails. Then nonzero products lie in
$[2^{-800}, 2^{800}]$, their exact errors are multiples of
$2^{-800 - 104}$, every nonzero intermediate value of Kahan's algorithm or of
the Cornea–Harrison–Tang method is a sum of such terms and therefore at least
$2^{-904}$ in magnitude, sums stay below $2^{802}$, and Veltkamp's splitting
of values up to $2^{400}$ cannot overflow. This is hypothesis (R) of
`multiplier.md`. The components are `sum_of_products(a, c, -b, d)` and
`sum_of_products(a, d, b, c)`, with the bounds proved there.

**Exact zeros.** A component is zero exactly when its exact value is, and then
has the IEEE sign of the textbook formula,
$\operatorname{RN}(ac) - \operatorname{RN}(bd)$ for the real part ($-0$ only
when $ac = -0$ and $bd = +0$), by the exact zeros of `sum_of_products`
(`multiplier.md`).

## Binary64 slow path, finite operands

Each component $ab + cd$ (written for the general sum) is computed by
`scaled_sum_of_products`, using the correctly rounded `Fused::mul_add` in every
build.

### Zero product

If $ab = \pm 0$ exactly, the result is $\operatorname{RN}(cd + ab)$ by one
fused operation: correctly rounded, with the IEEE sign of an exact zero.
Symmetrically for $cd$.

### Scaling

Otherwise let $e_a, e_b, e_c, e_d$ be the exponents (`binary.md`),
$F = e_a + e_b$, $S = e_c + e_d$, and $T = \max(F, S)$:

$$
a' = a 2^{-e_a},\qquad
b' = b 2^{F - T - e_b},\qquad
c' = c 2^{-e_c},\qquad
d' = d 2^{S - T - e_d}.
$$

Then $a'b' = ab 2^{-T}$ and $c'd' = cd 2^{-T}$, and the larger scaled product
lies in $[1, 4)$.

### Negligible product ($\min(F, S) - T < -900$)

Say $ab$ is larger. Then $a', b' \in [1, 2)$, so $P = a'b'$ is a multiple of
$2^{-104}$ in $[1, 4)$, and so is every rounding boundary of binary64 near $P$
(the representable values and the midpoints between them are multiples of
$2^{-53}$). Hence $P$ is either on a boundary or at least $2^{-104}$ from one.

The smaller product satisfies $|s| < 2^{-898}$. Any $t$ with
$0 < |t| < 2^{-104}$ and the sign of $s$ gives
$\operatorname{RN}(P + t) = \operatorname{RN}(P + s)$: both sums lie strictly
on the same side of every boundary, and when $P$ is itself a boundary or
representable, both break it the same way. The kernel takes
$t = \pm 2^{-1074}$ with the sign of $cd$ from the sign bits, so the scaled
result is correctly rounded.

### Comparable products ($\min(F, S) - T \ge -900$) and unscaling

All four scaled factors are normal and exact, the scaled products lie in
$[2^{-900}, 4)$, and their exact errors are multiples of $2^{-1004}$:
hypothesis (R) holds, and Kahan's algorithm with exact fused operations has
$|r' - x'| \le \tfrac32 \operatorname{ulp}(x')$ for $x' = x 2^{-T}$.

`scale(r', T)` is exact when the result is normal, so the bound carries over.
If $|x| < 2^{-1022}$, then $\operatorname{ulp}(x') 2^T \le 2^{-1075}$, half
the subnormal spacing, and the second rounding adds at most half a subnormal
ulp:

$$
|r - x| \le \tfrac32 \cdot \tfrac12 + \tfrac12 = 1.25\text{ subnormal ulps.}
$$

## Special values

Operands with an infinity or a NaN take the textbook formula
$x = ac - bd$, $y = ad + bc$. When both components are NaN and an operand is
infinite, C11 Annex G (G.5.1, `_Cmultd`) recovers the infinity: each infinite
component of the infinite operand becomes $\pm 1$, its finite components
$\pm 0$, NaN components of the other operand become $\pm 0$, and the
components are recomputed and multiplied by $+\infty$.

## Binary32

The binary32 products $ac$, $bd$, $ad$, $bc$ are exact in binary64 (at
most 48 significant bits, exponents in $[-298, 256]$), so each component is
$x_{64} = \operatorname{RN_{53}}(x)$, with $|x_{64} - x| \le 2^{-53}|x|$, then
narrowed: $r = \operatorname{RN_{24}}(x_{64})$. For $x \in [2^e, 2^{e+1})$ the
binary32 spacing is $2^{e - 23}$ and $2^{-53}|x| < 2^{-29}$ of it. If
$x_{64}$ stays in the binade, $|r - x| \le (\tfrac12 + 2^{-29})$ ULP; if it
crosses $2^{e+1}$, $r = 2^{e+1}$ and $|r - x| < 2^{-29}$ ULP; if it drops
below $2^e$, the finer spacing below only reduces the error. In the binary32
subnormal range the spacing is $2^{-149}$ and
$2^{-53}|x| < 2^{-179}$. Annex G recovery runs on the binary64 values.
