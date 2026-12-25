# Complex hypot

For $z = a + ib$ and $w = c + id$, `hypot` approximates the principal root
$\sqrt{Q}$ of

$$
Q = z^2 + w^2 = X + iY, \qquad X = a^2 + c^2 - b^2 - d^2, \qquad Y = 2(ab + cd).
$$

Errors are in ulps of the exact value, per component (`multiplier.md`
notation, $u = 2^{-53}$), for both multipliers.

| Function | binary64 | binary32 |
|---|---|---|
| `hypot` | $\le 0.5 + 2^{-37}$ ULP | $\le 0.5 + 2^{-25}$ ULP |

A binary64 component in the subnormal range is within $0.75 + 2^{-47}$ ULP of
the subnormal grid.

## Special values

On the real axis ($b$ and $d$ zeros) the result is the real `hypot` of $a$ and
$c$ (`norm.md`), bit for bit, with an imaginary part $\pm 0$: the IEEE sum of
the zeros $ab$ and $cd$, whose signs are the products of the operands' signs.
For other operands with an infinite or NaN component the result is the
principal root (`norm.md`) of $z \cdot z + w \cdot w$, with the complex `*` of
`product.md` and binary64 sums. At the branch points $w = \pm iz$, where $Q = 0$,
the result is $+0 \pm i0$ with the sign of the IEEE sum
$\operatorname{RN}(ab) + \operatorname{RN}(cd)$: $+0$ unless both products are
$-0$.

## Root of a double word

The square root of $X + iY$ is $T + i\operatorname{sign}(Y)|Y|/(2T)$ for
$X \ge 0$, the parts swapped for $X < 0$, with $T = \sqrt{(|X| + |Q|)/2}$.
`SquareRoot::parts` (`norm.md`, with low words) gives both parts within
$87u^2$, relative, of those of its double-word operands. The sign of $Y$
orients the imaginary part.

## Fast path

Every component is zero or in $[2^{-190}, 2^{190}]$, and $b$ or $d$ is nonzero.
Products of components are zero or in $[2^{-380}, 2^{380}]$, so the exact
products and their errors are normal or zero (hypothesis (R) of
`multiplier.md`).

**$Y$.** With $ab = p_1 + e_1$ and $cd = p_2 + e_2$ exactly,
$(s, t) = \operatorname{TwoSum}(p_1, p_2)$, and
$\rho = \operatorname{RN}(t + \operatorname{RN}(e_1 + e_2))$, let
$E = |p_1| + |p_2|$. Then $|e_i| \le u|p_i|$, $|t| \le u|s|$, and

$$
|\rho - (t + e_1 + e_2)| \le u \cdot uE + u(u|s| + uE(1 + u)) \le 3.01u^2E.
$$

The kernel requires $|s| \ge 2^{-12}\operatorname{RN}(E)$, or
$t = e_1 = e_2 = 0$, in which case $Y/2 = s$ exactly. In the first case
$|Y/2| \ge |s|(1 - 2^{-40.9})$, so $Y/2 = s + \rho$ within
$3.01 \cdot 2^{12}u^2(1 + 2^{-40}) \le 3.02 \cdot 2^{-94}$ of $|Y/2|$,
relative; $|\rho| < |s|$, so Fast2Sum gives the double word, and doubling is
exact. Call this relative error $\eta_Y$.

**$X$.** `sum_of_squares` gives $A + A_l = a^2 + c^2$ and
$B + B_l = b^2 + d^2$ within $3.2u^2$, relative, with $|A_l| \le 2.02uA$ and
$|B_l| \le 2.02uB$. $(s', t') = \operatorname{TwoSum}(A, -B)$ is exact and
$\rho' = \operatorname{RN}(t' + \operatorname{RN}(A_l - B_l))$ adds at most
$2.02u^2(A + B) + 3.03u^2(A + B)$. With $P = a^2 + b^2 + c^2 + d^2$,
$X = s' + \rho'$ within $11.5u^2P$, and `TwoSum` gives its double word
exactly.

**Acceptance.** The kernel also requires $|s'| \ge 2^{-12}\operatorname{RN}(A + B)$
or $|s| \ge 2^{-12}\operatorname{RN}(A + B)$. With $K = 2^{12}(1 + 2^{-38})$,
either $|X| \ge P/K$ or $|Y| \ge 2P/K$, so in both cases
$|X| + |Q| \ge 2P/K$, and the moduli of $X$ and $Y$ lie below $2^{382}$ with the
larger at least $2^{-393}$.

**Propagation.** $|Q| + |X|$ moves by at most
$2 \cdot 11.5u^2P + \eta_Y|Y| \le (11.5u^2K + \eta_Y)(|Q| + |X|)$, so $T$ by
a relative $\theta \le 5.75u^2K + \eta_Y/2 \le 7.26 \cdot 2^{-94}$, and
$|Y|/(2T)$ by at most $\eta_Y + \theta \le 10.3 \cdot 2^{-94}$. The smaller
modulus may lie below $2^{-450}$, outside the moderate hypothesis of
`norm.md`. Its square and the products with it then lose at most $2^{-1074}$
each, against a sum of squares of at least $2^{-786}$, a relative
$2^{-288}$, and it enters $|X| + |Q|$ and the division exactly. With the root's
$87u^2$, each part before its last rounding is within
$10.4 \cdot 2^{-94}$, relative, so within
$2^{53} \cdot 10.4 \cdot 2^{-94} < 2^{-37.6}$ ulp, and the result within
$0.5 + 2^{-37}$ ULP (binade argument of `quotient.md`). No part is subnormal:
$T \ge 2^{-207}$, and a nonzero $|Y| \ge 2^{-425}$ over $2T \le 2^{193}$ is
at least $2^{-618}$.

## Other operands

The real axis and nonfinite components follow the special values above.
Otherwise `Accumulator` (`accumulator.md`) holds $X$ and $Y$
exactly. If both vanish the result is the branch point value.

Otherwise let $e$ be the larger of their exponents and $h = \lfloor e/2 \rfloor$:
the double words of $4^{-h}X$ and $4^{-h}Y$ are within $2^{-120}$, relative,
of the scaled parts when normal, and the larger lies in $[1, 4)$. A scaled
part below $2^{-450}$ is left out of the norm: it moves $|Q|$ by a relative
$2^{-901}$ at most, and $|X| + |Q|$ by $2^{-449}$. $Y$ always enters the
division as a numerator, scaled to $[1, 2)$ by its own exponent when it is
left out of the norm, and its exact sign orients the result.

`SquareRoot::parts` in `CompleteComplexHypot` (`Fma` or `Dekker`, bounded by
`Dekker`) then gives each part within $87u^2 + 2^{-119}$, relative, and the
parts are scaled by $2^{h}$ (the small
part by its own exponent), one rounding each (`binary.md`). That is exact for
normal results, gives $+\infty$ on overflow, and for a subnormal result adds
half a subnormal ulp to at most $(0.5 + 2^{-46})$ ulp of the exact scaled
part, whose scaled ulp is at most $2^{-1075}$ (half a subnormal ulp):

$$
0.5 + \tfrac12(0.5 + 2^{-46}) = 0.75 + 2^{-47}\text{ ULP of the subnormal grid.}
$$

## Binary32

The components are widened to binary64, where products of two binary32
values are exact (48 bits, exponents in $[-298, 256]$), and every quantity
below lies in $[2^{-600}, 2^{520}]$ or is zero, so no binary64 operation
overflows or underflows to a subnormal. The fast path takes finite components
off the real axis.

**$Y$.** $\operatorname{RN}(ab + cd)$ is one fused operation, or with `Dekker`
the sum of the exact $ab$ and $cd$, rounded once: within $u$, relative, and
doubling is exact.

**$X$.** $\alpha = z + iw = (a - d) + i(b + c)$ and $\beta = z - iw = (a + d) + i(b - c)$
have binary64 components, each a sum of two binary32 values rounded once:
exact unless the exponents differ by more than 29, and within $u$, relative,
always. $X = \operatorname{Re}(\alpha\beta)$, so with these components
$X = \alpha_r \beta_r - \alpha_i \beta_i$ moves by at most
$2.01u(|\alpha_r||\beta_r| + |\alpha_i||\beta_i|) \le 2.01u|\alpha||\beta| = 2.01u|Q|$, by the
Cauchy–Schwarz inequality and $|\alpha\beta| = |Q|$. `sum_of_products` adds at most
$3u$ of its result (1.5 ulp), so the computed $x$ is within $5.02u|Q|$ of $X$.

**Root.** At a branch point $\alpha$ or $\beta$ is an exact zero (Sterbenz), so $x$
and $y$ are zeros and the binary64 kernel gives the value. Otherwise
$|Q| = |\alpha||\beta| \ge 2^{-298}$, and the textbook root in binary64 gives: the norm
$\sqrt{\operatorname{RN}(x^2 + \operatorname{RN}(y^2))}$ within $8.05u$ of
$|Q|$ (its square within $10.04u + 2u + 2.01u$ before the root); $|x|$ plus
the norm within $14.1u$ of $|X| + |Q|$, as both are nonnegative and the error
of $|x|$ is at most $5.02u(|X| + |Q|)$; $T$ within $8.05u$; and
$|y|/(2T)$ within $10.05u$. Narrowing as in `product.md` gives at most
$0.5 + 10.05 \cdot 2^{-29} < 0.5 + 2^{-25}$ binary32 ULP, binary32 subnormal
results included.

**Other operands.** On the real axis the result is the binary32 `hypot`;
infinite and NaN components and the branch points take the binary64 kernel
on the widened operands, narrowed once, which gives the special values
above.
