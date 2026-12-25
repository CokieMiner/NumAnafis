# Cube root

`cbrt(x)` approximates $x^{1/3}$, odd in $x$, and `cbrt(z)` the principal
cube root of a complex $z$ off the real axis. Errors are in ulps of the exact
root, per component for a complex root (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers.

| Format | Bound |
|---|---|
| binary64 | $\le 0.5 + 2^{-46}$ ULP |
| binary32 | $\le 0.5 + 2^{-26}$ ULP |
| complex binary64 | $\le 0.5 + 2^{-38}$ ULP; subnormal imaginary parts $\le 0.75 + 2^{-46}$ |
| complex binary32 | $\le 0.5 + 2^{-26}$ ULP on the real axis; off it $\le 0.5 + 2^{-22}$, subnormal components included |

The subnormal bound is in ulps of the subnormal grid. The sections up to the
complex cube root treat a real operand.

Zeros, infinities, and NaN are returned unchanged ($x + x$, which keeps the
sign of a zero and quiets a NaN). Every result has the sign of $x$. No
result overflows or is subnormal: $|x|^{1/3} \in [2^{-358}, 2^{342})$.

## Reduction

A normal binary64 magnitude with biased exponent $E \in [1, 2046]$ and
fraction $F$ is $|x| = M 2^{E - 1023}$ with $M = 1 + F 2^{-52} \in [1, 2)$.
Since $1023 = 3 \cdot 341$, $E = 3(k + 341) + j$ with $j = E \bmod 3$ gives
$|x| = t 2^{3k}$, where $t = M 2^j \in [1, 8)$ has the word
$F + (1023 + j) 2^{52}$. Also $2^k$ has the biased exponent
$\lfloor E/3 \rfloor + 682 \in [682, 1364]$. The top six fraction bits
$i = \lfloor F 2^{-46} \rfloor \in \lbrace 0, \dots, 63\rbrace$ partition
$[1, 2)$ into 64 bins with midpoints $c_i = 1 + (2i + 1)/128$; the offset
$M - c_i \in [-1/128, 1/128]$ is exact by Sterbenz's lemma. A binary32 operand
is widened first, and its binary64 value is normal.

## Direct estimate of $t^{1/3}$

`CBRT_TABLE` holds the 64 nearest binary64 pairs
$(\hat c_i^{-1}, \hat c_i^{1/3})$ at $c_i = 1 + (2i + 1)/128$, and
`CBRT_SCALES` holds $\sigma_j = \operatorname{RN}(2^{j/3})$ for
$j = 0, 1, 2$ ($\sigma_0 = 1$, `cbrt.py`). Forming
$\hat r = \operatorname{RN}((M - c_i)\hat c_i^{-1})$ gives
$\hat r = r^\ast(1 + \epsilon_r)$ with exact
$r^\ast = (M - c_i)/c_i \in [-1/129, 1/129]$, $|\epsilon_r| \le 2.0001u$, and
$|\hat r| \le h(1 + 3u)$ for $h = 1/129$.

`cbrt.py` certifies, in outward-rounded ball arithmetic via exact degree-12
Taylor differences, that the degree-4 polynomial $Q$ with binary64
coefficients `CBRT_POLYNOMIAL` satisfies

$$
\left|\frac{1 + r Q(r)}{(1 + r)^{1/3}} - 1\right| \le 2^{-51.46}, \qquad |r| \le h(1 + 3u).
$$

**Evaluation.** The kernel forms $\hat s = \operatorname{RN}(\hat r^2)$,
$\hat Q = ((q_4 \hat s + (q_3 \hat r + q_2))\hat s + (q_1 \hat r + q_0))$,
the base $b = \operatorname{RN}(\hat c_i^{1/3}\sigma_j)$ (scaled by the exact
signed power of two $\pm 2^k$ for binary32), and
$y = \operatorname{RN}(\operatorname{RN}(b\hat r)\hat Q + b)$ (`Dekker`
rounds each product before adding).

- The base satisfies $b = c_i^{1/3} 2^{j/3}(1 + \epsilon_b)$ with
  $|\epsilon_b| \le (1 + u)^3 - 1$.
- The perturbation $\hat r - r^\ast$ changes $(1 + r)^{1/3}$ by at most
  $(2u + u^2) h / (3(1 - h))$ relative.
- Evaluating $\hat Q$ under `Dekker` adds at most $0.68u$, and forming
  $\operatorname{RN}(b\hat r)\hat Q$ adds at most $2.01u\max|Q|$, both
  multiplied by $h / (1 - h)^{1/3}$.
- The final addition adds at most $u$.

`cbrt.py` combines these terms into $y = t^{1/3}(1 + d)$ (or
$y = x^{1/3}(1 + d)$ when scaled by $\pm 2^k$) with

$$
|d| \le 2^{-50.21}.
$$

## Binary32

The binary64 estimate $y = x^{1/3}(1 + d)$ is narrowed once. As in
`product.md`, a binary64 value within a relative $2^{-50.21}$ of the exact
result narrows to within $0.5 + 2^{-50.21} \cdot 2^{24} < 0.5 + 2^{-26}$
binary32 ULP. Binary32 results are normal and finite.

## Binary64 correction

With $y = t^{1/3}(1 + d) \in [1, 2]$, the residual $R = y^3 - t$ is formed
from the exact square $y^2 = q + q'$ and $y q - t$ via
`exact_mul_add(y, q, -t)`: $y^3 - t = (yq - t) + yq'$. Under `Dekker`,
$yq = c + c'$ has $c$ within $1 \pm 3.1|d|$ of $t$, so $c - t$ is exact
(Sterbenz) and `exact_mul_add` forms $\operatorname{RN}((c - t) + c')$; under
`Fma`, it is the single fused rounding $\operatorname{RN}(yq - t)$ (strictly
tighter). Adding $yq'$ via `mul_add` yields $\hat R$ with one more rounding
of $yq'$ under `Dekker`. From $|yq'| \le u y^3 \le 1.01ut$ and
$|R| = t|(1 + d)^3 - 1| \le 2^{-48.62}t$:

$$
|\hat R - R| \le 2u|R| + 2.03u^2 t \le 2^{-100.5} t .
$$

In parallel with the residual, the kernel forms the slope
$g = \operatorname{RN}(1/\operatorname{RN}(3q))$ directly from
$q = \operatorname{RN}(y^2)$. Three roundings give
$3y^2 g = 1 + \eta$ with $|\eta| \le (1 - u)^{-3} - 1 \le 3.0001u$.

Newton's step on $y^3 = t$ gives $y_N = y - R/(3y^2) = t^{1/3}(1 + d_N)$ with
$d_N = (d^2 + \tfrac23 d^3)/(1 + d)^2$, so $0 \le d_N \le 2^{-100.42}$. The
kernel's $v = y - \hat R g$ differs from $y_N$ by
$\eta R/(3y^2) + (\hat R - R) g$ plus the `Dekker` product rounding of
$\hat R g$:

| Error term | Relative bound on $t^{1/3}$ |
|---|---|
| Quadratic Newton remainder $d_N$ | $\le 2^{-100.42}$ |
| Slope error $\eta R/(3y^2)$ | $\le 2^{-101.62}$ |
| Residual rounding $(\hat R - R)g$ | $\le 2^{-102.09}$ |
| `Dekker` product rounding of $\hat R g$ | $\le 2^{-103.21}$ |

In total `cbrt.py` certifies
$|v - t^{1/3}| \le 2^{-99.50} t^{1/3} < 2^{-46.50}\operatorname{ulp}(t^{1/3})$.
The result $\operatorname{RN}(v)$ is within $0.5 + 2^{-46}$ ULP, by the
binade argument of `quotient.md`. Multiplying by $\pm 2^k$ is exact (normal
result) and restores the sign of $x$.

**Subnormal operands.** $x 2^{54}$ is exact and normal. Its root is
$x^{1/3} 2^{18}$, so multiplying by $2^{-18}$ is exact, because
$x^{1/3} \ge 2^{-358}$ is normal. The bound carries over.

## Complex cube root

For $z = a + ib$ with $b \ne 0$, the principal root is
$w = |z|^{1/3}(\cos\phi + i\operatorname{sign}(b)\sin\phi)$ with
$\phi = \operatorname{atan2}(|b|, a)/3 \in (0, \pi/3)$, so
$\cos\phi > 1/2$, both components are nonzero, and
$\sqrt[3]{\bar z} = \overline{\sqrt[3]{z}}$. Setting $B = |b| > 0$ reduces
the problem to the upper half-plane $a + iB$, copying $\operatorname{sign}(b)$
onto the final imaginary part.

**Special values.**

- $b = \pm 0$: $(\sqrt[3]{a}, b)$ with the real root above, for every $a$,
  NaN included. On the negative real axis this is the real root, not the
  limit of the principal root.
- An infinite $b$: $(+\infty, b)$, also for a NaN $a$.
- An infinite $a$ and a finite $b \ne 0$: $(+\infty, \pm 0)$ for $a = +\infty$
  and $(+\infty, \pm\infty)$ for $a = -\infty$, with the sign of $b$. An
  infinite $a$ and a NaN $b$: $(+\infty, \mathrm{NaN})$.
- Any other NaN component: $(\mathrm{NaN}, \mathrm{NaN})$.

### Octant reduction and initial root $W_0$

Let $M = \max(|a|, B)$ and $m = \min(|a|, B)$, with reduction
$M = X 2^{3k}$ ($X \in [1, 8)$) as in the real kernel. Scaling both
coordinates by $2^{-3k}$ gives exact $a' = a 2^{-3k}$ and $B' = B 2^{-3k}$
with $\max(|a'|, B') = X$, and $t^\ast = m / M \in [0, 1]$.

Factoring $a' + iB'$ by its dominant coordinate partitions the upper
half-plane into four octants indexed by
$q = [B > |a|] + 2\thinspace[a < 0]$:

| Octant $q$ | Region | Factorization of $a' + iB'$ | Rotation $(c, s) = e^{i\theta/3}$ | Sign of $v$ |
|---|---|---|---|---|
| $0$ | $a \ge 0,\thinspace B \le a$ | $X(1 + it^\ast)$ | $(1, 0)$ | $+$ |
| $1$ | $a \ge 0,\thinspace B > a$ | $iX(1 - it^\ast)$ | $(\sqrt{3}/2, 1/2)$ | $-$ |
| $2$ | $a < 0,\thinspace B < \vert a\vert$ | $e^{i\pi}X(1 - it^\ast)$ | $(1/2, \sqrt{3}/2)$ | $-$ |
| $3$ | $a < 0,\thinspace B \ge \vert a\vert$ | $iX(1 + it^\ast)$ | $(\sqrt{3}/2, 1/2)$ | $+$ |

Thus the exact scaled root $W = u + iv = (a' + iB')^{1/3}$ satisfies

$$
W = X^{1/3}(c + is)\bigl(u_{\ast}(t^\ast) \pm i v_{\ast}(t^\ast)\bigr),
\qquad u_{\ast}(t) + i v_{\ast}(t) = (1 + it)^{1/3}.
$$

**Octant table.** The rounded ratio $t = \operatorname{RN}(m / M)$ satisfies
$t = t^\ast(1 + \epsilon_t)$ with $|\epsilon_t| \le u$. Rounding $16t$ via
`SHIFT` ($3 \cdot 2^{51}$) selects $k \in \lbrace 0, \dots, 16\rbrace$ and
the exact step $h = t - k/16$ (Sterbenz for $k \ge 1$, $h = t$ for $k = 0$),
with $|h| \le 1/32$.

`CBRT_OCTANT` stores degree-7 Chebyshev polynomials in $h$ approximating
$u_{\ast}$ and $v_{\ast}$ on each interval. Row $0$ pins $u_0 = 1$, zero odd
coefficients in $u_{\ast}$, and zero even coefficients in $v_{\ast}$, so
Estrin evaluation preserves relative accuracy on $v_{\ast}(t) \sim t/3$ down
to arbitrarily small $t$ (when $t^2$ underflows, $u_{\ast} = 1$ and
$v_{\ast} = \operatorname{RN}(t/3)$). `cbrt.py` certifies, including Estrin
rounding under `Dekker` and the rounding of $t$, that the computed pair
$(\hat u, \hat v)$ satisfies

$$
|\hat u - u_{\ast}(t^\ast)| \le 2^{-50.66} u_{\ast}(t^\ast),
\qquad
|\hat v - v_{\ast}(t^\ast)| \le 2^{-47.03} v_{\ast}(t^\ast),
\qquad
\frac{\vert(\hat u - u_{\ast}) + i(\hat v - v_{\ast})\vert}{\vert(1 + it^\ast)^{1/3}\vert} \le 2^{-50.65}.
$$

**Initial root $W_0$.** From `estimate`, $y_X = X^{1/3}(1 + d)$ with
$|d| \le 2^{-50.21}$ (`Direct estimate`, above). Multiplying
$(\operatorname{RN}(c\thinspace y_X), \operatorname{RN}(s\thinspace y_X))$
by $(\hat u, \pm\hat v)$ gives $W_0 = u_0 + iv_0$. In octant $0$,
$(c, s) = (1, 0)$ is exact, so $|u_0 - u| \le 2^{-49.26} u$ and
$|v_0 - v| \le 2^{-46.84} v$. In octants $1\text{--}3$, the worst
cancellation is $\tfrac12 u_{\ast}(1) - \tfrac{\sqrt{3}}{2} v_{\ast}(1)$
with weights $1.867$ and $0.867$, giving componentwise relative error at most
$2^{-46.68}$ and normwise error $|W_0 - W| \le 2^{-48.46} |W|$ (`cbrt.py`).

### Fast path (binary64)

Both $|a|$ and $B$ lie in $[2^{-450}, 2^{450})$, so $2^{-3k}$, $a'$, $B'$,
and $t \in [2^{-900}, 1]$ are exact and normal, $|W| \in [1, 2^{7/6}]$,
$u \in [1/2, 2.25]$, and $v \ge 2^{-902}$.

**Exact cubic residual.** The kernel computes $W_0^3 - (a' + iB')$ in factored
form using two `two_product`s, two exact `Fast2Sum` triples, and two
`exact_mul_add`s:

$$
W_0^3 = u_0(u_0^2 - 3v_0^2) + i\thinspace v_0(3u_0^2 - v_0^2).
$$

With $u_0^2 = q_u + q_u'$, $v_0^2 = q_v + q_v'$, exact triples
$3 q_u = t_u + t_u'$ and $3 q_v = t_v + t_v'$ via
$\operatorname{Fast2Sum}(2q, q)$, `TwoSum` forms $p_h + p_e = q_u - t_v$
and $q_h + q_e = t_u - q_v$ unconditionally (avoiding any ordering assumption
on $3u_0^2$ versus $v_0^2$ near $\arg W = \pi/3$). Collecting low terms
gives $p_l$ and $q_l$, and `exact_mul_add` forms $e_r \approx u_0 p_h - a'$ and
$e_i \approx v_0 q_h - B'$ so that

$$
\hat R_r = \operatorname{RN}(u_0 p_l + e_r),
\qquad
\hat R_i = \operatorname{RN}(v_0 q_l + e_i).
$$

Under `Fma`, `exact_mul_add` rounds $u_0 p_h - a'$ once (error at
most $u|u_0 p_h - a'|$). Under `Dekker`, with $u_0 p_h = r_h + r_e$, for
$|a'| \ge 2|W_0^3 - Z|$, $r_h - a'$ is exact by Sterbenz's lemma; for
smaller $|a'|$, $|r_h - a'| \le 5.01|W_0^3 - Z|$, so its rounding adds at most
$5.01 u |W_0^3 - Z|$. The same holds for $v_0 q_h - B'$ (always exact in octant
$0$, where $B' = v(3u^2 - v^2) \ge 2.928 u^2 v$). If $v_0 < 2^{-485}$,
$v_0^2 < 2^{-970}$ loses exactness in `Dekker::two_product(v0, v0)` (the error
term underflows below $2^{-1022}$) with error at
most $2^{-1020} \ll u^2 u_0^2$; similarly $|p_h| < 2^{-969}$ occurs only near
$\phi = \pi/6$ where $u, v \ge 1/2$, with error at most $2^{-1016}$.

**Newton update.** In parallel with the residual, the kernel computes the
slope $S_0 = 1/(3W_0^2)$ directly from $q_u, q_v$:

$$
\hat\sigma = \operatorname{RN}\left(\frac{1}{3\thinspace\operatorname{RN}(q_u + q_v)^2}\right),
\qquad
S_0 = \bigl(\operatorname{RN}((q_u - q_v)\hat\sigma),\thinspace \operatorname{RN}(-2 u_0 v_0 \hat\sigma)\bigr),
$$

matching $1/(3W_0^2)$ within $10.6 u$ in norm (and within $10.3 u$
componentwise in octant $0$, where $v_0^2 \le 0.072 u_0^2$). Subtracting
$\hat\Delta = \hat R S_0$ gives $W_1 = (u_0 - \hat\Delta_r) + i(v_0 - \hat\Delta_i)$.

`cbrt.py` sums the exact quadratic Newton remainder
$(W_0 - W)^2(2W + W_0)/(3W_0^2)$, the slope error, the residual rounding, and
the `Dekker` complex-product rounding of $\hat\Delta$ across both regimes:

| Regime | Real pre-rounding bound | Imaginary pre-rounding bound | Final ULP bound |
|---|---|---|---|
| Octants $1\text{--}3$ ($\phi \in [\pi/12, \pi/3)$) | $\le 2^{-95.52}$ | $\le 2^{-94.57}$ | $\le 0.5 + 2^{-41}$ |
| Octant $0$ ($a > 0,\thinspace 0 < B \le a$) | $\le 2^{-92.96}$ | $\le 2^{-91.58}$ | $\le 0.5 + 2^{-38}$ |

By the binade argument of `quotient.md`, both components round within
$0.5 + 2^{-38}$ ULP. Multiplying by $2^k$ is exact: $|w| \ge 2^{-150}$,
$\operatorname{Re} w \ge |w|/2$, and
$|\operatorname{Im} w| \ge 0.27 B |z|^{-2/3} \ge 2^{-753}$.

### Other operands (binary64)

A finite $z$ with $b \ne 0$ outside the fast path is scaled by $8^{-m}$, with
$m = \lfloor \operatorname{exponent}(\max(|a|, B)) / 3 \rfloor$: the larger
scaled magnitude lies in $[1, 8)$ exactly, and $w$ is scaled by $2^m$ at the
end in `ExtremeComplexCbrt` (`Fma` or `Dekker`, bounded by `Dekker`).

#### $a > 0$ and $|B'| < 2^{-450}$

With $\omega = b/a$, $w = a^{1/3}(1 + i\omega)^{1/3}$ has components

$$
\operatorname{Re} w = a^{1/3}(1 + \theta_1\omega^2), \qquad
\operatorname{Im} w = a^{1/3}\frac{\omega}{3}(1 + \theta_2\omega^2), \qquad
|\theta_1|, |\theta_2| \le 1,\quad \omega^2 < 2^{-900}.
$$

The real part is the real root of $a$, within $0.5 + 2^{-46} + 2^{-800}$ ULP.
For the imaginary part, $|b| = n 2^j$ with $n \in [1, 2)$ exact, $y + \gamma$
is the double-word cube root of $a'$ from `cube_residual` renormalized by
`Fast2Sum`, and $3 a'$ is an exact double word.

The numerator $n(y + \gamma)$ errs by at most $3.2 u^2$ relative, so the
division step of `quotient.md` gives $q$ within $56 u^2 + 2^{-99.50} + 2^{-900}$
of $|\operatorname{Im} w| 2^{2m - j}$, hence within $0.5 + 2^{-45}$ ULP
(`cbrt.py`). Scaling by $2^{j - 2m}$ is exact for normal results and adds a
second rounding for subnormal results, giving at most
$0.5 + \tfrac12(0.5 + 2^{-45}) = 0.75 + 2^{-46}$ subnormal ulps. Only this
case can produce a subnormal part: $|w| \ge 2^{-358}$ and
$\operatorname{Re} w \ge |w|/2$.

#### Otherwise

Either both scaled magnitudes are at least $2^{-450}$, or $|a'| < 2^{-450}$,
or $a < 0$ and $|B'| < 2^{-450}$. In all three cases `octant_cbrt` applies to
$(a', B')$ in `ExtremeComplexCbrt` (`Fma` or `Dekker`, bounded by `Dekker`): if
the tiny coordinate underflows during scaling by
$8^{-m}$, the perturbation is at most $2^{-1075}$ against a result whose
components are both at least $0.49$ (since $a > 0, |B'| < 2^{-450}$ was
already handled). Scaling by $2^m$ ($m \ge -358$) is exact, preserving the
$0.5 + 2^{-38}$ ULP bound.

### Binary32

On the real axis the result is the binary32 real root, with its bound and the
zero of $b$. At infinite and NaN components it is the narrowed special value
of the binary64 kernel, exactly.

Otherwise both components are finite with $b \ne 0$, and widening to binary64
keeps $\max(|a|, B) \in [2^{-149}, 2^{128})$ and $t = m/M \in [2^{-277}, 1]$
normal (or $0$ when $a = 0$). `estimate` computes $y_X 2^k = M^{1/3}(1 + d)$
with $|d| \le 2^{-50.21}$, and `octant_rotated` forms $W_0 2^k$ with
componentwise relative error at most $2^{-46.68}$ across all four octants
(`cbrt.py`). Both binary64 components remain normal ($\ge 2^{-280}$), so
narrowing once rounds within
$0.5 + 2^{24} \cdot 2^{-46.68} < 0.5 + 2^{-22}$ binary32 ULP, including
subnormal binary32 results (`product.md`).
