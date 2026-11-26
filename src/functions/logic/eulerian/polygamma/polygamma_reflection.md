# Polygamma functions below $-1/4$ and on the cold boundaries

This file proves `polygamma_reflection.rs`, covering $x < -1/4$ by reflection
(DLMF 5.15.6) and the cold boundaries of `polygamma.rs` (`polygamma.md`).
Errors are in ULPs of the exact final value ($u = 2^{-53}$, $u_{32} = 2^{-24}$)
for both multipliers; constants, global root separation, and error sums are
certified in `polygamma.py` and `polygamma_higher.py`.

| Function, $x < -1/4$ and cold paths | binary64 | binary32 |
|---|---|---|
| `digamma` ($\psi$) | $\le 0.5 + 2^{-3}$ ULP | $\le 0.5 + 2^{-17}$ ULP |
| `trigamma` ($\psi'$) | $\le 0.5 + 2^{-5.5}$ ULP | $\le 0.5 + 2^{-19}$ ULP |
| `tetragamma` ($\psi''$) | $\le 0.5 + 2^{-2}$ ULP | $\le 0.5 + 2^{-14}$ ULP |

## Reflection decomposition

With $y = 1 - x > 5/4$ (exact via $\text{TwoSum}(1, -x)$) and
$g = x - \operatorname{round}(x) \in [-1/2, 1/2]$, reflection gives

$$
\psi(x) = \psi(y) - T_{0}(g), \qquad
\psi'(x) = T_{1}(g) - \psi'(y), \qquad
\psi''(x) = \psi''(y) - T_{2}(g),
$$

$$
T_{0}(g) = \frac{\pi\cos(\pi g)}{\sin(\pi g)}, \qquad
T_{1}(g) = \frac{\pi^{2}}{\sin^{2}(\pi g)}, \qquad
T_{2}(g) = \frac{2\pi^{3}\cos(\pi g)}{\sin^{3}(\pi g)}.
$$

- **Positive reflected term:** `Polygamma::value` ($y < 16$) or
  `Polygamma::asymptotic` ($y \ge 16$) returns $(V, V_{l})$ with $|V_{l}| \le 2u|V|$.
- **Trigonometric quotient:** `Angle::half_turns` at $g$ (`sine.md`) returns
  $\sin(\pi g)$ and $\cos(\pi g)$ as unevaluated sums; renormalizing
  $\sin(\pi g)$ with `Fast2Sum` and combining with `POLYGAMMA_PI` yields
  $(Q, Q_{l})$ for $T_{m}(g)$ with $|Q_{l}| \le 2u|Q|$.
- **Integer reduction:** For $-2^{51} < x < -1/4$, $(x + S) - S$ (with
  $S = 1.5 \cdot 2^{52}$) rounds $x$ to the nearest integer, making $g$ exact.
  For $x \le -2^{51}$, grid spacing is at least $1/2$: even significands and
  all $x \le -2^{52}$ are integers, while odd significands in
  $(-2^{52}, -2^{51})$ are exact half-integers ($g = 1/2$). In binary32, every
  $x \le -2^{23}$ is an integer.

## Cancellation and root separation

Write $S_{m}(x) = |\psi^{(m)}(1 - x)| + |T_{m}(g)|$ for order
$m \in \lbrace 0, 1, 2\rbrace$.

### Poles and trigamma

At negative integers, $\psi$ and $\psi''$ have opposite-sign one-sided limits
and return NaN, while $\psi'$ returns $+\infty$; at $-\infty$, all three return
NaN. For trigamma ($m = 1$) and $y > 5/4$, $T_{1}(g) \ge \pi^{2} > 9.86$ while
$0 < \psi'(y) < 1.07$, so $\psi'(x) > 0.804\thinspace(T_{1}(g) + \psi'(y))$ is
strictly positive everywhere with no cancellation.

### Root cancellation and 256-bit evaluation

Both $\psi$ and $\psi''$ increase strictly from $-\infty$ to $+\infty$ across
one simple zero per unit interval $(-N - 1, -N)$ ($N \ge 0$).

- **Fast reflection gate:** When $|V - Q| > \tfrac{1}{2}\max(|V|, |Q|)$, exact
  conditioning satisfies $S_{m}/|\psi^{(m)}(x)| < 3.01$, multiplying the
  double-word pre-rounding error ($< 2^{-58.17}S_{0}$, $< 2^{-57.03}S_{2}$) by
  at most $3.01$ to give the headline bounds. Binary32 uses the same gate and
  falls back to binary64 near a root (adding $< 2^{-28}$ binary32 ULP).
- **Tier-2 digamma cancellation (`digamma_cancelled`):** When digamma fails the
  $1/2$ gate, it recomputes $\pi\cot\pi g$ via `Angle::sine_cosine_double`
  ($\le 2^{-72}$ relative). For $y < 2$, `Polygamma::value` ($\le 2^{-60.26}$)
  with gate $1/8$ ($S_{0}/|V - Q| < 15.01$) stays below $0.5 + 2^{-3}$ ULP; for
  $y \ge 2$, shifting to $a \ge 16$ in double words with `Reduction::extended_sum`,
  `GAMMA_STIRLING[0..2]` ($-1/12$), and `POLYGAMMA_SERIES[0][1..13]` keeps
  $|V_{\text{err}}| < 2^{-64.4}|V|$, so gate $2^{-7}$ ($S_{0}/|V - Q| < 255.01$)
  stays below $0.5 + 2^{-3}$ ULP (`polygamma.py`). Deeper cancellation enters
  256-bit `Quad`.
- **256-bit `Quad` arithmetic (`quad.md`):** Near a root, evaluation switches to
  a normalized 256-bit `Quad` significand with independent exponent (`add`
  alignment truncation $< 2^{-319}$ and normalization $< 2^{-255}$, `mul`
  $< 2^{-255}$, `recip` $< 2^{-250}$, and exact round-to-nearest-even in
  `round`).
- **Series and cotangent evaluation:** $\ln a$ uses 32 table-driven
  $1 + 2^{-k}$ reduction steps (`complex_power_fixed.md`) plus 8 terms of
  $-\ln(1 - r)$ ($0 \le r < 2^{-31}$), keeping error below $2^{-230}$. The
  shifted positive argument satisfies $a \ge 128$ ($n \le 2$) or $a \ge 256$
  ($4 \le n \le 34$), with 25 Bernoulli terms computed via the nonnegative
  $\tan v$ recurrence (`polygamma_higher.py` bounds the omitted term by
  $2^{-230}$). The cotangent polynomial uses 27 circular correction terms after
  folding to $[0, \pi/4]$ (omitted term below $2^{-260}$, also relative for the
  sine after dividing by the reduced argument); differentiating a monomial of
  degree $j$ adds $jp_{j}$ at degrees $j - 1$ and $j + 1$, so the coefficient
  recurrence and Horner evaluation are nonnegative.
- **Combined 256-bit budget:** The pre-rounding error stays below
  $2^{-220}S_{m}$. For positive orders, a factor of $2^{18}$ on weighted local
  relative errors covers at most 255 shift terms of degree up to 35, 25
  Euler–Maclaurin terms, and a coefficient recurrence of depth at most 34, with
  alternating corrections bounded by the leading bracket term. In digamma, the
  shift sum uses at most 127 reciprocals of total magnitude below $6$ (roundoff
  below $6(2^{-250} + 127\cdot 2^{-255})$), the Euler–Maclaurin corrections sum
  below $1$, and the logarithm and subtractions stay below $64$, giving
  absolute error below $3\cdot 2^{-230}$ on the positive term while
  $S_{0} > 0.02$ (`polygamma.py`) and the cotangent error is relative to its
  own magnitude.

### Global binary64 root separation

To certify $|\psi(x)| > \rho\thinspace S_{0}(x)$ with $\rho = 2^{-60}$
(`polygamma.py`), write $x = -N - 1 + g$ on the cancelling half of each
negative unit interval $(-N - 1, -N)$, where the root $g^{\ast}(N)$ solves
$\psi(N + 2 - g) = \pi\cot(\pi g)$. On the non-cancelling halves the two terms
have the same sign for $x \le -1/2$; on $(-1/2, -1/4)$, $\psi(x) > 0.03$ by
monotonicity and $S_{0} < 4$.

1. **$N < 512$:** Adjacent binary64 brackets enclosing the unique zero in
   $(-N - 1, -N - 1/2)$ are verified directly in interval arithmetic. Their
   magnitudes exceed $3\psi(N + 2)\cdot 2^{-60}$; monotonicity extends this to
   all remaining grid points, and when the two terms agree within a factor of
   two, $S_{0} \le 3\psi(N + 2)$.
2. **Binades $9 \le k \le 21$ ($2^{k} \le N < 2^{k + 1}$, step $\Delta_{k} = 2^{k - 52}$):**
   Midpoint linear Taylor enclosures of $g^{\ast}(N)/\Delta_{k}$ over blocks
   combined with exact integer Euclidean modular hit tests certify every $N$ in
   the binade. With $P_{\min}$ and $P_{\max}$ bounding the positive term on the
   binade, any candidate with $|\psi(x)| \le \rho S_{0}$ satisfies
   $|\psi(x)| \le 2.01\rho P_{\max}$. Between it and the root,
   $|\pi\cot(\pi g)| \ge (1 - 2\rho)P_{\min}$, so the derivative
   $\pi^{2} + \pi^{2}\cot^{2}(\pi g) - \psi'(N + 2 - g)$ exceeds
   $(1 - 4\rho)P_{\min}^{2}$ (since $\psi'(N + 2 - g) < 1$ here). Dividing the
   residual allowance by this derivative lower bound gives the search radius in
   $g$.
3. **Binades $22 \le k \le 47$:** Midpoint linear enclosures of the inverse root
   $N^{\ast}(p\Delta_{k}) = y^{\ast} + p\Delta_{k} - 2$ (where
   $\psi(y^{\ast}) = \pi\cot(\pi p\Delta_{k})$) over grid fractions $p$,
   combined with exact integer modular hit tests, certify every $p$. Dividing
   the same residual allowance by the lower bound $1/y$ on $\psi'(y)$ gives the
   search radius in $N$, with $\exp(\text{upper bound on }\pi\cot(\pi g)) + 2$
   bounding $y$ between the candidate and its inverse root.

In both block searches, Taylor's remainder bound, interval uncertainty in the
tangent line, and outward integer rounding bound the distance to the grid. The
modular test enumerates wraps via the Euclidean algorithm: when an increasing
progression wraps through $qM$, the first residue after the wrap is
$(a - qM)\bmod b$, where $b$ is its slope. Blocks that cannot be discarded are
subdivided down to adjacent grid points around the root. For fixed $g$, the
ratio of the positive term to the cotangent increases with $N$; for fixed
$N \ge 512$ and increasing $g$, the cotangent decreases in relative magnitude
faster than the positive term since $c/(\pi^{2} + c^{2}) \le 1/(2\pi)$ for
$c = \pi\cot(\pi g)$. The two adjacent grid points therefore suffice in either
search.

4. **$k \ge 48$:** $\psi(2^{48} + 1) > 2\pi\cot(\pi/16)$, while every
   non-integer binary64 value has $g \ge 2^{-4}$. Thus $T_{0}(g)$ stays below
   half the positive term on the cancelling halves, giving
   $|\psi(x)| > S_{0}(x)/3$.

For tetragamma (`polygamma_higher.py`), adjacent binary64 root brackets for
$N < 65536$ and analytic dominance for $N \ge 65536$ prove
$|\psi''(x)| > 2^{-70}S_{2}(x)$ globally. Combining pre-rounding error below
$2^{-220}S_{m}$ with separation above $2^{-70}S_{m}$ yields exact signs and
$\le 0.5 + 2^{-97}$ ULP across every root neighborhood, with no subnormal
results on $x < -1/4$.

## Thresholds and cold boundaries

- **Tiny nonzero $|x|$ ($0 < |x| < \tau_{m}$):** $|\psi^{(m)}(1 + x)| < 2^{-960}m!/|x|^{m + 1}$.
  - $m = 0$ ($|x| < 2^{-995}$): returns $\operatorname{RN}(-1/x)$, overflowing
    at $|x| \le 2^{-1024}$ ($\le 0.5 + 2^{-960}$ ULP).
  - $m = 1$ ($|x| < 2^{-484}$): overflows to $+\infty$ for $|x| < 2^{-512}$;
    otherwise evaluates $(2^{512}x)^{-2}\cdot 2^{1024}$ in double words
    ($\le 0.5 + 2^{-48}$ ULP).
  - $m = 2$ ($|x| < 2^{-323}$): overflows to $\mp\infty$ for $|x| < 2^{-341}$;
    otherwise evaluates $-(2^{341}x)^{-3}\cdot 2^{1024}$ in double words
    ($\le 0.5 + 2^{-47}$ ULP).
- **Large positive $x \ge L_{m}$:**
  - $m = 0$ ($x \ge 2^{969}$): `Reduction::extended` (`Dekker`) gives $\ln x$
    within $0.5 + 2^{-15}$ ULP.
  - $m = 1$ ($x \ge 2^{969}$): $\operatorname{RN}(1/x)$ gives normal and
    subnormal results within $0.5 + 2^{-967}$ ULP.
  - $m = 2$ ($x \ge 2^{484}$): underflows to $-0.0$ for $x \ge 2^{538}$; on
    $[2^{484}, 2^{538})$, evaluates $-(2^{-512}x)^{-2}\cdot 2^{-1024}$ in double
    words, rounding subnormals explicitly in $2^{-1074}$ units ($\le 0.5 + 2^{-48}$ ULP).

## Error budget and certification

`polygamma.py` certifies the double-word reflection pre-rounding budgets before
conditioning and the global digamma root separation; `polygamma_higher.py`
certifies the tetragamma root separation and 256-bit `Quad` remainders:

| Order | `Fma` | `Dekker` | Pre-root scale ($S_{m}$) | Final-result bound (binary64 / binary32) |
|---|---|---|---|---|
| $m = 0$ | $2^{-58.28}$ | $2^{-58.17}$ | $< 2^{-5}uS_{0}$ | $0.5 + 2^{-3}$ ULP / $0.5 + 2^{-17}$ ULP |
| $m = 1$ | $2^{-58.69}$ | $2^{-58.54}$ | relative | $0.5 + 2^{-5.5}$ ULP / $0.5 + 2^{-19}$ ULP |
| $m = 2$ | $2^{-57.17}$ | $2^{-57.03}$ | $< 2^{-4}uS_{2}$ | $0.5 + 2^{-2}$ ULP / $0.5 + 2^{-14}$ ULP |
