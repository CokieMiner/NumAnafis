# Real Lambert $W$ function

`lambert_w(x, k)` approximates the real branches $W_{0}(x)$ and $W_{-1}(x)$
solving $we^{w} = x$. Errors are in ulps of the exact value (`multiplier.md`
notation, $u = 2^{-53}$, $u_{32} = 2^{-24}$), for both `Fma` and `Dekker`.
`lambert.py` generates all 15 tables in `tables/lambert/lambert.rs` and
certifies every constant, approximation bound, `Fast2Sum` precondition, and
rounding error sum at 320-bit interval precision.

| Function | binary64 | binary32 |
|---|---|---|
| `lambert_w` ($k \in \lbrace -1, 0\rbrace$) | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-18}$ ULP |

## Special values and domain

The branch parameter rounds to the nearest integer with halfway ties away from
zero: $-0.5 < b < 0.5$ selects $W_{0}$, $-1.5 < b \le -0.5$ selects $W_{-1}$,
and every other value (including NaN and $\pm\infty$) returns NaN.
`lambert_w_branch` accepts an exact `i64` branch index directly.

The real domain of $W_{0}$ is $[-1/e, \infty)$ and that of $W_{-1}$ is
$[-1/e, 0)$. The rounded boundary
$x_{\text{below}} = -\operatorname{RN_{64}}(1/e)$ (`0xbfd7_8b56_362c_ef38`)
and its binary32 counterpart $-\operatorname{RN_{32}}(1/e)$ (`0xbebc_5ab2`)
both satisfy $x_{\text{below}} < -1/e < x_{\text{above}}$, where
$x_{\text{above}}$ (`0xbfd7_8b56_362c_ef37` in binary64, `0xbebc_5ab1` in
binary32) is the least in-domain floating-point value. Hence no representable
value equals $-1/e$:

- Every $x \le x_{\text{below}}$ and NaN return NaN on both branches.
- On $W_{0}$: $+\infty \mapsto +\infty$; $\pm 0 \mapsto \pm 0$.
- On $W_{-1}$: $x > 0$ (including $+\infty$) returns NaN; $\pm 0 \mapsto -\infty$.

## Domain partition and table layout

Every finite in-domain operand enters a straight-line polynomial evaluation
with no iteration and no exponential call.

| Regime | Variable | binary64 domain / table | binary32 domain / table |
|---|---|---|---|
| Near zero ($W_{0}$) | $x$ | $\vert x\vert \le 2^{-9}$, deg 5 `ZERO` | $\vert x\vert \le 2^{-7}$, deg 5 `ZERO32` |
| Branch point ($W_{0}, W_{-1}$) | $p = \pm\sqrt{2(ex + 1)}$ | $x \in (-1/e, -1/4]$, 53 rows deg 9 `BRANCH` | same, 27 rows deg 8 `BRANCH32` |
| Negative $W_{0}$ | $u = -x$ | $u \in (2^{-9}, 1/4)$, 112 rows deg 11 `W0_NEG` | $u \in (2^{-7}, 1/4)$, 40 rows deg 8 `W0_NEG32` |
| Positive $W_{0}$ | $x$ | $x \in (2^{-9}, 4)$, 88 rows deg 11 `W0_POS` | $x \in (2^{-7}, 4)$, 72 rows deg 7 `W0_POS32` |
| Large $W_{0}$ | $\ell = \ln x$ | $x \ge 4$ ($\ell \in [1, 768)$), 76 rows deg 11 `W0_LOG` | $x \ge 4$ ($\ell \in [1, 128)$), 56 rows deg 7 `W0_LOG32` |
| Moderate $W_{-1}$ | $\ell = -\ln(-x)$ | $\ell \in [1.375, 8)$, 42 rows deg 11 `WM1_LOW` | same, 42 rows deg 7 `WM1_LOW32` |
| Asymptotic $W_{-1}$ | $\ell = -\ln(-x)$ | $\ell \in [8, 768)$, 52 rows deg 11 `WM1_HIGH` | $\ell \in [8, 128)$, 32 rows deg 7 `WM1_HIGH32` |

In every binary64 table other than `ZERO`, $c_{0}$ and $c_{1}$ are stored as
non-overlapping double words and $c_{2}, \dots, c_{d}$ as single words. Binary32
kernels widen the operand to binary64, evaluate single-word binary64 Estrin
polynomials, and round once to binary32.

## Analytic bounds and approximation errors

For every row centered at $c$ with half-width $h$, `lambert.py` expands the
exact target function to $N = 28$ Taylor terms via its defining differential
equation, bounds the degree-$N$ remainder by Cauchy's inequality on a disk
$|z - c| = R > h$, and encloses the polynomial difference over 64 subintervals
by interval arithmetic.

### Near-zero $W_{0}$

By Lagrange inversion,

$$
W_{0}(x) = x - x^{2} + x^{3} r(x), \qquad
r(x) = \sum_{n=0}^{\infty} \frac{(-1)^{n}(n + 3)^{n + 2}}{(n + 3)!}\thinspace x^{n},
$$

and $q(x) = (W_{0}(x) - x)/x^{2} = -1 + x\thinspace r(x)$. On $|z| = 1/4 < 1/e$,
$|W_{0}(z)| \le -W_{0}(-1/4) < 0.36$, giving $|q(z)| \le 16(-W_{0}(-1/4) + 1/4)$
and $|r(z)| \le 64(-W_{0}(-1/4) + 5/16)$, so the $N = 28$ Cauchy remainder on
$|x| \le h$ is bounded by $M(4h)^{N}/(1 - 4h)$.

### Branch-point uniformization $S(p)$

Setting $q = ex + 1 > 0$ and $p = \pm\sqrt{2q}$ ($+p$ for $W_{0}$, $-p$ for
$W_{-1}$), the function $S(p) = W((p^{2}/2 - 1)/e)$ is analytic on
$|p| < \sqrt{2}$ with $S(0) = -1$, $S'(0) = 1$, and $U(p) = S(p) + 1$
satisfying

$$
\left(\frac{p^{2}}{2} - 1\right) U U' = p(U - 1).
$$

On the closed disk $|p| \le R_{S} = 1.25 < \sqrt{2}$,
$z = (p^{2}/2 - 1)/e$ satisfies $|z + 1/e| = |p|^{2}/(2e) < 1/e$, so
$\operatorname{Re} z < 0$ everywhere on the disk. On the lines
$\operatorname{Im} w = \pm 3\pi/2$, $w = x \pm i\tfrac{3\pi}{2}$ gives
$\operatorname{Re}(we^{w}) = \tfrac{3\pi}{2}e^{x} > 0$, so by connectivity
from $S(0) = -1$ we have $|\operatorname{Im} S(p)| < 3\pi/2$ throughout
$|p| \le R_{S}$.

On $|p| = R_{S}$, $z_{\min} = (1 - R_{S}^{2}/2)/e \le |z| \le (1 + R_{S}^{2}/2)/e < e$.
Then $\operatorname{Re} w \ge 1$ implies $|we^{w}| \ge e > |z|$, so
$\operatorname{Re} S(p) < 1$; and $\operatorname{Re} w \le -6$ implies
$|we^{w}| \le (6 + 3\pi/2)e^{-6} < z_{\min}$, so $\operatorname{Re} S(p) > -6$.
Hence $|S(p)| \le \sqrt{36 + (3\pi/2)^{2}}$ on $|p| = R_{S}$, giving radius
$R = R_{S} - |c|$ for every row center $c \in [-13/16, 13/16]$.

### Direct $W_{0}$ and logarithmic $W_{0}, W_{-1}$

- **Direct $W_{0}$:** $(c + t)(1 + W)W' = W$ generates exact Taylor
  coefficients at $c \neq 0$. The boundary of $W_{0}(\mathbb{C} \setminus (-\infty, -1/e])$
  is $x = -y\cot y$ ($|y| < \pi$), which satisfies $-y\cot y \ge -1$ (since
  $y\cos y \le \sin y$ on $(0, \pi)$), so $\operatorname{Re} W_{0}(z) > -1$ and
  $|\operatorname{Im} W_{0}(z)| < \pi$. Whenever $\operatorname{Re} w \ge 1$,
  $|z| = |w|e^{\operatorname{Re} w} \ge e^{\operatorname{Re} w}$ gives
  $\operatorname{Re} w \le \ln|z|$; hence on $|z - c| = R = 0.85(c + 1/e)$,
  $|W_{0}(z)| \le \sqrt{\max(1, \ln(|c| + R))^{2} + \pi^{2}}$.
- **Logarithmic $W_{0}$:** $F(\ell) = W_{0}(e^{\ell})$ satisfies
  $(1 + F)F' = F$ with $0 < F'(\ell) < 1$ on $\mathbb{R}$. On
  $|\ell - c| \le R = 0.85c$ ($c \ge 1$), $\operatorname{Re}\ell > 0$ implies
  $|F(\ell)e^{F(\ell)}| = e^{\operatorname{Re}\ell} > 1$. Since
  $|we^{w}| \le e^{-1} < 1$ on $(-\infty, 0]$ and
  $|we^{w}| \le \tfrac{1}{2}e^{1/2} < 1$ on $|w| \le 1/2$, $F(\ell)$ never hits
  $(-\infty, 0]$ and satisfies $|F(\ell)| > 1/2$. Thus $F = \ell - \operatorname{Log} F$
  uses the principal logarithm ($|\operatorname{Im}\operatorname{Log} F| < \pi$,
  $|\ln|F|| \le \ln 2 + |F|/2$), giving
  $|F(\ell)| \le 2(c + R + \pi + \ln 2)$.
- **Logarithmic $W_{-1}$:** $G(\ell) = W_{-1}(-e^{-\ell}) = -H(\ell)$
  satisfies $(H - 1)H' = H$ with $|G'(\ell)| = H/(H - 1)$ on $(1, \infty)$. On
  $|\ell - c| \le R = 0.85(c - 1)$, $\operatorname{Re}\ell > 1$ gives
  $\operatorname{Re} H - \ln|H| = \operatorname{Re}\ell > 1$, which forbids
  $|H| = 1$. By connectivity from $H(c) > 1$, $|H| > 1$ and
  $\operatorname{Re} H > 1$ throughout the disk. Thus $H - \operatorname{Log} H = \ell$
  uses the principal logarithm ($|\operatorname{Im}\operatorname{Log} H| < \pi/2$,
  $\ln|H| \le |H|/2$), yielding $|H(\ell)| \le 2(c + R) + \pi$.

## Reduction, indexing, and rounding errors

### Near-zero evaluation

In binary64 (`|x| <= 1/512`), $x = \pm 0$ returns $x$ directly to preserve the
sign of $-0$. For nonzero $x$, `two_product(x, x)` gives exact
$s_{h} + s_{l} = x^{2}$ (for $|x| < 2^{-511}$, $|x^{2} - s_{h}| \le 2^{-1074}$
is negligible against $u|x|$), `fast_two_sum(x, -s_h)` gives exact
$h + t = x - s_{h}$ with $|t| \le u|x|$ since $s_{h} \le |x|/512$, and
$\hat{r}$ evaluates the degree-5 Estrin polynomial of $r(x)$. Forming
$L = \operatorname{RN}(\operatorname{RN}(s_{h}x)\hat{r} - s_{l})$ and
returning $\operatorname{RN}(h + \operatorname{RN}(t + L))$ holds the
pre-rounding relative error below $2^{-67.17}$. In binary32 (`|x| <= 1/128`),
$\operatorname{RN}(\operatorname{RN}(x^{2})\hat{q}(x) + x)$ keeps $\pm 0$
without a branch and holds relative error below $2^{-48.15}$.

### Branch-point reduction

`LAMBERT_E_TRIPLE` holds non-overlapping $(e_{0}, e_{1}, e_{2})$ certified
within $\Delta e \le 2^{-163.61}e$ of $e$. For $x \in [x_{\text{above}}, -1/4]$,
$p_{0} + r_{0} = e_{0}x$ (`two_product`) satisfies $-1 \le p_{0} \le -0.5$, so
$d_{0} = 1 + p_{0}$ is exact by Sterbenz's lemma. Exact `two_product`
$p_{1} + r_{1} = e_{1}x$ and `two_sum` chains $s_{1} + t_{1} = d_{0} + r_{0}$
($|t_{1}| \le u(q + 0.25u)$) and $s_{2} + t_{2} = s_{1} + p_{1}$
($|t_{2}| \le u(q + 0.5u^{2})$) leave only two rounded additions in
$\text{rest} = \operatorname{RN}(\operatorname{RN}(t_{1} + t_{2}) + \operatorname{RN}(e_{2}x + r_{1}))$,
whose error is at most $4u^{2}q + 1.8u^{3}$. A final exact
`two_sum(s2, rest)` gives $(q_{h}, q_{l})$ with relative error below
$8u^{2} + (0.37\thinspace\Delta e + 8u^{3})/q_{\min} < 2^{-101}$ even at
$q_{\min} = ex_{\text{above}} + 1 > 2^{-52.93}$. Exact doubling and
`Multiplier::double_sqrt` (`multiplier.md`, relative error $\le 5.2u^{2}$,
$|p_{l}| \le 1.52u|p_{h}|$, $2q_{h} > 2^{-52} \gg 2^{-969}$) produce
$(p_{h}, p_{l})$ with $|p_{h}| \le p(-1/4) < 0.8006 < 13/16$.

Adding $1.5 \cdot 2^{52} + 26$ to exact $32p_{h}$ rounds to the nearest integer
$k \in \lbrace 0, \dots, 52\rbrace$ in the low six significand bits; subtracting
it and multiplying by $2^{-5}$ recovers exact $c_{k} = (k - 26)/32$ with
$|p_{h} - c_{k}| \le 1/64$. Either $c_{k} = 0$ or $|c_{k}|/2 \le |p_{h}| \le 2|c_{k}|$,
so $v_{h} = p_{h} - c_{k}$ is exact by Sterbenz's lemma. In binary32,
$q = \operatorname{RN}(\operatorname{RN}(e_{0}x + 1) + \operatorname{RN}(e_{1}x))$
(`exact_mul_add`) and `Root::sqrt(2.0 * q)` incur relative error below
$2.01u$ on $q_{\min,32} > 2^{-25}$.

### Binade indexing and logarithmic reduction

For a binade table with $2^{B}$ subintervals per binade ($B \in \lbrace 3, 4\rbrace$),
clearing the lower $52 - B$ bits of a positive normal operand's binary64 word
and setting bit $51 - B$ yields the exact subinterval midpoint $c_{j}$ with
$c_{j}/2 < t < 2c_{j}$, so $v_{h} = t - c_{j}$ is exact by Sterbenz's lemma.

- For $W_{0}$ on $x \ge 4$, `Reduction::extended` (`pow.md`) yields normalized
  $(\ell_{h}, \ell_{l}) \approx \ln x \in [1, 768)$ within relative error
  $\varepsilon_{L} \le 2^{-68.72}$ (`Fma`) / $2^{-68.36}$ (`Dekker`).
- For $W_{-1}$ on $-1/4 < x < 0$, `Reduction::word(-x)` scales subnormals
  down to $2^{-1074}$, giving negated normalized
  $(\ell_{h}, \ell_{l}) \approx -\ln(-x) \in [1.375, 768)$ with the same
  $\varepsilon_{L}$.
- Binary32 logarithmic paths use `Reduction::new32` and `evaluate32` (`log.md`),
  exact on every widened binary32 significand, with relative error at most
  $2^{-43.06}$ on $[1, 128)$ and $[1.375, 128)$.

### Row evaluation

Each binary64 table row evaluates the tail $\sum_{k=2}^{d} c_{k}v_{h}^{k-2}$
by single-word Estrin, forms exact $c_{1}v_{h} = p_{h} + p_{l}$ (`two_product`)
and `Fast2Sum` $(H, e) = \operatorname{Fast2Sum}(c_{0}, p_{h})$ (precondition
$|p_{h}| \le |c_{0}|$ verified for every row in `lambert.py`), accumulates
$s_{3} = \operatorname{RN}(c_{1,l}v_{h} + \operatorname{RN}(e + \operatorname{RN}(p_{l} + c_{0,l})))$,
adds $v_{h}^{2}\cdot\text{tail}$, propagates $v_{l}(c_{1} + v_{h}(2c_{2} + 3c_{3}v_{h}))$
when $v_{l} \ne 0$, and performs the single final rounding $\operatorname{RN}(H + \text{low})$.

## Error budget

`lambert.py` sums the approximation, propagated input, low-word omission, and
per-operation rounding errors for every row and both multipliers:

| Regime | binary64 `Fma` | binary64 `Dekker` | binary32 |
|---|---|---|---|
| Near zero ($W_{0}$) | $\le 2^{-67.34}$ | $\le 2^{-67.17}$ | $\le 2^{-48.15}$ |
| Branch point ($W_{0}, W_{-1}$) | $\le 2^{-62.45}$ | $\le 2^{-62.26}$ | $\le 2^{-49.34}$ |
| Negative $W_{0}$ | $\le 2^{-62.44}$ | $\le 2^{-62.19}$ | $\le 2^{-48.65}$ |
| Positive $W_{0}$ | $\le 2^{-61.04}$ | $\le 2^{-60.79}$ | $\le 2^{-45.77}$ |
| Large $W_{0}$ ($\ln x$) | $\le 2^{-61.35}$ | $\le 2^{-61.14}$ | $\le 2^{-42.42}$ |
| Moderate $W_{-1}$ ($[1.375, 8)$) | $\le 2^{-61.24}$ | $\le 2^{-61.11}$ | $\le 2^{-42.16}$ |
| Asymptotic $W_{-1}$ ($[8, 768)$) | $\le 2^{-62.88}$ | $\le 2^{-62.68}$ | $\le 2^{-42.89}$ |
| **Worst relative error $\delta$** | $\le 2^{-61.04}$ | $\le 2^{-60.79}$ | $\le 2^{-42.16}$ |

By the binade rounding bound (`quotient.md`), the final rounding adds at most
$0.5$ ULP plus $2^{53}\delta$ in binary64 (at most $0.5 + 2^{-8.04}$ ULP under
`Fma` and $0.5 + 2^{-7.79}$ ULP under `Dekker`, both within $0.5 + 2^{-7}$ ULP)
and $0.5 + 2^{24}\delta$ in binary32 (at most $0.5 + 2^{-18.16}$ ULP, within
$0.5 + 2^{-18}$ ULP).
