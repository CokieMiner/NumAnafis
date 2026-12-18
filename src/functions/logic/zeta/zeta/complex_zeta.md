# Complex Riemann zeta function

Errors are per component for both multipliers (`Fma` and `Dekker`), with
$u = 2^{-53}$ and $u_{32} = 2^{-24}$ (`multiplier.md` notation). Because
$\zeta(\bar z) = \overline{\zeta(z)}$, evaluation works in the closed upper
half-plane $z = x + iy$ ($y \ge 0$) and restores the sign of $\operatorname{Im} z$
at the end. The precomputed series paths are proved in
`complex_zeta_series.md`, the binary32 moderate path in `complex_zeta_f32.md`,
and the high-$|y|$ and far-plane paths in `complex_zeta_rs.md`. Every table
word and analytic remainder is certified in interval arithmetic by
`complex_zeta.py`.

| Format | Real axis ($y = 0$) | Off-axis ($y \ne 0$, outside unsupported strip) |
|---|---|---|
| binary64 (`Fma` / `Dekker`) | $\le 0.5 + 2^{-3.19}$ ULP | $\le 0.5$ ULP $+ 2^{-3}$ ULP($S$) |
| binary32 (`Fma` / `Dekker`) | $\le 0.5 + 2^{-10.78}$ ULP | $\le 0.5$ ULP $+ 2^{-9}$ ULP($S$) |

In the reflection formula

$$
\zeta(z) = \chi(z)\thinspace\zeta(1 - z), \qquad
\chi(z) = 2^{z}\pi^{z - 1}\sin\Bigl(\frac{\pi z}{2}\Bigr)\Gamma(1 - z),
$$

the mixed-bound scale $S(z)$ for the off-axis components is defined as:

- for $x \ge 55$: $S = 1$ for $\operatorname{Re}\zeta(z)$ and $S = 2^{-x}$ for
  $\operatorname{Im}\zeta(z)$;
- for $-1/2 \le x < 55$: $S(z) = |\zeta(z)| + \sum_{k = 1}^{N} k^{-x}$, where
  $N$ is the Dirichlet or Euler–Maclaurin truncation length (plus
  $|\chi(z)|\sum_{k = 1}^{N} k^{x - 1}$ in the Riemann–Siegel regime of
  `complex_zeta_rs.md`);
- for $x < -1/2$: $S(z) = |\chi(z)|\thinspace S(1 - \bar z)$.

## Special values and domain limits

- **Real axis ($y = \pm 0$):** Both binary64 and binary32 delegate directly to
  the native real `zeta` kernel (`zeta.md`), returning $(\mathrm{NaN}, \mathrm{NaN})$
  when the real result is NaN and keeping the signed imaginary zero otherwise.
- **Infinities and NaNs:** Any NaN component returns
  $(\mathrm{NaN}, \mathrm{NaN})$. For $x = +\infty$ and non-NaN $y$,
  $\zeta(+\infty + iy) = 1 + i\thinspace 0\cdot\operatorname{sign}(y)$. Both
  $-\infty + iy$ and finite $x \pm i\infty$ return $(\mathrm{NaN}, \mathrm{NaN})$.
- **Unsupported large-$|y|$ strip:** For $-6 < x < 7$ and $|y| > 2^{28}$, the
  kernel returns $(\mathrm{NaN}, \mathrm{NaN})$.

## Upper half-plane decomposition

### Precomputed core, critical strip, and left-half-plane cone

On $(-1.5, 16.5) \times (0, 4]$, $(-1.5, 1.5] \times (4, 64)$, and the cone
$-64 < x \le -1.5$ with $y \le 0.35|c|$ (where $c$ is the subinterval center),
binary64 evaluates precomputed Taylor series via 1-way hybrid Goertzel and
2-way/1-way complex Horner (`complex_zeta_series.md`). The simple pole at
$z = 1$ and subnormal $y$ down to $2^{-1074}$ are handled analytically inside
the core path. Binary32 evaluates the full moderate rectangle
$(-64, 55) \times (0, 64)$ in single-word binary64 (`complex_zeta_f32.md`) and
narrows the binary64 kernel outside it.

### Far right half-plane ($x \ge 55$)

Because $|\zeta(z) - 1| \le \zeta(55) - 1 < 2^{-54} = u/2$, the real part
$\operatorname{Re}\zeta(z) = 1$ is correctly rounded for every finite $y$.
For $x < 1000$ and $y < 2^{30}$, the imaginary part sums the leading Dirichlet
terms

$$
\operatorname{Im}\zeta(x + iy) = -\sum_{k = 2}^{K} k^{-x}\sin(y\ln k) + R_{K}(z),
$$

with $K = 5$ on $[55, 96)$, $K = 3$ on $[96, 115)$, and $K = 2$ on
$[115, 1000)$. Each phase $y\ln k$ is reduced to half-turns in double words
(`reduction.md`) and multiplied by $k^{-x}$ formed via `Power::pair`
(`exp.md`), so the truncation and rounding errors stay below
$2^{-67.23}\cdot 2^{-x}$. Outside $x < 1000$, $y < 2^{30}$, evaluation passes
to the fixed-point path (`complex_zeta_rs.md`), which underflows cleanly to
zero for $x \ge 1076$.

### Direct Dirichlet regime ($16.5 \le x < 55$, $y < 2^{30}$)

Prime-factored summation evaluates $\sum_{k = 1}^{N} k^{-z}$ with
$N \in \lbrace 18, 10, 6\rbrace$ for $x \ge 16.5, 22, 32$ (truncation tail
$\le 2^{-66.16}$). Prime powers $p^{-z} = e^{-x\ln p}(\cos(y\ln p) - i\sin(y\ln p))$
use double-word phase reduction (`reduction.md`), and composite indices are
formed by complex multiplication from already computed factors. Because
$\sum_{k = 2}^{\infty} k^{-16.5} < 2^{-16.49}$, single-word terms for $k \ge 2$
combined by compensated summation accumulate at most
$16u(\zeta(16.5) - 1) < 2^{-65.49}$ against $S \ge 1$.

### Euler–Maclaurin regime

On $[1.5, 16.5) \times (4, 64]$ and $[-1/2, 16.5) \times [64, 256]$, the kernel
evaluates the Euler–Maclaurin identity (DLMF 25.2.9),

$$
\zeta(z) = \sum_{k = 1}^{N - 1} k^{-z} + \frac{N^{1 - z}}{z - 1} + \frac{1}{2} N^{-z}
+ \sum_{m = 1}^{M} \frac{B_{2m}}{(2m)!}\thinspace\frac{\Gamma(z + 2m - 1)}{\Gamma(z)}\thinspace N^{1 - z - 2m} + R_{N, M}(z),
$$

using $(N, M) \in \lbrace (10, 18), (12, 20), (16, 23), (22, 33)\rbrace$ for
$y \le 8, 16, 32, 64$ and $(84, 36)$ on $y \in [64, 256]$. Prime powers, the
boundary terms, and the Bernoulli corrections are accumulated in double words
with compensated summation, keeping every remainder and rounding error below
$2^{-66}S$.

### Moderate reflection and tiny imaginary part ($-64 < x < -1/2$)

- **Off-cone reflection ($2^{-399} \le y \le 256$):** The kernel forms the
  exact double word $(w_{h}, w_{l}) = \text{TwoSum}(1, -x)$ so that $1 - x$
  loses no bits near $x \approx -1$, evaluates $\zeta(1 - \bar z)$ in the right
  half-plane carrying $w_{l}$, forms $\ln\Gamma(1 - z)$ via
  `ComplexGamma::right` (`complex_gamma.md`), adds
  $z\ln(2\pi) - \ln\pi$ using `LOG_TWO_PI` and `LOG_PI`, multiplies by
  $\sin(\pi z/2)$ via the factored exponential-sine product of
  `complex_zeta_series.md`, and multiplies $\chi(z)$ by
  $\overline{\zeta((1 - x) + iy)}$ in double words.
- **Tiny imaginary part ($0 < y < 2^{-399}$, $-64 < x \le -1.5$):** Here
  $\operatorname{Re}\zeta(x + iy) = \zeta(x) + O(y^{2})$ differs from the
  real value by less than $2^{-798}$, so the real part delegates to the real
  kernel (`zeta.md`). The imaginary part satisfies
  $\operatorname{Im}\zeta(x + iy) = y\thinspace\zeta'(x) + O(y^{3})$ and is
  recovered from the probe height $y_{0} = 2^{-200}$ as
  $(y/y_{0})\operatorname{Im}\zeta(x + iy_{0})$ in `Wide` arithmetic,
  preserving full accuracy down to $y = 2^{-1074}$.
- **High ordinates ($y > 256$) or far left half-plane ($x \le -64$):**
  Evaluation delegates to `complex_zeta_rs.md`.

## Error budget and certification

Every binary64 path uses double-word arithmetic (or single-word terms weighted
by $\le 2^{-16.49}$ in the Dirichlet tail) with identical error orders under
`Fma` and `Dekker`. `complex_zeta.py` certifies each approximation, coefficient
rounding, and evaluation bound in interval arithmetic:

| Regime | Scale basis | Certified binary64 bound | Certified binary32 bound |
|---|---|---|---|
| Core Goertzel ($R \le 4.03$) | $\vert G(z)\vert$ | $\le 2^{-60.17}$ | $\le 2^{-34.53}$ |
| Strip Horner ($30$ centers, $R \le \sqrt{3.25}$) | $S(z)$ | $\le 2^{-58.63}$ | $\le 2^{-34.06}$ |
| Left-half-plane cone ($y \le 0.35\vert c\vert$) | $\vert F(z)\vert$ | $\le 2^{-59.52}$ | $\le 2^{-35.05}$ |
| Euler–Maclaurin ($y \le 256$ / $y \le 64$) | $S(z)$ | $\le 2^{-67.64}$ | $\le 2^{-39.13}$ |
| Direct Dirichlet ($x \ge 16.5$) | $1$ | $\le 2^{-65.49}$ | $\le 2^{-48.89}$ |
| Far-RHP imaginary ($x \ge 55$) | $2^{-x}$ | $\le 2^{-67.23}$ | $\le 2^{-67.23}$ |

Across all regions, the combined pre-rounding component error stays below
$2^{-57}S(z) < 2^{-4}\operatorname{ulp}(S)$ in binary64 and below
$2^{-34}S(z) < 2^{-10}\operatorname{ulp_{32}}(S)$ in binary32, so the rounding
lemma gives at most $0.5$ ULP $+ 1.5 \cdot 2^{-4}$ ULP($S$) $< 0.5$ ULP $+ 2^{-3}$ ULP($S$)
(binary64) and $0.5$ ULP $+ 1.5 \cdot 2^{-10}$ ULP($S$) $< 0.5$ ULP $+ 2^{-9}$ ULP($S$)
(binary32) for both multipliers.
