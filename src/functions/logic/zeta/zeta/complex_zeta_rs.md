# Complex Riemann zeta high-ordinate and far-plane paths

This file proves the cold-path evaluators of complex $\zeta(z)$ for
$z = x + iy$ ($y > 0$) outside the moderate rectangle of `complex_zeta.md`:

- high ordinates inside the critical strip ($-1/2 \le x < 14$,
  $256 < y \le 2^{28}$; the dispatch sends $x \ge 14$, and $7 \le x < 14$ with
  $y > 2^{18}$, to the Dirichlet series) via Gaussian-trapezoidal Riemann–Siegel
  integration;
- far right half-plane Dirichlet sums ($x \ge 7$, $y > 256$ up to
  $y < 2^{1024}$) and far-RHP imaginary tails ($x \ge 55$, with $x \ge 1000$ or
  $y \ge 2^{30}$) via `FixedPower` (`complex_power_fixed.md`);
- far left half-plane reflection ($x < -1/2$ outside the moderate rectangle,
  covering all finite $y < 2^{1024}$ for $x \le -6$ and $y \le 2^{28}$ for
  $-6 < x < -1/2$) via `FixedPower`.

All cold paths dispatch via `Kernel::evaluate_cold` (`Fma` or `Dekker`,
$u = 2^{-53}$, bounded by the `Dekker` worst case) and `FixedPower`. Every table
word and analytic remainder is certified in interval arithmetic by
`complex_zeta.py`.

| Format | Domain (outside unsupported large-$\vert y\vert$ strip) | Bound per component |
|---|---|---|
| binary64 (`Fma` / `Dekker`) | High-ordinate strip, far RHP, and far LHP | $\le 0.5$ ULP $+ 2^{-3}$ ULP($S$) |

Here $\chi(z) = 2^{z}\pi^{z - 1}\sin(\pi z/2)\Gamma(1 - z)$ and $S(z)$ are the
reflection factor and component scale defined in `complex_zeta.md`. For
$-6 < x < 7$ and $y > 2^{28}$ (the unsupported large-$|y|$ strip), the kernel
returns $(\mathrm{NaN}, \mathrm{NaN})$.

## Gaussian-trapezoidal Riemann–Siegel integration

For $-1/2 \le x < 14$ and $256 < y \le 2^{28}$, let
$a = \sqrt{y/(2\pi)}$, $N = \lfloor a \rfloor \in [6, 6536]$, and
$w_{0} = N + 1/2$. Siegel's exact integral decomposition gives

$$
\zeta(z) = \mathcal{R}(z) + \chi(z)\thinspace\overline{\mathcal{R}(1 - \bar z)}, \qquad
\mathcal{R}(z) = \sum_{n = 1}^{N} n^{-z}
+ (-1)^{N - 1} \int_{-\infty}^{\infty}
\frac{w(r)^{-z} e^{i\pi w(r)^{2}}}{2i\cos(\pi e^{i\pi/4} r)}\thinspace e^{i\pi/4}\thinspace dr,
$$

along the steepest-descent line $w(r) = w_{0} + e^{i\pi/4} r$. Expanding
$w(r)^{2} = N^{2} + N + \tfrac{1}{4} + 2w_{0}e^{i\pi/4}r + i r^{2}$ (where
$e^{i\pi(N^{2} + N)} = 1$ identically) and factoring out $w_{0}^{-z}e^{i\pi/4}$
cancels the $O(\sqrt{y})$ linear phase analytically into

$$
\delta = \frac{2\pi w_{0}^{2} - y}{w_{0}} = O(1),
$$

computed from the triple-word expansion of $2\pi$ (`TWO_PI_TRIPLE`) and exact
$w_{0}^{2} < 2^{26}$. The quadratic logarithm term combines with
$i\pi(e^{i\pi/4}r)^{2} = -\pi r^{2}$ to produce Gaussian decay
$\approx e^{-2\pi r^{2}}$. Applying the trapezoidal rule with step $h = 1/24$
and half-count $M = 84$ ($|r| \le 3.5$) using precomputed complex weights

$$
W_{j} = \frac{h\thinspace e^{i\pi/4} e^{-\pi(jh)^{2}}}{2i\cos(\pi e^{i\pi/4} jh)}
\qquad (|j| \le 84)
$$

evaluates $\mathcal{R}(z)$ and $\mathcal{R}(1 - \bar z)$ simultaneously.

### 104-bit prime logarithms and phase reduction

To preserve phase accuracy in $\sum_{n = 1}^{N} n^{-z}$ up to $y = 2^{28}$
($N \le 6536$, $y\ln N < 2^{31.2}$), each prime logarithm is formed to 104 bits.
Writing $x = 2^{e}m$ with $m \in [1, 2)$ and $c = 1 + k/32$
($k = \operatorname{round}(32(m - 1))$), the reduced variable
$v = (m - c)/(m + c)$ satisfies $|v| \le 2^{-7}$. Truncating
$2\operatorname{atanh} v$ at $v^{13}/13$ leaves a remainder below $2^{-107.9}$.
Reducing $y\ln n$ modulo $2$ half-turns retains more than 72 fractional bits per
term, and compensated summation keeps the main-sum rounding error below
$2^{-57}S(z)$.

## Fixed-point reflection and far half-planes

### Fixed-point reflection factor $\chi(z)$

Let $\mu(w) = \ln\Gamma(w) - (w - \tfrac{1}{2})\ln w + w - \tfrac{1}{2}\ln(2\pi)$
be Binet's Stirling remainder (`complex_gamma.md`). The logarithm of $\chi(z)$
decomposes as

$$
\ln\chi(z) = \Bigl(\frac{1}{2} - z\Bigr)\ln(1 - z)
+ \Bigl(z - \frac{1}{2}\Bigr)\ln(2\pi) - (1 - z) + \mu(1 - z)
+ \ln 2 + \ln\sin\Bigl(\frac{\pi z}{2}\Bigr).
$$

`FixedPower` (`complex_power_fixed.md`) accumulates the $\pi$-scaled exponent
in 4544-bit windows using the fixed-point expansion of $\ln(2\pi)/\pi$
(`ZETA_LOG_TWO_PI_FIXED`):

- For $y \ge 24$, $\ln 2 + \ln\sin(\pi z/2) = \tfrac{1}{2}\pi y + i\tfrac{1}{2}\pi(1 - x)$
  within $2^{-108.7}$. Adding this asymptotic term directly inside the
  fixed-point accumulator cancels the $-\tfrac{1}{2}\pi y$ from
  $\ln\Gamma(1 - z)$ without intermediate overflow up to $y < 2^{1024}$.
- For $y < 24$, writing $x/2 = k + g$ ($k \in \mathbb{Z}$, $|g| \le 1/2$),
  `ComplexGamma::sine` supplies $\ln\sin(\pi(g + iy/2))$ and its parity (or the
  linear approximation $\pi(g + iy/2)$ when $y < 2^{-399}$).

Multiplying $\chi(z)$ (returned as `Wide` via `FixedPower::finish_wide`) by
$\overline{\zeta((1 - x) + iy)}$ avoids intermediate overflow and preserves
quarter-turn accuracy near the coordinate axes, subnormal scaling, and exact
infinity signs. For $x \le -114$, $1 - x \ge 115$ implies
$|\zeta(1 - z) - 1| < 2^{-115}$, so $\zeta(z) = \chi(z)$ directly.

### Far right half-plane via `FixedPower`

- **Direct Dirichlet ($x \ge 7$, $y > 256$):** Sums
  $\sum_{k = 1}^{N} k^{-x - iy}$ with
  $N \in \lbrace 6, 10, 20, 52, 256, 1750\rbrace$ for
  $x \ge 32, 22, 16, 12, 9, 7$ via `FixedPower::exponential_wide` in `Wide`
  arithmetic. Every Dirichlet tail stays below $2^{-66.16}$ uniformly over all
  finite $y < 2^{1024}$.
- **Far-RHP imaginary tail ($x \ge 55$, with $x \ge 1000$ or $y \ge 2^{30}$):**
  Returns $\operatorname{Re}\zeta(z) = 1$ and sums
  $-\sum_{k = 2}^{K} k^{-x}\sin(y\ln k)$ via `FixedPower::exponential_wide` for
  $K \in \lbrace 5, 3, 2\rbrace$ ($x \ge 55, 96, 115$). For $x \ge 1076$,
  $\sum_{k = 2}^{\infty} k^{-x} < 2^{-1075}$ lies below half the least
  subnormal, so the imaginary part rounds to zero.

## Error budget and certification

`complex_zeta.py` certifies every quadrature, truncation, and phase bound in
interval arithmetic (using the Trefethen–Weideman strip theorem with strip
half-width $b = 0.30$ uniformly over $\sigma \in [-13, 14]$—covering both
$\sigma = x$ and $\sigma = 1 - x$—and $w_{0} \ge 6.5$):

| Component | Certified bound |
|---|---|
| Trapezoidal strip discretization ($h = 1/24$, $b = 0.30$, $\sigma \in [-13, 14]$) | $\le 2^{-61.19}\thinspace w_{0}^{-\sigma}$ |
| Trapezoidal tail truncation ($M = 84$, $\vert r\vert > 3.5$, $\sigma \in [-13, 14]$) | $\le 2^{-78.76}\thinspace w_{0}^{-\sigma}$ |
| 104-bit prime logarithm truncation ($\vert v\vert \le 2^{-7}$, degree 13) | $\le 2^{-107.9}$ |
| Main-sum phase error per term ($y \le 2^{28}$, $N \le 6536$) | $\le 2^{-72.86}$ |
| Far-RHP Dirichlet tails ($x \ge 7, 12, 16, 22, 32$) | $\le 2^{-66.16}$ |
| Far-RHP imaginary tails ($x \ge 55, 96, 115$) | $\le 2^{-67.23}\cdot 2^{-x}$ |
| Far-LHP $\zeta(1 - z) - 1$ ($x \le -114$) and $y \ge 24$ log-sine omission | $\le 2^{-115.0}$, $\le 2^{-108.7}$ |

Near nontrivial zeros in the critical strip, $\mathcal{R}(z)$ and
$\chi(z)\overline{\mathcal{R}(1 - \bar z)}$ cancel against $S(z)$, while
compensated summation, 104-bit phase reduction, and `FixedPower` keep the total
pre-rounding error below $2^{-57}S(z) < 2^{-4}\operatorname{ulp}(S)$. The
rounding lemma yields at most $0.5$ ULP $+ 2^{-3}$ ULP($S$) per component.
