# Complex polygamma functions of orders 0, 1, and 2

Errors are in ulps of the exact value per component (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers. Off the real axis $\psi^{(m)}(z)$ cancels
between its recurrence / series terms and its reflection term, so the bounds
are mixed (`docs/BOUNDS.md`): for $z = x + iy$ ($y > 0$) and $n = \max(0, \lceil 10 - x\rceil)$,

$$
S_{m}(x + iy) = |\psi^{(m)}(z + n)| + m!\sum_{k = 0}^{n - 1}|z + k|^{-m - 1}
\quad (x \ge 1/2), \qquad
S_{m}(x + iy) = S_{m}(1 - x + iy) + |T_{m}(z)| \quad (x < 1/2),
$$

where $T_{m}(z) = -\pi^{m + 1}\frac{d^{m}}{d(\pi z)^{m}}\cot(\pi z)$ is the
reflection term. This file proves `complex_polygamma.rs`;
`complex_polygamma_series.md` proves `complex_polygamma_series.rs`,
`complex_narrow.md` proves the binary32 fast path (`complex_narrow.rs`), and
`complex_polygamma.py` certifies `POLYGAMMA_SERIES`, the Stieltjes bounds, and
the error sums.

| Function | Scope | binary64 | binary32 |
|---|---|---|---|
| `digamma` ($m = 0$) | real axis ($y = \pm 0$) | `polygamma.md`, `polygamma_reflection.md` | `polygamma.md`, `polygamma_reflection.md` |
| `digamma` ($m = 0$) | off the real axis | $\le 0.5$ ULP $+ 2^{-6}$ ULP($S_{0}$) | $\le 0.5$ ULP $+ 2^{-16}$ ULP($S_{0}$) |
| `trigamma` ($m = 1$) | real axis ($y = \pm 0$) | `polygamma.md`, `polygamma_reflection.md` | `polygamma.md`, `polygamma_reflection.md` |
| `trigamma` ($m = 1$) | off the real axis | $\le 0.5$ ULP $+ 2^{-4}$ ULP($S_{1}$) | $\le 0.5$ ULP $+ 2^{-16}$ ULP($S_{1}$) |
| `tetragamma` ($m = 2$) | real axis ($y = \pm 0$) | `polygamma.md`, `polygamma_reflection.md` | `polygamma.md`, `polygamma_reflection.md` |
| `tetragamma` ($m = 2$) | off the real axis | $\le 0.5$ ULP $+ 2^{-3}$ ULP($S_{2}$) | $\le 0.5$ ULP $+ 2^{-14}$ ULP($S_{2}$) |
| `trigamma` (real component), `tetragamma` (imaginary component) | $x = 1/2$, $0 < \vert y\vert < \infty$ | $\le 0.5 + 2^{-4}$ ULP (also subnormal) | $\le 0.5 + 2^{-28}$ ULP |

`polygamma(z, order)` rounds `order.re` to the nearest integer (halfway away
from zero), dispatches $0, 1, 2$ to `digamma`, `trigamma`, `tetragamma`,
dispatches $3 \le n \le 2^{63} - 1$ to `complex_polygamma_higher.rs`
(`complex_polygamma_higher.md`), and returns $(\mathrm{NaN}, \mathrm{NaN})$
for negative, nonfinite, or $\ge 2^{63}$ orders; `polygamma_order(z, order)`
dispatches an exact `i64` order without float rounding.

## Symmetries and special values

Every kernel evaluates at $(x, y) = (\operatorname{Re} z, |\operatorname{Im} z|)$
and XORs the sign bit of $\operatorname{Im} z$ onto the imaginary output, so
$\psi^{(m)}(\bar z) = \overline{\psi^{(m)}(z)}$ holds bit for bit.

- **NaN and real axis:** Any NaN component returns $(\mathrm{NaN}, \mathrm{NaN})$.
  At $y = \pm 0$, the real `digamma`, `trigamma`, or `tetragamma` runs on $x$,
  with imaginary part $\pm 0$ signed as $\operatorname{Im} z$ (or NaN when the
  real value is NaN).
- **Infinities off the axis ($y > 0$):** At $x = -\infty$, the reflection term
  $\cot(\pi z)$ has no limit as $x \to -\infty$ for finite $y$ (and oscillates
  on rays), returning $(\mathrm{NaN}, \mathrm{NaN})$. For other infinite
  operands ($x = +\infty$ or $y = +\infty$ with $x > -\infty$), the asymptotic
  limits hold: $\psi(z) \sim \ln z$ (`ComplexLogarithm::ln`),
  $\psi'(z) \to (\pm 0, \mp 0)$ with $\operatorname{Re}$ signed as $x$ and
  $\operatorname{Im} = -0$ (since $\operatorname{Im}(1/z) = -y/|z|^2 < 0$ for
  $y > 0$), and $\psi''(z) \sim -1/z^2$ giving $(-0, \pm 0)$ when $|x| = \infty$
  and $(+0, \pm 0)$ when $x$ is finite and $y = +\infty$.

## Partition and reflection ($y > 0$)

For $2^{-400} \le y < 2^{400}$, $-2^{51} < x < 2^{400}$, and ($x = 0$ or
$|x| \ge 2^{-400}$), away from the pole neighborhoods ($x < 1/2$ with
$|g| < 2^{-60}$ and $y < 2^{-60}$), the fast path splits at $x = 1/2$:

### Right half-plane ($x \ge 1/2$)

`ComplexGamma::polygamma` (`complex_polygamma_series.md`) evaluates
$\psi^{(m)}(z)$ directly. On the critical line $x = 1/2$, the real coordinate
of trigamma and the imaginary coordinate of tetragamma are given independently
by half the reflection term. For $y \ge 9$, evaluation uses the Fourier series
of `complex_polygamma_fourier.md`. For $2^{-400} \le y < 9$, the reflection
term gives a double word for the sole nonzero coordinate, so its modulus error
bound of $(2m + 3)\cdot 0.00743u + 80u^2$ is relative to that coordinate, and
dividing by two is exact. For $0 < y < 2^{-400}$, $\pi^2/(2\cosh^2(\pi y))$
and $\pi^3\sinh(\pi y)/\cosh^3(\pi y)$ equal $\pi^2/2$ and $\pi^4 y$ within
relative error $2^{-793}$, evaluated in `Wide` and rounded once to binary64
(including subnormal imaginary components). Binary32 narrows the binary64
result, keeping intermediate error below $2^{-28}$ binary32 ULP.

### Left half-plane ($x < 1/2$)

With $r = \operatorname{round}(x)$, exact $g = x - r \in [-1/2, 1/2]$, and
$(w, w_{l}) = \text{TwoSum}(1, -x)$, DLMF 5.15.6 conjugated to the upper
half-plane gives

$$
\psi^{(m)}(x + iy) = (-1)^{m}\overline{\psi^{(m)}(1 - x + iy)} + T_{m}(g + iy),
$$

summed in double words by `TwoSum` (taking $(-R_{\mathrm{re}}, R_{\mathrm{im}})$
for $m = 1$ and $(R_{\mathrm{re}}, -R_{\mathrm{im}})$ for $m = 0, 2$). Note
that $S_{m}$ uses $\lceil 10 - x\rceil$ while the kernel shifts to $9$: for
$x \in [9, 10)$, $|\psi^{(m)}(z)| \le |\psi^{(m)}(z + 1)| + m!|z|^{-m - 1} = S_{m}(z)$
by the triangle inequality, so every recurrence and series term is bounded by
$S_{m}(z)$.

## Cold boundary paths

- **Pole neighborhoods ($x < 1/2$ with $|g| < 2^{-60}$ and $y < 2^{-60}$):**
  Near the pole $r = -n$ ($n \ge 0$), $\zeta = g + iy$ satisfies
  $\psi^{(m)}(-n + \zeta) = (-1)^{m + 1}m!\thinspace\zeta^{-m - 1} + c_{m}(n) + c_{m + 1}(n)\zeta + O(|\zeta|^2)$
  where $c_{0}(n) = \psi(n + 1)$, $c_{1}(n) = 2\psi'(1) - \psi'(n + 1)$ with
  slope $\psi''(n + 1)(g + iy)$, and $c_{2}(n) = \psi''(n + 1)$. Scaling $\zeta$
  by $2^{-e}$ where $e = \lfloor\log_{2}\max(|g|, y)\rfloor$ puts
  $2^{-e}\zeta$ at unit scale where `ComplexGamma::power` evaluates
  $(2^{-e}\zeta)^{-m - 1}$ without overflow or cancellation loss when
  $|g| \approx y$; `Wide` shifts by $-(m + 1)e$, adds the regular term, and
  rounds once.
- **Tiny imaginary parts ($0 < y < 2^{-400}$ outside pole neighborhoods):**
  Since $\max(|g|, y) \ge 2^{-60}$ around every pole, $|z + n| \ge 2^{-60}$
  for all $n \ge 0$, so
  $\psi^{(m)}(x + iy) = \psi^{(m)}(x) + iy\psi^{(m + 1)}(x) + O(y^2\cdot 2^{60(m + 3)})$.
  Evaluating at the probe height $y_{0} = 2^{-399}$ and rescaling the imaginary
  part by $y/y_{0}$ via exact power-of-two shifts introduces relative
  truncation at most $3\cdot 2^{-219}$ (relative to $|\psi^{(m + 1)}(x)|$,
  hence well within the mixed scale $S_{m}(z)$).
- **Large coordinates ($x \ge 2^{400}$, $y \ge 2^{400}$, or $x \le -2^{51}$):**
  Rescaling $(a, y)$ by $2^{-e}$ where $e = \lfloor\log_{2}\max(|a|, y)\rfloor$
  keeps the reciprocal powers and asymptotic logarithm in normal double words;
  `Wide` applies the shifts $-e, -2e, -3e$ (adding the reflection term when
  $x < -y$) before rounding once, eliminating subnormal double-rounding across
  all orders.

## Bounds

`complex_polygamma.py` combines the double-word errors of the asymptotic
series, recurrence, reflection term, and tiny-$y$ probe
(`complex_polygamma_series.md`):

| Order | `Fma` | `Dekker` | Certified bound |
|---|---|---|---|
| `digamma` ($m = 0$) | $0.5$ ULP $+ 2^{-6.87}$ ULP($S_{0}$) | $0.5$ ULP $+ 2^{-6.30}$ ULP($S_{0}$) | $\le 0.5$ ULP $+ 2^{-6}$ ULP($S_{0}$) |
| `trigamma` ($m = 1$) | $0.5$ ULP $+ 2^{-5.07}$ ULP($S_{1}$) | $0.5$ ULP $+ 2^{-4.68}$ ULP($S_{1}$) | $\le 0.5$ ULP $+ 2^{-4}$ ULP($S_{1}$) |
| `tetragamma` ($m = 2$) | $0.5$ ULP $+ 2^{-3.47}$ ULP($S_{2}$) | $0.5$ ULP $+ 2^{-3.08}$ ULP($S_{2}$) | $\le 0.5$ ULP $+ 2^{-3}$ ULP($S_{2}$) |
