# Complex gamma function and the principal branch of its logarithm

Errors are in ulps of the exact value per component (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers; subnormal bounds are in ulps of the
subnormal grid. Off the real axis both functions cancel along curves in the
plane, so the bounds are mixed (`complex_power.md`), with
$S = |\Gamma(z)|$ for `gamma` and
$S = |\ln\Gamma(z)| + |z|(1 + |\ln|z||) + 1$ for `lgamma`. This file proves
`complex_gamma.rs`; `complex_gamma_series.md` proves the recurrence, Stirling's
series, and $\ln\sin(\pi(g + iy))$ (`complex_gamma_series.rs`),
`complex_narrow.md` proves the binary32 fast path (`complex_narrow.rs`), and
`complex_gamma.py` certifies the remainders, envelopes, and error sums.

| Function | Scope | binary64 | binary32 |
|---|---|---|---|
| `gamma` | real axis ($y = \pm 0$) | $\le 0.5 + 2^{-4.5}$ ULP; subnormal $\le 0.75 + 2^{-5}$ | $\le 0.5 + 2^{-15}$ ULP |
| `gamma` | off the real axis | $\le 0.5$ ULP $+ 2^{-3}$ ULP($S$); subnormal $\le 0.75$ ULP $+ 2^{-4}$ ULP($S$) | $\le 0.5$ ULP $+ 2^{-8}$ ULP($S$) |
| `lgamma` | real axis ($y = \pm 0$) | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-13}$ ULP |
| `lgamma` | off the real axis | $\le 0.5$ ULP $+ 2^{-4}$ ULP($S$) | $\le 0.5$ ULP $+ 2^{-9}$ ULP($S$) |

## Symmetries and special values

Both functions evaluate at $(x, y) = (\operatorname{Re} z, |\operatorname{Im} z|)$
and restore the sign of $\operatorname{Im} z$ on the imaginary part by XOR, so
$\Gamma(\bar z) = \overline{\Gamma(z)}$ and
$\ln\Gamma(\bar z) = \overline{\ln\Gamma(z)}$ hold bit for bit, including on
the two sides $x \pm i0$ of the branch cut $(-\infty, 0]$.

- **NaN:** Any NaN component returns $(\mathrm{NaN}, \mathrm{NaN})$.
- **Real axis ($y = \pm 0$):** `gamma` returns $(\Gamma(x), \pm 0)$ from the
  real `gamma` (`gamma.md`), or $(\mathrm{NaN}, \mathrm{NaN})$ at the poles
  (integer $x \le 0$). `lgamma` returns $(\ln|\Gamma(x)|, \pm 0)$ for
  $x \ge 0$ and $(\ln|\Gamma(x)|, \pm\pi\lfloor x\rfloor)$ for $x < 0$
  ($-\infty \mp i\infty$ at $x = -\infty$), with $\pi\lfloor x\rfloor$ formed
  at $2^{-64}\lfloor x\rfloor$ by `Dekker::scale_double` within $2^{-52.5}$ ULP.
- **Infinite components off the axis ($y > 0$):** For `gamma`,
  $x = +\infty$ gives $(\mathrm{NaN}, \mathrm{NaN})$ (oscillatory phase with
  unbounded modulus), while $x = -\infty$ or $y = +\infty$ gives $(+0, \pm 0)$
  (Stirling decay $e^{-\pi y/2}$ or reflection decay). For `lgamma`,
  $x = +\infty$ gives $(+\infty, \pm\infty)$, $x = -\infty$ with finite $y$
  gives $(-\infty, \mp\infty)$, and $y = +\infty$ with $x < +\infty$ gives
  $(-\infty, \pm\infty)$.

## Partition ($y > 0$)

| Regime | `lgamma` | `gamma` |
|---|---|---|
| $\vert x\vert < 2^{-300}$ and $y < 2^{-300}$ | $-\ln z$ (`logarithm/complex.md`) | $1/z - \gamma$ (`quotient.md`) |
| $0 < y < 2^{-400}$, $\vert z\vert \ge 2^{-300}$ | `slight`: real/pole expansion | `slight`: real/pole expansion |
| fast window ($y \ge 2^{-400}$, $\vert x\vert = 0$ or $\ge 2^{-400}$) | $\vert x\vert < 2^{51}$, $y < 2^{400}$: `exponent` | $\vert x\vert < 64$, $y < 64$: `exponent` + `reduce_sum` / `radians_sum` |
| recurrence component outside $[2^{-500}, 2^{500})$ | `exponent` (`SEPARATE = true`) | `exponent` (`SEPARATE = true`) + `Power::cold_product` |
| beyond fast window | `huge`: scaled `asymptotic` | `fixed`: `FixedPower::exponential` (or `slight` near real axis) |

Near zero ($|x|, y < 2^{-300}$), $\ln\Gamma(z) = -\ln z - \gamma z + O(z^2)$
and $\Gamma(z) = 1/z - \gamma + O(z)$: the omitted $-\gamma z$ and $O(z)$ terms
are below $2^{-299}$ relative to $|\ln z| > 207$ and $|1/z| > 2^{299}$. For
$|x| < 2^{-400}$ with $y \ge 2^{-300}$, replacing $x$ by $0$ moves $\ln\Gamma(x + iy)$
by $|x\psi(iy)| < 2^{-400}(400\ln 2 + 2) < 2^{-390}$ (`slight` / `along = 0`).

## Reflection and fast path

For $x \ge 1/2$, `ComplexGamma::right` (`complex_gamma_series.md`) returns
$\ln\Gamma(z)$ as $(R, I + 2\pi k)$ where $k$ counts downward negative-real
axis crossings of the recurrence product; `gamma` drops $2\pi k$ and `lgamma`
adds $-2\pi k$ using the double word `Tables::PI`.

For $x < 1/2$, with $r = \operatorname{round}(x)$ (exact via `SHIFT` below
$2^{51}$), exact $g = x - r \in [-1/2, 1/2]$, and $(w, w_{l}) = \text{TwoSum}(1, -x)$,
Euler's reflection on the upper half-plane $y > 0$ gives the exact
principal-branch identity (DLMF 5.5.3):

$$
\ln\Gamma(x + iy) = \ln\pi - \overline{\ln\Gamma(1 - x + iy)} - \ln\sin\bigl(\pi(g + iy)\bigr) + i\pi r.
$$

Indeed, both sides are analytic on $y > 0$, agree in exponential up to
$(-1)^{r} = e^{i\pi r}$ since $\sin(\pi(r + g + iy)) = (-1)^{r}\sin(\pi(g + iy))$,
and as $y \to 0^{+}$ on $(-n - 1, -n)$ ($n \ge 0$), $\arg\sin(\pi(g + iy)) \to 0$
when $\sin(\pi g) > 0$ ($r = -n$ even/odd matching $\lfloor x\rfloor = -n - 1$ or
$-n$) and $\to +\pi$ when $\sin(\pi g) < 0$, so the imaginary part approaches
$\pi\lfloor x\rfloor$ in both cases.

On the fast path of `gamma` ($|x|, y < 64$, $y \ge 2^{-400}$), `complex_gamma.py`
certifies over a ball cover of $[1/2, 65] \times [0, 64]$ and the reflection
formula that $|a| = |\operatorname{Re}\ln\Gamma(z)| \le 409.2 < 567 < 700$ and
the unreduced angle satisfies $|b| < 450 < 2^{11}$. Thus `Power::reduce_sum`
keeps $2^m$ normal and `Angle::radians_sum` reduces $b + b_{l}$ within
$2^{-92}$.

## Cold boundary paths

### Near the real axis ($0 < y < 2^{-400}$, $|x| \ge 2^{-300}$, or $|y(|\psi(x)| + 1)| < 2^{-60}$)

At a pole $x = -n$ ($n \ge 0$),
$\Gamma(-n + iy) = \frac{(-1)^{n}}{n!}\bigl(\frac{1}{iy} + \psi(n + 1) + O(y)\bigr)$
and $\ln\Gamma(-n + iy) = -\ln(n!) - \ln y - i\pi(n + \tfrac{1}{2}) + O(y\psi(n + 1))$:
the $O(y)$ terms are below $2^{-380}$ relative. Off the poles, binary64
non-integer $x$ keeps $|x + n| \ge \min(|x|, 2^{-53})$, so
$y^2|\psi'(x)| \le 2^{-800} \cdot 2^{600} = 2^{-200}$, and
$\ln\Gamma(x + iy) = \ln|\Gamma(x)| + i(\theta_{0} + y\psi(x))$ (with
$\theta_{0} = \pi\lfloor x\rfloor$ for $x < 0$ and $0$ for $x > 0$) and
$\Gamma(x + iy) = \Gamma(x)(1 + iy\psi(x))$ hold within $2^{-58}$ relative on
the modulus scale. For finite $\Gamma(x)$, `Scaled::product` holds the product
$(2^{128}y\psi(x))\Gamma(x)$ without exponent rounding, then rounds it once
after scaling by $2^{-128}$.

When $\Gamma(x)$ overflows ($x > 171$), the imaginary component must still
round independently. On this branch $y(1 + \psi(x)) < 2^{-59}$, and the series
for $\psi'$ and $\psi''$ bound both in magnitude by $1$ along the vertical
segment from $x$ to $x + iy$. Taylor's formula gives a real correction of at
most $y^2/2$ to $\ln\Gamma(x)$ and an imaginary correction of at most $y^3/6$
to $y\psi(x)$; together with $\sin\theta = \theta + O(\theta^3)$ and
$\psi(x) > 5$, the relative error of $y\Gamma(x)\psi(x)$ is below $2^{-115}$.

For $171 < x < 320$, let $e$ be the binade of $y$. The scaled slope
$2^{-e}y\psi(x)$ normalizes the two words of `Polygamma::asymptotic` by exact
`TwoSum`, then applies `Dekker::scale_double` ($2^{-e}y$ is exact). The
exponent is the double-word sum of `Gamma::lgamma` and $e\ln 2$, adding less
than $2^{-82}$ of absolute error before exact `TwoSum` normalization. Below
the overflow guard, the normalized high word lies in $(-40, 710)$, and
`Power::reduce_sum` with `Power::product` multiplies the scaled slope into the
exponential's significand before rounding.

In the product error sum of `exponential/complex.md`, $|l| < 3u|h|$, so with
$|t| \le 0.0027113$ the additional pre-rounding error over the exponential is
less than $0.016u$ relative; combining the double-word logarithm, shift,
slope, and Taylor remainder yields less than $2^{-56.8}$ relative before
rounding. The final binary scaling preserves rounding at the overflow midpoint
$\Omega = 2^{1024} - 2^{970}$, and any finite result is normal and within
$0.5 + 2^{-3.8}$ ULP (`quotient.md`), inside the mixed bound since $S$ is at
least the imaginary magnitude. For $x \ge 320$, monotonicity of $\Gamma$ and
$\psi$ with $y \ge 2^{-1074}$ forces overflow, as does an exponent at or above
$710$ since the scaled slope exceeds five.

### Large coordinates and fixed-point gamma

- **Large `lgamma` ($|x|, y \ge 2^{400}$ or $x \le -2^{51}$):** Evaluates
  `ComplexGamma::asymptotic` (`Dekker`) with $2^{-64}$ pre-scaling above
  $2^{960}$ so intermediate products never overflow; $|\mu(w)| < 2^{-403}$ is
  negligible beside $|w|\ln|w| > 2^{408}$.
- **Fixed-point `gamma` (outside $(-64, 64)^2$):** Passes
  $(z - \tfrac{1}{2})\ln z - z + \ln\sqrt{2\pi} + \mu(z)$ (for $x \ge -y$ or
  $y \ge 12$) or its reflection (for $x < -y$ and $y < 12$, at most $1$ base
  with $2$ factors and $9$ additive terms) to `FixedPower::exponential`
  (`complex_power_fixed.md`), within $0.5$ ULP $+ 2^{-4.43}$ ULP($S$) and
  $0.75$ ULP $+ 2^{-4}$ ULP($S$) on subnormal components.

## Error sums and bounds

From `complex_gamma_series.md`, `complex_gamma.py` bounds the exponent error
$\eta = \sqrt{\alpha^2 + \beta^2}$ on $(-64, 64)^2$ by $2^{-57.99}$ (`Fma`) and
$2^{-57.79}$ (`Dekker`). With the rotation error $\delta$ of `complex_power.md`
($0.020626u$ `Fma`, $0.030821u$ `Dekker`), the mixed rounding lemma gives
$0.5$ ULP $+ 1.5(\delta + (1 + \delta)\eta(1 + \eta))/u$ ULP($S$):
$0.5$ ULP $+ 2^{-3.67}$ ULP($S$) (`Fma`) and $0.5$ ULP $+ 2^{-3.31}$ ULP($S$)
(`Dekker`), both below $0.5$ ULP $+ 2^{-3}$ ULP($S$); on a subnormal component
the rotation error multiplies the subnormal component while $1.5\eta/u < 2^{-4}$
gives $0.75$ ULP $+ 2^{-4}$ ULP($S$). For `lgamma`, dividing
the double-word errors by $S = |\ln\Gamma(z)| + |z|(1 + |\ln|z||) + 1$ across
the central, Stirling, and asymptotic regimes gives
$0.5$ ULP $+ 2^{-4.78}$ ULP($S$) (`Fma`) and $0.5$ ULP $+ 2^{-4.45}$ ULP($S$)
(`Dekker`), below $0.5$ ULP $+ 2^{-4}$ ULP($S$).
