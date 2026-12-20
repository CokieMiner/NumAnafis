# Complex beta function: cold fixed-point series and separated scales

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `ComplexGamma::cold_beta` | Finite non-pole $(p, q)$, $\lVert p\rVert_{\infty} \ge \lVert q\rVert_{\infty}$ | Fixed-point evaluation within $0.5 + 2^{-4}\operatorname{ULP}(S)$ ($0.75 + 2^{-4}\operatorname{ULP}(S)$ subnormal) |
| `separated`, `push_ratio` | $e_{p} \ge 200$, $2e_{q} \le e_{p} - 60$ | $\ln(\Gamma(p)/\Gamma(p + q))$ truncated below $2^{-735}$ (Binet) and $2^{-5290}$ (48-term ratio) |
| `push_lgamma` | Finite non-pole $z$ | 106-bit decomposition (pole window, recurrence, Stirling) with every approximation error $< 2^{-97}$ |
| `push_pi_over_sin` | Split $\zeta = g + g_{l} + i(y + y_{l})$ | 106-bit $\ln(\pi/\sin\pi\zeta)$ with error $< 2^{-105}$ (asymptotic error $< 2^{-215}$ for $\vert y\vert \ge 24$) |

This file proves `complex_beta_series.rs` (`ComplexGamma::cold_beta`), called by
`complex_beta.rs` (`complex_beta.md`) on finite non-pole canonicalized operands
$(p, q)$ with $\lVert p\rVert_{\infty} \ge \lVert q\rVert_{\infty}$. Notation
follows `multiplier.md` ($u = 2^{-53}$); `FixedPower` is proved in
`complex_power_fixed.md`, and `complex_beta.py` certifies the constants, series
remainders, and accumulation budget.

## Scale separation

Let $e_{p}$ and $e_{q}$ be the binades of $\lVert p\rVert_{\infty}$ and
$\lVert q\rVert_{\infty}$ ($-2000$ when $q = 0$).

### General cold regime ($e_{p} < 200$ or $2e_{q} > e_{p} - 60$)

`cold_beta` pushes $\ln\Gamma(p)$, $\ln\Gamma(q)$, and $-\ln\Gamma(p + q)$ into
`Builder`. When $p_{\text{re}} + q_{\text{re}}$ or
$p_{\text{im}} + q_{\text{im}}$ overflows binary64, `0.5 * p` and `0.5 * q`
are summed by `TwoSum` and passed with base scale $s = 1$ while `[p, q]` supply
the exact linear factors (subnormal halving perturbs a base above $2^{1023}$
by less than $2^{-2095}$ relative, moving the exponent by less than
$2^{-1070}$).

On this regime either $e_{p} < 200$ (where the $1216$-bit grid of `FixedPower`
resolves $(p + q)\ln(p + q)$ within $2^{200 - 1216} = 2^{-1016}$) or
$|q|^2/(2|p|) \ge 2^{2e_{q} - e_{p} - 2} \ge 2^{-61} \gg 2^{1024 - 1216} = 2^{-192}$.

### Separated regime ($e_{p} \ge 200$ and $2e_{q} \le e_{p} - 60$)

Here $\lVert q\rVert_{\infty}/\lVert p\rVert_{\infty} < 2^{-129}$ and
$|q|^2/(2|p|) < 2^{-58} < 1$. `separated` pushes $\ln\Gamma(q)$ via
`push_lgamma` and expands $\ln(\Gamma(p)/\Gamma(p + q))$ around $p$.

When $p_{\text{re}} \ge 0$ or $|p_{\text{im}}| \ge 2^{-40}|p_{\text{re}}|$
(so $|p_{\text{im}}| > 2^{159} \gg |q|$, keeping the segment $[p, p + q]$
strictly in the upper half-plane away from $(-\infty, 0]$), `push_ratio`
writes, with $r = d/a$,

$$
\ln\frac{\Gamma(a)}{\Gamma(a + d)} = -d\ln a + \frac{1}{2}\ln(1 + r) - a\sum_{k = 2}^{48}\frac{(-1)^{k}}{k(k - 1)}r^{k} - \frac{1}{12a}\sum_{k = 1}^{48}(-1)^{k}r^{k} + O\Bigl(\frac{|r|}{360|a|^3}\Bigr),
$$

pushing $-d\ln a$ as an exact `FixedPower` base and each `Wide` power $r^{k}$
(formed via `Wide::complex_product` and `Wide::complex_reciprocal`, `wide.md`)
at its own exponent down to $2^{-4560}$. Since $|a| \ge 2^{200}$ and
$|r| < \sqrt{2}\thinspace 2^{-129}$, the omitted cubic Binet difference
$|r|/(360|a|^3)$ is below $2^{-735}$. The bounds $|a| < 2^{e_{p} + 1.5}$ and
$|r| < 2^{-e_{p}/2 - 28.5}$ give a decreasing bound on $|a||r|^{49}$ as $e_{p}$
increases, so the remaining main series is below
$|a||r|^{49}/(49 \cdot 48(1 - |r|)) < 2^{-5290}$.

When $p_{\text{re}} < 0$ and $|p_{\text{im}}| < 2^{-40}|p_{\text{re}}|$,
$p_{\text{re}} \le -2^{200}$ is an even integer; Euler's reflection gives

$$
\frac{\Gamma(p)}{\Gamma(p + q)} = (-1)^{r_{q}}\frac{\sin\pi(g_{q} + i(p_{\text{im}} + q_{\text{im}}))}{\sin(i\pi p_{\text{im}})}\cdot\frac{\Gamma(1 - p - q)}{\Gamma(1 - p)},
$$

mapping $1 - p$ into $\operatorname{Re}(1 - p) > 2^{200}$ where `push_ratio` is
free of branch cuts. When $|p_{\text{im}}| < 24$ and
$\max(|g_{q}|, |q_{\text{im}}|) \le 2^{-60}|p_{\text{im}}|$, the sine-ratio
logarithm expands to second order in $\pi(g_{q} + iq_{\text{im}})$ using
106-bit $\sinh\pi|p_{\text{im}}|$ and $\cosh\pi|p_{\text{im}}|$ (remainder
below $2^{-178}$); otherwise two `push_pi_over_sin` calls evaluate it.

## 106-bit log-gamma decomposition

1. **Near a pole ($x \le 1/2$, $|g|, |y| < 2^{-60}$, $1 - r \le 128$):**
   With $x + x_{l} = r + (g + g_{l})$ exact (`split_integer`) and $m = 1 - r \ge 1$,
   $\ln\Gamma(r + \zeta) = i\pi r + \ln(\pi/\sin\pi\zeta) - \ln\Gamma(m) + \psi(m)\zeta - \tfrac{1}{2}\psi'(m)\zeta^2 + O(|\zeta|^3\psi''(m))$,
   with $|\zeta|^3\psi''(m) < 2^{-176}$.
2. **Recurrence ($\max(|x|, |y|) < 128$ outside the pole window):**
   Reflects $x < 1/2$ to $1 - z$ via `push_pi_over_sin`, multiplies linear
   factors $w + k$ in 106-bit `Wide` up to $\operatorname{Re}(w + n) \ge 128$
   (at most $128$ steps, relative error below $2^{-97}$), and calls
   `push_stirling` at $w + n$.
3. **Stirling domain ($\max(|x|, |y|) \ge 128$):**
   - For $x \ge -|y|$ or $|y| \ge 32$, `push_stirling` (`half = -0.5`) pushes
     $(z - \tfrac{1}{2})\ln z - z + \ln\sqrt{2\pi} + \mu(z)$; when $x < -|y|$
     and $|y| \ge 32$, conjugation symmetry and
     $|-\ln(1 - e^{\mp 2\pi i z})| \le e^{-62\pi}/(1 - e^{-62\pi}) < 2^{-280}$
     make direct Stirling exact up to $2^{-280}$ modulo $2\pi i$.
   - For $x < -|y|$ and $|y| < 32$, `push_pi_over_sin` and `push_stirling` on
     $-z$ with `half = +0.5` evaluate $\ln(\pi/\sin\pi z) - \ln((-z)\Gamma(-z))$.
   - `stirling_mu` evaluates $c_{0}/z$, $c_{1}/z^3$, and $c_{2}/z^5$ in `Wide`
     and $c_{3}z^{-7} + \dots + c_{11}z^{-23}$ by Estrin blocks ($|z| \ge 128$
     bounds $|c_{3}z^{-7}| < 2^{-59.7}$, single-word tail error $< 2^{-112}$,
     and Stieltjes $|R_{12}(z)| < 2^{-155}$).
4. **Sine logarithm (`push_pi_over_sin`):**
   - $|g|, |y| < 2^{-60}$: $-\ln\zeta + \tfrac{\pi^2}{6}\zeta^2$ (omitted
     $\tfrac{\pi^4}{180}\zeta^4 < 2^{-238}$).
   - $|y| \ge 24$: $\ln(2\pi) - \pi|y + y_{l}| + i\pi\operatorname{sgn}(y)(g + g_{l} - \tfrac{1}{2})$
     via the exact quarter-turn base $(0, 1)$, omitted $O(e^{-48\pi}) < 2^{-215}$.
   - Otherwise: $\ln\pi - \ln\sin\pi\zeta$ from `sin_cos_pi_wide` (cubic `Wide`
     below $2^{-60}$, degree-15 Taylor around `SINE_TABLE` above, error
     $< 2^{-105}$) and `sinh_cosh_pi_wide` (positive degree-25 Taylor series for
     $y < 1/8$ with zero subtraction cancellation, and degree-9 Taylor around
     `EXP_TABLE` for $1/8 \le y < 32$ where $e^{\pi y} - e^{-\pi y} > 0.8$,
     error $< 2^{-105}$).

## Accumulation count and bound

`Builder` adds every factor and scaled term directly to the two fixed-point
windows. One `push_lgamma` contributes at most seven logarithm factors (three
for reflection, one for recurrence, three for Stirling) and fourteen additive
terms (four for the sine, plus either two constants and eight Laurent words or
eight Stirling words).
The general path calls it three times, giving at most $21$ factors and $42$
terms. The separated path calls it once, adds at most six factors and eight
terms for the sine ratio, then one factor and $4(2 + 3 \cdot 47) = 572$ terms
from `push_ratio`. This gives at most $14$ factors and $594$ terms, within the
budgets of $24$ and $600$ respectively in `complex_power_fixed.md`. The scaled
terms are below $2^{1024}$ in magnitude per component: the unscaled terms are
finite words, while the scaled Laurent, sine and Stirling corrections and
the ratios beyond $-d\ln a$ have magnitude less than one.

Every approximation error above is below $2^{-97}$. Together with the
fixed-point bound of $0.5$ ULP $+ 2^{-4}$ ULP($S$) ($0.75$ ULP $+ 2^{-4}$ ULP($S$)
for subnormal components), this stays inside the global bound of
`complex_beta.md`.
