# Steep-angle overflow sign tests for high-order complex polygamma

This file proves `complex_polygamma_steep.rs`, the steep-angle sign-test
cascade ($-1/2 \le x < y/1024$, $y^{2} > 65536s$, $s = n + 1 \ge 32769$,
one-sided) invoked by `complex_polygamma_overflow.rs`
(`complex_polygamma_overflow.md`). Constants and remainder inequalities are
certified in `complex_polygamma_higher.py`.

| Test | Domain | Guarantee |
|---|---|---|
| `steep_em` (32 / 160 terms) | $y \ge 3s/16$ | Exact signed overflow when sign test clears `WEDGE_MARGIN` / `2^-74` |
| `steep_geometric` | $y < 3s/16$ | Exact signed overflow when scaled test clears $7/L + \text{margin}$ |
| `steep_differences` (order 16) | $y < 3s/16$, $\vert 1 - q\vert L \ge 20$ | Exact signed overflow when test clears $C r^{15}/\vert 1 - q\vert^{16}$ + arithmetic |
| `resonant_hurwitz` | $y < 3s/16$, $L > 3072$, $\max(x/L, \vert\delta\vert L) \le 64$ | Exact signed overflow via demodulated 12-point Gauss–Legendre quadrature |
| `steep_expm1` | $\vert z\vert 2^{-k} < 1/4$ | 20-term Taylor + $k$ squarings $v \leftarrow v(2 + v)$ in `[Wide; 2]` |

Write $F(t) = (z/(z + t))^{s}$, $b = e^{-is\arg z}$ ($|b - \hat b| < 2^{-90}$
from `wedge_phase` in `complex_polygamma_overflow.md`), $L = y/\sqrt{s}$,
$r = 1/L < 1/255$, $a = s/z = \alpha - i\beta$,
$\delta = \beta - 2\pi\operatorname{round}(\beta/(2\pi))$, and $q = e^{-a}$.

## Euler–Maclaurin (`steep_em`, $y \ge 3s/16$)

`steep_em` evaluates $b(z/n)E_{m}(n, z)$ with $p = (s + 2m + 2)/y$. The
Euler–Maclaurin remainder is bounded by

$$
8\left(\frac{s + 2m + 2}{\tau_{l}y}\right)^{2m + 2}, \qquad
\tau_{l} \le 2\pi(1 - 250u),
$$

where $\tau_{l}$ absorbs rounding in $s$, the ratio, and `Wide::power`. The
first pass uses $m = 32$ and `WEDGE_MARGIN`.

When a coordinate stays unresolved, the retry uses $m = 160$ with
$(p/(2\pi))^{2} < 0.74$. Replacing $2(-1)^{j - 1}\zeta(2j)$ by $2(-1)^{j - 1}$
for $j > 32$ incurs below $2^{-76}$ via $\zeta(2j) - 1 \le \zeta(66) - 1$.
Products and low words cost below $(160\cdot 256/(1 - 0.74) + 160^{2}\cdot 64)u^{2}$,
and the phase error contributes below $3.5\cdot 2^{-90}$, keeping total
arithmetic error below $2^{-75}$ per component (tested against `TIGHT_EM_MARGIN`
$= 2^{-74}$ plus any Fourier correction allowance). Unresolved coordinates fall
back to the direct-sum retry in `complex_polygamma_overflow.md`.

## First-order geometric test (`steep_geometric`, $y < 3s/16$)

With $\Delta_{q}F(k) = F(k) - qF(k - 1)$,

$$
(1 - q)^{2}\sum_{k = 0}^{\infty}F(k)
 = (1 - q) + \Delta_{q}F(1) + \sum_{k = 2}^{\infty}\Delta_{q}^{2}F(k).
$$

Writing $\Delta_{q}^{2}F(k)$ as an integral of $(D + a)^{2}F(t)$ against the
unit triangle kernel times $e^{-a(k - t)}$ (modulus $\le e^{r^{2}}$ for
$x \ge -1/2$) and applying the zeroth and second Gaussian moments bounds the
error in $b(1 - \bar q)$ (scaled by $|1 - q|^{2} < 5$) by $6.01r$. Testing
against $7r$ plus `WEDGE_MARGIN` leaves at least $r/2 > 2^{-31}$ before
dividing by $|1 - q|^{2}$.

## Sixteenth-order difference expansion (`steep_differences`, $|1 - q|L \ge 20$)

Iterating the backward difference identity to order 16 yields

$$
\sum_{k = 0}^{\infty}F(k)
 = \frac{1}{1 - q}\left(1 + \sum_{j = 1}^{15}\left(\frac{q}{1 - q}\right)^{j}\Delta_{1}^{j}\eta(j)\right)
 + \frac{1}{(1 - q)^{16}}\sum_{k = 16}^{\infty}\Delta_{q}^{16}F(k),
$$

where $F(t) = q^{t}(1 + \eta(t))$ and
$\eta(t) = \exp\bigl(\sum_{\ell \ge 2}(-1)^{\ell}\tfrac{s}{\ell z^{\ell}}t^{\ell}\bigr) - 1 = \sum_{d = 2}^{18}c_{d}t^{d} + \rho(t)$.
By $\Delta_{1}^{j}(t^{d})\vert_{t = j} = j!S(d, j)$ (exact integer pairs below
$2^{60}$), the polynomial part evaluates cancellation-free in `[Wide; 2]` from
the recurrence $d c_{d} = \sum_{\ell = 2}^{d}(-1)^{\ell}(s/z^{\ell})c_{d - \ell}$
and Horner's rule in $w = q/(1 - q)$.

### Cancellation-free $d = 1 - q$

Reducing $\beta$ modulo $2\pi$ via `TWO_PI_TRIPLE` keeps the reduced exponent
error below $128u^{2}(1 + |\beta|)$ (with $|\delta| \le \pi + 2^{-25}$). For
$|\alpha| \le 1$, `steep_expm1` evaluates $e^{(-\alpha + i\delta)/16} - 1$ with
20 Taylor terms and four doubling steps $v \leftarrow v(2 + v)$, bounding the
error in $q$ and $d$ by $e_{q} = 256u^{2}(1 + |\beta|) + 2^{-91}$. For
$|\alpha| > 1$, $|d| > 0.63$ and `FixedPower::exponential_wide` suffices.

### Remainder and arithmetic bounds

- **Integral tail:** For $G(t) = e^{at}F(t) = e^{H(t)}$,
  $\Delta_{q}^{16}F(k) = \int_{k - 16}^{k}M_{16}(k - t)e^{-a(k - t)}F(t)Y_{16}(H', \dots, H^{(16)})\thinspace dt$
  with cardinal B-spline $M_{16}$ ($\sum_{k \ge 16}M_{16}(k - t) \le 1$) and
  $|e^{-a(k - t)}| \le e^{8r^{2}}$. Using $|H'(t)| \le r^{2}t$,
  $|H^{(j)}(t)| \le (j - 1)!r^{j}s^{1 - j/2}$ ($j \ge 2$), and Beta moments at
  $s = 32769$ bounds the integral term; Cauchy on $|t| = L$ gives
  $|c_{d}| \le r^{d}$ and consecutive ratio $\le 20jr/(20 - j)$ for $d \ge 19$.
  Together, `complex_polygamma_higher.py` certifies truncation error below
  $C\thinspace r^{15}/|1 - q|^{16}$ with $C = 2^{31}$ ($L > 3072$) and
  $C = 2^{44}$ ($L \le 3072$).
- **Arithmetic margin:** For $|\alpha| \le 1$, the derivative with respect to
  $q$ is bounded by $2/|1 - q|^{2}$, so $4e_{q}/|1 - q|^{2}$ plus
  $2^{-76}/|1 - q|$ covers coefficient recurrence, Horner evaluation, and
  `wedge_phase`. For $|\alpha| > 1$, $2^{-40}/|1 - q|$ covers the fixed-point
  exponential and arithmetic.
- **Overlap with `resonant_hurwitz`:** Whenever $L > 3072$ and
  $\max(x/L, |\delta|L) > 64$, either $\alpha > 1/4$ ($|1 - q|L > 450$),
  $x/L > 64$ ($|1 - q|L > 56$), or $|\delta|L > 64$ ($|1 - q|L > 35$), all
  above $|1 - q|L \ge 20$.

## Near-resonant quadrature (`resonant_hurwitz`, $L > 3072$, $\max(x/L, |\delta|L) \le 64$)

Removing the nearest harmonic $m = \operatorname{round}(sy/(2\pi|z|^{2}))$
leaves the slowly varying function $G(v) = (z/(z + Lv))^{s}e^{-2\pi imLv}$,
integrated over $[0, 16]$ on 512 panels (variation $\le 16$) or 1024 panels
(variation $\le 64$) with 12-point symmetric Gauss–Legendre quadrature
(`POLYGAMMA_HIGHER_GAUSS12`).

### Endpoint correction and quadrature truncation

- Applying Euler–Maclaurin through $B_{8}$ to $F(t) = G(t/L)$ at
  $N = \lceil 16L\rceil$ gives zero-endpoint terms
  $-c_{1}/12 + c_{3}/120 - c_{5}/252$ (`steep_coefficients`).
- On disks of radius $1/4$ (or $1/8$) centered on $[0, N/L]$, $|G| < e^{14}$,
  so Cauchy's bound gives $< 2^{-32}(2048/L)^{7}$ for the $B_{8}$ remainder,
  $< 2^{-120}$ for the tail beyond $N$ (where $|F(N)| < e^{-126}$), and
  $< 32Le^{14}(1/16)^{24}/(1 - 1/16)$ for degree-23 Gauss–Legendre quadrature.

### Slope refinement, node arithmetic, and final margin

- Refining $\operatorname{Im} F'(0) = (s - 2\pi my)/y - (x/y)\operatorname{Re}(s/z)$
  via exact two-word $my$ and `TWO_PI_TRIPLE` (error $< 2^{-155}$) keeps the
  slope error $|\epsilon| \le 8u^{2}(1 + |\beta|)$.
- At each node $t$, $tF'(0) + s\sum_{j = 2}^{32}(-t/z)^{j}/j$ stays within
  $2^{-62}$ ($|t/z| < 16.001/\sqrt{s}$), and `steep_expm1` with 13 doublings
  keeps the scaled argument below $1/4$ in modulus.
- Using $|G(v)| \le e^{-v^{2}/3}$ for $v \ge 1/32$ and endpoint sensitivity
  $< 1$ bounds slope perturbation by $L^{2}(1 + |\beta|)2^{-101}$; node and
  weight arithmetic fit in $L2^{-69}$; rotation error fits in $2^{-89}|\hat S|$;
  and $2^{-119}$ covers omitted endpoint/tail terms and sign-test rounding.
