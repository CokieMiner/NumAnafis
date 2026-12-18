# Saddle-Radius Cauchy integration for complex zeta derivatives

Internal Cauchy integrator for $\zeta^{(n)}(x + iy)$ on
$-270 < x < 23.5 + 0.7n$, $0 < y \le 2^{28}$, $1 \le n \le 600$, together with
the shared saddle-radius selector and four-gate validator used by the fast
binary64 and binary32 Cauchy stages.

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `ComplexZetaDeriv::cauchy` | $-270 < x < 23.5 + 0.7n$, $0 < y \le 2^{28}$, $1 \le n \le 600$ | $\le 0.5 + 2^{-3}\text{ ULP} + 2^{-4}\text{ ULP}(M)$ when all four gates pass; `(NaN, NaN)` otherwise |
| `ComplexZetaDeriv::saddle_radius_and_nodes` | finite $x$, $y > 0$, $1 \le n \le 600$ | radius $R$ with $\vert R - \vert z - 1\vert\vert \ge 0.75$, node count $M$, and pole-subtraction flag $d_{1} \le 2R$ |
| `ComplexZetaDeriv::cauchy_gates_pass` | precision-tier `CauchyGate` and node-magnitude `CauchyGateState` | returns `true` only when saddle, pole, node-remainder, and alias gates all hold with $4$-bit margin |

Here $M_{\text{exact}} = \max(\lvert\operatorname{Re}\zeta^{(n)}(z)\rvert, \lvert\operatorname{Im}\zeta^{(n)}(z)\rvert)$
(written $M$ in the ULP bound) and $S$ denotes the computed component maximum
used in the acceptance gates.

## Cauchy integral and pole handling

Let $d_{1} = |z - 1|$ and choose radius $R > 0$ so that $|R - d_{1}| \ge 0.75$.
For every $n \ge 1$, the constant $1$ has zero $n$-th derivative, so evaluating
$\tilde\zeta(w) = \zeta(w) - 1$ avoids constant-$1$ cancellation on
$\operatorname{Re} w > 2$.

Define $h(w) = \tilde\zeta(w) - (w - 1)^{-1}$ when $d_{1} \le 2R$ (so the pole
never lies on the $2R$ circle in the non-subtracted case), and
$h(w) = \tilde\zeta(w)$ when $d_{1} > 2R$. When $d_{1} \le 2R$, $h$ is entire
and $\zeta^{(n)}(z) = h^{(n)}(z) + (-1)^{n}n!/(z - 1)^{n + 1}$; when
$d_{1} > 2R$, $h$ is holomorphic on $|w - z| < 2R$ and $\zeta^{(n)}(z) = h^{(n)}(z)$.

## Saddle radius and aliasing bound

The trapezoidal rule with $N_{\text{nodes}}$ equispaced nodes
$w_{k} = z + R e^{2\pi i k/N_{\text{nodes}}}$ (denoted $M$ in the formulas
below) satisfies

$$
\frac{n!}{M R^{n}}\sum_{k = 0}^{M - 1} h(w_{k}) e^{-2\pi i k n / M}
= h^{(n)}(z) + \sum_{q = 1}^{\infty}\frac{n!}{(n + qM)!}h^{(n + qM)}(z) R^{qM}.
$$

The radius $R_{\text{lhp}}$ is chosen by 28 steps of monotone bisection on

$$
R\ln\max\left(1.8, \frac{\operatorname{hypot}(\max(0, 1 - x + R), y)}{2\pi}\right) = n,
$$

taking $R = \min(x - 1/2, n/\ln 2)$ whenever $x > 1$ and
$R_{\text{lhp}} < x - 1/2$, then nudging so $|R - d_{1}| \ge 0.75$.

Cauchy's estimate on $|w - z| = 2R$ bounds each alias term by
$(n!/R^{n})\sup_{2R}\lvert h\rvert \cdot 2^{-(n + qM)}$, so the alias sum is at
most $(n!/R^{n})\sup_{2R}\lvert h\rvert \cdot 2^{-(n + M)}/(1 - 2^{-M})$.

### Dirichlet branch ($x - 2R \ge 2$)

Here $d_{1} \ge 2R + 1 > 2R$, so $h = \tilde\zeta$ on both circles. For
$\operatorname{Re} w \ge 2$, integral comparison from $k = 2$ gives
$\sup_{2R}|h| \le \sum_{k \ge 2} k^{-(x - 2R)} \le 3 \cdot 2^{-(x - 2R)}$,
while $w = z - R$ gives
$\sup_{R}|h| \ge 2^{-(x - R)}(1 - (2/3)^{x - R}/(1 - 2^{-(x - R)})) \ge 0.4 \cdot 2^{-(x - R)}$
(`complex_zeta_deriv.py`).

Hence $\sup_{2R}|h|/\sup_{R}|h| \le 8 \cdot 2^{R}$. With
$M = \max(\lceil R + 90\rceil - n, n + 48, 64)$ (so $n + M \ge R + 90$), the
alias sum is at most $8 \cdot 2^{-90}/(1 - 2^{-64}) \le 2^{-86}$ of
$(n!/R^{n})\sup_{R}|h|$. Because $R/M \le 0.35$, the node nearest angle $\pi$
has real part $\le x - R + 0.03$, giving $\sup_{R}|h| \le 8\max_{k}|h(w_{k})|$
and alias error $\le 2^{-83}$ of the node-maximum saddle scale.

### General branch: unified circle majorant

Let $H(w) = \zeta(w) - 1 - (w - 1)^{-1}$ (entire), $W = |z| + 2R$,
$D = d_{1} + 2R$, and $A_{\max} = 1 - x + 2R$. Every $w = \sigma + it$ on
$|w - z| = 2R$ satisfies $|w| \le W$, $|1 - w| \le D$, and
$1 - \sigma \le A_{\max}$.

- **Right half-plane ($\sigma \ge 0$):** Euler–Maclaurin with $N = 1, M = 1$
  (DLMF 25.2.9, valid on $\operatorname{Re} w > -1$) gives
  $H(w) = -1/2 + w/12 - \tfrac{1}{2}w(w + 1)\int_{1}^{\infty}B_{2}(\lbrace u\rbrace)u^{-(w + 2)}\thinspace du$.
  Since $|B_{2}(\lbrace u\rbrace)| \le 1/6$ and $\int_{1}^{\infty}u^{-(\sigma + 2)}\thinspace du = (\sigma + 1)^{-1} \le 1$,

  $$
  |H(w)| \le \frac{1}{2} + \frac{W}{6} + \frac{W^{2}}{12} \le \frac{(W + 2)^{2}}{8}
  \qquad (\sigma \ge 0).
  $$

- **Left half-plane ($\sigma \le 0$, reached only when $x < 2R$):** Write
  $a = 1 - \sigma \in [1, A_{\max}]$, so $\sqrt{a^{2} + t^{2}} = |1 - w| \le D$.
  The Weierstrass product (DLMF 5.5.3) and integral comparison give
  $\sum_{k \ge 0}\ln(1 + t^{2}/(a + k)^{2}) \ge \pi|t| - a\ln(1 + t^{2}/a^{2}) - 2|t|\arctan(a/|t|)$.
  Combined with the certified Stirling bound
  $\ln\Gamma(a) \le (a - 1/2)\ln a - a + \tfrac{1}{2}\ln(2\pi) + 1$ ($a \ge 1$,
  `complex_zeta_deriv.py`), the $e^{-\pi|t|/2}$ decay cancels
  $|\sin(\pi w/2)| \le e^{\pi|t|/2}$ and $|t|\arctan(a/|t|) \le a$ cancels $-a$:

  $$
  \ln|\chi(w)| \le 2.62 + a\left(\ln\sqrt{a^{2} + t^{2}} - \ln(2\pi) - 1\right)
  - \tfrac{1}{2}\ln a + |t|\arctan\frac{a}{|t|}
  \le 2.62 + A_{\max}\max\left(0, \ln\frac{D}{2\pi}\right).
  $$

  For $|w| \ge 1$, $u = 1 - w$ has $\operatorname{Re} u = a \ge 1$ and
  $|u - 1| = |w| \ge 1$; DLMF 25.2.9 ($N = 1, M = 0$) yields
  $|\zeta(u)| = |1/2 + (u - 1)^{-1} - u\int_{1}^{\infty}(\lbrace v\rbrace - 1/2)v^{-(u + 1)}\thinspace dv| \le (D + 3)/2$,
  so $|H(w)| \le |\chi(w)|(D + 3)/2 + 2$. For $|w| \le 1$, ball arithmetic
  (`complex_zeta_deriv.py`) certifies $|H(w)| \le 22 < e^{2.62}\cdot(3/2) + 2$,
  so the same bound holds for all $\sigma \le 0$.

Combining the two half-planes (taking the $\sigma \le 0$ bound only when
$x < 2R$) bounds $\sup_{2R}|H|$; in the non-subtracted case ($d_{1} > 2R$),
adding $1/(d_{1} - 2R)$ bounds $\sup_{2R}|h|$ by $U_{2}$. The alias gate uses
$U_{2}$ with node count
$M = \max(\lceil R(L_{2} + 2.2)/\ln 2 + 85\rceil - n, n + 56)$.

## Acceptance gates

The integrator tracks $H_{\max} = \max_{k}|h(w_{k})|$ and, on reflected nodes
($\operatorname{Re} w_{k} < 1/2$), $C_{\max} = \max_{k}|\chi(w_{k})|$ ($1$ if
none reflected). With $U_{\max} = d_{1} + R + 12$ (cold) or $d_{1} + R + 24$
(fast) for the shift in $\chi$, and $4$ bits of slack added to every binary64
$\log_{2}$ left-hand side, `cauchy_gates_pass` requires all four gates:

| Gate | Condition | Controls |
|---|---|---|
| Saddle conditioning | $\log_{2}(n!/R^{n}) + \log_{2}H_{\max} \le \log_{2}S + 16$ | node rounding ($\le 2^{-100}$) and Dirichlet alias ($2^{-83}$ of saddle scale) |
| Pole magnitude (subtracted case) | $\log_{2}\vert\text{pole}\vert \le \log_{2}S + 16$ | pole rounding $\le 2^{-90}\vert\text{pole}\vert$ |
| Node remainder | $\log_{2}(n!/R^{n}) + \log_{2}\delta_{\text{node}} \le \log_{2}S - 62$, $\delta_{\text{node}} = 2^{-84}C_{\max} + (H_{\max} + 3)(U_{\max}2^{-95} + 2^{-90})$ | EM remainder $2^{-84}$, Newton-refined $\chi$-phase argument error, and $\vert\zeta(w_{k})\vert \le H_{\max} + 3$ (from $\vert w_{k} - 1\vert \ge 3/4$) |
| Alias (general branch) | $\log_{2}((n!/R^{n})U_{2}) - (n + M) + 1 \le \log_{2}S - 62$ | alias sum via unified $2R$-circle majorant $U_{2}$ |

In the fast double-word stage (`complex_zeta_deriv_fast.md`), the arithmetic
floor term uses $2^{-89}$ (covering the $12$-term Stirling $\ln\Gamma$
remainder $\le 2^{-90.53}$ at $|u| \ge 24$, `complex_zeta_deriv.py`) instead
of $2^{-90}$. Failure of any gate returns `(NaN, NaN)` (cold) or `None` (fast).

## Double-word node accuracy

Every root of unity $e^{2\pi i k/M}$ and rotation $e^{-2\pi i (kn \bmod M)/M}$
is computed from double-word `Dekker::double_divide(2k, M, 1/M)` via
`ComplexZetaDeriv::unit_half_turn_wide` ($< 2^{-104}$), and each node
$(w_{x}, w_{y})$ is passed in full double words to `zeta_minus_one_wide`:

| Sub-domain of $w = w_{x} + iw_{y}$ ($w_{y} \ge 0$) | Method | Certified accuracy |
|---|---|---|
| $w_{x} \ge 24$ | Direct Dirichlet ($K \in \lbrace 4, 8, 16, 26 \rbrace$, `unit_phase_wide`) | $< 2^{-88}\vert\tilde\zeta(w)\vert$ |
| $1/2 \le w_{x} < 24$, $w_{y} \le 256$ | Double-word Euler–Maclaurin (DLMF 25.2.9, 5 tiers up to $N = 160, M = 24$) | $< 2^{-84}$ (`complex_zeta_deriv.py`) |
| $14 \le w_{x} < 24$, $w_{y} > 256$ | Direct `FixedPower` Dirichlet ($K \in \lbrace 45, 104, 190 \rbrace$) | $< 2^{-88}\vert\tilde\zeta(w)\vert$ |
| $1/2 \le w_{x} < 14$, $w_{y} > 256$ | `ComplexZetaDeriv::value_minus_one_wide` (`complex_zeta_deriv_rs.md`) | $< 2^{-90}\vert\tilde\zeta(w)\vert$ |
| $w_{x} < 1/2$ | Reflection $\tilde\zeta(w) = \chi(w)\overline{1 + \tilde\zeta(1 - \bar w)} - 1$ (DLMF 25.4.2) | $< 2^{-84}\vert\zeta(w)\vert$ plus $\chi$-phase term bounded in $\delta_{\text{node}}$ |

In `chi_wide_any`, $w_{y} \ge 24$ delegates to `ComplexZetaDeriv::h_minus`
($e^{-\pi w_{y}} < 2^{-108.7}$). For $w_{y} < 24$, $1 - w$ is shifted upward
by $0 \le s \le 12$ so $\operatorname{Re} u \ge 12.5$, using
`ComplexZetaDeriv::gamma_correction_dw`, `complex_ln_dw_wide`, `exp_wide`,
`unit_half_turn_wide`, and 12-term Taylor $\sinh(\pi w_{y}/2)$ for
$w_{y} < 0.25$. One Newton rotation refines `complex_ln_dw_wide` to $> 99$
bits, bounding the $\chi$-phase error by $U_{\max}2^{-95}$ inside $\delta_{\text{node}}$.

## Error budget

| Error source | Bound | Control |
|---|---|---|
| Node values $h(w_{k})$ (EM remainder and $\chi$ phase) | $\le 2^{-62}S$ | Node remainder gate |
| Node rounding (roots, rotations, accumulation) | $\le 2^{-84}S$ | Saddle conditioning gate |
| Aliasing, Dirichlet branch | $\le 2^{-67}S$ | Dirichlet proof + Saddle gate |
| Aliasing, general branch | $\le 2^{-62}S$ | Alias gate via $U_{2}$ |
| Pole term rounding | $\le 2^{-74}S$ | Pole magnitude gate |

Combining the gated terms leaves total pre-rounding error $\le 2^{-61}S$, more
than a factor of $64$ below the mixed allowance, proving
$\le 0.5 + 2^{-3}\text{ ULP} + 2^{-4}\text{ ULP}(M)$.
