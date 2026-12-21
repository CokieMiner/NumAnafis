# Complex merged functional-equation jets

Internal left and right half-plane `Wide` jet evaluators for
$\zeta^{(n)}(x + iy)$ ($y > 0$, $1 \le n \le 600$) and shared `[Wide; 2]`
Taylor-jet primitives reused by `ComplexZetaDeriv::rs_eval`.

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `ComplexZetaDeriv::lhp_jet` | $x < -1/2$, $y > 0$, $1 \le n \le 600$ | `Some` within $0.5 + 2^{-3}\text{ ULP} + 2^{-4}\text{ ULP}(M)$ (or certified overflow), or `None` when augmented envelope exceeds result by $> 2^{26}$ or outside EM/Dirichlet regime |
| `ComplexZetaDeriv::rhp_jet` | $x \ge -1/2$, $0 < y \le 256$, $1 \le n \le 35$ | `Some` within $0.5 + 2^{-3}\text{ ULP} + 2^{-4}\text{ ULP}(M)$, or `None` when augmented envelope exceeds result by $> 2^{26}$ |
| `ComplexZetaDeriv::stirling_log_jet` | $w = w_{\text{re}} + iw_{\text{im}}$, $w_{\text{re}} > -6$, $1 \le n \le 600$ | $l_{1} = \ln(2\pi) + \Delta - i\pi/2 - \psi(w)$ with $\delta_{1} \le 2^{-92}$; $l_{k} = \zeta(k, w)/k$ ($k \ge 2$) with $\delta_{k} \le 2^{-93}S_{k}$ |
| `ComplexZetaDeriv::exp_jet` | $l_{1\dots n}$ with certified errors $\delta_{1\dots n}$, exact step $s = 2^{-\text{shift}}$ | $f_{k} = [t^{k}]\exp(\sum_{j} l_{j}(st)^{j})$ and Euclidean envelope $g_{k}$ built from $\vert l_{j}\vert + \delta_{j}$ |
| `ComplexZetaDeriv::convolve` | jets $(f, g)$ and $z$ of degree $n \le 600$ with per-order envelopes $\operatorname{Zav_{k}} \ge \vert z_{k}\vert$ | $\sum_{j = 0}^{n} f_{j} z_{n - j}$ and running bound $\sum_{j = 0}^{n} g_{j}(\vert z_{n - j}\vert + 2^{-88}\operatorname{Zav_{n - j}})$ |

Here $S_{k}$ is the sum of component magnitudes of all terms forming $l_{k}$
(asymptotic terms at $u_{k}$ plus shift-back terms), so $S_{k} \ge |l_{k}|$ and
$\delta_{k} \le 2^{-93}S_{k}$ survives internal cancellation in $l_{k}$.

## Merged complex-exponential reflection

From $\zeta(z) = \chi(z)\zeta(1 - z)$ (DLMF 25.4.2), writing
$\sin(\pi z/2) = \frac{i}{2}(e^{-i\pi z/2} - e^{i\pi z/2})$ decomposes
$\chi(z) = H_{-}(z) - H_{+}(z)$, where

$$
H_{\mp}(z) = i(2\pi)^{z - 1} e^{\mp i\pi z/2}\Gamma(1 - z),
\qquad \frac{H_{+}(z)}{H_{-}(z)} = e^{i\pi z} = e^{-\pi y}(\cos(\pi x) + i\sin(\pi x)).
$$

Because $H_{-}(z)$ has no zeros or poles on $\operatorname{Re} z < 1/2$,
factoring $H_{-}(z)$ eliminates $0/0$ cancellation near negative even integers:

$$
\zeta(z + s\tau) = H_{-}(z)\left[\frac{H_{-}(z + s\tau)}{H_{-}(z)}\zeta(1 - z - s\tau)
- e^{i\pi z}\frac{H_{+}(z + s\tau)}{H_{+}(z)}\zeta(1 - z - s\tau)\right].
$$

For $y \ge 24$, $|e^{i\pi z}| = e^{-\pi y} \le e^{-24\pi} < 2^{-108.7}$
(`complex_zeta_deriv.py`), so the $H_{+}$ branch is omitted.

## Stirling log-derivative jet and exponential recurrence

Let $w = 1 - z = (1 - x) - iy$. Expanding $\ln H_{\mp}(z + \varepsilon) - \ln H_{\mp}(z)$
gives

$$
l_{1}^{-} = \ln(2\pi) - i\frac{\pi}{2} - \psi(w), \qquad
l_{1}^{+} = l_{1}^{-} + i\pi, \qquad
l_{k}^{\mp} = \frac{(-1)^{k}\psi^{(k - 1)}(w)}{k!} = \frac{\zeta(k, w)}{k} \quad (k \ge 2).
$$

For $l_{1}$, `stirling_log_jet` shifts $w$ to $u = w + m$ with $|u| \ge 28$
and $\operatorname{Re} u \ge 1$. Evaluating $\psi(u)$ by the 12-term Bernoulli
series (DLMF 5.11.10 remainder $\le 2^{-96.2}$, `complex_zeta_deriv.py`) with
102-bit `complex_ln_dw_wide` (one Newton rotation refining `Bearing::extended`)
and adding $\sum_{j = 0}^{m - 1}(w + j)^{-1}$ back leaves $\delta_{1} \le 2^{-92}$.

For $2 \le k \le n$, `stirling_hurwitz_jet_wide` shifts $w$ once to
$u_{n} = w + m_{n}$ with $|u_{n}| \ge n + 48 \ge k + 48$ and
$\operatorname{Re} u_{n} \ge 1$, evaluates the 24-term Hurwitz expansion
(with $2^{-105}$ early termination),

$$
\frac{\zeta(k, u_{k})}{k} = \frac{u_{k}^{1 - k}}{k(k - 1)} + \frac{u_{k}^{-k}}{2k}
+ \sum_{m = 1}^{24}\frac{B_{2m}}{(2m)!}\frac{\Gamma(k + 2m - 1)}{k\Gamma(k)}u_{k}^{1 - k - 2m}
+ R_{k}(u_{k}),
$$

and adds $\sum_{j = 0}^{m_{k} - 1}(w + j)^{-k}/k$ back incrementally.
Differentiating the digamma remainder integral with $M = 24$ and
$|u_{k}| \ge k + 48$ gives (`zeta_deriv.py`)

$$
\frac{\vert R_{k}(u_{k})\vert}{\vert u_{k}\vert^{1 - k}/(k(k - 1))}
\le 5(k - 1)\left(\frac{k + 47}{2\pi\vert u_{k}\vert}\right)^{48}
\le \frac{2396}{(2\pi)^{48}} < 2^{-116},
$$

so together with `[Wide; 2]` shift-back rounding ($\le 600 \cdot 2^{-104}$),
every order $2 \le k \le 600$ satisfies $\delta_{k} \le 2^{-93}S_{k}$.

Choosing $s = 2^{-\text{shift}}$ with
$\text{shift} = \operatorname{exponent}(|l_{1}^{-}| + \pi/2) + 1$ keeps
$|s l_{1}^{\mp}| \le 1$. `exp_jet` computes $f_{0} = g_{0} = 1$ and

$$
f_{k} = \frac{1}{k}\sum_{j = 1}^{k}(j s^{j} l_{j}) f_{k - j}, \qquad
g_{k} = \frac{1}{k}\sum_{j = 1}^{k}\bigl(\operatorname{hypot}(j s^{j} l_{j}) + j s^{j}\delta_{j}\bigr) g_{k - j},
$$

so $g_{k}$ bounds both propagated log-jet error and `Wide` rounding error
($C_{n} u_{\text{wide}} g_{k}$, $u_{\text{wide}} < 2^{-102}$). Convolving with
$z_{k} = (-s)^{k}\zeta^{(k)}(1 - z)/k!$ propagates the augmented envelope
$G_{n} = \sum_{j = 0}^{n} g_{j}(|z_{n - j}| + 2^{-88}\operatorname{Zav_{n - j}})$
(plus $e^{-\pi y}G_{n}^{+}$ for $y < 24$).

## Scaled $\zeta(w - s\tau)$ jet

`fill_complex_zeta_jet` fills both $z_{k}$ and its per-order term-magnitude
envelope $\operatorname{Zav_{k}}$ (sum of $|\text{term}|$ over all additions
into $z_{k}$) across two regimes:

- **Direct Dirichlet ($w_{\text{re}} \ge 24.5 + 0.7n$, $1 \le n \le 600$, all finite $y$):**
  Summing $2 \le m \le 16$ ($K = 17$) leaves tail $\le 2^{-74.3}\operatorname{Zav_{k}}$
  for every $k \le n$ (`complex_zeta_deriv.py`). For $w_{\text{re}} > 2^{20}$
  the prefix loop exits immediately: every omitted coefficient is at most
  $16 \cdot 2^{-2^{20}} < 2^{-1048571}$ (contributing $< 2^{-1047968}$ in the
  convolution, over $10^{6}$ bits below $2^{-62}S$), and restricting the Dekker
  product $-w_{\text{re}}\ln m$ to $w_{\text{re}} \le 2^{20}$ avoids splitter
  overflow.
- **Five-tier Euler–Maclaurin ($y \le 256$, $1 \le n \le 35$):**
  Using $(N, M) \in \lbrace (28, 24), (40, 26), (60, 28), (96, 30), (160, 32) \rbrace$,
  `complex_zeta_deriv.py` certifies $\delta_{k}^{z} \le 2^{-88}\operatorname{Zav_{k}}$
  (worst arc-majorant value $2^{-97.6}$ at $(160, 32)$) over
  $\operatorname{Re} w \in [1.5, 330]$ (`lhp_jet`) and $[-0.5, 48]$ (`rhp_jet`),
  using $\rho_{k} = \max(1/2, 0.9k/\ln N)$ and the cosine sharpening of
  $\sum_{j}\ln|u + j|$. For $n > 35$ or $y > 256$ outside the Dirichlet regime,
  `lhp_jet` returns `None` immediately and delegates to Cauchy.

## Acceptance gates and overflow classification

- **`rhp_jet` ($x \ge -1/2$, $0 < y \le 256$, $1 \le n \le 35$):** Evaluates
  `fill_complex_zeta_jet` at $s = 1/4$ and restores $(-1)^{n} n! 4^{n}$ with
  conjugated imaginary part. Accepting only when
  $\operatorname{exponent}(E_{n}^{\text{aug}}) \le \operatorname{exponent}(|z_{n}|) + 26$
  ($26 = 88 - 62$) keeps pre-rounding error $\le 2^{-62}S$ ($> 64\times$ below
  the mixed allowance), delegating strongly cancelling operands to
  `ComplexZetaDeriv::cauchy`.
- **`lhp_jet` ($x < -1/2$, $y > 0$, $1 \le n \le 600$):** Accepting only when
  $\operatorname{exponent}(G_{\text{comb}}^{\text{aug}}) \le \operatorname{exponent}(|h_{\text{comb}}|) + 26$
  ($26 = 88 - 62$, with $\delta_{1} \le 2^{-92}$ and $\delta_{k}^{z} \le 2^{-88}$)
  guarantees $\ge 62$ accurate bits before multiplying by
  $H_{-}(z) \cdot n! \cdot 2^{\text{shift} \cdot n}$.
- **Overflow classification:** When either component overflows, any component
  more than
  $45 + \max(0, \operatorname{exponent}(G_{\text{comb}}) - \operatorname{exponent}(|h_{\text{comb}}|))$
  bits below the dominant component returns `NaN` so phase-zero signs are never
  misclassified.
