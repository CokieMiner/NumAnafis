# Fast FMA double-word complex LHP functional-equation jet

This file proves `complex_zeta_deriv_lhp.rs`, which evaluates binary64 complex
$\zeta^{(n)}(x + iy)$ on $-64 < x < -1/2$, $0 < y < 64$, $1 \le n \le 35$ for
both multipliers (`Fma` and `Dekker`).

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `ComplexZetaDeriv::lhp_fast` | $-64 < x < -1/2$, $0 < y < 64$, $1 \le n \le 35$ | `Some` within $0.5 + 2^{-3}\text{ ULP} + 2^{-4}\text{ ULP}(M)$, or `None` when augmented envelope exceeds $2^{28}$ times the result |

## Merged double-word reflection

On $-64 < x < -1/2$, `ComplexZetaDeriv::lhp_fast` evaluates the merged
complex-exponential reflection $\zeta(z) = H_{-}(z)[\dots]$ (DLMF 25.4.2,
`complex_zeta_deriv_jet.md`) in 104-bit FMA double words:

- **Stirling log-derivative jet (`stirling_log_dw`, `stirling_hurwitz_dw`):**
  For $l_{1}$, $w = (1 - x) - iy$ is shifted to $|u| \ge 28$ ($\operatorname{Re} u > 0$)
  and evaluated by the 12-term Bernoulli series (DLMF 5.11.10 remainder
  $\le 2^{-96.2}$, `complex_zeta_deriv.py`) with 102-bit `complex_ln_dw`
  (one Newton rotation refining `Bearing::extended`), giving $\delta_{1} \le 2^{-92}$.
  For $2 \le k \le n$, $w$ is shifted once to $|u| \ge 0.8n + 37 \ge 0.8k + 37$ and
  evaluated by the 24-term Hurwitz expansion (remainder $\le 2^{-104}$ of the
  leading term, `complex_zeta_deriv.py`, with $2^{-105}$ early break) plus
  shift-back, giving $\delta_{k} \le 2^{-95}S_{k}$ where $S_{k}$ is the
  accumulated term-magnitude sum.
- **Exponential jet and envelope (`exp_jet_dw`):** Uses exact power-of-two step
  $s = 2^{-\text{shift}}$ and Euclidean envelope $g_{k}$ built from
  $|s^{j}l_{j}| + s^{j}\delta_{j}$ so log-jet errors are absorbed into $g_{k}$.
- **Scaled $\zeta(w - s\tau)$ jet (`fill_zeta_jet_dw`):** Uses prime-factorized
  direct Dirichlet for $w_{\text{re}} \ge 24.5 + 0.7n$
  ($K \in \lbrace 5, 9, 17 \rbrace$, tail $\le 2^{-70}\operatorname{Zav_{k}}$,
  `complex_zeta_deriv.py`) and prime-factorized power-of-two Euler–Maclaurin
  ($(N, M) \in \lbrace (32, 18), (32, 21), (64, 18), (64, 24) \rbrace$ for
  $y \le 4, 16, 32, 64$, exact $1/N$) otherwise. `complex_zeta_deriv.py`
  certifies $\delta_{k}^{z} \le 2^{-88}\operatorname{Zav_{k}}$ (worst
  arc-majorant value $2^{-96.6}$ at $(32, 18)$) over $w_{\text{re}} \in [1.5, 49]$,
  $0 \le y \le y_{\max}$, $1 \le k \le 35$. Inside `add_em_bernoulli_jet_dw`,
  any $(m, k)$ convolution whose term-magnitude upper bound is at most
  $2^{-50}\operatorname{Zav_{k}}$ evaluates its inner dot product in single-word
  FMA (adding $\le 2^{-96}\operatorname{Zav_{k}}$ per term, $\le 2^{-91}\operatorname{Zav_{k}}$
  total). `fill_zeta_jet_dw` accumulates the per-order term-magnitude envelope
  $\operatorname{Zav_{k}}$, and `convolve_dw` propagates
  $|z_{k}| + 2^{-88}\operatorname{Zav_{k}}$.
- **Acceptance gate:** For $y \ge 24$, $e^{-\pi y} < 2^{-108.7}$ omits $H_{+}$;
  for $0 < y < 24$, $H_{-}$ and $e^{i\pi z}H_{+}$ are combined using
  `ZetaDeriv::exp_dw` and `ZetaDeriv::sin_cos_half_turn_dw`
  (`zeta_deriv_neg.md`). Accepting only when
  $G_{\text{comb}}^{\text{aug}} \le 2^{28}|h_{\text{comb}}|$ ($92 - 62 = 30$,
  leaving $\ge 64$ accurate bits before final rounding) guarantees
  $\le 0.5 + 2^{-3}\text{ ULP} + 2^{-4}\text{ ULP}(M)$ after the final `Wide`
  multiplication by $H_{-}(z) \cdot n! \cdot 2^{\text{shift} \cdot n}$.
