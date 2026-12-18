# Binary32 complex Riemann zeta derivatives

This file proves `complex_zeta_deriv_f32.rs`, which evaluates binary32 complex
$\zeta^{(n)}(z)$ ($1 \le n \le 2^{63} - 1$) on $|x| < 64$, $0 < y < 64$,
$1 \le n \le 35$ in single-word binary64 arithmetic for both multipliers
(`Fma` and `Dekker`), delegating to `Binary64ComplexZetaDeriv` elsewhere.

| Format | Scope | Bound |
|---|---|---|
| binary32 (`Fma` / `Dekker`) | real axis ($y = \pm 0$, via `zeta_deriv_f32.md`) | $\le 0.5 + 2^{-9}$ ULP |
| binary32 (`Fma` / `Dekker`) | off axis, all supported complex inputs | $\le 0.5 + 2^{-6}\text{ ULP} + 2^{-6}\text{ ULP}(M)$ |

## Fast-path decomposition ($1 \le n \le 35$, $|x| < 64$, $0 < y < 64$)

- **Stieltjes disk ($|z - 1| \le 2$, $|z - 1|^{2} \ge 10^{-6}$):** Single-word
  binary64 Laurent series (DLMF 25.2.4, `complex_zeta_deriv.md`). The
  single-word power `sw_cpow` performs at most one reciprocal and $10$ complex
  multiplications for $n + 1 \le 36$, so its component rounding error is at
  most $2^{-44}|P|$. For $27 \le n \le 35$ (pole-only orders), the fast path
  accepts only when both components are nonzero and within $2^{-10}$ of the
  dominant norm (guaranteeing $\ge 34$ accurate bits and certified overflow
  signs on both components), delegating near-axis inputs to 104-bit
  `Binary64ComplexZetaDeriv`. For $1 \le n \le 26$, inputs with
  $n!|P| > 10^{36}$ likewise delegate to `Binary64ComplexZetaDeriv` so
  single-word pole rounding cannot overflow binary32 on a finite subdominant
  component; on accepted inputs, the post-break tail (threshold $10^{-13}$ per
  component at $j \ge 4$) is at most $4.8 \cdot 2^{-42}$ of the pole term
  (hard tail beyond $k = 51$ is $< 2^{-96}$ of the pole, `zeta_deriv.py`),
  giving $\le 2^{-38}M(z, n)$ total.
- **Far-right Dirichlet ($x \ge 16 + 0.7n$):** Single-word binary64
  $K \in \lbrace 5, 10 \rbrace$ Dirichlet sum (`zeta_deriv.py`, tail
  $\le 2^{-37.1}$).
- **Direct single-order RHP Euler–Maclaurin (`rhp_fast32`, $-1/2 \le x < 16 + 0.7n$):**
  Power-of-two tiers $(N, M) = (32, 12)$ ($y \le 16$), $(32, 16)$ ($y \le 32$),
  and $(64, 16)$ ($y < 64$) with differentiated remainder
  $\le 2^{-50}\operatorname{Env_{n}}$ (worst arc-majorant value $2^{-57.0}$ at
  $(32, 16)$, `complex_zeta_deriv.py`) and prime-factorized Dirichlet prefix
  (`Tables::ZETA_DERIV_FACTOR_PAIR`). Single-word rounding over at most $64$
  operations per term contributes $\delta_{n} \le 2^{-45}\operatorname{Env_{n}}$.
  Accepting only when $E_{n} \le 2^{12}(|\operatorname{Re}| + |\operatorname{Im}|)$
  guarantees pre-narrowing error $\le 2^{-33}S$ ($> 16\times$ below the
  binary32 mixed allowance $\gtrsim 2^{-29}S$); rejected inputs delegate to
  `Binary64ComplexZetaDeriv`.
- **LHP reflection:** Delegates to `ComplexZetaDeriv::lhp_fast`
  (`complex_zeta_deriv_lhp.md`), falling back to `cauchy_fast32` on strong
  cancellation.
- **Single-word Saddle-Radius Cauchy (`cauchy_fast32`):** Uses
  `ComplexZetaDeriv::saddle_radius_and_nodes` with the $54$-bit aliasing node
  count, evaluating $\zeta(w) - 1$ by prime-factorized single-word
  Euler–Maclaurin
  ($(N, M) \in \lbrace (20, 10), (28, 12), (44, 14), (60, 14) \rbrace$, each
  $|R| \le 2^{-49.1}$ in `complex_zeta_deriv.py`) and $6$-term Stirling
  reflection $\chi(w)$ (accurate to $> 48$ bits on $w_{y} \le 96$, omitting
  $e^{-\pi w_{y}} < 2^{-72}$ for $w_{y} \ge 16$).

  Acceptance uses `ComplexZetaDeriv::cauchy_gates_pass` with the single-word
  gate tier (`FAST_F32_GATE`), tracking $H_{\max}$, $C_{\max}$, and the pole
  magnitude against the final result $S$:

  | Gate | Condition | Controls |
  |---|---|---|
  | Saddle conditioning | $\log_{2}(n!/R^{n}) + \log_{2}H_{\max} \le \log_{2}S + 12$ | node rounding amplification |
  | Pole magnitude (subtracted case) | $\log_{2}\vert\text{pole}\vert \le \log_{2}S + 12$ | pole rounding $\le 2^{-35}S$ |
  | Node remainder | $\log_{2}(n!/R^{n}) + \log_{2}\delta_{\text{node}} \le \log_{2}S - 35$, $\delta_{\text{node}} = 2^{-49}C_{\max} + (H_{\max} + 3)(U_{\max}2^{-52} + 2^{-47})$ | EM remainder $2^{-49.1}$, single-word $\chi$ phase $2^{-52}\vert u\vert$, and node rounding $2^{-47}$ |
  | Alias (general branch) | $\log_{2}((n!/R^{n})U_{2}) - (n + M) + 1 \le \log_{2}S - 35$ | alias sum via unified $2R$-circle majorant $U_{2}$ |

  The $-35$ margin keeps pre-narrowing error at least a factor of $64$ below
  the binary32 mixed allowance ($\gtrsim 2^{-29}S$); any gate failure delegates
  to `Binary64ComplexZetaDeriv`.
