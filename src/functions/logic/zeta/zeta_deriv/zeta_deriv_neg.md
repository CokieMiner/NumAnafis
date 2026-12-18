# Fast negative half-line jets and 104-bit FMA primitives

This file proves `zeta_deriv_neg.rs`, which evaluates binary64 real
$\zeta^{(n)}(x)$ for $x \in (-64, -1)$ and $1 \le n \le 35$ in double-word
arithmetic (`ZetaDeriv::neg_fast`) and provides shared 104-bit FMA double-word
`exp_dw` and `sin_cos_half_turn_dw` helpers for both multipliers (`Fma` and
`Dekker`).

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `ZetaDeriv::neg_fast` | $x \in (-64, -1)$, $1 \le n \le 35$ | `Some(y)` with $\le 0.5 + 2^{-3}$ ULP when $28$-bit guard clears; `None` otherwise |
| `ZetaDeriv::exp_dw` | $\vert h \vert \le 650$ | $e^{h + l}$ within $\le 2^{-103}$ relative error |
| `ZetaDeriv::sin_cos_half_turn_dw` | finite $(t_{h}, t_{l})$, $\vert t_{h} \vert < 2^{30}$ | $(\cos(\pi t), \sin(\pi t))$ within $\le 2^{-101}$ absolute error |

## Shared 104-bit FMA primitives

- **`exp_dw`:** Reduces $h + l = k(\ln 2 / 128) + r$ using the $123$-bit
  expansion `Tables::EXP_NATURAL` ($|k| \le 120\thinspace 100 < 2^{17}$, so
  $k l_{0}$ and $k l_{1}$ are exact in binary64, $|r| \le \ln 2 / 256$),
  evaluates $e^{r} - 1$ by degree-$9$ Taylor (remainder $\le 2^{-107.07}$,
  certified in `complex_zeta_deriv.py`), multiplies by `Tables::EXP_TABLE[k & 127]`,
  and scales by $2^{k \gg 7}$.
- **`sin_cos_half_turn_dw`:** Reduces $t$ modulo $1/64$ into $|y| \le \pi/128$
  via `Tables::REDUCTION_SPACING`, evaluates degree-$12$ cosine and degree-$11$
  sine Taylor series (remainders $\le 2^{-111.2}$ and $\le 2^{-102.06}$,
  certified in `complex_zeta_deriv.py`) using exact binary multiples of
  $1/45$, and rotates by `Tables::SINE_TABLE`.

## Merged complex-exponential functional-equation jet

Writing $w = 1 - x \in (2, 65)$ and $F(x) = \pi^{-1}(2\pi)^{x}\Gamma(1 - x)$,
the reflection formula (DLMF 25.4.2) states
$\zeta(x) = \operatorname{Im}\bigl[F(x)e^{i\pi x/2}\zeta(w)\bigr]$.
Differentiating at $x + s\tau$ with $s = 2^{-e}$ satisfying
$s(|\ln(2\pi) - \psi(w)| + \pi/2) \in [1/2, 1)$ gives

$$
\zeta^{(n)}(x) = n!\thinspace 2^{en}F(x)\thinspace
\operatorname{Im}\bigl[e^{i\pi x/2}h_{n}\bigr], \qquad
h_{n} = \sum_{j = 0}^{n}f_{j}z_{n - j}, \qquad
G_{n} = \sum_{j = 0}^{n}g_{j}|z_{n - j}|,
$$

where $f_{0} = g_{0} = 1$,
$k f_{k} = \sum_{j = 1}^{k}(j s^{j}\tilde{l_{j}})f_{k - j}$,
$k g_{k} = \sum_{j = 1}^{k}|j s^{j}\tilde{l_{j}}|g_{k - j}$, and
$z_{m} = s^{m}[\varepsilon^{m}]\zeta(w - \varepsilon) > 0$.

### Component accuracy and guards

- **Binary64 (`neg_fast`):**
  - *Log-derivative jet:* For $l_{1}$, the shifted 10-term Stirling series
    (DLMF 5.11.2) at $|u| \ge 16$ gives absolute error $\le 2^{-90}$. For
    $2 \le k \le n \le 35$, the jet shifts $w$ once to
    $u \ge 0.8n + 15 \ge 0.8k + 15$, applies the 24-term Hurwitz expansion, and
    adds $\sum_{j < m}(w + j)^{-k}/k$ back: by the alternating real
    Euler–Maclaurin remainder (DLMF 25.11.43, bounded by the first omitted
    $B_{50}$ term, `zeta_deriv.py`), the remainder is $\le 2^{-111.5}$ of the
    leading term and all shift-back terms are positive, so every $l_{k}$ is
    accurate to $< 2^{-95}$ relative.
  - *Zeta jet:* Prime-factorized Dirichlet prefix (`Tables::ZETA_DERIV_FACTOR_PAIR`,
    $m^{-w} = p^{-w}(m/p)^{-w}$, depth $\le 5$) with `exp_dw` plus double-word
    Euler–Maclaurin ($N = 32, M = 16$ for $w < 36$, exact $2^{-6}$ and $2^{-10}$
    shifts, certified $\le 2^{-99.45}$ by `zeta_deriv.py`; direct Dirichlet
    $K = 16$ on $36 \le w < 48$ and $K = 8$ on $w \ge 48$, convolution tail
    $\le 2^{-107}$).
  - *Guard:* Every component before projection is accurate to $\ge 95$ bits and
    $n^{2} \le 1225 < 2^{11}$, leaving a pre-projection rounding budget below
    $2^{-89}G_{n}$ (which absorbs $\delta_{k}/l_{k} < 2^{-95}$). Accepting when
    $|\operatorname{Im}(e^{i\pi x/2}h_{n})| \ge 2^{-28}G_{n}$ guarantees
    $\ge 61$ accurate bits before final rounding ($\le 0.5 + 2^{-3}$ ULP).
