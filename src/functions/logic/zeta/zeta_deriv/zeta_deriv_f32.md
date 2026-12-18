# Binary32 real Riemann zeta derivatives

This file proves `zeta_deriv_f32.rs`, which evaluates binary32 real
$\zeta^{(n)}(x)$ ($1 \le n \le 2^{63} - 1$) in single-word binary64 arithmetic
on $(-64, 64) \times [1, 35]$ for both multipliers (`Fma` and `Dekker`),
narrowing `Binary64ZetaDeriv` elsewhere.

| Format | Scope | Bound |
|---|---|---|
| binary32 (`Fma` / `Dekker`) | all supported real inputs ($1 \le n \le 2^{63} - 1$) | $\le 0.5 + 2^{-9}$ ULP |

## Special values and overflow gate

Special values match `zeta_deriv.md`. On $[0, 2] \setminus \lbrace 1 \rbrace$
and $n \ge 35$, `zeta_deriv.py` certifies $35! > 2\Omega_{32}$ while
$|h^{(n)}(x)| < 2^{-68} n! / |x - 1|^{n + 1}$, so every input returns
$-\infty$ for $x < 1$ or odd $n$ and $+\infty$ for $x > 1$ and even $n$.

## Fast-path decomposition ($1 \le n \le 35$, $-64 < x < 64$)

- **Stieltjes on $[-1, 3] \setminus \lbrace 1 \rbrace$:** Same Laurent series
  as `zeta_deriv.md` (DLMF 25.2.4) evaluated in single-word binary64 for
  $|x - 1| \ge 2^{-10}$, summing $n + j \le 35$: the hard-limit tail beyond
  $k = 35$ is $\le 2^{-59}$ of the pole term and the post-break tail
  (threshold $10^{-13}$ at $j \ge 4$) is $\le 4.8\cdot 2^{-42}$ of the pole
  (`zeta_deriv.py`), keeping pre-rounding error $< 2^{-38}$.
- **Positive tail on $(3, 64)$:** Direct Dirichlet ($K = 10$ for
  $x \ge 16 + 0.7n$, $K = 5$ for $x \ge 32 + 0.7n$, tail $\le 2^{-37.1}$) and
  differentiated Euler–Maclaurin ($N = 12, M = 10$, remainder $\le 2^{-36.6}$,
  certified in `zeta_deriv.py`), keeping pre-rounding error below $2^{-35}$.
- **Negative half-line on $(-64, -1)$:** Single-word binary64 merged
  complex-exponential jet (`zeta_deriv_neg.md`, DLMF 25.4.2) with $6$-term
  Stirling series (DLMF 5.11.2), prime-factorized Dirichlet ($K = 10$ for
  $w \ge 24$, $K = 5$ for $w \ge 40$, convolution tail $\le 2^{-43.9}$), and
  Euler–Maclaurin ($N = 16, M = 10$ for $w < 24$, remainder $\le 2^{-46.8}$,
  certified in `zeta_deriv.py`). Accepting only when
  $|\operatorname{Im}(e^{i\pi x/2}h_{n})| \ge 2^{-10}G_{n}$ guarantees at
  least $35$ accurate bits before rounding once to binary32
  ($\le 0.5 + 2^{-11} < 0.5 + 2^{-9}$ ULP); rejected inputs fall back to
  `Binary64ZetaDeriv`.
