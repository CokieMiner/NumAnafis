# Fast FMA double-word complex RHP and Cauchy evaluators

This file proves `complex_zeta_deriv_fast.rs`, which evaluates binary64 complex
$\zeta^{(n)}(x + iy)$ on $|x| < 64$, $0 < y < 64$, $1 \le n \le 35$ via
direct single-order Euler–Maclaurin (`rhp_fast`) and FMA double-word
Saddle-Radius Cauchy (`cauchy_fast`) for both multipliers (`Fma` and `Dekker`).

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `ComplexZetaDeriv::rhp_fast` | $-1/2 \le x < 23.5 + 0.7n$, $0 < y < 64$, $1 \le n \le 35$ | `Some` within $0.5 + 2^{-3}\text{ ULP} + 2^{-4}\text{ ULP}(M)$, or `None` when augmented envelope exceeds $2^{26}$ times the result |
| `ComplexZetaDeriv::cauchy_fast` | $\vert x \vert < 64$, $0 < y < 64$, $1 \le n \le 35$, $y + R \le 96$, $1 - x + R \le 114$ | `Some` within $0.5 + 2^{-2}\text{ ULP} + 2^{-3}\text{ ULP}(M)$, or `None` when any Cauchy gate fails |

## Direct single-order RHP Euler–Maclaurin (`rhp_fast`)

Differentiating DLMF 25.2.9 directly at order $n$ and factoring out
$n! N^{1 - z}$ gives

$$
(-1)^{n}\zeta^{(n)}(z) = \sum_{m = 2}^{N - 1}(\ln m)^{n}m^{-z}
+ n! N^{1 - z}\left[I_{n} + \frac{(\ln N)^{n}}{2N \cdot n!}
+ \frac{1}{N}\sum_{m = 1}^{M}\frac{B_{2m}}{(2m)!}\sum_{r = 0}^{\min(n, 2m - 1)}
q_{m, r}\frac{(\ln N)^{n - r}}{(n - r)!}\right] + R_{N, M}^{(n)}(z),
$$

where $I_{0} = (z - 1)^{-1}$, $I_{k} = (I_{k - 1} + (\ln N)^{k}/k!)/(z - 1)$,
and $\sum_{r}q_{m, r}\tau^{r} = \prod_{j = 0}^{2m - 2}((z + j)/N - \tau/N)$.

Choosing power-of-two cutoffs $(N, M) = (32, 21)$ ($y \le 16$), $(64, 18)$
($y \le 32$), and $(128, 18)$ ($y < 64$) makes $1/N$ exact.
`complex_zeta_deriv.py` certifies the differentiated remainder ratio
$\lvert R_{N, M}^{(n)}(z)\rvert/(n!\thinspace\operatorname{Env_{n}}(z)) \le 2^{-88}$
(worst arc-majorant value $2^{-97.4}$ at $(32, 21)$) over
$-1/2 \le x \le 48$, $0 \le y \le y_{\max}$, $1 \le n \le 35$.

Prime-factorizing composite $m = p q$ (`Tables::ZETA_DERIV_FACTOR_PAIR`)
evaluates $m^{-z} = p^{-z} q^{-z}$ at depth $\le 7$, preserving $> 98$-bit
double-word accuracy with `ZetaDeriv::exp_dw` and
`ZetaDeriv::sin_cos_half_turn_dw` (`zeta_deriv_neg.md`), so rounding
contributes at most $2^{-90}\operatorname{Env_{n}}$.

Accepting only when the augmented envelope satisfies
$E_{n} + 2^{-88}E_{n} \le 2^{26}(|\operatorname{Re}| + |\operatorname{Im}|)$
($26 = 88 - 62$) and the final Bernoulli term satisfies
$|T_{M}| \le 2^{-62}(|\operatorname{Re}| + |\operatorname{Im}|)$ guarantees
$\ge 62$ accurate bits before final rounding.

## FMA double-word Saddle-Radius Cauchy (`cauchy_fast`)

On strongly cancelling strip operands with $y + R \le 96$ and
$1 - x + R \le 114$, every circle node stays in normal binary64 range
($|\chi(w)| < 2^{480}$). `cauchy_fast` uses the saddle radius, $70$-bit
aliasing node count, and all four acceptance gates of
`complex_zeta_deriv_cauchy.md` (`cauchy_gates_pass` with
$\delta_{\text{node}} = 2^{-84}C_{\max} + (H_{\max} + 3)(U_{\max}2^{-95} + 2^{-89})$
and $U_{\max} = d_{1} + R + 24$), delegating to `ComplexZetaDeriv::cauchy` on
any gate failure.

Roots of unity are refreshed every $16$ steps, and $\zeta(w) - 1$ is evaluated
by prime-factorized double-word sums: for $\sigma = \operatorname{Re} w \ge 24$
(or reflected $1 - \operatorname{Re} w \ge 24$), the pure Dirichlet prefix
$\sum_{k = 2}^{K - 1} k^{-w}$ with $K \in \lbrace 5, 9, 17, 27 \rbrace$ on
$\sigma \ge 60, 40, 30, 24$ respectively leaves tail
$\sum_{k = K}^{\infty} k^{-\sigma} \le K^{1 - \sigma}/(\sigma - 1) < 2^{-113} \ll 2^{-84}$;
for $\sigma < 24$, double-word Euler–Maclaurin
($(N, M) \in \lbrace (28, 16), (40, 18), (60, 20), (80, 20) \rbrace$, each
$|R| \le 2^{-84}$ in `complex_zeta_deriv.py`) runs together with double-word
reflection $\chi(w) = H_{-}(w)(1 - e^{i\pi w})$ (shifted to $|u| \ge 24$ with
$12$ Stirling terms, DLMF 5.11.10 remainder $\le 2^{-90.53}$, shift-back via
the reciprocal of $\prod_{j < s}(1 - w + j)$, and Newton-refined
`complex_ln_dw` to $> 99$ bits).
