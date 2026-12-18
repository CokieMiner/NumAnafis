# Real Riemann zeta derivatives

Errors are in ulps of the exact value (`multiplier.md` notation, $u = 2^{-53}$,
$u_{32} = 2^{-24}$) for both multipliers (`Fma` and `Dekker`). Every table
constant, threshold, and remainder is certified in interval arithmetic by
`zeta_deriv.py`.

The binary32 and negative-half-line fast paths are proved in
`zeta_deriv_f32.md` and `zeta_deriv_neg.md`, and the cold paths are proved in
`zeta_deriv_cold.md`, `zeta_deriv_neg_cold.md`, and `zeta_deriv_quad.md`.

| Format | Scope | Bound |
|---|---|---|
| binary64 (`Fma` / `Dekker`) | $x \ge 0$, all $0 \le n \le 2^{63} - 1$ (including subnormals) | $\le 0.5 + 2^{-3}$ ULP |
| binary64 (`Fma` / `Dekker`) | $x < 0$, $n = 0$ or $-270 < x < 0$, $1 \le n \le 600$ | $\le 0.5 + 2^{-3}$ ULP |
| binary64 (`Fma` / `Dekker`) | $x < 0$, $n \ge 1$ inside pole disk or certified far-negative overflow | exact signed overflow (or $\le 0.5 + 2^{-3}$ ULP near $n = 1$ zero) |
| binary32 (`Fma` / `Dekker`) | all supported real inputs | $\le 0.5 + 2^{-9}$ ULP |

For $n = 0$, `zeta_deriv` delegates identically to `zeta` (`zeta.md`). For
$x \le -270$ with $2 \le n \le 600$ whose normalized sign test does not clear,
for $n = 1$ inside $2^{-205}$ of a zero below $-270$, and for $n > 600$ with
$x < 1 - R_{\text{pole}}(n)$, the kernel returns `NaN`.

## Special values and order contract

- **Order rounding:** `order` is rounded to the nearest integer with halfway
  cases away from zero. Any order outside $[0, 2^{63} - 1]$ or nonfinite
  returns `NaN`.
- **Poles and infinities ($n \ge 1$):** At $x = 1$,
  $\zeta^{(n)}(x) \sim (-1)^{n}n!/(x - 1)^{n + 1}$ approaches $-\infty$ from
  both sides for odd $n$ (returning $-\infty$) and has opposite one-sided
  limits $\mp\infty$ for even $n$ (returning `NaN`). At $x = +\infty$,
  $\zeta^{(n)}(x) \to (-1)^{n}0$, returning $-0$ for odd $n$ and $+0$ for
  even $n$. At $x = -\infty$ and `NaN`, the result is `NaN`.
- **Binary32 factorial gate:** On $[0, 2] \setminus \lbrace 1 \rbrace$ and
  $n \ge 35$, `zeta_deriv.py` certifies $35! > 2\Omega_{32}$ while
  $|h^{(n)}(x)| < 2^{-68}\cdot n!/|x - 1|^{n + 1}$, so every input returns
  $-\infty$ for $x < 1$ or odd $n$, and $+\infty$ for $x > 1$ and even $n$.

## Fast-path decomposition ($1 \le n \le 35$, $-64 < x < 64$)

### Stieltjes expansion on $[-1, 3] \setminus \lbrace 1 \rbrace$

Writing $d = x - 1$ (exact double word via `TwoSum`, $|d| \le 2$),
differentiating the Laurent series $\zeta(1 + d) = 1/d + h(1 + d)$ (DLMF 25.2.4)
gives

$$
\zeta^{(n)}(1 + d) = n!\left(\frac{(-1)^{n}}{d^{n + 1}}
+ \sum_{j = 0}^{\infty}\binom{n + j}{j}c_{n + j}d^{j}\right),
\qquad c_{k} = \frac{(-1)^{k}\gamma_{k}}{k!}.
$$

`zeta_deriv.py` certifies that on $|d| \le 2$:

- for $1 \le n \le 26$, truncating at $n + j \le 51$ leaves a tail below
  $2^{-96.2}$ of the pole term, every binomial weight $\binom{n + j}{j} < 2^{48}$
  is exact in binary64, and the total magnitude of $h^{(n)}$ stays below
  $0.4002$ of the pole term (zero cancellation);
- for $n \ge 27$, $|h^{(n)}(1 + d)| < 2^{-68}\cdot n!/|d|^{n + 1}$, so the
  pole term alone is evaluated.

The early-exit loops break only at $j \ge 6$ (binary64, threshold
$2^{-71}$ of the pole) or $j \ge 4$ (binary32, threshold $10^{-13}$); the
post-break tails are at most $1.3\cdot 2^{-70}$ and $4.8\cdot 2^{-42}$ of the
pole term respectively (`zeta_deriv.py`).

And the hard-limit tails beyond $k = 51$ (binary64) and $k = 35$
(binary32) are below $2^{-96}$ and $2^{-59}$ of the pole.

Double-word arithmetic therefore keeps pre-rounding relative error below
$2^{-64}$ (binary64), and single-word binary64 keeps it below $2^{-38}$
(binary32). Inputs with $|d| < 2^{-19}$ (binary64) or $|d| < 2^{-10}$
(binary32) fall through to `Wide` Stieltjes evaluation in `zeta_deriv_cold.rs`.

### Positive tail on $(3, 64)$

Every term of $(-1)^{n}\zeta^{(n)}(x) = \sum_{k = 2}^{\infty}(\ln k)^{n}k^{-x}$
is strictly positive.

- **Direct Dirichlet ($x \ge 23.5 + 0.7n$):** Summing $k = 2, \dots, K$ with
  $K = 4$ ($x \ge 52 + n$), $K = 8$ ($x \ge 34 + 0.7n$), and $K = 16$
  ($x \ge 23.5 + 0.7n$) omits a tail certified below $2^{-68.4}$ of the sum
  (`zeta_deriv.py`).
- **Differentiated Euler–Maclaurin ($3 < x < 23.5 + 0.7n$):** Differentiating
  DLMF 25.2.9 $n$ times with $N = 20$ and $M = 14$ (`ZETA_DERIV_BERNOULLI`),
  Cauchy's circle bound on the remainder certifies
  $|R_{20, 14}^{(n)}(x)| < 2^{-68.4}|\zeta^{(n)}(x)|$ uniformly across
  $1 \le n \le 35$ (`zeta_deriv.py`). Because the integral tail
  $n!(x - 1)^{-(n + 1)}e^{-w}\sum_{j = 0}^{n}w^{j}/j!$ ($w = (x - 1)\ln N > 0$)
  and every finite-sum term are positive, double-word evaluation loses no
  cancellation bits, while $|B_{1}\text{-term}| < 2^{-12.2}|\zeta^{(n)}(x)|$
  keeps single-word Bernoulli corrections accurate below $2^{-62}$ (binary64).
  Binary32 uses $K \in \lbrace 10, 5 \rbrace$ (tail $\le 2^{-37.1}$) and
  $N = 12, M = 10$ (remainder $\le 2^{-36.6}$) in single-word binary64,
  keeping pre-rounding error below $2^{-35}$.

### Negative half-line on $(-64, -1)$

For $1 \le n \le 35$ and $x \in (-64, -1)$, the kernel invokes
`ZetaDeriv::neg_fast` (`zeta_deriv_neg.md`), falling back to
`ZetaDeriv::complete` whenever the oscillatory projection cancels past its
separation guard.

## Final error summary

| Path | Pre-rounding bound (binary64) | Pre-rounding bound (binary32) |
|---|---|---|
| Stieltjes / pole on $[-1, 3]$ | $\le 2^{-64}$ | $\le 2^{-38}$ |
| Positive Dirichlet / EM on $(3, 64)$ | $\le 2^{-62}$ | $\le 2^{-35}$ |
| Negative jet (`zeta_deriv_neg.md`) | $\le 2^{-62}$ | $\le 2^{-35}$ |
| Cold paths (`zeta_deriv_cold.md`, `zeta_deriv_neg_cold.md`) | $\le 2^{-58}$ | $\le 2^{-35}$ |
| **Final-result ULP bound** | **$0.5 + 2^{-3}$** | **$0.5 + 2^{-9}$** |
