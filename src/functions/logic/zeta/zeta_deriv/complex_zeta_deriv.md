# Complex Riemann zeta derivatives

Errors are in ulps per component (`multiplier.md` notation, $u = 2^{-53}$,
$u_{32} = 2^{-24}$) for both multipliers (`Fma` and `Dekker`), with mixed
component slack where one component cancels relative to the modulus
$M(z, n) = \max(|\operatorname{Re}\zeta^{(n)}(z)|, |\operatorname{Im}\zeta^{(n)}(z)|)$.

Tables and remainders are certified by `zeta_deriv.py` and
`complex_zeta_deriv.py`; fast binary64 RHP/Cauchy, LHP, and binary32 paths are
proved in `complex_zeta_deriv_fast.md`, `complex_zeta_deriv_lhp.md`, and
`complex_zeta_deriv_f32.md`.

Cold paths are proved in `complex_zeta_deriv_cold.md`,
`complex_zeta_deriv_cauchy.md`, `complex_zeta_deriv_jet.md`, and
`complex_zeta_deriv_rs.md`.

| Format | Scope | Bound |
|---|---|---|
| binary64 (`Fma` / `Dekker`) | $n = 0$ (delegated to `complex_zeta.md`) | per `complex_zeta.md` |
| binary64 (`Fma` / `Dekker`) | $y = \pm 0$ (delegated to `zeta_deriv.md`) | per `zeta_deriv.md` |
| binary64 (`Fma` / `Dekker`) | $y \ne 0$, supported finite domain ($1 \le n \le 2^{63} - 1$) | $\le 0.5 + 2^{-2}\text{ ULP} + 2^{-3}\text{ ULP}(M)$ |
| binary32 (`Fma` / `Dekker`) | all supported complex inputs | $\le 0.5 + 2^{-6}\text{ ULP} + 2^{-6}\text{ ULP}(M)$ |

The kernel returns `NaN` in four certified refusal classes:

- **Unsupported high-$|y|$ strip:** $|y| > 2^{28}$ with
  $-(23.5 + 0.7n) < x < 23.5 + 0.7n$.
- **High-order exterior:** $n > 600$ outside the pole disk, peak bands, and
  active Dirichlet window.
- **Unresolved overflow sign:** an overflowing component whose separation
  from the dominant modulus falls below the certified phase/tail gap.
- **Conditioning and cancellation gates:** points inside the strip or left
  half-plane where every applicable evaluator (`RsEval`, `RhpJet`, `LhpJet`,
  and `CauchyCold`) rejects because cancellation or node-remainder growth
  exceeds its certified error margin (`complex_zeta_deriv_cauchy.md`,
  `complex_zeta_deriv_jet.md`, `complex_zeta_deriv_rs.md`).

For $n \ge 50000$ beyond the certified peak band, the shifted Dirichlet
window determines overflow signs for $n/x \le 8.8$
(`complex_zeta_deriv_cold.md`).

## Symmetries and special values

- **Order rounding:** `Complex::zeta_deriv` rounds $\operatorname{Re}(\text{order})$
  to the nearest integer, ties away from zero, ignoring the imaginary part;
  `zeta_deriv_order` takes the integer order directly. Orders outside
  $[0, 2^{63} - 1]$ or nonfinite orders return `(NaN, NaN)`.
- **Conjugation:** Because $\zeta^{(n)}(\bar z) = \overline{\zeta^{(n)}(z)}$,
  the kernel evaluates at $y = |\operatorname{Im} z| \ge +0$ and flips the
  sign bit of the imaginary output when $\operatorname{Im} z$ is negative.
- **Real axis ($y = \pm 0$):** Delegates to `ZetaDerivFunction::zeta_deriv_order`,
  returning `(NaN, NaN)` when the real result is `NaN`, and `(re, z.im)`
  otherwise (preserving signed zero; at $z = 1 + 0i$, odd $n$ gives
  $(-\infty, +0)$ and even $n$ gives `(NaN, NaN)`).
- **Infinities ($n \ge 1$):** At $x = +\infty$ with finite $y$,
  $\zeta^{(n)}(z) \to ((-1)^{n}0, 0\cdot\operatorname{sgn}(y))$. All other
  nonfinite operands return `(NaN, NaN)`.

## Fast paths ($1 \le n \le 35$, $|x| < 64$, $0 < y < 64$)

### Stieltjes disk ($|z - 1| \le 2$)

Write $w = z - 1 = d + iy$ with $d = x - 1$ as an exact double word
(`TwoSum`). Differentiating the Laurent series (DLMF 25.2.4) yields

$$
\zeta^{(n)}(1 + w) = n!\left(\frac{(-1)^{n}}{w^{n + 1}}
+ \sum_{j = 0}^{\infty}\binom{n + j}{j}c_{n + j}w^{j}\right),
\qquad c_{k} = \frac{(-1)^{k}\gamma_{k}}{k!}.
$$

When $|w|^{2} \ge 2^{-38}$ and $|w|^{-(n + 1)} \le 2^{769}$ (the guard
`0x7000_0000_0000_0000`), `stieltjes_fast` evaluates $w^{-(n + 1)}$ by
double-word binary exponentiation (`M::double_complex_power`) and multiplies by
`ZETA_DERIV_FACTORIALS[n]`.

- For $27 \le n \le 35$, `zeta_deriv.py` certifies
  $|h^{(n)}(1 + w)| < 2^{-68}n!/|w|^{n + 1}$, so the pole term alone is
  accurate to $< 2^{-67}M(z, n)$.
- For $1 \le n \le 26$, summing up to $n + j \le 51$ has truncation error
  $< 2^{-96.2}n!/|w|^{n + 1}$ (`zeta_deriv.py`). Early exit checks both
  components independently against $2^{-71}$ of each component's scale so that
  an exact pole cancellation in one component (when
  $\arg w = (2k + 1)\pi/(2(n + 1))$) still converges in the non-cancelling
  series; the post-break tail is at most $1.3\cdot 2^{-70}$ of the pole term
  (`zeta_deriv.py`, $S_{\max} \le 1.29$), hence $< 2^{-68}M(z, n)$.

### Right half-plane Dirichlet fast path ($x \ge 23.5 + 0.7n$)

For $x \ge 23.5 + 0.7n$, $0 < y < 64$, and $1 \le n \le 35$,

$$
\zeta^{(n)}(x + iy) = (-1)^{n}\sum_{k = 2}^{K} (\ln k)^{n} k^{-x}
\bigl(\cos(y\ln k) - i\sin(y\ln k)\bigr) + R_{K},
$$

with $K = 4$ for $x \ge 52 + n$, $K = 8$ for $x \ge 34 + 0.7n$, and $K = 16$
otherwise. Each term uses double-word `ZETA_DERIV_LOGS[k]`, `M::double_power`,
`Power::reduce_sum`, and `Angle::radians` with linear low-word shift
($|y\ln k| < 180$, so phase accuracy exceeds $64$ bits).

### Binary32 fast paths and rounding budget

`Binary32ComplexZetaDeriv` evaluates `stieltjes_fast32` ($|z - 1| \le 2$,
$|z - 1|^{2} \ge 10^{-6}$) and `dirichlet_fast32` ($x \ge 16 + 0.7n$,
$K \in \lbrace 5, 10 \rbrace$ using `Power::exponential_sum` and full
`ch + cl`, `sh + sl` from `Angle::radians`) in binary64 arithmetic before
rounding once to binary32, and narrows `Binary64ComplexZetaDeriv` elsewhere.

| Path | Truncation | Arithmetic error | Final bound |
|---|---|---|---|
| binary64 Stieltjes ($1 \le n \le 35$) | $\le 2^{-68}M$ | $\le 2^{-88}M$ | $\le 0.5 + 2^{-10}\text{ ULP} + 2^{-14}\text{ ULP}(M)$ |
| binary64 Dirichlet ($K \le 16$) | $\le 2^{-68}M$ | $\le 2^{-60}M$ | $\le 0.5 + 2^{-6}\text{ ULP} + 2^{-6}\text{ ULP}(M)$ |
| binary64 Cold (`complex_zeta_deriv_cold.md`) | $\le 2^{-84}M$ | $\le 2^{-61}M$ | $\le 0.5 + 2^{-2}\text{ ULP} + 2^{-3}\text{ ULP}(M)$ |
| binary32 all paths | $\le 2^{-38}M$ | $\le 2^{-42}M$ | $\le 0.5 + 2^{-6}\text{ ULP} + 2^{-6}\text{ ULP}(M)$ |
