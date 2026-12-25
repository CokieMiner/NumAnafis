# Beta function of positive operands

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers; subnormal bounds are in ulps of the
subnormal grid. This file proves the kernels of `beta.rs`, which evaluate
$B(a, b) = \Gamma(a)\Gamma(b)/\Gamma(a + b)$ (DLMF 5.12.1) for positive
operands and dispatch negative or boundary operands to `beta_reflection.rs`
(`beta_reflection.md`). `beta.py` certifies `LOG_PI`, the exact-step
invariants, and the error sums of both proofs using the models of `gamma.py`.

| Operands | binary64 | binary32 |
|---|---|---|
| $a, b > 0$ | $\le 0.5 + 2^{-4}$ ULP; subnormal $\le 0.75 + 2^{-4}$ | $\le 0.5 + 2^{-11}$ ULP |
| full real domain (`beta_reflection.md`) | $\le 0.5 + 2^{-3}$ ULP; subnormal $\le 0.75 + 2^{-4}$ | $\le 0.5 + 2^{-11}$ ULP |

## Special values and partition

`beta` is symmetric: the kernel orders $(p, q) = (\min(a, b), \max(a, b))$
first, so $B(a, b) = B(b, a)$ bit for bit.

- NaN gives NaN. At $+\infty$ beside $p > 0$, $B(p, +\infty) = +0$; beside
  $p = \pm 0$, $\pm\infty$ with the sign of $p$; beside $+\infty$ or $-\infty$,
  NaN. At a signed zero beside $q > 0$, $\pm\infty$ with the sign of the zero.
- Binary64 fast positive path ($2^{-960} \le p \le q < 2^{996}$): `Beta::positive`
  forms $L = \ln B(p, q)$ as a double word $(H, T)$, normalized by TwoSum, and
  `Power::exponential_wide` evaluates $e^{L}$ (`exp.md`, `pow.md`).
- Cold positive operands (`beta_reflection.rs`): for $p < 2^{-960}$,
  `Beta::tiny` returns $\operatorname{RN}(1/p)$ when $q \ge 2^{-60}$ (within a
  relative $2^{-899}$ of $B(p, q)$) and rounds $(p + q)/(pq)$ once via `Wide`
  when $q < 2^{-60}$, within a relative $2^{-59}$ of
  $B(p, q) = (p + q)/(pq)\thinspace(1 - \gamma(p + q) + O(q^2))$; for
  $q \ge 2^{996}$, `Beta::sorted` returns $+0$ when $p \ge 2^{52}$ (since
  $B(p, q) < 2^{-1076}$) and $e^{\ln\Gamma(p) - p\ln q}$ with $q$ scaled by
  $2^{-64}$ when $p < 2^{52}$, where $\ln\Gamma(q) - \ln\Gamma(p + q) = -p\ln q + O(p^2/q)$
  differs by less than $2^{-890}$.
- Binary32 fast path: widened operands in $\pm[2^{-14}, 2^{14})$ run
  `Beta::fast32` (`beta_reflection.md`) in binary64 single words; outside that
  window or within $10^{30}$ of $\Omega_{32}$, `Binary32Beta` narrows
  `Binary64Beta` once.

## Positive logarithm regimes

For positive double words $p + p_{l} \le q + q_{l}$ below $2^{996}$ with
$|p_{l}| \le up$ and $|q_{l}| \le uq$, `Beta::positive` forms
$w + w_{l} = (p + p_{l}) + (q + q_{l})$ by `TwoSum` and `Fast2Sum`
($|p_{l} + q_{l} + e| \le 2^{-51}(p + q)$) within $2u^2 w$, and splits at $8$:

- **$q < 8$ ($w < 16$):** $\ln\Gamma(p) + \ln\Gamma(q) - \ln\Gamma(w)$ from
  three `Gamma::lgamma` evaluations (`gamma.md`) summed by `TwoSum`.
- **$p < 8 \le q$ (`Beta::difference`):** $\ln\Gamma(p)$ plus
  $\ln\Gamma(q) - \ln\Gamma(w) = -(q - \tfrac{1}{2})\ln(1 + p/q) - p(\ln w - 1) + \mu(q) - \mu(w)$.
  Here $0 < (q - \tfrac{1}{2})\ln(1 + p/q) < p < 8$ and $\ln w - 1 > 1$, so the
  first two terms share one sign and add without cancellation.
- **$8 \le p \le q$ (`Beta::symmetric`):** Stirling's series on all three
  factors cancels the linear terms $-p - q + w = 0$ identically, leaving

  $$
  \ln B(p, q) = \ln\sqrt{2\pi} + \mu(p) + \mu(q) - \mu(w) - \Bigl((p - \tfrac{1}{2})\ln(1 + q/p) + (q - \tfrac{1}{2})\ln(1 + p/q) + \tfrac{1}{2}\ln w\Bigr),
  $$

  where all three logarithmic terms are positive and sum to at least
  $15\ln 2 + \tfrac{1}{2}\ln 16 = 17\ln 2 > 11.78$, exceeding
  $|\ln\sqrt{2\pi} + \mu(p) + \mu(q) - \mu(w)| < 0.94$ by more than a factor
  of $12$ (`beta.py`).

## Exact steps and active-exponent bound

- **Logarithm of $1 + n/d$ (`Beta::growth`).** The quotient $r = \operatorname{RN}(n/d)$
  corrected by its exact remainder puts $r + r_{l}$ within $6u^2\rho$ (`Dekker`
  $8u^2\rho$) of $\rho = (n + n_{l})/(d + d_{l})$ whenever $r \ge 2^{-968}$;
  below $2^{-968}$, subnormal rounding of $r$ moves $(d - \tfrac{1}{2})\ln(1 + \rho)$
  by less than $2^{996 - 1074} = 2^{-78}$. For $r < 2^{-29}$, `Beta::growth`
  evaluates $\rho - \rho^2/2 + \rho^3/3$ as `Fast2Sum` of $r$ and
  $r_{l} + r^2(r/3 - 1/2)$: the omitted $-\rho^4/4$ is below $2^{-89}\rho$ and
  rounding $r^2$ adds at most $2^{-83}\rho$, keeping the low word $r_{l}$ intact
  instead of collapsing it into $1 + r = 1$. From $2^{-29}$ on, `TwoSum` of
  $1 + r$ enters `Reduction::extended_sum` (`pow.md`) with $|r_{\text{red}}| \ge 2^{-29} > 2^{-30}$,
  within $2^{-68.30}$ relative across $(0, \infty)$ (`beta.py`).
- **Fast2Sum preconditions.** In `Beta::symmetric`, let
  $P = \ln\sqrt{2\pi} + \mu(p) + \mu(q) - \mu(w)$ and $N$ be the positive sum
  of the three logarithmic terms; then $N > 12|P|$, so $\text{Fast2Sum}(-N, P)$
  is exact. In `Beta::difference`, let
  $S = (q - \tfrac{1}{2})\ln(1 + p/q) + p(\ln w - 1)$ and
  $\Delta = \mu(q) - \mu(w)$. When $p < \tfrac{1}{2}\operatorname{ulp}(q)$,
  $w = q$ and $\Delta = 0$; when $p \ge \tfrac{1}{2}\operatorname{ulp}(q) \ge 2^{-53}q$,
  $S > 2 \cdot 2^{-53}q$ while $|\Delta| \le p/(12q^2) + 2^{-52}/(12q)$,
  so $S > 500|\Delta|$ (`beta.py`) and $\text{Fast2Sum}(-S, \Delta)$ is exact
  everywhere.
- **Active-exponent bound.** `Power::exponential_wide` returns $+0$ below
  $-746$ (exact value $< 2^{-1076}$) and $+\infty$ above $710$. Whenever
  $B(a, b)$ is neither underflowed to zero nor overflowed past $\Omega$ — both
  on the direct positive path ($-746 \le \ln B(p, q) \le 710$) and inside the
  reflection paths of `beta_reflection.md` — every call to `Beta::positive`
  satisfies $|\ln B(p, q)| \le 790$ on the fast path and $\le 1405$ on the cold
  path (`beta.py`). Consequently $p(\ln w - 1) \le \max(345, |\ln B| + 9)$ in
  `difference` and $N \le |\ln B| + 1$ in `symmetric`.

## Error sums and bounds

`beta.py` propagates the rounding and approximation errors through all three
regimes and `Power::exponential_wide`:

| Path | `Fma` | `Dekker` |
|---|---|---|
| positive binary64 (`Beta::positive` + `exponential_wide`) | $2^{-57.44}$ | $2^{-57.11}$ |
| cold positive (`sorted` / `tiny`) | $2^{-56.40}$ | $2^{-56.40}$ |
| positive binary32 (`positive32` + `exponential32`) | $2^{-35.30}$ | $2^{-35.30}$ |

On positive operands the binary64 result is within $0.5 + 2^{53} \cdot 2^{-57.11} < 0.5 + 2^{-4}$ ULP,
and subnormal results (via the two-factor scale of `exp.md`) are within
$0.75 + 2^{-4}$ subnormal ulps. In binary32, `positive32` keeps $|\ln B| < 106$
on the non-saturated window $(-105, 89)$ ($e^{-105} < 2^{-150}$ rounds to $+0$,
$e^{89} > \Omega_{32}$ overflows, and values within $10^{30} > 2^{-29}\Omega_{32}$
of $\Omega_{32}$ fall back to `Binary64Beta`), giving relative error below
$2^{-35.13}$ and at most $0.5 + 2^{24} \cdot 2^{-35.13} < 0.5 + 2^{-11}$ binary32 ULP.
