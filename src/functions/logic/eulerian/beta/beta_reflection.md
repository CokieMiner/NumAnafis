# Beta function: Euler reflection and boundary paths

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers; subnormal bounds are in ulps of the
subnormal grid. This file proves `beta_reflection.rs`, which evaluates
$B(a, b)$ when at least one operand is nonpositive or lies on the cold
boundaries of `beta.rs` (`beta.md`). `beta.py` certifies `LOG_PI`, the
guards, and the error sums below.

| Scope | binary64 | binary32 |
|---|---|---|
| negative and boundary operands | $\le 0.5 + 2^{-3}$ ULP; subnormal $\le 0.75 + 2^{-4}$ | $\le 0.5 + 2^{-11}$ ULP |

## Special values and pole cancellations

Let $(p, q) = (\min(a, b), \max(a, b))$ and $s = p + q$.

- **Poles and indeterminate ratios:** At $p = 0$ or $q = 0$, $B(p, q)$ is NaN
  if the other operand is a nonpositive integer (where $\Gamma(\text{other})$
  and $\Gamma(p + q)$ both have poles, or both factors have poles at $0$) and
  $\pm\infty$ signed as the zero otherwise (since $\Gamma(p)\Gamma(q)/\Gamma(p + q) = (1/p)(1 + O(p))$
  near $p = 0$ for every non-integer $q < 0$ as well as $q > 0$).
- **Negative integers:** At a negative integer $p = -m$ ($m \ge 1$), the pole of
  $\Gamma(p)$ cancels against $\Gamma(p + q)$ if and only if $q = n$ is a
  positive integer with $1 \le n \le m$, where the residue ratio gives
  $B(-m, n) = (-1)^{n}\Gamma(n)\Gamma(m - n + 1)/\Gamma(m + 1) = (-1)^{n}B(n, m - n + 1)$:
  `CompleteBeta` forms $m - n + 1$ in exact double words (`TwoSum` of $-p$ and $-q$,
  then $+1$) and evaluates `Beta::sorted` with `Beta::parity(n)`. Every other
  finite $q$ beside $p = -m$ gives NaN; $q = +\infty$ beside non-integer
  $p < 0$ gives $\pm\infty$ with the sign of $\Gamma(p)$, namely
  $(-1)^{\lfloor -p\rfloor + 1}$, and NaN at integer $p \le -1$ or $p = -\infty$.
- **Zeros of $1/\Gamma(p + q)$:** When neither $p$ nor $q$ is a nonpositive
  integer while $p + q$ is a nonpositive integer, $\Gamma(p)$ and $\Gamma(q)$
  are finite and $1/\Gamma(p + q) = 0$, so $B(p, q) = +0$. Splitting
  $p = r_{p} + f_{p}$ and $q = r_{q} + f_{q}$ into integer and exact fractional
  parts makes $p + q \in \mathbb{Z}$ equivalent to $f_{p} + f_{q} \in \lbrace -1, 0, 1\rbrace$
  with zero TwoSum residual, detected without overflow or precision loss.

## Reflection identities

For non-integer $p < 0$ and $s = p + q$ not a nonpositive integer, Euler's
reflection $\Gamma(z)\Gamma(1 - z) = \pi/\sin(\pi z)$ (DLMF 5.5.3) reduces
$B(p, q)$ to a positive beta value in three cases:

$$
B(p, q) = \frac{\pi}{q\sin(\pi p)\thinspace B(1 - p, s)}
\qquad (q > 0,\quad s > 0),
$$

$$
B(p, q) = \frac{\sin(\pi s)}{\sin(\pi p)}\thinspace B(q, 1 - s)
\qquad (q > 0,\quad s < 0),
$$

$$
B(p, q) = \frac{\pi\sin(\pi s)}{\sin(\pi p)\sin(\pi q)\thinspace(1 - s)B(1 - p, 1 - q)}
\qquad (p \le q < 0).
$$

## Exact reductions and sine logarithm

- **Fractional parts and parity.** On the fast reflection path
  ($|p|, |q| < 2^{51}$), $(x + \text{SHIFT}) - \text{SHIFT}$ rounds $x$ to the
  nearest integer $r_{x}$ with bit 0 of $x + \text{SHIFT}$ holding the parity
  of $r_{x}$, and $f_{x} = x - r_{x} \in [-1/2, 1/2]$ is exact. On the cold
  reflection path, `trunc(x)` gives $r_{x}$ and $f_{x} = x - r_{x} \in (-1, 1)$
  exactly (for $|q| \ge 2^{53}$, $q$ is an even integer, so $f_{q} = 0$ and
  parity $0$). Both paths share the three-branch reflection assembly in
  `reflected_core`. Then $\sin\pi(p + q) = (-1)^{r_{p} + r_{q}}\sin\pi(f + f_{l})$
  where $(f, f_{l}) = \operatorname{TwoSum}(f_{p}, f_{q})$ is exact with
  $|f| \le 2$ and $|f_{l}| \le \tfrac{1}{2}\operatorname{ulp}(f) \le 2^{-52}$.
- **Sine logarithm (`Beta::sine_logarithm`).** `Angle::half_turns` at $f$
  (`sine.md`) returns $\sin\pi f$ and $\cos\pi f$ within $0.00613u$ (`Fma`) or
  $0.00743u$ (`Dekker`). For a single-word $f$ ($f_{l} = 0$), `Fast2Sum`
  normalizes the sine pair directly. For a double-word $f + f_{l}$,
  $\sin\pi(f + f_{l}) = \sin\pi f + \pi f_{l}\cos\pi f + O(f_{l}^2)$ with
  $|f_{l}|^2 \le 2^{-104}$: `scale_double` forms $\pi f_{l}$ to 106 bits and
  `double_product` multiplies by the cosine double word before `double_sum`
  and `fast_two_sum`. Even when $f \in \lbrace -1, 0, 1\rbrace$
  ($\sin\pi f = 0$, $\cos\pi f = \pm 1$, $f_{l} \ne 0$), this preserves full
  double-word accuracy of $\pi f_{l}$, keeping $\ln|\sin\pi(f + f_{l})|$ via
  `Reduction::extended_sum` within $2^{-58.6}$ absolutely over $|\ln|S|| \le 40$
  (`beta.py`).
- **Complement and sum arguments.** On the fast reflection path
  ($|p|, |q| \ge 2^{-960}$), every nonzero sum $s = p + q$ satisfies
  $|s| \ge 2^{-1012} > 2^{-1022}$, so $s$ is normal and enters `Reduction::new`
  without subnormal scaling; when $|p| < 2^{-960}$ and $|q| \ge 2^{-960}$
  ($p < 0$), $B(p, q) = (1/p)(1 + O(|p|\thinspace|\psi(q)|))$ enters
  `Beta::tiny` (`beta.md`). $1 - p$, $1 - q$, and
  $1 - s = (1 - s_{h}) + (e_{1} - s_{l})$ are formed by `TwoSum` within $2u^2$
  relative. Whenever $\ln|B(p, q)| \in [-746, 710]$, every binary64 non-integer
  operand has $|\ln|\sin\pi x|| \le 38$, so the positive beta term satisfies
  $|\ln B_{\text{pos}}| \le 790$ on the fast path and $\le 1405$ on the cold
  path (`beta.py`).

## Error sums and bounds

`beta.py` sums the absolute errors of `LOG_PI` ($2^{-112.68}\ln\pi$), up to
three `sine_logarithm` calls, $\ln q$ or $\ln(1 - s)$, `Beta::positive` /
`Beta::sorted`, and the `TwoSum` chain, then applies `Power::exponential_wide`:

| Path | `Fma` | `Dekker` |
|---|---|---|
| fast reflection | $2^{-56.89}$ | $2^{-56.57}$ |
| cold reflection | $2^{-56.12}$ | $2^{-56.12}$ |
| binary32 reflection | $2^{-35.13}$ | $2^{-35.13}$ |

Before the final rounding, the worst binary64 relative error is $2^{-56.128} < 2^{-56}$,
giving at most $0.5 + 2^{53} \cdot 2^{-56.128} < 0.5 + 2^{-3}$ ULP, and for
subnormal results $0.5 + \tfrac{1}{2}(0.5 + 2^{-3.128}) = 0.807 < 0.75 + 2^{-4}$
subnormal ulps. In binary32 (`fast32` on $\pm[2^{-14}, 2^{14})$), $1 - p$,
$1 - q$, and $p + q$ are exact in binary64, and `sine_cosine_binary32`,
`evaluate32`, `positive32`, and `exponential32` keep the relative error below
$2^{-35.13}$, within $0.5 + 2^{24} \cdot 2^{-35.13} < 0.5 + 2^{-11}$ binary32 ULP.
