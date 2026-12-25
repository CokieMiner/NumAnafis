# Real Riemann zeta function

Errors are in ulps of the exact value (`multiplier.md` notation, $u = 2^{-53}$,
$u_{32} = 2^{-24}$) for both multipliers (`Fma` and `Dekker`). Every table
word, Cauchy remainder, threshold, and rounding sum is certified in interval
arithmetic by `zeta.py`.

| Format | Bound |
|---|---|
| binary64 (`Fma`) | $\le 0.5 + 2^{-3.24}$ ULP |
| binary64 (`Dekker`) | $\le 0.5 + 2^{-3.19}$ ULP |
| binary32 (`Fma` / `Dekker`) | $\le 0.5 + 2^{-10.78}$ ULP |

All bounds hold over every finite and special operand, with exact signs
throughout.

## Special values and thresholds

- $\zeta(+\infty) = 1$, $\zeta(-\infty) = \mathrm{NaN}$, and
  $\zeta(\mathrm{NaN}) = \mathrm{NaN}$. At the simple pole $x = 1$, the
  one-sided limits have opposite signs ($\mp\infty$ as $x \to 1^{\mp}$), so
  $\zeta(1) = \mathrm{NaN}$.
- **Unit rounding:** $\zeta(54) - 1 < 2^{-53} = \tfrac{1}{2}\operatorname{ulp}(1)$
  and $\zeta(25) - 1 < 2^{-24} = \tfrac{1}{2}\operatorname{ulp_{32}}(1)$, so
  returning $1$ on $[54, +\infty]$ (binary64) and $[25, +\infty]$ (binary32) is
  correctly rounded.
- **Trivial zeros:** $\zeta(-2m) = +0$ for every integer $m \ge 1$. Every
  binary64 operand $x \le -2^{53}$ and every binary32 operand $x \le -2^{24}$
  is an even integer and returns $+0$.
- **Negative reflection envelope and overflow:** For $x < 0$, the functional
  equation factors $\zeta(x)$ into a strictly positive envelope and a sine:

$$
\zeta(x) = F(x)\sin\Bigl(\frac{\pi x}{2}\Bigr), \qquad
F(x) = 2^{x}\pi^{x - 1}\Gamma(1 - x)\zeta(1 - x) > 0.
$$

  Every non-even floating-point operand $x \le -270$ (binary64) or $x \le -70$
  (binary32) overflows to $\pm\infty$ with the sign of $\sin(\pi x/2)$.
  Specifically, `zeta.py` certifies that $|\zeta(x)|$ already exceeds
  $2^{10}\Omega_{64}$ at $-270 + \operatorname{ulp}(270)$ and exceeds
  $1.5\thinspace\Omega_{32}$ at $-70 + \operatorname{ulp_{32}}(70)$ (where
  $\Omega_{64}$ and $\Omega_{32}$ are the format overflow thresholds). Because
  $F(-2m - 2)/F(-2m) > 1800$ while floating-point spacing at most doubles with
  each binade, every non-even float below $-270$ (or $-70$) overflows with a
  large margin.
- **Exact signs on the negative half-line:** Writing $x/2 = k + f$ with
  $k \in \mathbb{Z}$ and $f \in [-1/2, 1/2] \setminus \lbrace 0 \rbrace$, the
  identity $\sin(\pi x/2) = (-1)^{k}\sin(\pi f)$ determines the sign of
  $\zeta(x)$ from the sign of $f$ and the parity of $k$.
- **No subnormals:** The smallest nonzero magnitude over all real binary64 or
  binary32 inputs occurs at the floating-point neighbors of $-6$ and exceeds
  $2^{-62}$ (binary64) and $2^{-34}$ (binary32).

## Domain decomposition

Every region evaluates a strictly positive, strictly negative, or purely
multiplicative representation, so no subtractive cancellation occurs in the
final value.

### Direct interval $[-1, 1/4)$

On $[-1, 1/4)$, $\zeta(x)$ is analytic and satisfies $\zeta(x) < -0.08$.
Forty-one uniform subintervals of width $1/32$ centered at
$c_{j} = (j - 32)/32$ ($j = 0, \dots, 40$, half-width $h = 1/64$) give an exact
offset $t = x - c_{j}$ by Sterbenz's lemma. Binary64 evaluates the degree-8
Chebyshev interpolant (`ZETA_DIRECT`) with double-word $a_{0}, a_{1}$: the
linear product $a_{1}t$ is formed by `TwoProduct`, added to $a_{0}$ by
`Fast2Sum` (since $|a_{0}| > |a_{1}|h(1 + 2u)$ on every subinterval), and the
remaining degree-6 polynomial in $t^{2}$ is evaluated in Estrin form before
joining the low word. At the exact center $c_{32} = 0$, $a_{0} = -1/2$ and
$|a_{0,l}| < 2^{-68}$, yielding exact $-1/2$ for $x = \pm 0$. Binary32
truncates the same table to degree 6 in single-word binary64.

### Deflated pole $[1/4, 2)$

The deflated function $G(x) = (x - 1)\zeta(x)$ ($G(1) = 1$) is entire and
satisfies $G(x) > 0.55$ on $[1/4, 2)$. Twenty-nine uniform subintervals of
width $1/16$ centered at $c_{j} = (j + 4)/16$ ($j = 0, \dots, 28$, $h = 1/32$,
exact center $c_{12} = 1$) evaluate $G(x)$ via a degree-6 Chebyshev interpolant
(`ZETA_POLE`) with double-word $a_{0}, a_{1}$ (degree 4 in binary32). The
offset $d + d_{l} = x - 1$ is exact (`Fast2Sum` on $[1/4, 1)$, Sterbenz on
$[1, 2)$), and the quotient $G(x)/(x - 1)$ is computed by `Multiplier::divide`
from $1/d$ and an exact residual (`multiplier.md`), keeping the exact sign of
$1/(x - 1)$.

### Positive tail $[2, 54)$

On $[2, 54)$, $H(x) = \zeta(x) - 1$ satisfies $0 < H(x) < 0.65$. One hundred
fifty subintervals (32 uniform subintervals per binade across $[2, 32)$ and 22
on $[32, 54)$) tabulate $H$ as degree-9 Chebyshev interpolants (`ZETA_TAIL`)
with double-word $a_{0}, a_{1}$ (degree 6 on $[2, 25)$ in binary32). Because
$0 < H(x) < 1$, the assembly $\zeta(x) = 1 + H(x)$ satisfies the `Fast2Sum`
precondition on every subinterval.

### Deflated negative intervals $(-64, -1)$

On 253 uniform subintervals of width $1/4$ centered at $c_{j} = -1 - j/4$
($j = 0, \dots, 252$, $h = 1/8$), each block of 8 subintervals spans a
length-2 interval containing the unique negative even integer
$e_{j} = -2(\lfloor j/8 \rfloor + 1)$. The deflated quotient

$$
Q_{j}(x) = \frac{\zeta(x)}{x - e_{j}}
$$

is analytic and nonzero on every subinterval, and $d = x - e_{j}$ is exact by
Sterbenz's lemma because $|x|/|e_{j}| \in [1/2, 3/2]$. Binary64 evaluates the
degree-12 Chebyshev interpolant (`ZETA_NEG`) with double-word $a_{0}, a_{1}, a_{2}$
via exact products $a_{1}t$, $t^{2}$, and $a_{2}t^{2}$, two `Fast2Sum` steps,
and an Estrin tail for $t^{3}$, renormalizes $Q_{j}$ into a double word, and
multiplies by $d$ via `TwoProduct`. Adding $+0$ to the final sum turns $-0$ at
$d = 0$ into exact $+0$. Binary32 truncates to degree 9 in single-word
binary64.

### Cold reflection $(-270, -64)$

For $x \in (-270, -64)$ (or $(-70, -64)$ in binary32), $y = 1 - x \ge 65$
satisfies $0 < \ln\zeta(y) < 2^{-64.99}$. Taking logarithms of the functional
equation gives

$$
\ln|\zeta(x)| = \ln\Gamma(1 - x) + x\ln(2\pi) - \ln\pi
+ \ln\Bigl|\sin\frac{\pi x}{2}\Bigr| + \ln\zeta(1 - x).
$$

Omitting $\ln\zeta(1 - x)$ contributes less than $2^{-64.99}$ to the exponent.
Binary64 evaluates $\ln\Gamma(1 - x)$ in double words via Stirling's series
(`gamma.md`), forms $x\ln(2\pi) - \ln\pi$ from the double-word constants
`LOG_TWO_PI` and `LOG_PI`, evaluates $\ln|\sin(\pi x/2)|$ via half-turn angle
reduction (`reduction.md`) and `Reduction::extended_sum` (`log_reduction.md`),
exponentiates once through `Power::exponential_wide` (`exp.md`), and attaches
the exact sign of $\sin(\pi x/2)$. Keeping $\ln|\sin(\pi x/2)|$ inside the
exponent prevents intermediate overflow of $F(x)$ near negative even integers.
Binary32 evaluates the same formula in single-word binary64 via
`CompleteZeta::<true>` (`Fma` or `Dekker`, bounded by the `Dekker` worst case).

## Error budget and certification

For each polynomial subinterval, `zeta.py` bounds the Cauchy remainder of the
exact Taylor series, the Chebyshev approximation error of the rounded
coefficients, every `Fast2Sum` precondition, and the Estrin and double-word
rounding sums for both `Fma` and `Dekker`, dividing by a certified lower bound
on $|\zeta|$, $|G|$, or $|Q_{j}|$. On the cold interval, `zeta.py` grids
$1 - x \in [65, 271]$ and propagates the Stirling, constant, logarithm, and
summation errors through $|e^{\delta} - 1|$ and the `Power::exponential_wide`
bound (`exp.md`).

The worst pre-rounding relative error $\varepsilon$ across each region is:

| Region | binary64 (`Fma`) | binary64 (`Dekker`) | binary32 |
|---|---|---|---|
| Direct $[-1, 1/4)$ | $2^{-56.24}$ | $2^{-56.22}$ | $2^{-38.30}$ |
| Deflated pole $[1/4, 2)$ | $2^{-59.44}$ | $2^{-59.43}$ | $2^{-37.27}$ |
| Positive tail $[2, 54)$ / $[2, 25)$ | $2^{-58.47}$ | $2^{-58.43}$ | $2^{-35.97}$ |
| Negative $(-64, -1)$ | $2^{-56.39}$ | $2^{-56.19}$ | $2^{-37.97}$ |
| Cold $(-270, -64)$ / $(-70, -64)$ | $2^{-57.24}$ | $2^{-57.24}$ | $2^{-34.78}$ |
| **Final-result ULP bound** | **$0.5 + 2^{-3.24}$** | **$0.5 + 2^{-3.19}$** | **$0.5 + 2^{-10.78}$** |

Since a pre-rounding relative error $\varepsilon$ adds at most
$\varepsilon/u$ ULP (binary64) or $\varepsilon/u_{32}$ ULP (binary32) to the
final rounding error of $0.5$ ULP, every finite operand satisfies the headline
bounds.
