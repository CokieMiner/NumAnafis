# Gamma function and the logarithm of its magnitude

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers. This file proves the kernels of
`gamma.rs`, which take $x > -1/2$ and dispatch $x \le -1/2$ to
`gamma_reflection.rs` (`gamma_reflection.md`). `gamma.py` generates the
tables and certifies the approximation errors, the thresholds, and the error
sums of both proofs.

| Function, $x > -1/2$ | binary64 | binary32 |
|---|---|---|
| `gamma` | $\le 0.5 + 2^{-5}$ ULP | $\le 0.5 + 2^{-15}$ ULP |
| `lgamma` | $\le 0.5 + 2^{-8}$ ULP | $\le 0.5 + 2^{-18}$ ULP |

With `gamma_reflection.md`, over the whole domain:

| Function | binary64 | binary32 |
|---|---|---|
| `gamma` | $\le 0.5 + 2^{-4.5}$ ULP; subnormal results $\le 0.75 + 2^{-5}$ | $\le 0.5 + 2^{-15}$ ULP |
| `lgamma` | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-13}$ ULP |

`gamma` is $\Gamma(x)$ and `lgamma` is $\ln|\Gamma(x)|$ (DLMF 5.2.1). The
kernels use three identities:

$$
\ln\Gamma(x) = (x - 1)(x - 2)R(x),\qquad
\Gamma(x + 1) = x\Gamma(x),
$$

$$
\ln\Gamma(x) = \bigl(x - \tfrac12\bigr)\ln x - x + \ln\sqrt{2\pi} + \mu(x),
\qquad
\mu(x) = \sum_{k \ge 0} c_{k}x^{-2k - 1},
\qquad
c_{k} = \frac{B_{2k + 2}}{(2k + 2)(2k + 1)},
$$

where $R(x)$ is analytic and positive on $[1/2, 8)$ with $R(1) = \gamma$ and
$R(2) = 1 - \gamma$ (giving exact zeros at $1$ and $2$), and for real $x > 0$
the rest of Stirling's series after any term has the sign of the first omitted
term and at most its magnitude (DLMF 5.5.1, 5.11.1, 5.11.ii).

Binary32 operands are widened and evaluated in binary64 single words: the
reductions of `log.rs` and `exp.rs` are binary64, and the windows of the
negative zeros (`gamma_reflection.md`) need a relative error near $2^{-40}$.

## Special values and thresholds

- NaN gives NaN. $\Gamma(\pm 0) = \pm\infty$, $\Gamma(+\infty) = +\infty$,
  $\ln|\Gamma(\pm 0)| = \ln\Gamma(+\infty) = +\infty$, and $\ln\Gamma$ is $+0$
  at 1 and 2.
- `OVERFLOW` and `LOG_OVERFLOW` ($O \approx 171.6244$, $O_{L} \approx 2.56 \cdot 10^{305}$)
  are the least binary64 values with $\Gamma$, respectively $\ln\Gamma$, at
  or above the overflow threshold $\Omega$; both functions increase there, and
  the values at $O$ and at its predecessor lie farther than a relative
  $2^{-56}$ from $\Omega$. `OVERFLOW32` and `LOG_OVERFLOW32` ($35.040$,
  $4.09 \cdot 10^{36}$) are the binary32 ones, with a margin of $2^{-40}$ from
  $\Omega_{32}$. The values computed below have smaller relative errors, so a
  finite result is returned below each threshold and $+\infty$ from it.
- `LIMIT` = 169: $\ln\Gamma(169) < 700$, and $\ln\Gamma(O) < 709.8$.

### Binary64 near zero

For $0 < |x| < 2^{-960}$ (`NEAR_ZERO`), the recurrence and the Cauchy bound
on $|\Gamma(1 + x) - 1|/|x|$ below give $|\Gamma(x) - 1/x| < 10$. The exact
magnitude exceeds $2^{959}$ ($\operatorname{ulp} \ge 2^{907}$), so
$\operatorname{RN}(1/x)$ gives at most $0.5 + 2^{-903}$ ULP by the binade
argument of `quotient.md`.

The adjacent magnitudes $2^{-1024}$ and $2^{-1024} + 2^{-1074}$ have
reciprocals $2^{1024}$ and $2^{1024}/(1 + 2^{-50})$. Both lie farther than
$10$ from the overflow midpoint $\Omega = 2^{1024} - 2^{970}$, on opposite
sides, so the additive correction does not change the overflow boundary.

On the same domain, $|\Gamma(1 + x) - 1| < 10|x| < 2^{-956}$ gives
$|\ln\Gamma(1 + x)| < 20|x| < 2^{-955}$, while $|\ln|x|| > 960\ln 2 > 665$.
Thus $-\ln|x|$ agrees with $\ln|\Gamma(x)|$ within a relative $2^{-964}$,
and `Reduction::extended` (`Dekker`, relative error $\le 2^{-68.36}$,
`pow.md`) returns its leading word within $0.5 + 2^{-15.35}$ ULP.

For $2^{-960} \le |x| < 1/2$, $L = \ln\Gamma(1 + x) \in [-0.1216, 0.5725]$
keeps the exponential scale $2^{m}T$ below $2$, so the quotient estimate has
magnitude less than $2^{961}$. Its product with Dekker's splitter
$2^{27} + 1$ is finite, every `two_product` in `Gamma::shifted` and
`Gamma::quotient` has exponent sum at least $-963 > -970$, and any underflow
of $x^2$ or $r^2$ (for $|x| < 2^{-511}$) adds at most $2^{-1074} \ll u^2|x|$,
so the compensated quotient applies with either multiplier.

## Partition

Binary64, with $L = \ln\Gamma$ as an unevaluated sum $H + T$:

| Operands | `lgamma` | `gamma` |
|---|---|---|
| $1/2 \le x < 8$ | $(x - 1)(x - 2)R(x)$ | $e^{L}$ |
| $0 < \vert x\vert < 2^{-960}$ | $-\ln\vert x\vert$ (`Dekker`) | $1/x$ |
| $2^{-960} \le \vert x\vert < 1/2$ | $\ln\Gamma(1 + x) - \ln\vert x\vert$ | $e^{\ln\Gamma(1 + x)}/x$ |
| $8 \le x < 169$ | Stirling | $e^{L}$ |
| $169 \le x < O$ | Stirling | $e^{L}$ by `Power::limit` (`Dekker`) |
| $O \le x < 2^{900}$ | Stirling | $+\infty$ |
| $x \ge 2^{900}$ | scaled Stirling (`Dekker`) to $O_{L}$ | |
| $x \le -1/2$ | `gamma_reflection.md` | `gamma_reflection.md` |

Binary32 uses its own near-zero polynomial and overflow thresholds.

## Approximations

Each table holds interpolants at the Chebyshev nodes of its interval, each
coefficient the nearest binary64 value of the interpolant's, the leading ones
as double words (the nearest binary64 value and the nearest of the rest).
`gamma.py` bounds $\max|p - f|$ by the expansion of $f$ at the middle to 30
terms, the rest by Cauchy's estimate on a circle covered by complex balls, and
the difference on 32 pieces by its expansion at their middles:

- `GAMMA_TABLE`: for $[2^e(1 + i/16), 2^e(1 + (i + 1)/16))$, row
  $16(e + 1) + i$, $e = -1, \dots, 2$, degree 10 in $t \in [-h, h]$ for
  $R(c + t)$, $c$ the middle, $h = 2^{e - 5}$, $a_{0}$ and $a_{1}$ double words.
  $R$ is analytic on $\operatorname{Re} z > 0$ (the singularities of
  $\ln\Gamma$ are at $0, -1, \dots$; those at 1 and 2 are removable); the circle
  about $c$ has radius $c/2$, $3c/8$, $5c/8$, or $c/4$, at least $c/16$ from 1
  and 2. On $[-h, h]$ widened by $2^{-40}h$: $|p - R| \le 2^{-65.21}R$.
  Binary32 takes $a_{0}, \dots, a_{7}$ in single words: $2^{-43.16}R$.
- `GAMMA_STIRLING`: $c_{0}, \dots, c_{11}$, $c_{0}$ a double word, against the
  exact rationals; binary64 sums to $c_{11}$ (rest at most $|c_{12}|x^{-25}$),
  binary32 to $c_{4}$ (rest at most $|c_{5}|x^{-11}$).

## Exact steps

- **Rows.** For $s \in [1/2, 8)$ the word of $s$ shifted by 48, less
  `0x3fe0`, is the row, and the word with its four leading fraction bits and
  the next bit set is $c$; $t = s - c$ is exact, $|t| \le h$, and
  $|a_{1}h| < a_{0}/16$ on every row. `Gamma::row` forms
  $H = \operatorname{RN}(a_{0} + \operatorname{RN}(a_{1}t))$ by Fast2Sum on
  the exact product, and $T$ from the product's error, $a_{0,l}$, $a_{1,l}t$,
  and $t^2$ times the Estrin value of $a_{2}, \dots, a_{10}$; with a low word
  $s_{l}$ of the operand, $T$ gains $(a_{1} + 2a_{2}t)s_{l}$, and the terms
  left out, $s_{l}\sum_{i \ge 3} ia_{i}t^{i - 1}$, $a_{1,l}s_{l}$, and the
  second order in $s_{l}$, join the error.
- **Factors.** On $[1/2, 8)$, $x - 1$ is exact, and $x - 2$ from 1 on;
  below 1, $x - 2$ is a Fast2Sum double word. For $|x| < 1/2$, $1 + x$ and
  $x - 1$ are Fast2Sum double words. The product of the factors is
  `two_product` with the low word of the second factor joined by one
  operation: within $3u^2$ (`Dekker` $4u^2$), its low word below $2.01u$.
- **Stirling.** $x - 1/2$ is exact below $2^{52}$ and a Fast2Sum double word
  above; $(x - 1/2)\ln x > 1.9x$ makes the difference with $x$ a Fast2Sum,
  $\ln\sqrt{2\pi} > 0.91$ exceeds $\mu \le 1/96$, and the difference exceeds
  the sum $\ln\sqrt{2\pi} + \mu$. $1/x$ is corrected by its exact remainder:
  the pair is within $9.1u^2/x$ of $1/(x + x_{l})$. Alone (`Gamma::correction`),
  for $x \ge 8$ and $|x_{l}| \le ux$, the double word of $\mu$ is within
  $2^{-60.6}/x$ of $\mu(x + x_{l})$ for both multipliers (`gamma.py`: every
  term of $x$ times the error, the first omitted term $c_{12}x^{-25}$ included,
  decreases in $x$, and the sum at 8 is $2^{-63.69}$).
- **Exponentials.** $e^{L}$ normalizes $H + T$ by Fast2Sum, so that
  $|T| \le u|H| < 2^{-42}$, and runs `Power::reduce_sum` (`pow.md`); `quotient`
  divides the scale by $x$ through its exact remainder.

## Error sums

`gamma.py` propagates the magnitude and the error of every operation (each
rounding adds $u$ times the bound on its operand plus the propagated error;
`Dekker` rounds every product first). The approximation errors above, the
extended logarithm of `pow.md` ($\varepsilon \le 2^{-68.72}$, with a low word
$2^{-68.71}$, `Dekker` $2^{-68.36}$), the exponential of a
double word ($\delta_{e} \le 0.005665u$, `Dekker` $0.008403u$), and the
binary32 logarithm and exponential of `log.md` and `exp.md` ($2^{-43.06}$,
$2^{-42.1}$) enter as stated there.

**Binary64 `lgamma`.** The relative error $\delta$ before the last rounding:

| Path | `Fma` | `Dekker` |
|---|---|---|
| $[1/2, 8)$ | $2^{-61.40}$ | $2^{-61.09}$ |
| $2^{-960} \le \vert x\vert < 1/2$ | $2^{-61.97}$ | $2^{-61.75}$ |
| Stirling, against $\ln\Gamma(a)$ on intervals $[a, b]$ | $2^{-66.20}$ | $2^{-66.05}$ |
| from $2^{900}$ | $2^{-68.36}$ | $2^{-68.36}$ |

- $2^{-960} \le |x| < 1/2$: $\ln\Gamma(1 + x)$ is within an absolute $\eta$ and at most
  $0.5725$ in magnitude, $\ln\Gamma(1 + x) \ge -0.1216$, and
  $\ln|\Gamma(x)| = \ln\Gamma(1 + x) - \ln|x|$ by Fast2Sum
  ($|\ln|x|| \ge \ln 2$). The error over the least value $\ell - 0.1216$,
  $\ell = |\ln|x||$, falls as $\ell$ grows: it is taken at $\ell = \ln 2$.

**Binary64 `gamma`.** The relative error before the last rounding,
$(e^{\eta} - 1)(1 + \delta_{e}) + \delta_{e}$ for an absolute error $\eta$ of $L$
(`pow.md`), with the quotient by $x$ ($|t| \le 0.0027113$: within
$(|t| + 2.01u)(2u)/(1 - |t|)$, `Dekker` $4u$):

| Path | `Fma` | `Dekker` |
|---|---|---|
| $[1/2, 8)$ | $2^{-59.20}$ | $2^{-58.78}$ |
| $2^{-960} \le \vert x\vert < 1/2$ | $2^{-59.32}$ | $2^{-58.58}$ |
| $8 \le x < O$ (`Dekker` from 169) | $2^{-58.09}$ | $2^{-58.09}$ |

**Binary32.** The binary64 value's relative error (the rows to degree 7 and
Stirling to $c_{4}$), for both multipliers:

| Path | `lgamma` | `gamma` |
|---|---|---|
| $[1/2, 8)$ | $2^{-43.15}$ | $2^{-39.74}$ |
| $\vert x\vert < 1/2$ (logarithmic path) | $2^{-42.46}$ | $2^{-41.74}$ |
| Stirling | $2^{-45.06}$ | $2^{-41.03}$ |

For $0 < |x| \le h = 2^{-5}$, `gamma` uses the degree-eight Taylor polynomial
of $\Gamma(1+x)$ divided by $x$. On $|z| = \rho = 7/8$ the defining integral
gives $|\Gamma(1+z)| \le \Gamma(1+\operatorname{Re} z) < 8$ by log-convexity
and the endpoint bounds. Cauchy's estimate bounds the omitted terms by
$8(h/\rho)^9/(1-h/\rho)$. The same estimate gives
$|\Gamma(1+x)-1|/|x| \le 8/(\rho-h) < 10$, and the tangent bound for
$\ln\Gamma$ gives $\Gamma(1+x) \ge e^{-h}$. `gamma.py` adds the rounding of the
coefficients, the two Estrin blocks, and the division for both multipliers.
The resulting relative error is less than $2^{-40}$. The adjacent
binary32 magnitudes $2^{-128}$ and $2^{-128}+2^{-149}$ straddle the overflow
midpoint even with the additive correction of $10$ and the evaluation error.

## Bounds

By the binade argument of `quotient.md` a binary64 result is within
$0.5 + 2^{53}\delta$ ULP: $0.5 + 2^{-8.09} < 0.5 + 2^{-8}$ for `lgamma` and
$0.5 + 2^{-5.09} < 0.5 + 2^{-5}$ for `gamma` here, and with
`gamma_reflection.md` $0.5 + 2^{-7.26} < 0.5 + 2^{-7}$ and
$0.5 + 2^{-4.59} < 0.5 + 2^{-4.5}$ over the whole domain. Narrowing a binary64
value within relative $\delta$ gives at most $0.5 + 2^{24}\delta$ binary32 ULP,
also for subnormal binary32 results (`product.md`): here
$0.5 + 2^{-18.46}$ for `lgamma` and $0.5 + 2^{-15.74}$ for `gamma`; over the
whole domain $0.5 + 2^{-13.05}$ and $0.5 + 2^{-15.74}$.
