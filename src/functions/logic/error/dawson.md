# Dawson's integral and the imaginary error function

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers; subnormal bounds are in ulps of the
subnormal grid. `dawson.py` generates the tables and certifies the
approximation errors, the thresholds, and the error sums below; `gaussian.md`
gives the shared steps.

| Function | binary64 | binary32 |
|---|---|---|
| `dawson` | $\le 0.5 + 2^{-6}$ ULP, subnormal results included | $\le 0.5 + 2^{-14}$ ULP |
| `erfi` | $\le 0.5 + 2^{-4}$ ULP | $\le 0.5 + 2^{-16}$ ULP |

$D(x) = e^{-x^2}\int_{0}^{x} e^{t^2}dt$ (Abramowitz and Stegun, *Handbook of
Mathematical Functions*, 7.1.17) and
$\operatorname{erfi} x = \tfrac{2}{\sqrt\pi}\int_{0}^{x} e^{t^2}dt = \kappa e^{x^2}D(x)$,
$\kappa = 2/\sqrt\pi$. Both are odd; the kernels evaluate $a = |x|$ and copy
the sign of $x$. $D$ increases to its maximum $0.5410\ldots$ at the root
$x_{0} \in [0.9241388730, 0.9241388731]$ of $2xD(x) = 1$ ($D' = 1 - 2xD$) and
decreases after it.

## Special values and thresholds

- NaN gives NaN; $\pm 0$ is kept; $D(\pm\infty) = \pm 0$ and
  $\operatorname{erfi}(\pm\infty) = \pm\infty$.
- Binary64 $a < 2^{-900}$: $D(x) = x(1 - \delta)$ with
  $0 \le \delta \le 2x^2/3 < 2^{-1799}$, so $x$ is the rounded value;
  $\operatorname{erfi} x = \kappa x(1 + \delta)$ with $0 \le \delta < 2^{-1799}$,
  and the kernel rounds $(c_{0} + c_{0,l})x$ once (`scaled.md`), with
  $|c_{0} + c_{0,l} - \kappa| \le 2^{-65.14}\kappa$ (`ERFI_ODD` at $s = 0$): within
  $0.5 + 2^{-12}$ ULP, subnormal results included.
- `OVERFLOW` ($O \approx 26.714$) is the least binary64 $a$ with
  $\operatorname{erfi} a$ at or above the overflow threshold $\Omega$; both
  operands next to the crossing keep $\operatorname{erfi}$ farther than a
  relative $2^{-56}$ from $\Omega$, and those of binary32 (near $9.568$)
  farther than $2^{-40}$ from $\Omega_{32}$.

## Partition

| $a$ | $D$ | $\operatorname{erfi}$ |
|---|---|---|
| $[2^{-900}, 1/4)$ | `Gaussian::odd`, `DAWSON_ODD` | `Gaussian::odd`, `ERFI_ODD` |
| $[1/4, 26)$ | `Gaussian::binade`, `DAWSON_TABLE` | $\kappa D$ times $e^{x^2}$, `Gaussian::product` |
| $[26, 32)$ | `Gaussian::binade` | to $O$: `Gaussian::cold`; $\pm\infty$ beyond |
| $[32, 2^{900})$ | asymptotic series | |
| $[2^{900}, \infty]$ | $1/(2a)$ rounded once | |

## Approximations

As in `erf.md` (interpolants at Chebyshev nodes, the first two coefficients
as double words in binary64):

- `DAWSON_ODD`, `ERFI_ODD`: degree 7 in $s \in [0, 1/16]$ for
  $D(\sqrt s)/\sqrt s = \sum_{n} (-2s)^n/(2n + 1)!!$ and
  $\operatorname{erfi}(\sqrt s)/\sqrt s = \kappa\sum_{n} s^n/(n!(2n + 1))$;
- `DAWSON_TABLE`: for $[2^e(1 + i/16), 2^e(1 + (i + 1)/16))$, row
  $16(e + 2) + i$, $e = -2, \dots, 4$, degree 10 in $t \in [-h, h]$,
  $h = 2^{e - 5}$, starting at $1/4$ (`gaussian.md`, `base` the word of $1/4$);
- binary32: `DAWSON_ODD32`, `ERFI_ODD32` (degree 5), and `DAWSON_TABLE32`
  (degree 8) on eight intervals per binade from $1/4$, $h = 2^{e - 4}$.

`dawson.py` bounds $\max|p - f|$ as `erf.py` does, with 40 terms at the
middle and the Cauchy estimate on the disk of radius 3, where
$|D(z)| \le |z|e^{(\operatorname{Im} z)^2}$: along the segment from 0 to $z$,
$|e^{-z^2(1 - \tau^2)}| = e^{-(1 - \tau^2)\operatorname{Re}(z^2)} \le e^{(\operatorname{Im} z)^2}$.
The odd series are alternating with decreasing terms, or of positive terms
decreasing by more than a factor 2. Relative to the least value of $f$ on the
interval (the ends, and $D(x_{0})$ for the largest value of the row that holds
$x_{0}$):

| Table | `DAWSON_ODD` | `ERFI_ODD` | `DAWSON_TABLE` | `DAWSON_ODD32` | `ERFI_ODD32` | `DAWSON_TABLE32` |
|---|---|---|---|---|---|---|
| $\max\vert p - f\vert/f$ | $2^{-62.38}$ | $2^{-65.14}$ | $2^{-61.11}$ | $2^{-45.96}$ | $2^{-48.08}$ | $2^{-38.74}$ |

**Asymptotic series.** With $I(x) = \int_{0}^{x} e^{t^2}dt$ and
$J_{k}(x) = \int_{1}^{x} e^{t^2}t^{-2k}dt$, integration by parts gives
$J_{k} = e^{x^2}/(2x^{2k + 1}) - e/2 + \tfrac{2k + 1}{2}J_{k + 1}$,
so with $c_{n} = (2n - 1)!!/2^n$

$$
D(x) = \frac{1}{2x}\sum_{n < N}\frac{c_{n}}{x^{2n}} + e^{-x^2}C_{N} + c_{N}e^{-x^2}J_{N}(x),
$$

$C_{N}$ a constant below $e\sum_{n \le N}c_{n}$. On $[1, x/2]$ the integrand of
$J_{N + 1}$ is below $e^{x^2/4}$, and on $[x/2, x]$ $t^{-2} \le 4/x^2$, so
$J_{N + 1} \le (4/x^2)J_{N} + (x/2)e^{x^2/4}$ and

$$
0 \le c_{N}e^{-x^2}J_{N}(x) \le \frac{1}{2x}\cdot\frac{c_{N}x^{-2N}}{1 - 2(2N + 1)/x^2} + c_{N}(2N + 1)xe^{-3x^2/4}.
$$

From $x = 32$ ($r = 1/x^2 \le 2^{-10}$), relative to $1/(2x)$ the remainder is
below $2^{-66.9}$ for $N = 8$ (binary64) and $2^{-45.0}$ for $N = 5$
(binary32), the exponential terms below $2^{-700}$. The coefficients
$c_{n}$ are exact binary64 values.

## Binary64 paths

- **Rows.** `Gaussian::binade` from $1/4$; below 32 the row is at most 111.
- **Asymptotic.** $v = \operatorname{RN}(1/a)$, $r = \operatorname{RN}(v^2)$
  within $3.01u$, $Q(r) = \sum_{n = 1}^{7} c_{n}r^{n - 1}$ by Horner in $r^2$
  over the pairs, $q = v/2 = \operatorname{RN}(1/(2a))$ (exact halving) with
  the exact remainder $\rho = 1/2 - qa$ (`exact_mul_add`, $|\rho| \le u/2$),
  and the result
  $\operatorname{RN}\bigl(q + \operatorname{RN}(\operatorname{RN}((r/2)Q + \rho)v)\bigr)$:
  without roundings $q + ((r/2)Q + \rho)/a = (1 + rQ)/(2a)$.
- **$\operatorname{erfi}$.** $\kappa(h + l)$ as $g + g_{l}$: $g + \epsilon = \kappa h$
  exactly, $g_{l} = \operatorname{RN}(\kappa l + \operatorname{RN}(\kappa_{l}h + \epsilon))$,
  with $\kappa + \kappa_{l}$ the double word of $\kappa$ (error below
  $u^2\kappa$) and $\kappa_{l}l$, at most $u\kappa|l|$, not formed. Then
  `Gaussian::product` with $y = x^2$ and $G = \kappa D$, summed on 8 pieces of
  each row with the least and largest $D$ of the piece. Below 26, $x^2 < 676$
  gives $m \le 976$: the scale, the products ($g \ge \kappa D(1/4) > 1/4$), and
  the result are finite and normal. From 26 to $O$ `ExtremeImaginary` calls
  `Gaussian::cold` (`Fma` or `Dekker`) and rounds once, to $\pm\infty$ where
  the exact sum does.

Relative errors before the last rounding (`dawson.py`):

| Path | `Fma` | `Dekker` |
|---|---|---|
| $D$, odd series | $2^{-59.75}$ | $2^{-59.44}$ |
| $D$, `DAWSON_TABLE` | $2^{-59.72}$ | $2^{-59.50}$ |
| $D$, asymptotic | $2^{-60.97}$ | $2^{-60.80}$ |
| $\operatorname{erfi}$, odd series | $2^{-61.37}$ | $2^{-61.03}$ |
| $\operatorname{erfi}$, rows | $2^{-58.07}$ | $2^{-57.64}$ |

By the binade argument of `quotient.md`: $D$ within
$0.5 + 2^{-6.44} < 0.5 + 2^{-6}$ ULP and $\operatorname{erfi}$ within
$0.5 + 2^{-4.64} < 0.5 + 2^{-4}$ ULP. Subnormal $D$ results come from
$a < 2^{-900}$ (exact) and $a > 2^{1021}$ (one division).

## Binary32

The operand is widened and the binary64 value narrowed once (`product.md`):

- $D$: `Gaussian::odd32` below $1/4$, `Gaussian::binade32` on
  `DAWSON_TABLE32` below 32, and from 32 the series to $n = 4$ over $2a$
  ($\pm 0$ at $\pm\infty$);
- $\operatorname{erfi}$: `Gaussian::odd32` on `ERFI_ODD32` below $1/4$, then
  $\operatorname{RN}(\operatorname{RN}(\kappa\hat E)\hat D)$ with $\hat E$ from
  `Power::exponential32` at $a^2 < 100$ below 10, and $\pm\infty$ from 10,
  where $\operatorname{erfi} 10 > 2^{140}$.

The binary64 values are within $2^{-38.74}$ ($D$) and $2^{-40.44}$
($\operatorname{erfi}$) of the exact ones, so the results are within
$0.5 + 2^{-14.74} < 0.5 + 2^{-14}$ and $0.5 + 2^{-16.44} < 0.5 + 2^{-16}$
binary32 ULP, subnormal binary32 results included.
