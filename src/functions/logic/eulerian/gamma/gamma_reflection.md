# Gamma function and the logarithm of its magnitude below $-1/2$

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers; subnormal bounds are in ulps of the
subnormal grid. This file proves the kernels of `gamma_reflection.rs`, for
$x \le -1/2$; `gamma.md` gives the rows of `GAMMA_TABLE`, Stirling's series,
and the exponential that they share, and `gamma.py` certifies the roots, the
approximation errors, the thresholds, and the error sums below.

| Function, $x \le -1/2$ | binary64 | binary32 |
|---|---|---|
| `gamma` | $\le 0.5 + 2^{-4.5}$ ULP; subnormal results $\le 0.75 + 2^{-5}$ | $\le 0.5 + 2^{-16}$ ULP |
| `lgamma` | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-13}$ ULP |

The kernels use the reflection $\Gamma(x)\Gamma(1 - x) = \pi/\sin\pi x$
(DLMF 5.5.3) and the recurrence $\Gamma(x + 1) = x\Gamma(x)$ (DLMF 5.5.1).
The constant $q$ of a window has three words while the arithmetic stays in
double words: $d = e - q$ must keep a small relative error where $|d|$ falls
to $2^{-51}|q|$.

## Special values and thresholds

- $\Gamma$ is NaN and $\ln|\Gamma|$ is $+\infty$ at the negative integers and
  at $-\infty$; from $-2^{52}$ down (binary32: $-2^{23}$) every value is an
  integer, a pole.
- `LIMIT` = $-164$: $-164 < x$ gives $1 - x < 165$ and $\ln\Gamma(1 - x) < 680$,
  so the scale of $e^{-L}$ is normal.
- Below $-18$, every binary64 $x$ in $(-n - 1, -n)$, $n \ge 18$, has
  $|\Gamma(x)| = \pi/(|\sin\pi x|\Gamma(1 - x)) \le \pi/(2 \cdot n!\operatorname{ulp}(x)) < 0.07$,
  since $\Gamma(1 - x) \ge n!$, $|\sin\pi x| \ge 2\operatorname{dist}(x, \mathbb{Z})$,
  and the ulp is at least $2^{-48}$: $|\ln|\Gamma(x)|| \ge 2.673$.

## Partition

Binary64, with $L = \ln\Gamma(1 - x)$ as an unevaluated sum $H + T$:

| Operands | `lgamma` | `gamma` |
|---|---|---|
| $-18 < x \le -1/2$ | recurrence, rows of $(-3, -2)$, windows | reflection |
| $-164 < x \le -18$ | reflection | reflection |
| $-2^{52} < x \le -164$ | reflection (`CompleteGamma`) | reflection (`CompleteGamma`), `Power::exponential_wide`, $+0$ |

Binary32 takes the rows of $(-3, -2)$ and the windows above $-18$, and the
reflection elsewhere.

## Approximations

- `GAMMA_ZEROS`: $\ln|\Gamma|$ has two zeros in each $(-n - 1, -n)$,
  $2 \le n \le 17$ (from $n = 18$ on they lie within an ulp of the poles, by
  the bound above). For $3 \le n \le 17$, with $x_{0} = P + q$ and $P$ the
  nearer pole, $m = -P$, write

  $$
  G(e) = \ln\Gamma(1 + e) - \sum_{j=1}^{m}\ln(j - e) = \ln|e\Gamma(P + e)|,
  $$

  analytic for $|e| < 1$ by the recurrence. Since $\ln|\Gamma(x_{0})| = 0$,
  $G(q) = \ln|q|$, and with $d = x - x_{0}$

  $$
  \ln|\Gamma(x)| = dS(d) - \ln(1 + d/q), \qquad S(d) = \frac{G(q + d) - G(q)}{d}.
  $$

  The window $[e_{l}, e_{h}]$ of $e = x - P$ is bounded by binary64 values
  beyond the points where $|\ln\Gamma| = 1/8$; the row holds $q$ in three
  words, the window, and the interpolant of degree 10 of $S$ in $d$, $s_{0}$
  and $s_{1}$ double words. `gamma.py` expands $S$ at $d = 0$ (the Taylor
  coefficients of $G$ at $q$, free of the pole at $d = -q$) with the Cauchy
  bound on $|d| = 2/5$: $|p - S| \le 2^{-67.51}S$; binary32 takes
  $s_{0}, \dots, s_{5}$: $2^{-36.36}S$.
- `GAMMA_TWO_ROWS`: on $(-3, -2)$, $|\ln\Gamma| < 1/8$ on all of
  $t = x + 3 \in [3/16, 5/8)$, which holds both zeros $t_{l}$, $t_{r}$
  (`GAMMA_TWO`, three words each). Row $k$ holds the interpolant of degree 13
  in $v \in [-1/2, 1/2]$ of $R_{2}(c + v/32)$,
  $R_{2}(t) = \ln|\Gamma(t - 3)|/((t - t_{l})(t - t_{r})) > 0$,
  $c = (k + 13/2)/32$, $a_{0}, a_{1}, a_{2}$ double words. With
  $\ln|\Gamma(x)| = \ln\pi - \ln(-\sin\pi x) - \ln\Gamma(1 - x)$, $R_{2}$ is
  analytic about $(0, 1)$, the zeros removable; the circle keeps $1/64$ from
  them: $|p - R_{2}| \le 2^{-66.18}R_{2}$; binary32 to degree 9:
  $2^{-40.32}R_{2}$.

The roots come from bisection with the signs at both ends checked; the three
words of $q$, $t_{l}$, $t_{r}$ are within a relative $2^{-150}$ of them.

## Exact steps

- **Reflection.** $y = 1 - x$ is a TwoSum double word; below 8,
  $(y - 1)(y - 2) = x(x + 1)$ with $x + 1$ exact, so the factor is
  `two_product`; from 8 on, Stirling at $y + y_{l}$ with `extended_sum`.
  $\sin\pi x$ comes from `Angle::half_turns` (`sine.md`); its sum, whose low
  part reaches $7.03 \cdot 10^{-4}$ of the high one, is renormalized by
  Fast2Sum. The quotient $\pi/|\sin\pi x|$ (and $\pi e^{-L}/\sin\pi x$) uses
  the correctly rounded quotient of the high words and its exact remainder.
- **Recurrence.** Adding $1.5 \cdot 2^{52}$ rounds $x$ to the nearest integer
  $r$, read from the word, so $f = x - r$ is exact, $|f| \le 1/2$, and the
  count $1 - r \le 19$ of the factors comes from the word. Each $x + j$,
  $0 \le j \le -r$, is a multiple of the ulp of $x$ below $|x|$, so exact; the
  product is a double word with each step's error joined to the low word,
  within $2(1 - r)^2u^2$, and is normalized by Fast2Sum.
- **Windows.** The pole of a window is $r$ and $e = f$; the row is
  $2(1 - r) - 10$ for $f > 0$ and $2(1 - r) - 7$ for $f < 0$ when it exists.
  $e/q_{h} \in [1/2, 2]$ on each window, so $e - q_{h}$ is exact (Sterbenz),
  $(d_{h}, d_{e}) = \text{TwoSum}(e - q_{h}, -q_{m})$ is exact, and
  $d_{l} = \operatorname{RN}(d_{e} - q_{l})$;
  with the rest of $q$ below $u|q_{l}|$, $d$ is within $u(u|d| + |q_{l}|) + u|q_{l}|$.
  On the binary64 grid every $|d|$ is at least the distance from $q$ to the
  grid, at least $2^{-51}|q|$, so this is below $2^{-105.9}|d|$.
  $\rho = d/q$ is a double word within $10u^2$ more.
- **Rows of $(-3, -2)$.** $t = x + 3$ is exact, $32t - 1/2$ too, rounded to
  the nearest integer $j$ by $1.5 \cdot 2^{52}$; $v = 32t - 1/2 - j$ is exact
  with $|v| \le 1/2$ and row $j - 6$. $t - t_{l,h}$ and $t - t_{r,h}$ are
  exact (multiples of $2^{-54}$ below $1/2$). $v^2$ is `two_product`, and
  $a_{0} + a_{1}v + a_{2}v^2$ forms the head by two Fast2Sum on exact
  products ($|a_{1}v| < a_{0}/16$, $|a_{2}v^2| < a_{0}/128$), so that the
  low word, the cubic tail below $2^{-12}a_{0}$, rounds at that magnitude.

## Error sums

`gamma.py` propagates the magnitude and the error of every operation as in
`gamma.md`, with the half-turn sine of `sine.md` ($0.00613u$, `Dekker`
$0.00743u$), the extended logarithm with a low word of `pow.md`
($2^{-68.71}$, `Dekker` $2^{-68.36}$), and `ln_1p` of `log.md`.

**Binary64 `lgamma`.** The relative error $\delta$ before the last rounding:

| Path | `Fma` | `Dekker` |
|---|---|---|
| reflection below $-18$ | $2^{-61.42}$ | $2^{-61.12}$ |
| recurrence | $2^{-60.52}$ | $2^{-60.26}$ |
| windows | $2^{-60.46}$ | $2^{-60.45}$ |
| rows of $(-3, -2)$ | $2^{-62.59}$ | $2^{-62.34}$ |

- Reflection below $-18$: on intervals of $y = 1 - x \ge 19$,
  $\ln(\pi/|\sin\pi x|) \le \ln(\pi 2^{52}/|x|)$ (since
  $|\sin\pi x| \ge |x|2^{-52}$), the sine adds $-\ln(1 - 0.00613u)$ to the
  logarithm, and $|\ln|\Gamma(x)||$ is at least
  $\max(2.673, \ln\Gamma(a) - \ln(\pi 2^{52}/(a - 1)))$.
- Recurrence: on 64 pieces of $f$ per pole $r$, outside the windows and the
  rows, $|\ln|\Gamma(x)|| \ge 1/8$: at the window ends, at the ends of the
  rows of $(-3, -2)$, and at the least values on $(-1, -1/2]$ and $(-2, -1)$
  (where $\psi = 0$), and $\ln|\Gamma|$ is convex on each $(-n - 1, -n)$. The
  error is $\eta\vert\ln\Gamma(1 + f)\vert/0.5725$, plus $\varepsilon\vert\ln P\vert$
  with $|\ln P| \le |\ln|\Gamma(x)|| + |\ln\Gamma(1 + f)|$, plus $2^{-30}\varepsilon$
  for the subinterval of 1, the product, and the roundings; its ratio to
  $|\ln|\Gamma(x)||$ falls as that grows, so it is taken at the piece's least
  value or $1/8$.
- Windows: $|dS(d)| \le \kappa|\ln(1 + \rho)|$ with
  $\kappa = |q|\max|S|/(1 - \rho_{\max}/2) < 0.15$ (since
  $|\ln(1 + \rho)| \ge |\rho|(1 - |\rho|/2)$), so the last sum is a Fast2Sum and
  $|\ln|\Gamma(x)|| \ge (1 - \kappa)|\ln(1 + \rho)|$.
  $\ln(1 + \rho)$ is the series to $\rho^4$ below $|\rho_{h}| = 2^{-20}$
  (rest below $|\rho|^5/5$) and `extended_sum` of $1 + \rho$ otherwise, where
  on the subinterval of 1, $|r| \ge 2^{-20}(1 - 2^{-30})$. Every error term of
  $dS(d)$ carries the factor $|d|$, so its relative error is taken at the
  widest $|d|$; the sum is
  $(\varepsilon_{\ln} + \kappa\varepsilon_{dS} + \cdots)/(1 - \kappa)$.

**Binary64 `gamma`.** The relative error before the last rounding,
$(e^{\eta} - 1)(1 + \delta_{e}) + \delta_{e}$ for an absolute error $\eta$ of $L$
(`pow.md`), with the sine, the numerator's low word ($0.0027113u$, `Dekker`
twice), and the double-word quotient ($6u^2$): $2^{-57.63}$ (`Fma`),
$2^{-57.59}$ (`Dekker`).

The reflection from $-164$ down dispatches via `CompleteGamma` (`Fma` or
`Dekker`, bounded by `Dekker`). Subtracting $2^{52}$
rounds $x \in (-2^{52}, -164]$ to an integer $r$ (the difference lies in
$(-2^{53}, -2^{52})$, where the spacing is 1), so $f = x - r$ is exact and the
low bit of the word of the difference is the parity of $r$; a nonzero result needs
$\ln\Gamma(y) < 746 + \ln(\pi 2^{52}/163)$, so $y < 190$, where
$\delta \le 0.0403u$; a normal result keeps the bound, and a subnormal one,
from the two-factor scale of `exp.md`, is within
$0.5 + \tfrac12(0.5 + 2^{53}\delta) < 0.75 + 2^{-5}$ subnormal ulps. Where
$\ln(\pi/|\sin\pi x|) - L \le -746$ the result is $+0$ with the sign of the
sine: the exact value is below $2^{-1076}$.

**Binary32.** The binary64 value's relative error (the windows and the rows of
$(-3, -2)$ in single words with $q_{h} + q_{m}$, the logarithm `ln_1p` of
`log.md`), for both multipliers: reflection $2^{-37.05}$ (`lgamma`) and
$2^{-40.06}$ (`gamma`), windows and rows $2^{-39.12}$.

The reflection of `gamma` takes $\ln\Gamma(y) \le 122$: beyond, the value and
the exact one lie below $2^{-151}$ (since $\pi/|\sin\pi x| \le 2^{24.6}$) and
round to 0. Outside the windows and rows, $|\ln|\Gamma(x)|| \ge 1/8$ above
$-18$, and below as for binary64 with $|\sin\pi x| \ge |x|2^{-23}$.

## Bounds

By the binade argument of `quotient.md` the binary64 result is within
$0.5 + 2^{53}\delta$ ULP: $0.5 + 2^{-7.26} < 0.5 + 2^{-7}$ for `lgamma` and
$0.5 + 2^{-4.59} < 0.5 + 2^{-4.5}$ for `gamma`. Narrowing gives at most
$0.5 + 2^{24}\delta$ binary32 ULP (`product.md`): $0.5 + 2^{-13.05}$ for
`lgamma` and $0.5 + 2^{-16.06}$ for `gamma`.
