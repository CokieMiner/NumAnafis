# Inverse hyperbolic sine

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers. `area_sine.py` certifies the tables, the
polynomials, and the error sums used below.

| Function | binary64 | binary32 |
|---|---|---|
| `asinh` | $\le 0.5 + 2^{-8}$ ULP | $\le 0.5 + 2^{-19}$ ULP |
| `acsch` | $\le 0.5 + 2^{-8}$ ULP | $\le 0.5 + 2^{-19}$ ULP |
| `acosh` | $\le 0.5 + 2^{-8}$ ULP | $\le 0.5 + 2^{-17}$ ULP |
| `asech` | $\le 0.5 + 2^{-8}$ ULP | $\le 0.5 + 2^{-16}$ ULP |

## Special values

NaN gives NaN. `asinh` and `acsch` are odd; `asinh` keeps $\pm 0$ and
$\pm\infty$, `acsch` gives $\pm\infty$ at $\pm 0$ and $\pm 0$ at $\pm\infty$.
`acosh` gives NaN below 1, $+0$ at 1, and $+\infty$ at $+\infty$. `asech` is
$\operatorname{acosh}(1/x)$: $+\infty$ at $+0$, $+0$ at 1, and NaN for $x > 1$
and for $x < 0$, $-0$ included ($1/(-0) = -\infty$).

## Reduction

Every result is built from $\operatorname{asinh} y$ for some $y \in [0, 16)$
or from a logarithm:

| | $\vert x\vert$ below the threshold | from the threshold on |
|---|---|---|
| `asinh` (16) | $\pm\operatorname{asinh}\vert x\vert$ | $\pm(\ln 2\vert x\vert + g(1/x^2))$ |
| `acosh` (16) | $2\operatorname{asinh}\sqrt{(x - 1)/2}$ | $\ln 2x + g(-1/x^2)$ |
| `acsch` ($1/16$, reversed) | $\pm\operatorname{asinh}(1/\vert x\vert)$ above $1/16$ | $\pm(-\ln(\vert x\vert/2) + g(x^2))$ |
| `asech` ($1/16$, reversed) | $2\operatorname{asinh}\sqrt{(1 - x)/(2x)}$ above $1/16$ | $-\ln(x/2) + g(-x^2)$ |

with $g(t) = \ln((1 + \sqrt{1 + t})/2)$, since
$\operatorname{asinh} x = \ln(x + \sqrt{x^2 + 1})$,
$\operatorname{acosh} x = \ln(x + \sqrt{x^2 - 1})$, and
$\cosh 2v = 1 + 2\sinh^2 v$. The half arguments are below
$\sqrt{15/2} < 2.74$.

**Double words.** Where $y$ is not the operand, it is a double word
$y + y_{l}$:

- `acsch`, $1/16 < |x| < 2^{500}$: $1/|x|$ as in `arctangent.md`, within
  $1.01u^2 y$, $\vert y_{l}\vert \le 0.51uy$;
- `acosh`, $1 < x < 16$: $w = (x - 1)/2$ is exact ($x - 1$ is exact for
  $1 \le x \le 2^{53}$), $y$ is the correctly rounded $\sqrt{w}$, the residual
  $w - y^2$ is exact (`exact_mul_add`, `multiplier.md`), and
  $y_{l} = \operatorname{RN}((w - y^2)/2/y)$: $\vert y + y_{l} - \sqrt w\vert \le 2u^2 y$,
  $\vert y_{l}\vert \le uy$ (as the half angle of `arcsine.md`);
- `asech`, $1/16 < x < 1$: $\sqrt{(1 - x)/(2x)} = (1 - x)/\sqrt{2x(1 - x)}$,
  using one square root and one division. $1 - x = m + m_{l}$ by Fast2Sum,
  $\vert m_{l}\vert \le um$ ($m_{l} = 0$ from $1/2$ on), and $N = 2x(1 - x)$ is
  formed as the exact product $(n, e) = 2xm$ plus
  $n_{l} = \operatorname{RN}(2xm_{l} + e)$ (`Dekker` rounds $2xm_{l}$ first),
  with $\vert n_{l}\vert \le 2.01uN$ and
  $\vert n + n_{l} - N\vert \le 3.01u^2 N$. Then $s = \operatorname{RN}(\sqrt n)$,
  $v = \operatorname{RN}(1/s)$, and
  $s_{l} = \operatorname{RN}(\operatorname{RN}(n - s^2 + n_{l}) \cdot (v/2))$
  gives $\vert s_{l}\vert \le 2.02us$ and
  $\vert s + s_{l} - \sqrt N\vert \le 9.6u^2 s$. Finally
  `Multiplier::double_divide` forms $(m + m_{l})/(s + s_{l})$ reusing $v$,
  giving $\vert y + y_{l} - \sqrt{(1 - x)/(2x)}\vert \le 40u^2 y$ and
  $\vert y_{l}\vert \le 5.1uy$.

The slope of $\operatorname{asinh}$ on each piece below turns these into
errors of the result.

**Small $y$.** For $y < 1/32$, $\operatorname{asinh} y = y + y^3 Q(y^2)$ with
$Q(s) = \sum_j (-1)^{j+1}\binom{2j+2}{j+1} s^j/(4^{j+1}(2j + 3))$. `AREA_SINE_SERIES` is
a degree-5 polynomial $p$ with $\vert p - Q\vert \le 2^{-56.58}$ on
$[0, 1/1024]$. The kernel forms $y$ and
$\operatorname{RN}(\operatorname{RN}(y\hat s)\hat p)$ with
$\hat s = \operatorname{RN}(y^2)$ and $\hat p$ the Estrin value, adding
$y_{l}(1 - \hat s/2)$ (the slope to first order) when $y_{l}$ is present.

**Table.** For $1/32 \le y < 16$, the row of `AREA_SINE_TABLE` is given by the exponent
and the four leading fraction bits of $y$, 16 rows per binade; its center $c$
is the midpoint of that interval, so $h = y - c$ is exact (Sterbenz) and
$\vert h\vert \le \eta$, a 32nd of the binade of $y$. Each row holds the double
words of $\operatorname{asinh} c$ and $b_1 = 1/\sqrt{1 + c^2}$ (within
$2^{-106.1}$), and `AREA_SINE_COEFFICIENTS` the nearest binary64 values of the Taylor
coefficients $b_2, \dots, b_{11}$, computed by `area_sine.py` from the
recurrence of $(1 + (c + h)^2)^{-1/2}$. The truncation at degree 11 is bounded
with the exact $b_{12}, \dots, b_{60}$ and, beyond, Cauchy's estimate on the
disk of radius $0.7c$ about $c$: it lies in the sector
$\vert\arg w\vert \le \pi/4$, where $\vert 1 + w^2\vert \ge 1$, so
$\vert\operatorname{asinh} w\vert \le \vert w\vert \le 1.7c$. The truncation
is at most $2^{-66.48}$ of $\operatorname{asinh} y$.

As in `arcsine.md`, $b_{1,h} h = p + e$ is an exact product,
$H = \operatorname{RN}(A_h + p)$ with $A = \operatorname{asinh} c$ is completed
by Fast2Sum ($A_h > \vert p\vert$), and

$$
V = H + \operatorname{RN}\bigl(h s + \operatorname{RN}(E + \operatorname{RN}(A_l + S))\bigr),
$$

with $s$ the Estrin value of $b_{1,l} + b_2 h + \dots + b_{11} h^{10}$, $S$ the
Fast2Sum error, and $E = \operatorname{RN}((b_{1,h} + 2b_2 h)\thinspace y_{l} + e)$,
or $E = e$ without $y_{l}$. The result is $\operatorname{RN}(V)$, with the sign
of $x$ for `asinh` and `acsch`, and $2\operatorname{RN}(V)$ (exact) for `acosh`
and `asech`.

**Logarithm.** The word of $w = 2\vert x\vert$ or $\vert x\vert/2$ is formed as
an integer by adding or subtracting $2^{52}$, and `Reduction` (`log.md`)
gives $\ln w = H + T$ with $w = 2^k z$, $5 \le \vert k\vert \le 1075$. The
correction is $\hat g = \operatorname{RN}(\hat t\thinspace q_\pm(\hat t))$ with
the Estrin value of `AREA_SINE_CORRECTIONS` and
$\hat t = \operatorname{RN}(y^2)$, where $y = \operatorname{RN}(1/\min(x, 2^{32}))$
for `asinh` and `acosh` and $y = \max(\vert x\vert, 2^{-32})$ for the reciprocal
functions. `area_sine.py` bounds
$\vert t q_\pm(t) - g(\pm t)\vert/t \le 2^{-52.61}$ on $[0, 2^{-8}]$. The value
before the last rounding is $H + \operatorname{RN}(T + \hat g)$ for `asinh` and
`acosh`, and its negative with $\operatorname{RN}(T - \hat g)$ otherwise. The clamp
keeps $\hat t \ge 2^{-64}$ normal and moves $g$ by at most $2^{-66}$.
`acsch` and `asech` take $\vert x\vert < 2^{-1021}$, where $\vert x\vert/2$ is
subnormal, through `Reduction::word` in the cold kernel (`Fma` or `Dekker`).

## Binary64

`area_sine.py` follows each operation with a bound on the magnitude of its
exact counterpart and on the propagated error; each rounding adds $u$ times
their sum (`Dekker`: once more for each product). For $y_{l}$ it adds the
slope beyond first order: $3y^4/8$ on the small path,
$\sum_{k \ge 3} k\vert b_k\vert\eta^{k-1}$ from the same coefficients and tail
on the rows; the low word of $b_1$, the rounding of $b_2$, and $y_{l}^2$ times
half the largest second derivative. On the small path the error has no
constant term, so its ratio to $y$ is largest at $y = 1/32$, and
$y/\operatorname{asinh} y$ increases with $y$. For each row the error is
divided by $\operatorname{asinh}(c - \eta)$; the error of the double word $y$
adds its distance times the largest slope $1/\sqrt{1 + (c - \eta)^2}$. Doubling
leaves the relative error unchanged.

For the logarithm, `log.py` bounds $\vert H + T - \ln w\vert$ and $\vert T\vert$
for $\vert r\vert \le \rho$ and the largest table values; the error of
$\hat g$ adds the polynomial error, the Estrin roundings, the slope
$\vert g'\vert \le 0.2508$ times the error of $\hat t$ ($3.01u\thinspace t$ from $y$
and the square, or $u\thinspace t$), and the clamp. The sum is affine in
$\vert k\vert$ and the result is at least
$\vert k\vert\ln 2 - 0.3494 - 0.001$, so $\vert k\vert = 5$ and
$\vert k\vert = 1075$ bound the ratio. The relative error $\delta$ of the value
before the last rounding:

| | `asinh` | `acsch` | `acosh` | `asech` | logarithm |
|---|---|---|---|---|---|
| `Fma` | $0.00110u$ | $0.00128u$ | $0.00145u$ | $0.00291u$ | $0.00390u$ |
| `Dekker` | $0.00157u$ | $0.00175u$ | $0.00192u$ | $0.00334u$ | $0.00390u$ |

By the binade argument of `quotient.md` every result is within
$0.5 + 2^{53}\delta < 0.5 + 2^{-8}$ ULP.

**Limits.** $y = 0$ gives $\pm 0$; subnormal $y$ makes the cube underflow with
absolute error $2^{-1075}$, negligible against $y$. For $|x| \ge 2^{500}$,
$\operatorname{asinh}(1/x) = 1/x$ within a relative $2^{-1000}$: `acsch`
returns the correctly rounded $1/x$. Logarithms are at most $745$ in
magnitude, so nothing overflows.

## Binary32

The operand is widened to binary64, where its square is exact, and the value
is formed in single-word binary64 and rounded once to binary32. With $a = |x|$:

| Function | Form | Condition |
|---|---|---|
| `asinh` | $\pm\operatorname{asinh} a$ by degree-3 odd series (`Area::of`) | $a < 1/32$ |
| `asinh` | $\pm\operatorname{asinh} a$ by degree-7 single-word `AREA_SINE_TABLE` (`Area::of`) | $1/32 \le a < 16$ |
| `asinh` | $\pm(\ln(2a) + g(1/a^{2}))$ via `Reduction::new32` (`Area::logarithm`) | $16 \le a < \infty$ |
| `acsch` | $\pm\operatorname{asinh}\operatorname{RN}(1/a)$ by `Area::of` (odd series) | $32 < a < \infty$ |
| `acsch` | $\pm\operatorname{asinh}\operatorname{RN}(1/a)$ by `Area::of` (table) | $1/16 < a \le 32$ |
| `acsch` | $\pm(-\ln(a/2) + g(a^{2}))$ via `Reduction::new32` (`Area::logarithm`) | $0 < a \le 1/16$ |
| `acosh` | $\ln(x + \sqrt{x^2 - 1})$ via `Reduction::new32` | $1 \le x < \infty$ |
| `asech` | $\ln(i + i\sqrt{1 - x^2})$, $i = \operatorname{RN}(1/x)$, via `Reduction::new32` | $0 < x \le 1$ |

Every other operand takes the special values.

- **Odd series and table (`asinh`, `acsch`):** On $[0, 1/32)$, the narrow
  `Area::of` evaluates the first four terms $c_{0}, \dots, c_{3}$ of
  `AREA_SINE_SERIES` ($\le 2^{-52.76}$ for `asinh`, $\le 2^{-51.87}$ for `acsch`). On $[1/32, 16)$, it evaluates
  `AREA_SINE_TABLE` to degree 7 without `two_product` or low words
  ($\le 2^{-45.17}$ relative). For `acsch`, replacing $1/a$ by
  $\operatorname{RN}(1/a)$ adds at most $\epsilon = u/(1 - u)$ relative
  (condition number $\le 1$).
- **Asymptotic logarithm (`asinh`, `acsch`):** Because $2a$ and $a/2$ keep the
  exact 24-bit significand of $x$, `Reduction::new32` is exact for both
  multipliers (`log_reduction.md`), giving $\ln w$ within $2^{-43.07}$ relative;
  adding the degree-4 correction $t\thinspace q_{+}(t)$ keeps the relative error
  below $2^{-43.06}$ ($0.5 + 2^{-19.06}$ binary32 ULP).
- **Direct logarithm (`acosh`, `asech`):** $w = \operatorname{RN}(\pm a^2 \mp 1)$
  has one rounding, so $s' = \operatorname{RN}(\sqrt w)$ is within
  $\sigma = \sqrt{1 + u}(1 + u) - 1$ of $\sqrt{\pm a^2 \mp 1}$, and each rounding
  moves $\ln v$ by at most $\epsilon = u/(1 - u)$. For `acosh`,
  $v' = \operatorname{RN}(a + s')$ gives
  $|\ln v' - t| \le \epsilon + \sigma(1 - e^{-2t})/(2(1 - \sigma))$ with
  $t \ge \operatorname{acosh}(1 + 2^{-23})$; for `asech`,
  $v' = \operatorname{RN}(is' + i)$ adds $\epsilon(1 + \sigma)$ under `Dekker`
  with $t \ge \operatorname{acosh}(1/(1 - 2^{-24}))$. `Reduction::new32` on a
  general binary64 $v'$ adds at most $(1 + \rho)u/(1 - \rho)$ under `Dekker` on
  rows with $v \ne 1$ (`log_reduction.md`), keeping `acosh` below $2^{-41.20}$
  and `asech` below $2^{-40.16}$ relative.

`area_sine.py` certifies every path for both multipliers:

| Path | `asinh` | `acsch` | `acosh` | `asech` |
|---|---|---|---|---|
| odd series | $2^{-52.76}$ | $2^{-51.87}$ | — | — |
| table (degree 7) | $2^{-45.17}$ | $2^{-45.17}$ | — | — |
| logarithm | $2^{-43.06}$ | $2^{-43.06}$ | $2^{-41.20}$ | $2^{-40.16}$ |

Narrowing a binary64 value within a relative $\delta$ gives at most
$0.5 + 2^{24}\delta$ binary32 ULP, subnormal results included (`product.md`),
holding all four bounds ($2^{-19}$, $2^{-19}$, $2^{-17}$, $2^{-16}$).
