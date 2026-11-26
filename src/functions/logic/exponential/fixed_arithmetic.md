# Fixed-point arithmetic for complex powers (`FixedWord`)

`FixedWord` implements the 20-word ($\nu = 2^{-1216}$) and 88-word ($2^{-4544}$)
two's-complement fixed-point arithmetic, logarithm $\ln|z|/\pi$, and angle
$\arg z/\pi$ used by `FixedPower` (`complex_power_fixed.md`, certified by
`complex_power_fixed.py`).

| Operation | Hypotheses | Guarantee |
|---|---|---|
| `add` | $N$-word two's-complement grid | exact modulo $2^{64N}$ |
| `accumulate` | finite factor $f$, 20-word value $v$, shift $\sigma$ | exact shift and sum on $2^{-4544}$ window (truncation $< 2^{-4544}$) |
| `logarithm` | finite nonzero double-word $z$, $y \ge 0$, $\vert s\vert \le 1075$ | $\Lambda_0$ within $2189.17\nu$ (exact on $\vert z\vert = 1$); split tail $\Lambda_1 2^\tau$ within $\nu$ |
| `angle` | finite nonzero double-word $z$, $y \ge 0$ | exact quarter $q \in \lbrace 0, 1, 2\rbrace$ plus acute $\delta\cdot 2^\sigma$ within $64.88\nu$ (full relative accuracy down to $2^{-2150}$) |
| `top_signed_mantissa` | nonnegative big-endian word slice | top 127 bits split into exact high and rounded low binary64 pair |

## Fixed-point values

A 20-word value is stored most significant first in two's complement: word 0 is
the integer part and word $w \ge 1$ holds bits $64w - 63$ to $64w$ after the
binary point (the layout of `REDUCTION_TURNS`), with unit $\nu = 2^{-1216}$.

- `add` and `scaled` are exact modulo $2^{1280}$, hence exact whenever the
  integer part fits 63 bits with sign.
- `shifted` truncates toward $-\infty$: a value $v$ becomes $2^{s}v - \epsilon$
  with $0 \le \epsilon < 1$ unit of the output grid.
- `product` of nonnegative values $X = \sum_i x_i 2^{-64i}$ and
  $Y = \sum_j y_j 2^{-64j}$ with $XY < 2^{64}$ sums partial products with
  $i + j \le 20$ exactly and drops the word at $2^{-1280}$: the result lies in
  $(XY - P\nu, XY]$ with $P < 19 + 2^{-58}$.
- Long division in `series` by a 64-bit integer truncates below by at most $\nu$.

## Logarithm (`FixedWord::logarithm`)

Computes $\Lambda = \ln|z|/\pi = \Lambda_{0} + \Lambda_{1}\cdot 2^{\tau}$. With
$e$ the true binade of $a = \max(|x + x_{l}|, |y + y_{l}|)$ and $e_{b}$ that of
$b = \min(|x + x_{l}|, |y + y_{l}|)$:

- **Moderate ratio ($b = 0$ or $e - e_{b} \le 580$):** Forms
  $Q = |z|^2 2^{-2e} \in [1, 8)$ on the grid $\nu$, moving
  $m = Q 2^{-j} \in [1/2, 1]$ by less than $2\nu$ for single-word bases and
  $(4 + 2P + 1)\nu < 44\nu$ for double-word bases ($\ln m$ moves by less than
  $88\nu$), with $\Lambda_{1} = 0$.
- **Wide ratio ($b > 0$ and $g = e - e_{b} > 580$):** Splits
  $\ln|z|/\pi = \ln a/\pi + (b/a)^2/(2\pi) + O((b/a)^4)$ into
  $\Lambda_{0} = \ln a/\pi$ from $a^2 2^{-2e}$ and the quadratic tail
  $\Lambda_{1} = (b 2^{-e_{b}} / (a 2^{-e}))^2 / \pi$ at shift $\tau = -2g - 1$
  via `reciprocal_newton`, with $(b/a)^4 < 2^{-2320}$ keeping full relative
  precision even when $(b/a)^2 < \nu$.
- **Reduction and series:** 32 greedy steps with `COMPLEX_POWER_LOGARITHMS`
  reduce $t = 1 - m$ below $2^{-32}$, summed to $n = 37$ using
  $L = \operatorname{lcm}(1, \dots, 37) < 2^{53}$ and combined with
  $(2(e + s) + j)\ln 2/\pi$ ($|2(e + s) + j| \le 4300$): $\Lambda_{0}$ stays
  within $2189.17\nu$, and is exact where $|z| = 1$.

## Angle (`FixedWord::angle`)

Computes $\Theta = \arg z/\pi = q/2 + (-1)^{s}\delta\cdot 2^{\sigma}$, keeping
the exact half-turn multiple $q \in \lbrace 0, 1, 2\rbrace$ separate from the
acute displacement $\delta \in [0, 1/4]$:

- **$g = e - e_{b} \le 32$:** 32 CORDIC rotations with
  `COMPLEX_POWER_ARCTANGENTS`, five Newton steps for $1/v$
  ($|1 - v R_{5}| \le 125.4\nu$), and the $\arctan$ series to $n = 18$ via
  $L' = \operatorname{lcm}(1, 3, \dots, 37)$ give $\delta$ at $\sigma = 0$
  within $64.88\nu$.
- **$32 < g \le 610$:** Places $b$ at its own binade $e_{b}$, divides by
  $a 2^{-e}$, shifts by $-g$, and sums the $\arctan$ series at $\sigma = 0$.
- **$g > 610$:** Uses $\arctan(b/a)/\pi = (b/a)/\pi$ within
  $(b/a)^3/(3\pi) < 2^{-1220}(b/a)$, returned at $\sigma = -g$ so nonzero
  angles down to $2^{-2150}$ keep full 1216-bit relative precision.
