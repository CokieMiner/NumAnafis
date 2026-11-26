# The Faddeeva function and Dawson's integral in the first quadrant

Hypotheses: `multiplier.md` notation ($u = 2^{-53}$), for both multipliers.
For $z = x + iy$ with $x, y \ge 0$, `Faddeeva::quadrant_band`
returns $w(z) = e^{-z^2}\operatorname{erfc}(-iz)$ (or $2e^{-z^2} - \overline{w(z)}$
on the lower band), `Faddeeva::dawson` returns
$D(z) = e^{-z^2}\int_{0}^{z} e^{s^2}ds$, `Faddeeva::error_pair` returns the
mirrored $D(b + ia)$ or $w(b + ia)$ for $\operatorname{erf}$ and
$\operatorname{erfc}$, and `gaussian_normal` / `Faddeeva::gaussian_with` return
$e^{-z^2}$ (optionally scaled by a double word), each component as an
unevaluated sum of two binary64 values. `faddeeva_series.md` proves the
underlying Taylor and asymptotic series evaluators (`row`, `cell`, `far`),
`faddeeva.py` generates the tables, checks the constants, and certifies every
error sum below, and `complex_error.md` turns these errors into the bounds of
the six functions. The relative errors before the last rounding of the
components (`Fma` / `Dekker`):

| Path | Region | Re | Im |
|---|---|---|---|
| P1, rows of $F$ | $x \le 1/2$, $y < 8$ | $2^{-60.23}$ / $2^{-60.14}$ | $2^{-58.91}$ / $2^{-58.86}$ |
| P2, rows of $D$ | $1/2 < x < 8$, $y \le 1/2$ | $2^{-58.35}$ / $2^{-58.22}$ | $2^{-57.91}$ / $2^{-57.76}$ |
| P3, cells | $x, y > 1/2$, $\vert z\vert < 8$ | $2^{-59.26}$ / $2^{-59.15}$ | $2^{-58.49}$ / $2^{-58.35}$ |
| P4, far series | $\vert z\vert \ge 8$ | $2^{-58.51}$ / $2^{-58.35}$ | $2^{-58.51}$ / $2^{-58.35}$ |
| $e^{-z^2}$ (and scaled) | $\vert y^2 - x^2\vert < 1400$ | $2^{-59.43}$ / $2^{-59.28}$ relative, $2^{-90.99}$ absolute | same |

On the rows of $D$ for `dawson` the real part is within $2^{-59.12}$ and the
imaginary part within $2^{-59.12}$ relative, except for $x \in [1/4, 5/4]$,
where it is within $2^{-60.29}y$.

## Domains

- `quadrant_band`: $x = 0$ or $2^{-900} \le x < 2^{20}$,
  $0 \le y < 2^{20}$, and $y \ge 2^{-900}$ when $x \ge 26$.
- `error_pair`: $a, b \in [2^{-900}, 2^{20})$, with $a \le 1/2$ when
  `use_dawson` is set and $a > 1/2$ or $b \le 1/2$ otherwise.
- `dawson`: $x = 0$ or $2^{-900} \le x < 2^{20}$, $2^{-900} \le y < 2^{20}$,
  and $y^2 - x^2 < 700$.
- `gaussian_normal` / `gaussian_with`: $0 \le x, y < 2^{20}$ and $|y^2 - x^2| < 1400$.

## Partition

- **P1** ($x \le 1/2$, $y < 8$): $w(z) = F(y - ix)$ with
  $F(s) = e^{s^2}\operatorname{erfc} s$, via `row` at $c = j/2$ nearest $y$
  (`FADDEEVA_ROWS`), in $t = (y - c) - ix$, $|y - c| \le 1/4$.
- **P2** ($y \le 1/2$, $x < 8$, and $x > 1/2$ for $w$): $D$ via `row` at
  $c = j/2$ nearest $x$ (`FADDEEVA_DAWSON`), in $t = (x - c) + iy$, and
  $w = e^{-z^2} + i\kappa D$, $\kappa = 2/\sqrt\pi$.
- **P3** ($x, y > 1/2$, $|z| < 8$): $w$ via `cell` (`FADDEEVA_CELLS`).
- **P4** ($|z| \ge 8$, by the computed norm): $w = \tfrac{1}{\sqrt\pi}(R + iJ)$
  from `far` with the double word of $1/\sqrt\pi$, plus $e^{-z^2}$ in the
  real part below $y = 2^{-15}$ and $x = 26$, where $\cos 2xy$ is its series
  to the fourth power ($(2xy)^2 < 2^{-18}$, error below $2^{-63.4}$); both
  terms are positive.

The branches close the bands ($x \le 1/2$, $y \le 1/2$), so a cell index
always has $n, m \ge 0$.

## The Gaussian factor

`gaussian_with` returns $e^{-z^2} = 2^m(c + is)$ (or $s_{0}e^{-z^2}$ when
given a double-word factor $s_{0}$ accurate to $u^2$) with $g = y^2 - x^2$:

- $g$: the exact squares, the exact difference of their high words, and the
  rounded sum of the rest, renormalized by `TwoSum` (so the low word is
  below $2^{-42}$ for $|g| < 1400$, as `Power::reduce_sum` requires); the
  double word is within $2u\cdot 2^{-12} + 1420u^2$ of $g$ for squares below
  $2^{40}$.
- $e^{g} = 2^m T(1 + T^\ast)$ with the computed tail within
  $\varepsilon_{t} = 0.00567u$ of $T^\ast$ and $|t| \le \tau = 0.0027113$
  (`gaussian.md`). `gaussian_with` forms the double word of $T(1 + t)$ once
  by exact `two_product` of $T$ and $t$ followed by exact `Fast2Sum`
  ($|Tt| < T$), with low word within $1.01u$ of the high word and rounding
  error at most $1.01u^2$. When a double-word factor $s_{0}$ is present,
  `double_product` followed by exact `Fast2Sum` scales the magnitude once
  before multiplying by the trigonometric pair (adding at most $9.05u^2$
  including the factor's representation error).
- The phase $2xy$ as the exact double word of `two_product`; below
  $2^{16}$ `Angle::radians_sum`: exact for $k = 0$ ($2xy < \pi/128$),
  otherwise within $u\cdot 2^{-38} + 3.04u^2\pi/128 + 2^{20.36}\cdot 2^{-139.8}$
  (`reduction.md`); from $2^{16}$ on, `turns`.
- $\sin$ and $\cos$ of the reduced angle within a relative $0.00535u$
  (`Fma`) or $0.00665u$ (`Dekker`) (`sine.md`), each renormalized by exact
  `Fast2Sum` to a double word with $|l| \le u|h|$, and multiplied by the
  double word of the magnitude via `double_product` (for a total rounding
  contribution below $19u^2$ on `Dekker`, with or without the factor $s_{0}$).

Each component is then within $\epsilon_{r}|E_{c}| + \epsilon_{a}|s_{0}|e^{g}$
of $E_{c}$, $E = s_{0}e^{-z^2}$, with $\epsilon_{r}$ of the table above and
$\epsilon_{a} = 2^{-90.99}$ only where $2xy \ge \pi/128$. Where the phase
underflows ($2xy < 2^{-969}$) its error is below $2^{-1075}$, under
$\epsilon_{a}$.

**`turns`.** For $2ab \ge 2^{16}$, $2ab = N2^E$ with the product $N < 2^{106}$
of the integer significands, $E = e_{a} + e_{b} + 1 \ge -90$. With
$1/\pi = \sum_{j \ge 1} b_{j}2^{-j}$, the terms with $j < E$ of
$64 \cdot 2ab/\pi = N\sum_{j} b_{j}2^{E + 6 - j}$ are multiples of $128$; the
256 bits $j = E, \dots, E + 255$ form the window $W$ (bits $j \le 0$ are zero),
and the rest is below $N2^{-249} < 2^{-143}$.

`FADDEEVA_TURNS` holds the bits of $1/\pi$ from $j = -127$ on, so bit $E$ sits
at position $E + 127 \le 2070$ and the five words read lie inside its 37 words.
$P = NW$ is formed modulo $2^{256}$ as $M_{a}(M_{b}W)$, each product of a
53-bit factor with four 64-bit words and carries below $2^{117}$:

$$
64 \cdot \frac{2ab}{\pi} \equiv P2^{-249} \pmod{128}.
$$

Bits 249 to 255 of $P$ are $k$ and bits 121 to 248 the 128-bit fraction, read
by `Angle::fraction` (`reduction.md`) with its least bit set, so that it is not
zero: the angle is within
$(2^{-128} + 2^{-128} + 2^{-143})\pi/64 + 2^{-102.5}\pi/128 \le 2^{-107.84}$.

## P2: the band of the real axis

$$
w = E + i\kappa D, \qquad
\operatorname{Re} w = e^{g}\cos 2xy - \kappa\operatorname{Im} D, \qquad
\operatorname{Im} w = -e^{g}\sin 2xy + \kappa\operatorname{Re} D,
$$

with $\kappa D$ formed by `double_product` with the double word of $\kappa$
(within $3u^2$) and each sum of two double words by `TwoSum` with one rounding
of the low words ($3u^2$ of the terms). On each box of the rows of $D$: where
both terms of a component keep one sign, its relative error is at most the
larger of theirs (the mediant inequality); in any case it is at most the sum of
the errors over the least value of the sum. Near the real axis at large $x$,
$e^{g}\cos 2xy$ and $-\kappa\operatorname{Im} D$ are both positive
($\operatorname{Im} D/y$, a mean of $\operatorname{Re} D'$, is negative there),
so the relative accuracy holds up to $y = 0$.

When `quadrant_band` is called with `lower_band` set on P2, it forms

$$
E + i\kappa\overline{D(x + iy)} = 2E - \overline{w(x + iy)}
= (E_{r} + \kappa D_{i}) + i(\kappa D_{r} - E_{i})
$$

directly from the single evaluation of $E$ and $D$, avoiding a second Gaussian
call in the lower half plane; its terms have the same magnitudes and strictly
smaller error than $2E - w(-z)$ (since the $2E - E$ cancellation is
eliminated).

## Mirrored pair (`error_pair`) and Dawson's integral (`dawson`)

- **`error_pair(a, b, use_dawson)`**: when `use_dawson` is set ($a \le 1/2$),
  returns $D(b + ia)$ via `row` (`FADDEEVA_DAWSON`) for $b < 8$ and via
  `far` ($D = \tfrac{1}{2}(J - iR)$) for $b \ge 8$. Otherwise ($a > 1/2$ or
  $b \le 1/2$), returns $w(b + ia)$ via `row` (`FADDEEVA_ROWS`) for
  $b \le 1/2, a < 8$, `cell` for $a^2 + b^2 < 64$, and `far` scaled by
  $1/\sqrt\pi$ beyond. Because $b > 1/2$ and $a \le 1/2$ always sets
  `use_dawson`, neither P2 nor the near-real far Gaussian branch
  ($a < 2^{-15}, b < 26$) is reachable when `use_dawson` is false.
- **`dawson` rows** ($y \le 1/2$, $x < 8$): the rows of $D$ directly. The
  real part is positive; the imaginary part, $y$ times a mean of
  $\operatorname{Re} D'$, keeps one sign except near the zero of $D'$ at
  $x_{0} = 0.92414$; on $x \in [1/4, 5/4]$ its error is bounded against $y$.
- **`dawson` through $w$** ($y > 1/2$, $|z| < 8$):
  $D = -\tfrac{i\sqrt\pi}{2}(w - e^{-z^2})$, each component the difference
  of a component of $w$ and of $e^{-z^2}$ by `TwoSum`, times the double word
  of $\sqrt\pi/2$ (`FADDEEVA_HALF_ROOT_PI`).
- **`dawson` far**: $D = \tfrac{1}{2}(J - iR)$ from `far`, plus
  $\tfrac{i\sqrt\pi}{2}e^{-z^2}$ via `gaussian_with` scaled by $\sqrt\pi/2$
  and $2^m$ (normal since $-100 < y^2 - x^2 < 700$) for $y \ge 1/2$ with
  $y^2 - x^2 > -100$; elsewhere that term is below $e^{-100}$ of the
  components.

## Results

The relative errors per path are those of the first table. For `quadrant_band`
the largest is $2^{-57.91}$ (`Fma`) and $2^{-57.76}$ (`Dekker`), from the
P2 band, so each component of $w$ rounded once is within
$0.5 + 2^{53} \cdot 2^{-57.76} < 0.5 + 2^{-4.76}$ ULP by the binade argument
of `quotient.md`. For `dawson` on its relative regions the largest is
$2^{-58.51}$ (`Fma`) and $2^{-58.35}$ (`Dekker`), from the far series, giving
$0.5 + 2^{-5.35}$ ULP. The bounds of the functions built on these kernels are
in `complex_error.md`.
