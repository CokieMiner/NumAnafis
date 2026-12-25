# Complex powers: cold path

The notation, the special values, and the error measure are those of
`complex_power.md`: errors are in ulps of the exact value per component
(`multiplier.md` notation, $u = 2^{-53}$), $S = |z^w| = e^{A}$, and the cold
path dispatches via `WidePower` (`Fma` or `Dekker`, bounded by `Dekker`).
`complex_power.py` certifies the error sums below, with the models of `pow.py`,
`arctangent.py`, and `complex.py`.

| Operands | binary64 |
|---|---|
| $z$ on an axis, $d = \pm 0$ | $\le 0.5 + 2^{-4}$ ULP |
| otherwise | $\le 0.5$ ULP $+ 2^{-4}$ ULP(S); subnormal components $\le 0.75$ ULP $+ 2^{-4}$ ULP(S) |

Where the terms of the exponent exceed $2^{36}$ (**Limits**), the result is
an overflow or a zero of the computed angle where every value within the
error is one, and otherwise that of the fixed-point path of
`complex_power_fixed.md`, within the same bounds.

## Axes with a real exponent

The cold path takes every other operand on an axis with $d = \pm 0$ and
finite nonzero values: $\lambda$ from `Reduction::extended` of
`Reduction::word` of the larger magnitude (subnormal operands included,
`pow.md`), $A = c\lambda$ as a `Wide` product (within $3u^2$), and the half
turns of $|c|q$: below $|c| = 2^{-900}$, $\sin \pi cq = \pi cq$ and
$\cos \pi cq = 1$ within $2^{-1800}$, the sine formed as the double word of
$2^{200}\pi|c|q$ at exponent $-200$; from $2^{45}$ reduced exactly modulo 2;
from $2^{53}$ even integers. `Power::cold_product` clamps $A$ to
$[-760, 1460]$, beyond which every nonzero component overflows or rounds to
zero; a finite nonzero component has $|A| \le 746$, so the error of $A$ is at
most $746(\varepsilon_{L} + 3u^2)$, and with the cold evaluation of
`complex.md` (`Dekker`, the shifted tail) the bound is $0.5 + 2^{-4.34}$ ULP.

## Off the axes

**Special values** as in `complex_power.md`.

**Logarithm in `Wide`.** For finite nonzero $z$ with $y \ge 0$, in `Wide`
double words (`wide.md`: products within $3u^2$, sums within $2u^2$ of the
sum of the magnitudes, quotients within $20u^2$):

- Where $|z|^2 \in [0.71, 1.41]$, $D = x^2 + y^2 - 1$ is formed exactly
  (`Scaled`) and as a double word at $2^{1100k}D$ within $u^2|D|$, and
  evaluated via

  $$
  \ln(1 + D) = 2\operatorname{atanh} s = 2s\sum_{k < 20}\frac{s^{2k}}{2k + 1} + R_{20},
  \qquad s = \frac{D}{2 + D},\quad |s| \le 0.1702,
  $$

  in Horner's rule with coefficients as quotients. Every term is positive, and
  the truncation is at most $s^{40}/(41(1 - s^2))$: $\lambda$ is within
  $2^{-100.2}$ of itself.
- Otherwise $|z|^2 = 2^{2h + k}m$ with $m \in [1/\sqrt 2, \sqrt 2)$, the double
  word of $m$ from `sum_of_squares` of the scaled components (within
  $3.2u^2$), $s = (m - 1)/(m + 1)$ within $8u^2$ absolutely, the same series,
  and $(2h + k)\ln 2$ with the double word of $\ln 2$ (`EXP_LOGARITHMS`, within
  $2^{-106}$). Since $|\ln m| \le 0.3466$ and $|\ln|z|^2| \ge 0.342$, the sum
  loses at most a factor 3: $\lambda$ is within $2^{-99.08}$ of itself.

**Angle in quarter turns.** With $t \le 1$ the ratio of the smaller magnitude
$n$ by the larger $d$, $\arg z = q\pi + \theta'$ with $4q$ an integer and
$|\theta'| \le \pi/8$: $\theta' = \pm\arctan t$ for $t \le 0.4142$, and
$\theta' = \mp\arctan((d - n)/(d + n))$ with $q$ moved by $1/4$ above it,
mirrored for $y > |x|$ and $x < 0$. `arctangent` forms $\arctan t$ from the
table word of $\arctan c$, $c = i/64$, and the series of $\arctan s$,
$s = (t - c)/(1 + ct)$, to degree 15. The quotient $t$ (within $20u^2$), the
sum $t - c$ (within $2u^2(t + c) \le 6u^2t$), the denominator (within
$27u^2$), and the quotient $s$ (within $20u^2$, against $|s| \le t$), the
series, and the sum with $\arctan c$, against $\arctan t \ge 0.785t$, put
$\theta'$ within $2^{-98.96}$ of itself.

**Exponent and margins.** $A = c\lambda - d\theta$ with
$\theta = q\pi + \theta'$, and $B' = c\theta' + d\lambda$, so that
$B = \pi cq + B'$; with two products and a sum each, $A$ and $B'$ are within
$2^{-98.85}$ of their terms $T_{A} = |c\lambda| + |d\theta|$ and
$T_{B} = |c\theta'| + |d\lambda|$. The kernel forms the margins
$2^{-98}T_{A}$ and $2^{-98}T_{B}$ from the rounded parts, at least the errors
after their own roundings. Below $|c|q = 2^{-900}$ the term $\pi cq$ stays in
$B'$ ($\theta$ for $\theta'$), within the same relative error.

**Evaluation.** Where both margins are at most $2^{-62}$, the angle is the
exact half turns of $|c|q$ (`half_turn_angle`, with $3|c|/4$ as the angle of
$|c|$ less that of $|c|/4$), negated for negative $c$, plus the reduction of
the double word of $B'$ (`Angle::radians_sum` below $2^{18}$, Payne–Hanek
above, then one step of $\pi/64$, exact by Sterbenz's lemma, where the sum
leaves $[-\pi/128, \pi/128]$). Below $|B'| = 2^{-500}$, $\cos B' = 1$ and
$\sin B' = B'$ within $2^{-1000}$, so the components are
$\sin H + \cos H\thinspace B'$ and $\cos H - \sin H\thinspace B'$ for the
half-turn angle $H$, formed in `Wide`.

Each component is $e^{A}F$ for its factor $F = 2^{e}(h + l)$, evaluated as
$e^{A + e\ln 2}(h + l)$ by `Power::cold_product`, so that its clamp of the
exponent to $[-760, 1460]$ acts on the component. With
$|\alpha| + |\beta| \le 2 \cdot 2^{-62}$, the angle below $2^{-99}$,
$A + e\ln 2$ within $5u^2(1500 + 3300\ln 2)$, and the evaluation of
`complex.md` (`Fma` or `Dekker`, bounded by `Dekker`) and the shifted tail
($\delta \le 0.030807u$), the
result satisfies $0.5$ ULP $+ 2^{-4.26}$ ULP($S$), and
$0.75$ ULP $+ 2^{-4}$ ULP($S$) for a subnormal component.

**Limits.** Beyond the margins the exponent is known to $2^{-98}$ of terms
above $2^{36}$. With $T_{B}$ in range and $A$ above $1460$ or below $-760$
beyond its margin, the evaluation above runs with the clamp of
`Power::cold_product`, so every nonzero component overflows or rounds to
zero with the signs of the computed angle. Every other operand takes the
fixed-point path of `complex_power_fixed.md`.
