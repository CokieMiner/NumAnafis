# Complex cardinal sine

For $z = a + ib$, `sinc` approximates $\operatorname{sinc} z = \sin z/z$, with
$\operatorname{sinc} 0 = 1$. Errors are in ulps of the exact value per
component (`multiplier.md` notation, $u = 2^{-53}$), for both multipliers;
ULP(S) is the ulp of $S$ in the format. `complex_sinc.py` certifies the
coefficients and the error sums below.

Outside the unit disk,

$$
\operatorname{sinc} z = \frac{\bar z\sin z}{|z|^2}
= \frac{a\sin a\cosh b + b\cos a\sinh b}{|z|^2} + i\thinspace\frac{a\cos a\sinh b - b\sin a\cosh b}{|z|^2},
$$

and each component vanishes on curves through the plane (the real part near
$a = k\pi$, the imaginary part near $\tan a = a$ on the real axis and on both
axes), so its error is bounded against the magnitude of its two terms,

$$
S_{\mathrm{re}} = \frac{|a\sin a\cosh b| + |b\cos a\sinh b|}{|z|^2},
\qquad
S_{\mathrm{im}} = \frac{|a\cos a\sinh b| + |b\sin a\cosh b|}{|z|^2}.
$$

The disk is the set where $\operatorname{RN}(a^2) + \operatorname{RN}(b^2)$
rounds to at most 1, so $|z|^2 \le W = (1 + u)^2/(1 - u)$; there both
components are bounded relative to themselves.

| Component | binary64 | binary32 |
|---|---|---|
| in the disk, and on the real axis | $\le 0.5 + 2^{-7}$ ULP; subnormal $\le 0.75 + 2^{-8}$ | $\le 0.5 + 2^{-21}$ ULP |
| outside the disk | $\le 0.5$ ULP $+ 2^{-6}$ ULP(S) | $\le 0.5$ ULP $+ 2^{-19}$ ULP(S) |

## Special values

- **Real axis** ($b = \pm 0$): the real `sinc` of `sine.md`, bit for bit, so
  $1$ at $\pm 0$, $+0$ at $\pm\infty$, NaN at NaN, with its bound.
- **Zero imaginary parts** have the sign of $-ab$: on the real axis, on the
  imaginary axis ($a = \pm 0$), and wherever the evaluation gives an exact
  zero. The series gives this sign itself: $\operatorname{Im} = 2abJ$ with
  $J < 0$.
- **Infinite and NaN components** off the real axis: the complex `/` of
  `product.md` and `quotient.md` applied to $\sin z$ (`tangent.md`, C11
  Annex G) and $z$.
- $\operatorname{sinc}(-z) = \operatorname{sinc} z$ and
  $\operatorname{sinc}\bar z = \overline{\operatorname{sinc} z}$ bit for bit:
  every path evaluates $|a|$, $|b|$, $r = a^2 - b^2$, and $s^2$, and the
  imaginary part takes its sign from the product of the signs of $a$ and $b$.

## Series in the disk

With $w = z^2 = r + is$, $r = a^2 - b^2$, $s = 2ab$,

$$
\operatorname{sinc} z = \sum_{k \ge 0} c_{k}w^{k},\qquad c_{k} = \frac{(-1)^k}{(2k + 1)!}.
$$

For a polynomial with real coefficients the imaginary part of each power is
$s$ times a polynomial in $r$ and $s^2$:
$w^{k} = A_{k} + isB_{k}$ with $A_{k+1} = rA_{k} - s^2B_{k}$ and
$B_{k+1} = A_{k} + rB_{k}$, so $|A_{k}| \le |w|^{k}$ and
$|B_{k}| \le k|w|^{k-1}$. Horner's rule on pairs $(x, y)$ standing for
$x + isy$, $(x, y) \mapsto (rx - s^2y + c, ry + x)$, keeps the factor $s$ of
every imaginary part, so $\operatorname{Im}\operatorname{sinc} z = sJ$ with

$$
J = \sum_{k \ge 1} c_{k}B_{k},\qquad
|J| \ge \tfrac16 - \sum_{k \ge 2}|c_{k}|kW^{k-1} \ge 0.149394,
$$

and the real part is at least $0.841467$ on the disk: it is harmonic, so its
least value lies on the boundary, which `complex_sinc.py` covers by 2000
cells of the quarter circle (the real part is even and conjugate symmetric).
Neither component cancels against its terms in the disk, so the bound is
relative.

**Evaluation.** The kernel forms

- $r = \mathrm{real} + \mathrm{rest}$ from the exact squares $a^2$ and $b^2$
  and `TwoSum`: the high word exact, the rest within $3u^2W$ and below
  $2.01uW$; $s = 2ab$ exactly as a double word (`two_product`), which needs
  $|ab| \ge 2^{-960}$ (below, see Tiny products);
- $s^2$ and $\operatorname{Re}w^2 = r^2 - s^2$ as double words from exact
  squares, within $4u^2W^2$ and $30u^2W^2$, and
  $B_{3} = 3\operatorname{Re}w^2 + 2s^2$ as a double word within $110u^2W^2$;
- $V = c_{4} + \dots + c_{10}w^{6}$ by Horner's rule on pairs, with the nearest
  binary64 coefficients (`SINC_SERIES`);
- $A_{3} = r(\operatorname{Re}w^2 - 2s^2)$, $A_{4}$, and $B_{4} = 4r\operatorname{Re}w^2$
  rounded, which only enter terms below $3 \cdot 10^{-4}$;
- the real part
  $1 + c_{1}r + c_{2}\operatorname{Re}w^2 + c_{3}A_{3} + \operatorname{Re}(w^4V)$:
  the exact products $c_{1,h}\mathrm{real}$ and $c_{2,h}\operatorname{Re}w^2$
  added to 1 by two Fast2Sums ($1 > |c_{1}r|$ and the sum exceeds
  $0.8 > |c_{2}\operatorname{Re}w^2|$), and every other term in one rounded
  low word;
- $J = c_{1} + 2c_{2}r + c_{3}B_{3} + \operatorname{Im}(w^4V)/s$: the exact
  products $2c_{2,h}\mathrm{real}$ and $c_{3,h}B_{3,h}$ added to $c_{1,h}$ by two
  Fast2Sums ($|c_{1}| > 1/7 > |2c_{2}r| + |c_{3}B_{3}|$), and the rest in one
  low word; $c_{1}$, $c_{2}$, $c_{3}$ are double words (`SINC_LEADING`);
- the imaginary part $\operatorname{RN}(sJ)$ from the exact product of the
  high words and the cross terms, with the sign of $-s$ (also for a zero $s$).

`complex_sinc.py` propagates the magnitude and the error of every operation
(`Dekker` rounds the product of each fused operation first), with the
coefficient errors and the truncation after $c_{10}$ (below $2^{-74}$ of the
real part and $2^{-68}$ of $J$), and divides by the least real part and the
least $|J|$:

| | real part | $J$ |
|---|---|---|
| `Fma` | $\delta \le 0.00438u$ | $\delta \le 0.00130u$ |
| `Dekker` | $\delta \le 0.00509u$ | $\delta \le 0.00131u$ |

By the binade argument of `quotient.md` both components are within
$0.5 + 2^{-7}$ ULP. The products of the evaluation are exact (hypothesis (R)
of `multiplier.md`) except where $a$ or $b$ is tiny; there an underflowing
product errs by at most $2^{-1074}$, against terms of $J$ and of the real part
above $0.1$, and the imaginary part is handled below.

**Tiny products.** For $0 < |ab| < 2^{-960}$ (with $a, b \ne 0$) the double
word of $s$ may underflow. The kernel forms
$2^{1200}s = 2(2^{600}a)(2^{600}b)$ exactly, its product with the double word
of $J$, and rounds $2^{-1200}$ times it once with `Scaled` (`scaled.md`),
subnormal results included: within $0.5 + 2^{-7}$ ULP of the subnormal grid.

## Outside the disk

**Fast path.** For $|a| < 2^{500}$ ($a = 0$ or $|a| \ge 2^{-500}$) and
$2^{-500} \le |b| < 708$, the factors are the unevaluated sums of `sine.md`
for $\sin|a|$ and $\cos|a|$ (`Angle::radians` below $2^{18}$, `Angle::large`
above), within $\delta_{y} \le 0.00535u$ (`Fma`) or $0.00665u$ (`Dekker`),
low words below $0.000703$ and high words below $1.0008$ of the value
(`exponential/complex.md`, Binary64 factors; $a = 0$ gives the exact pairs
$(0, 0)$ and $(1, 0)$), and those of `sinh.md` for $2^{-m}\sinh|b|$ and
$2^{-m}\cosh|b|$, within $0.000128556u$ and $4.20018 \cdot 10^{-5}u$
(`Dekker`; `Fma` $0.000118700u$ and $3.82927 \cdot 10^{-5}u$), low words
below $1.1 \cdot 10^{-5}$.

`Multiplier::double_product` keeps each product $(x + x')(y + y')$ as the
exact $xy$ beside
$\operatorname{RN}(xy' + \operatorname{RN}(x'\operatorname{RN}(y + y') + e))$,
with the roundings of `complex_hyperbolic.md`; `combine` multiplies two such
products by $|a|$ or $|b|$ (exact high products, rounded tails), adds or
subtracts them by `TwoSum`, rounds the low terms once, and renormalizes by
`TwoSum`. The four terms are within the relative errors of their factors plus
the roundings, and their sum or difference is within

$$
\eta \le 0.00621u\ (\texttt{Fma}),\qquad 0.00824u\ (\texttt{Dekker})
$$

of $S|z|^2$, the error of the division of `quotient.md` by the double word
$|z|^2$ (`sum_of_squares`) included. As $|z| > 1$, $S \ge 2^{-64}$ for the real
part, and $S \ge 2^{-563}$ for the imaginary part unless $a = 0$, where the
difference is an exact $+0$; a product that underflows errs by
$2^{-1074}$, a relative $2^{-500}$ of $S$. A quotient below $2^{-1022}$ goes
to the cold path; otherwise the scaling by $2^m$, $0 \le m \le 1021$, is exact.

**Rounding.** The value $x$ before the last rounding satisfies
$|x - y| \le \eta S$ for the exact component $y$, and the rounding lemma of
`minus_one.md` ($|\operatorname{RN}(x) - y| \le \tfrac12\operatorname{ulp}(y) + \tfrac32|x - y|$, also on
the subnormal grid) with $uS < \operatorname{ulp}(S)$ gives
$0.5$ ULP $+ 1.5\eta/u$ ULP(S) $\le 0.5$ ULP $+ 2^{-6.33}$ ULP(S).

**Cold path.** Every other finite operand off the real axis dispatches via
`CompleteComplexSinc` (`Fma` or `Dekker`, bounded by `Dekker`) and takes the
same formula in `Wide` double words $(h + l)2^{e}$ (`wide.md`):
two products, a sum, the norm, and a quotient add at most $40u^2$ of $S$ per
component, and each component rounds once through `Scaled` (subnormal
results and overflow included). The factors are those of
the fast path, except: below $2^{-500}$, $\sin|a| = |a|$ and
$\sinh|b| = |b|$ within a relative $2^{-1000}$ (with $\cos|a| = \cosh|b| = 1$);
from $|b| = 1400$, $\sinh|b|$ and $\cosh|b|$ are both
$2\cosh^2(|b|/2)$, within $3e^{-|b|}$ and twice the error of the cosine pair.
`complex_sinc.py` gives $\eta \le 0.00832u$, so the cold path keeps
$0.5$ ULP $+ 2^{-6.3}$ ULP(S).

From $|b| = 2800$, $e^{|b|}/2$ exceeds every scale the format reaches:
$S \ge 2^{1960}$ for both components (with $|\cos a|, |\sin a| \ge 2^{-61.9}$ for
binary64 $a \ne 0$ and $|z| < 2^{1025}$). The kernel evaluates the brackets
with the stand-in $2^{4000}$ and returns an infinity with the computed sign
where the bracket is at least $2^{-51}$ of its terms (then the exact component
is at least $2^{1900}$), the exact $\pm 0$ of the imaginary part at $a = 0$,
and NaN otherwise.

**Overflow.** A component is infinite exactly when its value before the last
rounding reaches the threshold $\Omega$; that value is within $2^{-57}S$ of
the exact one, so an infinite component means an exact value above
$\Omega - 2^{-57}S$, and a finite one an exact value below $\Omega + 2^{-57}S$.

## Binary32

On the real axis the result is the binary32 `sinc`; operands with an infinite
or NaN component, or $|b| \ge 128$, take the binary64 kernel on the widened
operand, narrowed: a binary64 component within $0.5$ ULP $+ 2^{-6}$ ULP(S) is
within $2^{-53}|y| + 2^{-58}S$, and narrowing gives
$0.5 + 2^{-28}$ ULP plus $2^{-28}$ ULP(S).

Otherwise the components are widened and every square and product of two of
them is exact in binary64.

- **Disk.** $r = \operatorname{RN}(a^2 - b^2)$, $s = 2ab$ exactly, and the
  series to $c_{8}$ by Horner's rule on pairs in binary64, with the nearest
  binary64 coefficients: within $2^{-49.57}$ of both components (relative,
  `complex_sinc.py`, with the truncation after $c_{8}$), so
  $0.5 + 2^{-25}$ binary32 ULP.
- **Outside.** The binary64 values of the binary32 rotation of `sine.md`
  ($\sin|a|$, $\cos|a|$ within $2^{-45.06}$) and of `HyperbolicPair::binary32`
  ($\sinh|b|$, $\cosh|b|$ within $2^{-45.14}$), two products, one fused sum,
  and the division by $\operatorname{RN}(a^2 + b^2)$ give a binary64 value $x$
  with $|x - y| \le \eta S + u|x|$, $\eta \le 2^{-44}$; the rounding lemma gives
  $0.5$ ULP $+ 1.5(\eta + u)(1 + u)2^{24}$ ULP(S) $\le 0.5$ ULP $+ 2^{-19.5}$ ULP(S).
  Every binary64 value is normal ($|b| \ge 2^{-149}$, $|z|^2 \le 2^{257}$).
