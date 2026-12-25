# Shared steps of the error kernels

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `Gaussian::odd` | $a \in [2^{-900}, 1/4)$, degree-7 $p(a^2)$ with $\vert c_{1}\vert/16 < c_{0}$ | Double word $h + l \approx a\thinspace p(a^2)$; underflow adds $\le 2^{-1069}$ for $a < 2^{-485}$ |
| `Gaussian::binade`, `Gaussian::row` | $x \ge 0$ in binade $[2^e, 2^{e+1})$, $\vert t\vert \le h = 2^{e-5}$, $\vert b_{1}\vert h < b_{0}$ | Exact $t = x - c$ and degree-10 double word $h + l \approx p(t)$ |
| `Gaussian::product` | $e^y = s(1 + T^\ast)$ (`reduce_sum`), $h + l$ within $\delta_{G}$ of $G$, normal $sh$ | Two-word product $P + \operatorname{RN}(sw + P_{e})$ for $sG(1 + T^\ast)$ |
| `Gaussian::cold` | Same as `product`, subnormal or overflow exponent | Exact sum $T_{h}h + T_{h}w$ (`Scaled`) scaled by $2^m$, single final rounding |
| `Gaussian::tiny` | $\vert x\vert < 2^{-900}$ | Single rounding of $(c_{0} + c_{0,l})x$; tail $\vert\delta\vert < 2^{-1799}$ |
| `Gaussian::odd32`, `binade32`, `row32` | Binary32 operand widened to binary64 | Exact $a^2$ / exact $t$ ($\vert t\vert \le 2^{e-4}$), single-word degree-5 / degree-8 evaluation |

Hypotheses: `multiplier.md` notation ($u = 2^{-53}$) and range hypothesis (R)
except where a step states its underflow terms; the coefficient words come
from a table whose certificate (`erf.py`, `dawson.py`) checks the conditions
named below. Each step gives the quantities that the certificates bound: for
every rounded operation, $u$ times the bound on its operand magnitude plus
the propagated error, with `Dekker` rounding the product of every `mul_add`
first.

## Odd series

`Gaussian::odd` evaluates $a\thinspace p(a^2)$ for $a \in [2^{-900}, 1/4)$,
$p(s) = c_{0} + c_{1}s + s^2q(s)$ of degree 7 with $c_{0}$ and $c_{1}$ as
double words, and $|c_{1}|/16 < c_{0}$:

- $s + s_{l} = a^2$ exactly (`two_product`) for $a \ge 2^{-485}$, with
  $|s_{l}| \le us$ and $s \le 1/16$. For $2^{-900} \le a < 2^{-485}$ the
  operations on values below $2^{-970}$ each round within $2^{-1075}$ and enter
  $h + l$ with factors below 2; fewer than 32 of them move it by at most
  $2^{-1069}$.
- $\pi + \pi_{l} = c_{1}s$ exactly; $h_{0} = \operatorname{RN}(c_{0} + \pi)$ with
  $e = (c_{0} - h_{0}) + \pi$ exact (Fast2Sum, $|\pi| < c_{0}$), $|e| \le u|h_{0}|$.
- $\rho = \operatorname{RN}(e + \operatorname{RN}(\pi_{l} + c_{0,l}))$,
  $\rho_{1} = \operatorname{RN}(c_{1}s_{l} + \rho)$,
  $\rho_{2} = \operatorname{RN}(c_{1,l}s + \rho_{1})$, and
  $l_{0} = \operatorname{RN}(s^2\hat q + \rho_{2})$, where $s^2 = \operatorname{RN}(s \cdot s)$
  and $\hat q$ is $q$ in Estrin order: pairs $c_{i} + c_{i + 1}s$,
  joined by $s^2$.
- $h + \epsilon = a h_{0}$ exactly: the exponents sum to at least
  $-900 > e_{\min} + p - 1 = -970$; $l = \operatorname{RN}(a l_{0} + \epsilon)$
  with $|\epsilon| \le ua|h_{0}|$.

Without roundings $h_{0} + l_{0}$ is
$c_{0} + c_{0,l} + c_{1}s + c_{1}s_{l} + c_{1,l}s + s^2q(s)$, which differs from
$p(a^2) = p(s + s_{l})$ by at most $|c_{1,l}s_{l}| + |s_{l}|\max|(s^2q)'|$, with
$|(s^2q)'| \le \sum_{k \ge 2} k|c_{k}|s^{k - 1}$.

## Rows of sixteen per binade

`Gaussian::binade` takes $x \ge 0$ in a table that starts at the binade whose
word, shifted by 48, is `base`. The word shifted by 48 keeps the exponent and
the first four fraction bits, so the row is that less `base`, and the middle
$c$ keeps those bits and sets the next one: $c$ lies in the binade of $x$, so
$t = x - c$ is exact (Sterbenz) and $|t| \le h = 2^{e - 5}$ in the binade
$[2^e, 2^{e + 1})$.

`Gaussian::row` evaluates the polynomial $p(t)$ of degree 10 of a row, with
$b_{0}$, $b_{1}$ as double words and $|t| \le h$ where $|b_{1}|h < b_{0}$, as
above: $b_{0} + b_{1}t$ by `Fast2Sum` with its exact error, $\rho$,
$\rho_{1} = \operatorname{RN}(b_{1,l}t + \rho)$, and
$l = \operatorname{RN}(t^2\hat q + \rho_{1})$, with the pairs joined by $t^2$
and $t^4$. Without roundings $h + l = p(t)$. Callers with other rows give the
exact $t$ themselves (`erf.md`).

## Product with an exponential

`Gaussian::product` multiplies $e^{y} = s(1 + T^\ast)$, given as
$s = 2^m T_{h}$ and the tail $t$ of `Power::reduce_sum`, by a double word
$h + l$ within a relative $\delta_{G}$ of a value $G$:

$$
\sigma = \operatorname{RN}(h + l),\qquad
w = \operatorname{RN}(t\sigma + l),\qquad
\bigl(P, \operatorname{RN}(sw + P_{e})\bigr),
$$

with $P + P_{e} = sh$ exactly (`two_product`), which the callers' ranges keep
normal; the real kernels round the sum of the two words once. By `exp.md` (base $e$) and `pow.md` (the low word of $y$),
$|t| \le \tau = 0.0027113$ and $|t - T^\ast| \le \varepsilon_{t} = 0.00567u$:
the sum of `exp.md` for $b = e$ is $0.0056478u$, `Dekker` adds
$1.5 \cdot 10^{-5}u$ to the other roundings, and the $2^{-77.9}$ of `pow.md` in
place of $2^{-78}$ adds less than $10^{-8}u$. Without roundings the value is
$s(h + l)(1 + t)$, and

$$
\bigl|s(h + l)(1 + t) - sG(1 + T^\ast)\bigr| \le sG\bigl(\delta_{G}(1 + \tau) + \varepsilon_{t}\bigr),\qquad
sG(1 + T^\ast) \ge sG(1 - \tau - \varepsilon_{t}).
$$

The roundings of $\sigma$ (times $|t|$), of $w$, and of
$\operatorname{RN}(sw + P_{e})$ add $s\tau u|h + l| + su|w|$ and
$u|sw + P_{e}|$, with $|P_{e}| \le us|h|$; `Dekker` adds $su\tau|\sigma|$ and
$su|w|$ for the products.

`Gaussian::cold` forms the exact sum $T_{h}h + T_{h}w$ of two products
(`Fma` or `Dekker` for $w$), scales it by $2^m$, and rounds once (`scaled.md`),
into the subnormal range or to $\pm\infty$ as the exact sum does. Its error is
the sum above without the rounding of $\operatorname{RN}(sw + P_{e})$.

## Tiny operands

`Gaussian::tiny` rounds $(c_{0} + c_{0,l})x$ once (`scaled.md`) for
$|x| < 2^{-900}$, where the odd series is $c_{0}x(1 + \delta)$ with
$|\delta| < 2^{-1799}$.

## Binary32 steps

- `Gaussian::odd32`: $a^2$ is exact in binary64 (24 significant bits squared,
  at least $2^{-298}$), and $a\thinspace p(a^2)$ of degree 5 is evaluated in
  single words, pairs joined by $s^2$, then multiplied by $a$.
- `Gaussian::binade32`: eight rows per binade from the binade whose word,
  shifted by 49, is `base`; the row, the middle, and the exact $t$ as above
  with $h = 2^{e - 4}$, and `Gaussian::row32`: $p(t)$ of degree 8 in single
  words.
- `Power::exponential32` (`exp.rs`): the binary32 reduction of `exp.md` at a
  binary64 $y$ with $|y| < 128$, whose value $\operatorname{RN}(s + st)$ is
  within a relative $2^{-42.1}$ of $e^{y}$.
