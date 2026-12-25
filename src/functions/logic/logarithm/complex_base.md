# Complex logarithm with a base

For $z = x + iy$ and $b$ with the principal logarithms
$\ln z = \lambda + i\theta$ and $\ln b = \mu + i\phi$,

$$
\log_{b} z = \frac{\ln z}{\ln b}
= \frac{\lambda\mu + \theta\phi}{\mu^2 + \phi^2} + i\thinspace\frac{\theta\mu - \lambda\phi}{\mu^2 + \phi^2}.
$$

Errors are in ulps of the exact value per component (`multiplier.md`
notation, $u = 2^{-53}$), for both multipliers; ULP(S) is the ulp of $S$ in
the format. `complex_base.py` certifies the error sums below, with the errors
of `complex.py`, `log.py`, and `arctangent.py`.

Each component vanishes on curves of operands (the real part where
$\lambda\mu = -\theta\phi$, the imaginary part where $\theta\mu = \lambda\phi$,
as at $z = b$), so its error is bounded against the magnitude of its two
terms,

$$
S_{\mathrm{re}} = \frac{|\lambda\mu| + |\theta\phi|}{\mu^2 + \phi^2},
\qquad
S_{\mathrm{im}} = \frac{|\theta\mu| + |\lambda\phi|}{\mu^2 + \phi^2}.
$$

Where a part of $\ln z$ or $\ln b$ is zero ($\lambda = 0$ at $|z| = 1$,
$\theta = 0$ for $z > 0$, $\mu = 0$ at $|b| = 1$, $\phi = 0$ for $b > 0$),
each component has one term, $S$ is its magnitude, and the bound is relative.

| Component | binary64 | binary32 |
|---|---|---|
| a part of $\ln z$ or $\ln b$ is zero (a positive real base among them) | $\le 0.5 + 2^{-5}$ ULP | $\le 0.5 + 2^{-16}$ ULP |
| otherwise | $\le 0.5$ ULP $+ 2^{-4}$ ULP(S) | $\le 0.5$ ULP $+ 2^{-15}$ ULP(S) |

The binary32 kernel and its proof are in `complex_binary32.rs` and
`complex_binary32.md`; its special values are those below, narrowed.

## Special values

Where $z$ or $b$ is zero or has an infinite or NaN component, or $b = 1$,
the result is the complex quotient of `quotient.md` (C11 Annex G) of the
values of the complex `ln` (`complex.md`) at $z$ and $b$. Every other base has
$\ln b \ne 0$, and every other operand gives finite logarithms.

A numerator that the kernel forms as an exact zero gives a zero component
with the sign of the IEEE numerator, $\lambda_{h}\mu_{h} + \theta_{h}\phi_{h}$
or $\theta_{h}\mu_{h} - \lambda_{h}\phi_{h}$ with each product rounded, on the
high words of the computed parts: the rounded
parts on the fast path, and on the cold path the high words of the `Wide`
values, which have the same signs and differ from the rounded parts by powers
of two, so the sign is the same wherever each product has a zero factor or
the two products are equal. So $\log_{2} 1 = +0 + i0$,
$\log_{1/2} 1 = +0 - i0$, and $\log_{z} z = 1 + i0$.

## Parts of the logarithms

`natural` gives $\ln z$ where the larger magnitude $a$ of the components is in
$[2^{-500}, 2^{500})$ and the smaller is zero or at least $2^{-500}$:

- **On an axis**, $\lambda$ is the real logarithm of $a$, the unevaluated sum
  $H + T$ of `Reduction::evaluate` (`log.md`, base $e$), and $\theta$ is the
  double word of $0$, $\pi$, or $\pi/2$ (within a relative $2^{-107}$,
  `arctangent.md`) with the sign of $y$.
- **Away from 1** ($|n - 1| > 2^{-20}$ for the rounded $n$ of $x^2 + y^2$),
  $\lambda = \ln(n + l)/2$ from `Reduction::evaluate_sum`, as for the complex
  `ln` (`complex.md`, **Away from 1**).
- **Near 1**, $\lambda = \ln(1 + D)/2$ from the series of `complex.md`
  (**Near 1**) where $|s| \ge 2^{-36}$ or the three square errors are zero, so
  that Fast2Sum gives the double word of $D$; otherwise `natural` returns
  `None` and the cold path forms $D$ exactly.
- **The angle** is that of `Bearing::inside` (`arctangent.md`), both
  magnitudes being in the window, with the sign of $y$.

Each unevaluated sum is renormalized by `TwoSum` (exact) into a double word
$(h, l)$ with $|l| \le u|h|$, whose high word is the rounded part. The relative
errors before the last rounding (`complex_base.py`, from `complex.py`,
`log.py`, and `arctangent.py`):

| | $\lambda$ away | $\lambda$ near 1 | $\lambda$ on an axis | $\theta$ |
|---|---|---|---|---|
| `Fma` | $\le 0.006777u$ | $\le 0.001957u$ | $\le 0.006015u$ | $\le 0.002116u$ |
| `Dekker` | $\le 0.006783u$ | $\le 0.001957u$ | $\le 0.006020u$ | $\le 0.002401u$ |

so every part is within $\delta \le 0.006783u$ of itself. A part that is zero
is formed exactly: $\lambda = 0$ only at $z = \pm 1, \pm i$ (no other point
with binary components has $x^2 + y^2 = 1$), on an axis, where the reduction
of 1 gives $+0$ (`log.md`), and $\theta = 0$ only for $x > 0$, $y = \pm 0$.
$\ln b = 0$ only at $b = 1$.

## Fast path

`fast` runs where `natural` applies to $z$ and $b$, every high word is zero or
at least $2^{-450}$ in magnitude, and $b \ne 1$.

**Numerators.** `Multiplier::double_product` (`multiplier.md`) multiplies
the double words, the one with the larger high word first, so the products
commute: at $z = b$ the two products of $\theta\mu - \lambda\phi$ are equal and
the real numerator is formed as the norm. With $|x_{l}| \le u|x|$ and
$|y_{l}| \le u|y|$, $\operatorname{RN}(y + y_{l}) = y$, and the roundings of
`multiplier.md` total at most $6.01u^2|xy|$ (`Fma`) or $8.01u^2|xy|$ (`Dekker`),
with a low word below $3.02u|xy|$. `combine` adds two products by `TwoSum` of
the high words, rounds the sum of the low words, adds the error of the high
sum, and renormalizes by `TwoSum`: two more roundings, below $7.1u^2$ of the
sum $T$ of the magnitudes of the products. In all, each numerator and the
norm $\mu^2 + \phi^2$ is a double word with $|l| \le u|h|$ within

$$
A \le 13.01u^2\ (\texttt{Fma}),\qquad 15.01u^2\ (\texttt{Dekker})
$$

of $T$. With the parts within $\delta$, the numerator of a component is
within $\varepsilon S|\ln b|^2$ of the exact one and the norm within
$\varepsilon|\ln b|^2$, where $\varepsilon = 2\delta + \delta^2 + A(1 + \delta)^2$.

**Division.** `Multiplier::divide` with $\operatorname{RN}(1/n_{h})$ for the
norm $n_{h} + n_{l}$ gives the quotient of the double words within $71u^2$ of
itself (`norm.md`, **Division**). The quotient of the computed numerator and
norm is within $2\varepsilon S/(1 - \varepsilon)$ of the exact component $y$,
so the value $x$ before the last rounding satisfies

$$
|x - y| \le \eta S, \qquad \eta \le 0.02714u
$$

for both multipliers (`complex_base.py`). An exact zero numerator gives
$x = 0$, within the same bound.

**Range.** Every product of two nonzero parts is at least $2^{-900}$, and the
parts are below $746$, so the norm lies in $[2^{-900}, 2^{21})$, $S|\ln b|^2$
is at least $2^{-900}$, and every quotient is below $2^{921}$. A rounding that
underflows (a low word or the error of a product) errs by at most
$2^{-1075}$, below $2^{-175}$ of $S|\ln b|^2$ or of the norm. A component below
$2^{-1000}$ with a nonzero numerator leaves for the cold path.

**Rounding.** The rounding lemma of `minus_one.md`
($|\operatorname{RN}(x) - y| \le \tfrac12\operatorname{ulp}(y) + \tfrac32|x - y|$)
with $uS < \operatorname{ulp}(S)$ gives
$0.5$ ULP $+ 1.5\eta/u$ ULP(S) $\le 0.5$ ULP $+ 2^{-4.61}$ ULP(S). Where a part
is zero, $S = |y|$ and the binade argument of `quotient.md` gives
$0.5 + \eta/u \le 0.5 + 2^{-5.2}$ ULP.

## Cold path

Every other operand with finite nonzero $z$ and $b$, $b \ne 1$, dispatches via
`CompleteComplexBaseLogarithm` (`Fma` or `Dekker`, bounded by `Dekker`) and
takes the same formula in `Wide` double words $(h + l)2^{e}$ (`wide.md`),
whose products are within $3u^2$, sums within $2u^2$ of the sum
of the magnitudes (a term below $2^{-900}$ of the other dropped, a relative
$2^{-899}$), and quotients within $20u^2$. The parts:

- **Near 1.** `Scaled` forms $D = x^2 + y^2 - 1$ exactly, a multiple of
  $2^{-2148}$. Where $|\operatorname{RN}(D)| \le 2^{-20}$, the double word of
  $2^{1100k}D$ for the least $k \in \lbrace 0, 1, 2\rbrace$ that puts its high
  word in $[2^{-968}, 2^{132})$ (one rounding of the exact remainder, within
  $u^2|D|$) gives $D$ in `Wide`, and $\lambda = (D - D^2/2 + D^3/3)/2$ with the
  truncation $D^4/(4(1 - |D|))$ against $|\ln(1 + D)| \ge |D|(1 - |D|/2)$:
  within $0.001954u$ of $\lambda$. $D = 0$ gives $\lambda = 0$ exactly.
- **Inside the window.** For $a \in [2^{-500}, 2^{500})$ and
  $|\operatorname{RN}(D)| > 2^{-20}$, `sum_of_squares` gives $n + l$ within
  $3.2u^2$ with $|l| \le 2.02un$, and `Reduction::evaluate_sum` gives
  $\lambda$ as **Away from 1** (bounded by `Dekker`), within $0.006783u$. A
  smaller
  component below $2^{-500}$ loses at most $2^{-1070}$ of $|z|^2 \ge 2^{-1000}$
  in its square, below $2^{-79}$ of $\lambda$.
- **Beyond.** For $a \notin [2^{-500}, 2^{500})$, with $h$ the exponent of
  $a$, the components scaled by $2^{-h}$ (exactly, or with a smaller one
  losing $2^{-1075}$) give $m = |z|^2 4^{-h} \in [1, 8)$ as a double word by
  `sum_of_squares`, $\ln m$ from `Reduction::evaluate_sum` within an absolute
  error that `complex_base.py` bounds over every subinterval and
  $0 \le k \le 3$, and $2h\ln 2$ from the split $K_{h} + K_{l}$ of `LOG_SCALES`
  ($|2h| \le 2150$, $2hK_{h}$ exact, $2hK_{l}$ plus the product error rounded).
  Against $|\ln|z|^2| \ge 1000\ln 2 - \ln 8$, $\lambda$ is within
  $2^{-23.7}u$ of itself.
- **The angle** of `Bearing::of` (`arctangent.md`, every path) within
  $0.002401u$; where it is below $2^{-499}$ and $y \ne 0$ (so $x > 0$), the
  angle is $|y|/x$ within a relative $2^{-998}$, formed by `Wide::over`.

The numerators and the norm add $3u^2 + 2u^2$ of their terms, and the
quotient $20u^2$: `complex_base.py` gives $\eta \le 0.02714u$, and each
component rounds once through `Scaled` (subnormal results and overflow
included), so the bounds of the fast path hold. Where a numerator is an exact
zero, the component is a signed zero as above.

**Overflow.** Only the cold path overflows ($|\ln b|$ reaches down to
$2^{-1074}$, at $b = 1 + i2^{-1074}$). A component is infinite exactly when
its value before the last rounding reaches the threshold $\Omega$; that value
is within $2^{-57}S$ of the exact one, so an infinite component means an
exact value above $\Omega - 2^{-57}S$, and a finite one an exact value below
$\Omega + 2^{-57}S$.
