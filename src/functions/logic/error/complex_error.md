# The complex error functions

For $z = x + iy$, $a = |x|$, $b = |y|$, the kernels evaluate $w(z)$,
$\operatorname{erfcx} z = w(iz)$, $D(z)$, $\operatorname{erf} z$,
$\operatorname{erfc} z$, and $\operatorname{erfi} z = -i\operatorname{erf}(iz)$.
Errors are in ulps of the exact value per component (`multiplier.md`
notation, $u = 2^{-53}$), for both multipliers; ULP(S) is the ulp of $S$ in
the format, subnormal ulps included. `faddeeva.md` and `faddeeva_series.md`
give the errors of the first-quadrant kernels, `faddeeva_narrow.md` those of
their single-word series (binary32), and `faddeeva_wide.md` those of their
`Wide` forms; `faddeeva.py` and `faddeeva_narrow.py` certify the
coefficients below.

| Component | binary64 | binary32 |
|---|---|---|
| $w$ for $y \ge 0$, $\operatorname{erfcx}$ for $x \ge 0$ | $\le 0.5 + 2^{-4.76}$ ULP | $\le 0.5 + 2^{-13.41}$ ULP |
| $D$ for $\vert y\vert \le 1/2$, $\vert x\vert \notin [1/4, 5/4]$ (and its real part on $[1/4, 5/4]$) | $\le 0.5 + 2^{-5.35}$ ULP | $\le 0.5 + 2^{-14.76}$ ULP |
| every other component | $\le 0.5$ ULP $+ 2^{-4.19}$ ULP(S) | $\le 0.5$ ULP $+ 2^{-13.41}$ ULP(S) |

## Magnitudes

With $E = e^{-z^2}$ and the allowance
$A(c) = 2^{-25}\min(1, 2ab)|E||c|$ for a term $E c$ (it covers the error of
the reduced phase $2ab$, which is absolute where $2ab \ge \pi/128$):

- $w$, $y < 0$: $w(z) = 2E - w(-z)$; $S_{\mathrm{re}} = 2|\operatorname{Re} E| + |\operatorname{Re} w(-z)| + A(2)$ and likewise for the imaginary part.
- $\operatorname{erfcx}$, $x < 0$: the same at $iz$.
- $D$, $b \le 1/2$, $a \in [1/4, 5/4]$: $S_{\mathrm{im}} = b$ (the
  imaginary part is $y$ times a mean of $\operatorname{Re} D'$, which vanishes
  near $x_{0} = 0.92414$).
- $D$, $b > 1/2$: $D = -\tfrac{i\sqrt\pi}{2}(w - E)$;
  $S_{\mathrm{re}} = \tfrac{\sqrt\pi}{2}(|\operatorname{Im} w| + |\operatorname{Im} E| + A(1))$ and
  $S_{\mathrm{im}} = \tfrac{\sqrt\pi}{2}(|\operatorname{Re} w| + |\operatorname{Re} E| + A(1))$.
- $\operatorname{erf}$, $a < 1/2$: $\operatorname{erf} z = i\kappa E\overline{D(b + ia)}$, $D(b + ia) = \alpha + i\beta$;
  $S_{\mathrm{re}} = \kappa(|\beta E_{r}| + |\alpha E_{i}| + A(|\alpha| + |\beta|))$ and
  $S_{\mathrm{im}} = \kappa(|\alpha E_{r}| + |\beta E_{i}| + A(|\alpha| + |\beta|))$.
- $\operatorname{erf}$, $a \ge 1/2$, and $\operatorname{erfc}$: $P = E\overline{w(b + ia)}$, $w(b + ia) = W$;
  $S(P_{r}) = |E_{r}W_{r}| + |E_{i}W_{i}| + A(|W_{r}| + |W_{i}|)$,
  $S(P_{i}) = |E_{i}W_{r}| + |E_{r}W_{i}| + A(|W_{r}| + |W_{i}|)$;
  $\operatorname{erf}$ adds 1 to the real one, $\operatorname{erfc}$ adds 2 for $x < 0$.
- $\operatorname{erfi}$: those of $\operatorname{erf}$ at $iz$, the components exchanged.

Where the terms of a component keep one sign, $S$ is the magnitude of the
component plus the allowance.

## Symmetries

- $w(-\bar z) = \overline{w(z)}$: $w$ at $(a, y)$ for $y \ge 0$, the
  imaginary part with the sign of $x$; $w(z) = 2e^{-z^2} - w(-z)$ for $y < 0$,
  with $w(-z)$ at $(a, b)$ and $\operatorname{Im} e^{-z^2}$ with the sign of
  $xb$ (evaluated directly as $E + i\kappa\overline{D(a + ib)}$ on the P2
  band $b \le 1/2$, $1/2 < a < 8$ by `quadrant_band`).
- $D$ and $\operatorname{erf}$ odd, with $f(\bar z) = \overline{f(z)}$: the
  first-quadrant value at $(a, b)$, the real part with the sign of $x$ and
  the imaginary part with the sign of $y$.
- $\operatorname{erfc} z = 1 - \operatorname{erf} z$ via the $D$ strip on
  $a \le 1/2, b > 1/2$ (avoiding a double evaluation of $e^{-z^2}$), and
  $E\overline{w(b + ia)}$ for $x \ge 0$ or $2 - \operatorname{erfc}(-z)$ for
  $x < 0$ elsewhere, the imaginary part with the sign of $y$ in both;
  $\operatorname{erf}$ likewise uses the $D$ strip for $a < 1/2$ and for
  $a = 1/2, b > 1/2$.

Each sign is applied by an exact flip of the sign bit.

## Fast paths

Components in $[2^{-900}, 2^{20})$ and $|y^2 - x^2| < 700$ (`EXPONENT`), so
that the scale $2^m$ of $e^{-z^2}$ lies in $[2^{-1011}, 2^{1011}]$ (both
$2^m$ and $2\cdot 2^m \le 2^{1012}$ stay normal); for $w$ with $y \ge 0$,
$a$ in that range, $b < 2^{20}$, and $b \ge 2^{-900}$ from $a = 26$ on. The
kernels of `faddeeva.md` give each term; each product of two double words is
`double_product`, each sum `TwoSum` with the low words added once, and the
scale multiplies both words (a low word that becomes subnormal in a sum adds
at most $2^{-1075} \le 2^{-64}|E|$). Where a scaled product $(h + l)2^m$ is
returned directly (`scale_round`), values at or above $2^{-1021}$
(`NORMAL_GUARD`) stay strictly normal so multiplying by $2^m$ is exact (one
rounding total), and values below $2^{-1021}$ round once through
`Wide::round` so subnormal outputs never double-round.

With $a, b \in [2^{-900}, 2^{20})$ and $|b^2 - a^2| \ge 750$ (`DECAYED`, so
the exact $|b^2 - a^2| \ge 749.999$ since $a^2, b^2 < 2^{40}$):

- $w$ for $y < 0$ and $b^2 - a^2 \le -750$: $2|e^{-z^2}| < 2^{-1081}$ is below
  $2^{-170}$ of either component of $w(-z)$, so $-w(-z)$ is returned directly.
- $w$ for $y < 0$ and $D$, with $b^2 - a^2 \ge 750$: whenever $|\cos 2ab|$ and
  $|\sin 2ab|$ from `phase_trig` both exceed $10^{-4}$, both components exceed
  $2^{1060}$ and overflow with the exact signs of $2e^{-z^2}$ for $w$, and of
  $-\tfrac{i\sqrt\pi}{2}e^{-z^2}$ for $D$ (the prefactor is
  $+\tfrac{i\sqrt\pi}{2}e^{-z^2}$ only for $y \ge 0$, where $w$ is negligible).
- $\operatorname{erf}$ and $\operatorname{erfc}$: $w(b + ia)$ agrees with
  $(a + ib)/(\sqrt\pi(a^2 + b^2))$ within $0.003/(\sqrt\pi\sqrt{a^2 + b^2})$
  (plus $e^{a^2 - b^2}$ for $b > a$, which multiplies $e^{-z^2}$ to $1$).
  Whenever both components of $(a\cos 2ab - b\sin 2ab, b\cos 2ab + a\sin 2ab)$
  exceed $0.02\max(a, b)$, their signs are exact: for $b^2 - a^2 \ge 750$ both
  components exceed $2^{1051}$ and overflow with those signs, and for
  $b^2 - a^2 \le -750$ the exponential term lies below $2^{-1087} < 2^{-1075}$
  and underflows to signed zero (or leaves $\pm 1$ and $2$ unchanged).
  Operands failing the margin fall through to `ExtremeComplexError`.

## Special values and the cold path

- A NaN component gives NaN in both.
- **Axes**, where a component is an exact zero:
  $w(\pm 0 + iy) = \operatorname{erfcx}(y) \pm i0$;
  $D(x \pm i0) = D(x) \pm i0$, and $D(\pm 0 + iy)$ has real part $\pm 0$
  (with $D(\pm 0 + i(\pm\infty)) = \pm 0 + i(\pm\infty)$);
  $\operatorname{erf}(x \pm i0) = \operatorname{erf} x \pm i0$,
  $\operatorname{erf}(\pm 0 + iy) = \pm 0 + i\operatorname{erfi} y$;
  $\operatorname{erfc}(x \pm i0) = \operatorname{erfc} x \mp i0$,
  $\operatorname{erfc}(\pm 0 + iy) = 1 - i\operatorname{erfi} y$; each real
  function with its bound (`erf.md`, `dawson.md`).
- **Infinite components** off the axes: $w \to 0$ for $y \ge 0$ and as
  $|x| \to \infty$, with the signs of $i/(\sqrt\pi z)$ ($+0$, or $-0$ for
  $y < 0$, and the sign of $x$); $D \to 0$ as $|x| \to \infty$ with the
  signs of $1/(2z)$; $\operatorname{erf} \to \pm 1$ and
  $\operatorname{erfc} \to 0$ or $2$ as $x \to \pm\infty$, the imaginary part
  a zero with the sign of the first-order term on the real axis
  ($y$, and $-y$ for $\operatorname{erfc}$); NaN where $|y| = \infty$
  (and for $w$, $y = -\infty$), where $e^{-z^2}$ has no limit.
- **Other finite operands** in `Wide` (`faddeeva_wide.md`), each component
  rounded once. A component below $2^{-900}$, the other below $2^{20}$, is
  lifted by $2^{200}$: in $[2^{-874}, 2^{-700})$ every term beyond the first
  order in it is below $2^{-1300}$ of the first, so each component odd in it
  is $2^{-200}$ times its value at the lifted operand and each even one is
  its value there. For $w$ only the real part of the operand is lifted
  ($\operatorname{Re} w$ is even and $\operatorname{Im} w$ odd in $x$); for
  $\operatorname{erfc}$ with a lifted $a$, $1 - \operatorname{erf}$, whose
  real part is odd in $a$. With the other component from $2^{20}$ on, the
  asymptotic forms take the tiny one as it is.

## Errors

Every component is a sum of products of the first-quadrant values $W$
(within $\epsilon_{w}$ relative per component), $D$, and $E$ (within
$\epsilon_{r}|E_{c}| + \epsilon_{a}|E|$, where $\epsilon_{a}$ enters only for
$2ab \ge \pi/128$). A product of two terms is within the sum of their relative
errors plus $3u^2$, so each component stays within

$$
(\epsilon_{w} + \epsilon_{r} + 4u^2)S + \epsilon_{a}|E|\sum|c|,
$$

where the second term is absorbed by $2^{25}\cdot 128\epsilon_{a}/\pi$. With
$\epsilon_{w} \le 2^{-57.76}$, $\epsilon_{r} \le 2^{-59.28}$, and
$\epsilon_{a} \le 2^{-90.99}$, the combined coefficient is at most $2^{-57.19}$
(and $2^{-60.29}$ for $D$ on $[1/4, 5/4]$ against $b$).

In $\operatorname{erf} z = i\kappa E\overline{D(b + ia)}$ with
$b \in [1/4, 5/4]$ and $a < 1/2$, the error of $\beta$ is at most
$2^{-60.29}a$; since $|\beta|/a + 2b|\alpha| \ge 0.34$ and $\tan(2ab) \ge 2ab$
on $(0, 5/4]$, $|\beta E_{r}| + |\alpha E_{i}| \ge 0.34 a|E_{r}|$ and the total
relative error against $S_{\mathrm{re}}$ stays below $2^{-57.40}$ (and below
$2^{-58.6}$ against $S_{\mathrm{im}}$).

On the mirrored $D$-strip path of $\operatorname{erfc}$ (and of
$\operatorname{erf}$ at $a = 1/2$, $b > 1/2$), where $S$ is the $w$-form
$S(P_{r})$ or $S(P_{i})$, the mediant bound over the three positive terms
$|E_{r}|W_{r}$, $|E_{i}|W_{i}$, and $A(|W_{r}| + |W_{i}|)$ gives at most
$2^{-57.24}$ for $1/2 < b < 8$ (`faddeeva.py`, including the $7u^2$ rounding
of $1 - \operatorname{erf}$ using
$1 \le |\operatorname{erfc}| + |\operatorname{erf}| \le 2.73\thinspace S(P_{r})$).
For $b \ge 8$, $e^{a^2 - b^2} \le e^{1/4 - 64}$ lies below $2^{-80}$ of $W_{r}$
(where $\cos 2ab < 0$ implies $a > \pi/(4b)$) and of $W_{i}$, so
$S_{D}/S_{w} \le 1 + 2^{-80}$ and the error stays below $2^{-57.7}$. The cold
path adds below $2^{-100}$.

The result rounded once is within half an ULP of the computed value: each
component is within $0.5$ ULP $+ 2^{53}\cdot 2^{-57.19}$ ULP($S$)
$< 0.5$ ULP $+ 2^{-4.19}$ ULP($S$), the relative components of $w$ and
$\operatorname{erfcx}$ within $0.5 + 2^{-4.76}$ ULP, and those of $D$ within
$0.5 + 2^{-5.35}$ ULP (`faddeeva.md`).

## Binary32

The operand is widened, and the kernels run the compositions and special values
above with the single-word series of `faddeeva_narrow.md` in place of the
double-word ones; $e^{-z^2}$ and the cold paths are the binary64 ones. With
those errors in place of $\epsilon_{w}$ and the errors of $D$, the argument
above gives, before the binary64 rounding of each component
(`faddeeva_narrow.py`):

- $w$ and $\operatorname{erfcx}$ relative: $2^{-37.41}$ (the rows of $F$
  near the imaginary axis);
- $D$ relative: $2^{-38.76}$;
- the mixed coefficient: $2^{-37.41}$, of which $\operatorname{erf}$ with
  $b \in [1/4, 5/4]$, $a < 1/2$ is $N/0.34$ plus the relative errors of
  $\alpha$ and $E$, $2^{-37.67}$ ($N = 2^{-40.13}$ per unit $y$).

A binary64 value within relative $\delta$ of the exact one, rounded to binary64
and then to binary32, is within $0.5 + 2^{24}(\delta + u)$ binary32 ULP
(`product.md`), and likewise against binary32 ULP($S$): each component of $w$
and $\operatorname{erfcx}$ is within $0.5 + 2^{-13.41}$ ULP, the relative parts
of $D$ within $0.5 + 2^{-14.76}$ ULP, and every other component within
$0.5$ ULP $+ 2^{-13.41}$ ULP($S$). A component overflows when its binary64
value lies beyond the binary32 range.
