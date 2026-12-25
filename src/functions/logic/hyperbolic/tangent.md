# Complex hyperbolic tangent, cotangent, secant, and cosecant

Errors are in ulps of the exact value, per component (`multiplier.md`
notation, $u = 2^{-53}$), for both multipliers; subnormal bounds are in ulps
of the subnormal grid. `tangent.py` certifies the ranges and the error sums
used below. For $z = a + ib$,

$$
\tanh z = \frac{\sinh a\cosh a + i\sin b\cos b}{\sinh^2 a + \cos^2 b}, \qquad
\coth z = \frac{\sinh a\cosh a - i\sin b\cos b}{\sinh^2 a + \sin^2 b},
$$

$$
\operatorname{sech} z = \frac{\cosh a\cos b - i\sinh a\sin b}{\sinh^2 a + \cos^2 b}, \qquad
\operatorname{csch} z = \frac{\sinh a\cos b - i\cosh a\sin b}{\sinh^2 a + \sin^2 b}.
$$

Each denominator is a sum of two squares, so nothing cancels.

| Function | binary64 | binary32 |
|---|---|---|
| `tanh`, `coth`, `sech`, `csch`, `tan`, `cot`, `sec`, `csc` | $\le 0.5 + 2^{-5}$ ULP; subnormal components $\le 0.75 + 2^{-6}$ | $\le 0.5 + 2^{-19}$ ULP |

## Special values

- $b = \pm 0$: the real `tanh`, `coth`, `sech`, `csch` (`sinh.md`), with
  the imaginary zero signed as its numerator: $\pm 0$ with the sign of $b$ for
  $\tanh$, and of $-b$ for $\coth$ and $\operatorname{csch}$, and the product
  of the signs of $-a$ and $b$ for $\operatorname{sech}$. So $\pm 1 \pm i0$ and
  $+0 \pm i0$ at infinite $a$, and NaN with that zero at a NaN $a$.
- $\tanh$ with an infinite or NaN component follows C11 Annex G (G.6.2.6):
  $\pm 1 + i0\sin 2b$ at $a = \pm\infty$ with finite $b$, the zero signed as
  $\sin b\cos b$ from the real `sin_cos`; $\pm 1 \pm i0$ with the sign of $b$
  at $a = \pm\infty$ with infinite or NaN $b$ (Annex G leaves this sign open);
  $\pm 0 + i\mathrm{NaN}$ at $a = \pm 0$ with infinite or NaN $b$ (C23);
  $\mathrm{NaN} + i\mathrm{NaN}$ otherwise.
- $\coth$, $\operatorname{sech}$, and $\operatorname{csch}$ with an infinite
  or NaN component are `ComplexQuotient::reciprocal` (`quotient.md`) of
  $\tanh z$ above, and of $\cosh z$ and $\sinh z$ (`complex_hyperbolic.md`), except at
  infinite $a$ with infinite or NaN $b$, where $\cosh z$ and $\sinh z$ carry a
  NaN without a meaningful sign: there $\operatorname{sech} z$ and
  $\operatorname{csch} z$ are zeros signed as their numerators, $+0 \mp i0$
  with the sign of $ab$ and $\pm 0 \mp i0$ with the signs of $a$ and $b$, the
  sign bit of a NaN $b$ counting as its sign.
- $a = \pm 0$ with finite nonzero $b$: the real circular functions
  (`sine.md`): $\pm 0 + i\tan b$, $\pm 0 - i\cot b$,
  $\sec b - i(\pm 0)\sin b$, and $(\pm 0)\cos b - i\csc b$.
- Symmetries hold bit for bit: $\tanh$, $\coth$, $\operatorname{csch}$ are
  odd, $\operatorname{sech}$ even, and all four commute with conjugation. The
  kernels evaluate $|a|$ and give the component with the factor $\sinh a$ the
  sign of $a$ by its sign bit; the sine pair of $-b$ is the negated pair of $b$
  and the cosine pair is unchanged (`exponential/complex.md`, Special values); the
  products are odd in each factor, the denominators even, and the division
  step odd in its numerator, with rounding to nearest symmetric.

Every other component is nonzero with the sign of the exact value, since
each relative error below is less than 1.

The circular functions are $\tan z = -i\tanh(iz)$, $\cot z = i\coth(iz)$,
$\sec z = \operatorname{sech}(iz)$, and $\csc z = i\operatorname{csch}(iz)$
with $iz = -b + ia$, which is how Annex G (G.6) defines their special
values. The rotation only exchanges and negates components, so their bounds
are those of the hyperbolic functions.

## Binary64 fast path

The fast path takes $2^{-500} \le |a| < 32$ and finite $|b| \ge 2^{-500}$,
and for $\coth$ and $\operatorname{csch}$ also $\max(|a|, |b|) \ge 2^{-200}$.

**Factors.** `HyperbolicPair` (`sinh.md`) gives $S = 2^{-m}\sinh|a|$ and
$C = 2^{-m}\cosh|a|$ as unevaluated sums with relative errors
$\delta_S \le 0.000118700u$ and $\delta_C \le 3.82927 \cdot 10^{-5}u$ (`Fma`), or
$0.000128556u$ and $4.20018 \cdot 10^{-5}u$ (`Dekker`), low words below
$1.1 \cdot 10^{-5}$ of the value, and high words below $1.00002$ of it. For
$|a| < 32$, $k \le 5909$ and $m \le 46$. `Angle::sine_cosine` (`sine.md`)
gives $\sin b$ and $\cos b$ with relative errors $\delta_t \le 0.00535u$
(`Fma`) or $0.00665u$ (`Dekker`), low words below $0.000703$ of the value, and
high words below $1.0008$ of it (`exponential/complex.md`, Binary64 factors). The kernel
multiplies both trigonometric pairs by $2^{-m}$, giving $s$ and $c$, so that
the scale cancels in every quotient. The high words stay above $2^{-547}$ and
scale exactly; a low word that underflows errs by at most $2^{-1075}$, below
$2^{-528}$ of its value.

**Ranges.** $|\sin b| \ge 2|b|/\pi$ for $|b| \le \pi/2$; otherwise both
$|\sin b|$ and $|\cos b|$ are at least $2/\pi$ times the distance $2^{-60.89}$
of `reduction.md` from the multiples of $\pi/2$, so at least $2^{-61.55}$. So
$|\sin b| \ge 2^{-500.66}$, $|\cos b| \ge 2^{-61.55}$, and one of them is above
$1/2$. The denominator $\sinh^2 a + \cos^2 b$ is at least $2^{-123.1}$, and
$\sinh^2 a + \sin^2 b$ at least $2^{-401.32}$ when $\max(|a|, |b|) \ge 2^{-200}$.
On $[2^{-500}, 32]$, $\sinh a/(\sinh^2 a + 1) \ge 2^{-501}$, so the smallest
component, the imaginary part of $\operatorname{sech}$, is at least
$2^{-1002}$, every other component at least $2^{-592}$, and all of them below
$2^{203}$. For $m \ge 1$, $|a| \ge 0.69$ and $S \ge 0.37$. After the scaling,
every numerator other than $Ss$ is at least $2^{-594}$, and $Ss \ge 2^{-1001}$.

**Numerators.** Each numerator is a product $(x + x')(y + y')$ of one pair of
each kind, or of $s$ and $c$, formed as $(p, \ell)$ with $(p, e) = xy$ exactly
and

$$
\ell = \operatorname{RN}\bigl(xy' + \operatorname{RN}(x'\sigma + e)\bigr), \qquad \sigma = \operatorname{RN}(y + y')
$$

(`Dekker` rounds $xy'$ and $x'\sigma$ first). Against
$(x + x')(y + y') = p + e + xy' + x'(y + y')$, the roundings of $\sigma$, of the
inner sum, and of $\ell$ give the relative errors $\nu_N$ of the table below.

**Denominator.** With $(F, f) = S_h^2$ and $(G, g) = T_h^2$ exactly, for the
high words of $S$ and of the circular factor $T$ ($c$ for $\tanh$ and
$\operatorname{sech}$, $s$ for $\coth$ and $\operatorname{csch}$), and
$(\Sigma, \sigma') = F + G$ exactly by TwoSum, the kernel forms $\Sigma$ and

$$
\operatorname{RN}\Bigl((2S_h + S_l)S_l + \operatorname{RN}\bigl((2T_h + T_l)T_l + \operatorname{RN}(\sigma' + \operatorname{RN}(f + g))\bigr)\Bigr),
$$

with $2S_h + S_l$ and $2T_h + T_l$ rounded (`Dekker` rounds the two products
first). Against $(S_h + S_l)^2 + (T_h + T_l)^2$ each rounding contributes
$c_S S^2 + c_T T^2$, at most $\max(c_S, c_T)(S^2 + T^2)$, which gives the
relative error $\nu_D$ below.

**Division.** `Multiplier::quotient` renormalizes both sums by Fast2Sum,
exactly since each low word is below $0.002$ of its high word, and the
division step of `quotient.md` gives $|q' - N/D| \le 49u^2|N/D|$ (`sine.md`,
Quotients) under (R).

**Factor errors.** Let $X$ and $Y$ be the numerator's two exact factors, with
computed values $X(1 + \epsilon_X)$ and $Y(1 + \epsilon_Y)$, and
$w = S^2/(S^2 + T^2)$. The quotient of the computed factors is the exact
component times

$$
\frac{(1 + \epsilon_X)(1 + \epsilon_Y)}{w(1 + \epsilon_S)^2 + (1 - w)(1 + \epsilon_T)^2},
$$

which is monotone in $w$ and so lies between its values at $w = 0$ and
$w = 1$. When the numerator holds $S$ or $T$, one of these cancels it: for
$\operatorname{sech}$'s imaginary part $Ss/(S^2 + c^2)$ they are
$(1 + \epsilon_S)(1 + \epsilon_s)/(1 + \epsilon_c)^2$ and
$(1 + \epsilon_s)/(1 + \epsilon_S)$, so the factor error is about
$\delta_S + 3\delta_t$, not $2\delta_S + 3\delta_t$. Every numerator holds
exactly one of $S$ and $T$.

`tangent.py` combines the factor error, $\nu_N$, $\nu_D$, the division step,
and underflow (below) into $\delta$, the relative error of $q'$:

| Components | Factor error | $\nu_N$ | $\nu_D$ | $\delta$ (`Dekker`) | $\delta$ (`Fma`) |
|---|---|---|---|---|---|
| real part of $\tanh$, $\coth$ | $0.0134706u$ | $0.0000660u$ | $0.0056305u$ | $0.0191976u$ | $0.0151544u$ |
| imaginary part of $\tanh$, $\coth$ | $0.0135571u$ | $0.0042191u$ | $0.0056305u$ | $0.0234372u$ | $0.0180033u$ |
| real part of $\operatorname{sech}$, imaginary part of $\operatorname{csch}$ | $0.0069491u$ | $0.0014501u$ | $0.0056305u$ | $0.0140601u$ | $0.0106151u$ |
| imaginary part of $\operatorname{sech}$, real part of $\operatorname{csch}$ | $0.0200786u$ | $0.0014501u$ | $0.0056305u$ | $0.0271896u$ | $0.0211581u$ |

The factor errors and $\nu$ are those of `Dekker`.

**Underflow and (R).** When a numerator is at least $2^{-900}$, every
intermediate value of its product and of the division step is normal or an
exact zero, and every exact product is at least $2^{-969}$, which is (R). A
square in the denominator underflows only for $S$ or $s$ below $2^{-484}$, by
at most $2^{-1075}$ per term, against a denominator of at least $2^{-401.32}$
($m = 0$) or $2^{-3}$ ($m \ge 1$).

A numerator below $2^{-900}$ is $Ss$ with $m = 0$ (for $m \ge 1$,
$Ss \ge 0.37 \cdot 2^{-546.66}$), and both $\sinh|a|$ and $|\sin b|$ are below
$2^{-399}$, since each is at least $2^{-500.66}$; then the denominator lies in
$[3/4, 2]$. Fewer than 24 roundings of the numerator and the division step can
underflow there, each by at most $2^{-1075}$ in absolute value and multiplied
by at most $4/3$, against a component of at least $2^{-1002}$: at most
$2^{-68}$ of it. `tangent.py` adds this, with $2^{-500}$ for the other
underflows, to $\delta$ as $3.06 \cdot 10^{-5}u$ for every component.

**Result.** The component is $\operatorname{RN}(q')$ with the sign of $a$ on
the component with $S$. It is normal, and by the binade argument of
`quotient.md` within $0.5 + 0.0271896 < 0.5 + 2^{-5}$ ULP.

## Binary64 cold path

The remaining operands dispatch via `ExtremeComplexTangent` (`Fma` or `Dekker`,
bounded by `Dekker`). The factors $\sin b$ and $\cos b$ come
from the exponential's cold path (`exponential/complex.md`): for
$|b| < 2^{-500}$, the pairs $(2^{500}b, 0)$ and $(1, 0)$, exact within a
relative $2^{-1000}$, with the exponent of the sine lowered by 500.

### Small operands ($\max(|a|, |b|) < 2^{-200}$)

An odd power $z^n$ has components at most $n|z|^{n-1}$ times those of $z$,
since $|\sin n\varphi| \le n|\sin\varphi|$, and an even power $z^{2k}$ an
imaginary part at most $k|z|^{2k-2}$ times that of $z^2$. The series
$\tanh z = z - z^3/3 + \cdots$, $\coth z - 1/z = z/3 - \cdots$,
$\operatorname{csch} z - 1/z = -z/6 + \cdots$, and
$\operatorname{sech} z = 1 - z^2/2 + \cdots$ then give each component within
a relative $|z|^2 < 2^{-399}$ of that of $z$, $1/z$, or $1 - iab$.

The kernel returns $z$, whose components are the correctly rounded ones;
$1 - i\operatorname{RN}(ab)$, within $0.5 + 2^{-345}$ ULP; or
`ComplexQuotient::reciprocal` of $z$, whose components are normal or
infinite, within $0.5 + 2^{-44} + 2^{-345} < 0.5 + 2^{-43}$ ULP
(`quotient.md`).

### Large real part ($|a| \ge 32$)

$\cos^2 b$ and $\sin^2 b$ are below $2^{-90.33}$ of $\sinh^2 a$ and are
omitted, and $\sin b$, $\cos b$ are not scaled. $S$ and $C$ come from
`HyperbolicPair` at $\min(|a|, 750)$, with $m \le 1082$, and lie in
$[1/4, 2]$. Every product and quotient is then at least $2^{-576}$, (R)
holds, and the evaluation is that of the fast path at $w = 1$ plus the
omitted square: $\delta \le 0.0271896u + 2^{-90.33}$.

The components are $\operatorname{RN}(2^E q')$ by `Binary::scale`, which
rounds once (`binary.md`), for the exponent $E$ of each: $0$ for the real
parts of $\tanh$ and $\coth$ ($C/S$), $-2m$ plus the sine's exponent for
their imaginary parts, and $-m$, plus the sine's exponent where the numerator
holds $\sin b$, for $\operatorname{sech}$ and $\operatorname{csch}$. Above
750, every component other than $\pm 1$ is below $2^{-1076}$, and the exact
and computed values, evaluated at 750, round to zero with the same sign.

### One component below $2^{-500}$ (other $\ge 2^{-200}$, $|a| < 32$)

The small factor ($\sinh|a|$ or $\sin b$) is held as $2^{500}$ times its
value, which is exact within a relative $2^{-1000}$, with $\cosh|a| = 1$ or
$\cos b = 1$ within $2^{-1000}$, and its square, below $2^{-597}$ of the
denominator, is omitted. The trigonometric pairs are scaled by $2^{-m}$ as on
the fast path. The evaluation is that of the fast path, with every
intermediate value at least $2^{-900}$, so
$\delta \le 0.0271896u + 2^{-597}$, and each component is
$\operatorname{RN}(2^E q')$ with $E = -500$ for each held factor in its
numerator.

Where `Binary::scale` returns a normal result, the bound of the fast path
holds. For a subnormal result, $2^E\operatorname{ulp}(q')$ is at most half a
subnormal ulp, since $2^Eq' < 2^{-1022}$, and the second rounding gives at most
$0.5 + \tfrac12(0.5 + 0.0271896) < 0.75 + 2^{-6}$ subnormal ulps.

**Overflow.** Only $\coth$ and $\operatorname{csch}$ near $z = 0$ overflow. A
computed value before the last rounding is within a relative
$0.0286 \cdot 2^{-53}$ of the exact one, so an infinite component means an
exact value above $(1 - 2^{-57})\Omega$ for the overflow threshold $\Omega$,
and a finite one an exact value below $(1 + 2^{-57})\Omega$.

## Binary32

For $0 < |a| < 128$ and finite nonzero $b$, the kernel widens both
components and evaluates the formulas in binary64 from $\sinh|a|$ and
$\cosh|a|$ of the binary32 kernel of `sinh.md`, each within $2^{-45.14}$, and
$\sin b$, $\cos b$ of the binary32 rotation of `sine.md`, each within
$2^{-45.06}$. Each numerator is one rounded product, the denominator
$\operatorname{RN}(\sinh^2|a| + \operatorname{RN}(T^2))$ (`Dekker`:
$\sinh^2|a|$ rounded too), at most $(2u + u^2)$ from the sum of squares, and
the quotient one rounded division.

With the factor errors at the endpoints $w = 0$ and $w = 1$ as above, each
binary64 component is within a relative $2^{-43.07}$ of the exact one
(`tangent.py`), and narrowing gives at most
$0.5 + 2^{24} \cdot 2^{-43.07} < 0.5 + 2^{-19}$ ULP, also for subnormal
binary32 results (`product.md`). Every binary64 value is normal: $\sinh|a|$
lies in $[2^{-149}, 2^{184}]$, $|\sin b|$ and $|\cos b|$ are at least
$2^{-150}$, the squares at least $2^{-300}$, and the quotients between
$2^{-520}$ and $2^{300}$. An infinite component means an exact value above
$(1 - 2^{-43})\Omega$ for the binary32 threshold $\Omega$, and a finite one
an exact value below $(1 + 2^{-43})\Omega$.

Other operands run the binary64 kernel on the widened operand and narrow
its result. A normal binary64 component is within
$(0.5 + 2^{-5})2^{-52} \le 2^{-52.9}$ of the exact value in relative terms,
so the narrowed component is within $0.5 + 2^{-28.9}$ ULP; a subnormal
binary64 component and the exact value are below $2^{-1022}$, and both
round to a zero of the same sign. Special values pass through.
