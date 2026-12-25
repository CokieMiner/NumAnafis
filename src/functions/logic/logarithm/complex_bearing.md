# Complex atan2

For $y = c + id$ and $x = a + ib$, `atan2` approximates

$$
A(y, x) = -i\operatorname{Log}\frac{x + iy}{\sqrt{x^2 + y^2}},
$$

with the principal logarithm and root ($\operatorname{Arg} \in (-\pi, \pi]$).
On the real axis it is the real $\operatorname{atan2}(c, a)$, and
$A(y, 1) = \arctan y$ off the cuts. Errors are in ulps of the exact value,
per component (`multiplier.md` notation, $u = 2^{-53}$), for both
multipliers. `complex_bearing.py` certifies the error sums used below, with
the models of `arctangent.py`, `complex.py`, and `log.py`.

| Function | Component | binary64 | binary32 |
|---|---|---|---|
| `atan2` | angle (Re) | $\le 0.5 + 2^{-8}$ ULP | $\le 0.5 + 2^{-20}$ ULP |
| `atan2` | logarithm (Im) | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-18}$ ULP |

Subnormal components are included in every bound above.

## Formulas

Let $\mu = x + iy = (a - d) + i(b + c)$ and $\nu = x - iy = (a + d) + i(b - c)$,
so $x^2 + y^2 = \mu\nu$, and

$$
\mu\bar\nu = R + iI,\qquad R = a^2 + b^2 - c^2 - d^2,\qquad I = 2(ac + bd),
$$

$$
\operatorname{Im}(\mu\nu) = J = 2(ab + cd),\qquad |\nu|^2 - |\mu|^2 = 4D,\qquad D = ad - bc.
$$

With $P = a^2 + b^2 + c^2 + d^2$, $|\mu|^2 = P - 2D$ and $|\nu|^2 = P + 2D$, so
$W = \min(|\mu|^2, |\nu|^2) = P - 2|D|$, and $|R + iI| = |\mu||\nu| \ge W$.

**Imaginary part.** With $w = \mu/\sqrt{\mu\nu}$, $|w|^2 = |\mu|/|\nu|$ and
$\operatorname{Im} A = -\ln|w|$, so

$$
\operatorname{Im} A = \frac14\ln\frac{|\nu|^2}{|\mu|^2} = \frac{\operatorname{sign}(D)}{4}\ln\Bigl(1 + \frac{4|D|}{W}\Bigr).
$$

A relative error $\varepsilon$ in $t = 4|D|/W$ moves $\ln(1 + t)$ by at most
$\varepsilon\ln(1 + t)$ (`complex_area_tangent.md`).

**Real part.** Let $\phi = \operatorname{Arg}\mu$ and $\psi = \operatorname{Arg}\nu$.
Then $\sqrt{\mu\nu} = (-1)^k\sqrt\mu\sqrt\nu$ with $k \ne 0$ exactly when
$\phi + \psi \notin (-\pi, \pi]$, and $\operatorname{Arg}(\sqrt\mu/\sqrt\nu) = (\phi - \psi)/2$, so
$\operatorname{Re} A \equiv (\phi - \psi)/2 + k\pi \pmod{2\pi}$. Likewise
$\alpha = \operatorname{Arg}(R + iI)/2 = (\phi - \psi)/2 - l\pi$ with $l \ne 0$
exactly when $\phi - \psi \notin (-\pi, \pi]$. Hence $\operatorname{Re} A = \alpha$
when $k + l$ is even, and otherwise $\alpha - \pi$ for $\alpha > 0$ and
$\alpha + \pi$ for $\alpha \le 0$ (the odd sheet).

With $\sqrt\mu = p + iq$ and $\sqrt\nu = r + is$ ($p, r \ge 0$), $k \ne 0$
exactly when $\sqrt\mu\sqrt\nu = (pr - qs) + i(ps + qr)$ has a negative real
part, or a zero one and an imaginary part at most zero; $l \ne 0$ likewise
for $\sqrt\mu\overline{\sqrt\nu} = (pr + qs) + i(qr - ps)$. As $pr \ge 0$, both
cannot hold off $pr = |qs|$, and then $k + l$ is odd exactly when
$p^2r^2 < q^2s^2$. With $p^2 = (|\mu| + \operatorname{Re}\mu)/2$,
$q^2 = (|\mu| - \operatorname{Re}\mu)/2$, and the same for $\nu$,

$$
p^2r^2 - q^2s^2 = \tfrac12\bigl(|\nu|\operatorname{Re}\mu + |\mu|\operatorname{Re}\nu\bigr),
$$

whose sign $\sigma$ is the common sign of $\operatorname{Re}\mu$ and
$\operatorname{Re}\nu$, that of the nonzero one when the other vanishes, and
for opposite signs, from
$(\operatorname{Re}\mu)^2|\nu|^2 - (\operatorname{Re}\nu)^2|\mu|^2 = -IJ$,
$-\operatorname{sign}(\operatorname{Re}\mu)\operatorname{sign}(I)\operatorname{sign}(J)$.
On $\sigma = 0$ ($pr = |qs|$): for $qs > 0$ the sign of $ps + qr$ is that of
$q$, for $qs < 0$ the sign of $qr - ps$ is that of $q$, and for $qs = 0$ one
of $\mu, \nu$ is on the positive and the other on the negative real axis, odd
exactly when $\mu$ is positive ($\phi - \psi = -\pi$). So the sheet is odd
exactly when

$$
\sigma < 0,\quad\text{or}\quad \sigma = 0 \text{ and } \bigl(\operatorname{Im}\mu < 0 \text{ or } (\operatorname{Im}\mu = 0 \text{ and } \operatorname{Re}\mu > 0)\bigr).
$$

`Sheet::odd` evaluates this from the signs of the rounded sums $a \mp d$ and
$b + c$, which are those of the exact ones (a nonzero exact sum of two
binary64 values rounds to a nonzero value of its sign), and from the exact
signs of $I$ and $J$ (below); $J$ is read only for opposite signs of
$\operatorname{Re}\mu$ and $\operatorname{Re}\nu$ with $I \ne 0$.

A relative error $\varepsilon$ in $I$ and an error $\varepsilon|R + iI|$ in
$R$ move $\operatorname{Arg}(R + iI)$ by at most
$(|R||\delta I| + |I||\delta R|)/|R + iI|^2 \le 2\varepsilon|\sin\operatorname{Arg}| \le 2\varepsilon\operatorname{Arg}$
(first order; `complex_bearing.py` keeps the second). On the odd sheet,
$|\alpha| \le \pi/2 \le \pi - |\alpha|$, so $\pi - |\alpha|$ keeps the relative
error of $|\alpha|$.

## Special values

- **Real axis** ($b$ and $d$ zeros): the real `atan2` of `arctangent.md`,
  bit for bit, with C11 Annex F (F.10.1.4) for zeros and infinities, and an
  imaginary part $\pm 0$: the IEEE difference of the zeros $ad$ and $bc$,
  signed as the products of the signs of their factors.
- **Infinite or NaN components** off the real axis:
  $\mathrm{NaN} + i\mathrm{NaN}$.
- **Branch points**: $\mathrm{NaN} + i\infty$ at $x + iy = 0$ and
  $\mathrm{NaN} - i\infty$ at $x - iy = 0$, where $|w|$ tends to 0 or
  $\infty$ and the argument has no limit.
- **Zeros**: a zero real part ($I = 0$, $R > 0$, even sheet) is $+0$. A zero
  imaginary part ($D = 0$) is $+0$, or the IEEE difference of $ad$ and $bc$
  when both products are zero.

Every other component is nonzero with the sign of the exact value. The
values on the cuts (where $x^2 + y^2 \le 0$ or $w < 0$) are the principal
ones, since every sign decision above is exact.

## Fast path

Every component is zero or in $[2^{-190}, 2^{190}]$, and $b$ or $d$ is nonzero.
Products of components are zero or in $[2^{-380}, 2^{380}]$ and multiples of
$2^{-484}$, so the exact products and their errors are normal or zero
(hypothesis (R) of `multiplier.md`), and so are all the sums below.

**$I$ and $D$.** As $Y$ in `complex_hypot.md`: with $(p_1, e_1)$ and
$(p_2, e_2)$ the exact products, $(s, t) = \operatorname{TwoSum}(p_1, p_2)$,
and $E = |p_1| + |p_2|$, the kernel requires $|s| \ge 2^{-20}\operatorname{RN}(E)$
or $t = e_1 = e_2 = 0$. Then $\operatorname{RN}(t + \operatorname{RN}(e_1 + e_2))$
completes $s$ within $3.01u^2E$, a relative $\eta \le 2^{-84.41}$, and
Fast2Sum gives the double words of $I/2$ (doubled exactly) and $D$; their
signs are those of $s$ (an exact cancellation gives the IEEE zero of
$\operatorname{RN}(p_1) \pm \operatorname{RN}(p_2)$). The absolute error of $D$ is at most
$3.01u^2E_D \le 1.51u^2P$, since $|ad| + |bc| \le P/2$.

**$R$ and $P$.** `sum_of_squares` gives $a^2 + b^2$ and $c^2 + d^2$ within
$3.2u^2$, relative, with low words at most $2.02u$ of their high words.
`TwoSum` of the high words is exact, and one rounded sum of the low words
and one more of the error complete $R$ (by `TwoSum`, as $R$ may be small
against its rest) and $P$ (by Fast2Sum), each within $8.27u^2P$.

**$W$.** `TwoSum` gives $P_{h} - 2|D_{h}| = s_{w} + t_{w}$ exactly, and two
roundings add the low words, within $5.03u^2P$ in all; with the errors of $P$
and $D$, $W$ is within $16.3u^2P$. The kernel requires $s_{w} \ge 2^{-20}P_{h}$,
so $W \ge 2^{-20}P(1 - 2^{-50})$ and the relative error of $W$ is
$\varepsilon_{W} \le 2^{-81.97}$, and that of $R$ against
$|R + iI| \ge W$ is $\varepsilon_{R} \le 2^{-82.95}$. Fast2Sum gives the
double word of $W$.

**$J$.** Only its sign is read: $j = \operatorname{RN}(\operatorname{RN}(ab) + \operatorname{RN}(cd))$
is within $u(|\operatorname{RN}(ab)| + |\operatorname{RN}(cd)|)(1 + u) + u|j|$ of
$J/2$, so $|j| \ge 2^{-50}(|\operatorname{RN}(ab)| + |\operatorname{RN}(cd)|)$
gives the sign of $J$. The kernel requires it when $\operatorname{Re}\mu$ and
$\operatorname{Re}\nu$ have opposite signs and $I \ne 0$.

**Quotients.** For double words $n + n_{l}$ and $d + d_{l}$ with
$|n_{l}| \le un$ and $|d_{l}| \le ud$, `Multiplier::double_divide` (`multiplier.md`) forms
$q = \operatorname{RN}(n\operatorname{RN}(1/d))$, the remainder $n - qd$ exactly
(`exact_mul_add`), and
$q_{l} = \operatorname{RN}(\operatorname{RN}(\operatorname{RN}(n - qd + n_{l}) - qd_{l})\operatorname{RN}(1/d))$
(`Dekker` rounds $qd_{l}$ first). Since
$(n + n_{l})/(d + d_{l}) = q + (n - qd + n_{l} - qd_{l})/(d + d_{l})$,
$|q_{l}| \le 4.01uq$ and $q + q_{l}$ is within $19.01u^2$ (`Fma`) or
$20.01u^2$ (`Dekker`) of the quotient, relative. `Bearing::inside` with both
low words (`arctangent.rs`) forms the quotient of the smaller magnitude by the
larger the same way.

**Real part.** `Bearing::inside` takes the angle of $(R, |I|)$ with the low
words $R_{l}$ and $\pm I_{l}$, both at most $u$ of their high words. Nonzero
operands lie in $[2^{-484}, 2^{383}]$, inside its window; a zero operand ($I = 0$,
or $R = 0$ with $R_{l} = 0$) gives $t = t_{l} = 0$ and the table angle 0 or
$\pi/2$ exactly. Every nonzero quotient is at least $2^{-867}$, so a
subnormal low word moves it by a relative $2^{-207}$ at most.
`arctangent.py`'s model of `Slope::of` in every quadrant with
$|t_{l}| \le 4.01ut$ and the quotient error above gives the relative error of
the angle; $\eta + \varepsilon_{R}$ moves it as in Formulas. `Sheet::orient`
halves the unevaluated sum exactly ($\alpha \ge 2^{-867}$) and returns
$\operatorname{RN}(H/2 + L/2)$ with the sign of $I$, or on the odd sheet
$\pi - |\alpha|$ by Fast2Sum on $\pi_{h} \ge H/2$ and two more roundings of
terms below $2u\pi$, with the sign opposite to $\alpha$.

**Imaginary part.** `Multiplier::double_divide` gives $t = 4|D|/W$ as $\tau + \tau_{l}$,
within $\varepsilon_{t} = (1 + 19.01u^2)(1 + \eta)/(1 - \varepsilon_{W}) - 1$
(`Dekker`: $20.01u^2$), with $|\tau_{l}| \le 4.01u\tau$, and
$2^{-865} \le \tau \le 2^{21}$ or $\tau = 0$. `Reduction::ln_1p_pair` (`log_reduction.md`) follows the
real part of `complex_area_tangent.md` with these bounds: for $\tau > 2^{-20}$,
$1 + \tau = s + g$ exactly and `Reduction::evaluate_sum` takes
$\ln(s + \operatorname{RN}(g + \tau_{l}))$, the low word at most
$(u + 4.01u)(1 + u)s$; otherwise the series
$\tau + \operatorname{RN}(\tau_{l} - \hat\tau^2(1/2 - \tau/3))$, where a
subnormal $\hat\tau^2$ moves the result by a relative $2^{-170}$ at most. The
result, times $1/4$ exactly, is normal and takes the sign of $D$.

## Other operands

The cold path dispatches via `CompleteComplexBearing` (`Fma` or `Dekker`,
bounded by `Dekker`). After the special values above, `Accumulator`
(`scaled.md`) forms $R$, $I$, $J$, $D$, and $W$ exactly (for $W$, $P$ less
$2|D|$ with the sign of the exact $D$), and the signs of $I$ and $J$ decide
the sheet. Off the branch points $R + iI \ne 0$ and $W > 0$.

**Real part.** $R$ and $I$ are scaled by the power of two that puts the
larger in $[1, 2)$, as double words within $2^{-120}$, relative. A part below
$2^{-450}$ of the other moves the angle by at most $2^{-449}$ of itself and is
dropped, except a nonzero $I$ with $R > 0$ on the even sheet: then
$\alpha = I/(2R)$ within a relative $(I/R)^2/3 \le 2^{-899}$, and `Sheet::quotient`
divides the double words of $I$ and $R$ scaled by their own exponents
(`Multiplier::double_divide`) and rounds $2^{e}(q + q_{l})$ once with `Scaled`, subnormal
results included: within $2^{-101.4}$ before the rounding, so
$0.5 + 2^{-48}$ ULP. Otherwise the fast path's evaluation follows on
operands in $[2^{-450}, 2)$.

**Imaginary part.** With $D$ and $W$ scaled by their own exponents into
$[1, 2)$, $t = q2^{s}$ with $q \in (1/2, 2)$. For $s < -900$,
$\ln(1 + t)/4 = |D|/W$ within a relative $2^{-899}$, rounded once by
`Sheet::quotient`. For $-900 \le s \le 900$, $(q + q_{l})2^{s}$ is exact up to
a subnormal low word ($2^{-174}$, relative) and `Reduction::ln_1p_pair` follows
as on the fast path. For $s > 900$, `exact_logarithm` returns
$\ln(q + q_{l}) + s\ln 2$: `Reduction::evaluate_sum` within $0.007u|\ln q|$,
`M::scale_double` on $s$ and `Tables::LN_2` (the double word of $\ln 2$,
within $2^{-107}|s|$ for $|s| < 4300$), three roundings below
$0.71u + 2^{13}u^2$, and $\ln(1 + 1/t) < 2^{-899}$, against
$\ln t \ge 899\ln 2$.

## Bounds

The relative errors before the last rounding (`complex_bearing.py`):

| | real part | imaginary part, $\ln(s + l)$ | imaginary part, series | imaginary part, $s > 900$ |
|---|---|---|---|---|
| `Fma` | $\le 0.00323u$ | $\le 0.00683u$ | $\le 0.00197u$ | $\le 0.00115u$ |
| `Dekker` | $\le 0.00351u$ | $\le 0.00684u$ | $\le 0.00197u$ | $\le 0.00115u$ |

The cold path's double words are within $2^{-119}$ and give the same sums.
By the binade argument of `quotient.md` every component is within
$0.5 + 2^{53}\delta$ ULP: $0.5 + 2^{-8}$ for the real part and
$0.5 + 2^{-7}$ for the imaginary part. Subnormal components come only from
the quotients rounded once.

## Binary32

On the real axis the result is the binary32 `atan2`; at infinite and NaN
components, the branch points, and $I = 0$, the binary64 kernel on the
widened operands, narrowed: the binary64 component is within
$(0.5 + 2^{-7})\operatorname{ulp_{53}}(y)$ of the exact value $y$, and since
$\operatorname{ulp_{53}}(y) = 2^{-29}\operatorname{ulp_{24}}(y)$ (at most
$2^{-30}\operatorname{ulp_{24}}(y)$ in the binary32 subnormal range),
narrowing gives at most $0.5 + (0.5 + 2^{-7})2^{-29} < 0.5 + 2^{-29}$ binary32
ULP, also for subnormal results (`product.md`).

Otherwise the components are widened, every product of two of them is exact
in binary64 (48 bits, exponents in $[-298, 256]$), and:

- $I/2 = \operatorname{RN}(ac + bd)$, $D = \operatorname{RN}(ad - bc)$, and
  $J/2 = \operatorname{RN}(ab + cd)$ are rounded once (`Dekker` rounds an exact
  product first), so $I$ and $D$ are within $u$, relative, and the signs of
  $I$, $D$, and $J$ are exact, zeros included.
- $R = \operatorname{Re}(\mu\bar\nu)$ from the rounded components of $\mu$ and
  $\nu$ with `sum_of_products`: within $2.01u|\mu||\nu|$ from the components
  (Cauchy–Schwarz) plus $3u$ of the result, so within $5.02u|R + iI|$, as
  for $X$ in `complex_hypot.md`.
- $W = \min(\hat U, \hat V)$ with $\hat U = \operatorname{RN}((a - d)^2 + (b + c)^2)$
  from the rounded components, within $\varepsilon_{W} = (1 + u)^4 - 1$,
  relative (all terms nonnegative); $W = 0$ only at a branch point. Then
  $\hat t = \operatorname{RN}(4|D|/W)$ is within
  $\varepsilon_{t} = (1 + u)^2/(1 - \varepsilon_{W}) - 1$ of $t$, with
  $2^{-555} \le \hat t < 2^{557}$ or $\hat t = 0$.

**Real part.** `Bearing::inside32` (`arctangent.md`) takes the angle of
$(R, 2|I/2|)$: $|R|$ and $|I|$ are zero or at least $2^{-298}$, so the
quotient is zero or normal. The errors of $R$ and $I$ move the angle by at
most $6.1u$ of itself (Formulas), and `Sheet::orient` halves it and, on the
odd sheet, rounds $\pi - |\alpha|$ once more in binary64.

**Imaginary part.** `Reduction::ln_1p32` is the binary64 value of the
binary32 `ln_1p` of `log.md` at $\hat t$, with $0 \le k \le 558$; its error
sum is affine in $k$, so $k = 1$ and $k = 558$ bound it. A subnormal
$\hat t^2$ moves the polynomial by $2^{-1075}$ against $\hat t \ge 2^{-555}$.
The result is the binary64 value over 4, exactly, with the sign of $D$.

The relative errors before the narrowing (`complex_bearing.py`):

| | real part | imaginary part |
|---|---|---|
| `Fma` | $\le 2^{-44.70}$ | $\le 2^{-42.45}$ |
| `Dekker` | $\le 2^{-44.70}$ | $\le 2^{-42.45}$ |

Narrowing a binary64 value within a relative $\delta$ gives at most
$0.5 + 2^{24}\delta$ binary32 ULP, also for subnormal results (`product.md`):
$0.5 + 2^{-20}$ for the real part and $0.5 + 2^{-18}$ for the imaginary part.
