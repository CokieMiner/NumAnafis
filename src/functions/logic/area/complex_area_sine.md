# Complex inverse sines

Errors are in ulps of the exact value, per component (`multiplier.md`
notation, $u = 2^{-53}$), for both multipliers. `complex_area_sine.py`
certifies the error sums of the operands outside the fast path, with the
models of `complex.py` (`log.py`); `complex_area_sine_window.md` proves the
fast path.

| Function | Component | binary64 | binary32 |
|---|---|---|---|
| `asin`, `acos`, `acsc`, `asec` | angle (Re) | $\le 0.5 + 2^{-8}$ ULP | $\le 0.5 + 2^{-20}$ ULP |
| `asin`, `acos`, `acsc`, `asec` | logarithm (Im) | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-18}$ ULP |
| `asinh`, `acosh`, `acsch`, `asech` | logarithm (Re) | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-18}$ ULP |
| `asinh`, `acosh`, `acsch`, `asech` | angle (Im) | $\le 0.5 + 2^{-8}$ ULP | $\le 0.5 + 2^{-20}$ ULP |

Subnormal components are included in every bound above.

## Formulas

For $z = x + iy$ with $a = |x|$ and $b = |y|$, let $R = |z + 1|$,
$S = |z - 1|$, and $A = (R + S)/2 \ge 1$. Then
$\arcsin z = \operatorname{sign}(x)\arcsin(a/A) + i\operatorname{sign}(y)\operatorname{acosh}A$
(Hull, Fairgrieve, and Tang, *Implementing the complex arcsine and arccosine
functions using exception handling*, ACM TOMS 23, 1997), with the cuts
$|x| \ge 1$ of the real axis taking the side of the sign of $y$ (Kahan,
*Branch cuts for complex elementary functions*, 1987). Let

$$
E = 1 - a^2 + b^2, \qquad H = |1 - z^2| = \sqrt{E^2 + 4a^2b^2}, \qquad Q = \frac{H + E}{2}, \qquad P = \frac{H - E}{2},
$$

the roots of $X^2 - EX - a^2b^2$: $Q - P = E$ and $QP = a^2b^2$. Since
$R^2 + S^2 = 2(1 + a^2 + b^2)$ and $RS = H$,
$A^2 = (1 + a^2 + b^2 + H)/2$, so $A^2 - a^2 = Q$, $A^2 - 1 = P + b^2$, and
$A^2(A^2 - 1) = Qb^2 + a^2P + 2a^2b^2 = (b\sqrt{Q} + a\sqrt{P})^2$. Hence

$$
\arcsin\frac{a}{A} = \operatorname{atan2}(a, \sqrt{Q}), \qquad
\operatorname{acosh}A = \frac{1}{2}\ln\bigl(A + \sqrt{A^2 - 1}\bigr)^2 = \frac{\ln(1 + 2M)}{2},
\qquad M = P + b^2 + b\sqrt{Q} + a\sqrt{P},
$$

with every term of $M$ nonnegative. As $\tan(\arcsin(a/A)) = a/\sqrt{Q} = \sqrt{P}/b$,
$\arccos z = \pi/2 - \arcsin z$ has the real part
$\operatorname{atan2}(b, \operatorname{sign}(x)\sqrt{P})$ in $[0, \pi]$ and the
opposite imaginary part. Here $\operatorname{sign}(\pm 0) = \pm 1$, and the
formulas are the principal branches with $f(\bar z) = \overline{f(z)}$,
$\arcsin$ odd. $\operatorname{acosh} z$ is $i\arccos z$ for a positive-signed
$y$ and $-i\arccos z$ otherwise, $\operatorname{asinh} z = -i\arcsin(iz)$, and
$\operatorname{acsch} z = \operatorname{asinh}(1/z) = i\operatorname{arccsc}(iz)$
($\operatorname{arccsc}$ is odd): these exchange and negate components, which
is exact.

At $w = 1/z = (x - iy)/|z|^2$, the same quantities scale by $|z|^{-4}$:
$E_{w} = \tilde E/|z|^4$ with $\tilde E = |z|^4 - a^2 + b^2$, the roots are
$\tilde Q/|z|^4$ and $\tilde P/|z|^4$ for the roots $\tilde Q, \tilde P$ of
$X^2 - \tilde EX - a^2b^2$, $\tilde H = |z|^2|1 - z^2|$, and
$M_{w} = \tilde M/|z|^4$ with $\tilde M$ formed from $\tilde P$ and $\tilde Q$ as
$M$ from $P$ and $Q$. The angles are $\operatorname{atan2}(a, \sqrt{\tilde Q})$
and $\operatorname{atan2}(b, \operatorname{sign}(x)\sqrt{\tilde P})$, and the
imaginary part of $1/z$ has the sign of $-y$.

The parts are well conditioned in these quantities. A relative error
$\varepsilon$ in $t = 2M$ moves $\ln(1 + t)$ by at most $\varepsilon\ln(1 + t)$
(`complex_area_tangent.md`). A relative error $\varepsilon$ in the second
argument of $\theta = \operatorname{atan2}(c, \pm r)$, $c, r > 0$, moves it by
at most $\varepsilon cr/(c^2 + r^2) = \varepsilon\sin\theta|\cos\theta|$, at most
$\varepsilon\theta$. The larger root $X = (|E| + H)/2$ has
$|\partial X/\partial E| \le 1$ and $X \ge H/2$, so an error $\eta H$ in $E$
moves $X$ by a relative $2\eta$ at most, and the smaller root $a^2b^2/X$ by the
same. Finally $1 + 2M = (A + \sqrt{A^2 - 1})^2 \ge 1 + 2\sqrt{P + b^2}$, so
$M \ge b$.

## Special values

$\arcsin$ has the special values of $-i\operatorname{asinh}(iz)$ (C11 Annex G,
G.6.2.2), $\arccos$ those of G.6.1.1, $\operatorname{asinh}$ those of G.6.2.2,
and $\operatorname{acosh}$ those of G.6.2.1: an infinite component gives an
infinite logarithmic part and the angle $\pi/2$, $0$ or $\pi$, $\pi/4$ or
$3\pi/4$ of the direction; a NaN component with a finite other gives NaN,
except $\arcsin(\pm 0 + i\mathrm{NaN}) = \pm 0 + i\mathrm{NaN}$ and
$\arccos(\pm 0 + i\mathrm{NaN}) = \pi/2 + i\mathrm{NaN}$. Where Annex G leaves
the sign of an infinite part open (an infinite $x$ with a NaN $y$), a NaN
imaginary part signs the result as $+0$ would:
$\arcsin(\pm\infty + i\mathrm{NaN}) = \mathrm{NaN} + i\infty$ and
$\arccos(\pm\infty + i\mathrm{NaN}) = \mathrm{NaN} - i\infty$.

The reciprocal functions take the value at $1/z = \pm 0 \mp i0$ (the signs of
$x$ and $-y$, a NaN $y$ signing as $+0$) at an infinite component, also with
a NaN; the value at $1/z = \pm\infty \mp i\infty$ at $\pm 0 \pm i0$; and NaN at
any other NaN component.

On the real axis ($y = \pm 0$) the parts are the real functions: $\arcsin x$
and $\arccos x$ for $|x| \le 1$, and $\pm\pi/2$ or $0$, $\pi$ with
$\operatorname{acosh}|x|$ beyond; $\operatorname{arccsc} x$ and
$\operatorname{arcsec} x$ for $|x| \ge 1$, and $\pm\pi/2$ or $0$, $\pi$ with
$\operatorname{asech}|x|$ inside. On the imaginary axis ($x = \pm 0$, $y$
finite and nonzero) the angle is $0$ or $\pi/2$ and the logarithmic part is
$\operatorname{asinh}|y|$ or $\operatorname{acsch}|y|$. These are the real
kernels of `arcsine.md` and `area_sine.md`, bit for bit, within
$0.5 + 2^{53}\delta$ ULP for their $\delta \le 0.00390u$.

## Fast path

For $a, b \in [2^{-240}, 2^{240})$, below $2^{120}$ at $1/z$, `Window::parts`
(`complex_area_sine_window.md`) gives the angle within a relative $0.00297u$
and the logarithmic part within a relative $0.00719u$ before their last
rounding, and both parts are normal.

## Other operands

The cold path dispatches via `Kernel::evaluate_cold` (`Fma` or `Dekker`,
bounded by the `Dekker` worst case). Beyond the special values and the axes,
with $w = z$ or $1/z$:

### Large $|w|$ ($|z| \ge 2^{240}$, or $|z| < 2^{-180}$ at $1/z$)

From $Q - P = 1 - a_{w}^2 + b_{w}^2$ and $QP = a_{w}^2b_{w}^2$,
$Q = b_{w}^2(1 + q')$ and $P = a_{w}^2(1 + p')$ with
$0 \le q' \le 1/(|w|^2 - 1)$ and $-1/|w|^2 \le p' \le 0$. So the angles are
those of $(b, a)$ and $(\pm a, b)$ within a relative $1/(|w|^2 - 1)$, by
`Bearing::of` (within its $0.5 + 2^{-8}$), and $A^2 = |w|^2 + b_{w}^2q'$
gives $\operatorname{acosh}A = \ln(2|w|) + \epsilon$ with
$|\epsilon| \le 1/(|w|^2 - 1)$.

For the larger component $c$ and $q$ the smaller over it,
$\ln(2|w|) = \ln(2c) + \ln(1 + q^2)/2$, or $-\ln(c/2) - \ln(1 + q^2)/2$ at
$1/z$. `Reduction` evaluates $\ln(2c)$ from the word of $c$ plus $2^{52}$ or
$\ln(c/2)$ from `Reduction::word` less $2^{52}$; $q$ is a double word from
the components scaled to $[1, 2)$ (the remainder exact), $q^2$ has its low
word, and $\ln(1 + q^2)/2 \le 0.35$ is within $0.51u$ (`ln_1p` within
$0.508u$, one sum with the low word's first-order term). `Fast2Sum` adds it
to the logarithm, $|\ln(2c)| \ge 125$. The relative error is at most
$0.00407u$ for $|k| \ge 182$.

### Small $|w|$ (at $1/z$, $|z| \ge 2^{120}$)

For $|w| < 1$ and odd $k$,
$|\operatorname{Re}(w^k)| \le k|\operatorname{Re} w||w|^{k - 1}$ and likewise
for the imaginary part, and $\arcsin$ has nonnegative odd Taylor coefficients,
so each part of $\arcsin w$ is that of $w$ within a relative
$|w|^2/(1 - |w|^2) \le 2^{-239}$. The components $a/|z|^2$ and $b/|z|^2$ are
quotients by the sum of squares of the components scaled so that the larger is
in $[1, 2)$, rounded once by `Scaled::quotient` (`scaled.md`); the angle of
$\arccos w$ is $\pi/2 - \operatorname{Re}\arcsin w$, which rounds to
$\operatorname{RN}(\pi/2)$, since $\pi/2$ is $2^{-54.8}$ (relative) from a
rounding boundary.

### Next to the real axis ($b < 2^{-240}$, and $a \ge 2^{-180}$ at $1/z$)

For $|w| < 1$, $Q = (1 - a_{w}^2)(1 + q'')$ with
$0 \le q'' \le b_{w}^2/(1 - a_{w}^2)^2$, so the angle is $\arcsin a_{w}$
within a relative $q''/2$, and
$\operatorname{acosh}A = \operatorname{asinh}(b_{w}A/\sqrt{Q})$ is
$\lambda = b_{w}/\sqrt{1 - a_{w}^2}$ within a relative $q'' + \lambda^2/6$.
With $|1 - a| \ge 2^{-53}$ and $b/a \le 2^{-60}$ at $1/z$, every such relative
error is below $2^{-110}$; the angle is the real $\arcsin a$, $\arccos x$,
$\operatorname{arccsc} a$, or $\operatorname{arcsec} x$, and $\lambda$ is
$b/\sqrt{1 - a^2}$ or $b/(a\sqrt{a^2 - 1})$.

For $|w| > 1$, symmetrically, $P = (a_{w}^2 - 1)(1 + p'')$, the logarithmic
part is the real $\operatorname{acosh}a$ or $\operatorname{asech}a$, and the
angle of $\arccos$ is $\phi = \operatorname{atan}(b_{w}/\sqrt{P})$,
$b/\sqrt{a^2 - 1}$ or $b/(a\sqrt{1 - a^2})$ within $2^{-110}$, with
$\phi \le 2^{-60}$; $\pi/2 - \phi$ and $\pi - \phi$ are formed by `Fast2Sum`
with the low word of the constant.

At $a = 1$, $z = 1 + ib$ gives $Q, P = b(\sqrt{4 + b^2} \pm b)/2$, and at
$1/z$ $w = (1 - ib)/(1 + b^2)$ likewise, so the angle $\phi$ of $\arccos$ and
the logarithmic part are $\sqrt{b}$ within a relative $4b \le 2^{-238}$:
`Root::sqrt` rounds it once.

### Next to the imaginary axis ($a < 2^{-240} \le b$, and $b \ge 2^{-180}$ at $1/z$)

Symmetrically, the angle of $\arcsin$ is $a/\sqrt{1 + b^2}$ or
$a/(b\sqrt{1 + b^2})$, at most $2^{-60}$, and the logarithmic part the real
$\operatorname{asinh}b$ or $\operatorname{acsch}b$, all within $2^{-110}$;
the angle of $\arccos$ is $\pi/2 \mp$ that angle by `Fast2Sum` with the low
word of $\pi/2$.

**Quotients next to the axes.** $|1 - a^2|$ is a TwoSum with the exact
square's error rounded once into the low word: as $|e| \le \min(ua^2, (a - 1)^2)$
for $a \in [1/2, 2]$ and $|1 - a^2| \ge 1.5|a - 1|$ there (and $|e| \le \tfrac43u|1 - a^2|$
outside), $|e| \le \tfrac43\sqrt{u}|1 - a^2|$ and the double word is within a
relative $1.34u^{1.5}$; $1 + b^2$ within $2u^2$. Fast2Sum renormalizes it, the
square root takes the exact residual, the product by $f = 1$, $a$, or $b$ is
exact with its low word rounded twice ($|q_{l}| \le 2.6uq$), and
`Scaled::quotient` rounds $2^{900}p/(q + q_{l})$ once with the scale
$2^{-900}$, the value within a relative $2^{-80}$ (`complex_area_sine.py`).
These parts may be subnormal; they are rounded once on the subnormal grid.

## Bounds

By the binade argument of `quotient.md` every fast-path angle is within
$0.5 + 2^{53} \cdot 0.00297u < 0.5 + 2^{-8}$ ULP and every logarithmic part
within $0.5 + 2^{53} \cdot 0.00719u < 0.5 + 2^{-7}$ ULP. The cold path stays
within the same per-component bounds:
the real angle kernels ($\delta \le 0.00096u$, `arcsine.md`), the real area
sine kernels ($\delta \le 0.00390u$, `area_sine.md`), and `Bearing::of`
($0.5 + 2^{-8}$) with approximations below $2^{-110}$, the asymptotic
logarithms ($0.00407u$), the quotients and $\sqrt{b}$ ($0.5 + 2^{-26}$), and
the constants and their complements (correctly rounded or within $2^{-100}$).
Subnormal components come only from the quotients and the real kernels, each
rounded once.

## Binary32

For finite nonzero components, below $2^{124}$ at $1/z$, the binary32
functions take the angle and the logarithmic part from `Window::parts32`
(`complex_area_sine_window.md`): within $0.5 + 2^{-20}$ and $0.5 + 2^{-18}$
binary32 ULP, with the signs of the binary64 functions. On the axes, at
infinite and NaN components, and at $1/z$ from $2^{124}$ on, they widen the
operand, run the binary64 kernel, and round each component to binary32. The
binary64 component is within $(0.5 + 2^{-7})\operatorname{ulp_{53}}(y)$ of the
exact value $y$, and since $\operatorname{ulp_{53}}(y) = 2^{-29}\operatorname{ulp_{24}}(y)$
(at most $2^{-30}\operatorname{ulp_{24}}(y)$ in the binary32 subnormal range),
narrowing gives at most $0.5 + (0.5 + 2^{-7})2^{-29} < 0.5 + 2^{-29}$ binary32
ULP, also for subnormal results (`product.md`).
