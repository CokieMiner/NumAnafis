# Complex hyperbolic sine and cosine

Errors are in ulps of the exact value, per component (`multiplier.md`
notation, $u = 2^{-53}$), for both multipliers; subnormal bounds are in ulps
of the subnormal grid. `complex_hyperbolic.py` certifies the error sums used
below. For $z = a + ib$, $\sinh z = \sinh a\cos b + i\cosh a\sin b$ and
$\cosh z = \cosh a\cos b + i\sinh a\sin b$. The factors $\sin b$ and
$\cos b$, and the cold path for $|a| \ge 708$, are those of the complex
exponential (`exponential/complex.md`).

| Function | binary64 | binary32 |
|---|---|---|
| `sinh`, `cosh`, `sinh_cosh`, `sin`, `cos`, `sin_cos` | $\le 0.5 + 2^{-5}$ ULP; subnormal components $\le 0.75 + 2^{-6}$ | $\le 0.5 + 2^{-20}$ ULP |
| `sin_pi`, `cos_pi` | $\le 0.5 + 2^{-4}$ ULP; subnormal components $\le 0.75 + 2^{-6}$ | $\le 0.5 + 2^{-19}$ ULP |


## Special values

The values of C11 Annex G (G.6.2.4, G.6.2.5); $\sinh$ is odd, $\cosh$ even,
and both commute with conjugation, bit for bit: the kernels evaluate $|a|$,
give the factor $\sinh a$ the sign of $a$, and the sine pair of $-b$ is the
negated pair of $b$ (`exponential/complex.md`, Special values).

- $b = \pm 0$: $\sinh a \pm i0$ and $\cosh a + i0\sinh a$ with the real
  kernels (`sinh.md`), the zero signed as $\sinh a\sin b$; so
  $\pm\infty \pm i0$ and $+\infty \pm i0$ at infinite $a$, and NaN with the
  zero $b$ at a NaN $a$.
- $a = \pm 0$ and finite nonzero $b$: $\pm 0\cos b + i\sin b$ and
  $\cos b \pm i0\sin b$ with the real `sin_cos` (`sine.md`).
- $b$ infinite or NaN: for $a = \pm 0$, $\sinh$ gives $\pm 0 + i\mathrm{NaN}$
  and $\cosh$ gives $\mathrm{NaN} + i0$ with the sign of $\sinh a\sin b$ taken
  as the product of the signs of $a$ and $b$; for infinite $a$, $\sinh$ gives
  $a + i\mathrm{NaN}$ and $\cosh$ gives $+\infty + i\mathrm{NaN}$; otherwise
  $\mathrm{NaN} + i\mathrm{NaN}$. Annex G leaves the signs of these zeros and
  infinities open.
- $a$ NaN and $b$ finite and nonzero: $\mathrm{NaN} + i\mathrm{NaN}$.
- $a$ infinite and $b$ finite and nonzero: the cold path below evaluates at
  $|a| = 1460$, which gives infinities with the signs of the exact
  components, as $\pm\infty\operatorname{cis} b$ requires.

`sin` and `cos` are $\sin z = -i\sinh(iz)$ and $\cos z = \cosh(iz)$ with
$iz = -b + ia$, which is how Annex G (G.6) defines their special values. The
rotation only exchanges and negates components, so their bounds are those of
$\sinh$ and $\cosh$.

## Binary64 fast path

For $2^{-500} \le |a| < 708$ and finite $|b| \ge 2^{-500}$, the factors are
the unevaluated sums of `sinh.md` for $2^{-m}\sinh|a|$ and
$2^{-m}\cosh|a|$ (`HyperbolicPair::binary64`), with relative errors
$\delta_x \le 0.000128556u$ and $4.20018 \cdot 10^{-5}u$ (`Dekker`; `Fma`
$0.000118700u$ and $3.82927 \cdot 10^{-5}u$) and low words below
$1.1 \cdot 10^{-5}$ of the value, and the sums of `sine.md` for $\sin b$ and
$\cos b$, with $\delta_y \le 0.00535u$ (`Fma`) or $0.00665u$ (`Dekker`), low
words below $0.000703$ of the value, and high words below $1.0008$ of it
(`exponential/complex.md`, Binary64 factors). Each component is a product of one factor of each
kind, $(x + x')(y + y')$, formed as

$$
w = \operatorname{RN}\bigl(p + \operatorname{RN}(xy' + \operatorname{RN}(x'\sigma + e))\bigr),
\qquad (p, e) = xy \text{ exactly}, \quad \sigma = \operatorname{RN}(y + y'),
$$

(`Dekker` rounds $xy'$ and $x'\sigma$ first). Against
$(x + x')(y + y') = p + e + xy' + x'(y + y')$ the roundings of $\sigma$, of
the inner sum, and of the outer sum add at most
$u(3\lambda + 1.0011 \cdot 0.000703 + 1.0011u)$ relative, with $\lambda = 1.1 \cdot 10^{-5}$
(`Dekker`: $u(\lambda + 1.0011 \cdot 0.000703)$ more), and the factors add
$\delta_x + \delta_y + \delta_x\delta_y$. `complex_hyperbolic.py` gives
$\delta \le 0.00823010u$ for the components with $\sinh|a|$ and
$0.00814355u$ for those with $\cosh|a|$ (`Dekker`; `Fma` $0.00620547u$ and
$0.00612507u$).

The factors of $\sinh|a|$ are at least $2^{-501}$, those of $\cosh|a|$ at
least $1/2$ after scaling, and $|\sin b|$, $|\cos b| \ge 2^{-501}$ (`exponential/complex.md`,
Binary64 factors); $|\cos b| < 2^{-60}$ only next to the odd multiples of
$\pi/2$, where $|\sin b| > 1/2$. So every product is at least $2^{-1003}$
and normal, and only $\sinh|a|\sin b$, the imaginary part of $\cosh$, can
be below $2^{-563}$. There `two_product` and the low terms may underflow,
each with an absolute error below $2^{-1074}$, at most $2^{-71}$ of the
component, which adds less than $10^{-5}u$ to $\delta$; every other product
is exact under (R) of `multiplier.md`. The scaling by $2^m$, $m \le 1021$,
is exact. The component with $\sinh a$ takes the sign of $a$ by its sign
bit. Each component is within $0.5 + 0.00957675 < 0.5 + 2^{-6.7}$ ULP.

## Binary64 cold path

The operands with $|a| < 2^{-500}$, $|a| \ge 708$, or $|b| < 2^{-500}$ dispatch
via `ExtremeComplexHyperbolic` (`Fma` or `Dekker`, bounded by `Dekker`), with
the sine and cosine of the exponential's cold path (`exponential/complex.md`): for
$|b| < 2^{-500}$, $(2^{500}b, 0)$ and $(1, 0)$, exact within $2^{-1000}$,
the exponent of the sine lowered by 500.

- $|a| \ge 708$: $\sinh|a|$ and $\cosh|a|$ equal $e^{|a|}/2$ within a
  relative $e^{-1416} < 2^{-2000}$. The kernel evaluates
  $e^{|a|}\cos b$ and $e^{|a|}\sin b$ as the exponential's cold path does
  (range, shift), with one less in the exponent, so each component is within
  $0.5 + 0.030793 < 0.5 + 2^{-5}$ ULP, and a subnormal one within
  $0.75 + 2^{-6}$. Infinite $a$ is evaluated at 1460.
- $|a| < 2^{-500}$: $\sinh|a| = |a|$ and $\cosh|a| = 1$ within $2^{-1000}$;
  the factor $\sinh|a|$ is $(2^{500}|a|, 0)$, exact, and its component's
  exponent is lowered by 500.
- $2^{-500} \le |a| < 708$ with $|b| < 2^{-500}$: the factors of
  `sinh.md` in `ExtremeComplexHyperbolic` (`Fma` or `Dekker`).

Each component is $\operatorname{RN}(2^E w)$ by `Binary::scale` for its
exponent $E$, with $w$ the product above. If $|w| \ge 2^{-1000}$, $w$ is
normal and keeps the bound of the fast path; a normal result keeps it after
the scaling, and for a subnormal one $2^E\operatorname{ulp}(w)$ is at most
half a subnormal ulp, which gives
$0.5 + \tfrac12(0.5 + 0.00957675) < 0.75 + 2^{-6}$ subnormal ulps. A smaller
$w$ needs two small factors; in the cold path one of them carries the
exponent $-500$ and $m = 0$, so the exact component is below $2^{-1499}$ and
it and the computed one, whose underflows err by less than $2^{-1073}$, both
round to zero.

**Overflow.** As for the exponential (`exponential/complex.md`), $\sinh a\cos b$ and $\cosh a\sin b$
come arbitrarily close to $\Omega$, so an infinite component means an exact
value above $(1 - 2^{-52.9})\Omega$ (binary64) or $(1 - 2^{-43.9})\Omega$
(binary32), and a finite one an exact value below $(1 + 2^{-52.9})\Omega$ or
$(1 + 2^{-43.9})\Omega$.

## Binary32

For $0 < |a| < 128$ and finite nonzero $b$, the kernel widens both
components and multiplies the binary64 values of $\sinh|a|$ and $\cosh|a|$
from the binary32 kernel of `sinh.md`, each within $2^{-45.14}$, by
those of $\sin b$ and $\cos b$ from the binary32 rotation of `sine.md`, each
within $2^{-45.06}$, rounding each product once. Each binary64 component is
within a relative $2^{-44.09}$ of the exact one (`complex_hyperbolic.py`), and narrowing
gives at most $0.5 + 2^{24} \cdot 2^{-44.09} < 0.5 + 2^{-20}$ ULP, also for
subnormal binary32 results (`product.md`). Every binary64 value is normal:
$\sinh|a| \ge 2^{-149}$, $\cosh|a| \ge 1$, $|\sin b|$ and $|\cos b|$ at least
$2^{-150}$, and the products at least $2^{-299}$. Other operands run the
binary64 kernel on the widened operand and narrow its result, as for the
exponential.

## Half turns

`sinh_pi` and `cosh_pi` are $\sinh(\pi z)$ and $\cosh(\pi z)$, and complex
`sin_pi` and `cos_pi` are $\sin(\pi z) = -i\sinh(\pi iz)$ and
$\cos(\pi z) = \cosh(\pi iz)$, rotations as for `sin` and `cos`. For
$z = a + ib$ the kernels are those of $\sinh$ and $\cosh$ with two changes:
the angle $\pi b$ is reduced exactly in half turns (`Angle::half_turns`,
`reduction.md`), and the argument $\pi|a|$ is the double word
$(p, \operatorname{RN}(|a|\pi_l + e))$ with $(p, e) = |a|\pi_h$ exactly, within
$2^{-105.4}\pi|a|$ of $\pi|a|$ for the double word $\pi_h + \pi_l$ of $\pi$.

### Special values

The components have the classes and signs of $z$ after the scaling by $\pi$,
so the special values are those of $\sinh$ and $\cosh$ at $\pi z$ (Annex G
and the choices above), with one addition: $\sin(\pi b)$ is an exact zero at
integers $b$ and $\cos(\pi b)$ at half-integers, and a component with such a
factor is a zero signed as the product of the signs, also when the other
factor overflows or is infinite (the cold path evaluates an infinite $a$ at
$\pi|a| = 1460$, and a zero pair times a finite value is zero).

For $b = \pm 0$ the kernel evaluates $\sinh(\pi a)$ and $\cosh(\pi a)$ through
the general paths with the pairs $(0, 0)$ and $(1, 0)$; for $a = \pm 0$ it
returns `sin_pi` and `cos_pi` of $b$ (`sine.md`) with the zero of $a$; for
infinite or NaN $a$ with $b = \pm 0$, the real $\sinh$ and $\cosh$ of $a$.
The kernels evaluate $|a|$ and $|b|$ and give the factor $\sinh(\pi a)$ the
sign of $a$ and $\sin(\pi b)$ that of $b$, so `sin_pi` of a negative integer
real part is $-0$, and conjugation and the parities hold bit for bit.

### Binary64 fast path

For $2^{-500} \le |a| < 225$ ($\pi|a| < 708$) and $b = 0$ or
$2^{-500} \le |b| < 2^{45}$:

- **Angle.** The sums $h + l$ of $\sin(\pi|b|)$ and $\cos(\pi|b|)$ are those of
  `sine.md` for half turns, within $\delta_y \le 0.00613u$ (`Fma`) or
  $0.00743u$ (`Dekker`), with the low-word and high-word ratios of
  `exponential/complex.md` (Binary64 factors) (they bound the correction, whatever the
  reduction). A zero $b$ gives the exact pairs $(0, 0)$ and $(1, 0)$; so does
  an integer or half-integer $b$ for the vanishing factor, since its table
  entry and the reduced angle are zero.
- **Argument.** `HyperbolicPair::binary64` (`LOW = true`) reduces $p$ and adds the low
  word $a_l$ to the low part of the reduced operand and to the argument of the
  series, one rounding each (`sinh.md`, Binary64 reduction); that
  argument stays inside the polynomial domain, as
  $|a_l| \le 2^{-42.5} < 2^{-34}\ln 2/256$. `sinh.md` bounds these
  factors by $\delta_x \le 0.000147147u$ and $4.94629 \cdot 10^{-5}u$
  (`Dekker`; `Fma` $0.000137291u$ and $4.57538 \cdot 10^{-5}u$), with low
  words below $1.1 \cdot 10^{-5}$ of the value, and the error of $\pi|a|$
  moves $\sinh$ and $\cosh$ by at most $(1 + 709)2^{-105.4}$ relative.

Every factor is zero or at least $2^{-499}$: $\sin(\pi x) \ge 2x$ on
$[0, 1/2]$, the distance from $b$ to the nearest zero of $\sin(\pi b)$ or
$\cos(\pi b)$ is zero or at least $\min(|b|, 2^{-54})$, and
$\sinh(\pi|a|) \ge 2^{-498}$. So every product is zero or at least $2^{-998}$
and normal. `complex_hyperbolic.py` gives $\delta \le 0.009073u$ for the
components with $\sinh(\pi|a|)$ and $0.008976u$ for those with
$\cosh(\pi|a|)$ (`Dekker`; `Fma` less): within $0.5 + 2^{-6.7}$ ULP.

### Binary64 cold path

As for $\sinh$ and $\cosh$ (via `ExtremeComplexHyperbolic`, `Fma` or `Dekker`):

- $\pi|a| \ge 706.8$ ($|a| \ge 225$): $\sinh$ and $\cosh$ are $e^{\pi|a|}/2$
  within $e^{-1413} < 2^{-2000}$, evaluated by `Power::cold_product` at the
  double word, whose tail takes $1 + d + a_l$ (the shift and the low word)
  in one rounding; the clamp ignores the low word, since a clamped operand
  gives zeros or overflows. `complex_hyperbolic.py` gives $\delta \le 0.031577u$, within
  $0.5 + 2^{-4}$ ULP; every component of this path is zero or above
  $2^{-55}$.
- $|a| < 2^{-500}$: the factor $\sinh(\pi|a|)$ is the double word of
  $2^{500}\pi|a|$ (scaled before the product, so it is exact) with exponent
  $-500$, and $\cosh(\pi|a|) = 1$, within $2^{-997}$.
- The angle (`Angle::cold_turns`): from $2^{53}$ every $b$ is an even integer
  and the pairs are $(0, 0)$ and $(1, 0)$; from $2^{45}$ the reduction takes
  $|b|$ modulo 2, exactly; below $2^{-500}$ the sine is the double word of
  $2^{500}\pi|b|$ with exponent $-500$ and the cosine 1, within $2^{-997}$.

The products and the scaling are those of the cold path of $\sinh$ and
$\cosh$, with the half-turn $\delta_y$ for the angle: normal results within
$0.5 + 0.009073$ ULP outside the first case, and subnormal ones within
$0.75 + 0.004537 < 0.75 + 2^{-7}$ subnormal ulps.

### Binary32

For $0 < |a| < 40$ ($\pi|a| < 128$) and $|b| < 2^{45}$, the kernel widens the
components and evaluates $\operatorname{RN}(\pi_h|a|)$, within $2^{-52.6}$ of
$\pi|a|$ in relative terms, which moves $\sinh$ and $\cosh$ by at most
$129 \cdot 2^{-52.6}$; with the binary32 hyperbolic kernel ($2^{-45.14}$),
the half-turn rotation of `sine.md` ($2^{-45.06}$, whose half-turn input
error is below the radians one), and one product, each binary64 component
is within $2^{-43.66}$ relative, and narrowing gives $0.5 + 2^{-19.66}$ ULP.
Other operands narrow the binary64 result.
