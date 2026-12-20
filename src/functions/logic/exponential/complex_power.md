# Complex powers

For $z = x + iy$ and $w = c + id$ with the principal logarithm
$\ln z = \lambda + i\theta$, $\lambda = \ln|z|$, $\theta = \arg z$,

$$
z^w = e^{w\ln z} = e^{A}(\cos B + i\sin B),
\qquad A = c\lambda - d\theta,\quad B = c\theta + d\lambda .
$$

Errors are in ulps of the exact value per component (`multiplier.md`
notation, $u = 2^{-53}$), for both multipliers. $S = |z^w| = e^{A}$, and
ULP($S$) is $2^{e - p + 1}$ for $2^e \le S < 2^{e + 1}$ with $e$ at least the
least normal exponent, also above the largest binade of the format.
`complex_power.py` certifies the error sums below, with the models of
`pow.py`, `arctangent.py`, and `complex.py`.

| Operands | binary64 | binary32 |
|---|---|---|
| $z$ on an axis, $d = \pm 0$ | $\le 0.5 + 2^{-4}$ ULP outside the overflow band of **Overflow**; subnormal components $\le 0.75 + 2^{-5}$ | $\le 0.5 + 2^{-28}$ ULP |
| otherwise | $\le 0.5$ ULP $+ 2^{-4}$ ULP($S$) outside the overflow band of **Overflow**; subnormal components $\le 0.75$ ULP $+ 2^{-4}$ ULP($S$) | $\le 0.5$ ULP $+ 2^{-16}$ ULP($S$) |

An error $\eta$ of the exponent moves each component by up to
$S\vert e^{\alpha + i\beta} - 1\vert$ for $\alpha + i\beta$ of modulus $\eta$,
whatever its size, so off the axes the bound is mixed, and it holds for
exponents of any size.

## Special values

- $w = \pm 0 \pm i0$ with a NaN component of $z$, and $z = 1 \pm i0$ with a
  NaN component of $w$, give $1 + i0$, as IEEE 754 `pow` gives
  $\mathrm{NaN}^0 = 1^{\mathrm{NaN}} = 1$.
- Otherwise, where $z$ is zero or has an infinite or NaN component, or $w$
  has one, the result is the complex `exp` (`exponential/complex.md`) of
  $(c\lambda - d\theta) + i(c\theta + d\lambda)$ formed in IEEE arithmetic
  from the values of the complex `ln` (`logarithm/complex.md`), with
  a product of an exact zero and an infinity taken as a zero of the IEEE
  sign, and a NaN part taken as the positive NaN. So $0^2 = +0 + i0$,
  $0^{-1} = +\infty - i0$, $0^{i}$ is NaN, $2^{\infty} = +\infty + i0$,
  $(2 + i)^{\infty} = +\infty + i\mathrm{NaN}$, and $z^0 = 1$ for every $z$.
- On an axis with $d = \pm 0$ the components are $|z|^c\cos \pi cq$ and
  $|z|^c\sin \pi cq$ for $\arg z = q\pi$, with the zeros of the real `cos_pi`
  and `sin_pi` (`sine.md`): $(-1)^{1/2} = +0 + i$, $i^2 = -1 + i0$,
  $(-2)^3 = -8 + i0$.
- A component of exact value zero elsewhere is $+0$: on the diagonals
  $|x| = |y|$, where $\theta$ is an odd multiple of $\pi/4$, the cold path
  forms it exactly, as $(1 + i)^2 = +0 + 2i$. These are the only exact angles:
  $\tan\theta = y/x$ is rational, and by Niven's theorem $\tan r\pi$ is
  rational for rational $r$ only at $0$ and $\pm 1$.
- $\bar z^{\bar w} = \overline{z^w}$ bit for bit: the kernel evaluates $z$
  with $y \ge +0$ and $w$ with $d$ negated where $y$ has its sign bit set,
  and negates the imaginary part of the result there.

## Binary64 fast path

The fast path takes $y \ge +0$, the larger magnitude of $x$, $y$ in
$[2^{-500}, 2^{500})$, the smaller zero or at least $2^{-500}$, and
$|x| \ne y$.

**Logarithm.** On an axis, $\lambda$ is $\ln a$ of the larger magnitude $a$
from `Reduction::extended` (`pow.md`), within $\varepsilon_{L} \le 2^{-68.72}$
(`Fma`) or $2^{-68.36}$ (`Dekker`) of itself, and $\theta$ is the double word
of $0$, $\pi/2$, or $\pi$ (`arctangent.md`, within $2^{-107}$ relative).

Elsewhere the exact squares give $x^2 + y^2 = n + \sigma + e_{1} + e_{2}$ with
`Fast2Sum`, and $l = \sigma + \operatorname{RN}(e_{1} + e_{2})$ is within
$u^2 n$ of the exact rest. Where $|n - 1| \ge 2^{-30}$ or the three errors
are zero, `Reduction::extended_sum` (`pow.md`) gives $2\lambda = \ln(n + l)$
with the addend $\ell(1 - r + r^2 - r^3)$; otherwise the cold path runs.

`complex_power.py` bounds the addend against $\ln(1 + l/n)$ (the roundings of
$l$, $\ell$, and its factor, the truncation $|\ell| r^4/(1 - r)$, and
$(l/n)^2/2$), runs the model of `pow.py` with it, and takes the ratio on the
subinterval of 1 at both ends of $2^{-30} \le |r| \le \rho$, where the
constant term of the addend makes it largest at one of them: $\lambda$ is
within $\varepsilon_{\lambda} \le 2^{-68.71}$ (`Fma`) or $2^{-68.35}$
(`Dekker`) of itself, a double word with $|\lambda_{l}| \le u|\lambda_{h}|$.

**Angle.** Off the axes $\theta$ is `Bearing::extended` (`arctangent.md`,
**Extended angle**): a double word within $\varepsilon_{\theta} \le 2^{-71.70}$
of $\theta$, absolutely.

**Exponent.** The kernel continues where
$N(|\lambda_{h}| + 1/8) < 128$, $N = |c| + |d|$, with two roundings, so
$N|\lambda| \le 128(1 + 5u)$ and $N \le 1024(1 + 5u)$. With
$\alpha$ and $\beta$ the errors of $A$ and $B$,

$$
|\alpha| + |\beta| \le N(\varepsilon_{\lambda}|\lambda| + \varepsilon_{\theta}) + \epsilon_{r}
\le 128(1 + 5u)\max(\varepsilon_{\lambda}, 8\varepsilon_{\theta}) + \epsilon_{r},
$$

the bound being linear in $(N|\lambda|, N)$ and so largest at a corner of the
region. Each part is the exact product of the high words, the rounded
product with the low word, `TwoSum` of the two products, and the rounded sum
of the three low parts: $\epsilon_{r}$ is at most $6u^2$ of the terms of each
part, $N(|\lambda| + |\theta|) \le 128 + 1024\pi$ in all, together with the
angle reduction below at most $2^{-92}$. Then $|\alpha| + |\beta| \le \eta$ with
$\eta \le 2^{-61.71}$ (`Fma`) and $2^{-61.35}$ (`Dekker`). The kernel continues
where $|A_{h}| < 700$.

**Exponential.** `Power::reduce_sum` reduces $A_{h} + A_{l}$ as `pow.md`
reduces $E + E_{l}$; here $|A_{l}| \le 2u|A| + 6u^2(128 + 1024\pi) < 2^{-40.2}$,
inside the margin $2^{-38.5}$ of the polynomial domain of `exp.md`, and the
tail is within $0.005665u$ (`Fma`) or $0.008403u$ (`Dekker`).
`Angle::radians_sum` (`reduction.md`) reduces $B_{h} + B_{l}$,
$|B| \le 128 + 1024\pi < 2^{18}$, to $(k, y_{h}, y_{l})$ with
$|y_{l}| \le u|y_{h}|$ and $|y_{h}| \le (1 + 2^{-27})\pi/128$, within $2^{-92}$
of $B - k\pi/64$. The sine and cosine pairs of `sine.md` are then within the
relative errors of radians of the functions at the reduced angle, and the
products of `exponential/complex.md` give each component before scaling within
$\delta|y'|$ of $y' = e^{A'}f(B')$ at the computed exponent:
$\delta \le 0.020626u$ (`Fma`), $0.030821u$ (`Dekker`). With $|A| < 700$,
$|m| \le 1010$ and the scale $2^m$ is normal.

**Bound.** $|y' - y| \le S\vert e^{\alpha + i\beta} - 1\vert \le S\eta(1 + \eta)$,
so the value $x$ before the last rounding satisfies
$|x - y| \le \delta|y| + (1 + \delta)S\eta(1 + \eta)$. The rounding lemma of
`minus_one.md` with $|y| \le S$ and $uS < \operatorname{ulp}(S)$ gives
$0.5$ ULP $+ 1.5(\delta + (1 + \delta)\eta(1 + \eta))/u$ ULP($S$):
$2^{-4.85}$ (`Fma`) and $2^{-4.29}$ (`Dekker`), below $2^{-4}$. A subnormal
component rounds its normal product, within a quarter of the subnormal spacing
after the exact scaling, and then once on the subnormal grid: $0.75$ ULP
plus $(\delta + (1 + \delta)\eta(1 + \eta))/u < 2^{-4}$ ULP($S$).

**Zeros.** Each component takes the sign of the high word of its pair, which
is the sign of a nonzero component, so a zero pair gives a zero of its sign;
the pairs of the general path are zero only for $B = \pm 0$, at $w = 0$, where
the reduction gives $y_{h} = +0$ and the component is $+0$.

## Axes with a real exponent

On an axis with $d = \pm 0$, $\theta = q\pi$ with $q = 0$ ($x > 0$),
$1/2$ ($x = \pm 0$), or $1$ ($x < 0$), and the angle $c\theta = \pi cq$ is
reduced exactly in half turns: `Angle::half_turns` of $|cq|$ (`reduction.md`)
and the pairs of `sine.md`, the sine negated for negative $cq$, as the real
`sin_pi` and `cos_pi` form them.

The fast path takes $|c| < 2^{64}$ (the `Dekker` split of $c$ stays finite),
$cq$ exact (zero, or at least $2^{-960}$ and below $2^{45}$), and $|A| < 700$
for $A = c\lambda$: the exact product $c\lambda_{h}$ plus the rounded
$c\lambda_{l}$, within $|A|(\varepsilon_{L} + 2u^2)$. The exponential and the
products are those of the fast path with the half-turn rotation errors of
`sine.md` ($0.00613u$, $0.00743u$), and the error of $A$ multiplies each
component by $e^{\alpha} - 1$ relatively: within $0.5 + 2^{-4.86}$ (`Fma`)
and $0.5 + 2^{-4.37}$ (`Dekker`) ULP, and subnormal components within
$0.75 + 2^{-5}$, the relative error contributing $\delta|y| \le (\delta/2u)$
subnormal ulps.

The cold path (`complex_power_wide.md`) takes every other operand on an
axis with $d = \pm 0$ and finite nonzero values, within $0.5 + 2^{-4}$ ULP.

## Binary64 cold path

Every operand the fast path leaves takes the cold path of
`complex_power_wide.md`, in `Wide` double words, and beyond its **Limits** the
fixed-point path of `complex_power_fixed.md`: within $0.5$ ULP
$+ 2^{-4}$ ULP($S$), and $0.75$ ULP $+ 2^{-4}$ ULP($S$) for a subnormal
component.

## Overflow

A component is infinite exactly when its value before the last rounding
reaches the overflow threshold $\Omega$; that value is within
$\delta|y| + (1 + \delta)S\eta(1 + \eta)$ of $y$, so an infinite component means
an exact value above $\Omega - 2^{-57}S$, and a finite one an exact value
below $\Omega + 2^{-57}S$; on an axis with a real exponent the bound is
relative, $(1 - 2^{-57})\Omega$ and $(1 + 2^{-57})\Omega$. Those two bands are
the only operands where the bound of the table does not apply: inside them the
kernel can return $+\infty$ where the exact component rounds to the largest
finite value (`f64::MAX`), for the reason stated in `pow.md`.

## Binary32

Off the axes and diagonals, with finite operands, the kernel evaluates in
binary64 with single words: the squares of the widened components are exact
and `Fast2Sum` gives their sum exactly; for $|s - 1| < 1/2$,
$\lambda = \ln(1 + D)/2$ with $D = \operatorname{RN}((s - 1) + e)$ (the first
difference exact by Sterbenz's lemma, $D$'s rounding amplified at most 1.45
times) and the binary64 `ln_1p` (`log.md`); otherwise the binary64 logarithm
of $\operatorname{RN}(s)$ against $|\ln s| \ge \ln 1.5$. $\theta$ is
$\operatorname{RN}(H + L)$ of `Bearing::inside`, both magnitudes being in
$[2^{-149}, 2^{128})$.

Where $(|c| + |d|)(|\lambda| + \theta) < 512$, the parts of the exponent are
each within $2u$ of their terms, and $-128 < A < 88$ keeps $S$ in the binary32
range, the binary32 exponential and rotation of `exponential/complex.md` in
binary64 give each component within a relative $2^{-41.9}$ at the computed
exponent: $\eta \le 2^{-41.54}$, and narrowing gives
$0.5\text{ ULP} + 2^{-16.12}\text{ ULP}(S)$, below
$0.5\text{ ULP} + 2^{-16}\text{ ULP}(S)$, also for subnormal binary32
results, which round once.

Every other operand runs the binary64 kernel (on an axis) or its cold path
(elsewhere, keeping the exact quarter turns where $S$ leaves the binary32
range) and narrows the result: a binary64 component within
$2^{-53}|y| + 2^{-57.6}S$ of $y$ gives $0.5$ ULP $+ 2^{-28.3}$ ULP($S$), and on
an axis with a real exponent $0.5 + 2^{-28}$ ULP.
