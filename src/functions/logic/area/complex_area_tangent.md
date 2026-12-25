# Complex inverse tangents

Errors are in ulps of the exact value, per component (`multiplier.md`
notation, $u = 2^{-53}$), for both multipliers. `complex_area_tangent.py`
certifies the error sums used below, with the models of `complex.py`
(`log.py`) and `arctangent.py`.

| Function | Component | binary64 | binary32 |
|---|---|---|---|
| `atanh`, `acoth` | logarithm (Re) | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-18}$ ULP |
| `atanh`, `acoth` | angle (Im) | $\le 0.5 + 2^{-8}$ ULP | $\le 0.5 + 2^{-20}$ ULP |
| `atan`, `acot` | angle (Re) | $\le 0.5 + 2^{-8}$ ULP | $\le 0.5 + 2^{-20}$ ULP |
| `atan`, `acot` | logarithm (Im) | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-18}$ ULP |

Subnormal components are included in every bound above.

## Formulas

For $z = x + iy$, $(1 + z)/(1 - z) = (1 - |z|^2 + 2iy)/|1 - z|^2$, so with
$a = |x|$, $b = |y|$, $A = (1 - a)^2 + b^2$, $t = 4a/A$, and
$D = 1 - a^2 - b^2$ (Kahan, *Branch cuts for complex elementary functions, or
much ado about nothing's sign bit*, in *The State of the Art in Numerical
Analysis*, Clarendon Press, 1987):

$$
\operatorname{atanh} z = \operatorname{sign}(x)\frac{\ln(1 + t)}{4} + i\operatorname{sign}(y)\frac{\operatorname{atan2}(2b, D)}{2}.
$$

For $\operatorname{acoth} z = \operatorname{atanh}(1/z) = \ln((z + 1)/(z - 1))/2$,
$(z + 1)/(z - 1) = (|z|^2 - 1 - 2iy)/|z - 1|^2$ has the same modulus ratio,
so the real part is that of $\operatorname{atanh} z$ and the imaginary part is
$-\operatorname{sign}(y)\operatorname{atan2}(2b, -D)/2$. With the signs of
zeros, $\operatorname{sign}(\pm 0) = \pm 1$, these are the principal branches:
the cuts of $\operatorname{atanh}$ are $|x| \ge 1$ and that of
$\operatorname{acoth}$ is $[-1, 1]$, and both functions are odd with
$f(\bar z) = \overline{f(z)}$. Then $\arctan z = -i\operatorname{atanh}(iz)$
(C11 Annex G, G.6) and $\operatorname{arccot} z = i\operatorname{acoth}(iz)$
exchange and negate components, which is exact.

Both parts are well conditioned in the double words below. A relative error
$\varepsilon$ in $t$ moves $\ln(1 + t)$ by at most $\varepsilon\ln(1 + t)$,
since $t/((1 + t)\ln(1 + t)) \le 1$. A relative error $\varepsilon$ in $D$
moves $\theta = \operatorname{atan2}(2b, \pm D)$ by at most $\varepsilon\theta$:
$|D\thinspace\partial\theta/\partial D| = 2b|D|/(4b^2 + D^2)$ is at most
$\theta$ when the second argument is positive ($\arctan s \ge s/(1 + s^2)$)
and at most $1/2 < \theta$ when it is negative ($\theta > \pi/2$).

## Special values

$\operatorname{atanh}$ follows C11 Annex G (G.6.2.3): $\pm 0 + i\pi/2$ (sign of
$y$) for an infinite component, with $+0 + i\mathrm{NaN}$ for an infinite $x$
and a NaN $y$ and $\pm 0 + i\pi/2$ for a NaN $x$ and an infinite $y$;
$\pm 0 + i\mathrm{NaN}$ for $x = \pm 0$ and a NaN $y$; NaN for every other NaN
component. $\operatorname{acoth}$ is $\pm 0 \mp i0$ (signs of $x$ and $-y$) for
an infinite component, NaN included, as $1/z = 0$; NaN for any other NaN
component; and $\pm 0 \mp i\pi/2$ at $\pm 0 \pm i0$, the limit along the real
axis.

On the real axis ($y = \pm 0$), $\operatorname{atanh}$ is the real
$\operatorname{atanh} x \pm i0$ for $|x| < 1$, the real
$\operatorname{acoth} x \pm i\pi/2$ for $|x| > 1$, and $\pm\infty \pm i0$ at
$x = \pm 1$; $\operatorname{acoth}$ is the real $\operatorname{atanh} x \mp i\pi/2$
for $|x| < 1$, the real $\operatorname{acoth} x \mp i0$ for $|x| > 1$, and
$\pm\infty \mp i0$ at $\pm 1$. On the imaginary axis ($x = \pm 0$, $y$ finite
and nonzero) they are $\pm 0 + i\arctan y$ and $\pm 0 - i\operatorname{arccot} y$.
The real functions are those of `area_tangent.md` and `arctangent.md`, bit for
bit, with their bounds ($0.5 + 2^{-8}$).

## Fast path

For $a, b \in [2^{-248}, 2^{248})$:

**$D$.** The exact squares $a^2 = p + e$ and $b^2 = q + f$, `Fast2Sum` on the
larger first, give $n = \operatorname{RN}(p + q)$ and its error $e_{n}$, and
`Fast2Sum` with the larger magnitude first gives $1 - n = d + e_{d}$ exactly.
With $r = \operatorname{RN}(e_{n} + \operatorname{RN}(e + f))$ and
$l = \operatorname{RN}(e_{d} - r)$, `Fast2Sum` of $d$ and $l$ gives the double
word $D_{h} + D_{l}$ with $|D_{l}| \le u|D_{h}|$.

The three roundings move it by at most $5.04u^2(p + q) + u^2|d|$, with
$p + q \le 1 + |d|(1 + u)$; when $|d| \ge 2^{-30}$,
$|D| \ge |d|(1 - u) - 2.02u(p + q)$ and the relative error is
$\varepsilon_{D} \le 2^{-73.66}$. When $e_{n} = e = f = 0$, $D = d$ exactly
($n \in [1/2, 2]$ for $|d| < 2^{-30}$, so $d$ is exact by Sterbenz). Other
operands go to the cold path. Then $2b \in [2^{-247}, 2^{249})$ and
$|D_{h}| \in [2^{-31}, 2^{497})$ are in the window of `Bearing`.

**$A$ and $t$.** `Fast2Sum` with the larger magnitude first gives
$1 - a = m + m_{l}$, $|m_{l}| \le u|m|$; the exact square $m^2 = g + g_{e}$,
`Fast2Sum` on the larger of $g$ and $q$ gives $A_{h} = \operatorname{RN}(g + q)$
and its error $e_{A}$, and
$A_{l} = \operatorname{RN}(e_{A} + \operatorname{RN}(2mm_{l} + \operatorname{RN}(g_{e} + f)))$.
All terms of $A$ are nonnegative, so $A_{h} + A_{l}$ is within $9u^2 A$
(`Fma`) or $11u^2 A$ (`Dekker`), dropping $m_{l}^2 \le u^2 m^2$, and
$|A_{l}| \le 4.01u A_{h}$.

Then `Multiplier::double_divide` forms
$\tau = \operatorname{RN}(4a\operatorname{RN}(1/A_{h}))$, within
$2.01u\tau$ of $4a/A_{h}$, `exact_mul_add` forms $\rho = 4a - \tau A_{h}$
exactly, and
$\tau_{l} = \operatorname{RN}(\operatorname{RN}(\rho - \tau A_{l})\operatorname{RN}(1/A_{h}))$
gives $|\tau_{l}| \le 6.1u\tau$ with $\tau + \tau_{l}$ within $51u^2 t$
(`Fma`) or $59u^2 t$ (`Dekker`), since
$4a/(A_{h} + A_{l}) = \tau + (\rho - \tau A_{l})/(A_{h} + A_{l})$. As
$A < 2^{497}$ and $A \ge b^2 \ge 2^{-496}$, $t \in [2^{-743}, 2^{498}]$.

**Real part.** `Reduction::ln_1p_pair` (`log_reduction.md`) evaluates
$\ln(1 + \tau + \tau_{l})$: for $\tau > 2^{-20}$, Fast2Sum on the larger of $1$
and $\tau$ gives $1 + \tau = s + g$ exactly, and $l = \operatorname{RN}(g + \tau_{l})$:
$|l| \le 7.01us$ and $s + l$ is within $58u^2s$ (`Fma`) or $66u^2s$ (`Dekker`)
of $1 + t$. `Reduction::evaluate_sum` (`log.md`) gives $\ln(s + l) = H + T$,
with $s \ge 1 + 2^{-20}$, as for the complex logarithm away from 1
(`logarithm/complex.md`, with these bounds); the result is $\operatorname{RN}(H + T)/4$.
For $\tau \le 2^{-20}$, the result is
$\operatorname{RN}(\tau + \operatorname{RN}(\tau_{l} - \hat\tau^2(1/2 - \tau/3)))/4$,
the series of `logarithm/complex.md` near 1 with the low word $|\tau_{l}| \le 6.1u\tau$;
a subnormal $\hat\tau^2$ moves it by at most $2^{-1076}$ against
$\tau \ge 2^{-743}$.

**Imaginary part.** `Bearing::inside` with the low word (`arctangent.md`)
takes the angle of $(D_{h} + D_{l}, 2b)$, or of $(-D_{h} - D_{l}, 2b)$ for
$\operatorname{acoth}$: the low word joins the remainder of the quotient, so
$|t_{l}| \le 3.03ut$ and the quotient is within $8.5u^2t$ (`logarithm/complex.md`, the
angle of a double word), and a negative first argument takes $\pi - \Theta$.
The result is $\operatorname{RN}(H + L)/2$, and $\varepsilon_{D}$ adds to the
relative error of the angle.

Both results are normal: $\ln(1 + t)/4 \ge 2^{-746}$ and
$\theta \ge \arctan(2b/|D|) \ge 2^{-745}$.

## Other operands

The cold path dispatches via `Kernel::evaluate_cold` (`Fma` or `Dekker`,
bounded by the `Dekker` worst case). Beyond the special values and the axes:

### $\max(a, b) \ge 2^{248}$

$\operatorname{atanh} z = \operatorname{atanh}(1/z) \pm i\pi/2$ and
$\operatorname{acoth} z = \operatorname{atanh}(1/z)$, with
$|1/z| \le 2^{-248}$. For $|w| < 1$ and odd $k$,
$|\operatorname{Re}(w^k)| \le k|\operatorname{Re} w||w|^{k-1}$ and likewise
for the imaginary part, so each part of $\operatorname{atanh} w$ is that of
$w$ within a relative $|w|^2/(1 - |w|^2) \le 2^{-495}$.

The real parts and the imaginary part of $\operatorname{acoth}$ are $a/|z|^2$
and $b/|z|^2$: both components are scaled by the power of two that puts the
larger in $[1, 2)$, and the quotient by the sum of squares (`sum_of_squares`)
is rounded once (below). The imaginary part of $\operatorname{atanh}$ is
$\pi/2 - \eta$ with $\eta \le 2^{-248}$, and
$\operatorname{RN}(\pi/2 - \eta) = \operatorname{RN}(\pi/2)$ since $\pi/2$ is
$2^{-54.8}$ (relative) from a rounding boundary.

### $\max(a, b) < 2^{-248}$

Each part is $a$ or $b$ within a relative $2^{-495}$, which rounds to $a$ or
$b$, subnormals included; the angle of $\operatorname{acoth}$ is
$\pi/2 - b(1 + \eta)$ and rounds to $\operatorname{RN}(\pi/2)$.

### $b < 2^{-248} \le a$

For $a \ne 1$, $|1 - a| \ge 2^{-53}$, so $b^2$ moves $A$ and $D$ by a relative
$2^{-390}$ at most and the real part is the real $\operatorname{atanh} a$
($a < 1$) or $\operatorname{acoth} a$ ($a > 1$). The angle
$\operatorname{atan2}(2b, \pm D)$ is $2b/|D|(1 + \eta)$,
$|\eta| \le 2^{-388}$, when the second argument is positive
($2b/|D| \le 2^{-194}$), and $\pi - 2b/|D|(1 + \eta)$ otherwise, which rounds
to $\pi/2$ after halving. $|1 - a^2|$ is a double word from the exact square
and `TwoSum`, renormalized by `Fast2Sum` (the low terms are below $2^{-27}$
of the high word), and the quotient of $2^{900}b$ by it is rounded once with
the scale $2^{-900}$.

At $a = 1$, $t = 4/b^2$ and the real part is
$\ln(2/b)/2 + \ln(1 + b^2/4)/4$: `Reduction` evaluates
$\ln(b/2)$ from the word of $b$ less $2^{52}$ (`Reduction::word` for a
subnormal $b$), within a relative $2.8 \cdot 10^{-7}u$ for $|k| \ge 249$, and
the result is $-\operatorname{RN}(H + T)/2$; the angle is
$\pi/2 \pm \arctan(b/2)$, which rounds to $\operatorname{RN}(\pi/4)$ after
halving.

### $a < 2^{-248} \le b$

$A = (1 + b^2)(1 + \eta)$ with $|\eta| \le 2^{-247}$ and $t \le 2^{-246}$, so
the real part is $a/(1 + b^2)$ within a relative $2^{-245}$: the quotient of
$2^{900}a$ by the double word $1 + b^2$ (`TwoSum` and the exact square) is
rounded once with the scale $2^{-900}$.

For $b \ne 1$, $|1 - b^2| \ge 2^{-52}$ and $a^2$ moves the angle by a relative
$2^{-440}$; $\operatorname{atan2}(2b, \pm(1 - b^2)) = 2\arctan b$ or
$2\operatorname{arccot} b$, so the imaginary part is the real $\arctan b$ or
$\operatorname{arccot} b$. At $b = 1$ the angle is $\pi/4 \pm a^2/4$, and both
real functions return $\operatorname{RN}(\pi/4)$.

### Near the unit circle ($|d| < 2^{-30}$ with a nonzero low term)

`Scaled` (`scaled.md`) forms $D$ exactly from $1$, $a^2$, and $b^2$ and rounds
it to $D_{h} = \operatorname{RN}(D)$ and $D_{l} = \operatorname{RN}(D - D_{h})$,
within $2u^2|D|$ as in `logarithm/complex.md`. Off the axes $D \ne 0$ (no
point with dyadic components other than $\pm 1$ and $\pm i$ lies on the unit
circle). For $a = 1$, $D = -b^2$; otherwise $1 - a^2$ is a nonzero multiple of
$2^{-106}$, and $D$ is a multiple of $2^{-212}$ when $b \ge 2^{-54}$ and
exceeds $2^{-107}$ in magnitude when $b < 2^{-54}$. So $|D_{h}| \ge 2^{-496}$,
and the fast path's evaluation follows (bounded by `Dekker`).

**Scaled quotients.** For $p \ge 0$ and $q > 0$ with $|q_{l}| \le 2.1uq$,
`Scaled::quotient` (`scaled.md`) gives $2^{n}p/(q + q_{l})$ within a relative
$2^{-101}$ before its one rounding when $p$ and $p/q$ are at least
$2^{-969}$, also to a subnormal value or zero. With the approximations above,
every such component is within $0.5 + 2^{-44}$ ULP, in ulps of the subnormal
grid for subnormal results. A smaller $p/q$ occurs only for
$\max(a, b) \ge 2^{248}$, where the result is below $2^{-1214}$ and rounds to
zero.

## Bounds

The relative errors before the last rounding (`complex_area_tangent.py`):

| | real part, $\ln(s + l)$ | real part, series | imaginary part |
|---|---|---|---|
| `Fma` | $\le 0.00688u$ | $\le 0.00197u$ | $\le 0.00268u$ |
| `Dekker` | $\le 0.00688u$ | $\le 0.00197u$ | $\le 0.00297u$ |

The imaginary part includes $\varepsilon_{D}$; with $D$ formed exactly it is
smaller. By the binade argument of `quotient.md` every component is within
$0.5 + 2^{53}\delta$ ULP: $0.5 + 2^{-7}$ for the real part and
$0.5 + 2^{-8}$ for the imaginary part. Subnormal components come only from
the scaled quotients, rounded once, and from $z$ itself below $2^{-248}$.

## Binary32

On the axes and at infinite and NaN components, the binary32 functions widen
the operand, run the binary64 kernel, and round each component to binary32.
The binary64 component is within $(0.5 + 2^{-7})\operatorname{ulp_{53}}(y)$ of
the exact value $y$, and since $\operatorname{ulp_{53}}(y) = 2^{-29}\operatorname{ulp_{24}}(y)$
(at most $2^{-30}\operatorname{ulp_{24}}(y)$ in the binary32 subnormal range),
narrowing gives at most $0.5 + (0.5 + 2^{-7})2^{-29} < 0.5 + 2^{-29}$ binary32
ULP, also for subnormal results (`product.md`).

For finite nonzero components, both parts are evaluated in binary64 from the
widened components. Every product of two binary32 values is exact in
binary64: $a^2$ and $b^2$ have at most 48 significant bits and lie in
$[2^{-298}, 2^{256}]$, so $D$ and $A$ need no scaling and no second word.
Binary64 is used for these exact squares and because the binary32 `ln_1p` and
angle already evaluate in binary64.

**$D$.** With $L$ and $S$ the larger and the smaller of $a^2$ and $b^2$, the
kernel forms $\hat D = \operatorname{RN}(\operatorname{RN}(1 - L) - S)$. For
$L \in [1/4, 4]$ the larger component is in $[1/2, 2)$, so $L$ is a multiple
of $2^{-48}$ below 4, $1 - L$ is exact, and $\hat D = \operatorname{RN}(D)$.
For $L < 1/4$, $D > 1/2$ and $1 - L \le 1.5D$; for $L > 4$,
$|1 - L| \le |D|$. So $|\hat D - D| \le \varepsilon_{D}|D|$ with
$\varepsilon_{D} \le (2.5 + 1.5u)u$. Off the axes $D \ne 0$ (Other operands),
and $D$ is a multiple of $2^{-298}$, so $\hat D$ is normal.

**$t$.** With $m = \operatorname{RN}(1 - a)$, the kernel forms
$\hat A = \operatorname{RN}(m^2 + b^2)$ (`Dekker` rounds $m^2$ first) and
$\hat t = \operatorname{RN}(4a/\hat A)$. All terms of $A$ are nonnegative, so
$\hat A$ is within a relative $\varepsilon_{A} = (2u + u^2)(1 + u) + u$
(`Fma`) or $((1 + u)^3 - 1)(1 + u) + u$ (`Dekker`) of $A$, and $\hat t$ within
$\varepsilon_{t} = (u + \varepsilon_{A})/(1 - \varepsilon_{A})$ of $t$. As
$A \ge b^2 \ge 2^{-298}$, and $(1 - a)^2 \ge 2^{-48}$ for a binary32 $a \ne 1$,
$t \le \max(4/b^2, 2^{51}) \le 2^{300}$; as $A \le 2^{257}$ and
$a \ge 2^{-149}$, $t \ge 2^{-404}$.

**Real part.** `Reduction::ln_1p32` is the binary64 value of the binary32
`ln_1p` of `log.md` at $\hat t$: below $2^{-9}$ the polynomial at $\hat t$,
where a subnormal $\hat t^2$ moves the result by at most $2^{-1075}$ against
$\hat t \ge 2^{-404}$; otherwise the reduction of
$\operatorname{RN}(1 + \hat t)$, with $0 \le k \le 301$. Its error sum is
affine in $k$, so its ratio to $k\ln 2 - \max|\ln z|$ is monotone in $k$ and
the bound at $k = 1$ and $k = 301$ holds for every $k$ between. A relative
error $\varepsilon$ in $t$ moves $\ln(1 + t)$ by at most
$\varepsilon\ln(1 + t)/(1 - \varepsilon)$ (Formulas, with
$|\ln(1 + x)| \le |x|/(1 - |x|)$). The result is the binary64 value over 4,
exactly.

**Imaginary part.** `Bearing::inside32` is the binary64 value of the binary32
`atan2` of `arctangent.md` for $(\pm\hat D, 2b)$: the quotient of the smaller
magnitude by the larger is at least $2^{-298}/2^{257}$, normal, and is rounded
once, and a negative first argument takes $\operatorname{RN}(\operatorname{RN}(\pi_{h} - \Theta) + \pi_{l})$.
The relative error $\varepsilon_{D}$ moves the angle by at most
$\varepsilon_{D}\theta/(1 - \varepsilon_{D})$ (Formulas). The result is the
binary64 value over 2, exactly.

Both binary64 values are normal: $\ln(1 + t)/4 \ge 2^{-407}$, and
$\theta \ge \arctan(2b/|D|) \ge 2^{-406}$. The relative errors before the narrowing
(`complex_area_tangent.py`):

| | real part | imaginary part |
|---|---|---|
| `Fma` | $\le 2^{-42.45}$ | $\le 2^{-44.72}$ |
| `Dekker` | $\le 2^{-42.45}$ | $\le 2^{-44.72}$ |

Narrowing a binary64 value within a relative $\delta$ gives at most
$0.5 + 2^{24}\delta$ binary32 ULP, also for subnormal results (`product.md`):
$0.5 + 2^{-18}$ for the real part and $0.5 + 2^{-20}$ for the imaginary part.
