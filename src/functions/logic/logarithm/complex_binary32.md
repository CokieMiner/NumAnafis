# Binary32 complex logarithms

Errors are in binary32 ulps of the exact value, per component, for both
multipliers; $u = 2^{-53}$ (`multiplier.md` notation). `complex_binary32.py`
certifies the error sums, with the binary32 errors of `log.py` and
`arctangent.py`. For $z = x + iy$ and $b = e, 2, 10$, with $I = 1/\ln b$,
$\log_{b} z = I\ln(x^2 + y^2)/2 + iI\operatorname{atan2}(y, x)$ (`complex.md`).
For a complex base, $S$ is the magnitude of the terms of a component and
ULP(S) its binary32 ulp (`complex_base.md`).

| Function | binary32 |
|---|---|
| `ln`, `log2`, `log10`, `ln_1p` | $\le 0.5 + 2^{-18}$ ULP (Re), $\le 0.5 + 2^{-20}$ ULP (Im), subnormal components included |
| `log`, a part of $\ln z$ or $\ln b$ zero | $\le 0.5 + 2^{-16}$ ULP |
| `log`, otherwise | $\le 0.5$ ULP $+ 2^{-15}$ ULP(S) |

## Hypotheses and partition

The components are widened to binary64 exactly. Every product of two binary32
values is exact in binary64: it has at most 48 significant bits and lies in
$[2^{-298}, 2^{256}]$. Binary64 is used for these exact squares, which remove
the double words and the scaling of `complex.md`, and because the binary32
logarithm, `ln_1p`, and angle already evaluate in binary64.

- `ln`, `log2`, `log10` with both components finite and nonzero: the fast
  path below.
- `ln_1p` with $-2 \le x \le -1/2$: $1 + x$ is a binary32 value (Sterbenz), and
  the function is `ln` at $(1 + x) + iy$, every case included.
- `ln_1p` with $x$ finite, off $[-2, -1/2]$, and $y$ finite and nonzero: the
  fast path below, unless $D$ cancels.
- `log` where $z$ and $b$ have finite components, neither is zero, and
  $b \ne 1$: the quotient of **Logarithm with a base**; every other operand
  takes the binary64 kernel, narrowed (same section).
- Every other operand of the logarithms (the axes, infinite and NaN
  components, and a cancelling $D$ of `ln_1p`): the binary64 function of the widened operand, rounded to
  binary32 per component. The binary64 component is within
  $(0.5 + 2^{-6})\operatorname{ulp_{53}}(y)$ of the exact value $y$ (`complex.md`),
  and since $\operatorname{ulp_{53}}(y) = 2^{-29}\operatorname{ulp_{24}}(y)$
  (at most $2^{-30}\operatorname{ulp_{24}}(y)$ in the binary32 subnormal range),
  narrowing gives at most $0.5 + (0.5 + 2^{-6})2^{-29} < 0.5 + 2^{-29}$ ULP,
  also for subnormal results (`product.md`), with the special values of
  `complex.md`.

## Logarithms

Let $a \ge c > 0$ be the magnitudes of the components and $D = a^2 + c^2 - 1$.
The kernel forms $\hat D = \operatorname{RN}((a^2 - 1) + c^2)$ from the exact
squares.

**Near 1.** If $|\hat D| < 2^{-9}$, then $a \in [1/2, 2)$: for $a < 1/2$,
$|D| > 1/2$, for $a \ge 2$, $D \ge 3$, and $\hat D$ is within a relative $3u$
of $D$ in both cases. So $a^2$ is a multiple of $2^{-48}$ below 4, $a^2 - 1$
is exact, and $\hat D = \operatorname{RN}(D)$. $D \ne 0$ off the axes (no point with
dyadic components other than $\pm 1$ and $\pm i$ lies on the unit circle),
and $D$ is a multiple of $2^{-298}$, so $\hat D$ is normal. The real part is
the binary32 `ln_1p` polynomial at $\hat D$ (`Reduction::ln_1p32`, `log.md`),
times $I_{h} = \operatorname{RN}(I)$ for $b \ne e$ and rounded, over 2 exactly. A
relative error $\varepsilon$ in $D$ moves $\ln(1 + D)$ by at most
$\varepsilon\vert D/((1 + D)\ln(1 + D))\vert/(1 - 3\varepsilon)$, and the factor
is at most $1.001$ for $|D| \le 2^{-9}$.

**Away from 1.** Otherwise the real part is the binary32 logarithm of base $b$
(`Reduction::evaluate32`, `log.md`) of $s = \operatorname{RN}(a^2 + c^2)$, over 2
exactly. $s \in [2^{-298}, 2^{257}]$, so $|k| \le 300$; the error sums of
`log.md` are affine in $k$, and their ratio to $|k|\ln 2 - \max|\ln z|$ is
monotone in $k$, so the bounds at $k = 1$ and $k = 300$ hold for every $k$
between. Rounding $a^2 + c^2$ moves $\ln$ by at most $u/(1 - u)$, against
$|\ln(a^2 + c^2)| \ge \ln(1 + 2^{-9}/(1 + u))$: when $a \in [1/2, 2)$,
$|D| \ge 2^{-9}/(1 + u)$; when $a < 1/2$, $a^2 + c^2 < 1/2$; when $a \ge 2$,
$a^2 + c^2 \ge 4$.

**Imaginary part.** `Bearing::inside32` is the binary64 value of the binary32
`atan2` of `arctangent.md` for $(x, |y|)$: the quotient of the smaller
magnitude by the larger is at least $2^{-149}/2^{128}$, normal, and is rounded
once, and a negative $x$ takes $\operatorname{RN}(\operatorname{RN}(\pi_{h} - \Theta) + \pi_{l})$.
For $b \ne e$ it is multiplied by $I_{h}$ and rounded.

## Logarithm of $1 + z$

Off $[-2, -1/2]$, with $D = x^2 + 2x + y^2 = |1 + z|^2 - 1$, the kernel forms
$P = \operatorname{RN}(x^2 + 2x)$ (one rounding: $x^2$ is exact) and
$\hat D = \operatorname{RN}(P + y^2)$. The fast path requires
$|P| \le 2^6|\hat D|$; then
$|\hat D - D| \le u|P| + u|\hat D| \le 65u|\hat D|$, so $\hat D$ is within a
relative $\varepsilon_{D} = 65u/(1 - 65u)$ of $D$. A zero $\hat D$ fails the
test. $D \ge -3/4$ for $x > -1/2$ and $D > 0$ for $x < -2$; the factor
$|D/((1 + D)\ln(1 + D))|$ decreases on $(-1, \infty)$, so it is at most
$3/\ln 4$, and $|D/(1 + D)| \le 3$. So $\varepsilon_{D}$ moves $\ln(1 + D)$ by at
most $(3/\ln 4)\varepsilon_{D}/(1 - 3\varepsilon_{D})$ of it.

**Real part.** `Reduction::ln_1p32` at $\hat D$ (`log.md`): below $2^{-9}$ the
polynomial; otherwise the reduction of $\operatorname{RN}(1 + \hat D)$, with
$1 + \hat D \in [1/4, 2^{257}]$ and $|k| \le 258$. $D$ is a nonzero multiple of
$2^{-298}$ (off the real axis, $|1 + z| = 1$ would need $1 + z = \pm i$, so
$x = -1$), so $\hat D$ and $\hat D^2$ are normal. The result is over 2,
exactly.

**Imaginary part.** The angle of $(\operatorname{RN}(1 + x), |y|)$ by
`Bearing::inside32`: $|1 + x| \ge 1/2$ and the quotient of the magnitudes is
at least $2^{-150}/2^{128}$, normal. The relative error $u$ of
$\operatorname{RN}(1 + x)$ moves the angle by at most $u/(1 - u)$ of it
(`complex_area_tangent.md`, Formulas: $|w\thinspace\partial\theta/\partial w| \le \theta$
for the angle $\theta$ of $(w, |y|)$).

## Bounds

All binary64 values are normal: $|\ln(1 + D)| \ge 2^{-299}$ and the angles are
at least $2^{-280}$. The relative errors before the narrowing
(`complex_binary32.py`):

| | real part | imaginary part |
|---|---|---|
| `ln`, `log2`, `log10`, `Fma` | $\le 2^{-42.45}$ | $\le 2^{-44.72}$ |
| `ln`, `log2`, `log10`, `Dekker` | $\le 2^{-42.45}$ | $\le 2^{-44.72}$ |
| `ln_1p`, both | $\le 2^{-42.32}$ | $\le 2^{-44.73}$ |

Narrowing a binary64 value within a relative $\delta$ gives at most
$0.5 + 2^{24}\delta$ binary32 ULP, also for subnormal results (`product.md`):
$0.5 + 2^{-18}$ for the real parts and $0.5 + 2^{-20}$ for the imaginary parts.

## Logarithm with a base

For $\log_{b} z = (\lambda\mu + \theta\phi)/N + i(\theta\mu - \lambda\phi)/N$ with
$\ln z = \lambda + i\theta$, $\ln b = \mu + i\phi$, and $N = \mu^2 + \phi^2$
(`complex_base.md`), the kernel forms the binary64 parts of each logarithm
whose operand has finite components, not both zero:

- off the axes, $\lambda$ and $\theta$ of `ln` above, before the narrowing,
  within a relative $2^{-42.45}$ and $2^{-44.72}$;
- on an axis, $\lambda$ is the binary64 value of the binary32 logarithm of the
  nonzero magnitude (`log.md`, **Binary32**; `log.py` with $|k| \le 300$
  covers $|k| \le 150$), and $\theta$ is $0$, $\operatorname{RN}(\pi/2)$, or
  $\operatorname{RN}(\pi)$ with the sign of $y$.

So each part is within a relative $\delta \le 2^{-42.45}$ of itself
(`complex_binary32.py`). A part is zero exactly where it is: $\lambda = 0$ only
at $z = \pm 1, \pm i$, on an axis, where the reduction of 1 gives $+0$, and
$\theta = 0$ only for $x > 0$, $y = \pm 0$. Nonzero parts lie in
$[2^{-300}, 2^{7}]$ (**Bounds**, and $|\ln a| \ge 2^{-25}$ on an axis for a
binary32 $a \ne 1$), so every nonzero product of two parts lies in
$[2^{-600}, 2^{14}]$ and every rounding below is relative.

**Quotient.** The numerators are
$\operatorname{RN}(\operatorname{RN}(\lambda\mu) + \operatorname{RN}(\theta\phi))$ and
$\operatorname{RN}(\operatorname{RN}(\theta\mu) - \operatorname{RN}(\lambda\phi))$ on the computed
parts, and the norm
$\operatorname{RN}(\operatorname{RN}(\mu^2) + \operatorname{RN}(\phi^2))$. With $T$ the sum of the
magnitudes of the two exact terms ($T = SN$ for a numerator, $T = N$ for the
norm), each is within $\varepsilon T$ of its exact value, where

$$
\varepsilon = 2\delta + \delta^2 + (2u + u^2)(1 + \delta)^2.
$$

The norm is zero only for $b = 1$, which takes the cold path. The quotient
of a computed numerator $n + \alpha$ by $N(1 + \beta)$ differs from $y = n/N$
by at most $(\varepsilon SN + |n|\varepsilon)/(N(1 - \varepsilon)) \le 2\varepsilon S/(1 - \varepsilon)$,
and its rounding adds $u$ of it, so the binary64 value $x$ satisfies

$$
|x - y| \le \eta S, \qquad \eta = \frac{2\varepsilon(1 + u)}{1 - \varepsilon} + u \le 2^{-40.45}.
$$

At $z = b$ the parts coincide: the real numerator is formed as the norm, so
$x = 1$, and the two products of the imaginary numerator are equal, so
$x = +0$. A numerator formed as an exact zero gives a zero with its sign,
the IEEE numerator on the computed parts with each product rounded
(`complex_base.md`, **Special values**).

**Rounding.** The rounding lemma of `minus_one.md` in binary32, with
$\operatorname{ulp}(S) > 2^{-24}S$ for the binary32 ulp, gives
$0.5$ ULP $+ 1.5 \cdot 2^{24}\eta$ ULP(S) $\le 0.5$ ULP $+ 2^{-15.87}$ ULP(S),
also for subnormal components. Where a part is zero, $S = |y|$ and the
binade argument of `quotient.md` gives $0.5 + 2^{24}\eta \le 0.5 + 2^{-16.45}$
ULP. A component is infinite exactly when $x$ reaches the binary32 overflow
threshold $\Omega$, so an infinite component means an exact value above
$\Omega - \eta S$, and a finite one an exact value below $\Omega + \eta S$.

**Cold path.** Where $z$ or $b$ is zero or has an infinite or NaN component,
or $b = 1$, the kernel widens $z$ and $b$, evaluates the binary64 kernel, and
rounds each component to binary32, so its special values are those of
binary64, narrowed. A binary64 component is within
$\tfrac12\operatorname{ulp}(y) + 1.5\eta_{64}S \le 2^{-53}|y| + 2^{-57.6}S$ of $y$,
with $\eta_{64} \le 0.02714u$ (`complex_base.md`; a subnormal $y$ adds at most
$2^{-1075}$, below $2^{-926}$ binary32 ULP), and the rounding lemma in
binary32 gives

$$
0.5\ \mathrm{ULP} + 1.5 \cdot 2^{-29}\ \mathrm{ULP} + 2.25 \cdot 2^{24}\eta_{64}\ \mathrm{ULP(S)}
\le 0.5\ \mathrm{ULP} + 2^{-28.41}\ \mathrm{ULP} + 2^{-33.03}\ \mathrm{ULP(S)},
$$

within the bounds above.
