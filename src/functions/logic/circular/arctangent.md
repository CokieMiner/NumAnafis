# Inverse tangent

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers. `arctangent.py` certifies the tables and
the error sums used below.

| Function | binary64 | binary32 |
|---|---|---|
| `atan`, `acot` | $\le 0.5 + 2^{-9}$ ULP | $\le 0.5 + 2^{-20}$ ULP |
| `atan2` | $\le 0.5 + 2^{-8}$ ULP | $\le 0.5 + 2^{-20}$ ULP |

## Special values

- `atan`: NaN gives NaN, $\pm 0$ gives $\pm 0$, $\pm\infty$ gives
  $\pm\pi/2$ (the nearest value). It is odd.
- `acot` $= \arctan(1/x)$: NaN gives NaN, $\pm 0$ gives $\pm\pi/2$, $\pm\infty$
  gives $\pm 0$. It is odd.
- `atan2(y, x)` follows C11 Annex F (F.10.1.4): $\pm 0$ for $y = \pm 0$ and
  $x \ge +0$, $\pm\pi$ for $y = \pm 0$ and $x \le -0$, $\pm\pi/2$ for $x = \pm 0$
  and $y \ne 0$, $\pm\pi/4$ and $\pm 3\pi/4$ for two infinities, $\pm\pi/2$ for
  infinite $y$ and finite $x$, $\pm 0$ or $\pm\pi$ for finite $y$ and infinite
  $x$, and NaN for a NaN operand. The sign is that of $y$.

## Reduction

Every function evaluates an angle of the ratio $t \in [0, 1]$ in one of four
quadrants, $\Theta = \arctan t$, $\pi/2 - \arctan t$, $\pi - \arctan t$, or
$\pi/2 + \arctan t$, then applies a sign:

- `atan`: $t = |x|$ for $|x| \le 1$; otherwise $t = 1/|x|$ and
  $\Theta = \pi/2 - \arctan t$. `acot` exchanges the two cases.
- `atan2`: $t$ is the smaller of $|x|, |y|$ over the larger; the angle is
  $\pi/2 - \arctan t$ when $|y| > |x|$, and $\pi$ minus that for $x < 0$,
  which is $\pi - \arctan t$ or $\pi/2 + \arctan t$.

**Quotients.** For `atan` and `acot` with $1 < |x| < 2^{500}$, $t = \operatorname{RN}(1/|x|)$,
the remainder $1 - t|x|$ is a binary64 value, and `exact_mul_add`
(`multiplier.md`, with $\operatorname{RN}(t|x|)$ within a factor 2 of 1) forms it
exactly; $t_l = \operatorname{RN}((1 - t|x|)\thinspace t)$ gives
$\vert t + t_l - 1/|x|\vert \le 1.01u^2 t$ and $\vert t_l\vert \le (u/2)t$.
For `atan2` with both magnitudes in $[2^{-500}, 2^{500})$, with $n \le d$ the two
magnitudes, $t = \operatorname{RN}(n \operatorname{RN}(1/d))$ is within
$2.01ut$ of $n/d$ (all operands of the exact products stay below $2^{500}$, as `Dekker` splitting needs), `exact_mul_add` rounds the remainder $n - td$ once
($\operatorname{RN}(td)$ and $n$ lie within a factor 2), and
$t_l = \operatorname{RN}(\operatorname{RN}(n - td) \operatorname{RN}(1/d))$ gives
$\vert t + t_l - n/d\vert \le 6.2u^2 t$, $\vert t_l\vert \le 2.02ut$. Every
quantity is normal there. Otherwise $t_l = 0$.

**Table.** With $i = \operatorname{RN}(64t)$ (formed by adding $1.5 \cdot 2^{52}$
to $64t$, exact) and $c = i/64$, $h = t - c$ is exact: $c = 0$, or
$t \in [c/2, 2c]$ (Sterbenz). Then $\vert h\vert \le 1/128 + 2^{-50}$, the
second term covering a ratio $t$ that exceeds 1 by a few ulps. `ARCTANGENT_TABLE` holds
the double words of the four bases $\arctan c$, $\pi/2 - \arctan c$,
$\pi - \arctan c$, $\pi/2 + \arctan c$, read at the index of the quadrant,
and of $a_1 = 1/(1 + c^2)$, each within $2^{-106}$ of its value, and `ARCTANGENT_COEFFICIENTS` the nearest binary64 values of the
Taylor coefficients $a_2, \dots, a_9$ of $\arctan$ at $c$. Since
$\arctan'(x) = \operatorname{Im}(1/(x - i))$, $a_k$ is
$\pm\operatorname{Im}((c - i)^{-k})/k$, so
$\vert a_k\vert \le (1 + c^2)^{-k/2}/k$ and the series beyond degree $d$ is at most
$\rho^{d+1}/((d + 1)(1 - \rho))$ with $\rho = \vert h\vert/\sqrt{1 + c^2}$.

## Binary64

The kernel forms the exact product $a_{1,h} h = p + e$, the Estrin value $s$
of $a_{1,l} + a_2 h + \dots + a_9 h^8$, and

$$
T = \operatorname{RN}\bigl(h s + \operatorname{RN}((a_{1,h} + 2a_2 h)\thinspace t_l + e)\bigr),
$$

the second term only when $t_l \ne 0$: it is $t_l$ times the slope at $t$ to first
order. With $(B_h, B_l)$ the double word of the base of the quadrant, the
steps subtracted for $\pi/2 - \arctan t$ and $\pi - \arctan t$,
$H = \operatorname{RN}(B_h \pm p)$ is completed exactly by Fast2Sum, since
$B_h = 0$ or $B_h \ge 1/128 \ge \vert p\vert$, and the value before the last
rounding is $V = H + \operatorname{RN}(B_l + \operatorname{RN}(S \pm T))$ with $S$
the Fast2Sum error. `Dekker` rounds each product first. The quadrant and the
sign of the steps are selected without a branch.

$V$ differs from $\Theta$ by the roundings of $s$, $T$, and the two sums,
the errors of the table words and of the coefficients ($h^k$ times the
rounding of $a_k$), the truncation at degree 9, the slope of $t_l$ beyond first
order ($\vert t_l\vert \cdot 3\rho^2/((1 - \rho)^2\sqrt{1 + c^2})$), $t_l^2$,
and the error of $t + t_l$ above. `arctangent.py` bounds the roundings
operation by operation: each rounded operation adds $u$ times the bound on its
operand magnitude plus the propagated error, on every row and quadrant.

Lower bounds on $\Theta$, with $\tau = \min(1, c + 1/128)$:
$\arctan(c - 1/128)$, $\pi/2 - \arctan \tau$, $\pi - \arctan \tau$, and
$\pi/2 + \arctan(c - 1/128)$, and for $i = 0$ in the first quadrant
$\Theta = \arctan t \ge t(1 - t^2/3)$ with an error sum that has no constant
term ($t_l$ is proportional to $t$), so its ratio to $t$ is largest at
$t = 1/128$. An error $\varepsilon t$ of the quotient $t + t_l$ moves $\Theta$
by at most $\varepsilon t$ (the slope is at most 1).

| | `atan` | `atan`, `acot` with $1/\vert x\vert$ | `atan2` |
|---|---|---|---|
| `Fma` | $\delta \le 0.00099u$ | $\delta \le 0.00127u$ | $\delta \le 0.00212u$ |
| `Dekker` | $\delta \le 0.00128u$ | $\delta \le 0.00156u$ | $\delta \le 0.00241u$ |

`atan` and `acot` use the first two quadrants, `atan2` all four. By the
binade argument of `quotient.md`, `atan` and `acot` are within
$0.5 + 2^{53}\delta < 0.5 + 2^{-9}$ ULP and `atan2` is within
$0.5 + 2^{53}\delta < 0.5 + 2^{-8}$ ULP.

**Limits of the format.** For $|x| \ge 2^{500}$, $\arctan x = \pm\pi/2 \mp 1/x$
rounds to $\pm\operatorname{RN}(\pi/2)$, and $\arctan(1/x) = 1/x$ within a relative
$2^{-1000}$, so `acot` returns the correctly rounded $1/x$ (possibly
subnormal). A subnormal $x$ gives $i = 0$, $h = x$, and the result $x$, within
half an ulp of $\arctan x$. `atan2` with a magnitude outside
$[2^{-500}, 2^{500})$ scales both operands by the power of two that puts the
larger in $[1, 2)$, exactly unless the smaller falls below $2^{-500}$ of it; then
$t < 2^{-500}$ and the angle is $y/x$ (correctly rounded, for $x > 0$),
$\pm\pi$, or $\pm\pi/2$, each within a relative $2^{-1000}$ of the exact value
before the single rounding.

**Extended angle.** `Bearing::extended` serves the complex power
(`complex_power.md`), which multiplies the angle by exponents up to $2^{10}$:
it bounds the error absolutely. For both magnitudes in $[2^{-500}, 2^{500})$
it forms $t + t_{l}$ as `atan2` does, and `Slope::extended` evaluates

$$
\Theta = B + a_{1}h + a_{2}h^2 + h^3 R(h) + t_{l}(a_{1} + 2a_{2}h + 3a_{3}h^2),
\qquad R(h) = a_{3} + a_{4}h + \dots + a_{9}h^6,
$$

with $a_{1,h}h$, $h^2 = s + s_{e}$, and $a_{2,h}s$ exact (`two_product`), $a_{2}$
as the double word of `ARCTANGENT_COEFFICIENTS` and
`ARCTANGENT_QUADRATIC_LOW` (within $2^{-106}|a_{2}|$), $R$ by Estrin's scheme
at $s$, and one rounding at the magnitude of $h^3/3$. The high word is
$\operatorname{RN}(\operatorname{RN}(B_{h} \pm a_{1,h}h) \pm a_{2,h}s)$ with
both errors exact (`Fast2Sum`: $|B_{h}| \ge \arctan(1/64) > |a_{1}h|$ or
$B_{h} = 0$ with $a_{2} = 0$, and then the partial sum exceeds
$1/128 > |a_{2}h^2|$), and the low word gathers $B_{l}$, those errors, and the
tail.

`arctangent.py` bounds the roundings, the table and coefficient remainders,
the truncation at degree 9, $t_{l}$ times the slope beyond second order
($|t_{l}|\rho^3/((1 - \rho)\sqrt{1 + c^2})$) and $t_{l}^2$, and the quotient
($6.2u^2 t$), on every row and quadrant, and a last `Fast2Sum`, exact, makes
the low word at most $u$ of the high one. The result is within $2^{-71.80}$
(`Fma`) and $2^{-71.70}$ (`Dekker`) of the angle, absolutely.

**The angle as a pair.** `Bearing::of` returns the magnitude of the angle,
$\operatorname{atan2}(|y|, x) \in [0, \pi]$, as the unevaluated sum $H + L$
before the last rounding, and `atan2` is $\operatorname{RN}(H + L)$ with the
sign of $y$. The special values are double words ($\pi$, $\pi/2$, $\pi/4$,
and $3\pi/4$, within $2^{-107}$ of the angle), so the pair stays within
$\delta\Theta$ of $\Theta$ on every path, and the complex logarithms
(`logarithm/complex.md`) multiply it by $1/\ln b$ with one rounding.
`Bearing::inside` also takes a low word of $x$, and one of $|y|$ with it:
each joins the remainder of $t$ when it belongs to the numerator and enters
as $-t$ times itself when it belongs to the denominator; `logarithm/complex.md` bounds
$t + t_{l}$ with one low word and `complex_bearing.md` with two.

## Binary32

The operand is widened, $t$ is $|x|$, $\operatorname{RN}(1/|x|)$, or
$\operatorname{RN}(n/d)$ in binary64 (relative error at most $u$, which moves
$\Theta$ by at most $u(c + 1/128)$), and the kernel returns
$\operatorname{RN_{24}}(\operatorname{RN}(B_h \pm hs))$ with $s$ the Estrin value of
$a_{1,h} + a_2 h + \dots + a_6 h^5$ and $B_h$ the high word of the base of
the quadrant. Binary64 is used because
the reduction shares the binary64 table. The truncation at degree 6, the
roundings, and the table give a relative error of the binary64 value of at most
$2^{-44.74}$ on every row and quadrant; narrowing gives at most $0.5 + 2^{24}\delta < 0.5 + 2^{-20}$
binary32 ULP, also for subnormal binary32 results (`product.md`). The
complex kernels also pass $x = \pm 0$: then $t = 0$, the steps are zero, and
the base is $\pi/2$ for both signs ($\pi/2 + \arctan 0$ for $-0$).
