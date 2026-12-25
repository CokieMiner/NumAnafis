# Complex logarithms

Errors are in ulps of the exact value, per component (`multiplier.md`
notation, $u = 2^{-53}$), for both multipliers. `complex.py` certifies the
error sums used below, with the errors of `log.py` and `arctangent.py`. For
$z = x + iy$ and $b = e, 2, 10$, with $I = 1/\ln b$,

$$
\log_{b} z = \frac{I}{2}\ln(x^2 + y^2) + iI\operatorname{atan2}(y, x).
$$

| Function | Real part (binary64) | Imaginary part (binary64) |
|---|---|---|
| `ln`, `ln_1p` | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-8}$ ULP |
| `log2`, `log10` | $\le 0.5 + 2^{-6}$ ULP | $\le 0.5 + 2^{-8}$ ULP |

Subnormal components are included in every bound above.

The binary32 functions are proved in `complex_binary32.md`.

## Special values

The values of C11 Annex G (G.6.3.2), scaled by $I$: the imaginary part is
$I\operatorname{atan2}(y, x)$ with the special values of `atan2` (C11 F.10.1.4),
so $\pi$ at $-0 + i0$, $\pm\pi/2$ at $x \pm i\infty$, $3\pi/4$ and $\pi/4$ at
infinite pairs, and NaN with a NaN component. The real part is $+\infty$ when
a component is infinite (also with a NaN), otherwise NaN when a component is
NaN, and $-\infty$ at $\pm 0 \pm i0$. Conjugation is exact: every step except
the sign of the imaginary part depends on $|x|$, $|y|$, and the sign of $x$.
$\ln 1 = +0$, and $|z| = 1$ exactly gives a real part $+0$.

## Real part

Let $a \ge b \ge 0$ be the magnitudes of the components. On an axis ($b = 0$)
the real part is the real logarithm of $a$ (`log.md`), bit for bit, with its
bound.

**Away from 1.** For $a \in [2^{-500}, 2^{500})$, the exact squares
$a^2 = p + e$ and $b^2 = q + f$ (`two_product`, `multiplier.md`) give
$n = \operatorname{RN}(p + q)$ with its `Fast2Sum` error $g$ and
$l = \operatorname{RN}(g + \operatorname{RN}(e + f))$: $n + l$ is
$a^2 + b^2$ within $4.1u^2(a^2 + b^2)$ and $|l| \le 2.02un$. Squares below the
subnormal range lose at most $2^{-1070}$, against $a^2 \ge 2^{-1000}$.

When $|n - 1| > 2^{-20}$, `Reduction::evaluate_sum` (`log.md`, as for `ln_1p`)
gives $\log_{b}(n + l) = H + T$ with $|l 2^{-k} v| \le 2.02u(1 + |r|)$, and
the result is $\operatorname{RN}(H + T)/2$. `complex.py` adds the error of
`log.py` for the subinterval, the correction and its truncation, and the error
of $n + l$, and divides by $I\mu_i$ (subintervals with $v \ne 1$), by
$I(|r|(1 - |r|/2) - 2.03u)$ on 64 cells of $|r| \in (2^{-20}, \rho_i]$
(subintervals with $v = 1$, where $r = n - 1$), and by $I(|k|\ln 2 - 0.3494)$
for $k \ne 0$ ($|k| = 1$ and $1074$, the ratio being monotone).

**Near 1.** When $|n - 1| \le 2^{-20}$, $s = n - 1$ is exact (Sterbenz) and
$D = a^2 + b^2 - 1 = s + g + e + f$. If $|s| \ge 2^{-36}$, or $g = e = f = 0$,
Fast2Sum gives the double word $D = d + d_{l}$ from $s$ and $l$, within
$3.1u^2$; otherwise `Scaled` (`scaled.md`) forms $D$ exactly from
$a^2 + b^2 - 1$ and rounds it to $d = \operatorname{RN}(D)$ and
$d_{l} = \operatorname{RN}(D - d)$, within $2u^2|D|$ (the sum of the three
exact terms keeps every bit down to $|D|2^{-70}$, so only a dropped sticky bit
can move $d_{l}$, by one of its ulps). Then

$$
\ln(1 + D) = D - \frac{D^2}{2} + \frac{D^3}{3} - \dots, \qquad
\left|\ln(1 + D) - \left(D - \frac{D^2}{2} + \frac{D^3}{3}\right)\right| \le \frac{D^4}{4(1 - |D|)},
$$

and the kernel forms $c = \operatorname{RN}(d_{l} - \hat d^2(1/2 - d/3))$ with
$\hat d^2 = \operatorname{RN}(d^2)$, and $\operatorname{RN}(d + c)/2$, or for
$b \ne e$ the exact product $dI_h = P + E$ and
$\operatorname{RN}(P + \operatorname{RN}(I_h c + \operatorname{RN}(dI_l + E)))/2$.
The terms $d\thinspace d_{l}$ left out are below $2^{-20}u|D|$. Below
$|D| < 2^{-969}$, where $d_{l}$ could be subnormal and $D^2 < 2^{-1938}$, the
result is $DI/2$ rounded once: `Scaled` scales the exact $D$ by $1/2$, or for
$b \ne e$ by $2^{600}$ to a double word that is multiplied by the double word
of $I$ (within $3u^2$) and scaled back by $2^{-601}$ in one rounding.

**Beyond.** For $a \notin [2^{-500}, 2^{500})$ (finite and nonzero), the
result is $\operatorname{RN}(H + \operatorname{RN}(T + c))$ with
$\log_{b} a = H + T$ from `Reduction` in `CompleteComplexLogarithm` (`Fma` or
`Dekker`; subnormal $a$ through `Reduction::word`), and
$c = \operatorname{RN}(\operatorname{RN}(\ln(1 + \hat q^2)/2)\thinspace I_h)$
with $\hat q = \operatorname{RN}(b/a)$ and `ln_1p`: the relative error of
$\hat q^2$ is at most $3.01u$, so $c$ is within $1.6uI$ of
$I\ln(1 + b^2/a^2)/2 \le 0.35I$, against $|\log_{b}|z|| \ge I(500\ln 2 - 0.35 - 0.35)$.

## Imaginary part

`Bearing::of` (`arctangent.md`) returns the angle $\Theta \in [0, \pi]$ of
$(x, |y|)$ as the unevaluated sum $H + L$ before the last rounding of
`atan2`, within $\delta_{a}\Theta$, $\delta_{a} \le 0.00212u$ (`Fma`) or
$0.00241u$ (`Dekker`), also through its cold path. For $b = e$ the result is
$\operatorname{RN}(H + L)$, which is `atan2`. Otherwise the exact product
$HI_h = P + E$ gives $\operatorname{RN}(P + \operatorname{RN}(HI_l + \operatorname{RN}(LI_h + E)))$:
the double word of $I$ is within $2^{-109.5}I$, and the inner roundings add
at most $3u^2\Theta I$. The sign of $y$ is applied last.

When $\Theta < 2^{-499}$ and $y \ne 0$, $x$ finite, $\Theta = |y|/x$ within a
relative $2^{-998}$, and the cold path takes the significands
$|y| = Y2^{j}$, $x = X2^{m}$ (`Binary::exponent`, exact scalings), the double
word $YI/X$ from the exact product $YI_h$, its correction $YI_l$, one division
and its exact remainder (within $3u^2$), and rounds $2^{j-m}YI/X$ once with
`Scaled`, subnormal results included. This keeps $\operatorname{atan2}$'s
low word out of the subnormal range, where it would be rounded.

## Logarithm of $1 + z$

`ln_1p` is $\ln w$ with $w = (1 + x) + iy$: the special values are those of
`ln` at $w$, and on the real axis with $x > -1/2$ the real part is the real
`ln_1p` (`log.md`), bit for bit, so $\pm 0$ is kept.

**$1 + x$ exact.** For $-2^{53} \le x \le -1/2$, $1 + x$ is a binary64 value
(Sterbenz up to $-2$, and below a multiple of $\operatorname{ulp}(x)$ under
$|x|$), and the result is `ln` of $w$, with its bound. For $|x|$ or $|y|$ at
least $2^{500}$ (or a NaN), the result is `ln` of $\operatorname{RN}(1 + x) + iy$:
the rounding moves $x$ by at most 1, against $|w| \ge 2^{499}$, which changes
the logarithm by less than $2^{-499}$ and the angle by less than $2^{-499}$
of itself.

**Otherwise** ($x > -1/2$ or $x < -2^{53}$): `TwoSum` gives $1 + x = s + s_{l}$
exactly. The exact squares and two `TwoSum`s give
$D = 2x + x^2 + y^2 = \sigma + \tau$, with $\tau$ the rounded sum of the four
errors, within $8u^2 T$, $T = 2|x| + x^2 + y^2$. When
$|\sigma| \ge 2^{-30}T$ and $|\sigma| \ge 2^{-969}$, `Fast2Sum` gives the
double word $D = d + d_{l}$ within a relative $2^{-72}$; otherwise $D$ is
formed exactly by `Scaled` from $2x$, $x^2$, and $y^2$, which only happens for
$|D| \le 2^{-27}$.

For $|d| \le 2^{-20}$ the real part is the series of **Near 1** above;
otherwise `TwoSum` gives $1 + d = n + g$ and $\operatorname{RN}(g + d_{l})$ is
the low word of $N = 1 + D$, with $N \ge 1/4$ ($x > -1/2$) or $N \ge 2^{104}$:
the low word is at most $4.1uN$, the double word within $43u^2 N$ (as
$T \le 5N$), and the logarithm follows as **Away from 1** with these bounds.

The angle is that of the double word $s + s_{l}$: `Bearing::of_sum` adds
$s_{l}$ to the remainder of the quotient $t$ (to the numerator when
$|y| > |s|$, as $-ts_{l}$ otherwise), within $8.5u^2t$ instead of the
$6.2u^2t$ of `arctangent.md`; when the angle is below $2^{-499}$ the tiny path
above divides by the double word. $|s| \ge 1/2$, so only $|y| < 2^{-500}$
leaves the window of `Bearing`.

## Bounds

The relative errors of the values before the last rounding (`complex.py`):

| | real part, away ($b = e$, `ln_1p`) | real part, away ($b = 2, 10$) | real part, near 1 | real part, beyond | imaginary part |
|---|---|---|---|---|---|
| `Fma` | $\le 0.00682u$ | $\le 0.00729u$ | $\le 0.00196u$ | $\le 0.00564u$ | $\le 0.00212u$ |
| `Dekker` | $\le 0.00682u$ | $\le 0.00953u$ | $\le 0.00196u$ | $\le 0.00564u$ | $\le 0.00241u$ |

By the binade argument of `quotient.md` every component is within
$0.5 + 2^{53}\delta$ ULP: $0.5 + 2^{-7}$ for the real part of `ln` and `ln_1p`,
$0.5 + 2^{-6}$ for the real part of `log2` and `log10`, and $0.5 + 2^{-8}$ for
the imaginary part of all four; the subnormal components (a real part
$DI/2$ or an imaginary part below $2^{-1022}$) are rounded once from values
within a relative $3u^2$, so the bound holds for them as well. Logarithms are
at most $745$ in magnitude, so nothing overflows.
