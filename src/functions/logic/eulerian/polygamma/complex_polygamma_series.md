# Complex polygamma series, recurrence, and reflection terms

| Helper | Hypotheses | Guarantee |
|---|---|---|
| Asymptotic series ($m \in \lbrace 0, 1, 2\rbrace$) | $a \ge 9$ or ($a \ge 1/2$ and $y \ge 14$) | Stieltjes tail $\le 2^{-71.95}$ ($m = 0$), $2^{-65.90}$ ($m = 1$), $2^{-60.95}$ ($m = 2$); Estrin tail $\le 2^{-58.6}, 2^{-57.9}, 2^{-56.6}$ |
| `ComplexGamma::power` & recurrence | $1/2 \le x < 9$, $2^{-400} \le y < 14$, $n \le 9$ | Per-term error $\le 30u^2\vert z+k\vert^{-2}$ (`Fma`) / $50u^2$ (`Dekker`) for $m = 1$; $\le 1024u^2\sum\vert z+k\vert^{-3}$ for $m = 2$ |
| `reflection_term` | $\vert g\vert \le 1/2$, $y \ge 2^{-400}$ | Double-word $T_{m}$ within $(2m + 3)\cdot 0.0001472u + 80u^2$ of $\vert T_{m}\vert \le S_{m}$ (asymptotic for $y \ge 12$) |

This file proves the series, recurrence, and reflection helpers of
`complex_polygamma.md`. Notation follows `multiplier.md` ($u = 2^{-53}$), and
`complex_polygamma.py` certifies `POLYGAMMA_SERIES`, the Stieltjes remainders,
the reflection cutoffs, and the error sums for both `Fma` and `Dekker`.

## Asymptotic series and Stieltjes bounds

For $w = a + a_{l} + iy$ in the right half-plane with $a \ge 9$ or
($a \ge 1/2$ and $y \ge 14$), DLMF 5.11.2, 5.15.8, and 5.15.9 give

$$
\psi(w) = \ln w - \frac{1}{2w} + \sum_{k = 1}^{14} a_{k}^{(0)} w^{-2k} + R_{15}^{(0)}(w),
$$

$$
\psi'(w) = \frac{1}{w}\Bigl(1 + \frac{1}{2w} + \sum_{k = 1}^{14} a_{k}^{(1)} w^{-2k}\Bigr) + R_{15}^{(1)}(w),
\qquad
\psi''(w) = -\frac{1}{w^2}\Bigl(1 + \frac{1}{w} + \sum_{k = 1}^{14} a_{k}^{(2)} w^{-2k}\Bigr) + R_{15}^{(2)}(w),
$$

where $a_{k}^{(0)} = -B_{2k}/(2k)$, $a_{k}^{(1)} = B_{2k}$, and
$a_{k}^{(2)} = (2k + 1)B_{2k}$, stored as nearest binary64 words in
`POLYGAMMA_SERIES`. Differentiating Binet's integral representation and
applying the Stieltjes remainder bound on
$\operatorname{Re} w > 0$ (DLMF 5.9.15, 5.11.ii) bounds the remainder after
$k = 14$ by

$$
|R_{15}^{(m)}(w)| \le |a_{15}^{(m)}|\thinspace |w|^{-30 - m}\sec^{32 + m}\bigl(\tfrac{1}{2}\arg w\bigr).
$$

`complex_polygamma.py` covers the boundary segments $\lbrace 9\rbrace \times [0, 64]$ and
$\lbrace 1/2\rbrace \times [14, 64]$ with $512$ outward-rounded balls and bounds $|w| \ge 64$
with $\sec^2(\tfrac{1}{2}\arg w) < 2$: relative to $|w|^{-m}$ (and $\ln|w|$ for
$m = 0$),

- $m = 0$: $|R_{15}^{(0)}(w)|/\ln|w| \le 2^{-71.95}$;
- $m = 1$: $|w|\thinspace|R_{15}^{(1)}(w)| \le 2^{-65.90}$;
- $m = 2$: $|w|^2\thinspace|R_{15}^{(2)}(w)| \le 2^{-60.95}$.

**Leading terms and Estrin tail.** The kernel forms $(M, M_{l}) = |w|^2$ and
$1/(M + M_{l})$ once (`Multiplier::double_reciprocal`), sharing them with
`Reduction::extended_sum` for $m = 0$, and forms $1/w$, $1/w^2$, and $1/w^3$ in
double words (`Multiplier::double_complex_square` and
`Multiplier::double_complex_product`). The series $sP_{m}(s)$ in $s = w^{-2}$
($|s| \le 1/81$) is evaluated in single words via three four-term Estrin blocks
and one linear pair using `Multiplier::complex_square`,
`Multiplier::complex_mul_add`, and `Multiplier::complex_product`. At
$|w| \ge 9$, $|s a_{1}^{(m)}| \le \tfrac{1}{2}/81 = 1/162$: propagating the
Estrin rounding intervals in `complex_polygamma.py` bounds the single-word tail
error relative to $|w|^{-m}$ (or $\ln|w|$) by $2^{-58.6}$ ($m = 0$),
$2^{-57.9}$ ($m = 1$), and $2^{-56.6}$ ($m = 2$).

## Recurrence and reciprocal powers

For $1/2 \le x < 9$ and $y < 14$, at most $n \le 9$ steps accumulate
$(z + k)^{-m - 1}$ and `TwoSum` before shifting to $a + a_{l} = x + x_{l} + n$:

$$
\psi^{(m)}(z) = \psi^{(m)}(z + n) + (-1)^{m + 1}m!\sum_{k = 0}^{n - 1}(z + k)^{-m - 1}.
$$

In `ComplexGamma::power`, $|z + k|^{-2}$ is formed within $9.1u^2$ relative;
for $m = 0$, $(a + a_{l} - iy)/|z + k|^2$ uses `double_product` and
`scale_double`; for $m = 1$, $((a + a_{l})^2 - y^2 - 2i(a + a_{l})y)/|z + k|^4$
forms $a^2 - y^2 + 2aa_{l}$ by `TwoSum` and `Fast2Sum` without premature
cancellation loss relative to $|z + k|^2$ (so each component error is bounded
by $30u^2|z + k|^{-2}$ under `Fma` and $50u^2|z + k|^{-2}$ under `Dekker`, i.e.,
relative to its contribution to $S_{1}$); for $m = 2$,
`Multiplier::double_complex_product` multiplies the $m = 1$ and $m = 0$ double
words within $65u^2|z + k|^{-3}$ outside the ordinary recurrence.

**Reciprocal cube in the recurrence.** For $m = 2$ put $A = a + a_{l}$ and
$D = A^2 + y^2$. In this window the exact identity is

$$
(A+iy)^{-3} = \frac{A(4A^2-3D) + iy(4y^2-3D)}{D^3}.
$$

The two exact high-word squares serve both $D$ and the numerators. `TwoSum`
and the first-order correction $2aa_{l}$ form $D$; $|a_{l}| \le 4u|a|$ and the
omitted $a_{l}^2$ and rounding of the low word give an error below $48u^2 D$.
The division and its residual correct $D^{-1}$, adding less than $20u^2/D$ to
the error of the denominator. The exact high products of the square and cube,
and the first-order correction $3r^2 r_{l}$ for the inverse pair $(r, r_{l})$,
give a relative error below $240u^2$ in $D^{-3}$.

Each compensated difference $4A^2 - 3D$ or $4y^2 - 3D$ has absolute error
below $240u^2 D$ including rounding of the low terms; the exact differences
have magnitude at most $3D$. Applying the two double-word products adds less
than $80u^2|z + k|^{-3}$ on the modulus scale per component. Throughout
$1/2 \le a < 9$ and $2^{-400} \le y < 14$, any underflow in low-word terms is
negligible on that scale. Including `TwoSum` accumulation, the bound is
$1024u^2$ times the sum of the moduli of the reciprocal-cube terms.

## Reflection terms

For $|g| \le 1/2$ and $y \ge 2^{-400}$, write $\zeta = \pi(g + iy)$ and
$q = e^{2i\zeta} = e^{-2\pi y}(\cos 2\pi g + i\sin 2\pi g)$:

### Large imaginary parts ($y \ge 120$)

Since $\cot\zeta = -i\frac{1 + q}{1 - q}$ and
$1/\sin^2\zeta = -\frac{4q}{(1 - q)^2}$ with $|q| = e^{-2\pi y} \le e^{-240\pi}$,
$T_{0} = -\pi\cot\zeta$ equals $i\pi$ (`POLYGAMMA_PI[0]`) within
$2\pi|q|/(1 - |q|) < 2^{-2170}$, while
$|T_{1}|, |T_{2}| \le 8\pi^3 e^{-240\pi} < 2^{-1079}$ (`complex_polygamma.py`),
strictly below binary64 subnormal underflow ($2^{-1075}$).

### Intermediate imaginary parts ($12 \le y < 120$)

Here $|q| \le e^{-24\pi} < 2^{-108.7}$, so $|\cot\zeta + i| < 2^{-107}$ and
$|1/\sin^2\zeta + 4q| < 2^{-107}|4q|$ (`complex_polygamma.py`). Thus
$T_{0} = i\pi$, while for $m = 1, 2$, $1/\sin^2\zeta = -4q$ and
$\cot\zeta/\sin^2\zeta = 4iq$, evaluated from `Power::reduce_sum` at
$-2\pi y$ and `Angle::half_turns` + `Angle::sine_cosine_double` at $2g$ in full
double words with `POLYGAMMA_PI`, scaled in two exact power-of-two steps.

### Moderate imaginary parts ($2^{-400} \le y < 12$)

`ComplexGamma::trigonometric` (`complex_gamma_series.md`) supplies double words
for $\sin\pi g$, $\cos\pi g$, $\sinh\pi y$, $\cosh\pi y$, and
$D = |\sin\zeta|^2 = \sin^2\pi g + \sinh^2\pi y > 2^{-800}$. Then

$$
\cot\zeta = \frac{\sin\pi g\cos\pi g - i\sinh\pi y\cosh\pi y}{D},
\qquad
\frac{1}{\sin\zeta} = \frac{\sin\pi g\cosh\pi y - i\cos\pi g\sinh\pi y}{D},
$$

and $1/\sin^2\zeta = (1/\sin\zeta)^2$ (`Multiplier::double_complex_square`) and
$\cot\zeta/\sin^2\zeta$ (`Multiplier::double_complex_product`), multiplied by
`POLYGAMMA_PI`, stay within $(2m + 3)\cdot 0.0001472u + 80u^2$ of
$|T_{m}| \le S_{m}$ (`complex_polygamma.py`).
