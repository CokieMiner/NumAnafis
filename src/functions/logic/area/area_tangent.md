# Inverse hyperbolic tangent

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers. `area_tangent.py` certifies the tables,
the polynomial, and the error sums used below.

| Function | binary64 | binary32 |
|---|---|---|
| `atanh`, `acoth` | $\le 0.5 + 2^{-8}$ ULP | $\le 0.5 + 2^{-29}$ ULP |

## Special values

NaN gives NaN. Both functions are odd. `atanh` keeps $\pm 0$, gives
$\pm\infty$ at $\pm 1$ and NaN for $|x| > 1$ (including $\pm\infty$). `acoth`
gives $\pm\infty$ at $\pm 1$, $\pm 0$ at $\pm\infty$, and NaN for $|x| < 1$
(including $\pm 0$).

## Reduction

Every result is $\pm\operatorname{atanh} z$ for $z = |x|$ or $z = 1/|x|$ below
$31/32$, and otherwise half a logarithm:

| | $z < 31/32$ | $z \ge 31/32$ |
|---|---|---|
| `atanh` | $\pm\operatorname{atanh}\vert x\vert$ | $\pm\ln(2/m - 1)/2$, $m = 1 - \vert x\vert$ |
| `acoth` | $\pm\operatorname{atanh}(1/\vert x\vert)$ | $\pm\ln(2/d + 1)/2$, $d = \vert x\vert - 1$ |

since $\operatorname{atanh} y = \ln((1 + y)/(1 - y))/2$. `acoth` tests
$|x| \ge 529/512$ before dividing (so $1/|x| \le 512/529 < 31/32$), and takes
$z = \operatorname{RN}(1/|x|)$ as a double word for $529/512 \le |x| < 2^{500}$,
as in `arctangent.md`: within $1.01u^2 z$, $\vert z_{l}\vert \le 0.51uz$. Where
the logarithm applies, $m$ and $d$ are exact (Sterbenz) with
$2^{-53} \le m \le 1/32$ and $2^{-52} \le d < 17/512$.

**Small $z$.** For $z < 1/32$, $\operatorname{atanh} z = z + z^3 Q(z^2)$ with
$Q(s) = \sum_j s^j/(2j + 3)$. `AREA_TANGENT_SERIES` is a degree-4 polynomial $p$ with
$\vert p - Q\vert \le 2^{-55.53}$ on $[0, 1/1024]$. The kernel forms $z$ and
$\operatorname{RN}(\operatorname{RN}(z\hat s)\hat p)$ with
$\hat s = \operatorname{RN}(z^2)$ and $\hat p$ the Estrin value, adding
$z_{l}(1 + \hat s)$ (the slope to first order) when $z_{l}$ is present. The
cut is at $1/32$ rather than $1/16$ because $Q(0) = 1/3$ is twice the
$1/6$ of $\arcsin$: at $1/16$ the roundings of $z^3 Q$ alone would cost
$0.0086u$.

**Table.** For $1/32 \le z < 31/32$, the row of `AREA_TANGENT_TABLE` comes from the
bits of $z$ or of $1 - z$, as in `arcsine.md`:

- $z < 1/2$: 16 rows per binade, the row given by the exponent and the four
  leading fraction bits of $z$; its center $c$ is the midpoint of that
  interval;
- $z \ge 1/2$: $m = 1 - z$ is exact (Sterbenz) and $m > 2^{-5}$; 32 rows per
  binade, the row given by the exponent and the five leading fraction bits of
  the word below $m$, with center $1 - c$ the midpoint of that interval;
  $c = 1 - (1 - c)$ is exact and $h = (1 - c) - m = z - c$, as in `arcsine.md`.

In both cases $h = z - c$ is exact (Sterbenz), and $\vert h\vert \le \eta$ with
$\eta$ a 32nd of the binade of $z$ and a 64th of the binade of $m$. Each row
holds the double words of $\operatorname{atanh} c$ and $b_1 = 1/(1 - c^2)$
(within $2^{-104}$), and `AREA_TANGENT_COEFFICIENTS` the nearest binary64
values of the Taylor coefficients
$b_k = ((1 - c)^{-k} + (-1)^{k+1}(1 + c)^{-k})/(2k)$, $k = 2, \dots, 9$. The
truncation at degree 9 is bounded with the exact $b_{10}, \dots, b_{60}$ and,
beyond, $\vert b_k\vert \le (1 - c)^{-k}/k$: at most $2^{-63.60}$ of
$\operatorname{atanh} z$.

As in `arcsine.md`, $b_{1,h} h = p + e$ is an exact product,
$H = \operatorname{RN}(A_h + p)$ with $A = \operatorname{atanh} c$ is completed
by Fast2Sum ($A_h > b_1\eta$, checked per row), and

$$
V = H + \operatorname{RN}\bigl(h s + \operatorname{RN}(E + \operatorname{RN}(A_l + S))\bigr),
$$

with $s$ the Estrin value of $b_{1,l} + b_2 h + \dots + b_9 h^8$, $S$ the
Fast2Sum error, and $E = \operatorname{RN}((b_{1,h} + 2b_2 h)\thinspace z_{l} + e)$,
or $E = e$ without $z_{l}$. The result is $\operatorname{RN}(V)$ with the sign
of $x$.

**Logarithm.** For $D = 2/m - 1$ or $2/d + 1$, the kernel forms
$q = \operatorname{RN}(2/d)$, the remainder $2 - qd$ exactly
(`exact_mul_add`, `multiplier.md`), and
$q_{l} = \operatorname{RN}((2 - qd)\thinspace q/2)$, since $q/2$ is $1/d$
within a relative $u$: $\vert q + q_{l} - 2/d\vert \le 2.01u^2 q$. Then
$s = \operatorname{RN}(q \pm 1)$ with its Fast2Sum error ($q > 60$), and
$\ell = \operatorname{RN}(\text{error} + q_{l})$: $s + \ell$ is $D$ within
$4.1u^2 D$, $\vert\ell\vert \le 2.05us$, and $61 < s \le 2^{54}$. The
logarithm of $s + \ell$ is that of `ln_1p` in `log.md` (`evaluate_sum`):
`Reduction` gives $\ln s = H + T$ with $s = 2^k z$, $6 \le k \le 54$, and
$\ell 2^{-k} v$, at most $2.07u$, adds
$\operatorname{RN}(\ell 2^{-k} v(1 - r + r^2))$ to $T$. The result is
$\operatorname{RN}(H + T)/2$ with the sign of $x$.

## Binary64

`area_tangent.py` follows each operation with a bound on the magnitude of its
exact counterpart and on the propagated error; each rounding adds $u$ times
their sum (`Dekker`: once more for each product). For $z_{l}$ it adds the
slope beyond first order: $z^4/(1 - z^2)$ on the small path,
$\sum_{k \ge 3} k\vert b_k\vert\eta^{k-1}$ on the rows; the low word of $b_1$,
the rounding of $b_2$, and $z_{l}^2$ times half the largest second
derivative $2z/(1 - z^2)^2$. On the small path the error has no constant term,
so its ratio to $z \le \operatorname{atanh} z$ is largest at $z = 1/32$. For
each row the error is divided by $\operatorname{atanh}(c - \eta)$; the error
of the double word $z$ adds its distance times the largest slope
$1/(1 - (c + \eta)^2)$.

For the logarithm, `log.py` bounds $\vert H + T - \ln s\vert$ and $\vert T\vert$
for $\vert r\vert \le \rho$ and the largest table values; the correction adds
its roundings, the truncation of $\ln(1 + \ell/(1 + r))$ as in `log.md`, and
$4.1u^2$ for the double word. The sum is affine in $k$ and the result is at
least $k\ln 2 - 0.3494$, so $k = 6$ and $k = 54$ bound the ratio. The relative
error $\delta$ of the value before the last rounding:

| | `atanh` | `acoth` | logarithm |
|---|---|---|---|
| `Fma` | $0.00213u$ | $0.00213u$ | $0.00002u$ |
| `Dekker` | $0.00213u$ | $0.00245u$ | $0.00002u$ |

By the binade argument of `quotient.md` every result is within
$0.5 + 2^{53}\delta < 0.5 + 2^{-8}$ ULP.

**Limits.** $z = 0$ gives $\pm 0$; subnormal $z$ makes the cube underflow with
absolute error $2^{-1075}$, negligible against $z$. For $|x| \ge 2^{500}$,
$\operatorname{atanh}(1/x) = 1/x$ within a relative $2^{-1000}$: `acoth`
returns the correctly rounded $1/x$.

## Binary32

The binary32 functions widen the operand into binary64 and evaluate a dedicated
single-word table path (`Tangent::of` with `NARROW = true`) on $z < 31/32$ (reusing
`AREA_TANGENT_TABLE` and `AREA_TANGENT_COEFFICIENTS` to degree 8 without
`two_product`, `Fast2Sum`, or $b_{1,l}$) and `Tangent::logarithm` beyond:

$$
V_{32} = A_{h} + \operatorname{RN}\bigl(h\thinspace s(h) + A_{l}'\bigr),
$$

with $s(h) = b_{1,h} + b_{2} h + \dots + b_{8} h^{7}$ in Estrin form and
$A_{l}' = A_{l} + b_{1,h} z_{l}$ when $z_{l}$ is present.

`area_tangent.py` bounds the pre-final-addition relative error across both
multipliers by $\delta \le 0.187u$ (`Fma` $0.156u$, `Dekker` $0.187u$). The
rounded binary64 value differs from the exact value by at most
$(0.5 + 0.187) < 0.7$ binary64 ULP, and since
$\operatorname{ulp_{53}}(y)/\operatorname{ulp_{24}}(y) = 2^{-29}$, narrowing
to binary32 gives at most $0.5 + 2^{-29}$ binary32 ULP, subnormal results
included (`product.md`).
