# Scaled integers

A `Scaled` value is $v = \pm (M + \delta) 2^g$ with an integer magnitude
$0 \le M < 2^{128}$, a grid exponent $g$, and $\delta = 0$ when the sticky
flag is clear (the value is exact) or $0 < \delta < 1$ when it is set ($u = 2^{-53}$). For
$M > 0$, its top is $t = g + \lfloor \log_2 M \rfloor$, so
$2^t \le |v| < 2^{t + 1}$: $M \le 2^{t - g + 1} - 1$ and $\delta < 1$.
Exact multi-term product sums and extended-exponent double words sit in
`accumulator.md` and `wide.md`.

| Operation | Hypotheses | Guarantee |
|---|---|---|
| `decode`, `float`, `product` | finite binary64 operand(s) | exact, $M < 2^{106}$ |
| `add`, `sum` | (A1)–(A3) (automatic for three exact terms) | output invariant (O): exact or sticky fraction below $2^{t - 122}$ |
| `scale` | any `Scaled` | exact multiplication by $2^n$ |
| `round` | invariant (O) | correctly rounded binary64 (ties to even), including subnormals |
| `pair`, `to_wide` | invariant (O) | normalized double word $(h, l)$ / `Wide` over full exponent range |
| `quotient` | $p \ge 0$, $q > 0$, $\vert q_{l}\vert \le 3uq$, $p, p/q \ge 2^{-969}$ | $\le 0.5 + 2^{-48}$ ULP (subnormal $\le 0.5 + 2^{-49}$) |

## Exact terms

`decode` writes a finite nonzero binary64 value as $X 2^{e}$ with
$X \in [2^{52}, 2^{53})$. A normal value with biased exponent $E$ and
fraction $F$ is $(2^{52} + F) 2^{E - 1075}$. A subnormal value is
$F 2^{-1074}$ with $F$ shifted left by its leading zeros $z$ below bit 52,
which gives $F 2^{z} \cdot 2^{-1074 - z}$. Zero decodes to $X = 0$. `float(x)` is $\pm X 2^{e}$;
`product(x, y)` is $\pm XY 2^{e_x + e_y}$ with $XY < 2^{106}$ exact in
`u128` and the sign of the product. Both are exact, with $M < 2^{106}$.

## `add`

Let $L$ be the operand with the higher top (the first on ties, and the
nonzero one when the other is zero) and $S$ the other. Callers guarantee:

- **(A1)** $L$ is exact, and both magnitudes are below $2^{125}$.
- **(A2)** If $S$ is inexact or loses bits below the new grid, then
  $|S| < 2^{t_L - 17}$.
- **(A3)** If $S$ is inexact, its grid lies below the new grid.

For a term from `float` or `product`, (A2) holds automatically: it loses bits
only if $g_S < G \le t_L - 123$, and then $t_S \le g_S + 105 < t_L - 18$.

If $S = 0$ the result is $L$. Otherwise the new grid is
$G = \min(g_L, t_L - 123)$.

- **Larger operand.** It shifts left by $g_L - G \ge 0$, so it is exact. Its
  top on the new grid is $\max(t_L - g_L, 123) \le 124$, so its aligned value
  $A$ satisfies $2^{123} \le A < 2^{125}$.
- **Smaller operand.** It shifts by $k = g_S - G$. Since $t_S \le t_L$, a
  left shift gives $B = M_S 2^k < 2^{125}$, exactly, with $k \le 124$. A
  right shift by less than 128 gives $B = \lfloor M_S 2^k \rfloor$, and a
  larger one gives $B = 0$; either flags a nonzero discarded fraction. In
  units of $2^G$, the true smaller operand is $B + f$ with
  $f = (\text{discarded} + \delta_S) 2^{k} \in [0, 1)$. By (A3), $f > 0$
  exactly when bits were discarded or $S$ was inexact. The flag $\sigma$
  records this.

The sum on the grid $G$:

- **Equal signs:** $M = A + B < 2^{126}$ and $\delta = f$.
- **Opposite signs, $\sigma$ set:** by (A2),
  $B + f < 2^{t_L - 17 - G} \le 2^{-17} A$. So $|v| = A - B - f$, which
  equals $(A - B - 1) + (1 - f)$ with $1 - f \in (0, 1)$, and the sign is
  that of $L$.
- **Opposite signs, $\sigma$ clear:** the difference is exact and takes the
  sign of the larger aligned magnitude. An exact cancellation is $+0$, the
  round-to-nearest sign.

Output invariant **(O)**: $M < 2^{126}$, and when the sticky flag is set,
$M \ge (1 - 2^{-17}) A - 1 \ge 2^{122}$, so $t - g \ge 122$.

## `sum` of three exact terms

The terms come from `float` or `product`, so $M < 2^{106}$. They are sorted
by top, $t_1 \ge t_2 \ge t_3$, with zero terms last.

**The second term fits** ($T_2 = 0$ or $g_2 \ge t_1 - 123$).
$T_1 + T_2$ is formed on the grid $G_{12} = t_1 - 123$ (since
$g_1 \ge t_1 - 105$). $T_2$ shifts left, so $S_{12}$ is exact. Both
aligned values are below $2^{124}$, so $M_{12} < 2^{125}$. Then
$S_{12} + T_3$:

- if $S_{12}$ has the higher top (or $T_3 = 0$), (A1) holds, and $T_3$ is a
  plain term;
- if $T_3$ has the higher top, it is exact, and the new grid
  $t_3 - 123 \le t_1 - 123 = G_{12}$ shifts $S_{12}$ left, so nothing is
  discarded.

**The second term does not fit** ($g_2 < t_1 - 123$). Then
$t_2 \le g_2 + 105 < t_1 - 18$. $S_{23} = T_2 + T_3$ is a sum of plain terms.
Its magnitude is below $2^{125}$, its value below $2^{t_2 + 2}$ (so its top
is at most $t_2 + 1$), and its grid is $t_2 - 123$. Then $T_1 + S_{23}$:
$T_1$ has the higher top and is exact. Moreover
$|S_{23}| < 2^{t_2 + 2} \le 2^{t_1 - 17}$, which is (A2), and the grid
$t_2 - 123 < t_1 - 123$ shifts $S_{23}$ right, which is (A3).

Every `add` therefore meets its hypotheses. The result is the exact sum, or a
value with invariant (O) whose sticky flag stands for a fraction of the grid
unit with the correct sign. If $S_{23} = 0$, the result is $T_1$.

## `round`

The input satisfies (O). The goal is $\operatorname{RN}(v)$ in binary64.

- **$t < -1075$**, including $M = 0$. Then $|v| < 2^{t + 1} \le 2^{-1075}$,
  half the least subnormal, and the result is a zero with the sign of $v$.
  By (O), $M = 0$ implies $\delta = 0$, so the stored sign of an exact
  zero is returned.
- **Otherwise** let $q = \max(t - 52, -1074)$, the exponent of the last
  significand bit of binary64 numbers in $[2^t, 2^{t+1})$ (the subnormal
  spacing when $t < -1022$), and $s = q - g$.
  - **$s > 0$:** $M = K 2^s + R$ with $0 \le R < 2^s$. The value is
    $(K + (R + \delta)/2^s) 2^q$. With $H = 2^{s-1}$, we have
    $R + \delta > H$ iff $R > H$, or $R = H$ and $\delta > 0$; and
    $R + \delta = H$ iff $R = H$ and $\delta = 0$, since $R$ and $H$ are
    integers and $0 \le \delta < 1$. Rounding up
    in exactly these cases, with ties to even $K$, is round to nearest even.
    The shift is at most $125 - 52 = 73$ for normal results, since
    $t - g \le 125$. In the subnormal case it is
    $s = -1074 - g \le -1074 - (t - 125) \le 126$.
  - **$s \le 0$:** by (O), $\delta = 0$, because $\delta > 0$ gives
    $s \ge t - 52 - g \ge 70$. The value $M 2^g$ is a multiple of $2^q$
    below $2^{t+1}$, so it is representable, and shifting left by
    $-s \le 52$ is exact.

**Encoding.** The word $(q + 1074) 2^{52} + K'$ for a significand
$K' \in [0, 2^{53}]$ at exponent $q$ encodes $K' 2^q$. For
$K' \ge 2^{52}$ it is biased exponent $q + 1075$ with fraction
$K' - 2^{52}$. For $q = -1074$ and $K' < 2^{52}$ it is the subnormal
$K' 2^{-1074}$. A rounding carry to $K' = 2^{53}$ moves into the exponent
field. Every term is below $2^{2048}$, so $t \le 2049$ and the
word is below $3073 \cdot 2^{52} < 2^{64}$. Words at or above the encoding of
$\infty$ are clamped to it, which is round-to-nearest overflow.

Every shift is below 128, every sum fits `u128`, and every exponent fits `i64`
with a wide margin, since the terms' exponents lie in $[-2300, 2100]$.

`pair` returns the normalized double word $(h, l)$ with $h = \operatorname{RN}(v)$
and $l = \operatorname{RN}(v - h)$ via `round`, `add(float(-h))`, and `round`.
`to_wide` lifts any `Scaled` value directly into `Wide` without trial shifts:
zero maps to `Wide::ZERO`, and any nonzero value with top bit exponent $t$
shifts by $-t$ into $[1, 2)$, extracts `pair`, and sets exponent $t$.

## `quotient`

For $p \ge 0$, $q > 0$, and $|q_{l}| \le 3uq$, with $p$ and $p/q$ at least
$2^{-969}$: $\hat q = \operatorname{RN}(p/q)$ is within $up/q$ of $p/q$, and the
remainder $\rho = p - \hat qq$ is a binary64 value that `exact_mul_add` forms
exactly (`multiplier.md`), with $|\rho| \le up$. Since
$|\hat qq_{l}| \le 3(1 + u)up$, $W = |\rho - \hat qq_{l}| \le 4.01up$. The low
word $\hat q_{l} = \operatorname{RN}(\operatorname{RN}(\rho - \hat qq_{l})/q)$
takes one rounding of at most $uW$ for the fused operation (`Fma`) or one more
of at most $3.01u^2p$ for the `Dekker` product, and one of at most $uW/q$ for
the division. From

$$
\frac{p}{q + q_{l}} = \hat q + \frac{\rho - \hat qq_{l}}{q}\cdot\frac{1}{1 + q_{l}/q},
$$

the dropped factor adds at most $3.01uW/q$. So $\hat q + \hat q_{l}$ is within
$(5.03u \cdot 4.01u + 3.01u^2)p/q \le 23.2u^2p/q$ of the quotient, a relative
$2^{-101.4}$ at most, and $|\hat q_{l}| \le 4.1u\hat q$.

`float` gives both words exactly, and `add` sums them under (A1) and (A2)
($|\hat q_{l}| < 2^{-17}|\hat q|$); `scale` is exact and `round` rounds once.
The result is within half an ulp plus $2^{-101}$ of the value in relative
terms, $0.5 + 2^{-48}$ ULP, and a subnormal result within half an ulp of the
subnormal grid plus $2^{-101} \cdot 2^{-1022}/2^{-1074} = 2^{-49}$ of it.
