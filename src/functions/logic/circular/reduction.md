# Angle reduction

An angle is written $x = k\pi/64 + y^\ast$ with an integer $k$ and the exact
remainder $y^\ast$; the kernels receive $k \bmod 128$ and $y^\ast$ as a double
word $y_h + y_l$ (binary32: one word $y$). Notation of `multiplier.md`,
$u = 2^{-53}$; both multipliers. `reduction.py` certifies every constant and
ratio below.

| Path | Operands | Error of $y_h + y_l$ |
|---|---|---|
| binary64 radians | $\vert x\vert < 2^{18}$ | $2.04u^2\vert y^\ast\vert + \vert k\vert c$, $c \le 2^{-139.8}$ |
| binary32 radians | $\vert x\vert < 2^{18}$ | $2.03u\vert y^\ast\vert + \vert k\vert c_{32}$, $c_{32} \le 2^{-117.2}$ |
| Payne–Hanek, $x$, $x\ln 2$, $x\ln 10$ | finite $\vert x\vert \ge 2^{18}$ | $2^{-102.5}\vert y^\ast\vert + 2^{-132.2}$ |
| scaled, $x\ln 2$, $x\ln 10$ | $2^{-500} \le \vert x\vert < 2^{18}$ | $2^{-103.30}\vert y^\ast\vert + 2^{-136.79}$ |
| binary32 scaled, $x\ln 2$, $x\ln 10$ | $0 < \vert x\vert < 2^{18}$ | $2.54u\vert y^\ast\vert + 2^{-55.20}\vert y^\ast\vert$ |
| half turns, $\pi x$ | $x = 0$ or $2^{-960} \le \vert x\vert < 2^{45}$ | $2^{-104.8}\vert y^\ast\vert$ (binary32: $1.54u\vert y^\ast\vert$) |

In every path $|y^\ast| \le (1 + 2^{-28})\pi/128$. The scaled and
Payne–Hanek paths return $|y_l| \le u|y_h|$; they reduce the angles
$x\ln\beta$ of $\beta^{ix}$ (`exponential/complex.md`) without forming them.
`Angle::reduce` and `Angle::reduce_binary32` select the radians, scaled, or
Payne–Hanek path from $|x|$ and the base, and `Angle::cold_turns` handles
$\pi x$ over the entire finite range (reducing modulo $2$ on
$[2^{45}, 2^{53})$ and returning $0$ for even integers $|x| \ge 2^{53}$).

## Distances

For a binade $[2^E, 2^{E+1})$ of binary64 values $x = m 2^{E-52}$,
$2^{52} \le m < 2^{53}$, and a factor $c = 1$, $\ln 2$, or $\ln 10$, let
$\beta = 2^{E-52} \cdot 2c/\pi$ and $\alpha$ its fractional part. The distance
from $xc$ to the multiples of $\pi/2$ is $\tfrac{\pi}{2}\lVert m\alpha\rVert$. If $p/q$ is the last convergent of
$\alpha$ with $q < 2^{53}$, every $0 < m < 2^{53}$ is below the next
denominator, so $\lVert m\alpha\rVert \ge |q\alpha - p|$ (best approximation of
the second kind; Khinchin, *Continued Fractions*, Theorem 16). `reduction.py`
evaluates this bound $d_E$ for $0 \le E \le 1023$ with partial quotients that
its balls determine, and the same for binary32 ($24$ bits). Values below
$2^{0}$ are less than $\pi/4$ from $0$ only. Multiplying by 32 maps the
multiples of $\pi/64$ to those of $\pi/2$, so $d_{E+5}/32$ bounds the distance
to the multiples of $\pi/64$. The certified minima are:

- nonzero multiples of $\pi/2$: $2^{-60.89}$ (binary64), $2^{-29.21}$ (binary32);
- nonzero multiples of $\pi/64$: $2^{-65.89}$ (binary64), $2^{-34.21}$ (binary32);
- for $x\ln 2$: $2^{-61.89}$ and $2^{-66.89}$; for $x\ln 10$: $2^{-60.40}$ and
  $2^{-65.40}$ (binary64).

So $y^\ast \ne 0$ whenever $k \ne 0$, with $|y^\ast|$ at least the second
minimum, and at least $d_E$ when $k \equiv 0 \pmod{32}$.

## Nearest multiple

Let $G = \operatorname{RN}(64/\pi)$ (`REDUCTION_GRID`) and
$S = 1.5 \cdot 2^{52}$ (`SHIFT`). For $|x| < 2^{18}$, $v = xG$ lies below
$2^{22.35}$, and $\operatorname{RN}(v + S)$ (`Fma`; `Dekker` rounds $v$ first)
lies in $[2^{52}, 2^{53})$, where the spacing is 1: subtracting $S$ exactly
gives an integer $k$ with $|v - k| \le 1/2$, and the low seven bits of the word
are $k \bmod 128$ (the word holds $2^{51} + k$, and $2^{51} \equiv 0$). With
the rounding of $v$ and $|64/\pi - G| \le 2^{-49}$,
$|64x/\pi - k| \le 1/2 + 2^{-29.8}$, so $|y^\ast| \le (1 + 2^{-28})\pi/128$ and
$|k| < 2^{22.35} + 1 < 2^{23}$.

## Binary64 radians

`REDUCTION_STEP` is $P_1 + P_2 + P_3 = \pi/64 - \tau$, where $P_1$ has 30 significant
bits, $|P_2| \le 2^{-35.09}$, $|P_3| \le 2^{-90.65}$, and
$|\tau| \le 2^{-146.79}$. Then $y^\ast = x - k(P_1 + P_2 + P_3 + \tau)$.

- $kP_1$ has at most 53 bits, so both multipliers form $r = x - kP_1$ with
  one rounding. That rounding is exact: for $k = 0$, $r = x$; otherwise
  $|x| \ge 2^{-6}$, $x$ and $kP_1$ are multiples of $2^{-58}$, and
  $|r| \le |y^\ast| + 2^{23}|\pi/64 - P_1| < 2^{-5}$.
- $(p, e_p)$ is the exact product $kP_2$ ($|p| \le (1+u)|k||P_2|$,
  $|e_p| \le u|p|$), and $(h, e_h) = \text{TwoSum}(r, -p)$ is exact, $|e_h| \le u|h|$.
- $s = \operatorname{RN}(e_h - e_p)$ and $y_l = \operatorname{RN}(s - kP_3)$,
  with $kP_3$ rounded first under `Dekker`; $y_h = h$.

From $y^\ast = h + e_h - e_p - kP_3 - k\tau$:

$$
y_h + y_l - y^\ast = (y_l - (s - kP_3)) + (s - (e_h - e_p)) + k\tau .
$$

The terms are at most $u(|s| + |kP_3|)(1 + u) + u|kP_3|(1+u)$ (the second
for `Dekker`), $u^2(|h| + |p|)$, and $|k||\tau|$. With
$|s| \le (1 + u)u(|h| + |p|)$ and
$|h| \le 1.01(|y^\ast| + u|k||P_2| + |k|(|P_3| + |\tau|))$:

$$
|y_h + y_l - y^\ast| \le 2.04u^2|y^\ast| + |k| c, \qquad
c = 2.03u^2|P_2| + 2.03u|P_3| + 1.001|\tau| \le 2^{-139.8},
$$

and $|y_l| \le 1.02u|y^\ast| + |k|(1.03u|P_2| + 1.03|P_3|)$. For $k = 0$ every
step is exact: $y_h = x$, $y_l = 0$. For $k \equiv 0 \pmod{32}$, $k \ne 0$, in
binade $E \le 17$: $|k| < 2^{E+1} \cdot 64/\pi + 1$ and $|y^\ast| \ge d_E$, so
`reduction.py` bounds the ratios over $0 \le E \le 17$:

$$
|y_h + y_l - y^\ast| \le 2^{-64.78}|y^\ast|, \qquad |y_l| \le 2^{-12.77}|y^\ast| .
$$

For $k \ne 0$ every value above is a multiple of $2^{-143}$ (the spacing of
$P_3$), and the exact product has $e_k + e_{P_2} \ge -36$: nothing underflows,
and `two_product` is exact.

**Portable (`Dekker`) path.** Without hardware FMA (`!M::FUSED`),
`REDUCTION_STEP_PORTABLE` splits $\pi/64 = P_1 + Q_2 + Q_3 + Q_4 + \tau_p$ into
parts of $30$, $30$, $30$, and $53$ bits with $|Q_2| \le 2^{-35.09}$,
$|Q_3| \le 2^{-66.30}$, $|Q_4| \le 2^{-97.83}$, and $|\tau_p| \le 2^{-152.18}$.
Since $|k| < 2^{23}$, all three products $kP_1$, $kQ_2$, and $kQ_3$ are exact;
moreover $|Q_2| > 2^{31}|Q_3|$, so
$(p, e_p) = \text{Fast2Sum}(kQ_2, kQ_3)$ is exact with $p + e_p = k(Q_2 + Q_3)$
and $|e_p| \le u|p|$, avoiding Veltkamp–Dekker splitting. Replacing
$(P_2, P_3, \tau)$ by $(Q_2 + Q_3, Q_4, \tau_p)$ in the error formula above
gives strictly smaller $c$ and low-word ratio (`reduction.py`), so every bound
in the table and above holds unchanged.

**A double-word angle.** `Angle::radians_sum` reduces $x + x_{l}$ with
$|x| < 2^{18}$ and $|x_{l}| \le 2^{-36}$: the reduction of $x$ above, then
$\operatorname{RN}(y_l + x_{l})$ and `TwoSum` with $y_h$, exact. The angle
$y_h + y_l$ is within $u(|y_l| + |x_{l}|)$ more of $x + x_{l} - k\pi/64$, its
low word below $u$ of its high word, and its high word within
$(1 + 2^{-28})\pi/128 + 2^{-35} < (1 + 2^{-27})\pi/128$, the domain of
`sine.md`.

## Binary32 radians

The binary32 operand is widened exactly. `REDUCTION_STEP32` is
$P_1 + Q_2 + Q_3 = \pi/64 - \tau_{32}$, with $P_1, Q_2$ of 30 bits,
$|Q_3| \le 2^{-66.30}$, and $|\tau_{32}| \le 2^{-122.33}$. As above, $k$ and
$r = x - kP_1$ are exact, and so is $kQ_2$. The kernel forms
$m = \operatorname{RN}(r - kQ_2)$ and $y = \operatorname{RN}(m - kQ_3)$
(`Dekker` rounds $kQ_3$ first). With
$y^\ast = r - kQ_2 - kQ_3 - k\tau_{32}$ and
$|m| \le 1.01(|y^\ast| + 1.01|k||Q_3|)$:

$$
|y - y^\ast| \le u|m| + u(|m| + |kQ_3|)(1+u) + u|kQ_3| + |k||\tau_{32}|
\le 2.03u|y^\ast| + |k| c_{32},
$$

$c_{32} = 4.06u|Q_3| + |\tau_{32}| \le 2^{-117.2}$. For $k \equiv 0 \pmod{32}$,
$k \ne 0$, with the binary32 $d_E$: $|y - y^\ast| \le 2^{-51.97}|y^\ast|$.

## Payne–Hanek

A finite $|x| \ge 2^{18}$ is $M 2^{E-52}$ with an integer
$M \in [2^{52}, 2^{53})$ and $E \ge 18$. With the bits
$c/\pi = \sum_{i \ge 1} b_i 2^{-i}$ for $c = 1$, $\ln 2$, $\ln 10$ (each
$c/\pi < 1$):

$$
\frac{64|x|c}{\pi} = M \sum_{i \ge 1} b_i 2^{E - 46 - i} .
$$

Terms with $i \le E - 53$ are multiples of $128 M$ and vanish modulo 128. The
192 bits $i = E - 52, \dots, E + 139$ form the integer window $W$ (bits with
$i \le 0$ are zero), and the rest is below $M 2^{-185} < 2^{-132}$. So
$64|x|c/\pi \equiv P 2^{-185} + \theta \pmod{128}$ with $P = MW$ and
$0 \le \theta < 2^{-132}$.

Each row of `REDUCTION_TURNS` holds the bits of $c/\pi$ after a zero word, so bit $i$
sits at position $63 + i$ and bit $E - 52$ at $E + 11$, the biased exponent
minus 1012; the position is at most 1034, so the four words read stay inside
the 20-word row. Each 64-bit window word is cut from two table words by the
same shift. The three products of $M$ by the window words, with carries, give
$P \bmod 2^{192}$ exactly (no 128-bit sum overflows: each is below $2^{118}$).
Bits 185 to 191 of $P$ are its integer part modulo 128, and bits 57 to 184 form
the 128-bit fraction $F$; the bits below 57 add less than $2^{-128}$. If
$F \ge 2^{127}$ the kernel increments $k$ and uses $F - 2^{128}$ (the
two's-complement reading). So $k$ is a nearest integer to $64|x|/\pi$ modulo
128 and the fraction $\hat f = \pm F 2^{-128}$ satisfies

$$
|f^\ast - \hat f| < 2^{-128} + 2^{-132}, \qquad |\hat f| \le 1/2,
$$

where $f^\ast = 64|x|c/\pi - k$ (exact). Since $|y^\ast| = \tfrac{\pi}{64}|f^\ast|$ is
at least $2^{-66.89}$, $|\hat f| > 2^{-63}$, and $F$ normalizes with at most
63 leading zeros. The top 53 and the next 53 bits of the normalized magnitude
convert exactly to $f_{h}$ and $f_{l}$, scaled by powers of two, with
$|f_{l}| < 2^{-52}|f_{h}|$; the 22 bits dropped are below
$2^{-105}|\hat f|$. `REDUCTION_SPACING` is $H + L = (\pi/64)(1 + \eta)$ with
$|\eta| \le 2^{-109.69}$ and $|L| \le 0.53uH$. The kernel forms the exact
product $(p, e)$ of $f_{h}$ and $H$, $|e| \le u|p|$, and
$l = \operatorname{RN}(e + \operatorname{RN}(f_{l} H + \operatorname{RN}(f_{h} L)))$
(`Dekker` rounds $f_{l} H$ first). The three sums are at most
$0.531u|p|$, $2.54u|p|$, and $3.55u|p|$, so the roundings add at most
$(0.531 + 2.54 + 2.0001 + 3.55)u^2|p| \le 8.63u^2|p|$, and $\text{Fast2Sum}(p, l)$,
exact since $|l| < |p|$, gives $y_h + y_l = p + l$ with $|y_l| \le u|y_h|$:

$$
|y_h + y_l - y^\ast| \le (8.63u^2 + 2^{-105} + 2^{-109.69})|y^\ast| + (2^{-128} + 2^{-132})\frac{\pi}{64}
\le 2^{-102.5}|y^\ast| + 2^{-132.2} .
$$

A negative $x$ negates $k$ (modulo 128), $y_h$, and $y_l$. Over $E \ge 18$ with $|y^\ast| \ge d_E$ for $k \equiv 0 \pmod{32}$,
the window term is at most $2^{-71.37}|y^\ast|$ (binary64) and
$2^{-103.05}|y^\ast|$ (binary32 operands, which are binary64 values with 24-bit
significands); for $x\ln 2$ and $x\ln 10$ it is at most $2^{-70.37}|y^\ast|$
and $2^{-71.87}|y^\ast|$, below the ratio $2^{-64.78}$ of the radians path that
`sine.md` also covers.

## Scaled angles

For $\beta^{ix}$, $\beta = 2, 10$, the angle is $xc$, $c = \ln\beta$, with
$2^{-500} \le |x| < 2^{18}$ here. `REDUCTION_GRIDS` holds
$G = 64c/\pi = G_1 + G_2 + G_3 + \tau$, each part the nearest binary64 value
of the remainder: $|G_2| \le 2^{-49.33}$, $|G_3| \le 2^{-103.24}$, and
$|\tau| \le 2^{-158.2}$. The kernel forms

1. the exact products $(p, e) = xG_1$ and $(q, e_2) = xG_2$ (`two_product`;
   the products are at least $2^{-551}$, so both multipliers are exact);
2. $k$ from $\operatorname{RN}(p + \text{SHIFT})$: $|p| < 2^{18}G < 2^{24}$, so
   $k$ is an integer nearest $p$ and the low bits give $k \bmod 128$, and
   $d = p - k$ is exact ($d = p$ for $k = 0$; otherwise $p/k \in [1/2, 2]$,
   Sterbenz);
3. $(m, m_e) = \text{TwoSum}(e, q)$ and $(h, h_e) = \text{TwoSum}(d, m)$, both exact;
4. $c_0 = \operatorname{RN}(xG_3 + e_2)$ (`Dekker` rounds $xG_3$ first),
   $c_1 = \operatorname{RN}(m_e + c_0)$, and $\ell = \operatorname{RN}(h_e + c_1)$.

Then $f^\ast = xG - k = h + h_e + m_e + e_2 + xG_3 + x\tau$, and the double
word $f = h + \ell$ errs by the three roundings of step 4 and $|x\tau|$; the
rounding of $\ell$, at most $u(u|h| + |c_1|)$, is the only part not
proportional to $|x|$. Also $|f^\ast - d| \le 2^{-29.1}$, so
$|y^\ast| = \tfrac{\pi}{64}|f^\ast| \le (1 + 2^{-28})\pi/128$. With `REDUCTION_SPACING`
$H + L$ as in Payne–Hanek, the exact product $(Y, \epsilon) = hH$ and
$r = \operatorname{RN}(\ell H + \operatorname{RN}(hL + \epsilon))$ (`Dekker` rounds
both products first) give $y = Y + r$, and $\text{Fast2Sum}(Y, r)$, exact since
$|r| < 4u|Y|$, returns $y_h + y_l$ with $|y_l| \le u|y_h|$. Against
$(h + \ell)(H + L) = f\tfrac{\pi}{64}(1 + \eta)$ the roundings and $\ell L$ are
at most $4.1u^2|y|$ (`Dekker` $5.6u^2|y|$) plus terms in $|c_1|$.
`reduction.py` sums these bounds over every binade $E < 18$ for both
multipliers:

$$
|y_h + y_l - y^\ast| \le 2^{-103.30}|y^\ast| + 2^{-136.79},
$$

within the Payne–Hanek row. For $k = 0$ every error term is proportional to
$|x|$ and $|y^\ast| \ge 2^E c$: the error is at most $2^{-103.30}|y^\ast|$.
For $k \equiv 0 \pmod{32}$, $k \ne 0$, with $|y^\ast| \ge d_E$: at most
$2^{-85.81}|y^\ast|$ ($x\ln 2$) and $2^{-82.42}|y^\ast|$ ($x\ln 10$).

**Binary32 scaled.** For a binary32 operand $0 < |x| < 2^{18}$ widened to
binary64, `Angle::scaled_binary32` forms the exact product $(p, e) = xG_1$,
the nearest integer $k$ from $\operatorname{RN}(p + \text{SHIFT})$,
$d = p - k$ (exact), $r = \operatorname{RN}(xG_2 + e)$ (`Dekker` rounds $xG_2$
first), $f = \operatorname{RN}(d + r)$, and $y = \operatorname{RN}(fH)$ with
$H = \operatorname{RN}(\pi/64)$ (`REDUCTION_SPACING[0]`). Since
$|x| \ge 2^{-149}$, $|xG_1| \ge 2^{-145}$ and `two_product` is exact for both
multipliers.

Against $f^\ast = xG - k$, the rounding of $r$ and the tail $x(G_3 + \tau)$
are proportional to $|x|$: for $k = 0$ their ratio to $|f^\ast|$ is below
$2^{-100}$, and for $k \ne 0$ `reduction.py` certifies over all binary32
binades $-8 \le E < 18$ that the error divided by the binary32 distance to
$(\pi/64)\mathbb{Z}$ is at most $2^{-55.20}$ ($x\ln 10$) and $2^{-58.82}$
($x\ln 2$), and to $(\pi/2)\mathbb{Z}$ at most $2^{-60.55}$. With the
roundings of $f$ and $fH$ and $|H - \pi/64| \le 0.531uH$,
$|y - y^\ast| \le (2.54u + 2^{-55.20})|y^\ast|$, which keeps
`sine_cosine_binary32` within $2^{-45.06}$ relative (`sine.md`).

## Half turns

For $\pi x$ the kernels reduce $a = |x|$. The products $64a$ are exact and
below $2^{51}$, so `SHIFT` gives the nearest integer $k$ as above, and
$f = 64a - k$ is exact: for $64a < 1/2$ it is $64a$; otherwise $64a$ and $k$
are multiples of $\operatorname{ulp}(64a) \le 1$ and $|f| \le 1/2$. Then
$\pi a = k\pi/64 + y^\ast$ with $y^\ast = f\pi/64$ exactly, and
$|y^\ast| \le \pi/128$. The kernel forms the exact product $(y_h, e) = fH$ and
$y_l = \operatorname{RN}(fL + e)$ (`Dekker` rounds $fL$ first). A nonzero $f$ is
at least $2^{-954}$ (if $64a < 1/2$) or a multiple of $2^{-53}$, so
$e_f + e_H \ge -960$ and the product is exact. With $|e| \le u|y_h|$ and
$|fL| \le 0.531u|y_h|$, $|y_l| \le 1.54u|y^\ast|$; the roundings give
$u|y_l| + u|fL| \le 2.07u^2|y^\ast|$, and with $\eta$:

$$
|y_h + y_l - y^\ast| \le 2^{-104.8}|y^\ast|, \qquad |y_l| \le 1.54u|y^\ast| .
$$

For binary32 operands $|x| < 2^{24}$, `Angle::half_turns_binary32` forms only
$y = \operatorname{RN}(fH)$, bit-identical to $y_h$ above and within
$(1.54u + 2^{-104.8})|y^\ast|$ of $y^\ast$.
