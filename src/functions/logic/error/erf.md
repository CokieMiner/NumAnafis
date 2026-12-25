# Error function, complement, and scaled complement

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers; subnormal bounds are in ulps of the
subnormal grid. `erf.py` generates the tables and certifies the approximation
errors, the thresholds, and the error sums below; `gaussian.md` gives the
shared steps.

| Function | binary64 | binary32 |
|---|---|---|
| `erf` | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-21}$ ULP |
| `erfc` | $\le 0.5 + 2^{-5}$ ULP, subnormal results included | $\le 0.5 + 2^{-17}$ ULP |
| `erfcx` | $\le 0.5 + 2^{-5.75}$ ULP, subnormal results included | $\le 0.5 + 2^{-17}$ ULP |

$$
\operatorname{erf} x = \frac{2}{\sqrt\pi}\int_{0}^{x} e^{-\tau^2}\thinspace d\tau,\qquad
\operatorname{erfc} x = 1 - \operatorname{erf} x,\qquad
\operatorname{erfcx} x = F(x) = e^{x^2}\operatorname{erfc} x
$$

(Abramowitz and Stegun, *Handbook of Mathematical Functions*, 7.1.1 and
7.1.2). Write $g(s) = \operatorname{erf}(\sqrt s)/\sqrt s$, $a = |x|$, and
$\sigma$ for the sign of $x$. For $x < 0$, $F(x) = 2e^{x^2} - F(a)$.

## Special values and thresholds

- NaN gives NaN. `erf` is odd, keeps $\pm 0$, and gives $\pm 1$ at
  $\pm\infty$; `erfc` gives $+0$ at $+\infty$ and 2 at $-\infty$; `erfcx`
  gives $+0$ at $+\infty$ and $+\infty$ at $-\infty$.
- The thresholds $S$, $D$, $U$ (`SATURATION`, `DOUBLED`, `UNDERFLOW`) are the
  least binary64 values $w$ with $\operatorname{erfc} w \le 2^{-54}$,
  $2^{-53}$, and $2^{-1075}$; $S_{32}$, $D_{32}$, $U_{32}$ are the least
  binary32 values with $\operatorname{erfc} w \le 2^{-25}$, $2^{-24}$, and
  $2^{-150}$ (`erf.py`). Since $\operatorname{erfc}$ decreases, every
  $a \ge S$ has $\operatorname{erf} a \ge 1 - 2^{-54}$, half an ulp below 1,
  and rounds to 1 (a tie goes to the even value 1); every $x \le -D$ has
  $\operatorname{erfc} x = 2 - \operatorname{erfc}|x| \ge 2 - 2^{-53}$ and
  rounds to 2; every $x \ge U$ has $\operatorname{erfc} x \le 2^{-1075}$ and
  rounds to $+0$. Below each threshold the kernels evaluate the function.
- `OVERFLOW` ($O \approx 26.6287$) is the least binary64 $a$ with $F(-a)$ at or
  above the overflow threshold $\Omega$; $F(-a)$ increases with $a$, so
  $x \le -O$ gives $+\infty$. Both operands next to the crossing keep $F$
  farther than a relative $2^{-56}$ from $\Omega$, and those of binary32
  (near $9.382$) farther than $2^{-40}$ from $\Omega_{32}$: the computed
  values below lie on the same side as the exact ones.
- Binary64 $a < 2^{-900}$: $\operatorname{erf} x = \tfrac{2}{\sqrt\pi}x(1 - \delta)$
  with $0 \le \delta \le x^2/3 < 2^{-1800}$ (alternating series), and the
  kernel rounds $(c_{0} + c_{0,l})x$ once, as an exact sum of two products
  (`scaled.md`), subnormal results included. With
  $|c_{0} + c_{0,l} - 2/\sqrt\pi| \le 2^{-65.29} \cdot 2/\sqrt\pi$ (the
  approximation error of `ERF_ODD` at $s = 0$), the result is within
  $0.5 + 2^{-12}$ ULP. `erfc` and `erfcx` return 1: both are within
  $2^{-899}$ of 1, below half an ulp.

## Partition

Binary64, with $\operatorname{erf} a = h + l$ from `Gaussian::odd` or the
rows of `ERF_TABLE`, and $F = h + l$ from `Gaussian::binade` on `ERFC_TABLE`
or `Gaussian::row` on `ERFCX_TABLE`:

| Operands | `erf` | `erfc` | `erfcx` |
|---|---|---|---|
| $2^{-900} \le a < 1/4$ | odd series | $1 - \operatorname{erf} x$ | `ERFCX_TABLE` |
| $1/4 \le a < 1/2$ | `ERF_TABLE` | $1 - \operatorname{erf} x$ | `ERFCX_TABLE` |
| $1/2 \le x < 25$ | `ERF_TABLE` to $S$ | $e^{-x^2}F(x)$ | $F(x)$ |
| $25 \le x < 32$ | | $e^{-x^2}F(x)$ rounded once, to $U$ | $F(x)$ |
| $32 \le x < 2^{900}$ | | | asymptotic series |
| $x \ge 2^{900}$ | | | $1/(x\sqrt\pi)$ rounded once |
| $-25 < x \le -1/2$ | `ERF_TABLE` to $-S$ | $1 - \operatorname{erf} x$ to $-D$ | $2e^{x^2} - F(a)$ |
| $-O < x \le -25$ | | | $2e^{x^2}$ by `Power::limit` |

## Approximations

The tables hold interpolants at Chebyshev nodes, each coefficient the nearest
binary64 value of the interpolant's, and in binary64 the first two as double
words (the nearest binary64 value and the nearest of the rest):

- `ERF_ODD`: degree 7 in $s \in [0, 1/16]$ for $g$, so that
  $\operatorname{erf} a = a\thinspace p(a^2)$ for $a < 1/4$;
- `ERF_TABLE`: row $k = 0, \dots, 90$, degree 9 in $v \in [-1/2, 1/2]$ for
  $\operatorname{erf}(c_{k} + v/16)$, $c_{k} = (k + 9/2)/16$;
- `ERFC_TABLE`: for $[2^e(1 + i/16), 2^e(1 + (i + 1)/16))$, row
  $16(e + 1) + i$, $e = -1, \dots, 4$, degree 10 in $t \in [-h, h]$ for
  $F(c + t)$, $c$ the middle and $h = 2^{e - 5}$;
- `ERFCX_TABLE`: row $k + 8$, $k = -8, \dots, 8$, degree 10 in
  $t \in [-1/32, 1/32]$ for $F(k/16 + t)$;
- binary32: `ERF_ODD32` (degree 5) and `ERF_TABLE32` (degree 6, rows 0 to 58)
  on the same intervals, `ERFC_TABLE32` (degree 8) on eight intervals
  per binade, $h = 2^{e - 4}$, rows 0 to 47, and `ERFCX_TABLE32` (degree 8),
  row $k + 4$ for $F(k/8 + t)$, $k = -4, \dots, 4$, $t \in [-1/16, 1/16]$.

`erf.py` bounds $\max |p - f|$ over each interval, $f$ the target: $f$ is
expanded at the middle to 24 terms, the rest bounded by Cauchy's estimate on
a disk, and the difference bounded on 64 pieces by its expansion at their
middles, term by term.

The disks use $|\operatorname{erf} z| \le \tfrac{2}{\sqrt\pi}|z|e^{(\operatorname{Im} z)^2}$
(the integral along the segment from 0 to $z$, where
$|e^{-\tau^2 z^2}| \le e^{\tau^2(\operatorname{Im} z)^2}$) on radius 1, and
$|F(z)| \le F(\operatorname{Re} z) \le 1$ for $\operatorname{Re} z \ge 0$, from
$F(z) = \tfrac{2}{\sqrt\pi}\int_{0}^{\infty} e^{-\tau^2 - 2z\tau}d\tau$, on the
disk of radius $c$ (`ERFC_TABLE`); elsewhere
$F(z) = 2e^{z^2} - F(-z)$ gives $|F(z)| \le 2e^{|z|^2} + 1$, which bounds $F$
by $2e^{9/4} + 1$ on the disks of radius 1 about the centers of `ERFCX_TABLE`;
$g$ has an alternating series with decreasing terms. Relative to the least
value of $f$ on the interval:

| Table | `ERF_ODD` | `ERF_TABLE` | `ERFC_TABLE` | `ERFCX_TABLE` | `ERF_ODD32` | `ERF_TABLE32` | `ERFC_TABLE32` | `ERFCX_TABLE32` |
|---|---|---|---|---|---|---|---|---|
| $\max\vert p - f\vert/f$ | $2^{-65.29}$ | $2^{-63.67}$ | $2^{-63.78}$ | $2^{-63.44}$ | $2^{-48.10}$ | $2^{-45.19}$ | $2^{-44.44}$ | $2^{-46.87}$ |

**Asymptotic series.** For $x > 0$ (Abramowitz and Stegun 7.1.23),

$$
F(x) = \frac{1}{x\sqrt\pi}\Biggl(\sum_{n < N}\frac{(-1)^n(2n - 1)!!}{(2x^2)^n} + R_{N}\Biggr),
$$

with $R_{N}$ of the sign of the first omitted term and at most its magnitude.
From $x = 32$ ($r = 1/x^2 \le 2^{-10}$) the binary64 kernel keeps $N = 8$
terms, $|R_{8}| \le (15!!/2^8)r^8 < 2^{-67}$, and binary32 $N = 5$,
$|R_{5}| \le (9!!/2^5)r^5 < 2^{-45}$; the coefficients $(2n - 1)!!/2^n$ are
exact binary64 values.

## Exact reductions

- **Table.** For $a \in [2^e, 2^{e+1})$, $e \ge -2$, $a$ is a multiple of
  $2^{e - 52}$, so $16a - 9/2$ is a multiple of $2^{e - 48}$ below $2^{e + 5}$
  in magnitude: exact in 53 bits. Adding `SHIFT` rounds it to the nearest
  integer $k$, read from the word, and $v = 16a - 9/2 - k$ is exact,
  $|v| \le 1/2$ (ties go to even, and $16a - 9/2 \ge -1/2$ gives $k \ge 0$).
  Below $S$ ($S_{32}$) $k \le 90$ (58). The polynomial is evaluated as in
  `gaussian.md` (rows), with $v$ in place of $t$, pairs joined by $v^2$ and
  $v^4$, and $|a_{1}|/2 < a_{0}$ on every row.
- **Complement.** The rows of `ERFC_TABLE` (`ERFC_TABLE32`) start at $1/2$
  (`gaussian.md`); `erfc` reaches row 91 (34) below $U$ ($U_{32}$), and
  `erfcx` every row below 32.
- **Centered rows.** For $|x| < 1/2$, $x + 1.5 \cdot 2^{48}$ lies in
  $[2^{48}, 2^{49})$, where the ulp is $1/16$: it rounds $x$ to the nearest
  multiple $k/16$ (ties to even $k$), $k \in [-8, 8]$ is the difference of the
  words, and subtracting the constant again is exact. $t = x - k/16$ is
  exact: for $k = 0$ it is $x$, and otherwise $|x| \ge 1/32 \ge |t|$, where
  $k/16$ and $t$ are multiples of the ulp of $x$, so $t$ has at most 53
  bits. Binary32 adds $1.5 \cdot 2^{49}$ (multiples of $1/8$,
  $k \in [-4, 4]$, $|t| \le 1/16$), and $t$ of a binary32 $x$ has at most 25
  bits. `Gaussian::row` (`row32`) evaluates the row at $t$ (`gaussian.md`),
  with $|b_{1}|/32 < b_{0}$ on every row of `ERFCX_TABLE`.
- **Exponential.** $E + E_{l} = x^2$ exactly, $|E_{l}| \le 2^{-43}$ for
  $x < 28$, and `Power::reduce_sum` reduces $\mp(E + E_{l})$ with
  $|k| \le 784 \cdot 128/\ln 2 + 1 < 2^{18}$; `gaussian.md` gives $\tau$ and
  $\varepsilon_{t}$.

## Binary64 paths

**$1 - \operatorname{erf}$.** For $-D < x < 1/2$, $a \ge 2^{-900}$:
$S = \operatorname{RN}(1 - \sigma h)$ with $e = (1 - S) - \sigma h$ exact
(Fast2Sum, $|h| < 2$), and $C = \operatorname{RN}(e - \sigma l)$, $\sigma$
applied by flipping sign bits. `erfc` returns $\operatorname{RN}(S + C)$. The
inner rounding adds at most $u(2u + |l|)$, and the error
$\delta\operatorname{erf}a$ is taken relative to $\operatorname{erfc} x$:
$1 - \operatorname{erf}a$ for $0 < x < 1/2$ (at least $0.479$) and
$1 + \operatorname{erf}a$ for $x < 0$.

**$e^{-x^2}F(x)$.** For $1/2 \le x < 25$, `Gaussian::product` with
$y = -x^2$ and $G = F$; `erf.py` sums its errors on 8 pieces of each row,
with $F$ at the ends of the piece ($F$ decreases). For $x < 25$, $x^2 < 625$
gives $k > -625 \cdot 128/\ln 2 - 1$ and $m \ge -902$, and
$h \ge F(25)(1 - \delta_{F}) > 2^{-6}$: the exponents of $s$ and $h$ sum to at
least $-908 > -970$, so `two_product` is exact for both multipliers and the
scale and the result are normal; a product $sw$ below the normal range rounds
within $2^{-1075}$, below $2^{-160}$ of the result. From 25 to $U$ the cold
variant (`ExtremeComplement`, `Fma` or `Dekker`) rounds once, also into the
subnormal range.

**$\operatorname{erfcx}$ below $1/2$.** For $2^{-900} \le a < 1/2$ the row of
`ERFCX_TABLE` at $t$ gives $F = h + l$, rounded once; `erf.py` bounds its
error on every row as for `ERFC_TABLE`, with $|t| \le 1/32$.

**$\operatorname{erfcx}$ to the left of $-1/2$.** With $2s = 2^{m + 1}T_{h}$
exact and $F(a) = h + l$: $L = \operatorname{RN}(2s - h)$ with
$\lambda = (2s - L) - h$ exact (Fast2Sum, $2s \ge 2 > h$), and the result
$\operatorname{RN}(L + \operatorname{RN}(\lambda + \operatorname{RN}(2st - l)))$.
Against $V = 2e^{x^2} - F(a)$, with $e^{x^2} = s(1 + T^\ast)$, the error is at
most $2s\varepsilon_{t} + \delta_{F}F + u|2st - l| + u(u|L| + |2st - l|)$
(`Dekker`: $u|2st|$ more), relative to $V \ge 2e^{a^2} - F(a)$ at the start
of each row. From $-25$ to $-O$: $a^2 < 709.1$, so $m \le 1023$, and
`Power::limit` with the exponent $m + 1$ gives $2e^{x^2}$ as `exp.md` does,
within $0.008403u$ before its last rounding (`pow.md`, `Dekker`); $F(a)$ is
below $2^{-900}$ of it.

**Asymptotic.** For $32 \le x < 2^{900}$: $v = \operatorname{RN}(1/x)$,
$r = \operatorname{RN}(v^2)$ within $3.01u$, $Q(r)$ by Horner in $r^2$ over
the pairs, $c = \kappa/2$ with $\kappa + \kappa_{l}$ the double word of
$2/\sqrt\pi$ (`Tables::TWO_OVER_ROOT_PI`), and $q = \operatorname{RN}(cv)$
with its exact remainder $\rho = c - qx$ ($|\rho| \le 2.01uc$,
`exact_mul_add`, both $x$ and $q$ inside the range hypothesis of `Dekker`):

$$
\operatorname{RN}\Bigl(q + \operatorname{RN}\bigl(\operatorname{RN}(\rho + \operatorname{RN}(c\thinspace rQ + c_{l}))v\bigr)\Bigr).
$$

Without roundings,
$q + (\rho + c\thinspace rQ + c_{l})/x = (c + c_{l})(1 + rQ)/x$ up to
$c_{l}rQ/x$. From $2^{900}$ on, $r \le 2^{-1800}$, and the kernel rounds
$(\kappa + \kappa_{l})/(2x)$ once in `Wide` (`wide.md`), within a relative
$20u^2 < 2^{-101}$ plus $2^{-106}$ for $\kappa + \kappa_{l}$, subnormal
results included.

## Binary64 bound

Relative errors before the last rounding, the largest over the rows (`erf.py`):

| Path | `Fma` | `Dekker` |
|---|---|---|
| `erf`, odd series | $2^{-61.36}$ | $2^{-61.01}$ |
| `erf`, `ERF_TABLE` | $2^{-60.39}$ | $2^{-60.14}$ |
| `erfc`, $1 - \operatorname{erf}$ | $2^{-60.28}$ | $2^{-60.07}$ |
| `erfc`, $e^{-x^2}F(x)$ | $2^{-58.55}$ | $2^{-58.11}$ |
| `erfcx`, rows | $2^{-60.53}$ | $2^{-60.29}$ |
| `erfcx`, asymptotic | $2^{-60.52}$ | $2^{-60.39}$ |
| `erfcx`, `ERFCX_TABLE` | $2^{-59.67}$ | $2^{-59.41}$ |
| `erfcx`, left of $-1/2$ | $2^{-59.06}$ | $2^{-58.75}$ |

By the binade argument of `quotient.md` a normal result is within
$0.5 + 2^{53}\delta$ ULP: `erf` within $0.5 + 2^{-7.14} < 0.5 + 2^{-7}$,
`erfc` within $0.5 + 2^{-5.11} < 0.5 + 2^{-5}$, and `erfcx` within
$0.5 + 2^{-5.75}$ (left of $-1/2$, `Dekker`). A subnormal result (rounded once) is below
$2^{-1022}$, so the same $\delta$ gives at most $2^{52}\delta$ subnormal ulps
beyond one half. Subnormal `erf` results come only from $a < 2^{-900}$.

## Binary32

The operand is widened; $a^2$ and every product below are formed in
binary64, the polynomials in single words with `mul_add` (`gaussian.md`), and
the binary64 value is narrowed once.

- `erf`: $a\thinspace p(a^2)$ for $a < 1/4$ (zeros included, with their
  sign), the row of `ERF_TABLE32` below $S_{32}$, $\pm 1$ above.
- `erfc`: for $1/2 \le x < U_{32}$,
  $\operatorname{RN}(\operatorname{RN}(s + st) \cdot \hat F)$ with
  `Power::exponential32` at $-x^2$ ($x^2 < 102$). Otherwise
  $\operatorname{RN}(1 - \sigma\hat e)$ with $\hat e$ the value of `erf`
  above, for $|x| < 1/4$ and $-D_{32} < x < 1/2$; 2 from $-D_{32}$ to the left
  and $+0$ from $U_{32}$ on.
- `erfcx`: $\hat F$ from 1/2 to 32; from 32 the series to $n = 4$ over $x$
  ($+0$ at $+\infty$); below $1/2$ the row of `ERFCX_TABLE32` at $t$ (zeros
  included); from $-1/2$ to $-10$
  $\operatorname{RN}(2\hat E - \hat F(a))$ with $\hat E$ the exponential at
  $x^2 < 100$; $+\infty$ from $-10$ to the left, where $F(x) > 2e^{100}$.

Relative errors of the binary64 values (`erf.py`, both multipliers):

| Path | odd series | `ERF_TABLE32` | $1 - \operatorname{erf}$ | $e^{-x^2}F(x)$ | `erfcx` |
|---|---|---|---|---|---|
| $\delta_{32}$ | $2^{-47.96}$ | $2^{-45.17}$ | $2^{-46.10}$ | $2^{-41.89}$ | $2^{-41.70}$ |

Narrowing as in `product.md` gives at most $0.5 + 2^{24}\delta_{32}$ binary32
ULP, subnormal binary32 results included: `erf` within
$0.5 + 2^{-21.17} < 0.5 + 2^{-21}$, `erfc` within
$0.5 + 2^{-17.89} < 0.5 + 2^{-17}$, and `erfcx` within
$0.5 + 2^{-17.70} < 0.5 + 2^{-17}$. Every binary64 value on these paths is
normal: $a^2 \ge 2^{-298}$, $e^{-x^2}F(x) > 2^{-152}$, and
$F(x) > 2^{-129}$ for binary32 $x$.
