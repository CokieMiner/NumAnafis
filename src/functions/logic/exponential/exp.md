# Exponentials

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers; subnormal bounds are in ulps of the
subnormal grid. `exp.py` certifies the table, the constants, the polynomials,
and the overflow margins used below.

| Function | binary64 | binary32 |
|---|---|---|
| `exp`, `exp2`, `exp10` | $\le 0.5 + 2^{-6}$ ULP; subnormal results $\le 0.75 + 2^{-7}$ | $\le 0.5 + 2^{-18}$ ULP |
| `exp_m1` | $\le 0.5 + 2^{-6}$ ULP | $\le 0.5 + 2^{-20}$ ULP |

## Special values and limits

- NaN gives NaN, $+\infty$ gives $+\infty$, $-\infty$ gives $+0$ (`exp_m1`: $-1$),
  and `exp_m1` keeps the zero $\pm 0$.
- A result is $+\infty$ when the exact value reaches the overflow threshold
  $\Omega$ of the format (the largest finite value plus half its ulp). No
  operand has $b^x$ within a relative $2^{-56}$ (binary64) or $2^{-40}$
  (binary32) of $\Omega$ (`exp.py`), more than the relative errors below, so the
  computed value lies on the same side of $\Omega$ as the exact one.
- Binary64 operands with $b^x$ below half the least subnormal return $+0$:
  $x \le -746$, $-1076$, $-324$ for $b = e, 2, 10$; those with $b^x \ge \Omega$,
  $x \ge 710$, $1024$, $308.5$, return $+\infty$ (`exp.py`: every smaller
  operand has $m \le 1024$). Binary64 `exp_m1` returns $-1$
  for $x \le -690$, where $e^x < 2^{-995}$ is below half an ulp of $1$, and
  $e^x$ for $x \ge 690$, where the subtracted 1 is below $2^{-995}$ of the
  result.
- Binary32 operands with $|x| \ge 128$ ($256$ for $2^x$) overflow or round to
  $+0$ (`exp_m1`: $-1$).

## Reduction

With $c = \ln b$, the kernel writes $x = (k/128)(\ln 2)/c + r^\ast$ with an
integer $k$, so $b^x = 2^m T e^{c r^\ast}$, $m = \lfloor k/128\rfloor$,
$T = 2^{j/128}$, $j = k \bmod 128$.

- **Nearest multiple.** For $b = e, 10$, `SHIFT` $= 1.5 \cdot 2^{52}$ turns
  $\operatorname{RN}(x G + \text{SHIFT})$, $G = \operatorname{RN}(128 c / \ln 2)$ (`Dekker`
  rounds $xG$ first), into the integer $k$ nearest $xG$ (or its rounding),
  read from the low bits of the word. With $|G - 128 c / \ln 2| \le 2^{-45.4}$ and
  the operand ranges below, $|128 x c/\ln 2 - k| \le 1/2 + 2^{-34}$. For $b = 2$,
  $\operatorname{RN}(x + 1.5 \cdot 2^{45})$ rounds $x$ to the nearest multiple $k/128$.
  In both cases $|k| < 2^{18}$ for every operand that reaches the
  reduction ($|x| < 746, 1076, 324$).
- **Remainder.** For $b = 2$, $r = x - k/128$ is exact (both are multiples of
  $2^{-60}$ when $k \ne 0$, and $|r| \le 2^{-8}$). For $b = e, 10$, the first part
  $L_1$ of $\ln 2/(128c)$ has 35 bits, so $k L_1$ is exact and so is
  $x - kL_1$: for $k \ne 0$, $x$ and $kL_1$ are multiples of $2^{-61}$ ($b = e$,
  $|x| \ge 2^{-9}$) or $2^{-62}$ ($b = 10$, $|x| \ge 2^{-10}$), and the difference
  is below $2^{-8}$ or $2^{-9}$. Subtracting $kL_2$ with $L_2$ the
  nearest binary64 value of the remainder rounds once (`Dekker`: twice, the
  product below $2^{-78}$); the split leaves $|k| \cdot 2^{-98.4}$. So
  $|r - r^\ast| \le u|r| + 2^{-78}$.
- **Range.** $|c r^\ast| \le \tfrac{\ln 2}{256}(1 + 2^{-34})$, and the polynomial
  domain $|r| \le \rho = (1 + 2^{-30})\tfrac{\ln 2}{256c}$ contains every
  computed $r$; $\rho_c = c\rho \le 0.0027077$.

**Table.** `EXP_TABLE` holds $T_h = \operatorname{RN}(T)$ and
$\tau' = \operatorname{RN}(\tau)$ with $\tau = (T - T_h)/T_h$, so $|\tau| \le u$
and $|\tau' - \tau| \le u^2$. The scale $s = 2^m T_h$ is formed exactly by
adding $m$ to the exponent field; it is normal on every fast path.

**Polynomials.** `exp.py` bounds $E(r) = e^{cr} - 1 - cr - r^2 q(r)$ over
$|r| \le \rho$: $|E| \le 2^{-65.22}$ for the three bases (degree 3), and
$|E(r)| \le 2^{-68.02}|r|$ for `EXP_MINUS_ONE` (degree 4).

## Binary64 $e^x$, $2^x$, $10^x$

Then $b^x = s(1 + T^\ast)$ with $T^\ast = \tau + E^\ast + \tau E^\ast$ and
$E^\ast = e^{c r^\ast} - 1$. The kernel forms $t \approx T^\ast$:

- $b = e$: $t = \operatorname{RN}(r + w)$, $w = \operatorname{RN}(r^2\hat q + \operatorname{RN}(\tau' r + \tau'))$;
- $b = 2, 10$: $t = \operatorname{RN}(r\ell_h + w)$, $w = \operatorname{RN}(r^2\hat q + \operatorname{RN}(r\ell_l + \tau'))$,
  with $\ell_h + \ell_l$ the double word of $c$ (error below $2^{-106}c$),

where $\hat q$ is the Estrin value of $q$ at $r$ with $\hat r^2 = \operatorname{RN}(r^2)$
(`Dekker` rounds every product first). The result is
$\operatorname{RN}(s + st)$, one fused operation (`Dekker`: two roundings).

On $|r| \le \rho$: $|t| \le \rho_c + \rho_c^2/2 + 2u \le 0.0027113$,
$|w| \le 3.67 \cdot 10^{-6}$, and $|q| \le 0.5c^2$. The roundings of
$\hat r^2$, $\hat q$ (at most $1.001u$ in $q$), and $w$ add at most
$1.5 \cdot 10^{-5}u$ (`Dekker` $3 \cdot 10^{-5}u$), and the products with
$\tau'$ at most $u^2$. Collecting the terms of $|t - T^\ast|$:

| Term | $b = e$ | $b = 2$ | $b = 10$ |
|---|---|---|---|
| rounding of $t$, $u\vert t\vert$ | 0.0027113 | 0.0027113 | 0.0027113 |
| reduction, $c\vert r - r^\ast\vert$ | 0.0027077 | 0 | 0.0027077 |
| $\tau E^\ast$ not formed | 0 | 0.0027113 | 0.0027113 |
| $E$, $2^{-65.22}$ | 0.0002098 | 0.0002098 | 0.0002098 |
| other roundings | 0.000019 | 0.000016 | 0.000016 |
| sum (multiples of $u$) | 0.0056478 | 0.0056484 | 0.0083561 |

Since $b^x = s(1 + T^\ast)$ with $1 + T^\ast \ge 0.99728$, the value before the
last rounding has relative error $\delta \le 1.00273 \cdot$ the sum. `Dekker`
adds the rounding of $s t$ ($0.0027187u$) and, for $b = 2, 10$, of $r\ell_h$
($0.0027150u$):

| | $b = e$ | $b = 2$ | $b = 10$ |
|---|---|---|---|
| `Fma` | $\delta \le 0.005664u$ | $\delta \le 0.005664u$ | $\delta \le 0.008379u$ |
| `Dekker` | $\delta \le 0.008402u$ | $\delta \le 0.011112u$ | $\delta \le 0.013827u$ |

By the binade argument of `quotient.md` the result is within
$0.5 + 2^{53}\delta \le 0.5 + 0.013827 < 0.5 + 2^{-6}$ ULP. Every fast-path
operand ($|x| < 700, 1010, 304$) has $|m| \le 1010$, so $s$ and the result
are normal. A `Dekker` product $st$ in the subnormal range is rounded within
$2^{-1075} \le 2^{-12}us$, below the $0.0027187us$ counted above. Tiny
operands make other products underflow, with absolute errors far below $u$ of
the result $\approx 1$.

**Limits of the format.** The cold path (`ExtremeExponential`, `Fma` or
`Dekker`, bounded by `Dekker`) runs the same evaluation with a scale split in
two exact factors. For $m > 0$ it forms
$y = \operatorname{RN}(s'(1 + t))$ with $s' = 2^{m-1}T_h$ and returns $2y$,
which is exact or overflows exactly when $\operatorname{RN}$ of the exact value
does (the margin above). For $m \le 0$ it uses $s' = 2^{m + 1022}T_h$, normal,
and returns $2^{-1022}y$: a normal result is exact and keeps the bound; for a
subnormal result $y < 1$, so $\operatorname{ulp}(y)2^{-1022}$ is at most half a
subnormal ulp, and the second rounding gives at most
$0.5 + \tfrac12(0.5 + 0.013827) < 0.75 + 2^{-7}$ subnormal ulps.

## Binary64 $e^x - 1$

The reduction keeps $r$ as an exact double word: $kL_1$ and $kL_2$ are exact
(35-bit parts), the pair $(h, l_0) = \text{TwoSum}(x - kL_1, -kL_2)$, and
$l = \operatorname{RN}(l_0 - kL_3)$; with the remainder of the split below
$2^{-136.9}$, $|h + l - r^\ast| \le u^2|h| + 2^{-118}$ and $|l| \le 1.01u|h| + 2^{-82}$.
For $k = 0$, $h = x$ and $l = 0$. With $s = 2^m T_h$:

$$
e^x - 1 = (s - 1) + s h + s\bigl[(r^\ast - h) + r^{\ast 2} g(r^\ast) + \tau e^{r^\ast}\bigr],
\qquad g = (e^r - 1 - r)/r^2 .
$$

The kernel forms $s - 1$ by TwoSum and $sh$ by `two_product`, both exact,
and adds their high words by Fast2Sum: for $k = 0$, $s - 1 = 0$; for $k \ne 0$,
$|s - 1| \ge 2^{1/128} - 1$ or $1 - 2^{-1/128}$, at least $0.0054$, while
$|sh| \le 0.00271s$, and $|s - 1| > 0.00271s$ for $s \ge 2^{1/128}$ and
$s \le 2^{-1/128}$. The three error words and
$s \cdot \operatorname{RN}(\hat h^2\hat q + \operatorname{RN}(v h + v))$ with
$v = \operatorname{RN}(\tau' + l)$ form the low part, added to the high word
in the last rounding. The factor $(1 + h)$ on $v$ includes $hl$, the first
term of $r^{\ast 2}g(r^\ast) - h^2 g(h)$.

The kernel runs for $0 < |x| < 690$, where $|m| \le 996$: the product of
$s$ and the splitting constant of `Dekker` is finite. A nonzero $h$ is a
multiple of $2^{-78}$ ($x - kL_1$ of $2^{-61}$, $kL_2$ of $2^{-78}$), so the
partial products of the `Dekker` product $sh$ are multiples of $2^{m - 130}$,
exact for $m \ge -944$. Below, their roundings total less than $2^{-1072}$,
against $|F| \ge 1 - 2^{-943}$.

Let $F = e^x - 1$. For $k = 0$, $|F| \ge |h|(1 - \rho_c/2)$; for $k \ne 0$,
$|F| \ge 1 - e^{-\ln 2/256} \ge 0.0027039$ and $s/|F| \le 371$. The errors,
relative to $|F|$:

- $\hat h^2$, $\hat q$, and the product rounding of $h^2 q$: at most
  $2.002u h^2$, so $2.005u\rho_c \le 0.00543u$ for $k = 0$ and
  $371 \cdot 2.002u\rho_c^2 \le 0.00545u$ for $k \ne 0$;
- the rounding of $s(\ldots) + B$: $u(371 \cdot 3.67 \cdot 10^{-6} + 3u) \le 0.00137u$
  (`Dekker` twice);
- $\tau$ against $\tau'(1 + h)$: $s(u^2 + u\rho_c^2/2)/|F| \le 0.00137u$;
- $E$: $s|h|2^{-68.02}/|F| \le 1.005 \cdot 2^{-68.02} \le 0.00003u$;
- the error words (each at most $u$ times $|s - 1|$, $|sh|$, or the sum) and
  their two roundings: $8.1u^2$; the reduction, the rounding of $v$, and the
  second-order term $l^2$: below $10^{-6}u$.

So $\delta \le 0.00822u$ (`Fma`; `Dekker` adds the roundings of $s \cdot (\ldots)$ and
of $\hat h^2\hat q$, $0.00274u$, so $0.01096u$), and the result is within
$0.5 + 0.01096 < 0.5 + 2^{-6}$ ULP. A tiny $x$ gives $x$ plus terms below
$2^{-1000}|x|$, rounded once.

## Binary32

The operand is widened, $s = 2^m T_h$ uses $T = 2^{j/32}$ (entry $4j$),
$T_h = T(1 + \delta_T)$ with $|\delta_T| \le u$, and $r$ is one binary64 word:

- $b = 2$: $r = x - k/32$, exact;
- $b = e, 10$: $r = \operatorname{RN}(x - kL)$ with
  $L = \operatorname{RN}(\ln 2/(32c))$; $|k| \le 2^{12.53}$ or $2^{13.74}$ and
  $|L - \ln 2/(32c)| \le 2^{-60.25}$ or $2^{-63.30}$, so
  $c|r - r^\ast| \le cu|r| + 2^{-47.7}$, and `Dekker` adds the rounding of $kL$,
  at most $cu|x| \le 2^{-44.8}$.

The kernel forms $t = \operatorname{RN}(\hat r^2\hat q + \operatorname{RN}(c r))$ ($cr$ exact
for $b = e$) with degree-2 polynomials, $|E| \le 2^{-42.46}$, and returns
$\operatorname{RN_{24}}(\operatorname{RN}(s + st))$; `exp_m1` uses a degree-3
polynomial with $|E(r)| \le 2^{-46.05}|r|$ and returns
$\operatorname{RN_{24}}(\operatorname{RN}(st + \operatorname{RN}(s - 1)))$.
On $|r| \le \tfrac{\ln 2}{64c}(1 + 2^{-30})$, $|ct| \le 0.0109$.

- $e^x$, $2^x$, $10^x$: the binary64 value has relative error at most
  $(2^{-42.46} + 2^{-47.7} + 2^{-44.8} + 2.04u)/0.989 \le 2^{-42.1}$.
- $e^x - 1$: $s - 1$ is exact for $-1 \le m \le 52$ and otherwise within
  $u|F|$. The ratio $s/|F|$ is at most $93.9$ for $k = \pm 1$ and decreases
  with $|k|$, while $|k| \cdot 2^{-60.25}$ grows; their product stays below
  $2^{-47.7}$ ($s/|F| \to 1$ as $k \to 2^{12.53}$, and $s/|F| \to 0$ for negative
  $k$). With $\delta_T$ ($95u$ for $k = \pm 1$), $E$ ($1.02 \cdot 2^{-46.05}$),
  the roundings ($4.1u$), and under `Dekker` the rounding of $kL$
  ($u|x| s/|F| \le 2^{-46}$), the relative error is at most $2^{-44.3}$.

Narrowing a binary64 value within relative $\delta$ of the exact result gives
at most $0.5 + 2^{24}\delta$ binary32 ULP, also for subnormal binary32 results
(`product.md`): $0.5 + 2^{-18.1}$ and $0.5 + 2^{-20.3}$. Every binary64 value
of the binary32 path is normal for $|x| < 128$ ($256$ for $2^x$).

## Power reconstruction helpers

For a normal `Power` with exponent $m \in [-1022, 1023]$, table word $T$, and
tail $t$: `scale` forms $2^{m}T$ exactly by exponent addition; `value` forms
$\operatorname{RN}(2^{m}T + 2^{m}T\cdot t)$; and `pair` returns the normalized
double word $\text{Fast2Sum}(2^{m}T, \operatorname{RN}(2^{m}T\cdot t))$
(exact because $|t| < 2^{-7}$). `exponential_sum`, `exponential_wide` (with
`ExtremeSum` beyond $|y| = 700$), and `exponential32` combine base-$e$
reduction with `value` under the bounds above.

`wide_exp` evaluates $e^{h + l}$ in `Wide` for $|h| \le 10^{5}$ by reducing
$h + l = k\ln 2 + r$ using `LN_2` and `EXP_NARROW[0]` scaled by $2^{-5}$
($|k| \le 144270$, $|r| \le \frac{1}{2}\ln 2 + 2^{-35}$), scaling $w = r/16$
($|w| \le \frac{1}{32}\ln 2$), summing $\sum_{j=0}^{14} w^{j}/j!$ in `Wide`
(tail $< 2^{-120}$ certified in `exp.py`), squaring four times, and shifting
by $2^{k}$. Across 14 Horner steps, one `Wide` quotient, and four squarings,
the relative error stays below $2^{-95}$. Beyond $|h| \ge 10^{5}$, the
exponent saturates to $\pm 10^{5}$.
