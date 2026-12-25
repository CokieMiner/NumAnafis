# Powers

`pow(x, y)` approximates $x^y = e^{y\ln x}$. Errors are in ulps of the exact
value (`multiplier.md` notation, $u = 2^{-53}$), for both multipliers;
subnormal bounds are in ulps of the subnormal grid. `pow.py` generates the
polynomial of the double-word logarithm and certifies it with the error sums
used below, with the tables and the rounding model of `log.py`.

| Function | binary64 | binary32 |
|---|---|---|
| `pow` | $\le 0.5 + 2^{-5}$ ULP outside the overflow band of **Overflow**; subnormal results $\le 0.75 + 2^{-6}$ | $\le 0.5 + 2^{-17}$ ULP outside the same band |

## Special values

The special values are those of IEEE 754-2019 `pow` (§9.2.1), tested in this
order:

- $y = \pm 0$ or $x = 1$ gives 1, for every other operand, NaN included.
- Another NaN operand gives NaN.
- $y = \pm\infty$: 1 for $|x| = 1$; $+\infty$ for $|x| < 1$ with $y = -\infty$
  and for $|x| > 1$ with $y = +\infty$; $+0$ otherwise.
- $y$ is an integer when $y - \operatorname{trunc}(y) = 0$, and an odd one
  when $y/2$ is not an integer. Every $|y| \ge 2^{53}$ is an even integer.
- $x = \pm 0$ or $\pm\infty$: the magnitude is $+\infty$ for a zero with
  $y < 0$ and for an infinity with $y > 0$, and $+0$ otherwise; the result
  takes the sign of $x$ for an odd $y$.
- A negative finite $x$ gives NaN for a non-integer $y$, and otherwise
  $|x|^y$, negated for an odd $y$.

A positive finite $x \ne 1$ and a finite $y \ne 0$ remain. For $|y| < 2^{-65}$
the result is 1: $|y\ln x| < 2^{-65} \cdot 745.2 < 2^{-55.4}$, less than half
an ulp below 1. For $|y| \ge 2^{63}$, $|\ln x| \ge 2^{-53}$ gives
$|y\ln x| \ge 2^{10}$, so the result is $+\infty$ for $x > 1$ with $y > 0$ and
for $x < 1$ with $y < 0$, and $+0$ otherwise. Every other pair takes the kernel
below (via `ExtremePow`, `Fma` or `Dekker`, when $x$ is subnormal).

## Binary64 logarithm as a double word

`Reduction::extended` (`log.rs`) returns $(H, T)$ with
$H = \operatorname{RN}(H + T)$. The reduction of `log.md` gives $x = 2^k z$,
$r = zv - 1$ exactly, $|r| \le \rho \le 2^{-7.472}$, and the word
$w = kK_h + \lambda_h$, an exact multiple of $2^{-42}$ below $2^{11}$, so that

$$
\ln x = w + r - \frac{r^2}{2} + \frac{r^3}{2}P^\ast(r) + (kK_l^\ast + \lambda_l^\ast),
\qquad P^\ast(r) = \frac{\ln(1 + r) - r + r^2/2}{r^3/2},
$$

with $K_l^\ast$ and $\lambda_l^\ast$ the exact remainders of $\ln 2$ and
$\ln(1/v)$.

**Exact part.** $(A, a) = \text{Fast2Sum}(w, r)$, valid since $|w| \ge |r|$ or
$w = 0$ (`log.md`). The square is $r^2 = S + s$ exactly (`two_product`), and
$q = S/2$ is exact. $(B, b) = \text{Fast2Sum}(A, -q)$, so

$$
w + r - \frac{r^2}{2} = B + a + b - \frac{s}{2}
$$

exactly. `pow.py` checks $|A| \ge q$ on every subinterval and for every $k$.

**Polynomial.** `LOG_EXTENDED` holds $c_0, \dots, c_6$, the coefficients of the
polynomial that interpolates $P^\ast$ at the seven Chebyshev points of
$[-R, R]$, $R = 93/2^{14} > \rho$, each rounded to nearest. `pow.py`
regenerates them and certifies $|P - P^\ast| \le 2^{-54.54}$ on $[-R, R]$
with the series of $P^\ast$ and its alternating tail.

**Tail.** With $P(r) = c_0 + rQ(r)$ and $c = \operatorname{RN}(rq)$, within
$2u$ of $r^3/2$, the kernel forms

$$
T_0 = \operatorname{RN}\bigl(c c_0 + \operatorname{RN}(e + g)\bigr),\quad
e = \operatorname{RN}\bigl(-\tfrac{s}{2} + \operatorname{RN}(a + b)\bigr),\quad
g = \operatorname{RN}\bigl(c\operatorname{RN}(r\hat Q) + \operatorname{RN}(kK_l + \lambda_l)\bigr),
$$

where $\hat Q$ is the value of $Q$ at $r$ by Horner's rule in $r^2$ on three
pairs. Only the last operation rounds at the magnitude of $r^3/3$: $e$ is
below $2.1u(|w| + |r|)$, and the product in $g$ below $r^4/3$. The result is
$(H, T) = \text{Fast2Sum}(B, T_0)$; `pow.py` checks $|B| \ge |T_0|$.

**Error.** `pow.py` propagates the magnitude and the error of every operation
(`Dekker` rounds each product first), adds the table and constant remainders
of `log.md` and the polynomial error $\tfrac{|r|^3}{2} \cdot 2^{-54.54}$, and
divides by the least $|\ln x|$: per subinterval for $k = 0$, where
$|\ln x| \ge \rho_i(1 - \rho_i/2)$ on the subinterval of 1; and at $|k| = 1$
and $|k| = 1074$ with the largest table values, the ratio being monotone in
$|k|$. The result is

$$
|H + T - \ln x| \le \varepsilon_L|\ln x|,\qquad
\varepsilon_L \le 2^{-68.72}\ (\texttt{Fma}),\quad 2^{-68.36}\ (\texttt{Dekker}).
$$

The power passes the addend $-0$, which joins
$\operatorname{RN}(kK_l + \lambda_l)$ exactly.

**A low word.** `Reduction::extended_sum` gives $\ln(s + t)$ for the
reduction of $s$ and a low word $|t| \le 2.02us$ (the complex power,
`complex_power.md`): with $\ell = \operatorname{RN}(\operatorname{RN}(t2^{-k})v)$,
$\ln(1 + t/s) = \ln(1 + \ell^\ast/(1 + r))$ for $\ell^\ast = t2^{-k}v$, and the
addend $\ell(1 - r + r^2 - r^3)$, of magnitude at most $2.02u(1 + \rho)^2$, is
within $5u|\ell|$ (the roundings of $\ell$, its factor, and the product) plus
$|\ell|r^4/(1 - r)$ and $\ell^2/2$ of it. It joins the constant word with one
more rounding. On the subinterval of 1 the error then has a constant term,
so `pow.py` takes the ratio at both ends of the range of $|r|$ that the caller
admits; `complex_power.py` runs this model.

## Binary64 power

For the word of a positive $x$ and $2^{-65} \le |y| < 2^{63}$:

1. $E = \operatorname{RN}(yH)$ with $E + \epsilon = yH$ exactly
   (`two_product`), and $E_l = \operatorname{RN}(yT + \epsilon)$. A nonzero
   $H$ has $2^{-53} \le |H| \le 745.2$, so $2^{-118} \le |yH| < 2^{73}$: no
   product or splitting overflows, and the partial products are multiples of
   $2^{-222}$, which is (R). With $|T| \le u|H|$ and $|\epsilon| \le u|E|$,
   $|E_l| \le 2.02u|E|$ and
   $|E + E_l - y(H + T)| \le 4u^2|E|$ (`Dekker` rounds $yT$ first).
   For $x = 1$, $H = T = 0$ and the result is $e^0 = 1$.
2. $E \ge 710$ returns $+\infty$ and $E \le -746$ returns $+0$: the exact
   $y\ln x$ is within a relative $2^{-51}$ of $E$, so above
   $\ln\Omega < 709.79$ or below $\ln 2^{-1076} > -745.9$, where $\Omega$ is
   the overflow threshold of `exp.md`.
3. Otherwise `Power::reduce_sum` (`exp.rs`) reduces $E + E_l$ as `exp.md`
   reduces $x$ for $b = e$: $k$ is the integer nearest $EG$, $E - kL_1$ is
   exact, and
   $r = \operatorname{RN}\bigl((E - kL_1) + \operatorname{RN}(E_l - kL_2)\bigr)$.
   Here $|E_l| \le 2^{-42}$ and $|kL_2| \le 2^{-26}$, so the inner
   operation (`Dekker`: its product and its sum) rounds within $2^{-78}$,
   and with $r^\ast = E + E_l - k\tfrac{\ln 2}{128}$,
   $|r - r^\ast| \le u|r| + 2^{-77.9}$; $|r^\ast|$ exceeds the bound of
   `exp.md` by $|E_l|$, inside the polynomial domain $\rho$ of `exp.md`. The
   evaluation of $2^m T_h(1 + t)$ is that of `exp.md`, whose error with
   $2^{-77.9}$ in place of $2^{-78}$ is $\delta_e \le 0.005665u$ (`Fma`),
   $0.008403u$ (`Dekker`).

**Bound.** A normal result has $|y\ln x| \le \ln\Omega$, so the exponent
$E + E_l$ is within $\eta = \ln\Omega \cdot (\varepsilon_L + 4u^2)$ of $y\ln x$, and the
value before the last rounding has relative error at most
$(e^{\eta} - 1)(1 + \delta_e) + \delta_e$:

| | `Fma` | `Dekker` |
|---|---|---|
| $\delta$ | $\le 0.018763u$ | $\le 0.025214u$ |

By the binade argument of `quotient.md` the result is within
$0.5 + 0.025214 < 0.5 + 2^{-5}$ ULP.

**Range.** The fast path takes $|E| < 700$, where $|m| \le 1010$: the scale
and the result are normal, and a subnormal `Dekker` product is within the
term counted in `exp.md`. For $700 \le |E| < 746$ the cold path (`ExtremeSum`,
`Fma` or `Dekker`) runs the same evaluation and the two-factor scale of `exp.md`
(limits of the format): a normal result keeps the bound. A subnormal result has
$|y\ln x| \le 1075\ln 2$, a relative error $\delta' \le 0.0261u$ before
scaling, and one more rounding:
$0.5 + \tfrac12(0.5 + 0.0261) < 0.75 + 2^{-6}$ subnormal ulps (`pow.py`).

**Overflow.** The result is $+\infty$ when the value before the last
rounding reaches $\Omega$. That value is within a relative $2^{-58}$ of $x^y$,
and $x^y$ comes arbitrarily close to $\Omega$: an infinite result means
$x^y > (1 - 2^{-58})\Omega$, and a finite one $x^y < (1 + 2^{-58})\Omega$.
The band $((1 - 2^{-58})\Omega, \Omega)$ is therefore the one operand set
where the bound of the table does not apply: there the kernel returns
$+\infty$ while the exact value rounds to the largest finite value (`f64::MAX`).
The band is $2^{-58.7}$
wide in $y\ln x$, and $(x, y)$ is two-dimensional, so no certified operand
margin can exclude it; `exp` proves the analogous decision with the margin of
`exp.md` because its exponent is one operand rather than a product.

## Binary32

For a positive finite $x$ and a finite nonzero $y$, the operands are widened.
`Reduction::new32` is exact for every widened binary32 operand, so
`Reduction::evaluate` (`log.md`) summed once gives the binary64 natural
logarithm $\Lambda$ within $\epsilon_{L} = u + 0.006020u(1 + u)$ relative of
$\ln x$, and $E = \operatorname{RN}(y\Lambda)$ is within
$(\epsilon_{L} + u)(1 + u)|y\ln x|$ of $y\ln x$. For $|E| \ge 128$ the result is
$+\infty$ ($E > 0$) or $+0$: $e^{128} > 2^{184}$ is beyond the binary32 range
and $e^{-128} < 2^{-184}$ below half the least binary32 subnormal. Otherwise the
binary32 reduction and polynomial of `exp.md` give a binary64 value within
$2^{-42.1}$ of $e^E$, so within

$$
\delta \le (e^{\eta} - 1)(1 + 2^{-42.1}) + 2^{-42.1} \le 2^{-41.91},\qquad
\eta = 128(\epsilon_{L} + u)(1 + u),
$$

of $x^y$ (`pow.py`). Narrowing as in `product.md` gives at most
$0.5 + 2^{24}\delta < 0.5 + 2^{-17}$ binary32 ULP, subnormal binary32 results
included; an infinite result means $x^y > (1 - 2^{-41})\Omega_{32}$ for the
binary32 threshold $\Omega_{32}$. Every other operand takes the binary64
kernel on the widened operands, and its value is narrowed: within
$0.5 + 2^{-29}$ ULP where it is finite and nonzero.
