# Hyperbolic functions

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers; subnormal bounds are in ulps of the
subnormal grid. `sinh.py` certifies the weights, the error sums, and the
overflow margins used below; the polynomial bounds are those of `exp.py`.

| Function | binary64 | binary32 |
|---|---|---|
| `sinh` | $\le 0.5 + 2^{-12}$ ULP | $\le 0.5 + 2^{-21}$ ULP |
| `csch` | $\le 0.5 + 2^{-12}$ ULP; subnormal $\le 0.75 + 2^{-13}$ | $\le 0.5 + 2^{-21}$ ULP |
| `cosh`, `sech` | $\le 0.5 + 2^{-14}$ ULP; subnormal `sech` $\le 0.75 + 2^{-15}$ | $\le 0.5 + 2^{-21}$ ULP |
| `tanh` | $\le 0.5 + 2^{-12}$ ULP | $\le 0.5 + 2^{-20}$ ULP |
| `coth` | $\le 0.5 + 2^{-11}$ ULP | $\le 0.5 + 2^{-20}$ ULP |

`sinh_cosh` returns the values of `sinh` and `cosh`.

## Special values and limits

- NaN gives NaN. At $\pm\infty$: `sinh` $\pm\infty$, `cosh` $+\infty$, `tanh`
  and `coth` $\pm 1$, `sech` $+0$, `csch` $\pm 0$. At $\pm 0$: `sinh` and `tanh`
  keep the zero, `cosh` and `sech` give 1, `coth` and `csch` give $\pm\infty$.
- Every kernel evaluates $a = |x|$ and gives odd functions the sign of $x$.
- Binary64 `tanh` and `coth` return $\pm 1$ for $a \ge 22$: there
  $1 - \tanh a = 2/(e^{2a} + 1) < 2^{-62}$ and $\coth a - 1 < 2^{-62}$, below
  half an ulp of 1.
- Binary64 `tanh` returns $x$, and `coth` and `csch` return
  $\operatorname{RN}(1/x)$, for $a < 2^{-500}$: the exact values are $x$ and
  $1/x$ within a relative $x^2/3 < 2^{-1000}$. Where $1/x$ overflows, so does
  $\coth x$: $1/x$ for the operands next to $2^{-1024}$ stays at least a relative
  $2^{-51}$ from the overflow threshold.
- A result is $\pm\infty$ when the exact value reaches the overflow threshold
  $\Omega$ of the format. No operand has $\sinh x$ or $\cosh x$ within a
  relative $2^{-44.69}$ (binary64) or $2^{-19.72}$ (binary32) of $\Omega$
  (`sinh.py`), more than the relative errors below, so the computed value
  lies on the same side of $\Omega$ as the exact one.

## Binary64 reduction

The kernel runs for $a < 708$ ($2^{-500} \le a < 22$ for `tanh` and `coth`,
$2^{-500} \le a$ for `csch`); the cold path (`ExtremeHyperbolic`, `Fma` or
`Dekker`) reuses it for $708 \le a \le 750$, and the complex kernels for
$a < 1400$. The grid and the
parts are those of `exp.md`: with $\varepsilon = \ln 2/128$, split as
$L_1 + L_2 + L_3$ ($L_1$ and $L_2$ of 35 bits) within
$\zeta = |\varepsilon - L_1 - L_2 - L_3|$, $k$ is the integer nearest
$a/\varepsilon$ (or its rounding), $0 \le k < 2^{18}$, and
$r^\ast = a - k\varepsilon$ has $|r^\ast| \le \tfrac{\ln 2}{256}(1 + 2^{-34})$.
The kernel keeps

$$
h = a - kL_1, \qquad l = \operatorname{RN}(-kL_3 - kL_2), \qquad
\hat h = \operatorname{RN}(h - kL_2),
$$

where $h$ and $kL_2$ are exact (`exp.md`), so $l$ rounds once (`Dekker`: twice)
and $\hat h$ once. With $\lambda = (|L_2| + |L_3|)(1 + u)^2$:

$$
|l| \le k\lambda, \qquad |h + l - r^\ast| \le k(2.01u\lambda + \zeta), \qquad
|\hat h - r^\ast| \le u|\hat h| + k(|L_3| + \zeta).
$$

$\hat h$ is the argument of the series and lies in the polynomial domain
$|\hat h| \le \rho = (1 + 2^{-30})\ln 2/256 \le 0.0027077$; also $|h| \le 0.0027077$.
For $k = 0$, $h = \hat h = a$ and $l = 0$. `HyperbolicPair::binary64` (`LOW = true`) takes the double word
$a + a_l$, $|a_l| \le 2^{-52}a$, reduced at $a$, with
$r^\ast = a + a_l - k\varepsilon$: it adds $a_l$ to $l$ and to $\hat h$, one
rounding each, so $|l| \le k\lambda + |a_l|$ and the two error bounds gain
$u|l|$ and $u|\hat h|$.

**Scales.** Write $k = 128m + j$ and $-k = 128m' + j'$ with
$0 \le j, j' < 128$. With $T_h$ and $\tau$ the table word and relative
remainder of `exp.md` ($|\tau| \le u$, the stored $\tau'$ within $u^2$),
the kernel forms $A = T_h(j)/2$ and $B = 2^{m' - m - 1}T_h(j')$ exactly by
exponent arithmetic. Then

$$
2^{-m}\sinh a = f_s = A(1 + \tau_A)e^{r^\ast} - B(1 + \tau_B)e^{-r^\ast},
\qquad 2^{-m}\cosh a = f_c = A(1 + \tau_A)e^{r^\ast} + B(1 + \tau_B)e^{-r^\ast}.
$$

For $m' - m - 1 < -1022$, that is $m \ge 511$, the kernel uses
$B = 2^{-1022}T_h(j')$ instead; both values are below $2^{-1020}$ while
$f_s, f_c \ge 0.37$, so the change is below $2^{-1019}$ of the result and is
omitted below. $A \ge 1/2$, and $B < 1/2$ for $k \ge 1$ ($m' \le -1$), so
$A \ge B$, with equality only at $k = 0$, where $A = B = 1/2$ and
$\tau_A = \tau_B = 0$. The scaled quantities stay below 2, so no splitting
overflows. For $k \ge 1$, $f_s \ge \min(\sinh(\varepsilon - \rho), 0.37) > 2^{-9}$.
The exact Fast2Sums are $D + d = A - B$ and $S + \sigma = A + B$.

**Table words.** $\beta = \operatorname{RN}(B\tau_B')$,
$\omega = \operatorname{RN}(A\tau_A' + \beta)$, and
$\iota = \operatorname{RN}(A\tau_A' - \beta)$ (`Dekker` rounds $A\tau_A'$ first)
are within $3.03u^2S$ of $\omega_e = A\tau_A + B\tau_B$ and
$\iota_e = A\tau_A - B\tau_B$: $u^2A$ and $u^2B$ from the stored remainders,
$1.01u^2$ times $B$ (and $A$) from the products, and $1.02u^2S$ from the sum.

**Series.** With $O = \sinh r^\ast$ and $V = \cosh r^\ast - 1$:

$$
f_s = (D + d)(1 + V) + (S + \sigma)O + \iota_e(1 + V) + \omega_eO,
\qquad
f_c = (S + \sigma)(1 + V) + (D + d)O + \omega_e(1 + V) + \iota_eO.
$$

The polynomial `EXP_MINUS_ONE` $= q$ of `exp.md` has
$|e^r - 1 - r - r^2q(r)| \le 2^{-68.02}|r|$ on $|r| \le \rho$; with
$P(t) = c_{1} + c_{3}t$ and $Q(t) = c_{0} + c_{2}t + c_{4}t^2$,
$\hat h^3P(\hat h^2)$ and $\hat h^2Q(\hat h^2)$ approximate $\sinh\hat h - \hat h$
and $\cosh\hat h - 1$ within $2^{-68.02}|\hat h|$ each (half the sum or
difference of the error at $\pm\hat h$), $|P| \le 0.1666668$, and
$|Q| \le 0.50001$. Against $O$ and $V$, the argument $\hat h$ moves them by at
most $1.0001(\rho^2/2)|\hat h - r^\ast|$ and $1.0001\rho|\hat h - r^\ast|$.
The kernel forms $\hat t = \operatorname{RN}(\hat h^2)$,
$\hat P = \operatorname{RN}(c_{1} + c_{3}\hat t)$, and $\hat Q$ by Horner's
scheme; the roundings of their terms in $\hat t$ add below $10^{-6}u$
relative.

## Binary64 sine

**High word.** $(H, t_s) =$ `two_mul_add`$(S, h, D)$ (`multiplier.md`), so
$|H + t_s - (D + Sh)| \le u^2(|H| + S|h|)$. Its hypotheses hold: for $k = 0$,
$D = 0$; for $k \ge 1$, $S|h| \le 0.50001D$ at $k = 1$ and $S|h| \le 0.25002D$
for $k \ge 2$ (the table words for $k < 128$, and $B \le A/4$ beyond;
`sinh.py`). For $k \ge 2$, $D - H$ is exact by Sterbenz's lemma. At
$k = 1$, $D = 1.3863 \cdot 2^{e}$; where $H < D/2$, $H \ge 0.49998D > 2^{e - 1}$,
so $D - H$ is a multiple of $\operatorname{ulp}(D)/2$ below $2^{e}$, a value of
the format.

**Low word.** The kernel forms

$$
X = \operatorname{RN}\bigl(\operatorname{RN}(S\hat h)\hat P + \operatorname{RN}(\operatorname{RN}(D + \iota)\hat Q)\bigr), \qquad
Y = \operatorname{RN}\bigl(\operatorname{RN}(\sigma + \omega)h + \operatorname{RN}(d + \iota)\bigr),
$$

$$
Z = \operatorname{RN}(Sl + t_s), \qquad c = \operatorname{RN}\bigl(\operatorname{RN}(\hat tX + Y) + Z\bigr),
$$

each fused operation rounding once (`Dekker`: the products first). Its exact
counterpart is $C = t_s + Sl + d + \iota + (\sigma + \omega)h + S\hat h^3P + (D + \iota)\hat h^2Q$,
and

$$
f_s - H - C = (D + Sh - H - t_s) + S(r^\ast - h - l) + \sigma(r^\ast - h)
+ S(O - r^\ast - \hat h^3P) + D(V - \hat h^2Q) + dV + \sigma(O - r^\ast)
+ (\iota_e - \iota)(1 + V) + \iota(V - \hat h^2Q) + (\omega_eO - \omega h).
$$

**$k = 0$.** $S = 1$, $D = d = \sigma = \iota = \omega = l = 0$, so $H = a$,
$t_s = Y = Z = 0$, $c = \operatorname{RN}(\hat t\operatorname{RN}(a\hat P))$,
and $f_s = \sinh a \ge a$. The relative error before the last rounding is at
most $(n_o + 1)1.0001u\rho^2 \cdot 0.1666668 + 2^{-68.02} + 1.0001u\rho^2/2 + 3u \cdot 2^{-52}$
(`n_o` below; the last two terms for `LOW = true`). For a tiny $a$, a
product that underflows has absolute error below $2^{-1074}$ and also below
its exact value $\le a^3$, so below $2^{-700}a$.

**$k \ge 1$.** The weights over the cell at $x = k\varepsilon$,

$$
\frac{S}{|f_s|} \le W_S(k) = \frac{(1 + 2u)\cosh x}{\sinh(x - \rho)}, \qquad
\frac{D}{|f_s|} \le W_D(k) = \frac{\sinh x + 2u\cosh x}{\sinh(x - \rho)},
$$

decrease with $k$ (`sinh.py`): $W_S = W_S(1) \le 369.335$ and
$W_D = W_D(1) \le 2.0000073$. The reduction terms grow with $k$, and
$\kappa_S = \max_k kW_S(k) \le 792870$ and $\kappa_D = \max_k kW_D(k) \le 264290$
over $1 \le k < 2^{18}$ (directly to $k = 64$, by $W(64)$ beyond). So
$S|l|/|f_s| \le L_S = \kappa_S\lambda$ (`LOW = true`: plus
$2^{-52}(1 + u)(\kappa_S\varepsilon + W_S\rho)$), the reduction error is
$S|h + l - r^\ast|/|f_s| \le R_S = \kappa_S(2.01u\lambda + \zeta)$
(`LOW = true`: plus $u(1 + u)L_S$), and
$S|h|/|f_s| \le W_{Sh} = W_S\rho + L_S + R_S$. With $\alpha = 1.0001u\rho$
(`LOW = true`: $2.01u\rho$) for $u|\hat h|$ and $s = |L_3| + \zeta$, the terms
of $f_s - H - C$ and the roundings of $c$ are, relative to $|f_s|$:

| Term | Bound |
|---|---|
| `two_mul_add` | $u^2(1.001 + W_{Sh})$ |
| reduction, $S(r^\ast - h - l)$ and $\sigma(r^\ast - h)$ | $R_S + u(L_S + R_S)$ |
| odd series, $S(O - r^\ast - \hat h^3P)$ | $W_S(1.0001\tfrac{\rho^2}{2}\alpha + 2^{-68.02}\rho) + 1.0001\kappa_S\tfrac{\rho^2}{2}s$ |
| even series, $D(V - \hat h^2Q)$ | $W_D(1.0001\rho\alpha + 2^{-68.02}\rho) + 1.0001\kappa_D\rho s$ |
| omitted $dV$ and $\sigma(O - r^\ast)$ | $1.0001u(W_D\rho^2/2 + W_S\rho^3/6)$ |
| table words, $\iota$, $\iota V$, and $\omega h$ against $\omega_eO$ | $3.03u^2W_S(1 + 1.0001\rho + 1.0001\rho^2/2) + 1.01u\bigl(W_S(1.0001\rho\alpha + 2^{-68.02}\rho) + 1.0001\kappa_S\rho s + 1.0001W_S\rho^3/6 + L_S + R_S\bigr)$ |
| evaluation of $\hat tX$ | $1.0001u(n_oO_S + n_eE_S)$ |
| roundings of $\sigma + \omega$ and $d + \iota$ | $u^2(2.01W_{Sh} + W_D + 1.01W_S)$ (`Dekker`: twice) |
| roundings of $Y$, $\hat tX + Y$, $Z$, and $c$ | $u(M_Y + (M_X + M_Y) + M_Z + (M_X + M_Y + M_Z))$ (`Dekker`: $uL_S$ more) |

Here $O_S = W_S\rho^3 \cdot 0.1666668$ and $E_S = (W_D + 1.01uW_S)\rho^2 \cdot 0.50001$
bound $S|\hat h^3P|$ and $(D + |\iota|)\hat h^2Q$; $\hat tX$ carries $n_o = 4$
roundings on its odd part ($\hat t$, $S\hat h$, $\hat P$, $X$) and $n_e = 5$ on
its even part ($\hat t$, $D + \iota$, $\hat Q$, the product, $X$), `Dekker`
$n_o = n_e = 6$ (the products $\operatorname{RN}(S\hat h)\hat P$ and $\hat tX$).
The magnitudes are $M_X = (O_S + E_S)(1 + 7u)$,
$M_Y = u(W_D + 1.01W_S + 2.01W_{Sh})$, and
$M_Z = (1 + u)L_S + u(1 + u)(1.001 + W_{Sh})$, with $|H| \le 1.001|f_s|$.
`sinh.py` sums the rows: $\delta_s \le 0.000118700u$ (`Fma`) and
$0.000128556u$ (`Dekker`), for `LOW = true` $0.000137291u$ and
$0.000147147u$. The low word is below $8.633 \cdot 10^{-6}$ of $|f_s|$ and of
$|H|$.

## Binary64 cosine

$(H', t_c) =$ `two_mul_add`$(D, h, S)$: $D|h| \le \rho S$, so $S - H'$ is
exact by Sterbenz's lemma. The low word is

$$
c' = \operatorname{RN}\bigl(\operatorname{RN}(\hat tX' + Y') + Z'\bigr), \qquad
X' = \operatorname{RN}\bigl(\operatorname{RN}(D\hat h)\hat P + \operatorname{RN}(\operatorname{RN}(S + \omega)\hat Q)\bigr),
$$

$$
Y' = \operatorname{RN}\bigl(\operatorname{RN}(d + \iota)h + \operatorname{RN}(\sigma + \omega)\bigr), \qquad
Z' = \operatorname{RN}(Dl + t_c),
$$

against the expansion of $f_c$ with $S$ and $D$, $\sigma$ and $d$, $\omega$
and $\iota$ exchanged; it omits $\sigma V$ and $d(O - h)$. Over every cell
$f_c \ge 2^{-m}\cosh(k\varepsilon - \rho)$, so $S/f_c$ and $D/f_c$ are at most
$Y = (1 + 2u)e^{\rho} \le 1.0027113$ for every $k$, also $k = 0$; with
$\kappa_Y = 2^{18}Y$, $L_Y = \kappa_Y\lambda$ and $R_Y = \kappa_Y(2.01u\lambda + \zeta)$
(`LOW = true` as for the sine), and $Y_h = Y\rho + L_Y + R_Y$ for $D|h|/f_c$,
the rows relative to $f_c$ are:

| Term | Bound |
|---|---|
| `two_mul_add` | $u^2(1.001 + Y_h)$ |
| reduction, $D(r^\ast - h - l)$ | $R_Y$ |
| odd series, $D(O - r^\ast - \hat h^3P)$ | $Y(1.0001\tfrac{\rho^2}{2}\alpha + 2^{-68.02}\rho) + 1.0001\kappa_Y\tfrac{\rho^2}{2}s$ |
| even series, $S(V - \hat h^2Q)$ | $Y(1.0001\rho\alpha + 2^{-68.02}\rho) + 1.0001\kappa_Y\rho s$ |
| omitted $\sigma V$ and $d(O - h)$ | $1.0001uY\rho^2/2 + u(1.0001Y\rho^3/6 + L_Y + R_Y)$ |
| table words, $\omega$, $\omega V$, and $\iota h$ against $\iota_eO$ | $3.03u^2Y(1 + 1.0001\rho + 1.0001\rho^2/2) + 1.01u\bigl(Y(1.0001\rho\alpha + 2^{-68.02}\rho) + 1.0001\kappa_Y\rho s + 1.0001Y\rho^3/6 + L_Y + R_Y\bigr)$ |
| evaluation of $\hat tX'$ | $1.0001u(n_oO_C + n_eE_C)$ |
| roundings of $\sigma + \omega$ and $d + \iota$ | $2.01u^2(Y + Y_h)$ (`Dekker`: twice) |
| roundings of $Y'$, $\hat tX' + Y'$, $Z'$, and $c'$ | $u(M_Y' + (M_X' + M_Y') + M_Z' + (M_X' + M_Y' + M_Z'))$ (`Dekker`: $uL_Y$ more) |

with $O_C = Y\rho^3 \cdot 0.1666668$, $E_C = Y(1 + 1.01u)\rho^2 \cdot 0.50001$,
the counts of the sine, $M_X' = (O_C + E_C)(1 + 7u)$, $M_Y' = 2.01u(Y + Y_h)$,
and $M_Z' = (1 + u)L_Y + u(1 + u)(1.001 + Y_h)$. `sinh.py` gives
$\delta_c \le 3.82927 \cdot 10^{-5}u$ (`Fma`) and $4.20018 \cdot 10^{-5}u$
(`Dekker`), for `LOW = true` $4.57538 \cdot 10^{-5}u$ and
$4.94629 \cdot 10^{-5}u$. The low word is below $3.705 \cdot 10^{-6}$ of $f_c$
and of $H'$.

## Binary64 results

$|z - f| \le \delta|f| < \delta 2^{53}\operatorname{ulp}(f)$ for the value $z$
before the last rounding, so by the binade argument of `quotient.md`:

- `sinh` and `cosh` return $\operatorname{RN}(c\sigma_m + H\sigma_m)$ with
  $\sigma_m = 2^m$ (with the sign of $x$ for `sinh`): the products are exact
  for $m \le 1021$, so this is $\sigma_m\operatorname{RN}(H + c)$, within
  $0.5 + 2^{53}\delta_s \le 0.5 + 2^{-12.9}$ and
  $0.5 + 2^{53}\delta_c \le 0.5 + 2^{-14.5}$ ULP.

### Quotients (`tanh`, `coth`, `sech`, `csch`)

Each quotient divides $N$ by the denominator pair $H + c$, whose low word is
below $\gamma$ of its high word ($\gamma_s = 8.633 \cdot 10^{-6}$,
$\gamma_c = 3.705 \cdot 10^{-6}$). Here $N$ is either $1$ or the other pair
renormalized by `Fast2Sum` into $N_h + N_l$ with $|N_l| \le u|N_h|$. The kernel
forms $i_{0} = \operatorname{RN}(1/H)$ and
$i = \operatorname{RN}(i_{0}\operatorname{RN}(1 - ci_{0}))$, and runs the
division step of `quotient.md` with $i$: $q_{0} = \operatorname{RN}(N_h i)$,
exact $q_{0}H = P_h + P_l$,
$\hat R = \operatorname{RN}(\operatorname{RN}((N_h - P_h) - P_l) + \operatorname{RN}(N_l - \operatorname{RN}(q_{0}c)))$
(`Fma` uses $\operatorname{RN}(N_l - q_{0}c)$), and $z = q_{0} + \hat R i$.

With $c = \gamma'H$ ($|\gamma'| \le \gamma$), $i(H + c)$ equals
$(1 + \delta_{1})(1 + \delta_{2})(1 + \delta_{3})\bigl(1 - \gamma'^2(1 + \delta_{1})(1 + \delta_{4}) - \gamma'(\delta_{1} + \delta_{4} + \delta_{1}\delta_{4})\bigr)$
($|\delta_{j}| \le u$, $\delta_{4} = 0$ for `Fma`), within
$\varepsilon_i = (1 + u)^3(1 + \gamma^2 + \gamma(1 + \gamma)(2u + u^2)) - 1$ of $1$.
Thus $q_{0}H$ lies within relative $m_{1} = (1 + \varepsilon_i)(1 + u)/(1 - \gamma) - 1 < 1/2$
of $N_h$, so $N_h - P_h$ is exact (Sterbenz),
$|q_{0}c| \le m_{2}|N_h|$ with $m_{2} = (1 + \varepsilon_i)(1 + u)\gamma/(1 - \gamma)$,
and $R^\ast = N - q_{0}(H + c)$ satisfies $|R^\ast| \le m_R|N_h|$
($m_R = \varepsilon_i + 2u + u\varepsilon_i$). The at most four roundings of
$\hat R$ give $|\hat R - R^\ast| \le m_E|N_h|$ with
$m_E = (1 + u)\bigl(m_{3} + u(m_R + m_{3})\bigr)$ and
$m_{3} = u(1 + u)(m_{1} + 2m_{2} + u + um_{2})$. Then

$$
z - \frac{N}{H + c} = R^\ast\Bigl(i - \frac{1}{H + c}\Bigr) + (\hat R - R^\ast)i
$$

is at most $(m_R\varepsilon_i + m_E(1 + \varepsilon_i))(1 + u)|N/(H + c)|$
(`Dekker` adds $u(m_R + m_E)(1 + \varepsilon_i)$ for rounding $\hat R i$), giving
$\delta_q \le 1.281 \cdot 10^{-5}u$ dividing by the cosine and
$7.594 \cdot 10^{-5}u$ by the sine (`sinh.py`). With $N = f_N(1 + \delta_N)$
and $H + c = f_D(1 + \delta_D)$, the quotient lies within
$(1 + \delta_N)(1 + \delta_q)/(1 - \delta_D) - 1$ of $f_N/f_D$: `tanh` within
$0.5 + 2^{-12.41}$, `coth` $0.5 + 2^{-11.98}$, `sech` $0.5 + 2^{-14.15}$, and
`csch` $0.5 + 2^{-12.25}$ ULP (`Dekker`; `Fma` less). Hypothesis (R) holds: the
high words lie in $[2^{-501}, 2]$ (the sine is at least $a \ge 2^{-500}$ scaled,
the cosine at least $0.37$), so the quotients lie in $[2^{-502}, 2^{502}]$, and
an underflowing low word errs by less than $2^{-1074}$, below $2^{-570}$ of its
high word. `sech` and `csch` multiply by $2^{-m}$ exactly since their results
exceed $2^{-1021}$ for $a < 708$.

**Cold path.** For $708 \le a \le 750$ the cold path (`ExtremeHyperbolic`,
`Fma` or `Dekker`) evaluates the same pairs at $\min(a, 750)$, rounds $H + c$
(`sinh`, `cosh`) or divides by
`Multiplier::quotient` (both words renormalized; within
$\delta_N + \delta_D + 3\delta^2 + 50u^2$, `sine.md`, Quotients), and scales by
$2^{\pm m}$ with `Binary::scale`, which rounds once. A normal result keeps the
bound; `sinh` and `cosh` overflow exactly when the exact values do (the margin
above), and above 711 they overflow. For a subnormal `sech` or `csch` result
the quotient $q < 2$ and $m \ge 1021$, so $\operatorname{ulp}(q)2^{-m}$ is at
most half a subnormal ulp, and the second rounding gives at most
$0.5 + \tfrac12(0.5 + 2^{53}(\delta + 50u^2))$ subnormal ulps: $0.75 + 2^{-13}$
(`csch`) and $0.75 + 2^{-15}$ (`sech`). Above 746, $2e^{-a} < 2^{-1075}$ and
both round to $+0$, as $2e^{-750}$ does.

## Binary32

The operand is widened and the reduction is that of the binary32 exponential
(`exp.md`): $\varepsilon = \ln 2/32$, $r = \operatorname{RN}(a - kL)$ with
$L = \operatorname{RN}(\varepsilon)$, $|L - \varepsilon| = \lambda \le 2^{-60.25}$,
$|r^\ast| \le \rho = (1 + 2^{-30})\ln 2/64$, $0 \le k \le 5909$, and

$$
|r - r^\ast| \le \delta_r = u\rho + 1.0001k\lambda + \kappa uk\varepsilon(1 + 2^{-50}),
$$

where $\kappa = 1$ for `Dekker`, which rounds $kL$, and $\kappa = 0$ for `Fma`.

$A = 2^{m-1}T_h(4j)$ and $B = 2^{m'-1}T_h(4j')$ for $k = 32m + j$,
$-k = 32m' + j'$, with $|T_h/T - 1| \le u$ and no remainder. The kernel forms
$D = \operatorname{RN}(A - B)$, $S = \operatorname{RN}(A + B)$, the odd part
$\hat O = \operatorname{RN}(\operatorname{RN}(r\hat t)\hat P + r)$ and the even
part $\hat V = \operatorname{RN}(\hat t\hat Q)$ of the degree-3 binary32
polynomial of `exp.md` ($|E(r)| \le 2^{-46.05}|r|$), and

$$
\sinh a \approx \operatorname{RN}(S\hat O + \operatorname{RN}(D\hat V + D)), \qquad
\cosh a \approx \operatorname{RN}(D\hat O + \operatorname{RN}(S\hat V + S)),
$$

then divides in binary64 for the quotients and rounds once to binary32. Every
binary64 value is normal for $a < 128$ ($A, B \in [2^{-186}, 2^{184}]$).

For $k = 0$: $r = a$, $S = 1$, $D = 0$, $A = B = 1/2$ exactly; the sine errs by
at most $2^{-46.05} + 0.6667u\rho^2 + 2.0002u(1 + \rho^2/6) + 1.0001u$ and the
cosine by less. For $k \ge 1$, at $x = k\varepsilon$, with
$X_S = (1 + 2u)\cosh x/\sinh(x - \rho)$, $X_D = (\sinh x + 2u\cosh x)/\sinh(x - \rho)$,
the sine errs relatively by at most

| Term | Bound |
|---|---|
| table, $(A\tau_A \mp B\tau_B)$ | $X_S u(1 + u)e^{\rho}$ |
| rounding of $D$ | $X_D u(1 + u)\cosh\rho$ |
| rounding of $S$ | $X_S u\rho(1 + \rho^2/6)$ |
| reduction | $\delta_r(X_S\cosh\rho + X_D\sinh\rho)$ |
| polynomial | $2^{-46.05}\rho(X_S + X_D)$ |
| odd part, its rounding (`Dekker`: and $S\hat O$) | $X_S(0.6667u\rho^3 + 1.0001u\rho(1 + \rho^2/6)(1 + \kappa))$ |
| even part | $1.50006uX_D\rho^2$ |
| inner sum (`Dekker`: and $D\hat V$) | $uX_D(1 + (1 + \kappa)\rho^2/2)$ |
| outer sum | $1.0001u$ |

and the cosine by the same rows with $Y_S = (1 + 2u)\cosh x/\cosh(x - \rho)$
and $Y_D = (\sinh x + 2u\cosh x)/\cosh(x - \rho)$ in place of $X_S$, $X_D$, and
the two exchanged where $S$ and $D$ exchange. `sinh.py` evaluates the
rows for every $k$ and both multipliers: $\delta_s \le 2^{-45.14}$,
$\delta_c \le 2^{-45.53}$, and for one binary64 division more,
$\delta_s + \delta_c + 1.0001u \le 2^{-44.52}$ (`tanh`, `coth`),
$\delta_c + 1.0001u \le 2^{-45.52}$ (`sech`), $\delta_s + 1.0001u \le 2^{-45.14}$
(`csch`).

Narrowing a binary64 value within relative $\delta$ of the exact result gives
at most $0.5 + 2^{24}\delta$ binary32 ULP, also for subnormal binary32 results
(`product.md`): $0.5 + 2^{-21.14}$ for `sinh` and `csch`, $0.5 + 2^{-21.52}$ for
`cosh` and `sech`, and $0.5 + 2^{-20.52}$ for `tanh` and `coth`. For
$a \ge 128$ the kernel returns the limits: $\sinh$, $\cosh$ exceed $\Omega$,
$2e^{-128} < 2^{-183}$ rounds to zero, and $\tanh 128$ rounds to 1.
