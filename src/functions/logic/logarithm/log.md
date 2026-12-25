# Logarithms

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers. `log.py` generates the tables and
certifies them with the constants, the polynomials, and the error sums used
below.

| Function | binary64 | binary32 |
|---|---|---|
| `ln` | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-19}$ ULP |
| `log2`, `log10` | $\le 0.5 + 2^{-6}$ ULP | $\le 0.5 + 2^{-19}$ ULP |
| `ln_1p` | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-18}$ ULP |
| `log` | $\le 0.5 + 2^{-6}$ ULP | $\le 0.5 + 2^{-18}$ ULP |

## Special values

- `ln`, `log2`, `log10`: NaN gives NaN, $\pm 0$ gives $-\infty$, a negative
  operand (including $-\infty$) gives NaN, and $+\infty$ gives $+\infty$.
  Every positive finite operand has a finite logarithm, and 1 gives $+0$
  (below).
- `ln_1p`: NaN gives NaN, $-1$ gives $-\infty$, $x < -1$ gives NaN, $+\infty$
  gives $+\infty$, and $\pm 0$ gives $\pm 0$.
- `log`: where both operands are positive and finite and the base is not 1,
  the quotient below. Otherwise the result is the IEEE quotient of the two
  natural logarithms, each a special value above or a finite value of the
  correct sign: $\ln x/\ln 1 = \pm\infty$, or NaN at $x = 1$; a finite
  logarithm over an infinite one is a signed zero.

## Reduction

`Reduction` (`log_reduction.rs`, proved in `log_reduction.md`) decomposes a
positive binary64 value $x$ as $x = 2^k z$ with $z \in [z_0, 2z_0)$,
$z_0 = 361/512$, and forms the exact binary64 reduced argument $r = zv - 1$
($\vert r\vert \le \rho_i \le \rho \le 2^{-7.472}$) with $v = 1$ on subinterval
75 only, the split constants $\kappa = \log_b 2 \approx K_h + K_l$,
$\lambda = \log_b(1/v) \approx \lambda_h + \lambda_l$, and
$I = 1/\ln b \approx I_h + I_l$, and the degree-6 binary64 and degree-3
binary32 polynomials $p_b(r) \approx IQ(r)$ for $Q(r) = (\ln(1 + r) - r)/r^2$,
so that $\log_b x = k\kappa + \lambda + I\ln(1 + r)$ exactly.

## Binary64 `ln`, `log2`, `log10`

The kernel forms

- $w = kK_h + \lambda_h$, exact;
- $m = r$ for $b = e$; otherwise the exact product $rI_h = m + \mu$;
- $H = \operatorname{RN}(w + m)$ and $S = (w - H) + m$, exactly $w + m - H$ by
  Fast2Sum: either $w = 0$ (subinterval 75 with $k = 0$) or
  $\vert w\vert \ge \vert m\vert$, which `log.py` checks for every subinterval
  with $k = 0$ ($\vert\lambda_h\vert \ge \rho_i I_h(1 + 4u)$), and which holds
  for $k \ne 0$ since $\vert kK_h\vert - \vert\lambda_h\vert \ge 0.34I$;
- $C = \operatorname{RN}(kK_l + \lambda_l)$ ($C = \lambda_l$ for $b = 2$);
- $L = \operatorname{RN}(S + C)$ for $b = e$, otherwise
  $L = \operatorname{RN}(S + \operatorname{RN}(C + \operatorname{RN}(rI_l + \mu)))$;
- $T = \operatorname{RN}(\hat r^3 \hat B + \operatorname{RN}(c_0\hat r^2 + L))$
  with $\hat r^2 = \operatorname{RN}(r^2)$,
  $\hat r^3 = \operatorname{RN}(r\hat r^2)$, and $\hat B$ the Estrin value of
  $B$;

and returns $\operatorname{RN}(H + T)$. `Dekker` rounds the product of every
fused operation first, except $c_0\hat r^2$ for $b = e$, which is exact. Three
rounded quantities of magnitude $r^2/2$ enter $T$: $\hat r^2$ and the two sums
(`Dekker`, $b \ne e$: also the product $c_0\hat r^2$). The value before the
last rounding, $V = H + T$,
differs from

$$
V^\ast = w + kK_l + \lambda_l + r(I_h + I_l) + r^2 p_b(r)
$$

only by the roundings in $T$, and

$$
\log_b x - V^\ast = k(\kappa - K_h - K_l) + (\lambda - \lambda_h - \lambda_l)
+ r(I - I_h - I_l) + r^2\bigl(IQ(r) - p_b(r)\bigr).
$$

**Rounding errors.** `log.py` follows each operation with a bound $M$ on the
magnitude of its exact counterpart and a bound $E$ on the distance from it:
a product or sum of bounded operands propagates $E$ to first and second order,
and each rounding adds $u(M + E)$ (`Dekker`: once for the product and once for
the sum). With $\vert r\vert \le t$ this bounds $\vert V - V^\ast\vert$, and the
four terms above add $\vert k\vert 2^{-101.4}$, the table error, $t$ times the
error of $I_h + I_l$, and $t^2$ times the polynomial error.

**Cases.** The relative error $\delta$ is that sum over a lower bound of
$\vert\log_b x\vert$:

- $k = 0$, $v \ne 1$: $z$ lies in $[a, b)$ away from 1, so
  $\vert\log_b x\vert \ge I\min(\vert\ln a\vert, \vert\ln b\vert)$; the sum uses
  $t = \rho_i$ and the table values of the subinterval.
- $k = 0$, $v = 1$ (subinterval 75): here $w = C = 0$ and $S = 0$, so every term of the sum is a
  polynomial in $t$ with nonnegative coefficients and no constant term (the
  term $rI_l + \mu$ is below $3u^2 It$). Its quotient by $t$ increases with
  $t$, and $\vert\ln(1 + r)\vert \ge \vert r\vert(1 - \vert r\vert/2)$, so
  $\delta \le E(\rho_i)/(I\rho_i(1 - \rho_i/2))$.
- $k \ne 0$: $\vert\log_b x\vert \ge I(\vert k\vert\ln 2 - 0.3494)$, since
  $\vert\ln z\vert \le 0.3494$; the sum uses $t = \rho$ and the largest table
  values. It is affine in $\vert k\vert$, so its ratio to the lower bound is
  monotone in $\vert k\vert$ and is largest at $\vert k\vert = 1$ or
  $\vert k\vert = 1074$.

| | $b = e$ | $b = 2$ | $b = 10$ |
|---|---|---|---|
| `Fma` | $\delta \le 0.006015u$ | $\delta \le 0.006271u$ | $\delta \le 0.006469u$ |
| `Dekker` | $\delta \le 0.006020u$ | $\delta \le 0.008264u$ | $\delta \le 0.008462u$ |

By the binade argument of `quotient.md` the result is within
$0.5 + 2^{53}\delta$ ULP: $0.5 + 2^{-7}$ for $b = e$ and $0.5 + 2^{-6}$ for
$b = 2, 10$. Every intermediate value is zero or
normal ($r$ is zero or at least $2^{-60}$), so (R) holds; logarithms are
at most $745$ in magnitude, so nothing overflows.

**Exact results.** At $x = 1$ every term is $+0$, and the result is $+0$. At
$x = 2^k$, `log2` forms $w = k$ and $r = 0$ and returns $k$. More generally,
$\delta$ is below $2^{-58}$, so a logarithm that is a binary64 value is
returned exactly.

## Binary64 `ln_1p`

For $\vert x\vert < 2^{-9}$ the kernel returns
$\operatorname{RN}(\hat x^2 \hat p + x)$ with
$\hat p = \operatorname{RN}(x\hat B + c_0)$, the natural polynomial at $x$.
This keeps $\pm 0$ and returns $x$ for subnormal $x$ (the square underflows
with absolute error $2^{-1075}$, negligible against $\vert x\vert$). The error
before the last rounding has no constant term, and
$\vert\ln(1 + x)\vert \ge \vert x\vert(1 - \vert x\vert/2)$, so as above
$\delta$ is largest at $\vert x\vert = 2^{-9}$.

Otherwise, for $-1 < x < 2^{1021}$, TwoSum gives $1 + x = s + t$ exactly with
$s \ge 2^{-53}$ normal, and $s$ is reduced as above: $s = 2^k z$,
$r = zv - 1$. Then

$$
\ln(1 + x) = \ln s + \ln\Bigl(1 + \frac{\ell}{1 + r}\Bigr), \qquad \ell = t\thinspace 2^{-k} v,
$$

with $\vert t\thinspace 2^{-k}\vert \le \operatorname{ulp}(z)/2 \le 2^{-53}$ (the scale
$2^{-k}$ is a normal power of two for $-53 \le k \le 1021$, and
$t\thinspace 2^{-k}$ is zero or at least $2^{-114}$). The kernel forms
$\hat\ell = \operatorname{RN}(t\thinspace 2^{-k} v)$ and adds
$\operatorname{RN}(\hat\ell\thinspace \operatorname{RN}(r^2 - r) + \hat\ell)$ to $L$,
so that it enters $T$ in the same two sums. The truncation of
$\ln(1 + \ell/(1 + r)) = \ell(1 - r + r^2) + \ldots$ is at most
$\vert\ell\vert t^3/(1 - t) + \ell^2/(2(1 - t)^2(1 - \vert\ell\vert/(1 - t)))$.
The lower bounds are as for `ln` less $2^{-52}$, except on subinterval 75,
where $\vert x\vert \ge 2^{-9}$ gives $\vert r\vert = \vert s - 1\vert \ge 2^{-9}$:
`log.py` splits $\vert r\vert \in [2^{-9}, \rho_i]$ into 64 cells and divides the
sum at the top of each cell by $\vert r\vert(1 - \vert r\vert/2) - 2^{-52}$ at
its bottom. The result: $\delta \le 0.006030u$ (`Fma`), $0.006036u$
(`Dekker`), within $0.5 + 2^{-7}$ ULP.

For $x \ge 2^{1021}$, $\ln(1 + x) = \ln x + \ln(1 + 1/x)$ with
$1/x \le 2^{-1021}$, and the kernel returns `ln` of $x$; the added relative
error is below $2^{-1030}$.

## Binary64 `log`

For positive normal operands and $b \ne 1$, both natural logarithms are formed
as $(H, T)$ above, with relative errors $\delta_x, \delta_b \le \delta_e$ and
$\vert T\vert \le \vert H\vert$ (`log.py` checks it for every case; both are
zero at 1). `Multiplier::quotient` renormalizes each pair by Fast2Sum, which
is exact, and divides the double words. By the division step of
`quotient.md`, the value $z$ before its last rounding satisfies
$\vert z - Q'\vert \le 41u^2\vert N_h/D_h\vert$ (`Dekker` $48.5u^2$) with
$Q' = Q(1 + \delta_x)/(1 + \delta_b)$, so its relative error is at most
$2\delta_e + 4\delta_e^2 + 48.5u^2$: $0.012029u$ (`Fma`), $0.012039u$
(`Dekker`), within $0.5 + 2^{-6}$ ULP. Quotients lie in
$[2^{-63}, 2^{63}]$, so (R) holds. Subnormal operands take the same steps
via `ExtremeLog` (`Fma` or `Dekker`).

## Binary32

The operand is widened to binary64, where every positive finite binary32
value is normal ($\vert k\vert \le 149$), and reduced as above with the exact
$r$. The kernel forms

$$
\operatorname{RN}\bigl(\operatorname{RN}(kK + \lambda_h)
+ \operatorname{RN}(\hat r^2 \hat p + \operatorname{RN}(rI_h + \lambda_l))\bigr)
$$

with $K = \operatorname{RN}(\log_b 2)$ ($K = 1$ for $b = 2$, so $kK + \lambda_h$
is exact) and $I_h = 1$ for $b = e$, and rounds it to binary32. The same
bounds and cases as for binary64 (with $\vert k\vert \le 150$, the error of
$K$ at most $u\kappa$, and that of $I_h$ at most $uI$) give a relative error of
the binary64 value at most $2^{-43.06}$.

Binary64 is used because the reduction and the logarithms of $1/v$ come from
the binary64 tables: a binary32 evaluation would need two-word arithmetic for
the same bound.

- `ln_1p`: for $\vert x\vert < 2^{-9}$ the polynomial at $x$; otherwise
  $s = \operatorname{RN}(1 + x)$ in binary64, with
  $\vert\ln s - \ln(1 + x)\vert \le 1.01u$ against
  $\vert\ln(1 + x)\vert \ge \ln(1 + 2^{-9})$: at most $2^{-42.45}$.
- `log`: the binary64 quotient of the two binary64 natural logarithms,
  relative error at most $2\delta + 4\delta^2 + u \le 2^{-42.06}$.

Narrowing a binary64 value within relative $\delta$ of the exact result gives at
most $0.5 + 2^{24}\delta$ binary32 ULP, also for subnormal binary32 results
(`product.md`): $0.5 + 2^{-19.06}$, $0.5 + 2^{-18.45}$, and $0.5 + 2^{-18.06}$.
