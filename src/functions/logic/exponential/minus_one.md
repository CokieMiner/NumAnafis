# Complex exponential minus one

For $z = a + ib$, $e^z - 1 = \operatorname{Re} + i\operatorname{Im}$ with

$$
\operatorname{Re} = (e^a - 1)\cos b - V, \qquad V = 2\sin^2(b/2) = 1 - \cos b,
\qquad \operatorname{Im} = e^a\sin b .
$$

The real part vanishes on the curve $e^a\cos b = 1$, which passes through
$z = 0$ (there $a \approx b^2/2$), so its error is bounded against the
magnitude of its two terms,

$$
S = \lvert(e^a - 1)\cos b\rvert + V \ge \lvert\operatorname{Re}\rvert ,
$$

and no bound relative to $\operatorname{Re}$ alone holds near the curve.
Errors are in ulps of the exact value per component (`multiplier.md`
notation, $u = 2^{-53}$), for both multipliers; ULP(S) is the ulp of $S$ in
the format. `minus_one.py` certifies the error sums below.

| Component | binary64 | binary32 |
|---|---|---|
| real part | $\le 0.5$ ULP $+ 2^{-4}$ ULP(S) | $\le 0.5$ ULP $+ 2^{-19}$ ULP(S) |
| imaginary part | $\le 0.5 + 2^{-5}$ ULP; subnormal $\le 0.75 + 2^{-6}$ | $\le 0.5 + 2^{-20}$ ULP |

Where the two terms have the same sign ($a \le 0 \le \cos b$ or
$\cos b \le 0 \le a$), $S = \lvert\operatorname{Re}\rvert$ and the real part is within
$0.5 + 2^{-4}$ ULP. For $a < 0$ and $\cos b < 0$,
$\lvert\operatorname{Re}\rvert \ge 1$ and $S \le 3\lvert\operatorname{Re}\rvert$, so it is
within $0.5 + 2^{-2.8}$ ULP (binary64, by the rounding lemma below with
$4.5\eta/u \le 0.1353$). Only $a > 0$ with $\cos b > 0$ cancels.

## Special values

$e^z - 1$ takes the special values of $e^z$ (`complex.md`, C11 Annex G
G.6.3.1) with one subtracted from the real part, and the real `exp_m1`
(`exp.md`) on the real axis:

- $b = \pm 0$: $\operatorname{expm1}(a) \pm i0$, so $\pm 0 \pm i0$ at $a = \pm 0$,
  $+\infty \pm i0$ at $+\infty$, $-1 \pm i0$ at $-\infty$, and
  $\mathrm{NaN} \pm i0$ for a NaN $a$.
- $b$ infinite or NaN: $\mathrm{NaN} + i\mathrm{NaN}$ for finite or NaN $a$,
  $+\infty + i\mathrm{NaN}$ at $a = +\infty$, and $-1 \pm i0$ at $a = -\infty$
  with the sign of $b$.
- $a$ NaN and $b$ finite and nonzero: $\mathrm{NaN} + i\mathrm{NaN}$.
- $a = +\infty$ and $b$ finite and nonzero: infinities with the signs of
  $\cos b$ and $\sin b$; $a = -\infty$: $-1$ and a zero with the sign of
  $\sin b$.
- $e^{\bar z} - 1 = \overline{e^z - 1}$ bit for bit: the sine pair of $-b$ is the
  negated pair of $b$ and the cosine pair is unchanged (`complex.md`), every
  quantity of the real part is even in the sine pair, and the imaginary part
  is odd in it.

## Binary64 factors

For $|a| < 690$ and finite $|b| \ge 2^{-500}$, the kernel reduces $a$ once
(`Power::minus_one`, the binary64 $e^x - 1$ of `exp.md`) and $b$ once
(`Angle::radians` below $2^{18}$, `Angle::large` above).

**$e^a - 1$.** The unevaluated sum $E_h + E_l$ of `exp.md`, before its last
rounding, is within $\delta_E|E|$ of $E = e^a - 1$, $\delta_E \le 0.00822u$
(`Fma`) or $0.01096u$ (`Dekker`). Its low part is at most $\lambda_E|E|$ with
$\lambda_E = 0.0014$: for $k = 0$, $E_l = \operatorname{RN}(h^2\hat q)$ with
$|q| \le 0.5004$ and $|E| \ge |h|(1 - \rho_c/2)$; for $k \ne 0$,
$|E_l| \le 371|E|(0.5004\rho_c^2 + 2.01u)$ plus three error words.

**$e^a$.** The same reduction gives $e^a = s(1 + T^\ast)$, $s = 2^m T_h$, with
$T^\ast = \tau + E^\ast + \tau E^\ast$ as in `exp.md`, and the kernel forms
$t = \operatorname{RN}(h + w)$ with $w = \operatorname{RN}(h^2\hat q + \operatorname{RN}(vh + v))$,
$v = \operatorname{RN}(\tau' + l)$. Since $h + l$ is the reduced operand within
$u^2|h| + 2^{-118}$ (`exp.md`), $h + h^2g(h) + (\tau + l)(1 + h)$ is $T^\ast$
within $u^2 + u\rho_c^2/2 + |\tau|h^2/2$ and the polynomial error
$2^{-68.02}|h|$. With the rounding of $t$ ($u|t|$, $|t| \le 0.0027114$),
$\hat h^2$, $\hat q$, and the product $h^2q$ ($2.002uh^2$), and the inner sum,
$|t - T^\ast| \le \theta$ with $\theta \le 0.0027335u$ (`Fma`) or $0.0027372u$
(`Dekker`, which rounds $h^2\hat q$ first). The reduced operand carries no
rounding, unlike the reduction of $e^x$, whose $\theta$ is $0.0056478u$.

**Sine and cosine.** The unevaluated sums $s_h + s_l$ and $c_h + c_l$ of
$\sin b$ and $\cos b$ are within $\delta_s|f|$ of the value $f$,
$\delta_s \le 0.00535u$ (`Fma`) or $0.00665u$ (`Dekker`), with
$|f_l| \le \mu|f|$, $\mu = 0.000703$, and $|f_h| \le 1.0008|f|$
(`complex.md`). For finite $|b| \ge 2^{-500}$ both are at least $2^{-501}$
in magnitude, and $V \ge 2(b/\pi)^2 \ge 2^{-1002.3}$ for $|b| \le \pi$, and
$V \ge 2^{-124}$ otherwise (the distance $2^{-60.89}$ of `reduction.md`). So
$S \ge 2^{-1002.3}$.

## Binary64 imaginary part

The kernel forms $T_h(1 + t)(s_h + s_l)$ rounded once and scales it by
$2^m$, the evaluation of `complex.md` with the $\theta$ above. `minus_one.py`
gives $\delta \le 0.017687u$ (`Fma`) and $0.025140u$ (`Dekker`), so the
imaginary part is within $0.5 + 2^{-5}$ ULP, and a subnormal one within
$0.75 + 2^{-6}$ subnormal ulps, as for $e^z$.

## Binary64 real part

**First term.** $(P, e) = E_hc_h$ exactly by `two_product`, and

$$
L = \operatorname{RN}\bigl(E_hc_l + \operatorname{RN}(E_l\operatorname{RN}(c_h + c_l) + e)\bigr)
$$

(`Dekker` rounds both products first), so $P + L$ is
$(E_h + E_l)(c_h + c_l)$ up to the roundings, each $u$ times its operand
magnitude: $|L| \le 0.0021|E\cos b|$.

**Second term.** `Angle::sine_cosine_versine` (`half_turns.md`) forms
$V = 1 - \cos b = (1 - C) + S\sin y + C(1 - \cos y)$ directly from the angle
rotation $b = k\pi/64 + y + y_l$ without division or branches:

1. Exact products $(q, q_e) = y^2$, $(p_s, p_{se}) = s_h y$ (shared with $\cos b$),
   and $(p_c, p_{ce}) = c_h(q/2)$, together with exact `TwoSum`s
   $(1 - c_h, e_0) = 1 + (-c_h)$, $(s_1, e_1) = (1 - c_h) + p_s$, and
   $(V_h, e_2) = s_1 + p_c$, keep every term above $10^{-6}$ exact.
2. The low word $V_l$ collects $e_2 + e_1$, $e_0 - c_l(1 - q/2)$, $p_{se} + p_{ce}$,
   the first-order table and reduction tails $s_h y_l + s_l y + c_h(q_e/2 + y y_l)$,
   and the cubic/quartic series tail $q(p_s P(q) - c_h q Q_{\text{tail}}(q))$.
3. For $k \equiv 0 \pmod{128}$ ($s_h = s_l = c_l = 0$, $c_h = 1$), $V_h = q/2$
   and $|V_l| \le (\rho^2/12 + u)V$. For $k \not\equiv 0 \pmod{128}$,
   $V \ge 1 - \cos(\pi/128) > 3.0118\times 10^{-4}$ and the worst cancellation
   at $k \in \lbrace 1, 127\rbrace$ is a factor of $4$, keeping $|V_l| \le 0.0010V$
   and the relative error of $V_h + V_l$ below $0.009u$ for both multipliers.

**Difference.** $(\sigma, \sigma_e) = P - V_h$ by TwoSum, exactly, and the
result is $\operatorname{RN}\bigl(\sigma + \operatorname{RN}(\operatorname{RN}(\sigma_e + L) - V_l)\bigr)$,
whose inner roundings add $u(2u|\sigma| + 2|L|)$ and $u(2u|\sigma| + |V_l|)$.
Let $x$ be the value before the last rounding. Then

$$
|x - \operatorname{Re}| \le \eta_1\lvert(e^a - 1)\cos b\rvert + \eta_2 V \le \eta S ,
$$

with $\eta_1$ the factor errors $\delta_E + \delta_s + \delta_E\delta_s$ and the
roundings of $L$ and of the difference, $\eta_2$ the larger of the two
cases above with the roundings of the difference, and both including the
underflows: at most ten operations fall below $2^{-969}$ (products with
tiny $e^a - 1$, the error word of $s_h^2$), each with an absolute error of at
most $2^{-1075} \le 2^{-72.7}S$. `minus_one.py` gives

| | $\eta_1$ | $\eta_2$ |
|---|---|---|
| `Fma` | $0.022694u$ | $0.006737u$ |
| `Dekker` | $0.028838u$ | $0.009616u$ |

**Rounding.** For any real $x$ and $y$ with $|x - y| = d$,
$|\operatorname{RN}(x) - y| \le \tfrac12\operatorname{ulp}(y) + \tfrac32 d$: if $x$ is not in a
higher binade than $y$, $|\operatorname{RN}(x) - x| \le \tfrac12\operatorname{ulp}(y)$; otherwise
$|y| < 2^{e+1} \le |x|$ for the binade $[2^e, 2^{e+1})$ of $y$, and either
$\operatorname{RN}(x) = \pm 2^{e+1}$, within $d$ of $y$, or
$|x| \ge 2^{e+1} + \operatorname{ulp}(y)$, so $d > \operatorname{ulp}(y)$ and
$|\operatorname{RN}(x) - y| \le \operatorname{ulp}(y) + d < \tfrac12\operatorname{ulp}(y) + \tfrac32 d$.
This holds on the subnormal grid too. With $d \le \eta S$ and
$uS < \operatorname{ulp}(S)$, the real part is within
$0.5$ ULP $+ 1.5\eta/u$ ULP(S) $\le 0.5$ ULP $+ 0.04509$ ULP(S) $< 0.5$ ULP $+ 2^{-4}$ ULP(S).

No component of the fast path overflows: $|(e^a - 1)\cos b| < e^{690} < 2^{996}$,
which also keeps the `Dekker` splittings of $e^a - 1$ finite (`exp.md`).

## Binary64 cold path

- $b = \pm 0$: the real `exp_m1`, within $0.5 + 2^{-6}$ ULP, and the zero $b$.
- $0 < |b| < 2^{-500}$ and $2^{-450} \le |a| < 708$: the real part is
  $E - (1 + E)V$ with $V < 2^{-1001}$, so $E$ within a relative
  $(1 + |E|)V/|E| \le 2^{-551}$; the real `exp_m1` of $a$ is within
  $0.5 + 0.01096 + 2^{-497}$ ULP of it.
- $0 < |b| < 2^{-500}$ and $|a| < 2^{-450}$: the real part differs from
  $a - b^2/2$ by at most $a^2/2 + |E|V + b^4/24 + |a|^3/6 \le 2^{-450.9}S$. The
  kernel rounds $b^2/2 - a$ once, exactly (`Scaled`: the exact square, halved,
  plus $-a$), and negates it, so the real part is within
  $0.5$ ULP $+ 1.5 \cdot 2^{-450.9}S$ by the rounding lemma above. At
  $a = b^2/2$ the rounded difference is zero, and the negation gives $-0$,
  the rounding of the exact value $-b^4/12 + O(b^6)$.
- Every other operand ($|a| \ge 690$, infinite or NaN components) takes
  $e^z$ from `complex.md` and subtracts one from its real part. The
  imaginary part keeps the bound of $e^z$. For $a \ge 690$ and finite nonzero
  $b$, $|e^a\cos b| \ge e^{690}2^{-61.5} > 2^{933}$ (the distance of `reduction.md`),
  so subtracting one changes neither the rounded value nor the bound beyond
  a relative $2^{-931}$: within $0.5 + 0.030793 + 2^{-878}$ ULP. For
  $a \le -690$, $|e^a\cos b| < 2^{-995}$, the exact real part rounds to $-1$,
  and so does the computed one. The special values follow.

Every cold-path bound lies within those of the table. As for $e^z$, the
real part comes arbitrarily close to $\Omega$ for $a \ge 708$, so an infinite
component means an exact value above $(1 - 2^{-52.9})\Omega$, and a finite
one an exact value below $(1 + 2^{-52.9})\Omega$.

## Binary32

For $|a| < 128$ and finite nonzero $b$, the kernel widens both components
and evaluates in binary64:

- $e^a = \operatorname{RN}(s + st)$ and $e^a - 1 = \operatorname{RN}(st + \operatorname{RN}(s - 1))$ from
  one binary32 reduction of `exp.md` with the degree-3 polynomial of
  `exp_m1`: within $2^{-47.5}$ (`Fma`) or $2^{-45.5}$ (`Dekker`, which rounds
  $kL$ and $st$) and $2^{-44.3}$ relative;
- $\sin b$ and $\cos b$ by the binary32 rotation of `sine.md`, each within
  $2^{-45.06}$;
- $V = (1 - C) + S\sin y + C(1 - \cos y)$ via `Angle::sine_cosine_versine_binary32`,
  using both table words of $C$ and `SINE_EVEN[1..3]` for $1 - \cos y$ without
  division, within $2^{-48.5}$ relative;
- the real part $\operatorname{RN}((e^a - 1)\cos b - V)$ in one fused operation
  (`Dekker`: the product first) and the imaginary part
  $\operatorname{RN}(e^a\sin b)$, each narrowed to binary32.

The binary64 real part $x$ satisfies $|x - \operatorname{Re}| \le \eta S + u|x|$ with
$\eta \le 2^{-43.6}$, so by the rounding lemma the binary32 one is within
$0.5$ ULP $+ 1.5(\eta + u)(1 + u)2^{24}$ ULP(S) $\le 0.5$ ULP $+ 2^{-19.04}$ ULP(S).
The binary64 imaginary part is within a relative $2^{-44.28}$, and narrowing
gives $0.5 + 2^{-20.27}$ ULP, also for subnormal binary32 results
(`product.md`). Every binary64 value is normal: $e^a \in [2^{-185}, 2^{185}]$,
$|e^a - 1| \ge 2^{-150}$ for nonzero $a$, $|\sin b|$ and $|\cos b|$ are at least
$2^{-150}$, and $V \ge 2^{-300}$.

Other operands run the binary64 kernel on the widened operand and narrow
its result. A binary64 real part within $0.5$ ULP $+ 2^{-4}$ ULP(S) is within
$2^{-53}|\operatorname{Re}| + 2^{-56}S$ of the exact one, and the narrowed one within
$0.5$ ULP $+ 2^{-28.2}$ ULP(S); the imaginary part narrows as for $e^z$
(`complex.md`). Special values pass through.
