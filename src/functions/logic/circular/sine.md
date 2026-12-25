# Circular functions

Errors are in ulps of the exact value (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers. `reduction.md` gives the reduced angle,
and `sine.py` certifies the table, the polynomials, and the weights below.

| Function | binary64 | binary32 |
|---|---|---|
| `sin`, `cos`, `sin_cos` | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-21}$ ULP |
| `tan`, `cot` | $\le 0.5 + 2^{-6}$ ULP | $\le 0.5 + 2^{-20}$ ULP |
| `sec`, `csc` | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-21}$ ULP |
| `sinc` | $\le 0.5 + 2^{-7}$ ULP; subnormal results $\le 0.75 + 2^{-8}$ | $\le 0.5 + 2^{-21}$ ULP |
| `sin_pi`, `cos_pi` | $\le 0.5 + 2^{-7}$ ULP; subnormal results $\le 0.75 + 2^{-52}$ | $\le 0.5 + 2^{-21}$ ULP |

Subnormal bounds are in ulps of the subnormal grid. `sin_cos` returns the
values of `sin` and `cos`, formed by the same operations.

## Special values

- NaN and infinite operands give NaN, except $\operatorname{sinc}(\pm\infty) = +0$.
- Binary64 $|x| < 2^{-500}$, including $\pm 0$: `sin` and `tan` return $x$,
  `cos`, `sec`, and `sinc` return 1, `cot` and `csc` return
  $\operatorname{RN}(1/x)$ ($\pm\infty$ at $\pm 0$). The neglected terms are
  below $2^{-1000}$ relative ($|\sin x - x| \le |x|^3/6$,
  $1 - \cos x \le x^2/2$, $|\tan x - x| \le |x|^3/2$,
  $|1/x - \cot x| \le |x|/2$, $|\csc x - 1/x| \le |x|/2$), so each result is
  within $0.5 + 2^{-940}$ ULP. Where $1/x$ overflows, $\cot x$ and $\csc x$
  exceed the overflow threshold too: $1/x = 2^{1074}/m$ for $x = m 2^{-1074}$
  stays at least $2^{-51}$ relative away from the threshold when finite.
- Binary32 $\pm 0$ gives the same values.
- `sin_pi` of an integer is $+0$ for positive and $-0$ for negative operands;
  `cos_pi` of a half-integer is $+0$; both are exact at the other multiples
  of $1/2$. Binary64 $|x| \ge 2^{53}$ and binary32 $|x| \ge 2^{24}$ are even
  integers: `sin_pi` returns $\pm 0$ with the sign of $x$, `cos_pi` returns 1.
- Every other result is nonzero with the sign of the exact value, since each
  relative error below is less than 1 and the exact value is nonzero:
  $|\sin x| \ge |x|(1 - x^2/6)$ for $k = 0$, and otherwise
  $|y^\ast| \ge 2^{-65.89}$ (`reduction.md`).

## Binary64 reconstruction

The table index is $j = k$ for the sine and $j = k + 32$ for the cosine
(modulo 128); then $f = \sin(j\pi/64 + y^\ast) = S\cos y^\ast + C\sin y^\ast$ with
$S = \sin(j\pi/64)$, $C = \cos(j\pi/64)$. `SINE_TABLE` holds the nearest double
words $S_h + S_l$ and $C_h + C_l$ (`sine.py`): $|S_l| \le u|S_h|$, and the
relative error is at most $\eta_T = 2^{-107.63}$; entries with
$j \equiv 0 \pmod{32}$ are exactly $0, \pm 1$. The reduced angle has
$|y_h| \le \rho = (1 + 2^{-27})\pi/128$ and $|y_l| \le \lambda|y^\ast| + 2^{-65.4}$,
with $\lambda = 1.02u$ (radians), $u$ (Payne–Hanek), and $1.54u$ (half turns).

The kernel forms, with $t = y_h^2$:

1. $\hat t = \operatorname{RN}(y_h^2)$, and Horner's values $\hat P$, $\hat Q$ of
   `SINE_ODD` and `SINE_EVEN` at $\hat t$;
2. the exact product $(p, e) = C_h y_h$, and $\text{Fast2Sum}(S_h, p) = (s, \sigma)$,
   exact because $|S_h| \ge \sin(\pi/64)(1-u) > |p|$ or $S_h = 0$;
3. $\ell = \operatorname{RN}(\operatorname{RN}(\sigma + e) + \operatorname{RN}(S_l + \operatorname{RN}(C_h y_l + \operatorname{RN}(C_l y_h))))$;
4. $m_1 = \operatorname{RN}(p\hat P)$, $m_2 = \operatorname{RN}(S_h\hat Q + m_1)$,
   $c = \operatorname{RN}(\hat t m_2 + \ell)$ (`Dekker` rounds $S_h\hat Q$ and
   $\hat t m_2$ first);
5. $z = s + c$, returned as $\operatorname{RN}(z)$ or, for quotients, as the
   exact pair $\text{Fast2Sum}(s, c)$ ($|c| < |s|$ below).

Then $z = S_h + S_l + C_h(y_h + y_l) + C_l y_h + \hat t m_2 + \epsilon$, where
$\epsilon$ collects the roundings of steps 3 and 4. Against
$f = S + Cy^\ast + S(\cos y^\ast - 1) + C(\sin y^\ast - y^\ast)$, the error
$z - f$ consists of:

- the table, at most $\eta_T(|S| + |C||y|)$;
- the reduction, $|C|\thinspace|y_h + y_l - y^\ast|$, and the term $-C_l y_l$;
- the series at $y_h$ instead of $y^\ast$: at most
  $|y_l - (y_h + y_l - y^\ast)|(|S||y| + |C|y^2/2)$;
- the dropped low words $S_l(\cos y - 1)$ and $C_l(\sin y - y)$: at most
  $u(|S|y^2/2 + |C||y|^3/6)$;
- the polynomials: with $g_o = (\sin y - y)/y^3$ and $g_e = (\cos y - 1)/y^2$
  at $y_h$, $|C||y_h|^3|P - g_o| + |S|y_h^2|Q - g_e|$, at most
  $|C||y|\epsilon_P + |S|\epsilon_Q$ with the weighted errors
  $\epsilon_P = \max t|P(t) - g_o(t)| \le 2^{-66.61}$ and
  $\epsilon_Q = \max t|Q(t) - g_e(t)| \le 2^{-78.31}$ over $t \le \rho^2$;
- the roundings, and $e\hat t\hat P$ from $p = C_h y_h - e$.

**Roundings.** Let $E = |S|y^2$ and $F = |C||y|^3$. On $t \le \rho^2 \le 6.03 \cdot 10^{-4}$,
$|P| \le 1/6$ and $|Q| \le 1/2$, and Horner's scheme gives
$|\hat P - P(t)| \le 0.16669u$ and $|\hat Q - Q(t)| \le 0.50007u$, including
the rounding of $\hat t$ (`Dekker` adds below $3 \cdot 10^{-5}u$). The
contributions to $|z - f|$, as multiples of $uE$ and $uF$:

| Source | $E$, `Fma` | $F$, `Fma` | $E$, `Dekker` | $F$, `Dekker` |
|---|---|---|---|---|
| $\hat t$ | 0.5001 | 0.1667 | 0.5001 | 0.1667 |
| $\hat Q$, $\hat P$ | 0.5001 | 0.1667 | 0.5002 | 0.1667 |
| $m_1$ |  | 0.1667 |  | 0.1667 |
| $m_2$ | 0.5001 | 0.1667 | 1.0002 | 0.1667 |
| $c$ | 0.5002 | 0.1668 | 1.0004 | 0.3336 |
| $e\hat t\hat P$ |  | 0.1667 |  | 0.1667 |
| $S_l$, $C_l$ dropped | 0.5 | 0.1667 | 0.5 | 0.1667 |
| sum | $\le 2.501$ | $\le 1.168$ | $\le 3.502$ | $\le 1.334$ |

The rounding of $c$ also includes $u|\ell|$. Step 3 sums terms of magnitude
at most $3u(|S| + |C||y|) + |y_l|$, so its roundings and $u|\ell|$ stay below
$11u^2(|S| + |C||y|) + 6u|y_l|$.

**The series at $y_h$.** The low word enters only the linear term, so the
series errs by $|y_l|(|S||y| + |C|y^2/2)$ to first order: at most
$\lambda(E + F/2) + 2^{-65.4}\rho(|S| + |C|)$.

### $S \ne 0$

For $j \ne 0, 64$, `sine.py` bounds the weights over $|y| \le \rho$:
$A = \max E/|f| \le 0.0012045$, $B = \max F/|f| \le 0.00060175$,
$D = \max |C||y|/|f| \le 0.99890$, $W = \max |S|/|f| \le 1.99940$, and
$V = \max(|S| + |C||y|)/|f| \le 2.99830$. Also $|f| \ge |S|/W \ge 2^{-5.36}$.
The reduction error is at most $2.04u^2|y^\ast| + 2^{-117.4}$ (radians) or
$2^{-102.5}|y^\ast| + 2^{-132.2}$ (Payne–Hanek), and $|C_l y_l| \le u|y_l|$.
These, the table ($V\eta_T$), step 3 ($33u^2 + 6u \cdot 2^{-58.2}/2^{-5.36}$),
and the absolute part of the series term stay below $10^{-5}u|f|$. So
$|z - f| \le \delta|f|$ with

$$
\delta \le u(c_E A + c_F B) + D\epsilon_P + W\epsilon_Q + 10^{-5}u,
$$

where $c_E = 2.501 + \lambda/u$ and $c_F = 1.168 + \lambda/(2u)$ (`Fma`), or
$3.502 + \lambda/u$ and $1.334 + \lambda/(2u)$ (`Dekker`). With
$D\epsilon_P + W\epsilon_Q \le 8.0 \cdot 10^{-5}u$:

| Path | `Fma` | `Dekker` |
|---|---|---|
| radians, $\lambda = 1.02u$ | $\delta \le 0.00535u$ | $\delta \le 0.00665u$ |
| Payne–Hanek, $\lambda = u$ | $\delta \le 0.00532u$ | $\delta \le 0.00662u$ |
| half turns, $\lambda = 1.54u$ | $\delta \le 0.00613u$ | $\delta \le 0.00743u$ |

### $S = 0$

For $j = 0, 64$: $C = \pm 1$ exactly, $p = Cy_h$, $e = \sigma = 0$,
$\ell = Cy_l$, $m_2 = m_1$, and $f = C\sin y^\ast$. With
$|f| \ge |y^\ast|(1 - \rho^2/6)$, the relative error is at most the reduction
ratio $r$, plus $\epsilon_P$, the roundings of $\hat t$, $\hat P$, $m_1$, $c$
(at most $\tfrac46\rho^2 u$, `Dekker` $\tfrac56\rho^2 u$), $u|y_l|/|y^\ast|$,
and the series at $y_h$ ($\tfrac12\rho^2 \cdot 1.02u + 2^{-71.8}$). For $k = 0$
the reduction is exact; otherwise `reduction.md` gives $r \le 2^{-64.78}$ and
$|y_l| \le 2^{-12.77}|y^\ast|$ (radians), $r \le 2^{-71.37} + 2^{-102.5}$
(Payne–Hanek), and $r \le 2^{-104.8}$ (half turns). The largest total is
$1.33 \cdot 10^{-3}u$, below every entry of the table above.

When $y_h$ is tiny, the correction underflows. Every rounding then obeys
$\operatorname{RN}(a) = a(1 + \delta) + \epsilon$ with $|\epsilon| \le 2^{-1075}$,
and $|f| \ge 2^{-955}$ keeps these terms below $2^{-115}|f|$. Every exact
product has $e_a + e_b \ge -960$, so `two_product` stays exact.

**Result.** $|z - f| \le \delta|f| < \delta 2^{53}\operatorname{ulp}(f)$, and
$\operatorname{RN}(z)$ is within $0.5 + 2^{53}\delta$ ULP by the binade
argument of `quotient.md`:

- `sin` and `cos`: $0.5 + 0.00665 < 0.5 + 2^{-7.2}$;
- `sin_pi` and `cos_pi`: $0.5 + 0.00743 < 0.5 + 2^{-7}$ (`half_turns.md`).

## Direct tangent and cotangent

Binary64 `tan` and `cot` avoid the `sin`/`cos` quotient on half the circle by
reducing $k \bmod 64$ (shifting by $32$ for `cot`) symmetrically around
$\pi/4$:

- **Direct half** ($idx \in \lbrace 0, \dots, 16\rbrace \cup \lbrace 48, \dots, 63\rbrace$):
  symmetry $\tan(-m\pi/64 + y) = -\tan(m\pi/64 - y)$ maps the angle to
  $m \in \lbrace 0, \dots, 16\rbrace$ with $\pm y$.
- **Reciprocal half** ($idx \in \lbrace 17, \dots, 47\rbrace$):
  $\tan(\theta) = -1/\tan(\theta + \pi/2)$ shifts $idx$ by $32$ into the
  direct half, and returns the signed reciprocal of the double word.

Because $idx \mapsto (-idx) \bmod 64$ preserves both halves, `tan` and `cot`
preserve bit-exact odd parity.

`TAN_TABLE` holds 17 rows ($m = 0, \dots, 16$) of degree-10 Chebyshev
approximations to $\tan(m\pi/64 + y)$ on $|y| \le \rho$, each storing double
words $(t_{0h}, t_{0l})$, $(t_{1h}, t_{1l})$ and single words $c_2, \dots, c_{10}$.
Row $0$ pins $t_{0h} = t_{0l} = t_{1l} = 0$, $t_{1h} = 1$, and zero even
coefficients, preserving full relative accuracy as $y \to 0$. For $m \ge 1$,
$|t_{0h}| > 1.99 |t_{1h} y_h|$, so $\text{Fast2Sum}(t_{0h}, p)$ is exact for
the exact product $(p, e) = t_{1h} y_h$. Collecting the low terms with
Estrin's scheme for $c_2 + c_3 y_h + \dots + c_{10} y_h^8$ yields an unevaluated
sum $s + c$.

`sine.py` certifies all 17 rows in outward-rounded ball arithmetic via the
exact nonnegative Taylor recurrence $f' = 1 + f^2$ and exact positive tail
$\tan(\theta + \rho) - \sum_{n=0}^{18} a_n \rho^n$, together with `Dekker`
Estrin rounding, low-word propagation, reduction error, and the `quotient.md`
reciprocal step ($50u^2$): both halves stay within $0.5 + 2^{-6.5} < 0.5 + 2^{-6}$
ULP.

## Quotients

`sec`, `csc`, and `sinc` renormalize the numerator and the
denominator by Fast2Sum into exact double words with $|N_l| \le u|N_h|$ and
$|D_l| \le u|D_h|$ (the constant 1 and $x$ are exact), and divide them by the
division step of `quotient.md`. That step needs only these bounds and
hypothesis (R): every value lies between $2^{-575}$ and $2^{512}$. It gives
$|q' - N/D| \le 49u^2|N/D|$ before the last rounding, so `sec`, `csc`, and
`sinc` stay within $0.5 + 2^{-7.2}$ ULP.

**Large sinc.** For $|x| \ge 2^{512}$ the cold kernel (`ExtremeSinc`, `Fma` or
`Dekker`) divides by the exact $2^{-512}x$ and multiplies by $2^{-512}$. A
normal result is
exact after the scaling. For a subnormal result the scaled quotient $q$ is
below $2^{-510}$, so $\operatorname{ulp}(q) 2^{-512}$ is at most half a
subnormal ulp, and the second rounding gives at most
$0.5 + \tfrac12(0.5 + 2^{53} \cdot 0.00662u)$ subnormal ulps, below
$0.75 + 2^{-8.2}$.

## Half turns

Half-turn dispatch (`sin_pi`, `cos_pi`), extreme scaling, and double-word
reconstruction (`Angle::sine_cosine_double`) are proved in `half_turns.md`.

## Binary32

The operand is widened, reduced as in `reduction.md` (binary32 radians,
Payne–Hanek, or half turns, keeping $y = y_h$), and the function is formed
in binary64 from the high table words. The widening is deliberate: the
reduction tables and both polynomial tables are binary64, so a binary32 kernel
would need its own reduction and tables and could not reuse the certified
bounds, while the binary64 evaluation already meets the binary32 bound where
$x$ lies near a zero of the function.
$\sin x \approx \operatorname{RN}(S_h c_y + \operatorname{RN}(C_h s_y))$ and
$\cos x \approx \operatorname{RN}(C_h c_y - \operatorname{RN}(S_h s_y))$, with
$s_y = \operatorname{RN}(\operatorname{RN}(y\hat t) P_{32} + y)$ and
$c_y = \operatorname{RN}(\hat t Q_{32} + 1)$ for degree-one polynomials in
$\hat t = \operatorname{RN}(y^2)$ (`Dekker` rounds the products first). Every
binary32 operand keeps the binary64 values normal ($|y| \ge 2^{-149}$, or
$|y^\ast| \ge 2^{-34.21}$ for $k \ne 0$).

The input error is $|y - y^\ast| \le \lambda_{32}|y^\ast|$ with
$\lambda_{32} = 2.03u$ (radians, plus $2^{-117.2}|k|$), $1.0001u$
(Payne–Hanek, plus the window term), and $1.54u$ (half turns, plus
$2^{-104.8}$). `sine.py` certifies $\epsilon_{P32} \le 2^{-49.04}$ and
$\epsilon_{Q32} \le 2^{-46.24}$ (weighted as above). Then
$|s_y - \sin y| \le 1.0005u|y| + |y|\epsilon_{P32}$ and
$|c_y - \cos y| \le 1.001u + \epsilon_{Q32}$. With $S_h = S(1 + \delta_S)$,
$C_h = C(1 + \delta_C)$, $|\delta| \le u$, the sine for $S \ne 0$ errs by at
most

$$
u|f| + |S|(2.0012u + \epsilon_{Q32}) + |C||y|(3.0007u + \lambda_{32} + \epsilon_{P32}),
$$

plus $u|S|$ with `Dekker` (the last $W$ below), relative to $|f|$ at most
$u(1 + 2.0012W + 5.031D + W) + W\epsilon_{Q32} + D\epsilon_{P32} \le 2^{-45.06}$;
for $S = 0$ the result is $\pm s_y$, within
$2.03u + 1.0005u + \epsilon_{P32} + 2^{-51.97} < 2^{-48}$ relative. The cosine
is the sine at $j = k + 32$.

Narrowing a binary64 value within relative $\delta$
of the exact result gives at most $0.5 + 2^{24}\delta$ binary32 ULP, also for
subnormal binary32 results (`product.md`). So:

- `sin`, `cos`, `sin_pi`, `cos_pi`: $0.5 + 2^{-21.06}$;
- `sec`, `csc`, `sinc`: one more binary64 division,
  $0.5 + 2^{24}(2^{-45.06} + u) < 0.5 + 2^{-21}$;
- `tan`, `cot`: $0.5 + 2^{24}(2 \cdot 2^{-45.06} + 2^{-88} + u) < 0.5 + 2^{-20}$.

Where $1/x$ or a quotient exceeds the binary32 range, narrowing returns the
infinity of the exact value, which lies beyond the threshold by more than its
relative error.
