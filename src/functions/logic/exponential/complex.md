# Complex exponentials

Errors are in ulps of the exact value, per component (`multiplier.md`
notation, $u = 2^{-53}$), for both multipliers; subnormal bounds are in ulps
of the subnormal grid. `complex.py` certifies the constants, the ranges, and
the error sums used below. For $z = a + ib$, $e^z = e^a\cos b + ie^a\sin b$.

| Function | binary64 | binary32 |
|---|---|---|
| `exp`, `exp2` | $\le 0.5 + 2^{-5}$ ULP; subnormal components $\le 0.75 + 2^{-6}$ | $\le 0.5 + 2^{-17}$ ULP |
| `exp10` | $\le 0.5 + 2^{-4}$ ULP; subnormal components $\le 0.75 + 2^{-5}$ | $\le 0.5 + 2^{-17}$ ULP |

## Special values

The values of C11 Annex G (G.6.3.1):

- $b = \pm 0$: $\exp(a) \pm i0$ with the real `exp` (`exp.md`), so
  $1 \pm i0$ at $a = \pm 0$, $+\infty \pm i0$ at $+\infty$, $+0 \pm i0$ at
  $-\infty$, and $\mathrm{NaN} \pm i0$ for a NaN $a$.
- $b$ infinite or NaN: $\mathrm{NaN} + i\mathrm{NaN}$ for finite or NaN $a$,
  $+\infty + i\mathrm{NaN}$ at $a = +\infty$, and $+0 \pm i0$ at
  $a = -\infty$ with the sign of $b$. Annex G leaves these zero signs open;
  this choice keeps $e^{\bar z} = \overline{e^z}$.
- $a$ NaN and $b$ finite and nonzero: $\mathrm{NaN} + i\mathrm{NaN}$.
- $a = \pm\infty$ and $b$ finite and nonzero: the cold path below evaluates at
  $a = 1460$ or $-760$, which gives $\pm\infty$ or $\pm 0$ with the signs of
  $\cos b$ and $\sin b$, as $+\infty \operatorname{cis} b$ and
  $+0 \operatorname{cis} b$ require.
- $e^{\bar z} = \overline{e^z}$ holds bit for bit. The reduction of $-b$
  gives the index $-k$ and the words $-y_h$, $-y_l$: the radians reduction
  rounds $bG$ and its shift symmetrically, and Payne–Hanek reduces $|b|$ and
  negates. The sine table is odd and the cosine entries are even, so the sine
  pair $(h, l)$ changes sign and the cosine pair does not; every later
  operation is odd in $(h, l)$, and rounding to nearest is symmetric.

Every other component is nonzero with the sign of the exact value, since
each relative error below is less than 1.

**Overflow.** A component is infinite exactly when its value before the last
rounding reaches the overflow threshold $\Omega$, and that value is within
the relative error of the bound of the exact one. Unlike $e^a$ alone,
$e^a\cos b$ comes arbitrarily close to $\Omega$, so an infinite component
means an exact value above $(1 - 2^{-52.9})\Omega$ (binary64) or
$(1 - 2^{-41.9})\Omega$ (binary32), and a finite one an exact value below
$(1 + 2^{-52.9})\Omega$ or $(1 + 2^{-41.9})\Omega$.

## Binary64 factors

**Exponential.** The reduction of `exp.md` for base $e$ gives
$e^a = 2^m T_h(1 + T^\ast)$ and $t$ with $|t - T^\ast| \le \theta$,
$|t| \le 0.0027113$, and $1 + T^\ast \ge 0.99728$, where $\theta$ is the sum
of the table of `exp.md`: $0.0056478u$ (`Fma`), and $0.0056628u$ with the
`Dekker` roundings ($3 \cdot 10^{-5}u$ for $1.5 \cdot 10^{-5}u$). These bounds
hold for every reduced operand $|x| \le 1024$: then $|k| < 2^{18}$, the split
leaves $|k| \cdot 2^{-98.4} \le 2^{-80.9}$, and the `Dekker` product $kL_2$ is
below $2^{-25.6}$, so its rounding stays below $2^{-78}$.

**Sine and cosine.** For $f = \sin b$ or $\cos b$, `Angle::sine_cosine` returns
the unevaluated sum $h + l$ of `sine.md` (step 5, before the last rounding),
with $|h + l - f| \le \delta_s|f|$, $\delta_s \le 0.00535u$ (`Fma`) or
$0.00665u$ (`Dekker`), radians or Payne–Hanek. The low word is $l = c$:

- for $S \ne 0$, $|\hat t m_2| \le (|S|y^2/2 + |C||y|^3/6)(1 + 6u)$, at most
  $(A/2 + B/6)(1 + 6u)|f| \le 0.0007026|f|$ with the weights of `sine.md`,
  and $|\ell| \le 2u|f|$;
- for $S = 0$, $|c| \le (\rho^2/6 + 2^{-12.77})|y^\ast|(1 + 4u)$ with
  $|f| \ge |y^\ast|(1 - \rho^2/6)$, at most $0.000245|f|$.

So $|l| \le 0.000703|f|$ and $|h| \le 1.0008|f|$. For finite $|b| \ge 2^{-500}$,
$|f| \ge 2^{-501}$: $|\sin b| \ge 2|b|/\pi$ for $|b| \le \pi/2$, and otherwise
both functions are at least $2/\pi$ times the distance $2^{-60.89}$ of
`reduction.md` from the multiples of $\pi/2$.

## Binary64 evaluation

For each pair $(h, l)$ the kernel forms:

$$
(P, e) = T_h h\ (\text{exact}), \qquad
\sigma = \operatorname{RN}(h + l), \qquad
\iota = \operatorname{RN}(t\sigma + l), \qquad
o = \operatorname{RN}(T_h\iota + e), \qquad
w = \operatorname{RN}(P + o)
$$

(`Dekker` rounds $t\sigma$ and $T_h\iota$ first), with $|e| \le u|P|$. The
products are exact under (R) of `multiplier.md`: $T_h \in [1, 2)$ and
$|h| \ge 2^{-575}$. A tiny $t$ can make $t\sigma$ underflow, with an absolute
error of $2^{-1075}$, below $2^{-500}$ of $T_h|f|$.

Then

$$
P + o = T_h(1 + t)(h + l) + T_h(t\epsilon_\sigma + \epsilon_\iota) + \epsilon_o
$$

with the rounding errors $\epsilon$ of $\sigma$, $\iota$, and $o$. Against
$W = T_h(1 + T^\ast)f$, the error $|P + o - W|$ is at most $T_h|f|$ times:

- the factors, $\delta_s(1 + |T^\ast|) + \theta(1 + \delta_s)$, from
  $(1 + T^\ast)(h + l - f) + (T^\ast - t)(h + l)$;
- $\sigma$: $u|t||h + l|/|f| \le 0.0027115u$;
- $\iota$: $u|t\sigma + l|/|f| \le u(0.0027115 + 0.000703)$; `Dekker` adds
  $u|t\sigma|/|f| \le 0.0027115u$;
- $o$: $u(|\iota| + |e|/T_h)/|f| \le u(0.0034146(1 + 2u) + 1.0008u)$; `Dekker`
  adds $u|\iota|/|f|$.

Dividing by $1 + T^\ast \ge 0.99728$, `complex.py` gives
$|P + o - W| \le \delta|W|$ with

| | `Fma` | `Dekker` |
|---|---|---|
| $\delta$ | $0.020609u$ | $0.028074u$ |

By the binade argument of `quotient.md`, $w$ is within
$0.5 + 2^{53}\delta \le 0.5 + 0.028074$ ULP of $W$.

**Fast path.** For $|a| < 708$, $-1022 \le m \le 1021$ (`complex.py`), so
$2^m$ is normal and each component is $\operatorname{RN}(2^m w)$. A normal
result is exact after the scaling: $0.5 + 0.028074 < 0.5 + 2^{-5}$ ULP. For
a subnormal result, $2^m\operatorname{ulp}(w)$ is at most half a subnormal ulp,
and the second rounding gives at most
$0.5 + \tfrac12(0.5 + 0.028074) < 0.75 + 2^{-6}$ subnormal ulps.

## Binary64 cold path

The operands with $|a| \ge 708$ or $|b| < 2^{-500}$, and the infinities of
$a$, dispatch via `ExtremeComplexExponential` (`Fma` or `Dekker`, bounded by
`Dekker`) and run the evaluation above.

- **Tiny $b$.** For $|b| < 2^{-500}$, $\sin b = b$ and $\cos b = 1$ within a
  relative $2^{-1000}$. The kernel uses $(2^{500}b, 0)$ for the sine, exact
  and at least $2^{-574}$, and lowers its exponent by 500, and $(1, 0)$ for the
  cosine.
- **Range of $a$.** Below $-760$ every component and its computed value round
  to zero, and above $1460$ every nonzero component overflows (`complex.py`:
  the least one is $e^a|b|$ with $|b| \ge 2^{-1074}$). The kernel clamps $a$ to
  $[-760, 1460]$, which leaves the results unchanged.
- **Shift.** Above 1024, $C = 2^{17}L$ (`EXP_OVERFLOW`, with the 35-bit part $L$ of
  $\ln 2/128$) and $a$ are multiples of $2^{-42}$ with $a - C$ in
  $(314, 751)$, so $a - C$ is exact, and
  $e^a = 2^{1024}e^{a - C}(1 + D)$ with $D = e^{C - 1024\ln 2} - 1$ and
  $|C - 1024\ln 2| \le 2^{-26.17}$. The kernel adds 1024 to $m$ and forms
  $t' = \operatorname{RN}(t + \operatorname{RN}(\operatorname{RN}(td) + d))$
  for $d = \operatorname{RN}(D)$, so
  $(1 + t')$ is $(1 + t)(1 + D)$ within $u|t'| \le 0.0027114u$ plus
  $10^{-7}u$, and $|t'| \le 0.0027114$. With $\theta + 0.0027115u$ for
  $\theta$, `complex.py` gives $\delta \le 0.030793u$: $0.5 + 0.030793 < 0.5 + 2^{-5}$ ULP.
  Every component here is above $2^{400}$, so no result is subnormal.
- **Scaling.** The kernel returns $\operatorname{RN}(2^E w)$ for the exponent
  $E$ of each component with `Binary::scale`, which rounds once, including
  overflow and underflow (`binary.md`). For a subnormal result,
  $2^E\operatorname{ulp}(w)$ is at most half a subnormal ulp, as on the fast
  path. Normal and subnormal results keep the bounds of the fast path.

## Binary32

For $|a| < 128$ and finite nonzero $b$, the kernel widens both components,
forms $E = \operatorname{RN}(s + st)$ with the binary32 reduction of
`exp.md`, within a relative $2^{-42.1}$ of $e^a$, and $\sin b$, $\cos b$ with
the binary32 rotation of `sine.md`, each within $2^{-45.06}$, and rounds each
product once. Each binary64 component is within a relative $2^{-41.9}$ of the
exact one (`complex.py`), and narrowing gives at most
$0.5 + 2^{24} \cdot 2^{-41.9} < 0.5 + 2^{-17}$ ULP, also for subnormal
binary32 results (`product.md`). Every binary64 value is normal:
$e^a \in [2^{-185}, 2^{185}]$, $|\sin b|$ and $|\cos b|$ are at least
$2^{-150}$, and the products at least $2^{-335}$.

Other operands run the binary64 kernel on the widened operand and narrow
its result. A normal binary64 component is within
$(0.5 + 2^{-5})2^{-52} \le 2^{-52.9}$ of the exact value in relative terms,
so the narrowed component is within $0.5 + 2^{-28.9}$ ULP; a subnormal
binary64 component and the exact value are below $2^{-1022}$, and both
round to a zero of the same sign. Special values pass through.

## Exponentials of base 2 and 10

For $\beta = 2, 10$, $\beta^z = \beta^a(\cos\theta + i\sin\theta)$ with
$\theta = bc$, $c = \ln\beta$, and the kernels are those of $e^z$ with two
changes:

- **Modulus.** The reduction of `exp.md` for base $\beta$ gives
  $\beta^a = 2^m T_h(1 + T^\ast)$ and $t$ with $|t - T^\ast| \le \theta_\beta$,
  the same $|t| \le 0.0027113$, and $1 + T^\ast \ge 0.99728$. From the table of
  `exp.md`, $\theta_2 \le 0.0056484u$ and $\theta_{10} \le 0.0083561u$
  (`Fma`); `Dekker` adds $1.5 \cdot 10^{-5}u$ and the rounding of $r\ell_h$,
  $0.0027150u$.
- **Angle.** $\theta$ is never formed: `Angle::scaled` ($|b| < 2^{18}$) and
  `Angle::large` with the bits of $c/\pi$ ($|b| \ge 2^{18}$) reduce $bc$
  directly (`reduction.md`), within the error of the Payne–Hanek row and
  with $|y_l| \le u|y_h|$, so `sine.md` gives the sums $h + l$ of $\sin\theta$
  and $\cos\theta$ within $\delta_s \le 0.00535u$ (`Fma`) or $0.00665u$
  (`Dekker`), with the low-word and high-word ratios above. For finite
  $|b| \ge 2^{-500}$, $|\sin\theta|$ and $|\cos\theta|$ are at least $2^{-502}$
  (with the distances $2^{-61.89}$ and $2^{-60.40}$ of `reduction.md`).

The evaluation of each component is unchanged, and `complex.py` gives

| | $2^z$, `Fma` | $2^z$, `Dekker` | $10^z$, `Fma` | $10^z$, `Dekker` |
|---|---|---|---|---|
| $\delta$ | $0.020610u$ | $0.030797u$ | $0.023325u$ | $0.033512u$ |

**Fast path.** $|a| < 1022$ ($2^z$) or $307$ ($10^z$) gives
$-1022 \le m \le 1022$, so $2^m$ is normal, and the bounds follow as for
$e^z$: $0.5 + 2^{-5}$ and $0.5 + 2^{-4}$ ULP, subnormal components
$0.75 + 2^{-6}$ and $0.75 + 2^{-5}$.

**Cold path.** As for $e^z$ (via `ExtremeComplexExponential`, `Fma` or
`Dekker`):

- $b = \pm 0$ gives the real `exp2` or `exp10` and the zero $b$; the other
  special values are those of $e^z$, as $zc$ has the classes and signs of
  $z$ componentwise.
- Below $|b| < 2^{-500}$ the sine is $2^{500}\theta$ with exponent $-500$, formed
  as the exact product of $2^{500}b$ with the high word of the double word
  of $c$ (`EXP_LOGARITHMS`, within $2^{-106}c$) plus the rounded product with its low
  word: within a relative $2^{-104}$, and at least $2^{-575}$.
- Below $-1100$ ($2^z$) or $-330$ ($10^z$) every component rounds to zero,
  and above $2100$ or $632$ every nonzero one overflows (`complex.py`: the
  least is $\beta^a\sin(2^{-1074}c)$); the kernel clamps $a$ to these ranges.
- Above 1024 ($2^z$) the kernel reduces $a - 1024$, exact, and adds 1024 to
  $m$. Above 512 ($10^z$) it reduces $a - C_{10}$ with
  $C_{10} = 2^{17}L$ (`EXP_OVERFLOW`, $L$ the 35-bit part of
  $\ln 2/(128\ln 10)$), exact since $a$ and $C_{10}$ are multiples of
  $2^{-43}$ and $a - C_{10} < 2^{9}$, and multiplies by
  $10^{C_{10}}/2^{1024} = 1 + D_{10}$, $|C_{10} - 1024\log_{10} 2| \le 2^{-28.9}$,
  as for $e^z$: $\delta \le 0.036231u < 2^{-4}u$.
- The reduced operands keep $|k| < 2^{18}$, and the scaling is
  $\operatorname{RN}(2^E w)$ by `Binary::scale`, as for $e^z$.

Conjugation is exact: the scaled reduction of $-b$ gives $-k$ (the shift
rounds ties to even in both cases), $-y_h$, and $-y_l$, and Payne–Hanek
reduces $|b|$ and negates.

**Binary32.** For $|a| < 128$ ($256$ for $2^z$) and finite nonzero $b$, the
kernel forms $\beta^a$ with the binary32 reduction of `exp.md`, within a
relative $2^{-42.1}$, and the binary32 rotation of `sine.md` at $y_h$ of the
scaled or Payne–Hanek reduction, within $2^{-45.06}$: the bounds of the
binary32 exponential, $0.5 + 2^{-17}$ ULP. Every binary64 value is normal:
$\beta^a \in [2^{-426}, 2^{426}]$ and the products are at least $2^{-576}$.
Other operands narrow the binary64 result.
