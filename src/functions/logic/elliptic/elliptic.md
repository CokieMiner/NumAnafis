# Complete elliptic integrals

Errors are in ulps of the exact value (`multiplier.md` notation, $u = 2^{-53}$,
$u_{32} = 2^{-24}$), for both multipliers (`Fma` and `Dekker`). `elliptic.py`
generates `tables/elliptic/elliptic.rs` and certifies the approximation errors,
`Fast2Sum` preconditions, and rounding error sums below.

| Function | binary64 | binary32 |
|---|---|---|
| `elliptic_k` | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-18}$ ULP |
| `elliptic_e` | $\le 0.5 + 2^{-7}$ ULP | $\le 0.5 + 2^{-18}$ ULP |

For parameter $m = k^2 < 1$, the complete elliptic integrals of the first and
second kind (DLMF 19.2.8) are

$$
K(m) = \int_{0}^{\pi/2} \frac{d\theta}{\sqrt{1 - m\sin^2\theta}}, \qquad
E(m) = \int_{0}^{\pi/2} \sqrt{1 - m\sin^2\theta}\thinspace d\theta.
$$

Both are strictly positive and monotone on $(-\infty, 1)$: $K$ increases from
$0$ to $+\infty$ and $E$ decreases from $+\infty$ to $1$. With
$\Omega = (2 - 2^{-52})2^{1023}$ the largest finite binary64 value, no finite
operand $m < 1$ in binary64 or binary32 overflows or produces a subnormal
result: $K(-\Omega) > 2^{-504}$, $K(1 - u) < 20$, $E(1 - u) > 1$, and
$E(-\Omega) < 2^{512}$.

## Special values

| Operand $m$ | $K(m)$ | $E(m)$ |
|---|---|---|
| NaN | $m$ | $m$ |
| $m > 1$ or $+\infty$ | NaN | NaN |
| $1$ | $+\infty$ | $1$ |
| $\pm 0$ | $\operatorname{RN}(\pi/2)$ | $\operatorname{RN}(\pi/2)$ |
| $-\infty$ | $+0$ | $+\infty$ |

## Domain partition

| Region | binary64 range | binary32 range | Method |
|---|---|---|---|
| A (`mid`) | $m \in [-1/2, 1/2]$ | $m \in [-1/2, 1/2]$ | Uniform Chebyshev rows (`MID`) |
| B (`near`) | $m \in (1/2, 15/16)$ | $m \in (1/2, 15/16)$ | Binade rows in exact $t = 1 - m$ (`NEAR`) |
| C (`log_eval`, near $1$) | $m \in [15/16, 1)$ | $m \in [15/16, 1)$ | Logarithmic split in exact $t = 1 - m$ |
| D (`neg`) | $m \in (-16, -1/2)$ | $m \in (-16, -1/2)$ | Binade rows in $u = -m$ (`NEG`) |
| E (`neg_far`) | $m \in (-2^{70}, -16]$ | finite $m \le -16$ | Reciprocal-modulus transform, $s = 1 - m$, $t = 1/s$ |
| F (`neg_huge`) | finite $m \le -2^{70}$ | — | Asymptotic in $-m$ |

### Uniform and binade polynomial regions (A, B, D)

In Region A, `SHIFT` $= \tfrac{3}{2}\cdot 2^{52}$ rounds $32m$ (binary64) or
$16m$ (binary32) to the nearest integer $k$, giving exact $t = m - k/32$
($|t| \le 1/64$, 33 rows) or $t = m - k/16$ ($|t| \le 1/32$, 17 rows), with
$c = 0$ an exact center. In Region B, $t = 1 - m \in (1/16, 1/2)$ is exact by
Sterbenz's lemma and spans 3 binades (48 rows of 16/binade in binary64, 24 of
8/binade in binary32). In Region D, $u = -m \in (1/2, 16)$ spans 5 binades (80
and 40 rows). On each binade row with center $c$ and half-width $h$, $v = x - c$
is exact by Sterbenz's lemma.

Binary64 evaluates each degree-9 row in Estrin form (`row9`), keeping $c_0$ and
$c_1$ as double words, forming $c_1 t$ by `two_product` and $c_0 + c_1 t$ by
`Fast2Sum` (precondition $|c_1 t| \le |c_0|$ certified on every row). On row
$c = 0$ with $|m| < 2^{-969}$, underflow in `t * t` or `Dekker`'s splitting of
$t$ perturbs the sum by at most $2^{-1072}$ relative to $c_0 = \pi/2$,
negligible against the table error. Binary32 evaluates degree-7 single-word
Estrin rows in binary64 and narrows once.

### Logarithmic decomposition (C, E)

For $t \in (0, 1)$, DLMF 19.12.1–19.12.2 decompose $K(1 - t)$ and $E(1 - t)$
into strictly positive analytic power series with radius of convergence $1$:

$$
K(1 - t) = P_{K}(t) + Q_{K}(t)\ln\frac{1}{t}, \qquad
E(1 - t) = P_{E}(t) + t\tilde{Q_{E}}(t)\ln\frac{1}{t},
$$

where with $a_0 = 1$, $a_n = a_{n-1}\bigl(\frac{2n-1}{2n}\bigr)^2$,
$b_n = 2\sum_{k=1}^n \frac{1}{(2k-1)2k}$, $c_n = a_n\frac{2n}{2n-1}$, and
$d_n = b_n - \frac{1}{(2n-1)2n}$:

$$
Q_{K}(t) = \frac{1}{2}\sum_{n=0}^{\infty} a_n t^n, \qquad
P_{K}(t) = \sum_{n=0}^{\infty} a_n(\ln 4 - b_n)t^n,
$$

$$
\tilde{Q_{E}}(t) = \frac{1}{2}\sum_{n=0}^{\infty} c_{n+1} t^n, \qquad
P_{E}(t) = 1 + \sum_{n=1}^{\infty} c_n(\ln 4 - d_n)t^n.
$$

Because $b_n$ and $d_n$ increase strictly to $\ln 4$, every coefficient of all
four series is positive. For $t \in (0, 1/16]$, both summands of $K(1 - t)$ and
$E(1 - t)$ are positive, so no cancellation occurs anywhere.

In Region C, $t = 1 - m \in [u, 1/16]$ is exact and normal; binary64 evaluates
$-\ln t$ via `Reduction::extended` (`pow.md`, $\varepsilon_L \le 2^{-68.72}$
`Fma`, $2^{-68.36}$ `Dekker`), evaluates degree-10 double-word-head
interpolants (`poly10`), multiplies $Q$ by $-\ln t$ with `double_product`, and
adds $P$ with `TwoSum` (`Fast2Sum` for $E$, since
$t\tilde{Q_{E}}(t)\ln(1/t) < 0.05 < 1 \le P_{E}(t)$). Binary32 uses degree-6
single-word polynomials and `Reduction::evaluate32` (`log.md`,
$\le 2^{-43.06}$).

In Region E, the imaginary-modulus transformation (DLMF 19.7.2) with
$s = 1 - m$ and $t = 1/s \in (0, 1/17]$ gives

$$
K(m) = \frac{P_{K}(t) + Q_{K}(t)\ln s}{\sqrt{s}}, \qquad
E(m) = \sqrt{s}\thinspace\bigl(P_{E}(t) + t\tilde{Q_{E}}(t)\ln s\bigr).
$$

Binary64 forms exact $s = s_h + s_l$ via `(-m).fast_two_sum(1.0)`
($|s_l| \le u s_h$), $\ln s$ via `Reduction::extended_sum` ($s_h \in [17, 2^{70}]$
keeps the scale $2^{-k}$ normal and adds less than $2^{-84}$ relative to
$\varepsilon_L$ by `pow.md`), $\sqrt{s}$ via `Multiplier::double_sqrt`
normalized by `Fast2Sum` ($\le 5.2u^2$, `multiplier.md`), and $t = t_h + t_l$
via `Multiplier::double_reciprocal` ($s_h < 2^{70}$ stays well inside
`Dekker`'s splitter range, $\le 9.1u^2$ `Fma` / $18.2u^2$ `Dekker`,
$|t_l| \le 2.01ut_h$). The linear correction $t_l(c_1 + t_h(2c_2 + 3c_3 t_h))$
propagates $t_l$ into `poly10`, leaving higher $t_l$ terms below $2^{-71}$.
Finally `M::divide` ($\le 41u^2$ `Fma` / $48.5u^2$ `Dekker`, `quotient.md`)
forms $K$ and `M::double_product` forms $E$. Binary32 runs the same identity
in single-word binary64 for all finite $m \le -16$ ($s \le 2^{128}$ is normal
in binary64).

### Huge negative asymptotic region (F)

For finite binary64 $m \le -2^{70}$, $t = 1/(1 - m) \le 2^{-70}$ and
$\ln(1 - m) \le 1024\ln 2$. Using $1/\sqrt{1 - t} - 1 \le t/(2(1 - t))$,
$1/\sqrt{1 - t} \le 1/(1 - t)$, $P_E(t) - 1 \le \tfrac{1}{2}(\ln 4 - \tfrac{1}{2})t/(1 - t)$,
and $t\tilde{Q_{E}}(t) \le \tfrac{1}{4}t/(1 - t)$:

$$
0 < \frac{E(m)}{\sqrt{-m}} - 1 \le \frac{t}{2(1 - t)}
+ \frac{t}{(1 - t)^2}\Bigl(\frac{\ln 4 - 1/2}{2} + \frac{\ln(1 - m)}{4}\Bigr)
< 2^{-62.51},
$$

so `Root::sqrt(-m)` (`root.md`) lies within $0.5 + 2^{-9.51}$ ULP of $E(m)$.
For $K(m)$, omitting $P_K(t) - \ln 4$, $Q_K(t) - 1/2$, $\ln(1 - m) - \ln(-m)$,
and $1 - \sqrt{1 - t}$ introduces less than $2^{-68}$ relative error. Forming
$(\ln 4 + \tfrac{1}{2}\ln(-m))/\sqrt{-m}$ from `Tables::LN_2` (exact `Fast2Sum`
since $\tfrac{1}{2}\ln(-m) \ge 35\ln 2 > 2\ln 2$), `Reduction::extended`,
`double_sqrt` (which scales $-m > 2^{1000}$ exactly), and `M::divide`
($\sqrt{-m} < 2^{512}$ stays inside `Dekker`'s splitter range and every
intermediate satisfies (R)) keeps the pre-rounding error below $2^{-67.17}$.

## Approximation and error budget

For every interval of Regions A, B, and D, `elliptic.py` computes 28 exact
Taylor coefficients at the interval center $c$ via the Picard–Fuchs recurrences

$$
4c(1 - c)(n + 2)(n + 1)k_{n+2} = (2n + 1)^2 k_n - 4(1 - 2c)(n + 1)^2 k_{n+1},
$$

$$
4c(1 - c)(n + 2)(n + 1)e_{n+2} = (2n - 1)(2n + 1)e_n
- 4\bigl((1 - 2c)n + (1 - c)\bigr)(n + 1)e_{n+1}
$$

(and the exact hypergeometric series at $c = 0$). On any circle
$|z - c| = R < 1 - c$, writing $z = c + Re^{i\phi}$ gives
$|1 - z\sin^2\theta| \ge (1 - c\sin^2\theta) - R\sin^2\theta \ge \min(1, 1 - c - R)$
and $|1 - z\sin^2\theta| \le 1 + |c| + R$, yielding the closed-form Cauchy bounds

$$
|K(z)| \le \frac{\pi/2}{\sqrt{\min(1, 1 - c - R)}}, \qquad
|E(z)| \le \frac{\pi}{2}\sqrt{1 + |c| + R},
$$

yielding remainder tails below $2^{-108}$ for $N = 28$. For $P_{K}, Q_{K}, P_{E}, \tilde{Q_{E}}$
on $[0, 1/16]$, geometric domination of the positive series bounds the 28-term
tails below $2^{-112}$. Each polynomial error is bounded over 64 sub-pieces and
combined with the certified rounding sums for both multipliers.

Worst pre-rounding relative error $\varepsilon$ per region (`elliptic.py`):

| Region | $K$ `f64` (`Fma` / `Dekker`) | $K$ `f32` | $E$ `f64` (`Fma` / `Dekker`) | $E$ `f32` |
|---|---|---|---|---|
| A (`mid`) | $2^{-62.66}$ / $2^{-62.52}$ | $2^{-43.62}$ | $2^{-65.33}$ / $2^{-65.11}$ | $2^{-47.89}$ |
| B (`near`) | $2^{-63.08}$ / $2^{-62.92}$ | $2^{-44.51}$ | $2^{-66.10}$ / $2^{-65.87}$ | $2^{-49.10}$ |
| C (`log_eval`, near $1$) | $2^{-61.23}$ / $2^{-60.99}$ | $2^{-42.73}$ | $2^{-60.64}$ / $2^{-60.38}$ | $2^{-42.49}$ |
| D (`neg`) | $2^{-62.99}$ / $2^{-62.79}$ | $2^{-44.68}$ | $2^{-64.25}$ / $2^{-64.01}$ | $2^{-47.62}$ |
| E (`neg_far`) | $2^{-61.16}$ / $2^{-60.95}$ | $2^{-42.72}$ | $2^{-60.56}$ / $2^{-60.33}$ | $2^{-42.49}$ |
| F (`neg_huge`) | $2^{-67.32}$ / $2^{-67.17}$ | — | $2^{-62.52}$ / $2^{-62.52}$ | — |
| **Final ULP bound** | **$0.5 + 2^{-8.16}$ / $0.5 + 2^{-7.95}$** | **$0.5 + 2^{-18.72}$** | **$0.5 + 2^{-7.56}$ / $0.5 + 2^{-7.33}$** | **$0.5 + 2^{-18.49}$** |

All paths satisfy the headline bounds $0.5 + 2^{-7}$ ULP (binary64) and
$0.5 + 2^{-18}$ ULP (binary32).
