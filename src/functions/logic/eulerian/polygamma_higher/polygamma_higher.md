# Polygamma functions of orders $n \ge 3$

Errors are in ulps of the exact value (`multiplier.md` notation, $u = 2^{-53}$,
$u_{32} = 2^{-24}$), for both multipliers; subnormal bounds are in ulps of the
subnormal grid. For $x > 0$ and integer $n \ge 3$ ($s = n + 1$),

$$
\psi^{(n)}(x) = (-1)^{n + 1}n!\thinspace\zeta(n + 1, x) = (-1)^{n + 1}n!\sum_{k = 0}^{\infty}(x + k)^{-s},
$$

and for $x < 0$ off the nonpositive integer poles (DLMF 5.15.6),

$$
\psi^{(n)}(x) = (-1)^{n}\psi^{(n)}(1 - x) + T_{n}(x), \qquad T_{n}(x) = -\pi\frac{d^{n}}{dx^{n}}\cot(\pi x).
$$

For odd $n \ge 3$, $T_{n}(x) > 0$ and $(-1)^{n}\psi^{(n)}(1 - x) = -\psi^{(n)}(1 - x) < 0$,
with $T_{n}(x) \ge 64\psi^{(n)}(1 - x)$ across $x < -1/4$ (`polygamma_higher.py`),
so $\psi^{(n)}(x)$ is strictly positive and has a pure relative bound everywhere.
For even $n \ge 4$, $T_{n}(x)$ changes sign at each half-integer and $\psi^{(n)}$
has one simple zero per negative unit interval $(-k - 1, -k)$; near those roots,
`polygamma_higher_reflection.rs` delegates to 256-bit `Quad` evaluation so every
region keeps a pure final-result ULP bound (`polygamma_higher_reflection.md`).

This file proves `polygamma_higher.rs`; `polygamma_higher_cold.md` proves
`polygamma_higher_cold.rs`, `polygamma_higher_reflection.md` proves
`polygamma_higher_reflection.rs`, and `polygamma_higher.py` generates
`tables/eulerian/polygamma_higher.rs` and certifies the constants, remainders,
root separations, and error sums.

| Scope ($n \ge 3$) | binary64 | binary64 subnormal | binary32 |
|---|---|---|---|
| $x \ge -1/4$ (all $n \ge 3$) | $\le 0.5 + 2^{-5}$ ULP | $\le 0.5 + 2^{-5}$ ULP | $\le 0.5 + 2^{-13}$ ULP |
| $x < -1/4$, odd $n \ge 3$ | $\le 0.5 + 2^{-5}$ ULP | — | $\le 0.5 + 2^{-13}$ ULP |
| $x < -1/4$, even $4 \le n \le 34$, $0 < g < 1/2$ | $\le 0.5 + 2^{-5}$ ULP | — | $\le 0.5 + 2^{-13}$ ULP |
| $x < -1/4$, even $4 \le n \le 34$, $-1/2 < g < 0$ | $\le 0.5 + 2^{-4}$ ULP | — | $\le 0.5 + 2^{-10}$ ULP |
| $x < -1/4$, even $n \ge 36$, away from half-integers | $\le 0.5 + 2^{-8}$ ULP | — | $\le 0.5 + 2^{-13}$ ULP |
| $x < -1/4$, even $n \ge 4$, at half-integers | $\le 0.5 + 2^{-5}$ ULP | same | $\le 0.5 + 2^{-13}$ ULP |

## Special values and exact overflow gates

- **NaN and infinities:** NaN returns NaN; $-\infty$ returns NaN; $+\infty$
  returns $+0$ for odd $n$ and $-0$ for even $n$.
- **Poles ($x = \pm 0$ and negative integers $x = -m$, $m \ge 1$):** At $\pm 0$,
  $(-1)^{n + 1}n!(\pm 0)^{-(n + 1)}$ gives $+\infty$ for odd $n$ and $\mp\infty$
  for even $n$. At negative integers (including every binary64 value
  $x \le -2^{52}$), odd $n$ has two-sided limit $+\infty$ and even $n$ has
  opposite-sign one-sided limits and returns NaN.
- **Exact overflow gates (`polygamma_higher.py`):** Let $\Omega$ denote the
  binary64 overflow threshold and $g = x - \operatorname{round}(x) \in [-1/2, 1/2]$.
  - On $x < -1/4$ off the poles and half-integers ($|g| \ne 1/2$): $|\psi^{(n)}(x)| > 2^8\Omega$
    for odd $n \ge 151$ ($+\infty$) and $|\psi^{(n)}(x)| > 2^4\Omega$ for even
    $n \ge 156$ ($-\operatorname{copysign}(\infty, g)$). At $|g| = 1/2$ for even
    $n$, $T_{n}(\pm 1/2) = 0$ identically and $\psi^{(n)}(x) = \psi^{(n)}(1 - x)$.
  - On $[-1/4, 1/2) \setminus \lbrace 0\rbrace$: $|\psi^{(n)}(x)| > 2^{15}\Omega$
    for all $n \ge 152$.

## Fast paths ($3 \le n \le 35$)

Let $R_{n}$ denote the tabulated Euler–Maclaurin cutoff for order $n$ in
`POLYGAMMA_HIGHER_EM` and $S_{n}(x) = |\psi^{(n)}(1 - x)| + |T_{n}(x)|$ the
reflection magnitude sum.

1. **Positive fast path (`positive_fast`, $1/2 \le x < 64$):** Batch-inverts up
   to 13 double-word head shifts ($x + k < \rho_{\text{dw}}x$, where
   $\rho_{\text{dw}}^{s} \ge 2^{22}$) and up to 21 single-word tail shifts up to
   $\min(R_{n}, \rho_{\text{trunc}}x)$ with a single hardware division. When
   $x + M$ reaches $\rho_{\text{trunc}}x$ ($\rho_{\text{trunc}}^{s} \ge 64\cdot 2^{64}$)
   before $R_{n}$, the remaining Hurwitz tail is below $2^{-64}x^{-s}$ and
   truncates to zero; otherwise `em15_fast` (when $x + M < \rho_{\text{dw}}x$,
   2-way even/odd Horner tail plus 3 double-word terms) or `em11_single` (when
   $x + M \ge \rho_{\text{dw}}x$, suppressed below $2^{-17}x^{-s}$) evaluates the
   Euler–Maclaurin polynomial and multiplies by the exact unscaled double word in
   `POLYGAMMA_HIGHER_FACTORIALS`. All fast exponents $3 \le p \le 36$ use the
   branchless 6-bit tree reductions `pow6_single` (4-wide over single-word shifts)
   and `pow6_norm`.
2. **Shifted fast path (`shifted_fast`, $-1/4 \le x < 1/2$, $|x| \ge 2^{-24}$):**
   Evaluates $\psi^{(n)}(1 + x)$ via `positive_fast` with reference scale $|x|$
   (skipping shifts or dropping to single words automatically when $1 + x \ge \rho_{\text{trunc}}|x|$
   or $\rho_{\text{dw}}|x|$) and adds the pole term $P = (-1)^{n + 1}n!x^{-s}$,
   which satisfies $|P| > 64|\psi^{(n)}(1 + x)|$.
3. **Reflection fast path (`reflection_fast`, $-63 < x < -1/4$, $|g| \ge 2^{-24}$):**
   Evaluates all $3 \le n \le 35$ inline via `Angle::half_turns` and
   `Angle::sine_cosine_double` (relative error $\le 2^{-72}$ per component,
   `half_turns.md`), 2-way parallel double-word Horner on `POLYGAMMA_HIGHER_COTANGENT`,
   and precomputed $\pi^{n + 1} = 2^{-(n + 1)}(2\pi)^{n + 1}$ from
   `POLYGAMMA_HIGHER_POWERS` on $|g| > 1/4$, sharing a single hardware division
   $1/(\sin\pi|g|\cos\pi|g|)$ across $\tan$ and $\cot$ on $|g| \le 1/4$.
4. **Binary32 fast path (`fast_real32`):** Evaluates all three regions in
   single-word binary64 with 4-wide `pow6_single`, early Hurwitz truncation at
    $\rho_{\text{trunc}, 32}$ ($\rho_{\text{trunc}, 32}^{s} \ge 64\cdot 2^{40}$),
    and 2-way Estrin ($J = 11$), guarding $|v| \ge 3 \cdot 10^{38}$ before
    narrowing. The arguments of the positive batch and their integer shifts
   are multiples of $2^{-37}$ below $2^{7}$, so each is exact in binary64.

### Conditioning of the real reflection

For even $n$, the reflected terms have equal signs when $g>0$, hence
$S_{n}=|\psi^{(n)}(x)|$. At a half-integer the cotangent derivative vanishes
and the positive-argument bound applies. Otherwise the only possible
cancellation is $-1/2<g<0$. Put $s=n+1$, $h=1/2-|g|$, and $a=1-x$. Pair
the poles on either side of the nearest half-integer. The differences
have the same sign, so integrating the derivative of $t^{-s}$ between the
two nearest poles' distances and using convexity gives
$|T_n(g)|\ge\Gamma(s)2^s(4sh)$. Meanwhile the first Hurwitz term and its
integral give $|\psi^{(n)}(a)|\le\Gamma(s)a^{-s}(1+a/(s-1))$.

If $h\ge2^{-42}$, use $a\ge5/4$; otherwise $h\ge2^{-54}$ by the spacing of
the binary64 inputs on $x<-1/4$, and $a\ge3/2-2^{-42}$. These bounds give
$|\psi^{(n)}(a)|/|T_n(g)|<1/4$ at $s=31$ and decrease thereafter: the
upper bound decreases with $a$ and $s$. Thus $S_n/|\psi^{(n)}(x)|<5/3$
for every even $n\ge30$, and the mixed allowance converts to at most twice
its stated number of ULPs of the result. Away from half-integers the same
lower bound for $T_n$ rules out subnormal results in these regions. For the
cold reflection at $36\le n<156$, the tighter separate arithmetic budgets
for `positive_wide` and `cotangent_wide` give less than $2^{-8}$ ULP of the
result before rounding, with the factor $5/3$ included. At $n\ge156$ the
nonzero fractional inputs other than half-integers overflow by the order gate.

For smaller even orders the same ratio is below $1/4$ whenever $g\ge-1/4$
(use $h\ge1/4$ and $a\ge5/4$) or $x\le-512$ (use $h\ge2^{-45}$ from binary64
spacing and $a\ge512$). Both estimates use $s=5$ and monotonicity in $s$.

### Subnormal results near negative roots

In the root intervals $x\in(-m-1/2,-m-1/4)$ for
$0\le m<512$ and even $4\le n\le28$, $\psi^{(n+1)}$ is positive by the positive
even-power sum, so $\psi^{(n)}$ increases strictly. `polygamma_higher.py`
encloses its root between adjacent binary64 arguments in interval arithmetic. Both endpoints
have magnitude above $2^{-96}$ except when the lower endpoint is the
half-integer itself, whose value already has the positive-argument bound.
Monotonicity extends the separation to every other binary64 operand in the
interval, and binary32 operands are a subset. Thus neither format has subnormal
results near negative roots. In the other reflected regions away from
half-integers, the noncancelling pole or the lower bound for $T_{n}$ gives a
magnitude above the normal threshold for both formats. All real subnormal
results at orders $n \ge 3$ are therefore covered by $0.5 + 2^{-5}$ ULP in
binary64 and $0.5 + 2^{-13}$ ULP in binary32, at the exact result on the
respective subnormal grid.

### Tabulated Euler–Maclaurin polynomial

With $t = a^{-2}$,

$$
E_{J}(n,a) = 1 + \frac{n}{2a} + t\sum_{j = 1}^{J} c_{j}t^{j - 1},
\qquad c_{j} = B_{2j}\binom{n + 2j - 1}{2j}.
$$

For positive $a$, expand each fraction in
$v/(1 - e^{-v}) = 1 + v/2 + 2\sum_{k \ge 1}v^{2}/(v^{2} + 4\pi^{2}k^{2})$
in powers of $v^2$ in the Hurwitz Laplace integral. The geometric remainder
has the sign of the first omitted term and is bounded by its magnitude.
After integration this gives the absolute bracket remainder
$|c_{J+1}|a^{-2J-2}$. In particular the exact bracket is at least $1$
by positivity of the fractions. The two cutoffs in `POLYGAMMA_HIGHER_EM`
are at most $9 + \tfrac{5}{8}s$ and $7 + \tfrac{7}{16}s$, respectively.
Adjusting $x + M$ to its rounded high word can lower the effective cutoff by
at most $2u$ relatively. The certificate uses the larger margin $2^{-44}$
and bounds the real remainders by $2^{-62}$ and $2^{-38.25}$, respectively.

The high coefficient words have error at most $u|c_{j}|$, and the first
three pairs at most $2u^2|c_{j}|$. In binary64 the Horner tail $j \ge 4$
uses the high word of $t$, and joins the low word of $c_{3}$. Its error is
at most $128u\sum_{j \ge 4}|c_{j}t^{j}|$: each coefficient incurs one
rounding and traverses at most twelve multiply-adds and twelve roundings of
$t$ relative to the exact square. The remaining three products and the
linear and constant terms use double words. The corrections to $c_{1}$,
$c_{2}$ and $c_{3}$ are bounded by a third of the respective leading term,
and the total absolute correction to $1+n/(2a)$ is below $1/8$.
The product, compensated addition, and coefficient errors in the double-word
part sum to less than $256u^2$.

In binary32 the entire polynomial uses single binary64 words. The shifted
coordinates are exact in binary64 on the fast domain. Batch inversion uses
at most 24 prefix factors, one division, and a reverse pass; an extracted
reciprocal has relative error below $48u$. A power of degree at most 36
propagates at most $36$ reciprocal and $35$ multiplication errors. The
absolute correction and its degree-weighted sum $\sum_{j=1}^{11}j|c_{j}t^{j}|$
are both below $1/4$. The relative error of $t$ is below $98u$, the magnitude
of $n/(2a)$ is less than $1$, and the exact bracket is at least $1$. Thus
perturbing the reciprocal and evaluating the bracket contributes less than
$96u$ of relative error, in addition to the power error, and the factor
multiplication and positive shift sum fit within the remaining budget of
$2048u$.

In the reflected branch, the cotangent expression is a positive sum of
monomials in $\cos(\pi|g|)/\sin(\pi|g|)$ of degree at most 36. Both
trigonometric factors have relative error at most $\epsilon = 2^{-45}$, giving
a relative perturbation of at most $((1 + \epsilon)/(1 - \epsilon))^{36} - 1$,
and the cotangent arithmetic fits the same $2048u$ budget. Each error is
weighted by its own term, so the sum is bounded by the larger relative error
times the sum of magnitudes. For odd orders the reflection sum has conditioning
at most $65/63$ by the dominance bound above, and the shifted path has the same
conditioning bound where its pole and regular terms have opposite signs. The
last binary64 addition incurs at most $u$ relative to that sum of magnitudes
before narrowing.
