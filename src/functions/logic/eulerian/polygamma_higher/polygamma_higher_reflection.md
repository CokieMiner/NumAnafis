# Real reflection for higher polygamma orders

| Scope, $x < -1/4$ | binary64 | binary32 |
|---|---|---|
| Odd $n \ge 3$, off the poles | $0.5 + 2^{-5}$ ULP | $0.5 + 2^{-13}$ ULP |
| Even $4 \le n \le 34$, $0 < g < 1/2$ | $0.5 + 2^{-5}$ ULP | $0.5 + 2^{-13}$ ULP |
| Even $4 \le n \le 34$, $-1/2 < g < 0$ | $0.5 + 2^{-4}$ ULP | $0.5 + 2^{-10}$ ULP |
| Even $n \ge 36$, off the poles and half-integers | $0.5 + 2^{-8}$ ULP | $0.5 + 2^{-13}$ ULP |
| Even $n \ge 4$, half-integers | Positive-argument bound | Positive-argument bound |

The exact reflection and its signs are given in `polygamma_higher.md`
($u = 2^{-53}$):

$$
V = \psi^{(n)}(1 - x), \qquad
T = -\pi\frac{d^{n}}{dx^{n}}\cot(\pi x), \qquad
S = |V| + |T|.
$$

At a half-integer and even $n$, the odd polynomial in $\cot(\pi x)$ vanishes
exactly. Poles and exact overflow gates are handled before the cold reflection.

## Tabulated reflection and its dispatch

`cotangent_fast` obtains $(\sin\pi|g|, \cos\pi|g|)$ as normalized double words
within $2^{-72}$ relative error per component from `Angle::sine_cosine_double`
(`half_turns.md`), and evaluates the normalized derivative polynomial from
`POLYGAMMA_HIGHER_COTANGENT`, by two-way Horner on $\tan^2(\pi|g|)$ for
$|g| \le 1/4$ and on $\cot^2(\pi|g|)$ otherwise. All coefficients and powers
are nonnegative, so termwise relative input and arithmetic errors bound the
relative error of the sum. `polygamma_higher.py` bounds the combined error
before final rounding by $2^{-5.62}uS$ in binary64 (giving $0.5 + 2^{-5}$ ULP
on even $0 < g < 1/2$ where $S = |V + T|$ and on odd orders via the dominance
bound in that certificate).

For an even order, the fast binary64 path returns its own result only when
the rounded leading-word difference exceeds $3/4$ of the larger term (or at an
exact half-integer). In that region, $S/|V + T| < 2$, including the error in
the test, so the pre-rounding error is at most
$2 \cdot 2^{-5.62} = 2^{-4.62} < 2^{-4}$ final-result ULPs (giving
$0.5 + 2^{-4}$ ULP). Binary32 uses the single-word bounds in
`polygamma_higher.md` and switches to the binary64 evaluation if the
difference is within $1/4$ of the larger term: the remaining fast path has
$S/|V + T| < 8$. The certificate includes this factor in the error budget
before narrowing.

## Wide reflection and root cancellation

`cotangent_wide` forms the same nonnegative polynomial in `Wide` using the
table or the recurrence induced by differentiating $\cot\theta$ with
$\frac{d}{d\theta}\cot\theta = -(1 + \cot^2\theta)$, obtaining $\sin(\pi|g|)$
and $\cos(\pi|g|)$ from `Beta::sin_cos_pi_wide` (`complex_beta_series.md`).
Folding to $[0, \pi/4]$ and summing 14 circular Taylor terms bounds the
omitted cosine term by $(\pi/4)^{28}/28!$. The sine remainder has one more
power of the reduced argument, so the bound is relative even when one
circular component tends to zero. With the double-word accumulation and at
most $156$ factors of the circular values, the error in $T$ is below
$2^{-90}|T|$. The positive argument in `positive_wide` has the Euler–Maclaurin
error from `polygamma_higher_cold.md`; the combined pre-rounding error is
below $2^{-64}S$.

On $-1/2 < g < 0$ for even $n \le 34$, the exponent test selects the
integer-limb reflection when the computed residual's exponent is at least four
below the maximum. If the test does not select it, the computed residual is at
least $1/16$ of the larger term's magnitude, so $S/|V + T| < 33$ and
`polygamma_higher.py` certifies a pre-rounding error below $2^{-6}$
final-result ULPs (giving $0.5 + 2^{-6}$ ULP, well within $0.5 + 2^{-4}$ ULP).
In the root path, the $2^{-70}S$ separation in `polygamma_higher.md` and the
$2^{-220}S$ absolute error in `polygamma_reflection.md` give a bound of
$0.5 + 2^{-97}$ final-result ULP in binary64. Narrowing the binary64 results
in this region adds less than $2^{-27}$ ULP to the binary32 rounding. The
conditioning bound for even $n \ge 36$ and the subnormal bounds are in
`polygamma_higher.md`.
