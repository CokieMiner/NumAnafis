# High-order complex polygamma near overflow

This file proves `complex_polygamma_overflow.rs`, which certifies exact signed
overflow in the $n \ge 16384$ super-overflow wedge
$\tfrac{1}{2}\sqrt{s} < |z| < R_{n} = 9 + 11s/32$ ($s = n + 1$, $z = x + iy$,
$y > 0$, unit roundoff $u = 2^{-53}$). Conjugation restores $y < 0$; Fourier
reflection and pole windows are proved in `complex_polygamma_fourier.md`, and
all constants are certified in `complex_polygamma_higher.py`.

| Region (rounded cutoffs) | Method | Guarantee |
|---|---|---|
| $s \le 32768$, $x \ge y/256$, $y^2 \le 4096s$, or $y < 3s/16$ with $x \ge y/1024$ or $y^2 \le 65536s$ | Direct normalized Hurwitz sum (48 / 256 / 2048 / 8192 shifts) | Exact signed overflow if sign test clears |
| $x = y$, odd $n$ | Shifted sum at $z + 1$ for orthogonal axis | Exact signed overflow on the leading axis, and on the other if its sign test clears |
| Direct sum, $s \le 2^{40}$ and absent or negligible Fourier correction | Two-word complex integer powers in a shared power-of-two scale | Exact signed overflow if sign test clears |
| One- or two-sided direct sum without Fourier correction, small coordinate fallback | `direct_overflow` with each term evaluated in final orientation | Exact signed overflow if sign test clears |
| $-1/2 \le x < y/1024$, $y \ge 3s/16$ | Normalized Euler–Maclaurin (`steep_em`, 32 or 160 terms) | Exact signed overflow if sign test clears |
| $-1/2 \le x < y/1024$, $65536s < y^{2}$, $y < 3s/16$ | Geometric test (`steep_geometric`) $\to$ 16th-order difference (`steep_differences`, $\vert 1 - q\vert L \ge 20$) | Exact signed overflow if sign test clears |
| Steep strip at any height, $L = y/\sqrt{s} \le 3072$ | Extended direct sum (32760 shifts) | Exact signed overflow if sign test clears |
| One-sided steep strip, $y < 3s/16$, $L > 3072$, $\max(x/L, \vert\delta\vert L) \le 64$ | Demodulated Gauss–Legendre quadrature (`resonant_hurwitz`) | Exact signed overflow if sign test clears |
| One-sided steep strip, $3072 < L \le 32768$, $s \le 2^{40}$, absent or negligible Fourier correction | Extended integer-power sum (393216 shifts) | Exact signed overflow if sign test clears |
| Reflected LHP wedge (`reflected_wedge_overflow`) | Combined Hurwitz + normalized Fourier correction | Exact signed overflow if sign test clears |

A coordinate for which no applicable sign test succeeds returns NaN.

## Normalization and overflow scale

Write $F(t) = (z/(z + t))^{s}$ and $b = e^{-is\arg z}$. Dividing out
$A = \Gamma(s)|z|^{-s}$ leaves the normalized Hurwitz sum

$$
H(z) = b\sum_{k = 0}^{\infty}F(k), \qquad \psi^{(n)}(z) = (-1)^{n + 1}A\thinspace H(z).
$$

Because $|z| < 0.3445s$ (including the shift $z + 1$ and rounding), Stirling's
lower bound gives $A > 2^{1546}$ for $s \ge 16385$ and $A > 2^{3098}$ for
$s \ge 32769$. The normalized thresholds for binary64 overflow are therefore
below $2^{-522}$ and $2^{-2074}$, respectively; binary32 thresholds are
smaller. The comparison margins below account for these thresholds as well as
arithmetic and truncation.

Each coordinate is tested independently; `wedge_phase` forms the phase of $b$
by subtracting conjugate logarithms in `FixedPower` (`complex_power_fixed.md`)
without exponentiating $\Gamma(s)$. It extracts the residual from a quarter
turn and reuses the 20-term exponential and four doubling steps of the
steep-angle kernel. Its scaled argument is at most
$(33\pi/128 + 2^{-100})/16$, well within the bound used for
`steep_differences`. When the residual is below $2^{-58}$ radians, the
fixed-point near-quarter evaluation instead preserves the small coordinate:
the real exponent is exactly zero, the dominant component differs from $\pm 1$
by less than $2^{-115}$, and the error of the minor component is below
$2^{-104}$ by the relative near-quarter bound. Combining the reduction and
exponential errors, $|b - \hat b| < 2^{-90}$.

## Direct and two-sided Hurwitz sign tests

At the first omitted offset $k \ge 1$ ($w = z + k$), $|w + t|^{2} \ge |w|^{2} + 2(\operatorname{Re} w)t$
bounds the remaining decreasing tail by

$$
\left|\frac{z}{w}\right|^{s}\left(1 + \frac{|w|^{2}}{(s - 2)\operatorname{Re} w}\right).
$$

The implementation tests against the larger computed coordinate of the first
omitted ratio times $4$ ($x \ge y$, up to 48 shifts), $16$ ($y/16 \le x < y$,
up to 256 shifts), or $4(1 + |w|^{2}/(s\operatorname{Re} w))$ (up to 2048,
8192, 32760, or 393216 shifts). Each multiplier exceeds $\sqrt{2}$ times the exact
parenthesis to absorb rounding and ratio error.

- **Magnitude envelopes:** The linear bound (when $x/y$ is bounded below) or
  Gaussian integral $\int_{0}^{\infty}(1 + t^{2}/|z|^{2})^{-s/2}\thinspace dt$
  caps $\sum |F(k)|$ at $128$ (up to 2048 shifts), $512$ (up to 8192 shifts),
  and $4096$ (up to 32760 shifts, $L \le 3072$). For the last bound the integral
  in units of $L$ is at most $\sqrt{s\pi}\Gamma((s-1)/2)/(2\Gamma(s/2))$ times
  $|z|/y \le \sqrt{1 + 2^{-19}}$. For $-1/2 \le x < 0$, shift the denominator
  by $x$ inside the integral and use $|z|^{s}/y^{s} \le e^{1/(8L^{2})}$;
  at most two endpoints of magnitude at most one are needed. The integrand
  $(1 + v^2/s)^{-s/2}$ decreases with $s$, so the certificate uses $s = 32769$.
  Two-sided sums (`lower_wedge_overflow`) sum $\pm k$ from the nearest pole
  $g + iy$, add both tail bounds, and double the margin.
- **Sign margins:** Unsaturated `FixedPower` ratios have error below $2^{-55}$
  of their modulus (saturated ratios omit $< 2^{-1400}$). Including `Wide`
  accumulation and comparison rounding, the error stays below `WEDGE_MARGIN`
  $= 2^{-43}$ ($\le 2048$ shifts), `LONG_SUM_MARGIN` $= 2^{-41}$ ($8192$ shifts),
  and $16\cdot 2^{-41} = 2^{-37}$ ($32760$ shifts).
- **Exact diagonal:** When $x = y$ and $n$ is odd, the leading term lies
  exactly on one axis and dominates the tail ($< 1/4$). The orthogonal
  axis is tested using the shifted sum at $z + 1$.
### Integer-power retry

$(z + k)^{-s}$ is evaluated with `Wide::complex_reciprocal` and
`Wide::complex_power`. The two-word shift costs at most $2u^2(|x| + |k|)$,
which is at most $6u^2|z + k|$ for the evaluated offsets (either $xk \ge 0$,
or $|x| \le 1/2$ and $|k| \ge 1$). The reciprocal has modulus error below
$32u^2$. Unrolling the squarings as $s - 1$ products bounds the total
relative-to-modulus error by $64su^2$ for $s \le 2^{40}$.

Scaling by a power of two puts the largest leading coordinate in $[1, 2)$, so
the exact leading modulus in these units is between $1/2$ and $3$. The same
tail bounds apply. Up to $L = 3072$, at most $65520$ additions, a modulus sum
below $3 \cdot 8192$, and an omitted Fourier correction bounded by $2^{-97}$
in these units give error below $s2^{-85}$. For $L \le 32768$ the one-sided
envelope is below $65536$ before the factor of $3$, and at most $393216$
additions give error below $s2^{-82}$. The omitted tail at the final shift is
below $s2^{-83}$ by the Gaussian envelope evaluated at $s = 32769$ and
$L = 32768$. The comparison uses twice the arithmetic allowance in each strip
to leave slack for rounding and the overflow threshold.

### Small-coordinate retry (`direct_overflow`)

In the direct sum without a Fourier correction, the retry uses the same
offsets and tail formula, with a limit of 64 instead of 48 when $x \ge y$. It
evaluates $bF(k)$ by combining the two conjugate logarithms of $z$ with the
logarithm of $z + k$ before exponentiation. Each component so obtained has
relative error below $2^{-52}$ from `exp_from_window`, `Angle::sine_cosine`,
and the `Wide` product, plus the absolute phase reduction error bounded by
$2^{-106}|F(k)|$ (`complex_power_fixed.md`, `sine.md`).

The near-quarter branch has the same error allowance, using the cubic
remainder of the sine or quadratic remainder of the cosine there. Saturation
at the small end costs less than $2^{-1400}$ per term. The one- or two-sided
magnitude envelope is below $8192$, so absolute phase and saturation errors
sum to less than $2^{-92}$. The at most $65520$ `Wide` additions cost less
than $65520 \cdot 64u^{2}$ times the computed coordinate magnitude sum. With
the rounding of the magnitude sum and the comparison, the margin $2^{-49}$
times that sum plus $2^{-88}$ leaves more than $2^{-89}$ of normalized
magnitude in each certified coordinate, enough to overflow after
multiplication by $A$.

## Steep-angle tests (`complex_polygamma_steep.md`)

On $-1/2 \le x < y/1024$ with $y^{2} > 65536s$ (one-sided, $s \ge 32769$),
`ComplexHigherPolygamma::steep_overflow` runs the overlapping steep-angle
cascade proved in `complex_polygamma_steep.md`: Euler–Maclaurin (`steep_em`,
32 / 160 terms), the first-order geometric test (`steep_geometric`), the
16th-order backward difference expansion (`steep_differences`,
$|1 - q|L \ge 20$), and demodulated 12-point Gauss–Legendre quadrature
(`resonant_hurwitz`, $L > 3072$, $\max(x/L, |\delta|L) \le 64$).

## Combined reflected wedge (`reflected_wedge_overflow`)

On the left half-plane, set $w = 1 - \bar z$ and work in units of
$A = \Gamma(s)|w|^{-s}$ after negating the real coordinate of the Fourier
correction (restored on exit). Because the Gaussian envelope bounds
$\sum_{j \ge 0}|w/(w + j)|^{s} < 2^{32}$ everywhere in the wedge, any Fourier
coordinate clearing $2^{33}$ after subtracting its $2^{-40}$ scale error
certifies overflow immediately. Otherwise the Fourier correction and its
$2^{-40}$ scale allowance enter `overflow_components` alongside the Hurwitz
sum (and are scaled by $|1 - q|^{2}$ in `steep_geometric`). All bounds and
margins are certified in `complex_polygamma_higher.py`.
