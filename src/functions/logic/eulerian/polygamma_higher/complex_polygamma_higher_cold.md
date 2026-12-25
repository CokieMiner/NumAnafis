# Cold high-order paths for complex polygamma

Errors are in ulps of the exact value per component (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers. This file proves
`complex_polygamma_higher_cold.rs`, which dispatches $3 \le n \le 320$ to
`complex_polygamma_higher_wide.rs` and evaluates $321 \le n \le 2^{63} - 1$ off
the real axis via `FixedPower::exponential_wide` so every multi-term sum stays
in `[Wide; 2]` ($> 80$ bits) and rounds once (while every non-orthogonal
component on $y \le \tfrac{1}{2}\sqrt{n + 1}$ satisfies
$\log_{2}(n!|a + iy|^{-s}) > 1185$ and overflows binary64).
`complex_polygamma_higher.py` certifies the remainders, conditioning envelopes,
and error sums (`complex_polygamma_higher.md`).

| Component | Scope | Accuracy |
|---|---|---|
| `RhpHigh` | $x \ge 1/2$, $321 \le n \le 2^{63} - 1$ | $\le 0.5$ ULP $+ 2^{-4}$ ULP($S_{n}$); subnormal $\le 0.75$ ULP $+ 2^{-4}$ ULP($S_{n}$) |
| `pole_line_high`, `half_line_high` | $g = 0$ or $\vert g\vert = 1/2$, $x \le 0$, $0 < y \le \tfrac{1}{2}\sqrt{s}$, $n \ge 321$ | $\le 0.5$ ULP $+ 2^{-4}$ ULP($S_{n}$); subnormal $\le 0.75$ ULP $+ 2^{-4}$ ULP($S_{n}$) |
| `CompleteComplexHigherPolygamma` | $y > 0$, all finite $x$, $3 \le n \le 2^{63} - 1$, outside the wedge | $\le 0.5$ ULP $+ 2^{-3}$ ULP($S_{n}$); subnormal $\le 0.75$ ULP $+ 2^{-4}$ ULP($S_{n}$) |
| `CompleteComplexHigherPolygamma`, near the positive real axis | $x \ge 1/2$, $n \ge 321$, $y \le 2^{-59}x/(n + 1)$ (rounded cutoff) | Both coordinates: $\le 0.5 + 2^{-3}$ ULP in binary64 and $\le 0.5 + 2^{-28}$ ULP in binary32, including subnormals |
| `lhp_high`, near a nonpositive integer or negative half-integer | $n \ge 321$, $0 < y \le 2^{-60}/(n + 1)$ (rounded cutoff) | The same bounds for the reflected coordinate; exact signed overflow for the pole coordinate |
| `lhp_high`, near the negative real axis off integers and half-integers | $n \ge 321$, $x < 1/2$, $0 < \vert g\vert < 1/2$, $0 < y < 1$, $(n + 1)2^{24}y \le \vert g\vert$ | Exact signed overflow on both coordinates |
| `HalfLineFourier` | $x = 1/2$, $y \ge n/8 + 9$ for $n \ge 3$ or $y \ge 9$ for $n = 1, 2$, real coordinate for odd $n$ and imaginary for even $n$ | At most $0.5 + 2^{-5}$ ULP in binary64 (also subnormal), $0.5 + 2^{-28}$ ULP in binary32 |

## Right-half-plane high-order evaluation ($x \ge 1/2$, $y > 0$, $n \ge 321$)

**Near the real axis.** The rounded cutoff ensures $s y/x \le 2^{-58}$.
For $t=y/(x+k)$ the real and imaginary parts of $(1+it)^{-s}$ agree with
$1$ and $-st$ respectively within relative error $2^{-113}$. In the
binomial series consecutive absolute terms have ratio at most $(s+1)t$,
and the first omitted terms have degree two and three respectively. The
leading contribution to each coordinate has the same sign for every $k$,
so the summed relative errors obey the same bound. Thus
`CompleteComplexHigherPolygamma` uses $\psi^{(n)}(x)$ for the real coordinate
and $y\psi^{(n+1)}(x)$ for the imaginary coordinate. `scaled_positive_complete`
applies $y$ before rounding or overflow (`polygamma_higher_cold.md`). The
Taylor correction costs less than $2^{-60}$ ULP in addition to the binary64
real-kernel bound; narrowing contributes less than $2^{-28}$ binary32 ULP
before the final rounding.

1. **Asymptotic region ($|z| \ge R_{n} = 9 + \tfrac{11}{32}s$):**
   `ComplexEm::<32>` (`complex_polygamma_higher_wide.md`) and
   `FixedComplexScale` (`FixedPower::exponential_wide`, `complex_power_fixed.md`)
   evaluate $(-1)^{n + 1}\Gamma(n)z^{-n}E_{32}(n, z)$ in 1216-bit fixed point
   (including `near_quarter_wide` when one component is finite while the other
   overflows).
2. **Bridged region ($321 \le n < 16384$, $|z| < R_{n}$):**
   `BridgedComplexUnit` supplies $> 85$ bits of the unit factor $U$
   in `[Wide; 2]` to `FixedComplexScale` for $(-1)^{n + 1}\Gamma(s)z^{-s}U$.
3. **High-order direct Hurwitz window ($n \ge 16384$, $|z| \le \tfrac{1}{2}\sqrt{s}$):**
   Since $x \ge 1/2$ implies $|z + k|^2 \ge |z|^2 + k + k^2$,
   $\sum_{k \ge 1}|z/(z + k)|^{s} < 0.0186$ ($|U| > 0.981$) and the $k \ge 6$
   tail is below $2^{-120}$ (`complex_polygamma_higher.py`), evaluated by at
   most 5 `FixedPower::exponential_wide` ratios in `DirectHurwitzUnit` (0 when
   $64|z|^2 < s$, where $\sum_{k \ge 1}|z/(z + k)|^{s} < 2^{-91}$). On the
   remaining wedge $\tfrac{1}{2}\sqrt{s} < |z| < R_{n}$,
   $S_{n}(z) \ge 16384!\thinspace R_{16384}^{-16385} > 2^{1130} \gg \Omega$
   and `RhpHigh` returns `None`. For a direct right-half-plane input,
   `CompleteComplexHigherPolygamma` resolves the near-real strip, and
   `ComplexWedgeOverflow` resolves components that pass the Hurwitz sign tests
   (`complex_polygamma_overflow.md`). The upper half-line Fourier formula also
   applies inside the wedge.

In the bridged and direct regions, when $x = y$ and $n$ is odd, the first
Hurwitz term has phase $-s\pi/4$, a multiple of $\pi/2$. The component where
that term is zero comes from $\psi^{(n)}(w)$ at $w = z + 1$, without scaling it
relative to the first term. The other component uses the full sum except in
the unshifted direct region, where the first term dominates and necessarily
overflows: from $(s-1)! \ge ((s-1)/e)^{s-1}$ and $|z|^2 \le s/3$,
its magnitude exceeds $2^{s-1}/\sqrt{s/3}$, since $(s-1)/(e\sqrt{s/3}) > 2$.

The direct sum is also used for $w$ if the shift crosses the direct cutoff.
Indeed the squared-modulus test implies $|z|^2 \le (1 + 2^{-50})s/4$ after
rounding, hence $|w|^2 = |z|^2 + \sqrt{2}|z| + 1 < s/3$ for $s \ge 16385$.
Since $\operatorname{Re} w \ge 3/2$, each shifted ratio in magnitude is bounded
by $(1 + 3(k^2 + 3k)/s)^{-s/2}$, and the $k \ge 6$ tail is below $2^{-110}$
(`complex_polygamma_higher.py`). When $64|w|^2 < s$, the original $2^{-91}$
skip bound still applies. The truncation errors relative to the shifted
leading term fit the existing mixed allowance for $z$.

On $x = 1/2$ in the upper Fourier region $y \ge n/8 + 9$ ($y \ge 9$ for
$n = 1, 2$), the reflection coordinate ($2\operatorname{Re}\psi^{(n)}$ for odd
$n$, $2i\operatorname{Im}\psi^{(n)}$ for even $n$) is evaluated independently
by `HalfLineFourier` (`complex_polygamma_fourier.md`).

## Reflection, exact pole lines, and common-exponent scaling ($x < 1/2$, $y > 0$, $n \ge 321$)

### Near-real overflow off integers and half-integers

For $x < 1/2$, $0 < |g| < 1/2$, $0 < y < 1$, and $s\cdot 2^{24}y \le |g|$
($s = n + 1 \ge 322$, so $st = sy/|g| \le 2^{-23.99}$ after rounding $s$), both
coordinates overflow with exact signs: $(+\infty, \operatorname{copysign}(\infty, -g))$
for odd $n$ and $(\operatorname{copysign}(\infty, -g), +\infty)$ for even $n$.

Write $\sigma = \operatorname{sign}(g)$, $a_{1} = |g| < 1/2$, and
$a_{2} = 1 - |g| \in (1/2, 1)$ for the distances to the two nearest poles (for
$0 < x < 1/2$ there is no pole at $x - 1$, so only the $a_{1}$ pole enters at
distance below $1$). Expanding $(g + iy)^{-s} = g^{-s}(1 + i\sigma t)^{-s}$
gives leading real and imaginary terms of $(-1)^{n + 1}n!(g + iy)^{-s}$ equal to
$n!a_{1}^{-s}$ and $-\sigma(n + 1)!a_{1}^{-s - 1}y$ for odd $n$, and
$-\sigma n!a_{1}^{-s}$ and $+(n + 1)!a_{1}^{-s - 1}y$ for even $n$. When the
second nearest pole at distance $a_{2}$ is present, its leading term reinforces
the non-cancelling coordinate and opposes the cancelling coordinate (imaginary
for odd $n$, real for even $n$). Combining the two binomial series term by term
gives

$$
\sum_{k = 0}^{\infty} (-1)^{k}\binom{s + 2k - 1 + \delta}{2k + \delta} y^{2k + \delta}\bigl(a_{1}^{-s - 2k - \delta} - a_{2}^{-s - 2k - \delta}\bigr)
$$

(with $\delta = 1$ for odd $n$ imaginary and $\delta = 0$ for even $n$ real).
Because $a_{1} < a_{2}$, Cauchy's mean value theorem gives
$(a_{1}^{-s - 2k - \delta} - a_{2}^{-s - 2k - \delta})/(a_{1}^{-s - \delta} - a_{2}^{-s - \delta}) \le \frac{s + 2k + \delta}{s + \delta}a_{1}^{-2k}$,
so the $k \ge 1$ tail is below $(st)^{2} < 2^{-47}$ times the $k = 0$ term.

Since every binary64 operand with $x < 1/2$ and $|g| < 1/2$ has
$\varepsilon = 1/2 - a_{1} \ge 2^{-54}$, the pair difference satisfies
$a_{1}^{-s - \delta} - a_{2}^{-s - \delta} \ge 4(s + \delta)\varepsilon\thinspace 2^{s + \delta} > 2^{-44}\cdot 2^{s + \delta}$.
Every remaining pole and the reflected right-half-plane sum lie at distance at
least $1$, contributing at most $2^{-s} \le 2^{-322}$ relative to $a_{1}^{-s}$
(hence below $2^{-270}$ of the pair difference). Even at the least positive
subnormal $y = 2^{-1074}$ and $n = 321$, the leading cancelled coordinate
exceeds $321!\cdot 2^{322}\cdot 2^{-44}\cdot 2^{-1074} > 2^{1416} \gg \Omega$,
so both coordinates overflow with the sign of the nearest pole.

### Upper and bridged Fourier windows

For $y \ge \tfrac{1}{8}n + 9$ (`FourierLhpHigh`) and for $321 \le n < 16384$
with $\tfrac{1}{2}\sqrt{s} < y < \tfrac{1}{8}n + 9$ (`BridgedFourierLhp`),
evaluation dispatches to `complex_polygamma_fourier.md`, combining
$(-1)^{n}\overline{\psi^{(n)}(1 - x + iy)}$ with `QTermFixed` or
`q_window_wide` (`complex_polygamma_higher_wide.md`). Below
$y \le \tfrac{1}{2}\sqrt{s}$, evaluation stays on the Hurwitz split where
$|T_{n}(g + iy)| \ge 0.089\thinspace n!|g + iy|^{-s}$; bases $(x, y)$ pass at
shift $0$ to `FixedPower::exponential_wide` so subnormal imaginary parts down
to $2^{-1074}$ retain full precision.

### Integer and half-integer vertical lines

At $z = -m + iy$ ($g = 0$) and $z = -m - 1/2 + iy$ ($|g| = 1/2$, $m \ge 0$
integer), $(iy)^{-s}$ or $T_{n}(\pm 1/2 + iy)$ vanishes on one coordinate axis,
giving an exact pole-free component:

$$
\operatorname{Im}\psi^{(n)}(z) = \operatorname{Im}\psi^{(n)}(1 - x + iy) \quad (\text{odd } n), \qquad
\operatorname{Re}\psi^{(n)}(z) = \operatorname{Re}\psi^{(n)}(1 - x + iy) \quad (\text{even } n).
$$

This component is evaluated directly by a single unshifted `RhpHigh` call,
preserving full relative precision down to $y = 2^{-1074}$ even when the
orthogonal pole-scaled component overflows or requires negative exponent shifts.
At $y \le 2^{-60}/s$, the pole-free coordinate instead uses the near-real
formula at $1 - x$ with its exact low word. For integer $x$ the pole has an
exact phase, and the other summands have total magnitude relatively less than
$2\sum_{k \ge 1}(y/k)^{s}$. At a half-integer the two nearest terms have equal
leading values in the pole coordinate: $2\Gamma(s)2^{s}$ in magnitude for odd
$n$, and $2y\Gamma(s + 1)2^{s + 1}$ for even $n$, with relative Taylor errors
below $2^{-113}$. Each remaining term has the same sign in that coordinate by
the near-real binomial estimate; the latter leading magnitude exceeds
$2^{1400}$ at the least positive binary64 $y$ and even $n \ge 322$, so the pole
coordinate always overflows.

On integer lines, for $n \ge 16384$ this overflow sign still holds up to
$y^{2} \le s/4$, with rounding. All other pole terms together have magnitude at
most twice the integral-bounded decreasing sum of $(1 + 4k^{2}/s)^{-s/2}$,
$k \ge 1$, in units of the pole magnitude. The first term plus its integral is
bounded by $(1 + 4/s)^{-s/2}(1 + (s/4 + 1)/(s - 2))$ using the tail bound of
`complex_polygamma_overflow.md`; twice this is less than $1/2$, and the leading
magnitude exceeds the wedge Stirling lower bound. The pole-free coordinate is
obtained from the ordinary or wedge right-half-plane kernel with conjugation
and reflection parity applied (or directly from the near-real strip when the
reflected argument lies there).

### Pole diagonals and common power-of-two scaling

- **Pole diagonals:** For $y = |g| > 0$, $|g| < 1/2$, and odd $n$, the nearest
  pole's phase is an integer multiple of $\pi/2$ because $s$ is even. The
  vanishing coordinate is real when $s \equiv 2 \pmod 4$ and imaginary when
  $s \equiv 0 \pmod 4$. In the central strip that coordinate is taken from the
  unshifted value of $\psi^{(n)}(1 + z)$; for $x < -1/2$ it is the sum of the
  three regular right-half-plane values in the reflection split. The common
  shift for that coordinate uses the nearest remaining pole, at distance
  $|1 - |g| + iy|$, independent of the vanished term's magnitude, while the
  other coordinate uses the original common shift.
- **Common power-of-two scaling (`sum_shift`):** Whenever multiple terms are
  combined ($g = 0$ pole component, $-1/2 < x < 1/2$ shift, or $x \le -1/2$
  3-piece right-half-plane split), `sum_shift` computes
  $\log_{2}(n!|a + iy|^{-s})$ from double-word `Gamma::lgamma` and
  `Reduction::extended_sum`. Converting the two log words separately to
  integers loses less than two binades to truncation and avoids rounding the
  exponent on the binary64 grid. The resulting integer shift
  $\sigma \in (-2^{75}, 1600]$ places the dominant term near $2^{500}$ when its
  estimated exponent leaves $[-900, 900]$ and the shift is not capped. The two
  summands $2^{32}\lfloor\sigma/2^{32}\rfloor$ and $\sigma \bmod 2^{32}$ are
  exact binary64 integers; `FixedPower::exponential_wide` accumulates both
  against $\ln 2/\pi$, applying $2^{\sigma}$ without losing the low bits of
  $\sigma$. When removing the shift, an exponent above $4000$ already overflows
  every nonzero binary64 component of the scaled sum.
