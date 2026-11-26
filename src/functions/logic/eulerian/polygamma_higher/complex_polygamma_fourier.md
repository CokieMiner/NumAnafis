# Fourier reflection for high-order complex polygamma

This file proves `complex_polygamma_fourier.rs`, covering Fourier $q$-series
reflection, scaled harmonic windows, and the direct half-line coordinate for
$n \ge 321$ (and the upper half-line $y \ge 9$ for $n = 1, 2$). Bounds are per
component in ULPs of the exact value ($u = 2^{-53}$, $u_{32} = 2^{-24}$);
constants and error budgets are certified in `complex_polygamma_higher.py`.

| Component | Scope | Accuracy |
|---|---|---|
| `half_line_fourier` | $x = 1/2$, $y \ge n/8 + 9$ ($y \ge 9$ for $n = 1, 2$), reflection coordinate | $\le 0.5 + 2^{-5}$ ULP (including subnormals); $\le 0.5 + 2^{-28}$ ULP (binary32) |
| `fourier_lhp_high` | $x < 1/2$, $n \ge 321$, $y \ge n/8 + 9$, outside wedge | $\le 0.5$ ULP $+ 2^{-3}$ ULP($S_{n}$); subnormal $\le 0.75$ ULP $+ 2^{-4}$ ULP($S_{n}$) |
| `bridged_fourier_lhp` | $x < 1/2$, $321 \le n < 16384$, $\sqrt{s}/2 < y < n/8 + 9$ | $\le 0.5$ ULP $+ 2^{-3}$ ULP($S_{n}$); subnormal $\le 0.75$ ULP $+ 2^{-4}$ ULP($S_{n}$) |
| `lower_fourier_lhp`, `fourier_wedge` | $x < 1/2$, $n \ge 16384$, $y > \sqrt{s}/2$ | Exact signed overflow on certified coordinates (`complex_polygamma_overflow.md`) |
| `pole_window_overflow` | $x < 1/2$, $n \ge 16384$, $0 < y \le \sqrt{s}/2$ | Exact signed overflow on certified coordinates |

## Decomposition

With $s = n + 1$, $w = 1 - \bar z = (1 - x) + iy$, and
$g = x - \operatorname{round}(x) \in [-1/2, 1/2]$, reflection splits the left
half-plane into a regular right-half-plane term and a 1-periodic Fourier series:

$$
\psi^{(n)}(z) = (-1)^{n}\overline{\psi^{(n)}(w)} + T_{n}(g + iy),
\qquad
T_{n}(g + iy) = (2\pi)^{s}i^{s}\sum_{k = 1}^{\infty}k^{n}q^{k},
\qquad
q = e^{2\pi i(g + iy)}.
$$

- **Upper Fourier strip ($y \ge n/8 + 9$):** Every term $k \ge 2$ is below
  $2^{-81.5}$ of $k = 1$, so `q_term_fixed` keeps only the leading harmonic
  (plus $k = 2$ on quarter lines $|g| = 1/4$). The term
  $s\ln(2\pi) = s\bigl(\ln(2(\pi_{h} + \pi_{l})) + \varepsilon_{\tau}\bigr)$
  passes the doubled `PI` pair as base into `FixedPower::exponential_wide`
  (`complex_power_fixed.md`) and adds the precomputed residual
  $\varepsilon_{\tau}$ (`POLYGAMMA_HIGHER_LOG_TAU_CORRECTION`), while
  $q = i^{4(g + iy)}$ uses the exact quarter-turn logarithm of $i$.
- **Half-line ($x = 1/2$):** Reflection gives $\overline{z} = 1 - z$, so
  $2\operatorname{Re}\psi^{(n)}(z) = T_{n}(z)$ for odd $n$ and
  $2i\operatorname{Im}\psi^{(n)}(z) = T_{n}(z)$ for even $n$. Every harmonic
  lies on that single axis ($q = -e^{-2\pi y}$), and `half_line_fourier`
  scales `q_term_fixed` by $1/2$ in `Wide` before one final rounding.
- **Bridged window ($321 \le n < 16384$, $\sqrt{s}/2 < y < n/8 + 9$):**
  `bridged_fourier_lhp` combines an uncapped `rhp_high` call with
  `q_window_wide` (`complex_polygamma_higher_wide.md`), avoiding multi-pole
  cancellation in the Hurwitz split.
- **Super-overflow wedge ($n \ge 16384$):**
  - On $y > \sqrt{s}/2$, `lower_fourier_lhp` tests the dominant side first:
    `fourier_window_overflow` when $1 - x \ge 7y/16$, `complex_wedge_overflow`
    when $-1/2 \le x < 1/2$, or `lower_wedge_overflow` when $x < -1/2$ and
    $1 - x < 7y/16$. Any unresolved coordinate with $|w| < R_{n} = 9 + 11s/32$
    falls back to `fourier_wedge`, which puts the normalized Fourier window
    and Hurwitz sum into common units of $\Gamma(s)|w|^{-s}$.
  - On $0 < y \le \sqrt{s}/2$, `pole_window_overflow` evaluates the 11-term
    nearest-pole window $-5 \le k \le 5$ ($k \ge m = \operatorname{round}(x)$)
    in units of $\Gamma(s)|g + iy|^{-s}$.

## Cancellation and signs

### Independent rescaling

Positive fixed-exponential saturation is detected at $e \ge 1988$: the proxy
has exponent $2048$ before multiplication by a trigonometric factor of
magnitude at least $2^{-60}$, and smaller factors are folded into the
exponential first. When saturation occurs, the reflected term and any competing
saturated Fourier harmonic are re-evaluated separately with individual shifts
toward $2^{500}$: the reflected shift is based on $\Gamma(s)|w|^{-s}$, and each
harmonic shift on the unclamped real exponent `FixedPower::real_exponent_wide`
of $(2\pi)^{s}k^{n}e^{-2\pi ky}$. Both shifted results retain their exact
128-bit binary exponent offsets so `add_shifted_round` compares and combines
competing overflows without truncating exponents to 64 bits (including the band
$11s/32 \le |w| < s/e$ where both terms can exceed $2^{2^{63}}$). Unsaturated
coordinates remain at their original scales so rescaling cannot erase a smaller
component. Whenever the reflected components have exponents at most $1024$, a
saturated harmonic already dominates because its unsaturated magnitude is at
least $e^{1000}2^{-60}$.

### Symmetry lines, quarter lines, and vanishing peaks

- **Exact symmetry lines ($g = 0$ and $|g| = 1/2$):** Because
  $q = \pm e^{-2\pi y}$ is real, $T_{n}(g + iy)$ vanishes identically in one
  coordinate (imaginary for odd $n$, real for even $n$). Both `q_term_fixed`
  (via the exact quarter-turn phase of $i$) and `dominant_reflection` route
  that pole-free coordinate directly to the regular right-half-plane kernel.
- **Quarter lines ($|g| = 1/4$) and vanishing peak coordinates:** Odd harmonics
  are purely imaginary and even harmonics are purely real before rotation by
  $i^{s}$. `q_term_fixed` evaluates $k = 2$ separately for the real slot; in
  the lower wedge when $1 - x \ge 3y/4$, `fourier_window_overflow` normalizes
  odd and even harmonics at separate peaks. On any non-axis fraction where
  $4g k_{\ast}$ is an integer (making $\cos(2\pi g k_{\ast}) = 0$ or
  $\sin(2\pi g k_{\ast}) = 0$ at peak index $k_{\ast}$), that coordinate
  re-anchors at the larger adjacent harmonic $k_{\ast} \pm 1$ (still within
  $\alpha \in [1/2, 8/5]$ for $1 - x \ge 3y/4$) over radius 7 excluding
  $k_{\ast}$.
- **Small-$y$ half-integer pole window (`pole_window_overflow`):** On
  $|g| = 1/2$ with $0 < sy \le 1/4$ and $n \ge 16384$, the two nearest poles
  $\pm 1/2 + iy$ combine with exact positive leading phase
  ($\cos(s\arctan 2y) > 0.87$ for odd $n$, $\sin(s\arctan 2y) \ge sy$ for even
  $n$), dominating all remaining poles and the regular tail by more than
  $(4/3)^{16385}$ and overflowing to $+\infty$ on the pole coordinate while
  `dominant_reflection` supplies the pole-free coordinate.
- **Alternating window tie-break:** At $|g| = 1/2$ or in a quarter-line parity
  window, adjacent harmonics alternate in sign. If the 13-term window sum falls
  below `FOURIER_MARGIN` $= 2^{-49}$, `fourier_window_overflow` compares the
  log-ratio $d$ of the peak and its larger neighbor before exponentiation
  (where $|1 - e^{d}| \ge \min(1, |d|)/2$ and $d$ is accurate within
  $2u|d| + 2^{-116}$), certifying overflow whenever $|d|$ clears $8$ times the
  first omitted magnitudes plus $2^{-100}$.

## Overflow and underflow thresholds

- **Underflow guard (`q_term_fixed`):** With no normalization,
  if $y \ge 2^{65}$ or $2\pi y - 1.8378771s > 1200$, then
  $|T_{n}| < e^{-1200} \ll 2^{-1075}$ and the function returns $(+0, +0)$
  (and `half_line_fourier` restores the exact sign of the first harmonic).
- **Dropping Fourier terms (`fourier_wedge`):** For $y \ge 73s/256$ (rounded),
  $2(2\pi)^{s}e^{-2\pi y} / (\Gamma(s)|w|^{-s}) < 2^{-200}$, so the Fourier
  correction is omitted in `reflected_wedge_overflow`.
- **Fourier dominance ($1 - x \ge 7y/16$, or $1 - x \ge 3y/4$ on $|g| = 1/4$):**
  With $r = n/(2\pi y)$ and nearest admissible harmonic $k$, Stirling's bound
  gives $\ln(a_{k}/A_{0}) > 0.014n > 330\ln 2$ (and $> 0.02n$ for each parity
  on quarter lines), so any Fourier coordinate clearing the sign test dominates
  the regular Hurwitz bound $2^{32}A_{0}$ and overflows with exact sign.
- **Peak harmonic scale:** Throughout $\sqrt{s}/2 \le y < n/8 + 9$ ($n \ge 16384$),
  even $k = 1$ exceeds $2^{24000}$, so clearing $2^{-50}$ in peak units always
  overflows both formats.

## Error budget and certification

All bounds are certified in `complex_polygamma_higher.py`:

- **Half-line Fourier coordinate:** Corrected $s\ln(2\pi)$ error $< 2^{-96}$,
  harmonic tail $< 2^{-81.5}$ ($< 2^{-79}$ for $n = 1, 2$), and fixed-point
  exponential error combine to $< 2^{-59}$ relative before rounding, giving
  $\le 0.5 + 2^{-5}$ ULP in binary64 (normal and subnormal) and
  $\le 0.5 + 2^{-28}$ ULP in binary32.
- **Harmonic window ($y \ge \sqrt{s}/2$):** Because $(r + 9)^{2} < n/6$, the
  second derivative of $\ln a_{k}$ is below $-6$ across radius 7 from the peak;
  the omitted geometric tails stay below $2^{-175}$. At most 13 ratios with
  coordinate error $< 2^{-54}$ fit inside $2^{-50}$, safely clearing
  `FOURIER_MARGIN` $= 2^{-49}$.
- **Normalized window (`fourier_wedge`):** Including the anchor magnitude error,
  total error in Hurwitz units is below $2^{-40}$ times the anchor scale.
- **Nearest-pole window ($y \le \sqrt{s}/2$):** For $|k| \ge 6$,
  $|g + k + iy|^{2} \ge \rho^{2} + |k|(|k| - 1)$ bounds the omitted tail by
  $4(1 + 30/\rho^{2})^{-s/2} < 2^{-80}$; 11 terms fit well inside
  `WEDGE_MARGIN` $= 2^{-43}$.
