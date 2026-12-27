# Complex Riemann zeta derivative cold paths and shared primitives

Internal cold dispatcher, pole/Stieltjes `Wide` kernels, high-order complex
Dirichlet tails, and 105-bit complex elementary helpers for
$\zeta^{(n)}(x + iy)$ ($y > 0$, $1 \le n \le 2^{63} - 1$).

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `CompleteComplexZetaDeriv` | finite $x$, $y > 0$, $1 \le n \le 2^{63} - 1$ | $\le 0.5 + 2^{-2}\text{ ULP} + 2^{-3}\text{ ULP}(M)$ on supported domain; `(NaN, NaN)` outside |
| `ComplexZetaDeriv::pole_term_wide` | $dx = x - 1$ double word, $y \ge 0$, $1 \le n \le 600$ | $(-1)^{n}\cdot\text{scale}/(z - 1)^{n + 1}$ in `[Wide; 2]` without intermediate overflow/underflow |
| `ComplexZetaDeriv::unit_phase_wide` | $2 \le k \le 4 \cdot 10^{6}$, $y = y_{h} + y_{l} \ge 0$ | $e^{-iy\ln k}$ within $2^{-88}$ ($y < 2^{16}$) or $2^{-100}$ ($y \ge 2^{16}$) |
| `ComplexZetaDeriv::complex_ln_dw_wide` | nonzero double-word $u = u_{x} + iu_{y}$ | $(\ln\vert u\vert, \arg u)$ within $2^{-95}$ (norm) and $2^{-100}$ (argument, via one Newton rotation on `Bearing::extended`) |
| `ComplexZetaDeriv::unit_half_turn_wide` | double-word $t = t_{h} + t_{l}$, $\vert t\vert < 2^{30}$ | $(\cos(\pi t), \sin(\pi t))$ within $2^{-104}$ (after reduction) |
| `ComplexZetaDeriv::wide_hypot` | arbitrary `[Wide; 2]` | upper bound in $[1, 1.00002]\cdot\sqrt{a^{2} + b^{2}}$ |

## Domain partition of `complete`

Let $r = |z - 1|$ and $E_{n} = 23.5 + 0.7n$. `CompleteComplexZetaDeriv`
dispatches in order:

### Pole-only disk ($n \ge 20$, $r \le R_{\text{pole}}(n)$)

`PoleOnlyCold` evaluates $(-1)^{n}n!/(z - 1)^{n + 1}$ via `pole_term_wide`
for $n \le 600$ (binade-scaled by $s = \operatorname{exponent}(\max(|x - 1|, y))$
to avoid intermediate overflow/underflow). When the dominant modulus stays
finite ($\operatorname{exponent} \le 1023$), $|h^{(n)}(1 + w)| < 2^{-67.5}M$
keeps every nonzero rounded component within $0.5\text{ ULP} + 2^{-15}\text{ ULP}(M)$,
returning `NaN` only on an exact-zero pole component; when the dominant modulus
overflows binary64, any component more than `gap` bits below the dominant norm
also returns `NaN`.

For $n > 600$, the magnitude exceeds $2^{2135}$ (`zeta_deriv.py`,
`zeta_deriv_cold.md`), so `FixedPower::exponential_wide` certifies the phase
of $(z - 1)^{\pm(n + 1)}$ using exact 32-bit split $n + 1 = n_{h} + n_{l}$.
A zero component, a near-quarter saturated minor component ($\pm 2^{2048}$
beside a rescaled minor with exponent $\ge 2047$), or any component more than
the gap $\min(50, \max(8, 90 - \lfloor\log_{2} n\rfloor))$ bits below
the dominant norm returns `NaN`; others return $\pm\infty$.

### `Wide` Stieltjes disk ($r \le 2$, $1 \le n \le 26$)

`stieltjes_wide` computes the binade-scaled pole + Stieltjes series
(DLMF 25.2.4, $n + j \le 51$) in `Wide`, checking per-component convergence
at $2^{-90}$ of each component scale. The post-break tail is at most
$0.83 \cdot 2^{-87}$ of the pole term and the hard tail beyond $k = 51$ is
below $2^{-96}$ of the pole (`zeta_deriv.py`), at most $2^{-86}M(z, n)$ in
total (`complex_zeta_deriv.md`).

### High-$n$ peak regimes ($x > 1$, $n \ge 50000$)

`PositivePeakComplex` reuses `ZetaDeriv::peak_exponent_dw` (212-bit
four-word logs for $k \in \lbrace 13, \dots, 18 \rbrace$, `zeta_deriv.py`)
and pairs each magnitude with its phase in `Wide` before rounding either
component. It uses $k = 15$ alone for $n \ge 500000$ and six terms for
$50000 \le n < 500000$ inside their certified bands.

Above those bands it delegates to the shifted window below when $n/x \le 8.8$.
The exact-zero gate $x > 0.3679n + 300$ at $n \ge 50000$ returns signed zero
because `zeta_deriv.py` certifies $\sum_{k \ge 2}T_{k} < 2^{-1075}$ there
(`zeta_deriv_cold.md`).

### Active complex Dirichlet window

For $601 \le n < 50000$ inside the window, $n \le 600$ with $x \ge 180$ or
$x \ge E_{n}$, or $n \le 600$ with $14 \le x < E_{n}$, $y \le 2^{28}$,
$n/x \le 8.8$, and ($y > 256$ or $n > 35$), `positive_dirichlet_complex` sums around
$k_{\ast} = \max(2, \operatorname{round}(e^{n/x}))$ in `Wide` until exponents
drop $68$ nats below the peak (ceiling $k = 4 \cdot 10^{6}$), using
`unit_phase_wide` for arbitrary finite $y < 2^{1024}$.

In the finite regime (peak $\le 760$ nats), the total error from unit phases,
magnitudes, dropped tail, and `Wide` accumulation is below $2^{-81}$ of the
included term-magnitude envelope; sums cancelling more than $2^{24}$ below that
envelope or whose ceiling term does not drop $68$ nats return `None` so
$n \le 600$ callers fall through to the strip/Cauchy stages.

### Tiny-$y$ linearization ($x < -1$, $0 < y \le 2^{-45}$, $n < 600$)

Taylor's theorem with integral remainder along the vertical segment
$w(t) = x + it$ ($t \in [0, y]$) gives
$\zeta^{(n)}(x + iy) = \zeta^{(n)}(x) + iy\zeta^{(n + 1)}(x) + R$ with
$|R| \le \frac{y^{2}}{2}\sup_{t \in [0, y]}|\zeta^{(n + 2)}(x + it)|$.

Let $w = 1 - x > 2$. In the functional equation (DLMF 25.4.2),
$\zeta(x + it + \varepsilon) = \frac{1}{2i\pi}(2\pi)^{x + it}\Gamma(w - it)\bigl[e^{i\pi(x + it)/2}e^{L_{+}(w - it;\varepsilon)} - e^{-i\pi(x + it)/2}e^{L_{-}(w - it;\varepsilon)}\bigr]\zeta(w - it - \varepsilon)$
with $L_{\pm}(u;\varepsilon) = (\ln(2\pi) - \psi(u) \pm i\pi/2)\varepsilon + \sum_{k \ge 2}(\zeta(k, u)/k)\varepsilon^{k}$.
For every $t \in [0, y]$:

- $|(2\pi)^{x + it}| = (2\pi)^{x}$, $|\Gamma(w - it)| \le \Gamma(w)$ (DLMF 5.6.6),
  and $|e^{\pm i\pi(x + it)/2}| \le e^{\pi y/2}$.
- $|\zeta(k, w - it)| \le \zeta(k, w)$ for every $k \ge 2$, and
  $|[\varepsilon^{m}]\zeta(w - it - \varepsilon)| \le [\varepsilon^{m}]\zeta(w - \varepsilon)$
  for every $m \ge 0$ by termwise triangle inequality.
- $|\psi(w - it) - \psi(w)| \le \int_{0}^{t}|\zeta(2, w - is)|\thinspace ds \le y\zeta(2, w) < y$,
  so $|\ln(2\pi) - \psi(w - it) \pm i\pi/2| \le |l_{1}(w)| + y$ where
  $|l_{1}(w)| = \sqrt{(\ln(2\pi) - \psi(w))^{2} + (\pi/2)^{2}}$.

Hence every coefficient of the shifted series is dominated by the nonnegative
generating function
$F(\varepsilon) = e^{\pi y/2}\exp\bigl((|l_{1}(w)| + y)\varepsilon + \sum_{k \ge 2}(\zeta(k, w)/k)\varepsilon^{k}\bigr)\zeta(w - \varepsilon)$.
By DLMF 5.7.6, $\sum_{k \ge 2}(\zeta(k, w)/k)\rho^{k} = \ln\Gamma(w - \rho) - \ln\Gamma(w) + \rho\psi(w)$
for all $0 < \rho < w$, and $\zeta(s) < 1 + 1/(s - 1) = s/(s - 1)$ for $s = w - \rho > 1$.
Applying $[\varepsilon^{n + 2}]F(\varepsilon) \le F(\rho)/\rho^{n + 2}$ gives the
global bound valid on the entire segment $t \in [0, y]$:

$$
|R| \le \frac{y^{2}}{2}e^{\pi y/2}\thinspace\frac{(n + 2)!}{\rho^{n + 2}}\thinspace\frac{(2\pi)^{x}}{\pi}\thinspace e^{(|l_{1}(w)| + y + \psi(w))\rho}\thinspace\Gamma(w - \rho)\thinspace\frac{w - \rho}{w - \rho - 1}.
$$

- **Moderate negative ($-512 < x < -1$):** `tiny_y_remainder_log2` evaluates
  this bound at $\rho = \min(w - 1.25, \max(0.05, (n + 2)/|l_{1}|))$ with
  $+10^{-4}$ padding on $|l_{1}|$ and $\psi(w)$ (absorbing the $< 10^{-6}$
  digamma tail at $u \ge 16$, certified in `complex_zeta_deriv.py`, and
  $y \le 2^{-45}$) plus $1$ bit of evaluation slack. The guard accepts only
  when both leading values from `NegCold` are non-NaN and the
  certified remainder lies $\ge 70$ bits below the target scale ($M_{0}$ when
  both are finite, $2^{1024}$ when both overflow, or the finite component when
  only one overflows).
- **Far negative ($x \le -512$):** Both `re0` and `im0` from
  `NegCold` overflow when non-NaN (`zeta_deriv_neg_cold.md`), with
  $|\zeta^{(n)}(x)| \ge 2^{-24}G(x)|l_{1}|^{n}$ and
  $|y\zeta^{(n + 1)}(x)| \ge 2^{-24}y G(x)|l_{1}|^{n + 1}$ from the $j = 1$
  running-envelope lower bound $n!\thinspace 2^{\text{shift}\cdot n}G_{n} \ge |l_{1}|^{n}$.
  Using $\ln(\Gamma(w - \rho)/\Gamma(w)) \le -\rho\psi(w - \rho)$ and
  $\psi(w) - \psi(w - \rho) \le \rho/(w - \rho - 1)$ at $\rho = (n + 2)/|l_{1}|$,
  `complex_zeta_deriv.py` certifies that for $y \le 2^{-1000}$ and
  $1 \le n \le 599$, both $|R_{\text{even}}|/|\zeta^{(n)}(x)|$ and
  $|R_{\text{odd}}|/|y\zeta^{(n + 1)}(x)|$ are below $2^{-1880}$, certifying
  both overflow signs.

Otherwise `complete` falls through to the stages below.

### Remaining strip and half-plane stages

- **Unsupported high-$|y|$ strip ($y > 2^{28}$, $x > -E_{n}$):** Returns `(NaN, NaN)`.
- **High-$|y|$ critical strip ($256 < y \le 2^{28}$, $-13 < x < 14$):**
  Delegates to `RsEval` (`complex_zeta_deriv_rs.md`).
- **Direct RHP/strip EM jet ($x \ge -0.5$, $0 < y \le 256$, $1 \le n \le 35$):**
  Delegates to `RhpJet` (`complex_zeta_deriv_jet.md`).
- **Left half-plane merged jet ($x \le -E_{n}$, or $x < -0.5$ and $y \le 256$):**
  Delegates to `LhpJet` (`complex_zeta_deriv_jet.md`),
  returning `(NaN, NaN)` on failure when $x \le -270$ or $y > 2^{28}$.
- **Critical strip and transition ($-270 < x < E_{n}$, $y \le 2^{28}$):**
  Delegates to `CauchyCold` (`complex_zeta_deriv_cauchy.md`).

## Positive-tail component overflow

Write $T_{k} = (\ln k)^{n} k^{-x}$ and $e_{15} = \ln T_{15}$. For
$e_{15} \le 760$, the six-term and single-term regimes use the peak tail bounds
in `zeta_deriv_cold.md`. Computing $T_{k}\cos(y\ln k)$ and
$-T_{k}\sin(y\ln k)$ with separate exponents means one component can remain
finite even when the other overflows.

### Tiny heights and the extended peak band

For $0 < y \le 2^{-34}$ and $k \le 12000$, $y\ln k < 2^{-30}$, so the imaginary
term is proportional to $y$ down to subnormals and $|\sin(y\ln k)| \le y\ln k$.
For the single peak ($n \ge 500000$) and $|e_{15}| \le 1500$, `zeta_deriv.py`
bounds

$$
\sum_{k \ne 15} \frac{T_{k}}{T_{15}}\max\left(1, \frac{\ln k}{\ln 15}\right) < 2^{-85}.
$$

For $50000 \le n < 500000$ the shifted window starts at $e_{15} > 760$ at every
height; at the smallest subnormal $y = 2^{-1074}$, the imaginary component of
$k = 15$ can stay finite up to $e_{15} \approx 1454$.

### Shifted peak and overflow signs

Above the peak band the kernel uses the active window for $n/x \le 8.8$ and
returns `(NaN, NaN)` outside it. With $r = n/x$,
$e(t) = n\ln\ln t - x\ln t$ increases up to $t = e^{r}$ and decreases
thereafter, so $\operatorname{round}(e^{r})$ and its neighbors contain the
discrete maximizer $k_{\ast}$; the sum uses normalized weights
$\exp(e(k) - e(k_{\ast}))$.

The shifted window stops at a drop of $96$ nats in either direction (ceiling
$k = 12000$). `zeta_deriv.py` bounds the rounding loss of $e^{r}$ by
$n 2^{-13}$ and certifies $e(12000) - e(k_{\ast}) < -102$, with logarithmic
slope below $-350$ beyond $12000$. Summing omitted terms and integrating the
tail gives $< 2^{-124}$ on the peak grid (or $< 2^{-120} y\ln k_{\ast}$ for the
imaginary tail at tiny heights).

The split order multiplied by double-word $\ln\ln k$ gives absolute error below
$n 2^{-94}$ in $e(k) - e(k_{\ast})$ (from 104-bit logs, $\ln k < 10$,
$\vert\ln\ln k\vert < 3$, and $x < n$). Exponentiation amplifies this by at
most $2$ since normalized weights are $\le 1$. On the peak grid the component
budget is:

| Source | Absolute error |
|---|---|
| Weight exponents | $12000 n 2^{-93} < n 2^{-79}$ |
| Unit phases | $12000 \cdot 2^{-88} < 2^{-74}$ |
| `Wide` exponentiation, products, and sums | $< 2^{-70}$ |
| Truncated terms | $< 2^{-124}$ |

`positive_dirichlet_complex` compares each normalized component against
$2^{-49} + n 2^{-78}$, which strictly dominates the budget sum for all
$n \ge 50000$. For $y > 2^{-34}$, any component clearing this test has exact
magnitude above $\Omega_{64}$ (since $e(k_{\ast}) > 760$ leaves $\ge 2^{-50}$
slack). At tiny heights every retained term has positive cosine and negative
imaginary phase, preserving both signs and yielding relative error $< 2^{-64}$
when the imaginary component is finite. Outside the shifted regime, the
unshifted window retains its $50$-bit overflow sign test.

## Shared building blocks

### 105-bit half-turn trigonometric reduction (`unit_half_turn_wide`)

Given double-word $t = t_{h} + t_{l}$, subtracting $w = \operatorname{round}(t_{h})$
leaves $|r| \le 1/2$. Scaling by exact $64$ and subtracting
$k = \operatorname{round}(64r_{h})$ gives $|f| \le 1/2$ and
$|y| = |f\pi/64| \le \pi/128 < 2^{-5.35}$. Six Taylor terms in `Wide` satisfy

$$
\left|\cos y - \sum_{m = 0}^{6}\frac{(-1)^{m}y^{2m}}{(2m)!}\right|
\le \frac{y^{14}}{14!} < 2^{-111.3}, \qquad
\left|\sin y - \sum_{m = 0}^{6}\frac{(-1)^{m}y^{2m + 1}}{(2m + 1)!}\right|
\le \frac{y^{15}}{15!} < 2^{-120.5}.
$$

Rotating with the 106-bit entries of `Tables::SINE_TABLE` (adding $64 \bmod 128$
for odd $w$) yields $(\cos(\pi t), \sin(\pi t))$ to $< 2^{-104}$ error.

### Phase reduction (`unit_phase_wide`) and complex logarithm (`complex_ln_dw_wide`)

- For $y_{h} \ge 2^{16}$, `unit_phase_wide` accumulates $-iy\ln k$ in `FixedPower`
  and exponentiates via `ComplexZetaDeriv::finish_fixed_wide` (`complex_zeta_deriv_rs.md`).
- For $y_{h} < 2^{16}$, forming $\phi = y\ln k$ in double words and passing
  $\phi/\pi$ to `unit_half_turn_wide` retains $\ge 106 - 18 = 88$ bits. When
  $|\phi| < 2^{-30}$, `Wide` Taylor $(1 - \phi^{2}/2, -\phi + \phi^{3}/6)$
  gives cosine truncation $< 2^{-124}$ and relative sine truncation $< 2^{-126}$
  without intermediate underflow.
- `complex_ln_dw_wide` rescales $(u_{x}, u_{y})$ by $2^{-s}$
  ($s = \operatorname{exponent}(\max(|u_{x}|, |u_{y}|))$) so
  $1 \le |2^{-s}u|^{2} < 8$, evaluates $\frac{1}{2}\ln|2^{-s}u|^{2} + s\ln 2$
  via `ComplexZetaCold::ln_dw`, and evaluates $\arg u$ via `Bearing::extended`
  plus the first-order correction $(s_{x}s_{y,\text{lo}} - s_{y}s_{x,\text{lo}})/|s|^{2}$.
