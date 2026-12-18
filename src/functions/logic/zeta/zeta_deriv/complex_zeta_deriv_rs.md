# Shifted differentiated Riemann–Siegel for complex zeta derivatives

Internal high-$|t|$ evaluator for $\zeta^{(n)}(x + iy)$ on $-13 < x < 14$,
$256 < y \le 2^{28}$, $1 \le n \le 600$, together with double-word
$\zeta(w) - 1$ (`value_minus_one_wide`), fixed-point $H_{-}(w)$ (`h_minus`),
`finish_fixed_wide`, and normalized Stirling correction (`gamma_correction_dw`).

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `ComplexZetaDeriv::rs_eval` | $-13 < x < 14$, $256 < y \le 2^{28}$, $1 \le n \le 600$ | `Some` within $0.5 + 2^{-3}\text{ ULP} + 2^{-4}\text{ ULP}(M)$, or `None` when jet or sum loss $> 24$ bits |
| `ComplexZetaDeriv::value_minus_one_wide` | $1/2 \le w_{x} < 14$, $256 < w_{y} \le 2^{28} + 600$ | $\zeta(w) - 1$ to $> 90$ bits relative to $\vert\zeta(w) - 1\vert$ |
| `ComplexZetaDeriv::h_minus` | double-word $(w_{x}, w_{y})$, $w_{x} < 1/2$ or $w_{y} \ge 12$, $w_{y} \ge 0$ | $H_{-}(w) = i(2\pi)^{w - 1}e^{-i\pi w/2}\Gamma(1 - w)$ to $> 100$ bits |
| `ComplexZetaDeriv::finish_fixed_wide` | accumulated `FixedPower` window | $\exp(A + iB)$ in `[Wide; 2]` to $> 100$ bits via `real_exponent_wide` and `phase_quadrant` |
| `ComplexZetaDeriv::gamma_correction_dw` | $\max(u_{\text{re}}, y_{h}) \ge 12$, $y \ge 0$ | normalized $\mu(u_{\text{re}} - iy)$ to $> 95$ bits |

## Shifted Riemann–Siegel factorization

Let $N = \lfloor\sqrt{y/(2\pi)}\rfloor$ ($6 \le N \le 6537$) and $w_{0} = N + 1/2$.
Starting from $\zeta(s) = \mathcal{R}(s) + \chi(s)\overline{\mathcal{R}(1 - \bar s)}$
(`complex_zeta_rs.md`), unshifted differentiation of $\chi(z + \varepsilon)$
(rate $\approx -2\ln w_{0}$) against $\overline{\mathcal{R}(1 - \bar z - \bar\varepsilon)}$
(rate $+\ln w_{0}$) cancels as $3^{n}$. Inserting $w_{0}^{+\varepsilon} w_{0}^{-\varepsilon} = 1$
aligns both factors to $-\ln w_{0}$:

$$
\zeta(z + \varepsilon) = \mathcal{R}(z + \varepsilon)
+ \chi(z)\thinspace F(\varepsilon)\thinspace R_{2}(\varepsilon),
\qquad
F(\varepsilon) = \frac{\chi(z + \varepsilon)}{\chi(z)} w_{0}^{+\varepsilon},
\qquad
R_{2}(\varepsilon) = w_{0}^{-\varepsilon}\overline{\mathcal{R}(1 - \bar z - \bar\varepsilon)}.
$$

With $s = 2^{-\text{shift}}$ ($\text{shift} = \operatorname{exponent}(\ln w_{0}) + 1$):

- **Shifted $\chi$ jet ($F(s\tau)$):** Since $y > 256 \ge 24$, $\chi = H_{-}$
  to $> 108.7$ bits (`complex_zeta_deriv.py`). Passing $\Delta = \ln w_{0}$ to
  `ComplexZetaDeriv::stirling_log_jet` shifts $l_{1}$ to
  $\ln(2\pi) + \ln w_{0} - i\pi/2 - \psi(1 - z) \approx -\ln w_{0}$, keeping
  recurrence conditioning below $1$ bit across $n \le 0.7y$; higher $l_{k}$
  use the per-order shift of `complex_zeta_deriv_jet.md` ($\delta_{1} \le 2^{-68}$,
  $\delta_{k} \le 2^{-93}S_{k}$), and the convolution uses
  $\operatorname{Zav_{k}} = |r_{2, k}|(1 + 2^{-90})$. If the augmented
  Euclidean envelope exceeds $2^{24}|f_{n}|$, `rs_eval` returns `None` and
  delegates to `ComplexZetaDeriv::cauchy`.
- **Shifted main sums (`rs_main_sums_jet`):** Each $m \in \lbrace 2, \dots, N \rbrace$
  contributes $(-s\ln m)^{k}/k!$ to $r_{1}[k]$ and $(s\ln(m/w_{0}))^{k}/k!$ to
  $r_{2}[k]$ (with $m = 1$ contributing $(-s\ln w_{0})^{k}/k!$ to $r_{2}[k]$),
  using 104-bit `ComplexZetaCold::ln_dw` and 105-bit `phase_cos_sin_dw` via
  `ComplexZetaDeriv::unit_half_turn_wide`.
- **Shifted contour quadrature (`rs_contour_jet`):** Along $w = w_{0}(1 + q)$
  with $q = (r/\sqrt{2}w_{0})(1 + i)$ ($r = jh$, $h = 1/24$, $|j| \le 84$,
  using certified double-word steps `COMPLEX_ZETA_DERIV_RS_STEP_H` and
  `COMPLEX_ZETA_DERIV_RS_Z_STEP`), the shift $w_{0}^{-\varepsilon}$ cancels
  $\ln w_{0}$ identically in $r_{2}$: $r_{1}$ steps by
  $-s(\ln w_{0} + \ln(1 + q))$ and $r_{2}$ steps by $+s\overline{\ln(1 + q)}$.

## Quadrature and auxiliary accuracy

- **Double-word weights:** `ZETA_RS_WEIGHTS` paired with
  `COMPLEX_ZETA_DERIV_RS_LO` represents
  $W_{j} = h e^{i\pi/4} e^{-\pi(jh)^{2}} / (2i\cos(\pi e^{i\pi/4}jh))$
  ($0 \le j \le 84$) to $< 2^{-113.9}$ (`complex_zeta_deriv.py`).
- **Gaussian tail:** At $|r| = 3.5$, $e^{-2\pi r^{2}} < 2^{-111.0}$
  (`complex_zeta_deriv.py`), keeping the relative contour tail below
  $2^{-110.9}$ on $-13 < w_{x} < 14$ (and $< 2^{-118.9}|\zeta(w) - 1|$ on
  $1/2 \le w_{x} < 14$).
- **Contour logarithm (`log1p_cubic_wide`):** Uses 28 terms of
  $q^{3}\sum_{m \ge 0}(-q)^{m}/(m + 3)$ for $|u| < 0.2$ (tail $< 2^{-105}$) and
  `ComplexZetaDeriv::complex_ln_dw_wide` otherwise.
- **`h_minus` and `gamma_correction_dw`:** Evaluate $\ln H_{-}(w)$ in the
  1216-bit `FixedPower` window with normalized `ComplexGamma::correction` plus
  the first-order $y_{l}$ correction
  $i y_{l}(1/(12 u_{0}^{2}) - 1/(120 u_{0}^{4}))$ (error $< 2^{-95}$), and
  exponentiate through 104-bit `finish_fixed_wide` (`ZetaDeriv::exp_wide` on
  `real_exponent_wide` and 14-term `Wide` Taylor on `phase_quadrant`,
  $|\text{res}| \le 33\pi/128 < 0.81$, remainder $< 2^{-107}$).

`rs_eval` also guards the final sum $r_{1}[n] + \chi(z) \cdot \text{conv}$,
returning `None` whenever cancellation exceeds $24$ bits. Together with the
$\le 24$-bit jet gate, the $> 95$-bit `Wide` jets retain $> 70$ bits before
rounding, proving $\le 0.5 + 2^{-3}\text{ ULP} + 2^{-4}\text{ ULP}(M)$.
