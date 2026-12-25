# Complex beta function

Errors are in ulps of the exact value per component (`multiplier.md` notation,
$u = 2^{-53}$), for both multipliers; subnormal bounds are in ulps of the
subnormal grid. Off the real axes both components of
$B(a, b) = \Gamma(a)\Gamma(b)/\Gamma(a + b)$ cancel on phase curves in
$\mathbb{C}^2$, so the bound is mixed (`complex_power.md`) with
$S = |B(a, b)|$. This file proves `complex_beta.rs`, using the complex
log-gamma blocks of `complex_gamma_series.md`, the binary32 fast path of
`complex_narrow.md`, and the cold fixed-point series of
`complex_beta_series.md` (`complex_power_fixed.md`); `complex_beta.py`
certifies the constants, the accumulation budget, and the error sums.

| Scope | binary64 | binary32 |
|---|---|---|
| both operands on the real axis ($\operatorname{Im} a = \operatorname{Im} b = 0$) | `beta.md`, `beta_reflection.md` | `beta.md`, `beta_reflection.md` |
| off the real axes | $\le 0.5$ ULP $+ 2^{-2}$ ULP($S$); subnormal $\le 0.75$ ULP $+ 2^{-2}$ ULP($S$) | $\le 0.5$ ULP $+ 2^{-7}$ ULP($S$) |

## Symmetries and special values

- **NaN, real axes, and infinities:** Any NaN component returns
  $(\mathrm{NaN}, \mathrm{NaN})$. When $\operatorname{Im} a = \operatorname{Im} b = 0$,
  the real `beta` (`beta.md`) evaluates the real part and
  $\operatorname{Im} a + \operatorname{Im} b$ signs the imaginary zero. Any
  infinite component off the real axes returns $(\mathrm{NaN}, \mathrm{NaN})$.
- **Poles and exact zeros off the real axes:** At a nonpositive integer operand
  on the real axis ($x \le 0$ integer, $y = 0$) beside $y' \ne 0$, $\Gamma(x)$
  has a pole while $\Gamma(a + b)$ is finite and nonzero, returning
  $(\mathrm{NaN}, \mathrm{NaN})$. When $a_{\text{im}} = -b_{\text{im}} \ne 0$
  and neither $a$ nor $b$ is a real pole while $s = a + b$ is an exact
  nonpositive integer (either $a_{\text{re}} + b_{\text{re}} = -\infty$ from two
  even integers below $-2^{970}$, or finite TwoSum $(s_{\text{re}}, s_{\text{re}, l})$
  nonpositive with zero fractional parts), $1/\Gamma(s) = 0$ while $\Gamma(a)$
  and $\Gamma(b)$ are finite, returning $(+0.0, +0.0)$.
- **Unit operand:** If one operand is $1 + i0$ and the other is off the real
  axis, $B(z, 1) = 1/z$ via `ComplexQuotient::reciprocal` (`quotient.md`).
- **Symmetry and conjugation:** On `fast`, TwoSum of $a + b$ and
  $(L_{a} + L_{b}) - L_{s}$ are symmetric in $(a, b)$ and commute with
  conjugation. On `CompleteComplexBeta`, imaginary `-0.0` normalizes to `+0.0`, operands
  sort canonically to $(p, q)$ with $\lVert p\rVert_{\infty} \ge \lVert q\rVert_{\infty}$,
  a conjugate pair $q = \bar p$ forces $+0.0$ in the imaginary output, and a
  pair with negative leading imaginary part conjugates both operands before
  `ComplexGamma::cold_beta` and conjugates the output back, guaranteeing
  $B(a, b) = B(b, a)$ and $B(\bar a, \bar b) = \overline{B(a, b)}$ bit for bit.

## Fast path

When $a_{\text{re}}, b_{\text{re}} \in \lbrace 0\rbrace \cup \pm[2^{-400}, 64)$,
$|a_{\text{im}}|, |b_{\text{im}}| \in [2^{-400}, 64)$, and the `TwoSum` components
of $s = a + b$ satisfy $s_{\text{re}} = 0$ or $|s_{\text{re}}| \ge 2^{-400}$ and
$|s_{\text{im}}| \ge 2^{-400}$ (with $|s_{\text{re}}|, |s_{\text{im}}| < 128$):

1. `ComplexGamma::exponent` (`complex_gamma_series.md`) evaluates $\ln\Gamma$
   on single-word $a$ and $b$ and on the double-word sum
   $(s_{\text{re}} + s_{\text{re}, l}) + i(s_{\text{im}} + s_{\text{im}, l})$,
   negating the imaginary double word when $y < 0$ (since any normalized
   `TwoSum` pair with $|y| \ge 2^{-400}$ has $\operatorname{sgn}(y + y_{l}) = \operatorname{sgn}(y)$).
2. `TwoSum` combines $E = L_{a} + L_{b} - L_{s}$ and combines the reflection
   parities $p_{1} \oplus p_{2} \oplus p_{3}$.
3. If $|E_{\text{re}}| \ge 700$ or any log-gamma evaluation falls back, control
   passes to `CompleteComplexBeta`; otherwise `Angle::radians_sum` ($|E_{\text{im}}| < 1400 < 2^{18}$)
   and `Power::reduce_sum` with complex rotation evaluate $\pm e^{E}$.

## Error sums and bounds

`complex_beta.py` propagates the double-word errors of the three log-gamma
evaluations on $(-64, 64)^4$ together with the cold fixed-point budget of
`complex_beta_series.md`:

- Fast path (`Fma`): $\eta \le 2^{-56.22}$, giving $0.5$ ULP $+ 2^{-2.38}$ ULP($S$) $< 0.5$ ULP $+ 2^{-2}$ ULP($S$);
- Fast path (`Dekker`): $\eta \le 2^{-56.00}$, giving $0.5$ ULP $+ 2^{-2.10}$ ULP($S$) $< 0.5$ ULP $+ 2^{-2}$ ULP($S$)
  (and on a subnormal component, $0.75$ ULP $+ 1.5\eta/u$ ULP($S$) $< 0.75$ ULP $+ 2^{-2}$ ULP($S$));
- Cold path (`Fma` / `Dekker`, `complex_beta_series.md`): within $0.5$ ULP $+ 2^{-4}$ ULP($S$)
  (subnormal components within $0.75$ ULP $+ 2^{-4}$ ULP($S$) $< 0.75$ ULP $+ 2^{-2}$ ULP($S$)).
