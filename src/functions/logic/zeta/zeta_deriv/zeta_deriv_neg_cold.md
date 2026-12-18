# Cold negative half-line evaluator for real zeta derivatives

This file proves `zeta_deriv_neg_cold.rs`, which evaluates real
$\zeta^{(n)}(x)$ for $x < -1$ outside the pole-dominance disk
$|x - 1| \le R_{\text{pole}}(n)$ and outside `ZetaDeriv::neg_fast`.

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `ZetaDeriv::neg_cold` (moderate) | $-270 < x < -1$, $1 \le n \le 600$ | $\le 0.5 + 2^{-4}$ ULP when the `Wide` guard clears, $\le 0.5 + 2^{-3}$ ULP when the `Quad` $D$-domain and separation gates pass; `NaN` otherwise |
| `ZetaDeriv::neg_cold` (far, $n = 1$) | $x \le -270$, $n = 1$ | exact signed overflow, or $\le 0.5 + 2^{-4}$ ULP when separated past $2^{-205}$; `NaN` otherwise |
| `ZetaDeriv::neg_cold` (far, $n \ge 2$) | $x \le -270$, $2 \le n \le 600$ | exact signed overflow when sign test clears; `NaN` otherwise |
| `ZetaDeriv::neg_cold` (high order) | $n > 600$, $x < 1 - R_{\text{pole}}(n)$ | `NaN` |

## Moderate negative half-line ($-270 < x < -1$, $1 \le n \le 600$)

For $n \le 60$ or $n \le 2(1 - x)$, `neg_jet_wide_core` evaluates the merged
complex-exponential reflection jet (`zeta_deriv_neg.md`, DLMF 25.4.2) in `Wide`
double-word arithmetic (`wide.md`) so exponents never overflow or underflow up
to $n = 600$ and $w = 1 - x \le \Omega_{64}$.

Along with $f_{k} = \operatorname{Re}f_{k} + i\operatorname{Im}f_{k}$, the
kernel propagates the nonnegative running error envelope

$$
g_{0} = 1, \qquad
g_{k} = \frac{1}{k}\sum_{j = 1}^{k}\bigl|j s^{j}\tilde{l_{j}}\bigr|\thinspace g_{k - j},
\qquad
G_{n} = \sum_{j = 0}^{n}g_{j}z_{n - j}.
$$

Because every `Wide` operation has relative error $\le 2^{-99}$ and
`half_pi_sin_cos_wide` uses 105-bit `ComplexZetaDeriv::unit_half_turn_wide`,
the pre-projection rounding budget is $\le 2^{-87}G_{n}$ for $n \le 60$
($n^{2} < 2^{12}$) and $\le 2^{-80}G_{n}$ for $60 < n \le 600$ ($n^{2} < 2^{19}$).

The log-derivative jet uses the per-order shift of
`complex_zeta_deriv_jet.md`: $l_{1}$ from the 12-term series at $|u| \ge 16$
(absolute error $\le 2^{-90}$), and each $l_{k}$ ($k \ge 2$) from the 24-term
expansion at $u_{k}$ with $\operatorname{Re}u_{k} \ge k + 48$ plus direct
shift-back.

For real $w > 2$ every shift-back term is positive and the magnitude sum is at
most $1.7$ times $l_{k}$, so $l_{k}$ is accurate to $< 2^{-93}$ relative
(remainder $\le 2^{-116}$ of the leading term; repeated-multiplication rounding
$\le 600 \cdot 2^{-104}$).

Accepting the `Wide` result only when
$|\operatorname{Im}(e^{i\pi x/2}h_{n})| \ge 2^{-28}G_{n}$ ($n \le 60$) or
$\ge 2^{-18}G_{n}$ ($n > 60$) absorbs the $\delta_{k} \le 2^{-93}l_{k}$ budget
inside $2^{-87}G_{n}$ (resp. $2^{-80}G_{n}$) and guarantees relative error
$\le 2^{-58}$ before final rounding ($\le 0.5 + 2^{-4}$ ULP).

Whenever this guard does not clear (near real zeros or when $n > 2(1 - x)$ and
$n > 60$), evaluation delegates to 256-bit `ZetaDeriv::quad_riemann`
(`zeta_deriv_quad.md`). Its result is accepted only on the certified domain $D$
and when its exponent clears the per-tier separation gate $A - 62$; otherwise
the kernel returns `NaN`.

For the zeta jet $z_{m}$ ($w = 1 - x$), direct Dirichlet cutoffs
($w \ge 120 + 0.35n \implies z = [1, 0, \dots]$, $w \ge 110 \implies K = 4$,
$w \ge 80 \implies K = 8$, $w \ge 48 \implies K = 16$) and `Wide`
Euler–Maclaurin ($N = 32, M = 20$ for $2 < w < 48$, DLMF 25.2.9, exact
power-of-two scaling $2^{-6}$ and $2^{-10}$) keep truncation impact below
$2^{-93}$ across the accepted domain ($2^{-100.8}$ on the EM tier, certified by
`zeta_deriv.py` at $n \in \lbrace 1, 10, 20, 35, 60, \max(60, 2w) \rbrace$).

Outer $\ln\Gamma(w)$ uses `Gamma::lgamma` (`gamma.md`), valid for all $w \ge 1/2$.

## Far-negative half-line ($x \le -270$)

- **$n = 1$:** For $x \le -2^{53}$, every binary64 float is an exact even
  integer $-2m$, where $\zeta'(-2m) = (-1)^{m}(\pi/2)G(-2m)$ overflows with
  exact sign $(-1)^{m}$. On $-2^{53} < x \le -270$, the double-word bracket
  $\frac{\pi}{2}\cos(\pi x/2) - A(x)\sin(\pi x/2)$ (DLMF 5.11.2) certifies
  signed overflow whenever it exceeds $2^{-35}(|A(x)| + 2)$, falling back to
  `ZetaDeriv::quad_far_neg_first` otherwise.
- **$2 \le n \le 600$:** Since $w \ge 271$, $\zeta(w - \varepsilon) = 1$ to
  $> 135$ bits relative to $h_{n}$. The `Wide` merged jet (`far_only = true`,
  per-order shift with $m_{k} = 0$ for $k \le 223$) certifies signed infinity
  whenever $|\operatorname{Im}(e^{i\pi x/2}f_{n})| \ge 2^{-24}g_{n}$;
  unseparated inputs return `NaN` (since $w \ge 271$ lies outside the certified
  `Quad` domain $D$).
- **$n > 600$:** Outside the pole disk $|x - 1| \le R_{\text{pole}}(n)$, the
  oscillatory envelope exceeds $2^{1034}$ and the kernel returns `NaN`.

## Scaled projection for tiny complex heights

For $2 \le n \le 600$, `ZetaDeriv::neg_cold(x, n, s)` multiplies by the height
$s$ before rounding the `Wide` jet or the `Quad` integral. Multiplication
preserves the relative error bound even when the derivative itself overflows.
On $-512 < x \le -270$, the separated far-negative jet retains its magnitude
for this projection instead of returning signed infinity directly.

For $x \le -512$, the far-negative sign test also suffices for any binary64
height $s > 0$. The prefactor $G(x) = \Gamma(1 - x)(2\pi)^{x}/\pi$ increases
as $x$ decreases, with $G(-512) > 2^{2515}$.

After undoing the jet scaling and multiplying by $n!$, the envelope is at least
$(\pi/2)^{n} \ge 1$ from the $l_{1}$ term alone. Any component passing the
$24$-bit separation test (with one extra bit for binade comparison) therefore
has scaled magnitude above $2^{2515 - 25 - 1074} > \Omega_{64}$.
