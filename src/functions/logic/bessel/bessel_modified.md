# General-order modified Bessel kernels $I_{\nu}(x)$ and $K_{\nu}(x)$

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `BesselModified::k_nonneg` | finite $x > 0$, finite $\nu \ge 0$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `BesselModified::i_positive` | finite $x > 0$, finite $\nu \in \mathbb{R}$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |

`bessel_modified.rs` evaluates $K_{\nu}(x)$ and $I_{\nu}(x)$ across the entire
positive half-line $x > 0$ and all finite real orders $\nu$ with zero domain
holes. Hot orders $\nu \in \lbrace -1, 0, 1\rbrace$ dispatch inline to
`BesselZeroOne` under `Fma` or `Dekker`; general-order `Wide` paths dispatch
through `ModifiedGeneral` (`Kernel::evaluate_cold`, running with `Fma` or
`Dekker`).

## Modified Bessel function $K_{\nu}(x)$ ($\nu \ge 0$)

Orders $\nu \in \lbrace 0, 1\rbrace$ dispatch directly to `BesselZeroOne`.
For general $\nu > 0$, `BesselMath::debye_k_parts` computes the Debye exponent
$\phi_{K}(\nu, x) = \nu\operatorname{arsinh}(\nu/x) - \sqrt{x^{2} + \nu^{2}}$:

- **Overflow and underflow gates:** $\phi_{K} - \frac{1}{2}\ln\max(R, 1) > 740$
  certifies $K_{\nu}(x) > 2^{1060} \implies +\infty$, and
  $\phi_{K} + 12 < -765$ certifies $K_{\nu}(x) < 2^{-1090} \implies +0$.
- **Huge orders on the Laplace frontier ($\nu \ge 2^{20}$):** Delegates to
  the 256-bit `Quad` helper `k_saddle_pair_quad` so cancellation between
  $\nu\operatorname{arsinh}(\nu/x)$ and $R$ leaves $> 190$ accurate bits.
- **Hankel asymptotic:** Whenever `BesselMath::hankel_ik_dw` reaches Olver's
  alternating truncation $< 2^{-104}$, the scaled sum times
  $\sqrt{\pi/(2x)}e^{-x}$ in `Wide` gives $< 2^{-95}$ relative error.
- **Small $x \le 2$ and $\nu \le 64$:** Temme's singularity-free series
  (DLMF 10.31) computes $(K_{\alpha}, K_{\alpha + 1})$ at
  $\alpha = \nu - \operatorname{round}(\nu) \in [-1/2, 1/2]$ using the
  certified Maclaurin polynomials `BESSEL_TEMME_G1` and `BESSEL_TEMME_G2`,
  then advances via the strictly positive upward recurrence
  $K_{\mu + 1} = (2\mu/x)K_{\mu} + K_{\mu - 1}$ in `Wide` (zero cancellation).
- **Intermediate and turning-point regime:** Evaluates the strictly positive
  saddle-point trapezoidal integral
$$
K_{\nu}(x) = \frac{1}{2}e^{\phi_{K}(\nu, x)}\int_{-\infty}^{\infty} \exp\bigl(-R(\cosh u - 1) - \nu(\sinh u - u)\bigr)\thinspace du
$$
  and simultaneously $K_{\nu + 1}(x)$ in `Wide` with exact binary step
  $\Delta t \le \min(1/8, 0.3/\sqrt{R})$ and tail cutoff $-85$. Since the
  integrand is analytic in $|\operatorname{Im} u| < \pi/2$, discretization
  error is $O(e^{-\pi^{2}/\Delta t}) < 2^{-113}$ and tail error is
  $< e^{-85} < 2^{-122}$, with strictly positive terms and zero cancellation.

## Modified Bessel function $I_{\nu}(x)$

Orders $\nu \in \lbrace -1, 0, 1\rbrace$ dispatch to `BesselZeroOne`
($I_{-1} = I_{1}$), and negative integers reflect via $I_{-n}(x) = I_{n}(x)$.

### Nonnegative orders $\nu \ge 0$

- **Overflow/underflow gates:** $\nu \ge 1400$ with $x \ge \nu$ overflows
  strictly (`bessel.py` certifies $I_{1400}(1400) > 2^{1069}$). Generally,
  $\psi_{I} = -\phi_{K}$ certifies overflow when
  $\psi_{I} - \frac{1}{2}\ln\max(R, 1) > 740$ and underflow when
  $\psi_{I} + 12 < -765$. Orders $\nu \ge 2^{20}$ on the frontier delegate to
  `eval_i_quad`.
- **Hankel asymptotic:** Used whenever `BesselMath::hankel_ik_dw` succeeds
  ($x \ge 38$, Olver remainder $< 2^{-104}$ and $e^{-2x} < 2^{-109.6}$).
- **Positive-term power series:** For $x \le 24$ or ($x \le \nu + 12$ and
  $\nu \le 128$), sums $\sum_{k \ge 0} (x^{2}/4)^{k}\Gamma(\nu + 1)/(k!\thinspace\Gamma(\nu + k + 1))$
  in `Wide` with strictly positive terms and zero cancellation.
- **CF1 + Wronskian:** Elsewhere, computes $r_{\nu} = I_{\nu + 1}/I_{\nu}$ via
  the strictly positive continued fraction CF1 (DLMF 10.33.1, zero
  cancellation, monotonic bracketing) and combines with
  $(K_{\nu}, K_{\nu + 1})$ from `k_saddle_pair_wide` through the exact
  Wronskian identity (DLMF 10.28.2):
$$
I_{\nu}(x) = \frac{1}{x\bigl(K_{\nu + 1}(x) + r_{\nu}(x)K_{\nu}(x)\bigr)}.
$$

### Negative non-integer orders $\nu = -\alpha < 0$

Uses DLMF 10.27.4,
$$
I_{-\alpha}(x) = I_{\alpha}(x) + \frac{2}{\pi}\sin(\pi\alpha)K_{\alpha}(x),
$$
in `Wide` with `Angle::sin_cos_pi_double` (component error $\le 2^{-72}$,
`half_turns.md`). When $\sin(\pi\alpha) \ge 0$, both terms are positive (zero
cancellation). When $\sin(\pi\alpha) < 0$ and cancellation exceeds 10 bits
(near the unique positive zero), `eval_i_quad` resolves the result in
256 bits, keeping every finite output within $2^{-62}$ relative error and
hence $\le 0.5 + 2^{-7}$ ULP.

## Cold 256-bit `Quad` helpers

The cold helpers `k_saddle_pair_quad` and `eval_i_quad` (compiled once outside
the FMA dispatcher) evaluate 256-bit saddle-point trapezoidal quadrature for
$(K_{\nu}, K_{\nu + 1})$ (step $\Delta t \le \min(1/20, 1/(5\sqrt{R}))$,
discretization error $< e^{-20\pi^{2}} < 2^{-284}$, tail cutoff $-195$) and
`i_nonneg_quad` (positive-term 256-bit power series for $x \le 24$ or
$x \le \nu + 12$ with $\nu \le 128$, else positive-term CF1 + Wronskian with
`k_saddle_pair_quad`). For negative non-integer $\nu$, `eval_i_quad` rejects
cancellations beyond $190$ bits so every returned value carries $> 60$ accurate
bits before the single `Quad::round` to binary64.
