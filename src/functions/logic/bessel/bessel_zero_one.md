# Fast hot-order Bessel kernels ($\nu \in \lbrace 0, 1\rbrace$)

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `BesselZeroOne::j0`, `j1` | finite $x > 0$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `BesselZeroOne::y0`, `y1` | finite $x > 0$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `BesselZeroOne::i0`, `i1` | finite $x > 0$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `BesselZeroOne::k0`, `k1` | finite $x > 0$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |

`bessel_zero_one.rs` evaluates the eight order-0 and order-1 Bessel functions
for finite $x > 0$ via certified polynomial tables (`bessel.py`), dyadic
modulus-phase panels, and large-$x$ Hankel asymptotics, delegating only
narrow zero neighborhoods ($< 2^{-8}$ of envelope) to 256-bit `BesselQuad`.

## Small-$x$ regimes

- **$J_{0}, J_{1}$ on $(0, 2]$:** $J_{0}(x) = 1 + x^{2}P_{J0}(x^{2})$ and
  $J_{1}(x) = \frac{x}{2}(1 + x^{2}P_{J1}(x^{2}))$ with degree-13 polynomials
  (`c0..c5` double words, certified error $< 2^{-80}$ in `bessel.py`). Neither
  function vanishes on $(0, 2]$ ($j_{0,1} \approx 2.4048$, $j_{1,1} \approx 3.8317$).
  For $x < 2^{-27}$, $x^{2}/4 < 2^{-56}$, so $J_{0}$ rounds to $1$ and $J_{1}$
  to $x/2$ (preserving binary64 subnormals).
- **$Y_{0}, Y_{1}$ on $(0, 2]$:**
$$
Y_{0}(x) = \frac{2}{\pi}\ln(x/2)J_{0}(x) + Q_{0}(x^{2}), \qquad
Y_{1}(x) = -\frac{2}{\pi x} + \frac{2}{\pi}\ln(x/2)J_{1}(x) + \frac{x}{2}Q_{1}(x^{2}),
$$
  with degree-14 polynomials (`c0..c5` double words, error $< 2^{-72}$). Near
  the sole zero of $Y_{0}$ on $(0, 2]$ ($y_{0,1} \approx 0.8936$), any value
  with $|Y_{0}(x)| < 2^{-8}\max(|T_{\log}|, |Q_{0}|)$ delegates to
  `BesselQuad::eval_jy`. $Y_{1}$ is strictly negative on $(0, 2]$; for
  $x < 2^{-52}$, $-2/(\pi x)$ dominates to $> 100$ bits and is rounded once
  via `Wide` (handling overflow cleanly).
- **$I_{0}, I_{1}$ on $(0, 4]$:** $I_{0}(x) = 1 + x^{2}P_{I0}(x^{2})$ and
  $I_{1}(x) = \frac{x}{2}(1 + x^{2}P_{I1}(x^{2}))$ (degree 15, strictly
  positive, error $< 2^{-68}$).
- **$K_{0}, K_{1}$ on $(0, 2]$:**
  $K_{0}(x) = -\ln(x/2)I_{0}(x) + P_{0}(x^{2})$ and
  $K_{1}(x) = 1/x + \ln(x/2)I_{1}(x) + \frac{x}{2}P_{1}(x^{2})$ (degree 14,
  error $< 2^{-72}$). Both are strictly positive on $(0, 2]$ with at most
  3 bits of cancellation near $x = 2$, leaving $> 68$ accurate bits.

## Dyadic medium-$x$ panels and large-$x$ Hankel asymptotics

On each dyadic interval $x \in [2^{p + 1}, 2^{p + 2})$ ($p = 0, \dots, 4$ for
$P, Q, K$ on $[2, 64)$; $p = 1, \dots, 4$ for $I$ on $[4, 64)$), the affine map
$$
s = 2^{p + 3}/x - 3 \in [-1, 1]
$$
evaluates the certified polynomial row (`c0..c3` double words) of
$P_{\nu}, Q_{\nu}$ (degree 22, error $< 2^{-70}$), $K_{\nu e} = e^{x}\sqrt{x}K_{\nu}$
(degree 20, error $< 2^{-71}$), or $I_{\nu e} = e^{-x}\sqrt{x}I_{\nu}$
(degree 22, error $< 2^{-69}$).

For $x \ge 64$, the 20-term ($I, K$) and 24-term ($P, Q$) exact Hankel
asymptotic expansions have Olver remainder $< 2^{-81}$ and $< 2^{-93}$
respectively (`bessel.py`), with $e^{-2x} \le e^{-128} < 2^{-184}$ for $I$.
For $J_{\nu}$ and $Y_{\nu}$, $x \ge 2^{110}$ returns $(P_{\nu}, Q_{\nu}) = (1, 0)$
($|P_{\nu} - 1| < 2^{-223}$, $|Q_{\nu}| < 2^{-111}$), keeping `M::double_reciprocal`
below Dekker's $2^{996}$ split limit.

Thresholds $x > 714$ ($I_{\nu} = +\infty$) and $x > 746$ ($K_{\nu} = +0$)
certify exact overflow and underflow; intermediate scaling through
`Power::wide_exp` and `Wide::round` preserves the bound across all binary64
subnormal outputs of $K_{0}, K_{1}$ down to $x \approx 741.7$.

For $J_{\nu}$ and $Y_{\nu}$ on $x > 2$, combining $(P_{\nu}, Q_{\nu})$ with
`BesselMath::hankel_phase_sin_cos` keeps relative error below
$2^{-70} / 2^{-8} = 2^{-62}$ whenever the bracket exceeds $2^{-8}$; smaller
brackets delegate to `BesselQuad::eval_jy`, guaranteeing $\le 0.5 + 2^{-7}$ ULP
everywhere on $(0, \infty)$.
