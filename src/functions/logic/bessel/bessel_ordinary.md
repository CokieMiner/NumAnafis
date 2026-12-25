# General-order ordinary Bessel kernels $J_{\nu}(x)$ and $Y_{\nu}(x)$

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `BesselOrdinary::j_positive` | finite $x > 0$, $\vert\nu\vert \le 512$ (or large-order gate) | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `BesselOrdinary::y_positive` | finite $x > 0$, $\vert\nu\vert \le 512$ (or large-order gate) | $\le 0.5 + 2^{-7}$ ULP (binary64) |

`bessel_ordinary.rs` evaluates $J_{\nu}(x)$ and $Y_{\nu}(x)$ for finite $x > 0$
over the entire band $|\nu| \le 512$ (with zero domain holes, up to
`f64::MAX`), plus the Hankel asymptotic and strict Debye overflow/underflow
regimes for $|\nu| > 512$. Hot orders $\nu \in \lbrace -1, 0, 1\rbrace$ dispatch
inline to `BesselZeroOne` under `Fma` or `Dekker`; general-order `Wide` paths
dispatch through `OrdinaryGeneral` (`Kernel::evaluate_cold`, running with `Fma`
or `Dekker`).

## Negative-order reductions

- **Hot orders $\nu \in \lbrace -1, 0, 1\rbrace$:** Delegate directly to
  `BesselZeroOne` using $J_{-1} = -J_{1}$ and $Y_{-1} = -Y_{1}$.
- **Negative integers $\nu = -n$:** Exact reflections $J_{-n} = (-1)^{n}J_{n}$
  and $Y_{-n} = (-1)^{n}Y_{n}$.
- **Negative half-integers $\nu = -(k + 1/2)$:** Exact reflections
  $J_{-(k + 1/2)} = (-1)^{k + 1}Y_{k + 1/2}$ and
  $Y_{-(k + 1/2)} = (-1)^{k}J_{k + 1/2}$.
- **General negative non-integers $\nu = -\alpha < 0$:** Rotate the positive-order
  pair $(J_{\alpha}, Y_{\alpha})$ via DLMF 10.2.3–10.2.4,
$$
J_{-\alpha}(x) = \cos(\pi\alpha)J_{\alpha}(x) - \sin(\pi\alpha)Y_{\alpha}(x), \qquad
Y_{-\alpha}(x) = \sin(\pi\alpha)J_{\alpha}(x) + \cos(\pi\alpha)Y_{\alpha}(x),
$$
  in `Wide` with `Angle::sin_cos_pi_double` (component error $\le 2^{-72}$,
  `half_turns.md`) and without any $1/\sin(\pi\alpha)$ pole. If cancellation
  exceeds 10 bits, `BesselQuad::eval_jy` recomputes the rotation in 256 bits,
  keeping relative error below $2^{-62}$.

## Four-regime partition for $0 \le \nu \le 512$ and $x > 0$

### Small argument $0 < x \le 6$

- **$J_{\nu}$:** Direct power series in `Wide` (swelling $< 9$ bits for
  $x \le 6$, leaving $> 95$ bits away from zeros).
- **$Y_{\nu}$:** Temme's singularity-free series for
  $(Y_{\alpha}, Y_{\alpha + 1})$ at $\alpha = \nu - \operatorname{round}(\nu) \in [-1/2, 1/2]$
  using the certified `BESSEL_TEMME_G1` and `BESSEL_TEMME_G2` polynomials,
  followed by upward $Y$ recurrence to $\nu$ (dominant for $m > x$, neutral
  below). Any cancellation exceeding 28 bits delegates to `BesselQuad::eval_jy`.

### Large argument (direct Hankel asymptotic)

Whenever `BesselMath::hankel_pq_dw` converges past $m > |\nu| + 1/2$ to Olver's
exact alternating remainder $< 2^{-104}$ without intermediate term swelling,
$(P, Q)$ is combined with `BesselMath::hankel_phase_sin_cos` (Payne–Hanek
modulo $2\pi$ up to `f64::MAX`, component error $< 2^{-71}$). If the
cosine/sine bracket drops below $2^{-10}$, `BesselQuad::eval_jy` resolves the
zero in 256 bits, keeping relative error below $2^{-61}$.

### Oscillatory band $x \ge \max(38, \nu)$ below direct Hankel

Evaluates $(J_{\mu}, Y_{\mu})$ and $(J_{\mu + 1}, Y_{\mu + 1})$ at
$|\mu| \le 1/2$ by direct Hankel (guaranteed to converge at $x \ge 38$) and
advances upward to $\nu$. Because every intermediate order satisfies
$m \le \nu \le x$, the recurrence stays inside the oscillatory zone with
amplification bounded by $\le x^{1/6} < 3$. Cancellation past 10 bits
delegates to `BesselQuad::eval_jy`.

### Turning-point and intermediate regime $6 < x < \max(38, \nu)$

Runs Steed's method in `Wide`: modified Lentz CF1 for $f = J_{\nu}'/J_{\nu}$,
stable downward recurrence of $(J, J')$ to $\mu \in [-1/2, 1/2]$, complex CF2
for $p + iq = H_{\mu}^{(1)\prime}/H_{\mu}^{(1)}$ using
`Wide::complex_reciprocal` and `Wide::complex_product`, division-free Wronskian
normalization
$$
s = \sqrt{\frac{2q/(\pi x)}{q^{2}u^{2} + (pu - v)^{2}}}, \qquad
J_{\nu} = \pm s, \qquad Y_{\mu} = \frac{pu - v}{q}s,
$$
and stable upward $Y$ recurrence to $\nu$. Any cancellation exceeding 28 bits
in CF1, the Wronskian, or upward $Y$ delegates to `BesselQuad::eval_jy`.

## Large orders $|\nu| > 512$

Direct Hankel handles arbitrarily large $x$ whenever Olver's bound drops below
$2^{-104}$, and for $\nu > 512$ with $x < \nu$ where
$\nu(\operatorname{arcosh}(\nu/x) - \sqrt{1 - (x/\nu)^{2}}) > 760$, $J_{\nu}$
strictly underflows to $+0$ and $Y_{\nu}$ strictly overflows to $-\infty$.
Outside this proved gate, `jy_large_order` returns NaN.
