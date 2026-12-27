# Shared double-word and `Wide` helpers for real Bessel kernels

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `BesselMath::eval_poly_dw` | certified row with `DW` leading double words | rounding error $< 2^{-68}$ |
| `BesselMath::hankel_phase_sin_cos` | finite $x > 0$, finite $\nu$ | component error $< 2^{-71}$ |
| `BesselMath::temme_gamma12` | $\vert\alpha\vert \le 1/2$ | error $< 2^{-104}$ |
| `BesselMath::temme_cosh_sinh_ratio` | $\vert\alpha\vert \le 1/2$, finite double word $\mu$ | relative error $< 2^{-100}$ |
| `BesselMath::hankel_pq_dw` | real $\nu$, $x > 0$ (when `Some`) | Olver remainder $< 2^{-103}$ |
| `BesselMath::hankel_ik_dw` | real $\nu$, $x > 0$ (when `Some`) | remainder $< 2^{-103}$ |
| `BesselMath::debye_k_parts` | $\nu \ge 0$, $x > 0$ finite | uncancelled error $< 2^{-98} R$ |
| `BesselMath::debye_jy_exponent_approx` | $\nu > 0$, $0 < x < \nu$ | lower-bound exponent for overflow/underflow gate |

`bessel_math.rs` holds the Bessel-specific polynomial, Hankel, Temme, and Debye
helpers shared by `bessel_zero_one.rs`, `bessel_modified.rs`, and
`bessel_ordinary.rs`. Elementary double-word arithmetic, half-turn
trigonometry, and logarithms delegate to `shared/binary.rs`,
`shared/multiplier.rs`, `shared/wide.rs`, `circular/half_turns.rs`, and
`logarithm/log_reduction.rs`. All helpers are generic over `Multiplier`
(`Fma` and `Dekker`).

## Polynomial evaluation (`eval_poly_dw`)

Evaluates the single-word tail `row[2*DW..N]` in Horner form, then performs
`DW` double-word multiply-add steps for the leading double-word coefficients
`row[0..2*DW]`. On all certified tables in `tables/bessel/bessel.rs`, rounding
error stays below $2^{-68}$.

## Hankel phase reduction (`hankel_phase_sin_cos`)

Splits the Hankel phase $\chi = x - \frac{\nu\pi}{2} - \frac{\pi}{4}$ into:

- $x \bmod 2\pi$ via `Angle::reduce::<M, NATURAL_BASE>(x).sine_cosine_double`
  (192-bit Payne–Hanek for $x \ge 2^{18}$, valid to `f64::MAX`, `reduction.md`,
  `half_turns.md`, component error $\le 2^{-72}$);
- the exact half-turn shift $-(\nu \bmod 4)/2 - 1/4$ modulo $2$, evaluated by
  `Angle::sin_cos_pi_double` (`half_turns.md`, component error $\le 2^{-72}$).

Angle addition in normalized double words yields $(\sin\chi, \cos\chi)$ with
component error $< 2^{-71}$. Callers gate linear combinations of
$(\sin\chi, \cos\chi)$ against cancellation beyond $2^{-10}$ (or $2^{-8}$ on
the $\nu \in \lbrace 0, 1\rbrace$ panels) and delegate near-zero brackets to
256-bit `BesselQuad`.

## Temme helpers and Hankel asymptotics

- **`temme_gamma12`:** Evaluates the degree-16 double-word Maclaurin
  polynomials `BESSEL_TEMME_G1` and `BESSEL_TEMME_G2` in $\alpha^{2} \in [0, 1/4]$,
  certified in `bessel.py` to $< 2^{-111}$ absolute error ($< 2^{-104}$ after
  double-word Horner rounding).
- **`temme_cosh_sinh_ratio`:** Computes $\cosh(\alpha\mu)$ and
  $\sinh(\alpha\mu)/\alpha$ without $0/0$ cancellation via 8-term double-word
  even series for $|\alpha\mu| < 2^{-6}$ (truncation $< 2^{-134}$) and
  `Power::wide_exp` otherwise.
- **`hankel_pq_dw` and `hankel_ik_dw`:** `hankel_ik_dw` is guarded to
  $|\nu| < 79.5$ and $x \ge 2$ ($x \ge 38$ for $I_{\nu}$). `hankel_pq_dw`
  covers all finite $\nu$ with $x \ge 2$: for $|\nu| < 79.5$, DLMF 10.17.13
  bounds the remainder by $|t_{m}|$ once $m > |\nu| + 1/2$ (accepting
  $|t_{m}| < 2^{-104}$); for $|\nu| \ge 79.5$ with $\nu^{2}/(2x) \le 1$,
  Olver's general bound (DLMF 10.17.14–15) gives
  $|R_{m}| \le 2\chi(m)\exp(\pi|\nu^{2} - 1/4|/(4x))|t_{m}| < 2^{7}|t_{m}|$
  for $m \le 80$ (accepting $|t_{m}| < 2^{-111}$, with $2^{-e}$ rescaling when
  $|\nu| \ge 2^{400}$ to avoid overflow). For $x \ge 2^{130}$ and
  $\nu^{2}/x < 2^{-112}$, $(P, Q) = (1, 0)$ holds to $< 2^{-111}$. Otherwise,
  accumulate $a_{m}(\nu)/x^{m}$ via
$$
a_{m}(\nu) = a_{m - 1}(\nu)\frac{4\nu^{2} - (2m - 1)^{2}}{8m}
$$
  in normalized double words (DLMF 10.17.3–10.17.4, 10.40.1–10.40.2), rejecting
  any intermediate term exceeding $4$. For $I_{\nu}$, requiring $x \ge 38$
  bounds the neglected $O(e^{-2x})$ subdominant term below $e^{-76} < 2^{-109.6}$.

## Debye exponents

- **`debye_k_parts`:** Computes
$$
\phi_{K}(\nu, x) = \nu\operatorname{arsinh}(\nu/x) - \sqrt{x^{2} + \nu^{2}}, \qquad
R = \sqrt{x^{2} + \nu^{2}} = r\cdot 2^{e}
$$
  across binary64 without overflow or underflow: for $|e_{\nu} - e_{x}| > 60$,
  $\phi_{K} = 2^{e_{\nu}}\cdot (\nu 2^{-e_{\nu}})(\ln(2\nu/x) - 1)$ (keeping
  `M::double_product_norm` in Dekker's range) or $\phi_{K} = -x + \nu^{2}/x$;
  otherwise $2^{-\max(e_{x}, e_{\nu})}$-rescaled `asinh_pos_dw` and `M::double_sqrt`.
- **`debye_jy_exponent_approx`:** Evaluates
  $\nu(\operatorname{arcosh}(\nu/x) - \sqrt{1 - (x/\nu)^{2}})$ for
  $0 < x < \nu$ (DLMF 10.41.3–10.41.4); with margin $> 760$, this strictly
  certifies $J_{\nu}(x) \to +0$ and $Y_{\nu}(x) \to -\infty$ for $\nu > 512$.
