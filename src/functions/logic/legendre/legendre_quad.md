# 256-bit `Quad` inverse-cosine and Eulerian primitives for Legendre

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `LegendreQuad::acos` | $\vert x\vert < 1$ | relative error $< 2^{-250}$ |
| `LegendreQuad::lgamma_pos` | $z > 0$ | relative error $< 2^{-244}$ |
| `LegendreQuad::digamma_pos` | $z > 0$ | relative error $< 2^{-244}$ |
| `LegendreQuad::rgamma` | $\vert z\vert \le 2000$ | relative error $< 2^{-240}$ |

`legendre_quad.rs` provides the 256-bit `Quad` $\arccos$ and Eulerian
building blocks used by `LegendreCold`, built over the shared `Quad`
elementary operations (`quad.md`) and compiled once outside the FMA
dispatcher. Constants `LEGENDRE_EULER_GAMMA_QUAD` and
`LEGENDRE_LOG_ROOT_TWO_PI_QUAD` (alongside shared `PI_QUAD` and `LN_2_QUAD`
in `tables/constants.rs`) are certified to $< 2^{-255}$ relative error in
`legendre.py`.

## Inverse cosine and Eulerian primitives

- **`acos`:** Three Newton steps
  $\theta_{i + 1} = \theta_{i} + (\cos\theta_{i} - x)/\sqrt{1 - x^{2}}$ from
  53-bit `Arcsine::acos(x)` using `Quad::sin_cos_rad` reach full 256-bit
  precision ($53 \to 106 \to 212 \to 256$).
- **`bernoulli_over_fac`:** Generates $|B_{2j}|/(2j)!$ for $j = 1, \dots, 25$
  via the tangent-number convolution $(2j - 1)T_{j} = \sum_{k = 1}^{j - 1} T_{k} T_{j - k}$
  and $|B_{2j}|/(2j)! = T_{j} / (2^{2j}(2^{2j} - 1))$.
- **`lgamma_pos` and `digamma_pos`:** Shifts $z > 0$ to $z \ge 128$ via exact
  recurrence and evaluates 25 Stirling terms (`legendre.py` certifies both
  remainders below $2^{-279}$).
- **`rgamma`:** Evaluates $\exp(-\ln\Gamma(z))$ for $z \ge 1/2$ and reflects
  through $\sin(\pi z)\Gamma(1 - z)/\pi$ for $z < 1/2$.
