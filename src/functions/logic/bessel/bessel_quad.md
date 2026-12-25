# Cold 256-bit `Quad` ordinary Bessel helpers

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `BesselQuad::eval_jy` | $x > 0$, $\vert\nu\vert \le 512$ (or Hankel regime) | $\le 0.5 + 2^{-7}$ ULP (binary64) |

`bessel_quad.rs` provides the 256-bit `Quad` cold fallbacks for $J_{\nu}(x)$
and $Y_{\nu}(x)$, invoked when the fast double-word or `Wide` paths encounter
deep zero or near-integer cancellation. All helpers are compiled once outside
the FMA dispatcher.

## 256-bit Temme and Payne–Hanek primitives

- **Eulerian primitives:** Reuses `Quad::lgamma_pos` and `Quad::rgamma` from
  `shared/quad.rs` (`quad.md`).
- **`temme_g1_g2`:** For $|\alpha| < 2^{-24}$, evaluates the certified 6-term
  256-bit Maclaurin polynomials `BESSEL_TEMME_G1_QUAD` and `BESSEL_TEMME_G2_QUAD`
  in $\alpha^{2} < 2^{-48}$ (truncation $< 2^{-285}$); for
  $2^{-24} \le |\alpha| \le 1/2$, evaluates
  $(1/\Gamma(1 - \alpha) \mp 1/\Gamma(1 + \alpha))$ via `Quad::rgamma`,
  retaining $> 220$ accurate bits.
- **`reduce_x_over_pi_mod2`:** Extracts a 384-bit window from the 1216-bit
  certified table `Tables::REDUCTION_TURNS[0]` ($1/\pi$, `reduction.py`) and
  multiplies by the 53-bit significand of $x$ to obtain $(x/\pi) \bmod 2$ in
  $[-1, 1]$ to $> 250$ bits for $x < 2^{960}$ and $> 190$ bits up to
  `f64::MAX`, combining with the exact half-turn shift $-(\nu \bmod 4)/2 - 1/4$
  before `Quad::sin_cos_pi`.

## Ordinary Bessel cold dispatch (`eval_jy`)

Dispatches $x \le 6$ to the 256-bit power series for $J_{\nu}$ and Temme's
singularity-free series plus upward recurrence for $Y_{\nu}$; $x \ge 92$ with
converging 256-bit Olver Hankel ($< 2^{-252}$ without intermediate term
swelling) to direct Hankel; $x \ge \max(92, \nu)$ to Hankel-initialized
neutral upward recurrence; and intermediate $x > 6$ to 256-bit Steed CF1,
downward $J$ recurrence, complex CF2 at $|\mu| \le 1/2$, division-free
Wronskian normalization, and upward $Y$ recurrence. Negative non-integer orders
rotate $(J_{\alpha}, Y_{\alpha})$ by $\pi\alpha$ in 256 bits. Any point with
cancellation exceeding 190 bits returns NaN; otherwise $> 60$ accurate bits
remain before one `Quad::round`, giving $\le 0.5 + 2^{-7}$ ULP.
