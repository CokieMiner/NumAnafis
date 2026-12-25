# Cold 256-bit `Quad` Legendre helpers

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `integer_quad` | $\vert x\vert < 1$, integer $0 \le \vert m\vert \le n \le 512$ | $\le 0.5 + 2^{-18}$ ULP (binary64) |
| `pos_quad` | $x \in (0, 1)$, $\vert\nu'\vert \le 512$ or $\nu'\sqrt{t} \le 32$, $\vert\mu\vert \le 512$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `poly_neg_order_quad` | $\vert x\vert < 1$, integer $0 \le n < k \le 512$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `near_zero_quad` | $0 < \vert x\vert < 2^{-8}$, $\vert\nu'\vert, \vert\mu\vert \le 512$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `neg_int_nu_quad` | $x \in (-1, 0)$, integer $2 \le n \le 2^{36}$, $\mu \notin \mathbb{Z}$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `neg_connection_quad` | $x \in (-1, 0)$, $\vert\mu - \operatorname{round}(\mu)\vert \ge 2^{-170}$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `neg_int_m_quad` | $x \in (-1, 0)$, integer $m = \pm k$ ($0 \le k \le 512$, and $\nu' \notin \mathbb{Z}$ or $\nu' \ge k$ when $m = -k$) | $\le 0.5 + 2^{-7}$ ULP (binary64) |
| `hobson_quad` | $\nu' \in [24, 2^{36}]$, $\vert\mu\vert \le 64$, $\nu'\sin\theta \ge \max(45, \mu^{2}/4)$ | $\le 0.5 + 2^{-7}$ ULP (binary64) |

`legendre_quad.rs` implements the 256-bit `Quad` cold fallbacks invoked when
the `Wide` paths encounter root cancellation, near-origin vanishing,
near-integer $\mu$ connection cancellation, or large-degree hypergeometric
swelling, built over the shared 256-bit `Quad` primitives (`quad.md`) plus
a three-step Newton $\arccos$ helper. Every
helper is compiled once outside the FMA dispatcher and forms $(1 \pm x)$
directly in 256-bit `Quad` without binary64 pre-rounding.

## Error budgets

- **Integer and positive-argument recurrences (`integer_quad`, `pos_quad`):**
  Orders $\mu \le 1/2$ evaluate directly without shifting tiny $|\mu| < 2^{-256}$
  against $1$, using exact closed forms $(P_{0}^{\mu}, P_{1}^{\mu})$ when
  $\nu' = n \ge 2$ is an integer. Exact positive integers $\mu = m \ge 1$
  reflect from $-\mu < 0$ via DLMF 14.9.3 with zero recurrence loss;
  non-integer $\mu > 1/2$ starts from $(\beta - 1, \beta) < 0$ and advances by
  upward $m$-recurrence (losing at most 53 bits for binary64 distance
  $|\delta| \ge 2^{-53}$). 256-bit arithmetic absorbs up to 180 bits of root
  cancellation or near-endpoint hypergeometric swelling ($\nu'\sqrt{t} \le 32$,
  swelling $< 2^{93}$), leaving $> 70$ bits before one `Quad::round`.
- **Near-origin expansion (`near_zero_quad`):** For $0 < |x| < 2^{-8}$ and
  $|\nu'|, |\mu| \le 512$, DLMF 14.5.1–14.5.2 expand $P_{\nu}^{\mu}(x)$ in
  $x^{2} < 2^{-16}$ as $(1 - x^{2})^{-\mu/2}(P_{\nu}^{\mu}(0)\thinspace F_{e}(x^{2}) + P_{\nu}^{\mu\prime}(0)x\thinspace F_{o}(x^{2}))$
  with Gauss hypergeometric even/odd series and exact integer/fractional
  splitting of the four reciprocal gamma arguments
  ($1/\Gamma(-k + \varepsilon) = (-1)^{k}k!\thinspace\varepsilon$ for
  $|\varepsilon| < 2^{-110}$). Each series has swelling $< 2^{4}$ and converges
  to $2^{-265}$ in at most 45 terms.
- **Integer-degree reflection and near-integer connection (`neg_int_nu_quad`, `neg_connection_quad`):**
  Integer degrees $\nu' = n \ge 2$ with non-integer $\mu$ reflect directly via
  $P_{n}^{\mu}(x) = (-1)^{n}(\Gamma(n + 1 + \mu)/\Gamma(n + 1 - \mu))P_{n}^{-\mu}(-x)$
  with zero $\sin(\pi\mu)$ pole. For non-integer $\nu'$, when
  $\nu' + \mu + 1 \ge 1$ and $\nu' - \mu + 1 \ge 1$, Euler reflection rewrites
$$
-\frac{\pi}{\Gamma(-\nu' - \mu)\Gamma(\nu' + 1 - \mu)} = \sin\bigl(\pi(\nu' + \mu)\bigr)\frac{\Gamma(\nu' + \mu + 1)}{\Gamma(\nu' - \mu + 1)},
$$
  avoiding intermediate `Quad` exponent overflow up to $\nu' = 2^{36}$.
  Dividing by $\sin(\pi\mu)$ for $|\mu - \operatorname{round}(\mu)| \ge 2^{-170}$
  loses at most 170 bits out of 256, leaving at least 86 bits.
- **Pole-free integer order (`neg_int_m_quad`):** Direct
  DLMF 15.8.10/15.8.12 is used where $\nu'^{2}s \le 16$ (or $\nu' \notin (2, 512]$).
  For $2 < \nu' \le 512$ with $\nu'^{2}s > 16$, seeding
  $(P_{\alpha}^{0}, P_{\alpha + 1}^{0})$ and
  $(P_{\alpha}^{-1}, P_{\alpha + 1}^{-1})$ at $|\alpha| \le 1/2$ (zero
  swelling) and advancing via upward $\nu$- and $m$-recurrences (DLMF 14.10.3
  and 14.10.1) retains over 200 accurate bits across all $x \in (-1, 0)$ and
  $0 \le k \le 512$; negative integer orders $m = -k$ then apply exact
  DLMF 14.9.3 reflection in 256-bit `Quad`.
- **Finite negative-order polynomial (`poly_neg_order_quad`):** For integer
  $0 \le n < k \le 512$, DLMF 15.8.7 rewrites the terminating hypergeometric
  polynomial in $s = (1 + x)/2$ with strictly positive terms, avoiding all
  cancellation near $x = -1$.
- **256-bit Hobson (`hobson_quad`):** 256-bit $\theta = \arccos(x)$ retains
  $> 215$ bits in $(\nu' + 1/2)\theta$ up to $\nu' = 2^{36}$, resolving zeros
  to within $0.5 + 2^{-7}$ ULP.
