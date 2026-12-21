# Real associated Legendre function $P_{\nu}^{\mu}(x)$

| Format | Bound |
|---|---|
| binary32 | $0.5 + 2^{-18}$ ULP |
| binary64 | $0.5 + 2^{-7}$ ULP |

`legendre.rs` evaluates the real Ferrers function $P_{\nu}^{\mu}(x)$ on
$x \in [-1, 1]$ with the Condon–Shortley phase (NIST DLMF 14.3.1):
$$
P_{\nu}^{\mu}(x) = \left(\frac{1 + x}{1 - x}\right)^{\mu / 2} \mathbf{F}\left(\nu + 1, -\nu; 1 - \mu; \frac{1 - x}{2}\right).
$$
Both `Fma` and `Dekker` multipliers are covered. Binary32 widens operands to
binary64 so integer recurrences, hypergeometric series, and connection formulas
avoid binary32 intermediate overflow, subnormal loss, and root cancellation
while meeting $0.5 + 2^{-18}$ ULP.

## Validation, symmetry, and special values

- **Domain:** Any NaN operand, nonfinite $\nu$ or $\mu$, or $|x| > 1$ returns NaN.
- **Degree symmetry (DLMF 14.9.5):** $P_{-\nu - 1}^{\mu}(x) = P_{\nu}^{\mu}(x)$ maps
  $\nu < -1/2$ to $\nu' = -1 - \nu \ge -1/2$ via exact `two_sum(-1, -nu)`,
  preserving integer parity even for $\nu \le -2^{53}$ (where $-\nu$ is even
  and $\nu'$ is odd).
- **Vanishing integer orders:** For integer $\nu' = n \ge 0$ and integer
  $\mu = m > n$, $P_{n}^{m}(x) = 0$ identically.
- **Endpoint $x = +1$ (DLMF 14.8.1–14.8.2):** $P_{\nu}^{0}(1) = 1$; for $\mu < 0$ or positive
  integer $\mu$, $P_{\nu}^{\mu}(1) = 0$; for positive non-integer $\mu$,
  $P_{\nu}^{\mu}(x) \sim ((1 - x)/2)^{-\mu / 2} / \Gamma(1 - \mu) \to (-1)^{\lfloor\mu\rfloor}\cdot(+\infty)$.
- **Endpoint $x = -1$ (DLMF 14.8.1–14.8.2 with 14.9.8 and 14.9.10, $\nu' \ge -1/2$):**
  - $\mu = 0$: $(-1)^{\nu'}$ for integer $\nu'$, else
    $-\operatorname{sgn}(\sin(\pi\nu'))\cdot(+\infty)$.
  - $\mu > 0$: $0$ for integer $\nu'$, else
    $-\operatorname{sgn}(\sin(\pi\nu'))\cdot(+\infty)$.
  - $\mu < 0$: $0$ when $\nu' + \mu$ is a nonnegative integer, else
    $\operatorname{sgn}(1/\Gamma(-\nu' - \mu))\cdot(+\infty)$.
- **Origin $x = 0$:** Exact closed form (DLMF 14.5.1)
$$
P_{\nu}^{\mu}(0) = \frac{2^{\mu}\sqrt{\pi}}{\Gamma\left(\frac{\nu' - \mu + 2}{2}\right)\Gamma\left(\frac{1 - \nu' - \mu}{2}\right)},
$$
  returning $0$ at nonpositive-integer arguments of either $\Gamma$ factor.
  When $a = (\nu' - \mu + 2)/2 \ge 16$ and $b = (1 - \nu' - \mu)/2 \le -15$,
  Euler reflection pairs $\Gamma(1 - b)/\Gamma(a)$ through the cancellation-free
  Stirling ratio `LegendreMath::log_gamma_ratio`, handling all finite $\nu, \mu$
  without overflow or cancellation.

## Closed forms for $\nu' \in \lbrace 0, 1, 2\rbrace$

- **$\nu' = 0$:** $P_{0}^{\mu}(x) = ((1 + x)/(1 - x))^{\mu / 2}/\Gamma(1 - \mu)$
  for all finite $\mu$, using `LegendreMath::ln_one_plus_over_minus`
  (8-term $\operatorname{atanh}$ series on $|x| < 2^{-6}$, extended logarithms
  above) and `Power::wide_exp`.
- **$\nu' = 1$:** $P_{1}^{\mu}(x) = ((1 + x)/(1 - x))^{\mu / 2}(x - \mu)/\Gamma(2 - \mu)$
  for all finite $\mu$, with exact `two_sum(x, -mu)`.
- **$\nu' = 2$, integer $|m| \le 2$:** Double-word forms of
  $(3x^{2} - 1)/2$, $-3x\sqrt{1 - x^{2}}$, $\frac{1}{2}x\sqrt{1 - x^{2}}$,
  $3(1 - x^{2})$, and $\frac{1}{8}(1 - x^{2})$ via exact $1 - x^{2} = (1 - x)(1 + x)$.

## Integer degrees $3 \le n \le 512$ and $|m| \le n$

Let $k = |m|$. Defining the division-free scaled sequence
$q_{j} = (j - k)! \thinspace P_{j}^{k}(x)/P_{k}^{k}(x)$ with $q_{k} = 1$ and
$q_{k + 1} = (2k + 1)x$ eliminates every division from the recurrence loop:
$$
q_{j} = (2j - 1)x q_{j - 1} - (j + k - 1)(j - k - 1)q_{j - 2}, \qquad j = k + 2, \dots, n,
$$
evaluated in scaled double words (`2^{\pm 512}` renormalization at `2^{\pm 400}`)
with exact `two_product((2j - 1), x)` alongside the factorial $(n - k)!$ and
rescaled peak $M_{j} = \max((j - k)M_{j - 1}, |q_{j}|)$,
followed by one final multiplication by
$P_{k}^{k}(x) = (-1)^{k}(2k - 1)!!(1 - x^{2})^{k / 2}$ and one division by
$(n - k)!$ (or $(n + k)!$ for $m < 0$, removing the $(-1)^{k}$ sign). Across
$n \le 512$ steps, backward error relative to $M_{n}$ stays below
$512 \cdot 24 u^{2} < 2^{-92}$. Requiring $|q_{n}| > 2^{-28}M_{n}$
keeps relative error below $2^{-64}$ before final rounding; closer to a zero,
`LegendreCold::integer_quad` resolves the recurrence in 256-bit `Quad`.

### Binary32 integer fast path

For binary32 integer $3 \le n \le 512$ with $|m| \le \min(n, 120)$ and
$n - k \le 12$ or $|x| \le 1/4$, `eval_integer32` evaluates the same
division-free recurrence in single binary64 words alongside the positive
majorant $b_{j} = (2j - 1)|x|b_{j - 1} + (j + k - 1)(j - k - 1)b_{j - 2}$.
While intermediates remain below $2^{400}$, each step's three roundings satisfy
$|\hat q_{n} - q_{n}| \le 3.5 n u b_{n}$. Accepting only
$n b_{n} \le 64|\hat q_{n}|$ bounds relative error by $3.5 \cdot 64 u < 2^{-45}$,
so one rounding to binary32 stays within $0.5 + 2^{-21} < 0.5 + 2^{-18}$ ULP;
otherwise `eval_integer32` delegates to `eval_integer`.

## Supported domain and final error bounds

Every finite input in the proved domain (endpoints $x = \pm 1$ and $x = 0$ for
all finite $\nu, \mu$; $\nu' \in \lbrace 0, 1\rbrace$ for all finite $\mu$;
$|\nu'|, |\mu| \le 512$; and $\nu' \in (512, 2^{36}]$ with $|\mu| \le 64$ on
the Hobson and near-endpoint hypergeometric regimes, plus strict underflow on
$x > 0, \mu \le -180$) delivers relative error below $2^{-60}$ before one
final IEEE rounding, giving at most $0.5 + 2^{-7}$ ULP in binary64 and
$0.5 + 2^{-18}$ ULP in binary32. Outside this proved gate, the kernel returns
NaN.
