# Continuous-degree and general-order real Legendre kernels

| Helper | Hypotheses | Guarantee |
|---|---|---|
| `LegendreContinuous` | $x \in (-1, 1) \setminus \lbrace 0\rbrace$, $\nu' \ge -1/2$, supported gate | $\le 0.5 + 2^{-7}$ ULP (binary64) |

`legendre_continuous.rs` evaluates $P_{\nu}^{\mu}(x)$ across every non-trivial
real regime on $(-1, 1) \setminus \lbrace 0\rbrace$ using `Wide` and cold
`Kernel` dispatch.

## Strict underflow for $x > 0$ and $\mu \le -180$

By the Mehler–Dirichlet integral representation (DLMF 14.12.1) for
$p = -\mu \ge 1/2$ and $x = \cos\theta \in [0, 1)$,
$$
|P_{\nu}^{-p}(\cos\theta)| \le \sqrt{\frac{2}{\pi}}\frac{(\sin\theta)^{-p}}{\Gamma(p + 1/2)} \int_{0}^{\theta} (\cos t - \cos\theta)^{p - 1/2}\thinspace dt = P_{-1/2}^{-p}(\cos\theta) \le P_{-1/2}^{-p}(0),
$$
where the final inequality holds because
$P_{-1/2}^{-p}(x) = ((1 - x)/(1 + x))^{p / 2}\thinspace\mathbf{F}(1/2, 1/2; 1 + p; (1 - x)/2)$
has strictly positive terms that decrease with $x$ on $[0, 1)$. `legendre.py`
certifies $P_{-1/2}^{-180}(0) < 2^{-1090} < 2^{-1076}$, so every $x \in (0, 1)$,
finite $\nu$, and $\mu \le -180$ strictly underflows to $0$.

## Near-origin strip $0 < |x| < 2^{-8}$

When $|\nu'|, |\mu| \le 512$ and $0 < |x| < 2^{-8}$, the Ferrers series in
$t = (1 - x)/2$ can cancel by up to $1074$ bits wherever $P_{\nu}^{\mu}(0) = 0$
(for instance $P_{1/2}^{1/2}(x)$). Dispatching to
`LegendreQuad::near_zero_quad` evaluates the analytic $x = 0$ even/odd
hypergeometric expansion (DLMF 14.5.1–14.5.2) in $x^{2} < 2^{-16}$ directly.

## Positive argument $x \in (0, 1)$

### Order $\mu \le 1/2$

Let $t = (1 - x)/2 \in (0, 1/2)$. For all $\mu \le 1/2$, $c = 1 - \mu \ge 1/2$
is pole-free, avoiding any order shift $\mu - 1$ that would lose tiny
$|\mu| < 2^{-256}$ against $1$. When $\nu' \le 2$ or $\nu'^{2}t \le 12$
(except integer $\nu' \ge 2$ on $x < 1/2$), `Ferrers2f1Wide` sums the
series in `Wide` with swelling bounded by $e^{2\sqrt{12}} < 2^{10}$. Otherwise,
writing $\nu' = N + \alpha$ with $\alpha \in [-1/2, 1/2]$ seeds exact closed
forms $P_{0}^{\mu}(x)$ and $P_{1}^{\mu}(x) = P_{0}^{\mu}(x)(x - \mu)/(1 - \mu)$
when $\alpha = 0$ (avoiding $1 - (1 - x)$ cancellation) or
`Ferrers2f1Wide` otherwise, then advances $N - 1$ steps of the upward degree
recurrence
$$
(\nu - \mu + 1)P_{\nu + 1}^{\mu}(x) = (2\nu + 1)x P_{\nu}^{\mu}(x) - (\nu + \mu)P_{\nu - 1}^{\mu}(x),
$$
where $\nu - \mu + 1 \ge 1$ never approaches zero and $P_{\nu}^{\mu}(x)$ is
non-recessive.

### Order $\mu > 1/2$

Exact positive integers $\mu = m \ge 1$ reflect from $-m < 0$ via DLMF 14.9.3
$$
P_{\nu}^{m}(x) = (-1)^{m} \left(\prod_{j = 0}^{2m - 1} (\nu - m + 1 + j)\right) P_{\nu}^{-m}(x),
$$
avoiding upward order recurrence completely where $1/\Gamma(1 - m) = 0$. For
general non-integer $1/2 < \mu \le 512$, setting $M = \lceil\mu\rceil$ and
$\beta = \mu - M \in (-1, 0)$ makes both base orders $\beta - 1 < -1$ and
$\beta < 0$ negative, with $|\beta - \operatorname{round}(\beta)| \ge 2^{-53}$.
Evaluating $P_{\nu'}^{\beta - 1}(x)$ and $P_{\nu'}^{\beta}(x)$ via the
$\mu \le 1/2$ path and running $M$ steps of the upward order recurrence (DLMF
14.10.1)
$$
P_{\nu}^{m + 1}(x) = -\frac{2mx}{\sqrt{1 - x^{2}}} P_{\nu}^{m}(x) - (\nu + m)(\nu - m + 1)P_{\nu}^{m - 1}(x)
$$
tracks per-step cancellation alongside the peak magnitude; whenever
cancellation exceeds 6 bits, `LegendreQuad::pos_quad` recomputes in 256-bit
`Quad`.

## Hobson trigonometric expansion (Hobson 1931; Abramowitz & Stegun 8.10.7)

When $\nu' \in [24, 2^{36}]$, $|\mu| \le 64$, $\nu' + \mu + 1 > 1/4$, and
$\nu'\sin\theta \ge \max(45, \mu^{2}/4)$,
$$
P_{\nu}^{\mu}(\cos\theta) = \frac{\Gamma(\nu + \mu + 1)}{\Gamma(\nu + 3/2)} \sqrt{\frac{2}{\pi\sin\theta}} \sum_{k = 0}^{K} \frac{\prod_{j = 0}^{k - 1}\bigl((j + 1/2)^{2} - \mu^{2}\bigr)}{k!\thinspace\Gamma(\nu + 3/2 + k)/\Gamma(\nu + 3/2)\thinspace(2\sin\theta)^{k}} \cos\phi_{k},
$$
where $\phi_{k} = \phi_{0} + k(\theta - \pi/2)$ and
$\phi_{0} = (\nu + 1/2)\theta + (\mu - 1/2)\pi/2$. For $\nu' \le 1024$, one
Newton step from `Arcsine::acos(x)` with `Angle::radians(th0).sine_cosine_double()`
(truncation error $\le (\pi/128)^{10}/10! < 2^{-75.3}$) gives $\theta$ to
$> 75$ bits, leaving at least $65$ bits in $\phi_{0}$ and $> 62$ bits in
$\cos\phi_{0}$ wherever $|\cos\phi_{0}| \ge 1/8$. Using
$\cos(\theta - \pi/2) = \sin\theta$ and $\sin(\theta - \pi/2) = -x$ advances
$(\cos\phi_{k}, \sin\phi_{k})$ without inner trigonometric calls. At
$\nu'\sin\theta \ge \max(45, \mu^{2}/4)$, the asymptotic minimum term is below
$2^{-138}$. Larger degrees $\nu' \in (1024, 2^{36}]$, $|\cos\phi_{0}| < 1/8$,
or cancellation above 4 bits delegate to the $|\nu'| \le 512$ paths,
near-endpoint `eval_large_nu` when $\nu'\sqrt{t} \le 32$, or
`LegendreQuad::hobson_quad`.

## Negative argument $x \in (-1, 0)$

Let $y = -x \in (0, 1)$ and $s = (1 + x)/2 \in (0, 1/2)$.

- **Integer degree $\nu' = n \ge 2$ and non-integer $\mu$:** Setting
  $\sin(\pi n) = 0$ in the connection formula and applying Euler reflection
  eliminates the $\sin(\pi\mu)$ pole identically into
$$
P_{n}^{\mu}(x) = (-1)^{n}\frac{\Gamma(n + 1 + \mu)}{\Gamma(n + 1 - \mu)} P_{n}^{-\mu}(-x),
$$
  evaluated in `LegendreQuad::neg_int_nu_quad` across all non-integer $\mu$
  down to $2^{-1074}$.
- **Integer order $m \ge 0$ (and $|\mu| < 2^{-170}$ at non-integer $\nu'$ via $m = 0$):** Pole-free
  DLMF 15.8.10 and 15.8.12 pair $\psi(-\nu + k) = \psi(\nu + 1 - k) + \pi\cot(\pi\nu)$
  with $1/(\Gamma(\nu + 1)\Gamma(-\nu)) = -\sin(\pi\nu)/\pi$, cancelling the
  cotangent pole identically into $+\cos(\pi\nu)$ and advancing
  $(u_{k}, v_{k})$ without dividing by $-\nu + k$. For $m = -k < 0$, non-integer
  $\nu'$ or $\nu' \ge k$ uses exact reflection
  $P_{\nu}^{-k}(x) = (-1)^{k} P_{\nu}^{k}(x)/\prod_{j = 0}^{2k - 1}(\nu - k + 1 + j)$,
  while integer $n < k$ evaluates the finite polynomial in `LegendreQuad::poly_neg_order_quad`.
- **Non-integer $\nu'$ and $\mu$ ($|\mu - \operatorname{round}(\mu)| \ge 2^{-170}$):**
  Gauss's $1 - s$ connection formula gives
$$
P_{\nu}^{\mu}(x) = -\frac{\pi}{\sin(\pi\mu)\Gamma(-\nu - \mu)\Gamma(\nu + 1 - \mu)} P_{\nu}^{-\mu}(y) - \frac{\sin(\pi\nu)}{\sin(\pi\mu)} P_{\nu}^{\mu}(y).
$$
  When $|\mu - \operatorname{round}(\mu)| < 0.05$ or cancellation exceeds 6
  bits, `LegendreQuad::neg_connection_quad` resolves the difference in 256-bit
  `Quad` (leaving at least $86$ bits for all $|\delta| \ge 2^{-170}$).

## Large degrees $\nu' \in (512, 2^{36}]$ near $x = \pm 1$

Where $\nu'\sin\theta < 45$ and $|\mu| \le 64$, the near-endpoint condition
$\nu'\sqrt{(1 - |x|)/2} \le 32$ overlaps Hobson completely
($2 \cdot 32/\sqrt{2} > 45$). On this strip, term swelling in the Ferrers
hypergeometric series is at most $e^{64} < 2^{93}$, leaving over $160$ bits in
256-bit `Quad`. Outside $|\nu'|, |\mu| \le 512$ and the overlapping Hobson /
near-endpoint region, `LegendreContinuous` returns NaN.
